//! Grouping of lines into blocks: candidate pairs from a sort and a sweep,
//! then a small-to-large merge that refuses to put side-by-side lines
//! together. Also the reading order of the lines inside one block.

use std::cmp::Ordering;
use std::collections::HashSet;

use super::{Bounds, Options, PageSize};

/// Median of the positive line heights. With no positive height (empty page,
/// or only zero-height boxes) a fiftieth of the page height, or 1 px if the
/// page size is no use either.
pub(super) fn median_height(boxes: &[Bounds], page: PageSize) -> f64 {
    let mut heights: Vec<f64> = boxes
        .iter()
        .map(Bounds::height)
        .filter(|h| *h > 0.0)
        .collect();
    if heights.is_empty() {
        return if page.height.is_finite() && page.height > 0.0 {
            page.height / 50.0
        } else {
            1.0
        };
    }
    heights.sort_by(f64::total_cmp);
    let mid = heights.len() / 2;
    let upper = heights.get(mid).copied().unwrap_or(1.0);
    if heights.len() % 2 == 1 {
        upper
    } else {
        let lower = heights.get(mid - 1).copied().unwrap_or(upper);
        f64::midpoint(lower, upper)
    }
}

/// Overlap of two intervals; negative when they are apart (minus the gap).
fn overlap(lo_a: f64, hi_a: f64, lo_b: f64, hi_b: f64) -> f64 {
    hi_a.min(hi_b) - lo_a.max(lo_b)
}

/// Overlap as a fraction of the smaller extent. A zero extent counts as fully
/// overlapped when it lies within or touches the other interval.
fn fraction(overlap: f64, smaller: f64) -> f64 {
    if smaller > 0.0 {
        overlap / smaller
    } else if overlap >= 0.0 {
        1.0
    } else {
        0.0
    }
}

/// Whether the two boxes sit on one row: their vertical extents overlap by at
/// least `row_overlap_fraction` of the smaller height. A fraction of the
/// heights rather than a comparison of tops tolerates scan skew.
pub(super) fn same_row(a: &Bounds, b: &Bounds, options: &Options) -> bool {
    let v = overlap(a.top, a.bottom, b.top, b.bottom);
    fraction(v, a.height().min(b.height())) >= options.row_overlap_fraction
}

/// The hard rule: lines on one row with a horizontal gap above
/// `side_by_side_gap_factor` x median height are never in one block.
pub(super) fn never_together(a: &Bounds, b: &Bounds, median: f64, options: &Options) -> bool {
    let h_gap = -overlap(a.left, a.right, b.left, b.right);
    same_row(a, b, options) && h_gap > options.side_by_side_gap_factor * median
}

/// Whether `a` and `b` are directly related (the soft rule), and if so the
/// vertical gap between them, which orders the merges (smallest first).
fn related(a: &Bounds, b: &Bounds, median: f64, options: &Options) -> Option<f64> {
    let v_gap = -overlap(a.top, a.bottom, b.top, b.bottom);
    let h_overlap = overlap(a.left, a.right, b.left, b.right);
    if same_row(a, b, options) {
        // Fragments of one printed row, unless far apart.
        return (-h_overlap <= options.side_by_side_gap_factor * median).then_some(v_gap);
    }
    if v_gap >= options.vertical_gap_factor * median {
        return None;
    }
    let overlapping = fraction(h_overlap, a.width().min(b.width())) >= options.overlap_fraction;
    let tolerance = options.align_tolerance_factor * median;
    let aligned = (a.left - b.left).abs() <= tolerance || (a.right - b.right).abs() <= tolerance;
    (overlapping || aligned).then_some(v_gap)
}

fn sort_key(a: &Bounds, b: &Bounds) -> Ordering {
    a.top
        .total_cmp(&b.top)
        .then(a.left.total_cmp(&b.left))
        .then(a.bottom.total_cmp(&b.bottom))
        .then(a.right.total_cmp(&b.right))
}

/// Components of the relation over `boxes`: each is a list of indices into
/// `boxes`, ordered by position in the (top, left, bottom, right) sort;
/// components are listed by their first member in that order.
///
/// Cost: one sort, O(n log n); a sweep that compares each line only with the
/// lines whose top lies within (tallest line height + vertical gap limit)
/// above it, O(n k) for k lines in such a band (a few per column); a sort of
/// the candidate pairs; and the merge, whose refusal test compares the members
/// of the smaller component with the larger one's, at most once per pair of
/// lines over the whole run: O(n^2) worst case, over cheap float
/// comparisons, and in practice far less (components of side-by-side columns
/// are never compared, since they have no candidate pair).
pub(super) fn components(boxes: &[Bounds], median: f64, options: &Options) -> Vec<Vec<usize>> {
    let mut ids: Vec<usize> = (0..boxes.len()).collect();
    ids.sort_by(|&a, &b| {
        boxes
            .get(a)
            .zip(boxes.get(b))
            .map_or(Ordering::Equal, |(x, y)| sort_key(x, y))
            .then(a.cmp(&b))
    });
    let sorted: Vec<Bounds> = ids.iter().filter_map(|&i| boxes.get(i).copied()).collect();
    let n = sorted.len();

    // Candidate pairs (gap, i, j) with i < j in sorted order.
    let tallest = sorted.iter().map(Bounds::height).fold(0.0, f64::max);
    let reach = (options.vertical_gap_factor * median).max(0.0) + tallest;
    let mut edges: Vec<(f64, usize, usize)> = Vec::new();
    let mut first = 0;
    for (j, b) in sorted.iter().enumerate() {
        while sorted
            .get(first)
            .is_some_and(|a| b.top - a.top > reach && first < j)
        {
            first += 1;
        }
        for (i, a) in sorted.iter().enumerate().take(j).skip(first) {
            if let Some(gap) = related(a, b, median, options) {
                edges.push((gap, i, j));
            }
        }
    }
    edges.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));

    // Small-to-large merge with the hard rule as a veto.
    let mut label: Vec<usize> = (0..n).collect();
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut vetoed: HashSet<(usize, usize)> = HashSet::new();
    for (_, i, j) in edges {
        let (Some(&ci), Some(&cj)) = (label.get(i), label.get(j)) else {
            continue;
        };
        if ci == cj {
            continue;
        }
        let key = (ci.min(cj), ci.max(cj));
        if vetoed.contains(&key) {
            continue;
        }
        let (small, large) = if members[ci].len() < members[cj].len()
            || (members[ci].len() == members[cj].len() && ci > cj)
        {
            (ci, cj)
        } else {
            (cj, ci)
        };
        let conflict = members[small].iter().any(|&x| {
            members[large]
                .iter()
                .any(|&y| never_together(&sorted[x], &sorted[y], median, options))
        });
        if conflict {
            vetoed.insert(key);
            continue;
        }
        let moved = std::mem::take(&mut members[small]);
        for &m in &moved {
            label[m] = large;
        }
        members[large].extend(moved);
    }

    // Emit in order of first member; members back to caller indices.
    let mut out = Vec::new();
    let mut emitted = vec![false; n];
    for &comp in &label {
        if std::mem::replace(&mut emitted[comp], true) {
            continue;
        }
        let mut list = members[comp].clone();
        list.sort_unstable();
        out.push(
            list.into_iter()
                .filter_map(|p| ids.get(p).copied())
                .collect(),
        );
    }
    out
}

/// Lines of one block in reading order: rows from top to bottom, each row
/// left to right, except that lines **stacked** in a row (each overlapping
/// the line before it by more than half of the narrower one's width) are
/// listed top first, by vertical centre. One row can hold two lines that
/// only look level because their heights overlap, a small line above a
/// larger one that starts further left; read left to right they come out
/// bottom first. `members` are indices into `boxes`, in sorted-position
/// order (as [`components`] returns them).
pub(super) fn reading_lines(members: &[usize], boxes: &[Bounds], options: &Options) -> Vec<usize> {
    let mut rows: Vec<(Bounds, Vec<usize>)> = Vec::new();
    for &m in members {
        let Some(b) = boxes.get(m) else { continue };
        match rows.last_mut() {
            Some((row_box, row)) if same_row(b, row_box, options) => {
                *row_box = row_box.union(b);
                row.push(m);
            }
            _ => rows.push((*b, vec![m])),
        }
    }
    let mut out = Vec::with_capacity(members.len());
    for (_, mut row) in rows {
        row.sort_by(|&a, &b| {
            boxes
                .get(a)
                .zip(boxes.get(b))
                .map_or(Ordering::Equal, |(x, y)| x.left.total_cmp(&y.left))
        });
        out.extend(stacks_top_first(&row, boxes));
    }
    out
}

/// A row, already ordered by left edge, with each stack of lines put top
/// first. A line joins the stack before it if it overlaps horizontally any
/// line of that stack by more than half of the narrower of the two; stacks
/// keep their order, and inside one the lines go by vertical centre (ties by
/// left edge, which the sort keeps). Comparing with the last stack only keeps
/// the order total and the work linear in the row.
fn stacks_top_first(row: &[usize], boxes: &[Bounds]) -> Vec<usize> {
    let mut stacks: Vec<Vec<usize>> = Vec::new();
    for &m in row {
        let Some(b) = boxes.get(m) else { continue };
        let joins = stacks.last().is_some_and(|stack| {
            stack.iter().any(|&s| {
                boxes.get(s).is_some_and(|other| {
                    let across = overlap(b.left, b.right, other.left, other.right);
                    across > 0.0 && across > 0.5 * b.width().min(other.width())
                })
            })
        });
        match stacks.last_mut() {
            Some(stack) if joins => stack.push(m),
            _ => stacks.push(vec![m]),
        }
    }
    let centre = |m: &usize| {
        boxes
            .get(*m)
            .map_or(0.0, |b| f64::midpoint(b.top, b.bottom))
    };
    for stack in &mut stacks {
        stack.sort_by(|a, b| centre(a).total_cmp(&centre(b)));
    }
    stacks.into_iter().flatten().collect()
}
