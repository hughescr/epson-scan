//! Reading order of blocks: recursive XY-cut on block rectangles.

use std::cmp::Ordering;

use super::Bounds;

/// A whitespace gap that splits a group in two.
struct Cut {
    /// Width of the gap.
    gap: f64,
    /// Extent of the whole group along the cut's axis.
    extent: f64,
    /// Members before the gap (above, or left of it) and after it.
    first: Vec<usize>,
    second: Vec<usize>,
}

/// The block order, as indices into `boxes`.
///
/// For a group of blocks, the widest horizontal cut (a gap between the blocks'
/// vertical extents, bounded by whitespace on both sides across the whole
/// group) and the widest vertical cut are found. Where both exist the
/// horizontal cut is taken when its gap relative to the group's height is at
/// least the vertical gap relative to the group's width (so ties go to the
/// horizontal cut); otherwise the vertical one. The two halves are ordered
/// recursively, upper before lower and left before right. Among equally wide
/// gaps the first (topmost or leftmost) is used. A group with no cut at all
/// (blocks overlap each other) is sorted by top edge, then left edge, then
/// index.
///
/// Cost: each level sorts its group twice, O(m log m); the depth is at most
/// the number of blocks, so O(n^2 log n) at worst and O(n log^2 n) for
/// balanced layouts. It runs on an explicit stack, so a long chain of blocks
/// cannot overflow the call stack.
pub(super) fn reading_order(boxes: &[Bounds]) -> Vec<usize> {
    let mut out = Vec::with_capacity(boxes.len());
    let mut stack = vec![(0..boxes.len()).collect::<Vec<usize>>()];
    while let Some(group) = stack.pop() {
        if group.len() <= 1 {
            out.extend(group);
            continue;
        }
        match choose_cut(boxes, &group) {
            Some(cut) => {
                stack.push(cut.second);
                stack.push(cut.first);
            }
            None => out.extend(fallback(boxes, group)),
        }
    }
    out
}

fn choose_cut(boxes: &[Bounds], group: &[usize]) -> Option<Cut> {
    match (find_cut(boxes, group, true), find_cut(boxes, group, false)) {
        (Some(h), Some(v)) => {
            // h.gap / h.extent >= v.gap / v.extent, without dividing.
            if h.gap * v.extent >= v.gap * h.extent {
                Some(h)
            } else {
                Some(v)
            }
        }
        (h, v) => h.or(v),
    }
}

fn span(b: &Bounds, horizontal_cut: bool) -> (f64, f64) {
    if horizontal_cut {
        (b.top, b.bottom)
    } else {
        (b.left, b.right)
    }
}

/// The widest strictly positive gap along one axis. `horizontal_cut` splits
/// into upper and lower groups (works on vertical extents).
fn find_cut(boxes: &[Bounds], group: &[usize], horizontal_cut: bool) -> Option<Cut> {
    let key = |id: usize| {
        boxes
            .get(id)
            .map_or((0.0, 0.0), |b| span(b, horizontal_cut))
    };
    let mut sorted = group.to_vec();
    sorted.sort_by(|&a, &b| {
        let ((sa, ea), (sb, eb)) = (key(a), key(b));
        sa.total_cmp(&sb).then(ea.total_cmp(&eb)).then(a.cmp(&b))
    });
    let origin = sorted.first().map_or(0.0, |&id| key(id).0);
    let mut reach = f64::NEG_INFINITY;
    let mut best: Option<(f64, usize)> = None;
    for (k, &id) in sorted.iter().enumerate() {
        let (start, end) = key(id);
        let gap = start - reach;
        if k > 0 && gap > 0.0 && best.is_none_or(|(widest, _)| gap > widest) {
            best = Some((gap, k));
        }
        reach = reach.max(end);
    }
    let (gap, at) = best?;
    let (first, second) = sorted.split_at(at);
    Some(Cut {
        gap,
        extent: reach - origin,
        first: first.to_vec(),
        second: second.to_vec(),
    })
}

fn fallback(boxes: &[Bounds], mut group: Vec<usize>) -> Vec<usize> {
    group.sort_by(|&a, &b| {
        boxes
            .get(a)
            .zip(boxes.get(b))
            .map_or(Ordering::Equal, |(x, y)| {
                x.top.total_cmp(&y.top).then(x.left.total_cmp(&y.left))
            })
            .then(a.cmp(&b))
    });
    group
}
