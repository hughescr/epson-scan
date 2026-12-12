//! Class B: a reading that fails the guardrail in Vision's order, looked at
//! again in its own order of Vision's lines (see the module docs of
//! [`correct`](super), "Classes").
//!
//! Nothing here can make a replacement: it finds an order of the lines,
//! aligns the reading once in that order, applies the guardrail, and casts
//! [`Class::Reordered`] votes, which [`decide`](super::decide) never counts
//! toward one. A reading's pairing here is a text alignment, not
//! confirmation of the printed cell: its `Same` can veto a valid fix, its
//! dispute can name a neighbouring cell, and a reading of another page or
//! with substituted text can pass. Its text can reach the PDF only if the
//! tiebreaker, looking at the image, picks it, so it can cost extra
//! tiebreaker requests. A reading whose span lies within one block is not
//! tried: the block's lines are found in the block's order, so the order
//! found could only be Vision's.

use std::cmp::Reverse;
use std::ops::Range;

use super::fill::differ_only_in_fill;
use super::{
    Aligner, Class, CorrectError, Op, Params, Reading, Vote, WordVote, difference, within,
};

/// Whether `parts` cover `0..n` in order, each starting where the last ended.
pub(super) fn tiles(parts: &[Range<usize>], n: usize) -> bool {
    let mut at = 0_usize;
    for p in parts {
        if p.start != at || p.end < p.start {
            return false;
        }
        at = p.end;
    }
    at == n
}

/// The page as [`correct_with_layout`](super::correct_with_layout) was given
/// it, checked: `lines` tile the words and `blocks` the lines.
pub(super) struct Page<'a, S> {
    pub(super) vision: &'a [S],
    pub(super) lines: &'a [Range<usize>],
    pub(super) blocks: &'a [Range<usize>],
}

/// No position: the line was not found in the reading.
const NOWHERE: usize = usize::MAX;

/// Buffers for the class-B attempt, reused across readings.
#[derive(Default)]
pub(super) struct Work {
    /// Reading words a block has paired while ordering the lines.
    claimed: Vec<bool>,
    /// The blocks the reading covers, cut to its lines, largest first.
    by_size: Vec<Range<usize>>,
    /// The position in the reading of each of the reading's lines (by its
    /// index among them).
    position: Vec<usize>,
    /// The reading's lines (page line indices) in the reading's order.
    order: Vec<usize>,
    /// Their word ranges, in that order.
    ordered: Vec<Range<usize>>,
    /// The Vision word at each position of the reordered alignment.
    at: Vec<usize>,
    /// The reordered alignment.
    ops: Vec<Op>,
    /// The span's Vision words (by page index) and the reading's words (by
    /// index), each sorted by text, to look texts up.
    sorted_v: Vec<usize>,
    sorted_h: Vec<usize>,
}

impl Work {
    /// Look for the order in which reading `r` takes the Vision lines of its
    /// span, align it end to end in that order, and apply the guardrail.
    /// Returns `(differing, total)` if it passes; then [`Work::cast`] casts
    /// its votes. `None`: the span is not whole lines, it has fewer than two,
    /// it lies within one block (no search is made), the order found is
    /// Vision's, or the reading fails the guardrail in it.
    ///
    /// # Errors
    /// [`CorrectError::TooLarge`], which cannot happen for a reading whose
    /// alignment in Vision's order fitted: every table here is at most that
    /// size.
    pub(super) fn reorder<S: AsRef<str>>(
        &mut self,
        aligner: &mut Aligner,
        page: &Page<'_, S>,
        r: &Reading,
        params: &Params,
    ) -> Result<Option<(usize, usize)>, CorrectError> {
        let words = &r.words;
        if words.is_empty() {
            return Ok(None);
        }
        let Some(lines) = lines_of(page.lines, &r.span) else {
            return Ok(None);
        };
        if lines.len() < 2 {
            return Ok(None);
        }

        // A span within one block cannot be taken in another order: the
        // block's lines are found in the block's order, so the search would
        // end where it began. Do not run it.
        let first_block = page.blocks.partition_point(|b| b.end <= lines.start);
        if page
            .blocks
            .get(first_block)
            .is_none_or(|b| b.end >= lines.end)
        {
            return Ok(None);
        }

        // The blocks, cut to the reading's lines, largest (most words) first;
        // ties in Vision's order.
        self.by_size.clear();
        for b in &page.blocks[first_block..] {
            if b.start >= lines.end {
                break;
            }
            let cut = b.start.max(lines.start)..b.end.min(lines.end);
            if !cut.is_empty() {
                self.by_size.push(cut);
            }
        }
        let words_in = |ls: &Range<usize>| {
            page.lines[ls.end - 1]
                .end
                .saturating_sub(page.lines[ls.start].start)
        };
        self.by_size.sort_by_key(|b| Reverse(words_in(b)));

        // Each block's lines, found in the reading one block at a time.
        self.claimed.clear();
        self.claimed.resize(words.len(), false);
        self.position.clear();
        self.position.resize(lines.len(), NOWHERE);
        for block in &self.by_size {
            if words_in(block) == 0 {
                continue;
            }
            let spans = aligner.anchor(
                page.vision,
                &page.lines[block.clone()],
                words,
                &mut self.claimed,
            )?;
            for (line, span) in block.clone().zip(spans) {
                if let Some(span) = span {
                    self.position[line - lines.start] = span.start;
                }
            }
        }
        self.settle_unfound(lines.start);
        let position = &self.position;
        self.order.clear();
        self.order.extend(lines.clone());
        self.order
            .sort_unstable_by_key(|&line| (position[line - lines.start], line));
        if self.order.iter().copied().eq(lines.clone()) {
            return Ok(None);
        }

        self.ordered.clear();
        self.at.clear();
        for &line in &self.order {
            let range = page.lines[line].clone();
            self.at.extend(range.clone());
            self.ordered.push(range);
        }
        let ops = aligner.align_lines(page.vision, &self.ordered, words)?;
        let (differing, total) = difference(ops, r.span.len(), words.len());
        if !within(differing, total, params) {
            return Ok(None);
        }
        self.ops.clear();
        self.ops.extend_from_slice(ops);
        Ok(Some((differing, total)))
    }

    /// Give the lines that were not found a position, where `first_line` is
    /// the page index of the span's first line.
    ///
    /// A line not found stays next to its neighbour in its block: after the
    /// line before it, or before the first line found. A block with no line
    /// found stays after the block before it.
    fn settle_unfound(&mut self, first_line: usize) {
        for block in &self.by_size {
            let local = block.start - first_line..block.end - first_line;
            let mut near = NOWHERE;
            for p in &mut self.position[local.clone()] {
                if *p == NOWHERE {
                    *p = near;
                } else {
                    near = *p;
                }
            }
            near = NOWHERE;
            for p in self.position[local].iter_mut().rev() {
                if *p == NOWHERE {
                    *p = near;
                } else {
                    near = *p;
                }
            }
        }
        let mut near = 0;
        for p in &mut self.position {
            if *p == NOWHERE {
                *p = near;
            } else {
                near = *p;
            }
        }
    }

    /// Cast the votes of the reordered alignment that [`Work::reorder`] just
    /// accepted for reading `r` (index `reading`), into `flat` as
    /// `(Vision word, vote)`. The aligner must still hold that alignment.
    ///
    /// - A pair of equal words, a merge or a split: `Same`.
    /// - A substitution of reading word `x` for Vision word `v`: with
    ///   `fill_same`, `Same` if `x` [differs from `v` only in
    ///   fill](super::fill::differ_only_in_fill); else a different text,
    ///   only if `x` is not a bare `#` marker, the two are
    ///   [`is_similar`](super::is_similar), no Vision word of the span has
    ///   `x`'s text, and no reading word has `v`'s text. Else no vote.
    /// - A Vision word with no counterpart: no vote. A reading word with no
    ///   counterpart: not listed as an insertion.
    pub(super) fn cast<S: AsRef<str>>(
        &mut self,
        aligner: &mut Aligner,
        page: &Page<'_, S>,
        r: &Reading,
        reading: usize,
        fill_same: bool,
        flat: &mut Vec<(usize, WordVote)>,
    ) {
        let vision = page.vision;
        let words = &r.words;
        let text = |w: usize| vision[w].as_ref().trim();
        self.sorted_v.clear();
        self.sorted_v.extend(r.span.clone());
        self.sorted_v.sort_unstable_by_key(|&w| text(w));
        self.sorted_h.clear();
        self.sorted_h.extend(0..words.len());
        self.sorted_h.sort_unstable_by_key(|&h| words[h].as_str());
        let (sorted_v, sorted_h) = (&self.sorted_v, &self.sorted_h);
        let in_vision = |x: &str| sorted_v.binary_search_by(|&w| text(w).cmp(x)).is_ok();
        let in_reading = |x: &str| {
            sorted_h
                .binary_search_by(|&h| words[h].as_str().cmp(x))
                .is_ok()
        };

        let mut vote = |position: usize, vote: Vote| {
            flat.push((
                self.at[position],
                WordVote {
                    reading,
                    vote,
                    class: Class::Reordered,
                    moved: false,
                    beside_insertion: false,
                },
            ));
        };
        for op in &self.ops {
            match op {
                Op::Same { v, .. } | Op::Split { v, .. } => vote(*v, Vote::Same),
                Op::Merge { v, .. } => v.clone().for_each(|p| vote(p, Vote::Same)),
                Op::Sub { v, h } => {
                    let (x, ours) = (words[*h].as_str(), text(self.at[*v]));
                    let marker = x.bytes().all(|b| b == b'#');
                    if fill_same && differ_only_in_fill(ours, x) {
                        vote(*v, Vote::Same);
                    } else if !marker
                        && aligner.similar(*v, *h)
                        && !in_vision(x)
                        && !in_reading(ours)
                    {
                        vote(*v, Vote::Different(x.to_owned()));
                    }
                }
                Op::DelV { .. } | Op::InsH { .. } => {}
            }
        }
    }
}

/// The lines (indices into `lines`) that make up `span` exactly, or `None` if
/// the span does not start and end on line boundaries. Empty lines at the
/// span's end are left out.
fn lines_of(lines: &[Range<usize>], span: &Range<usize>) -> Option<Range<usize>> {
    let first = lines.partition_point(|l| l.start < span.start);
    let end = lines.partition_point(|l| l.start < span.end);
    if first >= end {
        return None;
    }
    (lines[first].start == span.start && lines[end - 1].end == span.end).then_some(first..end)
}
