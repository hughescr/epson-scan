//! Where a review item is on its page, and how far that can be trusted.
//!
//! The *anchors* are the reference's precise tokens (`loc` `precise`: their
//! own Vision word, confirmed by their neighbours,
//! [`crate::reference::locate`]). Every other token is placed from the
//! anchors and from Apple Vision's words on the page (its geometry file, when
//! it is bound to the image the tokens refer to), in this order of
//! preference ([`Class`]):
//!
//! 1. *exact*: a precise token, its own word box. *Word found*: the text
//!    Vision gave this token (the candidate Vision voted for) occurs exactly
//!    once among Vision's words between the nearest anchors before and after
//!    it (in Vision's own order and in row order, [`crate::reference::row_order`];
//!    a word that is another anchor's is passed over): that word's box.
//! 2. *on a located line*: an anchor on the token's own reference line. The
//!    token's span is estimated from its character offset: interpolated
//!    between the anchors before and after it when they are on one row in
//!    that order, else extrapolated from the nearer one at that anchor's
//!    width per character. Only that span is outlined.
//! 3. *between located words*: the nearest anchors before and after it in
//!    reading order (any line); the crop is the band of the page from one to
//!    the other with a margin of [`MARGIN_LINES`] line heights, the full
//!    width of the Vision lines in it, at most [`CAP`] of the page's height.
//!    When they are further apart than that, or the later is above the
//!    earlier (another column), the crop is the capped band next to the
//!    nearer one (in reference lines), below an anchor before the token or
//!    above an anchor after it, and the page says so.
//! 4. *cannot be located*: the page has no anchor: the whole page.
//!
//! [`check`] measures the methods of classes 2 and 3 on the anchors
//! themselves: each anchor placed as if its box were unknown (leave-one-out
//! for class 2 and "word found", and with every anchor of its reference line
//! left out for class 3), against its true box.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use scand::vision::{self, Rect};
use serde_json::Value;

use crate::consensus;
use crate::geometry;
use crate::reference::{context_crop, row_order};

/// The tallest crop of class 3, as a share of the page's height.
pub const CAP: f64 = 0.25;
/// The margin of a class 3 crop above and below its anchors, in line
/// heights.
pub const MARGIN_LINES: f64 = 2.0;
/// A window of Vision's words between two anchors is used for a class 3
/// crop when it holds at most this many times the reference's words between
/// them, plus [`WINDOW_SLACK`].
pub const WINDOW_FACTOR: usize = 3;
pub const WINDOW_SLACK: usize = 10;

/// How an item is located, best first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// Its own Vision word, confirmed by its neighbours.
    Exact,
    /// Vision's word for it, found between the anchors around it.
    Found,
    /// On a reference line with an anchor: its span estimated.
    Line,
    /// Between the nearest anchors before and after it.
    Region,
    /// No anchor on the page: the whole page.
    Whole,
}

impl Class {
    pub const ALL: [Self; 5] = [Self::Exact, Self::Found, Self::Line, Self::Region, Self::Whole];

    pub fn key(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Found => "found",
            Self::Line => "line",
            Self::Region => "region",
            Self::Whole => "whole",
        }
    }

    /// The class the page names, 1 (exact) to 4 (cannot be located).
    pub fn rank(self) -> u8 {
        match self {
            Self::Exact | Self::Found => 1,
            Self::Line => 2,
            Self::Region => 3,
            Self::Whole => 4,
        }
    }
}

/// Where an item is shown (page pixels).
#[derive(Debug, Clone, PartialEq)]
pub struct Placed {
    pub class: Class,
    /// The part of the page shown (not yet clipped to the page).
    pub crop: Rect,
    /// The token: its word (exact, found) or its estimated span (line).
    pub mark: Option<Rect>,
    /// The anchors outlined in the crop (token index, box).
    pub anchors: Vec<(usize, Rect)>,
    /// The anchors it was placed from, before and after it (named on the
    /// page).
    pub around: [Option<usize>; 2],
    /// Two anchors further apart than [`CAP`]: the crop is next to the
    /// first of `anchors`.
    pub capped: bool,
    /// The anchors are on one side only (the token is before the first or
    /// after the last anchor of the page).
    pub one_sided: bool,
    /// Exact or found: the Vision word.
    pub word: Option<usize>,
}

struct Tk {
    text: String,
    chars: usize,
    /// The text Vision gave this token, if any.
    vision: Option<String>,
    line: usize,
    in_text: bool,
    anchor: Option<Rect>,
    stored_crop: Option<Rect>,
    /// The anchor's Vision word.
    vw: Option<usize>,
}

/// Vision's words on the page.
struct Vis {
    text: Vec<String>,
    word: Vec<Rect>,
    src: Vec<usize>,
    src_box: Vec<Rect>,
    /// Words in row order, and each word's position in it.
    row: Vec<usize>,
    row_pos: Vec<usize>,
    /// Every Vision line's box.
    lines: Vec<Rect>,
}

/// One page's tokens and Vision words, for placing its items.
pub struct PageMap {
    pub w: f64,
    pub h: f64,
    toks: Vec<Tk>,
    vis: Option<Vis>,
    /// Per token: the nearest anchor before it and after it.
    prev: Vec<Option<usize>>,
    next: Vec<Option<usize>>,
    /// Per Vision word: the anchor on it.
    owner: Vec<Option<usize>>,
    /// The reference lines, as token ranges.
    pub lines: Vec<Range<usize>>,
}

pub(crate) fn rect_of(v: &Value) -> Option<Rect> {
    let a = v.as_array()?;
    let n = |i: usize| a.get(i).and_then(Value::as_f64);
    Some(Rect { x: n(0)?, y: n(1)?, width: n(2)?, height: n(3)? })
}

fn rounded(r: &Rect) -> [i64; 4] {
    [r.x.round() as i64, r.y.round() as i64, r.width.round() as i64, r.height.round() as i64]
}

pub(crate) fn union(a: &Rect, b: &Rect) -> Rect {
    let (x0, y0) = (a.x.min(b.x), a.y.min(b.y));
    let (x1, y1) = (a.right().max(b.right()), a.bottom().max(b.bottom()));
    Rect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}

pub(crate) fn same_row(a: &Rect, b: &Rect) -> bool {
    consensus::same_row(&[a.x, a.y, a.width, a.height], &[b.x, b.y, b.width, b.height])
}

/// Whether `inner` lies inside `outer` (within a pixel).
pub fn contains(outer: &Rect, inner: &Rect) -> bool {
    inner.x >= outer.x - 1.0
        && inner.y >= outer.y - 1.0
        && inner.right() <= outer.right() + 1.0
        && inner.bottom() <= outer.bottom() + 1.0
}

/// Whether two rectangles share some area.
pub fn overlaps(a: &Rect, b: &Rect) -> bool {
    a.x < b.right() && b.x < a.right() && a.y < b.bottom() && b.y < a.bottom()
}

/// `r` clipped to a page of `w` x `h`.
pub fn clip(r: &Rect, w: f64, h: f64) -> Rect {
    let x0 = r.x.clamp(0.0, w);
    let y0 = r.y.clamp(0.0, h);
    let x1 = r.right().clamp(x0, w);
    let y1 = r.bottom().clamp(y0, h);
    Rect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}

/// The text a token stands for (its winner's, else its first candidate's).
pub(crate) fn display(t: &Value) -> String {
    super::token_display(t).unwrap_or_default()
}

/// The text Vision gave a token: the text candidate Vision voted for.
fn vision_text(t: &Value) -> Option<String> {
    t.get("cands")?.as_array()?.iter().find_map(|c| {
        let by_vision = c.get("readers")?.as_array()?.iter().any(|r| r.as_str() == Some("vision"));
        (by_vision && c.get("val").and_then(Value::as_str) == Some("text"))
            .then(|| c.get("text").and_then(Value::as_str).map(str::to_owned))
            .flatten()
    })
}

/// A page's reference lines (token ranges) from the tokens' `line_start`.
pub fn line_ranges(toks: &[Value]) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, t) in toks.iter().enumerate() {
        if i > 0 && t.get("line_start").and_then(Value::as_bool).unwrap_or(false) {
            out.push(start..i);
            start = i;
        }
    }
    if start < toks.len() {
        out.push(start..toks.len());
    }
    out
}

impl PageMap {
    /// The map of a page's token lines `toks`; `page` its Vision geometry
    /// (bound to the image the tokens refer to), `size` the image's size.
    pub fn new(toks: &[Value], page: Option<&vision::Page>, size: Option<(f64, f64)>) -> Self {
        let vis = page.map(|p| {
            let b = geometry::boxed(p);
            let (row, row_pos) = row_order(&b);
            let mut lines = Vec::new();
            let mut seen = vec![false; b.src.iter().max().map_or(0, |m| m + 1)];
            for (j, &s) in b.src.iter().enumerate() {
                if !seen[s] {
                    seen[s] = true;
                    lines.push(b.src_box[j]);
                }
            }
            Vis {
                text: b.reading.toks.iter().map(|t| t.text.clone()).collect(),
                word: b.word,
                src: b.src,
                src_box: b.src_box,
                row,
                row_pos,
                lines,
            }
        });
        let (w, h) = size.or_else(|| page.map(|p| (f64::from(p.width), f64::from(p.height)))).unwrap_or((1.0, 1.0));
        let mut by_box: HashMap<[i64; 4], Vec<usize>> = HashMap::new();
        if let Some(v) = &vis {
            for (j, r) in v.word.iter().enumerate() {
                by_box.entry(rounded(r)).or_default().push(j);
            }
        }
        let lines = line_ranges(toks);
        let mut line_of = vec![0; toks.len()];
        for (n, r) in lines.iter().enumerate() {
            for i in r.clone() {
                line_of[i] = n;
            }
        }
        let tks: Vec<Tk> = toks
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let text = display(t);
                let anchor =
                    (t.get("loc").and_then(Value::as_str) == Some("precise")).then(|| t.get("box").and_then(rect_of)).flatten();
                let vw = anchor.and_then(|a| {
                    let list = by_box.get(&rounded(&a))?;
                    let v = vis.as_ref()?;
                    list.iter().copied().find(|&j| v.text[j] == text).or_else(|| list.first().copied())
                });
                Tk {
                    chars: text.chars().count().max(1),
                    text,
                    vision: vision_text(t),
                    line: line_of[i],
                    in_text: t.get("in_text").and_then(Value::as_bool).unwrap_or(false),
                    anchor,
                    stored_crop: t.get("crop").and_then(rect_of),
                    vw,
                }
            })
            .collect();
        let n = tks.len();
        let mut prev = vec![None; n];
        let mut next = vec![None; n];
        let mut last = None;
        for i in 0..n {
            prev[i] = last;
            if tks[i].anchor.is_some() {
                last = Some(i);
            }
        }
        last = None;
        for i in (0..n).rev() {
            next[i] = last;
            if tks[i].anchor.is_some() {
                last = Some(i);
            }
        }
        let mut owner = vec![None; vis.as_ref().map_or(0, |v| v.word.len())];
        for (i, t) in tks.iter().enumerate() {
            if let Some(j) = t.vw {
                owner[j] = Some(i);
            }
        }
        Self { w, h, toks: tks, vis, prev, next, owner, lines }
    }

    /// Whether the page has Vision's words.
    pub fn has_geometry(&self) -> bool {
        self.vis.is_some()
    }

    /// The reference line of token `i`.
    pub fn line_of(&self, i: usize) -> usize {
        self.toks[i].line
    }

    /// The Vision line of token `i` when it is an anchor (or of `word`).
    pub fn src_of(&self, i: usize, word: Option<usize>) -> Option<usize> {
        let v = self.vis.as_ref()?;
        word.or(self.toks[i].vw).map(|j| v.src[j])
    }

    /// Whether Vision lines `a` and `b` share a row.
    pub fn same_row_src(&self, a: usize, b: usize) -> bool {
        self.vis.as_ref().is_some_and(|v| match (v.lines.get(a), v.lines.get(b)) {
            (Some(x), Some(y)) => same_row(x, y),
            _ => false,
        })
    }

    /// The anchor box of token `i`.
    pub fn anchor(&self, i: usize) -> Option<Rect> {
        self.toks[i].anchor
    }

    /// The nearest anchors before and after token `k` (itself left out).
    pub fn near(&self, k: usize) -> [Option<usize>; 2] {
        [self.prev[k], self.next[k]]
    }

    /// Every Vision line's box (`None`: no geometry).
    pub fn vision_lines(&self) -> Option<&[Rect]> {
        self.vis.as_ref().map(|v| v.lines.as_slice())
    }

    /// Per Vision line: its words' texts, in Vision's order.
    pub fn line_texts(&self) -> Vec<Vec<&str>> {
        let Some(v) = &self.vis else { return Vec::new() };
        let mut out: Vec<Vec<&str>> = vec![Vec::new(); v.lines.len()];
        for (j, &s) in v.src.iter().enumerate() {
            if let Some(l) = out.get_mut(s) {
                l.push(v.text[j].as_str());
            }
        }
        out
    }

    /// The Vision line item `k` is on, as placed (`p`): its word's line, or
    /// for an estimated span the line that holds its centre.
    pub fn cell_of(&self, k: usize, p: &Placed) -> Option<usize> {
        let v = self.vis.as_ref()?;
        if let Some(j) = p.word.or(self.toks[k].vw) {
            return v.src.get(j).copied();
        }
        if p.class != Class::Line {
            return None;
        }
        let m = p.mark?;
        let (cx, cy) = (m.x + m.width / 2.0, m.y + m.height / 2.0);
        v.lines
            .iter()
            .enumerate()
            .filter(|(_, l)| cx >= l.x && cx <= l.right() && cy >= l.y && cy <= l.bottom())
            .min_by(|a, b| (a.1.width * a.1.height).total_cmp(&(b.1.width * b.1.height)))
            .map(|(s, _)| s)
    }

    /// The crop shown around a region: its row and two text lines above and
    /// below.
    pub fn crop_around(&self, region: &Rect) -> Rect {
        self.crop_of(region)
    }

    /// The tokens with an anchor box and its Vision word.
    pub fn anchored(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.toks.len()).filter(|&i| self.toks[i].anchor.is_some() && self.toks[i].vw.is_some())
    }

    fn nearest(&self, k: usize, before: bool, usable: &dyn Fn(usize) -> bool) -> Option<usize> {
        let mut at = if before { self.prev[k] } else { self.next[k] };
        while let Some(i) = at {
            if usable(i) {
                return Some(i);
            }
            at = if before { self.prev[i] } else { self.next[i] };
        }
        None
    }

    /// The crop around a located word or span: its row and two text lines
    /// above and below ([`context_crop`]), else a band of the page's width.
    fn crop_of(&self, region: &Rect) -> Rect {
        if let Some(v) = &self.vis
            && let Some(c) = context_crop(&v.lines, &[*region])
        {
            return c;
        }
        let lh = region.height.max(8.0);
        Rect { x: 0.0, y: region.y - 3.0 * lh, width: self.w, height: region.height + 6.0 * lh }
    }

    /// Place token `k` with the anchors `usable` says may be used.
    pub fn place(&self, k: usize, usable: &dyn Fn(usize) -> bool) -> Placed {
        self.place_by(k, usable, true)
    }

    /// [`PageMap::place`], with or without looking for Vision's word
    /// (`find`).
    fn place_by(&self, k: usize, usable: &dyn Fn(usize) -> bool, find: bool) -> Placed {
        let t = &self.toks[k];
        if usable(k)
            && let Some(b) = t.anchor
        {
            let region = self.vis.as_ref().zip(t.vw).map_or(b, |(v, j)| v.src_box[j]);
            return Placed {
                class: Class::Exact,
                crop: t.stored_crop.unwrap_or_else(|| self.crop_of(&region)),
                mark: Some(b),
                anchors: Vec::new(),
                around: [None, None],
                capped: false,
                one_sided: false,
                word: t.vw,
            };
        }
        let before = self.nearest(k, true, usable);
        let after = self.nearest(k, false, usable);
        let named = |xs: &[Option<usize>], crop: &Rect| -> Vec<(usize, Rect)> {
            let crop = clip(crop, self.w, self.h);
            xs.iter().flatten().filter_map(|&i| self.toks[i].anchor.map(|r| (i, r))).filter(|(_, r)| contains(&crop, r)).collect()
        };
        if let Some(j) = self.found(k, before, after, usable).filter(|_| find) {
            let v = self.vis.as_ref().expect("a found word has geometry");
            let crop = self.crop_of(&v.src_box[j]);
            return Placed {
                class: Class::Found,
                crop,
                mark: Some(v.word[j]),
                anchors: named(&[before, after], &crop),
                around: [before, after],
                capped: false,
                one_sided: false,
                word: Some(j),
            };
        }
        let la = before.filter(|&a| self.toks[a].line == t.line);
        let rb = after.filter(|&b| self.toks[b].line == t.line);
        if la.is_some() || rb.is_some() {
            let span = self.on_line(k, la, rb);
            let crop = self.crop_of(&span);
            return Placed {
                class: Class::Line,
                crop,
                mark: Some(span),
                anchors: named(&[la, rb], &crop),
                around: [la, rb],
                capped: false,
                one_sided: false,
                word: None,
            };
        }
        if before.is_some() || after.is_some() {
            return self.region(k, before, after, usable);
        }
        Placed {
            class: Class::Whole,
            crop: Rect { x: 0.0, y: 0.0, width: self.w, height: self.h },
            mark: None,
            anchors: Vec::new(),
            around: [None, None],
            capped: false,
            one_sided: false,
            word: None,
        }
    }

    /// Vision's word for token `k`: its Vision text found exactly once
    /// between the anchors `a` and `b` (see the module docs).
    fn found(&self, k: usize, a: Option<usize>, b: Option<usize>, usable: &dyn Fn(usize) -> bool) -> Option<usize> {
        let v = self.vis.as_ref()?;
        let want = self.toks[k].vision.as_deref()?;
        let free = |j: usize| v.text[j] == want && self.owner[j].is_none_or(|o| o == k || !usable(o));
        let mut hits: Vec<usize> = Vec::new();
        let mut any_window = false;
        for w in self.windows(a, b) {
            any_window = true;
            for j in w {
                if free(j) && !hits.contains(&j) {
                    hits.push(j);
                }
            }
        }
        if hits.is_empty() && !any_window {
            hits = (0..v.word.len()).filter(|&j| free(j)).collect();
        }
        if let [j] = hits[..] { Some(j) } else { None }
    }

    /// Vision's words strictly between the words of anchors `a` and `b`
    /// (`None`: the page's start or end), in Vision's own order and in row
    /// order, where `a`'s word comes first in that order.
    fn windows(&self, a: Option<usize>, b: Option<usize>) -> Vec<Vec<usize>> {
        let Some(v) = &self.vis else { return Vec::new() };
        let n = v.word.len();
        let mut out = Vec::new();
        for own in [true, false] {
            let pos = |j: usize| if own { j } else { v.row_pos[j] };
            let bound = |x: Option<usize>| -> Result<Option<usize>, ()> {
                match x {
                    None => Ok(None),
                    Some(i) => self.toks[i].vw.map(|j| Some(pos(j))).ok_or(()),
                }
            };
            let (Ok(pa), Ok(pb)) = (bound(a), bound(b)) else { continue };
            let lo = pa.map_or(0, |p| p + 1);
            let hi = pb.unwrap_or(n);
            if lo > hi {
                continue;
            }
            out.push((lo..hi).map(|p| if own { p } else { v.row[p] }).collect());
        }
        out
    }

    /// The box of the Vision lines between anchors `a` and `b` (both
    /// given): the smaller of the two windows ([`PageMap::windows`]) when it
    /// holds some words and no more than a few times the reference's words
    /// between them; lines far taller than `lh` left out.
    fn window_box(&self, a: usize, b: usize, lh: f64) -> Option<Rect> {
        let v = self.vis.as_ref()?;
        let between = (a + 1..b).filter(|&i| self.toks[i].in_text).count();
        let w = self.windows(Some(a), Some(b)).into_iter().filter(|w| !w.is_empty()).min_by_key(Vec::len)?;
        if w.len() > WINDOW_FACTOR * between + WINDOW_SLACK {
            return None;
        }
        w.iter().map(|&j| v.src_box[j]).filter(|l| l.height <= 4.0 * lh).reduce(|p, q| union(&p, &q))
    }

    /// The estimated span of token `k` on its reference line from the
    /// anchors `la` before it and `rb` after it on that line.
    fn on_line(&self, k: usize, la: Option<usize>, rb: Option<usize>) -> Rect {
        let len = |i: usize| self.toks[i].chars as f64;
        let counted = |i: usize| self.toks[i].in_text || i == k;
        // Characters from the end of token `from` to the start of `to`, one
        // space between words.
        let between =
            |from: usize, to: usize| -> f64 { (from + 1..to).filter(|&i| counted(i)).map(|i| len(i) + 1.0).sum::<f64>() + 1.0 };
        let ab = |i: usize| self.toks[i].anchor.expect("an anchor");
        let per_char = |i: usize| ab(i).width / len(i);
        let (x0, x1, y0, y1, cw) = match (la, rb) {
            (Some(a), Some(b)) if same_row(&ab(a), &ab(b)) && ab(a).right() <= ab(b).x + 1.0 => {
                let (ra, rb) = (ab(a), ab(b));
                let total = between(a, b);
                let s = between(a, k);
                let gap = rb.x - ra.right();
                let x0 = ra.right() + gap * s / total;
                let x1 = ra.right() + gap * (s + len(k)) / total;
                (x0, x1, ra.y.min(rb.y), ra.bottom().max(rb.bottom()), gap / total)
            }
            (Some(a), Some(b)) => {
                if between(a, k) <= between(k, b) {
                    self.after(a, k, &between, &len, &per_char)
                } else {
                    self.before(b, k, &between, &len, &per_char)
                }
            }
            (Some(a), None) => self.after(a, k, &between, &len, &per_char),
            (None, Some(b)) => self.before(b, k, &between, &len, &per_char),
            (None, None) => unreachable!("on_line needs an anchor"),
        };
        let pad = 0.5 * cw.max(1.0);
        let span = Rect { x: x0 - pad, y: y0, width: (x1 - x0 + 2.0 * pad).max(cw.max(2.0)), height: (y1 - y0).max(2.0) };
        clip(&span, self.w, self.h)
    }

    fn after(
        &self,
        a: usize,
        k: usize,
        between: &dyn Fn(usize, usize) -> f64,
        len: &dyn Fn(usize) -> f64,
        per_char: &dyn Fn(usize) -> f64,
    ) -> (f64, f64, f64, f64, f64) {
        let r = self.toks[a].anchor.expect("an anchor");
        let cw = per_char(a);
        let x0 = r.right() + cw * between(a, k);
        (x0, x0 + cw * len(k), r.y, r.bottom(), cw)
    }

    fn before(
        &self,
        b: usize,
        k: usize,
        between: &dyn Fn(usize, usize) -> f64,
        len: &dyn Fn(usize) -> f64,
        per_char: &dyn Fn(usize) -> f64,
    ) -> (f64, f64, f64, f64, f64) {
        let r = self.toks[b].anchor.expect("an anchor");
        let cw = per_char(b);
        let x1 = r.x - cw * between(k, b);
        (x1 - cw * len(k), x1, r.y, r.bottom(), cw)
    }

    /// Where token `k` most likely is when its anchors `a` and `b` are far
    /// apart: among Vision's words between them (both orders) with its
    /// Vision text or its own text, the one whose place in the window is
    /// nearest the token's place among the reference's words between them;
    /// that word's line box.
    fn guess(&self, k: usize, a: Option<usize>, b: Option<usize>, usable: &dyn Fn(usize) -> bool) -> Option<Rect> {
        let v = self.vis.as_ref()?;
        let t = &self.toks[k];
        let texts: Vec<&str> = t.vision.iter().map(String::as_str).chain([t.text.as_str()]).collect();
        let (lo, hi) = (a.map_or(0, |a| a + 1), b.unwrap_or(self.toks.len()));
        let counted: Vec<usize> = (lo..hi).filter(|&i| self.toks[i].in_text || i == k).collect();
        let at = counted.iter().position(|&i| i == k)? as f64;
        let rel = (at + 0.5) / counted.len() as f64;
        let free = |j: usize| texts.contains(&v.text[j].as_str()) && self.owner[j].is_none_or(|o| o == k || !usable(o));
        let mut best: Option<(f64, usize)> = None;
        for w in self.windows(a, b) {
            let n = w.len() as f64;
            for (p, &j) in w.iter().enumerate() {
                if free(j) {
                    let d = ((p as f64 + 0.5) / n - rel).abs();
                    if best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, j));
                    }
                }
            }
        }
        // Not between them in either order: its text once on the page.
        let j = best.map(|(_, j)| j).or_else(|| {
            let all: Vec<usize> = (0..v.word.len()).filter(|&j| free(j)).collect();
            if let [j] = all[..] { Some(j) } else { None }
        })?;
        Some(v.src_box[j])
    }

    /// Class 3: the band between the anchors `a` (before) and `b` (after).
    fn region(&self, k: usize, a: Option<usize>, b: Option<usize>, usable: &dyn Fn(usize) -> bool) -> Placed {
        let anchor = |i: usize| self.toks[i].anchor.expect("an anchor");
        let shown: Vec<usize> = [a, b].into_iter().flatten().collect();
        let lh = shown.iter().map(|&i| anchor(i).height).fold(0.0, f64::max);
        let lh = if lh > 0.0 { lh } else { 0.012 * self.h };
        let margin = MARGIN_LINES * lh;
        let cap = CAP * self.h;
        let lines_to = |i: usize| self.toks[k].line.abs_diff(self.toks[i].line);
        let fits = |r: &Rect| r.height + 2.0 * margin <= cap;
        let win = match (a, b) {
            (Some(a), Some(b)) => self.window_box(a, b, lh),
            _ => None,
        };
        // The anchors in reading order (or Vision's words between them) and
        // the band from one to the other.
        let both = match (a, b) {
            (Some(a), Some(b)) if anchor(a).y <= anchor(b).bottom() || win.is_some() => {
                Some(win.iter().fold(union(&anchor(a), &anchor(b)), |p, q| union(&p, q)))
            }
            _ => None,
        };
        let inside = |band: &Rect| -> Vec<usize> {
            shown
                .iter()
                .copied()
                .filter(|&o| anchor(o).y >= band.y - margin && anchor(o).bottom() <= band.bottom() + margin)
                .collect()
        };
        let (y0, y1, used, capped) = match (both, win) {
            (Some(band), _) if fits(&band) => (band.y - margin, band.bottom() + margin, shown.clone(), false),
            (_, Some(w)) if fits(&w) => (w.y - margin, w.bottom() + margin, inside(&w), false),
            _ if let Some(g) = self.guess(k, a, b, usable) => {
                let c = g.y + g.height / 2.0;
                let band = Rect { y: c - cap / 2.0, height: cap, ..g };
                (
                    band.y,
                    band.bottom(),
                    inside(&Rect { y: band.y + margin, height: cap - 2.0 * margin, ..g }),
                    a.is_some() && b.is_some(),
                )
            }
            // One column from one anchor down to the other: the token's
            // line interpolated between them by its reference line.
            (_, _)
                if let (Some(a), Some(b)) = (a, b)
                    && anchor(a).bottom() <= anchor(b).y
                    && self.toks[b].line > self.toks[a].line =>
            {
                let (ra, rb) = (anchor(a), anchor(b));
                let f = (self.toks[k].line - self.toks[a].line) as f64 / (self.toks[b].line - self.toks[a].line) as f64;
                let c = ra.y + ra.height / 2.0 + f * (rb.y + rb.height / 2.0 - ra.y - ra.height / 2.0);
                let band = Rect { x: ra.x.min(rb.x), y: c - cap / 2.0, width: 1.0, height: cap };
                (band.y, band.bottom(), inside(&Rect { y: band.y + margin, height: cap - 2.0 * margin, ..band }), true)
            }
            _ => {
                let near = match (a, b) {
                    (Some(a), Some(b)) => {
                        if lines_to(a) <= lines_to(b) {
                            a
                        } else {
                            b
                        }
                    }
                    (Some(x), None) | (None, Some(x)) => x,
                    (None, None) => unreachable!("region needs an anchor"),
                };
                let r = anchor(near);
                let (y0, y1) = if Some(near) == a {
                    (r.y - margin, r.y - margin + cap)
                } else {
                    (r.bottom() + margin - cap, r.bottom() + margin)
                };
                let mut used = vec![near];
                // The other anchor too, when it lies in the band.
                for o in shown.iter().copied().filter(|&o| o != near) {
                    let ro = anchor(o);
                    if ro.y >= y0 && ro.bottom() <= y1 {
                        used.push(o);
                    }
                }
                (y0, y1, used, a.is_some() && b.is_some())
            }
        };
        let mut x = used
            .iter()
            .map(|&i| anchor(i))
            .chain(win.filter(|w| w.y >= y0 && w.bottom() <= y1))
            .reduce(|p, q| union(&p, &q))
            .unwrap_or(Rect { x: 0.0, y: y0, width: self.w, height: y1 - y0 });
        if let Some(v) = &self.vis {
            for l in v.lines.iter().filter(|l| {
                let c = l.y + l.height / 2.0;
                c >= y0 && c <= y1 && l.height <= 4.0 * lh
            }) {
                x = union(&x, l);
            }
        } else {
            x = Rect { x: 0.0, width: self.w, ..x };
        }
        let crop = Rect { x: x.x - margin, y: y0, width: x.width + 2.0 * margin, height: y1 - y0 };
        Placed {
            class: Class::Region,
            crop,
            mark: None,
            anchors: used.iter().map(|&i| (i, anchor(i))).collect(),
            around: [a, b],
            capped,
            one_sided: a.is_none() || b.is_none(),
            word: None,
        }
    }
}

/// One row of [`Check`]: anchors placed by one method as if unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CheckRow {
    pub n: usize,
    /// The true box inside the crop (clipped to the page).
    pub crop_has: usize,
    /// Items with a mark, and of those: the mark overlaps the true box, holds
    /// its centre, is the true box (found words).
    pub marked: usize,
    pub mark_overlaps: usize,
    pub mark_centre: usize,
    pub mark_exact: usize,
    /// Sum of the mark's width over the true box's width.
    pub width_ratio: f64,
    /// Crops taller than [`CAP`] of the page.
    pub over_cap: usize,
    /// Class 3 crops capped next to one anchor, and of those the true box
    /// inside the crop.
    pub capped: usize,
    pub capped_has: usize,
}

impl CheckRow {
    fn add(&mut self, o: &Self) {
        self.capped += o.capped;
        self.capped_has += o.capped_has;
        self.n += o.n;
        self.crop_has += o.crop_has;
        self.marked += o.marked;
        self.mark_overlaps += o.mark_overlaps;
        self.mark_centre += o.mark_centre;
        self.mark_exact += o.mark_exact;
        self.width_ratio += o.width_ratio;
        self.over_cap += o.over_cap;
    }
}

/// The location check: per scenario (`one`: the anchor alone left out;
/// `line`: every anchor of its reference line left out) and class.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Check {
    pub rows: BTreeMap<(&'static str, Class), CheckRow>,
    pub pages: usize,
    pub pages_with_geometry: usize,
}

impl Check {
    pub fn add(&mut self, o: &Self) {
        for (k, r) in &o.rows {
            self.rows.entry(*k).or_default().add(r);
        }
        self.pages += o.pages;
        self.pages_with_geometry += o.pages_with_geometry;
    }

    /// The table `panel locate-check` prints (counts only).
    pub fn table(&self) -> String {
        use std::fmt::Write as _;
        let pct = |a: usize, b: usize| if b == 0 { "-".to_owned() } else { format!("{:.1}", a as f64 * 100.0 / b as f64) };
        let mut s = String::new();
        let _ = writeln!(
            s,
            "location check: every anchor (a precise token with its Vision word) placed as if its box were unknown,\n\
             against its true box; {} pages, {} with Vision's words.\n\
             one = the anchor alone left out; line = every anchor of its reference line left out;\n\
             -nf = the same without looking for Vision's word (classes 2 and 3 measured on their own).\n\
             crop% = true box inside the crop; mark: overlaps% / holds its centre% / is the true box% (found) /\n\
             mean width over the true box's",
            self.pages, self.pages_with_geometry
        );
        let _ = writeln!(
            s,
            "  {:<7} {:<7} {:>8} {:>7} {:>8} {:>9} {:>8} {:>8} {:>7} {:>8} {:>7} {:>8}",
            "left", "class", "n", "crop%", "marked", "overlap%", "centre%", "exact%", "width", "over-cap", "capped", "capped%"
        );
        for scenario in ["one", "line", "one-nf", "line-nf"] {
            let mut all = CheckRow::default();
            for c in Class::ALL {
                let Some(r) = self.rows.get(&(scenario, c)) else { continue };
                all.add(r);
                let _ = writeln!(
                    s,
                    "  {:<7} {:<7} {:>8} {:>7} {:>8} {:>9} {:>8} {:>8} {:>7} {:>8} {:>7} {:>8}",
                    scenario,
                    c.key(),
                    r.n,
                    pct(r.crop_has, r.n),
                    r.marked,
                    pct(r.mark_overlaps, r.marked),
                    pct(r.mark_centre, r.marked),
                    if c == Class::Found { pct(r.mark_exact, r.marked) } else { "-".to_owned() },
                    if r.marked == 0 { "-".to_owned() } else { format!("{:.2}", r.width_ratio / r.marked as f64) },
                    r.over_cap,
                    r.capped,
                    pct(r.capped_has, r.capped)
                );
            }
            let _ = writeln!(s, "  {:<7} {:<7} {:>8} {:>7}", scenario, "all", all.n, pct(all.crop_has, all.n));
        }
        s
    }
}

/// The location check of one page (see the module docs).
pub fn check(map: &PageMap) -> Check {
    let mut out = Check { pages: 1, pages_with_geometry: usize::from(map.has_geometry()), ..Check::default() };
    for k in map.anchored() {
        let truth = map.toks[k].anchor.expect("an anchor");
        let line = map.toks[k].line;
        let one = |i: usize| i != k;
        let off_line = |i: usize| map.toks[i].line != line;
        for (scenario, usable, find) in [
            ("one", &one as &dyn Fn(usize) -> bool, true),
            ("line", &off_line, true),
            ("one-nf", &one, false),
            ("line-nf", &off_line, false),
        ] {
            let p = map.place_by(k, usable, find);
            let crop = clip(&p.crop, map.w, map.h);
            let r = out.rows.entry((scenario, p.class)).or_default();
            r.n += 1;
            r.crop_has += usize::from(contains(&crop, &truth));
            r.over_cap += usize::from(crop.height > CAP * map.h + 1.0);
            r.capped += usize::from(p.capped);
            r.capped_has += usize::from(p.capped && contains(&crop, &truth));
            if let Some(m) = p.mark {
                r.marked += 1;
                r.mark_overlaps += usize::from(overlaps(&m, &truth));
                let (cx, cy) = (truth.x + truth.width / 2.0, truth.y + truth.height / 2.0);
                r.mark_centre += usize::from(cx >= m.x && cx <= m.right() && cy >= m.y && cy <= m.bottom());
                r.mark_exact += usize::from(rounded(&m) == rounded(&truth));
                r.width_ratio += m.width / truth.width.max(1.0);
            }
        }
    }
    out
}
