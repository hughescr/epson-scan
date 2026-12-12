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
//! 2. *on a located line*: an anchor on the token's own reference line. When
//!    the Vision words on the anchor's row between it and the next anchor of
//!    the line (or the row's end) are exactly as many as the reference's
//!    tokens there, the token's word is the one at its place among them
//!    ([`PageMap::on_row`]). Otherwise its span is estimated from its
//!    character offset: interpolated between the anchors before and after it
//!    when they are on one row in that order, else extrapolated from the
//!    nearer one at that anchor's width per character. Only that word or span
//!    is outlined, with the anchors on its row.
//! 3. *between located words*: no anchor on its line, and the nearest
//!    anchors before and after it in reading order bracket a place on the
//!    page ([`PageMap::bracket`]): the earlier on a row above the later's;
//!    in one column (their Vision lines overlap side by side), or, for a
//!    token that is not tabular by its own flags, the later's line starting
//!    further left (a row read across into the next); at most [`ROW_SLACK`]
//!    more rows of Vision lines between them in their column than the
//!    reference has lines between them, and at most [`MAX_ROWS`]; the two at
//!    most [`CAP`] of the page's height apart. The *zone* outlined is the
//!    rest of the earlier anchor's
//!    row, the Vision lines between the two rows, and the start of the later
//!    anchor's row.
//! 4. *no reliable location* ([`Class::Unplaced`]): anchors on the page, but
//!    none of the above holds (why: [`Doubt`]): an anchor on one side only;
//!    two on one row although the text puts a line between them; the later
//!    above the earlier; in different columns; too far apart; no Vision lines
//!    to check them against. The whole page, nothing outlined. *Cannot be
//!    located* ([`Class::Whole`]): the page has no anchor; the whole page.
//!
//! [`check`] measures the methods on the anchors themselves: each anchor
//! placed as if its box were unknown (leave-one-out for classes 1 and 2, and
//! with every anchor of its reference line left out for class 3), against
//! its true box. The rules of class 3 are those that check measures
//! reliable: a zone from one anchor alone, or between two anchors on one row,
//! held the true word too seldom to be shown.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use scand::vision::{self, Rect};
use serde_json::Value;

use crate::consensus;
use crate::geometry;
use crate::reference::{context_crop, row_order};

/// The tallest stretch of the page two anchors may bracket (class 3), as a
/// share of the page's height.
pub const CAP: f64 = 0.25;
/// Class 3: at most this many more rows of Vision lines between the two
/// anchors than the reference has lines between them.
pub const ROW_SLACK: usize = 1;
/// Class 3: at most this many rows of Vision lines between the two anchors
/// (a taller zone is no help to find the token in).
pub const MAX_ROWS: usize = 6;

/// How an item is located, best first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// Its own Vision word, confirmed by its neighbours.
    Exact,
    /// Vision's word for it, found between the anchors around it.
    Found,
    /// On a reference line with an anchor: its word or span estimated.
    Line,
    /// In a zone bracketed by anchors.
    Region,
    /// Anchors on the page, but none places it: the whole page.
    Unplaced,
    /// No anchor on the page: the whole page.
    Whole,
}

impl Class {
    pub const ALL: [Self; 6] = [Self::Exact, Self::Found, Self::Line, Self::Region, Self::Unplaced, Self::Whole];

    pub fn key(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Found => "found",
            Self::Line => "line",
            Self::Region => "region",
            Self::Unplaced => "unplaced",
            Self::Whole => "whole",
        }
    }

    /// The class the page names, 1 (exact) to 4 (no location).
    pub fn rank(self) -> u8 {
        match self {
            Self::Exact | Self::Found => 1,
            Self::Line => 2,
            Self::Region => 3,
            Self::Unplaced | Self::Whole => 4,
        }
    }

    /// Whether the page outlines a place for it (classes 1 to 3).
    pub fn located(self) -> bool {
        self.rank() < 4
    }
}

/// Why the anchors around a token place nothing ([`Class::Unplaced`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Doubt {
    /// The later anchor is above the earlier.
    Order,
    /// The two on one row, although the reference has a line between them.
    Row,
    /// In different columns (for a tabular token, any two lines that do not
    /// overlap side by side).
    Column,
    /// More rows between them than the reference has lines, or further
    /// apart than [`CAP`].
    Far,
    /// An anchor on one side only.
    OneSide,
    /// No Vision lines on the page to check them against.
    NoLines,
    /// The place found lies outside the page's image.
    Outside,
}

impl Doubt {
    pub fn key(self) -> &'static str {
        match self {
            Self::Order => "out of order",
            Self::Row => "one row",
            Self::Column => "other column",
            Self::Far => "far apart",
            Self::OneSide => "one side only",
            Self::NoLines => "no Vision lines",
            Self::Outside => "outside the image",
        }
    }
}

/// Where an item is shown (page pixels).
#[derive(Debug, Clone, PartialEq)]
pub struct Placed {
    pub class: Class,
    /// The part of the page shown (not yet clipped to the page).
    pub crop: Rect,
    /// The token: its word (exact, found, a word on its row) or its
    /// estimated span (line).
    pub mark: Option<Rect>,
    /// Class 3: the zone it lies in, in pieces.
    pub zone: Vec<Rect>,
    /// The anchors outlined in the crop (token index, box).
    pub anchors: Vec<(usize, Rect)>,
    /// The anchors it was placed from, before and after it (named on the
    /// page).
    pub around: [Option<usize>; 2],
    /// [`Class::Unplaced`]: why.
    pub doubt: Option<Doubt>,
    /// Exact or found: the Vision word.
    pub word: Option<usize>,
    /// The class and outline the page's earlier location rules gave this
    /// token when they outlined a word or a span (classes 1 and 2); `None`
    /// when they outlined neither. Tells whether a "wrong place shown"
    /// ruling made on such a page saw another place.
    pub earlier: Option<(Class, Rect)>,
}

struct Tk {
    chars: usize,
    /// The text Vision gave this token, if any.
    vision: Option<String>,
    line: usize,
    in_text: bool,
    anchor: Option<Rect>,
    stored_crop: Option<Rect>,
    /// The anchor's Vision word.
    vw: Option<usize>,
    /// Tabular by the token's own flags: rebuilt-row support, line order
    /// uncertain, or another token of its line with rebuilt-row support.
    tabular: bool,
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
    /// Whether the page's size is known (from its image or its geometry).
    pub sized: bool,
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

fn centre_y(r: &Rect) -> f64 {
    r.y + r.height / 2.0
}

/// How far two rectangles overlap side by side (negative: the gap).
fn overlap_x(a: &Rect, b: &Rect) -> f64 {
    a.right().min(b.right()) - a.x.max(b.x)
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

/// Whether `r` holds the centre of `of`.
fn holds_centre(r: &Rect, of: &Rect) -> bool {
    let (cx, cy) = (of.x + of.width / 2.0, centre_y(of));
    cx >= r.x && cx <= r.right() && cy >= r.y && cy <= r.bottom()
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

/// Boxes grouped into rows (top to bottom; a box joins the row whose first
/// box it shares a row with): each row's union.
fn rows_of(mut boxes: Vec<Rect>) -> Vec<Rect> {
    boxes.sort_by(|a, b| centre_y(a).total_cmp(&centre_y(b)));
    let mut rows: Vec<(Rect, Rect)> = Vec::new();
    for b in boxes {
        match rows.last_mut() {
            Some((first, all)) if same_row(first, &b) => *all = union(all, &b),
            _ => rows.push((b, b)),
        }
    }
    rows.into_iter().map(|(_, all)| all).collect()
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
        let flag = |t: &Value, key: &str| t.get(key).and_then(Value::as_bool).unwrap_or(false);
        let rebuilt_on_line: Vec<usize> = lines
            .iter()
            .map(|r| r.clone().filter(|&i| flag(&toks[i], "in_text") && flag(&toks[i], "rebuilt_support")).count())
            .collect();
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
                let own_rebuilt = usize::from(flag(t, "in_text") && flag(t, "rebuilt_support"));
                Tk {
                    chars: text.chars().count().max(1),
                    vision: vision_text(t),
                    line: line_of[i],
                    in_text: flag(t, "in_text"),
                    anchor,
                    stored_crop: t.get("crop").and_then(rect_of),
                    vw,
                    tabular: flag(t, "rebuilt_support")
                        || flag(t, "order_uncertain")
                        || rebuilt_on_line[line_of[i]] > own_rebuilt,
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
        Self { w, h, sized: size.is_some() || page.is_some(), toks: tks, vis, prev, next, owner, lines }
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
        v.lines
            .iter()
            .enumerate()
            .filter(|(_, l)| holds_centre(l, &m))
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

    /// The whole page, nothing outlined: no anchor on the page (`doubt`
    /// `None`), or anchors that place nothing.
    fn whole(&self, around: [Option<usize>; 2], doubt: Option<Doubt>) -> Placed {
        Placed {
            class: if doubt.is_some() { Class::Unplaced } else { Class::Whole },
            crop: Rect { x: 0.0, y: 0.0, width: self.w, height: self.h },
            mark: None,
            zone: Vec::new(),
            anchors: Vec::new(),
            around,
            doubt,
            word: None,
            earlier: None,
        }
    }

    /// The same item with no reliable location (the place found lies
    /// outside the page's image).
    pub fn unplaced(&self, p: &Placed, doubt: Doubt) -> Placed {
        Placed { earlier: p.earlier, ..self.whole(p.around, Some(doubt)) }
    }

    /// Place token `k` with the anchors `usable` says may be used.
    pub fn place(&self, k: usize, usable: &dyn Fn(usize) -> bool) -> Placed {
        self.place_by(k, usable, true)
    }

    /// The anchors of `xs` that lie on the row of `r` and inside `crop`.
    fn on_row_of(&self, xs: &[Option<usize>], r: &Rect, crop: &Rect) -> Vec<(usize, Rect)> {
        let crop = clip(crop, self.w, self.h);
        xs.iter()
            .flatten()
            .filter_map(|&i| self.toks[i].anchor.map(|b| (i, b)))
            .filter(|(_, b)| same_row(b, r) && contains(&crop, b))
            .collect()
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
                zone: Vec::new(),
                anchors: Vec::new(),
                around: [None, None],
                doubt: None,
                word: t.vw,
                earlier: Some((Class::Exact, b)),
            };
        }
        let before = self.nearest(k, true, usable);
        let after = self.nearest(k, false, usable);
        if let Some(j) = self.found(k, before, after, usable).filter(|_| find) {
            let v = self.vis.as_ref().expect("a found word has geometry");
            let crop = self.crop_of(&v.src_box[j]);
            return Placed {
                class: Class::Found,
                crop,
                mark: Some(v.word[j]),
                zone: Vec::new(),
                anchors: self.on_row_of(&[before, after], &v.word[j], &crop),
                around: [before, after],
                doubt: None,
                word: Some(j),
                earlier: Some((Class::Found, v.word[j])),
            };
        }
        let la = before.filter(|&a| self.toks[a].line == t.line);
        let rb = after.filter(|&b| self.toks[b].line == t.line);
        if la.is_some() || rb.is_some() {
            let span = self.on_line(k, la, rb);
            let (mark, word) = match self.on_row(k, la, rb, usable) {
                Some(j) => {
                    let v = self.vis.as_ref().expect("a word on the row has geometry");
                    (v.word[j], Some(j))
                }
                None => (span, None),
            };
            let crop = self.crop_of(&mark);
            return Placed {
                class: Class::Line,
                crop,
                mark: Some(mark),
                zone: Vec::new(),
                anchors: self.on_row_of(&[la, rb], &mark, &crop),
                around: [la, rb],
                doubt: None,
                word,
                earlier: Some((Class::Line, span)),
            };
        }
        match (before, after) {
            (None, None) => self.whole([None, None], None),
            (Some(a), Some(b)) => match self.bracket(k, a, b) {
                Ok(zone) => self.region(zone, [Some(a), Some(b)], &[a, b]),
                Err(doubt) => self.whole([Some(a), Some(b)], Some(doubt)),
            },
            (Some(_), None) | (None, Some(_)) => self.whole([before, after], Some(Doubt::OneSide)),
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

    /// Token `k`'s Vision word on its anchor's row, by its place: the Vision
    /// words on the row of anchor `la` after it (up to anchor `rb` when that
    /// is on the same row after it, else to the row's end), or of `rb`
    /// before it, are exactly as many as the reference's tokens there (on
    /// the token's line); the one at the token's place, when no usable
    /// anchor owns it.
    fn on_row(&self, k: usize, la: Option<usize>, rb: Option<usize>, usable: &dyn Fn(usize) -> bool) -> Option<usize> {
        let v = self.vis.as_ref()?;
        let counted = |i: usize| self.toks[i].in_text || i == k;
        let line = self.lines[self.toks[k].line].clone();
        let free = |j: usize| self.owner[j].is_none_or(|o| o == k || !usable(o));
        // The row's words from anchor word `from` on, one way, up to `to`.
        let walk = |from: usize, forward: bool, to: Option<usize>| -> Option<Vec<usize>> {
            let at = v.row_pos[from];
            let mut out = Vec::new();
            let mut p = at;
            loop {
                let step = if forward { Some(p + 1).filter(|&p| p < v.row.len()) } else { p.checked_sub(1) };
                let Some(q) = step else { return to.is_none().then_some(out) };
                p = q;
                let j = v.row[p];
                if Some(j) == to {
                    return Some(out);
                }
                if !same_row(&v.word[j], &v.word[from]) {
                    return to.is_none().then_some(out);
                }
                out.push(j);
            }
        };
        let pick = |words: Vec<usize>, toks: Vec<usize>| -> Option<usize> {
            let at = toks.iter().position(|&i| i == k)?;
            (words.len() == toks.len()).then(|| words[at]).filter(|&j| free(j))
        };
        let wa = la.and_then(|a| self.toks[a].vw);
        let wb = rb.and_then(|b| self.toks[b].vw);
        match (la, wa, rb, wb) {
            (Some(a), Some(ja), Some(b), Some(jb)) if same_row(&v.word[ja], &v.word[jb]) && v.row_pos[ja] < v.row_pos[jb] => {
                pick(walk(ja, true, Some(jb))?, (a + 1..b).filter(|&i| counted(i)).collect())
            }
            (Some(a), Some(ja), _, _) if rb.is_none() => {
                pick(walk(ja, true, None)?, (a + 1..line.end).filter(|&i| counted(i)).collect())
            }
            (_, _, Some(b), Some(jb)) if la.is_none() => {
                let mut words = walk(jb, false, None)?;
                words.reverse();
                pick(words, (line.start..b).filter(|&i| counted(i)).collect())
            }
            _ => None,
        }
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

    /// Anchor `i`'s Vision line (its own box without geometry).
    fn line_box(&self, i: usize) -> Rect {
        let a = self.toks[i].anchor.expect("an anchor");
        self.vis.as_ref().zip(self.toks[i].vw).map_or(a, |(v, j)| v.src_box[j])
    }

    /// The line height near anchors `xs`.
    fn line_height(&self, xs: &[usize]) -> f64 {
        let lh = xs.iter().filter_map(|&i| self.toks[i].anchor).map(|r| r.height).fold(0.0, f64::max);
        if lh > 0.0 { lh } else { 0.012 * self.h }
    }

    /// Vision's lines no taller than four line heights, with `keep`.
    fn lines_where(&self, lh: f64, keep: impl Fn(&Rect) -> bool) -> Vec<Rect> {
        self.vis.as_ref().map_or_else(Vec::new, |v| v.lines.iter().filter(|l| l.height <= 4.0 * lh && keep(l)).copied().collect())
    }

    /// Class 3: the zone between anchor `a` (before token `k`) and `b`
    /// (after it), when they bracket a place (see the module docs).
    fn bracket(&self, k: usize, a: usize, b: usize) -> Result<Vec<Rect>, Doubt> {
        let (ra, rb) = (self.toks[a].anchor.expect("an anchor"), self.toks[b].anchor.expect("an anchor"));
        if self.vis.is_none() {
            return Err(Doubt::NoLines);
        }
        if same_row(&ra, &rb) {
            return Err(Doubt::Row);
        }
        if centre_y(&rb) < centre_y(&ra) {
            return Err(Doubt::Order);
        }
        if rb.bottom() - ra.y > CAP * self.h {
            return Err(Doubt::Far);
        }
        let lh = self.line_height(&[a, b]);
        let (la, lb) = (self.line_box(a), self.line_box(b));
        // One column; or, outside tables, a row read across into the next
        // (the later anchor's line starts further left); else another column.
        let column = overlap_x(&la, &lb) > 0.0;
        let (x0, x1) = if column {
            (la.x.min(lb.x), la.right().max(lb.right()))
        } else if lb.x < la.x && !self.toks[k].tabular {
            (0.0, self.w)
        } else {
            return Err(Doubt::Column);
        };
        let between =
            |l: &Rect| !same_row(l, &ra) && !same_row(l, &rb) && centre_y(l) > centre_y(&ra) && centre_y(l) < centre_y(&rb);
        // Reference lines strictly between theirs (the token's among them),
        // against the rows of Vision lines between them in their column.
        let ref_lines = self.toks[b].line.saturating_sub(self.toks[a].line + 1).max(1);
        let side = |l: &Rect| l.right() > x0 && l.x < x1;
        let rows = rows_of(self.lines_where(lh, |l| side(l) && between(l))).len();
        if rows > ref_lines + ROW_SLACK || rows > MAX_ROWS {
            return Err(Doubt::Far);
        }
        // The rest of the earlier anchor's row, the rows between (the page's
        // width), the start of the later anchor's row.
        let tail = self
            .lines_where(lh, |l| same_row(l, &ra) && l.right() > ra.right() + 1.0)
            .into_iter()
            .reduce(|p, q| union(&p, &q))
            .map(|l| Rect {
                x: ra.right(),
                y: l.y.min(ra.y),
                width: l.right() - ra.right(),
                height: l.bottom().max(ra.bottom()) - l.y.min(ra.y),
            });
        let mid = self.lines_where(lh, between).into_iter().reduce(|p, q| union(&p, &q));
        let head =
            self.lines_where(lh, |l| same_row(l, &rb) && l.x < rb.x - 1.0).into_iter().reduce(|p, q| union(&p, &q)).map(|l| {
                Rect { x: l.x, y: l.y.min(rb.y), width: rb.x - l.x, height: l.bottom().max(rb.bottom()) - l.y.min(rb.y) }
            });
        let zone: Vec<Rect> = tail.into_iter().chain(mid).chain(head).collect();
        if zone.is_empty() {
            // The end of one line and the start of the next, nothing between:
            // a strip after the one and before the other.
            return Ok(vec![
                Rect { x: ra.right(), y: ra.y, width: lh, height: ra.height },
                Rect { x: rb.x - lh, y: rb.y, width: lh, height: rb.height },
            ]);
        }
        Ok(zone)
    }

    /// A class 3 placement: `zone` outlined, the anchors `xs` too.
    fn region(&self, zone: Vec<Rect>, around: [Option<usize>; 2], xs: &[usize]) -> Placed {
        let anchors: Vec<(usize, Rect)> = xs.iter().filter_map(|&i| self.toks[i].anchor.map(|r| (i, r))).collect();
        let all = zone.iter().chain(anchors.iter().map(|(_, r)| r)).copied().reduce(|p, q| union(&p, &q)).expect("a zone");
        Placed {
            class: Class::Region,
            crop: self.crop_of(&all),
            mark: None,
            zone,
            anchors,
            around,
            doubt: None,
            word: None,
            earlier: None,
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
    /// Items with a zone (class 3), and of those the zone holds the true
    /// box's centre.
    pub zoned: usize,
    pub zone_has: usize,
}

impl CheckRow {
    fn add(&mut self, o: &Self) {
        self.n += o.n;
        self.crop_has += o.crop_has;
        self.marked += o.marked;
        self.mark_overlaps += o.mark_overlaps;
        self.mark_centre += o.mark_centre;
        self.mark_exact += o.mark_exact;
        self.width_ratio += o.width_ratio;
        self.zoned += o.zoned;
        self.zone_has += o.zone_has;
    }
}

/// The location check: per scenario (`one`: the anchor alone left out;
/// `line`: every anchor of its reference line left out), class and whether
/// the anchor is tabular (its own flags or a grid row, [`super::table`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Check {
    pub rows: BTreeMap<(&'static str, bool, Class), CheckRow>,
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
             -nf = the same without looking for Vision's word (classes 2 and 3 measured on their own);\n\
             table = anchors in tabular content, other = the rest.\n\
             crop% = true box inside the crop; mark: overlaps% / holds its centre% / is the true box% (found) /\n\
             mean width over the true box's; zone% = the class 3 zone holds the true box's centre",
            self.pages, self.pages_with_geometry
        );
        let _ = writeln!(
            s,
            "  {:<7} {:<5} {:<8} {:>8} {:>7} {:>8} {:>9} {:>8} {:>8} {:>7} {:>7}",
            "left", "", "class", "n", "crop%", "marked", "overlap%", "centre%", "exact%", "width", "zone%"
        );
        for scenario in ["one", "line", "one-nf", "line-nf"] {
            for tab in [false, true] {
                let mut all = CheckRow::default();
                for c in Class::ALL {
                    let Some(r) = self.rows.get(&(scenario, tab, c)) else { continue };
                    all.add(r);
                    let _ = writeln!(
                        s,
                        "  {:<7} {:<5} {:<8} {:>8} {:>7} {:>8} {:>9} {:>8} {:>8} {:>7} {:>7}",
                        scenario,
                        if tab { "table" } else { "other" },
                        c.key(),
                        r.n,
                        pct(r.crop_has, r.n),
                        r.marked,
                        pct(r.mark_overlaps, r.marked),
                        pct(r.mark_centre, r.marked),
                        if matches!(c, Class::Found | Class::Line) { pct(r.mark_exact, r.marked) } else { "-".to_owned() },
                        if r.marked == 0 { "-".to_owned() } else { format!("{:.2}", r.width_ratio / r.marked as f64) },
                        pct(r.zone_has, r.zoned)
                    );
                }
                let _ = writeln!(
                    s,
                    "  {:<7} {:<5} {:<8} {:>8} {:>7}",
                    scenario,
                    if tab { "table" } else { "other" },
                    "all",
                    all.n,
                    pct(all.crop_has, all.n)
                );
            }
        }
        s
    }
}

/// The location check of one page (see the module docs).
pub fn check(map: &PageMap) -> Check {
    let mut out = Check { pages: 1, pages_with_geometry: usize::from(map.has_geometry()), ..Check::default() };
    let vlines: Vec<Rect> = map.vision_lines().map(<[Rect]>::to_vec).unwrap_or_default();
    let words: Vec<usize> = map.line_texts().iter().map(Vec::len).collect();
    for k in map.anchored() {
        let truth = map.toks[k].anchor.expect("an anchor");
        let line = map.toks[k].line;
        let tab = map.toks[k].tabular || map.src_of(k, None).is_some_and(|s| super::table::grid_row(&vlines, &words, s));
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
            let r = out.rows.entry((scenario, tab, p.class)).or_default();
            r.n += 1;
            r.crop_has += usize::from(contains(&crop, &truth));
            if let Some(m) = p.mark {
                r.marked += 1;
                r.mark_overlaps += usize::from(overlaps(&m, &truth));
                r.mark_centre += usize::from(holds_centre(&m, &truth));
                r.mark_exact += usize::from(rounded(&m) == rounded(&truth));
                r.width_ratio += m.width / truth.width.max(1.0);
            }
            if !p.zone.is_empty() {
                r.zoned += 1;
                r.zone_has += usize::from(p.zone.iter().any(|z| holds_centre(z, &truth)));
            }
        }
    }
    out
}
