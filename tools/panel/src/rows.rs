//! Geometric rows: Apple Vision's and PaddleOCR-VL's readings rebuilt row by
//! row where scand's layout step cut a table into column blocks. Pure logic:
//! no I/O.
//!
//! Vision's reading lists the page block by block (scand's layout: a table
//! whose columns stand far apart becomes one block per column, read down
//! each column in turn), and PaddleOCR-VL reads one crop per such block. The
//! hosted readers write each table row as one line. In block order a row's
//! cells are scattered over the reading, so the alignment cannot pair them
//! with the row, and a cell's place would be chosen by its value.
//!
//! # Bands, rows and junctions
//!
//! A *band* is a set of layout blocks joined by lines on one row (vertical
//! overlap of at least half the smaller height, [`same_row`]); a block with
//! no such neighbour is a band of its own. A band is looked at only when
//! every line of it has a box. Its *skew* is the median slope between the
//! centres of lines of different blocks that share a row (more than
//! [`MAX_SKEW`]: the band is left as it is); the boxes are then corrected for
//! it, and the lines grouped into rows (by corrected centre, each line
//! joining the row whose first line it shares a row with). The band's boxes
//! must form consistent rows: each line shares a row with its own row's
//! first line only, the lines of a row do not overlap side by side by more
//! than [`OVERLAP_TOL`] of the narrower, and their heights differ by at most
//! [`HEIGHT_RATIO`] times; otherwise the band is *rejected* and left as it
//! is.
//!
//! A *junction* is where one line of a row ends and the next one to its
//! right begins: the last word of the one and the first word of the other.
//! A junction is *joined* only when (a) readers of at least
//! [`CONFIRM_FAMILIES`] distinct families among OvisOCR2, Claude and OpenAI
//! (never Vision or PaddleOCR-VL, and sibling readers of one family count
//! once) have its two words next to each other on one line, and (b) the two
//! lines' baselines, corrected for the skew, are within [`BASELINE_TOL`] of
//! the smaller height. Each junction is decided on its own: a row is joined
//! only across its joined junctions, and every other line stays as stored.
//! Two columns of prose share rows too, but no reader writes a line of one
//! column on into the other, so their junctions are not joined.
//!
//! # The rebuilt reading
//!
//! Lines joined by junctions become one line (left to right, the union of
//! their boxes), written where the first of them stood in the reading;
//! every other line keeps its place, text and box. The tokens of a joined
//! line are marked *rebuilt* ([`crate::reading::Tok::rebuilt`]): which words
//! share that row came from other readers' lines, so the consensus counts
//! each token's text as the reader's own but never treats the line's order
//! or composition as independent evidence (see [`crate::consensus`]).
//!
//! # PaddleOCR-VL
//!
//! PaddleOCR-VL's stored reading is the block readings joined in block order
//! with a blank line between them, without boxes. It is mapped back to
//! Vision's blocks ([`paddle_lines`]) only when the reading splits at blank
//! lines into exactly as many parts as the page has blocks with words and
//! the parts together are the reading token for token. Within a block, each
//! PaddleOCR-VL line gets the box of the Vision line it is most alike (the
//! share of characters in common, spaces aside) when that likeness is at
//! least [`MATCH_MIN`], beats every other Vision line of the block by
//! [`MATCH_MARGIN`], and no other PaddleOCR-VL line picks the same Vision
//! line; any other line gets no box (so its band is not rebuilt). The
//! mapping reads Vision's text: when Vision is held out (leave-one-out),
//! PaddleOCR-VL is used as stored ([`crate::reference::linear_inputs`]).

use std::collections::{HashMap, HashSet};

use scand::layout;
use scand::vision;

use crate::consensus::{FAMILY_OF, LineBox, PADDLE, VISION, same_row};
use crate::reading::Reading;

/// The fewest distinct families whose lines confirm a junction.
pub const CONFIRM_FAMILIES: usize = 2;
/// The steepest skew (rise over run) a band may have.
pub const MAX_SKEW: f64 = 0.1;
/// The most two joined lines' corrected baselines may differ, as a share of
/// the smaller height.
pub const BASELINE_TOL: f64 = 0.5;
/// The most two lines of one row may overlap side by side, as a share of the
/// narrower.
pub const OVERLAP_TOL: f64 = 0.25;
/// The most the heights of a row's lines may differ, as a ratio.
pub const HEIGHT_RATIO: f64 = 2.0;
/// The least likeness of a PaddleOCR-VL line to the Vision line whose box it
/// gets.
pub const MATCH_MIN: f64 = 0.5;
/// How much more alike that Vision line must be than any other of its block.
pub const MATCH_MARGIN: f64 = 0.1;

/// A reading line's block (scand's layout) and box, when known.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineGeo {
    pub block: usize,
    pub bbox: Option<LineBox>,
}

/// Counts over rebuilt readings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Readings looked at, and of those with a joined junction.
    pub readings: u64,
    pub rebuilt: u64,
    /// Bands with at least one junction, of those rejected by their geometry,
    /// and with a joined junction.
    pub bands: u64,
    pub rejected: u64,
    pub row_bands: u64,
    /// Junctions in bands looked at, and of those joined.
    pub junctions: u64,
    pub confirmed: u64,
    /// Lines in, lines out (all readings looked at).
    pub lines_in: u64,
    pub lines_out: u64,
}

impl Stats {
    pub fn add(&mut self, o: &Self) {
        self.readings += o.readings;
        self.rebuilt += o.rebuilt;
        self.bands += o.bands;
        self.rejected += o.rejected;
        self.row_bands += o.row_bands;
        self.junctions += o.junctions;
        self.confirmed += o.confirmed;
        self.lines_in += o.lines_in;
        self.lines_out += o.lines_out;
    }
}

/// Pairs of words next to each other on a line, with the families (bit per
/// family) of the readers that have each pair.
#[derive(Debug, Clone, Default)]
pub struct Bigrams(HashMap<(String, String), u8>);

impl Bigrams {
    /// From readings `(reader, reading)`; Vision's and PaddleOCR-VL's are
    /// never evidence.
    pub fn of<'a>(readings: impl Iterator<Item = (usize, &'a Reading)>) -> Self {
        let mut map: HashMap<(String, String), u8> = HashMap::new();
        for (r, rd) in readings.filter(|(r, _)| *r != VISION && *r != PADDLE) {
            let fam = 1_u8 << FAMILY_OF[r];
            let mut mine: HashSet<(&str, &str)> = HashSet::new();
            for l in &rd.lines {
                for w in rd.toks[l.clone()].windows(2) {
                    mine.insert((&w[0].text, &w[1].text));
                }
            }
            for (a, b) in mine {
                *map.entry((a.to_owned(), b.to_owned())).or_default() |= fam;
            }
        }
        Self(map)
    }

    /// How many families have `a` then `b` on one line.
    pub fn families(&self, a: &str, b: &str) -> usize {
        self.0.get(&(a.to_owned(), b.to_owned())).map_or(0, |m| m.count_ones() as usize)
    }
}

/// A reading rebuilt into rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Rebuilt {
    pub reading: Reading,
    /// Per line of `reading`: its box (NaN where unknown).
    pub boxes: Vec<LineBox>,
    /// Per word of `reading`: its index in the original reading.
    pub order: Vec<usize>,
    pub stats: Stats,
}

const UNKNOWN: LineBox = [f64::NAN; 4];

fn union(a: &LineBox, b: &LineBox) -> LineBox {
    let (x0, y0) = (a[0].min(b[0]), a[1].min(b[1]));
    let (x1, y1) = ((a[0] + a[2]).max(b[0] + b[2]), (a[1] + a[3]).max(b[1] + b[3]));
    [x0, y0, x1 - x0, y1 - y0]
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn centre(b: &LineBox) -> (f64, f64) {
    (b[0] + b[2] / 2.0, b[1] + b[3] / 2.0)
}

/// The median slope between the centres of `lines` of different blocks that
/// share a row with each other and with no other line of each other's block
/// (0 with none); `None` if steeper than [`MAX_SKEW`]. A line on one row with
/// two lines of another block says nothing about the skew.
fn skew(lines: &[usize], bx: &[LineBox], geo: &[LineGeo]) -> Option<f64> {
    let partners =
        |a: usize, block: usize| lines.iter().filter(|&&o| o != a && geo[o].block == block && same_row(&bx[a], &bx[o])).count();
    let mut slopes: Vec<f64> = Vec::new();
    for (k, &a) in lines.iter().enumerate() {
        for &b in &lines[k + 1..] {
            let ((xa, ya), (xb, yb)) = (centre(&bx[a]), centre(&bx[b]));
            if geo[a].block != geo[b].block
                && same_row(&bx[a], &bx[b])
                && (xb - xa).abs() > 1.0
                && partners(a, geo[b].block) == 1
                && partners(b, geo[a].block) == 1
            {
                slopes.push((yb - ya) / (xb - xa));
            }
        }
    }
    if slopes.is_empty() {
        return Some(0.0);
    }
    slopes.sort_by(f64::total_cmp);
    let m = slopes[slopes.len() / 2];
    (m.abs() <= MAX_SKEW).then_some(m)
}

/// The band's rows, left to right (by corrected boxes `cb`), or `None` when
/// the boxes do not form consistent rows (see the module docs).
fn band_rows(lines: &[usize], cb: &[LineBox]) -> Option<Vec<Vec<usize>>> {
    let mut sorted = lines.to_vec();
    sorted.sort_by(|&a, &b| centre(&cb[a]).1.total_cmp(&centre(&cb[b]).1).then(a.cmp(&b)));
    let mut rows: Vec<Vec<usize>> = Vec::new();
    for l in sorted {
        match rows.last_mut() {
            Some(row) if same_row(&cb[row[0]], &cb[l]) => row.push(l),
            _ => rows.push(vec![l]),
        }
    }
    for row in &mut rows {
        row.sort_by(|&a, &b| cb[a][0].total_cmp(&cb[b][0]).then(a.cmp(&b)));
    }
    for (k, row) in rows.iter().enumerate() {
        for &l in row {
            // One row only.
            if rows.iter().enumerate().any(|(j, other)| j != k && same_row(&cb[other[0]], &cb[l])) {
                return None;
            }
        }
        for w in row.windows(2) {
            let (a, b) = (&cb[w[0]], &cb[w[1]]);
            let overlap = (a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0]);
            if overlap > OVERLAP_TOL * a[2].min(b[2]) {
                return None;
            }
        }
        let (lo, hi) = row.iter().fold((f64::MAX, 0.0_f64), |(lo, hi), &l| (lo.min(cb[l][3]), hi.max(cb[l][3])));
        if hi > HEIGHT_RATIO * lo.max(1.0) {
            return None;
        }
    }
    Some(rows)
}

/// Rebuild reading `r` into rows (see the module docs); `geo` holds one
/// entry per line of `r` (otherwise `r` is returned as it is).
pub fn linearise(r: &Reading, geo: &[LineGeo], evidence: &Bigrams) -> Rebuilt {
    let n = r.lines.len();
    let mut stats = Stats { readings: 1, lines_in: n as u64, ..Stats::default() };
    let same = |stats: Stats| Rebuilt {
        reading: r.clone(),
        boxes: (0..n).map(|l| geo.get(l).and_then(|g| g.bbox).unwrap_or(UNKNOWN)).collect(),
        order: (0..r.len()).collect(),
        stats: Stats { lines_out: n as u64, ..stats },
    };
    if geo.len() != n || n < 2 {
        return same(stats);
    }
    // Bands: blocks joined by lines on one row.
    let mut ids: HashMap<usize, usize> = HashMap::new();
    for g in geo {
        let k = ids.len();
        ids.entry(g.block).or_insert(k);
    }
    let mut parent: Vec<usize> = (0..ids.len()).collect();
    let bx: Vec<Option<LineBox>> = geo.iter().map(|g| g.bbox.filter(|b| b.iter().all(|v| v.is_finite()))).collect();
    let mut by_y: Vec<usize> = (0..n).filter(|&l| bx[l].is_some()).collect();
    by_y.sort_by(|&a, &b| bx[a].map_or(0.0, |x| x[1]).total_cmp(&bx[b].map_or(0.0, |x| x[1])));
    for (k, &a) in by_y.iter().enumerate() {
        let Some(ba) = bx[a] else { continue };
        for &b in &by_y[k + 1..] {
            let Some(bb) = bx[b] else { continue };
            if bb[1] > ba[1] + ba[3] {
                break;
            }
            if geo[a].block != geo[b].block && same_row(&ba, &bb) {
                let (x, y) = (find(&mut parent, ids[&geo[a].block]), find(&mut parent, ids[&geo[b].block]));
                parent[x] = y;
            }
        }
    }
    let band_of: Vec<usize> = (0..n).map(|l| find(&mut parent, ids[&geo[l].block])).collect();
    let mut bands: HashMap<usize, Vec<usize>> = HashMap::new();
    for (l, &band) in band_of.iter().enumerate() {
        bands.entry(band).or_default().push(l);
    }
    // Junctions, each decided on its own; joined lines share a group.
    let words = |l: usize| &r.toks[r.lines[l].clone()];
    let mut group: Vec<usize> = (0..n).collect();
    let mut cbox: Vec<LineBox> = vec![UNKNOWN; n];
    let mut bands: Vec<(usize, Vec<usize>)> = bands.into_iter().collect();
    bands.sort_unstable();
    for (_, lines) in &bands {
        if lines.len() < 2 || lines.iter().any(|&l| bx[l].is_none()) {
            continue;
        }
        let raw: Vec<LineBox> = (0..n).map(|l| bx[l].unwrap_or(UNKNOWN)).collect();
        let rows = skew(lines, &raw, geo).and_then(|s| {
            for &l in lines {
                let b = raw[l];
                cbox[l] = [b[0], b[1] - s * centre(&b).0, b[2], b[3]];
            }
            band_rows(lines, &cbox)
        });
        let Some(rows) = rows else {
            stats.bands += 1;
            stats.rejected += 1;
            continue;
        };
        let (mut junctions, mut joined) = (0_u64, 0_u64);
        for row in rows.iter().filter(|row| row.len() >= 2) {
            for w in row.windows(2) {
                let (Some(a), Some(b)) = (words(w[0]).last(), words(w[1]).first()) else { continue };
                junctions += 1;
                let (ba, bb) = (&cbox[w[0]], &cbox[w[1]]);
                let baseline = ((ba[1] + ba[3]) - (bb[1] + bb[3])).abs() <= BASELINE_TOL * ba[3].min(bb[3]).max(1.0);
                if baseline && evidence.families(&a.text, &b.text) >= CONFIRM_FAMILIES {
                    joined += 1;
                    let (x, y) = (find(&mut group, w[0]), find(&mut group, w[1]));
                    group[y] = x;
                }
            }
        }
        if junctions == 0 {
            continue;
        }
        stats.bands += 1;
        stats.junctions += junctions;
        stats.confirmed += joined;
        stats.row_bands += u64::from(joined > 0);
    }
    let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
    for l in 0..n {
        let g = find(&mut group, l);
        members.entry(g).or_default().push(l);
    }
    if members.values().all(|m| m.len() < 2) {
        return same(stats);
    }
    stats.rebuilt = 1;
    let mut out = Reading::default();
    let mut boxes: Vec<LineBox> = Vec::new();
    let mut order: Vec<usize> = Vec::with_capacity(r.len());
    for l in 0..n {
        let g = find(&mut group, l);
        let mut ls = members[&g].clone();
        if ls.len() >= 2 && ls.iter().min() != Some(&l) {
            continue;
        }
        ls.sort_by(|&a, &b| cbox[a][0].total_cmp(&cbox[b][0]).then(a.cmp(&b)));
        let joined = ls.len() >= 2;
        let start = out.toks.len();
        let mut bbox: Option<LineBox> = None;
        for &m in &ls {
            for i in r.lines[m].clone() {
                let mut t = r.toks[i].clone();
                t.rebuilt = joined;
                out.toks.push(t);
                order.push(i);
            }
            bbox = match (bbox, bx[m]) {
                (Some(a), Some(b)) => Some(union(&a, &b)),
                (a, b) => a.or(b),
            };
        }
        if out.toks.len() > start {
            out.lines.push(start..out.toks.len());
            boxes.push(bbox.unwrap_or(UNKNOWN));
        }
    }
    stats.lines_out = out.lines.len() as u64;
    Rebuilt { reading: out, boxes, order, stats }
}

/// How alike two lines are: the characters in common (spaces aside) as a
/// share of the longer.
fn likeness(a: &str, b: &str) -> f64 {
    let mut bag: HashMap<char, i64> = HashMap::new();
    let (mut na, mut nb) = (0_usize, 0_usize);
    for c in a.chars().filter(|c| !c.is_whitespace()) {
        *bag.entry(c).or_default() += 1;
        na += 1;
    }
    let mut common = 0_usize;
    for c in b.chars().filter(|c| !c.is_whitespace()) {
        nb += 1;
        if let Some(k) = bag.get_mut(&c).filter(|k| **k > 0) {
            *k -= 1;
            common += 1;
        }
    }
    if na.max(nb) == 0 { 0.0 } else { common as f64 / na.max(nb) as f64 }
}

/// Vision's blocks with words, in layout order: per block its lines with
/// words (text, box).
pub fn vision_blocks(page: &vision::Page) -> Vec<(usize, Vec<(String, LineBox)>)> {
    let lay = layout::group_page(page, &layout::Options::default());
    lay.blocks
        .iter()
        .enumerate()
        .filter_map(|(k, b)| {
            let lines: Vec<(String, LineBox)> = b
                .lines
                .iter()
                .filter_map(|&i| page.lines.get(i))
                .filter(|l| !l.words.is_empty() || !l.text.trim().is_empty())
                .map(|l| (l.text.clone(), [l.bounds.x, l.bounds.y, l.bounds.width, l.bounds.height]))
                .collect();
            let words: usize = b.lines.iter().filter_map(|&i| page.lines.get(i)).map(|l| l.words.len()).sum();
            (words > 0).then_some((k, lines))
        })
        .collect()
}

/// Per line of `lines`, the index of the line of `vlines` it is uniquely
/// most alike (see the module docs).
fn unique_matches(lines: &[String], vlines: &[(String, LineBox)]) -> Vec<Option<usize>> {
    let best: Vec<Option<usize>> = lines
        .iter()
        .map(|t| {
            let mut sims: Vec<(f64, usize)> = vlines.iter().enumerate().map(|(j, (vt, _))| (likeness(t, vt), j)).collect();
            sims.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let (top, j) = *sims.first()?;
            let second = sims.get(1).map_or(0.0, |s| s.0);
            (top >= MATCH_MIN && top - second >= MATCH_MARGIN - 1e-9).then_some(j)
        })
        .collect();
    best.iter().map(|b| b.filter(|j| best.iter().filter(|x| **x == Some(*j)).count() == 1)).collect()
}

/// PaddleOCR-VL's reading `reading` (raw text `raw`) mapped to the blocks of
/// Vision's page (see the module docs): per line of `reading`, its block and
/// box when known. `None` when the reading does not split into the page's
/// blocks.
pub fn paddle_lines(raw: &str, reading: &Reading, page: &vision::Page) -> Option<Vec<LineGeo>> {
    let blocks = vision_blocks(page);
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    for line in raw.lines() {
        if line.trim().is_empty() {
            if !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    if parts.len() != blocks.len() {
        return None;
    }
    let mut out: Vec<LineGeo> = Vec::with_capacity(reading.lines.len());
    let mut at = 0;
    for (part, (block, vlines)) in parts.iter().zip(&blocks) {
        let pr = Reading::parse(part).ok()?;
        // The parts must be the reading, token for token and line for line.
        for l in &pr.lines {
            let whole = reading.lines.get(at)?;
            if whole.len() != l.len()
                || reading.toks[whole.clone()].iter().zip(&pr.toks[l.clone()]).any(|(a, b)| a.text != b.text)
            {
                return None;
            }
            at += 1;
        }
        let texts: Vec<String> =
            pr.lines.iter().map(|l| pr.toks[l.clone()].iter().map(|t| t.text.as_str()).collect::<Vec<_>>().join(" ")).collect();
        for m in unique_matches(&texts, vlines) {
            out.push(LineGeo { block: *block, bbox: m.map(|j| vlines[j].1) });
        }
    }
    (at == reading.lines.len()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(block: usize, x: f64, y: f64) -> LineGeo {
        LineGeo { block, bbox: Some([x, y, 50.0, 10.0]) }
    }

    /// Evidence from one Claude and one OpenAI reader with these lines.
    fn ev(lines: &[&str]) -> Bigrams {
        let r = Reading::from_lines(lines);
        Bigrams::of([(3, &r), (6, &r)].into_iter())
    }

    #[test]
    fn a_table_in_column_blocks_is_rebuilt_into_rows() {
        // Three column blocks, read down each column.
        let r = Reading::from_lines(&["Regular", "Overtime", "80.00", "10.00", "2,000.00", "500.00"]);
        let geo = [g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(1, 100.0, 0.0), g(1, 100.0, 20.0), g(2, 200.0, 0.0), g(2, 200.0, 20.0)];
        let e = ev(&["Regular 80.00 2,000.00", "Overtime 10.00 500.00"]);
        let out = linearise(&r, &geo, &e);
        assert_eq!(out.reading.texts(), ["Regular", "80.00", "2,000.00", "Overtime", "10.00", "500.00"]);
        assert_eq!(out.reading.lines, [0..3, 3..6]);
        assert_eq!(out.order, [0, 2, 4, 1, 3, 5]);
        assert_eq!(out.boxes[1], [0.0, 20.0, 250.0, 10.0]);
        assert!(out.reading.toks.iter().all(|t| t.rebuilt));
        assert_eq!((out.stats.bands, out.stats.row_bands, out.stats.junctions, out.stats.confirmed), (1, 1, 4, 4));
    }

    #[test]
    fn two_columns_of_prose_stay_blocks() {
        // Side by side, on the same rows, but nobody reads across.
        let r = Reading::from_lines(&["the left column", "goes on here", "while the right", "says other things"]);
        let geo = [g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(1, 300.0, 0.0), g(1, 300.0, 20.0)];
        let e = ev(&["the left column", "goes on here", "while the right", "says other things"]);
        let out = linearise(&r, &geo, &e);
        assert_eq!(out.reading, r);
        assert_eq!((out.stats.bands, out.stats.row_bands, out.stats.confirmed), (1, 0, 0));
    }

    #[test]
    fn rows_need_two_families_per_junction() {
        // Regression (review probe "one junction of three, two copies of one
        // family's reading"): two readers of one family are one family.
        let r = Reading::from_lines(&["a1", "a2", "b1", "b2"]);
        let geo = [g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(1, 300.0, 0.0), g(1, 300.0, 20.0)];
        let one = Reading::from_lines(&["a1 b1", "a2 b2"]);
        let claude_only = Bigrams::of([(3, &one), (4, &one), (5, &one)].into_iter());
        assert_eq!(linearise(&r, &geo, &claude_only).reading, r);
        // Vision and PaddleOCR-VL are never evidence.
        let local = Bigrams::of([(0, &one), (1, &one), (3, &one)].into_iter());
        assert_eq!(linearise(&r, &geo, &local).reading, r);
        // Claude and OvisOCR2: two families.
        let two = Bigrams::of([(2, &one), (4, &one)].into_iter());
        assert_eq!(linearise(&r, &geo, &two).reading.texts(), ["a1", "b1", "a2", "b2"]);
    }

    #[test]
    fn each_junction_is_joined_on_its_own() {
        // Regression (review probe "distinct rows with one junction"): one
        // confirmed junction of three joins that row only; the rest stays as
        // stored.
        let r = Reading::from_lines(&["regular", "overtime", "holiday", "10", "20", "30"]);
        let geo = [g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(0, 0.0, 40.0), g(1, 300.0, 0.0), g(1, 300.0, 20.0), g(1, 300.0, 40.0)];
        let e = ev(&["regular 10", "overtlme 20", "hollday 30"]);
        let out = linearise(&r, &geo, &e);
        let lines: Vec<String> = out.reading.lines.iter().map(|l| out.reading.texts()[l.clone()].join(" ")).collect();
        assert_eq!(lines, ["regular 10", "overtime", "holiday", "20", "30"]);
        assert_eq!((out.stats.junctions, out.stats.confirmed), (3, 1));
        assert!(out.reading.toks[..2].iter().all(|t| t.rebuilt) && out.reading.toks[2..].iter().all(|t| !t.rebuilt));
        // The same with repeated labels: only the confirmed row moves.
        let r = Reading::from_lines(&["charge", "charge", "charge", "10", "20", "30"]);
        let out = linearise(&r, &geo, &ev(&["charge 10", "filler text"]));
        let lines: Vec<String> = out.reading.lines.iter().map(|l| out.reading.texts()[l.clone()].join(" ")).collect();
        assert_eq!(lines, ["charge 10", "charge", "charge", "20", "30"]);
    }

    #[test]
    fn inconsistent_geometry_is_not_rebuilt() {
        let r = Reading::from_lines(&["a1", "a2", "b1", "b2"]);
        let e = ev(&["a1 b1", "a2 b2"]);
        // A line that shares a row with two lines of two rows.
        let tall =
            [g(0, 0.0, 0.0), g(0, 0.0, 10.0), LineGeo { block: 1, bbox: Some([300.0, 0.0, 50.0, 20.0]) }, g(1, 300.0, 40.0)];
        let out = linearise(&r, &tall, &e);
        assert_eq!(out.reading, r);
        assert_eq!(out.stats.rejected, 1);
        // Lines of one row on top of each other side by side.
        let stacked = [g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(1, 10.0, 0.0), g(1, 10.0, 20.0)];
        assert_eq!(linearise(&r, &stacked, &e).reading, r);
        // A steady skew is corrected for: still joined.
        let skewed = [g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(1, 300.0, 3.0), g(1, 300.0, 23.0)];
        assert_eq!(linearise(&r, &skewed, &e).reading.texts(), ["a1", "b1", "a2", "b2"]);
    }

    #[test]
    fn a_band_with_an_unplaced_line_stays_as_it_is() {
        let r = Reading::from_lines(&["a1", "a2", "b1", "b2"]);
        let mut geo = vec![g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(1, 300.0, 0.0), g(1, 300.0, 20.0)];
        geo[3].bbox = None;
        let e = ev(&["a1 b1", "a2 b2"]);
        let out = linearise(&r, &geo, &e);
        // b1 still joins a1's row: the band has a1, a2, b1, b2 with b2
        // unplaced, so it is left alone.
        assert_eq!(out.reading, r);
    }

    fn vpage(lines: &[(&str, f64, f64)]) -> vision::Page {
        use scand::vision::{Line, Point, Rect, Word};
        let corners = [Point { x: 0.0, y: 0.0 }; 4];
        let line = |t: &str, x: f64, y: f64| Line {
            text: t.into(),
            candidates: vec![],
            bounds: Rect { x, y, width: 60.0, height: 10.0 },
            corners,
            words: t
                .split_whitespace()
                .map(|w| Word { text: w.into(), bounds: Rect { x, y, width: 20.0, height: 10.0 }, corners })
                .collect(),
        };
        vision::Page { width: 1000, height: 1000, lines: lines.iter().map(|(t, x, y)| line(t, *x, *y)).collect() }
    }

    #[test]
    fn paddle_blocks_map_to_vision_lines() {
        let page = vpage(&[("Regular", 0.0, 0.0), ("Overtime", 0.0, 12.0), ("80.00", 600.0, 0.0), ("10.00", 600.0, 12.0)]);
        let blocks = vision_blocks(&page);
        assert_eq!(blocks.len(), 2);
        let raw = "Regular\nOvertlme\n\n80.00\n10.00\n";
        let reading = Reading::parse(raw).unwrap();
        let geo = paddle_lines(raw, &reading, &page).unwrap();
        assert_eq!(geo.len(), 4);
        assert!(geo.iter().all(|g| g.bbox.is_some()));
        assert_eq!(geo[3].bbox.unwrap()[1], 12.0);
        // A merged line matches no Vision line well enough; another block
        // count maps nothing.
        let raw2 = "Regular Overtime\n\n80.00\n10.00\n";
        let geo2 = paddle_lines(raw2, &Reading::parse(raw2).unwrap(), &page).unwrap();
        assert!(geo2[0].bbox.is_none() && geo2[1].bbox.is_some());
        let raw3 = "Regular\nOvertime\n80.00\n10.00\n";
        assert!(paddle_lines(raw3, &Reading::parse(raw3).unwrap(), &page).is_none());
    }

    #[test]
    fn paddle_lines_map_by_content_not_position() {
        // Regression (review probe, geometry): PaddleOCR-VL gives the value
        // block's lines in another order; each line gets the box of the
        // Vision line it reads, not the one at its position.
        let page = vpage(&[
            ("Regular", 0.0, 0.0),
            ("Overtime", 0.0, 12.0),
            ("Other", 0.0, 24.0),
            ("80.00", 600.0, 0.0),
            ("10.00", 600.0, 12.0),
            ("27.50", 600.0, 24.0),
        ]);
        let raw = "Regular\nOvertime\nOther\n\n10.00\n80.00\n27.50\n";
        let geo = paddle_lines(raw, &Reading::parse(raw).unwrap(), &page).unwrap();
        assert_eq!(geo[3].bbox.unwrap()[1], 12.0);
        assert_eq!(geo[4].bbox.unwrap()[1], 0.0);
        // Lines alike two Vision lines equally get no box.
        let page2 = vpage(&[("a", 0.0, 0.0), ("b", 0.0, 12.0), ("10.00", 600.0, 0.0), ("10.00", 600.0, 12.0)]);
        let raw2 = "a\nb\n\n10.00\n10.00\n";
        let geo2 = paddle_lines(raw2, &Reading::parse(raw2).unwrap(), &page2).unwrap();
        assert!(geo2[2].bbox.is_none() && geo2[3].bbox.is_none());
    }
}
