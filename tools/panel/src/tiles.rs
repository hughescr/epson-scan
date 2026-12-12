//! Image preparation for the hosted readers: one image per page when the page
//! fits, else full-width horizontal bands, and the stitching of the bands'
//! readings back into one page reading.
//!
//! # Limits
//!
//! Every hosted reader is reached through the Claude Code CLI, which shrinks
//! any image whose long side is over 2000 px before it sends it (measured: a
//! 2545 x 3328 and a 1700 x 2223 page cost the same input tokens on Haiku and on
//! the proxied `luna`). Behind it, the Claude models of the high-resolution
//! tier take at most 4784 visual tokens of 28 x 28 px (2576 px long edge), and
//! the OpenAI models at their default detail keep an image up to 30,000
//! patches of 32 x 32 px. So the panel sends images of at most
//! [`Limits::max_edge`] px a side and [`Limits::max_patches`] patches of
//! [`Limits::patch`] px, which none of the three layers shrinks again.
//!
//! # Resolution
//!
//! A page is scaled to [`Limits::target_dpi`] (300 dpi; never enlarged), and
//! no wider than the edge limit. If the whole page then fits one image it is
//! one image. Otherwise it is cut into the fewest full-width bands that fit at
//! that scale. On a US Letter page the width alone caps the scale at about
//! 235 dpi, against about 182 dpi for the whole page in one image.
//!
//! # Cuts and seams
//!
//! A cut is looked for near each even split of the page, within a quarter of a
//! band either way. If a run of blank rows at least [`MIN_BLANK_RUN_IN`] high
//! is there (a row is blank when at most [`BLANK_FRACTION`] of its pixels are
//! [`INK_DELTA`] grey levels darker than the page's median), the cut goes
//! through its middle and the seam is *clean*: the bands do not overlap and
//! their readings are joined as they are. Otherwise the cut goes through the
//! row with the least ink, and the two bands overlap by
//! [`Limits::overlap_in`] inches on each side of it, so that every line near
//! the seam is whole in at least one band; the seam is *overlapped* and the
//! duplicated lines are removed when the readings are joined ([`stitch`]).
//!
//! # No metadata
//!
//! The encoder (CoreGraphics) writes metadata chunks such as `eXIf` (image
//! size) and colour information. Every PNG for a hosted reader holds only
//! `IHDR`, `PLTE` and `tRNS` when present, `IDAT` and `IEND`
//! ([`strip_png`]); `sRGB`, `iCCP`, `gAMA`, `cHRM` and `pHYs` are dropped too
//! (the pixels are device RGB, which readers take as sRGB anyway).

use scand::correct::char_distance;
use scand::imageio::{DecodedImage, GrayImage};

/// The PNG chunks kept in an image that leaves the machine.
pub const KEPT_CHUNKS: [&[u8; 4]; 5] = [b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"];

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// The chunk types of a PNG, in order (an error for a malformed file).
pub fn png_chunks(png: &[u8]) -> Result<Vec<[u8; 4]>, String> {
    let mut rest = png.strip_prefix(&PNG_SIGNATURE[..]).ok_or("not a PNG")?;
    let mut out = Vec::new();
    while !rest.is_empty() {
        let (len, kind) = match rest {
            [a, b, c, d, k0, k1, k2, k3, ..] => (u32::from_be_bytes([*a, *b, *c, *d]) as usize, [*k0, *k1, *k2, *k3]),
            _ => return Err("truncated PNG chunk".into()),
        };
        let total = len.checked_add(12).ok_or("bad PNG chunk length")?;
        if rest.len() < total {
            return Err("truncated PNG chunk".into());
        }
        out.push(kind);
        rest = &rest[total..];
        if &kind == b"IEND" {
            break;
        }
    }
    Ok(out)
}

/// `png` with only the [`KEPT_CHUNKS`] (copied byte for byte, CRCs
/// included).
pub fn strip_png(png: &[u8]) -> Result<Vec<u8>, String> {
    let mut rest = png.strip_prefix(&PNG_SIGNATURE[..]).ok_or("not a PNG")?;
    let mut out = Vec::with_capacity(png.len());
    out.extend_from_slice(&PNG_SIGNATURE);
    let mut ended = false;
    while !rest.is_empty() && !ended {
        let [a, b, c, d, k0, k1, k2, k3, ..] = rest else { return Err("truncated PNG chunk".into()) };
        let len = u32::from_be_bytes([*a, *b, *c, *d]) as usize;
        let kind = [*k0, *k1, *k2, *k3];
        let total = len.checked_add(12).ok_or("bad PNG chunk length")?;
        if rest.len() < total {
            return Err("truncated PNG chunk".into());
        }
        if KEPT_CHUNKS.iter().any(|k| **k == kind) {
            out.extend_from_slice(&rest[..total]);
        }
        ended = &kind == b"IEND";
        rest = &rest[total..];
    }
    if !ended {
        return Err("PNG without IEND".into());
    }
    Ok(out)
}

/// The size rules a prepared image must meet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// The longest side, in pixels (the CLI's own cap).
    pub max_edge: u32,
    /// The patch side of the strictest patch budget, in pixels.
    pub patch: u32,
    /// The most patches of [`Limits::patch`] px an image may cost.
    pub max_patches: u32,
    /// The resolution a page is scaled to (never enlarged).
    pub target_dpi: f64,
    /// The most bands one page is cut into.
    pub max_tiles: usize,
    /// How far an overlapped seam reaches into each neighbour, in inches.
    pub overlap_in: f64,
    /// The largest encoded image, in bytes; a larger one is scaled down.
    pub max_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_edge: 2000,
            patch: 28,
            max_patches: 4784,
            target_dpi: 300.0,
            max_tiles: 16,
            overlap_in: 0.2,
            // The CLI re-encodes images whose base64 passes 5 MB; 3.5 MiB of
            // PNG stays under it.
            max_bytes: 3_670_016,
        }
    }
}

impl Limits {
    /// Whether an image of `w` x `h` pixels is sent as it is.
    pub fn fits(&self, w: u32, h: u32) -> bool {
        let p = self.patch.max(1);
        w <= self.max_edge
            && h <= self.max_edge
            && u64::from(w.div_ceil(p)) * u64::from(h.div_ceil(p)) <= u64::from(self.max_patches)
    }

    /// The largest scale up to `cap` at which `w` x `h` fits.
    pub fn fit_scale(&self, w: u32, h: u32, cap: f64) -> f64 {
        if self.fits(scaled(w, cap), scaled(h, cap)) {
            return cap;
        }
        let (mut lo, mut hi) = (0.0, cap);
        for _ in 0..48 {
            let mid = f64::midpoint(lo, hi);
            if self.fits(scaled(w, mid), scaled(h, mid)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// A side scaled by `s`, rounded, at least 1.
pub fn scaled(side: u32, s: f64) -> u32 {
    ((f64::from(side) * s).round() as u32).max(1)
}

/// A row is blank when at most this fraction of its pixels are ink.
pub const BLANK_FRACTION: f64 = 0.002;
/// A pixel is ink when it is this many grey levels darker than the page's
/// median.
pub const INK_DELTA: u8 = 32;
/// The shortest blank run a clean cut goes through, in inches.
pub const MIN_BLANK_RUN_IN: f64 = 0.06;
/// The long side of the grey thumbnail the ink is measured on.
pub const PROFILE_SIDE: u32 = 2400;

/// The ink of each row of a page, measured on a thumbnail.
#[derive(Debug, Clone, PartialEq)]
pub struct InkProfile {
    /// Per thumbnail row: the fraction of its pixels that are ink.
    pub rows: Vec<f64>,
    /// Page rows per thumbnail row.
    pub page_rows_per_row: f64,
}

impl InkProfile {
    /// The profile of a grey thumbnail of a page `page_height` rows high, or
    /// `None` for a dark page (median below 128), where blank rows mean
    /// nothing.
    pub fn of(thumb: &GrayImage, page_height: u32) -> Option<Self> {
        let (w, h) = (thumb.width() as usize, thumb.height() as usize);
        if w == 0 || h == 0 {
            return None;
        }
        let mut histogram = [0_usize; 256];
        for &p in thumb.pixels() {
            histogram[p as usize] += 1;
        }
        let half = thumb.pixels().len() / 2;
        let mut seen = 0;
        let paper = histogram
            .iter()
            .position(|&c| {
                seen += c;
                seen > half
            })
            .unwrap_or(255) as u8;
        if paper < 128 {
            return None;
        }
        let ink = paper.saturating_sub(INK_DELTA);
        let rows = thumb.pixels().chunks(w).map(|row| row.iter().filter(|&&p| p < ink).count() as f64 / w as f64).collect();
        Some(Self { rows, page_rows_per_row: f64::from(page_height) / h as f64 })
    }
}

/// How two neighbouring bands meet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seam {
    /// Cut through blank rows; the bands do not overlap.
    Clean,
    /// Cut through the row with the least ink; the bands overlap.
    Overlapped,
}

/// One band: page rows `top..bottom`, sent at `scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    pub top: u32,
    pub bottom: u32,
    pub scale: f64,
}

/// How one page is cut.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub bands: Vec<Band>,
    /// One per pair of neighbouring bands.
    pub seams: Vec<Seam>,
}

/// Cut a `width` x `height` page at `dpi` into bands (see the module docs).
/// `ink` is asked for only when the page needs more than one band.
pub fn plan(width: u32, height: u32, dpi: f64, limits: &Limits, ink: impl FnOnce() -> Option<InkProfile>) -> Plan {
    let base = (limits.target_dpi / dpi).min(1.0).min(f64::from(limits.max_edge) / f64::from(width));
    if limits.fits(scaled(width, base), scaled(height, base)) {
        return Plan { bands: vec![Band { top: 0, bottom: height, scale: base }], seams: Vec::new() };
    }
    let overlap = (limits.overlap_in * dpi).round() as u32;
    let wide = scaled(width, base);
    let count = (2..=limits.max_tiles.max(2))
        .find(|&n| {
            let band = height.div_ceil(n as u32) + 2 * overlap;
            limits.fits(wide, scaled(band, base))
        })
        .unwrap_or(limits.max_tiles.max(2));
    let profile = ink();
    let mut cuts = Vec::with_capacity(count - 1);
    for k in 1..count {
        let nominal = f64::from(height) * k as f64 / count as f64;
        let reach = f64::from(height) / count as f64 / 4.0;
        cuts.push(find_cut(profile.as_ref(), nominal, reach, dpi));
    }
    let mut bands = Vec::with_capacity(count);
    let mut top = 0_u32;
    for &(at, seam) in &cuts {
        let bottom = match seam {
            Seam::Clean => at,
            Seam::Overlapped => (at + overlap).min(height),
        };
        bands.push(Band { top, bottom, scale: 0.0 });
        top = match seam {
            Seam::Clean => at,
            Seam::Overlapped => at.saturating_sub(overlap),
        };
    }
    bands.push(Band { top, bottom: height, scale: 0.0 });
    for b in &mut bands {
        b.scale = limits.fit_scale(width, (b.bottom - b.top).max(1), base);
    }
    Plan { bands, seams: cuts.iter().map(|c| c.1).collect() }
}

/// The cut nearest `nominal` (a page row) within `reach` rows: the middle of
/// a blank run long enough, else the row with the least ink, else `nominal`.
fn find_cut(profile: Option<&InkProfile>, nominal: f64, reach: f64, dpi: f64) -> (u32, Seam) {
    let Some(p) = profile else {
        return (nominal.round() as u32, Seam::Overlapped);
    };
    let to_row = |page_row: f64| (page_row / p.page_rows_per_row).floor().max(0.0) as usize;
    let last = p.rows.len().saturating_sub(1);
    let (lo, hi) = (to_row(nominal - reach).min(last), to_row(nominal + reach).min(last));
    let min_run = ((MIN_BLANK_RUN_IN * dpi / p.page_rows_per_row).ceil() as usize).max(2);
    let mut best: Option<(f64, usize)> = None;
    let mut run_start: Option<usize> = None;
    for r in lo..=hi + 1 {
        let blank = r <= hi && p.rows[r] <= BLANK_FRACTION;
        match (blank, run_start) {
            (true, None) => run_start = Some(r),
            (false, Some(s)) => {
                if r - s >= min_run {
                    let middle = (s + r) as f64 / 2.0 * p.page_rows_per_row;
                    let distance = (middle - nominal).abs();
                    if best.is_none_or(|(d, _)| distance < d) {
                        best = Some((distance, middle.round() as usize));
                    }
                }
                run_start = None;
            }
            _ => {}
        }
    }
    if let Some((_, row)) = best {
        return (row as u32, Seam::Clean);
    }
    let least = (lo..=hi).min_by(|&a, &b| {
        p.rows[a].total_cmp(&p.rows[b]).then_with(|| {
            let da = (a as f64 * p.page_rows_per_row - nominal).abs();
            let db = (b as f64 * p.page_rows_per_row - nominal).abs();
            da.total_cmp(&db)
        })
    });
    let row = least.map_or(nominal, |r| (r as f64 + 0.5) * p.page_rows_per_row);
    (row.round() as u32, Seam::Overlapped)
}

/// A page ready for the hosted readers.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// The PNG of each band, top to bottom.
    pub tiles: Vec<Vec<u8>>,
    pub seams: Vec<Seam>,
    /// What was done, for the run log (sizes and counts only).
    pub description: String,
    /// The SHA-256 of the page image the bands were cut from.
    pub source_sha256: Option<String>,
}

/// Decode a page and make its images (see the module docs).
pub fn prepare(png: &[u8], dpi: f64, limits: &Limits) -> Result<Prepared, String> {
    let image = DecodedImage::decode(png).map_err(|e| format!("decode: {e}"))?;
    let (w, h) = (image.width(), image.height());
    let plan = plan(w, h, dpi, limits, || {
        let thumb = image.thumbnail_gray(PROFILE_SIDE.min(w.max(h))).ok()?;
        InkProfile::of(&thumb, h)
    });
    let rgba = image.rgba().map_err(|e| format!("pixels: {e}"))?;
    drop(image);
    let mut tiles = Vec::with_capacity(plan.bands.len());
    let mut sizes = Vec::with_capacity(plan.bands.len());
    let mut shrunk = 0;
    for band in &plan.bands {
        let mut scale = band.scale;
        let png = loop {
            let (rows, cols) = (band.top..band.bottom, 0..w);
            let part = rgba.gather(std::slice::from_ref(&rows), std::slice::from_ref(&cols)).ok_or("band outside the page")?;
            let (tw, th) = (scaled(w, scale), scaled(band.bottom - band.top, scale));
            let png = strip_png(&part.into_png_scaled(tw, th).map_err(|e| format!("encode: {e}"))?)?;
            if png.len() <= limits.max_bytes || shrunk >= 6 {
                sizes.push(format!("{tw}x{th}"));
                break png;
            }
            shrunk += 1;
            scale *= 0.85;
        };
        tiles.push(png);
    }
    let least_dpi = plan.bands.iter().map(|b| b.scale).fold(f64::INFINITY, f64::min) * dpi;
    let seams: Vec<&str> = plan
        .seams
        .iter()
        .map(|s| match s {
            Seam::Clean => "clean",
            Seam::Overlapped => "overlap",
        })
        .collect();
    let bytes: usize = tiles.iter().map(Vec::len).sum();
    let description = format!(
        "page {w}x{h} at {dpi:.0} dpi; {} image(s) {}; at least {least_dpi:.0} dpi; seams [{}]; {bytes} bytes; shrunk for size {shrunk}",
        tiles.len(),
        sizes.join(","),
        seams.join(","),
    );
    Ok(Prepared { tiles, seams: plan.seams, description, source_sha256: Some(crate::hash::sha256_hex(png)) })
}

/// What [`stitch`] did at overlapped seams.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StitchStats {
    /// Overlapped seams where repeated lines were found and removed.
    pub matched: u32,
    /// Overlapped seams where no repeated line was found (joined as they are).
    pub unmatched: u32,
    /// Lines removed as repeats or as cut-off lines at a band edge.
    pub dropped_lines: u32,
}

/// The most lines on each side of an overlapped seam that are compared.
pub const SEAM_WINDOW: usize = 8;

fn normalise(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// How alike two lines are, 0 to 1, after whitespace is collapsed: 1 minus the
/// character edit distance over the longer length. Lines under 3 characters
/// never match.
fn likeness(a: &str, b: &str) -> f64 {
    let (a, b) = (normalise(a), normalise(b));
    let longer = a.chars().count().max(b.chars().count());
    if a.chars().count().min(b.chars().count()) < 3 {
        return 0.0;
    }
    1.0 - char_distance(&a, &b) as f64 / longer as f64
}

/// Lines at least this alike are the same line read twice.
pub const SAME_LINE: f64 = 0.85;

/// Join the readings of a page's bands, top to bottom. At a clean seam the
/// readings are joined as they are. At an overlapped seam the last
/// [`SEAM_WINDOW`] lines so far and the first of the next band are matched in
/// order (the matching that pairs the most characters of lines at least
/// [`SAME_LINE`] alike): the text so far is kept up to its last matched line,
/// and the next band from after its last matched line, so each repeated line
/// is kept once and a line cut off at either band's edge is dropped where the
/// other band has it whole. With no match (fewer than 8 characters paired)
/// both are kept whole.
pub fn stitch(readings: &[String], seams: &[Seam]) -> (String, StitchStats) {
    let mut stats = StitchStats::default();
    let mut lines: Vec<String> = Vec::new();
    for (i, text) in readings.iter().enumerate() {
        let next: Vec<String> = text.lines().map(str::to_owned).collect();
        let seam = if i == 0 { None } else { seams.get(i - 1).copied() };
        if seam != Some(Seam::Overlapped) {
            lines.extend(next);
            continue;
        }
        let a_from = lines.len().saturating_sub(SEAM_WINDOW);
        let b_to = next.len().min(SEAM_WINDOW);
        let pairs = match_lines(&lines[a_from..], &next[..b_to]);
        let weight: usize = pairs.iter().map(|&(a, b)| lines[a_from + a].len().min(next[b].len())).sum();
        if pairs.is_empty() || weight < 8 {
            stats.unmatched += 1;
            lines.extend(next);
            continue;
        }
        stats.matched += 1;
        let (last_a, last_b) = pairs[pairs.len() - 1];
        let keep_a = a_from + last_a + 1;
        let dropped_b = last_b + 1;
        stats.dropped_lines += (lines.len() - keep_a + dropped_b) as u32;
        lines.truncate(keep_a);
        lines.extend(next.into_iter().skip(dropped_b));
    }
    let mut out = lines.join("\n");
    if readings.last().is_some_and(|t| t.ends_with('\n')) {
        out.push('\n');
    }
    (out, stats)
}

/// The in-order pairing of `a`'s and `b`'s lines with the highest total of
/// (shorter line length x likeness), using only pairs at least [`SAME_LINE`]
/// alike, so an exact repeat outweighs a near one of the same length.
fn match_lines(a: &[String], b: &[String]) -> Vec<(usize, usize)> {
    const SKIP_A: u8 = 0;
    const SKIP_B: u8 = 1;
    const PAIR: u8 = 2;
    let (n, m) = (a.len(), b.len());
    let mut score = vec![vec![0.0_f64; m + 1]; n + 1];
    let mut how = vec![vec![SKIP_A; m + 1]; n + 1];
    for i in 1..=n {
        for j in 1..=m {
            let (mut best, mut way) = (score[i - 1][j], SKIP_A);
            if score[i][j - 1] > best {
                (best, way) = (score[i][j - 1], SKIP_B);
            }
            let like = likeness(&a[i - 1], &b[j - 1]);
            if like >= SAME_LINE {
                let paired = score[i - 1][j - 1] + a[i - 1].len().min(b[j - 1].len()) as f64 * like;
                if paired > best {
                    (best, way) = (paired, PAIR);
                }
            }
            score[i][j] = best;
            how[i][j] = way;
        }
    }
    let mut pairs = Vec::new();
    let (mut i, mut j) = (n, m);
    while i > 0 && j > 0 {
        match how[i][j] {
            PAIR => {
                pairs.push((i - 1, j - 1));
                i -= 1;
                j -= 1;
            }
            SKIP_B => j -= 1,
            _ => i -= 1,
        }
    }
    pairs.reverse();
    pairs
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn lim() -> Limits {
        Limits::default()
    }

    fn crc32(b: &[u8]) -> u32 {
        !b.iter().fold(!0_u32, |s, &b| (0..8).fold(s ^ u32::from(b), |s, _| (s >> 1) ^ ((s & 1).wrapping_neg() & 0xedb8_8320)))
    }

    /// A white PNG with made-up text and time chunks after its header.
    pub(crate) fn tagged_png(w: u32, h: u32) -> Vec<u8> {
        let blank = scand::imageio::RgbaImage::new(w, h, vec![255; (w * h * 4) as usize]).unwrap().into_png_scaled(w, h).unwrap();
        let mut out = blank[..33].to_vec();
        for (key, payload) in [(b"tEXt", &b"Comment\0SYNTHETIC-IDENTIFIER"[..]), (b"tIME", &[7, 230, 1, 2, 3, 4, 5][..])] {
            out.extend((payload.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend(key);
            out.extend(payload);
            let crc = crc32(&out[start..]);
            out.extend(crc.to_be_bytes());
        }
        out.extend(&blank[33..]);
        out
    }

    #[test]
    fn hosted_images_carry_no_metadata_chunks() {
        let src = tagged_png(40, 60);
        let kinds = png_chunks(&src).unwrap();
        assert!(kinds.iter().any(|k| k == b"tEXt"));
        let p = prepare(&src, 300.0, &lim()).unwrap();
        for tile in &p.tiles {
            let kinds = png_chunks(tile).unwrap();
            assert!(
                kinds.iter().all(|k| KEPT_CHUNKS.contains(&k)),
                "{:?}",
                kinds.iter().map(|k| String::from_utf8_lossy(k).into_owned()).collect::<Vec<_>>()
            );
            assert!(!tile.windows(4).any(|w| w == b"eXIf"));
            // Still a decodable image of the same size.
            let d = DecodedImage::decode(tile).unwrap();
            assert_eq!((d.width(), d.height()), (40, 60));
        }
        assert!(strip_png(b"not a png").is_err());
    }

    #[test]
    fn small_page_is_one_image_at_its_own_size() {
        let p = plan(1275, 1650, 150.0, &lim(), || panic!("no profile needed"));
        assert_eq!(p.bands, vec![Band { top: 0, bottom: 1650, scale: 1.0 }]);
        assert_eq!(p.seams.len(), 0);
    }

    #[test]
    fn fits_follows_edge_and_patch_budget() {
        let l = lim();
        assert!(l.fits(2000, 1300));
        assert!(!l.fits(2001, 100));
        // 72 x 72 patches = 5184 > 4784.
        assert!(!l.fits(2000, 2000));
        let s = l.fit_scale(2000, 2000, 1.0);
        assert!(l.fits(scaled(2000, s), scaled(2000, s)));
        assert!(!l.fits(scaled(2000, s + 0.01), scaled(2000, s + 0.01)));
    }

    /// Every row 5 % ink, except the blank rows `gap`.
    fn profile_with_gap(height_rows: usize, gap: Option<std::ops::Range<usize>>) -> InkProfile {
        let mut rows = vec![0.05; height_rows];
        for r in gap.into_iter().flatten() {
            rows[r] = 0.0;
        }
        InkProfile { rows, page_rows_per_row: 1.0 }
    }

    #[test]
    fn letter_at_300_dpi_is_two_bands_cut_in_a_blank_gap() {
        // 2550 x 3300 at 300 dpi: width caps the scale at 2000/2550.
        let p = plan(2550, 3300, 300.0, &lim(), || Some(profile_with_gap(3300, Some(1700..1730))));
        assert_eq!(p.bands.len(), 2);
        assert_eq!(p.seams, vec![Seam::Clean]);
        assert_eq!(p.bands[0].bottom, 1715);
        assert_eq!(p.bands[1].top, 1715);
        for b in &p.bands {
            assert!((b.scale - 2000.0 / 2550.0).abs() < 1e-9);
            assert!(lim().fits(scaled(2550, b.scale), scaled(b.bottom - b.top, b.scale)));
        }
    }

    #[test]
    fn no_blank_gap_means_an_overlapped_seam_at_the_least_ink() {
        let mut prof = profile_with_gap(3300, None);
        prof.rows[1600] = 0.01;
        let p = plan(2550, 3300, 300.0, &lim(), || Some(prof));
        assert_eq!(p.seams, vec![Seam::Overlapped]);
        // 0.2 inch at 300 dpi = 60 rows on each side of row 1600.
        assert_eq!(p.bands[0].bottom, 1661);
        assert_eq!(p.bands[1].top, 1541);
    }

    #[test]
    fn a_gap_too_short_is_not_a_clean_cut() {
        // 0.06 inch at 300 dpi is 18 rows; a 10-row gap is too short.
        let p = plan(2550, 3300, 300.0, &lim(), || Some(profile_with_gap(3300, Some(1640..1650))));
        assert_eq!(p.seams, vec![Seam::Overlapped]);
    }

    #[test]
    fn a_dark_page_has_no_profile_and_an_elongated_page_gets_many_bands() {
        let dark = GrayImage::new(4, 4, vec![10; 16]).unwrap();
        assert!(InkProfile::of(&dark, 400).is_none());
        // A receipt 2 x 36 inches at 300 dpi.
        let p = plan(600, 10800, 300.0, &lim(), || None);
        assert!(p.bands.len() >= 6);
        assert!(p.seams.iter().all(|s| *s == Seam::Overlapped));
        assert_eq!(p.bands[0].top, 0);
        assert_eq!(p.bands.last().unwrap().bottom, 10800);
        for w in p.bands.windows(2) {
            assert!(w[1].top < w[0].bottom, "overlapped bands overlap");
        }
        for b in &p.bands {
            assert!(lim().fits(scaled(600, b.scale), scaled(b.bottom - b.top, b.scale)));
        }
    }

    #[test]
    fn ink_profile_counts_dark_pixels_per_row() {
        let mut px = vec![250_u8; 10 * 4];
        px[10..13].fill(0); // row 1: 3 of 10 ink
        let thumb = GrayImage::new(10, 4, px).unwrap();
        let p = InkProfile::of(&thumb, 8).unwrap();
        assert_eq!(p.rows, vec![0.0, 0.3, 0.0, 0.0]);
        assert!((p.page_rows_per_row - 2.0).abs() < 1e-12);
    }

    fn s(v: &[&str]) -> String {
        v.join("\n")
    }

    #[test]
    fn clean_seams_join_as_they_are() {
        let (out, st) = stitch(&[s(&["a b", "c"]), s(&["c", "d"])], &[Seam::Clean]);
        assert_eq!(out, "a b\nc\nc\nd");
        assert_eq!(st, StitchStats::default());
    }

    #[test]
    fn overlapped_seam_keeps_each_repeated_line_once_and_drops_cut_lines() {
        let top = s(&["Statement of account", "Opening balance 1,204.00", "Deposits received 300.00", "Payments ma"]);
        let bottom = s(&["sits receivd 3", "Deposits received 300.00", "Payments made 120.00", "Closing balance 1,384.00"]);
        let (out, st) = stitch(&[top, bottom], &[Seam::Overlapped]);
        assert_eq!(
            out,
            s(&[
                "Statement of account",
                "Opening balance 1,204.00",
                "Deposits received 300.00",
                "Payments made 120.00",
                "Closing balance 1,384.00"
            ])
        );
        assert_eq!(st.matched, 1);
        assert_eq!(st.unmatched, 0);
        // "Payments ma" from the top, "sits receivd 3" and the repeat from the bottom.
        assert_eq!(st.dropped_lines, 3);
    }

    #[test]
    fn overlapped_seam_without_a_match_keeps_both() {
        let (out, st) = stitch(&[s(&["alpha beta gamma"]), s(&["delta epsilon"])], &[Seam::Overlapped]);
        assert_eq!(out, "alpha beta gamma\ndelta epsilon");
        assert_eq!(st.unmatched, 1);
    }

    #[test]
    fn three_bands_mixed_seams() {
        let bands = [s(&["one line here", "two line here"]), s(&["two line here", "three line here"]), s(&["four line here"])];
        let (out, st) = stitch(&bands, &[Seam::Overlapped, Seam::Clean]);
        assert_eq!(out, "one line here\ntwo line here\nthree line here\nfour line here");
        assert_eq!(st.matched, 1);
    }
}
