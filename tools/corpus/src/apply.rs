//! `corpus apply-selection SELECTION.json` (or `--approve-proposal SAMPLE.json`, which approves every
//! proposed page of a sample file as proposed): the reviewer's choice from the gallery becomes
//! `selected_pages.tsv` and one PNG per selected page in `selected/`, with `selected/manifest.tsv`.
//!
//! Where a page is one page-sized image, the PNG holds that image's own pixels: the embedded JPEG,
//! JPEG 2000 or CCITT G4 image decoded without colour conversion, or the raw (Flate, LZW,
//! uncompressed) samples as stored; no resampling. Only a lossless quarter turn or flip is applied
//! when the page shows the image turned (found by comparing with a small rendering of the page), so
//! every PNG is upright as the page is seen. Any other page (several images, text and pictures,
//! JBIG2, indexed or CMYK colour, or an embedded image that does not match the page) is rendered at
//! the image's dpi (300 when it has none), and the manifest says so.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use lopdf::{Dictionary, Document, Object, Stream};
use serde::Deserialize;

use crate::cg::{Pdf, Raster, decode_native};
use crate::features::page;
use crate::handwriting::EVIDENCE_VERSION;
use crate::interp::Interpreter;
use crate::model::ImageFact;
use crate::sample::{PageHw, SampleFile};
use crate::triage::{read_cache, sha256_file};

#[derive(Clone, Debug, Deserialize)]
pub struct SelPage {
    pub page: u32,
    #[serde(default)]
    pub role: String,
    /// The handwriting grade the sample proposed (`none` or a grade); empty in an older selection.
    #[serde(default)]
    pub hw: String,
    /// The reviewer's grade for the page, when it was set (`none` means not handwriting); empty
    /// when the review left the proposed grade.
    #[serde(default)]
    pub hw_corrected: String,
    /// Every role the page has (`role` is the one it was picked for); empty in a gallery selection.
    #[serde(default)]
    pub roles: Vec<String>,
    /// The score of the handwriting grade, when the selection carries it.
    #[serde(default)]
    pub score: Option<f64>,
}

impl SelPage {
    /// The grade to record: the reviewer's, else the proposed one.
    pub fn grade(&self) -> &str {
        if self.hw_corrected.is_empty() { &self.hw } else { &self.hw_corrected }
    }
}

/// A handwriting grade the reviewer set or confirmed on a page, selected or not.
#[derive(Clone, Debug, Deserialize)]
pub struct HwReview {
    pub sha256: String,
    #[serde(default)]
    pub path: PathBuf,
    pub page: u32,
    #[serde(default)]
    pub proposed: String,
    pub corrected: String,
    #[serde(default)]
    pub selected: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SelDoc {
    pub sha256: String,
    pub path: PathBuf,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub kind_corrected: String,
    #[serde(default)]
    pub note: String,
    /// Capture source of the document (`phone`, `scanner`, `mac` or `other`); empty when unknown.
    #[serde(default)]
    pub capture: String,
    pub pages: Vec<SelPage>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Selection {
    pub documents: Vec<SelDoc>,
    #[serde(default)]
    pub need_more: Vec<String>,
    /// Every page whose handwriting grade the reviewer set or confirmed.
    #[serde(default)]
    pub hw_review: Vec<HwReview>,
}

/// One extracted page.
#[derive(Clone, Debug, PartialEq)]
pub struct Extracted {
    pub raster: Raster,
    /// `embedded` (the image's own pixels) or `rendered`.
    pub method: &'static str,
    /// Why the page was rendered, or the lossless turn applied (`none`, `rot90`, ...).
    pub detail: String,
    pub dpi: [f64; 2],
    pub colour: String,
    pub codec: String,
}

fn name_of<'a>(doc: &'a Document, o: &'a Object) -> Option<&'a [u8]> {
    match o {
        Object::Name(n) => Some(n),
        Object::Reference(id) => doc.get_object(*id).ok().and_then(|o| name_of(doc, o)),
        _ => None,
    }
}

fn deref<'a>(doc: &'a Document, o: &'a Object) -> &'a Object {
    match o {
        Object::Reference(id) => doc.get_object(*id).unwrap_or(o),
        _ => o,
    }
}

fn num(doc: &Document, d: &Dictionary, k: &[u8]) -> Option<i64> {
    match deref(doc, d.get(k).ok()?) {
        Object::Integer(i) => Some(*i),
        Object::Real(r) => Some(*r as i64),
        _ => None,
    }
}

fn filters(doc: &Document, d: &Dictionary) -> Vec<Vec<u8>> {
    match d.get(b"Filter").ok().map(|o| deref(doc, o)) {
        Some(Object::Name(n)) => vec![n.clone()],
        Some(Object::Array(a)) => a.iter().filter_map(|o| name_of(doc, o).map(<[u8]>::to_vec)).collect(),
        _ => Vec::new(),
    }
}

/// Components of a gray or RGB colour space (`DeviceGray`, `CalGray`, `DeviceRGB`, `CalRGB`,
/// `ICCBased` with 1 or 3 components).
fn components(doc: &Document, o: &Object) -> Option<usize> {
    match deref(doc, o) {
        Object::Name(n) => match n.as_slice() {
            b"DeviceGray" | b"G" | b"CalGray" => Some(1),
            b"DeviceRGB" | b"RGB" | b"CalRGB" => Some(3),
            _ => None,
        },
        Object::Array(a) => {
            let head = name_of(doc, a.first()?)?;
            match head {
                b"CalGray" => Some(1),
                b"CalRGB" => Some(3),
                b"ICCBased" => {
                    let Object::Stream(s) = deref(doc, a.get(1)?) else { return None };
                    match num(doc, &s.dict, b"N")? {
                        1 => Some(1),
                        3 => Some(3),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn decode_inverted(doc: &Document, d: &Dictionary) -> bool {
    match d.get(b"Decode").ok().map(|o| deref(doc, o)) {
        Some(Object::Array(a)) => {
            let v: Vec<f64> = a
                .iter()
                .map(|o| match deref(doc, o) {
                    Object::Integer(i) => *i as f64,
                    Object::Real(r) => *r,
                    _ => 0.0,
                })
                .collect();
            v.len() >= 2 && v[0] > v[1]
        }
        _ => false,
    }
}

/// A minimal little-endian TIFF around CCITT Group 4 data, for `ImageIO` to decode.
pub fn g4_tiff(data: &[u8], w: u32, h: u32, black_is_zero: bool) -> Vec<u8> {
    let entries: [(u16, u16, u32); 10] = [
        (256, 4, w),
        (257, 4, h),
        (258, 3, 1),
        (259, 3, 4),
        (262, 3, u32::from(black_is_zero)),
        (273, 4, 0), // patched below
        (277, 3, 1),
        (278, 4, h),
        (279, 4, data.len() as u32),
        (293, 4, 0),
    ];
    let ifd_len = 2 + entries.len() * 12 + 4;
    let data_off = (8 + ifd_len) as u32;
    let mut t = Vec::with_capacity(data_off as usize + data.len());
    t.extend_from_slice(b"II*\0");
    t.extend_from_slice(&8u32.to_le_bytes());
    t.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ty, v) in entries {
        let v = if tag == 273 { data_off } else { v };
        t.extend_from_slice(&tag.to_le_bytes());
        t.extend_from_slice(&ty.to_le_bytes());
        t.extend_from_slice(&1u32.to_le_bytes());
        if ty == 3 {
            t.extend_from_slice(&(v as u16).to_le_bytes());
            t.extend_from_slice(&[0, 0]);
        } else {
            t.extend_from_slice(&v.to_le_bytes());
        }
    }
    t.extend_from_slice(&0u32.to_le_bytes());
    t.extend_from_slice(data);
    t
}

/// The image's own pixels, or why they cannot be had.
pub fn decode_embedded(doc: &Document, s: &Stream) -> Result<Raster, String> {
    let d = &s.dict;
    let w = num(doc, d, b"Width").filter(|v| *v > 0).ok_or("no_width")? as u32;
    let h = num(doc, d, b"Height").filter(|v| *v > 0).ok_or("no_height")? as u32;
    if matches!(d.get(b"ImageMask").ok().map(|o| deref(doc, o)), Some(Object::Boolean(true))) {
        return Err("image_mask".into());
    }
    let fs = filters(doc, d);
    let last = fs.last().map(Vec::as_slice);
    let inverted = decode_inverted(doc, d);
    let check = |r: Raster| if r.width == w && r.height == h { Ok(r) } else { Err("size_mismatch".to_string()) };
    match last {
        Some(b"DCTDecode" | b"DCT" | b"JPXDecode") => {
            if fs.len() != 1 {
                return Err("filter_chain".into());
            }
            if inverted {
                return Err("decode_array".into());
            }
            check(decode_native(&s.content).ok_or("undecodable")?)
        }
        Some(b"CCITTFaxDecode" | b"CCF") => {
            if fs.len() != 1 {
                return Err("filter_chain".into());
            }
            let p = match d.get(b"DecodeParms").or_else(|_| d.get(b"DP")).ok().map(|o| deref(doc, o)) {
                Some(Object::Dictionary(p)) => p.clone(),
                Some(Object::Array(a)) => {
                    a.first().map(|o| deref(doc, o)).and_then(|o| o.as_dict().ok()).cloned().unwrap_or_default()
                }
                _ => Dictionary::new(),
            };
            if num(doc, &p, b"K").unwrap_or(0) >= 0 {
                return Err("ccitt_g3".into());
            }
            let flag = |k: &[u8]| matches!(p.get(k).ok().map(|o| deref(doc, o)), Some(Object::Boolean(true)));
            if flag(b"EncodedByteAlign") {
                return Err("ccitt_byte_aligned".into());
            }
            let cols = num(doc, &p, b"Columns").unwrap_or(1728) as u32;
            if cols != w {
                return Err("ccitt_columns".into());
            }
            let black_is_zero = flag(b"BlackIs1") != inverted;
            check(decode_native(&g4_tiff(&s.content, w, h, black_is_zero)).ok_or("undecodable")?)
        }
        Some(b"JBIG2Decode") => Err("jbig2".into()),
        _ => {
            let raw = s.decompressed_content().map_err(|_| "undecodable")?;
            let comps = d.get(b"ColorSpace").ok().and_then(|o| components(doc, o)).ok_or("colour_space")?;
            let bpc = num(doc, d, b"BitsPerComponent").unwrap_or(8);
            let (w_us, h_us) = (w as usize, h as usize);
            match (comps, bpc) {
                (1, 8) => {
                    let need = w_us * h_us;
                    if raw.len() < need {
                        return Err("short_data".into());
                    }
                    let px: Vec<u8> = raw[..need].iter().map(|v| if inverted { 255 - v } else { *v }).collect();
                    Ok(Raster { width: w, height: h, gray: true, pixels: px })
                }
                (1, 1) => {
                    let stride = w_us.div_ceil(8);
                    if raw.len() < stride * h_us {
                        return Err("short_data".into());
                    }
                    let mut px = Vec::with_capacity(w_us * h_us);
                    for y in 0..h_us {
                        for x in 0..w_us {
                            let bit = (raw[y * stride + x / 8] >> (7 - x % 8)) & 1 == 1;
                            px.push(if bit == inverted { 0 } else { 255 });
                        }
                    }
                    Ok(Raster { width: w, height: h, gray: true, pixels: px })
                }
                (3, 8) => {
                    if inverted {
                        return Err("decode_array".into());
                    }
                    let need = w_us * h_us * 3;
                    if raw.len() < need {
                        return Err("short_data".into());
                    }
                    let px: Vec<u8> = raw[..need].as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
                    Ok(Raster { width: w, height: h, gray: false, pixels: px })
                }
                _ => Err("bits_per_component".into()),
            }
        }
    }
}

/// The raster turned or flipped by one of the eight lossless square symmetries: bit 2 transposes
/// first, then bit 0 flips left-right and bit 1 flips top-bottom.
pub fn dihedral(r: &Raster, t: u8) -> Raster {
    if t == 0 {
        return r.clone();
    }
    let ch = r.channels();
    let (w, h) = (r.width as usize, r.height as usize);
    let (ow, oh) = if t & 4 != 0 { (h, w) } else { (w, h) };
    let mut px = vec![0u8; r.pixels.len()];
    for oy in 0..oh {
        for ox in 0..ow {
            let x1 = if t & 1 != 0 { ow - 1 - ox } else { ox };
            let y1 = if t & 2 != 0 { oh - 1 - oy } else { oy };
            let (sx, sy) = if t & 4 != 0 { (y1, x1) } else { (x1, y1) };
            let (si, di) = ((sy * w + sx) * ch, (oy * ow + ox) * ch);
            px[di..di + ch].copy_from_slice(&r.pixels[si..si + ch]);
        }
    }
    Raster { width: ow as u32, height: oh as u32, gray: r.gray, pixels: px }
}

const GRID: usize = 32;

/// Block means of the luminance on a `GRID` x `GRID` grid.
fn grid(r: &Raster) -> Vec<f64> {
    let luma = r.luma();
    let (w, h) = (r.width as usize, r.height as usize);
    let mut sum = vec![0f64; GRID * GRID];
    let mut cnt = vec![0f64; GRID * GRID];
    for y in 0..h {
        let gy = y * GRID / h;
        for x in 0..w {
            let i = gy * GRID + x * GRID / w;
            sum[i] += f64::from(luma[y * w + x]);
            cnt[i] += 1.0;
        }
    }
    sum.iter().zip(&cnt).map(|(s, c)| if *c > 0.0 { s / c } else { 255.0 }).collect()
}

fn grid_dihedral(g: &[f64], t: u8) -> Vec<f64> {
    let r = Raster { width: GRID as u32, height: GRID as u32, gray: true, pixels: g.iter().map(|v| *v as u8).collect() };
    dihedral(&r, t).pixels.iter().map(|v| f64::from(*v)).collect()
}

/// Mean absolute difference allowed between the embedded image and the rendered page, per grid
/// cell, 0 to 255.
pub const MATCH_LIMIT: f64 = 24.0;

/// The turn that makes `image` look like `page`, and the remaining difference.
pub fn best_turn(image: &Raster, page: &Raster) -> (u8, f64) {
    let gi = grid(image);
    let gp = grid(page);
    (0..8u8)
        .map(|t| {
            let g = grid_dihedral(&gi, t);
            (t, g.iter().zip(&gp).map(|(a, b)| (a - b).abs()).sum::<f64>() / (GRID * GRID) as f64)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, f64::MAX))
}

const TURN_NAMES: [&str; 8] = ["none", "flip_x", "flip_y", "rot180", "transpose", "rot90", "rot270", "transverse"];

/// Extract page `n` (from 1) of the PDF at `path`.
pub fn extract_page(path: &Path, n: u32) -> Result<Extracted, String> {
    let bytes = fs::read(path).map_err(|e| format!("io_error {}", e.kind()))?;
    let doc = Document::load_mem(&bytes).map_err(|_| "unreadable".to_string())?;
    let pages = doc.get_pages();
    let page_id = *pages.get(&n).ok_or("no_such_page")?;
    let mut it = Interpreter::new(&doc);
    let facts = it.page(page_id, false).facts;
    let main: Option<ImageFact> = facts.images.iter().max_by(|a, b| a.cover.total_cmp(&b.cover)).cloned();
    let pdf = Pdf::open(path).ok_or("cg_open")?;
    let others = facts.images.iter().filter(|i| i.cover >= 0.05).count();
    let mut why = String::from("no_page_image");
    if let Some(m) = &main {
        why = if m.cover < 0.95 {
            "image_does_not_fill_page".into()
        } else if others > 1 {
            "several_images".into()
        } else if facts.visible_chars > 0 {
            "visible_text".into()
        } else {
            match m.obj.ok_or("inline_image".to_string()).and_then(|id| {
                let Ok(Object::Stream(s)) = doc.get_object(id) else { return Err("not_a_stream".to_string()) };
                decode_embedded(&doc, s)
            }) {
                Ok(raster) => {
                    let small = pdf
                        .render(n as usize, 256.0 / pdf.geom(n as usize).map_or(612.0, |g| g.w_pt.max(1.0)), true)
                        .ok_or("render")?;
                    let (t, diff) = best_turn(&raster, &small);
                    if diff <= MATCH_LIMIT {
                        let dpi = if t & 4 != 0 { [m.dpi_y(), m.dpi_x()] } else { [m.dpi_x(), m.dpi_y()] };
                        return Ok(Extracted {
                            raster: dihedral(&raster, t),
                            method: "embedded",
                            detail: TURN_NAMES[t as usize].into(),
                            dpi: dpi.map(f64::round),
                            colour: m.colour.into(),
                            codec: m.filter.into(),
                        });
                    }
                    "embedded_differs_from_page".into()
                }
                Err(e) => e,
            }
        };
    }
    let dpi = main.as_ref().map_or(300.0, |m| m.dpi_x().max(m.dpi_y())).clamp(72.0, 1200.0);
    let gray = main.as_ref().is_some_and(|m| matches!(m.colour, "bilevel" | "gray"));
    let raster = pdf.render(n as usize, dpi / 72.0, gray).ok_or("render")?;
    Ok(Extracted {
        raster,
        method: "rendered",
        detail: why,
        dpi: [dpi.round(), dpi.round()],
        colour: main.as_ref().map_or("none", |m| m.colour).into(),
        codec: main.as_ref().map_or("none", |m| m.filter).into(),
    })
}

/// PNG bytes for a raster: 1-bit when gray with only black and white, else 8-bit gray or RGB.
pub fn png_bytes(r: &Raster) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, r.width, r.height);
        let bilevel = r.gray && r.pixels.iter().all(|v| *v == 0 || *v == 255);
        let data: Vec<u8> = if bilevel {
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::One);
            let stride = (r.width as usize).div_ceil(8);
            let mut packed = vec![0u8; stride * r.height as usize];
            for y in 0..r.height as usize {
                for x in 0..r.width as usize {
                    if r.pixels[y * r.width as usize + x] == 255 {
                        packed[y * stride + x / 8] |= 0x80 >> (x % 8);
                    }
                }
            }
            packed
        } else if r.gray {
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::Eight);
            r.pixels.clone()
        } else {
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            r.pixels.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect()
        };
        let mut w = enc.write_header().map_err(|e| format!("png: {e}"))?;
        w.write_image_data(&data).map_err(|e| format!("png: {e}"))?;
    }
    Ok(out)
}

fn cell(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

/// Columns of `selected/manifest.tsv`: `page_id` is `<doc_id>-p<page>`, the PNG's name without its
/// extension; `doc_id` is the first 16 hex digits of the file's SHA-256; `page` is the PDF page
/// number; `role` is the role the page was picked for and `roles` all of its roles joined by `+`;
/// `handwriting` is the grade and `hw_score` the score of that grade (empty when not recorded).
pub const MANIFEST_HEADER: &str = "page_id\tdoc_id\tpng\tsha256\tpage\tpx_w\tpx_h\tdpi_x\tdpi_y\tcolour\tcodec\tmethod\tdetail\tkind\trole\troles\thandwriting\thw_score\tcapture\n";

/// The reviewer's selection when the whole proposal is approved as it stands: every page picked in
/// every proposed document, with the roles from the proposal and the handwriting grade and score
/// from the triage cache now (the sample file's own grade for a page the cache holds no current
/// evidence for). Also returns how many pages took the sample file's grade.
pub fn from_proposal(dir: &Path, s: &SampleFile) -> (Selection, usize) {
    let mut fallback = 0;
    let documents = s
        .docs
        .iter()
        .filter(|d| d.proposed)
        .map(|d| {
            let current: HashMap<u32, (String, f64)> = read_cache(dir, &d.sha256)
                .map(|c| {
                    c.pages
                        .iter()
                        .filter(|p| p.hw.as_ref().is_some_and(|e| e.v == EVIDENCE_VERSION))
                        .map(|p| {
                            let h = PageHw::of(&page(p), p.hw.as_ref());
                            (p.n, (h.grade.clone(), h.score()))
                        })
                        .collect()
                })
                .unwrap_or_default();
            let pages = d
                .picks
                .iter()
                .map(|k| {
                    let grade = current.get(&k.n).cloned().or_else(|| {
                        fallback += 1;
                        d.hw.iter().find(|h| h.n == k.n).map(|h| (h.grade.clone(), h.score()))
                    });
                    SelPage {
                        page: k.n,
                        role: k.role.clone(),
                        hw: grade.as_ref().map(|g| g.0.clone()).unwrap_or_default(),
                        hw_corrected: String::new(),
                        roles: d.page_roles.iter().find(|r| r.n == k.n).map(|r| r.roles.clone()).unwrap_or_default(),
                        score: grade.map(|g| g.1),
                    }
                })
                .collect();
            SelDoc {
                sha256: d.sha256.clone(),
                path: d.path.clone(),
                kind: d.kind.kind.clone(),
                kind_corrected: String::new(),
                note: String::new(),
                capture: d.capture.clone(),
                pages,
            }
        })
        .collect();
    (Selection { documents, need_more: Vec::new(), hw_review: Vec::new() }, fallback)
}

/// Apply a selection: write `selected_pages.tsv`, `selected/*.png` and `selected/manifest.tsv` in
/// `dir`. Returns a summary of counts.
pub fn apply(dir: &Path, sel: &Selection) -> Result<String, String> {
    let out_dir = dir.join("selected");
    fs::create_dir_all(&out_dir).map_err(|e| format!("creating selected/: {e}"))?;
    let mut pages_tsv =
        String::from("path\tsha256\tpage\tkind\tkind_proposed\trole\tpng\tnote\thandwriting\thandwriting_proposed\n");
    let mut manifest = String::from(MANIFEST_HEADER);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for d in &sel.documents {
        let kind = if d.kind_corrected.is_empty() { &d.kind } else { &d.kind_corrected };
        match sha256_file(&d.path) {
            Ok(sha) if sha == d.sha256 => {}
            Ok(_) => {
                *counts.entry("document_changed".into()).or_default() += 1;
                continue;
            }
            Err(_) => {
                *counts.entry("document_unreadable".into()).or_default() += 1;
                continue;
            }
        }
        let id = d.sha256.get(..16).unwrap_or(&d.sha256);
        for p in &d.pages {
            let page_id = format!("{id}-p{}", p.page);
            let png = format!("{page_id}.png");
            let _ = writeln!(
                pages_tsv,
                "{}\t{}\t{}\t{kind}\t{}\t{}\t{png}\t{}\t{}\t{}",
                cell(&d.path.to_string_lossy()),
                d.sha256,
                p.page,
                d.kind,
                p.role,
                cell(&d.note),
                p.grade(),
                p.hw
            );
            match extract_page(&d.path, p.page) {
                Ok(x) => {
                    let bytes = png_bytes(&x.raster)?;
                    fs::write(out_dir.join(&png), bytes).map_err(|e| format!("writing a png: {e}"))?;
                    let row = [
                        page_id.clone(),
                        id.to_string(),
                        png.clone(),
                        d.sha256.clone(),
                        p.page.to_string(),
                        x.raster.width.to_string(),
                        x.raster.height.to_string(),
                        x.dpi[0].to_string(),
                        x.dpi[1].to_string(),
                        x.colour.clone(),
                        x.codec.clone(),
                        x.method.to_string(),
                        x.detail.clone(),
                        kind.clone(),
                        p.role.clone(),
                        cell(&p.roles.join("+")),
                        p.grade().to_string(),
                        p.score.map_or(String::new(), |s| format!("{s:.3}")),
                        cell(&d.capture),
                    ];
                    let _ = writeln!(manifest, "{}", row.join("\t"));
                    *counts
                        .entry(format!("{}:{}", x.method, if x.method == "embedded" { "ok" } else { &x.detail }))
                        .or_default() += 1;
                }
                Err(e) => {
                    *counts.entry(format!("failed:{e}")).or_default() += 1;
                }
            }
        }
    }
    // Grades the reviewer set or confirmed, on pages selected or not.
    let mut review = String::from("path\tsha256\tpage\tproposed\tcorrected\tselected\n");
    for r in &sel.hw_review {
        let _ = writeln!(
            review,
            "{}\t{}\t{}\t{}\t{}\t{}",
            cell(&r.path.to_string_lossy()),
            r.sha256,
            r.page,
            r.proposed,
            r.corrected,
            if r.selected { "yes" } else { "no" }
        );
    }
    fs::write(dir.join("handwriting_review.tsv"), review).map_err(|e| format!("writing handwriting_review.tsv: {e}"))?;
    *counts.entry("handwriting_grades_reviewed".into()).or_default() += sel.hw_review.len();
    fs::write(dir.join("selected_pages.tsv"), pages_tsv).map_err(|e| format!("writing selected_pages.tsv: {e}"))?;
    fs::write(out_dir.join("manifest.tsv"), manifest).map_err(|e| format!("writing the manifest: {e}"))?;
    let mut s = format!("documents: {}\n", sel.documents.len());
    for (k, v) in &counts {
        let _ = writeln!(s, "  {k}: {v}");
    }
    Ok(s)
}

pub fn run_cli(dir: &Path, sel: &Path) -> Result<(), String> {
    let bytes = fs::read(sel).map_err(|e| format!("reading the selection: {e}"))?;
    let s: Selection = serde_json::from_slice(&bytes).map_err(|e| format!("the selection file: {e}"))?;
    print!("{}", apply(dir, &s)?);
    Ok(())
}

/// `apply-selection --approve-proposal SAMPLE.json`: take the proposal in a sample file as the
/// selection, every proposed page approved as proposed, and export it as `run_cli` does.
pub fn run_proposal_cli(dir: &Path, sample: &Path) -> Result<(), String> {
    let bytes = fs::read(sample).map_err(|e| format!("reading the sample file: {e}"))?;
    let s: SampleFile = serde_json::from_slice(&bytes).map_err(|e| format!("the sample file: {e}"))?;
    let (sel, fallback) = from_proposal(dir, &s);
    let pages: usize = sel.documents.iter().map(|d| d.pages.len()).sum();
    println!(
        "approved proposal: {} documents, {pages} pages ({fallback} graded from the sample file, not the triage cache)",
        sel.documents.len()
    );
    print!("{}", apply(dir, &sel)?);
    Ok(())
}
