//! A small content-stream interpreter: enough of the PDF graphics model to
//! tell what a page paints (images and how much of the page they cover, text
//! and in which render mode, vector paths) and to read its text in memory for
//! the count features. Nothing it reads is stored; [`PageResult`] holds
//! numbers only.

use std::collections::HashMap;
use std::rc::Rc;

use lopdf::content::{Content, Operation};
use lopdf::{Dictionary, Document, Encoding, Object, ObjectId};

use crate::matrix::Matrix;
use crate::model::{ImageFact, PageFacts, SCAN_COVER};
use crate::textstats::{self, TextStats};

/// Operations one page may execute, forms included, before it is cut off.
const OP_BUDGET: u64 = 4_000_000;
const FORM_DEPTH: usize = 4;
/// Decompressed size allowed for one content or form stream.
const STREAM_LIMIT: usize = 64 * 1024 * 1024;
/// Page text kept for keyword search, in bytes.
const TEXT_CAP: usize = 400_000;

#[derive(Debug, Default)]
pub struct PageResult {
    pub facts: PageFacts,
    pub text: TextStats,
    /// Keyword groups on this page (only filled when asked for).
    pub kw_mask: u16,
}

type Enc<'a> = Rc<Encoding<'a>>;

pub struct Interpreter<'a> {
    doc: &'a Document,
    enc_cache: HashMap<ObjectId, Option<Enc<'a>>>,
}

#[derive(Clone)]
struct GState<'a> {
    ctm: Matrix,
    tr: i64,
    enc: Option<Enc<'a>>,
    size: f64,
}

struct Run<'a, 'b> {
    it: &'b mut Interpreter<'a>,
    facts: PageFacts,
    /// Lower-left corner and size of the page box, unrotated.
    bx: f64,
    by: f64,
    bw: f64,
    bh: f64,
    ops_left: u64,
    cover: f64,
    covered: bool,
    text: String,
    want_text: bool,
    tm: Matrix,
    tlm: Matrix,
    leading: f64,
    last_y: Option<f64>,
    last_end_x: f64,
    chain: Vec<ObjectId>,
}

fn num(o: &Object) -> f64 {
    match o {
        Object::Integer(i) => *i as f64,
        Object::Real(r) => *r,
        _ => 0.0,
    }
}

fn deref<'a>(doc: &'a Document, o: &'a Object) -> Option<&'a Object> {
    doc.dereference(o).ok().map(|(_, o)| o)
}

fn dict_of<'a>(doc: &'a Document, o: &'a Object) -> Option<&'a Dictionary> {
    match deref(doc, o)? {
        Object::Dictionary(d) => Some(d),
        Object::Stream(s) => Some(&s.dict),
        _ => None,
    }
}

fn get_num(doc: &Document, d: &Dictionary, keys: &[&[u8]]) -> Option<f64> {
    keys.iter().find_map(|k| d.get(k).ok()).and_then(|o| deref(doc, o)).map(num)
}

fn get_name<'a>(doc: &'a Document, d: &'a Dictionary, keys: &[&[u8]]) -> Option<&'a [u8]> {
    match keys.iter().find_map(|k| d.get(k).ok()).and_then(|o| deref(doc, o))? {
        Object::Name(n) => Some(n.as_slice()),
        _ => None,
    }
}

/// An inheritable page attribute (`MediaBox`, `Resources`, ...), looked up the `Parent` chain.
fn inherited<'a>(doc: &'a Document, page: &'a Dictionary, key: &[u8]) -> Option<&'a Object> {
    let mut node = page;
    for _ in 0..32 {
        if let Ok(o) = node.get(key) {
            return deref(doc, o);
        }
        node = dict_of(doc, node.get(b"Parent").ok()?)?;
    }
    None
}

fn read_box(doc: &Document, o: &Object) -> Option<[f64; 4]> {
    let Object::Array(a) = o else { return None };
    if a.len() < 4 {
        return None;
    }
    let mut v = [0.0; 4];
    for (slot, item) in v.iter_mut().zip(a) {
        *slot = num(deref(doc, item)?);
    }
    let (x0, x1) = (v[0].min(v[2]), v[0].max(v[2]));
    let (y0, y1) = (v[1].min(v[3]), v[1].max(v[3]));
    (x1 - x0 > 1.0 && y1 - y0 > 1.0 && (x1 - x0) < 100_000.0 && (y1 - y0) < 100_000.0).then_some([x0, y0, x1, y1])
}

/// Page box in points: `(x0, y0, width, height)` before rotation, and the rotation in degrees.
pub fn page_box(doc: &Document, page: &Dictionary) -> (f64, f64, f64, f64, i64) {
    let b = inherited(doc, page, b"CropBox")
        .and_then(|o| read_box(doc, o))
        .or_else(|| inherited(doc, page, b"MediaBox").and_then(|o| read_box(doc, o)))
        .unwrap_or([0.0, 0.0, 612.0, 792.0]);
    let rot = inherited(doc, page, b"Rotate").map_or(0, |o| num(o) as i64).rem_euclid(360);
    (b[0], b[1], b[2] - b[0], b[3] - b[1], rot)
}

fn normalise_filter(name: &[u8]) -> Option<&'static str> {
    Some(match name {
        b"DCTDecode" | b"DCT" => "DCT",
        b"JPXDecode" => "JPX",
        b"CCITTFaxDecode" | b"CCF" => "CCITT",
        b"JBIG2Decode" => "JBIG2",
        b"FlateDecode" | b"Fl" => "Flate",
        b"LZWDecode" | b"LZW" => "LZW",
        b"RunLengthDecode" | b"RL" => "RunLength",
        _ => return None,
    })
}

fn image_filter(doc: &Document, d: &Dictionary) -> &'static str {
    let Some(f) = [&b"Filter"[..], b"F"].iter().find_map(|k| d.get(k).ok()).and_then(|o| deref(doc, o)) else {
        return "raw";
    };
    let names: Vec<&[u8]> = match f {
        Object::Name(n) => vec![n.as_slice()],
        Object::Array(a) => a
            .iter()
            .filter_map(|o| match deref(doc, o) {
                Some(Object::Name(n)) => Some(n.as_slice()),
                _ => None,
            })
            .collect(),
        _ => vec![],
    };
    // Filters are listed in decode order; the codec of the pixels is the last that is not ASCII armour.
    names.iter().rev().find_map(|n| normalise_filter(n)).unwrap_or("raw")
}

#[derive(PartialEq)]
enum Cs {
    Gray,
    Colour,
    Indexed,
    Other,
}

fn colour_space(doc: &Document, o: &Object, depth: usize) -> Cs {
    if depth > 3 {
        return Cs::Other;
    }
    match deref(doc, o) {
        Some(Object::Name(n)) => match n.as_slice() {
            b"DeviceGray" | b"G" | b"CalGray" => Cs::Gray,
            b"DeviceRGB" | b"RGB" | b"DeviceCMYK" | b"CMYK" | b"CalRGB" | b"Lab" => Cs::Colour,
            b"Indexed" | b"I" => Cs::Indexed,
            _ => Cs::Other,
        },
        Some(Object::Array(a)) => {
            let Some(Object::Name(first)) = a.first().and_then(|f| deref(doc, f)) else { return Cs::Other };
            match first.as_slice() {
                b"ICCBased" => {
                    let n = a.get(1).and_then(|s| dict_of(doc, s)).and_then(|d| get_num(doc, d, &[b"N"]));
                    match n.map(|n| n as i64) {
                        Some(1) => Cs::Gray,
                        Some(3 | 4) => Cs::Colour,
                        _ => Cs::Other,
                    }
                }
                b"Indexed" | b"I" => Cs::Indexed,
                _ => colour_space(doc, &a[0], depth + 1),
            }
        }
        _ => Cs::Other,
    }
}

/// The painted image described by `d`, placed by `ctm`, and how much of the page box it covers.
fn image_fact(doc: &Document, d: &Dictionary, ctm: Matrix, page: (f64, f64, f64, f64)) -> Option<ImageFact> {
    let px_w = get_num(doc, d, &[b"Width", b"W"])? as i64;
    let px_h = get_num(doc, d, &[b"Height", b"H"])? as i64;
    if px_w <= 0 || px_h <= 0 || px_w > 1_000_000 || px_h > 1_000_000 {
        return None;
    }
    let is_mask = matches!(
        [&b"ImageMask"[..], b"IM"].iter().find_map(|k| d.get(k).ok()).and_then(|o| deref(doc, o)),
        Some(Object::Boolean(true))
    );
    let bpc = get_num(doc, d, &[b"BitsPerComponent", b"BPC"]).map(|b| b as i64);
    let filter = image_filter(doc, d);
    let cs = [&b"ColorSpace"[..], b"CS"].iter().find_map(|k| d.get(k).ok()).map_or(Cs::Other, |o| colour_space(doc, o, 0));
    let colour = if is_mask || bpc == Some(1) || matches!(filter, "CCITT" | "JBIG2") {
        "bilevel"
    } else {
        match cs {
            Cs::Gray => "gray",
            Cs::Colour => "colour",
            Cs::Indexed => "palette",
            Cs::Other => "unknown",
        }
    };
    let corners = [ctm.apply(0.0, 0.0), ctm.apply(1.0, 0.0), ctm.apply(0.0, 1.0), ctm.apply(1.0, 1.0)];
    let (min_x, max_x) = corners.iter().fold((f64::MAX, f64::MIN), |(lo, hi), c| (lo.min(c.0), hi.max(c.0)));
    let (min_y, max_y) = corners.iter().fold((f64::MAX, f64::MIN), |(lo, hi), c| (lo.min(c.1), hi.max(c.1)));
    let (bx, by, bw, bh) = page;
    let ix = (max_x.min(bx + bw) - min_x.max(bx)).max(0.0);
    let iy = (max_y.min(by + bh) - min_y.max(by)).max(0.0);
    let cover = if bw * bh > 0.0 { (ix * iy) / (bw * bh) } else { 0.0 };
    if !cover.is_finite() {
        return None;
    }
    Some(ImageFact {
        px_w: px_w as u32,
        px_h: px_h as u32,
        placed_w_pt: ctm.x_scale(),
        placed_h_pt: ctm.y_scale(),
        cover,
        colour,
        filter,
        is_mask,
        obj: None,
    })
}

fn stream_bytes(s: &lopdf::Stream) -> Vec<u8> {
    s.decompressed_content_with_limit(STREAM_LIMIT)
        .unwrap_or_else(|_| if s.content.len() <= STREAM_LIMIT { s.content.clone() } else { Vec::new() })
}

impl<'a> Interpreter<'a> {
    pub fn new(doc: &'a Document) -> Self {
        Interpreter { doc, enc_cache: HashMap::new() }
    }

    pub fn page(&mut self, page_id: ObjectId, want_keywords: bool) -> PageResult {
        let doc = self.doc;
        let Ok(page) = doc.get_dictionary(page_id) else {
            return PageResult { facts: PageFacts { damaged: true, ..PageFacts::default() }, ..PageResult::default() };
        };
        let (bx, by, bw, bh, rot) = page_box(doc, page);
        let (w_pt, h_pt) = if rot % 180 == 90 { (bh, bw) } else { (bw, bh) };
        let facts = PageFacts { w_pt, h_pt, ..PageFacts::default() };
        let mut run = Run {
            it: self,
            facts,
            bx,
            by,
            bw,
            bh,
            ops_left: OP_BUDGET,
            cover: 0.0,
            covered: false,
            text: String::new(),
            want_text: true,
            tm: Matrix::IDENTITY,
            tlm: Matrix::IDENTITY,
            leading: 0.0,
            last_y: None,
            last_end_x: 0.0,
            chain: Vec::new(),
        };
        let res = inherited(doc, page, b"Resources").and_then(|o| dict_of(doc, o));
        match doc.get_page_content_with_limit(page_id, STREAM_LIMIT) {
            Ok(data) => match Content::decode(&data) {
                Ok(c) => {
                    if let Some(res) = res {
                        let g = GState { ctm: Matrix::IDENTITY, tr: 0, enc: None, size: 0.0 };
                        run.exec(&c.operations, res, g, 0);
                    } else if c.operations.iter().any(|o| matches!(o.operator.as_str(), "Tj" | "TJ" | "Do" | "BI")) {
                        run.facts.damaged = true;
                    }
                }
                Err(_) => run.facts.damaged = true,
            },
            Err(_) => run.facts.damaged = true,
        }
        let Run { mut facts, text, cover, .. } = run;
        facts.image_cover = cover.min(1.0);
        let mut out = PageResult { text: textstats::stats(&text), ..PageResult::default() };
        if want_keywords {
            out.kw_mask = textstats::keyword_mask(&text);
        }
        out.facts = facts;
        out
    }

    fn encoding(&mut self, res: &'a Dictionary, name: &[u8]) -> (Option<Enc<'a>>, bool) {
        let doc = self.doc;
        let Some(fonts) = res.get(b"Font").ok().and_then(|o| dict_of(doc, o)) else { return (None, false) };
        let Some(entry) = fonts.get(name).ok() else { return (None, false) };
        let id = entry.as_reference().ok();
        let Some(font) = dict_of(doc, entry) else { return (None, false) };
        let type3 = matches!(get_name(doc, font, &[b"Subtype"]), Some(b"Type3"));
        if let Some(id) = id
            && let Some(hit) = self.enc_cache.get(&id)
        {
            return (hit.clone(), type3);
        }
        let enc = font.get_font_encoding(doc).ok().map(Rc::new);
        if let Some(id) = id {
            self.enc_cache.insert(id, enc.clone());
        }
        (enc, type3)
    }
}

impl<'a> Run<'a, '_> {
    fn exec(&mut self, ops: &[Operation], res: &'a Dictionary, g0: GState<'a>, depth: usize) {
        let doc = self.it.doc;
        let mut g = g0;
        let mut stack: Vec<GState<'a>> = Vec::new();
        for op in ops {
            if self.ops_left == 0 {
                self.facts.damaged = true;
                return;
            }
            self.ops_left -= 1;
            let a = &op.operands;
            match op.operator.as_str() {
                "q" => {
                    if stack.len() < 64 {
                        stack.push(g.clone());
                    }
                }
                "Q" => {
                    if let Some(s) = stack.pop() {
                        g = s;
                    }
                }
                "cm" if a.len() >= 6 => {
                    let m = Matrix([num(&a[0]), num(&a[1]), num(&a[2]), num(&a[3]), num(&a[4]), num(&a[5])]);
                    let n = m.then(g.ctm);
                    if n.is_finite() {
                        g.ctm = n;
                    }
                }
                "BT" => {
                    self.tm = Matrix::IDENTITY;
                    self.tlm = Matrix::IDENTITY;
                }
                "Tf" if a.len() >= 2 => {
                    g.size = num(&a[1]);
                    if let Object::Name(n) = &a[0] {
                        let (enc, type3) = self.it.encoding(res, n);
                        g.enc = enc;
                        self.facts.type3 |= type3;
                    }
                }
                "Tr" if !a.is_empty() => g.tr = num(&a[0]) as i64,
                "TL" if !a.is_empty() => self.leading = num(&a[0]),
                "Td" if a.len() >= 2 => self.move_line(num(&a[0]), num(&a[1])),
                "TD" if a.len() >= 2 => {
                    self.leading = -num(&a[1]);
                    self.move_line(num(&a[0]), num(&a[1]));
                }
                "Tm" if a.len() >= 6 => {
                    let m = Matrix([num(&a[0]), num(&a[1]), num(&a[2]), num(&a[3]), num(&a[4]), num(&a[5])]);
                    if m.is_finite() {
                        self.tm = m;
                        self.tlm = m;
                    }
                }
                "T*" => self.move_line(0.0, -self.leading),
                "Tj" if !a.is_empty() => self.show_object(&a[0], &g),
                "TJ" if !a.is_empty() => {
                    if let Object::Array(items) = &a[0] {
                        self.begin_show(&g);
                        for it in items {
                            match it {
                                Object::String(b, _) => self.show_bytes(b, &g),
                                Object::Integer(_) | Object::Real(_) if num(it) < -200.0 && self.want_text => self.text.push(' '),
                                _ => {}
                            }
                        }
                    }
                }
                "'" if !a.is_empty() => {
                    self.move_line(0.0, -self.leading);
                    self.show_object(&a[0], &g);
                }
                "\"" if a.len() >= 3 => {
                    self.move_line(0.0, -self.leading);
                    self.show_object(&a[2], &g);
                }
                "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "S" | "s" | "sh" => self.facts.path_ops += 1,
                "BI" => {
                    if let Some(Object::Stream(s)) = a.first()
                        && let Some(img) = image_fact(doc, &s.dict, g.ctm, (self.bx, self.by, self.bw, self.bh))
                    {
                        self.add_image(img, true);
                    }
                }
                "Do" if !a.is_empty() => {
                    if let Object::Name(n) = &a[0] {
                        self.do_xobject(n, res, &g, depth);
                    }
                }
                _ => {}
            }
        }
    }

    fn do_xobject(&mut self, name: &[u8], res: &'a Dictionary, g: &GState<'a>, depth: usize) {
        let doc = self.it.doc;
        let Some(entry) = res.get(b"XObject").ok().and_then(|o| dict_of(doc, o)).and_then(|d| d.get(name).ok()) else { return };
        let id = entry.as_reference().ok();
        let Some(Object::Stream(s)) = deref(doc, entry) else { return };
        match get_name(doc, &s.dict, &[b"Subtype"]) {
            Some(b"Image") => {
                if let Some(mut img) = image_fact(doc, &s.dict, g.ctm, (self.bx, self.by, self.bw, self.bh)) {
                    img.obj = id;
                    let opaque = !s.dict.has(b"SMask") && !s.dict.has(b"Mask");
                    self.add_image(img, opaque);
                }
            }
            Some(b"Form") if depth < FORM_DEPTH => {
                if let Some(id) = id {
                    if self.chain.contains(&id) {
                        return;
                    }
                    self.chain.push(id);
                }
                let m = match s.dict.get(b"Matrix").ok().and_then(|o| deref(doc, o)) {
                    Some(Object::Array(v)) if v.len() >= 6 => {
                        let f: Vec<f64> = v.iter().map(|o| deref(doc, o).map_or(0.0, num)).collect();
                        Matrix([f[0], f[1], f[2], f[3], f[4], f[5]])
                    }
                    _ => Matrix::IDENTITY,
                };
                let ctm = m.then(g.ctm);
                if ctm.is_finite() {
                    let fres = s.dict.get(b"Resources").ok().and_then(|o| dict_of(doc, o)).unwrap_or(res);
                    if let Ok(c) = Content::decode(&stream_bytes(s)) {
                        let fg = GState { ctm, tr: g.tr, enc: g.enc.clone(), size: g.size };
                        self.exec(&c.operations, fres, fg, depth + 1);
                    } else {
                        self.facts.damaged = true;
                    }
                }
                if id.is_some() {
                    self.chain.pop();
                }
            }
            _ => {}
        }
    }

    fn add_image(&mut self, img: ImageFact, opaque: bool) {
        // Tiny pictures (rules, bullets, tracking pixels) are not content.
        if img.cover < 0.02 && u64::from(img.px_w) * u64::from(img.px_h) < 2_500 {
            return;
        }
        self.cover += img.cover;
        if !self.covered && opaque && !img.is_mask && self.cover >= SCAN_COVER {
            // Text painted so far is under the page-filling picture: an old OCR layer, not visible content.
            self.covered = true;
            self.facts.hidden_chars += self.facts.visible_chars;
            self.facts.visible_chars = 0;
        }
        self.facts.images.push(img);
    }

    fn move_line(&mut self, tx: f64, ty: f64) {
        self.tlm = Matrix::translate(tx, ty).then(self.tlm);
        self.tm = self.tlm;
    }

    fn show_object(&mut self, o: &Object, g: &GState<'a>) {
        if let Object::String(b, _) = o {
            self.begin_show(g);
            self.show_bytes(b, g);
        }
    }

    /// Line and word breaks, from where the text matrix puts this show operation.
    fn begin_show(&mut self, g: &GState<'a>) {
        if !self.want_text || self.text.len() > TEXT_CAP {
            return;
        }
        let full = self.tm.then(g.ctm);
        let (x, y) = full.apply(0.0, 0.0);
        let mut size = g.size.abs() * full.y_scale();
        if size < 1.0 {
            size = 10.0;
        }
        match self.last_y {
            Some(ly) if (y - ly).abs() <= size * 0.3 => {
                if x - self.last_end_x > size * 0.25 && !self.text.ends_with(' ') {
                    self.text.push(' ');
                }
            }
            Some(_) => self.text.push('\n'),
            None => {}
        }
        self.last_y = Some(y);
        self.last_end_x = x;
    }

    fn show_bytes(&mut self, bytes: &[u8], g: &GState<'a>) {
        let decoded = match &g.enc {
            Some(e) => e.bytes_to_string(bytes).unwrap_or_else(|_| bytes.iter().map(|&b| b as char).collect()),
            None => bytes.iter().map(|&b| b as char).collect(),
        };
        let n = decoded.chars().filter(|c| !c.is_whitespace() && !c.is_control()).count() as u32;
        if matches!(g.tr, 3 | 7) {
            self.facts.invisible_chars = self.facts.invisible_chars.saturating_add(n);
            return;
        }
        self.facts.visible_chars = self.facts.visible_chars.saturating_add(n);
        if self.want_text && self.text.len() <= TEXT_CAP {
            self.text.push_str(&decoded);
            let advance =
                decoded.chars().count() as f64 * g.size.abs().max(1.0) * 0.5 * self.tm.x_scale().max(1e-6) * g.ctm.x_scale();
            self.last_end_x += advance;
        }
    }
}
