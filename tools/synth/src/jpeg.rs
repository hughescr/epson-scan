//! Baseline JPEG encoder (standard Huffman tables, JFIF, 4:4:4 or 4:2:0, or
//! one gray component). Written here because no JPEG encoder crate is cached;
//! it is checked in the tests by decoding with an independent decoder.

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42,
    49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const Q_LUM: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80,
    62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98,
    112, 100, 103, 99,
];

const Q_CHR: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99,
];

const DC_LUM_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_CHR_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUM_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_LUM_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81,
    0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18,
    0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
    0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5,
    0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
];
const AC_CHR_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHR_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08,
    0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25,
    0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47,
    0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74,
    0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
    0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
    0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4,
    0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
];

/// Chroma subsampling of colour output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subsampling {
    S444,
    S420,
}

/// (code, length) per symbol.
struct Huff {
    code: [u16; 256],
    len: [u8; 256],
}

impl Huff {
    fn new(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut h = Huff { code: [0; 256], len: [0; 256] };
        let (mut code, mut k) = (0u16, 0usize);
        for (l, &n) in bits.iter().enumerate() {
            for _ in 0..n {
                h.code[vals[k] as usize] = code;
                h.len[vals[k] as usize] = (l + 1) as u8;
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        h
    }
}

struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    nbits: u32,
}

impl BitWriter {
    fn put(&mut self, code: u32, len: u32) {
        self.acc = (self.acc << len) | (code & ((1u32 << len) - 1));
        self.nbits += len;
        while self.nbits >= 8 {
            let b = ((self.acc >> (self.nbits - 8)) & 0xFF) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
            self.nbits -= 8;
        }
    }

    fn flush(&mut self) {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.put((1u32 << pad) - 1, pad);
        }
    }
}

fn scaled_table(base: &[u16; 64], quality: u8) -> [u16; 64] {
    let q = u32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut t = [0u16; 64];
    for i in 0..64 {
        t[i] = ((u32::from(base[i]) * scale + 50) / 100).clamp(1, 255) as u16;
    }
    t
}

/// 8x8 forward DCT with the orthonormal basis (separable, matrix form).
struct Dct {
    c: [[f32; 8]; 8],
}

impl Dct {
    fn new() -> Self {
        let mut c = [[0.0f32; 8]; 8];
        for (u, row) in c.iter_mut().enumerate() {
            let a = if u == 0 { (1.0f64 / 8.0).sqrt() } else { 0.5 };
            for (x, v) in row.iter_mut().enumerate() {
                *v = (a * (((2 * x + 1) as f64) * (u as f64) * std::f64::consts::PI / 16.0).cos()) as f32;
            }
        }
        Self { c }
    }

    fn forward(&self, block: &mut [f32; 64]) {
        let mut tmp = [0.0f32; 64];
        for y in 0..8 {
            for u in 0..8 {
                let mut s = 0.0;
                for x in 0..8 {
                    s += self.c[u][x] * block[y * 8 + x];
                }
                tmp[y * 8 + u] = s;
            }
        }
        for u in 0..8 {
            for v in 0..8 {
                let mut s = 0.0;
                for y in 0..8 {
                    s += self.c[v][y] * tmp[y * 8 + u];
                }
                block[v * 8 + u] = s;
            }
        }
    }
}

struct Plane {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl Plane {
    /// 8x8 block at block coordinates (bx, by), edge pixels replicated, level shifted by 128.
    fn block(&self, bx: usize, by: usize, out: &mut [f32; 64]) {
        for y in 0..8 {
            let sy = (by * 8 + y).min(self.h - 1);
            let row = &self.data[sy * self.w..(sy + 1) * self.w];
            for x in 0..8 {
                out[y * 8 + x] = row[(bx * 8 + x).min(self.w - 1)] - 128.0;
            }
        }
    }
}

struct Encoder<'a> {
    bw: BitWriter,
    dct: Dct,
    qt: [&'a [u16; 64]; 2],
    dc: [Huff; 2],
    ac: [Huff; 2],
    pred: [i32; 3],
}

impl Encoder<'_> {
    fn block(&mut self, plane: &Plane, bx: usize, by: usize, comp: usize, table: usize) {
        let mut b = [0.0f32; 64];
        plane.block(bx, by, &mut b);
        self.dct.forward(&mut b);
        let mut q = [0i32; 64];
        for i in 0..64 {
            q[i] = (b[ZIGZAG[i]] / f32::from(self.qt[table][ZIGZAG[i]])).round() as i32;
        }
        let diff = q[0] - self.pred[comp];
        self.pred[comp] = q[0];
        let (cat, bits) = category(diff);
        self.bw.put(u32::from(self.dc[table].code[cat as usize]), u32::from(self.dc[table].len[cat as usize]));
        if cat > 0 {
            self.bw.put(bits, cat);
        }
        let mut run = 0;
        for &v in &q[1..] {
            if v == 0 {
                run += 1;
                continue;
            }
            while run > 15 {
                self.bw.put(u32::from(self.ac[table].code[0xF0]), u32::from(self.ac[table].len[0xF0]));
                run -= 16;
            }
            let (cat, bits) = category(v);
            let sym = (run << 4) as usize | cat as usize;
            self.bw.put(u32::from(self.ac[table].code[sym]), u32::from(self.ac[table].len[sym]));
            self.bw.put(bits, cat);
            run = 0;
        }
        if run > 0 {
            self.bw.put(u32::from(self.ac[table].code[0]), u32::from(self.ac[table].len[0]));
        }
    }
}

/// (magnitude category, extra bits) of a coefficient.
fn category(v: i32) -> (u32, u32) {
    if v == 0 {
        return (0, 0);
    }
    let a = v.unsigned_abs();
    let cat = 32 - a.leading_zeros();
    let bits = if v < 0 { (v - 1) as u32 & ((1 << cat) - 1) } else { v as u32 };
    (cat, bits)
}

fn seg(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
}

/// The body of an APP1 Exif segment holding one IFD0 entry, Orientation (0x0112, SHORT): "Exif\0\0", a big-endian
/// TIFF header whose IFD0 starts at offset 8, one 12-byte entry, and no next IFD.
pub fn exif_orientation_app1(orientation: u8) -> Vec<u8> {
    let mut body = b"Exif\0\0".to_vec();
    body.extend_from_slice(b"MM\0\x2a\0\0\0\x08"); // byte order, magic 42, offset of IFD0
    body.extend_from_slice(&[0, 1]); // one entry
    body.extend_from_slice(&[0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, orientation, 0, 0]); // tag, SHORT, count 1, value left-justified
    body.extend_from_slice(&[0, 0, 0, 0]); // no next IFD
    body
}

#[allow(clippy::too_many_arguments)]
fn headers(
    out: &mut Vec<u8>,
    w: usize,
    h: usize,
    comps: usize,
    sub: Subsampling,
    ql: &[u16; 64],
    qc: &[u16; 64],
    dpi: u16,
    exif: Option<u8>,
) {
    out.extend_from_slice(&[0xFF, 0xD8]);
    let mut jfif = b"JFIF\0\x01\x01\x01".to_vec();
    jfif.extend_from_slice(&dpi.to_be_bytes());
    jfif.extend_from_slice(&dpi.to_be_bytes());
    jfif.extend_from_slice(&[0, 0]);
    seg(out, 0xE0, &jfif);
    if let Some(o) = exif {
        seg(out, 0xE1, &exif_orientation_app1(o));
    }
    for (id, t) in [(0u8, ql), (1u8, qc)].into_iter().take(if comps == 1 { 1 } else { 2 }) {
        let mut body = vec![id];
        body.extend(ZIGZAG.iter().map(|&z| t[z] as u8));
        seg(out, 0xDB, &body);
    }
    let mut sof = vec![8];
    sof.extend_from_slice(&(h as u16).to_be_bytes());
    sof.extend_from_slice(&(w as u16).to_be_bytes());
    sof.push(comps as u8);
    if comps == 1 {
        sof.extend_from_slice(&[1, 0x11, 0]);
    } else {
        let ysamp = if sub == Subsampling::S420 { 0x22 } else { 0x11 };
        sof.extend_from_slice(&[1, ysamp, 0, 2, 0x11, 1, 3, 0x11, 1]);
    }
    seg(out, 0xC0, &sof);
    let tables: [(u8, &[u8; 16], &[u8]); 4] = [
        (0x00, &DC_LUM_BITS, &DC_VALS),
        (0x10, &AC_LUM_BITS, &AC_LUM_VALS),
        (0x01, &DC_CHR_BITS, &DC_VALS),
        (0x11, &AC_CHR_BITS, &AC_CHR_VALS),
    ];
    for (i, (id, bits, vals)) in tables.iter().enumerate() {
        if comps == 1 && i >= 2 {
            break;
        }
        let mut body = vec![*id];
        body.extend_from_slice(*bits);
        body.extend_from_slice(vals);
        seg(out, 0xC4, &body);
    }
    let mut sos = vec![comps as u8];
    if comps == 1 {
        sos.extend_from_slice(&[1, 0x00]);
    } else {
        sos.extend_from_slice(&[1, 0x00, 2, 0x11, 3, 0x11]);
    }
    sos.extend_from_slice(&[0, 63, 0]);
    seg(out, 0xDA, &sos);
}

fn new_encoder<'a>(ql: &'a [u16; 64], qc: &'a [u16; 64]) -> Encoder<'a> {
    Encoder {
        bw: BitWriter { out: Vec::new(), acc: 0, nbits: 0 },
        dct: Dct::new(),
        qt: [ql, qc],
        dc: [Huff::new(&DC_LUM_BITS, &DC_VALS), Huff::new(&DC_CHR_BITS, &DC_VALS)],
        ac: [Huff::new(&AC_LUM_BITS, &AC_LUM_VALS), Huff::new(&AC_CHR_BITS, &AC_CHR_VALS)],
        pred: [0; 3],
    }
}

/// One 8-bit gray component.
pub fn encode_gray(w: usize, h: usize, gray: &[u8], quality: u8, dpi: u16) -> Vec<u8> {
    encode_gray_exif(w, h, gray, quality, dpi, None)
}

/// [`encode_gray`] with an EXIF Orientation tag in an APP1 segment after the JFIF one.
pub fn encode_gray_exif(w: usize, h: usize, gray: &[u8], quality: u8, dpi: u16, exif: Option<u8>) -> Vec<u8> {
    let ql = scaled_table(&Q_LUM, quality);
    let qc = scaled_table(&Q_CHR, quality);
    let mut out = Vec::new();
    headers(&mut out, w, h, 1, Subsampling::S444, &ql, &qc, dpi, exif);
    let mut enc = new_encoder(&ql, &qc);
    let plane = Plane { w, h, data: gray.iter().map(|&v| f32::from(v)).collect() };
    for by in 0..h.div_ceil(8) {
        for bx in 0..w.div_ceil(8) {
            enc.block(&plane, bx, by, 0, 0);
        }
    }
    enc.bw.flush();
    out.extend_from_slice(&enc.bw.out);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// Interleaved 8-bit RGB.
pub fn encode_rgb(w: usize, h: usize, rgb: &[u8], quality: u8, sub: Subsampling, dpi: u16) -> Vec<u8> {
    encode_rgb_exif(w, h, rgb, quality, sub, dpi, None)
}

/// [`encode_rgb`] with an EXIF Orientation tag in an APP1 segment after the JFIF one.
#[allow(clippy::too_many_arguments)]
pub fn encode_rgb_exif(w: usize, h: usize, rgb: &[u8], quality: u8, sub: Subsampling, dpi: u16, exif: Option<u8>) -> Vec<u8> {
    let ql = scaled_table(&Q_LUM, quality);
    let qc = scaled_table(&Q_CHR, quality);
    let mut out = Vec::new();
    headers(&mut out, w, h, 3, sub, &ql, &qc, dpi, exif);
    let mut enc = new_encoder(&ql, &qc);
    let n = w * h;
    let (mut y, mut cb, mut cr) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    for (i, p) in rgb.chunks_exact(3).enumerate() {
        let (r, g, b) = (f32::from(p[0]), f32::from(p[1]), f32::from(p[2]));
        y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        cb[i] = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
        cr[i] = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    }
    let yp = Plane { w, h, data: y };
    match sub {
        Subsampling::S444 => {
            let (cbp, crp) = (Plane { w, h, data: cb }, Plane { w, h, data: cr });
            for by in 0..h.div_ceil(8) {
                for bx in 0..w.div_ceil(8) {
                    enc.block(&yp, bx, by, 0, 0);
                    enc.block(&cbp, bx, by, 1, 1);
                    enc.block(&crp, bx, by, 2, 1);
                }
            }
        }
        Subsampling::S420 => {
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            let down = |src: &[f32]| -> Plane {
                let mut d = vec![0.0f32; cw * ch];
                for cy in 0..ch {
                    let (r0, r1) = ((2 * cy).min(h - 1), (2 * cy + 1).min(h - 1));
                    for cx in 0..cw {
                        let (c0, c1) = ((2 * cx).min(w - 1), (2 * cx + 1).min(w - 1));
                        d[cy * cw + cx] = 0.25 * (src[r0 * w + c0] + src[r0 * w + c1] + src[r1 * w + c0] + src[r1 * w + c1]);
                    }
                }
                Plane { w: cw, h: ch, data: d }
            };
            let (cbp, crp) = (down(&cb), down(&cr));
            for my in 0..h.div_ceil(16) {
                for mx in 0..w.div_ceil(16) {
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        enc.block(&yp, mx * 2 + dx, my * 2 + dy, 0, 0);
                    }
                    enc.block(&cbp, mx, my, 1, 1);
                    enc.block(&crp, mx, my, 2, 1);
                }
            }
        }
    }
    enc.bw.flush();
    out.extend_from_slice(&enc.bw.out);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}
