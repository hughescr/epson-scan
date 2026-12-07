//! Clean pages: the rendered PNG, its ground-truth lines and the ink box of
//! every truth line (from `pages/render.zsh`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// Which clean pages: the original stress fixtures, the realistic documents (ids `rd_*`), or both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageFamily {
    Stress,
    Realistic,
    All,
}

impl PageFamily {
    pub fn from_name(s: &str) -> Option<PageFamily> {
        match s {
            "stress" => Some(PageFamily::Stress),
            "realistic" => Some(PageFamily::Realistic),
            "all" => Some(PageFamily::All),
            _ => None,
        }
    }

    pub fn contains(self, id: &str) -> bool {
        let realistic = crate::docs::is_realistic(id);
        match self {
            PageFamily::Stress => !realistic,
            PageFamily::Realistic => realistic,
            PageFamily::All => true,
        }
    }
}

/// An axis-aligned pixel box, half-open (`x1`, `y1` exclusive).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x0: i64,
    pub y0: i64,
    pub x1: i64,
    pub y1: i64,
}

impl Rect {
    pub fn intersects(&self, o: &Rect) -> bool {
        self.x0 < o.x1 && o.x0 < self.x1 && self.y0 < o.y1 && o.y0 < self.y1
    }

    pub fn inflate(&self, d: i64) -> Rect {
        Rect { x0: self.x0 - d, y0: self.y0 - d, x1: self.x1 + d, y1: self.y1 + d }
    }

    pub fn width(&self) -> i64 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> i64 {
        self.y1 - self.y0
    }

    pub fn union(&self, o: &Rect) -> Rect {
        Rect { x0: self.x0.min(o.x0), y0: self.y0.min(o.y0), x1: self.x1.max(o.x1), y1: self.y1.max(o.y1) }
    }
}

/// One clean page.
#[derive(Debug)]
pub struct Page {
    pub id: String,
    pub w: usize,
    pub h: usize,
    /// Interleaved 8-bit RGB.
    pub rgb: Vec<u8>,
    /// Truth text, one entry per non-blank text line, in reading order.
    pub truth: Vec<String>,
    /// Ink box of each truth line (same order).
    pub boxes: Vec<Rect>,
}

impl Page {
    /// Union of every line box.
    pub fn text_bounds(&self) -> Rect {
        self.boxes.iter().skip(1).fold(self.boxes[0], |a, b| a.union(b))
    }
}

/// Decode an 8-bit PNG (gray, gray+alpha, RGB, RGBA or indexed) to RGB.
pub fn read_png_rgb(path: &Path) -> Result<(usize, usize, Vec<u8>), String> {
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut dec = png::Decoder::new(std::io::BufReader::new(file));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or("png too large")?];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("{}: {e}", path.display()))?;
    let (w, h) = (info.width as usize, info.height as usize);
    let data = &buf[..info.buffer_size()];
    let rgb: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => data.to_vec(),
        png::ColorType::Rgba => data.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect(),
        png::ColorType::Grayscale => data.iter().flat_map(|&g| [g, g, g]).collect(),
        png::ColorType::GrayscaleAlpha => data.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0]]).collect(),
        png::ColorType::Indexed => return Err(format!("{}: indexed png not expanded", path.display())),
    };
    Ok((w, h, rgb))
}

/// Load `dir/<id>.png`, `.txt` and `.boxes.tsv`.
pub fn load_page(dir: &Path, id: &str) -> Result<Page, String> {
    let (w, h, rgb) = read_png_rgb(&dir.join(format!("{id}.png")))?;
    let truth_text = fs::read_to_string(dir.join(format!("{id}.txt"))).map_err(|e| format!("{id}.txt: {e}"))?;
    let truth: Vec<String> = truth_text.lines().map(str::to_string).collect();
    let tsv = fs::read_to_string(dir.join(format!("{id}.boxes.tsv"))).map_err(|e| format!("{id}.boxes.tsv: {e}"))?;
    let mut boxes = Vec::new();
    for (n, line) in tsv.lines().enumerate() {
        let f: Vec<i64> = line
            .split('\t')
            .map(|s| s.trim().parse::<i64>().map_err(|e| format!("{id}.boxes.tsv:{n}: {e}")))
            .collect::<Result<_, _>>()?;
        if f.len() != 5 || f[0] != n as i64 {
            return Err(format!("{id}.boxes.tsv:{n}: expected `index x0 y0 x1 y1` in order"));
        }
        boxes.push(Rect { x0: f[1], y0: f[2], x1: f[3], y1: f[4] });
    }
    if boxes.len() != truth.len() || boxes.is_empty() {
        return Err(format!("{id}: {} truth lines but {} boxes", truth.len(), boxes.len()));
    }
    Ok(Page { id: id.to_string(), w, h, rgb, truth, boxes })
}

/// The ids of the pages of a clean directory (`*.boxes.tsv` marks a page), sorted.
pub fn list_ids(dir: &Path) -> Result<Vec<String>, String> {
    let mut ids: Vec<String> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_suffix(".boxes.tsv").map(str::to_string))
        .collect();
    ids.sort();
    Ok(ids)
}

/// Every page of a clean directory, sorted by id.
pub fn load_all(dir: &Path) -> Result<BTreeMap<String, Arc<Page>>, String> {
    let ids = list_ids(dir)?;
    if ids.is_empty() {
        return Err(format!("{}: no pages (run `synth pages` first)", dir.display()));
    }
    let pages: Vec<Result<Page, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = ids.iter().map(|id| s.spawn(move || load_page(dir, id))).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("page loader panicked".into()))).collect()
    });
    let mut out = BTreeMap::new();
    for p in pages {
        let p = p?;
        out.insert(p.id.clone(), Arc::new(p));
    }
    Ok(out)
}
