//! A page under construction: positioned text items, filled rectangles and the truth rows.
//!
//! Text is placed in 300 dpi page pixels (2545 x 3328). Items added since the last `row()` become one
//! truth line, in the order they were added (authors add left to right). Rules, frames, shading and
//! barcode bars carry no truth.

use super::ids;
use crate::trap::Trap;

pub const W: i32 = 2545;
pub const H: i32 = 3328;
pub const LEFT: i32 = 200;
pub const RIGHT: i32 = 2345;
/// Pixels per point at 300 dpi.
pub const PX_PER_PT: f32 = 300.0 / 72.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Font {
    Sans,
    SansB,
    SansI,
    Narrow,
    NarrowB,
    Serif,
    SerifB,
    SerifI,
    Mono,
    MonoB,
    Georgia,
    GeorgiaB,
}

const SUP: &str = "/System/Library/Fonts/Supplemental";

impl Font {
    pub fn path(self) -> String {
        let f = match self {
            Font::Sans => "Arial.ttf",
            Font::SansB => "Arial Bold.ttf",
            Font::SansI => "Arial Italic.ttf",
            Font::Narrow => "Arial Narrow.ttf",
            Font::NarrowB => "Arial Narrow Bold.ttf",
            Font::Serif => "Times New Roman.ttf",
            Font::SerifB => "Times New Roman Bold.ttf",
            Font::SerifI => "Times New Roman Italic.ttf",
            Font::Mono => "Courier New.ttf",
            Font::MonoB => "Courier New Bold.ttf",
            Font::Georgia => "Georgia.ttf",
            Font::GeorgiaB => "Georgia Bold.ttf",
        };
        format!("{SUP}/{f}")
    }

    /// Average advance of running English text, in ems (for wrapping only; boxes are measured).
    pub fn avg_em(self) -> f32 {
        match self {
            Font::Sans | Font::SansI => 0.53,
            Font::SansB => 0.57,
            Font::Narrow => 0.44,
            Font::NarrowB => 0.47,
            Font::Serif | Font::SerifI => 0.47,
            Font::SerifB => 0.50,
            Font::Mono | Font::MonoB => 0.60,
            Font::Georgia => 0.55,
            Font::GeorgiaB => 0.60,
        }
    }
}

/// Font, size in points and ink grey level (0 black .. 255 white; the default is the family's `#141416`).
#[derive(Clone, Copy, Debug)]
pub struct St {
    pub f: Font,
    pub pt: f32,
    pub ink: u8,
}

pub const INK: u8 = 0x14;

pub const fn st(f: Font, pt: f32) -> St {
    St { f, pt, ink: INK }
}

impl St {
    pub const fn grey(self, ink: u8) -> St {
        St { ink, ..self }
    }

    pub fn em(self) -> f32 {
        self.pt * PX_PER_PT
    }

    pub fn color(self) -> String {
        if self.ink == INK { "#141416".into() } else { format!("#{0:02x}{0:02x}{0:02x}", self.ink) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    L,
    R,
    C,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub st: St,
    pub align: Align,
    pub x: i32,
    pub y: i32,
    pub text: String,
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub rgb: [u8; 3],
}

/// A finished page: what the renderer draws and what the truth says.
#[derive(Clone, Debug)]
pub struct PageSpec {
    pub id: String,
    pub doc: String,
    pub doc_type: String,
    pub page: usize,
    pub pages: usize,
    pub items: Vec<Item>,
    pub shapes: Vec<Shape>,
    /// Item indices per truth line.
    pub rows: Vec<Vec<usize>>,
    pub trap: Option<Trap>,
}

impl PageSpec {
    /// Truth lines: the row's item texts joined, whitespace collapsed.
    pub fn truth(&self) -> Vec<String> {
        self.rows
            .iter()
            .map(|r| {
                r.iter()
                    .map(|&i| self.items[i].text.split_whitespace().collect::<Vec<_>>().join(" "))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect()
    }
}

pub struct Canvas {
    items: Vec<Item>,
    shapes: Vec<Shape>,
    rows: Vec<Vec<usize>>,
    cur: Vec<usize>,
    pending: Option<Trap>,
    trap: Option<Trap>,
    under_n: usize,
}

impl Default for Canvas {
    fn default() -> Self {
        Self::new()
    }
}

impl Canvas {
    pub fn new() -> Canvas {
        Canvas { items: Vec::new(), shapes: Vec::new(), rows: Vec::new(), cur: Vec::new(), pending: None, trap: None, under_n: 0 }
    }

    fn push(&mut self, st: St, align: Align, x: i32, y: i32, text: &str) {
        assert!(!text.trim().is_empty(), "blank text item");
        assert!(!text.contains(['\n', '\\']) && !text.starts_with('@'), "unsupported text {text:?}");
        self.cur.push(self.items.len());
        self.items.push(Item { st, align, x, y, text: text.to_string() });
    }

    /// Left-aligned text with its top-left at (x, y).
    pub fn t(&mut self, st: St, x: i32, y: i32, text: &str) -> &mut Self {
        self.push(st, Align::L, x, y, text);
        self
    }

    /// Text whose right edge is at page column `x`.
    pub fn r(&mut self, st: St, x: i32, y: i32, text: &str) -> &mut Self {
        self.push(st, Align::R, x, y, text);
        self
    }

    /// Text centred on page column `x`.
    pub fn c(&mut self, st: St, x: i32, y: i32, text: &str) -> &mut Self {
        self.push(st, Align::C, x, y, text);
        self
    }

    /// End the current truth line.
    pub fn row(&mut self) -> &mut Self {
        if !self.cur.is_empty() {
            if self.pending.is_some() {
                let text: String = self.cur.iter().map(|&i| self.items[i].text.as_str()).collect::<Vec<_>>().join(" ");
                let hit = self.pending.as_ref().is_some_and(|t| text.contains(&t.printed));
                if hit && let Some(mut t) = self.pending.take() {
                    t.line = self.rows.len();
                    self.trap = Some(t);
                }
            }
            self.rows.push(std::mem::take(&mut self.cur));
        }
        self
    }

    /// Left text on its own truth line.
    pub fn line(&mut self, st: St, x: i32, y: i32, text: &str) -> &mut Self {
        self.t(st, x, y, text).row()
    }

    /// Cells of one truth line: (alignment, x, text).
    pub fn cells(&mut self, st: St, y: i32, cells: &[(Align, i32, &str)]) -> &mut Self {
        for &(a, x, s) in cells {
            if !s.trim().is_empty() {
                self.push(st, a, x, y, s);
            }
        }
        self.row()
    }

    /// Word-wrapped paragraph in a column `w` pixels wide; each wrapped line is a truth line. Returns the next y.
    pub fn para(&mut self, st: St, x: i32, y: i32, w: i32, leading: i32, text: &str) -> i32 {
        let max_chars = ((w as f32) / (st.em() * st.f.avg_em())).floor().max(8.0) as usize;
        let mut y = y;
        for l in wrap(text, max_chars) {
            self.line(st, x, y, &l);
            y += leading;
        }
        y
    }

    /// Mark the trap: the first truth line committed from now on whose text contains `printed` is the trap line.
    pub fn trap(&mut self, kind: &str, field: &str, printed: &str, expected: &str, note: &str) {
        self.pending = Some(Trap {
            kind: kind.into(),
            field: field.into(),
            line: 0,
            printed: printed.into(),
            expected: expected.into(),
            note: note.into(),
        });
    }

    pub fn fill(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) -> &mut Self {
        self.shapes.push(Shape { x0, y0, x1, y1, rgb });
        self
    }

    /// A backdrop painted before every other shape (scanner background, receipt paper), in call order.
    pub fn under(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) -> &mut Self {
        self.shapes.insert(self.under_n, Shape { x0, y0, x1, y1, rgb });
        self.under_n += 1;
        self
    }

    /// Horizontal rule from x0 to x1 (inclusive) at y, `w` pixels thick.
    pub fn hrule(&mut self, x0: i32, x1: i32, y: i32, w: i32) -> &mut Self {
        self.fill(x0, y, x1, y + w - 1, [0x14, 0x14, 0x16])
    }

    pub fn vrule(&mut self, x: i32, y0: i32, y1: i32, w: i32) -> &mut Self {
        self.fill(x, y0, x + w - 1, y1, [0x14, 0x14, 0x16])
    }

    /// Rectangle outline `w` pixels thick.
    pub fn frame(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, w: i32) -> &mut Self {
        self.hrule(x0, x1, y0, w).hrule(x0, x1, y1 - w + 1, w).vrule(x0, y0, y1, w).vrule(x1 - w + 1, y0, y1, w)
    }

    /// Light shading behind a form cell.
    pub fn shade(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, level: u8) -> &mut Self {
        self.fill(x0, y0, x1, y1, [level, level, level])
    }

    /// Dashed horizontal line (perforation, cut line).
    pub fn dashed(&mut self, x0: i32, x1: i32, y: i32, dash: i32, gap: i32) -> &mut Self {
        let mut x = x0;
        while x < x1 {
            self.hrule(x, (x + dash - 1).min(x1), y, 3);
            x += dash + gap;
        }
        self
    }

    /// Code 39 barcode of `data`, scaled so one narrow module is `module` pixels; returns its width.
    pub fn barcode(&mut self, x: i32, y: i32, h: i32, module: i32, data: &str) -> i32 {
        let (bars, total) = ids::code39(data);
        for (off, w) in bars {
            self.fill(x + off * module, y, x + (off + w) * module - 1, y + h - 1, [0x10, 0x10, 0x12]);
        }
        total * module
    }

    pub fn finish(mut self, id: &str, doc: &str, doc_type: &str, page: usize, pages: usize) -> PageSpec {
        self.row();
        assert!(self.pending.is_none(), "{id}: the trap value was never printed");
        PageSpec {
            id: id.to_string(),
            doc: doc.to_string(),
            doc_type: doc_type.to_string(),
            page,
            pages,
            items: self.items,
            shapes: self.shapes,
            rows: self.rows,
            trap: self.trap,
        }
    }
}

/// Greedy word wrap at `max` characters.
pub fn wrap(text: &str, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for w in text.split_whitespace() {
        if !cur.is_empty() && cur.chars().count() + 1 + w.chars().count() > max {
            out.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(w);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_collect_items_and_the_trap_binds_to_its_row() {
        let mut c = Canvas::new();
        c.line(st(Font::Sans, 8.0), 10, 10, "first");
        c.trap("total_sum", "total", "12.34", "12.43", "n");
        c.t(st(Font::Sans, 8.0), 10, 50, "Total");
        c.r(st(Font::Sans, 8.0), 500, 50, "12.34");
        c.row();
        let p = c.finish("x", "d", "t", 1, 1);
        assert_eq!(p.truth(), vec!["first".to_string(), "Total 12.34".to_string()]);
        assert_eq!(p.trap.as_ref().map(|t| t.line), Some(1));
    }

    #[test]
    fn wrap_breaks_on_words() {
        assert_eq!(wrap("aa bb cc dd", 5), vec!["aa bb", "cc dd"]);
        assert_eq!(wrap("   ", 5), Vec::<String>::new());
    }
}
