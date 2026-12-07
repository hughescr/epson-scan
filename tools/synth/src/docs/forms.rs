//! Boxed form grids (IRS information returns): cells with a small numbered label and a typed value.
//!
//! Truth order is band by band (cells that start on the same grid row form a band): the label row, then one
//! row per value line, each left to right.

use super::canvas::{Canvas, Font, St, st};

pub struct Grid {
    pub xs: Vec<i32>,
    pub ys: Vec<i32>,
}

pub struct Cell {
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    label: Vec<String>,
    lines: Vec<String>,
    right: bool,
    shade: u8,
    value_dx: Option<i32>,
    top: bool,
    title: bool,
    inline: bool,
}

/// A cell spanning grid columns `c0..c1` and rows `r0..r1`. `label` and `value` use `|` for line breaks.
pub fn cell(c0: usize, c1: usize, r0: usize, r1: usize, label: &str, value: &str) -> Cell {
    let split = |s: &str| s.split('|').filter(|x| !x.is_empty()).map(str::to_string).collect::<Vec<_>>();
    Cell {
        c0,
        c1,
        r0,
        r1,
        label: split(label),
        lines: split(value),
        right: false,
        shade: 255,
        value_dx: None,
        top: false,
        title: false,
        inline: false,
    }
}

impl Cell {
    /// Value right-aligned (amounts).
    pub fn right(mut self) -> Cell {
        self.right = true;
        self
    }

    /// Grey shading behind the cell.
    pub fn shade(mut self, level: u8) -> Cell {
        self.shade = level;
        self
    }

    /// Value starts `dx` pixels from the cell's left edge.
    pub fn at(mut self, dx: i32) -> Cell {
        self.value_dx = Some(dx);
        self
    }

    /// A one-line item: the label at the left and the value at the right of a short cell.
    pub fn inline(mut self) -> Cell {
        self.inline = true;
        self
    }

    /// The label lines are a form title: larger bold type.
    pub fn title(mut self) -> Cell {
        self.title = true;
        self
    }

    /// Values start under the label even in a short cell.
    pub fn top(mut self) -> Cell {
        self.top = true;
        self
    }
}

pub const LABEL: St = st(Font::Narrow, 5.6).grey(0x2c);
pub const VALUE: St = st(Font::Mono, 9.5);

/// Draw the cells and add their truth rows, band by band.
pub fn draw(c: &mut Canvas, g: &Grid, cells: &[Cell]) {
    for k in cells {
        let (x0, x1, y0, y1) = (g.xs[k.c0], g.xs[k.c1], g.ys[k.r0], g.ys[k.r1]);
        if k.shade < 255 {
            c.shade(x0, y0, x1, y1, k.shade);
        }
        c.frame(x0, y0, x1, y1, 3);
    }
    let mut bands: Vec<usize> = cells.iter().map(|k| k.r0).collect();
    bands.sort_unstable();
    bands.dedup();
    for r in bands {
        let mut group: Vec<&Cell> = cells.iter().filter(|k| k.r0 == r).collect();
        group.sort_by_key(|k| k.c0);
        // labels
        for k in &group {
            if k.inline {
                // one-line item: label left, value right, on the same truth line
                let (x0, x1, y0, y1) = (g.xs[k.c0], g.xs[k.c1], g.ys[k.r0], g.ys[k.r1]);
                let ym = (y0 + y1) / 2;
                c.t(st(Font::Sans, 6.5).grey(0x20), x0 + 14, ym - 17, &k.label.join(" "));
                if let Some(v) = k.lines.first() {
                    match k.value_dx {
                        Some(dx) => c.t(st(Font::Mono, 9.0), x0 + dx, ym - 19, v),
                        None => c.r(st(Font::Mono, 9.0), x1 - 18, ym - 19, v),
                    };
                }
                continue;
            }
            for (i, l) in k.label.iter().enumerate() {
                if k.title {
                    let big = if i == 1 { st(Font::SansB, 12.0) } else { st(Font::SansB, 8.0) };
                    c.t(big, g.xs[k.c0] + 14, g.ys[k.r0] + 12 + i as i32 * 46, l);
                } else {
                    c.t(LABEL, g.xs[k.c0] + 12, g.ys[k.r0] + 9 + i as i32 * 26, l);
                }
            }
        }
        c.row();
        let depth = group.iter().filter(|k| !k.inline).map(|k| k.lines.len()).max().unwrap_or(0);
        for i in 0..depth {
            for k in group.iter().filter(|k| !k.inline) {
                let Some(text) = k.lines.get(i) else { continue };
                let (x0, x1, y0, y1) = (g.xs[k.c0], g.xs[k.c1], g.ys[k.r0], g.ys[k.r1]);
                let y = if k.lines.len() == 1 && !k.top && y1 - y0 <= 200 {
                    y1 - 56
                } else {
                    y0 + 24 + (k.label.len() as i32) * 26 + 14 + i as i32 * 40
                };
                if let Some(dx) = k.value_dx {
                    c.t(VALUE, x0 + dx, y, text);
                } else if k.right {
                    c.r(VALUE, x1 - 18, y, text);
                } else {
                    c.t(VALUE, x0 + 16, y, text);
                }
            }
            c.row();
        }
    }
}
