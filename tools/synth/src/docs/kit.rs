//! Small layout helpers shared by the statement, bill and business documents.

use super::canvas::{Align, Canvas, Font, St, st};

pub const L: i32 = 200;
pub const R: i32 = 2345;

pub const TXT: St = st(Font::Sans, 8.5);
pub const TXT_B: St = st(Font::SansB, 8.5);
pub const SMALLP: St = st(Font::Serif, 6.5);
pub const TINY: St = st(Font::Sans, 6.5);

/// Company name block: a heavy name, then address lines in small type. Returns the next y.
pub fn letterhead(c: &mut Canvas, name: &str, lines: &[&str], y: i32) -> i32 {
    c.line(st(Font::GeorgiaB, 17.0), L, y, name);
    let mut y = y + 92;
    for l in lines {
        c.line(st(Font::Sans, 7.5), L, y, l);
        y += 38;
    }
    y
}

/// A block of lines (address window, remit-to) at a fixed pitch. Returns the next y.
pub fn block(c: &mut Canvas, s: St, x: i32, y: i32, pitch: i32, lines: &[&str]) -> i32 {
    let mut y = y;
    for l in lines {
        c.line(s, x, y, l);
        y += pitch;
    }
    y
}

/// A shaded table header band with its column titles; returns the next y.
pub fn th(c: &mut Canvas, y: i32, cols: &[(Align, i32, &str)]) -> i32 {
    c.shade(L, y - 12, R, y + 50, 0xe6);
    c.cells(TXT_B, y, cols);
    c.hrule(L, R, y + 50, 2);
    y + 74
}

/// "label ........ value" summary line: label at the left, amount right-aligned at `xr`.
pub fn kv(c: &mut Canvas, s: St, y: i32, x: i32, xr: i32, label: &str, value: &str) {
    c.cells(s, y, &[(Align::L, x, label), (Align::R, xr, value)]);
}

/// Perforation with a "detach" legend, then returns the y below it.
pub fn perforation(c: &mut Canvas, y: i32, legend: &str) -> i32 {
    c.dashed(L, R, y, 26, 16);
    c.line(TINY, L, y + 14, legend);
    y + 70
}

/// Page footer: left legend and right "Page n of m".
pub fn footer(c: &mut Canvas, left: &str, page: usize, pages: usize) {
    c.hrule(L, R, 3170, 2);
    c.cells(TINY, 3190, &[(Align::L, L, left), (Align::R, R, &format!("Page {page} of {pages}"))]);
}
