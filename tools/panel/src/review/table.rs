//! Table items: tokens in tabular content, whose reference line order the
//! owner cannot judge from the page (a row's cells joined across columns,
//! rows read in another order). Such an item asks only for the value at its
//! place; its context is the row as it lies on the page, from Apple Vision's
//! line boxes, never the reference's order.
//!
//! An item is *tabular* when any of these holds ([`Signals`]): its winning
//! support includes a vote from a row rebuilt from geometry
//! (`rebuilt_support`, [`crate::rows`]); its line order is uncertain
//! (`order_uncertain`); another token of its reference line has rebuilt
//! support (the line is a rebuilt row); or its Vision line is a cell of a
//! *grid row* ([`grid_row`]): a row of two or more Vision lines of a few
//! words each, with another such row near it whose cells line up with two of
//! its cells (left or right edges within [`ALIGN_TOL`] of a line height).
//!
//! The *row* of a Vision line ([`row_of`]): the Vision lines that share a
//! row with it (vertical overlap of at least half the smaller height, as in
//! [`crate::rows`]), of a like height, not on top of it side by side, left to
//! right. Its *column header* ([`header_of`]): going up from the cell
//! through the lines that overlap it side by side (at least half the
//! narrower), each within [`HEADER_GAP`] line heights of the one below, the
//! last one reached, when it holds a letter.

use scand::vision::Rect;

use super::locate::same_row;

/// The most two cells of one row may overlap side by side, as a share of the
/// narrower ([`crate::rows::OVERLAP_TOL`]).
pub const OVERLAP_TOL: f64 = crate::rows::OVERLAP_TOL;
/// The most the heights of one row's cells may differ, as a ratio.
pub const HEIGHT_RATIO: f64 = crate::rows::HEIGHT_RATIO;
/// Two cells line up when their left or right edges are this close, as a
/// share of the smaller height.
pub const ALIGN_TOL: f64 = 0.6;
/// A grid row's cells hold at most this many words on average.
pub const MAX_CELL_WORDS: f64 = 5.0;
/// How far (line heights) a grid row's aligned neighbour row may be.
pub const NEAR_ROWS: f64 = 12.0;
/// The largest gap between two cells of a column, in line heights.
pub const HEADER_GAP: f64 = 3.0;

/// Why an item is tabular.
#[allow(clippy::struct_excessive_bools, reason = "independent signals, each reported on its own")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Signals {
    pub rebuilt: bool,
    pub order_uncertain: bool,
    pub rebuilt_line: bool,
    pub grid: bool,
}

impl Signals {
    pub fn any(self) -> bool {
        self.rebuilt || self.order_uncertain || self.rebuilt_line || self.grid
    }
}

fn overlap_x(a: &Rect, b: &Rect) -> f64 {
    a.right().min(b.right()) - a.x.max(b.x)
}

/// The row of Vision line `s` among `lines` (see the module docs), left to
/// right; `s` itself is in it.
pub fn row_of(lines: &[Rect], s: usize) -> Vec<usize> {
    let a = &lines[s];
    let mut row: Vec<usize> = (0..lines.len())
        .filter(|&l| {
            let b = &lines[l];
            l == s
                || (same_row(a, b)
                    && a.height.max(b.height) <= HEIGHT_RATIO * a.height.min(b.height).max(1.0)
                    && overlap_x(a, b) <= OVERLAP_TOL * a.width.min(b.width))
        })
        .collect();
    row.sort_by(|&p, &q| lines[p].x.total_cmp(&lines[q].x).then(p.cmp(&q)));
    // Two other lines on top of each other: the one nearer `s` in height
    // stays.
    let mut out: Vec<usize> = Vec::with_capacity(row.len());
    for l in row {
        if let Some(&p) = out.last()
            && overlap_x(&lines[p], &lines[l]) > OVERLAP_TOL * lines[p].width.min(lines[l].width)
        {
            if p != s && (l == s || (lines[l].y - a.y).abs() < (lines[p].y - a.y).abs()) {
                out.pop();
                out.push(l);
            }
            continue;
        }
        out.push(l);
    }
    out
}

/// Whether Vision line `s` is a cell of a grid row (see the module docs);
/// `words` gives each line's word count.
pub fn grid_row(lines: &[Rect], words: &[usize], s: usize) -> bool {
    let row = row_of(lines, s);
    let short = |r: &[usize]| {
        r.iter().map(|&l| words.get(l).copied().unwrap_or(0)).sum::<usize>() as f64 / r.len() as f64 <= MAX_CELL_WORDS
    };
    if row.len() < 2 || !short(&row) {
        return false;
    }
    let h = lines[s].height.max(1.0);
    let cy = |r: &Rect| r.y + r.height / 2.0;
    for l in 0..lines.len() {
        if row.contains(&l) || (cy(&lines[l]) - cy(&lines[s])).abs() > NEAR_ROWS * h {
            continue;
        }
        let other = row_of(lines, l);
        if other.len() < 2 || other.iter().any(|o| row.contains(o)) || !short(&other) {
            continue;
        }
        let aligned = row
            .iter()
            .filter(|&&a| {
                other.iter().any(|&b| {
                    let (ra, rb) = (&lines[a], &lines[b]);
                    let tol = ALIGN_TOL * ra.height.min(rb.height).max(1.0);
                    (ra.x - rb.x).abs() <= tol || (ra.right() - rb.right()).abs() <= tol
                })
            })
            .count();
        if aligned >= 2 {
            return true;
        }
    }
    false
}

/// The column header of cell `s` (see the module docs): a Vision line above
/// it holding a letter (`has_letter`).
pub fn header_of(lines: &[Rect], has_letter: impl Fn(usize) -> bool, s: usize) -> Option<usize> {
    let cell = &lines[s];
    let h = cell.height.max(1.0);
    let mut above: Vec<usize> = (0..lines.len())
        .filter(|&l| {
            let r = &lines[l];
            l != s && r.bottom() <= cell.y + 0.5 * h && overlap_x(r, cell) >= 0.5 * r.width.min(cell.width)
        })
        .collect();
    above.sort_by(|&a, &b| lines[b].bottom().total_cmp(&lines[a].bottom()));
    let mut top = cell.y;
    let mut last = None;
    for l in above {
        let r = &lines[l];
        if r.bottom() > top + 0.5 * h {
            continue;
        }
        if top - r.bottom() > HEADER_GAP * h {
            break;
        }
        top = r.y;
        last = Some(l);
    }
    last.filter(|&l| has_letter(l))
}

/// The rows self-check: rows rebuilt by [`crate::rows`] (two or more Vision
/// lines joined), and those whose Vision lines are all in the row
/// ([`row_of`]) of their leftmost line, and of those, how many are grid rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Check {
    pub pages: usize,
    pub rebuilt_rows: usize,
    pub same_row: usize,
    pub grid: usize,
    /// Pairs of Vision lines in one rebuilt row, and of those in one row
    /// here.
    pub pairs: usize,
    pub pairs_same: usize,
}

impl Check {
    pub fn add(&mut self, o: &Self) {
        self.pages += o.pages;
        self.rebuilt_rows += o.rebuilt_rows;
        self.same_row += o.same_row;
        self.grid += o.grid;
        self.pairs += o.pairs;
        self.pairs_same += o.pairs_same;
    }

    /// One rebuilt row of Vision lines `members` among `lines`.
    pub fn row(&mut self, lines: &[Rect], words: &[usize], members: &[usize]) {
        let mut m = members.to_vec();
        m.sort_by(|&a, &b| lines[a].x.total_cmp(&lines[b].x));
        m.dedup();
        if m.len() < 2 {
            return;
        }
        self.rebuilt_rows += 1;
        let row = row_of(lines, m[0]);
        self.same_row += usize::from(m.iter().all(|x| row.contains(x)));
        self.grid += usize::from(grid_row(lines, words, m[0]));
        for (k, &a) in m.iter().enumerate() {
            let ra = row_of(lines, a);
            for &b in &m[k + 1..] {
                self.pairs += 1;
                self.pairs_same += usize::from(ra.contains(&b));
            }
        }
    }

    pub fn table(&self) -> String {
        let pct = |a: usize, b: usize| if b == 0 { "-".to_owned() } else { format!("{:.1} %", a as f64 * 100.0 / b as f64) };
        format!(
            "table rows: on {} pages, {} rows rebuilt from geometry by the consensus (two or more Vision lines);\n\
             \x20 all their lines in one row here: {} ({}); line pairs in one row here: {} of {} ({}); grid rows here: {} ({})\n",
            self.pages,
            self.rebuilt_rows,
            self.same_row,
            pct(self.same_row, self.rebuilt_rows),
            self.pairs_same,
            self.pairs,
            pct(self.pairs_same, self.pairs),
            self.grid,
            pct(self.grid, self.rebuilt_rows)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(x: f64, y: f64, w: f64) -> Rect {
        Rect { x, y, width: w, height: 20.0 }
    }

    #[test]
    fn rows_columns_and_headers_from_line_boxes() {
        // A table: a header row, two value rows; and a prose line below.
        let lines = vec![
            r(10.0, 100.0, 80.0),
            r(200.0, 100.0, 60.0),
            r(400.0, 100.0, 70.0),
            r(10.0, 130.0, 80.0),
            r(200.0, 130.0, 60.0),
            r(400.0, 130.0, 70.0),
            r(10.0, 160.0, 80.0),
            r(201.0, 161.0, 58.0),
            r(398.0, 160.0, 72.0),
            r(10.0, 300.0, 600.0),
        ];
        let words = [1, 1, 1, 2, 1, 1, 2, 1, 1, 14];
        assert_eq!(row_of(&lines, 7), [6, 7, 8]);
        assert!(grid_row(&lines, &words, 7));
        // A single line on its row is no grid row.
        assert_eq!(row_of(&lines, 9), [9]);
        assert!(!grid_row(&lines, &words, 9));
        // The header of the middle column; none above the header itself.
        let letters = |l: usize| l < 3;
        assert_eq!(header_of(&lines, letters, 7), Some(1));
        assert_eq!(header_of(&lines, letters, 1), None);
        // A header row of digits is no header.
        assert_eq!(header_of(&lines, |_| false, 7), None);
        // Long cells (two columns of prose) are no grid.
        let prose = [9, 9, 9, 9, 9, 9, 9, 9, 9, 14];
        assert!(!grid_row(&lines, &prose, 7));
        // Short cells whose only aligned neighbour rows are long are no grid.
        let lonely = [1, 1, 1, 12, 12, 12, 12, 12, 12, 14];
        assert!(!grid_row(&lines, &lonely, 1));
        let mut c = Check::default();
        c.row(&lines, &words, &[8, 6, 7]);
        c.row(&lines, &words, &[0, 9]);
        assert_eq!((c.rebuilt_rows, c.same_row, c.grid, c.pairs, c.pairs_same), (2, 1, 2, 4, 3));
    }
}
