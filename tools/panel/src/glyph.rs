//! `panel glyph`: each page's print size as `--ovis-glyph-px` measures it, and
//! the size `engine:ovis` reads it at under two pixel caps.
//!
//! The pages are read by Apple Vision upright, as `scand process` reads them
//! ([`orient::recognize_upright`]); the statistics are scand's own
//! ([`compact::word_heights`], [`compact::smallest_print`],
//! [`compact::least_word_height`], [`compact::text_height`]). The input size
//! is the server's resize of the whole page ([`compact::smart_resize`]) at
//! 2048 x 2048 and 1536 x 1536 pixels; patches are 16 x 16 pixels.
//!
//! One row per page with its id: for the synthetic pages only.

use std::fmt::Write as _;
use std::path::Path;

use scand::orient;
use scand::pipeline::compact::{self, GRID, MIN_PIXELS, PATCH};
use scand::vision;

/// The caps the rows give the input size at.
pub const CAPS: [usize; 2] = [2048 * 2048, 1536 * 1536];

/// One page's row: `(width, height)` upright, the words of at least two
/// letters or digits, and the statistics (`None`: none).
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub width: usize,
    pub height: usize,
    pub words: usize,
    pub smallest: Option<f64>,
    pub least: Option<f64>,
    pub line: Option<f64>,
}

impl Row {
    pub fn of(page: &vision::Page) -> Self {
        let heights = compact::word_heights(page);
        Self {
            width: page.width as usize,
            height: page.height as usize,
            words: heights.len(),
            smallest: compact::smallest_print(&heights),
            least: compact::least_word_height(page),
            line: compact::text_height(page),
        }
    }

    /// The patches of the whole page at the server's resize under `cap`.
    pub fn patches(&self, cap: usize) -> usize {
        let (h, w) = compact::smart_resize(self.height, self.width, GRID, MIN_PIXELS, cap);
        (h / PATCH) * (w / PATCH)
    }

    /// The smallest print at the model's input under `cap` (the page's own
    /// scale to the server's resize).
    pub fn smallest_at(&self, cap: usize) -> Option<f64> {
        let (h, _) = compact::smart_resize(self.height, self.width, GRID, MIN_PIXELS, cap);
        self.smallest.map(|s| s * h as f64 / self.height as f64)
    }
}

fn opt(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_owned(), |x| format!("{x:.1}"))
}

/// The TSV of the pages of `pages_tsv` (`page_id<TAB>group`) whose images are
/// `jpg_dir/<page_id>.jpg`.
pub fn run(pages_tsv: &Path, jpg_dir: &Path) -> Result<String, String> {
    let list = std::fs::read_to_string(pages_tsv).map_err(|e| format!("--pages: {e}"))?;
    let ids: Vec<&str> = list.lines().filter_map(|l| l.split('\t').next()).filter(|id| !id.is_empty()).collect();
    let mut out = String::from(
        "page\twidth\theight\twords2\tsmallest_px\tleast_px\tline_px\tpatches_2048\tpatches_1536\tsmallest_at_2048\tsmallest_at_1536\n",
    );
    for chunk in ids.chunks(16) {
        let images: Vec<Vec<u8>> = chunk
            .iter()
            .map(|id| std::fs::read(jpg_dir.join(format!("{id}.jpg"))).map_err(|e| format!("jpg of a page: {e}")))
            .collect::<Result<_, _>>()?;
        let recognise = |imgs: &[Vec<u8>]| vision::recognize_pages(imgs, &vision::Options::default(), vision::DEFAULT_WORKERS);
        let seen = orient::recognize_upright(&images, orient::Setting::Auto, &recognise);
        for (n, id) in chunk.iter().enumerate() {
            match seen.pages.get(n).and_then(|p| p.as_ref().ok()) {
                Some(page) => {
                    let r = Row::of(page);
                    let _ = writeln!(
                        out,
                        "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        r.width,
                        r.height,
                        r.words,
                        opt(r.smallest),
                        opt(r.least),
                        opt(r.line),
                        r.patches(CAPS[0]),
                        r.patches(CAPS[1]),
                        opt(r.smallest_at(CAPS[0])),
                        opt(r.smallest_at(CAPS[1]))
                    );
                }
                None => {
                    let _ = writeln!(out, "{id}\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-");
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(width: usize, height: usize, smallest: f64) -> Row {
        Row { width, height, words: 10, smallest: Some(smallest), least: Some(smallest), line: Some(smallest) }
    }

    #[test]
    fn a_letter_page_at_300_dpi_is_capped() {
        let r = row(2550, 3300, 30.0);
        let at = |cap| r.patches(cap);
        // 2048^2 = 4194304 px = 16384 patches at most; 1536^2 = 9216.
        assert!(at(CAPS[0]) <= 16384 && at(CAPS[0]) > 15000, "{}", at(CAPS[0]));
        assert!(at(CAPS[1]) <= 9216 && at(CAPS[1]) > 8500, "{}", at(CAPS[1]));
        let s = r.smallest_at(CAPS[1]).unwrap();
        assert!(s < r.smallest_at(CAPS[0]).unwrap() && s > 15.0 && s < 16.5, "{s}");
    }

    #[test]
    fn a_small_page_is_not_enlarged_past_its_grid() {
        let r = row(640, 640, 20.0);
        assert_eq!(r.patches(CAPS[0]), 40 * 40);
        assert_eq!(r.patches(CAPS[1]), 40 * 40);
        assert!((r.smallest_at(CAPS[0]).unwrap() - 20.0).abs() < 1e-9);
    }
}
