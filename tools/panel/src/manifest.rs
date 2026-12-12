//! The selection manifest (`selected/manifest.tsv`): one row per page.
//!
//! Only the columns the panel needs are read, by header name: the page id, the
//! PNG's file name, its size and resolution, and the grouping columns of the
//! agreement report (kind, handwriting grade, colour mode, capture source).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// One page of the selection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Page {
    pub id: String,
    /// The document's id and the page's number in it (empty and 0 when the
    /// manifest lacks the columns); used only to match the handwriting
    /// rulings, never printed.
    pub doc_id: String,
    pub page_no: u32,
    /// The PNG, as an absolute path (the manifest's `png` joined to its folder).
    pub png: PathBuf,
    pub width: u32,
    pub height: u32,
    pub dpi_x: f64,
    pub dpi_y: f64,
    pub colour: String,
    pub kind: String,
    pub handwriting: String,
    pub capture: String,
}

/// The longest page side, in inches, that a recorded resolution is believed
/// for. A recorded resolution that would make the page longer than this is a
/// placeholder (a 72 dpi tag on a 300 dpi scan), and the page is taken to be
/// [`ASSUMED_LONG_SIDE_IN`] inches long instead.
pub const PLAUSIBLE_LONG_SIDE_IN: f64 = 17.0;

/// The long side, in inches, assumed for a page whose recorded resolution is
/// not plausible (US Letter).
pub const ASSUMED_LONG_SIDE_IN: f64 = 11.0;

impl Page {
    /// The resolution the panel uses: the recorded one (the larger of the two
    /// axes) if it gives a page of at most [`PLAUSIBLE_LONG_SIDE_IN`] inches,
    /// else the one that makes the long side [`ASSUMED_LONG_SIDE_IN`] inches.
    /// Clamped to scand's accepted 50 to 2400 dpi.
    pub fn effective_dpi(&self) -> f64 {
        let recorded = self.dpi_x.max(self.dpi_y);
        let long = f64::from(self.width.max(self.height));
        let dpi = if recorded.is_finite() && recorded > 0.0 && long / recorded <= PLAUSIBLE_LONG_SIDE_IN {
            recorded
        } else {
            long / ASSUMED_LONG_SIDE_IN
        };
        dpi.clamp(50.0, 2400.0)
    }

    /// The resolution band of the agreement report, from the recorded
    /// vertical resolution.
    pub fn dpi_band(&self) -> &'static str {
        match self.dpi_y {
            d if d <= 100.0 => "<=100",
            d if d <= 200.0 => "101-200",
            d if d <= 300.0 => "201-300",
            _ => ">300",
        }
    }
}

/// Read the manifest at `path`; the PNG names are relative to its folder.
pub fn load(path: &Path) -> Result<Vec<Page>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let dir = path.parent().unwrap_or(Path::new("."));
    parse(&text, dir)
}

/// Parse manifest text; see [`load`].
pub fn parse(text: &str, dir: &Path) -> Result<Vec<Page>, String> {
    let mut lines = text.lines();
    let header = lines.next().ok_or("the manifest is empty")?;
    let index: HashMap<&str, usize> = header.split('\t').enumerate().map(|(i, h)| (h.trim(), i)).collect();
    let col = |name: &str| index.get(name).copied().ok_or_else(|| format!("the manifest has no {name} column"));
    let (id, png, w, h, dx, dy) = (col("page_id")?, col("png")?, col("px_w")?, col("px_h")?, col("dpi_x")?, col("dpi_y")?);
    let (colour, kind, hw, capture) = (col("colour")?, col("kind")?, col("handwriting")?, col("capture")?);
    let (doc, page_no) = (index.get("doc_id").copied(), index.get("page").copied());
    let mut pages = Vec::new();
    for (n, line) in lines.enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let cells: Vec<&str> = line.split('\t').collect();
        let cell = |i: usize| cells.get(i).map(|c| c.trim()).ok_or_else(|| format!("manifest row {} is short", n + 2));
        let number = |i: usize| -> Result<f64, String> {
            cell(i)?.parse::<f64>().map_err(|_| format!("manifest row {}: column {} is not a number", n + 2, i + 1))
        };
        let pixels = |i: usize| -> Result<u32, String> {
            cell(i)?.parse::<u32>().map_err(|_| format!("manifest row {}: column {} is not a pixel count", n + 2, i + 1))
        };
        let id = cell(id)?;
        if id.is_empty() || id.contains(['/', '\\']) || id.starts_with('.') {
            return Err(format!("manifest row {}: unusable page id", n + 2));
        }
        pages.push(Page {
            id: id.to_owned(),
            doc_id: doc.and_then(|i| cells.get(i)).map(|c| c.trim().to_owned()).unwrap_or_default(),
            page_no: page_no.and_then(|i| cells.get(i)).and_then(|c| c.trim().parse().ok()).unwrap_or(0),
            png: dir.join(cell(png)?),
            width: pixels(w)?,
            height: pixels(h)?,
            dpi_x: number(dx)?,
            dpi_y: number(dy)?,
            colour: cell(colour)?.to_owned(),
            kind: cell(kind)?.to_owned(),
            handwriting: cell(hw)?.to_owned(),
            capture: cell(capture)?.to_owned(),
        });
    }
    Ok(pages)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "page_id\tdoc_id\tpng\tsha256\tpage\tpx_w\tpx_h\tdpi_x\tdpi_y\tcolour\tcodec\tmethod\tdetail\tkind\trole\troles\thandwriting\thw_score\tcapture";

    fn row(id: &str, w: u32, h: u32, dpi: u32) -> String {
        format!("{id}\td\t{id}.png\tx\t1\t{w}\t{h}\t{dpi}\t{dpi}\tgray\tDCT\tembedded\t-\tletter\t-\t-\tnone\t0\tscanner")
    }

    #[test]
    fn parses_by_header_and_joins_png_to_folder() {
        let text = format!("{HEADER}\n{}\n\n{}\n", row("a1-p1", 2550, 3300, 300), row("b2-p2", 612, 792, 72));
        let pages = parse(&text, Path::new("/sel")).unwrap();
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].png, PathBuf::from("/sel/a1-p1.png"));
        assert_eq!(pages[0].kind, "letter");
        assert_eq!(pages[1].dpi_band(), "<=100");
        assert_eq!(pages[0].dpi_band(), "201-300");
    }

    #[test]
    fn effective_dpi_replaces_an_implausible_tag() {
        let text = format!("{HEADER}\n{}\n{}\n", row("a", 2550, 3300, 300), row("b", 2550, 3300, 72));
        let pages = parse(&text, Path::new("/")).unwrap();
        assert!((pages[0].effective_dpi() - 300.0).abs() < 1e-9);
        // 3300 px at 72 dpi would be 45.8 inches: taken as 11 inches.
        assert!((pages[1].effective_dpi() - 300.0).abs() < 1e-9);
    }

    #[test]
    fn refuses_a_page_id_that_is_a_path() {
        let text = format!("{HEADER}\n{}\n", row("../x", 10, 10, 300));
        assert!(parse(&text, Path::new("/")).is_err());
    }
}
