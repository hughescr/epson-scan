//! Throwaway driver: build a PDF from scanner JPEGs and OCR word boxes.
//!
//! ```text
//! sample_pdf OUT.pdf PAGE.jpg WORDS.json [PAGE.jpg WORDS.json ...]
//! ```
//!
//! `WORDS.json` is the output of `vision-words.swift`
//! (`{"lines":[{"words":[{"text","x","y","w","h"}]}]}`). Each entry of
//! `lines` becomes one [`Line`] whose baseline and text height are fitted to
//! its word boxes with [`Line::from_boxes`]. Vision sometimes splits one
//! printed row into two entries (`PHILADELPHIA PA` and `0 19255`); entries on
//! the same row, less than three text heights apart, are first merged into one
//! line so that a viewer selects along the row. Boxes are in image pixels,
//! origin top-left.
//!
//! Environment: `DPI` (default 300) is the scan resolution. `REPEAT` (default
//! one) writes the whole page list that many times, re-reading each JPEG from
//! disk, to exercise a long document. `MERGE_ROWS=0` keeps Vision's entries as
//! separate lines. `FIT_REPORT=1` prints, for every line, the fitted baseline
//! and how far each word's box bottom is from it.
//!
//! Also writes `OUT.pdf.expected.json`, the lines (words, fitted baseline and
//! height) and page sizes the PDF should report (first pass only), for
//! `tools/pdf-text-check.swift`.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

use scand::pdf::{Line, Page, PdfWriter, Word};
use serde_json::Value;

/// Counts the bytes that pass through it.
struct Counting<W: Write>(W, u64);

impl<W: Write> Write for Counting<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.0.write(buf)?;
        self.1 += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

/// The word groups of a `vision-words.swift` file, one per Vision line.
fn read_groups(path: &str) -> Result<Vec<Vec<Word>>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let lines = json
        .get("lines")
        .and_then(Value::as_array)
        .ok_or(format!("{path}: no \"lines\""))?;
    lines
        .iter()
        .map(|line| {
            line.get("words")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|w| {
                    let num = |k: &str| {
                        w.get(k)
                            .and_then(Value::as_f64)
                            .ok_or(format!("{path}: word without {k}"))
                    };
                    let text = w
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or(format!("{path}: word without text"))?;
                    Ok(Word::new(text, num("x")?, num("y")?, num("w")?, num("h")?))
                })
                .collect::<Result<Vec<Word>, String>>()
        })
        .collect()
}

/// The box `(left, top, right, bottom)` around some words.
fn extent(words: &[Word]) -> (f64, f64, f64, f64) {
    words.iter().fold(
        (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ),
        |(l, t, r, b), w| {
            (
                l.min(w.x),
                t.min(w.y),
                r.max(w.x + w.width),
                b.max(w.y + w.height),
            )
        },
    )
}

/// Whether two word groups are fragments of one printed row: their boxes
/// overlap vertically by at least half of the shorter one, and the left one
/// ends before the right one starts, or overlaps it by less than a quarter of
/// a text height, and the gap is less than three text heights. (Vision reports
/// "PHILADELPHIA PA" and "0 19255" as two lines.)
fn same_row(a: &[Word], b: &[Word]) -> bool {
    let ((al, at, ar, ab), (bl, bt, br, bb)) = (extent(a), extent(b));
    let overlap = ab.min(bb) - at.max(bt);
    let shorter = (ab - at).min(bb - bt);
    let taller = (ab - at).max(bb - bt);
    let gap = if al <= bl { bl - ar } else { al - br };
    overlap >= shorter / 2.0 && (-0.25 * taller..3.0 * taller).contains(&gap)
}

/// Merge fragments of one printed row into one group, words in left-to-right
/// order; the groups keep the order of their first fragment.
fn merge_rows(mut groups: Vec<Vec<Word>>) -> Vec<Vec<Word>> {
    'again: loop {
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                if same_row(&groups[i], &groups[j]) {
                    let mut tail = groups.remove(j);
                    groups[i].append(&mut tail);
                    groups[i].sort_by(|p, q| p.x.total_cmp(&q.x));
                    continue 'again;
                }
            }
        }
        return groups;
    }
}

/// The lines of a `vision-words.swift` file, each fitted from its word boxes.
/// With `merge`, fragments of one printed row become one line. A group with no
/// usable word box is dropped (with a note).
fn read_lines(path: &str, merge: bool) -> Result<Vec<Line>, String> {
    let groups = read_groups(path)?;
    let groups = if merge { merge_rows(groups) } else { groups };
    let mut out = Vec::new();
    for words in groups {
        match Line::from_boxes(words) {
            Some(line) => out.push(line),
            None => eprintln!("{path}: a line without a usable word box was dropped"),
        }
    }
    Ok(out)
}

/// Print each line's fitted baseline and each word's distance from it
/// (positive: the word's box bottom is below the baseline).
fn report_fit(lines: &[Line]) {
    for (n, line) in lines.iter().enumerate() {
        let (b0, b1) = (line.baseline.start, line.baseline.end);
        let slope = (b1.1 - b0.1) / (b1.0 - b0.0);
        let offsets: Vec<String> = line
            .words
            .iter()
            .map(|w| {
                let base = b0.1 + slope * (w.x + w.width / 2.0 - b0.0);
                format!("{:+.1}", w.y + w.height - base)
            })
            .collect();
        let text: Vec<&str> = line.words.iter().map(|w| w.text.as_str()).collect();
        eprintln!(
            "line {n}: slope {slope:+.4} height {:.1} offsets [{}] {:?}",
            line.height,
            offsets.join(" "),
            text.join(" ")
        );
    }
}

#[allow(clippy::cast_precision_loss)] // a percentage for display
fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 3 || args.len().is_multiple_of(2) {
        return Err(
            "usage: sample_pdf OUT.pdf PAGE.jpg WORDS.json [PAGE.jpg WORDS.json ...]".into(),
        );
    }
    let dpi: f64 = env::var("DPI")
        .ok()
        .map_or(Ok(300.0), |v| v.parse().map_err(|e| format!("DPI: {e}")))?;
    let repeat: usize = env::var("REPEAT")
        .ok()
        .map_or(Ok(1), |v| v.parse().map_err(|e| format!("REPEAT: {e}")))?;
    let out_path = &args[0];
    let pairs: Vec<(&str, &str)> = args[1..]
        .chunks(2)
        .map(|c| (c[0].as_str(), c[1].as_str()))
        .collect();
    // `MERGE_ROWS=0` keeps Vision's lines as they are.
    let merge = env::var("MERGE_ROWS").map_or(true, |v| v != "0");
    let all_lines: Vec<Vec<Line>> = pairs
        .iter()
        .map(|(_, w)| read_lines(w, merge))
        .collect::<Result<_, _>>()?;
    if env::var_os("FIT_REPORT").is_some() {
        for lines in &all_lines {
            report_fit(lines);
        }
    }

    let file = File::create(out_path).map_err(|e| format!("{out_path}: {e}"))?;
    let mut writer =
        PdfWriter::new(Counting(BufWriter::new(file), 0)).map_err(|e| e.to_string())?;
    let mut jpeg_total = 0u64;
    let mut expected = Vec::new();
    for pass in 0..repeat {
        for ((jpeg_path, _), lines) in pairs.iter().zip(&all_lines) {
            let jpeg = fs::read(jpeg_path).map_err(|e| format!("{jpeg_path}: {e}"))?;
            jpeg_total += jpeg.len() as u64;
            let report = writer
                .add_page(&Page {
                    jpeg: &jpeg,
                    dpi,
                    lines,
                })
                .map_err(|e| format!("{jpeg_path}: {e}"))?;
            if report.words_skipped > 0 || report.lines_skipped > 0 {
                eprintln!(
                    "{jpeg_path}: {} words and {} lines skipped",
                    report.words_skipped, report.lines_skipped
                );
            }
            if pass > 0 {
                continue; // keep memory flat when measuring long documents
            }
            expected.push(serde_json::json!({
                "width_pt": report.width_pt,
                "height_pt": report.height_pt,
                "dpi": dpi,
                "lines": lines.iter().map(|l| serde_json::json!({
                    "baseline": [l.baseline.start, l.baseline.end],
                    "height": l.height,
                    "words": l.words.iter().map(|w| serde_json::json!({
                        "text": w.text, "x": w.x, "y": w.y, "w": w.width, "h": w.height
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
            }));
        }
    }
    let mut sink = writer.finish().map_err(|e| e.to_string())?;
    sink.flush().map_err(|e| e.to_string())?;
    let pdf_bytes = sink.1;
    let expected_path = format!("{out_path}.expected.json");
    let doc = serde_json::json!({ "pages": expected });
    fs::write(
        &expected_path,
        serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{expected_path}: {e}"))?;
    println!(
        "{out_path}: {} pages, {pdf_bytes} bytes; input JPEGs {jpeg_total} bytes; overhead {} bytes ({:.3}%)",
        pairs.len() * repeat,
        pdf_bytes.saturating_sub(jpeg_total),
        (pdf_bytes as f64 - jpeg_total as f64) / jpeg_total as f64 * 100.0
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("sample_pdf: {e}");
            ExitCode::FAILURE
        }
    }
}
