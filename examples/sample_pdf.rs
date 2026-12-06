//! Throwaway driver: build a PDF from scanner JPEGs and OCR word boxes.
//!
//! ```text
//! sample_pdf OUT.pdf PAGE.jpg WORDS.json [PAGE.jpg WORDS.json ...]
//! ```
//!
//! `WORDS.json` is either the output of `vision-words.swift`
//! (`{"lines":[{"words":[{"text","x","y","w","h"}]}]}`) or a flat
//! `{"words":[...]}`. Boxes are in image pixels, origin top-left.
//!
//! Environment: `DPI` (default 300) is the scan resolution. `REPEAT` (default
//! one) writes the whole page list that many times, re-reading each JPEG from
//! disk, to exercise a long document.
//!
//! Also writes `OUT.pdf.expected.json`, the words and page sizes the PDF
//! should report (first pass only), for `tools/pdf-text-check.swift`.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

use scand::pdf::{Page, PdfWriter, Word};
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

fn read_words(path: &str) -> Result<Vec<Word>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let mut flat: Vec<&Value> = Vec::new();
    if let Some(lines) = json.get("lines").and_then(Value::as_array) {
        for line in lines {
            flat.extend(
                line.get("words")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten(),
            );
        }
    } else if let Some(words) = json.get("words").and_then(Value::as_array) {
        flat.extend(words);
    } else {
        return Err(format!("{path}: no \"lines\" or \"words\""));
    }
    flat.into_iter()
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
        .collect()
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
    let all_words: Vec<Vec<Word>> = pairs
        .iter()
        .map(|(_, w)| read_words(w))
        .collect::<Result<_, _>>()?;

    let file = File::create(out_path).map_err(|e| format!("{out_path}: {e}"))?;
    let mut writer =
        PdfWriter::new(Counting(BufWriter::new(file), 0)).map_err(|e| e.to_string())?;
    let mut jpeg_total = 0u64;
    let mut expected = Vec::new();
    for pass in 0..repeat {
        for ((jpeg_path, _), words) in pairs.iter().zip(&all_words) {
            let jpeg = fs::read(jpeg_path).map_err(|e| format!("{jpeg_path}: {e}"))?;
            jpeg_total += jpeg.len() as u64;
            let report = writer
                .add_page(&Page {
                    jpeg: &jpeg,
                    dpi,
                    words,
                })
                .map_err(|e| format!("{jpeg_path}: {e}"))?;
            if report.words_skipped > 0 {
                eprintln!("{jpeg_path}: {} words skipped", report.words_skipped);
            }
            if pass > 0 {
                continue; // keep memory flat when measuring long documents
            }
            expected.push(serde_json::json!({
                "width_pt": report.width_pt,
                "height_pt": report.height_pt,
                "dpi": dpi,
                "words": words.iter().map(|w| serde_json::json!({
                    "text": w.text, "x": w.x, "y": w.y, "w": w.width, "h": w.height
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
