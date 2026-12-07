//! Word errors of OCR outputs against a ground-truth text (see `score.rs`
//! for the normalisation). Prints one line per hypothesis file, each edit
//! (`reference word -> output word`), and every line of the hypothesis that
//! contains one of the `--show` substrings.
//!
//! Usage: ovis-wer TRUTH.txt HYP... [--show SUBSTR]...

use ovis_engine::score::{word_diff, word_errors};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let truth_path = args.next().ok_or("usage: ovis-wer TRUTH.txt HYP... [--show SUBSTR]...")?;
    let truth = std::fs::read_to_string(&truth_path).map_err(|e| format!("{truth_path}: {e}"))?;
    let mut hyps = Vec::new();
    let mut show = Vec::new();
    while let Some(a) = args.next() {
        if a == "--show" {
            show.push(args.next().ok_or("--show needs a value")?);
        } else {
            hyps.push(a);
        }
    }
    for p in hyps {
        let hyp = std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?;
        let e = word_errors(&truth, &hyp);
        println!(
            "{p}: {} word errors / {} reference words = {:.2}% (sub {}, del {}, ins {})",
            e.errors(),
            e.ref_words,
            100.0 * e.rate(),
            e.substitutions,
            e.deletions,
            e.insertions
        );
        for (r, h) in word_diff(&truth, &hyp) {
            println!("    {:>24} -> {}", r.as_deref().unwrap_or("(none)"), h.as_deref().unwrap_or("(none)"));
        }
        for line in hyp.lines().filter(|l| show.iter().any(|s| l.contains(s.as_str()))) {
            println!("    | {line}");
        }
    }
    Ok(())
}
