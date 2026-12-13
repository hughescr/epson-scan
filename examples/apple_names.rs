//! Names a directory of text files with Apple's model on this Mac and times
//! each call: `cargo run --example apple_names -- DIR [--passes N]
//! [--requests OUT]`.
//!
//! Every `*.txt` file of DIR is one document, in name order; a form feed
//! (U+000C) in it separates its pages. Each goes through the same path a scan
//! takes (`NameModel::suggest_until`, the helper
//! `target/<profile>/scand-apple-name` beside `scand`), and one line is
//! printed for it: the pass, the seconds, the file, the description as a
//! file name holds it (`<Source> - <Title>`) or the failure, and the counts
//! of the `name:` log line. With `--requests OUT`, the first
//! request each document makes (the JSON the helper reads) is also written to
//! `OUT/<file>.json`. Then, for the first file only, its first page repeated
//! far past the context window is sent straight to the bridge, once with the
//! token budget and once without, to show how the helper fits a long page.
//! Use it on made-up documents only (`tools/synth`,
//! `synth pages --family realistic`): it prints what the model wrote.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;
use std::time::Instant;

use scand::namegen::apple::{Bridge, ProcessBridge, Request};
use scand::namegen::{self, NameModel, request};
use scand::scan::name;
use scand::spool::{NameSource, RecordedName};

/// A document file's pages.
fn pages_of(text: &str) -> Vec<String> {
    text.split('\u{c}').map(str::to_owned).collect()
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next().map(PathBuf::from) else {
        eprintln!("usage: apple_names DIR [--passes N]");
        return ExitCode::from(2);
    };
    let mut passes = 2;
    let mut requests: Option<PathBuf> = None;
    while let Some(flag) = args.next() {
        match (flag.as_str(), args.next()) {
            ("--passes", Some(n)) => passes = n.parse().unwrap_or(2),
            ("--requests", Some(dir)) => requests = Some(PathBuf::from(dir)),
            _ => {
                eprintln!("usage: apple_names DIR [--passes N] [--requests OUT]");
                return ExitCode::from(2);
            }
        }
    }
    // The helper is beside `scand`, one directory above this example's
    // (`target/<profile>/examples/`).
    let exe = std::env::current_exe()
        .and_then(fs::canonicalize)
        .expect("this program's path");
    let helper_dir = exe
        .parent()
        .and_then(std::path::Path::parent)
        .expect("target/<profile>")
        .to_path_buf();
    let bridge = ProcessBridge::in_dir(helper_dir.clone(), namegen::APPLE_TIMEOUT);
    println!("availability: {:?}", bridge.check());
    let namer = NameModel::apple(Box::new(bridge.clone()));
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("DIR is readable")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "txt"))
        .collect();
    files.sort();
    if let Some(out) = &requests {
        // The first request each document makes, as the helper reads it on
        // its stdin.
        fs::create_dir_all(out).expect("OUT can be made");
        for file in &files {
            let text = fs::read_to_string(file).expect("a text file");
            let Some(document) = request::prepare_document(&pages_of(&text)) else {
                continue;
            };
            let (head, text) = match document.with_next().filter(|_| document.sparse()) {
                Some(both) => (request::USER_HEAD_PAGES, both),
                None => (request::USER_HEAD, document.first.clone()),
            };
            let body = serde_json::json!({
                "instructions": request::SYSTEM_TASK,
                "head": head,
                "text": text,
                "tail": request::USER_TAIL,
                "budget": request::TOKEN_BUDGET,
            });
            let name = file.file_name().expect("a file name");
            fs::write(out.join(name).with_extension("json"), body.to_string())
                .expect("OUT is writable");
        }
    }
    let mut failures = 0;
    for pass in 1..=passes {
        for file in &files {
            let text = fs::read_to_string(file).expect("a text file");
            let clock = Instant::now();
            let outcome = namer.suggest_until(&pages_of(&text), None);
            let seconds = clock.elapsed().as_secs_f64();
            let stem = file.file_stem().unwrap().to_string_lossy();
            match outcome {
                Ok(got) => {
                    // The description as a file name without a suffix
                    // holds it, and the counts of the `name:` line.
                    let recorded = RecordedName {
                        base: got.title,
                        source: NameSource::Model,
                        document_source: got.source,
                    };
                    let fitted = name::fit_for(&recorded, "");
                    let counts = namer
                        .sent()
                        .map(|s| format!("{s}; {}", s.outcome(&fitted)))
                        .unwrap_or_default();
                    println!(
                        "pass {pass}\t{seconds:.2} s\t{stem}\t{}\t({counts})",
                        fitted.text
                    );
                }
                Err(why) => {
                    failures += 1;
                    println!(
                        "pass {pass}\t{seconds:.2} s\t{stem}\tFAILED: {}",
                        namer.explain(why)
                    );
                }
            }
        }
    }
    println!("failures: {failures} of {}", files.len() * passes);
    if let Some(first) = files.first() {
        long_page(first, helper_dir);
    }
    ExitCode::SUCCESS
}

/// The first page of `file` repeated far past the window, sent with the
/// token budget and without one.
fn long_page(file: &std::path::Path, helper_dir: PathBuf) {
    let text = fs::read_to_string(file).expect("a text file");
    let page = pages_of(&text).swap_remove(0);
    let long = format!("{page}\n").repeat(400);
    // Without a budget the whole window is used, which takes longer than the
    // naming deadline.
    let bridge = ProcessBridge::in_dir(helper_dir, Duration::from_secs(60));
    for budget in [request::TOKEN_BUDGET, u64::from(u32::MAX)] {
        let clock = Instant::now();
        let outcome = bridge.name(
            &Request {
                image: None,
                instructions: request::SYSTEM_TASK,
                head: request::USER_HEAD,
                text: &long,
                tail: request::USER_TAIL,
                budget,
                deadline: None,
            },
            None,
        );
        println!(
            "long page ({} characters, budget {budget}) -> {:?} in {:.2} s",
            long.chars().count(),
            outcome.map(|a| (a.title, a.context_tokens, a.prompt_tokens, a.cut)),
            clock.elapsed().as_secs_f64()
        );
    }
}
