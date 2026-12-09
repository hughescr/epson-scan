//! Names a directory of text files with Apple's on-device model and times
//! each call: `cargo run --example apple_names -- DIR [--passes N]
//! [--requests OUT]`.
//!
//! Every `*.txt` file of DIR is taken as the first page of one document, in
//! name order, through the same path a scan takes (`NameModel::suggest`, the
//! helper `target/<profile>/scand-apple-name` beside `scand`), and one line
//! is printed for it: the pass, the seconds, the file, the name or the
//! failure. With `--requests OUT`, the request each page makes (the JSON the
//! helper reads) is also written to `OUT/<file>.json`. Then, for the first
//! file only, the prompt is sent past the shared 2,000 character cap,
//! straight to the bridge, to show how the helper fits a long page into the
//! model's context window. Use it on made-up documents only (`tools/synth`,
//! `synth pages --family realistic`): it prints what the model wrote.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;
use std::time::Instant;

use scand::namegen::apple::{Bridge, ProcessBridge, Request};
use scand::namegen::{self, NameModel, request};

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
        // The request each page makes, as the helper reads it on its stdin.
        fs::create_dir_all(out).expect("OUT can be made");
        for file in &files {
            let text = fs::read_to_string(file).expect("a text file");
            let Some(prepared) = request::prepare(&text) else {
                continue;
            };
            let body = serde_json::json!({
                "instructions": request::SYSTEM_TASK,
                "head": request::USER_HEAD,
                "text": prepared,
                "tail": request::USER_TAIL,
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
            let outcome = namer.suggest(&text);
            let seconds = clock.elapsed().as_secs_f64();
            let stem = file.file_stem().unwrap().to_string_lossy();
            match outcome {
                Ok(name) => println!("pass {pass}\t{seconds:.2} s\t{stem}\t{name}"),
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
        let text = fs::read_to_string(first).expect("a text file");
        // Past the shared cap: the same page repeated until it is far too
        // long for the context window.
        let long = format!("{text}\n").repeat(400);
        let clock = Instant::now();
        // A full context window takes longer than the naming deadline.
        let outcome = ProcessBridge::in_dir(helper_dir, Duration::from_secs(60)).name(
            &Request {
                instructions: request::SYSTEM_TASK,
                head: request::USER_HEAD,
                text: &long,
                tail: request::USER_TAIL,
            },
            None,
        );
        println!(
            "long page ({} characters) -> {:?} in {:.2} s",
            long.chars().count(),
            outcome.map(|a| (a.title, a.context_tokens, a.prompt_tokens, a.cut)),
            clock.elapsed().as_secs_f64()
        );
    }
    ExitCode::SUCCESS
}
