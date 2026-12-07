//! `synth`: render the clean pages, generate the degraded set, score readings.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

use serde_json::Value;

use synth::plan::{Family, Filter};
use synth::score::{Score, score, strip_inserted, variant_truth};
use synth::set::{GenOptions, generate, replay};
use synth::stage::{Kind, Severity};
use synth::{check, page, params};

const USAGE: &str = "synth: synthetic OCR test set (see tools/synth in the repository README)

USAGE
  synth pages    [--clean DIR]                       render the clean pages (zsh + ImageMagick)
  synth generate [--clean DIR] [--out DIR] [--seed N] [--jobs N]
                 [--pages a,b] [--stages a,b] [--severities mild,typical,harsh] [--families clean,single,mix]
  synth stages   [--json]                            stage list with parameter ranges per severity
  synth check-pages [--clean DIR]                    do the line boxes cover the ink
  synth replay MANIFEST [--clean DIR] --to FILE      rebuild a variant's image from its manifest alone
  synth score    --set DIR --readings DIR            score DIR/<variant>.txt readings against the truth,
                                                     leaving out the lines each manifest marks damaged

Defaults: --clean out/clean, --out out (both under tools/synth), --seed 20241207, --jobs 6.";

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct Args {
    rest: Vec<String>,
}

impl Args {
    fn flag(&mut self, name: &str) -> bool {
        match self.rest.iter().position(|a| a == name) {
            Some(i) => {
                self.rest.remove(i);
                true
            }
            None => false,
        }
    }

    fn value(&mut self, name: &str) -> Result<Option<String>, String> {
        match self.rest.iter().position(|a| a == name) {
            Some(i) => {
                if i + 1 >= self.rest.len() {
                    return Err(format!("{name} needs a value"));
                }
                let v = self.rest.remove(i + 1);
                self.rest.remove(i);
                Ok(Some(v))
            }
            None => Ok(None),
        }
    }

    fn list<T>(&mut self, name: &str, parse: impl Fn(&str) -> Option<T>) -> Result<Option<Vec<T>>, String> {
        match self.value(name)? {
            None => Ok(None),
            Some(v) => v
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| parse(s).ok_or_else(|| format!("{name}: unknown `{s}`")))
                .collect::<Result<Vec<_>, _>>()
                .map(Some),
        }
    }

    fn done(&self) -> Result<(), String> {
        if self.rest.is_empty() { Ok(()) } else { Err(format!("unexpected arguments: {}", self.rest.join(" "))) }
    }
}

fn family_from(s: &str) -> Option<Family> {
    [Family::Clean, Family::Single, Family::Mix].into_iter().find(|f| f.name() == s)
}

fn run() -> Result<(), String> {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() || argv[0] == "-h" || argv[0] == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let cmd = argv.remove(0);
    let mut a = Args { rest: argv };
    let clean = a.value("--clean")?.map_or_else(|| crate_dir().join("out/clean"), PathBuf::from);
    match cmd.as_str() {
        "pages" => {
            a.done()?;
            let script = crate_dir().join("pages/render.zsh");
            let st = Command::new("zsh").arg(&script).arg(&clean).status().map_err(|e| format!("zsh: {e}"))?;
            if st.success() { Ok(()) } else { Err(format!("{} failed", script.display())) }
        }
        "generate" => {
            let out_dir = a.value("--out")?.map_or_else(|| crate_dir().join("out"), PathBuf::from);
            let seed = a.value("--seed")?.map_or(Ok(20_241_207), |s| s.parse::<u64>().map_err(|e| format!("--seed: {e}")))?;
            let jobs = a.value("--jobs")?.map_or(Ok(6), |s| s.parse::<usize>().map_err(|e| format!("--jobs: {e}")))?;
            let pages = a.list("--pages", |s| Some(s.to_string()))?;
            let mut filter = Filter::default();
            if let Some(v) = a.list("--stages", Kind::from_name)? {
                filter.stages = v;
            }
            if let Some(v) = a.list("--severities", Severity::from_name)? {
                filter.severities = v;
            }
            if let Some(v) = a.list("--families", family_from)? {
                filter.families = v;
            }
            a.done()?;
            let r = generate(&GenOptions { clean_dir: clean, out_dir: out_dir.clone(), seed, jobs, pages, filter })?;
            println!(
                "{} variants from {} pages, {:.1} MB, {:.1} s -> {}",
                r.variants,
                r.pages,
                r.bytes as f64 / 1e6,
                r.seconds,
                out_dir.display()
            );
            Ok(())
        }
        "stages" => {
            let json = a.flag("--json");
            a.done()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&params::table_json()).map_err(|e| e.to_string())?);
                return Ok(());
            }
            println!("stage (group): parameter  mild | typical | harsh");
            for &k in Kind::ALL {
                println!("{} ({})", k.name(), k.group().name());
                for &(n, _, r) in &params::table(k) {
                    let f = |x: (f64, f64)| if x.0 == x.1 { format!("{}", x.0) } else { format!("{}..{}", x.0, x.1) };
                    println!("  {n}: {} | {} | {}", f(r[0]), f(r[1]), f(r[2]));
                }
                let notes = params::extra_notes(k);
                if !notes.is_empty() {
                    println!("  ({notes})");
                }
            }
            Ok(())
        }
        "check-pages" => {
            a.done()?;
            let pages = page::load_all(&clean)?;
            println!("page\tlines\tink_px\tink_outside_boxes\toutside_pct\tempty_boxes");
            for p in pages.values() {
                let c = check::ink_in_boxes(p);
                println!(
                    "{}\t{}\t{}\t{}\t{:.2}\t{}",
                    p.id,
                    p.truth.len(),
                    c.ink_pixels,
                    c.outside,
                    100.0 * c.outside as f64 / c.ink_pixels.max(1) as f64,
                    c.empty_boxes
                );
            }
            Ok(())
        }
        "replay" => {
            let to = a.value("--to")?.ok_or("--to FILE is required")?;
            if a.rest.len() != 1 {
                return Err("replay takes one MANIFEST".into());
            }
            let (_, enc) = replay(&PathBuf::from(&a.rest[0]), &clean)?;
            fs::write(&to, &enc.bytes).map_err(|e| format!("{to}: {e}"))?;
            println!("{} bytes ({}) -> {to}", enc.bytes.len(), enc.format);
            Ok(())
        }
        "score" => {
            let set = PathBuf::from(a.value("--set")?.ok_or("--set DIR is required")?);
            let readings = PathBuf::from(a.value("--readings")?.ok_or("--readings DIR is required")?);
            a.done()?;
            score_set(&set, &readings)
        }
        other => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
}

/// Overlapped lines are always scored; only damaged lines are left out of the truth.
fn score_set(set: &std::path::Path, readings: &std::path::Path) -> Result<(), String> {
    let index: Value = serde_json::from_str(&fs::read_to_string(set.join("index.json")).map_err(|e| format!("index.json: {e}"))?)
        .map_err(|e| e.to_string())?;
    println!(
        "variant\tpage\tfamily\tlabel\tseverity\texcluded\twords\tword_err\tbag_err\tchars\tchar_err\tdigit_strings\tdigit_missing\tdigit_extra\tstar_runs\tstar_missing\tstar_extra\tstar_char_delta"
    );
    let mut by_stage: BTreeMap<(String, String), Score> = BTreeMap::new();
    let mut missing = 0usize;
    for v in index["variants"].as_array().ok_or("variants")? {
        let id = v["variant"].as_str().unwrap_or_default();
        let Ok(reading) = fs::read_to_string(readings.join(format!("{id}.txt"))) else {
            missing += 1;
            continue;
        };
        let m: Value = serde_json::from_str(
            &fs::read_to_string(set.join(v["manifest"].as_str().unwrap_or_default())).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let truth_file = set.join(m["truth"]["file"].as_str().unwrap_or_default());
        let truth_text = fs::read_to_string(&truth_file).map_err(|e| format!("{}: {e}", truth_file.display()))?;
        let truth: Vec<String> = truth_text.lines().map(str::to_string).collect();
        let excluded: Vec<usize> = m["scoring_exclude_lines"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        let inserted: Vec<String> = m["inserted_text"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let s = score(&variant_truth(&truth, &excluded), &strip_inserted(&reading, &inserted));
        let (label, sev) =
            (m["label"].as_str().unwrap_or_default().to_string(), m["severity"].as_str().unwrap_or("-").to_string());
        println!(
            "{id}\t{}\t{}\t{label}\t{sev}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            m["page"].as_str().unwrap_or_default(),
            m["family"].as_str().unwrap_or_default(),
            excluded.len(),
            s.words,
            s.word_err,
            s.bag_err,
            s.chars,
            s.char_err,
            s.digit_strings,
            s.digit_missing,
            s.digit_extra,
            s.star_runs,
            s.star_missing,
            s.star_extra,
            s.star_char_delta
        );
        by_stage.entry((label, sev)).or_default().add(&s);
    }
    println!("\n== per stage and severity, all pages: words word_err | digit strings missing extra | star runs missing extra");
    for ((label, sev), s) in &by_stage {
        println!(
            "{label}\t{sev}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            s.words, s.word_err, s.digit_strings, s.digit_missing, s.digit_extra, s.star_runs, s.star_missing, s.star_extra
        );
    }
    if missing > 0 {
        eprintln!("{missing} variants had no reading file and were skipped");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("synth: {e}");
            ExitCode::FAILURE
        }
    }
}
