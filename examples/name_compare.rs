//! Names page images with Apple's model on this Mac twice, from the text alone
//! and from the picture and the text, and records both:
//!
//! ```text
//! cargo run --release --example name_compare -- --out FILE [--list FILE]
//!     [--prompt-file FILE] [--shorten-prompt-file FILE] [--date YYYY-MM-DD]
//!     [--modes text,image+text] [--blank-text] [--shorten-image] [--reverse]
//!     [IMAGE ...]
//! ```
//!
//! Each IMAGE (a JPEG or PNG of one page; with `--list`, also every
//! non-empty line of that file, in order) is read by Apple Vision as a
//! job's first reading reads a page (brought upright, laid out, no reader:
//! [`PreparedPage::reading_text`]), and the same text is named in each mode
//! of `--modes` (`text`, `image+text`, both by default) through the path a
//! scan takes ([`NameModel::suggest_with_image`], the helper
//! `scand-apple-name` beside this program or one directory above it), the
//! first mode alternating from page to page. In `text` mode the request is
//! the one `scand` sends with `--name-input text` ([`request::SYSTEM_TASK`]).
//! In `image+text` mode the naming request carries the picture (of the page
//! as it reads upright) and the shortening request the text alone, as
//! `scand` sends them by default (`--name-input image+text`,
//! [`NameInput::from_setting`]); with
//! `--shorten-image` the shortening request carries the picture too.
//! `--reverse` names the pages in the opposite order (the index columns stay
//! those of the forward order), so that a timing claim can rest on both
//! orders.
//!
//! Before the first page, with `image+text` among the modes, the helper
//! must say that it attaches pictures and that the model takes them
//! ([`ProcessBridge::takes_pictures`]); a helper built before pictures
//! ignores the picture and would answer from the text, so the run stops
//! instead. Then each mode names the first page that reads once, unrecorded,
//! to warm the model: its seconds are printed as the cold start and are in
//! no total, and in `image+text` mode it must come back with the picture
//! confirmed (`picture: sent`) or the run stops.
//!
//! When the model fails as a service in either mode of a page (it then
//! rests, [`NameModel::rests`]: a timeout, rate limiting, the helper
//! failing), the names of that page in both modes are discarded, both
//! namers are made anew after a pause, and the page is named again; when it
//! fails again the run stops with status 3, after the rows written so far.
//! No row is ever written from a namer that was resting.
//!
//! One tab-separated row per page is appended to `--out`, which must be a
//! regular file (made if missing; a terminal, device or pipe is refused), a
//! header first when the file is empty: the page's index (from 1), its path,
//! the final file name in each mode (`--date`, today by default, as the scan
//! date, so runs compare), and for each mode the outcome as the run logs it
//! (`model`, or `default: <reason and counts>`), what became of the picture
//! (`picture: sent` only when the helper confirmed that it attached it,
//! `picture: not used (<reason>), text only`, `picture: unconfirmed, the
//! request failed`, `-` in text mode), the shortening call (`no`, `skipped`
//! near the deadline, `yes` when its title was used, `yes, still too long,
//! cut` when its title was cut to the room, `yes, refused, cut` or `yes,
//! failed, cut` when the long title was cut instead; with the picture
//! followed by what became of it), the wall
//! seconds of naming without the shortening call and of the shortening
//! call, what the model's source answer came to (`none`, `unusable`, `not
//! on page` when a word of it is not in the page text and it was left out,
//! `found`; `-` without a usable answer) and whether the title opened with
//! words about the scan, which were removed (`yes`, `no`, `-`). A mode not
//! run has `-` in its columns.
//!
//! The closing timings of a mode count only the pages whose request in that
//! mode was answered (for `image+text`, with the picture confirmed); the
//! others (default names without an answer, falls back to the text) are
//! counted, not timed.
//!
//! `--prompt-file` replaces the image naming instructions
//! ([`request::SYSTEM_TASK_IMAGE`]), `--shorten-prompt-file` the image
//! shortening instructions ([`request::SHORTEN_TASK_IMAGE`], where `{most}`
//! is the most characters asked for; used with `--shorten-image`); `scand`
//! has no such option. `--blank-text` gives the model a neutral filler
//! instead of each page's text, to see what the picture alone yields.
//!
//! The terminal shows counts and timings only, never a name, page text or a
//! path given on the command line (an error names the option or the page's
//! index and the kind of error): the names are in the output file. Use it on
//! made-up pages only (`tools/synth`).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use chrono::{FixedOffset, Local, NaiveDate, TimeZone};
use rustix::fs::{FileType, Mode, OFlags};
use scand::namegen::apple::{HELPER_NAME, ProcessBridge};
use scand::namegen::request::{self, ImagePrompts};
use scand::namegen::{
    self, Failure, ImageUse, InputMode, NameInput, NameModel, Named, Shortened, SourceAnswer,
};
use scand::pipeline::{self, PreparedPage, crop::ImageIoCutter};
use scand::scan::name::{self, PLAIN, description_room};
use scand::spool::{NameSource, RecordedName};
use scand::{orient, vision};

const USAGE: &str = "usage: name_compare --out FILE [--list FILE] [--prompt-file FILE] \
[--shorten-prompt-file FILE] [--date YYYY-MM-DD] [--modes text,image+text] [--blank-text] \
[--shorten-image] [--reverse] [IMAGE ...]";

/// The text given instead of each page's with `--blank-text`: enough words
/// to make a request, none about any document.
const FILLER: &str = "text withheld for this comparison run";

/// The wait before a page is named again after the model failed as a
/// service.
const OUTAGE_PAUSE: Duration = Duration::from_secs(15);

/// The exit status when the run stops because the model failed as a service
/// twice on one page, or the image arm cannot be verified.
const STOPPED: u8 = 3;

/// Both modes, in column order.
const BOTH: [InputMode; 2] = [InputMode::Text, InputMode::ImageText];

struct Options {
    out: PathBuf,
    pages: Vec<PathBuf>,
    prompt: Option<PathBuf>,
    shorten_prompt: Option<PathBuf>,
    date: Option<NaiveDate>,
    modes: Vec<InputMode>,
    blank_text: bool,
    shorten_image: bool,
    reverse: bool,
}

/// The options. An error names the option or the page's index and the kind
/// of error, never a path or value given: a path can hold a name made
/// earlier.
fn parse(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut args = args.enumerate().peekable();
    let mut out = None;
    let mut list = None;
    let mut options = Options {
        out: PathBuf::new(),
        pages: Vec::new(),
        prompt: None,
        shorten_prompt: None,
        date: None,
        modes: BOTH.to_vec(),
        blank_text: false,
        shorten_image: false,
        reverse: false,
    };
    while let Some((at, arg)) = args.next() {
        let mut value = || {
            args.next()
                .map(|(_, value)| value)
                .ok_or_else(|| format!("argument {}: the option needs a value", at + 1))
        };
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(value()?)),
            "--list" => list = Some(PathBuf::from(value()?)),
            "--prompt-file" => options.prompt = Some(PathBuf::from(value()?)),
            "--shorten-prompt-file" => options.shorten_prompt = Some(PathBuf::from(value()?)),
            "--date" => {
                options.date = Some(
                    NaiveDate::parse_from_str(&value()?, "%Y-%m-%d")
                        .map_err(|_| "--date: not a date as YYYY-MM-DD".to_owned())?,
                );
            }
            "--modes" => {
                options.modes = value()?
                    .split(',')
                    .map(|m| m.trim().parse::<InputMode>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| "--modes: use text, image+text or both".to_owned())?;
                options.modes.dedup();
                if options.modes.is_empty() {
                    return Err("--modes: no mode".to_owned());
                }
            }
            "--blank-text" => options.blank_text = true,
            "--shorten-image" => options.shorten_image = true,
            "--reverse" => options.reverse = true,
            flag if flag.starts_with("--") => {
                return Err(format!("argument {}: unknown option", at + 1));
            }
            _ => options.pages.push(PathBuf::from(arg)),
        }
    }
    options.out = out.ok_or("--out is required")?;
    if let Some(list) = list {
        let text = fs::read_to_string(&list).map_err(|e| format!("--list: {}", e.kind()))?;
        options.pages.extend(
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(PathBuf::from),
        );
    }
    if options.pages.is_empty() {
        return Err("no page image given".to_owned());
    }
    // The helper runs in `/`, so a relative path would name no picture
    // there (it would fall back to the text alone, as unreadable).
    options.pages = options
        .pages
        .into_iter()
        .enumerate()
        .map(|(at, page)| {
            std::path::absolute(&page).map_err(|e| format!("page {}: {}", at + 1, e.kind()))
        })
        .collect::<Result<_, _>>()?;
    Ok(options)
}

/// `path` opened to append to, made if missing: only a regular file, checked
/// on the opened descriptor, never a terminal, device or pipe (which would
/// show the names), and opened without waiting for a pipe's reader and
/// without becoming a controlling terminal.
fn open_out(path: &Path) -> Result<fs::File, String> {
    let fd = rustix::fs::open(
        path,
        OFlags::WRONLY
            | OFlags::CREATE
            | OFlags::APPEND
            | OFlags::NONBLOCK
            | OFlags::NOCTTY
            | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o644),
    )
    .map_err(|e| format!("--out: {}", std::io::Error::from(e).kind()))?;
    let stat =
        rustix::fs::fstat(&fd).map_err(|e| format!("--out: {}", std::io::Error::from(e).kind()))?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err("--out: not a regular file".to_owned());
    }
    Ok(fs::File::from(fd))
}

/// What one naming in one mode came to.
struct Outcome {
    file_name: String,
    /// `model` or `default: <reason>`, as the run logs it.
    kind: String,
    /// The failure, for a default name.
    failure: Option<Failure>,
    /// What became of the picture, `None` in text mode.
    image: Option<ImageUse>,
    /// What became of the picture, or `-`.
    picture: String,
    /// `no`, `skipped`, `yes` (its title used) or `yes, ..., cut` (the long
    /// title cut instead), with image input followed by what became of the
    /// picture in the shortening call (`yes (picture: sent)`).
    shortened: String,
    /// What the model's source answer came to (`none`, `unusable`, `not on
    /// page`, `found`), or `-` when it gave no usable answer.
    source: String,
    /// The title opened with words about the scan, which were removed:
    /// `yes`, `no`, or `-` without an answer.
    lead_in: String,
    /// The shortening call was made.
    shortening_ran: bool,
    name_seconds: f64,
    shorten_seconds: f64,
    /// The picture was not used and the text went alone.
    fell_back: bool,
    /// The mode's own request was answered: in text mode the model answered,
    /// in image mode it answered with the picture confirmed. Only these are
    /// timed.
    answered: bool,
}

/// Name `text` with `namer` in `mode`, with `image` for the image requests,
/// and the file name it gives on `date`.
fn name_once(
    namer: &NameModel,
    mode: InputMode,
    text: &str,
    image: &Path,
    date: chrono::DateTime<FixedOffset>,
) -> Outcome {
    let clock = Instant::now();
    let outcome = namer.suggest_with_image(
        &[text.to_owned()],
        Some(image),
        None,
        description_room(false),
    );
    let total = clock.elapsed();
    let sent = namer.sent();
    let shortening = sent.and_then(|s| s.shortening);
    let shorten = shortening.map_or(Duration::ZERO, |s| s.took);
    let image_use = sent.and_then(|s| s.image);
    let picture = image_use.map_or_else(|| "-".to_owned(), |image| image.to_string());
    let fell_back = matches!(image_use, Some(ImageUse::TextOnly(_) | ImageUse::Failed(_)));
    let answered = sent.is_some_and(|s| s.tokens.is_some())
        && match mode {
            InputMode::Text => true,
            InputMode::ImageText => image_use == Some(ImageUse::Sent),
        };
    let source = match sent.and_then(|s| s.source) {
        None => "-",
        Some(SourceAnswer::None) => "none",
        Some(SourceAnswer::Unusable) => "unusable",
        Some(SourceAnswer::NotOnPage) => "not on page",
        Some(SourceAnswer::Found(_)) => "found",
    }
    .to_owned();
    let lead_in = match sent {
        Some(s) if s.title_chars.is_some() => if s.lead_in { "yes" } else { "no" }.to_owned(),
        _ => "-".to_owned(),
    };
    let (recorded, kind, failure) = match outcome {
        Ok(Named { title, source }) => (
            RecordedName {
                base: title,
                source: NameSource::Model,
                document_source: source,
            },
            "model".to_owned(),
            None,
        ),
        Err(why) => (
            RecordedName {
                base: PLAIN.to_owned(),
                source: NameSource::Default,
                document_source: None,
            },
            format!("default: {}", namer.explain(why)),
            Some(why),
        ),
    };
    Outcome {
        file_name: name::file_name(&recorded, date, false, 0),
        kind,
        failure,
        image: image_use,
        picture,
        shortened: match shortening {
            None => "no".to_owned(),
            Some(s) if s.outcome == Shortened::Skipped => "skipped".to_owned(),
            Some(s) => {
                let how = match s.outcome {
                    Shortened::StillTooLong(_) => "yes, still too long, cut",
                    Shortened::Rejected(_) => "yes, refused, cut",
                    Shortened::Failed(..) => "yes, failed, cut",
                    Shortened::Accepted | Shortened::Skipped => "yes",
                };
                match s.image {
                    Some(image) => format!("{how} ({image})"),
                    None => how.to_owned(),
                }
            }
        },
        source,
        lead_in,
        shortening_ran: shortening.is_some_and(|s| s.outcome != Shortened::Skipped),
        name_seconds: total.saturating_sub(shorten).as_secs_f64(),
        shorten_seconds: shorten.as_secs_f64(),
        fell_back,
        answered,
    }
}

/// The page's text as a job's first reading gives it, and its bytes as it
/// reads upright if Vision turned it.
fn read_page(image: &[u8]) -> Result<(String, Option<Vec<u8>>), String> {
    let images = vec![image.to_vec()];
    let mut turned = None;
    let pages = pipeline::prepare_upright(
        &images,
        || {
            let recognition =
                orient::recognize_upright(&images, orient::Setting::Auto, &|pages: &[Vec<
                    u8,
                >]| {
                    vision::recognize_pages(
                        pages,
                        &vision::Options::default(),
                        vision::DEFAULT_WORKERS,
                    )
                });
            turned = recognition.turned.first().cloned().flatten();
            recognition
        },
        &[],
        &pipeline::Options::default(),
        &ImageIoCutter,
        None,
    )
    .map_err(|e| e.to_string())?;
    let text = pages
        .first()
        .map_or_else(String::new, PreparedPage::reading_text);
    Ok((text, turned.map(|bytes| bytes.as_ref().clone())))
}

/// The directory of the helper: beside this program (installed), or one
/// directory above it (`target/<profile>/examples/`).
fn helper_dir() -> PathBuf {
    let exe = std::env::current_exe()
        .and_then(fs::canonicalize)
        .expect("this program's path");
    let here = exe.parent().expect("a directory").to_path_buf();
    if here.join(HELPER_NAME).exists() {
        return here;
    }
    here.parent().map_or(here.clone(), Path::to_path_buf)
}

/// The instructions in `path` (the file given to `option`), or `default`.
fn read_prompt(option: &str, path: Option<&PathBuf>, default: &str) -> Result<String, String> {
    match path {
        None => Ok(default.to_owned()),
        Some(path) => fs::read_to_string(path)
            .map(|text| text.trim_end().to_owned())
            .map_err(|e| format!("{option}: {}", e.kind())),
    }
}

/// Totals of one mode for the closing lines.
#[derive(Default)]
struct Totals {
    pages: usize,
    model: usize,
    fell_back: usize,
    shortened: usize,
    /// Naming seconds of the pages whose request in this mode was answered.
    name_seconds: Vec<f64>,
    shorten_seconds: f64,
}

fn header() -> String {
    let mut columns = vec![
        "index".to_owned(),
        "image".to_owned(),
        "name_text".to_owned(),
        "name_image_text".to_owned(),
    ];
    for mode in BOTH {
        for column in [
            "outcome",
            "picture",
            "shortened",
            "name_s",
            "shorten_s",
            "source",
            "lead_in",
        ] {
            columns.push(format!("{mode}_{column}"));
        }
    }
    columns.join("\t")
}

/// The closing lines: per mode, counts, and the timings of the answered
/// requests only.
fn print_totals(totals: &[Totals; 2], outages: usize) {
    for (m, t) in totals.iter().enumerate() {
        if t.pages == 0 {
            continue;
        }
        let mut sorted = t.name_seconds.clone();
        sorted.sort_by(f64::total_cmp);
        let timing = if sorted.is_empty() {
            "no answered request to time".to_owned()
        } else {
            let mean = sorted.iter().sum::<f64>()
                / f64::from(u32::try_from(sorted.len()).unwrap_or(u32::MAX));
            format!(
                "naming over {} answered requests: mean {mean:.2} s, median {:.2} s, max {:.2} s",
                sorted.len(),
                sorted[sorted.len() / 2],
                sorted[sorted.len() - 1],
            )
        };
        println!(
            "{}: {} pages, {} model names, {} default names, {} picture fallbacks, {} not \
             timed, {} shortening calls; {timing}; shortening {:.2} s in all",
            BOTH[m],
            t.pages,
            t.model,
            t.pages - t.model,
            t.fell_back,
            t.pages - sorted.len(),
            t.shortened,
            t.shorten_seconds
        );
    }
    println!("{outages} pages named again after the model failed as a service");
}

/// The pages' indexes (from 0) in the order they are named.
fn run_order(count: usize, reverse: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..count).collect();
    if reverse {
        order.reverse();
    }
    order
}

/// The modes of `modes`, as indexes into [`BOTH`], in the order they name
/// the page at position `nth` of the run: the first mode alternates.
fn mode_order(modes: &[InputMode], nth: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..2).filter(|&m| modes.contains(&BOTH[m])).collect();
    if nth % 2 == 1 {
        order.reverse();
    }
    order
}

/// Name one page in the modes of `order` with `namers`. `Err` with the
/// modes whose namer now rests (the model failed as a service): the names
/// are not to be used.
fn name_pair(
    namers: &[NameModel; 2],
    order: &[usize],
    text: &str,
    picture: &Path,
    date: chrono::DateTime<FixedOffset>,
) -> Result<[Option<Outcome>; 2], Vec<String>> {
    let mut results: [Option<Outcome>; 2] = [None, None];
    for &m in order {
        results[m] = Some(name_once(&namers[m], BOTH[m], text, picture, date));
    }
    let resting: Vec<String> = order
        .iter()
        .filter(|&&m| namers[m].rests())
        .map(|&m| {
            let why = results[m]
                .as_ref()
                .and_then(|r| r.failure)
                .map_or("in the shortening call", Failure::label);
            format!("{} ({why})", BOTH[m])
        })
        .collect();
    if resting.is_empty() {
        Ok(results)
    } else {
        Err(resting)
    }
}

/// Stops the run unless the image arm can be verified: the helper says that
/// it attaches pictures and the model takes them.
fn preflight(dir: &Path, modes: &[InputMode]) -> Result<(), String> {
    if !modes.contains(&InputMode::ImageText) {
        return Ok(());
    }
    match ProcessBridge::in_dir(dir.to_path_buf(), namegen::APPLE_TIMEOUT).takes_pictures() {
        Some(true) => Ok(()),
        Some(false) => Err("image+text: the model on this Mac does not take pictures".to_owned()),
        None => Err(format!(
            "image+text: {HELPER_NAME} does not confirm that it attaches pictures (missing, \
             model unavailable, or a helper built before pictures: install the one built with \
             this program)"
        )),
    }
}

#[allow(clippy::too_many_lines)] // one flat run: options, pages, rows, totals
fn main() -> ExitCode {
    let options = match parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    // The Vision self-check, as every program that reads with Vision does
    // it: a damaged model is repaired by removing this program's own model
    // cache and starting again with the same arguments.
    if let Err(damaged) = vision::health::startup(&mut std::io::stderr()) {
        eprintln!("name_compare: {damaged}");
        return ExitCode::from(7);
    }
    let prompts = match (
        read_prompt(
            "--prompt-file",
            options.prompt.as_ref(),
            request::SYSTEM_TASK_IMAGE,
        ),
        read_prompt(
            "--shorten-prompt-file",
            options.shorten_prompt.as_ref(),
            request::SHORTEN_TASK_IMAGE,
        ),
    ) {
        (Ok(naming), Ok(shortening)) => ImagePrompts { naming, shortening },
        (Err(why), _) | (_, Err(why)) => {
            eprintln!("{why}");
            return ExitCode::from(2);
        }
    };
    let offset = Local::now().fixed_offset().offset().to_owned();
    let day = options.date.unwrap_or_else(|| Local::now().date_naive());
    let Some(date) = offset
        .from_local_datetime(&day.and_hms_opt(12, 0, 0).expect("noon"))
        .single()
    else {
        eprintln!("--date: no such local time");
        return ExitCode::from(2);
    };
    let mut out = match open_out(&options.out) {
        Ok(out) => out,
        Err(why) => {
            eprintln!("{why}");
            return ExitCode::from(2);
        }
    };
    let dir = helper_dir();
    if let Err(why) = preflight(&dir, &options.modes) {
        eprintln!("{why}; not run");
        return ExitCode::from(STOPPED);
    }
    let fresh = || {
        BOTH.map(|mode| {
            NameModel::apple(Box::new(ProcessBridge::in_dir(
                dir.clone(),
                namegen::APPLE_TIMEOUT,
            )))
            .with_input(if options.shorten_image {
                NameInput::both(mode)
            } else {
                NameInput::from_setting(mode)
            })
            .with_image_prompts(prompts.clone())
        })
    };
    let mut namers = fresh();
    if out.metadata().map_or(0, |m| m.len()) == 0 {
        let _ = writeln!(out, "{}", header());
    }
    // A turned page's upright bytes, for the picture.
    let upright = std::env::temp_dir().join(format!("name_compare-{}.jpg", std::process::id()));
    let mut totals: [Totals; 2] = Default::default();
    let mut unread = 0;
    let mut outages = 0;
    let mut warmed = false;
    let started = Instant::now();
    let count = options.pages.len();
    for (nth, at) in run_order(count, options.reverse).into_iter().enumerate() {
        let index = at + 1;
        let path = &options.pages[at];
        let read = fs::read(path)
            .map_err(|e| e.kind().to_string())
            .and_then(|bytes| read_page(&bytes));
        let (text, turned) = match read {
            Ok(read) => read,
            Err(why) => {
                unread += 1;
                eprintln!("page {index}: not read ({why})");
                continue;
            }
        };
        let text = if options.blank_text {
            FILLER.to_owned()
        } else {
            text
        };
        let picture = match &turned {
            Some(bytes) if fs::write(&upright, bytes).is_ok() => upright.as_path(),
            _ => path.as_path(),
        };
        let order = mode_order(&options.modes, nth);
        if !warmed {
            // The cold start, in no total: each mode names this page once.
            let mut cold = Vec::new();
            for &m in &order {
                let warm = name_once(&namers[m], BOTH[m], &text, picture, date);
                if namers[m].rests() {
                    let _ = fs::remove_file(&upright);
                    eprintln!(
                        "warm-up: the model failed as a service in {}; not run",
                        BOTH[m]
                    );
                    return ExitCode::from(STOPPED);
                }
                if BOTH[m] == InputMode::ImageText && warm.image != Some(ImageUse::Sent) {
                    let _ = fs::remove_file(&upright);
                    eprintln!(
                        "warm-up: the image+text request did not carry the picture ({}); not run",
                        warm.picture
                    );
                    return ExitCode::from(STOPPED);
                }
                cold.push(format!("{} {:.2} s", BOTH[m], warm.name_seconds));
            }
            println!("cold start (in no total): {}", cold.join("; "));
            warmed = true;
        }
        let mut tries = 0;
        let results = loop {
            match name_pair(&namers, &order, &text, picture, date) {
                Ok(results) => break Some(results),
                Err(resting) => {
                    outages += 1;
                    tries += 1;
                    eprintln!(
                        "page {index}: the model failed as a service in {}; its names are \
                         discarded",
                        resting.join(", ")
                    );
                    if tries > 1 {
                        break None;
                    }
                    thread::sleep(OUTAGE_PAUSE);
                    namers = fresh();
                }
            }
        };
        let _ = fs::remove_file(&upright);
        let Some(results) = results else {
            eprintln!("page {index}: failed again; run stopped, earlier rows are written");
            print_totals(&totals, outages);
            return ExitCode::from(STOPPED);
        };
        let mut row = vec![index.to_string(), path.display().to_string()];
        for result in &results {
            row.push(
                result
                    .as_ref()
                    .map_or("-".to_owned(), |r| r.file_name.clone()),
            );
        }
        let mut shown = Vec::new();
        for (m, result) in results.iter().enumerate() {
            match result {
                Some(r) => {
                    row.extend([
                        r.kind.clone(),
                        r.picture.clone(),
                        r.shortened.clone(),
                        format!("{:.2}", r.name_seconds),
                        format!("{:.2}", r.shorten_seconds),
                        r.source.clone(),
                        r.lead_in.clone(),
                    ]);
                    let t = &mut totals[m];
                    t.pages += 1;
                    t.model += usize::from(r.failure.is_none());
                    t.fell_back += usize::from(r.fell_back);
                    t.shortened += usize::from(r.shortening_ran);
                    if r.answered {
                        t.name_seconds.push(r.name_seconds);
                    }
                    t.shorten_seconds += r.shorten_seconds;
                    shown.push(format!(
                        "{} {:.2} s + {:.2} s{}",
                        BOTH[m],
                        r.name_seconds,
                        r.shorten_seconds,
                        if r.answered { "" } else { " (not timed)" }
                    ));
                }
                None => row.extend(std::iter::repeat_n("-".to_owned(), 7)),
            }
        }
        // Tabs and line breaks in a field (a path) would break the row.
        let row: Vec<String> = row
            .into_iter()
            .map(|field| field.replace(['\t', '\n', '\r'], " "))
            .collect();
        if writeln!(out, "{}", row.join("\t")).is_err() {
            eprintln!("--out: cannot write");
            return ExitCode::FAILURE;
        }
        println!("page {index}/{count}: {}", shown.join("; "));
    }
    println!(
        "{count} pages in {:.1} s, {unread} not read",
        started.elapsed().as_secs_f64()
    );
    print_totals(&totals, outages);
    ExitCode::SUCCESS
}
