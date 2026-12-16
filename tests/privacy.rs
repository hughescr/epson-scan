//! The default text of every report is free of document text.
//!
//! A scan of private mail must not leak into a terminal, a log or a pasted bug
//! report through the program's own messages. The `Display` of the summary
//! and of each error holds counts, indices, reader names, timings and error
//! kinds only. The words themselves, an error body, a CLI diagnostic or a
//! recognised line are available from separate, explicit formatters.

use std::time::Duration;

use scand::imageio::PixelRect;
use scand::pipeline::crop::{Cutter, ScaledRect};
use scand::pipeline::{Options, PreparedPage, ReadOutcome, ReaderInfo, prepare_page};
use scand::reader::{MultiRequest, ReadError, Reader, Scope};
use scand::tiebreak;
use scand::vision::{self, Point, Rect, VisionError};

/// A word nobody would write by accident; any report that holds it leaks.
const SECRET: &str = "ZEBRAFISH";

fn corners(r: Rect) -> [Point; 4] {
    [
        Point { x: r.x, y: r.y },
        Point {
            x: r.x + r.width,
            y: r.y,
        },
        Point {
            x: r.x + r.width,
            y: r.y + r.height,
        },
        Point {
            x: r.x,
            y: r.y + r.height,
        },
    ]
}

/// A small count as a coordinate multiplier.
fn f(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(0))
}

fn text_line(text: &str, y: f64) -> vision::Line {
    let words = text
        .split(' ')
        .enumerate()
        .map(|(i, w)| {
            let bounds = Rect {
                x: 20.0 + 100.0 * f(i),
                y,
                width: 90.0,
                height: 30.0,
            };
            vision::Word {
                text: w.to_owned(),
                bounds,
                corners: corners(bounds),
            }
        })
        .collect();
    let bounds = Rect {
        x: 20.0,
        y,
        width: 100.0 * f(text.split(' ').count()),
        height: 30.0,
    };
    vision::Line {
        text: text.to_owned(),
        candidates: vec![text.to_owned()],
        bounds,
        corners: corners(bounds),
        words,
    }
}

fn outcome(reader: &str, result: Result<String, ReadError>) -> ReadOutcome {
    ReadOutcome {
        reader: reader.to_owned(),
        block: None,
        started: Duration::ZERO,
        elapsed: Duration::from_millis(5),
        result,
    }
}

/// A page with [`SECRET`] material in some of its words, read by readers that
/// replace one word, dispute another, fail with private diagnostics, and one
/// that is garbage (dropped by the guardrail).
fn busy_summary() -> scand::pipeline::PageSummary {
    busy_page().summary
}

/// The prepared page behind [`busy_summary`].
fn busy_page() -> PreparedPage {
    let vision =
        "Dear ZEBRAFISHA customer your ZEBRAFISHB balance is ZEBRAFISHC today and we thank you";
    let page = vision::Page {
        width: 2000,
        height: 2000,
        lines: vec![text_line(vision, 100.0)],
    };
    // Two readers agree on three changes: one replaces, one is a dispute (a
    // third reader keeps Vision's word), one is not similar (held, disputed).
    let agree =
        "Dear ZEBRAFISHA QQQQQQQQ your ZEBRAFISHQ balance is ZEBRAFISHD today and we thank you";
    let third =
        "Dear ZEBRAFISHA QQQQQQQQ your ZEBRAFISHZ balance is ZEBRAFISHC today and we thank you";
    let names = [
        "r-one", "r-two", "r-three", "r-four", "r-five", "r-six", "r-seven",
    ];
    let readers: Vec<ReaderInfo> = names
        .iter()
        .map(|n| ReaderInfo {
            name: (*n).to_owned(),
            scope: Scope::Page,
        })
        .collect();
    let outcomes = vec![
        outcome("r-one", Ok(agree.to_owned())),
        outcome("r-two", Ok(agree.to_owned())),
        outcome(
            "r-three",
            Err(ReadError::Http {
                status: 500,
                body: format!("{SECRET} body"),
            }),
        ),
        outcome(
            "r-four",
            Err(ReadError::Protocol(format!("{SECRET} diagnostic"))),
        ),
        outcome(
            "r-five",
            Err(ReadError::Malformed(format!("{SECRET} json"))),
        ),
        outcome("r-six", Ok(format!("{SECRET} {SECRET} {SECRET} {SECRET}"))),
        outcome("r-seven", Ok(third.to_owned())),
    ];
    prepare_page(&page, &readers, &outcomes, &Options::default())
}

#[test]
fn a05_the_default_summary_holds_no_document_text() {
    let summary = busy_summary();
    assert!(
        !summary.replaced.is_empty()
            && !summary.disputed.is_empty()
            && !summary.held_dissimilar.is_empty(),
        "the fixture must exercise replacements, disputes and holds: {summary:?}"
    );
    assert_ne!(summary.discarded.len(), 0);
    let text = summary.to_string();
    assert!(!text.contains(SECRET), "{text}");
    for word in ["Dear", "customer", "balance", "today", "your"] {
        assert!(!text.contains(word), "{word} leaked: {text}");
    }
    // What it does hold: counts, indices, reader names, kinds.
    assert!(text.contains("r-one") && text.contains("r-three"), "{text}");
    assert!(text.contains("500"), "{text}");
    assert!(text.contains("replaced"), "{text}");
}

/// Cuts a small PNG-looking blob for every crop.
struct BlobCutter;

impl Cutter for BlobCutter {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        rects
            .iter()
            .map(|_| Ok(b"\x89PNG\r\n\x1a\nblob".to_vec()))
            .collect()
    }

    fn cut_scaled(&self, image: &[u8], jobs: &[ScaledRect]) -> Vec<Result<Vec<u8>, String>> {
        let rects: Vec<PixelRect> = jobs.iter().map(|j| j.rect).collect();
        self.cut(image, &rects)
    }
}

/// A tiebreaker that picks the second candidate of every dispute it is shown,
/// and whose failures carry private text.
struct SecondChoice {
    fail: bool,
}

impl Reader for SecondChoice {
    fn name(&self) -> &'static str {
        "judge"
    }

    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Err(ReadError::Protocol("not used".to_owned()))
    }

    fn ask(&self, request: &MultiRequest<'_>) -> Result<String, ReadError> {
        if self.fail {
            return Err(ReadError::Http {
                status: 503,
                body: format!("{SECRET} body"),
            });
        }
        let numbers: Vec<&str> = request
            .text
            .lines()
            .filter_map(|l| l.strip_prefix("Dispute "))
            .filter_map(|l| l.split(' ').next())
            .collect();
        let entries: Vec<String> = numbers.iter().map(|n| format!("\"{n}\": \"B\"")).collect();
        Ok(format!("{{{}}}", entries.join(", ")))
    }
}

fn tiebroken(fail: bool) -> (PreparedPage, tiebreak::Report) {
    let mut pages = [busy_page()];
    let tiers: Vec<Box<dyn Reader>> = vec![Box::new(SecondChoice { fail })];
    let report = tiebreak::run(
        &mut pages,
        &[b"page".to_vec()],
        &tiers,
        &BlobCutter,
        &tiebreak::Options::default(),
    );
    let [page] = pages;
    (page, report)
}

#[test]
fn a05_tiebreak_output_holds_no_document_text_unless_asked() {
    for fail in [false, true] {
        let (page, report) = tiebroken(fail);
        assert!(!report.requests.is_empty(), "the fixture has disputes");
        assert_ne!(page.summary.tiebreak.len(), 0);
        assert_ne!(page.summary.tiebreak_records.len(), 0);
        let mut shown = vec![page.summary.to_string()];
        shown.extend(report.requests.iter().map(ToString::to_string));
        shown.extend(page.summary.tiebreak.iter().map(ToString::to_string));
        for text in &shown {
            assert!(!text.contains(SECRET), "{text}");
            assert!(!text.contains("QQQQQQQQ"), "{text}");
            for word in ["Dear", "customer", "balance", "today", "your"] {
                assert!(!text.contains(word), "{word} leaked: {text}");
            }
        }
        let all = shown.join("\n");
        assert!(all.contains("judge"), "{all}");
        if fail {
            assert!(all.contains("503"), "{all}");
        }
        // With the text asked for, the candidates and outcomes are listed.
        let with_text = page.summary.with_text().to_string();
        assert!(with_text.contains("tiebreak word"), "{with_text}");
        assert!(with_text.contains(SECRET), "{with_text}");
        assert!(with_text.contains("judge"), "{with_text}");
    }
}

/// The README with every run of white space as one space.
fn readme() -> String {
    let text = std::fs::read_to_string(format!("{}/README.md", env!("CARGO_MANIFEST_DIR")))
        .expect("README.md");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn the_readme_says_exactly_what_each_tiebreak_context_level_sends() {
    let readme = readme();
    // `none` does not keep the text on the Mac, because the pictures of the
    // disputed lines and the candidate readings still go, so the README must
    // not say it does.
    assert!(
        !readme.contains("or a local tier to keep the text on this machine"),
        "the README still promises that `none` keeps text on this machine"
    );
    for needed in [
        "At every context level the tiebreaker receives the candidate readings and an image of each disputed word's line",
        "`none` omits only the surrounding text",
        "To keep everything on this Mac use a local tier or no `--tiebreak`",
        "every ASCII digit in the context text is replaced by `#`",
        "a word that was ever disputed is a gap in the text of every tier",
    ] {
        assert!(readme.contains(needed), "the README lacks: {needed}");
    }
}

#[test]
fn the_readme_says_exactly_what_name_model_sends_and_to_whom() {
    let readme = readme();
    for needed in [
        "On by default, with Apple's language model running on this Mac",
        "passes the first page's text, and by default its picture, to the Foundation Models service of this Mac and contains no network code",
        "It is a capability probe",
        "`--name-model none` turns the feature off: no model is asked and nothing is sent",
        "The corrected text of the first page (the first page kept after blank sides are dropped), in reading order, and to the Apple model by default the picture of that page too",
        // The picture goes by default, to Apple's model only, can be turned
        // off, and its file does not outlive naming.
        "`--name-input image+text` (config `name_input`; the default) gives the Apple model the picture of the first kept page",
        "`--name-input text` sends the text alone",
        "and deletes it when naming ends",
        "A reader model is always sent the text alone, and no picture is written for it",
        "so later pages are not sent, with two exceptions for the Apple model, which then gets the first page followed by the next page that has text",
        "when the first page has fewer than 10 words",
        "in one second attempt when the first page alone gave no usable title",
        "The numbers on the page are sent as printed",
        "gets the first page cut to 2,000 characters at a word boundary",
        "A first page with fewer than 5 words (with the next page, if the first has fewer than 10) sends nothing",
        "To the model named by `--name-model` and nowhere else",
        "With `claude:<model>` this text leaves the Mac",
        "a host that is not this machine is refused unless `--allow-remote-readers` is given",
        "`--name-context none` (config key `name_context`; `first-page` is the default) turns the feature off",
        "and never in a log line",
        "a page can make the description misleading or unwanted",
        // Numbers may be in a name, and the model reads the page's numbers.
        "Numbers are allowed in the name",
        "nothing checks which number it picks, so an account or policy number can still reach the name",
        "The title and the source are text from your document",
    ] {
        assert!(readme.contains(needed), "the README lacks: {needed}");
    }
    // Only what the helper does is claimed, not what Apple's service does;
    // and no rule that keeps numbers out of a name is claimed.
    for overclaim in [
        "nothing leaves the Mac",
        "so the text stays on this Mac",
        "cannot reach a file name",
        "never reaches a file name",
        "no long number",
        "and by default no image",
    ] {
        assert!(
            !readme.contains(overclaim),
            "the README claims more than the helper can: {overclaim}"
        );
    }
}

#[test]
fn a05_read_errors_name_their_kind_and_never_their_payload() {
    let payload = format!("{SECRET} payload");
    let errors = [
        ReadError::Spawn(payload.clone()),
        ReadError::Protocol(payload.clone()),
        ReadError::Http {
            status: 503,
            body: payload.clone(),
        },
        ReadError::Transport(payload.clone()),
        ReadError::Malformed(payload.clone()),
        ReadError::Image(payload.clone()),
        ReadError::Truncated(payload.clone()),
    ];
    for error in &errors {
        let text = error.to_string();
        assert!(!text.contains(SECRET), "{error:?} leaks: {text}");
        assert_ne!(text.len(), 0);
    }
    assert!(
        ReadError::Http {
            status: 503,
            body: String::new()
        }
        .to_string()
        .contains("503")
    );
    assert!(
        ReadError::Timeout(Duration::from_secs(7))
            .to_string()
            .contains('7')
    );
}

/// `scand scan`'s job step, through the public API: what it prints, what its
/// result shows and what its manifest records hold counts, indices and paths,
/// never a word read from a page. Real `ImageIO` decodes the blank-side
/// check; Vision is a fake that "reads" the secret.
#[test]
#[allow(clippy::too_many_lines)] // one scenario, set up in full
fn a05_scan_job_output_holds_no_document_text() {
    use chrono::{FixedOffset, TimeZone};
    use scand::esci2::session::ScanSink;
    use scand::esci2::token::{PageEnd, PageStart, Side};
    use scand::scan::acquire::{Acquired, scan_params};
    use scand::scan::job::{BlankCheck, OnFailure, Settings, finish};
    use scand::scan::name::NoSuggestion;
    use scand::scan::outcome::{Link, ScanEnd, ScannerStatus};
    use scand::spool::{JobInfo, JobParams, MANIFEST_NAME, Origin, Spool, SpoolLimits};
    use scand::trigger::Feeder;

    let fixture = |dir: &str, name: &str| {
        std::fs::read(format!(
            "{}/tests/fixtures/{dir}/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let text_side = fixture("vision", "upright.jpg");
    let blank_side = fixture("scan", "blank-white.jpg");
    let root = std::env::temp_dir().join(format!("scand-privacy-scan-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let out = root.join("out");
    std::fs::create_dir_all(&out).unwrap();

    let started = FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap();
    let mut spool = Spool::create(
        &root.join("spool"),
        "job",
        started,
        JobParams::from_para(&scan_params(300)),
        JobInfo {
            origin: Origin::Manual,
            out_dir: out.clone(),
            name: None,
            on_failure: OnFailure::PublishPartial,
            keep_spool: true,
        },
        SpoolLimits {
            min_free_bytes: 0,
            ..SpoolLimits::default()
        },
    )
    .unwrap();
    for (side, bytes) in [(Side::A, &text_side), (Side::B, &blank_side)] {
        spool
            .side_started(
                side,
                PageStart {
                    width: 850,
                    padding: 10,
                    height_estimate: 1550,
                },
            )
            .unwrap();
        spool.data(side, bytes).unwrap();
        spool
            .side_ended(
                side,
                PageEnd {
                    width: 850,
                    height: 1550,
                },
            )
            .unwrap();
    }
    let acquired = Acquired {
        end: ScanEnd::Complete,
        scanner: ScannerStatus {
            link: Link::Up,
            feeder: Some(Feeder::Empty),
        },
        warnings: Vec::new(),
        feed: None,
    };
    let text_page = vision::Page {
        width: 900,
        height: 360,
        lines: vec![text_line(
            &format!("Dear {SECRET} customer your balance is due"),
            100.0,
        )],
    };
    // The reading check's reader of the drawn pages: a fake that reads the
    // secret too, with three words changed (the page fails the check, which
    // must say so in counts only).
    let mut misread = scand::pageimage::verify::words_of(&text_page);
    for w in misread.iter_mut().take(3) {
        w.text.push_str("42");
    }
    let read_drawings = |files: &[Vec<u8>], _: Option<&std::sync::atomic::AtomicBool>| {
        files.iter().map(|_| Some(misread.clone())).collect()
    };
    let settings = Settings {
        out_dir: &out,
        name: None,
        keep_spool: true,
        on_failure: OnFailure::PublishPartial,
        blank_threshold: scand::blank::MAX_DARK_FRACTION,
        blank_check: BlankCheck::Ocr,
        dpi: 300.0,
        workers: 2,
        readers: &[],
        tiebreaks: &[],
        tiebreak_context: tiebreak::Context::default(),
        tiebreak_omissions: false,
        orientation: scand::orient::Setting::Auto,
        recover_missed: false,
        bleed_through: scand::bleed::Setting::Remove,
        pdf_images: scand::pageimage::Level::default(),
        pdf_edges: scand::pageimage::Edge::default(),
        read_drawings: &read_drawings,
        strict: false,
        show_text: false,
        name_model: None,
        stop: None,
        progress: None,
    };
    let recognize = |images: &[Vec<u8>]| -> Vec<Result<vision::Page, VisionError>> {
        images
            .iter()
            .map(|image| {
                if *image == text_side {
                    Ok(text_page.clone())
                } else {
                    Ok(vision::Page {
                        width: 1275,
                        height: 2100,
                        lines: Vec::new(),
                    })
                }
            })
            .collect()
    };
    let mut stderr = Vec::new();
    let result = finish(
        spool,
        acquired,
        &settings,
        &recognize,
        &NoSuggestion,
        started,
        &mut stderr,
    );
    let stderr = String::from_utf8(stderr).unwrap();
    let manifest =
        std::fs::read_to_string(root.join("spool").join("job").join(MANIFEST_NAME)).unwrap();
    let shown = format!("{stderr}\n{result:?}\n{manifest}");
    let _ = std::fs::remove_dir_all(&root);

    assert!(result.is_finished(), "{shown}");
    assert_eq!(result.blank_dropped, [2], "{shown}");
    for word in [SECRET, "Dear", "customer", "balance"] {
        assert!(!shown.contains(word), "{word} leaked: {shown}");
    }
    // What it does hold: counts, indices, paths, and the reading check's
    // verdict on the misread drawing in counts.
    assert!(stderr.contains("scanned 2 sides"), "{stderr}");
    assert!(stderr.contains("dropped 1 blank side: 2"), "{stderr}");
    assert!(
        stderr.contains("layered failed the reading check (3 of 7 words not read the same"),
        "{stderr}"
    );
    assert!(stderr.contains("page pictures: "), "{stderr}");
}

#[test]
fn a05_vision_errors_never_carry_a_recognised_line() {
    let errors = [
        VisionError::MissingWordBox {
            word: SECRET.to_owned(),
            line: format!("a whole line with {SECRET} in it"),
        },
        VisionError::Request(format!("{SECRET} description")),
    ];
    for error in &errors {
        let text = error.to_string();
        assert!(!text.contains(SECRET), "{error:?} leaks: {text}");
    }
}
