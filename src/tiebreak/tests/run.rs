//! Running the tiers: candidates, requests, tiers, application, failures and
//! counts, with fake tiebreakers and a fake cutter.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use super::fixture::{page, prepared, text_line};
use crate::correct::Params;
use crate::imageio::PixelRect;
use crate::pipeline::crop::{Cutter, ScaledRect};
use crate::pipeline::{self, PreparedPage};
use crate::reader::{MultiRequest, ReadError, Reader};
use crate::tiebreak::{Context, Fate, NotSent, Options, Report, run};

// ---- fakes ---------------------------------------------------------------------

/// What one request looked like to the fake tiebreaker.
#[derive(Debug, Clone)]
struct Seen {
    text: String,
    images: Vec<Vec<u8>>,
    media_types: Vec<String>,
}

type Responder = Box<dyn Fn(&Seen) -> Result<String, ReadError> + Send + Sync>;

struct Fake {
    name: String,
    responder: Responder,
    seen: Mutex<Vec<Seen>>,
    delay: Duration,
    in_flight: AtomicUsize,
    most_in_flight: AtomicUsize,
}

impl Fake {
    fn new(
        name: &str,
        responder: impl Fn(&Seen) -> Result<String, ReadError> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_owned(),
            responder: Box::new(responder),
            seen: Mutex::new(Vec::new()),
            delay: Duration::ZERO,
            in_flight: AtomicUsize::new(0),
            most_in_flight: AtomicUsize::new(0),
        })
    }

    fn slow(name: &str, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_owned(),
            responder: Box::new(|s| Ok(answer_all(s, "A"))),
            seen: Mutex::new(Vec::new()),
            delay,
            in_flight: AtomicUsize::new(0),
            most_in_flight: AtomicUsize::new(0),
        })
    }

    /// The requests seen, ordered by their first dispute number.
    fn requests(&self) -> Vec<Seen> {
        let mut seen = self.seen.lock().unwrap().clone();
        seen.sort_by_key(|s| numbers(&s.text).first().copied());
        seen
    }
}

struct Tier(Arc<Fake>);

impl Reader for Tier {
    fn name(&self) -> &str {
        &self.0.name
    }

    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Err(ReadError::Protocol("tiers use ask".to_owned()))
    }

    fn ask(&self, request: &MultiRequest<'_>) -> Result<String, ReadError> {
        let fake = &self.0;
        let seen = Seen {
            text: request.text.to_owned(),
            images: request.images.iter().map(|i| i.bytes.to_vec()).collect(),
            media_types: request
                .images
                .iter()
                .map(|i| i.media_type.to_owned())
                .collect(),
        };
        let now = fake.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        fake.most_in_flight.fetch_max(now, Ordering::SeqCst);
        thread::sleep(fake.delay);
        fake.seen.lock().unwrap().push(seen.clone());
        let reply = (fake.responder)(&seen);
        fake.in_flight.fetch_sub(1, Ordering::SeqCst);
        reply
    }
}

fn tiers(fakes: &[&Arc<Fake>]) -> Vec<Box<dyn Reader>> {
    fakes
        .iter()
        .map(|f| Box::new(Tier(Arc::clone(f))) as Box<dyn Reader>)
        .collect()
}

/// The dispute numbers of a request, in order of appearance.
fn numbers(text: &str) -> Vec<usize> {
    text.lines()
        .filter_map(|l| {
            let rest = l.strip_prefix("Dispute ")?;
            rest.split_once(" (image ")?.0.parse().ok()
        })
        .collect()
}

/// A JSON answer that gives `letter` to every dispute of the request.
fn answer_all(seen: &Seen, letter: &str) -> String {
    answer_with(seen, |_| letter.to_owned())
}

fn answer_with(seen: &Seen, letter: impl Fn(usize) -> String) -> String {
    let body: Vec<String> = numbers(&seen.text)
        .iter()
        .map(|&n| format!("\"{n}\": \"{}\"", letter(n)))
        .collect();
    format!("{{{}}}", body.join(", "))
}

/// Cuts nothing: each crop is a fake PNG that says where it came from.
#[derive(Default)]
struct FakeCutter {
    calls: AtomicUsize,
    jobs: Mutex<Vec<Vec<ScaledRect>>>,
    /// Indices of jobs that cannot be cut.
    fail: Vec<usize>,
}

impl Cutter for FakeCutter {
    fn cut(&self, _image: &[u8], _rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        panic!("the tiebreaker cuts enlarged crops only");
    }

    fn cut_scaled(&self, image: &[u8], jobs: &[ScaledRect]) -> Vec<Result<Vec<u8>, String>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.jobs.lock().unwrap().push(jobs.to_vec());
        jobs.iter()
            .enumerate()
            .map(|(i, j)| {
                if self.fail.contains(&i) {
                    Err("no pixels".to_owned())
                } else {
                    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
                    png.extend_from_slice(
                        format!(
                            "page{}:{}:{}:{}:{}x{}",
                            image[0], j.rect.x, j.rect.y, j.rect.width, j.rect.height, j.scale
                        )
                        .as_bytes(),
                    );
                    Ok(png)
                }
            })
            .collect()
    }
}

// ---- documents -------------------------------------------------------------------

/// Two blocks; the readers disagree about "beta" (word 1) and "epsilon"
/// (word 6). Dispute 1 has candidates beta, bexa, beda; dispute 2 epsilon,
/// epsiln, epsilo.
fn doc() -> PreparedPage {
    let vision = page(vec![
        text_line("alpha beta gamma delta", 100.0, 100.0),
        text_line("second line epsilon zeta", 100.0, 500.0),
    ]);
    prepared(
        &vision,
        &[
            "alpha bexa gamma delta second line epsiln zeta",
            "alpha beda gamma delta second line epsilo zeta",
        ],
    )
}

fn page_images(n: usize) -> Vec<Vec<u8>> {
    (0..n)
        .map(|i| vec![u8::try_from(i).unwrap(), 2, 3])
        .collect()
}

fn texts(page: &PreparedPage) -> Vec<String> {
    page.lines
        .iter()
        .map(|l| {
            l.words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

fn go(pages: &mut [PreparedPage], fakes: &[&Arc<Fake>], options: &Options) -> Report {
    run(
        pages,
        &page_images(pages.len()),
        &tiers(fakes),
        &FakeCutter::default(),
        options,
    )
}

// ---- one tier ----------------------------------------------------------------------

#[test]
fn a_resolved_dispute_changes_the_word_in_the_text_layer() {
    let fake = Fake::new("tier-1", |s| {
        Ok(answer_with(s, |n| {
            if n == 1 { "B" } else { "C" }.to_owned()
        }))
    });
    let mut pages = [doc()];
    assert_eq!(
        texts(&pages[0]),
        ["alpha beta gamma delta", "second line epsilon zeta"]
    );
    let report = go(&mut pages, &[&fake], &Options::default());
    assert_eq!(
        texts(&pages[0]),
        ["alpha bexa gamma delta", "second line epsilo zeta"]
    );
    assert_eq!(report.requests.len(), 1, "one request for the document");
    assert_eq!(fake.requests().len(), 1);

    let stats = &pages[0].summary.tiebreak;
    assert_eq!(stats.len(), 1);
    assert_eq!(stats[0].tier, "tier-1");
    assert_eq!((stats[0].sent, stats[0].to_other), (2, 2));
    assert_eq!(stats[0].requests, 1);
    // Positions are Vision's: the boxes did not move.
    let words = &pages[0].lines[0].words;
    assert_eq!((words[1].x, words[1].width), (220.0, 80.0));
}

#[test]
fn resolving_to_visions_own_word_changes_nothing() {
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "A")));
    let mut pages = [doc()];
    let before = pages[0].lines.clone();
    let _ = go(&mut pages, &[&fake], &Options::default());
    assert_eq!(pages[0].lines, before);
    let stats = &pages[0].summary.tiebreak[0];
    assert_eq!((stats.sent, stats.to_vision, stats.to_other), (2, 2, 0));
}

#[test]
fn cannot_tell_leaves_vision_s_word() {
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "?")));
    let mut pages = [doc()];
    let before = pages[0].lines.clone();
    let _ = go(&mut pages, &[&fake], &Options::default());
    assert_eq!(pages[0].lines, before);
    let stats = &pages[0].summary.tiebreak[0];
    assert_eq!((stats.sent, stats.cannot_tell), (2, 2));
}

#[test]
fn a_word_two_readers_say_is_absent_is_removed_when_chosen() {
    let vision = page(vec![text_line("alpha beta gamma delta", 100.0, 100.0)]);
    let mut pages = [prepared(&vision, &["alpha beta delta", "alpha beta delta"])];
    // The candidates for gamma are gamma and "nothing".
    let fake = Fake::new("tier-1", |s| {
        assert!(s.text.contains("A. \"gamma\"\nB. "), "{}", s.text);
        Ok(answer_all(s, "B"))
    });
    let _ = go(&mut pages, &[&fake], &Options::default());
    assert_eq!(texts(&pages[0]), ["alpha beta delta"]);
    let stats = &pages[0].summary.tiebreak[0];
    assert_eq!((stats.sent, stats.removed, stats.to_other), (1, 1, 0));
    // The other words kept their own boxes.
    let words = &pages[0].lines[0].words;
    assert_eq!(words.len(), 3);
    assert_eq!((words[2].text.as_str(), words[2].x), ("delta", 440.0));
}

#[test]
fn a_word_one_reader_skipped_is_not_asked_about_and_keeps_vision_s_word() {
    let vision = page(vec![text_line("alpha beta gamma delta", 100.0, 100.0)]);
    let mut pages = [prepared(
        &vision,
        &["alpha beta delta", "alpha beta gamma delta"],
    )];
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "A")));
    let report = go(&mut pages, &[&fake], &Options::default());
    assert!(report.requests.is_empty(), "nothing to choose between");
    assert_eq!(texts(&pages[0]), ["alpha beta gamma delta"]);
    let stats = &pages[0].summary.tiebreak[0];
    assert_eq!((stats.sent, stats.not_sent), (0, 1));
    assert_eq!(
        pages[0].summary.tiebreak_records[0].fates,
        [("tier-1".to_owned(), Fate::NotSent(NotSent::NoAlternative))]
    );
}

#[test]
fn a_dissimilar_replacement_the_correction_held_back_is_a_candidate_the_tiebreaker_may_pick() {
    let vision = page(vec![text_line("alpha beta gamma", 100.0, 100.0)]);
    let mut pages = [prepared(
        &vision,
        &["alpha Zzzzzzzz gamma", "alpha Zzzzzzzz gamma"],
    )];
    assert_eq!(texts(&pages[0]), ["alpha beta gamma"]);
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "B")));
    let _ = go(&mut pages, &[&fake], &Options::default());
    assert_eq!(texts(&pages[0]), ["alpha Zzzzzzzz gamma"]);
}

// ---- tiers -------------------------------------------------------------------------

#[test]
fn a_dispute_a_tier_cannot_settle_goes_to_the_next_tier_alone() {
    let first = Fake::new("tier-1", |s| {
        Ok(answer_with(s, |n| {
            if n == 1 { "B" } else { "?" }.to_owned()
        }))
    });
    let second = Fake::new("tier-2", |s| Ok(answer_all(s, "C")));
    let mut pages = [doc()];
    let report = go(&mut pages, &[&first, &second], &Options::default());
    assert_eq!(
        texts(&pages[0]),
        ["alpha bexa gamma delta", "second line epsilo zeta"]
    );

    let one = first.requests();
    let two = second.requests();
    assert_eq!((one.len(), two.len()), (1, 1));
    assert_eq!(numbers(&one[0].text), [1, 2]);
    assert_eq!(numbers(&two[0].text), [2], "only the unresolved dispute");
    assert_eq!(two[0].images.len(), 1);
    assert_eq!(report.requests.len(), 2);

    // Dispute 1 is settled, so the second tier sees its word as text; dispute
    // 2 is still a gap.
    assert!(
        two[0].text.contains("alpha bexa gamma delta"),
        "{}",
        two[0].text
    );
    assert!(two[0].text.contains("[[2]]"), "{}", two[0].text);
    assert!(!two[0].text.contains("[[1]]"), "{}", two[0].text);

    let stats = &pages[0].summary.tiebreak;
    assert_eq!(stats.len(), 2);
    assert_eq!(
        (
            stats[0].tier.as_str(),
            stats[0].sent,
            stats[0].to_other,
            stats[0].cannot_tell
        ),
        ("tier-1", 2, 1, 1)
    );
    assert_eq!(
        (stats[1].tier.as_str(), stats[1].sent, stats[1].to_other),
        ("tier-2", 1, 1)
    );
    let records = &pages[0].summary.tiebreak_records;
    assert_eq!(
        records[1].fates,
        [
            ("tier-1".to_owned(), Fate::CannotTell),
            ("tier-2".to_owned(), Fate::ToCandidate(2))
        ]
    );
    assert_eq!(
        records[0].fates,
        [("tier-1".to_owned(), Fate::ToCandidate(1))]
    );
}

#[test]
fn a_dispute_every_tier_leaves_unresolved_keeps_vision_s_word() {
    let first = Fake::new("tier-1", |s| Ok(answer_all(s, "?")));
    let second = Fake::new("tier-2", |s| Ok(answer_all(s, "?")));
    let mut pages = [doc()];
    let before = pages[0].lines.clone();
    let _ = go(&mut pages, &[&first, &second], &Options::default());
    assert_eq!(pages[0].lines, before);
    assert_eq!(second.requests().len(), 1, "the second tier was asked");
}

#[test]
fn no_tier_means_no_request_no_crop_and_no_change() {
    let mut pages = [doc()];
    let before = pages[0].clone();
    let cutter = FakeCutter::default();
    let report = run(
        &mut pages,
        &page_images(1),
        &[],
        &cutter,
        &Options::default(),
    );
    assert_eq!(report, Report::default());
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 0);
    assert_eq!(pages[0], before);
}

// ---- failures and bad answers ---------------------------------------------------------

#[test]
fn a_failed_request_never_fails_the_run_and_its_disputes_go_to_the_next_tier() {
    let down = Fake::new("tier-1", |_| {
        Err(ReadError::Timeout(Duration::from_secs(5)))
    });
    let up = Fake::new("tier-2", |s| Ok(answer_all(s, "B")));
    let mut pages = [doc()];
    let report = go(&mut pages, &[&down, &up], &Options::default());
    assert_eq!(
        texts(&pages[0]),
        ["alpha bexa gamma delta", "second line epsiln zeta"]
    );
    let stats = &pages[0].summary.tiebreak;
    assert_eq!(
        (stats[0].sent, stats[0].failed, stats[0].to_other),
        (2, 2, 0)
    );
    assert_eq!(
        (stats[1].sent, stats[1].failed, stats[1].to_other),
        (2, 0, 2)
    );
    assert_eq!(
        report.requests[0].error.as_deref(),
        Some("timed out after 5 s")
    );
    assert_eq!(report.requests[1].error, None);
}

#[test]
fn when_every_tier_fails_vision_s_text_stays() {
    let down = Fake::new("tier-1", |_| {
        Err(ReadError::Http {
            status: 503,
            body: "ZEBRAFISH".to_owned(),
        })
    });
    let mut pages = [doc()];
    let before = pages[0].lines.clone();
    let report = go(&mut pages, &[&down], &Options::default());
    assert_eq!(pages[0].lines, before);
    assert_eq!(report.requests[0].error.as_deref(), Some("HTTP status 503"));
    assert!(
        !format!("{report:?}").contains("ZEBRAFISH"),
        "no error body in the report"
    );
}

#[test]
fn a_tiebreaker_that_panics_is_a_failed_request() {
    let boom = Fake::new("tier-1", |_| panic!("the model fell over"));
    let mut pages = [doc()];
    let before = pages[0].lines.clone();
    let report = go(&mut pages, &[&boom], &Options::default());
    assert_eq!(pages[0].lines, before);
    assert_eq!(pages[0].summary.tiebreak[0].failed, 2);
    assert!(report.requests[0].error.is_some());
}

#[test]
fn a_reader_without_multi_image_support_fails_its_requests_only() {
    struct OneImage;
    impl Reader for OneImage {
        fn name(&self) -> &'static str {
            "one-image"
        }
        fn read(&self, _: &[u8], _: &str) -> Result<String, ReadError> {
            Ok(String::new())
        }
    }
    let mut pages = [doc()];
    let before = pages[0].lines.clone();
    let fake = Fake::new("tier-2", |s| Ok(answer_all(s, "B")));
    let mut list: Vec<Box<dyn Reader>> = vec![Box::new(OneImage)];
    list.extend(tiers(&[&fake]));
    let _ = run(
        &mut pages,
        &page_images(1),
        &list,
        &FakeCutter::default(),
        &Options::default(),
    );
    assert_ne!(pages[0].lines, before, "the second tier settled them");
    assert_eq!(pages[0].summary.tiebreak[0].failed, 2);
}

#[test]
fn an_unusable_answer_leaves_every_dispute_of_the_request_unresolved_for_the_next_tier() {
    let prose = Fake::new("tier-1", |_| Ok("I would say the second one.".to_owned()));
    let good = Fake::new("tier-2", |s| Ok(answer_all(s, "B")));
    let mut pages = [doc()];
    let _ = go(&mut pages, &[&prose, &good], &Options::default());
    let stats = &pages[0].summary.tiebreak;
    assert_eq!((stats[0].sent, stats[0].invalid), (2, 2));
    assert_eq!((stats[1].sent, stats[1].to_other), (2, 2));
    assert_eq!(
        texts(&pages[0]),
        ["alpha bexa gamma delta", "second line epsiln zeta"]
    );
}

#[test]
fn a_letter_that_is_not_a_candidate_is_invalid_for_that_dispute_alone() {
    let fake = Fake::new("tier-1", |s| {
        Ok(answer_with(s, |n| {
            if n == 1 { "B" } else { "F" }.to_owned()
        }))
    });
    let mut pages = [doc()];
    let _ = go(&mut pages, &[&fake], &Options::default());
    assert_eq!(
        texts(&pages[0]),
        ["alpha bexa gamma delta", "second line epsilon zeta"]
    );
    let stats = &pages[0].summary.tiebreak[0];
    assert_eq!((stats.to_other, stats.invalid), (1, 1));
}

#[test]
fn an_answer_for_a_number_that_was_not_asked_resolves_nothing() {
    let fake = Fake::new("tier-1", |_| {
        Ok(r#"{"1": "B", "2": "B", "9": "A"}"#.to_owned())
    });
    let mut pages = [doc()];
    let before = pages[0].lines.clone();
    let _ = go(&mut pages, &[&fake], &Options::default());
    assert_eq!(pages[0].lines, before);
    assert_eq!(pages[0].summary.tiebreak[0].invalid, 2);
}

// ---- the digit rule and the context levels ----------------------------------------------

/// A non-digit dispute (Roma, number 1) and a digit one (42, number 2).
fn digit_doc() -> PreparedPage {
    let vision = page(vec![text_line("Pay Roma office 42 now", 100.0, 100.0)]);
    prepared(
        &vision,
        &["Pay Rome office 4Z now", "Pay Romo office 41 now"],
    )
}

#[test]
fn digit_disputes_are_asked_apart_with_no_document_text_at_every_context_level() {
    for level in [Context::Document, Context::Paragraph, Context::None] {
        let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "A")));
        let mut pages = [digit_doc()];
        assert_eq!(pages[0].summary.disputed.len(), 2, "{level}");
        let report = go(
            &mut pages,
            &[&fake],
            &Options {
                context: level,
                ..Options::default()
            },
        );
        let requests = fake.requests();
        assert_eq!(requests.len(), 2, "{level}: one request each");
        assert_eq!(report.requests.len(), 2, "{level}");
        let words = &requests[0];
        let digits = &requests[1];
        assert_eq!(numbers(&words.text), [1], "{level}");
        assert_eq!(numbers(&digits.text), [2], "{level}");
        // The digit request holds no document text at all.
        for leaked in ["DOCUMENT TEXT", "PARAGRAPH", "[[", "Pay", "office", "now"] {
            assert!(
                !digits.text.contains(leaked),
                "{level}: {leaked}: {}",
                digits.text
            );
        }
        // The other has the level that was asked for.
        let has = |needle: &str| words.text.contains(needle);
        match level {
            Context::Document => assert!(has("DOCUMENT TEXT") && has("Pay [[1]] office [[2]] now")),
            Context::Paragraph => assert!(has("PARAGRAPH 1") && has("Pay [[1]] office [[2]] now")),
            Context::None => assert!(!has("DOCUMENT TEXT") && !has("PARAGRAPH") && !has("[[")),
        }
        let kinds: Vec<(bool, Context)> = report
            .requests
            .iter()
            .map(|r| (r.digit, r.context))
            .collect();
        assert_eq!(kinds, [(false, level), (true, Context::None)], "{level}");
    }
}

#[test]
fn the_context_text_has_a_numbered_gap_for_every_disputed_word_and_shows_no_candidate() {
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "A")));
    let mut pages = [doc()];
    let _ = go(&mut pages, &[&fake], &Options::default());
    let text = &fake.requests()[0].text;
    let (before, after) = text.split_once("\nDISPUTES\n").expect("a list of disputes");
    assert!(before.contains("alpha [[1]] gamma delta"), "{before}");
    assert!(before.contains("second line [[2]] zeta"), "{before}");
    for candidate in ["beta", "bexa", "beda", "epsilon", "epsiln", "epsilo"] {
        assert!(
            !before.contains(candidate),
            "{candidate} shown in place: {before}"
        );
        assert!(after.contains(candidate), "{candidate} is listed: {after}");
    }
}

#[test]
fn the_paragraph_level_shows_only_the_block_of_each_dispute() {
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "A")));
    let mut pages = [doc()];
    let _ = go(
        &mut pages,
        &[&fake],
        &Options {
            context: Context::Paragraph,
            ..Options::default()
        },
    );
    let text = &fake.requests()[0].text;
    assert!(
        text.contains("PARAGRAPH 1\nalpha [[1]] gamma delta"),
        "{text}"
    );
    assert!(
        text.contains("PARAGRAPH 2\nsecond line [[2]] zeta"),
        "{text}"
    );
    assert!(!text.contains("DOCUMENT TEXT"), "{text}");
}

#[test]
fn a_disputed_word_that_is_not_asked_is_still_a_gap() {
    // Gamma was skipped by one reader only (no alternative: not asked), beta
    // is asked. Neither word appears in the document text.
    let vision = page(vec![text_line("alpha beta gamma delta", 100.0, 100.0)]);
    let mut pages = [prepared(
        &vision,
        &["alpha bexa delta", "alpha beda gamma delta"],
    )];
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "A")));
    let _ = go(&mut pages, &[&fake], &Options::default());
    let text = &fake.requests()[0].text;
    let (before, _) = text.split_once("\nDISPUTES\n").unwrap();
    assert!(before.contains("alpha [[1]] [[2]] delta"), "{before}");
}

// ---- the request: pictures, chunks, numbering ---------------------------------------------

#[test]
fn every_dispute_has_one_picture_in_order_and_the_pictures_are_cut_once_per_page() {
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "A")));
    let mut pages = [doc()];
    let cutter = FakeCutter::default();
    let _ = run(
        &mut pages,
        &page_images(1),
        &tiers(&[&fake]),
        &cutter,
        &Options::default(),
    );
    assert_eq!(
        cutter.calls.load(Ordering::SeqCst),
        1,
        "one decode per page"
    );
    let jobs = cutter.jobs.lock().unwrap();
    assert_eq!(jobs[0].len(), 2, "both pictures in the one call");
    // Line 0 is 100..540 x 100..140 with a margin of 10; 40 px text needs 2x.
    assert_eq!(
        jobs[0][0],
        ScaledRect {
            rect: PixelRect {
                x: 90,
                y: 90,
                width: 460,
                height: 60
            },
            scale: 2
        }
    );
    let seen = fake.requests();
    assert_eq!(seen[0].images.len(), 2);
    assert_eq!(seen[0].media_types, ["image/png", "image/png"]);
    assert!(seen[0].images[0].ends_with(b"page0:90:90:460:60x2"));
    assert!(seen[0].text.contains("Dispute 1 (image 1)"));
    assert!(seen[0].text.contains("Dispute 2 (image 2)"));
    // The word is named by its place on the line: "beta" is 2nd of 4.
    assert!(seen[0].text.contains("word 2 of 4"), "{}", seen[0].text);
    assert!(seen[0].text.contains("word 3 of 4"), "{}", seen[0].text);
}

#[test]
fn a_picture_that_cannot_be_cut_costs_only_its_dispute() {
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "B")));
    let mut pages = [doc()];
    let cutter = FakeCutter {
        fail: vec![0],
        ..FakeCutter::default()
    };
    let _ = run(
        &mut pages,
        &page_images(1),
        &tiers(&[&fake]),
        &cutter,
        &Options::default(),
    );
    assert_eq!(
        texts(&pages[0]),
        ["alpha beta gamma delta", "second line epsiln zeta"]
    );
    let seen = fake.requests();
    assert_eq!(numbers(&seen[0].text), [2]);
    assert_eq!(seen[0].images.len(), 1);
    let stats = &pages[0].summary.tiebreak[0];
    assert_eq!((stats.sent, stats.not_sent, stats.to_other), (1, 1, 1));
    assert_eq!(
        pages[0].summary.tiebreak_records[0].fates,
        [("tier-1".to_owned(), Fate::NotSent(NotSent::NoCrop))]
    );
}

/// 85 words, each read differently by two readers; the guardrail is off so the
/// readings count.
fn many_disputes() -> PreparedPage {
    let letter = |i: usize| char::from(b'a' + u8::try_from(i % 26).unwrap());
    let words: Vec<String> = (0..85)
        .map(|i| format!("w{}{}", letter(i / 26), letter(i)))
        .collect();
    let lines: Vec<_> = words
        .chunks(5)
        .enumerate()
        .map(|(k, chunk)| {
            text_line(
                &chunk.join(" "),
                100.0,
                100.0 + 60.0 * u16::try_from(k).map(f64::from).unwrap(),
            )
        })
        .collect();
    let vision = page(lines);
    let with = |suffix: &str| {
        words
            .iter()
            .map(|w| format!("{w}{suffix}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let options = pipeline::Options {
        params: Params {
            max_change_fraction: 1.0,
            min_changed_words: usize::MAX,
        },
        ..pipeline::Options::default()
    };
    let infos: Vec<pipeline::ReaderInfo> = ["r1", "r2"]
        .iter()
        .map(|n| pipeline::ReaderInfo {
            name: (*n).to_owned(),
            scope: crate::reader::Scope::Page,
        })
        .collect();
    let outcomes = [
        super::fixture::reading("r1", &with("x")),
        super::fixture::reading("r2", &with("y")),
    ];
    pipeline::prepare_page(&vision, &infos, &outcomes, &options)
}

#[test]
fn disputes_go_forty_to_a_request_in_document_order() {
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "B")));
    let mut pages = [many_disputes()];
    assert_eq!(pages[0].summary.disputed.len(), 85);
    let report = go(&mut pages, &[&fake], &Options::default());
    let seen = fake.requests();
    let sizes: Vec<usize> = seen.iter().map(|s| numbers(&s.text).len()).collect();
    assert_eq!(sizes, [40, 40, 5]);
    assert_eq!(report.requests.len(), 3);
    assert_eq!(numbers(&seen[0].text).first(), Some(&1));
    assert_eq!(numbers(&seen[2].text).last(), Some(&85));
    for s in &seen {
        assert_eq!(s.images.len(), numbers(&s.text).len());
    }
    // Every request still shows all 85 gaps: no candidate is ever in place.
    for s in &seen {
        assert!(
            s.text.contains("[[85]]") && s.text.contains("[[1]]"),
            "gaps"
        );
    }
    let stats = &pages[0].summary.tiebreak[0];
    assert_eq!((stats.sent, stats.to_other, stats.requests), (85, 85, 3));
    assert!(report.requests.iter().all(|r| r.error.is_none()));
}

#[test]
fn requests_in_flight_stay_within_the_worker_count() {
    let fake = Fake::slow("tier-1", Duration::from_millis(60));
    let mut pages = [many_disputes()];
    let _ = go(
        &mut pages,
        &[&fake],
        &Options {
            workers: 2,
            ..Options::default()
        },
    );
    assert_eq!(fake.requests().len(), 3);
    assert!(fake.most_in_flight.load(Ordering::SeqCst) <= 2);
}

// ---- several pages, summaries and counts ------------------------------------------------------

#[test]
fn one_request_covers_the_whole_document_and_each_page_is_corrected() {
    let second = {
        let vision = page(vec![text_line("omega psi chi phi", 100.0, 100.0)]);
        prepared(&vision, &["omega psx chi phi", "omega psy chi phi"])
    };
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "C")));
    let mut pages = [doc(), second];
    let cutter = FakeCutter::default();
    let report = run(
        &mut pages,
        &page_images(2),
        &tiers(&[&fake]),
        &cutter,
        &Options::default(),
    );
    assert_eq!(report.requests.len(), 1);
    assert_eq!(
        cutter.calls.load(Ordering::SeqCst),
        2,
        "one cut call per page"
    );
    let text = &fake.requests()[0].text;
    assert_eq!(numbers(text), [1, 2, 3], "numbered across pages");
    assert!(text.contains("--- page break ---"), "{text}");
    assert!(text.contains("omega [[3]] chi phi"), "{text}");
    assert_eq!(
        texts(&pages[0]),
        ["alpha beda gamma delta", "second line epsilo zeta"]
    );
    assert_eq!(texts(&pages[1]), ["omega psy chi phi"]);
    assert_eq!(pages[0].summary.tiebreak[0].sent, 2);
    assert_eq!(pages[1].summary.tiebreak[0].sent, 1);
    assert_eq!(
        (
            pages[0].summary.tiebreak[0].requests,
            pages[1].summary.tiebreak[0].requests
        ),
        (1, 1)
    );
}

#[test]
fn the_counts_add_up_and_the_request_report_has_sizes_and_times() {
    let fake = Fake::new("tier-1", |s| {
        Ok(answer_with(s, |n| {
            if n == 1 { "B" } else { "?" }.to_owned()
        }))
    });
    let mut pages = [doc()];
    let report = go(&mut pages, &[&fake], &Options::default());
    let s = &pages[0].summary.tiebreak[0];
    assert_eq!(
        s.sent,
        s.to_vision + s.to_other + s.removed + s.cannot_tell + s.invalid + s.failed
    );
    let r = &report.requests[0];
    assert_eq!((r.tier.as_str(), r.disputes, r.images), ("tier-1", 2, 2));
    assert_eq!(r.context, Context::Document);
    assert!(!r.digit);
    assert!(r.text_bytes > 0 && r.image_bytes > 0);
    assert!(r.wall <= Duration::from_secs(5));
    assert!(s.wall <= Duration::from_secs(5));
    assert_eq!(r.error, None);
}

#[test]
fn the_default_summary_holds_no_document_text_and_show_text_lists_each_dispute() {
    let fake = Fake::new("tier-1", |s| {
        Ok(answer_with(s, |n| {
            if n == 1 { "B" } else { "?" }.to_owned()
        }))
    });
    let mut pages = [doc()];
    let _ = go(&mut pages, &[&fake], &Options::default());
    let plain = pages[0].summary.to_string();
    for word in [
        "alpha", "beta", "bexa", "beda", "epsilon", "epsiln", "epsilo", "gamma",
    ] {
        assert!(!plain.contains(word), "{word} leaked: {plain}");
    }
    assert!(plain.contains("tiebreak tier-1"), "{plain}");
    assert!(plain.contains("2 sent"), "{plain}");
    assert!(plain.contains("1 to another candidate"), "{plain}");
    assert!(plain.contains("1 cannot tell"), "{plain}");

    let shown = pages[0].summary.with_text().to_string();
    assert!(shown.contains("beta"), "{shown}");
    assert!(shown.contains("bexa"), "{shown}");
    assert!(shown.contains("epsilo"), "{shown}");
    assert!(shown.contains("tier-1"), "{shown}");
    assert!(shown.contains("cannot tell"), "{shown}");
    // The answer is the candidate's letter and text, as in the request.
    assert!(shown.contains("B (bexa)"), "{shown}");
}

#[test]
fn pages_without_a_text_layer_are_left_alone() {
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "B")));
    let mut pages = [PreparedPage::default(), doc()];
    let report = go(&mut pages, &[&fake], &Options::default());
    assert_eq!(report.requests.len(), 1);
    assert_eq!(pages[0], PreparedPage::default());
    assert_eq!(texts(&pages[1])[0], "alpha bexa gamma delta");
}

#[test]
fn a_page_with_no_disputes_costs_nothing() {
    let vision = page(vec![text_line("alpha beta", 100.0, 100.0)]);
    let mut pages = [prepared(&vision, &["alpha beta", "alpha beta"])];
    let fake = Fake::new("tier-1", |s| Ok(answer_all(s, "B")));
    let cutter = FakeCutter::default();
    let report = run(
        &mut pages,
        &page_images(1),
        &tiers(&[&fake]),
        &cutter,
        &Options::default(),
    );
    assert_eq!(report.requests, Vec::new());
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 0);
    assert!(fake.requests().is_empty());
}
