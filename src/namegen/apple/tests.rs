//! The Apple name model without the model: a fake bridge for the namer, and
//! scripted helper programs for the process bridge.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{Pid, test_kill_process};
use serde_json::json;

use super::{
    Answer, Availability, Bridge, BridgeError, ENVIRONMENT, Fault, HELPER_NAME, MAX_OUTPUT,
    NotBuilt, ProcessBridge, Request, Unavailable, Unsafe, locate, parse_check, parse_name, report,
    tally,
};
use crate::namegen::testkit::FakeBridge;
use crate::namegen::{
    APPLE_TIMEOUT, COOL_OFF, DEFAULT_MODEL, DEFAULT_TIMEOUT, Failure, InputMode, NameContext,
    NameInput, NameModel, Named, Rule, SourceAnswer, build, default_timeout, request,
};
use crate::testdir::Scratch;

/// Five words or more, so the model is asked.
const LETTER: &str = "Acme Bank\nMonthly statement of your savings account\nPage 1 of 2";

// ---- the namer over a fake bridge ----------------------------------------------------------------------------

/// A namer over `bridge` whose requests carry the text alone
/// (`--name-input text`), for the tests of the text path whose log lines
/// would otherwise say that no picture was given; the picture's tests are
/// in `image_tests.rs`.
fn text_namer(bridge: &Arc<FakeBridge>) -> NameModel {
    bridge
        .namer()
        .with_input(NameInput::from_setting(InputMode::Text))
}

/// The title of a name, or the failure.
fn title(result: Result<Named, Failure>) -> Result<String, Failure> {
    result.map(|n| n.title)
}

#[test]
fn an_available_model_describes_the_document() {
    let bridge = FakeBridge::titling("Acme Bank Savings Statement");
    let namer = bridge.namer();
    assert_eq!(namer.label(), "apple");
    assert_eq!(
        title(namer.suggest(LETTER)).unwrap(),
        "Acme Bank Savings Statement"
    );
    assert_eq!(namer.named(), 1);
    assert_eq!(bridge.calls(), 1);
}

#[test]
fn the_title_and_source_lines_are_the_title_and_the_source() {
    let bridge = FakeBridge::titling("Title: Savings Statement\nSource: Acme Bank");
    let namer = bridge.namer();
    let got = namer.suggest(LETTER).unwrap();
    assert_eq!(got.title, "Savings Statement");
    assert_eq!(got.source.as_deref(), Some("Acme Bank"));
    // `Debug` shows sizes only.
    let shown = format!("{got:?}");
    assert!(!shown.contains("Acme"), "{shown}");
    let sent = namer.sent().unwrap();
    assert_eq!(sent.source, Some(SourceAnswer::Found(9)));
    assert_eq!(sent.title_chars, Some(17));
    // An empty source line, a placeholder, a made-up name: no source, the
    // title is kept.
    for (answer, why) in [
        ("Title: Savings Statement\nSource:", SourceAnswer::None),
        ("Savings Statement", SourceAnswer::None),
        (
            "Title: Savings Statement\nSource: &lt;Company Name&gt;",
            SourceAnswer::Unusable,
        ),
        ("Savings Statement\nNot specified", SourceAnswer::Unusable),
        ("Savings Statement\nHome Depot", SourceAnswer::NotOnPage),
    ] {
        let bridge = FakeBridge::titling(answer);
        let namer = bridge.namer();
        let got = namer.suggest(LETTER).unwrap();
        assert_eq!(got.title, "Savings Statement", "{answer:?}");
        assert_eq!(got.source, None, "{answer:?}");
        assert_eq!(namer.sent().unwrap().source, Some(why), "{answer:?}");
    }
}

#[test]
fn the_request_is_the_shared_instructions_and_prepared_text() {
    let bridge = FakeBridge::titling("Statement");
    let namer = bridge.namer();
    let page = "Acme Bank account 1234 5678 9012 <b>statement</b> of savings";
    namer.suggest(page).unwrap();
    let seen = bridge.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].instructions, request::SYSTEM_TASK);
    // The same task as a reader gets, in another answer format: two lines
    // instead of JSON.
    let task = request::SYSTEM_TASK
        .split_once("The title says")
        .expect("the task")
        .1
        .replace("the Source line", "the source");
    assert!(request::SYSTEM.contains(&task), "{task}");
    assert!(!request::SYSTEM_TASK.contains("JSON"));
    assert!(request::SYSTEM_TASK.contains("\nTitle: "));
    assert!(request::SYSTEM_TASK.contains("\nSource: "));
    // The same text and the same wrapping as every other model gets.
    let prepared = request::prepare(page).unwrap();
    assert_eq!(seen[0].text, prepared);
    assert_eq!(
        format!("{}{}{}", seen[0].head, seen[0].text, seen[0].tail),
        request::user_message(&prepared)
    );
    assert!(seen[0].text.contains("1234 5678 9012"), "{}", seen[0].text);
    assert!(!seen[0].text.contains('#'), "{}", seen[0].text);
    assert!(seen[0].text.contains("&lt;b&gt;"), "{}", seen[0].text);
    assert!(!seen[0].instructions.contains("Acme"));
}

#[test]
fn a_long_number_on_the_page_reaches_apples_model_and_a_title_with_it_is_accepted() {
    let bridge = FakeBridge::titling("Title: Invoice 8841207\nSource: Acme Bank");
    let namer = bridge.namer();
    let page = "Acme Bank\nInvoice 8841207 for your savings account\nPage 1 of 2";
    let got = namer.suggest(page).unwrap();
    let seen = bridge.seen();
    assert_eq!(seen.len(), 1);
    assert!(
        seen[0].text.contains("Invoice 8841207 for"),
        "{}",
        seen[0].text
    );
    assert!(!seen[0].text.contains('#'), "{}", seen[0].text);
    assert!(
        !seen[0].instructions.contains("masked"),
        "{}",
        seen[0].instructions
    );
    assert_eq!(got.title, "Invoice 8841207");
    assert_eq!(got.source.as_deref(), Some("Acme Bank"));
}

#[test]
fn the_request_type_does_not_print_the_page_text() {
    let request = Request {
        image: Some(Path::new("/private/SECRETDIR/name-page.jpg")),
        instructions: "Name it.",
        head: "<page-text>\n",
        text: "SECRET page words",
        tail: "\n</page-text>\n",
        budget: 4096,
        deadline: None,
    };
    let shown = format!("{request:?}");
    assert!(!shown.contains("SECRET"), "{shown}");
    assert!(shown.contains("text_chars: 17"), "{shown}");
    assert!(shown.contains("image: true"), "{shown}");
    let answer = Answer {
        title: "SECRET title".to_owned(),
        context_tokens: 1,
        prompt_tokens: 1,
        cut: false,
        kept: None,
    };
    assert!(!format!("{answer:?}").contains("SECRET"));
}

#[test]
fn an_unavailable_model_fails_as_unavailable_says_why_and_then_rests() {
    for why in [
        Unavailable::NotBuilt(NotBuilt::Failed),
        Unavailable::Missing(PathBuf::from("/opt/scand/scand-apple-name")),
        Unavailable::AppleIntelligenceNotEnabled,
        Unavailable::DeviceNotEligible,
        Unavailable::ModelNotReady,
        Unavailable::ServiceUnreachable,
        Unavailable::Unknown,
    ] {
        let bridge = FakeBridge::unavailable(&why);
        let namer = bridge.namer();
        assert_eq!(namer.suggest(LETTER), Err(Failure::Unavailable), "{why}");
        let said = namer.explain(Failure::Unavailable);
        assert_eq!(
            said,
            format!("model unavailable: {why}; the model is not asked again for 10 minutes")
        );
        assert!(!said.contains("Acme"));
        // Said once: the next document does not ask, and says only that.
        assert_eq!(namer.suggest(LETTER), Err(Failure::Resting));
        assert_eq!(
            namer.explain(Failure::Resting),
            "model not asked after a recent failure"
        );
        assert_eq!(bridge.calls(), 1, "{why}");
        assert_eq!(namer.failures(Failure::Unavailable), 1);
        assert_eq!(namer.failures(Failure::Resting), 1);
        assert_eq!(namer.named(), 0);
    }
}

#[test]
fn the_other_failures_have_their_categories_and_only_outages_rest() {
    let cases = [
        (BridgeError::Failed, Failure::ModelError, false),
        (BridgeError::Context, Failure::TooLong, false),
        (BridgeError::Refused, Failure::Refused, false),
        (BridgeError::Language, Failure::Refused, false),
        (BridgeError::Stopped, Failure::Stopped, false),
        (BridgeError::RateLimited, Failure::ModelError, true),
        (
            BridgeError::Protocol(Fault::NotJson),
            Failure::ModelError,
            true,
        ),
        (
            BridgeError::Timeout(Duration::from_secs(15)),
            Failure::Timeout,
            true,
        ),
    ];
    for (error, expected, outage) in cases {
        assert_eq!(error.is_outage(), outage, "{error:?}");
        let bridge = FakeBridge::new(
            Availability::Available {
                context_tokens: 8192,
            },
            vec![
                Err(error.clone()),
                Ok(crate::namegen::testkit::answer("Next")),
            ],
        );
        let namer = text_namer(&bridge);
        assert_eq!(namer.suggest(LETTER), Err(expected), "{error:?}");
        assert_eq!(bridge.calls(), 1, "one attempt, no retry");
        assert_eq!(namer.failures(expected), 1);
        if outage {
            let said = namer.explain(expected);
            assert!(said.starts_with(expected.label()), "{said}");
            assert!(
                said.ends_with("not asked again for 10 minutes; sent page 1 of 1, 63 characters"),
                "{said}"
            );
            assert_eq!(namer.suggest(LETTER), Err(Failure::Resting));
            assert_eq!(bridge.calls(), 1);
        } else if expected == Failure::Stopped {
            assert_eq!(namer.explain(expected), expected.label());
            assert_eq!(title(namer.suggest(LETTER)).as_deref(), Ok("Next"));
            assert_eq!(bridge.calls(), 2);
        } else {
            // The category and how much was sent, counts only.
            assert_eq!(
                namer.explain(expected),
                format!("{}; sent page 1 of 1, 63 characters", expected.label())
            );
            // Not an outage: the next document asks again.
            assert_eq!(title(namer.suggest(LETTER)).as_deref(), Ok("Next"));
            assert_eq!(bridge.calls(), 2);
        }
    }
}

#[test]
fn a_rejected_title_is_not_an_outage() {
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![
            Ok(crate::namegen::testkit::answer("Statement from <bank>")),
            Ok(crate::namegen::testkit::answer("Statement from Acme Bank")),
        ],
    );
    let namer = text_namer(&bridge);
    let rejected = Failure::RejectedTitle(Rule::Markup);
    assert_eq!(namer.suggest(LETTER), Err(rejected));
    assert_eq!(
        namer.explain(rejected),
        "rejected title: angle brackets; sent page 1 of 1, 63 characters, 600 tokens"
    );
    assert_eq!(
        title(namer.suggest(LETTER)).as_deref(),
        Ok("Statement from Acme Bank")
    );
}

#[test]
fn after_the_rest_the_model_is_asked_again() {
    assert_eq!(COOL_OFF, Duration::from_secs(600));
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![
            Err(BridgeError::Timeout(Duration::from_secs(15))),
            Ok(crate::namegen::testkit::answer("Statement from Acme Bank")),
        ],
    );
    let namer = bridge.namer().with_cool_off(Duration::from_millis(300));
    assert_eq!(namer.suggest(LETTER), Err(Failure::Timeout));
    assert_eq!(namer.suggest(LETTER), Err(Failure::Resting));
    assert_eq!(bridge.calls(), 1);
    thread::sleep(Duration::from_millis(400));
    assert_eq!(
        title(namer.suggest(LETTER)).as_deref(),
        Ok("Statement from Acme Bank")
    );
    assert_eq!(bridge.calls(), 2);
}

#[test]
fn too_little_text_makes_no_request() {
    let bridge = FakeBridge::titling("Never");
    let namer = bridge.namer();
    assert_eq!(
        namer.suggest("one two three four"),
        Err(Failure::TooLittleText)
    );
    assert_eq!(bridge.calls(), 0);
}

#[test]
fn garbage_titles_are_cleaned_or_refused() {
    let clean = [
        ("Acme/Bank: Statement", "Acme-Bank- Statement"),
        ("Acme Bank Statement.pdf", "Acme Bank Statement"),
        ("Acme Bank Statement.PDF.", "Acme Bank Statement"),
        ("Invoice.docx", "Invoice"),
        ("  Acme\u{0}\u{7}Bank\t\tLetter  ", "AcmeBank Letter"),
        ("Acme \u{202e}Bank\u{200b}", "Acme Bank"),
        ("../../etc/passwd", "-..-etc-passwd"),
        ("Dr. Smith Co. Ltd.", "Dr. Smith Co. Ltd"),
        // Too long: shortened at a word boundary.
        (
            &"Long title ".repeat(20),
            "Long title Long title Long title Long title",
        ),
    ];
    for (raw, expected) in clean {
        let bridge = FakeBridge::titling(raw);
        let title = bridge.namer().suggest(LETTER).unwrap().title;
        assert_eq!(title, expected, "{raw:?}");
        let name = &title;
        assert!(!title.contains(['/', ':']), "{name}");
        assert!(!title.chars().any(char::is_control), "{name}");
        assert!(!title.to_lowercase().ends_with(".pdf"), "{name}");
    }
    // Numbers are allowed.
    for raw in [
        "Invoice 123456",
        "Form 1099-INT 2025",
        "Statement Page 1 of 2",
    ] {
        let bridge = FakeBridge::titling(raw);
        assert_eq!(bridge.namer().suggest(LETTER).unwrap().title, raw);
    }
    let refused = [
        ("", Failure::EmptyTitle),
        (" \n\t ", Failure::EmptyTitle),
        ("...", Failure::EmptyTitle),
        // A placeholder, copied.
        (
            "Schedule K-1 from <partnership>",
            Failure::RejectedTitle(Rule::Markup),
        ),
    ];
    for (raw, expected) in refused {
        let bridge = FakeBridge::titling(raw);
        assert_eq!(bridge.namer().suggest(LETTER), Err(expected), "{raw:?}");
    }
}

#[test]
fn the_first_page_is_sent_whole_and_the_helper_fits_it_to_the_token_budget() {
    // 3,000 characters: past a reader's 2,000, sent whole to Apple's model.
    let page = format!(
        "TOPMARK Acme Bank statement of account {}ENDMARK",
        "filler words follow here ".repeat(118)
    );
    assert!(page.chars().count() > request::MAX_CHARS);
    let bridge = FakeBridge::titling("Acme Bank Statement");
    bridge.namer().suggest(&page).unwrap();
    let seen = bridge.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].text, page);
    assert_eq!(seen[0].budget, request::TOKEN_BUDGET);
    assert_eq!(seen[0].head, request::USER_HEAD);
    // A page past any window is cut to the ceiling here, from its end; the
    // helper then fits the start to the budget by the model's own count.
    let huge = format!(
        "TOPMARK Acme Bank statement of account {}",
        "filler words follow here ".repeat(1600)
    );
    let bridge = FakeBridge::titling("Acme Bank Statement");
    bridge.namer().suggest(&huge).unwrap();
    let sent = &bridge.seen()[0].text;
    assert!(sent.chars().count() <= request::PAGE_CEILING);
    assert!(sent.chars().count() > request::PAGE_CEILING - 30);
    assert!(huge.starts_with(sent.as_str()));
}

/// The pages of a made-up document, each with a marker word.
fn pages(texts: &[&str]) -> Vec<String> {
    texts.iter().map(|&t| t.to_owned()).collect()
}

const PAGE_ONE: &str = "PAGEONE Harbor Lantern Savings Bank\nNotice of change to your account \
                        terms and the fees that apply from next month";
const PAGE_TWO: &str = "PAGETWO Schedule of fees for savings accounts and the dates they apply";
const PAGE_THREE: &str = "PAGETHREE Questions and answers about the changes to your account";

#[test]
fn a_document_of_several_pages_sends_its_first_page_only() {
    let bridge = FakeBridge::titling("Notice from Harbor Lantern Savings Bank");
    let namer = text_namer(&bridge);
    let name = namer
        .suggest_until(&pages(&[PAGE_ONE, PAGE_TWO, PAGE_THREE]), None)
        .unwrap();
    assert_eq!(name.title, "Notice from Harbor Lantern Savings Bank");
    let seen = bridge.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].text, PAGE_ONE);
    assert_eq!(seen[0].head, request::USER_HEAD);
    let sent = namer.sent().unwrap();
    assert_eq!(sent.next, None);
    assert_eq!(sent.of, 3);
    assert_eq!(
        sent.to_string(),
        format!(
            "sent page 1 of 3, {} characters, 600 tokens",
            PAGE_ONE.chars().count()
        )
    );
}

#[test]
fn a_sparse_first_page_is_sent_with_the_next_page_that_has_text() {
    assert_eq!(request::SPARSE_WORDS, 10);
    // A cover of four words, then an empty side, then the letter.
    let cover = "PAGEONE Harbor Lantern Bank";
    let bridge = FakeBridge::titling("Notice from Harbor Lantern Savings Bank");
    let namer = bridge.namer();
    namer
        .suggest_until(&pages(&[cover, " \n ", PAGE_THREE]), None)
        .unwrap();
    let seen = bridge.seen();
    assert_eq!(seen.len(), 1, "one request, with both pages");
    assert_eq!(seen[0].head, request::USER_HEAD_PAGES);
    assert_eq!(
        seen[0].text,
        format!("{cover}{}{PAGE_THREE}", request::page_break(3))
    );
    assert_eq!(namer.sent().unwrap().next, Some(3));
    // A sparse page with no next page is sent alone, if it has 5 words.
    let bridge = FakeBridge::titling("Notice from Harbor Lantern");
    bridge
        .namer()
        .suggest_until(&pages(&["PAGEONE Harbor Lantern Bank notice"]), None)
        .unwrap();
    assert_eq!(bridge.seen()[0].text, "PAGEONE Harbor Lantern Bank notice");
    // Too few words even with the next page: no request.
    let bridge = FakeBridge::titling("Never");
    assert_eq!(
        bridge
            .namer()
            .suggest_until(&pages(&["Harbor", "Lantern Bank"]), None),
        Err(Failure::TooLittleText)
    );
    assert_eq!(bridge.calls(), 0);
}

#[test]
fn an_unusable_title_from_the_first_page_is_asked_again_with_the_next_page() {
    for first in [
        Ok(crate::namegen::testkit::answer("Notice from &lt;bank&gt;")),
        Ok(crate::namegen::testkit::answer("  ")),
        Err(BridgeError::Failed),
    ] {
        let bridge = FakeBridge::new(
            Availability::Available {
                context_tokens: 8192,
            },
            vec![
                first.clone(),
                Ok(crate::namegen::testkit::answer(
                    "Notice from Harbor Lantern",
                )),
            ],
        );
        let namer = bridge.namer();
        let name = namer.suggest_until(&pages(&[PAGE_ONE, "", PAGE_THREE]), None);
        assert_eq!(
            title(name).as_deref(),
            Ok("Notice from Harbor Lantern"),
            "{first:?}"
        );
        let seen = bridge.seen();
        assert_eq!(seen.len(), 2, "{first:?}");
        assert_eq!(seen[0].text, PAGE_ONE);
        assert_eq!(seen[1].head, request::USER_HEAD_PAGES);
        assert_eq!(
            seen[1].text,
            format!("{PAGE_ONE}{}{PAGE_THREE}", request::page_break(3))
        );
        let sent = namer.sent().unwrap();
        assert_eq!(sent.next, Some(3));
        assert!(sent.after.is_some());
        assert_eq!(namer.named(), 1);
    }
}

#[test]
fn no_second_attempt_after_a_refusal_an_outage_too_long_a_text_or_a_stop() {
    for (error, failure) in [
        (BridgeError::Refused, Failure::Refused),
        (BridgeError::Language, Failure::Refused),
        (BridgeError::Context, Failure::TooLong),
        (
            BridgeError::Timeout(Duration::from_secs(15)),
            Failure::Timeout,
        ),
        (BridgeError::RateLimited, Failure::ModelError),
        (BridgeError::Protocol(Fault::NotJson), Failure::ModelError),
        (
            BridgeError::Unavailable(Unavailable::ModelNotReady),
            Failure::Unavailable,
        ),
        (BridgeError::Stopped, Failure::Stopped),
    ] {
        let bridge = FakeBridge::new(
            Availability::Available {
                context_tokens: 8192,
            },
            vec![
                Err(error.clone()),
                Ok(crate::namegen::testkit::answer("Never used")),
            ],
        );
        let namer = bridge.namer();
        assert_eq!(
            namer.suggest_until(&pages(&[PAGE_ONE, PAGE_TWO]), None),
            Err(failure),
            "{error:?}"
        );
        assert_eq!(bridge.calls(), 1, "{error:?}");
    }
}

#[test]
fn a_failed_second_attempt_logs_both_reasons_and_the_counts() {
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![
            Ok(crate::namegen::testkit::answer("..")),
            Ok(crate::namegen::testkit::answer("<sender>")),
        ],
    );
    let namer = text_namer(&bridge);
    let failure = namer
        .suggest_until(&pages(&[PAGE_ONE, PAGE_TWO]), None)
        .unwrap_err();
    assert_eq!(failure, Failure::RejectedTitle(Rule::Markup));
    let chars = PAGE_ONE.chars().count()
        + request::page_break(2).chars().count()
        + PAGE_TWO.chars().count();
    let said = namer.explain(failure);
    assert_eq!(
        said,
        format!(
            "rejected title: angle brackets; sent pages 1 and 2 of 2, {chars} characters, 600 \
             tokens; second attempt, page 1 alone failed: empty title"
        )
    );
    assert!(!said.contains("PAGE"), "{said}");
    assert_eq!(namer.failures(failure), 1);
}

#[test]
fn every_fallback_reason_is_logged_as_a_category_with_counts_and_no_text() {
    // Each first answer from the fake helper, and the words the log line
    // starts with. A one-page document: no second attempt.
    let page = "SECRETWORD Harbor Lantern Savings Bank notice of new terms";
    let chars = page.chars().count();
    let cases: Vec<(Result<Answer, BridgeError>, String)> = vec![
        (
            Err(BridgeError::Context),
            format!("text too long for the model; sent page 1 of 1, {chars} characters"),
        ),
        (
            Err(BridgeError::Refused),
            format!("model refused; sent page 1 of 1, {chars} characters"),
        ),
        (
            Err(BridgeError::Timeout(Duration::from_secs(15))),
            format!(
                "timeout: timed out after 15 s; the model is not asked again for 10 minutes; \
                 sent page 1 of 1, {chars} characters"
            ),
        ),
        (
            Err(BridgeError::Unavailable(Unavailable::ModelNotReady)),
            "model unavailable: the Apple language model on this Mac is not ready (still \
             downloading or preparing); the model is not asked again for 10 minutes"
                .to_owned(),
        ),
        (
            Ok(crate::namegen::testkit::answer("Notice from <secretword>")),
            format!(
                "rejected title: angle brackets; sent page 1 of 1, {chars} characters, 600 tokens"
            ),
        ),
        (
            Ok(crate::namegen::testkit::answer(
                "Notice from &lt;secretword&gt;\nSource: SECRETWORD",
            )),
            format!(
                "rejected title: angle brackets; sent page 1 of 1, {chars} characters, 600 tokens"
            ),
        ),
        (
            Ok(crate::namegen::testkit::answer("Scanned document")),
            format!(
                "rejected title: it only describes the scan; sent page 1 of 1, {chars} \
                 characters, 600 tokens"
            ),
        ),
        (
            Ok(crate::namegen::testkit::answer(" ")),
            format!("empty title; sent page 1 of 1, {chars} characters, 600 tokens"),
        ),
    ];
    for (first, expected) in cases {
        let bridge = FakeBridge::new(
            Availability::Available {
                context_tokens: 8192,
            },
            vec![first.clone()],
        );
        let namer = text_namer(&bridge);
        let failure = namer.suggest(page).unwrap_err();
        let said = namer.explain(failure);
        assert_eq!(said, expected, "{first:?}");
        assert!(!said.to_lowercase().contains("secretword"), "{said}");
    }
}

#[test]
fn a_cut_to_fit_is_said() {
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![Ok(Answer {
            cut: true,
            prompt_tokens: 4090,
            ..crate::namegen::testkit::answer("Notice from Harbor Lantern")
        })],
    );
    let namer = text_namer(&bridge);
    namer.suggest(PAGE_ONE).unwrap();
    assert!(
        namer
            .sent()
            .unwrap()
            .to_string()
            .ends_with("4090 tokens, cut to fit"),
        "{:?}",
        namer.sent()
    );
}

// ---- a title over the limit: the shortening request ----------------------------------------------------------

/// A page whose words are a secret marker, so that no log line may show it.
const LONG_PAGE: &str = "SECRETWORD Harbor Lantern Savings Bank notice of new terms and the \
                         fees that apply";

/// A model title of 100 characters with the secret marker, over the limit.
const LONG_TITLE: &str = "Notice of Changes to Your Savings Account Terms and Fees from \
                          SECRETWORD Harbor Lantern Savings Bank";

/// [`LONG_TITLE`] cut mechanically ([`crate::namegen::title::cut`]) to
/// [`ROOM`].
const LONG_CUT: &str = "Notice of Changes to Your Savings Account";

/// The description's room in a name without a suffix: the soft ceiling.
const ROOM: usize = crate::scan::name::DESCRIPTION_SOFT;

/// What the `name: model` line says after the counts of what was sent: the
/// source and the title ([`crate::namegen::Sent::outcome`]), for `got`.
fn outcome(namer: &crate::namegen::NameModel, got: &Named) -> String {
    let recorded = crate::spool::RecordedName {
        base: got.title.clone(),
        source: crate::spool::NameSource::Model,
        document_source: got.source.clone(),
    };
    let fitted = crate::scan::name::fit_for(&recorded, "");
    namer.sent().unwrap().outcome(&fitted)
}

/// A bridge that answers `first` and then `second`.
fn twice(
    first: Result<Answer, BridgeError>,
    second: Result<Answer, BridgeError>,
) -> Arc<FakeBridge> {
    FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![first, second],
    )
}

// The shortening request asks for the target, less than a shorter title may
// have.
const _: () = assert!(request::SHORTEN_TO == crate::scan::name::DESCRIPTION_TARGET);
const _: () = assert!(request::SHORTEN_TO < ROOM);

#[allow(clippy::unnecessary_wraps)] // a scripted answer, as the fake bridge takes it
fn ok(title: &str) -> Result<Answer, BridgeError> {
    Ok(crate::namegen::testkit::answer(title))
}

/// The counts the log line starts with for [`LONG_PAGE`], one page.
fn long_counts() -> String {
    format!(
        "sent page 1 of 1, {} characters, 600 tokens",
        LONG_PAGE.chars().count()
    )
}

#[test]
fn a_title_that_fits_makes_no_shortening_request() {
    // 19 + 3 + 19 are within the 45 characters: the source is kept.
    let bridge = twice(
        ok("Title: Notice of New Terms\nSource: Harbor Lantern Bank"),
        ok("Never"),
    );
    let namer = text_namer(&bridge);
    let got = namer.suggest(LONG_PAGE).unwrap();
    assert_eq!(got.title, "Notice of New Terms");
    assert_eq!(got.source.as_deref(), Some("Harbor Lantern Bank"));
    assert_eq!(bridge.calls(), 1);
    assert_eq!(namer.sent().unwrap().shortening, None);
    assert_eq!(namer.sent().unwrap().to_string(), long_counts());
    assert_eq!(
        outcome(&namer, &got),
        "source: kept, 19 characters; title: 19 characters"
    );
    // Exactly the limit is no shortening either, and leaves no room for the
    // source.
    let limit = "Notice ".repeat(5) + "Banks Acme";
    assert_eq!(limit.chars().count(), ROOM);
    let bridge = twice(
        ok(&format!("{limit}\nHarbor Lantern Savings Bank")),
        ok("Never"),
    );
    let namer = bridge.namer();
    let got = namer.suggest(LONG_PAGE).unwrap();
    assert_eq!(got.title, limit);
    assert_eq!(got.source, None);
    assert_eq!(bridge.calls(), 1);
    assert_eq!(
        outcome(&namer, &got),
        "source: left out, 27 characters (over 45 characters beside the title); title: 45 \
         characters"
    );
}

#[test]
fn the_source_is_kept_whole_in_its_short_form_or_left_out_by_code() {
    let page = "SECRETWORD Harbor Lantern Savings Bank LLC notice of new terms and the fees \
                that apply";
    let named = |title: &str| {
        let bridge = FakeBridge::titling(&format!(
            "Title: {title}\nSource: Harbor Lantern Savings Bank LLC"
        ));
        let namer = bridge.namer();
        let got = namer.suggest(page).unwrap();
        assert_eq!(bridge.calls(), 1, "no model call shortens a source");
        let said = outcome(&namer, &got);
        assert!(!said.to_lowercase().contains("secretword"), "{said}");
        (got.source, said)
    };
    // 9 + 3 + 31: within the 45 characters.
    assert_eq!(
        named("New Terms"),
        (
            Some("Harbor Lantern Savings Bank LLC".to_owned()),
            "source: kept, 31 characters; title: 9 characters".to_owned()
        )
    );
    // 15 + 3 + 31 are not, 15 + 3 + 27 are: the short form, without `LLC`.
    assert_eq!(
        named("Notice of Terms"),
        (
            Some("Harbor Lantern Savings Bank".to_owned()),
            "source: short form, 31 to 27 characters; title: 15 characters".to_owned()
        )
    );
    // Not even the short form fits beside 19 characters: the title wins.
    assert_eq!(
        named("Notice of New Terms"),
        (
            None,
            "source: left out, 31 characters (over 45 characters beside the title); title: 19 \
             characters"
                .to_owned()
        )
    );
}

#[test]
fn a_long_title_is_sent_back_alone_to_be_shortened_and_the_answer_is_the_title() {
    assert_eq!(LONG_TITLE.chars().count(), 100);
    assert_eq!(crate::namegen::title::cut(LONG_TITLE, ROOM), LONG_CUT);
    let bridge = twice(
        ok(&format!(
            "Title: {LONG_TITLE}\nSource: Harbor Lantern Savings Bank"
        )),
        ok("Savings Account Terms from SECRETWORD"),
    );
    let namer = text_namer(&bridge);
    let got = namer.suggest(LONG_PAGE).unwrap();
    // Over the 30 asked for, within the 45 a shorter title may have.
    assert_eq!(got.title, "Savings Account Terms from SECRETWORD");
    // The source does not fit beside the shorter title: the name has none.
    assert_eq!(got.source, None);
    let seen = bridge.seen();
    assert_eq!(seen.len(), 2);
    // The second request: its own instructions, the long title as the only
    // data, never the page.
    assert_eq!(
        seen[1].instructions,
        request::shorten_task(request::SHORTEN_TO)
    );
    assert_eq!(seen[1].head, request::shorten_head(100));
    assert_eq!(seen[1].text, LONG_TITLE);
    assert_eq!(seen[1].tail, request::SHORTEN_TAIL);
    assert_eq!(seen[1].budget, request::TOKEN_BUDGET);
    assert!(!seen[1].text.contains("fees that apply"));
    assert!(!seen[1].head.contains("SECRETWORD"));
    // The instructions ask for less than the limit (checked at compile time
    // below), say it is for a file name, and assume no part of the title.
    let task = request::shorten_task(request::SHORTEN_TO);
    assert!(
        task.contains(&format!("at most {} characters", request::SHORTEN_TO)),
        "{task}"
    );
    assert!(task.contains("file name"), "{task}");
    for assumption in ["sender", "issuer", "source", "kind of document", "name of"] {
        assert!(!task.contains(assumption), "{assumption}: {task}");
    }
    let said = format!("{}; {}", namer.sent().unwrap(), outcome(&namer, &got));
    assert_eq!(
        said,
        format!(
            "{}; source: left out, 27 characters (over 45 characters beside the title); title: \
             100 to 37 characters, shortening call: accepted",
            long_counts()
        )
    );
    assert!(!said.to_lowercase().contains("secretword"), "{said}");
    assert_eq!(namer.named(), 1);
    // The source is placed beside the final title: one that fits beside the
    // shorter title stays.
    let bridge = twice(
        ok(&format!("Title: {LONG_TITLE}\nSource: Harbor Lantern Bank")),
        ok("Savings Account Terms"),
    );
    let namer = text_namer(&bridge);
    let got = namer.suggest(LONG_PAGE).unwrap();
    assert_eq!(got.title, "Savings Account Terms");
    assert_eq!(got.source.as_deref(), Some("Harbor Lantern Bank"));
    assert!(
        outcome(&namer, &got).starts_with("source: kept, 19 characters; title: 100 to 21"),
        "{}",
        outcome(&namer, &got)
    );
}

#[test]
fn the_long_title_cannot_close_its_tags() {
    // A placeholder that the mechanical cut removes stays in the long title,
    // escaped.
    let long = "Application for Renewal of Residential Rental Property Business License \
                from <agency>";
    let bridge = twice(ok(long), ok("Never"));
    let namer = bridge.namer();
    assert_eq!(
        title(namer.suggest(LONG_PAGE)).as_deref(),
        Ok("Application for Renewal of Residential Rental")
    );
    let seen = bridge.seen();
    assert_eq!(seen.len(), 2);
    assert!(
        seen[1].text.ends_with("from &lt;agency&gt;"),
        "{}",
        seen[1].text
    );
    assert!(!seen[1].text.contains(['<', '>']));
}

#[test]
fn a_shortening_that_fails_leaves_the_mechanical_cut_and_says_why() {
    let cut = LONG_CUT.chars().count();
    let fallback = |how: &str| {
        format!(
            "{}; source: none; title: 100 to {cut} characters, shortening call: {how}, cut \
             mechanically",
            long_counts()
        )
    };
    let cases: Vec<(Result<Answer, BridgeError>, String)> = vec![
        (
            ok(&format!("{LONG_TITLE} again")),
            fallback("rejected: a word that is not in the long title"),
        ),
        (
            ok(&format!("{LONG_TITLE} from &lt;bank&gt;")),
            fallback("rejected: angle brackets"),
        ),
        (
            ok("Notice of Changes 2026 from SECRETWORD"),
            fallback("rejected: a word that is not in the long title"),
        ),
        (
            ok("Notice of Changes from <bank>"),
            fallback("rejected: angle brackets"),
        ),
        (
            ok("Notice of Changes from &lt;bank&gt;"),
            fallback("rejected: angle brackets"),
        ),
        (
            ok("Savings Terms from SECRETWORD Bank Inc"),
            fallback("rejected: a word that is not in the long title"),
        ),
        (ok("  "), fallback("rejected: empty title")),
        (Err(BridgeError::Refused), fallback("failed: model refused")),
        (Err(BridgeError::Failed), fallback("failed: model error")),
        (
            Err(BridgeError::Context),
            fallback("failed: text too long for the model"),
        ),
        (
            Err(BridgeError::Protocol(Fault::NotJson)),
            fallback("failed: model error (the model is not asked again for 10 minutes)"),
        ),
        (
            Err(BridgeError::Timeout(Duration::from_secs(15))),
            fallback("failed: timeout (the model is not asked again for 10 minutes)"),
        ),
    ];
    for (second, expected) in cases {
        let bridge = twice(ok(LONG_TITLE), second.clone());
        let namer = text_namer(&bridge);
        let got = namer.suggest(LONG_PAGE).unwrap();
        assert_eq!(got.title, LONG_CUT, "{second:?}");
        assert_eq!(bridge.calls(), 2, "{second:?}");
        let said = format!("{}; {}", namer.sent().unwrap(), outcome(&namer, &got));
        assert_eq!(said, expected, "{second:?}");
        assert!(!said.to_lowercase().contains("secretword"), "{said}");
        assert!(!said.contains("Notice"), "{said}");
        // Named all the same: length alone never gives the default name.
        assert_eq!(namer.named(), 1);
        let outage = second.as_ref().is_err_and(BridgeError::is_outage);
        if outage {
            // The next document is not held up by a model that failed.
            assert_eq!(namer.suggest(LONG_PAGE), Err(Failure::Resting));
            assert_eq!(bridge.calls(), 2);
        }
    }
}

#[test]
fn a_shorter_title_still_too_long_is_cut_rather_than_the_long_one() {
    // 58 characters, over the 45: the answer leads with the words the model
    // kept, so it is cut at a word boundary, without the dangling `from`.
    let answer = "Savings Account Terms and Fees from SECRETWORD Harbor Bank";
    assert_eq!(answer.chars().count(), 58);
    let bridge = twice(ok(LONG_TITLE), ok(answer));
    let namer = text_namer(&bridge);
    let got = namer.suggest(LONG_PAGE).unwrap();
    assert_eq!(got.title, "Savings Account Terms and Fees");
    assert_ne!(got.title, LONG_CUT);
    let said = format!("{}; {}", namer.sent().unwrap(), outcome(&namer, &got));
    assert_eq!(
        said,
        format!(
            "{}; source: none; title: 100 to 30 characters, shortening call: still too long (58 \
             characters), answer cut",
            long_counts()
        )
    );
    assert!(!said.to_lowercase().contains("secretword"), "{said}");
}

#[test]
fn a_stop_during_the_shortening_request_ends_naming() {
    let bridge = twice(ok(LONG_TITLE), Err(BridgeError::Stopped));
    let namer = bridge.namer();
    assert_eq!(namer.suggest(LONG_PAGE), Err(Failure::Stopped));
    assert_eq!(bridge.calls(), 2);
    assert_eq!(namer.failures(Failure::Stopped), 1);
    assert_eq!(namer.named(), 0);
}

#[test]
fn a_long_title_that_a_rule_refuses_makes_no_shortening_request() {
    let page = LONG_PAGE;
    for (first, refused) in [
        // A placeholder inside what the cut keeps.
        (format!("Notice from <bank> {LONG_TITLE}"), Rule::Markup),
        (
            format!("Notice from &lt;bank&gt; {LONG_TITLE}"),
            Rule::Markup,
        ),
    ] {
        let bridge = twice(ok(&first), ok("Notice from Harbor Lantern"));
        let namer = bridge.namer();
        assert_eq!(
            namer.suggest(page),
            Err(Failure::RejectedTitle(refused)),
            "{first}"
        );
        assert_eq!(bridge.calls(), 1, "{first}");
        assert_eq!(namer.sent().unwrap().shortening, None);
    }
}

#[test]
fn a_long_title_of_the_second_attempt_is_shortened_too() {
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![
            ok("Notice from <bank>"),
            ok(LONG_TITLE),
            ok("Savings Account Terms from Harbor"),
        ],
    );
    let namer = bridge.namer();
    let got = namer
        .suggest_until(&pages(&[PAGE_ONE, PAGE_TWO]), None)
        .unwrap();
    assert_eq!(got.title, "Savings Account Terms from Harbor");
    assert_eq!(bridge.calls(), 3);
    let said = format!("{}; {}", namer.sent().unwrap(), outcome(&namer, &got));
    assert!(
        said.ends_with(
            "second attempt, page 1 alone failed: rejected title: angle brackets; source: none; \
             title: 100 to 33 characters, shortening call: accepted"
        ),
        "{said}"
    );
}

#[test]
fn the_source_is_checked_against_what_the_helper_kept_of_the_page() {
    // The helper cut the page after its first line: a source named only
    // below the cut was not seen by the model.
    let page = "Harbor Lantern Savings Bank notice of new terms\nSECRETWORD Northwind \
                Instruments Corporation sends its regards";
    let kept = "Harbor Lantern Savings Bank notice of new terms".len();
    let answer = |source: &str| {
        Ok(Answer {
            cut: true,
            kept: Some(kept),
            ..crate::namegen::testkit::answer(&format!("Title: Notice\nSource: {source}"))
        })
    };
    let bridge = twice(answer("Northwind Instruments Corporation"), ok("Never"));
    let namer = bridge.namer();
    let got = namer.suggest(page).unwrap();
    assert_eq!(got.source, None);
    assert_eq!(namer.sent().unwrap().source, Some(SourceAnswer::NotOnPage));
    let bridge = twice(answer("Harbor Lantern Savings Bank"), ok("Never"));
    let got = bridge.namer().suggest(page).unwrap();
    assert_eq!(got.source.as_deref(), Some("Harbor Lantern Savings Bank"));
    // What the helper says is used only when it is a prefix of the text.
    let reply = crate::namegen::testkit::answer("x");
    for (said, seen) in [
        (None, page),
        (Some(kept), &page[..kept]),
        (Some(page.len()), page),
        (Some(page.len() + 1), page),
    ] {
        let reply = Answer {
            kept: said,
            ..reply.clone()
        };
        assert_eq!(reply.seen(page), seen, "{said:?}");
    }
    // Inside a character: not a prefix.
    let accented = "Caf\u{e9} Roma";
    let reply = Answer {
        kept: Some(4),
        ..reply.clone()
    };
    assert_eq!(reply.seen(accented), accented);
}

#[test]
fn naming_as_a_whole_keeps_to_one_deadline() {
    // A 1 s deadline, and a later request needs 500 ms of it. The first
    // attempt takes 100 ms and gives an unusable title; the second is made
    // and given what is left, and takes 600 ms; then too little is left for
    // the shortening request.
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![ok("Notice from <bank>"), ok(LONG_TITLE), ok("Never")],
    );
    bridge.taking_each(vec![Duration::from_millis(100), Duration::from_millis(600)]);
    let namer = bridge
        .namer()
        .within(Duration::from_secs(1))
        .with_min_call(Duration::from_millis(500));
    let start = Instant::now();
    let got = namer
        .suggest_until(&pages(&[PAGE_ONE, PAGE_TWO]), None)
        .unwrap();
    let took = start.elapsed();
    // The shortening request was not made: the mechanical cut is the title.
    assert_eq!(got.title, LONG_CUT);
    assert_eq!(bridge.calls(), 2);
    let seen = bridge.seen();
    assert!(seen.iter().all(|s| s.deadline == seen[0].deadline));
    assert!(seen[0].deadline.is_some());
    // Both requests' deadline is the start of naming and the budget.
    let deadline = seen[0].deadline.unwrap();
    assert!(deadline <= start + Duration::from_secs(1) + Duration::from_millis(50));
    assert!(took >= Duration::from_millis(700), "{took:?}");
    let said = outcome(&namer, &got);
    assert!(
        said.ends_with(&format!(
            "title: 100 to {} characters, shortening call: not made, the naming deadline was \
             near, cut mechanically",
            LONG_CUT.chars().count()
        )),
        "{said}"
    );
    // A request that hangs holds naming up for the deadline, once, not once
    // a request: the second attempt is not made.
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![ok("Never"), ok("Never")],
    );
    bridge.taking(Duration::from_secs(60));
    let namer = bridge
        .namer()
        .within(Duration::from_millis(200))
        .with_min_call(Duration::from_millis(100));
    let start = Instant::now();
    assert_eq!(
        namer.suggest_until(&pages(&[PAGE_ONE, PAGE_TWO]), None),
        Err(Failure::Timeout)
    );
    let took = start.elapsed();
    // 200 ms, not the request's 60 s (with room for a loaded machine).
    assert!(took < Duration::from_secs(5), "{took:?}");
    assert_eq!(bridge.calls(), 1);
}

#[test]
fn a_later_request_cut_short_by_the_deadline_is_no_outage() {
    // The first attempt gives an unusable title after 1.3 s of a 2 s
    // deadline; the second, given what is left, less than half, runs into
    // it. The model is not put to rest for that.
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![
            ok("Notice from <bank>"),
            ok("Never"),
            ok("Notice of New Terms"),
        ],
    );
    bridge.taking_each(vec![Duration::from_millis(1300), Duration::from_secs(60)]);
    let namer = bridge
        .namer()
        .within(Duration::from_secs(2))
        .with_min_call(Duration::from_millis(100));
    let first = namer.suggest_until(&pages(&[PAGE_ONE, PAGE_TWO]), None);
    assert_eq!(first, Err(Failure::Timeout));
    assert_eq!(bridge.calls(), 2);
    // The next document asks the model at once.
    let got = namer.suggest(PAGE_ONE).unwrap();
    assert_eq!(got.title, "Notice of New Terms");
}

#[test]
fn the_soft_room_holds_unless_the_file_names_room_is_smaller() {
    // An incomplete document's 67 characters are more than the 45: the same
    // shortening as for a complete one.
    let title = "Notice of Changes to Your Savings Account Terms";
    assert_eq!(title.chars().count(), 47);
    let room = crate::scan::name::description_room(true);
    assert_eq!(room, 67);
    let bridge = twice(
        ok(&format!("Title: {title}\nSource: Harbor Lantern Bank")),
        ok("Savings Account Terms"),
    );
    let namer = bridge.namer();
    let got = namer
        .suggest_within(&pages(&[LONG_PAGE]), None, room)
        .unwrap();
    assert_eq!(got.title, "Savings Account Terms");
    assert_eq!(got.source.as_deref(), Some("Harbor Lantern Bank"));
    assert_eq!(bridge.calls(), 2);
    assert_eq!(
        bridge.seen()[1].instructions,
        request::shorten_task(request::SHORTEN_TO)
    );
    assert_eq!(namer.sent().unwrap().room, ROOM);
    // A smaller room is the limit: of the title, of the shortening request
    // and of the source beside the title.
    let bridge = twice(
        ok(&format!("Title: {title}\nSource: Harbor Lantern Bank")),
        ok("Never"),
    );
    let namer = bridge.namer();
    let got = namer
        .suggest_within(&pages(&[LONG_PAGE]), None, 20)
        .unwrap();
    assert_eq!(got.title, "Notice of Changes");
    assert_eq!(got.source, None);
    assert_eq!(bridge.seen()[1].instructions, request::shorten_task(20));
    assert_eq!(namer.sent().unwrap().room, 20);
}

#[test]
fn a_title_of_multi_byte_characters_is_shortened_to_fit_the_bytes() {
    // 70 three-byte characters: within 80 characters, over 200 bytes.
    let word = "\u{6771}\u{4eac}\u{96fb}\u{529b}\u{682a}\u{5f0f}\u{4f1a}";
    let long = [word; 10].join(" ");
    assert!(long.chars().count() <= 80 && long.len() > crate::scan::name::MAX_NAME_BYTES);
    let page = format!("{long} statement of the account for this month");
    let bridge = twice(ok(&long), ok(&[word; 3].join(" ")));
    let namer = bridge.namer();
    let got = namer.suggest(&page).unwrap();
    assert_eq!(got.title, [word; 3].join(" "));
    // Asked for few enough characters for the bytes.
    let asked = request::shorten_to(80, &long);
    assert!(asked * 3 <= crate::scan::name::MAX_NAME_BYTES, "{asked}");
    assert_eq!(bridge.seen()[1].instructions, request::shorten_task(asked));
    // A failed shortening leaves the cut to the bytes, at a word boundary.
    let bridge = twice(ok(&long), Err(BridgeError::Failed));
    let got = bridge.namer().suggest(&page).unwrap();
    assert!(got.title.len() <= crate::scan::name::MAX_NAME_BYTES);
    assert!(long.starts_with(&got.title) && !got.title.ends_with(' '));
}

#[test]
fn apple_is_the_default_name_model_and_none_turns_it_off() {
    assert_eq!(DEFAULT_MODEL, "apple");
    let t = DEFAULT_TIMEOUT;
    let by_default = build(None, NameContext::FirstPage, t, false)
        .unwrap()
        .expect("a namer by default");
    assert_eq!(by_default.label(), "apple");
    let named = build(Some("apple"), NameContext::FirstPage, t, false)
        .unwrap()
        .expect("a namer");
    assert_eq!(named.label(), "apple");
    assert!(
        build(Some("none"), NameContext::FirstPage, t, false)
            .unwrap()
            .is_none()
    );
    assert!(build(None, NameContext::None, t, false).unwrap().is_none());
    assert!(
        build(Some("apple"), NameContext::None, t, false)
            .unwrap()
            .is_none()
    );
    // Other specs still work, and `none` is not a reader spec.
    assert_eq!(
        build(Some("claude:haiku"), NameContext::FirstPage, t, false)
            .unwrap()
            .unwrap()
            .label(),
        "claude:haiku"
    );
    assert!(build(Some("None"), NameContext::FirstPage, t, false).is_err());
    assert!(build(Some("apple:x"), NameContext::FirstPage, t, false).is_err());
}

#[test]
fn the_apple_model_has_a_shorter_default_deadline() {
    assert_eq!(APPLE_TIMEOUT, Duration::from_secs(15));
    assert_eq!(default_timeout(None), APPLE_TIMEOUT);
    assert_eq!(default_timeout(Some("apple")), APPLE_TIMEOUT);
    assert_eq!(default_timeout(Some("claude:haiku")), DEFAULT_TIMEOUT);
    assert_eq!(default_timeout(Some("none")), DEFAULT_TIMEOUT);
}

#[test]
fn building_the_apple_namer_touches_nothing() {
    // The counters are this thread's: the helper is neither looked for nor
    // started by building, only by asking.
    let lookups = tally::get(&tally::LOOKUPS);
    let spawns = tally::get(&tally::SPAWNS);
    let namer = build(None, NameContext::FirstPage, DEFAULT_TIMEOUT, false)
        .unwrap()
        .unwrap();
    assert_eq!(namer.label(), "apple");
    assert_eq!(tally::get(&tally::LOOKUPS), lookups);
    assert_eq!(tally::get(&tally::SPAWNS), spawns);
    // Asking does both (the counters do count).
    let dir = Scratch::new("apple-touch");
    let path = script(
        &dir,
        "helper",
        r#"cat >/dev/null
printf '{"title":"Fine","context":1,"tokens":1,"cut":false}\n'"#,
    );
    let asked =
        crate::namegen::NameModel::apple(Box::new(bridge_over(path, Duration::from_secs(20))));
    assert_eq!(title(asked.suggest(LETTER)).as_deref(), Ok("Fine"));
    assert_eq!(tally::get(&tally::LOOKUPS), lookups + 1);
    assert_eq!(tally::get(&tally::SPAWNS), spawns + 1);
}

// ---- doctor ------------------------------------------------------------------------------------------------------

fn doctor_text(bridge: &dyn Bridge) -> String {
    let mut out = Vec::new();
    report(bridge, &mut out);
    String::from_utf8(out).unwrap()
}

#[test]
fn doctor_says_whether_the_model_is_available_and_why_not() {
    struct Fixed(Availability);
    impl Bridge for Fixed {
        fn check(&self) -> Availability {
            self.0.clone()
        }
        fn name(&self, _: &Request<'_>, _: Option<&AtomicBool>) -> Result<Answer, BridgeError> {
            Err(BridgeError::Failed)
        }
    }
    let up = doctor_text(&Fixed(Availability::Available {
        context_tokens: 8192,
    }));
    assert!(
        up.contains("status: available (context window 8192 tokens)"),
        "{up}"
    );
    assert!(!up.contains("unavailable"), "{up}");
    let down = doctor_text(&Fixed(Availability::Unavailable(
        Unavailable::AppleIntelligenceNotEnabled,
    )));
    assert!(
        down.contains("status: unavailable: Apple Intelligence is turned off"),
        "{down}"
    );
    assert!(down.contains("default name"), "{down}");
    assert!(down.contains("--name-model none"), "{down}");
    let missing = doctor_text(&Fixed(Availability::Unavailable(Unavailable::Missing(
        PathBuf::from("/opt/scand/scand-apple-name"),
    ))));
    assert!(
        missing.contains("not installed beside scand (/opt/scand/scand-apple-name is missing)"),
        "{missing}"
    );
}

// ---- the helper's answers --------------------------------------------------------------------------------------

#[test]
fn the_check_answer_is_read() {
    assert_eq!(
        parse_check(&json!({"status": "available", "context": 8192})),
        Availability::Available {
            context_tokens: 8192
        }
    );
    // Available but no window: the service is out of reach.
    for answer in [
        json!({"status": "available", "context": 0}),
        json!({"status": "available"}),
    ] {
        assert_eq!(
            parse_check(&answer),
            Availability::Unavailable(Unavailable::ServiceUnreachable)
        );
    }
    for (code, expected) in [
        ("deviceNotEligible", Unavailable::DeviceNotEligible),
        (
            "appleIntelligenceNotEnabled",
            Unavailable::AppleIntelligenceNotEnabled,
        ),
        ("modelNotReady", Unavailable::ModelNotReady),
        ("serviceUnreachable", Unavailable::ServiceUnreachable),
        ("brandNew", Unavailable::Unknown),
    ] {
        assert_eq!(
            parse_check(&json!({"status": "unavailable", "reason": code})),
            Availability::Unavailable(expected)
        );
    }
    // Whatever the helper sends as a reason, none of it is kept or shown.
    let odd = parse_check(&json!({"status": "unavailable", "reason": "a b/c\nSECRET words"}));
    assert_eq!(odd, Availability::Unavailable(Unavailable::Unknown));
    let Availability::Unavailable(why) = odd else {
        unreachable!()
    };
    assert!(!why.to_string().contains("SECRET"), "{why}");
    assert!(!format!("{why:?}").contains("SECRET"));
    assert_eq!(
        parse_check(&json!({"status": 5})),
        Availability::Unavailable(Unavailable::Unknown)
    );
}

#[test]
fn the_name_answer_is_read() {
    let t = Duration::from_secs(15);
    assert_eq!(
        parse_name(
            &json!({"title": "Acme", "context": 8192, "tokens": 700, "cut": true}),
            t
        ),
        Ok(Answer {
            title: "Acme".to_owned(),
            context_tokens: 8192,
            prompt_tokens: 700,
            cut: true,
            kept: None,
        })
    );
    for (kind, expected) in [
        ("refused", BridgeError::Refused),
        ("language", BridgeError::Language),
        ("context", BridgeError::Context),
        ("rate_limited", BridgeError::RateLimited),
        ("timeout", BridgeError::Timeout(t)),
        ("failed", BridgeError::Failed),
    ] {
        assert_eq!(parse_name(&json!({ "error": kind }), t), Err(expected));
    }
    assert_eq!(
        parse_name(
            &json!({"error": "unavailable", "reason": "modelNotReady"}),
            t
        ),
        Err(BridgeError::Unavailable(Unavailable::ModelNotReady))
    );
    for odd in [
        json!({"error": "SECRET something new"}),
        json!({"title": 5}),
        json!({}),
    ] {
        let outcome = parse_name(&odd, t);
        assert_eq!(outcome, Err(BridgeError::Protocol(Fault::NoTitle)), "{odd}");
        assert!(!outcome.unwrap_err().to_string().contains("SECRET"));
    }
}

#[test]
fn what_users_see_holds_no_page_text() {
    let errors = [
        BridgeError::Refused,
        BridgeError::Language,
        BridgeError::Context,
        BridgeError::RateLimited,
        BridgeError::Timeout(Duration::from_secs(30)),
        BridgeError::Stopped,
        BridgeError::Failed,
        BridgeError::Protocol(Fault::TooLarge),
        BridgeError::Unavailable(Unavailable::NotBuilt(NotBuilt::Skipped)),
        BridgeError::Unavailable(Unavailable::CannotStart(std::io::ErrorKind::NotFound)),
    ];
    for error in errors {
        assert!(!error.to_string().is_empty());
    }
    assert_eq!(
        BridgeError::Timeout(Duration::from_secs(30)).to_string(),
        "timed out after 30 s"
    );
}

// ---- the process bridge over scripted helpers ------------------------------------------------------------------

/// An executable shell script in `dir`.
fn script(dir: &Scratch, name: &str, body: &str) -> PathBuf {
    let path = dir.path(name);
    fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

fn bridge_over(path: PathBuf, timeout: Duration) -> ProcessBridge {
    ProcessBridge::with_program(path, timeout)
}

const REQUEST: Request<'static> = Request {
    image: None,
    instructions: "Name it.",
    head: "<page-text>\n",
    text: "Acme Bank monthly statement of your savings account",
    tail: "\n</page-text>\n",
    budget: 4096,
    deadline: None,
};

#[test]
fn the_process_bridge_sends_one_json_object_and_reads_one_json_line() {
    let dir = Scratch::new("apple-ok");
    // The helper echoes the text field back as the title, so the request's
    // JSON is seen to have arrived intact.
    let path = script(
        &dir,
        "helper",
        r#"
case "$1" in
  check) printf '{"status":"available","context":8192}\n' ;;
  name)
    body=$(cat)
    case "$body" in
      *'"budget":4096'*'"text":"Acme Bank monthly statement of your savings account"'*) printf '{"title":"Seen it","context":8192,"tokens":12,"cut":false}\n' ;;
      *) printf '{"error":"failed"}\n' ;;
    esac ;;
esac"#,
    );
    let bridge = bridge_over(path, Duration::from_secs(20));
    assert_eq!(
        bridge.check(),
        Availability::Available {
            context_tokens: 8192
        }
    );
    let got = bridge.name(&REQUEST, None).unwrap();
    assert_eq!(got.title, "Seen it");
    assert_eq!(got.prompt_tokens, 12);
    assert!(!got.cut);
}

#[test]
fn the_process_bridge_maps_the_helpers_errors() {
    let dir = Scratch::new("apple-errors");
    for (kind, expected) in [
        (r#"{"error":"refused"}"#, BridgeError::Refused),
        (r#"{"error":"language"}"#, BridgeError::Language),
        (r#"{"error":"context"}"#, BridgeError::Context),
        (
            r#"{"error":"unavailable","reason":"appleIntelligenceNotEnabled"}"#,
            BridgeError::Unavailable(Unavailable::AppleIntelligenceNotEnabled),
        ),
    ] {
        let path = script(
            &dir,
            "helper",
            &format!("cat >/dev/null\nprintf '%s\\n' '{kind}'"),
        );
        let bridge = bridge_over(path, Duration::from_secs(20));
        assert_eq!(bridge.name(&REQUEST, None), Err(expected));
    }
}

#[test]
fn a_helper_that_gives_garbage_or_nothing_is_a_failure_not_a_title() {
    let dir = Scratch::new("apple-garbage");
    for (body, fault) in [
        ("cat >/dev/null\necho 'not json at all'", Fault::NotJson),
        ("cat >/dev/null", Fault::NotJson),
        ("cat >/dev/null\necho '[1,2]'", Fault::NotJson),
        ("cat >/dev/null\nexit 3", Fault::ExitStatus),
    ] {
        let path = script(&dir, "helper", body);
        let bridge = bridge_over(path, Duration::from_secs(20));
        assert_eq!(
            bridge.name(&REQUEST, None),
            Err(BridgeError::Protocol(fault)),
            "{body}"
        );
        assert_eq!(
            bridge.check(),
            Availability::Unavailable(Unavailable::Helper(fault)),
            "{body}"
        );
    }
}

#[test]
fn an_answer_over_the_cap_is_refused_as_too_large_even_when_it_is_valid_json() {
    let dir = Scratch::new("apple-large");
    // A valid answer whose title alone is twice the cap.
    let size = MAX_OUTPUT * 2;
    let path = script(
        &dir,
        "helper",
        &format!(
            "cat >/dev/null\nprintf '{{\"title\":\"'\nhead -c {size} /dev/zero | tr '\\000' x\nprintf '\",\"context\":1,\"tokens\":1,\"cut\":false}}\\n'"
        ),
    );
    // The same script under the cap is a title: the JSON is valid.
    let small = script(
        &dir,
        "small",
        "cat >/dev/null\nprintf '{\"title\":\"'\nhead -c 100 /dev/zero | tr '\\000' x\nprintf '\",\"context\":1,\"tokens\":1,\"cut\":false}\\n'",
    );
    assert_eq!(
        bridge_over(small, Duration::from_secs(20))
            .name(&REQUEST, None)
            .map(|a| a.title.len()),
        Ok(100)
    );
    assert_eq!(
        bridge_over(path, Duration::from_secs(20)).name(&REQUEST, None),
        Err(BridgeError::Protocol(Fault::TooLarge))
    );
}

#[test]
fn a_helper_that_exits_non_zero_has_failed_even_with_a_valid_answer() {
    let dir = Scratch::new("apple-status");
    let path = script(
        &dir,
        "helper",
        "cat >/dev/null\nprintf '{\"title\":\"Looks fine\",\"context\":1,\"tokens\":1,\"cut\":false}\\n'\nexit 1",
    );
    assert_eq!(
        bridge_over(path, Duration::from_secs(20)).name(&REQUEST, None),
        Err(BridgeError::Protocol(Fault::ExitStatus))
    );
}

/// Whether the process `pid` is gone, within 5 s (a killed descendant is
/// reaped by launchd once its parent is gone).
fn gone(pid: i32) -> bool {
    let until = Instant::now() + Duration::from_secs(5);
    while Instant::now() < until {
        if test_kill_process(Pid::from_raw(pid).unwrap()).is_err() {
            return true;
        }
        thread::sleep(Duration::from_millis(10));
    }
    false
}

/// A helper that writes its own pid and a sleeping child's to `pids`, then
/// hangs.
fn hanging(dir: &Scratch) -> (PathBuf, PathBuf) {
    let pids = dir.path("pids");
    let path = script(
        dir,
        "helper",
        &format!(
            "cat >/dev/null\nsleep 30 &\necho \"$$ $!\" > '{}.tmp'\nmv '{0}.tmp' '{0}'\nsleep 30",
            pids.display()
        ),
    );
    (path, pids)
}

/// The two pids the hanging helper wrote, once it has written them.
fn read_pids(pids: &Path) -> (i32, i32) {
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(text) = fs::read_to_string(pids) {
            let mut numbers = text.split_whitespace().map(|n| n.parse::<i32>().unwrap());
            return (numbers.next().unwrap(), numbers.next().unwrap());
        }
        assert!(Instant::now() < until, "the helper never started");
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_helper_that_does_not_answer_in_time_is_killed_with_its_descendants() {
    let dir = Scratch::new("apple-hang");
    let (path, pids) = hanging(&dir);
    let bridge = bridge_over(path, Duration::from_millis(1500));
    let began = Instant::now();
    assert_eq!(
        bridge.name(&REQUEST, None),
        Err(BridgeError::Timeout(Duration::from_millis(1500)))
    );
    // The deadline, and at most the one reap budget after it.
    assert!(
        began.elapsed() < Duration::from_millis(1500) + super::REAP_BUDGET + Duration::from_secs(1),
        "{:?}",
        began.elapsed()
    );
    let (helper, child) = read_pids(&pids);
    assert!(gone(helper), "the helper {helper} is still running");
    assert!(gone(child), "its child {child} is still running");
}

#[test]
fn a_raised_stop_flag_ends_the_wait_and_kills_the_helper() {
    let dir = Scratch::new("apple-stop");
    let (path, pids) = hanging(&dir);
    let bridge = bridge_over(path, Duration::from_secs(60));
    let stop = Arc::new(AtomicBool::new(false));
    let raiser = {
        let stop = Arc::clone(&stop);
        let pids = pids.clone();
        thread::spawn(move || {
            read_pids(&pids);
            stop.store(true, Ordering::SeqCst);
        })
    };
    let began = Instant::now();
    assert_eq!(
        bridge.name(&REQUEST, Some(&stop)),
        Err(BridgeError::Stopped)
    );
    assert!(
        began.elapsed() < Duration::from_secs(10),
        "{:?}",
        began.elapsed()
    );
    raiser.join().unwrap();
    let (helper, child) = read_pids(&pids);
    assert!(gone(helper), "the helper {helper} is still running");
    assert!(gone(child), "its child {child} is still running");
    // A namer turns the stop into its own category, which is no outage.
    let namer = crate::namegen::NameModel::apple(Box::new(bridge));
    assert_eq!(
        namer.suggest_until(&[LETTER.to_owned()], Some(&stop)),
        Err(Failure::Stopped)
    );
}

#[test]
fn a_late_start_starts_nothing() {
    let dir = Scratch::new("apple-late");
    let marker = dir.path("ran");
    let path = script(&dir, "helper", &format!("touch '{}'", marker.display()));
    let spawns = tally::get(&tally::SPAWNS);
    assert_eq!(
        bridge_over(path, Duration::ZERO).name(&REQUEST, None),
        Err(BridgeError::Timeout(Duration::ZERO))
    );
    assert_eq!(tally::get(&tally::SPAWNS), spawns);
    thread::sleep(Duration::from_millis(200));
    assert!(!marker.exists());
}

#[test]
fn a_helper_that_cannot_be_started_is_unavailable() {
    let dir = Scratch::new("apple-missing");
    let bridge = bridge_over(dir.path("no-such-helper"), Duration::from_secs(5));
    assert_eq!(
        bridge.name(&REQUEST, None),
        Err(BridgeError::Unavailable(Unavailable::CannotStart(
            std::io::ErrorKind::NotFound
        )))
    );
    assert_eq!(
        bridge.check(),
        Availability::Unavailable(Unavailable::CannotStart(std::io::ErrorKind::NotFound))
    );
}

#[test]
fn the_helper_gets_its_text_on_stdin_a_minimal_environment_and_the_root_directory() {
    let dir = Scratch::new("apple-env");
    let seen = dir.path("seen");
    // The helper fails if the text is among its arguments or environment,
    // and writes down its environment's names and its directory.
    let path = script(
        &dir,
        "helper",
        &format!(
            r#"cat >/dev/null
env | sed 's/=.*//' | sort > '{seen}.env'
pwd > '{seen}.pwd'
printf '%s' "$PATH" > '{seen}.path'
case "$*$(env)" in
  *Acme*) printf '{{"error":"failed"}}\n' ;;
  *) printf '{{"title":"Fine","context":1,"tokens":1,"cut":false}}\n' ;;
esac"#,
            seen = seen.display()
        ),
    );
    let bridge = bridge_over(path, Duration::from_secs(20));
    assert_eq!(bridge.name(&REQUEST, None).unwrap().title, "Fine");
    let names = fs::read_to_string(dir.path("seen.env")).unwrap();
    for name in names.lines() {
        // The shell adds PWD, SHLVL and `_` of its own.
        assert!(
            name == "PATH"
                || ENVIRONMENT.contains(&name)
                || ["PWD", "SHLVL", "_", "OLDPWD"].contains(&name),
            "{name} reached the helper"
        );
    }
    assert_eq!(
        fs::read_to_string(dir.path("seen.pwd")).unwrap().trim(),
        "/"
    );
    assert_eq!(
        fs::read_to_string(dir.path("seen.path")).unwrap(),
        super::PATH
    );
}

#[test]
fn no_descriptor_but_the_three_pipes_reaches_the_helper() {
    let dir = Scratch::new("apple-fds");
    // A descriptor of this process that is not close-on-exec, as a library
    // might leave one, open for appending to a file of its own.
    let marker = dir.path("leaked");
    let file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&marker)
        .unwrap();
    let leaked = rustix::io::dup(&file).unwrap();
    let number = std::os::fd::AsRawFd::as_raw_fd(&leaked);
    assert!(
        !rustix::io::fcntl_getfd(&leaked)
            .unwrap()
            .contains(rustix::io::FdFlags::CLOEXEC)
    );
    // The helper writes through that number, and the file tells whether it
    // reached the descriptor. Whether the number is merely open in the
    // helper says nothing: `/bin/sh` keeps its script open on a descriptor of
    // its own, 10, which is the number `dup` gives here whenever the tests
    // running at the same time hold every lower one.
    let path = script(
        &dir,
        "helper",
        &format!(
            r#"cat >/dev/null
( printf 'inherited\n' >&{number} ) >/dev/null 2>&1
printf '{{"title":"Done","context":1,"tokens":1,"cut":false}}\n'"#
        ),
    );
    let bridge = bridge_over(path.clone(), Duration::from_secs(20));
    assert_eq!(bridge.name(&REQUEST, None).unwrap().title, "Done");
    assert_eq!(fs::read_to_string(&marker).unwrap(), "");
    // The script does write through such a descriptor when it is inherited.
    let plain = std::process::Command::new(&path)
        .arg("name")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert!(plain.status.success(), "{plain:?}");
    assert_eq!(fs::read_to_string(&marker).unwrap(), "inherited\n");
    drop(leaked);
}

// ---- the lookup beside the executable ----------------------------------------------------------------------------

#[test]
fn the_helper_is_used_only_from_a_safe_file_in_a_safe_directory() {
    let scratch = Scratch::new("apple-lookup");
    let dir = scratch.path("bin");
    fs::create_dir(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
    let helper = dir.join(HELPER_NAME);
    // Missing: the reason says where it was looked for, or how this scand
    // was built without one.
    match locate(&dir) {
        Err(Unavailable::Missing(path)) => assert_eq!(path, helper),
        Err(Unavailable::NotBuilt(_)) => assert_ne!(super::BUILD, "built"),
        other => panic!("{other:?}"),
    }
    fs::write(
        &helper,
        "#!/bin/sh\ncat >/dev/null\nprintf '{\"title\":\"From beside\",\"context\":1,\"tokens\":1,\"cut\":false}\\n'\n",
    )
    .unwrap();
    let unsafe_ = |why| Err(Unavailable::Unsafe(helper.clone(), why));
    for (mode, expected) in [
        (0o644, unsafe_(Unsafe::NotExecutable)),
        (0o775, unsafe_(Unsafe::FileWritable)),
        (0o757, unsafe_(Unsafe::FileWritable)),
        (0o755, Ok(helper.clone())),
        (0o700, Ok(helper.clone())),
    ] {
        fs::set_permissions(&helper, fs::Permissions::from_mode(mode)).unwrap();
        assert_eq!(locate(&dir), expected, "{mode:o}");
    }
    // A directory that others may write is refused.
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o777)).unwrap();
    assert_eq!(locate(&dir), unsafe_(Unsafe::DirWritable));
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
    // A link is not a file, wherever it points.
    let real = scratch.path("real-helper");
    fs::rename(&helper, &real).unwrap();
    std::os::unix::fs::symlink(&real, &helper).unwrap();
    assert_eq!(locate(&dir), unsafe_(Unsafe::NotAFile));
    fs::remove_file(&helper).unwrap();
    fs::rename(&real, &helper).unwrap();
    // A directory in its place is not a file either.
    // The good one runs by its absolute path, through the same bridge
    // `scand` uses for the directory of its executable.
    let bridge = ProcessBridge::in_dir(dir.clone(), Duration::from_secs(20));
    assert_eq!(bridge.name(&REQUEST, None).unwrap().title, "From beside");
    let refused = ProcessBridge::in_dir(scratch.path("nowhere"), Duration::from_secs(20));
    assert!(matches!(
        refused.name(&REQUEST, None),
        Err(BridgeError::Unavailable(
            Unavailable::Missing(_) | Unavailable::NotBuilt(_)
        ))
    ));
}
