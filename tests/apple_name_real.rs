//! The real Apple model on this Mac naming made-up documents, through the real
//! helper beside the built `scand`.
//!
//! Ignored by default (`cargo test --test apple_name_real -- --ignored`): it
//! needs a Mac with Apple Intelligence on and the model downloaded, and a
//! process the model service answers (not a sandbox). It skips only when the
//! system says Apple Intelligence cannot be used on this Mac (not eligible,
//! turned off, or its model not ready). A helper that is missing, not built,
//! refused by the lookup's checks, unable to start, or that does not speak
//! the protocol, and a model service that does not answer, all fail it.
//!
//! The texts are invented (the kind of page `tools/synth` draws), so a name
//! the model writes may be printed.

use std::path::Path;
use std::time::{Duration, Instant};

use scand::namegen::apple::{self, Availability, Bridge, ProcessBridge, Unavailable};
use scand::namegen::{self, NameModel};
use scand::scan::name;
use scand::spool::{NameSource, RecordedName};

const TEXTS: [(&str, &str); 3] = [
    (
        "Electric bill",
        "SUNLINE ELECTRIC COOPERATIVE\nMonthly statement of electric service\n\
         Service address: 14 Alder Lane, Fernhollow\nAmount due by December 20: $118.42\n\
         Usage this month: 612 kWh. Thank you for being a member of the cooperative.",
    ),
    (
        "Bank statement",
        "HARBOR LANTERN SAVINGS BANK\nStatement of your savings account\n\
         Statement period November 1 to November 30\nOpening balance 2,310.55\n\
         Interest paid 1.92\nClosing balance 2,312.47\nPage 1 of 2",
    ),
    (
        "Tax notice",
        "Department of the Treasury\nInternal Revenue Service\nNotice CP2000\n\
         Notice date March 17, 2025\nWe're proposing changes to your 2022 Form 1040.\n\
         The income and payments reported do not match what we received from payers.",
    ),
];

#[test]
#[ignore = "needs Apple Intelligence and a process the model service answers"]
fn the_apple_model_names_made_up_documents() {
    // The helper the build placed beside `scand`, found by the same lookup
    // `scand` makes beside its own executable.
    let dir = Path::new(env!("CARGO_BIN_EXE_scand"))
        .parent()
        .expect("scand's directory")
        .canonicalize()
        .expect("scand's directory exists");
    let helper = apple::locate(&dir).unwrap_or_else(|why| panic!("no usable helper: {why}"));
    eprintln!("helper: {}", helper.display());
    let bridge = ProcessBridge::in_dir(dir.clone(), namegen::APPLE_TIMEOUT);
    match bridge.check() {
        Availability::Available { context_tokens } => {
            assert!(context_tokens > 0);
        }
        Availability::Unavailable(
            why @ (Unavailable::DeviceNotEligible
            | Unavailable::AppleIntelligenceNotEnabled
            | Unavailable::ModelNotReady),
        ) => {
            eprintln!("skipped: Apple Intelligence is unavailable on this machine: {why}");
            return;
        }
        Availability::Unavailable(why) => panic!("the model cannot be reached: {why}"),
    }
    let namer = NameModel::apple(Box::new(ProcessBridge::in_dir(dir, namegen::APPLE_TIMEOUT)));
    assert_eq!(namer.label(), "apple");
    for (what, text) in TEXTS {
        let clock = Instant::now();
        let got = namer
            .suggest(text)
            .unwrap_or_else(|why| panic!("{what}: no name ({})", namer.explain(why)));
        let took = clock.elapsed();
        let file = described(&got);
        eprintln!("{what}: {file} ({:.2} s)", took.as_secs_f64());
        assert!(took < Duration::from_secs(15), "{what}: {took:?}");
        // Each page prints its issuer at the top: a source, if there is
        // room for it beside the title, is from the page.
        if let Some(source) = got.source.as_deref() {
            assert!(
                text.to_lowercase().contains(&source.to_lowercase()),
                "{what}: {source}"
            );
        }
        for part in [Some(got.title.as_str()), got.source.as_deref()]
            .into_iter()
            .flatten()
        {
            assert!(!part.trim().is_empty(), "{what}");
            assert!(!part.contains(['/', ':', '<', '>']), "{what}: {part}");
            assert!(!part.chars().any(char::is_control), "{what}: {part}");
            assert!(!part.to_lowercase().ends_with(".pdf"), "{what}: {part}");
        }
        assert!(
            description(&got).chars().count() <= limit(&got),
            "{what}: {file}"
        );
        assert!(
            file.chars().count() <= name::MAX_DESCRIBED_CHARS,
            "{what}: {file}"
        );
    }
    assert_eq!(namer.named(), 3);
}

/// The file name a document named `got` on 2026-12-10 gets, with no
/// suffix.
fn described(got: &namegen::Named) -> String {
    let recorded = RecordedName {
        base: got.title.clone(),
        source: NameSource::Model,
        document_source: got.source.clone(),
    };
    let when = chrono::FixedOffset::east_opt(0)
        .and_then(|utc| chrono::TimeZone::with_ymd_and_hms(&utc, 2026, 12, 10, 12, 0, 0).single())
        .expect("a time");
    name::file_name(&recorded, when, false, 0)
}

/// The most characters of the description of a document named `got`: 45,
/// or 60 for a generic title, whose source matters more.
fn limit(got: &namegen::Named) -> usize {
    if namegen::title::is_generic(&got.title) {
        name::DESCRIPTION_GENERIC
    } else {
        name::DESCRIPTION_SOFT
    }
}

/// The description of a document named `got`: `<Source> - <Title>`, or the
/// title.
fn description(got: &namegen::Named) -> String {
    match &got.source {
        Some(source) => format!("{source}{}{}", name::SEPARATOR, got.title),
        None => got.title.clone(),
    }
}

/// A made-up 6-page letter (both sides of 3 sheets) with a large subject
/// heading and a long source, of about 280, 290, 510, 165, 350 and 340
/// words: the shape of letter whose titles the model wrote too long.
fn six_page_letter() -> Vec<String> {
    let filler = "Please read this letter carefully and keep it with your important records. \
                  The enclosed pages explain the details, the choices available to you, and the \
                  dates that apply. If your contact information has changed, please update it \
                  so that future notices reach you promptly. ";
    let words = |n: usize| -> String {
        filler
            .split_whitespace()
            .cycle()
            .take(n)
            .collect::<Vec<_>>()
            .chunks(12)
            .map(|line| line.join(" "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let first = format!(
        "STATE DEPARTMENT OF LABOR, UNEMPLOYMENT INSURANCE DIVISION, CLAIMS CENTER\n\
         PO Box 2210\nCapital City, ST 00000\nDecember 1, 2026\nJORDAN A SAMPLE\n\
         1427 W ELMWOOD AVE APT 2\nRIVERTON, ST 00000-1234\n\
         NOTICE OF MONETARY BENEFIT DETERMINATION AND WEEKLY BENEFIT AMOUNT\n\
         Dear Jordan Sample,\nThis determination shows the wages reported for you during your \
         base period and the weekly benefit amount you may receive.\n{}\nSincerely,\n\
         Claims Center\nPage 1 of 6",
        words(230)
    );
    let mut pages = vec![first];
    for (number, count) in [(2, 290), (3, 510), (4, 165), (5, 350), (6, 340)] {
        pages.push(format!(
            "Department of Labor | Claim review\n{}\nPage {number} of 6",
            words(count)
        ));
    }
    pages
}

#[test]
#[ignore = "needs Apple Intelligence and a process the model service answers"]
fn the_apple_model_names_a_six_page_letter_from_its_first_page() {
    let dir = Path::new(env!("CARGO_BIN_EXE_scand"))
        .parent()
        .expect("scand's directory")
        .canonicalize()
        .expect("scand's directory exists");
    let bridge = ProcessBridge::in_dir(dir.clone(), namegen::APPLE_TIMEOUT);
    if let Availability::Unavailable(
        why @ (Unavailable::DeviceNotEligible
        | Unavailable::AppleIntelligenceNotEnabled
        | Unavailable::ModelNotReady),
    ) = bridge.check()
    {
        eprintln!("skipped: Apple Intelligence is unavailable on this machine: {why}");
        return;
    }
    let namer = NameModel::apple(Box::new(bridge));
    let pages = six_page_letter();
    let clock = Instant::now();
    let got = namer
        .suggest_until(&pages, None)
        .unwrap_or_else(|why| panic!("six-page letter: no name ({})", namer.explain(why)));
    let took = clock.elapsed();
    let sent = namer.sent().expect("a request was made");
    let file = described(&got);
    eprintln!(
        "six-page letter: {file} ({:.2} s; {sent})",
        took.as_secs_f64()
    );
    assert!(took < Duration::from_secs(15), "{took:?}");
    assert!(description(&got).chars().count() <= limit(&got), "{file}");
    assert!(file.chars().count() <= name::MAX_DESCRIBED_CHARS, "{file}");
    assert!(!got.title.contains(['/', ':', '<', '>']), "{file}");
    assert_eq!(sent.of, 6);
}

/// A made-up hospital letter with a three-line subject heading and a long
/// source: the model's first title for it, its heading, is over the 45
/// characters of a description alone.
const LONG_HEADING_LETTER: &str = "St. Brendan Regional Medical Center Patient Financial Services\n\
PO Box 4410\nCapital City, ST 00000\nDecember 1, 2026\nJORDAN A SAMPLE\n\
1427 W ELMWOOD AVE APT 2\nRIVERTON, ST 00000-1234\n\
Notice of Eligibility for Financial Assistance Under Our\nCharity Care Policy and of Your Right \
to\nRequest a Review of the Amount You Owe\n\
Dear Jordan Sample,\nWe reviewed your application and you qualify for a discount on the \
bill for your recent visit. Please read this letter carefully and keep it with your important \
records. If you have questions, call the number at the top of this letter Monday through \
Friday. The enclosed pages explain the details, the choices available to you, and the dates \
that apply.\nSincerely,\nPatient Financial Services";

#[test]
#[ignore = "needs Apple Intelligence and a process the model service answers"]
fn the_apple_model_shortens_its_own_long_title() {
    let dir = Path::new(env!("CARGO_BIN_EXE_scand"))
        .parent()
        .expect("scand's directory")
        .canonicalize()
        .expect("scand's directory exists");
    let bridge = ProcessBridge::in_dir(dir.clone(), namegen::APPLE_TIMEOUT);
    if let Availability::Unavailable(
        why @ (Unavailable::DeviceNotEligible
        | Unavailable::AppleIntelligenceNotEnabled
        | Unavailable::ModelNotReady),
    ) = bridge.check()
    {
        eprintln!("skipped: Apple Intelligence is unavailable on this machine: {why}");
        return;
    }
    let namer = NameModel::apple(Box::new(bridge));
    let clock = Instant::now();
    let got = namer
        .suggest(LONG_HEADING_LETTER)
        .unwrap_or_else(|why| panic!("long heading: no name ({})", namer.explain(why)));
    let took = clock.elapsed();
    let sent = namer.sent().expect("a request was made");
    let file = described(&got);
    eprintln!("long heading: {file} ({:.2} s; {sent})", took.as_secs_f64());
    // The first title was too long, so the model was asked to shorten it;
    // whichever way that ended, the document is named within the limit,
    // the source only if it fits beside the title.
    let shortening = sent.shortening.expect("a shortening request was made");
    assert!(shortening.before > name::DESCRIPTION_SOFT, "{sent}");
    assert_eq!(shortening.after, got.title.chars().count());
    assert!(description(&got).chars().count() <= limit(&got), "{file}");
    assert!(!got.title.contains(['/', ':', '<', '>']), "{file}");
    // Two requests, each within the deadline.
    assert!(took < 2 * namegen::APPLE_TIMEOUT, "{took:?}");
}
