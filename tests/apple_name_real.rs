//! The real Apple on-device model naming made-up documents, through the real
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
        let name = namer
            .suggest(text)
            .unwrap_or_else(|why| panic!("{what}: no name ({})", namer.explain(why)));
        let took = clock.elapsed();
        eprintln!("{what}: {name} ({:.2} s)", took.as_secs_f64());
        assert!(took < Duration::from_secs(15), "{what}: {took:?}");
        let title = name.as_str();
        assert!(!title.trim().is_empty(), "{what}");
        assert!(!name.contains(['/', ':', '<', '>']), "{what}: {name}");
        assert!(!name.chars().any(char::is_control), "{what}: {name}");
        assert!(!name.to_lowercase().ends_with(".pdf"), "{what}: {name}");
        assert!(title.chars().count() <= 80, "{what}: {name}");
    }
    assert_eq!(namer.named(), 3);
}
