//! The identifier rule: form and notice identifiers labelled near the top
//! of the page may reach a title; no other digit can, however near the top.

use super::{digits_are_labels, identifiers};
use crate::namegen::request::prepare;
use crate::namegen::title::clean;
use crate::namegen::{Failure, Rule};

/// A made-up IRS notice: the notice and form identifiers are labelled, and
/// around them are an SSN, a phone number, a ZIP code, dates and a street
/// number.
const NOTICE: &str = "Department of the Treasury\nInternal Revenue Service\n\
Austin, TX 73301-0002\nNotice CP2000\nNotice date March 17, 2025\nTax year 2022\n\
Social Security number XXX-XX-4417\nTo contact us Phone 1-800-829-1040\n\
Renata K. Halvorsen\n4417 Larkspur Lane\nColumbus OH 43215-3340\n\
We're proposing changes to your 2022 Form 1040";

/// A made-up bank letter with an account number, a short account ending, a
/// card ending, a phone number and an SSN-like string at the very top, and
/// no form or notice label at all.
const BANK: &str = "Account 1234 5678 9012 ending 4417 card 5512\n\
Call 1-800-555-0199 or 555-0142 SSN 123-45-6789\nHarbor Lantern Savings Bank\n\
Statement of your savings account\nStatement period November 1 to 30";

/// The title as `clean` judges it for `page`, which is prepared first, as
/// the namer does.
fn judged(title: &str, page: &str) -> Result<String, Failure> {
    clean(title, &prepare(page).expect("enough words"))
}

#[test]
fn the_labelled_identifiers_of_the_top_region_are_found() {
    let page = prepare(NOTICE).unwrap();
    assert_eq!(identifiers(&page), ["CP2000", "1040"]);
    for (page, expected) in [
        ("Letter 5071C\nDate February 27, 2025", vec!["5071C"]),
        (
            "CORRECTED (if checked) OMB No. 1545-0112 Form 1099-INT (Rev. January 2024)",
            vec!["1099-INT"],
        ),
        ("Schedule K-1 (Form 1065) 2024", vec!["K-1", "1065"]),
        ("Copy B Form W-2 Wage and Tax Statement 2024", vec!["W-2"]),
        ("form 1098 Mortgage Interest Statement", vec!["1098"]),
        ("NOTICE CP14 Balance due", vec!["CP14"]),
        // Not a label: no keyword, a masked run, too many digits, a date.
        ("Account 4417 CP2000 W-2", vec![]),
        ("Form ####-####", vec![]),
        ("Form 12345", vec![]),
        ("Notice date 03/17/2025", vec![]),
        ("Formal reply 4417 Formation 12", vec![]),
    ] {
        assert_eq!(identifiers(page), expected, "{page:?}");
    }
}

#[test]
fn a_label_below_the_top_region_does_not_count() {
    let filler = "a line of ordinary words\n".repeat(super::TOP_LINES);
    let page = format!("{filler}Notice CP2000");
    assert!(identifiers(&page).is_empty());
    let long_line = format!("{} Notice CP2000", "word ".repeat(super::TOP_CHARS / 5));
    assert!(identifiers(&long_line).is_empty());
}

#[test]
fn form_and_notice_identifiers_reach_the_title() {
    for (title, page) in [
        ("Notice CP2000 from Internal Revenue Service", NOTICE),
        ("Notice CP2000 about Form 1040", NOTICE),
        ("Notice (CP2000) from IRS", NOTICE),
        (
            "Letter 5071C from Internal Revenue Service",
            "Internal Revenue Service\nLetter 5071C\nWe need to verify your identity",
        ),
        (
            "Form 1099-int from Lakeshore Credit Union",
            "Form 1099-INT Interest Income\nLakeshore Community Credit Union payer",
        ),
        (
            "Schedule K-1 from Fernhollow Orchards Partners LP",
            "Schedule K-1 (Form 1065) 2024\nFernhollow Orchards Partners LP partnership",
        ),
    ] {
        assert_eq!(judged(title, page).as_deref(), Ok(title), "{title}");
    }
}

#[test]
fn no_account_ssn_phone_or_other_number_from_the_top_can_reach_a_title() {
    for title in [
        // Pieces of the account number, the endings, the SSN, the phones.
        "Statement 1234 from Harbor Lantern",
        "Account ending 4417",
        "Card 5512 statement",
        "Statement 9012",
        "SSN 6789 statement",
        "Call 0199 Harbor Lantern",
        "555-0142 Harbor Lantern",
        "Account 1234 5678 9012",
        "Account 123-45-6789",
        "Statement for November 30",
        "Statement 1 of 2",
        "Harbor Lantern 2024",
    ] {
        assert!(
            matches!(judged(title, BANK), Err(Failure::RejectedTitle(_))),
            "{title} reached a title"
        );
    }
    // On the notice, only the labelled identifiers pass: the SSN ending, the
    // street number, the year, the ZIP and the phone do not.
    for title in [
        "Notice CP2000 for 4417",
        "Notice CP2000 for tax year 2022",
        "Notice 4417 Larkspur Lane",
        "Notice CP2000 Austin 73301",
        "Notice CP2000 call 1040 1-800",
        "Notice CP2000 1040",
    ] {
        assert!(
            matches!(judged(title, NOTICE), Err(Failure::RejectedTitle(_))),
            "{title} reached a title"
        );
    }
    // The bank page itself labels nothing.
    assert!(identifiers(&prepare(BANK).unwrap()).is_empty());
}

#[test]
fn a_page_that_labels_an_account_number_as_a_form_still_cannot_pass_a_long_one() {
    // `Form 1234 5678` labels `1234` only; the run of eight digits is
    // masked in the request and refused in a title.
    let page = "Form 1234 5678 9012 Harbor Lantern Savings Bank statement";
    let prepared = prepare(page).unwrap();
    assert!(identifiers(&prepared).is_empty(), "{prepared}");
    assert_eq!(
        judged("Form 1234 5678 from Harbor Lantern", page),
        Err(Failure::RejectedTitle(Rule::DigitRun))
    );
}

#[test]
fn every_digit_word_is_checked_and_two_identifiers_cannot_make_a_long_number() {
    let allowed = vec!["1098".to_owned(), "1099-INT".to_owned()];
    assert!(digits_are_labels("Form 1098 from Cardinal Ridge", &allowed));
    assert!(digits_are_labels("No digits at all", &allowed));
    assert!(!digits_are_labels("Form 1098 and 1097", &allowed));
    assert!(!digits_are_labels("Form 1098\u{0663}", &allowed));
    // Each word passes alone, but together they are a run of 8 digits.
    let page = "Form 1098 Form 1099 statements of the year";
    assert_eq!(
        judged("Form 1098 1099 from Lender", page),
        Err(Failure::RejectedTitle(Rule::DigitRun))
    );
}
