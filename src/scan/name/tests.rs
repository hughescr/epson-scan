use std::cell::Cell;

use chrono::{DateTime, FixedOffset, Local, TimeZone, Utc};

use super::{
    INCOMPLETE_SUFFIX, MAX_FILE_NAME_BYTES, MAX_NAME_BYTES, NameError, NameSuggester, NoSuggestion,
    base_name, date_of, description_budget, fit_description, local_now, pdf_file_name,
    suggested_description, title_of, validate_name,
};
use crate::spool::NameSource;

fn at(
    offset_hours: i32,
    y: i32,
    mo: u32,
    d: u32,
    h: u32,
    mi: u32,
    s: u32,
) -> DateTime<FixedOffset> {
    FixedOffset::east_opt(offset_hours * 3600)
        .unwrap()
        .with_ymd_and_hms(y, mo, d, h, mi, s)
        .unwrap()
}

#[test]
fn a_described_document_is_dated_scan_of_the_description() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    assert_eq!(
        base_name(NameSource::Model, "Acme Bank Statement", when),
        "2026-12-06 Scan of Acme Bank Statement"
    );
    assert_eq!(
        pdf_file_name(
            &base_name(NameSource::Model, "Acme Bank Statement", when),
            false
        ),
        "2026-12-06 Scan of Acme Bank Statement.pdf"
    );
}

#[test]
fn a_document_without_a_description_is_dated_scan() {
    let when = at(-8, 2026, 1, 2, 3, 4, 5);
    let base = base_name(NameSource::Default, "Scan", when);
    assert_eq!(base, "2026-01-02 Scan");
    assert_eq!(pdf_file_name(&base, false), "2026-01-02 Scan.pdf");
    assert!(validate_name(&base).is_ok());
}

#[test]
fn a_given_name_is_used_as_given_without_a_date() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    assert_eq!(base_name(NameSource::Explicit, "My name", when), "My name");
    assert_eq!(
        pdf_file_name(&base_name(NameSource::Explicit, "My name", when), true),
        "My name (incomplete).pdf"
    );
}

#[test]
fn the_date_is_the_calendar_day_of_the_scan_time_in_its_own_offset() {
    // 22:30 UTC is still the 6th in Los Angeles and already the 7th in Tokyo.
    let utc = Utc.with_ymd_and_hms(2026, 12, 6, 22, 30, 12).unwrap();
    let la = utc.with_timezone(&FixedOffset::west_opt(8 * 3600).unwrap());
    let tokyo = utc.with_timezone(&FixedOffset::east_opt(9 * 3600).unwrap());
    assert_eq!(date_of(la), "2026-12-06");
    assert_eq!(date_of(tokyo), "2026-12-07");
    assert_eq!(date_of(utc.fixed_offset()), "2026-12-06");
    assert_eq!(
        base_name(NameSource::Default, "Scan", tokyo),
        "2026-12-07 Scan"
    );
}

#[test]
fn a_scan_just_before_midnight_keeps_its_day_whenever_it_is_processed() {
    // The scan time is what the name uses, not the clock at processing: a
    // scan at 23:59:58 is the 6th, however late the job is finished.
    let scanned = at(-8, 2026, 12, 6, 23, 59, 58);
    assert_eq!(
        base_name(NameSource::Model, "Letter", scanned),
        "2026-12-06 Scan of Letter"
    );
    let after = at(-8, 2026, 12, 7, 0, 0, 3);
    assert_eq!(
        base_name(NameSource::Model, "Letter", after),
        "2026-12-07 Scan of Letter"
    );
}

#[test]
fn the_title_is_the_description_alone() {
    assert_eq!(title_of(NameSource::Model, "Acme Bank"), "Acme Bank");
    assert_eq!(title_of(NameSource::Default, "Scan"), "Scan");
    assert_eq!(title_of(NameSource::Explicit, "My name"), "My name");
}

#[test]
fn a_short_description_is_not_changed() {
    assert_eq!(fit_description("Acme Bank", 50), "Acme Bank");
    assert_eq!(fit_description("12345", 5), "12345");
}

#[test]
fn a_long_description_is_cut_at_a_word_boundary() {
    assert_eq!(fit_description("one two three four", 13), "one two three");
    assert_eq!(fit_description("one two three four", 12), "one two");
    assert_eq!(fit_description("one two three four", 8), "one two");
    assert_eq!(fit_description("one two three four", 7), "one two");
    assert_eq!(fit_description("one two three four", 6), "one");
    // A dot left at the cut goes too.
    assert_eq!(fit_description("Mr. Smith's tax return", 14), "Mr. Smith's");
}

#[test]
fn a_single_word_over_the_budget_is_cut_at_a_character() {
    assert_eq!(fit_description("abcdefghij", 4), "abcd");
    // Never in the middle of a multi-byte character.
    assert_eq!(
        fit_description("\u{e9}\u{e9}\u{e9}\u{e9}", 5),
        "\u{e9}\u{e9}"
    );
    assert_eq!(fit_description("\u{e9}", 1), "");
}

#[test]
fn the_longest_file_name_fits_with_the_incomplete_suffix_and_the_highest_number() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    // Four-byte characters in words, so that the cut is on a word boundary
    // and the limit is in bytes, not characters.
    let long = vec!["\u{1f4c4}\u{1f4c4}\u{1f4c4}"; 40].join(" ");
    assert!(long.len() > description_budget());
    let base = base_name(NameSource::Model, &long, when);
    assert!(base.starts_with("2026-12-06 Scan of "), "{base}");
    let file = pdf_file_name(&base, true);
    let numbered = format!("{}-9999.pdf", file.strip_suffix(".pdf").unwrap());
    assert!(numbered.len() <= MAX_FILE_NAME_BYTES, "{}", numbered.len());
    // And not shorter than it needs to be: another word would not have fit.
    assert!(
        numbered.len() + " \u{1f4c4}\u{1f4c4}\u{1f4c4}".len() > MAX_FILE_NAME_BYTES,
        "{}",
        numbered.len()
    );
    assert!(
        base.ends_with('\u{1f4c4}'),
        "ends on a whole word: {base:?}"
    );
}

#[test]
fn the_date_and_scan_of_are_never_shortened() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    // One endless word: it is cut, the prefix stays.
    let base = base_name(NameSource::Model, &"x".repeat(1000), when);
    assert!(base.starts_with("2026-12-06 Scan of x"));
    assert_eq!(base.len(), 19 + description_budget());
    let file = format!(
        "{}-9999.pdf",
        pdf_file_name(&base, true).strip_suffix(".pdf").unwrap()
    );
    assert_eq!(file.len(), MAX_FILE_NAME_BYTES);
}

#[test]
fn a_description_that_shortens_to_nothing_is_dated_scan() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    assert_eq!(base_name(NameSource::Model, "", when), "2026-12-06 Scan");
}

#[test]
fn the_longest_given_name_plus_every_suffix_fits_too() {
    let longest = pdf_file_name(&"a".repeat(MAX_NAME_BYTES), true);
    assert!(
        longest.len() + "-9999".len() <= MAX_FILE_NAME_BYTES,
        "{}",
        longest.len()
    );
}

#[test]
fn local_now_is_in_the_system_time_zone() {
    let before = Local::now().offset().local_minus_utc();
    let now = local_now();
    let after = Local::now().offset().local_minus_utc();
    let offset = now.offset().local_minus_utc();
    assert!(offset == before || offset == after, "{offset} vs {before}");
}

#[test]
fn an_incomplete_document_is_named_with_the_suffix() {
    assert_eq!(INCOMPLETE_SUFFIX, " (incomplete)");
    assert_eq!(
        pdf_file_name("2026-12-06 Scan", false),
        "2026-12-06 Scan.pdf"
    );
    assert_eq!(
        pdf_file_name("2026-12-06 Scan", true),
        "2026-12-06 Scan (incomplete).pdf"
    );
    assert_eq!(pdf_file_name("Tax 2026", true), "Tax 2026 (incomplete).pdf");
}

#[test]
fn good_names_are_accepted_unchanged() {
    for name in [
        "Tax 2026",
        "Caf\u{e9} receipt",
        "2026-12-06 Bank \u{2013} Statement",
        "a",
        "name with (parens) and, commas",
        "dot.inside",
        "back\\slash",
    ] {
        assert_eq!(validate_name(name).as_deref(), Ok(name), "{name:?}");
    }
}

#[test]
fn surrounding_spaces_and_one_pdf_extension_are_dropped() {
    assert_eq!(validate_name("  Tax 2026  ").unwrap(), "Tax 2026");
    assert_eq!(validate_name("Tax 2026.pdf").unwrap(), "Tax 2026");
    assert_eq!(validate_name("Tax 2026.PDF").unwrap(), "Tax 2026");
    assert_eq!(validate_name("Tax.pdf.pdf").unwrap(), "Tax.pdf");
    assert_eq!(validate_name("Tax .pdf").unwrap(), "Tax");
}

#[test]
fn illegal_names_are_rejected() {
    assert_eq!(validate_name(""), Err(NameError::Empty));
    assert_eq!(validate_name("   "), Err(NameError::Empty));
    assert_eq!(validate_name(".pdf"), Err(NameError::Empty));
    assert_eq!(validate_name("a/b"), Err(NameError::Separator('/')));
    assert_eq!(validate_name("/etc/passwd"), Err(NameError::Separator('/')));
    assert_eq!(validate_name("../x"), Err(NameError::Separator('/')));
    assert_eq!(validate_name("12:30"), Err(NameError::Separator(':')));
    assert_eq!(validate_name("a\nb"), Err(NameError::Control));
    assert_eq!(validate_name("a\tb"), Err(NameError::Control));
    assert_eq!(validate_name("a\0b"), Err(NameError::Control));
    assert_eq!(validate_name("a\u{85}b"), Err(NameError::Control));
    assert_eq!(validate_name(".hidden"), Err(NameError::LeadingDot));
    assert_eq!(validate_name(".."), Err(NameError::LeadingDot));
    assert_eq!(validate_name("."), Err(NameError::LeadingDot));
}

#[test]
fn the_length_limit_counts_bytes() {
    assert!(validate_name(&"a".repeat(MAX_NAME_BYTES)).is_ok());
    assert_eq!(
        validate_name(&"a".repeat(MAX_NAME_BYTES + 1)),
        Err(NameError::TooLong)
    );
    // 100 two-byte characters are exactly the limit; 101 are over it.
    assert!(validate_name(&"\u{e9}".repeat(100)).is_ok());
    assert_eq!(
        validate_name(&"\u{e9}".repeat(101)),
        Err(NameError::TooLong)
    );
}

struct Fixed(Option<&'static str>);

impl NameSuggester for Fixed {
    fn suggest(&self, _first_page_text: &str) -> Option<String> {
        self.0.map(str::to_owned)
    }
}

#[test]
fn the_default_suggester_suggests_nothing() {
    assert_eq!(NoSuggestion.suggest("any text at all"), None);
}

#[test]
fn a_valid_suggestion_is_the_description_and_gets_the_first_page_text() {
    struct Echo;
    impl NameSuggester for Echo {
        fn suggest(&self, first_page_text: &str) -> Option<String> {
            Some(format!("About {first_page_text}"))
        }
    }
    let asked = Cell::new(0);
    let text = || {
        asked.set(asked.get() + 1);
        "taxes".to_owned()
    };
    assert_eq!(
        suggested_description(&Echo, &text).as_deref(),
        Some("About taxes")
    );
    assert_eq!(asked.get(), 1);
}

#[test]
fn no_usable_suggestion_gives_no_description() {
    for suggester in [
        Fixed(None),
        Fixed(Some("a/b")),
        Fixed(Some("")),
        Fixed(Some(".hidden")),
    ] {
        assert_eq!(suggested_description(&suggester, &String::new), None);
    }
    assert_eq!(suggested_description(&NoSuggestion, &String::new), None);
}
