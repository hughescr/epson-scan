use std::cell::Cell;

use chrono::{DateTime, FixedOffset, Local, TimeZone, Utc};

use super::{
    INCOMPLETE_SUFFIX, MAX_NAME_BYTES, NameError, NameSuggester, NoSuggestion, choose_name,
    default_name, local_now, pdf_file_name, validate_name,
};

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
fn the_default_name_is_scan_date_and_dotted_time() {
    assert_eq!(
        default_name(at(-8, 2026, 12, 6, 14, 30, 12)),
        "Scan 2026-12-06 14.30.12"
    );
    assert_eq!(
        default_name(at(0, 2026, 1, 2, 3, 4, 5)),
        "Scan 2026-01-02 03.04.05",
        "every field is zero padded"
    );
}

#[test]
fn the_default_name_shows_the_wall_clock_of_the_offset_not_utc() {
    let utc = Utc.with_ymd_and_hms(2026, 12, 6, 22, 30, 12).unwrap();
    let la = utc.with_timezone(&FixedOffset::west_opt(8 * 3600).unwrap());
    let tokyo = utc.with_timezone(&FixedOffset::east_opt(9 * 3600).unwrap());
    assert_eq!(default_name(la), "Scan 2026-12-06 14.30.12");
    assert_eq!(
        default_name(tokyo),
        "Scan 2026-12-07 07.30.12",
        "local time crosses midnight"
    );
    assert_eq!(default_name(utc.fixed_offset()), "Scan 2026-12-06 22.30.12");
}

#[test]
fn the_default_name_has_no_character_a_file_name_may_not_hold() {
    let name = default_name(at(-8, 2026, 12, 6, 14, 30, 12));
    assert!(validate_name(&name).is_ok());
    assert!(!name.contains([':', '/']));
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
        pdf_file_name("Scan 2026-12-06 14.30.12", false),
        "Scan 2026-12-06 14.30.12.pdf"
    );
    assert_eq!(
        pdf_file_name("Scan 2026-12-06 14.30.12", true),
        "Scan 2026-12-06 14.30.12 (incomplete).pdf"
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
    // The longest name plus every suffix still fits a 255 byte file name.
    let longest = pdf_file_name(&"a".repeat(MAX_NAME_BYTES), true);
    assert!(longest.len() + " (9999)".len() <= 255, "{}", longest.len());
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
fn an_explicit_name_wins_and_the_page_text_is_not_even_asked_for() {
    let asked = Cell::new(0);
    let text = || {
        asked.set(asked.get() + 1);
        "page text".to_owned()
    };
    let name = choose_name(
        Some("My name"),
        &Fixed(Some("Suggested")),
        &text,
        at(0, 2026, 12, 6, 14, 30, 12),
    );
    assert_eq!(name, "My name");
    assert_eq!(asked.get(), 0);
}

#[test]
fn without_a_name_the_suggestion_is_used_and_gets_the_first_page_text() {
    struct Echo;
    impl NameSuggester for Echo {
        fn suggest(&self, first_page_text: &str) -> Option<String> {
            Some(format!("About {first_page_text}"))
        }
    }
    let name = choose_name(
        None,
        &Echo,
        &|| "taxes".to_owned(),
        at(0, 2026, 12, 6, 14, 30, 12),
    );
    assert_eq!(name, "About taxes");
}

#[test]
fn no_name_and_no_usable_suggestion_gives_the_default() {
    let started = at(-8, 2026, 12, 6, 14, 30, 12);
    for suggester in [
        Fixed(None),
        Fixed(Some("a/b")),
        Fixed(Some("")),
        Fixed(Some(".hidden")),
    ] {
        assert_eq!(
            choose_name(None, &suggester, &String::new, started),
            "Scan 2026-12-06 14.30.12"
        );
    }
    assert_eq!(
        choose_name(None, &NoSuggestion, &String::new, started),
        "Scan 2026-12-06 14.30.12"
    );
}
