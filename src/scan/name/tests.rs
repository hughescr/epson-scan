use std::cell::Cell;

use chrono::{DateTime, FixedOffset, Local, TimeZone, Utc};

use super::{
    DESCRIPTION_CHARS, DESCRIPTION_GENERIC, DESCRIPTION_SOFT, DESCRIPTION_TARGET,
    INCOMPLETE_SUFFIX, MAX_DESCRIBED_CHARS, MAX_FILE_NAME_BYTES, MAX_NAME_BYTES, NameError,
    NameSuggester, NoSuggestion, SEPARATOR, SourceFit, base_name, date_of, description_room,
    file_name, fit, fit_description, fit_for, generic_room, local_now, pdf_file_name, soft_room,
    suffix, suggested_description, title_of, validate_name,
};
use crate::spool::{NameSource, RecordedName};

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

fn named(source: NameSource, base: &str) -> RecordedName {
    RecordedName {
        base: base.to_owned(),
        source,
        document_source: None,
    }
}

fn model(title: &str, document_source: Option<&str>) -> RecordedName {
    RecordedName {
        base: title.to_owned(),
        source: NameSource::Model,
        document_source: document_source.map(str::to_owned),
    }
}

#[test]
fn a_described_document_is_the_date_and_the_description() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    let name = model("Acme Bank Statement", None);
    assert_eq!(base_name(&name, when, ""), "2026-12-06 Acme Bank Statement");
    assert_eq!(
        file_name(&name, when, false, 0),
        "2026-12-06 Acme Bank Statement.pdf"
    );
}

#[test]
fn a_source_goes_before_the_title_after_a_hyphen() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    let name = model("Savings Statement", Some("Acme Bank"));
    assert_eq!(SEPARATOR, " - ");
    assert_eq!(
        file_name(&name, when, false, 0),
        "2026-12-06 Acme Bank - Savings Statement.pdf"
    );
    assert_eq!(
        file_name(&name, when, true, 0),
        "2026-12-06 Acme Bank - Savings Statement (incomplete).pdf"
    );
    // The PDF's title has both, without the date.
    assert_eq!(title_of(&name), "Acme Bank - Savings Statement");
    // Numbers are allowed in either part.
    let name = model("Form 1095-C 2025", Some("7-Eleven Store 3392"));
    assert_eq!(
        file_name(&name, when, false, 0),
        "2026-12-06 7-Eleven Store 3392 - Form 1095-C 2025.pdf"
    );
}

#[test]
fn a_document_without_a_description_is_dated_scan() {
    let when = at(-8, 2026, 1, 2, 3, 4, 5);
    let base = base_name(&named(NameSource::Default, "Scan"), when, "");
    assert_eq!(base, "2026-01-02 Scan");
    assert_eq!(pdf_file_name(&base, false), "2026-01-02 Scan.pdf");
    assert!(validate_name(&base).is_ok());
    assert_eq!(
        file_name(&named(NameSource::Default, "Scan"), when, true, 2),
        "2026-01-02 Scan (incomplete)-2.pdf"
    );
}

#[test]
fn a_given_name_is_used_as_given_without_a_date() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    let name = named(NameSource::Explicit, "My name");
    assert_eq!(base_name(&name, when, ""), "My name");
    assert_eq!(file_name(&name, when, true, 0), "My name (incomplete).pdf");
    // Its number goes after it, as the publish step numbers any name.
    assert_eq!(file_name(&name, when, false, 1), "My name-1.pdf");
    assert_eq!(
        file_name(&name, when, true, 12),
        "My name (incomplete)-12.pdf"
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
        base_name(&named(NameSource::Default, "Scan"), tokyo, ""),
        "2026-12-07 Scan"
    );
}

#[test]
fn a_scan_just_before_midnight_keeps_its_day_whenever_it_is_processed() {
    // The scan time is what the name uses, not the clock at processing: a
    // scan at 23:59:58 is the 6th, however late the job is finished.
    let scanned = at(-8, 2026, 12, 6, 23, 59, 58);
    assert_eq!(
        base_name(&model("Letter", None), scanned, ""),
        "2026-12-06 Letter"
    );
    let after = at(-8, 2026, 12, 7, 0, 0, 3);
    assert_eq!(
        base_name(&model("Letter", None), after, ""),
        "2026-12-07 Letter"
    );
}

#[test]
fn the_title_is_the_description_alone() {
    assert_eq!(title_of(&model("Acme Bank", None)), "Acme Bank");
    assert_eq!(title_of(&named(NameSource::Default, "Scan")), "Scan");
    assert_eq!(title_of(&named(NameSource::Explicit, "My name")), "My name");
}

#[test]
fn one_budget_holds_the_whole_described_name() {
    // `YYYY-MM-DD ` and `.pdf` around the description.
    assert_eq!(MAX_DESCRIBED_CHARS, 95);
    assert_eq!(DESCRIPTION_CHARS, MAX_DESCRIBED_CHARS - 11 - 4);
    assert_eq!(DESCRIPTION_CHARS, 80);
    assert_eq!(crate::namegen::title::MAX_CHARS, DESCRIPTION_CHARS);
    assert_eq!(suffix(false, 0), "");
    assert_eq!(suffix(true, 0), " (incomplete)");
    assert_eq!(suffix(false, 2), "-2");
    assert_eq!(suffix(true, 12), " (incomplete)-12");
}

/// A title of 50 characters and a source of 27: 80 with the separator, the
/// budget exactly.
const TITLE_50: &str = "Notice of Annual Meeting of Members and Proxy Form";
const SOURCE_27: &str = "Willow Bend Homeowners Assn";

#[test]
fn a_name_exactly_at_the_budget_is_kept_whole() {
    assert_eq!(TITLE_50.chars().count(), 50);
    assert_eq!(SOURCE_27.chars().count(), 27);
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    let name = model(TITLE_50, Some(SOURCE_27));
    let file = file_name(&name, when, false, 0);
    assert_eq!(file, format!("2026-12-06 {SOURCE_27} - {TITLE_50}.pdf"));
    assert_eq!(file.chars().count(), MAX_DESCRIBED_CHARS);
    assert_eq!(fit_for(&name, "").source, SourceFit::Kept(27));
}

#[test]
fn a_number_takes_its_room_from_the_source_first() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    let name = model(TITLE_50, Some(SOURCE_27));
    // One digit: the source keeps its leading words that fit.
    let file = file_name(&name, when, false, 2);
    assert_eq!(
        file,
        format!("2026-12-06 Willow Bend Homeowners - {TITLE_50}-2.pdf")
    );
    assert!(file.chars().count() <= MAX_DESCRIBED_CHARS);
    assert_eq!(fit_for(&name, "-2").source, SourceFit::Shortened(27, 22));
    // Two digits: the same here, within the budget.
    let file = file_name(&name, when, false, 12);
    assert_eq!(
        file,
        format!("2026-12-06 Willow Bend Homeowners - {TITLE_50}-12.pdf")
    );
    assert!(file.chars().count() <= MAX_DESCRIBED_CHARS);
    // The incomplete suffix and a number: less again.
    let file = file_name(&name, when, true, 12);
    assert_eq!(
        file,
        format!("2026-12-06 Willow Bend - {TITLE_50} (incomplete)-12.pdf")
    );
    assert!(file.chars().count() <= MAX_DESCRIBED_CHARS);
    // Every number the publish step may try.
    for n in [0, 1, 9, 10, 99, 100, 999, 1000, 9999] {
        for incomplete in [false, true] {
            let file = file_name(&name, when, incomplete, n);
            assert!(file.chars().count() <= MAX_DESCRIBED_CHARS, "{file}");
            assert!(file.contains(TITLE_50), "the title is kept whole: {file}");
        }
    }
}

#[test]
fn then_the_title_gives_up_its_tail_and_the_source_goes() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    // A title of 80 characters: no room for a source, and a suffix cuts it
    // at a word boundary, without a dangling word.
    let title = "Notice of Proposed Rate Increase for Water and Sewer Service and Public Hearings";
    assert_eq!(title.chars().count(), 80);
    let name = model(title, Some(SOURCE_27));
    let file = file_name(&name, when, false, 0);
    assert_eq!(file, format!("2026-12-06 {title}.pdf"));
    assert_eq!(file.chars().count(), MAX_DESCRIBED_CHARS);
    assert_eq!(fit_for(&name, "").source, SourceFit::Dropped(27));
    let file = file_name(&name, when, false, 2);
    assert_eq!(
        file,
        "2026-12-06 Notice of Proposed Rate Increase for Water and Sewer Service and \
         Public-2.pdf"
    );
    assert!(file.chars().count() <= MAX_DESCRIBED_CHARS);
    // The incomplete suffix leaves 67: the cut would end on `and` (64),
    // which goes too.
    let file = file_name(&name, when, true, 0);
    assert_eq!(
        file,
        "2026-12-06 Notice of Proposed Rate Increase for Water and Sewer Service \
         (incomplete).pdf"
    );
    let fitted = fit_for(&name, INCOMPLETE_SUFFIX);
    assert_eq!(fitted.title_before, 80);
    assert_eq!(fitted.title_after, 60);
}

#[test]
fn a_source_with_too_little_room_is_dropped_with_its_separator() {
    let title = "Notice of Nonrenewal of Your Personal Automobile Insurance Pol";
    assert_eq!(title.chars().count(), 62);
    // 80 - 62 - 3 leaves 15: the leading words fit.
    let fitted = fit(
        Some("Pinnacle Crest Property and Casualty Insurance Company"),
        title,
        80,
        255,
    );
    assert_eq!(fitted.text, format!("Pinnacle Crest - {title}"));
    assert_eq!(fitted.source, SourceFit::Shortened(54, 14));
    // Leaves 7: not even the first word; dropped.
    let title = format!("{title} and More");
    let fitted = fit(
        Some("Pinnacle Crest Property and Casualty Insurance Company"),
        &title,
        80,
        255,
    );
    assert_eq!(fitted.text, title);
    assert_eq!(fitted.source, SourceFit::Dropped(54));
    // A remnant that names no one is no better.
    let fitted = fit(
        Some("Department of Motor Vehicles, Driver Services"),
        "Notice of Intent to Suspend Driving Privileges for Lack of Insurance",
        80,
        255,
    );
    assert_eq!(fitted.source, SourceFit::Dropped(45));
    assert!(!fitted.text.contains(SEPARATOR));
}

#[test]
fn the_fit_is_logged_as_counts() {
    let kept = fit(Some("Acme Bank"), "Savings Statement", 80, 255);
    assert_eq!(
        kept.to_string(),
        "source: kept, 9 characters; title: 17 characters"
    );
    let none = fit(None, "Savings Statement", 80, 255);
    assert_eq!(none.to_string(), "source: none; title: 17 characters");
    let cut = fit(Some("Acme Bank"), "Savings Statement of Account", 20, 255);
    assert_eq!(
        cut.to_string(),
        "source: dropped, 9 characters; title: cut, 28 to 17 characters"
    );
    // `Debug` too: counts only.
    assert!(!format!("{kept:?}").contains("Acme"));
}

#[test]
fn a_name_within_the_characters_still_keeps_to_the_bytes() {
    // 50 four-byte characters (200 bytes, a valid title) and a source of 20
    // more: 73 characters, but 283 bytes.
    let title = "\u{1f4c4}".repeat(50);
    let source = "\u{1f4c4}".repeat(20);
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    let name = model(&title, Some(&source));
    for (incomplete, n) in [(false, 0), (true, 9999)] {
        let file = file_name(&name, when, incomplete, n);
        assert!(file.len() <= MAX_FILE_NAME_BYTES, "{}", file.len());
        assert!(file.contains(&title));
        assert!(!file.contains(SEPARATOR));
    }
}

#[test]
fn the_source_gives_way_to_the_bytes_as_to_the_characters() {
    // A title of 20 three-byte characters (60 bytes) and a source of three
    // words of 6 (18 bytes each): 43 characters and 125 bytes in all.
    let title = "\u{6771}".repeat(20);
    let word = "\u{4eac}".repeat(6);
    let source = format!("{word} {word} {word}");
    // Room enough for everything.
    let fitted = fit(Some(&source), &title, 80, 125);
    assert_eq!(fitted.source, SourceFit::Kept(20));
    // 10 bytes fewer: the source keeps its first two words (37 bytes).
    let fitted = fit(Some(&source), &title, 80, 115);
    assert_eq!(fitted.source, SourceFit::Shortened(20, 13));
    assert_eq!(fitted.text, format!("{word} {word} - {title}"));
    assert!(fitted.text.len() <= 115);
    // Too few for two words: dropped; the title stays whole.
    let fitted = fit(Some(&source), &title, 80, 90);
    assert_eq!(fitted.source, SourceFit::Dropped(20));
    assert_eq!(fitted.text, title);
    // A title over the bytes alone is cut to them, at a character here.
    let fitted = fit(Some(&source), &title, 80, 31);
    assert_eq!(fitted.source, SourceFit::Dropped(20));
    assert_eq!(fitted.text, "\u{6771}".repeat(10));
    assert_eq!(fitted.title_after, 10);
}

#[test]
fn an_incomplete_documents_description_has_less_room() {
    assert_eq!(description_room(false), DESCRIPTION_CHARS);
    assert_eq!(
        description_room(true),
        DESCRIPTION_CHARS - INCOMPLETE_SUFFIX.len()
    );
    assert_eq!(description_room(true), 67);
}

// The target is under the namer's limit, which is under the file name's
// room with or without a suffix.
const _: () = assert!(DESCRIPTION_TARGET < DESCRIPTION_SOFT);
const _: () = assert!(DESCRIPTION_SOFT < DESCRIPTION_CHARS - INCOMPLETE_SUFFIX.len());
// A generic title's longer room is within an incomplete document's room
// with the largest number, so the file name never shortens its source.
const _: () = assert!(DESCRIPTION_SOFT < DESCRIPTION_GENERIC);
const _: () =
    assert!(DESCRIPTION_GENERIC + "-9999".len() <= DESCRIPTION_CHARS - INCOMPLETE_SUFFIX.len());

#[test]
fn the_namer_aims_short_within_the_file_names_room() {
    assert_eq!(DESCRIPTION_TARGET, 30);
    assert_eq!(DESCRIPTION_SOFT, 45);
    assert_eq!(DESCRIPTION_GENERIC, 60);
    // Both rooms of a file name are more than the soft room; a smaller one
    // is the limit.
    assert_eq!(soft_room(description_room(false)), DESCRIPTION_SOFT);
    assert_eq!(soft_room(description_room(true)), DESCRIPTION_SOFT);
    assert_eq!(soft_room(20), 20);
    assert_eq!(generic_room(description_room(false)), DESCRIPTION_GENERIC);
    assert_eq!(generic_room(description_room(true)), DESCRIPTION_GENERIC);
    assert_eq!(generic_room(50), 50);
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
fn the_date_is_never_shortened() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    // One endless word: it is cut, the prefix stays.
    let name = model(&"x".repeat(1000), None);
    let file = file_name(&name, when, true, 9999);
    assert!(file.starts_with("2026-12-06 x"), "{file}");
    assert_eq!(file.chars().count(), MAX_DESCRIBED_CHARS);
    assert!(file.ends_with("x (incomplete)-9999.pdf"), "{file}");
}

#[test]
fn a_description_that_shortens_to_nothing_is_dated_scan() {
    let when = at(-8, 2026, 12, 6, 14, 30, 12);
    assert_eq!(base_name(&model("", None), when, ""), "2026-12-06 Scan");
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
