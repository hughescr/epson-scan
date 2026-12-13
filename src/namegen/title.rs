//! The answer: a title and a source, each cleaned for use in a file name.
//! The answer is untrusted.
//!
//! A reader model answers one JSON object `{"title":"...","source":"..."}`
//! ([`parse`]): one surrounding code fence is tolerated (the tiebreak
//! answer's own rule, `unfence` in
//! [`tiebreak::answer`](crate::tiebreak::answer)); prose before or after the
//! object, a second object, a missing title, another key, and a value that
//! is not a string (or `null` for the source) make the answer invalid.
//! Apple's model answers two lines of plain text, `Title: ...` and `Source:
//! ...` ([`parse_lines`]). [`clean`] then turns the title into a file name
//! part or refuses it, and [`clean_source`] does the same for the source,
//! which is never a reason to refuse the name: a source that cannot be used
//! is no source.

use serde_json::Value;

use super::{Failure, source};
use crate::scan::name::{MAX_NAME_BYTES, fit_description, validate_name};
use crate::tiebreak::answer::unfence;

/// The longest reply that is looked at, in bytes; a longer one is invalid.
pub const MAX_REPLY: usize = 8 * 1024;

/// The longest title, in characters, after cleaning: the description's
/// share of the file name ([`crate::scan::name::DESCRIPTION_CHARS`], 80), so
/// that a title that fits can always be the whole description.
pub const MAX_CHARS: usize = crate::scan::name::DESCRIPTION_CHARS;

/// The title and the source (`None`: not given) of a reader model's reply,
/// as written: untrusted, not yet cleaned.
///
/// # Errors
/// [`Failure::InvalidAnswer`] for a reply that is not the one object asked
/// for.
pub fn parse(reply: &str) -> Result<(String, Option<String>), Failure> {
    if reply.len() > MAX_REPLY {
        return Err(Failure::InvalidAnswer);
    }
    let inner = unfence(reply).ok_or(Failure::InvalidAnswer)?;
    let Ok(Value::Object(object)) = serde_json::from_str::<Value>(inner) else {
        return Err(Failure::InvalidAnswer);
    };
    if object.keys().any(|key| key != "title" && key != "source") {
        return Err(Failure::InvalidAnswer);
    }
    let title = match object.get("title") {
        Some(Value::String(title)) => title.clone(),
        _ => return Err(Failure::InvalidAnswer),
    };
    let source = match object.get("source") {
        None | Some(Value::Null) => None,
        Some(Value::String(source)) => Some(source.clone()),
        Some(_) => return Err(Failure::InvalidAnswer),
    };
    Ok((title, source))
}

/// The title and the source (`None`: not given) of Apple's plain-text
/// answer, as written: untrusted, not yet cleaned.
///
/// The answer is asked for as two lines, `Title: ...` and `Source: ...`.
/// Blank lines, a `-` or `*` list mark and `**` around a line or a label are
/// ignored. A line labelled `Title:` (or a title label of another language,
/// [`TITLE_LABELS`]) is the title, one labelled `Source:`, `Sender:` or
/// `From:` (or [`SOURCE_LABELS`]) the source, in any case. A label with
/// nothing after it gives its value to the next line if that line has no
/// label (`Title:` on a line of its own, the title below it); otherwise the
/// value is absent. Without labels the first line is the title and the
/// second the source; when no label is known but every line (two or more)
/// opens with one word and a colon, that word is taken for a label of
/// another language and left out. Any other line is ignored.
#[must_use]
pub fn parse_lines(answer: &str) -> (String, Option<String>) {
    let lines: Vec<&str> = answer
        .lines()
        .map(|line| {
            line.trim()
                .trim_start_matches(['-', '*', ' '])
                .trim_end_matches(['*', ' '])
        })
        .filter(|line| !line.is_empty())
        .collect();
    let known = lines.iter().any(|line| labelled(line).is_some());
    let unknown_labels =
        !known && lines.len() >= 2 && lines.iter().all(|line| one_word_label(line).is_some());
    let mut title: Option<&str> = None;
    let mut source: Option<&str> = None;
    let mut plain = Vec::new();
    let mut waiting: Option<Label> = None;
    for line in lines {
        if let Some((label, rest)) = labelled(line) {
            waiting = None;
            if rest.is_empty() {
                waiting = Some(label);
            } else {
                match label {
                    Label::Title => title.get_or_insert(rest),
                    Label::Source => source.get_or_insert(rest),
                };
            }
            continue;
        }
        let line = if unknown_labels {
            one_word_label(line).unwrap_or(line)
        } else {
            line
        };
        match waiting.take() {
            Some(Label::Title) if title.is_none() => title = Some(line),
            Some(Label::Source) if source.is_none() => source = Some(line),
            _ => plain.push(line),
        }
    }
    let mut plain = plain.into_iter();
    let title = title.or_else(|| plain.next()).unwrap_or_default();
    let source = source.or_else(|| plain.next());
    (title.to_owned(), source.map(str::to_owned))
}

/// Which answer a line's label names.
#[derive(Clone, Copy)]
enum Label {
    Title,
    Source,
}

/// The labels of the title line, in lower case: English and a few other
/// languages the model answered in.
pub const TITLE_LABELS: [&str; 8] = [
    "title", "titre", "titel", "título", "titulo", "titolo", "tytuł", "titlu",
];

/// The labels of the source line, in lower case: English and a few other
/// languages.
pub const SOURCE_LABELS: [&str; 14] = [
    "source",
    "sender",
    "from",
    "quelle",
    "absender",
    "fuente",
    "fonte",
    "origine",
    "origen",
    "remitente",
    "mittente",
    "expéditeur",
    "expediteur",
    "afzender",
];

/// The label of `line` and what follows it, trimmed: `label:` at its start
/// (any case, `**` around the label allowed) for a label of [`TITLE_LABELS`]
/// or [`SOURCE_LABELS`].
fn labelled(line: &str) -> Option<(Label, &str)> {
    let (head, rest) = line.split_once(':')?;
    let head = head.trim().trim_matches('*').trim().to_lowercase();
    let rest = rest.trim().trim_start_matches('*').trim();
    if TITLE_LABELS.contains(&head.as_str()) {
        Some((Label::Title, rest))
    } else if SOURCE_LABELS.contains(&head.as_str()) {
        Some((Label::Source, rest))
    } else {
        None
    }
}

/// What follows one word of letters and a colon at the start of `line`,
/// trimmed, if anything does.
fn one_word_label(line: &str) -> Option<&str> {
    let (head, rest) = line.split_once(':')?;
    let head = head.trim().trim_matches('*').trim();
    let rest = rest.trim().trim_start_matches('*').trim();
    (!head.is_empty() && head.chars().all(char::is_alphabetic) && !rest.is_empty()).then_some(rest)
}

/// `raw`, a model's title, as the title part of a file name.
///
/// Control characters are dropped (a line break or tab becomes a space), as
/// are zero-width characters and every Unicode bidirectional control
/// (U+061C, U+200E, U+200F, U+202A to U+202E, U+2066 to U+2069); `/` and
/// `:`, and the characters that look like them (fullwidth, small and other
/// look-alike slashes and colons), become `-`; `&amp;` becomes `&` (the page
/// text is sent with `<` and `>` escaped, and the model may echo an escape);
/// white space is collapsed to single spaces; one pair of double quotes
/// around the whole title is removed; leading dots and spaces and trailing
/// dots and spaces are stripped, as is one trailing file extension (`.pdf`,
/// `.txt`, ...); one pair of angle brackets around the whole title, or
/// around the whole issuer after its last ` from `, is removed when what it
/// holds has a capital letter (a name the model wrapped in brackets; a
/// placeholder or a tag is lower case and stays, to be refused). An opening
/// that describes the scan rather than the document ([`LEAD_INS`]: `Scan
/// of`, `Copy of`, `Scanned`, ...) is removed, letter case aside; a title
/// that is nothing else ([`SCAN_WORDS`]: `Scan`, `Scanned document`, ...) is
/// refused ([`Rule::ScanOnly`]). These steps are repeated until they change
/// nothing (`Acme.pdf.pdf` loses both extensions), so that a cleaned title
/// cleans to itself and [`validate_name`] keeps it as it is: a name recorded
/// in a job's manifest reads back unchanged. What is left must be non-empty,
/// hold no `<` or `>` (a placeholder copied, or markup), and pass
/// [`validate_name`], the validator of `--name`. Digits are allowed. A title
/// over [`MAX_CHARS`] characters or [`MAX_NAME_BYTES`] bytes is cut ([`cut`],
/// then [`fit_description`] to the bytes) rather than refused: length alone
/// never refuses a title.
///
/// # Errors
/// [`Failure::EmptyTitle`] for nothing left, [`Failure::RejectedTitle`] with
/// the [`Rule`] for the other refusals.
pub fn clean(raw: &str) -> Result<String, Failure> {
    clean_long(raw, None, MAX_CHARS).map(|cleaned| cleaned.title)
}

/// A title that [`clean_long`] accepted.
#[derive(Clone, PartialEq, Eq)]
pub struct Cleaned {
    /// The title within the room in characters and within
    /// [`MAX_NAME_BYTES`]: as cleaned, or cut.
    pub title: String,
    /// The whole cleaned title, when it was over either limit and was cut
    /// to `title`.
    pub long: Option<String>,
    /// An opening that describes the scan ([`LEAD_INS`]) was removed.
    pub lead_in: bool,
}

/// Sizes only: both fields are document text.
impl std::fmt::Debug for Cleaned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cleaned")
            .field("title_chars", &self.title.chars().count())
            .field("long_chars", &self.long.as_ref().map(|l| l.chars().count()))
            .field("lead_in", &self.lead_in)
            .finish()
    }
}

/// As [`clean`] for a title of at most `room` characters (the description's
/// room in the file name, [`MAX_CHARS`] or less with a suffix) and
/// [`MAX_NAME_BYTES`] bytes, and for a title over either limit also the
/// whole cleaned title, so that a model can be asked to shorten it. With
/// `source`, the source the model named (cleaned), the title is left without
/// it where the model repeated it at its end or start ([`without_source`]).
/// Every rule is applied as [`clean`] applies it: a title that [`clean`]
/// refuses is refused here.
///
/// # Errors
/// As [`clean`].
pub fn clean_long(raw: &str, source: Option<&str>, room: usize) -> Result<Cleaned, Failure> {
    let (whole, lead_in) = title_text(raw, source)?;
    let over = !fits(&whole, room);
    let title = if over {
        // At a word boundary, in characters and then in bytes; cleaned again
        // (which only shortens), so that the cut cleans to itself. On the
        // cut: a placeholder copied at the end of a long title is cut off,
        // and the model may shorten the title without it.
        title_text(&fit_description(&cut(&whole, room), MAX_NAME_BYTES), None)?.0
    } else {
        whole.clone()
    };
    refuse_markup(&title)?;
    let title = check(&title)?;
    Ok(Cleaned {
        title,
        long: over.then_some(whole),
        lead_in,
    })
}

/// Whether `title` is within `room` characters and [`MAX_NAME_BYTES`] bytes.
fn fits(title: &str, room: usize) -> bool {
    title.len() <= MAX_NAME_BYTES && title.chars().count() <= room
}

/// As [`clean`], but a title over `room` characters or [`MAX_NAME_BYTES`]
/// bytes is refused ([`Rule::TooLong`]), not cut: for a model's own
/// shortening of a title, which must fit as it is.
///
/// # Errors
/// As [`clean`], and [`Rule::TooLong`] for any title over either limit.
pub fn clean_within(raw: &str, room: usize) -> Result<String, Failure> {
    let (whole, _) = title_text(raw, None)?;
    if !fits(&whole, room) {
        return Err(Failure::RejectedTitle(Rule::TooLong));
    }
    refuse_markup(&whole)?;
    check(&whole)
}

/// As [`clean_long`] without a source, for a model's shortening of a
/// title: a title over `room` characters or [`MAX_NAME_BYTES`] bytes is cut
/// at a word boundary ([`cut`]), not refused, and `<` or `>` anywhere in it
/// refuses it, also in the part the cut leaves out.
///
/// # Errors
/// As [`clean`], and [`Rule::Markup`] for angle brackets anywhere.
pub fn clean_shorter(raw: &str, room: usize) -> Result<Cleaned, Failure> {
    refuse_markup(&title_text(raw, None)?.0)?;
    clean_long(raw, None, room)
}

/// How many characters `raw` has once cleaned, before any length rule
/// (`None` when nothing is left).
#[must_use]
pub fn cleaned_chars(raw: &str) -> Option<usize> {
    title_text(raw, None)
        .ok()
        .map(|(whole, _)| whole.chars().count())
}

/// `raw` cleaned as a title before any length rule ([`normalise`]), without
/// an opening that describes the scan ([`after_lead_in`]) and without
/// `source` where the model repeated it ([`without_source`]); and whether an
/// opening was removed. Each removal is cleaned again, until nothing
/// changes (every step only shortens the text).
///
/// # Errors
/// As [`normalise`], and [`Rule::ScanOnly`] for a title that only
/// describes the scan.
fn title_text(raw: &str, source: Option<&str>) -> Result<(String, bool), Failure> {
    let mut text = normalise(raw)?;
    let mut lead_in = false;
    loop {
        if let Some(rest) = after_lead_in(&text) {
            lead_in = true;
            text = normalise(rest).map_err(|_| Failure::RejectedTitle(Rule::ScanOnly))?;
            continue;
        }
        if let Some(source) = source {
            let without = without_source(&text, source);
            if without != text {
                text = normalise(&without)?;
                continue;
            }
        }
        return Ok((text, lead_in));
    }
}

/// Openings that describe the scan or the file rather than the document,
/// in lower case: removed from the start of a title ([`after_lead_in`]).
pub const LEAD_INS: [&str; 17] = [
    "scanned document of",
    "scanned version of",
    "scanned image of",
    "scanned copy of",
    "scanned page of",
    "photograph of",
    "an image of",
    "picture of",
    "a scan of",
    "a copy of",
    "a photo of",
    "image of",
    "photo of",
    "scan of",
    "copy of",
    "pdf of",
    "scanned",
];

/// Words that name the scan or the file and nothing else, in lower case: a
/// title that is only one of them says nothing of the document
/// ([`Rule::ScanOnly`]), and one of them before a separator (`Scan - `,
/// `Image: `) is removed as an opening ([`after_lead_in`]).
pub const SCAN_WORDS: [&str; 14] = [
    "scanned document",
    "scanned image",
    "scanned copy",
    "scanned page",
    "scanned file",
    "document scan",
    "photograph",
    "picture",
    "scanned",
    "image",
    "photo",
    "copy",
    "scan",
    "pdf",
];

/// What follows an opening of `title` that describes the scan, letter case
/// aside: one of [`LEAD_INS`] followed by a space or the end, or one of
/// [`SCAN_WORDS`] followed by a separate `-` (a `:` once cleaned) or the
/// end, with the separator and spaces after it; the longest opening wins.
/// An empty result means that the title was only the opening. `None` when
/// the title opens otherwise (`Scan Results`, `Picture Day Form` and
/// `PDF-417 Label` keep their first word).
#[must_use]
pub fn after_lead_in(title: &str) -> Option<&str> {
    // ASCII lower case keeps every byte offset.
    let lower = title.to_ascii_lowercase();
    let rest_after = |opening: &str| {
        lower
            .strip_prefix(opening)
            .filter(|rest| rest.is_empty() || rest.starts_with([' ', '-']))
            .map(|_| &title[opening.len()..])
    };
    let longest = |list: &[&'static str]| -> Option<(&'static str, &str)> {
        list.iter()
            .filter_map(|opening| rest_after(opening).map(|rest| (*opening, rest)))
            .max_by_key(|(opening, _)| opening.len())
    };
    let lead = longest(&LEAD_INS).filter(|(_, rest)| rest.is_empty() || rest.starts_with(' '));
    let word = longest(&SCAN_WORDS).filter(|(_, rest)| {
        let rest = rest.trim_start_matches(' ');
        rest.is_empty()
            || rest
                .strip_prefix('-')
                .is_some_and(|after| after.is_empty() || after.starts_with(' '))
    });
    let (_, rest) = match (lead, word) {
        (Some(a), Some(b)) => {
            if b.0.len() >= a.0.len() {
                b
            } else {
                a
            }
        }
        (a, b) => a.or(b)?,
    };
    Some(rest.trim_start_matches([' ', '-']))
}

/// What the model's source answer came to: a category only, never text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceAnswer {
    /// The model named no source (an empty answer or none).
    None,
    /// It wrote something that stands in for a name or cannot be part of a
    /// file name ([`source::is_placeholder`], angle brackets, an invalid
    /// name): it counts as no source.
    Unusable,
    /// It wrote a name with a word that the text it was given does not have
    /// ([`source::on_page`]): made up, so it counts as no source.
    NotOnPage,
    /// A source of this many characters, once cleaned.
    Found(usize),
}

/// `raw`, a model's source answer for a request that sent `page`, as the
/// source part of a file name: cleaned as [`clean`] cleans a title (no
/// length rule: the name is fitted later, [`crate::scan::name::fit`]), and
/// `None` with the category when it is empty, stands in for a name
/// ([`source::is_placeholder`]: brackets, stars, `Unknown`, `N/A`,
/// a role or department with no name), is not a valid `--name`, or has a
/// word that `page` does not have ([`source::on_page`]). The title is never
/// refused for its source.
#[must_use]
pub fn clean_source(raw: Option<&str>, page: &str) -> (Option<String>, SourceAnswer) {
    let Some(raw) = raw.filter(|r| !r.trim().is_empty()) else {
        return (None, SourceAnswer::None);
    };
    // Before cleaning, which takes brackets off a capitalised title: around
    // a source they mark a placeholder (`<Company Name>`), even a
    // capitalised one.
    if source::is_placeholder(raw) {
        return (None, SourceAnswer::Unusable);
    }
    let Ok(whole) = normalise(raw) else {
        return (None, SourceAnswer::None);
    };
    if source::is_placeholder(&whole) || refuse_markup(&whole).is_err() {
        return (None, SourceAnswer::Unusable);
    }
    let Ok(name) = check(&whole) else {
        return (None, SourceAnswer::Unusable);
    };
    if !source::on_page(&name, page) {
        return (None, SourceAnswer::NotOnPage);
    }
    let chars = name.chars().count();
    (Some(name), SourceAnswer::Found(chars))
}

/// `title` without the source the model repeated at its end after `from`,
/// `at` or `by` (`Receipt for purchases at Greenleaf Market` with the source
/// `Greenleaf Market` becomes `Receipt for purchases`) or at its start
/// (`Pay Station Receipt` with the source `Pay Station` becomes `Receipt`),
/// letter case aside; unchanged if nothing else would be left.
#[must_use]
pub fn without_source(title: &str, source: &str) -> String {
    // Compared in lower case only where that keeps every byte offset.
    let lower = title.to_lowercase();
    let name = source.to_lowercase();
    if lower.len() != title.len() || name.len() != source.len() {
        return title.to_owned();
    }
    for joint in [" from ", " at ", " by "] {
        let ending = format!("{joint}{name}");
        let cut = title.len().saturating_sub(ending.len());
        if lower.ends_with(&ending) && cut > 0 && title.is_char_boundary(cut) {
            return title[..cut].trim_end().to_owned();
        }
    }
    let opening = format!("{name} ");
    let cut = opening.len();
    if lower.starts_with(&opening) && lower.len() > cut && title.is_char_boundary(cut) {
        return title[cut..].trim_start().to_owned();
    }
    title.to_owned()
}

/// `raw` cleaned as [`clean`] describes, before any length rule and the
/// opening ([`title_text`]): [`normalise_once`] repeated until it changes
/// nothing, so that what it returns it returns unchanged; refused when
/// nothing is left.
fn normalise(raw: &str) -> Result<String, Failure> {
    let mut text = normalise_once(raw)?;
    // After the first pass every change only shortens the text, so the
    // passes end; the bound is a guard.
    for _ in 0..=text.len() {
        let again = normalise_once(&text)?;
        if again == text {
            return Ok(text);
        }
        text = again;
    }
    Err(Failure::RejectedTitle(Rule::Name))
}

/// One pass of the cleaning [`clean`] describes; refused when nothing is
/// left.
fn normalise_once(raw: &str) -> Result<String, Failure> {
    let raw = raw.replace("&amp;", "&").replace("&AMP;", "&");
    let mut text = String::with_capacity(raw.len());
    for c in raw.chars() {
        match c {
            c if is_slash_or_colon(c) => text.push('-'),
            c if c.is_control() => {
                if c.is_whitespace() {
                    text.push(' ');
                }
            }
            c if is_invisible(c) || is_slash_overlay(c) => {}
            c => text.push(c),
        }
    }
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let unwrapped = unbracket(
        without_extension(
            unquote(&collapsed)
                .trim_start_matches(['.', ' '])
                .trim_end_matches(['.', ' ']),
        )
        .trim_end_matches(['.', ' ']),
    );
    let whole = unwrapped
        .trim_start_matches(['.', ' '])
        .trim_end_matches(['.', ' ']);
    if whole.is_empty() {
        return Err(Failure::EmptyTitle);
    }
    Ok(whole.to_owned())
}

/// Refuse `<` or `>`, or `&lt;` or `&gt;`: a placeholder of the instructions
/// or of a form copied (the request writes `<` and `>` as `&lt;` and `&gt;`,
/// and a model may copy that form), or markup.
fn refuse_markup(text: &str) -> Result<(), Failure> {
    let lower = text.to_lowercase();
    if text.contains(['<', '>']) || lower.contains("&lt;") || lower.contains("&gt;") {
        return Err(Failure::RejectedTitle(Rule::Markup));
    }
    Ok(())
}

/// The rule for a title that fits: a valid `--name` (which it returns as
/// [`validate_name`] gives it).
fn check(title: &str) -> Result<String, Failure> {
    validate_name(title).map_err(|_| Failure::RejectedTitle(Rule::Name))
}

/// Which check refused a title. A category only: it never holds text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// A title is over the room in characters or over [`MAX_NAME_BYTES`]
    /// where it must fit as it is ([`clean_within`]; the namer cuts a
    /// shortening that is still too long instead, [`clean_shorter`]).
    TooLong,
    /// `<` or `>`, or `&lt;` or `&gt;`: a placeholder copied, or markup.
    Markup,
    /// [`validate_name`] refused it (the cleaning leaves nothing it refuses
    /// but for length, which a title is cut to; kept as a guard).
    Name,
    /// A model's shortening of a long title has a word the long title does
    /// not have ([`only_words_of`]).
    Added,
    /// The title only describes the scan or the file (`Scan`, `Scanned
    /// document`, `Copy of`): [`SCAN_WORDS`], [`LEAD_INS`].
    ScanOnly,
}

impl Rule {
    /// The words a log line uses.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::TooLong => "too long",
            Self::Markup => "angle brackets",
            Self::Name => "not a valid file name",
            Self::Added => "a word that is not in the long title",
            Self::ScanOnly => "it only describes the scan",
        }
    }
}

/// Whether every word of `short` is a word of `long` (letter case aside),
/// leaving out what `long` has between angle brackets, written as such or as
/// `&lt;` and `&gt;`. A word is a run of letters and digits; punctuation and
/// order do not count. So a model's shortening of a title can leave words
/// out but cannot add, abbreviate or reword one.
#[must_use]
pub fn only_words_of(short: &str, long: &str) -> bool {
    let allowed = words(&without_placeholders(long));
    words(short).iter().all(|w| allowed.contains(w))
}

/// Words that name a kind of document and nothing more, in lower case: a
/// title made of these says what sort of paper it is, not whose or about
/// what ([`is_generic`]).
pub const KINDS: [&str; 73] = [
    "acknowledgement",
    "acknowledgment",
    "advice",
    "agenda",
    "agreement",
    "alert",
    "announcement",
    "application",
    "approval",
    "authorisation",
    "authorization",
    "bill",
    "bills",
    "booklet",
    "brochure",
    "card",
    "catalog",
    "catalogue",
    "certificate",
    "confirmation",
    "contract",
    "correspondence",
    "coupon",
    "disclosure",
    "document",
    "documents",
    "enrollment",
    "enrolment",
    "estimate",
    "flyer",
    "form",
    "forms",
    "guide",
    "invitation",
    "invoice",
    "invoices",
    "leaflet",
    "letter",
    "letters",
    "list",
    "memo",
    "memorandum",
    "message",
    "minutes",
    "newsletter",
    "note",
    "notice",
    "notices",
    "notification",
    "offer",
    "order",
    "plan",
    "policy",
    "proposal",
    "quotation",
    "quote",
    "receipt",
    "receipts",
    "record",
    "records",
    "registration",
    "reminder",
    "renewal",
    "report",
    "request",
    "schedule",
    "sheet",
    "slip",
    "statement",
    "statements",
    "stub",
    "summary",
    "update",
];

/// Words that qualify a kind of document without saying whose it is or what
/// it is about, in lower case: any organisation's statement can be monthly,
/// its receipt a purchase's, its notice important ([`is_generic`]).
pub const QUALIFIERS: [&str; 62] = [
    "account",
    "accounts",
    "activity",
    "amended",
    "annual",
    "balance",
    "billing",
    "board",
    "change",
    "changes",
    "client",
    "copy",
    "courtesy",
    "customer",
    "date",
    "detail",
    "detailed",
    "details",
    "due",
    "duplicate",
    "final",
    "first",
    "friendly",
    "general",
    "important",
    "information",
    "itemised",
    "itemized",
    "meeting",
    "member",
    "membership",
    "monthly",
    "my",
    "new",
    "no",
    "number",
    "official",
    "original",
    "our",
    "overdue",
    "past",
    "payment",
    "payments",
    "personal",
    "purchase",
    "purchases",
    "quarterly",
    "ref",
    "reference",
    "remittance",
    "revised",
    "sales",
    "second",
    "service",
    "services",
    "thank",
    "transaction",
    "transactions",
    "updated",
    "urgent",
    "you",
    "your",
];

/// Whether `title` is generic: it says what kind of document it is and
/// nothing that tells it apart from the same kind of document from anyone
/// else, so it is of little use without its source. That is, letter case
/// and punctuation aside, it has at least one word of [`KINDS`] and every
/// other word is a word of [`QUALIFIERS`], a connecting word ([`DANGLING`])
/// or a number (digits only) that does not follow `Form` (after `Form` a
/// number says which form it is: `Form 1098`). `Statement`, `Monthly
/// Statement`, `Statement of account`, `Receipt for purchase`, `Invoice
/// 4471`, `Order Confirmation` are generic; `Credit Card Statement`,
/// `Disconnection Notice`, `Form 1098`, `Form 1099-INT` (`int` is no such
/// word), `Notice CP2000` are not, and neither is a title in another
/// language (`Facture`).
#[must_use]
pub fn is_generic(title: &str) -> bool {
    let mut kind = false;
    let mut after_form = false;
    for word in words(title) {
        let number = word.chars().all(|c| c.is_ascii_digit());
        if KINDS.contains(&word.as_str()) {
            kind = true;
        } else if (number && after_form)
            || !(number || QUALIFIERS.contains(&word.as_str()) || DANGLING.contains(&word.as_str()))
        {
            return false;
        }
        after_form = word == "form";
    }
    kind
}

/// `text` in lower case without what it has between angle brackets, written
/// as such or as `&lt;` and `&gt;`.
fn without_placeholders(text: &str) -> String {
    let text = text
        .to_lowercase()
        .replace("&lt;", "<")
        .replace("&gt;", ">");
    let mut kept = String::with_capacity(text.len());
    let mut depth = 0_usize;
    for c in text.chars() {
        match c {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            c if depth == 0 => kept.push(c),
            _ => {}
        }
    }
    kept
}

/// The words of `text` in lower case: its runs of letters and digits.
fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Words that do not end a shortened title or source: a cut after one of
/// them reads as cut.
pub(crate) const DANGLING: [&str; 16] = [
    "a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "under",
    "with", "&",
];

/// `title` within `room` characters: as it is if it fits; otherwise cut
/// after its last whole word that fits, without trailing connecting words
/// ([`DANGLING`]: `of`, `from`, `and`, `for`, `the`, ...) and punctuation.
/// When not even its first word fits, that word is cut at `room`
/// characters: length alone never leaves nothing.
#[must_use]
pub fn cut(title: &str, room: usize) -> String {
    if title.chars().count() <= room {
        return title.to_owned();
    }
    let words = source::cut_words(title, room);
    if words.is_empty() {
        title
            .chars()
            .take(room)
            .collect::<String>()
            .trim()
            .to_owned()
    } else {
        words
    }
}

/// `title` without one pair of angle brackets around all of it (written as
/// such or as `&lt;` and `&gt;`, the form the page text is sent in), or
/// around all of the issuer after its last ` from `, when the bracketed text
/// holds a capital letter and no other bracket.
fn unbracket(title: &str) -> String {
    let named = |inner: &str| {
        let lower = inner.to_lowercase();
        !inner.trim().is_empty()
            && !inner.contains(['<', '>'])
            && !lower.contains("&lt;")
            && !lower.contains("&gt;")
            && inner.chars().any(char::is_uppercase)
    };
    let escaped = title
        .get(..4)
        .filter(|head| head.eq_ignore_ascii_case("&lt;"))
        .and_then(|_| title.get(title.len().saturating_sub(4)..))
        .filter(|tail| tail.eq_ignore_ascii_case("&gt;") && title.len() >= 8)
        .map(|_| &title[4..title.len() - 4]);
    if let Some(inner) = title
        .strip_prefix('<')
        .and_then(|t| t.strip_suffix('>'))
        .or(escaped)
        && named(inner)
    {
        return inner.trim().to_owned();
    }
    if let Some(at) = title.rfind(" from <") {
        let (kind, issuer) = title.split_at(at + " from ".len());
        if let Some(inner) = issuer.strip_prefix('<').and_then(|t| t.strip_suffix('>'))
            && named(inner)
        {
            return format!("{kind}{}", inner.trim());
        }
    }
    title.to_owned()
}

/// `text` without one pair of double quotes around all of it (straight or
/// curly), as a model answering in plain text may write its title.
fn unquote(text: &str) -> &str {
    for (open, close) in [('"', '"'), ('\u{201c}', '\u{201d}')] {
        if let Some(inner) = text
            .strip_prefix(open)
            .and_then(|rest| rest.strip_suffix(close))
        {
            return inner.trim();
        }
    }
    text
}

/// The file extensions a model may write after a name (`Invoice.pdf`).
const EXTENSIONS: [&str; 9] = [
    "pdf", "txt", "doc", "docx", "png", "jpg", "jpeg", "tif", "tiff",
];

/// `title` without one trailing file extension from [`EXTENSIONS`], any
/// case; the name gets its own `.pdf`.
fn without_extension(title: &str) -> &str {
    title
        .rsplit_once('.')
        .filter(|(stem, ext)| {
            !stem.is_empty() && EXTENSIONS.iter().any(|e| e.eq_ignore_ascii_case(ext))
        })
        .map_or(title, |(stem, _)| stem)
}

/// Characters that are not shown, or show as blank space without being
/// white space, and can make a name read as another or look empty:
/// zero-width characters, the soft hyphen, the combining grapheme joiner,
/// variation selectors (U+FE00 to U+FE0F) and Mongolian free variation
/// selectors (U+180B to U+180F), the Hangul fillers (U+115F, U+1160, U+3164,
/// U+FFA0), the blank Braille pattern (U+2800), the tag characters (U+E0000
/// to U+E007F), and every character with the Unicode `Bidi_Control`
/// property (U+061C, U+200E, U+200F, U+202A to U+202E, U+2066 to U+2069).
pub(super) fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{ad}'
            | '\u{34f}'
            | '\u{61c}'
            | '\u{115f}'
            | '\u{1160}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{2800}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

/// The combining overlays that draw a slash through the character before
/// them (U+0337, U+0338, and the reverse solidus overlay U+20E5): removed,
/// as a slash that looks like one would be.
fn is_slash_overlay(c: char) -> bool {
    matches!(c, '\u{337}' | '\u{338}' | '\u{20e5}')
}

/// `/`, `:` and the characters that look like them: a name that shows one
/// could pass for a path or a drive in a file browser.
fn is_slash_or_colon(c: char) -> bool {
    matches!(
        c,
        // Slashes: solidus, fraction slash, division slash, big solidus,
        // box-drawing diagonal, mathematical rising diagonal, fullwidth.
        '/' | '\u{2044}'
            | '\u{2215}'
            | '\u{29f8}'
            | '\u{2571}'
            | '\u{27cb}'
            | '\u{ff0f}'
            // Colons: colon, modifier letter colons, Armenian full stop,
            // Hebrew sof pasuq, runic multiple punctuation, two dot
            // punctuation, ratio, small and presentation-form colons,
            // fullwidth colon.
            | ':'
            | '\u{2d0}'
            | '\u{2f8}'
            | '\u{a789}'
            | '\u{589}'
            | '\u{5c3}'
            | '\u{16ec}'
            | '\u{205a}'
            | '\u{2236}'
            | '\u{fe13}'
            | '\u{fe55}'
            | '\u{ff1a}'
    )
}
