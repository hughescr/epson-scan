//! The answer: one JSON object `{"title":"..."}` and a title cleaned for use
//! in a file name. The answer is untrusted.
//!
//! [`parse`] is strict about the shape: one surrounding code fence is
//! tolerated (the tiebreak answer's own rule, `unfence` in
//! [`tiebreak::answer`](crate::tiebreak::answer)); prose before or after the
//! object, a second object, a missing or extra key, and a title that is not a
//! string make the answer invalid. [`clean`] then turns the title into a file
//! name part or refuses it.

use serde_json::Value;

use super::Failure;
use crate::scan::name::validate_name;
use crate::tiebreak::answer::unfence;

/// The longest reply that is looked at, in bytes; a longer one is invalid.
pub const MAX_REPLY: usize = 8 * 1024;

/// The longest title, in characters, after cleaning.
pub const MAX_CHARS: usize = 80;

/// The cleaned title in a model's reply to a request that sent `page` (the
/// prepared text, [`super::request::prepare`]).
///
/// # Errors
/// [`Failure::InvalidAnswer`] for a reply that is not the one object asked
/// for; otherwise as [`clean`].
pub fn parse(reply: &str, page: &str) -> Result<String, Failure> {
    if reply.len() > MAX_REPLY {
        return Err(Failure::InvalidAnswer);
    }
    let inner = unfence(reply).ok_or(Failure::InvalidAnswer)?;
    let Ok(Value::Object(object)) = serde_json::from_str::<Value>(inner) else {
        return Err(Failure::InvalidAnswer);
    };
    match (object.len(), object.get("title")) {
        (1, Some(Value::String(title))) => clean(title, page),
        _ => Err(Failure::InvalidAnswer),
    }
}

/// `raw`, a model's title for a request that sent `page` (the prepared
/// text), as the title part of a file name.
///
/// Control characters are dropped (a line break or tab becomes a space), as
/// are zero-width characters and every Unicode bidirectional control
/// (U+061C, U+200E, U+200F, U+202A to U+202E, U+2066 to U+2069); `/` and
/// `:`, and the characters that look like them (fullwidth, small and other
/// look-alike slashes and colons), become `-`; white space is collapsed to single
/// spaces; one pair of double quotes around the whole title is removed;
/// leading dots and spaces and trailing dots and spaces are
/// stripped, as is one trailing file extension (`.pdf`, `.txt`, ...); one
/// pair of angle brackets around the whole title, or around the whole issuer
/// after its last ` from `, is removed when what it holds has a capital
/// letter (a name the model wrapped in the instructions' `<sender>` style;
/// a placeholder or a tag is lower case and stays, to be refused). What is
/// left must be non-empty, hold no digit run (the rule of
/// [`digits`](super::digits), the same that masks the request), no digit at
/// all outside a form or notice identifier that the top of `page` labels as
/// one (the rule of [`labels`](super::labels)), no `<` or `>` (a placeholder
/// of the instructions copied, or markup), and pass [`validate_name`], the
/// validator of `--name`. A title over [`MAX_CHARS`] characters is shortened
/// ([`shorten`]) rather than refused.
///
/// # Errors
/// [`Failure::EmptyTitle`] for nothing left, [`Failure::RejectedTitle`] with
/// the [`Rule`] for the other refusals.
pub fn clean(raw: &str, page: &str) -> Result<String, Failure> {
    clean_long(raw, page).map(|cleaned| cleaned.title)
}

/// A title that [`clean_long`] accepted.
#[derive(Clone, PartialEq, Eq)]
pub struct Cleaned {
    /// The title within [`MAX_CHARS`]: as cleaned, or cut by [`shorten`].
    pub title: String,
    /// The whole cleaned title, when it was over [`MAX_CHARS`] and
    /// [`shorten`] cut it to `title`.
    pub long: Option<String>,
}

/// Sizes only: both fields are document text.
impl std::fmt::Debug for Cleaned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cleaned")
            .field("title_chars", &self.title.chars().count())
            .field("long_chars", &self.long.as_ref().map(|l| l.chars().count()))
            .finish()
    }
}

/// As [`clean`], and for a title over [`MAX_CHARS`] also the whole cleaned
/// title, so that a model can be asked to shorten it. Every rule is applied
/// as [`clean`] applies it: a title that [`clean`] refuses is refused here.
///
/// # Errors
/// As [`clean`].
pub fn clean_long(raw: &str, page: &str) -> Result<Cleaned, Failure> {
    let whole = normalise(raw)?;
    let cut = shorten(&whole).ok_or(Failure::RejectedTitle(Rule::TooLong))?;
    let title = check(&cut, page)?;
    let long = (whole.chars().count() > MAX_CHARS).then_some(whole);
    Ok(Cleaned { title, long })
}

/// As [`clean`], but a title over [`MAX_CHARS`] characters is refused
/// ([`Rule::TooLong`]), not shortened: for a model's own shortening of a
/// title, which must fit as it is.
///
/// # Errors
/// As [`clean`], and [`Rule::TooLong`] for any title over [`MAX_CHARS`].
pub fn clean_within(raw: &str, page: &str) -> Result<String, Failure> {
    let whole = normalise(raw)?;
    if whole.chars().count() > MAX_CHARS {
        return Err(Failure::RejectedTitle(Rule::TooLong));
    }
    check(&whole, page)
}

/// How many characters `raw` has once cleaned, before any length rule
/// (`None` when it is empty or holds a digit run).
#[must_use]
pub fn cleaned_chars(raw: &str) -> Option<usize> {
    normalise(raw).ok().map(|whole| whole.chars().count())
}

/// `raw` cleaned as [`clean`] describes, before any length rule; refused when
/// nothing is left or when it holds a digit run anywhere (a cut must not
/// leave the head of a long number behind).
fn normalise(raw: &str) -> Result<String, Failure> {
    let mut text = String::with_capacity(raw.len());
    for c in raw.chars() {
        match c {
            c if is_slash_or_colon(c) => text.push('-'),
            c if c.is_control() => {
                if c.is_whitespace() {
                    text.push(' ');
                }
            }
            c if is_invisible(c) => {}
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
    // The digit-run rule sees the whole title: a cut must not leave the head
    // of a long number behind.
    if super::digits::has_run(whole) {
        return Err(Failure::RejectedTitle(Rule::DigitRun));
    }
    Ok(whole.to_owned())
}

/// The rules for a title that fits: no `<` or `>`, no digit outside a
/// labelled identifier of `page`, a valid `--name` (which it returns as
/// [`validate_name`] gives it).
fn check(title: &str, page: &str) -> Result<String, Failure> {
    // The request writes `<` and `>` as `&lt;` and `&gt;`, and a model may
    // copy a placeholder in that form.
    let lower = title.to_lowercase();
    if title.contains(['<', '>']) || lower.contains("&lt;") || lower.contains("&gt;") {
        return Err(Failure::RejectedTitle(Rule::Markup));
    }
    if !super::labels::digits_are_labels(title, &super::labels::identifiers(page)) {
        return Err(Failure::RejectedTitle(Rule::Digit));
    }
    validate_name(title).map_err(|_| Failure::RejectedTitle(Rule::Name))
}

/// Which check refused a title. A category only: it never holds text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// Over [`MAX_CHARS`] characters even after [`shorten`] (one word that
    /// long).
    TooLong,
    /// A run of 5 or more digits ([`digits`](super::digits)).
    DigitRun,
    /// A digit outside a labelled identifier ([`labels`](super::labels)).
    Digit,
    /// `<` or `>`, or `&lt;` or `&gt;`: a placeholder of the instructions
    /// copied, or markup.
    Markup,
    /// [`validate_name`] refused it (over the name's byte limit, a leading
    /// dot).
    Name,
    /// A model's shortening of a long title has a word the long title does
    /// not have ([`only_words_of`]).
    Added,
    /// A model's shortening of a long title leaves out the issuer the long
    /// title names ([`keeps_issuer`]).
    Issuer,
}

impl Rule {
    /// The words a log line uses.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::TooLong => "too long",
            Self::DigitRun => "a run of digits",
            Self::Digit => "a digit that is not a labelled identifier",
            Self::Markup => "angle brackets",
            Self::Name => "not a valid file name",
            Self::Added => "a word that is not in the long title",
            Self::Issuer => "the issuer left out",
        }
    }
}

/// Whether every word of `short` is a word of `long` (letter case aside),
/// leaving out what `long` has between angle brackets, written as such or as
/// `&lt;` and `&gt;` (a copied placeholder such as `<agency>` is no word of
/// the title). A word is a run of letters and digits; punctuation and order
/// do not count. So a model's shortening of a title can leave words out but
/// cannot add, abbreviate or reword one.
#[must_use]
pub fn only_words_of(short: &str, long: &str) -> bool {
    let allowed = words(&without_placeholders(long));
    words(short).iter().all(|w| allowed.contains(w))
}

/// Whether `short`, a model's shortening of `long`, still names the issuer
/// that `long` names after its last ` from ` (the form the naming
/// instructions ask for): it must hold at least one word of the issuer that
/// is not a connecting word ([`DANGLING`]) and not a word of the title before
/// ` from `. True when `long` has no ` from `, or when its issuer has no
/// such word (a copied placeholder such as `<agency>` is none). Measured: the
/// model, asked to shorten a letter's `<kind> from <sender>` title, left the
/// sender out in most answers, which then said less than the cut.
#[must_use]
pub fn keeps_issuer(short: &str, long: &str) -> bool {
    let long = without_placeholders(long);
    let Some(at) = long.rfind(" from ") else {
        return true;
    };
    let head = words(&long[..at]);
    let issuer: Vec<String> = words(&long[at + " from ".len()..])
        .into_iter()
        .filter(|w| !DANGLING.contains(&w.as_str()) && !head.contains(w))
        .collect();
    issuer.is_empty() || words(short).iter().any(|w| issuer.contains(w))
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

/// Words that do not end a shortened title: a cut after one of them reads as
/// cut.
const DANGLING: [&str; 16] = [
    "a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "under",
    "with", "&",
];

/// `title` within [`MAX_CHARS`] characters: as it is if it fits; otherwise
/// first without the issuer's subdivision (after its last ` from `, the text
/// from the first comma on: `Department of Labor, Unemployment Division`
/// becomes `Department of Labor`), then if still too long cut after its last
/// whole word that fits, without trailing connecting words ([`DANGLING`])
/// and punctuation. `None` when no whole word fits (one word longer than the
/// limit).
#[must_use]
pub fn shorten(title: &str) -> Option<String> {
    let fits = |t: &str| t.chars().count() <= MAX_CHARS;
    if fits(title) {
        return Some(title.to_owned());
    }
    let mut text = title.to_owned();
    if let Some(at) = text.rfind(" from ") {
        let issuer_from = at + " from ".len();
        if let Some(comma) = text[issuer_from..].find(',') {
            text.truncate(issuer_from + comma);
        }
    }
    if fits(&text) {
        return Some(text);
    }
    let mut words: Vec<&str> = Vec::new();
    let mut count = 0;
    for word in text.split(' ') {
        let more = word.chars().count() + usize::from(!words.is_empty());
        if count + more > MAX_CHARS {
            break;
        }
        count += more;
        words.push(word);
    }
    while let Some(last) = words.last() {
        let bare = last.trim_end_matches([',', ';', '-', '.']);
        if bare.is_empty() || DANGLING.contains(&bare.to_lowercase().as_str()) {
            words.pop();
        } else {
            break;
        }
    }
    let cut = words.join(" ");
    let cut = cut.trim_end_matches([',', ';', '-', '.', ' ']);
    (!cut.is_empty()).then(|| cut.to_owned())
}

/// `title` without one pair of angle brackets around all of it, or around
/// all of the issuer after its last ` from `, when the bracketed text holds
/// a capital letter and no other bracket.
fn unbracket(title: &str) -> String {
    let named = |inner: &str| {
        !inner.trim().is_empty()
            && !inner.contains(['<', '>'])
            && inner.chars().any(char::is_uppercase)
    };
    if let Some(inner) = title.strip_prefix('<').and_then(|t| t.strip_suffix('>'))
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

/// Zero-width, soft-hyphen and text-direction characters: not shown, and
/// able to make a name read as another. Every character with the Unicode
/// `Bidi_Control` property is here (U+061C, U+200E, U+200F, U+202A to
/// U+202E, U+2066 to U+2069).
pub(super) fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{ad}'
            | '\u{61c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}'
    )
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
