//! The source part of a model-written name (`<Source> - <Title>`): which
//! answers count as no source, and how a source is shortened to make room
//! for the title ([`shorten`]).
//!
//! The model is asked for the document's source (who sent or issued it) as a
//! separate answer, and may leave it empty. An answer that only stands in
//! for a name is no source ([`is_placeholder`]): a copied placeholder or
//! form field (angle or square brackets, `&lt;`, a card number's stars), a word
//! such as `Unknown`
//! or `N/A`, or a role or a department with no name in it (`Employer`,
//! `Clinic`, `Customer Care Department`: [`has_name`]). These lists come
//! from what Apple's model wrote for made-up documents without a source.

use std::collections::HashSet;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

use super::title::DANGLING;

/// The fewest characters a source shortened by [`shorten`] may keep: a
/// shorter remnant (`St.`, `Bank`) says less than no source.
pub const MIN_CHARS: usize = 6;

/// The fewest words a source cut at a word boundary by [`shorten`] may keep.
pub const MIN_CUT_WORDS: usize = 2;

/// Whole answers that mean "no source" (compared in lower case, without
/// surrounding punctuation).
const NO_SOURCE: [&str; 23] = [
    "unknown",
    "unknown sender",
    "unknown source",
    "n/a",
    "n-a",
    "n.a",
    "na",
    "none",
    "nil",
    "null",
    "empty",
    "not specified",
    "not stated",
    "not provided",
    "not available",
    "not applicable",
    "not given",
    "not shown",
    "no sender",
    "no source",
    "anonymous",
    "unnamed",
    "-",
];

/// Words that name a role, a kind of organisation or a part of one, never an
/// organisation or a person by itself. A source made only of these and of
/// connecting words ([`DANGLING`]) names no one.
const GENERIC: [&str; 98] = [
    "account",
    "accounts",
    "administration",
    "administrator",
    "agency",
    "agent",
    "applicant",
    "association",
    "author",
    "authority",
    "bank",
    "billing",
    "board",
    "branch",
    "business",
    "care",
    "center",
    "centre",
    "city",
    "claims",
    "clerk",
    "clinic",
    "collections",
    "committee",
    "company",
    "copy",
    "corporation",
    "council",
    "county",
    "court",
    "customer",
    "customers",
    "dealer",
    "department",
    "dept",
    "desk",
    "district",
    "division",
    "doctor",
    "employee",
    "employer",
    "family",
    "firm",
    "form",
    "front",
    "government",
    "guest",
    "holder",
    "hospital",
    "household",
    "householder",
    "insurance",
    "insurer",
    "issuer",
    "landlord",
    "lender",
    "management",
    "manager",
    "manufacturer",
    "member",
    "members",
    "merchant",
    "municipal",
    "name",
    "office",
    "operations",
    "organisation",
    "organization",
    "owner",
    "patient",
    "payer",
    "payroll",
    "pharmacy",
    "physician",
    "plan",
    "provider",
    "receipt",
    "recipient",
    "relations",
    "resources",
    "school",
    "seller",
    "sender",
    "service",
    "services",
    "shop",
    "source",
    "staff",
    "state",
    "store",
    "student",
    "supplier",
    "support",
    "team",
    "tenant",
    "unit",
    "user",
    "vendor",
];

/// Legal forms, and the department words that may end an organisation's
/// name, that [`shorten`] drops from the end of a source while a name
/// remains (`Brightline Staffing Partners LLC` becomes `Brightline Staffing
/// Partners`).
const TRAILING: [&str; 30] = [
    "ag",
    "co",
    "company",
    "corp",
    "corporation",
    "department",
    "dept",
    "division",
    "gmbh",
    "inc",
    "incorporated",
    "limited",
    "llc",
    "llp",
    "lp",
    "ltd",
    "n.a",
    "office",
    "plc",
    "pty",
    "s.a",
    "unit",
    "billing",
    "claims",
    "collections",
    "payable",
    "receivable",
    "accounts",
    "&",
    "and",
];

/// Legal forms of an organisation, in lower case without the punctuation
/// around them: [`short_form`] drops them from the end of a source
/// (`Brightline Staffing Partners LLC` is `Brightline Staffing Partners`).
/// Words that are part of a name as often as they are a legal form
/// (`Company`, `Corporation`, `Co`) are not among them.
const LEGAL: [&str; 19] = [
    "ag",
    "corp",
    "gmbh",
    "inc",
    "incorporated",
    "l.l.c",
    "l.p",
    "limited",
    "llc",
    "llp",
    "lp",
    "ltd",
    "n.a",
    "p.c",
    "pc",
    "plc",
    "pllc",
    "pty",
    "s.a",
];

/// `source` without the legal forms at its end ([`LEGAL`]: `Inc.`, `LLC`,
/// `Ltd`, `GmbH`, ...) and the comma or `&` before them, while a word that
/// names someone remains ([`has_name`]); `None` when it has none to drop.
/// Nothing else of the name changes: a source such as `Department of Labor
/// and Industries` has no short form.
#[must_use]
pub fn short_form(source: &str) -> Option<String> {
    let mut words: Vec<&str> = source.split_whitespace().collect();
    let whole = words.len();
    while words.len() > 1
        && LEGAL.contains(&bare(words[words.len() - 1]).as_str())
        && has_name(&words[..words.len() - 1].join(" "))
    {
        words.pop();
    }
    (words.len() < whole).then(|| trim_dangling(&words))
}

/// Words that end a legal form spelled out or abbreviated, which a generic
/// title's source loses first ([`shorter_forms`]), beside [`LEGAL`].
const SPELLED_LEGAL: [&str; 3] = ["co", "company", "corporation"];

/// Words of a department, an office or the people it serves, which may end
/// an organisation's name on a letterhead (`Patient Billing Office`,
/// `Customer Service Department`): a generic title's source loses them
/// ([`shorter_forms`]), beside [`TRAILING`].
const DEPARTMENT: [&str; 12] = [
    "accounting",
    "client",
    "clients",
    "customer",
    "customers",
    "member",
    "members",
    "patient",
    "patients",
    "relations",
    "service",
    "services",
];

/// The shorter forms of `source` for a name with a generic title
/// ([`super::title::is_generic`]), from the one that loses least to the one
/// that loses most; each only drops words of `source`, so none is an
/// abbreviation that is not on the page. In order, each step applied to
/// the form before it:
///
/// 1. without the legal forms at its end ([`LEGAL`], `Co`, `Company`,
///    `Corporation`: `Ashford Lane Home Furnishings Direct, Inc.` is
///    `Ashford Lane Home Furnishings Direct`);
/// 2. without `The` at its start;
/// 3. without the words of a department or an office at its end
///    ([`TRAILING`], [`DEPARTMENT`]: `Saint Wendeline Regional Medical
///    Center Patient Billing Office` is `Saint Wendeline Regional Medical
///    Center`, `State of Westmark Department of Revenue, Collections
///    Division` is `State of Westmark Department of Revenue`).
///
/// Words are dropped only while a word that names someone remains
/// ([`has_name`]), with the connecting words and punctuation they leave at
/// the end; a form is kept only with at least [`MIN_CHARS`] characters.
/// Empty when `source` has nothing to drop.
#[must_use]
pub fn shorter_forms(source: &str) -> Vec<String> {
    let mut words: Vec<&str> = source.split_whitespace().collect();
    let mut forms: Vec<String> = Vec::new();
    let mut keep = |words: &mut Vec<&str>| {
        let form = without_bare_end(&trim_dangling(words));
        words.truncate(form.split_whitespace().count());
        let last = forms.last().map_or(source, String::as_str);
        if form != last && usable_form(&form) {
            forms.push(form);
        }
    };
    let drop_end = |words: &mut Vec<&str>, list: &dyn Fn(&str) -> bool| {
        while words.len() > 1
            && list(&bare(words[words.len() - 1]))
            && has_name(&words[..words.len() - 1].join(" "))
        {
            words.pop();
        }
    };
    let legal = |w: &str| LEGAL.contains(&w) || SPELLED_LEGAL.contains(&w);
    drop_end(&mut words, &legal);
    keep(&mut words);
    if words.len() > 1 && bare(words[0]) == "the" && has_name(&words[1..].join(" ")) {
        words.remove(0);
        keep(&mut words);
    }
    drop_end(&mut words, &|w: &str| {
        TRAILING.contains(&w) || DEPARTMENT.contains(&w) || legal(w)
    });
    keep(&mut words);
    forms
}

/// What became of a source beside the final title ([`place`]): a category
/// and counts only, never text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placed {
    /// `<Source> - <Title>` is within the room: the source is kept whole.
    Whole,
    /// The source is too long, a shorter form of it ([`short_form`]; for a
    /// generic title [`shorter_forms`]) is not: that form, from the first
    /// count of characters to the second.
    ShortForm(usize, usize),
    /// A generic title's source that does not fit in any form, cut after
    /// its last whole word that fits ([`cut_words`]), from the first count
    /// of characters to the second.
    Cut(usize, usize),
    /// Nothing of it fits beside the title: the name has no source (it had
    /// this many characters).
    LeftOut(usize),
}

/// The source of a name whose final title is `title`, for a description of
/// at most `room` characters ([`crate::scan::name::soft_room`]): `source`
/// when `<Source> - <Title>` is within `room`, else its short form
/// ([`short_form`]) when that is, else none. The title always wins.
///
/// With `generic`, the room of a description with a generic title
/// ([`super::title::is_generic`], [`crate::scan::name::generic_room`]),
/// the source is wanted more, since the title says little without it. In
/// order, the first that fits: (a) `source` within `room`; (b) the first of
/// its shorter forms ([`shorter_forms`]) within `room`; (c) the first of its
/// shorter forms within `generic`, else `source` within `generic` (beyond
/// `room` the words that say nothing, such as `Inc.`, go first); (d) its
/// shortest form cut after
/// its last whole word that fits `generic` ([`cut_words`]), keeping at
/// least [`MIN_CUT_WORDS`] words, [`MIN_CHARS`] characters and a word that
/// names someone; else none.
#[must_use]
pub fn place(
    source: &str,
    title: &str,
    room: usize,
    generic: Option<usize>,
) -> (Option<String>, Placed) {
    let beside = title.chars().count() + crate::scan::name::SEPARATOR.len();
    let fits = |s: &str, room: usize| beside + s.chars().count() <= room;
    let chars = source.chars().count();
    let Some(wide) = generic else {
        if fits(source, room) {
            return (Some(source.to_owned()), Placed::Whole);
        }
        return match short_form(source).filter(|short| !short.is_empty() && fits(short, room)) {
            Some(short) => {
                let after = short.chars().count();
                (Some(short), Placed::ShortForm(chars, after))
            }
            None => (None, Placed::LeftOut(chars)),
        };
    };
    let forms = shorter_forms(source);
    let short = |within: usize| {
        forms.iter().find(|form| fits(form, within)).map(|form| {
            let after = form.chars().count();
            (Some(form.clone()), Placed::ShortForm(chars, after))
        })
    };
    if fits(source, room) {
        return (Some(source.to_owned()), Placed::Whole);
    }
    if let Some(placed) = short(room).or_else(|| short(wide)) {
        return placed;
    }
    if fits(source, wide) {
        return (Some(source.to_owned()), Placed::Whole);
    }
    let shortest = forms.last().map_or(source, String::as_str);
    let cut = without_bare_end(&cut_words(shortest, wide.saturating_sub(beside)));
    let words = cut
        .split_whitespace()
        .filter(|word| word.chars().any(char::is_alphanumeric))
        .count();
    if words >= MIN_CUT_WORDS && usable_form(&cut) {
        let after = cut.chars().count();
        return (Some(cut), Placed::Cut(chars, after));
    }
    (None, Placed::LeftOut(chars))
}

/// `text` without the words at its end that have no letter or digit (a
/// dash `–` or `·` left behind when the words after it went), and the
/// connecting words and punctuation that leaves at the end.
fn without_bare_end(text: &str) -> String {
    let mut words: Vec<&str> = text.split_whitespace().collect();
    loop {
        match words.last() {
            Some(last) if !last.chars().any(char::is_alphanumeric) => {
                words.pop();
            }
            _ => break,
        }
        let kept = trim_dangling(&words);
        words.truncate(kept.split_whitespace().count());
    }
    trim_dangling(&words)
}

/// Whether `form`, a shorter form or a cut of a generic title's source, can
/// be the source in a name: [`MIN_CHARS`] characters, a word that names
/// someone ([`has_name`]), and a valid document name that reads back as it
/// is (`.NET Foundation` without its `The` starts with a dot; a cut can
/// leave a `.pdf` at the end), so that the job's manifest, which records
/// it, reads after a restart.
fn usable_form(form: &str) -> bool {
    form.chars().count() >= MIN_CHARS
        && has_name(form)
        && crate::scan::name::validate_name(form).as_deref() == Ok(form)
}

/// `word` in lower case without the punctuation around it.
fn bare(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric() && c != '&')
        .to_lowercase()
}

/// Whether `source` (cleaned) only stands in for a name: brackets of any
/// kind or their escaped forms, a label copied with it (`Source: ...`), one
/// of the words for "no source", or no word that names anyone
/// ([`has_name`]).
#[must_use]
pub fn is_placeholder(source: &str) -> bool {
    let lower = source.to_lowercase();
    // A card number's stars is no name either.
    if source.contains(['<', '>', '[', ']', '{', '}', '*'])
        || lower.contains("&lt;")
        || lower.contains("&gt;")
    {
        return true;
    }
    let label =
        |l: &str| lower.starts_with(l) && lower[l.len()..].trim_start().starts_with(['-', ':']);
    if ["sender", "source", "from", "issuer"]
        .into_iter()
        .any(label)
    {
        return true;
    }
    let whole = lower.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
    NO_SOURCE.contains(&whole) || !has_name(source)
}

/// Whether `text` has a word that is neither a generic word ([`GENERIC`])
/// nor a connecting word ([`DANGLING`]): a word that can name someone.
#[must_use]
pub fn has_name(text: &str) -> bool {
    text.split_whitespace()
        .map(bare)
        .any(|w| !w.is_empty() && !GENERIC.contains(&w.as_str()) && !DANGLING.contains(&w.as_str()))
}

/// Whether every word of `source` (a run of letters and digits) is a word of
/// `page`, the text the model was given: a source is copied from the page,
/// and a name with a word the page does not have was made up (measured:
/// `Home Depot` for an assembly sheet that names no shop) or reworded.
///
/// Both are compared as [`fold`] writes them: compatibility forms joined
/// (a ligature `ﬁ` is `fi`), accents and other combining marks left out,
/// letter case aside, `&` the word `and`. A word the page splits at a line
/// end with a hyphen (`Fed-` / `eral`) is a word of the page whole as well.
/// A word in a script written without spaces between words (Chinese,
/// Japanese, Thai, Lao, Khmer, Myanmar) need only be part of the page's
/// text, its white space left out, since such a page has no word boundaries
/// to compare. A source of connecting words only (`&`, `of the`) names no
/// one and is not on the page.
#[must_use]
pub fn on_page(source: &str, page: &str) -> bool {
    let source = fold(source);
    let wanted: Vec<&str> = words(&source).collect();
    if wanted.iter().all(|w| DANGLING.contains(w)) {
        return false;
    }
    let plain = fold(page);
    let joined = fold(&join_hyphenated(page));
    let known: HashSet<&str> = words(&plain).chain(words(&joined)).collect();
    let mut spaceless: Option<String> = None;
    wanted.iter().all(|word| {
        known.contains(word)
            || (word.chars().any(unspaced)
                && spaceless
                    .get_or_insert_with(|| plain.chars().filter(|c| !c.is_whitespace()).collect())
                    .contains(word))
    })
}

/// The words of `text`: its runs of letters and digits.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
}

/// `text` as [`on_page`] compares it: compatibility decomposition (NFKD:
/// `ﬁ` is `fi`, a fullwidth letter its plain form, `é` an `e` and an
/// accent), without combining marks, in lower case, and `&` as ` and `.
fn fold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for c in text.nfkd().filter(|&c| !is_combining_mark(c)) {
        if c == '&' {
            folded.push_str(" and ");
        } else {
            folded.extend(c.to_lowercase());
        }
    }
    folded
}

/// `text` with a word that a hyphen splits at a line end joined
/// (`Fed-\neral` is `Federal`): a hyphen after a letter or digit, then
/// spaces or tabs, a line break and spaces or tabs, before a letter or digit.
fn join_hyphenated(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut joined = String::with_capacity(text.len());
    let mut at = 0;
    while at < chars.len() {
        let c = chars[at];
        if matches!(c, '-' | '\u{2010}') && at > 0 && chars[at - 1].is_alphanumeric() {
            let mut next = at + 1;
            while next < chars.len() && matches!(chars[next], ' ' | '\t') {
                next += 1;
            }
            if next < chars.len() && chars[next] == '\n' {
                next += 1;
                while next < chars.len() && matches!(chars[next], ' ' | '\t') {
                    next += 1;
                }
                if next < chars.len() && chars[next].is_alphanumeric() {
                    at = next;
                    continue;
                }
            }
        }
        joined.push(c);
        at += 1;
    }
    joined
}

/// Whether `c` is of a script written without spaces between words: Thai,
/// Lao, Myanmar, Khmer, Hiragana, Katakana and the CJK ideographs.
fn unspaced(c: char) -> bool {
    matches!(
        u32::from(c),
        0x0E00..=0x0EFF
            | 0x1000..=0x109F
            | 0x1780..=0x17FF
            | 0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF66..=0xFF9F
            | 0x2_0000..=0x3_FFFF
    )
}

/// `source` within `room` characters, or `None` when what would be left of
/// it is not worth keeping. In order, until it fits:
///
/// 1. as it is;
/// 2. without a subdivision after its first comma (`Department of Labor,
///    Unemployment Insurance Division` becomes `Department of Labor`);
/// 3. without trailing legal forms and department words ([`TRAILING`]),
///    while a name remains ([`has_name`]);
/// 4. cut after its last whole word that fits, without trailing connecting
///    words ([`DANGLING`]) and punctuation: the leading words, which carry
///    the organisation's own name, are kept. At least [`MIN_CUT_WORDS`]
///    words must be left: one word cut from a longer name is a fragment
///    (`Municipal`, `Mountain`).
///
/// A shortened source (steps 2 to 4) must keep [`MIN_CHARS`] characters and
/// a word that names someone ([`has_name`]); otherwise `None`.
#[must_use]
pub fn shorten(source: &str, room: usize) -> Option<String> {
    let fits = |s: &str| s.chars().count() <= room;
    if fits(source) {
        return Some(source.to_owned());
    }
    let useful = |s: &str| s.chars().count() >= MIN_CHARS && has_name(s);
    let mut text = source.split(',').next().unwrap_or(source).trim().to_owned();
    if fits(&text) {
        return useful(&text).then_some(text);
    }
    let mut words: Vec<&str> = text.split_whitespace().collect();
    while words.len() > 1
        && TRAILING.contains(&bare(words[words.len() - 1]).as_str())
        && has_name(&words[..words.len() - 1].join(" "))
    {
        words.pop();
    }
    text = trim_dangling(&words);
    if fits(&text) {
        return useful(&text).then_some(text);
    }
    let cut = cut_words(&text, room);
    (useful(&cut) && cut.split_whitespace().count() >= MIN_CUT_WORDS).then_some(cut)
}

/// The leading whole words of `text` that fit `room` characters, without
/// trailing connecting words ([`DANGLING`]) and punctuation; empty when not
/// even the first word fits.
#[must_use]
pub fn cut_words(text: &str, room: usize) -> String {
    let mut words: Vec<&str> = Vec::new();
    let mut count = 0;
    for word in text.split_whitespace() {
        let more = word.chars().count() + usize::from(!words.is_empty());
        if count + more > room {
            break;
        }
        count += more;
        words.push(word);
    }
    trim_dangling(&words)
}

/// `words` joined, without trailing connecting words ([`DANGLING`]) and
/// trailing punctuation.
fn trim_dangling(words: &[&str]) -> String {
    let mut words = words.to_vec();
    while let Some(last) = words.last() {
        let bare = last.trim_end_matches([',', ';', '-', '.', ':']);
        if bare.is_empty() || DANGLING.contains(&bare.to_lowercase().as_str()) {
            words.pop();
        } else {
            break;
        }
    }
    words
        .join(" ")
        .trim_end_matches([',', ';', '-', '.', ':', ' '])
        .to_owned()
}

#[cfg(test)]
mod tests;
