//! Which digits a title may hold: the identifiers of official forms,
//! notices and letters printed as such near the top of the page
//! (`Notice CP2000`, `Letter 5071C`, `Form 1099-INT`, `Form W-2`,
//! `Schedule K-1`, `Form 1098`), and nothing else.
//!
//! The rule, applied to the text that was sent to the model (masked and cut,
//! [`super::request::prepare`]):
//!
//! 1. The **top region** is the first [`TOP_LINES`] lines of that text, and
//!    at most its first [`TOP_CHARS`] characters.
//! 2. A **label** there is one of the words of [`KEYWORDS`] (`Form`,
//!    `Notice`, `Letter`, `Schedule`, `Publication`, in any case, as a whole
//!    word), followed after white space by an **identifier**: one token of
//!    ASCII letters and digits, with at most two single hyphens inside it,
//!    at most [`MAX_ID_CHARS`] characters, holding at least one digit and at
//!    most [`MAX_ID_DIGITS`] digits (so never a masked run, whose digits are
//!    `#`). Brackets and punctuation around the token are not part of it.
//! 3. A title may hold a word with a digit in it (any character Unicode
//!    counts as numeric) only if that word, without the punctuation around
//!    it and compared without regard to case, is one of those identifiers. Every other digit in a title refuses the title, as
//!    does a run of 5 or more digits ([`super::digits`]) whatever it is made
//!    of, so two identifiers next to each other cannot make a long number.
//!
//! So an account, card, phone or tax-id number, an amount, a date, a street
//! number or a year cannot reach a file name, even when the page puts it
//! near the top, unless it is printed right after one of the keywords; and
//! a name with a digit in it (`7-Eleven`) makes the title refused, and the
//! document gets the default name.

/// The lines of the sent text that are looked at for labels.
pub const TOP_LINES: usize = 30;

/// The characters of the sent text that are looked at for labels.
pub const TOP_CHARS: usize = 1200;

/// The longest identifier, in characters.
pub const MAX_ID_CHARS: usize = 12;

/// The most digits an identifier holds.
pub const MAX_ID_DIGITS: usize = 4;

/// The words that make the next token a label's identifier.
pub const KEYWORDS: [&str; 5] = ["form", "notice", "letter", "schedule", "publication"];

/// The identifiers the top region of `page` labels, in upper case, in the
/// order they appear, each once.
#[must_use]
pub fn identifiers(page: &str) -> Vec<String> {
    let top: String = page
        .lines()
        .take(TOP_LINES)
        .collect::<Vec<_>>()
        .join("\n")
        .chars()
        .take(TOP_CHARS)
        .collect();
    let words: Vec<&str> = top.split_whitespace().collect();
    let mut found: Vec<String> = Vec::new();
    for pair in words.windows(2) {
        let keyword = trim_punctuation(pair[0]).to_ascii_lowercase();
        if !KEYWORDS.contains(&keyword.as_str()) {
            continue;
        }
        let token = trim_punctuation(pair[1]);
        if is_identifier(token) {
            let id = normalise(token);
            if !found.contains(&id) {
                found.push(id);
            }
        }
    }
    found
}

/// Whether every word of `title` that holds a digit is one of `allowed`
/// (from [`identifiers`]).
#[must_use]
pub fn digits_are_labels(title: &str, allowed: &[String]) -> bool {
    title
        .split_whitespace()
        .filter(|word| word.chars().any(super::digits::is_digit))
        .all(|word| {
            let token = trim_punctuation(word);
            is_identifier(token) && allowed.contains(&normalise(token))
        })
}

/// `word` without the brackets, quotes and punctuation around it.
fn trim_punctuation(word: &str) -> &str {
    word.trim_matches(|c: char| {
        matches!(
            c,
            '(' | ')' | '[' | ']' | '{' | '}' | ',' | '.' | ';' | ':' | '"' | '\'' | '!' | '?'
        ) || c.is_whitespace()
    })
}

/// Whether `token` has the shape of an identifier (rule 2 of the module
/// documentation).
fn is_identifier(token: &str) -> bool {
    let chars: Vec<char> = token.chars().collect();
    let digits = chars.iter().filter(|c| c.is_ascii_digit()).count();
    let hyphens = chars.iter().filter(|&&c| c == '-').count();
    !chars.is_empty()
        && chars.len() <= MAX_ID_CHARS
        && (1..=MAX_ID_DIGITS).contains(&digits)
        && hyphens <= 2
        && chars.iter().all(|&c| c.is_ascii_alphanumeric() || c == '-')
        && chars.first() != Some(&'-')
        && chars.last() != Some(&'-')
        && !token.contains("--")
}

/// `token` in one case, for comparison.
fn normalise(token: &str) -> String {
    token.to_ascii_uppercase()
}

#[cfg(test)]
mod tests;
