//! The rule for long digit runs, which the request masks before page text
//! is sent to a name model ([`super::request::prepare`]). A title may hold
//! digits: this rule is not applied to it.
//!
//! A run is [`MIN_RUN`] or more digits in a row, where two digits are in a
//! row if nothing is between them, or only joiners: spaces of any kind (the
//! tab, the no-break space, the narrow no-break space, the thin space and
//! every other Unicode space, but no line break), hyphens and dashes of any
//! kind (and the minus sign), and dots. A slash, a line break, or any other
//! character ends a run. A digit is any character Unicode counts as numeric:
//! the decimal digits of every script, and also other numerals (such as
//! superscripts), so the rule errs towards a run.

/// The fewest digits that make a run.
pub const MIN_RUN: usize = 5;

/// Whether `c` counts as a digit.
#[must_use]
pub fn is_digit(c: char) -> bool {
    c.is_numeric()
}

/// Whether `c` is a line break (which ends a run, though Unicode counts it
/// as white space).
fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

/// Whether `c` may stand between two digits of one run.
#[must_use]
pub fn is_joiner(c: char) -> bool {
    (c.is_whitespace() && !is_line_break(c))
        || matches!(
            c,
            // Hyphens and dashes (Unicode Dash_Punctuation) and the minus.
            '-' | '\u{58a}' | '\u{5be}' | '\u{1400}' | '\u{1806}' | '\u{2010}'
                ..='\u{2015}'
                | '\u{2e17}'
                | '\u{2e1a}'
                | '\u{2e3a}'
                | '\u{2e3b}'
                | '\u{2e40}'
                | '\u{2e5d}'
                | '\u{301c}'
                | '\u{3030}'
                | '\u{30a0}'
                | '\u{fe31}'
                | '\u{fe32}'
                | '\u{fe58}'
                | '\u{fe63}'
                | '\u{ff0d}'
                | '\u{10ead}'
                | '\u{2212}'
                // Dots.
                | '.'
                | '\u{b7}'
                | '\u{2024}'
                | '\u{2027}'
                | '\u{fe52}'
                | '\u{ff0e}'
                | '\u{ff61}'
        )
}

/// The runs of `chars`: each a range of positions from its first digit to
/// just after its last, in order.
#[must_use]
pub fn runs(chars: &[char]) -> Vec<std::ops::Range<usize>> {
    let mut found = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !is_digit(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i;
        let mut digits = 0_usize;
        let mut at = i;
        loop {
            while at < chars.len() && is_digit(chars[at]) {
                digits += 1;
                at += 1;
                end = at;
            }
            let mut next = at;
            while next < chars.len() && is_joiner(chars[next]) {
                next += 1;
            }
            // Joiners continue the run only if a digit follows them.
            if next > at && next < chars.len() && is_digit(chars[next]) {
                at = next;
            } else {
                break;
            }
        }
        if digits >= MIN_RUN {
            found.push(start..end);
        }
        i = end;
    }
    found
}

/// Whether `text` has a run.
#[must_use]
pub fn has_run(text: &str) -> bool {
    !runs(&text.chars().collect::<Vec<_>>()).is_empty()
}

/// `text` with every digit of every run written as `#`.
#[must_use]
pub fn mask(text: &str) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    for run in runs(&chars) {
        for c in &mut chars[run] {
            if is_digit(*c) {
                *c = '#';
            }
        }
    }
    chars.into_iter().collect()
}

#[cfg(test)]
mod tests;
