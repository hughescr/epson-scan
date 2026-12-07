//! Numbers computed from page text while a PDF is analysed. The text itself
//! is only ever held in memory for the duration of one call; what leaves this
//! module is counts and one yes/no per keyword group.

/// Keyword groups looked for on page 1. Matching is case-insensitive and
/// anchored on a word start, so `tax` matches `taxes` but not `syntax`.
pub const KEYWORD_GROUPS: [(&str, &[&str]); 9] = [
    ("kw_statement", &["statement"]),
    ("kw_invoice", &["invoice", "purchase order", "packing slip"]),
    ("kw_tax", &["tax", "w-2", "1099", "1040", "irs", "internal revenue"]),
    ("kw_receipt", &["receipt", "thank you for your purchase"]),
    ("kw_bill", &["bill", "amount due", "total due", "balance due", "payment due", "due date"]),
    ("kw_account", &["account number", "account no", "acct", "account #", "member id"]),
    ("kw_policy", &["policy number", "policy no", "insurance", "coverage", "premium"]),
    ("kw_notice", &["notice", "dear ", "reminder", "sincerely"]),
    ("kw_letter", &["re:", "enclosed", "to whom it may concern", "yours truly", "regards"]),
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextStats {
    /// Characters that are not whitespace.
    pub chars: u32,
    pub digits: u32,
    /// `$`, euro, pound and yen signs.
    pub currency: u32,
    pub lines: u32,
    /// Lines that look like table rows (see [`is_tabular`]).
    pub tabular_lines: u32,
}

impl TextStats {
    pub fn add(&mut self, o: TextStats) {
        self.chars += o.chars;
        self.digits += o.digits;
        self.currency += o.currency;
        self.lines += o.lines;
        self.tabular_lines += o.tabular_lines;
    }
}

pub fn stats(text: &str) -> TextStats {
    let mut s = TextStats::default();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        s.lines += 1;
        for ch in line.chars() {
            if ch.is_whitespace() {
                continue;
            }
            s.chars += 1;
            if ch.is_ascii_digit() {
                s.digits += 1;
            } else if matches!(ch, '$' | '\u{20ac}' | '\u{a3}' | '\u{a5}') {
                s.currency += 1;
            }
        }
        if is_tabular(line) {
            s.tabular_lines += 1;
        }
    }
    s
}

fn is_numeric_token(t: &str) -> bool {
    t.chars().any(|c| c.is_ascii_digit()) && t.chars().all(|c| c.is_ascii_digit() || "$.,-()%/\u{20ac}\u{a3}\u{a5}+".contains(c))
}

/// `1,234.56` or `45.00`: digits, a decimal point and exactly two decimals.
fn is_money_token(t: &str) -> bool {
    let t = t.trim_matches(|c| "$\u{20ac}\u{a3}\u{a5}()-+".contains(c));
    match t.rsplit_once('.') {
        Some((whole, frac)) => {
            frac.len() == 2
                && frac.chars().all(|c| c.is_ascii_digit())
                && !whole.is_empty()
                && whole.chars().all(|c| c.is_ascii_digit() || c == ',')
        }
        None => false,
    }
}

/// A line "looks tabular" when it carries at least three numeric tokens, or two
/// numeric tokens one of which is an amount with two decimals.
pub fn is_tabular(line: &str) -> bool {
    let nums: Vec<&str> = line.split_whitespace().filter(|t| is_numeric_token(t)).collect();
    nums.len() >= 3 || (nums.len() >= 2 && nums.iter().any(|t| is_money_token(t)))
}

fn contains_word_start(hay: &str, needle: &str) -> bool {
    let mut from = 0;
    while let Some(i) = hay[from..].find(needle) {
        let at = from + i;
        if hay[..at].chars().next_back().is_none_or(|c| !c.is_alphanumeric()) {
            return true;
        }
        from = at + needle.len().max(1);
        while from < hay.len() && !hay.is_char_boundary(from) {
            from += 1;
        }
    }
    false
}

/// Bit `i` is set when keyword group `i` of [`KEYWORD_GROUPS`] appears in `text`.
pub fn keyword_mask(text: &str) -> u16 {
    let lower = text.to_lowercase();
    let mut mask = 0u16;
    for (i, (_, needles)) in KEYWORD_GROUPS.iter().enumerate() {
        if needles.iter().any(|n| contains_word_start(&lower, n)) {
            mask |= 1 << i;
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_digits_currency_and_tables() {
        let s = stats("Date Description Amount\n01/05 Coffee 4.50 120.00\nTotal $1,234.56\n\n");
        assert_eq!(s.lines, 3);
        assert_eq!(s.currency, 1);
        assert_eq!(s.tabular_lines, 1);
        assert_eq!(s.digits, 4 + 3 + 5 + 6);
    }

    #[test]
    fn prose_with_one_number_is_not_tabular() {
        assert!(!is_tabular("See page 3 of the report"));
        assert!(is_tabular("1 2 3"));
        assert!(is_tabular("Payment 12.00 on 05"));
    }

    #[test]
    fn keywords_need_a_word_start() {
        let m = keyword_mask("Your Account Number and the TAXES owed; syntax errors");
        let has = |name: &str| m & (1 << KEYWORD_GROUPS.iter().position(|(n, _)| *n == name).unwrap()) != 0;
        assert!(has("kw_account"));
        assert!(has("kw_tax"));
        assert!(!has("kw_invoice"));
        assert_eq!(keyword_mask("syntax only"), 0);
    }
}
