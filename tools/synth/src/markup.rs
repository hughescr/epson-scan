//! Words of a reading or of a truth text, with the markup that readers emit taken out.
//!
//! A model reader answers a plain transcription with Markdown headings (`## `), list markers, `**bold**`,
//! table pipes and HTML tables (`<table><tr><td>`). None of that is printed text, so none of it may count as
//! an error: [`words`] is applied to the truth and to the reading alike and the scorer compares the words.
//!
//! This is a superset of `scand::reader::sanitise`, the cleaner the daemon applies to model readings
//! (HTML tags, paired bold wrappers): the scorer also has to take out the Markdown that the daemon leaves in
//! place because the page aligner copes with a stray token (heading and quote markers, list markers, table
//! pipes and separator rows, character entities, `\$`). The crate does not depend on `scand` (a macOS-only
//! crate with its own framework dependencies) for one function whose rules differ anyway, so the rules that
//! the scorer needs are written out here.
//!
//! Rules, in order:
//!
//! - an HTML tag (`<` then a letter or `/`, up to the next `>`, at most [`MAX_TAG`] bytes) becomes a space;
//!   a `<` that is not closed within that is text, so `a < b` and `x<5` stay;
//! - the entities `&amp; &lt; &gt; &quot; &#39; &nbsp;` are decoded (once: `&amp;lt;` is `&lt;`) and `\$` is `$`;
//! - on each line, a run of `#` followed by a space, then each of the markers `> `, `- `, `* ` and `+ ` (once,
//!   in that order), are removed from the start of the line;
//! - a word is split off at whitespace; pipes at either end are removed; a word that is nothing but pipes, or
//!   three or more of `-`, `:` and `|` (a table separator row), is dropped;
//! - a `**` or `__` at the start or the end of a word is removed when the character next to it is not the
//!   marker character itself, so a run of masking stars (`************1234`) is kept whole.

/// The longest tag, in bytes, that is removed.
pub const MAX_TAG: usize = 1000;

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('<') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        let opens = tail.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '/');
        match tail.find('>').filter(|&e| opens && e < MAX_TAG) {
            Some(e) => {
                out.push(' ');
                rest = &tail[e + 1..];
            }
            None => {
                out.push('<');
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}

const ENTITIES: [(&str, &str); 6] =
    [("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&#39;", "'"), ("&nbsp;", " ")];

fn decode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find(['&', '\\']) {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        if let Some((e, c)) = ENTITIES.iter().find(|(e, _)| tail.starts_with(e)) {
            out.push_str(c);
            rest = &tail[e.len()..];
        } else if let Some(t) = tail.strip_prefix("\\$") {
            out.push('$');
            rest = t;
        } else {
            out.push_str(&tail[..1]);
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    out
}

fn strip_emphasis(w: &str) -> &str {
    let mut w = w;
    for m in ["**", "__"] {
        let mark = m.chars().next().unwrap_or('*');
        if let Some(rest) = w.strip_prefix(m)
            && rest.chars().next().is_some_and(|c| c != mark)
        {
            w = rest;
        }
        if let Some(rest) = w.strip_suffix(m)
            && rest.chars().next_back().is_some_and(|c| c != mark)
        {
            w = rest;
        }
    }
    w
}

fn is_separator(t: &str) -> bool {
    t.len() >= 3 && t.chars().all(|c| matches!(c, '-' | ':' | '|'))
}

/// The words of `text` with the markup of the module's rules removed.
pub fn words(text: &str) -> Vec<String> {
    let clean = decode(&strip_tags(text));
    let mut out = Vec::new();
    for line in clean.lines() {
        let mut l = line.trim_start();
        let hashes = l.chars().take_while(|&c| c == '#').count();
        if hashes > 0 && l[hashes..].starts_with(' ') {
            l = l[hashes..].trim_start();
        }
        for m in ["> ", "- ", "* ", "+ "] {
            if let Some(r) = l.strip_prefix(m) {
                l = r;
            }
        }
        for tok in l.split_whitespace() {
            let t = tok.trim_matches('|');
            if t.is_empty() || is_separator(t) {
                continue;
            }
            let t = strip_emphasis(t);
            if !t.is_empty() {
                out.push(t.to_string());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> String {
        words(s).join(" ")
    }

    #[test]
    fn plain_text_is_split_at_whitespace() {
        assert_eq!(words("  Total   1,108.442\n\n ref  "), ["Total", "1,108.442", "ref"]);
        assert!(words("").is_empty() && words(" \n\t ").is_empty());
    }

    #[test]
    fn html_tables_and_tags_are_taken_out() {
        assert_eq!(w("<table><tr><td>Item</td><td>Qty</td></tr><tr><td>Nut</td><td>12</td></tr></table>"), "Item Qty Nut 12");
        assert_eq!(w("a<br>b<br/>c <p class=\"x\">d</p>"), "a b c d");
        assert_eq!(w("<TD>Up</TD>"), "Up");
    }

    #[test]
    fn a_less_than_sign_that_opens_no_tag_is_text() {
        assert_eq!(w("a < b and x<5 and 3 <4"), "a < b and x<5 and 3 <4");
        assert_eq!(w("<account number>"), "", "a bracketed name looks like a tag and goes, as in the truth it is compared with");
        let long = format!("<a {}", "x".repeat(MAX_TAG + 5));
        assert_eq!(w(&long).split(' ').next(), Some("<a"), "an unclosed tag runs to the limit at most");
    }

    #[test]
    fn markdown_markers_and_pipes_are_taken_out() {
        assert_eq!(
            w("## Heading 2\n- item one\n* item two\n+ item three\n> quoted\n> - both"),
            "Heading 2 item one item two item three quoted both"
        );
        assert_eq!(w("| Name | Qty |\n|---|:---:|\n| Nut | 12 |"), "Name Qty Nut 12");
        assert_eq!(w("**Total** __due__ 5"), "Total due 5");
        assert_eq!(w("**Total due:** $5"), "Total due: $5");
    }

    #[test]
    fn text_that_looks_a_little_like_markup_stays() {
        // no space after the hashes, no marker space, a single star, a dash inside a word, a short rule or lone dash
        assert_eq!(w("#12 -5 *note a-b -- 5 - 3"), "#12 -5 *note a-b -- 5 - 3");
        // masking stars are a run of stars, not bold markers
        assert_eq!(w("ref ************1234 **** x"), "ref ************1234 **** x");
        assert_eq!(w("2 ** 3"), "2 ** 3");
    }

    #[test]
    fn entities_and_escaped_dollars_are_decoded_once() {
        assert_eq!(w("AT&amp;T &lt;b&gt; &quot;q&quot; it&#39;s a&nbsp;b \\$5"), "AT&T <b> \"q\" it's a b $5");
        assert_eq!(w("&amp;lt;"), "&lt;");
        assert_eq!(w("R&D & co \\n"), "R&D & co \\n");
    }

    #[test]
    fn truth_wrapped_in_markup_has_the_same_words() {
        let truth = "Invoice 1,108.442\nTotal $53.30 & tax\nref ************1234 PAID";
        let wrapped = "## Invoice 1,108.442\n\n- Total \\$53.30 &amp; tax\n<table><tr><td>ref</td><td>************1234</td><td>**PAID**</td></tr></table>";
        assert_eq!(words(wrapped), words(truth));
        let piped = "| Invoice | 1,108.442 |\n|---|---|\n| Total | $53.30 | & | tax |\n| ref | ************1234 | PAID |";
        assert_eq!(words(piped), words(truth));
    }

    #[test]
    fn idempotent_on_its_own_output() {
        let once = w("## A **b** <td>c</td> | d | &amp; e");
        assert_eq!(w(&once), once);
    }
}
