//! A reading as the consensus sees it: tokens in lines, with the hosted
//! prompt's markers kept as annotations rather than as tokens.
//!
//! The raw reading is cleaned by scand's [`sanitise`] (markup the OCR models
//! emit; one line per non-empty line), then each line is split on whitespace.
//! `<hw>` and `</hw>` are removed wherever they stand (also glued to a word)
//! and mark the tokens between them as handwritten; a passage may run over
//! lines, and one left open runs to the end. A token that holds `[?]` is
//! *unreadable*: it keeps its place in the sequence (so it aligns where the
//! word it stands for is) but votes "unreadable", never a text. Case,
//! punctuation and digits are kept exactly; a token is put in Unicode NFC
//! (canonical composition), so a composed and a decomposed spelling of the
//! same text are one token (the reading files on disk stay as returned).
//!
//! A reading with no token (nothing, or only markers such as `<hw></hw>`) is
//! empty: the consensus treats it as no reading, not as a vote that the page
//! holds nothing.
//!
//! Fill runs are split out of the words ([`split_fill`], with scand's one
//! definition, [`scand::correct::fill`]): within a line, a word that holds a
//! fill run glued to text becomes its text parts and the run, each a token
//! (`Contents.........1` is `Contents`, `.........`, `1`), and a run spread
//! over several words (`. . . .`) is one token. So leader dots, the
//! underscores of a blank and rules are tokens of their own, whatever they
//! are glued to, and the words beside them are compared on their own.

use std::ops::Range;

use scand::correct::fill;
use scand::reader::sanitise::sanitise;
use unicode_normalization::UnicodeNormalization;

/// `w` in Unicode NFC.
pub fn nfc(w: &str) -> String {
    w.nfc().collect()
}

/// The tokens of one line's words `words` with the fill runs split out (see
/// the module docs): each word's text parts and fill runs, in order, a run
/// spread over several words one token (its words joined by single spaces);
/// with each token the range of `words` it comes from. A line with no fill
/// run is its words, unchanged.
pub fn split_fill<S: AsRef<str>>(words: &[S]) -> Vec<(String, Range<usize>)> {
    if !fill::has_fill(words) {
        return words.iter().enumerate().map(|(i, w)| (w.as_ref().to_owned(), i..i + 1)).collect();
    }
    fill::parts(words).iter().map(|p| (p.text(words).into_owned(), p.words.clone())).collect()
}

use crate::prompt::{HW_CLOSE, HW_OPEN, UNREADABLE};

/// One token of a reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tok {
    pub text: String,
    /// Inside a `<hw>` passage.
    pub hw: bool,
    /// Holds the `[?]` marker.
    pub unreadable: bool,
    /// On a line that [`crate::rows`] joined from two or more of the
    /// reader's lines: the line's composition (which words share a row) came
    /// from other readers' lines, not from this reader.
    pub rebuilt: bool,
}

impl Tok {
    /// A plain token of `text` (NFC), unreadable when it holds `[?]`.
    pub fn plain(text: &str) -> Self {
        Self { text: nfc(text), hw: false, unreadable: text.contains(UNREADABLE), rebuilt: false }
    }
}

/// A reading's tokens and its lines (ranges of tokens, in order, tiling them;
/// no empty line).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reading {
    pub toks: Vec<Tok>,
    pub lines: Vec<Range<usize>>,
}

const OPEN: &str = " \u{1}open\u{1} ";
const CLOSE: &str = " \u{1}close\u{1} ";

impl Reading {
    /// Parse a raw reading (see the module docs).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let clean = sanitise(raw).map_err(|e| e.to_string())?;
        let mut out = Self::default();
        let mut hw = false;
        let mut words: Vec<String> = Vec::new();
        let mut marks: Vec<bool> = Vec::new();
        for line in clean.lines() {
            let start = out.toks.len();
            let marked = line.replace(HW_OPEN, OPEN).replace(HW_CLOSE, CLOSE);
            words.clear();
            marks.clear();
            for word in marked.split_whitespace() {
                match word {
                    "\u{1}open\u{1}" => hw = true,
                    "\u{1}close\u{1}" => hw = false,
                    w => {
                        words.push(nfc(w));
                        marks.push(hw);
                    }
                }
            }
            for (text, from) in split_fill(&words) {
                out.toks.push(Tok { hw: marks[from.start], ..Tok::plain(&text) });
            }
            if out.toks.len() > start {
                out.lines.push(start..out.toks.len());
            }
        }
        Ok(out)
    }

    /// A reading from plain lines (no markers), for tests and for Vision's
    /// words.
    pub fn from_lines<S: AsRef<str>>(lines: &[S]) -> Self {
        let mut out = Self::default();
        for l in lines {
            let start = out.toks.len();
            let words: Vec<String> = l.as_ref().split_whitespace().map(nfc).collect();
            out.toks.extend(split_fill(&words).iter().map(|(t, _)| Tok::plain(t)));
            if out.toks.len() > start {
                out.lines.push(start..out.toks.len());
            }
        }
        out
    }

    pub fn texts(&self) -> Vec<&str> {
        self.toks.iter().map(|t| t.text.as_str()).collect()
    }

    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    /// Whether token `i` is the first of its line.
    pub fn starts_line(&self, i: usize) -> bool {
        self.lines.binary_search_by(|l| l.start.cmp(&i)).is_ok()
    }

    /// The line of each token.
    pub fn line_of(&self) -> Vec<usize> {
        let mut out = vec![0; self.toks.len()];
        for (k, l) in self.lines.iter().enumerate() {
            for i in l.clone() {
                out[i] = k;
            }
        }
        out
    }

    /// The tokens `keep` as a reading of their own, lines as in this one (a
    /// line keeps the tokens of it that are kept). `keep` is increasing, or a
    /// re-ordering of whole lines ([`crate::consensus::Placed::order`]).
    #[must_use]
    pub fn subset(&self, keep: &[usize]) -> Self {
        let line = self.line_of();
        let mut out = Self::default();
        let mut last: Option<usize> = None;
        for &i in keep {
            if last != Some(line[i]) {
                out.lines.push(out.toks.len()..out.toks.len());
                last = Some(line[i]);
            }
            out.toks.push(self.toks[i].clone());
            if let Some(l) = out.lines.last_mut() {
                l.end = out.toks.len();
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_become_annotations() {
        let r = Reading::parse("Total: <hw>$12.50\nPaid</hw> by [?] card\n\n**Note** x[?]y").unwrap();
        let texts = r.texts();
        assert_eq!(texts, ["Total:", "$12.50", "Paid", "by", "[?]", "card", "Note", "x[?]y"]);
        let hw: Vec<bool> = r.toks.iter().map(|t| t.hw).collect();
        assert_eq!(hw, [false, true, true, false, false, false, false, false]);
        let unreadable: Vec<usize> = (0..r.len()).filter(|&i| r.toks[i].unreadable).collect();
        assert_eq!(unreadable, [4, 7]);
        assert_eq!(r.lines, [0..2, 2..6, 6..8]);
        assert!(r.starts_line(2) && !r.starts_line(3));
    }

    #[test]
    fn an_open_passage_runs_on_and_marker_only_lines_vanish() {
        let r = Reading::parse("a <hw>\n</hw>\nb <hw>c\nd").unwrap();
        assert_eq!(r.texts(), ["a", "b", "c", "d"]);
        assert_eq!(r.lines, [0..1, 1..3, 3..4]);
        assert!(r.toks[2].hw && r.toks[3].hw && !r.toks[1].hw);
        // Markers only: an empty reading.
        assert!(Reading::parse("<hw></hw>").unwrap().is_empty());
    }

    #[test]
    fn tokens_are_compared_in_nfc() {
        let composed = Reading::parse("caf\u{e9}").unwrap();
        let decomposed = Reading::parse("cafe\u{301}").unwrap();
        assert_eq!(composed.texts(), decomposed.texts());
        // Full-width digits are not folded (NFC is not NFKC).
        assert_eq!(Reading::parse("\u{ff11}").unwrap().texts(), ["\u{ff11}"]);
    }

    #[test]
    fn fill_runs_are_split_out_of_their_words() {
        let r = Reading::parse("Contents.........1\nGlossary . . . . 9\nName:______ <hw>Date:___</hw>\nwait... now").unwrap();
        assert_eq!(
            r.texts(),
            ["Contents", ".........", "1", "Glossary", ". . . .", "9", "Name:", "______", "Date:", "___", "wait", "...", "now"]
        );
        assert_eq!(r.lines, [0..3, 3..6, 6..10, 10..13]);
        // A split token keeps its word's handwriting mark.
        let hw: Vec<bool> = r.toks.iter().map(|t| t.hw).collect();
        assert_eq!(hw[6..10], [false, false, true, true]);
        // Masks, two dots and words with no fill run stay whole.
        assert_eq!(Reading::parse("***-**-0418 end.. x-y").unwrap().texts(), ["***-**-0418", "end..", "x-y"]);
        // Bullets mask digits: never split out.
        assert_eq!(
            Reading::parse("Card \u{2022}\u{2022}\u{2022}\u{2022}1234").unwrap().texts(),
            ["Card", "\u{2022}\u{2022}\u{2022}\u{2022}1234"]
        );
        // A run never spans lines.
        assert_eq!(Reading::from_lines(&["a .", ". b"]).texts(), ["a", ".", ".", "b"]);
        assert_eq!(Reading::from_lines(&["Total-.-.-5"]).texts(), ["Total", "-.-.-", "5"]);
    }

    #[test]
    fn a_subset_keeps_its_lines() {
        let r = Reading::parse("a b\nc d\ne").unwrap();
        let s = r.subset(&[1, 2, 4]);
        assert_eq!(s.texts(), ["b", "c", "e"]);
        assert_eq!(s.lines, [0..1, 1..2, 2..3]);
    }
}
