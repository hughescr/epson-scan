//! The reading check: Vision reads the drawing of a stored page picture,
//! and must find there the words it found on the scan.
//!
//! The pixel guard ([`super::guard`]) measures how far the drawing is from
//! the scan; this check measures what matters in an archive: whether the
//! words read the same. Each word of the scan (its box, and the texts it may
//! be read as: Vision's reading of the scan and the text layer's) is
//! matched with the words Vision reads on the drawing whose boxes overlap
//! it: one of them reads the same, or several side by side read the same
//! together, or one of them reads the same as several words of the scan
//! side by side. A word not read the same at its place is then looked for
//! near it, in its line or the next one up or down and a few word widths
//! across ([`near`]), among the drawing's words no word of the scan read the
//! same at its place, each taken for one word of the scan at most
//! ([`Reading::Nearby`]: Vision put the word's box in the next line or
//! column of a dense table). A word is *changed* when words are read at its
//! place but none of these match, and *unread* when nothing is read there
//! nor the same near it. Apart from that, the digit words of the scan and
//! of the drawing are compared as two multisets of folded strings
//! ([`Agreement::digit_strings_missing`]): an unread digit word whose string
//! the drawing lacks, while the drawing has a digit string the scan lacks
//! that no changed word accounts for, was read differently somewhere else
//! (Vision moved its box), and counts as changed
//! ([`Agreement::digits_moved`]).
//!
//! Texts are compared [`fold`]ed: characters that print alike (0 O o D Q,
//! 1 I l, `rn` and `m`, ...) count as the same, since Vision swaps them
//! reading the same scan twice; any other change of a character, a
//! character more or less, or two swapped is a change. In a word with a
//! digit, the comma, the full stop and the dashes stay themselves: there
//! they are a decimal point, a thousands separator or a minus sign.
//!
//! A changed word with a digit fails the page ([`Bounds::max_digits_changed`]:
//! an amount, a date or an account number must never read differently).
//! Other words, and words with digits that Vision did not read at all on the
//! drawing, may miss up to a bound measured on faithful drawings: Vision does
//! not read the same picture twice exactly alike (on faithful drawings it
//! drops a lone page number, or a word under a stamp), and a word gone from
//! the drawing is a large change that the pixel guard sees. Digit words not
//! read at all are held to the bound's fixed allowance
//! ([`Bounds::max_missed_free`]) whatever the page's word count.
//!
//! Counts and per-word verdicts (no text) leave this module ([`Agreement`],
//! [`Verdict`]); the words never do.

use std::fmt;
use std::sync::atomic::AtomicBool;

use crate::vision;

/// A word Vision read on a drawing: its box in page pixels and its text.
#[derive(Clone, PartialEq)]
pub struct Word {
    /// Left edge.
    pub x: f64,
    /// Top edge.
    pub y: f64,
    /// Width.
    pub width: f64,
    /// Height.
    pub height: f64,
    /// What was read.
    pub text: String,
}

/// No text: words are page content.
impl fmt::Debug for Word {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Word({} chars)", self.text.chars().count())
    }
}

/// A word of the scan: its box in page pixels and the texts it may be read
/// as (the first is the text layer's).
#[derive(Clone, PartialEq)]
pub struct Expected {
    /// Left edge.
    pub x: f64,
    /// Top edge.
    pub y: f64,
    /// Width.
    pub width: f64,
    /// Height.
    pub height: f64,
    /// The readings that count as the same word.
    pub texts: Vec<String>,
}

/// No text: words are page content.
impl fmt::Debug for Expected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Expected({} readings)", self.texts.len())
    }
}

/// How one word of the scan reads on the drawing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reading {
    /// The same, at its place.
    Same,
    /// The same, by a word of the drawing near its place ([`near`]) that no
    /// other word of the scan reads as: Vision drew the word's box on the
    /// drawing in the next line or column.
    Nearby,
    /// Differently: words are read at its place, none the same, and none
    /// near it.
    Changed,
    /// Not at all: nothing is read at its place, nor the same near it.
    Unread,
}

impl Reading {
    /// Read the same, at its place or near it.
    #[must_use]
    pub fn is_same(self) -> bool {
        matches!(self, Self::Same | Self::Nearby)
    }
}

/// How Vision's reading of a drawing agrees with its reading of the scan:
/// counts only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Agreement {
    /// Words of the scan checked.
    pub words: usize,
    /// Of those, the ones not read the same on the drawing (changed or
    /// unread).
    pub missed: usize,
    /// Of those read the same, the ones read the same only near their place
    /// ([`Reading::Nearby`]).
    pub nearby: usize,
    /// Words of the scan with a digit.
    pub digits: usize,
    /// Of those, the ones read differently on the drawing (at their place,
    /// or moved: [`Agreement::digits_moved`]).
    pub digits_changed: usize,
    /// Of the changed ones, those not read at their place whose digit
    /// string the drawing lacks, matched with digit strings of the drawing
    /// that the scan lacks and no word read differently at its place
    /// accounts for: read differently, with the box elsewhere.
    pub digits_moved: usize,
    /// Of those, the ones not read at all on the drawing.
    pub digits_unread: usize,
    /// The digit words of the scan and of the drawing compared as two
    /// multisets of [`fold`]ed strings, wherever they are on the page: the
    /// scan's that the drawing does not have.
    pub digit_strings_missing: usize,
    /// And the drawing's that the scan does not have.
    pub digit_strings_extra: usize,
}

impl Agreement {
    /// Whether the drawing reads close enough to the scan: no more digit
    /// words read differently than the bound, no more digit words unread
    /// than its fixed allowance, and no more words missed than the
    /// allowance or the share.
    #[must_use]
    pub fn passes(&self, bounds: &Bounds) -> bool {
        #[allow(clippy::cast_precision_loss)]
        let share = self.missed as f64 / self.words.max(1) as f64;
        self.digits_changed <= bounds.max_digits_changed
            && self.digits_unread <= bounds.max_missed_free
            && (self.missed <= bounds.max_missed_free || share <= bounds.max_missed_share)
    }
}

impl fmt::Display for Agreement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let moved = match self.digits_moved {
            0 => String::new(),
            n => format!(" ({n} of them away from their place)"),
        };
        write!(
            f,
            "{} of {} words not read the same ({} read the same only near their place); of {} \
             with digits, {} read differently{moved} and {} not read; digit strings missing {}, \
             extra {}",
            self.missed,
            self.words,
            self.nearby,
            self.digits,
            self.digits_changed,
            self.digits_unread,
            self.digit_strings_missing,
            self.digit_strings_extra
        )
    }
}

/// How Vision's reading of a drawing agrees with its reading of the scan:
/// the counts, and how each word of the scan reads (no text), for weighing
/// two drawings' readings word by word ([`super::Inconclusive`]) and for
/// the places of the words to repair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// The counts.
    pub agreement: Agreement,
    /// How each word of the scan reads on the drawing, in the scan's order
    /// (a digit word moved and read differently is [`Reading::Changed`]).
    pub readings: Vec<Reading>,
    /// Whether each word of the scan has a digit.
    pub digits: Vec<bool>,
}

impl Verdict {
    /// Whether `other` reads no word better than `self`: every word `self`
    /// does not read the same, `other` does not either, and every digit
    /// word `self` reads differently, `other` reads differently too. `false`
    /// for verdicts of different pages.
    #[must_use]
    pub fn none_better_in(&self, other: &Verdict) -> bool {
        self.readings.len() == other.readings.len()
            && self.digits.len() == self.readings.len()
            && self
                .readings
                .iter()
                .zip(&other.readings)
                .zip(&self.digits)
                .all(|((&a, &b), &digit)| {
                    (a.is_same() || !b.is_same())
                        && (!digit || a != Reading::Changed || b == Reading::Changed)
                })
    }
}

/// What a drawing's reading must reach.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    /// Words with a digit that may read differently.
    pub max_digits_changed: usize,
    /// Words that may be missed (changed or unread) whatever the page's word
    /// count.
    pub max_missed_free: usize,
    /// Beyond those, the share of the page's words that may.
    pub max_missed_share: f64,
}

/// The overlap of two boxes, as a share of the smaller one's area.
fn overlap(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    let w = (a.0 + a.2).min(b.0 + b.2) - a.0.max(b.0);
    let h = (a.1 + a.3).min(b.1 + b.3) - a.1.max(b.1);
    if w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let smaller = (a.2 * a.3).min(b.2 * b.3);
    if smaller <= 0.0 {
        return 0.0;
    }
    w * h / smaller
}

/// Boxes that overlap by at least this share of the smaller are the same
/// place.
const SAME_PLACE: f64 = 0.3;

fn has_digit(text: &str) -> bool {
    text.chars().any(|c| c.is_ascii_digit())
}

/// The Latin letter a Cyrillic or Greek letter of the same glyph stands
/// for (Vision reads a Latin `T` or `Y` as Cyrillic now and then); any other
/// character as it is.
fn latin(c: char) -> char {
    match c {
        'А' | 'Α' => 'A',
        'В' | 'Β' => 'B',
        'Е' | 'Ε' => 'E',
        'К' | 'Κ' => 'K',
        'М' | 'Μ' => 'M',
        'Н' | 'Η' => 'H',
        'О' | 'Ο' => 'O',
        'Р' | 'Ρ' => 'P',
        'С' => 'C',
        'Т' | 'Τ' => 'T',
        'Х' | 'Χ' => 'X',
        'У' | 'Υ' => 'Y',
        'І' | 'Ι' => 'I',
        'Ζ' => 'Z',
        'Ν' => 'N',
        'а' => 'a',
        'е' => 'e',
        'о' | 'ο' => 'o',
        'р' => 'p',
        'с' => 'c',
        'х' => 'x',
        'у' => 'y',
        'і' => 'i',
        'ј' => 'j',
        'ѕ' => 's',
        other => other,
    }
}

/// The class of a character that prints like others ([`fold`]): one
/// character stands for the class. In a word with a digit (`digits`) the
/// comma, the full stop and the dashes are themselves.
fn fold_char(c: char, digits: bool) -> char {
    match latin(c) {
        ',' | '\u{2013}' | '\u{2014}' if digits => c,
        'O' | 'o' | 'D' | 'Q' => '0',
        'I' | 'l' | '|' | '!' | 'i' => '1',
        'S' | 's' => '5',
        'B' => '8',
        'Z' | 'z' => '2',
        'G' | 'b' => '6',
        'g' | 'q' => '9',
        'C' => 'c',
        'V' => 'v',
        'W' => 'w',
        'X' => 'x',
        ',' => '.',
        '`' | '\u{2018}' | '\u{2019}' => '\'',
        '\u{2013}' | '\u{2014}' => '-',
        other => other,
    }
}

/// `text` with the characters that print alike folded into one class each,
/// so that two readings that differ only by such substitutions fold to the
/// same string: `rn` and `m`, `vv` and `w`, `cl` and `d`; then 0 O o D Q;
/// 1 I l | ! i; 5 S s; 8 B; 2 Z z; 6 G b; 9 g q; the letters whose capital
/// is the small one larger (c v w x; o s z above); `.` and `,` and the
/// hyphen and dashes, except in a word with a digit (an amount's decimal
/// point and separators, a minus sign); the apostrophes and backquote; and
/// a Cyrillic or Greek letter drawn as a Latin one is that letter. Anything
/// else (`8` and `3`, `1` and `7`, `6` and `0`, a character more or less,
/// two characters swapped) still differs. See DESIGN.md, "Look-alike
/// folding", for the measurements behind the classes.
#[must_use]
pub fn fold(text: &str) -> String {
    let digits = has_digit(text);
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let pair = match (c, chars.peek()) {
            ('r', Some('n')) => Some('m'),
            ('v', Some('v')) | ('V', Some('V')) => Some('w'),
            ('c', Some('l' | 'I' | '|')) => Some('d'),
            _ => None,
        };
        match pair {
            Some(one) => {
                chars.next();
                out.push(one);
            }
            None => out.push(fold_char(c, digits)),
        }
    }
    out
}

/// Compare the scan's words `expected` with the words `read` on the
/// drawing: the counts of [`verdict`].
#[must_use]
pub fn compare(expected: &[Expected], read: &[Word]) -> Agreement {
    verdict(expected, read).agreement
}

/// Compare the scan's words `expected` with the words `read` on the
/// drawing: how each reads ([`readings`]), a digit word unread at its place
/// taken as read differently elsewhere when its string is missing from the
/// drawing and the drawing has a digit string the scan lacks that no word
/// read differently at its place accounts for (one such string each, in
/// the scan's order), and the counts.
#[must_use]
pub fn verdict(expected: &[Expected], read: &[Word]) -> Verdict {
    let mut readings = readings(expected, read);
    let (missing, digit_strings_extra) = digit_strings(expected, read);
    let digits: Vec<bool> = expected
        .iter()
        .map(|e| e.texts.iter().any(|t| has_digit(t)))
        .collect();
    let changed_here = readings
        .iter()
        .zip(&digits)
        .filter(|&(&r, &d)| d && r == Reading::Changed)
        .count();
    let mut unexplained = digit_strings_extra.saturating_sub(changed_here);
    let mut digits_moved = 0;
    for ((r, &digit), &lacking) in readings.iter_mut().zip(&digits).zip(&missing) {
        if unexplained > 0 && digit && lacking && *r == Reading::Unread {
            *r = Reading::Changed;
            unexplained -= 1;
            digits_moved += 1;
        }
    }
    let mut agreement = Agreement {
        words: expected.len(),
        digits_moved,
        digit_strings_missing: missing.iter().filter(|&&m| m).count(),
        digit_strings_extra,
        ..Agreement::default()
    };
    for (&r, &digit) in readings.iter().zip(&digits) {
        agreement.digits += usize::from(digit);
        agreement.missed += usize::from(!r.is_same());
        agreement.nearby += usize::from(r == Reading::Nearby);
        if digit {
            agreement.digits_changed += usize::from(r == Reading::Changed);
            agreement.digits_unread += usize::from(r == Reading::Unread);
        }
    }
    Verdict {
        agreement,
        readings,
        digits,
    }
}

/// The digit words of the scan (`expected`) and of the drawing (`read`) as
/// two multisets of [`fold`]ed strings: for each word of the scan whether
/// the drawing lacks its string (`false` for a word without a digit), and
/// how many of the drawing's the scan lacks. A word of the scan with
/// several readings counts once, as the first of them the drawing has.
fn digit_strings(expected: &[Expected], read: &[Word]) -> (Vec<bool>, usize) {
    let mut drawn: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for r in read.iter().filter(|r| has_digit(&r.text)) {
        *drawn.entry(fold(&r.text)).or_default() += 1;
    }
    let missing = expected
        .iter()
        .map(|e| {
            e.texts.iter().any(|t| has_digit(t))
                && e.texts
                    .iter()
                    .map(|t| fold(t))
                    .find_map(|t| drawn.get_mut(&t).filter(|n| **n > 0).map(|n| *n -= 1))
                    .is_none()
        })
        .collect();
    (missing, drawn.values().sum())
}

/// Vision's words on a page, as the reading check takes them.
#[must_use]
pub fn words_of(page: &vision::Page) -> Vec<Word> {
    page.lines
        .iter()
        .flat_map(|l| &l.words)
        .map(|w| Word {
            x: w.bounds.x,
            y: w.bounds.y,
            width: w.bounds.width,
            height: w.bounds.height,
            text: w.text.clone(),
        })
        .collect()
}

/// Vision reading drawings of page pictures, the reading check's reader in
/// a run ([`super::Job::read`]): one result per file, in order (`None` for a
/// file it could not read), under the run's stop flag.
#[must_use]
pub fn read_by_vision(files: &[Vec<u8>], stop: Option<&AtomicBool>) -> Vec<Option<Vec<Word>>> {
    vision::recognize_pages_until(
        files,
        &vision::Options::default(),
        vision::DEFAULT_WORKERS,
        stop,
    )
    .into_iter()
    .map(|read| read.ok().map(|page| words_of(&page)))
    .collect()
}

/// The words of the scan Vision must read on a stored picture: each word
/// `(line, index)` of `page` (Vision's reading of the scan) that the text
/// layer keeps, with the text layer's `text` (an empty word is left out,
/// and so is a place `page` does not have), and Vision's own reading too
/// when a reader changed it. Linear in the words.
#[must_use]
pub fn expected_of<'t>(
    page: &vision::Page,
    kept: impl IntoIterator<Item = (usize, usize, &'t str)>,
) -> Vec<Expected> {
    kept.into_iter()
        .filter(|(_, _, text)| !text.is_empty())
        .filter_map(|(line, index, text)| {
            let w = page.lines.get(line)?.words.get(index)?;
            let mut texts = vec![text.to_owned()];
            if w.text != text {
                texts.push(w.text.clone());
            }
            Some(Expected {
                x: w.bounds.x,
                y: w.bounds.y,
                width: w.bounds.width,
                height: w.bounds.height,
                texts,
            })
        })
        .collect()
}

/// [`expected_of`] every word of `page` as Vision read it: for a text layer
/// that is Vision's reading, no reader having changed a word.
#[must_use]
pub fn expected_as_read(page: &vision::Page) -> Vec<Expected> {
    expected_of(
        page,
        page.lines.iter().enumerate().flat_map(|(line, l)| {
            l.words
                .iter()
                .enumerate()
                .map(move |(index, w)| (line, index, w.text.as_str()))
        }),
    )
}

/// How far from a word of the scan a word of the drawing may be and still be
/// taken for it once nothing at its place reads the same: their centres at
/// most this many of the scan word's heights apart up or down (the same
/// line or the next one above or below, at a line pitch of up to twice the
/// word's height and a half) ...
pub const NEAR_LINES: f64 = 2.5;
/// ... and the gap between their boxes across at most this many of the scan
/// word's widths (a word at least two heights wide: a lone digit's column
/// is as far as a short word's): the next column of a table.
pub const NEAR_WIDTHS: f64 = 3.0;

/// Whether `r` is near enough to `e` to be taken for it ([`NEAR_LINES`],
/// [`NEAR_WIDTHS`]).
#[must_use]
pub fn near(e: &Expected, r: &Word) -> bool {
    let dy = ((e.y + e.height / 2.0) - (r.y + r.height / 2.0)).abs();
    let gap = (e.x.max(r.x) - (e.x + e.width).min(r.x + r.width)).max(0.0);
    dy <= NEAR_LINES * e.height && gap <= NEAR_WIDTHS * e.width.max(2.0 * e.height)
}

/// What `read` has at the place of `expected`, as [`readings`] matches it:
/// the words whose boxes overlap it, side by side, as one string (empty when
/// nothing is read there). Page content: for a diagnosis that counts
/// characters, never to be shown or logged.
#[must_use]
pub fn read_here(expected: &Expected, read: &[Word]) -> String {
    let place = (expected.x, expected.y, expected.width, expected.height);
    let mut here: Vec<&Word> = read
        .iter()
        .filter(|r| overlap(place, (r.x, r.y, r.width, r.height)) >= SAME_PLACE)
        .collect();
    here.sort_by(|a, b| a.x.total_cmp(&b.x));
    here.iter().map(|r| r.text.as_str()).collect()
}

/// How each word of `expected` reads in `read`. Texts are compared
/// [`fold`]ed: a substitution of characters that print alike is not a
/// difference.
///
/// First by place: the words of the drawing whose boxes overlap the scan
/// word's (one reads the same, several side by side read the same
/// together, or one reads the same as several words of the scan side by
/// side). Then each word of the scan not read the same at its place is
/// looked for among the words of the drawing near it ([`near`]) that no
/// word of the scan read the same at its place, each of them taken for one
/// word of the scan at most (the most words found, nearest first): Vision
/// draws a word's box on a drawing now and then in the next line or column
/// of a dense table, and a word read the same there is [`Reading::Nearby`].
/// So a word of the drawing is never counted twice, and a word dropped from
/// the drawing or changed into another class of characters is still found
/// wanting.
#[must_use]
pub fn readings(expected: &[Expected], read: &[Word]) -> Vec<Reading> {
    let place_e = |e: &Expected| (e.x, e.y, e.width, e.height);
    let place_r = |r: &Word| (r.x, r.y, r.width, r.height);
    // Each text folded once.
    let expected_folded: Vec<Vec<String>> = expected
        .iter()
        .map(|e| e.texts.iter().map(|t| fold(t)).collect())
        .collect();
    let read_folded: Vec<String> = read.iter().map(|r| fold(&r.text)).collect();
    let mut out = vec![Reading::Unread; expected.len()];
    // The words of the drawing that read the same as a word of the scan at
    // its place.
    let mut used = vec![false; read.len()];
    // Each word of the scan, against the drawing's words at its place.
    for (i, e) in expected.iter().enumerate() {
        let mut here: Vec<usize> = (0..read.len())
            .filter(|&k| overlap(place_e(e), place_r(&read[k])) >= SAME_PLACE)
            .collect();
        if here.is_empty() {
            continue;
        }
        here.sort_by(|&a, &b| read[a].x.total_cmp(&read[b].x));
        let together = fold(
            &here
                .iter()
                .map(|&k| read[k].text.as_str())
                .collect::<String>(),
        );
        let one = here
            .iter()
            .copied()
            .find(|&k| expected_folded[i].contains(&read_folded[k]));
        out[i] = if let Some(k) = one {
            used[k] = true;
            Reading::Same
        } else if expected_folded[i].contains(&together) {
            for &k in &here {
                used[k] = true;
            }
            Reading::Same
        } else {
            Reading::Changed
        };
    }
    // A word of the drawing that reads as several words of the scan side by
    // side (Vision joined them).
    for (k, (r, r_folded)) in read.iter().zip(&read_folded).enumerate() {
        let mut under: Vec<usize> = (0..expected.len())
            .filter(|&i| {
                out[i] != Reading::Same && overlap(place_e(&expected[i]), place_r(r)) >= SAME_PLACE
            })
            .collect();
        if under.len() < 2 {
            continue;
        }
        under.sort_by(|&a, &b| expected[a].x.total_cmp(&expected[b].x));
        let together = fold(
            &under
                .iter()
                .filter_map(|&i| expected[i].texts.first())
                .map(String::as_str)
                .collect::<String>(),
        );
        if &together == r_folded {
            used[k] = true;
            for i in under {
                out[i] = Reading::Same;
            }
        }
    }
    // The words not read the same at their place, against the free words of
    // the drawing near them.
    let candidates: Vec<Vec<usize>> = (0..expected.len())
        .map(|i| {
            if out[i] == Reading::Same {
                return Vec::new();
            }
            let e = &expected[i];
            let mut ks: Vec<usize> = (0..read.len())
                .filter(|&k| {
                    !used[k] && expected_folded[i].contains(&read_folded[k]) && near(e, &read[k])
                })
                .collect();
            let distance = |r: &Word| {
                (e.x + e.width / 2.0 - r.x - r.width / 2.0)
                    .hypot(e.y + e.height / 2.0 - r.y - r.height / 2.0)
            };
            ks.sort_by(|&a, &b| distance(&read[a]).total_cmp(&distance(&read[b])));
            ks
        })
        .collect();
    for (i, k) in assign(&candidates, read.len()).into_iter().enumerate() {
        if k.is_some() {
            out[i] = Reading::Nearby;
        }
    }
    out
}

/// A one-to-one assignment of the most words of the scan to words of the
/// drawing, each word `i` only to one of `candidates[i]` (the nearest
/// first): augmenting paths (Kuhn), linear in the candidates for each word.
/// For each word of the scan, the word of the drawing it is assigned, if
/// any.
fn assign(candidates: &[Vec<usize>], drawn: usize) -> Vec<Option<usize>> {
    let mut owner: Vec<Option<usize>> = vec![None; drawn];
    let mut seen = vec![usize::MAX; drawn];
    for i in 0..candidates.len() {
        if candidates[i].is_empty() {
            continue;
        }
        // Depth-first search for an augmenting path from `i`, by an
        // explicit stack of (word of the scan, next candidate to try).
        let mut stack: Vec<(usize, usize)> = vec![(i, 0)];
        let mut path: Vec<usize> = Vec::new();
        while let Some(top) = stack.last_mut() {
            let j = top.0;
            let Some(&k) = candidates[j].get(top.1) else {
                stack.pop();
                path.pop();
                continue;
            };
            top.1 += 1;
            if seen[k] == i {
                continue;
            }
            seen[k] = i;
            path.push(k);
            match owner[k] {
                None => {
                    // Flip the path: each word of the scan on it takes the
                    // word of the drawing it reached.
                    for (&(j, _), &k) in stack.iter().zip(&path) {
                        owner[k] = Some(j);
                    }
                    break;
                }
                Some(o) => stack.push((o, 0)),
            }
        }
    }
    let mut out = vec![None; candidates.len()];
    for (k, o) in owner.iter().enumerate() {
        if let Some(j) = *o {
            out[j] = Some(k);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(x: f64, text: &str) -> Word {
        Word {
            x,
            y: 10.0,
            width: 40.0,
            height: 12.0,
            text: text.to_owned(),
        }
    }

    fn expected(x: f64, text: &str) -> Expected {
        Expected {
            x,
            y: 10.0,
            width: 40.0,
            height: 12.0,
            texts: vec![text.to_owned()],
        }
    }

    const STRICT: Bounds = Bounds {
        max_digits_changed: 0,
        max_missed_free: 1,
        max_missed_share: 0.0,
    };

    #[test]
    fn the_same_words_at_the_same_places_agree() {
        let scan = [expected(0.0, "Total"), expected(50.0, "$1,280.00")];
        let read = [word(1.0, "Total"), word(51.0, "$1,280.00")];
        let a = compare(&scan, &read);
        assert_eq!(
            (a.words, a.missed, a.digits, a.digits_changed),
            (2, 0, 1, 0)
        );
        assert!(a.passes(&STRICT));
    }

    #[test]
    fn a_changed_digit_fails_whatever_the_share() {
        let scan = [expected(0.0, "Total"), expected(50.0, "$1,280.00")];
        let read = [word(0.0, "Total"), word(50.0, "$1,230.00")];
        let a = compare(&scan, &read);
        assert_eq!((a.missed, a.digits_changed, a.digits_unread), (1, 1, 0));
        assert!(!a.passes(&Bounds {
            max_missed_share: 0.9,
            max_missed_free: 5,
            ..STRICT
        }));
        assert_eq!(readings(&scan, &read), [Reading::Same, Reading::Changed]);
        // A digit string not read at all is a missed word, not a change.
        let a = compare(&scan, &[word(0.0, "Total"), word(400.0, "$1,280.00")]);
        assert_eq!((a.missed, a.digits_changed, a.digits_unread), (1, 0, 1));
        assert!(a.passes(&STRICT));
    }

    #[test]
    fn words_split_or_joined_differently_still_agree() {
        // The drawing splits one word in two.
        let scan = [expected(0.0, "INV-2041")];
        let read = [
            Word {
                width: 20.0,
                ..word(0.0, "INV-")
            },
            Word {
                width: 20.0,
                ..word(20.0, "2041")
            },
        ];
        assert_eq!(compare(&scan, &read).missed, 0);
        // The drawing joins two words.
        let scan = [
            Expected {
                width: 20.0,
                ..expected(0.0, "12")
            },
            Expected {
                width: 20.0,
                ..expected(22.0, "34")
            },
        ];
        let read = [word(0.0, "1234")];
        assert_eq!(compare(&scan, &read).missed, 0);
        // Another reading of the word (the text layer's) counts too.
        let mut scan = [expected(0.0, "c0de")];
        scan[0].texts.push("code".to_owned());
        assert_eq!(compare(&scan, &[word(0.0, "code")]).missed, 0);
    }

    #[test]
    fn look_alikes_fold_into_one_class_each() {
        for class in [
            &["0", "O", "o", "D", "Q"][..],
            &["1", "I", "l", "|", "!", "i"],
            &["5", "S", "s"],
            &["8", "B"],
            &["2", "Z", "z"],
            &["6", "G", "b"],
            &["9", "g", "q"],
            &["m", "rn"],
            &["w", "vv", "W", "VV"],
            &["d", "cl", "cI"],
            &["c", "C"],
            &["v", "V"],
            &["x", "X"],
            &[".", ","],
            &["'", "`", "\u{2019}", "\u{2018}"],
            &["-", "\u{2013}", "\u{2014}"],
            &["T", "\u{422}", "\u{3a4}"],
            &["Y", "\u{423}"],
            &["Key", "\u{41a}\u{435}\u{443}"],
            &["TP", "\u{422}\u{420}"],
            &["0", "\u{41e}", "\u{43e}", "\u{39f}"],
        ] {
            for t in class {
                assert_eq!(fold(t), fold(class[0]), "{t:?} and {:?}", class[0]);
            }
        }
        // Different classes stay apart.
        for (a, b) in [
            ("8", "3"),
            ("1", "7"),
            ("6", "0"),
            ("5", "6"),
            ("2", "7"),
            ("9", "4"),
            ("0", "8"),
            ("m", "n"),
            ("d", "a"),
            ("a", "A"),
            ("e", "E"),
            (".", "-"),
        ] {
            assert_ne!(fold(a), fold(b), "{a:?} and {b:?}");
        }
        assert_eq!(fold("INV-2041"), fold("lNV-2O4l"));
        assert_eq!(fold("$1,280.00"), fold("$l,28O.oo"));
        // Without a digit, the stops and the dashes fold; with one they are
        // a decimal point, a separator and a minus sign.
        assert_eq!(fold("Total,"), fold("Total."));
        assert_eq!(fold("pre-paid"), fold("pre\u{2013}paid"));
        assert_ne!(fold("$1,280.00"), fold("$1.280,00"));
        assert_ne!(fold("12,50"), fold("12.50"));
        assert_ne!(fold("INV-2041"), fold("INV\u{2013}2041"));
    }

    #[test]
    fn in_a_digit_word_the_decimal_point_the_separator_and_the_minus_sign_count() {
        for (scan, drawn) in [
            ("1,280.00", "1,28000"),  // decimal point removed
            ("1,280.00", "1.280.00"), // comma's tail removed: a full stop
            ("-12.50", "12.50"),      // minus sign removed
            ("-12.50", "\u{2013}12.50"),
        ] {
            let a = compare(&[expected(0.0, scan)], &[word(0.0, drawn)]);
            assert_eq!((a.missed, a.digits_changed), (1, 1), "{scan} {drawn}");
            assert!(!a.passes(&STRICT), "{scan} {drawn}");
        }
    }

    #[test]
    fn a_digit_word_read_differently_with_its_box_elsewhere_is_changed() {
        let scan = [expected(0.0, "Total"), expected(50.0, "$1,280.00")];
        // Nothing at its place, its string nowhere, another amount far off.
        let read = [word(0.0, "Total"), word(400.0, "$1,230.00")];
        let v = verdict(&scan, &read);
        assert_eq!(v.readings, [Reading::Same, Reading::Changed]);
        let a = v.agreement;
        assert_eq!(
            (a.digits_changed, a.digits_moved, a.digits_unread),
            (1, 1, 0),
            "{a}"
        );
        assert!(!a.passes(&STRICT));
        assert!(a.to_string().contains("(1 of them away from their place)"));
        // Its own string far off: not read here, but not changed.
        let a = compare(&scan, &[word(0.0, "Total"), word(400.0, "$1,280.00")]);
        assert_eq!((a.digits_changed, a.digits_unread), (0, 1), "{a}");
        // A string the scan lacks that a word read differently at its place
        // accounts for moves no other word.
        let scan = [
            expected(0.0, "12"),
            expected(50.0, "34"),
            expected(100.0, "56"),
        ];
        let read = [word(0.0, "13"), word(100.0, "56")];
        let a = compare(&scan, &read);
        assert_eq!(
            (a.digits_changed, a.digits_moved, a.digits_unread),
            (1, 0, 1),
            "{a}"
        );
    }

    #[test]
    fn digit_words_not_read_are_held_to_the_fixed_allowance() {
        let bounds = Bounds {
            max_digits_changed: 0,
            max_missed_free: 2,
            max_missed_share: 0.04,
        };
        let mut scan: Vec<Expected> = (0..100)
            .map(|i| expected(f64::from(i) * 50.0, "word"))
            .collect();
        for k in 0..3 {
            scan[k * 10].texts = vec![format!("{k}00")];
        }
        // The three digit words dropped: 3 % of the words, under the share,
        // but more digit words unread than the allowance.
        let read: Vec<Word> = (0..100)
            .filter(|i| i % 10 != 0 || *i >= 30)
            .map(|i| word(f64::from(i) * 50.0, "word"))
            .collect();
        let a = compare(&scan, &read);
        assert_eq!((a.missed, a.digits_unread, a.digits_changed), (3, 3, 0));
        assert!(!a.passes(&bounds), "{a}");
        // Two of them dropped: within it.
        let mut read = read;
        read.push(word(0.0, "000"));
        let a = compare(&scan, &read);
        assert_eq!(a.digits_unread, 2);
        assert!(a.passes(&bounds), "{a}");
    }

    #[test]
    fn a_verdict_says_whether_another_reads_any_word_better() {
        let scan = [
            expected(0.0, "Total"),
            expected(50.0, "12.50"),
            expected(100.0, "Due"),
        ];
        let l = verdict(&scan, &[word(0.0, "Totl"), word(50.0, "12.58")]);
        // The same words not read the same, the digit word read
        // differently: no better.
        let r = verdict(&scan, &[word(0.0, "Tot"), word(50.0, "13.50")]);
        assert!(l.none_better_in(&r));
        // Another word missed, the others read the same: better on them.
        let r = verdict(&scan, &[word(0.0, "Total"), word(50.0, "12.50")]);
        assert_eq!((r.agreement.missed, l.agreement.missed), (1, 3));
        assert!(!l.none_better_in(&r));
        // The digit word not read at all instead of read differently: not
        // a wrong amount, so better on it.
        let r = verdict(&scan, &[word(0.0, "Tot")]);
        assert!(!l.none_better_in(&r));
    }

    #[test]
    fn a_look_alike_substitution_reads_the_same() {
        let scan = [
            expected(0.0, "A0B5-1IZ8"),
            expected(50.0, "Burn"),
            expected(100.0, "$1,280.00"),
        ];
        let read = [
            word(0.0, "AOB5-lI28"),
            word(50.0, "Bum"),
            word(100.0, "$l,28O.O0"),
        ];
        let a = compare(&scan, &read);
        assert_eq!((a.missed, a.digits, a.digits_changed), (0, 2, 0));
        assert!(a.passes(&STRICT));
        // Split differently and folded.
        let read = [
            Word {
                width: 20.0,
                ..word(0.0, "AOB5-")
            },
            Word {
                width: 20.0,
                ..word(20.0, "lI28")
            },
        ];
        assert_eq!(compare(&scan[..1], &read).missed, 0);
        // Joined and folded.
        let scan = [
            Expected {
                width: 20.0,
                ..expected(0.0, "1O")
            },
            Expected {
                width: 20.0,
                ..expected(22.0, "S8")
            },
        ];
        assert_eq!(compare(&scan, &[word(0.0, "lo5B")]).missed, 0);
    }

    #[test]
    fn a_substitution_across_classes_or_a_character_more_or_less_is_a_change() {
        for (scan, drawn) in [
            ("A8C-1280", "A3C-1280"),  // 8 thinned to 3
            ("A8C-1280", "A8C-7280"),  // 1 and 7
            ("A8C-1286", "A8C-1280"),  // 6 and 0
            ("A8C-1280", "A8C-128"),   // a character less
            ("A8C-1280", "A8C-12800"), // a character more
            ("A8C-1280", "A8C-1208"),  // two swapped
            ("A8C-1280", "A8C1280"),   // the hyphen lost
            ("A8C-1280", "a8C-1280"),  // the case of a letter of its own shape
        ] {
            let a = compare(&[expected(0.0, scan)], &[word(0.0, drawn)]);
            assert_eq!((a.missed, a.digits_changed), (1, 1), "{scan} {drawn}");
            assert!(!a.passes(&STRICT), "{scan} {drawn}");
        }
    }

    #[test]
    fn words_may_be_missed_up_to_the_bound() {
        let scan: Vec<Expected> = (0..10)
            .map(|i| expected(f64::from(i) * 50.0, "word"))
            .collect();
        let read: Vec<Word> = (0..8).map(|i| word(f64::from(i) * 50.0, "word")).collect();
        let a = compare(&scan, &read);
        assert_eq!(a.missed, 2);
        let bounds = Bounds {
            max_digits_changed: 0,
            max_missed_free: 1,
            max_missed_share: 0.1,
        };
        assert!(!a.passes(&bounds));
        assert!(a.passes(&Bounds {
            max_missed_share: 0.2,
            ..bounds
        }));
        // The message holds counts only.
        assert_eq!(
            a.to_string(),
            "2 of 10 words not read the same (0 read the same only near their place); of 0 with \
             digits, 0 read differently and 0 not read; digit strings missing 0, extra 0"
        );
        assert_eq!(format!("{:?}", read[0]), "Word(4 chars)");
    }

    /// A column of dates and one of amounts, rows 20 pixels apart, words 12
    /// high: (x, y) of each word and its text.
    fn table() -> Vec<(f64, f64, &'static str)> {
        let dates = ["04/11", "17/03", "22/09", "08/12", "30/06"];
        let amounts = ["12.50", "7.25", "130.00", "4.99", "61.10"];
        let mut out = Vec::new();
        for (row, (d, a)) in dates.iter().zip(amounts).enumerate() {
            let y = 10.0 + 20.0 * f64::from(u8::try_from(row).unwrap());
            out.push((0.0, y, *d));
            out.push((100.0, y, a));
        }
        out
    }

    fn at(x: f64, y: f64, text: &str) -> (Expected, Word) {
        (
            Expected {
                y,
                ..expected(x, text)
            },
            Word { y, ..word(x, text) },
        )
    }

    #[test]
    fn a_word_whose_box_landed_in_the_next_row_or_column_reads_the_same_nearby() {
        let (scan, mut drawn): (Vec<Expected>, Vec<Word>) =
            table().into_iter().map(|(x, y, t)| at(x, y, t)).unzip();
        // Vision drew the boxes of the second and third rows' dates each in
        // the other's row, and the fourth row's amount in the date column.
        let y1 = drawn[2].y;
        drawn[2].y = drawn[4].y;
        drawn[4].y = y1;
        drawn[7].x = 0.0;
        drawn[6].x = 100.0;
        // By place alone these four would be read differently.
        let a = compare(&scan, &drawn);
        assert_eq!((a.missed, a.nearby, a.digits_changed), (0, 4, 0), "{a}");
        let r = readings(&scan, &drawn);
        assert_eq!(
            r.iter().filter(|r| **r == Reading::Nearby).count(),
            4,
            "{r:?}"
        );
        assert!(r.iter().all(|r| r.is_same()));
        assert!(a.passes(&STRICT), "{a}");
        assert_eq!((a.digit_strings_missing, a.digit_strings_extra), (0, 0));
    }

    #[test]
    fn a_changed_or_dropped_token_still_fails_with_moved_boxes_around_it() {
        let (scan, mut drawn): (Vec<Expected>, Vec<Word>) =
            table().into_iter().map(|(x, y, t)| at(x, y, t)).unzip();
        // Moved boxes (as above), and the fourth row's date read with a 3
        // for its 8: no word near it reads as it, and the date of the row
        // above, the same but for one digit, is its own row's.
        let y1 = drawn[2].y;
        drawn[2].y = drawn[4].y;
        drawn[4].y = y1;
        drawn[6].text = "03/12".to_owned();
        let a = compare(&scan, &drawn);
        assert_eq!((a.digits_changed, a.nearby), (1, 2), "{a}");
        assert_eq!((a.digit_strings_missing, a.digit_strings_extra), (1, 1));
        assert!(!a.passes(&STRICT));
        // A token dropped: the words near it are each another word's, and a
        // drawn word reads as one scan word only.
        let mut dropped = drawn.clone();
        dropped[6].text = "08/12".to_owned();
        dropped.remove(8);
        let a = compare(&scan, &dropped);
        assert_eq!(a.missed, 1, "{a}");
        assert_eq!((a.digit_strings_missing, a.digit_strings_extra), (1, 0));
        // Two words of the scan with the same text in neighbouring rows, one
        // of them read differently on the drawing: the other's word is not
        // taken for it.
        let scan = vec![
            Expected {
                y: 10.0,
                ..expected(0.0, "26")
            },
            Expected {
                y: 30.0,
                ..expected(0.0, "26")
            },
        ];
        let drawn = vec![
            Word {
                y: 10.0,
                ..word(0.0, "28")
            },
            Word {
                y: 30.0,
                ..word(0.0, "26")
            },
        ];
        let a = compare(&scan, &drawn);
        assert_eq!((a.digits_changed, a.nearby), (1, 0), "{a}");
        // The same text farther than the next row or column is not taken.
        let drawn = vec![Word {
            y: 10.0 + 3.0 * 12.0,
            ..word(0.0, "26")
        }];
        let a = compare(&scan[..1], &drawn);
        assert_eq!(a.missed, 1, "{a}");
        let drawn = vec![Word {
            y: 10.0,
            ..word(40.0 + 3.0 * 40.0 + 1.0, "26")
        }];
        assert_eq!(compare(&scan[..1], &drawn).missed, 1);
    }

    #[test]
    fn the_assignment_finds_the_most_words_one_to_one() {
        // Word 0 may take drawn 0 or 1, word 1 only drawn 0: both found.
        assert_eq!(assign(&[vec![0, 1], vec![0]], 2), [Some(1), Some(0)]);
        // Three words, two drawn words: two found, each drawn word once.
        let a = assign(&[vec![0], vec![0, 1], vec![1]], 2);
        assert_eq!(a.iter().flatten().count(), 2);
        let mut taken: Vec<usize> = a.iter().flatten().copied().collect();
        taken.sort_unstable();
        assert_eq!(taken, [0, 1]);
        assert_eq!(assign(&[vec![], vec![]], 0), [None, None]);
    }
}
