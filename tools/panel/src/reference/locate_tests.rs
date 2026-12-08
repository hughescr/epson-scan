//! Location on synthetic pages whose every word's box is known: forms with
//! repeated blanks and near-identical lines, tables of repeated values, two
//! columns. Whatever Vision drops or misreads, a precise box is the token's
//! own word, never another occurrence of its text; an approximate region is
//! on the token's own row; a crop holds the token and its context.

use scand::vision::{Line, Page, Point, Word};

use super::*;

/// Width of a character and the gap between words, and a line's height, in
/// pixels.
const CH: f64 = 11.0;
const GAP: f64 = 14.0;
const LH: f64 = 20.0;

/// A line of the synthetic page: where it starts and its words; `cells`:
/// Vision reads each word as a line of its own (table cells), wide apart.
struct SLine {
    x: f64,
    y: f64,
    words: Vec<&'static str>,
    cells: bool,
}

fn sl(x: f64, y: f64, text: &'static str) -> SLine {
    SLine { x, y, words: text.split_whitespace().collect(), cells: false }
}

fn cells(y: f64, text: &'static str) -> SLine {
    SLine { cells: true, ..sl(40.0, y, text) }
}

/// The gap between table cells, in pixels.
const CELL_GAP: f64 = 90.0;

/// What Vision does with one word.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Vis {
    Keep,
    Drop,
    Misread,
    /// Read as the text of the word that many places on (a neighbour).
    Like(isize),
}

/// The reference text (lines in the order given), every reference word's
/// true box, and the page as Vision reads it (`vis` per reference word).
fn synth(lines: &[SLine], vis: impl Fn(usize, &str) -> Vis) -> (String, Vec<Rect>, Page) {
    let corners = [Point { x: 0.0, y: 0.0 }; 4];
    let all: Vec<&str> = lines.iter().flat_map(|l| l.words.iter().copied()).collect();
    let mut truth = Vec::new();
    let mut vlines = Vec::new();
    let mut k = 0;
    let mut flush = |words: &mut Vec<Word>| {
        if let Some(first) = words.first().map(|w| w.bounds) {
            let bounds = words.iter().skip(1).fold(first, |a, w| union(&a, &w.bounds));
            let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
            vlines.push(Line { text: text.clone(), candidates: vec![text], bounds, corners, words: std::mem::take(words) });
        }
    };
    for l in lines {
        let mut x = l.x;
        let mut words = Vec::new();
        for w in &l.words {
            let b = Rect { x, y: l.y, width: CH * w.chars().count() as f64, height: LH };
            x += b.width + if l.cells { CELL_GAP } else { GAP };
            truth.push(b);
            match vis(k, w) {
                Vis::Keep => words.push(Word { text: (*w).to_owned(), bounds: b, corners }),
                // `§`, not a fill character: a misread must not join a
                // neighbouring blank's fill run.
                Vis::Misread => words.push(Word { text: format!("{w}§"), bounds: b, corners }),
                Vis::Like(d) => {
                    let other = k.checked_add_signed(d).and_then(|o| all.get(o)).copied().unwrap_or("§");
                    words.push(Word { text: other.to_owned(), bounds: b, corners });
                }
                Vis::Drop => {}
            }
            if l.cells {
                flush(&mut words);
            }
            k += 1;
        }
        flush(&mut words);
    }
    let text = lines.iter().map(|l| l.words.join(" ")).collect::<Vec<_>>().join("\n");
    (text, truth, Page { width: 1600, height: 1200, lines: vlines })
}

/// The consensus of nine readers who all read `text`.
fn unanimous(text: &str) -> PageConsensus {
    let rd = Reading::parse(text).unwrap();
    let refs: [Option<&Reading>; N] = [Some(&rd); N];
    consensus::page(&refs, &Options::default(), &mut Aligner::new())
}

fn contains(outer: &Rect, inner: &Rect) -> bool {
    outer.x <= inner.x + 0.5
        && outer.y <= inner.y + 0.5
        && outer.x + outer.width >= inner.x + inner.width - 0.5
        && outer.y + outer.height >= inner.y + inner.height - 0.5
}

/// Locate the tokens of `lines` on the page Vision reads and check every
/// location against the truth: (precise, of them on a repeated text,
/// approximate, unknown).
fn check(lines: &[SLine], vis: impl Fn(usize, &str) -> Vis) -> [usize; 4] {
    let (text, truth, page) = synth(lines, vis);
    let pc = unanimous(&text);
    assert_eq!(pc.tokens.len(), truth.len(), "one token per word");
    let (loc, _, _) = locate(&mut Aligner::new(), &pc, &geometry::boxed(&page));
    let mut n = [0; 4];
    for (i, l) in loc.iter().enumerate() {
        let t = &truth[i];
        match l.how {
            Precision::Precise => {
                n[0] += 1;
                n[1] += usize::from(l.repeated);
                let vision = page
                    .lines
                    .iter()
                    .map(|l| {
                        l.words.iter().map(|w| format!("{}@{},{}", w.text, w.bounds.x, w.bounds.y)).collect::<Vec<_>>().join(" ")
                    })
                    .collect::<Vec<_>>()
                    .join(" | ");
                assert_eq!(l.word.as_ref(), Some(t), "token {i} has another occurrence's box:\n{text}\nVISION {vision}");
                assert!(contains(l.crop.as_ref().unwrap(), t), "token {i}: the crop misses it");
            }
            Precision::Approx => {
                n[2] += 1;
                let mid = t.y + t.height / 2.0;
                assert!(
                    l.region.iter().any(|r| r.y <= mid && mid <= r.y + r.height),
                    "token {i}: the shaded region is not on its row:\n{text}"
                );
                assert!(l.word.is_none());
                assert!(contains(l.crop.as_ref().unwrap(), t), "token {i}: the crop misses it: {l:?}\n{text}");
            }
            Precision::Unknown => {
                n[3] += 1;
                assert!(l.word.is_none() && l.crop.is_none());
            }
        }
    }
    n
}

/// A seeded choice per word: blanks are often dropped (Vision skips
/// underscores), other words now and then dropped, misread, or read as a
/// neighbour's text (a repeated value). Never two neighbour-text misreads
/// in a row: Vision's text shifted along its own boxes is a box error,
/// which no reading of the text can detect.
fn noisy(seed: u64) -> impl Fn(usize, &str) -> Vis {
    let roll = move |k: usize| {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (k as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        s ^= s >> 31;
        s = s.wrapping_mul(0x94d0_49bb_1331_11eb);
        s ^= s >> 29;
        s % 100
    };
    let like = |r: u64| (16..22).contains(&r);
    move |k: usize, w: &str| {
        let r = roll(k);
        if consensus::is_filler(w) {
            if r < 40 { Vis::Drop } else { Vis::Keep }
        } else if r < 8 {
            Vis::Drop
        } else if r < 16 {
            Vis::Misread
        } else if like(r) && !(k > 0 && like(roll(k - 1))) {
            Vis::Like(if r < 19 { 1 } else { -1 })
        } else {
            Vis::Keep
        }
    }
}

/// A form: two near-identical lines with a blank each, then repeated
/// signature lines and initials.
fn form() -> Vec<SLine> {
    vec![
        sl(40.0, 40.0, "Booking form for hall hire"),
        sl(40.0, 80.0, "Advance: $300 (15%) or offered sum ______ upon receipt of keys"),
        sl(40.0, 120.0, "Remainder: $1,700 (85%) or offered sum ______ upon return of keys (Sum of"),
        sl(40.0, 160.0, "deposit kept ______ )"),
        sl(40.0, 200.0, "Hirer ______ Date ______"),
        sl(40.0, 240.0, "Witness ______ Date ______"),
        // Blanks a word apart: `___ ___ ___` would be one fill run.
        sl(40.0, 280.0, "Initials A ___ B ___ C ___"),
        sl(40.0, 320.0, "Office use only ............ ref ______"),
    ]
}

/// A table whose value cells repeat.
fn table() -> Vec<SLine> {
    vec![
        sl(40.0, 40.0, "Line Item Qty Price Total"),
        sl(40.0, 80.0, "1 Chairs 2 0.00 0.00"),
        sl(40.0, 120.0, "2 Tables 2 0.00 0.00"),
        sl(40.0, 160.0, "3 Lamps 1 0.00 0.00"),
        sl(40.0, 200.0, "4 Rugs 1 12.50 12.50"),
        sl(40.0, 240.0, "Subtotal 6 12.50 12.50"),
        sl(40.0, 280.0, "Tax 0.00"),
        sl(40.0, 320.0, "Total due 12.50"),
    ]
}

/// Two columns with the same labels and blanks; the reference reads the
/// left column, then the right one.
fn two_columns() -> Vec<SLine> {
    vec![
        sl(40.0, 40.0, "Tenant name ______"),
        sl(40.0, 80.0, "Amount due ______ by the first"),
        sl(40.0, 120.0, "Paid on ______ by cheque"),
        sl(40.0, 160.0, "Signed ______"),
        sl(820.0, 40.0, "Guarantor name ______"),
        sl(820.0, 80.0, "Amount due ______ by the first"),
        sl(820.0, 120.0, "Paid on ______ by transfer"),
        sl(820.0, 160.0, "Signed ______"),
    ]
}

/// The table again, each cell a Vision line of its own.
fn table_cells() -> Vec<SLine> {
    table().into_iter().map(|l| SLine { cells: true, ..l }).collect()
}

/// Rows of repeated cells, each cell a Vision line of its own.
fn ledger() -> Vec<SLine> {
    vec![
        cells(40.0, "Date Ref Debit Credit"),
        cells(80.0, "01/02 A1 10.00 0.00"),
        cells(120.0, "01/02 A2 10.00 0.00"),
        cells(160.0, "01/03 A1 0.00 10.00"),
        cells(200.0, "01/03 A3 10.00 0.00"),
    ]
}

#[test]
fn precise_boxes_never_point_at_another_occurrence() {
    for (name, page) in [
        ("form", form()),
        ("table", table()),
        ("table cells", table_cells()),
        ("ledger", ledger()),
        ("two columns", two_columns()),
    ] {
        let clean = check(&page, |_, _| Vis::Keep);
        // Not vacuous: most words of a clean page are precise; on a table
        // whose cells Vision reads as lines of their own, a repeated value
        // needs two neighbours on its own Vision line, so only some are.
        let words: usize = page.iter().map(|l| l.words.len()).sum();
        let need = if page.iter().any(|l| l.cells) { words / 5 } else { words / 2 };
        assert!(clean[0] >= need, "{name}: only {} of {words} precise on a clean page", clean[0]);
        if name == "form" {
            // Every line of the form has two words or more and is unique as
            // a whole: read cleanly, every word is confirmed.
            assert_eq!(clean, [words, clean[1], 0, 0], "{name}");
        }
        let mut total = [0; 4];
        for seed in 0..std::env::var("LOCATE_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(300) {
            let n = check(&page, noisy(seed));
            for k in 0..4 {
                total[k] += n[k];
            }
        }
        assert!(total[0] > 0 && total[2] > 0, "{name}: {total:?}");
    }
}

#[test]
fn a_blank_paired_with_another_lines_blank_is_not_precise() {
    // The fault as reported: two lines alike up to their blank, Vision has
    // not read the first line's blank, and the alignment pairs the first
    // line's blank with the second line's. The placement alone would box it
    // (a word of Vision's own, line in order); the neighbours do not
    // confirm it.
    let lines = form();
    let first_blank = lines.iter().flat_map(|l| l.words.iter()).position(|w| *w == "______").unwrap();
    let (text, truth, page) = synth(&lines, |k, _| if k == first_blank { Vis::Drop } else { Vis::Keep });
    let boxed = geometry::boxed(&page);
    let rd = Reading::parse(&text).unwrap();
    let seq = Seq::of_reading(&rd);
    assert_eq!(seq.texts[first_blank], "______");
    // Vision word j for reference word k: the same box.
    let vision_of = |k: usize| boxed.word.iter().position(|w| *w == truth[k]);
    let mut m: Vec<Option<usize>> = (0..seq.len()).map(vision_of).collect();
    let second_blank = (first_blank + 1..seq.len()).find(|&k| seq.texts[k] == "______").unwrap();
    m[first_blank] = vision_of(second_blank);
    assert!(m[first_blank].is_some());
    let loc = locate_paired(&seq, &vec![false; seq.len()], &m, &boxed);
    assert_ne!(loc[first_blank].how, Precision::Precise);
    // Its neighbours are precise, so it is shaded where they put it: on its
    // own line, not the other one.
    assert_eq!(loc[first_blank].how, Precision::Approx);
    let mid = truth[first_blank].y + LH / 2.0;
    assert!(loc[first_blank].region.iter().all(|r| r.y <= mid && mid <= r.y + r.height));
    assert_eq!(loc[second_blank].how, Precision::Precise);
}

#[test]
fn a_phrase_paired_with_its_twin_line_is_not_precise() {
    // The alignment pairs a whole stretch of line 2 ("or offered sum ______
    // upon") with the same words of line 3: every neighbour then confirms,
    // but the confirmed run occurs twice in the reference.
    let lines = form();
    let (text, truth, page) = synth(&lines, |_, _| Vis::Keep);
    let boxed = geometry::boxed(&page);
    let seq = Seq::of_reading(&Reading::parse(&text).unwrap());
    let vision_of = |k: usize| boxed.word.iter().position(|w| *w == truth[k]);
    let mut m: Vec<Option<usize>> = (0..seq.len()).map(vision_of).collect();
    let start = |line: usize| seq.line.iter().position(|&l| l == line).unwrap();
    // "or offered sum ______ upon" is words 3..8 of lines 1 and 2.
    for d in 3..8 {
        m[start(1) + d] = vision_of(start(2) + d);
    }
    let loc = locate_paired(&seq, &vec![false; seq.len()], &m, &boxed);
    for d in 3..8 {
        let k = start(1) + d;
        assert_ne!(loc[k].how, Precision::Precise, "word {d} of line 1: {:?}", seq.texts[k]);
    }
}

#[test]
fn unconfirmed_tokens_are_shaded_or_unknown() {
    use Precision::{Approx, Precise, Unknown};
    let lines = vec![sl(40.0, 40.0, "Heading"), sl(40.0, 80.0, "alpha beta gamma"), sl(40.0, 120.0, "Footer")];
    let run = |vis: &dyn Fn(usize, &str) -> Vis| {
        let (text, truth, page) = synth(&lines, vis);
        let pc = unanimous(&text);
        let (loc, aligned, plain) = locate(&mut Aligner::new(), &pc, &geometry::boxed(&page));
        (loc, truth, aligned, plain)
    };
    // Clean: the words of the three-word line are precise; a line of one
    // word has no neighbour to confirm it.
    let (loc, truth, aligned, plain) = run(&|_, _| Vis::Keep);
    assert_eq!(loc.iter().map(|l| l.how).collect::<Vec<_>>(), [Unknown, Precise, Precise, Precise, Unknown]);
    assert_eq!((aligned, plain), (5, 5));
    assert_eq!(loc[2].word, Some(truth[2]));
    // Its two neighbours misread by Vision: the middle word has no
    // confirmation and is shaded between them (they are confirmed by it,
    // their own text aside).
    let (loc, truth, _, _) = run(&|k, _| if k == 1 || k == 3 { Vis::Misread } else { Vis::Keep });
    assert_eq!(loc.iter().map(|l| l.how).collect::<Vec<_>>(), [Unknown, Precise, Approx, Precise, Unknown]);
    assert!(loc[2].word.is_none() && contains(&loc[2].region[0], &truth[2]));
    // Its two neighbours not read at all: nothing on the line is confirmed.
    let (loc, _, _, _) = run(&|k, _| if k == 1 || k == 3 { Vis::Drop } else { Vis::Keep });
    assert_eq!(loc.iter().map(|l| l.how).collect::<Vec<_>>(), [Unknown; 5]);
}

#[test]
fn crops_show_the_whole_row_and_two_lines_above_and_below() {
    let line = |x: f64, y: f64, w: f64| Rect { x, y, width: w, height: LH };
    // Seven rows of a left column, and a right column with one row level
    // with row 4.
    let mut lines: Vec<Rect> = (0..7).map(|r| line(40.0, 40.0 + 40.0 * f64::from(r), 600.0)).collect();
    lines.push(line(900.0, 160.0, 300.0));
    lines.push(line(900.0, 400.0, 300.0));
    let c = context_crop(&lines, &[lines[3]]).unwrap();
    // Rows 1 to 5 (y 80 to 220), not rows 0 and 6.
    assert!(c.y < 80.0 && c.y > 60.0 && c.y + c.height > 220.0 + LH && c.y + c.height < 280.0, "{c:?}");
    // The whole row: the right column's line level with it.
    assert!(c.x < 40.0 && c.x + c.width > 1200.0, "{c:?}");
    // At the top of the page: what is missing above is a margin.
    let top = context_crop(&lines, &[lines[0]]).unwrap();
    assert!(top.y < 0.0 && top.y + top.height > 120.0 + LH && top.y + top.height < 160.0, "{top:?}");
    assert!(context_crop(&lines, &[]).is_none());
}
