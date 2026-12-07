//! Block-scope readers, the replacement guard, and the run's one worker pool:
//! hand-built Vision pages, fake readers, a fake cutter. No Vision, no model,
//! no image decoder.

use super::*;

// ---- a two-column page with a misread word in each column -------------------

/// The two-column page of the parent module, with Vision's "B-l" in the left
/// column and a second misread, "Rdo" for "Rda", in the right one.
fn flawed_columns() -> vision::Page {
    let mut lines = Vec::new();
    for row in 0..ROWS {
        #[allow(clippy::cast_precision_loss)]
        let y = 100.0 + 50.0 * row as f64;
        let right = cell('R', row);
        let right = if row == 3 {
            right.replacen("Rda", "Rdo", 1)
        } else {
            right
        };
        lines.push(text_line(&cell('L', row), 100.0, y));
        lines.push(text_line(&right, 1500.0, y));
    }
    page(lines)
}

/// What a model prints for one column: the true text (B-1, Rda).
fn column(c: char) -> String {
    (0..ROWS)
        .map(|r| cell(c, r).replace("B-l", "B-1"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Vision words of the left block are 0..18; the right block's are 18..36.
const B1_WORD: usize = ROWS * 3 - 1;
const RDA_WORD: usize = ROWS * 3 + 3 * 3;

fn left_is_block_zero(page: &vision::Page) {
    let layout = layout::group_page(page, &layout::Options::default());
    assert_eq!(layout.blocks.len(), 2);
    assert_eq!(layout.word_spans(&[3; 12]), [0..18, 18..36]);
    assert!(page.lines[layout.blocks[0].lines[0]].bounds.x < 1000.0);
}

fn replaced(prepared: &PreparedPage) -> Vec<(usize, &str, &str, Vec<String>)> {
    prepared
        .summary
        .replaced
        .iter()
        .map(|r| {
            (
                r.word,
                r.vision.as_str(),
                r.text.as_str(),
                r.readers.clone(),
            )
        })
        .collect()
}

#[test]
fn a_block_reader_corrects_a_word_in_each_column() {
    let page = flawed_columns();
    left_is_block_zero(&page);
    let outcomes = [
        block_ok("a", 0, &column('L')),
        block_ok("a", 1, &column('R')),
        block_ok("b", 0, &column('L')),
        block_ok("b", 1, &column('R')),
    ];
    let prepared = prepare_one(&page, &outcomes);
    let both = vec!["a".to_owned(), "b".to_owned()];
    assert_eq!(
        replaced(&prepared),
        [
            (B1_WORD, "B-l", "B-1", both.clone()),
            (RDA_WORD, "Rdo", "Rda", both)
        ]
    );
    assert_eq!(prepared.summary.discarded, Vec::new());
    assert_eq!(prepared.summary.disputed, Vec::new());
    assert_eq!(texts(&prepared)[ROWS - 1], "Lfa Lfb B-1");
    assert_eq!(texts(&prepared)[ROWS + 3], "Rda Rdb Rdc");
}

#[test]
fn a_block_reading_votes_only_on_its_own_blocks_words() {
    let page = flawed_columns();
    // Reader "a" reads the right block's crop but returns the left column's
    // text: anchored to the right block's words it matches nothing, and the
    // guardrail drops it. The block-0 readings are unaffected.
    let outcomes = [
        block_ok("a", 0, &column('L')),
        block_ok("a", 1, &column('L')),
        block_ok("b", 0, &column('L')),
        block_ok("b", 1, &column('R')),
    ];
    let prepared = prepare_one(&page, &outcomes);
    let s = &prepared.summary;
    assert_eq!(s.discarded.len(), 1, "{:?}", s.discarded);
    assert_eq!(
        (s.discarded[0].reader.as_str(), s.discarded[0].block),
        ("a", Some(1))
    );
    assert!(
        s.discarded[0].reason.contains('%'),
        "{}",
        s.discarded[0].reason
    );
    // Left column: both readers still agree. Right column: only "b" is left,
    // and one reading cannot outvote Vision.
    assert_eq!(
        replaced(&prepared),
        [(B1_WORD, "B-l", "B-1", vec!["a".to_owned(), "b".to_owned()])]
    );
    assert_eq!(s.disputed.len(), 1);
    assert_eq!(s.disputed[0].word, RDA_WORD);
    assert_eq!(texts(&prepared)[ROWS + 3], "Rdo Rdb Rdc");
}

#[test]
fn a_page_reader_and_a_block_reader_agree_across_scopes() {
    let page = flawed_columns();
    let whole = format!("{}\n{}", column('L'), column('R'));
    let outcomes = [
        ok("page", &whole),
        block_ok("blk", 0, &column('L')),
        block_ok("blk", 1, &column('R')),
    ];
    let prepared = prepare_one(&page, &outcomes);
    let both = vec!["page".to_owned(), "blk".to_owned()];
    assert_eq!(
        replaced(&prepared),
        [
            (B1_WORD, "B-l", "B-1", both.clone()),
            (RDA_WORD, "Rdo", "Rda", both)
        ]
    );
}

#[test]
fn a_page_reading_straight_across_is_kept_reordered_and_the_block_readers_still_win() {
    let page = flawed_columns();
    let across = (0..ROWS)
        .map(|r| format!("{} {}", cell('L', r).replace("B-l", "B-1"), cell('R', r)))
        .collect::<Vec<_>>()
        .join("\n");
    let outcomes = [
        ok("across", &across),
        block_ok("a", 0, &column('L')),
        block_ok("a", 1, &column('R')),
        block_ok("b", 0, &column('L')),
        block_ok("b", 1, &column('R')),
    ];
    let prepared = prepare_one(&page, &outcomes);
    assert_eq!(prepared.summary.replaced.len(), 2);
    assert_eq!(prepared.summary.discarded, Vec::new());
    let kept: Vec<(&str, Option<usize>)> = prepared
        .summary
        .reordered
        .iter()
        .map(|d| (d.reader.as_str(), d.block))
        .collect();
    assert_eq!(kept, [("across", None)]);
    let across = prepared
        .summary
        .readers
        .iter()
        .find(|r| r.reader == "across")
        .map(|r| (r.discarded, r.reordered));
    assert_eq!(across, Some((0, 1)));
}

#[test]
fn a_failed_block_call_costs_only_that_blocks_reading() {
    let page = flawed_columns();
    let outcomes = [
        block_ok("a", 0, &column('L')),
        block_ok("a", 1, &column('R')),
        block_ok("b", 0, &column('L')),
        block_failed("b", 1),
    ];
    let prepared = prepare_one(&page, &outcomes);
    let s = &prepared.summary;
    // The left column keeps both readings and is corrected.
    assert_eq!(replaced(&prepared).len(), 1);
    assert_eq!(replaced(&prepared)[0].0, B1_WORD);
    // The right column has one reading left: a dispute, not a replacement.
    assert_eq!(s.disputed.len(), 1);
    assert_eq!(s.disputed[0].word, RDA_WORD);
    assert_eq!(s.discarded.len(), 1);
    assert_eq!(s.discarded[0].block, Some(1));
    assert!(
        s.discarded[0]
            .private_reason
            .as_deref()
            .is_some_and(|r| r.contains("connection refused")),
        "{:?}",
        s.discarded[0]
    );
    let stats: Vec<(&str, usize, usize)> = s
        .readers
        .iter()
        .map(|r| (r.reader.as_str(), r.calls, r.failed))
        .collect();
    assert_eq!(stats, [("a", 2, 0), ("b", 2, 1)]);
}

#[test]
fn a_block_reading_for_a_block_the_page_does_not_have_is_discarded_not_a_panic() {
    let page = flawed_columns();
    let outcomes = [
        block_ok("a", 0, &column('L')),
        block_ok("a", 7, "stray text"),
    ];
    let prepared = prepare_one(&page, &outcomes);
    assert_eq!(prepared.summary.discarded.len(), 1);
    assert_eq!(prepared.summary.discarded[0].block, Some(7));
    assert!(
        prepared.summary.discarded[0].reason.contains("block 7"),
        "{}",
        prepared.summary.discarded[0].reason
    );
}

// ---- per-reader, per-page statistics ---------------------------------------

fn timed(mut outcome: ReadOutcome, started_ms: u64, elapsed_ms: u64) -> ReadOutcome {
    outcome.started = Duration::from_millis(started_ms);
    outcome.elapsed = Duration::from_millis(elapsed_ms);
    outcome
}

#[test]
fn reader_stats_count_calls_failures_and_discards_and_time_the_wall() {
    let page = flawed_columns();
    let outcomes = [
        timed(ok("p", &format!("{}\n{}", column('L'), column('R'))), 0, 40),
        timed(block_ok("b", 0, &column('L')), 10, 20),
        timed(block_failed("b", 1), 15, 30),
        timed(
            block_ok("g", 0, "garbage words that match nothing here at all"),
            12,
            8,
        ),
        timed(block_ok("g", 1, &column('R')), 50, 5),
    ];
    let prepared = prepare_one(&page, &outcomes);
    let stats = &prepared.summary.readers;
    let ms = Duration::from_millis;
    assert_eq!(
        stats[0],
        ReaderStats {
            reader: "p".into(),
            scope: Scope::Page,
            calls: 1,
            failed: 0,
            discarded: 0,
            reordered: 0,
            wall: ms(40),
        }
    );
    // Calls overlap: from the first start (10) to the last end (45).
    assert_eq!(
        stats[1],
        ReaderStats {
            reader: "b".into(),
            scope: Scope::Block,
            calls: 2,
            failed: 1,
            discarded: 0,
            reordered: 0,
            wall: ms(35),
        }
    );
    // The garbage reading of block 0 is dropped by the guardrail; the call
    // itself did not fail. Wall: first start 12, last end 55.
    assert_eq!(
        stats[2],
        ReaderStats {
            reader: "g".into(),
            scope: Scope::Block,
            calls: 2,
            failed: 0,
            discarded: 1,
            reordered: 0,
            wall: ms(43),
        }
    );
}

#[test]
fn a_configured_reader_with_no_calls_on_a_page_is_still_listed_with_its_scope() {
    let readers = [
        ReaderInfo {
            name: "blk".into(),
            scope: Scope::Block,
        },
        ReaderInfo {
            name: "pg".into(),
            scope: Scope::Page,
        },
    ];
    let prepared = prepare_page(&page(Vec::new()), &readers, &[], &Options::default());
    assert_eq!(
        prepared.summary.readers,
        [
            ReaderStats {
                reader: "blk".into(),
                scope: Scope::Block,
                calls: 0,
                failed: 0,
                discarded: 0,
                reordered: 0,
                wall: Duration::ZERO,
            },
            ReaderStats {
                reader: "pg".into(),
                scope: Scope::Page,
                calls: 0,
                failed: 0,
                discarded: 0,
                reordered: 0,
                wall: Duration::ZERO,
            },
        ]
    );
}

// ---- the heading: two overlapping lines read in the wrong order -------------

/// The first two lines of the committed letter geometry
/// (`tests/fixtures/layout/letter.txt`): the small sender line above and the
/// logo line, which overlap.
fn heading_boxes() -> [(f64, f64, f64, f64); 2] {
    let fixture = include_str!("../../../tests/fixtures/layout/letter.txt");
    let mut rows = fixture
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .skip(1)
        .take(2)
        .map(|l| {
            let v: Vec<f64> = l.split_whitespace().map(|n| n.parse().unwrap()).collect();
            (v[0], v[1], v[2], v[3])
        });
    [rows.next().unwrap(), rows.next().unwrap()]
}

/// A line of words laid out evenly in a box.
fn boxed_line(text: &str, (x, y, width, height): (f64, f64, f64, f64)) -> vision::Line {
    let words: Vec<&str> = text.split_whitespace().collect();
    #[allow(clippy::cast_precision_loss)]
    let each = width / words.len() as f64;
    let list = words
        .iter()
        .enumerate()
        .map(|(i, w)| {
            #[allow(clippy::cast_precision_loss)]
            let left = x + each * i as f64;
            vision::Word {
                text: (*w).to_owned(),
                bounds: rect(left, y, each, height),
                corners: corners(rect(left, y, each, height)),
            }
        })
        .collect();
    let bounds = rect(x, y, width, height);
    vision::Line {
        text: text.to_owned(),
        candidates: vec![text.to_owned()],
        bounds,
        corners: corners(bounds),
        words: list,
    }
}

const BODY: &str = "Dear borrower we are writing to you about your renewal for the year\nbecause we need more information from you about the items you borrowed\non your account today so please reply as soon as you are able to do so";

/// The heading as Vision lists it (the logo line first, the sender line
/// second; the layout puts the sender line, which is higher, first) and a
/// paragraph far below.
fn heading_page() -> vision::Page {
    let [small, logo] = heading_boxes();
    let mut lines = vec![
        boxed_line("Regional Library Network", logo),
        boxed_line("Department of Archives", small),
    ];
    for (i, text) in BODY.lines().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        lines.push(text_line(text, 274.0, 600.0 + 50.0 * i as f64));
    }
    vision::Page {
        width: 2550,
        height: 3300,
        lines,
    }
}

#[test]
fn the_layout_lists_overlapping_heading_lines_top_then_bottom() {
    // The committed geometry: the small line (y 118..149) and the logo line
    // (y 131..191). They overlap vertically by 18 px, 58 % of the smaller
    // height, so the row rule puts them in one row; they overlap
    // horizontally by 377 of the smaller's 380 px, so they are stacked, not
    // side by side. Stacked lines are listed top first by vertical centre
    // (133.5 before 161), whatever their left edges (the logo line starts
    // at 226, the small line at 352).
    let [small, logo] = heading_boxes();
    assert_eq!(small, (352.0, 118.0, 380.0, 31.0));
    assert_eq!(logo, (226.0, 131.0, 503.0, 60.0));
    let v_overlap = (small.1 + small.3).min(logo.1 + logo.3) - small.1.max(logo.1);
    assert!((v_overlap - 18.0).abs() < 1e-9 && v_overlap / small.3 >= 0.5);
    let h_overlap = (small.0 + small.2).min(logo.0 + logo.2) - small.0.max(logo.0);
    assert!((h_overlap - 377.0).abs() < 1e-9 && h_overlap / small.2 > 0.98);

    let page = heading_page();
    let layout = layout::group_page(&page, &layout::Options::default());
    // Line 0 is the logo line (lower), line 1 the sender line (upper).
    assert_eq!(layout.blocks[0].lines, [1, 0]);
    assert!(page.lines[0].bounds.y > page.lines[1].bounds.y);
    let words = flat_words(&page, &layout);
    assert_eq!(
        &words[..6],
        [
            "Department",
            "of",
            "Archives",
            "Regional",
            "Library",
            "Network"
        ]
    );
}

/// The heading as a model reads it top to bottom: the layout's order.
const HEADING_TOP_TO_BOTTOM: &str = "Department of Archives Regional Library Network";
/// The heading with the logo line first, as Vision lists it: the layout's
/// order reversed.
const HEADING_LOGO_FIRST: &str = "Regional Library Network Department of Archives";

#[test]
fn a_heading_read_top_to_bottom_agrees_with_the_layout_and_changes_nothing() {
    let page = heading_page();
    let reading = format!("{HEADING_TOP_TO_BOTTOM}\n{BODY}");
    let prepared = prepare_one(&page, &[ok("a", &reading), ok("b", &reading)]);
    let s = &prepared.summary;
    assert_eq!(s.replaced, Vec::new());
    assert_eq!(s.held_dissimilar, Vec::new());
    assert_eq!(s.disputed, Vec::new());
    assert_eq!(s.discarded, Vec::new());
    assert_eq!(texts(&prepared)[0], "Department of Archives");
    assert_eq!(texts(&prepared)[1], "Regional Library Network");
}

#[test]
fn a_heading_read_logo_first_cannot_replace_words_with_unrelated_ones() {
    let page = heading_page();
    let reading = format!("{HEADING_LOGO_FIRST}\n{BODY}");
    let prepared = prepare_one(&page, &[ok("a", &reading), ok("b", &reading)]);
    let s = &prepared.summary;
    // The aligner pairs the swapped lines word for word and both readers
    // "agree" on six wrong replacements. None is similar to Vision's word, so
    // none is applied; each is held and disputed.
    assert_eq!(s.replaced, Vec::new());
    assert_eq!(s.held_dissimilar.len(), 6, "{:?}", s.held_dissimilar);
    assert_eq!(s.disputed.len(), 6);
    assert_eq!(
        (
            s.held_dissimilar[0].vision.as_str(),
            s.held_dissimilar[0].text.as_str(),
            s.held_dissimilar[0].readers.clone()
        ),
        (
            "Department",
            "Regional",
            vec!["a".to_owned(), "b".to_owned()]
        )
    );
    assert_eq!(s.disputed[0].word, 0);
    assert_eq!(
        s.disputed[0].alternatives,
        [Alternative {
            text: Some("Regional".into()),
            readers: vec!["a".to_owned(), "b".to_owned()]
        }]
    );
    assert_eq!(texts(&prepared)[0], "Department of Archives");
    assert_eq!(texts(&prepared)[1], "Regional Library Network");
}

#[test]
fn the_heading_swapped_but_a_block_reader_agreeing_with_the_layout_changes_nothing() {
    // A block reader that reads the heading block the way the layout lists
    // it breaks the "agreement": one reading for, one against.
    let page = heading_page();
    let swapped = format!("{HEADING_LOGO_FIRST}\n{BODY}");
    let prepared = prepare_one(
        &page,
        &[
            ok("page", &swapped),
            block_ok("blk", 0, "Department of Archives\nRegional Library Network"),
        ],
    );
    assert_eq!(prepared.summary.replaced, Vec::new());
    assert_eq!(prepared.summary.held_dissimilar, Vec::new());
    assert_eq!(texts(&prepared)[0], "Department of Archives");
}

// ---- the similarity guard ---------------------------------------------------

fn replace(text: &str, readings: &[usize]) -> Decision {
    Decision::Replace {
        text: text.to_owned(),
        readings: readings.to_vec(),
    }
}

fn similar_replacement(vision: &str, text: &str) -> bool {
    match apply_decision(vision, &replace(text, &[0, 1])) {
        Applied::Replace(_) => true,
        Applied::Dissimilar(t) => {
            assert_eq!(t, text);
            false
        }
        other => panic!("{vision:?} -> {text:?}: {other:?}"),
    }
}

#[test]
fn a_replacement_within_half_the_longer_length_is_applied() {
    // distance / longer length <= 0.5
    assert!(similar_replacement("ab", "ac")); // 1 / 2: exactly one half
    assert!(similar_replacement("abcd", "abxy")); // 2 / 4
    assert!(similar_replacement("abc", "abcdef")); // 3 / 6
    assert!(similar_replacement("B-l", "B-1")); // 1 / 3
    assert!(similar_replacement("Regional", "regional")); // 1 / 8
    assert!(similar_replacement("chance", "change"));
}

#[test]
fn a_replacement_above_half_the_longer_length_is_held() {
    assert!(!similar_replacement("abc", "axy")); // 2 / 3
    assert!(!similar_replacement("abcde", "abxyz")); // 3 / 5
    assert!(!similar_replacement("abc", "abcdefg")); // 4 / 7
    assert!(!similar_replacement("Regional", "RLN"));
    assert!(!similar_replacement("Library", "of"));
    // A one-character word that changes at all is wholly different: 1 / 1.
    assert!(!similar_replacement("l", "1"));
    assert!(!similar_replacement("O", "0"));
}

#[test]
fn the_comparison_is_case_sensitive_and_ignores_surrounding_whitespace() {
    // Upper to lower case changes both characters of a two-letter word.
    assert!(!similar_replacement("AB", "ab"));
    assert!(similar_replacement("ABCD", "ABcd")); // 2 / 4
    assert!(similar_replacement(" B-l ", "B-1"));
    assert!(similar_replacement("B-l", "\tB-1\n"));
    assert!(!similar_replacement(" ab ", "xy"));
}

#[test]
fn the_digit_rule_still_applies_and_comes_before_the_similarity_check() {
    // One reader, a digit: held by the digit rule even though dissimilar.
    assert_eq!(
        apply_decision("4O", &replace("forty", &[1])),
        Applied::Held("forty".into())
    );
    // Two readers agree on a dissimilar digit word: dissimilar.
    assert_eq!(
        apply_decision("4O", &replace("forty", &[0, 1])),
        Applied::Dissimilar("forty".into())
    );
    // Two readers, similar: applied.
    assert_eq!(
        apply_decision("4O", &replace("40", &[0, 1])),
        Applied::Replace("40".into())
    );
}

#[test]
fn is_similar_is_symmetric_and_total() {
    for (a, b) in [
        ("", ""),
        ("a", ""),
        ("", "a"),
        ("é", "e"),
        ("日本語", "日本"),
    ] {
        assert_eq!(is_similar(a, b), is_similar(b, a), "{a:?} {b:?}");
    }
    assert!(is_similar("", ""));
    assert!(!is_similar("a", ""));
    assert!(is_similar("日本語", "日本")); // 1 / 3, in characters not bytes
}

// ---- the run ----------------------------------------------------------------

/// A block reader for the two-column page: it answers a crop with the true
/// text of the column it starts in.
struct Columns {
    name: &'static str,
    calls: AtomicUsize,
}

impl Columns {
    fn boxed(name: &'static str) -> Box<dyn Reader> {
        Box::new(Self {
            name,
            calls: AtomicUsize::new(0),
        })
    }
}

impl Reader for Columns {
    fn name(&self) -> &str {
        self.name
    }
    fn scope(&self) -> Scope {
        Scope::Block
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let text = String::from_utf8_lossy(image);
        let x: u32 = text.split(':').nth(2).and_then(|x| x.parse().ok()).unwrap();
        Ok(column(if x < 1000 { 'L' } else { 'R' }))
    }
}

fn run_columns(
    pages: usize,
    readers: &[Box<dyn Reader>],
    cutter: &FakeCutter,
) -> Vec<PreparedPage> {
    let images: Vec<Vec<u8>> = (0..pages)
        .map(|p| vec![u8::try_from(p).unwrap() + 1])
        .collect();
    prepare_with(
        &images,
        || (0..pages).map(|_| Ok(flawed_columns())).collect(),
        readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        cutter,
    )
    .unwrap()
}

#[test]
fn every_block_of_every_page_is_cut_once_per_page_and_read_by_every_block_reader() {
    let cutter = FakeCutter::default();
    let readers = [Columns::boxed("a"), Columns::boxed("b")];
    let pages = run_columns(2, &readers, &cutter);

    // One cut call per page, holding all the page's rectangles: the page is
    // decoded once, not once per block.
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 2);
    let seen = cutter.seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    for rects in seen.iter() {
        // Lines are 40 px high: margin 20 px. Left block: x 100, y 100, five
        // lines of 50 px pitch; right block at x 1500.
        assert_eq!(rects.len(), 2);
        let left = rects.iter().find(|r| r.x < 1000).unwrap();
        let right = rects.iter().find(|r| r.x >= 1000).unwrap();
        assert_eq!((left.x, left.y), (80, 80));
        assert_eq!((right.x, right.y), (1480, 80));
        assert_eq!(left.y + left.height, 100 + 5 * 50 + 40 + 20);
    }
    for page in &pages {
        assert_eq!(page.summary.replaced.len(), 2);
        assert_eq!(page.summary.discarded, Vec::new());
        // Two readers, two blocks each, in reader then block order.
        let calls: Vec<(&str, Option<usize>)> = page
            .readings
            .iter()
            .map(|o| (o.reader.as_str(), o.block))
            .collect();
        assert_eq!(
            calls,
            [
                ("a", Some(0)),
                ("a", Some(1)),
                ("b", Some(0)),
                ("b", Some(1))
            ]
        );
        assert_eq!(page.summary.crops.cut, 2);
        assert_eq!(page.summary.crops.failed, 0);
        let stats: Vec<(&str, Scope, usize)> = page
            .summary
            .readers
            .iter()
            .map(|r| (r.reader.as_str(), r.scope, r.calls))
            .collect();
        assert_eq!(stats, [("a", Scope::Block, 2), ("b", Scope::Block, 2)]);
    }
    assert_eq!(texts(&pages[0])[ROWS - 1], "Lfa Lfb B-1");
}

#[test]
fn the_crop_of_each_page_comes_from_that_pages_image() {
    // Page images are the one byte 1, 2, 3, and the fake cutter starts every
    // crop with the byte of the image it was given.
    let counters = Counters::default();
    let mut reader = Echo::new("bk", &counters);
    reader.scope = Scope::Block;
    reader.nap = Duration::ZERO;
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(reader)];
    let cutter = FakeCutter::default();
    let pages = run_columns(3, &readers, &cutter);
    assert_eq!(pages.len(), 3);
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 3);
    let seen = counters.seen.lock().unwrap();
    for page_byte in 1..=3 {
        let crops = seen
            .iter()
            .filter(|r| r.starts_with(&format!("bk:crop:{page_byte}:")))
            .count();
        assert_eq!(crops, 2, "page {page_byte}: {seen:?}");
    }
    assert_eq!(seen.len(), 6);
}

#[test]
fn a_run_with_only_page_readers_never_cuts() {
    let cutter = FakeCutter::default();
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Fixed("a", Some(READING_PARAGRAPH))),
        Box::new(Fixed("b", Some(READING_PARAGRAPH))),
    ];
    let images = vec![TINY_JPEG.to_vec()];
    let pages = prepare_with(
        &images,
        || vec![Ok(paragraph())],
        &readers,
        &Options::default(),
        &cutter,
    )
    .unwrap();
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 0);
    assert_eq!(pages[0].summary.crops, CropStats::default());
    assert_eq!(pages[0].summary.replaced.len(), 1);
}

#[test]
fn a_crop_that_cannot_be_cut_costs_only_that_blocks_reading() {
    let cutter = FakeCutter {
        fail: Some(1),
        ..FakeCutter::default()
    };
    let readers = [Columns::boxed("a"), Columns::boxed("b")];
    let pages = run_columns(1, &readers, &cutter);
    let page = &pages[0];
    let s = &page.summary;
    assert_eq!((s.crops.cut, s.crops.failed), (1, 1));
    // The block-1 call never happened for either reader: no image to send.
    let failed: Vec<(&str, Option<usize>)> = page
        .readings
        .iter()
        .filter(|o| matches!(o.result, Err(ReadError::Image(_))))
        .map(|o| (o.reader.as_str(), o.block))
        .collect();
    assert_eq!(failed, [("a", Some(1)), ("b", Some(1))]);
    assert_eq!(s.discarded.len(), 2);
    assert!(
        s.discarded[0]
            .private_reason
            .as_deref()
            .is_some_and(|r| r.contains("no pixels")),
        "{:?}",
        s.discarded
    );
    // The left block, whose crop was cut, is read and corrected.
    assert_eq!(s.replaced.len(), 1);
    assert_eq!(s.replaced[0].word, B1_WORD);
    assert!(texts(page)[ROWS + 3].starts_with("Rdo"));
}

#[test]
fn a_block_with_no_words_is_not_cut_and_not_read() {
    let mut p = flawed_columns();
    p.lines.push(text_line("x", 100.0, 1500.0));
    p.lines.last_mut().unwrap().words.clear();
    let cutter = FakeCutter::default();
    let readers = [Columns::boxed("a")];
    let pages = prepare_with(
        &[vec![1u8]],
        || vec![Ok(p)],
        &readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        &cutter,
    )
    .unwrap();
    assert_eq!(pages[0].summary.blocks, 3);
    assert_eq!(cutter.seen.lock().unwrap()[0].len(), 2);
    assert_eq!(pages[0].readings.len(), 2);
}

#[test]
fn crops_over_the_paddleocr_pixel_limit_are_counted() {
    // A block 2400 x 900 px with its margin is 2.2 million pixels; a small
    // one is not.
    let big = text_line("big block of text here", 100.0, 100.0);
    let mut big = big;
    big.bounds = rect(100.0, 100.0, 2400.0, 900.0);
    let small = text_line("small", 100.0, 2000.0);
    let cutter = FakeCutter::default();
    let readers = [Columns::boxed("a")];
    let pages = prepare_with(
        &[vec![1u8]],
        || vec![Ok(page(vec![big, small]))],
        &readers,
        &Options::default(),
        &cutter,
    )
    .unwrap();
    let crops = pages[0].summary.crops;
    assert_eq!((crops.cut, crops.oversize), (2, 1), "{crops:?}");
}

#[test]
fn the_worker_bound_holds_across_page_and_block_calls_together() {
    // Three page calls take 150 ms each and start at once. Vision "finishes"
    // after 60 ms, and then six block calls of 30 ms are ready while the page
    // calls still run. With four workers at most four calls overlap in all,
    // and the fourth worker must be able to take a block call while the
    // three page calls run: a separate pool per kind would show up to nine at
    // once, and one that waits for the page calls would never reach four.
    let counters = Counters::default();
    let mut page_reader = Echo::new("pg", &counters);
    page_reader.nap = Duration::from_millis(150);
    let mut block_reader = Echo::new("bk", &counters);
    block_reader.scope = Scope::Block;
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(page_reader), Box::new(block_reader)];
    let images: Vec<Vec<u8>> = vec![vec![1], vec![2], vec![3]];
    let options = Options {
        workers: 4,
        keep_readings: true,
        ..Options::default()
    };
    let cutter = FakeCutter::default();
    let pages = prepare_with(
        &images,
        || {
            thread::sleep(Duration::from_millis(60));
            images.iter().map(|_| Ok(flawed_columns())).collect()
        },
        &readers,
        &options,
        &cutter,
    )
    .unwrap();
    assert_eq!(pages.len(), 3);
    // 3 page calls, 3 pages x 2 blocks of block calls.
    assert_eq!(counters.seen.lock().unwrap().len(), 3 + 6);
    let peak = counters.peak.load(Ordering::SeqCst);
    assert_eq!(peak, 4, "peak concurrency {peak}");
    for page in &pages {
        assert_eq!(page.readings.len(), 3);
        assert_eq!(page.summary.readers[0].calls, 1);
        assert_eq!(page.summary.readers[1].calls, 2);
        // Page calls started at once; block calls only once Vision had
        // answered and the crops were cut.
        for o in &page.readings {
            match o.block {
                None => assert!(o.started < Duration::from_millis(50), "{:?}", o.started),
                Some(_) => assert!(o.started >= Duration::from_millis(60), "{:?}", o.started),
            }
        }
    }
}

#[test]
fn a_panicking_reader_costs_only_its_own_call_in_the_block_pool() {
    struct Boom;
    impl Reader for Boom {
        fn name(&self) -> &'static str {
            "boom"
        }
        fn scope(&self) -> Scope {
            Scope::Block
        }
        fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
            panic!("a bug in a reader");
        }
    }
    let cutter = FakeCutter::default();
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Boom), Columns::boxed("a")];
    let pages = run_columns(1, &readers, &cutter);
    let s = &pages[0].summary;
    assert_eq!(s.readers[0].failed, 2);
    assert_eq!(s.readers[1].failed, 0);
    assert!(
        s.discarded.iter().all(|d| d.reader == "boom"),
        "{:?}",
        s.discarded
    );
}

#[test]
fn a17_a_reader_whose_name_or_scope_panics_costs_only_itself() {
    struct NameBoom;
    impl Reader for NameBoom {
        fn name(&self) -> &'static str {
            panic!("a bug in name()");
        }
        fn scope(&self) -> Scope {
            Scope::Block
        }
        fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
            Ok("never used".to_owned())
        }
    }
    struct ScopeBoom;
    impl Reader for ScopeBoom {
        fn name(&self) -> &'static str {
            "scope-boom"
        }
        fn scope(&self) -> Scope {
            panic!("a bug in scope()");
        }
        fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
            Ok("never used".to_owned())
        }
    }
    let cutter = FakeCutter::default();
    let readers: Vec<Box<dyn Reader>> =
        vec![Box::new(NameBoom), Box::new(ScopeBoom), Columns::boxed("a")];
    let pages = run_columns(1, &readers, &cutter);
    let s = &pages[0].summary;
    // The good reader is unaffected.
    assert_eq!(s.readers.len(), 3);
    assert_eq!(s.readers[2].reader, "a");
    assert_eq!(s.readers[2].failed, 0);
    assert!(
        s.readers[0].reader.contains("name() panicked"),
        "{:?}",
        s.readers[0]
    );
    assert_eq!(s.readers[1].reader, "scope-boom");
    assert_eq!(s.readers[1].calls, 1, "a reader with no scope reads pages");
}

#[test]
fn a11_a_reading_over_a_mebibyte_is_a_failed_call_not_a_reading() {
    struct Rambler;
    impl Reader for Rambler {
        fn name(&self) -> &'static str {
            "rambler"
        }
        fn scope(&self) -> Scope {
            Scope::Block
        }
        fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
            Ok("word ".repeat(300_000))
        }
    }
    let cutter = FakeCutter::default();
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Rambler), Columns::boxed("a")];
    let pages = run_columns(1, &readers, &cutter);
    let page = &pages[0];
    assert_eq!(page.summary.readers[0].failed, 2, "both block calls failed");
    assert!(
        page.readings
            .iter()
            .filter(|o| o.reader == "rambler")
            .all(|o| matches!(o.result, Err(ReadError::TooLarge(n)) if n == 1 << 20)),
        "{:?}",
        page.readings
    );
    assert_eq!(page.summary.readers[1].failed, 0);
}

// ---- the summary text ---------------------------------------------------------

#[test]
fn the_summary_reports_scope_calls_failures_discards_and_wall_time_per_reader() {
    let outcomes = [
        timed(ok("p", &format!("{}\n{}", column('L'), column('R'))), 0, 40),
        timed(block_ok("b", 0, &column('L')), 10, 20),
        timed(block_failed("b", 1), 10, 40),
    ];
    let text = prepare_one(&flawed_columns(), &outcomes)
        .summary
        .to_string();
    for needle in [
        "reader p (page): calls 1, failed 0, discarded 0, re-ordered 0, wall 0.04s",
        "reader b (block): calls 2, failed 1, discarded 0, re-ordered 0, wall 0.04s",
        "discarded b (block 1): failed: connection failed",
    ] {
        assert!(text.contains(needle), "summary lacks {needle:?}:\n{text}");
    }
}

#[test]
fn the_summary_counts_held_dissimilar_replacements_separately() {
    let reading = format!("{HEADING_LOGO_FIRST}\n{BODY}");
    let prepared = prepare_one(&heading_page(), &[ok("a", &reading), ok("b", &reading)]);
    let text = prepared.summary.with_text().to_string();
    for needle in [
        "0 replaced",
        "6 disputed",
        "6 held: dissimilar",
        "held word 0: Department -> Regional (a, b); not similar to Vision's word",
    ] {
        assert!(text.contains(needle), "summary lacks {needle:?}:\n{text}");
    }
    let safe = prepared.summary.to_string();
    assert!(
        safe.contains("held word 0 (a, b); not similar to Vision's word"),
        "{safe}"
    );
    assert!(
        !safe.contains("Regional") && !safe.contains("Department"),
        "{safe}"
    );
}

#[test]
fn the_summary_reports_the_crops() {
    let cutter = FakeCutter {
        fail: Some(1),
        ..FakeCutter::default()
    };
    let readers = [Columns::boxed("a")];
    let pages = run_columns(1, &readers, &cutter);
    let text = pages[0].summary.to_string();
    assert!(
        text.contains("crops: 1 cut, 1 failed, 0 over 1003520 px"),
        "{text}"
    );
}
