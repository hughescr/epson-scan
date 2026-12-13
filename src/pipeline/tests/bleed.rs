//! The bleed-through step inside the run (`--duplex`): the back's words that
//! are the front showing through leave its page, its crops are cut from the
//! page with them painted out, and a page that loses nothing is as without
//! the step.

use std::sync::atomic::AtomicBool;

use super::*;
use crate::bleed::{Pairing, Report};
use crate::imageio::GrayImage;
use crate::orient::Turn;
use crate::pipeline::crop::mask::Run as MaskRun;
use crate::reader::Scope;

/// The sides, at 300 dpi: 4 x 2 inches.
const W: usize = 1200;
const H: usize = 600;
const PAPER: u8 = 240;
/// Front pixel `(x, y)` is behind back pixel `(W - 1 - x - DX, y - DY)`.
const DX: usize = 6;
const DY: usize = 4;
/// The first byte of the page the cutter paints.
const PAINTED: u8 = 9;

/// A box: left, top, width, height.
type Area = (usize, usize, usize, usize);

/// A made-up word: strokes of varied widths and heights in `area`.
fn draw(px: &mut [u8], area: Area, ink: u8, seed: usize) {
    let (left, top, width, height) = area;
    let mut at = left;
    let mut state = seed;
    while at + 4 < left + width {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345) % (1 << 31);
        let stroke = 2 + state % 3;
        let from = top + (state >> 3) % (height / 3);
        let to = top + height - (state >> 7) % (height / 4);
        for row in from..to {
            for col in at..(at + stroke).min(left + width) {
                px[row * W + col] = ink;
            }
        }
        at += stroke + 3 + (state >> 11) % 6;
    }
}

/// `side` with the front `other` showing through it at a fifth of its ink.
fn with_bleed(side: &[u8], front: &[u8]) -> Vec<u8> {
    let mut out = side.to_vec();
    for y in 0..H - DY {
        for x in 0..W - DX {
            let (fx, fy) = (W - 1 - x - DX, y + DY);
            let ink = f64::from(PAPER - front[fy * W + fx].min(PAPER));
            let v = f64::from(out[y * W + x]) - 0.2 * ink;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                out[y * W + x] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn sides() -> [Vec<u8>; 2] {
    let mut front = vec![PAPER; W * H];
    draw(&mut front, (100, 100, 300, 40), 30, 1);
    draw(&mut front, (600, 300, 260, 40), 30, 2);
    let mut back = vec![PAPER; W * H];
    draw(&mut back, (150, 460, 300, 40), 30, 3);
    let back = with_bleed(&back, &front);
    [front, back]
}

fn line(text: &str, area: Area) -> vision::Line {
    let f = |v: usize| f64::from(u32::try_from(v).unwrap());
    let bounds = rect(f(area.0), f(area.1), f(area.2), f(area.3));
    vision::Line {
        text: text.to_owned(),
        candidates: vec![text.to_owned()],
        bounds,
        corners: corners(bounds),
        words: vec![vision::Word {
            text: text.to_owned(),
            bounds,
            corners: corners(bounds),
        }],
    }
}

fn pages() -> Vec<Result<vision::Page, VisionError>> {
    let side = |lines| {
        Ok(vision::Page {
            width: u32::try_from(W).unwrap(),
            height: u32::try_from(H).unwrap(),
            lines,
        })
    };
    vec![
        side(vec![
            line("alpha", (100, 100, 300, 40)),
            line("beta", (600, 300, 260, 40)),
        ]),
        side(vec![
            // The front's first word as it shows through the back.
            line("ghost", (W - 100 - 300 - DX, 100 - DY, 300, 40)),
            line("real", (150, 460, 300, 40)),
        ]),
    ]
}

/// How the sheet cutter's painter behaves.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Paint {
    /// Paints every run asked for.
    All,
    /// Fails.
    Fails,
    /// Paints nothing (no reliable paper colour anywhere).
    Nothing,
}

/// Serves the sides' grey pixels (image `[1]` the front, `[2]` the back),
/// paints a whole page as the page `[PAINTED]`, and keeps the first byte of
/// the page every crop was cut from.
struct SheetCutter {
    sides: [Vec<u8>; 2],
    paint: Paint,
    /// Set when the sides are decoded: a stop asked for while the sheet is
    /// judged.
    stop_on_decode: Option<Arc<AtomicBool>>,
    decoded: AtomicUsize,
    painted: Mutex<Vec<(u8, usize)>>,
    cropped_from: Mutex<Vec<u8>>,
}

impl SheetCutter {
    fn new() -> Self {
        Self {
            sides: sides(),
            paint: Paint::All,
            stop_on_decode: None,
            decoded: AtomicUsize::new(0),
            painted: Mutex::new(Vec::new()),
            cropped_from: Mutex::new(Vec::new()),
        }
    }
}

impl Cutter for SheetCutter {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        self.cropped_from.lock().unwrap().push(image[0]);
        rects.iter().map(|_| Ok(b"crop".to_vec())).collect()
    }

    fn paint_page(&self, image: &[u8], mask: &[MaskRun]) -> Result<crop::PaintedPage, String> {
        self.painted.lock().unwrap().push((image[0], mask.len()));
        match self.paint {
            Paint::All => Ok(crop::PaintedPage {
                bytes: vec![PAINTED],
                painted: mask.to_vec(),
            }),
            Paint::Nothing => Ok(crop::PaintedPage {
                bytes: vec![PAINTED],
                painted: Vec::new(),
            }),
            Paint::Fails => Err("it is over the painter's limit".to_owned()),
        }
    }

    fn cut_gray(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<GrayImage, String>> {
        self.decoded.fetch_add(1, Ordering::SeqCst);
        if let Some(stop) = &self.stop_on_decode {
            stop.store(true, Ordering::SeqCst);
        }
        rects
            .iter()
            .map(|r| {
                let side = usize::from(image[0]).checked_sub(1);
                match side.and_then(|s| self.sides.get(s)) {
                    Some(px) if r.width as usize == W && r.height as usize == H => {
                        GrayImage::new(r.width, r.height, px.clone())
                            .ok_or_else(|| "bad size".to_owned())
                    }
                    _ => Err("only a whole side".to_owned()),
                }
            })
            .collect()
    }
}

/// A block reader that reads every crop as nothing in particular.
struct Blocks;

impl Reader for Blocks {
    fn name(&self) -> &'static str {
        "blocks"
    }
    fn scope(&self) -> Scope {
        Scope::Block
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok("x".to_owned())
    }
}

fn run(bleed_through: Option<Pairing>) -> (Vec<PreparedPage>, SheetCutter) {
    let cutter = SheetCutter::new();
    let prepared = run_with(&cutter, bleed_through, &Options::default(), None);
    (prepared, cutter)
}

/// A run of the two sides with `cutter`, one block reader, and `options`'
/// budgets.
fn run_with(
    cutter: &SheetCutter,
    bleed_through: Option<Pairing>,
    options: &Options,
    stop: Option<&AtomicBool>,
) -> Vec<PreparedPage> {
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Blocks)];
    let options = Options {
        dpi: 300.0,
        bleed_through,
        ..options.clone()
    };
    let images = [vec![1u8], vec![2u8]];
    prepare_stoppable(&images, pages, &readers, &options, cutter, stop).unwrap()
}

fn words(page: &PreparedPage) -> Vec<&str> {
    page.lines
        .iter()
        .flat_map(|l| &l.words)
        .map(|w| w.text.as_str())
        .collect()
}

#[test]
fn the_fronts_print_showing_through_the_back_is_removed_and_painted_out() {
    let (off, off_cutter) = run(None);
    let (on, on_cutter) = run(Some(Pairing::consecutive(2)));
    assert_eq!(words(&off[1]), ["ghost", "real"]);
    assert_eq!(words(&on[1]), ["real"]);
    assert!(off[1].summary.bleed.is_none());
    let report = on[1].summary.bleed.clone().unwrap();
    assert_eq!(
        Report {
            elapsed: std::time::Duration::ZERO,
            ..report
        },
        Report {
            words: 2,
            judged: 1,
            removed_words: 1,
            removed_lines: 1,
            painted: true,
            blocks_before: 2,
            blocks_after: 1,
            ..Report::default()
        }
    );
    // The back was painted once; its crops were cut from the painted page,
    // the front's from its own.
    let painted = on_cutter.painted.lock().unwrap().clone();
    assert_eq!(painted.len(), 1);
    assert_eq!(painted[0].0, 2);
    let from = on_cutter.cropped_from.lock().unwrap().clone();
    assert!(from.contains(&PAINTED) && from.contains(&1), "{from:?}");
    assert!(!from.contains(&2), "{from:?}");
    assert!(off_cutter.painted.lock().unwrap().is_empty());

    // The front lost nothing: it is as without the step.
    assert_eq!(on[0].summary.bleed.as_ref().unwrap().removed_words, 0);
    assert_eq!(format!("{:?}", on[0].lines), format!("{:?}", off[0].lines));
    assert_eq!(
        format!("{:?}", on[0].summary.replaced),
        format!("{:?}", off[0].summary.replaced)
    );
    // The summary says what was removed, in counts only.
    let text = on[1].summary.to_string();
    assert!(
        text.contains("bleed-through: removed 1 of 2 words"),
        "{text}"
    );
    assert!(!text.contains("ghost"), "{text}");
}

#[test]
fn keep_and_an_unpaired_page_change_nothing() {
    let (off, _) = run(None);
    // No pair in the run: neither side has a partner.
    let (alone, cutter) = run(Some(Pairing::of_pairs(2, &[])));
    for (a, b) in off.iter().zip(&alone) {
        assert_eq!(format!("{:?}", a.lines), format!("{:?}", b.lines));
        assert!(b.summary.bleed.is_none());
    }
    assert!(cutter.painted.lock().unwrap().is_empty());
    assert_eq!(cutter.decoded.load(Ordering::SeqCst), 0);
}

#[test]
fn the_painted_pages_are_kept_for_the_tiebreaker_only_when_asked_for() {
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Blocks)];
    let options = Options {
        dpi: 300.0,
        bleed_through: Some(Pairing::consecutive(2)),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8]];
    for keep in [true, false] {
        let cutter = SheetCutter::new();
        let recognize = || Recognition::from(pages());
        let (prepared, painted, _) =
            prepare_painted(&images, recognize, &readers, &options, &cutter, None, keep).unwrap();
        assert_eq!(words(&prepared[1]), ["real"]);
        if keep {
            assert_eq!(painted, [None, Some(vec![PAINTED])]);
        } else {
            assert!(painted.is_empty());
        }
    }
}

/// A page reader: as a batch reader (as `engine:ovis` is) it records the
/// first byte of each item of each batch call; as a reader of the pool it
/// records the first byte of each page it reads. With a policy it asks for
/// its pages reshaped (which the sheet cutter cannot do: they go as they
/// are).
struct Pages {
    name: &'static str,
    batch: Option<usize>,
    policy: Option<crate::reader::PagePolicy>,
    seen: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl Pages {
    fn new(name: &'static str, batch: Option<usize>) -> Self {
        Self {
            name,
            batch,
            policy: None,
            seen: Arc::default(),
        }
    }
}

impl Reader for Pages {
    fn name(&self) -> &str {
        self.name
    }
    fn scope(&self) -> Scope {
        Scope::Page
    }
    fn batch_limit(&self) -> Option<usize> {
        self.batch
    }
    fn page_policy(&self) -> Option<crate::reader::PagePolicy> {
        self.policy
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.seen.lock().unwrap().push(vec![image[0]]);
        Ok("alpha beta".to_owned())
    }
    fn read_batch(&self, items: &[crate::reader::BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.seen
            .lock()
            .unwrap()
            .push(items.iter().map(|i| i.image[0]).collect());
        items.iter().map(|_| Ok("alpha beta".to_owned())).collect()
    }
}

#[test]
fn a_page_with_no_words_left_after_the_bleed_through_step_is_not_sent_to_the_page_readers() {
    // Two sheets: the first back's only word is the front showing through,
    // the second back has a word of its own too. After the step the first
    // back has no word: a page reading could only confirm or dispute words
    // it does not have, so no page reader is asked about it (a batch reader,
    // a reader of the pool, a batch reader of reshaped pages); the other
    // three pages still go to each batch reader in one call.
    let mut four = pages();
    four.push(four[0].clone());
    four.push(four[1].clone());
    if let Ok(page) = &mut four[1] {
        page.lines.retain(|l| l.text == "ghost");
    }
    let batcher = Pages::new("batcher", Some(8));
    let pooled = Pages::new("pooled", None);
    let reshaped = Pages {
        policy: Some(crate::reader::PagePolicy {
            compact: true,
            glyph_px: 0,
            max_pixels: 1 << 24,
        }),
        ..Pages::new("reshaped", Some(8))
    };
    let (batch_log, pool_log, reshape_log) = (
        Arc::clone(&batcher.seen),
        Arc::clone(&pooled.seen),
        Arc::clone(&reshaped.seen),
    );
    let readers: Vec<Box<dyn Reader>> =
        vec![Box::new(batcher), Box::new(pooled), Box::new(reshaped)];
    let options = Options {
        dpi: 300.0,
        bleed_through: Some(Pairing::consecutive(4)),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8], vec![1u8], vec![2u8]];
    let cutter = SheetCutter::new();
    let prepared = prepare_with(&images, || four, &readers, &options, &cutter).unwrap();
    assert!(words(&prepared[1]).is_empty());
    assert_eq!(words(&prepared[3]), ["real"]);
    // One batch call of the other three pages (the fronts as scanned, the
    // second back as painted); the pool read the same three.
    assert_eq!(*batch_log.lock().unwrap(), [vec![1, 1, PAINTED]]);
    assert_eq!(*reshape_log.lock().unwrap(), [vec![1, 1, PAINTED]]);
    let mut pooled_pages = pool_log.lock().unwrap().concat();
    pooled_pages.sort_unstable();
    assert_eq!(pooled_pages, [1, 1, PAINTED]);
    for (n, page) in prepared.iter().enumerate() {
        let readers = &page.summary.readers;
        assert_eq!(readers.len(), 3);
        if n == 1 {
            // Not asked: no call, no failure, no reading.
            assert!(
                readers
                    .iter()
                    .all(|r| r.skipped && r.calls == 0 && r.failed == 0)
            );
            assert!(page.summary.discarded.is_empty());
            let text = page.summary.to_string();
            assert!(
                text.contains(
                    "reader batcher (page): not asked: Vision found no words to confirm or dispute"
                ),
                "{text}"
            );
            assert!(text.contains("reader pooled (page): not asked"), "{text}");
        } else {
            assert!(
                readers
                    .iter()
                    .all(|r| !r.skipped && r.calls == 1 && r.failed == 0),
                "{n}: {readers:?}"
            );
        }
    }
}

/// The back's report, with its time taken out.
fn back_report(pages: &[PreparedPage]) -> Report {
    Report {
        elapsed: std::time::Duration::ZERO,
        ..pages[1].summary.bleed.clone().unwrap()
    }
}

#[test]
fn a_page_that_cannot_be_painted_keeps_its_words() {
    let (off, _) = run(None);
    let cutter = SheetCutter {
        paint: Paint::Fails,
        ..SheetCutter::new()
    };
    let on = run_with(
        &cutter,
        Some(Pairing::consecutive(2)),
        &Options::default(),
        None,
    );
    assert_eq!(words(&on[1]), ["ghost", "real"]);
    assert_eq!(format!("{:?}", on[1].lines), format!("{:?}", off[1].lines));
    let report = back_report(&on);
    assert_eq!((report.judged, report.removed_words), (1, 0));
    assert!(!report.painted);
    // No crop was cut from a painted page.
    assert!(!cutter.cropped_from.lock().unwrap().contains(&PAINTED));
    let text = on[1].summary.to_string();
    assert!(
        text.contains(
            "bleed-through: removal skipped, 1 of 2 words judged bleed-through kept \
             (the page could not be painted: it is over the painter's limit)"
        ),
        "{text}"
    );
}

#[test]
fn a_word_whose_place_was_not_painted_is_kept() {
    let cutter = SheetCutter {
        paint: Paint::Nothing,
        ..SheetCutter::new()
    };
    let on = run_with(
        &cutter,
        Some(Pairing::consecutive(2)),
        &Options::default(),
        None,
    );
    assert_eq!(words(&on[1]), ["ghost", "real"]);
    let report = back_report(&on);
    assert_eq!((report.removed_words, report.kept_unpainted), (0, 1));
    // The painted copy was dropped: nothing is cut from it.
    assert!(!cutter.cropped_from.lock().unwrap().contains(&PAINTED));
}

#[test]
fn painted_pages_over_their_budget_keep_their_words() {
    let cutter = SheetCutter::new();
    let options = Options {
        paint_budget: 0,
        ..Options::default()
    };
    let on = run_with(&cutter, Some(Pairing::consecutive(2)), &options, None);
    assert_eq!(words(&on[1]), ["ghost", "real"]);
    let report = back_report(&on);
    assert_eq!(report.removed_words, 0);
    assert_eq!(
        report.skipped.as_deref(),
        Some("the run's painted pages would be over 0 MiB")
    );
    assert!(!cutter.cropped_from.lock().unwrap().contains(&PAINTED));
}

#[test]
fn a_run_without_readers_removes_without_painting() {
    let cutter = SheetCutter::new();
    let options = Options {
        dpi: 300.0,
        bleed_through: Some(Pairing::consecutive(2)),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8]];
    let on = prepare_with(&images, pages, &[], &options, &cutter).unwrap();
    assert_eq!(words(&on[1]), ["real"]);
    let report = back_report(&on);
    assert_eq!(report.removed_words, 1);
    assert!(!report.painted);
    assert!(cutter.painted.lock().unwrap().is_empty());
    let text = on[1].summary.to_string();
    assert!(
        text.contains("not painted (nothing reads the page)"),
        "{text}"
    );
}

#[test]
fn a_stop_before_the_sheets_leaves_them_alone() {
    let (off, _) = run(None);
    let cutter = SheetCutter::new();
    let stop = AtomicBool::new(true);
    let on = run_with(
        &cutter,
        Some(Pairing::consecutive(2)),
        &Options::default(),
        Some(&stop),
    );
    assert_eq!(cutter.decoded.load(Ordering::SeqCst), 0);
    assert!(cutter.painted.lock().unwrap().is_empty());
    for (a, b) in off.iter().zip(&on) {
        assert_eq!(format!("{:?}", a.lines), format!("{:?}", b.lines));
    }
    assert_eq!(back_report(&on).skipped.as_deref(), Some("stopped"));
}

#[test]
fn a_stop_while_a_sheet_is_judged_paints_nothing() {
    let stop = Arc::new(AtomicBool::new(false));
    let cutter = SheetCutter {
        stop_on_decode: Some(Arc::clone(&stop)),
        ..SheetCutter::new()
    };
    let on = run_with(
        &cutter,
        Some(Pairing::consecutive(2)),
        &Options::default(),
        Some(&stop),
    );
    assert!(cutter.decoded.load(Ordering::SeqCst) > 0);
    assert!(cutter.painted.lock().unwrap().is_empty());
    assert_eq!(words(&on[1]), ["ghost", "real"]);
    let report = back_report(&on);
    assert_eq!((report.judged, report.removed_words), (1, 0));
    assert_eq!(report.skipped.as_deref(), Some("stopped"));
}

#[test]
fn a_vision_timeout_starts_no_bleed_through_work() {
    let cutter = SheetCutter::new();
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Blocks)];
    let options = Options {
        dpi: 300.0,
        bleed_through: Some(Pairing::of_pairs(3, &[(0, 1)])),
        ..Options::default()
    };
    // A third page that Vision did not answer in time.
    let images = [vec![1u8], vec![2u8], vec![3u8]];
    let timed_out = || {
        let mut p = pages();
        p.push(Err(VisionError::TimedOut {
            limit: std::time::Duration::from_secs(1),
            read: vision::ReadKind::Page,
        }));
        p
    };
    let result = prepare_with(&images, timed_out, &readers, &options, &cutter);
    assert!(result.is_err());
    assert_eq!(cutter.decoded.load(Ordering::SeqCst), 0);
    assert!(cutter.painted.lock().unwrap().is_empty());
}

/// `px` (`w` x `h`) turned a quarter clockwise: `h` x `w`.
fn quarter_cw(px: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0; w * h];
    for y in 0..h {
        for x in 0..w {
            // File (x, y) shows at (h - 1 - y, x).
            out[x * h + (h - 1 - y)] = px[y * w + x];
        }
    }
    out
}

/// `px` (`w` x `h`) turned a quarter counter-clockwise: `h` x `w`.
fn quarter_ccw(px: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0; w * h];
    for y in 0..h {
        for x in 0..w {
            // File (x, y) shows at (y, w - 1 - x).
            out[(w - 1 - x) * h + y] = px[y * w + x];
        }
    }
    out
}

fn gray_png(px: &[u8], w: usize, h: usize) -> Vec<u8> {
    GrayImage::new(
        u32::try_from(w).unwrap(),
        u32::try_from(h).unwrap(),
        px.to_vec(),
    )
    .unwrap()
    .png()
    .unwrap()
}

/// The mean grey of `area` of a decoded grey page `w` wide.
fn mean(px: &[u8], w: usize, (x, y, aw, ah): Area) -> f64 {
    let mut sum = 0_u64;
    for row in y..y + ah {
        sum += px[row * w + x..row * w + x + aw]
            .iter()
            .map(|&v| u64::from(v))
            .sum::<u64>();
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = sum as f64 / (aw * ah) as f64;
    mean
}

#[test]
fn a_quarter_turned_back_is_judged_and_painted_through_the_real_codecs() {
    let [front, back] = sides();
    let files = [gray_png(&front, W, H), gray_png(&back, W, H)];
    let front_page = pages().remove(0).unwrap();
    let ghost = (W - 100 - 300 - DX, 100 - DY, 300, 40);
    let real = (150, 460, 300, 40);
    for (turn, turned) in [
        (Turn::Cw90, quarter_cw(&back, W, H)),
        (Turn::Cw270, quarter_ccw(&back, W, H)),
    ] {
        // The back as shown: H wide, W high; its words' boxes turned.
        let shown = gray_png(&turned, H, W);
        let turn_box = |(x, y, w, h): Area| match turn {
            Turn::Cw90 => (H - y - h, x, h, w),
            _ => (y, W - x - w, h, w),
        };
        let back_page = vision::Page {
            width: u32::try_from(H).unwrap(),
            height: u32::try_from(W).unwrap(),
            lines: vec![line("ghost", turn_box(ghost)), line("real", turn_box(real))],
        };
        let layout = layout::Options::default();
        let settings = sheets::Settings {
            cutter: &ImageIoCutter,
            dpi: 300.0,
            layout: &layout,
            params: crate::bleed::Params::default(),
            paint: true,
        };
        let [f, b] = sheets::clear_sheet(
            [
                sheets::SideInput {
                    file: &files[0],
                    shown: &files[0],
                    page: &front_page,
                    turn: Turn::None,
                },
                sheets::SideInput {
                    file: &files[1],
                    shown: &shown,
                    page: &back_page,
                    turn,
                },
            ],
            &settings,
        );
        assert!(f.page.is_none(), "{turn:?}: the front loses nothing");
        assert_eq!(b.removed, [true, false], "{turn:?}");
        let painted = b.painted.expect("painted");
        let decoded = crate::imageio::DecodedImage::decode(&painted.bytes).unwrap();
        assert_eq!(
            (decoded.width() as usize, decoded.height() as usize),
            (H, W),
            "{turn:?}"
        );
        let gray = decoded
            .crop_gray(PixelRect {
                x: 0,
                y: 0,
                width: decoded.width(),
                height: decoded.height(),
            })
            .unwrap();
        let px = gray.pixels();
        let before = mean(&turned, H, turn_box(ghost));
        let after = mean(px, H, turn_box(ghost));
        assert!(before < f64::from(PAPER) - 3.0, "{turn:?}: {before}");
        assert!(after > f64::from(PAPER) - 1.5, "{turn:?}: ghost {after}");
        // The back's own word is as it was.
        let own = turn_box(real);
        assert!(
            (mean(px, H, own) - mean(&turned, H, own)).abs() < 0.5,
            "{turn:?}"
        );
    }
}
