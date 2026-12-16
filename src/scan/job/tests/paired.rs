//! A duplex sheet's paired pages in the job: the page every reader reads
//! is the one the joint decision judged, made from the side file's bytes
//! the sheet was measured on. A side file that is changed or gone, a
//! removal that fails, and `--bleed-through keep`, for a sheet placed on
//! its page and one not placed. Synthetic Letter sheets at 150 dpi.

use std::fs;
use std::sync::{Arc, Mutex};

use super::joint::{DPI, H, W, holds, line, sheet};
use super::{
    Document, FakeVision, NoDocument, Ran, Sees, SpoolFate, TEXT_B, complete, dirs, placed_spool,
    run, settings, show_through_settings, spool_with,
};
use crate::bleed;
use crate::geometry::StandardSize;
use crate::pipeline::place::tests::{DPI as PLACE_DPI, printed_frames};
use crate::pipeline::place::{Also, Sheet, place_sheet};
use crate::scan::testkit::CapturingReader;

/// Flip one bit of `side-NNNN.jpg` of the spool at `dir`, near its end
/// (the file keeps its length).
fn flip(dir: &std::path::Path, side: usize) {
    let file = dir.join(format!("side-{side:04}.jpg"));
    let mut bytes = fs::read(&file).unwrap();
    let at = bytes.len() - 100;
    bytes[at] ^= 0x01;
    fs::write(&file, bytes).unwrap();
}

/// A run of the ghost sheet (not placed) under `--blank-check
/// show-through`, `change` run at Vision's first call (the blank check's
/// read), on the spool's directory.
fn run_changing(change: impl Fn(&std::path::Path) + Send + Sync + 'static) -> Ran {
    let (front, back) = sheet(false);
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    let dir = spool.dir().to_path_buf();
    let vision = FakeVision::new().with_hook(move |call| {
        if call == 1 {
            change(&dir);
        }
    });
    let mut s = show_through_settings(&d.out);
    s.dpi = DPI;
    run(spool, complete(), &s, &vision)
}

/// Neither side was dropped, and the blank check said why.
fn assert_neither_dropped(ran: &Ran) {
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        ran.stderr.contains(
            "warning: sides 1 and 2: a side file changed since the joint blank decision judged \
             it; neither side is dropped\n"
        ),
        "{}",
        ran.stderr
    );
    assert!(
        line(&ran.stderr, 2)
            .ends_with(", kept: a side file of its sheet changed since it was judged"),
        "{}",
        ran.stderr
    );
}

#[test]
fn a_cleaned_back_whose_file_changed_is_not_dropped_and_is_never_published_as_the_page_made_from_the_old_bytes()
 {
    let ran = run_changing(|dir| flip(dir, 2));
    assert_neither_dropped(&ran);
    // The back's page was made from the old bytes: the job fails and keeps
    // the spool rather than publish the new file's pixels as that page.
    let Document::NotPublished(NoDocument::Failed(why)) = &ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr)
    };
    assert_eq!(
        why,
        "side 2: the side file is not the one its page was made from (it changed since it was \
         read)"
    );
    assert!(
        matches!(ran.result.spool, SpoolFate::Kept(_)),
        "{:?}",
        ran.result.spool
    );
}

#[test]
fn a_cleaned_back_cannot_be_published_with_a_changed_front() {
    // The front itself was not lifted. Its bytes still determined what
    // was lifted on the back; neither the drop nor that page is valid.
    let ran = run_changing(|dir| flip(dir, 1));
    assert_neither_dropped(&ran);
    let Document::NotPublished(NoDocument::Failed(why)) = &ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr)
    };
    assert!(
        why.starts_with("side 1: the side file is not the one"),
        "{why}"
    );
    assert!(matches!(ran.result.spool, SpoolFate::Kept(_)));
}

#[test]
fn a_side_file_that_is_gone_drops_neither_side_and_the_job_keeps_its_spool() {
    for side in [1, 2] {
        let ran = run_changing(move |dir| {
            fs::remove_file(dir.join(format!("side-{side:04}.jpg"))).unwrap();
        });
        assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
        assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
        assert!(
            ran.stderr.contains(
                "warning: sides 1 and 2: a side file changed since the joint blank decision \
                 judged it; neither side is dropped\n"
            ),
            "side {side}: {}",
            ran.stderr
        );
        let Document::NotPublished(NoDocument::Failed(why)) = &ran.result.document else {
            panic!("{:?}\n{}", ran.result.document, ran.stderr)
        };
        assert!(why.starts_with(&format!("side {side}: ")), "{why}");
        assert!(
            matches!(ran.result.spool, SpoolFate::Kept(_)),
            "{:?}",
            ran.result.spool
        );
    }
}

/// A placed duplex job on the printed sheet, `change` run at Vision's
/// first call on the spool's directory.
fn run_placed_changing(change: impl Fn(&std::path::Path) + Send + Sync + 'static) -> Ran {
    let (front, back) = printed_frames();
    let d = dirs();
    let spool = placed_spool(&d.scratch, &[&front, &back]);
    let dir = spool.dir().to_path_buf();
    let vision = FakeVision::new().with_hook(move |call| {
        if call == 1 {
            change(&dir);
        }
    });
    let mut s = settings(&d.out);
    s.dpi = PLACE_DPI;
    s.orientation = crate::orient::Setting::Off;
    run(spool, complete(), &s, &vision)
}

#[test]
fn a_placed_sheet_whose_back_file_changed_or_is_gone_drops_neither_side() {
    // Unchanged, the back (nothing but its front's ghost once lifted) is
    // dropped: the control for the two that follow.
    let control = run_placed_changing(|_| {});
    assert_eq!(control.result.blank_dropped, [2], "{}", control.stderr);
    let changed = run_placed_changing(|dir| flip(dir, 2));
    let gone = run_placed_changing(|dir| fs::remove_file(dir.join("side-0002.jpg")).unwrap());
    for ran in [&changed, &gone] {
        assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
        assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
        assert!(
            ran.stderr.contains(
                "warning: sides 1 and 2: a side file changed since the joint blank decision \
                 judged it; neither side is dropped\n"
            ),
            "{}",
            ran.stderr
        );
        assert!(
            matches!(
                ran.result.document,
                Document::NotPublished(NoDocument::Failed(_))
            ),
            "{:?}\n{}",
            ran.result.document,
            ran.stderr
        );
        assert!(
            matches!(ran.result.spool, SpoolFate::Kept(_)),
            "{:?}",
            ran.result.spool
        );
    }
    let Document::NotPublished(NoDocument::Failed(why)) = &changed.result.document else {
        unreachable!()
    };
    assert_eq!(
        why,
        "side 2: the side file is not the one its page was placed from (it changed since it was \
         read)"
    );
}

/// The job on the printed sheet placed on its page, a reader keeping what
/// it is given, Vision reading a word on `seen` only (with the removal it
/// is the cleaned back that keeps the back): the run, what the reader was
/// given, the PDF and Vision.
fn run_placed_reading(
    bleed_through: bleed::Setting,
    seen: &[u8],
) -> (Ran, Vec<Vec<u8>>, Vec<u8>, FakeVision) {
    let (front, back) = printed_frames();
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(seen, W, H, Sees::Lines(vec!["seen".to_owned()]));
    let given = Arc::new(Mutex::new(Vec::new()));
    let readers: Vec<Box<dyn crate::reader::Reader>> = vec![Box::new(CapturingReader {
        seen: Arc::clone(&given),
    })];
    let mut s = settings(&d.out);
    s.dpi = PLACE_DPI;
    s.bleed_through = bleed_through;
    s.readers = &readers;
    s.orientation = crate::orient::Setting::Off;
    let ran = run(
        placed_spool(&d.scratch, &[&front, &back]),
        complete(),
        &s,
        &vision,
    );
    let Document::Published { pages, .. } = &ran.result.document else {
        panic!("{}", ran.stderr)
    };
    assert_eq!(*pages, 2, "{}", ran.stderr);
    let names = d.out_names();
    assert_eq!(names.len(), 1, "{names:?}");
    let pdf = fs::read(d.out.join(&names[0])).unwrap();
    let given = given.lock().unwrap().clone();
    (ran, given, pdf, vision)
}

/// The back of the printed sheet placed: the scanner's JPEG, the placed
/// page as scanned, and with the front's show-through removed.
fn placed_back() -> (Vec<u8>, Vec<u8>, crate::pipeline::place::CleanPage) {
    let (front, back) = printed_frames();
    let params = crate::sheetblank::Params::default();
    let placed = place_sheet(
        Sheet {
            front: &front,
            back: Some(&back),
        },
        PLACE_DPI,
        StandardSize::Letter,
        Also {
            judge: Some(&params),
            clean: true,
        },
    )
    .unwrap();
    let back_page = placed.back.unwrap();
    let cleaned = back_page.cleaned.clone().expect("the ghost is removed");
    (back, back_page.page, cleaned)
}

/// The greatest darkening (levels, any channel) from `page` to `cleaned`,
/// two JPEGs of one size, and how many pixels `cleaned` lightens by 12
/// levels or more.
fn lift_between(page: &[u8], cleaned: &[u8]) -> (u8, usize) {
    let decode = |jpeg: &[u8]| {
        crate::imageio::DecodedImage::decode(jpeg)
            .and_then(|d| d.rgba())
            .unwrap()
    };
    let (page, cleaned) = (decode(page), decode(cleaned));
    assert_eq!(
        (page.width(), page.height()),
        (cleaned.width(), cleaned.height())
    );
    let (mut darkened, mut lifted) = (0, 0);
    for (p, c) in page
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cleaned.pixels().as_chunks::<4>().0)
    {
        for k in 0..3 {
            darkened = darkened.max(p[k].saturating_sub(c[k]));
        }
        if (0..3).any(|k| c[k].saturating_sub(p[k]) >= 12) {
            lifted += 1;
        }
    }
    (darkened, lifted)
}

#[test]
fn for_a_placed_sheet_vision_the_readers_and_the_pdf_all_have_the_cleaned_back() {
    let (scanned, page, clean) = placed_back();
    let cleaned = clean.read.clone();
    let front = printed_frames().0;
    let (ran, given, pdf, vision) = run_placed_reading(bleed::Setting::Remove, &cleaned);
    assert!(
        ran.stderr
            .contains("show-through: sheet 1 (sides 1 and 2): sheet fit ("),
        "{}",
        ran.stderr
    );
    // The blank check's Vision read, the pipeline's and the page reader's
    // are of the cleaned page, never of the page as scanned.
    assert!(vision.was_asked_about(&cleaned));
    assert!(!vision.was_asked_about(&page));
    assert_eq!(given, vec![cleaned.clone()], "{}", ran.stderr);
    // The page read is the placed page as scanned with only the lift: no
    // pixel darker beyond the encoding's noise and many lightened.
    let (darkened, lifted) = lift_between(&page, &cleaned);
    assert!(darkened <= 12, "darkened by {darkened}");
    assert!(lifted > 10_000, "{lifted} pixels lifted");
    // The back's picture stored as received is that page's picture, no
    // larger than the scanner's JPEG and not that JPEG (which still shows
    // the ghost): lifted as the page read is.
    assert!(clean.picture.len() <= scanned.len());
    assert!(holds(&pdf, &clean.picture));
    assert!(!holds(&pdf, &scanned));
    assert!(clean.picture == cleaned || !holds(&pdf, &cleaned));
    let (_, lifted) = lift_between(&page, &clean.picture);
    assert!(lifted > 10_000, "{lifted} pixels of the picture lifted");
    // The front, which the removal did not change, keeps the scanner's
    // JPEG drawn through its placement.
    assert!(holds(&pdf, &front));
}

#[test]
fn with_bleed_through_kept_a_placed_sheet_is_read_as_placed_with_nothing_removed() {
    let (scanned, page, clean) = placed_back();
    let cleaned = clean.read;
    let front = printed_frames().0;
    let (ran, given, pdf, vision) = run_placed_reading(bleed::Setting::Keep, &page);
    assert!(
        !ran.stderr.contains("show-through: sheet"),
        "{}",
        ran.stderr
    );
    assert!(vision.was_asked_about(&page));
    assert!(!vision.was_asked_about(&cleaned));
    assert!(given.iter().all(|g| *g != cleaned));
    assert!(given.contains(&page), "{}", ran.stderr);
    // Both pictures are the scanner's JPEGs drawn through the placement.
    assert!(!holds(&pdf, &cleaned) && !holds(&pdf, &clean.picture));
    assert!(holds(&pdf, &scanned) && holds(&pdf, &front));
}

/// The ghost sheet's front with a back of another size: neither the
/// decision nor the removal can be made.
fn mismatched() -> (Vec<u8>, Vec<u8>) {
    (sheet(false).0, TEXT_B.to_vec())
}

#[test]
fn a_sheet_whose_removal_cannot_be_made_is_read_as_scanned_and_nothing_is_dropped_on_it() {
    let (front, back) = mismatched();
    for threshold in [0.0, crate::blank::MAX_DARK_FRACTION] {
        let d = dirs();
        let vision = FakeVision::new();
        vision.sees(&front, W, H, Sees::Lines(vec!["seen".to_owned()]));
        vision.sees(&back, W, 2100, Sees::Lines(vec!["seen".to_owned()]));
        let given = Arc::new(Mutex::new(Vec::new()));
        let readers: Vec<Box<dyn crate::reader::Reader>> = vec![Box::new(CapturingReader {
            seen: Arc::clone(&given),
        })];
        let mut s = show_through_settings(&d.out);
        s.dpi = DPI;
        s.blank_threshold = threshold;
        s.readers = &readers;
        let ran = run(
            spool_with(&d.scratch, &[&front, &back], false),
            complete(),
            &s,
            &vision,
        );
        let l = ran
            .stderr
            .lines()
            .find(|l| l.starts_with("show-through: sheet 1 (sides 1 and 2): "))
            .unwrap_or_else(|| panic!("threshold {threshold}:\n{}", ran.stderr));
        assert!(
            l.ends_with("not removed (the two faces' frames differ in size); read as scanned"),
            "{l}"
        );
        assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
        assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
        // Vision and the reader were given the side files as scanned.
        assert!(vision.was_asked_about(&front) && vision.was_asked_about(&back));
        let given = given.lock().unwrap();
        assert!(!given.is_empty(), "{}", ran.stderr);
        assert!(given.iter().all(|g| *g == front || *g == back));
        // The pictures are the side files as scanned.
        let names = d.out_names();
        assert_eq!(names.len(), 1, "{names:?}");
        let pdf = fs::read(d.out.join(&names[0])).unwrap();
        assert!(holds(&pdf, &front) && holds(&pdf, &back));
    }
}
