//! Neighbour masks in the pipeline: every block crop is cut through
//! [`Cutter::cut_masked`] with the runs of the other blocks' lines inside the
//! crop, and a page whose crops do not meet another block's text is cut with
//! empty masks. Hand-built Vision pages and a cutter that records what it is
//! asked to cut; no Vision, no model.

use super::*;
use crate::imageio::GrayImage;

/// Cuts the text `crop:x:y:w:h` and records every job's mask by rectangle.
#[derive(Default)]
struct MaskSpy {
    /// Calls of the plain `cut` (the pipeline must not use it for blocks).
    plain: AtomicUsize,
    /// The jobs of every `cut_masked` call: rectangle and mask.
    jobs: Mutex<Vec<(PixelRect, Vec<crop::Run>)>>,
}

impl Cutter for MaskSpy {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        self.plain.fetch_add(1, Ordering::SeqCst);
        rects.iter().map(|_| Ok(Vec::new())).collect()
    }

    fn cut_masked(&self, _image: &[u8], jobs: &[MaskedRect<'_>]) -> Vec<Result<Vec<u8>, String>> {
        let mut seen = self.jobs.lock().unwrap();
        jobs.iter()
            .map(|j| {
                seen.push((j.rect, j.mask.to_vec()));
                let r = j.rect;
                Ok(format!("crop:{}:{}:{}:{}", r.x, r.y, r.width, r.height).into_bytes())
            })
            .collect()
    }

    fn cut_gray(&self, _image: &[u8], _rects: &[PixelRect]) -> Vec<Result<GrayImage, String>> {
        Vec::new()
    }
}

/// A [`MaskSpy`] whose page header says `header`.
struct WithHeader {
    spy: MaskSpy,
    header: Result<Option<crate::imageio::ImageHeader>, String>,
}

impl Cutter for WithHeader {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        self.spy.cut(image, rects)
    }

    fn cut_masked(&self, image: &[u8], jobs: &[MaskedRect<'_>]) -> Vec<Result<Vec<u8>, String>> {
        self.spy.cut_masked(image, jobs)
    }

    fn page_header(&self, _image: &[u8]) -> Result<Option<crate::imageio::ImageHeader>, String> {
        self.header.clone()
    }
}

/// The masks of the two blocks of [`two_columns`] at a margin of 40 line
/// heights (each column's lines inside the other's crop) on a page whose
/// header says `header`.
fn masks_with_header(
    header: Result<Option<crate::imageio::ImageHeader>, String>,
) -> Vec<Vec<crop::Run>> {
    let cutter = WithHeader {
        spy: MaskSpy::default(),
        header,
    };
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Echo)];
    prepare_with(
        &[vec![1_u8]],
        || vec![Ok(two_columns())],
        &readers,
        &Options {
            crop_margin: 40.0,
            ..Options::default()
        },
        &cutter,
    )
    .unwrap();
    let jobs = cutter.spy.jobs.lock().unwrap();
    jobs.iter().map(|(_, mask)| mask.clone()).collect()
}

#[test]
fn a_page_turned_by_its_orientation_tag_or_with_no_readable_header_is_not_masked() {
    let header = |orientation| crate::imageio::ImageHeader {
        width: 3000,
        height: 3000,
        orientation,
    };
    for upright in [Ok(None), Ok(Some(header(None))), Ok(Some(header(Some(1))))] {
        let masks = masks_with_header(upright.clone());
        assert_eq!(masks.len(), 2);
        assert!(masks.iter().all(|m| !m.is_empty()), "{upright:?}");
    }
    for odd in [
        Ok(Some(header(Some(6)))),
        Ok(Some(header(Some(3)))),
        Err("no header".to_owned()),
    ] {
        let masks = masks_with_header(odd.clone());
        assert_eq!(masks.len(), 2);
        assert!(masks.iter().all(Vec::is_empty), "{odd:?}");
    }
}

/// A block reader that reads every crop as its own text.
struct Echo;

impl Reader for Echo {
    fn name(&self) -> &'static str {
        "echo"
    }
    fn scope(&self) -> Scope {
        Scope::Block
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(String::from_utf8_lossy(image).into_owned())
    }
}

/// The recorded masks of a run of [`two_columns`] with crop margin
/// `margin_factor`, as `(left, right)`.
fn masks_of(margin_factor: f64) -> (Vec<crop::Run>, Vec<crop::Run>) {
    let spy = MaskSpy::default();
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Echo)];
    prepare_with(
        &[vec![1_u8]],
        || vec![Ok(two_columns())],
        &readers,
        &Options {
            crop_margin: margin_factor,
            ..Options::default()
        },
        &spy,
    )
    .unwrap();
    assert_eq!(spy.plain.load(Ordering::SeqCst), 0, "blocks are cut masked");
    let jobs = spy.jobs.lock().unwrap();
    assert_eq!(jobs.len(), 2);
    // In block order: the left column, then the right.
    (jobs[0].1.clone(), jobs[1].1.clone())
}

fn covers(mask: &[crop::Run], x: u32, y: u32) -> bool {
    mask.iter().any(|r| r.y == y && r.x0 <= x && x < r.x1)
}

#[test]
fn crops_that_meet_no_other_block_are_cut_with_empty_masks() {
    // The two columns are 1400 px apart; the margin is 20 px.
    let (left, right) = masks_of(crop::DEFAULT_MARGIN_FACTOR);
    assert_eq!((left, right), (Vec::new(), Vec::new()));
}

#[test]
fn a_crop_that_takes_in_the_other_column_is_cut_with_that_columns_lines_masked() {
    // A margin of 40 median line heights (1600 px) puts each column's lines
    // inside the other's crop. Lines are at rows 100..140, 150..190, ... and
    // the left column's at x 100.., the right column's at x 1500.. (a line
    // of three 20 px per character words: 60 + 20 + 100 + 20 + 40 px at
    // least).
    let (left, right) = masks_of(40.0);
    assert!(
        covers(&left, 1500, 120),
        "the right column in the left crop"
    );
    assert!(
        covers(&right, 100, 120),
        "the left column in the right crop"
    );
    // A column is never masked in its own crop: no run of the left mask is
    // in the left column's x range, and none of the right mask in the right
    // column's.
    assert!(left.iter().all(|r| r.x0 >= 1400), "{:?}", left.first());
    assert!(right.iter().all(|r| r.x1 <= 1300), "{:?}", right.first());
    // Above the first line and its halo (8 px) there is nothing.
    assert!(!covers(&left, 1500, 85));
    // Runs are sorted by row.
    assert!(
        left.windows(2)
            .all(|w| (w[0].y, w[0].x0) <= (w[1].y, w[1].x0))
    );
}
