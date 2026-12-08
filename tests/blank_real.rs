//! Blank-side detection through the real `ImageIO` decoder, on synthetic JPEGs
//! (`tests/fixtures/scan/`, generated with `ImageMagick`, 1275 x 2100 pixels,
//! colour JPEG like the scanner's, nothing real on them) and on the text
//! fixture of the Vision tests.
//!
//! Like the other real-decoder tests these follow the sandbox-skip pattern:
//! `ImageIO` may not run inside the Claude command sandbox. A probe decodes a
//! fixture first; if that fails while `SANDBOX_RUNTIME` is set, the test
//! prints a distinct `SKIPPED:` line and returns. Outside the sandbox a failed
//! probe fails the tests.

use std::fs;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use scand::blank::{KeepReason, Params, THUMB_SIDE, Verdict, assess};
use scand::imageio::{DecodedImage, GrayImage, ImageError};

fn fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
}

/// `true` if `ImageIO` works here. When it does not, every call prints a
/// distinct `SKIPPED:` line naming the test and how many tests have been
/// skipped so far, so that a run that proved nothing cannot pass for one that
/// did: `grep SKIPPED` finds them.
fn decoder_available() -> bool {
    static SKIPPED: AtomicUsize = AtomicUsize::new(0);
    let available = probe_decoder();
    if !available {
        assert!(
            std::env::var("REQUIRE_VISION").as_deref() != Ok("1"),
            "REQUIRE_VISION=1: {} needs ImageIO, which cannot run here",
            std::thread::current().name().unwrap_or("(unnamed)")
        );
        let n = SKIPPED.fetch_add(1, Ordering::SeqCst) + 1;
        eprintln!(
            "SKIPPED: {} did not run: ImageIO is unavailable in this sandbox ({n} skipped so far in this binary)",
            std::thread::current().name().unwrap_or("(unnamed)")
        );
    }
    available
}

fn probe_decoder() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // Only the decode is probed: a failing thumbnail is a real failure
        // even in the sandbox.
        match DecodedImage::decode(&fixture("scan", "blank-white.jpg")) {
            Ok(_) => true,
            Err(e) if std::env::var_os("SANDBOX_RUNTIME").is_some() => {
                eprintln!("SKIPPING real blank tests: ImageIO does not run in this sandbox ({e})");
                false
            }
            Err(e) => panic!("the ImageIO probe failed with an unexpected error: {e}"),
        }
    })
}

fn thumb(dir: &str, name: &str) -> GrayImage {
    DecodedImage::decode(&fixture(dir, name))
        .expect("decode")
        .thumbnail_gray(THUMB_SIDE)
        .expect("thumbnail")
}

fn verdict(dir: &str, name: &str) -> Verdict {
    assess(&thumb(dir, name), &Params::default())
}

#[test]
fn thumbnails_keep_the_aspect_ratio_and_never_enlarge() {
    if !decoder_available() {
        return;
    }
    // 1275 x 2100 shrinks to 850 x 1400.
    let t = thumb("scan", "blank-white.jpg");
    assert_eq!((t.width(), t.height()), (850, 1400));
    assert_eq!(t.pixels().len(), 850 * 1400);
    // 900 x 360 is already small: not enlarged.
    let small = thumb("vision", "upright.jpg");
    assert_eq!((small.width(), small.height()), (900, 360));
    // An explicit smaller bound: the longer side becomes the bound.
    let image = DecodedImage::decode(&fixture("vision", "upright.jpg")).unwrap();
    let tiny = image.thumbnail_gray(90).unwrap();
    assert_eq!((tiny.width(), tiny.height()), (90, 36));
    // Never below one pixel on the short side.
    let sliver = image.thumbnail_gray(1).unwrap();
    assert_eq!((sliver.width(), sliver.height()), (1, 1));
}

#[test]
fn a_thumbnail_is_gray_levels_with_white_paper_near_white() {
    if !decoder_available() {
        return;
    }
    let t = thumb("scan", "blank-white.jpg");
    let mean = t.pixels().iter().map(|&p| u64::from(p)).sum::<u64>() / t.pixels().len() as u64;
    assert!((245..=255).contains(&mean), "{mean}");
    let dark = thumb("scan", "dark-page.jpg");
    let mean =
        dark.pixels().iter().map(|&p| u64::from(p)).sum::<u64>() / dark.pixels().len() as u64;
    assert!((55..=75).contains(&mean), "{mean}");
}

#[test]
fn a_zero_or_absurd_bound_is_refused() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("scan", "blank-white.jpg")).unwrap();
    assert_eq!(image.thumbnail_gray(0), Err(ImageError::BadScale(0)));
    assert!(matches!(
        image.thumbnail_gray(1_000_000),
        Err(ImageError::BadScale(_))
    ));
}

#[test]
fn undecodable_bytes_are_an_error_not_a_panic() {
    if !decoder_available() {
        return;
    }
    assert!(DecodedImage::decode(b"not an image at all").is_err());
}

#[test]
fn white_grey_shadowed_and_speckled_paper_are_blank_candidates() {
    if !decoder_available() {
        return;
    }
    for name in [
        "blank-white.jpg",
        "blank-grey-paper.jpg",
        "blank-edge-shadow.jpg",
        "blank-speckle.jpg",
    ] {
        let v = verdict("scan", name);
        assert!(v.is_blank(), "{name}: {v:?}");
    }
}

#[test]
fn the_edge_shadow_fixture_really_has_shadow_the_margin_band_must_hide() {
    if !decoder_available() {
        return;
    }
    // Guards the fixture: with no margin the shadow is ink.
    let t = thumb("scan", "blank-edge-shadow.jpg");
    let no_margin = Params {
        margin: 0.0,
        ..Params::default()
    };
    assert!(
        matches!(
            assess(&t, &no_margin),
            Verdict::Keep(KeepReason::Ink { .. })
        ),
        "{:?}",
        assess(&t, &no_margin)
    );
}

#[test]
fn text_pencil_and_dark_pages_are_kept() {
    if !decoder_available() {
        return;
    }
    for name in ["text-line.jpg", "pencil-marks.jpg"] {
        match verdict("scan", name) {
            Verdict::Keep(KeepReason::Ink { dark_fraction, .. }) => {
                assert!(dark_fraction >= 0.0001, "{name}: {dark_fraction}");
            }
            other => panic!("{name}: {other:?}"),
        }
    }
    assert!(matches!(
        verdict("scan", "dark-page.jpg"),
        Verdict::Keep(KeepReason::NotPaper { .. })
    ));
    // The text fixture of the Vision tests (three lines of black text).
    assert!(matches!(
        verdict("vision", "upright.jpg"),
        Verdict::Keep(KeepReason::Ink { .. })
    ));
}

#[test]
fn the_threshold_flag_value_moves_the_decision_on_real_pixels() {
    if !decoder_available() {
        return;
    }
    let t = thumb("scan", "text-line.jpg");
    // A threshold of 0 never drops, even a page with a little text.
    let never = Params {
        max_dark_fraction: 0.0,
        ..Params::default()
    };
    assert!(!assess(&thumb("scan", "blank-white.jpg"), &never).is_blank());
    // A threshold of 5 % calls a single line of text blank: why the default
    // is far lower.
    let loose = Params {
        max_dark_fraction: 0.05,
        ..Params::default()
    };
    assert!(assess(&t, &loose).is_blank());
}
