//! Behaviour of the degradation set on small synthetic pages (no ImageMagick needed).

use std::collections::BTreeMap;
use std::sync::Arc;

use synth::apply::render;
use synth::image::Image;
use synth::jpeg::{Subsampling, encode_gray, encode_rgb};
use synth::output::encode;
use synth::page::{Page, Rect};
use synth::params::plan_stage;
use synth::plan::{Family, Filter, RECIPES, plan_set};
use synth::rng::derive;
use synth::score::{score, score_variant, variant_truth};
use synth::stage::{Kind, Severity, StageSpec};

const W: usize = 1000;
const H: usize = 1300;

/// A page of dark bars standing in for text lines, with a digit-free and a digit-bearing line.
fn make_page(id: &str, seed: u8) -> Page {
    let rgb_paper = [251u8, 250, 245];
    let mut rgb: Vec<u8> = rgb_paper.iter().copied().cycle().take(W * H * 3).collect();
    let mut boxes = Vec::new();
    let mut truth = Vec::new();
    for i in 0..9usize {
        let y0 = 200 + i * 90 + usize::from(seed) % 7;
        let (x0, x1) = (180, 700 + (i * 37) % 120);
        for y in y0..y0 + 26 {
            for x in x0..x1 {
                // dashed bar: crude glyph-like texture
                if (x / 3 + y / 9) % 4 != 0 {
                    rgb[(y * W + x) * 3..(y * W + x) * 3 + 3].copy_from_slice(&[22, 22, 26]);
                }
            }
        }
        boxes.push(Rect { x0: x0 as i64, y0: y0 as i64, x1: x1 as i64, y1: (y0 + 26) as i64 });
        truth.push(if i % 2 == 0 {
            format!("Line {i} total 1,108.442 ref ************1234")
        } else {
            format!("plain words line {id}")
        });
    }
    Page { id: id.to_string(), w: W, h: H, rgb, truth, boxes }
}

fn pages() -> BTreeMap<String, Arc<Page>> {
    ["alpha", "beta", "gamma"].iter().enumerate().map(|(i, id)| ((*id).to_string(), Arc::new(make_page(id, i as u8)))).collect()
}

fn spec(kind: Kind, sev: Severity, seed: u64) -> StageSpec {
    plan_stage(kind, sev, seed)
}

#[test]
fn every_stage_is_deterministic_at_every_severity() {
    let pages = pages();
    let page = &pages["alpha"];
    for &k in Kind::ALL {
        for sev in Severity::ALL {
            let s = [spec(k, sev, derive(7, k.name()))];
            let a = render(page, &pages, &s, "dark");
            let b = render(page, &pages, &s, "dark");
            assert_eq!(a.image.px, b.image.px, "{} {} pixels differ between runs", k.name(), sev.name());
            assert_eq!(encode(&a.image, &a.out).bytes, encode(&b.image, &b.out).bytes, "{} {} bytes", k.name(), sev.name());
            assert_eq!(a.damaged, b.damaged);
            assert_eq!(a.overlapped, b.overlapped);
        }
    }
}

#[test]
fn different_seeds_give_different_pixels_for_random_stages() {
    let pages = pages();
    let page = &pages["alpha"];
    for k in [Kind::SensorNoise, Kind::FibreTexture, Kind::TonerSpeckle, Kind::Wrinkles, Kind::Streaks, Kind::Stains] {
        let a = render(page, &pages, &[spec(k, Severity::Typical, 1)], "dark");
        let b = render(page, &pages, &[spec(k, Severity::Typical, 2)], "dark");
        assert_ne!(a.image.px, b.image.px, "{} ignores its seed", k.name());
    }
}

#[test]
fn a_stage_actually_changes_the_page() {
    let pages = pages();
    let page = &pages["alpha"];
    let clean = Image::from_rgb8(W, H, &page.rgb);
    for &k in Kind::ALL {
        if matches!(k, Kind::JpegQuality | Kind::ColourMode) {
            continue; // these change the file, not the pixels
        }
        let r = render(page, &pages, &[spec(k, Severity::Harsh, 5)], "dark");
        let changed = r.image.w != W || r.image.px.iter().zip(&clean.px).any(|(a, b)| (a - b).abs() > 0.5);
        assert!(changed, "{} left the page unchanged", k.name());
    }
}

#[test]
fn manifest_round_trip_rebuilds_identical_pixels() {
    let pages = pages();
    let page = &pages["beta"];
    let (_, recipe) = RECIPES[3];
    let specs: Vec<StageSpec> = recipe.iter().enumerate().map(|(i, &(k, s))| spec(k, s, derive(99, &i.to_string()))).collect();
    let direct = render(page, &pages, &specs, "white");
    let json: Vec<_> = specs.iter().map(StageSpec::to_json).collect();
    let text = serde_json::to_string(&json).unwrap();
    let parsed: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
    let back: Vec<StageSpec> = parsed.iter().map(|v| StageSpec::from_json(v).unwrap()).collect();
    let again = render(page, &pages, &back, "white");
    assert_eq!(direct.image.px, again.image.px);
    assert_eq!(direct.damaged, again.damaged);
}

#[test]
fn stage_order_in_the_list_does_not_matter() {
    let pages = pages();
    let page = &pages["alpha"];
    let mut specs = vec![
        spec(Kind::SensorNoise, Severity::Mild, 3),
        spec(Kind::Skew, Severity::Typical, 4),
        spec(Kind::Tint, Severity::Mild, 5),
        spec(Kind::Highlighter, Severity::Typical, 6),
    ];
    let a = render(page, &pages, &specs, "dark");
    specs.reverse();
    let b = render(page, &pages, &specs, "dark");
    assert_eq!(a.image.px, b.image.px);
}

#[test]
fn clean_variant_is_the_clean_page() {
    let pages = pages();
    let page = &pages["alpha"];
    let r = render(page, &pages, &[], "dark");
    assert_eq!(r.image.to_rgb8(), page.rgb);
    assert!(r.damaged.is_empty() && r.overlapped.is_empty());
}

#[test]
fn damage_free_defaults_keep_text_untouched() {
    let pages = pages();
    let page = &pages["alpha"];
    for k in [
        Kind::PunchHoles,
        Kind::Staples,
        Kind::DogEar,
        Kind::TornCorner,
        Kind::Scribble,
        Kind::TranslateCrop,
        Kind::Skew,
        Kind::ScaleError,
        Kind::FeedJitter,
    ] {
        for sev in [Severity::Mild, Severity::Typical, Severity::Harsh] {
            let r = render(page, &pages, &[spec(k, sev, 11)], "dark");
            assert!(r.damaged.is_empty(), "{} {} damaged {:?}", k.name(), sev.name(), r.damaged);
        }
    }
}

#[test]
fn translate_with_cut_allowed_records_cropped_lines() {
    let pages = pages();
    let page = &pages["alpha"];
    let mut s = spec(Kind::TranslateCrop, Severity::Harsh, 1);
    s.params.insert("allow_cut".into(), serde_json::json!(true));
    s.params.insert("dx_px".into(), serde_json::json!(900.0));
    let r = render(page, &pages, &[s], "dark");
    assert!(!r.damaged.is_empty(), "a 900 px shift must push lines off the page");
    assert!(r.damaged.values().all(|by| by.iter().any(|b| b == "crop")));
}

#[test]
fn stains_over_text_record_the_lines_they_cover() {
    let pages = pages();
    let page = &pages["alpha"];
    let r = render(page, &pages, &[spec(Kind::Stains, Severity::Harsh, 21)], "dark");
    assert!(!r.damaged.is_empty(), "harsh stains put the first stain on text");
    let mild = render(page, &pages, &[spec(Kind::Stains, Severity::Mild, 21)], "dark");
    assert!(mild.damaged.is_empty(), "mild stains stay on blank paper");
}

#[test]
fn marks_record_overlapped_lines_and_stamp_wording() {
    let pages = pages();
    let page = &pages["alpha"];
    let h = render(page, &pages, &[spec(Kind::Highlighter, Severity::Typical, 2)], "dark");
    assert!(!h.overlapped.is_empty());
    let st = render(page, &pages, &[spec(Kind::RubberStamp, Severity::Harsh, 2)], "dark");
    assert_eq!(st.inserted.len(), 1);
    assert!(!st.overlapped.is_empty(), "a harsh stamp lands on text");
}

#[test]
fn geometry_moves_line_boxes_with_the_text() {
    let pages = pages();
    let page = &pages["alpha"];
    // white platen so that only text is dark
    let r = render(page, &pages, &[spec(Kind::Skew, Severity::Harsh, 8), spec(Kind::ResampleDpi, Severity::Typical, 1)], "white");
    assert_eq!((r.image.w, r.image.h), (500, 650));
    // ink should sit inside the mapped boxes
    let luma = r.image.luma();
    let mut inside = 0usize;
    let mut dark = 0usize;
    for (i, &l) in luma.iter().enumerate() {
        if l < 120.0 {
            dark += 1;
            let (x, y) = ((i % r.image.w) as i64, (i / r.image.w) as i64);
            if r.line_boxes.iter().any(|b| x >= b.x0 - 2 && x < b.x1 + 2 && y >= b.y0 - 2 && y < b.y1 + 2) {
                inside += 1;
            }
        }
    }
    assert!(dark > 1000 && inside * 100 >= dark * 97, "{inside} of {dark} dark pixels inside mapped boxes");
}

#[test]
fn jpeg_encoder_output_decodes_close_to_input() {
    let (w, h) = (101, 67); // not multiples of 8 or 16
    let mut rgb = Vec::new();
    for y in 0..h {
        for x in 0..w {
            rgb.extend_from_slice(&[(x * 2) as u8, (y * 3) as u8, ((x + y) * 2) as u8]);
        }
    }
    let psnr = |a: &[u8], b: &[u8]| {
        let mse: f64 = a.iter().zip(b).map(|(&p, &q)| (f64::from(p) - f64::from(q)).powi(2)).sum::<f64>() / a.len() as f64;
        10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10()
    };
    for sub in [Subsampling::S444, Subsampling::S420] {
        let jpg = encode_rgb(w, h, &rgb, 92, sub, 300);
        let mut dec = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&jpg));
        let out = dec.decode().expect("independent decoder accepts the stream");
        assert_eq!(out.len(), w * h * 3);
        let p = psnr(&rgb, &out);
        assert!(p > 30.0, "{sub:?} psnr {p}");
    }
    let gray: Vec<u8> = (0..w * h).map(|i| ((i * 7) % 256) as u8).collect();
    let jpg = encode_gray(w, h, &gray, 90, 300);
    let mut dec = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&jpg));
    let out = dec.decode().expect("gray stream decodes");
    // the decoder may expand a single component to RGB; compare its first channel
    let step = out.len() / (w * h);
    assert!(step == 1 || step == 3);
    let first: Vec<u8> = out.iter().step_by(step).copied().collect();
    assert!(psnr(&gray, &first) > 25.0, "gray psnr {}", psnr(&gray, &first));
}

#[test]
fn a_black_and_white_variant_is_a_complete_gray_jpeg_that_decodes_to_black_and_white() {
    let pages = pages();
    let page = &pages["alpha"];
    let bw = plan_stage(Kind::ColourMode, Severity::Harsh, 11);
    assert_eq!(bw.s("mode"), "bw");
    let r = render(page, &pages, &[bw], "dark");
    assert_eq!(r.out.mode, "bw");
    let e = encode(&r.image, &r.out);
    // what `scand process` accepts: a JPEG that starts with SOI and ends with EOI (no PNG, which it refuses)
    assert_eq!((e.ext, e.format), ("jpg", "jpeg-gray-bilevel"));
    assert!(e.bytes.starts_with(&[0xFF, 0xD8]) && e.bytes.ends_with(&[0xFF, 0xD9]));
    let mut dec = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&e.bytes));
    let px = dec.decode().expect("independent decoder accepts the stream");
    let step = px.len() / (W * H);
    assert!(step == 1 || step == 3);
    let gray: Vec<u8> = px.iter().step_by(step).copied().collect();
    // the pixels before coding are exactly black or white; after coding almost all stay near the extremes
    let near = gray.iter().filter(|&&v| !(40..=215).contains(&v)).count();
    assert!(near * 100 >= gray.len() * 97, "{near} of {} pixels are near black or white", gray.len());
    assert!(gray.iter().any(|&v| v < 40) && gray.iter().any(|&v| v > 215), "both ink and paper are there");
}

#[test]
fn plan_counts_ids_and_seeds() {
    let ids: Vec<String> = ["alpha", "beta"].iter().map(|s| (*s).to_string()).collect();
    // the five orientation variants every page can have (three turns, two mixed); EXIF ones only on EXIF pages
    let all = plan_set(&ids, 1, &Filter::default(), &|_| true);
    let per_page = 1 + Kind::ALL.len() * 3 + RECIPES.len() + 2 + 5;
    assert_eq!(all.len(), 2 * per_page);
    let mut seen = std::collections::BTreeSet::new();
    assert!(all.iter().all(|v| seen.insert(v.id.clone())), "variant ids are unique");
    let again = plan_set(&ids, 1, &Filter::default(), &|_| true);
    assert!(all.iter().zip(&again).all(|(a, b)| a.id == b.id && a.seed == b.seed && a.stages.len() == b.stages.len()));
    let other = plan_set(&ids, 2, &Filter::default(), &|_| true);
    assert_ne!(all[1].seed, other[1].seed);
    let singles = all.iter().filter(|v| v.family == Family::Single).count();
    assert_eq!(singles, 2 * Kind::ALL.len() * 3);
    assert!(all.iter().filter(|v| v.family == Family::Mix).all(|v| v.stages.iter().all(|s| s.severity != Severity::Harsh)));
}

#[test]
fn scorer_ignores_damaged_lines_and_inserted_words() {
    let truth = vec!["Total 1,108.442".to_string(), "ref ************1234".to_string(), "lost line 99".to_string()];
    let t = variant_truth(&truth, &[2]);
    let perfect = score(&t, "Total 1,108.442\nref ************1234");
    assert_eq!((perfect.word_err, perfect.digit_missing, perfect.star_missing), (0, 0, 0));
    let wrong = score(&t, "Total 1.108.442 ref ***********1224");
    assert_eq!(wrong.digit_missing, 2);
    assert_eq!(wrong.star_missing, 1);
    let stamped = score_variant(&truth, &[2], "Total 1,108.442 PAID ref ************1234", &["PAID".to_string()]);
    assert_eq!(stamped.word_err, 0);
    // a reader that read the destroyed line too is not charged for it
    let read_all = score_variant(&truth, &[2], &truth.join("\n"), &[]);
    assert_eq!((read_all.word_err, read_all.bag_err, read_all.digit_fail()), (0, 0, 0));
}
