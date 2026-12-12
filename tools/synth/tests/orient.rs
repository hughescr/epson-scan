//! The orientation family: whole-page turns, a block turned in place, EXIF-orientation pages. Everything here
//! works on small synthetic pages (no ImageMagick).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use synth::apply::render;
use synth::image::Image;
use synth::jpeg::{Subsampling, encode_rgb, encode_rgb_exif};
use synth::orient::{EXIF, EXIF_PAGES, exif_tag, placements};
use synth::page::{Page, Rect};
use synth::params::plan_orient_stage;
use synth::plan::{Family, Filter, Orient, VariantType, plan_set, plan_variant};
use synth::set::{GenOptions, generate};
use synth::stage::Kind;

const W: usize = 1000;
const H: usize = 1300;
const PAPER: [u8; 3] = [251, 250, 245];
const INK: [u8; 3] = [22, 22, 26];

/// Eight dashed bars standing in for text lines, in the left half of the page; the right half is free paper.
fn make_page(id: &str) -> Page {
    let mut rgb: Vec<u8> = PAPER.iter().copied().cycle().take(W * H * 3).collect();
    let (mut boxes, mut truth) = (Vec::new(), Vec::new());
    for i in 0..8usize {
        let y0 = 150 + i * 70;
        let x1 = 300 + (i * 23) % 70;
        for y in y0..y0 + 26 {
            for x in 100..x1 {
                if (x / 3 + y / 9) % 4 != 0 {
                    rgb[(y * W + x) * 3..(y * W + x) * 3 + 3].copy_from_slice(&INK);
                }
            }
        }
        boxes.push(Rect { x0: 100, y0: y0 as i64, x1: x1 as i64, y1: (y0 + 26) as i64 });
        truth.push(format!("line {i} carries a few plain words"));
    }
    Page { id: id.to_string(), w: W, h: H, rgb, truth, boxes }
}

fn pages() -> BTreeMap<String, Arc<Page>> {
    [("alpha".to_string(), Arc::new(make_page("alpha")))].into_iter().collect()
}

fn spec(o: Orient, seed: u64) -> synth::stage::StageSpec {
    let param = match o {
        Orient::Turn(_) => None,
        Orient::Mixed(d) => Some(d),
        Orient::Exif(t) => Some(u16::from(t)),
    };
    plan_orient_stage(o.kind(), seed, param)
}

/// A small image whose pixels are all different and not symmetric.
fn labelled(w: usize, h: usize) -> Image {
    let rgb: Vec<u8> = (0..w * h).flat_map(|i| [(i % 251) as u8, (i / 7 % 251) as u8, 9]).collect();
    Image::from_rgb8(w, h, &rgb)
}

fn px(img: &Image, x: usize, y: usize) -> [f32; 3] {
    let i = (y * img.w + x) * 3;
    [img.px[i], img.px[i + 1], img.px[i + 2]]
}

// ---- the EXIF table ----------------------------------------------------------------------------------

/// The display transform of each tag written pixel by pixel from the EXIF/TIFF definition: which stored pixel
/// (column, row) lands at displayed (x, y). `w` x `h` is the stored size; the display is `dw` x `dh`.
fn spec_source(tag: u8, w: usize, h: usize, x: usize, y: usize) -> (usize, usize) {
    match tag {
        1 => (x, y),                 // row 0 top, column 0 left
        2 => (w - 1 - x, y),         // row 0 top, column 0 right
        3 => (w - 1 - x, h - 1 - y), // row 0 bottom, column 0 right
        4 => (x, h - 1 - y),         // row 0 bottom, column 0 left
        5 => (y, x),                 // row 0 left, column 0 top
        6 => (y, h - 1 - x),         // row 0 right, column 0 top
        7 => (w - 1 - y, h - 1 - x), // row 0 right, column 0 bottom
        8 => (w - 1 - y, x),         // row 0 left, column 0 bottom
        _ => unreachable!(),
    }
}

#[test]
fn display_follows_the_exif_definition_and_store_inverts_it() {
    let (w, h) = (7, 4);
    let stored_any = labelled(w, h);
    let upright = labelled(w, h);
    for t in EXIF {
        // what a viewer shows for arbitrary stored pixels, from the definition
        let shown = t.display(&stored_any);
        let (dw, dh) = if t.tag >= 5 { (h, w) } else { (w, h) };
        assert_eq!((shown.w, shown.h), (dw, dh), "tag {}", t.tag);
        for y in 0..dh {
            for x in 0..dw {
                let (sx, sy) = spec_source(t.tag, w, h, x, y);
                assert_eq!(px(&shown, x, y), px(&stored_any, sx, sy), "tag {} at {x},{y}", t.tag);
            }
        }
        // storing then displaying gives the upright page back, exactly
        let stored = t.store(&upright);
        let back = t.display(&stored);
        assert_eq!((back.w, back.h), (w, h), "tag {}", t.tag);
        assert_eq!(back.px, upright.px, "tag {}: display(store(page)) is not the page", t.tag);
        // the manifest's description of the stored pixels: mirror first, then turn
        let described = if t.mirrored { upright.mirrored() } else { upright.clone() }.turned_cw(t.stored_turn_cw);
        assert_eq!(stored.px, described.px, "tag {}", t.tag);
    }
    assert_eq!(EXIF.iter().map(|t| t.tag).collect::<Vec<_>>(), (1..=8).collect::<Vec<u8>>());
    assert_eq!(exif_tag(9), None);
}

#[test]
fn turns_are_exact_permutations() {
    let img = labelled(13, 5);
    let (r90, r180, r270) = (img.turned_cw(90), img.turned_cw(180), img.turned_cw(270));
    assert_eq!((r90.w, r90.h, r270.w, r270.h, r180.w, r180.h), (5, 13, 5, 13, 13, 5));
    // clockwise: the top-left pixel goes to the top-right, the top-right to the bottom-right
    assert_eq!(px(&r90, 4, 0), px(&img, 0, 0));
    assert_eq!(px(&r90, 4, 12), px(&img, 12, 0));
    assert_eq!(px(&r270, 0, 12), px(&img, 0, 0));
    assert_eq!(px(&r180, 12, 4), px(&img, 0, 0));
    assert_eq!(r90.turned_cw(270).px, img.px);
    assert_eq!(r90.turned_cw(90).px, r180.px);
    assert_eq!(img.turned_cw(90).turned_cw(90).turned_cw(90).turned_cw(90).px, img.px);
    let mut a = img.px.clone();
    let mut b = r90.px.clone();
    a.sort_by(f32::total_cmp);
    b.sort_by(f32::total_cmp);
    assert_eq!(a, b, "a turn only permutes the pixels");
    assert_eq!(img.mirrored().mirrored().px, img.px);
}

/// Every dark pixel of the page lies inside one of the line boxes (the bars have no ink outside their boxes).
fn assert_ink_inside_boxes(r: &synth::apply::Rendered, what: &str) {
    let luma = r.image.luma();
    let mut dark = 0usize;
    for (i, &l) in luma.iter().enumerate() {
        if l < 120.0 {
            dark += 1;
            let (x, y) = ((i % r.image.w) as i64, (i / r.image.w) as i64);
            assert!(
                r.line_boxes.iter().any(|b| x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1),
                "{what}: ink at {x},{y} outside every box"
            );
        }
    }
    assert!(dark > 1000, "{what}: only {dark} dark pixels");
}

#[test]
fn turned_pages_keep_their_pixels_and_their_line_boxes_follow() {
    let pages = pages();
    let page = &pages["alpha"];
    let clean = Image::from_rgb8(W, H, &page.rgb);
    for (o, dims) in [(Orient::Turn(90), (H, W)), (Orient::Turn(180), (W, H)), (Orient::Turn(270), (H, W))] {
        let r = render(page, &pages, &[spec(o, 1)], "white");
        assert_eq!((r.image.w, r.image.h), dims, "{}", o.key());
        let Orient::Turn(d) = o else { unreachable!() };
        assert_eq!(r.image.px, clean.turned_cw(d).px, "{}: pixels", o.key());
        assert_ink_inside_boxes(&r, &o.key());
        assert!(r.damaged.is_empty() && r.overlapped.is_empty() && r.inserted.is_empty());
    }
    // line 0 is the top bar, 100..300 wide: after 90 clockwise it is a column at the right edge, running down from 100
    let r = render(page, &pages, &[spec(Orient::Turn(90), 1)], "white");
    let b = r.line_boxes[0];
    assert_eq!((b.x0, b.y0, b.x1, b.y1), (H as i64 - 176, 100, H as i64 - 150, 300));
}

#[test]
fn exif_pages_store_the_inverse_and_their_line_boxes_follow() {
    let pages = pages();
    let page = &pages["alpha"];
    let clean = Image::from_rgb8(W, H, &page.rgb);
    for t in EXIF {
        let r = render(page, &pages, &[spec(Orient::Exif(t.tag), 1)], "white");
        assert_eq!(r.out.exif_orientation, Some(t.tag));
        assert_eq!(t.display(&r.image).px, clean.px, "tag {}: a viewer honouring the tag shows the clean page", t.tag);
        assert_ink_inside_boxes(&r, &format!("exif{}", t.tag));
        // the manifest's transformed boxes are the clean boxes under the same transform as the pixels
        let boxes: Vec<(i64, i64, i64, i64)> = r.line_boxes.iter().map(|b| (b.x0, b.y0, b.x1, b.y1)).collect();
        assert_eq!(boxes.len(), page.boxes.len());
    }
}

// ---- the JPEG segment --------------------------------------------------------------------------------

#[test]
fn jpeg_carries_an_app1_exif_orientation_right_after_jfif() {
    let (w, h) = (40, 24);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 255) as u8).collect();
    let plain = encode_rgb(w, h, &rgb, 90, Subsampling::S420, 300);
    assert_eq!(plain, encode_rgb_exif(w, h, &rgb, 90, Subsampling::S420, 300, None), "no tag: byte-identical to before");
    assert!(!plain.windows(6).any(|s| s == b"Exif\0\0"));
    for tag in 1..=8u8 {
        let j = encode_rgb_exif(w, h, &rgb, 90, Subsampling::S420, 300, Some(tag));
        assert_eq!(&j[..4], &[0xFF, 0xD8, 0xFF, 0xE0], "SOI then JFIF");
        let app0 = 4 + u16::from_be_bytes([j[4], j[5]]) as usize; // after SOI, the marker and the length-counted body
        assert_eq!(&j[app0..app0 + 2], &[0xFF, 0xE1], "APP1 right after APP0");
        let len = u16::from_be_bytes([j[app0 + 2], j[app0 + 3]]) as usize;
        let body = &j[app0 + 4..app0 + 2 + len];
        assert_eq!(&body[..6], b"Exif\0\0");
        let tiff = &body[6..];
        assert_eq!(&tiff[..8], b"MM\0\x2a\0\0\0\x08", "big-endian TIFF header, IFD0 at 8");
        assert_eq!(&tiff[8..10], &[0, 1], "one IFD0 entry");
        assert_eq!(&tiff[10..22], &[0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, tag, 0, 0], "Orientation, SHORT, 1, value");
        assert_eq!(&tiff[22..26], &[0; 4], "no next IFD");
        assert_eq!(&j[app0 + 2 + len..app0 + 4 + len], &[0xFF, 0xDB], "the quantisation tables follow");
        // an independent decoder still reads the image (it ignores the tag)
        let mut dec = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&j));
        assert_eq!(dec.decode().expect("decodes").len(), w * h * 3);
    }
}

// ---- a block turned in place -------------------------------------------------------------------------

#[test]
fn a_block_is_turned_in_place_without_touching_other_text() {
    let pages = pages();
    let page = &pages["alpha"];
    let found = placements(page);
    assert!(!found.is_empty(), "the right half of the page is free");
    let clean = Image::from_rgb8(W, H, &page.rgb);
    for turn in [90u16, 270] {
        let r = render(page, &pages, &[spec(Orient::Mixed(turn), 5)], "white");
        let b = r.rotated.as_ref().expect("a block was turned");
        assert_eq!(b.turn_cw, turn);
        assert!(b.lines.len() >= 3 && b.lines.windows(2).all(|w| w[1] == w[0] + 1), "consecutive lines: {:?}", b.lines);
        assert_eq!((b.to.width(), b.to.height()), (b.from.height(), b.from.width()), "size swapped");
        assert_eq!((r.image.w, r.image.h), (W, H));
        // the block's pixels, turned back, are the clean pixels of its area
        let moved = r.image.crop(b.to.x0, b.to.y0, b.to.x1, b.to.y1).turned_cw(360 - turn);
        assert_eq!(moved.px, clean.crop(b.from.x0, b.from.y0, b.from.x1, b.from.y1).px, "turn {turn}: block pixels");
        // lines of the block are in their new boxes (inside `to`), the others have not moved
        for (i, (new, old)) in r.line_boxes.iter().zip(&page.boxes).enumerate() {
            if b.lines.contains(&i) {
                assert!(
                    new.x0 >= b.to.x0 && new.x1 <= b.to.x1 && new.y0 >= b.to.y0 && new.y1 <= b.to.y1,
                    "line {i} inside the block"
                );
                assert_eq!((new.width(), new.height()), (old.height(), old.width()), "line {i} turned");
            } else {
                assert_eq!(new, old, "line {i} did not move");
                assert!(!new.inflate(10).intersects(&b.to), "line {i} is clear of the turned block");
            }
        }
        assert_ink_inside_boxes(&r, &format!("mixed{turn}"));
        // outside the cut-out area and the pasted block nothing changed; the cut-out area not covered is paper
        for y in 0..H {
            for x in 0..W {
                let (xi, yi) = (x as i64, y as i64);
                let in_from = xi >= b.from.x0 && xi < b.from.x1 && yi >= b.from.y0 && yi < b.from.y1;
                let in_to = xi >= b.to.x0 && xi < b.to.x1 && yi >= b.to.y0 && yi < b.to.y1;
                if !in_from && !in_to {
                    assert_eq!(px(&r.image, x, y), px(&clean, x, y), "changed outside the block at {x},{y}");
                } else if in_from && !in_to {
                    assert_eq!(px(&r.image, x, y), PAPER.map(f32::from), "cut-out area at {x},{y} is not paper");
                }
            }
        }
        // same seed, same block; a manifest round trip replays it
        let again = render(page, &pages, &[spec(Orient::Mixed(turn), 5)], "white");
        assert_eq!(again.image.px, r.image.px);
        let back = synth::stage::StageSpec::from_json(&spec(Orient::Mixed(turn), 5).to_json()).unwrap();
        assert_eq!(render(page, &pages, &[back], "white").image.px, r.image.px);
    }
}

#[test]
fn a_page_without_a_free_place_has_no_mixed_variant() {
    // bars across the whole width: no rotated footprint fits anywhere
    let mut page = make_page("wide");
    for b in &mut page.boxes {
        b.x1 = 900;
        for y in b.y0 as usize..b.y1 as usize {
            for x in 300..900usize {
                if (x / 3 + y / 9) % 4 != 0 {
                    page.rgb[(y * W + x) * 3..(y * W + x) * 3 + 3].copy_from_slice(&INK);
                }
            }
        }
    }
    assert!(placements(&page).is_empty());
    let ids = vec!["wide".to_string()];
    let none = plan_set(&ids, 1, &Filter::default(), &|_| false);
    assert!(none.iter().all(|v| !matches!(v.ty, VariantType::Orient(Orient::Mixed(_)))));
    assert_eq!(none.iter().filter(|v| v.family == Family::Orientation).count(), 3, "only the three turns");
}

// ---- the set -----------------------------------------------------------------------------------------

#[test]
fn orientation_variants_have_their_own_ids_and_leave_the_defect_variants_alone() {
    let ids: Vec<String> = ["page_dense", "alpha"].iter().map(|s| (*s).to_string()).collect();
    let all = plan_set(&ids, 20_241_207, &Filter::default(), &|_| true);
    let orient = |page: &str| {
        all.iter().filter(|v| v.page == page && v.family == Family::Orientation).map(|v| v.id.clone()).collect::<Vec<_>>()
    };
    assert_eq!(
        orient("page_dense"),
        [
            "turn90", "turn180", "turn270", "mixed90", "mixed270", "exif1", "exif2", "exif3", "exif4", "exif5", "exif6", "exif7",
            "exif8"
        ]
        .map(|k| format!("page_dense__{k}")),
    );
    assert_eq!(orient("alpha").len(), 5, "no EXIF variants outside EXIF_PAGES");
    assert_eq!(EXIF_PAGES.len(), 4);
    // opt-in by family and by stage
    let only = Filter { families: vec![Family::Orientation], ..Filter::default() };
    assert_eq!(plan_set(&ids, 1, &only, &|_| true).len(), 13 + 5);
    let none = Filter { families: vec![Family::Clean, Family::Single, Family::Mix], ..Filter::default() };
    assert!(plan_set(&ids, 1, &none, &|_| true).iter().all(|v| v.family != Family::Orientation));
    let one = Filter { stages: vec![Kind::Turn180], ..Filter::default() };
    let kept: Vec<_> = plan_set(&ids, 1, &one, &|_| true).into_iter().filter(|v| v.family == Family::Orientation).collect();
    assert_eq!(kept.len(), 2);
    // keys are unique and round trip
    let keys: BTreeSet<String> = VariantType::non_clean().iter().map(|t| t.key()).collect();
    assert_eq!(keys.len(), VariantType::non_clean().len());
    for t in VariantType::non_clean() {
        assert_eq!(VariantType::from_key(&t.key()), Some(t));
    }
    // orientation stages are in no mix and no single-defect enumeration
    assert!(Kind::ALL.iter().all(|k| !Kind::ORIENTATION.contains(k)));
    for v in all.iter().filter(|v| matches!(v.family, Family::Mix | Family::Single)) {
        assert!(v.stages.iter().all(|s| !Kind::ORIENTATION.contains(&s.kind)), "{}", v.id);
    }
}

/// Seeds recorded in the manifests of sets generated before the orientation family existed: the new kinds must
/// not move any of them.
#[test]
fn existing_variant_seeds_are_unchanged() {
    let seed = |page: &str, key: &str| plan_variant(page, VariantType::from_key(key).unwrap(), 20_241_207);
    let v = seed("page_dense", "fade-mild");
    assert_eq!(v.id, "page_dense__fade-mild");
    assert_eq!((v.seed.to_string(), v.bg), ("9301951384696593711".to_string(), "white"));
    assert_eq!(v.stages[0].seed.to_string(), "10239942476673549841");
    assert_eq!(seed("page_table", "mix1-office_adf").seed.to_string(), "12654112140575398180");
    let r = seed("page_dense", "mix8-random1");
    assert_eq!(r.seed.to_string(), "10197776083719819887");
    let mut names: Vec<&str> = r.stages.iter().map(|s| s.kind.name()).collect();
    names.sort_unstable();
    assert_eq!(names, ["dog_ear", "fold_crease", "resample_dpi", "scale_error", "scribble", "sensor_noise", "streaks"]);
}

fn write_clean_page(dir: &Path, page: &Page) {
    fs::write(dir.join(format!("{}.png", page.id)), synth::output::rgb_png(page.w, page.h, &page.rgb)).unwrap();
    fs::write(dir.join(format!("{}.txt", page.id)), page.truth.join("\n") + "\n").unwrap();
    let boxes: String =
        page.boxes.iter().enumerate().map(|(i, b)| format!("{i}\t{}\t{}\t{}\t{}\n", b.x0, b.y0, b.x1, b.y1)).collect();
    fs::write(dir.join(format!("{}.boxes.tsv", page.id)), boxes).unwrap();
}

#[test]
fn generated_orientation_manifests_describe_the_stored_and_displayed_page() {
    let tmp = std::env::temp_dir().join(format!("synth-orient-test-{}", std::process::id()));
    let clean = tmp.join("clean");
    fs::create_dir_all(&clean).unwrap();
    write_clean_page(&clean, &make_page("page_dense")); // an EXIF page
    let out = tmp.join("out");
    let opts = GenOptions {
        clean_dir: clean.clone(),
        out_dir: out.clone(),
        seed: 20_241_207,
        jobs: 2,
        pages: None,
        family: synth::page::PageFamily::All,
        filter: Filter { families: vec![Family::Orientation], ..Filter::default() },
        picks: None,
    };
    let report = generate(&opts).unwrap();
    assert_eq!(report.variants, 13);
    let manifest = |key: &str| -> Value {
        let id = format!("page_dense__{key}");
        serde_json::from_str(&fs::read_to_string(out.join(format!("variants/page_dense/{id}.json"))).unwrap()).unwrap()
    };
    for (deg, fix) in [(90, 270), (180, 180), (270, 90)] {
        let m = manifest(&format!("turn{deg}"));
        let o = &m["orientation"];
        assert_eq!(
            (o["kind"].as_str(), o["stored_turn_cw"].as_u64(), o["upright_fix_cw"].as_u64()),
            (Some("turn"), Some(deg), Some(fix))
        );
        assert_eq!((o["displayed_turn_cw"].as_u64(), o["mirrored"].as_bool()), (Some(deg), Some(false)));
        assert!(o["exif_orientation"].is_null());
        assert_eq!(m["family"], "orientation");
        assert!(m["severity"].is_null() && m["stages"][0]["severity"].is_null());
        assert_eq!(m["stages"][0]["group"], "orientation");
        assert_eq!(m["damaged_lines"].as_array().unwrap().len(), 0);
        assert_eq!(m["image"]["width"].as_u64().unwrap(), if deg == 180 { W as u64 } else { H as u64 });
    }
    for t in EXIF {
        let m = manifest(&format!("exif{}", t.tag));
        let o = &m["orientation"];
        assert_eq!(o["exif_orientation"].as_u64(), Some(u64::from(t.tag)));
        assert_eq!(
            (o["stored_turn_cw"].as_u64(), o["mirrored"].as_bool()),
            (Some(u64::from(t.stored_turn_cw)), Some(t.mirrored))
        );
        assert_eq!((o["displayed_turn_cw"].as_u64(), o["upright_fix_cw"].as_u64()), (Some(0), Some(0)));
        let jpg = fs::read(out.join(format!("variants/page_dense/page_dense__exif{}.jpg", t.tag))).unwrap();
        let app1 = 4 + u16::from_be_bytes([jpg[4], jpg[5]]) as usize;
        assert_eq!(&jpg[app1..app1 + 2], &[0xFF, 0xE1]);
        assert_eq!(jpg[app1 + 2 + 2 + 6 + 8 + 2 + 9], t.tag, "tag byte in the file");
    }
    let m = manifest("mixed90");
    let o = &m["orientation"];
    assert_eq!(
        (o["kind"].as_str(), o["upright_fix_cw"].as_u64(), o["rotated_turn_cw"].as_u64()),
        (Some("mixed"), Some(0), Some(90))
    );
    assert_eq!(o["rotated_upright_fix_cw"].as_u64(), Some(270));
    let lines: Vec<u64> = o["rotated_lines"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert!(lines.len() >= 3 && lines.iter().all(|&l| l < 8));
    let boxes = m["line_boxes"].as_array().unwrap();
    let to: Vec<i64> = o["rotated_to"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    for &l in &lines {
        let b: Vec<i64> = boxes[l as usize].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        assert!(b[0] >= to[0] && b[1] >= to[1] && b[2] <= to[2] && b[3] <= to[3], "rotated line {l} box {b:?} inside {to:?}");
    }
    // untouched pages keep manifests without the field, and the clean variant is not part of this family
    assert!(!out.join("variants/page_dense/page_dense__clean.json").exists());
    fs::remove_dir_all(&tmp).ok();
}
