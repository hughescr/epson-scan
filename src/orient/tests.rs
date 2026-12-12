use std::cell::Cell;

use super::*;
use crate::vision::{Line, Page, Point, Rect};

/// A small baseline JPEG with no EXIF segment.
const JPEG: &[u8] = include_bytes!("../../tests/fixtures/tiny-baseline.jpg");

/// Whether `ImageIO` can read images here (it cannot in some sandboxes).
fn image_io() -> bool {
    let ok = ImageHeader::read(JPEG).is_ok();
    if !ok {
        eprintln!("SKIPPED: ImageIO is unavailable here");
    }
    ok
}

/// A stored image of `width` x `height` whose pixels are their own
/// coordinates.
fn coordinates(width: usize, height: usize) -> Vec<[u8; 2]> {
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            pixels.push([
                u8::try_from(x % 256).unwrap(),
                u8::try_from(y % 256).unwrap(),
            ]);
        }
    }
    pixels
}

#[test]
fn tags_and_turns_round_trip() {
    for (n, o) in Orientation::ALL.into_iter().enumerate() {
        let tag = u32::try_from(n + 1).unwrap();
        assert_eq!(Orientation::from_tag(tag), Some(o));
        assert_eq!(u32::from(o.tag()), tag);
    }
    assert_eq!(Orientation::from_tag(0), None);
    assert_eq!(Orientation::from_tag(9), None);
    for t in Turn::ALL {
        assert_eq!(Turn::from_degrees(t.degrees()), Some(t));
        assert_eq!(t.then(t.inverse()), Turn::None);
        assert_eq!(t.inverse().then(t), Turn::None);
    }
    assert_eq!(Turn::from_degrees(45), None);
    assert_eq!(Turn::Cw90.then(Turn::Cw270), Turn::None);
    assert_eq!(Turn::Cw180.then(Turn::Cw270), Turn::Cw90);
    for o in Orientation::ALL {
        for t in Turn::ALL {
            assert_eq!(o.then(t).then(t.inverse()), o, "{o} then {t}");
        }
    }
}

#[test]
fn every_orientation_shows_the_pixels_as_its_reading_says() {
    // 130 x 70 crosses the 64-pixel tiles of the transposing copy.
    for (width, height) in [(5, 3), (130, 70), (1, 4)] {
        let stored = coordinates(width, height);
        for o in Orientation::ALL {
            let shown = o.display(&stored, width, height).unwrap();
            let (sw, sh) = o.shown_size(
                u32::try_from(width).unwrap(),
                u32::try_from(height).unwrap(),
            );
            let (sw, sh) = (sw as usize, sh as usize);
            assert_eq!(shown.len(), sw * sh);
            for y in 0..sh {
                for x in 0..sw {
                    let (sx, sy) = o.stored_pixel(
                        u32::try_from(x).unwrap(),
                        u32::try_from(y).unwrap(),
                        u32::try_from(width).unwrap(),
                        u32::try_from(height).unwrap(),
                    );
                    assert_eq!(
                        shown[y * sw + x],
                        stored[sy as usize * width + sx as usize],
                        "tag {o}, {width}x{height}, shown ({x}, {y})"
                    );
                }
            }
        }
    }
    assert_eq!(Orientation::Right.display(&[[0_u8; 1]; 5], 2, 3), None);
}

#[test]
fn the_tags_show_the_pixels_as_the_exif_standard_says() {
    // A 3 x 2 image with its top-left pixel 1: where it is shown.
    let stored: Vec<[u8; 1]> = vec![[1], [0], [0], [0], [0], [0]];
    let where_shown = |o: Orientation| {
        let shown = o.display(&stored, 3, 2).unwrap();
        let (sw, _) = o.shown_size(3, 2);
        let at = shown.iter().position(|p| p[0] == 1).unwrap();
        (at % sw as usize, at / sw as usize)
    };
    // The stored top-left goes to: 1 top-left, 2 top-right, 3 bottom-right,
    // 4 bottom-left, 5 top-left, 6 top-right, 7 bottom-right, 8 bottom-left.
    let expected = [
        (0, 0),
        (2, 0),
        (2, 1),
        (0, 1),
        (0, 0),
        (1, 0),
        (1, 2),
        (0, 2),
    ];
    for (o, want) in Orientation::ALL.into_iter().zip(expected) {
        assert_eq!(where_shown(o), want, "tag {o}");
    }
}

#[test]
fn turning_after_a_tag_is_the_composite_tag() {
    let (width, height) = (7, 4);
    let stored = coordinates(width, height);
    for o in Orientation::ALL {
        let shown = o.display(&stored, width, height).unwrap();
        let (sw, sh) = o.shown_size(7, 4);
        for t in Turn::ALL {
            let twice = t
                .orientation()
                .display(&shown, sw as usize, sh as usize)
                .unwrap();
            let once = o.then(t).display(&stored, width, height).unwrap();
            assert_eq!(once, twice, "tag {o} then {t}");
        }
    }
}

#[test]
fn a_turn_and_its_inverse_give_back_the_pixels() {
    let (width, height) = (9, 5);
    let stored = coordinates(width, height);
    for t in Turn::ALL {
        let turned = t.orientation().display(&stored, width, height).unwrap();
        let (tw, th) = t.orientation().shown_size(9, 5);
        let back = t
            .inverse()
            .orientation()
            .display(&turned, tw as usize, th as usize)
            .unwrap();
        assert_eq!(back, stored, "{t}");
    }
}

#[test]
fn the_pdf_matrix_draws_each_stored_pixel_where_it_is_shown() {
    let (width, height) = (5_u32, 3_u32);
    for o in Orientation::ALL {
        let (sw, sh) = o.shown_size(width, height);
        // One point per pixel: the page is the shown image's size.
        let m = o.pdf_matrix(f64::from(sw), f64::from(sh));
        for y in 0..sh {
            for x in 0..sw {
                let (sx, sy) = o.stored_pixel(x, y, width, height);
                // The image's unit square: across to the right, up the
                // page; row 0 of the samples is the top.
                let across = (f64::from(sx) + 0.5) / f64::from(width);
                let up = 1.0 - (f64::from(sy) + 0.5) / f64::from(height);
                let page_x = m[0] * across + m[2] * up + m[4];
                let page_y = m[1] * across + m[3] * up + m[5];
                let want_x = f64::from(x) + 0.5;
                let want_y = f64::from(sh) - (f64::from(y) + 0.5);
                assert!(
                    (page_x - want_x).abs() < 1e-9 && (page_y - want_y).abs() < 1e-9,
                    "tag {o}: shown ({x}, {y}) drawn at ({page_x}, {page_y})"
                );
            }
        }
    }
}

#[test]
fn settings_parse() {
    assert_eq!(Setting::parse("auto"), Ok(Setting::Auto));
    assert_eq!(Setting::parse("off"), Ok(Setting::Off));
    assert_eq!(Setting::parse("0"), Ok(Setting::Force(Turn::None)));
    assert_eq!(Setting::parse("270"), Ok(Setting::Force(Turn::Cw270)));
    assert!(Setting::parse("45").is_err());
    assert!(Setting::parse("upright").is_err());
    for s in ["auto", "off", "0", "90", "180", "270"] {
        assert_eq!(Setting::parse(s).unwrap().to_string(), s);
    }
    assert_eq!(Setting::default(), Setting::Auto);
}

// ---- EXIF ------------------------------------------------------------------

#[test]
fn a_jpeg_without_exif_gets_one_segment_and_keeps_its_data() {
    assert_eq!(exif::read(JPEG), None);
    for o in Orientation::ALL {
        let tagged = exif::retag(JPEG, o).unwrap();
        assert_eq!(exif::read(&tagged), Some(o.tag()), "tag {o}");
        assert_eq!(tagged.len(), JPEG.len() + 36);
        // After the JFIF segment (20 bytes with SOI), the new segment, then
        // the file as it was.
        assert_eq!(&tagged[..20], &JPEG[..20]);
        assert_eq!(&tagged[56..], &JPEG[20..]);
        // A second retag changes the value in place.
        for p in Orientation::ALL {
            let again = exif::retag(&tagged, p).unwrap();
            assert_eq!(again.len(), tagged.len());
            assert_eq!(exif::read(&again), Some(p.tag()));
        }
    }
}

/// `JPEG` with a big-endian EXIF segment whose one entry is `tag` (a SHORT
/// of value `value`), after the JFIF segment.
fn with_exif_entry(tag: u16, value: u16) -> Vec<u8> {
    let mut segment = vec![0xFF, 0xE1, 0x00, 0x22];
    segment.extend_from_slice(b"Exif\0\0");
    segment.extend_from_slice(&[b'M', b'M', 0x00, 0x2A, 0, 0, 0, 8]);
    segment.extend_from_slice(&[0, 1]);
    segment.extend_from_slice(&tag.to_be_bytes());
    segment.extend_from_slice(&[0, 3, 0, 0, 0, 1]);
    segment.extend_from_slice(&value.to_be_bytes());
    segment.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    assert_eq!(segment.len(), 36);
    let mut out = JPEG[..20].to_vec();
    out.extend_from_slice(&segment);
    out.extend_from_slice(&JPEG[20..]);
    out
}

#[test]
fn a_big_endian_orientation_is_read_and_changed_in_place() {
    let tagged = with_exif_entry(0x0112, 6);
    assert_eq!(exif::read(&tagged), Some(6));
    let changed = exif::retag(&tagged, Orientation::Down).unwrap();
    assert_eq!(changed.len(), tagged.len());
    assert_eq!(exif::read(&changed), Some(3));
}

#[test]
fn an_exif_segment_without_an_orientation_is_set_aside() {
    // An EXIF segment with only a camera make (0x010F).
    let other = with_exif_entry(0x010F, 7);
    assert_eq!(exif::read(&other), None);
    let tagged = exif::retag(&other, Orientation::Left).unwrap();
    assert_eq!(exif::read(&tagged), Some(8));
    // The old segment no longer reads as EXIF: its marker is APP15.
    assert_eq!(tagged[20 + 36 + 1], 0xEF);
    assert_eq!(&tagged[20 + 36 + 4..20 + 36 + 10], b"Exif\0\0");
}

#[test]
fn an_orientation_entry_cut_short_is_not_read_or_written_past_its_segment() {
    for little in [true, false] {
        // An EXIF segment that ends just after the entry's count: its value
        // would be the first two bytes of the next segment.
        let mut segment = vec![0xFF, 0xE1, 0x00, 26];
        segment.extend_from_slice(b"Exif\0\0");
        let (header, entry): ([u8; 10], [u8; 8]) = if little {
            (
                [b'I', b'I', 0x2A, 0, 8, 0, 0, 0, 1, 0],
                [0x12, 0x01, 3, 0, 1, 0, 0, 0],
            )
        } else {
            (
                [b'M', b'M', 0, 0x2A, 0, 0, 0, 8, 0, 1],
                [0x01, 0x12, 0, 3, 0, 0, 0, 1],
            )
        };
        segment.extend_from_slice(&header);
        segment.extend_from_slice(&entry);
        assert_eq!(segment.len(), 28);
        let mut jpeg = JPEG[..20].to_vec();
        jpeg.extend_from_slice(&segment);
        jpeg.extend_from_slice(&JPEG[20..]);
        assert_eq!(exif::read(&jpeg), None, "little endian {little}");
        let tagged = exif::retag(&jpeg, Orientation::Right).unwrap();
        assert_eq!(exif::read(&tagged), Some(6));
        // The new segment goes in after the JFIF one; everything after the
        // short segment is the file's bytes, untouched.
        assert_eq!(
            &tagged[20 + 36 + 28..],
            &JPEG[20..],
            "little endian {little}"
        );
    }
}

#[test]
fn what_is_not_a_jpeg_is_not_retagged() {
    assert_eq!(exif::retag(b"", Orientation::Right), None);
    assert_eq!(exif::retag(b"not a jpeg", Orientation::Right), None);
    // A segment that runs past the end.
    assert_eq!(exif::retag(&JPEG[..30], Orientation::Right), None);
    assert_eq!(exif::read(b"\xFF\xD8"), None);
}

#[test]
fn image_io_reads_the_retagged_copy_as_the_tag_says() {
    if !image_io() {
        return;
    }
    let header = ImageHeader::read(JPEG).unwrap();
    for o in Orientation::ALL {
        let copy = turned_copy(JPEG, o).unwrap();
        let read = ImageHeader::read(&copy).unwrap();
        assert_eq!(read.orientation, Some(u32::from(o.tag())));
        assert_eq!(
            (read.width, read.height),
            o.shown_size(header.width, header.height)
        );
        assert_eq!(stored_orientation(&copy), o);
    }
    assert_eq!(stored_orientation(JPEG), Orientation::Up);
    assert_eq!(stored_orientation(b"junk"), Orientation::Up);
}

// ---- detection -------------------------------------------------------------

/// A line of `text` whose text runs in direction `quarter` (0 right, 1 down,
/// 2 left, 3 up), tilted a further `tilt` degrees clockwise.
fn line_at(text: &str, quarter: u32, tilt: f64) -> Line {
    let angle = (f64::from(quarter) * 90.0 + tilt).to_radians();
    let (vx, vy) = (angle.cos(), angle.sin());
    // Down the text's own page: the direction turned 90° clockwise.
    let (nx, ny) = (-vy, vx);
    let tl = Point { x: 500.0, y: 500.0 };
    let tr = Point {
        x: tl.x + 200.0 * vx,
        y: tl.y + 200.0 * vy,
    };
    let br = Point {
        x: tr.x + 20.0 * nx,
        y: tr.y + 20.0 * ny,
    };
    let bl = Point {
        x: tl.x + 20.0 * nx,
        y: tl.y + 20.0 * ny,
    };
    Line {
        text: text.to_owned(),
        candidates: vec![text.to_owned()],
        bounds: Rect {
            x: 300.0,
            y: 300.0,
            width: 400.0,
            height: 400.0,
        },
        corners: [tl, tr, br, bl],
        words: Vec::new(),
    }
}

fn page_of(lines: Vec<Line>) -> Page {
    Page {
        width: 1000,
        height: 1000,
        lines,
    }
}

/// `n` characters of text (no spaces).
fn chars(n: usize) -> String {
    "x".repeat(n)
}

#[test]
fn the_direction_of_the_text_gives_the_turn() {
    for (quarter, turn) in [
        (0, Turn::None),
        (1, Turn::Cw270),
        (2, Turn::Cw180),
        (3, Turn::Cw90),
    ] {
        let found = detect(&page_of(vec![
            line_at(&chars(30), quarter, 0.0),
            line_at(&chars(30), quarter, 3.0),
        ]));
        assert_eq!(found.turn, turn, "quarter {quarter}");
        assert!((found.confidence - 1.0).abs() < 1e-12);
        assert_eq!(found.characters, 60);
        let action = if turn == Turn::None {
            Action::Upright
        } else {
            Action::Turned
        };
        assert_eq!(found.action(), action);
    }
}

#[test]
fn characters_not_lines_decide_and_spaces_do_not_count() {
    // Three short sideways lines against one long upright line.
    let found = detect(&page_of(vec![
        line_at("a b", 1, 0.0),
        line_at("c d", 1, 0.0),
        line_at("e f", 1, 0.0),
        line_at(&format!("{} {}", chars(40), chars(40)), 0, 0.0),
    ]));
    assert_eq!(found.turn, Turn::None);
    assert_eq!(found.characters, 80);
    assert_eq!(found.total, 86);
}

#[test]
fn a_stamp_in_the_margin_does_not_turn_the_page() {
    let found = detect(&page_of(vec![
        line_at(&chars(200), 0, 0.0),
        line_at(&chars(20), 3, 0.0),
    ]));
    assert_eq!(found.action(), Action::Upright);
    assert!(found.confidence > 0.9);
}

#[test]
fn a_mixed_page_without_a_clear_majority_is_left_alone() {
    let found = detect(&page_of(vec![
        line_at(&chars(60), 0, 0.0),
        line_at(&chars(50), 1, 0.0),
    ]));
    assert_eq!(found.action(), Action::Unclear);
    // A clear majority of a mixed page decides.
    let found = detect(&page_of(vec![
        line_at(&chars(20), 0, 0.0),
        line_at(&chars(150), 1, 0.0),
    ]));
    assert_eq!(found.turn, Turn::Cw270);
    assert_eq!(found.action(), Action::Turned);
}

#[test]
fn little_text_is_not_enough() {
    let found = detect(&page_of(vec![line_at(&chars(MIN_CHARACTERS - 1), 2, 0.0)]));
    assert_eq!(found.turn, Turn::Cw180);
    assert_eq!(found.action(), Action::LittleText);
    let empty = detect(&page_of(Vec::new()));
    assert_eq!(empty.action(), Action::LittleText);
    assert_eq!(empty.turn, Turn::None);
    assert!(empty.confidence.abs() < f64::EPSILON);
}

#[test]
fn tilted_lines_count_only_within_the_tilt_limit() {
    for tilt in [-25.0, -5.0, 5.0, 15.0, 25.0] {
        let found = detect(&page_of(vec![line_at(&chars(40), 1, tilt)]));
        assert_eq!(found.turn, Turn::Cw270, "tilt {tilt}");
        assert_eq!(found.action(), Action::Turned, "tilt {tilt}");
    }
    // At 45° a line is as near one right angle as the next: it says nothing,
    // and a page of such text has no clear direction (it is not probed).
    let found = detect(&page_of(vec![line_at(&chars(40), 1, 45.0)]));
    assert_eq!(found.characters, 0);
    assert_eq!(found.action(), Action::Unclear);
    // Enough text, but too little of it in the majority direction.
    let found = detect(&page_of(vec![
        line_at(&chars(MIN_CHARACTERS - 1), 1, 0.0),
        line_at(&chars(3), 0, 45.0),
    ]));
    assert_eq!(found.action(), Action::Unclear);
    // Lines past the limit count against the confidence.
    let found = detect(&page_of(vec![
        line_at(&chars(60), 1, 0.0),
        line_at(&chars(40), 0, 40.0),
    ]));
    assert_eq!(found.action(), Action::Unclear);
}

#[test]
fn degenerate_corners_give_no_direction() {
    let mut line = line_at(&chars(40), 0, 0.0);
    line.corners = [Point { x: 1.0, y: 1.0 }; 4];
    assert_eq!(detect::line_angle(&line.corners), None);
    line.corners[1].x = f64::NAN;
    assert_eq!(detect::line_angle(&line.corners), None);
    assert_eq!(detect(&page_of(vec![line])).characters, 0);
}

// ---- recognition -------------------------------------------------------------

/// The quarter turn of an unmirrored orientation (0 for mirrored ones,
/// which the fake never sees).
fn quarters(o: Orientation) -> u32 {
    match o {
        Orientation::Right => 1,
        Orientation::Down => 2,
        Orientation::Left => 3,
        _ => 0,
    }
}

/// A fake Vision for pages whose stored text runs in direction `stored`:
/// each image is read as its orientation tag shows it, so the text runs
/// `stored` plus the tag's turn. Text that would run left (upside down) is
/// read as nothing when `blind_upside_down` is set (as Vision does on some
/// dense tables). Counts its calls.
struct Fake {
    stored: u32,
    characters: usize,
    blind_upside_down: bool,
    calls: Cell<usize>,
}

impl Fake {
    fn new(stored: u32, characters: usize) -> Self {
        Self {
            stored,
            characters,
            blind_upside_down: false,
            calls: Cell::new(0),
        }
    }

    fn recognize(&self, images: &[Vec<u8>]) -> Vec<Result<Page, VisionError>> {
        self.calls.set(self.calls.get() + 1);
        images
            .iter()
            .map(|image| {
                let shown = (self.stored + quarters(stored_orientation(image))) % 4;
                if self.blind_upside_down && shown == 2 {
                    return Ok(page_of(Vec::new()));
                }
                Ok(page_of(vec![line_at(&chars(self.characters), shown, 0.0)]))
            })
            .collect()
    }
}

/// The direction of the first line of `page`'s result.
fn direction(result: &Result<Page, VisionError>) -> Option<u32> {
    let page = result.as_ref().ok()?;
    let angle = detect::line_angle(&page.lines.first()?.corners)?;
    (0..4).find(|&q| {
        let off = (angle - f64::from(q) * 90.0).rem_euclid(360.0);
        off.min(360.0 - off) < 1.0
    })
}

#[test]
fn a_turned_page_is_turned_upright_and_read_again() {
    if !image_io() {
        return;
    }
    for (stored, turn) in [
        (0, Turn::None),
        (1, Turn::Cw270),
        (2, Turn::Cw180),
        (3, Turn::Cw90),
    ] {
        let fake = Fake::new(stored, 50);
        let images = vec![JPEG.to_vec()];
        let read = recognize_upright(&images, Setting::Auto, &|i| fake.recognize(i));
        let o = read.orientation(0);
        assert_eq!(o.turn, turn, "stored {stored}");
        assert_eq!(o.applied(), turn.orientation());
        assert_eq!(direction(&read.pages[0]), Some(0), "read upright");
        if turn == Turn::None {
            assert_eq!(o.action, Action::Upright);
            assert_eq!(fake.calls.get(), 1, "an upright page is read once");
            assert_eq!(read.bytes(0, JPEG), JPEG);
        } else {
            assert_eq!(o.action, Action::Turned);
            assert_eq!(fake.calls.get(), 2);
            assert_eq!(stored_orientation(read.bytes(0, JPEG)), turn.orientation());
        }
        assert!(!o.probed);
    }
}

#[test]
fn a_page_whose_file_is_tagged_is_turned_on_top_of_its_tag() {
    if !image_io() {
        return;
    }
    // Stored text runs down; the file's tag 3 shows it running up; the page
    // needs 90° more.
    let image = turned_copy(JPEG, Orientation::Down).unwrap();
    let fake = Fake::new(1, 50);
    let read = recognize_upright(std::slice::from_ref(&image), Setting::Auto, &|i| {
        fake.recognize(i)
    });
    let o = read.orientation(0);
    assert_eq!(o.stored, Orientation::Down);
    assert_eq!(o.turn, Turn::Cw90);
    assert_eq!(o.applied(), Orientation::Left);
    assert_eq!(stored_orientation(read.bytes(0, &image)), Orientation::Left);
    assert_eq!(direction(&read.pages[0]), Some(0));
}

#[test]
fn a_turn_that_does_not_read_upright_is_undone() {
    if !image_io() {
        return;
    }
    // The file reads as sideways text; turned as detected, it reads as text
    // running some other way (as when Vision read only a turned block).
    let calls = Cell::new(0);
    let odd = |images: &[Vec<u8>]| -> Vec<Result<Page, VisionError>> {
        calls.set(calls.get() + 1);
        images
            .iter()
            .map(|image| {
                let quarter = if stored_orientation(image).is_up() {
                    1
                } else {
                    2
                };
                Ok(page_of(vec![line_at(&chars(50), quarter, 0.0)]))
            })
            .collect()
    };
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Auto, &odd);
    let o = read.orientation(0);
    assert_eq!(o.action, Action::Unconfirmed);
    assert_eq!(o.turn, Turn::None);
    assert_eq!(o.detected.map(|d| d.turn), Some(Turn::Cw270));
    assert!(o.action.is_uncertain());
    assert_eq!(calls.get(), 2);
    // The first reading and the file's own bytes are kept.
    assert_eq!(direction(&read.pages[0]), Some(1));
    assert_eq!(read.bytes(0, JPEG), JPEG);
    assert!(
        o.to_string()
            .starts_with("left as scanned: turned as detected")
    );

    // A second reading that fails leaves the page as scanned too.
    let failing = |images: &[Vec<u8>]| -> Vec<Result<Page, VisionError>> {
        images
            .iter()
            .map(|image| {
                if stored_orientation(image).is_up() {
                    Ok(page_of(vec![line_at(&chars(50), 1, 0.0)]))
                } else {
                    Err(VisionError::Request("no".to_owned()))
                }
            })
            .collect()
    };
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Auto, &failing);
    assert_eq!(read.orientation(0).action, Action::Failed);
    assert_eq!(direction(&read.pages[0]), Some(1));
    assert_eq!(read.bytes(0, JPEG), JPEG);
}

#[test]
fn an_unclear_page_is_left_as_scanned() {
    if !image_io() {
        return;
    }
    let mixed = |images: &[Vec<u8>]| -> Vec<Result<Page, VisionError>> {
        images
            .iter()
            .map(|_| {
                Ok(page_of(vec![
                    line_at(&chars(50), 0, 0.0),
                    line_at(&chars(50), 1, 0.0),
                ]))
            })
            .collect()
    };
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Auto, &mixed);
    let o = read.orientation(0);
    assert_eq!(o.action, Action::Unclear);
    assert_eq!(o.turn, Turn::None);
    assert!(o.action.is_uncertain());
    assert_eq!(read.bytes(0, JPEG), JPEG);
    assert!(o.to_string().contains("left as scanned"));
}

#[test]
fn a_page_with_little_text_is_looked_at_upside_down_once() {
    if !image_io() {
        return;
    }
    // Vision finds nothing on the upside-down page and reads it turned.
    let fake = Fake {
        blind_upside_down: true,
        ..Fake::new(2, 40)
    };
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Auto, &|i| fake.recognize(i));
    let o = read.orientation(0);
    assert!(o.probed);
    assert_eq!(o.action, Action::Turned);
    assert_eq!(o.turn, Turn::Cw180);
    assert_eq!(fake.calls.get(), 2, "the probe's reading is kept");
    assert_eq!(direction(&read.pages[0]), Some(0));
    assert_eq!(stored_orientation(read.bytes(0, JPEG)), Orientation::Down);

    // A page with little text the right way up: the probe reads it upside
    // down, so it stays.
    let fake = Fake::new(0, 10);
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Auto, &|i| fake.recognize(i));
    let o = read.orientation(0);
    assert!(o.probed);
    assert_eq!(o.turn, Turn::None);
    assert_eq!(o.action, Action::LittleText);
    assert_eq!(fake.calls.get(), 2);

    // A near-empty page: nothing either way.
    let fake = Fake::new(2, 0);
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Auto, &|i| fake.recognize(i));
    assert_eq!(read.orientation(0).action, Action::LittleText);
    assert_eq!(read.orientation(0).turn, Turn::None);
    assert_eq!(read.bytes(0, JPEG), JPEG);
}

#[test]
fn a_probe_or_turned_re_read_that_timed_out_fails_the_page_and_names_the_read() {
    if !image_io() {
        return;
    }
    let timed_out = || {
        Err(VisionError::TimedOut {
            limit: std::time::Duration::from_secs(130),
            read: crate::vision::ReadKind::Page,
        })
    };
    // Little text: the upside-down probe does not answer in time.
    let fake = Fake::new(0, 10);
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Auto, &|i| {
        if fake.calls.get() == 0 {
            fake.recognize(i)
        } else {
            fake.calls.set(fake.calls.get() + 1);
            i.iter().map(|_| timed_out()).collect()
        }
    });
    let e = read.pages[0].as_ref().unwrap_err();
    assert!(e.is_timeout());
    assert_eq!(
        e.to_string(),
        "Vision did not answer within 130 s (upside-down probe of the page; tried twice)"
    );
    // A turned page: its re-read does not answer in time.
    let fake = Fake::new(1, 200);
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Auto, &|i| {
        if fake.calls.get() == 0 {
            fake.recognize(i)
        } else {
            fake.calls.set(fake.calls.get() + 1);
            i.iter().map(|_| timed_out()).collect()
        }
    });
    let e = read.pages[0].as_ref().unwrap_err();
    assert_eq!(
        e.to_string(),
        "Vision did not answer within 130 s (re-read of the turned page; tried twice)"
    );
    assert_eq!(read.orientation(0).action, Action::Failed);
}

#[test]
fn a_forced_turn_never_replaces_a_first_read_that_timed_out() {
    if !image_io() {
        return;
    }
    let fake = Fake::new(0, 200);
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Force(Turn::Cw180), &|i| {
        if fake.calls.get() == 0 {
            fake.calls.set(1);
            i.iter()
                .map(|_| {
                    Err(VisionError::TimedOut {
                        limit: std::time::Duration::from_secs(130),
                        read: crate::vision::ReadKind::Page,
                    })
                })
                .collect()
        } else {
            fake.recognize(i)
        }
    });
    assert!(read.pages[0].as_ref().is_err_and(VisionError::is_timeout));
    assert_eq!(fake.calls.get(), 1, "no turned read was asked for");
}

#[test]
fn off_reads_once_and_force_turns_whatever_detection_says() {
    if !image_io() {
        return;
    }
    let fake = Fake::new(1, 50);
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Off, &|i| fake.recognize(i));
    assert_eq!(read.orientation(0).action, Action::Off);
    assert_eq!(read.orientation(0).detected, None);
    assert_eq!(fake.calls.get(), 1);
    assert_eq!(direction(&read.pages[0]), Some(1));

    let fake = Fake::new(0, 50);
    let read = recognize_upright(
        &[JPEG.to_vec(), JPEG.to_vec()],
        Setting::Force(Turn::Cw90),
        &|i| fake.recognize(i),
    );
    for page in 0..2 {
        let o = read.orientation(page);
        assert_eq!((o.action, o.turn), (Action::Forced, Turn::Cw90));
        assert_eq!(direction(&read.pages[page]), Some(1));
    }
    assert_eq!(fake.calls.get(), 2, "one more pass for all forced pages");

    // A forced turn whose second reading fails keeps the first reading.
    let failing = |images: &[Vec<u8>]| -> Vec<Result<Page, VisionError>> {
        images
            .iter()
            .map(|image| {
                if stored_orientation(image).is_up() {
                    Ok(page_of(vec![line_at(&chars(50), 0, 0.0)]))
                } else {
                    Err(VisionError::Request("no".to_owned()))
                }
            })
            .collect()
    };
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Force(Turn::Cw90), &failing);
    let o = read.orientation(0);
    assert_eq!((o.action, o.turn), (Action::Failed, Turn::None));
    assert_eq!(direction(&read.pages[0]), Some(0));
    assert_eq!(read.bytes(0, JPEG), JPEG);

    // A forced 0° leaves the page as scanned and is counted as off.
    let fake = Fake::new(1, 50);
    let read = recognize_upright(&[JPEG.to_vec()], Setting::Force(Turn::None), &|i| {
        fake.recognize(i)
    });
    let o = read.orientation(0);
    assert_eq!((o.action, o.turn), (Action::Forced, Turn::None));
    assert_eq!(fake.calls.get(), 1);
    assert!(o.to_string().starts_with("left as scanned (forced 0°)"));
    assert_eq!(Counts::of([&o]).off, 1);
    assert_eq!(Counts::of([&o]).turned, 0);
}

#[test]
fn the_counts_and_summaries_say_what_was_done() {
    let up = PageOrientation::default();
    let turned = PageOrientation {
        turn: Turn::Cw90,
        action: Action::Turned,
        detected: Some(Detection {
            turn: Turn::Cw90,
            confidence: 0.97,
            characters: 400,
            total: 412,
        }),
        ..PageOrientation::default()
    };
    let unclear = PageOrientation {
        action: Action::Unclear,
        stored: Orientation::Right,
        ..PageOrientation::default()
    };
    let counts = Counts::of([&up, &turned, &unclear]);
    assert_eq!(
        counts,
        Counts {
            upright: 1,
            turned: 1,
            uncertain: 1,
            off: 0,
            tagged: 1,
        }
    );
    assert_eq!(
        counts.to_string(),
        "orientation: 1 upright, 1 turned, 1 left as scanned (uncertain); 1 with a file orientation tag"
    );
    assert_eq!(
        turned.to_string(),
        "turned 90° clockwise; detected 90° turn, confidence 0.97, 400 characters"
    );
    assert!(unclear.to_string().ends_with("; file orientation tag 6"));
}

#[test]
fn plain_vision_results_leave_every_page_as_its_file_shows_it() {
    let read: Recognition = vec![Ok(page_of(Vec::new()))].into();
    assert_eq!(read.orientation(0), PageOrientation::default());
    assert_eq!(read.bytes(0, b"original"), b"original");
    assert_eq!(read.bytes(5, b"other"), b"other");
}
