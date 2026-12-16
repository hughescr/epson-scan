//! The scan flow against scripted scanners: each way a job can end, the
//! files it leaves, and that the scanner is always released.
#![allow(clippy::assert_is_empty)]

use std::io;
use std::time::Duration;

use super::{
    ADF_DPIS, Acquired, DEFAULT_IDLE_POLL_MS, IDLE_POLL_MS, JPEG_QUALITIES, JPEG_QUALITY,
    PAPER_END_DETECTION, RequestExtras, acquire, parse_adf_flag, parse_adf_flags, parse_para_extra,
    scan_limits_for, scan_params, scan_params_extra, scan_params_with, scan_rows,
};
use crate::esci2::session::ScanLimits;
use crate::esci2::testutil::{
    Fake, Handle, ScanScript, Step, assert_released, can_steps, fin_steps, head64, lock_refused,
    open_steps, reply, scan_prefix, sent, stat_paper_empty,
};
use crate::esci2::token::{DeviceError, ImageFormat, ParaParams, Side, build_para};
use crate::geometry::StandardSize;
use crate::scan::job::PageGeometry;
use crate::scan::outcome::{Failure, Link, ScanEnd, ScannerStatus};
use crate::spool::{JobParams, MANIFEST_NAME, Phase, Spool};
use crate::testdir::Scratch;
use crate::trigger::Feeder;
use chrono::{FixedOffset, TimeZone};

/// A complete JPEG-looking stream of `n` filler bytes between the markers.
fn jpeg(n: usize, fill: u8) -> Vec<u8> {
    let mut v = vec![0xFF, 0xD8];
    v.extend(std::iter::repeat_n(fill, n));
    v.extend([0xFF, 0xD9]);
    v
}

struct Run {
    scratch: Scratch,
    spool: Spool,
    handle: Handle,
    done: Acquired,
    idles: usize,
}

fn new_spool(scratch: &Scratch) -> Spool {
    let started = FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap();
    Spool::create(
        &scratch.path("spool"),
        "job-1",
        started,
        JobParams::from_para(&scan_params(300)),
        crate::spool::test_info(&scratch.path("out")),
        crate::spool::test_limits(),
    )
    .unwrap()
}

fn run_with(script: Vec<Step>, limits: ScanLimits) -> Run {
    let scratch = Scratch::new("acquire");
    let mut spool = new_spool(&scratch);
    let (fake, handle) = Fake::new(script);
    let mut idles = 0;
    let done = acquire(fake, &mut spool, &scan_params(300), limits, || idles += 1);
    Run {
        scratch,
        spool,
        handle,
        done,
        idles,
    }
}

fn run(script: Vec<Step>) -> Run {
    run_with(script, ScanLimits::default())
}

impl Run {
    fn files(&self) -> Vec<String> {
        self.scratch.names_in(self.spool.dir())
    }

    fn completed_bytes(&self) -> Vec<Vec<u8>> {
        self.spool
            .completed()
            .map(|s| self.spool.read_side(s).unwrap())
            .collect()
    }

    fn failure(&self) -> &Failure {
        match &self.done.end {
            ScanEnd::Failed(f) => f,
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    /// The manifest on disk says what the in-memory one does.
    fn manifest_phase(&self) -> (Phase, Option<String>) {
        let text = std::fs::read_to_string(self.spool.dir().join(MANIFEST_NAME)).unwrap();
        let m = crate::spool::Manifest::from_json(&text).unwrap();
        (m.phase, m.failure)
    }
}

const UP_EMPTY: ScannerStatus = ScannerStatus {
    link: Link::Up,
    feeder: Some(Feeder::Empty),
};
const UP_UNKNOWN: ScannerStatus = ScannerStatus {
    link: Link::Up,
    feeder: None,
};

fn jam() -> DeviceError {
    DeviceError {
        part: *b"ADF ",
        reason: *b"PJ  ",
    }
}

// ---- the parameters ----------------------------------------------------------------------

#[test]
fn the_scan_parameters_are_the_designs() {
    let para = scan_params(300);
    assert_eq!(para.dpi, 300);
    assert_eq!(
        para.format,
        ImageFormat::Jpeg {
            quality: JPEG_QUALITY
        }
    );
    assert_eq!(JPEG_QUALITY, 50);
    // DESIGN.md step 6, byte for byte, by default (`page_geometry` `mac`,
    // Letter): duplex feeder without the scanner's skew correction or crop,
    // 24-bit colour, scanner JPEG at the quality, resolution for both axes,
    // 1 MiB blocks, 8.5 x 11 in at 300 dpi (2550 x 3300 pixels).
    assert_eq!(
        String::from_utf8(build_para(&para).unwrap()).unwrap(),
        "#ADFDPLX#COLC024#FMTJPG #JPGd050#RSMd300#RSSd300#BSZi1048576\
         #ACQi0000000i0000000i0002550i0003300"
    );
    // The scanner's own geometry is the prototype's request.
    assert_eq!(
        scan_params_with(300, PageGeometry::Scanner, StandardSize::Letter, 95),
        ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 })
    );
}

#[test]
fn the_default_request_of_each_page_geometry_is_pinned_at_quality_50() {
    // Quality 50 is the default in every mode: the request each mode sends
    // with nothing configured but the mode (Letter, 300 dpi), byte for byte.
    assert_eq!(JPEG_QUALITY, 50);
    for (geometry, request) in [
        (
            PageGeometry::Mac,
            "#ADFDPLX#COLC024#FMTJPG #JPGd050#RSMd300#RSSd300#BSZi1048576\
             #ACQi0000000i0000000i0002550i0003300",
        ),
        (
            PageGeometry::None,
            "#ADFDPLX#COLC024#FMTJPG #JPGd050#RSMd300#RSSd300#BSZi1048576\
             #ACQi0000000i0000000i0002550i0003300",
        ),
        (
            PageGeometry::Scanner,
            "#ADFDPLXSKEWCRP #COLC024#FMTJPG #JPGd050#RSMd300#RSSd300#BSZi1048576\
             #ACQi0000000i0000000i0002550i0004200",
        ),
    ] {
        let para = scan_params_with(300, geometry, StandardSize::Letter, JPEG_QUALITY);
        assert_eq!(
            String::from_utf8(build_para(&para).unwrap()).unwrap(),
            request,
            "{geometry:?}"
        );
        assert_eq!(
            JobParams::from_para(&para).jpeg_quality,
            Some(50),
            "{geometry:?}"
        );
    }
    // The scanner's own geometry at the default quality is the prototype's
    // request but for the quality.
    assert_eq!(
        scan_params_with(
            300,
            PageGeometry::Scanner,
            StandardSize::Letter,
            JPEG_QUALITY
        ),
        ParaParams::us_legal(
            300,
            ImageFormat::Jpeg {
                quality: JPEG_QUALITY
            }
        )
    );
}

#[test]
fn the_page_geometry_sets_the_correction_flags_and_the_paper_size_the_length() {
    assert_eq!(PageGeometry::default(), PageGeometry::Mac);
    for (geometry, paper, head, height) in [
        (
            PageGeometry::Scanner,
            StandardSize::Letter,
            "#ADFDPLXSKEWCRP #COLC024",
            4200,
        ),
        (
            PageGeometry::Scanner,
            StandardSize::A4,
            "#ADFDPLXSKEWCRP #COLC024",
            4200,
        ),
        (
            PageGeometry::Mac,
            StandardSize::Letter,
            "#ADFDPLX#COLC024",
            3300,
        ),
        (
            PageGeometry::Mac,
            StandardSize::Legal,
            "#ADFDPLX#COLC024",
            4200,
        ),
        (
            PageGeometry::Mac,
            StandardSize::A4,
            "#ADFDPLX#COLC024",
            3508,
        ),
        (
            PageGeometry::None,
            StandardSize::Letter,
            "#ADFDPLX#COLC024",
            3300,
        ),
        (
            PageGeometry::None,
            StandardSize::A4,
            "#ADFDPLX#COLC024",
            3508,
        ),
    ] {
        let para = scan_params_with(300, geometry, paper, JPEG_QUALITY);
        let scanner = geometry == PageGeometry::Scanner;
        assert_eq!((para.skew, para.crop), (scanner, scanner));
        assert_eq!(para.area.width, 2550);
        assert_eq!(para.area.height, height, "{geometry:?} {paper:?}");
        let text = String::from_utf8(build_para(&para).unwrap()).unwrap();
        assert!(text.starts_with(head), "{text}");
        assert!(
            text.ends_with(&format!("#ACQi0000000i0000000i0002550i{height:07}")),
            "{text}"
        );
    }
    // 11 in at 600 dpi is 6600 rows, 14 in at 200 dpi 2800.
    for (dpi, paper, height) in [
        (600, StandardSize::Letter, 6600),
        (200, StandardSize::Legal, 2800),
    ] {
        assert_eq!(
            scan_params_with(dpi, PageGeometry::Mac, paper, 95)
                .area
                .height,
            height,
            "{dpi} {paper:?}"
        );
    }
}

#[test]
fn the_scan_area_is_at_least_as_long_as_the_planned_page_at_every_resolution() {
    // A4 is 297 mm: 2338.6 rows at 200 dpi, 3507.9 at 300, 7015.7 at 600.
    // The area asks for the rows rounded up, which is the page the
    // geometry plans; Letter and Legal are whole rows.
    for (dpi, rows) in [(200, 2339), (300, 3508), (600, 7016)] {
        assert_eq!(scan_rows(dpi, PageGeometry::Mac, StandardSize::A4), rows);
        assert_eq!(
            scan_params_with(dpi, PageGeometry::Mac, StandardSize::A4, JPEG_QUALITY)
                .area
                .height,
            rows,
            "{dpi}"
        );
    }
    for dpi in ADF_DPIS {
        for paper in StandardSize::ALL {
            for geometry in [PageGeometry::Mac, PageGeometry::None] {
                let planned = paper.pixels(f64::from(dpi)).1;
                let asked = scan_params_with(dpi, geometry, paper, JPEG_QUALITY)
                    .area
                    .height;
                assert!(asked >= planned, "{dpi} {paper:?} {geometry:?}");
                assert!(asked <= planned + 1, "{dpi} {paper:?} {geometry:?}");
            }
            assert_eq!(
                scan_rows(dpi, PageGeometry::Scanner, paper),
                dpi * 14,
                "{dpi} {paper:?}"
            );
        }
        assert_eq!(
            scan_rows(dpi, PageGeometry::Mac, StandardSize::Letter),
            dpi * 11
        );
    }
}

#[test]
fn the_jpeg_quality_reaches_the_para_request_and_the_manifest_params() {
    assert_eq!(JPEG_QUALITIES, 1..=100);
    for quality in [1, 80, 100] {
        let para = scan_params_with(300, PageGeometry::Scanner, StandardSize::Letter, quality);
        assert_eq!(para.format, ImageFormat::Jpeg { quality });
        let text = String::from_utf8(build_para(&para).unwrap()).unwrap();
        assert!(
            text.contains(&format!("#FMTJPG #JPGd{quality:03}#RSMd300")),
            "{text}"
        );
        // The spool manifest records the quality the scanner was asked for.
        assert_eq!(
            JobParams::from_para(&para).jpeg_quality,
            Some(quality),
            "{quality}"
        );
    }
    // Nothing else about the request depends on it.
    let low = scan_params_with(300, PageGeometry::Scanner, StandardSize::Letter, 80);
    assert_eq!(low.area.height, 4200);
    assert_eq!((low.skew, low.crop), (true, true));
}

#[test]
fn the_default_request_extras_change_nothing() {
    for dpi in ADF_DPIS {
        for geometry in [PageGeometry::Mac, PageGeometry::Scanner, PageGeometry::None] {
            assert_eq!(
                scan_params_extra(
                    dpi,
                    geometry,
                    StandardSize::Letter,
                    JPEG_QUALITY,
                    &RequestExtras::default()
                ),
                scan_params_with(dpi, geometry, StandardSize::Letter, JPEG_QUALITY),
                "{dpi}"
            );
        }
        assert_eq!(
            scan_params_with(dpi, PageGeometry::Mac, StandardSize::Letter, JPEG_QUALITY),
            scan_params(dpi)
        );
    }
    assert_eq!(
        scan_limits_for(Duration::from_millis(50)),
        ScanLimits::default()
    );
}

#[test]
fn the_request_extras_can_ask_what_image_capture_asks() {
    // Image Capture's scan request (captured 2026-12-13), less its gamma
    // tables and colour matrix: quality 80, 11 in long, and
    // `#LAMOFF #eDCOFF #PAGd000` (Image Capture also asks for `SKEW`).
    let extras = RequestExtras {
        adf_flags: Vec::new(),
        para_extra: parse_para_extra("#LAMOFF #eDCOFF #PAGd000").unwrap(),
    };
    let para = scan_params_extra(300, PageGeometry::Mac, StandardSize::Letter, 80, &extras);
    assert_eq!(para.area.height, 3300);
    assert_eq!(
        String::from_utf8(build_para(&para).unwrap()).unwrap(),
        "#ADFDPLX#COLC024#FMTJPG #JPGd080#RSMd300#RSSd300#BSZi1048576\
         #ACQi0000000i0000000i0002550i0003300#LAMOFF #eDCOFF #PAGd000"
    );
    // The manifest records the shorter area.
    assert_eq!(JobParams::from_para(&para).area, [0, 0, 2550, 3300]);
    // Extra ADF codes follow the correction flags in the ADF run; the
    // scanner's paper-end detection only when it places the sheets itself.
    let flags = RequestExtras {
        adf_flags: parse_adf_flags(&["PEDT", "LDF "]).unwrap(),
        ..RequestExtras::default()
    };
    assert_eq!(PAPER_END_DETECTION, *b"PEDT");
    for (geometry, head) in [
        (PageGeometry::Scanner, "#ADFDPLXSKEWCRP PEDTLDF #COLC024"),
        (PageGeometry::Mac, "#ADFDPLXLDF #COLC024"),
        (PageGeometry::None, "#ADFDPLXLDF #COLC024"),
    ] {
        let para = scan_params_extra(300, geometry, StandardSize::Letter, 95, &flags);
        let text = String::from_utf8(build_para(&para).unwrap()).unwrap();
        assert!(text.starts_with(head), "{text}");
    }
}

#[test]
fn bad_adf_codes_and_extra_tokens_are_refused_with_a_reason() {
    assert_eq!(parse_adf_flag("PEDT"), Ok(*b"PEDT"));
    assert_eq!(parse_adf_flag("LDF "), Ok(*b"LDF "));
    assert!(
        parse_adf_flag("LDF")
            .unwrap_err()
            .contains("pad with spaces")
    );
    assert!(parse_adf_flag("SKEW").unwrap_err().contains("already set"));
    assert!(parse_adf_flag("PÉD").is_err());
    // A code whose first byte is a number or blob prefix would take in the
    // `#COLC024` that follows it.
    for bad in [
        "h008", "i000", "d000", "x000", "pedt", "P DT", "1SCN", "PE T",
    ] {
        assert!(parse_adf_flag(bad).is_err(), "{bad:?}");
        assert!(parse_adf_flags(&[bad]).is_err(), "{bad:?}");
    }
    for good in ["PEDT", "LDF ", "AB  ", "A1B2", "A   "] {
        assert_eq!(
            parse_adf_flag(good),
            Ok(good.as_bytes().try_into().unwrap())
        );
    }
    assert!(
        parse_adf_flags(&["PEDT", "PEDT"])
            .unwrap_err()
            .contains("twice")
    );
    assert!(
        parse_adf_flags(&["AAAA"; 9])
            .unwrap_err()
            .contains("more than 8")
    );
    assert_eq!(parse_adf_flags::<&str>(&[]), Ok(Vec::new()));
    assert_eq!(parse_para_extra(""), Ok(Vec::new()));
    assert!(
        parse_para_extra("#RSMd200")
            .unwrap_err()
            .contains("already sets")
    );
}

#[test]
fn the_idle_wait_sets_the_stall_limit_to_two_minutes_of_polls() {
    assert_eq!(IDLE_POLL_MS, 0..=1000);
    // By default the next poll goes at once.
    assert_eq!(DEFAULT_IDLE_POLL_MS, 0);
    for (ms, polls) in [
        (0, 12_000),
        (5, 12_000),
        (10, 12_000),
        (25, 4800),
        (50, 2400),
        (1000, 120),
    ] {
        let limits = scan_limits_for(Duration::from_millis(ms));
        assert_eq!(limits.max_idle_polls, polls, "{ms}");
        assert_eq!(limits.max_sides, ScanLimits::default().max_sides);
    }
}

#[test]
fn the_feeder_resolutions_are_the_scanners_adf_list() {
    assert_eq!(ADF_DPIS, [200, 300, 600]);
    let para = scan_params(600);
    assert_eq!(para.area.width, 5100);
    assert_eq!(para.area.height, 6600);
}

// ---- success ---------------------------------------------------------------------------------

#[test]
fn a_complete_two_sheet_duplex_job_is_spooled_in_order_and_the_scanner_released() {
    let sides = [
        jpeg(1000, 0x11),
        jpeg(2000, 0x22),
        jpeg(3000, 0x33),
        jpeg(4000, 0x44),
    ];
    let script = ScanScript::new()
        .sheet(&sides[0], &sides[1], 700)
        .sheet(&sides[2], &sides[3], 1500)
        .steps();
    let r = run(script);

    assert_eq!(r.done.end, ScanEnd::Complete);
    assert_eq!(r.done.scanner, UP_EMPTY);
    assert!(r.done.warnings.is_empty());
    assert_eq!(r.completed_bytes(), sides);
    assert_eq!(
        r.files(),
        [
            MANIFEST_NAME,
            "side-0001.jpg",
            "side-0002.jpg",
            "side-0003.jpg",
            "side-0004.jpg"
        ]
    );
    let manifest = r.spool.manifest();
    let faces: Vec<(usize, u32, Side)> = manifest
        .sides
        .iter()
        .map(|s| (s.index, s.sheet, s.face))
        .collect();
    assert_eq!(
        faces,
        [
            (1, 1, Side::A),
            (2, 1, Side::B),
            (3, 2, Side::A),
            (4, 2, Side::B)
        ]
    );
    assert!(manifest.sides.iter().all(|s| s.complete && !s.blank));
    assert_eq!(r.manifest_phase(), (Phase::Scanned, None));

    // The exchange: lock, FS X, one STAT, PARA, TRDT, IMG polls, FIN, unlock.
    // The scan session never asks `INFO`: the scanner's name is asked in a
    // separate session after this one (`scanner_name`), so the manifest
    // learns nothing here.
    let wire = sent(&r.handle);
    let para_len = build_para(&scan_params(300)).unwrap().len();
    assert_eq!(
        wire[..6],
        [
            "LOCK".to_owned(),
            "FS X".to_owned(),
            "STAT".to_owned(),
            "PARA".to_owned(),
            format!("PAYLOAD {para_len}"),
            "TRDT".to_owned()
        ]
    );
    assert_eq!(wire.iter().filter(|c| *c == "STAT").count(), 1, "{wire:?}");
    assert!(!wire.iter().any(|c| c == "INFO"), "{wire:?}");
    assert!(
        !r.handle.written().windows(4).any(|w| w == b"INFO"),
        "no INFO command was sent"
    );
    assert_eq!(manifest.scanner, None);
    assert_released(&r.handle);
    assert_eq!(r.handle.steps_left(), 0);
}

#[test]
fn the_para_payload_on_the_wire_is_the_codecs() {
    let script = ScanScript::new()
        .sheet(&jpeg(10, 1), &jpeg(10, 2), 100)
        .steps();
    let r = run(script);
    let payload = r
        .handle
        .requests()
        .iter()
        .filter(|(_, p)| p.len() > 8)
        .map(|(_, p)| p[8..].to_vec())
        .find(|body| body.starts_with(b"#ADF"))
        .expect("the PARA payload was sent");
    assert_eq!(payload, build_para(&scan_params(300)).unwrap());
}

#[test]
fn idle_polls_call_the_idle_hook_not_a_sleep() {
    let plain = ScanScript::new()
        .sheet(&jpeg(10, 1), &jpeg(10, 2), 100)
        .steps();
    let baseline = run(plain).idles;
    let script = ScanScript::new()
        .reply(b"", &[])
        .reply(b"", &[])
        .sheet(&jpeg(10, 1), &jpeg(10, 2), 100)
        .steps();
    let r = run(script);
    assert_eq!(r.done.end, ScanEnd::Complete);
    // The session also idles after a page end that carries no data while
    // sheets remain; the two empty polls are what is added.
    assert_eq!(r.idles, baseline + 2);
}

// ---- nothing scanned ---------------------------------------------------------------------

#[test]
fn an_empty_feeder_scans_nothing_and_releases_the_scanner() {
    let script = [open_steps(), stat_paper_empty(), fin_steps()].concat();
    let r = run(script);
    assert_eq!(r.done.end, ScanEnd::EmptyFeeder);
    assert_eq!(r.done.scanner, UP_EMPTY);
    assert_eq!(r.spool.completed().count(), 0);
    assert_eq!(r.files(), [MANIFEST_NAME]);
    let wire = sent(&r.handle);
    assert_eq!(wire, ["LOCK", "FS X", "STAT", "READ 12", "FIN", "UNLOCK"]);
    for forbidden in [&b"PARA"[..], b"TRDT", b"IMG "] {
        assert!(
            !r.handle.written().windows(4).any(|w| w == forbidden),
            "{} was sent",
            String::from_utf8_lossy(forbidden)
        );
    }
    assert_released(&r.handle);
    assert_eq!(r.handle.steps_left(), 0);
    assert_eq!(r.manifest_phase().0, Phase::Failed);
}

#[test]
fn a_paper_empty_error_after_pages_started_is_a_device_error_not_an_empty_feeder() {
    let script = ScanScript::new()
        .side(Side::A, &jpeg(100, 1), 1000)
        .reply(b"#typIMGB#errADF PE  ", &[])
        .then(fin_steps())
        .raw();
    let r = run(script);
    assert!(
        matches!(r.failure(), Failure::Device(e) if e.is_paper_empty()),
        "{:?}",
        r.done.end
    );
    assert_eq!(r.done.scanner.feeder, Some(Feeder::Empty));
    assert_eq!(r.done.scanner.link, Link::Up);
    assert_eq!(r.spool.completed().count(), 1);
}

#[test]
fn a_scanner_that_refuses_the_lock_is_busy_and_nothing_more_is_sent() {
    let r = run(vec![Step::Reply(lock_refused())]);
    assert_eq!(r.done.end, ScanEnd::Failed(Failure::Busy));
    assert_eq!(r.done.scanner, UP_UNKNOWN);
    assert_eq!(
        sent(&r.handle),
        ["LOCK"],
        "we hold nothing, so we release nothing"
    );
    assert_eq!(r.manifest_phase().0, Phase::Failed);
}

// ---- device error, cancel -------------------------------------------------------------------

#[test]
fn a_device_error_after_three_sides_keeps_them_and_drops_the_half_side() {
    let sides = [jpeg(1000, 1), jpeg(2000, 2), jpeg(3000, 3)];
    let half = jpeg(5000, 4);
    let script = ScanScript::new()
        .sheet(&sides[0], &sides[1], 500)
        .side(Side::A, &sides[2], 500)
        // The back of sheet 2: half its data, then the jam.
        .reply(b"#typIMGB#pstd850d010d155", &[&half[..2000]])
        .reply(b"#typIMGB#errADF PJ  ", &[])
        .then(fin_steps())
        .raw();
    let r = run(script);

    assert_eq!(r.done.end, ScanEnd::Failed(Failure::Device(jam())));
    assert_eq!(
        r.done.scanner, UP_UNKNOWN,
        "after a jam the feeder is unknown"
    );
    assert_eq!(r.completed_bytes(), sides);
    assert_eq!(
        r.files(),
        [
            MANIFEST_NAME,
            "side-0001.jpg",
            "side-0002.jpg",
            "side-0003.jpg"
        ],
        "nothing named for the fourth side"
    );
    let m = r.spool.manifest();
    assert_eq!(m.sides.len(), 4);
    assert!(!m.sides[3].complete);
    assert_eq!(m.sides[3].bytes, 2000);
    assert_eq!(
        r.manifest_phase(),
        (Phase::Failed, Some("device error ADF/PJ".to_owned()))
    );
    assert_released(&r.handle);
    assert_eq!(r.handle.steps_left(), 0);
}

#[test]
fn a_cancel_at_the_scanner_keeps_the_completed_sides() {
    let script = ScanScript::new()
        .sheet(&jpeg(100, 1), &jpeg(100, 2), 1000)
        .side(Side::A, &jpeg(100, 3), 1000)
        .reply(b"#atnCAN ", &[])
        .then(can_steps())
        .then(fin_steps())
        .raw();
    let r = run(script);
    assert_eq!(r.done.end, ScanEnd::Failed(Failure::Cancelled));
    assert_eq!(r.done.scanner, UP_UNKNOWN);
    assert_eq!(r.spool.completed().count(), 3);
    assert_eq!(
        r.manifest_phase(),
        (Phase::Failed, Some("cancelled".to_owned()))
    );
    assert!(r.done.warnings.is_empty());
    let wire = sent(&r.handle);
    assert_eq!(wire[wire.len() - 3..], ["CAN", "FIN", "UNLOCK"], "{wire:?}");
    assert_released(&r.handle);
    assert_eq!(r.handle.steps_left(), 0);
}

#[test]
fn a_cancel_whose_can_failed_is_one_warning_by_category_and_the_scanner_is_released() {
    let script = ScanScript::new()
        .sheet(&jpeg(100, 1), &jpeg(100, 2), 1000)
        .reply(b"#atnCAN ", &[])
        // The scanner refuses the CAN request.
        .then(vec![Step::Reply(reply(&head64(
            "CAN ",
            0,
            b"#errADF PJ  ",
        )))])
        .then(fin_steps())
        .raw();
    let r = run(script);
    assert_eq!(r.done.end, ScanEnd::Failed(Failure::Cancelled));
    assert_eq!(r.spool.completed().count(), 2);
    assert_eq!(
        r.done.warnings,
        ["the scanner's cancel request was not answered cleanly (device error ADF/PJ)"]
    );
    assert_released(&r.handle);
    assert_eq!(r.handle.steps_left(), 0);
}

// ---- stall, connection ---------------------------------------------------------------------

#[test]
fn a_stall_ends_the_job_with_what_was_scanned() {
    let mut script = ScanScript::new().side(Side::A, &jpeg(100, 1), 1000);
    for _ in 0..4 {
        script = script.reply(b"", &[]);
    }
    let script = script.then(fin_steps()).raw();
    let limits = ScanLimits {
        max_idle_polls: 3,
        ..ScanLimits::default()
    };
    let r = run_with(script, limits);
    assert_eq!(r.done.end, ScanEnd::Failed(Failure::Stalled));
    assert_eq!(r.done.scanner, UP_UNKNOWN);
    // One idle after the first side's page end (no data, sheets may remain),
    // then the three empty polls the limit allows.
    assert_eq!(r.idles, 1 + 3);
    assert_eq!(r.spool.completed().count(), 1);
    assert_released(&r.handle);
}

#[test]
fn a_connection_that_drops_in_the_middle_of_a_side_loses_only_that_side() {
    let first = jpeg(300, 1);
    let script = ScanScript::new()
        .side(Side::A, &first, 1000)
        // The next IMG head declares 10 bytes; 4 arrive, then the connection
        // closes.
        .reply(b"#typIMGB#pstd850d010d155", &[b"\xFF\xD8"])
        .then(vec![Step::Reply(reply(&head64("IMG ", 10, b"#typIMGB")))])
        .then(vec![Step::ReplyThenEof(reply(b"\xFF\xD8\x00\x00"))])
        .raw();
    let r = run(script);
    assert_eq!(
        r.done.end,
        ScanEnd::Failed(Failure::ConnectionLost(io::ErrorKind::UnexpectedEof))
    );
    assert_eq!(
        r.done.scanner,
        ScannerStatus {
            link: Link::Lost,
            feeder: None
        }
    );
    assert_eq!(r.completed_bytes(), [first]);
    assert_eq!(r.files(), [MANIFEST_NAME, "side-0001.jpg"]);
    // Where the connection still exists the release is attempted: FIN and
    // unlock were written, once each, as the last two requests.
    assert_released(&r.handle);
    assert_eq!(r.manifest_phase().0, Phase::Failed);
}

#[test]
fn a_scanner_that_goes_silent_is_a_lost_connection_after_the_read_timeout() {
    // Nothing scripted after the first side: the fake reports a timeout.
    let script = ScanScript::new().side(Side::A, &jpeg(100, 1), 1000).raw();
    let r = run(script);
    assert_eq!(
        r.done.end,
        ScanEnd::Failed(Failure::ConnectionLost(io::ErrorKind::TimedOut))
    );
    assert_eq!(r.done.scanner.link, Link::Lost);
    assert_eq!(r.spool.completed().count(), 1);
    assert_released(&r.handle);
}

#[test]
fn a_connection_that_dies_before_the_lock_reply_is_lost_and_still_cleans_up() {
    let r = run(vec![Step::ReplyThenEof(Vec::new())]);
    assert!(
        matches!(r.failure(), Failure::ConnectionLost(_)),
        "{:?}",
        r.done.end
    );
    assert_eq!(r.done.scanner.link, Link::Lost);
    // The lock request was written, so the session tried FIN and unlock.
    assert_released(&r.handle);
}

// ---- protocol, spool, limits ------------------------------------------------------------------

#[test]
fn image_data_outside_a_page_is_a_protocol_failure_and_the_scanner_is_released() {
    let script = ScanScript::new()
        .reply(b"#typIMGA", &[b"AA"])
        .then(fin_steps())
        .raw();
    let r = run(script);
    assert!(
        matches!(r.failure(), Failure::Protocol(_)),
        "{:?}",
        r.done.end
    );
    assert_eq!(r.done.scanner.link, Link::Up);
    assert_released(&r.handle);
}

#[test]
fn a_side_that_is_not_a_jpeg_stops_the_job_as_a_spool_failure() {
    let good = jpeg(100, 1);
    let script = ScanScript::new()
        .side(Side::A, &good, 1000)
        .side(Side::B, b"GIF89a-not-a-jpeg", 1000)
        .side(Side::A, &good, 1000)
        .then(fin_steps())
        .raw();
    let r = run(script);
    assert!(
        matches!(r.failure(), Failure::Spool(why) if why.contains("JPEG")),
        "{:?}",
        r.done.end
    );
    assert_eq!(r.done.scanner.link, Link::Up);
    assert_eq!(r.completed_bytes(), [good]);
    assert_eq!(r.files(), [MANIFEST_NAME, "side-0001.jpg"]);
    assert_released(&r.handle);
}

#[test]
fn a_page_that_ends_cut_off_is_not_kept_as_a_side() {
    let whole = jpeg(100, 1);
    let script = ScanScript::new()
        .side(Side::A, &whole[..50], 1000)
        .then(fin_steps())
        .raw();
    let r = run(script);
    assert!(matches!(r.failure(), Failure::Spool(_)), "{:?}", r.done.end);
    assert_eq!(r.spool.completed().count(), 0);
    assert_eq!(r.files(), [MANIFEST_NAME]);
    assert_released(&r.handle);
}

#[test]
fn a_job_that_starts_too_many_sides_is_stopped() {
    let sides = jpeg(10, 1);
    let script = ScanScript::new()
        .sheet(&sides, &sides, 100)
        .sheet(&sides, &sides, 100)
        .then(fin_steps())
        .raw();
    let limits = ScanLimits {
        max_sides: 3,
        ..ScanLimits::default()
    };
    let r = run_with(script, limits);
    assert!(
        matches!(r.failure(), Failure::Protocol(why) if why.contains('3')),
        "{:?}",
        r.done.end
    );
    assert_eq!(r.spool.completed().count(), 3);
    assert_released(&r.handle);
}

#[test]
fn a_full_disk_while_spooling_is_a_spool_failure_that_still_releases_the_scanner() {
    // Make the spool refuse writes: remove the directory under it.
    let scratch = Scratch::new("acquire-disk");
    let mut spool = new_spool(&scratch);
    std::fs::remove_dir_all(spool.dir()).unwrap();
    let script = ScanScript::new()
        .side(Side::A, &jpeg(10, 1), 100)
        .then(fin_steps())
        .raw();
    let (fake, handle) = Fake::new(script);
    let done = acquire(
        fake,
        &mut spool,
        &scan_params(300),
        ScanLimits::default(),
        || {},
    );
    assert!(
        matches!(done.end, ScanEnd::Failed(Failure::Spool(_))),
        "{:?}",
        done.end
    );
    assert_released(&handle);
}

// ---- never bypassed -------------------------------------------------------------------------------

#[test]
fn every_way_a_job_can_end_releases_the_scanner_exactly_once() {
    let ok = jpeg(10, 1);
    let scenarios: Vec<(&str, Vec<Step>)> = vec![
        ("complete", ScanScript::new().sheet(&ok, &ok, 100).steps()),
        (
            "empty feeder",
            [open_steps(), stat_paper_empty(), fin_steps()].concat(),
        ),
        (
            "device error",
            ScanScript::new()
                .reply(b"#errADF PJ  ", &[])
                .then(fin_steps())
                .raw(),
        ),
        (
            "cancel",
            ScanScript::new()
                .reply(b"#atnCAN ", &[])
                .then(can_steps())
                .then(fin_steps())
                .raw(),
        ),
        (
            "error in TRDT reply",
            [
                open_steps(),
                vec![Step::Reply(reply(&head64("STAT", 0, b"")))],
                vec![
                    Step::Reply(crate::esci2::testutil::empty_ack()),
                    Step::Reply(reply(&head64("PARA", 0, b"#parOK  "))),
                ],
                vec![Step::Reply(reply(&head64("TRDT", 0, b"#errADF PJ  ")))],
                fin_steps(),
            ]
            .concat(),
        ),
        (
            "garbage after the prefix",
            [
                scan_prefix(),
                vec![Step::Reply(vec![0xde, 0xad, 0xbe, 0xef])],
                fin_steps(),
            ]
            .concat(),
        ),
    ];
    for (name, script) in scenarios {
        let r = run(script);
        let wire = sent(&r.handle);
        assert_eq!(
            wire.last().map(String::as_str),
            Some("UNLOCK"),
            "{name}: {wire:?}"
        );
        assert_released(&r.handle);
    }
}
