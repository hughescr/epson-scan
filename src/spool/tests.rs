#![allow(clippy::assert_is_empty)]

use std::fs;
use std::io;
use std::path::PathBuf;

use chrono::{DateTime, FixedOffset, TimeZone};
use serde_json::Value;

use super::{JobParams, MANIFEST_NAME, Manifest, Phase, Spool, SpoolError};
use crate::esci2::session::ScanSink;
use crate::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};
use crate::pipeline::jpeg_is_complete;
use crate::testdir::{Scratch, mode};

fn started() -> DateTime<FixedOffset> {
    FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap()
}

fn params() -> JobParams {
    JobParams::from_para(&ParaParams::us_legal(
        300,
        ImageFormat::Jpeg { quality: 95 },
    ))
}

fn new_spool(scratch: &Scratch) -> Spool {
    Spool::create(&scratch.path("spool"), "job-1", started(), params()).expect("create")
}

fn job_dir(scratch: &Scratch) -> PathBuf {
    scratch.path("spool").join("job-1")
}

fn start() -> PageStart {
    PageStart {
        width: 850,
        padding: 10,
        height_estimate: 1550,
    }
}

fn end() -> PageEnd {
    PageEnd {
        width: 850,
        height: 1550,
    }
}

/// A complete JPEG-looking stream of `n` filler bytes between the markers.
fn jpeg(n: usize) -> Vec<u8> {
    let mut v = vec![0xFF, 0xD8];
    v.extend(std::iter::repeat_n(0x11, n));
    v.extend([0xFF, 0xD9]);
    v
}

/// One whole side through the sink, in chunks of `chunk` bytes.
fn write_side(spool: &mut Spool, side: Side, bytes: &[u8], chunk: usize) {
    spool.side_started(side, start()).unwrap();
    for part in bytes.chunks(chunk) {
        spool.data(side, part).unwrap();
    }
    spool.side_ended(side, end()).unwrap();
}

fn read_manifest(scratch: &Scratch) -> Manifest {
    let text = fs::read_to_string(job_dir(scratch).join(MANIFEST_NAME)).unwrap();
    Manifest::from_json(&text).unwrap()
}

// ---- creation and permissions -------------------------------------------------

#[test]
fn a_new_job_is_an_owner_only_directory_with_an_owner_only_manifest() {
    let scratch = Scratch::new("spool-create");
    let spool = new_spool(&scratch);
    assert_eq!(spool.dir(), job_dir(&scratch));
    assert_eq!(mode(&job_dir(&scratch)), 0o700);
    // The spool root is made owner-only too when this created it.
    assert_eq!(mode(&scratch.path("spool")), 0o700);
    let manifest = job_dir(&scratch).join(MANIFEST_NAME);
    assert_eq!(mode(&manifest), 0o600);
    assert_eq!(scratch.names_in(&job_dir(&scratch)), [MANIFEST_NAME]);
}

#[test]
fn a_missing_root_is_created_with_all_its_missing_parents_owner_only() {
    let scratch = Scratch::new("spool-parents");
    let root = scratch.path("a").join("b").join("spool");
    Spool::create(&root, "job-1", started(), params()).unwrap();
    for dir in [scratch.path("a"), scratch.path("a").join("b"), root] {
        assert_eq!(mode(&dir), 0o700, "{}", dir.display());
    }
}

#[test]
fn a_pre_existing_job_directory_is_refused_even_when_empty_and_left_alone() {
    let scratch = Scratch::new("spool-exists");
    fs::create_dir_all(job_dir(&scratch)).unwrap();
    let error = Spool::create(&scratch.path("spool"), "job-1", started(), params())
        .err()
        .expect("refused");
    assert!(matches!(error, SpoolError::Exists(_)), "{error:?}");
    assert!(
        scratch.names_in(&job_dir(&scratch)).is_empty(),
        "nothing was written into it"
    );
    // A directory with content, and a file or symlink of that name, too.
    let other = scratch.path("spool").join("job-2");
    fs::create_dir(&other).unwrap();
    fs::write(other.join("keep"), b"x").unwrap();
    assert!(matches!(
        Spool::create(&scratch.path("spool"), "job-2", started(), params()).err(),
        Some(SpoolError::Exists(_))
    ));
    assert_eq!(fs::read(other.join("keep")).unwrap(), b"x");
    std::os::unix::fs::symlink(scratch.path("spool"), scratch.path("spool").join("job-3")).unwrap();
    assert!(matches!(
        Spool::create(&scratch.path("spool"), "job-3", started(), params()).err(),
        Some(SpoolError::Exists(_))
    ));
}

#[test]
fn a_job_id_that_would_leave_the_root_is_refused() {
    let scratch = Scratch::new("spool-badid");
    for id in ["", ".", "..", "a/b", "../x", "a\0b"] {
        assert!(
            Spool::create(&scratch.path("spool"), id, started(), params()).is_err(),
            "{id:?}"
        );
    }
}

// ---- streaming, temp then rename ------------------------------------------------

#[test]
fn a_side_is_written_to_a_part_file_and_renamed_when_it_ends() {
    let scratch = Scratch::new("spool-rename");
    let mut spool = new_spool(&scratch);
    let dir = job_dir(&scratch);
    let bytes = jpeg(1000);

    spool.side_started(Side::A, start()).unwrap();
    assert_eq!(
        scratch.names_in(&dir),
        [MANIFEST_NAME, "side-0001.jpg.part"],
        "while open there is a temporary name only"
    );
    assert_eq!(mode(&dir.join("side-0001.jpg.part")), 0o600);
    spool.data(Side::A, &bytes[..500]).unwrap();
    spool.data(Side::A, &bytes[500..]).unwrap();
    assert!(!dir.join("side-0001.jpg").exists());
    spool.side_ended(Side::A, end()).unwrap();

    assert_eq!(
        scratch.names_in(&dir),
        [MANIFEST_NAME, "side-0001.jpg"],
        "renamed, no temporary left"
    );
    assert_eq!(fs::read(dir.join("side-0001.jpg")).unwrap(), bytes);
    assert_eq!(mode(&dir.join("side-0001.jpg")), 0o600);
    assert!(jpeg_is_complete(
        &fs::read(dir.join("side-0001.jpg")).unwrap()
    ));
}

#[test]
fn data_reaches_the_disk_as_it_arrives_so_no_side_is_held_in_memory() {
    // Observable form of "memory per side is bounded": after every chunk the
    // file holds exactly the bytes delivered so far, so the sink has nothing
    // buffered. 200 chunks of 64 KiB, 12.5 MiB, a side far larger than any
    // state the sink keeps.
    let scratch = Scratch::new("spool-stream");
    let mut spool = new_spool(&scratch);
    let part = job_dir(&scratch).join("side-0001.jpg.part");
    spool.side_started(Side::A, start()).unwrap();
    let mut first = vec![0x22; 64 * 1024];
    first[0] = 0xFF;
    first[1] = 0xD8;
    let mut sent = 0u64;
    for i in 0..200 {
        let chunk: &[u8] = if i == 0 { &first } else { &first[2..] };
        spool.data(Side::A, chunk).unwrap();
        sent += chunk.len() as u64;
        assert_eq!(fs::metadata(&part).unwrap().len(), sent, "chunk {i}");
    }
    spool.data(Side::A, &[0xFF, 0xD9]).unwrap();
    spool.side_ended(Side::A, end()).unwrap();
    let manifest = read_manifest(&scratch);
    assert_eq!(manifest.sides[0].bytes, sent + 2);
    assert!(manifest.sides[0].complete);
}

#[test]
fn chunk_boundaries_do_not_matter() {
    for chunk in [1, 2, 3, 7, 1000] {
        let scratch = Scratch::new("spool-chunks");
        let mut spool = new_spool(&scratch);
        let bytes = jpeg(500);
        write_side(&mut spool, Side::A, &bytes, chunk);
        let record = spool.completed().next().unwrap().clone();
        assert_eq!(spool.read_side(&record).unwrap(), bytes, "chunk {chunk}");
    }
}

#[test]
fn two_sides_open_at_once_are_kept_apart() {
    let scratch = Scratch::new("spool-two");
    let mut spool = new_spool(&scratch);
    let (a, b) = (jpeg(100), jpeg(200));
    spool.side_started(Side::A, start()).unwrap();
    spool.side_started(Side::B, start()).unwrap();
    spool.data(Side::A, &a[..50]).unwrap();
    spool.data(Side::B, &b[..50]).unwrap();
    spool.data(Side::B, &b[50..]).unwrap();
    spool.data(Side::A, &a[50..]).unwrap();
    spool.side_ended(Side::B, end()).unwrap();
    spool.side_ended(Side::A, end()).unwrap();
    let dir = job_dir(&scratch);
    // Indices follow the order the pages started.
    assert_eq!(fs::read(dir.join("side-0001.jpg")).unwrap(), a);
    assert_eq!(fs::read(dir.join("side-0002.jpg")).unwrap(), b);
}

// ---- the manifest -------------------------------------------------------------------

#[test]
fn the_manifest_records_job_parameters_and_every_side() {
    let scratch = Scratch::new("spool-manifest");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(10), 100);
    write_side(&mut spool, Side::B, &jpeg(20), 100);
    write_side(&mut spool, Side::A, &jpeg(30), 100);
    write_side(&mut spool, Side::B, &jpeg(40), 100);

    let text = fs::read_to_string(job_dir(&scratch).join(MANIFEST_NAME)).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["version"], 1);
    assert_eq!(json["job_id"], "job-1");
    assert_eq!(json["started"], "2026-12-06T14:30:12-08:00");
    assert_eq!(json["phase"], "scanning");
    assert_eq!(json["params"]["dpi"], 300);
    assert_eq!(json["params"]["jpeg_quality"], 95);
    assert_eq!(json["params"]["duplex"], true);
    assert_eq!(json["params"]["color"], "24-bit");
    assert_eq!(json["params"]["block_size"], 1_048_576);
    assert_eq!(json["params"]["area"]["width"], 2550);
    assert_eq!(json["params"]["area"]["height"], 4200);
    let sides = json["sides"].as_array().unwrap();
    assert_eq!(sides.len(), 4);
    let expect = [
        (1, 1, "front", 14),
        (2, 1, "back", 24),
        (3, 2, "front", 34),
        (4, 2, "back", 44),
    ];
    for (side, (index, sheet, face, bytes)) in sides.iter().zip(expect) {
        assert_eq!(side["index"], index);
        assert_eq!(side["sheet"], sheet);
        assert_eq!(side["face"], face);
        assert_eq!(side["file"], format!("side-{index:04}.jpg"));
        assert_eq!(side["bytes"], bytes);
        assert_eq!(side["complete"], true);
        assert_eq!(side["blank"], false);
    }
    // Round trip through the parser.
    assert_eq!(&Manifest::from_json(&text).unwrap(), spool.manifest());
}

#[test]
fn a_job_that_starts_on_a_back_side_is_still_sheet_one() {
    let scratch = Scratch::new("spool-sheets");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::B, &jpeg(5), 100);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    write_side(&mut spool, Side::B, &jpeg(5), 100);
    let sheets: Vec<u32> = spool.manifest().sides.iter().map(|s| s.sheet).collect();
    assert_eq!(sheets, [1, 2, 2]);
}

#[test]
fn phase_failure_blank_flags_and_published_path_are_persisted() {
    let scratch = Scratch::new("spool-state");
    let mut spool = new_spool(&scratch);
    for _ in 0..3 {
        write_side(&mut spool, Side::A, &jpeg(5), 100);
    }
    spool
        .set_phase(Phase::Failed, Some("paper jam".to_owned()))
        .unwrap();
    spool.mark_blank(&[2]).unwrap();
    spool.set_published(&scratch.path("out.pdf")).unwrap();
    let manifest = read_manifest(&scratch);
    assert_eq!(manifest.phase, Phase::Failed);
    assert_eq!(manifest.failure.as_deref(), Some("paper jam"));
    assert_eq!(
        manifest.published.as_deref(),
        Some(scratch.path("out.pdf").to_str().unwrap())
    );
    let blank: Vec<bool> = manifest.sides.iter().map(|s| s.blank).collect();
    assert_eq!(blank, [false, true, false]);
    assert_eq!(mode(&job_dir(&scratch).join(MANIFEST_NAME)), 0o600);
    // No temporary manifest is left behind by the atomic rewrites.
    assert_eq!(
        scratch.names_in(&job_dir(&scratch)),
        [
            MANIFEST_NAME,
            "side-0001.jpg",
            "side-0002.jpg",
            "side-0003.jpg"
        ]
    );
}

#[test]
fn a_manifest_of_another_version_or_with_junk_is_refused() {
    for text in [
        "",
        "not json",
        "[]",
        r#"{"version": 2}"#,
        r#"{"version": 1}"#,
    ] {
        assert!(
            matches!(Manifest::from_json(text), Err(SpoolError::Manifest(_))),
            "{text:?}"
        );
    }
}

#[test]
fn the_manifest_holds_no_page_content_only_counts_and_kinds() {
    let scratch = Scratch::new("spool-private");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    let text = fs::read_to_string(job_dir(&scratch).join(MANIFEST_NAME)).unwrap();
    let keys: Vec<String> = serde_json::from_str::<Value>(&text)
        .unwrap()
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    for key in &keys {
        assert!(
            [
                "version",
                "job_id",
                "started",
                "params",
                "phase",
                "failure",
                "published",
                "sides"
            ]
            .contains(&key.as_str()),
            "unexpected key {key}"
        );
    }
}

// ---- failures ---------------------------------------------------------------------------

#[test]
fn a_failure_mid_side_leaves_no_file_that_looks_complete() {
    let scratch = Scratch::new("spool-midside");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(100), 1000);
    spool.side_started(Side::B, start()).unwrap();
    spool.data(Side::B, &jpeg(100)[..60]).unwrap();
    spool.abort_open_sides();

    let dir = job_dir(&scratch);
    assert_eq!(
        scratch.names_in(&dir),
        [MANIFEST_NAME, "side-0001.jpg"],
        "the half side's temporary file is gone and nothing carries its name"
    );
    let manifest = read_manifest(&scratch);
    assert_eq!(manifest.sides.len(), 2);
    assert!(manifest.sides[0].complete);
    assert!(!manifest.sides[1].complete);
    assert_eq!(manifest.sides[1].bytes, 60);
    assert_eq!(spool.completed().count(), 1);
}

#[test]
fn dropping_the_spool_mid_side_also_removes_the_temporary_file() {
    let scratch = Scratch::new("spool-drop");
    {
        let mut spool = new_spool(&scratch);
        spool.side_started(Side::A, start()).unwrap();
        spool.data(Side::A, &jpeg(100)[..60]).unwrap();
    }
    assert_eq!(scratch.names_in(&job_dir(&scratch)), [MANIFEST_NAME]);
}

#[test]
fn data_that_does_not_start_like_a_jpeg_is_refused() {
    let scratch = Scratch::new("spool-nojpeg");
    let mut spool = new_spool(&scratch);
    spool.side_started(Side::A, start()).unwrap();
    let error = spool.data(Side::A, b"GIF89a....").unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    // The marker may be split across chunks.
    let mut spool2 = new_spool_named(&scratch, "job-2");
    spool2.side_started(Side::A, start()).unwrap();
    spool2.data(Side::A, &[0xFF]).unwrap();
    assert_eq!(
        spool2.data(Side::A, &[0xD9]).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

fn new_spool_named(scratch: &Scratch, id: &str) -> Spool {
    Spool::create(&scratch.path("spool"), id, started(), params()).unwrap()
}

#[test]
fn a_side_that_ends_without_the_end_marker_is_not_published_as_complete() {
    let scratch = Scratch::new("spool-cutoff");
    let mut spool = new_spool(&scratch);
    spool.side_started(Side::A, start()).unwrap();
    spool.data(Side::A, &jpeg(100)[..50]).unwrap();
    let error = spool.side_ended(Side::A, end()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    spool.abort_open_sides();
    assert_eq!(scratch.names_in(&job_dir(&scratch)), [MANIFEST_NAME]);
    assert_eq!(spool.completed().count(), 0);
}

#[test]
fn an_empty_side_is_refused() {
    let scratch = Scratch::new("spool-empty");
    let mut spool = new_spool(&scratch);
    spool.side_started(Side::A, start()).unwrap();
    assert!(spool.side_ended(Side::A, end()).is_err());
}

#[test]
fn zero_padding_after_the_end_marker_is_still_a_complete_jpeg() {
    let scratch = Scratch::new("spool-pad");
    let mut spool = new_spool(&scratch);
    let mut bytes = jpeg(50);
    bytes.extend([0, 0, 0, 0]);
    write_side(&mut spool, Side::A, &bytes, 7);
    assert_eq!(spool.completed().count(), 1);
}

#[test]
fn sink_calls_out_of_order_are_errors_not_panics() {
    let scratch = Scratch::new("spool-order");
    let mut spool = new_spool(&scratch);
    assert!(spool.data(Side::A, &jpeg(5)).is_err(), "data before start");
    assert!(
        spool.side_ended(Side::A, end()).is_err(),
        "end before start"
    );
    spool.side_started(Side::A, start()).unwrap();
    assert!(
        spool.side_started(Side::A, start()).is_err(),
        "second start on an open side"
    );
}

#[test]
fn the_completeness_check_agrees_with_the_pipelines_on_random_streams() {
    // The sink checks the end marker while streaming; the pipeline checks the
    // whole buffer. They must give the same answer for any stream and any
    // chunking.
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next = move |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let scratch = Scratch::new("spool-prop");
    let mut spool = new_spool(&scratch);
    for round in 0..300 {
        let len = usize::try_from(next(12)).unwrap();
        let mut bytes = vec![0xFF, 0xD8];
        for _ in 0..len {
            // Few distinct values so FF, D9 and 00 are common.
            bytes.push([0x00, 0xFF, 0xD9, 0x11][usize::try_from(next(4)).unwrap()]);
        }
        let expect = jpeg_is_complete(&bytes);
        spool.side_started(Side::A, start()).unwrap();
        let mut at = 0;
        while at < bytes.len() {
            let take = 1 + usize::try_from(next(3)).unwrap();
            let to = (at + take).min(bytes.len());
            spool.data(Side::A, &bytes[at..to]).unwrap();
            at = to;
        }
        let ended = spool.side_ended(Side::A, end());
        assert_eq!(ended.is_ok(), expect, "round {round}: {bytes:02x?}");
        spool.abort_open_sides();
    }
}

// ---- reading back and removing -------------------------------------------------------------

#[test]
fn removing_the_spool_deletes_the_job_directory_only() {
    let scratch = Scratch::new("spool-remove");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    let sibling = scratch.path("spool").join("job-2");
    fs::create_dir(&sibling).unwrap();
    spool.remove().unwrap();
    assert!(!job_dir(&scratch).exists());
    assert!(sibling.exists());
    assert!(scratch.path("spool").exists());
}

#[test]
fn job_params_come_from_the_para_request() {
    let p = JobParams::from_para(&ParaParams::us_legal(
        600,
        ImageFormat::Jpeg { quality: 80 },
    ));
    assert_eq!(p.dpi, 600);
    assert_eq!(p.jpeg_quality, Some(80));
    assert_eq!(p.block_size, 1_048_576);
    assert_eq!(p.area, [0, 0, 5100, 8400]);
    let raw = JobParams::from_para(&ParaParams::us_legal(300, ImageFormat::Raw));
    assert_eq!(raw.jpeg_quality, None);
}

// ---- opening a job an earlier run left behind (start-up recovery) -----------------------------

#[test]
fn a_job_directory_can_be_opened_again_with_its_manifest_and_sides() {
    let scratch = Scratch::new("spool-open");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(40), 7);
    write_side(&mut spool, Side::B, &jpeg(10), 7);
    spool
        .set_phase(Phase::Failed, Some("stalled".to_owned()))
        .unwrap();
    let before = spool.manifest().clone();
    drop(spool);

    let reopened = Spool::open(&job_dir(&scratch)).unwrap();
    assert_eq!(reopened.manifest(), &before);
    assert_eq!(reopened.dir(), job_dir(&scratch));
    let sides: Vec<_> = reopened.completed().collect();
    assert_eq!(sides.len(), 2);
    assert_eq!(reopened.read_side(sides[0]).unwrap(), jpeg(40));
    // It is a spool like any other: it can be finished and removed.
    reopened.remove().unwrap();
    assert!(!job_dir(&scratch).exists());
}

#[test]
fn a_job_directory_in_use_cannot_be_opened_until_its_spool_is_dropped() {
    let scratch = Scratch::new("spool-lock");
    let spool = new_spool(&scratch);
    let err = Spool::open(&job_dir(&scratch)).err().expect("locked");
    assert!(
        matches!(&err, SpoolError::Locked(p) if *p == job_dir(&scratch)),
        "{err}"
    );
    // A second open is locked out too, and neither touched the manifest.
    let again = Spool::open(&job_dir(&scratch)).err().expect("still locked");
    assert!(matches!(again, SpoolError::Locked(_)));
    drop(spool);
    let first = Spool::open(&job_dir(&scratch)).unwrap();
    // While this one is open, others are locked out.
    assert!(matches!(
        Spool::open(&job_dir(&scratch)).err().expect("locked"),
        SpoolError::Locked(_)
    ));
    drop(first);
    assert!(Spool::open(&job_dir(&scratch)).is_ok());
}

#[test]
fn a_missing_or_unreadable_manifest_is_a_manifest_error_and_changes_nothing() {
    let scratch = Scratch::new("spool-open-bad");
    let dir = scratch.path("spool").join("job-x");
    fs::create_dir_all(&dir).unwrap();
    assert!(matches!(
        Spool::open(&dir).err().expect("no manifest"),
        SpoolError::Manifest(_) | SpoolError::Io { .. }
    ));
    for text in ["", "{", "[1,2]", "{\"version\":1}", "{\"version\":2}"] {
        fs::write(dir.join(MANIFEST_NAME), text).unwrap();
        assert!(
            matches!(
                Spool::open(&dir).err().expect("bad manifest"),
                SpoolError::Manifest(_)
            ),
            "{text:?}"
        );
        assert_eq!(fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap(), text);
    }
    assert!(Spool::open(&scratch.path("nope")).is_err());
}

#[test]
fn opening_deletes_a_leftover_part_file_and_keeps_the_side_incomplete() {
    let scratch = Scratch::new("spool-open-part");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(40), 10);
    spool.side_started(Side::B, start()).unwrap();
    spool.data(Side::B, &jpeg(40)[..20]).unwrap();
    spool.abort_open_sides();
    drop(spool);
    // As a crash leaves it: the part file is still there.
    fs::write(
        job_dir(&scratch).join("side-0002.jpg.part"),
        [0xFF, 0xD8, 1, 2],
    )
    .unwrap();
    let reopened = Spool::open(&job_dir(&scratch)).unwrap();
    assert_eq!(reopened.completed().count(), 1);
    assert!(!job_dir(&scratch).join("side-0002.jpg.part").exists());
    assert!(!reopened.manifest().sides[1].complete);
}

#[test]
fn opening_promotes_a_whole_side_the_manifest_did_not_record() {
    let scratch = Scratch::new("spool-open-promote");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(40), 10);
    write_side(&mut spool, Side::B, &jpeg(30), 10);
    let mut manifest = spool.manifest().clone();
    drop(spool);
    // The crash came between the rename and the manifest write.
    manifest.sides[1].complete = false;
    manifest.sides[1].bytes = 5;
    fs::write(job_dir(&scratch).join(MANIFEST_NAME), manifest.to_json()).unwrap();

    let reopened = Spool::open(&job_dir(&scratch)).unwrap();
    assert_eq!(reopened.completed().count(), 2);
    assert_eq!(reopened.manifest().sides[1].bytes, jpeg(30).len() as u64);
    // And it was written down.
    assert!(read_manifest(&scratch).sides[1].complete);
}

#[test]
fn opening_does_not_promote_a_truncated_file_under_a_final_name() {
    let scratch = Scratch::new("spool-open-truncated");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(40), 10);
    let mut manifest = spool.manifest().clone();
    drop(spool);
    manifest.sides[0].complete = false;
    fs::write(job_dir(&scratch).join(MANIFEST_NAME), manifest.to_json()).unwrap();
    // The file under the final name is cut off (no end marker).
    fs::write(
        job_dir(&scratch).join("side-0001.jpg"),
        [0xFF, 0xD8, 1, 2, 3],
    )
    .unwrap();
    let reopened = Spool::open(&job_dir(&scratch)).unwrap();
    assert_eq!(reopened.completed().count(), 0);
}

#[test]
fn a_new_spool_is_locked_from_the_start() {
    let scratch = Scratch::new("spool-lock-create");
    let spool = new_spool(&scratch);
    assert!(matches!(
        Spool::open(spool.dir()).err().expect("locked"),
        SpoolError::Locked(_)
    ));
}
