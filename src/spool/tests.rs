#![allow(clippy::assert_is_empty)]

use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::{DateTime, FixedOffset, TimeZone};
use serde_json::Value;

use super::{
    Cleanup, JobInfo, JobParams, JobState, LimitError, MANIFEST_NAME, MAX_HEADER_JSON_BYTES,
    MAX_MANIFEST_BYTES, MAX_PIXELS, MAX_SIDE_INDEX, MAX_SIDE_JSON_BYTES, MAX_SIDE_PIXELS, Manifest,
    NameSource, Origin, Phase, PublishIntent, RecordedName, SheetPairs, SideRecord, Spool,
    SpoolError, SpoolLimits, check_frame, sheet_pairs,
};
use crate::esci2::session::ScanSink;
use crate::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};
use crate::geometry::StandardSize;
use crate::pipeline::jpeg_is_complete;
use crate::publish::fault::{self, Point};
use crate::scan::job::{OnFailure, PageGeometry};
use crate::testdir::{Scratch, frame_jpeg, mode};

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

pub(crate) fn info(out_dir: &Path) -> JobInfo {
    JobInfo {
        origin: Origin::Daemon,
        out_dir: out_dir.to_path_buf(),
        name: None,
        on_failure: OnFailure::PublishPartial,
        keep_spool: false,
    }
}

fn create(scratch: &Scratch, id: &str, limits: SpoolLimits) -> Result<Spool, SpoolError> {
    Spool::create(
        &scratch.path("spool"),
        id,
        started(),
        params(),
        info(&scratch.path("out")),
        limits,
    )
}

/// Limits that never get in the way of a small test (no free-space floor).
fn roomy() -> SpoolLimits {
    SpoolLimits {
        min_free_bytes: 0,
        ..SpoolLimits::default()
    }
}

fn new_spool(scratch: &Scratch) -> Spool {
    create(scratch, "job-1", roomy()).expect("create")
}

fn new_spool_named(scratch: &Scratch, id: &str) -> Spool {
    create(scratch, id, roomy()).unwrap()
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

/// A complete JPEG-looking stream with a frame header and `n` filler bytes:
/// `n + 23` bytes.
fn jpeg(n: usize) -> Vec<u8> {
    frame_jpeg(850, 1550, n)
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

fn write_manifest(scratch: &Scratch, manifest: &Manifest) {
    fs::write(job_dir(scratch).join(MANIFEST_NAME), manifest.to_json()).unwrap();
}

fn open(scratch: &Scratch) -> Result<Spool, SpoolError> {
    Spool::open(&job_dir(scratch), roomy())
}

/// A job with two complete sides, closed as a crash would leave it.
fn two_side_job(scratch: &Scratch) -> Manifest {
    let mut spool = new_spool(scratch);
    write_side(&mut spool, Side::A, &jpeg(40), 10);
    write_side(&mut spool, Side::B, &jpeg(30), 10);
    let manifest = spool.manifest().clone();
    drop(spool);
    manifest
}

// ---- creation and permissions -------------------------------------------------

#[test]
fn a_new_job_is_an_owner_only_directory_with_an_owner_only_manifest() {
    let scratch = Scratch::new("spool-create");
    let spool = new_spool(&scratch);
    assert_eq!(spool.dir(), job_dir(&scratch));
    assert_eq!(mode(&job_dir(&scratch)), 0o700);
    assert_eq!(mode(&scratch.path("spool")), 0o700);
    let manifest = job_dir(&scratch).join(MANIFEST_NAME);
    assert_eq!(mode(&manifest), 0o600);
    assert_eq!(scratch.names_in(&job_dir(&scratch)), [MANIFEST_NAME]);
}

#[test]
fn a_missing_root_is_created_with_all_its_missing_parents_owner_only() {
    let scratch = Scratch::new("spool-parents");
    let root = scratch.path("a").join("b").join("spool");
    Spool::create(
        &root,
        "job-1",
        started(),
        params(),
        info(&scratch.path("out")),
        roomy(),
    )
    .unwrap();
    for dir in [scratch.path("a"), scratch.path("a").join("b"), root] {
        assert_eq!(mode(&dir), 0o700, "{}", dir.display());
    }
}

#[test]
fn a_spool_root_others_can_write_to_or_a_symlinked_root_is_refused() {
    let scratch = Scratch::new("spool-root-trust");
    let root = scratch.path("spool");
    fs::create_dir(&root).unwrap();
    fs::set_permissions(&root, fs::Permissions::from_mode(0o777)).unwrap();
    let error = create(&scratch, "job-1", roomy()).err().expect("refused");
    assert!(matches!(error, SpoolError::Untrusted { .. }), "{error:?}");
    assert!(scratch.names_in(&root).is_empty());

    let other = scratch.path("real");
    fs::create_dir(&other).unwrap();
    fs::set_permissions(&other, fs::Permissions::from_mode(0o700)).unwrap();
    let link = scratch.path("linked");
    std::os::unix::fs::symlink(&other, &link).unwrap();
    let error = Spool::create(
        &link,
        "job-1",
        started(),
        params(),
        info(&scratch.path("out")),
        roomy(),
    )
    .err()
    .expect("refused");
    assert!(matches!(error, SpoolError::Untrusted { .. }), "{error:?}");
}

#[test]
fn a_pre_existing_job_directory_is_refused_even_when_empty_and_left_alone() {
    let scratch = Scratch::new("spool-exists");
    fs::create_dir_all(job_dir(&scratch)).unwrap();
    fs::set_permissions(scratch.path("spool"), fs::Permissions::from_mode(0o700)).unwrap();
    let error = create(&scratch, "job-1", roomy()).err().expect("refused");
    assert!(matches!(error, SpoolError::Exists(_)), "{error:?}");
    assert!(scratch.names_in(&job_dir(&scratch)).is_empty());
    let other = scratch.path("spool").join("job-2");
    fs::create_dir(&other).unwrap();
    fs::write(other.join("keep"), b"x").unwrap();
    assert!(matches!(
        create(&scratch, "job-2", roomy()).err(),
        Some(SpoolError::Exists(_))
    ));
    assert_eq!(fs::read(other.join("keep")).unwrap(), b"x");
    std::os::unix::fs::symlink(scratch.path("spool"), scratch.path("spool").join("job-3")).unwrap();
    assert!(matches!(
        create(&scratch, "job-3", roomy()).err(),
        Some(SpoolError::Exists(_))
    ));
}

#[test]
fn a_job_id_that_would_leave_the_root_is_refused() {
    let scratch = Scratch::new("spool-badid");
    for id in ["", ".", "..", "a/b", "../x", "a\0b"] {
        assert!(create(&scratch, id, roomy()).is_err(), "{id:?}");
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
        [MANIFEST_NAME, "side-0001.jpg.part"]
    );
    assert_eq!(mode(&dir.join("side-0001.jpg.part")), 0o600);
    spool.data(Side::A, &bytes[..500]).unwrap();
    spool.data(Side::A, &bytes[500..]).unwrap();
    assert!(!dir.join("side-0001.jpg").exists());
    spool.side_ended(Side::A, end()).unwrap();

    assert_eq!(scratch.names_in(&dir), [MANIFEST_NAME, "side-0001.jpg"]);
    assert_eq!(fs::read(dir.join("side-0001.jpg")).unwrap(), bytes);
    assert_eq!(mode(&dir.join("side-0001.jpg")), 0o600);
    assert!(jpeg_is_complete(
        &fs::read(dir.join("side-0001.jpg")).unwrap()
    ));
}

#[test]
fn the_side_rename_is_flushed_before_the_manifest_that_records_it() {
    let scratch = Scratch::new("spool-commit-order");
    let mut spool = new_spool(&scratch);
    fault::reset();
    write_side(&mut spool, Side::A, &jpeg(10), 100);
    let trace = fault::trace();
    let renamed = trace.iter().position(|p| *p == Point::SideRenamed).unwrap();
    assert_eq!(
        &trace[renamed..],
        [
            Point::SideRenamed,
            Point::SyncSpoolDir,
            Point::ManifestStaged,
            Point::ManifestReplaced,
            Point::SyncSpoolDir,
        ]
    );
}

#[test]
fn data_reaches_the_disk_as_it_arrives_so_no_side_is_held_in_memory() {
    let scratch = Scratch::new("spool-stream");
    let mut spool = new_spool(&scratch);
    let part = job_dir(&scratch).join("side-0001.jpg.part");
    spool.side_started(Side::A, start()).unwrap();
    let head = jpeg(0);
    let head = &head[..head.len() - 2];
    spool.data(Side::A, head).unwrap();
    let mut sent = head.len() as u64;
    let chunk = vec![0x22; 64 * 1024];
    for i in 0..200 {
        spool.data(Side::A, &chunk).unwrap();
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
    assert_eq!(fs::read(dir.join("side-0001.jpg")).unwrap(), a);
    assert_eq!(fs::read(dir.join("side-0002.jpg")).unwrap(), b);
}

// ---- the manifest -------------------------------------------------------------------

#[test]
fn the_manifest_records_the_job_its_destination_policy_and_every_side() {
    let scratch = Scratch::new("spool-manifest");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(10), 100);
    write_side(&mut spool, Side::B, &jpeg(20), 100);
    write_side(&mut spool, Side::A, &jpeg(30), 100);
    write_side(&mut spool, Side::B, &jpeg(40), 100);

    let text = fs::read_to_string(job_dir(&scratch).join(MANIFEST_NAME)).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["version"], 2);
    assert_eq!(json["job_id"], "job-1");
    assert_eq!(json["started"], "2026-12-06T14:30:12-08:00");
    assert_eq!(json["origin"], "daemon");
    assert_eq!(json["out_dir"], scratch.path("out").to_str().unwrap());
    assert_eq!(json["name"], Value::Null);
    assert_eq!(json["on_failure"], "publish-partial");
    assert_eq!(json["keep_spool"], false);
    assert_eq!(json["state"], "open");
    assert_eq!(json["attempts"], 0);
    assert_eq!(json["intent"], Value::Null);
    assert_eq!(json["phase"], "scanning");
    assert_eq!(json["params"]["dpi"], 300);
    assert_eq!(json["params"]["jpeg_quality"], 95);
    assert_eq!(json["params"]["area"]["height"], 4200);
    let sides = json["sides"].as_array().unwrap();
    assert_eq!(sides.len(), 4);
    let expect = [
        (1, 1, "front", 33),
        (2, 1, "back", 43),
        (3, 2, "front", 53),
        (4, 2, "back", 63),
    ];
    for (side, (index, sheet, face, bytes)) in sides.iter().zip(expect) {
        assert_eq!(side["index"], index);
        assert_eq!(side["sheet"], sheet);
        assert_eq!(side["face"], face);
        assert_eq!(side.get("file"), None, "no file name is stored");
        assert_eq!(side["bytes"], bytes);
        assert_eq!(side["complete"], true);
        // `blank` is always written (a scand from before `show_through`
        // requires it); `show_through` only when set.
        assert_eq!(side["blank"], false);
        assert_eq!(side.get("show_through"), None, "false is left out");
    }
    assert_eq!(&Manifest::from_json(&text).unwrap(), spool.manifest());
    // A manifest written before the show-through flag existed has no such
    // key, and reads as without it; an explicit `false` reads the same.
    let mut explicit: Value = serde_json::from_str(&text).unwrap();
    for side in explicit["sides"].as_array_mut().unwrap() {
        side["show_through"] = false.into();
    }
    assert_eq!(
        &Manifest::from_json(&explicit.to_string()).unwrap(),
        spool.manifest()
    );
}

#[test]
fn show_through_is_written_only_for_the_sides_dropped_for_it_and_round_trips() {
    let scratch = Scratch::new("spool-show-through-json");
    let mut spool = new_spool(&scratch);
    for _ in 0..3 {
        write_side(&mut spool, Side::A, &jpeg(5), 100);
    }
    spool.mark_dropped(&[1], &[2]).unwrap();
    let text = fs::read_to_string(job_dir(&scratch).join(MANIFEST_NAME)).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    let sides = json["sides"].as_array().unwrap();
    let blank: Vec<&Value> = sides.iter().map(|s| &s["blank"]).collect();
    assert!(blank == [true, true, false], "blank flags differ");
    let written: Vec<bool> = sides
        .iter()
        .map(|s| s.get("show_through").is_some())
        .collect();
    assert_eq!(written, [false, true, false]);
    assert_eq!(sides[1]["show_through"], true);
    assert_eq!(&Manifest::from_json(&text).unwrap(), spool.manifest());
}

#[test]
fn a_new_attempt_replaces_the_drop_flags_of_a_crashed_one() {
    let scratch = Scratch::new("spool-drop-flags-crash");
    let mut spool = new_spool(&scratch);
    for _ in 0..4 {
        write_side(&mut spool, Side::A, &jpeg(5), 100);
    }
    // Attempt 1 marks side 2 as blank and side 3 as show-through, then the
    // process dies: the attempt is never ended.
    spool.begin_attempt().unwrap();
    spool.mark_dropped(&[2], &[3]).unwrap();
    drop(spool);
    let after_crash = read_manifest(&scratch);
    assert_eq!(after_crash.attempts, 1);
    let blank: Vec<bool> = after_crash.sides.iter().map(|s| s.blank).collect();
    let through: Vec<bool> = after_crash.sides.iter().map(|s| s.show_through).collect();
    assert_eq!(blank, [false, true, true, false]);
    assert_eq!(through, [false, false, true, false]);

    // Recovery reopens the job; attempt 2 reaches another verdict: side 2
    // is show-through now, side 3 nothing, side 4 blank only.
    let mut spool = open(&scratch).unwrap();
    spool.begin_attempt().unwrap();
    spool.mark_dropped(&[4], &[2]).unwrap();
    drop(spool);
    let on_disk = read_manifest(&scratch);
    assert_eq!(on_disk.attempts, 2);
    let blank: Vec<bool> = on_disk.sides.iter().map(|s| s.blank).collect();
    let through: Vec<bool> = on_disk.sides.iter().map(|s| s.show_through).collect();
    assert_eq!(blank, [false, true, false, true], "blank flags");
    assert_eq!(through, [false, true, false, false], "show-through flags");

    // An attempt that drops nothing clears every flag.
    let mut spool = open(&scratch).unwrap();
    spool.begin_attempt().unwrap();
    spool.mark_dropped(&[], &[]).unwrap();
    drop(spool);
    let cleared = read_manifest(&scratch);
    assert!(cleared.sides.iter().all(|s| !s.blank && !s.show_through));
}

/// The most the escaped text of a header string can take: a control
/// character is written as six bytes (`\u0001`).
fn escaped_worst(bytes: usize) -> String {
    "\u{1}".repeat(bytes)
}

/// The largest manifest the spool can hold: [`MAX_SIDE_INDEX`] sides with
/// every field at its largest, every header string at the most the spool
/// accepts (or, where nothing bounds it, a generous length).
fn worst_manifest() -> Manifest {
    // A path of the longest length Linux allows (4,096 bytes in all),
    // every byte one that takes six bytes escaped.
    let out_dir = PathBuf::from(format!("/{}", escaped_worst(4095)));
    // A file name of 255 bytes in it.
    let file = escaped_worst(255);
    let name = "\"".repeat(crate::scan::name::MAX_NAME_BYTES);
    assert_eq!(
        crate::scan::name::validate_name(&name).as_deref(),
        Ok(name.as_str()),
        "the longest name is a valid name"
    );
    let sides = (1..=MAX_SIDE_INDEX)
        .map(|index| SideRecord {
            index,
            sheet: u32::MAX,
            face: Side::B,
            bytes: u64::MAX,
            complete: true,
            blank: true,
            show_through: true,
        })
        .collect();
    Manifest {
        job_id: file.clone(),
        started: started(),
        params: JobParams {
            dpi: u32::MAX,
            jpeg_quality: Some(u16::MAX),
            block_size: u32::MAX,
            area: [u32::MAX; 4],
            page_geometry: PageGeometry::Scanner,
            paper_size: StandardSize::Letter,
        },
        info: JobInfo {
            origin: Origin::Daemon,
            out_dir: out_dir.clone(),
            name: Some(name.clone()),
            on_failure: OnFailure::PublishPartial,
            keep_spool: true,
        },
        phase: Phase::Scanning,
        // A kind is a few words; nothing bounds the text, so a long one.
        failure: Some("\"".repeat(1024)),
        state: JobState::AllBlank,
        attempts: u32::MAX,
        name: Some(RecordedName {
            base: name,
            source: NameSource::Explicit,
            document_source: None,
        }),
        // At most 64 printable characters.
        scanner: Some("\"".repeat(64)),
        intent: Some(PublishIntent {
            path: out_dir.join(&file),
            sha256: [0xFF; 32],
            bytes: u64::MAX,
        }),
        published: Some(out_dir.join(&file).display().to_string()),
        sides,
    }
}

#[test]
fn the_largest_manifest_a_job_can_have_is_written_and_read_back_within_the_bound() {
    let manifest = worst_manifest();
    assert_eq!(manifest.sides.len(), MAX_SIDE_INDEX);
    let text = manifest.to_json();
    // The sides and the rest, each within its part of the bound.
    let size_with = |sides: usize| {
        let mut m = manifest.clone();
        m.sides.truncate(sides);
        m.to_json().len() as u64
    };
    let per_side = size_with(2) - size_with(1);
    let header = size_with(0);
    assert!(
        per_side <= MAX_SIDE_JSON_BYTES,
        "a side takes {per_side} bytes, the part allows {MAX_SIDE_JSON_BYTES}"
    );
    assert!(header <= MAX_HEADER_JSON_BYTES, "the header takes {header}");
    let len = text.len() as u64;
    assert!(len <= MAX_MANIFEST_BYTES, "the manifest takes {len}");
    // A margin: at least a twentieth of the bound unused.
    assert!(
        len * 20 <= MAX_MANIFEST_BYTES * 19,
        "{len} bytes of {MAX_MANIFEST_BYTES} leaves too little margin"
    );

    // Through the writer and the reader `Spool::open` uses.
    let scratch = Scratch::new("spool-worst-manifest");
    let mut spool = new_spool(&scratch);
    spool.manifest = manifest.clone();
    spool.write_manifest().unwrap();
    drop(spool);
    let on_disk = fs::metadata(job_dir(&scratch).join(MANIFEST_NAME))
        .unwrap()
        .len();
    assert_eq!(on_disk, len);
    let read = super::load_manifest(&job_dir(&scratch)).unwrap();
    assert!(
        read == manifest,
        "the manifest differs after the round trip"
    );
}

#[test]
fn a_manifest_over_the_bound_is_refused_at_the_write_and_the_old_one_stays() {
    let scratch = Scratch::new("spool-manifest-too-big");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    let before = fs::read(job_dir(&scratch).join(MANIFEST_NAME)).unwrap();
    let huge = "x".repeat(usize::try_from(MAX_MANIFEST_BYTES).unwrap());
    let error = spool
        .set_phase(Phase::Failed, Some(huge))
        .expect_err("refused");
    assert!(matches!(error, SpoolError::Manifest(_)));
    assert_eq!(
        fs::read(job_dir(&scratch).join(MANIFEST_NAME)).unwrap(),
        before,
        "the manifest on disk is the old one"
    );
    assert!(
        !job_dir(&scratch).join("manifest.json.new").exists(),
        "no temporary is left"
    );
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
fn phase_state_attempts_intent_blank_flags_and_published_path_are_persisted() {
    let scratch = Scratch::new("spool-state");
    let mut spool = new_spool(&scratch);
    for _ in 0..3 {
        write_side(&mut spool, Side::A, &jpeg(5), 100);
    }
    spool
        .set_phase(Phase::Failed, Some("paper jam".to_owned()))
        .unwrap();
    spool.mark_dropped(&[2], &[3]).unwrap();
    spool.begin_attempt().unwrap();
    let intent = PublishIntent {
        path: scratch.path("out").join("x.pdf"),
        sha256: [7; 32],
        bytes: 99,
    };
    spool.set_intent(intent.clone()).unwrap();
    spool
        .set_published(&scratch.path("out").join("x.pdf"))
        .unwrap();
    let manifest = read_manifest(&scratch);
    assert_eq!(manifest.phase, Phase::Failed);
    assert_eq!(manifest.failure.as_deref(), Some("paper jam"));
    assert_eq!(manifest.attempts, 1);
    assert_eq!(manifest.intent, Some(intent));
    assert_eq!(manifest.state, JobState::Published);
    let blank: Vec<bool> = manifest.sides.iter().map(|s| s.blank).collect();
    assert_eq!(blank, [false, true, true]);
    let show_through: Vec<bool> = manifest.sides.iter().map(|s| s.show_through).collect();
    assert_eq!(show_through, [false, false, true]);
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
fn a_manifest_that_is_not_a_valid_version_2_manifest_is_refused() {
    let scratch = Scratch::new("spool-badjson");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    let good = spool.manifest().to_json();
    let mut json: Value = serde_json::from_str(&good).unwrap();
    let mut bad = Vec::new();
    // Duplicate and out-of-order indices.
    json["sides"][1]["index"] = 1.into();
    bad.push(json.to_string());
    json["sides"][1]["index"] = 3.into();
    bad.push(json.to_string());
    json["sides"][1]["index"] = 2.into();
    // An intent outside the output directory, a relative output directory,
    // and a name that is not a document name.
    let mut j = json.clone();
    j["intent"] = serde_json::json!({"path": "/etc/x.pdf", "sha256": "00".repeat(32), "bytes": 1});
    bad.push(j.to_string());
    let mut j = json.clone();
    j["out_dir"] = "relative/dir".into();
    bad.push(j.to_string());
    let mut j = json.clone();
    j["name"] = "../escape".into();
    bad.push(j.to_string());
    for text in ["", "not json", "[]", r#"{"version": 2}"#] {
        bad.push(text.to_owned());
    }
    for text in &bad {
        assert!(
            matches!(Manifest::from_json(text), Err(SpoolError::Manifest(_))),
            "{text}"
        );
    }
    assert!(matches!(
        Manifest::from_json(r#"{"version": 1}"#),
        Err(SpoolError::OldFormat(1))
    ));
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
                "origin",
                "out_dir",
                "name",
                "on_failure",
                "keep_spool",
                "params",
                "phase",
                "failure",
                "state",
                "attempts",
                "base_name",
                "name_source",
                "document_source",
                "scanner",
                "intent",
                "published",
                "sides"
            ]
            .contains(&key.as_str()),
            "unexpected key {key}"
        );
    }
}

#[test]
fn a_cleaned_model_name_reads_back_from_the_manifest_as_it_was_recorded() {
    use crate::namegen::title;
    use crate::spool::{NameSource, RecordedName};
    let scratch = Scratch::new("spool-clean-name");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    let page = "Acme.pdf.pdf Bank \u{3164} Caf\u{e9} Roma \"Quoted\" invoice text";
    for (raw_title, raw_source) in [
        ("Acme.pdf.pdf.pdf", "Acme.pdf.pdf"),
        ("Invoice .pdf .PDF . .pdf", "Caf\u{e9} Roma.pdf"),
        ("\"\"Quoted\"\".pdf", "\"Quoted\""),
        ("<Statement.pdf>", "Bank\u{3164}"),
        ("&amp;amp; Report.txt.pdf", "Acme.pdf.pdf"),
    ] {
        let base = title::clean(raw_title).unwrap();
        let (document_source, _) = title::clean_source(Some(raw_source), page);
        let name = RecordedName {
            base,
            source: NameSource::Model,
            document_source,
        };
        spool.set_name(name.clone()).unwrap();
        // The manifest reads (a manifest whose name `validate_name` would
        // change is refused), and the name is the one recorded.
        assert_eq!(read_manifest(&scratch).name, Some(name), "{raw_title:?}");
    }
}

#[test]
fn the_manifests_debug_shows_no_name() {
    use crate::spool::{NameSource, RecordedName};
    let scratch = Scratch::new("spool-debug");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    spool
        .set_name(RecordedName {
            base: "SECRETTITLE".to_owned(),
            source: NameSource::Model,
            document_source: Some("SECRETSOURCE".to_owned()),
        })
        .unwrap();
    let shown = format!("{:?}", read_manifest(&scratch));
    assert!(!shown.contains("SECRET"), "{shown}");
    assert!(shown.contains("base_chars: 11"), "{shown}");
}

#[test]
fn the_document_source_is_written_under_its_name_and_read_under_the_old_one_too() {
    use crate::spool::{NameSource, RecordedName};
    let scratch = Scratch::new("spool-document-source");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    let name = RecordedName {
        base: "Notice of Annual Meeting 2026".to_owned(),
        source: NameSource::Model,
        document_source: Some("Willow Bend Homeowners Association".to_owned()),
    };
    spool.set_name(name.clone()).unwrap();
    let text = fs::read_to_string(job_dir(&scratch).join(MANIFEST_NAME)).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        doc["document_source"],
        Value::from("Willow Bend Homeowners Association")
    );
    assert!(doc.get("name_sender").is_none(), "{doc}");
    // A manifest written before the key was renamed: its `name_sender` is
    // the source.
    let mut old = doc.clone();
    let object = old.as_object_mut().unwrap();
    let kept = object.remove("document_source").unwrap();
    object.insert("name_sender".to_owned(), kept.clone());
    assert_eq!(
        Manifest::from_json(&old.to_string()).unwrap().name,
        Some(name.clone())
    );
    // `null` under the new key counts as absent; a string under it wins
    // over the older key, which is then not looked at.
    old["document_source"] = Value::Null;
    assert_eq!(
        Manifest::from_json(&old.to_string()).unwrap().name,
        Some(name.clone())
    );
    old["document_source"] = kept;
    old["name_sender"] = Value::from("a/b");
    assert_eq!(
        Manifest::from_json(&old.to_string()).unwrap().name,
        Some(name)
    );
}

#[test]
fn the_recorded_name_round_trips_and_an_older_manifest_without_it_still_reads() {
    use crate::spool::{NameSource, RecordedName};
    let scratch = Scratch::new("spool-name");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    assert_eq!(read_manifest(&scratch).name, None);
    for source in [NameSource::Explicit, NameSource::Model, NameSource::Default] {
        let name = RecordedName {
            base: "Minutes (2)".to_owned(),
            source,
            document_source: None,
        };
        spool.set_name(name.clone()).unwrap();
        assert_eq!(read_manifest(&scratch).name, Some(name));
    }
    // A model's name with its document's source.
    let name = RecordedName {
        base: "Notice of Annual Meeting 2026".to_owned(),
        source: NameSource::Model,
        document_source: Some("Willow Bend Homeowners Association".to_owned()),
    };
    spool.set_name(name.clone()).unwrap();
    assert_eq!(read_manifest(&scratch).name, Some(name));
    let text = fs::read_to_string(job_dir(&scratch).join(MANIFEST_NAME)).unwrap();
    let mut doc: Value = serde_json::from_str(&text).unwrap();
    // A version 2 manifest from before the fields existed: no keys at all;
    // and one from before the source: the name reads without one.
    let mut no_source = doc.clone();
    no_source.as_object_mut().unwrap().remove("document_source");
    assert_eq!(
        Manifest::from_json(&no_source.to_string())
            .unwrap()
            .name
            .unwrap()
            .document_source,
        None
    );
    let object = doc.as_object_mut().unwrap();
    object.remove("base_name");
    object.remove("name_source");
    object.remove("document_source");
    assert_eq!(Manifest::from_json(&doc.to_string()).unwrap().name, None);
    // A source without a name, with a name that is not a model's, or that is
    // not a valid document name is not a manifest, under either key.
    for (base, source, document_source) in [
        (Value::Null, Value::Null, Value::from("Acme")),
        (
            Value::from("Title"),
            Value::from("explicit"),
            Value::from("Acme"),
        ),
        (
            Value::from("Title"),
            Value::from("default"),
            Value::from("Acme"),
        ),
        (
            Value::from("Title"),
            Value::from("model"),
            Value::from("a/b"),
        ),
        (Value::from("Title"), Value::from("model"), Value::from(5)),
    ] {
        for key in ["document_source", "name_sender"] {
            let mut bad = doc.clone();
            bad["base_name"] = base.clone();
            bad["name_source"] = source.clone();
            bad[key] = document_source.clone();
            assert!(
                matches!(
                    Manifest::from_json(&bad.to_string()),
                    Err(SpoolError::Manifest(_))
                ),
                "{bad}"
            );
        }
    }
    // One without the other, an unknown source, or a name that is not a
    // valid document name is not a manifest.
    for (base, source) in [
        (Value::from("Title"), Value::Null),
        (Value::Null, Value::from("model")),
        (Value::from("Title"), Value::from("guess")),
        (Value::from("a/b"), Value::from("model")),
        (Value::from(".hidden"), Value::from("model")),
    ] {
        let mut bad = doc.clone();
        bad["base_name"] = base;
        bad["name_source"] = source;
        assert!(
            matches!(
                Manifest::from_json(&bad.to_string()),
                Err(SpoolError::Manifest(_))
            ),
            "{bad}"
        );
    }
}

#[test]
fn the_scanners_label_round_trips_and_an_older_manifest_without_it_still_reads() {
    let scratch = Scratch::new("spool-scanner");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    assert_eq!(read_manifest(&scratch).scanner, None);
    spool.set_scanner("EPSON ES-C320W").unwrap();
    assert_eq!(
        read_manifest(&scratch).scanner.as_deref(),
        Some("EPSON ES-C320W")
    );
    let text = fs::read_to_string(job_dir(&scratch).join(MANIFEST_NAME)).unwrap();
    let mut doc: Value = serde_json::from_str(&text).unwrap();
    doc.as_object_mut().unwrap().remove("scanner");
    assert_eq!(Manifest::from_json(&doc.to_string()).unwrap().scanner, None);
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
    assert_eq!(scratch.names_in(&dir), [MANIFEST_NAME, "side-0001.jpg"]);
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
    let mut spool2 = new_spool_named(&scratch, "job-2");
    spool2.side_started(Side::A, start()).unwrap();
    spool2.data(Side::A, &[0xFF]).unwrap();
    assert_eq!(
        spool2.data(Side::A, &[0xD9]).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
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
    assert!(spool.side_ended(Side::A, end()).is_err());
    spool.side_started(Side::A, start()).unwrap();
    assert!(spool.side_started(Side::A, start()).is_err());
}

#[test]
fn the_completeness_check_agrees_with_the_pipelines_on_random_streams() {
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

// ---- limits (item 2) ---------------------------------------------------------------------

fn limit_of(error: &io::Error) -> LimitError {
    LimitError::from_io(error).cloned().expect("a limit error")
}

#[test]
fn a_side_larger_than_the_side_limit_stops_the_scan_and_keeps_earlier_sides() {
    let scratch = Scratch::new("spool-side-cap");
    let limits = SpoolLimits {
        side_bytes: 200,
        ..roomy()
    };
    let mut spool = create(&scratch, "job-1", limits).unwrap();
    write_side(&mut spool, Side::A, &jpeg(100), 1000);
    spool.side_started(Side::B, start()).unwrap();
    let big = jpeg(300);
    let error = spool.data(Side::B, &big).unwrap_err();
    assert_eq!(limit_of(&error), LimitError::SideBytes(200));
    spool.abort_open_sides();
    assert_eq!(spool.completed().count(), 1);
    assert_eq!(
        scratch.names_in(&job_dir(&scratch)),
        [MANIFEST_NAME, "side-0001.jpg"]
    );
}

#[test]
fn a_job_larger_than_the_job_limit_stops_the_scan() {
    let scratch = Scratch::new("spool-job-cap");
    let limits = SpoolLimits {
        job_bytes: 300,
        ..roomy()
    };
    let mut spool = create(&scratch, "job-1", limits).unwrap();
    write_side(&mut spool, Side::A, &jpeg(150), 1000);
    spool.side_started(Side::B, start()).unwrap();
    let error = spool.data(Side::B, &jpeg(150)).unwrap_err();
    assert_eq!(limit_of(&error), LimitError::JobBytes(300));
}

#[test]
fn more_sides_than_the_limit_are_refused_at_the_start_of_the_next_side() {
    let scratch = Scratch::new("spool-sides-cap");
    let limits = SpoolLimits {
        sides: 2,
        ..roomy()
    };
    let mut spool = create(&scratch, "job-1", limits).unwrap();
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    write_side(&mut spool, Side::B, &jpeg(5), 100);
    let error = spool.side_started(Side::A, start()).unwrap_err();
    assert_eq!(limit_of(&error), LimitError::Sides(2));
    assert_eq!(spool.completed().count(), 2);
}

#[test]
fn an_acquisition_past_its_deadline_is_stopped() {
    let scratch = Scratch::new("spool-deadline");
    let limits = SpoolLimits {
        deadline: Duration::ZERO,
        ..roomy()
    };
    let mut spool = create(&scratch, "job-1", limits).unwrap();
    let error = spool.side_started(Side::A, start()).unwrap_err();
    assert_eq!(limit_of(&error), LimitError::Deadline(Duration::ZERO));
}

#[test]
fn the_free_space_floor_is_checked_before_a_side_and_again_while_spooling() {
    let scratch = Scratch::new("spool-free");
    let limits = SpoolLimits {
        min_free_bytes: 1000,
        ..SpoolLimits::default()
    };
    let mut spool = create(&scratch, "job-1", limits).unwrap();
    // Plenty at first, then the disk fills while the side streams.
    let free = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1 << 40));
    let probe = std::sync::Arc::clone(&free);
    spool.set_free_space(Box::new(move |_| {
        Ok(probe.load(std::sync::atomic::Ordering::SeqCst))
    }));
    assert!(spool.check_free().is_ok());
    spool.side_started(Side::A, start()).unwrap();
    let head = jpeg(0);
    spool.data(Side::A, &head[..head.len() - 2]).unwrap();
    free.store(10, std::sync::atomic::Ordering::SeqCst);
    let chunk = vec![0x11; 1 << 20];
    let mut stopped = None;
    for i in 0..32 {
        if let Err(e) = spool.data(Side::A, &chunk) {
            stopped = Some((i, e));
            break;
        }
    }
    let (at, error) = stopped.expect("the floor stopped the side");
    assert!(
        at <= 16,
        "checked at least every 16 MiB, stopped after {at} MiB"
    );
    assert_eq!(
        limit_of(&error),
        LimitError::FreeSpace {
            free: 10,
            floor: 1000
        }
    );
    assert!(matches!(
        spool.check_free(),
        Err(LimitError::FreeSpace { .. })
    ));
}

#[test]
fn a_side_over_the_pixel_limits_never_gets_a_final_name() {
    let scratch = Scratch::new("spool-pixels");
    let mut spool = new_spool(&scratch);
    spool.side_started(Side::A, start()).unwrap();
    spool.data(Side::A, &frame_jpeg(40_001, 10, 10)).unwrap();
    let error = spool.side_ended(Side::A, end()).unwrap_err();
    assert_eq!(
        limit_of(&error),
        LimitError::Pixels {
            width: 40_001,
            height: 10
        }
    );
    spool.abort_open_sides();
    assert_eq!(scratch.names_in(&job_dir(&scratch)), [MANIFEST_NAME]);
}

#[test]
fn the_pixel_limits_are_per_side_and_in_all() {
    let edge = u16::try_from(MAX_SIDE_PIXELS).unwrap();
    assert!(check_frame(&frame_jpeg(edge, 6250, 0)).is_ok());
    assert_eq!(u64::from(MAX_SIDE_PIXELS) * 6250, MAX_PIXELS);
    assert!(matches!(
        check_frame(&frame_jpeg(edge, 6251, 0)),
        Err(LimitError::Pixels { .. })
    ));
    assert!(matches!(
        check_frame(&frame_jpeg(10, edge + 1, 0)),
        Err(LimitError::Pixels { .. })
    ));
    assert!(matches!(
        check_frame(&[0xFF, 0xD8, 0xFF, 0xD9]),
        Err(LimitError::Header(_))
    ));
}

// ---- reading back and removing -------------------------------------------------------------

#[test]
fn removing_the_spool_deletes_the_job_directory_only() {
    let scratch = Scratch::new("spool-remove");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    let sibling = scratch.path("spool").join("job-2");
    fs::create_dir(&sibling).unwrap();
    assert_eq!(spool.remove().unwrap(), Cleanup::Removed);
    assert!(!job_dir(&scratch).exists());
    assert!(sibling.exists());
    assert!(scratch.path("spool").exists());
}

#[test]
fn cleanup_deletes_only_the_verified_layout_and_leaves_anything_else_with_the_directory() {
    let scratch = Scratch::new("spool-remove-foreign");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(5), 100);
    drop(spool);
    let dir = job_dir(&scratch);
    fs::write(dir.join("notes.txt"), b"mine").unwrap();
    fs::create_dir(dir.join("sub")).unwrap();
    let spool = open(&scratch).unwrap();
    assert_eq!(spool.foreign(), ["notes.txt", "sub"]);
    let cleanup = spool.remove().unwrap();
    assert_eq!(
        cleanup,
        Cleanup::LeftInPlace {
            dir: dir.clone(),
            foreign: vec!["notes.txt".to_owned(), "sub".to_owned()]
        }
    );
    assert_eq!(fs::read(dir.join("notes.txt")).unwrap(), b"mine");
    assert!(dir.join("sub").is_dir());
    assert!(!dir.join("side-0001.jpg").exists());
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
    // A request that asks the scanner to straighten and crop is its
    // geometry; one that does not is the whole frame until the job says
    // otherwise.
    assert_eq!(p.page_geometry, PageGeometry::Scanner);
    let frame = ParaParams {
        skew: false,
        crop: false,
        ..ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 50 })
    };
    let q = JobParams::from_para(&frame);
    assert_eq!(
        (q.page_geometry, q.paper_size),
        (PageGeometry::None, StandardSize::Letter)
    );
    let q = q.with_geometry(PageGeometry::Mac, StandardSize::A4);
    assert_eq!(
        (q.page_geometry, q.paper_size),
        (PageGeometry::Mac, StandardSize::A4)
    );
}

#[test]
fn the_page_geometry_is_recorded_and_an_older_manifest_reads_as_scanner() {
    let scratch = Scratch::new("spool-geometry");
    let params = params().with_geometry(PageGeometry::Mac, StandardSize::Legal);
    let spool = Spool::create(
        &scratch.path("spool"),
        "job-1",
        started(),
        params,
        info(&scratch.path("out")),
        roomy(),
    )
    .unwrap();
    let text = spool.manifest().to_json();
    let back = Manifest::from_json(&text).unwrap();
    assert_eq!(back.params, params);
    // A manifest written before the keys existed: processed as it was then.
    let mut doc: Value = serde_json::from_str(&text).unwrap();
    let p = doc["params"].as_object_mut().unwrap();
    p.remove("page_geometry");
    p.remove("paper_size");
    let old = Manifest::from_json(&doc.to_string()).unwrap();
    assert_eq!(old.params.page_geometry, PageGeometry::Scanner);
    assert_eq!(old.params.paper_size, StandardSize::Letter);
    // An unknown value is refused, not guessed.
    doc["params"]["page_geometry"] = Value::from("sideways");
    assert!(Manifest::from_json(&doc.to_string()).is_err());
}

// ---- opening a job an earlier run left behind (items 3 and 4) -----------------------------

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

    let reopened = open(&scratch).unwrap();
    assert_eq!(reopened.manifest(), &before);
    let sides: Vec<_> = reopened.completed().collect();
    assert_eq!(sides.len(), 2);
    assert_eq!(reopened.read_side(sides[0]).unwrap(), jpeg(40));
    assert_eq!(reopened.remove().unwrap(), Cleanup::Removed);
    assert!(!job_dir(&scratch).exists());
}

#[test]
fn a_job_directory_in_use_cannot_be_opened_until_its_spool_is_dropped() {
    let scratch = Scratch::new("spool-lock");
    let spool = new_spool(&scratch);
    let err = open(&scratch).err().expect("locked");
    assert!(
        matches!(&err, SpoolError::Locked(p) if *p == job_dir(&scratch)),
        "{err}"
    );
    drop(spool);
    let first = open(&scratch).unwrap();
    assert!(matches!(
        open(&scratch).err().expect("locked"),
        SpoolError::Locked(_)
    ));
    drop(first);
    assert!(open(&scratch).is_ok());
}

/// A child that another thread forks while the spool lives (a spawn with a
/// `pre_exec` hook goes through `fork`) gets no copy of the lock: once the
/// spool is dropped the job opens, though the child has not reached `exec`.
#[test]
#[allow(unsafe_code)]
fn a_child_forked_while_the_spool_lives_does_not_keep_its_lock() {
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, BorrowedFd};
    use std::os::unix::process::CommandExt;

    let scratch = Scratch::new("spool-fork");
    let spool = new_spool(&scratch);
    // The child says it was forked, then waits for the gate before `exec`.
    let (mut forked_read, forked_write) = io::pipe().unwrap();
    let (gate_read, mut gate_write) = io::pipe().unwrap();
    let (forked, gate) = (forked_write.as_raw_fd(), gate_read.as_raw_fd());
    let mut command = std::process::Command::new("/usr/bin/true");
    // SAFETY: the hook runs in the child between `fork` and `exec`: it makes
    // one `write` and one `read` (async-signal-safe), allocates nothing, and
    // the two descriptors stay open in the child until `exec`.
    unsafe {
        command.pre_exec(move || {
            let mut byte = [0_u8; 1];
            let _ = rustix::io::write(BorrowedFd::borrow_raw(forked), &byte);
            let _ = rustix::io::read(BorrowedFd::borrow_raw(gate), &mut byte);
            Ok(())
        });
    }
    // `spawn` returns only after the `exec`, so it runs on a thread of its own.
    let spawner = std::thread::spawn(move || command.status());
    let mut byte = [0_u8; 1];
    forked_read.read_exact(&mut byte).unwrap();
    drop(spool);
    let reopened = open(&scratch);
    gate_write.write_all(&byte).unwrap();
    assert!(spawner.join().unwrap().unwrap().success());
    drop((forked_write, gate_read));
    assert!(reopened.is_ok(), "{:?}", reopened.err());
}

#[test]
fn a_missing_manifest_is_told_apart_from_an_unreadable_one_and_nothing_changes() {
    let scratch = Scratch::new("spool-open-bad");
    let dir = scratch.path("spool").join("job-x");
    fs::create_dir_all(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(matches!(
        Spool::open(&dir, roomy()).err().expect("no manifest"),
        SpoolError::NoManifest(_)
    ));
    for text in ["", "{", "[1,2]", "{\"version\":2}"] {
        fs::write(dir.join(MANIFEST_NAME), text).unwrap();
        assert!(
            matches!(
                Spool::open(&dir, roomy()).err().expect("bad manifest"),
                SpoolError::Manifest(_)
            ),
            "{text:?}"
        );
        assert_eq!(fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap(), text);
    }
    fs::write(dir.join(MANIFEST_NAME), "{\"version\":1}").unwrap();
    assert!(matches!(
        Spool::open(&dir, roomy()).err().expect("old"),
        SpoolError::OldFormat(1)
    ));
    // Over the size cap: refused without being parsed.
    let huge = vec![b' '; usize::try_from(MAX_MANIFEST_BYTES).unwrap() + 1];
    fs::write(dir.join(MANIFEST_NAME), &huge).unwrap();
    assert!(matches!(
        Spool::open(&dir, roomy()).err().expect("huge"),
        SpoolError::Manifest(_)
    ));
    assert!(Spool::open(&scratch.path("nope"), roomy()).is_err());
}

#[test]
fn a_symlinked_manifest_side_or_job_directory_is_not_trusted() {
    let scratch = Scratch::new("spool-open-links");
    two_side_job(&scratch);
    let dir = job_dir(&scratch);
    // The manifest replaced by a symlink to a copy of itself.
    let copy = scratch.path("manifest-copy.json");
    fs::rename(dir.join(MANIFEST_NAME), &copy).unwrap();
    std::os::unix::fs::symlink(&copy, dir.join(MANIFEST_NAME)).unwrap();
    assert!(matches!(
        open(&scratch).err().expect("refused"),
        SpoolError::Untrusted { .. }
    ));
    fs::remove_file(dir.join(MANIFEST_NAME)).unwrap();
    fs::rename(&copy, dir.join(MANIFEST_NAME)).unwrap();
    // A side replaced by a symlink to a file of the same length.
    let side = dir.join("side-0002.jpg");
    let target = scratch.path("elsewhere.jpg");
    fs::rename(&side, &target).unwrap();
    std::os::unix::fs::symlink(&target, &side).unwrap();
    assert!(matches!(
        open(&scratch).err().expect("refused"),
        SpoolError::Inconsistent { .. }
    ));
    assert!(side.symlink_metadata().is_ok(), "nothing was deleted");
    fs::remove_file(&side).unwrap();
    fs::rename(&target, &side).unwrap();
    // The job directory writable by others, then a symlinked job directory.
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o777)).unwrap();
    assert!(matches!(
        open(&scratch).err().expect("refused"),
        SpoolError::Untrusted { .. }
    ));
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    let link = scratch.path("spool").join("job-link");
    std::os::unix::fs::symlink(&dir, &link).unwrap();
    assert!(matches!(
        Spool::open(&link, roomy()).err().expect("refused"),
        SpoolError::Untrusted { .. }
    ));
    assert!(open(&scratch).is_ok());
}

#[test]
fn a_manifest_whose_job_id_is_not_the_directory_name_is_preserved() {
    let scratch = Scratch::new("spool-open-id");
    let mut manifest = two_side_job(&scratch);
    manifest.job_id = "job-other".to_owned();
    write_manifest(&scratch, &manifest);
    assert!(matches!(
        open(&scratch).err().expect("refused"),
        SpoolError::Inconsistent { .. }
    ));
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
    fs::write(
        job_dir(&scratch).join("side-0002.jpg.part"),
        [0xFF, 0xD8, 1, 2],
    )
    .unwrap();
    let reopened = open(&scratch).unwrap();
    assert_eq!(reopened.completed().count(), 1);
    assert!(!job_dir(&scratch).join("side-0002.jpg.part").exists());
    assert!(!reopened.manifest().sides[1].complete);
}

#[test]
fn the_name_picture_is_owner_only_and_gone_when_its_guard_drops() {
    let scratch = Scratch::new("spool-name-image");
    let spool = new_spool(&scratch);
    let path = job_dir(&scratch).join(super::NAME_IMAGE);
    // A leftover is replaced, not refused.
    fs::write(&path, b"old").unwrap();
    let picture = spool.write_name_image(&jpeg(40)).unwrap();
    assert_eq!(picture.path(), path);
    assert_eq!(fs::read(&path).unwrap(), jpeg(40));
    assert_eq!(mode(&path), 0o600);
    drop(picture);
    assert!(!path.exists());
}

#[test]
fn a_name_picture_a_crash_left_is_deleted_on_reopening_and_by_cleanup() {
    let scratch = Scratch::new("spool-name-image-left");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(40), 10);
    // As a crash during naming leaves it.
    std::mem::forget(spool.write_name_image(&jpeg(40)).unwrap());
    drop(spool);
    let path = job_dir(&scratch).join(super::NAME_IMAGE);
    assert!(path.exists());
    let reopened = open(&scratch).unwrap();
    assert!(!path.exists(), "a leftover, deleted");
    assert!(reopened.foreign().is_empty());
    // Cleanup treats it as the job's own too.
    std::mem::forget(reopened.write_name_image(&jpeg(40)).unwrap());
    assert_eq!(reopened.remove().unwrap(), Cleanup::Removed);
    assert!(!job_dir(&scratch).exists());
}

#[test]
fn a_crash_between_a_side_rename_and_its_manifest_write_is_recovered_by_promotion() {
    let scratch = Scratch::new("spool-crash-rename");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(40), 10);
    fault::reset();
    fault::crash_at(Point::SideRenamed, 0);
    let crashed = fault::crashes(move || {
        let mut spool = spool;
        write_side(&mut spool, Side::B, &jpeg(30), 10);
    });
    fault::reset();
    assert!(crashed);
    // As the crash left it: the final name exists, the manifest says
    // incomplete.
    let before = read_manifest(&scratch);
    assert!(!before.sides[1].complete);
    assert!(job_dir(&scratch).join("side-0002.jpg").exists());

    let reopened = open(&scratch).unwrap();
    assert_eq!(reopened.completed().count(), 2);
    assert_eq!(reopened.manifest().sides[1].bytes, jpeg(30).len() as u64);
    assert!(read_manifest(&scratch).sides[1].complete, "written down");
}

#[test]
fn a_crash_after_the_manifest_was_staged_keeps_the_old_manifest_and_clears_the_temporary() {
    let scratch = Scratch::new("spool-crash-staged");
    let mut spool = new_spool(&scratch);
    write_side(&mut spool, Side::A, &jpeg(40), 10);
    let before = spool.manifest().clone();
    fault::reset();
    fault::crash_at(Point::ManifestStaged, 0);
    let crashed = fault::crashes(move || {
        let mut spool = spool;
        spool.set_phase(Phase::Scanned, None).unwrap();
    });
    fault::reset();
    assert!(crashed);
    assert!(job_dir(&scratch).join("manifest.json.new").exists());
    let reopened = open(&scratch).unwrap();
    assert_eq!(reopened.manifest(), &before);
    assert!(!job_dir(&scratch).join("manifest.json.new").exists());
}

#[test]
fn a_truncated_file_under_a_final_name_is_preserved_not_promoted_or_deleted() {
    let scratch = Scratch::new("spool-open-truncated");
    let mut manifest = two_side_job(&scratch);
    manifest.sides[1].complete = false;
    write_manifest(&scratch, &manifest);
    let cut = [0xFF, 0xD8, 1, 2, 3];
    fs::write(job_dir(&scratch).join("side-0002.jpg"), cut).unwrap();
    let error = open(&scratch).err().expect("preserved");
    assert!(matches!(error, SpoolError::Inconsistent { .. }), "{error}");
    assert_eq!(
        fs::read(job_dir(&scratch).join("side-0002.jpg")).unwrap(),
        cut
    );
    assert_eq!(read_manifest(&scratch), manifest, "nothing was rewritten");
}

#[test]
fn an_unexplained_final_side_file_preserves_the_whole_job() {
    let scratch = Scratch::new("spool-open-extra");
    let manifest = two_side_job(&scratch);
    fs::write(job_dir(&scratch).join("side-0003.jpg"), jpeg(5)).unwrap();
    fs::write(job_dir(&scratch).join("side-0001.jpg.part"), b"x").unwrap();
    let error = open(&scratch).err().expect("preserved");
    assert!(matches!(error, SpoolError::Inconsistent { .. }), "{error}");
    assert_eq!(
        scratch.names_in(&job_dir(&scratch)),
        [
            MANIFEST_NAME,
            "side-0001.jpg",
            "side-0001.jpg.part",
            "side-0002.jpg",
            "side-0003.jpg"
        ],
        "nothing was deleted"
    );
    assert_eq!(read_manifest(&scratch), manifest);
}

#[test]
fn a_complete_side_whose_file_is_missing_or_of_another_length_preserves_the_job() {
    let scratch = Scratch::new("spool-open-mismatch");
    two_side_job(&scratch);
    let side = job_dir(&scratch).join("side-0002.jpg");
    fs::write(&side, jpeg(31)).unwrap();
    assert!(matches!(
        open(&scratch).err().expect("length"),
        SpoolError::Inconsistent { .. }
    ));
    fs::remove_file(&side).unwrap();
    assert!(matches!(
        open(&scratch).err().expect("missing"),
        SpoolError::Inconsistent { .. }
    ));
    assert!(job_dir(&scratch).join("side-0001.jpg").exists());
}

#[test]
fn a_side_file_that_cannot_be_read_preserves_the_job() {
    let scratch = Scratch::new("spool-open-unreadable");
    two_side_job(&scratch);
    let side = job_dir(&scratch).join("side-0001.jpg");
    fs::set_permissions(&side, fs::Permissions::from_mode(0o000)).unwrap();
    let result = open(&scratch);
    fs::set_permissions(&side, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(matches!(
        result.err().expect("preserved"),
        SpoolError::Inconsistent { .. }
    ));
}

#[test]
fn a_new_spool_is_locked_from_the_start() {
    let scratch = Scratch::new("spool-lock-create");
    let spool = new_spool(&scratch);
    assert!(matches!(
        Spool::open(spool.dir(), roomy()).err().expect("locked"),
        SpoolError::Locked(_)
    ));
}

// ---- sheet pairing -------------------------------------------------------------

/// Side records `(sheet, face)` at indices 1, 2, ..., all complete.
fn records(sides: &[(u32, Side)]) -> Vec<SideRecord> {
    sides
        .iter()
        .enumerate()
        .map(|(i, &(sheet, face))| SideRecord {
            index: i + 1,
            sheet,
            face,
            bytes: 100,
            complete: true,
            blank: false,
            show_through: false,
        })
        .collect()
}

#[test]
fn a_duplex_job_pairs_each_front_with_the_back_after_it() {
    use Side::{A, B};
    let sides = records(&[(1, A), (1, B), (2, A), (2, B)]);
    assert_eq!(
        sheet_pairs(&sides),
        SheetPairs {
            pairs: vec![(1, 2), (3, 4)],
            abstained: Vec::new(),
        }
    );
    // A blank flag changes nothing: dropping a side is the caller's.
    let mut blank = sides.clone();
    blank[3].blank = true;
    assert_eq!(sheet_pairs(&blank).pairs, [(1, 2), (3, 4)]);
    // Given out of order, they are taken in index order.
    let mut shuffled = sides;
    shuffled.reverse();
    assert_eq!(sheet_pairs(&shuffled).pairs, [(1, 2), (3, 4)]);
}

#[test]
fn a_simplex_job_pairs_nothing() {
    use Side::A;
    let pairs = sheet_pairs(&records(&[(1, A), (2, A), (3, A)]));
    assert!(pairs.pairs.is_empty());
    assert_eq!(pairs.abstained.len(), 3);
    assert_eq!(pairs.abstained[0], (1, "one face only"));
}

#[test]
fn a_sheet_that_cannot_be_told_pairs_nothing_from_there_on() {
    use Side::{A, B};
    // A front whose back never came (a jam), then two good sheets: after
    // it, which back lies behind which front is not known.
    let jam = sheet_pairs(&records(&[(1, A), (1, B), (2, A), (3, A), (3, B)]));
    assert_eq!(jam.pairs, [(1, 2)]);
    assert_eq!(
        jam.abstained,
        [(2, "one face only"), (3, "an earlier sheet did not pair")]
    );
    // A front followed by another front of a later sheet and then a back
    // (front 1, front 2, back 1 numbered as sheet 2's): nothing pairs.
    let crossed = sheet_pairs(&records(&[(1, A), (2, A), (2, B)]));
    assert!(crossed.pairs.is_empty(), "{crossed:?}");
    // More than two records on a sheet.
    let three = sheet_pairs(&records(&[(1, A), (1, B), (1, B), (2, A), (2, B)]));
    assert!(three.pairs.is_empty());
    assert_eq!(three.abstained[0], (1, "more than two records"));
    // A back before its front.
    let swapped = sheet_pairs(&records(&[(1, B), (1, A)]));
    assert!(swapped.pairs.is_empty());
    assert_eq!(swapped.abstained, [(1, "its faces are out of order")]);
}

#[test]
fn a_face_that_did_not_complete_pairs_only_its_sheet_out() {
    use Side::{A, B};
    let mut sides = records(&[(1, A), (1, B), (2, A), (2, B)]);
    sides[1].complete = false;
    let pairs = sheet_pairs(&sides);
    assert_eq!(pairs.pairs, [(3, 4)]);
    assert_eq!(pairs.abstained, [(1, "a face did not complete")]);
}

#[test]
fn a_reopened_manifest_with_two_fronts_on_one_sheet_pairs_nothing() {
    let scratch = Scratch::new("spool-sheet-pairs");
    let mut manifest = two_side_job(&scratch);
    // The manifest as a damaged or hand-edited job leaves it: both sides
    // recorded as fronts of sheet 1.
    manifest.sides[1].face = Side::A;
    write_manifest(&scratch, &manifest);
    let spool = open(&scratch).unwrap();
    let pairs = sheet_pairs(&spool.manifest().sides);
    assert!(pairs.pairs.is_empty());
    assert_eq!(pairs.abstained, [(1, "two records of one face")]);
}
