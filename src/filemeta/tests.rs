//! The attribute and the times set on the file: the property list's bytes,
//! what the system reads back, and that a failure is reported, not fatal.

use std::fs::{self, File};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime};

use chrono::{DateTime, FixedOffset, TimeZone};
use rustix::fs::{fgetxattr, listxattr};

use super::{FileMeta, WHERE_FROMS, apply, scanner_label, where_froms_plist};
use crate::publish::fault::{self, Point};
use crate::testdir::Scratch;

fn scan_time() -> DateTime<FixedOffset> {
    FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap()
}

fn xattr(file: &File, name: &str) -> Option<Vec<u8>> {
    let mut buf = vec![0_u8; 4096];
    match fgetxattr(file, name, &mut buf) {
        Ok(n) => {
            buf.truncate(n);
            Some(buf)
        }
        Err(_) => None,
    }
}

#[test]
fn the_plist_of_an_ascii_label_is_a_binary_array_of_one_string() {
    let plist = where_froms_plist("EPSON ES-C320W");
    let mut want = b"bplist00".to_vec();
    want.extend_from_slice(&[0xA1, 0x01]); // an array of object 1
    want.push(0x5E); // an ASCII string of 14 characters
    want.extend_from_slice(b"EPSON ES-C320W");
    // The offset table: the array at 8, the string at 10, one byte each.
    want.extend_from_slice(&[8, 10]);
    // The trailer.
    want.extend_from_slice(&[0, 0, 0, 0, 0]); // unused
    want.extend_from_slice(&[0, 1, 1]); // sort version, offset width, ref width
    want.extend_from_slice(&2_u64.to_be_bytes()); // two objects
    want.extend_from_slice(&0_u64.to_be_bytes()); // the array is the top
    want.extend_from_slice(&(10_u64 + 1 + 14).to_be_bytes()); // the offset table
    assert_eq!(plist, want);
    assert_eq!(plist.len(), 8 + 2 + 1 + 14 + 2 + 32);
}

#[test]
fn a_long_ascii_label_carries_its_length_as_an_integer_object() {
    let label = "A".repeat(20);
    let plist = where_froms_plist(&label);
    // The marker says "length follows", then a one-byte integer object.
    assert_eq!(&plist[10..13], &[0x5F, 0x10, 20]);
    assert_eq!(&plist[13..33], label.as_bytes());
    let long = "B".repeat(300);
    let plist = where_froms_plist(&long);
    assert_eq!(&plist[10..14], &[0x5F, 0x11, 0x01, 0x2C]);
}

#[test]
fn a_label_with_other_characters_is_utf16() {
    let plist = where_froms_plist("\u{e9}");
    assert_eq!(&plist[10..13], &[0x61, 0x00, 0xE9]);
    let plist = where_froms_plist("\u{1f4c4}");
    // A surrogate pair counts as two units.
    assert_eq!(&plist[10..15], &[0x62, 0xD8, 0x3D, 0xDC, 0xC4]);
}

/// `plutil` reads the bytes back as the system does.
#[test]
fn the_system_reads_the_plist_as_an_array_of_the_label() {
    let scratch = Scratch::new("plist");
    for label in [
        "EPSON ES-C320W",
        "A much longer scanner name than fifteen",
        "Caf\u{e9}",
    ] {
        let path = scratch.path("where.plist");
        fs::write(&path, where_froms_plist(label)).unwrap();
        let out = Command::new("/usr/bin/plutil")
            .args(["-convert", "json", "-o", "-", "--"])
            .arg(&path)
            .stdout(Stdio::piped())
            .output()
            .expect("plutil runs");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(parsed, serde_json::json!([label]));
        fs::remove_file(&path).unwrap();
    }
}

#[test]
fn the_label_is_the_make_and_the_product_the_scanner_reported() {
    assert_eq!(scanner_label("ES-C320W").as_deref(), Some("EPSON ES-C320W"));
    assert_eq!(
        scanner_label("EPSON ES-C320W").as_deref(),
        Some("EPSON ES-C320W")
    );
    assert_eq!(
        scanner_label("  ES-C320W \n").as_deref(),
        Some("EPSON ES-C320W")
    );
    assert_eq!(scanner_label(""), None);
    assert_eq!(scanner_label("   "), None);
    assert_eq!(scanner_label(&"X".repeat(65)), None);
    // Control characters and non-ASCII are dropped, not passed on.
    assert_eq!(
        scanner_label("ES\u{7}-C\u{e9}320W").as_deref(),
        Some("EPSON ES-C320W")
    );
}

#[test]
fn the_attribute_and_the_times_are_set_on_the_file() {
    fault::reset();
    let scratch = Scratch::new("apply");
    let path = scratch.path("doc.pdf");
    let file = File::create(&path).unwrap();
    let result = apply(
        &file,
        &FileMeta {
            scan_time: scan_time(),
            scanner: Some("EPSON ES-C320W"),
        },
    );
    assert_eq!(result, None);
    assert_eq!(
        xattr(&file, WHERE_FROMS).unwrap(),
        where_froms_plist("EPSON ES-C320W")
    );
    let meta = fs::metadata(&path).unwrap();
    let want = SystemTime::from(scan_time());
    assert_eq!(meta.modified().unwrap(), want);
    assert_eq!(meta.created().unwrap(), want);
    // The file is as it was otherwise: no other attribute, no tag.
    let mut names = vec![0_u8; 4096];
    let n = listxattr(&path, &mut names).unwrap();
    let names = String::from_utf8_lossy(&names[..n]).into_owned();
    assert_eq!(
        names
            .split('\0')
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>(),
        [WHERE_FROMS],
        "only the where-from"
    );
}

#[test]
fn an_unknown_scanner_sets_no_attribute_but_still_the_times() {
    fault::reset();
    let scratch = Scratch::new("noscanner");
    let path = scratch.path("doc.pdf");
    let file = File::create(&path).unwrap();
    assert_eq!(
        apply(
            &file,
            &FileMeta {
                scan_time: scan_time(),
                scanner: None,
            },
        ),
        None
    );
    assert_eq!(xattr(&file, WHERE_FROMS), None);
    assert_eq!(
        fs::metadata(&path).unwrap().modified().unwrap(),
        SystemTime::from(scan_time())
    );
}

#[test]
fn a_time_in_the_past_is_not_moved_forward_by_the_creation() {
    // The modification time earlier than the creation time would pull the
    // creation time back on macOS; both are the scan time, creation set
    // first, so neither is "now".
    fault::reset();
    let scratch = Scratch::new("past");
    let path = scratch.path("doc.pdf");
    let file = File::create(&path).unwrap();
    let long_ago = FixedOffset::east_opt(0)
        .unwrap()
        .with_ymd_and_hms(2001, 2, 3, 4, 5, 6)
        .unwrap();
    assert_eq!(
        apply(
            &file,
            &FileMeta {
                scan_time: long_ago,
                scanner: None,
            },
        ),
        None
    );
    let meta = fs::metadata(&path).unwrap();
    let want = SystemTime::UNIX_EPOCH + Duration::from_secs(long_ago.timestamp().unsigned_abs());
    assert_eq!(meta.created().unwrap(), want);
    assert_eq!(meta.modified().unwrap(), want);
}

#[test]
fn a_failure_to_set_the_attribute_is_said_in_one_line_and_the_times_are_still_set() {
    fault::reset();
    let scratch = Scratch::new("fail");
    let path = scratch.path("doc.pdf");
    let file = File::create(&path).unwrap();
    fault::fail_at(Point::FileMetadata, 0);
    let result = apply(
        &file,
        &FileMeta {
            scan_time: scan_time(),
            scanner: Some("EPSON ES-C320W"),
        },
    );
    fault::reset();
    let why = result.expect("a failure is reported");
    assert!(why.starts_with("where-from: "), "{why}");
    assert!(!why.contains('\n'), "{why}");
    assert!(!why.contains("doc.pdf"), "no path: {why}");
    assert_eq!(xattr(&file, WHERE_FROMS), None);
    assert_eq!(
        fs::metadata(&path).unwrap().modified().unwrap(),
        SystemTime::from(scan_time())
    );
}

#[test]
fn setting_the_attribute_again_replaces_the_value() {
    // Setting twice replaces: the second label wins.
    fault::reset();
    let scratch = Scratch::new("twice");
    let file = File::create(scratch.path("doc.pdf")).unwrap();
    for label in ["EPSON ES-C320W", "EPSON ES-C380W"] {
        assert_eq!(
            apply(
                &file,
                &FileMeta {
                    scan_time: scan_time(),
                    scanner: Some(label),
                },
            ),
            None
        );
    }
    assert_eq!(
        xattr(&file, WHERE_FROMS).unwrap(),
        where_froms_plist("EPSON ES-C380W")
    );
}
