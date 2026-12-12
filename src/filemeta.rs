//! Metadata on the published file itself: an extended attribute and the
//! file's times, which Finder and Spotlight read.
//!
//! * `com.apple.metadata:kMDItemWhereFroms`: a binary property list holding an
//!   array of one string, the scanner's make and model as the scanner
//!   reported them (`EPSON ES-C320W`). Spotlight shows it as "Where from".
//!   It is left out when the model is not known (a document made by
//!   `scand process` from image files, or by a job whose scanner did not
//!   answer). Never an address, a serial number or a host name.
//! * The file's creation and modification times are the scan time.
//!
//! There is no Finder tag.
//!
//! [`apply`] works on the open staging file, before it is renamed to its
//! final name: the file then appears complete, with its metadata, and nobody
//! can swap the path between the publish and the call. A failure to set any of
//! it is reported to the caller as one line of text that holds no document
//! text and no path; the caller logs it and publishes anyway.

use std::fs::{File, FileTimes};
use std::os::macos::fs::FileTimesExt;
use std::time::SystemTime;

use chrono::{DateTime, FixedOffset};
use rustix::fs::{XattrFlags, fsetxattr};

use crate::publish::fault;

/// The extended attribute Spotlight reads as `kMDItemWhereFroms`.
pub const WHERE_FROMS: &str = "com.apple.metadata:kMDItemWhereFroms";

/// The longest scanner label recorded, in characters.
pub const MAX_LABEL_CHARS: usize = 64;

/// What is set on the file.
#[derive(Debug, Clone, Copy)]
pub struct FileMeta<'a> {
    /// The scan time: the file's creation and modification time.
    pub scan_time: DateTime<FixedOffset>,
    /// The scanner's make and model, if known.
    pub scanner: Option<&'a str>,
}

/// The label that names the scanner in `kMDItemWhereFroms`: the product the
/// scanner reported, prefixed with the make (Epson) unless it already starts
/// with it. `None` for nothing usable: empty, or too long to be a model name.
#[must_use]
pub fn scanner_label(product: &str) -> Option<String> {
    let product: String = product
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .collect();
    let product = product.split_whitespace().collect::<Vec<_>>().join(" ");
    if product.is_empty() || product.chars().count() > MAX_LABEL_CHARS {
        return None;
    }
    if product.to_ascii_uppercase().starts_with("EPSON") {
        Some(product)
    } else {
        Some(format!("EPSON {product}"))
    }
}

/// The bytes of a binary property list (`bplist00`) that is an array of the
/// one string `value`.
///
/// Layout: the header, the array object (marker `0xA1`, one object reference),
/// the string object (ASCII, or UTF-16BE for anything else), the offset table
/// and the 32-byte trailer.
#[must_use]
pub fn where_froms_plist(value: &str) -> Vec<u8> {
    let mut out = b"bplist00".to_vec();
    let array_offset = out.len();
    // An array of one element: object number 1.
    out.extend_from_slice(&[0xA1, 0x01]);
    let string_offset = out.len();
    if value.is_ascii() {
        push_marker(&mut out, 0x50, value.len());
        out.extend_from_slice(value.as_bytes());
    } else {
        let units: Vec<u16> = value.encode_utf16().collect();
        push_marker(&mut out, 0x60, units.len());
        for unit in units {
            out.extend_from_slice(&unit.to_be_bytes());
        }
    }
    let table_offset = out.len();
    let width: usize = match string_offset {
        0..=0xFF => 1,
        0x100..=0xFFFF => 2,
        _ => 4,
    };
    for offset in [array_offset, string_offset] {
        out.extend_from_slice(&offset.to_be_bytes()[8 - width..]);
    }
    // The trailer: five unused bytes, the sort version, the width of an
    // offset and of an object reference, the object count, the top object
    // and the offset table's offset.
    out.extend_from_slice(&[0; 5]);
    out.push(0);
    out.push(u8::try_from(width).unwrap_or(1));
    out.push(1);
    out.extend_from_slice(&2_u64.to_be_bytes());
    out.extend_from_slice(&0_u64.to_be_bytes());
    out.extend_from_slice(&(table_offset as u64).to_be_bytes());
    out
}

/// A string object's marker byte, with its length in the low nibble if that
/// is under 15, else `0xF` followed by an integer object.
fn push_marker(out: &mut Vec<u8>, kind: u8, len: usize) {
    if len < 15 {
        out.push(kind | u8::try_from(len).unwrap_or(0));
        return;
    }
    out.push(kind | 0x0F);
    match len {
        0..=0xFF => out.extend_from_slice(&[0x10, u8::try_from(len).unwrap_or(0)]),
        0x100..=0xFFFF => {
            out.push(0x11);
            out.extend_from_slice(&u16::try_from(len).unwrap_or(0).to_be_bytes());
        }
        _ => {
            out.push(0x12);
            out.extend_from_slice(&u32::try_from(len).unwrap_or(0).to_be_bytes());
        }
    }
}

/// Set the attribute and the times on `file`. Everything is tried; the result
/// names what failed and why, in one line (the system's error text; no path,
/// no document text), or is `None`.
#[must_use]
pub fn apply(file: &File, meta: &FileMeta<'_>) -> Option<String> {
    let mut failed: Vec<String> = Vec::new();
    if let Some(scanner) = meta.scanner {
        let plist = where_froms_plist(scanner);
        let result = fault::hit(fault::Point::FileMetadata).and_then(|()| {
            fsetxattr(file, WHERE_FROMS, &plist, XattrFlags::empty()).map_err(std::io::Error::from)
        });
        if let Err(e) = result {
            failed.push(format!("where-from: {e}"));
        }
    }
    let time = SystemTime::from(meta.scan_time);
    let times = FileTimes::new().set_created(time).set_modified(time);
    // The creation time first: on macOS a modification time earlier than the
    // creation time moves the creation time back to it, so both are set in one
    // call, creation first.
    if let Err(e) = file.set_times(times) {
        failed.push(format!("times: {e}"));
    }
    (!failed.is_empty()).then(|| failed.join("; "))
}

#[cfg(test)]
mod tests;
