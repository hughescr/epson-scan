//! The EXIF orientation tag of a JPEG file: read it, and write a copy of the
//! file that carries another value. Pure code on the file's bytes; the
//! entropy-coded image data is copied untouched.

use super::Orientation;

/// The TIFF tag number of the orientation.
const ORIENTATION_TAG: u16 = 0x0112;

/// A JPEG marker segment before the image data: its marker byte, where the
/// segment starts (at its `FF`) and its whole length in bytes.
#[derive(Clone, Copy, Debug)]
struct Segment {
    marker: u8,
    start: usize,
    len: usize,
}

/// The marker segments of `jpeg` from the first after the start-of-image
/// marker up to (not including) the start of scan, or `None` if the file
/// does not begin with a start-of-image marker or a segment runs past the
/// end.
fn segments(jpeg: &[u8]) -> Option<Vec<Segment>> {
    if jpeg.get(..2)? != [0xFF, 0xD8] {
        return None;
    }
    let mut at = 2;
    let mut found = Vec::new();
    loop {
        // Fill bytes (`FF`) may come before a marker.
        if *jpeg.get(at)? != 0xFF {
            return None;
        }
        let mut marker_at = at;
        while *jpeg.get(marker_at + 1)? == 0xFF {
            marker_at += 1;
        }
        let marker = *jpeg.get(marker_at + 1)?;
        match marker {
            // Start of scan or end of image: the header is over.
            0xDA | 0xD9 => return Some(found),
            // Markers without a length.
            0x01 | 0xD0..=0xD7 => {
                at = marker_at + 2;
            }
            _ => {
                let len = usize::from(u16::from_be_bytes([
                    *jpeg.get(marker_at + 2)?,
                    *jpeg.get(marker_at + 3)?,
                ]));
                if len < 2 || marker_at + 2 + len > jpeg.len() {
                    return None;
                }
                found.push(Segment {
                    marker,
                    start: marker_at,
                    len: 2 + len,
                });
                at = marker_at + 2 + len;
            }
        }
    }
}

/// Whether `segment` is an EXIF segment (APP1 starting `Exif\0\0`).
fn is_exif(jpeg: &[u8], segment: Segment) -> bool {
    segment.marker == 0xE1 && jpeg.get(segment.start + 4..segment.start + 10) == Some(b"Exif\0\0")
}

/// Where the orientation value of the EXIF segment `segment` is (its first
/// byte in the file), and the TIFF data's byte order (`true`: little
/// endian), if its first image file directory has an orientation entry of
/// one SHORT.
fn orientation_entry(jpeg: &[u8], segment: Segment) -> Option<(usize, bool)> {
    let tiff_start = segment.start + 10;
    let tiff = jpeg.get(tiff_start..segment.start + segment.len)?;
    let little = match tiff.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |at: usize| -> Option<u16> {
        let b = [*tiff.get(at)?, *tiff.get(at + 1)?];
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let u32_at = |at: usize| -> Option<u32> {
        let b = [
            *tiff.get(at)?,
            *tiff.get(at + 1)?,
            *tiff.get(at + 2)?,
            *tiff.get(at + 3)?,
        ];
        Some(if little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    if u16_at(2)? != 42 {
        return None;
    }
    let ifd = usize::try_from(u32_at(4)?).ok()?;
    let count = usize::from(u16_at(ifd)?);
    (0..count).find_map(|n| {
        let entry = ifd + 2 + 12 * n;
        let is_orientation =
            u16_at(entry)? == ORIENTATION_TAG && u16_at(entry + 2)? == 3 && u32_at(entry + 4)? == 1;
        // The value must lie inside the segment too: a segment cut short
        // after the entry's count would otherwise point into the next one.
        u16_at(entry + 8)?;
        is_orientation.then_some((tiff_start + entry + 8, little))
    })
}

/// The orientation tag value of `jpeg`'s first EXIF segment, if it has one
/// (any number; [`Orientation::from_tag`] says if it is valid).
#[must_use]
pub fn read(jpeg: &[u8]) -> Option<u16> {
    let segment = segments(jpeg)?.into_iter().find(|s| is_exif(jpeg, *s))?;
    let (at, little) = orientation_entry(jpeg, segment)?;
    let b = [*jpeg.get(at)?, *jpeg.get(at + 1)?];
    Some(if little {
        u16::from_le_bytes(b)
    } else {
        u16::from_be_bytes(b)
    })
}

/// A minimal EXIF segment that holds only the orientation `to`.
fn segment_for(to: Orientation) -> [u8; 36] {
    let mut s = [0_u8; 36];
    // APP1, length 34 (the length field, the identifier, the TIFF header,
    // one entry and the next-directory offset).
    s[..4].copy_from_slice(&[0xFF, 0xE1, 0x00, 0x22]);
    s[4..10].copy_from_slice(b"Exif\0\0");
    // Little-endian TIFF header, first directory at offset 8.
    s[10..18].copy_from_slice(&[b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0]);
    // One entry: tag 0x0112, type SHORT, count 1, the value.
    s[18..20].copy_from_slice(&[1, 0]);
    s[20..28].copy_from_slice(&[0x12, 0x01, 3, 0, 1, 0, 0, 0]);
    s[28..30].copy_from_slice(&to.tag().to_le_bytes());
    // The value's two spare bytes and no next directory stay zero.
    s
}

/// A copy of `jpeg` whose EXIF orientation is `to`, or `None` if `jpeg` is
/// not a JPEG whose header can be walked. The image data is not touched:
///
/// - if the first EXIF segment has an orientation entry, its value is
///   changed in place;
/// - otherwise a minimal EXIF segment with only the orientation is put
///   first (after a JFIF segment that starts the file), and any EXIF
///   segment the file had is kept as an application segment no reader
///   takes for EXIF (marker APP15), so that only one orientation is read.
#[must_use]
pub fn retag(jpeg: &[u8], to: Orientation) -> Option<Vec<u8>> {
    let segments = segments(jpeg)?;
    let first_exif = segments.iter().copied().find(|s| is_exif(jpeg, *s));
    if let Some((at, little)) = first_exif.and_then(|s| orientation_entry(jpeg, s)) {
        let mut out = jpeg.to_vec();
        let value = if little {
            to.tag().to_le_bytes()
        } else {
            to.tag().to_be_bytes()
        };
        out[at..at + 2].copy_from_slice(&value);
        return Some(out);
    }
    let insert_at = match segments.first() {
        Some(s) if s.marker == 0xE0 => s.start + s.len,
        _ => 2,
    };
    let mut out = Vec::with_capacity(jpeg.len() + 36);
    out.extend_from_slice(&jpeg[..insert_at]);
    out.extend_from_slice(&segment_for(to));
    out.extend_from_slice(&jpeg[insert_at..]);
    for s in segments.iter().filter(|s| is_exif(jpeg, **s)) {
        // Its marker byte, shifted when the new segment went before it.
        let at = s.start + 1 + if s.start >= insert_at { 36 } else { 0 };
        out[at] = 0xEF;
    }
    Some(out)
}
