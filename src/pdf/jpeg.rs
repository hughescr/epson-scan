//! A minimal JPEG frame-header reader.
//!
//! The PDF writer embeds a page's JPEG untouched (`DCTDecode`), so all it needs
//! from the file is the image size and the component count. This parser walks
//! the marker segments up to the first start-of-frame (SOF) marker and never
//! decodes entropy-coded data. It never panics: every length is checked
//! against the remaining input before it is used.

use std::error::Error;
use std::fmt;

/// How the frame's DCT data are coded, from the SOF marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Process {
    /// SOF0: baseline sequential DCT, Huffman coding.
    Baseline,
    /// SOF1: extended sequential DCT, Huffman coding.
    ExtendedSequential,
    /// SOF2: progressive DCT, Huffman coding.
    Progressive,
    /// Any other SOF marker (lossless, hierarchical, arithmetic coding). The
    /// byte is the marker's second byte (for example `0xC3`). PDF's
    /// `DCTDecode` cannot decode these.
    Other(u8),
}

/// What the writer needs to know about a JPEG file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Info {
    /// Width in pixels (never zero).
    pub width: u32,
    /// Height in pixels (never zero).
    pub height: u32,
    /// Colour components: 1 (grey), 3 (YCbCr/RGB), 4 (CMYK/YCCK) …
    pub components: u8,
    /// Bits per sample, 8 for everything the scanner makes.
    pub precision: u8,
    /// The coding process, from the SOF marker.
    pub process: Process,
}

/// Why a byte string is not a JPEG this crate can embed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JpegError {
    /// The data do not start with the SOI marker `FF D8`.
    NotJpeg,
    /// The data end inside a marker or segment, or before any frame header.
    Truncated,
    /// A segment length is below 2 (the length field itself) or inconsistent
    /// with its contents. `marker` is the marker's second byte, `offset` the
    /// position of the marker's `FF`.
    BadSegmentLength {
        /// Second byte of the marker.
        marker: u8,
        /// Offset of the marker's leading `FF` byte.
        offset: usize,
    },
    /// Bytes that are not a marker where one was required (a segment length
    /// that lied, or garbage between segments).
    BadMarker {
        /// The offending byte pair's first byte.
        byte: u8,
        /// Its offset.
        offset: usize,
    },
    /// Start-of-scan or end-of-image arrived before any frame header.
    NoFrameHeader,
    /// The frame header declares a zero width, a zero height (a height given
    /// later by a DNL marker is not supported) or zero components.
    ZeroDimension,
}

impl fmt::Display for JpegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotJpeg => write!(f, "not a JPEG: missing the FF D8 start marker"),
            Self::Truncated => write!(f, "JPEG data end before the frame header"),
            Self::BadSegmentLength { marker, offset } => write!(
                f,
                "JPEG segment FF {marker:02X} at offset {offset} has an invalid length"
            ),
            Self::BadMarker { byte, offset } => write!(
                f,
                "JPEG has byte {byte:#04X} at offset {offset} where a marker was expected"
            ),
            Self::NoFrameHeader => write!(f, "JPEG has no frame header before its scan data"),
            Self::ZeroDimension => write!(f, "JPEG frame header declares a zero dimension"),
        }
    }
}

impl Error for JpegError {}

/// Read the size and component count from a JPEG's frame header.
///
/// # Errors
///
/// [`JpegError`] if the data are not a JPEG, end early, or carry a marker
/// whose length does not fit.
pub fn parse_header(data: &[u8]) -> Result<Info, JpegError> {
    if !data.starts_with(&[0xFF, 0xD8]) {
        return Err(JpegError::NotJpeg);
    }
    let mut pos = 2;
    loop {
        // A marker is FF, any number of FF fill bytes, then the marker code.
        match data.get(pos) {
            None => return Err(JpegError::Truncated),
            Some(&0xFF) => {}
            Some(&byte) => return Err(JpegError::BadMarker { byte, offset: pos }),
        }
        while data.get(pos + 1) == Some(&0xFF) {
            pos += 1;
        }
        let Some(&marker) = data.get(pos + 1) else {
            return Err(JpegError::Truncated);
        };
        match marker {
            // Byte stuffing is only legal inside entropy-coded data.
            0x00 => {
                return Err(JpegError::BadMarker {
                    byte: marker,
                    offset: pos + 1,
                });
            }
            // Standalone markers (TEM, RSTn, a stray SOI) carry no length.
            0x01 | 0xD0..=0xD8 => {
                pos += 2;
                continue;
            }
            // EOI or SOS before any SOF: there is no frame to describe.
            0xD9 | 0xDA => return Err(JpegError::NoFrameHeader),
            _ => {}
        }
        let (Some(&hi), Some(&lo)) = (data.get(pos + 2), data.get(pos + 3)) else {
            return Err(JpegError::Truncated);
        };
        let len = usize::from(u16::from_be_bytes([hi, lo]));
        if len < 2 {
            return Err(JpegError::BadSegmentLength {
                marker,
                offset: pos,
            });
        }
        let Some(segment) = data.get(pos + 2..pos + 2 + len) else {
            return Err(JpegError::Truncated);
        };
        // SOF0..SOF15, except DHT (C4), JPG (C8) and DAC (CC).
        if matches!(marker, 0xC0..=0xCF) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            return parse_frame(marker, pos, segment);
        }
        pos += 2 + len;
    }
}

/// Parse a SOF segment. `segment` starts at the length field.
fn parse_frame(marker: u8, offset: usize, segment: &[u8]) -> Result<Info, JpegError> {
    let bad_length = JpegError::BadSegmentLength { marker, offset };
    // length(2) precision(1) height(2) width(2) components(1), then 3 bytes
    // per component.
    let &[_, _, precision, h_hi, h_lo, w_hi, w_lo, components, ..] = segment else {
        return Err(bad_length);
    };
    if segment.len() < 8 + 3 * usize::from(components) {
        return Err(bad_length);
    }
    let width = u32::from(u16::from_be_bytes([w_hi, w_lo]));
    let height = u32::from(u16::from_be_bytes([h_hi, h_lo]));
    if width == 0 || height == 0 || components == 0 {
        return Err(JpegError::ZeroDimension);
    }
    let process = match marker {
        0xC0 => Process::Baseline,
        0xC1 => Process::ExtendedSequential,
        0xC2 => Process::Progressive,
        other => Process::Other(other),
    };
    Ok(Info {
        width,
        height,
        components,
        precision,
        process,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASELINE: &[u8] = include_bytes!("../../tests/fixtures/tiny-baseline.jpg");
    const PROGRESSIVE: &[u8] = include_bytes!("../../tests/fixtures/tiny-progressive.jpg");
    const GRAY: &[u8] = include_bytes!("../../tests/fixtures/tiny-gray.jpg");

    /// A synthetic JPEG: SOI, the given raw segments, then a SOF0 for
    /// `w` x `h` with `n` components, then SOS.
    fn synth(segments: &[&[u8]], sof: &[u8]) -> Vec<u8> {
        let mut v = vec![0xFF, 0xD8];
        for s in segments {
            v.extend_from_slice(s);
        }
        v.extend_from_slice(sof);
        v.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x02]);
        v
    }

    /// SOF0 segment: 8-bit, 5 rows by 7 columns... as bytes, 1 component.
    const SOF0_7X5_GRAY: &[u8] = &[
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x05, 0x00, 0x07, 0x01, 0x01, 0x11, 0x00,
    ];

    #[test]
    fn baseline_fixture_has_known_size_and_three_components() {
        let info = parse_header(BASELINE).unwrap();
        assert_eq!(
            info,
            Info {
                width: 40,
                height: 30,
                components: 3,
                precision: 8,
                process: Process::Baseline
            }
        );
    }

    #[test]
    fn progressive_fixture_is_reported_as_progressive() {
        let info = parse_header(PROGRESSIVE).unwrap();
        assert_eq!((info.width, info.height, info.components), (40, 30, 3));
        assert_eq!(info.process, Process::Progressive);
    }

    #[test]
    fn grey_fixture_has_one_component() {
        let info = parse_header(GRAY).unwrap();
        assert_eq!((info.width, info.height, info.components), (24, 16, 1));
    }

    #[test]
    fn width_and_height_are_not_swapped() {
        let info = parse_header(&synth(&[], SOF0_7X5_GRAY)).unwrap();
        assert_eq!((info.width, info.height), (7, 5));
    }

    #[test]
    fn dimensions_above_255_use_both_bytes() {
        // 0x0C80 = 3200 rows, 0x0960 = 2400 columns.
        let sof = [
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x0C, 0x80, 0x09, 0x60, 0x01, 0x01, 0x11, 0x00,
        ];
        let info = parse_header(&synth(&[], &sof)).unwrap();
        assert_eq!((info.width, info.height), (2400, 3200));
    }

    #[test]
    fn other_sof_markers_are_reported_not_rejected() {
        let mut sof = SOF0_7X5_GRAY.to_vec();
        sof[1] = 0xC3; // lossless
        assert_eq!(
            parse_header(&synth(&[], &sof)).unwrap().process,
            Process::Other(0xC3)
        );
        sof[1] = 0xC1;
        assert_eq!(
            parse_header(&synth(&[], &sof)).unwrap().process,
            Process::ExtendedSequential
        );
    }

    #[test]
    fn non_jpeg_input_is_rejected_with_not_jpeg() {
        assert_eq!(parse_header(b""), Err(JpegError::NotJpeg));
        assert_eq!(parse_header(&[0xFF]), Err(JpegError::NotJpeg));
        assert_eq!(
            parse_header(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"),
            Err(JpegError::NotJpeg)
        );
        assert_eq!(parse_header(b"hello, world"), Err(JpegError::NotJpeg));
    }

    #[test]
    fn truncated_fixture_is_rejected_at_every_cut_before_the_frame_header() {
        // The SOF0 marker of the baseline fixture; everything shorter than
        // the end of that segment must fail with Truncated (past SOI).
        let sof_at = BASELINE.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        let sof_end = sof_at + 2 + 17; // marker + length 17 (3 components)
        for cut in 2..sof_end {
            assert_eq!(
                parse_header(&BASELINE[..cut]),
                Err(JpegError::Truncated),
                "cut at {cut}"
            );
        }
        assert!(parse_header(&BASELINE[..sof_end]).is_ok());
    }

    #[test]
    fn every_prefix_and_corruption_of_the_fixtures_returns_without_panicking() {
        for data in [BASELINE, PROGRESSIVE, GRAY] {
            for cut in 0..data.len() {
                let _ = parse_header(&data[..cut]);
            }
            for i in 0..data.len().min(120) {
                let mut v = data.to_vec();
                v[i] ^= 0xFF;
                let _ = parse_header(&v);
                v[i] = 0x00;
                let _ = parse_header(&v);
            }
        }
    }

    #[test]
    fn segment_length_running_past_the_data_is_truncated() {
        // APP0 claims 0xFFFF bytes but only 4 follow.
        let data = [0xFF, 0xD8, 0xFF, 0xE0, 0xFF, 0xFF, 1, 2, 3, 4];
        assert_eq!(parse_header(&data), Err(JpegError::Truncated));
    }

    #[test]
    fn segment_length_below_two_is_a_bad_length() {
        for len in [0u8, 1] {
            let data = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, len, 0, 0, 0, 0];
            assert_eq!(
                parse_header(&data),
                Err(JpegError::BadSegmentLength {
                    marker: 0xE0,
                    offset: 2
                })
            );
        }
    }

    #[test]
    fn segment_length_too_short_lands_on_garbage_and_is_a_bad_marker() {
        // APP0 claims length 4 (2 payload bytes) but carries 6; the 3rd
        // payload byte is not FF so the parser lands on garbage.
        let mut data = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x41, 0x42, 0x43, 0x44];
        data.extend_from_slice(SOF0_7X5_GRAY);
        assert_eq!(
            parse_header(&data),
            Err(JpegError::BadMarker {
                byte: 0x43,
                offset: 8
            })
        );
    }

    #[test]
    fn sof_bytes_inside_another_segment_are_skipped_by_length() {
        // An APP1 whose payload contains FF C0 (as an embedded thumbnail
        // would) must not be taken for the frame header.
        let fake = [
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x63, 0x00, 0x63, 0x01, 0x01, 0x11, 0x00,
        ];
        let mut app1 = vec![0xFF, 0xE1, 0x00, u8::try_from(fake.len() + 2).unwrap()];
        app1.extend_from_slice(&fake);
        let info = parse_header(&synth(&[&app1], SOF0_7X5_GRAY)).unwrap();
        assert_eq!((info.width, info.height), (7, 5));
    }

    #[test]
    fn fill_bytes_before_a_marker_are_allowed() {
        let mut data = vec![0xFF, 0xD8, 0xFF, 0xFF, 0xFF];
        data.extend_from_slice(SOF0_7X5_GRAY);
        assert_eq!(parse_header(&data).unwrap().width, 7);
    }

    #[test]
    fn scan_or_end_of_image_before_a_frame_header_is_an_error() {
        assert_eq!(
            parse_header(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02]),
            Err(JpegError::NoFrameHeader)
        );
        assert_eq!(
            parse_header(&[0xFF, 0xD8, 0xFF, 0xD9]),
            Err(JpegError::NoFrameHeader)
        );
    }

    #[test]
    fn zero_dimensions_or_zero_components_are_rejected() {
        let zeroed = |at: &[usize]| {
            let mut sof = SOF0_7X5_GRAY.to_vec();
            for &i in at {
                sof[i] = 0;
            }
            parse_header(&synth(&[], &sof))
        };
        // Height (both bytes), width (both bytes), component count.
        assert_eq!(zeroed(&[5, 6]), Err(JpegError::ZeroDimension));
        assert_eq!(zeroed(&[7, 8]), Err(JpegError::ZeroDimension));
        assert_eq!(zeroed(&[9]), Err(JpegError::ZeroDimension));
    }

    #[test]
    fn frame_header_shorter_than_its_component_count_is_a_bad_length() {
        // Says 3 components but the segment is only long enough for 1.
        let mut sof = SOF0_7X5_GRAY.to_vec();
        sof[9] = 3;
        assert_eq!(
            parse_header(&synth(&[], &sof)),
            Err(JpegError::BadSegmentLength {
                marker: 0xC0,
                offset: 2
            })
        );
    }
}
