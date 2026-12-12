//! The edges of the ink: soft masks.
//!
//! A scanned stroke has a dark core and a rim of pixels part ink, part
//! paper. A 1-bit stencil filled with one flat colour draws every rim pixel
//! as either all ink or all paper: stair-stepped edges, strokes a little
//! heavier, thin strokes uneven, and thin grey strokes as dark as the
//! thickest. A [`Coverage`] keeps each pixel's share of its ink instead,
//! measured on the scan (how far its luminance has gone from the background
//! towards the ink's), in a few levels, coded with Flate; the PDF paints
//! the ink's colour through it as a soft mask (`/SMask`).

use std::io::{Read as _, Write as _};

/// A soft mask over a rectangle of the page: one value a page pixel, from 0
/// (none of the ink) to `max` (all of it).
#[derive(Clone, PartialEq, Eq)]
pub struct Coverage {
    /// Left edge on the page, in pixels.
    pub x: usize,
    /// Top edge on the page, in pixels.
    pub y: usize,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// The value standing for full ink: `2^bits - 1`.
    pub max: u8,
    /// One value a pixel, row by row.
    pub values: Vec<u8>,
}

/// Size only.
impl std::fmt::Debug for Coverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Coverage({}x{} at {},{}, max {})",
            self.width, self.height, self.x, self.y, self.max
        )
    }
}

impl Coverage {
    /// An empty mask of `bits` bits a value (1, 2, 4 or 8), `width` x
    /// `height` from `(x, y)`.
    #[must_use]
    pub fn new(x: usize, y: usize, width: usize, height: usize, bits: u8) -> Self {
        Self {
            x,
            y,
            width,
            height,
            max: u8::try_from((1_u16 << bits) - 1).unwrap_or(u8::MAX),
            values: vec![0; width * height],
        }
    }

    /// Bits a value.
    #[must_use]
    pub fn bits(&self) -> u8 {
        match self.max {
            1 => 1,
            3 => 2,
            15 => 4,
            _ => 8,
        }
    }

    /// Whether no pixel takes any of the ink.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.iter().all(|&v| v == 0)
    }

    /// The values packed `bits` to a sample, rows padded to whole bytes,
    /// most significant first (as a PDF image's samples), then coded with
    /// Flate (zlib), best compression. (PNG predictors make these masks
    /// larger, and eight bits a sample too: measured on four pages.)
    #[must_use]
    pub fn flate(&self) -> Vec<u8> {
        let bits = usize::from(self.bits());
        let stride = (self.width * bits).div_ceil(8);
        let mut packed = vec![0_u8; stride * self.height];
        for (y, row) in self.values.chunks_exact(self.width.max(1)).enumerate() {
            let out = &mut packed[y * stride..(y + 1) * stride];
            for (x, &v) in row.iter().enumerate() {
                let bit = x * bits;
                out[bit / 8] |= (v & self.max) << (8 - bits - bit % 8);
            }
        }
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
        // Writing to a Vec cannot fail.
        let _ = z.write_all(&packed);
        z.finish().unwrap_or_default()
    }

    /// The mask of [`Coverage::flate`]'s data, placed `width` x `height` from
    /// `(x, y)`: `None` when the data do not inflate to exactly a mask of
    /// that size of `bits` bits.
    #[must_use]
    pub fn inflate(
        data: &[u8],
        (x, y, width, height): (usize, usize, usize, usize),
        bits: u8,
    ) -> Option<Self> {
        if !matches!(bits, 1 | 2 | 4 | 8) {
            return None;
        }
        let b = usize::from(bits);
        let stride = (width * b).div_ceil(8);
        let want = stride.checked_mul(height)?;
        let mut packed = Vec::with_capacity(want);
        flate2::read::ZlibDecoder::new(data)
            .take(u64::try_from(want).ok()? + 1)
            .read_to_end(&mut packed)
            .ok()?;
        if packed.len() != want {
            return None;
        }
        let mut out = Self::new(x, y, width, height, bits);
        let max = out.max;
        for (r, row) in packed.chunks_exact(stride.max(1)).enumerate().take(height) {
            for c in 0..width {
                let bit = c * b;
                out.values[r * width + c] = (row[bit / 8] >> (8 - b - bit % 8)) & max;
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_packs_and_inflates_to_itself_at_every_depth() {
        for bits in [1_u8, 2, 4, 8] {
            let mut c = Coverage::new(7, 9, 13, 5, bits);
            for (i, v) in c.values.iter_mut().enumerate() {
                *v = u8::try_from(i * 7 % 256).unwrap() & c.max;
            }
            let data = c.flate();
            let back = Coverage::inflate(&data, (7, 9, 13, 5), bits).unwrap();
            assert_eq!(back, c, "{bits} bits");
            assert!(Coverage::inflate(&data, (7, 9, 13, 6), bits).is_none());
            assert!(Coverage::inflate(&data, (7, 9, 30, 5), bits).is_none());
        }
        assert!(Coverage::inflate(&[], (0, 0, 1, 1), 3).is_none());
        // Samples run across rows padded to whole bytes, the first in the
        // high bits: 4 bits, 3 wide.
        let mut c = Coverage::new(0, 0, 3, 2, 4);
        c.values = vec![1, 2, 3, 4, 5, 6];
        let mut packed = Vec::new();
        flate2::read::ZlibDecoder::new(&c.flate()[..])
            .read_to_end(&mut packed)
            .unwrap();
        assert_eq!(packed, [0x12, 0x30, 0x45, 0x60]);
    }
}
