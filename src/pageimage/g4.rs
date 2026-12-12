//! CCITT Group 4 (ITU-T T.6) coding of a 1-bit image, for PDF's
//! `CCITTFaxDecode` filter with `/K -1`.
//!
//! The encoder is the standard's two-dimensional coding: each row is coded
//! against the row above it (an imaginary white row above the first) with
//! the pass, vertical and horizontal modes, and the data end with the
//! end-of-facsimile-block code (two EOLs). Black pixels are ink (PDF's
//! default `/BlackIs1 false`: a black pixel decodes to 0, which an image
//! mask paints). The coding is lossless; [`decode`] inverts it, and the page
//! encoder decodes every stencil it writes and compares it with the original
//! before the page is used ([`super::layered`]).
//!
//! The code tables are those of T.4 (terminating codes 0 to 63, make-up codes
//! 64 to 1728 per colour, and the shared extended make-up codes 1792 to
//! 2560; a longer run takes several make-up codes). The tests check the
//! output bit for bit against libtiff's Group 4 coder on two vectors: a small
//! pattern of short runs in every mode, and a 6000-pixel-wide bitmap with
//! runs of 64 and more, 1728 and more, and past 2560 in both colours.

use super::raster::Bitmap;

/// One code: its bits, right-aligned, and how many there are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Code {
    bits: u16,
    len: u8,
}

/// A code from its written form (`"0111"`).
const fn code(text: &str) -> Code {
    let bytes = text.as_bytes();
    let mut bits = 0_u16;
    let mut i = 0;
    while i < bytes.len() {
        bits = (bits << 1) | (bytes[i] - b'0') as u16;
        i += 1;
    }
    Code {
        bits,
        #[allow(clippy::cast_possible_truncation)]
        len: bytes.len() as u8,
    }
}

/// White terminating codes, run lengths 0 to 63.
const WHITE_TERM: [Code; 64] = [
    code("00110101"),
    code("000111"),
    code("0111"),
    code("1000"),
    code("1011"),
    code("1100"),
    code("1110"),
    code("1111"),
    code("10011"),
    code("10100"),
    code("00111"),
    code("01000"),
    code("001000"),
    code("000011"),
    code("110100"),
    code("110101"),
    code("101010"),
    code("101011"),
    code("0100111"),
    code("0001100"),
    code("0001000"),
    code("0010111"),
    code("0000011"),
    code("0000100"),
    code("0101000"),
    code("0101011"),
    code("0010011"),
    code("0100100"),
    code("0011000"),
    code("00000010"),
    code("00000011"),
    code("00011010"),
    code("00011011"),
    code("00010010"),
    code("00010011"),
    code("00010100"),
    code("00010101"),
    code("00010110"),
    code("00010111"),
    code("00101000"),
    code("00101001"),
    code("00101010"),
    code("00101011"),
    code("00101100"),
    code("00101101"),
    code("00000100"),
    code("00000101"),
    code("00001010"),
    code("00001011"),
    code("01010010"),
    code("01010011"),
    code("01010100"),
    code("01010101"),
    code("00100100"),
    code("00100101"),
    code("01011000"),
    code("01011001"),
    code("01011010"),
    code("01011011"),
    code("01001010"),
    code("01001011"),
    code("00110010"),
    code("00110011"),
    code("00110100"),
];

/// White make-up codes, run lengths 64 to 1728 in steps of 64.
const WHITE_MAKEUP: [Code; 27] = [
    code("11011"),
    code("10010"),
    code("010111"),
    code("0110111"),
    code("00110110"),
    code("00110111"),
    code("01100100"),
    code("01100101"),
    code("01101000"),
    code("01100111"),
    code("011001100"),
    code("011001101"),
    code("011010010"),
    code("011010011"),
    code("011010100"),
    code("011010101"),
    code("011010110"),
    code("011010111"),
    code("011011000"),
    code("011011001"),
    code("011011010"),
    code("011011011"),
    code("010011000"),
    code("010011001"),
    code("010011010"),
    code("011000"),
    code("010011011"),
];

/// Black terminating codes, run lengths 0 to 63.
const BLACK_TERM: [Code; 64] = [
    code("0000110111"),
    code("010"),
    code("11"),
    code("10"),
    code("011"),
    code("0011"),
    code("0010"),
    code("00011"),
    code("000101"),
    code("000100"),
    code("0000100"),
    code("0000101"),
    code("0000111"),
    code("00000100"),
    code("00000111"),
    code("000011000"),
    code("0000010111"),
    code("0000011000"),
    code("0000001000"),
    code("00001100111"),
    code("00001101000"),
    code("00001101100"),
    code("00000110111"),
    code("00000101000"),
    code("00000010111"),
    code("00000011000"),
    code("000011001010"),
    code("000011001011"),
    code("000011001100"),
    code("000011001101"),
    code("000001101000"),
    code("000001101001"),
    code("000001101010"),
    code("000001101011"),
    code("000011010010"),
    code("000011010011"),
    code("000011010100"),
    code("000011010101"),
    code("000011010110"),
    code("000011010111"),
    code("000001101100"),
    code("000001101101"),
    code("000011011010"),
    code("000011011011"),
    code("000001010100"),
    code("000001010101"),
    code("000001010110"),
    code("000001010111"),
    code("000001100100"),
    code("000001100101"),
    code("000001010010"),
    code("000001010011"),
    code("000000100100"),
    code("000000110111"),
    code("000000111000"),
    code("000000100111"),
    code("000000101000"),
    code("000001011000"),
    code("000001011001"),
    code("000000101011"),
    code("000000101100"),
    code("000001011010"),
    code("000001100110"),
    code("000001100111"),
];

/// Black make-up codes, run lengths 64 to 1728 in steps of 64.
const BLACK_MAKEUP: [Code; 27] = [
    code("0000001111"),
    code("000011001000"),
    code("000011001001"),
    code("000001011011"),
    code("000000110011"),
    code("000000110100"),
    code("000000110101"),
    code("0000001101100"),
    code("0000001101101"),
    code("0000001001010"),
    code("0000001001011"),
    code("0000001001100"),
    code("0000001001101"),
    code("0000001110010"),
    code("0000001110011"),
    code("0000001110100"),
    code("0000001110101"),
    code("0000001110110"),
    code("0000001110111"),
    code("0000001010010"),
    code("0000001010011"),
    code("0000001010100"),
    code("0000001010101"),
    code("0000001011010"),
    code("0000001011011"),
    code("0000001100100"),
    code("0000001100101"),
];

/// Extended make-up codes of both colours, run lengths 1792 to 2560.
const EXTENDED_MAKEUP: [Code; 13] = [
    code("00000001000"),
    code("00000001100"),
    code("00000001101"),
    code("000000010010"),
    code("000000010011"),
    code("000000010100"),
    code("000000010101"),
    code("000000010110"),
    code("000000010111"),
    code("000000011100"),
    code("000000011101"),
    code("000000011110"),
    code("000000011111"),
];

const PASS: Code = code("0001");
const HORIZONTAL: Code = code("001");
/// Vertical modes by `a1 - b1 + 3`: VL3, VL2, VL1, V0, VR1, VR2, VR3.
const VERTICAL: [Code; 7] = [
    code("0000010"),
    code("000010"),
    code("010"),
    code("1"),
    code("011"),
    code("000011"),
    code("0000011"),
];
const EOL: Code = code("000000000001");

/// The longest run one make-up code covers.
const MAX_MAKEUP: u32 = 2560;

/// Appends codes to a byte vector, most significant bit first.
struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    used: u8,
}

impl BitWriter {
    fn new(capacity: usize) -> Self {
        Self {
            out: Vec::with_capacity(capacity),
            acc: 0,
            used: 0,
        }
    }

    fn put(&mut self, code: Code) {
        self.acc = (self.acc << code.len) | u32::from(code.bits);
        self.used += code.len;
        while self.used >= 8 {
            self.used -= 8;
            #[allow(clippy::cast_possible_truncation)]
            self.out.push((self.acc >> self.used) as u8);
        }
        self.acc &= (1 << self.used) - 1;
    }

    /// One run of `len` pixels of one colour: make-up codes, then a
    /// terminating code.
    fn run(&mut self, mut len: u32, black: bool) {
        let (term, makeup) = if black {
            (&BLACK_TERM, &BLACK_MAKEUP)
        } else {
            (&WHITE_TERM, &WHITE_MAKEUP)
        };
        while len >= 64 {
            let chunk = len.min(MAX_MAKEUP) / 64 * 64;
            let index = (chunk / 64) as usize;
            self.put(if index <= 27 {
                makeup[index - 1]
            } else {
                EXTENDED_MAKEUP[index - 28]
            });
            len -= chunk;
        }
        self.put(term[len as usize]);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            #[allow(clippy::cast_possible_truncation)]
            self.out.push((self.acc << (8 - self.used)) as u8);
        }
        self.out
    }
}

/// The changing elements of one row: the columns where the colour differs
/// from the pixel to the left (the pixel left of column 0 is white), in
/// order, followed by the row width twice (the imaginary changes past the
/// end). Even entries turn the row black, odd ones white.
fn changes(bitmap: &Bitmap, row: usize, out: &mut Vec<u32>) {
    out.clear();
    let width = bitmap.width();
    let bytes = bitmap.row(row);
    let mut black = false;
    let mut x = 0_u32;
    // Whole bytes of one colour are skipped at once.
    while x < width {
        let byte = bytes[(x / 8) as usize];
        let all = if black { 0xFF } else { 0x00 };
        if x.is_multiple_of(8) && byte == all {
            x += 8;
            continue;
        }
        let bit = (byte >> (7 - x % 8)) & 1 == 1;
        if bit != black {
            out.push(x);
            black = bit;
        }
        x += 1;
    }
    out.push(width);
    out.push(width);
}

/// The first entry of `list` after `after` (a column, or -1) whose parity is
/// `parity` (0: a change to black, 1: a change to white), and the entry
/// after it; the width where there is none.
fn b1_b2(list: &[u32], after: i64, parity: usize, width: u32) -> (u32, u32) {
    let start = list.partition_point(|&c| i64::from(c) <= after);
    let mut i = start;
    if i < list.len() && i % 2 != parity {
        i += 1;
    }
    let b1 = list.get(i).copied().unwrap_or(width).min(width);
    let b2 = list.get(i + 1).copied().unwrap_or(width).min(width);
    (b1, b2)
}

/// The first change of `list` after `after`.
fn next_after(list: &[u32], after: i64, width: u32) -> (usize, u32) {
    let i = list.partition_point(|&c| i64::from(c) <= after);
    (i, list.get(i).copied().unwrap_or(width).min(width))
}

/// `bitmap` coded as CCITT Group 4, ending with the end-of-facsimile-block
/// code.
#[must_use]
pub fn encode(bitmap: &Bitmap) -> Vec<u8> {
    let width = bitmap.width();
    let mut out = BitWriter::new(bitmap.height() as usize * 8);
    let mut reference = vec![width, width];
    let mut coding = Vec::new();
    for row in 0..bitmap.height() as usize {
        changes(bitmap, row, &mut coding);
        let mut a0: i64 = -1;
        let mut black = false;
        loop {
            let (a1_index, a1) = next_after(&coding, a0, width);
            let (b1, b2) = b1_b2(&reference, a0, usize::from(black), width);
            if b2 < a1 {
                out.put(PASS);
                a0 = i64::from(b2);
                continue;
            }
            let d = i64::from(a1) - i64::from(b1);
            if (-3..=3).contains(&d) {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                out.put(VERTICAL[(d + 3) as usize]);
                a0 = i64::from(a1);
                black = !black;
            } else {
                let a2 = coding
                    .get(a1_index + 1)
                    .copied()
                    .unwrap_or(width)
                    .min(width);
                let start = u32::try_from(a0.max(0)).unwrap_or(0);
                out.put(HORIZONTAL);
                out.run(a1 - start, black);
                out.run(a2 - a1, !black);
                a0 = i64::from(a2);
            }
            if a0 >= i64::from(width) {
                break;
            }
        }
        std::mem::swap(&mut reference, &mut coding);
    }
    out.put(EOL);
    out.put(EOL);
    out.finish()
}

/// Why Group 4 data could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The data end before the last row.
    Truncated,
    /// A bit pattern that is no code here.
    BadCode,
    /// A run or a vertical change past the end of the row, or before its
    /// start.
    BadRun,
}

/// Reads codes bit by bit.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl BitReader<'_> {
    fn bit(&mut self) -> Result<u16, DecodeError> {
        let byte = self.data.get(self.pos / 8).ok_or(DecodeError::Truncated)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Ok(u16::from(bit))
    }
}

/// Looks codes up by their length and bits.
struct Table {
    /// `entries[len][bits]`: the value of the code, if any.
    entries: Vec<Vec<Option<u32>>>,
    longest: u8,
}

impl Table {
    fn new(codes: &[(Code, u32)]) -> Self {
        let longest = codes.iter().map(|(c, _)| c.len).max().unwrap_or(0);
        let mut entries: Vec<Vec<Option<u32>>> =
            (0..=longest).map(|len| vec![None; 1 << len]).collect();
        for &(c, value) in codes {
            entries[usize::from(c.len)][usize::from(c.bits)] = Some(value);
        }
        Self { entries, longest }
    }

    fn read(&self, reader: &mut BitReader<'_>) -> Result<u32, DecodeError> {
        let mut bits = 0_u16;
        for len in 1..=self.longest {
            bits = (bits << 1) | reader.bit()?;
            if let Some(value) = self.entries[usize::from(len)][usize::from(bits)] {
                return Ok(value);
            }
        }
        Err(DecodeError::BadCode)
    }
}

/// The run-length tables of one colour: terminating codes give 0 to 63,
/// make-up codes their length.
fn run_table(term: &[Code; 64], makeup: &[Code; 27]) -> Table {
    let mut codes: Vec<(Code, u32)> = Vec::with_capacity(104);
    for (n, &c) in term.iter().enumerate() {
        codes.push((c, u32::try_from(n).unwrap_or(0)));
    }
    for (n, &c) in makeup.iter().enumerate() {
        codes.push((c, 64 * (u32::try_from(n).unwrap_or(0) + 1)));
    }
    for (n, &c) in EXTENDED_MAKEUP.iter().enumerate() {
        codes.push((c, 1792 + 64 * u32::try_from(n).unwrap_or(0)));
    }
    Table::new(&codes)
}

/// The mode codes: 0 pass, 1 horizontal, 2 + (a1 - b1 + 3) vertical, 9 EOL.
fn mode_table() -> Table {
    let mut codes = vec![(PASS, 0), (HORIZONTAL, 1), (EOL, 9)];
    for (n, &c) in VERTICAL.iter().enumerate() {
        codes.push((c, 2 + u32::try_from(n).unwrap_or(0)));
    }
    Table::new(&codes)
}

/// The decoder's tables, made once: the modes, the white runs, the black
/// runs.
static TABLES: std::sync::LazyLock<(Table, Table, Table)> = std::sync::LazyLock::new(|| {
    (
        mode_table(),
        run_table(&WHITE_TERM, &WHITE_MAKEUP),
        run_table(&BLACK_TERM, &BLACK_MAKEUP),
    )
});

/// Decode Group 4 data of an image of `width` x `height` pixels (black is
/// ink, set in the bitmap).
///
/// # Errors
/// [`DecodeError`] if the data are not Group 4 data of that size.
pub fn decode(data: &[u8], width: u32, height: u32) -> Result<Bitmap, DecodeError> {
    let (modes, white, black_runs) = &*TABLES;
    let mut reader = BitReader { data, pos: 0 };
    let mut bitmap = Bitmap::new(width, height);
    let mut reference = vec![width, width];
    let mut coding: Vec<u32> = Vec::new();
    let run = |reader: &mut BitReader<'_>, black: bool| -> Result<u32, DecodeError> {
        let table = if black { black_runs } else { white };
        let mut total = 0_u32;
        loop {
            let n = table.read(reader)?;
            total = total.checked_add(n).ok_or(DecodeError::BadRun)?;
            if n < 64 {
                return Ok(total);
            }
        }
    };
    for row in 0..height as usize {
        coding.clear();
        let mut a0: i64 = -1;
        let mut black = false;
        while a0 < i64::from(width) {
            let mode = modes.read(&mut reader)?;
            let (b1, b2) = b1_b2(&reference, a0, usize::from(black), width);
            match mode {
                0 => a0 = i64::from(b2),
                1 => {
                    let start = u32::try_from(a0.max(0)).unwrap_or(0);
                    let first = run(&mut reader, black)?;
                    let second = run(&mut reader, !black)?;
                    let a1 = start.checked_add(first).ok_or(DecodeError::BadRun)?;
                    let a2 = a1.checked_add(second).ok_or(DecodeError::BadRun)?;
                    if a2 > width || i64::from(a1) < a0 {
                        return Err(DecodeError::BadRun);
                    }
                    coding.push(a1);
                    coding.push(a2);
                    a0 = i64::from(a2);
                }
                2..=8 => {
                    let a1 = i64::from(b1) + i64::from(mode) - 5;
                    if a1 > i64::from(width) || a1 < 0 || a1 <= a0 && a0 >= 0 {
                        return Err(DecodeError::BadRun);
                    }
                    coding.push(u32::try_from(a1).map_err(|_| DecodeError::BadRun)?);
                    a0 = a1;
                    black = !black;
                }
                _ => return Err(DecodeError::BadCode),
            }
        }
        // Changes at the row's end are the imaginary ones; drop them, and
        // pairs of changes at one column cancel out.
        coding.retain(|&c| c < width);
        let mut fill = false;
        let mut x = 0_u32;
        for &c in &coding {
            if fill {
                bitmap.set_run(row, x, c);
            }
            x = c;
            fill = !fill;
        }
        if fill {
            bitmap.set_run(row, x, width);
        }
        changes(&bitmap, row, &mut reference);
    }
    Ok(bitmap)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code of a table is a prefix of no other in the same table (a
    /// code table that is not prefix-free cannot be decoded).
    fn prefix_free(codes: &[Code]) -> bool {
        codes.iter().enumerate().all(|(i, a)| {
            codes
                .iter()
                .enumerate()
                .all(|(j, b)| i == j || a.len > b.len || (b.bits >> (b.len - a.len)) != a.bits)
        })
    }

    #[test]
    fn the_code_tables_are_prefix_free() {
        let mut white: Vec<Code> = WHITE_TERM.to_vec();
        white.extend(WHITE_MAKEUP);
        white.extend(EXTENDED_MAKEUP);
        assert!(prefix_free(&white));
        let mut black: Vec<Code> = BLACK_TERM.to_vec();
        black.extend(BLACK_MAKEUP);
        black.extend(EXTENDED_MAKEUP);
        assert!(prefix_free(&black));
        let mut modes = vec![PASS, HORIZONTAL, EOL];
        modes.extend(VERTICAL);
        assert!(prefix_free(&modes));
    }

    /// A pseudo-random bitmap with runs of every length class: scattered
    /// dots, short strokes, long bars, rows wider than one make-up code.
    fn noisy(width: u32, height: u32, seed: u64) -> Bitmap {
        let mut state = seed;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut b = Bitmap::new(width, height);
        for row in 0..height as usize {
            let mut x = 0_u32;
            while x < width {
                let r = next();
                let upto = |n: u64| u32::try_from((r >> 8) % n).unwrap() + 1;
                let len = match r % 7 {
                    0 => 1,
                    1 => upto(8),
                    2 => upto(70),
                    3 => upto(3000),
                    _ => upto(20),
                };
                let end = (x + len).min(width);
                if r & 0x100 != 0 {
                    b.set_run(row, x, end);
                }
                x = end;
            }
            // Some rows repeat the one above, as text rows mostly do.
            if row > 0 && next() % 3 == 0 {
                let above = b.row(row - 1).to_vec();
                b.row_mut(row).copy_from_slice(&above);
            }
        }
        b
    }

    #[test]
    fn coding_round_trips_exactly() {
        for (width, height, seed) in [
            (1, 1, 1),
            (7, 3, 2),
            (8, 8, 3),
            (64, 5, 4),
            (2550, 40, 5),
            (6000, 12, 6),
            (333, 97, 7),
        ] {
            let bitmap = noisy(width, height, seed);
            let data = encode(&bitmap);
            assert_eq!(decode(&data, width, height), Ok(bitmap), "{width}x{height}");
        }
    }

    #[test]
    fn blank_and_full_pages_round_trip_and_a_blank_one_is_tiny() {
        let blank = Bitmap::new(2550, 3300);
        let data = encode(&blank);
        assert!(data.len() < 3300, "{}", data.len());
        assert_eq!(decode(&data, 2550, 3300), Ok(blank));
        let mut full = Bitmap::new(100, 10);
        for row in 0..10 {
            full.set_run(row, 0, 100);
        }
        assert_eq!(decode(&encode(&full), 100, 10), Ok(full));
    }

    #[test]
    fn truncated_or_garbled_data_is_an_error_not_a_panic() {
        let bitmap = noisy(300, 30, 9);
        let data = encode(&bitmap);
        for cut in [0, 1, data.len() / 2] {
            assert!(decode(&data[..cut], 300, 30).is_err());
        }
        for i in 0..data.len().min(200) {
            let mut bad = data.clone();
            bad[i] ^= 0x5A;
            let _ = decode(&bad, 300, 30);
        }
    }

    /// libtiff's Group 4 coding of a 48 x 8 test pattern (made with
    /// `magick pattern.pbm -define tiff:photometric=min-is-white -compress
    /// Group4 pattern.tif`, the strip bytes taken from the file; libtiff
    /// ends them with an EOFB): the encoder must produce the same bits.
    #[test]
    fn the_coding_matches_libtiffs_bit_for_bit() {
        let rows: [&str; 8] = [
            "000000000000000000000000000000000000000000000000",
            "011111111000000000000000000000000000000000000111",
            "011111111000001111000000000000000000000000000111",
            "000011110000011111100000000000001110000000000000",
            "000011110000111001110000001111111111111100000000",
            "000011110000110000110000000000000000000000000000",
            "000011110001111111111000000000000000000000000001",
            "111111111111111111111111111111111111111111111111",
        ];
        let mut bitmap = Bitmap::new(48, 8);
        for (y, row) in rows.iter().enumerate() {
            for (x, c) in row.bytes().enumerate() {
                if c == b'1' {
                    let x = u32::try_from(x).unwrap();
                    bitmap.set_run(y, x, x + 1);
                }
            }
        }
        assert_eq!(encode(&bitmap), LIBTIFF_PATTERN);
        assert_eq!(decode(LIBTIFF_PATTERN, 48, 8), Ok(bitmap));
    }

    /// A 6000 x 8 bitmap with runs past every make-up code range in both
    /// colours: a white row of 6000; a black run of 3000; black 1800, white
    /// 2000, black 70; white 64, black 64, white 1728, black 1728; single
    /// pixels alternating; a black row of 6000; twice white 2561, black 2561.
    fn long_runs() -> Bitmap {
        let mut b = Bitmap::new(6000, 8);
        b.set_run(1, 100, 3100);
        b.set_run(2, 0, 1800);
        b.set_run(2, 3800, 3870);
        b.set_run(3, 64, 128);
        b.set_run(3, 1856, 3584);
        for x in (0..200).step_by(2) {
            b.set_run(4, x, x + 1);
        }
        b.set_run(5, 0, 6000);
        b.set_run(6, 2561, 5122);
        b.set_run(7, 2561, 5122);
        b
    }

    /// libtiff's Group 4 coding of [`long_runs`] (written as a plain PBM,
    /// `magick long.pbm -define tiff:photometric=min-is-white -define
    /// tiff:rows-per-strip=100000 -compress Group4 long.tif`, the strip bytes
    /// taken from the file): make-up codes of both colours, the extended
    /// make-up codes shared by both, and runs longer than the largest one
    /// (2560), which take two make-up codes.
    #[test]
    fn long_runs_of_both_colours_match_libtiffs_coding() {
        let bitmap = long_runs();
        let coded_alike = encode(&bitmap) == LIBTIFF_LONG_RUNS;
        assert!(coded_alike, "the coding differs from libtiff's");
        let decoded_alike = decode(LIBTIFF_LONG_RUNS, 6000, 8) == Ok(bitmap);
        assert!(decoded_alike, "libtiff's coding decodes to another bitmap");
    }

    /// See [`long_runs_of_both_colours_match_libtiffs_coding`].
    const LIBTIFF_LONG_RUNS: &[u8] = &[
        0x9d, 0x8a, 0x80, 0xf8, 0x1a, 0x01, 0x44, 0x9a, 0x80, 0x81, 0x48, 0x09, 0x54, 0x07, 0x94,
        0xec, 0xd4, 0x0f, 0x0d, 0xca, 0x6c, 0xd4, 0x0c, 0xa1, 0xb8, 0xc9, 0xaa, 0x23, 0xa2, 0x3a,
        0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a,
        0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a,
        0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x23, 0xa2, 0x3a, 0x08, 0xa1, 0xca,
        0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca,
        0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca,
        0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xca, 0x1c, 0xa1, 0xc1,
        0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d,
        0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d,
        0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d,
        0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd1, 0x1d, 0x11, 0xd0, 0xe2, 0x22, 0x22, 0x22,
        0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
        0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
        0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
        0x22, 0x40, 0x7c, 0x07, 0xc0, 0x94, 0x1b, 0x46, 0xa4, 0x07, 0xc7, 0x01, 0xf5, 0xe0, 0x02,
        0x00, 0x20,
    ];

    /// See [`the_coding_matches_libtiffs_bit_for_bit`].
    const LIBTIFF_PATTERN: &[u8] = &[
        0x91, 0xc5, 0x05, 0xce, 0x3c, 0x1a, 0x4c, 0x87, 0x03, 0xd1, 0x9d, 0x9e, 0x07, 0xf4, 0xe3,
        0xd0, 0xb5, 0x26, 0xa0, 0xc8, 0x00, 0x20, 0x02,
    ];
}
