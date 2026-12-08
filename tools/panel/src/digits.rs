//! One digit rule for the review buckets, `panel estimate` and the report's
//! workload: a decimal digit is any Unicode `Nd` character (ASCII, Arabic-
//! Indic, full-width `１`, ...), read as its value; full-width ASCII forms
//! (`＄`, `．`, `，`, `／`, `－`) read as their ASCII originals. Token texts
//! themselves are never changed (the consensus compares NFC text).

/// The first code point of each run of ten `Nd` digits (Unicode 15.1).
const ZEROS: [u32; 68] = [
    0x0030, 0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66, 0x0DE6, 0x0E50,
    0x0ED0, 0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620,
    0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10, 0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0,
    0x11450, 0x114D0, 0x11650, 0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60, 0x16AC0, 0x16B50,
    0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E950, 0x1FBF0,
];

/// The value of `c` if it is a decimal digit.
pub fn value(c: char) -> Option<u32> {
    let u = c as u32;
    if c.is_ascii_digit() {
        return Some(u - 0x30);
    }
    if !c.is_numeric() {
        return None;
    }
    let k = ZEROS.partition_point(|&z| z <= u);
    let z = ZEROS[k.checked_sub(1)?];
    (u - z < 10).then_some(u - z)
}

/// `c` with a decimal digit as its ASCII digit and a full-width ASCII form
/// as its original.
pub fn fold_char(c: char) -> char {
    if let Some(d) = value(c) {
        return char::from_digit(d, 10).unwrap_or(c);
    }
    match c as u32 {
        u @ 0xFF01..=0xFF5E => char::from_u32(u - 0xFEE0).unwrap_or(c),
        0xFE69 => '$',
        _ => c,
    }
}

/// `s` folded ([`fold_char`]).
pub fn fold(s: &str) -> String {
    s.chars().map(fold_char).collect()
}

/// The decimal digits of `s`, as ASCII.
pub fn of(s: &str) -> String {
    s.chars().filter_map(value).filter_map(|d| char::from_digit(d, 10)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_of_every_script_are_read_as_values() {
        // Regression (review probe: `$１２.３４` fell out of the amount
        // buckets).
        assert_eq!(of("$\u{ff11}\u{ff12}.\u{ff13}\u{ff14}"), "1234");
        assert_eq!(fold("\u{ff04}\u{ff11}\u{ff12}\u{ff0e}\u{ff13}\u{ff14}"), "$12.34");
        assert_eq!(of("\u{0661}\u{0662}\u{06f3}"), "123");
        assert_eq!(of("a1b\u{00b2}"), "1");
        assert_eq!(value('\u{1d7d8}'), Some(0));
        for z in ZEROS {
            let c = char::from_u32(z).unwrap();
            assert!(c.is_numeric(), "{z:x}");
            assert_eq!(value(char::from_u32(z + 9).unwrap()), Some(9), "{z:x}");
        }
        assert!(ZEROS.windows(2).all(|w| w[0] + 10 <= w[1]));
    }
}
