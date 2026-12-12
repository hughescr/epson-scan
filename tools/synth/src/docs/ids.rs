//! Identifiers with real check digits (Luhn, ABA routing, IBAN mod 97, VIN, NPI) and Code 39 bar patterns.
//! The generators compute the check digit; the tests re-derive it from the printed text.

/// Luhn check digit that makes `payload` + digit valid.
pub fn luhn_digit(payload: &str) -> u32 {
    let mut sum = 0;
    for (i, ch) in payload.chars().rev().enumerate() {
        let mut d = ch.to_digit(10).unwrap_or(0);
        if i % 2 == 0 {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    (10 - sum % 10) % 10
}

pub fn luhn_valid(s: &str) -> bool {
    let digits: String = s.chars().filter(char::is_ascii_digit).collect();
    digits.len() >= 2 && luhn_digit(&digits[..digits.len() - 1]) == digits[digits.len() - 1..].parse().unwrap_or(99)
}

/// A card number from a 15-digit payload plus its Luhn digit, grouped in fours.
pub fn card_number(payload15: &str) -> String {
    let full = format!("{payload15}{}", luhn_digit(payload15));
    full.as_bytes().chunks(4).map(|c| String::from_utf8_lossy(c).into_owned()).collect::<Vec<_>>().join(" ")
}

/// ABA routing number from its first 8 digits.
pub fn aba(first8: &str) -> String {
    let d: Vec<u32> = first8.chars().filter_map(|c| c.to_digit(10)).collect();
    let s = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5]);
    format!("{first8}{}", (10 - s % 10) % 10)
}

pub fn aba_valid(s: &str) -> bool {
    let d: Vec<u32> = s.chars().filter_map(|c| c.to_digit(10)).collect();
    d.len() == 9 && (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])).is_multiple_of(10)
}

/// Whether a routing number's first two digits fall in a range the Federal Reserve assigns
/// (01-12, 21-32, 61-72, 80): the invented ones must not.
pub fn aba_prefix_assigned(s: &str) -> bool {
    let p: u32 = s[..2].parse().unwrap_or(0);
    (1..=12).contains(&p) || (21..=32).contains(&p) || (61..=72).contains(&p) || p == 80
}

fn mod97(s: &str) -> u32 {
    s.chars().fold(0u32, |acc, ch| match ch.to_digit(36) {
        Some(v) if v >= 10 => (acc * 100 + v) % 97,
        Some(v) => (acc * 10 + v) % 97,
        None => acc,
    })
}

/// IBAN `CCkk` + `bban` with the mod-97 check digits, printed in groups of four.
pub fn iban(country: &str, bban: &str) -> String {
    let k = 98 - mod97(&format!("{bban}{country}00"));
    let compact = format!("{country}{k:02}{bban}");
    compact.as_bytes().chunks(4).map(|c| String::from_utf8_lossy(c).into_owned()).collect::<Vec<_>>().join(" ")
}

pub fn iban_valid(s: &str) -> bool {
    let c: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    c.len() > 4 && mod97(&format!("{}{}", &c[4..], &c[..4])) == 1
}

fn vin_value(c: char) -> Option<u32> {
    Some(match c {
        '0'..='9' => c.to_digit(10)?,
        'A' | 'J' => 1,
        'B' | 'K' | 'S' => 2,
        'C' | 'L' | 'T' => 3,
        'D' | 'M' | 'U' => 4,
        'E' | 'N' | 'V' => 5,
        'F' | 'W' => 6,
        'G' | 'P' | 'X' => 7,
        'H' | 'Y' => 8,
        'R' | 'Z' => 9,
        _ => return None,
    })
}

/// The ninth VIN character for a 17-character VIN whose ninth position is ignored.
pub fn vin_check(vin: &str) -> Option<char> {
    const W: [u32; 17] = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2];
    let c: Vec<char> = vin.chars().collect();
    if c.len() != 17 {
        return None;
    }
    let mut sum = 0;
    for (i, &ch) in c.iter().enumerate() {
        sum += vin_value(ch)? * W[i];
    }
    Some(if sum % 11 == 10 { 'X' } else { char::from_digit(sum % 11, 10)? })
}

pub fn vin_valid(vin: &str) -> bool {
    vin_check(vin) == vin.chars().nth(8)
}

/// Replace position 9 of a 17-character VIN with its check character.
pub fn vin_with_check(vin: &str) -> String {
    let mut c: Vec<char> = vin.chars().collect();
    c[8] = vin_check(vin).unwrap_or('0');
    c.into_iter().collect()
}

/// NPI check digit: Luhn over `80840` + the nine digits.
pub fn npi(first9: &str) -> String {
    format!("{first9}{}", luhn_digit(&format!("80840{first9}")))
}

pub fn npi_valid(s: &str) -> bool {
    s.len() == 10 && s.chars().all(|c| c.is_ascii_digit()) && npi(&s[..9]) == s
}

/// Code 39 wide-element masks (bar, space, bar ... 9 elements; 1 = wide).
const C39: [(char, &str); 44] = [
    ('0', "000110100"),
    ('1', "100100001"),
    ('2', "001100001"),
    ('3', "101100000"),
    ('4', "000110001"),
    ('5', "100110000"),
    ('6', "001110000"),
    ('7', "000100101"),
    ('8', "100100100"),
    ('9', "001100100"),
    ('A', "100001001"),
    ('B', "001001001"),
    ('C', "101001000"),
    ('D', "000011001"),
    ('E', "100011000"),
    ('F', "001011000"),
    ('G', "000001101"),
    ('H', "100001100"),
    ('I', "001001100"),
    ('J', "000011100"),
    ('K', "100000011"),
    ('L', "001000011"),
    ('M', "101000010"),
    ('N', "000010011"),
    ('O', "100010010"),
    ('P', "001010010"),
    ('Q', "000000111"),
    ('R', "100000110"),
    ('S', "001000110"),
    ('T', "000010110"),
    ('U', "110000001"),
    ('V', "011000001"),
    ('W', "111000000"),
    ('X', "010010001"),
    ('Y', "110010000"),
    ('Z', "011010000"),
    ('-', "010000101"),
    ('.', "110000100"),
    (' ', "011000100"),
    ('*', "010010100"),
    ('$', "010101000"),
    ('/', "010100010"),
    ('+', "010001010"),
    ('%', "000101010"),
];

/// Bars of a Code 39 symbol (`*DATA*`): (offset, width) in module units, narrow = 1, wide = 3.
/// Returns the bars and the total width in modules.
pub fn code39(data: &str) -> (Vec<(i32, i32)>, i32) {
    let mut bars = Vec::new();
    let mut x = 0;
    let text = format!("*{data}*");
    for (n, ch) in text.chars().enumerate() {
        let Some((_, mask)) = C39.iter().find(|(c, _)| *c == ch) else { continue };
        if n > 0 {
            x += 1; // inter-character gap
        }
        for (i, b) in mask.chars().enumerate() {
            let w = if b == '1' { 3 } else { 1 };
            if i % 2 == 0 {
                bars.push((x, w));
            }
            x += w;
        }
    }
    (bars, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luhn_known_numbers() {
        assert!(luhn_valid("4111 1111 1111 1111"));
        assert!(luhn_valid("79927398713"));
        assert!(!luhn_valid("79927398710"));
        assert!(luhn_valid(&card_number("400000123456789")));
    }

    #[test]
    fn aba_known_number_and_generated() {
        assert!(aba_valid("021000021"));
        assert!(!aba_valid("021000022"));
        let r = aba("19400123");
        assert!(aba_valid(&r) && !aba_prefix_assigned(&r), "{r}");
    }

    #[test]
    fn iban_known_and_generated() {
        assert!(iban_valid("GB82 WEST 1234 5698 7654 32"));
        assert!(iban_valid("DE89 3704 0044 0532 0130 00"));
        assert!(!iban_valid("DE89 3704 0044 0532 0130 01"));
        assert_eq!(iban("DE", "370400440532013000"), "DE89 3704 0044 0532 0130 00");
    }

    #[test]
    fn vin_known_and_generated() {
        assert!(vin_valid("1M8GDM9AXKP042788"));
        assert!(!vin_valid("1M8GDM9A1KP042788"));
        assert!(vin_valid(&vin_with_check("1FTEW1EP5KFA12345")));
    }

    #[test]
    fn npi_known() {
        assert!(npi_valid("1234567893"));
        assert!(npi_valid(&npi("191728304")));
    }

    #[test]
    fn code39_patterns_have_three_wide_elements_and_are_distinct() {
        let mut seen = std::collections::HashSet::new();
        for (_, m) in C39.iter().take(40) {
            assert_eq!(m.len(), 9);
            assert_eq!(m.matches('1').count(), 3, "{m}");
            assert!(seen.insert(*m));
        }
        let (bars, w) = code39("A1");
        assert_eq!(bars.len(), 20);
        assert!(w > 20);
    }
}
