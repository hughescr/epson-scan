//! Money and dates for the realistic documents. All money is integer cents; rounding is half up.

/// `1234567` -> `12,345.67`; negative amounts get a leading `-`.
pub fn money(cents: i64) -> String {
    let neg = cents < 0;
    let c = cents.unsigned_abs();
    let (d, r) = (c / 100, c % 100);
    let digits = d.to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    format!("{}{out}.{r:02}", if neg { "-" } else { "" })
}

/// `$1,234.56`, or `-$1,234.56`.
pub fn usd(cents: i64) -> String {
    if cents < 0 { format!("-${}", money(-cents)) } else { format!("${}", money(cents)) }
}

/// Whole dollars with separators, no cents: `12,346`.
pub fn whole(dollars: i64) -> String {
    money(dollars * 100).trim_end_matches(".00").to_string()
}

/// `cents * bp / 10_000`, rounded half up (`bp` in basis points: 8.25% is 825).
pub fn bp_of(cents: i64, bp: i64) -> i64 {
    (cents * bp * 2 + 10_000).div_euclid(20_000)
}

/// Change one digit of a printed number: the `nth` digit from the right (0 = last) becomes `(d + delta) % 10`.
pub fn alter_digit(s: &str, nth: usize, delta: u32) -> String {
    let mut chars: Vec<char> = s.chars().collect();
    let mut seen = 0;
    for i in (0..chars.len()).rev() {
        if let Some(d) = chars[i].to_digit(10) {
            if seen == nth {
                chars[i] = char::from_digit((d + delta) % 10, 10).unwrap_or('0');
                break;
            }
            seen += 1;
        }
    }
    chars.into_iter().collect()
}

/// Parse `$1,234.56`, `-12.00`, `12.00-`, `(12.00)` into cents; the decimal point and two decimals are required.
pub fn parse_money(s: &str) -> Option<i64> {
    let mut t = s.trim().trim_end_matches([',', ';']);
    let mut neg = false;
    t = t.strip_prefix('+').unwrap_or(t);
    if let Some(r) = t.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        neg = true;
        t = r;
    }
    if let Some(r) = t.strip_suffix('-') {
        neg = true;
        t = r;
    }
    if let Some(r) = t.strip_prefix('-') {
        neg = true;
        t = r;
    }
    let t = t.strip_prefix('$').unwrap_or(t);
    let t = t.replace(',', "");
    let (d, c) = t.split_once('.')?;
    if d.is_empty() || !d.chars().all(|c| c.is_ascii_digit()) || c.len() != 2 || !c.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let v = d.parse::<i64>().ok()? * 100 + c.parse::<i64>().ok()?;
    Some(if neg { -v } else { v })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Date {
    pub y: i32,
    pub m: u32,
    pub d: u32,
}

const MONTHS: [&str; 12] =
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

pub const fn date(y: i32, m: u32, d: u32) -> Date {
    Date { y, m, d }
}

impl Date {
    /// Days since 1970-01-01 (proleptic Gregorian).
    pub fn days(self) -> i64 {
        let y = i64::from(self.y) - i64::from(self.m <= 2);
        let era = y.div_euclid(400);
        let yoe = y - era * 400;
        let mp = (i64::from(self.m) + 9) % 12;
        let doy = (153 * mp + 2) / 5 + i64::from(self.d) - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    pub fn from_days(z: i64) -> Date {
        let z = z + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
        let y = (yoe + era * 400 + i64::from(m <= 2)) as i32;
        Date { y, m, d }
    }

    pub fn plus(self, days: i64) -> Date {
        Date::from_days(self.days() + days)
    }

    /// Whole months later, clamped to the end of a short month.
    pub fn plus_months(self, n: i32) -> Date {
        let t = self.y * 12 + self.m as i32 - 1 + n;
        let (y, m) = (t.div_euclid(12), (t.rem_euclid(12) + 1) as u32);
        Date { y, m, d: self.d.min(days_in_month(y, m)) }
    }

    pub fn end_of_month(self) -> Date {
        Date { d: days_in_month(self.y, self.m), ..self }
    }

    /// 0 = Sunday.
    pub fn weekday(self) -> usize {
        (self.days() + 4).rem_euclid(7) as usize
    }

    pub fn weekday_name(self) -> &'static str {
        DAYS[self.weekday()]
    }

    pub fn month_name(self) -> &'static str {
        MONTHS[self.m as usize - 1]
    }

    /// `March 13, 2025`.
    pub fn long(self) -> String {
        format!("{} {}, {}", self.month_name(), self.d, self.y)
    }

    /// `Thursday, March 13, 2025`.
    pub fn full(self) -> String {
        format!("{}, {}", self.weekday_name(), self.long())
    }

    /// `Mar 13, 2025`.
    pub fn short(self) -> String {
        format!("{} {}, {}", &self.month_name()[..3], self.d, self.y)
    }

    /// `03/13/2025`.
    pub fn mdy(self) -> String {
        format!("{:02}/{:02}/{}", self.m, self.d, self.y)
    }

    /// `03/13/25`.
    pub fn mdy2(self) -> String {
        format!("{:02}/{:02}/{:02}", self.m, self.d, self.y % 100)
    }

    /// `2025-03-13`.
    pub fn iso(self) -> String {
        format!("{}-{:02}-{:02}", self.y, self.m, self.d)
    }

    /// `13 March 2025`-style `Mar 13` without the year.
    pub fn md(self) -> String {
        format!("{} {}", &self.month_name()[..3], self.d)
    }
}

pub fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        _ => 28,
    }
}

/// Parse `MM/DD/YYYY`, `MM/DD/YY` (20YY) or `YYYY-MM-DD`.
pub fn parse_date(s: &str) -> Option<Date> {
    let s = s.trim();
    let num = |t: &str| t.parse::<u32>().ok();
    if let Some((a, rest)) = s.split_once('-')
        && a.len() == 4
    {
        let (m, d) = rest.split_once('-')?;
        return Some(Date { y: a.parse().ok()?, m: num(m)?, d: num(d)? });
    }
    let mut it = s.split('/');
    let (m, d, y) = (it.next()?, it.next()?, it.next()?);
    let y = if y.len() == 2 { 2000 + y.parse::<i32>().ok()? } else { y.parse().ok()? };
    Some(Date { y, m: num(m)?, d: num(d)? })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn money_formats() {
        assert_eq!(money(123_456_789), "1,234,567.89");
        assert_eq!(money(5), "0.05");
        assert_eq!(money(-100_000), "-1,000.00");
        assert_eq!(usd(-1234), "-$12.34");
        assert_eq!(whole(52_310), "52,310");
        assert_eq!(parse_money("$1,234.56"), Some(123_456));
        assert_eq!(parse_money("(12.00)"), Some(-1200));
        assert_eq!(parse_money("12.00-"), Some(-1200));
        assert_eq!(parse_money("abc"), None);
    }

    #[test]
    fn rates_round_half_up() {
        assert_eq!(bp_of(1000, 825), 83); // 82.5 -> 83
        assert_eq!(bp_of(5698, 825), 470); // 470.085
        assert_eq!(bp_of(10_000, 625), 625);
    }

    #[test]
    fn weekdays_and_arithmetic() {
        assert_eq!(date(2024, 11, 29).weekday_name(), "Friday");
        assert_eq!(date(2000, 1, 1).weekday_name(), "Saturday");
        assert_eq!(date(1970, 1, 1).weekday_name(), "Thursday");
        assert_eq!(date(2025, 3, 13).weekday_name(), "Thursday");
        assert_eq!(date(2024, 2, 28).plus(2), date(2024, 3, 1));
        assert_eq!(date(2025, 1, 31).plus_months(1), date(2025, 2, 28));
        assert_eq!(Date::from_days(date(2031, 7, 9).days()), date(2031, 7, 9));
        assert_eq!(parse_date("03/13/2025"), Some(date(2025, 3, 13)));
        assert_eq!(parse_date("2025-03-13"), Some(date(2025, 3, 13)));
    }
}
