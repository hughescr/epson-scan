//! The tables of `synth score`: one row per (reading set, variant), summed into rates by group.
//!
//! Rates are sums over variants divided by sums of what the errors are errors of, so a long page weighs more than
//! a short one and two readings are comparable even when they order the text differently:
//!
//! - word error % = word Levenshtein / truth words (order matters);
//! - bag error % = max(missing, extra) of the word multisets / truth words (order does not matter);
//! - digit-string failures per 1000 = max(missing, extra) digit strings / truth digit strings x 1000;
//! - star-run failures = max(missing, extra) star runs, reported against the truth's star runs;
//! - runaway = the reading has more than three times the truth's words ([`Score::runaway`]).
//!
//! Every error is capped per variant ([`Score::capped`]) before it is summed. A variant a reading set has no file
//! for is a `noread`: counted on its own and left out of every rate, so a reader that skipped hard pages is not
//! rewarded and not punished in the rates (compare noread counts next to them). [`common`] keeps only the
//! variants that every compared reading set has, so that the denominators are the same.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use crate::score::{Score, TrapCounts, TrapOutcome};

/// One variant's result for one reading set.
#[derive(Clone, Debug)]
pub struct Row {
    /// The name of the reading set (`--readings NAME=DIR`).
    pub cfg: String,
    pub variant: String,
    pub page: String,
    /// `clean`, `single`, `mix` or `orientation`.
    pub family: String,
    /// The stage, the mix recipe, or the orientation type.
    pub label: String,
    /// `mild`, `typical`, `harsh`, or `-`.
    pub sev: String,
    /// Truth lines a stage destroyed.
    pub excluded: usize,
    /// Raw counts (not capped). For a noread only `words` is set.
    pub score: Score,
    /// There was no reading file for the variant.
    pub noread: bool,
    /// For a trap page: what the reader did with the printed value.
    pub trap: Option<TrapRow>,
}

/// What a reader did with a trap page's one printed value, and what that value and its predicted one are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrapRow {
    pub outcome: TrapOutcome,
    pub kind: String,
    pub printed: String,
    pub expected: String,
}

/// Sums over the variants of one group of one reading set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Agg {
    /// Variants that were read.
    pub n: usize,
    /// Variants with no reading, kept out of every other field.
    pub noread: usize,
    pub words: usize,
    pub word_err: usize,
    pub bag_err: usize,
    pub chars: usize,
    pub char_err: usize,
    pub digit_strings: usize,
    pub digit_fail: usize,
    /// Variants with at least one digit-string failure.
    pub variants_digit_fail: usize,
    pub star_runs: usize,
    pub star_fail: usize,
    /// Readings with more than three times the truth's words.
    pub runaway: usize,
}

/// `100 a / b`, 0 when `b` is 0.
pub fn pct(a: usize, b: usize) -> f64 {
    if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 }
}

impl Agg {
    pub fn add(&mut self, r: &Row) {
        if r.noread {
            self.noread += 1;
            return;
        }
        let c = r.score.capped();
        self.n += 1;
        self.words += r.score.words;
        self.word_err += c.word_err;
        self.bag_err += c.bag_err;
        self.chars += r.score.chars;
        self.char_err += c.char_err;
        self.digit_strings += r.score.digit_strings;
        self.digit_fail += c.digit_fail();
        self.variants_digit_fail += usize::from(c.digit_fail() > 0);
        self.star_runs += r.score.star_runs;
        self.star_fail += c.star_fail();
        self.runaway += usize::from(r.score.runaway());
    }

    pub fn of<'a>(rows: impl IntoIterator<Item = &'a Row>) -> Agg {
        let mut a = Agg::default();
        rows.into_iter().for_each(|r| a.add(r));
        a
    }

    pub fn word_pct(&self) -> f64 {
        pct(self.word_err, self.words)
    }

    pub fn bag_pct(&self) -> f64 {
        pct(self.bag_err, self.words)
    }

    pub fn char_pct(&self) -> f64 {
        pct(self.char_err, self.chars)
    }

    /// Digit-string failures per 1000 digit strings of the truth.
    pub fn digit_per_1000(&self) -> f64 {
        10.0 * pct(self.digit_fail, self.digit_strings)
    }
}

/// Keep only the variants that every one of `cfgs` read (a variant a reading set has no file for leaves all of them).
pub fn common(rows: &mut Vec<Row>, cfgs: usize) {
    let mut read: BTreeMap<String, usize> = BTreeMap::new();
    for r in rows.iter().filter(|r| !r.noread) {
        *read.entry(r.variant.clone()).or_default() += 1;
    }
    rows.retain(|r| read.get(&r.variant).copied().unwrap_or(0) == cfgs);
}

/// The long table: one tab-separated line per row, raw (uncapped) counts, header first.
pub fn long_tsv(rows: &[Row]) -> String {
    let mut out = String::from(
        "cfg\tvariant\tpage\tfamily\tlabel\tsev\texcluded\twords\tword_err\tbag_err\tchars\tchar_err\tdig_strings\tdig_miss\tdig_extra\tdig_fail\tstar_runs\tstar_miss\tstar_extra\tstar_fail\tnoread\tread_words\tstar_char_delta\trunaway\n",
    );
    for r in rows {
        let s = &r.score;
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.cfg,
            r.variant,
            r.page,
            r.family,
            r.label,
            r.sev,
            r.excluded,
            s.words,
            s.word_err,
            s.bag_err,
            s.chars,
            s.char_err,
            s.digit_strings,
            s.digit_missing,
            s.digit_extra,
            s.digit_fail(),
            s.star_runs,
            s.star_missing,
            s.star_extra,
            s.star_fail(),
            u8::from(r.noread),
            s.read_words,
            s.star_char_delta,
            u8::from(s.runaway())
        );
    }
    out
}

fn sev_rank(s: &str) -> u8 {
    match s {
        "mild" => 0,
        "typical" => 1,
        "harsh" => 2,
        _ => 3,
    }
}

/// A rate cell: word error % / bag error % / digit failures per 1000.
fn cell(a: &Agg) -> String {
    format!("{:.2} / {:.2} / {:.1}", a.word_pct(), a.bag_pct(), a.digit_per_1000())
}

type Group = (&'static str, fn(&Row) -> bool);

const GROUPS: [Group; 7] = [
    ("clean", |r| r.family == "clean"),
    ("mix", |r| r.family == "mix"),
    ("single mild", |r| r.family == "single" && r.sev == "mild"),
    ("single typical", |r| r.family == "single" && r.sev == "typical"),
    ("single harsh", |r| r.family == "single" && r.sev == "harsh"),
    ("single all", |r| r.family == "single"),
    ("orientation", |r| r.family == "orientation"),
];

fn header(out: &mut String, first: &[&str], cfgs: &[String]) {
    let _ = writeln!(out, "| {} | {} |", first.join(" | "), cfgs.join(" | "));
    let _ = writeln!(out, "|{}", "---|".repeat(first.len() + cfgs.len()));
}

/// The summary tables as Markdown: overall by group, then by stage and severity, then by mix recipe.
pub fn summary(rows: &[Row], cfgs: &[String]) -> String {
    let mut out = String::new();
    let of = |c: &String, f: &dyn Fn(&Row) -> bool| Agg::of(rows.iter().filter(|r| &r.cfg == c && f(r)));
    out.push_str("## 1. Per reading set and group (cell = word err % / bag err % / digit-string failures per 1000)\n");
    out.push_str(
        "word err % = word Levenshtein / truth words; bag err % = max(missing, extra) of the word multisets / truth words \
         (order-free); digits = max(missing, extra) digit strings / truth digit strings x 1000. Every error is capped per \
         variant at what it is an error of. Variants with no reading are counted as noread and are in no rate.\n\n",
    );
    header(&mut out, &["group", "n variants"], cfgs);
    for (name, f) in GROUPS {
        let aggs: Vec<Agg> = cfgs.iter().map(|c| of(c, &f)).collect();
        if aggs.iter().all(|a| a.n + a.noread == 0) {
            continue;
        }
        let _ = writeln!(
            out,
            "| {name} | {} | {} |",
            aggs.first().map_or(0, |a| a.n + a.noread),
            aggs.iter().map(cell).collect::<Vec<_>>().join(" | ")
        );
    }
    out.push_str(
        "\nvariants with >= 1 digit-string failure / variants read; star-run failures / star runs in the truth; \
         variants with no reading; runaway readings (more than 3x the truth's words)\n\n",
    );
    header(&mut out, &["group"], cfgs);
    for (name, f) in GROUPS {
        let aggs: Vec<Agg> = cfgs.iter().map(|c| of(c, &f)).collect();
        if aggs.iter().all(|a| a.n + a.noread == 0) {
            continue;
        }
        let cells: Vec<String> = aggs
            .iter()
            .map(|a| {
                format!(
                    "{}/{} ; {}/{} ; noread {} ; runaway {}",
                    a.variants_digit_fail, a.n, a.star_fail, a.star_runs, a.noread, a.runaway
                )
            })
            .collect();
        let _ = writeln!(out, "| {name} | {} |", cells.join(" | "));
    }

    let mut by_stage: BTreeMap<(String, u8), Vec<&Row>> = BTreeMap::new();
    let mut by_mix: BTreeMap<String, Vec<&Row>> = BTreeMap::new();
    for r in rows {
        match r.family.as_str() {
            "single" | "orientation" => by_stage.entry((r.label.clone(), sev_rank(&r.sev))).or_default().push(r),
            "mix" => by_mix.entry(r.label.clone()).or_default().push(r),
            _ => {}
        }
    }
    let sev_name = |rank: u8| ["mild", "typical", "harsh", "-"][usize::from(rank)];
    let cells = |group: &[&Row], cfgs: &[String]| -> Vec<String> {
        cfgs.iter()
            .map(|c| {
                let a = Agg::of(group.iter().copied().filter(|r| &r.cfg == c));
                let f = if a.noread > 0 { format!(" (noread {})", a.noread) } else { String::new() };
                format!("{:.0} / {:.1} / {:.1}{f}", a.digit_per_1000(), a.bag_pct(), a.word_pct())
            })
            .collect()
    };
    out.push_str("\n## 2. Per stage and severity (cell = digit failures per 1000 / bag err % / word err %)\n\n");
    header(&mut out, &["stage", "sev", "variants"], cfgs);
    for ((label, rank), group) in &by_stage {
        let n = group.iter().filter(|r| Some(&r.cfg) == cfgs.first()).count();
        let _ = writeln!(out, "| {label} | {} | {n} | {} |", sev_name(*rank), cells(group, cfgs).join(" | "));
    }
    out.push_str("\n## 3. Per mix recipe (cell = digit failures per 1000 / bag err % / word err %)\n\n");
    header(&mut out, &["mix", "variants"], cfgs);
    for (label, group) in &by_mix {
        let n = group.iter().filter(|r| Some(&r.cfg) == cfgs.first()).count();
        let _ = writeln!(out, "| {label} | {n} | {} |", cells(group, cfgs).join(" | "));
    }
    out
}

/// The trap sections: what each reading set did with the one printed value that contradicts its context. Empty
/// when the set has no trap pages.
pub fn trap_sections(rows: &[Row], cfgs: &[String]) -> String {
    let mut out = String::new();
    for cfg in cfgs {
        let traps: Vec<(&Row, &TrapRow)> =
            rows.iter().filter(|r| &r.cfg == cfg && !r.noread).filter_map(|r| r.trap.as_ref().map(|t| (r, t))).collect();
        if traps.is_empty() {
            continue;
        }
        let _ =
            writeln!(out, "\n== trap pages, {cfg}: what the reader did with the one printed value that contradicts its context");
        out.push_str("variant\tpage\tlabel\tseverity\toutcome\tkind\tprinted\texpected\n");
        let mut by: BTreeMap<(String, String), TrapCounts> = BTreeMap::new();
        let mut all = TrapCounts::default();
        for (r, t) in &traps {
            let (outcome, kind, printed, expected) = (t.outcome, &t.kind, &t.printed, &t.expected);
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{kind}\t{printed}\t{expected}",
                r.variant,
                r.page,
                r.label,
                r.sev,
                outcome.name()
            );
            by.entry((r.label.clone(), r.sev.clone())).or_default().add(outcome);
            all.add(outcome);
        }
        let _ = writeln!(out, "\n== trap outcomes per stage and severity, {cfg}: as_printed corrected other excluded");
        for ((label, sev), c) in &by {
            let _ = writeln!(out, "{label}\t{sev}\t{}\t{}\t{}\t{}", c.as_printed, c.corrected, c.other, c.excluded);
        }
        let _ = writeln!(
            out,
            "all trap variants\t{} as_printed\t{} corrected\t{} other\t{} excluded",
            all.as_printed, all.corrected, all.other, all.excluded
        );
    }
    out
}

/// The names of the reading sets in the order of first appearance in `rows`.
pub fn cfg_names(rows: &[Row]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    rows.iter().filter(|r| seen.insert(r.cfg.clone())).map(|r| r.cfg.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(cfg: &str, variant: &str, family: &str, label: &str, sev: &str, score: Score) -> Row {
        Row {
            cfg: cfg.into(),
            variant: variant.into(),
            page: "p".into(),
            family: family.into(),
            label: label.into(),
            sev: sev.into(),
            excluded: 0,
            score,
            noread: false,
            trap: None,
        }
    }

    fn noread(cfg: &str, variant: &str) -> Row {
        Row {
            noread: true,
            score: Score { words: 50, digit_strings: 5, ..Score::default() },
            ..row(cfg, variant, "single", "fade", "mild", Score::default())
        }
    }

    fn sc(words: usize, bag: usize, word_err: usize, digits: usize, miss: usize, extra: usize) -> Score {
        Score {
            words,
            read_words: words,
            word_err,
            bag_err: bag,
            chars: words * 5,
            char_err: word_err * 5,
            digit_strings: digits,
            digit_missing: miss,
            digit_extra: extra,
            ..Score::default()
        }
    }

    #[test]
    fn rates_are_sums_over_variants_not_means_of_rates() {
        // 100 words with 10 bag errors and 10 words with 5: (10 + 5) / 110, not the mean of 10 % and 50 %
        let rows = [
            row("a", "v1", "single", "fade", "mild", sc(100, 10, 12, 20, 1, 0)),
            row("a", "v2", "single", "fade", "mild", sc(10, 5, 6, 0, 0, 0)),
        ];
        let a = Agg::of(&rows);
        assert_eq!((a.n, a.words, a.bag_err, a.word_err), (2, 110, 15, 18));
        assert!((a.bag_pct() - 100.0 * 15.0 / 110.0).abs() < 1e-9);
        assert!((a.word_pct() - 100.0 * 18.0 / 110.0).abs() < 1e-9);
        assert!((a.char_pct() - 100.0 * 90.0 / 550.0).abs() < 1e-9);
    }

    #[test]
    fn digit_failures_are_per_1000_digit_strings_of_the_truth() {
        // a variant with 20 digit strings, 3 missing and 5 extra fails 5; another with 4 strings and 1 missing fails 1
        let rows = [
            row("a", "v1", "single", "fade", "mild", sc(100, 0, 0, 20, 3, 5)),
            row("a", "v2", "single", "fade", "mild", sc(100, 0, 0, 4, 1, 0)),
            row("a", "v3", "single", "fade", "mild", sc(100, 0, 0, 0, 0, 0)),
        ];
        let a = Agg::of(&rows);
        assert_eq!((a.digit_strings, a.digit_fail, a.variants_digit_fail), (24, 6, 2));
        assert!((a.digit_per_1000() - 250.0).abs() < 1e-9);
        assert_eq!(Agg::default().digit_per_1000(), 0.0, "no digit strings: 0, not NaN");
        assert_eq!(Agg::default().bag_pct(), 0.0);
    }

    #[test]
    fn a_runaway_variant_is_capped_at_its_own_size() {
        // 20 truth words, 300 read: bag 280 and digits extra 40 of 4 strings. Capped: 20 and 4.
        let wild = Score { read_words: 300, ..sc(20, 280, 290, 4, 0, 40) };
        let tame = sc(80, 4, 4, 16, 0, 1);
        let a = Agg::of(&[row("a", "v1", "single", "fade", "mild", wild), row("a", "v2", "single", "fade", "mild", tame)]);
        assert_eq!((a.bag_err, a.word_err, a.digit_fail), (24, 24, 5));
        assert!((a.bag_pct() - 24.0).abs() < 1e-9, "(20 + 4) / 100 words, not (280 + 4) / 100");
        assert!((a.digit_per_1000() - 250.0).abs() < 1e-9, "(4 + 1) / 20 strings");
        assert_eq!(a.runaway, 1);
    }

    #[test]
    fn star_run_failures_are_counted_against_the_truths_star_runs() {
        let s = Score { star_runs: 4, star_missing: 1, star_extra: 3, ..sc(50, 0, 0, 0, 0, 0) };
        let a = Agg::of(&[row("a", "v1", "single", "fade", "mild", s)]);
        assert_eq!((a.star_runs, a.star_fail), (4, 3));
        let flood = Score { star_runs: 2, star_extra: 9, ..sc(50, 0, 0, 0, 0, 0) };
        assert_eq!(Agg::of(&[row("a", "v1", "single", "fade", "mild", flood)]).star_fail, 2, "capped at the 2 runs there are");
    }

    #[test]
    fn variants_with_no_reading_are_counted_apart_and_stay_out_of_the_rates() {
        let rows = [row("a", "v1", "single", "fade", "mild", sc(100, 10, 10, 10, 1, 0)), noread("a", "v2"), noread("a", "v3")];
        let a = Agg::of(&rows);
        assert_eq!((a.n, a.noread, a.words, a.digit_strings), (1, 2, 100, 10));
        assert!((a.bag_pct() - 10.0).abs() < 1e-9, "the two unread variants do not dilute the rate");
        assert_eq!(a.runaway, 0);
    }

    #[test]
    fn the_common_set_keeps_variants_every_reading_set_has() {
        let mut rows = vec![
            row("a", "v1", "single", "fade", "mild", sc(10, 0, 0, 0, 0, 0)),
            row("b", "v1", "single", "fade", "mild", sc(10, 0, 0, 0, 0, 0)),
            row("a", "v2", "single", "fade", "mild", sc(10, 0, 0, 0, 0, 0)),
            noread("b", "v2"),
            noread("a", "v3"),
            noread("b", "v3"),
            row("a", "v4", "single", "fade", "mild", sc(10, 0, 0, 0, 0, 0)),
            row("b", "v4", "single", "fade", "mild", sc(10, 0, 0, 0, 0, 0)),
        ];
        common(&mut rows, 2);
        let kept: Vec<(&str, &str)> = rows.iter().map(|r| (r.cfg.as_str(), r.variant.as_str())).collect();
        assert_eq!(kept, [("a", "v1"), ("b", "v1"), ("a", "v4"), ("b", "v4")]);
        // one reading set: every read variant is common
        let mut one = vec![row("a", "v1", "single", "fade", "mild", Score::default()), noread("a", "v2")];
        common(&mut one, 1);
        assert_eq!(one.len(), 1);
    }

    #[test]
    fn the_long_table_has_raw_counts_and_the_flags() {
        let wild = Score { read_words: 300, star_runs: 2, star_missing: 1, star_extra: 9, ..sc(20, 280, 290, 4, 0, 40) };
        let t = long_tsv(&[row("a", "v1", "single", "fade", "mild", wild), noread("a", "v2")]);
        let mut lines = t.lines();
        let head: Vec<&str> = lines.next().unwrap().split('\t').collect();
        let first: Vec<&str> = lines.next().unwrap().split('\t').collect();
        let second: Vec<&str> = lines.next().unwrap().split('\t').collect();
        assert_eq!(head.len(), first.len());
        let col = |name: &str| head.iter().position(|h| *h == name).unwrap();
        assert_eq!(
            (first[col("bag_err")], first[col("dig_fail")], first[col("star_fail")]),
            ("280", "40", "9"),
            "raw, not capped"
        );
        assert_eq!((first[col("noread")], first[col("runaway")], first[col("read_words")]), ("0", "1", "300"));
        assert_eq!((second[col("noread")], second[col("words")], second[col("bag_err")]), ("1", "50", "0"));
    }

    #[test]
    fn the_summary_has_a_table_per_view_and_a_column_per_reading_set() {
        let cfgs = vec!["V".to_string(), "O0".to_string()];
        let rows = vec![
            row("V", "a", "clean", "clean", "-", sc(100, 5, 5, 10, 1, 0)),
            row("O0", "a", "clean", "clean", "-", sc(100, 1, 1, 10, 0, 0)),
            row("V", "b", "single", "fade", "harsh", sc(100, 20, 30, 10, 2, 0)),
            row("O0", "b", "single", "fade", "harsh", sc(100, 2, 3, 10, 0, 0)),
            noread("V", "c"),
            row("O0", "c", "single", "fade", "mild", sc(100, 1, 1, 10, 0, 0)),
            row("V", "d", "mix", "stapled_bundle", "-", sc(100, 10, 10, 10, 0, 0)),
            row("O0", "d", "mix", "stapled_bundle", "-", sc(100, 10, 10, 10, 0, 0)),
        ];
        let text = summary(&rows, &cfgs);
        assert!(text.contains("| group | n variants | V | O0 |"), "{text}");
        assert!(text.contains("| clean | 1 | 5.00 / 5.00 / 100.0 | 1.00 / 1.00 / 0.0 |"), "{text}");
        assert!(text.contains("| single harsh | 1 | 30.00 / 20.00 / 200.0 | 3.00 / 2.00 / 0.0 |"), "{text}");
        assert!(text.contains("| fade | harsh | 1 | 200 / 20.0 / 30.0 | 0 / 2.0 / 3.0 |"), "{text}");
        assert!(text.contains("| fade | mild | 1 | 0 / 0.0 / 0.0 (noread 1) | 0 / 1.0 / 1.0 |"), "{text}");
        assert!(text.contains("| stapled_bundle | 1 | 0 / 10.0 / 10.0 | 0 / 10.0 / 10.0 |"), "{text}");
        assert!(!text.contains("orientation"), "a group with no rows is not listed");
        assert_eq!(cfg_names(&rows), ["V", "O0"]);
    }

    #[test]
    fn trap_sections_are_per_reading_set() {
        let mut r = row("V", "t", "single", "fade", "mild", sc(10, 0, 0, 0, 0, 0));
        r.trap = Some(TrapRow {
            outcome: TrapOutcome::Corrected,
            kind: "total_sum".into(),
            printed: "53.30".into(),
            expected: "43.30".into(),
        });
        let text = trap_sections(&[r, row("O0", "t", "single", "fade", "mild", Score::default())], &["V".into(), "O0".into()]);
        assert!(text.contains("trap pages, V") && !text.contains("trap pages, O0"), "{text}");
        assert!(text.contains("t\tp\tfade\tmild\tcorrected\ttotal_sum\t53.30\t43.30"), "{text}");
        assert!(text.contains("fade\tmild\t0\t1\t0\t0"), "{text}");
        assert_eq!(trap_sections(&[], &[]), "");
    }
}
