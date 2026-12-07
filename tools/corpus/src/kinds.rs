//! Document kinds by rule. The rules (keyword groups with weights, and conditions on whole-document
//! statistics) are a data file, `kinds.rules` in the crate folder, built into the program and
//! replaceable at run time; see the file's header for the format.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::features::{PageFeat, has_phrase, normalise};
use crate::ocr::PageScan;
use crate::roles::DocStats;

/// The rules built into the program.
pub const DEFAULT_RULES: &str = include_str!("../kinds.rules");

/// The kind of a document no rule scored high enough.
pub const UNKNOWN: &str = "unknown";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Title,
    First,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Ge,
    Le,
    Gt,
    Lt,
    Eq,
}

#[derive(Clone, Debug, PartialEq)]
enum Test {
    Phrases(Scope, Vec<String>),
    Stat(Vec<(String, Op, f64)>),
}

#[derive(Clone, Debug, PartialEq)]
struct Rule {
    kind: usize,
    weight: f64,
    test: Test,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rules {
    pub kinds: Vec<String>,
    list: Vec<Rule>,
    pub cap: usize,
    pub min_score: f64,
    pub low_margin: f64,
    /// Named thresholds (`param NAME VALUE`), usable as `$NAME` in conditions.
    pub params: BTreeMap<String, f64>,
}

/// A document's kind and how sure the rules are.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KindScore {
    pub kind: String,
    pub score: f64,
    pub second: String,
    pub second_score: f64,
    /// The best score is under twice `min_score`, or the lead over the second kind is under
    /// `low_margin`, or the kind is unknown.
    pub low_confidence: bool,
}

/// A condition's number: a literal, or `$name` of a `param` line above.
fn parse_value(v: &str, params: &BTreeMap<String, f64>) -> Option<f64> {
    let v = v.trim();
    match v.strip_prefix('$') {
        Some(name) => params.get(name).copied(),
        None => v.parse().ok(),
    }
}

fn parse_op(s: &str, params: &BTreeMap<String, f64>) -> Option<(String, Op, f64)> {
    for (tok, op) in [(">=", Op::Ge), ("<=", Op::Le), (">", Op::Gt), ("<", Op::Lt), ("=", Op::Eq)] {
        if let Some((name, value)) = s.split_once(tok) {
            let name = name.trim();
            DocStats::NAMES.contains(&name).then_some(())?;
            return Some((name.to_string(), op, parse_value(value, params)?));
        }
    }
    None
}

impl Rules {
    pub fn parse(text: &str) -> Result<Rules, String> {
        let mut r =
            Rules { kinds: Vec::new(), list: Vec::new(), cap: 3, min_score: 6.0, low_margin: 4.0, params: BTreeMap::new() };
        for (no, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let bad = |what: &str| format!("rules line {}: {what}", no + 1);
            // KIND WEIGHT SCOPE TERMS, separated by runs of spaces; or a setting.
            let mut parts = line.split_whitespace();
            let head = line.split_whitespace().next().unwrap_or("");
            if head == "param" {
                let name = parts.nth(1).ok_or_else(|| bad("param needs a name"))?;
                let v: f64 = parts.next().and_then(|v| v.parse().ok()).ok_or_else(|| bad("param needs a number"))?;
                if name.starts_with('$') || name.is_empty() {
                    return Err(bad("write a param name without $"));
                }
                r.params.insert(name.to_string(), v);
                continue;
            }
            if matches!(head, "cap" | "min_score" | "low_margin") {
                let v: f64 = parts.nth(1).and_then(|v| v.parse().ok()).ok_or_else(|| bad("needs a number"))?;
                match head {
                    "cap" => r.cap = v.max(1.0) as usize,
                    "min_score" => r.min_score = v,
                    _ => r.low_margin = v,
                }
                continue;
            }
            let kind = parts.next().ok_or_else(|| bad("no kind"))?;
            let weight: f64 = parts.next().and_then(|w| w.parse().ok()).ok_or_else(|| bad("bad weight"))?;
            let scope = parts.next().ok_or_else(|| bad("no scope"))?;
            let rest = parts.collect::<Vec<_>>().join(" ");
            if rest.is_empty() {
                return Err(bad("no terms"));
            }
            let test = match scope {
                "stat" => Test::Stat(
                    rest.split('&')
                        .map(|c| parse_op(c, &r.params).ok_or_else(|| bad(&format!("bad condition {:?}", c.trim()))))
                        .collect::<Result<_, _>>()?,
                ),
                "title" | "first" | "all" => {
                    let s = match scope {
                        "title" => Scope::Title,
                        "first" => Scope::First,
                        _ => Scope::All,
                    };
                    Test::Phrases(s, rest.split('|').map(normalise).filter(|p| !p.is_empty()).collect())
                }
                other => return Err(bad(&format!("unknown scope {other}"))),
            };
            let k = if let Some(k) = r.kinds.iter().position(|k| k == kind) {
                k
            } else {
                r.kinds.push(kind.to_string());
                r.kinds.len() - 1
            };
            r.list.push(Rule { kind: k, weight, test });
        }
        if r.kinds.is_empty() {
            return Err("no rules".into());
        }
        Ok(r)
    }

    pub fn builtin() -> Rules {
        Rules::parse(DEFAULT_RULES).expect("the built-in rules parse")
    }

    /// Every kind's score for one document.
    pub fn scores(&self, text: &DocText, stats: &DocStats) -> Vec<f64> {
        let mut s = vec![0.0; self.kinds.len()];
        for rule in &self.list {
            let hits = match &rule.test {
                Test::Phrases(scope, phrases) => {
                    let hay = match scope {
                        Scope::Title => &text.title,
                        Scope::First => &text.first,
                        Scope::All => &text.all,
                    };
                    phrases.iter().filter(|p| has_phrase(hay, p)).take(self.cap).count() as f64
                }
                Test::Stat(conds) => f64::from(u8::from(conds.iter().all(|(name, op, v)| {
                    let x = stats.get(name).unwrap_or(0.0);
                    match op {
                        Op::Ge => x >= *v,
                        Op::Le => x <= *v,
                        Op::Gt => x > *v,
                        Op::Lt => x < *v,
                        Op::Eq => (x - v).abs() < 1e-9,
                    }
                }))),
            };
            s[rule.kind] += rule.weight * hits;
        }
        s
    }

    pub fn classify(&self, text: &DocText, stats: &DocStats) -> KindScore {
        let s = self.scores(text, stats);
        let mut order: Vec<usize> = (0..s.len()).collect();
        // Highest score first; ties go to the kind listed first.
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
        let (b, c) = (order[0], order.get(1).copied().unwrap_or(order[0]));
        let best = s[b];
        let second = if order.len() > 1 { s[c] } else { 0.0 };
        let unknown = best < self.min_score;
        KindScore {
            kind: if unknown { UNKNOWN.into() } else { self.kinds[b].clone() },
            score: best,
            second: if order.len() > 1 { self.kinds[c].clone() } else { String::new() },
            second_score: second,
            low_confidence: unknown || best < 2.0 * self.min_score || best - second < self.low_margin,
        }
    }
}

/// The normalised text of a document, by scope.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DocText {
    pub title: String,
    pub first: String,
    pub all: String,
}

impl DocText {
    pub fn of(pages: &[PageScan], feats: &[PageFeat]) -> DocText {
        let live: Vec<&PageScan> = pages.iter().zip(feats).filter(|(_, f)| !f.blank).map(|(p, _)| p).collect();
        let mut title = String::new();
        for (i, p) in live.iter().take(2).enumerate() {
            let mut hs: Vec<f32> =
                p.lines.iter().filter(|l| l.t.chars().any(char::is_alphabetic)).map(crate::ocr::OcrLine::text_height).collect();
            hs.sort_by(f32::total_cmp);
            let med = hs.get(hs.len() / 2).copied().unwrap_or(0.0);
            // Lines in reading order: top to bottom.
            let mut lines: Vec<&crate::ocr::OcrLine> = p.lines.iter().collect();
            lines.sort_by(|a, b| a.b[1].total_cmp(&b.b[1]));
            for (j, l) in lines.iter().enumerate() {
                if (i == 0 && j < 5) || (med > 0.0 && l.text_height() >= 1.4 * med) {
                    title.push_str(&l.t);
                    title.push('\n');
                }
            }
        }
        let first: String = live.iter().take(3).map(|p| p.text()).collect();
        let all: String = pages.iter().map(PageScan::text).collect();
        DocText { title: normalise(&title), first: normalise(&first), all: normalise(&all) }
    }
}

/// Counts of kinds, for summaries.
pub fn tally<'a>(kinds: impl Iterator<Item = &'a str>) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for k in kinds {
        *m.entry(k.to_string()).or_default() += 1;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(title: &str, first: &str) -> DocText {
        DocText { title: normalise(title), first: normalise(first), all: normalise(&format!("{title}\n{first}")) }
    }

    #[test]
    fn the_built_in_rules_parse_and_name_every_kind() {
        let r = Rules::builtin();
        for k in [
            "trust",
            "will_estate",
            "contract_agreement",
            "corporate_deal",
            "deed_real_estate",
            "court_legal",
            "tax_form",
            "tax_notice_letter",
            "bank_statement",
            "brokerage_statement",
            "card_statement",
            "utility_or_phone_bill",
            "insurance",
            "medical",
            "receipt",
            "invoice",
            "payroll",
            "government_id_or_certificate",
            "letter_correspondence",
            "mail_envelope_or_flyer",
            "handwritten_note",
            "photo_or_graphic",
            "form_other",
        ] {
            assert!(r.kinds.iter().any(|x| x == k), "{k}");
        }
    }

    #[test]
    fn params_name_thresholds_for_stat_conditions() {
        let r = Rules::parse("param cut 0.4\na 5 stat hw_share >= $cut").unwrap();
        let hi = DocStats { hw_share: 0.5, ..DocStats::default() };
        let lo = DocStats { hw_share: 0.3, ..DocStats::default() };
        assert_eq!(r.scores(&text("", ""), &hi), vec![5.0]);
        assert_eq!(r.scores(&text("", ""), &lo), vec![0.0]);
        assert!(Rules::parse("a 5 stat hw_share >= $missing").unwrap_err().contains("missing"));
    }

    #[test]
    fn handwriting_and_pictures_decide_the_note_and_graphic_kinds() {
        let r = Rules::builtin();
        let words = |w: f64| DocStats { pages: 2.0, words_per_page: w, ..DocStats::default() };
        let written = DocStats { hw_share: 0.8, hw_any_share: 0.9, ..words(30.0) };
        assert_eq!(r.classify(&text("", ""), &written).kind, "handwritten_note");
        // Few words and no stroke evidence is not a handwritten note.
        assert_ne!(r.classify(&text("", ""), &words(30.0)).kind, "handwritten_note");
        let picture = DocStats { graphic_share: 0.4, ..words(10.0) };
        assert_eq!(r.classify(&text("", ""), &picture).kind, "photo_or_graphic");
        // A picture page that carries handwriting is the note.
        let both = DocStats { graphic_share: 0.4, hw_share: 0.8, ..words(10.0) };
        assert_eq!(r.classify(&text("", ""), &both).kind, "handwritten_note");
    }

    #[test]
    fn bad_lines_are_reported_with_their_number() {
        let e = Rules::parse("trust 5 nowhere a | b").unwrap_err();
        assert!(e.contains("line 1") && e.contains("nowhere"), "{e}");
        assert!(Rules::parse("trust 5 stat bogus >= 1").unwrap_err().contains("bogus"));
    }

    #[test]
    fn trust_contract_and_deal_documents() {
        let r = Rules::builtin();
        let st = DocStats { pages: 12.0, words_per_page: 350.0, ..DocStats::default() };
        let trust = r.classify(
            &text("THE SMITH FAMILY REVOCABLE TRUST", "The settlor declares that the trustee shall hold the trust estate"),
            &st,
        );
        assert_eq!(trust.kind, "trust");
        let deal = r.classify(
            &text(
                "STOCK PURCHASE AGREEMENT",
                "The Company agrees to sell shares of Series A Preferred Stock to the Purchaser at the Closing, per share",
            ),
            &st,
        );
        assert_eq!(deal.kind, "corporate_deal");
        let lease =
            r.classify(&text("RESIDENTIAL LEASE", "This Agreement is entered into by Landlord and Tenant. The term shall"), &st);
        assert_eq!(lease.kind, "contract_agreement");
    }

    #[test]
    fn a_document_without_cues_is_unknown_and_low_confidence() {
        let k = Rules::builtin().classify(&text("blue", "green yellow"), &DocStats { pages: 9.0, ..DocStats::default() });
        assert_eq!(k.kind, UNKNOWN);
        assert!(k.low_confidence);
    }

    #[test]
    fn statistics_rules_apply() {
        let r = Rules::parse("a 1 first x\nb 5 stat pages <= 2 & words_per_page < 300").unwrap();
        let st = DocStats { pages: 1.0, words_per_page: 100.0, ..DocStats::default() };
        assert_eq!(r.scores(&text("", "x"), &st), vec![1.0, 5.0]);
    }
}
