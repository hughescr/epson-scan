//! The realistic document family: every figure printed on a page is re-derived from the page's own truth
//! lines (sums, rates, running balances, dates, check digits), and every trap twin is checked against its
//! base page. No ImageMagick is needed: the truth comes from the page specs, not from rendered images.

use std::collections::BTreeSet;

use synth::docs::fmt::{Date, bp_of, date, parse_date, parse_money};
use synth::docs::{self, DocDef, ids};
use synth::page::PageFamily;
use synth::trap::{self, Trap};

// ---- helpers ----------------------------------------------------------------------------------------

fn def(name: &str) -> DocDef {
    docs::registry().into_iter().find(|d| d.name == name).unwrap_or_else(|| panic!("no document {name}"))
}

/// Truth lines of every page of document `name`.
fn pages(name: &str) -> Vec<Vec<String>> {
    docs::build(&def(name), false).iter().map(|p| p.truth()).collect()
}

fn lines(name: &str) -> Vec<String> {
    pages(name).concat()
}

/// Every money token on a line, in cents (`$1,234.56`, `-5.00`, `(3.00)` and so on).
fn money_in(line: &str) -> Vec<i64> {
    line.split_whitespace().filter_map(parse_money).collect()
}

/// The first line that starts with `prefix`.
fn line<'a>(l: &'a [String], prefix: &str) -> &'a str {
    l.iter().map(String::as_str).find(|x| x.starts_with(prefix)).unwrap_or_else(|| panic!("no line starting {prefix:?}"))
}

/// The last money token on the first line that starts with `prefix`.
fn amt(l: &[String], prefix: &str) -> i64 {
    *money_in(line(l, prefix)).last().unwrap_or_else(|| panic!("no money on line {prefix:?}"))
}

/// The money tokens of the line after the first line that contains `needle`.
fn below(l: &[String], needle: &str) -> Vec<i64> {
    let i = l.iter().position(|x| x.contains(needle)).unwrap_or_else(|| panic!("no line containing {needle:?}"));
    money_in(&l[i + 1])
}

/// A whole-number token: `$ 118,640`, `(3,250)`, `22,000`.
fn whole_tok(t: &str) -> Option<i64> {
    let s: String = t.chars().filter(|c| !matches!(c, '$' | ',' | '(' | ')')).collect();
    if s.is_empty() || !s.chars().all(|c| c.is_ascii_digit() || c == '-') {
        return None;
    }
    let v = s.parse::<i64>().ok()?;
    Some(if t.contains('(') { -v } else { v })
}

/// The first whole number after `label` on the first line that contains `label`.
fn num_after(l: &[String], label: &str) -> i64 {
    let s = l.iter().find(|x| x.contains(label)).unwrap_or_else(|| panic!("no line containing {label:?}"));
    let rest = &s[s.find(label).unwrap() + label.len()..];
    rest.split_whitespace().find_map(whole_tok).unwrap_or_else(|| panic!("no number after {label:?}"))
}

const MONTHS: [&str; 12] =
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const WEEKDAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

/// Every long date (`[Weekday, ]Month d, yyyy`) on a line, with the weekday word if one precedes it.
fn long_dates(line: &str) -> Vec<(Option<String>, Date)> {
    let toks: Vec<&str> = line.split_whitespace().collect();
    let mut out = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        let Some(m) = MONTHS.iter().position(|n| n == t) else { continue };
        let (Some(d), Some(y)) = (toks.get(i + 1), toks.get(i + 2)) else { continue };
        let (Ok(d), Ok(y)) = (d.trim_end_matches(',').parse::<u32>(), y.trim_end_matches(['.', ',', ';']).parse::<i32>()) else {
            continue;
        };
        // a month name followed by two numbers is a date only if they look like a day and a year
        // ("May 2024 1187 33" in a usage table is not)
        if !(1..=31).contains(&d) || !(1990..=2100).contains(&y) || !t.chars().next().is_some_and(char::is_uppercase) {
            continue;
        }
        let wd = i.checked_sub(1).map(|j| toks[j].trim_end_matches(',')).filter(|w| WEEKDAYS.contains(w)).map(str::to_string);
        out.push((wd, date(y, m as u32 + 1, d)));
    }
    out
}

/// The first long date on the first line that starts with `prefix`; a date that wraps onto the next two
/// lines of a paragraph still counts.
fn first_long_date(l: &[String], prefix: &str) -> Date {
    let i = l.iter().position(|x| x.starts_with(prefix)).unwrap_or_else(|| panic!("no line starting {prefix:?}"));
    let text = l[i..l.len().min(i + 3)].join(" ");
    long_dates(&text).first().unwrap_or_else(|| panic!("no date after {prefix:?}")).1
}

/// Whole-number tokens of the line after the first line that contains `needle`.
fn below_whole(l: &[String], needle: &str) -> Vec<i64> {
    let i = l.iter().position(|x| x.contains(needle)).unwrap_or_else(|| panic!("no line containing {needle:?}"));
    l[i + 1].split_whitespace().filter_map(whole_tok).collect()
}

fn all_docs() -> Vec<DocDef> {
    docs::registry()
}

// ---- the family as a whole --------------------------------------------------------------------------

#[test]
fn registry_shape() {
    let reg = all_docs();
    assert_eq!(reg.len(), 27, "documents");
    let twins = reg.iter().filter(|d| d.has_twin).count();
    assert_eq!(twins, 11, "documents with a trap twin");
    let names: BTreeSet<_> = reg.iter().map(|d| d.name).collect();
    assert_eq!(names.len(), reg.len(), "document names are unique");
    let pages = docs::all_pages();
    let ids: BTreeSet<_> = pages.iter().map(|p| p.id.clone()).collect();
    assert_eq!(ids.len(), pages.len(), "page ids are unique");
    assert!(ids.iter().all(|i| i.starts_with("rd_")));
    let base: usize = reg.iter().map(|d| docs::build(d, false).len()).sum();
    assert_eq!(base, 36, "base pages");
    assert_eq!(pages.len(), 36 + 11, "base pages plus one trap page per twin");
    for p in &pages {
        assert!(!p.truth().is_empty(), "{} has no truth", p.id);
        assert!(p.rows.iter().all(|r| !r.is_empty()), "{} has an empty row", p.id);
    }
}

#[test]
fn the_required_document_types_are_present() {
    let kinds: Vec<String> = all_docs().iter().map(|d| d.kind.to_lowercase()).collect();
    for need in [
        "cp2000",
        "cp14",
        "5071c",
        "w-2",
        "1099-int",
        "1099-div",
        "1099-nec",
        "1098",
        "k-1",
        "checking",
        "credit card",
        "electric",
        "wireless",
        "explanation of benefits",
        "medical bill",
        "pharmacy",
        "grocery",
        "restaurant",
        "hardware",
        "commercial invoice",
        "purchase order",
        "pay stub",
        "lease",
        "property tax",
        "vehicle registration",
        "hoa",
        "cra notice of assessment",
    ] {
        assert!(kinds.iter().any(|k| k.contains(need)), "no document of type {need}");
    }
}

#[test]
fn every_twin_differs_from_its_base_in_one_printed_value() {
    for d in all_docs().iter().filter(|d| d.has_twin) {
        let base = docs::build(d, false);
        let twin = docs::build(d, true);
        assert_eq!(twin.len(), 1, "{}: exactly one trap page", d.name);
        let t = &twin[0];
        let b = base.iter().find(|p| p.id == docs::base_of(&t.id)).unwrap_or_else(|| panic!("{}: no base page", t.id));
        let (bt, tt) = (b.truth(), t.truth());
        assert_eq!(bt.len(), tt.len(), "{}: same number of truth lines", t.id);
        let diff: Vec<usize> = (0..bt.len()).filter(|&i| bt[i] != tt[i]).collect();
        let trap = t.trap.as_ref().expect("trap");
        assert_eq!(diff, vec![trap.line], "{}: only the trap line differs", t.id);
        assert!(tt[trap.line].contains(&trap.printed), "{}: printed value on the trap line", t.id);
        assert!(bt[trap.line].contains(&trap.expected), "{}: expected value on the base line", t.id);
        assert_ne!(trap.printed, trap.expected);
        assert!(b.trap.is_none(), "{}: a base page carries no trap", b.id);
        assert!(!trap.kind.is_empty() && !trap.field.is_empty());
        // the shapes (rules, boxes) are identical: only text may change
        assert_eq!(b.shapes.len(), t.shapes.len());
    }
}

#[test]
fn weekdays_and_dates_are_valid() {
    for d in all_docs() {
        for l in lines(d.name) {
            for (wd, dt) in long_dates(&l) {
                assert!(dt.d >= 1 && dt.d <= synth::docs::fmt::days_in_month(dt.y, dt.m), "{}: bad date in {l:?}", d.name);
                if let Some(w) = wd {
                    assert_eq!(dt.weekday_name(), w, "{}: wrong weekday in {l:?}", d.name);
                }
            }
            // receipt header: `MON 03/10/2025 4:52 PM`
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() >= 2
                && t[0].len() == 3
                && t[0].chars().all(|c| c.is_ascii_uppercase())
                && let Some(dt) = parse_date(t[1])
            {
                assert_eq!(dt.weekday_name()[..3].to_uppercase(), t[0], "{}: wrong weekday in {l:?}", d.name);
            }
        }
    }
}

#[test]
fn identities_are_invented() {
    for d in all_docs() {
        for l in lines(d.name) {
            let toks: Vec<&str> = l.split_whitespace().collect();
            for t in &toks {
                let b = t.as_bytes();
                // 555 numbers must be in the fictional block 0100-0199
                if let Some(p) = t.find("-555-") {
                    let tail = &t[p + 5..];
                    if tail.len() >= 4 && tail[..4].chars().all(|c| c.is_ascii_digit()) {
                        assert!(tail.starts_with("01"), "{}: {t} is not a 555-01xx number", d.name);
                    }
                }
                // a printed full SSN (###-##-####) must start 9xx or 000
                if b.len() == 11
                    && b[3] == b'-'
                    && b[6] == b'-'
                    && b.iter().enumerate().all(|(i, c)| i == 3 || i == 6 || c.is_ascii_digit())
                {
                    assert!(t.starts_with('9') || t.starts_with("000"), "{}: SSN {t} not in an unassigned area", d.name);
                }
            }
        }
    }
}

#[test]
fn page_family_selector() {
    let stress = [
        "blank_footer",
        "dense_table",
        "fine_5pt",
        "grey_text",
        "invoice_small",
        "ledger_digits",
        "margin_stamp",
        "mixed_columns",
        "page_codes",
        "page_dense",
        "page_ids",
        "page_letter",
        "page_small",
        "page_table",
        "paragraph_gaps",
        "receipt_narrow",
        "skew_neg",
        "skew_pos",
        "tiny_fields",
    ];
    for id in stress {
        assert!(PageFamily::Stress.contains(id) && PageFamily::All.contains(id) && !PageFamily::Realistic.contains(id), "{id}");
    }
    for p in docs::all_pages() {
        assert!(PageFamily::Realistic.contains(&p.id) && PageFamily::All.contains(&p.id) && !PageFamily::Stress.contains(&p.id));
    }
    assert_eq!(PageFamily::from_name("stress"), Some(PageFamily::Stress));
    assert_eq!(PageFamily::from_name("realistic"), Some(PageFamily::Realistic));
    assert_eq!(PageFamily::from_name("all"), Some(PageFamily::All));
    assert_eq!(PageFamily::from_name("both"), None);
}

#[test]
fn trap_metadata_round_trips_through_meta_json() {
    let dir = std::env::temp_dir().join(format!("synth-trap-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let t = Trap {
        kind: "total_sum".into(),
        field: "Total".into(),
        line: 7,
        printed: "56.98".into(),
        expected: "55.98".into(),
        note: "n".into(),
    };
    std::fs::write(dir.join("a.meta.json"), serde_json::json!({ "id": "a", "trap": t.to_json() }).to_string()).unwrap();
    std::fs::write(dir.join("b.meta.json"), serde_json::json!({ "id": "b", "trap": null }).to_string()).unwrap();
    assert_eq!(trap::load(&dir, "a").unwrap(), Some(t));
    assert_eq!(trap::load(&dir, "b").unwrap(), None);
    assert_eq!(trap::load(&dir, "missing").unwrap(), None, "a stress page has no meta file");
    std::fs::remove_dir_all(&dir).ok();
}

// ---- IRS notices ------------------------------------------------------------------------------------

#[test]
fn cp2000_arithmetic() {
    let p = pages("cp2000");
    let l = p.concat();
    let (inc, pen, int, total) = (
        amt(&l, "Increase in tax $"),
        amt(&l, "Accuracy-related penalty (20%"),
        amt(&l, "Interest charges through"),
        amt(&l, "Total amount you owe"),
    );
    assert_eq!(pen, bp_of(inc, 2000), "20% penalty");
    assert_eq!(total, inc + pen + int);
    // page 2: reported - on return = difference; the differences sum; 22% of that is the increase
    let mut sum = 0;
    for r in p[1].iter().filter(|r| r.contains(" Form 1099-")) {
        let m = money_in(r);
        assert_eq!(m.len(), 3, "{r}");
        assert_eq!(m[0] - m[1], m[2], "{r}");
        sum += m[2];
    }
    assert_eq!(amt(&p[1], "Total additional income"), sum);
    assert_eq!(inc, bp_of(sum, 2200));
    assert_eq!(amt(&p[1], "Increase in tax"), inc);
    // page 3: response form repeats the total; the scanline carries it in cents
    assert_eq!(amt(&p[2], "Amount you owe if you agree"), total);
    assert!(p[2].last().unwrap().contains(&total.to_string()));
    let notice = first_long_date(&l, "Notice date");
    assert_eq!(first_long_date(&l, "Response due").days() - notice.days(), 30);
}

#[test]
fn cp2000_cites_the_amounts_that_the_1099s_print() {
    let l = lines("cp2000");
    let nec = below(&lines("1099nec"), "1 Nonemployee compensation")[0];
    let div = amt(&lines("1099div"), "Tern Hill");
    assert_eq!(money_in(line(&l, "Brightwater"))[0], nec);
    assert_eq!(money_in(line(&l, "Tern Hill"))[0], div);
}

#[test]
fn cp14_arithmetic() {
    let p = pages("cp14");
    let l = p.concat();
    let tax = amt(&l, "Unpaid tax shown");
    let pen = amt(&l, "Failure-to-pay penalty (0.5% a month for 2 months)");
    let int = amt(&l, "Interest charges");
    let due = amt(&l, "Amount due immediately");
    assert_eq!(pen, 2 * bp_of(tax, 50));
    assert_eq!(due, tax + pen + int);
    assert_eq!(amt(&p[0], "Amount due"), due);
    assert_eq!(amt(&p[1], "Amount due"), due);
    assert!(p[1].last().unwrap().contains(&due.to_string()), "scanline carries the amount in cents");
    let notice = first_long_date(&l, "Notice date");
    assert_eq!(first_long_date(&l, "Pay by").days() - notice.days(), 21);
}

#[test]
fn letter_5071c_names_the_same_taxpayer_as_the_1099_div() {
    let l = lines("5071c");
    let div = lines("1099div");
    assert_eq!(line(&l, "Desmond"), line(&div, "Desmond R. Achterberg"));
    let ssn_tail = |ls: &[String], p: &str| line(ls, p).rsplit('-').next().unwrap().to_string();
    assert_eq!(ssn_tail(&l, "Taxpayer ID number"), ssn_tail(&div, "19-5521039"));
    assert!(l.iter().any(|x| x.contains("1308 Wexford Terrace")) && div.iter().any(|x| x.contains("1308 Wexford Terrace")));
    assert_eq!(first_long_date(&l, "Tax period"), date(2024, 12, 31));
}

// ---- tax forms --------------------------------------------------------------------------------------

#[test]
fn w2_arithmetic() {
    let l = lines("w2");
    let b12 = below(&l, "1 Wages, tips");
    let (box1, box2) = (b12[0], b12[1]);
    let b34 = below(&l, "3 Social security wages");
    let (box3, box4) = (b34[0], b34[1]);
    let b56 = below(&l, "5 Medicare wages");
    let (box5, box6) = (b56[0], b56[1]);
    assert_eq!(box4, bp_of(box3, 620), "box 4 is 6.2% of box 3");
    assert_eq!(box6, bp_of(box5, 145), "box 6 is 1.45% of box 5");
    assert!(box3 <= 16_860_000, "2024 social security wage base");
    assert_eq!(box5, box3);
    let deferral = *money_in(line(&l, "4417 Larkspur Lane D")).last().unwrap();
    assert_eq!(box1, box3 - deferral, "box 1 excludes the 401(k) deferral");
    assert!(box2 > 0 && box2 < box1);
    // the state wages equal box 1; the employee ID digits are an invented SSN
    assert!(l.iter().any(|x| x.starts_with("912-45-")), "9xx SSN");
    assert_eq!(money_in(line(&l, "OH 5520"))[0], box1);
}

#[test]
fn form_1099_int_amounts_are_consistent() {
    let l = lines("1099int");
    let box1 = amt(&l, "Lakeshore Community Credit Union");
    let box2 = below(&l, "2 Early withdrawal penalty")[0];
    let b34 = below(&l, "3 Interest on U.S. Savings Bonds");
    let (box3, box4) = (b34[0], b34[1]);
    assert!(box1 > 0 && box2 > 0 && box3 > 0);
    assert!(box4 <= box1 + box3, "withholding cannot exceed the interest paid");
    assert!(l.iter().any(|x| x.contains("***-**-")), "the recipient's TIN is masked");
    assert!(l.iter().any(|x| x.contains("2 Early withdrawal penalty")), "base page prints the correct box label");
}

#[test]
fn form_1099_div_amounts_are_consistent() {
    let l = lines("1099div");
    let box1a = amt(&l, "Tern Hill Investment Services LLC");
    let box1b = below(&l, "1b Qualified dividends")[0];
    let box2a = below(&l, "2a Total capital gain")[0];
    let box5 = below(&l, "5 Section 199A dividends")[0];
    assert!(box1b <= box1a, "qualified dividends are part of the ordinary dividends");
    assert!(box5 <= box1a, "section 199A dividends are part of the ordinary dividends");
    assert!(box2a > 0);
}

#[test]
fn form_1099_nec_amounts_are_consistent() {
    let l = lines("1099nec");
    let box1 = below(&l, "1 Nonemployee compensation")[0];
    assert!(box1 >= 60_000, "reporting threshold is $600");
    assert_eq!(below(&l, "5 State tax withheld")[1], box1, "state income (box 7) is the same compensation");
}

#[test]
fn form_1098_interest_follows_from_the_principal() {
    let l = lines("1098");
    let interest = amt(&l, "Cardinal Ridge Mortgage Servicing");
    let principal = below(&l, "2 Outstanding mortgage principal")[0];
    // a 30-year loan at 3% to 8% pays between 3% and 8% of the year's opening principal in interest
    assert!(
        interest * 100 > principal * 2 && interest * 100 < principal * 8,
        "implied rate {}",
        interest as f64 / principal as f64
    );
    let originated = parse_date(line(&l, "08/12/2021").split_whitespace().next().unwrap()).unwrap();
    assert_eq!((originated.y, originated.m, originated.d), (2021, 8, 12));
}

#[test]
fn k1_capital_account_and_self_employment_foot() {
    let l = lines("k1");
    let box1 = below_whole(&l, "1 Ordinary business income (loss)")[0];
    let box12 = below_whole(&l, "1 Ordinary business income (loss)")[1];
    let box2 = below_whole(&l, "B Partnership's name")[0];
    let box4a = below_whole(&l, "4a Guaranteed payments for services")[0];
    let box4c = below_whole(&l, "4c Total guaranteed payments")[0];
    let box14 = below_whole(&l, "C IRS center")[0];
    let box5 = below_whole(&l, "5 Interest income")[0];
    let box6a = below_whole(&l, "G General partner")[0];
    let box9a = below_whole(&l, "K Partner's share of liabilities")[0];
    let box19 = below_whole(&l, "19 Distributions")[0];
    assert_eq!(box4c, box4a, "no capital guaranteed payments, so 4c is 4a");
    assert_eq!(box14, box1 + box4c, "box 14A self-employment earnings");
    // current-year net income = box 1 + 2 + 5 + 6a + 9a - section 179 (box 12)
    let income = box1 + box2 + box5 + box6a + box9a - box12;
    assert_eq!(num_after(&l, "Current year net income (loss)"), income);
    // capital account roll-forward
    let (begin, contributed, other, withdrawn, ending) = (
        num_after(&l, "Beginning capital account"),
        num_after(&l, "Capital contributed during the year"),
        num_after(&l, "Other increase (decrease)"),
        num_after(&l, "Withdrawals & distributions"),
        num_after(&l, "Ending capital account"),
    );
    assert_eq!(begin + contributed + income + other - withdrawn, ending);
    assert_eq!(withdrawn, box19, "distributions in box 19 are the capital-account withdrawals");
    // profit, loss and capital percentages are printed for the beginning and the end of the year
    assert!(l.iter().any(|x| x == "Profit 25.0000 % Profit 25.0000 %"));
}

// ---- bank and card ----------------------------------------------------------------------------------

#[test]
fn bank_statement_running_balance_and_summary() {
    let l = lines("bank");
    let begin = amt(&l, "Beginning balance on");
    let ending = amt(&l, "Ending balance on");
    let deposits = amt(&l, "Deposits and other credits");
    let withdrawals = amt(&l, "Withdrawals and other debits").abs();
    assert_eq!(begin + deposits - withdrawals, ending);
    assert!(
        l.contains(&format!("Beginning balance {}", synth::docs::fmt::money(begin))),
        "the opening row repeats the beginning balance"
    );
    let mut bal = begin;
    let (mut dep, mut wd, mut n_dep, mut n_wd) = (0, 0, 0, 0);
    let mut prev_day = 1u32;
    let mut after: Vec<(u32, i64)> = Vec::new(); // (day of month, balance after the posting)
    for r in l.iter().filter(|r| r.len() > 6 && r.as_bytes()[2] == b'/' && r[..2].chars().all(|c| c.is_ascii_digit())) {
        let (mm, dd) = (r[..2].parse::<u32>().unwrap(), r[3..5].parse::<u32>().unwrap());
        assert!(mm == 1 && dd >= prev_day, "transactions are in date order within the period: {r}");
        prev_day = dd;
        let m = money_in(r);
        let (amount, new_bal) = (m[m.len() - 2], m[m.len() - 1]);
        let delta = new_bal - bal;
        assert_eq!(delta.abs(), amount, "running balance: {r}");
        if delta > 0 {
            dep += delta;
            n_dep += 1;
        } else {
            wd -= delta;
            n_wd += 1;
        }
        bal = new_bal;
        after.push((dd, bal));
    }
    assert_eq!((dep, wd), (deposits, withdrawals));
    assert_eq!(bal, ending);
    assert!(l.iter().any(|x| x.contains(&format!("({n_dep})"))) && l.iter().any(|x| x.contains(&format!("({n_wd})"))), "counts");
    // average daily ledger balance: the balance at the end of each of the 31 days, averaged
    let mut sum = 0i64;
    for day in 1..=31u32 {
        sum += after.iter().rfind(|(d, _)| *d <= day).map_or(begin, |(_, b)| *b);
    }
    assert_eq!(amt(&l, "Average daily ledger balance"), (sum * 2 + 31) / 62);
    // the routing number passes the ABA check digit and sits in an unassigned Federal Reserve range
    let routing = line(&l, "Routing number").rsplit(' ').next().unwrap();
    assert!(ids::aba_valid(routing), "ABA check digit of {routing}");
    assert!(!ids::aba_prefix_assigned(routing), "an invented routing number must not be a real bank's");
}

#[test]
fn credit_card_statement_interest_balance_and_luhn() {
    let p = pages("card");
    let l = p.concat();
    let prev = amt(&l, "Previous balance");
    let purchases_summary = amt(&l, "Purchases +");
    let interest = amt(&l, "Interest charged +");
    let new_bal = amt(&l, "New balance");
    let min_due = amt(&l, "Minimum payment due");
    let limit = amt(&l, "Credit limit");
    let avail = amt(&l, "Available credit");
    // transactions
    let mut purchases = 0;
    let mut credits = 0;
    let mut running: Vec<(Date, i64)> = Vec::new();
    for r in l.iter().filter(|r| r.len() > 17 && r.as_bytes()[2] == b'/' && r.as_bytes()[8] == b' ' && r.as_bytes()[11] == b'/') {
        let post = parse_date(r.split_whitespace().nth(1).unwrap()).unwrap();
        let a = *money_in(r).last().unwrap();
        running.push((post, a));
        if a > 0 {
            purchases += a;
        } else {
            credits -= a;
        }
    }
    assert_eq!(purchases, purchases_summary);
    assert_eq!(purchases, amt(&l, "Total purchases"));
    assert_eq!(credits, amt(&l, "Total payments and credits").abs());
    assert_eq!(new_bal, prev - credits + purchases + interest);
    assert_eq!(avail, limit - new_bal);
    assert_eq!(min_due, 3_500.max(bp_of(new_bal, 100) + interest).min(new_bal));
    // average daily balance and the interest on it
    let (open, close) = (date(2025, 2, 7), date(2025, 3, 6));
    let days = close.days() - open.days() + 1;
    let (mut bal, mut sum) = (prev, 0i64);
    for d in 0..days {
        let day = open.plus(d);
        bal += running.iter().filter(|(p, _)| *p == day).map(|(_, a)| a).sum::<i64>();
        sum += bal;
    }
    let adb = (sum * 2 + days) / (2 * days);
    let calc = l.iter().find(|x| x.starts_with("Purchases ") && x.contains("24.99%")).expect("interest calculation row");
    assert_eq!(money_in(calc), vec![adb, interest], "average daily balance and the interest on it");
    let apr_bp = 2499;
    assert_eq!(interest, (adb * apr_bp * days * 2 + 10_000 * 365) / (2 * 10_000 * 365));
    assert!(l.iter().any(|x| x.contains(&format!("24.99% {days} "))), "days in cycle");
    // the account number passes the Luhn check and the coupon scanline starts with it
    let acct_line = line(&l, "Cobalt Mesa Bank Cobalt Mesa Rewards Card Account number");
    let acct: String = acct_line.split("Account number ").nth(1).unwrap().split_whitespace().take(4).collect();
    assert!(ids::luhn_valid(&acct), "Luhn check of {acct}");
    assert!(p[0].last().unwrap().starts_with(&acct), "scanline starts with the account number");
}

// ---- bills ------------------------------------------------------------------------------------------

fn rate_1e4(tok: &str) -> i64 {
    tok.trim_start_matches('$').replace('.', "").parse::<i64>().unwrap()
}

#[test]
fn utility_bill_energy_tiers_and_taxes() {
    let p = pages("utility");
    let l = p.concat();
    let read = line(&l, "A4471982");
    let t: Vec<&str> = read.split_whitespace().collect();
    let (prev, now): (i64, i64) = (t[1].replace(',', "").parse().unwrap(), t[2].replace(',', "").parse().unwrap());
    let kwh = now - prev;
    assert_eq!(t[4].parse::<i64>().unwrap(), kwh);
    assert_eq!(line(&l, "Electricity used").split_whitespace().nth(2).unwrap().parse::<i64>().unwrap(), kwh);
    let energy = |qty: i64, rate: i64| (qty * rate + 50) / 100;
    let mut sum = amt(&l, "Customer charge");
    for (prefix, qty) in [
        ("Energy charge, first 1,000 kWh", kwh.min(1000)),
        ("Energy charge, over 1,000 kWh", (kwh - 1000).max(0)),
        ("Fuel charge", kwh),
        ("Storm protection recovery", kwh),
    ] {
        let toks: Vec<&str> = line(&l, prefix).split_whitespace().collect();
        let rate = rate_1e4(toks.iter().find(|x| x.starts_with("$0.")).unwrap());
        let amount = *money_in(line(&l, prefix)).last().unwrap();
        assert_eq!(amount, energy(qty, rate), "{prefix}");
        sum += amount;
    }
    assert_eq!(amt(&l, "Electric service subtotal"), sum);
    let gross_receipts = (sum * 25_641 + 500_000) / 1_000_000;
    assert_eq!(amt(&l, "Gross receipts tax"), gross_receipts);
    let franchise = bp_of(sum, 590);
    assert_eq!(amt(&l, "Municipal franchise fee"), franchise);
    let current = sum + gross_receipts + franchise;
    assert_eq!(amt(&l, "Total current electric charges"), current);
    assert_eq!(amt(&l, "Current electric charges"), current);
    // the prior balance was paid; the total due is the current charges only
    assert_eq!(amt(&l, "Previous balance"), -amt(&l, "Payment received"));
    assert_eq!(amt(&l, "Balance forward"), 0);
    assert_eq!(amt(&l, "Total amount due"), current);
    let scan = p[0].last().unwrap();
    assert!(scan.contains(&format!("{current:010}")), "scanline amount {scan}");
    // billing period days and usage history
    let period = line(&l, "Billing period");
    let d: Vec<Date> = period.split_whitespace().filter_map(parse_date).collect();
    let days = d[1].days() - d[0].days() + 1;
    assert_eq!(line(&l, "Days in period").split_whitespace().last().unwrap().parse::<i64>().unwrap(), days);
    assert!(l.iter().any(|x| x.contains(&format!("Jan 2025 {kwh} {days}"))), "history repeats this month");
    let per_day = (kwh * 200 + days) / (2 * days);
    assert_eq!(amt(&l, "Average per day"), per_day, "average kWh per day, to hundredths");
}

#[test]
fn phone_bill_lines_taxes_and_totals() {
    let p = pages("phone");
    let l = p.concat();
    // page 2: per-line detail
    let mut totals = Vec::new();
    let mut i = 0;
    let p2 = &p[1];
    while i < p2.len() {
        if p2[i].starts_with("512-555-") {
            let mut j = i + 1;
            let (mut plan, mut disc, mut device, mut fee, mut e911, mut tax, mut total) = (0, 0, 0, 0, 0, 0, 0);
            while !p2[j].starts_with("Line total") {
                let a = *money_in(&p2[j]).last().unwrap();
                match &p2[j] {
                    s if s.starts_with("Unlimited") => plan = a,
                    s if s.starts_with("Autopay") => disc = a,
                    s if s.starts_with("Device") => device = a,
                    s if s.starts_with("Administrative") => fee = a,
                    s if s.starts_with("Texas 911") => e911 = a,
                    s if s.starts_with("Sales tax") => tax = a,
                    s => panic!("unexpected line {s}"),
                }
                j += 1;
            }
            total += amt(&p2[j..], "Line total");
            assert_eq!(tax, bp_of(plan + disc + fee, 825), "8.25% of service and fees");
            assert_eq!(total, plan + disc + device + fee + e911 + tax);
            totals.push((total, plan + disc + fee + e911, device, tax));
            i = j;
        }
        i += 1;
    }
    assert_eq!(totals.len(), 3);
    let grand: i64 = totals.iter().map(|t| t.0).sum();
    assert_eq!(amt(&p[1], "Total of all lines"), grand);
    assert_eq!(amt(&l, "Total amount due"), grand);
    assert_eq!(amt(&l, "Monthly service and fees"), totals.iter().map(|t| t.1).sum::<i64>());
    assert_eq!(amt(&l, "Device payments"), totals.iter().map(|t| t.2).sum::<i64>());
    assert_eq!(amt(&l, "Taxes"), totals.iter().map(|t| t.3).sum::<i64>());
    assert_eq!(amt(&l, "Previous balance"), -amt(&l, "Payment received"));
    // the by-line table on page 1 repeats the totals
    for (r, t) in p[0].iter().filter(|r| r.starts_with("512-555-")).zip(&totals) {
        assert_eq!(*money_in(r).last().unwrap(), t.0, "{r}");
    }
}

#[test]
fn property_tax_mills_credits_and_installments() {
    let p = pages("proptax");
    let l = p.concat();
    let market = amt(&l, "Appraised market value");
    let assessed = amt(&l, "Taxable value");
    assert_eq!(assessed, market * 35 / 100);
    let mut gross = 0;
    let mut mills = 0;
    let mut n = 0;
    let first = p[1].iter().position(|r| r.starts_with("Taxing unit")).unwrap() + 1;
    let last = p[1].iter().position(|r| r.starts_with("Total ")).unwrap();
    for r in &p[1][first..last] {
        let m = money_in(r);
        // mills (hundredths) then tax
        assert_eq!(m[1], (assessed * m[0] + 50_000) / 100_000, "{r}");
        gross += m[1];
        mills += m[0];
        n += 1;
    }
    assert_eq!(n, 6);
    let total_row = money_in(line(&p[1], "Total "));
    assert_eq!(total_row, vec![mills, gross]);
    assert_eq!(amt(&l, "Total effective tax rate"), mills);
    assert_eq!(amt(&l, "Gross real estate tax"), gross);
    let rollback = bp_of(gross, 1000);
    let owner = bp_of(gross, 250);
    assert_eq!(amt(&l, "Less 10%"), -rollback);
    assert_eq!(amt(&l, "Less 2.5%"), -owner);
    let net = gross - rollback - owner + amt(&l, "Special assessment");
    assert_eq!(amt(&l, "Net annual tax"), net);
    let (h1, h2) = (amt(&p[1], "First half"), amt(&p[1], "Second half"));
    assert_eq!(h1 + h2, net);
    assert!((h1 - h2).abs() <= 1);
    assert_eq!(amt(&p[1], "Total annual tax"), net);
    assert_eq!(amt(&p[0], "Amount due"), h1);
    assert!(first_long_date(&l, "First half") < first_long_date(&l, "Second half"));
}

// ---- medical ----------------------------------------------------------------------------------------

#[test]
fn eob_cost_sharing_foots() {
    let l = lines("eob");
    let mut sums = [0i64; 7];
    let mut ded_left = 12_000;
    let mut n = 0;
    for r in l.iter().filter(|r| r.len() > 5 && r[..5].chars().all(|c| c.is_ascii_digit()) && r.as_bytes()[5] == b' ') {
        let m = money_in(r);
        assert_eq!(m.len(), 7, "{r}");
        let (billed, disc, allowed, ded, copay, coins, paid) = (m[0], m[1], m[2], m[3], m[4], m[5], m[6]);
        assert_eq!(billed - disc, allowed, "allowed = billed - discount: {r}");
        assert_eq!(ded + copay + coins + paid, allowed, "the allowed amount is fully split: {r}");
        assert_eq!(coins, bp_of(allowed - copay - ded, 2000), "20% coinsurance after copay and deductible: {r}");
        assert!(ded <= ded_left);
        ded_left -= ded;
        for (s, v) in sums.iter_mut().zip(m) {
            *s += v;
        }
        n += 1;
    }
    assert_eq!(n, 4);
    let totals = money_in(line(&l, "Totals"));
    assert_eq!(totals, sums.to_vec());
    let owe = totals[3] + totals[4] + totals[5];
    assert_eq!(amt(&l, "Total you may owe"), owe);
    assert_eq!(amt(&l, "Deductible $"), totals[3]);
    assert_eq!(amt(&l, "Copay $"), totals[4]);
    assert_eq!(amt(&l, "Coinsurance,"), totals[5]);
    let npi = line(&l, "Provider").split("NPI ").nth(1).unwrap();
    assert!(ids::npi_valid(npi), "NPI check digit of {npi}");
    // the provider's name is spelled the same in the summary and the detail heading
    assert!(line(&l, "Provider").contains("Marlow Family Medicine, PLLC"));
    assert!(line(&l, "Claim detail for services by").ends_with("Marlow Family Medicine, PLLC"));
    // year-to-date deductible met never exceeds the plan deductible
    let met = line(&l, "$1,500.00 of");
    assert!(met.ends_with("$1,500.00"));
}

#[test]
fn medical_bill_adjustments_and_balance() {
    let l = lines("medbill");
    let mut sums = [0i64; 4];
    let mut n = 0;
    for r in l.iter().filter(|r| r.len() > 10 && r.as_bytes()[2] == b'/' && r.as_bytes()[8] == b' ') {
        let m = money_in(r);
        let (charge, ins, adj, pat) = (m[0], m[1], m[2], m[3]);
        let allowed = bp_of(charge, 5800);
        assert_eq!(adj, charge - allowed, "contract adjustment: {r}");
        assert_eq!(pat, bp_of(allowed, 2000), "20% patient share: {r}");
        assert_eq!(charge, ins + adj + pat, "{r}");
        for (s, v) in sums.iter_mut().zip(m) {
            *s += v;
        }
        n += 1;
    }
    assert_eq!(n, 5);
    assert_eq!(money_in(line(&l, "Totals")), sums.to_vec());
    let owed = amt(&l, "Patient responsibility after insurance");
    assert_eq!(owed, sums[3]);
    let balance = owed + amt(&l, "Payment received");
    assert_eq!(amt(&l, "Balance due"), balance);
    assert_eq!(amt(&l, "Amount due"), balance);
    assert!(ids::npi_valid(line(&l, "Patient:").split("NPI ").nth(1).unwrap()));
    assert_eq!(first_long_date(&l, "Payment due").days() - first_long_date(&l, "Statement date").days(), 30);
}

// ---- receipts ---------------------------------------------------------------------------------------

/// Item rows of a thermal receipt: the lines strictly between the second rule and `until`.
fn item_rows<'a>(l: &'a [String], until: &str) -> Vec<&'a str> {
    let rules: Vec<usize> = (0..l.len()).filter(|&i| l[i].starts_with("-----")).collect();
    let end = l.iter().position(|x| x.starts_with(until)).unwrap();
    l[rules[1] + 1..end].iter().map(String::as_str).collect()
}

/// (line amount in cents, taxable) of an item row, checking quantity and weight arithmetic on the way.
fn receipt_item(r: &str) -> (i64, bool) {
    let toks: Vec<&str> = r.split_whitespace().collect();
    let taxable = toks.last() == Some(&"T");
    let amount = *money_in(r).last().unwrap();
    for t in &toks {
        if let Some((q, price)) = t.split_once('@') {
            let price = parse_money(price).unwrap();
            let expect = if let Some(w) = q.strip_suffix("lb") {
                let milli: i64 = w.replace('.', "").parse().unwrap();
                (milli * price + 500) / 1000
            } else {
                q.parse::<i64>().unwrap() * price
            };
            assert_eq!(amount, expect, "extended price: {r}");
        }
    }
    (amount, taxable)
}

#[test]
fn grocery_receipt_arithmetic() {
    let l = lines("grocery");
    let rows = item_rows(&l, "SUBTOTAL");
    let items: Vec<(i64, bool)> = rows.iter().map(|r| receipt_item(r)).collect();
    let sub: i64 = items.iter().map(|i| i.0).sum();
    let taxable: i64 = items.iter().filter(|i| i.1).map(|i| i.0).sum();
    assert_eq!(amt(&l, "SUBTOTAL"), sub);
    assert_eq!(amt(&l, "T = TAXABLE"), taxable);
    let tax = bp_of(taxable, 825);
    assert_eq!(amt(&l, "TAX 8.25%"), tax);
    assert_eq!(amt(&l, "TOTAL"), sub + tax);
    assert_eq!(amt(&l, "VISA"), sub + tax, "the card is charged the true total");
    let sold: i64 = rows
        .iter()
        .map(|r| {
            r.split_whitespace()
                .find_map(|t| t.split_once('@').filter(|(q, _)| !q.ends_with("lb")).map(|(q, _)| q.parse::<i64>().unwrap()))
                .unwrap_or(1)
        })
        .sum();
    assert_eq!(line(&l, "ITEMS SOLD").split_whitespace().last().unwrap().parse::<i64>().unwrap(), sold);
}

#[test]
fn hardware_receipt_arithmetic() {
    let l = lines("hardware");
    let rows = item_rows(&l, "SUBTOTAL");
    let sub: i64 = rows.iter().map(|r| receipt_item(r).0).sum();
    assert!(rows.iter().all(|r| r.ends_with(" T")), "everything in the store is taxable");
    assert_eq!(amt(&l, "SUBTOTAL"), sub);
    let tax = bp_of(sub, 725);
    assert_eq!(amt(&l, "NC + WAKE CO TAX 7.25%"), tax);
    let total = sub + tax;
    assert_eq!(amt(&l, "TOTAL"), total);
    assert_eq!(amt(&l, "CASH TENDERED") - total, amt(&l, "CHANGE"));
}

#[test]
fn pharmacy_receipt_arithmetic() {
    let l = lines("pharmacy");
    let rows = item_rows(&l, "SUBTOTAL");
    let priced: Vec<&&str> = rows.iter().filter(|r| !money_in(r).is_empty()).collect();
    let sub: i64 = priced.iter().map(|r| *money_in(r).last().unwrap()).sum();
    let taxable: i64 = priced.iter().filter(|r| r.ends_with(" T")).map(|r| *money_in(r).last().unwrap()).sum();
    assert_eq!(amt(&l, "SUBTOTAL"), sub);
    assert_eq!(amt(&l, "T = TAXABLE"), taxable);
    let tax = bp_of(taxable, 750);
    assert_eq!(amt(&l, "TAX 7.5% ON TAXABLE"), tax);
    assert_eq!(amt(&l, "TOTAL"), sub + tax);
    assert_eq!(amt(&l, "DEBIT"), sub + tax);
    assert!(rows.iter().filter(|r| r.contains("COPAY")).all(|r| !r.ends_with(" T")), "prescriptions are exempt");
}

#[test]
fn restaurant_receipt_tax_and_tip() {
    let l = lines("restaurant");
    let rows = item_rows(&l, "SUBTOTAL");
    let sub: i64 = rows.iter().map(|r| *money_in(r).last().unwrap()).sum();
    assert_eq!(amt(&l, "SUBTOTAL"), sub);
    let tax = bp_of(sub, 750);
    assert_eq!(amt(&l, "TAX 7.5%"), tax);
    let total = sub + tax;
    assert_eq!(amt(&l, "TOTAL "), total);
    assert_eq!(amt(&l, "AMOUNT"), total);
    let tip = bp_of(sub, 2000);
    assert_eq!(amt(&l, "TIP 20%"), tip, "the tip is 20% of the pre-tax amount, as the receipt says");
    assert_eq!(amt(&l, "TOTAL CHARGED"), total + tip);
}

// ---- business ---------------------------------------------------------------------------------------

#[test]
fn invoice_extensions_iban_and_terms() {
    let l = lines("invoice");
    let mut goods = 0;
    let mut n = 0;
    for r in l.iter().filter(|r| r.len() > 3 && r.as_bytes()[1] == b' ' && r.as_bytes()[0].is_ascii_digit() && r.contains('.')) {
        let toks: Vec<&str> = r.split_whitespace().collect();
        let m = money_in(r);
        let qty: i64 = toks[toks.len() - 3].parse().unwrap();
        assert_eq!(m[m.len() - 1], qty * m[m.len() - 2], "{r}");
        goods += m[m.len() - 1];
        n += 1;
    }
    assert_eq!(n, 4);
    assert_eq!(amt(&l, "Goods total"), goods);
    let total = goods + amt(&l, "Export packing");
    assert_eq!(amt(&l, "Invoice total EUR"), total);
    let iban = line(&l, "IBAN ").trim_start_matches("IBAN ");
    assert!(ids::iban_valid(iban), "IBAN mod-97 check of {iban}");
    assert!(iban.starts_with("DE") && iban.replace(' ', "").len() == 22);
    let inv = first_long_date(&l, "Invoice date");
    assert_eq!(first_long_date(&l, "Payment due").days() - inv.days(), 45);
    assert!(line(&l, "Payment terms").contains(&first_long_date(&l, "Payment due").long()));
}

#[test]
fn purchase_order_extensions_and_hst() {
    let l = lines("po");
    let mut sub = 0;
    let mut n = 0;
    for r in l
        .iter()
        .filter(|r| r.contains('-') && r.len() > 10 && r.as_bytes()[2] == b'-' && r[..2].chars().all(|c| c.is_ascii_uppercase()))
    {
        let toks: Vec<&str> = r.split_whitespace().collect();
        let m = money_in(r);
        let qty: i64 = toks[toks.len() - 3].parse().unwrap();
        assert_eq!(m[m.len() - 1], qty * m[m.len() - 2], "{r}");
        sub += m[m.len() - 1];
        n += 1;
    }
    assert_eq!(n, 5);
    assert_eq!(amt(&l, "Subtotal"), sub);
    let hst = bp_of(sub, 1300);
    assert_eq!(amt(&l, "HST 13%"), hst, "Ontario HST is 13%");
    assert_eq!(amt(&l, "PO total"), sub + hst);
    let po = first_long_date(&l, "PO date");
    assert!(first_long_date(&l, "Requested delivery") > po);
}

#[test]
fn pay_stub_earnings_taxes_and_year_to_date() {
    let l = lines("paystub");
    let reg = money_in(line(&l, "Regular"));
    let ot = money_in(line(&l, "Overtime"));
    // rate x hours = amount (hours are printed with two decimals, so x100)
    assert_eq!(reg[2], reg[0] * reg[1] / 100);
    assert_eq!(ot[2], (ot[0] * ot[1] + 50) / 100);
    let gross = money_in(line(&l, "Gross pay"));
    assert_eq!(gross[0], reg[2] + ot[2]);
    assert_eq!(gross[1], reg[3] + ot[3]);
    let cur = |p: &str| money_in(line(&l, p))[0];
    let ytd = |p: &str| money_in(line(&l, p))[1];
    let medical = cur("Medical insurance");
    assert_eq!(ytd("Medical insurance"), 4 * medical, "four pay periods so far");
    let k401 = cur("401(k)");
    assert_eq!(k401, bp_of(gross[0], 500));
    assert_eq!(ytd("401(k)"), bp_of(gross[1], 500));
    assert_eq!(cur("Social Security tax"), bp_of(gross[0] - medical, 620));
    assert_eq!(cur("Medicare tax"), bp_of(gross[0] - medical, 145));
    assert_eq!(ytd("Social Security tax"), bp_of(gross[1] - 4 * medical, 620));
    assert_eq!(cur("Ohio state"), bp_of(gross[0] - medical - k401, 275));
    assert_eq!(cur("Columbus city"), bp_of(gross[0] - medical, 250));
    let taxes: i64 =
        ["Federal income tax", "Social Security tax", "Medicare tax", "Ohio state", "Columbus city"].iter().map(|p| cur(p)).sum();
    assert_eq!(cur("Total taxes"), taxes);
    let taxes_ytd: i64 =
        ["Federal income tax", "Social Security tax", "Medicare tax", "Ohio state", "Columbus city"].iter().map(|p| ytd(p)).sum();
    assert_eq!(ytd("Total taxes"), taxes_ytd);
    let ded = k401 + medical;
    assert_eq!(cur("Total deductions"), ded);
    let net = gross[0] - taxes - ded;
    assert_eq!(cur("Net pay"), net);
    assert_eq!(cur("Direct deposit"), net);
    let period = line(&l, "Pay period");
    let d: Vec<Date> = period.split_whitespace().filter_map(parse_date).collect();
    let paid = parse_date(line(&l, "Pay date").split_whitespace().last().unwrap()).unwrap();
    assert_eq!(d[1].days() - d[0].days(), 13, "a two-week period");
    assert_eq!(paid.days() - d[1].days(), 6);
}

// ---- letters and notices ----------------------------------------------------------------------------

#[test]
fn lease_renewal_rents_and_dates() {
    let l = lines("lease");
    let cur = 142_000;
    assert!(l.join(" ").contains("current monthly rent is $1,420.00"));
    let ends = first_long_date(&l, "Your current lease ends");
    for (term, months) in [("12 months", Some(12)), ("6 months", Some(6)), ("Month to month", None)] {
        let r = line(&l, term);
        let m = money_in(r);
        let (rent, diff) = (m[0], m[1]);
        assert_eq!(diff, rent - cur, "{r}");
        let pct = r.split('(').nth(1).unwrap().trim_end_matches("%)");
        let expect = format!("{:.2}", diff as f64 * 100.0 / cur as f64);
        assert_eq!(pct, expect, "{r}");
        let dates: Vec<Date> = r.split_whitespace().filter_map(parse_date).collect();
        assert_eq!(dates[0].days(), ends.days() + 1, "renewal begins the day after the lease ends: {r}");
        if let Some(n) = months {
            assert_eq!(dates[1].days(), dates[0].plus_months(n).days() - 1, "{r}");
        }
    }
    assert!(first_long_date(&l, "To accept") < ends, "the reply date is before the lease ends");
}

#[test]
fn hoa_ledger_balances_and_late_fees() {
    let l = lines("hoa");
    let mut bal = 0;
    let mut rows = 0;
    for r in l.iter().filter(|r| r.len() > 12 && r.as_bytes()[2] == b'/' && r.as_bytes()[5] == b'/' && r.as_bytes()[10] == b' ') {
        let m = money_in(r);
        let (amount, new_bal) = (m[0], m[1]);
        let delta = new_bal - bal;
        assert_eq!(delta.abs(), amount, "{r}");
        if r.contains("Late fee") {
            assert_eq!(delta, 2_500, "late fee is $25.00");
        }
        bal = new_bal;
        rows += 1;
    }
    assert_eq!(rows, 6);
    assert_eq!(amt(&l, "Total due as of"), bal);
    assert!(line(&l, "To bring your account current").contains(&synth::docs::fmt::usd(bal)));
    assert!(first_long_date(&l, "To bring your account current") > first_long_date(&l, "Date of notice"));
}

#[test]
fn vehicle_registration_vin_fees_and_scanline() {
    let l = lines("vehreg");
    let vin = line(&l, "Vehicle identification number").rsplit(' ').next().unwrap();
    assert!(ids::vin_valid(vin), "VIN check digit of {vin}");
    assert_eq!(vin.len(), 17);
    // model-year code (position 10) must agree with the printed model year
    let codes = "ABCDEFGHJKLMNPRSTVWXY123456789";
    let year = 2010 + codes.find(vin.as_bytes()[9] as char).unwrap() as i32;
    assert!(line(&l, "Year and make").contains(&year.to_string()), "model year code in {vin}");
    assert!(line(&l, "VIN").ends_with(vin));
    let fees: i64 = ["Base registration fee", "Local county fee", "Processing and handling fee"].iter().map(|p| amt(&l, p)).sum();
    assert_eq!(amt(&l, "Total due $"), fees);
    let scan = l.last().unwrap();
    assert!(scan.contains(&format!("{fees:06}")) && scan.contains(&vin[9..]));
    let expires = first_long_date(&l, "Your registration expires");
    assert!(scan.ends_with(&expires.iso().replace('-', "")));
}

#[test]
fn cra_notice_of_assessment_foots() {
    let p = pages("noa");
    let l = p.concat();
    let total = amt(&l, "Total income");
    let rrsp = amt(&p[1], "RRSP deduction 20800");
    let union = amt(&p[1], "Union and professional dues");
    assert_eq!(amt(&p[1], "Total deductions"), rrsp + union);
    let net = amt(&p[0], "Net income");
    assert_eq!(net, total - rrsp - union);
    assert_eq!(amt(&p[0], "Taxable income"), net);
    let fed = amt(&p[0], "Net federal tax");
    let prov = amt(&p[0], "Net provincial");
    assert_eq!(amt(&p[0], "Total payable"), fed + prov);
    let deducted = amt(&p[0], "Total income tax deducted");
    assert_eq!(amt(&p[0], "Total credits"), deducted);
    assert_eq!(amt(&p[0], "Refund"), deducted - fed - prov);
    assert!(line(&p[0], "Your refund of").contains(&synth::docs::fmt::usd(deducted - fed - prov)));
    // RRSP room: 18% of earned income, truncated to whole dollars, plus carry-forward
    let eighteen = amt(&p[1], "18% of your 2023 earned income");
    assert_eq!(eighteen, total * 18 / 100 / 100 * 100);
    let carry = amt(&p[1], "Plus your unused");
    assert_eq!(amt(&p[1], "Your RRSP deduction limit for 2024 $"), eighteen - amt(&p[1], "Minus your 2023 pension") + carry);
    assert!(rrsp <= eighteen + carry, "contribution within the prior year's limit");
    assert_eq!(first_long_date(&p[0], "Date issued").y, 2024);
    // the SIN is masked on both pages
    assert!(line(&p[0], "Social insurance number").contains("XXX XXX"));
}
