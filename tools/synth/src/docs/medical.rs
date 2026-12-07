//! Medical paperwork: an insurer's explanation of benefits and a clinic's patient statement. Real CPT codes and
//! real NPI check-digit arithmetic; the plan, the clinic and the patients are invented.

use super::canvas::{Align, Canvas, Font, PageSpec, st};
use super::fmt::{Date, bp_of, date, money, usd};
use super::ids;
use super::kit::{L, R, TINY, TXT, TXT_B, block, footer, kv, letterhead, perforation, th};

/// (discount, allowed, deductible, copay, coinsurance, plan paid, patient owes), all in cents.
type Row = (i64, i64, i64, i64, i64, i64, i64);

struct Svc {
    cpt: &'static str,
    desc: &'static str,
    billed: i64,
    allowed: i64,
}

pub fn eob(twin: bool) -> Vec<PageSpec> {
    let svcs = [
        Svc { cpt: "99214", desc: "Office visit, established patient", billed: 28_500, allowed: 16_840 },
        Svc { cpt: "85025", desc: "Complete blood count with differential", billed: 6_200, allowed: 1_420 },
        Svc { cpt: "80061", desc: "Lipid panel", billed: 9_800, allowed: 2_785 },
        Svc { cpt: "36415", desc: "Collection of venous blood", billed: 2_500, allowed: 300 },
    ];
    let copay_first = 3_000;
    let mut ded_left = 12_000;
    let npi = ids::npi("191728304");
    let provider = "Marlow Family Medicine, PLLC";
    let provider_typo = "Marlowe Family Medicine, PLLC";
    let processed = date(2025, 3, 18);
    let service = date(2025, 3, 4);
    // per line: (discount, allowed, deductible, copay, coinsurance, plan paid, you owe)
    let mut rows = Vec::new();
    for (i, s) in svcs.iter().enumerate() {
        let copay = if i == 0 { copay_first } else { 0 };
        let after_copay = s.allowed - copay;
        let ded = ded_left.min(after_copay);
        ded_left -= ded;
        let coins = bp_of(after_copay - ded, 2000);
        let paid = s.allowed - copay - ded - coins;
        rows.push((s.billed - s.allowed, s.allowed, ded, copay, coins, paid, ded + copay + coins));
    }
    let sum = |f: fn(&Row) -> i64| rows.iter().map(f).sum::<i64>();
    let billed: i64 = svcs.iter().map(|s| s.billed).sum();
    let (disc, allowed, ded, copay, coins, paid, owe) =
        (sum(|r| r.0), sum(|r| r.1), sum(|r| r.2), sum(|r| r.3), sum(|r| r.4), sum(|r| r.5), sum(|r| r.6));
    let ded_before = 138_000;
    let oop_before = 184_260;

    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Sparrowhill Health Plan",
        &[
            "Claims Department, PO Box 61504, Louisville KY 40261-1504",
            "Member services 1-800-555-0183   Monday to Friday 8 a.m. to 8 p.m.",
        ],
        250,
    );
    c.line(st(Font::SansB, 13.0), 1500, 250, "EXPLANATION OF BENEFITS");
    c.line(st(Font::SansB, 9.0), 1500, 320, "THIS IS NOT A BILL");
    block(&mut c, TXT, L + 20, 520, 46, &["Hannah G. Lindqvist", "1901 Wexcombe Avenue", "Louisville KY 40202-3318"]);
    let mut ry = 520;
    for (k, v) in [
        ("Date processed", processed.long()),
        ("Member ID", "SHP 4470 2218 03".to_string()),
        ("Group number", "88-4417".to_string()),
        ("Claim number", "C25-0318-77410".to_string()),
    ] {
        c.cells(TXT, ry, &[(Align::L, 1500, k), (Align::R, R, &v)]);
        ry += 46;
    }
    let mut y = 800;
    c.line(st(Font::SansB, 10.0), L, y, "Claim summary");
    y += 66;
    for (k, v) in [
        ("Patient", "Hannah G. Lindqvist".to_string()),
        ("Provider", format!("{provider}   NPI {npi}")),
        ("Date of service", service.long()),
        ("Type of service", "Office visit with laboratory services".to_string()),
    ] {
        c.cells(TXT, y, &[(Align::L, L, k), (Align::L, 700, &v)]);
        y += 48;
    }
    y += 40;
    let shown = if twin { provider_typo } else { provider };
    if twin {
        c.trap(
            "name_spelling",
            "provider name in the claim detail heading",
            provider_typo,
            provider,
            "provider name is spelled differently from the claim summary",
        );
    }
    c.line(st(Font::SansB, 10.0), L, y, &format!("Claim detail for services by {shown}"));
    y += 70;
    let cols = [
        (Align::L, L + 10, "Service"),
        (Align::R, 1060, "Billed"),
        (Align::R, 1280, "Discount"),
        (Align::R, 1500, "Allowed"),
        (Align::R, 1740, "Deductible"),
        (Align::R, 1930, "Copay"),
        (Align::R, 2110, "Coins."),
        (Align::R, 2345 - 10, "Plan paid"),
    ];
    y = th(&mut c, y, &cols);
    for (s, r) in svcs.iter().zip(&rows) {
        c.cells(
            st(Font::Sans, 8.0),
            y,
            &[
                (Align::L, L + 10, &format!("{} {}", s.cpt, s.desc)),
                (Align::R, 1060, &money(s.billed)),
                (Align::R, 1280, &money(r.0)),
                (Align::R, 1500, &money(r.1)),
                (Align::R, 1740, &money(r.2)),
                (Align::R, 1930, &money(r.3)),
                (Align::R, 2110, &money(r.4)),
                (Align::R, 2345 - 10, &money(r.5)),
            ],
        );
        y += 52;
    }
    c.hrule(L, R, y - 2, 2);
    c.cells(
        TXT_B,
        y + 6,
        &[
            (Align::L, L + 10, "Totals"),
            (Align::R, 1060, &money(billed)),
            (Align::R, 1280, &money(disc)),
            (Align::R, 1500, &money(allowed)),
            (Align::R, 1740, &money(ded)),
            (Align::R, 1930, &money(copay)),
            (Align::R, 2110, &money(coins)),
            (Align::R, 2345 - 10, &money(paid)),
        ],
    );
    y += 130;
    c.line(st(Font::SansB, 10.0), L, y, "What you may owe the provider");
    y += 66;
    c.hrule(L, 1250, y - 8, 2);
    for (l, v) in [
        ("Deductible", usd(ded)),
        ("Copay", usd(copay)),
        ("Coinsurance, 20% of allowed", usd(coins)),
        ("Total you may owe", usd(owe)),
    ] {
        kv(&mut c, TXT, y, L, 1250, l, &v);
        y += 50;
    }
    c.hrule(L, 1250, y - 8, 2);
    let mut y2 = y - 250;
    c.line(st(Font::SansB, 10.0), 1500, y2 - 66, "Your plan year to date");
    for (l, v) in [
        ("Deductible met", format!("{} of $1,500.00", usd(ded_before + ded))),
        ("Out-of-pocket met", format!("{} of $4,500.00", usd(oop_before + owe))),
    ] {
        c.cells(TXT, y2, &[(Align::L, 1500, l)]);
        c.cells(TXT, y2 + 46, &[(Align::R, R, &v)]);
        y2 += 110;
    }
    y += 60;
    for t in [
        "Discount is the difference between the amount the provider billed and the amount our network contract allows. You are not responsible for the discount. Plan paid is what we paid the provider. The amount you may owe is the deductible, copay and coinsurance shown above.",
        "If you disagree with how this claim was processed, you have the right to appeal. Send a written request within 180 days of the date this explanation was processed to Appeals, Sparrowhill Health Plan, PO Box 61504, Louisville KY 40261-1504. Include your member ID, the claim number and any supporting records. Free language assistance is available by calling member services.",
    ] {
        y = c.para(st(Font::Serif, 7.0), L, y, 2100, 34, t) + 14;
    }
    footer(&mut c, "Sparrowhill Health Plan   Explanation of Benefits", 1, 1);
    vec![c.finish("eob", "eob", "explanation of benefits", 1, 1)]
}

struct Visit {
    date: Date,
    cpt: &'static str,
    desc: &'static str,
    charge: i64,
}

pub fn medbill(_twin: bool) -> Vec<PageSpec> {
    let visits = [
        Visit { date: date(2025, 2, 24), cpt: "99214", desc: "Office visit, established patient", charge: 24_500 },
        Visit { date: date(2025, 2, 24), cpt: "71046", desc: "Chest x-ray, 2 views", charge: 13_800 },
        Visit { date: date(2025, 2, 24), cpt: "85025", desc: "Complete blood count", charge: 5_200 },
        Visit { date: date(2025, 2, 24), cpt: "80053", desc: "Comprehensive metabolic panel", charge: 7_100 },
        Visit { date: date(2025, 2, 24), cpt: "36415", desc: "Collection of venous blood", charge: 1_800 },
    ];
    let statement = date(2025, 4, 9);
    let due = statement.plus(30);
    let rows: Vec<(i64, i64, i64, i64)> = visits
        .iter()
        .map(|v| {
            let allowed = bp_of(v.charge, 5800);
            let adj = v.charge - allowed;
            let share = bp_of(allowed, 2000);
            (adj, allowed - share, share, v.charge)
        })
        .collect();
    let charges: i64 = visits.iter().map(|v| v.charge).sum();
    let adj: i64 = rows.iter().map(|r| r.0).sum();
    let ins: i64 = rows.iter().map(|r| r.1).sum();
    let share: i64 = rows.iter().map(|r| r.2).sum();
    let paid_by_patient = 2_500;
    let balance = share - paid_by_patient;
    let acct = "MG-0047718";
    let npi = ids::npi("184406251");

    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Cardinal Point Medical Group",
        &[
            "Billing office, 4800 Merrimac Pike, Nashville TN 37203",
            "Billing questions 615-555-0157   Monday to Friday 8 a.m. to 5 p.m.",
        ],
        250,
    );
    let mut ry = 250;
    for (k, v) in [
        ("Statement date", statement.long()),
        ("Account number", acct.to_string()),
        ("Payment due", due.long()),
        ("Amount due", usd(balance)),
    ] {
        c.cells(TXT, ry, &[(Align::L, 1500, k), (Align::R, R, &v)]);
        ry += 46;
    }
    block(&mut c, TXT, L + 20, 560, 46, &["Everett S. Ndlovu", "2250 Fenwick Terrace, Apt 3C", "Nashville TN 37203-4410"]);
    let mut y = 800;
    c.line(st(Font::SansB, 10.5), L, y, "Statement of account");
    y += 60;
    c.line(TXT, L, y, &format!("Patient: Everett S. Ndlovu   Provider: Cardinal Point Medical Group   NPI {npi}"));
    y += 70;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Date"),
            (Align::L, 450, "Code"),
            (Align::L, 650, "Description"),
            (Align::R, 1450, "Charge"),
            (Align::R, 1700, "Insurance"),
            (Align::R, 1950, "Adjustment"),
            (Align::R, R - 10, "Patient"),
        ],
    );
    for (v, r) in visits.iter().zip(&rows) {
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, &v.date.mdy2()),
                (Align::L, 450, v.cpt),
                (Align::L, 650, v.desc),
                (Align::R, 1450, &money(v.charge)),
                (Align::R, 1700, &money(r.1)),
                (Align::R, 1950, &money(r.0)),
                (Align::R, R - 10, &money(r.2)),
            ],
        );
        y += 52;
    }
    c.hrule(L, R, y - 2, 2);
    c.cells(
        TXT_B,
        y + 6,
        &[
            (Align::L, 650, "Totals"),
            (Align::R, 1450, &money(charges)),
            (Align::R, 1700, &money(ins)),
            (Align::R, 1950, &money(adj)),
            (Align::R, R - 10, &money(share)),
        ],
    );
    y += 120;
    c.hrule(L, 1250, y - 8, 2);
    for (l, v) in [
        ("Patient responsibility after insurance", usd(share)),
        (&format!("Payment received {} - thank you", date(2025, 2, 24).mdy()) as &str, format!("-{}", usd(paid_by_patient))),
        ("Balance due", usd(balance)),
    ] {
        kv(&mut c, TXT_B, y, L, 1250, l, &v);
        y += 52;
    }
    c.hrule(L, 1250, y - 8, 2);
    y += 80;
    for t in [
        "Your insurance plan, Sparrowhill Health Plan, was billed on 03/05/2025 and paid on 03/18/2025. The adjustment is the discount required by our contract with your plan; you are not responsible for it. The remaining amount is your share under your plan's coinsurance.",
        "If you have questions about this statement or would like to set up a payment plan, call the billing office. Please pay by the due date to avoid collection activity on your account.",
    ] {
        y = c.para(st(Font::Sans, 8.0), L, y, 2000, 40, t) + 20;
    }
    let y = perforation(&mut c, 2350, "Detach here and return this stub with your payment.");
    c.cells(st(Font::SansB, 9.5), y, &[(Align::L, L, "Payment stub"), (Align::R, R, "Cardinal Point Medical Group")]);
    let mut yy = y + 80;
    for (k, v) in [("Account number", acct.to_string()), ("Payment due", due.mdy()), ("Amount due", usd(balance))] {
        c.cells(TXT, yy, &[(Align::L, L, k), (Align::L, 800, &v)]);
        yy += 48;
    }
    c.cells(TXT, yy + 20, &[(Align::L, L, "Amount enclosed"), (Align::L, 800, "$")]);
    c.frame(850, yy + 8, 1400, yy + 76, 3);
    c.cells(TXT, y + 80, &[(Align::L, 1500, "To pay by card: Visa  Mastercard  Discover")]);
    c.cells(TXT, y + 140, &[(Align::L, 1500, "Card number")]);
    c.hrule(1760, R, y + 190, 2);
    c.cells(TXT, y + 210, &[(Align::L, 1500, "Expires"), (Align::L, 2000, "Signature")]);
    c.barcode(L, 3040, 90, 2, &acct.replace('-', ""));
    footer(&mut c, "Cardinal Point Medical Group   Statement of account", 1, 1);
    let _ = TINY;
    vec![c.finish("medbill", "medbill", "medical bill", 1, 1)]
}
