//! Canada Revenue Agency notice of assessment, tax year 2023 (two pages): summary with the real line numbers
//! (15000, 23600, 26000, 42000, 43500, 43700, 48200, 48400) and the RRSP deduction limit statement.

use super::canvas::{Align, Canvas, Font, PageSpec, st};
use super::fmt::{date, money, usd};
use super::kit::{L, R, TXT, TXT_B, block, footer, kv, th};

const BODY: super::canvas::St = st(Font::Sans, 9.5);

pub fn noa(_twin: bool) -> Vec<PageSpec> {
    let issued = date(2024, 4, 22);
    let total_income = 7_842_000;
    let rrsp = 600_000;
    let union = 64_000;
    let net_income = total_income - rrsp - union;
    let taxable = net_income;
    let federal = 910_234;
    let provincial = 426_640;
    let health = 75_000;
    let payable = federal + provincial + health;
    let deducted = 1_489_000;
    let credits = deducted;
    let refund = credits - payable;
    // RRSP deduction limit statement
    let earned = total_income;
    let eighteen = earned * 18 / 100 / 100 * 100;
    let carry = 430_000;
    let limit = eighteen + carry;

    let mut c = Canvas::new();
    c.line(st(Font::GeorgiaB, 15.0), L, 250, "Canada Revenue Agency");
    c.line(st(Font::Georgia, 11.0), L, 330, "Agence du revenu du Canada");
    c.line(st(Font::SansB, 15.0), 1450, 250, "Notice of assessment");
    c.line(st(Font::Sans, 10.0), 1450, 330, "Avis de cotisation");
    let mut ry = 420;
    for (k, v) in [
        ("Date issued", issued.long()),
        ("Social insurance number", "XXX XXX 286".to_string()),
        ("Tax year", "2023".to_string()),
        ("Account type", "Income tax and benefit return".to_string()),
    ] {
        c.cells(BODY, ry, &[(Align::L, 1450, k), (Align::R, R, &v)]);
        ry += 50;
    }
    block(&mut c, BODY, L, 640, 50, &["Olivier T. Fortin", "214 Maplewood Crescent", "Ottawa ON K2P 1L4"]);
    let mut y = 900;
    c.line(st(Font::SansB, 12.0), L, y, "We have assessed your 2023 income tax and benefit return");
    y += 80;
    y = c.para(BODY, L, y, 1950, 52, "This notice tells you how we assessed your return and what we calculated. Your return was assessed as filed. Keep this notice for your records; you may need it to confirm your income or deductions.") + 30;
    c.line(st(Font::SansB, 10.5), L, y, "Summary of your assessment");
    y += 66;
    y = th(&mut c, y, &[(Align::L, L + 10, "Description"), (Align::L, 1500, "Line"), (Align::R, R - 10, "Amount")]);
    let rows: [(&str, &str, i64); 6] = [
        ("Total income", "15000", total_income),
        ("Net income", "23600", net_income),
        ("Taxable income", "26000", taxable),
        ("Net federal tax", "42000", federal),
        ("Net provincial or territorial tax and Ontario Health Premium", "42800", provincial + health),
        ("Total payable", "43500", payable),
    ];
    for (d, line, a) in rows {
        c.cells(TXT, y, &[(Align::L, L + 10, d), (Align::L, 1500, line), (Align::R, R - 10, &money(a))]);
        y += 54;
    }
    y += 30;
    c.cells(
        TXT,
        y,
        &[(Align::L, L + 10, "Total income tax deducted"), (Align::L, 1500, "43700"), (Align::R, R - 10, &money(deducted))],
    );
    y += 54;
    c.cells(TXT, y, &[(Align::L, L + 10, "Total credits"), (Align::L, 1500, "48200"), (Align::R, R - 10, &money(credits))]);
    y += 54;
    c.hrule(L, R, y, 3);
    c.cells(TXT_B, y + 12, &[(Align::L, L + 10, "Refund"), (Align::L, 1500, "48400"), (Align::R, R - 10, &usd(refund))]);
    y += 130;
    y = c.para(BODY, L, y, 1950, 52, &format!("Your refund of {} will be deposited directly into the bank account we have on file. Allow up to five business days from the date issued for the deposit to reach your account.", usd(refund))) + 30;
    for (title, text) in [
        (
            "Reviewing your return",
            "We may review your return after it has been assessed. If we ask for receipts or other documents, send them by the date shown in our letter.",
        ),
        (
            "If you disagree",
            "If you disagree with this assessment, you can file an objection within 90 days of the date issued. Visit Canada.ca/cra-my-account or write to the tax centre shown on your last return.",
        ),
    ] {
        c.line(st(Font::SansB, 10.0), L, y, title);
        y += 56;
        y = c.para(BODY, L, y, 1950, 50, text) + 20;
    }
    footer(&mut c, "Canada Revenue Agency   Notice of assessment   Tax year 2023", 1, 2);
    let p1 = c.finish("noa", "noa", "CRA notice of assessment", 1, 2);

    let mut c = Canvas::new();
    c.cells(
        st(Font::Sans, 7.5),
        200,
        &[
            (Align::L, L, "Canada Revenue Agency   Notice of assessment"),
            (Align::R, R, "Social insurance number XXX XXX 286   Tax year 2023"),
        ],
    );
    let mut y = 320;
    c.line(st(Font::SansB, 12.0), L, y, "Your RRSP deduction limit statement");
    y += 80;
    c.line(BODY, L, y, "Your RRSP deduction limit for 2024 is the amount you can deduct on your 2024 return.");
    y += 80;
    c.hrule(L, 1700, y - 8, 2);
    for (l, v) in [
        ("18% of your 2023 earned income", usd(eighteen)),
        ("Minus your 2023 pension adjustment", usd(0)),
        ("Plus your unused RRSP deduction room carried forward", usd(carry)),
        ("Your RRSP deduction limit for 2024", usd(limit)),
    ] {
        kv(&mut c, BODY, y, L, 1700, l, &v);
        y += 56;
    }
    c.hrule(L, 1700, y - 8, 2);
    y += 80;
    c.line(st(Font::SansB, 11.0), L, y, "Your 2023 deductions");
    y += 66;
    y = th(&mut c, y, &[(Align::L, L + 10, "Description"), (Align::L, 1500, "Line"), (Align::R, R - 10, "Amount")]);
    for (d, line, a) in [
        ("RRSP deduction", "20800", rrsp),
        ("Union and professional dues", "21200", union),
        ("Total deductions", "", rrsp + union),
    ] {
        c.cells(TXT, y, &[(Align::L, L + 10, d), (Align::L, 1500, line), (Align::R, R - 10, &money(a))]);
        y += 54;
    }
    y += 80;
    for t in [
        "Contributions to your RRSP made in the first 60 days of 2024 can be deducted on your 2023 return or carried forward. Contributions you made but did not deduct stay available for later years.",
        "The amounts in this statement are based on information we had when we assessed your return. If you filed late or we reassessed an earlier year, the numbers may change and we will send you a new statement.",
    ] {
        y = c.para(BODY, L, y, 1950, 50, t) + 20;
    }
    footer(&mut c, "Canada Revenue Agency   Notice of assessment   Tax year 2023", 2, 2);
    let p2 = c.finish("noa", "noa", "CRA notice of assessment", 2, 2);
    vec![p1, p2]
}
