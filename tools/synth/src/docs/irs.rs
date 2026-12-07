//! IRS correspondence: Notice CP2000 (three pages), Notice CP14 (two pages with a payment coupon) and
//! Letter 5071C. Taxpayer names, addresses and numbers are invented; the notice and letter numbers, the
//! page-header block, the form numbers and the service-centre addresses follow the real correspondence.
//! Wording is original.

use super::canvas::{Align, Canvas, Font, PageSpec, St, st};
use super::fmt::{Date, alter_digit, bp_of, date, money, usd};

const BODY: St = st(Font::Sans, 10.0);
const HEAD: St = st(Font::SansB, 11.0);
const SMALL: St = st(Font::Sans, 8.0);
const L: i32 = 200;
const BODY_W: i32 = 1900;

/// Left letterhead and the right-hand block of labelled values every notice carries.
fn notice_header(c: &mut Canvas, center: &[&str], right: &[(&str, &str)], page: usize, pages: usize, y0: i32) {
    let mut y = y0;
    c.line(st(Font::SansB, 10.0), L, y, "Department of the Treasury");
    y += 48;
    c.line(st(Font::SansB, 10.0), L, y, "Internal Revenue Service");
    y += 48;
    for l in center {
        c.line(BODY, L, y, l);
        y += 48;
    }
    let mut ry = y0;
    for (k, v) in right {
        c.cells(BODY, ry, &[(Align::L, 1400, k), (Align::L, 1950, v)]);
        ry += 50;
    }
    c.cells(BODY, ry + 10, &[(Align::L, 1400, "Page"), (Align::L, 1950, &format!("{page} of {pages}"))]);
}

fn address_window(c: &mut Canvas, lines: &[&str], y0: i32) {
    for (i, l) in lines.iter().enumerate() {
        c.line(BODY, L + 40, y0 + i as i32 * 48, l);
    }
}

type CellRow<'a> = (i32, &'a [(Align, i32, &'a str)]);

fn cell_rows(c: &mut Canvas, st: St, rows: &[CellRow]) {
    for (y, cells) in rows {
        c.cells(st, *y, cells);
    }
}

pub fn cp2000(twin: bool) -> Vec<PageSpec> {
    let notice = date(2025, 3, 17);
    let due = notice.plus(30);
    let docs_income = [
        ("Brightwater Design Collective LLC", "Form 1099-NEC", "Nonemployee compensation", 1_425_000, 0),
        ("Tern Hill Investment Services LLC", "Form 1099-DIV", "Ordinary dividends", 184_237, 84_237),
    ];
    let extra: i64 = docs_income.iter().map(|d| d.3 - d.4).sum();
    let tax = bp_of(extra, 2200);
    let penalty = bp_of(tax, 2000);
    let interest = 21_648;
    let total = tax + penalty + interest;
    let shown_total = if twin { alter_digit(&money(total), 2, 3) } else { money(total) };
    let right = [
        ("Notice", "CP2000"),
        ("Notice date", &notice.long() as &str),
        ("Tax year", "2022"),
        ("Social Security number", "XXX-XX-4417"),
        ("To contact us", "Phone 1-800-829-1040"),
        ("Response due", &due.long()),
    ];
    let name = ["Renata K. Halvorsen", "4417 Larkspur Lane", "Columbus OH 43215-3340"];

    // page 1
    let mut c = Canvas::new();
    notice_header(&mut c, &["Austin, TX 73301-0002"], &right, 1, 3, 300);
    address_window(&mut c, &name, 760);
    let mut y = 1050;
    c.line(st(Font::SansB, 13.0), L, y, "We're proposing changes to your 2022 Form 1040");
    y += 80;
    y = c.para(BODY, L, y, BODY_W, 52, "Why you're getting this notice") + 6;
    y = c.para(
        BODY,
        L,
        y,
        BODY_W,
        52,
        "We compared the income and payments reported on your 2022 Form 1040 with information we received from payers, such as employers, banks and brokers. The amounts do not match. If the income on page 2 is correct, you owe additional tax.",
    ) + 30;
    c.line(HEAD, L, y, "Summary of proposed changes");
    y += 70;
    c.cells(st(Font::SansB, 10.0), y, &[(Align::L, L, "Item"), (Align::R, 2000, "Amount")]);
    c.hrule(L, 2000, y + 50, 3);
    y += 70;
    c.cells(BODY, y, &[(Align::L, L, "Increase in tax"), (Align::R, 2000, &usd(tax))]);
    y += 56;
    c.cells(BODY, y, &[(Align::L, L, "Accuracy-related penalty (20% of the increase in tax)"), (Align::R, 2000, &usd(penalty))]);
    y += 56;
    c.cells(BODY, y, &[(Align::L, L, "Interest charges through the notice date"), (Align::R, 2000, &usd(interest))]);
    y += 56;
    c.hrule(L, 2000, y - 6, 3);
    if twin {
        c.trap(
            "total_sum",
            "Total amount due",
            &shown_total,
            &money(total),
            "total is not the sum of the tax, penalty and interest lines",
        );
    }
    c.cells(
        st(Font::SansB, 10.5),
        y + 8,
        &[(Align::L, L, "Total amount you owe if you agree"), (Align::R, 2000, &format!("${shown_total}"))],
    );
    y += 110;
    y = c.para(
        BODY,
        L,
        y,
        BODY_W,
        52,
        &format!("What you need to do. Review page 2 and compare it with your records. Complete and return the response form on page 3 by {}. If you agree, include your payment. If you do not agree, tell us why and send documents that support your position.", due.long()),
    ) + 20;
    c.para(
        BODY,
        L,
        y,
        BODY_W,
        52,
        "Interest continues to accrue until the balance is paid in full. Paying promptly limits the amount of interest.",
    );
    c.line(SMALL, L, 3180, "Notice CP2000");
    c.cells(SMALL, 3180, &[(Align::R, 2345, &format!("Notice date {}   Page 1 of 3", notice.long()))]);
    let p1 = c.finish("cp2000", "cp2000", "IRS Notice CP2000", 1, 3);

    // page 2
    let mut c = Canvas::new();
    c.cells(
        SMALL,
        200,
        &[(Align::L, L, "Notice CP2000"), (Align::R, 2345, "Tax year 2022   Social Security number XXX-XX-4417   Page 2 of 3")],
    );
    let mut y = 320;
    c.line(st(Font::SansB, 13.0), L, y, "Explanation of proposed changes");
    y += 80;
    y = c.para(BODY, L, y, BODY_W, 52, "Income we have on record that is not on your return, or is more than you reported") + 20;
    cell_rows(
        &mut c,
        st(Font::SansB, 8.5),
        &[(
            y,
            &[
                (Align::L, L, "Payer"),
                (Align::L, 1000, "Income type"),
                (Align::R, 1700, "Reported to IRS"),
                (Align::R, 2000, "On your return"),
                (Align::R, 2345, "Difference"),
            ],
        )],
    );
    c.hrule(L, 2345, y + 46, 3);
    y += 66;
    for (payer, form, kind, rep, ret) in docs_income {
        c.cells(
            BODY,
            y,
            &[
                (Align::L, L, payer),
                (Align::L, 1000, &format!("{form} {kind}")),
                (Align::R, 1700, &money(rep)),
                (Align::R, 2000, &money(ret)),
                (Align::R, 2345, &money(rep - ret)),
            ],
        );
        y += 56;
    }
    c.hrule(L, 2345, y - 4, 3);
    c.cells(st(Font::SansB, 10.0), y + 8, &[(Align::L, L, "Total additional income"), (Align::R, 2345, &money(extra))]);
    y += 110;
    c.line(HEAD, L, y, "How we figured the increase in tax");
    y += 66;
    c.cells(BODY, y, &[(Align::L, L, "Total additional income"), (Align::R, 2000, &money(extra))]);
    y += 56;
    c.cells(BODY, y, &[(Align::L, L, "Tax rate that applies to your income (22%)"), (Align::R, 2000, "x 22%")]);
    y += 56;
    c.cells(st(Font::SansB, 10.0), y, &[(Align::L, L, "Increase in tax"), (Align::R, 2000, &money(tax))]);
    y += 110;
    for t in [
        "Accuracy-related penalty. We may charge a penalty of 20% of the underpayment when the underpayment is due to negligence or a substantial understatement of income tax. The penalty on this notice is 20% of the increase in tax shown above.",
        "Interest. We charge interest on unpaid tax from the due date of the return, without regard to extensions, until the tax is paid. The interest rate is set every quarter and compounds daily. The interest shown was figured through the date of this notice.",
        "If you disagree. Send us a signed statement explaining why, with copies of any documents that support it. We will consider what you send and tell you whether we are changing our proposal.",
    ] {
        y = c.para(BODY, L, y, BODY_W, 52, t) + 24;
    }
    let p2 = c.finish("cp2000", "cp2000", "IRS Notice CP2000", 2, 3);

    // page 3: response form
    let mut c = Canvas::new();
    c.cells(
        SMALL,
        200,
        &[(Align::L, L, "Notice CP2000"), (Align::R, 2345, "Tax year 2022   Social Security number XXX-XX-4417   Page 3 of 3")],
    );
    let mut y = 320;
    c.line(st(Font::SansB, 13.0), L, y, "Response");
    y += 80;
    c.cells(BODY, y, &[(Align::L, L, "Response due date"), (Align::L, 1000, &due.long())]);
    y += 56;
    c.cells(BODY, y, &[(Align::L, L, "Social Security number"), (Align::L, 1000, "XXX-XX-4417")]);
    y += 56;
    c.cells(BODY, y, &[(Align::L, L, "Amount you owe if you agree"), (Align::L, 1000, &format!("${}", money(total)))]);
    y += 100;
    for (mark, t) in [
        ("[ ]", "I agree with the proposed changes. I am enclosing a payment for the total amount shown."),
        ("[ ]", "I agree with some of the proposed changes. I have written the amounts I disagree with and my reasons below."),
        ("[ ]", "I do not agree with the proposed changes. I have explained why and enclosed supporting documents."),
    ] {
        c.cells(BODY, y, &[(Align::L, L, mark), (Align::L, L + 90, t)]);
        y += 66;
    }
    y += 40;
    for l in ["Explanation:", "", ""] {
        if !l.is_empty() {
            c.line(BODY, L, y, l);
        }
        c.hrule(L + 220, 2345, y + 46, 2);
        y += 80;
    }
    y += 50;
    c.cells(BODY, y, &[(Align::L, L, "Your signature"), (Align::L, 1300, "Date")]);
    c.hrule(L + 330, 1180, y + 46, 2);
    c.hrule(1400, 2345, y + 46, 2);
    y += 100;
    c.line(BODY, L, y, "Spouse's signature (if filing jointly)");
    c.hrule(L + 600, 1180, y + 46, 2);
    y += 150;
    c.dashed(L, 2345, y, 24, 14);
    y += 40;
    c.line(SMALL, L, y, "Detach here and return this page with your response. Please do not staple or paper-clip your payment.");
    y += 70;
    for l in ["Internal Revenue Service", "Austin TX 73301-0002"] {
        c.line(BODY, L + 40, y, l);
        y += 48;
    }
    c.cells(st(Font::Mono, 9.0), y + 60, &[(Align::L, L, &format!("0044170000{:010} 2 22 {:08}", total, notice.days()))]);
    let p3 = c.finish("cp2000", "cp2000", "IRS Notice CP2000", 3, 3);
    vec![p1, p2, p3]
}

pub fn cp14(_twin: bool) -> Vec<PageSpec> {
    let notice = date(2025, 2, 24);
    let due: Date = notice.plus(21);
    let tax = 178_000;
    // failure-to-pay penalty: 0.5% of the unpaid tax for each month it has been unpaid (two full months)
    let penalty = bp_of(tax, 50) * 2;
    let interest = 4_437;
    let total = tax + penalty + interest;
    let right = [
        ("Notice", "CP14"),
        ("Notice date", &notice.long() as &str),
        ("Tax year", "2023"),
        ("Social Security number", "XXX-XX-6183"),
        ("Pay by", &due.long()),
        ("Amount due", &usd(total)),
    ];
    let mut c = Canvas::new();
    notice_header(&mut c, &["Kansas City, MO 64999-0002"], &right, 1, 2, 300);
    address_window(&mut c, &["Walter P. Hollis", "Edna R. Hollis", "3350 Birchmont Road", "Louisville KY 40205-2210"], 760);
    let mut y = 1100;
    c.line(st(Font::SansB, 13.0), L, y, "You have unpaid taxes of {AMT}".replace("{AMT}", &usd(total)).as_str());
    y += 80;
    y = c.para(BODY, L, y, BODY_W, 52, "Our records show you have not paid the amount you owe for your 2023 Form 1040. Please pay the amount due in full now to stop interest and penalties from growing.") + 30;
    c.line(HEAD, L, y, "Amount you owe for tax year 2023");
    y += 70;
    c.cells(st(Font::SansB, 10.0), y, &[(Align::L, L, "Description"), (Align::R, 2000, "Amount")]);
    c.hrule(L, 2000, y + 50, 3);
    y += 70;
    for (l, a) in [
        ("Unpaid tax shown on your return", tax),
        ("Failure-to-pay penalty (0.5% a month for 2 months)", penalty),
        ("Interest charges through the notice date", interest),
    ] {
        c.cells(BODY, y, &[(Align::L, L, l), (Align::R, 2000, &usd(a))]);
        y += 56;
    }
    c.hrule(L, 2000, y - 6, 3);
    c.cells(st(Font::SansB, 10.5), y + 8, &[(Align::L, L, "Amount due immediately"), (Align::R, 2000, &usd(total))]);
    y += 120;
    for t in [
        format!("Pay by {}. Pay online at irs.gov/payments, or send a check or money order with the payment coupon on page 2. If you pay after that date, interest and the failure-to-pay penalty will continue to grow.", due.long()),
        "Can't pay the full amount? You may qualify for an installment agreement. Visit irs.gov/opa or call the number on this notice to ask about payment options before you miss another payment.".to_string(),
        "If you believe this notice is wrong, call us or write to us at the address on the payment coupon. Include copies of any records that show you already paid.".to_string(),
    ] {
        y = c.para(BODY, L, y, BODY_W, 52, &t) + 24;
    }
    c.cells(
        SMALL,
        3180,
        &[(Align::L, L, "Notice CP14"), (Align::R, 2345, &format!("Notice date {}   Page 1 of 2", notice.long()))],
    );
    let p1 = c.finish("cp14", "cp14", "IRS Notice CP14", 1, 2);

    // page 2: payment coupon
    let mut c = Canvas::new();
    c.cells(
        SMALL,
        200,
        &[(Align::L, L, "Notice CP14"), (Align::R, 2345, "Tax year 2023   Social Security number XXX-XX-6183   Page 2 of 2")],
    );
    let mut y = 320;
    c.line(st(Font::SansB, 13.0), L, y, "How to pay");
    y += 80;
    for t in [
        "Make your check or money order payable to United States Treasury. Write your Social Security number, the tax year and Form 1040 on your payment. Do not send cash.",
        "Include the payment coupon below with your payment and mail them to the address on the coupon. Keep the top part of this page for your records.",
    ] {
        y = c.para(BODY, L, y, BODY_W, 52, t) + 24;
    }
    y += 700;
    c.dashed(L, 2345, y, 24, 14);
    y += 50;
    c.cells(st(Font::SansB, 12.0), y, &[(Align::L, L, "Form 1040 Payment Coupon"), (Align::R, 2345, "Notice CP14")]);
    y += 80;
    for (k, v) in [
        ("Tax year", "2023".to_string()),
        ("Social Security number", "XXX-XX-6183".to_string()),
        ("Notice date", notice.long()),
        ("Amount due", usd(total)),
        ("Pay by", due.long()),
    ] {
        c.cells(BODY, y, &[(Align::L, L, k), (Align::L, 900, &v)]);
        y += 56;
    }
    y += 40;
    c.cells(BODY, y, &[(Align::L, L, "Amount enclosed"), (Align::L, 900, "$")]);
    c.frame(950, y - 10, 1500, y + 56, 3);
    y += 130;
    for l in ["Walter P. Hollis", "Edna R. Hollis", "3350 Birchmont Road", "Louisville KY 40205-2210"] {
        c.line(BODY, L + 40, y, l);
        y += 48;
    }
    y += 40;
    for l in ["Internal Revenue Service", "Kansas City MO 64999-0002"] {
        c.line(BODY, 1250, y - 150 + (if l.starts_with("Kansas") { 48 } else { 0 }), l);
    }
    c.cells(st(Font::MonoB, 9.0), y + 80, &[(Align::L, L, &format!("0061830000{:08} 3 23 {:08}", total, notice.days()))]);
    let p2 = c.finish("cp14", "cp14", "IRS Notice CP14", 2, 2);
    vec![p1, p2]
}

pub fn l5071c(twin: bool) -> Vec<PageSpec> {
    let d = date(2025, 2, 27);
    let mut c = Canvas::new();
    c.line(st(Font::SansB, 10.0), L, 300, "Department of the Treasury");
    c.line(st(Font::SansB, 10.0), L, 348, "Internal Revenue Service");
    c.line(BODY, L, 396, "Fresno, CA 93888-0025");
    let mut ry = 300;
    for (k, v) in [
        ("Letter", "5071C"),
        ("Date", &d.long() as &str),
        ("Taxpayer ID number", "XXX-XX-3092"),
        ("Tax form", "1040"),
        ("Tax period", "December 31, 2024"),
        ("Contact number", "1-800-830-5084"),
        ("Page", "1 of 1"),
    ] {
        c.cells(BODY, ry, &[(Align::L, 1500, k), (Align::L, 2000, v)]);
        ry += 50;
    }
    for (i, l) in ["Desmond R. Achterberg", "1308 Wexford Terrace", "Providence RI 02903-4415"].iter().enumerate() {
        c.line(BODY, L + 40, 760 + i as i32 * 48, l);
    }
    let mut y = 1050;
    c.line(st(Font::SansB, 13.0), L, y, "We need to verify your identity");
    y += 80;
    let form = if twin { "Form 1004" } else { "Form 1040" };
    if twin {
        c.trap(
            "constant",
            "form number in the instructions",
            "Form 1004",
            "Form 1040",
            "the individual income tax return is Form 1040; one digit is transposed",
        );
    }
    for t in [
        "We received a federal income tax return with your name and Social Security number. To protect you from identity theft, we are holding the return until we confirm that you sent it. We have not processed it and we have not issued a refund.".to_string(),
        "What you need to do. Please verify your identity within 30 days of the date of this letter. You can do this online or by phone.".to_string(),
        "Online. Go to idverify.irs.gov and follow the steps. You will need this letter, a copy of the return, and a photo identification.".to_string(),
        format!("By phone. Call 1-800-830-5084, Monday through Friday, 7 a.m. to 7 p.m. local time. Have this letter, your 2024 {form} and your 2023 {form} available when you call."),
        "After you verify your identity, we will process your return. It can take up to nine weeks to issue a refund. If you did not file this return, tell us when you call so we can protect your account.".to_string(),
        "Do not send us your Social Security card or other identification by mail.".to_string(),
    ] {
        y = c.para(BODY, L, y, BODY_W, 52, &t) + 26;
    }
    y += 40;
    c.line(BODY, L, y, "Thank you for your help.");
    y += 100;
    c.line(BODY, L, y, "Internal Revenue Service");
    c.line(SMALL, L, 3180, "Letter 5071C (Rev. 12-2024)   Catalog Number 53154W");
    vec![c.finish("5071c", "5071c", "IRS Letter 5071C", 1, 1)]
}
