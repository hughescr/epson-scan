//! Small-business paperwork: a commercial invoice from a German supplier (EUR, IBAN with mod-97 check digits),
//! an Ontario purchase order (13% HST) and a biweekly pay stub with year-to-date columns. All parties invented.

use super::canvas::{Align, Canvas, Font, PageSpec, st};
use super::fmt::{alter_digit, bp_of, date, money, usd};
use super::ids;
use super::kit::{L, R, TXT, TXT_B, block, footer, kv, letterhead, perforation, th};

pub fn invoice(twin: bool) -> Vec<PageSpec> {
    let inv_date = date(2025, 3, 14);
    let due = inv_date.plus(45);
    // (HS code, description, pieces, unit price in cents EUR, kg each in tenths)
    let items = [
        ("8205.40", "Screwdriver set, 6 pieces", 40, 1_875, 8),
        ("8203.20", "Combination pliers 200 mm", 120, 940, 3),
        ("8467.21", "Cordless drill driver 18 V with case", 25, 7_450, 19),
        ("8206.00", "Tool kit, 98 pieces, in case", 12, 13_200, 62),
    ];
    let amounts: Vec<i64> = items.iter().map(|i| i.2 * i.3).collect();
    let goods: i64 = amounts.iter().sum();
    let packing = 8_500;
    let total = goods + packing;
    let weight_tenths: i64 = items.iter().map(|i| i.2 * i.4).sum();
    let iban = ids::iban("DE", "200999000412087356");
    let compact: String = iban.replace(' ', "");
    let shown_iban = if twin {
        let s = alter_digit(&compact, 6, 3);
        s.as_bytes().chunks(4).map(|c| String::from_utf8_lossy(c).into_owned()).collect::<Vec<_>>().join(" ")
    } else {
        iban.clone()
    };
    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Brandt Werkzeug GmbH",
        &["Hafenstrasse 41, 20457 Hamburg, Germany", "Tel +49 40 555 0143   VAT ID DE 812645190"],
        250,
    );
    c.line(st(Font::SansB, 16.0), 1500, 250, "COMMERCIAL INVOICE");
    let mut ry = 330;
    for (k, v) in [
        ("Invoice no.", "BW-2025-004417".to_string()),
        ("Invoice date", inv_date.long()),
        ("Customer no.", "CA-10873".to_string()),
        ("Payment due", due.long()),
    ] {
        c.cells(TXT, ry, &[(Align::L, 1500, k), (Align::R, R, &v)]);
        ry += 46;
    }
    let mut y = 560;
    c.line(TXT_B, L, y, "Sold to / ship to");
    block(&mut c, TXT, L, y + 52, 44, &["Ridgeback Fabrication Ltd.", "88 Barton Street East", "Hamilton ON L8L 3A1, Canada"]);
    c.line(TXT_B, 1500, y, "Shipment");
    for (i, l) in
        ["Terms of delivery: FCA Hamburg (Incoterms 2020)", "Country of origin: Germany", "Currency: EUR"].iter().enumerate()
    {
        c.line(TXT, 1500, y + 52 + i as i32 * 44, l);
    }
    y += 260;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Pos"),
            (Align::L, 330, "HS code"),
            (Align::L, 560, "Description"),
            (Align::R, 1500, "Qty"),
            (Align::R, 1900, "Unit price EUR"),
            (Align::R, R - 10, "Amount EUR"),
        ],
    );
    for (n, (it, a)) in items.iter().zip(&amounts).enumerate() {
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, &(n + 1).to_string()),
                (Align::L, 330, it.0),
                (Align::L, 560, it.1),
                (Align::R, 1500, &it.2.to_string()),
                (Align::R, 1900, &money(it.3)),
                (Align::R, R - 10, &money(*a)),
            ],
        );
        y += 52;
    }
    y += 20;
    c.hrule(1500, R, y - 4, 2);
    kv(&mut c, TXT, y + 6, 1500, R - 10, "Goods total", &money(goods));
    y += 52;
    kv(&mut c, TXT, y + 6, 1500, R - 10, "Export packing", &money(packing));
    y += 52;
    c.hrule(1500, R, y + 2, 2);
    kv(&mut c, TXT_B, y + 12, 1500, R - 10, "Invoice total EUR", &money(total));
    y += 120;
    c.line(
        TXT,
        L,
        y,
        &format!(
            "Total gross weight: {}.{} kg   Packages: 6 cartons   VAT: tax-exempt export delivery, 0%",
            weight_tenths / 10,
            weight_tenths % 10
        ),
    );
    y += 100;
    c.line(st(Font::SansB, 9.0), L, y, "Payment details");
    y += 60;
    for (k, v) in [
        ("Bank", "Hamburger Handelsbank AG".to_string()),
        ("Account holder", "Brandt Werkzeug GmbH".to_string()),
        ("IBAN", shown_iban.clone()),
        ("BIC", "HHBKDEH2XXX".to_string()),
        ("Reference", "BW-2025-004417".to_string()),
    ] {
        if twin && k == "IBAN" {
            c.trap(
                "check_digit",
                "IBAN",
                &shown_iban,
                &iban,
                "the IBAN's mod-97 check fails: one digit differs from the valid IBAN of this account",
            );
        }
        c.cells(TXT, y, &[(Align::L, L, k), (Align::L, 700, &v)]);
        y += 48;
    }
    y += 40;
    for t in [
        format!(
            "Payment terms: net 45 days from the invoice date, due {}. Goods remain our property until paid in full. Please quote the invoice number with your transfer and pay all bank charges on your side.",
            due.long()
        ),
        "We certify that the goods described are of German origin and that this invoice is true and correct.".to_string(),
    ] {
        y = c.para(st(Font::Serif, 7.5), L, y, 2100, 36, &t) + 14;
    }
    footer(&mut c, "Brandt Werkzeug GmbH   Commercial invoice BW-2025-004417", 1, 1);
    vec![c.finish("invoice", "invoice", "commercial invoice", 1, 1)]
}

pub fn purchase_order(_twin: bool) -> Vec<PageSpec> {
    let po_date = date(2025, 4, 8);
    let delivery = date(2025, 5, 2);
    let items = [
        ("SP-4410", "Steel plate 1/4 in x 4 ft x 8 ft, A36", 14, 38_900),
        ("RB-1209", "Rebar 15M x 6 m, bundle of 20", 6, 21_450),
        ("AN-3320", "Angle iron 2 x 2 x 1/4 in, 6 m", 40, 4_275),
        ("WE-0716", "Welding wire ER70S-6 0.035 in, 33 lb spool", 18, 9_990),
        ("GR-2203", "Grinding disc 4-1/2 in, box of 25", 10, 5_480),
    ];
    let amounts: Vec<i64> = items.iter().map(|i| i.2 * i.3).collect();
    let sub: i64 = amounts.iter().sum();
    let hst = bp_of(sub, 1300);
    let total = sub + hst;
    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Ridgeback Fabrication Ltd.",
        &["88 Barton Street East, Hamilton ON L8L 3A1", "Tel 905-555-0176   HST registration 74829 3316 RT0001"],
        250,
    );
    c.line(st(Font::SansB, 16.0), 1500, 250, "PURCHASE ORDER");
    let mut ry = 330;
    for (k, v) in [
        ("PO number", "2025-0412".to_string()),
        ("PO date", po_date.long()),
        ("Requested delivery", delivery.full()),
        ("Terms", "Net 30   FOB destination".to_string()),
    ] {
        c.cells(TXT, ry, &[(Align::L, 1500, k), (Align::R, R, &v)]);
        ry += 46;
    }
    let y = 560;
    c.line(TXT_B, L, y, "Vendor");
    block(&mut c, TXT, L, y + 52, 44, &["Dunmore Steel Supply Ltd.", "1420 Burlington Street", "Hamilton ON L8H 3L3"]);
    c.line(TXT_B, 1500, y, "Ship to");
    block(
        &mut c,
        TXT,
        1500,
        y + 52,
        44,
        &["Ridgeback Fabrication Ltd.", "Receiving dock, 88 Barton Street East", "Hamilton ON L8L 3A1"],
    );
    let mut y = y + 260;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Item"),
            (Align::L, 450, "Description"),
            (Align::R, 1500, "Qty"),
            (Align::R, 1900, "Unit price"),
            (Align::R, R - 10, "Amount"),
        ],
    );
    for (it, a) in items.iter().zip(&amounts) {
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, it.0),
                (Align::L, 450, it.1),
                (Align::R, 1500, &it.2.to_string()),
                (Align::R, 1900, &money(it.3)),
                (Align::R, R - 10, &money(*a)),
            ],
        );
        y += 52;
    }
    y += 20;
    c.hrule(1500, R, y - 4, 2);
    kv(&mut c, TXT, y + 6, 1500, R - 10, "Subtotal", &money(sub));
    y += 52;
    kv(&mut c, TXT, y + 6, 1500, R - 10, "HST 13%", &money(hst));
    y += 52;
    c.hrule(1500, R, y + 2, 2);
    kv(&mut c, TXT_B, y + 12, 1500, R - 10, "PO total (CAD)", &usd(total));
    y += 150;
    y = c.para(
        st(Font::Sans, 8.0),
        L,
        y,
        2000,
        40,
        "Please confirm this order and the delivery date by return email. Quote the PO number on all packing slips and invoices. Mill test certificates are required with every steel shipment. Material that does not meet the specification will be returned at the vendor's cost.",
    ) + 20;
    y += 100;
    c.cells(TXT, y, &[(Align::L, L, "Ordered by"), (Align::L, 1300, "Approved by")]);
    c.hrule(L + 300, 1150, y + 46, 2);
    c.hrule(1650, R, y + 46, 2);
    c.cells(
        st(Font::Sans, 7.0),
        y + 66,
        &[(Align::L, L + 300, "Purchasing, K. Doucette"), (Align::L, 1650, "Operations manager")],
    );
    footer(&mut c, "Ridgeback Fabrication Ltd.   Purchase order 2025-0412", 1, 1);
    vec![c.finish("po", "po", "purchase order", 1, 1)]
}

/// Percent-based pay deductions for a gross amount (cents).
struct Ded {
    k401: i64,
    medical: i64,
    ss: i64,
    medicare: i64,
    state: i64,
    local: i64,
}

fn deductions(gross: i64, periods: i64) -> Ded {
    let k401 = bp_of(gross, 500);
    let medical = 6_250 * periods;
    let fica_base = gross - medical;
    Ded {
        k401,
        medical,
        ss: bp_of(fica_base, 620),
        medicare: bp_of(fica_base, 145),
        state: bp_of(gross - medical - k401, 275),
        local: bp_of(fica_base, 250),
    }
}

pub fn paystub(twin: bool) -> Vec<PageSpec> {
    let (from, to, paid) = (date(2025, 2, 2), date(2025, 2, 15), date(2025, 2, 21));
    let (reg_rate, reg_hours) = (3_125, 80);
    let (ot_rate, ot_hours_x10) = (4_688, 45); // 1.5 x 31.25 = 46.875, shown 46.88
    let reg = reg_rate * reg_hours;
    let ot = (ot_rate * ot_hours_x10 + 5) / 10;
    let gross = reg + ot;
    let (ytd_reg, ytd_ot) = (reg * 4, ot * 2);
    let ytd_gross = ytd_reg + ytd_ot;
    let cur = deductions(gross, 1);
    let ytd = deductions(ytd_gross, 4);
    let (fed, fed_ytd) = (28_500, 113_000);
    let taxes = fed + cur.ss + cur.medicare + cur.state + cur.local;
    let pre = cur.k401 + cur.medical;
    let net = gross - taxes - pre;
    let taxes_ytd = fed_ytd + ytd.ss + ytd.medicare + ytd.state + ytd.local;
    let pre_ytd = ytd.k401 + ytd.medical;
    let shown_net = if twin { alter_digit(&money(net), 2, 4) } else { money(net) };

    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Northfield Pattern Works, Inc.",
        &["1900 Edison Parkway, Columbus OH 43215", "Payroll 614-555-0190"],
        250,
    );
    c.line(st(Font::SansB, 14.0), 1500, 250, "EARNINGS STATEMENT");
    let mut ry = 330;
    for (k, v) in [
        ("Pay date", paid.mdy()),
        ("Pay period", format!("{} - {}", from.mdy(), to.mdy())),
        ("Advice number", "00418273".to_string()),
    ] {
        c.cells(TXT, ry, &[(Align::L, 1500, k), (Align::R, R, &v)]);
        ry += 46;
    }
    block(&mut c, TXT, L, 520, 46, &["Dominic Q. Radcliffe", "7733 Quarry Hill Drive", "Columbus OH 43215-5120"]);
    for (i, (k, v)) in [
        ("Employee ID", "E-04471"),
        ("Social Security no.", "***-**-8825"),
        ("Filing status", "Single, 0 allowances"),
        ("Department", "Pattern shop"),
    ]
    .iter()
    .enumerate()
    {
        c.cells(TXT, 520 + i as i32 * 46, &[(Align::L, 1000, k), (Align::L, 1500, v)]);
    }
    let mut y = 800;
    c.line(st(Font::SansB, 10.0), L, y, "Earnings");
    y += 66;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Description"),
            (Align::R, 1000, "Rate"),
            (Align::R, 1300, "Hours"),
            (Align::R, 1750, "Current"),
            (Align::R, R - 10, "Year to date"),
        ],
    );
    c.cells(
        TXT,
        y,
        &[
            (Align::L, L + 10, "Regular"),
            (Align::R, 1000, &money(reg_rate)),
            (Align::R, 1300, "80.00"),
            (Align::R, 1750, &money(reg)),
            (Align::R, R - 10, &money(ytd_reg)),
        ],
    );
    y += 52;
    c.cells(
        TXT,
        y,
        &[
            (Align::L, L + 10, "Overtime"),
            (Align::R, 1000, &money(ot_rate)),
            (Align::R, 1300, "4.50"),
            (Align::R, 1750, &money(ot)),
            (Align::R, R - 10, &money(ytd_ot)),
        ],
    );
    y += 52;
    c.hrule(L, R, y - 2, 2);
    c.cells(
        TXT_B,
        y + 6,
        &[(Align::L, L + 10, "Gross pay"), (Align::R, 1750, &money(gross)), (Align::R, R - 10, &money(ytd_gross))],
    );
    y += 130;
    c.line(st(Font::SansB, 10.0), L, y, "Taxes and deductions");
    y += 66;
    y = th(&mut c, y, &[(Align::L, L + 10, "Description"), (Align::R, 1750, "Current"), (Align::R, R - 10, "Year to date")]);
    for (d, a, b) in [
        ("Federal income tax", fed, fed_ytd),
        ("Social Security tax", cur.ss, ytd.ss),
        ("Medicare tax", cur.medicare, ytd.medicare),
        ("Ohio state income tax", cur.state, ytd.state),
        ("Columbus city income tax", cur.local, ytd.local),
    ] {
        c.cells(TXT, y, &[(Align::L, L + 10, d), (Align::R, 1750, &money(a)), (Align::R, R - 10, &money(b))]);
        y += 52;
    }
    c.cells(
        TXT_B,
        y + 4,
        &[(Align::L, L + 10, "Total taxes"), (Align::R, 1750, &money(taxes)), (Align::R, R - 10, &money(taxes_ytd))],
    );
    y += 80;
    for (d, a, b) in [("401(k) contribution 5%", cur.k401, ytd.k401), ("Medical insurance", cur.medical, ytd.medical)] {
        c.cells(TXT, y, &[(Align::L, L + 10, d), (Align::R, 1750, &money(a)), (Align::R, R - 10, &money(b))]);
        y += 52;
    }
    c.cells(
        TXT_B,
        y + 4,
        &[(Align::L, L + 10, "Total deductions"), (Align::R, 1750, &money(pre)), (Align::R, R - 10, &money(pre_ytd))],
    );
    y += 100;
    c.hrule(L, R, y - 6, 3);
    if twin {
        c.trap("total_sum", "Net pay", &shown_net, &money(net), "net pay is not gross pay minus total taxes and deductions");
    }
    c.cells(st(Font::SansB, 11.0), y + 10, &[(Align::L, L + 10, "Net pay"), (Align::R, 1750, &shown_net)]);
    y += 110;
    c.cells(TXT, y, &[(Align::L, L + 10, "Direct deposit to checking ****3417"), (Align::R, 1750, &money(net))]);
    y += 80;
    c.cells(TXT, y, &[(Align::L, L + 10, "Vacation balance"), (Align::R, 1750, "62.40 hours")]);
    let _ = perforation(&mut c, 3050, "Void after 90 days. This is not a negotiable instrument.");
    footer(&mut c, "Northfield Pattern Works, Inc.   Earnings statement", 1, 1);
    vec![c.finish("paystub", "paystub", "pay stub", 1, 1)]
}
