//! Bills with remittance stubs: electric utility (Tampa FL), wireless phone (Austin TX) and a county property
//! tax bill (Ohio style, mills on assessed value). Utility, carrier and county are invented.

use super::canvas::{Align, Canvas, Font, PageSpec, st};
use super::fmt::{Date, bp_of, date, money, usd};
use super::kit::{L, R, TINY, TXT, TXT_B, block, footer, kv, letterhead, perforation, th};

fn header_right(c: &mut Canvas, y0: i32, rows: &[(&str, String)]) {
    let mut y = y0;
    for (k, v) in rows {
        c.cells(TXT, y, &[(Align::L, 1500, k), (Align::R, R, v)]);
        y += 46;
    }
}

/// kWh x rate (in tenths of a mill, i.e. dollars per kWh x 10^4) -> cents, half up.
fn energy(kwh: i64, rate_1e4: i64) -> i64 {
    (kwh * rate_1e4 * 2 + 100).div_euclid(200)
}

pub fn utility(_twin: bool) -> Vec<PageSpec> {
    let (bill, from, to, due) = (date(2025, 2, 7), date(2025, 1, 6), date(2025, 2, 5), date(2025, 2, 28));
    let (read_prev, read_now) = (48_215i64, 49_353i64);
    let kwh = read_now - read_prev;
    let days = to.days() - from.days() + 1;
    let (t1_kwh, t2_kwh) = (kwh.min(1000), (kwh - 1000).max(0));
    let customer = 1_450;
    let t1 = energy(t1_kwh, 934);
    let t2 = energy(t2_kwh, 1134);
    let fuel = energy(kwh, 412);
    let storm = energy(kwh, 61);
    let subtotal = customer + t1 + t2 + fuel + storm;
    let gross_receipts = (subtotal * 25_641 + 500_000).div_euclid(1_000_000);
    let franchise = bp_of(subtotal, 590);
    let current = subtotal + gross_receipts + franchise;
    let prev_bal = 18_742;
    let total_due = current; // the previous balance was paid in full
    let acct = "4400-217-9031";

    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Sunline Electric Cooperative",
        &[
            "Residential electric service",
            "PO Box 7710, Tampa FL 33675-7710",
            "Customer care 813-555-0136   Outage reporting 813-555-0137",
        ],
        250,
    );
    header_right(
        &mut c,
        250,
        &[
            ("Account number", acct.to_string()),
            ("Bill date", bill.long()),
            ("Billing period", format!("{} to {}", from.mdy(), to.mdy())),
            ("Days in period", days.to_string()),
            ("Payment due date", due.long()),
            ("Total amount due", usd(total_due)),
        ],
    );
    block(&mut c, TXT, L + 20, 640, 46, &["Calvin R. Dunmore", "5906 Palmetto Lane", "Tampa FL 33611-3402"]);
    let mut y = 900;
    c.line(st(Font::SansB, 10.5), L, y, "Service address: 5906 Palmetto Lane, Tampa FL 33611");
    y += 90;
    c.line(st(Font::SansB, 10.5), L, y, "Account summary");
    y += 70;
    c.hrule(L, 1300, y - 8, 2);
    for (l, v) in [
        ("Previous balance", usd(prev_bal)),
        (&format!("Payment received {} - thank you", date(2025, 1, 29).mdy()) as &str, format!("-{}", usd(prev_bal))),
        ("Balance forward", usd(0)),
        ("Current electric charges", usd(current)),
        ("Total amount due", usd(total_due)),
    ] {
        kv(&mut c, TXT, y, L, 1300, l, &v);
        y += 50;
    }
    c.hrule(L, 1300, y - 8, 2);
    let mut y2 = 1010;
    c.line(st(Font::SansB, 10.5), 1500, y2 - 70, "Your usage");
    for (l, v) in [
        ("Electricity used", format!("{kwh} kWh")),
        ("Average per day", format!("{} kWh", money((kwh * 200 + days) / (2 * days)))),
        ("Same period last year", "1,041 kWh".to_string()),
    ] {
        kv(&mut c, TXT, y2, 1500, R, l, &v);
        y2 += 50;
    }
    y += 80;
    c.para(
        st(Font::Sans, 8.0),
        L,
        y,
        2000,
        40,
        "Your next meter reading is scheduled for March 6, 2025. Pay online, by phone or at an authorized payment center. Payments received after the due date may be charged a late payment fee of 1.5% of the unpaid balance.",
    );
    let y = perforation(&mut c, 2330, "Detach here and return this stub with your payment. Please do not staple or fold.");
    c.cells(st(Font::SansB, 9.5), y, &[(Align::L, L, "Remittance stub"), (Align::R, R, "Sunline Electric Cooperative")]);
    let mut yy = y + 80;
    for (k, v) in [("Account number", acct.to_string()), ("Payment due date", due.mdy()), ("Total amount due", usd(total_due))] {
        c.cells(TXT, yy, &[(Align::L, L, k), (Align::L, 800, &v)]);
        yy += 48;
    }
    c.cells(TXT, yy + 20, &[(Align::L, L, "Amount enclosed"), (Align::L, 800, "$")]);
    c.frame(850, yy + 8, 1400, yy + 76, 3);
    block(&mut c, TXT, 1500, y + 80, 46, &["Sunline Electric Cooperative", "PO Box 7710", "Tampa FL 33675-7710"]);
    c.barcode(L, 3020, 100, 2, &acct.replace('-', ""));
    c.cells(
        st(Font::Mono, 8.5),
        3140,
        &[(Align::L, L, &format!("{} {:010} {}", acct.replace('-', ""), total_due, due.iso().replace('-', "")))],
    );
    let p1 = c.finish("utility", "utility", "electric utility bill", 1, 2);

    // page 2: usage and charges
    let mut c = Canvas::new();
    c.cells(
        TINY,
        200,
        &[
            (Align::L, L, "Sunline Electric Cooperative"),
            (Align::R, R, &format!("Account number {acct}   Bill date {}", bill.mdy())),
        ],
    );
    let mut y = 300;
    c.line(st(Font::SansB, 10.5), L, y, "Meter readings");
    y += 70;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Meter"),
            (Align::R, 900, "Previous read"),
            (Align::R, 1300, "Current read"),
            (Align::R, 1700, "Multiplier"),
            (Align::R, R - 10, "Usage (kWh)"),
        ],
    );
    c.cells(
        TXT,
        y,
        &[
            (Align::L, L + 10, "A4471982"),
            (Align::R, 900, &whole_commas(read_prev)),
            (Align::R, 1300, &whole_commas(read_now)),
            (Align::R, 1700, "1"),
            (Align::R, R - 10, &kwh.to_string()),
        ],
    );
    y += 120;
    c.line(st(Font::SansB, 10.5), L, y, "Electric charges");
    y += 70;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Description"),
            (Align::R, 1300, "Quantity"),
            (Align::R, 1750, "Rate"),
            (Align::R, R - 10, "Amount"),
        ],
    );
    let rows: Vec<(String, String, String, i64)> = vec![
        ("Customer charge".into(), "1 month".into(), "14.50".into(), customer),
        ("Energy charge, first 1,000 kWh".into(), format!("{t1_kwh} kWh"), "$0.0934".into(), t1),
        ("Energy charge, over 1,000 kWh".into(), format!("{t2_kwh} kWh"), "$0.1134".into(), t2),
        ("Fuel charge".into(), format!("{kwh} kWh"), "$0.0412".into(), fuel),
        ("Storm protection recovery".into(), format!("{kwh} kWh"), "$0.0061".into(), storm),
    ];
    for (d, q, r, a) in &rows {
        c.cells(TXT, y, &[(Align::L, L + 10, d), (Align::R, 1300, q), (Align::R, 1750, r), (Align::R, R - 10, &money(*a))]);
        y += 50;
    }
    c.hrule(1500, R, y, 2);
    c.cells(TXT_B, y + 8, &[(Align::L, 1500, "Electric service subtotal"), (Align::R, R - 10, &money(subtotal))]);
    y += 70;
    c.cells(
        TXT,
        y,
        &[(Align::L, L + 10, "Gross receipts tax"), (Align::R, 1300, "2.5641%"), (Align::R, R - 10, &money(gross_receipts))],
    );
    y += 50;
    c.cells(
        TXT,
        y,
        &[(Align::L, L + 10, "Municipal franchise fee"), (Align::R, 1300, "5.90%"), (Align::R, R - 10, &money(franchise))],
    );
    y += 50;
    c.hrule(1500, R, y, 2);
    c.cells(TXT_B, y + 8, &[(Align::L, 1500, "Total current electric charges"), (Align::R, R - 10, &money(current))]);
    y += 150;
    c.line(st(Font::SansB, 10.5), L, y, "Usage history");
    y += 70;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Billing month"),
            (Align::R, 900, "kWh"),
            (Align::R, 1300, "Days"),
            (Align::L, 1500, "Billing month"),
            (Align::R, 2000, "kWh"),
            (Align::R, R - 10, "Days"),
        ],
    );
    let hist = [
        ("Feb 2024", 862, 30),
        ("Mar 2024", 905, 31),
        ("Apr 2024", 1_012, 29),
        ("May 2024", 1_187, 33),
        ("Jun 2024", 1_310, 30),
        ("Jul 2024", 1_402, 31),
    ];
    let hist2 = [
        ("Aug 2024", 1_385, 31),
        ("Sep 2024", 1_241, 30),
        ("Oct 2024", 1_063, 30),
        ("Nov 2024", 884, 32),
        ("Dec 2024", 951, 30),
        ("Jan 2025", kwh, days),
    ];
    for (a, b) in hist.iter().zip(&hist2) {
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, a.0),
                (Align::R, 900, &a.1.to_string()),
                (Align::R, 1300, &a.2.to_string()),
                (Align::L, 1500, b.0),
                (Align::R, 2000, &b.1.to_string()),
                (Align::R, R - 10, &b.2.to_string()),
            ],
        );
        y += 50;
    }
    y += 70;
    for t in [
        "Rates shown are those in effect for this billing period. The fuel charge is adjusted periodically and passes through the actual cost of fuel and purchased power without markup. The storm protection recovery charge pays for hardening poles and lines against severe weather.",
        "Budget billing can level your payments through the year. Call customer care to ask about enrolling.",
    ] {
        y = c.para(st(Font::Serif, 7.0), L, y, 2000, 34, t) + 14;
    }
    footer(&mut c, "Sunline Electric Cooperative   Residential service", 2, 2);
    let p2 = c.finish("utility", "utility", "electric utility bill", 2, 2);
    vec![p1, p2]
}

fn whole_commas(n: i64) -> String {
    super::fmt::whole(n)
}

struct Line {
    number: &'static str,
    who: &'static str,
    plan: i64,
    discount: i64,
    device: i64,
    device_note: &'static str,
    fee: i64,
    data_gb: &'static str,
    minutes: i64,
    texts: i64,
}

pub fn phone(_twin: bool) -> Vec<PageSpec> {
    let bill = date(2025, 3, 3);
    let (from, to) = (date(2025, 2, 3), date(2025, 3, 2));
    let due = date(2025, 3, 27);
    let lines = [
        Line {
            number: "512-555-0123",
            who: "Marguerite",
            plan: 6_500,
            discount: -500,
            device: 3_499,
            device_note: "Device payment 14 of 24",
            fee: 349,
            data_gb: "28.4 GB",
            minutes: 412,
            texts: 1_873,
        },
        Line {
            number: "512-555-0124",
            who: "Elliot",
            plan: 4_500,
            discount: -500,
            device: 2_200,
            device_note: "Device payment 9 of 24",
            fee: 349,
            data_gb: "41.9 GB",
            minutes: 96,
            texts: 4_402,
        },
        Line {
            number: "512-555-0199",
            who: "Home Line",
            plan: 3_500,
            discount: -500,
            device: 0,
            device_note: "",
            fee: 349,
            data_gb: "3.1 GB",
            minutes: 38,
            texts: 61,
        },
    ];
    let e911 = 50;
    let tax = |l: &Line| bp_of(l.plan + l.discount + l.fee, 825);
    let line_total = |l: &Line| l.plan + l.discount + l.device + l.fee + tax(l) + e911;
    let total: i64 = lines.iter().map(line_total).sum();
    let prev = 14_203;
    let acct = "7701 3350 21";

    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Cedar Ridge Wireless",
        &["PO Box 91720, Austin TX 78709-1720", "Customer care 512-555-0161   Dial 611 from your phone"],
        250,
    );
    header_right(
        &mut c,
        250,
        &[
            ("Account number", acct.to_string()),
            ("Bill date", bill.long()),
            ("Service period", format!("{} to {}", from.mdy(), to.mdy())),
            ("Due date", due.long()),
            ("Amount due", usd(total)),
        ],
    );
    block(&mut c, TXT, L + 20, 640, 46, &["Marguerite A. Okafor", "7420 Mesquite Hollow Drive", "Austin TX 78701-3025"]);
    let mut y = 900;
    c.line(st(Font::SansB, 10.5), L, y, "Account summary");
    y += 70;
    c.hrule(L, 1300, y - 8, 2);
    for (l, v) in [
        ("Previous balance".to_string(), usd(prev)),
        (format!("Payment received {} - thank you", date(2025, 2, 25).mdy()), format!("-{}", usd(prev))),
        ("Monthly service and fees".to_string(), usd(lines.iter().map(|l| l.plan + l.discount + l.fee + e911).sum())),
        ("Device payments".to_string(), usd(lines.iter().map(|l| l.device).sum())),
        ("Taxes".to_string(), usd(lines.iter().map(tax).sum())),
        ("Total amount due".to_string(), usd(total)),
    ] {
        kv(&mut c, TXT, y, L, 1300, &l, &v);
        y += 50;
    }
    c.hrule(L, 1300, y - 8, 2);
    y += 110;
    c.line(st(Font::SansB, 10.5), L, y, "Charges by line");
    y += 70;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Line"),
            (Align::R, 1050, "Plan"),
            (Align::R, 1300, "Discount"),
            (Align::R, 1550, "Device"),
            (Align::R, 1800, "Fees"),
            (Align::R, 2050, "Taxes"),
            (Align::R, R - 10, "Total"),
        ],
    );
    for l in &lines {
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, &format!("{} {}", l.number, l.who)),
                (Align::R, 1050, &money(l.plan)),
                (Align::R, 1300, &money(l.discount)),
                (Align::R, 1550, &money(l.device)),
                (Align::R, 1800, &money(l.fee + e911)),
                (Align::R, 2050, &money(tax(l))),
                (Align::R, R - 10, &money(line_total(l))),
            ],
        );
        y += 52;
    }
    c.hrule(L, R, y - 2, 2);
    c.cells(TXT_B, y + 8, &[(Align::L, L + 10, "Total"), (Align::R, R - 10, &money(total))]);
    y += 130;
    c.para(st(Font::Sans, 8.0), L, y, 2000, 40, &format!("Autopay discount of $5.00 per line applies while your account is enrolled in Autopay with a bank account or debit card. Payments received after {} may be charged a late fee of $7.00.", due.long()));
    let y = perforation(&mut c, 2350, "Detach here and return this stub with your payment.");
    c.cells(st(Font::SansB, 9.5), y, &[(Align::L, L, "Payment stub"), (Align::R, R, "Cedar Ridge Wireless")]);
    let mut yy = y + 80;
    for (k, v) in [("Account number", acct.to_string()), ("Due date", due.mdy()), ("Amount due", usd(total))] {
        c.cells(TXT, yy, &[(Align::L, L, k), (Align::L, 800, &v)]);
        yy += 48;
    }
    c.cells(TXT, yy + 20, &[(Align::L, L, "Amount enclosed"), (Align::L, 800, "$")]);
    c.frame(850, yy + 8, 1400, yy + 76, 3);
    block(&mut c, TXT, 1500, y + 80, 46, &["Cedar Ridge Wireless", "PO Box 91720", "Austin TX 78709-1720"]);
    footer(&mut c, "Cedar Ridge Wireless", 1, 2);
    let p1 = c.finish("phone", "phone", "wireless phone bill", 1, 2);

    let mut c = Canvas::new();
    c.cells(
        TINY,
        200,
        &[(Align::L, L, "Cedar Ridge Wireless"), (Align::R, R, &format!("Account number {acct}   Bill date {}", bill.mdy()))],
    );
    let mut y = 300;
    for l in &lines {
        c.line(st(Font::SansB, 10.0), L, y, &format!("{} {}", l.number, l.who));
        y += 66;
        c.hrule(L, R, y - 10, 2);
        let mut items =
            vec![("Unlimited Plus plan".to_string(), money(l.plan)), ("Autopay discount".to_string(), money(l.discount))];
        if l.device > 0 {
            items.push((l.device_note.to_string(), money(l.device)));
        }
        items.push(("Administrative and telco recovery charge".to_string(), money(l.fee)));
        items.push(("Texas 911 emergency service fee".to_string(), money(e911)));
        items.push(("Sales tax 8.25% on service and fees".to_string(), money(tax(l))));
        for (d, a) in &items {
            c.cells(TXT, y, &[(Align::L, L + 40, d), (Align::R, 1700, a)]);
            y += 48;
        }
        c.cells(TXT_B, y, &[(Align::L, L + 40, "Line total"), (Align::R, 1700, &money(line_total(l)))]);
        y += 60;
        c.cells(
            st(Font::Sans, 7.5),
            y,
            &[(Align::L, L + 40, &format!("Usage this period: data {}   talk {} min   texts {}", l.data_gb, l.minutes, l.texts))],
        );
        y += 100;
    }
    c.hrule(L, R, y - 30, 2);
    c.cells(st(Font::SansB, 10.0), y, &[(Align::L, L, "Total of all lines"), (Align::R, 1700, &money(total))]);
    y += 120;
    for t in [
        "Device payments end when the device is paid in full. If you cancel service before then, the remaining balance is due. Sales tax is calculated on monthly service and fees; tax on a device was collected when it was purchased.",
        "Usage shown is for the service period. Unlimited plans may slow data speeds during network congestion after 50 GB of use in a month.",
    ] {
        y = c.para(st(Font::Serif, 7.0), L, y, 2000, 34, t) + 14;
    }
    footer(&mut c, "Cedar Ridge Wireless", 2, 2);
    let p2 = c.finish("phone", "phone", "wireless phone bill", 2, 2);
    vec![p1, p2]
}

pub fn property_tax(_twin: bool) -> Vec<PageSpec> {
    let market = 28_940_000;
    let assessed = market * 35 / 100;
    // taxing unit, mills (thousandths of a dollar per dollar of assessed value, in hundredths)
    let units = [
        ("Calder County general fund", 743),
        ("Calder County children services", 295),
        ("Westbrook City School District", 5_218),
        ("City of Westbrook", 310),
        ("Westbrook Public Library", 120),
        ("Calder Metro Parks", 95),
    ];
    let tax_of = |m: i64| (assessed * m + 50_000).div_euclid(100_000);
    let amounts: Vec<i64> = units.iter().map(|u| tax_of(u.1)).collect();
    let gross: i64 = amounts.iter().sum();
    let rollback = bp_of(gross, 1000);
    let owner = bp_of(gross, 250);
    let special = 4_800;
    let net = gross - rollback - owner + special;
    let first = net / 2 / 100 * 100 + (net / 2 % 100);
    let first_half = first;
    let second_half = net - first_half;
    let (due1, due2): (Date, Date) = (date(2025, 1, 31), date(2025, 7, 11));
    let mills_total: i64 = units.iter().map(|u| u.1).sum();
    let parcel = "044-117206-00.003";

    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Calder County Treasurer",
        &[
            "2024 Real Estate Tax Bill   Payable 2025",
            "100 Courthouse Square, Westbrook OH 43701",
            "Office 740-555-0152   Monday to Friday 8 a.m. to 4:30 p.m.",
        ],
        250,
    );
    header_right(
        &mut c,
        250,
        &[
            ("Parcel number", parcel.to_string()),
            ("Tax year", "2024, payable 2025".to_string()),
            ("Tax district", "044 Westbrook City - Westbrook SD".to_string()),
            ("Bill date", date(2025, 1, 6).long()),
        ],
    );
    block(&mut c, TXT, L + 20, 640, 46, &["Dale and Philippa Strand", "812 Heron Creek Road", "Westbrook OH 43701-2208"]);
    let mut y = 900;
    c.line(st(Font::SansB, 10.5), L, y, "Property: 812 Heron Creek Road   Lot 14 Heron Creek Subdivision Section 2");
    y += 90;
    c.line(st(Font::SansB, 10.5), L, y, "Valuation");
    y += 66;
    c.hrule(L, 1300, y - 8, 2);
    for (l, v) in [
        ("Appraised market value (100%)", money(market)),
        ("Taxable value (35% of market value)", money(assessed)),
        ("Total effective tax rate (mills)", format!("{}.{:02}", mills_total / 100, mills_total % 100)),
    ] {
        kv(&mut c, TXT, y, L, 1300, l, &v);
        y += 50;
    }
    c.hrule(L, 1300, y - 8, 2);
    y += 80;
    c.line(st(Font::SansB, 10.5), L, y, "Tax summary");
    y += 66;
    c.hrule(L, 1300, y - 8, 2);
    for (l, v) in [
        ("Gross real estate tax", money(gross)),
        ("Less 10% non-business credit", format!("-{}", money(rollback))),
        ("Less 2.5% owner-occupancy credit", format!("-{}", money(owner))),
        ("Special assessment: storm water fee", money(special)),
        ("Net annual tax", money(net)),
    ] {
        kv(&mut c, TXT, y, L, 1300, l, &v);
        y += 50;
    }
    c.hrule(L, 1300, y - 8, 2);
    let mut y2 = 1110;
    c.line(st(Font::SansB, 10.5), 1500, y2 - 70, "Installments");
    for (l, v) in [
        (format!("First half, due {}", due1.long()), money(first_half)),
        (format!("Second half, due {}", due2.long()), money(second_half)),
    ] {
        c.cells(TXT, y2, &[(Align::L, 1500, &l)]);
        c.cells(TXT, y2 + 46, &[(Align::R, R, &format!("${v}"))]);
        y2 += 110;
    }
    y += 80;
    y = c.para(st(Font::Sans, 8.0), L, y, 2000, 40, "Real estate taxes are paid in two installments. If the first half is not paid by the due date, a penalty is added to the unpaid amount. Taxes are the personal responsibility of the owner of record, whether or not a bill is received.") + 10;
    let _ = y;
    let y = perforation(
        &mut c,
        2350,
        "Detach here. Return this stub with your first-half payment. Make checks payable to Calder County Treasurer.",
    );
    c.cells(st(Font::SansB, 9.5), y, &[(Align::L, L, "First half payment stub"), (Align::R, R, "Calder County Treasurer")]);
    let mut yy = y + 80;
    for (k, v) in [("Parcel number", parcel.to_string()), ("Due date", due1.mdy()), ("Amount due", usd(first_half))] {
        c.cells(TXT, yy, &[(Align::L, L, k), (Align::L, 800, &v)]);
        yy += 48;
    }
    c.cells(TXT, yy + 20, &[(Align::L, L, "Amount enclosed"), (Align::L, 800, "$")]);
    c.frame(850, yy + 8, 1400, yy + 76, 3);
    c.barcode(L, 3040, 90, 2, &parcel.replace(['-', '.'], ""));
    footer(&mut c, "Calder County Treasurer   2024 Real Estate Tax Bill", 1, 2);
    let p1 = c.finish("proptax", "proptax", "county property tax bill", 1, 2);

    let mut c = Canvas::new();
    c.cells(
        TINY,
        200,
        &[
            (Align::L, L, "Calder County Treasurer   2024 Real Estate Tax Bill"),
            (Align::R, R, &format!("Parcel number {parcel}")),
        ],
    );
    let mut y = 300;
    c.line(st(Font::SansB, 10.5), L, y, "Where your tax dollars go");
    y += 70;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Taxing unit"),
            (Align::R, 1500, "Mills"),
            (Align::R, 1950, "Gross tax"),
            (Align::R, R - 10, "Share"),
        ],
    );
    for (u, a) in units.iter().zip(&amounts) {
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, u.0),
                (Align::R, 1500, &format!("{}.{:02}", u.1 / 100, u.1 % 100)),
                (Align::R, 1950, &money(*a)),
                (Align::R, R - 10, &format!("{:.1}%", *a as f64 * 100.0 / gross as f64)),
            ],
        );
        y += 52;
    }
    c.hrule(L, R, y - 2, 2);
    c.cells(
        TXT_B,
        y + 8,
        &[
            (Align::L, L + 10, "Total"),
            (Align::R, 1500, &format!("{}.{:02}", mills_total / 100, mills_total % 100)),
            (Align::R, 1950, &money(gross)),
        ],
    );
    y += 150;
    c.line(st(Font::SansB, 10.5), L, y, "Payment history");
    y += 70;
    y = th(
        &mut c,
        y,
        &[(Align::L, L + 10, "Installment"), (Align::L, 800, "Due date"), (Align::R, 1700, "Amount"), (Align::L, 1900, "Status")],
    );
    for (n, d, a) in [("First half", due1, first_half), ("Second half", due2, second_half)] {
        c.cells(
            TXT,
            y,
            &[(Align::L, L + 10, n), (Align::L, 800, &d.mdy()), (Align::R, 1700, &money(a)), (Align::L, 1900, "Unpaid")],
        );
        y += 52;
    }
    c.hrule(L, R, y - 2, 2);
    c.cells(TXT_B, y + 8, &[(Align::L, L + 10, "Total annual tax"), (Align::R, 1700, &money(first_half + second_half))]);
    y += 150;
    for t in [
        "How your tax is figured. The county auditor appraises property at market value. Taxable value is 35% of the appraised value. Each taxing unit sets a rate in mills, where one mill is one dollar of tax for each $1,000 of taxable value. The credits shown on page 1 are applied to the gross tax before the bill is divided into two installments.",
        "If you disagree with the value of your property, you may file a complaint with the county board of revision between January 1 and March 31 of the year after the tax year. Pay the bill while your complaint is pending; any reduction is refunded.",
    ] {
        y = c.para(st(Font::Serif, 7.0), L, y, 2000, 34, t) + 14;
    }
    footer(&mut c, "Calder County Treasurer   2024 Real Estate Tax Bill", 2, 2);
    let p2 = c.finish("proptax", "proptax", "county property tax bill", 2, 2);
    vec![p1, p2]
}
