//! Letters and notices: a lease-renewal offer, an HOA delinquency notice with a ledger, and a Texas vehicle
//! registration renewal notice (VIN with a valid check digit). Landlord, association and owners are invented.

use super::canvas::{Align, Canvas, Font, PageSpec, st};
use super::fmt::{date, money, usd};
use super::ids;
use super::kit::{L, R, TXT, TXT_B, block, footer, kv, letterhead, perforation, th};

const BODY: super::canvas::St = st(Font::Serif, 10.5);

pub fn lease(_twin: bool) -> Vec<PageSpec> {
    let letter = date(2024, 10, 15);
    let ends = date(2025, 1, 31);
    let reply = date(2024, 11, 18);
    let current = 142_000;
    let options = [
        ("12 months", date(2025, 2, 1), Some(date(2026, 1, 31)), 148_500),
        ("6 months", date(2025, 2, 1), Some(date(2025, 7, 31)), 154_500),
        ("Month to month", date(2025, 2, 1), None, 161_000),
    ];
    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Alder Court Apartments",
        &[
            "Managed by Ridgeline Property Group LLC",
            "1550 Millrace Drive, Salt Lake City UT 84101",
            "Office 801-555-0139   Monday to Friday 9 a.m. to 5 p.m.",
        ],
        250,
    );
    c.line(BODY, L, 640, &letter.long());
    block(&mut c, BODY, L, 740, 52, &["Marisol D. Echeverria", "1550 Millrace Drive, Apartment 4B", "Salt Lake City UT 84101"]);
    let mut y = 1000;
    c.line(st(Font::SerifB, 10.5), L, y, "Re: Renewal of your lease for Apartment 4B");
    y += 90;
    c.line(BODY, L, y, "Dear Ms. Echeverria,");
    y += 80;
    y = c.para(BODY, L, y, 2000, 56, &format!("Your current lease ends on {}. We have enjoyed having you as a resident and would like you to stay. Your current monthly rent is {}. The renewal choices below begin on {}.", ends.full(), usd(current), date(2025, 2, 1).full())) + 24;
    y += 10;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Lease term"),
            (Align::L, 750, "Begins"),
            (Align::L, 1200, "Ends"),
            (Align::R, 1800, "Monthly rent"),
            (Align::R, R - 10, "Change"),
        ],
    );
    for (term, from, to, rent) in options {
        let diff = rent - current;
        let pct = diff as f64 * 100.0 / current as f64;
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, term),
                (Align::L, 750, &from.mdy()),
                (Align::L, 1200, &to.map_or("--".to_string(), |d| d.mdy())),
                (Align::R, 1800, &usd(rent)),
                (Align::R, R - 10, &format!("+{} ({pct:.2}%)", usd(diff))),
            ],
        );
        y += 56;
    }
    y += 50;
    for t in [
        format!("To accept, sign and return the enclosed renewal agreement to the leasing office by {}. If we have not heard from you by then, we will assume you plan to move out when your lease ends, and we will begin showing the apartment.", reply.full()),
        "All other terms of your lease remain the same. Rent is due on the first of each month. A late fee applies to rent received after the fifth. If you plan to move out, please give us written notice at least 30 days before your lease ends.".to_string(),
        "If you have questions about these options, please stop by the leasing office or call us.".to_string(),
    ] {
        y = c.para(BODY, L, y, 2000, 56, &t) + 24;
    }
    y += 30;
    c.line(BODY, L, y, "Sincerely,");
    y += 160;
    c.line(BODY, L, y, "Dana Whitcombe");
    c.line(BODY, L, y + 52, "Community Manager, Alder Court Apartments");
    vec![c.finish("lease", "lease", "lease renewal letter", 1, 1)]
}

pub fn hoa(_twin: bool) -> Vec<PageSpec> {
    let notice = date(2025, 3, 12);
    let pay_by = date(2025, 4, 11);
    let late = 2_500;
    // (date, description, charge, payment)
    let ledger = [
        (date(2025, 1, 1), "Balance forward from fourth quarter 2024", 31_500, 0),
        (date(2025, 1, 1), "First quarter 2025 assessment", 31_500, 0),
        (date(2025, 1, 16), "Late fee", late, 0),
        (date(2025, 2, 3), "Payment received, check 2207", 0, 31_500),
        (date(2025, 2, 16), "Late fee", late, 0),
        (date(2025, 3, 1), "Special assessment: roof reserve (one time)", 45_000, 0),
    ];
    let mut c = Canvas::new();
    let _ = letterhead(
        &mut c,
        "Quail Hollow Homeowners Association",
        &[
            "c/o Sagebrush Community Management",
            "PO Box 2210, Boise ID 83701-2210",
            "Phone 208-555-0124   Email accounts at the management office",
        ],
        250,
    );
    c.line(st(Font::SansB, 14.0), L, 620, "NOTICE OF PAST-DUE ASSESSMENTS");
    c.line(TXT, L, 690, &format!("Date of notice: {}", notice.long()));
    block(&mut c, TXT, L, 790, 46, &["Lyle and Corinne Amundsen", "4426 Quail Hollow Drive", "Boise ID 83702-3318"]);
    c.cells(TXT, 790, &[(Align::L, 1500, "Property"), (Align::L, 1900, "Lot 22, Quail Hollow No. 2")]);
    c.cells(TXT, 836, &[(Align::L, 1500, "Account"), (Align::L, 1900, "QH-0022-4426")]);
    let mut y = 1050;
    y = c.para(st(Font::Serif, 10.0), L, y, 2000, 52, "Our records show that your account has a past-due balance. Under the association's covenants, assessments are due on the first day of each quarter and are late if not received by the fifteenth. A late fee of $25.00 is added for each month the account is past due. Please review the ledger below.") + 30;
    c.line(st(Font::SansB, 10.5), L, y, "Account ledger");
    y += 66;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Date"),
            (Align::L, 520, "Description"),
            (Align::R, 1650, "Charges"),
            (Align::R, 1950, "Payments"),
            (Align::R, R - 10, "Balance"),
        ],
    );
    let mut bal = 0;
    for (d, desc, ch, pay) in ledger {
        bal += ch - pay;
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, &d.mdy()),
                (Align::L, 520, desc),
                (Align::R, 1650, &if ch > 0 { money(ch) } else { String::new() }),
                (Align::R, 1950, &if pay > 0 { money(pay) } else { String::new() }),
                (Align::R, R - 10, &money(bal)),
            ],
        );
        y += 52;
    }
    c.hrule(L, R, y - 2, 2);
    c.cells(TXT_B, y + 6, &[(Align::L, 520, &format!("Total due as of {}", notice.mdy())), (Align::R, R - 10, &usd(bal))]);
    y += 130;
    for t in [
        format!("To bring your account current, we must receive {} by {}. If the balance is not paid by that date, the association may record a lien against your lot and refer the account for collection, and you may be responsible for the legal fees the association incurs.", usd(bal), pay_by.full()),
        "Pay by check to Quail Hollow Homeowners Association at the address above, or through the management company's online portal. Write your account number on the check. If you believe this notice is in error, or if you would like to ask for a payment plan, please contact the management office in writing before the date above.".to_string(),
        "The board of directors thanks you for your prompt attention.".to_string(),
    ] {
        y = c.para(st(Font::Serif, 10.0), L, y, 2000, 52, &t) + 24;
    }
    c.line(st(Font::Serif, 10.0), L, y + 40, "Sagebrush Community Management, agent for the Board of Directors");
    footer(&mut c, "Quail Hollow Homeowners Association   Notice of past-due assessments", 1, 1);
    vec![c.finish("hoa", "hoa", "HOA notice", 1, 1)]
}

pub fn vehicle_registration(_twin: bool) -> Vec<PageSpec> {
    let notice = date(2025, 4, 1);
    let expires = date(2025, 5, 31);
    let vin = ids::vin_with_check("1FTER4EH0KLA48215");
    let fees = [("Base registration fee", 5_075), ("Local county fee", 1_000), ("Processing and handling fee", 100)];
    let total: i64 = fees.iter().map(|f| f.1).sum();
    let mut c = Canvas::new();
    c.line(st(Font::GeorgiaB, 14.0), L, 250, "Texas Department of Motor Vehicles");
    c.line(st(Font::SansB, 13.0), L, 340, "Vehicle Registration Renewal Notice");
    let mut ry = 250;
    for (k, v) in [
        ("Notice date", notice.mdy()),
        ("Registration expires", expires.mdy()),
        ("Plate number", "TNZ-4821".to_string()),
        ("Renewal PIN", "5527-3318".to_string()),
    ] {
        c.cells(TXT, ry, &[(Align::L, 1500, k), (Align::R, R, &v)]);
        ry += 46;
    }
    block(&mut c, TXT, L + 20, 560, 46, &["Roderick A. Tillman", "9015 Cottonwood Bend", "Austin TX 78701-2260"]);
    let mut y = 860;
    c.line(st(Font::SansB, 10.5), L, y, "Vehicle");
    y += 66;
    for (k, v) in [
        ("Year and make", "2019 FORD".to_string()),
        ("Model and body", "RANGER   Pickup truck".to_string()),
        ("Vehicle identification number", vin.clone()),
        ("Registration class", "Passenger vehicle, 12-month".to_string()),
        ("Insurance on file", "Verified through the state insurance database".to_string()),
    ] {
        c.cells(TXT, y, &[(Align::L, L, k), (Align::L, 1000, &v)]);
        y += 50;
    }
    y += 70;
    c.line(st(Font::SansB, 10.5), L, y, "Renewal fees");
    y += 66;
    c.hrule(L, 1500, y - 8, 2);
    for (l, v) in fees {
        kv(&mut c, TXT, y, L, 1500, l, &usd(v));
        y += 50;
    }
    c.hrule(L, 1500, y - 8, 2);
    kv(&mut c, TXT_B, y + 6, L, 1500, "Total due", &usd(total));
    y += 150;
    for t in [
        format!("Your registration expires on {}. Renew before it expires to avoid a late penalty. You can renew online with the PIN above, by mail with the stub below, or in person at your county tax office. Your vehicle must have valid liability insurance and no unpaid tolls or parking citations that block renewal.", expires.long()),
        "After you renew, your new registration sticker will be mailed to the address above within about two weeks. Display it on the inside of the windshield, at the lower left corner as seen from inside the vehicle.".to_string(),
    ] {
        y = c.para(st(Font::Sans, 8.5), L, y, 2000, 42, &t) + 20;
    }
    let y = perforation(&mut c, 2400, "Detach here and mail this stub with your check or money order. Do not send cash.");
    c.cells(st(Font::SansB, 9.5), y, &[(Align::L, L, "Registration renewal stub")]);
    let mut yy = y + 80;
    for (k, v) in [("Plate number", "TNZ-4821".to_string()), ("VIN", vin.clone()), ("Total due", usd(total))] {
        c.cells(TXT, yy, &[(Align::L, L, k), (Align::L, 800, &v)]);
        yy += 48;
    }
    c.cells(TXT, yy + 20, &[(Align::L, L, "Amount enclosed"), (Align::L, 800, "$")]);
    c.frame(850, yy + 8, 1400, yy + 76, 3);
    c.barcode(L, 3000, 100, 2, "TNZ4821");
    c.cells(
        st(Font::Mono, 8.5),
        3130,
        &[(Align::L, L, &format!("TNZ4821 {} {:06} {}", &vin[9..], total, expires.iso().replace('-', "")))],
    );
    vec![c.finish("vehreg", "vehreg", "vehicle registration renewal", 1, 1)]
}
