//! Account statements: checking-account statement (two pages) and credit-card statement (two pages, with
//! a remittance coupon). The bank, the card issuer and all account holders are invented.

use super::canvas::{Align, Canvas, Font, PageSpec, st};
use super::fmt::{Date, bp_of, date, money, usd};
use super::ids;
use super::kit::{L, R, TINY, TXT, TXT_B, block, footer, kv, letterhead, perforation, th};

struct Tx {
    date: Date,
    desc: &'static str,
    /// Debit and credit in cents (one of them is zero).
    out: i64,
    inn: i64,
}

const fn debit(m: u32, d: u32, desc: &'static str, cents: i64) -> Tx {
    Tx { date: date(2025, m, d), desc, out: cents, inn: 0 }
}

const fn credit(m: u32, d: u32, desc: &'static str, cents: i64) -> Tx {
    Tx { date: date(2025, m, d), desc, out: 0, inn: cents }
}

pub fn bank(twin: bool) -> Vec<PageSpec> {
    let begin = 321_477;
    let txs = [
        credit(1, 2, "ACH CREDIT NORTHWIND CONSTRUCTION PAYROLL", 218_460),
        debit(1, 3, "CHECK 1048", 115_000),
        debit(1, 3, "POS PURCHASE SHELBY MARKET OMAHA NE", 8_642),
        debit(1, 6, "ONLINE TRANSFER TO SAVINGS 0214", 30_000),
        debit(1, 7, "AUTOPAY PRAIRIE GAS AND ELECTRIC", 11_855),
        debit(1, 8, "POS PURCHASE CROSSROADS FUEL 14", 5_218),
        debit(1, 10, "ATM WITHDRAWAL 2210 HARNEY AVE", 10_000),
        debit(1, 13, "CHECK 1049", 7_500),
        debit(1, 14, "AUTOPAY CEDAR RIDGE WIRELESS", 12_746),
        credit(1, 16, "ACH CREDIT NORTHWIND CONSTRUCTION PAYROLL", 218_460),
        debit(1, 17, "POS PURCHASE SHELBY MARKET OMAHA NE", 11_207),
        credit(1, 21, "MOBILE DEPOSIT", 35_000),
        debit(1, 22, "DEBIT CARD RUSTED SPUR GRILL OMAHA NE", 4_630),
        debit(1, 24, "ONLINE PAYMENT COBALT MESA CARD SERVICES", 25_000),
        debit(1, 27, "POS PURCHASE CROSSROADS FUEL 14", 4_987),
        credit(1, 30, "ACH CREDIT NORTHWIND CONSTRUCTION PAYROLL", 218_460),
        credit(1, 31, "INTEREST PAID", 84),
        debit(1, 31, "MONTHLY MAINTENANCE FEE", 800),
    ];
    let deposits: i64 = txs.iter().map(|t| t.inn).sum();
    let withdrawals: i64 = txs.iter().map(|t| t.out).sum();
    let ending = begin + deposits - withdrawals;
    let n_dep = txs.iter().filter(|t| t.inn > 0).count();
    let n_wd = txs.iter().filter(|t| t.out > 0).count();
    let acct = "4107 336 912";
    let routing = ids::aba("19040217");
    let (start, end) = (date(2025, 1, 1), date(2025, 1, 31));
    let split = 10;

    let header = |c: &mut Canvas, page: usize| {
        let y = letterhead(
            c,
            "Harbor Lantern Savings Bank",
            &["PO Box 40118, Omaha NE 68102-0118", "Customer service 402-555-0148   Open Monday to Friday 7 a.m. to 7 p.m."],
            250,
        );
        let mut ry = 250;
        for (k, v) in [
            ("Statement period", format!("{} through {}", start.mdy(), end.mdy())),
            ("Account number", acct.to_string()),
            ("Account type", "Everyday Checking".to_string()),
        ] {
            c.cells(TXT, ry, &[(Align::L, 1500, k), (Align::R, R, &v)]);
            ry += 46;
        }
        let _ = page;
        y
    };

    // page 1
    let mut c = Canvas::new();
    header(&mut c, 1);
    block(&mut c, TXT, L + 20, 560, 46, &["Gregory T. Pellerin", "3317 Sorrel Drive", "Omaha NE 68102-4417"]);
    let mut y = 800;
    c.line(st(Font::SansB, 10.5), L, y, "Account summary");
    y += 70;
    c.hrule(L, 1200, y - 8, 2);
    for (l, v) in [
        (format!("Beginning balance on {}", start.long()), usd(begin)),
        (format!("Deposits and other credits ({n_dep})"), usd(deposits)),
        (format!("Withdrawals and other debits ({n_wd})"), format!("-{}", usd(withdrawals))),
        (format!("Ending balance on {}", end.long()), usd(ending)),
    ] {
        kv(&mut c, TXT, y, L, 1200, &l, &v);
        y += 52;
    }
    c.hrule(L, 1200, y - 8, 2);
    let days = end.days() - start.days() + 1;
    let (mut b, mut total) = (begin, 0i64);
    for d in 0..days {
        b += txs.iter().filter(|t| t.date == start.plus(d)).map(|t| t.inn - t.out).sum::<i64>();
        total += b;
    }
    kv(&mut c, TXT, y + 10, L, 1200, "Average daily ledger balance", &usd((total * 2 + days) / (2 * days)));
    y += 150;
    c.line(st(Font::SansB, 10.5), L, y, "Transactions");
    y += 70;
    let cols = [
        (Align::L, L + 10, "Date"),
        (Align::L, 470, "Description"),
        (Align::R, 1750, "Withdrawals"),
        (Align::R, 2050, "Deposits"),
        (Align::R, R - 10, "Balance"),
    ];
    y = th(&mut c, y, &cols);
    c.cells(TXT, y, &[(Align::L, 470, "Beginning balance"), (Align::R, R - 10, &money(begin))]);
    y += 52;
    let mut bal = begin;
    for (i, t) in txs.iter().enumerate() {
        bal += t.inn - t.out;
        if i == split {
            footer(&mut c, "Harbor Lantern Savings Bank   Everyday Checking", 1, 2);
            let p1 = c.finish("bank", "bank", "checking account statement", 1, 2);
            // page 2
            let mut c2 = Canvas::new();
            c2.cells(
                TINY,
                200,
                &[
                    (Align::L, L, "Harbor Lantern Savings Bank"),
                    (Align::R, R, &format!("Account number {acct}   Statement period {} through {}", start.long(), end.long())),
                ],
            );
            let mut y2 = 320;
            c2.line(st(Font::SansB, 10.5), L, y2, "Transactions (continued)");
            y2 += 70;
            y2 = th(&mut c2, y2, &cols);
            let mut bal2 = begin + txs[..=i - 1].iter().map(|t| t.inn - t.out).sum::<i64>();
            for t in &txs[i..] {
                bal2 += t.inn - t.out;
                let shown_date = if twin && t.desc == "ONLINE PAYMENT COBALT MESA CARD SERVICES" {
                    "11/24".to_string()
                } else {
                    format!("{:02}/{:02}", t.date.m, t.date.d)
                };
                if twin && shown_date == "11/24" {
                    c2.trap(
                        "date_period",
                        "transaction date",
                        "11/24",
                        "01/24",
                        "date is outside the statement period and out of order",
                    );
                }
                let (o, n) =
                    (if t.out > 0 { money(t.out) } else { String::new() }, if t.inn > 0 { money(t.inn) } else { String::new() });
                c2.cells(
                    TXT,
                    y2,
                    &[
                        (Align::L, L + 10, &shown_date),
                        (Align::L, 470, t.desc),
                        (Align::R, 1750, &o),
                        (Align::R, 2050, &n),
                        (Align::R, R - 10, &money(bal2)),
                    ],
                );
                y2 += 52;
            }
            c2.hrule(L, R, y2, 2);
            y2 += 20;
            c2.cells(
                TXT_B,
                y2,
                &[
                    (Align::L, 470, "Ending balance"),
                    (Align::R, 1750, &money(withdrawals)),
                    (Align::R, 2050, &money(deposits)),
                    (Align::R, R - 10, &money(ending)),
                ],
            );
            y2 += 150;
            c2.line(st(Font::SansB, 10.5), L, y2, "Fees and interest this period");
            y2 += 70;
            kv(&mut c2, TXT, y2, L, 1200, "Monthly maintenance fee", "8.00");
            y2 += 52;
            kv(&mut c2, TXT, y2, L, 1200, "Interest paid this period", "0.84");
            y2 += 52;
            kv(&mut c2, TXT, y2, L, 1200, "Annual percentage yield earned", "0.05%");
            y2 += 150;
            c2.line(st(Font::SansB, 10.5), L, y2, "Important information");
            y2 += 60;
            for t in [
                "Please review this statement right away. If you think there is an error or you need more information about a transaction, call or write to us within 60 days of the date this statement was sent to you. In your message, give your name and account number, describe the item you are unsure about, and state the dollar amount.",
                "The monthly maintenance fee is waived when your combined daily balance is at least $2,500.00 or when you have direct deposits of $500.00 or more in the statement period.",
                "Deposits are insured as provided by federal law. Routing number for direct deposits and wires is shown below.",
            ] {
                y2 = c2.para(st(Font::Serif, 7.0), L, y2, 2000, 34, t) + 14;
            }
            c2.cells(TINY, y2 + 20, &[(Align::L, L, &format!("Routing number {routing}"))]);
            footer(&mut c2, "Harbor Lantern Savings Bank   Everyday Checking", 2, 2);
            let p2 = c2.finish("bank", "bank", "checking account statement", 2, 2);
            return vec![p1, p2];
        }
        let (o, n) = (if t.out > 0 { money(t.out) } else { String::new() }, if t.inn > 0 { money(t.inn) } else { String::new() });
        c.cells(
            TXT,
            y,
            &[
                (Align::L, L + 10, &format!("{:02}/{:02}", t.date.m, t.date.d)),
                (Align::L, 470, t.desc),
                (Align::R, 1750, &o),
                (Align::R, 2050, &n),
                (Align::R, R - 10, &money(bal)),
            ],
        );
        y += 52;
    }
    unreachable!("the split row is inside the list")
}

struct Card {
    trans: Date,
    post: Date,
    desc: &'static str,
    /// Positive: a purchase; negative: a payment or credit.
    amount: i64,
}

fn cd(td: (u32, u32), pd: (u32, u32), desc: &'static str, amount: i64) -> Card {
    Card { trans: date(2025, td.0, td.1), post: date(2025, pd.0, pd.1), desc, amount }
}

pub fn card(_twin: bool) -> Vec<PageSpec> {
    let (open, close) = (date(2025, 2, 7), date(2025, 3, 6));
    let due = date(2025, 3, 31);
    let prev = 184_219;
    let apr_bp = 2499; // 24.99%
    let txs = [
        cd((2, 7), (2, 8), "HOMESTEAD GROCERY 0412 BOISE ID", 9_417),
        cd((2, 9), (2, 10), "NORTHSTAR FUEL 0482 MERIDIAN ID", 4_388),
        cd((2, 10), (2, 11), "PAPER KITE BOOKS BOISE ID", 3_219),
        cd((2, 12), (2, 13), "STREAMBOX VIDEO SUBSCRIPTION", 1_299),
        cd((2, 14), (2, 15), "OAKHURST VETERINARY CLINIC", 18_650),
        cd((2, 15), (2, 16), "LARKIN AND SONS HARDWARE BOISE ID", 7_484),
        cd((2, 18), (2, 19), "SOUTHPORT OUTFITTERS ONLINE", 14_995),
        cd((2, 20), (2, 20), "PAYMENT THANK YOU", -50_000),
        cd((2, 21), (2, 22), "HOMESTEAD GROCERY 0412 BOISE ID", 12_863),
        cd((2, 23), (2, 24), "CITYLINE TRANSIT MONTHLY PASS", 6_500),
        cd((2, 25), (2, 26), "SOUTHPORT OUTFITTERS RETURN", -3_640),
        cd((2, 26), (2, 27), "CLOUDLOCKER STORAGE PLAN", 299),
        cd((2, 28), (3, 1), "NORTHSTAR FUEL 0482 MERIDIAN ID", 4_702),
        cd((3, 1), (3, 2), "RED FINCH CAFE BOISE ID", 2_846),
        cd((3, 3), (3, 4), "HOMESTEAD GROCERY 0412 BOISE ID", 10_154),
    ];
    let payments: i64 = txs.iter().filter(|t| t.amount < 0 && t.desc.starts_with("PAYMENT")).map(|t| -t.amount).sum();
    let credits: i64 = txs.iter().filter(|t| t.amount < 0 && !t.desc.starts_with("PAYMENT")).map(|t| -t.amount).sum();
    let purchases: i64 = txs.iter().filter(|t| t.amount > 0).map(|t| t.amount).sum();
    // average daily balance: the balance after each day's postings, summed over the cycle
    let days = close.days() - open.days() + 1;
    let mut bal = prev;
    let mut sum = 0i64;
    for d in 0..days {
        let day = open.plus(d);
        bal += txs.iter().filter(|t| t.post == day).map(|t| t.amount).sum::<i64>();
        sum += bal;
    }
    let adb = (sum * 2 + days) / (2 * days);
    let interest = (adb * apr_bp * days * 2 + 10_000 * 365) / (2 * 10_000 * 365);
    let fees = 0;
    let new_bal = prev - payments - credits + purchases + fees + interest;
    let min_due = (3_500i64).max(bp_of(new_bal, 100) + interest + fees).min(new_bal);
    let limit = 750_000;
    let acct = ids::card_number("400000123456789");
    let last4 = acct[acct.len() - 4..].to_string();

    // page 1
    let mut c = Canvas::new();
    let y = letterhead(
        &mut c,
        "Cobalt Mesa Bank",
        &["Cobalt Mesa Rewards Card", "PO Box 30415, Salt Lake City UT 84130-0415", "Customer service 1-800-555-0164"],
        250,
    );
    let _ = y;
    let mut ry = 250;
    for (k, v) in [
        ("Statement closing date", close.long()),
        ("Days in billing cycle", days.to_string()),
        ("Account number ending in", last4.clone()),
        ("Payment due date", due.long()),
        ("New balance", usd(new_bal)),
        ("Minimum payment due", usd(min_due)),
    ] {
        c.cells(TXT, ry, &[(Align::L, 1500, k), (Align::R, R, &v)]);
        ry += 46;
    }
    block(&mut c, TXT, L + 20, 640, 46, &["Joanna E. Whitlock", "2118 Cobbler Ridge Lane", "Boise ID 83702-4410"]);
    let mut y = 940;
    c.line(st(Font::SansB, 10.5), L, y, "Account summary");
    y += 70;
    c.hrule(L, 1250, y - 8, 2);
    for (l, v) in [
        ("Previous balance", usd(prev)),
        ("Payments", format!("-{}", usd(payments))),
        ("Other credits", format!("-{}", usd(credits))),
        ("Purchases", format!("+{}", usd(purchases))),
        ("Fees charged", format!("+{}", usd(fees))),
        ("Interest charged", format!("+{}", usd(interest))),
        ("New balance", usd(new_bal)),
    ] {
        kv(&mut c, TXT, y, L, 1250, l, &v);
        y += 50;
    }
    c.hrule(L, 1250, y - 8, 2);
    let mut y2 = 1010;
    for (l, v) in [
        ("Credit limit", usd(limit)),
        ("Available credit", usd(limit - new_bal)),
        ("Purchase APR", "24.99% (v)".to_string()),
        ("Average daily balance", usd(adb)),
        ("Rewards points earned this cycle", format!("{}", purchases / 100)),
    ] {
        kv(&mut c, TXT, y2, 1450, R, l, &v);
        y2 += 50;
    }
    y += 80;
    c.line(st(Font::SansB, 10.5), L, y, "Payment information");
    y += 60;
    let warning = format!(
        "Minimum payment warning: If you make only the minimum payment each period, you will pay more in interest and it will take you longer to pay off your balance. Pay by {} to avoid a late fee of up to $40.00.",
        due.long()
    );
    c.para(st(Font::Sans, 8.0), L, y, 2000, 40, &warning);
    let y = perforation(&mut c, 2300, "Detach here. Mail this coupon with your check in the enclosed envelope. Do not staple.");
    c.cells(st(Font::SansB, 9.5), y, &[(Align::L, L, "Payment coupon"), (Align::R, R, "Cobalt Mesa Rewards Card")]);
    let mut yy = y + 80;
    for (k, v) in [
        ("Account number", acct.clone()),
        ("Payment due date", due.mdy()),
        ("New balance", usd(new_bal)),
        ("Minimum payment due", usd(min_due)),
    ] {
        c.cells(TXT, yy, &[(Align::L, L, k), (Align::L, 800, &v)]);
        yy += 48;
    }
    c.cells(TXT, yy + 20, &[(Align::L, L, "Amount enclosed"), (Align::L, 800, "$")]);
    c.frame(850, yy + 8, 1400, yy + 76, 3);
    block(&mut c, TXT, 1500, y + 80, 46, &["Cobalt Mesa Bank", "PO Box 30415", "Salt Lake City UT 84130-0415"]);
    c.barcode(L, 3000, 100, 2, &acct.replace(' ', ""));
    c.cells(st(Font::Mono, 8.5), 3130, &[(Align::L, L, &format!("{} {:08} {:08}", acct.replace(' ', ""), new_bal, min_due))]);
    let p1 = c.finish("card", "card", "credit card statement", 1, 2);

    // page 2
    let mut c = Canvas::new();
    c.cells(
        TINY,
        200,
        &[
            (Align::L, L, "Cobalt Mesa Bank   Cobalt Mesa Rewards Card"),
            (Align::R, R, &format!("Account number {acct}   Closing date {}", close.mdy())),
        ],
    );
    let mut y = 300;
    c.line(st(Font::SansB, 10.5), L, y, "Transactions");
    y += 70;
    let cols = [
        (Align::L, L + 10, "Trans date"),
        (Align::L, 480, "Post date"),
        (Align::L, 760, "Description"),
        (Align::R, R - 10, "Amount"),
    ];
    y = th(&mut c, y, &cols);
    let section = |c: &mut Canvas, title: &str, rows: Vec<&Card>, y: &mut i32| {
        c.line(TXT_B, L, *y, title);
        *y += 54;
        for t in &rows {
            c.cells(
                TXT,
                *y,
                &[
                    (Align::L, L + 10, &t.trans.mdy2()),
                    (Align::L, 480, &t.post.mdy2()),
                    (Align::L, 760, t.desc),
                    (Align::R, R - 10, &if t.amount < 0 { format!("-{}", money(-t.amount)) } else { money(t.amount) }),
                ],
            );
            *y += 50;
        }
        let total: i64 = rows.iter().map(|t| t.amount).sum();
        c.hrule(1500, R, *y - 4, 2);
        c.cells(
            TXT_B,
            *y + 6,
            &[
                (Align::L, 1500, &format!("Total {}", title.to_lowercase())),
                (Align::R, R - 10, &if total < 0 { format!("-{}", money(-total)) } else { money(total) }),
            ],
        );
        *y += 100;
    };
    section(&mut c, "Payments and credits", txs.iter().filter(|t| t.amount < 0).collect(), &mut y);
    section(&mut c, "Purchases", txs.iter().filter(|t| t.amount > 0).collect(), &mut y);
    c.line(st(Font::SansB, 10.5), L, y, "Interest charge calculation");
    y += 70;
    y = th(
        &mut c,
        y,
        &[
            (Align::L, L + 10, "Type of balance"),
            (Align::R, 1000, "Average daily balance"),
            (Align::R, 1400, "APR"),
            (Align::R, 1750, "Days in cycle"),
            (Align::R, R - 10, "Interest charge"),
        ],
    );
    c.cells(
        TXT,
        y,
        &[
            (Align::L, L + 10, "Purchases"),
            (Align::R, 1000, &money(adb)),
            (Align::R, 1400, "24.99%"),
            (Align::R, 1750, &days.to_string()),
            (Align::R, R - 10, &money(interest)),
        ],
    );
    y += 52;
    c.hrule(1500, R, y, 2);
    c.cells(TXT_B, y + 8, &[(Align::L, 1500, "Total interest charged this period"), (Align::R, R - 10, &money(interest))]);
    y += 130;
    c.line(st(Font::SansB, 10.5), L, y, "Year to date");
    y += 60;
    kv(&mut c, TXT, y, L, 1250, "Total fees charged in 2025", "0.00");
    y += 50;
    kv(&mut c, TXT, y, L, 1250, "Total interest charged in 2025", &money(interest + 3_127));
    y += 110;
    for t in [
        "How we calculate interest. We figure the interest charge on your account by applying the periodic rate to the average daily balance of your account, including new purchases. To get the average daily balance, we take the beginning balance each day, add any new purchases and fees, and subtract any payments or credits. This gives us the daily balance. Then we add up all the daily balances for the billing cycle and divide the total by the number of days in the billing cycle.",
        "Billing rights. If you think there is a mistake on your statement, write to us at the address on the payment coupon as soon as you can, within 60 days after the statement was mailed. Tell us your name and account number, the dollar amount of the suspected error and why you think it is a mistake. You do not have to pay the amount in question while we investigate, but you are still obligated to pay the parts of the bill that are not in question.",
    ] {
        y = c.para(st(Font::Serif, 6.8), L, y, 2100, 32, t) + 14;
    }
    footer(&mut c, "Cobalt Mesa Bank   Cobalt Mesa Rewards Card", 2, 2);
    let p2 = c.finish("card", "card", "credit card statement", 2, 2);
    vec![p1, p2]
}
