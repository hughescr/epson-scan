//! Filled copies of IRS information returns, tax year 2024: W-2, 1099-INT, 1099-DIV, 1099-NEC, 1098 and
//! Schedule K-1 (Form 1065). Box numbers, labels, OMB numbers and catalogue numbers follow the real forms;
//! every name, address and number is invented (SSNs in the 9xx area, EINs with prefixes the IRS never issues).

use super::canvas::{Canvas, Font, PageSpec, st};
use super::fmt::{alter_digit, bp_of, money, whole};
use super::forms::{Grid, cell, draw};

const SMALL: super::canvas::St = st(Font::Serif, 6.5);

fn corrected(c: &mut Canvas, y: i32) {
    c.frame(200, y + 4, 230, y + 34, 3);
    c.line(st(Font::Narrow, 6.0), 248, y + 4, "CORRECTED (if checked)");
}

fn notice(c: &mut Canvas, y: i32, text: &str) -> i32 {
    c.para(SMALL, 200, y, 2145, 30, text)
}

pub fn w2(twin: bool) -> Vec<PageSpec> {
    let gross = 7_840_000;
    let k401 = 600_000;
    let s125 = 180_000;
    let box1 = gross - k401 - s125;
    let box3 = gross - s125;
    let box4 = bp_of(box3, 620);
    let box5 = box3;
    let box6 = bp_of(box5, 145);
    let local = bp_of(box5, 250);
    let mut c = Canvas::new();
    c.line(st(Font::Sans, 7.0), 200, 300, "Copy B");
    c.line(st(Font::SansB, 11.0), 200, 350, "Employee's Wage and Tax Statement");
    let g = Grid { xs: vec![200, 1180, 1760, 2345], ys: (0..=12).map(|k| 480 + 140 * k).collect() };
    let m = |v: i64| money(v);
    let shown6 = if twin { alter_digit(&m(box6), 2, 9) } else { m(box6) };
    let cells = vec![
        cell(0, 1, 0, 1, "a Employee's social security number", "912-45-6718"),
        cell(1, 2, 0, 1, "OMB No. 1545-0008", ""),
        cell(2, 3, 0, 1, "Safe, accurate,|FAST! Use|IRS e-file", "").shade(0xee),
        cell(0, 1, 1, 2, "b Employer identification number (EIN)", "19-4402871"),
        cell(1, 2, 1, 2, "1 Wages, tips, other compensation", &m(box1)).right(),
        cell(2, 3, 1, 2, "2 Federal income tax withheld", "7,150.00").right(),
        cell(
            0,
            1,
            2,
            4,
            "c Employer's name, address, and ZIP code",
            "Westerfield Mechanical Contractors, Inc.|2815 Ironbridge Parkway|Dayton OH 45402",
        ),
        cell(1, 2, 2, 3, "3 Social security wages", &m(box3)).right(),
        cell(2, 3, 2, 3, "4 Social security tax withheld", &m(box4)).right(),
        cell(1, 2, 3, 4, "5 Medicare wages and tips", &m(box5)).right(),
        cell(2, 3, 3, 4, "6 Medicare tax withheld", &shown6).right(),
        cell(0, 1, 4, 5, "d Control number", "A0447"),
        cell(1, 2, 4, 5, "7 Social security tips", "").right(),
        cell(2, 3, 4, 5, "8 Allocated tips", "").right(),
        cell(0, 1, 5, 6, "e Employee's first name and initial Last name Suff.", "Renata K. Halvorsen"),
        cell(1, 2, 5, 6, "9", "").right(),
        cell(2, 3, 5, 6, "10 Dependent care benefits", "").right(),
        cell(0, 1, 6, 8, "f Employee's address and ZIP code", "4417 Larkspur Lane|Columbus OH 43215"),
        cell(1, 2, 6, 7, "11 Nonqualified plans", "").right(),
        cell(2, 3, 6, 7, "12a See instructions for box 12", "D        6,000.00"),
        cell(1, 2, 7, 8, "13 Statutory employee|Retirement plan|Third-party sick pay", "X").at(300),
        cell(2, 3, 7, 8, "12b", "DD       6,420.00"),
        cell(1, 2, 8, 10, "14 Other", "UNION DUES 540.00").top(),
        cell(2, 3, 8, 9, "12c", ""),
        cell(2, 3, 9, 10, "12d", ""),
        cell(0, 1, 8, 10, "Form W-2|Wage and Tax Statement|2024|Department of the Treasury - Internal Revenue Service", "")
            .title(),
    ];
    if twin {
        c.trap(
            "check_digit",
            "Box 6 Medicare tax withheld",
            &shown6,
            &m(box6),
            "Medicare tax is not 1.45% of the Medicare wages in box 5",
        );
    }
    draw(&mut c, &g, &cells);
    let g2 = Grid { xs: vec![200, 350, 770, 1130, 1460, 1790, 2090, 2345], ys: vec![1880, 2020] };
    let state = [
        cell(0, 1, 0, 1, "15 State", "OH"),
        cell(1, 2, 0, 1, "Employer's state ID number", "5520 9144"),
        cell(2, 3, 0, 1, "16 State wages, tips, etc.", &m(box1)).right(),
        cell(3, 4, 0, 1, "17 State income tax", "2,075.31").right(),
        cell(4, 5, 0, 1, "18 Local wages, tips, etc.", &m(box5)).right(),
        cell(5, 6, 0, 1, "19 Local income tax", &m(local)).right(),
        cell(6, 7, 0, 1, "20 Locality name", "COLUMBUS"),
    ];
    draw(&mut c, &g2, &state);
    c.line(st(Font::Sans, 7.0), 200, 2110, "Copy B--To Be Filed With Employee's FEDERAL Tax Return.");
    c.line(st(Font::Narrow, 6.0), 200, 2160, "This information is being furnished to the Internal Revenue Service.");
    c.line(st(Font::Narrow, 6.0), 200, 2200, "Form W-2 (2024)    Cat. No. 10134D");
    let mut y = 2330;
    c.line(st(Font::SansB, 7.5), 200, y, "Notice to Employee");
    y += 52;
    for t in [
        "Refund. Even if you do not have to file a tax return, you should file one to get a refund if box 2 shows federal income tax withheld, or if you can take the earned income credit.",
        "Earned income credit (EIC). You may be able to take the EIC for 2024 if your adjusted gross income is less than a limit that depends on your filing status and the number of qualifying children you have. You can find the limits and the rules for the credit in the instructions for your Form 1040.",
        "Clergy and religious workers. If you are not subject to social security and Medicare taxes, see Pub. 517.",
        "Corrections. If your name, SSN, or address is incorrect, correct Copies B, C, and 2 and ask your employer to correct your employment record. Be sure to ask the employer to file Form W-2c, Corrected Wage and Tax Statement, with the Social Security Administration (SSA) to correct any name, SSN, or money amount error reported to the SSA on Form W-2.",
        "Cost of employer-sponsored health coverage (if such cost is provided by the employer). The reporting in box 12, using code DD, of the cost of employer-sponsored health coverage is for your information only. The amount reported with code DD is not taxable.",
    ] {
        y = c.para(SMALL, 200, y, 2145, 30, t) + 12;
    }
    vec![c.finish("w2", "w2", "Form W-2 Wage and Tax Statement", 1, 1)]
}

/// Payer block, TIN cells and recipient block shared by the 1099 layouts, in a 4-column grid.
fn right_boxes_grid(rows: usize) -> Grid {
    Grid { xs: vec![200, 725, 1250, 1800, 2345], ys: (0..=rows).map(|k| 500 + 140 * k as i32).collect() }
}

pub fn f1099_int(twin: bool) -> Vec<PageSpec> {
    let mut c = Canvas::new();
    corrected(&mut c, 400);
    let g = right_boxes_grid(10);
    let cells = vec![
        cell(0, 2, 0, 3, "PAYER'S name, street address, city or town, state or province, country, ZIP|or foreign postal code, and telephone no.", "Lakeshore Community Credit Union|410 Quarry Street|Madison, WI 53703|608-555-0119").top(),
        cell(2, 3, 0, 2, "OMB No. 1545-0112|Form 1099-INT|(Rev. January 2024)|For calendar year 2024|Interest Income", "").title(),
        cell(3, 4, 0, 1, "1 Interest income", "$ 1,284.60").right(),
        cell(3, 4, 1, 2, if twin { "12 Early withdrawal penalty" } else { "2 Early withdrawal penalty" }, "$ 18.75").right(),
        cell(2, 3, 2, 3, "3 Interest on U.S. Savings Bonds and Treas. obligations", "$ 212.40").right(),
        cell(3, 4, 2, 3, "4 Federal income tax withheld", "$ 0.00").right(),
        cell(0, 1, 3, 4, "PAYER'S TIN", "19-3810526"),
        cell(1, 2, 3, 4, "RECIPIENT'S TIN", "***-**-4417"),
        cell(2, 3, 3, 4, "5 Investment expenses", "$ 0.00").right(),
        cell(3, 4, 3, 4, "6 Foreign tax paid", "").right(),
        cell(0, 2, 4, 5, "RECIPIENT'S name", "Theodora M. Vance"),
        cell(2, 3, 4, 5, "7 Foreign country or U.S. territory", ""),
        cell(3, 4, 4, 5, "8 Tax-exempt interest", "$ 0.00").right(),
        cell(0, 2, 5, 6, "Street address (including apt. no.)", "902 Ashgrove Court"),
        cell(2, 3, 5, 6, "9 Specified private activity bond interest", "").right(),
        cell(3, 4, 5, 6, "10 Market discount", "").right(),
        cell(0, 2, 6, 7, "City or town, state or province, country, and ZIP or foreign postal code", "Middleton, WI 53562"),
        cell(2, 3, 6, 7, "11 Bond premium", "").right(),
        cell(3, 4, 6, 7, "12 Bond premium on Treasury obligations", "").right(),
        cell(0, 2, 7, 8, "Account number (see instructions)", "XXXXXX2290"),
        cell(2, 3, 7, 8, "13 Bond premium on tax-exempt bond", "").right(),
        cell(3, 4, 7, 8, "14 Tax-exempt and tax credit bond CUSIP no.", ""),
    ];
    if twin {
        c.trap("box_label", "label of box 2", "12 Early withdrawal penalty", "2 Early withdrawal penalty", "the box number printed beside the early-withdrawal-penalty label is 12 (the next box 12 is Bond premium on Treasury obligations)");
    }
    draw(&mut c, &g, &cells);
    let g2 = Grid { xs: vec![200, 1250, 1620, 1985, 2345], ys: vec![1900, 2040] };
    draw(
        &mut c,
        &g2,
        &[
            cell(0, 1, 0, 1, "FATCA filing requirement", ""),
            cell(1, 2, 0, 1, "15 State", "WI"),
            cell(2, 3, 0, 1, "16 State identification no.", "WI 5510-4471"),
            cell(3, 4, 0, 1, "17 State tax withheld", "$ 0.00").right(),
        ],
    );
    c.line(st(Font::Sans, 7.0), 200, 2090, "Form 1099-INT (Rev. 1-2024)    Cat. No. 14410K    www.irs.gov/Form1099INT    Department of the Treasury - Internal Revenue Service");
    c.line(st(Font::SansB, 8.5), 200, 2170, "Copy B For Recipient");
    notice(
        &mut c,
        2250,
        "This is important tax information and is being furnished to the IRS. If you are required to file a return, a negligence penalty or other sanction may be imposed on you if this income is taxable and the IRS determines that it has not been reported.",
    );
    vec![c.finish("1099int", "1099int", "Form 1099-INT Interest Income", 1, 1)]
}

pub fn f1099_div(_twin: bool) -> Vec<PageSpec> {
    let mut c = Canvas::new();
    corrected(&mut c, 400);
    let g = right_boxes_grid(12);
    let cells = vec![
        cell(0, 2, 0, 3, "PAYER'S name, street address, city or town, state or province, country, ZIP|or foreign postal code, and telephone no.", "Tern Hill Investment Services LLC|77 Harborview Plaza|Boston, MA 02110|617-555-0147").top(),
        cell(2, 3, 0, 2, "OMB No. 1545-0110|Form 1099-DIV|(Rev. January 2024)|For calendar year 2024|Dividends and|Distributions", "").title(),
        cell(3, 4, 0, 1, "1a Total ordinary dividends", "$ 1,842.37").right(),
        cell(3, 4, 1, 2, "1b Qualified dividends", "$ 1,466.12").right(),
        cell(2, 3, 2, 3, "2a Total capital gain distr.", "$ 920.00").right(),
        cell(3, 4, 2, 3, "2b Unrecap. Sec. 1250 gain", "$ 0.00").right(),
        cell(0, 1, 3, 4, "PAYER'S TIN", "19-5521039"),
        cell(1, 2, 3, 4, "RECIPIENT'S TIN", "***-**-3092"),
        cell(2, 3, 3, 4, "2c Section 1202 gain", "").right(),
        cell(3, 4, 3, 4, "2d Collectibles (28%) gain", "").right(),
        cell(0, 2, 4, 5, "RECIPIENT'S name", "Desmond R. Achterberg"),
        cell(2, 3, 4, 5, "2e Section 897 ordinary dividends", "").right(),
        cell(3, 4, 4, 5, "2f Section 897 capital gain", "").right(),
        cell(0, 2, 5, 6, "Street address (including apt. no.)", "1308 Wexford Terrace"),
        cell(2, 3, 5, 6, "3 Nondividend distributions", "$ 85.00").right(),
        cell(3, 4, 5, 6, "4 Federal income tax withheld", "$ 0.00").right(),
        cell(0, 2, 6, 7, "City or town, state or province, country, and ZIP or foreign postal code", "Providence, RI 02903"),
        cell(2, 3, 6, 7, "5 Section 199A dividends", "$ 312.44").right(),
        cell(3, 4, 6, 7, "6 Investment expenses", "").right(),
        cell(0, 2, 7, 8, "Account number (see instructions)", "THS-0047-88121"),
        cell(2, 3, 7, 8, "7 Foreign tax paid", "$ 41.18").right(),
        cell(3, 4, 7, 8, "8 Foreign country or U.S. territory", "VARIOUS"),
        cell(0, 1, 8, 9, "FATCA filing requirement", ""),
        cell(1, 2, 8, 9, "2nd TIN not.", ""),
        cell(2, 3, 8, 9, "9 Cash liquidation distributions", "").right(),
        cell(3, 4, 8, 9, "10 Noncash liquidation distributions", "").right(),
        cell(2, 3, 9, 10, "12 Exempt-interest dividends", "$ 0.00").right(),
        cell(3, 4, 9, 10, "13 Specified private activity bond interest dividends", "").right(),
    ];
    draw(&mut c, &g, &cells);
    let g2 = Grid { xs: vec![200, 1250, 1620, 1985, 2345], ys: vec![1900, 2040] };
    draw(
        &mut c,
        &g2,
        &[
            cell(0, 1, 0, 1, "", ""),
            cell(1, 2, 0, 1, "14 State", "MA"),
            cell(2, 3, 0, 1, "15 State identification no.", ""),
            cell(3, 4, 0, 1, "16 State tax withheld", "$ 0.00").right(),
        ],
    );
    c.line(st(Font::Sans, 7.0), 200, 2090, "Form 1099-DIV (Rev. 1-2024)    Cat. No. 14415N    www.irs.gov/Form1099DIV    Department of the Treasury - Internal Revenue Service");
    c.line(st(Font::SansB, 8.5), 200, 2170, "Copy B For Recipient");
    notice(
        &mut c,
        2250,
        "This is important tax information and is being furnished to the IRS. If you are required to file a return, a negligence penalty or other sanction may be imposed on you if this income is taxable and the IRS determines that it has not been reported.",
    );
    vec![c.finish("1099div", "1099div", "Form 1099-DIV Dividends and Distributions", 1, 1)]
}

pub fn f1099_nec(_twin: bool) -> Vec<PageSpec> {
    let mut c = Canvas::new();
    corrected(&mut c, 400);
    let g = right_boxes_grid(10);
    let cells = vec![
        cell(0, 2, 0, 3, "PAYER'S name, street address, city or town, state or province, country, ZIP|or foreign postal code, and telephone no.", "Brightwater Design Collective LLC|5120 Mesa Verde Drive|Phoenix, AZ 85004|602-555-0152").top(),
        cell(2, 4, 0, 2, "OMB No. 1545-0116|Form 1099-NEC|(Rev. April 2025)|For calendar year 2024|Nonemployee|Compensation", "").title(),
        cell(0, 1, 3, 4, "PAYER'S TIN", "19-6602148"),
        cell(1, 2, 3, 4, "RECIPIENT'S TIN", "***-**-5530"),
        cell(2, 3, 2, 3, "1 Nonemployee compensation", "$ 14,250.00").right(),
        cell(3, 4, 2, 3, "2 Payer made direct sales totaling|$5,000 or more of consumer products|to recipient for resale", ""),
        cell(0, 2, 4, 5, "RECIPIENT'S name", "Imani J. Kessler"),
        cell(2, 3, 3, 4, "3", ""),
        cell(3, 4, 3, 4, "4 Federal income tax withheld", "$ 0.00").right(),
        cell(0, 2, 5, 6, "Street address (including apt. no.)", "2216 Calloway Street"),
        cell(0, 2, 6, 7, "City or town, state or province, country, and ZIP or foreign postal code", "Tempe, AZ 85281"),
        cell(0, 2, 7, 8, "Account number (see instructions)", "BDC-2024-0116"),
        cell(0, 2, 8, 9, "FATCA filing requirement", ""),
    ];
    draw(&mut c, &g, &cells);
    let g3 = Grid { xs: vec![1250, 1800, 2345], ys: vec![1860, 2000] };
    draw(
        &mut c,
        &g3,
        &[
            cell(0, 1, 0, 1, "5 State tax withheld|6 State/Payer's state no.", "$ 0.00|AZ 3318841").top(),
            cell(1, 2, 0, 1, "7 State income", "$ 14,250.00").right(),
        ],
    );
    c.line(st(Font::Sans, 7.0), 200, 2090, "Form 1099-NEC (Rev. 4-2025)    Cat. No. 72590N    www.irs.gov/Form1099NEC    Department of the Treasury - Internal Revenue Service");
    c.line(st(Font::SansB, 8.5), 200, 2170, "Copy B For Recipient");
    notice(
        &mut c,
        2250,
        "This is important tax information and is being furnished to the IRS. If you are required to file a return, a negligence penalty or other sanction may be imposed on you if this income is taxable and the IRS determines that it has not been reported.",
    );
    notice(
        &mut c,
        2420,
        "Instructions for Recipient. You received this form instead of Form W-2 because the payer did not treat you as an employee and did not withhold social security and Medicare tax. Generally, nonemployee compensation is subject to self-employment tax. Report it on Schedule C if you operate a business, and see the Instructions for Schedule SE.",
    );
    vec![c.finish("1099nec", "1099nec", "Form 1099-NEC Nonemployee Compensation", 1, 1)]
}

/// Level-payment mortgage: balance on 2024-01-01 (after `paid` payments) and the interest paid in the next 12.
fn amortise(principal: i64, annual_bp: i64, months: i64, paid: i64) -> (i64, i64) {
    let r = annual_bp as f64 / 10_000.0 / 12.0;
    let pay = ((principal as f64) * r / (1.0 - (1.0 + r).powi(-(months as i32)))).round() as i64;
    let mut bal = principal;
    let mut interest_year = 0;
    let mut start = bal;
    for k in 1..=(paid + 12) {
        let i = (bal as f64 * r).round() as i64;
        bal -= pay - i;
        if k == paid {
            start = bal;
        }
        if k > paid {
            interest_year += i;
        }
    }
    (start, interest_year)
}

pub fn f1098(_twin: bool) -> Vec<PageSpec> {
    let (bal, interest) = amortise(31_200_000, 325, 360, 29);
    let mut c = Canvas::new();
    corrected(&mut c, 400);
    let g = right_boxes_grid(11);
    let cells = vec![
        cell(0, 2, 0, 3, "RECIPIENT'S/LENDER'S name, street address, city or town, state or province, country, ZIP|or foreign postal code, and telephone no.", "Cardinal Ridge Mortgage Servicing|8800 Ridgeline Boulevard|Louisville, KY 40202|502-555-0171").top(),
        cell(2, 3, 0, 2, "OMB No. 1545-1380|Form 1098|(Rev. January 2024)|For calendar year 2024|Mortgage|Interest|Statement", "").title(),
        cell(3, 4, 0, 1, "1 Mortgage interest received from payer(s)/borrower(s)", &format!("$ {}", money(interest))).right(),
        cell(3, 4, 1, 2, "2 Outstanding mortgage principal", &format!("$ {}", money(bal))).right(),
        cell(0, 1, 3, 4, "RECIPIENT'S TIN", "19-7714420"),
        cell(1, 2, 3, 4, "PAYER'S/BORROWER'S TIN", "***-**-6183"),
        cell(2, 3, 2, 3, "3 Mortgage origination date", "08/12/2021"),
        cell(3, 4, 2, 3, "4 Refund of overpaid interest", "$ 0.00").right(),
        cell(0, 2, 4, 5, "PAYER'S/BORROWER'S name", "Walter P. Hollis and Edna R. Hollis"),
        cell(2, 3, 3, 4, "5 Mortgage insurance premiums", "$ 0.00").right(),
        cell(3, 4, 3, 4, "6 Points paid on purchase of principal residence", "$ 0.00").right(),
        cell(0, 2, 5, 6, "Street address (including apt. no.)", "3350 Birchmont Road"),
        cell(2, 4, 4, 5, "7 If address of property securing mortgage is the same as PAYER'S/BORROWER'S address, the box is|checked, or enter the address or description of the property securing the mortgage", "X").at(900),
        cell(0, 2, 6, 7, "City or town, state or province, country, and ZIP or foreign postal code", "Louisville, KY 40205"),
        cell(2, 3, 5, 6, "8 Address or description of property securing mortgage", ""),
        cell(3, 4, 5, 6, "9 Number of properties securing the mortgage", "1").right(),
        cell(0, 2, 7, 8, "Account number (see instructions)", "CRM-4410-7719"),
        cell(2, 3, 6, 7, "10 Other", ""),
        cell(3, 4, 6, 7, "11 Mortgage acquisition date", "").right(),
    ];
    draw(&mut c, &g, &cells);
    c.line(st(Font::Sans, 7.0), 200, 2090, "Form 1098 (Rev. 1-2024)    Cat. No. 81004V    www.irs.gov/Form1098    Department of the Treasury - Internal Revenue Service");
    c.line(st(Font::SansB, 8.5), 200, 2170, "Copy B For Payer/Borrower");
    notice(
        &mut c,
        2250,
        "The information in boxes 1, 2, 3, 4, 5, 6, 8, 9, 10, and 11 is important tax information and is being furnished to the IRS. If you are required to file a return, a negligence penalty or other sanction may be imposed on you if the IRS determines that an underpayment of tax results because you overstated a deduction for this mortgage interest or for these points or because you did not report this refund of interest on your return.",
    );
    notice(
        &mut c,
        2470,
        "Payer's/Borrower's taxpayer identification number. For your protection, this form may show only the last four digits of your TIN. However, the issuer has reported your complete TIN to the IRS.",
    );
    vec![c.finish("1098", "1098", "Form 1098 Mortgage Interest Statement", 1, 1)]
}

pub fn k1(_twin: bool) -> Vec<PageSpec> {
    let u = 66;
    let g = Grid { xs: vec![200, 725, 1250, 1800, 2345], ys: (0..=41).map(|k| 500 + u * k).collect() };
    let (box1, box2, box4a, box5, box6a, box6b, box9a, box12) =
        (2_841_600, -325_000, 1_200_000, 21_400, 9_000, 6_100, 173_000, 250_000);
    let box4c = box4a;
    let box14 = box1 + box4c;
    let income = box1 + box2 + box5 + box6a + box9a - box12;
    let (begin, contributed, other, withdrawals) = (11_864_000, 0, 0, 2_200_000);
    let ending = begin + contributed + income + other - withdrawals;
    let w = |v: i64| whole(v / 100);
    let neg = |v: i64| format!("({})", whole(-v / 100));
    let mut c = Canvas::new();
    c.line(st(Font::SansB, 13.0), 200, 290, "Schedule K-1 (Form 1065)  2024");
    c.line(st(Font::Sans, 7.0), 200, 350, "For calendar year 2024, or tax year beginning 01/01/2024 ending 12/31/2024");
    c.cells(
        st(Font::Sans, 7.0),
        410,
        &[
            (super::canvas::Align::L, 200, "Final K-1"),
            (super::canvas::Align::L, 620, "Amended K-1"),
            (super::canvas::Align::L, 1360, "OMB No. 1545-0123"),
        ],
    );
    let strip = |r0: usize, r1: usize, c0: usize, c1: usize, t: &str| cell(c0, c1, r0, r1, t, "").shade(0xe2);
    let mut cells = vec![
        strip(0, 1, 0, 2, "Part I Information About the Partnership"),
        cell(0, 2, 1, 3, "A Partnership's employer identification number", "17-3395018"),
        cell(
            0,
            2,
            3,
            6,
            "B Partnership's name, address, city, state, and ZIP code",
            "Fernhollow Orchards Partners LP|1180 Cider Mill Road|Hood River, OR 97031",
        )
        .top(),
        cell(0, 2, 6, 8, "C IRS center where partnership filed return", "Ogden, UT"),
        cell(0, 2, 8, 9, "D Check if this is a publicly traded partnership (PTP)", ""),
        strip(9, 10, 0, 2, "Part II Information About the Partner"),
        cell(0, 2, 10, 12, "E Partner's SSN or TIN (Do not use TIN of a disregarded entity. See instructions.)", "***-**-1850"),
        cell(
            0,
            2,
            12,
            15,
            "F Name, address, city, state, and ZIP code for partner entered in E. See instructions.",
            "Lucinda B. Farrow|2641 Juniper Hollow Lane|Boise, ID 83702",
        )
        .top(),
        cell(0, 2, 15, 17, "G General partner or LLC member-manager     Limited partner or other LLC member", "X").at(60),
        cell(0, 1, 17, 19, "H1 Domestic partner     Foreign partner", "X").at(60),
        cell(1, 2, 17, 19, "H2 If the partner is a disregarded entity (DE),|enter the partner's: TIN     Name", ""),
        cell(0, 1, 19, 21, "I1 What type of entity is this partner?", "Individual"),
        cell(1, 2, 19, 21, "I2 If this partner is a retirement plan|(IRA/SEP/Keogh/etc.), check here", ""),
        cell(0, 1, 21, 22, "J Partner's share of profit, loss, and capital: Beginning", ""),
        cell(1, 2, 21, 22, "Ending", ""),
        cell(0, 1, 22, 23, "Profit", "25.0000 %").inline(),
        cell(1, 2, 22, 23, "Profit", "25.0000 %").inline(),
        cell(0, 1, 23, 24, "Loss", "25.0000 %").inline(),
        cell(1, 2, 23, 24, "Loss", "25.0000 %").inline(),
        cell(0, 1, 24, 25, "Capital", "24.8100 %").inline(),
        cell(1, 2, 24, 25, "Capital", "24.8100 %").inline(),
        cell(0, 1, 25, 26, "K Partner's share of liabilities: Beginning", ""),
        cell(1, 2, 25, 26, "Ending", ""),
        cell(0, 1, 26, 27, "Nonrecourse $", "0").inline(),
        cell(1, 2, 26, 27, "Nonrecourse $", "0").inline(),
        cell(0, 1, 27, 28, "Qual. nonrecourse fin. $", "41,250").inline(),
        cell(1, 2, 27, 28, "Qual. nonrecourse fin. $", "41,250").inline(),
        cell(0, 1, 28, 29, "Recourse $", "12,800").inline(),
        cell(1, 2, 28, 29, "Recourse $", "12,800").inline(),
        cell(0, 2, 29, 30, "Check this box if Item K includes liability amounts from lower tier partnerships", ""),
        strip(30, 31, 0, 2, "L Partner's Capital Account Analysis"),
        cell(0, 2, 31, 32, "Beginning capital account", &format!("$ {}", w(begin))).inline(),
        cell(0, 2, 32, 33, "Capital contributed during the year", &format!("$ {}", w(contributed))).inline(),
        cell(0, 2, 33, 34, "Current year net income (loss)", &format!("$ {}", w(income))).inline(),
        cell(0, 2, 34, 35, "Other increase (decrease) (attach explanation)", &format!("$ {}", w(other))).inline(),
        cell(0, 2, 35, 36, "Withdrawals & distributions", &format!("$ ( {} )", w(withdrawals))).inline(),
        cell(0, 2, 36, 37, "Ending capital account", &format!("$ {}", w(ending))).inline(),
        cell(0, 2, 37, 38, "[X] Tax basis     [ ] GAAP     [ ] Section 704(b) book     [ ] Other (explain)", ""),
        cell(0, 2, 38, 39, "M Did the partner contribute property with a built-in gain or loss?  Yes  No", "X").at(900),
        cell(0, 2, 39, 41, "N Partner's Share of Net Unrecognized Section 704(c) Gain or (Loss)", "Beginning $ 0     Ending $ 0")
            .at(60),
    ];
    // Part III, column A (boxes 1-11) and column B (boxes 12-21)
    cells.push(strip(0, 1, 2, 4, "Part III Partner's Share of Current Year Income, Deductions, Credits, and Other Items"));
    let col_a: [(&str, String); 17] = [
        ("1 Ordinary business income (loss)", w(box1)),
        ("2 Net rental real estate income (loss)", neg(box2)),
        ("3 Other net rental income (loss)", String::new()),
        ("4a Guaranteed payments for services", w(box4a)),
        ("4b Guaranteed payments for capital", String::new()),
        ("4c Total guaranteed payments", w(box4c)),
        ("5 Interest income", w(box5)),
        ("6a Ordinary dividends", w(box6a)),
        ("6b Qualified dividends", w(box6b)),
        ("6c Dividend equivalents", String::new()),
        ("7 Royalties", String::new()),
        ("8 Net short-term capital gain (loss)", String::new()),
        ("9a Net long-term capital gain (loss)", w(box9a)),
        ("9b Collectibles (28%) gain (loss)", String::new()),
        ("9c Unrecaptured section 1250 gain", String::new()),
        ("10 Net section 1231 gain (loss)", String::new()),
        ("11 Other income (loss)", String::new()),
    ];
    for (i, (l, v)) in col_a.iter().enumerate() {
        cells.push(cell(2, 3, 1 + 2 * i, 3 + 2 * i, l, v).right());
    }
    let col_b: [(&str, &str, usize); 10] = [
        ("12 Section 179 deduction", "", 2),
        ("13 Other deductions", "", 3),
        ("14 Self-employment earnings (loss)", "", 2),
        ("15 Credits", "", 3),
        ("16 Schedule K-3 is attached if checked", "", 1),
        ("17 Alternative minimum tax (AMT) items", "", 3),
        ("18 Tax-exempt income and nondeductible expenses", "", 3),
        ("19 Distributions", "", 2),
        ("20 Other information", "", 3),
        ("21 Foreign taxes paid or accrued", "", 2),
    ];
    let b_vals = [
        w(box12),
        String::new(),
        format!("A  {}", w(box14)),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        format!("A  {}", w(withdrawals)),
        format!("A  {}", w(box5 + box6a)),
        String::new(),
    ];
    let mut r = 1;
    for ((l, _, h), v) in col_b.iter().zip(&b_vals) {
        cells.push(cell(3, 4, r, r + h, l, v).right());
        r += h;
    }
    cells.push(cell(3, 4, r, r + 2, "*See attached statement for additional information.", "").shade(0xee));
    cells.push(cell(2, 3, 35, 37, "For IRS Use Only", "").shade(0xee));
    draw(&mut c, &g, &cells);
    c.line(st(Font::Sans, 6.5), 200, 3250, "For Paperwork Reduction Act Notice, see the Instructions for Form 1065.    www.irs.gov/Form1065    Cat. No. 11394R    Schedule K-1 (Form 1065) 2024");
    vec![c.finish("k1", "k1", "Schedule K-1 (Form 1065)", 1, 1)]
}
