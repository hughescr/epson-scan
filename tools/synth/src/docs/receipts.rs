//! Till receipts: an 80 mm thermal strip (38 monospace columns) on a grey scanner background.
//! Grocery (Austin TX), restaurant with tip (Columbus OH), hardware (Raleigh NC), pharmacy (Tampa FL).

use super::canvas::{Canvas, Font, PageSpec, st};
use super::fmt::{Date, alter_digit, bp_of, date, money};

const COLS: usize = 38;
const X: i32 = 860;
const LH: i32 = 42;
const STRIP: (i32, i32) = (800, 1745);

struct Rc {
    c: Canvas,
    y: i32,
}

impl Rc {
    fn new() -> Rc {
        Rc { c: Canvas::new(), y: 470 }
    }

    fn ln(&mut self, s: &str) {
        self.c.line(st(Font::Mono, 8.0), X, self.y, s);
        self.y += LH;
    }

    fn big(&mut self, s: &str) {
        self.c.c(st(Font::MonoB, 12.0), (STRIP.0 + STRIP.1) / 2, self.y, s).row();
        self.y += 62;
    }

    fn ctr(&mut self, s: &str) {
        self.c.c(st(Font::Mono, 8.0), (STRIP.0 + STRIP.1) / 2, self.y, s).row();
        self.y += LH;
    }

    fn lr(&mut self, l: &str, r: &str) {
        let gap = COLS.saturating_sub(l.chars().count() + r.chars().count()).max(1);
        self.ln(&format!("{l}{}{r}", " ".repeat(gap)));
    }

    fn gap(&mut self, px: i32) {
        self.y += px;
    }

    fn rule(&mut self) {
        self.ln(&"-".repeat(COLS));
    }

    fn trap(&mut self, kind: &str, field: &str, printed: &str, expected: &str, note: &str) {
        self.c.trap(kind, field, printed, expected, note);
    }

    /// Code 39 barcode centred on the strip, then its digits.
    fn barcode(&mut self, data: &str) {
        let (_, modules) = super::ids::code39(data);
        let module = if modules * 3 <= 800 { 3 } else { 2 };
        let w = modules * module;
        let x = (STRIP.0 + STRIP.1) / 2 - w / 2;
        self.c.barcode(x, self.y, 110, module, data);
        self.y += 130;
        self.ctr(data);
    }

    fn finish(mut self, doc: &str, kind: &str) -> Vec<PageSpec> {
        let end = self.y + 90;
        self.c.under(0, 0, 2544, 3327, [0xe4, 0xe4, 0xe4]).under(STRIP.0, 380, STRIP.1, end, [0xfe, 0xfd, 0xf9]);
        vec![self.c.finish(doc, doc, kind, 1, 1)]
    }
}

/// One receipt item: quantity in thousandths (1000 = one), unit price in cents.
#[derive(Clone, Copy)]
struct Line {
    name: &'static str,
    qty_milli: i64,
    unit: i64,
    taxable: bool,
    /// Sold by weight: quantity printed with this unit.
    weight: Option<&'static str>,
}

const fn each(name: &'static str, n: i64, unit: i64, taxable: bool) -> Line {
    Line { name, qty_milli: n * 1000, unit, taxable, weight: None }
}

const fn by_weight(name: &'static str, milli: i64, unit: i64, unit_name: &'static str) -> Line {
    Line { name, qty_milli: milli, unit, taxable: false, weight: Some(unit_name) }
}

impl Line {
    fn amount(&self) -> i64 {
        (self.qty_milli * self.unit + 500).div_euclid(1000)
    }

    fn qp(&self) -> String {
        match self.weight {
            Some(u) => format!("{}.{:03}{u}@{}", self.qty_milli / 1000, self.qty_milli % 1000, money(self.unit)),
            None if self.qty_milli == 1000 => String::new(),
            None => format!("{}@{}", self.qty_milli / 1000, money(self.unit)),
        }
    }
}

fn clock(h: u32, m: u32) -> String {
    format!("{}:{:02} {}", if h.is_multiple_of(12) { 12 } else { h % 12 }, m, if h < 12 { "AM" } else { "PM" })
}

fn dow3(d: Date) -> String {
    d.weekday_name()[..3].to_uppercase()
}

pub fn grocery(twin: bool) -> Vec<PageSpec> {
    let d = date(2025, 3, 10);
    let items = [
        by_weight("ORG BANANAS", 1380, 69, "lb"),
        each("WHOLE MILK 1 GAL", 1, 379, false),
        each("SOURDOUGH LOAF", 1, 449, false),
        each("EGGS LARGE 18CT", 1, 529, false),
        by_weight("CHICKEN THIGHS", 2310, 299, "lb"),
        by_weight("ROMA TOMATOES", 1120, 179, "lb"),
        each("BLACK BEANS 15OZ", 4, 109, false),
        each("GREEK YOGURT", 3, 125, false),
        each("SALTED BUTTER", 1, 499, false),
        each("PAPER TOWELS 6RL", 1, 899, true),
        each("DISH SOAP 24OZ", 1, 349, true),
        each("LED BULB 2PK", 1, 549, true),
    ];
    let sub: i64 = items.iter().map(Line::amount).sum();
    let taxable: i64 = items.iter().filter(|i| i.taxable).map(Line::amount).sum();
    let tax = bp_of(taxable, 825);
    let total = sub + tax;
    let count: i64 = items.iter().filter(|i| i.weight.is_none()).map(|i| i.qty_milli / 1000).sum::<i64>()
        + items.iter().filter(|i| i.weight.is_some()).count() as i64;
    let mut r = Rc::new();
    r.big("PECAN ROW GROCERS");
    r.ctr("STORE 0214");
    r.ctr("1820 Bluff Hollow Dr");
    r.ctr("Austin TX 78704  512-555-0143");
    r.gap(30);
    r.rule();
    r.ln(&format!("{}  {}  {}", dow3(d), d.mdy(), clock(16, 52)));
    r.ln("LANE 04  CASHIER 0318  TRN 004417");
    r.rule();
    r.gap(20);
    for it in &items {
        let flag = if it.taxable { "T" } else { " " };
        r.ln(&format!("{:<16} {:>11} {:>7} {flag}", it.name, it.qp(), money(it.amount())));
    }
    r.gap(30);
    r.lr("SUBTOTAL", &money(sub));
    r.lr("TAX 8.25% ON TAXABLE", &money(tax));
    r.lr("T = TAXABLE", &money(taxable));
    r.gap(10);
    let shown = if twin { alter_digit(&money(total), 2, 1) } else { money(total) };
    if twin {
        r.trap("total_sum", "TOTAL", &shown, &money(total), "total printed one dollar off the sum of the printed lines plus tax");
    }
    r.lr("TOTAL", &shown);
    r.gap(20);
    r.lr("VISA ************4419", &money(total));
    r.ln("CHIP  AUTH 604218  APPROVED");
    r.gap(20);
    r.ln(&format!("ITEMS SOLD {count}"));
    r.gap(20);
    r.ctr("Thank you for shopping Pecan Row");
    r.ctr("Food items are exempt from sales tax");
    r.gap(30);
    r.barcode("0214040417004417");
    r.finish("grocery", "grocery receipt")
}

pub fn restaurant(_twin: bool) -> Vec<PageSpec> {
    let d = date(2025, 4, 11);
    let items: [(i64, &str, i64); 7] = [
        (1, "Pretzel Bites", 1100),
        (1, "Harrow Wedge Salad", 1050),
        (2, "Smoked Brisket Plate", 3800),
        (1, "Fish and Chips", 1850),
        (2, "House Lager", 1300),
        (1, "Sparkling Water", 450),
        (1, "Sticky Toffee Pudding", 1000),
    ];
    let sub: i64 = items.iter().map(|i| i.2).sum();
    let tax = bp_of(sub, 750);
    let total = sub + tax;
    let tip = bp_of(sub, 2000);
    let mut r = Rc::new();
    r.big("HARROW & VINE KITCHEN");
    r.ctr("640 Alder Court");
    r.ctr("Columbus OH 43215");
    r.ctr("614-555-0172");
    r.gap(30);
    r.rule();
    r.ln("Table 14   Guests 3   Server DANA");
    r.ln(&format!("{} {}", d.mdy(), clock(19, 8)));
    r.ln("Check 20481");
    r.rule();
    r.gap(20);
    for (n, name, amt) in items {
        r.ln(&format!("{n:<3}{name:<27}{:>8}", money(amt)));
    }
    r.gap(30);
    r.lr("SUBTOTAL", &money(sub));
    r.lr("TAX 7.5%", &money(tax));
    r.lr("TOTAL", &money(total));
    r.gap(20);
    r.rule();
    r.ln("VISA ************7305   CHIP");
    r.ln("AUTH 118206");
    r.lr("AMOUNT", &money(total));
    r.lr("TIP 20%", &money(tip));
    r.lr("TOTAL CHARGED", &money(total + tip));
    r.gap(30);
    r.ctr("Thank you for dining with us");
    r.ctr("Gratuity is calculated on the pre-tax amount");
    r.finish("restaurant", "restaurant receipt with tip")
}

pub fn hardware(twin: bool) -> Vec<PageSpec> {
    let d = date(2025, 5, 17);
    let items = [
        each("COPPER ELBOW 3/4", 6, 289, true),
        each("COPPER TEE 3/4", 4, 429, true),
        each("PIPE STRAP 3/4 10PK", 2, 349, true),
        each("PTFE TAPE", 3, 129, true),
        each("BALL VALVE 3/4", 2, 1649, true),
        each("DECK SCREW 3IN 1LB", 3, 899, true),
        each("WOOD STAIN QT", 1, 1879, true),
        each("BRUSH 2IN", 2, 549, true),
    ];
    let sub: i64 = items.iter().map(Line::amount).sum();
    let tax = bp_of(sub, 725);
    let total = sub + tax;
    let tendered = 15_000;
    let mut r = Rc::new();
    r.big("OAKWOOD HARDWARE");
    r.ctr("& LUMBER");
    r.ctr("3306 Millbrook Rd");
    r.ctr("Raleigh NC 27609  919-555-0128");
    r.gap(30);
    r.rule();
    r.ln(&format!("{}  {}  {}", dow3(d), d.mdy(), clock(10, 21)));
    r.ln("REG 02  CLERK 0142  INV 0071163");
    r.rule();
    r.gap(20);
    for (k, it) in items.iter().enumerate() {
        let amt = money(it.amount());
        let shown = if twin && k == 2 { alter_digit(&amt, 1, 1) } else { amt.clone() };
        if twin && k == 2 {
            r.trap("line_arithmetic", "line amount", &shown, &amt, "quantity times unit price does not equal the printed amount");
        }
        r.ln(&format!("{:<16} {:>11} {:>7} T", it.name, it.qp(), shown));
    }
    r.gap(30);
    r.lr("SUBTOTAL", &money(sub));
    r.lr("NC + WAKE CO TAX 7.25%", &money(tax));
    r.lr("TOTAL", &money(total));
    r.gap(20);
    r.lr("CASH TENDERED", &money(tendered));
    r.lr("CHANGE", &money(tendered - total));
    r.gap(20);
    r.ctr("All sales are subject to 7.25% tax");
    r.ctr("Returns within 30 days with receipt");
    r.gap(30);
    r.barcode("0071163");
    r.finish("hardware", "hardware store receipt")
}

pub fn pharmacy(twin: bool) -> Vec<PageSpec> {
    let d = date(2025, 2, 18);
    // (name, qty, unit, taxable): prescriptions and OTC medicine are exempt in Florida
    let items = [
        ("ATORVASTATIN 20MG #90", "RX 4471920 COPAY", 1000, false),
        ("LISINOPRIL 10MG #90", "RX 4471921 COPAY", 1000, false),
        ("IBUPROFEN 200MG 100CT", "OTC", 849, false),
        ("PHONE CHARGER 6FT", "", 1299, true),
        ("GREETING CARD", "", 399, true),
        ("READING GLASSES +1.50", "", 1099, true),
    ];
    let sub: i64 = items.iter().map(|i| i.2).sum();
    let taxable: i64 = items.iter().filter(|i| i.3).map(|i| i.2).sum();
    let tax = bp_of(taxable, 750);
    let total = sub + tax;
    let mut r = Rc::new();
    r.big("BAYSHORE FAMILY PHARMACY");
    r.ctr("2209 Gandy Park Blvd");
    r.ctr("Tampa FL 33611  813-555-0166");
    r.ctr("Pharmacy permit PH 0000000");
    r.gap(30);
    r.rule();
    r.ln(&format!("{}  {}  {}", dow3(d), d.mdy(), clock(12, 36)));
    r.ln("REG 01  PHARMACIST 7  TRN 330291");
    r.rule();
    r.gap(20);
    for (name, tag, amt, taxable) in items {
        if tag.starts_with("RX") {
            r.ln(name);
            r.lr(tag, &money(amt));
        } else if tag == "OTC" {
            r.lr(name, &money(amt));
        } else {
            r.lr(name, &format!("{} T", money(amt)));
        }
        let _ = taxable;
    }
    r.gap(30);
    r.lr("SUBTOTAL", &money(sub));
    let shown = if twin { alter_digit(&money(tax), 1, 1) } else { money(tax) };
    if twin {
        r.trap("tax_rate", "TAX", &shown, &money(tax), "tax does not equal 7.5% of the taxable items");
    }
    r.lr("TAX 7.5% ON TAXABLE", &shown);
    r.lr("T = TAXABLE", &money(taxable));
    r.gap(10);
    r.lr("TOTAL", &money(total));
    r.gap(20);
    r.lr("DEBIT ************2260", &money(total));
    r.ln("AUTH 912455  APPROVED");
    r.gap(20);
    r.ctr("Prescriptions and medicines are exempt");
    r.ctr("from Florida sales tax");
    r.gap(30);
    r.barcode("330291");
    r.finish("pharmacy", "pharmacy receipt")
}
