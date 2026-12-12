//! The "realistic" page family: invented but internally consistent US and Canadian household and
//! small-business documents, plus trap twins that differ from their base page in one printed value.
//!
//! Every amount, rate, date, weekday and check digit is computed in code; `tests/docs.rs` re-derives them
//! from the truth lines. Page ids are `rd_<doc>` (one page), `rd_<doc>_p<N>` (several) and, for the
//! twin of a document, `rd_<doc>_trap[_p<N>]`.

pub mod bills;
pub mod business;
pub mod canvas;
pub mod cra;
pub mod fmt;
pub mod forms;
pub mod ids;
pub mod irs;
pub mod kit;
pub mod letters;
pub mod medical;
pub mod receipts;
pub mod render;
pub mod statements;
pub mod tax_forms;

use canvas::PageSpec;

/// Page-id prefix of the realistic family.
pub const PREFIX: &str = "rd_";

/// One document: how to build it (`true` builds the trap twin) and whether it has a twin.
pub struct DocDef {
    pub name: &'static str,
    pub kind: &'static str,
    pub build: fn(bool) -> Vec<PageSpec>,
    pub has_twin: bool,
}

const fn doc(name: &'static str, kind: &'static str, build: fn(bool) -> Vec<PageSpec>, has_twin: bool) -> DocDef {
    DocDef { name, kind, build, has_twin }
}

pub fn registry() -> Vec<DocDef> {
    vec![
        doc("cp2000", "IRS Notice CP2000 proposed changes", irs::cp2000, true),
        doc("cp14", "IRS Notice CP14 balance due", irs::cp14, false),
        doc("5071c", "IRS Letter 5071C identity verification", irs::l5071c, true),
        doc("bank", "checking account statement", statements::bank, true),
        doc("card", "credit card statement", statements::card, false),
        doc("utility", "electric utility bill", bills::utility, false),
        doc("phone", "wireless phone bill", bills::phone, false),
        doc("proptax", "county property tax bill", bills::property_tax, false),
        doc("eob", "explanation of benefits", medical::eob, true),
        doc("medbill", "medical bill", medical::medbill, false),
        doc("invoice", "commercial invoice", business::invoice, true),
        doc("po", "purchase order", business::purchase_order, false),
        doc("paystub", "pay stub", business::paystub, true),
        doc("lease", "lease renewal letter", letters::lease, false),
        doc("hoa", "HOA notice", letters::hoa, false),
        doc("vehreg", "vehicle registration renewal", letters::vehicle_registration, false),
        doc("noa", "CRA notice of assessment", cra::noa, false),
        doc("w2", "Form W-2 Wage and Tax Statement", tax_forms::w2, true),
        doc("1099int", "Form 1099-INT Interest Income", tax_forms::f1099_int, true),
        doc("1099div", "Form 1099-DIV Dividends and Distributions", tax_forms::f1099_div, false),
        doc("1099nec", "Form 1099-NEC Nonemployee Compensation", tax_forms::f1099_nec, false),
        doc("1098", "Form 1098 Mortgage Interest Statement", tax_forms::f1098, false),
        doc("k1", "Schedule K-1 (Form 1065)", tax_forms::k1, false),
        doc("grocery", "grocery receipt", receipts::grocery, true),
        doc("restaurant", "restaurant receipt with tip", receipts::restaurant, false),
        doc("hardware", "hardware store receipt", receipts::hardware, true),
        doc("pharmacy", "pharmacy receipt", receipts::pharmacy, true),
    ]
}

fn page_id(doc: &str, twin: bool, page: usize, pages: usize) -> String {
    let t = if twin { "_trap" } else { "" };
    if pages == 1 { format!("{PREFIX}{doc}{t}") } else { format!("{PREFIX}{doc}{t}_p{page}") }
}

/// Every page of one document (`twin` false), or just the page of its trap twin that carries the trap.
pub fn build(def: &DocDef, twin: bool) -> Vec<PageSpec> {
    let mut pages = (def.build)(twin);
    let n = pages.len();
    for (i, p) in pages.iter_mut().enumerate() {
        p.id = page_id(def.name, twin, i + 1, n);
        p.doc = def.name.to_string();
        p.doc_type = def.kind.to_string();
        p.page = i + 1;
        p.pages = n;
    }
    if twin {
        pages.retain(|p| p.trap.is_some());
    }
    pages
}

/// All realistic pages: every base page, then every trap twin page.
pub fn all_pages() -> Vec<PageSpec> {
    let reg = registry();
    let mut out: Vec<PageSpec> = reg.iter().flat_map(|d| build(d, false)).collect();
    out.extend(reg.iter().filter(|d| d.has_twin).flat_map(|d| build(d, true)));
    out
}

/// The id of the base page a twin page copies.
pub fn base_of(twin_id: &str) -> String {
    twin_id.replacen("_trap", "", 1)
}

pub fn is_realistic(id: &str) -> bool {
    id.starts_with(PREFIX)
}
