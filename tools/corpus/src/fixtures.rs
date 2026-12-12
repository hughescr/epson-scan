//! Synthetic scanned documents for the tests: text pages drawn as vector PDF, rendered to pixels with
//! `CoreGraphics`, and put back into a PDF as one page-sized image per page, as a scanner would. The
//! realistic pages of `tools/synth/out-realistic/clean` (statements, tax forms, receipts) are used
//! too when that folder exists.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use lopdf::{Dictionary, Document, Object, Stream, dictionary};

use crate::cg::{Pdf, Raster, decode_native};

/// One thing drawn on a synthetic page (points, origin bottom-left, Letter).
#[derive(Clone, Debug)]
pub enum Mark {
    /// Text at (x, y) in Helvetica of this size.
    Text(f64, f64, f64, String),
    /// A horizontal rule from x0 to x1 at y.
    Rule(f64, f64, f64),
    /// A scribble (a fake signature) in the box x, y, w, h.
    Scribble(f64, f64, f64, f64),
}

fn esc(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '(' | ')' | '\\' => format!("\\{c}"),
            c if c.is_ascii() => c.to_string(),
            _ => "?".into(),
        })
        .collect()
}

/// Body paragraphs as text marks from the top margin down, wrapped at about 88 characters.
pub fn paragraphs(start_y: f64, size: f64, paras: &[&str]) -> Vec<Mark> {
    let mut out = Vec::new();
    let mut y = start_y;
    let width = (88.0 * 11.0 / size) as usize;
    for p in paras {
        let mut line = String::new();
        for w in p.split_whitespace() {
            if line.len() + w.len() + 1 > width {
                out.push(Mark::Text(72.0, y, size, std::mem::take(&mut line)));
                y -= size * 1.45;
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(w);
        }
        if !line.is_empty() {
            out.push(Mark::Text(72.0, y, size, line));
            y -= size * 1.45;
        }
        y -= size * 0.8;
    }
    out
}

/// A vector PDF of Letter pages with the given marks.
pub fn vector_pdf(pages: &[Vec<Mark>]) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font = doc.add_object(
        dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica", "Encoding" => "WinAnsiEncoding"},
    );
    let mut kids = Vec::new();
    for marks in pages {
        let mut c = String::new();
        for m in marks {
            match m {
                Mark::Text(x, y, s, t) => {
                    let _ = writeln!(c, "BT /F1 {s} Tf {x} {y} Td ({}) Tj ET", esc(t));
                }
                Mark::Rule(x0, x1, y) => {
                    let _ = writeln!(c, "0.8 w {x0} {y} m {x1} {y} l S");
                }
                Mark::Scribble(x, y, w, h) => {
                    let _ = write!(c, "1.6 w {x} {} m ", y + h * 0.3);
                    for i in 0..6 {
                        let fx = x + w * f64::from(i) / 6.0;
                        let _ = write!(
                            c,
                            "{} {} {} {} {} {} c ",
                            fx + w * 0.05,
                            y + h,
                            fx + w * 0.12,
                            y,
                            fx + w / 6.0,
                            y + h * if i % 2 == 0 { 0.7 } else { 0.2 }
                        );
                    }
                    c.push_str("S\n");
                }
            }
        }
        let content = doc.add_object(Stream::new(Dictionary::new(), c.into_bytes()));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id, "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Contents" => content, "Resources" => dictionary! {"Font" => dictionary! {"F1" => font}},
        });
        kids.push(Object::Reference(page));
    }
    let count = kids.len() as i64;
    doc.objects.insert(pages_id, Object::Dictionary(dictionary! {"Type" => "Pages", "Kids" => kids, "Count" => count}));
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages_id});
    doc.trailer.set("Root", catalog);
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("save vector pdf");
    out
}

/// How a scan page's image is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    /// Raw 8-bit samples, Flate compressed.
    Flate,
    /// JPEG.
    Dct,
}

/// A PDF of page-filling images, one per raster, Letter-sized pages (`page_pt` overrides the size).
pub fn scan_pdf(rasters: &[Raster], codec: Codec, page_pt: Option<(f64, f64)>) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let mut kids = Vec::new();
    for r in rasters {
        let mut r = r.clone();
        let (w_pt, h_pt) = page_pt.unwrap_or((612.0, 792.0));
        let cs = if r.gray { "DeviceGray" } else { "DeviceRGB" };
        let stream = match codec {
            Codec::Dct => Stream::new(
                dictionary! {"Type" => "XObject", "Subtype" => "Image", "Width" => r.width as i64, "Height" => r.height as i64,
                "BitsPerComponent" => 8, "ColorSpace" => cs, "Filter" => "DCTDecode"},
                r.jpeg(0.92).expect("jpeg"),
            ),
            Codec::Flate => {
                let samples: Vec<u8> = if r.gray {
                    r.pixels.clone()
                } else {
                    r.pixels.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect()
                };
                let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
                z.write_all(&samples).expect("deflate");
                Stream::new(
                    dictionary! {"Type" => "XObject", "Subtype" => "Image", "Width" => r.width as i64, "Height" => r.height as i64,
                    "BitsPerComponent" => 8, "ColorSpace" => cs, "Filter" => "FlateDecode"},
                    z.finish().expect("deflate"),
                )
            }
        };
        let img = doc.add_object(stream);
        let content =
            doc.add_object(Stream::new(Dictionary::new(), format!("q {w_pt} 0 0 {h_pt} 0 0 cm /Im0 Do Q\n").into_bytes()));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), Object::Real(w_pt), Object::Real(h_pt)],
            "Contents" => content, "Resources" => dictionary! {"XObject" => dictionary! {"Im0" => img}},
        });
        kids.push(Object::Reference(page));
    }
    let count = kids.len() as i64;
    doc.objects.insert(pages_id, Object::Dictionary(dictionary! {"Type" => "Pages", "Kids" => kids, "Count" => count}));
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages_id});
    doc.trailer.set("Root", catalog);
    let info = doc.add_object(dictionary! {"Producer" => Object::string_literal("EPSON Scan")});
    doc.trailer.set("Info", info);
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("save scan pdf");
    out
}

/// One landscape page showing a portrait raster turned a quarter counter-clockwise (Flate, raw
/// samples), as a sideways scan would be.
pub fn sideways_scan_pdf(r: &Raster) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    z.write_all(&r.pixels).expect("deflate");
    let img = doc.add_object(Stream::new(
        dictionary! {"Type" => "XObject", "Subtype" => "Image", "Width" => r.width as i64, "Height" => r.height as i64,
        "BitsPerComponent" => 8, "ColorSpace" => "DeviceGray", "Filter" => "FlateDecode"},
        z.finish().expect("deflate"),
    ));
    let content = doc.add_object(Stream::new(Dictionary::new(), b"q 0 612 -792 0 792 0 cm /Im0 Do Q\n".to_vec()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages_id, "MediaBox" => vec![0.into(), 0.into(), 792.into(), 612.into()],
        "Contents" => content, "Resources" => dictionary! {"XObject" => dictionary! {"Im0" => img}},
    });
    doc.objects.insert(pages_id, Object::Dictionary(dictionary! {"Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1}));
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages_id});
    doc.trailer.set("Root", catalog);
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("save");
    out
}

/// Render every page of a vector PDF (written to `tmp`) at `dpi`, gray.
pub fn render_all(vector: &[u8], tmp: &Path, dpi: f64) -> Vec<Raster> {
    std::fs::write(tmp, vector).expect("write vector pdf");
    let pdf = Pdf::open(tmp).expect("open vector pdf");
    (1..=pdf.page_count()).map(|n| pdf.render(n, dpi / 72.0, true).expect("render")).collect()
}

/// The realistic synthetic pages folder, if it exists.
pub fn synth_clean() -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../synth/out-realistic/clean");
    p.is_dir().then_some(p)
}

/// A realistic synthetic page as a gray raster at about 150 dpi.
pub fn synth_page(name: &str) -> Option<Raster> {
    let bytes = std::fs::read(synth_clean()?.join(format!("{name}.png"))).ok()?;
    Some(to_gray(&decode_native(&bytes)?))
}

fn to_gray(r: &Raster) -> Raster {
    if r.gray {
        return r.clone();
    }
    Raster { width: r.width, height: r.height, gray: true, pixels: r.luma() }
}

/// The synthetic trust, contract and stock-purchase documents as text pages.
pub mod docs {
    use super::{Mark, paragraphs};

    const BODY_TRUST: &[&str] = &[
        "ARTICLE ONE. The Settlor hereby transfers to the Trustee the property described in Schedule A, to be held, administered and distributed by the Trustee as provided in this trust agreement. The trust estate shall include all property later added to it.",
        "ARTICLE TWO. During the lifetime of the Settlor, the Trustee shall pay to or apply for the benefit of the Settlor all of the net income of the trust estate, and such sums from principal as the Settlor directs in writing from time to time.",
        "ARTICLE THREE. Upon the death of the Settlor, the successor trustee shall divide the remaining trust estate into equal shares, one for each child of the Settlor then living, and one for the then living issue of a deceased child, per stirpes.",
        "ARTICLE FOUR. The Settlor reserves the right to amend or revoke this trust in whole or in part by a writing delivered to the Trustee. This trust shall be known as the Smith Family Revocable Trust and is governed by the laws of the State of California.",
    ];

    const BODY_CONTRACT: &[&str] = &[
        "This Services Agreement is entered into as of the Effective Date by and between Acme Widgets LLC and Blue River Consulting Inc, hereinafter the parties. WHEREAS the Company wishes to retain the Consultant, the parties hereby agree as follows.",
        "1. Services. The Consultant shall provide the services described in Exhibit A. 2. Term. The term of this Agreement begins on the Effective Date and continues for twelve months unless ended earlier under Section 9 termination.",
        "3. Fees. The Company shall pay the Consultant the fees set out in Exhibit B within thirty days of each invoice. 4. Confidentiality. Each party shall keep the other party's confidential information secret and use it only for this Agreement.",
        "5. Governing Law. This Agreement is governed by the laws of the State of Delaware. 6. Entire Agreement. This Agreement is the entire agreement of the parties and may be signed in counterparts. 7. Notices must be in writing.",
    ];

    const BODY_DEAL: &[&str] = &[
        "This Stock Purchase Agreement is made by and among Nimbus Robotics Inc, a Delaware corporation (the Company), and the purchasers listed on Exhibit A (each a Purchaser). The Company agrees to issue and sell shares of its Series A Preferred Stock.",
        "1. Purchase and Sale. At the Closing the Company shall sell to each Purchaser, and each Purchaser shall buy, the number of shares of Series A Preferred Stock set out opposite its name at a price of 1.2500 per share. 2. The Closing shall take place remotely.",
        "3. Representations of the Company. The authorized capital of the Company consists of common stock and preferred stock; the fully diluted capitalization immediately after the Closing is set out in the capitalization table in Schedule 1.",
        "4. Conditions. The obligations of each Purchaser are subject to the board of directors and stockholders having approved the Restated Certificate of Incorporation, and to the option pool having been increased as set out in Schedule 1.",
    ];

    fn body(src: &[&str], page: usize) -> Vec<Mark> {
        let mut paras: Vec<&str> = Vec::new();
        for i in 0..4 {
            paras.push(src[(page + i) % src.len()]);
        }
        let mut m = paragraphs(720.0, 11.0, &paras);
        m.push(Mark::Text(290.0, 40.0, 9.0, format!("Page {}", page + 1)));
        m
    }

    fn cover(title: &str, sub: &str) -> Vec<Mark> {
        vec![
            Mark::Text(72.0, 520.0, 22.0, title.into()),
            Mark::Text(200.0, 470.0, 14.0, sub.into()),
            Mark::Text(230.0, 440.0, 12.0, "Dated March 3, 2014".into()),
        ]
    }

    fn signature(intro: &str, who: &[(&str, &str)]) -> Vec<Mark> {
        let mut m = paragraphs(720.0, 11.0, &[intro]);
        let mut y = 520.0;
        for (name, title) in who {
            m.push(Mark::Scribble(110.0, y + 4.0, 160.0, 26.0));
            m.push(Mark::Rule(100.0, 330.0, y));
            m.push(Mark::Text(100.0, y - 16.0, 11.0, "By:".into()));
            m.push(Mark::Text(100.0, y - 32.0, 11.0, format!("Name: {name}")));
            m.push(Mark::Text(100.0, y - 48.0, 11.0, format!("Title: {title}")));
            m.push(Mark::Text(360.0, y - 16.0, 11.0, "Date: ____________".into()));
            y -= 140.0;
        }
        m
    }

    fn notary() -> Vec<Mark> {
        let mut m = vec![Mark::Text(160.0, 720.0, 16.0, "CERTIFICATE OF ACKNOWLEDGMENT".into())];
        m.extend(paragraphs(
            680.0,
            11.0,
            &[
                "State of California, County of Santa Clara. On March 3, 2014 before me, a Notary Public, personally appeared John Smith, who proved to me on the basis of satisfactory evidence to be the person whose name is subscribed to the within instrument and acknowledged to me that he executed the same.",
                "WITNESS my hand and official seal. Subscribed and sworn to before me on the date above.",
            ],
        ));
        m.push(Mark::Scribble(110.0, 404.0, 150.0, 24.0));
        m.push(Mark::Rule(100.0, 330.0, 400.0));
        m.push(Mark::Text(100.0, 384.0, 11.0, "Signature of Notary Public".into()));
        m.push(Mark::Text(100.0, 366.0, 11.0, "My commission expires: June 1, 2016".into()));
        m
    }

    /// Twelve pages: cover, ten body pages, a signature page and a notary page (13 in all).
    pub fn trust() -> Vec<Vec<Mark>> {
        let mut v = vec![cover("THE SMITH FAMILY REVOCABLE TRUST", "Trust Agreement")];
        for p in 1..=10 {
            v.push(body(BODY_TRUST, p));
        }
        v.push(signature(
            "IN WITNESS WHEREOF, the Settlor and the Trustee have signed this trust agreement on the date first written above.",
            &[("John Smith", "Settlor and Trustee"), ("Mary Smith", "Successor Trustee")],
        ));
        v.push(notary());
        v
    }

    /// Nine pages: title page, body, signature page.
    pub fn contract() -> Vec<Vec<Mark>> {
        let mut v = vec![cover("SERVICES AGREEMENT", "between Acme Widgets LLC and Blue River Consulting")];
        for p in 1..=7 {
            v.push(body(BODY_CONTRACT, p));
        }
        v.push(signature(
            "IN WITNESS WHEREOF, the parties have executed this Agreement as of the Effective Date.",
            &[("Alice Jones", "Chief Executive Officer"), ("Robert Brown", "President")],
        ));
        v
    }

    /// The cap table schedule of the stock purchase agreement.
    pub fn cap_table() -> Vec<Mark> {
        let mut m = vec![
            Mark::Text(150.0, 730.0, 16.0, "SCHEDULE 1  CAPITALIZATION TABLE".into()),
            Mark::Text(72.0, 690.0, 10.0, "Holder".into()),
            Mark::Text(250.0, 690.0, 10.0, "Common".into()),
            Mark::Text(330.0, 690.0, 10.0, "Series A".into()),
            Mark::Text(420.0, 690.0, 10.0, "Fully Diluted".into()),
            Mark::Text(510.0, 690.0, 10.0, "Percent".into()),
        ];
        let rows = [
            ("Founder One", "4,000,000", "0", "4,000,000", "38.10%"),
            ("Founder Two", "3,000,000", "0", "3,000,000", "28.57%"),
            ("Option Pool", "1,500,000", "0", "1,500,000", "14.29%"),
            ("Seed Fund LP", "0", "1,200,000", "1,200,000", "11.43%"),
            ("Angel Investor", "0", "400,000", "400,000", "3.81%"),
            ("Growth Partners", "0", "300,000", "300,000", "2.86%"),
            ("Employee Grants", "100,000", "0", "100,000", "0.95%"),
            ("Total", "8,600,000", "1,900,000", "10,500,000", "100.00%"),
        ];
        let mut y = 664.0;
        for (h, c, a, fd, pct) in rows {
            m.push(Mark::Text(72.0, y, 10.0, h.into()));
            // Right-aligned numbers (Helvetica digits are 0.556 em wide).
            for (right, s) in [(300.0, c), (390.0, a), (480.0, fd), (560.0, pct)] {
                m.push(Mark::Text(right - s.len() as f64 * 5.56, y, 10.0, s.into()));
            }
            m.push(Mark::Rule(72.0, 560.0, y - 5.0));
            y -= 24.0;
        }
        m.push(Mark::Text(
            72.0,
            y - 20.0,
            10.0,
            "Price per share of Series A Preferred Stock: $1.2500. Pre-money valuation $10,875,000.00.".into(),
        ));
        m
    }

    /// Ten pages: title, body, the cap table schedule, signature page.
    pub fn deal() -> Vec<Vec<Mark>> {
        let mut v = vec![cover("STOCK PURCHASE AGREEMENT", "Series A Preferred Stock of Nimbus Robotics Inc")];
        for p in 1..=6 {
            v.push(body(BODY_DEAL, p));
        }
        v.push(cap_table());
        v.push(body(BODY_DEAL, 8));
        v.push(signature(
            "IN WITNESS WHEREOF, the parties have executed this Stock Purchase Agreement as of the date first written above.",
            &[("Dana White", "Chief Executive Officer, Nimbus Robotics Inc"), ("Seed Fund LP", "General Partner")],
        ));
        v
    }

    /// A two-page letter.
    pub fn letter() -> Vec<Vec<Mark>> {
        let mut m =
            vec![Mark::Text(72.0, 720.0, 11.0, "March 3, 2014".into()), Mark::Text(72.0, 690.0, 11.0, "Dear Mr. Smith,".into())];
        m.extend(paragraphs(
            660.0,
            11.0,
            &[
                "Thank you for your letter of February 20. We are writing to confirm that your request has been received and is being processed by our office. You will hear from us within thirty days.",
                "If you have any questions, please call us at the number above. We appreciate your patience.",
            ],
        ));
        m.push(Mark::Text(72.0, 520.0, 11.0, "Sincerely,".into()));
        m.push(Mark::Scribble(80.0, 480.0, 120.0, 22.0));
        m.push(Mark::Text(72.0, 460.0, 11.0, "Customer Relations".into()));
        vec![m]
    }
}
