//! Tiny PDFs built in memory for the tests.

use lopdf::{Dictionary, Document, Object, Stream, dictionary};

#[derive(Clone)]
pub struct Img {
    pub w: i64,
    pub h: i64,
    pub bpc: i64,
    pub cs: &'static str,
    pub filter: &'static str,
}

impl Img {
    /// A 300 dpi US Letter bilevel CCITT scan.
    pub fn letter_300_bilevel() -> Img {
        Img { w: 2550, h: 3300, bpc: 1, cs: "DeviceGray", filter: "CCITTFaxDecode" }
    }
}

#[derive(Clone)]
pub struct Spec {
    pub content: String,
    pub image: Option<Img>,
    /// Draw the image through a Form `XObject` instead of directly.
    pub via_form: bool,
    pub media_box: [i64; 4],
}

impl Spec {
    pub fn new(content: &str) -> Spec {
        Spec { content: content.into(), image: None, via_form: false, media_box: [0, 0, 612, 792] }
    }

    pub fn with_image(mut self, img: Img) -> Spec {
        self.image = Some(img);
        self
    }
}

pub const DRAW_FULL_PAGE: &str = "q 612 0 0 792 0 0 cm /Im0 Do Q\n";

pub fn build(pages: &[Spec], creator: Option<&str>, producer: Option<&str>) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"});
    let mut kids = Vec::new();
    for spec in pages {
        let mut xobjects = Dictionary::new();
        if let Some(img) = &spec.image {
            let image = Stream::new(
                dictionary! {
                    "Type" => "XObject", "Subtype" => "Image", "Width" => img.w, "Height" => img.h,
                    "BitsPerComponent" => img.bpc, "ColorSpace" => img.cs, "Filter" => img.filter,
                },
                vec![0u8; 16],
            );
            let image_id = doc.add_object(image);
            if spec.via_form {
                let mut res = Dictionary::new();
                res.set("XObject", dictionary! {"Im0" => image_id});
                let form = Stream::new(
                    dictionary! {
                        "Type" => "XObject", "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
                        "Resources" => res,
                    },
                    b"/Im0 Do".to_vec(),
                );
                let form_id = doc.add_object(form);
                xobjects.set("Im0", form_id);
            } else {
                xobjects.set("Im0", image_id);
            }
        }
        let content_id = doc.add_object(Stream::new(Dictionary::new(), spec.content.clone().into_bytes()));
        let mb: Vec<Object> = spec.media_box.iter().map(|v| Object::Integer(*v)).collect();
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id, "MediaBox" => mb, "Contents" => content_id,
            "Resources" => dictionary! {"Font" => dictionary!{"F1" => font_id}, "XObject" => xobjects},
        });
        kids.push(Object::Reference(page_id));
    }
    let count = kids.len() as i64;
    doc.objects.insert(pages_id, Object::Dictionary(dictionary! {"Type" => "Pages", "Kids" => kids, "Count" => count}));
    let catalog_id = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages_id});
    doc.trailer.set("Root", catalog_id);
    let mut info = Dictionary::new();
    if let Some(c) = creator {
        info.set("Creator", Object::string_literal(c));
    }
    if let Some(p) = producer {
        info.set("Producer", Object::string_literal(p));
    }
    if !info.is_empty() {
        let info_id = doc.add_object(info);
        doc.trailer.set("Info", info_id);
    }
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("save test pdf");
    out
}

/// A PDF whose trailer declares encryption with values that no password opens.
pub fn encrypted() -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let page_id = doc.add_object(
        dictionary! {"Type" => "Page", "Parent" => pages_id, "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()]},
    );
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {"Type" => "Pages", "Kids" => vec![Object::Reference(page_id)], "Count" => 1}),
    );
    let catalog_id = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages_id});
    doc.trailer.set("Root", catalog_id);
    let enc = doc.add_object(dictionary! {
        "Filter" => "Standard", "V" => 1, "R" => 2, "P" => -4,
        "O" => Object::string_literal(vec![7u8; 32]), "U" => Object::string_literal(vec![9u8; 32]),
    });
    doc.trailer.set("Encrypt", enc);
    doc.trailer.set("ID", vec![Object::string_literal(vec![1u8; 16]), Object::string_literal(vec![1u8; 16])]);
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("save test pdf");
    out
}
