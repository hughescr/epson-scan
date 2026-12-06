//! Round trip: write a PDF with `scand::pdf`, read it back with `lopdf` (an
//! independent PDF parser and font decoder), and check that the text layer
//! says the same words, in the same order, in the same places.
//!
//! `lopdf` decodes each string through the font's `ToUnicode` map, so a pass
//! here shows the font, encoding and `ToUnicode` objects are consistent and
//! readable by a second implementation. The positions are rebuilt from the
//! content stream's `Tf`, `Tz` and `Tm` operands plus the font's own
//! `DW`, `Ascent` and `Descent`, without using the writer's layout code.
//!
//! Tolerance: every edge of every word's rebuilt box is within 0.01 pt of the
//! requested box (the writer rounds to 0.001 pt).

use lopdf::{Document, Object, ObjectId};
use scand::pdf::{Page, PdfWriter, Word};

const BASELINE: &[u8] = include_bytes!("fixtures/tiny-baseline.jpg");
const GRAY: &[u8] = include_bytes!("fixtures/tiny-gray.jpg");

const TOLERANCE_PT: f64 = 0.01;

fn page_one_words() -> Vec<Word> {
    vec![
        Word::new("Hello", 2.0, 3.0, 14.0, 6.0),
        Word::new("w\u{f6}rld", 18.0, 3.0, 16.0, 6.0),
        Word::new(
            "\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}",
            2.0,
            12.0,
            18.0,
            6.0,
        ),
        Word::new("\u{65e5}\u{672c}\u{8a9e}", 22.0, 12.0, 12.0, 6.0),
        Word::new("x\u{1F600}y", 2.0, 21.0, 12.0, 6.0),
        Word::new("(a)\\b", 16.0, 21.0, 12.5, 6.25),
    ]
}

fn page_two_words() -> Vec<Word> {
    vec![
        Word::new("Page", 1.0, 1.0, 8.0, 4.0),
        Word::new("two", 10.0, 1.0, 6.0, 4.0),
        Word::new("\u{645}\u{631}\u{62d}\u{628}\u{627}", 1.0, 8.0, 10.0, 5.0),
    ]
}

fn build() -> Vec<u8> {
    let (one, two) = (page_one_words(), page_two_words());
    let mut w = PdfWriter::new(Vec::new()).unwrap();
    w.add_page(&Page {
        jpeg: BASELINE,
        dpi: 72.0,
        words: &one,
    })
    .unwrap();
    w.add_page(&Page {
        jpeg: GRAY,
        dpi: 36.0,
        words: &two,
    })
    .unwrap();
    w.finish().unwrap()
}

fn number(o: &Object) -> f64 {
    match o {
        Object::Integer(i) => f64::from(i32::try_from(*i).expect("small integer")),
        Object::Real(r) => *r,
        other => panic!("not a number: {other:?}"),
    }
}

fn dict_number(doc: &Document, dict: &lopdf::Dictionary, key: &[u8]) -> f64 {
    number(doc.dereference(dict.get(key).unwrap()).unwrap().1)
}

/// One run read back from the content stream.
struct Run {
    text: String,
    /// (left, bottom, right, top) in points, from the font's metrics.
    rect: (f64, f64, f64, f64),
}

fn read_runs(doc: &Document, page_id: ObjectId) -> Vec<Run> {
    let fonts = doc.get_page_fonts(page_id).unwrap();
    let font = fonts.get(b"F0".as_slice()).expect("font F0");
    let encoding = font.get_font_encoding(doc).unwrap();
    // CIDFont default width and descriptor metrics, from the PDF itself.
    let descendants = doc
        .dereference(font.get(b"DescendantFonts").unwrap())
        .unwrap()
        .1
        .as_array()
        .unwrap();
    let cid_font = doc
        .dereference(&descendants[0])
        .unwrap()
        .1
        .as_dict()
        .unwrap();
    let dw = dict_number(doc, cid_font, b"DW");
    let descriptor = doc
        .dereference(cid_font.get(b"FontDescriptor").unwrap())
        .unwrap()
        .1
        .as_dict()
        .unwrap();
    let ascent = dict_number(doc, descriptor, b"Ascent");
    let descent = dict_number(doc, descriptor, b"Descent");

    let content = doc.get_and_decode_page_content(page_id).unwrap();
    let (mut size, mut tz, mut tm) = (0.0, 100.0, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let mut mode = 0.0;
    let mut runs = Vec::new();
    for op in &content.operations {
        match op.operator.as_str() {
            "Tr" => mode = number(&op.operands[0]),
            "Tf" => size = number(&op.operands[1]),
            "Tz" => tz = number(&op.operands[0]),
            "Tm" => {
                for (i, o) in op.operands.iter().enumerate() {
                    tm[i] = number(o);
                }
            }
            "Tj" => {
                assert!((mode - 3.0).abs() < 1e-9, "text must be invisible (Tr 3)");
                let Object::String(bytes, _) = &op.operands[0] else {
                    panic!("Tj operand is not a string");
                };
                let text = Document::decode_text(&encoding, bytes).unwrap();
                let codes = f64::from(u32::try_from(bytes.len() / 2).unwrap());
                let width = codes * dw / 1000.0 * size * tz / 100.0;
                let identity = [1.0, 0.0, 0.0, 1.0];
                assert!(
                    tm[..4]
                        .iter()
                        .zip(identity)
                        .all(|(got, want)| (got - want).abs() < 1e-9),
                    "word runs use an unrotated, unskewed text matrix"
                );
                runs.push(Run {
                    text,
                    rect: (
                        tm[4],
                        tm[5] + descent / 1000.0 * size,
                        tm[4] + width,
                        tm[5] + ascent / 1000.0 * size,
                    ),
                });
            }
            _ => {}
        }
    }
    runs
}

fn media_height(doc: &Document, page_id: ObjectId) -> f64 {
    let page = doc.get_object(page_id).unwrap().as_dict().unwrap();
    let media_box = page.get(b"MediaBox").unwrap().as_array().unwrap();
    number(&media_box[3])
}

fn check_page(doc: &Document, page_no: u32, words: &[Word], dpi: f64) -> f64 {
    let page_id = doc.get_pages()[&page_no];
    let runs = read_runs(doc, page_id);
    assert_eq!(runs.len(), words.len(), "page {page_no}: word count");
    let height = media_height(doc, page_id);
    let s = 72.0 / dpi;
    let mut worst: f64 = 0.0;
    for (run, word) in runs.iter().zip(words) {
        assert_eq!(run.text, word.text, "page {page_no}: word text/order");
        let want = (
            word.x * s,
            height - (word.y + word.height) * s,
            (word.x + word.width) * s,
            height - word.y * s,
        );
        for (got, want) in [
            (run.rect.0, want.0),
            (run.rect.1, want.1),
            (run.rect.2, want.2),
            (run.rect.3, want.3),
        ] {
            worst = worst.max((got - want).abs());
        }
    }
    worst
}

#[test]
fn text_layer_round_trips_through_an_independent_reader() {
    let pdf = build();
    let doc = Document::load_mem(&pdf).unwrap();
    assert_eq!(doc.get_pages().len(), 2);

    let first = check_page(&doc, 1, &page_one_words(), 72.0);
    let second = check_page(&doc, 2, &page_two_words(), 36.0);
    let worst = first.max(second);
    eprintln!("maximum position error: {worst:.6} pt over both pages");
    assert!(worst <= TOLERANCE_PT, "max error {worst} pt");
}

#[test]
fn lopdf_text_extraction_returns_each_pages_words_in_order() {
    let pdf = build();
    let doc = Document::load_mem(&pdf).unwrap();
    for (page_no, words) in [(1, page_one_words()), (2, page_two_words())] {
        // lopdf glues the runs of one text object together and ends it with
        // a newline.
        let want: String = words.iter().map(|w| w.text.as_str()).collect::<String>() + "\n";
        assert_eq!(
            doc.extract_text(&[page_no]).unwrap(),
            want,
            "page {page_no}"
        );
    }
}

#[test]
fn each_page_embeds_its_jpeg_untouched() {
    let pdf = build();
    let doc = Document::load_mem(&pdf).unwrap();
    for (page_no, jpeg) in [(1, BASELINE), (2, GRAY)] {
        let page_id = doc.get_pages()[&page_no];
        let images = doc.get_page_images(page_id).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].content, jpeg, "page {page_no} image bytes");
    }
}
