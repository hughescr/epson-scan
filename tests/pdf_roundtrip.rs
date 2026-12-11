//! Round trip: write a PDF with `scand::pdf`, read it back with `lopdf` (an
//! independent PDF parser and font decoder), and check that the text layer
//! says the same lines and words, in the same order, in the same places.
//!
//! `lopdf` decodes each string through the font's `ToUnicode` map, so a pass
//! here shows the font, encoding and `ToUnicode` objects are consistent and
//! readable by a second implementation. The positions are rebuilt from the
//! content stream's `Tf`, `Tz` and `Tm` operands plus the font's own `DW`,
//! `Ascent` and `Descent`, without using the writer's layout code: each run's
//! em box is mapped through the text matrix, and its bottom-left and
//! bottom-right corners (on the line's baseline, before the writer's raise by
//! the descent) are compared with the word's box.
//!
//! What is checked, per line of each page:
//!
//! * one text object per line, in the order the lines were given;
//! * the extracted text is the line's words in order, each pair separated by
//!   exactly one space run (a real space character), nothing else. `lopdf`
//!   joins the runs of a text object and ends the object with `\n`, so the
//!   page text it extracts is every line followed by `\n`;
//! * every run of a line has the line's font size (75% of its text height);
//! * each word starts at its box's left edge and its advance ends at its
//!   box's right edge, both on the line's baseline (which is sloped for the
//!   skewed line; the em box is centred on the text box, so its foot is lifted
//!   by an eighth of the text height), and a space spans exactly the gap
//!   between its neighbours (or the writer's minimum width when the boxes
//!   touch).
//!
//! Tolerance: every compared coordinate is within 0.01 pt (the writer rounds
//! positions to 0.001 pt and the matrix to 1e-6).

use lopdf::{Document, Object, ObjectId};
use scand::pdf::{Baseline, Line, Page, PdfWriter, Word};

const BASELINE: &[u8] = include_bytes!("fixtures/tiny-baseline.jpg");
const GRAY: &[u8] = include_bytes!("fixtures/tiny-gray.jpg");

const TOLERANCE_PT: f64 = 0.01;
/// The writer's least space width, as a fraction of the text height.
const MIN_SPACE_EM: f64 = 0.05;
/// The part of a line's text height that the em box covers, centred.
const BOX_FILL: f64 = 0.75;

fn page_one_lines() -> Vec<Line> {
    // Word boxes differ in height and bottom edge within a line, as OCR
    // boxes do; the fitted baseline and height are what the writer uses.
    let from_boxes = |words: Vec<Word>| Line::from_boxes(words).expect("a usable line");
    vec![
        from_boxes(vec![
            Word::new("Hello", 2.0, 3.0, 14.0, 6.0),
            Word::new("w\u{f6}rld", 18.0, 3.0, 16.0, 6.0),
        ]),
        from_boxes(vec![
            Word::new(
                "\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}",
                2.0,
                12.0,
                18.0,
                6.0,
            ),
            Word::new("\u{65e5}\u{672c}\u{8a9e}", 22.0, 12.0, 12.0, 6.0),
        ]),
        from_boxes(vec![
            Word::new("x\u{1F600}y", 2.0, 20.0, 12.0, 6.0),
            // Touching the previous word, and a taller box than its neighbour.
            Word::new("(a)\\b", 14.0, 20.0, 12.5, 6.25),
            // Overlapping the previous word.
            Word::new("end", 24.0, 20.0, 10.0, 6.0),
        ]),
        // A skewed line given with its own baseline: it rises 2 px over 36.
        Line::new(
            vec![
                Word::new("rises", 2.0, 24.0, 18.0, 5.0),
                Word::new("up", 24.0, 24.0, 14.0, 5.0),
            ],
            Baseline {
                start: (2.0, 29.0),
                end: (38.0, 27.0),
            },
            5.0,
        ),
    ]
}

fn page_two_lines() -> Vec<Line> {
    let from_boxes = |words: Vec<Word>| Line::from_boxes(words).expect("a usable line");
    vec![
        from_boxes(vec![
            Word::new("Page", 1.0, 1.0, 8.0, 4.0),
            Word::new("two", 10.0, 1.0, 6.0, 4.0),
        ]),
        from_boxes(vec![Word::new(
            "\u{645}\u{631}\u{62d}\u{628}\u{627}",
            1.0,
            8.0,
            10.0,
            5.0,
        )]),
    ]
}

fn build() -> Vec<u8> {
    let (one, two) = (page_one_lines(), page_two_lines());
    let mut w = PdfWriter::new(Vec::new()).unwrap();
    w.add_page(&Page {
        jpeg: BASELINE,
        dpi: 72.0,
        lines: &one,
    })
    .unwrap();
    w.add_page(&Page {
        jpeg: GRAY,
        dpi: 36.0,
        lines: &two,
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

/// One run (a word or a space) read back from the content stream.
struct Run {
    text: String,
    size: f64,
    /// Bottom-left and bottom-right of the em-box's baseline edge, in
    /// points, from the text matrix and the font's metrics.
    bottom_left: (f64, f64),
    bottom_right: (f64, f64),
}

/// The runs of each text object (one per line), in order.
fn read_lines(doc: &Document, page_id: ObjectId) -> Vec<Vec<Run>> {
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
    let descent = dict_number(doc, descriptor, b"Descent");

    let content = doc.get_and_decode_page_content(page_id).unwrap();
    let (mut size, mut tz, mut tm) = (0.0, 100.0, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let mut mode = 0.0;
    let mut in_text = false;
    let mut lines: Vec<Vec<Run>> = Vec::new();
    for op in &content.operations {
        match op.operator.as_str() {
            "BT" => {
                in_text = true;
                lines.push(Vec::new());
            }
            "ET" => in_text = false,
            "Tr" => mode = number(&op.operands[0]),
            "Tf" => size = number(&op.operands[1]),
            "Tz" => tz = number(&op.operands[0]),
            "Tm" => {
                for (i, o) in op.operands.iter().enumerate() {
                    tm[i] = number(o);
                }
            }
            "Tj" => {
                assert!(in_text, "text is shown inside a text object");
                assert!((mode - 3.0).abs() < 1e-9, "text must be invisible (Tr 3)");
                let Object::String(bytes, _) = &op.operands[0] else {
                    panic!("Tj operand is not a string");
                };
                let text = Document::decode_text(&encoding, bytes).unwrap();
                let codes = f64::from(u32::try_from(bytes.len() / 2).unwrap());
                let width = codes * dw / 1000.0 * size * tz / 100.0;
                // The text x axis is (a, b), the y axis (c, d). The
                // baseline edge of the em box runs from the point at depth
                // `descent` below the text origin along the x axis.
                let (a, b, c, d) = (tm[0], tm[1], tm[2], tm[3]);
                let drop = descent / 1000.0 * size;
                let bottom_left = (tm[4] + c * drop, tm[5] + d * drop);
                lines.last_mut().expect("inside BT").push(Run {
                    text,
                    size,
                    bottom_left,
                    bottom_right: (bottom_left.0 + a * width, bottom_left.1 + b * width),
                });
            }
            _ => {}
        }
    }
    lines
}

fn media_height(doc: &Document, page_id: ObjectId) -> f64 {
    let page = doc.get_object(page_id).unwrap().as_dict().unwrap();
    let media_box = page.get(b"MediaBox").unwrap().as_array().unwrap();
    number(&media_box[3])
}

/// Compare every run of one page with the lines that were written, and return
/// the largest coordinate difference in points.
fn check_page(doc: &Document, page_no: u32, lines: &[Line], dpi: f64) -> f64 {
    let page_id = doc.get_pages()[&page_no];
    let read = read_lines(doc, page_id);
    assert_eq!(read.len(), lines.len(), "page {page_no}: line count");
    let page_height = media_height(doc, page_id);
    let s = 72.0 / dpi;
    let mut worst: f64 = 0.0;
    let mut note = |got: f64, want: f64| worst = worst.max((got - want).abs());

    for (n, (runs, line)) in read.iter().zip(lines).enumerate() {
        let who = format!("page {page_no} line {n}");
        // Words and single spaces alternate, starting and ending with a word.
        assert_eq!(runs.len(), 2 * line.words.len() - 1, "{who}: run count");
        let (b0, b1) = (line.baseline.start, line.baseline.end);
        let slope = (b1.1 - b0.1) / (b1.0 - b0.0);
        // The foot of the text box at pixel column x: the baseline's point,
        // as PDF points, lifted along the line's normal (slope, 1) / |.| by
        // half the height the em box leaves unused.
        let lift = (1.0 - BOX_FILL) / 2.0 * line.height * s;
        let norm = slope.hypot(1.0);
        let foot = |x: f64| {
            let y = page_height - (b0.1 + (x - b0.0) * slope) * s;
            (x * s + lift * slope / norm, y + lift / norm)
        };
        for (i, run) in runs.iter().enumerate() {
            note(run.size, BOX_FILL * line.height * s);
            let (from, to) = if i % 2 == 1 {
                assert_eq!(run.text, " ", "{who}: run {i} is a space");
                let prev = &line.words[i / 2];
                let next = &line.words[i / 2 + 1];
                let (from, to) = (prev.x + prev.width, next.x);
                (from, to.max(from + MIN_SPACE_EM * line.height))
            } else {
                let word = &line.words[i / 2];
                assert_eq!(run.text, word.text, "{who}: word text/order");
                (word.x, word.x + word.width)
            };
            let (want_left, want_right) = (foot(from), foot(to));
            note(run.bottom_left.0, want_left.0);
            note(run.bottom_left.1, want_left.1);
            note(run.bottom_right.0, want_right.0);
            note(run.bottom_right.1, want_right.1);
        }
    }
    worst
}

#[test]
fn text_layer_round_trips_through_an_independent_reader() {
    let pdf = build();
    let doc = Document::load_mem(&pdf).unwrap();
    assert_eq!(doc.get_pages().len(), 2);

    let first = check_page(&doc, 1, &page_one_lines(), 72.0);
    let second = check_page(&doc, 2, &page_two_lines(), 36.0);
    let worst = first.max(second);
    eprintln!("maximum position error: {worst:.6} pt over both pages");
    assert!(worst <= TOLERANCE_PT, "max error {worst} pt");
}

#[test]
fn lopdf_text_extraction_returns_each_pages_lines_with_single_spaced_words() {
    let pdf = build();
    let doc = Document::load_mem(&pdf).unwrap();
    for (page_no, lines) in [(1, page_one_lines()), (2, page_two_lines())] {
        // lopdf glues the runs of one text object together and ends each
        // text object (one per line) with a newline.
        let want: String = lines
            .iter()
            .map(|l| {
                let words: Vec<&str> = l.words.iter().map(|w| w.text.as_str()).collect();
                words.join(" ") + "\n"
            })
            .collect();
        assert_eq!(
            doc.extract_text(&[page_no]).unwrap(),
            want,
            "page {page_no}"
        );
    }
}

#[test]
fn an_added_word_is_its_own_marked_content_inside_the_line_and_reads_back_in_place() {
    // A line of Vision's words with one added word between them, and a line
    // of only an added word.
    let mut added = Word::new("quill", 18.0, 3.0, 14.0, 6.0);
    added.added = Some(4);
    let mut alone = Word::new("fern", 2.0, 14.0, 12.0, 6.0);
    alone.added = Some(7);
    let lines = vec![
        Line::from_boxes(vec![
            Word::new("Hello", 2.0, 3.0, 14.0, 6.0),
            added,
            Word::new("there", 34.0, 3.0, 4.0, 6.0),
        ])
        .expect("a usable line"),
        Line::from_boxes(vec![alone]).expect("a usable line"),
    ];
    let mut w = PdfWriter::new(Vec::new()).unwrap();
    let report = w
        .add_page(&Page {
            jpeg: BASELINE,
            dpi: 72.0,
            lines: &lines,
        })
        .unwrap();
    let pdf = w.finish().unwrap();
    assert_eq!((report.words_written, report.added_written), (4, 2));

    let doc = Document::load_mem(&pdf).unwrap();
    let page_id = doc.get_pages()[&1];
    // Positions and text as for any word.
    let worst = check_page(&doc, 1, &lines, 72.0);
    assert!(worst <= TOLERANCE_PT, "max error {worst} pt");
    assert_eq!(doc.extract_text(&[1]).unwrap(), "Hello quill there\nfern\n");
    // Each added word, and nothing else, is in a `/ScandAdded` marked
    // content sequence with its id, opened and closed inside its line's
    // text object.
    let content = doc.get_and_decode_page_content(page_id).unwrap();
    let (mut in_text, mut marked, mut ids, mut shown_marked) =
        (false, false, Vec::new(), Vec::new());
    let encoding = doc
        .get_page_fonts(page_id)
        .unwrap()
        .get(b"F0".as_slice())
        .unwrap()
        .get_font_encoding(&doc)
        .unwrap();
    for op in &content.operations {
        match op.operator.as_str() {
            "BT" => in_text = true,
            "ET" => {
                assert!(!marked, "marked content closed before ET");
                in_text = false;
            }
            "BDC" => {
                assert!(in_text && !marked, "BDC inside a text object, not nested");
                assert_eq!(op.operands[0], Object::Name(b"ScandAdded".to_vec()));
                let props = op.operands[1].as_dict().unwrap();
                ids.push(props.get(b"Id").unwrap().as_i64().unwrap());
                shown_marked.push(String::new());
                marked = true;
            }
            "EMC" => {
                assert!(in_text && marked, "EMC closes the open BDC");
                marked = false;
            }
            "Tj" if marked => {
                let Object::String(bytes, _) = &op.operands[0] else {
                    panic!("Tj operand is not a string");
                };
                let text = Document::decode_text(&encoding, bytes).unwrap();
                shown_marked.last_mut().unwrap().push_str(&text);
            }
            _ => {}
        }
    }
    assert_eq!(ids, [4, 7]);
    // The space before an added word is in its mark.
    assert_eq!(shown_marked, [" quill", "fern"]);
}

/// The page's text with every `/ScandAdded` marked content taken out of its
/// content stream.
fn text_without_added(pdf: &[u8]) -> String {
    let mut doc = Document::load_mem(pdf).unwrap();
    let page_id = doc.get_pages()[&1];
    let mut content = doc.get_and_decode_page_content(page_id).unwrap();
    let mut marked = false;
    content.operations.retain(|op| match op.operator.as_str() {
        "BDC" => {
            marked = true;
            false
        }
        "EMC" => {
            marked = false;
            false
        }
        _ => !marked,
    });
    doc.change_page_content(page_id, content.encode().unwrap())
        .unwrap();
    doc.extract_text(&[1]).unwrap()
}

fn pdf_of(lines: &[Line]) -> Vec<u8> {
    let mut w = PdfWriter::new(Vec::new()).unwrap();
    w.add_page(&Page {
        jpeg: BASELINE,
        dpi: 72.0,
        lines,
    })
    .unwrap();
    w.finish().unwrap()
}

#[test]
fn with_the_added_words_taken_out_the_text_is_the_text_without_them() {
    let word = |text: &str, x: f64, added: Option<u32>| {
        let mut w = Word::new(text, x, 3.0, 8.0, 6.0);
        w.added = added;
        w
    };
    let base = [("Hello", 10.0), ("there", 30.0), ("world", 50.0)];
    let without: Vec<Line> =
        vec![Line::from_boxes(base.iter().map(|&(t, x)| word(t, x, None)).collect()).unwrap()];
    // Added words first, between, last, two in a row, and a line of them.
    let mut with_words: Vec<Word> = vec![word("lead", 0.5, Some(0)), word("two", 1.0, Some(1))];
    with_words.push(word("Hello", 10.0, None));
    with_words.push(word("mid", 20.0, Some(2)));
    with_words.push(word("there", 30.0, None));
    with_words.push(word("world", 50.0, None));
    with_words.push(word("tail", 60.0, Some(3)));
    let with = vec![
        Line::new(with_words, without[0].baseline, without[0].height),
        Line::from_boxes(vec![word("alone", 10.0, Some(4))]).unwrap(),
    ];
    let off = pdf_of(&without);
    let on = pdf_of(&with);
    let off_text = Document::load_mem(&off)
        .unwrap()
        .extract_text(&[1])
        .unwrap();
    assert_eq!(off_text, "Hello there world\n");
    assert_eq!(
        Document::load_mem(&on).unwrap().extract_text(&[1]).unwrap(),
        "lead two Hello mid there world tail\nalone\n"
    );
    // The second line was only added words: its text object is empty.
    assert_eq!(text_without_added(&on), format!("{off_text}\n"));
}

#[test]
fn a_tagged_page_is_drawn_as_shown_with_its_text_layer_in_the_shown_frame() {
    use scand::orient::{Orientation, exif};
    // The untagged page's size in points (72 dpi: one point a pixel).
    let plain = {
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_page(&Page {
            jpeg: BASELINE,
            dpi: 72.0,
            lines: &[],
        })
        .unwrap();
        let doc = Document::load_mem(&w.finish().unwrap()).unwrap();
        let page = doc
            .get_object(doc.get_pages()[&1])
            .unwrap()
            .as_dict()
            .unwrap();
        let media_box = page.get(b"MediaBox").unwrap().as_array().unwrap();
        (number(&media_box[2]), number(&media_box[3]))
    };
    for o in Orientation::ALL {
        let jpeg = exif::retag(BASELINE, o).unwrap();
        let lines = page_one_lines();
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_page(&Page {
            jpeg: &jpeg,
            dpi: 72.0,
            lines: &lines,
        })
        .unwrap();
        let doc = Document::load_mem(&w.finish().unwrap()).unwrap();
        let page_id = doc.get_pages()[&1];
        let page = doc.get_object(page_id).unwrap().as_dict().unwrap();
        let media_box: Vec<f64> = page
            .get(b"MediaBox")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        let shown = if o.swaps_axes() {
            (plain.1, plain.0)
        } else {
            plain
        };
        assert_eq!(media_box, [0.0, 0.0, shown.0, shown.1], "tag {o}");
        // The image is drawn by the one `cm` before `Do`.
        let content = doc.get_and_decode_page_content(page_id).unwrap();
        let at = content
            .operations
            .iter()
            .position(|op| op.operator == "Do")
            .unwrap();
        let cm = &content.operations[at - 1];
        assert_eq!(cm.operator, "cm");
        let got: Vec<f64> = cm.operands.iter().map(number).collect();
        let want = o.pdf_matrix(shown.0, shown.1);
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-3, "tag {o}: cm {got:?}, want {want:?}");
        }
        // The text layer is placed in the shown page's frame, as for an
        // untagged page of that size.
        let worst = check_page(&doc, 1, &lines, 72.0);
        assert!(worst <= TOLERANCE_PT, "tag {o}: max error {worst} pt");
        let images = doc.get_page_images(page_id).unwrap();
        assert_eq!(images[0].content, jpeg.as_slice(), "tag {o}: image bytes");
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

/// A layered page ([`scand::pageimage::Layers`]) on the 40 x 30 fixture
/// size: the grey fixture as background (two page pixels a pixel) and as a
/// picture (a page's images are all grey or all colour), an ink bar.
fn layered_build() -> Vec<u8> {
    use scand::pageimage::{Codec, Image, Ink, Layers, Mask, Picture, g4, raster::Bitmap};
    let jpeg = |bytes: &[u8], width, height, grey| Image {
        bytes: bytes.to_vec(),
        width,
        height,
        grey,
        codec: Codec::Jpeg,
    };
    let mut bits = Bitmap::new(40, 30);
    bits.set_run(4, 2, 30);
    let layers = Layers {
        width: 40,
        height: 30,
        background: jpeg(GRAY, 24, 16, true),
        background_scale: 2,
        pictures: vec![Picture {
            x: 0,
            y: 0,
            image: jpeg(GRAY, 24, 16, true),
        }],
        inks: vec![Ink {
            colour: [200, 30, 40],
            mask: Mask::Stencil {
                g4: g4::encode(&bits),
            },
        }],
        bitonal: false,
    };
    let mut w = PdfWriter::new(Vec::new()).unwrap();
    w.add_layered_page(&layers, 72.0, &page_one_lines())
        .unwrap();
    w.finish().unwrap()
}

#[test]
fn a_layered_page_reads_back_with_its_layers_and_the_same_text_layer() {
    let pdf = layered_build();
    let doc = Document::load_mem(&pdf).unwrap();
    let worst = check_page(&doc, 1, &page_one_lines(), 72.0);
    assert!(worst <= TOLERANCE_PT, "max error {worst} pt");
    let page_id = doc.get_pages()[&1];
    // Background, picture and the ink's stencil mask.
    let resources = doc.get_page_resources(page_id).unwrap();
    let x_objects = resources
        .0
        .unwrap()
        .get(b"XObject")
        .unwrap()
        .as_dict()
        .unwrap();
    let names: Vec<&[u8]> = x_objects.iter().map(|(k, _)| k.as_slice()).collect();
    assert_eq!(names, [&b"Bg"[..], b"P0", b"I0"]);
    let mask_id = x_objects.get(b"I0").unwrap().as_reference().unwrap();
    let mask = doc.get_object(mask_id).unwrap().as_stream().unwrap();
    assert!(mask.dict.get(b"ImageMask").unwrap().as_bool().unwrap());
    assert_eq!(
        mask.dict.get(b"Filter").unwrap().as_name().unwrap(),
        b"CCITTFaxDecode"
    );
    let bits = scand::pageimage::g4::decode(&mask.content, 40, 30).unwrap();
    assert_eq!(bits.count(), 28);
    assert_eq!(doc.extract_text(&[1]).unwrap(), lopdf_text_of_plain());
}

/// lopdf's text of the first page of [`build`], for comparison.
fn lopdf_text_of_plain() -> String {
    let doc = Document::load_mem(&build()).unwrap();
    doc.extract_text(&[1]).unwrap()
}
