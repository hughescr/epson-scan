//! Shared fixtures of the `scand scan` tests: the synthetic page images, a
//! fake text recogniser keyed by image bytes (Apple Vision does not run in
//! the sandbox), fake readers, and a PDF reader.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::reader::{ReadError, Reader};
use crate::vision::{self, Point, Rect, VisionError};

macro_rules! fixture {
    ($dir:literal, $name:literal) => {
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/",
            $dir,
            "/",
            $name
        ))
        .as_slice()
    };
}

/// 900 x 360, three lines of black text on white (the Vision tests' page).
pub(crate) const TEXT_A: &[u8] = fixture!("vision", "upright.jpg");
/// 1275 x 2100, one line of text.
pub(crate) const TEXT_B: &[u8] = fixture!("scan", "text-line.jpg");
/// 1275 x 2100, clean white paper.
pub(crate) const BLANK: &[u8] = fixture!("scan", "blank-white.jpg");
/// 1275 x 2100, a flat grey paper tone.
pub(crate) const BLANK_GREY: &[u8] = fixture!("scan", "blank-grey-paper.jpg");
/// 1275 x 2100, light pencil strokes.
pub(crate) const PENCIL: &[u8] = fixture!("scan", "pencil-marks.jpg");

/// What the fake recogniser reads on [`TEXT_A`] and [`TEXT_B`].
pub(crate) const TEXT_A_LINES: [&str; 3] = [
    "Invoice received from Caf\u{e9} Roma",
    "Total amount due is 42 dollars",
    "Please remit payment within 30 days",
];
pub(crate) const TEXT_B_LINES: [&str; 1] = ["Quarterly statement of account"];

/// The reading check's reader of drawn page pictures in tests
/// ([`crate::pageimage::ReadDrawings`]): it reads every drawing and finds
/// no word on it, so a page with words fails the check and goes on to its
/// recompressed picture, and a page without passes.
pub(crate) fn read_no_words(
    files: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Option<Vec<crate::pageimage::verify::Word>>> {
    files.iter().map(|_| Some(Vec::new())).collect()
}

/// A small count as a coordinate multiplier.
fn f(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(0))
}

fn corners(r: Rect) -> [Point; 4] {
    [
        Point { x: r.x, y: r.y },
        Point {
            x: r.x + r.width,
            y: r.y,
        },
        Point {
            x: r.x + r.width,
            y: r.y + r.height,
        },
        Point {
            x: r.x,
            y: r.y + r.height,
        },
    ]
}

/// A Vision page of `width` x `height` pixels with one line per entry of
/// `lines`, 60 pixels apart, each word 100 pixels wide.
pub(crate) fn vision_page(width: u32, height: u32, lines: &[&str]) -> vision::Page {
    let lines = lines
        .iter()
        .enumerate()
        .map(|(row, text)| {
            let y = 40.0 + 60.0 * f(row);
            let words: Vec<vision::Word> = text
                .split(' ')
                .enumerate()
                .map(|(i, w)| {
                    let bounds = Rect {
                        x: 20.0 + 110.0 * f(i),
                        y,
                        width: 100.0,
                        height: 30.0,
                    };
                    vision::Word {
                        text: w.to_owned(),
                        bounds,
                        corners: corners(bounds),
                    }
                })
                .collect();
            let bounds = Rect {
                x: 20.0,
                y,
                width: 110.0 * f(words.len()) - 10.0,
                height: 30.0,
            };
            vision::Line {
                text: (*text).to_owned(),
                candidates: vec![(*text).to_owned()],
                bounds,
                corners: corners(bounds),
                words,
            }
        })
        .collect();
    vision::Page {
        width,
        height,
        lines,
    }
}

/// What the fake recogniser does with one image.
#[derive(Clone)]
pub(crate) enum Sees {
    /// These lines of text on a page of the image's own size.
    Lines(Vec<String>),
    /// Vision fails on it.
    Fails,
    /// Vision did not answer within its limit, twice.
    TimesOut,
}

/// An image's bytes, its pixel size, and what the recogniser does with it.
type Known = (Vec<u8>, usize, usize, Sees);

/// A hook run at the start of each call with its number (from 1).
type Hook = Box<dyn Fn(usize) + Send + Sync>;

/// A recogniser that looks images up by their bytes and counts every image
/// it is asked about; an image it does not know has no text.
pub(crate) struct FakeVision {
    known: Mutex<Vec<Known>>,
    asked: AtomicUsize,
    batches: AtomicUsize,
    asked_about: Mutex<Vec<Vec<u8>>>,
    /// Set on every call (`None` call number) or on one call: a stop asked
    /// for while Vision reads.
    stop: Option<(Arc<AtomicBool>, Option<usize>)>,
    /// The call (from 1) that answers one page too few.
    short: Option<usize>,
    /// Run at the start of every call.
    hook: Option<Hook>,
}

impl FakeVision {
    pub(crate) fn new() -> Self {
        Self {
            known: Mutex::new(Vec::new()),
            asked: AtomicUsize::new(0),
            batches: AtomicUsize::new(0),
            asked_about: Mutex::new(Vec::new()),
            stop: None,
            short: None,
            hook: None,
        }
    }

    /// The recogniser, setting `stop` whenever it is called.
    pub(crate) fn stopping(self, stop: &Arc<AtomicBool>) -> Self {
        Self {
            stop: Some((Arc::clone(stop), None)),
            ..self
        }
    }

    /// The recogniser, setting `stop` during its call number `call` (from
    /// 1) only.
    pub(crate) fn stopping_on_call(self, stop: &Arc<AtomicBool>, call: usize) -> Self {
        Self {
            stop: Some((Arc::clone(stop), Some(call))),
            ..self
        }
    }

    /// The recogniser, answering one page too few on its call number
    /// `call` (from 1).
    pub(crate) fn short_on_call(self, call: usize) -> Self {
        Self {
            short: Some(call),
            ..self
        }
    }

    /// The recogniser, running `hook` with the call's number (from 1) at the
    /// start of every call.
    pub(crate) fn with_hook(self, hook: impl Fn(usize) + Send + Sync + 'static) -> Self {
        Self {
            hook: Some(Box::new(hook)),
            ..self
        }
    }

    /// The standard cast: [`TEXT_A`] and [`TEXT_B`] have text, everything else
    /// is blank.
    pub(crate) fn standard() -> Self {
        let v = Self::new();
        v.sees(
            TEXT_A,
            900,
            360,
            Sees::Lines(TEXT_A_LINES.map(String::from).to_vec()),
        );
        v.sees(
            TEXT_B,
            1275,
            2100,
            Sees::Lines(TEXT_B_LINES.map(String::from).to_vec()),
        );
        v
    }

    pub(crate) fn sees(&self, image: &[u8], width: usize, height: usize, sees: Sees) {
        self.known
            .lock()
            .unwrap()
            .push((image.to_vec(), width, height, sees));
    }

    /// How many images the recogniser has been asked about.
    pub(crate) fn images_asked(&self) -> usize {
        self.asked.load(Ordering::SeqCst)
    }

    /// How many times it was called.
    pub(crate) fn calls(&self) -> usize {
        self.batches.load(Ordering::SeqCst)
    }

    /// Whether `image` was ever one of the images asked about.
    pub(crate) fn was_asked_about(&self, image: &[u8]) -> bool {
        self.asked_about
            .lock()
            .unwrap()
            .iter()
            .any(|asked| asked == image)
    }

    pub(crate) fn recognize(&self, images: &[Vec<u8>]) -> Vec<Result<vision::Page, VisionError>> {
        let call = self.batches.fetch_add(1, Ordering::SeqCst) + 1;
        self.asked.fetch_add(images.len(), Ordering::SeqCst);
        if let Some(hook) = &self.hook {
            hook(call);
        }
        if let Some((stop, on)) = &self.stop
            && on.is_none_or(|on| on == call)
        {
            stop.store(true, Ordering::SeqCst);
        }
        let known = self.known.lock().unwrap();
        let mut asked_about = self.asked_about.lock().unwrap();
        let mut answers: Vec<Result<vision::Page, VisionError>> = images
            .iter()
            .map(|image| {
                asked_about.push(image.clone());
                let found = known
                    .iter()
                    .find(|(bytes, ..)| bytes == image)
                    .map(|(_, w, h, sees)| (w, h, sees));
                match found {
                    Some((w, h, Sees::Lines(lines))) => {
                        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
                        Ok(vision_page(
                            u32::try_from(*w).unwrap(),
                            u32::try_from(*h).unwrap(),
                            &lines,
                        ))
                    }
                    Some((_, _, Sees::Fails)) => {
                        Err(VisionError::Request("scripted failure".to_owned()))
                    }
                    Some((_, _, Sees::TimesOut)) => Err(VisionError::TimedOut {
                        limit: std::time::Duration::from_secs(162),
                        read: vision::ReadKind::Page,
                    }),
                    None => Ok(vision_page(1275, 2100, &[])),
                }
            })
            .collect();
        if self.short == Some(call) {
            answers.pop();
        }
        answers
    }
}

/// A reader that answers every call with the same text.
pub(crate) struct FakeReader {
    pub(crate) name: &'static str,
    pub(crate) text: &'static str,
}

impl Reader for FakeReader {
    fn name(&self) -> &str {
        self.name
    }

    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(self.text.to_owned())
    }
}

/// A reader that keeps every image it is given and reads no text.
pub(crate) struct CapturingReader {
    pub(crate) seen: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl Reader for CapturingReader {
    fn name(&self) -> &'static str {
        "capture"
    }

    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.seen.lock().unwrap().push(image.to_vec());
        Ok(String::new())
    }
}

/// The text of page `page` (from 1) of a PDF.
pub(crate) fn pdf_page_text(pdf: &[u8], page: u32) -> String {
    let doc = lopdf::Document::load_mem(pdf).expect("a PDF lopdf can read");
    doc.extract_text(&[page]).expect("the page's text")
}

/// An entry of a PDF's information dictionary as text (a text string in
/// `PDFDocEncoding`, taken as Latin-1, or UTF-16BE with a byte order mark).
pub(crate) fn pdf_info(pdf: &[u8], key: &str) -> Option<String> {
    let doc = lopdf::Document::load_mem(pdf).expect("a PDF lopdf can read");
    let id = doc.trailer.get(b"Info").ok()?.as_reference().ok()?;
    let bytes = doc
        .get_dictionary(id)
        .ok()?
        .get(key.as_bytes())
        .ok()?
        .as_str()
        .ok()?
        .to_vec();
    Some(match bytes.strip_prefix(&[0xFE, 0xFF]) {
        Some(rest) => String::from_utf16(
            &rest
                .chunks(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect::<Vec<_>>(),
        )
        .expect("UTF-16"),
        None => bytes.iter().map(|&b| char::from(b)).collect(),
    })
}

/// The number of pages of a PDF.
pub(crate) fn pdf_page_count(pdf: &[u8]) -> usize {
    lopdf::Document::load_mem(pdf)
        .expect("a PDF lopdf can read")
        .get_pages()
        .len()
}

/// Where the hex digits of the trailer's two `/ID` strings are in `pdf`, as
/// the writer emits them (`/ID [<32 hex digits> <32 hex digits>]` in the
/// last trailer, both the same random identifier): the only bytes that
/// differ between two writes of one document. The XMP packet holds no
/// identifier of its own (its `xpacket id` is a fixed constant).
#[track_caller]
fn trailer_ids(pdf: &[u8]) -> [std::ops::Range<usize>; 2] {
    const DIGITS: usize = 32;
    let find_last =
        |hay: &[u8], needle: &[u8]| hay.windows(needle.len()).rposition(|w| w == needle);
    let trailer = find_last(pdf, b"\ntrailer\n").expect("a trailer");
    let open = b"/ID [<";
    let start =
        trailer + find_last(&pdf[trailer..], open).expect("an /ID in the trailer") + open.len();
    let first = start..start + DIGITS;
    let between = b"> <";
    let second = first.end + between.len()..first.end + between.len() + DIGITS;
    assert_eq!(&pdf[first.end..second.start], between, "the /ID's form");
    assert_eq!(&pdf[second.end..second.end + 2], b">]", "the /ID's form");
    for range in [&first, &second] {
        assert!(
            pdf[range.clone()].iter().all(u8::is_ascii_hexdigit),
            "the /ID's digits"
        );
    }
    assert_eq!(pdf[first.clone()], pdf[second.clone()], "two identical ids");
    [first, second]
}

/// Two PDFs are the same document: the same length, the same pages and
/// text, and every byte the same but the digits of the random file
/// identifier in the trailer's `/ID` ([`trailer_ids`]).
#[track_caller]
pub(crate) fn assert_same_pdf(a: &[u8], b: &[u8]) {
    assert_eq!(a.len(), b.len());
    let pages = pdf_page_count(a);
    assert_eq!(pages, pdf_page_count(b));
    for page in 1..=u32::try_from(pages).unwrap() {
        assert_eq!(pdf_page_text(a, page), pdf_page_text(b, page));
    }
    let ids = trailer_ids(a);
    assert_eq!(ids, trailer_ids(b), "the identifiers in the same place");
    let masked = |pdf: &[u8]| {
        let mut pdf = pdf.to_vec();
        for range in ids.clone() {
            pdf[range].fill(b'0');
        }
        pdf
    };
    let (a, b) = (masked(a), masked(b));
    if let Some(at) = a.iter().zip(&b).position(|(x, y)| x != y) {
        panic!(
            "the PDFs differ beyond their random identifier, first at byte {at}: {:?} and {:?}",
            String::from_utf8_lossy(&a[at.saturating_sub(16)..(at + 16).min(a.len())]),
            String::from_utf8_lossy(&b[at.saturating_sub(16)..(at + 16).min(b.len())]),
        );
    }
}

mod same_pdf {
    //! [`assert_same_pdf`] itself: only the identifier may differ.

    use super::{TEXT_B, assert_same_pdf, trailer_ids};
    use crate::pdf::{Page, PdfWriter};

    fn one_page() -> Vec<u8> {
        let mut writer = PdfWriter::new(Vec::new()).unwrap();
        writer
            .add_page(&Page {
                jpeg: TEXT_B,
                dpi: 300.0,
                lines: &[],
            })
            .unwrap();
        writer.finish().unwrap()
    }

    /// `pdf` with every byte of `range` replaced by the next hex digit.
    fn bumped(pdf: &[u8], range: std::ops::Range<usize>) -> Vec<u8> {
        let mut pdf = pdf.to_vec();
        for byte in &mut pdf[range] {
            *byte = if *byte == b'f' { b'0' } else { *byte + 1 };
            if *byte == b':' {
                *byte = b'a';
            }
        }
        pdf
    }

    #[test]
    fn two_documents_that_differ_only_in_their_identifier_are_the_same() {
        let a = one_page();
        let [first, second] = trailer_ids(&a);
        let b = bumped(&bumped(&a, first), second);
        assert_ne!(a, b);
        assert_same_pdf(&a, &b);
    }

    #[test]
    #[should_panic(expected = "differ beyond their random identifier")]
    fn a_changed_media_box_digit_is_a_different_document() {
        let a = one_page();
        let box_at = a
            .windows(b"/MediaBox [".len())
            .position(|w| w == b"/MediaBox [")
            .expect("a media box");
        let digit = box_at
            + a[box_at..]
                .iter()
                .position(|&b| (b'1'..=b'8').contains(&b))
                .unwrap();
        let mut b = a.clone();
        b[digit] += 1;
        assert_same_pdf(&a, &b);
    }

    #[test]
    #[should_panic(expected = "two identical ids")]
    fn an_identifier_changed_in_one_string_only_is_not_the_writer_s() {
        let a = one_page();
        let [first, _] = trailer_ids(&a);
        assert_same_pdf(&a, &bumped(&a, first));
    }
}
