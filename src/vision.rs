//! Apple Vision text recognition for one scanned page side.
//!
//! [`TextRecognizer`] takes the encoded bytes of one page side (JPEG in
//! production, PNG also works) and returns a [`Page`]: the pixel size of the
//! image and the recognized lines in Vision's order, each with its text, its
//! alternative readings, its box and corner points, and its words with their
//! own boxes and corner points. All coordinates are pixels with the origin at
//! the image's top-left, `f64`, and are not rounded (see [`Rect`]).
//!
//! Vision is reached through the `objc2` crates. The image goes to Vision as
//! bytes (`VNImageRequestHandler initWithData:`), not through a decoded
//! `CGImage`. The pixel size comes from `ImageIO`, which reads a JPEG header
//! without decoding the pixels.
//!
//! # Using it
//!
//! A recognizer is created once and reused for every page on one thread: it
//! holds a Vision request object that is overwritten by each call. It is not
//! `Send`, so the type system enforces the single thread. [`recognize`]
//! copies everything out of Vision before it returns, so a [`Page`] never
//! refers to Vision state and may be kept, sent to other threads, or dropped
//! at will; a call must finish before the next one starts (it takes
//! `&mut self`). Each call drains its own autorelease pool.
//!
//! For several pages, [`recognize_pages`] runs a small fixed number of worker
//! threads (default [`DEFAULT_WORKERS`]); each worker owns its own recognizer
//! and returns results in input order. Measured throughput is about 4 to 5
//! pages per second at best, so nothing more elaborate is built.
//!
//! [`TextRecognizer::new`] first runs the process's Vision self-check
//! ([`health`]): Apple compiles its model once per executable name, some
//! compiles come out damaged and silently drop lines, and a recognizer is
//! refused ([`VisionError::ModelDamaged`]) while the check fails. The first
//! call from an executable with a new name includes that compile (30 to 120
//! seconds); later runs of the same executable are fast.
//!
//! Vision's confidence is not exposed: it was measured to be always 1.0 at the
//! accurate level, which is the only level used.
//!
//! macOS only.
//!
//! [`recognize`]: TextRecognizer::recognize

pub mod cache;
pub mod doctor;
mod geometry;
pub mod health;
mod objc;

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::AnyObject;
use objc2_foundation::{NSArray, NSData, NSDictionary, NSString};
use objc2_vision::{
    VNImageRequestHandler, VNRecognizeTextRequest, VNRequest, VNRequestTextRecognitionLevel,
};

use geometry::{NormPoint, NormRect, point_to_pixels, rect_to_pixels, word_spans};
pub use geometry::{Point, Rect};

/// Default number of candidate strings kept per line.
pub const DEFAULT_CANDIDATES: usize = 3;

/// Default number of worker threads for [`recognize_pages`].
pub const DEFAULT_WORKERS: usize = 2;

/// Vision accepts between 1 and 10 candidates per observation.
const MAX_CANDIDATES: usize = 10;

/// Recognition settings. The recognition level is always accurate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Language tags in priority order, such as `en-US`. If empty, Vision's
    /// own default list is used. Default: `["en-US"]`.
    pub languages: Vec<String>,
    /// Whether Vision applies its language model to fix up words.
    /// Default: on.
    pub language_correction: bool,
    /// How many candidate strings to keep per line, the best first. Clamped
    /// to `1..=10`. Default: [`DEFAULT_CANDIDATES`].
    pub candidates: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            languages: vec!["en-US".to_string()],
            language_correction: true,
            candidates: DEFAULT_CANDIDATES,
        }
    }
}

/// The recognized text of one page side.
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Lines in the order Vision returned them.
    pub lines: Vec<Line>,
}

/// One recognized line of text.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Vision's best reading.
    pub text: String,
    /// Up to [`Options::candidates`] readings, best first; the first equals
    /// `text`.
    pub candidates: Vec<String>,
    /// Axis-aligned box around the line.
    pub bounds: Rect,
    /// The line's four corners in the order top-left, top-right,
    /// bottom-right, bottom-left *of the text itself*, so for rotated text
    /// they are not the image's top-left and so on. The slope of
    /// `corners[0]` to `corners[1]` gives the text angle.
    pub corners: [Point; 4],
    /// Runs of non-whitespace characters of `text`, left to right as they
    /// appear in the string.
    pub words: Vec<Word>,
}

/// One word: a run of non-whitespace characters within a line.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    /// Axis-aligned box around the word.
    pub bounds: Rect,
    /// Corner points, in the same order as [`Line::corners`].
    pub corners: [Point; 4],
}

/// Why a page could not be recognized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VisionError {
    /// The input had no bytes.
    EmptyInput,
    /// `ImageIO` could not open the bytes as an image.
    UndecodableImage,
    /// Vision's request failed; holds the `NSError` description.
    Request(String),
    /// Vision gave no box for a word. DESIGN.md requires failing loudly
    /// rather than guessing a box.
    MissingWordBox { word: String, line: String },
    /// The model compiled for this program failed the self-check
    /// ([`health`]) and the program refuses to read with it; holds the
    /// explanation (probe names and the cache path, never document text).
    ModelDamaged(String),
}

/// Safe to print anywhere: it never holds recognised text. Which word, in
/// which line, and the system's own description are in
/// [`VisionError::reveal`].
impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => f.write_str("empty image input"),
            Self::UndecodableImage => f.write_str("bytes are not a decodable image"),
            Self::Request(_) => f.write_str("Vision request failed"),
            Self::MissingWordBox { .. } => f.write_str("Vision gave no box for a word"),
            Self::ModelDamaged(why) => f.write_str(why),
        }
    }
}

/// The text-revealing form of a [`VisionError`]: the recognised word and
/// line, and the system's description. Print it only when the user asked to
/// see document text.
#[derive(Debug, Clone, Copy)]
pub struct Revealed<'a>(&'a VisionError);

impl fmt::Display for Revealed<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            VisionError::Request(desc) => write!(f, "Vision request failed: {desc}"),
            VisionError::MissingWordBox { word, line } => {
                write!(f, "Vision gave no box for word {word:?} in line {line:?}")
            }
            other => write!(f, "{other}"),
        }
    }
}

impl VisionError {
    /// This error with the recognised text it carries (see [`Revealed`]).
    #[must_use]
    pub fn reveal(&self) -> Revealed<'_> {
        Revealed(self)
    }
}

impl std::error::Error for VisionError {}

/// A reusable Vision text recognizer. See the module docs for threading.
pub struct TextRecognizer {
    request: Retained<VNRecognizeTextRequest>,
    candidates: usize,
}

impl TextRecognizer {
    /// Build a recognizer, after the process's self-check of Vision's
    /// compiled model ([`health::check`], run once per process: about 0.5 s
    /// warm, plus Vision's own compile on a new executable's first run).
    ///
    /// # Errors
    ///
    /// [`VisionError::ModelDamaged`] when the model failed the check, or the
    /// check could not run (Vision cannot run here, as in the command
    /// sandbox, or the check's lock could not be taken), and the program did
    /// not choose [`health::OnDamage::Continue`].
    pub fn new(options: &Options) -> Result<Self, VisionError> {
        health::gate()?;
        Ok(Self::unchecked(options))
    }

    /// Build a recognizer without the self-check (the check's own reader).
    fn unchecked(options: &Options) -> Self {
        let request = VNRecognizeTextRequest::new();
        request.setRecognitionLevel(VNRequestTextRecognitionLevel::Accurate);
        request.setUsesLanguageCorrection(options.language_correction);
        if !options.languages.is_empty() {
            let languages: Vec<Retained<NSString>> = options
                .languages
                .iter()
                .map(|l| NSString::from_str(l))
                .collect();
            request.setRecognitionLanguages(&NSArray::from_retained_slice(&languages));
        }
        Self {
            request,
            candidates: options.candidates.clamp(1, MAX_CANDIDATES),
        }
    }

    /// Recognize the text on one page side given as encoded image bytes.
    ///
    /// # Errors
    ///
    /// [`VisionError::EmptyInput`] for no bytes, [`VisionError::UndecodableImage`]
    /// if the bytes are not an image `ImageIO` can open,
    /// [`VisionError::Request`] if Vision fails, and
    /// [`VisionError::MissingWordBox`] if Vision gives no box for a word.
    pub fn recognize(&mut self, image: &[u8]) -> Result<Page, VisionError> {
        if image.is_empty() {
            return Err(VisionError::EmptyInput);
        }
        autoreleasepool(|_| {
            let (width, height) = objc::image_size(image)
                .and_then(|(w, h)| Some((u32::try_from(w).ok()?, u32::try_from(h).ok()?)))
                .filter(|&(w, h)| w > 0 && h > 0)
                .ok_or(VisionError::UndecodableImage)?;

            let options: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::new();
            let handler = VNImageRequestHandler::initWithData_options(
                VNImageRequestHandler::alloc(),
                &NSData::with_bytes(image),
                &options,
            );
            let request: &VNRequest = &self.request;
            handler
                .performRequests_error(&NSArray::from_slice(&[request]))
                .map_err(|e| VisionError::Request(e.localizedDescription().to_string()))?;

            let lines = self.read_lines(f64::from(width), f64::from(height))?;
            Ok(Page {
                width,
                height,
                lines,
            })
        })
    }

    /// Copy the request's current results into owned lines.
    fn read_lines(&self, width: f64, height: f64) -> Result<Vec<Line>, VisionError> {
        let Some(observations) = self.request.results() else {
            return Ok(Vec::new());
        };
        let mut lines = Vec::with_capacity(observations.len());
        for observation in &*observations {
            let candidates = observation.topCandidates(self.candidates);
            let Some(best) = candidates.firstObject() else {
                continue;
            };
            let text = best.string().to_string();
            let mut words = Vec::new();
            for span in word_spans(&text) {
                let word_obs = objc::word_observation(&best, span.utf16_start, span.utf16_len)
                    .ok_or_else(|| VisionError::MissingWordBox {
                        word: span.text.to_string(),
                        line: text.clone(),
                    })?;
                let (bounds, corners) = convert(&objc::geometry(&word_obs), width, height);
                words.push(Word {
                    text: span.text.to_string(),
                    bounds,
                    corners,
                });
            }
            let (bounds, corners) = convert(&objc::geometry(&observation), width, height);
            lines.push(Line {
                candidates: candidates.iter().map(|c| c.string().to_string()).collect(),
                text,
                bounds,
                corners,
                words,
            });
        }
        Ok(lines)
    }
}

/// Normalized geometry to pixel geometry.
fn convert(g: &(NormRect, [NormPoint; 4]), width: f64, height: f64) -> (Rect, [Point; 4]) {
    (
        rect_to_pixels(g.0, width, height),
        g.1.map(|p| point_to_pixels(p, width, height)),
    )
}

/// Recognize many page sides on `workers` threads (at least 1, at most one
/// per page; the usual value is [`DEFAULT_WORKERS`]). Each worker owns its own
/// [`TextRecognizer`] and autorelease pool, and takes the next unprocessed page
/// when it is free. Results are in the order of `pages`; one page failing does
/// not affect the others.
///
/// # Panics
///
/// Only if a worker thread panics, which is a bug.
#[must_use]
pub fn recognize_pages<B>(
    pages: &[B],
    options: &Options,
    workers: usize,
) -> Vec<Result<Page, VisionError>>
where
    B: AsRef<[u8]> + Sync,
{
    if pages.is_empty() {
        return Vec::new();
    }
    let worker_count = workers.clamp(1, pages.len());
    let next = AtomicUsize::new(0);
    let mut results: Vec<Option<Result<Page, VisionError>>> = pages.iter().map(|_| None).collect();
    thread::scope(|scope| {
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                scope.spawn(|| {
                    autoreleasepool(|_| {
                        let mut recognizer = TextRecognizer::new(options);
                        let mut done = Vec::new();
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(page) = pages.get(index) else { break };
                            let result = match &mut recognizer {
                                Ok(r) => r.recognize(page.as_ref()),
                                Err(e) => Err(e.clone()),
                            };
                            done.push((index, result));
                        }
                        done
                    })
                })
            })
            .collect();
        for handle in handles {
            match handle.join() {
                Ok(done) => {
                    for (index, result) in done {
                        results[index] = Some(result);
                    }
                }
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    });
    results
        .into_iter()
        .map(|r| r.expect("every page index is claimed by exactly one worker"))
        .collect()
}
