//! Dispute tiebreaking: a larger language model settles the words the local
//! readers could not (`scand process --tiebreak`).
//!
//! After every page is prepared, and before the PDF is written, the disputes
//! of the whole document (words where Vision and the readers disagree, see
//! [`correct`](crate::correct)) go to the tiebreaker tiers in order. Per tier:
//!
//! 1. **Candidates** ([`candidates`]): Vision's text and every distinct text
//!    a reader produced for the place; "nothing is printed here" only if two
//!    readers agree on it. The tiebreaker may only choose among them or say it
//!    cannot tell; anything else is invalid and leaves the dispute unresolved.
//! 2. **Pictures** ([`geometry`]): the word's whole printed line, enlarged up
//!    to 4x, cut from the original JPEG (one decode per page for all of the
//!    page's pictures), as a lossless grayscale PNG.
//! 3. **Requests** ([`request`]): one request per document, chunked at 40
//!    disputes, holding the instruction, the context text with every disputed
//!    word a numbered gap (`--tiebreak-context`), and for each dispute its
//!    number, its picture and its lettered candidates. Disputes with a digit
//!    are asked apart, with no document text at all.
//! 4. **Answers** ([`answer`]): one strict JSON object, dispute number to
//!    candidate letter or `"?"`.
//! 5. **Application**: a dispute resolved to another candidate changes the
//!    word's text in the text layer, one resolved to "nothing" removes the
//!    word; positions stay Vision's. A dispute the tier leaves unresolved
//!    (cannot tell, invalid, failed request) goes to the next tier, and if
//!    no tier resolves it, Vision's word stays.
//!
//! A failed or timed-out request never fails the document. With no tier, no
//! request is made and nothing leaves the machine.
//!
//! # Privacy
//!
//! A request holds document text (at the `document` and `paragraph` levels)
//! and pictures of lines of the page, and goes to whatever model the tier
//! names. Nothing here prints document text: [`TierStats`] and
//! [`RequestReport`] are counts, indices, sizes, timings and error kinds; the
//! words, candidates and answers are in [`Record`], which the summary prints
//! only with `--show-text`.

pub mod answer;
pub mod candidates;
pub mod geometry;
pub mod request;
mod run;

use std::fmt;
use std::str::FromStr;

pub use run::{Fate, NotSent, Options, Record, Report, RequestReport, TierStats, run};

/// The most disputes in one request.
pub const MAX_DISPUTES_PER_REQUEST: usize = 40;

/// The most picture bytes in one request (a hosted model's request limit is
/// 32 MiB, and pictures are sent as base64).
pub const MAX_IMAGE_BYTES_PER_REQUEST: usize = 16 * 1024 * 1024;

/// The longest document text, in characters, that one request holds; a longer
/// document is asked with paragraphs instead.
pub const MAX_DOCUMENT_CHARS: usize = 200_000;

/// How much text a tiebreak request holds (`--tiebreak-context`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Context {
    /// The whole document's text, in reading order, with every disputed word
    /// a numbered gap. The default.
    #[default]
    Document,
    /// Only the text of the block that holds each dispute, with gaps.
    Paragraph,
    /// No text: pictures and candidates only.
    None,
}

impl fmt::Display for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Document => "document",
            Self::Paragraph => "paragraph",
            Self::None => "none",
        })
    }
}

impl FromStr for Context {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "document" => Ok(Self::Document),
            "paragraph" => Ok(Self::Paragraph),
            "none" => Ok(Self::None),
            other => Err(format!(
                "{other:?} is not a context level (use document, paragraph or none)"
            )),
        }
    }
}

#[cfg(test)]
mod tests;
