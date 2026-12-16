//! Dispute tiebreaking: a larger language model settles the words the local
//! readers could not (`scand process --tiebreak`).
//!
//! After every page is prepared, and before the PDF is written, the disputes
//! of the whole document (words where Vision and the readers disagree, see
//! [`correct`](crate::correct)) go to the tiebreaker tiers in order. Per tier:
//!
//! 1. **Candidates** ([`candidates`]): Vision's text and every distinct text
//!    a reader produced for the place; "nothing is printed here" if two
//!    readers agree on it, or, only with [`Options::ask_lone_omissions`]
//!    (off by default; `--tiebreak-omissions`), if exactly one reader read
//!    nothing there, no reader read another text and Vision's word holds no
//!    digit (a *lone omission*). The tiebreaker may only choose among them or
//!    say it cannot tell; anything else is invalid and leaves the dispute
//!    unresolved. A dispute whose every reading differs from Vision's word
//!    only in fill runs (leaders and rules of any family and length, split
//!    off or left out where that moves no word boundary,
//!    [`candidates::differ_only_in_fill_loosely`]) is not asked: Vision's
//!    word stays ([`NotSent::FillOnly`]), and it is still a gap in the
//!    context text of the other disputes.
//! 2. **Pictures** ([`geometry`]): for an ordinary dispute the word's whole
//!    printed line (the union of the line's word boxes), enlarged up to 4x
//!    until the text is about 48 px high; for a count dispute the word and
//!    one median line height on each side, enlarged up to 8x until the text
//!    is about 96 px high. Never past 4000 px on a side, cut from the page's
//!    JPEG (the page as the readers saw it, with show-through removed) as a
//!    lossless grayscale PNG with a
//!    white band added under it that carries a black bar under the word in
//!    question ([`Mark`](crate::imageio::Mark)). Vertical padding stops midway
//!    to any other line that overlaps the picture's columns. Where another
//!    line's box reaches into the picture by more than a sliver (a tenth of
//!    the median line height), that part of it is faded to light grey
//!    ([`Options::dim_crowded`]; the line's own words and a margin around
//!    them are never faded). Fading is presentation, not redaction: the
//!    faded ink is still in the picture that is sent. If more than a sliver
//!    of another line's box would stay unfaded (inside that margin, or lost
//!    to rounding), the picture is not sent, nor one whose word box is
//!    unusable or that is too large ([`NotSent`]).
//! 3. **Requests** ([`request`]): the disputes in requests of at most 40
//!    disputes and pictures, 16 MiB of encoded pictures and 256 KiB of text.
//!    The fixed instructions are the system part; the user part holds the
//!    context text (`--tiebreak-context`) in a delimited data section, with
//!    every word that was ever disputed a gap, every ASCII digit masked as
//!    `#`, and `<`, `>`, `[` and `]` escaped, then for each dispute its key
//!    (five consonants, never used by another call of the run,
//!    [`request::Keys`]), its picture and its lettered
//!    candidates; the gap of a dispute in the request shows its key, any
//!    other gap `[[other]]`. Disputes with a
//!    digit are asked apart, with no context text at all. Count disputes
//!    (the candidates differ in how many times a character repeats, see
//!    [`correct::count`](crate::correct::count)) are asked apart again, with
//!    no context text, their own instructions
//!    ([`request::count_instruction`]), the disputed runs of each candidate
//!    written out, an answer that states the count before the pick
//!    ([`answer::parse_counted`]), and a narrower, larger picture of the word
//!    ([`geometry::PageGeometry::count_crop`], made wherever the line
//!    picture would be). A count dispute whose candidates, cut to 26, hold
//!    no two texts that differ in a count is not asked
//!    ([`NotSent::CountCut`]). A request over the
//!    text limit falls back from `document` to `paragraph` to `none`, for that
//!    request only. Pictures are cut for one batch of requests at a time
//!    (a page is decoded once per batch that holds its disputes) and dropped
//!    when the batch's request returns.
//! 4. **Answers** ([`answer`]): one strict JSON object, dispute key to
//!    candidate letter or `"?"`. Keys are not numbers, so a model cannot
//!    key its answers by image number or list position and have them
//!    mapped to the wrong disputes; an answer with any key that was not
//!    asked is wholly invalid. The disputes whose answer was invalid are
//!    asked again once together and then, if two or more are still invalid,
//!    in two halves, each time with new keys ([`LAST_ATTEMPT`]); an answer is
//!    never mapped by guesswork, and a reply to an earlier call (its keys
//!    are no keys of this call) is invalid.
//! 5. **Application**: a dispute resolved to another candidate changes the
//!    word's text in the text layer, one resolved to "nothing" removes the
//!    word; positions stay Vision's. A dispute the tier leaves unresolved
//!    (cannot tell, invalid, failed request) goes to the next tier, and if
//!    no tier resolves it, Vision's word stays.
//!
//! A failed or timed-out request never fails the document. With no tier, no
//! request is made and nothing leaves the machine. Once the run is asked to
//! stop ([`run_stoppable`]), no further call is made and the disputes not yet
//! settled keep Vision's word.
//!
//! # Privacy
//!
//! At every context level a request holds the candidate readings and a
//! picture of each disputed word's line (which shows the line's neighbouring
//! words); `--tiebreak-context none` omits only the surrounding text. At the
//! `document` and `paragraph` levels it also holds text of the page, with the
//! disputed words as gaps and every digit masked. It goes to whatever model the
//! tier names: only a local tier, or no tier, keeps everything on the machine.
//!
//! Page text is untrusted. It is kept out of the system part, delimited, and
//! escaped so that it can neither close its section nor forge a gap, and an
//! answer may only pick a dispute's own candidate. That reduces the risk that
//! a page steers the model; it does not remove it.
//!
//! Nothing here prints document text: [`TierStats`] and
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

pub use run::{
    Fate, LAST_ATTEMPT, NotSent, Options, Record, Report, RequestReport, TierStats, run,
    run_stoppable,
};

/// The most disputes in one request.
pub const MAX_DISPUTES_PER_REQUEST: usize = 40;

/// The most picture bytes in one request (a hosted model's request limit is
/// 32 MiB, and pictures are sent as base64).
pub const MAX_IMAGE_BYTES_PER_REQUEST: usize = 16 * 1024 * 1024;

/// The most bytes of text (instructions and data together) that one request
/// holds; a longer one falls back from `document` to `paragraph` to `none`.
pub const MAX_TEXT_BYTES: usize = 256 * 1024;

/// How much text a tiebreak request holds (`--tiebreak-context`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Context {
    /// The whole document's text, in reading order, with every disputed word
    /// a gap. The default.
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
