//! `scand process`: JPEG page images in, one corrected searchable PDF out.
//!
//! ```text
//! scand process --out FILE.pdf [--reader SPEC]... [--workers N] [--dpi N]
//!               [--expected FILE.json] [--dump-readings DIR]
//!               [--reader-timeout SECS] [--allow-remote-readers]
//!               [--show-text] [--strict] [--orientation auto|off|0|90|180|270]
//!               [--allow-damaged-vision] [--recover-missed|--no-recover-missed]
//!               [--duplex] [--bleed-through remove|keep]
//!               [--page-geometry mac|none] [--paper-size letter|legal|a4]
//!               [--pdf-images layered|recompressed|original]
//!               [--pdf-edges sharp|soft|soft2]
//!               [--tiebreak SPEC]... [--tiebreak-context document|paragraph|none]
//!               [--tiebreak-omissions] [--vision-timeout SECS]
//!               [--engine-dir DIR] [--paddle-max-dpi N] [--ovis-max-pixels N]
//!               [--paddle-min-pixels N] [--paddle-strip-lines N]
//!               [--paddle-request-items N]
//!               [--ovis-glyph-px N] [--ovis-compact] [--ovis-spec|--no-ovis-spec]
//!               PAGE.jpg...
//! ```
//!
//! `--engine-dir` names the directory of the local engines' server programs
//! (`paddle-serve`, `ovis-serve`) for `engine:` readers; without it they are
//! looked for beside the running `scand`. `--paddle-max-dpi` (default 200)
//! and `--ovis-max-pixels` (default 4194304, 2048 x 2048) cap the resolution
//! the two engines read at (see [`crate::reader::engine`]).
//! `--paddle-min-pixels` (56448 to 112896, default 112896, the model's own)
//! sets `engine:paddle`'s minimum input size, and `--paddle-strip-lines`
//! (0, off, the default, or 3 to 6) has it read each block as full-width
//! strips of about that many text lines
//! ([`crop::strips`](super::crop::strips)). Strips need
//! `--paddle-min-pixels` of at most 56448, else the command line is a usage
//! error. Both are off by default. `--paddle-request-items` (48, the
//! default, to 256) is the most crops in one `engine:paddle` request: above
//! 48 the batches of crops that wait together are joined into one request,
//! which is faster but loses every crop of a request that fails as a whole,
//! notices a hung server later, and no longer runs the readers' batches
//! first in, first out (see [`crate::reader::engine`]).
//! `--ovis-glyph-px` (0, off, the default, or 14 to 32) scales each page
//! `engine:ovis` reads so that its smallest print is that many pixels tall,
//! and `--ovis-compact` crops each page to its ink and shrinks its blank
//! bands ([`compact`](super::compact)); each works alone, both are off by
//! default, and a page that cannot safely be reshaped is read as scanned.
//! `--ovis-spec` (the default) has `engine:ovis` decode with speculative
//! decoding, its server drafting from each page's text from Vision; the text
//! is the same as without it. The server starts while Vision reads, and
//! each request waits until Vision has read its pages (or failed them), so
//! a page goes with its hint unless Vision found no text on it, the hints
//! would push the request header past 1 MiB, the wait reaches its last
//! resort ([`HINT_TIMEOUT`](crate::reader::engine::HINT_TIMEOUT)), or the
//! server does not offer `spec`. `--no-ovis-spec` decodes plain and waits
//! for nothing.
//!
//! `--orientation` says what is done about each page's orientation
//! ([`orient`]): `auto` (the default) turns a page upright when the direction
//! of its text is clear, `off` leaves every page as scanned, and `0`, `90`,
//! `180` or `270` turns every page that much clockwise without looking (for
//! testing). A file's EXIF orientation tag is applied in every case. Each
//! page's summary has an `orientation:` line (what was detected, with what
//! confidence, and what was done), and one `orientation:` line counts the
//! run's pages.
//!
//! After every page is prepared and before the PDF is written, each
//! `--tiebreak` tier settles the disputes the readers left (see
//! [`tiebreak`]); one `tiebreak request:` line per request
//! (counts, sizes, context level, time, error kind) goes to stderr. With no
//! `--tiebreak` nothing is sent anywhere.
//!
//! The missed-words stage (on by default; `--no-recover-missed` turns it
//! off, `--recover-missed` is accepted) adds words that Vision's first pass
//! missed: a second Vision pass over the ink no word covers, each word read
//! twice and passed through gates, risky ones (digits, short tokens) only
//! with a witness from the `engine:paddle` or `engine:ovis` reader
//! ([`crate::missed`]). The
//! added words join the text layer after the correction, which never sees
//! them; each page's summary gets a `missed words:` line of counts (the
//! added words' text only with `--show-text`), and `--expected` marks them
//! (`"added": true`).
//!
//! `--duplex` says the images are the sides of duplex sheets, in order:
//! front, back, front, back (a last image without a back is a sheet of its
//! own). Then, with `--bleed-through remove` (the default), each side's
//! pixels that are the other side's print showing through the paper are
//! lifted to the paper before anything reads the page
//! ([`super::place::clean_pair`], [`crate::showthrough`]; one
//! `show-through:` line per sheet; the PDF's picture is made from the page
//! as scanned), and the words Vision still reads on a side that are the
//! other side's print, faint and mirrored, are removed and painted out
//! before any reader sees the page ([`crate::bleed`], [`super::sheets`]);
//! each such page's summary gets a `bleed-through:` line of counts. Without
//! `--duplex` no image has another side and nothing is removed;
//! `--bleed-through keep` removes nothing.
//!
//! `--page-geometry mac` says the images are the scanner's whole frames:
//! before anything reads them, each sheet (with `--duplex` a front and the
//! back after it, else each image alone) is placed on an exact
//! `--paper-size` page ([`super::place`]; one `page geometry:` line per
//! sheet), the run reads the rendered pages, and a page stored as received
//! shows the image drawn through the placement. A sheet that cannot be
//! placed is read as it is. `none` (the default here, since the images may
//! be pages already) reads every image as it is.
//!
//! Words that Vision found but that the PDF's text layer lacks (a line with
//! no usable geometry, a word with no width) are counted per page and
//! reported on stderr; the PDF is still published. With `--strict` a run
//! with any such word fails, and nothing is published.
//!
//! By default nothing that was read from a page is printed: the summaries
//! and errors hold counts, indices, reader names and error kinds. `--show-text`
//! adds the replaced and disputed words and the raw reader diagnostics.
//!
//! See [`pipeline`](crate::pipeline) for what a run does and
//! [`reader`](crate::reader) for the reader specs. With no `--reader` the PDF
//! holds Vision's uncorrected text, in block order. A per-page summary goes to
//! stderr.
//!
//! # What a run does to the filesystem
//!
//! Nothing is replaced, ever (see [`publish`] for how):
//!
//! 1. **Before any OCR or upload** the command reads and checks every page
//!    image (a JPEG that does not end with an end-of-image marker is a cut-off
//!    transfer and is refused), resolves `--out`, `--expected`,
//!    `--dump-readings` and the inputs to real files and refuses any two that
//!    are the same file (however spelled: relative, through `..`, a symlink or
//!    a hard link), refuses an `--out` or `--expected` that already exists,
//!    and proves each destination directory is writable by creating and
//!    removing a staging file there.
//! 2. The PDF is written to a new, uniquely named, owner-only staging file in
//!    the destination directory; it is removed on every failure path.
//! 3. The `--expected` JSON is staged and published the same way, **before**
//!    the PDF, so that publishing the PDF is the last step and the point of
//!    success: a run that fails never leaves a PDF without its sidecar.
//! 4. The PDF is published with an atomic rename that refuses to replace an
//!    existing file; if the name was taken meanwhile the run fails with
//!    "already exists" and the other file is untouched.
//!
//! `--dump-readings DIR` needs a directory that does not exist or is empty;
//! it is created owner-only, and each reading goes to its own file created
//! exclusively.
//!
//! `--expected` also writes the JSON that `tools/pdf-text-check.swift` takes
//! as its second argument.
//!
//! Before any page is read, Vision's compiled model is checked
//! ([`vision::health`]); a damaged one is repaired by removing this program's
//! model cache and restarting (the same command line runs again, at most
//! three times). If it stays damaged the run refuses with exit status 7,
//! unless `--allow-damaged-vision` is given: then it reads anyway and the
//! summary ends with a warning.
//!
//! Every Vision read has a time limit ([`vision::watch`]): `--vision-timeout`
//! seconds (default 120, 10 to 3600) plus 5 s per megapixel of the image. A
//! read past it is made once more on a fresh recognizer; a second expiry
//! fails the run with "Vision did not answer within N s", naming the page
//! and the read, and nothing is written.
//!
//! Exit status: 0 on success, 1 if the run failed, 2 on a usage error, 7 if
//! Vision's model is damaged, 8 if a Vision read did not answer in time.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::io::{BufWriter, Write};
use std::os::unix::fs::MetadataExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::crop::ImageIoCutter;
use super::{
    DEFAULT_DPI, DEFAULT_WORKERS, MAX_DPI, MIN_DPI, Options, PreparedPage, expected_json,
    jpeg_is_complete, omissions, prepare_painted,
};
use crate::bleed;
use crate::geometry::StandardSize;
use crate::missed;
use crate::orient;
use crate::pageimage;
use crate::pdf::meta::Metadata;
use crate::publish::{self, Staging};
use crate::reader::engine::{
    EngineOptions, MAX_OVIS_GLYPH_PX, MAX_OVIS_MAX_PIXELS, MAX_PADDLE_MAX_DPI,
    MAX_PADDLE_MIN_PIXELS, MAX_PADDLE_STRIP_LINES, MIN_OVIS_GLYPH_PX, MIN_OVIS_MAX_PIXELS,
    MIN_PADDLE_MAX_DPI, MIN_PADDLE_MIN_PIXELS, MIN_PADDLE_STRIP_LINES,
};
use crate::reader::engine::{MAX_PADDLE_REQUEST_ITEMS, MIN_PADDLE_REQUEST_ITEMS};
use crate::reader::{
    DEFAULT_TIMEOUT, MAX_TIMEOUT_SECS, MIN_TIMEOUT_SECS, Reader, ReaderSpec, SpecOptions, distinct,
    parse_spec, parse_spec_with_engines,
};
use crate::scan::job::PageGeometry;
use crate::tiebreak::{self, Context};
use crate::vision;

const USAGE: &str = "usage: scand process --out FILE.pdf [--reader SPEC]... [--workers N] [--dpi N] [--expected FILE.json] [--dump-readings DIR]\n  \
[--reader-timeout SECS] [--allow-remote-readers] [--show-text] [--strict]\n  \
[--orientation auto|off|0|90|180|270] [--allow-damaged-vision]\n  \
[--recover-missed|--no-recover-missed] [--duplex] [--bleed-through remove|keep]\n  \
[--page-geometry mac|none] [--paper-size letter|legal|a4]\n  \
[--pdf-images layered|recompressed|original] [--pdf-edges sharp|soft|soft2]\n  \
[--tiebreak SPEC]... [--tiebreak-context document|paragraph|none] [--tiebreak-omissions]\n  \
[--vision-timeout SECS]\n  \
[--engine-dir DIR] [--paddle-max-dpi N] [--ovis-max-pixels N]\n  \
[--paddle-min-pixels N] [--paddle-strip-lines N] [--paddle-request-items N]\n  \
[--ovis-glyph-px N] [--ovis-compact] [--ovis-spec|--no-ovis-spec]\n  \
PAGE.jpg...\n  \
SPEC is claude:<model>, openai:<base-url>#<model>, lmstudio:<model>, or a local\n  \
engine engine:paddle[#<model-dir>] or engine:ovis[#<model-dir>] (its server program\n  \
is beside scand or in --engine-dir), optionally prefixed page= (one call per page\n  \
image) or block= (one call per layout block crop); a model with paddleocr in its id\n  \
reads blocks, any other pages.\n  \
--paddle-max-dpi caps engine:paddle's input resolution (default 200);\n  \
--paddle-min-pixels sets its minimum input size (56448 to 112896, default 112896);\n  \
--paddle-strip-lines N reads each block as strips of about N lines (0 = off, or 3 to\n  \
6; needs --paddle-min-pixels 56448; off by default);\n  \
--paddle-request-items N sends up to N crops (48 to 256, default 48) in one request,\n  \
joining waiting batches: faster, but a failed request loses all of its crops;\n  \
--ovis-max-pixels caps engine:ovis's pixels per page (default 4194304);\n  \
--ovis-glyph-px N scales each page so its smallest print is N px tall (0 = off, or 14\n  \
to 32; off by default); --ovis-compact crops each page to its ink and shrinks its\n  \
blank bands (off by default); both wait for Vision before a page is sent.\n  \
--ovis-spec (the default) has engine:ovis decode speculatively, drafting from each\n  \
page's text from Vision (same text; each page waits until Vision has read it, and\n  \
goes without a hint if Vision found no text or the wait times out);\n  \
--no-ovis-spec decodes plain.\n  \
--tiebreak SPEC (no scope prefix) settles the words the readers disputed, in order\n  \
of tier; its requests hold pictures of lines of the page and, by default, the\n  \
document's text. --tiebreak-omissions also asks it about a word only one reader\n  \
left out (off by default; a word with a digit is never removed that way).\n  \
--orientation auto|off|0|90|180|270: auto (the default) turns each page upright\n  \
when the direction of its text is clear; off leaves pages as scanned (a file's\n  \
orientation tag is still applied); a number turns every page that much clockwise\n  \
--recover-missed (the default) adds words Vision missed: a second Vision pass over\n  \
unread ink, each word read twice and gated; digits and short tokens also need a\n  \
witness from engine:paddle or engine:ovis; --no-recover-missed turns it off\n  \
--duplex: the images are the sides of duplex sheets, front then back; the other\n  \
side's print showing through, faint and mirrored, is lifted from the pages the\n  \
readers read and its words removed (--bleed-through remove, the default; keep\n  \
removes nothing; the PDF's pictures are the pages as scanned either way)\n  \
--page-geometry mac: the images are the scanner's whole frames (deskew and crop\n  \
off); each sheet (with --duplex, front and back together) is straightened and\n  \
placed on an exact --paper-size page (letter, the default, legal or a4) before\n  \
it is read; none (the default) reads the images as they are\n  \
--pdf-images layered (the default) stores each page as a small background, picture\n  \
regions and masks of the ink; recompressed as one re-encoded JPEG or JPEG 2000;\n  \
original as the scanner's JPEG; a page that fails the fidelity check falls back a\n  \
level\n  \
--pdf-edges sharp (the default) draws the ink of layered pages through 1-bit\n  \
Group 4 stencils (hard edges, smallest); soft through 4-bit soft masks (smooth\n  \
edges, larger files); soft2 through 2-bit ones; black-and-white pages keep one\n  \
stencil whatever it is\n  \
--vision-timeout SECS limits each Vision read to SECS plus 5 s per megapixel\n  \
(default 120, 10 to 3600); a read past it is tried once more, then the run fails\n  \
with exit status 8";

/// A parsed command line.
#[allow(clippy::struct_excessive_bools)]
pub struct Args {
    /// The PDF to write.
    pub out: PathBuf,
    /// The readers, in the order given.
    pub readers: Vec<Box<dyn Reader>>,
    /// The deadline of one reader call, both backends.
    pub reader_timeout: Duration,
    /// Whether a reader may send images to a host other than this machine.
    pub allow_remote_readers: bool,
    /// The page images, in page order.
    pub pages: Vec<PathBuf>,
    /// Reader calls in flight at once.
    pub workers: usize,
    /// Scan resolution of the images.
    pub dpi: f64,
    /// Where to write the checker's JSON, if asked.
    pub expected: Option<PathBuf>,
    /// Where to write every reader's raw text, if asked.
    pub dump_readings: Option<PathBuf>,
    /// Print document text (replaced words, raw reader diagnostics) in the
    /// per-page summaries and error messages. Off by default: a scan of
    /// private mail must not reach a log through the program's own output.
    pub show_text: bool,
    /// Refuse to publish a PDF whose text layer lacks any of Vision's words.
    /// Off: the PDF is published and the missing words are reported.
    pub strict: bool,
    /// The tiebreaker tiers, in the order given. None: nothing is
    /// tiebroken and nothing extra leaves the machine.
    pub tiebreaks: Vec<Box<dyn Reader>>,
    /// How much text a tiebreak request holds.
    pub tiebreak_context: Context,
    /// Ask the tiebreaker about lone omissions (`--tiebreak-omissions`,
    /// [`tiebreak::Options::ask_lone_omissions`]).
    pub tiebreak_omissions: bool,
    /// What to do about each page's orientation (`--orientation`).
    pub orientation: orient::Setting,
    /// Read with a Vision model that failed its self-check (after the
    /// repairs), with a warning, instead of refusing (`--allow-damaged-vision`).
    pub allow_damaged_vision: bool,
    /// Add the words Vision missed ([`crate::missed`]): on unless
    /// `--no-recover-missed` ([`missed::ON_BY_DEFAULT`]).
    pub recover_missed: bool,
    /// The images are the sides of duplex sheets, front then back
    /// (`--duplex`).
    pub duplex: bool,
    /// Whether bleed-through is removed where a side's other side is known
    /// (`--bleed-through`, [`crate::bleed`]).
    pub bleed_through: bleed::Setting,
    /// `--page-geometry mac`: the images are the scanner's whole frames,
    /// and each sheet is placed on its page before it is read
    /// ([`super::place`]); `none` (the default) reads them as they are.
    pub page_geometry: PageGeometry,
    /// The page each sheet is placed on with `--page-geometry mac`
    /// (`--paper-size`; Letter by default).
    pub paper_size: StandardSize,
    /// How each page's picture is stored in the PDF (`--pdf-images`,
    /// [`crate::pageimage`]).
    pub pdf_images: pageimage::Level,
    /// How the inks of layered pages draw the edges of strokes
    /// (`--pdf-edges`, [`pageimage::Edge`]).
    pub pdf_edges: pageimage::Edge,
    /// The configurable part of each Vision read's limit, in seconds
    /// (`--vision-timeout`, [`vision::watch`]).
    pub vision_timeout: u64,
}

/// The value of `--vision-timeout`: whole seconds, from
/// [`vision::watch::MIN_TIMEOUT_SECONDS`] to
/// [`vision::watch::MAX_TIMEOUT_SECONDS`].
pub(crate) fn parse_vision_timeout(text: &str) -> Result<u64, String> {
    use vision::watch::{MAX_TIMEOUT_SECONDS, MIN_TIMEOUT_SECONDS};
    text.parse::<u64>()
        .ok()
        .filter(|s| (MIN_TIMEOUT_SECONDS..=MAX_TIMEOUT_SECONDS).contains(s))
        .ok_or_else(|| {
            format!(
                "--vision-timeout needs a whole number of seconds from {MIN_TIMEOUT_SECONDS} to {MAX_TIMEOUT_SECONDS}, got {text:?}"
            )
        })
}

/// Why the page pipeline of a run failed: the message (document text only
/// with `--show-text`), and whether it was a Vision read that did not answer
/// in time (exit status [`vision::EXIT_VISION_TIMEOUT`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunError {
    pub message: String,
    pub vision_timeout: bool,
}

impl From<String> for RunError {
    fn from(message: String) -> Self {
        Self {
            message,
            vision_timeout: false,
        }
    }
}

/// The Vision self-check before a command's real work
/// ([`vision::health::startup`]: a damaged model is repaired by removing this
/// program's model cache and restarting the process). Returns the exit
/// status to stop with when the model is still damaged and `allow_damaged`
/// is off.
pub(crate) fn vision_startup(
    command: &str,
    allow_damaged: bool,
    err: &mut dyn Write,
) -> Result<(), u8> {
    if allow_damaged {
        vision::health::set_on_damage(vision::health::OnDamage::Continue);
    }
    // Each line goes out as soon as it is complete: a repair replaces this
    // process image, and anything still buffered would be lost.
    let result = {
        let mut prefixed = Prefixed {
            prefix: format!("scand {command}: "),
            out: &mut *err,
            partial: Vec::new(),
        };
        vision::health::startup(&mut prefixed)
    };
    match result {
        Ok(_) => Ok(()),
        Err(damaged) => {
            let _ = writeln!(err, "scand {command}: {damaged}");
            Err(vision::health::EXIT_MODEL_DAMAGED)
        }
    }
}

/// Writes each complete line to `out` at once, after `prefix`; a last
/// unfinished line when dropped.
struct Prefixed<'a> {
    prefix: String,
    out: &'a mut dyn Write,
    partial: Vec<u8>,
}

impl Prefixed<'_> {
    fn emit(&mut self) {
        let mut line = self.prefix.clone().into_bytes();
        line.append(&mut self.partial);
        line.push(b'\n');
        let _ = self.out.write_all(&line);
        let _ = self.out.flush();
    }
}

impl Write for Prefixed<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        for &b in bytes {
            if b == b'\n' {
                self.emit();
            } else {
                self.partial.push(b);
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.out.flush()
    }
}

impl Drop for Prefixed<'_> {
    fn drop(&mut self) {
        if !self.partial.is_empty() {
            self.emit();
        }
    }
}

/// The loud warning at the end of a run that read with a damaged model, and
/// the count of Vision reads that passed their time limit (each was read
/// again on a fresh recognizer; its stuck thread ends with the process).
pub(crate) fn damaged_vision_summary(command: &str, err: &mut dyn Write) {
    if let Some(warning) = vision::health::degraded_warning() {
        let _ = writeln!(err, "scand {command}: {warning}");
    }
    let abandoned = vision::watch::abandoned();
    if abandoned > 0 {
        let _ = writeln!(
            err,
            "scand {command}: warning: {abandoned} Vision {} did not answer within {} s plus {} s \
             per megapixel and {} abandoned (each was tried once more on a fresh recognizer)",
            if abandoned == 1 { "read" } else { "reads" },
            vision::watch::deadline().base.as_secs(),
            vision::watch::PER_MEGAPIXEL.as_secs(),
            if abandoned == 1 { "was" } else { "were" },
        );
    }
}

/// The value after an option.
pub(crate) fn next_value<'a>(
    rest: &mut std::slice::Iter<'a, OsString>,
    name: &str,
) -> Result<&'a OsString, String> {
    let value = rest.next().ok_or_else(|| format!("{name} needs a value"))?;
    check_value(name, value)?;
    Ok(value)
}

/// A value-taking option's value must be there: not empty, and not the next
/// option (a token that starts with `--`, as when the value was left out).
pub(crate) fn check_value(name: &str, value: &OsString) -> Result<(), String> {
    if value.is_empty() {
        return Err(format!("{name} needs a value, got an empty one"));
    }
    if value.as_encoded_bytes().starts_with(b"--") {
        return Err(format!(
            "{name} needs a value, got the option {:?} (a value cannot start with --)",
            value.to_string_lossy()
        ));
    }
    Ok(())
}

/// The value of `--reader-timeout`: whole seconds, from
/// [`MIN_TIMEOUT_SECS`] to [`MAX_TIMEOUT_SECS`].
pub(crate) fn parse_timeout(text: &str) -> Result<Duration, String> {
    text.parse::<u64>()
        .ok()
        .filter(|s| (MIN_TIMEOUT_SECS..=MAX_TIMEOUT_SECS).contains(s))
        .map(Duration::from_secs)
        .ok_or_else(|| {
            format!(
                "--reader-timeout needs a whole number of seconds from {MIN_TIMEOUT_SECS} to {MAX_TIMEOUT_SECS}, got {text:?}"
            )
        })
}

/// The most reader worker threads (`--workers`, `workers`).
pub const MAX_WORKERS: usize = 64;

/// The value of `--workers`: a whole number from 1 to [`MAX_WORKERS`].
pub(crate) fn parse_workers(text: &str) -> Result<usize, String> {
    text.parse::<usize>()
        .ok()
        .filter(|n| (1..=MAX_WORKERS).contains(n))
        .ok_or_else(|| {
            format!("--workers needs a whole number from 1 to {MAX_WORKERS}, got {text:?}")
        })
}

/// The value of `--dpi`: a number from [`MIN_DPI`] to [`MAX_DPI`].
fn parse_dpi(text: &str) -> Result<f64, String> {
    text.parse::<f64>()
        .ok()
        .filter(|d| d.is_finite() && (MIN_DPI..=MAX_DPI).contains(d))
        .ok_or_else(|| format!("--dpi needs a number from {MIN_DPI} to {MAX_DPI}, got {text:?}"))
}

/// The value of `--paddle-max-dpi`: a whole number from
/// [`MIN_PADDLE_MAX_DPI`] to [`MAX_PADDLE_MAX_DPI`].
pub(crate) fn parse_paddle_max_dpi(text: &str) -> Result<u32, String> {
    text.parse::<u32>()
        .ok()
        .filter(|d| (MIN_PADDLE_MAX_DPI..=MAX_PADDLE_MAX_DPI).contains(d))
        .ok_or_else(|| {
            format!(
                "--paddle-max-dpi needs a whole number from {MIN_PADDLE_MAX_DPI} to {MAX_PADDLE_MAX_DPI}, got {text:?}"
            )
        })
}

/// The value of `--paddle-min-pixels`: a whole number from
/// [`MIN_PADDLE_MIN_PIXELS`] to [`MAX_PADDLE_MIN_PIXELS`].
pub(crate) fn parse_paddle_min_pixels(text: &str) -> Result<u32, String> {
    text.parse::<u32>()
        .ok()
        .filter(|p| (MIN_PADDLE_MIN_PIXELS..=MAX_PADDLE_MIN_PIXELS).contains(p))
        .ok_or_else(|| {
            format!(
                "--paddle-min-pixels needs a whole number from {MIN_PADDLE_MIN_PIXELS} to {MAX_PADDLE_MIN_PIXELS}, got {text:?}"
            )
        })
}

/// The value of `--paddle-strip-lines`: 0 (off) or a whole number from
/// [`MIN_PADDLE_STRIP_LINES`] to [`MAX_PADDLE_STRIP_LINES`].
pub(crate) fn parse_paddle_strip_lines(text: &str) -> Result<u32, String> {
    text.parse::<u32>()
        .ok()
        .filter(|n| *n == 0 || (MIN_PADDLE_STRIP_LINES..=MAX_PADDLE_STRIP_LINES).contains(n))
        .ok_or_else(|| {
            format!(
                "--paddle-strip-lines needs 0 (off) or a whole number from {MIN_PADDLE_STRIP_LINES} to {MAX_PADDLE_STRIP_LINES}, got {text:?}"
            )
        })
}

/// The value of `--paddle-request-items`: a whole number from
/// [`MIN_PADDLE_REQUEST_ITEMS`] to [`MAX_PADDLE_REQUEST_ITEMS`].
pub(crate) fn parse_paddle_request_items(text: &str) -> Result<u32, String> {
    text.parse::<u32>()
        .ok()
        .filter(|n| (MIN_PADDLE_REQUEST_ITEMS..=MAX_PADDLE_REQUEST_ITEMS).contains(n))
        .ok_or_else(|| {
            format!(
                "--paddle-request-items needs a whole number from {MIN_PADDLE_REQUEST_ITEMS} to {MAX_PADDLE_REQUEST_ITEMS}, got {text:?}"
            )
        })
}

/// The value of `--ovis-max-pixels`: a whole number from
/// [`MIN_OVIS_MAX_PIXELS`] to [`MAX_OVIS_MAX_PIXELS`].
pub(crate) fn parse_ovis_max_pixels(text: &str) -> Result<u64, String> {
    text.parse::<u64>()
        .ok()
        .filter(|p| (MIN_OVIS_MAX_PIXELS..=MAX_OVIS_MAX_PIXELS).contains(p))
        .ok_or_else(|| {
            format!(
                "--ovis-max-pixels needs a whole number from {MIN_OVIS_MAX_PIXELS} to {MAX_OVIS_MAX_PIXELS}, got {text:?}"
            )
        })
}

/// The value of `--ovis-glyph-px`: 0 (off) or a whole number from
/// [`MIN_OVIS_GLYPH_PX`] to [`MAX_OVIS_GLYPH_PX`].
pub(crate) fn parse_ovis_glyph_px(text: &str) -> Result<u32, String> {
    text.parse::<u32>()
        .ok()
        .filter(|n| *n == 0 || (MIN_OVIS_GLYPH_PX..=MAX_OVIS_GLYPH_PX).contains(n))
        .ok_or_else(|| {
            format!(
                "--ovis-glyph-px needs 0 (off) or a whole number from {MIN_OVIS_GLYPH_PX} to {MAX_OVIS_GLYPH_PX}, got {text:?}"
            )
        })
}

/// The engine options of a command line: `--engine-dir`,
/// `--paddle-max-dpi`, `--paddle-min-pixels`, `--paddle-strip-lines`,
/// `--paddle-request-items`, `--ovis-max-pixels`, `--ovis-glyph-px`,
/// `--ovis-compact` (`--ovis-spec` and `--no-ovis-spec`, which exclude
/// each other, are the caller's). `Ok(true)` if
/// `option` was one of them (its value taken from `rest`). The options are
/// not checked against each other here: the caller calls
/// [`EngineOptions::check`] once every option is in.
pub(crate) fn engine_option(
    option: &str,
    rest: &mut std::slice::Iter<'_, OsString>,
    engines: &mut EngineOptions,
) -> Result<bool, String> {
    match option {
        "--engine-dir" => {
            engines.dir = Some(PathBuf::from(next_value(rest, option)?));
        }
        "--paddle-max-dpi" => {
            engines.paddle_max_dpi =
                parse_paddle_max_dpi(&next_value(rest, option)?.to_string_lossy())?;
        }
        "--paddle-min-pixels" => {
            engines.paddle_min_pixels =
                parse_paddle_min_pixels(&next_value(rest, option)?.to_string_lossy())?;
        }
        "--paddle-strip-lines" => {
            engines.paddle_strip_lines =
                parse_paddle_strip_lines(&next_value(rest, option)?.to_string_lossy())?;
        }
        "--paddle-request-items" => {
            engines.paddle_request_items =
                parse_paddle_request_items(&next_value(rest, option)?.to_string_lossy())?;
        }
        "--ovis-max-pixels" => {
            engines.ovis_max_pixels =
                parse_ovis_max_pixels(&next_value(rest, option)?.to_string_lossy())?;
        }
        "--ovis-glyph-px" => {
            engines.ovis_glyph_px =
                parse_ovis_glyph_px(&next_value(rest, option)?.to_string_lossy())?;
        }
        "--ovis-compact" => engines.ovis_compact = true,
        _ => return Ok(false),
    }
    Ok(true)
}

/// Parse the arguments after `process`.
///
/// # Errors
/// A message naming the offending option or value.
#[allow(clippy::too_many_lines)] // one flat table of options
pub fn parse_args(args: &[OsString]) -> Result<Args, String> {
    let mut out = None;
    // Reader specs are kept as text until every option has been seen: their
    // timeout and the remote opt-in may come after them.
    let mut specs: Vec<String> = Vec::new();
    let mut reader_timeout = DEFAULT_TIMEOUT;
    let mut allow_remote_readers = false;
    let mut show_text = false;
    let mut strict = false;
    let mut allow_damaged_vision = false;
    let mut recover_missed: Option<bool> = None;
    let mut duplex = false;
    let mut bleed_through = bleed::Setting::default();
    let mut page_geometry = PageGeometry::None;
    let mut paper_size = StandardSize::Letter;
    let mut pdf_images = pageimage::Level::default();
    let mut pdf_edges = pageimage::Edge::default();
    let mut pages = Vec::new();
    let mut workers = DEFAULT_WORKERS;
    let mut dpi = DEFAULT_DPI;
    let mut expected = None;
    let mut dump_readings = None;
    let mut tiebreak_specs: Vec<String> = Vec::new();
    let mut tiebreak_context = Context::default();
    let mut tiebreak_omissions = false;
    let mut orientation = orient::Setting::default();
    let mut engines = EngineOptions::default();
    let mut vision_timeout = vision::watch::DEFAULT_TIMEOUT_SECONDS;
    let mut ovis_spec: Option<bool> = None;

    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let text = arg.to_string_lossy();
        if engine_option(&text, &mut rest, &mut engines)? {
            continue;
        }
        match &*text {
            "--ovis-spec" | "--no-ovis-spec" => {
                ovis_spec = crate::reader::engine::spec_flag(&text, ovis_spec)?;
            }
            "--out" => out = Some(PathBuf::from(next_value(&mut rest, "--out")?)),
            "--reader" => {
                specs.push(
                    next_value(&mut rest, "--reader")?
                        .to_string_lossy()
                        .into_owned(),
                );
            }
            "--tiebreak" => {
                tiebreak_specs.push(
                    next_value(&mut rest, "--tiebreak")?
                        .to_string_lossy()
                        .into_owned(),
                );
            }
            "--tiebreak-context" => {
                tiebreak_context = next_value(&mut rest, "--tiebreak-context")?
                    .to_string_lossy()
                    .parse()
                    .map_err(|e| format!("--tiebreak-context: {e}"))?;
            }
            "--orientation" => {
                orientation = orient::Setting::parse(
                    &next_value(&mut rest, "--orientation")?.to_string_lossy(),
                )
                .map_err(|e| format!("--orientation: {e}"))?;
            }
            "--reader-timeout" => {
                reader_timeout =
                    parse_timeout(&next_value(&mut rest, "--reader-timeout")?.to_string_lossy())?;
            }
            "--vision-timeout" => {
                vision_timeout = parse_vision_timeout(
                    &next_value(&mut rest, "--vision-timeout")?.to_string_lossy(),
                )?;
            }
            "--allow-remote-readers" => allow_remote_readers = true,
            "--show-text" => show_text = true,
            "--strict" => strict = true,
            "--tiebreak-omissions" => tiebreak_omissions = true,
            "--allow-damaged-vision" => allow_damaged_vision = true,
            flag @ ("--recover-missed" | "--no-recover-missed") => {
                recover_missed = missed::flag(flag, recover_missed)?;
            }
            "--duplex" => duplex = true,
            "--page-geometry" => {
                page_geometry = match next_value(&mut rest, "--page-geometry")?
                    .to_string_lossy()
                    .as_ref()
                {
                    "mac" => PageGeometry::Mac,
                    "none" => PageGeometry::None,
                    other => {
                        return Err(format!(
                            "--page-geometry must be \"mac\" or \"none\", got {other:?}"
                        ));
                    }
                };
            }
            "--paper-size" => {
                paper_size =
                    StandardSize::parse(&next_value(&mut rest, "--paper-size")?.to_string_lossy())
                        .map_err(|e| format!("--paper-size {e}"))?;
            }
            "--bleed-through" => {
                bleed_through = bleed::Setting::parse(
                    &next_value(&mut rest, "--bleed-through")?.to_string_lossy(),
                )
                .map_err(|e| format!("--bleed-through: {e}"))?;
            }
            "--pdf-images" => {
                pdf_images = pageimage::Level::parse(
                    &next_value(&mut rest, "--pdf-images")?.to_string_lossy(),
                )
                .map_err(|e| format!("--pdf-images {e}"))?;
            }
            "--pdf-edges" => {
                pdf_edges = pageimage::Edge::parse(
                    &next_value(&mut rest, "--pdf-edges")?.to_string_lossy(),
                )
                .map_err(|e| format!("--pdf-edges {e}"))?;
            }
            "--workers" => {
                workers = parse_workers(&next_value(&mut rest, "--workers")?.to_string_lossy())?;
            }
            "--dpi" => dpi = parse_dpi(&next_value(&mut rest, "--dpi")?.to_string_lossy())?,
            "--expected" => expected = Some(PathBuf::from(next_value(&mut rest, "--expected")?)),
            "--dump-readings" => {
                dump_readings = Some(PathBuf::from(next_value(&mut rest, "--dump-readings")?));
            }
            "--" => {
                pages.extend(rest.by_ref().map(PathBuf::from));
            }
            option if option.starts_with("--") => {
                return Err(format!("unknown option {option}"));
            }
            _ => pages.push(PathBuf::from(arg)),
        }
    }
    let out = out.ok_or("--out FILE.pdf is required")?;
    if pages.is_empty() {
        return Err("no page images given".to_owned());
    }
    if let Some(spec) = ovis_spec {
        engines.ovis_spec = spec;
    }
    engines.check()?;
    let options = SpecOptions {
        timeout: reader_timeout,
        allow_remote: allow_remote_readers,
    };
    let specs = specs
        .iter()
        .map(|spec| {
            parse_spec_with_engines(spec, &options, &engines).map_err(|e| format!("--reader: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    distinct(&specs).map_err(|e| format!("--reader: {e}"))?;
    let readers = specs.iter().map(ReaderSpec::build).collect();
    let tiebreaks = parse_tiebreaks(&tiebreak_specs, &options)?;
    Ok(Args {
        out,
        readers,
        reader_timeout,
        allow_remote_readers,
        pages,
        workers,
        dpi,
        expected,
        dump_readings,
        show_text,
        strict,
        tiebreaks,
        tiebreak_context,
        tiebreak_omissions,
        orientation,
        allow_damaged_vision,
        recover_missed: recover_missed.unwrap_or(missed::ON_BY_DEFAULT),
        duplex,
        bleed_through,
        page_geometry,
        paper_size,
        pdf_images,
        pdf_edges,
        vision_timeout,
    })
}

/// The tiebreaker tiers of `--tiebreak` specs. They follow the reader grammar
/// without a scope prefix (a tier gets all of a request's pictures in one
/// call, whatever the model), the same loopback rule and the same duplicate
/// check. A local engine (`engine:`) is refused: its models only transcribe
/// and cannot answer a tiebreak question.
pub(crate) fn parse_tiebreaks(
    specs: &[String],
    options: &SpecOptions,
) -> Result<Vec<Box<dyn Reader>>, String> {
    let tiers = specs
        .iter()
        .map(|spec| {
            if spec.starts_with("page=") || spec.starts_with("block=") {
                return Err(format!(
                    "--tiebreak: {spec:?} has a scope prefix; a scope is only for --reader"
                ));
            }
            if spec.starts_with("engine:") {
                return Err(format!(
                    "--tiebreak: {spec:?} is a local OCR engine; it reads text only and cannot \
                     answer a tiebreak question (use it as a --reader)"
                ));
            }
            parse_spec(spec, options).map_err(|e| format!("--tiebreak: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    distinct(&tiers).map_err(|e| format!("--tiebreak: {e}"))?;
    Ok(tiers.iter().map(ReaderSpec::build).collect())
}

/// What recognises a run's page images: one Vision result per image, in
/// order. [`run`] passes the real one; tests pass hand-built pages, which is
/// how the command is tested inside the sandbox (Vision does not run there).
pub type Recognize<'a> = &'a dyn Fn(&[Vec<u8>]) -> Vec<Result<vision::Page, vision::VisionError>>;

/// The real recogniser: Apple Vision.
pub(crate) fn vision_recognize(
    images: &[Vec<u8>],
) -> Vec<Result<vision::Page, vision::VisionError>> {
    vision::recognize_pages(images, &vision::Options::default(), vision::DEFAULT_WORKERS)
}

/// The real recogniser under a stop flag ([`vision::recognize_pages_until`]):
/// once `stop` is set no page is sent to Vision, the wait for the reads in
/// flight ends soon, and the pages not read get an error. The daemon's jobs
/// and its start-up recovery read with it; a caller that sees the flag uses
/// none of the results.
pub(crate) fn vision_recognize_until(
    images: &[Vec<u8>],
    stop: &std::sync::atomic::AtomicBool,
) -> Vec<Result<vision::Page, vision::VisionError>> {
    vision::recognize_pages_until(
        images,
        &vision::Options::default(),
        vision::DEFAULT_WORKERS,
        Some(stop),
    )
}

/// Run `scand process` with the arguments after `process`, reporting on `err`.
/// Returns the exit status.
pub fn run(args: &[OsString], err: &mut dyn Write) -> u8 {
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(message) => {
            let _ = writeln!(err, "scand process: {message}\n{USAGE}");
            return 2;
        }
    };
    if let Err(code) = vision_startup("process", parsed.allow_damaged_vision, err) {
        return code;
    }
    vision::watch::set_timeout_seconds(parsed.vision_timeout);
    let code = run_parsed(&parsed, err, &vision_recognize);
    damaged_vision_summary("process", err);
    code
}

/// [`run`] with another recogniser, and no Vision self-check.
pub fn run_with(args: &[OsString], err: &mut dyn Write, recognize: Recognize<'_>) -> u8 {
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(message) => {
            let _ = writeln!(err, "scand process: {message}\n{USAGE}");
            return 2;
        }
    };
    run_parsed(&parsed, err, recognize)
}

fn run_parsed(parsed: &Args, err: &mut dyn Write, recognize: Recognize<'_>) -> u8 {
    match process(parsed, err, recognize) {
        Ok(()) => 0,
        Err(RunError {
            message,
            vision_timeout,
        }) => {
            let _ = writeln!(err, "scand process: {message}");
            if vision_timeout {
                let _ = writeln!(
                    err,
                    "scand process: nothing was written; the stuck Vision read ends with this \
                     process"
                );
                vision::EXIT_VISION_TIMEOUT
            } else {
                1
            }
        }
    }
}

// ---- checks before any work ---------------------------------------------------

/// Which file a path is, for deciding whether two paths are the same one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Identity {
    /// An existing file or directory: device and inode, which sees through
    /// symlinks, hard links and any spelling of the path.
    Existing(u64, u64),
    /// A file that does not exist yet: its directory's real path and name.
    Future(PathBuf),
}

/// The identity of `path`.
fn identity(path: &Path) -> Result<Identity, String> {
    let shown = path.display();
    match fs::metadata(path) {
        Ok(meta) => Ok(Identity::Existing(meta.dev(), meta.ino())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if fs::symlink_metadata(path).is_ok() {
                return Err(format!("{shown}: a symlink to nothing"));
            }
            let name = path
                .file_name()
                .ok_or_else(|| format!("{shown}: not a file name"))?;
            let directory = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            let real = directory
                .canonicalize()
                .map_err(|e| format!("{shown}: its directory: {e}"))?;
            Ok(Identity::Future(real.join(name)))
        }
        Err(e) => Err(format!("{shown}: {e}")),
    }
}

/// The checks that must pass before any page is recognised or sent anywhere.
struct Preflight {
    /// The dump directory, created and empty, if one was asked for.
    dump: Option<PathBuf>,
}

/// Read and validate the inputs, resolve and compare every path, and prove
/// the destinations writable.
fn preflight(args: &Args) -> Result<(Vec<Vec<u8>>, Preflight), String> {
    let images: Vec<Vec<u8>> = args
        .pages
        .iter()
        .map(|p| {
            let bytes = fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
            if jpeg_is_complete(&bytes) {
                Ok(bytes)
            } else {
                Err(format!(
                    "{}: not a complete JPEG (it does not end with an end-of-image marker; was the transfer cut short?)",
                    p.display()
                ))
            }
        })
        .collect::<Result<_, _>>()?;

    // Every path this run reads or writes, named by its role.
    let mut roles: Vec<(String, &Path)> = args
        .pages
        .iter()
        .map(|p| (format!("page image {}", p.display()), p.as_path()))
        .collect();
    roles.push(("--out".to_owned(), &args.out));
    if let Some(path) = &args.expected {
        roles.push(("--expected".to_owned(), path));
    }
    if let Some(path) = &args.dump_readings {
        roles.push(("--dump-readings".to_owned(), path));
    }
    let mut seen: HashMap<Identity, &str> = HashMap::new();
    for (role, path) in &roles {
        let id = identity(path)?;
        if let Some(earlier) = seen.insert(id, role) {
            return Err(format!(
                "{role} ({}) is the same file as {earlier}",
                path.display()
            ));
        }
    }
    // A sidecar or PDF inside the dump directory would be mixed into it.
    if let Some(dump) = &args.dump_readings
        && let Identity::Existing(dev, ino) = identity(dump)?
    {
        for path in [Some(&args.out), args.expected.as_ref()]
            .into_iter()
            .flatten()
        {
            let directory = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            if identity(directory)? == Identity::Existing(dev, ino) {
                return Err(format!(
                    "{} is inside the --dump-readings directory",
                    path.display()
                ));
            }
        }
    }

    for (name, path) in [
        ("--out", Some(&args.out)),
        ("--expected", args.expected.as_ref()),
    ]
    .into_iter()
    .filter_map(|(n, p)| Some((n, p?)))
    {
        if fs::symlink_metadata(path).is_ok() {
            return Err(format!(
                "{name} {}: already exists (never replaced)",
                path.display()
            ));
        }
        Staging::create_beside(path)
            .map(drop)
            .map_err(|e| format!("{name} {}: cannot write there: {e}", path.display()))?;
    }

    let dump = match &args.dump_readings {
        Some(dir) => {
            publish::create_fresh_private_dir(dir).map_err(|e| {
                format!(
                    "--dump-readings {}: {e} (it must not exist, or be an empty directory)",
                    dir.display()
                )
            })?;
            Some(dir.clone())
        }
        None => None,
    };
    Ok((images, Preflight { dump }))
}

// ---- the run -------------------------------------------------------------------

fn process(args: &Args, err: &mut dyn Write, recognize: Recognize<'_>) -> Result<(), RunError> {
    let started = Instant::now();
    let (mut images, checked) = preflight(args)?;
    let result = run_checked(args, err, recognize, &mut images, started);
    if result.is_err()
        && let Some(dir) = &checked.dump
    {
        // Only succeeds on an empty directory: nothing was dumped.
        let _ = fs::remove_dir(dir);
    }
    result
}

/// The pages the readers read with the show-through removed, and the
/// pages as scanned they stand for: per image, `Some(page as scanned)`
/// where the image was replaced by its cleaned page ([`super::place`]),
/// for [`picture_pages`].
pub(crate) type Scanned = Vec<Option<Vec<u8>>>;

/// One `show-through:` line for `which` sheet: what the removal did, or
/// why it was not made (kinds and numbers only).
fn say_cleaned(err: &mut dyn Write, which: &str, cleaned: &super::place::Cleaned) {
    let _ = match cleaned {
        Ok(report) => writeln!(err, "show-through: {which}: {report}"),
        Err(why) => writeln!(
            err,
            "show-through: {which}: not removed ({why}); read as scanned"
        ),
    };
}

/// `--page-geometry mac`: each sheet of `images` (with `--duplex` a front
/// and the back after it, else each image alone) placed on its
/// `--paper-size` page ([`super::place`]); a placed image is replaced by its
/// rendered page and its JPEG kept, with the placement, in the result (one
/// per image, `None` where the sheet could not be placed: that image is
/// read as it is). With `--duplex` and `--bleed-through remove` each sheet's
/// show-through is removed from the pages the readers read: such an image
/// is its cleaned page, and its page as scanned is in the second result.
/// One `page geometry:` line per sheet on `err`, and a `show-through:` line
/// per duplex sheet when it is removed.
fn place_pages(
    args: &Args,
    images: &mut [Vec<u8>],
    err: &mut dyn Write,
) -> (Vec<Option<super::Original>>, Scanned) {
    let clock = Instant::now();
    let step = if args.duplex { 2 } else { 1 };
    let starts: Vec<usize> = (0..images.len()).step_by(step).collect();
    let also = super::place::Also {
        judge: None,
        clean: args.duplex && args.bleed_through == bleed::Setting::Remove,
    };
    let outcomes = {
        let sheets: Vec<super::place::Sheet<'_>> = starts
            .iter()
            .map(|&i| super::place::Sheet {
                front: &images[i],
                back: images.get(i + 1).filter(|_| args.duplex).map(Vec::as_slice),
            })
            .collect();
        super::place::place_sheets(&sheets, args.dpi, args.paper_size, args.workers, None, also)
    };
    let mut originals: Vec<Option<super::Original>> = vec![None; images.len()];
    let mut scanned: Scanned = vec![None; images.len()];
    for (&i, outcome) in starts.iter().zip(outcomes) {
        let which = if args.duplex && i + 1 < images.len() {
            format!("pages {} and {}", i + 1, i + 2)
        } else {
            format!("page {}", i + 1)
        };
        match outcome {
            super::place::Outcome::Placed(sheet) => {
                let _ = writeln!(err, "page geometry: {which}: {}", sheet.report);
                if let Some(cleaned) = &sheet.cleaning {
                    say_cleaned(err, &which, cleaned);
                }
                let faces = [Some(sheet.front), sheet.back];
                for (k, placed) in faces.into_iter().enumerate() {
                    if let Some(placed) = placed {
                        let (read, as_scanned) = match placed.cleaned {
                            Some(cleaned) => (cleaned, Some(placed.page)),
                            None => (placed.page, None),
                        };
                        let jpeg = std::mem::replace(&mut images[i + k], read);
                        scanned[i + k] = as_scanned;
                        originals[i + k] = Some(super::Original {
                            jpeg,
                            placement: placed.placement,
                        });
                    }
                }
            }
            super::place::Outcome::Failed(why) => {
                let _ = writeln!(
                    err,
                    "page geometry: {which}: could not be placed ({why}); read as it is"
                );
            }
            super::place::Outcome::Stopped => {}
        }
    }
    let _ = writeln!(
        err,
        "timings: page geometry {:.2} s",
        clock.elapsed().as_secs_f64()
    );
    (originals, scanned)
}

/// With `--duplex` and `--bleed-through remove` and no page geometry: each
/// sheet's show-through removed from the pages the readers read
/// ([`super::place::clean_pair`], up to [`super::place::MAX_THREADS`]
/// sheets at once): an image whose face changed is replaced by its cleaned
/// page, its file's bytes kept in the result. One `show-through:` line per
/// sheet.
fn clean_pages(args: &Args, images: &mut [Vec<u8>], err: &mut dyn Write) -> Scanned {
    let mut scanned: Scanned = vec![None; images.len()];
    if !args.duplex || args.bleed_through != bleed::Setting::Remove {
        return scanned;
    }
    let starts: Vec<usize> = (0..images.len().saturating_sub(1)).step_by(2).collect();
    for chunk in starts.chunks(super::place::MAX_THREADS) {
        let outcomes: Vec<_> = std::thread::scope(|scope| {
            let jobs: Vec<_> = chunk
                .iter()
                .map(|&i| {
                    let (front, back) = (&images[i], &images[i + 1]);
                    scope.spawn(move || super::place::clean_pair(front, back, args.dpi))
                })
                .collect();
            jobs.into_iter()
                .map(|j| {
                    j.join()
                        .unwrap_or_else(|_| Err("the show-through removal panicked".to_owned()))
                })
                .collect()
        });
        for (&i, outcome) in chunk.iter().zip(outcomes) {
            let which = format!("pages {} and {}", i + 1, i + 2);
            match outcome {
                Ok((report, pages)) => {
                    say_cleaned(err, &which, &Ok(report));
                    for (k, page) in pages.into_iter().enumerate() {
                        if let Some(page) = page {
                            scanned[i + k] = Some(std::mem::replace(&mut images[i + k], page));
                        }
                    }
                }
                Err(why) => say_cleaned(err, &which, &Err(why)),
            }
        }
    }
    scanned
}

/// The pages the PDF's pictures are made from: `images` (the pages the
/// pipeline read, turned upright as `pages` say) with each page whose
/// show-through was removed for the readers (`scanned[k]` its page as
/// scanned) replaced by its page as scanned, turned as the cleaned page
/// was (its file's tag, then the page's turn): the picture never shows the
/// removal, and the words lie on it where they lie on the page read. A page
/// whose turned copy cannot be made keeps the page read, and is said.
pub(crate) fn picture_pages(
    images: &mut [Vec<u8>],
    scanned: Scanned,
    pages: &[PreparedPage],
    err: &mut dyn Write,
) {
    for (k, raw) in scanned.into_iter().enumerate() {
        let Some(raw) = raw else { continue };
        let Some(image) = images.get_mut(k) else {
            continue;
        };
        let turn = pages
            .get(k)
            .and_then(|p| p.summary.orientation)
            .map_or(orient::Turn::None, |o| o.turn);
        if turn == orient::Turn::None {
            *image = raw;
            continue;
        }
        let to = orient::stored_orientation(&raw).then(turn);
        match orient::turned_copy(&raw, to) {
            Some(turned) => *image = turned,
            None => {
                let _ = writeln!(
                    err,
                    "page {}: the page as scanned could not be turned; its picture is the page \
                     with the show-through removed",
                    k + 1
                );
            }
        }
    }
}

fn run_checked(
    args: &Args,
    err: &mut dyn Write,
    recognize: Recognize<'_>,
    images: &mut [Vec<u8>],
    started: Instant,
) -> Result<(), RunError> {
    // Each sheet on its page first: everything after reads the pages, the
    // readers with the show-through removed.
    let (originals, scanned) = if args.page_geometry == PageGeometry::Mac {
        place_pages(args, images, err)
    } else {
        (Vec::new(), clean_pages(args, images, err))
    };
    let settings = PageSettings {
        readers: &args.readers,
        tiebreaks: &args.tiebreaks,
        tiebreak_context: args.tiebreak_context,
        tiebreak_omissions: args.tiebreak_omissions,
        workers: args.workers,
        dpi: args.dpi,
        // Raw readings are held only to be written out.
        keep_readings: args.dump_readings.is_some(),
        show_text: args.show_text,
        stop: None,
        orientation: args.orientation,
        recover_missed: args.recover_missed,
        bleed_through: (args.duplex && args.bleed_through == bleed::Setting::Remove)
            .then(|| bleed::Pairing::consecutive(images.len())),
    };
    let pages = prepare_pages(images, recognize, &settings, err)?;
    // The pictures are made from the pages as scanned.
    picture_pages(images, scanned, &pages, err);

    for (path, page) in args.pages.iter().zip(&pages) {
        if args.show_text {
            let _ = writeln!(err, "{}: {}", path.display(), page.summary.with_text());
        } else {
            let _ = writeln!(err, "{}: {}", path.display(), page.summary);
        }
    }

    if let Some(dir) = &args.dump_readings {
        dump_readings(dir, &pages)?;
    }

    let mut staged =
        Staging::create_beside(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let reports = write_document(
        &mut staged,
        images,
        &originals,
        &pages,
        args.dpi,
        args.strict,
        &args.out,
        // Not a scan made by a job: titled `Scan`, dated now.
        Metadata::untitled_now(),
        Pictures {
            level: args.pdf_images,
            edge: args.pdf_edges,
            workers: args.workers,
            stop: None,
            read: &pageimage::verify::read_by_vision,
        },
        err,
    )?;

    // The sidecar first: publishing the PDF is the last step.
    let sidecar = match &args.expected {
        Some(path) => {
            let doc = expected_json(&pages, &reports, args.dpi, args.show_text);
            let bytes = serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?;
            let mut file =
                Staging::create_beside(path).map_err(|e| format!("{}: {e}", path.display()))?;
            file.file()
                .write_all(&bytes)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            file.publish(path).map_err(|e| e.to_string())?;
            Some(path)
        }
        None => None,
    };
    staged.publish(&args.out).map_err(|e| {
        if let Some(path) = sidecar {
            // The sidecar is this run's own file; without its PDF it is litter.
            let _ = fs::remove_file(path);
        }
        e.to_string()
    })?;
    let _ = writeln!(
        err,
        "{}: {} pages in {:.1} s",
        args.out.display(),
        pages.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The reader's label as it appears in a dump file name: characters other
/// than letters, digits, `-` and `.` become `_`.
fn file_label(label: &str) -> String {
    label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Write each successful reading's raw text to
/// `DIR/page-N-rK-READER.txt` for a whole-page reading, and to
/// `DIR/page-N-rK-READER-block-B.txt` for the reading of layout block `B`
/// (`N` from 1; `K` from 1, the reader's position among the `--reader`
/// options, so two readers whose labels differ only in characters the file
/// name replaces cannot collide; `B` the block's position in layout order
/// from 0, as in the summary; characters of the reader's label other than
/// letters, digits, `-` and `.` become `_`).
///
/// `DIR` is created owner-only if it does not exist and must otherwise be an
/// empty directory; every file is created exclusively with mode 0600, so a
/// stale or foreign file is never overwritten or followed.
///
/// # Errors
/// A message naming the path that could not be written.
pub fn dump_readings(dir: &Path, pages: &[PreparedPage]) -> Result<(), String> {
    publish::create_fresh_private_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (n, page) in pages.iter().enumerate() {
        // Readers in the order of the summary; any not listed there follow in
        // order of first appearance.
        let mut order: Vec<&str> = page
            .summary
            .readers
            .iter()
            .map(|r| r.reader.as_str())
            .collect();
        for outcome in &page.readings {
            if !order.contains(&outcome.reader.as_str()) {
                order.push(&outcome.reader);
            }
        }
        for outcome in &page.readings {
            let Ok(text) = &outcome.result else { continue };
            let index = order
                .iter()
                .position(|r| *r == outcome.reader)
                .map_or(0, |i| i + 1);
            let label = file_label(&outcome.reader);
            let name = match outcome.block {
                Some(block) => format!("page-{}-r{index}-{label}-block-{block}.txt", n + 1),
                None => format!("page-{}-r{index}-{label}.txt", n + 1),
            };
            let path = dir.join(name);
            publish::create_private_file(&path)
                .and_then(|mut file| file.write_all(text.as_bytes()))
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    Ok(())
}

/// What [`prepare_pages`] needs besides the images: the page pipeline's
/// settings, shared by `scand process` and `scand scan`. One field per
/// option, so the switches are separate booleans.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct PageSettings<'a> {
    pub readers: &'a [Box<dyn Reader>],
    pub tiebreaks: &'a [Box<dyn Reader>],
    pub tiebreak_context: Context,
    /// [`tiebreak::Options::ask_lone_omissions`].
    pub tiebreak_omissions: bool,
    pub workers: usize,
    pub dpi: f64,
    /// Hold the readers' raw text (only to write it out).
    pub keep_readings: bool,
    pub show_text: bool,
    /// The daemon's stop flag: once set, no new engine batch starts and the
    /// engine request in flight is given up ([`super::prepare_stoppable`]),
    /// and no further tiebreak call is made
    /// ([`tiebreak::run_stoppable`]).
    pub stop: Option<&'a std::sync::atomic::AtomicBool>,
    /// What to do about each page's orientation (`--orientation`).
    pub orientation: orient::Setting,
    /// Add the words Vision missed (`--recover-missed`).
    pub recover_missed: bool,
    /// Remove bleed-through ([`crate::bleed`]): which pages are the two
    /// sides of one sheet; `None` with the step off.
    pub bleed_through: Option<bleed::Pairing>,
}

/// Recognise every page upright ([`orient::recognize_upright`]), correct it,
/// then settle the readers' disputes with the tiebreaker tiers (one
/// `tiebreak request:` line each on `err`). The step of a run before the PDF
/// is written. Each page that was turned has its bytes in `images` replaced
/// by its turned copy (the same JPEG data, with an orientation tag that turns
/// it upright), so the tiebreaker and the PDF see it upright too.
///
/// # Errors
/// The pipeline's error as text; it holds document text only with
/// `show_text`. A page whose Vision read did not answer in time
/// ([`vision::VisionError::TimedOut`]) is marked as such.
pub(crate) fn prepare_pages(
    images: &mut [Vec<u8>],
    recognize: Recognize<'_>,
    settings: &PageSettings<'_>,
    err: &mut dyn Write,
) -> Result<Vec<PreparedPage>, RunError> {
    let options = Options {
        workers: settings.workers,
        dpi: settings.dpi,
        keep_readings: settings.keep_readings,
        recover_missed: settings
            .recover_missed
            .then_some(missed::reread_with_vision as missed::Reread),
        bleed_through: settings.bleed_through.clone(),
        ..Options::default()
    };
    let turned: RefCell<Vec<Option<Arc<Vec<u8>>>>> = RefCell::default();
    // The tiebreaker cuts its word pictures after the run: from the pages
    // with their bleed-through painted out, where there are any.
    let tiebreaking = !settings.tiebreaks.is_empty();
    let prepared = prepare_painted(
        images,
        || {
            let recognition = orient::recognize_upright(images, settings.orientation, recognize);
            turned.replace(recognition.turned.clone());
            recognition
        },
        settings.readers,
        &options,
        &ImageIoCutter,
        settings.stop,
        tiebreaking,
    );
    // The pipeline has dropped its share of the turned copies: taking them
    // out of their `Arc`s does not copy them.
    for (image, copy) in images.iter_mut().zip(turned.into_inner()) {
        if let Some(copy) = copy {
            *image = Arc::try_unwrap(copy).unwrap_or_else(|shared| (*shared).clone());
        }
    }
    // One line per engine request of the run, whatever became of the run:
    // the servers' phase timings, numbers only.
    for reader in settings.readers {
        let lines = catch_unwind(AssertUnwindSafe(|| reader.take_timings())).unwrap_or_default();
        for line in lines {
            let _ = writeln!(err, "{line}");
        }
    }
    let (mut pages, painted, times) = prepared.map_err(|e| RunError {
        message: if settings.show_text {
            e.reveal().to_string()
        } else {
            e.to_string()
        },
        vision_timeout: matches!(&e, super::PipelineError::Vision { error, .. } if error.is_timeout()),
    })?;
    let counts = orient::Counts::of(pages.iter().filter_map(|p| p.summary.orientation.as_ref()));
    let _ = writeln!(err, "{counts}");
    let _ = writeln!(err, "{times}");

    // The disputes of the whole document go to the tiebreaker tiers, if any
    // were asked for. With none, nothing is sent anywhere.
    if tiebreaking {
        // Each page as shown, painted where its bleed-through was removed;
        // the PDF keeps `images` as they are.
        let pictures: Vec<&[u8]> = images
            .iter()
            .enumerate()
            .map(|(page, image)| {
                painted
                    .get(page)
                    .and_then(Option::as_deref)
                    .unwrap_or(image.as_slice())
            })
            .collect();
        let report = tiebreak::run_stoppable(
            &mut pages,
            &pictures,
            settings.tiebreaks,
            &ImageIoCutter,
            &tiebreak::Options {
                context: settings.tiebreak_context,
                ask_lone_omissions: settings.tiebreak_omissions,
                ..tiebreak::Options::default()
            },
            settings.stop,
        );
        for request in &report.requests {
            let _ = writeln!(err, "tiebreak request: {request}");
        }
    }
    Ok(pages)
}

/// Write the PDF into `staged`, report on `err` the words Vision found that
/// the text layer lacks (as `label`'s pages), and with `strict` refuse a
/// document that lacks any. The document carries `metadata`
/// ([`crate::pdf::meta`]). A page whose sheet [`crate::geometry`] placed
/// has its scanner's JPEG and placement in `originals` (empty: no page was
/// placed): stored as received, the page shows that JPEG placed
/// ([`super::write_pdf_placed`]). Nothing is published here: dropping
/// `staged` removes the file.
///
/// # Errors
/// The writer's error, or the `--strict` refusal, as text.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_document(
    staged: &mut Staging,
    images: &[Vec<u8>],
    originals: &[Option<super::Original>],
    pages: &[PreparedPage],
    dpi: f64,
    strict: bool,
    label: &Path,
    metadata: Metadata,
    pictures: Pictures<'_>,
    err: &mut dyn Write,
) -> Result<Vec<crate::pdf::PageReport>, String> {
    let stored = store_pictures(images, originals, pages, dpi, pictures, label, err);
    let clock = Instant::now();
    let reports = write_file(staged, images, originals, &stored, pages, dpi, metadata)?;
    let _ = writeln!(
        err,
        "timings: PDF write {:.2} s",
        clock.elapsed().as_secs_f64()
    );
    say_replaced_pictures(&reports, &stored, label, err);

    // Words Vision found that the text layer lacks are said so, never
    // silently dropped. `--strict` makes them an error, before anything is
    // published (the staging file goes away with `staged`).
    let missing = omissions(pages, &reports);
    for o in &missing {
        // A page where only added words are missing has only the line below.
        if o.words > 0 || o.lines_skipped > 0 {
            let _ = writeln!(
                err,
                "{}: page {}: {} {} the text layer ({} lines refused by the writer)",
                label.display(),
                o.page + 1,
                o.words,
                if o.words == 1 {
                    "word is missing from"
                } else {
                    "words are missing from"
                },
                o.lines_skipped
            );
        }
        if o.added > 0 {
            // An added word the writer could not place is not one of
            // Vision's; it is said, and `--strict` does not count it.
            let _ = writeln!(
                err,
                "{}: page {}: {} added {} not written",
                label.display(),
                o.page + 1,
                o.added,
                if o.added == 1 {
                    "word was"
                } else {
                    "words were"
                }
            );
        }
    }
    let total: usize = missing.iter().map(|o| o.words).sum();
    if strict && total > 0 {
        return Err(format!(
            "--strict: {total} {} the text layer; nothing was published",
            if total == 1 {
                "word is missing from"
            } else {
                "words are missing from"
            }
        ));
    }
    Ok(reports)
}

/// Say on `err` each page of `label` whose stored picture (`stored`) the PDF
/// writer refused, so that the scan as received was written instead, or
/// whose scanner's JPEG it refused to place, so that the rendered page was
/// written instead ([`crate::pdf::PageReport::picture_replaced`]), and how
/// many: page numbers and levels only.
fn say_replaced_pictures(
    reports: &[crate::pdf::PageReport],
    stored: &[pageimage::Stored],
    label: &Path,
    err: &mut dyn Write,
) {
    let mut replaced = 0;
    for (page, (report, stored)) in reports.iter().zip(stored).enumerate() {
        if !report.picture_replaced {
            continue;
        }
        replaced += 1;
        // A page stored as received is replaced only when the placement of
        // its scanner's JPEG was refused: the rendered page was written.
        let _ = if *stored == pageimage::Stored::Original {
            writeln!(
                err,
                "{}: page {}: the PDF writer refused the placement of the scanner's JPEG; \
                 wrote the rendered page",
                label.display(),
                page + 1
            )
        } else {
            writeln!(
                err,
                "{}: page {}: the PDF writer refused the {} picture; wrote the scan as received",
                label.display(),
                page + 1,
                stored.level()
            )
        };
    }
    if replaced > 0 {
        let _ = writeln!(
            err,
            "page pictures: {replaced} refused by the PDF writer and written as the scan"
        );
    }
}

/// How the pages' pictures are stored: the level asked for
/// (`--pdf-images`), the inks' edges (`--pdf-edges`), the run's reader
/// worker count, which bounds the encoding threads ([`pageimage::workers`]),
/// the daemon's stop flag (once set, the pages not yet stored keep their
/// scans), and the reader of the drawings for the reading check (Vision,
/// [`pageimage::verify::read_by_vision`], in a run; a fake in tests).
#[derive(Clone, Copy)]
pub(crate) struct Pictures<'a> {
    pub level: pageimage::Level,
    pub edge: pageimage::Edge,
    pub workers: usize,
    pub stop: Option<&'a std::sync::atomic::AtomicBool>,
    pub read: pageimage::ReadDrawings<'a>,
}

/// The settings, without the reader.
impl std::fmt::Debug for Pictures<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pictures")
            .field("level", &self.level)
            .field("edge", &self.edge)
            .field("workers", &self.workers)
            .field("stop", &self.stop)
            .finish_non_exhaustive()
    }
}

/// Store each page's picture at the level asked for, with the fidelity
/// guard's fallbacks and the reading check ([`pageimage::encode_pages`]);
/// say on `err` each page that fell back (as `label`'s page, with the
/// guard's numbers) and one line of counts for the run. Nothing of the
/// pages' content is said.
#[allow(clippy::too_many_arguments)]
fn store_pictures(
    images: &[Vec<u8>],
    originals: &[Option<super::Original>],
    pages: &[PreparedPage],
    dpi: f64,
    pictures: Pictures<'_>,
    label: &Path,
    err: &mut dyn Write,
) -> Vec<pageimage::Stored> {
    if pictures.level == pageimage::Level::Original {
        return vec![pageimage::Stored::Original; images.len()];
    }
    let clock = Instant::now();
    let scans: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    // What the scan as received puts in the PDF: a placed page's scanner
    // JPEG, else the page's own.
    let received: Vec<usize> = if originals.is_empty() {
        Vec::new()
    } else {
        images
            .iter()
            .zip(originals)
            .map(|(image, original)| original.as_ref().map_or(image.len(), |o| o.jpeg.len()))
            .collect()
    };
    let lines: Vec<&[crate::pdf::Line]> = pages.iter().map(|p| p.lines.as_slice()).collect();
    let expected: Vec<Vec<pageimage::verify::Expected>> =
        pages.iter().map(PreparedPage::expected_words).collect();
    let encoded = pageimage::encode_pages(&pageimage::Job {
        scans: &scans,
        received: &received,
        lines: &lines,
        expected: &expected,
        dpi,
        level: pictures.level,
        edge: pictures.edge,
        workers: pageimage::workers(pictures.workers),
        stop: pictures.stop,
        read: Some(pictures.read),
    });
    for (page, e) in encoded.iter().enumerate() {
        for fallback in &e.fallbacks {
            let _ = writeln!(
                err,
                "{}: page {}: {fallback}; that try was not kept; stored in the end: {}",
                label.display(),
                page + 1,
                e.stored.level()
            );
        }
        let weighed = e
            .inconclusive
            .map(|w| w.to_string())
            .or_else(|| e.reads_better.map(|w| w.to_string()));
        if let Some(why) = weighed {
            let _ = writeln!(
                err,
                "{}: page {}: {why}; stored {}",
                label.display(),
                page + 1,
                e.stored.level()
            );
        }
        if e.unread {
            let _ = writeln!(
                err,
                "{}: page {}: not read back (Vision read none of the drawings); stored {}",
                label.display(),
                page + 1,
                e.stored.level()
            );
        }
    }
    let mut summary = pageimage::Summary::of(
        &encoded,
        &scans,
        pictures.edge,
        clock.elapsed().as_secs_f64(),
    );
    if !received.is_empty() {
        summary.bytes_before = received.iter().sum();
    }
    let _ = writeln!(err, "{summary}");
    encoded.into_iter().map(|e| e.stored).collect()
}

/// Write the PDF into the staging file and return the writer's reports.
fn write_file(
    staged: &mut Staging,
    images: &[Vec<u8>],
    originals: &[Option<super::Original>],
    stored: &[pageimage::Stored],
    pages: &[PreparedPage],
    dpi: f64,
    metadata: Metadata,
) -> Result<Vec<crate::pdf::PageReport>, String> {
    let shown = staged.path().display().to_string();
    let (mut sink, reports) = super::write_pdf_placed(
        BufWriter::new(staged.file()),
        images,
        originals,
        stored,
        pages,
        dpi,
        metadata,
    )
    .map_err(|e| e.to_string())?;
    sink.flush().map_err(|e| format!("{shown}: {e}"))?;
    Ok(reports)
}

#[cfg(test)]
mod tests;
