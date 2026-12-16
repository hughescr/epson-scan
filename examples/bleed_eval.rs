//! Measurement driver for the bleed-through step ([`scand::bleed`],
//! [`scand::pipeline::sheets`]) and the show-through blank check
//! ([`scand::blank::show_through`]).
//!
//! ```text
//! bleed_eval [--dpi N] [--truth] [--no-paint] [--features FILE.tsv]
//!            FRONT.jpg BACK.jpg [FRONT.jpg BACK.jpg ...]
//! ```
//!
//! Reads every image with Vision once, then clears each sheet exactly as a
//! run does ([`sheets::clear_sheet`]: the same size and resolution gates,
//! the same rule, the same paint with the real cutter, the same check that
//! every removed word's place was painted) and prints, per side, counts
//! only: Vision's words, the words judged bleed-through, the words removed,
//! and the time taken. Nothing read from a page is printed, so it may be run
//! on private scans. `--no-paint` clears as a run with no reader does
//! (nothing painted); the show-through check, which always paints, is then
//! not measured. A pair with a side Vision could not read is skipped; the
//! failed reads and the skipped pairs are counted apart.
//!
//! The images are used as given: the removal of show-through from page
//! pixels ([`scand::showthrough`]) and the joint decision on a duplex sheet
//! ([`scand::sheetblank`]), which a run applies so that these steps read the
//! cleaned page, are not run here.
//!
//! With `--truth`, each image has an `IMAGE.ink.png` beside it (written by
//! `synth duplex`: per pixel 0 where the side's own print or mark is, 128
//! where only the other side's print or mark is, 255 elsewhere) and an
//! `IMAGE.truth.json`; a missing or malformed one ends the run with an
//! error. Each Vision word is labelled by the ink in its box: `mixed` if it
//! holds at least 8 pixels of its own print and at least 8 of the other
//! side's, `real` if it holds at least 8 of its own print, `bleed` if at
//! least 8 of the other side's, else `noise`. A removed `real` or `mixed`
//! word is a real loss. The table gives each class in total, removed and
//! left. Two outcome measures follow: page survival (the sides the blank
//! check of `scand scan` would drop, with `--blank-check ocr`: a pixel-rule
//! candidate on which Vision found no words; and how many of those hold
//! print of their own) and the readers' view after the paint (the side's own
//! print pixels that were painted, and the `real` and `mixed` words that
//! lost any of them; the other side's show-through pixels that were
//! painted, of all of them).
//!
//! Every sheet is also put through the blank check of `--blank-check
//! show-through` as `scand scan` does it ([`show_through`]: the pixel rule
//! and its pre-check, Vision's words, the sheet gate
//! [`show_through::judgeable`], the sheet cleared once by
//! [`show_through::clear`], each side decided by [`show_through::check_side`]
//! with its own-mark guard ([`show_through::Cleared::own_marks`]) and the
//! pixel rule on the painted page, and the sheet guards of
//! [`show_through::drops`]), with the default thresholds; and, to show what
//! the guard does, `show-through` without it. The time the guard takes
//! (single-threaded; nothing else runs meanwhile) and the wall and CPU time
//! (`ps`) of Vision's reads are printed. With `--truth`, from
//! `IMAGE.truth.json`:
//!
//! - per bleed strength, the blank backs (no print of their own) and the
//!   printed sides, how many of each each mode drops, and why the blank
//!   backs that `show-through` keeps are kept;
//! - per mark (a stamped word, or pen strokes that are no text), where it
//!   lies against the other side's print (over it, near it, on bare paper)
//!   and its contrast, the marked backs (blank paper with one faint mark of
//!   their own, `synth duplex`): how many Vision read a word of the mark on,
//!   and how many each mode drops; then every marked back `show-through`
//!   with the guard still drops, and what let it go (the plain blank check,
//!   or the guard's largest group and the checks after it);
//! - what the paint did to the marks.
//!
//! `--features FILE` writes one row per judged word: its label and the
//! rule's measurements (no text, no boxes).
//!
//! `BLEED_NCC`, `BLEED_PEAK`, `BLEED_RATIO`, `BLEED_SOURCE`, `BLEED_SEARCH`,
//! `BLEED_MARGIN`, `BLEED_REST`, `BLEED_BLOB_LEVEL` and `BLEED_BLOB`
//! override the rule's thresholds for the step's own measurement; the
//! show-through check uses the defaults, as `scand` does.

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use scand::blank::{self, show_through};
use scand::bleed::Params;
use scand::imageio::{DecodedImage, PixelRect};
use scand::layout;
use scand::orient::Turn;
use scand::pipeline::crop::{ImageIoCutter, Run};
use scand::pipeline::sheets::{self, SideInput};
use scand::vision;

fn param(name: &str, default: f64) -> f64 {
    env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Whether the blank check's pixel rule makes the image a blank candidate,
/// and whether it may be blank apart from show-through, as `scand scan`
/// judges it (default threshold).
fn pixel_verdict(bytes: &[u8]) -> Result<(bool, bool), String> {
    let image = DecodedImage::decode(bytes).map_err(|e| e.to_string())?;
    let thumb = image
        .thumbnail_gray(blank::THUMB_SIDE)
        .map_err(|e| e.to_string())?;
    let params = blank::Params::default();
    Ok((
        blank::assess(&thumb, &params).is_blank(),
        show_through::may_be_show_through(&thumb, &params),
    ))
}

/// What `synth duplex` wrote beside an image (`IMAGE.truth.json`).
struct Truth {
    /// The bleed strength, as text.
    strength: String,
    /// What the side is.
    kind: Kind,
}

/// What a side of the synthetic set is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Blank paper.
    Blank,
    /// Blank paper with one faint mark of its own.
    Marked(Mark),
    /// A printed page: plain, faded to 0.3 contrast, or light grey text.
    Printed,
    Faded,
    Grey,
}

/// A mark of a back's own.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Mark {
    /// A stamped word (text), or pen strokes (no text).
    text: bool,
    /// Where it lies against the other side's print.
    place: Place,
    /// Grey levels below the paper where its ink is full.
    contrast: u64,
}

/// Where a mark lies against the other side's print seen from behind.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
    /// At least a fifth of its ink within 3 px of that print.
    OverPrint,
    /// Some of its ink within 12 px of it, under a fifth within 3 px.
    Near,
    /// None of its ink within 12 px of it.
    Bare,
}

impl Mark {
    fn kind(self) -> &'static str {
        if self.text { "stamp" } else { "strokes" }
    }

    fn place(self) -> &'static str {
        match self.place {
            Place::OverPrint => "over print",
            Place::Near => "near print",
            Place::Bare => "bare paper",
        }
    }
}

impl Truth {
    /// The truth record of the image at `path`.
    ///
    /// # Errors
    /// A missing, unreadable or malformed record, or one without a field
    /// the tables need.
    fn read(path: &Path) -> Result<Self, String> {
        let mut name = path.as_os_str().to_owned();
        name.push(".truth.json");
        let name = PathBuf::from(name);
        let shown = name.display();
        let text = fs::read_to_string(&name).map_err(|e| format!("{shown}: {e}"))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{shown}: {e}"))?;
        let strength = v
            .get("strength")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| format!("{shown}: no strength"))?;
        let page = match v.get("page") {
            Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(p)) => Some(p.as_str()),
            _ => return Err(format!("{shown}: no page")),
        };
        let faded = v
            .get("faded")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(|| format!("{shown}: no faded"))?;
        let kind = match v.get("marks") {
            Some(serde_json::Value::Null) => match page {
                None => Kind::Blank,
                Some("grey_text") => Kind::Grey,
                Some(_) if faded => Kind::Faded,
                Some(_) => Kind::Printed,
            },
            Some(m) => {
                let field = |key: &str| {
                    m.get(key).ok_or_else(|| {
                        format!("{shown}: marks without {key} (regenerate with `synth duplex`)")
                    })
                };
                let contrast = field("contrast")?
                    .as_u64()
                    .ok_or_else(|| format!("{shown}: marks.contrast"))?;
                let text = match field("kind")?.as_str() {
                    Some("stamp") => true,
                    Some("strokes") => false,
                    _ => return Err(format!("{shown}: marks.kind")),
                };
                let over = field("over_print")?
                    .as_f64()
                    .ok_or_else(|| format!("{shown}: marks.over_print"))?;
                let bare = field("bare")?
                    .as_bool()
                    .ok_or_else(|| format!("{shown}: marks.bare"))?;
                let place = if bare {
                    Place::Bare
                } else if over >= 0.2 {
                    Place::OverPrint
                } else {
                    Place::Near
                };
                if page.is_some() {
                    return Err(format!("{shown}: a marked side with a page"));
                }
                Kind::Marked(Mark {
                    text,
                    place,
                    contrast,
                })
            }
            None => return Err(format!("{shown}: no marks")),
        };
        Ok(Self {
            strength: format!("{strength:.2}"),
            kind,
        })
    }
}

/// The blank-check modes measured on the show-through check: `show-through`
/// with the own-mark guard as `scand` has it, and without it.
const MODES: [&str; 2] = ["show-through", "show-through, no guard"];

/// Whether each mode of [`MODES`] has the guard.
const GUARDED: [bool; 2] = [true, false];

/// What the guard found on one side.
struct Guard {
    /// Its verdict: a mark of the side's own, none, or why it could not be
    /// measured.
    marks: Result<bool, String>,
    /// The largest groups at the guard's level, with the strength fitted,
    /// when it was measured.
    measured: Option<(show_through::guard::Groups, f32)>,
}

/// What the show-through modes do with one sheet's two sides (front, back).
struct Modes {
    /// Per mode of [`MODES`], per side: `Some(true)` dropped as blank (the
    /// pixel rule, no words), `Some(false)` dropped as blank apart from
    /// show-through, `None` kept.
    out: [[Option<bool>; 2]; 2],
    /// Per mode, per side: the check, if the side was judged.
    checks: [[Option<show_through::Check>; 2]; 2],
    /// The sides dropped as blank (the pixel rule, no words).
    plain: Vec<usize>,
    /// The sheet as [`show_through::clear`] cleared it, if it was cleared.
    cleared: Option<show_through::Cleared>,
    /// Per side, the guard, if a mode asked it.
    guard: [Option<Guard>; 2],
}

impl Modes {
    /// Mode `m`'s drops from its checks ([`show_through::drops`]).
    fn decide(&mut self, m: usize) {
        let judged: Vec<show_through::Judged> = (0..2)
            .filter_map(|k| {
                self.checks[m][k].clone().map(|check| show_through::Judged {
                    side: k,
                    partner: 1 - k,
                    check,
                })
            })
            .collect();
        let dropped = show_through::drops(&judged, &self.plain);
        for (k, slot) in self.out[m].iter_mut().enumerate() {
            *slot = if self.plain.contains(&k) {
                Some(true)
            } else if dropped.contains(&k) {
                Some(false)
            } else {
                None
            };
        }
    }

    /// The painted page of side `k`, if the sheet was cleared and the side
    /// painted.
    fn painted(&self, k: usize) -> Option<&[u8]> {
        self.cleared
            .as_ref()
            .and_then(|c| c.results[k].painted.as_ref())
            .map(|p| &p.bytes[..])
    }

    /// What let side `k` go under mode `m`, if it is dropped (no page text).
    fn how_dropped(&self, m: usize, k: usize) -> Option<String> {
        if self.out[m][k]? {
            return Some("the plain blank check (a pixel-rule candidate, no words)".to_owned());
        }
        let mut how = String::new();
        if let Some(Guard {
            measured: Some((groups, strength)),
            ..
        }) = &self.guard[k]
        {
            let _ = write!(
                how,
                "guard: largest group {} px painted, {} px unpainted at {} grey levels \
                 (under {}; strength {strength:.2}); ",
                groups.painted,
                groups.unpainted,
                show_through::GUARD_LEVEL,
                show_through::GUARD_GROUP
            );
        }
        how.push_str("the painted page passes the pixel rule");
        Some(how)
    }
}

/// The guard of side `k` of `cleared`, measured once into `slot` (its time
/// added to `time`).
fn guard_of<'a>(
    slot: &'a mut Option<Guard>,
    cleared: &show_through::Cleared,
    k: usize,
    params: &blank::Params,
    time: &mut Duration,
) -> &'a Guard {
    slot.get_or_insert_with(|| {
        // What `Cleared::own_marks` does, once, with the groups kept.
        let at = Instant::now();
        let residual = cleared.residual(k, params);
        let marks = residual
            .as_ref()
            .map(show_through::holds_marks)
            .map_err(Clone::clone);
        *time += at.elapsed();
        let measured = residual
            .ok()
            .map(|r| (r.largest(show_through::GUARD_LEVEL), r.relation.strength));
        Guard { marks, measured }
    })
}

/// What the show-through modes do with one sheet: the sheet gated and
/// cleared once, each side decided under each mode. The guard's time is
/// added to `guard_time`.
fn show_through_modes(
    images: [&[u8]; 2],
    pages: [&vision::Page; 2],
    dpi: f64,
    guard_time: &mut Duration,
) -> Modes {
    let params = blank::Params::default();
    let words = pages.map(|p| p.lines.iter().map(|l| l.words.len()).sum::<usize>());
    let pixels = images.map(|bytes| pixel_verdict(bytes).unwrap_or((false, false)));
    let plain: Vec<usize> = (0..2).filter(|&k| pixels[k].0 && words[k] == 0).collect();
    let wanted: Vec<usize> = (0..2)
        .filter(|&k| (pixels[k].0 || pixels[k].1) && !plain.contains(&k))
        .collect();
    let gate = show_through::judgeable(images, pages);
    let cleared = (gate.is_ok() && wanted.iter().any(|&k| words[k] > 0))
        .then(|| show_through::clear(images, pages, dpi));
    let mut modes = Modes {
        out: [[None; 2]; 2],
        checks: Default::default(),
        plain,
        cleared: None,
        guard: [None, None],
    };
    let mut passes: [Option<Result<bool, String>>; 2] = [None, None];
    for (m, guarded) in GUARDED.into_iter().enumerate() {
        for &k in &wanted {
            let check = match (&gate, &cleared) {
                (Err(why), _) => show_through::Check::NotJudged(why.clone()),
                (Ok(()), Some(cleared)) if words[k] > 0 => {
                    let guard = &mut modes.guard[k];
                    let pass = &mut passes[k];
                    show_through::check_side(
                        &cleared.results[k],
                        || {
                            if guarded {
                                guard_of(guard, cleared, k, &params, guard_time)
                                    .marks
                                    .clone()
                            } else {
                                Ok(false)
                            }
                        },
                        |bytes| {
                            pass.get_or_insert_with(|| {
                                show_through::passes_pixel_rule(bytes, &params)
                            })
                            .clone()
                        },
                    )
                }
                _ => show_through::Check::NoWords,
            };
            modes.checks[m][k] = Some(check);
        }
    }
    modes.cleared = cleared;
    for m in 0..MODES.len() {
        modes.decide(m);
    }
    modes
}

/// The CPU time this process has used so far (`ps`), if it could be read.
fn process_cpu() -> Option<Duration> {
    let out = std::process::Command::new("/bin/ps")
        .args(["-o", "time=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let mut seconds = 0.0;
    for part in text.trim().split(':') {
        seconds = seconds * 60.0 + part.parse::<f64>().ok()?;
    }
    Some(Duration::from_secs_f64(seconds))
}

/// The time Vision took to read pages: how many, wall, CPU (`None` once a
/// reading of the CPU time failed).
struct Timing {
    pages: usize,
    wall: Duration,
    cpu: Option<Duration>,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            pages: 0,
            wall: Duration::ZERO,
            cpu: Some(Duration::ZERO),
        }
    }
}

impl Timing {
    fn add(&mut self, pages: usize, wall: Duration, cpu: Option<Duration>) {
        self.pages += pages;
        self.wall += wall;
        self.cpu = self.cpu.zip(cpu).map(|(a, b)| a + b);
    }

    /// Wall and CPU seconds in all and per `per` (a count of `what`).
    fn line(&self, per: usize, what: &str) -> String {
        #[allow(clippy::cast_precision_loss)]
        let per_f = per.max(1) as f64;
        let cpu = self.cpu.map_or_else(
            || "CPU not measured".to_owned(),
            |c| {
                format!(
                    "CPU {:.1} s ({:.2} s per {what})",
                    c.as_secs_f64(),
                    c.as_secs_f64() / per_f
                )
            },
        );
        format!(
            "{} pages; wall {:.1} s ({:.2} s per {what}); {cpu}",
            self.pages,
            self.wall.as_secs_f64(),
            self.wall.as_secs_f64() / per_f
        )
    }
}

/// Per bleed strength (or per mark): the sides, and what each blank-check
/// mode drops of them.
#[derive(Default)]
struct Survival {
    sides: usize,
    /// Dropped by `ocr`.
    ocr: usize,
    /// Per mode of [`MODES`]: dropped as blank, as blank apart from
    /// show-through.
    dropped: [[usize; 2]; 2],
    /// Why the sides that `show-through` keeps are kept, by kind.
    kept: BTreeMap<&'static str, usize>,
    /// Marked backs: those on which Vision read a word over the mark.
    read: usize,
}

impl Survival {
    fn add(&mut self, ocr: bool, modes: &Modes, side: usize) {
        self.sides += 1;
        self.ocr += usize::from(ocr);
        for (m, counts) in self.dropped.iter_mut().enumerate() {
            match modes.out[m][side] {
                Some(true) => counts[0] += 1,
                Some(false) => counts[1] += 1,
                None => {}
            }
        }
        if modes.out[0][side].is_none() {
            let why = modes.checks[0][side]
                .as_ref()
                .map_or(Some("not a candidate"), show_through::Check::kept_because)
                .unwrap_or("its partner is clean too");
            *self.kept.entry(why).or_default() += 1;
        }
    }

    /// A mode's drops as `total (blank + show-through only)`.
    fn cell(&self, m: usize) -> String {
        let [plain, through] = self.dropped[m];
        format!("{} ({plain} + {through})", plain + through)
    }

    /// Every mode's cell.
    fn cells(&self) -> String {
        (0..MODES.len())
            .map(|m| self.cell(m))
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// Why the sides `show-through` keeps are kept.
    fn kept(&self) -> String {
        if self.kept.is_empty() {
            return "-".to_owned();
        }
        let kept: Vec<String> = self
            .kept
            .iter()
            .map(|(why, n)| format!("{n} {why}"))
            .collect();
        kept.join(", ")
    }
}

/// Per mark, what the paint did to the marks of the marked backs.
#[derive(Default)]
struct Marks {
    backs: usize,
    /// Backs whose page the show-through check painted (from the paint's
    /// result).
    painted: usize,
    /// Backs on which the bleed-through rule removed words of the mark
    /// (words with ink of their own), and how many words.
    removed_backs: usize,
    removed_words: usize,
}

/// The ink labels of an image (`IMAGE.ink.png`: 0 own print or mark, 128
/// the other side's, 255 none).
struct Ink {
    px: Vec<u8>,
    width: usize,
    height: usize,
}

impl Ink {
    fn read(path: &Path) -> Result<Self, String> {
        let mut name = path.as_os_str().to_owned();
        name.push(".ink.png");
        let name = PathBuf::from(name);
        let bytes = fs::read(&name).map_err(|e| format!("{}: {e}", name.display()))?;
        let decoded = DecodedImage::decode(&bytes).map_err(|e| e.to_string())?;
        let (w, h) = (decoded.width(), decoded.height());
        let gray = decoded
            .crop_gray(PixelRect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            px: gray.pixels().to_vec(),
            width: w as usize,
            height: h as usize,
        })
    }

    fn own(v: u8) -> bool {
        v < 64
    }

    fn other(v: u8) -> bool {
        (64..192).contains(&v)
    }

    /// The box of `w`, clipped, as pixel ranges.
    fn rows_cols(&self, w: &vision::Word) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let clip = |v: f64, max: usize| (v.max(0.0) as usize).min(max);
        (
            clip(w.bounds.y, self.height)..clip(w.bounds.y + w.bounds.height, self.height),
            clip(w.bounds.x, self.width)..clip(w.bounds.right(), self.width),
        )
    }

    /// The word's own-print and other-side pixels.
    fn count(&self, w: &vision::Word) -> (usize, usize) {
        let (rows, cols) = self.rows_cols(w);
        let (mut own, mut other) = (0, 0);
        for y in rows {
            for &v in &self.px[y * self.width + cols.start..y * self.width + cols.end] {
                own += usize::from(Self::own(v));
                other += usize::from(Self::other(v));
            }
        }
        (own, other)
    }

    /// The class of a word from its pixels.
    fn label(&self, w: &vision::Word) -> usize {
        match self.count(w) {
            (own, other) if own >= 8 && other >= 8 => MIXED,
            (own, _) if own >= 8 => REAL,
            (_, other) if other >= 8 => BLEED,
            _ => NOISE,
        }
    }

    /// The word's own-print pixels that `painted` (sorted runs) covers.
    fn own_painted(&self, w: &vision::Word, painted: &[Run]) -> usize {
        let (rows, cols) = self.rows_cols(w);
        let mut n = 0;
        for y in rows {
            let y32 = u32::try_from(y).unwrap_or(u32::MAX);
            let from = painted.partition_point(|r| r.y < y32);
            for r in painted[from..].iter().take_while(|r| r.y == y32) {
                let (x0, x1) = (
                    (r.x0 as usize).max(cols.start),
                    (r.x1 as usize).min(cols.end),
                );
                if x0 < x1 {
                    n += self.px[y * self.width + x0..y * self.width + x1]
                        .iter()
                        .filter(|&&v| Self::own(v))
                        .count();
                }
            }
        }
        n
    }

    /// The own-print and other-side pixels of the whole side, and those of
    /// them that `painted` covers.
    fn painted_totals(&self, painted: &[Run]) -> [usize; 4] {
        let mut t = [0; 4];
        for &v in &self.px {
            t[0] += usize::from(Self::own(v));
            t[2] += usize::from(Self::other(v));
        }
        for r in painted {
            let y = r.y as usize;
            if y >= self.height {
                continue;
            }
            let (x0, x1) = (
                (r.x0 as usize).min(self.width),
                (r.x1 as usize).min(self.width),
            );
            for &v in &self.px[y * self.width + x0..y * self.width + x1] {
                t[1] += usize::from(Self::own(v));
                t[3] += usize::from(Self::other(v));
            }
        }
        t
    }
}

/// What the show-through tables gather (`--truth`).
#[derive(Default)]
struct Tables {
    /// Per bleed strength.
    blank_backs: BTreeMap<String, Survival>,
    printed_sides: BTreeMap<String, Survival>,
    /// Per mark.
    marked_backs: BTreeMap<Mark, Survival>,
    marks: BTreeMap<Mark, Marks>,
    /// Every marked back a mode with the guard drops: the image's name, the
    /// mark, the mode, what let it go.
    let_go: Vec<(String, Mark, &'static str, String)>,
}

/// The show-through tables (`--truth`). Counts only.
fn print_tables(t: &Tables) {
    let modes: Vec<String> = MODES.iter().map(|m| format!("dropped, {m}")).collect();
    let rule = |n: usize| format!("|{}", "---|".repeat(n));
    println!(
        "| strength | blank backs | dropped, ocr | {} | blank backs {} keeps, why |",
        modes.join(" | "),
        MODES[0],
    );
    println!("{}", rule(4 + MODES.len()));
    for (strength, s) in &t.blank_backs {
        println!(
            "| {strength} | {} | {} | {} | {} |",
            s.sides,
            s.ocr,
            s.cells(),
            s.kept()
        );
    }
    println!(
        "| strength | printed sides | dropped, ocr | {} |",
        modes.join(" | ")
    );
    println!("{}", rule(3 + MODES.len()));
    for (strength, s) in &t.printed_sides {
        println!("| {strength} | {} | {} | {} |", s.sides, s.ocr, s.cells());
    }
    println!(
        "| mark | place | contrast | marked backs | mark read by Vision | dropped, ocr | {} | {} keeps, why |",
        modes.join(" | "),
        MODES[0],
    );
    println!("{}", rule(7 + MODES.len()));
    for (mark, s) in &t.marked_backs {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            mark.kind(),
            mark.place(),
            mark.contrast,
            s.sides,
            s.read,
            s.ocr,
            s.cells(),
            s.kept()
        );
    }
    println!("marked backs the guarded mode drops, and what let each go:");
    if t.let_go.is_empty() {
        println!("- none");
    }
    for (name, mark, mode, how) in &t.let_go {
        println!(
            "- {name} ({}, {}, {}): {mode}: {how}",
            mark.kind(),
            mark.place(),
            mark.contrast
        );
    }
    println!(
        "| mark | place | contrast | marked backs | painted | with words of the mark removed as show-through (words) |"
    );
    println!("{}", rule(6));
    for (mark, s) in &t.marks {
        println!(
            "| {} | {} | {} | {} | {} | {} ({}) |",
            mark.kind(),
            mark.place(),
            mark.contrast,
            s.backs,
            s.painted,
            s.removed_backs,
            s.removed_words
        );
    }
}

const REAL: usize = 0;
const MIXED: usize = 1;
const BLEED: usize = 2;
const NOISE: usize = 3;
const CLASSES: [&str; 4] = ["real", "mixed", "bleed", "noise"];

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let mut args: Vec<String> = env::args().skip(1).collect();
    let mut take = |flag: &str| -> Option<String> {
        let i = args.iter().position(|a| a == flag)?;
        args.remove(i);
        (i < args.len()).then(|| args.remove(i))
    };
    let dpi: f64 = take("--dpi").and_then(|v| v.parse().ok()).unwrap_or(300.0);
    let features = take("--features").map(PathBuf::from);
    let mut switch = |flag: &str| match args.iter().position(|a| a == flag) {
        Some(i) => {
            args.remove(i);
            true
        }
        None => false,
    };
    let with_truth = switch("--truth");
    let paint = !switch("--no-paint");
    if args.is_empty() || !args.len().is_multiple_of(2) {
        eprintln!(
            "usage: bleed_eval [--dpi N] [--truth] [--no-paint] [--features FILE] FRONT BACK ..."
        );
        return ExitCode::from(2);
    }
    let defaults = Params::default();
    let params = Params {
        min_ncc: param("BLEED_NCC", defaults.min_ncc),
        min_peak: param("BLEED_PEAK", defaults.min_peak),
        max_ratio: param("BLEED_RATIO", defaults.max_ratio),
        min_source_contrast: param("BLEED_SOURCE", defaults.min_source_contrast),
        search: param("BLEED_SEARCH", defaults.search),
        margin: param("BLEED_MARGIN", defaults.margin),
        max_rest: param("BLEED_REST", defaults.max_rest),
        blob_level: param("BLEED_BLOB_LEVEL", defaults.blob_level),
        max_blob: env::var("BLEED_BLOB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(defaults.max_blob),
    };
    let paths: Vec<PathBuf> = args.iter().map(PathBuf::from).collect();
    // The truth records first: a bad one ends the run before Vision. The
    // ink labels are read side by side (a full-size image each), and a bad
    // one ends the run there.
    let labels: Vec<Option<Truth>> = if with_truth {
        let mut labels = Vec::with_capacity(paths.len());
        for path in &paths {
            match Truth::read(path) {
                Ok(truth) => labels.push(Some(truth)),
                Err(e) => {
                    eprintln!("--truth: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        labels
    } else {
        paths.iter().map(|_| None).collect()
    };
    let images: Vec<Vec<u8>> = match paths.iter().map(fs::read).collect() {
        Ok(images) => images,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let cpu_at = process_cpu();
    let read_at = Instant::now();
    let pages = vision::recognize_pages(
        &images,
        &vision::Options::default(),
        vision::DEFAULT_WORKERS,
    );
    let mut first_read = Timing::default();
    first_read.add(
        images.len(),
        read_at.elapsed(),
        cpu_at.zip(process_cpu()).map(|(a, b)| b.saturating_sub(a)),
    );
    eprintln!(
        "vision: {} images in {:.2} s",
        images.len(),
        read_at.elapsed().as_secs_f64()
    );
    let mut tsv = features.map(|p| fs::File::create(p).expect("features file"));
    if let Some(f) = tsv.as_mut() {
        let _ = writeln!(
            f,
            "pair\tside\tlabel\tbleed\tremoved\tncc\tsidelobe\town\tsource\trest\tblob\tdx\tdy\theight\townpx\totherpx"
        );
    }
    let layout = layout::Options::default();
    let settings = sheets::Settings {
        cutter: &ImageIoCutter,
        dpi,
        layout: &layout,
        params,
        paint,
    };
    // Per class: total, removed.
    let mut table = [[0_usize; 2]; 4];
    let (mut words_all, mut judged_all, mut removed_all, mut kept_unpainted) = (0, 0, 0, 0);
    let (mut sides_dropped, mut dropped_with_print, mut skipped_sides) = (0, 0, 0);
    let mut paint_totals = [0_usize; 4];
    let (mut real_touched, mut real_words) = (0, 0);
    let mut lost_own_max = 0;
    // The show-through modes: per mode, sides dropped as blank, as
    // show-through only; the time the check and the guard took; the tables.
    let mut show_through_dropped = [[0_usize; 2]; 2];
    let mut show_through_time = Duration::ZERO;
    let mut guard_time = Duration::ZERO;
    let mut tables = Tables::default();
    let mut checked_sheets = 0;
    let mut guarded_sides = 0;
    // A pair is measured only if Vision read both its sides.
    let failed_reads = pages.iter().filter(|p| p.is_err()).count();
    let both_read: Vec<usize> = (0..paths.len() / 2)
        .filter(|&pair| pages[2 * pair].is_ok() && pages[2 * pair + 1].is_ok())
        .collect();
    let skipped_pairs = paths.len() / 2 - both_read.len();
    let page = |i: usize| pages[i].as_ref().expect("read");
    if !paint {
        println!("--no-paint: the show-through check, which always paints, is not measured");
    }
    for &pair in &both_read {
        let (a, b) = (2 * pair, 2 * pair + 1);
        let modes = paint.then(|| {
            let checked_at = Instant::now();
            let modes = show_through_modes(
                [&images[a], &images[b]],
                [page(a), page(b)],
                dpi,
                &mut guard_time,
            );
            show_through_time += checked_at.elapsed();
            modes
        });
        if let Some(modes) = &modes {
            checked_sheets += usize::from(modes.cleared.is_some());
            guarded_sides += modes.guard.iter().filter(|g| g.is_some()).count();
        }
        let (front, back) = (page(a), page(b));
        let input = |i: usize, p| SideInput {
            file: &images[i],
            shown: &images[i],
            page: p,
            turn: Turn::None,
        };
        let cleared_at = Instant::now();
        let results = sheets::clear_sheet([input(a, front), input(b, back)], &settings);
        let elapsed = cleared_at.elapsed();
        for (side, (result, own)) in results.iter().zip([a, b]).enumerate() {
            let vision = if side == 0 { front } else { back };
            let words: Vec<&vision::Word> = vision.lines.iter().flat_map(|l| &l.words).collect();
            let report = &result.report;
            words_all += words.len();
            judged_all += report.judged;
            removed_all += report.removed_words;
            kept_unpainted += report.kept_unpainted;
            skipped_sides += usize::from(report.skipped.is_some());
            let mut line = format!(
                "pair {pair} side {}: words {}, judged {}, removed {}",
                side + 1,
                words.len(),
                report.judged,
                report.removed_words
            );
            if report.skipped.is_some() {
                line.push_str(", skipped");
            }
            let candidate = pixel_verdict(&images[own]).is_ok_and(|(blank, _)| blank);
            let dropped = candidate && words.is_empty();
            sides_dropped += usize::from(dropped);
            if let Some(modes) = &modes {
                for (m, counts) in show_through_dropped.iter_mut().enumerate() {
                    match modes.out[m][side] {
                        Some(true) => counts[0] += 1,
                        Some(false) => counts[1] += 1,
                        None => {}
                    }
                }
            }
            if let Some(truth) = &labels[own] {
                let ink = match Ink::read(&paths[own]) {
                    Ok(ink) => ink,
                    Err(e) => {
                        eprintln!("--truth: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let ink = &ink;
                let painted = result.painted.as_ref().map_or(&[][..], |p| &p.painted[..]);
                let mut c = [[0_usize; 2]; 4];
                for (k, w) in words.iter().enumerate() {
                    let label = ink.label(w);
                    let removed = result.removed.get(k).copied().unwrap_or(false);
                    c[label][0] += 1;
                    c[label][1] += usize::from(removed);
                    let (own_px, other_px) = ink.count(w);
                    if removed && (label == REAL || label == MIXED) {
                        lost_own_max = lost_own_max.max(own_px);
                    }
                    if label == REAL || label == MIXED {
                        real_words += 1;
                        if !removed && ink.own_painted(w, painted) > 0 {
                            real_touched += 1;
                        }
                    }
                    if let (Some(f), Some(feat)) = (
                        tsv.as_mut(),
                        result.verdicts.get(k).and_then(|v| v.features),
                    ) {
                        let _ = writeln!(
                            f,
                            "{pair}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.0}\t{:.0}\t{:.0}\t{}\t{}\t{}\t{:.1}\t{own_px}\t{other_px}",
                            side + 1,
                            CLASSES[label],
                            u8::from(result.verdicts[k].bleed),
                            u8::from(removed),
                            feat.ncc,
                            feat.side,
                            feat.own,
                            feat.source,
                            feat.rest,
                            feat.blob,
                            feat.shift.0,
                            feat.shift.1,
                            w.bounds.height
                        );
                    }
                }
                let totals = ink.painted_totals(painted);
                for (t, v) in paint_totals.iter_mut().zip(totals) {
                    *t += v;
                }
                if dropped && totals[0] > 0 {
                    dropped_with_print += 1;
                }
                for (row, add) in table.iter_mut().zip(c) {
                    row[0] += add[0];
                    row[1] += add[1];
                }
                for (name, k) in CLASSES.iter().zip(c) {
                    let _ = write!(line, "; {name} {}/{}", k[1], k[0]);
                }
                let _ = write!(
                    line,
                    "; painted own px {}, other px {} of {}",
                    totals[1], totals[3], totals[2]
                );
                if let Some(modes) = &modes {
                    let labels: Vec<usize> = words.iter().map(|w| ink.label(w)).collect();
                    let own_ink = |l: usize| l == REAL || l == MIXED;
                    let survival = match truth.kind {
                        Kind::Blank => tables
                            .blank_backs
                            .entry(truth.strength.clone())
                            .or_default(),
                        Kind::Marked(mark) => tables.marked_backs.entry(mark).or_default(),
                        Kind::Printed | Kind::Faded | Kind::Grey => tables
                            .printed_sides
                            .entry(truth.strength.clone())
                            .or_default(),
                    };
                    survival.add(dropped, modes, side);
                    // A marked back's mark read: a word with ink of its own.
                    survival.read += usize::from(labels.iter().any(|&l| own_ink(l)));
                    let cleared = modes.cleared.as_ref().map(|c| &c.results[side]);
                    let confirmed = |k: usize| {
                        cleared.is_some_and(|r| r.removed.get(k).copied().unwrap_or(false))
                    };
                    if let Kind::Marked(mark) = truth.kind {
                        let s = tables.marks.entry(mark).or_default();
                        s.backs += 1;
                        s.painted += usize::from(modes.painted(side).is_some());
                        let removed = (0..words.len())
                            .filter(|&k| own_ink(labels[k]) && confirmed(k))
                            .count();
                        if removed > 0 {
                            s.removed_backs += 1;
                            s.removed_words += removed;
                        }
                        let name = paths[own]
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        for m in (0..MODES.len()).filter(|&m| GUARDED[m]) {
                            if let Some(how) = modes.how_dropped(m, side) {
                                tables.let_go.push((name.clone(), mark, MODES[m], how));
                            }
                        }
                    }
                }
            }
            if dropped {
                line.push_str("; blank check drops it");
            }
            if let Some(modes) = &modes {
                for (m, mode) in MODES.iter().enumerate() {
                    match (modes.out[m][side], &modes.checks[m][side]) {
                        (Some(true), _) => {
                            let _ = write!(line, "; {mode} drops it as blank");
                        }
                        (Some(false), _) => {
                            let _ = write!(line, "; {mode} drops it as show-through only");
                        }
                        (None, Some(check)) => {
                            let _ = write!(
                                line,
                                "; {mode} keeps it ({})",
                                check.kept_because().unwrap_or("its partner is clean too")
                            );
                        }
                        (None, None) => {}
                    }
                }
            }
            let _ = std::io::stdout().write_all(
                format!("{line}; {:.0} ms (sheet)\n", elapsed.as_secs_f64() * 1000.0).as_bytes(),
            );
        }
    }
    println!(
        "total: words {words_all}, judged {judged_all}, removed {removed_all}, \
         kept unpainted {kept_unpainted}, sides skipped {skipped_sides}"
    );
    println!(
        "Vision: {failed_reads} failed reads of {} images; {skipped_pairs} pairs of {} skipped (a side not read)",
        paths.len(),
        paths.len() / 2
    );
    println!(
        "page survival: sides the blank check drops {sides_dropped}, with print of their own {dropped_with_print}"
    );
    if paint {
        for (mode, counts) in MODES.iter().zip(show_through_dropped) {
            println!(
                "{mode}: sides dropped as blank {}, as show-through only {}",
                counts[0], counts[1]
            );
        }
        #[allow(clippy::cast_precision_loss)]
        let per = |n: usize| guard_time.as_secs_f64() * 1000.0 / n.max(1) as f64;
        println!(
            "the show-through check: {:.1} s; {checked_sheets} sheets cleared by it; the guard: {guarded_sides} sides, {:.2} s ({:.0} ms per checked sheet, {:.0} ms per side)",
            show_through_time.as_secs_f64(),
            guard_time.as_secs_f64(),
            per(checked_sheets),
            per(guarded_sides)
        );
    }
    println!(
        "Vision, pages as scanned: {}",
        first_read.line(first_read.pages, "page")
    );
    if with_truth {
        if paint {
            print_tables(&tables);
        }
        println!("| class | total | removed | left |");
        println!("|---|---|---|---|");
        for (name, row) in CLASSES.iter().zip(table) {
            println!("| {name} | {} | {} | {} |", row[0], row[1], row[0] - row[1]);
        }
        println!(
            "real losses (removed real or mixed): {} (most own-print pixels in one: {lost_own_max})",
            table[REAL][1] + table[MIXED][1]
        );
        println!(
            "paint: own print pixels painted {} of {}; real or mixed words kept that lost own pixels to it: {real_touched} of {real_words}; other-side pixels painted {} of {}",
            paint_totals[1], paint_totals[0], paint_totals[3], paint_totals[2]
        );
    }
    ExitCode::SUCCESS
}
