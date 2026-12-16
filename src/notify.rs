//! Telling the owner what happened.
//!
//! One small trait, [`Notifier`], two implementations: [`LogNotifier`] (a
//! line in the log, always on, for every notice but the failure-only ones)
//! and [`MacNotifier`] (a macOS user notification through `osascript`).
//! Which notices reach Notification Centre is the `notify` setting, a
//! [`NotifyMode`]:
//!
//! * [`NotifyMode::Failures`], the default: only the failure-only notices
//!   ([`Notice::Attention`], and a damaged Vision model's), each titled
//!   [`FAILURE_TITLE`] with one fixed sentence ([`Attention::text`]).
//!   Nothing in them comes from a document, a path, an error or the
//!   network: no file name, no page text, no job identifier.
//! * [`NotifyMode::Full`] (`--notify`): the full notices, whose text is
//!   fixed and chosen from what happened ([`Notice::text`]) with one
//!   variable part, the published document's file name. Never document
//!   text, with one exception: a file name a model wrote from the document
//!   (`--name-model`) is shown in the opt-in macOS notification, and the log
//!   line shows [`HIDDEN_NAME`] in its place ([`Notice::log_text`]). An
//!   outcome that needs attention and has no full notice of its own (a
//!   quarantined job, a service that could not start, a job told at a stop)
//!   is shown as its failure-only notice; one outcome is never shown twice.
//! * [`NotifyMode::Off`] (`--no-notify`): none.
//!
//! [`notification`] is the whole rule. A notification can be shown on the lock
//! screen, and macOS may hold it back (Focus, a refused permission).
//!
//! What needs attention is decided from the typed job result
//! ([`attention`]), never from the text of a notice. `DESIGN.md` notes that
//! real notifications may need an app bundle; this is the `osascript`
//! stand-in until then, and nothing here builds a bundle.

use std::io;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::daemon::Log;
use crate::daemon::jobs::is_lost;
pub use crate::scan::outcome::HIDDEN_NAME;
use crate::scan::outcome::{Document, Failure, JobResult, NoDocument, ScanEnd};
use crate::trigger::NotifyReason;

/// Which notices reach Notification Centre (the `notify` setting).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotifyMode {
    /// None (`false`, `--no-notify`).
    Off,
    /// The fixed, name-free failure notices only (`"failures"`, or no
    /// setting): the default.
    Failures,
    /// The full notices, a model-written file name included (`true`,
    /// `--notify`). Never a default.
    Full,
}

impl NotifyMode {
    /// The mode when nothing sets one.
    pub const DEFAULT: Self = Self::Failures;
}

/// The title of every failure-only notice.
pub const FAILURE_TITLE: &str = "scand";

/// What a failure-only notice says: one fixed sentence per kind of outcome
/// that needs the owner's attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attention {
    /// The job never reached the scanner, or the scanner refused it (no
    /// worker, a refused dispatch, not set up, unreachable, busy).
    CouldNotStart,
    /// An incomplete PDF was published (the scan ended early, the Stop
    /// button included).
    IncompletePdf,
    /// Every side was blank: nothing was published.
    AllBlank,
    /// The failure policy kept the pages and published nothing.
    KeptNoPdf,
    /// No usable side was scanned.
    NoPagesScanned,
    /// The scan, its processing or its publication failed otherwise (a
    /// Vision read that did not answer included).
    DidNotFinish,
    /// The worker was lost during the job: whether a PDF was published is
    /// not known.
    Interrupted,
    /// Processing was left for the next start (sent only when the job also
    /// left paper in the feeder, with the instruction to empty it).
    Paused,
    /// Start-up recovery found jobs whose processing stopped the program too
    /// many times: they are set aside and not tried again.
    Quarantined,
    /// The service's start-up failed every try.
    ServiceFailed,
    /// Apple Vision's model failed its check and the repairs: jobs are
    /// refused.
    VisionDamaged,
}

impl Attention {
    /// The notice's fixed sentence.
    #[must_use]
    pub fn text(self) -> &'static str {
        match self {
            Self::CouldNotStart => "Could not start scan. Check the scanner and scand status.",
            Self::IncompletePdf => "Incomplete PDF saved. Check for missing pages.",
            Self::AllBlank => "No PDF saved. All pages were classified as blank.",
            Self::KeptNoPdf => "Pages kept; no PDF saved.",
            Self::NoPagesScanned => "No pages scanned.",
            Self::DidNotFinish => "Scan did not finish. Check scand status.",
            Self::Interrupted => "Scan interrupted. Check for a PDF before rescanning.",
            Self::Paused => "Processing paused until restart.",
            Self::Quarantined => {
                "A scan was set aside after repeated failures. Check scand status."
            }
            Self::ServiceFailed => "The scanning service could not start. Check scand status.",
            Self::VisionDamaged => {
                "Scans are refused: Apple Vision's text model is damaged. Run scand doctor --repair."
            }
        }
    }
}

/// The instruction added when the failed job left paper in the feeder (the
/// trigger is `Blocked`).
pub const EMPTY_THE_FEEDER: &str = "Empty the feeder before reloading.";

/// A failure-only notice's body: the sentence of `what`, and the feeder
/// instruction when `blocked`.
#[must_use]
pub fn failure_text(what: Attention, blocked: bool) -> String {
    if blocked {
        format!("{} {EMPTY_THE_FEEDER}", what.text())
    } else {
        what.text().to_owned()
    }
}

/// Whether `result` only left its processing for the next start (a stop at
/// a phase boundary) after a scan that raised no error of its own: not a
/// failure. A failed scan whose processing was also left is a failure.
#[must_use]
pub fn is_deferral(result: &JobResult) -> bool {
    matches!(
        result.document,
        Document::NotPublished(NoDocument::Deferred)
    ) && matches!(
        result.scan,
        // A recovered job's earlier interruption is no new error.
        ScanEnd::Complete | ScanEnd::Failed(Failure::Interrupted)
    )
}

/// What a job's (or a recovered job's) result needs the owner to know, as a
/// failure-only notice; `None` for a complete publication (a fallback name
/// included), an empty feeder and a deferral ([`is_deferral`]).
#[must_use]
pub fn attention(result: &JobResult) -> Option<Attention> {
    if is_lost(result) {
        return Some(Attention::Interrupted);
    }
    if is_deferral(result) {
        return None;
    }
    match (&result.scan, &result.document) {
        (_, Document::Published { incomplete, .. }) => {
            incomplete.then_some(Attention::IncompletePdf)
        }
        (ScanEnd::EmptyFeeder, _) => None,
        (ScanEnd::Failed(Failure::NotStarted(_) | Failure::Unreachable(_) | Failure::Busy), _) => {
            Some(Attention::CouldNotStart)
        }
        (_, Document::NotPublished(NoDocument::AllBlank)) => Some(Attention::AllBlank),
        (_, Document::NotPublished(NoDocument::KeptByPolicy)) => Some(Attention::KeptNoPdf),
        (_, Document::NotPublished(NoDocument::NothingScanned)) => Some(Attention::NoPagesScanned),
        (
            _,
            Document::NotPublished(
                NoDocument::Failed(_) | NoDocument::VisionTimeout(_) | NoDocument::Deferred,
            ),
        ) => Some(Attention::DidNotFinish),
    }
}

/// Something worth telling the owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Notice {
    /// The state machine asked for a notification.
    Trigger(NotifyReason),
    /// The state machine asked for a notification for an end that is no
    /// failure: a job that only left its processing for the next start
    /// ([`is_deferral`]), or a dispatch that the service's stop held back.
    /// Logged as [`Notice::Trigger`] is, never shown.
    TriggerDeferred(NotifyReason),
    /// The failure-only notice of an outcome: `what` happened; `blocked`:
    /// the job left paper in the feeder and no scan starts until it is
    /// emptied; `covered`: the same outcome was also sent as a full notice
    /// that full mode shows (a publication's, a failed recovery's, or the
    /// trigger's [`Notice::Trigger`]). Not logged (the log has the job's own
    /// lines). Shown in the failure-only mode, and in full mode only when it
    /// is not `covered` ([`notification`]).
    Attention {
        what: Attention,
        blocked: bool,
        covered: bool,
    },
    /// A document was published.
    Published {
        /// The file name (without directory).
        name: String,
        pages: usize,
        incomplete: bool,
        /// The file name holds a title a model wrote: the log shows
        /// [`HIDDEN_NAME`] in its place ([`Notice::log_text`]).
        model_named: bool,
    },
    /// An interrupted job from an earlier run was finished at start-up.
    Recovered {
        name: String,
        pages: usize,
        incomplete: bool,
        model_named: bool,
    },
    /// An interrupted job from an earlier run could not be finished at
    /// start-up; its pages stay in the spool.
    RecoveryFailed,
    /// Apple Vision's compiled model failed its self-check and the repairs:
    /// jobs are refused (see [`crate::vision::health`]).
    VisionDamaged,
}

/// The longest file name shown, in characters.
const MAX_NAME_CHARS: usize = 120;

/// A file name with control characters removed and a bounded length.
fn shown(name: &str) -> String {
    name.chars()
        .filter(|c| !c.is_control())
        .take(MAX_NAME_CHARS)
        .collect()
}

fn pages_text(pages: usize) -> String {
    if pages == 1 {
        "1 page".to_owned()
    } else {
        format!("{pages} pages")
    }
}

impl Notice {
    /// The notification title.
    #[must_use]
    pub fn title(&self) -> &'static str {
        match self {
            Self::Trigger(_) | Self::TriggerDeferred(_) => "Scan failed",
            Self::Attention { .. } => FAILURE_TITLE,
            Self::Published {
                incomplete: false, ..
            } => "Scan saved",
            Self::Published {
                incomplete: true, ..
            } => "Scan saved, incomplete",
            Self::Recovered { .. } => "Scan recovered",
            Self::RecoveryFailed => "Scan not recovered",
            Self::VisionDamaged => "Scanning stopped",
        }
    }

    /// The notification body. Fixed wording; only a document's file name is
    /// ever inserted, after control characters are removed. A model-written
    /// name is shown as it is: the notification is opt-in and is where the
    /// owner learns the name.
    #[must_use]
    pub fn text(&self) -> String {
        self.body(false)
    }

    /// The body as a log line shows it: like [`Notice::text`], but a
    /// model-written file name (document text) is [`HIDDEN_NAME`].
    #[must_use]
    pub fn log_text(&self) -> String {
        self.body(true)
    }

    fn body(&self, for_log: bool) -> String {
        let name_of = |name: &str, model_named: bool| {
            if for_log && model_named {
                HIDDEN_NAME.to_owned()
            } else {
                shown(name)
            }
        };
        match self {
            Self::TriggerDeferred(reason) => Self::Trigger(*reason).body(for_log),
            Self::Attention { what, blocked, .. } => failure_text(*what, *blocked),
            Self::Trigger(NotifyReason::JobFailedPaperRemains) => {
                "The scan failed and paper is still in the feeder. \
                 Check the feeder for a jam, then try again."
                    .to_owned()
            }
            Self::Trigger(NotifyReason::JobFailedFeederEmpty) => {
                "The scan stopped early and the feeder is now empty. \
                 Check that every page was scanned."
                    .to_owned()
            }
            Self::Trigger(NotifyReason::JobFailedScannerGone) => {
                "The scanner went offline during the scan. \
                 Check that it is on and connected to the network."
                    .to_owned()
            }
            Self::Published {
                name,
                pages,
                incomplete,
                model_named,
            } => {
                let mut text = format!(
                    "{} saved, {}.",
                    name_of(name, *model_named),
                    pages_text(*pages)
                );
                if *incomplete {
                    text.push_str(" The scan is incomplete.");
                }
                text
            }
            Self::Recovered {
                name,
                pages,
                incomplete,
                model_named,
            } => {
                let mut text = format!(
                    "{} was recovered after a restart, {}.",
                    name_of(name, *model_named),
                    pages_text(*pages)
                );
                if *incomplete {
                    text.push_str(" The scan is incomplete.");
                }
                text
            }
            Self::RecoveryFailed => "A scan from an earlier run could not be finished. \
                 Its pages are kept in the spool folder."
                .to_owned(),
            Self::VisionDamaged => "Apple Vision's text model for scand is damaged and would \
                 lose text, so scans are refused and the paper stays in the feeder. \
                 Run `scand doctor --repair`."
                .to_owned(),
        }
    }
}

/// Where notices go.
pub trait Notifier {
    fn notify(&mut self, notice: &Notice);
}

/// Writes every notice to the log.
pub struct LogNotifier {
    log: Arc<dyn Log>,
}

impl LogNotifier {
    #[must_use]
    pub fn new(log: Arc<dyn Log>) -> Self {
        Self { log }
    }
}

impl Notifier for LogNotifier {
    fn notify(&mut self, notice: &Notice) {
        // A failure-only notice repeats what the job's own lines say, and is
        // sent in every mode: logged, it would claim a notification that
        // `notify` may have turned off.
        if matches!(notice, Notice::Attention { .. }) {
            return;
        }
        self.log.line(&format!(
            "notice: {}: {}",
            notice.title(),
            notice.log_text()
        ));
    }
}

/// The `osascript` argument list for one notification. The text goes in as
/// arguments of the script's `run` handler, never spliced into script
/// source, so no character of it can end a string or start a command.
#[must_use]
pub fn osascript_args(title: &str, body: &str) -> Vec<String> {
    [
        "-e",
        "on run argv",
        "-e",
        "display notification (item 1 of argv) with title (item 2 of argv)",
        "-e",
        "end run",
        "--",
    ]
    .into_iter()
    .map(str::to_owned)
    .chain([body.to_owned(), title.to_owned()])
    .collect()
}

/// The title and body Notification Centre shows for `notice` in `mode`, or
/// `None` when that mode shows nothing for it:
///
/// * `Off`: nothing.
/// * `Failures`: the failure-only notices, and a fixed failure-only text for
///   a damaged Vision model; nothing else (a publication, a trigger's
///   notice).
/// * `Full`: every full notice but [`Notice::TriggerDeferred`], and the
///   failure-only notice of an outcome that has no full notice it shows
///   (not `covered`: a quarantined job, a service that could not start, a
///   job's end told at a stop, a recovery that ended blank or kept, the
///   paused notice of a blocked feeder in place of the trigger notice it
///   holds back). So each outcome is shown once.
#[must_use]
pub fn notification(mode: NotifyMode, notice: &Notice) -> Option<(&'static str, String)> {
    match (mode, notice) {
        (NotifyMode::Failures, Notice::Attention { what, blocked, .. })
        | (
            NotifyMode::Full,
            Notice::Attention {
                what,
                blocked,
                covered: false,
            },
        ) => Some((FAILURE_TITLE, failure_text(*what, *blocked))),
        (NotifyMode::Failures, Notice::VisionDamaged) => {
            Some((FAILURE_TITLE, failure_text(Attention::VisionDamaged, false)))
        }
        (
            NotifyMode::Full,
            Notice::Attention { covered: true, .. } | Notice::TriggerDeferred(_),
        )
        | (NotifyMode::Failures | NotifyMode::Off, _) => None,
        (NotifyMode::Full, notice) => Some((notice.title(), notice.text())),
    }
}

/// Runs `osascript` with these arguments.
pub type RunOsascript = Box<dyn FnMut(&[String]) -> io::Result<()> + Send>;

/// Posts a macOS user notification through `osascript`, for the notices its
/// mode shows ([`notification`]).
pub struct MacNotifier {
    mode: NotifyMode,
    run: RunOsascript,
    log: Arc<dyn Log>,
}

impl MacNotifier {
    #[must_use]
    pub fn new(mode: NotifyMode, run: RunOsascript, log: Arc<dyn Log>) -> Self {
        Self { mode, run, log }
    }

    /// The real runner: spawns `/usr/bin/osascript` and reaps it on a
    /// helper thread, so a hung `osascript` never blocks the daemon.
    pub fn spawning() -> RunOsascript {
        Box::new(|args| {
            let mut child = Command::new("/usr/bin/osascript")
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()?;
            // Reap it off the daemon's thread, and do not wait for ever.
            std::thread::spawn(move || {
                let limit = Instant::now() + OSASCRIPT_LIMIT;
                while Instant::now() < limit {
                    if !matches!(child.try_wait(), Ok(None)) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                let _ = child.kill();
                let _ = child.wait();
            });
            Ok(())
        })
    }
}

/// How long a helper waits for `osascript` before killing it.
const OSASCRIPT_LIMIT: Duration = Duration::from_secs(15);

impl Notifier for MacNotifier {
    fn notify(&mut self, notice: &Notice) {
        let Some((title, body)) = notification(self.mode, notice) else {
            return;
        };
        let args = osascript_args(title, &body);
        if let Err(e) = (self.run)(&args) {
            // Only the error's kind: never the text.
            self.log
                .line(&format!("could not post a notification ({})", e.kind()));
        }
    }
}

/// Several notifiers, in order.
pub struct Fanout(pub Vec<Box<dyn Notifier>>);

impl Notifier for Fanout {
    fn notify(&mut self, notice: &Notice) {
        for n in &mut self.0 {
            n.notify(notice);
        }
    }
}

#[cfg(test)]
mod tests;
