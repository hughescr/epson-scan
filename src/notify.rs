//! Telling the owner what happened.
//!
//! One small trait, [`Notifier`], two implementations: [`LogNotifier`] (a
//! line in the log, always on) and [`MacNotifier`] (a macOS user
//! notification through `osascript`, opt-in with `--notify`). The text of a
//! notice is fixed and chosen from what happened ([`Notice::text`]); the only
//! variable part is the published document's file name. Never document
//! text, with one exception: a file name a model wrote from the document
//! (`--name-model`) is shown in the opt-in macOS notification, and the log
//! line shows [`HIDDEN_NAME`] in its place ([`Notice::log_text`]).
//! A notification is shown on the lock screen.
//!
//! `DESIGN.md` notes that real notifications may need an app bundle; this is
//! the `osascript` stand-in until then, and nothing here builds a bundle.

use std::io;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::daemon::Log;
pub use crate::scan::outcome::HIDDEN_NAME;
use crate::trigger::NotifyReason;

/// Something worth telling the owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Notice {
    /// The state machine asked for a notification.
    Trigger(NotifyReason),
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
            Self::Trigger(_) => "Scan failed",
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

/// Runs `osascript` with these arguments.
pub type RunOsascript = Box<dyn FnMut(&[String]) -> io::Result<()> + Send>;

/// Posts a macOS user notification through `osascript`.
pub struct MacNotifier {
    run: RunOsascript,
    log: Arc<dyn Log>,
}

impl MacNotifier {
    #[must_use]
    pub fn new(run: RunOsascript, log: Arc<dyn Log>) -> Self {
        Self { run, log }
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
        let args = osascript_args(notice.title(), &notice.text());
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
