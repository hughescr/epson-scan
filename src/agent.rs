//! The login job: what launchd runs at login, and its property list inside
//! `Scand.app` ([`crate::bundle`]).
//!
//! A login job (a per-user `LaunchAgent`) is a background program that
//! launchd starts at login and keeps running (`DESIGN.md` "Components"). Its
//! property list is a member of the application bundle,
//! `Contents/Library/LaunchAgents/com.rungie.scand.plist` ([`PLIST_NAME`]),
//! and the app's main program registers it with `SMAppService` each time it
//! opens (`bridge/scand-app`); nothing is written to
//! `~/Library/LaunchAgents`. The bundle is shared by every account of the
//! Mac and sealed by its signature, so the property list holds nothing of
//! one account's: the program is named relative to the bundle
//! (`BundleProgram`), and the log file as `~/…` ([`LOG_ARG`]), which the
//! daemon expands with its own `HOME` (launchd expands nothing).
//!
//! # What the property list says
//!
//! * `Label` [`LABEL`], and `AssociatedBundleIdentifiers` the bundle's own
//!   identifier, so that System Settings shows the job as Scand's.
//! * `BundleProgram` `Contents/MacOS/scand`, and `ProgramArguments` `scand
//!   daemon --log-file ~/Library/Logs/scand/scand.log`.
//! * `RunAtLoad`: start at login (and when registered).
//! * `KeepAlive` `{SuccessfulExit = false}`: start it again whenever it ends
//!   other than by a clean stop (a crash, a signal, an error exit), at most
//!   once every `ThrottleInterval` ([`THROTTLE_SECONDS`]); a clean stop
//!   (exit status 0, after `SIGTERM`) is left stopped.
//! * `ProcessType` `Interactive`: no CPU or I/O throttling. A job's reading
//!   is work the owner is waiting for; launchd's default for an agent
//!   applies "light resource limits" that throttle CPU and I/O.
//! * `LimitLoadToSessionType` `Aqua`: only in the owner's graphical login
//!   session, where the Desktop and notifications are.
//! * `ExitTimeOut` [`EXIT_TIMEOUT`]: the longest shutdown wait the
//!   configuration allows plus [`EXIT_MARGIN`] seconds, so launchd never
//!   kills a job that is still releasing the scanner, whatever an account's
//!   configuration says (the daemon ends as soon as it is done).
//!
//! No `StandardOutPath` or `StandardErrorPath`: the daemon opens the log
//! file named by `--log-file` itself, owner only, as it starts
//! ([`crate::daemon::logfile`]), so it is the file's one writer.

use std::path::{Path, PathBuf};

/// The login job's label. The bundle's identifier is the same text
/// ([`crate::bundle::BUNDLE_ID`]): launchd's labels and bundle identifiers
/// are separate names, and `SMAppService` finds the job by its property
/// list's name ([`PLIST_NAME`]), not by its label.
pub const LABEL: &str = "com.rungie.scand";

/// The property list's file name in the bundle's `Contents/Library/
/// LaunchAgents`; the main program passes it to `SMAppService.agent`.
pub const PLIST_NAME: &str = "com.rungie.scand.plist";

/// Where the logs go, below the home directory.
pub const LOGS_RELATIVE: &str = "Library/Logs/scand";

/// The log file's name (standard output and standard error share it).
pub const LOG_FILE: &str = "scand.log";

/// The log file as the property list names it: below the home directory of
/// whoever runs the job.
pub const LOG_ARG: &str = "~/Library/Logs/scand/scand.log";

/// What launchd's `ExitTimeOut` adds to the daemon's shutdown wait, in
/// seconds.
pub const EXIT_MARGIN: u64 = 30;

/// launchd's `ExitTimeOut`, in seconds: the longest shutdown wait plus the
/// margin.
pub const EXIT_TIMEOUT: u64 = crate::config::MAX_SHUTDOWN_SECONDS + EXIT_MARGIN;

/// The least time between two starts of the daemon, in seconds: a daemon
/// that cannot start (a broken configuration) is tried again twice a
/// minute, not continuously.
pub const THROTTLE_SECONDS: u64 = 30;

/// A path as text, if it is UTF-8 without control characters.
#[must_use]
pub fn usable_text(path: &Path) -> Option<&str> {
    path.to_str()
        .filter(|text| !text.chars().any(char::is_control))
}

/// `text` quoted for a POSIX shell (single quotes; a single quote inside is
/// written `'\''`).
#[must_use]
pub fn shell_quote(text: &str) -> String {
    if !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'-' | b'_'))
    {
        return text.to_owned();
    }
    format!("'{}'", text.replace('\'', "'\\''"))
}

/// The log folder below `home`.
#[must_use]
pub fn log_dir(home: &Path) -> PathBuf {
    home.join(LOGS_RELATIVE)
}

/// The log file below `home`.
#[must_use]
pub fn log_file(home: &Path) -> PathBuf {
    log_dir(home).join(LOG_FILE)
}

/// `path` with a leading `~/` replaced by `home` (the property list's
/// [`LOG_ARG`]); any other path as it is. `None` when it starts with `~/`
/// and there is no home.
#[must_use]
pub fn expand_home(path: &Path, home: Option<&Path>) -> Option<PathBuf> {
    match path.strip_prefix("~") {
        Ok(rest) => home.map(|home| home.join(rest)),
        Err(_) => Some(path.to_path_buf()),
    }
}

/// The property list, as XML text: it runs `program` (relative to the
/// bundle, `Contents/MacOS/scand`), associated with the bundle `bundle_id`.
/// Both are fixed names without characters that XML escapes.
#[must_use]
pub fn plist_xml(program: &str, bundle_id: &str) -> String {
    let name = program.rsplit('/').next().unwrap_or(program);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
         \x20   <key>Label</key>\n\
         \x20   <string>{LABEL}</string>\n\
         \x20   <key>BundleProgram</key>\n\
         \x20   <string>{program}</string>\n\
         \x20   <key>ProgramArguments</key>\n\
         \x20   <array>\n\
         \x20       <string>{name}</string>\n\
         \x20       <string>daemon</string>\n\
         \x20       <string>--log-file</string>\n\
         \x20       <string>{LOG_ARG}</string>\n\
         \x20   </array>\n\
         \x20   <key>AssociatedBundleIdentifiers</key>\n\
         \x20   <array>\n\
         \x20       <string>{bundle_id}</string>\n\
         \x20   </array>\n\
         \x20   <key>RunAtLoad</key>\n\
         \x20   <true/>\n\
         \x20   <key>KeepAlive</key>\n\
         \x20   <dict>\n\
         \x20       <key>SuccessfulExit</key>\n\
         \x20       <false/>\n\
         \x20   </dict>\n\
         \x20   <key>ThrottleInterval</key>\n\
         \x20   <integer>{THROTTLE_SECONDS}</integer>\n\
         \x20   <key>ProcessType</key>\n\
         \x20   <string>Interactive</string>\n\
         \x20   <key>LimitLoadToSessionType</key>\n\
         \x20   <string>Aqua</string>\n\
         \x20   <key>ExitTimeOut</key>\n\
         \x20   <integer>{EXIT_TIMEOUT}</integer>\n\
         </dict>\n\
         </plist>\n"
    )
}

#[cfg(test)]
pub(crate) mod tests;
