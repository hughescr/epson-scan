//! The `LaunchAgent`: `scand install-agent` and `scand uninstall-agent`.
//!
//! A `LaunchAgent` is a per-user background program that launchd starts at login
//! and keeps running (`DESIGN.md` "Components"). This module writes (or
//! removes) `~/Library/LaunchAgents/<label>.plist` and tells the owner the
//! `launchctl` commands to run. It never runs `launchctl` itself.
//!
//! # Refusals
//!
//! Every path written into the plist or printed (the program, the config
//! file, the log file, the plist) must be valid UTF-8 without control
//! characters: such a path is refused, never altered. The printed
//! `launchctl` commands quote their arguments for the shell. The plist is
//! written to a uniquely named temporary file created exclusively, then
//! renamed into place. The `LaunchAgents` and log directories must be owned
//! by this user and not writable by group or others, and the log file must
//! not be a symlink. launchd's `ExitTimeOut` is the daemon's shutdown wait
//! plus [`EXIT_MARGIN`] seconds.

use std::fs::{self, DirBuilder};
use std::io::{self, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::publish::{check_private_dir, create_private_file, current_uid, sync_dir};

/// The agent's label. The design names none; this is the reverse-DNS form of
/// the project's namespace.
pub const LABEL: &str = "com.hughescr.scand";

/// Where the plist goes, below the home directory.
pub const AGENTS_RELATIVE: &str = "Library/LaunchAgents";

/// Where the logs go, below the home directory.
pub const LOGS_RELATIVE: &str = "Library/Logs/scand";

/// The log file's name (standard output and standard error share it).
pub const LOG_FILE: &str = "scand.log";

/// What the plist runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSpec {
    pub label: String,
    /// The program: this executable.
    pub exe: PathBuf,
    /// `--config FILE`, if the owner gave one.
    pub config: Option<PathBuf>,
    pub log_file: PathBuf,
    /// launchd's `ExitTimeOut`, in seconds: how long it waits after SIGTERM.
    pub exit_timeout: u64,
}

/// What launchd's `ExitTimeOut` adds to the daemon's shutdown wait, in
/// seconds.
pub const EXIT_MARGIN: u64 = 30;

/// `text` as XML character data or an attribute-free string element. The
/// text has passed [`usable_text`]: no control characters.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// A path as text, if it is UTF-8 without control characters.
fn usable_text(path: &Path) -> Option<&str> {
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

/// The plist as XML text.
#[must_use]
pub fn plist_xml(spec: &AgentSpec) -> String {
    let mut args = vec![spec.exe.to_string_lossy().into_owned(), "daemon".to_owned()];
    if let Some(config) = &spec.config {
        args.push("--config".to_owned());
        args.push(config.to_string_lossy().into_owned());
    }
    let args: String = args.iter().fold(String::new(), |mut text, a| {
        text.push_str("        <string>");
        text.push_str(&escape(a));
        text.push_str("</string>\n");
        text
    });
    let log = escape(&spec.log_file.to_string_lossy());
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
         \x20   <key>Label</key>\n\
         \x20   <string>{label}</string>\n\
         \x20   <key>ProgramArguments</key>\n\
         \x20   <array>\n\
         {args}\
         \x20   </array>\n\
         \x20   <key>RunAtLoad</key>\n\
         \x20   <true/>\n\
         \x20   <key>KeepAlive</key>\n\
         \x20   <true/>\n\
         \x20   <key>StandardOutPath</key>\n\
         \x20   <string>{log}</string>\n\
         \x20   <key>StandardErrorPath</key>\n\
         \x20   <string>{log}</string>\n\
         \x20   <key>ExitTimeOut</key>\n\
         \x20   <integer>{timeout}</integer>\n\
         </dict>\n\
         </plist>\n",
        label = escape(&spec.label),
        timeout = spec.exit_timeout,
    )
}

/// What an install or uninstall did, for the tests and the caller.
#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    pub plist_path: PathBuf,
    pub log_dir: PathBuf,
}

/// Why an install or uninstall failed.
#[derive(Debug)]
pub enum AgentError {
    NoHome,
    /// The executable's path is not known.
    NoExe(io::ErrorKind),
    /// A path is not valid UTF-8, or holds a control character.
    BadPath(PathBuf),
    /// A directory or file is not one this program may trust.
    Untrusted {
        path: PathBuf,
        why: String,
    },
    Io {
        path: PathBuf,
        source: io::Error,
    },
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoHome => f.write_str("there is no home directory (HOME is not set)"),
            Self::NoExe(kind) => write!(f, "cannot find this program's own path ({kind})"),
            Self::BadPath(path) => write!(
                f,
                "{}: the path is not UTF-8 or holds a control character; it is refused",
                path.display()
            ),
            Self::Untrusted { path, why } => write!(f, "{}: refused: {why}", path.display()),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
        }
    }
}

impl std::error::Error for AgentError {}

/// `install-agent [--dry-run] [--config FILE]` below `home`, running `exe`.
/// A dry run prints the plist and the commands and writes nothing.
///
/// # Errors
/// [`AgentError`].
pub fn install(
    home: Option<&Path>,
    exe: &Path,
    config: Option<&Path>,
    uid: u32,
    shutdown_wait_secs: u64,
    dry_run: bool,
    out: &mut dyn Write,
) -> Result<Plan, AgentError> {
    let home = home.ok_or(AgentError::NoHome)?;
    if !exe.is_absolute() {
        return Err(AgentError::NoExe(io::ErrorKind::InvalidInput));
    }
    let plan = plan_for(home);
    let spec = AgentSpec {
        label: LABEL.to_owned(),
        exe: exe.to_path_buf(),
        config: config.map(Path::to_path_buf),
        log_file: plan.log_dir.join(LOG_FILE),
        exit_timeout: shutdown_wait_secs.saturating_add(EXIT_MARGIN),
    };
    for path in [
        Some(spec.exe.as_path()),
        spec.config.as_deref(),
        Some(spec.log_file.as_path()),
        Some(plan.plist_path.as_path()),
    ]
    .into_iter()
    .flatten()
    {
        if usable_text(path).is_none() {
            return Err(AgentError::BadPath(path.to_path_buf()));
        }
    }
    let plist_text = shell_quote(usable_text(&plan.plist_path).unwrap_or_default());
    let xml = plist_xml(&spec);
    let say = |result: io::Result<()>| result.map_err(|e| io_error(&plan.plist_path, e));
    if dry_run {
        say(writeln!(
            out,
            "dry run: nothing is written, nothing is loaded.\n"
        ))?;
    } else {
        write_plist(&plan, &xml)?;
        say(writeln!(out, "Wrote {}.", plan.plist_path.display()))?;
        say(writeln!(out, "The agent runs {} daemon.", exe.display()))?;
    }
    say(writeln!(out, "Agent file: {}", plan.plist_path.display()))?;
    say(writeln!(out, "Log file:   {}", spec.log_file.display()))?;
    // The Apple name model's helper must sit beside the program the agent
    // runs; say whether it does, and what to copy if not.
    match exe.parent().map(crate::namegen::apple::locate) {
        Some(Ok(helper)) => say(writeln!(out, "Name model helper: {}\n", helper.display()))?,
        Some(Err(why)) => say(writeln!(
            out,
            "Name model helper: {why}\n  Copy {} from the build's target/release/ next to {} \
             (without it, documents get the default name).\n",
            crate::namegen::apple::HELPER_NAME,
            exe.display()
        ))?,
        None => say(writeln!(out))?,
    }
    if dry_run {
        say(writeln!(out, "{xml}"))?;
    }
    say(writeln!(
        out,
        "To start the agent now and at every login, run:\n  launchctl bootstrap gui/{uid} {plist_text}\n\n\
         To stop it and unload it, run:\n  launchctl bootout gui/{uid}/{LABEL}"
    ))?;
    Ok(plan)
}

/// `uninstall-agent` below `home`.
///
/// # Errors
/// [`AgentError`].
pub fn uninstall(home: Option<&Path>, uid: u32, out: &mut dyn Write) -> Result<Plan, AgentError> {
    let home = home.ok_or(AgentError::NoHome)?;
    let plan = plan_for(home);
    let say = |result: io::Result<()>| result.map_err(|e| io_error(&plan.plist_path, e));
    match fs::remove_file(&plan.plist_path) {
        Ok(()) => say(writeln!(out, "Removed {}.", plan.plist_path.display()))?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => say(writeln!(
            out,
            "The agent is not installed ({} does not exist).",
            plan.plist_path.display()
        ))?,
        Err(e) => return Err(io_error(&plan.plist_path, e)),
    }
    say(writeln!(
        out,
        "If the agent is loaded, stop it and unload it with:\n  launchctl bootout gui/{uid}/{LABEL}\n\
         The logs in {} are kept.",
        plan.log_dir.display()
    ))?;
    Ok(plan)
}

fn plan_for(home: &Path) -> Plan {
    Plan {
        plist_path: home.join(AGENTS_RELATIVE).join(format!("{LABEL}.plist")),
        log_dir: home.join(LOGS_RELATIVE),
    }
}

fn io_error(path: &Path, source: io::Error) -> AgentError {
    AgentError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// A trust check's error as an agent error.
fn trust_error(path: &Path, e: io::Error) -> AgentError {
    if e.kind() == io::ErrorKind::PermissionDenied {
        AgentError::Untrusted {
            path: path.to_path_buf(),
            why: e.to_string(),
        }
    } else {
        io_error(path, e)
    }
}

/// Create the log directory and write the plist: whole, to a uniquely named
/// temporary file created exclusively, then renamed over any older one.
fn write_plist(plan: &Plan, xml: &str) -> Result<(), AgentError> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let uid = current_uid();
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&plan.log_dir)
        .map_err(|e| io_error(&plan.log_dir, e))?;
    check_private_dir(&plan.log_dir, uid).map_err(|e| trust_error(&plan.log_dir, e))?;
    let log_file = plan.log_dir.join(LOG_FILE);
    match fs::symlink_metadata(&log_file) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(AgentError::Untrusted {
                path: log_file,
                why: "the log file is a symbolic link".to_owned(),
            });
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(io_error(&log_file, e)),
    }
    let agents = plan
        .plist_path
        .parent()
        .ok_or_else(|| io_error(&plan.plist_path, io::ErrorKind::InvalidInput.into()))?;
    DirBuilder::new()
        .recursive(true)
        .mode(0o755)
        .create(agents)
        .map_err(|e| io_error(agents, e))?;
    check_private_dir(agents, uid).map_err(|e| trust_error(agents, e))?;
    let mut temp = plan.plist_path.clone().into_os_string();
    temp.push(format!(
        ".new-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let temp = PathBuf::from(temp);
    let written = create_private_file(&temp)
        .and_then(|mut file| {
            file.write_all(xml.as_bytes())?;
            // launchd reads it as this user; others need not.
            file.sync_all()
        })
        .and_then(|()| fs::rename(&temp, &plan.plist_path))
        .and_then(|()| sync_dir(agents));
    if let Err(e) = written {
        let _ = fs::remove_file(&temp);
        return Err(io_error(&plan.plist_path, e));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
