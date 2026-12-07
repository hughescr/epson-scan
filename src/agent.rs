//! The `LaunchAgent`: `scand install-agent` and `scand uninstall-agent`.
//!
//! A `LaunchAgent` is a per-user background program that launchd starts at login
//! and keeps running (`DESIGN.md` "Components"). This module writes (or
//! removes) `~/Library/LaunchAgents/<label>.plist` and tells the owner the
//! `launchctl` commands to run. It never runs `launchctl` itself.

use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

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

/// How long launchd waits after SIGTERM before it kills the daemon, in
/// seconds: the daemon's default wait for a running scan (600 s) and a margin.
pub const EXIT_TIMEOUT: u64 = 630;

/// `text` as XML character data or an attribute-free string element.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            // Not allowed in XML 1.0 at all.
            c if c.is_control() && !matches!(c, '\t' | '\n' | '\r') => {}
            c => out.push(c),
        }
    }
    out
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
        exit_timeout: EXIT_TIMEOUT,
    };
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
    say(writeln!(out, "Log file:   {}\n", spec.log_file.display()))?;
    if dry_run {
        say(writeln!(out, "{xml}"))?;
    }
    say(writeln!(
        out,
        "To start the agent now and at every login, run:\n  launchctl bootstrap gui/{uid} {}\n\n\
         To stop it and unload it, run:\n  launchctl bootout gui/{uid}/{LABEL}",
        plan.plist_path.display()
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

/// Create the log directory and write the plist: whole, to a temporary file
/// first, then renamed over any older one.
fn write_plist(plan: &Plan, xml: &str) -> Result<(), AgentError> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&plan.log_dir)
        .map_err(|e| io_error(&plan.log_dir, e))?;
    let agents = plan
        .plist_path
        .parent()
        .ok_or_else(|| io_error(&plan.plist_path, io::ErrorKind::InvalidInput.into()))?;
    DirBuilder::new()
        .recursive(true)
        .mode(0o755)
        .create(agents)
        .map_err(|e| io_error(agents, e))?;
    let mut temp = plan.plist_path.clone().into_os_string();
    temp.push(".new");
    let temp = PathBuf::from(temp);
    let _ = fs::remove_file(&temp);
    let written = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o644)
        .open(&temp)
        .and_then(|mut file| {
            file.write_all(xml.as_bytes())?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&temp, &plan.plist_path));
    if let Err(e) = written {
        let _ = fs::remove_file(&temp);
        return Err(io_error(&plan.plist_path, e));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
