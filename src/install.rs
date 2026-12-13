//! `scand install`, `scand uninstall` and `scand status`: the service, from a
//! checkout to a running `LaunchAgent`, in one command.
//!
//! ```text
//! scand install [--from DIR] [--engine FILE]... [--sign IDENTITY | --no-sign]
//!               [--yes | --no-download] [--no-start] [--dry-run] [--home DIR]
//! scand uninstall [--purge] [--dry-run] [--home DIR]
//! scand status [--verify] [--home DIR]
//! ```
//!
//! `./install.sh` in the checkout builds the release programs and runs
//! `target/release/scand install` with the two engine servers; `git pull`
//! and the same command update everything.
//!
//! # Where things go
//!
//! Below `~/Library/Application Support/scand/` (the folder that already
//! holds the configuration, the spool and the certificate pin): `bin/scand`
//! and its name helper `bin/scand-apple-name` (it must sit beside `scand`),
//! and `engines/paddle-serve` and `engines/ovis-serve`; the agent's plist in
//! `~/Library/LaunchAgents/`, the log in `~/Library/Logs/scand/`. The
//! installed paths stay the same from one update to the next, so macOS's
//! permissions, which it ties to the program, have a stable program to tie
//! to; the executable keeps its name, `scand`, which Apple Vision's compiled
//! model is kept under.
//!
//! # Before anything is done
//!
//! `HOME` must be an absolute path (or `--home DIR` given). The folders the
//! commands manage (the service's folder, `bin`, `engines`, `models`, the
//! log folder, `LaunchAgents`) and the plist must not be symbolic links and
//! must be this user's, and the folders must not be writable by others (as
//! the steps that write into them require; checked first, so that such a
//! folder stops the command before anything changes). Files are removed
//! only by their fixed names inside those folders. One check
//! ([`check_managed`]) does this for install and uninstall alike. launchd's
//! answer must be clear: loaded, or explicitly not loaded; a `launchctl`
//! that cannot say stops install and uninstall before they change anything
//! (`status` says "unknown" and goes on), and a wait for the service to stop
//! does not count an unclear answer as stopped.
//!
//! # Install, step by step
//!
//! 1. The managed folders are checked; the programs to install are checked
//!    (regular, executable files, each destination named once and not a
//!    link or a folder) and hashed; the signing identity is chosen; launchd
//!    is asked whether the service is loaded. Nothing is changed yet.
//! 2. The engines' models are found, verified and referred to from
//!    `models/`, or downloaded with consent (`--yes`, `--no-download`; see
//!    [`crate::models`]), under the model lock. This runs every time, also
//!    when the programs are up to date. A failure, a configuration that is
//!    not JSON, or a model that the configured readers load from `models/`
//!    and that is still missing, stops the install before anything else is
//!    changed.
//! 3. The configuration is checked as the installed service will load it:
//!    the file there, or the default one an install would write, with the
//!    engine servers the service will have (copies, in a private temporary
//!    folder outside the home, of those this install would put in place and
//!    of the installed ones it keeps), and with `bin` as the engine folder
//!    when the file names none (never the folder of the program running the
//!    install). One that does not load stops the install, saying why (a dry
//!    run says it would refuse; it counts the models its model step reports
//!    an install would provide as in place, [`crate::models::Provided`]).
//!    If the programs are what was installed last
//!    time (`.installed.json` records each one's source hash and the hash of
//!    the file as installed, after signing, and these match the files in
//!    place), the configuration is there and loads, no obsolete helper is
//!    left, the plist is unchanged and the service runs, there is nothing
//!    more to do.
//! 4. Each program is copied beside its destination under a temporary name
//!    and, when a code-signing identity is used, signed there. Then the
//!    rest is checked before the service is touched: the configuration as
//!    it will be (the existing file, or the default one to be written, with
//!    the staged engine servers and the models now in place) must load, and
//!    no `scand daemon` that is not the agent's may hold a daemon lock
//!    ([`crate::daemon::lease`]) in any of the spool folders a live daemon
//!    or worker may use: the one the installed service runs with (recorded
//!    in `.installed.json`), the configured one and the default one.
//! 5. A scan in progress is never cut off: the install waits (at most
//!    [`LEASE_WAIT`]) until no job worker holds the worker lease in those
//!    folders, then stops the running service (`launchctl bootout`), waits
//!    until launchd says it is gone, and waits for the lease again (a worker
//!    whose daemon's shutdown wait ran out finishes its scan on its own);
//!    then no daemon at all may hold a daemon lock there (one started by
//!    hand would run the programs about to be replaced; with `--home` and
//!    `--no-start` too). If the lease or a daemon lock is still held,
//!    nothing is replaced: the old service is started again and the install
//!    fails, saying so.
//! 6. The new programs are renamed into place, each in one step, the
//!    previous ones kept aside; an obsolete name helper (the build has none)
//!    is moved aside too. A configuration is written if there is none (the
//!    engine readers of the engines installed, and their directory); an
//!    existing one is never changed. The plist is written.
//! 7. The service is started (`launchctl enable`, `launchctl bootstrap`)
//!    unless `--no-start`, and must be seen running, with the same process a
//!    moment later. Only then are the manifest written (through a private
//!    temporary file, renamed into place) and the previous programs removed.
//!    If a step after the stop and before that fails, the previous programs
//!    and plist are put back, a configuration this install wrote is removed
//!    (it counts as written from the moment the file is made), and the old
//!    service, if it was loaded, is started again. A manifest that cannot be
//!    written is not rolled back: the new version stays (running, or in
//!    place with `--no-start`), and the install fails, saying that the
//!    record is stale and to run the install again. The models are not
//!    rolled back: they are the pinned ones either way.
//!
//! `--dry-run` says what would be done and does nothing. `--home DIR`
//! installs below another folder (to try it out; it must exist) and never
//! touches launchd: every default path derives from DIR (the configuration,
//! the engine readers' default model folders and `~/` in a model folder, the
//! models and the locks, the default spool, the log, the plist), the Hugging
//! Face variables are not read, and every command a hint names carries
//! `--home DIR`. An absolute path written in the configuration (`spool_dir`,
//! `engine_dir`, a model folder) is used as written: `--home` selects the
//! defaults, it does not confine the configuration.
//!
//! # Uninstall
//!
//! The command lock, then the same folder check as the install; then the
//! model lock is taken for the whole uninstall
//! ([`crate::models::begin_uninstall`]), launchd is asked, and the service's
//! locks are looked at in the same spool folders as the install's (a
//! configuration that cannot be read is said, and the recorded and default
//! folders are still looked at): no daemon but the agent's may hold a daemon
//! lock, a scan in progress is waited for, the service is stopped, the lease
//! is waited for again, no daemon at all may hold a daemon lock, and only
//! then are the plist, the programs and what is scand's in `models/` removed
//! ([`crate::models::uninstall`]). `--purge` removes the default spool
//! folder's lock files only if neither lock is held; what is kept lists each
//! of the spool folders that is there, with its jobs.
//!
//! # Locks
//!
//! Taken in this order, never the opposite: the command lock
//! (`~/Library/Caches/scand/.scand-command.lock`, taken without waiting
//! first by `install`, not by a dry run, and by `uninstall`, and held to the
//! end of the command: a second install or uninstall fails at once, saying
//! that another one is running); then the model lock beside it
//! (`.scand-models.lock`, taken without waiting by the install's model step
//! and by the whole uninstall); then the service's locks in the spool
//! (`.daemon.lock`, held by the daemon, and `.worker.lock`, the worker
//! lease), which install and uninstall only look at (a shared `flock` that
//! does not wait, let go at once), never hold. `status` takes none; the
//! daemon, the job worker and the engines take neither of the first two.
//!
//! # Signing
//!
//! A locally built program is signed ad hoc by the linker: its identity is
//! its own hash, so each build is a new program to macOS, which may ask for
//! the Desktop and Local Network permissions again after an update. With a
//! code-signing identity in the keychain, each installed program is signed
//! with it instead (`codesign --sign` with the identity's SHA-1 hash), under
//! a fixed identifier (`com.hughescr.scand`, ...), so updates keep one
//! identity. The keychain is asked with `security find-identity -v -p
//! codesigning` (valid identities only). `--sign NAME` (a name, or a SHA-1
//! hash) uses that identity, and so does `SCAND_SIGN_IDENTITY` ([`SIGN_VAR`])
//! when neither flag is given: it must match exactly one valid identity, and
//! a keychain that cannot be asked is an error. Otherwise an identity named
//! [`DEFAULT_IDENTITY`] is used if the keychain has exactly one; if the
//! keychain cannot be asked, or has several by that name, the install says
//! so and keeps the linker's signature. `--no-sign` keeps the linker's
//! signature. This program never creates an identity (README, "Signing").

use std::collections::HashSet;
use std::fs::{self, DirBuilder, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::agent::{self, Plan, plist_xml, shell_quote};
use crate::config::{CONFIG_RELATIVE, Config, DaemonArgs, Raw, load, load_providing};
use crate::daemon::lease;
use crate::models::Provided;
use crate::publish::{
    check_private_dir, create_private_file, current_uid, read_regular_nofollow, sync_dir,
};

/// The service's folder below the home folder.
pub const SUPPORT_RELATIVE: &str = "Library/Application Support/scand";

/// The record of what was installed, in the service's folder.
pub const MANIFEST: &str = ".installed.json";

/// The largest manifest read.
const MAX_MANIFEST_BYTES: u64 = 64 * 1024;

/// The code-signing identity used when the keychain has one by this name.
pub const DEFAULT_IDENTITY: &str = "scand local signing";

/// The environment variable that names the identity to sign with when
/// neither `--sign` nor `--no-sign` is given.
pub const SIGN_VAR: &str = "SCAND_SIGN_IDENTITY";

/// The engine servers that can be installed.
pub const ENGINE_PROGRAMS: [&str; 2] = ["paddle-serve", "ovis-serve"];

/// The name helper's file name.
const HELPER: &str = crate::namegen::apple::HELPER_NAME;

/// How long `install` and `uninstall` wait, each time, for a scan in
/// progress (the worker lease) to end: as long as the longest shutdown
/// wait.
pub const LEASE_WAIT: Duration = Duration::from_secs(crate::config::MAX_SHUTDOWN_SECONDS);

/// The waits of an install.
#[derive(Debug, Clone, Copy)]
pub struct Waits {
    /// For a scan in progress to end, each time.
    pub lease: Duration,
    /// For a started service to show a process.
    pub start: Duration,
    /// For that process to stay the same, to count as started.
    pub settle: Duration,
    /// For the stopped service to be gone; `None`: the daemon's shutdown
    /// wait and launchd's margin, plus 30 s.
    pub stop: Option<Duration>,
}

impl Waits {
    /// The waits of the real commands.
    pub const REAL: Self = Self {
        lease: LEASE_WAIT,
        start: Duration::from_secs(10),
        settle: Duration::from_secs(1),
        stop: None,
    };
}

/// `launchctl print`'s exit status for a service that is not loaded.
const LAUNCHCTL_NO_SUCH_SERVICE: i32 = 113;

/// Where everything goes below one home folder.
#[derive(Debug, Clone)]
pub struct Layout {
    pub home: PathBuf,
    pub support: PathBuf,
    pub bin: PathBuf,
    pub engines: PathBuf,
    pub config: PathBuf,
    pub manifest: PathBuf,
    pub agent: Plan,
}

impl Layout {
    #[must_use]
    pub fn below(home: &Path) -> Self {
        let support = home.join(SUPPORT_RELATIVE);
        Self {
            home: home.to_path_buf(),
            bin: support.join("bin"),
            engines: support.join("engines"),
            config: home.join(CONFIG_RELATIVE),
            manifest: support.join(MANIFEST),
            agent: Plan::below(home),
            support,
        }
    }

    /// The installed daemon.
    #[must_use]
    pub fn scand(&self) -> PathBuf {
        self.bin.join("scand")
    }

    /// The folders the commands manage (see the module documentation).
    fn managed_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = vec![
            self.support.clone(),
            self.bin.clone(),
            self.engines.clone(),
            crate::models::models_dir(&self.home),
            self.agent.log_dir.clone(),
        ];
        if let Some(agents) = self.agent.plist_path.parent() {
            dirs.push(agents.to_path_buf());
        }
        dirs
    }

    /// The default spool folder.
    fn default_spool(&self) -> PathBuf {
        self.support.join("spool")
    }

    /// The spool folder the installed service was started with, as the
    /// manifest records it.
    fn recorded_spool(&self) -> Option<PathBuf> {
        read_manifest(self)?["spool"]
            .as_str()
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    }

    /// The spool folders whose locks (the daemon's lock, the worker lease)
    /// install and uninstall look at: the one the installed service was
    /// started with, `configured` (the configuration's, when it loads), and
    /// the default one; each once. A live daemon or worker uses one of them
    /// even when `spool_dir` was changed after it started.
    fn spools(&self, configured: Option<&Path>) -> Vec<PathBuf> {
        let mut set: Vec<PathBuf> = Vec::new();
        for dir in [
            self.recorded_spool(),
            configured.map(Path::to_path_buf),
            Some(self.default_spool()),
        ]
        .into_iter()
        .flatten()
        {
            if !set.contains(&dir) {
                set.push(dir);
            }
        }
        set
    }
}

/// What launchd has of the agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agent {
    /// launchd says it has no such service.
    Absent,
    /// Loaded, with no process right now.
    Loaded,
    Running(u32),
}

impl Agent {
    #[must_use]
    pub fn is_loaded(self) -> bool {
        self != Self::Absent
    }

    #[must_use]
    pub fn pid(self) -> Option<u32> {
        match self {
            Self::Running(pid) => Some(pid),
            _ => None,
        }
    }
}

/// A valid code-signing identity in the keychain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    /// Its certificate's SHA-1 hash, in hex: what is passed to `codesign`.
    pub hash: String,
    pub name: String,
}

/// launchd, the keychain and `codesign`: everything outside the files.
pub trait System {
    /// What launchd has of the agent.
    ///
    /// # Errors
    /// launchd could not say (the state is unknown): every caller stops
    /// rather than guess.
    fn loaded(&mut self) -> Result<Agent, String>;
    /// Stop the agent and unload it.
    ///
    /// # Errors
    /// What `launchctl` said.
    fn bootout(&mut self) -> Result<(), String>;
    /// Load the agent from `plist` (enabling it first) and so start it.
    ///
    /// # Errors
    /// What `launchctl` said.
    fn bootstrap(&mut self, plist: &Path) -> Result<(), String>;
    /// The valid code-signing identities in the keychain.
    ///
    /// # Errors
    /// The keychain could not be asked.
    fn identities(&mut self) -> Result<Vec<Identity>, String>;
    /// Sign `file` with `identity` (a SHA-1 hash) under `identifier`.
    ///
    /// # Errors
    /// What `codesign` said.
    fn sign(&mut self, file: &Path, identity: &str, identifier: &str) -> Result<(), String>;
}

/// The real [`System`]: `launchctl` in the user's GUI domain, `security`
/// and `codesign`.
pub struct MacSystem {
    pub uid: u32,
}

fn run_tool(program: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("{program}: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if out.status.success() {
        Ok(text)
    } else {
        Err(format!(
            "{program} {}: {}{}",
            args.first().copied().unwrap_or_default(),
            String::from_utf8_lossy(&out.stderr).trim(),
            if text.trim().is_empty() {
                String::new()
            } else {
                format!(" {}", text.trim())
            }
        ))
    }
}

impl MacSystem {
    fn target(&self) -> String {
        format!("gui/{}/{}", self.uid, agent::LABEL)
    }
}

/// What `launchctl print` said, as the agent's state.
///
/// # Errors
/// Anything but a printed service or launchd's "no such service".
fn parse_print(code: Option<i32>, stdout: &str, stderr: &str) -> Result<Agent, String> {
    if code == Some(0) {
        return Ok(stdout
            .lines()
            .find_map(|l| l.trim().strip_prefix("pid = "))
            .and_then(|pid| pid.trim().parse().ok())
            .map_or(Agent::Loaded, Agent::Running));
    }
    if code == Some(LAUNCHCTL_NO_SUCH_SERVICE) || stderr.contains("Could not find service") {
        return Ok(Agent::Absent);
    }
    Err(format!(
        "launchctl print ended with {}: {}",
        code.map_or_else(|| "a signal".to_owned(), |c| format!("status {c}")),
        stderr.trim()
    ))
}

/// The identities `security find-identity -v` listed: lines such as
/// `  1) 0123...CDEF "Apple Development: Name (TEAM)"`.
fn parse_identities(text: &str) -> Vec<Identity> {
    text.lines()
        .filter_map(|line| {
            let (_, rest) = line.split_once(") ")?;
            let (hash, name) = rest.trim_start().split_once(' ')?;
            if hash.len() != 40 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            let start = name.find('"')?;
            let end = name.rfind('"')?;
            (end > start).then(|| Identity {
                hash: hash.to_ascii_uppercase(),
                name: name[start + 1..end].to_owned(),
            })
        })
        .collect()
}

impl System for MacSystem {
    fn loaded(&mut self) -> Result<Agent, String> {
        let out = Command::new("/bin/launchctl")
            .args(["print", &self.target()])
            .output()
            .map_err(|e| format!("launchctl: {e}"))?;
        parse_print(
            out.status.code(),
            &String::from_utf8_lossy(&out.stdout),
            &String::from_utf8_lossy(&out.stderr),
        )
    }

    fn bootout(&mut self) -> Result<(), String> {
        run_tool("/bin/launchctl", &["bootout", &self.target()]).map(drop)
    }

    fn bootstrap(&mut self, plist: &Path) -> Result<(), String> {
        let plist = plist.to_str().ok_or("the plist's path is not UTF-8")?;
        run_tool("/bin/launchctl", &["enable", &self.target()])?;
        run_tool(
            "/bin/launchctl",
            &["bootstrap", &format!("gui/{}", self.uid), plist],
        )
        .map(drop)
    }

    fn identities(&mut self) -> Result<Vec<Identity>, String> {
        run_tool(
            "/usr/bin/security",
            &["find-identity", "-v", "-p", "codesigning"],
        )
        .map(|text| parse_identities(&text))
    }

    fn sign(&mut self, file: &Path, identity: &str, identifier: &str) -> Result<(), String> {
        let file = file.to_str().ok_or("the program's path is not UTF-8")?;
        run_tool(
            "/usr/bin/codesign",
            &[
                "--force",
                "--sign",
                identity,
                "--identifier",
                identifier,
                "--timestamp=none",
                file,
            ],
        )
        .map(drop)
    }
}

/// How the programs are signed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sign {
    /// With [`DEFAULT_IDENTITY`] if the keychain has exactly one, else as
    /// built.
    Auto,
    /// With this identity (a name or a SHA-1 hash).
    Identity(String),
    /// As built (the linker's ad hoc signature).
    Off,
}

/// What `scand install` was asked.
// Each flag is one of the command's options, or what one of them implies.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct Options {
    /// The folder of the built `scand` and its name helper.
    pub from: PathBuf,
    pub engines: Vec<PathBuf>,
    pub sign: Sign,
    pub start: bool,
    pub dry_run: bool,
    pub home: PathBuf,
    /// Whether launchd is used (not with `--home`).
    pub launchd: bool,
    /// The model step ([`crate::models`]): whether a model found nowhere is
    /// downloaded; `None` skips the step.
    pub models: Option<crate::models::Download>,
    /// The models the step provides: the compiled manifest (the tests'
    /// own in the tests).
    pub pinned: &'static [crate::models::manifest::PinnedModel],
    /// Whether the step reads the Hugging Face variables (the real command:
    /// not with `--home`; the tests: never).
    pub model_env: bool,
    pub waits: Waits,
}

impl Options {
    /// What the commands named in hints take: ` --home DIR` with `--home`.
    fn home_arg(&self) -> String {
        crate::models::home_arg(&self.home, !self.launchd)
    }
}

/// One program to install.
struct Program {
    source: PathBuf,
    dest: PathBuf,
    /// The code-signing identifier it gets.
    identifier: String,
    hash: String,
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0_u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    Ok(ctx
        .finish()
        .as_ref()
        .iter()
        .fold(String::with_capacity(64), |mut hex, b| {
            use std::fmt::Write as _;
            let _ = write!(hex, "{b:02x}");
            hex
        }))
}

/// A built program: a regular, executable file. `home_arg`: what the
/// command named in the hint takes ([`crate::models::home_arg`]).
fn check_program(path: &Path, home_arg: &str) -> Result<(), String> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.permissions().mode() & 0o111 == 0 {
        return Err(format!(
            "{}: not an executable file (build it first: ./install.sh{home_arg})",
            path.display()
        ));
    }
    Ok(())
}

/// What is at an installed program's destination: nothing, or a regular
/// file (never a link or a folder).
fn check_destination(dest: &Path) -> Result<(), String> {
    match fs::symlink_metadata(dest) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{}: {e}", dest.display())),
        Ok(meta) if meta.file_type().is_file() => Ok(()),
        Ok(_) => Err(format!(
            "{}: not a regular file (a link or a folder); refused: move it away first",
            dest.display()
        )),
    }
}

/// The programs `opts` installs, checked and hashed; each destination may
/// be named once.
fn programs(opts: &Options, layout: &Layout, out: &mut dyn Write) -> Result<Vec<Program>, String> {
    let mut list = Vec::new();
    let mut seen = HashSet::new();
    let home_arg = opts.home_arg();
    let mut add = |source: PathBuf, dest: PathBuf, identifier: String| -> Result<(), String> {
        if !seen.insert(dest.clone()) {
            return Err(format!(
                "{} is given twice; each program is installed once",
                source.display()
            ));
        }
        check_program(&source, &home_arg)?;
        check_destination(&dest)?;
        let hash = sha256_file(&source).map_err(|e| format!("{}: {e}", source.display()))?;
        list.push(Program {
            source,
            dest,
            identifier,
            hash,
        });
        Ok(())
    };
    add(
        opts.from.join("scand"),
        layout.scand(),
        agent::LABEL.to_owned(),
    )?;
    let helper = opts.from.join(HELPER);
    if helper.exists() {
        add(
            helper,
            layout.bin.join(HELPER),
            format!("{}.apple-name", agent::LABEL),
        )?;
    } else {
        let _ = writeln!(
            out,
            "warning: {} is not there: documents get the default name",
            helper.display()
        );
    }
    for engine in &opts.engines {
        let name = engine
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| ENGINE_PROGRAMS.contains(n))
            .ok_or_else(|| {
                format!(
                    "{}: an engine server must be paddle-serve or ovis-serve",
                    engine.display()
                )
            })?;
        add(
            engine.clone(),
            layout.engines.join(name),
            format!("{}.{name}", agent::LABEL),
        )?;
    }
    Ok(list)
}

/// Installed programs this install does not replace and must not leave: the
/// name helper, when the build has none (the daemon would still find the
/// old one beside `scand`).
fn obsolete(programs: &[Program], layout: &Layout) -> Vec<PathBuf> {
    let helper = layout.bin.join(HELPER);
    let replaced = programs.iter().any(|p| p.dest == helper);
    let present = fs::symlink_metadata(&helper).is_ok();
    if present && !replaced {
        vec![helper]
    } else {
        Vec::new()
    }
}

/// The manifest's key for a destination.
fn manifest_key(dest: &Path, layout: &Layout) -> String {
    dest.strip_prefix(&layout.support)
        .unwrap_or(dest)
        .to_string_lossy()
        .into_owned()
}

/// The record of an install: each installed file's source hash and the hash
/// of the file as installed (after signing), the identity it was signed
/// with, and the spool folder the installed service runs with (where its
/// locks are, whatever the configuration says later).
fn manifest_json(
    programs: &[Program],
    installed: &[String],
    layout: &Layout,
    identity: Option<&Identity>,
    spool: &Path,
) -> Value {
    let files: serde_json::Map<String, Value> = programs
        .iter()
        .zip(installed)
        .map(|(p, done)| {
            (
                manifest_key(&p.dest, layout),
                json!({"source": p.hash, "installed": done}),
            )
        })
        .collect();
    json!({
        "files": files,
        "identity": identity.map(|i| i.name.clone()),
        "identity_hash": identity.map(|i| i.hash.clone()),
        "spool": spool.to_string_lossy(),
        "version": env!("CARGO_PKG_VERSION"),
    })
}

/// The manifest, if there is one: a regular file (never through a link) of
/// at most [`MAX_MANIFEST_BYTES`].
fn read_manifest(layout: &Layout) -> Option<Value> {
    serde_json::from_slice(&read_regular_nofollow(&layout.manifest, MAX_MANIFEST_BYTES).ok()?).ok()
}

/// Write `bytes` to `path` whole: to a private temporary file beside it,
/// created exclusively, synced, then renamed over `path` (never written
/// through whatever `path` is).
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let temp = path.with_file_name(format!(
        ".{name}.new-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let written = create_private_file(&temp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&temp, path));
    if let Err(e) = written {
        let _ = fs::remove_file(&temp);
        return Err(format!("{}: {e}", path.display()));
    }
    if let Some(dir) = path.parent() {
        let _ = sync_dir(dir);
    }
    Ok(())
}

/// The installed files are the ones `manifest` records for `programs`
/// (sources and installed bytes alike), signed with `identity`: each
/// destination a regular, executable file whose hash is the recorded one.
fn installed_as_recorded(
    manifest: &Value,
    programs: &[Program],
    layout: &Layout,
    identity: Option<&Identity>,
) -> bool {
    if manifest["identity"] != json!(identity.map(|i| i.name.clone()))
        || manifest["identity_hash"] != json!(identity.map(|i| i.hash.clone()))
    {
        return false;
    }
    let files = &manifest["files"];
    if files.as_object().map(serde_json::Map::len) != Some(programs.len()) {
        return false;
    }
    programs.iter().all(|p| {
        let record = &files[manifest_key(&p.dest, layout)];
        let regular = fs::symlink_metadata(&p.dest)
            .is_ok_and(|m| m.file_type().is_file() && m.mode() & 0o111 != 0);
        regular
            && record["source"] == json!(p.hash)
            && sha256_file(&p.dest).is_ok_and(|h| record["installed"] == json!(h))
    })
}

/// The configuration when there is none: the engine readers of the engines
/// installed, and their folder. No scanner address: the daemon finds the
/// scanner by its Bonjour announcement.
fn default_config(programs: &[Program], layout: &Layout) -> Value {
    let readers: Vec<String> = ENGINE_PROGRAMS
        .iter()
        .filter(|name| programs.iter().any(|p| p.dest == layout.engines.join(name)))
        .map(|name| format!("engine:{}", name.trim_end_matches("-serve")))
        .collect();
    if readers.is_empty() {
        return json!({});
    }
    json!({"readers": readers, "engine_dir": layout.engines.to_string_lossy()})
}

/// The readers the service will run with, read before the models are
/// provided (the configuration cannot be loaded whole until they are: its
/// engine readers check their model folders): the configuration's, or those
/// of the one an install writes when there is none.
///
/// # Errors
/// The configuration is there but cannot be read as a configuration file
/// (the install would refuse it later anyway): why.
fn configured_readers(layout: &Layout, programs: &[Program]) -> Result<Vec<String>, String> {
    match fs::symlink_metadata(&layout.config) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let value = default_config(programs, layout);
            return Ok(value["readers"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default());
        }
        Err(e) => return Err(format!("{}: {e}", layout.config.display())),
        Ok(_) => {}
    }
    // Read as the real load reads it (and refused as it would be).
    let raw = crate::config::read_raw(&layout.config).map_err(|e| e.to_string())?;
    Ok(raw.readers.unwrap_or_default())
}

/// The readers of every engine: what an unreadable configuration is taken
/// to need (a dry run only).
fn every_engine_reader() -> Vec<String> {
    ENGINE_PROGRAMS
        .iter()
        .map(|n| format!("engine:{}", n.trim_end_matches("-serve")))
        .collect()
}

/// The configuration the service will run with.
enum ConfigPlan {
    /// The file there, which loads.
    Existing(Config),
    /// None there: this one is written, and loads.
    Default(Value, Config),
}

impl ConfigPlan {
    fn config(&self) -> &Config {
        match self {
            Self::Existing(config) | Self::Default(_, config) => config,
        }
    }
}

/// A private folder holding, under their installed names, the engine
/// servers the installed service will have (those this install puts in
/// place, and the installed ones it keeps): the engine folder as it will
/// be, to check a configuration against before anything is put in place.
/// Removed when dropped.
struct EngineCheck(PathBuf);

impl EngineCheck {
    /// Beside the engine folder: hard links of the staged copies (signed,
    /// as they will be installed) and of the installed engines kept.
    fn staged(layout: &Layout, programs: &[Program], staged: &[PathBuf]) -> Result<Self, String> {
        let dir = beside(&layout.engines, "check");
        let _ = fs::remove_dir_all(&dir);
        DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let check = Self(dir);
        for name in ENGINE_PROGRAMS {
            let dest = layout.engines.join(name);
            let from = programs
                .iter()
                .zip(staged)
                .find(|(p, _)| p.dest == dest)
                .map_or(dest.clone(), |(_, copy)| copy.clone());
            if fs::symlink_metadata(&from).is_ok_and(|m| m.file_type().is_file()) {
                fs::hard_link(&from, check.0.join(name))
                    .map_err(|e| format!("{}: {e}", from.display()))?;
            }
        }
        Ok(check)
    }

    /// In a private temporary folder outside the home: copies (APFS clones
    /// where the volume makes them) of the engines this install would put
    /// in place, from their sources, and of the installed ones it keeps.
    /// For the check before anything is staged (before the "up to date"
    /// answer, and in a dry run), which changes nothing below the home.
    fn preview(layout: &Layout, programs: &[Program]) -> Result<Self, String> {
        static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "scand-engine-check-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        // The name the engine readers will see (the temporary folder may be
        // reached through a link), so that messages can name the engine
        // folder instead.
        let check = Self(match fs::canonicalize(&dir) {
            Ok(resolved) => resolved,
            Err(e) => {
                let _ = fs::remove_dir(&dir);
                return Err(format!("{}: {e}", dir.display()));
            }
        });
        for name in ENGINE_PROGRAMS {
            let dest = layout.engines.join(name);
            let from = programs
                .iter()
                .find(|p| p.dest == dest)
                .map_or(dest.clone(), |p| p.source.clone());
            if fs::symlink_metadata(&from).is_ok_and(|m| m.file_type().is_file()) {
                fs::copy(&from, check.0.join(name))
                    .map_err(|e| format!("{}: {e}", from.display()))?;
            }
        }
        Ok(check)
    }
}

impl Drop for EngineCheck {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The configuration as the installed service will load it: the file there
/// (which must load), or the default one to be written, with the engine
/// servers of `check` standing in for the engine folder as it will be. A
/// configuration that names no `engine_dir` is checked as the installed
/// daemon sees it: with the engine servers beside itself, in `bin` (never
/// beside the program running the install). The models of `provided` (a
/// dry run's: those its model step reports an install would provide) count
/// as in scand's model folder, which a dry run does not change.
///
/// # Errors
/// Why it does not load, naming the engine folder (not `check`'s).
fn config_plan(
    layout: &Layout,
    programs: &[Program],
    check: &EngineCheck,
    home_arg: &str,
    provided: &[Provided],
) -> Result<ConfigPlan, String> {
    match fs::symlink_metadata(&layout.config) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let value = default_config(programs, layout);
            let config = Raw::from_json(&value.to_string())
                .and_then(|mut raw| {
                    if raw.engine_dir.is_some() {
                        raw.engine_dir = Some(check.0.clone());
                    }
                    Config::resolve_providing(raw, Some(&layout.home), provided)
                })
                .map_err(|e| {
                    format!(
                        "the configuration this install would write ({}) does not load: {e}",
                        layout.config.display()
                    )
                })?;
            Ok(ConfigPlan::Default(value, config))
        }
        Err(e) => Err(format!("{}: {e}", layout.config.display())),
        Ok(_) => {
            let named = crate::config::read_raw(&layout.config)
                .ok()
                .map(|raw| raw.engine_dir);
            let mut flags = no_flags();
            let mut hint = String::new();
            match named {
                Some(Some(dir)) if dir == layout.engines => {
                    flags.flags.engine_dir = Some(check.0.clone());
                }
                // None named (a configuration of an earlier version): the
                // installed daemon looks beside itself, in `bin`, not beside
                // the program running this install.
                Some(None) => {
                    flags.flags.engine_dir = Some(layout.bin.clone());
                    hint = format!(
                        " (it names no engine_dir, so the installed daemon looks for the engine \
                         servers beside itself in {}; the installed ones are in {}: add \
                         \"engine_dir\": \"{}\")",
                        layout.bin.display(),
                        layout.engines.display(),
                        layout.engines.display()
                    );
                }
                _ => {}
            }
            load_providing(&flags, Some(&layout.home), provided)
                .map(ConfigPlan::Existing)
                .map_err(|e| {
                    let hint = if e.to_string().contains("engine server") {
                        hint.as_str()
                    } else {
                        ""
                    };
                    format!(
                        "the configuration {} is not usable: {e}{hint}; fix it and run the \
                         install again",
                        layout.config.display()
                    )
                })
        }
    }
    // Messages name the engine folder, not the check folder, and the engine
    // readers' fix takes --home when the install does.
    .map_err(|e| {
        e.replace(
            &*check.0.to_string_lossy(),
            &layout.engines.to_string_lossy(),
        )
        .replace(crate::models::FIX, &crate::models::fix(home_arg))
    })
}

/// The folders the commands manage, and the plist, are not links and are
/// this user's, and the folders may not be written by others (see the
/// module documentation): what the program folders, the model step, the
/// log writer and the plist writer each require, checked before anything
/// changes. Missing ones are fine. The one folder check of install and
/// uninstall.
fn check_managed(layout: &Layout) -> Result<(), String> {
    let uid = current_uid();
    let refused = |path: &Path, why: &str| {
        Err(format!(
            "{}: {why}; refused: scand manages it and does not follow it elsewhere \
             (nothing was changed)",
            path.display()
        ))
    };
    let mut entries: Vec<(PathBuf, bool)> = layout
        .managed_dirs()
        .into_iter()
        .map(|dir| (dir, true))
        .collect();
    entries.push((layout.agent.plist_path.clone(), false));
    for (path, is_dir) in entries {
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        if meta.file_type().is_symlink() {
            return refused(&path, "is a symbolic link");
        }
        if is_dir && !meta.is_dir() {
            return refused(&path, "is not a folder");
        }
        if !is_dir && !meta.is_file() {
            return refused(&path, "is not a regular file");
        }
        if meta.uid() != uid {
            return refused(
                &path,
                &format!("is owned by user id {}, not by you", meta.uid()),
            );
        }
        if is_dir && meta.mode() & 0o022 != 0 {
            return refused(
                &path,
                &format!(
                    "is writable by group or others (mode {:o}; run chmod go-w on it)",
                    meta.mode() & 0o7777
                ),
            );
        }
    }
    Ok(())
}

/// A folder for programs: created if missing (owner only for the service's
/// own folder), and refused if another user owns it or others may write it.
fn program_dir(dir: &Path, mode: u32) -> Result<(), String> {
    DirBuilder::new()
        .recursive(true)
        .mode(mode)
        .create(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    check_private_dir(dir, current_uid()).map_err(|e| format!("{}: {e}", dir.display()))
}

/// The staged copy beside `dest`.
fn staged(dest: &Path) -> PathBuf {
    beside(dest, "new")
}

/// A name beside `path` for `what` (`new`, `old`).
fn beside(path: &Path, what: &str) -> PathBuf {
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    path.with_file_name(format!(".{name}.{what}-{}", std::process::id()))
}

fn copy_staged(program: &Program) -> Result<PathBuf, String> {
    let to = staged(&program.dest);
    let _ = fs::remove_file(&to);
    let mut from =
        File::open(&program.source).map_err(|e| format!("{}: {e}", program.source.display()))?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o755)
        .open(&to)
        .map_err(|e| format!("{}: {e}", to.display()))?;
    io::copy(&mut from, &mut file)
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("{}: {e}", to.display()))?;
    Ok(to)
}

/// Wait until launchd says the agent is gone; an answer that is not clear
/// is not taken for gone.
fn wait_unloaded(sys: &mut dyn System, limit: Duration) -> Result<(), String> {
    let until = Instant::now() + limit;
    loop {
        let last = match sys.loaded() {
            Ok(Agent::Absent) => return Ok(()),
            Ok(_) => "it is still loaded".to_owned(),
            Err(e) => format!("launchd cannot say: {e}"),
        };
        if Instant::now() >= until {
            return Err(format!(
                "the service was not seen stopped within {} s ({last})",
                limit.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// Wait (at most `limit`) until no job worker holds the worker lease of
/// any of `spools`: no scan is feeding and no job's pages are being
/// processed.
fn wait_for_lease(spools: &[PathBuf], limit: Duration, out: &mut dyn Write) -> Result<(), String> {
    let until = Instant::now() + limit;
    let mut told = false;
    loop {
        let mut held = None;
        for spool in spools {
            match lease::probe(&lease::worker_lease(spool)) {
                Ok(lease::State::Free) => {}
                Ok(lease::State::Held(pid)) => {
                    held = Some((spool, pid));
                    break;
                }
                Err(e) => {
                    return Err(format!(
                        "the worker lease in {} cannot be looked at: {e}",
                        spool.display()
                    ));
                }
            }
        }
        let Some((spool, pid)) = held else {
            return Ok(());
        };
        if !told {
            told = true;
            let _ = writeln!(
                out,
                "A scan or its processing is in progress (job worker{}, spool folder {}); \
                 waiting for it to end (up to {} s)...",
                pid.map_or_else(String::new, |p| format!(" process {p}")),
                spool.display(),
                limit.as_secs()
            );
            let _ = out.flush();
        }
        if Instant::now() >= until {
            return Err(format!(
                "a scan or its processing was still in progress after {} s",
                limit.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// No `scand daemon` other than the agent's (`agent`, its process; `None`:
/// none counts as the agent's) holds the daemon lock of any of `spools`.
fn no_other_daemon(spools: &[PathBuf], agent: Option<u32>) -> Result<(), String> {
    for spool in spools {
        match lease::probe(&lease::daemon_lock(spool)) {
            Ok(lease::State::Free) => {}
            Ok(lease::State::Held(pid)) if pid.is_some() && pid == agent => {}
            Ok(lease::State::Held(pid)) => {
                return Err(format!(
                    "another `scand daemon`{} is running with the spool folder {}, not started \
                     by the agent; stop it first (Ctrl-C in its terminal)",
                    pid.map_or_else(String::new, |p| format!(" (process {p})")),
                    spool.display()
                ));
            }
            Err(e) => {
                return Err(format!(
                    "the daemon's lock in {} cannot be looked at: {e}",
                    spool.display()
                ));
            }
        }
    }
    Ok(())
}

/// The daemon's shutdown wait from the configuration as it is (600 s if it
/// cannot be read).
fn shutdown_wait(layout: &Layout) -> u64 {
    load(&no_flags(), Some(&layout.home)).map_or(crate::config::MAX_SHUTDOWN_SECONDS, |c| {
        c.shutdown_wait.as_secs()
    })
}

fn no_flags() -> DaemonArgs {
    DaemonArgs {
        config: None,
        print_config: false,
        observe_only: false,
        duration: None,
        log_file: None,
        flags: Raw::default(),
    }
}

/// The identity to sign with, if any, and what to tell about the choice.
///
/// # Errors
/// An identity asked for (`--sign`, [`SIGN_VAR`]) that does not match
/// exactly one valid identity, or a keychain that cannot be asked for it.
fn choose_identity(
    sign: &Sign,
    sys: &mut dyn System,
) -> Result<(Option<Identity>, Option<String>), String> {
    match sign {
        Sign::Off => Ok((None, None)),
        Sign::Auto => match sys.identities() {
            Err(e) => Ok((
                None,
                Some(format!(
                    "warning: the keychain could not be asked for code-signing identities \
                     ({e}); the programs keep the linker's ad hoc signature"
                )),
            )),
            Ok(all) => {
                let found: Vec<Identity> = all
                    .into_iter()
                    .filter(|i| i.name == DEFAULT_IDENTITY)
                    .collect();
                match found.len() {
                    0 => Ok((None, None)),
                    1 => Ok((found.into_iter().next(), None)),
                    n => Ok((
                        None,
                        Some(format!(
                            "warning: {n} code-signing identities are named \
                             {DEFAULT_IDENTITY:?}; the programs keep the linker's ad hoc \
                             signature (remove the extra ones, or pass --sign with the SHA-1 \
                             hash of the one to use)"
                        )),
                    )),
                }
            }
        },
        Sign::Identity(wanted) => {
            let all = sys.identities().map_err(|e| {
                format!("the keychain could not be asked for code-signing identities: {e}")
            })?;
            let found: Vec<Identity> = all
                .into_iter()
                .filter(|i| i.name == *wanted || i.hash.eq_ignore_ascii_case(wanted))
                .collect();
            match found.len() {
                0 => Err(format!(
                    "there is no valid code-signing identity named {wanted:?} in the keychain \
                     (`security find-identity -v -p codesigning` lists them)"
                )),
                1 => Ok((found.into_iter().next(), None)),
                n => Err(format!(
                    "{n} valid code-signing identities are named {wanted:?}: pass --sign with \
                     the SHA-1 hash of the one to use ({})",
                    found
                        .iter()
                        .map(|i| i.hash.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            }
        }
    }
}

/// What an install did after the service was stopped, so that it can be
/// put back.
#[derive(Default)]
struct Undo {
    /// Destinations replaced, with the previous file's name aside (`None`:
    /// there was none).
    replaced: Vec<(PathBuf, Option<PathBuf>)>,
    /// Files moved aside (obsolete), with their name aside.
    removed: Vec<(PathBuf, PathBuf)>,
    /// The configuration, written now.
    config: Option<PathBuf>,
    /// The plist was written; what it was before (`None`: there was none).
    plist_written: bool,
    previous_plist: Option<String>,
}

impl Undo {
    /// Put `staged` in place of `dest`, keeping the previous file aside.
    fn replace(&mut self, staged: &Path, dest: &Path) -> Result<(), String> {
        let kept = if fs::symlink_metadata(dest).is_ok() {
            let aside = beside(dest, "old");
            let _ = fs::remove_file(&aside);
            fs::hard_link(dest, &aside).map_err(|e| format!("{}: {e}", dest.display()))?;
            Some(aside)
        } else {
            None
        };
        if let Err(e) = fs::rename(staged, dest) {
            if let Some(aside) = &kept {
                let _ = fs::remove_file(aside);
            }
            return Err(format!("{}: {e}", dest.display()));
        }
        self.replaced.push((dest.to_path_buf(), kept));
        Ok(())
    }

    /// Move `path` aside.
    fn remove(&mut self, path: &Path) -> Result<(), String> {
        let aside = beside(path, "old");
        fs::rename(path, &aside).map_err(|e| format!("{}: {e}", path.display()))?;
        self.removed.push((path.to_path_buf(), aside));
        Ok(())
    }

    /// Put back everything (in reverse).
    fn roll_back(self, plan: &Plan) {
        if self.plist_written {
            let _ = match self.previous_plist {
                Some(text) => agent::write_plist(plan, &text).map_err(|e| e.to_string()),
                None => agent::remove_plist(plan)
                    .map(drop)
                    .map_err(|e| e.to_string()),
            };
        }
        if let Some(config) = self.config {
            let _ = fs::remove_file(config);
        }
        for (path, aside) in self.removed.into_iter().rev() {
            let _ = fs::rename(aside, path);
        }
        for (dest, kept) in self.replaced.into_iter().rev() {
            match kept {
                Some(aside) => {
                    let _ = fs::rename(aside, dest);
                }
                None => {
                    let _ = fs::remove_file(dest);
                }
            }
        }
    }

    /// The new set stays: the previous files go.
    fn commit(self) {
        for (_, kept) in self.replaced {
            if let Some(aside) = kept {
                let _ = fs::remove_file(aside);
            }
        }
        for (_, aside) in self.removed {
            let _ = fs::remove_file(aside);
        }
    }
}

/// Wait until the started service shows a process (at most `waits.start`)
/// that is still the same `waits.settle` later.
fn confirm_started(sys: &mut dyn System, waits: Waits) -> Result<u32, String> {
    let settle = waits.settle;
    let until = Instant::now() + waits.start + settle;
    let mut seen: Option<u32> = None;
    let mut last = String::from("no process");
    loop {
        match sys.loaded() {
            Ok(Agent::Running(pid)) if seen == Some(pid) => return Ok(pid),
            Ok(Agent::Running(pid)) => {
                seen = Some(pid);
                if Instant::now() < until {
                    std::thread::sleep(settle);
                    continue;
                }
            }
            Ok(state) => {
                seen = None;
                last = format!("{state:?}");
            }
            Err(e) => last = format!("launchd cannot say: {e}"),
        }
        if Instant::now() >= until {
            return Err(format!(
                "the service was not seen running within {} s ({last}); see the log",
                (waits.start + settle).as_secs_f64()
            ));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// What a dry run says of the configuration.
enum DryConfig {
    /// None there: this one would be written.
    Default(Value),
    /// The file there, which loads, stays.
    Kept,
    /// The file there does not load (why): the install would refuse.
    Unusable(String),
}

/// The dry run's account of what an install would do.
#[allow(clippy::too_many_arguments)]
fn dry_run(
    opts: &Options,
    layout: &Layout,
    programs: &[Program],
    obsolete: &[PathBuf],
    identity: Option<&Identity>,
    state: Agent,
    config: &DryConfig,
    xml: &str,
    out: &mut dyn Write,
) {
    let _ = writeln!(out, "Dry run: nothing is changed. An install would:");
    for p in programs {
        let _ = writeln!(out, "  copy {} to {}", p.source.display(), p.dest.display());
    }
    if let Some(id) = identity {
        let _ = writeln!(out, "  sign them with {:?} ({})", id.name, id.hash);
    }
    for path in obsolete {
        let _ = writeln!(out, "  remove {} (the build has none)", path.display());
    }
    let _ = writeln!(out, "  wait for a scan in progress, if any, to end");
    if state.is_loaded() {
        let _ = writeln!(out, "  stop the running service (launchctl bootout)");
    }
    match config {
        DryConfig::Default(value) => {
            let _ = writeln!(
                out,
                "  write {}:\n{}",
                layout.config.display(),
                serde_json::to_string_pretty(value).unwrap_or_default()
            );
        }
        DryConfig::Kept => {}
        DryConfig::Unusable(why) => {
            let _ = writeln!(out, "  refuse: {why}");
        }
    }
    let _ = writeln!(out, "  write {}:\n{xml}", layout.agent.plist_path.display());
    if opts.launchd && opts.start {
        let _ = writeln!(out, "  start the service (launchctl bootstrap)");
    }
}

/// Run `scand install`.
///
/// # Errors
/// What stopped the install, as a message; what was done before is said on
/// `out`.
#[allow(clippy::too_many_lines)] // the steps in order
pub fn install(opts: &Options, sys: &mut dyn System, out: &mut dyn Write) -> Result<(), String> {
    let layout = Layout::below(&opts.home);
    // The command lock first, held to the end: no uninstall and no other
    // install runs meanwhile (a dry run changes nothing and takes none).
    let _command = if opts.dry_run {
        None
    } else {
        Some(crate::models::command_lock(&opts.home)?)
    };
    // 1. Everything that can be checked, before anything changes.
    check_managed(&layout)?;
    let programs = programs(opts, &layout, out)?;
    let (identity, note) = choose_identity(&opts.sign, sys)?;
    if let Some(note) = note {
        let _ = writeln!(out, "{note}");
    }
    // `models`: what the model step did, if it ran ([`not_changed`]).
    let ask_launchd = |sys: &mut dyn System, models: Option<bool>| {
        if opts.launchd {
            sys.loaded().map_err(|e| {
                format!(
                    "cannot tell whether the service is loaded ({e}); {}",
                    not_changed(models, false)
                )
            })
        } else {
            Ok(Agent::Absent)
        }
    };
    // launchd must be able to say before the model step changes anything.
    let mut state = ask_launchd(sys, None)?;

    // 2. The models: a download that fails, or a model that the readers need
    // and that is not there, leaves the running service and the installed
    // programs as they were. The model lock is held only within this step.
    let mut models_changed = false;
    // A dry run's: the models an install would provide, which the dry run's
    // check of the configuration counts as there.
    let mut provided: Vec<Provided> = Vec::new();
    if let Some(download) = opts.models {
        let readers = match configured_readers(&layout, &programs) {
            Ok(readers) => readers,
            Err(why) if opts.dry_run => {
                let _ = writeln!(
                    out,
                    "An install would refuse the configuration ({why}); every engine's model is \
                     looked for."
                );
                every_engine_reader()
            }
            Err(why) => {
                return Err(format!(
                    "the configuration is not usable: {why}; fix it and run the install again \
                     (nothing was changed)"
                ));
            }
        };
        let needed = crate::reader::engine::default_model_engines(&readers);
        let asked = crate::models::InstallStep {
            home: &opts.home,
            models: opts.pinned,
            use_env: opts.model_env,
            home_arg: &opts.home_arg(),
            download,
            dry_run: opts.dry_run,
        };
        let step = crate::models::install_step(&asked, &needed, out)?;
        models_changed = step.changed;
        provided = step.provided;
        let _ = writeln!(out);
        // The model step may take long (a download): launchd is asked again.
        state = ask_launchd(sys, (!opts.dry_run).then_some(models_changed))?;
    }

    // What a failure from here on leaves as it was.
    let models_said = (opts.models.is_some() && !opts.dry_run).then_some(models_changed);

    // The configuration as the installed service will load it (with the
    // engine servers it will have, and `bin` for a configuration that names
    // no engine folder): checked before the "up to date" answer and in a dry
    // run (with the models it would provide counted as there). Checked again
    // with the staged programs below.
    let preview = EngineCheck::preview(&layout, &programs)
        .and_then(|check| config_plan(&layout, &programs, &check, &opts.home_arg(), &provided));
    let preview = match preview {
        Ok(plan) => Ok(plan),
        Err(why) if opts.dry_run => Err(why),
        Err(why) => return Err(format!("{why} ({})", not_changed(models_said, false))),
    };
    let obsolete = obsolete(&programs, &layout);
    let plist_for = |shutdown_wait: u64| {
        layout
            .agent
            .spec(&layout.scand(), None, shutdown_wait)
            .map(|spec| (plist_xml(&spec), spec.exit_timeout))
            .map_err(|e| e.to_string())
    };
    let (xml, _) = plist_for(
        preview
            .as_ref()
            .map_or(crate::config::MAX_SHUTDOWN_SECONDS, |plan| {
                plan.config().shutdown_wait.as_secs()
            }),
    )?;
    let running = state.pid();

    // 3. Nothing more to do?
    let previous_plist = read_regular_nofollow(&layout.agent.plist_path, 1 << 20)
        .ok()
        .and_then(|b| String::from_utf8(b).ok());
    let previous = read_manifest(&layout);
    let same_files = previous
        .as_ref()
        .is_some_and(|m| installed_as_recorded(m, &programs, &layout, identity.as_ref()));
    let up_to_date = same_files
        && matches!(preview, Ok(ConfigPlan::Existing(_)))
        && obsolete.is_empty()
        && previous_plist.as_deref() == Some(xml.as_str())
        && (running.is_some() || !opts.start || !opts.launchd);
    if up_to_date {
        if models_changed {
            let _ = writeln!(
                out,
                "scand is up to date: the programs, the configuration and the service were not \
                 changed (the models were, above)."
            );
        } else {
            let _ = writeln!(out, "scand is up to date: nothing changed.");
        }
        summary(
            &layout,
            &programs,
            identity.as_ref(),
            running,
            false,
            opts,
            out,
        );
        return Ok(());
    }
    if opts.dry_run {
        let config = match preview {
            Ok(ConfigPlan::Default(value, _)) => DryConfig::Default(value),
            Ok(ConfigPlan::Existing(_)) => DryConfig::Kept,
            Err(why) => DryConfig::Unusable(why),
        };
        dry_run(
            opts,
            &layout,
            &programs,
            &obsolete,
            identity.as_ref(),
            state,
            &config,
            &xml,
            out,
        );
        return Ok(());
    }

    // 4. Stage every program beside its destination, signed.
    program_dir(&layout.support, 0o700)?;
    program_dir(&layout.bin, 0o755)?;
    if programs.iter().any(|p| p.dest.starts_with(&layout.engines)) {
        program_dir(&layout.engines, 0o755)?;
    }
    let mut ready = Vec::new();
    let mut installed = Vec::new();
    for p in &programs {
        let copy = copy_staged(p).inspect_err(|_| clean(&ready))?;
        ready.push(copy.clone());
        if let Some(id) = &identity
            && let Err(why) = sys.sign(&copy, &id.hash, &p.identifier)
        {
            clean(&ready);
            return Err(format!("signing {} failed: {why}", p.dest.display()));
        }
        let hash = sha256_file(&copy).map_err(|e| {
            clean(&ready);
            format!("{}: {e}", copy.display())
        })?;
        installed.push(hash);
    }
    // The configuration as it will be (with the staged engine servers), and
    // no other daemon: still before the service is touched.
    let plan = EngineCheck::staged(&layout, &programs, &ready)
        .and_then(|check| config_plan(&layout, &programs, &check, &opts.home_arg(), &[]))
        .map_err(|why| {
            clean(&ready);
            format!("{why} ({})", not_changed(models_said, true))
        })?;
    let spool = plan.config().spool_dir.clone();
    // The locks are looked at in every folder a live daemon or worker may
    // use: the recorded one, the configured one, the default one.
    let spools = layout.spools(Some(&spool));
    let (xml, exit_timeout) =
        plist_for(plan.config().shutdown_wait.as_secs()).inspect_err(|_| clean(&ready))?;
    // No daemon but the agent's (with --home and --no-start too: none) may
    // hold a daemon lock, before the service is touched.
    no_other_daemon(&spools, running).map_err(|why| {
        clean(&ready);
        format!("{why}; {}", not_changed(models_said, true))
    })?;

    // 5. A scan in progress ends first; then the service stops.
    wait_for_lease(&spools, opts.waits.lease, out).map_err(|why| {
        clean(&ready);
        format!(
            "{why}; {} (it runs on): run the install again later",
            not_changed(models_said, true)
        )
    })?;
    // After the stop, what a failure leaves as it was.
    let not_replaced = "the programs, the configuration and the plist were not replaced";
    let stop_wait = opts
        .waits
        .stop
        .unwrap_or_else(|| Duration::from_secs(exit_timeout + 30));
    if state.is_loaded() {
        let _ = writeln!(
            out,
            "Stopping the running service (a scan in progress finishes first; up to {} s)...",
            stop_wait.as_secs()
        );
        let _ = out.flush();
        if let Err(why) = sys.bootout() {
            clean(&ready);
            return Err(format!(
                "the running service could not be stopped: {why}; {not_replaced}"
            ));
        }
        if let Err(why) = wait_unloaded(sys, stop_wait) {
            clean(&ready);
            return Err(format!(
                "{why}; the service was told to stop, and {not_replaced} (see `scand status`, \
                 then run the install again)"
            ));
        }
    }
    // With the service stopped (or none loaded), no daemon at all may hold
    // a daemon lock: one started by hand would run the programs about to be
    // replaced.
    if let Err(why) =
        wait_for_lease(&spools, opts.waits.lease, out).and_then(|()| no_other_daemon(&spools, None))
    {
        clean(&ready);
        let restarted = restart_old(&layout, state, sys);
        return Err(format!("{why}; {not_replaced}{restarted}"));
    }

    // 6. Into place, keeping the previous set until the new one runs.
    let mut undo = Undo::default();
    let placed = place(
        &programs,
        &ready,
        &obsolete,
        &plan,
        &layout,
        &xml,
        previous_plist,
        &mut undo,
    );
    if let Err(why) = placed {
        clean(&ready);
        undo.roll_back(&layout.agent);
        let restarted = restart_old(&layout, state, sys);
        return Err(format!(
            "{why}; what was installed before was put back{restarted}"
        ));
    }

    // 7. Started, and seen running.
    let mut pid = None;
    if opts.launchd && opts.start {
        // Only a service this install bootstrapped is booted out on failure,
        // never one it merely finds loaded.
        let mut bootstrapped = false;
        let started = no_other_daemon(&spools, None)
            .and_then(|()| {
                sys.bootstrap(&layout.agent.plist_path)
                    .map_err(|why| format!("the service could not be started: {why}"))
            })
            .and_then(|()| {
                bootstrapped = true;
                confirm_started(sys, opts.waits)
            });
        match started {
            Ok(started) => pid = Some(started),
            Err(why) => {
                // The new service is unloaded before the old one comes back.
                if bootstrapped && sys.loaded().map_or(true, Agent::is_loaded) {
                    let _ = sys.bootout();
                    let _ = wait_unloaded(sys, stop_wait);
                }
                undo.roll_back(&layout.agent);
                let restarted = restart_old(&layout, state, sys);
                return Err(format!(
                    "{why}; what was installed before was put back{restarted}"
                ));
            }
        }
    }
    // The new version runs (or is in place): it stays, whether or not its
    // record can be written.
    let recorded = write_atomic(
        &layout.manifest,
        serde_json::to_string_pretty(&manifest_json(
            &programs,
            &installed,
            &layout,
            identity.as_ref(),
            &spool,
        ))
        .unwrap_or_default()
        .as_bytes(),
    );
    let wrote_config = undo.config.is_some();
    undo.commit();
    summary(
        &layout,
        &programs,
        identity.as_ref(),
        pid,
        wrote_config,
        opts,
        out,
    );
    if previous.is_none() && pid.is_some() {
        // The first install: a daemon started by hand from an earlier
        // version holds no daemon lock, so the check above cannot see it.
        let _ = writeln!(
            out,
            "\nIf you ran `scand daemon` by hand before, stop it now (Ctrl-C in its terminal): \
             a daemon of an earlier version holds no daemon lock, so this install cannot see \
             it, and both would watch the scanner."
        );
    }
    recorded.map_err(|why| {
        format!(
            "the new version {}, but the record of what was installed could not be written \
             ({why}): the record is stale, so the next install does not take scand for up to \
             date; run the install again",
            pid.map_or_else(
                || "is in place".to_owned(),
                |pid| format!("runs (process {pid})")
            )
        )
    })
}

/// Step 6: the programs into place, the obsolete ones aside, the
/// configuration if there is none, the plist; each recorded in `undo`.
#[allow(clippy::too_many_arguments)]
fn place(
    programs: &[Program],
    ready: &[PathBuf],
    obsolete: &[PathBuf],
    plan: &ConfigPlan,
    layout: &Layout,
    xml: &str,
    previous_plist: Option<String>,
    undo: &mut Undo,
) -> Result<(), String> {
    for (p, copy) in programs.iter().zip(ready) {
        undo.replace(copy, &p.dest)?;
    }
    for path in obsolete {
        undo.remove(path)?;
    }
    if let ConfigPlan::Default(value, _) = plan {
        write_config(&layout.config, value, undo)?;
    }
    undo.plist_written = true;
    undo.previous_plist = previous_plist;
    agent::write_plist(&layout.agent, xml).map_err(|e| e.to_string())
}

/// Start the old service again if it was loaded (`state`) and its plist is
/// there; what to add to the error.
fn restart_old(layout: &Layout, state: Agent, sys: &mut dyn System) -> String {
    if !state.is_loaded() {
        return String::new();
    }
    if !layout.agent.plist_path.is_file() {
        return "; the old service has no plist to start from and stays stopped".to_owned();
    }
    match sys.bootstrap(&layout.agent.plist_path) {
        Ok(()) => " and the old service was started again".to_owned(),
        Err(why) => format!("; the old service could not be started again ({why})"),
    }
}

/// What an install that stops before it touches the service leaves as it
/// was. `models`: `None` if the model step did not run, else whether it
/// changed scand's model folder; `staged`: whether programs were staged
/// (their folders may have been made; the staged copies are removed).
/// "Nothing was changed" only when neither happened.
fn not_changed(models: Option<bool>, staged: bool) -> String {
    let kept = "the programs, the configuration and the service were not changed";
    match models {
        None if !staged => "nothing was changed".to_owned(),
        None => kept.to_owned(),
        Some(false) => format!("{kept}; the models were checked"),
        Some(true) => format!("{kept}; the models were provided (see above)"),
    }
}

fn clean(files: &[PathBuf]) {
    for file in files {
        let _ = fs::remove_file(file);
    }
}

/// Write the configuration (owner only); never over an existing file. The
/// file is registered in `undo` as soon as it is made, before anything is
/// written into it, so that a failed write is undone too.
fn write_config(path: &Path, value: &Value, undo: &mut Undo) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        program_dir(dir, 0o700)?;
    }
    let mut text = serde_json::to_string_pretty(value).unwrap_or_default();
    text.push('\n');
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    undo.config = Some(path.to_path_buf());
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// What is installed and where, and what to expect.
fn summary(
    layout: &Layout,
    programs: &[Program],
    identity: Option<&Identity>,
    pid: Option<u32>,
    wrote_config: bool,
    opts: &Options,
    out: &mut dyn Write,
) {
    let signed = identity.map_or_else(
        || "signed ad hoc by the linker".to_owned(),
        |id| format!("signed with {:?}", id.name),
    );
    let _ = writeln!(out, "\nInstalled ({signed}):");
    for p in programs {
        let _ = writeln!(out, "  {}", p.dest.display());
    }
    let _ = writeln!(
        out,
        "Configuration: {} ({})",
        layout.config.display(),
        if wrote_config {
            "written now with the engine readers; edit it to change the settings"
        } else {
            "yours, unchanged"
        }
    );
    let _ = writeln!(
        out,
        "               (a change takes effect when the service starts again)"
    );
    let _ = writeln!(out, "Agent:         {}", layout.agent.plist_path.display());
    let log = layout.agent.log_file();
    let _ = writeln!(out, "Log:           {}", log.display());
    let service = match (opts.launchd, opts.start, pid) {
        (false, _, _) => "not started (--home: launchd is not used)".to_owned(),
        (true, false, _) => "not started (--no-start)".to_owned(),
        (true, true, Some(pid)) => format!("running, process {pid}"),
        (true, true, None) => "running".to_owned(),
    };
    let _ = writeln!(out, "Service:       {service}");
    let scand = shell_quote(&layout.scand().to_string_lossy());
    // With --home, every command named here needs it too.
    let home = opts.home_arg();
    let _ = writeln!(
        out,
        "\n  see the log:   tail -f {}\n  status:        {scand} status{home}\n  update:        git pull && ./install.sh{home}\n  uninstall:     {scand} uninstall{home}   (--purge also removes the configuration and logs)",
        shell_quote(&log.to_string_lossy())
    );
    let _ = writeln!(
        out,
        "\nmacOS asks once, the first time the service needs it:\n  \
         - Local Network (to find the scanner and talk to it): allow it.\n  \
         - Desktop folder (to save the PDFs): allow it; asked at the service's start.\n  \
         Both are in System Settings, Privacy & Security, if refused."
    );
    if identity.is_none() {
        let _ = writeln!(
            out,
            "  These grants are tied to the program's signature. Signed ad hoc, each update is \
             a new program to macOS, which may ask again. To sign with a fixed identity, set \
             {SIGN_VAR} (or pass --sign) to a code-signing identity in your keychain, such as \
             an Apple Development certificate, or create one named {DEFAULT_IDENTITY:?}, which \
             is used without asking (README, \"Signing\")."
        );
    }
}

/// What `scand uninstall` was asked.
#[derive(Debug, Clone)]
pub struct UninstallOptions {
    pub purge: bool,
    pub dry_run: bool,
    pub home: PathBuf,
    pub launchd: bool,
    /// How long to wait, each time, for a scan in progress ([`LEASE_WAIT`]).
    pub lease_wait: Duration,
}

/// Remove the file `path` (a symbolic link itself, never what it points
/// to); say so.
fn remove_file(path: &Path, dry_run: bool, out: &mut dyn Write) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
        Ok(meta) if meta.is_dir() => {
            return Err(format!(
                "{}: a folder where a file was expected",
                path.display()
            ));
        }
        Ok(_) => {}
    }
    if !dry_run {
        fs::remove_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let _ = writeln!(out, "  removed {}", path.display());
    Ok(())
}

/// The uninstall up to its first removal: no daemon but the agent's holds a
/// daemon lock in `spools`, a scan in progress is waited for, the service
/// (`state`) is stopped, the lease is waited for again, and then no daemon
/// at all may hold a daemon lock (one started by hand runs the programs
/// about to be removed). A dry run says what it would do. Returns whether
/// the uninstall goes on (a dry run that would stop here says so and ends).
///
/// # Errors
/// What stopped it, and what was done.
fn stop_for_uninstall(
    opts: &UninstallOptions,
    layout: &Layout,
    sys: &mut dyn System,
    state: Agent,
    spools: &[PathBuf],
    out: &mut dyn Write,
) -> Result<bool, String> {
    if let Err(why) = no_other_daemon(spools, state.pid()) {
        if opts.dry_run {
            let _ = writeln!(
                out,
                "Dry run: nothing is changed. An uninstall would stop here: {why}"
            );
            return Ok(false);
        }
        return Err(format!("{why}; nothing was changed"));
    }
    if opts.dry_run {
        let _ = writeln!(out, "Dry run: nothing is changed. An uninstall would:");
        let _ = writeln!(out, "  wait for a scan in progress, if any, to end");
    } else {
        wait_for_lease(spools, opts.lease_wait, out)
            .map_err(|why| format!("{why}; nothing was changed: run the uninstall again later"))?;
    }
    if state.is_loaded() {
        let wait = agent::EXIT_MARGIN + shutdown_wait(layout) + 30;
        let _ = writeln!(
            out,
            "  stop the service (a scan in progress finishes first; up to {wait} s)"
        );
        if !opts.dry_run {
            sys.bootout().map_err(|why| {
                format!("the service could not be stopped: {why}; nothing was removed")
            })?;
            wait_unloaded(sys, Duration::from_secs(wait)).map_err(|why| {
                format!("{why}; the service was told to stop, and nothing was removed")
            })?;
        }
    }
    if !opts.dry_run {
        wait_for_lease(spools, opts.lease_wait, out).map_err(|why| {
            format!(
                "{why}; the service is stopped, but nothing was removed: run the uninstall again \
                 once the scan has ended"
            )
        })?;
        no_other_daemon(spools, None).map_err(|why| {
            format!("{why}; nothing was removed: run the uninstall again once it has ended")
        })?;
    }
    Ok(true)
}

/// The spool folder the configuration names (`None`: none named, or no
/// configuration: the default one). The file is read as the load reads it,
/// but only `spool_dir` is taken (an engine reader whose programs are gone
/// does not hide it); a file that cannot be read, or a `spool_dir` that the
/// load would refuse, is said on `out`, not taken for the default.
fn configured_spool(layout: &Layout, out: &mut dyn Write) -> Option<PathBuf> {
    let unknown = |why: &str, out: &mut dyn Write| {
        let _ = writeln!(
            out,
            "warning: the configuration {} cannot be used ({why}), so the spool folder it names \
             is not known; the recorded and the default ones are looked at",
            layout.config.display()
        );
        None
    };
    match crate::config::read_raw(&layout.config) {
        Ok(raw) => match raw.spool_dir {
            Some(dir) if dir.is_absolute() => Some(dir),
            Some(dir) => unknown(
                &format!("spool_dir {} is not an absolute path", dir.display()),
                out,
            ),
            None => None,
        },
        Err(crate::config::ConfigError::Read {
            kind: io::ErrorKind::NotFound,
            ..
        }) => None,
        Err(e) => unknown(&e.to_string(), out),
    }
}

/// The jobs (not yet published) in the spool folder `dir`: its entries
/// whose names do not start with a dot.
fn spool_jobs(dir: &Path) -> usize {
    fs::read_dir(dir).map_or(0, |entries| {
        entries
            .filter_map(Result::ok)
            .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
            .count()
    })
}

/// Remove `dir` if it is empty.
fn remove_empty_dir(dir: &Path, dry_run: bool) {
    if !dry_run {
        let _ = fs::remove_dir(dir);
    }
}

/// Run `scand uninstall`: the agent and the programs go; the configuration,
/// the certificate pin, the spool and the logs stay unless `purge` (and a
/// spool that still holds jobs always stays). Documents are never touched.
///
/// # Errors
/// What stopped it, as a message.
pub fn uninstall(
    opts: &UninstallOptions,
    sys: &mut dyn System,
    out: &mut dyn Write,
) -> Result<(), String> {
    let layout = Layout::below(&opts.home);
    // Before anything is removed: no install or other uninstall runs (the
    // command lock, held to the end), the folders are scand's (the same
    // check as the install's), and no install may be working on the models
    // (the model lock, held to the end; taken before the service's locks
    // are looked at). A dry run takes neither lock.
    let _command = if opts.dry_run {
        None
    } else {
        Some(crate::models::command_lock(&opts.home)?)
    };
    check_managed(&layout)?;
    let _models_lock = crate::models::begin_uninstall(&opts.home, opts.dry_run)?;
    // Every spool folder a live daemon or worker may use: the recorded one
    // (read before the manifest goes), the configured one, the default. A
    // configuration that does not load is said, not taken for the default.
    let configured = configured_spool(&layout, out);
    let spools = layout.spools(configured.as_deref());
    let state = if opts.launchd {
        sys.loaded().map_err(|e| {
            format!("cannot tell whether the service is loaded ({e}); nothing was changed")
        })?
    } else {
        Agent::Absent
    };
    if !stop_for_uninstall(opts, &layout, sys, state, &spools, out)? {
        return Ok(());
    }
    remove_file(&layout.agent.plist_path, opts.dry_run, out)?;
    for file in [layout.scand(), layout.bin.join(HELPER)]
        .into_iter()
        .chain(ENGINE_PROGRAMS.iter().map(|n| layout.engines.join(n)))
        .chain([layout.manifest.clone()])
    {
        remove_file(&file, opts.dry_run, out)?;
    }
    remove_empty_dir(&layout.bin, opts.dry_run);
    remove_empty_dir(&layout.engines, opts.dry_run);
    crate::models::uninstall(&opts.home, opts.dry_run, out)?;
    let pin = layout.support.join("escl-pin.json");
    let purged = opts.purge && purge(&layout, &pin, opts.dry_run, out)?;
    let kept: &[&Path] = if opts.purge {
        &[]
    } else {
        &[&layout.config, &pin, &layout.agent.log_dir]
    };
    let default_spool = layout.default_spool();
    let spools: Vec<&Path> = spools
        .iter()
        .map(PathBuf::as_path)
        .filter(|dir| !(purged && *dir == default_spool))
        .collect();
    list_kept(kept, &spools, out);
    Ok(())
}

/// What `--purge` removes besides: the configuration, the certificate pin
/// `pin`, the logs, and the default spool folder if it holds no job and no
/// process holds either of its locks (a held lock file is never unlinked):
/// its locks, then the folder if it is empty. Only the default spool folder
/// is scand's to remove. Returns whether it was removed.
fn purge(layout: &Layout, pin: &Path, dry_run: bool, out: &mut dyn Write) -> Result<bool, String> {
    let log = layout.agent.log_file();
    for file in [
        layout.config.clone(),
        pin.to_path_buf(),
        log.clone(),
        crate::daemon::logfile::old_path(&log),
    ] {
        remove_file(&file, dry_run, out)?;
    }
    remove_empty_dir(&layout.agent.log_dir, dry_run);
    let spool = layout.default_spool();
    let free = |name: &str| matches!(lease::probe(&spool.join(name)), Ok(lease::State::Free));
    let removed = spool_jobs(&spool) == 0
        && fs::symlink_metadata(&spool).is_ok_and(|m| m.is_dir())
        && free(lease::DAEMON_LOCK)
        && free(lease::WORKER_LEASE);
    if removed {
        for name in [lease::DAEMON_LOCK, lease::WORKER_LEASE] {
            remove_file(&spool.join(name), dry_run, &mut io::sink())?;
        }
        remove_empty_dir(&spool, dry_run);
        let _ = writeln!(out, "  removed {}", spool.display());
    }
    remove_empty_dir(&layout.support, dry_run);
    Ok(removed)
}

/// What an uninstall leaves: `kept` (those there), the spool folders
/// (those there, each with its unpublished jobs), and what is never
/// touched.
fn list_kept(kept: &[&Path], spools: &[&Path], out: &mut dyn Write) {
    let _ = writeln!(out, "\nKept:");
    for path in kept.iter().filter(|p| p.exists()) {
        let _ = writeln!(out, "  {}", path.display());
    }
    for dir in spools.iter().filter(|d| d.exists()) {
        match spool_jobs(dir) {
            0 => {
                let _ = writeln!(out, "  {}", dir.display());
            }
            jobs => {
                let _ = writeln!(
                    out,
                    "  {} ({jobs} job(s) not yet published: their pages are kept)",
                    dir.display()
                );
            }
        }
    }
    let _ = writeln!(out, "  your documents (never touched)");
    let _ = writeln!(
        out,
        "  the model files in LM Studio's folders and the Hugging Face cache (never touched)"
    );
}

/// Run `scand status`: what is installed, whether the service runs, where
/// the log is, and its last lines (counts and paths only, never document
/// text: the log holds none).
pub fn status(home: &Path, launchd: bool, sys: &mut dyn System, out: &mut dyn Write) {
    let layout = Layout::below(home);
    let manifest = read_manifest(&layout);
    match &manifest {
        Some(m) => {
            let identity = m["identity"]
                .as_str()
                .map_or_else(|| "ad hoc".to_owned(), |i| format!("{i:?}"));
            let _ = writeln!(
                out,
                "Installed:     scand {} in {} (signed {identity})",
                m["version"].as_str().unwrap_or("?"),
                layout.bin.display()
            );
        }
        None => {
            let _ = writeln!(
                out,
                "Installed:     no (run ./install.sh{} in the checkout)",
                crate::models::home_arg(home, !launchd)
            );
        }
    }
    let service = if launchd {
        match sys.loaded() {
            Ok(Agent::Absent) => "not loaded".to_owned(),
            Ok(Agent::Loaded) => "loaded, not running".to_owned(),
            Ok(Agent::Running(pid)) => format!("running, process {pid}"),
            Err(e) => format!("unknown: {e}"),
        }
    } else {
        "not looked at (--home)".to_owned()
    };
    let _ = writeln!(out, "Service:       {service}");
    // The running daemon's start: its lock, in whichever of the spool
    // folders it may use.
    let configured = configured_spool(&layout, &mut io::sink());
    let since = layout
        .spools(configured.as_deref())
        .iter()
        .find_map(|dir| lease::held_since(&lease::daemon_lock(dir)));
    let changed = fs::symlink_metadata(&layout.config)
        .ok()
        .and_then(|m| m.modified().ok())
        .zip(since)
        .is_some_and(|(config, daemon)| config > daemon);
    let _ = writeln!(
        out,
        "Configuration: {}{}",
        layout.config.display(),
        if !layout.config.exists() {
            " (none)"
        } else if changed {
            " (changed after the running daemon started: it takes effect when the daemon \
             starts again)"
        } else {
            ""
        }
    );
    let log = layout.agent.log_file();
    let _ = writeln!(out, "Log:           {}", log.display());
    match crate::daemon::logfile::tail(&log, crate::daemon::logfile::TAIL_BYTES, 10) {
        Ok(Some(lines)) => {
            let _ = writeln!(out, "\nThe log's last lines:");
            for line in &lines {
                let _ = writeln!(out, "  {line}");
            }
        }
        Ok(None) => {}
        Err(e) => {
            let _ = writeln!(out, "  (not shown: {e})");
        }
    }
}

// ---- the commands ----------------------------------------------------------------------------------

const INSTALL_USAGE: &str = "usage: scand install [--from DIR] [--engine FILE]... \
[--sign IDENTITY | --no-sign] [--yes | --no-download] [--no-start] [--dry-run] [--home DIR]";
const UNINSTALL_USAGE: &str = "usage: scand uninstall [--purge] [--dry-run] [--home DIR]";
const STATUS_USAGE: &str = "usage: scand status [--verify] [--home DIR]";

/// Exit status of a wrong command line.
const EXIT_USAGE: u8 = 2;

fn usage(err: &mut dyn Write, command: &str, why: &str, text: &str) -> u8 {
    let _ = writeln!(err, "scand {command}: {why}\n{text}");
    EXIT_USAGE
}

/// The value after `option`, as an absolute path.
fn path_value(option: &str, value: Option<&std::ffi::OsString>) -> Result<PathBuf, String> {
    let value = value.ok_or_else(|| format!("{option} needs a value"))?;
    crate::pipeline::cli::check_value(option, value)?;
    std::path::absolute(value).map_err(|e| format!("{option}: {e}"))
}

/// The home folder: `--home DIR` (launchd then is not used) or `HOME`,
/// which must be an absolute path.
fn home_of(
    given: Option<PathBuf>,
    env: &crate::daemon::cli::Env,
) -> Result<(PathBuf, bool), String> {
    if let Some(home) = given {
        return Ok((home, false));
    }
    match env.home.clone() {
        None => Err("there is no home directory (HOME is not set)".to_owned()),
        Some(home) if home.as_os_str().is_empty() => {
            Err("there is no home directory (HOME is empty)".to_owned())
        }
        Some(home) if !home.is_absolute() => Err(format!(
            "HOME is not an absolute path ({}); refused",
            home.display()
        )),
        Some(home) => Ok((home, true)),
    }
}

/// Run `scand install`.
pub fn run_install(
    args: &[std::ffi::OsString],
    env: &crate::daemon::cli::Env,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let mut from = env.exe.parent().map(Path::to_path_buf);
    let mut engines = Vec::new();
    let mut sign = std::env::var(SIGN_VAR)
        .ok()
        .filter(|name| !name.is_empty())
        .map_or(Sign::Auto, Sign::Identity);
    let (mut start, mut dry_run) = (true, false);
    let mut home = None;
    let mut download = crate::models::Download::Ask;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let option = arg.to_str().unwrap_or("");
        let parsed = match option {
            "--from" => path_value(option, rest.next()).map(|p| from = Some(p)),
            "--engine" => path_value(option, rest.next()).map(|p| engines.push(p)),
            "--home" => path_value(option, rest.next()).map(|p| home = Some(p)),
            "--sign" => match rest.next().and_then(|v| v.to_str()) {
                Some(name) if !name.is_empty() && !name.starts_with("--") => {
                    sign = Sign::Identity(name.to_owned());
                    Ok(())
                }
                _ => Err("--sign needs an identity's name".to_owned()),
            },
            "--no-sign" => {
                sign = Sign::Off;
                Ok(())
            }
            "--no-start" => {
                start = false;
                Ok(())
            }
            "--dry-run" => {
                dry_run = true;
                Ok(())
            }
            "--yes" | "--no-download" if download != crate::models::Download::Ask => {
                Err("--yes and --no-download cannot be used together".to_owned())
            }
            "--yes" => {
                download = crate::models::Download::Yes;
                Ok(())
            }
            "--no-download" => {
                download = crate::models::Download::No;
                Ok(())
            }
            _ => Err(format!("unexpected {}", arg.to_string_lossy())),
        };
        if let Err(why) = parsed {
            return usage(err, "install", &why, INSTALL_USAGE);
        }
    }
    let (home, launchd) = match home_of(home, env) {
        Ok(found) => found,
        Err(why) => return usage(err, "install", &why, INSTALL_USAGE),
    };
    let Some(from) = from else {
        return usage(err, "install", "no folder to install from", INSTALL_USAGE);
    };
    let opts = Options {
        from,
        engines,
        sign,
        start,
        dry_run,
        home,
        launchd,
        models: Some(download),
        pinned: crate::models::manifest::pinned(),
        model_env: launchd,
        waits: Waits::REAL,
    };
    match install(&opts, &mut MacSystem { uid: env.uid }, out) {
        Ok(()) => 0,
        Err(why) => {
            let _ = writeln!(err, "scand install: {why}");
            1
        }
    }
}

/// Run `scand uninstall`.
pub fn run_uninstall(
    args: &[std::ffi::OsString],
    env: &crate::daemon::cli::Env,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let (mut purge, mut dry_run, mut home) = (false, false, None);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let parsed = match arg.to_str().unwrap_or("") {
            "--purge" => {
                purge = true;
                Ok(())
            }
            "--dry-run" => {
                dry_run = true;
                Ok(())
            }
            "--home" => path_value("--home", rest.next()).map(|p| home = Some(p)),
            _ => Err(format!("unexpected {}", arg.to_string_lossy())),
        };
        if let Err(why) = parsed {
            return usage(err, "uninstall", &why, UNINSTALL_USAGE);
        }
    }
    let (home, launchd) = match home_of(home, env) {
        Ok(found) => found,
        Err(why) => return usage(err, "uninstall", &why, UNINSTALL_USAGE),
    };
    let opts = UninstallOptions {
        purge,
        dry_run,
        home,
        launchd,
        lease_wait: LEASE_WAIT,
    };
    match uninstall(&opts, &mut MacSystem { uid: env.uid }, out) {
        Ok(()) => 0,
        Err(why) => {
            let _ = writeln!(err, "scand uninstall: {why}");
            1
        }
    }
}

/// Run `scand status`.
pub fn run_status(
    args: &[std::ffi::OsString],
    env: &crate::daemon::cli::Env,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let (mut home, mut verify) = (None, false);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let parsed = match arg.to_str().unwrap_or("") {
            "--home" => path_value("--home", rest.next()).map(|p| home = Some(p)),
            "--verify" => {
                verify = true;
                Ok(())
            }
            _ => Err(format!("unexpected {}", arg.to_string_lossy())),
        };
        if let Err(why) = parsed {
            return usage(err, "status", &why, STATUS_USAGE);
        }
    }
    let (home, launchd) = match home_of(home, env) {
        Ok(found) => found,
        Err(why) => return usage(err, "status", &why, STATUS_USAGE),
    };
    status(&home, launchd, &mut MacSystem { uid: env.uid }, out);
    let _ = writeln!(out);
    crate::models::report(
        &home,
        verify,
        &crate::models::home_arg(&home, !launchd),
        out,
    );
    0
}

#[cfg(test)]
mod tests;
