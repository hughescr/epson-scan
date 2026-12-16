//! `scand install`, `scand uninstall`, `scand status` and `scand bundle`:
//! the service, from a checkout to `/Applications/Scand.app` and a running
//! login job, in one command.
//!
//! ```text
//! scand install [--from DIR] [--engine FILE]... [--sign IDENTITY | --no-sign]
//!               [--yes | --no-download] [--no-start] [--dry-run] [--home DIR]
//! scand uninstall [--purge] [--dry-run] [--home DIR]
//! scand status [--verify] [--home DIR]
//! scand bundle --out DIR [--from DIR] [--engine FILE]... [--sign IDENTITY | --no-sign]
//! ```
//!
//! `./install.sh` in the checkout builds the release programs and runs
//! `target/release/scand install` with the two engine servers; `git pull`
//! and the same command update everything.
//!
//! # Where things go
//!
//! Everything that runs is one application bundle, `/Applications/Scand.app`
//! ([`crate::bundle`]): the window (its main program, which registers the
//! login job with `SMAppService` when it opens), the service `scand`, the
//! name model program, the engine servers, the menu bar helper and the login
//! job's property list. Only `/Applications`: a menu bar item of a program
//! anywhere else is invisible to some users with no error (issue #2, "Trial
//! result"), so if `/Applications` cannot be written the install stops,
//! saying so; it never asks for administrator rights. In a terminal the
//! command is `~/Library/Application Support/scand/bin/scand`, a symbolic
//! link to the service in the bundle. That folder also holds the
//! configuration, the spool, the certificate pin, the models and the install
//! record; the log is in `~/Library/Logs/scand/`.
//!
//! # Only what is proven scand's
//!
//! Every destructive step (a removal, the swap, an unregistration, a
//! boot-out, running a program found on disk) acts only on what is proven
//! to be scand's, proves it again immediately before it acts, and when in
//! doubt keeps the file and says so.
//!
//! # Before anything is done
//!
//! `HOME` must be an absolute path (or `--home DIR` given, resolved once).
//! The folders the commands manage (the service's folder, `bin`, `models`,
//! the log folder) and the applications folder must have no symbolic link
//! anywhere on their paths (`check_roots`); with `--home`, the
//! applications folder must not resolve to the real `/Applications`, nor
//! the service's folder to the real home's. The managed folders must be
//! this user's and not writable by others (`check_managed`). All of it is
//! checked first, so that it stops the command before anything changes.
//! `/Applications` must be writable, and an installed `Scand.app` must be a
//! real folder of this user's that holds only what scand makes
//! ([`crate::bundle::check`]), proven scand's ([`crate::bundle::prove_ours`]:
//! no link at `Contents`, `Contents/MacOS` or the main program, scand's
//! identifier and main program in its `Info.plist`) and the very bundle the
//! install record names with the same tree hash (`prove_installed`);
//! the install refuses anything else, and the uninstall keeps it whole and
//! never runs it. The command link's place must be empty, scand's link into
//! the bundle, or the program the previous version's record says it put
//! there (`LinkPlace`). Files are removed only by their fixed names, and a
//! bundle only member by member through folder handles
//! ([`crate::bundle::remove`]). One set of checks does this for install,
//! uninstall and the service's self-uninstall alike. launchd's answer must
//! be clear: loaded, or explicitly not loaded; a `launchctl` that cannot say
//! stops install and uninstall before they change anything (`status` says
//! "unknown" and goes on), and a wait for the service to stop does not count
//! an unclear answer as stopped.
//!
//! # Install, step by step
//!
//! 1. The managed folders, `/Applications`, the installed bundle and the
//!    command link's place are checked (above); a configuration that names
//!    the engine folder of an earlier version is refused; a staged bundle
//!    an interrupted install left is removed if the staging journal
//!    ([`STAGING_JOURNAL`]) proves it (not in a dry run); the built files
//!    are checked (regular, executable files; the window and the icon must
//!    be there, the name model program and the menu bar helper may be
//!    missing, each with a warning; an engine server not given is kept from
//!    the installed bundle) and hashed; the signing identity is chosen;
//!    launchd is asked whether the service is loaded.
//! 2. The engines' models are found, verified and referred to from
//!    `models/`, or downloaded with consent (`--yes`, `--no-download`; see
//!    [`crate::models`]), under the model lock. This runs every time, also
//!    when the bundle is up to date. A failure, a configuration that is not
//!    JSON, or a model that the configured readers load from `models/` and
//!    that is still missing, stops the install before anything else is
//!    changed.
//! 3. The configuration is checked as the installed service will load it:
//!    the file there, or the default one an install would write, with the
//!    engine servers the service will have (copies in a private temporary
//!    folder outside the home) standing in for the bundle's. One that does
//!    not load stops the install, saying why (a dry run says it would
//!    refuse; it counts the models its model step reports an install would
//!    provide as in place, [`crate::models::Provided`]). The engine servers'
//!    copies are made in a new folder (exclusively, under an unpredictable
//!    name), from which only those copies are removed afterwards. If the
//!    bundle is what was installed
//!    last time (`.installed.json` records what each member was made from,
//!    the hash of the installed tree after signing, and the identity), the
//!    command link is in place, the configuration is there and loads, and
//!    the service runs, there is nothing more to do.
//! 4. The new bundle is made beside the installed one, exclusively, under a
//!    name no other process can predict
//!    (`/Applications/.Scand.app.new-<pid>-<random>`, named in the staging
//!    journal with its folder's device and inode), signed inside out (the
//!    menu bar helper, then each program, then the bundle) and verified with
//!    `codesign --verify --strict --deep`. Then the rest is checked before
//!    the service is touched: the configuration with the staged engine
//!    servers and the models now in place must load, and no `scand daemon`
//!    that is not the service's may hold a daemon lock
//!    ([`crate::daemon::lease`]) in any of the spool folders a live daemon or
//!    worker may use: the recorded one, the configured one and the default
//!    one.
//! 5. A scan in progress is never cut off: the install waits (at most
//!    [`LEASE_WAIT`]) until no job worker holds the worker lease in those
//!    folders, then stops the running service (`launchctl bootout`), waits
//!    until launchd says it is gone, and waits for the lease again; then no
//!    daemon at all may hold a daemon lock there. If the lease or a daemon
//!    lock is still held, nothing is replaced: the old version registers
//!    its job again and the install fails, saying so. An open window of the
//!    old version is closed: only processes whose executable is exactly its
//!    main program ([`System::quit_app`]); one that does not quit is a
//!    warning.
//! 6. The installed bundle is proven again; the new bundle takes its place
//!    in one step (`renamex_np` with `RENAME_SWAP`: the old one is then at
//!    the staged name, kept until the new one runs), so that macOS, which
//!    keys the menu bar permission and position on the bundle's identifier
//!    at that path, sees one app throughout. The command link is made under
//!    an unpredictable name and renamed into place without replacing
//!    anything (scand's previous entry there kept aside). A configuration is
//!    written if there is none (the engine readers of the engines
//!    installed); an existing one is never changed.
//! 7. Unless `--no-start`, the login job is registered through the new
//!    bundle's main program (`scand-app --register-service`, within
//!    [`VERB_WAIT`]; never through `open`), which starts the service, and the
//!    install waits to see it running, with the same process a moment later,
//!    running the program in the bundle just installed; then the window is
//!    opened (`open -g`; a failure is a warning). Only then are the record
//!    written (through a private temporary file, renamed into place) and the
//!    old bundle and link removed, each only if still what was proven. If a
//!    step after the stop fails (a registration that fails or times out
//!    included), the old bundle and link are put back, a configuration this
//!    install wrote is removed, the new bundle is removed, a new service that
//!    this install started (scand's label, the new bundle's program) is
//!    stopped, and the old version registers its job again; a first install
//!    that fails unregisters its job. If the old bundle cannot be exchanged
//!    back, nothing more is removed: the error says where it is kept. If the
//!    service waits for the user's approval in System Settings, the install
//!    keeps the new version and says what to turn on. A record that cannot
//!    be written is not rolled back: the new version stays, and the install
//!    fails, saying that without the record the next install refuses to
//!    replace it. The models are not rolled back: they are the pinned ones
//!    either way.
//!
//! An update is the same command. The old service is stopped (step 5) before
//! its bundle is replaced, and while an install runs it holds the command
//! lock, which the service's self-uninstall honours as the update marker
//! ([`crate::selfwatch`]): an update never removes the models or kills a
//! scan.
//!
//! `--dry-run` says what would be done and does nothing (it removes nothing
//! that was there; the engine servers' copies it makes for its check, in a
//! folder it makes, are all it removes). `--home DIR` installs below another
//! folder (to try it out; it must exist, and is resolved once) and never
//! touches launchd, the registration, the real `/Applications` or the
//! preferences (an applications folder that resolves to the real
//! `/Applications`, or a service's folder that resolves to the one below the
//! user database's home, is refused): the bundle goes to `DIR/Applications`, every default path
//! derives from DIR (the configuration, the engine readers' default model
//! folders and `~/` in a model folder, the models and the locks, the default
//! spool, the log), the Hugging Face variables are not read, and every
//! command a hint names carries `--home DIR`. An absolute path written in the
//! configuration (`spool_dir`, `engine_dir`, a model folder) is used as
//! written: `--home` selects the defaults, it does not confine the
//! configuration.
//!
//! # Uninstall
//!
//! The command lock, then the same checks as the install; then the model
//! lock is taken for the whole uninstall ([`crate::models::begin_uninstall`]),
//! launchd is asked, and the service's locks are looked at in the same spool
//! folders as the install's: no daemon but the service's may hold a daemon
//! lock, a scan in progress is waited for, the service is stopped, the lease
//! is waited for again, no daemon at all may hold a daemon lock, and only
//! then is the window closed (an installed bundle only), the job
//! unregistered (the bundle's main program, `--unregister-service`, only for
//! a bundle proven scand's), and the bundle's members (only the bundle the
//! record names with the same tree), the command link (only scand's), the
//! record and what the records prove is scand's in `models/` removed
//! ([`crate::models::uninstall`]). A bundle not proven, and anything else
//! that is not scand's, is kept and listed. `--purge` also removes the
//! configuration, the pin, the logs, the default spool folder (only if it
//! holds no job and
//! neither lock is held) and the preferences of the app and of the menu bar
//! helper (`defaults delete`; not with `--home`); what is kept lists each of
//! the spool folders that is there, with its jobs.
//!
//! # Locks
//!
//! Taken in this order, never the opposite: the command lock
//! (`~/Library/Caches/scand/.scand-command.lock`, taken without waiting
//! first by `install`, not by a dry run, and by `uninstall`, and held to the
//! end of the command: a second install or uninstall fails at once, saying
//! that another one is running; the service's self-uninstall takes it
//! without waiting too, does nothing destructive if another process holds
//! it or it cannot be taken at all, and once it holds it keeps it through
//! its last check, its removals, the unregistration and the boot-out, to
//! the end of its process); then the model lock beside it (`.scand-models.lock`,
//! taken without waiting by the install's model step and by the whole
//! uninstall); then the service's locks in the spool (`.daemon.lock`, held by
//! the daemon, and `.worker.lock`, the worker lease), which install and
//! uninstall only look at (a shared `flock` that does not wait, let go at
//! once), never hold. `status` takes none.
//!
//! # Signing
//!
//! The bundle is always signed, inside out, so that its seal covers every
//! member: ad hoc (`codesign --sign -`) by default, whose identity is the
//! code's own hash, so each build is a new program to macOS, which may ask
//! for the Desktop and Local Network permissions again after an update. With
//! a code-signing identity in the keychain it is signed with that instead
//! (the identity's SHA-1 hash), with the hardened runtime (`--options
//! runtime`), under fixed identifiers ([`crate::bundle::signing_id`]), so
//! updates keep one identity. The keychain is asked with `security
//! find-identity -v -p codesigning` (valid identities only). `--sign NAME` (a
//! name, or a SHA-1 hash) uses that identity, and so does
//! `SCAND_SIGN_IDENTITY` ([`SIGN_VAR`]) when neither flag is given: it must
//! match exactly one valid identity, and a keychain that cannot be asked is
//! an error. Otherwise an identity named [`DEFAULT_IDENTITY`] is used if the
//! keychain has exactly one; if the keychain cannot be asked, or has several
//! by that name, the install says so and signs ad hoc. `--no-sign` signs ad
//! hoc. This program never creates an identity (README, "Signing").

use std::collections::BTreeMap;
use std::fs::{self, DirBuilder};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use rustix::fs::{Access, CWD, RenameFlags, renameat_with};
use serde_json::{Value, json};

use crate::agent::{self, shell_quote};
use crate::bundle::{self, Sources};
use crate::config::{CONFIG_RELATIVE, Config, DaemonArgs, Raw, load_providing};
use crate::daemon::lease;
use crate::fsguard;
use crate::models::Provided;
use crate::notify::NotifyMode;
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
pub const ENGINE_PROGRAMS: [&str; 2] = bundle::ENGINE_EXES;

/// Where applications go (with `--home DIR`: `DIR/Applications`).
pub const APPLICATIONS: &str = "/Applications";

/// The preferences domains `--purge` removes: the app's and the menu bar
/// helper's (its item's position), both scand's own identifiers.
pub const PREFERENCE_DOMAINS: [&str; 2] = [bundle::BUNDLE_ID, bundle::HELPER_ID];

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
    /// For the stopped service to be gone; `None`: launchd's exit timeout
    /// plus 30 s.
    pub stop: Option<Duration>,
}

impl Waits {
    /// The waits of the real commands.
    pub const REAL: Self = Self {
        lease: LEASE_WAIT,
        start: Duration::from_secs(15),
        settle: Duration::from_secs(1),
        stop: None,
    };
}

/// `launchctl print`'s exit status for a service that is not loaded.
const LAUNCHCTL_NO_SUCH_SERVICE: i32 = 113;

/// How long the install lets one of the app's hidden verbs
/// (`--register-service`, `--service-status`, `--unregister-service`) run
/// before it counts as failed: a little more than the app's own watchdog
/// (15 s), after which the program is killed.
pub const VERB_WAIT: Duration = Duration::from_secs(20);

/// The journal of an install's staged bundle, in the service's folder: the
/// staged folder's path and the folders (device and inode) proven to be
/// scand's that may be at that path, so that a later run removes what an
/// interrupted one left, and nothing else.
pub const STAGING_JOURNAL: &str = ".install-staging.json";

/// The command link's name in the previous version's install record
/// (`files`), with the hash of the program it installed there.
const PREVIOUS_LINK_KEY: &str = "bin/scand";

/// Where everything goes below one home folder.
#[derive(Debug, Clone)]
pub struct Layout {
    pub home: PathBuf,
    pub support: PathBuf,
    pub bin: PathBuf,
    /// The command link, `bin/scand`.
    pub link: PathBuf,
    pub config: PathBuf,
    pub manifest: PathBuf,
    pub log_dir: PathBuf,
    /// `/Applications`, or `HOME/Applications` with `--home`.
    pub applications: PathBuf,
    /// The installed bundle.
    pub bundle: PathBuf,
}

/// Where applications go for a command below `home`: the real
/// `/Applications` for the real installation (`launchd`), else
/// `HOME/Applications` (`--home`).
#[must_use]
pub fn applications_dir(home: &Path, launchd: bool) -> PathBuf {
    if launchd {
        PathBuf::from(APPLICATIONS)
    } else {
        home.join("Applications")
    }
}

impl Layout {
    /// The layout below `home`, with the bundle in `applications`
    /// ([`applications_dir`]).
    #[must_use]
    pub fn new(home: &Path, applications: &Path) -> Self {
        let support = home.join(SUPPORT_RELATIVE);
        let applications = applications.to_path_buf();
        let bin = support.join("bin");
        Self {
            home: home.to_path_buf(),
            link: bin.join(bundle::SERVICE_EXE),
            bin,
            config: home.join(CONFIG_RELATIVE),
            manifest: support.join(MANIFEST),
            log_dir: agent::log_dir(home),
            bundle: applications.join(bundle::APP_NAME),
            applications,
            support,
        }
    }

    /// The installed service: `Scand.app/Contents/MacOS/scand`.
    #[must_use]
    pub fn service(&self) -> PathBuf {
        self.bundle.join(bundle::MACOS).join(bundle::SERVICE_EXE)
    }

    /// The installed engine servers' folder: beside the service.
    #[must_use]
    pub fn engine_dir(&self) -> PathBuf {
        self.bundle.join(bundle::MACOS)
    }

    /// The engine folder of an earlier version, which a configuration it
    /// wrote names.
    fn legacy_engines(&self) -> PathBuf {
        self.support.join("engines")
    }

    /// The log file.
    #[must_use]
    pub fn log_file(&self) -> PathBuf {
        agent::log_file(&self.home)
    }

    /// The folders the commands manage (see the module documentation).
    fn managed_dirs(&self) -> Vec<PathBuf> {
        vec![
            self.support.clone(),
            self.bin.clone(),
            crate::models::models_dir(&self.home),
            self.log_dir.clone(),
        ]
    }

    /// The journal of a staged bundle ([`STAGING_JOURNAL`]).
    fn journal(&self) -> PathBuf {
        self.support.join(STAGING_JOURNAL)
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

/// What launchd has of the login job.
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

/// launchd, the registration, the window, the preferences, the keychain and
/// `codesign`: everything outside the files.
pub trait System {
    /// What launchd has of the login job.
    ///
    /// # Errors
    /// launchd could not say (the state is unknown): every caller stops
    /// rather than guess.
    fn loaded(&mut self) -> Result<Agent, String>;
    /// Stop the job and unload it.
    ///
    /// # Errors
    /// What `launchctl` said.
    fn bootout(&mut self) -> Result<(), String>;
    /// Close the open window of the app at `bundle`: end only the processes
    /// whose executable is exactly that bundle's main program, and wait
    /// (at most 3 s) for them to end.
    ///
    /// # Errors
    /// The processes could not be listed, or one did not end (which).
    fn quit_app(&mut self, bundle: &Path) -> Result<(), String>;
    /// Open the app at `bundle` in the background (`open -g`), only to show
    /// its window; the registration does not depend on it.
    ///
    /// # Errors
    /// What `open` said.
    fn open_app(&mut self, bundle: &Path) -> Result<(), String>;
    /// Register the login job through the main program of the app at
    /// `bundle` (`--register-service`: register, repairing a stale record),
    /// within [`VERB_WAIT`]. Returns its result word (`registered`,
    /// `repaired`, `unchanged`, `requiresApproval`).
    ///
    /// # Errors
    /// It could not run, did not end in time, or `ServiceManagement`
    /// refused.
    fn register(&mut self, bundle: &Path) -> Result<String, String>;
    /// The registration's status word, as the app at `bundle` reads it
    /// (`enabled`, `requiresApproval`, `notRegistered`, `notFound`), within
    /// [`VERB_WAIT`].
    ///
    /// # Errors
    /// The main program could not be run, or did not end in time.
    fn registration(&mut self, bundle: &Path) -> Result<String, String>;
    /// Unregister the login job, through the main program of the app at
    /// `bundle`, within [`VERB_WAIT`].
    ///
    /// # Errors
    /// What it said, or that it did not end in time.
    fn unregister(&mut self, bundle: &Path) -> Result<(), String>;
    /// The program of the job launchd has: the executable its running
    /// process runs, or (loaded, not running) the program `launchctl print`
    /// names; `None` if not loaded, or loaded without a program it names.
    ///
    /// # Errors
    /// launchd could not say.
    fn job_program(&mut self) -> Result<Option<PathBuf>, String>;
    /// Remove the preferences domain `domain` (`defaults delete`); one that
    /// does not exist is fine.
    ///
    /// # Errors
    /// What `defaults` said.
    fn forget_preferences(&mut self, domain: &str) -> Result<(), String>;
    /// The valid code-signing identities in the keychain.
    ///
    /// # Errors
    /// The keychain could not be asked.
    fn identities(&mut self) -> Result<Vec<Identity>, String>;
    /// Sign the code at `path` (a program, or a bundle) under `identifier`:
    /// with `identity` (a SHA-1 hash) and the hardened runtime, or ad hoc
    /// when `None`.
    ///
    /// # Errors
    /// What `codesign` said.
    fn sign(&mut self, path: &Path, identity: Option<&str>, identifier: &str)
    -> Result<(), String>;
    /// `codesign --verify --strict --deep` of the bundle at `bundle`.
    ///
    /// # Errors
    /// What `codesign` said.
    fn verify(&mut self, bundle: &Path) -> Result<(), String>;
}

/// The real [`System`]: `launchctl` in the user's GUI domain, `open`, the
/// kernel's process list, the app's main program, `defaults`, `security`
/// and `codesign`.
pub struct MacSystem {
    pub uid: u32,
}

/// Run `program` with `args`, at most `limit`: past it the program is
/// killed and the run counts as failed. Its standard output, if it ended
/// with status 0.
fn run_tool_within(program: &Path, args: &[&str], limit: Duration) -> Result<String, String> {
    use std::io::Read as _;
    let shown = || {
        format!(
            "{} {}",
            program.display(),
            args.first().copied().unwrap_or_default()
        )
    };
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .current_dir("/")
        .spawn()
        .map_err(|e| format!("{}: {e}", shown()))?;
    let until = Instant::now() + limit;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(50)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "{} did not end within {} s (killed; taken as a failure)",
                    shown(),
                    limit.as_secs()
                ));
            }
            Err(e) => return Err(format!("{}: {e}", shown())),
        }
    };
    let (mut stdout, mut stderr) = (String::new(), String::new());
    if let Some(mut pipe) = child.stdout.take() {
        let _ = pipe.read_to_string(&mut stdout);
    }
    if let Some(mut pipe) = child.stderr.take() {
        let _ = pipe.read_to_string(&mut stderr);
    }
    if status.success() {
        Ok(stdout)
    } else {
        Err(format!(
            "{} ended with {status}: {}",
            shown(),
            format!("{} {}", stderr.trim(), stdout.trim()).trim()
        ))
    }
}

/// The result word of `scand-app --register-service`: its last line,
/// `result=<word>`.
///
/// # Errors
/// No such line.
fn parse_register(stdout: &str) -> Result<String, String> {
    stdout
        .lines()
        .rev()
        .find_map(|l| l.trim().strip_prefix("result="))
        .map(str::to_owned)
        .filter(|w| !w.is_empty())
        .ok_or_else(|| format!("its answer was not understood: {:?}", stdout.trim()))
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

/// What `launchctl print` said, as the job's state.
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

/// What launchd has of the job `target` (`gui/<uid>/<label>`), from
/// `launchctl print` (read-only).
///
/// # Errors
/// launchd could not say.
pub fn launchd_state(target: &str) -> Result<Agent, String> {
    let out = Command::new("/bin/launchctl")
        .args(["print", target])
        .output()
        .map_err(|e| format!("launchctl: {e}"))?;
    parse_print(
        out.status.code(),
        &String::from_utf8_lossy(&out.stdout),
        &String::from_utf8_lossy(&out.stderr),
    )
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

/// The program `launchctl print` names for the job: its top-level
/// `program = <path>` line (one tab in).
fn parse_program(stdout: &str) -> Option<PathBuf> {
    stdout.lines().find_map(|line| {
        let rest = line.strip_prefix('\t')?;
        (!rest.starts_with('\t'))
            .then(|| rest.strip_prefix("program = "))
            .flatten()
            .map(|p| PathBuf::from(p.trim()))
            .filter(|p| p.is_absolute())
    })
}

/// The main program of the bundle at `bundle`, once the bundle is proven to
/// be scand's ([`bundle::prove_ours`]), checked immediately before it runs.
fn main_program(bundle: &Path) -> Result<PathBuf, String> {
    bundle::prove_ours(bundle)?;
    Ok(bundle.join(bundle::MACOS).join(bundle::MAIN_EXE))
}

impl System for MacSystem {
    fn loaded(&mut self) -> Result<Agent, String> {
        launchd_state(&self.target())
    }

    fn bootout(&mut self) -> Result<(), String> {
        run_tool("/bin/launchctl", &["bootout", &self.target()]).map(drop)
    }

    fn quit_app(&mut self, bundle: &Path) -> Result<(), String> {
        let exe = bundle.join(bundle::MACOS).join(bundle::MAIN_EXE);
        let pids = crate::procinfo::running(&exe)
            .map_err(|e| format!("the running programs cannot be listed: {e}"))?;
        let mut failed = Vec::new();
        for &pid in &pids {
            let Some(raw) = i32::try_from(pid)
                .ok()
                .and_then(rustix::process::Pid::from_raw)
            else {
                continue;
            };
            match rustix::process::kill_process(raw, rustix::process::Signal::TERM) {
                Ok(()) | Err(rustix::io::Errno::SRCH) => {}
                Err(e) => failed.push(format!("process {pid}: {e}")),
            }
        }
        // Gone before the new copy opens (at most 3 s), so that `open` does
        // not bring the old one forward.
        let until = Instant::now() + Duration::from_secs(3);
        let still = |pids: &[u32]| -> Vec<u32> {
            pids.iter()
                .copied()
                .filter(|&p| crate::procinfo::executable_of(p).is_some_and(|path| path == exe))
                .collect()
        };
        while Instant::now() < until && !still(&pids).is_empty() {
            std::thread::sleep(Duration::from_millis(100));
        }
        failed.extend(
            still(&pids)
                .into_iter()
                .map(|p| format!("process {p} did not quit")),
        );
        if failed.is_empty() {
            Ok(())
        } else {
            Err(failed.join("; "))
        }
    }

    fn open_app(&mut self, bundle: &Path) -> Result<(), String> {
        bundle::prove_ours(bundle)?;
        let path = bundle.to_str().ok_or("the app's path is not UTF-8")?;
        run_tool("/usr/bin/open", &["-g", path]).map(drop)
    }

    fn register(&mut self, bundle: &Path) -> Result<String, String> {
        run_tool_within(&main_program(bundle)?, &["--register-service"], VERB_WAIT)
            .and_then(|out| parse_register(&out))
    }

    fn registration(&mut self, bundle: &Path) -> Result<String, String> {
        run_tool_within(&main_program(bundle)?, &["--service-status"], VERB_WAIT)
            .map(|s| s.trim().to_owned())
    }

    fn unregister(&mut self, bundle: &Path) -> Result<(), String> {
        run_tool_within(&main_program(bundle)?, &["--unregister-service"], VERB_WAIT).map(drop)
    }

    fn job_program(&mut self) -> Result<Option<PathBuf>, String> {
        let out = Command::new("/bin/launchctl")
            .args(["print", &self.target()])
            .output()
            .map_err(|e| format!("launchctl: {e}"))?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        match parse_print(
            out.status.code(),
            &stdout,
            &String::from_utf8_lossy(&out.stderr),
        )? {
            Agent::Absent => Ok(None),
            Agent::Running(pid) => Ok(crate::procinfo::executable_of(pid)),
            Agent::Loaded => Ok(parse_program(&stdout)),
        }
    }

    fn forget_preferences(&mut self, domain: &str) -> Result<(), String> {
        match run_tool("/usr/bin/defaults", &["delete", domain]) {
            Err(why) if why.contains("does not exist") => Ok(()),
            other => other.map(drop),
        }
    }

    fn identities(&mut self) -> Result<Vec<Identity>, String> {
        run_tool(
            "/usr/bin/security",
            &["find-identity", "-v", "-p", "codesigning"],
        )
        .map(|text| parse_identities(&text))
    }

    fn sign(
        &mut self,
        path: &Path,
        identity: Option<&str>,
        identifier: &str,
    ) -> Result<(), String> {
        let path = path.to_str().ok_or("the path is not UTF-8")?;
        let mut args = vec!["--force", "--sign", identity.unwrap_or("-")];
        if identity.is_some() {
            args.extend(["--options", "runtime"]);
        }
        args.extend(["--timestamp=none", "--identifier", identifier, path]);
        run_tool("/usr/bin/codesign", &args).map(drop)
    }

    fn verify(&mut self, bundle: &Path) -> Result<(), String> {
        let path = bundle.to_str().ok_or("the path is not UTF-8")?;
        run_tool(
            "/usr/bin/codesign",
            &["--verify", "--strict", "--deep", path],
        )
        .map(drop)
    }
}

/// How the bundle is signed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sign {
    /// With [`DEFAULT_IDENTITY`] if the keychain has exactly one, else ad
    /// hoc.
    Auto,
    /// With this identity (a name or a SHA-1 hash).
    Identity(String),
    /// Ad hoc.
    Off,
}

/// What `scand install` was asked.
// Each flag is one of the command's options, or what one of them implies.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct Options {
    /// The folder of the built programs and the icon.
    pub from: PathBuf,
    pub engines: Vec<PathBuf>,
    pub sign: Sign,
    pub start: bool,
    pub dry_run: bool,
    pub home: PathBuf,
    /// Whether launchd, the registration and the window are used (not with
    /// `--home`).
    pub launchd: bool,
    /// Where the bundle goes ([`applications_dir`]; the tests: below their
    /// own home, always).
    pub applications: PathBuf,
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
    /// The real home folder (the user database's, whatever `HOME` says),
    /// with `--home`: a `--home` run whose folders would be the real ones is
    /// refused. `None`: not compared.
    pub real_home: Option<PathBuf>,
}

impl Options {
    /// What the commands named in hints take: ` --home DIR` with `--home`.
    fn home_arg(&self) -> String {
        crate::models::home_arg(&self.home, !self.launchd)
    }
}

/// A built program: a regular, executable file. `home_arg`: what the
/// command named in the hint takes ([`crate::models::home_arg`]).
fn check_program(path: &Path, home_arg: &str) -> Result<(), String> {
    let meta = fs::metadata(path).map_err(|e| {
        format!(
            "{}: {e} (build it first: ./install.sh{home_arg})",
            path.display()
        )
    })?;
    if !meta.is_file() || meta.permissions().mode() & 0o111 == 0 {
        return Err(format!(
            "{}: not an executable file (build it first: ./install.sh{home_arg})",
            path.display()
        ));
    }
    Ok(())
}

/// What the bundle is made of: the built files in `from`, the engine servers
/// given (an engine not given is kept from the installed bundle `installed`,
/// if it has one), checked. Warnings go to `out`.
///
/// # Errors
/// A file that must be there is not, or is not a regular file; an engine
/// that is not one of [`ENGINE_PROGRAMS`], or given twice.
fn sources(
    from: &Path,
    engines: &[PathBuf],
    installed: Option<&Path>,
    home_arg: &str,
    out: &mut dyn Write,
) -> Result<Sources, String> {
    let service = from.join(bundle::SERVICE_EXE);
    check_program(&service, home_arg)?;
    let app = from.join(bundle::MAIN_EXE);
    check_program(&app, home_arg).map_err(|why| {
        format!(
            "{why}; it is Scand.app's main program, built with scand when swiftc and the macOS 14 \
             SDK are there (Xcode 15 or its Command Line Tools)"
        )
    })?;
    let icon = from.join(bundle::ICON_FILE);
    if !fs::metadata(&icon).is_ok_and(|m| m.is_file()) {
        return Err(format!(
            "{}: not there (the build copies it from assets/app-icon/Scand.icns: ./install.sh{home_arg})",
            icon.display()
        ));
    }
    let optional = |name: &str, what: &str, out: &mut dyn Write| {
        let path = from.join(name);
        if path.exists() {
            check_program(&path, home_arg).map(|()| Some(path))
        } else {
            let _ = writeln!(out, "warning: {} is not there: {what}", path.display());
            Ok(None)
        }
    };
    let name_helper = optional(
        bundle::NAME_HELPER_EXE,
        "documents get the default name",
        out,
    )?;
    let progress = optional(
        bundle::PROGRESS_EXE,
        "scans show no menu bar item (it needs swiftc and the macOS 15 SDK)",
        out,
    )?;
    let mut chosen: Vec<PathBuf> = Vec::new();
    for engine in engines {
        if !engine
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| ENGINE_PROGRAMS.contains(&n))
        {
            return Err(format!(
                "{}: an engine server must be paddle-serve or ovis-serve",
                engine.display()
            ));
        }
        if chosen.iter().any(|c| c.file_name() == engine.file_name()) {
            return Err(format!(
                "{} is given twice; each program is installed once",
                engine.display()
            ));
        }
        check_program(engine, home_arg)?;
        chosen.push(engine.clone());
    }
    // An engine not given stays as installed.
    if let Some(installed) = installed {
        for name in ENGINE_PROGRAMS {
            let kept = installed.join(bundle::MACOS).join(name);
            if !chosen
                .iter()
                .any(|c| c.file_name().is_some_and(|n| n == name))
                && fs::symlink_metadata(&kept).is_ok_and(|m| m.file_type().is_file())
            {
                chosen.push(kept);
            }
        }
    }
    chosen.sort_by_key(|p| p.file_name().map(std::ffi::OsStr::to_os_string));
    Ok(Sources {
        app,
        service,
        name_helper,
        progress,
        icon,
        engines: chosen,
        version: env!("CARGO_PKG_VERSION").to_owned(),
    })
}

/// The names of the engine servers in `sources`.
fn engine_names(sources: &Sources) -> Vec<String> {
    sources
        .engines
        .iter()
        .filter_map(|e| e.file_name().and_then(|n| n.to_str()).map(str::to_owned))
        .collect()
}

/// The record of an install: what each member was made from, the hash of
/// the installed tree (after signing), the identity it was signed with, the
/// command link, and the spool folder the installed service runs with
/// (where its locks are, whatever the configuration says later).
fn manifest_json(
    layout: &Layout,
    made_from: &BTreeMap<String, String>,
    tree: &str,
    identity: Option<&Identity>,
    spool: &Path,
) -> Value {
    json!({
        "bundle": layout.bundle.to_string_lossy(),
        "link": layout.link.to_string_lossy(),
        "made_from": made_from,
        "tree": tree,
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

/// Whether the command link is in place: a symbolic link to the installed
/// service.
fn link_in_place(layout: &Layout) -> bool {
    fs::symlink_metadata(&layout.link).is_ok_and(|m| m.file_type().is_symlink())
        && fs::read_link(&layout.link).is_ok_and(|to| to == layout.service())
}

/// The installed bundle is the one `manifest` records for `made_from`,
/// signed with `identity`: the same sources, the same tree (hashed now), the
/// same identity, and the link in place.
fn installed_as_recorded(
    manifest: &Value,
    layout: &Layout,
    made_from: &BTreeMap<String, String>,
    identity: Option<&Identity>,
) -> bool {
    manifest["identity"] == json!(identity.map(|i| i.name.clone()))
        && manifest["identity_hash"] == json!(identity.map(|i| i.hash.clone()))
        && manifest["bundle"] == json!(layout.bundle.to_string_lossy())
        && manifest["made_from"] == json!(made_from)
        && link_in_place(layout)
        && bundle::tree_hash(&layout.bundle).is_ok_and(|tree| manifest["tree"] == json!(tree))
}

/// The configuration when there is none: the engine readers of the engines
/// installed (the daemon finds the servers beside itself in the bundle). No
/// scanner address: the daemon finds the scanner by its Bonjour
/// announcement.
fn default_config(engines: &[String]) -> Value {
    let readers: Vec<String> = ENGINE_PROGRAMS
        .iter()
        .filter(|name| engines.iter().any(|e| e == *name))
        .map(|name| format!("engine:{}", name.trim_end_matches("-serve")))
        .collect();
    if readers.is_empty() {
        return json!({});
    }
    json!({ "readers": readers })
}

/// The readers the service will run with, read before the models are
/// provided (the configuration cannot be loaded whole until they are: its
/// engine readers check their model folders): the configuration's, or those
/// of the one an install writes when there is none.
///
/// # Errors
/// The configuration is there but cannot be read as a configuration file
/// (the install would refuse it later anyway): why.
fn configured_readers(layout: &Layout, engines: &[String]) -> Result<Vec<String>, String> {
    match fs::symlink_metadata(&layout.config) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let value = default_config(engines);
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
    // The engine folder of an earlier version: refused here, before the
    // model step changes anything.
    if let Some(dir) = raw.engine_dir.as_deref() {
        legacy_engine_dir(layout, dir)?;
    }
    Ok(raw.readers.unwrap_or_default())
}

/// A configuration's `engine_dir` that names the engine folder of an
/// earlier version is refused with the fix.
///
/// # Errors
/// It names that folder: why, and what to do.
fn legacy_engine_dir(layout: &Layout, dir: &Path) -> Result<(), String> {
    if dir != layout.legacy_engines() {
        return Ok(());
    }
    Err(format!(
        "the configuration {} names \"engine_dir\": \"{}\", the engine folder of an earlier \
         version; the engine servers are now inside Scand.app, beside the service: remove \
         \"engine_dir\" from the configuration and run the install again",
        layout.config.display(),
        dir.display()
    ))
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

/// A folder holding the engine servers the installed service will have,
/// standing in for the bundle's `Contents/MacOS` when a configuration is
/// checked before anything is in place: a private temporary folder outside
/// the home, made now (exclusively, under a name no other process can
/// predict) with copies of the engine servers; or the staged bundle's own
/// folder. When dropped, only the copies this run made in the folder this
/// run made are removed, by name, then the folder if it is then empty:
/// nothing that was there before is ever removed, in a dry run or not.
struct EngineCheck {
    dir: PathBuf,
    /// The copies made, when this run made the folder.
    made: Option<Vec<PathBuf>>,
}

impl EngineCheck {
    /// The staged bundle's programs folder.
    fn staged(staged: &Path) -> Self {
        Self {
            dir: staged.join(bundle::MACOS),
            made: None,
        }
    }

    /// Copies of the engine servers of `sources`, in a new private temporary
    /// folder outside the home. For the check before anything is staged
    /// (before the "up to date" answer, and in a dry run).
    fn preview(sources: &Sources) -> Result<Self, String> {
        let dir = std::env::temp_dir().join(format!(
            "scand-engine-check-{}-{}",
            std::process::id(),
            fsguard::unpredictable()?
        ));
        // Exclusive: a folder of that name already there is an error, never
        // taken for this run's.
        DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        // The name the engine readers will see (the temporary folder may be
        // reached through a link), so that messages can name the engine
        // folder instead.
        let mut check = Self {
            dir: match fs::canonicalize(&dir) {
                Ok(resolved) => resolved,
                Err(e) => {
                    let _ = fs::remove_dir(&dir);
                    return Err(format!("{}: {e}", dir.display()));
                }
            },
            made: Some(Vec::new()),
        };
        for engine in &sources.engines {
            if let Some(name) = engine.file_name() {
                let copy = check.dir.join(name);
                let mut source =
                    fs::File::open(engine).map_err(|e| format!("{}: {e}", engine.display()))?;
                let mut file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o700)
                    .open(&copy)
                    .map_err(|e| format!("{}: {e}", copy.display()))?;
                if let Some(made) = check.made.as_mut() {
                    made.push(copy.clone());
                }
                io::copy(&mut source, &mut file)
                    .map_err(|e| format!("{}: {e}", engine.display()))?;
            }
        }
        Ok(check)
    }
}

impl Drop for EngineCheck {
    fn drop(&mut self) {
        if let Some(made) = &self.made {
            for copy in made {
                let _ = fs::remove_file(copy);
            }
            let _ = fs::remove_dir(&self.dir);
        }
    }
}

/// The configuration as the installed service will load it: the file there
/// (which must load), or the default one to be written, with the engine
/// servers of `check` standing in for the bundle's. A configuration that
/// names no `engine_dir`, or the bundle's, is checked with `check` (the
/// installed daemon finds the servers beside itself). One that names the
/// engine folder of an earlier version is refused with the fix. The models
/// of `provided` (a dry run's: those its model step reports an install
/// would provide) count as in scand's model folder, which a dry run does
/// not change.
///
/// # Errors
/// Why it does not load, naming the engine folder (not `check`'s).
fn config_plan(
    layout: &Layout,
    engines: &[String],
    check: &EngineCheck,
    home_arg: &str,
    provided: &[Provided],
) -> Result<ConfigPlan, String> {
    match fs::symlink_metadata(&layout.config) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let value = default_config(engines);
            let config = Raw::from_json(&value.to_string())
                .and_then(|mut raw| {
                    raw.engine_dir = Some(check.dir.clone());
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
            match named {
                Some(Some(dir)) if dir == layout.legacy_engines() => {
                    legacy_engine_dir(layout, &dir)?;
                }
                Some(Some(dir)) if dir == layout.engine_dir() => {
                    flags.flags.engine_dir = Some(check.dir.clone());
                }
                Some(None) => flags.flags.engine_dir = Some(check.dir.clone()),
                _ => {}
            }
            load_providing(&flags, Some(&layout.home), provided)
                .map(ConfigPlan::Existing)
                .map_err(|e| {
                    format!(
                        "the configuration {} is not usable: {e}; fix it and run the install again",
                        layout.config.display()
                    )
                })
        }
    }
    // Messages name the bundle's engine folder, not the check folder, and
    // the engine readers' fix takes --home when the install does.
    .map_err(|e| {
        e.replace(
            &*check.dir.to_string_lossy(),
            &layout.engine_dir().to_string_lossy(),
        )
        .replace(crate::models::FIX, &crate::models::fix(home_arg))
    })
}

/// The folders the commands manage are not links and are this user's, and
/// may not be written by others (see the module documentation): what the
/// link, the model step and the log writer each require, checked before
/// anything changes. Missing ones are fine. The one folder check of install
/// and uninstall.
fn check_managed(layout: &Layout) -> Result<(), String> {
    let uid = current_uid();
    let refused = |path: &Path, why: &str| {
        Err(format!(
            "{}: {why}; refused: scand manages it and does not follow it elsewhere \
             (nothing was changed)",
            path.display()
        ))
    };
    for path in layout.managed_dirs() {
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        if meta.file_type().is_symlink() {
            return refused(&path, "is a symbolic link");
        }
        if !meta.is_dir() {
            return refused(&path, "is not a folder");
        }
        if meta.uid() != uid {
            return refused(
                &path,
                &format!("is owned by user id {}, not by you", meta.uid()),
            );
        }
        if meta.mode() & 0o022 != 0 {
            return refused(
                &path,
                &format!(
                    "is writable by group or others (mode {:o}; run chmod go-w on it)",
                    meta.mode() & 0o7777
                ),
            );
        }
    }
    // The command link's place holds a link or a file, never a folder.
    if fs::symlink_metadata(&layout.link).is_ok_and(|m| m.is_dir()) {
        return refused(&layout.link, "is a folder");
    }
    Ok(())
}

/// `path` with its longest existing ancestor resolved (links followed) and
/// the rest appended: where `path` is, or would be once made.
fn resolved(path: &Path) -> PathBuf {
    for ancestor in path.ancestors() {
        if let Ok(real) = fs::canonicalize(ancestor) {
            return real.join(path.strip_prefix(ancestor).unwrap_or(Path::new("")));
        }
    }
    path.to_path_buf()
}

/// The managed folders (the service's folder, `bin`, `models`, the log
/// folder) and the applications folder have no symbolic link anywhere on
/// their paths, from the root down (the home folder itself included; a
/// `--home` folder is resolved when it is given). And a `--home` run
/// (`launchd` false) stays below its own folder: its applications folder
/// must not resolve to the real `/Applications`, nor its service's folder
/// to the one below `real_home` (the real `HOME`). Checked before anything
/// changes, by install, uninstall and the service's self-uninstall alike.
///
/// # Errors
/// What is refused, and why.
fn check_roots(layout: &Layout, launchd: bool, real_home: Option<&Path>) -> Result<(), String> {
    for root in layout.managed_dirs().iter().chain([&layout.applications]) {
        fsguard::no_link_components(root)?;
    }
    if launchd {
        return Ok(());
    }
    if resolved(&layout.applications) == resolved(Path::new(APPLICATIONS)) {
        return Err(format!(
            "with --home, the applications folder {} is the real {APPLICATIONS}; refused: \
             --home works below its own folder only (nothing was changed)",
            layout.applications.display()
        ));
    }
    if let Some(real) = real_home
        && resolved(&layout.support) == resolved(&real.join(SUPPORT_RELATIVE))
    {
        return Err(format!(
            "with --home, {} is the real scand folder of your home; refused: --home works below \
             another folder only (nothing was changed)",
            layout.support.display()
        ));
    }
    Ok(())
}

/// The installed bundle, proven to be the one scand installed: what a
/// replacement or a removal of it requires.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Proven {
    /// Its folder's device and inode.
    dir: (u64, u64),
    /// Its tree's hash ([`bundle::tree_hash`]), as the record has it.
    tree: String,
}

/// Prove that the bundle at `layout.bundle` is the one scand installed: it
/// is proven scand's ([`bundle::prove_ours`]: no link, its identifier and
/// main program), the install record names it, and its tree is the one the
/// record holds.
///
/// # Errors
/// Why not, naming it.
fn prove_installed(layout: &Layout) -> Result<Proven, String> {
    prove_recorded(layout, &layout.bundle, read_manifest(layout).as_ref())
}

/// [`prove_installed`] for the bundle at `at` (the installed one, or the
/// same folder after a swap moved it), against the record `manifest`.
fn prove_recorded(layout: &Layout, at: &Path, manifest: Option<&Value>) -> Result<Proven, String> {
    bundle::prove_ours(at)?;
    let tree = manifest
        .filter(|m| m["bundle"] == json!(layout.bundle.to_string_lossy()))
        .and_then(|m| m["tree"].as_str().map(str::to_owned))
        .ok_or_else(|| {
            format!(
                "{}: no install record of scand's names it, so scand cannot tell that it \
                 installed it",
                at.display()
            )
        })?;
    if bundle::tree_hash(at)? != tree {
        return Err(format!(
            "{}: its files differ from scand's install record (it changed since it was \
             installed, or scand did not install it)",
            at.display()
        ));
    }
    let dir = fsguard::identity(at).ok_or_else(|| format!("{}: gone", at.display()))?;
    Ok(Proven { dir, tree })
}

/// Whether the bundle at `at` still is the one `proven` describes: the same
/// folder, proven scand's, with the same tree. Asked immediately before it
/// is removed.
fn still_proven(at: &Path, proven: &Proven) -> Result<(), String> {
    if fsguard::identity(at) != Some(proven.dir) {
        return Err(format!(
            "{}: not the folder that was checked before",
            at.display()
        ));
    }
    bundle::prove_ours(at)?;
    if bundle::tree_hash(at)? != proven.tree {
        return Err(format!("{}: its files changed meanwhile", at.display()));
    }
    Ok(())
}

/// `/Applications` can be written, and an installed `Scand.app` is a real
/// folder of this user's that holds only what scand makes and is the one
/// scand installed ([`prove_installed`]), which is returned. Another folder
/// (`HOME/Applications` with `--home`) that is missing is made later; the
/// real `/Applications` never is. `writing`: an install that will change it
/// (a dry run does not need it writable).
fn check_applications(layout: &Layout, writing: bool) -> Result<Option<Proven>, String> {
    let apps = &layout.applications;
    let real = apps == Path::new(APPLICATIONS);
    match fs::metadata(apps) {
        Err(e) if e.kind() == io::ErrorKind::NotFound && !real => {}
        Err(e) => return Err(format!("{}: {e}", apps.display())),
        Ok(meta) if !meta.is_dir() => {
            return Err(format!(
                "{}: not a folder; nothing was changed",
                apps.display()
            ));
        }
        Ok(_) => {
            if writing && rustix::fs::access(apps, Access::WRITE_OK).is_err() {
                return Err(format!(
                    "{} cannot be written by you, and Scand.app goes only there (a menu bar item \
                     of an app anywhere else may never show); scand never asks for administrator \
                     rights: ask an administrator to make it writable for you, or to install as \
                     you; nothing was changed",
                    apps.display()
                ));
            }
        }
    }
    let app = &layout.bundle;
    let meta = match fs::symlink_metadata(app) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", app.display())),
        Ok(meta) => meta,
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(format!(
            "{}: not a folder (a link or a file); refused: move it away first (nothing was \
             changed)",
            app.display()
        ));
    }
    if meta.uid() != current_uid() {
        return Err(format!(
            "{}: owned by user id {}, not by you; refused (nothing was changed)",
            app.display(),
            meta.uid()
        ));
    }
    let wrong = bundle::check(app)?;
    if !wrong.is_empty() {
        return Err(format!(
            "{} holds what scand did not make ({}); refused: move it away first (nothing was \
             changed)",
            app.display(),
            wrong.join(", ")
        ));
    }
    prove_installed(layout).map(Some).map_err(|why| {
        format!(
            "{why}; refused: it is neither replaced nor run. If it is yours, move it to the \
             Trash and run the install again (nothing was changed)"
        )
    })
}

/// What is at the command link's place.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LinkPlace {
    Absent,
    /// A symbolic link to the installed service (in the bundle).
    Ours,
    /// A regular file that the previous version's install record says it
    /// installed there: its hash, as the record has it.
    Previous(String),
    /// Anything else: not scand's to replace or remove (why).
    Foreign(String),
}

/// What is at `layout.link`, against the install record `manifest`.
fn link_place(layout: &Layout, manifest: Option<&Value>) -> LinkPlace {
    let meta = match fs::symlink_metadata(&layout.link) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return LinkPlace::Absent,
        Err(e) => return LinkPlace::Foreign(e.to_string()),
        Ok(meta) => meta,
    };
    if meta.file_type().is_symlink() {
        return match fs::read_link(&layout.link) {
            Ok(to) if to == layout.service() => LinkPlace::Ours,
            Ok(to) => LinkPlace::Foreign(format!(
                "a symbolic link to {}, not to scand's service in Scand.app",
                to.display()
            )),
            Err(e) => LinkPlace::Foreign(e.to_string()),
        };
    }
    if meta.is_file() {
        let recorded = manifest
            .and_then(|m| m["files"][PREVIOUS_LINK_KEY]["installed"].as_str())
            .map(str::to_owned);
        return match recorded {
            Some(sum) if is_previous_program(&layout.link, &sum) => LinkPlace::Previous(sum),
            _ => LinkPlace::Foreign(
                "a file that no install record of scand's says it put there".to_owned(),
            ),
        };
    }
    LinkPlace::Foreign("neither a file nor a symbolic link".to_owned())
}

/// Whether `path` is a regular file (never through a link) whose SHA-256 is
/// `sum`.
fn is_previous_program(path: &Path, sum: &str) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_file())
        && crate::models::sha256_file(path).is_ok_and(|now| now == sum)
        && fs::symlink_metadata(path).is_ok_and(|m| m.is_file())
}

/// Whether what is at `path` still is the entry `place` describes (asked
/// immediately before it is removed): scand's link to `service`, or the
/// previous version's program.
fn still_place(path: &Path, place: &LinkPlace, service: &Path) -> bool {
    match place {
        LinkPlace::Ours => {
            fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
                && fs::read_link(path).is_ok_and(|to| to == service)
        }
        LinkPlace::Previous(sum) => is_previous_program(path, sum),
        LinkPlace::Absent | LinkPlace::Foreign(_) => false,
    }
}

/// A folder for scand's files: created if missing, and refused if another
/// user owns it or others may write it.
fn program_dir(dir: &Path, mode: u32) -> Result<(), String> {
    DirBuilder::new()
        .recursive(true)
        .mode(mode)
        .create(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    check_private_dir(dir, current_uid()).map_err(|e| format!("{}: {e}", dir.display()))
}

/// A name beside `path` for `what` (`new`, `old`) that no other process can
/// predict: `.<name>.<what>-<pid>-<random>`. Only ever created exclusively.
fn beside(path: &Path, what: &str) -> Result<PathBuf, String> {
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    Ok(path.with_file_name(format!(
        ".{name}.{what}-{}-{}",
        std::process::id(),
        fsguard::unpredictable()?
    )))
}

/// Write the staging journal ([`STAGING_JOURNAL`]): the staged folder's
/// path `staged` and the folders `dirs` (device, inode) proven to be
/// scand's that may be at that path.
fn write_journal(layout: &Layout, staged: &Path, dirs: &[(u64, u64)]) -> Result<(), String> {
    let value = json!({
        "path": staged.to_string_lossy(),
        "dirs": dirs.iter().map(|(d, i)| json!([d, i])).collect::<Vec<_>>(),
    });
    write_atomic(
        &layout.journal(),
        serde_json::to_string_pretty(&value)
            .unwrap_or_default()
            .as_bytes(),
    )
}

/// Forget the staging journal.
fn clear_journal(layout: &Layout) {
    if fs::symlink_metadata(layout.journal()).is_ok_and(|m| m.is_file()) {
        let _ = fs::remove_file(layout.journal());
    }
}

/// Remove what an interrupted install left: the folder the staging journal
/// names, only if it is beside the installed bundle under a staged name, is
/// one of the folders the journal proves scand's (device and inode), and
/// carries scand's identifier ([`bundle::prove_ours`]); then only its
/// members ([`bundle::remove`]). Anything else is kept and said. Runs on
/// every install (not a dry run), the "up to date" one included.
fn clean_leftovers(layout: &Layout, out: &mut dyn Write) {
    let Ok(bytes) = crate::publish::read_regular_nofollow(&layout.journal(), MAX_MANIFEST_BYTES)
    else {
        return;
    };
    let journal: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let path = journal["path"].as_str().map(PathBuf::from);
    let dirs: Vec<(u64, u64)> = journal["dirs"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|d| Some((d[0].as_u64()?, d[1].as_u64()?)))
                .collect()
        })
        .unwrap_or_default();
    let staged_name = |p: &Path| {
        p.parent() == Some(layout.applications.as_path())
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&format!(".{}.", bundle::APP_NAME)))
    };
    let Some(path) = path.filter(|p| staged_name(p)) else {
        clear_journal(layout);
        return;
    };
    match fsguard::identity(&path) {
        None => {}
        Some(id) if dirs.contains(&id) && bundle::prove_ours(&path).is_ok() => {
            match bundle::remove(&path) {
                Ok(left) if left.is_empty() => {
                    let _ = writeln!(
                        out,
                        "Removed {}, left by an earlier install that did not finish.",
                        path.display()
                    );
                }
                Ok(left) => {
                    let _ = writeln!(
                        out,
                        "Removed scand's files from {}, left by an earlier install; kept what \
                         scand did not make there: {}",
                        path.display(),
                        left.join(", ")
                    );
                }
                Err(why) => {
                    let _ = writeln!(
                        out,
                        "warning: {} (left by an earlier install) could not be removed: {why}",
                        path.display()
                    );
                    return;
                }
            }
        }
        Some(_) => {
            let _ = writeln!(
                out,
                "Kept {}: an earlier install's journal names it, but it is not proven to be the \
                 copy that install made; delete it yourself if it is yours.",
                path.display()
            );
        }
    }
    clear_journal(layout);
}

/// Wait until launchd says the job is gone; an answer that is not clear is
/// not taken for gone.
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

/// No `scand daemon` other than the service's (`agent`, its process;
/// `None`: none counts as the service's) holds the daemon lock of any of
/// `spools`.
fn no_other_daemon(spools: &[PathBuf], agent: Option<u32>) -> Result<(), String> {
    for spool in spools {
        match lease::probe(&lease::daemon_lock(spool)) {
            Ok(lease::State::Free) => {}
            Ok(lease::State::Held(pid)) if pid.is_some() && pid == agent => {}
            Ok(lease::State::Held(pid)) => {
                return Err(format!(
                    "another `scand daemon`{} is running with the spool folder {}, not started \
                     by the login job; stop it first (Ctrl-C in its terminal)",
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
                     ({e}); the app is signed ad hoc"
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
                             {DEFAULT_IDENTITY:?}; the app is signed ad hoc (remove the extra \
                             ones, or pass --sign with the SHA-1 hash of the one to use)"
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

/// Make the bundle at `dest` (which must not exist) from `sources`, sign it
/// inside out with `identity` (ad hoc when `None`) and verify it. On failure
/// nothing is left at `dest`.
///
/// # Errors
/// What failed.
fn make_bundle(
    sources: &Sources,
    dest: &Path,
    identity: Option<&Identity>,
    sys: &mut dyn System,
) -> Result<(), String> {
    bundle::assemble(&bundle::members(sources), dest)?;
    let signed = (|| {
        for (rel, identifier) in bundle::signing_order(sources) {
            let path = if rel.is_empty() {
                dest.to_path_buf()
            } else {
                dest.join(&rel)
            };
            sys.sign(&path, identity.map(|i| i.hash.as_str()), &identifier)
                .map_err(|why| format!("signing {} failed: {why}", path.display()))?;
        }
        sys.verify(dest)
            .map_err(|why| format!("the signed app does not verify: {why}"))
    })();
    if signed.is_err() {
        let _ = fs::remove_dir_all(dest);
    }
    signed
}

/// What became of the command link's place.
#[derive(Default)]
enum Linked {
    /// Not made yet.
    #[default]
    No,
    /// Made where there was nothing.
    New,
    /// Made; what was there before (scand's, as described) is kept aside at
    /// this path.
    Replaced(PathBuf, LinkPlace),
}

/// Remove the bundle `at` that this run made (its folder `dir`, as made)
/// and that is not in place: only if `at` still holds that very folder and
/// it carries scand's identifier; then only its members. What is kept is
/// said, with why.
fn remove_made(at: &Path, dir: Option<(u64, u64)>, notes: &mut Vec<String>) {
    if fs::symlink_metadata(at).is_err() {
        return;
    }
    if dir.is_none() || fsguard::identity(at) != dir {
        notes.push(format!(
            "kept {}: it is not the folder this install made",
            at.display()
        ));
        return;
    }
    if let Err(why) = bundle::prove_ours(at).and_then(|()| bundle::remove(at)) {
        notes.push(format!("kept {}: {why}", at.display()));
    }
}

/// What an install did after the service was stopped, so that it can be
/// put back.
#[derive(Default)]
struct Undo {
    /// The new bundle is in place: `Some(true)` exchanged with the old one
    /// (now at `staged`), `Some(false)` put where there was none.
    swapped: Option<bool>,
    staged: PathBuf,
    /// The new bundle's folder (device, inode), as staged.
    new_dir: Option<(u64, u64)>,
    /// The old bundle, proven before the swap (at `staged` once swapped).
    old: Option<Proven>,
    /// The command link, if made.
    linked: Linked,
    /// The configuration written now, with its device and inode.
    config: Option<(PathBuf, (u64, u64))>,
}

/// What putting back left.
struct RolledBack {
    /// The installed version before this install is in place again.
    restored: bool,
    /// What was kept, and where.
    notes: Vec<String>,
}

impl Undo {
    /// The staged bundle into the place of the installed one (proven:
    /// `old`), in one step.
    fn swap(&mut self, staged: &Path, dest: &Path, old: Option<&Proven>) -> Result<(), String> {
        self.staged = staged.to_path_buf();
        self.old = old.cloned();
        let flags = if old.is_some() {
            RenameFlags::EXCHANGE
        } else {
            RenameFlags::NOREPLACE
        };
        renameat_with(CWD, staged, CWD, dest, flags)
            .map_err(|e| format!("{}: {e}", dest.display()))?;
        self.swapped = Some(old.is_some());
        if let Some(dir) = dest.parent() {
            let _ = sync_dir(dir);
        }
        Ok(())
    }

    /// The command link `layout.link` to the installed service, made beside
    /// it and renamed into place, under names no other process can predict
    /// (never replacing anything there); what was there (`place`, checked to
    /// be scand's) is kept aside.
    fn link(&mut self, layout: &Layout, place: &LinkPlace) -> Result<(), String> {
        let link = &layout.link;
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", link.display());
        let temp = beside(link, "new")?;
        std::os::unix::fs::symlink(layout.service(), &temp).map_err(|e| fail(&e))?;
        let aside = match place {
            LinkPlace::Absent => None,
            LinkPlace::Ours | LinkPlace::Previous(_) => {
                let aside = beside(link, "old")?;
                if !still_place(link, place, &layout.service()) {
                    let _ = fs::remove_file(&temp);
                    return Err(fail(
                        &"it changed since it was checked; nothing was replaced",
                    ));
                }
                if let Err(e) = renameat_with(CWD, link, CWD, &aside, RenameFlags::NOREPLACE) {
                    let _ = fs::remove_file(&temp);
                    return Err(fail(&e));
                }
                Some(aside)
            }
            LinkPlace::Foreign(why) => {
                let _ = fs::remove_file(&temp);
                return Err(fail(why));
            }
        };
        if let Err(e) = renameat_with(CWD, &temp, CWD, link, RenameFlags::NOREPLACE) {
            let _ = fs::remove_file(&temp);
            if let Some(aside) = &aside {
                let _ = renameat_with(CWD, aside, CWD, link, RenameFlags::NOREPLACE);
            }
            return Err(fail(&e));
        }
        self.linked = aside.map_or(Linked::New, |a| Linked::Replaced(a, place.clone()));
        Ok(())
    }

    /// Put back everything (in reverse). Nothing is removed that is not
    /// shown to be what this install made; if the old bundle cannot be put
    /// back, it is kept where it is and said so.
    fn roll_back(self, layout: &Layout) -> RolledBack {
        let mut notes = Vec::new();
        if let Some((config, id)) = self.config {
            if fsguard::identity(&config) == Some(id) {
                let _ = fs::remove_file(&config);
            } else {
                notes.push(format!(
                    "kept {}: it changed after this install wrote it",
                    config.display()
                ));
            }
        }
        let ours = LinkPlace::Ours;
        match self.linked {
            Linked::Replaced(aside, _) => {
                // The aside goes back over this install's link only.
                let back = if still_place(&layout.link, &ours, &layout.service()) {
                    renameat_with(CWD, &aside, CWD, &layout.link, RenameFlags::empty())
                        .map_err(|e| e.to_string())
                } else {
                    Err("the command link changed meanwhile".to_owned())
                };
                if let Err(why) = back {
                    notes.push(format!(
                        "the previous command link could not be put back ({why}): it is kept at \
                         {}",
                        aside.display()
                    ));
                }
            }
            Linked::New => {
                if still_place(&layout.link, &ours, &layout.service()) {
                    let _ = fs::remove_file(&layout.link);
                }
            }
            Linked::No => {}
        }
        let mut restored = true;
        match self.swapped {
            Some(true) => {
                match renameat_with(
                    CWD,
                    &self.staged,
                    CWD,
                    &layout.bundle,
                    RenameFlags::EXCHANGE,
                ) {
                    // The staged name holds the new bundle again.
                    Ok(()) => remove_made(&self.staged, self.new_dir, &mut notes),
                    Err(e) => {
                        restored = false;
                        notes.push(format!(
                            "the previous app could not be put back ({e}): it is kept, unchanged, \
                             at {}, and the new one stays at {}; move the previous one back \
                             yourself if you want it",
                            self.staged.display(),
                            layout.bundle.display()
                        ));
                    }
                }
            }
            Some(false) => remove_made(&layout.bundle, self.new_dir, &mut notes),
            None => remove_made(&self.staged, self.new_dir, &mut notes),
        }
        // Either nothing of this install's is left, or what is kept at the
        // staged name is the owner's to decide on: the journal names nothing
        // any more, so no later run removes it.
        clear_journal(layout);
        RolledBack { restored, notes }
    }

    /// The new set stays: the old bundle and link go, each only if it is
    /// still what was proven before the swap; what is kept is said.
    fn commit(self, layout: &Layout) -> Vec<String> {
        let mut notes = Vec::new();
        if let Linked::Replaced(aside, place) = &self.linked {
            if still_place(aside, place, &layout.service()) {
                let _ = fs::remove_file(aside);
            } else {
                notes.push(format!(
                    "kept {} (the previous command link): it changed meanwhile",
                    aside.display()
                ));
            }
        }
        if let (Some(true), Some(old)) = (self.swapped, &self.old) {
            match still_proven(&self.staged, old).and_then(|()| bundle::remove(&self.staged)) {
                Ok(left) if left.is_empty() => {}
                Ok(left) => notes.push(format!(
                    "kept in {} what scand did not make: {}",
                    self.staged.display(),
                    left.join(", ")
                )),
                Err(why) => notes.push(format!(
                    "kept the previous app at {}: {why}",
                    self.staged.display()
                )),
            }
        }
        clear_journal(layout);
        notes
    }
}

/// Whether the job launchd has runs (or names) the program `service`: the
/// job of scand's label that this install started from the bundle it just
/// put in place, not one that someone else loaded under that label.
fn job_is(sys: &mut dyn System, service: &Path) -> bool {
    sys.job_program().is_ok_and(|program| {
        program.is_some_and(|p| p == service || fs::canonicalize(service).is_ok_and(|c| c == p))
    })
}

/// Wait until the started service shows a process (at most `waits.start`)
/// that is still the same `waits.settle` later and runs the installed
/// `service` (scand's label and the program in the bundle just installed).
fn confirm_started(sys: &mut dyn System, waits: Waits, service: &Path) -> Result<u32, String> {
    let settle = waits.settle;
    let until = Instant::now() + waits.start + settle;
    let mut seen: Option<u32> = None;
    let mut last = String::from("no process");
    loop {
        match sys.loaded() {
            Ok(Agent::Running(pid)) if seen == Some(pid) && job_is(sys, service) => {
                return Ok(pid);
            }
            Ok(Agent::Running(pid)) if seen == Some(pid) => {
                last = format!(
                    "process {pid} runs under scand's label, but not {}",
                    service.display()
                );
                seen = None;
            }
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

/// What the bundle holds, in words.
fn contents_text(sources: &Sources) -> String {
    let mut parts = vec!["the window and the service".to_owned()];
    if sources.progress.is_some() {
        parts.push("the menu bar helper".to_owned());
    }
    if sources.name_helper.is_some() {
        parts.push("the name model program".to_owned());
    }
    let engines = engine_names(sources);
    if !engines.is_empty() {
        parts.push(format!("the engine servers {}", engines.join(" and ")));
    }
    parts.join(", ")
}

/// The dry run's account of what an install would do.
fn dry_run(
    opts: &Options,
    layout: &Layout,
    sources: &Sources,
    identity: Option<&Identity>,
    state: Agent,
    config: &DryConfig,
    out: &mut dyn Write,
) {
    let _ = writeln!(out, "Dry run: nothing is changed. An install would:");
    let _ = writeln!(
        out,
        "  make {} beside {} from {} ({})",
        bundle::APP_NAME,
        layout.bundle.display(),
        opts.from.display(),
        contents_text(sources)
    );
    match identity {
        Some(id) => {
            let _ = writeln!(
                out,
                "  sign it with {:?} ({}), with the hardened runtime",
                id.name, id.hash
            );
        }
        None => {
            let _ = writeln!(out, "  sign it ad hoc");
        }
    }
    let _ = writeln!(out, "  wait for a scan in progress, if any, to end");
    if state.is_loaded() {
        let _ = writeln!(out, "  stop the running service (launchctl bootout)");
    }
    let _ = writeln!(
        out,
        "  put it at {}{}",
        layout.bundle.display(),
        if layout.bundle.exists() {
            " in place of the installed one, in one step"
        } else {
            ""
        }
    );
    let _ = writeln!(
        out,
        "  link {} to {}",
        layout.link.display(),
        layout.service().display()
    );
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
    if opts.launchd && opts.start {
        let _ = writeln!(
            out,
            "  register the login job through Scand (scand-app --register-service), which \
             starts the service, wait to see it running, then open Scand's window (open -g)"
        );
    }
}

/// Run `scand install`.
///
/// # Errors
/// What stopped the install, as a message; what was done before is said on
/// `out`.
#[allow(clippy::too_many_lines)] // the steps in order
pub fn install(opts: &Options, sys: &mut dyn System, out: &mut dyn Write) -> Result<(), String> {
    let layout = Layout::new(&opts.home, &opts.applications);
    // The command lock first, held to the end: no uninstall and no other
    // install runs meanwhile (a dry run changes nothing and takes none).
    let _command = if opts.dry_run {
        None
    } else {
        Some(crate::models::command_lock(&opts.home)?)
    };
    // 1. Everything that can be checked, before anything changes.
    check_roots(&layout, opts.launchd, opts.real_home.as_deref())?;
    check_managed(&layout)?;
    let old = check_applications(&layout, !opts.dry_run)?;
    let previous = read_manifest(&layout);
    let link_was = link_place(&layout, previous.as_ref());
    if let LinkPlace::Foreign(why) = &link_was {
        return Err(format!(
            "{} is {why}; refused: scand replaces only its own command link there (move it away \
             and run the install again; nothing was changed)",
            layout.link.display()
        ));
    }
    // What an interrupted install left, if proven scand's (not in a dry
    // run, which changes nothing): also before an "up to date" answer.
    if !opts.dry_run {
        clean_leftovers(&layout, out);
    }
    let installed = old.is_some().then_some(layout.bundle.as_path());
    let sources = sources(&opts.from, &opts.engines, installed, &opts.home_arg(), out)?;
    let engines = engine_names(&sources);
    let members = bundle::members(&sources);
    let made_from = bundle::source_hashes(&members)?;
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
    // app as they were. The model lock is held only within this step.
    let mut models_changed = false;
    // A dry run's: the models an install would provide, which the dry run's
    // check of the configuration counts as there.
    let mut provided: Vec<Provided> = Vec::new();
    if let Some(download) = opts.models {
        let readers = match configured_readers(&layout, &engines) {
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
    // engine servers it will have): checked before the "up to date" answer
    // and in a dry run (with the models it would provide counted as there).
    // Checked again with the staged bundle below.
    let preview = EngineCheck::preview(&sources)
        .and_then(|check| config_plan(&layout, &engines, &check, &opts.home_arg(), &provided));
    let preview = match preview {
        Ok(plan) => Ok(plan),
        Err(why) if opts.dry_run => Err(why),
        Err(why) => return Err(format!("{why} ({})", not_changed(models_said, false))),
    };
    let running = state.pid();

    // 3. Nothing more to do?
    let same = previous
        .as_ref()
        .is_some_and(|m| installed_as_recorded(m, &layout, &made_from, identity.as_ref()));
    let up_to_date = same
        && matches!(preview, Ok(ConfigPlan::Existing(_)))
        && (running.is_some() || !opts.start || !opts.launchd);
    if let (true, Ok(plan)) = (up_to_date, &preview) {
        if models_changed {
            let _ = writeln!(
                out,
                "scand is up to date: the app, the configuration and the service were not \
                 changed (the models were, above)."
            );
        } else {
            let _ = writeln!(out, "scand is up to date: nothing changed.");
        }
        summary(
            &layout,
            &sources,
            identity.as_ref(),
            running,
            Configured {
                written: false,
                config: plan.config(),
            },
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
            &sources,
            identity.as_ref(),
            state,
            &config,
            out,
        );
        return Ok(());
    }

    // 4. The new bundle, beside the installed one, signed and verified. A
    // `--home` Applications folder is made if missing (the real one is
    // there: checked above).
    if layout.applications != Path::new(APPLICATIONS) {
        DirBuilder::new()
            .recursive(true)
            .mode(0o755)
            .create(&layout.applications)
            .map_err(|e| format!("{}: {e}", layout.applications.display()))?;
    }
    // The staged bundle gets a name no other process can predict, made
    // exclusively; the journal in the service's folder names it (and, once
    // made, its folder), so that a later run can remove it if this one is
    // interrupted, and nothing else.
    program_dir(&layout.support, 0o700)
        .map_err(|why| format!("{why} ({})", not_changed(models_said, false)))?;
    let staged = beside(&layout.bundle, "new")
        .map_err(|why| format!("{why} ({})", not_changed(models_said, false)))?;
    write_journal(&layout, &staged, &[])
        .map_err(|why| format!("{why} ({})", not_changed(models_said, false)))?;
    let made = make_bundle(&sources, &staged, identity.as_ref(), sys);
    let new_dir = fsguard::identity(&staged);
    if let Err(why) = made {
        clear_journal(&layout);
        return Err(format!("{why} ({})", not_changed(models_said, false)));
    }
    let mut kept = Vec::new();
    let mut drop_staged = |why: String| {
        remove_made(&staged, new_dir, &mut kept);
        clear_journal(&layout);
        let kept = if kept.is_empty() {
            String::new()
        } else {
            format!("; {}", kept.join("; "))
        };
        format!("{why} ({}){kept}", not_changed(models_said, true))
    };
    let journaled = match new_dir {
        Some(dir) => write_journal(&layout, &staged, &[dir]),
        None => Err(format!("{}: gone after it was made", staged.display())),
    };
    let tree = journaled
        .and_then(|()| bundle::tree_hash(&staged))
        .map_err(&mut drop_staged)?;
    // The configuration as it will be (with the staged engine servers), and
    // no other daemon: still before the service is touched.
    let plan = config_plan(
        &layout,
        &engines,
        &EngineCheck::staged(&staged),
        &opts.home_arg(),
        &[],
    )
    .map_err(|why| {
        drop_staged(why.replace(
            &*staged.join(bundle::MACOS).to_string_lossy(),
            &layout.engine_dir().to_string_lossy(),
        ))
    })?;
    let spool = plan.config().spool_dir.clone();
    // The locks are looked at in every folder a live daemon or worker may
    // use: the recorded one, the configured one, the default one.
    let spools = layout.spools(Some(&spool));
    no_other_daemon(&spools, running).map_err(&mut drop_staged)?;

    // 5. A scan in progress ends first; then the service stops.
    wait_for_lease(&spools, opts.waits.lease, out)
        .map_err(|why| drop_staged(format!("{why}; it runs on: run the install again later")))?;
    // After the stop, what a failure leaves as it was.
    let not_replaced = "the app, the configuration and the command link were not replaced";
    let stop_wait = opts
        .waits
        .stop
        .unwrap_or_else(|| Duration::from_secs(agent::EXIT_TIMEOUT + 30));
    let had_old = installed.is_some();
    if state.is_loaded() {
        let _ = writeln!(
            out,
            "Stopping the running service (a scan in progress finishes first; up to {} s)...",
            stop_wait.as_secs()
        );
        let _ = out.flush();
        if let Err(why) = sys.bootout() {
            return Err(drop_staged(format!(
                "the running service could not be stopped: {why}; {not_replaced}"
            )));
        }
        if let Err(why) = wait_unloaded(sys, stop_wait) {
            return Err(drop_staged(format!(
                "{why}; the service was told to stop, and {not_replaced} (see `scand status`, \
                 then run the install again)"
            )));
        }
    }
    // With the service stopped (or none loaded), no daemon at all may hold
    // a daemon lock: one started by hand would run the programs about to be
    // replaced.
    if let Err(why) =
        wait_for_lease(&spools, opts.waits.lease, out).and_then(|()| no_other_daemon(&spools, None))
    {
        let why = drop_staged(format!("{why}; {not_replaced}"));
        let restarted = restart_old(&layout, had_old, state, true, sys);
        return Err(format!("{why}{restarted}"));
    }
    drop(drop_staged);
    // The old version's window, if it is open: only processes that run
    // exactly its main program.
    if opts.launchd
        && had_old
        && let Err(why) = sys.quit_app(&layout.bundle)
    {
        let _ = writeln!(out, "warning: Scand's open window was not closed: {why}");
    }

    // 6. Into place, keeping the old bundle until the new one runs. The
    // installed one is proven again immediately before the swap.
    let mut undo = Undo {
        new_dir,
        ..Undo::default()
    };
    let placed = match old.as_ref() {
        Some(proven) => still_proven(&layout.bundle, proven)
            .map_err(|why| format!("{why}; refused: nothing was replaced")),
        None => Ok(()),
    }
    .and_then(|()| match (old.as_ref(), new_dir) {
        // The journal: the old folder too, which the staged name holds once
        // swapped.
        (Some(proven), Some(dir)) => write_journal(&layout, &staged, &[dir, proven.dir]),
        _ => Ok(()),
    })
    .and_then(|()| place(&staged, old.as_ref(), &plan, &layout, &link_was, &mut undo));
    if let Err(why) = placed {
        let back = undo.roll_back(&layout);
        let restarted = restart_old(&layout, had_old, state, back.restored, sys);
        return Err(format!("{why}; {}{restarted}", put_back_text(&back)));
    }

    // 7. Registered through the app (not through `open`), seen running from
    // the bundle just installed; then the window is shown.
    let mut pid = None;
    let mut approval = false;
    if opts.launchd && opts.start {
        let mut registered = false;
        let started = no_other_daemon(&spools, None)
            .and_then(|()| bundle::prove_ours(&layout.bundle))
            .and_then(|()| {
                sys.register(&layout.bundle)
                    .map_err(|why| format!("the login job could not be registered: {why}"))
            })
            .and_then(|word| {
                registered = true;
                if word == "requiresApproval" {
                    return Err(word);
                }
                confirm_started(sys, opts.waits, &layout.service())
            });
        match started {
            Ok(started) => pid = Some(started),
            Err(_)
                if registered
                    && sys.registration(&layout.bundle).as_deref() == Ok("requiresApproval") =>
            {
                approval = true;
            }
            Err(why) => {
                // The new service is stopped before the old one comes back:
                // only the job this install started (scand's label, running
                // or naming the program in the bundle just installed).
                if registered && job_is(sys, &layout.service()) {
                    let _ = sys.bootout();
                    let _ = wait_unloaded(sys, stop_wait);
                }
                if registered && !had_old && bundle::prove_ours(&layout.bundle).is_ok() {
                    let _ = sys.unregister(&layout.bundle);
                }
                let back = undo.roll_back(&layout);
                let restarted = restart_old(&layout, had_old, state, back.restored, sys);
                return Err(format!("{why}; {}{restarted}", put_back_text(&back)));
            }
        }
        // The window: shown in the background; the registration does not
        // depend on it.
        if let Err(why) = sys.open_app(&layout.bundle) {
            let _ = writeln!(
                out,
                "warning: Scand's window could not be opened ({why}); the service does not need \
                 it"
            );
        }
    }
    // The new version runs (or is in place): it stays, whether or not its
    // record can be written.
    let recorded = write_atomic(
        &layout.manifest,
        serde_json::to_string_pretty(&manifest_json(
            &layout,
            &made_from,
            &tree,
            identity.as_ref(),
            &spool,
        ))
        .unwrap_or_default()
        .as_bytes(),
    );
    let wrote_config = undo.config.is_some();
    for note in undo.commit(&layout) {
        let _ = writeln!(out, "warning: {note}");
    }
    summary(
        &layout,
        &sources,
        identity.as_ref(),
        pid,
        Configured {
            written: wrote_config,
            config: plan.config(),
        },
        opts,
        out,
    );
    if approval {
        let _ = writeln!(
            out,
            "\nThe service waits for your approval: turn on Scand in System Settings, General, \
             Login Items & Extensions (Scand's window has a button that opens it). It starts \
             as soon as it is on."
        );
    }
    if previous.is_none() && pid.is_some() {
        // The first install: a daemon started by hand with another spool
        // folder than the ones the check above looks in is not seen by it.
        let _ = writeln!(
            out,
            "\nIf you ran `scand daemon` by hand before, stop it now (Ctrl-C in its terminal): \
             this install only looked for a daemon in the spool folders it knows (the recorded, \
             the configured and the default one), so a daemon run with another spool folder \
             was not seen, and both would watch the scanner."
        );
    }
    recorded.map_err(|why| {
        format!(
            "the new version {}, but the record of what was installed could not be written \
             ({why}): without it scand cannot prove that it installed this app, so the next \
             install refuses to replace it and `scand uninstall` keeps it; to start again, move \
             Scand to the Trash (the service then uninstalls itself) and run the install again",
            pid.map_or_else(
                || "is in place".to_owned(),
                |pid| format!("runs (process {pid})")
            )
        )
    })
}

/// What a failed install says of putting things back.
fn put_back_text(back: &RolledBack) -> String {
    let mut text = if back.restored {
        "what was installed before was put back".to_owned()
    } else {
        "what was installed before was NOT put back".to_owned()
    };
    for note in &back.notes {
        text.push_str("; ");
        text.push_str(note);
    }
    text
}

/// Step 6: the bundle into place (exchanged with `old`, the installed one,
/// if any), the command link (where `link_was` was there), the
/// configuration if there is none; each recorded in `undo`.
fn place(
    staged: &Path,
    old: Option<&Proven>,
    plan: &ConfigPlan,
    layout: &Layout,
    link_was: &LinkPlace,
    undo: &mut Undo,
) -> Result<(), String> {
    undo.swap(staged, &layout.bundle, old)?;
    program_dir(&layout.support, 0o700)?;
    program_dir(&layout.bin, 0o755)?;
    undo.link(layout, link_was)?;
    if let ConfigPlan::Default(value, _) = plan {
        write_config(&layout.config, value, undo)?;
    }
    Ok(())
}

/// Start the old version again if its service was loaded (`state`), an old
/// bundle was there (`had_old`) and is back in place (`restored`): through
/// its main program's registration, once it is proven scand's; what to add
/// to the error.
fn restart_old(
    layout: &Layout,
    had_old: bool,
    state: Agent,
    restored: bool,
    sys: &mut dyn System,
) -> String {
    if !state.is_loaded() {
        return String::new();
    }
    if !had_old || !restored {
        return "; the old service has no app to start from and stays stopped".to_owned();
    }
    if let Err(why) = bundle::prove_ours(&layout.bundle) {
        return format!("; the old service stays stopped ({why})");
    }
    match sys.register(&layout.bundle) {
        Ok(_) => " and the old version was registered again (it starts the service)".to_owned(),
        Err(why) => format!(
            "; the old version could not be registered again ({why}): open Scand to start it"
        ),
    }
}

/// What an install that stops before it touches the service leaves as it
/// was. `models`: `None` if the model step did not run, else whether it
/// changed scand's model folder; `staged`: whether the app was staged (its
/// folders may have been made; the staged copy is removed). "Nothing was
/// changed" only when neither happened.
fn not_changed(models: Option<bool>, staged: bool) -> String {
    let kept = "the app, the configuration and the service were not changed";
    match models {
        None if !staged => "nothing was changed".to_owned(),
        None => kept.to_owned(),
        Some(false) => format!("{kept}; the models were checked"),
        Some(true) => format!("{kept}; the models were provided (see above)"),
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
    let made = file
        .metadata()
        .map(|m| (m.dev(), m.ino()))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    undo.config = Some((path.to_path_buf(), made));
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The configuration as the summary tells it.
#[derive(Clone, Copy)]
struct Configured<'a> {
    /// This install wrote it (there was none).
    written: bool,
    /// What the service runs with.
    config: &'a Config,
}

/// What the configuration says of the notices and of the menu bar progress
/// item, each with the key that changes it: two lines for the summary.
/// `helper`: whether the app has the menu bar helper.
fn settings_lines(config: &Config, helper: bool) -> [String; 2] {
    let notices = match config.notify {
        NotifyMode::Failures => {
            "failure notices only, without document names (\"notify\": false turns them off)"
        }
        NotifyMode::Off => {
            "off (remove \"notify\", or set it to \"failures\", for failure notices)"
        }
        NotifyMode::Full => {
            "the full notices, with document names, and a failure notice where none of them \
             tells (remove \"notify\", or set it to \"failures\", for failure notices only)"
        }
    };
    let progress = match (config.progress, helper) {
        (true, true) => {
            "on: an item in the menu bar while a scan runs (\"progress\": false turns it off)"
        }
        (true, false) => {
            "on, but this build has no menu bar helper (it needs swiftc and the macOS 15 SDK), \
             so scans show no menu bar item"
        }
        (false, _) => "off (remove \"progress\" to turn it on)",
    };
    [
        format!("Notifications: {notices}"),
        format!("Progress:      {progress}"),
    ]
}

/// What is installed and where, and what to expect.
fn summary(
    layout: &Layout,
    sources: &Sources,
    identity: Option<&Identity>,
    pid: Option<u32>,
    configured: Configured<'_>,
    opts: &Options,
    out: &mut dyn Write,
) {
    let signed = identity.map_or_else(
        || "signed ad hoc".to_owned(),
        |id| format!("signed with {:?}", id.name),
    );
    let _ = writeln!(out, "\nInstalled ({signed}):");
    let _ = writeln!(
        out,
        "  {} ({})",
        layout.bundle.display(),
        contents_text(sources)
    );
    let _ = writeln!(
        out,
        "Command:       {} (a link to the service in the app)",
        layout.link.display()
    );
    let _ = writeln!(
        out,
        "Configuration: {} ({})",
        layout.config.display(),
        if configured.written {
            "written now with the engine readers; edit it to change the settings"
        } else {
            "yours, unchanged"
        }
    );
    let _ = writeln!(
        out,
        "               (a change takes effect when the service starts again)"
    );
    for line in settings_lines(configured.config, sources.progress.is_some()) {
        let _ = writeln!(out, "{line}");
    }
    let log = layout.log_file();
    let _ = writeln!(out, "Log:           {}", log.display());
    let service = match (opts.launchd, opts.start, pid) {
        (false, _, _) => "not started (--home: launchd is not used)".to_owned(),
        (true, false, _) => "not started (--no-start): open Scand to start it".to_owned(),
        (true, true, Some(pid)) => format!("running, process {pid}"),
        (true, true, None) => "registered, not running yet".to_owned(),
    };
    let _ = writeln!(out, "Service:       {service}");
    let scand = shell_quote(&layout.link.to_string_lossy());
    // With --home, every command named here needs it too.
    let home = opts.home_arg();
    let _ = writeln!(
        out,
        "\n  see the log:   tail -f {}\n  status:        {scand} status{home}\n  update:        git pull && ./install.sh{home}\n  uninstall:     delete Scand from the Applications folder, or {scand} uninstall{home}\n                 (--purge also removes the configuration, the logs and the preferences)",
        shell_quote(&log.to_string_lossy())
    );
    let _ = writeln!(
        out,
        "\nmacOS asks once, the first time the service needs it:\n  \
         - Local Network (to find the scanner and talk to it): allow it.\n  \
         - Desktop folder (to save the PDFs): allow it; asked at the service's start.\n  \
         Both are in System Settings, Privacy & Security, if refused. macOS also says that \
         Scand can run in the background (System Settings, General, Login Items & \
         Extensions).\n  \
         The menu bar item shows only while a scan runs; if it never shows, see README, \
         \"The menu bar item\"."
    );
    if identity.is_none() {
        let _ = writeln!(
            out,
            "  These grants are tied to the app's signature. Signed ad hoc, each update is a new \
             program to macOS, which may ask again. To sign with a fixed identity, set \
             {SIGN_VAR} (or pass --sign) to a code-signing identity in your keychain, such as an \
             Apple Development certificate, or create one named {DEFAULT_IDENTITY:?}, which is \
             used without asking (README, \"Signing\")."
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
    /// Where the bundle is ([`applications_dir`]).
    pub applications: PathBuf,
    /// How long to wait, each time, for a scan in progress ([`LEASE_WAIT`]).
    pub lease_wait: Duration,
    /// As [`Options::real_home`].
    pub real_home: Option<PathBuf>,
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

/// The uninstall up to its first removal: no daemon but the service's holds
/// a daemon lock in `spools`, a scan in progress is waited for, the service
/// (`state`) is stopped, the lease is waited for again, and then no daemon
/// at all may hold a daemon lock (one started by hand runs the programs
/// about to be removed). A dry run says what it would do. Returns whether
/// the uninstall goes on (a dry run that would stop here says so and ends).
///
/// # Errors
/// What stopped it, and what was done.
fn stop_for_uninstall(
    opts: &UninstallOptions,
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
        let wait = agent::EXIT_TIMEOUT + 30;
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

/// The installed bundle's members go (a dry run says so), only if it is the
/// one scand installed (`proven`), proven again immediately before; else it
/// is kept, and `kept` says why. What scand did not make in it stays,
/// listed in `kept` too.
fn remove_bundle(
    layout: &Layout,
    proven: Result<&Proven, &String>,
    dry_run: bool,
    kept: &mut Vec<String>,
    out: &mut dyn Write,
) -> Result<(), String> {
    if fs::symlink_metadata(&layout.bundle).is_err() {
        return Ok(());
    }
    if let Err(why) = proven
        .map_err(Clone::clone)
        .and_then(|p| still_proven(&layout.bundle, p))
    {
        kept.push(format!(
            "{} (not removed: {why}; delete it yourself if it is yours)",
            layout.bundle.display()
        ));
        return Ok(());
    }
    let left = if dry_run {
        bundle::check(&layout.bundle)?
    } else {
        bundle::remove(&layout.bundle)?
    };
    let _ = writeln!(out, "  removed {}", layout.bundle.display());
    if !left.is_empty() {
        kept.push(format!(
            "{} (files scand did not make: {})",
            layout.bundle.display(),
            left.join(", ")
        ));
    }
    Ok(())
}

/// Remove the command link (a dry run says so) only if it is scand's: a
/// link to the installed service, or the program the previous version's
/// record says it put there; anything else is kept and said in `kept`.
fn remove_link(
    layout: &Layout,
    place: &LinkPlace,
    dry_run: bool,
    kept: &mut Vec<String>,
    out: &mut dyn Write,
) -> Result<(), String> {
    match place {
        LinkPlace::Absent => Ok(()),
        LinkPlace::Foreign(why) => {
            kept.push(format!(
                "{} (not scand's command link: {why})",
                layout.link.display()
            ));
            Ok(())
        }
        LinkPlace::Ours | LinkPlace::Previous(_) => {
            if !still_place(&layout.link, place, &layout.service()) {
                kept.push(format!(
                    "{} (it changed meanwhile, so it was not removed)",
                    layout.link.display()
                ));
                return Ok(());
            }
            remove_file(&layout.link, dry_run, out)
        }
    }
}

/// Run `scand uninstall`: the app, the command link and the record go, and
/// the job is unregistered; the configuration, the certificate pin, the
/// spool and the logs stay unless `purge` (and a spool that still holds
/// jobs always stays). Documents are never touched.
///
/// # Errors
/// What stopped it, as a message.
pub fn uninstall(
    opts: &UninstallOptions,
    sys: &mut dyn System,
    out: &mut dyn Write,
) -> Result<(), String> {
    let layout = Layout::new(&opts.home, &opts.applications);
    // Before anything is removed: no install or other uninstall runs (the
    // command lock, held to the end), the folders are scand's (the same
    // checks as the install's), and no install may be working on the models
    // (the model lock, held to the end; taken before the service's locks
    // are looked at). A dry run takes neither lock.
    let _command = if opts.dry_run {
        None
    } else {
        Some(crate::models::command_lock(&opts.home)?)
    };
    check_roots(&layout, opts.launchd, opts.real_home.as_deref())?;
    check_managed(&layout)?;
    check_app_for_uninstall(&layout)?;
    let _models_lock = crate::models::begin_uninstall(&opts.home, opts.dry_run)?;
    // What may be removed and run: the installed bundle only if it is the
    // one scand installed (removal), or at least proven scand's (its main
    // program runs to unregister); the command link only if it is scand's.
    // Read before the record goes.
    let manifest = read_manifest(&layout);
    let present = fs::symlink_metadata(&layout.bundle).is_ok();
    let proven = prove_installed(&layout);
    let runnable = present && bundle::prove_ours(&layout.bundle).is_ok();
    let link_was = link_place(&layout, manifest.as_ref());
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
    if !stop_for_uninstall(opts, sys, state, &spools, out)? {
        return Ok(());
    }
    if opts.launchd && runnable {
        let _ = writeln!(out, "  close Scand's window and unregister the login job");
        if !opts.dry_run {
            if proven.is_ok()
                && let Err(why) = sys.quit_app(&layout.bundle)
            {
                let _ = writeln!(out, "warning: Scand's open window was not closed: {why}");
            }
            // Proven again immediately before its main program runs.
            if let Err(why) =
                bundle::prove_ours(&layout.bundle).and_then(|()| sys.unregister(&layout.bundle))
            {
                let _ = writeln!(
                    out,
                    "warning: the login job could not be unregistered ({why}); System Settings, \
                     General, Login Items & Extensions may still list Scand until the next login"
                );
            }
        }
    } else if opts.launchd && present {
        let _ = writeln!(
            out,
            "warning: {} is not proven to be scand's app, so it is not run to unregister the \
             login job; System Settings, General, Login Items & Extensions may still list Scand \
             until the next login",
            layout.bundle.display()
        );
    }
    let mut kept = Vec::new();
    remove_bundle(&layout, proven.as_ref(), opts.dry_run, &mut kept, out)?;
    remove_link(&layout, &link_was, opts.dry_run, &mut kept, out)?;
    remove_file(&layout.manifest, opts.dry_run, out)?;
    remove_empty_dir(&layout.bin, opts.dry_run);
    crate::models::uninstall(&opts.home, opts.dry_run, out)?;
    let pin = layout.support.join("escl-pin.json");
    let purged = opts.purge && purge(&layout, &pin, opts, sys, out)?;
    let mut kept_paths: Vec<&Path> = if opts.purge {
        Vec::new()
    } else {
        vec![&layout.config, &pin, &layout.log_dir]
    };
    kept_paths.retain(|p| p.exists());
    let default_spool = layout.default_spool();
    let spools: Vec<&Path> = spools
        .iter()
        .map(PathBuf::as_path)
        .filter(|dir| !(purged && *dir == default_spool))
        .collect();
    list_kept(&kept_paths, &kept, &spools, out);
    Ok(())
}

/// The uninstall's check of the app: a real folder of this user's (what
/// scand did not make in it is kept, not refused).
fn check_app_for_uninstall(layout: &Layout) -> Result<(), String> {
    match fs::symlink_metadata(&layout.bundle) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{}: {e}", layout.bundle.display())),
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_dir() => Err(format!(
            "{}: not a folder (a link or a file); refused (nothing was changed)",
            layout.bundle.display()
        )),
        Ok(meta) if meta.uid() != current_uid() => Err(format!(
            "{}: owned by user id {}, not by you; refused (nothing was changed)",
            layout.bundle.display(),
            meta.uid()
        )),
        Ok(_) => Ok(()),
    }
}

/// What `--purge` removes besides: the configuration, the certificate pin
/// `pin`, the logs, the preferences of the app and its menu bar helper (not
/// with `--home`, not in a dry run), and the default spool folder if it
/// holds no job and no process holds either of its locks (a held lock file
/// is never unlinked): its locks, then the folder if it is empty. Only the
/// default spool folder is scand's to remove. Returns whether it was
/// removed.
fn purge(
    layout: &Layout,
    pin: &Path,
    opts: &UninstallOptions,
    sys: &mut dyn System,
    out: &mut dyn Write,
) -> Result<bool, String> {
    let dry_run = opts.dry_run;
    let log = layout.log_file();
    for file in [
        layout.config.clone(),
        pin.to_path_buf(),
        log.clone(),
        crate::daemon::logfile::old_path(&log),
    ] {
        remove_file(&file, dry_run, out)?;
    }
    remove_empty_dir(&layout.log_dir, dry_run);
    if opts.launchd {
        for domain in PREFERENCE_DOMAINS {
            if !dry_run && let Err(why) = sys.forget_preferences(domain) {
                let _ = writeln!(out, "warning: the preferences {domain} stay: {why}");
                continue;
            }
            let _ = writeln!(out, "  removed the preferences {domain}");
        }
    }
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

/// What an uninstall leaves: `kept` (those there), what the removals left
/// (`left`), the spool folders (those there, each with its unpublished
/// jobs), and what is never touched.
fn list_kept(kept: &[&Path], left: &[String], spools: &[&Path], out: &mut dyn Write) {
    let _ = writeln!(out, "\nKept:");
    for path in kept {
        let _ = writeln!(out, "  {}", path.display());
    }
    for what in left {
        let _ = writeln!(out, "  {what}");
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

/// Whether scand's install record below `home` names the bundle `bundle`.
#[must_use]
pub fn record_names(home: &Path, bundle: &Path) -> bool {
    let layout = Layout::new(home, bundle.parent().unwrap_or(bundle));
    read_manifest(&layout).is_some_and(|m| m["bundle"] == json!(bundle.to_string_lossy()))
}

/// The files step of the service's self-uninstall ([`crate::selfwatch`]),
/// below `home`, for the bundle that was at `bundle_path`. The caller holds
/// the command lock. First the same checks of the managed folders as the
/// uninstall's (no link anywhere on their paths, real folders of this
/// user's, not writable by others): if one fails, nothing is removed. Then,
/// under the model lock: the command link only if it is a link into that
/// bundle (anything else there is kept and said); the record if it names
/// that bundle; and with `models` (the job worker was seen to end) the
/// model entries the record proves are scand's ([`crate::models::uninstall`];
/// staging folders an earlier install left are kept). The configuration,
/// the pin, the spool and the logs stay. Returns what was done and kept.
///
/// # Errors
/// A check failed (nothing was removed), or a removal failed.
pub fn remove_after_self_uninstall(
    home: &Path,
    bundle_path: &Path,
    models: bool,
) -> Result<String, String> {
    remove_after_self_uninstall_with(home, bundle_path, crate::models::manifest::pinned(), models)
}

/// [`remove_after_self_uninstall`] for the models `pinned` (the tests' own
/// in the tests).
pub(crate) fn remove_after_self_uninstall_with(
    home: &Path,
    bundle_path: &Path,
    pinned: &[crate::models::manifest::PinnedModel],
    models: bool,
) -> Result<String, String> {
    let applications = bundle_path.parent().unwrap_or(bundle_path);
    let layout = Layout::new(home, applications);
    check_roots(&layout, true, None).map_err(|why| format!("{why}; nothing was removed"))?;
    check_managed(&layout).map_err(|why| format!("{why}; nothing was removed"))?;
    let mut said = Vec::new();
    match link_place(&layout, None) {
        LinkPlace::Ours if still_place(&layout.link, &LinkPlace::Ours, &layout.service()) => {
            remove_file(&layout.link, false, &mut io::sink())?;
            remove_empty_dir(&layout.bin, false);
            said.push(format!("removed {}", layout.link.display()));
        }
        LinkPlace::Ours => {
            said.push(format!(
                "kept {} (it changed meanwhile)",
                layout.link.display()
            ));
        }
        // No record is passed, so never the previous version's program.
        LinkPlace::Absent | LinkPlace::Previous(_) => {}
        LinkPlace::Foreign(why) => {
            said.push(format!("kept {} ({why})", layout.link.display()));
        }
    }
    if record_names(home, bundle_path) {
        remove_file(&layout.manifest, false, &mut io::sink())?;
        said.push(format!("removed {}", layout.manifest.display()));
    }
    if models {
        match crate::models::begin_uninstall(home, false) {
            Ok(_models_lock) => {
                let mut text = Vec::new();
                crate::models::uninstall_models(pinned, home, false, false, &mut text)?;
                let text = String::from_utf8_lossy(&text);
                for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    said.push(line.to_owned());
                }
            }
            Err(why) => said.push(format!("the model files are kept ({why})")),
        }
    } else {
        said.push("the model files are kept (the job worker was not seen to end)".to_owned());
    }
    if said.is_empty() {
        said.push("no file of scand's to remove".to_owned());
    }
    Ok(said.join("; "))
}

/// Run `scand status`: what is installed, whether the service runs, where
/// the log is, and its last lines (counts and paths only, never document
/// text: the log holds none).
pub fn status(
    home: &Path,
    launchd: bool,
    applications: &Path,
    sys: &mut dyn System,
    out: &mut dyn Write,
) {
    let layout = Layout::new(home, applications);
    let manifest = read_manifest(&layout);
    match &manifest {
        Some(m) => {
            let identity = m["identity"]
                .as_str()
                .map_or_else(|| "ad hoc".to_owned(), |i| format!("{i:?}"));
            let _ = writeln!(
                out,
                "Installed:     scand {} at {} (signed {identity}){}",
                m["version"].as_str().unwrap_or("?"),
                layout.bundle.display(),
                if layout.bundle.is_dir() {
                    ""
                } else {
                    " — the app is not there"
                }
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
            Ok(Agent::Absent) => "not loaded (open Scand to start it)".to_owned(),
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
    let log = layout.log_file();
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

/// What `scand bundle` was asked.
#[derive(Debug, Clone)]
pub struct BundleOptions {
    pub from: PathBuf,
    pub engines: Vec<PathBuf>,
    pub sign: Sign,
    /// The folder `Scand.app` is made in.
    pub out_dir: PathBuf,
}

/// Run `scand bundle`: make, sign and verify `Scand.app` in a folder,
/// without installing anything (for checks and for copying by hand).
/// Returns the bundle's path.
///
/// # Errors
/// A `Scand.app` already there, a built file missing, or what signing said.
pub fn make_app(
    opts: &BundleOptions,
    sys: &mut dyn System,
    out: &mut dyn Write,
) -> Result<PathBuf, String> {
    let dest = opts.out_dir.join(bundle::APP_NAME);
    if fs::symlink_metadata(&dest).is_ok() {
        return Err(format!("{} is there; remove it first", dest.display()));
    }
    let sources = sources(&opts.from, &opts.engines, None, "", out)?;
    let (identity, note) = choose_identity(&opts.sign, sys)?;
    if let Some(note) = note {
        let _ = writeln!(out, "{note}");
    }
    make_bundle(&sources, &dest, identity.as_ref(), sys)?;
    let _ = writeln!(
        out,
        "made {} ({}), {}; verified with codesign --verify --strict --deep",
        dest.display(),
        contents_text(&sources),
        identity.map_or_else(
            || "signed ad hoc".to_owned(),
            |i| format!("signed with {:?} and the hardened runtime", i.name)
        )
    );
    Ok(dest)
}

// ---- the commands ----------------------------------------------------------------------------------

const INSTALL_USAGE: &str = "usage: scand install [--from DIR] [--engine FILE]... \
[--sign IDENTITY | --no-sign] [--yes | --no-download] [--no-start] [--dry-run] [--home DIR]";
const UNINSTALL_USAGE: &str = "usage: scand uninstall [--purge] [--dry-run] [--home DIR]";
const STATUS_USAGE: &str = "usage: scand status [--verify] [--home DIR]";
const BUNDLE_USAGE: &str =
    "usage: scand bundle --out DIR [--from DIR] [--engine FILE]... [--sign IDENTITY | --no-sign]";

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
        // Resolved once, here: the folders below it are then checked for
        // links from the root down, and compared with the real ones.
        let home = fs::canonicalize(&home)
            .map_err(|e| format!("--home {}: {e} (it must exist)", home.display()))?;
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

/// The signing flags' parse: `--sign NAME` or `--no-sign`; `None` for
/// another option.
fn sign_option(
    option: &str,
    rest: &mut std::slice::Iter<'_, std::ffi::OsString>,
    sign: &mut Sign,
) -> Option<Result<(), String>> {
    match option {
        "--sign" => Some(match rest.next().and_then(|v| v.to_str()) {
            Some(name) if !name.is_empty() && !name.starts_with("--") => {
                *sign = Sign::Identity(name.to_owned());
                Ok(())
            }
            _ => Err("--sign needs an identity's name".to_owned()),
        }),
        "--no-sign" => {
            *sign = Sign::Off;
            Some(Ok(()))
        }
        _ => None,
    }
}

/// The signing asked for by the environment, when no flag says.
fn sign_from_env() -> Sign {
    std::env::var(SIGN_VAR)
        .ok()
        .filter(|name| !name.is_empty())
        .map_or(Sign::Auto, Sign::Identity)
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
    let mut sign = sign_from_env();
    let (mut start, mut dry_run) = (true, false);
    let mut home = None;
    let mut download = crate::models::Download::Ask;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let option = arg.to_str().unwrap_or("");
        if let Some(parsed) = sign_option(option, &mut rest, &mut sign) {
            if let Err(why) = parsed {
                return usage(err, "install", &why, INSTALL_USAGE);
            }
            continue;
        }
        let parsed = match option {
            "--from" => path_value(option, rest.next()).map(|p| from = Some(p)),
            "--engine" => path_value(option, rest.next()).map(|p| engines.push(p)),
            "--home" => path_value(option, rest.next()).map(|p| home = Some(p)),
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
        applications: applications_dir(&home, launchd),
        home,
        launchd,
        models: Some(download),
        pinned: crate::models::manifest::pinned(),
        model_env: launchd,
        waits: Waits::REAL,
        real_home: (!launchd)
            .then(|| crate::procinfo::user_home(env.uid))
            .flatten(),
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
        applications: applications_dir(&home, launchd),
        home,
        launchd,
        lease_wait: LEASE_WAIT,
        real_home: (!launchd)
            .then(|| crate::procinfo::user_home(env.uid))
            .flatten(),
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
    status(
        &home,
        launchd,
        &applications_dir(&home, launchd),
        &mut MacSystem { uid: env.uid },
        out,
    );
    let _ = writeln!(out);
    crate::models::report(
        &home,
        verify,
        &crate::models::home_arg(&home, !launchd),
        out,
    );
    0
}

/// Run `scand bundle`.
pub fn run_bundle(
    args: &[std::ffi::OsString],
    env: &crate::daemon::cli::Env,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let mut from = env.exe.parent().map(Path::to_path_buf);
    let mut engines = Vec::new();
    let mut sign = sign_from_env();
    let mut out_dir = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let option = arg.to_str().unwrap_or("");
        if let Some(parsed) = sign_option(option, &mut rest, &mut sign) {
            if let Err(why) = parsed {
                return usage(err, "bundle", &why, BUNDLE_USAGE);
            }
            continue;
        }
        let parsed = match option {
            "--from" => path_value(option, rest.next()).map(|p| from = Some(p)),
            "--engine" => path_value(option, rest.next()).map(|p| engines.push(p)),
            "--out" => path_value(option, rest.next()).map(|p| out_dir = Some(p)),
            _ => Err(format!("unexpected {}", arg.to_string_lossy())),
        };
        if let Err(why) = parsed {
            return usage(err, "bundle", &why, BUNDLE_USAGE);
        }
    }
    let (Some(from), Some(out_dir)) = (from, out_dir) else {
        return usage(err, "bundle", "--out DIR is needed", BUNDLE_USAGE);
    };
    let opts = BundleOptions {
        from,
        engines,
        sign,
        out_dir,
    };
    match make_app(&opts, &mut MacSystem { uid: env.uid }, out) {
        Ok(_) => 0,
        Err(why) => {
            let _ = writeln!(err, "scand bundle: {why}");
            1
        }
    }
}

#[cfg(test)]
mod tests;
