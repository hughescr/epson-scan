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
//! # Install, step by step
//!
//! 0. The engines' models are found, verified and referred to from
//!    `models/`, or downloaded with consent (`--yes`, `--no-download`; see
//!    [`crate::models`]). This runs every time, also when the programs are
//!    up to date. A failure, or a model that the configured readers load
//!    from `models/` and that is still missing, stops the install before
//!    anything else is changed.
//! 1. The programs to install are checked (regular, executable files) and
//!    hashed. If they are what was installed last time (recorded in
//!    `.installed.json`), the plist is unchanged and the service runs, there
//!    is nothing to do, and nothing is touched.
//! 2. Each program is copied beside its destination under a temporary name
//!    and, when a code-signing identity is used, signed there.
//! 3. A running service is stopped (`launchctl bootout`): the daemon finishes
//!    a scan in progress first, within its shutdown wait.
//! 4. The new programs are renamed into place, each in one step.
//! 5. A configuration is written if there is none (the engine readers of the
//!    engines installed, and their directory); an existing one is never
//!    changed. Either way it must load, or the service is not started.
//! 6. The plist is written, and the service is started (`launchctl enable`,
//!    `launchctl bootstrap`) unless `--no-start`.
//!
//! `--dry-run` says what would be done and does nothing. `--home DIR`
//! installs below another folder (to try it out) and never touches launchd.
//!
//! # Signing
//!
//! A locally built program is signed ad hoc by the linker: its identity is
//! its own hash, so each build is a new program to macOS, which may ask for
//! the Desktop and Local Network permissions again after an update. With a
//! code-signing identity in the keychain, each installed program is signed
//! with it instead (`codesign --sign`), under a fixed identifier
//! (`com.hughescr.scand`, ...), so updates keep one identity. `--sign NAME`
//! uses that identity, and so does `SCAND_SIGN_IDENTITY` ([`SIGN_VAR`]) when
//! neither flag is given; otherwise an identity named [`DEFAULT_IDENTITY`]
//! is used if the keychain has one; `--no-sign` keeps the linker's
//! signature. This program never creates an identity (README, "Signing").

use std::fs::{self, DirBuilder, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::agent::{self, Plan, plist_xml, shell_quote};
use crate::config::{CONFIG_RELATIVE, DaemonArgs, Raw, load};
use crate::publish::{check_private_dir, current_uid};

/// The service's folder below the home folder.
pub const SUPPORT_RELATIVE: &str = "Library/Application Support/scand";

/// The record of what was installed, in the service's folder.
pub const MANIFEST: &str = ".installed.json";

/// The code-signing identity used when the keychain has one by this name.
pub const DEFAULT_IDENTITY: &str = "scand local signing";

/// The environment variable that names the identity to sign with when
/// neither `--sign` nor `--no-sign` is given.
pub const SIGN_VAR: &str = "SCAND_SIGN_IDENTITY";

/// The engine servers that can be installed.
pub const ENGINE_PROGRAMS: [&str; 2] = ["paddle-serve", "ovis-serve"];

/// The name helper's file name.
const HELPER: &str = crate::namegen::apple::HELPER_NAME;

/// How long a started service may take to show a process.
const START_WAIT: Duration = Duration::from_secs(10);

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
}

/// What launchd has of the agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agent {
    Unloaded,
    /// Loaded, with no process right now.
    Loaded,
    Running(u32),
}

impl Agent {
    #[must_use]
    pub fn is_loaded(self) -> bool {
        self != Self::Unloaded
    }

    #[must_use]
    pub fn pid(self) -> Option<u32> {
        match self {
            Self::Running(pid) => Some(pid),
            _ => None,
        }
    }
}

/// launchd, the keychain and `codesign`: everything outside the files.
pub trait System {
    /// What launchd has of the agent.
    fn loaded(&mut self) -> Agent;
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
    /// The names of the code-signing identities in the keychain.
    fn identities(&mut self) -> Vec<String>;
    /// Sign `file` with `identity` under `identifier`.
    ///
    /// # Errors
    /// What `codesign` said.
    fn sign(&mut self, file: &Path, identity: &str, identifier: &str) -> Result<(), String>;
    /// Processes of a `scand daemon` that are not the agent's (`agent`).
    fn other_daemons(&mut self, agent: Option<u32>) -> Vec<u32>;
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

impl System for MacSystem {
    fn loaded(&mut self) -> Agent {
        let Ok(text) = run_tool("/bin/launchctl", &["print", &self.target()]) else {
            return Agent::Unloaded;
        };
        text.lines()
            .find_map(|l| l.trim().strip_prefix("pid = "))
            .and_then(|pid| pid.trim().parse().ok())
            .map_or(Agent::Loaded, Agent::Running)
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

    fn identities(&mut self) -> Vec<String> {
        let Ok(text) = run_tool("/usr/bin/security", &["find-identity", "-p", "codesigning"])
        else {
            return Vec::new();
        };
        text.lines()
            .filter_map(|l| {
                let start = l.find('"')?;
                let end = l.rfind('"')?;
                (end > start).then(|| l[start + 1..end].to_owned())
            })
            .collect()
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

    fn other_daemons(&mut self, agent: Option<u32>) -> Vec<u32> {
        let Ok(text) = run_tool("/bin/ps", &["-axo", "pid=,command="]) else {
            return Vec::new();
        };
        text.lines()
            .filter_map(|line| {
                let mut words = line.split_whitespace();
                let pid: u32 = words.next()?.parse().ok()?;
                let program = words.next()?;
                let is_daemon = Path::new(program).file_name().is_some_and(|n| n == "scand")
                    && words.next() == Some("daemon");
                (is_daemon && Some(pid) != agent).then_some(pid)
            })
            .collect()
    }
}

/// How the programs are signed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sign {
    /// With [`DEFAULT_IDENTITY`] if the keychain has it, else as built.
    Auto,
    /// With this identity.
    Identity(String),
    /// As built (the linker's ad hoc signature).
    Off,
}

/// What `scand install` was asked.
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

/// A built program: a regular, executable file.
fn check_program(path: &Path) -> Result<(), String> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.permissions().mode() & 0o111 == 0 {
        return Err(format!(
            "{}: not an executable file (build it first: ./install.sh)",
            path.display()
        ));
    }
    Ok(())
}

/// The programs `opts` installs, checked and hashed.
fn programs(opts: &Options, layout: &Layout, out: &mut dyn Write) -> Result<Vec<Program>, String> {
    let mut list = Vec::new();
    let mut add = |source: PathBuf, dest: PathBuf, identifier: String| -> Result<(), String> {
        check_program(&source)?;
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

/// The record of an install: each installed file's source hash, and the
/// identity it was signed with.
fn manifest_json(programs: &[Program], layout: &Layout, identity: Option<&str>) -> Value {
    let files: serde_json::Map<String, Value> = programs
        .iter()
        .map(|p| {
            let key = p
                .dest
                .strip_prefix(&layout.support)
                .unwrap_or(&p.dest)
                .to_string_lossy()
                .into_owned();
            (key, json!(p.hash))
        })
        .collect();
    json!({"files": files, "identity": identity, "version": env!("CARGO_PKG_VERSION")})
}

fn read_manifest(layout: &Layout) -> Option<Value> {
    serde_json::from_slice(&fs::read(&layout.manifest).ok()?).ok()
}

/// The configuration written when there is none: the engine readers of the
/// engines installed, and their folder. No scanner address: the daemon finds
/// the scanner by its Bonjour announcement.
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

/// The readers the service will run with: the configuration's, or those of
/// the one an install writes when there is none. A configuration that
/// cannot be read counts as naming every engine (the install then requires
/// every model, and stops later on the configuration anyway).
fn configured_readers(layout: &Layout, programs: &[Program]) -> Vec<String> {
    let strings = |v: &Value| -> Vec<String> {
        v.as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|s| s.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    };
    if !layout.config.exists() {
        return strings(&default_config(programs, layout)["readers"]);
    }
    fs::read_to_string(&layout.config)
        .ok()
        .and_then(|text| Raw::from_json(&text).ok())
        .map_or_else(
            || {
                ENGINE_PROGRAMS
                    .iter()
                    .map(|n| format!("engine:{}", n.trim_end_matches("-serve")))
                    .collect()
            },
            |raw| raw.readers.unwrap_or_default(),
        )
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
    let name = dest
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    dest.with_file_name(format!(".{name}.new-{}", std::process::id()))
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

/// Wait until the agent is no longer loaded.
fn wait_unloaded(sys: &mut dyn System, limit: Duration) -> bool {
    let until = Instant::now() + limit;
    loop {
        if !sys.loaded().is_loaded() {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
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

/// The identity to sign with, if any.
///
/// # Errors
/// The identity asked for is not in the keychain.
fn choose_identity(sign: &Sign, sys: &mut dyn System) -> Result<Option<String>, String> {
    match sign {
        Sign::Off => Ok(None),
        Sign::Auto => Ok(sys
            .identities()
            .into_iter()
            .any(|n| n == DEFAULT_IDENTITY)
            .then(|| DEFAULT_IDENTITY.to_owned())),
        Sign::Identity(name) => {
            if sys.identities().iter().any(|n| n == name) {
                Ok(Some(name.clone()))
            } else {
                Err(format!(
                    "there is no code-signing identity named {name:?} in the keychain \
                     (`security find-identity -p codesigning` lists them)"
                ))
            }
        }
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
    let programs = programs(opts, &layout, out)?;
    let identity = choose_identity(&opts.sign, sys)?;
    // The models first: a download that fails, or a model that the readers
    // need and that is not there, leaves the running service and the
    // installed programs as they were.
    if let Some(download) = opts.models {
        let readers = configured_readers(&layout, &programs);
        let needed = crate::reader::engine::default_model_engines(&readers);
        crate::models::install_step(
            &opts.home,
            opts.launchd,
            download,
            opts.dry_run,
            &needed,
            out,
        )?;
        let _ = writeln!(out);
    }
    let wanted = manifest_json(&programs, &layout, identity.as_deref());
    let spec = layout
        .agent
        .spec(&layout.scand(), None, shutdown_wait(&layout))
        .map_err(|e| e.to_string())?;
    let xml = plist_xml(&spec);
    let state = if opts.launchd {
        sys.loaded()
    } else {
        Agent::Unloaded
    };
    let running = state.pid();
    let same_files = read_manifest(&layout)
        .is_some_and(|m| m["files"] == wanted["files"] && m["identity"] == wanted["identity"])
        && programs.iter().all(|p| p.dest.is_file());
    let same_plist = fs::read_to_string(&layout.agent.plist_path).is_ok_and(|t| t == xml);
    if same_files && same_plist && (running.is_some() || !opts.start || !opts.launchd) {
        let _ = writeln!(out, "scand is up to date: nothing changed.");
        summary(
            &layout,
            &programs,
            identity.as_deref(),
            running,
            false,
            opts,
            sys,
            out,
        );
        return Ok(());
    }
    if opts.dry_run {
        let _ = writeln!(out, "Dry run: nothing is changed. An install would:");
        for p in &programs {
            let _ = writeln!(out, "  copy {} to {}", p.source.display(), p.dest.display());
        }
        if let Some(id) = &identity {
            let _ = writeln!(out, "  sign them with {id:?}");
        }
        if state.is_loaded() {
            let _ = writeln!(out, "  stop the running service (launchctl bootout)");
        }
        if !layout.config.exists() {
            let _ = writeln!(
                out,
                "  write {}:\n{}",
                layout.config.display(),
                serde_json::to_string_pretty(&default_config(&programs, &layout))
                    .unwrap_or_default()
            );
        }
        let _ = writeln!(out, "  write {}:\n{xml}", layout.agent.plist_path.display());
        if opts.launchd && opts.start {
            let _ = writeln!(out, "  start the service (launchctl bootstrap)");
        }
        return Ok(());
    }

    // Stage every program beside its destination, signed.
    program_dir(&layout.support, 0o700)?;
    program_dir(&layout.bin, 0o755)?;
    if programs.iter().any(|p| p.dest.starts_with(&layout.engines)) {
        program_dir(&layout.engines, 0o755)?;
    }
    let mut ready = Vec::new();
    for p in &programs {
        let copy = copy_staged(p).inspect_err(|_| clean(&ready))?;
        ready.push(copy.clone());
        if let Some(id) = &identity
            && let Err(why) = sys.sign(&copy, id, &p.identifier)
        {
            clean(&ready);
            return Err(format!("signing {} failed: {why}", p.dest.display()));
        }
    }

    // Stop the running service: a scan in progress finishes first.
    if state.is_loaded() {
        let wait = spec.exit_timeout + 30;
        let _ = writeln!(
            out,
            "Stopping the running service (a scan in progress finishes first; up to {wait} s)..."
        );
        let _ = out.flush();
        if let Err(why) = sys.bootout() {
            clean(&ready);
            return Err(format!("the running service could not be stopped: {why}"));
        }
        if !wait_unloaded(sys, Duration::from_secs(wait)) {
            clean(&ready);
            return Err(format!("the running service did not stop within {wait} s"));
        }
    }

    // Into place, each program in one step.
    for (p, copy) in programs.iter().zip(&ready) {
        fs::rename(copy, &p.dest).map_err(|e| format!("{}: {e}", p.dest.display()))?;
    }
    fs::write(
        &layout.manifest,
        serde_json::to_string_pretty(&wanted).unwrap_or_default(),
    )
    .map_err(|e| format!("{}: {e}", layout.manifest.display()))?;

    // The configuration: written only if there is none.
    let wrote_config = if layout.config.exists() {
        false
    } else {
        write_config(&layout.config, &default_config(&programs, &layout))?;
        true
    };
    if let Err(e) = load(&no_flags(), Some(&layout.home)) {
        agent::write_plist(&layout.agent, &xml).map_err(|e| e.to_string())?;
        return Err(format!(
            "the programs are installed, but the configuration {} is not usable: {e}; fix it \
             and run the install again (the service was not started)",
            layout.config.display()
        ));
    }
    agent::write_plist(&layout.agent, &xml).map_err(|e| e.to_string())?;

    let mut pid = None;
    if opts.launchd && opts.start {
        sys.bootstrap(&layout.agent.plist_path)
            .map_err(|why| format!("the service could not be started: {why}"))?;
        let until = Instant::now() + START_WAIT;
        while pid.is_none() && Instant::now() < until {
            pid = sys.loaded().pid();
            if pid.is_none() {
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
    summary(
        &layout,
        &programs,
        identity.as_deref(),
        pid,
        wrote_config,
        opts,
        sys,
        out,
    );
    Ok(())
}

fn clean(files: &[PathBuf]) {
    for file in files {
        let _ = fs::remove_file(file);
    }
}

/// Write the configuration (owner only); never over an existing file.
fn write_config(path: &Path, value: &Value) -> Result<(), String> {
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
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// What is installed and where, and what to expect.
#[allow(clippy::too_many_arguments)]
fn summary(
    layout: &Layout,
    programs: &[Program],
    identity: Option<&str>,
    pid: Option<u32>,
    wrote_config: bool,
    opts: &Options,
    sys: &mut dyn System,
    out: &mut dyn Write,
) {
    let signed = identity.map_or_else(
        || "signed ad hoc by the linker".to_owned(),
        |id| format!("signed with {id:?}"),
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
    let _ = writeln!(out, "Agent:         {}", layout.agent.plist_path.display());
    let log = layout.agent.log_file();
    let _ = writeln!(out, "Log:           {}", log.display());
    let service = match (opts.launchd, opts.start, pid) {
        (false, _, _) => "not started (--home: launchd is not used)".to_owned(),
        (true, false, _) => "not started (--no-start)".to_owned(),
        (true, true, Some(pid)) => format!("running, process {pid}"),
        (true, true, None) => "loaded, but no process yet: see the log".to_owned(),
    };
    let _ = writeln!(out, "Service:       {service}");
    let scand = shell_quote(&layout.scand().to_string_lossy());
    let _ = writeln!(
        out,
        "\n  see the log:   tail -f {}\n  status:        {scand} status\n  update:        git pull && ./install.sh\n  uninstall:     {scand} uninstall   (--purge also removes the configuration and logs)",
        shell_quote(&log.to_string_lossy())
    );
    if opts.launchd {
        let others = sys.other_daemons(pid);
        if !others.is_empty() {
            let _ = writeln!(
                out,
                "\nwarning: another `scand daemon` is running (process {}), not started by this \
                 agent; stop it, or both will watch the scanner.",
                others
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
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
}

/// Remove `path` if it is a file; say so.
fn remove_file(path: &Path, dry_run: bool, out: &mut dyn Write) -> Result<(), String> {
    if !path.is_file() && !path.is_symlink() {
        return Ok(());
    }
    if !dry_run {
        fs::remove_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let _ = writeln!(out, "  removed {}", path.display());
    Ok(())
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
    // Before anything is removed: scand's folders must be its own, and no
    // install may be working on the models (held to the end).
    let _models_lock = crate::models::begin_uninstall(&opts.home, opts.dry_run)?;
    if opts.dry_run {
        let _ = writeln!(out, "Dry run: nothing is changed. An uninstall would:");
    }
    if opts.launchd && sys.loaded().is_loaded() {
        let wait = agent::EXIT_MARGIN + shutdown_wait(&layout) + 30;
        let _ = writeln!(
            out,
            "  stop the service (a scan in progress finishes first; up to {wait} s)"
        );
        if !opts.dry_run {
            sys.bootout()
                .map_err(|why| format!("the service could not be stopped: {why}"))?;
            if !wait_unloaded(sys, Duration::from_secs(wait)) {
                return Err(format!("the service did not stop within {wait} s"));
            }
        }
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
    let log = layout.agent.log_file();
    let pin = layout.support.join("escl-pin.json");
    let spool = layout.support.join("spool");
    let jobs = fs::read_dir(&spool).map_or(0, Iterator::count);
    if opts.purge {
        for file in [
            layout.config.clone(),
            pin.clone(),
            log.clone(),
            crate::daemon::logfile::old_path(&log),
        ] {
            remove_file(&file, opts.dry_run, out)?;
        }
        remove_empty_dir(&layout.agent.log_dir, opts.dry_run);
        if jobs == 0 && spool.is_dir() {
            remove_empty_dir(&spool, opts.dry_run);
            let _ = writeln!(out, "  removed {}", spool.display());
        }
        remove_empty_dir(&layout.support, opts.dry_run);
    }
    let _ = writeln!(out, "\nKept:");
    if !opts.purge {
        for path in [&layout.config, &pin, &layout.agent.log_dir] {
            if path.exists() {
                let _ = writeln!(out, "  {}", path.display());
            }
        }
    }
    if jobs > 0 {
        let _ = writeln!(
            out,
            "  {} ({jobs} job(s) not yet published: their pages are kept)",
            spool.display()
        );
    } else if !opts.purge && spool.exists() {
        let _ = writeln!(out, "  {}", spool.display());
    }
    let _ = writeln!(out, "  your documents (never touched)");
    let _ = writeln!(
        out,
        "  the model files in LM Studio's folders and the Hugging Face cache (never touched)"
    );
    Ok(())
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
            let _ = writeln!(out, "Installed:     no (run ./install.sh in the checkout)");
        }
    }
    let service = if launchd {
        match sys.loaded() {
            Agent::Unloaded => "not loaded".to_owned(),
            Agent::Loaded => "loaded, not running".to_owned(),
            Agent::Running(pid) => format!("running, process {pid}"),
        }
    } else {
        "not looked at (--home)".to_owned()
    };
    let _ = writeln!(out, "Service:       {service}");
    let _ = writeln!(
        out,
        "Configuration: {}{}",
        layout.config.display(),
        if layout.config.exists() {
            ""
        } else {
            " (none)"
        }
    );
    let log = layout.agent.log_file();
    let _ = writeln!(out, "Log:           {}", log.display());
    if let Ok(text) = fs::read_to_string(&log) {
        let lines: Vec<&str> = text.lines().collect();
        let _ = writeln!(out, "\nThe log's last lines:");
        for line in &lines[lines.len().saturating_sub(10)..] {
            let _ = writeln!(out, "  {line}");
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

/// The home folder: `--home DIR` (launchd then is not used) or `HOME`.
fn home_of(
    given: Option<PathBuf>,
    env: &crate::daemon::cli::Env,
) -> Result<(PathBuf, bool), String> {
    match given {
        Some(home) => Ok((home, false)),
        None => env
            .home
            .clone()
            .map(|home| (home, true))
            .ok_or_else(|| "there is no home directory (HOME is not set)".to_owned()),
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
    crate::models::report(&home, verify, out);
    0
}

#[cfg(test)]
mod tests;
