//! The service's watch on its own application bundle, and what it does when
//! the bundle goes: macOS does not stop a running program whose bundle is
//! moved to the Trash or deleted, so `scand daemon` notices and uninstalls
//! itself (`spikes/smappservice-trial/scand-trial-agent.swift` proved the
//! steps; this follows it in behaviour).
//!
//! Every step that removes, unregisters or boots out anything acts only on
//! what is proven to be scand's, proves it again immediately before it
//! acts, and when in doubt does nothing and says so in the log: losing a
//! tidy uninstall is acceptable, removing or running something that is not
//! scand's is not.
//!
//! # Who watches
//!
//! Only the real installation ([`Gate`]): a daemon whose own executable,
//! canonicalised, is inside a bundle ([`crate::bundle::bundle_of`]) whose
//! path is exactly `/Applications/Scand.app` (the real one, not a `--home`
//! copy), whose `Info.plist` names scand's identifier, and which either
//! scand's install record names or launchd runs as scand's job in this very
//! process. Anything else (a development build in `target/`, a copy of the
//! app elsewhere, an `--observe-only` daemon) is inert: no watch, no
//! self-uninstall. With `--no-start`, or once the service is stopped, there
//! is no daemon and so no watch at all.
//!
//! # Watching
//!
//! Three event-only descriptors (`O_EVTONLY`: they do not keep a volume from
//! being unmounted) are opened, on the bundle folder, the service's
//! executable in it and `Contents/Info.plist` (deleting a tree removes the
//! children first, and a replaced executable is a new file), and watched
//! with `kqueue` (`EVFILT_VNODE`, for delete, rename and revoke) on a thread
//! of their own that blocks in `kevent`: no polling. Every descriptor is
//! close-on-exec, so the daemon's own restarts and its children inherit
//! none.
//!
//! # The check
//!
//! Any event schedules one check [`DEBOUNCE`] later (events meanwhile join
//! it). It asks the kernel where the bundle folder is now (`fcntl
//! F_GETPATH` on the open descriptor) and compares the device and inode
//! there with the folder's, then classifies ([`Verdict`]):
//!
//! * in place: at its path, with its executable and `Info.plist`: nothing
//!   happens (the children are watched again: a replaced file is a new one);
//! * moved: somewhere else, not in a Trash: logged, the service keeps
//!   running;
//! * trashed: inside the user's own Trash (`~/.Trash`) or a volume's Trash
//!   for this user (`/Volumes/<disk>/.Trashes/<uid>`), and nowhere else (a
//!   folder that merely has that name elsewhere is "moved");
//! * deleted: only when the original path definitely does not exist
//!   (`ENOENT`) and the kernel has no path for the folder (or one that
//!   definitely does not exist either);
//! * unknown: anything that cannot be told for certain (a permission or
//!   input/output error, a folder at its path missing its executable or
//!   `Info.plist`): nothing happens, the watch goes on;
//! * replaced: whatever became of it, a bundle with scand's identifier
//!   ([`crate::bundle::BUNDLE_ID`]) is now at its original path: an update
//!   (`scand install`, or a new copy dragged over the old one).
//!
//! Before trashed or deleted stops anything, the watch waits [`SETTLE`]
//! and classifies again: a bundle put back meanwhile is in place (nothing
//! happens), one replaced meanwhile is "replaced".
//!
//! # Uninstalling itself
//!
//! On trashed, deleted or replaced the watch sets the daemon's stop flag:
//! the daemon stops as on `SIGTERM` (a scan in progress ends as a normal
//! stop: the pages already stored stay in the spool for recovery; nothing
//! new starts), its job worker and the worker's progress helper end with
//! it, and the daemon waits, within its shutdown wait, for the worker lease
//! to be free. The service exits for a replaced bundle, and for one put
//! back after the settling wait; the next open of the app starts it again.
//! Then ([`finish`]), all under the command lock:
//!
//! 1. The command lock (`crate::models::try_command_lock`), without
//!    waiting. Held by another process: an install or uninstall runs (an
//!    update swapping the bundle in, say); it is the update marker, held for
//!    the install's whole run and let go by the kernel when it ends, so it
//!    is never stale. Then nothing is removed, unregistered or booted out:
//!    the daemon just ends. A lock that cannot be taken at all (its file
//!    cannot be opened) is not contention: it is logged, and again nothing
//!    destructive happens.
//! 2. The bundle is classified one final time under the lock: one that came
//!    back (Put Back from the Trash), was moved out of the Trash, was
//!    replaced, or cannot be told, keeps everything: the daemon just ends.
//!    The proof of ownership is asked again (the install record names this
//!    bundle, or launchd runs this process as scand's job); without it,
//!    nothing is removed.
//! 3. The files ([`crate::install::remove_after_self_uninstall`]): the same
//!    checks of the managed folders as `scand uninstall` (nothing removed if
//!    one fails); the command link only if it still is a link into this
//!    bundle; the install record if it names this bundle; and, only if the
//!    job worker was seen to end, the model entries that scand's record
//!    proves are its own (its clones and links of the recorded identity,
//!    never what a link points to, never a file put there or replaced by
//!    hand, never LM Studio's folders or the Hugging Face cache:
//!    [`crate::models::uninstall`]). The configuration, the certificate pin,
//!    the spool (unfinished scans) and the logs stay.
//! 4. The registration: for a bundle in the Trash, once it is proven scand's
//!    again ([`crate::bundle::prove_ours`]: no link, its identifier), the
//!    bundle's own main program is run from there with
//!    `--unregister-service` (`SMAppService.agent(plistName:).unregister()`,
//!    in a new process group, so that macOS ending this job does not end it
//!    too; at most [`UNREGISTER_WAIT`]). A bundle deleted outright has no
//!    program left to run (the trial showed that `unregister()` fails there
//!    anyway, "invalid argument"): macOS may keep a stale "enabled" record
//!    of the job until the app is next opened, which repairs it.
//! 5. If launchd still has the job, running this very process, a detached
//!    `launchctl bootout gui/<uid>/com.rungie.scand` (new process group,
//!    standard input and output closed) removes it; the daemon waits
//!    [`BOOTOUT_GRACE`] for it, then exits with status 0, still holding the
//!    command lock, which the kernel lets go when the process ends.

#![allow(unsafe_code)]

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustix::event::kqueue::{Event, EventFilter, EventFlags, VnodeEvents, kevent, kqueue};
use rustix::fs::{Mode, OFlags};
use rustix::io::{Errno, FdFlags, fcntl_getfd, fcntl_setfd};

use crate::bundle;
use crate::daemon::Log;
use crate::install::Agent;
use crate::models::LockError;

/// How long after the first event the bundle is checked.
pub const DEBOUNCE: Duration = Duration::from_secs(1);

/// How long a bundle found trashed or deleted must stay so before the
/// service stops for it: a Put Back or a slow replacement within it keeps
/// everything.
pub const SETTLE: Duration = Duration::from_secs(10);

/// How long the daemon waits for its own `launchctl bootout` before it exits.
pub const BOOTOUT_GRACE: Duration = Duration::from_secs(3);

/// The longest the main program's `--unregister-service` may take.
pub const UNREGISTER_WAIT: Duration = Duration::from_secs(15);

/// `<fcntl.h>` `O_EVTONLY`: open for event notifications only.
const EVTONLY: u32 = 0x8000;

/// What became of the bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    InPlace,
    /// Elsewhere, not in a Trash: the service keeps running.
    Moved(PathBuf),
    /// In the user's Trash, at this path.
    Trashed(PathBuf),
    /// Definitely gone (why).
    Deleted(String),
    /// Cannot be told for certain (why): nothing happens.
    Unknown(String),
    /// Another bundle of scand's is at the original path.
    Replaced,
}

impl Verdict {
    /// Its name in the log.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::InPlace => "in-place",
            Self::Moved(_) => "moved",
            Self::Trashed(_) => "trashed",
            Self::Deleted(_) => "deleted",
            Self::Unknown(_) => "unknown",
            Self::Replaced => "replaced",
        }
    }

    /// Whether the service stops for it.
    #[must_use]
    pub fn stops(&self) -> bool {
        matches!(self, Self::Trashed(_) | Self::Deleted(_) | Self::Replaced)
    }

    /// Whether it is one of the two that uninstall (after [`SETTLE`]).
    #[must_use]
    pub fn uninstalls(&self) -> bool {
        matches!(self, Self::Trashed(_) | Self::Deleted(_))
    }
}

/// Where this user's Trash folders are: `HOME/.Trash`, and on any volume
/// `.Trashes/<uid>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Places {
    /// The home folder (as the kernel spells it: resolved).
    pub home: PathBuf,
    pub uid: u32,
}

impl Places {
    /// The places of the home `home` (resolved if it can be) and user `uid`.
    #[must_use]
    pub fn new(home: &Path, uid: u32) -> Self {
        Self {
            home: fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf()),
            uid,
        }
    }
}

/// Whether `path` lies inside this user's Trash: below `HOME/.Trash`, or
/// below `.Trashes/<uid>` at the top of a volume (`/Volumes/<disk>/` or the
/// start-up disk's `/`). A folder that merely has such a name elsewhere is
/// not a Trash.
#[must_use]
pub fn in_trash(path: &Path, places: &Places) -> bool {
    let user = places.home.join(".Trash");
    if path.starts_with(&user) && path != user {
        return true;
    }
    let names: Vec<&OsStr> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect();
    let uid = places.uid.to_string();
    let trash_at = |at: usize| {
        names.get(at).is_some_and(|n| *n == ".Trashes")
            && names.get(at + 1).is_some_and(|n| *n == uid.as_str())
            && names.len() > at + 2
    };
    path.is_absolute()
        && (trash_at(0) || (names.first().is_some_and(|n| *n == "Volumes") && trash_at(2)))
}

/// The watched bundle: an event-only descriptor on its folder, and what it
/// was when opened.
pub struct Bundle {
    /// The path the watch was given (`/Applications/Scand.app`): what the
    /// command link and the install record name.
    given: PathBuf,
    /// The same folder as the kernel spells it (`F_GETPATH`), which the
    /// checks compare with what it says later.
    original: PathBuf,
    exe_name: OsString,
    places: Places,
    fd: OwnedFd,
    dev: u64,
    ino: u64,
}

/// An event-only, close-on-exec descriptor on `path` (never through a
/// link at the last component).
fn open_evtonly(path: &Path) -> io::Result<OwnedFd> {
    let flags = OFlags::from_bits_retain(EVTONLY) | OFlags::CLOEXEC | OFlags::NOFOLLOW;
    Ok(rustix::fs::open(path, flags, Mode::empty())?)
}

impl Bundle {
    /// Watch the bundle `bundle`, whose service executable is named
    /// `exe_name`; a Trash is one of `places`.
    ///
    /// # Errors
    /// The bundle cannot be opened or looked at.
    pub fn open(bundle: &Path, exe_name: &OsStr, places: Places) -> io::Result<Self> {
        let fd = open_evtonly(bundle)?;
        let stat = rustix::fs::fstat(&fd)?;
        let original = path_of(&fd).unwrap_or_else(|_| bundle.to_path_buf());
        Ok(Self {
            given: bundle.to_path_buf(),
            original,
            exe_name: exe_name.to_os_string(),
            places,
            fd,
            dev: u64::try_from(stat.st_dev).unwrap_or(u64::MAX),
            ino: stat.st_ino,
        })
    }

    /// Where the bundle was when the watch began, as the kernel spells it.
    #[must_use]
    pub fn original(&self) -> &Path {
        &self.original
    }

    /// The path the watch was given.
    #[must_use]
    pub fn given(&self) -> &Path {
        &self.given
    }

    /// The files watched besides the folder, at the original path.
    fn children(&self) -> [PathBuf; 2] {
        [
            self.original.join(bundle::MACOS).join(&self.exe_name),
            self.original.join(bundle::INFO),
        ]
    }

    /// Whether `path` is this very folder.
    fn is_ours(&self, path: &Path) -> bool {
        fs::symlink_metadata(path).is_ok_and(|m| m.dev() == self.dev && m.ino() == self.ino)
    }

    /// Whether another bundle of scand's is at the original path.
    fn replaced(&self) -> bool {
        if self.is_ours(&self.given) {
            return false;
        }
        fs::symlink_metadata(&self.given).is_ok_and(|m| m.is_dir())
            && bundle::identifier(&self.given).is_some_and(|id| id == bundle::BUNDLE_ID)
    }

    /// What became of the bundle (see the module documentation).
    #[must_use]
    pub fn classify(&self) -> Verdict {
        let verdict = self.where_it_is();
        if verdict != Verdict::InPlace && self.replaced() {
            return Verdict::Replaced;
        }
        verdict
    }

    fn where_it_is(&self) -> Verdict {
        // Only a definite "no such file" counts toward deleted.
        let gone = |path: &Path| {
            fs::symlink_metadata(path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
        };
        let current = match path_of(&self.fd) {
            Ok(current) => current,
            Err(why) if gone(&self.given) => {
                return Verdict::Deleted(format!(
                    "{} does not exist, and the kernel has no path for the folder ({why})",
                    self.given.display()
                ));
            }
            Err(why) => {
                return Verdict::Unknown(format!(
                    "the kernel has no path for the folder ({why}), but {} cannot be shown to \
                     be gone",
                    self.given.display()
                ));
            }
        };
        if !self.is_ours(&current) {
            if gone(&current) && gone(&self.given) {
                return Verdict::Deleted(format!(
                    "neither {} nor {} exists",
                    self.given.display(),
                    current.display()
                ));
            }
            return Verdict::Unknown(format!(
                "{} is not the watched folder, and it cannot be shown to be gone",
                current.display()
            ));
        }
        if current == self.original {
            let missing: Vec<String> = self
                .children()
                .iter()
                .filter(|p| fs::symlink_metadata(p).is_err())
                .map(|p| p.display().to_string())
                .collect();
            if missing.is_empty() {
                return Verdict::InPlace;
            }
            return Verdict::Unknown(format!("at its path, but without {}", missing.join(", ")));
        }
        if in_trash(&current, &self.places) {
            Verdict::Trashed(current)
        } else {
            Verdict::Moved(current)
        }
    }
}

/// The path the kernel has for the open descriptor `fd` (`F_GETPATH`).
///
/// # Errors
/// It has none (why).
fn path_of(fd: &OwnedFd) -> Result<PathBuf, String> {
    use std::os::unix::ffi::OsStrExt;
    let path = rustix::fs::getpath(fd).map_err(|e| e.to_string())?;
    let path = PathBuf::from(OsStr::from_bytes(path.to_bytes()));
    if path.is_absolute() {
        Ok(path)
    } else {
        Err(format!("a relative path {}", path.display()))
    }
}

/// The vnode events watched.
fn events() -> VnodeEvents {
    VnodeEvents::DELETE | VnodeEvents::RENAME | VnodeEvents::REVOKE
}

/// The names of `flags`, for the log.
fn event_names(flags: VnodeEvents) -> String {
    let mut names = Vec::new();
    for (flag, name) in [
        (VnodeEvents::DELETE, "delete"),
        (VnodeEvents::RENAME, "rename"),
        (VnodeEvents::REVOKE, "revoke"),
    ] {
        if flags.contains(flag) {
            names.push(name);
        }
    }
    if names.is_empty() {
        "other".to_owned()
    } else {
        names.join("+")
    }
}

/// A kqueue and the descriptors registered with it.
struct Queue {
    kq: OwnedFd,
}

impl Queue {
    fn new() -> io::Result<Self> {
        let kq = kqueue()?;
        let flags = fcntl_getfd(&kq)?;
        fcntl_setfd(&kq, flags | FdFlags::CLOEXEC)?;
        Ok(Self { kq })
    }

    fn change(&self, fd: &OwnedFd, flags: EventFlags) -> io::Result<()> {
        let change = Event::new(
            EventFilter::Vnode {
                vnode: fd.as_raw_fd(),
                flags: events(),
            },
            flags,
            std::ptr::null_mut(),
        );
        let mut none: Vec<Event> = Vec::new();
        // SAFETY: `fd` is open for the duration of the call, and every
        // descriptor registered is deleted from the queue (`remove`) before
        // it is closed, or outlives the queue (the bundle's).
        unsafe { kevent(&self.kq, &[change], &mut none, Some(Duration::ZERO)) }?;
        Ok(())
    }

    fn add(&self, fd: &OwnedFd) -> io::Result<()> {
        self.change(fd, EventFlags::ADD | EventFlags::CLEAR)
    }

    fn remove(&self, fd: &OwnedFd) {
        let _ = self.change(fd, EventFlags::DELETE);
    }

    /// Wait (at most `timeout`; `None`: for ever) for events; the flags of
    /// those that came, with the descriptor each is on.
    fn wait(&self, timeout: Option<Duration>) -> io::Result<Vec<(i32, VnodeEvents)>> {
        let mut out: Vec<Event> = Vec::with_capacity(8);
        loop {
            out.clear();
            // SAFETY: as in `change`: only descriptors that are open are
            // registered.
            let got = unsafe {
                kevent(
                    &self.kq,
                    &[],
                    rustix::buffer::spare_capacity(&mut out),
                    timeout,
                )
            };
            match got {
                Ok(_) => break,
                Err(Errno::INTR) => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(out
            .iter()
            .filter_map(|e| match e.filter() {
                EventFilter::Vnode { vnode, flags } => Some((vnode, flags)),
                _ => None,
            })
            .collect())
    }

    /// Wait until `due`, passing each event that comes meanwhile (its
    /// descriptor and flags) to `take`; `Err` if the queue fails.
    fn wait_until(&self, due: Instant, mut take: impl FnMut(i32, VnodeEvents)) -> io::Result<()> {
        while let Some(left) = due
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
        {
            for (fd, flags) in self.wait(Some(left))? {
                take(fd, flags);
            }
        }
        Ok(())
    }
}

/// The descriptors of the bundle's children, registered with `queue`.
fn arm(queue: &Queue, bundle: &Bundle, log: &dyn Log) -> Vec<(OwnedFd, &'static str)> {
    let mut armed = Vec::new();
    for (path, name) in bundle
        .children()
        .into_iter()
        .zip(["executable", "Info.plist"])
    {
        match open_evtonly(&path).and_then(|fd| queue.add(&fd).map(|()| fd)) {
            Ok(fd) => armed.push((fd, name)),
            Err(e) => log.line(&format!(
                "self-uninstall watch: {} cannot be watched ({e})",
                path.display()
            )),
        }
    }
    armed
}

/// Start the watch of `bundle` on a thread of its own: `on` is called once,
/// with the verdict that stops the service (trashed or deleted for at least
/// `settle`, or replaced), and the thread ends. A watch that cannot be set
/// up says so in the log and returns the error; one that fails later says
/// so and ends.
///
/// # Errors
/// The kqueue cannot be made, or the bundle's descriptor not registered.
pub fn spawn(
    bundle: Arc<Bundle>,
    on: Box<dyn FnOnce(Verdict) + Send>,
    log: Arc<dyn Log>,
    settle: Duration,
) -> io::Result<()> {
    let queue = Queue::new()?;
    queue.add(&bundle.fd)?;
    std::thread::Builder::new()
        .name("bundle-watch".to_owned())
        .spawn(move || watch(&queue, &bundle, on, &*log, settle))?;
    Ok(())
}

/// The log line of a check.
fn said(verdict: &Verdict, bundle: &Bundle, triggers: &[String]) -> String {
    format!(
        "self-uninstall watch: the bundle is {} (events {}; was {}{})",
        verdict.name(),
        triggers.join(","),
        bundle.original().display(),
        match verdict {
            Verdict::Moved(p) | Verdict::Trashed(p) => format!(", now {}", p.display()),
            Verdict::Deleted(why) | Verdict::Unknown(why) => format!(", {why}"),
            Verdict::InPlace | Verdict::Replaced => String::new(),
        }
    )
}

fn watch(
    queue: &Queue,
    bundle: &Bundle,
    on: Box<dyn FnOnce(Verdict) + Send>,
    log: &dyn Log,
    settle: Duration,
) {
    let mut children = arm(queue, bundle, log);
    let name_of = |fd: i32, children: &[(OwnedFd, &'static str)]| {
        if fd == bundle.fd.as_raw_fd() {
            "bundle"
        } else {
            children
                .iter()
                .find(|(c, _)| c.as_raw_fd() == fd)
                .map_or("child", |(_, n)| n)
        }
    };
    loop {
        let mut triggers = Vec::new();
        let first = match queue.wait(None) {
            Ok(events) => events,
            Err(e) => {
                log.line(&format!("self-uninstall watch: ended ({e})"));
                return;
            }
        };
        if first.is_empty() {
            continue;
        }
        for (fd, flags) in first {
            triggers.push(format!("{}:{}", name_of(fd, &children), event_names(flags)));
        }
        // One check, the debounce after the first event; later events join.
        if let Err(e) = queue.wait_until(Instant::now() + DEBOUNCE, |fd, flags| {
            triggers.push(format!("{}:{}", name_of(fd, &children), event_names(flags)));
        }) {
            log.line(&format!("self-uninstall watch: ended ({e})"));
            return;
        }
        let mut verdict = bundle.classify();
        log.line(&said(&verdict, bundle, &triggers));
        if verdict.uninstalls() {
            // Settle: a Put Back or a slow replacement within it keeps
            // everything.
            log.line(&format!(
                "self-uninstall watch: looking again in {} s before anything stops",
                settle.as_secs()
            ));
            let mut later = Vec::new();
            if let Err(e) = queue.wait_until(Instant::now() + settle, |fd, flags| {
                later.push(format!("{}:{}", name_of(fd, &children), event_names(flags)));
            }) {
                log.line(&format!("self-uninstall watch: ended ({e})"));
                return;
            }
            verdict = bundle.classify();
            log.line(&said(&verdict, bundle, &later));
        }
        match verdict {
            Verdict::InPlace | Verdict::Unknown(_) => {
                // A replaced file is a new one: watch the new ones.
                for (fd, _) in &children {
                    queue.remove(fd);
                }
                children.clear();
                children = arm(queue, bundle, log);
            }
            Verdict::Moved(_) => {}
            stops => {
                on(stops);
                for (fd, _) in &children {
                    queue.remove(fd);
                }
                return;
            }
        }
    }
}

/// The command lock, held by the self-uninstall from its first destructive
/// step to the end of the process (`None` in the tests' fakes).
pub struct Held(pub Option<fs::File>);

/// The steps of the self-uninstall that reach outside the daemon (the tests
/// give a fake).
pub trait Uninstaller {
    /// Take the command lock without waiting.
    ///
    /// # Errors
    /// Another process holds it ([`LockError::Busy`]), or it cannot be
    /// taken ([`LockError::Failed`]).
    fn lock(&mut self) -> Result<Held, LockError>;
    /// Whether this installation is proven scand's: the install record
    /// names `bundle`, or launchd runs this process as scand's job.
    fn owns(&mut self, bundle: &Path) -> bool;
    /// The command link, the install record and (with `models`) the model
    /// entries, under the command lock the caller holds; what was done.
    ///
    /// # Errors
    /// A check failed (nothing removed), or a removal failed.
    fn remove_files(&mut self, bundle: &Path, models: bool) -> Result<String, String>;
    /// Run the main program of the bundle at `bundle` (in the Trash) with
    /// `--unregister-service`.
    ///
    /// # Errors
    /// It could not run, or `ServiceManagement` refused.
    fn unregister(&mut self, bundle: &Path) -> Result<(), String>;
    /// What launchd has of the job.
    ///
    /// # Errors
    /// launchd could not say.
    fn job(&mut self) -> Result<Agent, String>;
    /// Start `launchctl bootout` of the job, detached; do not wait for it.
    ///
    /// # Errors
    /// It could not be started.
    fn bootout_detached(&mut self) -> Result<(), String>;
    /// Wait `d` (the grace for the boot-out).
    fn pause(&mut self, d: Duration);
}

/// How the self-uninstall ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finished {
    /// The bundle is back, moved out of the Trash, replaced, or cannot be
    /// told: nothing was removed or unregistered.
    Kept(Verdict),
    /// An install or uninstall runs: nothing was removed or unregistered.
    Busy,
    /// The command lock could not be taken at all (why): nothing was
    /// removed or unregistered.
    LockFailed(String),
    /// The installation is not proven scand's: nothing was removed or
    /// unregistered.
    NotOurs,
    /// Removed and unregistered as far as it could be.
    Uninstalled,
}

/// The self-uninstall after the daemon stopped (see the module
/// documentation, steps 1 to 5). `models`: whether the job worker was seen
/// to end (else the model files are kept). Returns how it ended and the
/// command lock, which the caller holds until the process exits.
pub fn finish(
    bundle: &Bundle,
    u: &mut dyn Uninstaller,
    log: &dyn Log,
    models: bool,
) -> (Finished, Option<Held>) {
    let held = match u.lock() {
        Ok(held) => held,
        Err(LockError::Busy(_)) => {
            log.line(
                "self-uninstall: an install or uninstall is running; nothing is removed, \
                 unregistered or booted out here (it does that)",
            );
            return (Finished::Busy, None);
        }
        Err(LockError::Failed(why)) => {
            log.line(&format!(
                "self-uninstall: the command lock cannot be taken ({why}); nothing is removed, \
                 unregistered or booted out"
            ));
            return (Finished::LockFailed(why), None);
        }
    };
    // One final look, under the lock.
    let now = bundle.classify();
    if !now.uninstalls() {
        log.line(&format!(
            "self-uninstall: the bundle is {} now; nothing is removed{}",
            now.name(),
            if now == Verdict::Replaced {
                " (an update: the new copy registers the scanner monitor when it opens)"
            } else {
                ""
            }
        ));
        return (Finished::Kept(now), Some(held));
    }
    if !u.owns(bundle.given()) {
        log.line(
            "self-uninstall: neither the install record names this app nor does launchd run \
             this process as scand's job; nothing is removed or unregistered",
        );
        return (Finished::NotOurs, Some(held));
    }
    match u.remove_files(bundle.given(), models) {
        Ok(said) => log.line(&format!("self-uninstall: {said}")),
        Err(why) => log.line(&format!(
            "self-uninstall: removing scand's files failed: {why}"
        )),
    }
    if let Verdict::Trashed(path) = &now {
        // Proven again immediately before its main program runs.
        match bundle::prove_ours(path).and_then(|()| u.unregister(path)) {
            Ok(()) => log.line("self-uninstall: the scanner monitor's registration was removed"),
            Err(why) => log.line(&format!(
                "self-uninstall: unregistering failed ({why}); launchd is asked next"
            )),
        }
    } else {
        log.line(
            "self-uninstall: the app was deleted outright, so there is no program to \
             unregister with; macOS may list the scanner monitor as enabled until the app is \
             next opened",
        );
    }
    match u.job() {
        Ok(Agent::Running(pid)) if pid == std::process::id() => {
            log.line("self-uninstall: launchd still has the job: launchctl bootout");
            match u.bootout_detached() {
                Ok(()) => u.pause(BOOTOUT_GRACE),
                Err(why) => log.line(&format!("self-uninstall: launchctl bootout failed: {why}")),
            }
        }
        Ok(state) => log.line(&format!(
            "self-uninstall: launchd's job is {state:?}; no boot-out needed"
        )),
        Err(why) => log.line(&format!("self-uninstall: launchd cannot say ({why})")),
    }
    log.line("self-uninstall: done; the configuration, the spool and the logs are kept");
    (Finished::Uninstalled, Some(held))
}

/// What the real installation is ([`SelfWatch::start`] watches only that):
/// the one bundle path, this user's Trash places, the settling wait, and
/// the proof that this process is the installed service.
pub struct Gate {
    /// The only path the bundle may be at: `/Applications/Scand.app`.
    pub app: PathBuf,
    pub places: Places,
    pub settle: Duration,
    /// Whether the bundle is the installed service's: the install record
    /// names it, or launchd runs this process as scand's job.
    pub owned: Box<dyn Fn(&Path) -> bool + Send + Sync>,
}

impl Gate {
    /// The real installation of the user `uid` with the home `home`.
    #[must_use]
    pub fn real(home: &Path, uid: u32) -> Self {
        let record_home = home.to_path_buf();
        Self {
            app: Path::new(crate::install::APPLICATIONS).join(bundle::APP_NAME),
            places: Places::new(home, uid),
            settle: SETTLE,
            owned: Box::new(move |b: &Path| {
                crate::install::record_names(&record_home, b) || launchd_runs_me(uid)
            }),
        }
    }
}

/// Whether launchd runs this very process as scand's job.
fn launchd_runs_me(uid: u32) -> bool {
    matches!(
        crate::install::launchd_state(&format!("gui/{uid}/{}", crate::agent::LABEL)),
        Ok(Agent::Running(pid)) if pid == std::process::id()
    )
}

/// The daemon's side: the bundle it runs from (if any), and the verdict once
/// one stopped it.
pub struct SelfWatch {
    pub bundle: Arc<Bundle>,
    verdict: Arc<Mutex<Option<Verdict>>>,
}

impl SelfWatch {
    /// Start watching the bundle `exe` runs from (canonicalised), setting
    /// `stop` when a verdict stops the service, if `gate` proves it is the
    /// real installation (see the module documentation). `None` for a
    /// program not in a bundle (a development build), one that the gate
    /// does not prove (said in the log), or a watch that could not start
    /// (said in the log).
    #[must_use]
    pub fn start(
        exe: &Path,
        stop: &Arc<std::sync::atomic::AtomicBool>,
        log: &Arc<dyn Log>,
        gate: &Gate,
    ) -> Option<Self> {
        let canonical = fs::canonicalize(exe).ok()?;
        let path = bundle::bundle_of(&canonical)?;
        let inert = |why: String| {
            log.line(&format!(
                "self-uninstall watch: not watching {} ({why}); deleting it does not stop or \
                 uninstall the service",
                path.display()
            ));
        };
        if path != gate.app || fs::canonicalize(&gate.app).ok().as_deref() != Some(&path) {
            inert(format!(
                "only the installed app, {}, uninstalls itself",
                gate.app.display()
            ));
            return None;
        }
        if bundle::identifier(&path).as_deref() != Some(bundle::BUNDLE_ID) {
            inert(format!("its identifier is not {}", bundle::BUNDLE_ID));
            return None;
        }
        if !(gate.owned)(&path) {
            inert(
                "neither scand's install record names it nor does launchd run this process as \
                 scand's job"
                    .to_owned(),
            );
            return None;
        }
        let exe_name = canonical.file_name()?.to_os_string();
        let bundle = match Bundle::open(&path, &exe_name, gate.places.clone()) {
            Ok(bundle) => Arc::new(bundle),
            Err(e) => {
                log.line(&format!(
                    "self-uninstall watch: {} cannot be watched ({e}); deleting the app will not \
                     stop the service",
                    path.display()
                ));
                return None;
            }
        };
        let verdict = Arc::new(Mutex::new(None));
        let slot = Arc::clone(&verdict);
        let flag = Arc::clone(stop);
        let said = Arc::clone(log);
        let on = Box::new(move |v: Verdict| {
            said.line(&format!(
                "self-uninstall: the app was {}; the service stops (a scan in progress ends as a \
                 normal stop)",
                v.name()
            ));
            *slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(v);
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        match spawn(Arc::clone(&bundle), on, Arc::clone(log), gate.settle) {
            Ok(()) => {
                log.line(&format!(
                    "self-uninstall watch: watching {}",
                    bundle.original().display()
                ));
                Some(Self { bundle, verdict })
            }
            Err(e) => {
                log.line(&format!(
                    "self-uninstall watch: cannot start ({e}); deleting the app will not stop \
                     the service"
                ));
                None
            }
        }
    }

    /// The verdict that stopped the service, if one did.
    #[must_use]
    pub fn verdict(&self) -> Option<Verdict> {
        self.verdict
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

/// The real [`Uninstaller`]: scand's files below `home`, the bundle's main
/// program, `launchctl` in the user's GUI domain.
pub struct MacUninstaller {
    pub home: PathBuf,
    pub uid: u32,
}

impl MacUninstaller {
    fn target(&self) -> String {
        format!("gui/{}/{}", self.uid, crate::agent::LABEL)
    }
}

impl Uninstaller for MacUninstaller {
    fn lock(&mut self) -> Result<Held, LockError> {
        crate::models::try_command_lock(&self.home).map(|file| Held(Some(file)))
    }

    fn owns(&mut self, bundle: &Path) -> bool {
        crate::install::record_names(&self.home, bundle) || launchd_runs_me(self.uid)
    }

    fn remove_files(&mut self, bundle: &Path, models: bool) -> Result<String, String> {
        crate::install::remove_after_self_uninstall(&self.home, bundle, models)
    }

    fn unregister(&mut self, bundle: &Path) -> Result<(), String> {
        bundle::prove_ours(bundle)?;
        let program = bundle.join(bundle::MACOS).join(bundle::MAIN_EXE);
        let mut child = Command::new(&program)
            .arg("--unregister-service")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .current_dir("/")
            .process_group(0)
            .spawn()
            .map_err(|e| format!("{}: {e}", program.display()))?;
        let until = Instant::now() + UNREGISTER_WAIT;
        loop {
            match child.try_wait() {
                Ok(Some(status)) if status.success() => return Ok(()),
                Ok(Some(status)) => return Err(format!("it ended with {status}")),
                Ok(None) if Instant::now() < until => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "it did not end within {} s",
                        UNREGISTER_WAIT.as_secs()
                    ));
                }
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    fn job(&mut self) -> Result<Agent, String> {
        crate::install::launchd_state(&self.target())
    }

    fn bootout_detached(&mut self) -> Result<(), String> {
        Command::new("/bin/launchctl")
            .args(["bootout", &self.target()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .current_dir("/")
            .process_group(0)
            .spawn()
            .map(drop)
            .map_err(|e| format!("launchctl: {e}"))
    }

    fn pause(&mut self, d: Duration) {
        std::thread::sleep(d);
    }
}

/// Wait (at most `limit`) until no job worker holds the worker lease in
/// `spool`: the worker, and its progress helper, have ended. `false` if it
/// still does, or the lease cannot be looked at.
#[must_use]
pub fn wait_for_worker(spool: &Path, limit: Duration) -> bool {
    let until = Instant::now() + limit;
    loop {
        match crate::daemon::lease::probe(&crate::daemon::lease::worker_lease(spool)) {
            Ok(crate::daemon::lease::State::Held(_)) if Instant::now() < until => {
                std::thread::sleep(Duration::from_millis(250));
            }
            Ok(crate::daemon::lease::State::Held(_)) | Err(_) => return false,
            Ok(crate::daemon::lease::State::Free) => return true,
        }
    }
}

#[cfg(test)]
mod tests;
