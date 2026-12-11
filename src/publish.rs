//! Writing output files without ever damaging an existing one.
//!
//! The program saves scans of private mail where the user will find them, so
//! an output file must appear whole or not at all, and an existing file must
//! never be replaced or truncated. Three rules, all in this module:
//!
//! 1. **Stage beside the destination.** [`Staging::create_beside`] makes a new
//!    file in the destination's directory (so a later rename stays on one
//!    filesystem) under a name nobody else uses: hidden, unique by process id,
//!    clock and counter, and created with `O_EXCL` so an existing file or
//!    symlink at that name is an error, never followed or truncated. The file
//!    is owner-only (mode 0600). A [`Staging`] removes its file when dropped
//!    unless it was published, so every failure path cleans up exactly the
//!    file this run created and nothing else.
//! 2. **Publish with a rename that refuses to replace.** [`Staging::publish`]
//!    renames the staged file to the destination with `renameat_with` and
//!    `RenameFlags::NOREPLACE` (macOS `renamex_np` with `RENAME_EXCL`), which
//!    the kernel performs atomically: the destination either does not exist
//!    and now holds the complete file, or exists and is untouched
//!    ([`PublishError::Exists`]). `rustix` provides the call without any
//!    `unsafe` here. On a filesystem that does not support the flag the same
//!    guarantee comes from a hard link (which also fails if the destination
//!    exists) followed by removing the staging name.
//! 3. **Collisions.** [`Staging::publish_numbered`] is the same publish but,
//!    when the destination exists, tries `name-1.pdf`, `name-2.pdf`, and so
//!    on, each attempt atomic, and returns the path it took. The number goes
//!    before the extension, after the whole name (an ` (incomplete)` suffix
//!    included). Documents published by `scand scan` and the daemon take
//!    this path; `scand process` fails instead of numbering.
//!
//! [`create_fresh_private_dir`] and [`create_private_file`] are the same
//! idea for the diagnostic dump directory: a new owner-only directory, and
//! files created exclusively inside it.
//!
//! # Trust and durability
//!
//! The program runs unattended for one user; other local users must not be
//! able to read its spools or steer where it writes. The helpers here check a
//! path before it is used ([`check_private_dir`], [`check_owned_dir`],
//! [`open_regular_nofollow`]) and make a rename, link or create durable by
//! flushing the directory that holds the new name ([`sync_dir`]).
//! [`Staging::publish_numbered_with`] calls back before every attempt, so a
//! caller can record which name it is about to take (the publish intent of
//! the spool) and make the publication exactly-once across a crash.

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rustix::fs::{CWD, Mode, OFlags, RenameFlags, renameat_with};
use rustix::io::Errno;

/// A SHA-256 digest.
pub type Sha256 = [u8; 32];

/// Where a test can make the program fail or "crash" at a named point, to
/// prove what a real crash or I/O failure there leaves behind. Outside tests
/// every point is a no-op.
pub mod fault {
    use std::io;

    /// The named points, in the order a job passes them.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Point {
        /// A side's file was renamed to its final name; the manifest does not
        /// yet say it is complete.
        SideRenamed,
        /// The spool directory (or the spool root) is flushed after a name in
        /// it changed.
        SyncSpoolDir,
        /// The manifest's new text is on disk under its temporary name, not
        /// yet renamed over the old one.
        ManifestStaged,
        /// The manifest was replaced.
        ManifestReplaced,
        /// A processing attempt was counted in the manifest; processing has
        /// not started.
        AttemptRecorded,
        /// The publish intent (the name about to be taken, the PDF's hash and
        /// length) is in the manifest; the PDF is not yet visible.
        IntentRecorded,
        /// The PDF is visible under its final name.
        PdfPublished,
        /// The output directory is flushed after the PDF's rename.
        SyncOutDir,
        /// The manifest is about to be rewritten to say the job is
        /// published (a failure here is a failed write of that record).
        MarkingPublished,
        /// The manifest says the job is published; cleanup has not started.
        MarkedPublished,
        /// The pin directory is flushed after the pin was linked into place.
        SyncPinDir,
        /// The extended attribute is about to be set on the staged file
        /// ([`crate::filemeta`]).
        FileMetadata,
    }

    #[cfg(test)]
    mod plan {
        use std::cell::{Cell, RefCell};

        use super::Point;

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum Act {
            /// The operation at the point fails with an I/O error.
            Fail,
            /// The process "dies" at the point: an unwind that skips every
            /// cleanup a real crash would skip.
            Crash,
        }

        thread_local! {
            /// What happens at which point: the point, how many passes to let
            /// through first, and the act.
            pub(crate) static PLAN: RefCell<Vec<(Point, usize, Act)>> = const { RefCell::new(Vec::new()) };
            /// Every point passed, in order.
            pub(crate) static TRACE: RefCell<Vec<Point>> = const { RefCell::new(Vec::new()) };
            pub(crate) static CRASHED: Cell<bool> = const { Cell::new(false) };
        }
    }

    /// The payload of a simulated crash.
    #[cfg(test)]
    #[derive(Debug)]
    pub(crate) struct Crash;

    /// Pass `point`. In a test that planned a fault there, fail or crash.
    ///
    /// # Errors
    /// Only in tests: the planned failure.
    #[cfg_attr(not(test), allow(clippy::unnecessary_wraps))]
    #[inline]
    pub fn hit(point: Point) -> io::Result<()> {
        #[cfg(test)]
        {
            plan::TRACE.with(|t| t.borrow_mut().push(point));
            let act = plan::PLAN.with(|p| {
                let mut p = p.borrow_mut();
                let at = p.iter().position(|(q, _, _)| *q == point)?;
                if p[at].1 > 0 {
                    p[at].1 -= 1;
                    return None;
                }
                Some(p.remove(at).2)
            });
            match act {
                None => {}
                Some(plan::Act::Fail) => {
                    return Err(io::Error::other(format!("injected failure at {point:?}")));
                }
                Some(plan::Act::Crash) => {
                    plan::CRASHED.with(|c| c.set(true));
                    // Not `panic!`: no panic hook, no message.
                    std::panic::resume_unwind(Box::new(Crash));
                }
            }
        }
        let _ = point;
        Ok(())
    }

    /// Whether a simulated crash is unwinding: cleanup in `Drop` must not
    /// run, as it would not in a real crash.
    #[must_use]
    #[inline]
    pub fn crashed() -> bool {
        #[cfg(test)]
        {
            plan::CRASHED.with(std::cell::Cell::get)
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Make the `skip + 1`th pass of `point` fail.
    #[cfg(test)]
    pub(crate) fn fail_at(point: Point, skip: usize) {
        plan::PLAN.with(|p| p.borrow_mut().push((point, skip, plan::Act::Fail)));
    }

    /// Make the `skip + 1`th pass of `point` crash.
    #[cfg(test)]
    pub(crate) fn crash_at(point: Point, skip: usize) {
        plan::PLAN.with(|p| p.borrow_mut().push((point, skip, plan::Act::Crash)));
    }

    /// Run `f`; `true` if it crashed at a planned point. The crash state is
    /// cleared afterwards, as a restart would.
    #[cfg(test)]
    pub(crate) fn crashes<R>(f: impl FnOnce() -> R) -> bool {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let crashed = plan::CRASHED.with(|c| c.replace(false));
        match outcome {
            Ok(_) => false,
            Err(payload) if payload.is::<Crash>() => crashed,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    /// The points passed since the last [`reset`], in order.
    #[cfg(test)]
    pub(crate) fn trace() -> Vec<Point> {
        plan::TRACE.with(|t| t.borrow().clone())
    }

    /// Forget every plan and the trace.
    #[cfg(test)]
    pub(crate) fn reset() {
        plan::PLAN.with(|p| p.borrow_mut().clear());
        plan::TRACE.with(|t| t.borrow_mut().clear());
        plan::CRASHED.with(|c| c.set(false));
    }
}

/// This process's user id.
#[must_use]
pub fn current_uid() -> u32 {
    rustix::process::getuid().as_raw()
}

fn untrusted(path: &Path, why: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!("{}: {why}", path.display()),
    )
}

/// Check `meta` (of `path`) for ownership by `uid` and, unless
/// `writable_ok`, for no write permission for group or others.
fn check_owner(path: &Path, meta: &fs::Metadata, uid: u32, writable_ok: bool) -> io::Result<()> {
    if meta.uid() != uid {
        return Err(untrusted(
            path,
            &format!("owned by user id {}, not by this user ({uid})", meta.uid()),
        ));
    }
    if !writable_ok && meta.mode() & 0o022 != 0 {
        return Err(untrusted(
            path,
            &format!(
                "writable by group or others (mode {:o}); run chmod go-w on it",
                meta.mode() & 0o7777
            ),
        ));
    }
    Ok(())
}

/// Require that `path` is a directory (not a symlink to one), owned by
/// `uid`, and not writable by group or others.
///
/// # Errors
/// `PermissionDenied` naming what is wrong, or the `lstat` error (`NotFound`
/// for a missing directory).
pub fn check_private_dir(path: &Path, uid: u32) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(untrusted(path, "is a symbolic link"));
    }
    if !meta.is_dir() {
        return Err(untrusted(path, "is not a directory"));
    }
    check_owner(path, &meta, uid, false)
}

/// Create `path` (and any missing parent) owner-only if it is missing, then
/// [`check_private_dir`] it.
///
/// # Errors
/// As [`check_private_dir`], or the creation's error.
pub fn ensure_private_dir(path: &Path, uid: u32) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(path)?;
            if let Some(parent) = path.parent() {
                // A new name in the parent: make it durable. A parent this
                // program cannot open (`/`) is not worth failing for.
                let _ = sync_dir(parent);
            }
        }
        Err(e) => return Err(e),
        Ok(_) => {}
    }
    check_private_dir(path, uid)
}

/// Require that `path` (symlinks followed) is a directory owned by `uid`.
/// Its mode is not judged: this is for the Desktop, which macOS sets up.
///
/// # Errors
/// `PermissionDenied` naming what is wrong, or the `stat` error.
pub fn check_owned_dir(path: &Path, uid: u32) -> io::Result<()> {
    let meta = fs::metadata(path)?;
    if !meta.is_dir() {
        return Err(untrusted(path, "is not a directory"));
    }
    check_owner(path, &meta, uid, true)
}

/// Open `path` for reading without following a symlink at its last
/// component, and require (on the open descriptor) a regular file of at most
/// `max` bytes.
///
/// # Errors
/// `NotFound` if nothing is there; `PermissionDenied` for a symlink or a
/// file that is not regular; `InvalidData` for one over `max`; else the
/// system's error.
pub fn open_regular_nofollow(path: &Path, max: u64) -> io::Result<File> {
    let fd = match rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
        Mode::empty(),
    ) {
        Ok(fd) => fd,
        Err(Errno::LOOP) => return Err(untrusted(path, "is a symbolic link")),
        Err(e) => return Err(e.into()),
    };
    let file = File::from(fd);
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(untrusted(path, "is not a regular file"));
    }
    if meta.len() > max {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{}: {} bytes, more than the {max} allowed",
                path.display(),
                meta.len()
            ),
        ));
    }
    Ok(file)
}

/// [`open_regular_nofollow`] and read the whole file (at most `max` bytes,
/// whatever the file grows to meanwhile).
///
/// # Errors
/// As [`open_regular_nofollow`], or the read's error.
pub fn read_regular_nofollow(path: &Path, max: u64) -> io::Result<Vec<u8>> {
    let file = open_regular_nofollow(path, max)?;
    let mut bytes = Vec::new();
    file.take(max.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: more than the {max} bytes allowed", path.display()),
        ));
    }
    Ok(bytes)
}

/// Flush a directory, so that the names created, renamed or removed in it
/// survive a power loss.
///
/// # Errors
/// The open's or the flush's error.
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    let fd = rustix::fs::open(
        dir,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    rustix::fs::fsync(&fd)?;
    Ok(())
}

/// SHA-256 and length of everything `reader` yields.
///
/// # Errors
/// The read's error.
pub fn sha256_of(mut reader: impl Read) -> io::Result<(Sha256, u64)> {
    let mut context = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0_u8; 256 * 1024];
    let mut total = 0_u64;
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        context.update(&buf[..n]);
        total += n as u64;
    }
    let mut out = [0_u8; 32];
    out.copy_from_slice(context.finish().as_ref());
    Ok((out, total))
}

/// Whether the regular file at `path` (not followed if a symlink) has exactly
/// this length and SHA-256. `Ok(false)` for a file that differs, a symlink or
/// anything that is not a regular file; `NotFound` if nothing is there.
///
/// # Errors
/// `NotFound`, or a read error.
pub fn file_matches(path: &Path, sha256: &Sha256, len: u64) -> io::Result<bool> {
    let file = match open_regular_nofollow(path, len) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(e),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::PermissionDenied | io::ErrorKind::InvalidData
            ) =>
        {
            return Ok(false);
        }
        Err(e) => return Err(e),
    };
    if file.metadata()?.len() != len {
        return Ok(false);
    }
    let (digest, read) = sha256_of(file)?;
    Ok(read == len && &digest == sha256)
}

/// How many differently named files [`Staging::create_beside`] tries before
/// giving up (a collision needs the same process, nanosecond and counter).
const STAGING_ATTEMPTS: u32 = 100;

/// How many numbered names [`Staging::publish_numbered`] tries.
pub const MAX_NUMBERED: u32 = 10_000;

/// The longest part of the destination's name copied into a staging name, so
/// that the staging name stays inside the filesystem's name limit.
const NAME_PART: usize = 64;

/// Why a file could not be published.
#[derive(Debug)]
pub enum PublishError {
    /// The destination exists; nothing was changed.
    Exists(PathBuf),
    /// The call failed for another reason.
    Io {
        /// The destination.
        path: PathBuf,
        /// What failed.
        source: io::Error,
    },
    /// [`Staging::publish_numbered`] found [`MAX_NUMBERED`] names taken.
    NoFreeName(PathBuf),
    /// The caller's record of the name about to be taken failed; nothing was
    /// published.
    Intent {
        /// The name that was about to be taken.
        path: PathBuf,
        /// What failed.
        source: io::Error,
    },
    /// The file is published at `path`, but its directory could not be
    /// flushed: the new name may not survive a power loss yet.
    NotDurable {
        /// Where the file is published.
        path: PathBuf,
        /// What failed.
        source: io::Error,
    },
}

impl fmt::Display for PublishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exists(path) => write!(f, "{}: already exists", path.display()),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Intent { path, source } => write!(
                f,
                "{}: cannot record the name before publishing ({source})",
                path.display()
            ),
            Self::NotDurable { path, source } => write!(
                f,
                "{}: published, but its folder could not be flushed to disk ({source})",
                path.display()
            ),
            Self::NoFreeName(path) => write!(
                f,
                "{}: no free name among {MAX_NUMBERED} numbered alternatives",
                path.display()
            ),
        }
    }
}

impl std::error::Error for PublishError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. }
            | Self::Intent { source, .. }
            | Self::NotDurable { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// A new file next to its future destination, removed on drop unless
/// published. See the module docs.
#[derive(Debug)]
pub struct Staging {
    path: PathBuf,
    file: File,
    published: bool,
}

/// A name part that cannot collide in one process.
fn unique_suffix() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!(
        "{}-{nanos:x}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

/// The directory a destination lives in (`.` for a bare file name).
fn directory_of(dest: &Path) -> &Path {
    match dest.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

impl Staging {
    /// Create the staging file for `dest`: a new owner-only file in `dest`'s
    /// directory.
    ///
    /// # Errors
    /// Any error from creating the file (a missing or unwritable directory,
    /// for example). An existing file is never reused.
    pub fn create_beside(dest: &Path) -> io::Result<Self> {
        let directory = directory_of(dest);
        let name = dest
            .file_name()
            .map(|n| {
                n.to_string_lossy()
                    .chars()
                    .take(NAME_PART)
                    .collect::<String>()
            })
            .unwrap_or_default();
        let mut last = io::Error::from(io::ErrorKind::AlreadyExists);
        for _ in 0..STAGING_ATTEMPTS {
            let path = directory.join(format!(".{name}.{}.part", unique_suffix()));
            // Readable too: the staged bytes are hashed for the publish
            // intent through this same descriptor.
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => {
                    return Ok(Self {
                        path,
                        file,
                        published: false,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = e,
                Err(e) => return Err(e),
            }
        }
        Err(last)
    }

    /// The open staging file, for writing.
    pub fn file(&mut self) -> &mut File {
        &mut self.file
    }

    /// The open staging file, for setting its attributes and times.
    #[must_use]
    pub fn file_ref(&self) -> &File {
        &self.file
    }

    /// Where the staging file is.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The SHA-256 and length of the staged bytes, read back through the
    /// staging file's own descriptor after they are flushed to disk.
    ///
    /// # Errors
    /// The flush's, seek's or read's error.
    pub fn digest(&mut self) -> io::Result<(Sha256, u64)> {
        self.file.sync_all()?;
        self.file.seek(SeekFrom::Start(0))?;
        let digest = sha256_of(&mut self.file);
        self.file.seek(SeekFrom::End(0))?;
        digest
    }

    /// Make the file visible at `dest`, atomically, if and only if `dest`
    /// does not exist. The staged bytes are flushed to disk first, and the
    /// directory after the rename.
    ///
    /// # Errors
    /// [`PublishError::Exists`] if `dest` exists (the staged file is removed
    /// when `self` is dropped, as for any failure),
    /// [`PublishError::NotDurable`] if the file is published but its
    /// directory could not be flushed, [`PublishError::Io`] otherwise.
    pub fn publish(mut self, dest: &Path) -> Result<(), PublishError> {
        self.sync(dest)?;
        self.rename_to(dest)?;
        sync_published(dest)
    }

    /// [`publish`](Self::publish), but where `dest` exists use `name-1.ext`,
    /// then `name-2.ext`, and so on (a name that exists, a `-1` included, is
    /// skipped); returns the path that was taken. Each attempt is atomic, so
    /// two programs racing for a name get different ones.
    ///
    /// # Errors
    /// [`PublishError::NoFreeName`] after [`MAX_NUMBERED`] names,
    /// [`PublishError::NotDurable`], or [`PublishError::Io`].
    pub fn publish_numbered(self, dest: &Path) -> Result<PathBuf, PublishError> {
        self.publish_numbered_with(dest, &mut |_| Ok(()))
    }

    /// [`publish_numbered`](Self::publish_numbered), calling `before` with
    /// each name just before the rename that would take it (a name that is
    /// already taken is skipped without a call). The caller records the name
    /// there (the spool's publish intent); if `before` fails, nothing is
    /// published.
    ///
    /// # Errors
    /// [`PublishError::Intent`] if `before` fails, else as
    /// [`publish_numbered`](Self::publish_numbered). After
    /// [`PublishError::NotDurable`] the file *is* published at the path the
    /// error names.
    pub fn publish_numbered_with(
        self,
        dest: &Path,
        before: &mut dyn FnMut(&Path) -> io::Result<()>,
    ) -> Result<PathBuf, PublishError> {
        self.publish_candidates_with(
            &mut |n| {
                if n == 0 {
                    dest.to_path_buf()
                } else {
                    numbered(dest, n)
                }
            },
            before,
        )
    }

    /// As [`publish_numbered_with`](Self::publish_numbered_with), but the
    /// name of try `n` (0 for the first, then 1, 2, ... up to
    /// [`MAX_NUMBERED`]) is `candidate(n)`: for a name that must give up
    /// some of its words to make room for its number
    /// ([`crate::scan::name::file_name`]).
    ///
    /// # Errors
    /// As [`publish_numbered_with`](Self::publish_numbered_with), with
    /// [`PublishError::NoFreeName`] naming `candidate(0)`.
    pub fn publish_candidates_with(
        mut self,
        candidate: &mut dyn FnMut(u32) -> PathBuf,
        before: &mut dyn FnMut(&Path) -> io::Result<()>,
    ) -> Result<PathBuf, PublishError> {
        let dest = candidate(0);
        self.sync(&dest)?;
        for n in 0..MAX_NUMBERED {
            let candidate = if n == 0 { dest.clone() } else { candidate(n) };
            match fs::symlink_metadata(&candidate) {
                Ok(_) => continue,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(source) => {
                    return Err(PublishError::Io {
                        path: candidate,
                        source,
                    });
                }
            }
            before(&candidate)
                .and_then(|()| fault::hit(fault::Point::IntentRecorded))
                .map_err(|source| PublishError::Intent {
                    path: candidate.clone(),
                    source,
                })?;
            match self.rename_to(&candidate) {
                Ok(()) => {
                    sync_published(&candidate)?;
                    return Ok(candidate);
                }
                // Taken between the look and the rename: the next name.
                Err(PublishError::Exists(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Err(PublishError::NoFreeName(dest))
    }

    fn sync(&self, dest: &Path) -> Result<(), PublishError> {
        self.file.sync_all().map_err(|source| PublishError::Io {
            path: dest.to_path_buf(),
            source,
        })
    }

    fn rename_to(&mut self, dest: &Path) -> Result<(), PublishError> {
        match rename_no_replace(&self.path, dest) {
            Ok(()) => {
                self.published = true;
                Ok(())
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                Err(PublishError::Exists(dest.to_path_buf()))
            }
            Err(source) => Err(PublishError::Io {
                path: dest.to_path_buf(),
                source,
            }),
        }
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        // A crash leaves the staging file; so does a simulated one.
        if !self.published && !fault::crashed() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// After the rename that published `path`: flush its directory.
fn sync_published(path: &Path) -> Result<(), PublishError> {
    fault::hit(fault::Point::PdfPublished)
        .and_then(|()| fault::hit(fault::Point::SyncOutDir))
        .and_then(|()| sync_dir(directory_of(path)))
        .map_err(|source| PublishError::NotDurable {
            path: path.to_path_buf(),
            source,
        })
}

/// `name-n.ext` for `name.ext`, inserting before the last extension.
fn numbered(dest: &Path, n: u32) -> PathBuf {
    let mut name = dest.file_stem().map(OsString::from).unwrap_or_default();
    name.push(format!("-{n}"));
    if let Some(extension) = dest.extension() {
        name.push(".");
        name.push(extension);
    }
    dest.with_file_name(name)
}

/// Rename `from` to `to` unless `to` exists, atomically: the kernel's
/// exclusive rename, or a hard link where the filesystem has none.
///
/// In the hard-link fallback the link is the publication: once it exists,
/// the call succeeds, and a failure to remove the old name afterwards is
/// left behind as cleanup (a leftover staging or `.part` name), not reported
/// as a failure.
///
/// # Errors
/// [`io::ErrorKind::AlreadyExists`] if `to` exists (also a dangling
/// symlink); any other failure as the system reports it.
pub fn rename_no_replace(from: &Path, to: &Path) -> io::Result<()> {
    rename_no_replace_with(from, to, |from, to| {
        renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE).map_err(Into::into)
    })
}

/// [`rename_no_replace`] with the exclusive rename supplied, so the fallback
/// can be tested on a filesystem that has the real one.
fn rename_no_replace_with(
    from: &Path,
    to: &Path,
    rename: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    match rename(from, to) {
        Ok(()) => Ok(()),
        Err(e)
            if matches!(
                e.raw_os_error().map(Errno::from_raw_os_error),
                Some(Errno::NOTSUP | Errno::INVAL | Errno::NOSYS)
            ) =>
        {
            fs::hard_link(from, to)?;
            // Published: the old name is only cleanup now.
            let _ = fs::remove_file(from);
            Ok(())
        }
        Err(e) => Err(e),
    }
}

/// Create `path` as a new file, owner-only (mode 0600), failing if anything
/// is at that name, a symlink included.
///
/// # Errors
/// [`io::ErrorKind::AlreadyExists`] if the name is taken, else the system's
/// error.
pub fn create_private_file(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

/// Create `path` as a new owner-only (mode 0700) directory. A directory that
/// already exists is accepted only if it is empty and not a symlink (its mode
/// is then set to 0700); anything else, a non-empty directory included, is an
/// error, so no stale file of an earlier run is ever mixed in.
///
/// # Errors
/// [`io::ErrorKind::AlreadyExists`] for a file, a symlink or a directory with
/// content at `path`, else the system's error.
pub fn create_fresh_private_dir(path: &Path) -> io::Result<()> {
    match fs::DirBuilder::new().mode(0o700).create(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            let meta = fs::symlink_metadata(path)?;
            if !meta.is_dir() || fs::read_dir(path)?.next().is_some() {
                return Err(e);
            }
            fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        }
        Err(e) => Err(e),
    }
}

/// Whether `path` could be used as a fresh dump directory
/// ([`create_fresh_private_dir`]) right now: it does not exist, or it is an
/// empty directory.
#[must_use]
pub fn is_fresh_dir_candidate(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Err(e) => e.kind() == io::ErrorKind::NotFound,
        Ok(meta) => {
            meta.is_dir() && fs::read_dir(path).is_ok_and(|mut entries| entries.next().is_none())
        }
    }
}

#[cfg(test)]
mod tests;
