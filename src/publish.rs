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
//! 3. **Collisions, for the daemon.** [`Staging::publish_numbered`] is the
//!    same publish but, when the destination exists, tries `name (2).pdf`,
//!    `name (3).pdf`, and so on, each attempt atomic, and returns the path it
//!    took. The command line never does this; it fails instead.
//!
//! [`create_fresh_private_dir`] and [`create_private_file`] are the same
//! idea for the diagnostic dump directory: a new owner-only directory, and
//! files created exclusively inside it.

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rustix::fs::{CWD, RenameFlags, renameat_with};
use rustix::io::Errno;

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
}

impl fmt::Display for PublishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exists(path) => write!(f, "{}: already exists", path.display()),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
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
            Self::Io { source, .. } => Some(source),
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
            match create_private_file(&path) {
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

    /// Where the staging file is.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Make the file visible at `dest`, atomically, if and only if `dest`
    /// does not exist. The staged bytes are flushed to disk first.
    ///
    /// # Errors
    /// [`PublishError::Exists`] if `dest` exists (the staged file is removed
    /// when `self` is dropped, as for any failure), [`PublishError::Io`]
    /// otherwise.
    pub fn publish(mut self, dest: &Path) -> Result<(), PublishError> {
        self.sync(dest)?;
        self.rename_to(dest)
    }

    /// [`publish`](Self::publish), but where `dest` exists use `name (2).ext`,
    /// then `name (3).ext`, and so on; returns the path that was taken. Each
    /// attempt is atomic, so two programs racing for a name get different
    /// ones.
    ///
    /// # Errors
    /// [`PublishError::NoFreeName`] after [`MAX_NUMBERED`] names, or
    /// [`PublishError::Io`].
    pub fn publish_numbered(mut self, dest: &Path) -> Result<PathBuf, PublishError> {
        self.sync(dest)?;
        let mut candidate = dest.to_path_buf();
        for n in 1..=MAX_NUMBERED {
            if n > 1 {
                candidate = numbered(dest, n);
            }
            match self.rename_to(&candidate) {
                Ok(()) => return Ok(candidate),
                Err(PublishError::Exists(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Err(PublishError::NoFreeName(dest.to_path_buf()))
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
        if !self.published {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// `name (n).ext` for `name.ext`, inserting before the last extension.
fn numbered(dest: &Path, n: u32) -> PathBuf {
    let mut name = dest.file_stem().map(OsString::from).unwrap_or_default();
    name.push(format!(" ({n})"));
    if let Some(extension) = dest.extension() {
        name.push(".");
        name.push(extension);
    }
    dest.with_file_name(name)
}

/// Rename `from` to `to` unless `to` exists, atomically: the kernel's
/// exclusive rename, or a hard link where the filesystem has none.
///
/// # Errors
/// [`io::ErrorKind::AlreadyExists`] if `to` exists (also a dangling
/// symlink); any other failure as the system reports it.
pub fn rename_no_replace(from: &Path, to: &Path) -> io::Result<()> {
    match renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE) {
        Ok(()) => Ok(()),
        Err(Errno::NOTSUP | Errno::INVAL | Errno::NOSYS) => {
            fs::hard_link(from, to)?;
            fs::remove_file(from)
        }
        Err(e) => Err(e.into()),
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
