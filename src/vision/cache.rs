//! Where macOS keeps this program's compiled Vision text model, and its safe
//! removal.
//!
//! macOS compiles Vision's text-recognition model once per executable name
//! into `~/Library/Caches/<executable name>/com.apple.e5rt.e5bundlecache` and
//! reuses it until it is removed. [`remove_model_cache`] deletes exactly that
//! one directory for one executable name and nothing else:
//!
//! - the name must be one plain path component (not empty, `.`, `..`, and
//!   without `/` or NUL);
//! - from the home directory down, every directory (`Library`, `Caches`, the
//!   executable's directory, the model cache) is opened one component at a
//!   time without following symlinks: if any of them is a symlink, or not a
//!   directory, nothing is removed and the reason is an error;
//! - the model cache directory is renamed aside inside the executable's
//!   directory (to a new name, [`ASIDE_PREFIX`] with the process id and a time
//!   stamp, never over an existing one), so a compile that starts meanwhile
//!   writes a new, whole directory; the renamed directory must be the very
//!   one that was found (same device and inode number), else it is left
//!   alone;
//! - it is then removed entry by entry through directory handles, never
//!   through paths: a symlink inside is removed as a link and its target is
//!   never touched, and a directory on another file system (a mount point
//!   inside the cache) stops the removal;
//! - no other entry is removed: not a sibling, and not a renamed-aside
//!   directory left by an interrupted earlier removal (`scand doctor` lists
//!   those).
//!
//! [`open_in_exe_dir`] opens the self-check's lock file by the same walk.
//!
//! The boundary: this protects against symlinks, wrong names and mounts. It
//! does not defend against another program of the same user renaming
//! entries inside the cache while it is being removed (such a program could
//! write anything in the user's files anyway).

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::File;
use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rustix::fs::{
    AtFlags, Dir, FileType, Mode, OFlags, RenameFlags, fstat, mkdirat, openat, renameat_with,
    statat, unlinkat,
};

/// The directory macOS compiles Vision's models into, inside
/// `~/Library/Caches/<executable name>`.
pub const MODEL_CACHE_DIR: &str = "com.apple.e5rt.e5bundlecache";

/// Name prefix of a model cache directory renamed aside for removal.
pub const ASIDE_PREFIX: &str = "com.apple.e5rt.e5bundlecache.scand-removing-";

/// Deepest directory nesting removed (the cache is about 6 levels deep).
const MAX_DEPTH: usize = 32;

/// `~/Library/Caches` of the user whose home is `home`.
#[must_use]
pub fn caches_root(home: &Path) -> PathBuf {
    home.join("Library").join("Caches")
}

/// The model cache directory of executable `name` under `caches`.
#[must_use]
pub fn model_cache_path(caches: &Path, name: &OsStr) -> PathBuf {
    caches.join(name).join(MODEL_CACHE_DIR)
}

/// Why nothing (or not everything) was removed.
#[derive(Debug)]
pub enum CacheError {
    /// The executable name is not one plain path component.
    BadName(OsString),
    /// A path that must be a real directory is a symlink.
    Symlink(PathBuf),
    /// A path that must be a directory is something else.
    NotADirectory(PathBuf),
    /// The directory renamed aside is not the one that was found, or a
    /// directory inside the cache is on another file system: left alone.
    Moved(PathBuf),
    /// A system call failed.
    Io(PathBuf, io::Error),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadName(name) => write!(
                f,
                "\"{}\" is not a plain executable name",
                name.to_string_lossy().escape_debug()
            ),
            Self::Symlink(p) => write!(f, "{} is a symlink; not following it", p.display()),
            Self::NotADirectory(p) => write!(f, "{} is not a directory", p.display()),
            Self::Moved(p) => write!(
                f,
                "{} changed while it was being removed (or holds another file system); left \
                 alone",
                p.display()
            ),
            Self::Io(p, e) => write!(f, "{}: {e}", p.display()),
        }
    }
}

impl std::error::Error for CacheError {}

/// What [`remove_model_cache`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Removal {
    /// There was no model cache directory (nor an executable directory).
    Absent,
    /// The directory was removed; `entries` files, links and directories in
    /// it (the directory itself included).
    Removed { entries: usize },
}

/// `true` if `name` is one plain path component.
fn plain_name(name: &OsStr) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 255
        && bytes != b"."
        && bytes != b".."
        && !bytes.contains(&b'/')
        && !bytes.contains(&0)
}

/// Open directory `name` in `dir` without following a symlink.
fn open_dir(
    dir: BorrowedFd<'_>,
    name: &OsStr,
    shown: &Path,
) -> Result<Option<OwnedFd>, CacheError> {
    match openat(
        dir,
        name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(fd) => Ok(Some(fd)),
        Err(rustix::io::Errno::NOENT) => Ok(None),
        // macOS answers a symlink with ENOTDIR (O_DIRECTORY is checked
        // first), others with ELOOP: look at what it is.
        Err(rustix::io::Errno::LOOP | rustix::io::Errno::NOTDIR) => {
            if kind(dir, name, shown)? == Some(FileType::Symlink) {
                Err(CacheError::Symlink(shown.to_path_buf()))
            } else {
                Err(CacheError::NotADirectory(shown.to_path_buf()))
            }
        }
        Err(e) => Err(CacheError::Io(shown.to_path_buf(), e.into())),
    }
}

/// The type of `name` in `dir`, not following a symlink; `None` if absent.
fn kind(dir: impl AsFd, name: &OsStr, shown: &Path) -> Result<Option<FileType>, CacheError> {
    match statat(dir, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(st) => Ok(Some(FileType::from_raw_mode(st.st_mode))),
        Err(rustix::io::Errno::NOENT) => Ok(None),
        Err(e) => Err(CacheError::Io(shown.to_path_buf(), e.into())),
    }
}

/// Device and inode number of an open file.
fn identity(fd: &OwnedFd, shown: &Path) -> Result<(u64, u64), CacheError> {
    let st = fstat(fd).map_err(|e| CacheError::Io(shown.to_path_buf(), e.into()))?;
    #[allow(clippy::cast_sign_loss, clippy::unnecessary_cast)]
    Ok((st.st_dev as u64, st.st_ino as u64))
}

/// Remove the model cache directory of executable `name` under
/// `~/Library/Caches` of `home` (see the module docs for exactly what is and
/// is not touched).
///
/// # Errors
///
/// [`CacheError`] when the name is not plain, a directory on the way is a
/// symlink or not a directory, the directory changed while it was being
/// removed, or a removal fails part way (what was removed stays removed).
pub fn remove_model_cache(home: &Path, name: &OsStr) -> Result<Removal, CacheError> {
    if !plain_name(name) {
        return Err(CacheError::BadName(name.to_os_string()));
    }
    // The home directory is taken as given; below it nothing is followed.
    let Some(home_fd) = open_home(home)? else {
        return Ok(Removal::Absent);
    };
    let library_path = home.join("Library");
    let Some(library) = open_dir(home_fd.as_fd(), OsStr::new("Library"), &library_path)? else {
        return Ok(Removal::Absent);
    };
    let caches = caches_root(home);
    let Some(root) = open_dir(library.as_fd(), OsStr::new("Caches"), &caches)? else {
        return Ok(Removal::Absent);
    };
    let exe_path = caches.join(name);
    let Some(exe) = open_dir(root.as_fd(), name, &exe_path)? else {
        return Ok(Removal::Absent);
    };
    let target = OsStr::new(MODEL_CACHE_DIR);
    let shown = exe_path.join(target);
    // Opening it (not following a link) pins down which directory it is.
    let Some(found) = open_dir(exe.as_fd(), target, &shown)? else {
        return Ok(Removal::Absent);
    };
    let found_id = identity(&found, &shown)?;
    drop(found);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let aside = OsString::from(format!("{ASIDE_PREFIX}{}-{stamp}", std::process::id()));
    let aside_path = exe_path.join(&aside);
    renameat_with(&exe, target, &exe, &aside, RenameFlags::NOREPLACE)
        .map_err(|e| CacheError::Io(shown.clone(), e.into()))?;
    // What was renamed must be what was found; otherwise leave it (under
    // its aside name) for the owner to look at.
    let Some(moved) = open_dir(exe.as_fd(), &aside, &aside_path)? else {
        return Err(CacheError::Moved(aside_path));
    };
    if identity(&moved, &aside_path)? != found_id {
        return Err(CacheError::Moved(aside_path));
    }
    let entries = remove_contents(&moved, found_id.0, &aside_path, 0)?;
    unlinkat(&exe, &aside, AtFlags::REMOVEDIR)
        .map_err(|e| CacheError::Io(aside_path.clone(), e.into()))?;
    Ok(Removal::Removed {
        entries: entries + 1,
    })
}

/// The home directory, opened as given (it may itself be reached through a
/// link, as `/var` is on macOS); `None` if it does not exist.
fn open_home(home: &Path) -> Result<Option<OwnedFd>, CacheError> {
    match rustix::fs::open(
        home,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(fd) => Ok(Some(fd)),
        Err(rustix::io::Errno::NOENT) => Ok(None),
        Err(e) => Err(CacheError::Io(home.to_path_buf(), e.into())),
    }
}

/// Open directory `name` in `dir` without following a symlink, creating it
/// (mode 0700) if it is absent.
fn open_or_create_dir(
    dir: BorrowedFd<'_>,
    name: &OsStr,
    shown: &Path,
) -> Result<OwnedFd, CacheError> {
    if let Some(fd) = open_dir(dir, name, shown)? {
        return Ok(fd);
    }
    match mkdirat(dir, name, Mode::from_raw_mode(0o700)) {
        Ok(()) | Err(rustix::io::Errno::EXIST) => {}
        Err(e) => return Err(CacheError::Io(shown.to_path_buf(), e.into())),
    }
    open_dir(dir, name, shown)?
        .ok_or_else(|| CacheError::Io(shown.to_path_buf(), io::ErrorKind::NotFound.into()))
}

/// Open (creating it, and the directories down to it, if needed) the file
/// `file` in `~/Library/Caches/<name>/` of `home`, for reading and writing:
/// the same walk as [`remove_model_cache`], one component at a time without
/// following a symlink, the file itself included.
///
/// # Errors
///
/// [`CacheError`] as for [`remove_model_cache`].
pub fn open_in_exe_dir(home: &Path, name: &OsStr, file: &OsStr) -> Result<File, CacheError> {
    if !plain_name(name) {
        return Err(CacheError::BadName(name.to_os_string()));
    }
    if !plain_name(file) {
        return Err(CacheError::BadName(file.to_os_string()));
    }
    let home_fd = open_home(home)?
        .ok_or_else(|| CacheError::Io(home.to_path_buf(), io::ErrorKind::NotFound.into()))?;
    let library_path = home.join("Library");
    let library = open_or_create_dir(home_fd.as_fd(), OsStr::new("Library"), &library_path)?;
    let caches = caches_root(home);
    let root = open_or_create_dir(library.as_fd(), OsStr::new("Caches"), &caches)?;
    let exe_path = caches.join(name);
    let exe = open_or_create_dir(root.as_fd(), name, &exe_path)?;
    let shown = exe_path.join(file);
    match openat(
        &exe,
        file,
        OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o600),
    ) {
        Ok(fd) => Ok(File::from(fd)),
        Err(rustix::io::Errno::LOOP) => Err(CacheError::Symlink(shown)),
        Err(e) => Err(CacheError::Io(shown, e.into())),
    }
}

/// Names of the cache directories renamed aside under the executable
/// directory `exe` and not removed (an interrupted earlier removal).
#[must_use]
pub fn aside_leftovers(exe: &Path) -> Vec<String> {
    let Ok(read) = std::fs::read_dir(exe) else {
        return Vec::new();
    };
    let mut names: Vec<String> = read
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(ASIDE_PREFIX))
        .collect();
    names.sort();
    names
}

/// The entry names of an open directory, without `.` and `..`.
fn read_dir(dir: &OwnedFd, shown: &Path) -> Result<Vec<OsString>, CacheError> {
    let io_err = |e: rustix::io::Errno| CacheError::Io(shown.to_path_buf(), e.into());
    let mut reader = Dir::read_from(dir).map_err(io_err)?;
    let mut names = Vec::new();
    while let Some(entry) = reader.read() {
        let entry = entry.map_err(io_err)?;
        let name = entry.file_name().to_bytes();
        if name != b"." && name != b".." {
            names.push(OsStr::from_bytes(name).to_os_string());
        }
    }
    Ok(names)
}

/// Remove everything in the open directory `dir` (on device `dev`), through
/// directory handles. Returns how many entries were removed.
fn remove_contents(
    dir: &OwnedFd,
    dev: u64,
    shown: &Path,
    depth: usize,
) -> Result<usize, CacheError> {
    let mut removed = 0;
    for name in read_dir(dir, shown)? {
        let path = shown.join(&name);
        let io_err = |e: rustix::io::Errno| CacheError::Io(path.clone(), e.into());
        match kind(dir, &name, &path)? {
            None => {}
            Some(FileType::Directory) => {
                if depth + 1 >= MAX_DEPTH {
                    return Err(CacheError::Io(path, io::Error::other("nested too deeply")));
                }
                let Some(child) = open_dir(dir.as_fd(), &name, &path)? else {
                    continue;
                };
                // Never cross into another file system (a mount point).
                if identity(&child, &path)?.0 != dev {
                    return Err(CacheError::Moved(path));
                }
                removed += remove_contents(&child, dev, &path, depth + 1)?;
                unlinkat(dir, &name, AtFlags::REMOVEDIR).map_err(io_err)?;
                removed += 1;
            }
            Some(_) => {
                unlinkat(dir, &name, AtFlags::empty()).map_err(io_err)?;
                removed += 1;
            }
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests;
