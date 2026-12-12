//! The daemon's log file, kept to a bounded size.
//!
//! Under launchd the daemon's standard output and error are the log file
//! (`~/Library/Logs/scand/scand.log`, opened by launchd for appending), and
//! the agent passes the same path as `--log-file`. After each line the
//! daemon looks at the file's size: past [`MAX_LOG_BYTES`] it renames the
//! file to `scand.log.1` (replacing an older one), opens a new
//! `scand.log` (mode 0600, never through a symbolic link) and makes it its
//! standard output and error. So the log takes at most about twice
//! [`MAX_LOG_BYTES`], and no line is lost: a line is written whole before
//! the file is renamed. The job worker and the engine servers write to the
//! daemon's standard error too; a worker that was already running keeps
//! writing to the renamed file until it ends, and the next one writes to
//! the new file.
//!
//! The file is rotated only if the daemon's standard error *is* that file
//! (the same device and inode): a daemon run in a terminal with
//! `--log-file` naming some other file never touches it.

use std::fs::{self, OpenOptions};
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// The size past which the log is rotated: 10 MiB, about a hundred
/// thousand lines.
pub const MAX_LOG_BYTES: u64 = 10 << 20;

/// What the rotated file's name adds to the log's.
pub const OLD_SUFFIX: &str = ".1";

/// The rotated log's path.
#[must_use]
pub fn old_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(OLD_SUFFIX);
    PathBuf::from(name)
}

/// If `current` is the file at `path` and holds more than `max` bytes,
/// rename it to [`old_path`] and return a new, empty file at `path`, open
/// for appending, for the caller to write to instead. `None`: nothing to do.
///
/// # Errors
/// The file could not be looked at, renamed or created (the caller keeps
/// writing where it was).
pub fn rotate_if_full(current: impl AsFd, path: &Path, max: u64) -> io::Result<Option<OwnedFd>> {
    let open = rustix::fs::fstat(&current)?;
    let Ok(named) = fs::symlink_metadata(path) else {
        return Ok(None);
    };
    let size = u64::try_from(open.st_size).unwrap_or(0);
    if !named.file_type().is_file()
        || named.dev() != u64::try_from(open.st_dev).unwrap_or(u64::MAX)
        || named.ino() != open.st_ino
        || size <= max
    {
        return Ok(None);
    }
    fs::rename(path, old_path(path))?;
    let file = OpenOptions::new()
        .append(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits().cast_signed())
        .open(path)?;
    Ok(Some(OwnedFd::from(file)))
}

/// Rotate the daemon's own log: as [`rotate_if_full`] with its standard
/// error, and the new file made its standard output and error.
///
/// # Errors
/// As [`rotate_if_full`], or the new file could not be put in place of
/// standard output and error.
pub fn rotate_own(path: &Path, max: u64) -> io::Result<bool> {
    let Some(fresh) = rotate_if_full(io::stderr(), path, max)? else {
        return Ok(false);
    };
    rustix::stdio::dup2_stdout(&fresh)?;
    rustix::stdio::dup2_stderr(&fresh)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;

    use super::*;
    use crate::testdir::Scratch;

    #[test]
    fn a_full_log_is_renamed_and_a_new_one_begins() {
        let scratch = Scratch::new("logfile");
        let path = scratch.path("scand.log");
        let mut file = File::options()
            .append(true)
            .create(true)
            .open(&path)
            .unwrap();
        file.write_all(b"line one\nline two\n").unwrap();
        // Not full yet.
        assert!(rotate_if_full(&file, &path, 100).unwrap().is_none());
        assert!(!old_path(&path).exists());
        let fresh = rotate_if_full(&file, &path, 10).unwrap().expect("rotated");
        assert_eq!(
            fs::read_to_string(old_path(&path)).unwrap(),
            "line one\nline two\n"
        );
        let mut fresh = File::from(fresh);
        fresh.write_all(b"line three\n").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "line three\n");
        let mode = fs::metadata(&path).unwrap().mode() & 0o777;
        assert_eq!(mode, 0o600);
        // The next rotation replaces the old file.
        fresh.write_all(&[b'x'; 20]).unwrap();
        assert!(rotate_if_full(&fresh, &path, 10).unwrap().is_some());
        assert!(
            fs::read_to_string(old_path(&path))
                .unwrap()
                .starts_with("line three")
        );
    }

    #[test]
    fn a_log_that_is_not_the_open_file_is_never_touched() {
        let scratch = Scratch::new("logfile");
        let path = scratch.path("scand.log");
        fs::write(&path, vec![b'x'; 100]).unwrap();
        let other = scratch.path("other.log");
        let mut file = File::create(&other).unwrap();
        file.write_all(&[b'y'; 100]).unwrap();
        assert!(rotate_if_full(&file, &path, 10).unwrap().is_none());
        assert!(!old_path(&path).exists());
        // Nor one that is a symbolic link to the open file.
        let link = scratch.path("link.log");
        std::os::unix::fs::symlink(&other, &link).unwrap();
        assert!(rotate_if_full(&file, &link, 10).unwrap().is_none());
        // Nor a path that does not exist.
        assert!(
            rotate_if_full(&file, &scratch.path("missing.log"), 10)
                .unwrap()
                .is_none()
        );
    }
}
