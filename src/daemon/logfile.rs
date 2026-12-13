//! The daemon's log file, kept to a bounded size.
//!
//! With `--log-file FILE` (the agent passes `~/Library/Logs/scand/scand.log`)
//! the daemon opens the file itself as it starts ([`open_own`]): its folder
//! is created owner only (0700) if missing and must be owned by this user
//! and not writable by others; the file is created mode 0600 if missing, is
//! never opened through a symbolic link, and must be a regular file of this
//! user's with one name (a mode wider than 0600 is narrowed). The file then
//! becomes the daemon's standard output and error.
//!
//! The daemon is the file's only writer. The job worker's standard error is
//! a pipe that the daemon reads line by line and writes to the file as its
//! own lines ([`super::process_jobs`]); the engine servers' output reaches
//! the log through the worker. After each line the daemon looks at the
//! file's size: past [`MAX_LOG_BYTES`] it creates the next file under a
//! temporary name first, then renames the file to `scand.log.1` (replacing an
//! older one) and the new one to `scand.log`, and makes the new one its
//! standard output and error ([`rotate_if_full`]). Each line is written whole
//! (one write, under the log's lock) before any rotation, so the two files
//! hold at most about twice [`MAX_LOG_BYTES`], and no line is lost or split.
//! If a step fails, nothing has moved (or the old file is put back) and the
//! daemon keeps writing where it was; the next line tries again.
//!
//! The file is rotated only if the daemon's standard error *is* that file
//! (the same device and inode).
//!
//! `scand status` shows the log's last lines with [`tail`]: a bounded read of
//! the file's end, never through a symbolic link, and only of a regular file.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use crate::publish::{check_private_dir, current_uid, ensure_private_dir};

/// The size past which the log is rotated: 10 MiB, about a hundred
/// thousand lines.
pub const MAX_LOG_BYTES: u64 = 10 << 20;

/// What the rotated file's name adds to the log's.
pub const OLD_SUFFIX: &str = ".1";

/// How much of the log's end `scand status` reads.
pub const TAIL_BYTES: u64 = 64 * 1024;

/// The rotated log's path.
#[must_use]
pub fn old_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(OLD_SUFFIX);
    PathBuf::from(name)
}

fn refused(path: &Path, why: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!("{}: {why}", path.display()),
    )
}

/// Open (or create) the log file at `path` for appending, with the checks of
/// the module documentation.
///
/// # Errors
/// The folder or the file fails the checks, or cannot be created.
pub fn open_log(path: &Path) -> io::Result<File> {
    let uid = current_uid();
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => ensure_private_dir(dir, uid)?,
        _ => check_private_dir(Path::new("."), uid)?,
    }
    let file = OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .custom_flags(
            (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK)
                .bits()
                .cast_signed(),
        )
        .open(path)
        .map_err(|e| {
            if e.raw_os_error() == Some(rustix::io::Errno::LOOP.raw_os_error()) {
                refused(path, "is a symbolic link")
            } else {
                e
            }
        })?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(refused(path, "is not a regular file"));
    }
    if meta.uid() != uid {
        return Err(refused(path, "is not owned by this user"));
    }
    if meta.nlink() != 1 {
        return Err(refused(path, "has another name (a hard link)"));
    }
    if meta.mode() & 0o077 != 0 {
        rustix::fs::fchmod(&file, rustix::fs::Mode::from_raw_mode(0o600))?;
    }
    Ok(file)
}

/// Open the log file at `path` ([`open_log`]) and make it this process's
/// standard output and error.
///
/// # Errors
/// As [`open_log`], or the file could not be put in place of standard output
/// and error.
pub fn open_own(path: &Path) -> io::Result<()> {
    let file = open_log(path)?;
    rustix::stdio::dup2_stdout(&file)?;
    rustix::stdio::dup2_stderr(&file)?;
    Ok(())
}

/// The temporary name the next log file is created under.
fn next_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    path.with_file_name(format!(".{name}.next-{}", std::process::id()))
}

/// If `current` is the file at `path` and holds more than `max` bytes,
/// rotate it (see the module documentation) and return the new file at
/// `path`, open for appending, for the caller to write to instead. `None`:
/// nothing to do.
///
/// # Errors
/// The file could not be looked at, or a step of the rotation failed; then
/// the file at `path` is still the one `current` writes to.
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
    // The new file first: if it cannot be made, nothing has moved.
    let next = next_path(path);
    let _ = fs::remove_file(&next);
    let file = OpenOptions::new()
        .append(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits().cast_signed())
        .open(&next)?;
    let old = old_path(path);
    if let Err(e) = fs::rename(path, &old) {
        let _ = fs::remove_file(&next);
        return Err(e);
    }
    if let Err(e) = fs::rename(&next, path) {
        // The old file back under its name: it is still the one written to.
        let _ = fs::rename(&old, path);
        let _ = fs::remove_file(&next);
        return Err(e);
    }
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

/// The last `lines` lines of the log at `path`, from its last `max` bytes at
/// most: opened without following a symbolic link, without blocking, and
/// only if it is a regular file. `None` if there is no file.
///
/// # Errors
/// The file is not a regular file (or is a symbolic link), or cannot be read.
pub fn tail(path: &Path, max: u64, lines: usize) -> io::Result<Option<Vec<String>>> {
    let mut file = match crate::publish::open_regular_nofollow(path, u64::MAX) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let size = file.metadata()?.len();
    let from = size.saturating_sub(max);
    file.seek(SeekFrom::Start(from))?;
    let mut bytes = Vec::new();
    file.take(max).read_to_end(&mut bytes)?;
    let text = String::from_utf8_lossy(&bytes);
    let mut all: Vec<&str> = text.lines().collect();
    if from > 0 && !all.is_empty() {
        // The first line read is cut.
        all.remove(0);
    }
    let start = all.len().saturating_sub(lines);
    Ok(Some(all[start..].iter().map(|l| (*l).to_owned()).collect()))
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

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
        // No temporary file is left.
        assert_eq!(
            scratch.names_in(&scratch.path("")),
            ["scand.log", "scand.log.1"]
        );
    }

    #[test]
    fn many_writers_through_the_log_lose_and_split_nothing_across_rotations() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use crate::daemon::Log;
        use crate::daemon::cli::WriterLog;

        /// The log file as the daemon's standard error: one descriptor that
        /// a rotation replaces.
        struct Shared(Arc<Mutex<File>>);
        impl Write for Shared {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().write(buf)
            }
            fn flush(&mut self) -> io::Result<()> {
                self.0.lock().unwrap().flush()
            }
        }

        const MAX: u64 = 4096;
        const THREADS: usize = 6;
        const LINES: usize = 300;
        let scratch = Scratch::new("logfile");
        let path = scratch.path("scand.log");
        let file = Arc::new(Mutex::new(
            File::options()
                .append(true)
                .create(true)
                .open(&path)
                .unwrap(),
        ));
        // What each rotation moved to the old file, before the next one
        // replaces it.
        let archived = Arc::new(Mutex::new(String::new()));
        let rotations = Arc::new(AtomicUsize::new(0));
        let rotate = {
            let (file, archived, rotations, path) = (
                Arc::clone(&file),
                Arc::clone(&archived),
                Arc::clone(&rotations),
                path.clone(),
            );
            Box::new(move || {
                let fresh = rotate_if_full(&*file.lock().unwrap(), &path, MAX)?;
                let Some(fd) = fresh else {
                    return Ok(false);
                };
                let old = fs::read_to_string(old_path(&path))?;
                assert!(old.len() as u64 <= MAX + 200, "{} bytes", old.len());
                archived.lock().unwrap().push_str(&old);
                *file.lock().unwrap() = File::from(fd);
                rotations.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            })
        };
        let log = Arc::new(WriterLog::new(Shared(Arc::clone(&file))).rotating_with(rotate));
        let writers: Vec<_> = (0..THREADS)
            .map(|t| {
                let log = Arc::clone(&log);
                std::thread::spawn(move || {
                    for n in 0..LINES {
                        let text = format!("t{t} n{n} {}", "x".repeat(40));
                        if n % 2 == 0 {
                            log.line(&text);
                        } else {
                            // The worker's lines, relayed as they are.
                            log.relay(&format!("2026-12-12T10:00:00-08:00 {text}"));
                        }
                    }
                })
            })
            .collect();
        for writer in writers {
            writer.join().unwrap();
        }
        assert!(rotations.load(Ordering::SeqCst) >= 2);
        let current = fs::read_to_string(&path).unwrap();
        assert!(current.len() as u64 <= MAX + 200);
        let all = format!("{}{current}", archived.lock().unwrap());
        let mut seen = HashSet::new();
        for line in all.lines() {
            // Each line whole: a stamp, its writer and number, its payload.
            let mut words = line.split(' ');
            let (_, who, n, payload) = (words.next(), words.next(), words.next(), words.next());
            assert_eq!(payload, Some("x".repeat(40).as_str()), "split: {line:?}");
            assert!(words.next().is_none(), "joined: {line:?}");
            assert!(
                seen.insert((who.unwrap().to_owned(), n.unwrap().to_owned())),
                "twice: {line}"
            );
        }
        assert_eq!(seen.len(), THREADS * LINES, "lines lost");
    }

    #[test]
    fn a_rotation_whose_new_file_cannot_be_made_moves_nothing_and_is_tried_again() {
        let scratch = Scratch::new("logfile");
        let dir = scratch.path("logs");
        fs::create_dir(&dir).unwrap();
        let path = dir.join("scand.log");
        let mut file = File::options()
            .append(true)
            .create(true)
            .open(&path)
            .unwrap();
        file.write_all(&[b'x'; 20]).unwrap();
        // The folder cannot take a new name.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o500)).unwrap();
        assert!(rotate_if_full(&file, &path, 10).is_err());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(!old_path(&path).exists(), "the log was not renamed");
        // Still the file written to, and the next line rotates it.
        file.write_all(b"y\n").unwrap();
        assert!(rotate_if_full(&file, &path, 10).unwrap().is_some());
        assert!(old_path(&path).exists());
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

    #[test]
    fn the_log_is_created_owner_only_and_a_link_or_a_fifo_is_refused() {
        let scratch = Scratch::new("logfile");
        let dir = scratch.path("Logs/scand");
        let path = dir.join("scand.log");
        drop(open_log(&path).unwrap());
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        assert_eq!(fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        // A wider mode is narrowed.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        drop(open_log(&path).unwrap());
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        // A hard link to another file.
        let other = scratch.path("other");
        fs::write(&other, "").unwrap();
        fs::remove_file(&path).unwrap();
        fs::hard_link(&other, &path).unwrap();
        assert!(open_log(&path).is_err());
        // A symbolic link.
        fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&other, &path).unwrap();
        let e = open_log(&path).unwrap_err();
        assert!(e.to_string().contains("symbolic link"), "{e}");
        // A FIFO: refused at once, never waited on.
        fs::remove_file(&path).unwrap();
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&path)
                .status()
                .unwrap()
                .success()
        );
        assert!(open_log(&path).is_err());
        assert!(tail(&path, TAIL_BYTES, 10).is_err());
    }

    #[test]
    fn the_tail_is_a_bounded_read_of_the_end() {
        let scratch = Scratch::new("logfile");
        let path = scratch.path("scand.log");
        assert!(tail(&path, TAIL_BYTES, 10).unwrap().is_none());
        let text = (0..1000).fold(String::new(), |mut text, n| {
            use std::fmt::Write as _;
            let _ = writeln!(text, "line {n}");
            text
        });
        fs::write(&path, &text).unwrap();
        let last = tail(&path, 100, 3).unwrap().unwrap();
        assert_eq!(last, ["line 997", "line 998", "line 999"]);
        // Only whole lines from the bounded read.
        let some = tail(&path, 30, 100).unwrap().unwrap();
        assert!(
            some.len() < 5 && some.last().unwrap() == "line 999",
            "{some:?}"
        );
        // Not through a symbolic link.
        let link = scratch.path("link.log");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert!(tail(&link, TAIL_BYTES, 10).is_err());
    }
}
