//! scand's model folder: what is scand's in it, and the only changes made
//! to it.
//!
//! - **The lock.** The model step of `scand install` and the whole of
//!   `scand uninstall` hold one lock, `~/Library/Caches/scand/
//!   .scand-models.lock` (`flock`, not blocking: a second run is refused at
//!   once), after the command lock beside it (`.scand-command.lock`, held
//!   by the whole install or uninstall). Both are outside every folder that
//!   is removed, and never removed; after taking one, a run checks that the
//!   path still names the file it locked.
//! - **Verification.** Each pinned file is opened (a link is followed),
//!   hashed through that descriptor, and its [`Identity`] taken from the same
//!   descriptor before and after (a file that changes while it is hashed is
//!   refused). The record ([`RECORD`]) holds those identities, which the
//!   engines compare at load ([`super::pin`]).
//! - **What scand removes.** Only what it can show is its own: an entry
//!   whose name is one of the model's pinned files and that the record
//!   lists as a clone scand made (a regular file, never followed, with the
//!   recorded identity: size, modification time, device and inode) or a
//!   link scand made (a symbolic link with the recorded target, whose
//!   target still has the recorded identity); the record itself and its
//!   temporary copies; and in a staging folder an earlier run left
//!   (`.<model>.new-<digits>`, holding scand's marker [`MARKER`]) the marker,
//!   the record and what that record proves. A record entry of the earlier
//!   format (no identity), a file replaced or put there by hand, an unknown
//!   extra, a folder that is a symbolic link: left in place and reported.
//!   Each entry is looked at again immediately before it is unlinked.
//!   Nothing is removed recursively, and a folder is removed only when it is
//!   empty. A staging folder is made exclusively under a name no other
//!   process can predict, so nothing already there is ever taken for it.
//! - **Install.** A file whose identity no longer matches the record (one
//!   replaced by hand) is the owner's: if it verifies it is used, and the
//!   record lists it as the owner's, which uninstall keeps.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use rustix::fs::{CWD, FlockOperation, RenameFlags, flock, renameat_with};
use serde_json::{Value, json};

use super::manifest::PinnedModel;
use super::pin::{self, Identity, RECORD, RECORD_FORMAT};
use super::{HASH_CHUNK, Hasher, How, Place};

/// The marker file in a staging folder.
pub(crate) const MARKER: &str = ".scand-staging";

/// The lock file's name, in `~/Library/Caches/scand/`.
pub(crate) const LOCK_FILE: &str = ".scand-models.lock";

/// How many times the lock is taken again if its file was replaced.
const LOCK_TRIES: u32 = 8;

/// The command lock's name, in `~/Library/Caches/scand/`: held by the
/// whole of `scand install` (not a dry run) and `scand uninstall`, before
/// the model lock.
pub(crate) const COMMAND_LOCK_FILE: &str = ".scand-command.lock";

/// Take the model lock of `home` (not waiting).
///
/// # Errors
/// Another install or uninstall holds it, or its file cannot be opened.
pub(crate) fn lock(home: &Path) -> Result<File, String> {
    take_lock(home, LOCK_FILE).map_err(LockError::into_message)
}

/// Why a lock was not taken: another process holds it (contention), or it
/// could not be taken at all (its file cannot be made or opened, `flock`
/// failed otherwise). Only contention means that an install or uninstall
/// runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LockError {
    /// Another process holds it.
    Busy(String),
    /// It could not be taken (why).
    Failed(String),
}

impl LockError {
    /// The message, whichever it is.
    #[must_use]
    pub fn into_message(self) -> String {
        match self {
            Self::Busy(why) | Self::Failed(why) => why,
        }
    }
}

/// Take the lock `name` in `home`'s `Library/Caches/scand/` (not waiting):
/// the file is made if missing (never removed), and must still be the one
/// named there once locked. The locked descriptor is close-on-fork as well
/// as close-on-exec (a `flock` belongs to the open file: a child forked by
/// another thread would otherwise hold it after it is let go).
///
/// # Errors
/// Another install or uninstall holds it ([`LockError::Busy`]), or it cannot
/// be taken ([`LockError::Failed`]).
pub(crate) fn take_lock(home: &Path, name: &str) -> Result<File, LockError> {
    let path = crate::vision::cache::caches_root(home)
        .join("scand")
        .join(name);
    for _ in 0..LOCK_TRIES {
        // Made (with its folders, never through a link) by the first open;
        // the lock is taken on a second descriptor that `O_CLOFORK` keeps
        // out of any child from the start.
        drop(
            crate::vision::cache::open_in_exe_dir(
                home,
                std::ffi::OsStr::new("scand"),
                std::ffi::OsStr::new(name),
            )
            .map_err(|e| LockError::Failed(e.to_string()))?,
        );
        let file = rustix::fs::open(
            &path,
            rustix::fs::OFlags::RDWR
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC
                | rustix::fs::OFlags::from_bits_retain(crate::spool::O_CLOFORK),
            rustix::fs::Mode::empty(),
        )
        .map(File::from)
        .map_err(|e| LockError::Failed(format!("{}: {e}", path.display())))?;
        match flock(&file, FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => {}
            Err(rustix::io::Errno::WOULDBLOCK) => {
                return Err(LockError::Busy(format!(
                    "another scand install or uninstall is running (it holds {}); wait for it \
                     to end",
                    path.display()
                )));
            }
            Err(e) => {
                return Err(LockError::Failed(format!(
                    "{}: the lock cannot be taken: {e}",
                    path.display()
                )));
            }
        }
        if still_named(&file, &path) {
            return Ok(file);
        }
    }
    Err(LockError::Failed(format!(
        "{}: the lock file keeps being replaced",
        path.display()
    )))
}

/// Whether `path` still names the open `file` (a lock file removed or
/// replaced while it was being taken does not count).
pub(crate) fn still_named(file: &File, path: &Path) -> bool {
    match (file.metadata(), fs::symlink_metadata(path)) {
        (Ok(held), Ok(named)) => {
            held.nlink() > 0 && held.dev() == named.dev() && held.ino() == named.ino()
        }
        _ => false,
    }
}

/// Whether `path` is a folder scand may work in: a real folder (not a
/// link) owned by this user and not writable by others. `Ok(false)` if it is
/// not there.
///
/// # Errors
/// It is something else: why.
pub(crate) fn owned_dir(path: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("{}: {e}", path.display())),
        Ok(_) => crate::publish::check_private_dir(path, crate::publish::current_uid())
            .map(|()| true)
            .map_err(|e| format!("{e}: scand does not work in it; fix or remove it by hand")),
    }
}

/// One pinned file of a verified folder.
#[derive(Debug, Clone)]
pub(crate) struct Entry {
    pub how: How,
    pub identity: Identity,
    /// The link's target (a link only).
    pub target: Option<PathBuf>,
}

/// Open `path` (a link is followed), hash it through that descriptor, and
/// return its identity; `size` and `sha256` must be the pinned ones.
///
/// # Errors
/// It cannot be read, it is not the pinned file, or it changed while it was
/// hashed: why, in words.
pub(crate) fn verify_file(path: &Path, size: u64, sha256: &str) -> Result<Identity, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let before = file.metadata().map_err(|e| e.to_string())?;
    if !before.is_file() {
        return Err("is not a regular file".to_owned());
    }
    if before.len() != size {
        return Err(format!("has {} bytes, not the pinned {size}", before.len()));
    }
    let mut hasher = Hasher::new();
    let mut buf = vec![0_u8; HASH_CHUNK];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let after = file.metadata().map_err(|e| e.to_string())?;
    if Identity::of(&before) != Identity::of(&after) {
        return Err("changed while it was being checked".to_owned());
    }
    if hasher.hex() != sha256 {
        return Err("differs from the pinned SHA-256".to_owned());
    }
    Ok(Identity::of(&after))
}

/// Verify every file of `model` in `dir`. Returns each file's identity.
///
/// # Errors
/// The first file that does not verify, named.
pub(crate) fn verify_dir(dir: &Path, model: &PinnedModel) -> Result<Vec<Identity>, String> {
    model
        .files
        .iter()
        .map(|f| {
            verify_file(&dir.join(&f.path), f.size, &f.sha256)
                .map_err(|why| format!("{} {why}", f.path))
        })
        .collect()
}

/// The record written into a model folder.
pub(crate) fn record_json(
    model: &PinnedModel,
    place: Place,
    source: &Path,
    entries: &[Entry],
) -> Value {
    let files: serde_json::Map<String, Value> = model
        .files
        .iter()
        .zip(entries)
        .map(|(f, e)| {
            let mut v = e.identity.to_json();
            v["how"] = json!(e.how.key());
            v["sha256"] = json!(f.sha256);
            if let Some(target) = &e.target {
                v["target"] = json!(target.to_string_lossy());
            }
            (f.path.clone(), v)
        })
        .collect();
    json!({
        "format": RECORD_FORMAT,
        "repo": model.repo,
        "revision": model.revision,
        "place": place.key(),
        "source": source.to_string_lossy(),
        "verified": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        "files": files,
    })
}

/// The temporary name of a record being written.
fn record_tmp(dir: &Path) -> PathBuf {
    dir.join(format!("{RECORD}.new-{}", std::process::id()))
}

/// Whether `rel` is the temporary name of a record.
fn is_record_tmp(rel: &str) -> bool {
    rel.strip_prefix(RECORD)
        .and_then(|rest| rest.strip_prefix(".new-"))
        .is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()))
}

/// Write `value` as `dir`/[`RECORD`] (through a new file renamed into
/// place); `dir` must be a real folder, not a link.
///
/// # Errors
/// It could not be written.
pub(crate) fn write_record(dir: &Path, value: &Value) -> Result<(), String> {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return Err(format!("{} is not a folder", dir.display()));
    }
    let tmp = record_tmp(dir);
    match fs::remove_file(&tmp) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            return Err(format!("{}: {e}", tmp.display()));
        }
        _ => {}
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o644)
        .open(&tmp)
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    let mut text = serde_json::to_string_pretty(value).unwrap_or_default();
    text.push('\n');
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, dir.join(RECORD)).map_err(|e| format!("{}: {e}", dir.display()))
}

/// Write `value` as the record of `dir` unless the record there says the
/// same apart from when it was written: a copy verified again as it was is
/// not written. Returns whether it was written.
///
/// # Errors
/// As [`write_record`].
pub(crate) fn update_record(dir: &Path, value: &Value) -> Result<bool, String> {
    if let Some(old) = read_record(dir) {
        let mut same = value.clone();
        same["verified"] = old["verified"].clone();
        if same == old {
            return Ok(false);
        }
    }
    write_record(dir, value).map(|()| true)
}

/// The record of `dir`, if it has a readable one.
pub(crate) fn read_record(dir: &Path) -> Option<Value> {
    pin::read_record(dir).ok()
}

/// How the record says the file `rel` is referred to (both the current
/// format and the earlier one, a bare `"clone"`, `"link"` or `"own"`).
pub(crate) fn recorded_how(record: Option<&Value>, rel: &str) -> Option<How> {
    let entry = &record?["files"][rel];
    entry
        .as_str()
        .or_else(|| entry["how"].as_str())
        .and_then(How::from_key)
}

/// Whether the record proves that the entry `rel` of `dir` is a clone or a
/// link scand made, and that it is still exactly that clone or link (see
/// the module documentation): `rel` is one of `model`'s pinned files, the
/// record gives it an identity, and what is on disk is of the recorded kind
/// with that identity (a clone: a regular file, never followed; a link: a
/// symbolic link with the recorded target, whose target still has the
/// recorded identity). An entry of the earlier record format (a bare word,
/// no identity), a file replaced by hand, a different kind: not proven.
pub(crate) fn made_by_scand(
    dir: &Path,
    model: &PinnedModel,
    rel: &str,
    meta: &fs::Metadata,
    record: Option<&Value>,
) -> bool {
    let Some(record) = record else {
        return false;
    };
    if !model.files.iter().any(|f| f.path == rel) {
        return false;
    }
    let entry = &record["files"][rel];
    let Some(recorded) = Identity::from_json(entry) else {
        return false;
    };
    match entry["how"].as_str().and_then(How::from_key) {
        Some(How::Clone) => meta.file_type().is_file() && Identity::of(meta) == recorded,
        Some(How::Link) => {
            let path = dir.join(rel);
            meta.file_type().is_symlink()
                && fs::read_link(&path)
                    .is_ok_and(|t| entry["target"].as_str() == Some(&*t.to_string_lossy()))
                && fs::metadata(&path).is_ok_and(|m| m.is_file() && Identity::of(&m) == recorded)
        }
        Some(How::Own) | None => false,
    }
}

/// What [`walk`] found: the non-folder entries with their `lstat`, and the
/// other folders.
type Walked = (Vec<(String, fs::Metadata)>, Vec<String>);

/// The non-folder entries of `dir` (relative paths, with their `lstat`),
/// descending only into real folders that hold a pinned path, and the other
/// folders found (not descended into).
fn walk(dir: &Path, model: &PinnedModel) -> Result<Walked, String> {
    let is_parent = |rel: &str| {
        model
            .files
            .iter()
            .any(|f| f.path.starts_with(&format!("{rel}/")))
    };
    let (mut files, mut others) = (Vec::new(), Vec::new());
    let mut pending = vec![String::new()];
    while let Some(rel) = pending.pop() {
        let here = if rel.is_empty() {
            dir.to_path_buf()
        } else {
            dir.join(&rel)
        };
        let entries = fs::read_dir(&here).map_err(|e| format!("{}: {e}", here.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", here.display()))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let child = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            let meta = fs::symlink_metadata(entry.path())
                .map_err(|e| format!("{}: {e}", entry.path().display()))?;
            if meta.is_dir() {
                if is_parent(&child) {
                    pending.push(child);
                } else {
                    others.push(child);
                }
            } else {
                files.push((child, meta));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    others.sort();
    Ok((files, others))
}

/// Whether the entry `rel` of the published folder `dir` is scand's: its
/// record (or a temporary copy of it), or an entry the record proves
/// ([`made_by_scand`]).
fn owned_in_folder(
    dir: &Path,
    model: &PinnedModel,
    rel: &str,
    meta: &fs::Metadata,
    record: Option<&Value>,
) -> bool {
    (rel == RECORD && meta.is_file())
        || (is_record_tmp(rel) && meta.is_file())
        || made_by_scand(dir, model, rel, meta, record)
}

/// Whether the entry `rel` of a staging folder left by an earlier run (it
/// holds scand's marker) is scand's: the marker, the record or a temporary
/// copy of it, or an entry that the staging folder's own record proves
/// ([`made_by_scand`]). An entry of a run that ended before its record was
/// written proves nothing and stays.
fn owned_in_leftover(
    dir: &Path,
    model: &PinnedModel,
    rel: &str,
    meta: &fs::Metadata,
    record: Option<&Value>,
) -> bool {
    (meta.is_file() && (rel == RECORD || rel == MARKER || is_record_tmp(rel)))
        || made_by_scand(dir, model, rel, meta, record)
}

/// Whether the entry `rel` of the staging folder this very run made
/// (exclusively, under a name no other process can predict) is scand's: a
/// file or link of a pinned name, the record, or the marker.
fn owned_in_own_staging(model: &PinnedModel, rel: &str, meta: &fs::Metadata) -> bool {
    let plain = meta.is_file() || meta.file_type().is_symlink();
    plain
        && (rel == RECORD
            || rel == MARKER
            || is_record_tmp(rel)
            || model.files.iter().any(|f| f.path == rel))
}

/// What in scand's folder `dir` for `model` is not scand's: entries that
/// are not a recorded clone or link, the record, or a folder of pinned
/// paths.
///
/// # Errors
/// The folder cannot be read.
pub(crate) fn not_scands(dir: &Path, model: &PinnedModel) -> Result<Vec<String>, String> {
    let record = read_record(dir);
    let (files, others) = walk(dir, model)?;
    let mut left: Vec<String> = files
        .iter()
        .filter(|(rel, meta)| !owned_in_folder(dir, model, rel, meta, record.as_ref()))
        .map(|(rel, _)| rel.clone())
        .collect();
    left.extend(others);
    Ok(left)
}

/// What a removal did: the entries removed and those left, relative to the
/// folder.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Removal {
    pub removed: Vec<String>,
    pub left: Vec<String>,
}

/// Whether the entry `rel` of `dir` still is what was looked at (`meta`):
/// the same kind, device and inode, and no folder on its way below `dir` is
/// a link now. Asked again immediately before each removal.
fn unchanged(dir: &Path, rel: &str, meta: &fs::Metadata) -> bool {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return false;
    }
    let mut at = dir.to_path_buf();
    let parts: Vec<&str> = rel.split('/').collect();
    for part in &parts[..parts.len().saturating_sub(1)] {
        at.push(part);
        if !fs::symlink_metadata(&at).is_ok_and(|m| m.is_dir()) {
            return false;
        }
    }
    fs::symlink_metadata(dir.join(rel)).is_ok_and(|now| {
        now.dev() == meta.dev() && now.ino() == meta.ino() && now.file_type() == meta.file_type()
    })
}

/// Remove from `dir` the entries `owned` says are scand's, then the folders
/// of pinned paths and `dir` itself if they are then empty. Each entry is
/// looked at again immediately before it is removed ([`unchanged`]); one
/// that changed stays.
///
/// # Errors
/// A removal failed (other than the entry being gone already).
fn remove_owned(
    dir: &Path,
    model: &PinnedModel,
    owned: &dyn Fn(&str, &fs::Metadata) -> bool,
) -> Result<Removal, String> {
    match fs::symlink_metadata(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Removal::default()),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
        Ok(m) if !m.is_dir() => {
            return Ok(Removal {
                removed: Vec::new(),
                left: vec![".".to_owned()],
            });
        }
        Ok(_) => {}
    }
    let (files, mut left) = walk(dir, model)?;
    let mut removed = Vec::new();
    for (rel, meta) in &files {
        if !owned(rel, meta) || !unchanged(dir, rel, meta) {
            left.push(rel.clone());
            continue;
        }
        let path = dir.join(rel);
        match fs::remove_file(&path) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => {
                return Err(format!("{}: {e}", path.display()));
            }
            _ => removed.push(rel.clone()),
        }
    }
    let mut parents: Vec<&Path> = model
        .files
        .iter()
        .flat_map(|f| Path::new(&f.path).ancestors().skip(1))
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
    parents.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    parents.dedup();
    for parent in parents {
        remove_empty(&dir.join(parent))?;
    }
    remove_empty(dir)?;
    left.sort();
    removed.sort();
    Ok(Removal { removed, left })
}

/// Remove the folder `dir` if it is empty (and a real folder).
///
/// # Errors
/// Another failure than its being gone, not empty, or not a folder.
pub(crate) fn remove_empty(dir: &Path) -> Result<(), String> {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return Ok(());
    }
    match fs::remove_dir(dir) {
        Ok(()) => Ok(()),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            Ok(())
        }
        Err(e) => Err(format!("{}: {e}", dir.display())),
    }
}

/// Remove scand's entries from its published folder `dir` (see the module
/// docs).
///
/// # Errors
/// As [`remove_owned`].
pub(crate) fn remove_folder(dir: &Path, model: &PinnedModel) -> Result<Removal, String> {
    let record = read_record(dir);
    remove_owned(dir, model, &|rel, meta| {
        owned_in_folder(dir, model, rel, meta, record.as_ref())
    })
}

/// A new staging folder's name for `name`: `.<name>.new-<digits>`, the
/// digits this process's id followed by twenty random ones, so that no
/// other process can predict it.
fn staging_name(name: &str) -> Result<String, String> {
    let hex = crate::fsguard::unpredictable()?;
    let random = u64::from_str_radix(&hex, 16).map_err(|e| e.to_string())?;
    Ok(format!(".{name}.new-{}{random:020}", std::process::id()))
}

/// The pinned model whose staging folder `file_name` is, if it has the
/// strict form `.<model>.new-<digits>`.
pub(crate) fn staging_of<'a>(
    file_name: &str,
    models: &'a [PinnedModel],
) -> Option<&'a PinnedModel> {
    let rest = file_name.strip_prefix('.')?;
    let (name, pid) = rest.rsplit_once(".new-")?;
    (!pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()))
        .then(|| models.iter().find(|m| m.name == name))
        .flatten()
}

/// Whether the folder `dir` holds scand's marker (a regular file).
pub(crate) fn is_marked(dir: &Path) -> bool {
    fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir())
        && fs::symlink_metadata(dir.join(MARKER)).is_ok_and(|m| m.is_file())
}

/// Remove a staging folder that an earlier run left (it holds scand's
/// marker): its marker, its record, and the entries its record proves
/// ([`owned_in_leftover`]), then the folder if it is then empty. A folder
/// without the marker is not touched (all of it is left).
///
/// # Errors
/// As [`remove_owned`].
pub(crate) fn remove_staging(dir: &Path, model: &PinnedModel) -> Result<Removal, String> {
    if !is_marked(dir) {
        return Ok(Removal {
            removed: Vec::new(),
            left: vec![".".to_owned()],
        });
    }
    let record = read_record(dir);
    remove_owned(dir, model, &|rel, meta| {
        owned_in_leftover(dir, model, rel, meta, record.as_ref())
    })
}

/// Remove the staging folder this run made (its marker may be gone
/// already): what it holds of pinned names, its record and marker.
///
/// # Errors
/// As [`remove_owned`].
pub(crate) fn remove_built(dir: &Path, model: &PinnedModel) -> Result<Removal, String> {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return Ok(Removal::default());
    }
    remove_owned(dir, model, &|rel, meta| {
        owned_in_own_staging(model, rel, meta)
    })
}

/// Make this run's staging folder for `model`, with its marker: created
/// exclusively under a name no other process can predict
/// ([`staging_name`]); nothing that is already there is touched.
///
/// # Errors
/// It could not be made.
pub(crate) fn make_staging(models: &Path, model: &PinnedModel) -> Result<PathBuf, String> {
    let staging = models.join(staging_name(&model.name)?);
    fs::DirBuilder::new()
        .mode(0o755)
        .create(&staging)
        .map_err(|e| format!("{}: {e}", staging.display()))?;
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o644)
        .open(staging.join(MARKER))
        .map_err(|e| format!("{}: {e}", staging.join(MARKER).display()))?;
    Ok(staging)
}

/// Put the folder `new` at `dest` in one step: exchanged with what is there
/// (which `new`'s name then holds), or renamed if nothing is.
///
/// # Errors
/// The rename failed (for example a file system without `RENAME_SWAP`).
pub(crate) fn swap_into_place(new: &Path, dest: &Path) -> Result<(), String> {
    let flags = if fs::symlink_metadata(dest).is_ok() {
        RenameFlags::EXCHANGE
    } else {
        RenameFlags::NOREPLACE
    };
    renameat_with(CWD, new, CWD, dest, flags).map_err(|e| format!("{}: {e}", dest.display()))
}

/// Whether scand may replace its folder `dest` for `model`: it is not
/// there, or it is a real folder whose every entry is scand's.
///
/// # Errors
/// It is a link or not a folder, or it holds something scand did not make:
/// why, with what to do.
pub(crate) fn check_replaceable(dest: &Path, model: &PinnedModel) -> Result<(), String> {
    match fs::symlink_metadata(dest) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{}: {e}", dest.display())),
        Ok(m) if m.file_type().is_symlink() => Err(format!(
            "{} is a symbolic link, which scand does not use or replace: remove it (the files \
             it points to stay) and run the install again",
            dest.display()
        )),
        Ok(m) if !m.is_dir() => Err(format!(
            "{} is not a folder: move it away and run the install again",
            dest.display()
        )),
        Ok(_) => {
            let left = not_scands(dest, model)?;
            if left.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "{} holds files that scand did not make ({}), which it does not remove or \
                     replace: move them away (or put the pinned files there) and run the \
                     install again",
                    dest.display(),
                    left.join(", ")
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{is_record_tmp, staging_of};
    use crate::models::manifest;

    #[test]
    fn only_strict_names_are_staging_folders_and_record_copies() {
        let models = manifest::pinned();
        assert_eq!(
            staging_of(".paddle.new-123", models).unwrap().name,
            "paddle"
        );
        for name in [
            ".paddle.new-",
            ".paddle.new-backup",
            ".paddle.new-12x",
            "paddle.new-1",
            ".other.new-1",
            ".ovis.old-1",
        ] {
            assert!(staging_of(name, models).is_none(), "{name}");
        }
        assert!(is_record_tmp(".scand-source.json.new-42"));
        assert!(!is_record_tmp(".scand-source.json.new-"));
        assert!(!is_record_tmp(".scand-source.json.new-4x"));
    }
}
