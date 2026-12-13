//! A model's files in a Hugging Face hub cache: where they are, and the
//! download into it.
//!
//! The layout is the one `huggingface_hub` writes, so other tools find and
//! reuse the files: `models--<owner>--<name>/blobs/<blob id>` holds each
//! file's bytes, and `snapshots/<revision>/<path>` is a relative symbolic
//! link to its blob. A download for a commit writes no `refs/` entry
//! (`huggingface_hub` writes one only for a branch or tag name, and a
//! `refs/main` here would claim that upstream's `main` is the pinned commit,
//! which it may not stay).
//!
//! The cache is shared with other tools, so scand changes nothing in it
//! that it did not write, and never replaces a file:
//!
//! - A blob that is there is used only if its size and SHA-256 are the
//!   pinned ones ([`plan`]); one that is not is an error that names it (scand
//!   does not replace it); one that cannot be read is an error too, not
//!   taken for absent.
//! - A snapshot entry that already leads to the pinned bytes (a link, or a
//!   regular file as some tools write) is kept as it is. A link that points
//!   nowhere, or a hub-made relative link to another blob, is replaced by a
//!   new link made beside it and renamed over it. Anything else there is an
//!   error.
//! - A file is fetched into `blobs/<blob id>.scand-partial`, scand's own
//!   name (not `huggingface_hub`'s `.incomplete`, which is never touched):
//!   created exclusively, and resumed only while it is a regular file of
//!   this user with one link, so no other tool's file is ever appended to
//!   or truncated. It is counted and hashed as it arrives and renamed to its
//!   blob name (never over an existing one) only when its size and SHA-256
//!   are the pinned ones: an unverified file never has a name that a
//!   snapshot points to.
//! - Each blob is fetched and linked under the lock `huggingface_hub` takes
//!   for it (`.locks/models--<owner>--<name>/<blob id>.lock`, `flock`), held
//!   until its snapshot entry is in place; after taking it, scand checks
//!   that the lock file is still the one at that path.
//!
//! An interrupted download resumes from the bytes it has. Bytes that do not
//! hash right after a resume are fetched again from the start once (asked
//! again when that is more than was agreed to); bytes that do not hash right
//! from the start mean that upstream changed, which is an error that names
//! the repository and revision. A write that fails here (a full disk) is a
//! local error that keeps the partial file.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use rustix::fs::{CWD, FlockOperation, OFlags, RenameFlags, flock, renameat_with};
use serde_json::Value;

use super::fetch::{Fetch, FetchError, HUB, SinkError};
use super::manifest::{PinnedFile, PinnedModel};
use super::{Hasher, SPACE_MARGIN, free_space, gb};

/// The most bytes of a repository's file list read.
const TREE_LIMIT: usize = 4 << 20;

/// How many failed transfers one file's download may have (a restart from
/// the beginning after a resumed file did not verify is not counted).
const ATTEMPTS: u32 = 4;

/// The wait before trying again after an attempt that brought nothing.
const RETRY_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Discarding at least this many downloaded bytes to start a file again is
/// asked about first (in the tests, whose files are small, less).
const RESTART_ASK: u64 = if cfg!(test) { 1 << 20 } else { 16 << 20 };

/// The suffix of scand's partial downloads in `blobs/`.
const PARTIAL: &str = ".scand-partial";

/// How many times a lock is taken again if its file was replaced.
const LOCK_TRIES: u32 = 8;

/// The folder of `model` in the hub cache `hub`.
#[must_use]
pub fn repo_dir(hub: &Path, model: &PinnedModel) -> PathBuf {
    let (owner, name) = model.owner_and_name();
    hub.join(format!("models--{owner}--{name}"))
}

/// The pinned revision's snapshot folder.
#[must_use]
pub fn snapshot_dir(hub: &Path, model: &PinnedModel) -> PathBuf {
    repo_dir(hub, model).join("snapshots").join(&model.revision)
}

/// scand's partial download of `file` in `blobs`.
#[must_use]
pub fn partial_path(blobs: &Path, file: &PinnedFile) -> PathBuf {
    blobs.join(format!("{}{PARTIAL}", file.blob))
}

/// The snapshot folders of `model` in `hub`: the pinned revision's first,
/// then the others (a file that did not change between revisions is the
/// same file).
#[must_use]
pub fn snapshots(hub: &Path, model: &PinnedModel) -> Vec<PathBuf> {
    let pinned = snapshot_dir(hub, model);
    let mut others: Vec<PathBuf> = fs::read_dir(repo_dir(hub, model).join("snapshots"))
        .map(|entries| {
            entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p != &pinned && p.is_dir())
                .collect()
        })
        .unwrap_or_default();
    others.sort();
    let mut all = vec![pinned];
    all.append(&mut others);
    all
}

fn url_of(model: &PinnedModel, file: &PinnedFile) -> String {
    format!(
        "{HUB}/{}/resolve/{}/{}",
        model.repo, model.revision, file.path
    )
}

fn gone(model: &PinnedModel) -> String {
    format!(
        "{} at revision {} is not on Hugging Face any more (deleted, renamed or made private); \
         there is no mirror: install the model by hand into LM Studio or the Hugging Face \
         cache at that revision, or name another folder in the reader (engine:{}#/path)",
        model.repo, model.revision, model.name
    )
}

fn changed(model: &PinnedModel, file: &PinnedFile, what: &str) -> String {
    format!(
        "{} at revision {}: upstream's {} {what}, not the pinned file ({} bytes, SHA-256 {}); \
         nothing was used",
        model.repo, model.revision, file.path, file.size, file.sha256
    )
}

fn conflict(path: &Path, why: &str) -> String {
    format!(
        "{} {why}, so it is not the pinned file; scand does not replace a file in the cache \
         that it did not write: move it away (or delete it) and run the install again",
        path.display()
    )
}

/// Check upstream's file list at the pinned revision against the manifest
/// before anything is downloaded: each file there, with the pinned size and
/// blob id (the SHA-256 for a file in Git LFS).
///
/// # Errors
/// The revision is gone, a file changed, or the list could not be fetched.
pub fn check_upstream(model: &PinnedModel, fetch: &mut dyn Fetch) -> Result<(), String> {
    let url = format!("{HUB}/api/models/{}/tree/{}", model.repo, model.revision);
    let mut body = Vec::new();
    fetch
        .fetch(&url, 0, TREE_LIMIT as u64, &mut |bytes: &[u8]| {
            if body.len() + bytes.len() > TREE_LIMIT {
                return Err(SinkError::Refused("the file list is too long".to_owned()));
            }
            body.extend_from_slice(bytes);
            Ok(())
        })
        .map_err(|e| match e {
            FetchError::NotFound(_) => gone(model),
            e => format!(
                "the file list of {} could not be fetched: {e}",
                model.label()
            ),
        })?;
    let list: Value = serde_json::from_slice(&body)
        .map_err(|e| format!("the file list of {} is not JSON: {e}", model.label()))?;
    let entries = list
        .as_array()
        .ok_or_else(|| format!("the file list of {} is not a list", model.label()))?;
    for file in &model.files {
        let Some(entry) = entries.iter().find(|e| e["path"] == file.path.as_str()) else {
            return Err(changed(model, file, "is missing"));
        };
        let size = entry["lfs"]["size"].as_u64().or(entry["size"].as_u64());
        let id = entry["lfs"]["oid"].as_str().or(entry["oid"].as_str());
        let same_kind = entry["lfs"].is_object() == file.is_lfs();
        if size != Some(file.size) || id != Some(file.blob.as_str()) || !same_kind {
            return Err(changed(model, file, "differs"));
        }
    }
    Ok(())
}

/// A folder inside the cache's tree: created if missing (another process
/// creating it at the same moment is fine), and refused if it is a symbolic
/// link (nothing is written through a link) or not a folder.
fn real_dir(dir: &Path) -> Result<(), String> {
    let check = |m: &fs::Metadata| {
        if m.file_type().is_symlink() {
            Err(format!(
                "{} is a symbolic link: refused to write through it",
                dir.display()
            ))
        } else if m.is_dir() {
            Ok(())
        } else {
            Err(format!("{} is not a folder", dir.display()))
        }
    };
    match fs::symlink_metadata(dir) {
        Ok(m) => check(&m),
        Err(e) if e.kind() == io::ErrorKind::NotFound => match fs::create_dir(dir) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                check(&fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?)
            }
            Err(e) => Err(format!("{}: {e}", dir.display())),
        },
        Err(e) => Err(format!("{}: {e}", dir.display())),
    }
}

/// Whether the file at `path` (a link followed when `follow`) has `file`'s
/// size and SHA-256. `Ok(None)` if nothing is there.
///
/// # Errors
/// It cannot be read (not the same as absent).
fn holds(path: &Path, file: &PinnedFile, follow: bool) -> Result<Option<bool>, String> {
    let meta = if follow {
        fs::metadata(path)
    } else {
        fs::symlink_metadata(path)
    };
    let meta = match meta {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
        Ok(m) => m,
    };
    if !meta.is_file() || meta.len() != file.size {
        return Ok(Some(false));
    }
    let hash = super::sha256_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(hash == file.sha256))
}

/// The state of one blob: verified, or absent.
///
/// # Errors
/// It is there and is not the pinned file, or it cannot be read.
fn blob_state(blob: &Path, file: &PinnedFile) -> Result<bool, String> {
    match fs::symlink_metadata(blob) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(format!("{}: {e}", blob.display())),
        Ok(m) if m.file_type().is_symlink() => {
            return Err(conflict(blob, "is a symbolic link"));
        }
        Ok(m) if !m.is_file() => return Err(conflict(blob, "is not a regular file")),
        Ok(m) if m.len() != file.size => {
            return Err(conflict(
                blob,
                &format!("has {} bytes, not the pinned {}", m.len(), file.size),
            ));
        }
        Ok(_) => {}
    }
    match holds(blob, file, false)? {
        Some(true) => Ok(true),
        Some(false) => Err(conflict(blob, "differs from the pinned SHA-256")),
        None => Ok(false),
    }
}

/// What a hub cache holds of a model, file by file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Per pinned file: `None` if its blob is there and verifies, else the
    /// bytes scand's partial download of it already holds.
    pub partial: Vec<Option<u64>>,
}

impl Plan {
    /// Whether every blob is there and verifies (the snapshot can be
    /// rebuilt without the network).
    #[must_use]
    pub fn complete(&self) -> bool {
        self.partial.iter().all(Option::is_none)
    }

    /// The bytes still to download for `model`: each file whose blob is not
    /// there, less what its partial download holds.
    #[must_use]
    pub fn to_fetch(&self, model: &PinnedModel) -> u64 {
        model
            .files
            .iter()
            .zip(&self.partial)
            .filter_map(|(f, p)| p.map(|have| f.size - have.min(f.size)))
            .sum()
    }
}

/// What the hub cache `hub` holds of `model`: each blob verified (size and
/// SHA-256: a blob of the right size is hashed), or absent with the bytes
/// of scand's partial download (counted only while it could be resumed).
///
/// # Errors
/// A blob is there and is not the pinned file, or cannot be read.
pub fn plan(hub: &Path, model: &PinnedModel) -> Result<Plan, String> {
    let blobs = repo_dir(hub, model).join("blobs");
    let partial = model
        .files
        .iter()
        .map(|f| {
            if blob_state(&blobs.join(&f.blob), f)? {
                return Ok(None);
            }
            let have = fs::symlink_metadata(partial_path(&blobs, f))
                .ok()
                .filter(|m| {
                    m.is_file()
                        && m.nlink() == 1
                        && m.uid() == crate::publish::current_uid()
                        && m.len() <= f.size
                })
                .map_or(0, |m| m.len());
            Ok(Some(have))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Plan { partial })
}

/// The folders of `model` in `hub`, made if missing (none of them may be a
/// link): the snapshot folder and the lock folder.
fn prepare(hub: &Path, model: &PinnedModel) -> Result<(PathBuf, PathBuf), String> {
    // The cache's own root may be a link (a cache moved to another disk).
    fs::create_dir_all(hub).map_err(|e| format!("{}: {e}", hub.display()))?;
    let repo = repo_dir(hub, model);
    let snapshot = snapshot_dir(hub, model);
    let locks = hub.join(".locks");
    let repo_locks = locks.join(repo.file_name().map(PathBuf::from).unwrap_or_default());
    for dir in [
        &repo,
        &repo.join("blobs"),
        &repo.join("snapshots"),
        &snapshot,
        &locks,
        &repo_locks,
    ] {
        real_dir(dir)?;
    }
    Ok((snapshot, repo_locks))
}

/// Link `model`'s snapshot to its blobs, all of which must be there and
/// verify (no network). Returns the snapshot folder.
///
/// # Errors
/// A blob is gone or not the pinned file, or an entry cannot be made.
pub fn publish(hub: &Path, model: &PinnedModel, out: &mut dyn Write) -> Result<PathBuf, String> {
    provide(hub, model, None, out, &mut |_, _| false)
}

/// Download `model`'s files into the hub cache `hub` (those not there
/// already) and link its snapshot to them. `again` is asked before a large
/// partial file is discarded to start again. Returns the snapshot folder.
///
/// # Errors
/// The revision is gone, upstream changed, the network failed (run again to
/// resume), the download was interrupted, the cache holds a conflicting
/// file, or a file could not be written.
pub fn download(
    hub: &Path,
    model: &PinnedModel,
    fetch: &mut dyn Fetch,
    out: &mut dyn Write,
    again: &mut super::Ask<'_>,
) -> Result<PathBuf, String> {
    provide(hub, model, Some(fetch), out, again)
}

fn provide(
    hub: &Path,
    model: &PinnedModel,
    mut fetch: Option<&mut dyn Fetch>,
    out: &mut dyn Write,
    again: &mut super::Ask<'_>,
) -> Result<PathBuf, String> {
    let (snapshot, locks) = prepare(hub, model)?;
    let blobs = repo_dir(hub, model).join("blobs");
    for file in &model.files {
        let blob = blobs.join(&file.blob);
        // Held until the snapshot's entry is in place.
        let _lock = lock_file(&locks.join(format!("{}.lock", file.blob)), out)?;
        if blob_state(&blob, file)? {
            let _ = writeln!(out, "  {} {}: already in the cache", model.name, file.path);
        } else if let Some(fetch) = fetch.as_deref_mut() {
            fetch_blob(model, file, &blobs, fetch, out, again)?;
        } else {
            return Err(format!(
                "{} is gone from the cache; run the install again",
                blob.display()
            ));
        }
        link_snapshot(&snapshot, file)?;
    }
    Ok(snapshot)
}

/// Take the lock file `path` (exclusive `flock`), waiting for another
/// download of the same file to end; taken again if the file at `path` was
/// removed or replaced meanwhile.
fn lock_file(path: &Path, out: &mut dyn Write) -> Result<File, String> {
    for _ in 0..LOCK_TRIES {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o644)
            .custom_flags(OFlags::NOFOLLOW.bits().cast_signed())
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if flock(&file, FlockOperation::NonBlockingLockExclusive).is_err() {
            let _ = writeln!(
                out,
                "  waiting for another download of the same file ({})",
                path.display()
            );
            let _ = out.flush();
            flock(&file, FlockOperation::LockExclusive)
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        if super::folder::still_named(&file, path) {
            return Ok(file);
        }
    }
    Err(format!(
        "{}: the lock file keeps being replaced",
        path.display()
    ))
}

/// The relative link target of `file`'s snapshot entry, as
/// `huggingface_hub` makes it.
fn link_target(file: &PinnedFile) -> PathBuf {
    let depth = file.path.split('/').count();
    PathBuf::from(format!("{}blobs/{}", "../".repeat(depth + 1), file.blob))
}

/// Whether `target` has the form of a link that a hub tool made in a
/// snapshot: `../` repeated, then `blobs/<name>`.
fn is_hub_link(target: &Path) -> bool {
    let text = target.to_string_lossy();
    let mut rest = text.as_ref();
    let mut ups = 0;
    while let Some(r) = rest.strip_prefix("../") {
        rest = r;
        ups += 1;
    }
    ups >= 2
        && rest
            .strip_prefix("blobs/")
            .is_some_and(|name| !name.is_empty() && !name.contains('/'))
}

/// The snapshot's entry for `file`: kept if it already leads to the pinned
/// bytes, made if missing, replaced if it is a link that is provably stale
/// (it points nowhere, or it is a hub-made link to another blob).
fn link_snapshot(snapshot: &Path, file: &PinnedFile) -> Result<(), String> {
    let target = link_target(file);
    let entry = snapshot.join(&file.path);
    let mut dir = snapshot.to_path_buf();
    for part in Path::new(&file.path)
        .parent()
        .into_iter()
        .flat_map(Path::components)
    {
        dir.push(part);
        real_dir(&dir)?;
    }
    let meta = match fs::symlink_metadata(&entry) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return match std::os::unix::fs::symlink(&target, &entry) {
                Ok(()) => Ok(()),
                // Made at the same moment by another tool (it holds no lock
                // of ours): judged as if it had been there.
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    match holds(&entry, file, true)? {
                        Some(true) => Ok(()),
                        _ => Err(conflict(&entry, "appeared meanwhile")),
                    }
                }
                Err(e) => Err(format!("{}: {e}", entry.display())),
            };
        }
        Err(e) => return Err(format!("{}: {e}", entry.display())),
        Ok(m) => m,
    };
    if meta.file_type().is_symlink() {
        let current = fs::read_link(&entry).map_err(|e| format!("{}: {e}", entry.display()))?;
        if current == target {
            return Ok(());
        }
        match holds(&entry, file, true)? {
            Some(true) => return Ok(()),
            None => {}
            Some(false) if is_hub_link(&current) => {}
            Some(false) => {
                return Err(conflict(
                    &entry,
                    &format!("is a link to {}, another file", current.display()),
                ));
            }
        }
        return replace_link(&entry, &target);
    }
    if meta.is_file() {
        return match holds(&entry, file, false)? {
            Some(true) => Ok(()),
            _ => Err(conflict(&entry, "is a regular file with other bytes")),
        };
    }
    Err(conflict(&entry, "is neither a file nor a link"))
}

/// Replace the link `entry` with a link to `target`, in one step: a new
/// link beside it, renamed over it.
fn replace_link(entry: &Path, target: &Path) -> Result<(), String> {
    let name = entry
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let tmp = entry.with_file_name(format!(".{name}.scand-link-{}", std::process::id()));
    if fs::symlink_metadata(&tmp).is_ok_and(|m| m.file_type().is_symlink()) {
        fs::remove_file(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    }
    std::os::unix::fs::symlink(target, &tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, entry).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("{}: {e}", entry.display())
    })
}

/// Hash the first `len` bytes of `file`.
fn hash_prefix(file: &File, len: u64) -> io::Result<Hasher> {
    let mut hasher = Hasher::new();
    let mut buf = vec![0_u8; super::HASH_CHUNK];
    let mut at = 0;
    while at < len {
        let want = usize::try_from((len - at).min(buf.len() as u64)).unwrap_or(buf.len());
        let n = file.read_at(&mut buf[..want], at)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        hasher.update(&buf[..n]);
        at += n as u64;
    }
    Ok(hasher)
}

/// scand's partial download at `path`: created (exclusively) if missing;
/// an existing one is used only if it is a regular file of this user with
/// one link (never another tool's file, never through a link).
fn open_partial(path: &Path) -> Result<File, String> {
    let shown = |e: io::Error| format!("{}: {e}", path.display());
    match OpenOptions::new()
        .read(true)
        .append(true)
        .create_new(true)
        .mode(0o644)
        .open(path)
    {
        Ok(file) => return Ok(file),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(shown(e)),
    }
    let file = OpenOptions::new()
        .read(true)
        .append(true)
        .custom_flags(OFlags::NOFOLLOW.bits().cast_signed())
        .open(path)
        .map_err(shown)?;
    let meta = file.metadata().map_err(shown)?;
    if !meta.is_file() || meta.nlink() != 1 || meta.uid() != crate::publish::current_uid() {
        return Err(format!(
            "{} is not scand's partial download (a regular file of this user with one link): \
             move it away and run the install again",
            path.display()
        ));
    }
    Ok(file)
}

/// One file's download: where it is, and who to ask.
struct Job<'a> {
    model: &'a PinnedModel,
    file: &'a PinnedFile,
    partial: PathBuf,
}

impl Job<'_> {
    fn shown(&self, e: &io::Error) -> String {
        format!("{}: {e}", self.partial.display())
    }

    /// Empty the partial file to start again from the beginning, asking
    /// first if that discards a lot (`why`: what is wrong with it).
    fn start_over(
        &self,
        handle: &File,
        discarded: u64,
        why: &str,
        out: &mut dyn Write,
        again: &mut super::Ask<'_>,
    ) -> Result<(), String> {
        let (model, file) = (self.model, self.file);
        if discarded >= RESTART_ASK
            && !again(
                &format!(
                    "{} {}: {why}; download all {} of it again from the start ({} \
                     downloaded so far are discarded)?",
                    model.name,
                    file.path,
                    gb(file.size),
                    gb(discarded)
                ),
                out,
            )
        {
            return Err(format!(
                "{} of {}: {why}, and it was not downloaded again from the start; the partial \
                 file {} is kept",
                file.path,
                model.label(),
                self.partial.display()
            ));
        }
        let _ = writeln!(
            out,
            "  {} {}: {why}; downloading it again from the start",
            model.name, file.path
        );
        handle.set_len(0).map_err(|e| self.shown(&e))
    }

    /// The partial file is complete and verified: give it its blob name
    /// (never over a file that is there).
    fn finish(&self, handle: File, blobs: &Path, out: &mut dyn Write) -> Result<(), String> {
        handle.sync_all().map_err(|e| self.shown(&e))?;
        if !super::folder::still_named(&handle, &self.partial) {
            return Err(format!(
                "{} was moved or replaced during the download; run the install again",
                self.partial.display()
            ));
        }
        drop(handle);
        let blob = blobs.join(&self.file.blob);
        match renameat_with(CWD, &self.partial, CWD, &blob, RenameFlags::NOREPLACE) {
            Ok(()) => {}
            Err(rustix::io::Errno::EXIST) => {
                // Another tool put the blob there meanwhile.
                if !blob_state(&blob, self.file)? {
                    return Err(conflict(&blob, "appeared meanwhile"));
                }
                fs::remove_file(&self.partial).map_err(|e| self.shown(&e))?;
            }
            Err(e) => return Err(format!("{}: {e}", blob.display())),
        }
        let _ = writeln!(out, "  {} {}: verified", self.model.name, self.file.path);
        Ok(())
    }
}

/// Download one file into its partial file (resuming what is there),
/// verify it, and rename it to `blobs/<blob>`.
#[allow(clippy::too_many_lines)] // one loop: each way an attempt can end
fn fetch_blob(
    model: &PinnedModel,
    file: &PinnedFile,
    blobs: &Path,
    fetch: &mut dyn Fetch,
    out: &mut dyn Write,
    again: &mut super::Ask<'_>,
) -> Result<(), String> {
    let job = Job {
        model,
        file,
        partial: partial_path(blobs, file),
    };
    let mut handle = open_partial(&job.partial)?;
    let url = url_of(model, file);
    let (mut failures, mut restarted) = (0, false);
    loop {
        let mut have = handle.metadata().map_err(|e| job.shown(&e))?.len();
        if have > file.size {
            job.start_over(
                &handle,
                have,
                "the partial file is longer than the pinned file",
                out,
                again,
            )?;
            continue;
        }
        if let Some(free) = free_space(blobs)
            && free < (file.size - have).saturating_add(SPACE_MARGIN)
        {
            return Err(format!(
                "not enough free space for {} of {}: {} more needed (and {} to spare), {} free \
                 on the volume of {}",
                file.path,
                model.label(),
                gb(file.size - have),
                gb(SPACE_MARGIN),
                gb(free),
                blobs.display()
            ));
        }
        let resumed_from = have;
        let mut hasher = hash_prefix(&handle, have).map_err(|e| job.shown(&e))?;
        let what = if have > 0 {
            format!("resuming at {} of {}", gb(have), gb(file.size))
        } else {
            gb(file.size)
        };
        let _ = writeln!(out, "  {} {}: downloading ({what})", model.name, file.path);
        let _ = out.flush();
        let mut next_note = have + file.size / 10;
        let result = if have < file.size {
            fetch.fetch(&url, have, file.size - have, &mut |bytes: &[u8]| {
                if have + bytes.len() as u64 > file.size {
                    return Err(SinkError::Refused(format!(
                        "more than the pinned {} bytes",
                        file.size
                    )));
                }
                handle.write_all(bytes).map_err(|e| {
                    SinkError::Local(format!("writing {}: {e}", job.partial.display()))
                })?;
                hasher.update(bytes);
                have += bytes.len() as u64;
                if file.size >= 50_000_000 && have >= next_note && have < file.size {
                    let _ = writeln!(out, "    {}%", have * 100 / file.size);
                    next_note = have + file.size / 10;
                }
                Ok(())
            })
        } else {
            Ok(())
        };
        match result {
            Ok(()) if have == file.size => {
                if hasher.hex() == file.sha256 {
                    return job.finish(handle, blobs, out);
                }
                if resumed_from > 0 && !restarted {
                    restarted = true;
                    job.start_over(
                        &handle,
                        have,
                        "the resumed file does not verify",
                        out,
                        again,
                    )?;
                    continue;
                }
                drop(handle);
                fs::remove_file(&job.partial).map_err(|e| job.shown(&e))?;
                return Err(changed(model, file, "has a different SHA-256"));
            }
            Err(FetchError::NotFound(_)) => return Err(gone(model)),
            Err(FetchError::Local(why)) => {
                return Err(format!(
                    "{why} (on this Mac: is the disk full?); the {} downloaded are kept: run \
                     the install again to resume",
                    gb(have)
                ));
            }
            Err(FetchError::Interrupted) => {
                return Err(format!(
                    "the download of {} of {} was interrupted; the {} downloaded are kept: run \
                     the install again to resume",
                    file.path,
                    model.label(),
                    gb(have)
                ));
            }
            Err(FetchError::Refused(why)) => {
                if resumed_from > 0 && !restarted {
                    restarted = true;
                    job.start_over(
                        &handle,
                        have,
                        &format!("the resumed transfer was refused ({why})"),
                        out,
                        again,
                    )?;
                    continue;
                }
                drop(handle);
                fs::remove_file(&job.partial).map_err(|e| job.shown(&e))?;
                return Err(changed(
                    model,
                    file,
                    &format!("is not the pinned size ({why})"),
                ));
            }
            Ok(()) | Err(FetchError::Failed(_)) => {
                let why = match result {
                    Err(e) => e.to_string(),
                    Ok(()) => format!("the transfer ended at {} of {} bytes", have, file.size),
                };
                failures += 1;
                if failures >= ATTEMPTS {
                    return Err(format!(
                        "downloading {} of {} failed: {why}; {} of it is kept: run the install \
                         again to resume",
                        file.path,
                        model.label(),
                        gb(have)
                    ));
                }
                let _ = writeln!(
                    out,
                    "  {} {}: interrupted ({why}); trying again",
                    model.name, file.path
                );
                if have == resumed_from {
                    if resumed_from > 0 {
                        // Nothing came at that offset (a server that cannot
                        // resume): start again from the beginning.
                        job.start_over(&handle, have, "the server did not resume it", out, again)?;
                    }
                    std::thread::sleep(RETRY_WAIT);
                }
            }
        }
    }
}
