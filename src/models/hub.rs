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
//! A file is fetched into `blobs/<blob id>.incomplete` (the name
//! `huggingface_hub` uses for its own partial downloads, so either resumes
//! the other's), counted and hashed as it arrives, and renamed to its blob
//! name only when its size and SHA-256 are the pinned ones: an unverified
//! file never has a name that a snapshot points to. An interrupted download
//! resumes from the bytes it has; bytes that do not hash right after a
//! resume are fetched again from the start once; bytes that do not hash
//! right from the start mean that upstream changed, which is an error that
//! names the repository and revision. Each blob is downloaded under the lock
//! `huggingface_hub` takes for it (`.locks/models--<owner>--<name>/<blob
//! id>.lock`, `flock`), so two downloads never write one file.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use rustix::fs::{FlockOperation, OFlags, flock};
use serde_json::Value;

use super::fetch::{Fetch, FetchError, HUB};
use super::manifest::{PinnedFile, PinnedModel};
use super::{Hasher, gb};

/// The most bytes of a repository's file list read.
const TREE_LIMIT: usize = 4 << 20;

/// How many failed attempts one file's download may have.
const ATTEMPTS: u32 = 4;

/// The wait before trying again after an attempt that brought nothing.
const RETRY_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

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
        .fetch(&url, 0, &mut |bytes: &[u8]| {
            if body.len() + bytes.len() > TREE_LIMIT {
                return Err("the file list is too long".to_owned());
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

/// A folder inside the repository's tree: created if missing, and refused
/// if it is a symbolic link (nothing is written through a link).
fn real_dir(dir: &Path) -> Result<(), String> {
    match fs::symlink_metadata(dir) {
        Ok(m) if m.file_type().is_symlink() => Err(format!(
            "{} is a symbolic link: refused to write through it",
            dir.display()
        )),
        Ok(m) if m.is_dir() => Ok(()),
        Ok(_) => Err(format!("{} is not a folder", dir.display())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::create_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))
        }
        Err(e) => Err(format!("{}: {e}", dir.display())),
    }
}

/// Whether the regular file `path` (not a link) has `file`'s size and
/// SHA-256.
fn holds(path: &Path, file: &PinnedFile) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && m.len() == file.size)
        && super::sha256_file(path).is_ok_and(|h| h == file.sha256)
}

/// The bytes still to be downloaded for `model` into `hub`: each file whose
/// blob is not there at its size, less what its partial download holds.
#[must_use]
pub fn still_to_fetch(hub: &Path, model: &PinnedModel) -> u64 {
    let blobs = repo_dir(hub, model).join("blobs");
    model
        .files
        .iter()
        .filter(|f| {
            !fs::symlink_metadata(blobs.join(&f.blob))
                .is_ok_and(|m| m.is_file() && m.len() == f.size)
        })
        .map(|f| {
            let partial = fs::symlink_metadata(blobs.join(format!("{}.incomplete", f.blob)))
                .ok()
                .filter(|m| m.is_file() && m.len() <= f.size)
                .map_or(0, |m| m.len());
            f.size - partial
        })
        .sum()
}

/// Download `model`'s files into the hub cache `hub` (those not there
/// already) and link its snapshot to them. Returns the snapshot folder.
///
/// # Errors
/// The revision is gone, upstream changed, the network failed (run again to
/// resume), or a file could not be written.
pub fn download(
    hub: &Path,
    model: &PinnedModel,
    fetch: &mut dyn Fetch,
    out: &mut dyn Write,
) -> Result<PathBuf, String> {
    fs::create_dir_all(hub).map_err(|e| format!("{}: {e}", hub.display()))?;
    let repo = repo_dir(hub, model);
    let blobs = repo.join("blobs");
    let snapshot = snapshot_dir(hub, model);
    for dir in [&repo, &blobs, &repo.join("snapshots"), &snapshot] {
        real_dir(dir)?;
    }
    let locks = hub
        .join(".locks")
        .join(repo.file_name().map(PathBuf::from).unwrap_or_default());
    fs::create_dir_all(&locks).map_err(|e| format!("{}: {e}", locks.display()))?;
    for file in &model.files {
        let blob = blobs.join(&file.blob);
        let lock = lock_blob(&locks.join(format!("{}.lock", file.blob)), out)?;
        if holds(&blob, file) {
            let _ = writeln!(out, "  {} {}: already in the cache", model.name, file.path);
        } else {
            fetch_blob(model, file, &blobs, fetch, out)?;
        }
        drop(lock);
        link_snapshot(&snapshot, file)?;
    }
    Ok(snapshot)
}

/// Take the lock file `path` (exclusive `flock`), waiting for another
/// download of the same file to end.
fn lock_blob(path: &Path, out: &mut dyn Write) -> Result<File, String> {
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
    Ok(file)
}

/// The snapshot's entry for `file`: a relative link to its blob, as
/// `huggingface_hub` makes it.
fn link_snapshot(snapshot: &Path, file: &PinnedFile) -> Result<(), String> {
    let depth = file.path.split('/').count();
    let target = PathBuf::from(format!("{}blobs/{}", "../".repeat(depth + 1), file.blob));
    let entry = snapshot.join(&file.path);
    if let Some(parent) = entry.parent()
        && parent != snapshot
    {
        let mut dir = snapshot.to_path_buf();
        for part in Path::new(&file.path)
            .parent()
            .into_iter()
            .flat_map(Path::components)
        {
            dir.push(part);
            real_dir(&dir)?;
        }
    }
    match fs::symlink_metadata(&entry) {
        Ok(m) if m.file_type().is_symlink() => {
            if fs::read_link(&entry).is_ok_and(|t| t == target) {
                return Ok(());
            }
            fs::remove_file(&entry).map_err(|e| format!("{}: {e}", entry.display()))?;
        }
        Ok(m) if m.is_file() => {
            fs::remove_file(&entry).map_err(|e| format!("{}: {e}", entry.display()))?;
        }
        Ok(_) => return Err(format!("{} is not a file", entry.display())),
        Err(_) => {}
    }
    std::os::unix::fs::symlink(&target, &entry).map_err(|e| format!("{}: {e}", entry.display()))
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

/// Download one file into `blobs/<blob>.incomplete` (resuming what is
/// there), verify it, and rename it to `blobs/<blob>`.
#[allow(clippy::too_many_lines)] // one loop: each way an attempt can end
fn fetch_blob(
    model: &PinnedModel,
    file: &PinnedFile,
    blobs: &Path,
    fetch: &mut dyn Fetch,
    out: &mut dyn Write,
) -> Result<(), String> {
    let partial = blobs.join(format!("{}.incomplete", file.blob));
    let shown = |e: io::Error| format!("{}: {e}", partial.display());
    let mut handle = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .mode(0o644)
        .custom_flags(OFlags::NOFOLLOW.bits().cast_signed())
        .open(&partial)
        .map_err(shown)?;
    if !handle.metadata().map_err(shown)?.is_file() {
        return Err(format!("{} is not a regular file", partial.display()));
    }
    let url = url_of(model, file);
    let (mut failures, mut restarted) = (0, false);
    loop {
        let mut have = handle.metadata().map_err(shown)?.len();
        if have > file.size {
            handle.set_len(0).map_err(shown)?;
            have = 0;
        }
        let resumed_from = have;
        let mut hasher = hash_prefix(&handle, have).map_err(shown)?;
        let what = if have > 0 {
            format!("resuming at {} of {}", gb(have), gb(file.size))
        } else {
            gb(file.size)
        };
        let _ = writeln!(out, "  {} {}: downloading ({what})", model.name, file.path);
        let _ = out.flush();
        let mut next_note = have + file.size / 10;
        let result = if have < file.size {
            fetch.fetch(&url, have, &mut |bytes: &[u8]| {
                if have + bytes.len() as u64 > file.size {
                    return Err(format!("more than the pinned {} bytes", file.size));
                }
                handle.write_all(bytes).map_err(|e| e.to_string())?;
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
                    handle.sync_all().map_err(shown)?;
                    drop(handle);
                    let blob = blobs.join(&file.blob);
                    fs::rename(&partial, &blob).map_err(|e| format!("{}: {e}", blob.display()))?;
                    let _ = writeln!(out, "  {} {}: verified", model.name, file.path);
                    return Ok(());
                }
                if resumed_from > 0 && !restarted {
                    let _ = writeln!(
                        out,
                        "  {} {}: the resumed file does not verify; downloading it again from \
                         the start",
                        model.name, file.path
                    );
                    restarted = true;
                    handle.set_len(0).map_err(shown)?;
                    continue;
                }
                drop(handle);
                let _ = fs::remove_file(&partial);
                return Err(changed(model, file, "has a different SHA-256"));
            }
            Err(FetchError::NotFound(_)) => return Err(gone(model)),
            Err(FetchError::Refused(why)) => {
                if resumed_from > 0 && !restarted {
                    restarted = true;
                    handle.set_len(0).map_err(shown)?;
                    continue;
                }
                drop(handle);
                let _ = fs::remove_file(&partial);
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
                if have == resumed_from {
                    if resumed_from > 0 {
                        // Nothing came at that offset (a server that cannot
                        // resume): start again from the beginning.
                        handle.set_len(0).map_err(shown)?;
                    }
                    std::thread::sleep(RETRY_WAIT);
                }
                let _ = writeln!(
                    out,
                    "  {} {}: interrupted ({why}); trying again",
                    model.name, file.path
                );
            }
        }
    }
}
