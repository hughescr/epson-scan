//! The engines' models: found, verified and referred to by `scand install`;
//! reported by `scand status` and `scand doctor`; removed (scand's
//! references only) by `scand uninstall`.
//!
//! Each engine reads its model from `~/Library/Application
//! Support/scand/models/<name>` ([`MODELS_RELATIVE`]) unless a reader names
//! another folder. Which files, from which Hugging Face repository and
//! commit, with which sizes and SHA-256, is pinned in `models.json`
//! ([`manifest`]): the files all accuracy figures were measured on.
//!
//! # One set of files
//!
//! The model files take about 2 GB, and LM Studio or another Hugging Face
//! tool often has them already, so before anything is downloaded the
//! install looks for a copy, in this order, and uses the first one whose
//! every file has the pinned size and SHA-256:
//!
//! 1. scand's own model folder (the result of an earlier install);
//! 2. LM Studio's folder, `~/.lmstudio/models/<owner>/<repo>`;
//! 3. LM Studio's older folder, `~/.cache/lm-studio/models/<owner>/<repo>`;
//! 4. the Hugging Face hub caches ([`Paths::from_env`]):
//!    `models--<owner>--<repo>/snapshots/<revision>/`, the pinned revision
//!    first, then the others.
//!
//! A copy found elsewhere is referred to from scand's folder file by file,
//! never copied. On the same volume (the usual case: one APFS disk) each
//! file is an APFS clone (`clonefile`): a file of its own that shares the
//! found copy's storage, so the model takes no more room, and that keeps
//! working when the other program deletes or moves its copy. A clone is
//! kept only if the file system confirms that it shares its source's
//! storage ([`clone`]); otherwise, and across volumes (a copy on an external
//! disk), the entry is a symbolic link to the found file: no extra room, but
//! it breaks when that disk is absent or the file is moved, which `scand
//! status` reports and the next install repairs. A clone is hashed after it
//! is made, so the bytes verified are the bytes the engine reads; a link's
//! target is hashed in place.
//!
//! The entries are built in a new folder beside scand's (`.<name>.new-*`)
//! and exchanged with the old one in one step (`renamex_np` with
//! `RENAME_SWAP`), so an engine never sees a half-made folder. A record of
//! where the files came from and how they are referred to,
//! [`RECORD`], is kept in the folder (the engines ignore it).
//!
//! # Download
//!
//! A model found nowhere is downloaded, only by `scand install`, after it
//! says what and how much and the owner agrees (`--yes` agrees in advance,
//! `--no-download` declines), into the first hub cache, in the hub's own
//! layout so that other tools find it ([`hub`]); scand's folder then refers
//! to it as to any found copy. The daemon, the job worker and the engines
//! never fetch anything.

pub mod hub;
pub mod manifest;

mod clone;
mod fetch;

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use rustix::fs::{CWD, FlockOperation, OFlags, RenameFlags, flock, renameat_with};
use serde_json::{Value, json};

pub use fetch::{Curl, Fetch, FetchError, HUB, Sink, curl_args};
use manifest::{PinnedModel, pinned};

/// scand's model folder below the home folder.
pub const MODELS_RELATIVE: &str = "Library/Application Support/scand/models";

/// The record in a model folder of where its files came from.
pub const RECORD: &str = ".scand-source.json";

/// The read size for hashing.
const HASH_CHUNK: usize = 4 << 20;

/// Free space kept beyond a download's size.
const SPACE_MARGIN: u64 = 256 << 20;

/// The fix named wherever a model is missing.
pub const FIX: &str = "run ./install.sh in the scand checkout";

/// A SHA-256 being computed.
pub(crate) struct Hasher(ring::digest::Context);

impl Hasher {
    pub(crate) fn new() -> Self {
        Self(ring::digest::Context::new(&ring::digest::SHA256))
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    /// The digest, lower-case hex.
    pub(crate) fn hex(self) -> String {
        self.0
            .finish()
            .as_ref()
            .iter()
            .fold(String::with_capacity(64), |mut hex, b| {
                use std::fmt::Write as _;
                let _ = write!(hex, "{b:02x}");
                hex
            })
    }
}

/// The SHA-256 of the file at `path` (a link is followed), lower-case hex.
///
/// # Errors
/// The file could not be read.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Hasher::new();
    let mut buf = vec![0_u8; HASH_CHUNK];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.hex())
}

/// `bytes` in gigabytes, megabytes or kilobytes (decimal), two decimals.
#[must_use]
pub fn gb(bytes: u64) -> String {
    let (scale, unit) = match bytes {
        1_000_000_000.. => (1_000_000_000, "GB"),
        1_000_000.. => (1_000_000, "MB"),
        _ => (1_000, "kB"),
    };
    let hundredths = bytes / (scale / 100);
    format!("{}.{:02} {unit}", hundredths / 100, hundredths % 100)
}

/// scand's model folder below `home`.
#[must_use]
pub fn models_dir(home: &Path) -> PathBuf {
    home.join(MODELS_RELATIVE)
}

/// Where a copy was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// scand's own model folder.
    Own,
    /// `~/.lmstudio/models`.
    LmStudio,
    /// `~/.cache/lm-studio/models`.
    LmStudioOld,
    /// A Hugging Face hub cache (also where downloads go).
    HubCache,
}

impl Place {
    fn key(self) -> &'static str {
        match self {
            Self::Own => "scand",
            Self::LmStudio => "lm-studio",
            Self::LmStudioOld => "lm-studio-old",
            Self::HubCache => "hub-cache",
        }
    }

    fn from_key(key: &str) -> Option<Self> {
        [Self::Own, Self::LmStudio, Self::LmStudioOld, Self::HubCache]
            .into_iter()
            .find(|p| p.key() == key)
    }

    fn describe(self) -> &'static str {
        match self {
            Self::Own => "scand's model folder",
            Self::LmStudio => "LM Studio",
            Self::LmStudioOld => "LM Studio's older folder",
            Self::HubCache => "the Hugging Face cache",
        }
    }
}

/// How one file in scand's model folder refers to the model's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    /// An APFS clone of the found file (shares its storage).
    Clone,
    /// A symbolic link to the found file.
    Link,
    /// A file that scand did not make (put there by hand).
    Own,
}

impl How {
    fn key(self) -> &'static str {
        match self {
            Self::Clone => "clone",
            Self::Link => "link",
            Self::Own => "own",
        }
    }

    fn from_key(key: &str) -> Option<Self> {
        [Self::Clone, Self::Link, Self::Own]
            .into_iter()
            .find(|h| h.key() == key)
    }
}

/// How a model's files are referred to, in words.
fn describe_hows(hows: &[How]) -> &'static str {
    let all = |h: How| hows.iter().all(|&x| x == h);
    if all(How::Clone) {
        "APFS clones (no extra space)"
    } else if all(How::Link) {
        "symbolic links"
    } else if all(How::Own) {
        "scand's own files"
    } else {
        "clones and links"
    }
}

/// Where models are looked for and put.
#[derive(Debug, Clone)]
pub struct Paths {
    /// The home folder: LM Studio's folders are below it.
    pub home: PathBuf,
    /// scand's model folder.
    pub models: PathBuf,
    /// Hugging Face hub caches, searched in this order; a download goes to
    /// the first.
    pub hub: Vec<PathBuf>,
}

impl Paths {
    /// Everything below `home`, environment variables ignored (`--home`, and
    /// the tests).
    #[must_use]
    pub fn below(home: &Path) -> Self {
        Self {
            home: home.to_path_buf(),
            models: models_dir(home),
            hub: vec![home.join(".cache/huggingface/hub")],
        }
    }

    /// Below `home`, with the hub cache that `huggingface_hub` uses:
    /// `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
    /// `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`
    /// (searched second when a variable names another one). A variable that
    /// is empty or not an absolute path is ignored. No token variable is
    /// read.
    #[must_use]
    pub fn from_env(home: &Path, var: &dyn Fn(&str) -> Option<OsString>) -> Self {
        let absolute = |name: &str| var(name).map(PathBuf::from).filter(|p| p.is_absolute());
        let default = home.join(".cache/huggingface/hub");
        let first = absolute("HF_HUB_CACHE")
            .or_else(|| absolute("HF_HOME").map(|h| h.join("hub")))
            .or_else(|| absolute("XDG_CACHE_HOME").map(|c| c.join("huggingface/hub")))
            .unwrap_or_else(|| default.clone());
        let mut hub = vec![first];
        if hub[0] != default {
            hub.push(default);
        }
        Self {
            home: home.to_path_buf(),
            models: models_dir(home),
            hub,
        }
    }
}

/// One place a copy may be.
#[derive(Debug, Clone)]
struct Candidate {
    place: Place,
    dir: PathBuf,
}

impl Candidate {
    fn describe(&self) -> String {
        format!("{} ({})", self.place.describe(), self.dir.display())
    }
}

/// Where `model` is looked for, in order.
fn candidates(model: &PinnedModel, paths: &Paths) -> Vec<Candidate> {
    let (owner, name) = model.owner_and_name();
    let mut list = vec![
        Candidate {
            place: Place::Own,
            dir: paths.models.join(&model.name),
        },
        Candidate {
            place: Place::LmStudio,
            dir: paths.home.join(".lmstudio/models").join(owner).join(name),
        },
        Candidate {
            place: Place::LmStudioOld,
            dir: paths
                .home
                .join(".cache/lm-studio/models")
                .join(owner)
                .join(name),
        },
    ];
    for cache in &paths.hub {
        for dir in hub::snapshots(cache, model) {
            list.push(Candidate {
                place: Place::HubCache,
                dir,
            });
        }
    }
    list
}

/// Whether every file of `model` in `dir` is a regular file (a link to one
/// is followed) of the pinned size.
fn check_sizes(dir: &Path, model: &PinnedModel) -> Result<(), String> {
    for file in &model.files {
        let path = dir.join(&file.path);
        let meta = fs::metadata(&path).map_err(|e| format!("{}: {e}", file.path))?;
        if !meta.is_file() {
            return Err(format!("{} is not a regular file", file.path));
        }
        if meta.len() != file.size {
            return Err(format!(
                "{} has {} bytes, not the pinned {}",
                file.path,
                meta.len(),
                file.size
            ));
        }
    }
    Ok(())
}

/// Whether every file of `model` in `dir` has the pinned SHA-256.
fn check_hashes(dir: &Path, model: &PinnedModel) -> Result<(), String> {
    for file in &model.files {
        let hash = sha256_file(&dir.join(&file.path)).map_err(|e| format!("{}: {e}", file.path))?;
        if hash != file.sha256 {
            return Err(format!("{} differs from the pinned SHA-256", file.path));
        }
    }
    Ok(())
}

/// The clone calls, replaceable in tests.
#[derive(Clone, Copy)]
pub(crate) struct Ops {
    pub clone: fn(&Path, &Path) -> io::Result<()>,
    pub shares: fn(&Path, &Path, u64) -> io::Result<bool>,
}

impl Ops {
    pub(crate) const REAL: Self = Self {
        clone: clone::clone_file,
        shares: clone::shares_storage,
    };
}

/// What became of one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// In scand's folder, verified: from `place` (`source`), referred to
    /// as `hows` (one per pinned file); `changed` when this run made it.
    Ready {
        place: Place,
        source: PathBuf,
        hows: Vec<How>,
        changed: bool,
    },
    /// Dry run: would be referred to from this copy, verified.
    Found {
        place: Place,
        source: PathBuf,
        hows: Vec<How>,
    },
    /// Found nowhere (or only copies that did not verify).
    Missing,
}

/// The device of `path`, or of its nearest ancestor that exists.
fn device_of(path: &Path) -> Option<u64> {
    path.ancestors()
        .find_map(|p| fs::metadata(p).ok())
        .map(|m| m.dev())
}

/// The record written into a model folder.
fn record_json(model: &PinnedModel, place: Place, source: &Path, hows: &[How]) -> Value {
    let files: serde_json::Map<String, Value> = model
        .files
        .iter()
        .zip(hows)
        .map(|(f, h)| (f.path.clone(), json!(h.key())))
        .collect();
    json!({
        "repo": model.repo,
        "revision": model.revision,
        "place": place.key(),
        "source": source.to_string_lossy(),
        "verified": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        "files": files,
    })
}

/// Write `value` as `dir`/[`RECORD`] (through a new file renamed into
/// place); `dir` must be a real folder, not a link.
fn write_record(dir: &Path, value: &Value) -> Result<(), String> {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return Err(format!("{} is not a folder", dir.display()));
    }
    let tmp = dir.join(format!("{RECORD}.new-{}", std::process::id()));
    let _ = fs::remove_file(&tmp);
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

/// The record of a model folder, if it has a readable one.
fn read_record(dir: &Path) -> Option<Value> {
    let meta = fs::symlink_metadata(dir.join(RECORD)).ok()?;
    if !meta.is_file() || meta.len() > 1 << 20 {
        return None;
    }
    serde_json::from_slice(&fs::read(dir.join(RECORD)).ok()?).ok()
}

/// Remove `path` without following a link: a link or a file is unlinked, a
/// folder removed with what is in it (`remove_dir_all` does not follow the
/// links inside either).
fn remove_entry(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(m) if m.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
    }
}

/// The folder in which `name`'s new entries are built.
fn staging_dir(models: &Path, name: &str) -> PathBuf {
    models.join(format!(".{name}.new-{}", std::process::id()))
}

/// Refer to `model` from scand's folder through the copy at `cand`: build
/// the entries (clones on the same volume, else links), verify them, record
/// them, and exchange the new folder with the old one.
///
/// # Errors
/// A file does not verify (the copy does not count), or a file system call
/// failed.
fn refer(
    model: &PinnedModel,
    cand: &Candidate,
    models: &Path,
    ops: Ops,
) -> Result<Vec<How>, String> {
    let staging = staging_dir(models, &model.name);
    remove_entry(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
    fs::create_dir(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
    let built = build_entries(model, cand, &staging, ops).and_then(|hows| {
        write_record(&staging, &record_json(model, cand.place, &cand.dir, &hows))?;
        swap_into_place(&staging, &models.join(&model.name))?;
        Ok(hows)
    });
    // After the exchange the staging name holds the old folder: scand's own
    // clones and links (removing them never touches what they point to).
    let _ = remove_entry(&staging);
    built
}

/// The entries of `model` in `staging`, from `cand`.
fn build_entries(
    model: &PinnedModel,
    cand: &Candidate,
    staging: &Path,
    ops: Ops,
) -> Result<Vec<How>, String> {
    let staging_dev = fs::metadata(staging)
        .map_err(|e| format!("{}: {e}", staging.display()))?
        .dev();
    let mut hows = Vec::with_capacity(model.files.len());
    for file in &model.files {
        let found = cand.dir.join(&file.path);
        let dst = staging.join(&file.path);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let resolved = found
            .canonicalize()
            .map_err(|e| format!("{}: {e}", found.display()))?;
        let meta = fs::metadata(&resolved).map_err(|e| format!("{}: {e}", resolved.display()))?;
        let cloned = meta.dev() == staging_dev && (ops.clone)(&resolved, &dst).is_ok() && {
            let shared = matches!((ops.shares)(&resolved, &dst, file.size), Ok(true));
            if !shared {
                // Not shown to share storage: never keep a second copy.
                let _ = fs::remove_file(&dst);
            }
            shared
        };
        let (how, checked) = if cloned {
            (How::Clone, dst.clone())
        } else {
            (How::Link, found.clone())
        };
        let hash = sha256_file(&checked).map_err(|e| format!("{}: {e}", checked.display()))?;
        if hash != file.sha256 {
            return Err(format!("{} differs from the pinned SHA-256", file.path));
        }
        if how == How::Link {
            std::os::unix::fs::symlink(&found, &dst)
                .map_err(|e| format!("{}: {e}", dst.display()))?;
        }
        hows.push(how);
    }
    Ok(hows)
}

/// Put the folder `new` at `dest` in one step: exchanged with what is there
/// (which `new`'s name then holds), or renamed if nothing is.
fn swap_into_place(new: &Path, dest: &Path) -> Result<(), String> {
    let flags = if fs::symlink_metadata(dest).is_ok() {
        RenameFlags::EXCHANGE
    } else {
        RenameFlags::NOREPLACE
    };
    renameat_with(CWD, new, CWD, dest, flags).map_err(|e| format!("{}: {e}", dest.display()))
}

/// Find `model` and, unless `dry_run`, refer to it from scand's folder.
/// Each copy looked at that did not count is noted, with why.
fn find(
    model: &PinnedModel,
    paths: &Paths,
    dry_run: bool,
    ops: Ops,
    notes: &mut Vec<String>,
) -> Outcome {
    for cand in candidates(model, paths) {
        if fs::symlink_metadata(&cand.dir).is_err() {
            continue;
        }
        if let Err(why) = check_sizes(&cand.dir, model) {
            notes.push(format!("{}: {why}", cand.describe()));
            continue;
        }
        if cand.place == Place::Own {
            if let Err(why) = check_hashes(&cand.dir, model) {
                notes.push(format!("{}: {why}", cand.describe()));
                continue;
            }
            let hows = current_hows(&cand.dir, model);
            let (place, source) = read_record(&cand.dir)
                .filter(|r| r["revision"] == model.revision.as_str())
                .and_then(|r| {
                    Some((
                        Place::from_key(r["place"].as_str()?)?,
                        PathBuf::from(r["source"].as_str()?),
                    ))
                })
                .unwrap_or((Place::Own, cand.dir.clone()));
            if !dry_run {
                let _ = write_record(&cand.dir, &record_json(model, place, &source, &hows));
            }
            return Outcome::Ready {
                place,
                source,
                hows,
                changed: false,
            };
        }
        if dry_run {
            if let Err(why) = check_hashes(&cand.dir, model) {
                notes.push(format!("{}: {why}", cand.describe()));
                continue;
            }
            let models_dev = device_of(&paths.models);
            let hows = model
                .files
                .iter()
                .map(|f| {
                    let same = fs::metadata(cand.dir.join(&f.path))
                        .is_ok_and(|m| Some(m.dev()) == models_dev);
                    if same { How::Clone } else { How::Link }
                })
                .collect();
            return Outcome::Found {
                place: cand.place,
                source: cand.dir,
                hows,
            };
        }
        match refer(model, &cand, &paths.models, ops) {
            Ok(hows) => {
                return Outcome::Ready {
                    place: cand.place,
                    source: cand.dir,
                    hows,
                    changed: true,
                };
            }
            Err(why) => notes.push(format!("{}: {why}", cand.describe())),
        }
    }
    Outcome::Missing
}

/// How the entries of scand's folder `dir` refer to the model now: a link
/// is a link; a file is a clone if the record says so, else its own.
fn current_hows(dir: &Path, model: &PinnedModel) -> Vec<How> {
    let record = read_record(dir);
    model
        .files
        .iter()
        .map(|f| {
            let entry = dir.join(&f.path);
            if fs::symlink_metadata(&entry).is_ok_and(|m| m.file_type().is_symlink()) {
                How::Link
            } else if record
                .as_ref()
                .and_then(|r| r["files"][&f.path].as_str())
                .and_then(How::from_key)
                == Some(How::Clone)
            {
                How::Clone
            } else {
                How::Own
            }
        })
        .collect()
}

/// Whether the models are downloaded when they are found nowhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Download {
    /// Ask on the terminal (no terminal: do not download).
    Ask,
    /// Download without asking (`--yes`).
    Yes,
    /// Never (`--no-download`).
    No,
}

/// Ask `question` on the terminal; `false` without one.
fn ask_terminal(question: &str, out: &mut dyn Write) -> bool {
    use std::io::IsTerminal;
    if !io::stdin().is_terminal() {
        let _ = writeln!(
            out,
            "Not downloading: there is no terminal to ask on. Run the install again with --yes \
             to download, or with --no-download to skip this step."
        );
        return false;
    }
    let _ = write!(out, "{question} [y/N] ");
    let _ = out.flush();
    let mut line = String::new();
    if io::stdin().lock().read_line(&mut line).is_err() {
        return false;
    }
    let answer = line.trim().to_ascii_lowercase();
    answer == "y" || answer == "yes"
}

/// The free bytes on the volume of `path` (or its nearest existing
/// ancestor).
fn free_space(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|p| p.exists())?;
    let stat = rustix::fs::statvfs(existing).ok()?;
    Some(stat.f_bavail.saturating_mul(stat.f_frsize))
}

/// Make scand's model folder (owner only) and lock it for this run.
fn open_models_dir(models: &Path) -> Result<File, String> {
    let uid = crate::publish::current_uid();
    if let Some(support) = models.parent() {
        crate::publish::ensure_private_dir(support, uid)
            .map_err(|e| format!("{}: {e}", support.display()))?;
    }
    crate::publish::ensure_private_dir(models, uid)
        .map_err(|e| format!("{}: {e}", models.display()))?;
    let path = models.join(".lock");
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(0o600)
        .custom_flags(OFlags::NOFOLLOW.bits().cast_signed())
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    flock(&lock, FlockOperation::NonBlockingLockExclusive).map_err(|_| {
        format!(
            "another install is working on {} now; wait for it to end",
            models.display()
        )
    })?;
    Ok(lock)
}

/// One line about `outcome` of `model`.
fn outcome_line(model: &PinnedModel, outcome: &Outcome, dir: &Path) -> String {
    match outcome {
        Outcome::Ready {
            place,
            source,
            hows,
            changed,
        } => {
            let from = if *place == Place::Own {
                String::new()
            } else {
                format!(" of {} ({})", place.describe(), source.display())
            };
            format!(
                "  {:7} {}: {} {}{from}, verified{}",
                model.name,
                model.label(),
                if *changed { "now" } else { "ready," },
                describe_hows(hows),
                if *changed {
                    format!(" (in {})", dir.display())
                } else {
                    String::new()
                }
            )
        }
        Outcome::Found {
            place,
            source,
            hows,
        } => format!(
            "  {:7} {}: found in {} ({}), verified; would refer to it with {}",
            model.name,
            model.label(),
            place.describe(),
            source.display(),
            describe_hows(hows)
        ),
        Outcome::Missing => format!(
            "  {:7} {}: not found ({} files, {})",
            model.name,
            model.label(),
            model.files.len(),
            gb(model.size())
        ),
    }
}

/// What one run of the model step does.
#[derive(Clone, Copy)]
pub(crate) struct Step<'a> {
    /// The models ([`pinned`], or the tests' own).
    pub models: &'a [PinnedModel],
    pub paths: &'a Paths,
    pub download: Download,
    /// Only find and verify, and say what would be done.
    pub dry_run: bool,
    pub ops: Ops,
}

/// The terminal question, or the tests' answer.
pub(crate) type Ask<'a> = dyn FnMut(&str, &mut dyn Write) -> bool + 'a;

/// Find, verify and refer to every model of `step`; download those found
/// nowhere if allowed. Returns each model's outcome, in manifest order.
///
/// # Errors
/// scand's folder cannot be used, upstream is gone or changed, the network
/// failed, or there is not enough space. Nothing that was already there is
/// lost.
pub(crate) fn provision(
    step: &Step<'_>,
    fetch: &mut dyn Fetch,
    ask: &mut Ask<'_>,
    out: &mut dyn Write,
) -> Result<Vec<Outcome>, String> {
    let Step {
        models,
        paths,
        dry_run,
        ops,
        ..
    } = *step;
    let _lock = if dry_run {
        None
    } else {
        Some(open_models_dir(&paths.models)?)
    };
    let _ = writeln!(
        out,
        "Models (pinned in models.json; checking their SHA-256, about {}):",
        gb(models.iter().map(PinnedModel::size).sum())
    );
    let _ = out.flush();
    // The models are independent: each is searched and hashed on its own
    // thread (the hashing of about 1 GB per model dominates).
    let found: Vec<(Outcome, Vec<String>)> = std::thread::scope(|s| {
        let running: Vec<_> = models
            .iter()
            .map(|m| {
                s.spawn(move || {
                    let mut notes = Vec::new();
                    (find(m, paths, dry_run, ops, &mut notes), notes)
                })
            })
            .collect();
        running
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| (Outcome::Missing, vec!["the search failed".to_owned()]))
            })
            .collect()
    });
    let mut outcomes = Vec::with_capacity(found.len());
    for (model, (outcome, notes)) in models.iter().zip(found) {
        let _ = writeln!(
            out,
            "{}",
            outcome_line(model, &outcome, &paths.models.join(&model.name))
        );
        for note in notes {
            let _ = writeln!(out, "          not used: {note}");
        }
        outcomes.push(outcome);
    }
    let missing: Vec<usize> = (0..models.len())
        .filter(|&i| outcomes[i] == Outcome::Missing)
        .collect();
    if !missing.is_empty() {
        download_missing(step, &missing, &mut outcomes, fetch, ask, out)?;
    }
    Ok(outcomes)
}

/// The download step of [`provision`] for the models at `missing`.
fn download_missing(
    step: &Step<'_>,
    missing: &[usize],
    outcomes: &mut [Outcome],
    fetch: &mut dyn Fetch,
    ask: &mut Ask<'_>,
    out: &mut dyn Write,
) -> Result<(), String> {
    let Step {
        models,
        paths,
        download,
        dry_run,
        ops,
    } = *step;
    let cache = &paths.hub[0];
    let total: u64 = missing
        .iter()
        .map(|&i| hub::still_to_fetch(cache, &models[i]))
        .sum();
    let _ = writeln!(
        out,
        "To download from {HUB} at the pinned revisions: {} into {}{}",
        gb(total),
        cache.display(),
        if dry_run { " (dry run: not done)" } else { "" }
    );
    if dry_run {
        return Ok(());
    }
    let agreed = match download {
        Download::Yes => true,
        Download::No => {
            let _ = writeln!(out, "Not downloading (--no-download).");
            false
        }
        Download::Ask => ask(&format!("Download {} now?", gb(total)), out),
    };
    if !agreed {
        let _ = writeln!(
            out,
            "warning: the engines cannot start without their models; {FIX} again to download \
             them, or put them in LM Studio first"
        );
        return Ok(());
    }
    if let Some(free) = free_space(cache)
        && free < total.saturating_add(SPACE_MARGIN)
    {
        return Err(format!(
            "not enough free space for the download: {} needed (and {} to spare), {} free on \
             the volume of {}",
            gb(total),
            gb(SPACE_MARGIN),
            gb(free),
            cache.display()
        ));
    }
    for &i in missing {
        let model = &models[i];
        hub::check_upstream(model, fetch)?;
        let snapshot = hub::download(cache, model, fetch, out)?;
        let cand = Candidate {
            place: Place::HubCache,
            dir: snapshot,
        };
        let hows = refer(model, &cand, &paths.models, ops)
            .map_err(|why| format!("{}: {why}", cand.describe()))?;
        outcomes[i] = Outcome::Ready {
            place: Place::HubCache,
            source: cand.dir,
            hows,
            changed: true,
        };
        let _ = writeln!(
            out,
            "{}",
            outcome_line(model, &outcomes[i], &paths.models.join(&model.name))
        );
    }
    Ok(())
}

/// The model step of `scand install`: [`provision`] with `curl` and the
/// terminal. `use_env`: read the hub cache's environment variables (not
/// with `--home`).
///
/// # Errors
/// As [`provision`].
pub fn install_step(
    home: &Path,
    use_env: bool,
    download: Download,
    dry_run: bool,
    out: &mut dyn Write,
) -> Result<(), String> {
    let paths = if use_env {
        Paths::from_env(home, &|name| std::env::var_os(name))
    } else {
        Paths::below(home)
    };
    let step = Step {
        models: pinned(),
        paths: &paths,
        download,
        dry_run,
        ops: Ops::REAL,
    };
    provision(&step, &mut Curl, &mut ask_terminal, out).map(drop)
}

/// What scand's folder holds of `model`, checked cheaply (entries, link
/// targets, sizes) or, with `verify`, by SHA-256 too. One line.
#[must_use]
pub fn model_status(home: &Path, model: &PinnedModel, verify: bool) -> String {
    let dir = models_dir(home).join(&model.name);
    let name = format!("{:7}", model.name);
    if fs::symlink_metadata(&dir).is_err() {
        return format!("  {name} missing: {FIX}");
    }
    let mut problems = Vec::new();
    let mut dangling = false;
    for file in &model.files {
        let entry = dir.join(&file.path);
        match fs::symlink_metadata(&entry) {
            Err(_) => problems.push(format!("{} is missing", file.path)),
            Ok(m) if m.file_type().is_symlink() => {
                let target = fs::read_link(&entry).unwrap_or_default();
                match fs::metadata(&entry) {
                    Err(_) => {
                        dangling = true;
                        problems.push(format!(
                            "{} links to {}, which is not there",
                            file.path,
                            target.display()
                        ));
                    }
                    Ok(t) if !t.is_file() || t.len() != file.size => problems.push(format!(
                        "{} links to {}, which is not the pinned file ({} bytes)",
                        file.path,
                        target.display(),
                        file.size
                    )),
                    Ok(_) => {}
                }
            }
            Ok(m) if !m.is_file() || m.len() != file.size => problems.push(format!(
                "{} is not the pinned file ({} bytes)",
                file.path, file.size
            )),
            Ok(_) => {}
        }
    }
    let record = read_record(&dir);
    if let Some(r) = &record
        && r["revision"] != model.revision.as_str()
    {
        problems.push(format!(
            "it is revision {} and the pinned one is {}",
            r["revision"].as_str().unwrap_or("?"),
            model.revision
        ));
    }
    if !problems.is_empty() {
        let hint = if dangling {
            " (an external disk that is not attached, or files moved or deleted)"
        } else {
            ""
        };
        return format!(
            "  {name} broken: {}{hint}; {FIX} to repair",
            problems.join("; ")
        );
    }
    let hows = current_hows(&dir, model);
    let source = record
        .as_ref()
        .and_then(|r| {
            let place = Place::from_key(r["place"].as_str()?)?;
            (place != Place::Own).then(|| {
                format!(
                    " of {} ({})",
                    place.describe(),
                    r["source"].as_str().unwrap_or("?")
                )
            })
        })
        .unwrap_or_default();
    let checked = if verify {
        match check_hashes(&dir, model) {
            Ok(()) => "SHA-256 checked now".to_owned(),
            Err(why) => return format!("  {name} broken: {why}; {FIX} to repair"),
        }
    } else {
        match record.as_ref().and_then(|r| r["verified"].as_str()) {
            Some(when) => format!("SHA-256 checked at install, {when}"),
            None => "SHA-256 not checked (scand status --verify)".to_owned(),
        }
    };
    format!(
        "  {name} ready: {}{source}; sizes match; {checked}",
        describe_hows(&hows)
    )
}

/// The models' part of `scand status` and `scand doctor`.
pub fn report(home: &Path, verify: bool, out: &mut dyn Write) {
    report_models(pinned(), home, verify, out);
}

fn report_models(models: &[PinnedModel], home: &Path, verify: bool, out: &mut dyn Write) {
    let _ = writeln!(out, "Models:        {}", models_dir(home).display());
    for model in models {
        let _ = writeln!(out, "{}", model_status(home, model, verify));
    }
}

/// The models' part of `scand uninstall`: scand's model folders go (its
/// clones and links; never what a link points to, never LM Studio's
/// folders or a Hugging Face cache), and the model folder if it is then
/// empty.
///
/// # Errors
/// A folder could not be removed.
pub fn uninstall(home: &Path, dry_run: bool, out: &mut dyn Write) -> Result<(), String> {
    uninstall_models(pinned(), home, dry_run, out)
}

fn uninstall_models(
    pinned: &[PinnedModel],
    home: &Path,
    dry_run: bool,
    out: &mut dyn Write,
) -> Result<(), String> {
    let models = models_dir(home);
    if fs::symlink_metadata(&models).is_err() {
        return Ok(());
    }
    let stale = |name: &str| {
        fs::read_dir(&models)
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with(&format!(".{name}.new-")))
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    };
    for model in pinned {
        let dir = models.join(&model.name);
        for path in std::iter::once(dir.clone()).chain(stale(&model.name)) {
            if fs::symlink_metadata(&path).is_err() {
                continue;
            }
            if !dry_run {
                remove_entry(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            if path == dir {
                let _ = writeln!(
                    out,
                    "  removed {} (scand's clones and links; the files they came from are not \
                     touched)",
                    path.display()
                );
            }
        }
    }
    if !dry_run {
        let _ = fs::remove_file(models.join(".lock"));
        let _ = fs::remove_dir(&models);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
