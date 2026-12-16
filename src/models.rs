//! The engines' models: found, verified and referred to by `scand install`;
//! reported by `scand status` and `scand doctor`; removed (scand's
//! references only) by `scand uninstall`.
//!
//! Each engine reads its model from `~/Library/Application
//! Support/scand/models/<name>` ([`MODELS_RELATIVE`]) unless a reader names
//! another folder. Which files, from which Hugging Face repository and
//! commit, with which sizes and SHA-256, is pinned in `models.json`
//! ([`manifest`]): the files all accuracy figures were measured on. A copy
//! counts only if every file has the pinned size and SHA-256.
//!
//! # One set of files
//!
//! The model files take about 2 GB, and LM Studio or another Hugging Face
//! tool often has them already, so before anything is downloaded the
//! install looks for a copy, in this order, and uses the first one whose
//! every file verifies:
//!
//! 1. scand's own model folder (the result of an earlier install, or files
//!    put there by hand);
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
//! kept only if a sanity check of where its bytes are on the device agrees
//! with its source ([`clone`]); otherwise, and across volumes (a copy on an
//! external disk), the entry is a symbolic link to the found file: no extra
//! room, but it breaks when that disk is absent or the file is moved, which
//! `scand status` reports and the next install repairs. Each entry is
//! hashed through the descriptor of the file the engine will open (the
//! clone, or the link's target), and its identity recorded
//! ([`folder`]); the engines check those identities when they load
//! ([`pin`]).
//!
//! The entries are built in a new folder beside scand's (`.<name>.new-*`,
//! marked as scand's) and exchanged with the old one in one step
//! (`renamex_np` with `RENAME_SWAP`), so an engine never sees a half-made
//! folder. scand replaces its folder only if everything in it is scand's,
//! and removes only what is ([`folder`]): files put there by hand are never
//! removed or replaced.
//!
//! # Download
//!
//! A model found nowhere is downloaded, only by `scand install`, after it
//! says what and how much and the owner agrees (`--yes` agrees in advance,
//! `--no-download` declines), into the first hub cache, in the hub's own
//! layout so that other tools find it ([`hub`]); scand's folder then refers
//! to it as to any found copy. The daemon, the job worker and the engines
//! never fetch anything. A model that the configured readers need from
//! scand's folder and that is still not there stops the install
//! ([`install_step`]).

pub mod hub;
pub mod manifest;
pub mod pin;

mod clone;
mod fetch;
mod folder;

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

pub use fetch::{Curl, Fetch, FetchError, HUB, Sink, SinkError, curl_args};
use folder::Entry;
pub use folder::LockError;
use manifest::{PinnedModel, pinned};
pub use pin::{FIX, MODELS_RELATIVE, RECORD};

/// The read size for hashing.
const HASH_CHUNK: usize = 4 << 20;

/// Free space kept beyond a download's size.
const SPACE_MARGIN: u64 = 256 << 20;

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

/// What a command run with `--home DIR` adds to the commands its hints
/// name (` --home DIR`, quoted for the shell); empty without `--home`.
#[must_use]
pub fn home_arg(home: &Path, given: bool) -> String {
    if given {
        format!(
            " --home {}",
            crate::agent::shell_quote(&home.to_string_lossy())
        )
    } else {
        String::new()
    }
}

/// The fix named where a model is missing or not the verified one, for a
/// command run with `home_arg` ([`home_arg`]): [`FIX`] without `--home`.
#[must_use]
pub fn fix(home_arg: &str) -> String {
    if home_arg.is_empty() {
        FIX.to_owned()
    } else {
        format!("run ./install.sh{home_arg} in the scand checkout")
    }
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
        "files put there by hand"
    } else {
        "clones, links and files of its own"
    }
}

/// Where models are looked for and put.
#[derive(Debug, Clone)]
pub struct Paths {
    /// The home folder: LM Studio's folders are below it, and the lock.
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
    /// `$HF_HUB_CACHE`, else the older `$HUGGINGFACE_HUB_CACHE`, else
    /// `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else
    /// `~/.cache/huggingface/hub` (searched second when a variable names
    /// another one). A variable that is empty or not an absolute path is
    /// ignored. No token variable is read.
    #[must_use]
    pub fn from_env(home: &Path, var: &dyn Fn(&str) -> Option<OsString>) -> Self {
        let absolute = |name: &str| var(name).map(PathBuf::from).filter(|p| p.is_absolute());
        let default = home.join(".cache/huggingface/hub");
        let first = absolute("HF_HUB_CACHE")
            .or_else(|| absolute("HUGGINGFACE_HUB_CACHE"))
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

/// Where `model` is looked for besides scand's own folder, in order.
fn candidates(model: &PinnedModel, paths: &Paths) -> Vec<Candidate> {
    let (owner, name) = model.owner_and_name();
    let mut list = vec![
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
    /// as `hows` (one per pinned file); `changed` when this run made it or
    /// wrote its record.
    Ready {
        place: Place,
        source: PathBuf,
        hows: Vec<How>,
        changed: bool,
    },
    /// Dry run: would be referred to from this copy, verified; `hows` is a
    /// prediction (a clone is tried on the same volume, and may turn out to
    /// be a link).
    Found {
        place: Place,
        source: PathBuf,
        hows: Vec<How>,
    },
    /// Dry run: in no folder, but every file is in the hub cache and
    /// verifies: an install would rebuild its snapshot and refer to it,
    /// without a download.
    Rebuildable,
    /// Found nowhere (or only copies that did not verify).
    Missing,
}

/// A model that a dry run's model step reports an install would provide in
/// scand's model folder: found and verified elsewhere, its snapshot rebuilt
/// from the hub cache, or downloaded with consent. A dry run's check of the
/// configuration counts it as there ([`crate::reader::engine::EngineOptions::provided`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provided {
    /// The model's name: the engine's (`paddle`, `ovis`).
    pub name: String,
    /// The verified copy the install would refer to, if there is one on
    /// this Mac (`None`: rebuilt or downloaded).
    pub source: Option<PathBuf>,
}

/// What the model step of `scand install` did ([`install_step`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Provisioned {
    /// scand's model folder was changed (made, or a model in it made or
    /// its record written).
    pub changed: bool,
    /// In a dry run, the needed models an install would provide (and that
    /// are not in scand's folder yet); empty otherwise.
    pub provided: Vec<Provided>,
}

/// Why a copy could not be referred to.
enum ReferError {
    /// The copy does not count (a file differs or cannot be read): the
    /// search goes on.
    Source(String),
    /// scand's folder cannot be made or changed: the install stops.
    Dest(String),
}

/// The device of `path`, or of its nearest ancestor that exists.
fn device_of(path: &Path) -> Option<u64> {
    path.ancestors()
        .find_map(|p| fs::metadata(p).ok())
        .map(|m| m.dev())
}

/// Refer to `model` from scand's folder through the copy at `cand`: build
/// the entries (clones on the same volume, else links) in a marked staging
/// folder, verify them, record them, and exchange the new folder with the
/// old one, whose entries (all scand's: [`folder::check_replaceable`] was
/// asked first) are then removed.
fn refer(
    model: &PinnedModel,
    cand: &Candidate,
    models: &Path,
    ops: Ops,
) -> Result<Vec<How>, ReferError> {
    let dest = models.join(&model.name);
    folder::check_replaceable(&dest, model).map_err(ReferError::Dest)?;
    let staging = folder::make_staging(models, model).map_err(ReferError::Dest)?;
    let built = build_entries(model, cand, &staging, ops).and_then(|entries| {
        let record = folder::record_json(model, cand.place, &cand.dir, &entries);
        folder::write_record(&staging, &record).map_err(ReferError::Dest)?;
        // The published folder carries no marker: only a folder that never
        // was published is removed as a staging folder.
        fs::remove_file(staging.join(folder::MARKER))
            .map_err(|e| ReferError::Dest(format!("{}: {e}", staging.display())))?;
        folder::swap_into_place(&staging, &dest).map_err(ReferError::Dest)?;
        Ok(entries.iter().map(|e| e.how).collect::<Vec<_>>())
    });
    // After the exchange the staging name holds the old folder (scand's
    // entries only); before it, the half-built new one, made by this run.
    let cleaned = if built.is_ok() {
        folder::remove_folder(&staging, model)
    } else {
        folder::remove_built(&staging, model)
    };
    match (built, cleaned) {
        (Err(e), Ok(_)) => Err(e),
        (Err(ReferError::Source(why) | ReferError::Dest(why)), Err(cleanup)) => {
            Err(ReferError::Dest(format!(
                "{why}; and its staging folder could not be removed: {cleanup}"
            )))
        }
        (Ok(_), Err(cleanup)) => Err(ReferError::Dest(format!(
            "the new folder is in place, but the old one could not be removed: {cleanup}"
        ))),
        (Ok(hows), Ok(done)) if done.left.is_empty() => Ok(hows),
        (Ok(_), Ok(done)) => Err(ReferError::Dest(format!(
            "the new folder is in place; the old one, now {}, still holds {} (not proven to be \
             scand's, so it was left)",
            staging.display(),
            done.left.join(", ")
        ))),
    }
}

/// The entries of `model` in `staging`, from `cand`.
fn build_entries(
    model: &PinnedModel,
    cand: &Candidate,
    staging: &Path,
    ops: Ops,
) -> Result<Vec<Entry>, ReferError> {
    let dest_err = |path: &Path, e: &dyn std::fmt::Display| {
        ReferError::Dest(format!("{}: {e}", path.display()))
    };
    let staging_dev = fs::metadata(staging)
        .map_err(|e| dest_err(staging, &e))?
        .dev();
    let mut entries = Vec::with_capacity(model.files.len());
    for file in &model.files {
        let found = cand.dir.join(&file.path);
        let dst = staging.join(&file.path);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| dest_err(parent, &e))?;
        }
        let source = |why: String| ReferError::Source(format!("{} {why}", file.path));
        let resolved = found.canonicalize().map_err(|e| source(e.to_string()))?;
        let meta = fs::metadata(&resolved).map_err(|e| source(e.to_string()))?;
        let cloned = meta.dev() == staging_dev && (ops.clone)(&resolved, &dst).is_ok();
        if cloned && !matches!((ops.shares)(&resolved, &dst, file.size), Ok(true)) {
            // Not shown to share storage: never keep a second copy.
            fs::remove_file(&dst).map_err(|e| dest_err(&dst, &e))?;
        } else if cloned {
            let identity = folder::verify_file(&dst, file.size, &file.sha256).map_err(source)?;
            entries.push(Entry {
                how: How::Clone,
                identity,
                target: None,
            });
            continue;
        }
        let hashed = folder::verify_file(&found, file.size, &file.sha256).map_err(source)?;
        std::os::unix::fs::symlink(&found, &dst).map_err(|e| dest_err(&dst, &e))?;
        // The link must lead to the file that was hashed.
        let linked = File::open(&dst)
            .and_then(|f| f.metadata())
            .map(|m| pin::Identity::of(&m));
        if linked.ok() != Some(hashed) {
            return Err(source("changed while it was being linked".to_owned()));
        }
        entries.push(Entry {
            how: How::Link,
            identity: hashed,
            target: Some(found),
        });
    }
    Ok(entries)
}

/// scand's own folder for `model`, if it verifies: how its entries refer
/// to the files, and their identities. Notes why it does not.
fn own_copy(
    model: &PinnedModel,
    dir: &Path,
    notes: &mut Vec<String>,
) -> Result<Option<Vec<Entry>>, String> {
    match fs::symlink_metadata(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
        // A link or a file there: neither used nor replaced (the message).
        Ok(m) if !m.is_dir() => return folder::check_replaceable(dir, model).map(|()| None),
        Ok(_) => {}
    }
    let identities = match folder::verify_dir(dir, model) {
        Ok(ids) => ids,
        Err(why) => {
            notes.push(format!("{}: {why}", Place::Own.describe()));
            return Ok(None);
        }
    };
    let record = folder::read_record(dir);
    let entries = model
        .files
        .iter()
        .zip(identities)
        .map(|(f, identity)| {
            let path = dir.join(&f.path);
            // scand's only while the record proves it: the recorded kind,
            // identity (and a link's target); a file replaced by hand, or an
            // entry of the earlier record format, is the owner's from now on
            // (used, since it verified, and kept by an uninstall).
            let proven = fs::symlink_metadata(&path).is_ok_and(|meta| {
                folder::made_by_scand(dir, model, &f.path, &meta, record.as_ref())
            });
            let link = fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink());
            let how = match folder::recorded_how(record.as_ref(), &f.path) {
                Some(How::Link) if link && proven => How::Link,
                Some(How::Clone) if !link && proven => How::Clone,
                _ => How::Own,
            };
            let target = (how == How::Link)
                .then(|| fs::read_link(&path).ok())
                .flatten();
            Entry {
                how,
                identity,
                target,
            }
        })
        .collect();
    Ok(Some(entries))
}

/// Find `model` and, unless `dry_run`, refer to it from scand's folder.
/// Each copy looked at that did not count is noted, with why.
///
/// # Errors
/// scand's folder cannot be used or changed (never "not found": that is
/// [`Outcome::Missing`]).
fn find(
    model: &PinnedModel,
    paths: &Paths,
    dry_run: bool,
    ops: Ops,
    notes: &mut Vec<String>,
) -> Result<Outcome, String> {
    let own = paths.models.join(&model.name);
    if let Some(entries) = own_copy(model, &own, notes)? {
        let (place, source) = folder::read_record(&own)
            .filter(|r| r["revision"] == model.revision.as_str())
            .and_then(|r| {
                Some((
                    Place::from_key(r["place"].as_str()?)?,
                    PathBuf::from(r["source"].as_str()?),
                ))
            })
            .unwrap_or((Place::Own, own.clone()));
        // The record is written only if it says something else now (a
        // copy verified again as it was is left as it is).
        let changed = !dry_run
            && folder::update_record(&own, &folder::record_json(model, place, &source, &entries))?;
        return Ok(Outcome::Ready {
            place,
            source,
            hows: entries.iter().map(|e| e.how).collect(),
            changed,
        });
    }
    // Whatever is found must be able to replace what is there.
    folder::check_replaceable(&own, model)?;
    for cand in candidates(model, paths) {
        if fs::symlink_metadata(&cand.dir).is_err() {
            continue;
        }
        if let Err(why) = check_sizes(&cand.dir, model) {
            notes.push(format!("{}: {why}", cand.describe()));
            continue;
        }
        if dry_run {
            if let Err(why) = folder::verify_dir(&cand.dir, model) {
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
            return Ok(Outcome::Found {
                place: cand.place,
                source: cand.dir,
                hows,
            });
        }
        match refer(model, &cand, &paths.models, ops) {
            Ok(hows) => {
                return Ok(Outcome::Ready {
                    place: cand.place,
                    source: cand.dir,
                    hows,
                    changed: true,
                });
            }
            Err(ReferError::Source(why)) => notes.push(format!("{}: {why}", cand.describe())),
            Err(ReferError::Dest(why)) => {
                return Err(format!(
                    "{} could not be made from {}: {why}",
                    own.display(),
                    cand.describe()
                ));
            }
        }
    }
    Ok(Outcome::Missing)
}

/// How the entries of scand's folder `dir` refer to the model now: a link
/// is a link; a file is a clone if the record says so, else its own.
fn current_hows(dir: &Path, model: &PinnedModel) -> Vec<How> {
    let record = folder::read_record(dir);
    model
        .files
        .iter()
        .map(|f| {
            let entry = dir.join(&f.path);
            if fs::symlink_metadata(&entry).is_ok_and(|m| m.file_type().is_symlink()) {
                How::Link
            } else if folder::recorded_how(record.as_ref(), &f.path) == Some(How::Clone) {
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
/// ancestor); `None` if the system does not say.
pub(crate) fn free_space(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|p| p.exists())?;
    let stat = rustix::fs::statvfs(existing).ok()?;
    Some(stat.f_bavail.saturating_mul(stat.f_frsize))
}

/// Make scand's model folder (owner only, and its parent).
fn make_models_dir(models: &Path) -> Result<(), String> {
    let uid = crate::publish::current_uid();
    if let Some(support) = models.parent() {
        crate::publish::ensure_private_dir(support, uid)
            .map_err(|e| format!("{}: {e}", support.display()))?;
    }
    crate::publish::ensure_private_dir(models, uid)
        .map_err(|e| format!("{}: {e}", models.display()))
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
            if hows.contains(&How::Clone) {
                "APFS clones where the volume makes them (checked when they are made), else \
                 symbolic links"
            } else {
                "symbolic links"
            }
        ),
        Outcome::Rebuildable => format!(
            "  {:7} {}: every file is in the hub cache and verifies: its snapshot would be \
             rebuilt, without a download",
            model.name,
            model.label()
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
    /// What the commands named in hints take ([`home_arg`]).
    pub home_arg: &'a str,
}

/// The terminal question, or the tests' answer.
pub(crate) type Ask<'a> = dyn FnMut(&str, &mut dyn Write) -> bool + 'a;

/// Refuse a Hugging Face cache inside scand's model folder: a download
/// there would be inside the folders scand replaces and removes.
fn check_caches(paths: &Paths) -> Result<(), String> {
    let models = fs::canonicalize(&paths.models).ok();
    for cache in &paths.hub {
        let resolved = fs::canonicalize(cache).ok();
        let inside = cache.starts_with(&paths.models)
            || matches!((&resolved, &models), (Some(c), Some(m)) if c.starts_with(m));
        if inside {
            return Err(format!(
                "the Hugging Face cache {} is inside scand's model folder {}, which scand \
                 manages: point HF_HUB_CACHE or HF_HOME elsewhere",
                cache.display(),
                paths.models.display()
            ));
        }
    }
    Ok(())
}

/// Find, verify and refer to every model of `step`; rebuild a hub
/// snapshot whose files are all there; download those found nowhere if
/// allowed. Returns each model's outcome, in manifest order.
///
/// # Errors
/// scand's folder cannot be used or changed, a cache holds a conflicting
/// file, upstream is gone or changed, the network failed, there is not
/// enough space, or the download was interrupted. Every error but a failed
/// download is found before anything is asked or fetched. Nothing that was
/// already there is lost.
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
        Some(folder::lock(&paths.home)?)
    };
    check_caches(paths)?;
    if dry_run {
        // A dry run makes nothing, but says what an install would refuse.
        if let Some(support) = paths.models.parent() {
            folder::owned_dir(support)?;
        }
        folder::owned_dir(&paths.models)?;
    } else {
        make_models_dir(&paths.models)?;
    }
    let _ = writeln!(
        out,
        "Models (pinned in models.json; checking their SHA-256, about {}):",
        gb(models.iter().map(PinnedModel::size).sum())
    );
    let _ = out.flush();
    // The models are independent: each is searched and hashed on its own
    // thread (the hashing of about 1 GB per model dominates).
    let found: Vec<(Result<Outcome, String>, Vec<String>)> = std::thread::scope(|s| {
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
            .zip(models)
            .map(|(h, m)| {
                h.join().unwrap_or_else(|_| {
                    (
                        Err(format!(
                            "the search for the {} model failed (an internal error)",
                            m.name
                        )),
                        Vec::new(),
                    )
                })
            })
            .collect()
    });
    let mut outcomes = Vec::with_capacity(found.len());
    let mut errors = Vec::new();
    for (model, (outcome, notes)) in models.iter().zip(found) {
        let dir = paths.models.join(&model.name);
        match outcome {
            Ok(outcome) => {
                let _ = writeln!(out, "{}", outcome_line(model, &outcome, &dir));
                outcomes.push(outcome);
            }
            Err(why) => {
                let _ = writeln!(out, "  {:7} {}: stopped: {why}", model.name, model.label());
                errors.push(why);
                outcomes.push(Outcome::Missing);
            }
        }
        for note in notes {
            let _ = writeln!(out, "          not used: {note}");
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("; "));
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
        home_arg,
    } = *step;
    let cache = &paths.hub[0];
    let to_fetch = rebuild_complete(step, missing, outcomes, out)?;
    if to_fetch.is_empty() {
        return Ok(());
    }
    let total: u64 = to_fetch.iter().map(|(_, n)| n).sum();
    let _ = writeln!(
        out,
        "To download from {HUB} at the pinned revisions: {} into {}{}",
        gb(total),
        cache.display(),
        if dry_run { " (dry run: not done)" } else { "" }
    );
    match free_space(cache) {
        Some(free) if free < total.saturating_add(SPACE_MARGIN) => {
            return Err(format!(
                "not enough free space for the download: {} needed (and {} to spare), {} free \
                 on the volume of {}",
                gb(total),
                gb(SPACE_MARGIN),
                gb(free),
                cache.display()
            ));
        }
        Some(_) => {}
        None => {
            let _ = writeln!(
                out,
                "  (the free space on the volume of {} could not be found out; each file is \
                 checked again before it is fetched)",
                cache.display()
            );
        }
    }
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
            "warning: the engines cannot start without their models; {} again to download \
             them, or put them in LM Studio first",
            fix(home_arg)
        );
        return Ok(());
    }
    // Starting a large file again from zero is more than was agreed to: it
    // is asked again (`--yes` agreed in advance; `--no-download` cannot get
    // here).
    let mut again = |question: &str, out: &mut dyn Write| match download {
        Download::Yes => true,
        Download::No => false,
        Download::Ask => ask(question, out),
    };
    for (i, _) in to_fetch {
        let model = &models[i];
        hub::check_upstream(model, fetch)?;
        let snapshot = hub::download(cache, model, fetch, out, &mut again)?;
        outcomes[i] = refer_to(model, snapshot, &paths.models, ops)?;
        let _ = writeln!(
            out,
            "{}",
            outcome_line(model, &outcomes[i], &paths.models.join(&model.name))
        );
    }
    Ok(())
}

/// Of the models at `missing`, those whose every blob is in the first hub
/// cache and verifies get their snapshot rebuilt and are referred to: no
/// network, nothing to agree to (a dry run says so). Returns the others,
/// with the bytes each still needs.
fn rebuild_complete(
    step: &Step<'_>,
    missing: &[usize],
    outcomes: &mut [Outcome],
    out: &mut dyn Write,
) -> Result<Vec<(usize, u64)>, String> {
    let Step {
        models,
        paths,
        dry_run,
        ops,
        ..
    } = *step;
    let cache = &paths.hub[0];
    let plans = missing
        .iter()
        .map(|&i| hub::plan(cache, &models[i]))
        .collect::<Result<Vec<_>, String>>()?;
    let mut to_fetch = Vec::new();
    for (&i, plan) in missing.iter().zip(&plans) {
        let model = &models[i];
        if !plan.complete() {
            to_fetch.push((i, plan.to_fetch(model)));
        } else if dry_run {
            let _ = writeln!(
                out,
                "  {:7} every file is in {} and verifies: its snapshot would be rebuilt, \
                 without a download",
                model.name,
                cache.display()
            );
            outcomes[i] = Outcome::Rebuildable;
        } else {
            let snapshot = hub::publish(cache, model, out)?;
            outcomes[i] = refer_to(model, snapshot, &paths.models, ops)?;
            let _ = writeln!(
                out,
                "{} (its snapshot rebuilt from the cache's files)",
                outcome_line(model, &outcomes[i], &paths.models.join(&model.name))
            );
        }
    }
    Ok(to_fetch)
}

/// Refer to `model` through the hub snapshot `snapshot` (just made or
/// rebuilt): any failure is an error.
fn refer_to(
    model: &PinnedModel,
    snapshot: PathBuf,
    models: &Path,
    ops: Ops,
) -> Result<Outcome, String> {
    let cand = Candidate {
        place: Place::HubCache,
        dir: snapshot,
    };
    let hows = refer(model, &cand, models, ops).map_err(|e| match e {
        ReferError::Source(why) | ReferError::Dest(why) => {
            format!("{}: {why}", cand.describe())
        }
    })?;
    Ok(Outcome::Ready {
        place: Place::HubCache,
        source: cand.dir,
        hows,
        changed: true,
    })
}

/// What the model step of `scand install` is asked.
#[derive(Debug, Clone, Copy)]
pub struct InstallStep<'a> {
    pub home: &'a Path,
    /// The pinned models: the compiled manifest ([`pinned`]), or the
    /// tests' own.
    pub models: &'a [PinnedModel],
    /// Whether the hub cache's environment variables are read (not with
    /// `--home`, nor in the tests).
    pub use_env: bool,
    /// What the commands named in hints take ([`home_arg`]).
    pub home_arg: &'a str,
    pub download: Download,
    pub dry_run: bool,
}

/// The model step of `scand install`: [`provision`] with `curl` and the
/// terminal. `needed`: the models that the configured readers load from
/// scand's folder; one of them still not ready afterwards stops the install
/// (a dry run says so instead). Returns whether scand's model folder was
/// changed (made, or a model in it made or its record written), and in a
/// dry run the needed models an install would provide and that are not in
/// scand's folder yet: found and verified elsewhere, rebuilt from the hub
/// cache, or downloaded unless the download is refused ([`Download::No`]).
///
/// # Errors
/// As [`provision`], or a needed model is not ready.
pub fn install_step(
    asked: &InstallStep<'_>,
    needed: &[&str],
    out: &mut dyn Write,
) -> Result<Provisioned, String> {
    let paths = if asked.use_env {
        Paths::from_env(asked.home, &|name| std::env::var_os(name))
    } else {
        Paths::below(asked.home)
    };
    let step = Step {
        models: asked.models,
        paths: &paths,
        download: asked.download,
        dry_run: asked.dry_run,
        ops: Ops::REAL,
        home_arg: asked.home_arg,
    };
    let existed = fs::symlink_metadata(&paths.models).is_ok();
    let outcomes = provision(&step, &mut Curl::system(), &mut ask_terminal, out)?;
    let changed = !asked.dry_run
        && (!existed
            || outcomes
                .iter()
                .any(|o| matches!(o, Outcome::Ready { changed: true, .. })));
    require(asked.models, &outcomes, needed, asked.dry_run, out)?;
    let provided = if asked.dry_run {
        would_provide(asked.models, &outcomes, needed, asked.download)
    } else {
        Vec::new()
    };
    Ok(Provisioned { changed, provided })
}

/// Of a dry run's `outcomes` (one per model of `models`), the models in
/// `needed` that an install would provide and that are not in scand's
/// folder yet: found and verified elsewhere, rebuilt from the hub cache, or
/// downloaded unless `download` is [`Download::No`] (the dry run has said
/// that an install asks first, or stops without consent).
fn would_provide(
    models: &[PinnedModel],
    outcomes: &[Outcome],
    needed: &[&str],
    download: Download,
) -> Vec<Provided> {
    models
        .iter()
        .zip(outcomes)
        .filter(|(m, _)| needed.contains(&m.name.as_str()))
        .filter_map(|(m, outcome)| {
            let source = match outcome {
                Outcome::Found { source, .. } => Some(source.clone()),
                Outcome::Rebuildable => None,
                Outcome::Missing if download != Download::No => None,
                Outcome::Ready { .. } | Outcome::Missing => return None,
            };
            Some(Provided {
                name: m.name.clone(),
                source,
            })
        })
        .collect()
}

/// Fail if a model in `needed` is [`Outcome::Missing`] (a dry run only
/// says so).
fn require(
    models: &[PinnedModel],
    outcomes: &[Outcome],
    needed: &[&str],
    dry_run: bool,
    out: &mut dyn Write,
) -> Result<(), String> {
    let absent: Vec<&str> = models
        .iter()
        .zip(outcomes)
        .filter(|(m, o)| **o == Outcome::Missing && needed.contains(&m.name.as_str()))
        .map(|(m, _)| m.name.as_str())
        .collect();
    if absent.is_empty() {
        return Ok(());
    }
    let readers = absent
        .iter()
        .map(|n| format!("engine:{n}"))
        .collect::<Vec<_>>()
        .join(" and ");
    if dry_run {
        let _ = writeln!(
            out,
            "An install would stop here unless the download is agreed to: the configured \
             readers {readers} need their model in scand's model folder."
        );
        return Ok(());
    }
    Err(format!(
        "the configured readers {readers} need their model in scand's model folder, and it is \
         not ready (see above); the programs, the configuration and the service were not \
         changed (a model made ready above stays). Run the install again and agree to the \
         download (or pass --yes), put a copy of the pinned files in LM Studio, or name another \
         model folder in the reader (engine:<name>#/path)"
    ))
}

/// The record's pinned set of `model`, for the load-time check.
fn pin_of(model: &PinnedModel) -> pin::Pin {
    pin::Pin {
        name: model.name.clone(),
        repo: model.repo.clone(),
        revision: model.revision.clone(),
        files: model
            .files
            .iter()
            .map(|f| pin::PinFile {
                path: f.path.clone(),
                size: f.size,
                sha256: f.sha256.clone(),
            })
            .collect(),
    }
}

/// What scand's folder holds of `model`, checked cheaply (entries, link
/// targets, sizes, and each file's identity against what the install
/// verified, as the engines check it) or, with `verify`, by SHA-256 too.
/// One line; the commands it names take `home_arg` ([`home_arg`]).
#[must_use]
pub fn model_status(home: &Path, model: &PinnedModel, verify: bool, home_arg: &str) -> String {
    let dir = models_dir(home).join(&model.name);
    let name = format!("{:7}", model.name);
    let fix = fix(home_arg);
    match fs::symlink_metadata(&dir) {
        Err(_) => return format!("  {name} missing: {fix}"),
        Ok(m) if !m.is_dir() => {
            return format!(
                "  {name} broken: {} is not a folder (a symbolic link or a file), which scand \
                 does not use; remove it and {fix}",
                dir.display()
            );
        }
        Ok(_) => {}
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
    if problems.is_empty()
        && let Err(why) = pin::ModelFiles::check(&dir, &pin_of(model))
    {
        problems.push(why);
    }
    if !problems.is_empty() {
        let hint = if dangling {
            " (an external disk that is not attached, or files moved or deleted)"
        } else {
            ""
        };
        return format!(
            "  {name} broken: {}{hint}; {fix} to repair",
            problems.join("; ")
        );
    }
    let record = folder::read_record(&dir);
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
        match folder::verify_dir(&dir, model) {
            Ok(_) => "SHA-256 checked now".to_owned(),
            Err(why) => return format!("  {name} broken: {why}; {fix} to repair"),
        }
    } else {
        match record.as_ref().and_then(|r| r["verified"].as_str()) {
            Some(when) => format!("SHA-256 checked at install, {when}"),
            None => format!("SHA-256 not checked (scand status --verify{home_arg})"),
        }
    };
    format!(
        "  {name} ready: {}{source}; the files are the ones verified; {checked}",
        describe_hows(&hows)
    )
}

/// The models' part of `scand status` and `scand doctor`; the commands its
/// hints name take `home_arg` ([`home_arg`]).
pub fn report(home: &Path, verify: bool, home_arg: &str, out: &mut dyn Write) {
    report_models(pinned(), home, verify, home_arg, out);
}

fn report_models(
    models: &[PinnedModel],
    home: &Path,
    verify: bool,
    home_arg: &str,
    out: &mut dyn Write,
) {
    let _ = writeln!(out, "Models:        {}", models_dir(home).display());
    for model in models {
        let _ = writeln!(out, "{}", model_status(home, model, verify, home_arg));
    }
}

/// The command lock of `home` (`~/Library/Caches/scand/.scand-command.lock`,
/// not waiting): taken first by `scand install` (not a dry run) and `scand
/// uninstall` and held to the end, so that the two never run at the same
/// time, nor two of either. It comes before the model lock, which comes
/// before the service's locks (see `crate::install`, "Locks").
///
/// # Errors
/// Another install or uninstall holds it ("another scand install or
/// uninstall is running"), or its file cannot be opened.
pub fn command_lock(home: &Path) -> Result<File, String> {
    try_command_lock(home).map_err(LockError::into_message)
}

/// [`command_lock`], telling contention ([`LockError::Busy`]: an install or
/// uninstall runs) from a lock that cannot be taken at all
/// ([`LockError::Failed`]). The service's self-uninstall does nothing
/// destructive in either case, and says which.
///
/// # Errors
/// As above.
pub fn try_command_lock(home: &Path) -> Result<File, LockError> {
    folder::take_lock(home, folder::COMMAND_LOCK_FILE)
}

/// The start of `scand uninstall`, after its folder check (which refuses
/// a support or model folder that is not a real folder of this user, one
/// check for install and uninstall) and the command lock: take the model
/// lock for the whole uninstall (not in a dry run; a missing support folder
/// is no reason to skip it: an install may be about to make it). The model
/// lock comes before the service's locks (see `crate::install`, "Locks").
///
/// # Errors
/// An install or uninstall runs, or the lock cannot be opened.
pub fn begin_uninstall(home: &Path, dry_run: bool) -> Result<Option<File>, String> {
    if dry_run {
        return Ok(None);
    }
    folder::lock(home).map(Some)
}

/// Whether the model lock of `home` is free now (taken and let go at once).
#[cfg(test)]
pub(crate) fn model_lock_free(home: &Path) -> bool {
    folder::lock(home).is_ok()
}

/// The models' part of `scand uninstall`: what is scand's in its model
/// folder goes (its clones and links, its records and its staging folders;
/// never what a link points to, a file put there by hand, LM Studio's
/// folders or a Hugging Face cache), then the folder if it is then empty.
/// What is left is listed. Call [`begin_uninstall`] first.
///
/// # Errors
/// A folder is not scand's to change, or a removal failed.
pub fn uninstall(home: &Path, dry_run: bool, out: &mut dyn Write) -> Result<(), String> {
    uninstall_models(pinned(), home, dry_run, true, out)
}

/// [`uninstall`] for the models `pinned` (the tests' own in the tests).
/// `leftovers`: whether staging folders an earlier run left are cleaned too
/// (the service's self-uninstall, which runs unattended, keeps them).
pub(crate) fn uninstall_models(
    pinned: &[PinnedModel],
    home: &Path,
    dry_run: bool,
    leftovers: bool,
    out: &mut dyn Write,
) -> Result<(), String> {
    let models = models_dir(home);
    let support = models.parent().unwrap_or(&models).to_path_buf();
    crate::fsguard::no_link_components(&models)?;
    if !folder::owned_dir(&support)? || !folder::owned_dir(&models)? {
        return Ok(());
    }
    let mut kept = Vec::new();
    let mut names: Vec<String> = fs::read_dir(&models)
        .map_err(|e| format!("{}: {e}", models.display()))?
        .map(|e| {
            e.map(|e| e.file_name().to_string_lossy().into_owned())
                .map_err(|e| format!("{}: {e}", models.display()))
        })
        .collect::<Result<_, _>>()?;
    names.sort();
    for name in names {
        let path = models.join(&name);
        let meta = fs::symlink_metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let model = pinned.iter().find(|m| m.name == name);
        let staging = folder::staging_of(&name, pinned);
        let done = match (model, staging) {
            (Some(model), _) if meta.is_dir() => {
                if dry_run {
                    folder::Removal {
                        removed: Vec::new(),
                        left: folder::not_scands(&path, model)?,
                    }
                } else {
                    folder::remove_folder(&path, model)?
                }
            }
            (None, Some(_)) if folder::is_marked(&path) && !leftovers => {
                kept.push(format!(
                    "{} (a staging folder an earlier install left; `scand uninstall` removes \
                     what in it is proven scand's)",
                    path.display()
                ));
                continue;
            }
            (None, Some(model)) if folder::is_marked(&path) => {
                if dry_run {
                    folder::Removal::default()
                } else {
                    folder::remove_staging(&path, model)?
                }
            }
            _ => {
                kept.push(format!("{} (not scand's)", path.display()));
                continue;
            }
        };
        if model.is_some() || !done.removed.is_empty() {
            let what = if done.removed.is_empty() {
                if dry_run {
                    "what the record proves is scand's".to_owned()
                } else {
                    "nothing proven to be scand's".to_owned()
                }
            } else {
                done.removed.join(", ")
            };
            let _ = writeln!(
                out,
                "  removed from {}: {what} (scand's clones and links, and its record; the files \
                 they came from are not touched)",
                path.display()
            );
        }
        if !done.left.is_empty() {
            kept.push(format!(
                "{} (not proven to be scand's, so kept: {})",
                path.display(),
                done.left.join(", ")
            ));
        }
    }
    if !dry_run {
        folder::remove_empty(&models)?;
    }
    if !kept.is_empty() {
        let _ = writeln!(out, "  kept, in scand's model folder:");
        for k in kept {
            let _ = writeln!(out, "    {k}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
