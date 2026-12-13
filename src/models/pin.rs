//! The check, when an engine loads its model, that scand's model folder
//! still holds the files `scand install` verified.
//!
//! This file is compiled into `scand` and, through `#[path]`, into both
//! engine crates (`engine/paddle`, `engine/ovis`), so that the record the
//! install writes and the check the engines make cannot drift apart. It
//! uses only `std` and `serde_json`, and no `unsafe`.
//!
//! `scand install` hashes every pinned file of a model (`models.json`) and
//! writes in the model folder a record, [`RECORD`]: the repository, the
//! revision, and for each file its SHA-256 and its [`Identity`] when it was
//! hashed: size, modification time, device and inode of the file that was
//! opened (for a symbolic link, of its target), taken from the descriptor
//! that was hashed.
//!
//! An engine that loads from scand's model folder ([`scand_folder`],
//! however the folder is named on its command line) opens each pinned file
//! once, compares the identity of each opened descriptor (`fstat`, no
//! hashing) and the record with the compiled manifest, and then loads from
//! those same descriptors ([`ModelFiles`]). A file replaced, rewritten or
//! touched since the install, a record of another revision, or no record at
//! all is refused with the fix, `./install.sh`. Full hashing stays in
//! `scand install` and `scand status --verify`. Another folder
//! (`engine:<name>#/path`, `PADDLE_MODEL_DIR`, `OVIS_MODEL_DIR`) is loaded
//! as it is: naming one opts out of the pin.
//!
//! The check guards against accidents and stale state: a file changed in
//! place, a link whose target was replaced, an install of another revision.
//! It is not a defence against a program of the same user that rewrites a
//! file and then restores its size and modification time.

use std::fs::{self, File, Metadata};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

/// The manifest of pinned models, as compiled in.
pub const MANIFEST: &str = include_str!("../../models.json");

/// The record in a model folder of what was verified.
pub const RECORD: &str = ".scand-source.json";

/// scand's model folder below the home folder.
pub const MODELS_RELATIVE: &str = "Library/Application Support/scand/models";

/// The fix named wherever a model is missing or not the verified one.
pub const FIX: &str = "run ./install.sh in the scand checkout";

/// The format of [`RECORD`] that this code reads and writes.
pub const RECORD_FORMAT: u64 = 2;

/// The largest record read.
pub const RECORD_LIMIT: u64 = 1 << 20;

/// What identifies the bytes of one opened file without reading them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Identity {
    pub size: u64,
    pub dev: u64,
    pub ino: u64,
    pub mtime: i64,
    pub mtime_nsec: i64,
}

impl Identity {
    /// The identity in `meta` (of an opened descriptor: `File::metadata`).
    #[must_use]
    pub fn of(meta: &Metadata) -> Self {
        Self {
            size: meta.size(),
            dev: meta.dev(),
            ino: meta.ino(),
            mtime: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
        }
    }

    /// The fields as they are written in the record.
    #[must_use]
    pub fn to_json(self) -> Value {
        json!({
            "size": self.size,
            "dev": self.dev,
            "ino": self.ino,
            "mtime": self.mtime,
            "mtime_nsec": self.mtime_nsec,
        })
    }

    /// The identity in a record's entry, if it has every field.
    #[must_use]
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            size: v["size"].as_u64()?,
            dev: v["dev"].as_u64()?,
            ino: v["ino"].as_u64()?,
            mtime: v["mtime"].as_i64()?,
            mtime_nsec: v["mtime_nsec"].as_i64()?,
        })
    }
}

/// One pinned file, as the check needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// One pinned model, as the check needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pin {
    pub name: String,
    pub repo: String,
    pub revision: String,
    pub files: Vec<PinFile>,
}

/// The model `name` of the compiled manifest (`scand`'s tests check the
/// manifest itself in full).
///
/// # Errors
/// The manifest has no such model, or a field is missing.
pub fn pinned(name: &str) -> Result<Pin, String> {
    let v: Value = serde_json::from_str(MANIFEST).map_err(|e| format!("models.json: {e}"))?;
    let model = v["models"]
        .as_array()
        .and_then(|list| list.iter().find(|m| m["name"] == name))
        .ok_or_else(|| format!("models.json pins no model named {name}"))?;
    let text = |v: &Value, key: &str| {
        v[key]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| format!("models.json: {name}: no {key}"))
    };
    let files = model["files"]
        .as_array()
        .ok_or_else(|| format!("models.json: {name}: no files"))?
        .iter()
        .map(|f| {
            Ok(PinFile {
                path: text(f, "path")?,
                size: f["size"]
                    .as_u64()
                    .ok_or_else(|| format!("models.json: {name}: no size"))?,
                sha256: text(f, "sha256")?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Pin {
        name: name.to_owned(),
        repo: text(model, "repo")?,
        revision: text(model, "revision")?,
        files,
    })
}

/// scand's model folder for the engine `name` below `$HOME`; `None` without
/// a home (an empty or relative `HOME` is none).
#[must_use]
pub fn scand_folder(name: &str) -> Option<PathBuf> {
    let home = PathBuf::from(std::env::var_os("HOME")?);
    home.is_absolute()
        .then(|| home.join(MODELS_RELATIVE).join(name))
}

/// Whether `dir` and `folder` are the same folder (both resolved); `false`
/// if either cannot be resolved.
#[must_use]
pub fn same_folder(dir: &Path, folder: &Path) -> bool {
    match (fs::canonicalize(dir), fs::canonicalize(folder)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Why the model in `dir` is refused, with the fix.
fn refused(dir: &Path, why: &str) -> String {
    format!(
        "the model in {} is not the one the install verified: {why}; {FIX}",
        dir.display()
    )
}

/// The record in `dir`: a regular file (not a link) of at most
/// [`RECORD_LIMIT`] bytes, in JSON.
///
/// # Errors
/// There is none, or it cannot be read; why, in words.
pub fn read_record(dir: &Path) -> Result<Value, String> {
    let path = dir.join(RECORD);
    let meta = match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(format!("it has no record of a verification ({RECORD})"));
        }
        Err(e) => return Err(format!("{RECORD}: {e}")),
        Ok(m) => m,
    };
    if !meta.is_file() || meta.len() > RECORD_LIMIT {
        return Err(format!(
            "{RECORD} is not a regular file of at most {RECORD_LIMIT} bytes"
        ));
    }
    let bytes = fs::read(&path).map_err(|e| format!("{RECORD}: {e}"))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{RECORD}: {e}"))
}

/// Whether `record` says that the files of `pin` were verified: this
/// format, the pinned repository and revision, and exactly the pinned files,
/// each with its pinned size and SHA-256 and an identity.
///
/// # Errors
/// What differs, in words.
pub fn check_record(record: &Value, pin: &Pin) -> Result<(), String> {
    if record["format"].as_u64() != Some(RECORD_FORMAT) {
        return Err(format!("{RECORD} is from another version of scand"));
    }
    if record["repo"] != pin.repo.as_str() || record["revision"] != pin.revision.as_str() {
        return Err(format!(
            "it was verified as {}@{}, and the pinned model is {}@{}",
            record["repo"].as_str().unwrap_or("?"),
            record["revision"].as_str().unwrap_or("?"),
            pin.repo,
            pin.revision
        ));
    }
    let files = record["files"]
        .as_object()
        .ok_or_else(|| format!("{RECORD} lists no files"))?;
    for f in &pin.files {
        let entry = files
            .get(&f.path)
            .ok_or_else(|| format!("{} was not verified", f.path))?;
        if entry["sha256"] != f.sha256.as_str() || entry["size"].as_u64() != Some(f.size) {
            return Err(format!(
                "{} was verified against another SHA-256 or size",
                f.path
            ));
        }
        if Identity::from_json(entry).is_none() {
            return Err(format!("{RECORD} has no identity for {}", f.path));
        }
    }
    if let Some(extra) = files
        .keys()
        .find(|k| !pin.files.iter().any(|f| &f.path == *k))
    {
        return Err(format!("{RECORD} lists {extra}, which is not pinned"));
    }
    Ok(())
}

/// A model's pinned files, each opened once; the engines load from these
/// descriptors.
#[derive(Debug)]
pub struct ModelFiles {
    dir: PathBuf,
    files: Vec<(String, File)>,
    checked: bool,
}

impl ModelFiles {
    /// Open the pinned files of the engine `name` in `dir`, checked against
    /// the record if `dir` is scand's model folder ([`scand_folder`]).
    ///
    /// # Errors
    /// A file is missing or not a regular file, or (scand's folder) the
    /// check failed: the message names the fix.
    pub fn open(dir: &Path, name: &str) -> Result<Self, String> {
        let pin = pinned(name)?;
        let checked = scand_folder(name).is_some_and(|f| same_folder(dir, &f));
        Self::open_pinned(dir, &pin, checked)
    }

    /// Open the files of `pin` in `dir`; with `checked`, compare each
    /// opened descriptor with the record.
    ///
    /// # Errors
    /// As [`ModelFiles::open`].
    pub fn open_pinned(dir: &Path, pin: &Pin, checked: bool) -> Result<Self, String> {
        Self::open_inner(dir, pin, checked).map_err(|(why, from_check)| {
            if from_check { refused(dir, &why) } else { why }
        })
    }

    /// The check of [`ModelFiles::open_pinned`] alone, for `scand status`:
    /// why the files in `dir` are not those the record says were verified.
    ///
    /// # Errors
    /// Why, in words (without the fix).
    pub fn check(dir: &Path, pin: &Pin) -> Result<(), String> {
        Self::open_inner(dir, pin, true)
            .map(drop)
            .map_err(|(why, _)| why)
    }

    /// [`ModelFiles::open_pinned`]; an error says whether the check (not
    /// the opening) failed.
    fn open_inner(dir: &Path, pin: &Pin, checked: bool) -> Result<Self, (String, bool)> {
        let record = if checked {
            let record = read_record(dir).map_err(|why| (why, true))?;
            check_record(&record, pin).map_err(|why| (why, true))?;
            Some(record)
        } else {
            None
        };
        let mut files = Vec::with_capacity(pin.files.len());
        for f in &pin.files {
            let path = dir.join(&f.path);
            let file = File::open(&path).map_err(|e| match &record {
                Some(_) => (format!("{}: {e}", f.path), true),
                None => (format!("{}: {e}", path.display()), false),
            })?;
            let meta = file
                .metadata()
                .map_err(|e| (format!("{}: {e}", path.display()), false))?;
            if !meta.is_file() {
                return Err((format!("{} is not a regular file", path.display()), false));
            }
            if let Some(record) = &record
                && Identity::from_json(&record["files"][&f.path]) != Some(Identity::of(&meta))
            {
                return Err((format!("{} changed since it was verified", f.path), true));
            }
            files.push((f.path.clone(), file));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            files,
            checked: record.is_some(),
        })
    }

    /// The folder the files were opened in.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Whether the files were checked against the record.
    #[must_use]
    pub fn checked(&self) -> bool {
        self.checked
    }

    /// The opened file `path`.
    ///
    /// # Errors
    /// `path` is not one of the pinned files.
    pub fn file(&self, path: &str) -> io::Result<&File> {
        self.files
            .iter()
            .find(|(p, _)| p == path)
            .map(|(_, f)| f)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{path} is not pinned")))
    }

    /// Every byte of the opened file `path` (read at offsets, so the
    /// descriptor's position does not matter).
    ///
    /// # Errors
    /// `path` is not pinned, or the read failed.
    pub fn read(&self, path: &str) -> io::Result<Vec<u8>> {
        let file = self.file(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        let mut bytes = vec![0_u8; len];
        file.read_exact_at(&mut bytes, 0).map_err(|e| {
            io::Error::new(e.kind(), format!("{}: {e}", self.dir.join(path).display()))
        })?;
        Ok(bytes)
    }
}
