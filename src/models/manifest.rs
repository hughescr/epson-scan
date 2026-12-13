//! The pinned models (`models.json` at the top of the checkout, compiled
//! in): for each engine, the Hugging Face repository, the commit its files
//! come from, and each file's size, SHA-256 and Hugging Face blob id.
//!
//! Every name and path is checked when the manifest is read, because each
//! becomes part of a path that is written to or a URL that is fetched: a
//! model name is lower-case letters, digits and `-`; a repository is
//! `owner/name`; a file path is relative, of `/`-separated parts made of
//! letters, digits, `.`, `_` and `-`, none of them `.` or `..`, none
//! beginning with `.scand-` (scand's own files), and no two paths the same
//! name or one the other's folder when case is ignored (as on a default
//! macOS volume).

use std::sync::OnceLock;

use serde_json::Value;

/// The manifest as compiled in (the same text the load-time check reads).
const MANIFEST: &str = super::pin::MANIFEST;

/// The start of the names of scand's own files in a model folder (the
/// record, its temporary copies, the staging marker): no pinned path part
/// may begin with it.
const RESERVED: &str = ".scand-";

/// One pinned file of a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedFile {
    /// Relative to the model folder.
    pub path: String,
    pub size: u64,
    /// Lower-case hex.
    pub sha256: String,
    /// The Hugging Face blob id, which names the file in a hub cache's
    /// `blobs/`: the SHA-256 for a file in Git LFS, else the git blob id.
    pub blob: String,
}

impl PinnedFile {
    /// Whether the file is in Git LFS upstream (its blob id is its SHA-256).
    #[must_use]
    pub fn is_lfs(&self) -> bool {
        self.blob == self.sha256
    }
}

/// One pinned model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedModel {
    /// The engine's name, and the name of its folder below scand's model
    /// folder.
    pub name: String,
    /// `owner/name` on Hugging Face.
    pub repo: String,
    /// The commit, 40 lower-case hex digits.
    pub revision: String,
    pub licence: String,
    pub files: Vec<PinnedFile>,
}

impl PinnedModel {
    /// The repository's owner and name.
    #[must_use]
    pub fn owner_and_name(&self) -> (&str, &str) {
        self.repo.split_once('/').unwrap_or(("", &self.repo))
    }

    /// The total size of its files.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// `owner/name@abcdef12`: the repository and the revision's first
    /// eight digits.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{}@{}", self.repo, &self.revision[..8])
    }
}

/// The compiled-in manifest.
///
/// # Panics
/// If `models.json` is not valid (a test checks that it is).
#[must_use]
pub fn pinned() -> &'static [PinnedModel] {
    static PINNED: OnceLock<Vec<PinnedModel>> = OnceLock::new();
    PINNED.get_or_init(|| parse(MANIFEST).unwrap_or_else(|e| panic!("models.json: {e}")))
}

/// The pinned model named `name`.
#[must_use]
pub fn model(name: &str) -> Option<&'static PinnedModel> {
    pinned().iter().find(|m| m.name == name)
}

fn is_hex(text: &str, len: usize) -> bool {
    text.len() == len
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_name_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')
}

/// A path part: not empty, not `.` or `..`, of [`is_name_char`] only.
fn is_part(part: &str) -> bool {
    !part.is_empty() && part != "." && part != ".." && part.bytes().all(is_name_char)
}

/// A relative path of [`is_part`]s.
#[must_use]
pub fn is_safe_path(path: &str) -> bool {
    !path.is_empty() && path.split('/').all(is_part)
}

fn text<'a>(v: &'a Value, key: &str, at: &str) -> Result<&'a str, String> {
    v[key]
        .as_str()
        .ok_or_else(|| format!("{at}: \"{key}\" is missing or not a string"))
}

fn parse_file(v: &Value, at: &str) -> Result<PinnedFile, String> {
    let path = text(v, "path", at)?;
    if !is_safe_path(path) {
        return Err(format!("{at}: unsafe file path {path:?}"));
    }
    if path
        .split('/')
        .any(|part| part.to_ascii_lowercase().starts_with(RESERVED))
    {
        return Err(format!(
            "{at}: {path:?} uses a name reserved for scand's own files ({RESERVED}*)"
        ));
    }
    let at = format!("{at}/{path}");
    let size = v["size"]
        .as_u64()
        .filter(|&s| s > 0)
        .ok_or_else(|| format!("{at}: \"size\" must be a positive integer"))?;
    let sha256 = text(v, "sha256", &at)?;
    if !is_hex(sha256, 64) {
        return Err(format!("{at}: \"sha256\" must be 64 lower-case hex digits"));
    }
    let blob = text(v, "blob", &at)?;
    if !(is_hex(blob, 40) || blob == sha256) {
        return Err(format!(
            "{at}: \"blob\" must be a git blob id (40 hex digits) or the file's SHA-256"
        ));
    }
    Ok(PinnedFile {
        path: path.to_owned(),
        size,
        sha256: sha256.to_owned(),
        blob: blob.to_owned(),
    })
}

fn parse_model(v: &Value) -> Result<PinnedModel, String> {
    let name = text(v, "name", "a model")?;
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err(format!("unsafe model name {name:?}"));
    }
    let repo = text(v, "repo", name)?;
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2 || !parts.iter().all(|p| is_part(p) && !p.starts_with('.')) {
        return Err(format!(
            "{name}: the repository must be owner/name, not {repo:?}"
        ));
    }
    let revision = text(v, "revision", name)?;
    if !is_hex(revision, 40) {
        return Err(format!(
            "{name}: \"revision\" must be a commit (40 lower-case hex digits)"
        ));
    }
    let licence = text(v, "licence", name)?;
    let files = v["files"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| format!("{name}: \"files\" must be a non-empty list"))?
        .iter()
        .map(|f| parse_file(f, name))
        .collect::<Result<Vec<_>, _>>()?;
    for (i, f) in files.iter().enumerate() {
        // Names compare without case, as on a default macOS volume; a file
        // may not also be another file's folder.
        let lower = f.path.to_ascii_lowercase();
        for g in &files[..i] {
            let other = g.path.to_ascii_lowercase();
            if other == lower {
                return Err(format!("{name}: {} and {} are one name", g.path, f.path));
            }
            if lower.starts_with(&format!("{other}/")) || other.starts_with(&format!("{lower}/")) {
                return Err(format!(
                    "{name}: {} and {} cannot both be files",
                    g.path, f.path
                ));
            }
        }
    }
    Ok(PinnedModel {
        name: name.to_owned(),
        repo: repo.to_owned(),
        revision: revision.to_owned(),
        licence: licence.to_owned(),
        files,
    })
}

/// Read a manifest.
///
/// # Errors
/// What is wrong with it.
pub fn parse(text: &str) -> Result<Vec<PinnedModel>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let models = v["models"]
        .as_array()
        .ok_or("\"models\" must be a list")?
        .iter()
        .map(parse_model)
        .collect::<Result<Vec<_>, _>>()?;
    for (i, m) in models.iter().enumerate() {
        if models[..i].iter().any(|n| n.name == m.name) {
            return Err(format!("the model {} is listed twice", m.name));
        }
    }
    Ok(models)
}
