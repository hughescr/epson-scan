//! Where the panel keeps what it collected (`private/corpus/panel/`):
//!
//! ```text
//! readings/<reader>/<page_id>.txt   the reader's raw output for the page
//! runs.jsonl                        one record per page and reader attempt
//! ```
//!
//! A record holds counts, sizes, timings, token counts and a status, never page
//! text. It is appended after its reading is in place, so the log is the
//! commit point: a reading without a record is redone. The latest record of a
//! page and reader decides what a later run does ([`Store::pending`]).
//! Folders are owner-only (0700) and files owner-only (0600).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

/// How a reader's attempt at a page ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Status {
    /// Text came back.
    Ok,
    /// The reader answered with nothing (or only whitespace).
    Empty,
    /// The model declined (a refusal stop reason, or a short reply that is a
    /// refusal rather than a transcription).
    Refused,
    /// The call failed (an error result, a crash, a cut-off reply, ...).
    Failed,
    /// The call ran out of time.
    Timeout,
}

impl Status {
    pub const ALL: [Self; 5] = [Self::Ok, Self::Empty, Self::Refused, Self::Failed, Self::Timeout];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Empty => "empty",
            Self::Refused => "refused",
            Self::Failed => "failed",
            Self::Timeout => "timeout",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.as_str() == s)
    }

    /// Whether the reading counts in the agreement report: text or a
    /// deliberate nothing.
    pub fn usable(self) -> bool {
        matches!(self, Self::Ok | Self::Empty)
    }
}

/// Token counts reported for a call (summed over a page's requests).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub input: u64,
    pub cache_creation: u64,
    pub cache_read: u64,
    pub output: u64,
}

impl Usage {
    pub fn add(&mut self, other: &Self) {
        self.input += other.input;
        self.cache_creation += other.cache_creation;
        self.cache_read += other.cache_read;
        self.output += other.output;
    }

    /// All input tokens, cached or not.
    pub fn input_total(&self) -> u64 {
        self.input + self.cache_creation + self.cache_read
    }
}

/// One line of `runs.jsonl`.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub page: String,
    pub reader: String,
    /// The model id the route reported (the CLI's init message for a hosted
    /// reader; the engine or `apple-vision` for a local one).
    pub model: String,
    /// How the image was prepared (sizes, bands, seams), no text.
    pub prep: String,
    pub requests: u32,
    pub duration_ms: u64,
    pub out_chars: usize,
    pub out_words: usize,
    pub status: Status,
    /// A short class such as `api_error_529`, `timeout`, `engine`, no text.
    pub error_class: Option<String>,
    /// Token counts, where the route reports them.
    pub usage: Option<Usage>,
    /// The SHA-256 of the image file read (records written before it was
    /// kept have none).
    pub image_sha256: Option<String>,
    /// Seconds since the epoch when the record was written (0: now, for a
    /// record being written).
    pub ts: u64,
}

impl Record {
    pub fn to_json(&self) -> Value {
        let ts = if self.ts > 0 { self.ts } else { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) };
        let mut v = json!({
            "ts": ts,
            "page_id": self.page,
            "reader": self.reader,
            "model": self.model,
            "prep": self.prep,
            "requests": self.requests,
            "duration_ms": self.duration_ms,
            "out_chars": self.out_chars,
            "out_words": self.out_words,
            "status": self.status.as_str(),
            "error_class": self.error_class,
        });
        if let Some(u) = self.usage {
            v["input_tokens"] = json!(u.input);
            v["cache_creation_tokens"] = json!(u.cache_creation);
            v["cache_read_tokens"] = json!(u.cache_read);
            v["output_tokens"] = json!(u.output);
        }
        if let Some(h) = &self.image_sha256 {
            v["image_sha256"] = json!(h);
        }
        v
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_owned);
        let n = |k: &str| v.get(k).and_then(Value::as_u64);
        let usage = n("input_tokens").map(|input| Usage {
            input,
            cache_creation: n("cache_creation_tokens").unwrap_or(0),
            cache_read: n("cache_read_tokens").unwrap_or(0),
            output: n("output_tokens").unwrap_or(0),
        });
        Some(Self {
            page: s("page_id")?,
            reader: s("reader")?,
            model: s("model").unwrap_or_default(),
            prep: s("prep").unwrap_or_default(),
            requests: n("requests").unwrap_or(0) as u32,
            duration_ms: n("duration_ms").unwrap_or(0),
            out_chars: n("out_chars").unwrap_or(0) as usize,
            out_words: n("out_words").unwrap_or(0) as usize,
            status: Status::parse(&s("status")?)?,
            error_class: s("error_class"),
            usage,
            image_sha256: s("image_sha256"),
            ts: n("ts").unwrap_or(0),
        })
    }
}

/// The panel's folder.
pub struct Store {
    root: PathBuf,
    log: Mutex<File>,
}

/// Make `path` (and its parents) as owner-only folders; an existing one is
/// made owner-only too. A symbolic link at `path` itself is refused (its
/// target's permissions would change).
pub fn private_dir(path: &Path) -> Result<(), String> {
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("{} is a symbolic link; refusing to use it", path.display()));
    }
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(|e| format!("cannot restrict {}: {e}", path.display()))
}

/// A name no one can predict: a per-process random hash of the process id,
/// the time and a counter.
pub fn random_suffix() -> String {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u32(std::process::id());
    h.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
    h.write_u64(COUNT.fetch_add(1, Ordering::Relaxed));
    format!("{:016x}", h.finish())
}

/// A new owner-only (0600 from creation) file in `dir` with a random name
/// starting `.{stem}.`; created exclusively, so it never follows or reuses
/// anything already there.
pub fn create_temp(dir: &Path, stem: &str) -> std::io::Result<(PathBuf, File)> {
    let mut last = None;
    for _ in 0..16 {
        let tmp = dir.join(format!(".{stem}.{}.part", random_suffix()));
        match OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| std::io::Error::other("no free temporary name")))
}

/// Write `bytes` to a new temporary file next to `path` (see
/// [`create_temp`]), synced; returns its path.
pub fn stage_private(path: &Path, bytes: &[u8]) -> Result<PathBuf, String> {
    let dir = path.parent().ok_or("the path has no folder")?;
    private_dir(dir)?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let (tmp, mut f) = create_temp(dir, &name).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    let result = f.write_all(bytes).and_then(|()| f.sync_all());
    result.map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("cannot write {}: {e}", path.display())
    })?;
    Ok(tmp)
}

/// `name` if it is one normal path component (not empty, `.` or `..`, no
/// `/`, no NUL), so that `dir.join(name)` names an entry of `dir` itself.
pub fn file_name(name: &str) -> Result<&str, String> {
    let mut parts = Path::new(name).components();
    let one = matches!((parts.next(), parts.next()), (Some(std::path::Component::Normal(c)), None) if c == name);
    if one && !name.contains('\0') { Ok(name) } else { Err(format!("{name:?} is not a plain file name")) }
}

/// [`write_private`] to `dir/name`, `name` one plain file name
/// ([`file_name`]): nothing is written, and no folder's permissions are
/// changed, outside `dir`.
pub fn write_private_in(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    write_private(&dir.join(file_name(name)?), bytes)
}

/// Write `bytes` to `path`, owner-only (0600), through a new temporary file
/// in the same folder ([`create_temp`]) renamed over any older one (a
/// symbolic link at `path` is replaced, not followed). The folder is made
/// owner-only.
pub fn write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = stage_private(path, bytes)?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("cannot write {}: {e}", path.display())
    })
}

impl Store {
    /// Open (or make) the store at `root`.
    /// An existing store, for reading only: nothing is created or changed
    /// (`append` then fails).
    pub fn open_existing(root: &Path) -> Result<Self, String> {
        let path = root.join("runs.jsonl");
        let log = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)
            .map_err(|e| format!("no panel store at {}: {e}", root.display()))?;
        Ok(Self { root: root.to_owned(), log: Mutex::new(log) })
    }

    pub fn open(root: &Path) -> Result<Self, String> {
        private_dir(&root.join("readings"))?;
        // A root made earlier by something else is made private too.
        fs::set_permissions(root, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("cannot restrict {}: {e}", root.display()))?;
        let path = root.join("runs.jsonl");
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)
            .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        Ok(Self { root: root.to_owned(), log: Mutex::new(log) })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn reading_path(&self, reader: &str, page: &str) -> PathBuf {
        self.root.join("readings").join(reader).join(format!("{page}.txt"))
    }

    /// Put a reading in place ([`write_private`]).
    pub fn write_reading(&self, reader: &str, page: &str, text: &str) -> Result<(), String> {
        write_private(&self.reading_path(reader, page), text.as_bytes())
            .map_err(|e| format!("cannot write a reading by {reader}: {e}"))
    }

    pub fn read_reading(&self, reader: &str, page: &str) -> Option<String> {
        fs::read_to_string(self.reading_path(reader, page)).ok()
    }

    /// Append one record (the commit point of a reading).
    pub fn append(&self, record: &Record) -> Result<(), String> {
        let mut line = record.to_json().to_string();
        line.push('\n');
        let mut log = self.log.lock().map_err(|_| "the run log lock is poisoned")?;
        log.write_all(line.as_bytes()).and_then(|()| log.flush()).map_err(|e| format!("cannot append to the run log: {e}"))
    }

    /// Every record in the log, in order. Unparseable lines (a torn last
    /// line) are skipped.
    pub fn records(&self) -> Result<Vec<Record>, String> {
        let path = self.root.join("runs.jsonl");
        let file = File::open(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Ok(BufReader::new(file)
            .lines()
            .map_while(Result::ok)
            .filter_map(|l| serde_json::from_str::<Value>(&l).ok())
            .filter_map(|v| Record::from_json(&v))
            .collect())
    }

    /// The latest record of each page and reader.
    pub fn latest(&self) -> Result<HashMap<(String, String), Record>, String> {
        let mut out = HashMap::new();
        for r in self.records()? {
            out.insert((r.page.clone(), r.reader.clone()), r);
        }
        Ok(out)
    }

    /// Whether `reader` still has to read `page`: there is no record, the
    /// latest says `ok` or `empty` but the reading file is gone, or it failed
    /// or timed out and `retry_failed` is set. A refusal is an answer and is
    /// kept.
    pub fn pending(&self, latest: &HashMap<(String, String), Record>, page: &str, reader: &str, retry_failed: bool) -> bool {
        match latest.get(&(page.to_owned(), reader.to_owned())) {
            None => true,
            Some(r) => match r.status {
                Status::Ok | Status::Empty | Status::Refused => !self.reading_path(reader, page).is_file(),
                Status::Failed | Status::Timeout => retry_failed,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::temp_root;

    fn record(page: &str, status: Status) -> Record {
        Record {
            page: page.into(),
            reader: "haiku".into(),
            model: "m".into(),
            prep: "p".into(),
            requests: 1,
            duration_ms: 5,
            out_chars: 3,
            out_words: 1,
            status,
            error_class: None,
            usage: Some(Usage { input: 10, cache_creation: 2, cache_read: 1, output: 4 }),
            image_sha256: Some("ab".into()),
            ts: 7,
        }
    }

    #[test]
    fn opening_for_reading_creates_nothing() {
        // Regression (review probe: `consensus --explain` made a store).
        let root = temp_root("open-existing");
        assert!(Store::open_existing(&root).is_err());
        assert!(!root.exists());
        let s = Store::open(&root).unwrap();
        s.append(&record("p", Status::Ok)).unwrap();
        let r = Store::open_existing(&root).unwrap();
        assert_eq!(r.records().unwrap().len(), 1);
        assert!(r.append(&record("q", Status::Ok)).is_err());
        assert_eq!(Store::open_existing(&root).unwrap().records().unwrap().len(), 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn private_writes_use_fresh_owner_only_files_and_replace_links() {
        use std::os::unix::fs::PermissionsExt;
        let root = temp_root("private-write");
        fs::create_dir_all(&root).unwrap();
        // A link where the file goes: replaced, and its target untouched.
        let target = root.join("target.txt");
        fs::write(&target, "keep").unwrap();
        let path = root.join("out.txt");
        std::os::unix::fs::symlink(&target, &path).unwrap();
        // A file under the old predictable staging name is not reused.
        let old_tmp = root.join(format!(".out.txt.{}.part", std::process::id()));
        std::os::unix::fs::symlink(&target, &old_tmp).unwrap();
        write_private(&path, b"new").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "keep");
        assert!(!fs::symlink_metadata(&path).unwrap().file_type().is_symlink());
        assert_eq!(fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        // Staging names differ from call to call.
        assert_ne!(random_suffix(), random_suffix());
        // A linked folder is refused.
        let linked = root.join("linked");
        std::os::unix::fs::symlink(&root, &linked).unwrap();
        assert!(private_dir(&linked).is_err());
        // The run log is not opened through a link.
        let logroot = root.join("store");
        fs::create_dir_all(logroot.join("readings")).unwrap();
        std::os::unix::fs::symlink(&target, logroot.join("runs.jsonl")).unwrap();
        assert!(Store::open(&logroot).is_err());
        assert_eq!(fs::read_to_string(&target).unwrap(), "keep");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn records_round_trip_and_pending_follows_the_latest() {
        let root = temp_root("store");
        let store = Store::open(&root).unwrap();
        store.write_reading("haiku", "p1", "abc").unwrap();
        store.append(&record("p1", Status::Ok)).unwrap();
        store.append(&record("p2", Status::Failed)).unwrap();
        store.append(&record("p3", Status::Timeout)).unwrap();
        store.write_reading("haiku", "p4", "no").unwrap();
        store.append(&record("p4", Status::Refused)).unwrap();
        // p5 has an ok record but no file: redone.
        store.append(&record("p5", Status::Ok)).unwrap();
        let recs = store.records().unwrap();
        assert_eq!(recs.len(), 5);
        assert_eq!(recs[0], record("p1", Status::Ok));
        let latest = store.latest().unwrap();
        assert!(!store.pending(&latest, "p1", "haiku", false));
        assert!(!store.pending(&latest, "p2", "haiku", false));
        assert!(store.pending(&latest, "p2", "haiku", true));
        assert!(store.pending(&latest, "p3", "haiku", true));
        assert!(!store.pending(&latest, "p4", "haiku", true));
        assert!(store.pending(&latest, "p5", "haiku", false));
        assert!(store.pending(&latest, "p6", "haiku", false));
        assert_eq!(store.read_reading("haiku", "p1").as_deref(), Some("abc"));
        let _ = fs::remove_dir_all(&root);
    }
}
