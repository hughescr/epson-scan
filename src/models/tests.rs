//! Model provisioning below a temporary home, with small made-up models and
//! a fake hub: nothing here reads the real home folder or the network
//! (except the one ignored test at the end, which reads LM Studio's folders
//! and writes nothing).

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use serde_json::json;

use super::fetch::{Fetch, FetchError, Sink, SinkError};
use super::manifest::{self, PinnedModel};
use super::{
    Download, How, Ops, Outcome, Paths, Place, RECORD, Step, begin_uninstall, clone, folder, hub,
    model_status, models_dir, pin, pin_of, provision, report_models, require, uninstall_models,
};
use crate::testdir::Scratch;

/// The bytes of one made-up file.
fn content(model: &str, path: &str, len: usize) -> Vec<u8> {
    let seed = format!("{model}/{path}:");
    seed.bytes().cycle().take(len).collect()
}

fn sha256(bytes: &[u8]) -> String {
    let mut h = super::Hasher::new();
    h.update(bytes);
    h.hex()
}

/// Two made-up models: `alpha` (a small config, not in LFS, and a 3 MB
/// weights file in LFS) and `beta` (one LFS file in a subfolder).
fn models() -> Vec<PinnedModel> {
    let spec = [
        (
            "alpha",
            "owner/alpha-mlx",
            vec![
                ("config.json", 300, false),
                ("model.safetensors", 3_000_000, true),
            ],
        ),
        (
            "beta",
            "other/beta",
            vec![("sub/weights.bin", 70_000, true)],
        ),
    ];
    let list: Vec<_> = spec
        .iter()
        .enumerate()
        .map(|(i, (name, repo, files))| {
            let files: Vec<_> = files
                .iter()
                .enumerate()
                .map(|(j, (path, len, lfs))| {
                    let sha = sha256(&content(name, path, *len));
                    let blob = if *lfs {
                        sha.clone()
                    } else {
                        format!("{:040x}", 0xb10b_0000 + i * 16 + j)
                    };
                    json!({"path": path, "size": len, "sha256": sha, "blob": blob})
                })
                .collect();
            json!({
                "name": name,
                "repo": repo,
                "revision": format!("{:040x}", 0xc0ff_ee00 + i),
                "licence": "Apache-2.0",
                "files": files,
            })
        })
        .collect();
    manifest::parse(&json!({ "models": list }).to_string()).unwrap()
}

/// Write `model`'s files into `dir` (`tamper`: change one byte of the
/// largest).
fn put_files(dir: &Path, model: &PinnedModel, tamper: bool) {
    let largest = model.files.iter().map(|f| f.size).max().unwrap();
    for f in &model.files {
        let path = dir.join(&f.path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut bytes = content(&model.name, &f.path, usize::try_from(f.size).unwrap());
        if tamper && f.size == largest {
            bytes[1000] ^= 1;
        }
        fs::write(path, bytes).unwrap();
    }
}

/// Put `model` into a hub cache as `huggingface_hub` does: blobs, and
/// relative links in the snapshot.
fn put_in_hub(cache: &Path, model: &PinnedModel) {
    let blobs = hub::repo_dir(cache, model).join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    let snapshot = hub::snapshot_dir(cache, model);
    for f in &model.files {
        fs::write(
            blobs.join(&f.blob),
            content(&model.name, &f.path, usize::try_from(f.size).unwrap()),
        )
        .unwrap();
        let entry = snapshot.join(&f.path);
        fs::create_dir_all(entry.parent().unwrap()).unwrap();
        let depth = f.path.split('/').count();
        std::os::unix::fs::symlink(
            format!("{}blobs/{}", "../".repeat(depth + 1), f.blob),
            entry,
        )
        .unwrap();
    }
}

/// A Hugging Face that serves `models` from memory.
struct FakeHub {
    files: HashMap<String, Vec<u8>>,
    /// Breaks: the next fetch of a URL that ends with the text breaks off
    /// after that many bytes (each used once, in order).
    cuts: VecDeque<(&'static str, usize)>,
    /// Every fetch: URL and offset.
    calls: Vec<(String, u64)>,
    /// The next fetch fails with this, before any byte.
    fail_next: Option<FetchError>,
}

impl FakeHub {
    fn new(models: &[PinnedModel]) -> Self {
        let mut files = HashMap::new();
        for m in models {
            let tree: Vec<_> = m
                .files
                .iter()
                .map(|f| {
                    if f.is_lfs() {
                        json!({"type": "file", "path": f.path, "size": f.size,
                               "oid": "0123456789abcdef0123456789abcdef01234567",
                               "lfs": {"oid": f.sha256, "size": f.size, "pointerSize": 134}})
                    } else {
                        json!({"type": "file", "path": f.path, "size": f.size, "oid": f.blob})
                    }
                })
                .chain([json!({"type": "file", "path": "README.md", "size": 10, "oid": "x"})])
                .collect();
            files.insert(
                format!(
                    "https://huggingface.co/api/models/{}/tree/{}",
                    m.repo, m.revision
                ),
                serde_json::to_vec(&tree).unwrap(),
            );
            for f in &m.files {
                files.insert(
                    format!(
                        "https://huggingface.co/{}/resolve/{}/{}",
                        m.repo, m.revision, f.path
                    ),
                    content(&m.name, &f.path, usize::try_from(f.size).unwrap()),
                );
            }
        }
        Self {
            files,
            cuts: VecDeque::new(),
            calls: Vec::new(),
            fail_next: None,
        }
    }

    fn resolve_calls(&self) -> Vec<(String, u64)> {
        self.calls
            .iter()
            .filter(|(u, _)| u.contains("/resolve/"))
            .cloned()
            .collect()
    }
}

impl Fetch for FakeHub {
    fn fetch(
        &mut self,
        url: &str,
        offset: u64,
        _expect: u64,
        sink: &mut Sink<'_>,
    ) -> Result<(), FetchError> {
        self.calls.push((url.to_owned(), offset));
        if let Some(e) = self.fail_next.take() {
            return Err(e);
        }
        let Some(bytes) = self.files.get(url) else {
            return Err(FetchError::NotFound(404));
        };
        let rest = &bytes[usize::try_from(offset).unwrap()..];
        let cut = self
            .cuts
            .iter()
            .position(|(end, _)| url.contains("/resolve/") && url.ends_with(end))
            .and_then(|i| self.cuts.remove(i))
            .map(|(_, n)| n);
        let end = cut.map_or(rest.len(), |c| c.min(rest.len()));
        for chunk in rest[..end].chunks(64 * 1024) {
            sink(chunk).map_err(|e| match e {
                SinkError::Refused(why) => FetchError::Refused(why),
                SinkError::Local(why) => FetchError::Local(why),
            })?;
        }
        if cut.is_some() {
            return Err(FetchError::Failed("connection reset by peer".to_owned()));
        }
        Ok(())
    }
}

struct Rig {
    _scratch: Scratch,
    home: PathBuf,
    paths: Paths,
    models: Vec<PinnedModel>,
    hub: FakeHub,
    out: Vec<u8>,
}

fn rig() -> Rig {
    let scratch = Scratch::new("models");
    let home = scratch.path("home");
    fs::create_dir(&home).unwrap();
    let models = models();
    let hub = FakeHub::new(&models);
    Rig {
        paths: Paths::below(&home),
        _scratch: scratch,
        home,
        models,
        hub,
        out: Vec::new(),
    }
}

impl Rig {
    fn lm_studio(&self, model: &PinnedModel) -> PathBuf {
        let (owner, name) = model.owner_and_name();
        self.home.join(".lmstudio/models").join(owner).join(name)
    }

    fn cache(&self) -> PathBuf {
        self.paths.hub[0].clone()
    }

    fn run_with(
        &mut self,
        download: Download,
        dry_run: bool,
        ops: Ops,
    ) -> Result<Vec<Outcome>, String> {
        self.run_asking(download, dry_run, ops, &mut |_, _| panic!("asked"))
    }

    fn run_asking(
        &mut self,
        download: Download,
        dry_run: bool,
        ops: Ops,
        ask: &mut dyn FnMut(&str, &mut dyn io::Write) -> bool,
    ) -> Result<Vec<Outcome>, String> {
        self.out.clear();
        let step = Step {
            models: &self.models,
            paths: &self.paths,
            download,
            dry_run,
            ops,
            home_arg: "",
        };
        provision(&step, &mut self.hub, ask, &mut self.out)
    }

    fn run(&mut self) -> Result<Vec<Outcome>, String> {
        self.run_with(Download::Yes, false, Ops::REAL)
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.out).into_owned()
    }

    fn scand_dir(&self, i: usize) -> PathBuf {
        models_dir(&self.home).join(&self.models[i].name)
    }

    /// The model's files in scand's folder have the pinned bytes.
    fn assert_served(&self, i: usize) {
        let m = &self.models[i];
        for f in &m.files {
            let bytes = fs::read(self.scand_dir(i).join(&f.path)).unwrap();
            assert_eq!(sha256(&bytes), f.sha256, "{}/{}", m.name, f.path);
        }
    }

    fn record(&self, i: usize) -> serde_json::Value {
        serde_json::from_slice(&fs::read(self.scand_dir(i).join(RECORD)).unwrap()).unwrap()
    }
}

fn place_of(outcome: &Outcome) -> Option<Place> {
    match outcome {
        Outcome::Ready { place, .. } | Outcome::Found { place, .. } => Some(*place),
        Outcome::Rebuildable | Outcome::Missing => None,
    }
}

fn hows_of(outcome: &Outcome) -> Vec<How> {
    match outcome {
        Outcome::Ready { hows, .. } | Outcome::Found { hows, .. } => hows.clone(),
        Outcome::Rebuildable | Outcome::Missing => Vec::new(),
    }
}

fn no_clone(_: &Path, _: &Path) -> io::Result<()> {
    Err(io::Error::from_raw_os_error(18)) // EXDEV
}

#[allow(clippy::unnecessary_wraps)] // the signature of `Ops::shares`
fn never_shared(_: &Path, _: &Path, _: u64) -> io::Result<bool> {
    Ok(false)
}

// ---- the manifest ----------------------------------------------------------------------------

#[test]
fn the_pinned_manifest_names_exactly_the_files_each_engine_loads() {
    use crate::reader::engine::EngineKind;
    let pinned = manifest::pinned();
    assert_eq!(pinned.len(), 2);
    for kind in [EngineKind::Paddle, EngineKind::Ovis] {
        let model = manifest::model(kind.name()).unwrap();
        let mut want: Vec<&str> = kind.model_files().to_vec();
        let mut got: Vec<&str> = model.files.iter().map(|f| f.path.as_str()).collect();
        want.sort_unstable();
        got.sort_unstable();
        assert_eq!(got, want, "{}", kind.name());
        assert_eq!(model.licence, "Apache-2.0");
    }
    assert_eq!(
        manifest::model("paddle").unwrap().repo,
        "mlx-community/PaddleOCR-VL-1.8-8bit"
    );
    assert_eq!(
        manifest::model("ovis").unwrap().repo,
        "sahilchachra/ovisocr2-int8-mlx"
    );
}

#[test]
fn a_manifest_with_an_unsafe_path_or_name_is_refused() {
    let good = json!({"path": "config.json", "size": 3,
        "sha256": "a".repeat(64), "blob": "b".repeat(40)});
    let model = |name: &str, repo: &str, revision: &str, file: serde_json::Value| {
        json!({"models": [{"name": name, "repo": repo, "revision": revision,
            "licence": "x", "files": [file]}]})
        .to_string()
    };
    let rev = "c".repeat(40);
    assert!(manifest::parse(&model("ok", "o/r", &rev, good.clone())).is_ok());
    for path in [
        "../x",
        "/etc/passwd",
        "a//b",
        ".",
        "a/../b",
        "a/./b",
        "",
        "a b",
        "a\\b",
    ] {
        let mut file = good.clone();
        file["path"] = json!(path);
        assert!(
            manifest::parse(&model("ok", "o/r", &rev, file)).is_err(),
            "{path:?}"
        );
    }
    for name in ["", "Up", "a/b", "..", "a b"] {
        assert!(
            manifest::parse(&model(name, "o/r", &rev, good.clone())).is_err(),
            "{name:?}"
        );
    }
    for repo in ["o", "o/r/x", "../r", "o/..", "/r", ".o/r"] {
        assert!(
            manifest::parse(&model("ok", repo, &rev, good.clone())).is_err(),
            "{repo:?}"
        );
    }
    for revision in ["main", &"C".repeat(40), &"c".repeat(39)] {
        assert!(
            manifest::parse(&model("ok", "o/r", revision, good.clone())).is_err(),
            "{revision}"
        );
    }
    let mut bad_hash = good;
    bad_hash["sha256"] = json!("z".repeat(64));
    assert!(manifest::parse(&model("ok", "o/r", &rev, bad_hash)).is_err());
}

#[test]
fn the_hub_cache_follows_huggingface_hubs_variables() {
    let home = Path::new("/Users/someone");
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| OsString::from(v))
        }
    };
    let default = home.join(".cache/huggingface/hub");
    assert_eq!(Paths::from_env(home, &env(&[])).hub, vec![default.clone()]);
    assert_eq!(
        Paths::from_env(
            home,
            &env(&[("HF_HUB_CACHE", "/data/hub"), ("HF_HOME", "/x")])
        )
        .hub,
        vec![PathBuf::from("/data/hub"), default.clone()]
    );
    assert_eq!(
        Paths::from_env(home, &env(&[("HF_HOME", "/data/hf")])).hub,
        vec![PathBuf::from("/data/hf/hub"), default.clone()]
    );
    // The older name, below HF_HUB_CACHE and above HF_HOME.
    assert_eq!(
        Paths::from_env(
            home,
            &env(&[("HUGGINGFACE_HUB_CACHE", "/old/hub"), ("HF_HOME", "/x")])
        )
        .hub,
        vec![PathBuf::from("/old/hub"), default.clone()]
    );
    assert_eq!(
        Paths::from_env(
            home,
            &env(&[
                ("HUGGINGFACE_HUB_CACHE", "/old/hub"),
                ("HF_HUB_CACHE", "/new")
            ])
        )
        .hub,
        vec![PathBuf::from("/new"), default.clone()]
    );
    assert_eq!(
        Paths::from_env(home, &env(&[("XDG_CACHE_HOME", "/c")])).hub,
        vec![PathBuf::from("/c/huggingface/hub"), default.clone()]
    );
    assert_eq!(
        Paths::from_env(
            home,
            &env(&[("HF_HUB_CACHE", "relative/hub"), ("HF_HOME", "")])
        )
        .hub,
        vec![default]
    );
}

// ---- found copies ------------------------------------------------------------------------------

#[test]
fn a_copy_in_lm_studio_is_cloned_and_shares_its_storage() {
    let mut r = rig();
    for m in r.models.clone() {
        put_files(&r.lm_studio(&m), &m, false);
    }
    let outcomes = r.run().unwrap();
    assert!(r.hub.calls.is_empty(), "nothing fetched");
    for (i, outcome) in outcomes.iter().enumerate() {
        assert_eq!(place_of(outcome), Some(Place::LmStudio), "{}", r.text());
        assert!(hows_of(outcome).iter().all(|&h| h == How::Clone));
        r.assert_served(i);
        let m = &r.models[i];
        for f in &m.files {
            let entry = r.scand_dir(i).join(&f.path);
            let source = r.lm_studio(m).join(&f.path);
            let meta = fs::symlink_metadata(&entry).unwrap();
            assert!(meta.is_file(), "a clone is a file of its own");
            assert_ne!(meta.ino(), fs::metadata(&source).unwrap().ino());
            assert!(clone::shares_storage(&entry, &source, f.size).unwrap());
        }
        assert_eq!(r.record(i)["place"], "lm-studio");
        let entry = &r.record(i)["files"][&m.files[0].path];
        assert_eq!(entry["how"], "clone");
        assert_eq!(entry["sha256"], m.files[0].sha256.as_str());
        let meta = fs::metadata(r.scand_dir(i).join(&m.files[0].path)).unwrap();
        assert_eq!(entry["ino"], meta.ino(), "the identity of the clone itself");
        // The record is what the engines check at load.
        assert!(pin::ModelFiles::open_pinned(&r.scand_dir(i), &pin_of(m), true).is_ok());
    }
    // A clone written to does not change the copy it came from.
    let entry = r.scand_dir(0).join("model.safetensors");
    let mut bytes = fs::read(&entry).unwrap();
    bytes[0] ^= 0xff;
    fs::write(&entry, bytes).unwrap();
    let source = fs::read(r.lm_studio(&r.models[0]).join("model.safetensors")).unwrap();
    assert_eq!(sha256(&source), r.models[0].files[1].sha256);
}

#[test]
fn copies_in_the_older_lm_studio_folder_and_the_hub_cache_are_found() {
    let mut r = rig();
    let (alpha, beta) = (r.models[0].clone(), r.models[1].clone());
    put_files(
        &r.home.join(".cache/lm-studio/models/owner/alpha-mlx"),
        &alpha,
        false,
    );
    put_in_hub(&r.cache(), &beta);
    let outcomes = r.run().unwrap();
    assert_eq!(place_of(&outcomes[0]), Some(Place::LmStudioOld));
    assert_eq!(place_of(&outcomes[1]), Some(Place::HubCache));
    r.assert_served(0);
    r.assert_served(1);
    // The clone of a hub file is of its blob (the snapshot entry is a link).
    let entry = r.scand_dir(1).join("sub/weights.bin");
    assert!(fs::symlink_metadata(&entry).unwrap().is_file());
    assert!(r.hub.calls.is_empty());
}

#[test]
fn a_hub_cache_named_by_a_variable_is_searched_first() {
    let mut r = rig();
    let custom = r.home.join("elsewhere/hub");
    let home = r.home.clone();
    r.paths = Paths::from_env(&home, &|name| {
        (name == "HF_HUB_CACHE").then(|| custom.clone().into_os_string())
    });
    for m in r.models.clone() {
        put_in_hub(&custom, &m);
    }
    let outcomes = r.run().unwrap();
    for (i, o) in outcomes.iter().enumerate() {
        assert_eq!(place_of(o), Some(Place::HubCache));
        r.assert_served(i);
    }
    assert_eq!(
        r.record(0)["source"],
        hub::snapshot_dir(&custom, &r.models[0]).to_str().unwrap()
    );
}

#[test]
fn a_copy_with_a_wrong_checksum_is_not_used() {
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, true);
    put_in_hub(&r.cache(), &alpha);
    let outcomes = r.run_with(Download::No, false, Ops::REAL).unwrap();
    assert_eq!(
        place_of(&outcomes[0]),
        Some(Place::HubCache),
        "{}",
        r.text()
    );
    assert!(
        r.text()
            .contains("model.safetensors differs from the pinned SHA-256"),
        "{}",
        r.text()
    );
    r.assert_served(0);
    // Same size, wrong bytes, nowhere else: not used, and nothing is left
    // in scand's folder.
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, true);
    let outcomes = r.run_with(Download::No, false, Ops::REAL).unwrap();
    assert!(matches!(outcomes[0], Outcome::Missing));
    assert!(fs::symlink_metadata(r.scand_dir(0)).is_err());
    assert_eq!(
        fs::read_dir(models_dir(&r.home)).unwrap().count(),
        0,
        "no staging folder left"
    );
}

#[test]
fn without_a_clone_the_entries_are_links_and_no_copy_is_left() {
    for ops in [
        Ops {
            clone: no_clone,
            shares: clone::shares_storage,
        },
        Ops {
            clone: clone::clone_file,
            shares: never_shared,
        },
    ] {
        let mut r = rig();
        for m in r.models.clone() {
            put_files(&r.lm_studio(&m), &m, false);
        }
        let outcomes = r.run_with(Download::No, false, ops).unwrap();
        for (i, o) in outcomes.iter().enumerate() {
            assert!(hows_of(o).iter().all(|&h| h == How::Link), "{}", r.text());
            r.assert_served(i);
            let m = &r.models[i];
            for f in &m.files {
                let entry = r.scand_dir(i).join(&f.path);
                assert!(
                    fs::symlink_metadata(&entry)
                        .unwrap()
                        .file_type()
                        .is_symlink()
                );
                assert_eq!(fs::read_link(&entry).unwrap(), r.lm_studio(m).join(&f.path));
            }
        }
        assert!(r.text().contains("symbolic links"), "{}", r.text());
    }
}

#[test]
fn a_second_run_changes_nothing() {
    let mut r = rig();
    for m in r.models.clone() {
        put_files(&r.lm_studio(&m), &m, false);
    }
    r.run().unwrap();
    let inode = fs::metadata(r.scand_dir(0).join("model.safetensors"))
        .unwrap()
        .ino();
    // The record of a copy verified again as it was is not written again.
    let record = |r: &Rig, i: usize| {
        let path = r.scand_dir(i).join(RECORD);
        let meta = fs::metadata(&path).unwrap();
        (
            fs::read(&path).unwrap(),
            meta.ino(),
            meta.modified().unwrap(),
        )
    };
    let records = [record(&r, 0), record(&r, 1)];
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let outcomes = r.run().unwrap();
    assert_eq!([record(&r, 0), record(&r, 1)], records);
    for o in &outcomes {
        assert!(
            matches!(
                o,
                Outcome::Ready {
                    changed: false,
                    place: Place::LmStudio,
                    ..
                }
            ),
            "{o:?}"
        );
        assert!(hows_of(o).iter().all(|&h| h == How::Clone));
    }
    assert_eq!(
        inode,
        fs::metadata(r.scand_dir(0).join("model.safetensors"))
            .unwrap()
            .ino()
    );
    assert!(r.hub.calls.is_empty());
    // Still ready when LM Studio's copy is gone: the clones keep the bytes.
    fs::remove_dir_all(r.home.join(".lmstudio")).unwrap();
    let outcomes = r.run_with(Download::No, false, Ops::REAL).unwrap();
    assert!(matches!(outcomes[0], Outcome::Ready { changed: false, .. }));
    r.assert_served(0);
}

#[test]
fn a_damaged_folder_is_replaced_in_one_step_from_a_good_copy() {
    let mut r = rig();
    for m in r.models.clone() {
        put_files(&r.lm_studio(&m), &m, false);
    }
    r.run().unwrap();
    // A clone changed in place (sizes still match): its identity is no
    // longer the recorded one, so it is not proven scand's any more, and is
    // neither removed nor replaced; the install says what to do.
    let entry = r.scand_dir(0).join("model.safetensors");
    let mut bytes = fs::read(&entry).unwrap();
    bytes[3] ^= 1;
    fs::write(&entry, &bytes).unwrap();
    let why = r.run().unwrap_err();
    assert!(why.contains("did not make (model.safetensors)"), "{why}");
    assert_eq!(fs::read(&entry).unwrap(), bytes);
    // A clone gone (the rest still proven scand's): repaired in one step.
    fs::remove_file(&entry).unwrap();
    r.out.clear();
    let outcomes = r.run().unwrap();
    assert!(
        matches!(
            outcomes[0],
            Outcome::Ready {
                changed: true,
                place: Place::LmStudio,
                ..
            }
        ),
        "{}",
        r.text()
    );
    assert!(
        r.text().contains("scand's model folder"),
        "the own copy is noted: {}",
        r.text()
    );
    r.assert_served(0);
    let names: Vec<String> = fs::read_dir(models_dir(&r.home))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with('.'))
        .collect();
    assert!(names.is_empty(), "no staging folder left: {names:?}");
}

#[test]
fn a_repair_never_removes_or_replaces_what_scand_did_not_make() {
    // A damaged folder that also holds a file put there by hand: refused,
    // before anything is asked or fetched, and nothing in it is touched.
    let mut r = rig();
    for m in r.models.clone() {
        put_files(&r.lm_studio(&m), &m, false);
    }
    r.run().unwrap();
    let entry = r.scand_dir(0).join("model.safetensors");
    let mut bytes = fs::read(&entry).unwrap();
    bytes[3] ^= 1;
    fs::write(&entry, &bytes).unwrap();
    fs::write(r.scand_dir(0).join("notes.txt"), b"mine").unwrap();
    let why = r.run().unwrap_err();
    assert!(
        why.contains("did not make") && why.contains("notes.txt"),
        "{why}"
    );
    assert_eq!(fs::read(r.scand_dir(0).join("notes.txt")).unwrap(), b"mine");
    assert_eq!(fs::read(&entry).unwrap(), bytes, "nothing replaced");
    assert!(r.hub.calls.is_empty());

    // Files put there by hand that do not verify (the rejected own copy):
    // the same, also with --no-download.
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.scand_dir(0), &alpha, true);
    put_files(&r.lm_studio(&alpha), &alpha, false);
    let why = r.run_with(Download::No, false, Ops::REAL).unwrap_err();
    assert!(why.contains("did not make"), "{why}");
    assert!(
        r.text().contains("not used: scand's model folder"),
        "{}",
        r.text()
    );
    assert_eq!(
        fs::read(r.scand_dir(0).join("model.safetensors"))
            .unwrap()
            .len(),
        3_000_000,
        "the hand-placed file stays"
    );

    // A model folder that is a symbolic link: not used, not replaced.
    let mut r = rig();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    fs::create_dir_all(models_dir(&r.home)).unwrap();
    std::os::unix::fs::symlink(r.lm_studio(&alpha), r.scand_dir(0)).unwrap();
    let why = r.run().unwrap_err();
    assert!(why.contains("symbolic link"), "{why}");
    assert!(
        fs::symlink_metadata(r.scand_dir(0))
            .unwrap()
            .file_type()
            .is_symlink()
    );

    // Hand-placed files that verify are used as they are.
    let mut r = rig();
    put_files(&r.scand_dir(0), &alpha, false);
    put_files(
        &r.lm_studio(&r.models[1].clone()),
        &r.models[1].clone(),
        false,
    );
    // Their record is written now (a change); the next run changes nothing.
    let outcomes = r.run().unwrap();
    assert!(
        matches!(&outcomes[0], Outcome::Ready { place: Place::Own, hows, changed: true, .. }
            if hows.iter().all(|&h| h == How::Own)),
        "{outcomes:?}"
    );
    assert_eq!(r.record(0)["files"]["config.json"]["how"], "own");
    let outcomes = r.run().unwrap();
    assert!(
        matches!(&outcomes[0], Outcome::Ready { changed: false, .. }),
        "{outcomes:?}"
    );
}

#[test]
fn a_failure_to_make_scands_folder_stops_before_any_question_or_fetch() {
    // A good copy, but the folder cannot be published: an error, not
    // "missing", so nothing is downloaded a second time.
    let mut r = rig();
    for m in r.models.clone() {
        put_files(&r.lm_studio(&m), &m, false);
    }
    let ops = Ops {
        clone: |_, _| panic!("an internal error"),
        shares: clone::shares_storage,
    };
    let why = r
        .run_asking(Download::Ask, false, ops, &mut |_, _| panic!("asked"))
        .unwrap_err();
    assert!(why.contains("internal error"), "{why}");
    assert!(r.hub.calls.is_empty(), "fetched: {:?}", r.hub.calls);

    // Something at the name an earlier version would have staged under (its
    // process id): never removed or used; the staging folder's name is one
    // no other process can predict, made exclusively.
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    fs::create_dir_all(models_dir(&r.home)).unwrap();
    let blocker = models_dir(&r.home).join(format!(".alpha.new-{}", std::process::id()));
    fs::create_dir(&blocker).unwrap();
    fs::write(blocker.join(".scand-staging"), b"").unwrap();
    fs::write(blocker.join("config.json"), b"not scand's").unwrap();
    r.run().unwrap();
    r.assert_served(0);
    assert_eq!(
        fs::read(blocker.join("config.json")).unwrap(),
        b"not scand's"
    );
}

#[test]
fn a_dry_run_verifies_in_place_and_writes_nothing() {
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    let outcomes = r.run_with(Download::Yes, true, Ops::REAL).unwrap();
    assert!(
        matches!(&outcomes[0], Outcome::Found { place: Place::LmStudio, hows, .. }
        if hows.iter().all(|&h| h == How::Clone))
    );
    assert!(matches!(outcomes[1], Outcome::Missing));
    assert!(r.text().contains("dry run: not done"), "{}", r.text());
    assert!(r.hub.calls.is_empty());
    assert!(
        !r.home.join("Library").exists(),
        "nothing below the home folder"
    );
    assert!(!r.home.join(".cache").exists());
}

// ---- downloads ---------------------------------------------------------------------------------

#[test]
fn a_model_found_nowhere_is_downloaded_into_the_hub_layout_and_cloned() {
    let mut r = rig();
    let outcomes = r.run().unwrap();
    for (i, o) in outcomes.iter().enumerate() {
        assert_eq!(place_of(o), Some(Place::HubCache), "{}", r.text());
        assert!(hows_of(o).iter().all(|&h| h == How::Clone));
        r.assert_served(i);
        let m = &r.models[i];
        let repo = hub::repo_dir(&r.cache(), m);
        for f in &m.files {
            let blob = repo.join("blobs").join(&f.blob);
            assert_eq!(sha256(&fs::read(&blob).unwrap()), f.sha256);
            let entry = hub::snapshot_dir(&r.cache(), m).join(&f.path);
            let target = fs::read_link(&entry).unwrap();
            assert!(
                target.is_relative() && target.starts_with(".."),
                "{}",
                target.display()
            );
            assert_eq!(
                fs::canonicalize(&entry).unwrap(),
                fs::canonicalize(&blob).unwrap()
            );
            assert!(!hub::partial_path(&repo.join("blobs"), f).exists());
        }
        assert!(
            !repo.join("refs").exists(),
            "no ref is claimed for a commit"
        );
    }
    // The file list is checked before any file is fetched.
    let first_resolve = r
        .hub
        .calls
        .iter()
        .position(|(u, _)| u.contains("/resolve/"))
        .unwrap();
    assert!(
        r.hub.calls[..first_resolve]
            .iter()
            .any(|(u, _)| u.contains("/api/models/owner/alpha-mlx/tree/"))
    );
    assert!(
        r.text().contains("To download from https://huggingface.co"),
        "{}",
        r.text()
    );
    // A second run finds the downloaded files and fetches nothing.
    let calls = r.hub.calls.len();
    let outcomes = r.run().unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, Outcome::Ready { changed: false, .. }))
    );
    assert_eq!(r.hub.calls.len(), calls);
}

#[test]
fn an_interrupted_download_resumes_where_it_stopped() {
    let mut r = rig();
    r.hub.cuts = VecDeque::from([("model.safetensors", 1_000_000)]);
    let outcomes = r.run().unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| place_of(o) == Some(Place::HubCache)),
        "{}",
        r.text()
    );
    let weights: Vec<u64> = r
        .hub
        .resolve_calls()
        .iter()
        .filter(|(u, _)| u.ends_with("model.safetensors"))
        .map(|(_, offset)| *offset)
        .collect();
    assert_eq!(weights, [0, 1_000_000], "{}", r.text());
    r.assert_served(0);
}

#[test]
fn a_download_that_keeps_failing_keeps_its_bytes_for_the_next_run() {
    let mut r = rig();
    r.hub.cuts = VecDeque::from([
        ("config.json", 10),
        ("config.json", 10),
        ("config.json", 10),
        ("config.json", 10),
        ("model.safetensors", 500_000),
        ("model.safetensors", 500_000),
        ("model.safetensors", 500_000),
    ]);
    let alpha = r.models[0].clone();
    let blobs = hub::repo_dir(&r.cache(), &alpha).join("blobs");
    let why = r.run().unwrap_err();
    assert!(why.contains("run the install again to resume"), "{why}");
    assert!(
        fs::symlink_metadata(r.scand_dir(0)).is_err(),
        "nothing unverified for the engines"
    );
    let weights = &alpha.files[1];
    assert!(
        !blobs.join(&weights.blob).exists(),
        "no blob under its final name"
    );
    // The config (4 x 10 bytes = 40 of 300) is kept as a partial download.
    let partial = hub::partial_path(&blobs, &alpha.files[0]);
    assert_eq!(fs::metadata(&partial).unwrap().len(), 40);
    let before = r.hub.resolve_calls().len();
    let outcomes = r.run().unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| place_of(o) == Some(Place::HubCache))
    );
    assert_eq!(
        r.hub.resolve_calls()[before].1,
        40,
        "resumed at the kept bytes"
    );
    r.assert_served(0);
}

#[test]
fn a_partial_download_that_does_not_verify_is_fetched_again_from_the_start() {
    let mut r = rig();
    let alpha = r.models[0].clone();
    let blobs = hub::repo_dir(&r.cache(), &alpha).join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    let weights = &alpha.files[1];
    let partial = hub::partial_path(&blobs, weights);
    fs::write(&partial, vec![0_u8; 2_000_000]).unwrap();
    // Discarding 2 MB (more than the tests' threshold of 1 MiB) is asked
    // first: declined, the partial file is kept.
    let mut asked = Vec::new();
    let why = r
        .run_asking(Download::Ask, false, Ops::REAL, &mut |q, _| {
            asked.push(q.to_owned());
            asked.len() == 1 // yes to the download, no to the restart
        })
        .unwrap_err();
    assert_eq!(asked.len(), 2, "{asked:?}");
    assert!(asked[1].contains("again from the start"), "{asked:?}");
    assert!(why.contains("kept"), "{why}");
    assert_eq!(fs::metadata(&partial).unwrap().len(), 3_000_000);
    // Agreed: fetched again from the start.
    fs::write(&partial, vec![0_u8; 2_000_000]).unwrap();
    let before = r.hub.resolve_calls().len();
    r.run_asking(Download::Ask, false, Ops::REAL, &mut |_, _| true)
        .unwrap();
    let offsets: Vec<u64> = r.hub.resolve_calls()[before..]
        .iter()
        .filter(|(u, _)| u.ends_with("model.safetensors"))
        .map(|(_, o)| *o)
        .collect();
    assert_eq!(offsets, [2_000_000, 0], "{}", r.text());
    r.assert_served(0);
    assert!(!partial.exists());
}

#[test]
fn the_hub_cache_is_never_overwritten() {
    // A blob that is not the pinned file: an error naming it, before any
    // question; it is not replaced.
    let mut r = rig();
    let alpha = r.models[0].clone();
    let blobs = hub::repo_dir(&r.cache(), &alpha).join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    let config = &alpha.files[0];
    fs::write(blobs.join(&config.blob), vec![b'x'; 300]).unwrap();
    let why = r
        .run_asking(Download::Ask, false, Ops::REAL, &mut |_, _| panic!("asked"))
        .unwrap_err();
    assert!(
        why.contains(&config.blob) && why.contains("does not replace"),
        "{why}"
    );
    assert_eq!(fs::read(blobs.join(&config.blob)).unwrap(), vec![b'x'; 300]);
    assert!(r.hub.calls.is_empty());

    // huggingface_hub's own partial file is never touched; a partial of
    // scand's name that has a second link (another tool's file) is refused.
    let mut r = rig();
    let blobs = hub::repo_dir(&r.cache(), &alpha).join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    let theirs = blobs.join(format!("{}.incomplete", config.blob));
    fs::write(&theirs, b"theirs").unwrap();
    let other = r.home.join("other-file");
    fs::write(&other, b"someone else's bytes").unwrap();
    let weights = &alpha.files[1];
    fs::hard_link(&other, hub::partial_path(&blobs, weights)).unwrap();
    let why = r.run().unwrap_err();
    assert!(why.contains("one link"), "{why}");
    assert_eq!(fs::read(&theirs).unwrap(), b"theirs");
    assert_eq!(fs::read(&other).unwrap(), b"someone else's bytes");

    // A snapshot whose entry is a regular file with the pinned bytes (some
    // tools write no links): kept as it is; one with other bytes: refused.
    let mut r = rig();
    let snapshot = hub::snapshot_dir(&r.cache(), &alpha);
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(
        snapshot.join("config.json"),
        content("alpha", "config.json", 300),
    )
    .unwrap();
    r.run().unwrap();
    assert!(
        fs::symlink_metadata(snapshot.join("config.json"))
            .unwrap()
            .is_file(),
        "the valid regular file is kept"
    );
    r.assert_served(0);
    let mut r = rig();
    let snapshot = hub::snapshot_dir(&r.cache(), &alpha);
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(snapshot.join("config.json"), vec![b'y'; 300]).unwrap();
    let why = r.run().unwrap_err();
    assert!(why.contains("config.json"), "{why}");
    assert_eq!(
        fs::read(snapshot.join("config.json")).unwrap(),
        vec![b'y'; 300]
    );

    // A link that points nowhere is repaired; a link to a file of the
    // owner's that is not the pinned one is refused.
    let mut r = rig();
    let snapshot = hub::snapshot_dir(&r.cache(), &alpha);
    fs::create_dir_all(&snapshot).unwrap();
    std::os::unix::fs::symlink("../../blobs/gone", snapshot.join("config.json")).unwrap();
    r.run().unwrap();
    assert_eq!(
        fs::read_link(snapshot.join("config.json")).unwrap(),
        PathBuf::from(format!("../../blobs/{}", config.blob))
    );
    let mut r = rig();
    let snapshot = hub::snapshot_dir(&r.cache(), &alpha);
    fs::create_dir_all(&snapshot).unwrap();
    let mine = r.home.join("my-config.json");
    fs::write(&mine, b"{}").unwrap();
    std::os::unix::fs::symlink(&mine, snapshot.join("config.json")).unwrap();
    let why = r.run().unwrap_err();
    assert!(why.contains("another file"), "{why}");
    assert_eq!(fs::read_link(snapshot.join("config.json")).unwrap(), mine);
}

#[test]
fn a_snapshot_missing_only_its_links_is_rebuilt_without_the_network() {
    let mut r = rig();
    for m in r.models.clone() {
        put_in_hub(&r.cache(), &m);
        fs::remove_dir_all(hub::repo_dir(&r.cache(), &m).join("snapshots")).unwrap();
    }
    let outcomes = r
        .run_asking(Download::No, false, Ops::REAL, &mut |_, _| panic!("asked"))
        .unwrap();
    assert!(r.hub.calls.is_empty(), "{:?}", r.hub.calls);
    for (i, o) in outcomes.iter().enumerate() {
        assert_eq!(place_of(o), Some(Place::HubCache), "{}", r.text());
        r.assert_served(i);
    }
    assert!(r.text().contains("rebuilt"), "{}", r.text());
}

#[test]
fn the_download_size_counts_only_verified_blobs() {
    // A blob of the right size with other bytes counts as nothing there:
    // and it is refused, not downloaded over.
    let mut r = rig();
    let (alpha, beta) = (r.models[0].clone(), r.models[1].clone());
    put_in_hub(&r.cache(), &beta);
    let blobs = hub::repo_dir(&r.cache(), &alpha).join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    // The config is there and verifies; the weights have a partial file.
    fs::write(
        blobs.join(&alpha.files[0].blob),
        content("alpha", "config.json", 300),
    )
    .unwrap();
    fs::write(
        hub::partial_path(&blobs, &alpha.files[1]),
        &content("alpha", "model.safetensors", 3_000_000)[..1_000_000],
    )
    .unwrap();
    let mut asked = Vec::new();
    let _ = r.run_asking(Download::Ask, false, Ops::REAL, &mut |q, _| {
        asked.push(q.to_owned());
        false
    });
    assert_eq!(asked, ["Download 2.00 MB now?"], "{}", r.text());
    let plan = hub::plan(&r.cache(), &alpha).unwrap();
    assert_eq!(plan.to_fetch(&alpha), 2_000_000);
    // The same blob with one byte changed: an error, not "0.00 kB".
    let mut bytes = content("alpha", "config.json", 300);
    bytes[0] ^= 1;
    fs::write(blobs.join(&alpha.files[0].blob), bytes).unwrap();
    assert!(hub::plan(&r.cache(), &alpha).is_err());
}

#[test]
fn a_changed_upstream_is_an_error_that_names_the_repository_and_revision() {
    // The file list says another size: nothing is fetched.
    let mut r = rig();
    let alpha = r.models[0].clone();
    let tree_url = format!(
        "https://huggingface.co/api/models/{}/tree/{}",
        alpha.repo, alpha.revision
    );
    let tree = r.hub.files.get_mut(&tree_url).unwrap();
    *tree = String::from_utf8(tree.clone())
        .unwrap()
        .replace("3000000", "3000001")
        .into_bytes();
    let why = r.run().unwrap_err();
    assert!(
        why.contains(&alpha.repo) && why.contains(&alpha.revision),
        "{why}"
    );
    assert!(why.contains("model.safetensors differs"), "{why}");
    assert!(r.hub.resolve_calls().is_empty());
    // The list matches but the bytes served do not.
    let mut r = rig();
    let url = format!(
        "https://huggingface.co/{}/resolve/{}/model.safetensors",
        alpha.repo, alpha.revision
    );
    r.hub.files.get_mut(&url).unwrap()[5] ^= 1;
    let why = r.run().unwrap_err();
    assert!(
        why.contains(&alpha.repo) && why.contains(&alpha.revision),
        "{why}"
    );
    assert!(why.contains("different SHA-256"), "{why}");
    let blobs = hub::repo_dir(&r.cache(), &alpha).join("blobs");
    assert!(!blobs.join(&alpha.files[1].blob).exists());
    assert!(
        !hub::partial_path(&blobs, &alpha.files[1]).exists(),
        "bad bytes are not kept"
    );
    assert!(fs::symlink_metadata(r.scand_dir(0)).is_err());
    // More bytes than pinned.
    let mut r = rig();
    r.hub.files.get_mut(&url).unwrap().push(0);
    let why = r.run().unwrap_err();
    assert!(why.contains("not the pinned size"), "{why}");
}

#[test]
fn a_deleted_upstream_is_an_error_that_names_the_repository_and_revision() {
    let mut r = rig();
    let alpha = r.models[0].clone();
    r.hub.files.clear();
    let why = r.run().unwrap_err();
    assert!(
        why.contains(&alpha.repo) && why.contains(&alpha.revision),
        "{why}"
    );
    assert!(why.contains("not on Hugging Face any more"), "{why}");
}

#[test]
fn no_download_without_consent() {
    let mut r = rig();
    let outcomes = r.run_with(Download::No, false, Ops::REAL).unwrap();
    assert!(outcomes.iter().all(|o| matches!(o, Outcome::Missing)));
    assert!(r.hub.calls.is_empty());
    assert!(r.text().contains("--no-download"), "{}", r.text());
    assert!(r.text().contains("install.sh"), "{}", r.text());
    let mut asked = Vec::new();
    let outcomes = r
        .run_asking(Download::Ask, false, Ops::REAL, &mut |q, _| {
            asked.push(q.to_owned());
            false
        })
        .unwrap();
    assert!(outcomes.iter().all(|o| matches!(o, Outcome::Missing)));
    assert!(r.hub.calls.is_empty());
    assert_eq!(asked.len(), 1);
    assert!(
        asked[0].contains("3.07"),
        "the size is in the question: {asked:?}"
    );
    let outcomes = r
        .run_asking(Download::Ask, false, Ops::REAL, &mut |_, _| true)
        .unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| place_of(o) == Some(Place::HubCache))
    );
}

#[test]
fn nothing_is_written_through_a_link_in_the_hub_tree() {
    let mut r = rig();
    let alpha = r.models[0].clone();
    let outside = r.home.join("outside");
    fs::create_dir_all(&outside).unwrap();
    let repo = hub::repo_dir(&r.cache(), &alpha);
    fs::create_dir_all(&repo).unwrap();
    std::os::unix::fs::symlink(&outside, repo.join("blobs")).unwrap();
    let why = r.run().unwrap_err();
    assert!(why.contains("symbolic link"), "{why}");
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
    // A partial download that is a link is not written through either.
    let mut r = rig();
    let blobs = hub::repo_dir(&r.cache(), &alpha).join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    let victim = r.home.join("victim");
    fs::write(&victim, b"keep").unwrap();
    std::os::unix::fs::symlink(&victim, hub::partial_path(&blobs, &alpha.files[0])).unwrap();
    assert!(r.run().is_err());
    assert_eq!(fs::read(&victim).unwrap(), b"keep");
    // Nor are lock files made through a linked lock folder.
    let mut r = rig();
    let outside = r.home.join("outside");
    fs::create_dir_all(&outside).unwrap();
    fs::create_dir_all(r.cache()).unwrap();
    std::os::unix::fs::symlink(&outside, r.cache().join(".locks")).unwrap();
    let why = r.run().unwrap_err();
    assert!(why.contains("symbolic link"), "{why}");
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
    let mut r = rig();
    let repo_locks = r.cache().join(".locks").join("models--owner--alpha-mlx");
    fs::create_dir_all(repo_locks.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&outside, &repo_locks).unwrap();
    assert!(r.run().unwrap_err().contains("symbolic link"));
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
}

#[test]
fn a_local_write_failure_keeps_the_partial_file_and_an_interrupt_too() {
    let mut r = rig();
    r.hub.cuts = VecDeque::from([("model.safetensors", 1_000_000)]);
    // The first transfer is cut after 1 MB; the second fails here.
    let alpha = r.models[0].clone();
    let blobs = hub::repo_dir(&r.cache(), &alpha).join("blobs");
    let mut first = true;
    let mut hub_fetch = |url: &str, offset: u64, expect: u64, sink: &mut Sink<'_>| {
        if url.ends_with("model.safetensors") && offset > 0 && first {
            first = false;
            return Err(FetchError::Local(format!(
                "writing {}: No space left on device",
                blobs.display()
            )));
        }
        r.hub.fetch(url, offset, expect, sink)
    };
    let mut fetch = FnFetch(&mut hub_fetch);
    let step = Step {
        models: &r.models,
        paths: &r.paths,
        download: Download::Yes,
        dry_run: false,
        ops: Ops::REAL,
        home_arg: "",
    };
    let mut out = Vec::new();
    let why = provision(&step, &mut fetch, &mut |_, _| panic!("asked"), &mut out).unwrap_err();
    assert!(
        why.contains("No space left") && why.contains("kept"),
        "{why}"
    );
    let partial = hub::partial_path(&blobs, &alpha.files[1]);
    assert_eq!(fs::metadata(&partial).unwrap().len(), 1_000_000);
    // Interrupted: kept as well.
    let mut interrupted = |url: &str, offset: u64, expect: u64, sink: &mut Sink<'_>| {
        if url.contains("/resolve/") {
            return Err(FetchError::Interrupted);
        }
        r.hub.fetch(url, offset, expect, sink)
    };
    let mut fetch = FnFetch(&mut interrupted);
    let mut out = Vec::new();
    let why = provision(&step, &mut fetch, &mut |_, _| panic!("asked"), &mut out).unwrap_err();
    assert!(why.contains("interrupted"), "{why}");
    assert_eq!(fs::metadata(&partial).unwrap().len(), 1_000_000);
}

/// What [`FnFetch`] calls: [`Fetch::fetch`]'s arguments.
type FetchFn<'a> = dyn FnMut(&str, u64, u64, &mut Sink<'_>) -> Result<(), FetchError> + 'a;

/// A [`Fetch`] from a closure.
struct FnFetch<'a>(&'a mut FetchFn<'a>);

impl Fetch for FnFetch<'_> {
    fn fetch(
        &mut self,
        url: &str,
        offset: u64,
        expect: u64,
        sink: &mut Sink<'_>,
    ) -> Result<(), FetchError> {
        (self.0)(url, offset, expect, sink)
    }
}

// ---- status and uninstall ----------------------------------------------------------------------

#[test]
fn status_says_missing_ready_or_broken_and_verifies_on_request() {
    let mut r = rig();
    let line = |r: &Rig, i: usize, verify: bool| model_status(&r.home, &r.models[i], verify, "");
    assert!(
        line(&r, 0, false).contains("missing: run ./install.sh"),
        "{}",
        line(&r, 0, false)
    );
    for m in r.models.clone() {
        put_files(&r.lm_studio(&m), &m, false);
    }
    r.run().unwrap();
    let ready = line(&r, 0, false);
    assert!(
        ready.contains("ready: APFS clones") && ready.contains("LM Studio"),
        "{ready}"
    );
    assert!(ready.contains("SHA-256 checked at install"), "{ready}");
    assert!(line(&r, 0, true).contains("SHA-256 checked now"));
    // A changed clone, sizes still match: its identity changed, which the
    // cheap check sees (as the engines do); --verify sees the bytes.
    let entry = r.scand_dir(0).join("model.safetensors");
    let mut bytes = fs::read(&entry).unwrap();
    bytes[7] ^= 1;
    fs::write(&entry, bytes).unwrap();
    let cheap = line(&r, 0, false);
    assert!(
        cheap.contains("broken") && cheap.contains("model.safetensors changed"),
        "{cheap}"
    );
    let verified = line(&r, 0, true);
    assert!(
        verified.contains("broken") && verified.contains("model.safetensors"),
        "{verified}"
    );
    // Links whose target is gone: broken, and the install repairs it.
    let mut r = rig();
    let beta = r.models[1].clone();
    let disk = r.home.join("Volumes/External");
    put_files(&disk, &beta, false);
    let lm = r.lm_studio(&beta);
    fs::create_dir_all(lm.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&disk, &lm).unwrap();
    r.run_with(
        Download::No,
        false,
        Ops {
            clone: no_clone,
            shares: clone::shares_storage,
        },
    )
    .unwrap();
    assert!(
        line(&r, 1, false).contains("ready: symbolic links"),
        "{}",
        line(&r, 1, false)
    );
    fs::rename(&disk, r.home.join("Volumes/Unplugged")).unwrap();
    let broken = line(&r, 1, false);
    assert!(
        broken.contains("broken") && broken.contains("not there"),
        "{broken}"
    );
    assert!(
        broken.contains("external disk") && broken.contains("install.sh"),
        "{broken}"
    );
    let mut out = Vec::new();
    report_models(&r.models, &r.home, false, "", &mut out);
    assert!(String::from_utf8_lossy(&out).contains("broken"));
    fs::rename(r.home.join("Volumes/Unplugged"), &disk).unwrap();
    assert!(line(&r, 1, false).contains("ready"));
}

#[test]
fn uninstall_removes_only_scands_clones_and_links() {
    let mut r = rig();
    let (alpha, beta) = (r.models[0].clone(), r.models[1].clone());
    put_files(&r.lm_studio(&alpha), &alpha, false);
    put_in_hub(&r.cache(), &beta);
    r.run().unwrap();
    // beta through links instead.
    let mut r2 = rig();
    put_files(&r2.lm_studio(&alpha), &alpha, false);
    r2.run_with(
        Download::No,
        false,
        Ops {
            clone: no_clone,
            shares: clone::shares_storage,
        },
    )
    .unwrap();
    for rig in [&r, &r2] {
        let mut out = Vec::new();
        uninstall_models(&rig.models, &rig.home, true, true, &mut out).unwrap();
        assert!(rig.scand_dir(0).exists(), "a dry run removes nothing");
        uninstall_models(&rig.models, &rig.home, false, true, &mut out).unwrap();
        assert!(
            !models_dir(&rig.home).exists(),
            "{}",
            String::from_utf8_lossy(&out)
        );
        for f in &alpha.files {
            let kept = fs::read(rig.lm_studio(&alpha).join(&f.path)).unwrap();
            assert_eq!(sha256(&kept), f.sha256, "LM Studio's copy is untouched");
        }
    }
    for f in &beta.files {
        let kept = fs::read(hub::snapshot_dir(&r.cache(), &beta).join(&f.path)).unwrap();
        assert_eq!(sha256(&kept), f.sha256, "the hub cache is untouched");
    }
    // A model folder that is itself a link (made by hand): left, and said.
    let r3 = rig();
    put_files(&r3.lm_studio(&alpha), &alpha, false);
    fs::create_dir_all(models_dir(&r3.home)).unwrap();
    std::os::unix::fs::symlink(r3.lm_studio(&alpha), r3.scand_dir(0)).unwrap();
    let mut out = Vec::new();
    uninstall_models(&r3.models, &r3.home, false, true, &mut out).unwrap();
    assert!(
        String::from_utf8_lossy(&out).contains("not scand's"),
        "{}",
        String::from_utf8_lossy(&out)
    );
    assert!(fs::symlink_metadata(r3.scand_dir(0)).is_ok());
    assert!(r3.lm_studio(&alpha).join("model.safetensors").is_file());
}

#[test]
#[allow(clippy::too_many_lines)] // the four kinds of entry, each checked
fn the_self_uninstall_removes_scands_entries_and_never_an_original() {
    // The four kinds of entry: scand's own download (into the hub cache,
    // then cloned), a clone of LM Studio's file, a link to LM Studio's file
    // (no clone possible), and a file put in scand's folder by hand.
    let mut r = rig();
    let (alpha, beta) = (r.models[0].clone(), r.models[1].clone());
    put_files(&r.lm_studio(&alpha), &alpha, false);
    r.run().unwrap();
    assert_eq!(r.record(1)["place"], "hub-cache", "{}", r.text());
    let notes = r.scand_dir(0).join("notes.txt");
    fs::write(&notes, b"mine").unwrap();
    let mut linked = rig();
    put_files(&linked.lm_studio(&alpha), &alpha, false);
    linked
        .run_with(
            Download::No,
            false,
            Ops {
                clone: no_clone,
                shares: clone::shares_storage,
            },
        )
        .unwrap();
    let link = linked.scand_dir(0).join("model.safetensors");
    assert!(
        fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    // The originals, byte for byte, before.
    let originals = |r: &Rig| -> Vec<(PathBuf, Vec<u8>)> {
        let mut files: Vec<PathBuf> = alpha
            .files
            .iter()
            .map(|f| r.lm_studio(&alpha).join(&f.path))
            .collect();
        files.extend(
            beta.files
                .iter()
                .map(|f| hub::repo_dir(&r.cache(), &beta).join("blobs").join(&f.blob))
                .filter(|p| p.exists()),
        );
        files
            .into_iter()
            .map(|p| {
                let bytes = fs::read(&p).unwrap();
                (p, bytes)
            })
            .collect()
    };
    // A real clone where this volume makes one (APFS): the entry scand made
    // from LM Studio's copy is recorded as a clone, a file of its own.
    let probe = r.home.join("clone-probe");
    fs::write(&probe, b"probe").unwrap();
    if clone::clone_file(&probe, &r.home.join("clone-probe-2")).is_ok() {
        for f in ["config.json", "model.safetensors"] {
            assert_eq!(r.record(0)["files"][f]["how"], "clone", "{f}");
            let meta = fs::symlink_metadata(r.scand_dir(0).join(f)).unwrap();
            assert!(meta.is_file(), "a clone is a regular file");
        }
        assert_eq!(r.record(1)["files"]["sub/weights.bin"]["how"], "clone");
    }
    assert_eq!(
        linked.record(0)["files"]["model.safetensors"]["how"],
        "link"
    );
    // The pinned files put in scand's folder by hand: the owner's.
    let mut own = rig();
    put_files(&own.scand_dir(0), &alpha, false);
    own.run_with(Download::No, false, Ops::REAL).unwrap();
    for f in ["config.json", "model.safetensors"] {
        assert_eq!(own.record(0)["files"][f]["how"], "own", "{f}");
    }
    let before = [originals(&r), originals(&linked)];
    assert_eq!(before[0].len(), 3, "LM Studio's two files and the download");
    let mut said = Vec::new();
    for rig in [&r, &linked, &own] {
        let app = rig.home.join("Applications/Scand.app");
        said.push(
            crate::install::remove_after_self_uninstall_with(&rig.home, &app, &rig.models, true)
                .unwrap(),
        );
    }
    // scand's entries are gone, and said: the download's clone, the clones,
    // the link.
    assert!(!r.scand_dir(1).exists());
    assert!(!r.scand_dir(0).join("config.json").exists());
    assert!(!r.scand_dir(0).join("model.safetensors").exists());
    assert!(!r.scand_dir(0).join(RECORD).exists());
    assert!(fs::symlink_metadata(&link).is_err());
    for removed in [
        format!(
            "removed from {}: {RECORD}, config.json, model.safetensors",
            r.scand_dir(0).display()
        ),
        format!(
            "removed from {}: {RECORD}, sub/weights.bin",
            r.scand_dir(1).display()
        ),
    ] {
        assert!(said[0].contains(&removed), "{removed}: {}", said[0]);
    }
    assert!(said[1].contains("model.safetensors"), "{}", said[1]);
    // The hand-placed file stays, and so do the pinned files put there by
    // hand, byte for byte, listed as kept.
    assert_eq!(fs::read(&notes).unwrap(), b"mine");
    assert!(said[0].contains("notes.txt"), "{}", said[0]);
    own.assert_served(0);
    assert!(
        said[2].contains("config.json") && said[2].contains("kept"),
        "{}",
        said[2]
    );
    // Every original is byte-identical: LM Studio's files (cloned from, and
    // linked to) and the download in the shared hub cache.
    assert_eq!([originals(&r), originals(&linked)], before);
    for (path, bytes) in before.iter().flatten() {
        assert_eq!(&fs::read(path).unwrap(), bytes, "{}", path.display());
    }
}

/// A file outside the home's scand folders that must survive.
fn sentinel(r: &Rig, rel: &str) -> PathBuf {
    let path = r.home.join("shared").join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"keep").unwrap();
    path
}

#[test]
fn uninstall_refuses_linked_scand_folders_and_removes_nothing() {
    for linked in ["support", "models"] {
        for purge in [false, true] {
            let r = rig();
            let keep = sentinel(&r, "alpha/model.safetensors");
            let keep_staging = sentinel(&r, ".alpha.new-1/.scand-staging");
            let support = models_dir(&r.home).parent().unwrap().to_path_buf();
            if linked == "support" {
                fs::create_dir_all(support.parent().unwrap()).unwrap();
                let target = r.home.join("shared-support");
                fs::create_dir_all(&target).unwrap();
                std::os::unix::fs::symlink(r.home.join("shared"), target.join("models")).unwrap();
                std::os::unix::fs::symlink(&target, &support).unwrap();
            } else {
                fs::create_dir_all(&support).unwrap();
                std::os::unix::fs::symlink(r.home.join("shared"), models_dir(&r.home)).unwrap();
            }
            // The whole uninstall refuses (its one folder check, before the
            // model lock): nothing removed.
            let opts = crate::install::UninstallOptions {
                purge,
                dry_run: false,
                home: r.home.clone(),
                launchd: false,
                applications: r.home.join("Applications"),
                lease_wait: std::time::Duration::from_millis(100),
                real_home: None,
            };
            let mut sys = NoLaunchd;
            let why = crate::install::uninstall(&opts, &mut sys, &mut Vec::new()).unwrap_err();
            assert!(why.contains("symbolic link"), "{linked}: {why}");
            assert!(keep.exists() && keep_staging.exists(), "{linked} {purge}");
            // And the removal itself refuses too.
            assert!(uninstall_models(&r.models, &r.home, false, true, &mut Vec::new()).is_err());
            assert!(keep.exists() && keep_staging.exists(), "{linked} {purge}");
        }
    }
}

/// A launchd that is never asked anything (`--home` uninstalls use none).
struct NoLaunchd;

impl crate::install::System for NoLaunchd {
    fn loaded(&mut self) -> Result<crate::install::Agent, String> {
        unreachable!()
    }
    fn bootout(&mut self) -> Result<(), String> {
        unreachable!()
    }
    fn quit_app(&mut self, _: &Path) -> Result<(), String> {
        unreachable!()
    }
    fn open_app(&mut self, _: &Path) -> Result<(), String> {
        unreachable!()
    }
    fn register(&mut self, _: &Path) -> Result<String, String> {
        unreachable!()
    }
    fn registration(&mut self, _: &Path) -> Result<String, String> {
        unreachable!()
    }
    fn unregister(&mut self, _: &Path) -> Result<(), String> {
        unreachable!()
    }
    fn job_program(&mut self) -> Result<Option<PathBuf>, String> {
        unreachable!()
    }
    fn forget_preferences(&mut self, _: &str) -> Result<(), String> {
        unreachable!()
    }
    fn identities(&mut self) -> Result<Vec<crate::install::Identity>, String> {
        Ok(Vec::new())
    }
    fn sign(&mut self, _: &Path, _: Option<&str>, _: &str) -> Result<(), String> {
        unreachable!()
    }
    fn verify(&mut self, _: &Path) -> Result<(), String> {
        unreachable!()
    }
}

#[test]
fn uninstall_removes_what_is_scands_and_keeps_and_lists_the_rest() {
    let mut r = rig();
    for m in r.models.clone() {
        put_files(&r.lm_studio(&m), &m, false);
    }
    r.run().unwrap();
    let models = models_dir(&r.home);
    // A file of the owner's in scand's folder, an unknown folder, a stale
    // staging folder of scand's (marked) and one that is not (no marker).
    fs::write(r.scand_dir(0).join("notes.txt"), b"mine").unwrap();
    fs::create_dir_all(models.join("other")).unwrap();
    // A staging folder an earlier run left after writing its record: its
    // entries are proven and go. One left before its record: its entry
    // proves nothing and stays (the marker goes).
    let stale = folder::make_staging(&models, &r.models[1]).unwrap();
    fs::create_dir_all(stale.join("sub")).unwrap();
    fs::write(stale.join("sub/weights.bin"), b"half").unwrap();
    let recorded = folder::make_staging(&models, &r.models[1]).unwrap();
    fs::create_dir_all(recorded.join("sub")).unwrap();
    fs::write(recorded.join("sub/weights.bin"), b"made").unwrap();
    let made = fs::metadata(recorded.join("sub/weights.bin")).unwrap();
    let mut entry = pin::Identity::of(&made).to_json();
    entry["how"] = json!("clone");
    fs::write(
        recorded.join(RECORD),
        json!({"format": pin::RECORD_FORMAT, "files": {"sub/weights.bin": entry}}).to_string(),
    )
    .unwrap();
    let unmarked = models.join(".alpha.new-999999");
    fs::create_dir_all(&unmarked).unwrap();
    fs::write(unmarked.join("config.json"), b"?").unwrap();
    let mut out = Vec::new();
    uninstall_models(&r.models, &r.home, false, true, &mut out).unwrap();
    let text = String::from_utf8_lossy(&out);
    assert!(!recorded.exists(), "{text}");
    assert_eq!(fs::read(stale.join("sub/weights.bin")).unwrap(), b"half");
    assert!(!stale.join(".scand-staging").exists());
    assert!(!r.scand_dir(1).exists(), "{text}");
    assert_eq!(fs::read(r.scand_dir(0).join("notes.txt")).unwrap(), b"mine");
    assert!(
        !r.scand_dir(0).join("config.json").exists(),
        "the clones went"
    );
    assert!(!r.scand_dir(0).join(RECORD).exists());
    assert!(models.join("other").is_dir() && unmarked.join("config.json").exists());
    for kept in ["notes.txt", "other", ".alpha.new-999999", "sub/weights.bin"] {
        assert!(text.contains(kept), "{kept}: {text}");
    }
    // A clone the owner replaced with a file of their own is theirs.
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    r.run().unwrap();
    let entry = r.scand_dir(0).join("config.json");
    fs::remove_file(&entry).unwrap();
    fs::write(&entry, content("alpha", "config.json", 300)).unwrap();
    uninstall_models(&r.models, &r.home, false, true, &mut Vec::new()).unwrap();
    assert!(entry.exists(), "not the inode scand made");
    // The self-uninstall (no staging cleanup) keeps a staging folder whole.
    let mut r = rig();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    r.run().unwrap();
    let left = folder::make_staging(&models_dir(&r.home), &alpha).unwrap();
    let mut out = Vec::new();
    uninstall_models(&r.models, &r.home, false, false, &mut out).unwrap();
    assert!(left.join(".scand-staging").is_file());
    assert!(String::from_utf8_lossy(&out).contains("staging folder"));
}

#[test]
fn a_record_entry_without_a_proven_identity_never_removes_a_file() {
    // The earlier record format (a bare word, no identity), an entry with
    // an identity that does not match, a name that is not pinned, and a kind
    // that differs from the record: each file is kept and listed.
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    r.run().unwrap();
    let dir = r.scand_dir(0);
    let mut record = r.record(0);
    record["files"]["config.json"] = json!("clone");
    record["files"]["model.safetensors"]["ino"] = json!(1);
    record["files"]["extra.bin"] = json!({"how": "clone"});
    fs::write(dir.join("extra.bin"), b"mine").unwrap();
    fs::write(dir.join(RECORD), record.to_string()).unwrap();
    let mut out = Vec::new();
    uninstall_models(&r.models, &r.home, false, true, &mut out).unwrap();
    let text = String::from_utf8_lossy(&out);
    r.assert_served(0);
    assert_eq!(fs::read(dir.join("extra.bin")).unwrap(), b"mine");
    for kept in ["config.json", "model.safetensors", "extra.bin"] {
        assert!(text.contains(kept), "{kept}: {text}");
    }
    // A link recorded as a clone (the kind differs): kept, never followed.
    let mut r = rig();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    r.run_with(
        Download::No,
        false,
        Ops {
            clone: no_clone,
            shares: clone::shares_storage,
        },
    )
    .unwrap();
    let dir = r.scand_dir(0);
    let mut record = r.record(0);
    record["files"]["model.safetensors"]["how"] = json!("clone");
    fs::write(dir.join(RECORD), record.to_string()).unwrap();
    uninstall_models(&r.models, &r.home, false, true, &mut Vec::new()).unwrap();
    assert!(
        fs::symlink_metadata(dir.join("model.safetensors"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(r.lm_studio(&alpha).join("model.safetensors").is_file());
}

#[test]
fn a_pinned_file_replaced_by_hand_is_recorded_as_the_owners_and_kept_on_uninstall() {
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    r.run().unwrap();
    // The owner replaces scand's clone with a copy of the same bytes.
    let entry = r.scand_dir(0).join("model.safetensors");
    let bytes = fs::read(&entry).unwrap();
    fs::remove_file(&entry).unwrap();
    fs::write(&entry, &bytes).unwrap();
    // The next install verifies it, uses it, and records it as the owner's,
    // with its new identity (not as scand's clone).
    r.run().unwrap();
    r.assert_served(0);
    assert_eq!(r.record(0)["files"]["model.safetensors"]["how"], "own");
    assert_ne!(r.record(0)["files"]["config.json"]["how"], "own");
    // An uninstall keeps it, and removes scand's own clone beside it.
    let mut out = Vec::new();
    uninstall_models(&r.models, &r.home, false, true, &mut out).unwrap();
    assert_eq!(fs::read(&entry).unwrap(), bytes);
    assert!(!r.scand_dir(0).join("config.json").exists());
    assert!(String::from_utf8_lossy(&out).contains("model.safetensors"));
}

#[test]
fn install_and_uninstall_exclude_each_other() {
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    r.run().unwrap();
    let held = begin_uninstall(&r.home, false).unwrap();
    assert!(held.is_some());
    let why = r.run().unwrap_err();
    assert!(why.contains("another scand install or uninstall"), "{why}");
    assert!(begin_uninstall(&r.home, false).is_err());
    drop(held);
    assert!(r.run().is_ok());
    // The lock file is outside every removed folder and stays.
    let lock = crate::vision::cache::caches_root(&r.home)
        .join("scand")
        .join(folder::LOCK_FILE);
    uninstall_models(&r.models, &r.home, false, true, &mut Vec::new()).unwrap();
    assert!(lock.is_file());
}

// ---- the load-time check ----------------------------------------------------------------------

#[test]
fn the_engines_check_accepts_the_installed_files_and_refuses_changed_ones() {
    let mut r = rig();
    let alpha = r.models[0].clone();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    let no_clone = Ops {
        clone: no_clone,
        shares: clone::shares_storage,
    };
    r.run_with(Download::No, false, no_clone).unwrap();
    let dir = r.scand_dir(0);
    let pin = pin_of(&alpha);
    let files = pin::ModelFiles::open_pinned(&dir, &pin, true).unwrap();
    assert!(files.checked());
    assert_eq!(
        files.read("config.json").unwrap(),
        content("alpha", "config.json", 300)
    );
    // The link's target replaced with a file of the same size: refused.
    let target = r.lm_studio(&alpha).join("model.safetensors");
    let mut bytes = fs::read(&target).unwrap();
    bytes[10] ^= 1;
    fs::remove_file(&target).unwrap();
    fs::write(&target, &bytes).unwrap();
    let why = pin::ModelFiles::open_pinned(&dir, &pin, true).unwrap_err();
    assert!(
        why.contains("model.safetensors changed since it was verified")
            && why.contains("install.sh"),
        "{why}"
    );
    // A folder named explicitly is not checked (it opts out of the pin).
    assert!(pin::ModelFiles::open_pinned(&dir, &pin, false).is_ok());
    // No record, or one of another revision: refused.
    let record = fs::read(dir.join(RECORD)).unwrap();
    let mut other = pin.clone();
    other.revision = "f".repeat(40);
    let why = pin::ModelFiles::open_pinned(&dir, &other, true).unwrap_err();
    assert!(why.contains("verified as"), "{why}");
    fs::remove_file(dir.join(RECORD)).unwrap();
    let why = pin::ModelFiles::open_pinned(&dir, &pin, true).unwrap_err();
    assert!(why.contains("no record"), "{why}");
    fs::write(dir.join(RECORD), record).unwrap();
    // A file only touched (same bytes, new time): refused as well.
    let mut r = rig();
    put_files(&r.lm_studio(&alpha), &alpha, false);
    r.run().unwrap();
    let dir = r.scand_dir(0);
    let config = dir.join("config.json");
    let file = fs::OpenOptions::new().write(true).open(&config).unwrap();
    file.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5))
        .unwrap();
    drop(file);
    assert!(pin::ModelFiles::open_pinned(&dir, &pin, true).is_err());
}

#[test]
fn the_compiled_manifest_is_what_the_engines_check_against() {
    for model in manifest::pinned() {
        assert_eq!(pin::pinned(&model.name).unwrap(), pin_of(model));
    }
    assert!(pin::pinned("nothing").is_err());
}

// ---- what the install requires ------------------------------------------------------------------

#[test]
fn a_model_the_readers_need_that_is_not_ready_stops_the_install() {
    let models = models();
    let ready = Outcome::Ready {
        place: Place::Own,
        source: PathBuf::new(),
        hows: Vec::new(),
        changed: false,
    };
    let outcomes = [ready, Outcome::Missing];
    let mut out = Vec::new();
    assert!(require(&models, &outcomes, &["alpha"], false, &mut out).is_ok());
    assert!(require(&models, &outcomes, &[], false, &mut out).is_ok());
    let why = require(&models, &outcomes, &["alpha", "beta"], false, &mut out).unwrap_err();
    assert!(
        why.contains("engine:beta")
            && why.contains("the programs, the configuration and the service were not changed"),
        "{why}"
    );
    // A dry run says so and goes on.
    assert!(require(&models, &outcomes, &["beta"], true, &mut out).is_ok());
    assert!(String::from_utf8_lossy(&out).contains("would stop here"));
}

#[test]
fn a_hub_cache_inside_scands_model_folder_is_refused() {
    let mut r = rig();
    let inside = models_dir(&r.home).join("alpha/cache");
    let home = r.home.clone();
    r.paths = Paths::from_env(&home, &|name| {
        (name == "HF_HUB_CACHE").then(|| inside.clone().into_os_string())
    });
    let why = r.run().unwrap_err();
    assert!(why.contains("inside scand's model folder"), "{why}");
    assert!(!models_dir(&r.home).exists(), "nothing made");
}

// ---- the manifest and the clone check ------------------------------------------------------------

#[test]
fn a_manifest_with_reserved_or_colliding_names_is_refused() {
    let file =
        |p: &str| json!({"path": p, "size": 3, "sha256": "a".repeat(64), "blob": "b".repeat(40)});
    let m = |files: Vec<serde_json::Value>| {
        json!({"models": [{"name": "ok", "repo": "o/r", "revision": "c".repeat(40),
            "licence": "x", "files": files}]})
        .to_string()
    };
    assert!(manifest::parse(&m(vec![file("config.json"), file("sub/x.bin")])).is_ok());
    for files in [
        vec![file(".scand-source.json")],
        vec![file("sub/.SCAND-staging")],
        vec![file("Config.json"), file("config.json")],
        vec![file("sub"), file("Sub/x.bin")],
    ] {
        assert!(manifest::parse(&m(files.clone())).is_err(), "{files:?}");
    }
}

#[test]
fn the_clone_check_tells_a_clone_from_a_copy() {
    let scratch = Scratch::new("clone-check");
    let (a, b, c) = (scratch.path("a"), scratch.path("b"), scratch.path("c"));
    let bytes = content("x", "y", 3 << 20);
    fs::write(&a, &bytes).unwrap();
    // Two distinct files with the same bytes: not shown to share storage.
    fs::write(&b, &bytes).unwrap();
    assert!(!clone::shares_storage(&a, &b, 3 << 20).unwrap());
    // A clone does; one rewritten at a sampled place (the middle) does not.
    clone::clone_file(&a, &c).unwrap();
    assert!(clone::shares_storage(&a, &c, 3 << 20).unwrap());
    let file = fs::OpenOptions::new().write(true).open(&c).unwrap();
    std::os::unix::fs::FileExt::write_all_at(&file, &[0xff; 4096], 3 << 19).unwrap();
    file.sync_all().unwrap();
    drop(file);
    assert!(!clone::shares_storage(&a, &c, 3 << 20).unwrap());
}

/// The real check, read-only: this Mac's LM Studio copies verify against
/// the pinned manifest. Writes nothing (a dry run, and scand's model folder
/// is a scratch folder). Run with `cargo test real_lm_studio -- --ignored`.
#[test]
#[ignore = "reads the real home folder's LM Studio models (about 2 GB)"]
fn real_lm_studio_copies_verify_against_the_manifest() {
    let scratch = Scratch::new("models-real");
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let mut paths = Paths::from_env(&home, &|name| std::env::var_os(name));
    paths.models = scratch.path("models");
    let step = Step {
        models: manifest::pinned(),
        paths: &paths,
        download: Download::No,
        dry_run: true,
        ops: Ops::REAL,
        home_arg: "",
    };
    let mut out = Vec::new();
    let started = std::time::Instant::now();
    let outcomes = provision(&step, &mut FakeHub::new(&[]), &mut |_, _| false, &mut out).unwrap();
    let text = String::from_utf8_lossy(&out);
    println!("{text}checked in {:.1} s", started.elapsed().as_secs_f64());
    for o in &outcomes {
        assert_eq!(place_of(o), Some(Place::LmStudio), "{text}");
    }
    assert!(!paths.models.exists());
}

/// The real files through the whole path, and what the engines' load-time
/// check costs: a scratch home whose LM Studio folders are links to this
/// Mac's, provisioned for real (clones or links in the scratch folder; the
/// LM Studio files are only read), then the check of each model folder
/// timed against opening the same files unchecked. Run with
/// `cargo test real_load_check -- --ignored --nocapture`.
#[test]
#[ignore = "reads the real home folder's LM Studio models (about 2 GB)"]
fn real_load_check_passes_and_costs_little() {
    let real_home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let scratch = Scratch::new("models-load-check");
    let home = scratch.path("home");
    for model in manifest::pinned() {
        let (owner, name) = model.owner_and_name();
        let dir = home.join(".lmstudio/models").join(owner);
        fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(
            real_home.join(".lmstudio/models").join(owner).join(name),
            dir.join(name),
        )
        .unwrap();
    }
    let paths = Paths::below(&home);
    let step = Step {
        models: manifest::pinned(),
        paths: &paths,
        download: Download::No,
        dry_run: false,
        ops: Ops::REAL,
        home_arg: "",
    };
    let mut out = Vec::new();
    let outcomes = provision(&step, &mut FakeHub::new(&[]), &mut |_, _| false, &mut out).unwrap();
    let text = String::from_utf8_lossy(&out);
    println!("{text}");
    for (model, o) in manifest::pinned().iter().zip(&outcomes) {
        assert_eq!(place_of(o), Some(Place::LmStudio), "{text}");
        let dir = paths.models.join(&model.name);
        let pin = pin_of(model);
        let time = |checked: bool| {
            let mut runs: Vec<f64> = (0..200)
                .map(|_| {
                    let started = std::time::Instant::now();
                    let files = pin::ModelFiles::open_pinned(&dir, &pin, checked).unwrap();
                    assert_eq!(files.checked(), checked);
                    started.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            runs.sort_by(f64::total_cmp);
            (runs[runs.len() / 2], runs[runs.len() * 99 / 100])
        };
        let (plain, plain_p99) = time(false);
        let (checked, checked_p99) = time(true);
        println!(
            "{}: open {plain:.0} us (p99 {plain_p99:.0}), open and check {checked:.0} us \
             (p99 {checked_p99:.0}): the check adds {:.0} us",
            model.name,
            checked - plain
        );
    }
}

/// The real hub through the real `curl`, a few kilobytes: the pinned
/// revisions' file lists match the manifest, and each small (non-LFS) file
/// fetched has the pinned SHA-256. Writes nothing. Run with
/// `cargo test real_hub -- --ignored` (needs the network).
#[test]
#[ignore = "fetches a few kilobytes from huggingface.co"]
fn real_hub_serves_the_pinned_revisions() {
    let mut curl = super::Curl::system();
    for model in manifest::pinned() {
        hub::check_upstream(model, &mut curl).unwrap();
        for file in model.files.iter().filter(|f| !f.is_lfs()) {
            let url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                model.repo, model.revision, file.path
            );
            let mut bytes = Vec::new();
            curl.fetch(&url, 0, file.size, &mut |b: &[u8]| {
                bytes.extend_from_slice(b);
                Ok(())
            })
            .unwrap();
            assert_eq!(sha256(&bytes), file.sha256, "{url}");
            // And a resumed fetch gives the rest.
            let mut tail = Vec::new();
            curl.fetch(&url, 100, file.size - 100, &mut |b: &[u8]| {
                tail.extend_from_slice(b);
                Ok(())
            })
            .unwrap();
            assert_eq!(tail, bytes[100..], "{url}");
        }
    }
    let gone = manifest::parse(
        &json!({"models": [{"name": "x", "repo": "mlx-community/PaddleOCR-VL-1.8-8bit",
            "revision": "0".repeat(40), "licence": "x",
            "files": [{"path": "config.json", "size": 1, "sha256": "a".repeat(64),
                "blob": "b".repeat(40)}]}]})
        .to_string(),
    )
    .unwrap();
    let why = hub::check_upstream(&gone[0], &mut curl).unwrap_err();
    assert!(why.contains("not on Hugging Face any more"), "{why}");
}
