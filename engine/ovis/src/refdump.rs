//! Reader for the reference dumps written by `ref/ovis_ref.py dump`
//! (little-endian f32/i32 files plus `index.json`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Deserialize)]
struct TensorEntry {
    file: String,
    shape: Vec<usize>,
}

#[derive(Deserialize)]
pub struct Index {
    pub image: String,
    pub variant: String,
    pub orig_hw: [usize; 2],
    pub grid_thw: [usize; 3],
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub rope_delta: i32,
    pub n_tokens: usize,
    tensors: HashMap<String, TensorEntry>,
}

pub struct RefCase {
    pub dir: PathBuf,
    pub index: Index,
}

/// Default dump location (scratch), overridable with `OVIS_REF_DIR`.
pub fn ref_root() -> PathBuf {
    std::env::var_os("OVIS_REF_DIR").map_or_else(|| std::env::temp_dir().join("engine-ovis/refdump"), PathBuf::from)
}

/// For a test that compares against the dumps: `true` when every one of
/// `variants` (`bf16`, `f32`) has a non-empty directory under [`ref_root`].
/// Otherwise a `SKIPPED:` line naming the directories and how to produce
/// them, and `false`; with `OVIS_REQUIRE_REF=1` a panic instead, so that a
/// verification run cannot pass without the comparison.
pub fn present(variants: &[&str]) -> bool {
    let root = ref_root();
    let missing: Vec<String> = variants
        .iter()
        .map(|v| root.join(v))
        .filter(|d| std::fs::read_dir(d).map_or(true, |mut entries| entries.next().is_none()))
        .map(|d| d.display().to_string())
        .collect();
    if missing.is_empty() {
        return true;
    }
    let msg = format!(
        "reference dumps missing at {}; produce them with `ref/ovis_ref.py dump ... --f32` (ARCHITECTURE.md, section 9, needs the GPU) or set OVIS_REF_DIR",
        missing.join(", ")
    );
    if std::env::var_os("OVIS_REQUIRE_REF").is_some_and(|v| v == "1") {
        panic!("{msg} (OVIS_REQUIRE_REF=1)");
    }
    eprintln!("SKIPPED: {msg}");
    false
}

impl RefCase {
    pub fn open(dir: &Path) -> Result<RefCase, String> {
        let p = dir.join("index.json");
        let s = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let index = serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))?;
        Ok(RefCase { dir: dir.to_path_buf(), index })
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], String> {
        Ok(&self.index.tensors.get(name).ok_or_else(|| format!("no tensor {name}"))?.shape)
    }

    fn raw(&self, name: &str) -> Result<Vec<u8>, String> {
        let t = self.index.tensors.get(name).ok_or_else(|| format!("no tensor {name}"))?;
        let p = self.dir.join(&t.file);
        std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        Ok(self.raw(name)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    pub fn i32(&self, name: &str) -> Result<Vec<i32>, String> {
        Ok(self.raw(name)?.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect())
    }
}

/// Error statistics of `got` against `want`.
#[derive(Debug, Clone, Copy)]
pub struct Diff {
    pub max_abs: f32,
    /// max |got - want| / max |want| (scale-relative).
    pub max_rel_to_scale: f32,
    pub rms: f32,
    pub ref_max: f32,
}

pub fn diff(got: &[f32], want: &[f32]) -> Diff {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let mut max_abs = 0f32;
    let mut ref_max = 0f32;
    let mut sq = 0f64;
    for (&g, &w) in got.iter().zip(want) {
        let d = (g - w).abs();
        max_abs = max_abs.max(if d.is_nan() { f32::INFINITY } else { d });
        ref_max = ref_max.max(w.abs());
        sq += f64::from(d) * f64::from(d);
    }
    let rms = (sq / got.len().max(1) as f64).sqrt() as f32;
    Diff { max_abs, max_rel_to_scale: max_abs / ref_max.max(f32::MIN_POSITIVE), rms, ref_max }
}
