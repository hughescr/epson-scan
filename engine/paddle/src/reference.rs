//! Reader for the reference dumps written by `ref/dump_reference.py`.

use serde_json::Value;
use std::path::{Path, PathBuf};

pub struct RefInput {
    pub name: String,
    pub image: PathBuf,
    pub grid: (usize, usize),
    pub input_ids: Vec<u32>,
    pub tokens: Vec<u32>,
    pub text: String,
    dir: PathBuf,
    tensors: Value,
}

pub struct RefSet {
    pub inputs: Vec<RefInput>,
    pub torch_interp: bool,
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().map(|a| a.iter().filter_map(Value::as_u64).filter_map(|x| u32::try_from(x).ok()).collect()).unwrap_or_default()
}

impl RefSet {
    pub fn load(dir: &Path) -> Result<RefSet, String> {
        let s = std::fs::read_to_string(dir.join("index.json")).map_err(|e| format!("{}: {e}", dir.display()))?;
        let v: Value = serde_json::from_str(&s).map_err(|e| e.to_string())?;
        let mut inputs = Vec::new();
        for e in v["inputs"].as_array().ok_or("no inputs")? {
            let g = ids(&e["grid_thw"]);
            if g.len() != 3 {
                return Err("bad grid".into());
            }
            inputs.push(RefInput {
                name: e["name"].as_str().unwrap_or_default().to_string(),
                image: PathBuf::from(e["image"].as_str().unwrap_or_default()),
                grid: (g[1] as usize, g[2] as usize),
                input_ids: ids(&e["input_ids"]),
                tokens: ids(&e["tokens"]),
                text: e["text"].as_str().unwrap_or_default().to_string(),
                dir: dir.to_path_buf(),
                tensors: e["tensors"].clone(),
            });
        }
        Ok(RefSet { inputs, torch_interp: v["torch_interp"].as_bool().unwrap_or(false) })
    }
}

impl RefInput {
    /// A dumped tensor as f32 plus its shape.
    pub fn tensor(&self, stem: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let t = &self.tensors[stem];
        let file = t["file"].as_str().ok_or_else(|| format!("{}: no tensor {stem}", self.name))?;
        let shape: Vec<usize> = ids(&t["shape"]).into_iter().map(|x| x as usize).collect();
        let b = std::fs::read(self.dir.join(file)).map_err(|e| e.to_string())?;
        let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        if v.len() != shape.iter().product::<usize>() {
            return Err(format!("{}: {stem} size mismatch", self.name));
        }
        Ok((v, shape))
    }
}
