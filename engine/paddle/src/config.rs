//! Model configuration from the model directory's `config.json` and
//! `preprocessor_config.json`. Only the fields this engine uses are read, and
//! values the engine hard-codes are checked against the file.

use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch: usize,
    pub merge: usize,
    pub pos_grid: usize,
    pub ln_eps: f32,
}

#[derive(Debug, Clone)]
pub struct TextConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub mrope_section: [usize; 3],
}

#[derive(Debug, Clone)]
pub struct Preprocess {
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct Config {
    pub vision: VisionConfig,
    pub text: TextConfig,
    pub pre: Preprocess,
    pub group_size: usize,
    pub bits: usize,
    pub image_token: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub eos: u32,
}

#[derive(Debug)]
pub struct ConfigError(pub String);
impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ConfigError {}

fn get<'a>(v: &'a Value, path: &[&str]) -> Result<&'a Value, ConfigError> {
    let mut cur = v;
    for p in path {
        cur = cur.get(p).ok_or_else(|| ConfigError(format!("missing {}", path.join("."))))?;
    }
    Ok(cur)
}
fn uz(v: &Value, path: &[&str]) -> Result<usize, ConfigError> {
    get(v, path)?
        .as_u64()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| ConfigError(format!("{} not an integer", path.join("."))))
}
fn fl(v: &Value, path: &[&str]) -> Result<f32, ConfigError> {
    get(v, path)?.as_f64().map(|x| x as f32).ok_or_else(|| ConfigError(format!("{} not a number", path.join("."))))
}
fn u32of(v: &Value, path: &[&str]) -> Result<u32, ConfigError> {
    u32::try_from(uz(v, path)?).map_err(|_| ConfigError(format!("{} out of range", path.join("."))))
}
fn arr3(v: &Value, path: &[&str]) -> Result<[f32; 3], ConfigError> {
    let a = get(v, path)?.as_array().ok_or_else(|| ConfigError(format!("{} not an array", path.join("."))))?;
    if a.len() != 3 {
        return Err(ConfigError(format!("{} must have 3 entries", path.join("."))));
    }
    let mut out = [0f32; 3];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64().ok_or_else(|| ConfigError("non-number".into()))? as f32;
    }
    Ok(out)
}

fn read_json(p: &Path) -> Result<Value, ConfigError> {
    let s = std::fs::read_to_string(p).map_err(|e| ConfigError(format!("{}: {e}", p.display())))?;
    serde_json::from_str(&s).map_err(|e| ConfigError(format!("{}: {e}", p.display())))
}

impl Config {
    pub fn load(model_dir: &Path) -> Result<Config, ConfigError> {
        let c = read_json(&model_dir.join("config.json"))?;
        let p = read_json(&model_dir.join("preprocessor_config.json"))?;
        Config::from_values(c, p)
    }

    /// From the bytes of `config.json` and `preprocessor_config.json`.
    pub fn from_json(config: &[u8], preprocessor: &[u8]) -> Result<Config, ConfigError> {
        let c = serde_json::from_slice(config).map_err(|e| ConfigError(format!("config.json: {e}")))?;
        let p = serde_json::from_slice(preprocessor).map_err(|e| ConfigError(format!("preprocessor_config.json: {e}")))?;
        Config::from_values(c, p)
    }

    fn from_values(c: Value, p: Value) -> Result<Config, ConfigError> {
        let sec = get(&c, &["rope_scaling", "mrope_section"])?.as_array().ok_or_else(|| ConfigError("mrope_section".into()))?;
        let sec: Vec<usize> = sec.iter().filter_map(Value::as_u64).filter_map(|x| usize::try_from(x).ok()).collect();
        if sec.len() != 3 {
            return Err(ConfigError("mrope_section must have 3 entries".into()));
        }
        let vision = VisionConfig {
            hidden: uz(&c, &["vision_config", "hidden_size"])?,
            layers: uz(&c, &["vision_config", "num_hidden_layers"])?,
            heads: uz(&c, &["vision_config", "num_attention_heads"])?,
            intermediate: uz(&c, &["vision_config", "intermediate_size"])?,
            patch: uz(&c, &["vision_config", "patch_size"])?,
            merge: uz(&c, &["vision_config", "spatial_merge_size"])?,
            pos_grid: uz(&c, &["vision_config", "image_size"])? / uz(&c, &["vision_config", "patch_size"])?,
            ln_eps: fl(&c, &["vision_config", "layer_norm_eps"])?,
        };
        let text = TextConfig {
            hidden: uz(&c, &["hidden_size"])?,
            layers: uz(&c, &["num_hidden_layers"])?,
            heads: uz(&c, &["num_attention_heads"])?,
            kv_heads: uz(&c, &["num_key_value_heads"])?,
            head_dim: uz(&c, &["head_dim"])?,
            intermediate: uz(&c, &["intermediate_size"])?,
            vocab: uz(&c, &["vocab_size"])?,
            rms_eps: fl(&c, &["rms_norm_eps"])?,
            rope_theta: fl(&c, &["rope_theta"])?,
            mrope_section: [sec[0], sec[1], sec[2]],
        };
        let pre = Preprocess {
            min_pixels: uz(&p, &["min_pixels"])?,
            max_pixels: uz(&p, &["max_pixels"])?,
            mean: arr3(&p, &["image_mean"])?,
            std: arr3(&p, &["image_std"])?,
        };
        let cfg = Config {
            vision,
            text,
            pre,
            group_size: uz(&c, &["quantization", "group_size"])?,
            bits: uz(&c, &["quantization", "bits"])?,
            image_token: u32of(&c, &["image_token_id"])?,
            vision_start: u32of(&c, &["vision_start_token_id"])?,
            vision_end: u32of(&c, &["vision_end_token_id"])?,
            eos: u32of(&c, &["eos_token_id"])?,
        };
        cfg.check()?;
        Ok(cfg)
    }

    /// The kernels hard-code these shapes; refuse anything else.
    fn check(&self) -> Result<(), ConfigError> {
        let v = &self.vision;
        let t = &self.text;
        let ok = v.hidden == 1152
            && v.heads == 16
            && v.patch == 14
            && v.merge == 2
            && v.intermediate == 4304
            && t.hidden == 1024
            && t.head_dim == 128
            && t.heads == 16
            && t.kv_heads == 2
            && t.mrope_section.iter().sum::<usize>() == t.head_dim / 2
            && self.bits == 8
            && self.group_size == 64;
        if ok { Ok(()) } else { Err(ConfigError(format!("unsupported model shape: {self:?}"))) }
    }
}
