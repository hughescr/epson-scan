//! OvisOCR2 inference engine: a single-purpose Rust + Metal implementation of
//! the Qwen3.5-0.8B vision-language architecture with MLX 8-bit weights,
//! built for one call pattern (whole-page OCR, one fixed prompt, greedy,
//! batches of pages, encoded in groups of one patch grid and decoded together
//! whatever their grids).
//!
//! `unsafe` is confined to [`sys`] (Metal and mmap).
//!
//! SPDX-License-Identifier: GPL-3.0-or-later. The Metal compute wrapper in
//! [`sys`] is adapted from erisinky (GPL-3.0-or-later,
//! https://github.com/Eriskii/erisinky). `scand` runs this engine as a
//! separate process over a pipe (`ovis-serve`) and links none of its code.

pub mod config;
mod fault;
/// The load-time check of scand's model folder against what `scand install`
/// verified (a file of scand's, shared so that the two cannot drift apart;
/// formatted by scand's settings).
#[rustfmt::skip]
#[path = "../../../src/models/pin.rs"]
pub mod pin;
pub mod pipeline;
pub mod preprocess;
pub mod profile;
pub mod prompt;
pub mod refdump;
pub mod repeat;
pub mod score;
pub mod serve;
pub mod spec;
pub mod sys;
pub mod text;
pub mod tokenizer;
pub mod vision;
pub mod weights;

use std::path::{Path, PathBuf};

pub use pipeline::{Engine, Error, PageText, ReadOptions, Timings, read_pages};

/// Metal source for all kernels, compiled once at startup (text.metal uses
/// helpers defined in vision.metal).
pub const KERNELS: &str = concat!(include_str!("kernels/vision.metal"), "\n", include_str!("kernels/text.metal"));

/// Default model directory: `OVIS_MODEL_DIR`, else scand's model folder,
/// which scand's `./install.sh` fills (read-only here).
pub fn default_model_dir() -> PathBuf {
    std::env::var_os("OVIS_MODEL_DIR").map_or_else(
        || {
            let home = std::env::var_os("HOME").unwrap_or_default();
            Path::new(&home).join("Library/Application Support/scand/models/ovis")
        },
        PathBuf::from,
    )
}

/// What to do about a model folder that is not there, if it is not.
pub fn missing_model_hint(dir: &Path) -> Option<String> {
    (!dir.is_dir())
        .then(|| format!("the model folder {} is missing: run ./install.sh in the scand checkout to install the models, or pass --model-dir", dir.display()))
}

/// Loaded model: device, mmapped weights, config and vision encoder.
pub struct Model {
    pub gpu: sys::Gpu,
    pub cfg: config::Config,
    pub vision: vision::Vision,
    pub text: text::Text,
    // Declared last so it drops after everything holding offsets into it.
    pub weights: weights::Weights,
}

impl Model {
    /// Load the model in `dir`: its pinned files are opened once (and, in
    /// scand's model folder, checked against what the install verified; see
    /// [`pin`]), then read and mapped from those descriptors.
    pub fn load(dir: &Path) -> Result<Model, String> {
        Model::load_files(&pin::ModelFiles::open(dir, "ovis")?)
    }

    /// Load the model from files already opened.
    pub fn load_files(files: &pin::ModelFiles) -> Result<Model, String> {
        let cfg = config::Config::from_json(&files.read("config.json").map_err(|e| e.to_string())?)?;
        let gpu = sys::Gpu::new(KERNELS)?;
        let st = files.dir().join("model.safetensors");
        let weights = weights::Weights::open_file(&gpu, files.file("model.safetensors").map_err(|e| e.to_string())?, &st)?;
        let vision = vision::Vision::new(&gpu, &weights, &cfg)?;
        let text = text::Text::new(&gpu, &weights, &cfg)?;
        Ok(Model { gpu, cfg, vision, text, weights })
    }
}
