//! PaddleOCR-VL 1.8 inference engine: Rust + hand-written Metal kernels,
//! built for one job: OCR of many block crops with the fixed prompt `OCR:`,
//! greedy decoding, whole batch at once. See ARCHITECTURE.md.
//!
//! Licence: GPL-3.0-or-later. The Metal compute wrapper in [`sys`] and the
//! argmax kernels in `text.metal` are adapted from erisinky
//! (https://github.com/Eriskii/erisinky, GPL-3.0-or-later). `scand` runs this
//! engine as a separate process over a pipe (`paddle-serve`) and links none
//! of its code.

pub mod api;
pub mod config;
pub mod num;
pub mod preprocess;
pub mod profile;
pub mod reference;
pub mod serve;
pub mod sys;
pub mod text;
pub mod tokenizer;
pub mod vision;
pub mod weights;

use std::path::{Path, PathBuf};

pub const KERNEL_SRC: &str = concat!(include_str!("kernels.metal"), include_str!("text.metal"));
pub const KERNELS: &[&str] = &[
    "gemm_q8",
    "gemm_bf16",
    "layernorm",
    "rope_vision",
    "attn_vision",
    "add_pos_embed",
    "merge2x2",
    "embed_tokens",
    "rmsnorm",
    "rope_text",
    "attn_text_prefill",
    "attn_decode_part",
    "attn_decode_merge",
    "swiglu",
    "qmv1_1",
    "qmv2_1",
    "qmv4_1",
    "qmv8_1",
    "qmv16_1",
    "qmv32_1",
    "qmvb1_8",
    "qmvb2_8",
    "qmvb4_8",
    "qmvb4_4",
    "qmvb2_16",
    "head_argmax4",
    "head_argmax1",
    "argmax_partials",
    "copy16",
    "argmax_rows",
];

/// Default model location: `PADDLE_MODEL_DIR`, else scand's model folder,
/// which scand's `./install.sh` fills (read-only here).
pub fn default_model_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    std::env::var_os("PADDLE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("Library/Application Support/scand/models/paddle"))
}

/// What to do about a model folder that is not there, if it is not.
pub fn missing_model_hint(dir: &Path) -> Option<String> {
    (!dir.is_dir()).then(|| {
        format!(
            "the model folder {} is missing: run ./install.sh in the scand checkout to install the models, or pass --model-dir",
            dir.display()
        )
    })
}

pub struct Engine {
    pub cfg: config::Config,
    pub gpu: sys::Gpu,
    pub weights: weights::Weights,
    pub vision: vision::Vision,
    pub text: text::Text,
    pub tokenizer: tokenizer::Tokenizer,
}

impl Engine {
    pub fn load(model_dir: &Path) -> Result<Engine, Box<dyn std::error::Error>> {
        let cfg = config::Config::load(model_dir)?;
        let gpu = sys::Gpu::new(KERNEL_SRC, KERNELS)?;
        let weights = weights::Weights::open(&gpu, &model_dir.join("model.safetensors"))?;
        let vision = vision::Vision::new(&gpu, &weights, &cfg)?;
        let text = text::Text::new(&weights, &cfg)?;
        let tokenizer = tokenizer::Tokenizer::load(model_dir)?;
        Ok(Engine { cfg, gpu, weights, vision, text, tokenizer })
    }

    /// Greedy OCR of a batch of preprocessed crops: vision + projector, then
    /// batched prefill and decode. Returns the vision output and the generation.
    /// `reserve`: new-token KV slots reserved per crop (the cache grows past it).
    pub fn ocr(
        &self,
        crops: &[preprocess::Patches],
        reserve: usize,
        opts: &text::DecodeOpts,
        want_first_logits: bool,
    ) -> Result<(vision::VisionOutput, text::Generation), vision::EngineError> {
        let vis = self.vision.encode(&self.gpu, &self.weights, crops, None)?;
        let specs: Vec<text::SeqSpec> = crops.iter().map(|c| text::SeqSpec { grid: c.grid, reserve }).collect();
        let gen_out = self.text.generate(&self.gpu, &self.weights, &specs, &vis.tokens, opts, want_first_logits)?;
        Ok((vis, gen_out))
    }

    pub fn encode_images(
        &self,
        crops: &[preprocess::Patches],
        taps: Option<&mut vision::Taps>,
    ) -> Result<vision::VisionOutput, vision::EngineError> {
        self.vision.encode(&self.gpu, &self.weights, crops, taps)
    }
}
