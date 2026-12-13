//! The subset of config.json this engine depends on, validated against the
//! single architecture it implements.

use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub image_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub quantization: Quant,
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quant {
    pub group_size: usize,
    pub bits: usize,
    pub mode: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub full_attention_interval: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub attn_output_gate: bool,
    pub rope_parameters: RopeParameters,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub mrope_interleaved: bool,
    pub mrope_section: [usize; 3],
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub hidden_act: String,
    pub deepstack_visual_indexes: Vec<usize>,
}

impl Config {
    pub fn load(dir: &Path) -> Result<Config, String> {
        let p = dir.join("config.json");
        let s = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        Config::from_json(&s)
    }

    /// From the bytes of `config.json`.
    pub fn from_json(bytes: &[u8]) -> Result<Config, String> {
        let c: Config = serde_json::from_slice(bytes).map_err(|e| format!("config.json: {e}"))?;
        c.validate()?;
        Ok(c)
    }

    /// Rejects any configuration the kernels were not written for.
    pub fn validate(&self) -> Result<(), String> {
        let v = &self.vision_config;
        let t = &self.text_config;
        let checks = [
            (self.quantization.bits == 8 && self.quantization.group_size == 64 && self.quantization.mode == "affine", "8-bit affine g64 quantisation"),
            (v.patch_size == 16 && v.spatial_merge_size == 2 && v.temporal_patch_size == 2 && v.in_channels == 3, "16px patches, 2x2 merge, T=2"),
            (v.hidden_size == 768 && v.num_heads == 12 && v.intermediate_size == 3072, "ViT width 768, 12 heads, MLP 3072"),
            (v.hidden_act == "gelu_pytorch_tanh", "ViT gelu_pytorch_tanh"),
            (v.deepstack_visual_indexes.is_empty(), "no deepstack"),
            (v.out_hidden_size == t.hidden_size, "merger output = text width"),
            (t.hidden_size == 1024 && t.head_dim == 256 && t.attn_output_gate, "text width 1024, head_dim 256, gated attention"),
            (t.tie_word_embeddings, "tied embeddings"),
            (t.linear_key_head_dim == 128 && t.linear_value_head_dim == 128, "GDN head dims 128"),
            (t.rope_parameters.mrope_interleaved, "interleaved MRoPE"),
        ];
        for (ok, what) in checks {
            if !ok {
                return Err(format!("unsupported config: engine requires {what}"));
            }
        }
        Ok(())
    }
}
