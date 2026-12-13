//! Decode-only tokenizer for the model's SentencePiece-style BPE vocabulary
//! (`tokenizer.json`: decoder = Replace("▁"→" ") + ByteFallback + Fuse).
//! Encoding is not needed: the prompt is fixed (see `prompt`).

use serde_json::Value;
use std::path::Path;

pub struct Tokenizer {
    pieces: Vec<Option<Piece>>,
}

enum Piece {
    Text(String),
    Byte(u8),
    Special,
}

impl Tokenizer {
    pub fn load(model_dir: &Path) -> Result<Tokenizer, String> {
        let p = model_dir.join("tokenizer.json");
        let s = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        Tokenizer::from_json(&s)
    }

    /// From the text of `tokenizer.json`.
    pub fn from_json(s: &str) -> Result<Tokenizer, String> {
        let v: Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
        let vocab = v["model"]["vocab"].as_object().ok_or("no model.vocab")?;
        let mut pieces: Vec<Option<Piece>> = Vec::new();
        let mut put = |id: usize, p: Piece| {
            if pieces.len() <= id {
                pieces.resize_with(id + 1, || None);
            }
            pieces[id] = Some(p);
        };
        for (tok, id) in vocab {
            let id = id.as_u64().ok_or("bad id")? as usize;
            let b = tok.as_bytes();
            let piece = if b.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                u8::from_str_radix(&tok[3..5], 16).map(Piece::Byte).unwrap_or_else(|_| Piece::Text(tok.clone()))
            } else {
                Piece::Text(tok.replace('\u{2581}', " "))
            };
            put(id, piece);
        }
        for a in v["added_tokens"].as_array().ok_or("no added_tokens")? {
            let id = a["id"].as_u64().ok_or("bad id")? as usize;
            let special = a["special"].as_bool().unwrap_or(false);
            let content = a["content"].as_str().unwrap_or_default().replace('\u{2581}', " ");
            put(id, if special { Piece::Special } else { Piece::Text(content) });
        }
        Ok(Tokenizer { pieces })
    }

    /// `decode(ids, skip_special_tokens=True)`.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            match self.pieces.get(id as usize).and_then(Option::as_ref) {
                Some(Piece::Text(t)) => bytes.extend_from_slice(t.as_bytes()),
                Some(Piece::Byte(b)) => bytes.push(*b),
                Some(Piece::Special) | None => {}
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// The fixed prompt `<|begin_of_sentence|>User: <|IMAGE_START|>{image}<|IMAGE_END|>OCR:\nAssistant:\n`
/// as token ids, split around the image tokens (taken from the reference
/// tokenisation; checked by a test against every dump).
pub mod prompt {
    pub const PREFIX: [u32; 5] = [100273, 2969, 93963, 93919, 101305];
    pub const SUFFIX: [u32; 8] = [101306, 93972, 2497, 93963, 23, 92267, 93963, 23];
}
