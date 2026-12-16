//! Detokeniser for the model's byte-level BPE vocabulary (decode only: the
//! prompt is fixed ids; the encoder that live proposals need is in
//! `lookup-draft`), plus the model card's output post-processing.
//!
//! Decoding follows Hugging Face `tokenizers`' ByteLevel decoder: every
//! character of a token maps back to one byte through the GPT-2
//! byte-to-unicode table (a token with a character outside the table
//! contributes its UTF-8 bytes unchanged, which is how added tokens such as
//! `<think>` come out), the bytes of all tokens are concatenated, and the
//! result is decoded as UTF-8 with U+FFFD replacement.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

#[derive(Deserialize)]
struct RawModel {
    vocab: HashMap<String, u32>,
}

#[derive(Deserialize)]
struct RawAdded {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct RawTokenizer {
    model: RawModel,
    added_tokens: Vec<RawAdded>,
}

pub struct Detokenizer {
    /// Bytes of each token id (empty for unused ids).
    bytes: Vec<Vec<u8>>,
}

/// GPT-2 `bytes_to_unicode`: printable bytes map to themselves, the other
/// 68 bytes to U+0100 onwards, in byte order.
fn unicode_to_byte() -> HashMap<char, u8> {
    let mut m = HashMap::with_capacity(256);
    let mut next = 0u32;
    for b in 0u32..256 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let c = if printable {
            b
        } else {
            next += 1;
            255 + next
        };
        m.insert(char::from_u32(c).expect("valid code point"), b as u8);
    }
    m
}

impl Detokenizer {
    pub fn load(dir: &Path) -> Result<Detokenizer, String> {
        let p = dir.join("tokenizer.json");
        let s = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        Detokenizer::from_json(&s)
    }

    pub fn from_json(json: &[u8]) -> Result<Detokenizer, String> {
        let raw: RawTokenizer = serde_json::from_slice(json).map_err(|e| format!("tokenizer.json: {e}"))?;
        let table = unicode_to_byte();
        let max_id = raw.model.vocab.values().chain(raw.added_tokens.iter().map(|a| &a.id)).copied().max().unwrap_or(0) as usize;
        let mut bytes = vec![Vec::new(); max_id + 1];
        let to_bytes = |t: &str| -> Vec<u8> { t.chars().map(|c| table.get(&c).copied()).collect::<Option<Vec<u8>>>().unwrap_or_else(|| t.as_bytes().to_vec()) };
        for (tok, &id) in &raw.model.vocab {
            bytes[id as usize] = to_bytes(tok);
        }
        for a in &raw.added_tokens {
            bytes[a.id as usize] = to_bytes(&a.content);
        }
        Ok(Detokenizer { bytes })
    }

    /// Text of `ids` (special tokens included, as `tokenizer.decode(ids)`).
    /// Ids outside the vocabulary decode to nothing.
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(b) = usize::try_from(id).ok().and_then(|i| self.bytes.get(i)) {
                buf.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

/// The model card's `parse` post-processing (ATH-MaaS/OvisOCR2 README,
/// Apache-2.0): strip, optionally drop paragraphs that are only
/// `<img src="images/bbox_...` tags, then trim a truncated trailing repeat.
pub fn postprocess(text: &str, filter_imgtags: bool) -> String {
    let t = text.trim();
    let t = if filter_imgtags {
        t.split("\n\n").filter(|b| !b.trim().starts_with("<img src=\"images/bbox_")).collect::<Vec<_>>().join("\n\n")
    } else {
        t.to_string()
    };
    clean_truncated_repeats(&t, 8000, 200, 1, 100, 5)
}

/// Port of the card's `_clean_truncated_repeats` (Apache-2.0, ATH-MaaS).
/// Python indexes code points, so this works on chars. If the text (at
/// least `min_text_len` chars) ends in a unit of 1..=`max_period` chars
/// repeated at least `min_repeat_times` times over at least
/// `min_repeat_chars` chars, the run is cut to one unit plus the partial tail.
pub fn clean_truncated_repeats(
    text: &str,
    min_text_len: usize,
    max_period: usize,
    min_period: usize,
    min_repeat_chars: usize,
    min_repeat_times: usize,
) -> String {
    let c: Vec<char> = text.chars().collect();
    let n = c.len();
    if n < min_text_len {
        return text.to_string();
    }
    let max_period = max_period.min(n - 1);
    for unit in min_period..=max_period {
        if c[n - 1] != c[n - 1 - unit] {
            continue;
        }
        let mut match_len = 1;
        let mut idx = n - 2;
        while idx >= unit && c[idx] == c[idx - unit] {
            match_len += 1;
            idx -= 1;
        }
        let total = match_len + unit;
        let times = total / unit;
        let tail = total % unit;
        if times >= min_repeat_times && total >= min_repeat_chars {
            return c[..n - total + unit].iter().chain(&c[n - tail..]).collect();
        }
    }
    text.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_table_is_a_bijection() {
        let t = unicode_to_byte();
        assert_eq!(t.len(), 256);
        assert_eq!(t[&'A'], b'A');
        assert_eq!(t[&'\u{120}'], b' '); // 'Ġ'
        assert_eq!(t[&'\u{10a}'], b'\n'); // 'Ċ'
    }

    #[test]
    fn decode_mini_vocab() {
        let json = r#"{"model":{"vocab":{"Hello":0,"Ġworld":1,"Ċ":2,"âĢ":3,"ĺ":4}},
                       "added_tokens":[{"id":5,"content":"<think>"}]}"#;
        let d = Detokenizer::from_json(json.as_bytes()).unwrap();
        assert_eq!(d.decode(&[0, 1, 2, 5]), "Hello world\n<think>");
        // U+2019 split across two tokens: e2 80 | 99.
        let d2 = Detokenizer::from_json(r#"{"model":{"vocab":{"âĢ":0,"Ļ":1}},"added_tokens":[]}"#.as_bytes()).unwrap();
        assert_eq!(d2.decode(&[0, 1]), "\u{2019}");
        assert_eq!(d2.decode(&[0]), "\u{fffd}");
    }

    #[test]
    fn repeat_cleanup_matches_card() {
        let head: String = "x".repeat(7990) + "END";
        // Unit "ab" repeated 60 times (120 chars) then a partial "a".
        let text = format!("{head}{}a", "ab".repeat(60));
        let out = clean_truncated_repeats(&text, 8000, 200, 1, 100, 5);
        assert_eq!(out, format!("{head}aba"));
        // Too short: untouched.
        assert_eq!(clean_truncated_repeats("abababab", 8000, 200, 1, 100, 5), "abababab");
        // Long but no qualifying repeat: untouched.
        let plain: String = (0..9000).map(|i| char::from(b'a' + (i * 7 % 26) as u8)).collect::<String>() + "xyz";
        assert_eq!(clean_truncated_repeats(&plain, 8000, 200, 1, 100, 5), plain);
    }

    #[test]
    fn imgtag_filter() {
        let t = "\n# Title\n\n<img src=\"images/bbox_1_2_3_4.jpg\" />\n\nBody\n";
        assert_eq!(postprocess(t, true), "# Title\n\nBody");
        assert_eq!(postprocess(t, false), "# Title\n\n<img src=\"images/bbox_1_2_3_4.jpg\" />\n\nBody");
    }
}
