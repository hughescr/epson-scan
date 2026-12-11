//! A byte-level BPE tokenizer read from a `tokenizer.json` (the Qwen-style
//! model OvisOCR2 uses): NFC, the split pattern below, the GPT-2 byte
//! alphabet, then the merges by rank.
//!
//! The split pattern is the model's
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
//! hand-written (no regex crate): `\p{N}` is [`char::is_numeric`], `\s` is
//! [`char::is_whitespace`], and `\p{L}` is [`char::is_alphabetic`] without the
//! numerics (Alphabetic also holds some combining marks, so a word with such a
//! mark may split differently from the model's own tokenizer; `panel draft`
//! measures the agreement on the token ids the engine wrote). A proposal
//! made of such a split is only a worse guess: the engine verifies every
//! proposed token.

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;

/// The tokenizer: each id's bytes, and the merges.
#[derive(Debug, Clone, Default)]
pub struct Bpe {
    bytes: Vec<Vec<u8>>,
    byte_ids: Vec<u32>,
    /// A pair of ids: its merge rank and the merged id.
    merges: HashMap<(u32, u32), (u32, u32)>,
}

/// Per thread: the ids of each pre-token already encoded. It only saves
/// work (an id list is the same whether cached or not), so it may be
/// cleared at any time ([`bound_cache`]). Pre-tokens are page text: its
/// [`Debug`] form shows only their count.
#[derive(Clone, Default)]
pub struct Cache(HashMap<Vec<u8>, Vec<u32>>);

impl Cache {
    pub fn new() -> Cache {
        Cache::default()
    }

    /// Pre-tokens held.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}

impl std::fmt::Debug for Cache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Cache {{ pre-tokens: {} }}", self.0.len())
    }
}

/// Most pre-tokens a long-lived [`Cache`] keeps ([`bound_cache`]).
pub const MAX_CACHE: usize = 1 << 14;

/// Clears `cache` once it holds more than [`MAX_CACHE`] pre-tokens, so a
/// cache that lives as long as a server stays bounded.
pub fn bound_cache(cache: &mut Cache) {
    if cache.len() > MAX_CACHE {
        cache.clear();
    }
}

/// GPT-2's byte-level alphabet: the visible character each byte is written as.
pub fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut extra = 0_u32;
    for b in 0..=255_u8 {
        let visible = matches!(b, 33..=126 | 161..=172 | 174..=255);
        out[b as usize] = if visible {
            char::from(b)
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap_or('?')
        };
    }
    out
}

impl Bpe {
    pub fn load(path: &std::path::Path) -> Result<Bpe, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Bpe::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Bpe, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("tokenizer: {e}"))?;
        let chars = byte_chars();
        let unmap: HashMap<char, u8> = chars.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let vocab = v.pointer("/model/vocab").and_then(|x| x.as_object()).ok_or("tokenizer: no model.vocab")?;
        let mut ids: HashMap<&str, u32> = HashMap::with_capacity(vocab.len());
        let mut bytes: Vec<Vec<u8>> = Vec::new();
        let put = |bytes: &mut Vec<Vec<u8>>, id: usize, b: Vec<u8>| {
            if bytes.len() <= id {
                bytes.resize(id + 1, Vec::new());
            }
            bytes[id] = b;
        };
        for (tok, id) in vocab {
            let Some(id) = id.as_u64() else { continue };
            let decoded: Option<Vec<u8>> = tok.chars().map(|c| unmap.get(&c).copied()).collect();
            put(&mut bytes, id as usize, decoded.unwrap_or_else(|| tok.as_bytes().to_vec()));
            ids.insert(tok.as_str(), id as u32);
        }
        for t in v.get("added_tokens").and_then(|x| x.as_array()).into_iter().flatten() {
            if let (Some(id), Some(tok)) =
                (t.get("id").and_then(serde_json::Value::as_u64), t.get("content").and_then(serde_json::Value::as_str))
            {
                put(&mut bytes, id as usize, tok.as_bytes().to_vec());
            }
        }
        let mut byte_ids = vec![u32::MAX; 256];
        for (b, &c) in chars.iter().enumerate() {
            if let Some(&id) = ids.get(c.to_string().as_str()) {
                byte_ids[b] = id;
            }
        }
        let list = v.pointer("/model/merges").and_then(|x| x.as_array()).ok_or("tokenizer: no model.merges")?;
        let mut merges = HashMap::with_capacity(list.len());
        for (rank, m) in list.iter().enumerate() {
            let (a, b) = match m {
                serde_json::Value::String(s) => match s.split_once(' ') {
                    Some((a, b)) => (a.to_owned(), b.to_owned()),
                    None => continue,
                },
                serde_json::Value::Array(p) if p.len() == 2 => {
                    (p[0].as_str().unwrap_or("").to_owned(), p[1].as_str().unwrap_or("").to_owned())
                }
                _ => continue,
            };
            let joined = format!("{a}{b}");
            if let (Some(&x), Some(&y), Some(&z)) = (ids.get(a.as_str()), ids.get(b.as_str()), ids.get(joined.as_str())) {
                merges.entry((x, y)).or_insert((rank as u32, z));
            }
        }
        Ok(Bpe { bytes, byte_ids, merges })
    }

    /// The bytes of a token id (empty if the id is unknown).
    pub fn token(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], Vec::as_slice)
    }

    /// The bytes of a run of ids.
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            out.extend_from_slice(self.token(id));
        }
        out
    }

    /// The ids of `text` (NFC, split, merged).
    pub fn encode(&self, text: &str, cache: &mut Cache) -> Vec<u32> {
        let text: String = text.nfc().collect();
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        for piece in pretokenize(&text) {
            let b = piece.as_bytes();
            if let Some(ids) = cache.0.get(b) {
                out.extend_from_slice(ids);
                continue;
            }
            let ids = self.merge(b);
            out.extend_from_slice(&ids);
            cache.0.insert(b.to_vec(), ids);
        }
        out
    }

    /// One pre-token's ids: its bytes merged lowest rank first, leftmost first.
    /// The loop is adapted from erisinky's BPE encoder
    /// (https://github.com/Eriskii/erisinky, GPL-3.0-or-later).
    fn merge(&self, b: &[u8]) -> Vec<u32> {
        let mut syms: Vec<u32> = b.iter().map(|&x| self.byte_ids[x as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1]))
                    && best.is_none_or(|(r, _, _)| rank < r)
                {
                    best = Some((rank, i, merged));
                }
            }
            let Some((_, i, merged)) = best else { break };
            syms[i] = merged;
            syms.remove(i + 1);
        }
        syms
    }
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// The model's split of `text` into pre-tokens (see the module comment).
pub fn pretokenize(text: &str) -> Vec<&str> {
    let idx: Vec<(usize, char)> = text.char_indices().collect();
    let n = idx.len();
    let at = |k: usize| if k < n { Some(idx[k].1) } else { None };
    let byte = |k: usize| if k < n { idx[k].0 } else { text.len() };
    let mut out = Vec::new();
    let mut p = 0;
    while p < n {
        let len = piece_len(&at, p, n);
        out.push(&text[byte(p)..byte(p + len)]);
        p += len;
    }
    out
}

/// The length in chars of the pre-token starting at char `p`.
fn piece_len(at: &impl Fn(usize) -> Option<char>, p: usize, n: usize) -> usize {
    let c = at(p).unwrap_or(' ');
    // 1: contractions, case-insensitive.
    if c == '\'' {
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            if suffix.chars().enumerate().all(|(j, s)| at(p + 1 + j).is_some_and(|x| x.to_ascii_lowercase() == s)) {
                return 1 + suffix.len();
            }
        }
    }
    let letters_from = |q: usize| {
        let mut e = q;
        while at(e).is_some_and(is_letter) {
            e += 1;
        }
        e - q
    };
    // 2: an optional non-letter, non-digit, non-newline, then letters.
    if is_letter(c) {
        return letters_from(p);
    }
    if !is_nl(c) && !c.is_numeric() && at(p + 1).is_some_and(is_letter) {
        return 1 + letters_from(p + 1);
    }
    // 3: one digit.
    if c.is_numeric() {
        return 1;
    }
    // 4: an optional space, symbols, then newlines.
    let sym = |x: char| !x.is_whitespace() && !is_letter(x) && !x.is_numeric();
    let start = usize::from(c == ' ' && at(p + 1).is_some_and(sym));
    if at(p + start).is_some_and(sym) {
        let mut e = p + start;
        while at(e).is_some_and(sym) {
            e += 1;
        }
        while at(e).is_some_and(is_nl) {
            e += 1;
        }
        return e - p;
    }
    // 5 to 7: whitespace.
    let mut q = p;
    while at(q).is_some_and(char::is_whitespace) {
        q += 1;
    }
    if let Some(r) = (p..q).rev().find(|&r| at(r).is_some_and(is_nl)) {
        return r + 1 - p;
    }
    if q == n || q - p == 1 {
        return q - p;
    }
    q - 1 - p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_split_follows_the_pattern() {
        assert_eq!(pretokenize("<td>Security</td><td>Units"), vec!["<td", ">Security", "</", "td", "><", "td", ">Units"]);
        assert_eq!(pretokenize("at 2024\n\nNext"), vec!["at", " ", "2", "0", "2", "4", "\n\n", "Next"]);
        assert_eq!(pretokenize("it's  ok ."), vec!["it", "'s", " ", " ok", " ."]);
        assert_eq!(pretokenize("a  \n b"), vec!["a", "  \n", " b"]);
        assert_eq!(pretokenize("x   "), vec!["x", "   "]);
        assert_eq!(pretokenize("4.25%"), vec!["4", ".", "2", "5", "%"]);
    }

    const VOCAB: &str = r#"{"model":{"vocab":{"a":0,"b":1,"c":2,"ab":3,"abc":4,"Ġ":5,"Ġa":6},
        "merges":[["a","b"],["ab","c"],["Ġ","a"]]},"added_tokens":[{"id":7,"content":"<|end|>"}]}"#;

    #[test]
    fn merges_go_by_rank() {
        let bpe = Bpe::from_json(VOCAB).expect("vocab");
        let mut cache = Cache::new();
        // " ab": (a, b) outranks (Ġ, a), and (Ġ, ab) is no merge.
        assert_eq!(bpe.encode("abc ab", &mut cache), vec![4, 5, 3]);
        assert_eq!(bpe.encode(" a", &mut cache), vec![6]);
        assert_eq!(bpe.decode(&[4, 5, 3]), b"abc ab");
        assert_eq!(bpe.token(7), b"<|end|>");
        assert_eq!(bpe.token(99), b"");
    }
}
