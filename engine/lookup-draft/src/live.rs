//! The drafter the Ovis engine runs while it decodes: [`NAME`] ("combined
//! c=4 m=2 no-markup", [`kind`]) over one page, fed the page's output round
//! by round.
//!
//! Each round [`Page::propose`] first takes the output tokens added since
//! the last round into its indexes (the self lookup's token index and the
//! normalised output text), then looks up:
//!
//! - the hint ([`Hint`]: the page's text from another reader, Apple Vision's
//!   words in `scand`): the last 4 normalised bytes of the output in the
//!   hint's index, the occurrence nearest after the cursor (two binary
//!   searches), its continuation re-tokenized after the output's last tokens;
//! - the page's own output: the last 2 or more tokens matched against its
//!   earlier output (the 256 most recent occurrences of the last token), the
//!   tokens that followed.
//!
//! and proposes the longer match (in bytes). [`Page::commit`] moves the hint
//! cursor past the accepted tokens. A page without a hint uses its own
//! output only. Per round the work is bounded by those caps and the
//! re-tokenized continuation (at most 8 output tokens and 128 hint bytes),
//! whatever the hint holds, plus taking in the tokens added since the last
//! round: one pass over them, linear in their number (the first round after
//! a long run of plain steps takes them all at once). A page's memory grows
//! with its output (at most the engine's token limit); its hint holds at
//! most 5 bytes per byte of [`MAX_HINT_BYTES`] ([`Hint`]).
//!
//! The proposals are those of `panel draft`'s simulation of [`NAME`] for the
//! same tokens and hint text: both run [`crate::State`].

use std::sync::Arc;

use crate::bpe::{Bpe, Cache, bound_cache};
use crate::{CharSource, Ctx, Kind, Sources, State};

/// The drafter's name in `panel draft` and in drafts files.
pub const NAME: &str = "combined c=4 m=2 no-markup";

/// Longest hint a page takes, in bytes of UTF-8: a longer one is cut at the
/// last character boundary within it ([`Hint::new`]). 32 KiB holds the text
/// of a dense page several times over.
pub const MAX_HINT_BYTES: usize = 32 << 10;

/// [`NAME`]'s configuration: the hint is text source 0.
pub fn kind() -> Kind {
    Kind::Combined { srcs: vec![0], c: 4, m: 2, markup: false, tok: None }
}

/// `text` cut to at most `max` bytes at a character boundary.
pub fn cut(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// A page's hint, indexed once (normalised, then by every 4-byte gram;
/// [`CharSource`]): the normalised text, at most [`MAX_HINT_BYTES`] (the
/// normalisation never lengthens text), and 4 bytes of index per byte of it,
/// in two allocations: at most 5 x 32 KiB = 160 KiB per hint. Built in
/// O(n log n) for n bytes (one sort). The default is the empty hint (nothing
/// to look up). Page text: its [`Debug`] form shows only its length.
#[derive(Clone)]
pub struct Hint {
    src: Sources,
}

impl std::fmt::Debug for Hint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Hint {{ bytes: {} }}", self.len())
    }
}

impl Default for Hint {
    fn default() -> Hint {
        Hint { src: Sources { toks: Vec::new(), chars: vec![CharSource::default()] } }
    }
}

impl Hint {
    /// The hint of `text` (cut to [`MAX_HINT_BYTES`]).
    pub fn new(text: &str) -> Hint {
        Hint { src: Sources { toks: Vec::new(), chars: vec![CharSource::new(cut(text, MAX_HINT_BYTES).as_bytes())] } }
    }

    /// Bytes of normalised hint text.
    pub fn len(&self) -> usize {
        self.src.chars.first().map_or(0, |c| c.text.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes the hint holds: its normalised text and its index.
    pub fn heap_bytes(&self) -> usize {
        self.src.chars.iter().map(|c| c.text.len() + c.index_bytes()).sum()
    }
}

/// One page's drafter: its state between rounds, its output so far (as
/// token ids), its hint, and the draft of the last round. Page text: its
/// [`Debug`] form shows only counts.
#[derive(Clone)]
pub struct Page {
    kind: Kind,
    hint: Arc<Hint>,
    state: State,
    hist: Vec<u32>,
    draft: Vec<u32>,
}

impl std::fmt::Debug for Page {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Page {{ hint: {} bytes, tokens: {}, draft: {} }}", self.hint.len(), self.hist.len(), self.draft.len())
    }
}

impl Page {
    /// A page with `hint` (`None`: no hint; its own output only).
    pub fn new(hint: Option<Arc<Hint>>) -> Page {
        Page { kind: kind(), hint: hint.unwrap_or_default(), state: State::default(), hist: Vec::new(), draft: Vec::new() }
    }

    /// Up to `k` tokens to follow `out`, the page's output so far: the
    /// tokens added since the last call are taken in first, in one pass
    /// (`out` only grows between calls). Ids outside `0..2^31` never come
    /// from the engine; one would be looked up as itself.
    pub fn propose(&mut self, bpe: &Bpe, cache: &mut Cache, out: &[i32], k: usize) -> &[u32] {
        if out.len() < self.hist.len() {
            // Not the same page: start again (never happens in the engine).
            *self = Page::new(Some(Arc::clone(&self.hint)));
        }
        self.hist.extend(out[self.hist.len()..].iter().map(|&t| t as u32));
        bound_cache(cache);
        let ctx = Ctx { kind: &self.kind, src: &self.hint.src, bpe };
        let p = self.state.propose(ctx, cache, &self.hist, false, k);
        self.draft = p.prop.map(|p| p.toks).unwrap_or_default();
        self.draft.truncate(k);
        &self.draft
    }

    /// After a round: the first `fed` tokens of the last proposal were
    /// verified and the first `accepted` of those were the page's own.
    pub fn commit(&mut self, bpe: &Bpe, fed: usize, accepted: usize) {
        let fed = fed.min(self.draft.len());
        self.state.commit(&self.kind, bpe, &self.draft[..fed], accepted.min(fed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Drafter, lcp};

    /// A tokenizer of single bytes (every byte its own id) with a few merges.
    fn bpe() -> Bpe {
        let mut vocab = serde_json::Map::new();
        let chars = crate::bpe::byte_chars();
        for (b, c) in chars.iter().enumerate() {
            vocab.insert(c.to_string(), serde_json::json!(b));
        }
        let merged = [("t", "h", 256), ("th", "e", 257), ("Ġ", "t", 258), ("Ġt", "he", 259), ("h", "e", 260)];
        let mut merges = Vec::new();
        for (a, b, id) in merged {
            vocab.insert(format!("{a}{b}"), serde_json::json!(id));
            merges.push(serde_json::json!([a, b]));
        }
        let v = serde_json::json!({"model": {"vocab": vocab, "merges": merges}, "added_tokens": [{"id": 261, "content": "<|im_end|>"}]});
        Bpe::from_json(&v.to_string()).expect("tokenizer")
    }

    /// Rounds of the engine over the true stream `t`: at each round start the
    /// live page proposes; the round accepts the common prefix and emits one
    /// more. Returns each round's start and proposal.
    fn engine_rounds(bpe: &Bpe, hint: Option<&str>, t: &[u32], k: usize) -> Vec<(usize, Vec<u32>)> {
        let mut page = Page::new(hint.map(|h| Arc::new(Hint::new(h))));
        let mut cache = Cache::new();
        let out: Vec<i32> = t.iter().map(|&x| x as i32).collect();
        let (mut i, mut rounds) = (0, Vec::new());
        while i < t.len() {
            let d = page.propose(bpe, &mut cache, &out[..i], k).to_vec();
            let a = lcp(&d, &t[i..]);
            page.commit(bpe, d.len(), a);
            rounds.push((i, d));
            i += (a + 1).min(t.len() - i);
        }
        rounds
    }

    /// The same rounds through [`Drafter`], as `panel draft` runs it.
    fn simulated_rounds(bpe: &Bpe, hint: &str, t: &[u32], k: usize) -> Vec<(usize, Vec<u32>)> {
        let kind = kind();
        let src = Sources { toks: Vec::new(), chars: vec![CharSource::new(hint.as_bytes())] };
        let mut d = Drafter::new(&kind, &src, bpe);
        let mut cache = Cache::new();
        let (mut i, mut rounds) = (0, Vec::new());
        while i < t.len() {
            let p = d.propose(&mut cache, &t[..i], false, k).prop.unwrap_or_default();
            let draft = p.toks[..k.min(p.toks.len())].to_vec();
            let a = lcp(&draft, &t[i..]);
            d.commit(&draft, a);
            rounds.push((i, draft));
            i += (a + 1).min(t.len() - i);
        }
        rounds
    }

    #[test]
    fn live_pages_propose_what_the_simulator_proposes() {
        let bpe = bpe();
        let mut cache = Cache::new();
        let text = "the cat sat on the mat, the end. the cat sat on the hat.\n<table><tr><td>the</td></tr></table>";
        let t = bpe.encode(text, &mut cache);
        for hint in ["the cat sat on the mat the end the cat sat on the hat the", "", "zzzz", "the the the the the the"] {
            for k in 1..=4 {
                let live = engine_rounds(&bpe, Some(hint), &t, k);
                assert_eq!(live, simulated_rounds(&bpe, hint, &t, k), "{hint:?} k {k}");
                // Some proposals were made and some taken from the hint.
                assert!(live.iter().any(|(_, d)| !d.is_empty()), "{hint:?} k {k}");
            }
        }
        // No hint: the self lookup alone, as with an empty one.
        assert_eq!(engine_rounds(&bpe, None, &t, 3), simulated_rounds(&bpe, "", &t, 3));
    }

    #[test]
    fn a_hint_shortens_the_rounds() {
        let bpe = bpe();
        let mut cache = Cache::new();
        let text = "Quarterly figures: revenue rose 4.2 percent to 18.6 million while costs fell.";
        let t = bpe.encode(text, &mut cache);
        let with = engine_rounds(&bpe, Some(text), &t, 3).len();
        let without = engine_rounds(&bpe, None, &t, 3).len();
        assert!(with < without, "{with} rounds with the hint, {without} without");
    }

    #[test]
    fn hints_are_cut_at_a_character_boundary() {
        let long = "é".repeat(MAX_HINT_BYTES);
        let cut_text = cut(&long, MAX_HINT_BYTES + 1);
        assert_eq!(cut_text.len(), MAX_HINT_BYTES);
        assert_eq!(cut("abc", 2), "ab");
        assert_eq!(cut("aé", 2), "a");
        assert_eq!(cut("", 0), "");
        assert_eq!(Hint::new(&long).len(), MAX_HINT_BYTES);
        assert!(Hint::default().is_empty());
    }

    #[test]
    fn a_hint_holds_at_most_five_bytes_per_byte_of_its_bound() {
        // Any text: one character repeated, all distinct grams, tags (shrink), whitespace.
        let distinct: String = (0..MAX_HINT_BYTES * 2).map(|i| char::from(b'!' + (i % 90) as u8)).collect();
        for text in ["a".repeat(MAX_HINT_BYTES * 3), distinct, "<td>x</td> \n\t".repeat(9000), String::new()] {
            let h = Hint::new(&text);
            assert!(h.len() <= MAX_HINT_BYTES);
            assert_eq!(h.heap_bytes(), h.len() + 4 * h.len().saturating_sub(3));
            assert!(h.heap_bytes() <= 5 * MAX_HINT_BYTES);
        }
    }

    #[test]
    fn hints_and_pages_never_show_their_text() {
        let bpe = bpe();
        let mut cache = Cache::new();
        let secret = "the confidential salary of the treasurer";
        let t = bpe.encode(secret, &mut cache);
        let hint = Arc::new(Hint::new(secret));
        let mut page = Page::new(Some(Arc::clone(&hint)));
        let out: Vec<i32> = t.iter().map(|&x| x as i32).collect();
        let _ = page.propose(&bpe, &mut cache, &out[..out.len() / 2], 3);
        let shown = [format!("{hint:?}"), format!("{page:?}"), format!("{cache:?}")];
        for s in &shown {
            for needle in ["confidential", "salary", "treasurer", "the "] {
                assert!(!s.contains(needle), "{s}");
            }
        }
        assert_eq!(shown[0], format!("Hint {{ bytes: {} }}", secret.len()));
        assert!(
            shown[1].starts_with(&format!("Page {{ hint: {} bytes, tokens: {}", secret.len(), out.len() / 2)),
            "{}",
            shown[1]
        );
    }

    #[test]
    fn proposals_never_exceed_k_and_any_hint_is_safe() {
        let bpe = bpe();
        let mut cache = Cache::new();
        let t = bpe.encode("abababababab the the the <td>x</td> \u{fffd}\u{0}", &mut cache);
        let out: Vec<i32> = t.iter().map(|&x| x as i32).collect();
        let hostile =
            ["a".repeat(MAX_HINT_BYTES * 2), "\u{0}<<<>>>\n\t".repeat(5000), "ab ".repeat(20_000), "\u{10ffff}".repeat(100)];
        for hint in &hostile {
            let mut page = Page::new(Some(Arc::new(Hint::new(hint))));
            for n in 0..=out.len() {
                for k in 0..=4 {
                    let d = page.propose(&bpe, &mut cache, &out[..n], k).to_vec();
                    assert!(d.len() <= k);
                    page.commit(&bpe, d.len(), lcp(&d, &t[n..]));
                }
            }
        }
    }
}
