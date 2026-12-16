//! Speculative verify rounds (`Text::verify_round`, the decoder's replayed
//! and live proposals) against plain, one-token-at-a-time decode.
//!
//! `verify_rounds_match_serial_teacher_forcing`: byte comparison, per strip
//! position, of the argmax, the residual stream, the state bank written
//! (DeltaNet state and conv window) and the reachable KV prefix, against the
//! same inputs fed one at a time by the production decode step to a scratch
//! copy of the page. Two pages decode together with scripted proposals:
//! full, partial and zero acceptance, rejections in a row, strips of one to
//! five positions (up to 10 rows, two row tiles), KV past the logical length
//! and every attention split poisoned with NaN before every round, the bank
//! a round selects read by the next round (and different from the slot's own
//! state), canonicalisation back to plain steps, and a slot reused by a new
//! page while its banks hold the old page's state. Strips cross the 256-key
//! attention split boundaries (positions 255/256/257 and 511/512/513) with
//! the crossing page the longest of the round (alone, or beside a shorter
//! page), so a round whose attention were sized from the strips' first rows
//! would leave a later row's last split unwritten (NaN); every round's
//! dispatch width and working splits (which pick the kernel) are also
//! checked against every strip row. Each strip's group of state banks is
//! not its slot's number. Then the bounds: more than 4 banks or proposals,
//! a round of 17 rows, two strips on one group of banks, a group past the
//! slots' groups and more groups than slots are refused.
//!
//! `replayed_proposals_give_plain_tokens`: whole jobs read with proposals
//! replayed from the plain tokens (perfect, wrong, mixed) at 1 and 2 decode
//! rows give each page exactly its plain tokens, including stops inside a
//! strip, token limits inside a strip, and the runaway guard firing inside a
//! strip; finished pages' slots are reused by the next pages. With perfect
//! proposals the rounds and the proposals computed past each page's end are
//! predicted from the page lengths and checked; a page must stop on its stop
//! token strictly inside a strip, and the guard case must end a page by the
//! guard, not its token limit.
//!
//! `more_pages_than_a_round_holds_fall_back_to_plain_steps`: 17 pages at 17
//! rows: plain steps, then rounds of at most 16 rows; plain tokens.
//!
//! `live_proposals_give_plain_tokens_whatever_the_hints`: whole jobs with
//! proposals drafted while they decode (`ReadOptions::live`), hints of every
//! kind (the page's own text, none, empty, another page's, damaged, another
//! language, past the size bound, control characters and tags), at 1, 2, 4
//! and 5 decode rows, with token limits and the runaway guard: plain tokens.
//! `live_rounds_switch_with_the_pages_decoding`: 7 pages at 5 rows and 9 at
//! 6 go from plain steps to rounds and back as pages finish and join (at 6
//! rows a run ends on its first finish with 5 pages live): plain tokens.
//!
//! Needs the model (`ovis_engine::default_model_dir`) and `ref/fixtures` (no
//! reference dumps).

use std::path::Path;
use std::sync::Arc;

use ovis_engine::spec::{Drafts, Replay};
use ovis_engine::sys;
use ovis_engine::text::{DecodeBuf, Decoder, MAX_ROUND_ROWS, STOP, Slots, Strip, round_layout};
use ovis_engine::{Engine, Model, ReadOptions};

const HIDDEN: usize = 1024;
/// f16 NaN: a poisoned KV entry any attention read would spread.
const POISON: u16 = 0x7E00;
/// f32 NaN: a poisoned attention split the combine would spread if no
/// attention threadgroup wrote it in the round.
const POISON_SPLIT: u32 = u32::MAX;
/// Keys per decode attention split.
const CHUNK: usize = 256;

/// The group of state banks of a strip in slot `slot` of the 5 slots of
/// `verify_rounds_match_serial_teacher_forcing`: not the slot's own number,
/// so a round that took a slot's banks for its group's would fail.
fn group(slot: usize) -> usize {
    4 - slot
}

/// Deterministic pseudo-random embeddings in [-0.05, 0.05).
fn embeddings(rows: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..rows * HIDDEN)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1
        })
        .collect()
}

/// Prefills one synthetic prompt of `l` rows into every slot of `slot_ids`
/// (one batch, so the slots start identical); returns the first token.
fn prefill(m: &Model, slots: &Slots, l: usize, seed: u64, slot_ids: &[usize]) -> i32 {
    let posid: Vec<i32> = (0..3).flat_map(|_| 0..l as i32).collect();
    let pb = m.text.prefill_buf(&m.gpu, slot_ids.len(), &posid).unwrap();
    let e = embeddings(l, seed);
    for p in 0..slot_ids.len() {
        sys::write(&pb.h, p * l * HIDDEN, &e);
    }
    let (first, _) = m.text.prefill(&m.gpu, &m.weights, &pb, slots, slot_ids, None).unwrap();
    assert!(first.iter().all(|&t| t == first[0]), "one prompt, one first token");
    for &s in &slot_ids[1..] {
        assert!(slots.read_state(s) == slots.read_state(slot_ids[0]), "identical prefill state");
        assert!(slots.read_conv(s) == slots.read_conv(slot_ids[0]), "identical prefill conv");
        assert!(slots.read_kv(s, 0..l) == slots.read_kv(slot_ids[0], 0..l), "identical prefill KV");
    }
    first[0]
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One page of the comparison: a serial reference slot, the slot the
/// strips run on, and where the page is.
struct Page {
    name: &'static str,
    serial: usize,
    strip: usize,
    len: usize,
    pos: i32,
    out: Vec<i32>,
    bank: usize,
    /// The page's greedy tokens (prefill token first), from plain steps.
    greedy: Vec<i32>,
    /// Scripted rounds: (proposals, of which correct); cycled.
    script: Vec<(usize, usize)>,
    /// Lengths where every round is (4, 1), to cross a 256-key boundary in steps of 2.
    zone: std::ops::Range<usize>,
    round: usize,
}

/// What the serial reference saw for one strip: per position the argmax,
/// residual row, state and conv after it; and the KV prefix after the strip.
struct Serial {
    ids: Vec<i32>,
    h: Vec<Vec<u32>>,
    state: Vec<Vec<u32>>,
    conv: Vec<Vec<u32>>,
    kv: Vec<u16>,
}

struct Rig<'a> {
    m: &'a Model,
    slots: &'a Slots,
    db: &'a DecodeBuf,
    scratch: usize,
}

impl Rig<'_> {
    fn step(&self, slot: usize, len: usize, pos: i32, tok: i32) -> i32 {
        self.m.text.teacher_step(&self.m.gpu, &self.m.weights, self.slots, self.db, &[(slot, len, pos, tok)]).unwrap()[0]
    }

    /// The greedy continuation of `slot` (not modified): `n` tokens after `first`.
    fn greedy(&self, slot: usize, len: usize, pos: i32, first: i32, n: usize) -> Vec<i32> {
        self.m.text.copy_slot(&self.m.gpu, self.slots, slot, self.scratch).unwrap();
        let mut g = vec![first];
        for i in 0..n {
            g.push(self.step(self.scratch, len + i, pos + i as i32, g[i]));
        }
        g
    }

    /// `inputs` fed one at a time to a copy of `slot`, from (`len`, `pos`).
    fn serial(&self, slot: usize, len: usize, pos: i32, inputs: &[i32]) -> Serial {
        self.m.text.copy_slot(&self.m.gpu, self.slots, slot, self.scratch).unwrap();
        let mut s = Serial { ids: vec![], h: vec![], state: vec![], conv: vec![], kv: vec![] };
        for (j, &t) in inputs.iter().enumerate() {
            s.ids.push(self.step(self.scratch, len + j, pos + j as i32, t));
            s.h.push(bits(&self.db.read_h(1)));
            s.state.push(self.slots.read_state(self.scratch));
            s.conv.push(self.slots.read_conv(self.scratch));
        }
        s.kv = self.slots.read_kv(self.scratch, 0..len + inputs.len());
        s
    }
}

/// A wrong proposal for a position whose greedy token is `g`.
fn wrong(g: i32, salt: usize) -> i32 {
    (g + 1 + salt as i32 * 7919) % 200_000
}

/// Runs scripted rounds on `pages` together until every page has done
/// `rounds` rounds and passed its zone, comparing each round with the
/// serial reference; returns the rounds run and how many of them a strip
/// row needed an attention split past the strips' first rows' widest.
fn run_rounds(rig: &Rig, pages: &mut [Page], rounds: usize) -> (usize, usize) {
    let (m, slots, db) = (rig.m, rig.slots, rig.db);
    let (mut n, mut crossing) = (0, 0);
    while pages.iter().any(|p| p.round < rounds || p.len < p.zone.end) {
        n += 1;
        // Each page's strip: its last token, then the scripted proposals.
        let mut inputs: Vec<Vec<i32>> = Vec::new();
        let mut want: Vec<usize> = Vec::new();
        for p in pages.iter() {
            let (w, a) = if p.zone.contains(&p.len) { (4, 1) } else { p.script[p.round % p.script.len()] };
            let k = p.out.len();
            assert!(k + w < p.greedy.len(), "{}: greedy tokens run out", p.name);
            let mut v = vec![*p.out.last().unwrap()];
            v.extend((1..=w).map(|i| if i <= a { p.greedy[k + i - 1] } else { wrong(p.greedy[k + i - 1], i) }));
            inputs.push(v);
            want.push(a + 1);
        }
        // The serial reference first (it shares the decode buffers).
        let refs: Vec<Serial> = pages.iter().zip(&inputs).map(|(p, v)| rig.serial(p.serial, p.len, p.pos, v)).collect();
        for p in pages.iter() {
            if p.bank != 0 {
                // The bank the round must read holds other state than the slot's own.
                assert!(slots.read_state(slots.bank(p.strip, group(p.strip), p.bank)) != slots.read_state(p.strip), "{}: selected bank equals bank 0", p.name);
            }
            slots.fill_kv(p.strip, p.len..slots.cap(), POISON);
        }
        let strips: Vec<Strip> =
            pages.iter().zip(&inputs).map(|(p, v)| Strip { slot: p.strip, len: p.len, pos: p.pos, group: group(p.strip), bank: p.bank, inputs: v }).collect();
        // The round's attention: position j of a strip attends over len + j + 1
        // keys, so the width is the longest strip row's splits and the working
        // splits count every row. From the strips' first rows alone both are
        // smaller whenever a strip crosses a 256-key boundary.
        let keys = |lens: &mut dyn Iterator<Item = usize>| lens.fold((0, 0), |(w, s), l| (w.max((l + 1).div_ceil(CHUNK)), s + (l + 1).div_ceil(CHUNK)));
        let want_attn = keys(&mut strips.iter().flat_map(|s| (0..s.inputs.len()).map(move |j| s.len + j)));
        let base_attn = keys(&mut strips.iter().map(|s| s.len));
        crossing += usize::from(base_attn.0 < want_attn.0);
        db.fill_splits(POISON_SPLIT);
        let (ys, _) = m.text.verify_round(&m.gpu, &m.weights, slots, db, &strips).unwrap();
        let lay = round_layout(&inputs.iter().map(Vec::len).collect::<Vec<_>>());
        let h = bits(&db.read_h(lay.rows));
        for (pi, p) in pages.iter_mut().enumerate() {
            let (v, r, y) = (&inputs[pi], &refs[pi], &ys[pi]);
            let tag = format!("{} round {} (len {}, width {}, bank {}, rows {})", p.name, p.round, p.len, v.len(), p.bank, lay.rows);
            assert_eq!(y, &r.ids, "{tag}: argmax per position");
            for (j, &row) in lay.row_of[pi].iter().enumerate() {
                assert!(h[row * HIDDEN..(row + 1) * HIDDEN] == r.h[j][..], "{tag}: residual stream of position {j}");
                let b = slots.bank(p.strip, group(p.strip), j);
                assert!(slots.read_state(b) == r.state[j], "{tag}: DeltaNet state of position {j} (bank {j})");
                assert!(slots.read_conv(b) == r.conv[j], "{tag}: conv window of position {j} (bank {j})");
            }
            assert!(slots.read_kv(p.strip, 0..p.len + v.len()) == r.kv, "{tag}: KV prefix");
            // Accept as the decoder does: proposal j counts if it equals the output before it.
            let mut used = 1;
            while used < v.len() && v[used] == y[used - 1] {
                used += 1;
            }
            assert_eq!(used, want[pi], "{tag}: accepted inputs");
            // The serial reference consumes the accepted inputs only.
            for (j, &t) in v[..used].iter().enumerate() {
                rig.step(p.serial, p.len + j, p.pos + j as i32, t);
            }
            p.out.extend_from_slice(&y[..used]);
            assert_eq!(p.out[..], p.greedy[..p.out.len()], "{tag}: emitted tokens are the greedy tokens");
            p.len += used;
            p.pos += used as i32;
            p.bank = used - 1;
            p.round += 1;
        }
        // After the values (a missed split shows there first): the dispatch's
        // width and working splits, which pick the kernel.
        let (width, splits, _) = m.text.round_attn(slots, &strips);
        assert_eq!((width, splits), want_attn, "round {n}: attention width and working splits over every strip row");
    }
    (n, crossing)
}

/// Copies each page's selected bank to its slot and checks plain steps
/// from there against the serial reference.
fn canonical_then_plain(rig: &Rig, pages: &mut [Page], steps: usize) {
    let (m, slots) = (rig.m, rig.slots);
    let pairs: Vec<(usize, usize)> = pages.iter().filter(|p| p.bank != 0).map(|p| (slots.bank(p.strip, group(p.strip), p.bank), p.strip)).collect();
    assert!(!pairs.is_empty(), "a page ends on a bank other than its own");
    m.text.copy_recurrent(&m.gpu, slots, &pairs).unwrap();
    for p in pages.iter_mut() {
        p.bank = 0;
        for _ in 0..steps {
            let x = *p.out.last().unwrap();
            let a = rig.step(p.serial, p.len, p.pos, x);
            let (sh, ss, sc) = (bits(&rig.db.read_h(1)), slots.read_state(p.serial), slots.read_conv(p.serial));
            let b = rig.step(p.strip, p.len, p.pos, x);
            assert_eq!(a, b, "{}: plain step after canonicalising", p.name);
            assert!(bits(&rig.db.read_h(1)) == sh, "{}: residual after canonicalising", p.name);
            assert!(slots.read_state(p.strip) == ss && slots.read_conv(p.strip) == sc, "{}: state after canonicalising", p.name);
            assert!(slots.read_kv(p.strip, 0..p.len + 1) == slots.read_kv(p.serial, 0..p.len + 1), "{}: KV after canonicalising", p.name);
            p.out.push(a);
            assert_eq!(p.out[..], p.greedy[..p.out.len()], "{}: plain tokens", p.name);
            p.len += 1;
            p.pos += 1;
        }
    }
}

#[test]
fn verify_rounds_match_serial_teacher_forcing() {
    let m = Model::load(&ovis_engine::default_model_dir()).unwrap();
    let cap = 720;
    // Slots: 0/1 page A serial/strip, 2/3 page B serial/strip, 4 scratch.
    let slots = Slots::with_banks(&m.gpu, 5, cap, 4).unwrap();
    let db = m.text.decode_buf(&m.gpu, 16, cap).unwrap();
    let rig = Rig { m: &m, slots: &slots, db: &db, scratch: 4 };
    let page = |name, serial, strip, l: usize, seed, script: Vec<(usize, usize)>, zone| {
        let first = prefill(&m, &slots, l, seed, &[serial, strip]);
        let greedy = rig.greedy(serial, l, l as i32, first, 200);
        Page { name, serial, strip, len: l, pos: l as i32, out: vec![first], bank: 0, greedy, script, zone, round: 0 }
    };
    let script_a = vec![(4, 4), (4, 0), (3, 0), (4, 2), (2, 1), (0, 0), (4, 3), (3, 1), (1, 1), (4, 0), (2, 2)];
    let script_b = vec![(2, 2), (0, 0), (4, 1), (4, 4), (1, 0), (3, 2), (4, 0), (4, 0), (2, 1), (3, 3)];
    let mut pages = vec![page("A", 0, 1, 236, 11, script_a.clone(), 248..260), page("B", 2, 3, 494, 23, script_b.clone(), 506..516)];
    let (n, crossing) = run_rounds(&rig, &mut pages, 16);
    println!("{n} rounds ({crossing} crossing); A at {} ({} tokens), B at {} ({} tokens)", pages[0].len, pages[0].out.len(), pages[1].len, pages[1].out.len());
    assert!(crossing > 0, "B's strips cross 512 keys with B the longest page");
    // End on a partial acceptance (bank 2), then back to plain steps.
    for p in pages.iter_mut() {
        p.script = vec![(4, 2)];
        p.round = 0;
        p.zone = 0..0;
    }
    run_rounds(&rig, &mut pages, 1);
    canonical_then_plain(&rig, &mut pages, 3);
    // Slot reuse: a new page in A's slots (its banks still hold A's state),
    // decoding beside B, which carries on.
    let mut b = pages.pop().expect("page B");
    b.script = script_b;
    b.round = 0;
    let mut pages = vec![page("C (reused slots)", 0, 1, 301, 37, script_a, 0..0), b];
    let (n, _) = run_rounds(&rig, &mut pages, 8);
    println!("slot reuse: {n} more rounds");
    // One page alone across 255/256/257 and then 511/512/513 keys (no
    // longer page widens the round): strips of 5 in steps of 2 through each
    // boundary, so a strip's later rows need one split more than its first.
    for (name, l, zone) in [("D (alone, 256)", 240, 248..262), ("E (alone, 512)", 496, 504..518)] {
        let mut one = vec![page(name, 0, 1, l, 41, vec![(4, 2), (3, 3)], zone)];
        let (n, crossing) = run_rounds(&rig, &mut one, 2);
        println!("{name}: {n} rounds, {crossing} crossing, at {}", one[0].len);
        assert!(crossing >= 2, "{name}: strips whose later rows need a split their first row does not");
    }
    // Bounds: no more banks than the longest proposal; no round over 16
    // rows, even on decode buffers that hold more.
    let max = ovis_engine::spec::MAX_K;
    for banks in [max + 1, usize::MAX] {
        assert!(Slots::with_banks(&m.gpu, 1, 16, banks).is_err(), "{banks} banks");
    }
    let mut dec = Decoder::new(&m.text, &m.gpu, &m.weights, &slots, &db);
    assert!(dec.set_spec(0).is_ok() && dec.set_spec(max).is_ok());
    for k in [max + 1, usize::MAX] {
        assert!(dec.set_spec(k).is_err(), "k {k}");
    }
    let db17 = m.text.decode_buf(&m.gpu, MAX_ROUND_ROWS + 1, cap).unwrap();
    let tok = [pages[0].out[0]; 5];
    let strip = |slot, w| Strip { slot, len: 300, pos: 300, group: slot, bank: 0, inputs: &tok[..w] };
    let wide = [strip(0, 4), strip(1, 4), strip(2, 4), strip(3, 4), strip(4, 1)];
    let e = m.text.verify_round(&m.gpu, &m.weights, &slots, &db17, &wide).expect_err("a round of 17 rows");
    assert!(e.contains("at most 16"), "{e}");
    // Two strips that would write one group's banks, and a group past the
    // slots' groups, are refused; strips of width 1 on bank 0 use no group.
    let shared = [Strip { group: 1, ..strip(0, 2) }, Strip { group: 1, ..strip(1, 2) }];
    let e = m.text.verify_round(&m.gpu, &m.weights, &slots, &db, &shared).expect_err("one group for two strips");
    assert!(e.contains("bank group"), "{e}");
    let e = m.text.verify_round(&m.gpu, &m.weights, &slots, &db, &[Strip { group: 5, ..strip(0, 2) }]).expect_err("group 5 of 5");
    assert!(e.contains("bank group"), "{e}");
    let few = Slots::with_bank_groups(&m.gpu, 5, cap, 3, 2).unwrap();
    assert_eq!(few.groups(), 2);
    let ones = [Strip { group: 7, ..strip(0, 1) }, Strip { group: 7, ..strip(1, 1) }];
    m.text.verify_round(&m.gpu, &m.weights, &few, &db, &ones).expect("width-1 strips on bank 0 need no group");
    assert!(Slots::with_bank_groups(&m.gpu, 2, cap, 3, 3).is_err(), "more groups than slots");
}

// ----- whole jobs with replayed proposals --------------------------------

/// 1024^2: keeps the pages quick (as the mixed-grid test in text_parity.rs).
const MAX_PIXELS: usize = 1_048_576;

fn crop_png(file: &str, x: u32, y: u32, w: u32, h: u32) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("ref/fixtures").join(file);
    let img = image::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = std::io::Cursor::new(Vec::new());
    img.crop_imm(x, y, w, h).write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

/// Proposals from each page's tokens `t` by a rule per output position `n`
/// (`rule(n, &t[n..])` → proposal).
/// Each page's proposals (as `Replay::pages`).
type PageDrafts = Vec<Option<Arc<Drafts>>>;

fn drafts_by(gold: &[Vec<i32>], rule: impl Fn(usize, &[i32]) -> Vec<i32>) -> PageDrafts {
    gold.iter().map(|t| Some(Arc::new(Drafts::new((0..t.len()).map(|n| rule(n, &t[n..])).collect())))).collect()
}

/// The next `k` tokens, then junk past the page's end (so a stop or a guard
/// lands inside a strip whose later positions are ignored).
fn perfect(k: usize) -> impl Fn(usize, &[i32]) -> Vec<i32> {
    move |_, rest| (0..k).map(|i| rest.get(i).copied().unwrap_or(1000 + i as i32)).collect()
}

fn eos(t: &[i32]) -> bool {
    t.last().is_some_and(|x| STOP.contains(x))
}

/// The decoder's rounds for one page of `len` tokens (prefill token
/// included) under a token limit of `limit` when every proposal of `k` is
/// right (`perfect`): from 1 output token, each round feeds `min(k, room)`
/// proposals and emits up to one more, until the page ends. Returns the
/// rounds, and the proposals of its last round computed past the page's
/// end (more than 0: it ended strictly inside its strip).
fn perfect_rounds(len: usize, limit: usize, k: usize) -> (usize, usize) {
    let (mut n, mut rounds, mut past) = (1, 0, 0);
    while n < len {
        let fed = k.min(limit - n - 1);
        let emit = (len - n).min(fed + 1);
        past = fed + 1 - emit;
        rounds += 1;
        n += emit;
    }
    (rounds, past)
}

#[test]
fn replayed_proposals_give_plain_tokens() {
    let eng = Engine::load(&ovis_engine::default_model_dir()).unwrap();
    let pages: Vec<Vec<u8>> = vec![
        crop_png("page_codes.jpg", 250, 480, 2050, 1080),
        crop_png("page_letter.jpg", 0, 0, 2545, 900),
        crop_png("page_dense.jpg", 230, 350, 1420, 2350),
        crop_png("page_table.jpg", 250, 520, 2050, 1080),
        crop_png("page_letter.jpg", 200, 1150, 2200, 1400),
    ];
    let refs: Vec<&[u8]> = pages.iter().map(Vec::as_slice).collect();
    let base = ReadOptions { max_pixels: MAX_PIXELS, max_tokens: 1024, ..ReadOptions::default() };
    // Token limits that end pages inside strips; a guard span short enough to
    // fire on some of these pages (the longest of 12, 8, 6, 4 that does).
    let limits = vec![37, 41, 38, 39, 40];
    let stops = |gold: &[Vec<i32>]| gold.iter().filter(|t| eos(t)).count();
    let plain = |opts: &ReadOptions| {
        let (res, tm) = eng.read_pages_timed(&refs, &ReadOptions { decode_rows: 2, ..opts.clone() });
        (res.into_iter().map(|r| r.unwrap().tokens).collect::<Vec<Vec<i32>>>(), tm)
    };
    // Each page's token limit under `opts`, and the pages the runaway guard
    // ended (no stop token, short of the limit).
    let limit_of = |opts: &ReadOptions, i: usize| opts.page_max_tokens.as_ref().map_or(opts.max_tokens, |v| v[i]).min(opts.max_tokens);
    let guarded = |opts: &ReadOptions, gold: &[Vec<i32>]| gold.iter().enumerate().filter(|(i, t)| !eos(t) && t.len() < limit_of(opts, *i)).count();
    let span = [12, 8, 6, 4]
        .into_iter()
        .find(|&s| {
            let o = ReadOptions { repeat_span: s, ..base.clone() };
            guarded(&o, &plain(&o).0) > 0
        })
        .expect("a guard span that fires on a page");
    let cases = [
        ("defaults".to_owned(), base.clone()),
        ("token limits".to_owned(), ReadOptions { page_max_tokens: Some(limits), ..base.clone() }),
        (format!("guard span {span}"), ReadOptions { repeat_span: span, ..base.clone() }),
    ];
    for (label, opts) in cases {
        let (gold, tm) = plain(&opts);
        let stopped = stops(&gold);
        let by_guard = guarded(&opts, &gold);
        println!(
            "{label}: plain {} steps, {} tokens, {stopped} of {} pages stopped, {by_guard} ended by the guard",
            tm.decode_steps,
            tm.out_tokens,
            gold.len()
        );
        if label.starts_with("guard") {
            assert!(by_guard > 0, "{label}: a page ends by the guard, not its token limit");
        }
        let patterns: Vec<(&str, usize, PageDrafts)> = vec![
            ("perfect k4", 4, drafts_by(&gold, perfect(4))),
            ("perfect k2", 2, drafts_by(&gold, perfect(2))),
            ("all wrong k4", 4, drafts_by(&gold, |_, rest| (0..4).map(|i| wrong(rest.get(i).copied().unwrap_or(0), i)).collect())),
            (
                "mixed k3",
                3,
                drafts_by(&gold, |n, rest| {
                    let good = perfect(3)(n, rest);
                    match n % 5 {
                        0 => good,
                        1 => vec![good[0], wrong(good[1], 1), good[2]],
                        2 => vec![wrong(good[0], 2), good[1]],
                        3 => Vec::new(),
                        _ => good[..1].to_vec(),
                    }
                }),
            ),
            ("no proposals k4", 4, vec![None; gold.len()]),
        ];
        for (name, k, drafts) in patterns {
            for rows in [1, 2] {
                let o = ReadOptions { decode_rows: rows, spec: Some(Replay { k, pages: drafts.clone() }), ..opts.clone() };
                let (res, tm) = eng.read_pages_timed(&refs, &o);
                let d = tm.decode;
                println!(
                    "{label} / {name} / {rows} rows: {} rounds, {} row-steps, proposed {} accepted {}, rows per round {:?}",
                    tm.decode_steps,
                    d.row_steps,
                    d.drafted,
                    d.accepted,
                    &d.round_rows[..11]
                );
                for (i, (r, g)) in res.iter().zip(&gold).enumerate() {
                    let t = &r.as_ref().unwrap_or_else(|e| panic!("{label} / {name} / {rows} rows: page {i}: {e}")).tokens;
                    assert_eq!(t, g, "{label} / {name} / {rows} rows: page {i} tokens differ from plain decode");
                }
                if name.starts_with("perfect") {
                    assert!(d.accepted > 0 && tm.decode_steps < gold.iter().map(Vec::len).sum::<usize>(), "{label} / {name}: proposals accepted");
                    // Every proposal is right, so the rounds and the proposals
                    // computed past each page's end follow from its length.
                    let sched: Vec<(usize, usize)> = gold.iter().enumerate().map(|(i, t)| perfect_rounds(t.len(), limit_of(&opts, i), k)).collect();
                    let past: usize = sched.iter().map(|s| s.1).sum();
                    assert_eq!(d.drafted - d.accepted, past, "{label} / {name} / {rows} rows: proposals computed past the pages' ends");
                    if rows == 1 {
                        assert_eq!(tm.decode_steps, sched.iter().map(|s| s.0).sum::<usize>(), "{label} / {name}: one page per round");
                    }
                    if label == "defaults" {
                        let inside = gold.iter().zip(&sched).filter(|(t, s)| eos(t) && s.1 > 0).count();
                        assert!(inside > 0, "{label} / {name}: a page stops by its stop token strictly inside a strip");
                    }
                }
            }
        }
    }
}

/// More pages decoding than a verify round holds (17 rows): plain steps
/// until enough pages finish, then verify rounds of at most 16 rows; every
/// page's tokens as plain decode's.
#[test]
fn more_pages_than_a_round_holds_fall_back_to_plain_steps() {
    let eng = Engine::load(&ovis_engine::default_model_dir()).unwrap();
    let crops: Vec<Vec<u8>> =
        vec![crop_png("page_codes.jpg", 250, 480, 2050, 1080), crop_png("page_letter.jpg", 0, 0, 2545, 900), crop_png("page_table.jpg", 250, 520, 2050, 1080)];
    let n = MAX_ROUND_ROWS + 1;
    let refs: Vec<&[u8]> = (0..n).map(|i| crops[i % crops.len()].as_slice()).collect();
    // Staggered limits: pages leave one by one.
    let limits: Vec<usize> = (0..n).map(|i| 12 + 3 * i).collect();
    let base = ReadOptions { max_pixels: MAX_PIXELS, max_tokens: 64, page_max_tokens: Some(limits), decode_rows: n, ..ReadOptions::default() };
    let (res, plain) = eng.read_pages_timed(&refs, &base);
    let gold: Vec<Vec<i32>> = res.into_iter().map(|r| r.unwrap().tokens).collect();
    assert_eq!(plain.rows, n, "{n} decode rows");
    let k = 3;
    let o = ReadOptions { spec: Some(Replay { k, pages: drafts_by(&gold, perfect(k)) }), ..base.clone() };
    let (res, tm) = eng.read_pages_timed(&refs, &o);
    let d = tm.decode;
    let rounds: usize = d.round_rows.iter().sum();
    println!("{n} pages: plain {} steps; verify rounds {rounds} of {} steps, rows per round {:?}", plain.decode_steps, tm.decode_steps, d.round_rows);
    for (i, (r, g)) in res.iter().zip(&gold).enumerate() {
        assert_eq!(&r.as_ref().unwrap_or_else(|e| panic!("page {i}: {e}")).tokens, g, "page {i} tokens differ from plain decode");
    }
    assert_eq!(tm.rows, n, "{n} decode rows with verify rounds");
    assert!(rounds > 0 && tm.decode_steps > rounds, "plain steps while 17 pages decode, then verify rounds");
    assert!(d.round_rows[MAX_ROUND_ROWS] > 0, "full rounds of 16 rows");
}

// ----- whole jobs with live proposals ------------------------------------

/// Hints of every kind for the pages whose plain texts are `own`: `None`
/// is no hint (the page's own output only).
fn hint_sets(own: &[String]) -> Vec<(&'static str, Vec<Option<String>>)> {
    let n = own.len();
    let all = |h: &str| vec![Some(h.to_owned()); n];
    // Every 7th character of the page's own text changed.
    let damaged = own.iter().map(|t| Some(t.chars().enumerate().map(|(i, c)| if i % 7 == 3 { '#' } else { c }).collect())).collect();
    let mut hostile = String::from("\u{0}\u{1}<td></td><<<>>>\u{fffd}\u{10ffff}\r\n\t ");
    hostile.push_str(&"<table><tr><td>1</td></tr>".repeat(200));
    hostile.push_str(&"\u{feff}é\u{301}".repeat(300));
    vec![
        ("own text", own.iter().cloned().map(Some).collect()),
        ("none", vec![None; n]),
        ("empty", all("")),
        ("the next page's text", (0..n).map(|i| Some(own[(i + 1) % n].clone())).collect()),
        ("damaged own text", damaged),
        ("another language", all("Der schnelle braune Fuchs springt über den faulen Hund. 速い茶色の狐が怠け者の犬を飛び越える。")),
        ("one repeated character, over the bound", all(&"a".repeat(lookup_draft::live::MAX_HINT_BYTES + 5000))),
        ("control characters and tags", all(&hostile)),
    ]
}

/// Whole jobs in live verify rounds give every page exactly its plain
/// tokens whatever the hints hold (own text, none, empty, another page's,
/// damaged, another language, past the size bound, control characters and
/// tags), at 1, 2 and 4 decode rows (every page in rounds) and at 5 (plain
/// steps while 5 pages decode, rounds once at most 4 do), with stops,
/// token limits and the runaway guard inside strips. With its own text as
/// hint a page accepts proposals; at 5 rows both kinds of step run.
#[test]
fn live_proposals_give_plain_tokens_whatever_the_hints() {
    let eng = Engine::load(&ovis_engine::default_model_dir()).unwrap();
    let pages: Vec<Vec<u8>> = vec![
        crop_png("page_codes.jpg", 250, 480, 2050, 1080),
        crop_png("page_letter.jpg", 0, 0, 2545, 900),
        crop_png("page_dense.jpg", 230, 350, 1420, 2350),
        crop_png("page_table.jpg", 250, 520, 2050, 1080),
        crop_png("page_letter.jpg", 200, 1150, 2200, 1400),
    ];
    let refs: Vec<&[u8]> = pages.iter().map(Vec::as_slice).collect();
    let base = ReadOptions { max_pixels: MAX_PIXELS, max_tokens: 1024, ..ReadOptions::default() };
    let plain = |opts: &ReadOptions| {
        let (res, _) = eng.read_pages_timed(&refs, &ReadOptions { decode_rows: 2, ..opts.clone() });
        res.into_iter().map(|r| r.unwrap()).collect::<Vec<_>>()
    };
    let (gold0, own): (Vec<Vec<i32>>, Vec<String>) = plain(&base).into_iter().map(|p| (p.tokens, p.raw)).unzip();
    let limits = vec![37, 41, 38, 39, 40];
    // A guard span that ends a page by the guard (no stop token, short of the limit).
    let span = [12, 8, 6, 4]
        .into_iter()
        .find(|&s| plain(&ReadOptions { repeat_span: s, ..base.clone() }).iter().any(|p| !p.stopped && p.tokens.len() < base.max_tokens))
        .expect("a guard span that fires on a page");
    let cases = [
        ("defaults", base.clone(), vec![1, 2, 4, 5]),
        ("token limits", ReadOptions { page_max_tokens: Some(limits), ..base.clone() }, vec![1, 5]),
        ("guard", ReadOptions { repeat_span: span, ..base.clone() }, vec![2, 5]),
    ];
    for (label, opts, row_counts) in cases {
        let gold: Vec<Vec<i32>> = if label == "defaults" { gold0.clone() } else { plain(&opts).into_iter().map(|p| p.tokens).collect() };
        for (name, hints) in hint_sets(&own) {
            for &rows in &row_counts {
                let live = ovis_engine::spec::Live { hints: hints.clone(), ..ovis_engine::spec::Live::default() };
                let o = ReadOptions { decode_rows: rows, live: Some(live), ..opts.clone() };
                let (res, tm) = eng.read_pages_timed(&refs, &o);
                let d = tm.decode;
                let rounds: usize = d.round_rows.iter().sum();
                println!(
                    "{label} / {name} / {rows} rows: {rounds} rounds, {} plain steps, proposed {} accepted {}, {} hinted",
                    tm.decode_steps - rounds,
                    d.drafted,
                    d.accepted,
                    tm.hinted
                );
                assert!(tm.live, "{label} / {name}: live verify rounds on");
                for (i, (r, g)) in res.iter().zip(&gold).enumerate() {
                    let t = &r.as_ref().unwrap_or_else(|e| panic!("{label} / {name} / {rows} rows: page {i}: {e}")).tokens;
                    assert_eq!(t, g, "{label} / {name} / {rows} rows: page {i} tokens differ from plain decode");
                }
                assert!(rounds > 0, "{label} / {name} / {rows} rows: verify rounds ran");
                if rows > ovis_engine::spec::LIVE_MAX_PAGES {
                    assert!(tm.decode_steps > rounds, "{label} / {name}: plain steps while {rows} pages decode");
                } else {
                    assert_eq!(tm.decode_steps, rounds, "{label} / {name}: every step a verify round at {rows} rows");
                }
                if name == "own text" && label == "defaults" {
                    assert!(d.accepted > d.drafted / 2, "{label} / {name} / {rows} rows: most proposals accepted");
                }
            }
        }
    }
}

/// Pages join a job in live verify rounds between runs: more pages than
/// rows, with staggered token limits, go from plain steps (more than 4
/// live) to rounds (4 or fewer) and back to plain steps when a queued page
/// takes a freed row; every page's tokens are plain decode's. At 6 rows a
/// run's plain steps end with 5 pages live when the first page finishes
/// (the next page is waiting for its row), so the run hands it back with no
/// round; at 5 rows the first finish leaves 4 and rounds follow. Groups of
/// state banks pass from finished pages to new ones.
#[test]
fn live_rounds_switch_with_the_pages_decoding() {
    let eng = Engine::load(&ovis_engine::default_model_dir()).unwrap();
    let crops: Vec<Vec<u8>> =
        vec![crop_png("page_codes.jpg", 250, 480, 2050, 1080), crop_png("page_letter.jpg", 0, 0, 2545, 900), crop_png("page_table.jpg", 250, 520, 2050, 1080)];
    for (n, rows) in [(7, 5), (9, 6)] {
        let refs: Vec<&[u8]> = (0..n).map(|i| crops[i % crops.len()].as_slice()).collect();
        let limits: Vec<usize> = [20, 90, 30, 100, 40, 60, 80, 50, 70].into_iter().take(n).collect();
        let base = ReadOptions { max_pixels: MAX_PIXELS, max_tokens: 128, page_max_tokens: Some(limits), decode_rows: rows, ..ReadOptions::default() };
        let (res, plain) = eng.read_pages_timed(&refs, &base);
        let gold: Vec<Vec<i32>> = res.into_iter().map(|r| r.unwrap().tokens).collect();
        let texts: Vec<Option<String>> = gold.iter().map(|t| Some(eng.detok.decode(t))).collect();
        let o = ReadOptions { live: Some(ovis_engine::spec::Live { hints: texts, ..ovis_engine::spec::Live::default() }), ..base.clone() };
        let (res, tm) = eng.read_pages_timed(&refs, &o);
        let d = tm.decode;
        let rounds: usize = d.round_rows.iter().sum();
        println!(
            "{n} pages at {rows} rows: plain {} steps; live: {rounds} rounds of {} steps, rows per round {:?}",
            plain.decode_steps, tm.decode_steps, d.round_rows
        );
        for (i, (r, g)) in res.iter().zip(&gold).enumerate() {
            assert_eq!(
                &r.as_ref().unwrap_or_else(|e| panic!("{n} pages at {rows} rows: page {i}: {e}")).tokens,
                g,
                "{n} pages at {rows} rows: page {i} tokens differ from plain decode"
            );
        }
        assert_eq!(tm.rows, rows);
        assert!(rounds > 0 && tm.decode_steps > rounds && d.accepted > 0, "{n} pages at {rows} rows: plain steps and verify rounds both ran");
    }
}
