//! Values the readers cut into tokens differently: a date read as one token
//! (`12/15/16`) by some readers and as two (`12/` `15/16`) by others, an
//! amount with its `$` apart, an identifier split at a separator.
//!
//! A *fragment group* is a run of two to [`MAX_SPAN`] adjacent tokens of one
//! reference line that some reader reads with no whitespace between them, or
//! that readers cut in different places. It is found from the token lines
//! alone (so the page, `estimate` and `rulings-report` agree on it):
//!
//! - a *join*: a reader's vote at a token is a join's lead (its text, flagged
//!   `joined`) and its votes on the following tokens of the line are the
//!   join's continuations ("nothing", flagged `joined`; tokens where it votes
//!   a plain "nothing" in between are passed over): the lead to the last
//!   continuation is one group;
//! - a *cut*: two or three adjacent tokens on which two readers both read a
//!   text at every token, with the same characters in all (whitespace aside)
//!   but cut in other places (`12/` `15/16` against `12/15` `/16`).
//!
//! Overlapping runs are one group. A token in a group is a *fragment*; its
//! item asks about the whole value (the group) and lists each reader's
//! reading of the group, the reader's own tokens separated by a space.
//!
//! A ruling on the whole value still binds to the item's own token: the whole
//! value is split back into the group's tokens ([`split`]: the cut nearest
//! the reference's tokens, by edit distance) and the item's piece is its
//! answer ([`token_action`]).

use std::collections::HashMap;
use std::ops::Range;

use serde_json::Value;

use super::Action;
use super::locate::line_ranges;
use crate::consensus::N;
use crate::prompt::UNREADABLE;
use crate::report::READERS;

/// The most tokens one whole value spans.
pub const MAX_SPAN: usize = 6;
/// The longest whole value (characters, whitespace aside) split by edit
/// distance; a longer one goes whole to the group's first token.
pub const MAX_SPLIT: usize = 256;

/// One reader's vote at a token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vote {
    Text(String),
    Nothing,
    Unreadable,
}

/// A token's votes, per reader ([`READERS`] order): the vote and whether it
/// comes from a join.
type Votes = [Option<(Vote, bool)>; N];

fn votes_of(t: &Value) -> Votes {
    let mut out: Votes = Default::default();
    let joined: Vec<&str> = t.get("joined").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect();
    for c in t.get("cands").and_then(Value::as_array).into_iter().flatten() {
        let v = match c.get("val").and_then(Value::as_str) {
            Some("nothing") => Vote::Nothing,
            Some("unreadable") => Vote::Unreadable,
            _ => Vote::Text(c.get("text").and_then(Value::as_str).unwrap_or("").to_owned()),
        };
        for r in c.get("readers").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
            if let Some(k) = READERS.iter().position(|x| *x == r) {
                out[k] = Some((v.clone(), joined.contains(&r)));
            }
        }
    }
    out
}

/// `s` without whitespace.
pub fn strip(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// `s` with its whitespace runs as single spaces, trimmed.
pub fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// A page's fragment groups.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Groups {
    /// The groups, as token ranges, in page order.
    pub spans: Vec<Range<usize>>,
    /// Per token: its group.
    pub of: Vec<Option<usize>>,
    /// Runs longer than [`MAX_SPAN`] (not treated as groups).
    pub too_long: usize,
}

impl Groups {
    /// The group of token `k`.
    pub fn span(&self, k: usize) -> Option<Range<usize>> {
        self.of.get(k).copied().flatten().map(|g| self.spans[g].clone())
    }
}

/// The fragment groups of a page's token lines (see the module docs).
#[allow(clippy::needless_range_loop, reason = "the reader indexes each token's votes, not one list")]
pub fn groups(toks: &[Value]) -> Groups {
    let n = toks.len();
    let mut line_of = vec![0; n];
    for (l, r) in line_ranges(toks).into_iter().enumerate() {
        for i in r {
            line_of[i] = l;
        }
    }
    let votes: Vec<Votes> = toks.iter().map(votes_of).collect();
    let mut parent: Vec<usize> = (0..n).collect();
    let join = |parent: &mut [usize], a: usize, b: usize| {
        for i in a + 1..=b {
            let (x, y) = (find(parent, a), find(parent, i));
            parent[y] = x;
        }
    };
    // Joins: a lead and its continuations on the same line.
    for r in 0..N {
        for i in 0..n {
            let lead = matches!(&votes[i][r], Some((Vote::Text(_) | Vote::Unreadable, true)));
            if !lead {
                continue;
            }
            let mut end = i;
            let mut j = i + 1;
            while j < n && line_of[j] == line_of[i] {
                match &votes[j][r] {
                    Some((Vote::Nothing, true)) => end = j,
                    Some((Vote::Nothing, false)) => {}
                    _ => break,
                }
                j += 1;
            }
            if end > i {
                join(&mut parent, i, end);
            }
        }
    }
    // Cuts: two or three tokens read with the same characters, cut apart.
    for len in [2, 3] {
        for i in 0..n.saturating_sub(len - 1) {
            let w = i..i + len;
            if w.clone().any(|j| line_of[j] != line_of[i]) {
                continue;
            }
            let mut seen: HashMap<String, Vec<Vec<String>>> = HashMap::new();
            // The tokens where two such readings differ: the first to the
            // last (tokens read alike at the window's ends stay out).
            let mut cut: Option<(usize, usize)> = None;
            for r in 0..N {
                let parts: Option<Vec<String>> = w
                    .clone()
                    .map(|j| match &votes[j][r] {
                        Some((Vote::Text(t), false)) if !strip(t).is_empty() => Some(strip(t)),
                        _ => None,
                    })
                    .collect();
                let Some(parts) = parts else { continue };
                let all: String = parts.concat();
                let e = seen.entry(all).or_default();
                for p in e.iter() {
                    let first = (0..len).find(|&k| p[k] != parts[k]);
                    let last = (0..len).rev().find(|&k| p[k] != parts[k]);
                    if let (Some(a), Some(b)) = (first, last) {
                        cut = Some(cut.map_or((a, b), |(x, y)| (x.min(a), y.max(b))));
                    }
                }
                e.push(parts);
            }
            if let Some((a, b)) = cut {
                join(&mut parent, i + a, i + b);
            }
        }
    }
    let mut out = Groups { of: vec![None; n], ..Groups::default() };
    let mut i = 0;
    while i < n {
        let root = find(&mut parent, i);
        let mut j = i + 1;
        while j < n && find(&mut parent, j) == root {
            j += 1;
        }
        if j - i > MAX_SPAN {
            out.too_long += 1;
        } else if j - i >= 2 {
            let g = out.spans.len();
            out.spans.push(i..j);
            for k in i..j {
                out.of[k] = Some(g);
            }
        }
        i = j;
    }
    out
}

/// A reader's reading of a group: its texts on the group's tokens, its own
/// tokens separated by a space (`[?]` for an unreadable one); `None` when it
/// has no vote on some token of the group.
fn reading(votes: &[Votes], r: usize) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for v in votes {
        match &v[r].as_ref()?.0 {
            Vote::Text(t) => parts.push(t.as_str()),
            Vote::Nothing => {}
            Vote::Unreadable => parts.push(UNREADABLE),
        }
    }
    Some(parts.join(" "))
}

/// One distinct reading of a whole value and the readers who gave it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Whole {
    /// The reading (empty: nothing there).
    pub text: String,
    pub readers: Vec<&'static str>,
}

/// The distinct readings of the group `span`, most readers first.
pub fn readings(toks: &[Value], span: Range<usize>) -> Vec<Whole> {
    let votes: Vec<Votes> = toks[span].iter().map(votes_of).collect();
    let mut out: Vec<Whole> = Vec::new();
    for (r, &name) in READERS.iter().enumerate() {
        let Some(text) = reading(&votes, r) else { continue };
        match out.iter_mut().find(|w| w.text == text) {
            Some(w) => w.readers.push(name),
            None => out.push(Whole { text, readers: vec![name] }),
        }
    }
    out.sort_by_key(|w| std::cmp::Reverse(w.readers.len()));
    out
}

/// The text a candidate key stands for (`nothing`: empty).
pub fn key_text(key: &str) -> &str {
    match key {
        "nothing" => "",
        "unreadable" => UNREADABLE,
        k => k.strip_prefix("t:").unwrap_or(k),
    }
}

/// The reference's parts of a group: each token's winner at build time.
pub fn ref_parts(toks: &[Value], span: Range<usize>) -> Vec<String> {
    toks[span].iter().map(|t| key_text(t.get("win_key").and_then(Value::as_str).unwrap_or("nothing")).to_owned()).collect()
}

/// The reference's reading of a group: its parts with a text, separated by a
/// space.
pub fn ref_display(parts: &[String]) -> String {
    norm(&parts.join(" "))
}

/// The edit distance between `b` and each prefix of `rest`: `out[j]` is the
/// distance between `rest[..j]` and `b`.
fn lev_row(rest: &[char], b: &[char]) -> Vec<usize> {
    let n = rest.len();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut out = vec![0; n + 1];
    out[0] = b.len();
    for (j, &c) in rest.iter().enumerate() {
        let mut cur = vec![j + 1; b.len() + 1];
        for (k, &d) in b.iter().enumerate() {
            cur[k + 1] = (prev[k] + usize::from(c != d)).min(prev[k + 1] + 1).min(cur[k] + 1);
        }
        out[j + 1] = cur[b.len()];
        prev = cur;
    }
    out
}

/// The whole value `whole` split into one piece per part of `parts` (the
/// reference's tokens of the group), whitespace aside: the reference's own
/// parts when the characters are the same; otherwise the cut that makes the
/// pieces nearest the parts (least total edit distance; among equals, the
/// one that gives the earlier parts the more characters, so a value that
/// holds only the first parts leaves the last ones empty). A value longer
/// than [`MAX_SPLIT`] goes whole to the first part.
pub fn split(whole: &str, parts: &[String]) -> Vec<String> {
    let c: Vec<char> = strip(whole).chars().collect();
    let ps: Vec<Vec<char>> = parts.iter().map(|p| strip(p).chars().collect()).collect();
    if ps.is_empty() {
        return Vec::new();
    }
    if c == ps.concat() {
        return ps.iter().map(|p| p.iter().collect()).collect();
    }
    if c.len() > MAX_SPLIT {
        let mut out = vec![String::new(); ps.len()];
        out[0] = c.iter().collect();
        return out;
    }
    let n = c.len();
    let m = ps.len();
    let inf = usize::MAX / 4;
    // cost[i][b]: the first i parts over c[..b]; from[i][b]: where part i-1
    // starts.
    let mut cost = vec![vec![inf; n + 1]; m + 1];
    let mut from = vec![vec![0; n + 1]; m + 1];
    cost[0][0] = 0;
    for i in 1..=m {
        for a in 0..=n {
            if cost[i - 1][a] >= inf {
                continue;
            }
            let row = lev_row(&c[a..], &ps[i - 1]);
            for (len, d) in row.iter().enumerate() {
                let b = a + len;
                let total = cost[i - 1][a] + d;
                if total <= cost[i][b] {
                    cost[i][b] = total;
                    from[i][b] = a;
                }
            }
        }
    }
    let mut cuts = vec![n; m + 1];
    for i in (1..=m).rev() {
        cuts[i - 1] = from[i][cuts[i]];
    }
    (0..m).map(|i| c[cuts[i]..cuts[i + 1]].iter().collect()).collect()
}

/// The answer for a group's token from its piece of the whole value: its
/// winner when the whole value has the reference's characters
/// (`same_chars`); "nothing" for an empty piece (or "not there" when nothing
/// is not a candidate); a candidate with the piece's characters; else the
/// piece typed.
pub fn token_action(piece: &str, cands: &[String], win_key: &str, same_chars: bool) -> Action {
    let has = |k: &str| cands.iter().any(|c| c == k);
    if same_chars && has(win_key) {
        return Action::Choose(win_key.to_owned());
    }
    if piece.is_empty() {
        return if has("nothing") { Action::Choose("nothing".into()) } else { Action::Absent };
    }
    if piece == UNREADABLE {
        return if has("unreadable") { Action::Choose("unreadable".into()) } else { Action::Unreadable };
    }
    if let Some(k) = cands.iter().find(|k| k.starts_with("t:") && strip(key_text(k)) == piece) {
        return Action::Choose(k.clone());
    }
    Action::Other(piece.to_owned())
}

/// A whole value's answer for the group's token at `at`: [`split`], then
/// [`token_action`].
/// The unreadable marker ([`UNREADABLE`]) is one symbol here: it is never
/// cut, and a piece that holds it makes the token unreadable.
pub fn whole_action(whole: &str, parts: &[String], at: usize, cands: &[String], win_key: &str) -> Action {
    let same = strip(whole) == strip(&parts.concat());
    let sym = |s: &str| s.replace(UNREADABLE, MARK);
    let parts: Vec<String> = parts.iter().map(|p| sym(p)).collect();
    let pieces = split(&sym(whole), &parts);
    let piece = pieces.get(at).map_or("", String::as_str);
    let piece = if piece.contains(MARK) { UNREADABLE } else { piece };
    token_action(piece, cands, win_key, same)
}

/// The unreadable marker as one symbol while a whole value is split: a
/// Unicode noncharacter, never in interchanged text.
const MARK: &str = "\u{FDD0}";

/// How an answer compares with the winner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Right,
    Wrong,
    /// The same characters as the reference's, cut in other places.
    Cut,
    Unreadable,
}

/// The verdict of an answer (`ans`, a candidate key) on a token whose winner
/// is `win`; `parts` are the reference's parts of its group with the token
/// at `at` (the token alone when it is in none), `whole` the whole value the
/// ruling gave, if any. Unreadable: an unreadable answer on a token whose
/// winner is not. Cut: the answer is not the winner (or the whole value is
/// cut otherwise than the reference) but has the reference's characters,
/// whitespace aside: the token's own text, or the whole group's, or the
/// group's with the answer in the token's place.
pub fn verdict(ans: &str, win: &str, parts: &[String], at: usize, whole: Option<&str>) -> Verdict {
    if ans == "unreadable" && win != "unreadable" {
        return Verdict::Unreadable;
    }
    let all = strip(&parts.concat());
    if let Some(w) = whole {
        if strip(w) == all {
            return if ans == win && norm(w) == ref_display(parts) { Verdict::Right } else { Verdict::Cut };
        }
        return if ans == win { Verdict::Right } else { Verdict::Wrong };
    }
    if ans == win {
        return Verdict::Right;
    }
    let a = strip(key_text(ans));
    let own = parts.get(at).map(|p| strip(p)).unwrap_or_default();
    let mut placed = parts.to_vec();
    if let Some(p) = placed.get_mut(at) {
        key_text(ans).clone_into(p);
    }
    if a == own || (!all.is_empty() && (a == all || strip(&placed.concat()) == all)) { Verdict::Cut } else { Verdict::Wrong }
}

/// The fragment self-check over every group of a page (see
/// [`Check::table`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Check {
    pub tokens: usize,
    pub groups: usize,
    pub fragments: usize,
    pub too_long: usize,
    /// Groups where every reader with a reading of the group has the same
    /// characters; of those, the reference's parts have them too.
    pub agree: usize,
    pub agree_ref: usize,
    /// Readers' readings cut as the reference cuts the group; of those, the
    /// split of the reading gives the reader's own vote at every token.
    pub same_cut: usize,
    pub same_cut_split: usize,
    /// Every reader's reading of every group split back: the pieces join to
    /// the reading's characters.
    pub splits: usize,
    pub splits_whole: usize,
}

impl Check {
    pub fn add(&mut self, o: &Self) {
        self.tokens += o.tokens;
        self.groups += o.groups;
        self.fragments += o.fragments;
        self.too_long += o.too_long;
        self.agree += o.agree;
        self.agree_ref += o.agree_ref;
        self.same_cut += o.same_cut;
        self.same_cut_split += o.same_cut_split;
        self.splits += o.splits;
        self.splits_whole += o.splits_whole;
    }

    pub fn table(&self) -> String {
        let pct = |a: usize, b: usize| if b == 0 { "-".to_owned() } else { format!("{:.1} %", a as f64 * 100.0 / b as f64) };
        format!(
            "whole values (fragment groups): {} groups over {} of {} tokens; {} longer runs left alone.\n\
             \x20 groups where every reader has the same characters: {}; the reference's parts have them too: {} ({})\n\
             \x20 readings cut as the reference cuts them: {}; split back to each reader's own votes: {} ({})\n\
             \x20 every reading split back: {}; the pieces are the reading's characters: {} ({})\n",
            self.groups,
            self.fragments,
            self.tokens,
            self.too_long,
            self.agree,
            self.agree_ref,
            pct(self.agree_ref, self.agree),
            self.same_cut,
            self.same_cut_split,
            pct(self.same_cut_split, self.same_cut),
            self.splits,
            self.splits_whole,
            pct(self.splits_whole, self.splits)
        )
    }
}

/// The fragment self-check of one page's token lines.
pub fn check(toks: &[Value]) -> Check {
    let g = groups(toks);
    let mut out = Check { tokens: toks.len(), groups: g.spans.len(), too_long: g.too_long, ..Check::default() };
    for span in &g.spans {
        out.fragments += span.len();
        let votes: Vec<Votes> = toks[span.clone()].iter().map(votes_of).collect();
        let parts = ref_parts(toks, span.clone());
        let ref_cut = ref_display(&parts);
        let reads: Vec<(usize, String)> = (0..N).filter_map(|r| reading(&votes, r).map(|t| (r, t))).collect();
        let chars: Vec<String> = reads.iter().map(|(_, t)| strip(t)).collect();
        if !chars.is_empty() && chars.iter().all(|c| *c == chars[0]) {
            out.agree += 1;
            out.agree_ref += usize::from(strip(&parts.concat()) == chars[0]);
        }
        for (r, text) in &reads {
            let pieces = split(text, &parts);
            out.splits += 1;
            out.splits_whole += usize::from(pieces.concat() == strip(text));
            if norm(text) == ref_cut && !text.is_empty() {
                out.same_cut += 1;
                let own = votes.iter().zip(&pieces).all(|(v, p)| {
                    let mine = match v[*r].as_ref().map(|x| &x.0) {
                        Some(Vote::Text(t)) => strip(t),
                        Some(Vote::Unreadable) => UNREADABLE.to_owned(),
                        _ => String::new(),
                    };
                    mine == *p
                });
                out.same_cut_split += usize::from(own);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A token line: winner `win`, start of a line, and candidates (value,
    /// readers), with `joined` readers.
    fn tok(win: &str, starts: bool, cands: &[(&str, &[&str])], joined: &[&str]) -> Value {
        let cands: Vec<Value> = cands
            .iter()
            .map(|(v, rs)| match *v {
                "nothing" => json!({"val": "nothing", "text": null, "readers": rs}),
                "[?]" => json!({"val": "unreadable", "text": null, "readers": rs}),
                t => json!({"val": "text", "text": t, "readers": rs}),
            })
            .collect();
        json!({"win_key": win, "line_start": starts, "cands": cands, "joined": joined})
    }

    const A: &[&str] = &["opus", "sol", "sonnet", "haiku"];
    const B: &[&str] = &["vision", "ovis"];

    #[test]
    fn a_join_makes_a_group_on_its_line_only() {
        // Readers A cut the date in two; readers B read it as one token.
        let toks = vec![
            tok("t:Date", true, &[("Date", &["opus", "sol", "sonnet", "haiku", "vision", "ovis"])], &[]),
            tok("t:12/", false, &[("12/", A), ("12/15/16", B)], B),
            tok("t:15/16", false, &[("15/16", A), ("nothing", B)], B),
            tok("t:Paid", true, &[("Paid", &["opus", "sol", "sonnet", "haiku", "vision", "ovis"])], &[]),
        ];
        let g = groups(&toks);
        assert_eq!(g.spans, vec![1..3]);
        assert_eq!((g.span(2), g.span(0)), (Some(1..3), None));
        let w = readings(&toks, 1..3);
        assert_eq!(w.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["12/ 15/16", "12/15/16"]);
        assert_eq!(ref_display(&ref_parts(&toks, 1..3)), "12/ 15/16");
        // A line-end join does not reach the next line.
        let hyph = vec![
            tok("t:infor-", true, &[("infor-", A), ("infor-mation", B)], B),
            tok("t:mation", true, &[("mation", A), ("nothing", B)], B),
        ];
        assert_eq!(groups(&hyph).spans, Vec::<Range<usize>>::new());
    }

    #[test]
    fn readers_cutting_in_other_places_make_a_group() {
        let toks = vec![
            tok("t:12/", true, &[("12/", A), ("12/15", B)], &[]),
            tok("t:15/16", false, &[("15/16", A), ("/16", B)], &[]),
            tok("t:due", false, &[("due", &["opus", "vision"])], &[]),
        ];
        assert_eq!(groups(&toks).spans, vec![0..2]);
        // Other characters: no group.
        let other = vec![tok("t:12/", true, &[("12/", A), ("13/", B)], &[]), tok("t:15", false, &[("15", A), ("16", B)], &[])];
        assert_eq!(groups(&other).spans, Vec::<Range<usize>>::new());
    }

    #[test]
    fn a_whole_value_splits_back_to_the_token() {
        let parts = ["12/".to_owned(), "15/16".to_owned()];
        assert_eq!(split("12/15/16", &parts), ["12/", "15/16"]);
        assert_eq!(split("12/ 15/16", &parts), ["12/", "15/16"]);
        // A misread second part leaves the first token's piece alone.
        assert_eq!(split("12/16/16", &parts), ["12/", "16/16"]);
        assert_eq!(split("18/15/16", &parts), ["18/", "15/16"]);
        let cands = ["t:12/".to_owned(), "t:12/15/16".to_owned()];
        assert_eq!(whole_action("12/15/16", &parts, 0, &cands, "t:12/"), Action::Choose("t:12/".into()));
        assert_eq!(whole_action("18/15/16", &parts, 0, &cands, "t:12/"), Action::Other("18/".into()));
        let cands2 = ["t:15/16".to_owned(), "nothing".to_owned()];
        assert_eq!(whole_action("12/15/16", &parts, 1, &cands2, "t:15/16"), Action::Choose("t:15/16".into()));
        assert_eq!(whole_action("12/", &parts, 1, &cands2, "t:15/16"), Action::Choose("nothing".into()));
        assert_eq!(whole_action("12/", &parts, 1, &["t:15/16".to_owned()], "t:15/16"), Action::Absent);
        // The unreadable marker is never cut into text: a reader with the
        // first part unreadable and nothing on the second.
        let one = ["1".to_owned(), "2345".to_owned()];
        let keys = ["nothing".to_owned(), "t:1".to_owned(), "unreadable".to_owned()];
        assert_eq!(whole_action("[?]", &one, 0, &keys, "t:1"), Action::Choose("unreadable".into()));
        assert_eq!(
            whole_action("[?]", &one, 1, &["nothing".to_owned(), "t:2345".to_owned()], "t:2345"),
            Action::Choose("nothing".into())
        );
        assert_eq!(whole_action("1 [?]", &one, 1, &["t:2345".to_owned()], "t:2345"), Action::Unreadable);
    }

    #[test]
    fn cut_only_answers_are_told_apart() {
        let parts = ["12/".to_owned(), "15/16".to_owned()];
        // The earlier page: the whole value chosen at the first part.
        assert_eq!(verdict("t:12/15/16", "t:12/", &parts, 0, None), Verdict::Cut);
        assert_eq!(verdict("t:12/16/16", "t:12/", &parts, 0, None), Verdict::Wrong);
        assert_eq!(verdict("t:12/", "t:12/", &parts, 0, None), Verdict::Right);
        assert_eq!(verdict("unreadable", "t:12/", &parts, 0, None), Verdict::Unreadable);
        // Whitespace only, on a token alone.
        assert_eq!(verdict("t:can not", "t:cannot", &["cannot".to_owned()], 0, None), Verdict::Cut);
        // On the whole value: the reference's cut is right; another cut of
        // the same characters is a cut difference.
        assert_eq!(verdict("t:12/", "t:12/", &parts, 0, Some("12/ 15/16")), Verdict::Right);
        assert_eq!(verdict("t:12/", "t:12/", &parts, 0, Some("12/15/16")), Verdict::Cut);
        assert_eq!(verdict("t:12/", "t:12/", &parts, 0, Some("12/16/16")), Verdict::Right);
        assert_eq!(verdict("t:18/", "t:12/", &parts, 0, Some("18/15/16")), Verdict::Wrong);
    }

    #[test]
    fn the_check_reproduces_agreeing_values() {
        let toks = vec![
            tok("t:12/", true, &[("12/", A), ("12/15/16", B)], B),
            tok("t:15/16", false, &[("15/16", A), ("nothing", B)], B),
        ];
        let c = check(&toks);
        assert_eq!((c.groups, c.fragments, c.agree, c.agree_ref), (1, 2, 1, 1));
        // Readers A cut as the reference: their split gives their votes.
        assert_eq!((c.same_cut, c.same_cut_split), (4, 4));
        assert_eq!((c.splits, c.splits_whole), (6, 6));
        assert!(c.table().contains("100.0 %"));
    }
}
