//! The differential test: the current [`correct_with_layout`] and
//! [`decide_word`] against the frozen copy of `main`'s logic
//! ([`super::reference`]), over generated pages and reading sets and over
//! every counterexample the reviews of earlier designs found.
//!
//! What must hold, word by word, through the pipeline's real decision
//! function:
//!
//! - every replacement applied is applied by the reference too, at the same
//!   word with the same text (the replacements are a subset of `main`'s);
//! - a replacement decided (applied, held, or held as dissimilar) is the
//!   reference's, with the same text and readers;
//! - a word the reference disputes is never kept or replaced by the new code
//!   (a re-ordered reading only adds votes);
//! - a replacement applied has two class-A supporters whose votes are
//!   neither moved nor beside an insertion, and a replacement of the
//!   reference that is a dispute here was stopped by a class-B `Same` vote
//!   or by too few such supporters, nothing else (the tally counts those
//!   the moved rule stopped and those the insertion rule stopped, right and
//!   wrong against the print);
//! - a word two of whose texts (Vision's and the votes') differ only in a
//!   count of repeated characters is a count dispute, and every other word
//!   is not (the generator makes words with runs of one character and count
//!   slips, and the tally counts the replacements `main` makes that this
//!   turns into count disputes, right and wrong against the print);
//! - class A is `main`: the same readings survive in Vision's order with the
//!   same votes, insertions and regroups, and every reading `main` discards
//!   is discarded or kept as class B, with `main`'s counts;
//! - never more replacements whose text is not the print's than `main`.
//!
//! **The fill-equal rule** (module docs of `correct`, "Comparison rules") is
//! the one permitted divergence, asserted precisely: every case is also run
//! through the same code with the rule off
//! ([`correct_without_fill_rule`](crate::correct::correct_without_fill_rule),
//! the behaviour before the rule), and the two outcomes must be equal
//! (readings set aside, class-B readings, insertions, regroups, every vote
//! with its flags, every decision) except that a vote may be `Same` where
//! the rule-off vote is a different text that [differs from Vision's word
//! only in fill](crate::correct::fill::differ_only_in_fill) (or, for a
//! class-B reading, is no vote while the reading has such a word). A word
//! with such a vote is never replaced, held or held as dissimilar; its
//! decision is `Keep` or a dispute; and a replacement anywhere is one the
//! rule-off code makes too. Against `main`, the same reason, checked per
//! word, is the only one allowed for a class-A `Same` where `main` votes a
//! different text, for a word `main` disputes that is now kept (a reader
//! confirms Vision's word), and for a replacement of `main` that is now a
//! dispute with two unflagged supporters. The tally counts the words the
//! rule changed (`fill_*`), by their fate with the rule off and on, so the
//! disputes and count disputes it removed are visible; none of them counts
//! toward `dispute_to_keep`, which stays asserted 0.
//!
//! A tenth of the generated cases are *swap families*: small tables (one to
//! three rows and columns of similar numbers) that Vision lists by column,
//! read without slips row by row, in Vision's order with three cells
//! rotated, or with two cells swapped; Vision's misreads there are
//! look-alike letters that no reader makes. The tally counts the
//! replacements `main` makes that moved texts turn into disputes, right and
//! wrong against the print. A test of its own runs swap families only and
//! asserts no wrong replacement at all where Vision misread at most one
//! word of the page.
//!
//! [`correct_with_layout`]: crate::correct::correct_with_layout
//! [`decide_word`]: crate::pipeline::decide_word

use std::fmt::Write as _;
use std::ops::Range;

use super::Rng;
use super::reference as main_ref;
use crate::correct::{self, Class, Decision, Outcome, Params, Reading, Vote, WordVote, fill};
use crate::pipeline::{Applied, decide_word};

// ---- pages ---------------------------------------------------------------------

/// Vision's words with their lines and blocks.
#[derive(Debug, Clone, Default)]
pub(super) struct Page {
    pub(super) words: Vec<String>,
    pub(super) lines: Vec<Range<usize>>,
    pub(super) blocks: Vec<Range<usize>>,
    /// The printed word of each Vision word, where known (empty: unknown).
    pub(super) truth: Vec<Option<String>>,
}

impl Page {
    /// A page from text where `|` is a block break and `/` a line break.
    pub(super) fn parse(text: &str) -> Self {
        let mut page = Self::default();
        for block in text.split('|') {
            let first = page.lines.len();
            for line in block.split('/') {
                let start = page.words.len();
                page.words
                    .extend(line.split_whitespace().map(str::to_owned));
                if page.words.len() > start {
                    page.lines.push(start..page.words.len());
                }
            }
            if page.lines.len() > first {
                page.blocks.push(first..page.lines.len());
            }
        }
        page
    }

    /// The word range of block `b`.
    pub(super) fn block_words(&self, b: usize) -> Range<usize> {
        let lines = self.blocks[b].clone();
        self.lines[lines.start].start..self.lines[lines.end - 1].end
    }
}

/// What a reading covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Scope {
    Page,
    Block(usize),
}

/// A reading of `page` with the given scope.
pub(super) fn reading(page: &Page, name: &str, scope: Scope, text: &str) -> Reading {
    let span = match scope {
        Scope::Page => 0..page.words.len(),
        Scope::Block(b) => page.block_words(b),
    };
    Reading::new(name, text, span)
}

// ---- the comparison --------------------------------------------------------------

/// A word's fate, comparable across the two implementations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Fate {
    Keep,
    Replace(String),
    Held(String),
    Dissimilar(String),
    Dispute,
    /// A dispute on a count of repeated characters (the reference has none).
    CountDispute,
}

impl Fate {
    fn of_ref(a: &main_ref::Applied) -> Self {
        match a {
            main_ref::Applied::Keep => Self::Keep,
            main_ref::Applied::Replace(t) => Self::Replace(t.clone()),
            main_ref::Applied::Held(t) => Self::Held(t.clone()),
            main_ref::Applied::Dissimilar(t) => Self::Dissimilar(t.clone()),
            main_ref::Applied::Dispute => Self::Dispute,
        }
    }

    fn of_new(a: &Applied) -> Self {
        match a {
            Applied::Keep => Self::Keep,
            Applied::Replace(t) => Self::Replace(t.clone()),
            Applied::Held(t) => Self::Held(t.clone()),
            Applied::Dissimilar(t) => Self::Dissimilar(t.clone()),
            Applied::Dispute => Self::Dispute,
            Applied::CountDispute => Self::CountDispute,
        }
    }

    /// The text the word ends with before any tiebreak.
    pub(super) fn text<'a>(&'a self, vision: &'a str) -> &'a str {
        match self {
            Self::Replace(t) => t,
            _ => vision,
        }
    }

    pub(super) fn short(&self) -> String {
        match self {
            Self::Keep => "Keep".into(),
            Self::Replace(t) => format!("Replace {t}"),
            Self::Held(t) => format!("Held {t}"),
            Self::Dissimilar(t) => format!("Dissimilar {t}"),
            Self::Dispute => "Dispute".into(),
            Self::CountDispute => "CountDispute".into(),
        }
    }
}

/// Both implementations on one page and reading set.
pub(super) struct Compared {
    /// `main`'s fate of each word.
    pub(super) reference: Vec<Fate>,
    /// The current code's.
    pub(super) current: Vec<Fate>,
    /// The current code's with the fill-equal rule off (as before the rule).
    pub(super) parent: Vec<Fate>,
    /// Per word: a vote on it is `Same` by the fill-equal rule alone.
    pub(super) fill_same: Vec<bool>,
    /// The current outcome.
    pub(super) outcome: Outcome,
}

/// Counts over many comparisons, to show what the generator exercised.
#[derive(Debug, Default)]
pub(super) struct Tally {
    pub(super) cases: usize,
    pub(super) readings: usize,
    pub(super) reordered: usize,
    pub(super) discarded: usize,
    pub(super) reordered_same: usize,
    pub(super) reordered_different: usize,
    pub(super) replaced_by_both: usize,
    pub(super) replace_to_dispute: usize,
    pub(super) keep_to_dispute: usize,
    pub(super) dispute_to_keep: usize,
    pub(super) dispute_to_replace: usize,
    pub(super) held_by_both: usize,
    /// Count disputes, and of them the words `main` replaced (applied),
    /// held back (digit rule or dissimilar), disputed or kept.
    pub(super) count_disputes: usize,
    pub(super) replace_to_count: usize,
    pub(super) held_to_count: usize,
    pub(super) dispute_to_count: usize,
    pub(super) keep_to_count: usize,
    /// Of the replacements `main` applied that are now count disputes, those
    /// whose text was wrong (the print says otherwise) and right.
    pub(super) count_stopped_wrong: usize,
    pub(super) count_stopped_right: usize,
    /// Of the replacements `main` applied that are now disputes because a
    /// supporter's text is moved (and not because a class-B reading votes
    /// `Same`, which stops a replacement first), those whose text was wrong
    /// and right.
    pub(super) moved_stopped_wrong: usize,
    pub(super) moved_stopped_right: usize,
    /// Of the replacements `main` applied that are now disputes because a
    /// supporter's vote is beside an insertion (and neither a class-B
    /// `Same` vote nor the moved rule stops them), those whose text was
    /// wrong and right: the cost and the gain of that rule.
    pub(super) beside_stopped_wrong: usize,
    pub(super) beside_stopped_right: usize,
    /// Replacements applied whose text is not the print's, by `main` and now
    /// (only where the generator knows the print's word).
    pub(super) harmful_main: usize,
    pub(super) harmful_now: usize,
    /// Cases with 6 or more readings.
    pub(super) wide_sets: usize,
    /// Readings made only of markers.
    pub(super) marker_only: usize,
    /// Readings with a marker inside a split number.
    pub(super) marker_in_split: usize,
    /// Cases with a word the fill-equal rule changed, and those words.
    pub(super) fill_cases: usize,
    pub(super) fill_words: usize,
    /// Of those words, by their fate with the rule off and on: count
    /// disputes now kept or plain disputes, disputes now kept, replacements
    /// (applied, or held by the digit rule or as dissimilar) now kept or
    /// disputed, and those whose fate did not change.
    pub(super) fill_count_to_keep: usize,
    pub(super) fill_count_to_dispute: usize,
    pub(super) fill_dispute_to_keep: usize,
    pub(super) fill_replace_to_keep: usize,
    pub(super) fill_replace_to_dispute: usize,
    pub(super) fill_held_to_keep: usize,
    pub(super) fill_held_to_dispute: usize,
    pub(super) fill_unchanged: usize,
    /// Of those words, the ones `main` disputes that are now kept (a reader
    /// confirms Vision's word), kept apart from `dispute_to_keep`.
    pub(super) fill_main_dispute_to_keep: usize,
}

/// Run both on `page` and `readings` and check every property in the module
/// docs; `context` names the case in a failure.
#[allow(clippy::too_many_lines)] // one check after another, kept together
pub(super) fn compare(page: &Page, readings: &[Reading], context: &dyn Fn() -> String) -> Compared {
    let reference = main_ref::correct(&page.words, readings, &main_ref::Params::default())
        .unwrap_or_else(|e| panic!("reference failed: {e:?}\n{}", context()));
    let outcome = correct::correct_with_layout(
        &page.words,
        &page.lines,
        &page.blocks,
        readings,
        &Params::default(),
    )
    .unwrap_or_else(|e| panic!("current failed: {e:?}\n{}", context()));
    let fail = |what: String| -> ! { panic!("{what}\n{}", context()) };
    let (fill_same, parent) = only_the_fill_rule(page, readings, &outcome, context);

    // Class A is main.
    let mut gone: Vec<(usize, usize, usize)> = outcome
        .discarded
        .iter()
        .chain(outcome.reordered.iter().map(|r| &r.in_order))
        .map(|d| (d.reading, d.differing, d.total))
        .collect();
    gone.sort_unstable();
    let main_gone: Vec<(usize, usize, usize)> = reference
        .discarded
        .iter()
        .map(|d| (d.reading, d.differing, d.total))
        .collect();
    if gone != main_gone {
        fail(format!("readings set aside {gone:?}, main {main_gone:?}"));
    }
    let insertions = |o: &Outcome| -> Vec<(usize, usize, String, Option<usize>)> {
        o.insertions
            .iter()
            .map(|i| (i.reading, i.word, i.text.clone(), i.after_vision))
            .collect()
    };
    let main_insertions: Vec<(usize, usize, String, Option<usize>)> = reference
        .insertions
        .iter()
        .map(|i| (i.reading, i.word, i.text.clone(), i.after_vision))
        .collect();
    if insertions(&outcome) != main_insertions {
        fail("insertions differ from main's".into());
    }
    let regroups: Vec<(usize, Range<usize>, Range<usize>)> = outcome
        .regroups
        .iter()
        .map(|g| (g.reading, g.vision.clone(), g.words.clone()))
        .collect();
    let main_regroups: Vec<(usize, Range<usize>, Range<usize>)> = reference
        .regroups
        .iter()
        .map(|g| (g.reading, g.vision.clone(), g.words.clone()))
        .collect();
    if regroups != main_regroups {
        fail("regroups differ from main's".into());
    }

    let mut ref_fates = Vec::with_capacity(page.words.len());
    let mut new_fates = Vec::with_capacity(page.words.len());
    for (w, vision) in page.words.iter().enumerate() {
        let votes = outcome.votes_for(w);
        let in_order: Vec<(usize, main_ref::Vote)> = votes
            .iter()
            .filter(|v| v.class == Class::InOrder)
            .map(|v| (v.reading, to_ref_vote(&v.vote)))
            .collect();
        let main_votes: Vec<(usize, main_ref::Vote)> = reference
            .votes_for(w)
            .iter()
            .map(|v| (v.reading, v.vote.clone()))
            .collect();
        // The one permitted difference: `Same` where `main` votes a text
        // that differs from Vision's only in fill.
        let same_by_fill = |(new, old): (&(usize, main_ref::Vote), &(usize, main_ref::Vote))| {
            new == old
                || (new.0 == old.0
                    && new.1 == main_ref::Vote::Same
                    && matches!(&old.1, main_ref::Vote::Different(t)
                        if fill::differ_only_in_fill(vision, t)))
        };
        if in_order.len() != main_votes.len() || !in_order.iter().zip(&main_votes).all(same_by_fill)
        {
            fail(format!(
                "word {w} {vision:?}: class-A votes {in_order:?}, main {main_votes:?}"
            ));
        }
        if in_order != main_votes && !fill_same[w] {
            fail(format!("word {w} {vision:?}: a fill-equal vote not seen"));
        }
        let mut seen: Vec<usize> = votes.iter().map(|v| v.reading).collect();
        let all = seen.len();
        seen.dedup();
        if seen.len() != all {
            fail(format!("word {w}: a reading votes twice: {votes:?}"));
        }
        if votes
            .iter()
            .any(|v| v.class == Class::Reordered && v.vote == Vote::Missing)
        {
            fail(format!("word {w}: a class-B Missing vote: {votes:?}"));
        }

        let decision = &outcome.decisions[w];
        let main_decision = &reference.decisions[w];
        if let Decision::Replace { text, readings } = decision {
            let same = matches!(
                main_decision,
                main_ref::Decision::Replace { text: t, readings: r } if t == text && r == readings
            );
            if !same {
                fail(format!(
                    "word {w} {vision:?}: decided {decision:?}, main {main_decision:?}"
                ));
            }
        }
        let new = Fate::of_new(&decide_word(vision, decision, votes));
        let old = Fate::of_ref(&main_ref::apply_decision(vision, main_decision));
        match (&old, &new) {
            (_, Fate::Replace(t) | Fate::Held(t) | Fate::Dissimilar(t)) if old != new => {
                fail(format!(
                    "word {w} {vision:?}: {} where main gives {} (text {t:?})",
                    new.short(),
                    old.short()
                ));
            }
            // A reader whose word differs from Vision's only in fill
            // confirms Vision's word: the rule's one permitted change.
            (Fate::Dispute, Fate::Keep) if fill_same[w] => {}
            // A word `main` disputes is disputed (or held back) here too:
            // a re-ordered reading only adds votes, and an added vote never
            // turns a dispute into agreement.
            (Fate::Dispute, Fate::Keep | Fate::Replace(_)) => {
                fail(format!(
                    "word {w} {vision:?}: main disputes it, now {}",
                    new.short()
                ));
            }
            _ => {}
        }
        if new.text(vision) != vision && new.text(vision) != old.text(vision) {
            fail(format!(
                "word {w} {vision:?}: final text differs from main's"
            ));
        }
        // A replacement applied has two supporters whose votes are neither
        // moved nor beside an insertion; a replacement of `main` that is a
        // dispute here was stopped by a class-B `Same` vote, by too few
        // such supporters, or by a reader whose word differs from Vision's
        // only in fill, and by nothing else.
        if let Fate::Replace(t) = &new
            && supporters(votes, t, flagged) < 2
        {
            fail(format!(
                "word {w} {vision:?}: replaced by {t:?} without two unflagged supporters: {votes:?}"
            ));
        }
        if let (Fate::Replace(t), Fate::Dispute) = (&old, &new)
            && !reordered_same(votes)
            && !fill_same[w]
            && supporters(votes, t, flagged) >= 2
        {
            fail(format!(
                "word {w} {vision:?}: main's replacement by {t:?} disputed for no reason: {votes:?}"
            ));
        }
        if votes.iter().any(|v| {
            v.beside_insertion
                && (v.class != Class::InOrder || !matches!(v.vote, Vote::Different(_)))
        }) {
            fail(format!(
                "word {w}: beside an insertion on a vote that is no class-A different text: {votes:?}"
            ));
        }
        // A count difference among the word's texts is always a count
        // dispute, whatever the agreement.
        let read = votes.iter().filter_map(|v| match &v.vote {
            Vote::Different(t) => Some(t.as_str()),
            _ => None,
        });
        let counted = correct::has_count_difference(std::iter::once(vision.as_str()).chain(read));
        if counted != (new == Fate::CountDispute) {
            fail(format!(
                "word {w} {vision:?}: count difference {counted}, now {}; votes {votes:?}",
                new.short()
            ));
        }
        // Replacements are a subset of `main`'s and of the rule-off code's.
        if let Fate::Replace(t) = &new
            && (old != new || parent[w] != new)
        {
            fail(format!(
                "word {w} {vision:?}: replaced by {t:?}; main {}, rule off {}",
                old.short(),
                parent[w].short()
            ));
        }
        ref_fates.push(old);
        new_fates.push(new);
    }
    Compared {
        reference: ref_fates,
        current: new_fates,
        parent,
        fill_same,
        outcome,
    }
}

/// The fill-equal rule is the only difference between `outcome` and the
/// same code with the rule off (module docs): equal readings set aside,
/// class-B readings, insertions and regroups; every vote equal, or `Same`
/// where the rule-off vote is a text that differs from Vision's word only
/// in fill (for a class-B reading also where it has no vote and the reading
/// has such a word); a word with no such vote decided alike; a word with one
/// kept or disputed, never replaced. Returns per word whether it has such a
/// vote, and every word's fate with the rule off.
fn only_the_fill_rule(
    page: &Page,
    readings: &[Reading],
    outcome: &Outcome,
    context: &dyn Fn() -> String,
) -> (Vec<bool>, Vec<Fate>) {
    let fail = |what: String| -> ! { panic!("{what}\n{}", context()) };
    let off = correct::correct_without_fill_rule(
        &page.words,
        &page.lines,
        &page.blocks,
        readings,
        &Params::default(),
    )
    .unwrap_or_else(|e| fail(format!("rule off failed: {e:?}")));
    if outcome.discarded != off.discarded
        || outcome.reordered != off.reordered
        || outcome.insertions != off.insertions
        || outcome.regroups != off.regroups
    {
        fail("the fill-equal rule changed what is set aside, inserted or regrouped".into());
    }
    let mut fill_same = Vec::with_capacity(page.words.len());
    let mut fates = Vec::with_capacity(page.words.len());
    for (w, vision) in page.words.iter().enumerate() {
        let (on, before) = (outcome.votes_for(w), off.votes_for(w));
        let mut changed = false;
        let mut matched = 0;
        for v in on {
            let old = before.iter().find(|o| o.reading == v.reading);
            matched += usize::from(old.is_some());
            if old == Some(v) {
                continue;
            }
            let by_fill = v.vote == Vote::Same
                && !v.moved
                && !v.beside_insertion
                && match old {
                    Some(o) => {
                        o.class == v.class
                            && matches!(&o.vote, Vote::Different(t)
                                if fill::differ_only_in_fill(vision, t))
                    }
                    None => {
                        v.class == Class::Reordered
                            && readings[v.reading]
                                .words()
                                .iter()
                                .any(|x| fill::differ_only_in_fill(vision, x))
                    }
                };
            if !by_fill {
                fail(format!(
                    "word {w} {vision:?}: vote {v:?}, with the rule off {old:?}"
                ));
            }
            changed = true;
        }
        if matched != before.len() {
            fail(format!(
                "word {w} {vision:?}: votes {on:?}, with the rule off {before:?}"
            ));
        }
        let (decision, decision_off) = (&outcome.decisions[w], &off.decisions[w]);
        let fate = Fate::of_new(&decide_word(vision, decision, on));
        if changed {
            if matches!(decision, Decision::Replace { .. })
                || matches!(fate, Fate::Replace(_) | Fate::Held(_) | Fate::Dissimilar(_))
            {
                fail(format!(
                    "word {w} {vision:?}: a fill-equal vote, and {decision:?} ({})",
                    fate.short()
                ));
            }
        } else if decision != decision_off {
            fail(format!(
                "word {w} {vision:?}: decided {decision:?}, with the rule off {decision_off:?}"
            ));
        }
        fill_same.push(changed);
        fates.push(Fate::of_new(&decide_word(vision, decision_off, before)));
    }
    (fill_same, fates)
}

/// Whether a class-B reading votes `Same`: that stops a replacement before
/// any other rule.
fn reordered_same(votes: &[WordVote]) -> bool {
    votes
        .iter()
        .any(|v| v.class == Class::Reordered && v.vote == Vote::Same)
}

/// The class-A votes for `text` that `excluded` does not set aside.
fn supporters(votes: &[WordVote], text: &str, excluded: impl Fn(&WordVote) -> bool) -> usize {
    votes
        .iter()
        .filter(|v| {
            v.class == Class::InOrder
                && !excluded(v)
                && matches!(&v.vote, Vote::Different(t) if t == text)
        })
        .count()
}

/// Neither moved nor beside an insertion: a vote that supports a
/// replacement.
fn flagged(v: &WordVote) -> bool {
    v.moved || v.beside_insertion
}

/// Whether the moved rule is what stops `main`'s replacement by `text` of
/// a word with `votes`: no class-B reading votes `Same` (which would stop
/// it first), and fewer than two of the text's class-A votes are not moved.
fn stopped_by_moved(votes: &[WordVote], text: &str) -> bool {
    !reordered_same(votes) && supporters(votes, text, |v| v.moved) < 2
}

/// Whether the rule against a substitution beside an insertion is what
/// stops `main`'s replacement by `text`: neither a class-B `Same` vote nor
/// the moved rule stops it, and fewer than two of the text's class-A votes
/// are neither moved nor beside an insertion.
fn stopped_beside_insertion(votes: &[WordVote], text: &str) -> bool {
    !reordered_same(votes)
        && supporters(votes, text, |v| v.moved) >= 2
        && supporters(votes, text, flagged) < 2
}

fn to_ref_vote(v: &Vote) -> main_ref::Vote {
    match v {
        Vote::Same => main_ref::Vote::Same,
        Vote::Different(t) => main_ref::Vote::Different(t.clone()),
        Vote::Missing => main_ref::Vote::Missing,
    }
}

impl Tally {
    /// Count what `c` did against the print's words, `truth[w]` for Vision
    /// word `w` where known.
    fn add_truth(&mut self, page: &Page, c: &Compared) {
        for (w, vision) in page.words.iter().enumerate() {
            let Some(Some(truth)) = page.truth.get(w) else {
                continue;
            };
            let wrong = |f: &Fate| matches!(f, Fate::Replace(t) if t != truth);
            self.harmful_main += usize::from(wrong(&c.reference[w]));
            self.harmful_now += usize::from(wrong(&c.current[w]));
            if let (Fate::Replace(t), Fate::CountDispute) = (&c.reference[w], &c.current[w]) {
                if t == truth && vision != truth {
                    self.count_stopped_right += 1;
                } else if t != truth {
                    self.count_stopped_wrong += 1;
                }
            }
            if let (Fate::Replace(t), Fate::Dispute) = (&c.reference[w], &c.current[w])
                && !c.fill_same[w]
                && stopped_by_moved(c.outcome.votes_for(w), t)
            {
                if t == truth && vision != truth {
                    self.moved_stopped_right += 1;
                } else if t != truth {
                    self.moved_stopped_wrong += 1;
                }
            }
            if let (Fate::Replace(t), Fate::Dispute) = (&c.reference[w], &c.current[w])
                && !c.fill_same[w]
                && stopped_beside_insertion(c.outcome.votes_for(w), t)
            {
                if t == truth && vision != truth {
                    self.beside_stopped_right += 1;
                } else if t != truth {
                    self.beside_stopped_wrong += 1;
                }
            }
        }
    }

    fn add(&mut self, readings: usize, c: &Compared) {
        self.cases += 1;
        self.readings += readings;
        let words = c.fill_same.iter().filter(|&&f| f).count();
        self.fill_cases += usize::from(words > 0);
        self.fill_words += words;
        for w in (0..c.current.len()).filter(|&w| c.fill_same[w]) {
            match (&c.parent[w], &c.current[w]) {
                (old, new) if old == new => self.fill_unchanged += 1,
                (Fate::CountDispute, Fate::Keep) => self.fill_count_to_keep += 1,
                (Fate::CountDispute, Fate::Dispute) => self.fill_count_to_dispute += 1,
                (Fate::Dispute, Fate::Keep) => self.fill_dispute_to_keep += 1,
                (Fate::Replace(_), Fate::Keep) => self.fill_replace_to_keep += 1,
                (Fate::Replace(_), Fate::Dispute) => self.fill_replace_to_dispute += 1,
                (Fate::Held(_) | Fate::Dissimilar(_), Fate::Keep) => self.fill_held_to_keep += 1,
                (Fate::Held(_) | Fate::Dissimilar(_), Fate::Dispute) => {
                    self.fill_held_to_dispute += 1;
                }
                (old, new) => panic!(
                    "the fill-equal rule made {} of {}",
                    new.short(),
                    old.short()
                ),
            }
            if (&c.reference[w], &c.current[w]) == (&Fate::Dispute, &Fate::Keep) {
                self.fill_main_dispute_to_keep += 1;
            }
        }
        self.reordered += c.outcome.reordered.len();
        self.discarded += c.outcome.discarded.len();
        for w in 0..c.current.len() {
            for v in c.outcome.votes_for(w) {
                match (v.class, &v.vote) {
                    (Class::Reordered, Vote::Same) => self.reordered_same += 1,
                    (Class::Reordered, _) => self.reordered_different += 1,
                    _ => {}
                }
            }
            match (&c.reference[w], &c.current[w]) {
                (Fate::Replace(_), Fate::Replace(_)) => self.replaced_by_both += 1,
                (Fate::Replace(_), Fate::Dispute) => self.replace_to_dispute += 1,
                (Fate::Keep, Fate::Dispute) => self.keep_to_dispute += 1,
                // Counted apart, in `fill_main_dispute_to_keep`.
                (Fate::Dispute, Fate::Keep) if c.fill_same[w] => {}
                (Fate::Dispute, Fate::Keep) => self.dispute_to_keep += 1,
                (Fate::Dispute, Fate::Replace(_)) => self.dispute_to_replace += 1,
                (Fate::Held(_) | Fate::Dissimilar(_), Fate::Held(_) | Fate::Dissimilar(_)) => {
                    self.held_by_both += 1;
                }
                (old, Fate::CountDispute) => {
                    self.count_disputes += 1;
                    match old {
                        Fate::Replace(_) => self.replace_to_count += 1,
                        Fate::Held(_) | Fate::Dissimilar(_) => self.held_to_count += 1,
                        Fate::Dispute | Fate::CountDispute => self.dispute_to_count += 1,
                        Fate::Keep => self.keep_to_count += 1,
                    }
                }
                _ => {}
            }
        }
    }
}

// ---- the generator -----------------------------------------------------------------

const WORDS: &[&str] = &[
    "Annual",
    "Report",
    "Total",
    "Net",
    "Invoice",
    "Summary",
    "Reference",
    "Statement",
    "Regulatory",
    "Notice",
    "Apr",
    "May",
    "Jun",
    "Details",
    "Balance",
    "Due",
];

const FOOTER: &[&str] = &[
    "please",
    "retain",
    "this",
    "statement",
    "for",
    "your",
    "records",
];

/// A page as printed: units (one Vision line each), Vision's blocks of
/// units, and the order in which the print is read.
struct Print {
    units: Vec<Vec<String>>,
    blocks: Vec<Vec<usize>>,
    reading_order: Vec<usize>,
    /// The digits the page's numbers are made of.
    digits: Vec<u8>,
}

impl Rng {
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

fn number(rng: &mut Rng, digits: &[u8]) -> String {
    let len = 2 + rng.below(4);
    let mut s: String = (0..len).map(|_| char::from(*rng.pick(digits))).collect();
    if len == 5 && rng.chance(40) {
        s.insert(2, ',');
    }
    s
}

/// A word with runs of one repeated character: a masked number, a run of
/// dots, dashes or underscores, or a number with repeated digits.
fn repeated(rng: &mut Rng, digits: &[u8]) -> String {
    let run = |rng: &mut Rng, c: char| -> String {
        let n = 2 + rng.below(4);
        std::iter::repeat_n(c, n).collect()
    };
    let tail =
        |rng: &mut Rng| -> String { (0..4).map(|_| char::from(*rng.pick(digits))).collect() };
    match rng.below(6) {
        0 => format!("{}-{}-{}", run(rng, '*'), run(rng, '*'), tail(rng)),
        1 => format!("{}{}", run(rng, 'X'), tail(rng)),
        2 => {
            let c = *rng.pick(&['.', '-', '_']);
            run(rng, c)
        }
        3 => format!("1{}", run(rng, '0')),
        4 => format!("${}{}", char::from(*rng.pick(digits)), run(rng, '0')),
        _ => format!("A{}a", run(rng, 'a')),
    }
}

/// A word or a number for a cell.
fn cell(rng: &mut Rng, digits: &[u8], pool: &[String]) -> Vec<String> {
    if !pool.is_empty() && rng.chance(35) {
        return vec![rng.pick(pool).clone()];
    }
    if rng.chance(10) {
        return vec![repeated(rng, digits)];
    }
    if rng.chance(75) {
        vec![number(rng, digits)]
    } else {
        vec![(*rng.pick(WORDS)).to_owned()]
    }
}

fn print(rng: &mut Rng) -> Print {
    const ALPHABETS: &[&[u8]] = &[b"01", b"019", b"0157", b"0123456789"];
    let digits = rng.pick(ALPHABETS).to_vec();
    // Repeated and similar numbers.
    let pool: Vec<String> = (0..rng.below(4)).map(|_| number(rng, &digits)).collect();
    let mut units: Vec<Vec<String>> = Vec::new();
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut reading_order: Vec<usize> = Vec::new();
    let unit = |units: &mut Vec<Vec<String>>, words: Vec<String>| {
        units.push(words);
        units.len() - 1
    };
    if rng.chance(40) {
        let n = 1 + rng.below(3);
        let words = (0..n).map(|_| (*rng.pick(WORDS)).to_owned()).collect();
        let u = unit(&mut units, words);
        blocks.push(vec![u]);
        reading_order.push(u);
    }
    match rng.below(3) {
        // A table: Vision has one block per column, the print is read row by
        // row.
        0 => {
            let (cols, rows) = (2 + rng.below(3), 1 + rng.below(5));
            let mut grid = vec![Vec::new(); cols];
            for _ in 0..rows {
                for col in &mut grid {
                    let words = cell(rng, &digits, &pool);
                    col.push(unit(&mut units, words));
                }
            }
            for r in 0..rows {
                reading_order.extend(grid.iter().map(|col| col[r]));
            }
            blocks.extend(grid);
        }
        // Labels and values: Vision has the values block and the labels
        // block, the print "label value" lines.
        1 => {
            let n = 1 + rng.below(5);
            let (mut labels, mut values) = (Vec::new(), Vec::new());
            for _ in 0..n {
                let label = vec![format!("{}:", rng.pick(WORDS))];
                labels.push(unit(&mut units, label));
                let value = cell(rng, &digits, &pool);
                values.push(unit(&mut units, value));
                reading_order.push(labels[labels.len() - 1]);
                reading_order.push(values[values.len() - 1]);
            }
            if rng.chance(50) {
                blocks.push(values);
                blocks.push(labels);
            } else {
                blocks.push(labels);
                blocks.push(values);
            }
        }
        // Running text in Vision's order.
        _ => {
            for _ in 0..=rng.below(3) {
                let mut block = Vec::new();
                for _ in 0..=rng.below(3) {
                    let words = (0..=rng.below(4))
                        .flat_map(|_| cell(rng, &digits, &pool))
                        .collect();
                    let u = unit(&mut units, words);
                    block.push(u);
                    reading_order.push(u);
                }
                blocks.push(block);
            }
        }
    }
    if rng.chance(40) {
        let words = FOOTER.iter().map(|w| (*w).to_owned()).collect();
        let u = unit(&mut units, words);
        blocks.push(vec![u]);
        reading_order.push(u);
    }
    Print {
        units,
        blocks,
        reading_order,
        digits,
    }
}

/// A misread of `word`: a run of one repeated character a character longer
/// or shorter (a count slip), one digit for another of the page's digits, or
/// a look-alike letter.
fn misread(rng: &mut Rng, word: &str, digits: &[u8]) -> String {
    let runs: Vec<(usize, char, usize)> = {
        let mut at = 0;
        correct::count::runs(word)
            .map(|(c, n)| {
                let start = at;
                at += c.len_utf8() * n;
                (start, c, n)
            })
            .filter(|&(_, _, n)| n >= 2)
            .collect()
    };
    if !runs.is_empty() && rng.chance(50) {
        let (start, c, n) = *rng.pick(&runs);
        let mut out = word[..start].to_owned();
        let slipped = if rng.chance(50) { n + 1 } else { n - 1 };
        out.extend(std::iter::repeat_n(c, slipped));
        out.push_str(&word[start + c.len_utf8() * n..]);
        return out;
    }
    let positions: Vec<usize> = word
        .char_indices()
        .filter(|(_, c)| c.is_ascii_digit())
        .map(|(i, _)| i)
        .collect();
    if positions.is_empty() {
        return format!("{word}l");
    }
    let at = *rng.pick(&positions);
    let old = word.as_bytes()[at];
    let new = if rng.chance(85) {
        let others: Vec<u8> = digits.iter().copied().filter(|&d| d != old).collect();
        if others.is_empty() {
            b'8'
        } else {
            *rng.pick(&others)
        }
    } else {
        match old {
            b'0' => b'O',
            b'1' => b'l',
            b'5' => b'S',
            _ => b'B',
        }
    };
    let mut bytes = word.as_bytes().to_vec();
    bytes[at] = new;
    String::from_utf8(bytes).unwrap_or_else(|_| word.to_owned())
}

/// Vision's page for a print: the units in block order with OCR errors.
fn vision_of(rng: &mut Rng, p: &Print, error_percent: usize) -> Page {
    let mut page = Page::default();
    for block in &p.blocks {
        let first = page.lines.len();
        for &u in block {
            let start = page.words.len();
            for w in &p.units[u] {
                if rng.chance(error_percent) {
                    page.words.push(misread(rng, w, &p.digits));
                    page.truth.push(Some(w.clone()));
                } else if w.contains(',') && rng.chance(5) {
                    let (a, b) = w.split_at(w.find(',').unwrap_or(0) + 1);
                    page.words.push(a.to_owned());
                    page.words.push(b.to_owned());
                    page.truth.extend([None, None]);
                } else {
                    page.words.push(w.clone());
                    page.truth.push(Some(w.clone()));
                }
            }
            page.lines.push(start..page.words.len());
        }
        page.blocks.push(first..page.lines.len());
    }
    page
}

/// What a reader gets wrong beyond its own slips.
#[derive(Clone, Copy)]
struct Shared<'a> {
    /// Misreadings that several readers make the same way.
    common: &'a [(usize, usize, String)],
    /// The percentage of words the reader misreads.
    slips: usize,
    /// A unit that the reader leaves out (an omission that other readers
    /// share).
    skip: Option<usize>,
}

/// The text of `units` of `p` in `order`, with a reader's slips.
fn read_units(rng: &mut Rng, p: &Print, order: &[usize], shared: Shared<'_>) -> String {
    let Shared {
        common,
        slips,
        skip,
    } = shared;
    let markers = rng.chance(15);
    let omit = if rng.chance(25) { 15 } else { 0 };
    let mut out: Vec<String> = Vec::new();
    for &u in order {
        if skip == Some(u) || rng.chance(omit) {
            continue;
        }
        if markers && rng.chance(40) {
            out.push((*rng.pick(&["#", "##", "###"])).to_owned());
        }
        for (k, w) in p.units[u].iter().enumerate() {
            // A misreading the readers share.
            if let Some((.., alt)) = common.iter().find(|(cu, ck, _)| *cu == u && *ck == k)
                && rng.chance(60)
            {
                out.push(alt.clone());
                continue;
            }
            match rng.below(100) {
                n if n < slips => out.push(misread(rng, w, &p.digits)),
                n if n < slips + 3 && w.chars().count() >= 3 => {
                    let cut = w.char_indices().nth(1 + rng.below(w.chars().count() - 2));
                    let cut = cut.map_or(1, |(i, _)| i);
                    out.push(w[..cut].to_owned());
                    // A marker inside the split token: `10 # 00`.
                    if rng.chance(30) {
                        out.push("#".to_owned());
                    }
                    out.push(w[cut..].to_owned());
                }
                n if n < slips + 6 => {
                    if let Some(last) = out.last_mut() {
                        last.push_str(w);
                    } else {
                        out.push(w.clone());
                    }
                }
                n if n < slips + 8 => {
                    out.push(w.clone());
                    out.push((*rng.pick(WORDS)).to_owned());
                }
                _ => out.push(w.clone()),
            }
        }
        if markers && rng.chance(20) {
            out.push("##".to_owned());
        }
    }
    flow(rng, &out)
}

fn flow(rng: &mut Rng, words: &[String]) -> String {
    let mut s = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            s.push_str(if rng.chance(30) { "\n" } else { " " });
        }
        s.push_str(w);
    }
    s
}

fn shuffle<T>(rng: &mut Rng, items: &mut [T]) {
    for i in (1..items.len()).rev() {
        items.swap(i, rng.below(i + 1));
    }
}

/// A reading set for a page: 1 to 5 readings of mixed scopes and kinds, or in
/// one case of seven 6 to 8. Two readers may leave out the same row, and a
/// reading may be nothing but markers.
fn readings_of(rng: &mut Rng, p: &Print, page: &Page, other: &Print) -> Vec<(Scope, String)> {
    // Misreadings that several readers make the same way.
    let mut common = Vec::new();
    for (u, unit) in p.units.iter().enumerate() {
        for (k, w) in unit.iter().enumerate() {
            if rng.chance(6) {
                common.push((u, k, misread(rng, w, &p.digits)));
            }
        }
    }
    let vision_order: Vec<usize> = p.blocks.iter().flatten().copied().collect();
    let n = if rng.chance(15) {
        6 + rng.below(3)
    } else {
        1 + rng.below(5)
    };
    // A row that two readers both leave out.
    let omitted = (n >= 2 && rng.chance(30)).then(|| {
        let u = rng.below(p.units.len());
        let first = rng.below(n);
        let second = (first + 1 + rng.below(n - 1)) % n;
        (u, [first, second])
    });
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let shared = Shared {
            common: &common,
            slips: [0, 2, 5, 10][rng.below(4)],
            skip: omitted.and_then(|(u, readers)| readers.contains(&i).then_some(u)),
        };
        // A reading of nothing but markers.
        if rng.chance(4) {
            let words: Vec<String> = (0..=rng.below(5))
                .map(|_| "#".repeat(1 + rng.below(5)))
                .collect();
            out.push((Scope::Page, flow(rng, &words)));
            continue;
        }
        if rng.chance(35) {
            let b = rng.below(page.blocks.len());
            let text = read_units(rng, p, &p.blocks[b], shared);
            out.push((Scope::Block(b), text));
            continue;
        }
        let text = match rng.below(100) {
            0..=29 => read_units(rng, p, &p.reading_order, shared),
            30..=54 => read_units(rng, p, &vision_order, shared),
            55..=64 => {
                let mut order = vision_order.clone();
                shuffle(rng, &mut order);
                read_units(rng, p, &order, shared)
            }
            65..=74 => {
                let mut blocks = p.blocks.clone();
                shuffle(rng, &mut blocks);
                let order: Vec<usize> = blocks.into_iter().flatten().collect();
                read_units(rng, p, &order, shared)
            }
            75..=84 => {
                let foreign = Shared {
                    common: &[],
                    skip: None,
                    ..shared
                };
                read_units(rng, other, &other.reading_order, foreign)
            }
            _ => {
                let words = corrupted(rng, p, other);
                flow(rng, &words)
            }
        };
        out.push((Scope::Page, text));
    }
    out
}

/// A corrupted reading of `print`: a section repeated, half dropped, or 40 %
/// replaced by `other`'s words.
fn corrupted(rng: &mut Rng, print: &Print, other: &Print) -> Vec<String> {
    let words: Vec<String> = print
        .reading_order
        .iter()
        .flat_map(|&u| print.units[u].iter().cloned())
        .collect();
    let len = words.len();
    match rng.below(3) {
        0 => {
            let (from, to) = (len / 4, len / 4 + len / 2);
            let mut out = words[..to].to_vec();
            out.extend_from_slice(&words[from..to]);
            out.extend_from_slice(&words[to..]);
            out
        }
        1 => words[..len / 2].to_vec(),
        _ => {
            let (from, to) = (len * 3 / 10, len * 7 / 10);
            let mut out = words[..from].to_vec();
            let foreign = other.units.iter().flatten().cloned();
            out.extend(foreign.cycle().take(to - from));
            out.extend_from_slice(&words[to..]);
            out
        }
    }
}

// ---- swap families --------------------------------------------------------------

/// A small table read in another order: one to three rows and columns (two
/// cells at least) of similar numbers (`100`, `110`, `101`, ...; a value may
/// repeat), with an optional heading and footer. Vision has one block per
/// column; the print is read row by row.
fn table(rng: &mut Rng) -> (Print, Vec<usize>) {
    let (rows, cols) = loop {
        let (r, c) = (1 + rng.below(3), 1 + rng.below(3));
        if r * c >= 2 {
            break (r, c);
        }
    };
    let mut units: Vec<Vec<String>> = Vec::new();
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut reading_order = Vec::new();
    if rng.chance(50) {
        units.push(vec!["Annual".to_owned(), "Summary".to_owned()]);
        blocks.push(vec![0]);
        reading_order.push(0);
    }
    let first = units.len();
    for _ in 0..cols {
        let mut column = Vec::new();
        for _ in 0..rows {
            let value = format!(
                "1{}{}",
                char::from(b'0' + u8::try_from(rng.below(4)).unwrap_or(0)),
                if rng.chance(70) { '0' } else { '1' }
            );
            units.push(vec![value]);
            column.push(units.len() - 1);
        }
        blocks.push(column);
    }
    for r in 0..rows {
        reading_order.extend((0..cols).map(|c| first + c * rows + r));
    }
    if rng.chance(50) {
        units.push(FOOTER.iter().map(|w| (*w).to_owned()).collect());
        blocks.push(vec![units.len() - 1]);
        reading_order.push(units.len() - 1);
    }
    let cells = (first..first + rows * cols).collect();
    (
        Print {
            units,
            blocks,
            reading_order,
            digits: b"0123".to_vec(),
        },
        cells,
    )
}

/// Vision's page for a table print, with look-alike misreads only (`O` for
/// `0`, `l` for `1`), which the readers of the swap families never make.
fn table_vision(rng: &mut Rng, p: &Print) -> Page {
    let mut page = Page::default();
    for block in &p.blocks {
        let first = page.lines.len();
        for &u in block {
            let start = page.words.len();
            for w in &p.units[u] {
                let seen = if rng.chance(20) {
                    let (from, to) = if rng.chance(50) {
                        ('0', "O")
                    } else {
                        ('1', "l")
                    };
                    w.replacen(from, to, 1)
                } else {
                    w.clone()
                };
                page.words.push(seen);
                page.truth.push(Some(w.clone()));
            }
            page.lines.push(start..page.words.len());
        }
        page.blocks.push(first..page.lines.len());
    }
    page
}

/// Two to four page readings of a table print without slips, each in one
/// order: row by row, Vision's order, Vision's order with three cells
/// rotated, or with two cells swapped.
fn table_readings(rng: &mut Rng, p: &Print, cells: &[usize]) -> Vec<(Scope, String)> {
    let vision_order: Vec<usize> = p.blocks.iter().flatten().copied().collect();
    let position = |order: &[usize], unit: usize| order.iter().position(|&u| u == unit);
    (0..2 + rng.below(3))
        .map(|_| {
            let kind = rng.below(10);
            let mut order = if kind < 4 {
                p.reading_order.clone()
            } else {
                vision_order.clone()
            };
            if (6..=7).contains(&kind) && cells.len() >= 3 {
                // Three cells rotated.
                let mut picked = cells.to_vec();
                shuffle(rng, &mut picked);
                let at: Vec<usize> = picked[..3]
                    .iter()
                    .filter_map(|&u| position(&order, u))
                    .collect();
                if let [a, b, c] = at[..] {
                    let (x, y, z) = (order[a], order[b], order[c]);
                    (order[a], order[b], order[c]) = (y, z, x);
                }
            } else if kind >= 8 {
                // Two cells swapped.
                let a = position(&order, *rng.pick(cells));
                let b = position(&order, *rng.pick(cells));
                if let (Some(a), Some(b)) = (a, b) {
                    order.swap(a, b);
                }
            }
            let words: Vec<String> = order
                .iter()
                .flat_map(|&u| p.units[u].iter().cloned())
                .collect();
            (Scope::Page, flow(rng, &words))
        })
        .collect()
}

/// One swap-family case through [`compare`], tallied in `tally`, or in
/// `misread` if given and Vision misread two or more words of the page.
fn table_case(
    rng: &mut Rng,
    tally: &mut Tally,
    misread: Option<&mut Tally>,
    case: usize,
    seed: u64,
) {
    let (p, cells) = table(rng);
    let page = table_vision(rng, &p);
    let set = table_readings(rng, &p, &cells);
    let readings: Vec<Reading> = set
        .iter()
        .enumerate()
        .map(|(i, (scope, text))| reading(&page, &format!("r{i}"), *scope, text))
        .collect();
    let context = || describe(case, seed, &page, &set);
    let compared = compare(&page, &readings, &context);
    let errors = page
        .words
        .iter()
        .zip(&page.truth)
        .filter(|(w, t)| t.as_ref() != Some(*w))
        .count();
    let tally = match misread {
        Some(misread) if errors >= 2 => misread,
        _ => tally,
    };
    tally.add(readings.len(), &compared);
    tally.add_truth(&page, &compared);
}

/// A case's page and readings, for a failure message.
fn describe(case: usize, seed: u64, page: &Page, set: &[(Scope, String)]) -> String {
    let mut s = format!("case {case} (seed {seed:#x})\nvision:");
    for b in &page.blocks {
        s.push_str("\n  |");
        for l in b.clone() {
            let _ = write!(s, " {} /", page.words[page.lines[l].clone()].join(" "));
        }
    }
    for (i, (scope, text)) in set.iter().enumerate() {
        let _ = write!(s, "\nr{i} {scope:?}: {}", text.replace('\n', " "));
    }
    s
}

/// Cases the committed test runs; `CORRECT_DIFF_CASES` overrides it (the
/// full run is at least 200,000).
const DEFAULT_CASES: usize = 4000;

/// The seed when `CORRECT_DIFF_SEED` is not set, and the one used for a seed
/// of 0, on which xorshift stays at 0 and every case would be the same.
const DEFAULT_SEED: u64 = 0x5DEE_CE66_D1CE_4E5B;

/// The fewest cases for which the generator is expected to have reached every
/// kind of case the coverage assertions look for.
const MEANINGFUL_CASES: usize = 2000;

/// Whether `text` is nothing but markers (words made only of `#`).
fn only_markers(text: &str) -> bool {
    let mut words = text.split_whitespace().peekable();
    words.peek().is_some() && words.all(|w| w.bytes().all(|b| b == b'#'))
}

/// Whether `text` has a bare `#` between two words that start and end with
/// a digit: a marker inside a split token (`10 # 00`).
fn marker_in_split(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    words.windows(3).any(|w| {
        w[1] == "#"
            && w[0].ends_with(|c: char| c.is_ascii_digit())
            && w[2].starts_with(|c: char| c.is_ascii_digit())
    })
}

#[test]
fn the_current_code_replaces_a_subset_of_mains_replacements() {
    let cases = std::env::var("CORRECT_DIFF_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_CASES);
    let seed = std::env::var("CORRECT_DIFF_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&s| s != 0)
        .unwrap_or(DEFAULT_SEED);
    let mut rng = Rng(seed);
    let mut tally = Tally::default();
    for case in 0..cases {
        // A tenth of the cases are swap families.
        if rng.chance(10) {
            table_case(&mut rng, &mut tally, None, case, seed);
            continue;
        }
        let p = print(&mut rng);
        let other = print(&mut rng);
        let error_percent = [0, 5, 15][rng.below(3)];
        let page = vision_of(&mut rng, &p, error_percent);
        let set = readings_of(&mut rng, &p, &page, &other);
        let readings: Vec<Reading> = set
            .iter()
            .enumerate()
            .map(|(i, (scope, text))| reading(&page, &format!("r{i}"), *scope, text))
            .collect();
        let context = || describe(case, seed, &page, &set);
        let compared = compare(&page, &readings, &context);
        tally.add(readings.len(), &compared);
        tally.add_truth(&page, &compared);
        tally.wide_sets += usize::from(set.len() >= 6);
        tally.marker_only += set.iter().filter(|(_, t)| only_markers(t)).count();
        tally.marker_in_split += set.iter().filter(|(_, t)| marker_in_split(t)).count();
    }
    eprintln!("differential (seed {seed:#x}): {tally:?}");
    // A word `main` disputes is never kept or replaced here.
    assert_eq!(tally.dispute_to_keep, 0, "{tally:?}");
    assert_eq!(tally.dispute_to_replace, 0, "{tally:?}");
    // The generator reached what the test is about, if there were enough
    // cases for it to.
    if cases >= MEANINGFUL_CASES {
        assert!(tally.reordered > 0 && tally.reordered_same > 0, "{tally:?}");
        assert!(tally.reordered_different > 0, "{tally:?}");
        assert!(
            tally.replaced_by_both > 0 && tally.replace_to_dispute > 0,
            "{tally:?}"
        );
        assert!(tally.keep_to_dispute > 0, "{tally:?}");
        assert!(tally.wide_sets > 0 && tally.marker_only > 0, "{tally:?}");
        assert!(tally.marker_in_split > 0, "{tally:?}");
        // Count slips reached replacements `main` makes, right and wrong.
        assert!(
            tally.replace_to_count > 0 && tally.dispute_to_count > 0,
            "{tally:?}"
        );
        assert!(
            tally.count_stopped_wrong > 0 && tally.count_stopped_right > 0,
            "{tally:?}"
        );
        // Moved texts stopped wrong replacements `main` makes.
        assert!(tally.moved_stopped_wrong > 0, "{tally:?}");
        // The generator's runs of dots, dashes and underscores reached the
        // fill-equal rule, and it removed count disputes.
        assert!(tally.fill_cases > 0 && tally.fill_words > 0, "{tally:?}");
        assert!(
            tally.fill_count_to_keep + tally.fill_count_to_dispute > 0,
            "{tally:?}"
        );
    }
    // Never more wrong replacements than `main`: they are a subset of its.
    assert!(tally.harmful_now <= tally.harmful_main, "{tally:?}");
}

#[test]
fn small_tables_read_in_another_order_never_replace_a_word_wrongly() {
    let cases = std::env::var("CORRECT_DIFF_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_CASES);
    let seed = DEFAULT_SEED ^ 0x5A5A;
    let mut rng = Rng(seed);
    let (mut tally, mut misread) = (Tally::default(), Tally::default());
    for case in 0..cases {
        table_case(&mut rng, &mut tally, Some(&mut misread), case, seed);
    }
    eprintln!("swap families, Vision misread at most one word (seed {seed:#x}): {tally:?}");
    eprintln!("swap families, Vision misread two or more: {misread:?}");
    for t in [&tally, &misread] {
        assert_eq!(t.dispute_to_keep, 0, "{t:?}");
        assert_eq!(t.dispute_to_replace, 0, "{t:?}");
        assert!(t.harmful_now <= t.harmful_main, "{t:?}");
    }
    if cases >= MEANINGFUL_CASES {
        // `main` replaces wrongly here; fixes of Vision's misreads remain.
        assert!(
            tally.harmful_main > 0 && misread.harmful_main > 0,
            "{tally:?}"
        );
        assert!(tally.replaced_by_both > 0, "{tally:?}");
    }
    // A moved text matches a Vision word's text exactly or by a count. With
    // at most one misread word, a swap or rotation always leaves one: no
    // wrong replacement. With two or more, the moved text can be a word
    // Vision misread, which matches nothing (a limit, in the module docs of
    // `correct`).
    assert_eq!(tally.harmful_now, 0, "{tally:?}");
}
