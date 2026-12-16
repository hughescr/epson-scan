//! A substitution beside an insertion: a reader that splits a printed word
//! in two can slip a count across the split (`$1,000` read as `$1, 0000`),
//! and the alignment pairs one piece with Vision's word and leaves the other
//! as an insertion. Such a vote disputes but never supports a replacement.
//! Every case goes through the pipeline's real decision function and is
//! checked against the frozen reference (called `main` in the comments).

use super::differential::Fate;
use super::moved::{applied, fates};
use super::*;
use crate::pipeline::{Applied, decide_word};

#[test]
fn a_count_slip_across_a_split_word_does_not_replace() {
    // Both readers read `$1,000` as `$1, 0000`: `0000` is paired with
    // Vision's word, `$1,` is an insertion before it. `main` replaces
    // `$1,000` with `0000`.
    let (page, c) = fates(
        "Total $1,000 due",
        &["Total $1, 0000 due", "Total $1, 0000 due"],
    );
    assert_eq!(c.reference[1], Fate::Replace("0000".into()));
    let votes = c.outcome.votes_for(1);
    assert!(
        votes.iter().all(|v| v.beside_insertion && !v.moved),
        "{votes:?}"
    );
    assert_eq!(c.outcome.insertions.len(), 2);
    assert_eq!(c.current[1], Fate::Dispute);
    assert_eq!(applied(&page, &c, 1), Applied::Dispute);
    // The readers' text is still a candidate.
    let Decision::Dispute { candidates } = &c.outcome.decisions[1] else {
        panic!("{:?}", c.outcome.decisions[1]);
    };
    assert_eq!(candidates[1].text.as_deref(), Some("0000"));
    assert_eq!(c.current[0], Fate::Keep);
    assert_eq!(c.current[2], Fate::Keep);
}

#[test]
fn two_exact_readers_still_replace_beside_a_third_that_split_the_word() {
    // Vision misread `$7,000` as `$1,000`; two readers read it right, a
    // third splits it and slips a count.
    let vision = "Total $1,000 due";
    let (page, c) = fates(
        vision,
        &["Total $7,000 due", "Total $7,000 due", "Total $7, 0000 due"],
    );
    assert_eq!(c.reference[1], Fate::Replace("$7,000".into()));
    assert_eq!(c.current[1], c.reference[1]);
    assert_eq!(applied(&page, &c, 1), Applied::Replace("$7,000".into()));
    // Only the third reader's vote is beside its insertion.
    let beside: Vec<usize> = c
        .outcome
        .votes_for(1)
        .iter()
        .filter(|v| v.beside_insertion)
        .map(|v| v.reading)
        .collect();
    assert_eq!(beside, [2]);
}

#[test]
fn a_split_third_reading_beside_two_agreeing_readers_is_no_stronger_than_main() {
    // Two readers read `1244`, a third `12444 1284`: whichever piece the
    // alignment pairs with Vision's `1234`, the third reader's vote is
    // beside its insertion, and the two agreeing readers decide as in
    // `main`, unless a count difference among the texts makes it a count
    // dispute.
    let (page, c) = fates("1234 END", &["1244 END", "1244 END", "12444 1284 END"]);
    let third = c
        .outcome
        .votes_for(0)
        .iter()
        .find(|v| v.reading == 2)
        .expect("the third reader votes");
    assert!(
        matches!(third.vote, Vote::Different(_)) && third.beside_insertion,
        "{third:?}"
    );
    assert_eq!(c.outcome.insertions.len(), 1);
    match &c.current[0] {
        Fate::CountDispute => {
            assert!(matches!(&third.vote, Vote::Different(t) if t == "12444"));
        }
        fate => {
            assert!(matches!(&third.vote, Vote::Different(t) if t == "1284"));
            assert_eq!(fate, &c.reference[0]);
            assert_eq!(fate, &Fate::Replace("1244".into()));
            assert_eq!(applied(&page, &c, 0), Applied::Replace("1244".into()));
        }
    }
    assert_eq!(c.current[1], Fate::Keep);
}

#[test]
fn an_ordinary_fix_with_a_missed_vision_word_elsewhere_still_replaces() {
    // Vision missed `the` (both readers have it, an insertion two words
    // from the fix) and misread `Total`.
    let (page, c) = fates(
        "Totl due on May 5",
        &["Total due on the May 5", "Total due on the May 5"],
    );
    assert_eq!(c.outcome.insertions.len(), 2);
    assert!(c.outcome.votes_for(0).iter().all(|v| !v.beside_insertion));
    assert_eq!(c.reference[0], Fate::Replace("Total".into()));
    assert_eq!(c.current[0], Fate::Replace("Total".into()));
    assert_eq!(applied(&page, &c, 0), Applied::Replace("Total".into()));
}

#[test]
fn a_supporter_beside_an_insertion_handed_to_decide_word_stops_a_replacement() {
    let replace = Decision::Replace {
        text: "0000".into(),
        readings: vec![0, 1],
    };
    let vote = |reading, beside_insertion| WordVote {
        reading,
        vote: Vote::Different("0000".into()),
        class: Class::InOrder,
        moved: false,
        beside_insertion,
    };
    assert_eq!(
        decide_word("$1,000", &replace, &[vote(0, true), vote(1, false)]),
        Applied::Dispute
    );
    assert_eq!(
        decide_word("$1,000", &replace, &[vote(0, false), vote(1, false)]),
        Applied::Replace("0000".into())
    );
    // Two supporters with neither flag are enough.
    let replace = Decision::Replace {
        text: "0000".into(),
        readings: vec![0, 1, 2],
    };
    assert_eq!(
        decide_word(
            "$1,000",
            &replace,
            &[vote(0, false), vote(1, true), vote(2, false)]
        ),
        Applied::Replace("0000".into())
    );
}
