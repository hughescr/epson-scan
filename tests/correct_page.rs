//! The correction core on Vision-shaped text: the body of a synthetic test
//! letter, where Vision reads "B-l" for "B-1". Two hand-corrected readings with
//! different line breaks (one of the whole fixture, one of a band in the
//! middle) must produce exactly one replacement and no disputes.

use scand::correct::{Decision, Params, Reading, correct};

const VISION: &str = include_str!("fixtures/correct/b1-vision.txt");
const WHOLE: &str = include_str!("fixtures/correct/b1-whole.txt");
const BAND: &str = include_str!("fixtures/correct/b1-band.txt");

/// Vision's words in line order, and the word index where each line starts.
fn vision_words() -> (Vec<&'static str>, Vec<usize>) {
    let mut words = Vec::new();
    let mut line_starts = Vec::new();
    for line in VISION.lines() {
        line_starts.push(words.len());
        words.extend(line.split_whitespace());
    }
    line_starts.push(words.len());
    (words, line_starts)
}

/// The band image covers Vision lines 5 through 11, so the caller passes the
/// words on those lines as the band's span.
fn band_span(line_starts: &[usize]) -> std::ops::Range<usize> {
    line_starts[5]..line_starts[12]
}

#[test]
fn correct_letter_page_two_hand_corrected_readings_give_one_replacement() {
    let (vision, starts) = vision_words();
    let readings = [
        Reading::new("whole page", WHOLE, 0..vision.len()),
        Reading::new("band", BAND, band_span(&starts)),
    ];
    let outcome = correct(&vision, &readings, &Params::default()).unwrap();

    let replaced: Vec<_> = outcome
        .decisions
        .iter()
        .enumerate()
        .filter(|(_, d)| !matches!(d, Decision::Keep))
        .collect();
    let b1 = vision.iter().position(|w| *w == "B-l").unwrap();
    assert_eq!(
        replaced,
        [(
            b1,
            &Decision::Replace {
                text: "B-1".into(),
                readings: vec![0, 1]
            }
        )]
    );
    assert!(
        !outcome
            .decisions
            .iter()
            .any(|d| matches!(d, Decision::Dispute { .. }))
    );
    assert!(outcome.insertions.is_empty(), "{:?}", outcome.insertions);
    assert!(outcome.discarded.is_empty(), "{:?}", outcome.discarded);
    assert!(outcome.regroups.is_empty(), "{:?}", outcome.regroups);

    // Votes: the band's words get two votes, the rest one.
    let span = band_span(&starts);
    for (i, _) in vision.iter().enumerate() {
        let expected = if span.contains(&i) { 2 } else { 1 };
        assert_eq!(outcome.votes_for(i).len(), expected, "word {i}");
    }
}

#[test]
fn correct_letter_page_a_band_that_still_says_k_l_turns_the_fix_into_a_dispute() {
    // Negative control: if one reading keeps Vision's error, the fix is not
    // settled by agreement, and the other words stay kept.
    let (vision, starts) = vision_words();
    let stubborn = BAND.replace("B-1", "B-l");
    let readings = [
        Reading::new("whole page", WHOLE, 0..vision.len()),
        Reading::new("band", &stubborn, band_span(&starts)),
    ];
    let outcome = correct(&vision, &readings, &Params::default()).unwrap();
    let b1 = vision.iter().position(|w| *w == "B-l").unwrap();
    for (i, d) in outcome.decisions.iter().enumerate() {
        if i == b1 {
            assert!(matches!(d, Decision::Dispute { .. }), "{d:?}");
        } else {
            assert_eq!(*d, Decision::Keep, "word {i}");
        }
    }
}

#[test]
fn correct_letter_page_the_band_alone_disputes_and_whole_page_alone_disputes() {
    let (vision, starts) = vision_words();
    let b1 = vision.iter().position(|w| *w == "B-l").unwrap();
    for reading in [
        Reading::new("whole page", WHOLE, 0..vision.len()),
        Reading::new("band", BAND, band_span(&starts)),
    ] {
        let outcome = correct(&vision, &[reading], &Params::default()).unwrap();
        assert!(matches!(outcome.decisions[b1], Decision::Dispute { .. }));
        assert_eq!(
            outcome
                .decisions
                .iter()
                .filter(|d| **d != Decision::Keep)
                .count(),
            1
        );
    }
}
