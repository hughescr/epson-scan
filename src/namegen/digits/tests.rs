//! The digit-run rule: each joiner, each thing that ends a run, and the
//! boundary at five digits.

use super::*;

#[test]
fn every_kind_of_space_hyphen_dash_and_dot_joins_a_run() {
    for joiner in [
        " ",
        "\t",
        "\u{a0}",
        "\u{202f}",
        "\u{2009}",
        "\u{2007}",
        "\u{2002}",
        "\u{3000}",
        "-",
        "\u{2010}",
        "\u{2011}",
        "\u{2012}",
        "\u{2013}",
        "\u{2014}",
        "\u{2015}",
        "\u{2212}",
        "\u{fe63}",
        "\u{ff0d}",
        ".",
        "\u{b7}",
        "\u{2024}",
        "\u{ff0e}",
        " - ",
        "\u{a0}.\u{a0}",
    ] {
        let text = format!("No 12{joiner}345 here");
        assert!(has_run(&text), "{joiner:?} did not join");
        assert_eq!(mask(&text), format!("No ##{joiner}### here"), "{joiner:?}");
    }
}

#[test]
fn a_slash_a_line_break_or_any_other_character_ends_a_run() {
    for breaker in [
        "/", "\n", "\r", "\r\n", "\u{2028}", "\u{2029}", "\u{85}", "\u{b}", "\u{c}", ",", "x", "_",
        ":", "\u{200b}", "\u{ff0f}",
    ] {
        let text = format!("No 12{breaker}345 here");
        assert!(!has_run(&text), "{breaker:?} joined");
        assert_eq!(mask(&text), text, "{breaker:?}");
    }
}

#[test]
fn five_digits_make_a_run_and_four_do_not() {
    assert!(has_run("12345"));
    assert!(!has_run("1234"));
    assert!(has_run("1 2 3 4 5"));
    assert!(!has_run("1 2 3 4"));
    // Joiners at the edges are not part of the run.
    assert_eq!(mask("-12345-"), "-#####-");
    assert_eq!(mask(". 1234 5 ."), ". #### # .");
    // A joiner with no digit after it ends the run.
    assert!(!has_run("1234- x5"));
    // Two short runs apart, one long run.
    assert_eq!(mask("12 ab 345"), "12 ab 345");
    assert_eq!(mask("Account 1234-5678"), "Account ####-####");
}

#[test]
fn digits_of_every_script_count() {
    // Arabic-Indic, Devanagari, fullwidth.
    for digits in [
        "\u{661}\u{662}\u{663}\u{664}\u{665}",
        "\u{967}\u{968}\u{969}\u{96a}\u{96b}",
        "\u{ff11}\u{ff12}\u{ff13}\u{ff14}\u{ff15}",
        "12\u{663}45",
    ] {
        assert!(has_run(digits), "{digits:?}");
        assert_eq!(mask(digits), "#####", "{digits:?}");
    }
}
