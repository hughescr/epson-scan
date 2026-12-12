use std::time::{Duration, Instant};

use super::MAX_READING;

fn clean(text: &str) -> String {
    super::sanitise(text).unwrap()
}

// ---- what is stripped ------------------------------------------------------

#[test]
fn plain_text_passes_through_line_by_line() {
    assert_eq!(
        clean("Complete Template B-1 to\nsupport the changes"),
        "Complete Template B-1 to\nsupport the changes"
    );
}

#[test]
fn the_listed_html_tags_are_dropped_and_leave_a_separator() {
    assert_eq!(clean("one<br>two"), "one two");
    assert_eq!(clean("one<br/>two<br />three"), "one two three");
    assert_eq!(clean("<p>Hello</p>"), "Hello");
    assert_eq!(clean("<DIV>Hello</Div>"), "Hello");
    assert_eq!(
        clean("before <img src=\"a b.png\" alt=\"x\"> after"),
        "before after"
    );
    assert_eq!(clean("<b>bold</b> <i>it</i> <u>un</u>"), "bold it un");
    assert_eq!(clean("x<sup>2</sup> y<sub>i</sub>"), "x 2 y i");
    assert_eq!(clean("<span class=\"a\">text</span>"), "text");
}

#[test]
fn table_markup_gives_a_space_between_cells_and_a_line_between_rows() {
    assert_eq!(
        clean(
            "<table><thead><tr><th>Name</th><th>Qty</th></tr></thead><tbody><tr><td>Nut</td><td>5</td></tr><tr><td>Bolt</td><td>7</td></tr></tbody></table>"
        ),
        "Name Qty\nNut 5\nBolt 7"
    );
}

#[test]
fn markdown_images_are_dropped_whole() {
    assert_eq!(clean("![logo](http://x/y.png)\nRLN"), "RLN");
    assert_eq!(clean("a ![](data:image/png;base64,AAAA) b"), "a b");
    // Not an image: no `](` or no `)`.
    assert_eq!(clean("wow ![alt text"), "wow ![alt text");
    assert_eq!(clean("![alt](unclosed"), "![alt](unclosed");
}

#[test]
fn code_fence_lines_are_dropped() {
    assert_eq!(clean("```\nline one\nline two\n```"), "line one\nline two");
    assert_eq!(clean("```text\nonly\n```"), "only");
}

#[test]
fn paired_bold_wrappers_lose_their_markers_and_keep_their_text() {
    assert_eq!(clean("**Important** notice"), "Important notice");
    assert_eq!(clean("__Important__ notice"), "Important notice");
    assert_eq!(clean("a **b c** d __e f__ g"), "a b c d e f g");
    assert_eq!(clean("(**note**)"), "(note)");
}

// ---- what is printed text and stays ------------------------------------------

#[test]
fn unknown_angle_bracket_text_is_printed_text() {
    assert_eq!(
        clean("Enter your <account number> here"),
        "Enter your <account number> here"
    );
    assert_eq!(
        clean("<jo@example.com> <https://x.y/z>"),
        "<jo@example.com> <https://x.y/z>"
    );
    assert_eq!(clean("<!-- note -->text"), "<!-- note -->text");
    assert_eq!(
        clean("<br-like> <pre> <tablet>"),
        "<br-like> <pre> <tablet>"
    );
    assert_eq!(clean("a < b > c"), "a < b > c");
    assert_eq!(clean("x<5 and y>3"), "x<5 and y>3");
    assert_eq!(clean("unclosed <b and more"), "unclosed <b and more");
}

#[test]
fn leading_hashes_dashes_stars_and_pluses_are_printed_text() {
    assert_eq!(clean("# 1234"), "# 1234");
    assert_eq!(
        clean("# Title\n## Sub\nItem # 5\n#hashtag"),
        "# Title\n## Sub\nItem # 5\n#hashtag"
    );
    assert_eq!(
        clean("- dash\n* star\n+ plus\n1. one"),
        "- dash\n* star\n+ plus\n1. one"
    );
}

#[test]
fn underscores_and_single_stars_are_printed_text() {
    assert_eq!(clean("_ABC_"), "_ABC_");
    assert_eq!(clean("__"), "__");
    assert_eq!(clean("Name: ________"), "Name: ________");
    assert_eq!(clean("an *emphasised* word"), "an *emphasised* word");
    assert_eq!(clean("***both*** here"), "***both*** here");
    assert_eq!(clean("Note* the star"), "Note* the star");
    assert_eq!(clean("5 * 3 = 15"), "5 * 3 = 15");
    assert_eq!(clean("**\ntext"), "**\ntext");
}

#[test]
fn a_masked_number_is_not_a_bold_span() {
    // `***-**-1234` opens nothing: its runs are three stars and two stars
    // between hyphens, and the later `***` has no two-star partner.
    let line = "SSN ***-**-1234 and card ***";
    assert_eq!(clean(line), line);
    let line = "***-**-1234\nsecond ***-**-5678 ***";
    assert_eq!(clean(line), line);
}

#[test]
fn whitespace_is_collapsed_and_blank_lines_dropped() {
    assert_eq!(clean("  a \t b\u{a0}c  \n\n\n   \n d  e\n"), "a b c\nd e");
    assert_eq!(clean(""), "");
    assert_eq!(clean(" \n\t\n"), "");
    assert_eq!(clean("<br>\ntext\n<hr>"), "text\n<hr>");
}

// ---- idempotence ------------------------------------------------------------

#[test]
fn sanitising_twice_changes_nothing() {
    for text in [
        "**Heading**\n* item <br> two\n![x](y)\n  spaced   out ",
        "plain text",
        "- dash\n1. one",
        "**a **b** c**",
        "<<br>br>",
        "<b><b>x</b></b>",
        "![![x](y)](z)",
        "**a**b**c**",
        "__a **b** c__",
        "SSN ***-**-1234 and **bold** ***",
    ] {
        let once = clean(text);
        assert_eq!(clean(&once), once, "{text:?}");
    }
}

/// A small deterministic generator, so the fuzz run is the same every time.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from((self.0 >> 33) % n as u64).unwrap()
    }
}

#[test]
fn fuzzing_never_finds_an_input_that_is_not_a_fixed_point_of_its_own_output() {
    const PIECES: &[&str] = &[
        "<", ">", "</", "/>", "<br>", "<b>", "</b>", "<tr>", "</tr>", "<td>", "<p ", "x=\"y\"",
        "![", "](", ")", "**", "__", "*", "_", "***", "#", "- ", "```", "\n", " ", "\u{a0}", "a",
        "b c", "1234", "-", "!", "[", "(", "<img ", "<!--", "-->", "é",
    ];
    let mut rng = Lcg(0x5eed);
    for _ in 0..5000 {
        let len = 1 + rng.next(40);
        let text: String = (0..len).map(|_| PIECES[rng.next(PIECES.len())]).collect();
        // The cap on passes may refuse a deeply nested input; one that is
        // accepted must be a fixed point.
        if let Ok(once) = super::sanitise(&text) {
            assert_eq!(super::sanitise(&once), Ok(once.clone()), "{text:?}");
        }
    }
}

// ---- size and time -----------------------------------------------------------

#[test]
fn a_reading_over_one_mebibyte_is_refused_not_scanned() {
    let at_limit = "a ".repeat(MAX_READING / 2);
    assert!(super::sanitise(&at_limit).is_ok());
    let over = "a".repeat(MAX_READING + 1);
    assert_eq!(
        super::sanitise(&over),
        Err(super::SanitiseError::TooLarge {
            len: MAX_READING + 1,
            limit: MAX_READING
        })
    );
}

#[test]
fn the_worst_inputs_for_a_scan_per_marker_take_linear_time() {
    // Each of these made the old scans quadratic: a marker that looks for a
    // partner to the end of the text, a million times over.
    let size = MAX_READING / 2;
    let inputs = [
        "![".repeat(size),
        "<".repeat(size),
        "<b ".repeat(size / 3),
        "**a ".repeat(size / 4),
        "__a ".repeat(size / 4),
        "](".repeat(size),
        "![a](".repeat(size / 5),
    ];
    for input in inputs {
        let started = Instant::now();
        let _ = super::sanitise(&input);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?} took {:?}",
            &input[..8],
            started.elapsed()
        );
    }
}
