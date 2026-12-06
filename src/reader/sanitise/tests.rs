use super::sanitise;

#[test]
fn plain_text_passes_through_line_by_line() {
    assert_eq!(
        sanitise("Complete Template B-1 to\nsupport the changes"),
        "Complete Template B-1 to\nsupport the changes"
    );
}

#[test]
fn html_tags_are_dropped_and_leave_a_separator() {
    assert_eq!(sanitise("one<br>two"), "one two");
    assert_eq!(sanitise("one<br/>two<br />three"), "one two three");
    assert_eq!(
        sanitise("<table><tr><td>Name</td><td>Qty</td></tr></table>"),
        "Name Qty"
    );
    assert_eq!(sanitise("<p>Hello</p>"), "Hello");
    assert_eq!(sanitise("<!-- note -->text"), "text");
    assert_eq!(
        sanitise("before <img src=\"a b.png\" alt=\"x\"> after"),
        "before after"
    );
}

#[test]
fn angle_brackets_that_are_not_tags_survive() {
    assert_eq!(sanitise("a < b > c"), "a < b > c");
    assert_eq!(sanitise("x<5 and y>3"), "x<5 and y>3");
    assert_eq!(
        sanitise("mail <jo@example.com> now"),
        "mail <jo@example.com> now"
    );
    assert_eq!(
        sanitise("see <https://example.com/a>"),
        "see <https://example.com/a>"
    );
    assert_eq!(sanitise("unclosed <b and more"), "unclosed <b and more");
}

#[test]
fn markdown_images_are_dropped_whole() {
    assert_eq!(sanitise("![logo](http://x/y.png)\nRLN"), "RLN");
    assert_eq!(sanitise("a ![](data:image/png;base64,AAAA) b"), "a b");
}

#[test]
fn heading_markers_are_removed_at_line_starts_only() {
    assert_eq!(
        sanitise("# Title\n## Sub heading\n###### Six"),
        "Title\nSub heading\nSix"
    );
    assert_eq!(sanitise("Item # 5"), "Item # 5");
    assert_eq!(sanitise("#hashtag"), "#hashtag");
}

#[test]
fn emphasis_markers_are_removed_around_text() {
    assert_eq!(sanitise("**Important** notice"), "Important notice");
    assert_eq!(sanitise("__Important__ notice"), "Important notice");
    assert_eq!(sanitise("an *emphasised* word"), "an emphasised word");
    assert_eq!(sanitise("***both*** here"), "both here");
}

#[test]
fn asterisks_that_are_printed_text_survive() {
    assert_eq!(sanitise("Note* the star"), "Note* the star");
    assert_eq!(sanitise("5 * 3 = 15"), "5 * 3 = 15");
    assert_eq!(sanitise("Name: ________"), "Name: ________");
}

#[test]
fn star_and_plus_bullets_are_removed_but_dash_bullets_are_left() {
    assert_eq!(
        sanitise("* first\n+ second\n- third"),
        "first\nsecond\n- third"
    );
    // The sanitiser cannot know whether Vision saw a printed dash, so the
    // dash stays and the aligner copes with it.
    assert_eq!(sanitise("- one dash"), "- one dash");
    assert_eq!(sanitise("1. numbered stays"), "1. numbered stays");
}

#[test]
fn code_fences_are_dropped() {
    assert_eq!(
        sanitise("```\nline one\nline two\n```"),
        "line one\nline two"
    );
    assert_eq!(sanitise("```text\nonly\n```"), "only");
}

#[test]
fn whitespace_is_collapsed_and_blank_lines_dropped() {
    assert_eq!(
        sanitise("  a \t b\u{a0}c  \n\n\n   \n d  e\n"),
        "a b c\nd e"
    );
    assert_eq!(sanitise(""), "");
    assert_eq!(sanitise(" \n\t\n"), "");
}

#[test]
fn a_line_that_is_only_markup_vanishes() {
    assert_eq!(sanitise("<br>\ntext\n<hr>"), "text");
    assert_eq!(sanitise("**\ntext"), "text");
}

#[test]
fn sanitising_twice_changes_nothing() {
    for text in [
        "# **Heading**\n* item <br> two\n![x](y)\n  spaced   out ",
        "plain text",
        "- dash\n1. one",
    ] {
        let once = sanitise(text);
        assert_eq!(sanitise(&once), once, "{text:?}");
    }
}
