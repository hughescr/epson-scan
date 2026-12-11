use super::{MIN_CHARS, cut_words, has_name, is_placeholder, on_page, shorten};

#[test]
fn what_the_model_wrote_for_no_sender_is_a_placeholder() {
    // Each of these was an answer of Apple's model for a made-up page that
    // names no sender, or of the same form.
    for answer in [
        "&lt;Company Name&gt;",
        "<Company Name>",
        "[Employer Name]",
        "[organisation name]",
        "{sender}",
        "Sender: &lt;sender name&gt;",
        "Source: Patient Information Leaflet",
        "Not specified",
        "Unknown",
        "N/A",
        "n.a.",
        "None",
        "-",
        "VISA CREDIT ************####",
        "Employer",
        "Clinic",
        "Manufacturer",
        "Customer Care Department",
        "Care team",
        "The family",
        "Customer copy",
        "Guest",
    ] {
        assert!(is_placeholder(answer), "{answer:?}");
    }
}

#[test]
fn a_name_is_no_placeholder() {
    for sender in [
        "Northgate Federal Savings",
        "Internal Revenue Service",
        "CLEARWATER ELECTRIC & GAS",
        "Texas Department of Motor Vehicles",
        "City of Brookhaven Public Utilities",
        "Aunt Beatrix",
        "7-Eleven",
        "Brandt Werkzeug GmbH",
        "Superior Court of Westfield County",
    ] {
        assert!(!is_placeholder(sender), "{sender:?}");
        assert!(has_name(sender), "{sender:?}");
    }
}

#[test]
fn a_sender_must_be_on_the_page_word_for_word() {
    let page = "NORTHWIND INSTRUMENTS CORPORATION\n500 Technology Parkway\nDear customer, \
                Hollis & Crane Furniture thanks you.";
    assert!(on_page("Northwind Instruments Corporation", page));
    assert!(on_page("Hollis & Crane Furniture", page));
    assert!(on_page("northwind", page));
    // A made-up or reworded name.
    assert!(!on_page("Home Depot", page));
    assert!(!on_page("Northwind Instruments Corp", page));
    assert!(!on_page("Northwind Instruments Inc", page));
    // Nothing to look for.
    assert!(!on_page("&", page));
}

#[test]
fn a_sender_that_fits_is_kept_whole() {
    assert_eq!(shorten("Acme Bank", 9).as_deref(), Some("Acme Bank"));
    // Even a short one: the minimum is for what shortening leaves.
    assert_eq!(shorten("IRS", 20).as_deref(), Some("IRS"));
}

#[test]
fn the_subdivision_after_a_comma_goes_first() {
    assert_eq!(
        shorten(
            "State Department of Labor, Unemployment Insurance Division",
            30
        )
        .as_deref(),
        Some("State Department of Labor")
    );
}

#[test]
fn a_trailing_legal_form_or_department_goes_while_a_name_remains() {
    assert_eq!(
        shorten("Brightline Staffing Partners LLC", 30).as_deref(),
        Some("Brightline Staffing Partners")
    );
    assert_eq!(
        shorten(
            "Whispering Pines at Cedar Hollow Homeowners Association, Inc.",
            56
        )
        .as_deref(),
        Some("Whispering Pines at Cedar Hollow Homeowners Association")
    );
    assert_eq!(
        shorten("Brightline Staffing Accounts Payable Department", 25).as_deref(),
        Some("Brightline Staffing")
    );
}

#[test]
fn then_the_leading_words_are_kept() {
    assert_eq!(
        shorten(
            "Pinnacle Crest Property and Casualty Insurance Company of North America",
            20
        )
        .as_deref(),
        Some("Pinnacle Crest")
    );
    // No connecting word is left at the end.
    assert_eq!(
        shorten(
            "Municipal Employees Retirement Fund of the City and County of Harborview",
            40
        )
        .as_deref(),
        Some("Municipal Employees Retirement Fund")
    );
}

#[test]
fn one_word_cut_from_a_longer_name_is_a_fragment() {
    assert_eq!(shorten("Mountain Science Camp", 15), None);
    assert_eq!(
        shorten(
            "Municipal Employees Retirement Fund of the City and County of Harborview",
            10
        ),
        None
    );
    assert_eq!(
        shorten("Pinnacle Crest Property and Casualty Insurance Company", 10),
        None
    );
    // A name that is one word without its legal form is whole, not cut.
    assert_eq!(
        shorten("Brightwater LLC", 12).as_deref(),
        Some("Brightwater")
    );
}

#[test]
fn too_little_or_a_generic_remnant_is_dropped() {
    // Below the minimum.
    assert!(MIN_CHARS > "St.".len());
    assert_eq!(shorten("St. Brendan Regional Medical Center", 4), None);
    // Only generic words left.
    assert_eq!(
        shorten("Department of Motor Vehicles, Driver Services", 12),
        None
    );
    assert_eq!(shorten("Bank of the Lakes Region", 7), None);
    // Nothing fits at all.
    assert_eq!(shorten("Northgate Federal Savings", 0), None);
    assert_eq!(shorten("Northgate Federal Savings", 5), None);
}

#[test]
fn a_cut_keeps_whole_words_without_a_dangling_word() {
    assert_eq!(cut_words("one two three four", 13), "one two three");
    assert_eq!(cut_words("Notice of Change of Address", 13), "Notice");
    assert_eq!(
        cut_words("Notice of Change of Address", 16),
        "Notice of Change"
    );
    assert_eq!(cut_words("Report, Annual", 8), "Report");
    assert_eq!(cut_words("Supercalifragilistic", 5), "");
}
