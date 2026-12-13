use super::{
    MIN_CHARS, Placed, cut_words, has_name, is_placeholder, on_page, place, short_form, shorten,
};

#[test]
fn what_the_model_wrote_for_no_source_is_a_placeholder() {
    // Each of these was an answer of Apple's model for a made-up page that
    // names no source, or of the same form.
    for answer in [
        "&lt;Company Name&gt;",
        "<Company Name>",
        "[Employer Name]",
        "[organisation name]",
        "{sender}",
        "Sender: &lt;sender name&gt;",
        "{source}",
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
    for source in [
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
        assert!(!is_placeholder(source), "{source:?}");
        assert!(has_name(source), "{source:?}");
    }
}

#[test]
fn a_source_must_be_on_the_page_word_for_word() {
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
    assert!(!on_page("of the", page));
}

#[test]
fn a_source_is_compared_without_ligatures_accents_case_or_line_end_hyphens() {
    // OCR ligatures and fullwidth letters are their plain letters.
    assert!(on_page(
        "Office Depot",
        "\u{fb03}ce Depot receipt O\u{fb03}ce"
    ));
    assert!(on_page(
        "ACME",
        "\u{ff21}\u{ff23}\u{ff2d}\u{ff25} Corporation"
    ));
    // Accents either way.
    assert!(on_page("Cafe Roma", "Caf\u{e9} Roma, Via Appia 4"));
    assert!(on_page("Caf\u{e9} Roma", "CAFE ROMA receipt"));
    assert!(on_page("Muller Werkzeug", "Mu\u{308}ller Werkzeug GmbH"));
    // `&` and `and` are one word.
    assert!(on_page("Hollis and Crane", "Hollis & Crane Furniture"));
    assert!(on_page("Hollis & Crane", "Hollis and Crane Furniture"));
    // A name split by a hyphen at a line end, and a real hyphen kept.
    let page = "Northgate Fed-\neral Savings\nCoca-Cola Bottling";
    assert!(on_page("Northgate Federal Savings", page));
    assert!(on_page("Coca-Cola Bottling", page));
    assert!(on_page("Northgate Fed", page));
    // Still: a word the page does not have is made up.
    assert!(!on_page("Northgate Federal Bank", page));
    assert!(!on_page("Cafe Napoli", "Caf\u{e9} Roma"));
    assert!(!on_page("Bank", "Bankers Trust"));
}

#[test]
fn a_source_in_a_script_without_spaces_need_only_be_in_the_text() {
    // Japanese and Chinese: the name is part of a longer run.
    let page = "\u{6771}\u{4eac}\u{96fb}\u{529b}\u{682a}\u{5f0f}\u{4f1a}\u{793e}\u{304b}\u{3089}\
                \u{306e}\u{304a}\u{77e5}\u{3089}\u{305b}";
    assert!(on_page("\u{6771}\u{4eac}\u{96fb}\u{529b}", page));
    assert!(on_page(
        "\u{6771}\u{4eac}\u{96fb}\u{529b}\u{682a}\u{5f0f}\u{4f1a}\u{793e}",
        page
    ));
    // OCR may put spaces between the characters.
    assert!(on_page(
        "\u{6771}\u{4eac}\u{96fb}\u{529b}",
        "\u{6771} \u{4eac} \u{96fb} \u{529b} \u{304b}\u{3089}"
    ));
    // Thai.
    assert!(on_page(
        "\u{e01}\u{e32}\u{e23}\u{e44}\u{e1f}\u{e1f}\u{e49}\u{e32}",
        "\u{e01}\u{e32}\u{e23}\u{e44}\u{e1f}\u{e1f}\u{e49}\u{e32}\u{e19}\u{e04}\u{e23}\u{e2b}\u{e25}\u{e27}\u{e07}"
    ));
    // A name that is not in the text is still made up.
    assert!(!on_page("\u{5927}\u{962a}\u{30ac}\u{30b9}", page));
    // A Latin word gets no such allowance, even beside such a name.
    assert!(!on_page(
        "\u{6771}\u{4eac} Bank",
        "\u{6771}\u{4eac}\u{96fb}\u{529b} Bankers"
    ));
}

#[test]
fn a_source_that_fits_is_kept_whole() {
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

#[test]
fn a_short_form_drops_legal_forms_only() {
    for (source, short) in [
        (
            "Brightline Staffing Partners LLC",
            "Brightline Staffing Partners",
        ),
        ("Northfield Pattern Works, Inc.", "Northfield Pattern Works"),
        (
            "Willamette Valley Orthopedic Associates, P.C.",
            "Willamette Valley Orthopedic Associates",
        ),
        ("Ashby, Kerrigan & Doyle LLP", "Ashby, Kerrigan & Doyle"),
        ("Brandt Werkzeug GmbH", "Brandt Werkzeug"),
        ("Ridgeback Fabrication Ltd.", "Ridgeback Fabrication"),
        (
            "Fernhollow Orchards Partners LP",
            "Fernhollow Orchards Partners",
        ),
        ("Harbor Bank, N.A.", "Harbor Bank"),
        ("Smith & Co. Holdings Pty Ltd", "Smith & Co. Holdings"),
    ] {
        assert_eq!(short_form(source).as_deref(), Some(short), "{source}");
    }
    // No legal form, or nothing that names anyone without it: none. A
    // department, a subdivision or a word such as `Company` stays.
    for source in [
        "Department of Labor and Industries",
        "Texas Department of Motor Vehicles",
        "Superior Court of California, County of Sonoma",
        "Granite Shield Mutual Insurance Company",
        "Federal Deposit Insurance Corporation",
        "Bank Inc",
        "LLC",
        "Inc. Magazine Subscriptions",
    ] {
        assert_eq!(short_form(source), None, "{source}");
    }
}

#[test]
fn the_source_is_placed_beside_the_final_title_or_left_out() {
    let source = "Brightline Staffing Partners LLC";
    assert_eq!(source.chars().count(), 32);
    // 10 + 3 + 32 = 45: whole.
    assert_eq!(
        place(source, "Offer 2025", 45),
        (Some(source.to_owned()), Placed::Whole)
    );
    // 11 + 3 + 32 = 46, 11 + 3 + 28 = 42: its short form.
    assert_eq!(
        place(source, "Job Offer 2", 45),
        (
            Some("Brightline Staffing Partners".to_owned()),
            Placed::ShortForm(32, 28)
        )
    );
    // 15 + 3 + 28 = 46: left out; the title is never cut for a source.
    assert_eq!(
        place(source, "Offer of Employ", 45),
        (None, Placed::LeftOut(32))
    );
    assert_eq!(
        place("Department of Labor and Industries", "Claim Decision", 45),
        (None, Placed::LeftOut(34))
    );
    // Characters, not bytes.
    assert_eq!(
        place(
            "\u{6771}\u{4eac}\u{96fb}\u{529b}",
            "\u{8acb}\u{6c42}\u{66f8}",
            10
        ),
        (
            Some("\u{6771}\u{4eac}\u{96fb}\u{529b}".to_owned()),
            Placed::Whole
        )
    );
}
