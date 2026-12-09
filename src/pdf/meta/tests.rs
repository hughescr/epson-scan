//! The document's metadata: what the information dictionary, the XMP packet,
//! the catalog and the trailer say, read back with an independent reader
//! (`lopdf`), and that the information dictionary and the XMP agree.

use chrono::{DateTime, FixedOffset, TimeZone};
use lopdf::{Document, Object};

use super::{CREATOR, KEYWORDS, Metadata, UNTITLED, document_id, escape_xml, hex, producer};
use crate::pdf::{Page, PdfWriter};

const JPEG: &[u8] = include_bytes!("../../../tests/fixtures/tiny-baseline.jpg");

fn at(
    offset_seconds: i32,
    y: i32,
    mo: u32,
    d: u32,
    h: u32,
    mi: u32,
    s: u32,
) -> DateTime<FixedOffset> {
    FixedOffset::east_opt(offset_seconds)
        .unwrap()
        .with_ymd_and_hms(y, mo, d, h, mi, s)
        .unwrap()
}

fn scan_time() -> DateTime<FixedOffset> {
    at(-8 * 3600, 2026, 12, 6, 14, 30, 12)
}

/// A one-page document carrying `metadata`.
fn pdf_with(metadata: Metadata) -> Vec<u8> {
    let mut writer = PdfWriter::new(Vec::new()).unwrap().with_metadata(metadata);
    writer
        .add_page(&Page {
            jpeg: JPEG,
            dpi: 72.0,
            lines: &[],
        })
        .unwrap();
    writer.finish().unwrap()
}

/// A PDF text string (literal or hexadecimal, `PDFDocEncoding` or UTF-16BE
/// with a byte order mark) as text.
fn text_of(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest
            .chunks(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16(&units).unwrap()
    } else {
        // These tests' PDFDocEncoding strings are ASCII.
        String::from_utf8(bytes.to_vec()).unwrap()
    }
}

/// The information dictionary's entries as (key, text).
fn info(pdf: &[u8]) -> Vec<(String, String)> {
    let doc = Document::load_mem(pdf).unwrap();
    let id = doc.trailer.get(b"Info").unwrap().as_reference().unwrap();
    let dict = doc.get_dictionary(id).unwrap();
    let mut entries: Vec<(String, String)> = dict
        .iter()
        .map(|(k, v)| {
            (
                String::from_utf8(k.clone()).unwrap(),
                text_of(v.as_str().unwrap()),
            )
        })
        .collect();
    entries.sort();
    entries
}

fn info_value(pdf: &[u8], key: &str) -> Option<String> {
    info(pdf)
        .into_iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
}

/// The XMP packet and its stream dictionary's `/Filter`, if any.
fn xmp_of(pdf: &[u8]) -> (String, bool) {
    let doc = Document::load_mem(pdf).unwrap();
    let catalog = doc.catalog().unwrap();
    let id = catalog.get(b"Metadata").unwrap().as_reference().unwrap();
    let stream = doc.get_object(id).unwrap().as_stream().unwrap();
    assert_eq!(
        stream.dict.get(b"Type").unwrap().as_name().unwrap(),
        b"Metadata"
    );
    assert_eq!(
        stream.dict.get(b"Subtype").unwrap().as_name().unwrap(),
        b"XML"
    );
    (
        String::from_utf8(stream.content.clone()).unwrap(),
        stream.dict.has(b"Filter"),
    )
}

/// The text between `<tag ...>` and `</tag>` in `xml`.
fn element(xml: &str, tag: &str) -> Option<String> {
    let open = xml.find(&format!("<{tag}"))?;
    let start = open + xml[open..].find('>')? + 1;
    let end = start + xml[start..].find(&format!("</{tag}>"))?;
    Some(unescape_xml(&xml[start..end]))
}

fn unescape_xml(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Whether `xml` is well formed in the way these packets are: tags nest and
/// close, attributes are quoted, text and attribute values hold no bare `<`
/// or `&`, and the only entities are the five predefined ones.
fn well_formed(xml: &str) -> Result<(), String> {
    let mut stack: Vec<String> = Vec::new();
    let mut rest = xml;
    let mut seen_root = false;
    while let Some(at) = rest.find(['<', '&']) {
        let (text, tail) = rest.split_at(at);
        if !text.is_empty() && stack.is_empty() && !text.trim().is_empty() {
            return Err(format!("text outside the root: {text:?}"));
        }
        if let Some(entity) = tail.strip_prefix('&') {
            let end = entity.find(';').ok_or("an & with no ;")?;
            if !["amp", "lt", "gt", "quot", "apos"].contains(&&entity[..end]) {
                return Err(format!("entity &{};", &entity[..end]));
            }
            rest = &entity[end + 1..];
            continue;
        }
        let end = tail.find('>').ok_or("a < with no >")?;
        let tag = &tail[1..end];
        rest = &tail[end + 1..];
        if tag.starts_with('?') {
            if !tag.ends_with('?') {
                return Err(format!("processing instruction {tag:?}"));
            }
        } else if let Some(name) = tag.strip_prefix('/') {
            if stack.pop().as_deref() != Some(name) {
                return Err(format!("</{name}> does not close the open tag"));
            }
        } else {
            let (name, attrs) = tag.split_once(' ').unwrap_or((tag, ""));
            check_attributes(attrs)?;
            if seen_root && stack.is_empty() {
                return Err("a second root".to_owned());
            }
            seen_root = true;
            if !tag.ends_with('/') {
                stack.push(name.to_owned());
            }
        }
    }
    if !rest.trim().is_empty() && stack.is_empty() && !seen_root {
        return Err("no root".to_owned());
    }
    if stack.is_empty() && seen_root {
        Ok(())
    } else {
        Err(format!("unclosed: {stack:?}"))
    }
}

/// `name="value"` pairs: quoted, no `<` or bare `&` inside.
fn check_attributes(attrs: &str) -> Result<(), String> {
    let mut rest = attrs.trim();
    while !rest.is_empty() {
        let (name, after) = rest.split_once('=').ok_or(format!("attribute {rest:?}"))?;
        if name.trim().is_empty() || name.trim().contains(char::is_whitespace) {
            return Err(format!("attribute name {name:?}"));
        }
        let after = after.strip_prefix('"').ok_or("an unquoted attribute")?;
        let end = after.find('"').ok_or("an unterminated attribute")?;
        let value = &after[..end];
        if value.contains('<') {
            return Err(format!("< in an attribute: {value:?}"));
        }
        let mut chars = value.split('&');
        chars.next();
        for entity in chars {
            let name = entity.split(';').next().unwrap_or("");
            if entity.find(';').is_none() || !["amp", "lt", "gt", "quot", "apos"].contains(&name) {
                return Err(format!("entity in an attribute: {value:?}"));
            }
        }
        rest = after[end + 1..].trim();
    }
    Ok(())
}

// ---- the information dictionary -----------------------------------------------------------------

#[test]
fn the_information_dictionary_has_exactly_the_agreed_entries() {
    let pdf = pdf_with(Metadata::new("Acme Bank Statement", scan_time()));
    let entries = info(&pdf);
    let keys: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        ["CreationDate", "Keywords", "ModDate", "Producer", "Title"]
    );
    assert_eq!(info_value(&pdf, "Title").unwrap(), "Acme Bank Statement");
    assert_eq!(CREATOR, "scand");
    assert_eq!(
        info_value(&pdf, "Producer").unwrap(),
        format!("scand {}", env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(info_value(&pdf, "Producer").unwrap(), producer());
    assert_eq!(info_value(&pdf, "Keywords").unwrap(), "scan");
    assert_eq!(KEYWORDS, "scan");
    // No author and no subject, whatever else is known.
    assert!(info_value(&pdf, "Author").is_none());
    assert!(info_value(&pdf, "Subject").is_none());
}

#[test]
fn nothing_in_the_information_dictionary_can_show_scand_as_the_author() {
    // Spotlight's PDF importer turns `/Creator` into `kMDItemAuthors` (and
    // `kMDItemCreator`), `/Author` into the author too; the program is named
    // by `/Producer` (the encoding application) and `xmp:CreatorTool`, which
    // it does not read as an author.
    let pdf = pdf_with(Metadata::new("Acme Bank Statement", scan_time()));
    assert!(info_value(&pdf, "Creator").is_none());
    assert!(info_value(&pdf, "Author").is_none());
    let text = String::from_utf8_lossy(&pdf);
    assert!(!text.contains("/Creator"), "{text}");
    assert!(!text.contains("/Author"), "{text}");
    let (xmp, _) = xmp_of(&pdf);
    assert_eq!(element(&xmp, "xmp:CreatorTool").unwrap(), CREATOR);
    assert!(!xmp.contains("dc:creator"), "{xmp}");
    assert!(
        info_value(&pdf, "Producer")
            .unwrap()
            .starts_with(&format!("{CREATOR} "))
    );
}

#[test]
fn both_dates_are_the_scan_time_with_its_utc_offset() {
    let pdf = pdf_with(Metadata::new("T", scan_time()));
    let want = "D:20261206143012-08'00'";
    assert_eq!(info_value(&pdf, "CreationDate").unwrap(), want);
    assert_eq!(info_value(&pdf, "ModDate").unwrap(), want);
}

#[test]
fn the_date_format_covers_every_kind_of_offset() {
    let cases = [
        (0, "D:20260102030405+00'00'", "2026-01-02T03:04:05+00:00"),
        (
            -8 * 3600,
            "D:20260102030405-08'00'",
            "2026-01-02T03:04:05-08:00",
        ),
        (
            9 * 3600,
            "D:20260102030405+09'00'",
            "2026-01-02T03:04:05+09:00",
        ),
        (
            5 * 3600 + 1800,
            "D:20260102030405+05'30'",
            "2026-01-02T03:04:05+05:30",
        ),
        (
            -(3 * 3600 + 1800),
            "D:20260102030405-03'30'",
            "2026-01-02T03:04:05-03:30",
        ),
    ];
    for (offset, pdf_date, iso) in cases {
        let meta = Metadata::new("T", at(offset, 2026, 1, 2, 3, 4, 5));
        assert_eq!(meta.pdf_date(), pdf_date);
        assert_eq!(meta.iso_date(), iso);
    }
}

#[test]
fn a_title_with_parentheses_and_a_backslash_reads_back_as_written() {
    let title = r"Plan (draft) \ revision (2) \(not a paren)";
    let pdf = pdf_with(Metadata::new(title, scan_time()));
    assert_eq!(info_value(&pdf, "Title").unwrap(), title);
    // As a literal string a backslash is doubled on the wire (balanced
    // parentheses may stand as they are).
    let text = String::from_utf8_lossy(&pdf);
    assert!(
        text.contains(r"/Title (Plan (draft) \\ revision (2) \\(not a paren))"),
        "{text}"
    );
    // Parentheses that do not balance are escaped, and read back whole.
    for title in [":) a smile (:", ")))", "(((", r"\", r"\\)(", "a ) b ( c"] {
        let pdf = pdf_with(Metadata::new(title, scan_time()));
        assert_eq!(info_value(&pdf, "Title").unwrap(), title, "{title:?}");
        let (xmp, _) = xmp_of(&pdf);
        assert_eq!(element(&xmp, "rdf:li").unwrap(), title, "{title:?}");
        // The file is one PDF whatever the string held: it loads, and its
        // other entries are where they were.
        assert_eq!(info_value(&pdf, "Keywords").unwrap(), "scan");
    }
    let pdf = pdf_with(Metadata::new(":) a smile (:", scan_time()));
    let text = String::from_utf8_lossy(&pdf);
    assert!(text.contains(r"/Title (:\) a smile \(:)"), "{text}");
}

#[test]
fn a_non_ascii_title_is_utf16_with_a_byte_order_mark() {
    let title = "Caf\u{e9} Roma \u{2013} \u{4e2d}\u{6587} \u{1f4c4}";
    let pdf = pdf_with(Metadata::new(title, scan_time()));
    assert_eq!(info_value(&pdf, "Title").unwrap(), title);
    // `<FEFF` starts the hexadecimal string: UTF-16BE with a BOM.
    let text = String::from_utf8_lossy(&pdf);
    assert!(text.contains("/Title <FEFF"), "{text}");
    // The surrogate pair of the character outside the BMP is there.
    assert!(text.contains("D83DDCC4"), "{text}");
}

#[test]
fn an_untitled_document_is_titled_scan() {
    let pdf = pdf_with(Metadata::new(UNTITLED, scan_time()));
    assert_eq!(info_value(&pdf, "Title").unwrap(), "Scan");
    assert_eq!(xmp_title(&pdf), "Scan");
}

// ---- the XMP packet ----------------------------------------------------------------------------

fn xmp_title(pdf: &[u8]) -> String {
    let (xmp, _) = xmp_of(pdf);
    element(&xmp, "rdf:li").unwrap()
}

#[test]
fn the_xmp_packet_is_uncompressed_and_well_formed() {
    let pdf = pdf_with(Metadata::new("Acme Bank Statement", scan_time()));
    let (xmp, filtered) = xmp_of(&pdf);
    assert!(!filtered, "the packet is stored without a filter");
    assert!(xmp.starts_with("<?xpacket begin="), "{xmp}");
    assert!(xmp.ends_with("<?xpacket end=\"w\"?>"), "{xmp}");
    well_formed(&xmp).unwrap_or_else(|e| panic!("{e}: {xmp}"));
    // The raw bytes of the packet are in the file as they are.
    assert!(
        pdf.windows(xmp.len()).any(|w| w == xmp.as_bytes()),
        "readable in the file"
    );
}

#[test]
fn the_xmp_says_what_the_information_dictionary_says() {
    for title in [
        "Acme Bank Statement",
        "Smith & Sons <Ltd> \"Quote\" 'x'",
        r"Plan (draft) \ 2",
        "Caf\u{e9} \u{4e2d}\u{6587} \u{1f4c4}",
    ] {
        let pdf = pdf_with(Metadata::new(title, scan_time()));
        let (xmp, _) = xmp_of(&pdf);
        well_formed(&xmp).unwrap_or_else(|e| panic!("{title:?}: {e}: {xmp}"));
        assert_eq!(info_value(&pdf, "Title").unwrap(), title);
        assert_eq!(element(&xmp, "rdf:li").unwrap(), title, "dc:title");
        // The tool is named in the XMP only (see the module documentation).
        assert_eq!(element(&xmp, "xmp:CreatorTool").unwrap(), CREATOR);
        assert_eq!(
            element(&xmp, "pdf:Producer").unwrap(),
            info_value(&pdf, "Producer").unwrap()
        );
        assert_eq!(
            element(&xmp, "pdf:Keywords").unwrap(),
            info_value(&pdf, "Keywords").unwrap()
        );
        // The dates: the same instant and offset, in the two notations.
        let create = element(&xmp, "xmp:CreateDate").unwrap();
        let modify = element(&xmp, "xmp:ModifyDate").unwrap();
        assert_eq!(create, "2026-12-06T14:30:12-08:00");
        assert_eq!(modify, create);
        let pdf_date = info_value(&pdf, "CreationDate").unwrap();
        let from_pdf =
            DateTime::parse_from_str(&pdf_date.replace('\'', ""), "D:%Y%m%d%H%M%S%z").unwrap();
        let from_xmp = DateTime::parse_from_rfc3339(&create).unwrap();
        assert_eq!(from_pdf, from_xmp);
        assert_eq!(from_pdf.offset(), from_xmp.offset());
    }
}

#[test]
fn the_xmp_holds_nothing_else() {
    let pdf = pdf_with(Metadata::new("T", scan_time()));
    let (xmp, _) = xmp_of(&pdf);
    for absent in [
        "dc:creator",
        "dc:description",
        "dc:subject",
        "xmp:Label",
        "photoshop",
    ] {
        assert!(!xmp.contains(absent), "{absent}: {xmp}");
    }
    assert!(
        !xmp.contains("dc:language"),
        "no language, none said: {xmp}"
    );
}

#[test]
fn xml_escaping_covers_markup_and_drops_what_xml_cannot_hold() {
    assert_eq!(
        escape_xml("a&b<c>d\"e'f"),
        "a&amp;b&lt;c&gt;d&quot;e&apos;f"
    );
    assert_eq!(escape_xml("tab\tnew\nline"), "tab\tnew\nline");
    assert_eq!(escape_xml("bell\u{7}nul\u{0}end"), "bellnulend");
    assert_eq!(escape_xml("Caf\u{e9}"), "Caf\u{e9}");
}

// ---- the language -----------------------------------------------------------------------------

#[test]
fn without_a_language_the_catalog_has_no_lang() {
    let pdf = pdf_with(Metadata::new("T", scan_time()));
    let doc = Document::load_mem(&pdf).unwrap();
    assert!(!doc.catalog().unwrap().has(b"Lang"));
}

#[test]
fn a_known_language_is_the_catalogs_lang_and_the_xmps_language() {
    let mut meta = Metadata::new("T", scan_time());
    meta.lang = Some("en-US".to_owned());
    let pdf = pdf_with(meta);
    let doc = Document::load_mem(&pdf).unwrap();
    let lang = doc
        .catalog()
        .unwrap()
        .get(b"Lang")
        .unwrap()
        .as_str()
        .unwrap();
    assert_eq!(text_of(lang), "en-US");
    let (xmp, _) = xmp_of(&pdf);
    well_formed(&xmp).unwrap();
    assert_eq!(
        element(&xmp, "dc:language").unwrap(),
        "<rdf:Bag><rdf:li>en-US</rdf:li></rdf:Bag>"
    );
}

// ---- the file identifier ----------------------------------------------------------------------

fn file_id(pdf: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let doc = Document::load_mem(pdf).unwrap();
    let ids = doc.trailer.get(b"ID").unwrap().as_array().unwrap();
    assert_eq!(ids.len(), 2);
    let get = |o: &Object| o.as_str().unwrap().to_vec();
    (get(&ids[0]), get(&ids[1]))
}

#[test]
fn the_trailer_has_two_identical_sixteen_byte_identifiers() {
    let (first, second) = file_id(&pdf_with(Metadata::new("T", scan_time())));
    assert_eq!(first.len(), 16);
    assert_eq!(first, second);
    assert_ne!(first, vec![0; 16], "not blank");
}

#[test]
fn two_documents_have_different_identifiers_even_with_equal_content() {
    let a = pdf_with(Metadata::new("T", scan_time()));
    let b = pdf_with(Metadata::new("T", scan_time()));
    assert_ne!(file_id(&a).0, file_id(&b).0);
    assert_ne!(document_id(), document_id());
    assert_eq!(hex(&[0x00, 0xab, 0xff]), "00abff");
}

// ---- nothing else ------------------------------------------------------------------------------

#[test]
fn nothing_about_the_host_the_user_or_the_network_is_in_the_file() {
    let pdf = pdf_with(Metadata::new("T", scan_time()));
    let text = String::from_utf8_lossy(&pdf);
    for var in ["USER", "LOGNAME", "HOME", "HOSTNAME"] {
        if let Ok(value) = std::env::var(var)
            && value.len() > 3
        {
            assert!(!text.contains(&value), "{var}={value} is in the PDF");
        }
    }
    for forbidden in [
        "10.0.", "192.0.2.", "192.168.", "ZZZZ", "/Author", "/Subject", ".local",
    ] {
        assert!(!text.contains(forbidden), "{forbidden}");
    }
}

#[test]
fn a_writer_without_given_metadata_still_titles_and_dates_the_document() {
    let mut writer = PdfWriter::new(Vec::new()).unwrap();
    writer
        .add_page(&Page {
            jpeg: JPEG,
            dpi: 72.0,
            lines: &[],
        })
        .unwrap();
    let pdf = writer.finish().unwrap();
    assert_eq!(info_value(&pdf, "Title").unwrap(), "Scan");
    assert!(info_value(&pdf, "CreationDate").unwrap().starts_with("D:"));
}
