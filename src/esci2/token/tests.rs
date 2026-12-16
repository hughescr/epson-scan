use super::*;

// Recorded fixtures (real replies from the ES-C320W) live in
// `crate::esci2::fixtures`, shared with the session and probe tests.
use crate::esci2::fixtures::{
    CAPA_DATA, CAPA_HEAD, FIN_HEAD, INFO_DATA, INFO_HEAD, STAT_DATA, STAT_HEAD,
};

#[test]
fn fixture_byte_counts_match_the_recorded_lengths() {
    // 64 = 12-byte head + 13 four-byte `#---` fillers.
    for head in [STAT_HEAD, INFO_HEAD, CAPA_HEAD, FIN_HEAD] {
        assert_eq!(head.len(), 64, "{}", String::from_utf8_lossy(head));
    }
    assert_eq!(STAT_DATA.len(), 12);
    assert_eq!(INFO_DATA.len(), 304);
    assert_eq!(CAPA_DATA.len(), 364);
}

#[test]
fn the_product_name_is_the_prd_blob_of_the_info_reply() {
    assert_eq!(product_name(INFO_DATA).as_deref(), Some("ES-C320W"));
    // Nothing else of the reply is taken: not the serial number.
    assert!(!product_name(INFO_DATA).unwrap().contains("ZZZZ"));
    assert_eq!(product_name(b"#IMXi0065535i0065535#EXI"), None);
    assert_eq!(product_name(b""), None);
    // Printable ASCII only, and not an empty or very long name.
    assert_eq!(product_name(b"#PRDh003\x01AB"), None);
    assert_eq!(product_name(b"#PRDh003\xc3\xa9B"), None);
    assert_eq!(product_name(b"#PRDh004    "), None);
    assert_eq!(
        product_name(b"#PRDh009ES  C320W").as_deref(),
        Some("ES C320W"),
        "white space collapsed"
    );
    let long = format!("#PRDh041{}", "A".repeat(65));
    assert_eq!(product_name(long.as_bytes()), None);
    // A damaged reply after the product does not undo it.
    assert_eq!(
        product_name(b"#PRDh008ES-C320W#???").as_deref(),
        Some("ES-C320W")
    );
}

fn names(buf: &[u8]) -> Vec<String> {
    Tokens::new(buf)
        .map(|t| String::from_utf8(t.unwrap().name.to_vec()).unwrap())
        .collect()
}

fn all_tokens(buf: &[u8]) -> Result<Vec<Token<'_>>, TokenError> {
    Tokens::new(buf).collect()
}

fn items_of(value: &[u8]) -> Result<Vec<Item<'_>>, TokenError> {
    Value { bytes: value }.items().collect()
}

#[allow(clippy::trivially_copy_pass_by_ref)] // call sites pass byte-string literals
fn token_items<'a>(toks: &[Token<'a>], name: &[u8; 3], nth: usize) -> Vec<Item<'a>> {
    toks.iter()
        .filter(|t| &t.name == name)
        .nth(nth)
        .unwrap()
        .value
        .items()
        .collect::<Result<_, _>>()
        .unwrap()
}

// ---------------------------------------------------------------------------
// Command heads
// ---------------------------------------------------------------------------

#[test]
fn command_head_bytes() {
    assert_eq!(&encode_command_head("FIN ", 0).unwrap(), b"FIN x0000000");
    assert_eq!(&encode_command_head("FIN", 0).unwrap(), b"FIN x0000000");
    assert_eq!(&encode_command_head("IMG", 0).unwrap(), b"IMG x0000000");
    assert_eq!(&encode_command_head("STAT", 0).unwrap(), b"STATx0000000");
    assert_eq!(&encode_command_head("PARA", 0x7b).unwrap(), b"PARAx000007b");
    assert_eq!(&encode_command_head("TRDT", 0).unwrap(), b"TRDTx0000000");
    assert_eq!(
        &encode_command_head("PARA", MAX_DATA_LEN).unwrap(),
        b"PARAxfffffff"
    );
}

#[test]
fn command_head_pads_short_names_and_accepts_trailing_spaces_only() {
    assert_eq!(&encode_command_head("F", 1).unwrap(), b"F   x0000001");
    assert_eq!(&encode_command_head("FI", 1).unwrap(), b"FI  x0000001");
    assert_eq!(&encode_command_head("FI  ", 1).unwrap(), b"FI  x0000001");
    assert_eq!(&encode_command_head("F   ", 1).unwrap(), b"F   x0000001");
}

#[test]
fn command_head_rejects_other_trailing_whitespace_instead_of_stripping_it() {
    for bad in [
        "FIN\n", "FIN\r", "FIN\t", "FI\n", "FIN \n", "FIN\0", "\n", "\t ", " FIN", "    ", "FIN  ",
    ] {
        assert_eq!(
            encode_command_head(bad, 0),
            Err(TokenError::BadCommandName),
            "{bad:?}"
        );
    }
}

#[test]
fn command_head_rejects_bad_names_and_lengths() {
    for bad in ["", "ABCDE", "A B", "\u{c4}BC", "AB#C", "AB\0C"] {
        assert_eq!(
            encode_command_head(bad, 0),
            Err(TokenError::BadCommandName),
            "{bad:?}"
        );
    }
    assert_eq!(
        encode_command_head("PARA", MAX_DATA_LEN + 1),
        Err(TokenError::LengthOutOfRange {
            len: MAX_DATA_LEN + 1
        })
    );
}

// ---------------------------------------------------------------------------
// Reply heads
// ---------------------------------------------------------------------------

#[test]
fn fixture_heads_parse() {
    for (head, name, len) in [
        (STAT_HEAD, b"STAT", 12),
        (INFO_HEAD, b"INFO", 304),
        (CAPA_HEAD, b"CAPA", 364),
        (FIN_HEAD, b"FIN ", 0),
    ] {
        let h = parse_head(head).unwrap();
        assert_eq!(&h.name, name);
        assert_eq!(h.data_len, len);
    }
}

#[test]
fn head_round_trips_through_encoder() {
    for name in ["FIN ", "IMG ", "PARA", "STAT"] {
        for len in [0, 1, 12, 0x130, 0x10_0000, MAX_DATA_LEN] {
            let bytes = encode_command_head(name, len).unwrap();
            let h = parse_head(&bytes).unwrap();
            assert_eq!(h.name.as_slice(), name.as_bytes().pad_to_4());
            assert_eq!(h.data_len, len);
        }
    }
}

trait Pad4 {
    fn pad_to_4(&self) -> Vec<u8>;
}
impl Pad4 for [u8] {
    fn pad_to_4(&self) -> Vec<u8> {
        let mut v = self.to_vec();
        v.resize(4, b' ');
        v
    }
}

#[test]
fn head_hex_is_case_insensitive() {
    assert_eq!(parse_head(b"INFOx000013a").unwrap().data_len, 0x13a);
    assert_eq!(parse_head(b"INFOx000013A").unwrap().data_len, 0x13a);
}

#[test]
fn head_errors_not_panics() {
    for n in 0..HEAD_LEN {
        assert_eq!(
            parse_head(&STAT_HEAD[..n]),
            Err(TokenError::TruncatedHead { have: n })
        );
    }
    assert!(matches!(
        parse_head(b"STATy000000C"),
        Err(TokenError::BadHead { offset: 4 })
    ));
    assert!(matches!(
        parse_head(b"STATx00000G0"),
        Err(TokenError::BadHead { offset: 10 })
    ));
    assert!(matches!(
        parse_head(b"STATx000#00C"),
        Err(TokenError::BadHead { .. })
    ));
    assert!(matches!(
        parse_head(b"ST\0Tx000000C"),
        Err(TokenError::BadHead { .. })
    ));
    assert!(matches!(
        parse_head(b"\xff\xfe\xfd\xfcx000000C"),
        Err(TokenError::BadHead { .. })
    ));
    assert!(matches!(
        parse_head(b"STATx-00000C"),
        Err(TokenError::BadHead { .. })
    ));
}

#[test]
fn reply_splits_head_and_filler_body() {
    let r = parse_reply(STAT_HEAD).unwrap();
    assert_eq!(&r.head.name, b"STAT");
    assert_eq!(r.head.data_len, 12);
    assert_eq!(r.body.len(), 52);
    assert_eq!(r.tokens().count(), 0, "filler is skipped");
    // A bare head with no body is fine.
    let r = parse_reply(&FIN_HEAD[..12]).unwrap();
    assert_eq!(r.body, b"");
    assert_eq!(r.tokens().count(), 0);
}

// ---------------------------------------------------------------------------
// Tokenizing the recorded fixtures
// ---------------------------------------------------------------------------

#[test]
fn stat_data_tokenizes() {
    assert_eq!(names(STAT_DATA), ["ERR"]);
    let toks = all_tokens(STAT_DATA).unwrap();
    assert_eq!(
        token_items(&toks, b"ERR", 0),
        [Item::Code(*b"ADF "), Item::Code(*b"PE  ")]
    );
}

#[test]
fn info_data_tokenizes_in_order() {
    let mut want: Vec<&str> = vec!["ADF"; 14];
    want.extend([
        "IMX", "PRD", "VER", "PRV", "DSZ", "S/N", "AFM", "DFM", "EXI",
    ]);
    assert_eq!(names(INFO_DATA), want);

    let toks = all_tokens(INFO_DATA).unwrap();
    let adf = |n| token_items(&toks, b"ADF", n);
    assert_eq!(adf(0), [Item::Code(*b"TYPE"), Item::Code(*b"FEED")]);
    assert_eq!(adf(1), [Item::Code(*b"DPLX"), Item::Code(*b"1SCN")]);
    assert_eq!(adf(2), [Item::Code(*b"FORD"), Item::Code(*b"PF1N")]);
    assert_eq!(adf(3), [Item::Code(*b"PREF")]);
    assert_eq!(adf(4), [Item::Code(*b"ALGN"), Item::Code(*b"CNTR")]);
    assert_eq!(
        adf(6),
        [Item::Code(*b"AREA"), Item::Decimal(850), Item::Int(1550)]
    );
    assert_eq!(
        adf(7),
        [Item::Code(*b"AMIN"), Item::Decimal(200), Item::Decimal(200)]
    );
    assert_eq!(
        adf(8),
        [Item::Code(*b"AMAX"), Item::Decimal(850), Item::Int(12000)]
    );
    assert_eq!(adf(9), [Item::Code(*b"RESO"), Item::Decimal(600)]);
    assert_eq!(
        adf(11),
        [Item::Code(*b"OVSN"), Item::Decimal(0), Item::Decimal(0)]
    );
    assert_eq!(
        token_items(&toks, b"IMX", 0),
        [Item::Int(65535), Item::Int(65535)]
    );
    assert_eq!(token_items(&toks, b"PRD", 0), [Item::Blob(b"ES-C320W")]);
    assert_eq!(token_items(&toks, b"VER", 0), [Item::Blob(b"ADF 05PB")]);
    // `h011` is hexadecimal: 17 bytes, and the three NULs after it are padding.
    assert_eq!(
        token_items(&toks, b"PRV", 0),
        [Item::Blob(b"08.10.GF05PB.FY22")]
    );
    assert_eq!(token_items(&toks, b"DSZ", 0), [Item::Int(1536)]);
    // `#S/N` has a non-alphanumeric name; the blob carries NUL and 0x02 bytes.
    assert_eq!(
        token_items(&toks, b"S/N", 0),
        [Item::Blob(b"ZZZZ123456\x00\x00\x02\x00\x00\x00")]
    );
    assert_eq!(token_items(&toks, b"AFM", 0), []);
    assert_eq!(token_items(&toks, b"DFM", 0), [Item::Decimal(100)]);
    assert_eq!(token_items(&toks, b"EXI", 0), []);
}

#[test]
fn capa_data_tokenizes_in_order() {
    let mut want: Vec<&str> = vec!["ADF"; 9];
    want.extend([
        "COL", "FMT", "JPG", "GMM", "GMT", "CMX", "RSM", "RSS", "CR2", "LAM", "eDC", "APL",
    ]);
    assert_eq!(names(CAPA_DATA), want);

    let toks = all_tokens(CAPA_DATA).unwrap();
    assert_eq!(token_items(&toks, b"ADF", 0), [Item::Code(*b"DPLX")]);
    assert_eq!(token_items(&toks, b"ADF", 2), [Item::Code(*b"LDF ")]);
    assert_eq!(token_items(&toks, b"ADF", 5), [Item::Code(*b"CRP ")]);
    assert_eq!(
        token_items(&toks, b"ADF", 8),
        [
            Item::Code(*b"RSMS"),
            Item::Code(*b"LIST"),
            Item::Decimal(200),
            Item::Decimal(300),
            Item::Decimal(600)
        ]
    );
    assert_eq!(
        token_items(&toks, b"COL", 0),
        [
            Item::Code(*b"LIST"),
            Item::Code(*b"C024"),
            Item::Code(*b"M008"),
            Item::Code(*b"R008"),
            Item::Code(*b"G008"),
            Item::Code(*b"B008")
        ]
    );
    assert_eq!(
        token_items(&toks, b"JPG", 0),
        [Item::Code(*b"RANG"), Item::Decimal(1), Item::Decimal(100)]
    );
    assert_eq!(
        token_items(&toks, b"GMT", 0),
        [
            Item::Code(*b"LIST"),
            Item::Code(*b"RED "),
            Item::Code(*b"GRN "),
            Item::Code(*b"BLU "),
            Item::Code(*b"MONO")
        ]
    );
    // Negative `i` number.
    assert_eq!(
        token_items(&toks, b"CR2", 0),
        [Item::Code(*b"RANG"), Item::Int(-200), Item::Decimal(200)]
    );
    // Lowercase letter in a token name.
    assert_eq!(
        token_items(&toks, b"eDC", 0),
        [
            Item::Code(*b"LIST"),
            Item::Code(*b"ON  "),
            Item::Code(*b"OFF ")
        ]
    );
    assert_eq!(
        token_items(&toks, b"APL", 0),
        [
            Item::Code(*b"LIST"),
            Item::Code(*b"NONE"),
            Item::Code(*b"ESP ")
        ]
    );
    assert_eq!(token_items(&toks, b"RSM", 0).len(), 11);
}

// These pin the code-versus-number rule against the recorded replies. Each
// expected sequence is written out literally, so a token that the rule
// misreads (a code read as a number, or the reverse) changes the sequence and
// fails the comparison. (Asserting "no code starts with a marker letter" over
// the parsed items cannot fail: such an item would already have been read as a
// number.)

#[test]
fn info_mixed_code_and_number_tokens_have_exactly_these_items() {
    let toks = all_tokens(INFO_DATA).unwrap();
    assert_eq!(
        token_items(&toks, b"ADF", 6),
        [Item::Code(*b"AREA"), Item::Decimal(850), Item::Int(1550)]
    );
    assert_eq!(
        token_items(&toks, b"ADF", 7),
        [Item::Code(*b"AMIN"), Item::Decimal(200), Item::Decimal(200)]
    );
    assert_eq!(
        token_items(&toks, b"ADF", 8),
        [Item::Code(*b"AMAX"), Item::Decimal(850), Item::Int(12000)]
    );
    assert_eq!(
        token_items(&toks, b"ADF", 9),
        [Item::Code(*b"RESO"), Item::Decimal(600)]
    );
    assert_eq!(
        token_items(&toks, b"ADF", 11),
        [Item::Code(*b"OVSN"), Item::Decimal(0), Item::Decimal(0)]
    );
    // Codes that begin with a digit or a capital letter that is a marker's
    // upper-case twin.
    assert_eq!(
        token_items(&toks, b"ADF", 1),
        [Item::Code(*b"DPLX"), Item::Code(*b"1SCN")]
    );
    assert_eq!(
        token_items(&toks, b"ADF", 2),
        [Item::Code(*b"FORD"), Item::Code(*b"PF1N")]
    );
}

#[test]
fn capa_mixed_code_and_number_tokens_have_exactly_these_items() {
    let toks = all_tokens(CAPA_DATA).unwrap();
    assert_eq!(
        token_items(&toks, b"COL", 0),
        [
            Item::Code(*b"LIST"),
            Item::Code(*b"C024"),
            Item::Code(*b"M008"),
            Item::Code(*b"R008"),
            Item::Code(*b"G008"),
            Item::Code(*b"B008"),
        ]
    );
    assert_eq!(
        token_items(&toks, b"CR2", 0),
        [Item::Code(*b"RANG"), Item::Int(-200), Item::Decimal(200)]
    );
    assert_eq!(
        token_items(&toks, b"RSM", 0),
        [
            Item::Code(*b"LIST"),
            Item::Decimal(50),
            Item::Decimal(75),
            Item::Decimal(100),
            Item::Decimal(150),
            Item::Decimal(200),
            Item::Decimal(240),
            Item::Decimal(300),
            Item::Decimal(360),
            Item::Decimal(400),
            Item::Decimal(600),
        ]
    );
    assert_eq!(
        token_items(&toks, b"RSS", 0),
        [
            Item::Code(*b"LIST"),
            Item::Decimal(50),
            Item::Decimal(75),
            Item::Decimal(100),
            Item::Decimal(150),
            Item::Decimal(200),
            Item::Decimal(240),
            Item::Decimal(300),
            Item::Decimal(360),
            Item::Decimal(400),
            Item::Decimal(600),
        ]
    );
    assert_eq!(
        token_items(&toks, b"ADF", 8),
        [
            Item::Code(*b"RSMS"),
            Item::Code(*b"LIST"),
            Item::Decimal(200),
            Item::Decimal(300),
            Item::Decimal(600),
        ]
    );
    assert_eq!(
        token_items(&toks, b"JPG", 0),
        [Item::Code(*b"RANG"), Item::Decimal(1), Item::Decimal(100)]
    );
    assert_eq!(
        token_items(&toks, b"FMT", 0),
        [Item::Code(*b"LIST"), Item::Code(*b"JPG ")]
    );
    assert_eq!(
        token_items(&toks, b"GMM", 0),
        [
            Item::Code(*b"LIST"),
            Item::Code(*b"UG10"),
            Item::Code(*b"UG18")
        ]
    );
    assert_eq!(
        token_items(&toks, b"CMX", 0),
        [
            Item::Code(*b"LIST"),
            Item::Code(*b"UNIT"),
            Item::Code(*b"UM08")
        ]
    );
}

// ---------------------------------------------------------------------------
// Number encodings
// ---------------------------------------------------------------------------

#[test]
fn decimal_encoding() {
    assert_eq!(items_of(b"d000").unwrap(), [Item::Decimal(0)]);
    assert_eq!(items_of(b"d850").unwrap(), [Item::Decimal(850)]);
    assert_eq!(items_of(b"d999").unwrap(), [Item::Decimal(999)]);
    assert_eq!(
        items_of(b"d001d100").unwrap(),
        [Item::Decimal(1), Item::Decimal(100)]
    );
    for n in [0, 1, 99, 100, 850, 999] {
        let e = encode_decimal(n).unwrap();
        assert_eq!(
            items_of(&e).unwrap(),
            [Item::Decimal(u16::try_from(n).unwrap())]
        );
    }
    assert_eq!(&encode_decimal(95).unwrap(), b"d095");
    assert_eq!(
        encode_decimal(1000),
        Err(TokenError::ValueOutOfRange { field: "decimal" })
    );
}

#[test]
fn integer_encoding_including_negative() {
    assert_eq!(items_of(b"i0001550").unwrap(), [Item::Int(1550)]);
    assert_eq!(items_of(b"i0000000").unwrap(), [Item::Int(0)]);
    assert_eq!(items_of(b"i9999999").unwrap(), [Item::Int(9_999_999)]);
    assert_eq!(items_of(b"i-000200").unwrap(), [Item::Int(-200)]);
    assert_eq!(items_of(b"i-999999").unwrap(), [Item::Int(-999_999)]);
    for n in [0, 1, -1, 1550, -200, 9_999_999, -999_999] {
        assert_eq!(items_of(&encode_int(n).unwrap()).unwrap(), [Item::Int(n)]);
    }
    assert_eq!(&encode_int(1550).unwrap(), b"i0001550");
    assert_eq!(&encode_int(-200).unwrap(), b"i-000200");
    assert_eq!(&encode_int(1_048_576).unwrap(), b"i1048576");
    for bad in [10_000_000, -1_000_000, i32::MAX, i32::MIN] {
        assert_eq!(
            encode_int(bad),
            Err(TokenError::ValueOutOfRange { field: "integer" })
        );
    }
}

#[test]
fn hex_encoding() {
    assert_eq!(items_of(b"x0000000").unwrap(), [Item::Hex(0)]);
    assert_eq!(items_of(b"x000001F").unwrap(), [Item::Hex(31)]);
    assert_eq!(items_of(b"x000001f").unwrap(), [Item::Hex(31)]);
    assert_eq!(items_of(b"xFFFFFFF").unwrap(), [Item::Hex(0x0fff_ffff)]);
    for n in [0, 1, 0x1f, 0x10_0000, 0x0fff_ffff] {
        assert_eq!(items_of(&encode_hex(n).unwrap()).unwrap(), [Item::Hex(n)]);
    }
    assert_eq!(&encode_hex(0x130).unwrap(), b"x0000130");
    assert_eq!(
        encode_hex(0x1000_0000),
        Err(TokenError::ValueOutOfRange { field: "hex" })
    );
}

#[test]
fn blob_encoding() {
    assert_eq!(items_of(b"h000").unwrap(), [Item::Blob(b"")]);
    assert_eq!(items_of(b"h003abc").unwrap(), [Item::Blob(b"abc")]);
    assert_eq!(items_of(b"h003ABC").unwrap(), [Item::Blob(b"ABC")]);
    assert_eq!(
        items_of(b"h00aABCDEFGHIJ").unwrap(),
        [Item::Blob(b"ABCDEFGHIJ")]
    );
    assert_eq!(
        items_of(b"h00AABCDEFGHIJ").unwrap(),
        [Item::Blob(b"ABCDEFGHIJ")]
    );
    assert_eq!(&encode_blob_header(256).unwrap(), b"h100");
    assert_eq!(&encode_blob_header(0).unwrap(), b"h000");
    assert_eq!(&encode_blob_header(0xfff).unwrap(), b"hfff");
    assert_eq!(
        encode_blob_header(0x1000),
        Err(TokenError::ValueOutOfRange {
            field: "blob length"
        })
    );
    // A blob followed by more items in the same value.
    assert_eq!(
        items_of(b"RED h002\xff\xfeGRN ").unwrap(),
        [
            Item::Code(*b"RED "),
            Item::Blob(b"\xff\xfe"),
            Item::Code(*b"GRN ")
        ]
    );
}

#[test]
fn as_number_covers_the_numeric_items() {
    assert_eq!(Item::Decimal(7).as_number(), Some(7));
    assert_eq!(Item::Int(-200).as_number(), Some(-200));
    assert_eq!(Item::Hex(0x0fff_ffff).as_number(), Some(0x0fff_ffff));
    assert_eq!(Item::Code(*b"ADF ").as_number(), None);
    assert_eq!(Item::Blob(b"1").as_number(), None);
}

// ---------------------------------------------------------------------------
// Code versus number ambiguity
// ---------------------------------------------------------------------------

#[test]
fn lowercase_marker_with_valid_digits_is_a_number() {
    assert_eq!(items_of(b"d850").unwrap(), [Item::Decimal(850)]);
    // The same four characters in uppercase are a code.
    assert_eq!(items_of(b"D850").unwrap(), [Item::Code(*b"D850")]);
    assert_eq!(items_of(b"I000").unwrap(), [Item::Code(*b"I000")]);
    assert_eq!(items_of(b"HOME").unwrap(), [Item::Code(*b"HOME")]);
    assert_eq!(items_of(b"ZZZZ").unwrap(), [Item::Code(*b"ZZZZ")]);
    // Codes may start with a digit or a lowercase letter that is not a marker.
    assert_eq!(items_of(b"1SCN").unwrap(), [Item::Code(*b"1SCN")]);
    assert_eq!(items_of(b"eDCx").unwrap(), [Item::Code(*b"eDCx")]);
    assert_eq!(items_of(b"ab12").unwrap(), [Item::Code(*b"ab12")]);
}

#[test]
fn adjacent_code_and_number_run_together() {
    // `#ADFAREAd850i0001550`
    assert_eq!(
        items_of(b"AREAd850i0001550").unwrap(),
        [Item::Code(*b"AREA"), Item::Decimal(850), Item::Int(1550)]
    );
    // A code that merely contains marker letters later on is still a code.
    assert_eq!(items_of(b"ADFd").unwrap(), [Item::Code(*b"ADFd")]);
    assert_eq!(
        items_of(b"ADFdd850").unwrap(),
        [Item::Code(*b"ADFd"), Item::Decimal(850)]
    );
}

#[test]
fn lowercase_marker_with_malformed_digits_is_an_error_not_a_code() {
    assert_eq!(items_of(b"d85x"), Err(TokenError::BadNumber { offset: 0 }));
    assert_eq!(items_of(b"d 85"), Err(TokenError::BadNumber { offset: 0 }));
    assert_eq!(
        items_of(b"i00x1550"),
        Err(TokenError::BadNumber { offset: 0 })
    );
    assert_eq!(
        items_of(b"i-00-200"),
        Err(TokenError::BadNumber { offset: 0 })
    );
    assert_eq!(
        items_of(b"i+000200"),
        Err(TokenError::BadNumber { offset: 0 })
    );
    assert_eq!(
        items_of(b"x00000G0"),
        Err(TokenError::BadNumber { offset: 0 })
    );
    assert_eq!(items_of(b"h0zz"), Err(TokenError::BadNumber { offset: 0 }));
    assert_eq!(items_of(b"h-01x"), Err(TokenError::BadNumber { offset: 0 }));
    // Error offset is that of the item, after earlier good items.
    assert_eq!(
        items_of(b"AREAd8x0"),
        Err(TokenError::BadNumber { offset: 4 })
    );
}

#[test]
fn truncated_items_are_errors() {
    for v in [
        &b"d85"[..],
        b"i000155",
        b"x000001",
        b"h00",
        b"AB",
        b"ABC",
        b"RANGd1",
    ] {
        assert!(
            matches!(items_of(v), Err(TokenError::TruncatedItem { .. })),
            "{v:?}"
        );
    }
}

#[test]
fn blob_length_past_end_is_an_error() {
    assert_eq!(
        items_of(b"h010ABC"),
        Err(TokenError::BlobPastEnd {
            offset: 0,
            wanted: 16,
            available: 3
        })
    );
    assert!(matches!(
        all_tokens(b"#PRDh008ES-C32"),
        Err(TokenError::BlobPastEnd {
            wanted: 8,
            available: 6,
            ..
        })
    ));
    assert!(matches!(
        all_tokens(b"#PRDh008"),
        Err(TokenError::BlobPastEnd { available: 0, .. })
    ));
}

// ---------------------------------------------------------------------------
// Binary blobs containing '#'
// ---------------------------------------------------------------------------

/// Synthetic `RESA`-shaped body: three 256-byte gamma tables (each holds the
/// bytes 00..ff, including 0x23 `#` and 0x00) followed by ordinary tokens.
fn resa_body() -> (Vec<u8>, Vec<u8>) {
    let table: Vec<u8> = (0..=255u8).collect();
    let mut v = Vec::new();
    v.extend_from_slice(b"#GMMUG18");
    for ch in [b"RED ", b"GRN ", b"BLU "] {
        v.extend_from_slice(b"#GMT");
        v.extend_from_slice(ch);
        v.extend_from_slice(b"h100");
        v.extend_from_slice(&table);
    }
    v.extend_from_slice(
        b"#CMXUNIT#RSMd050#RSSd050#CR2d000#LAMOFF #eDCOFF #APLNONE#PAGd000#BSZi0065536#ACQd000d000d424d775",
    );
    (v, table)
}

#[test]
fn hash_inside_blob_does_not_split_tokens() {
    let (body, table) = resa_body();
    assert_eq!(
        names(&body),
        [
            "GMM", "GMT", "GMT", "GMT", "CMX", "RSM", "RSS", "CR2", "LAM", "eDC", "APL", "PAG",
            "BSZ", "ACQ"
        ]
    );
    let toks = all_tokens(&body).unwrap();
    for (i, colour) in [b"RED ", b"GRN ", b"BLU "].into_iter().enumerate() {
        assert_eq!(
            token_items(&toks, b"GMT", i),
            [Item::Code(*colour), Item::Blob(&table)]
        );
    }
    assert_eq!(
        token_items(&toks, b"ACQ", 0),
        [
            Item::Decimal(0),
            Item::Decimal(0),
            Item::Decimal(424),
            Item::Decimal(775)
        ]
    );
    assert_eq!(token_items(&toks, b"BSZ", 0), [Item::Int(65536)]);
    assert_eq!(token_items(&toks, b"LAM", 0), [Item::Code(*b"OFF ")]);
}

#[test]
fn blob_with_hash_and_nul_followed_by_more_items_and_another_token() {
    // The 5-byte blob `\0 # a # \0` is followed at once, in the same value,
    // by a code and a number, and then by a second token.
    let buf = b"#DATh005\x00#a#\x00RED d001#NXTd002";
    let toks = all_tokens(buf).unwrap();
    assert_eq!(toks.len(), 2);
    assert_eq!(&toks[0].name, b"DAT");
    assert_eq!(&toks[1].name, b"NXT");
    assert_eq!(
        token_items(&toks, b"DAT", 0),
        [
            Item::Blob(b"\x00#a#\x00"),
            Item::Code(*b"RED "),
            Item::Decimal(1)
        ]
    );
    assert_eq!(token_items(&toks, b"NXT", 0), [Item::Decimal(2)]);
    assert_eq!(toks[0].value.bytes(), b"h005\x00#a#\x00RED d001");
}

#[test]
fn blob_that_looks_like_tokens_stays_opaque() {
    let mut v = b"#DATh010".to_vec();
    v.extend_from_slice(b"#ADFDPLX#ADFPEDT");
    v.extend_from_slice(b"#AFM");
    assert_eq!(names(&v), ["DAT", "AFM"]);
    let mut v = b"#DATh100".to_vec();
    v.extend_from_slice(&[b'#'; 256]);
    v.extend_from_slice(b"\x00\x00\x00\x00#END");
    assert_eq!(names(&v), ["DAT", "END"]);
}

#[test]
fn truncating_resa_inside_a_blob_is_an_error() {
    let (body, _) = resa_body();
    assert!(all_tokens(&body).is_ok());
    // `#GMMUG18` is 8 bytes and each table token 268, so this is inside the
    // third blob.
    let cut = &body[..8 + 3 * 268 - 100];
    assert!(matches!(
        all_tokens(cut),
        Err(TokenError::BlobPastEnd { .. })
    ));
}

// ---------------------------------------------------------------------------
// Top-level structure: padding, filler, malformed input
// ---------------------------------------------------------------------------

#[test]
fn nul_padding_is_skipped() {
    assert_eq!(names(b"#ADFPREF\0\0\0#ADFCRST"), ["ADF", "ADF"]);
    assert_eq!(names(b"\0\0#ADFPREF\0"), ["ADF"]);
    assert_eq!(names(b"\0\0\0\0"), Vec::<String>::new());
    assert_eq!(names(b""), Vec::<String>::new());
    // Padding does not leak into the value.
    let toks = all_tokens(b"#ADFPREF\0\0\0#ADFCRST").unwrap();
    assert_eq!(toks[0].value.bytes(), b"PREF");
}

#[test]
fn filler_tokens_are_skipped_anywhere() {
    assert_eq!(names(b"#---#---#ERRADF PE  #---#---"), ["ERR"]);
    assert_eq!(names(b"#typIMGA#---#---#lftd000#---"), ["typ", "lft"]);
    // Filler padded with NULs.
    assert_eq!(names(b"#---\0\0#---#AFM"), ["AFM"]);
}

#[test]
fn filler_followed_by_value_bytes_is_an_error() {
    for (buf, offset) in [
        (&b"#---d001#ADF"[..], 0),
        (b"#---x", 0),
        (b"#---ADF PE  ", 0),
        (b"#---h002ab", 0),
        (b"#AFM#---i0000001", 4),
        (b"#---#---d001", 4),
        (b"#---\0#---d001", 5),
    ] {
        assert_eq!(
            all_tokens(buf),
            Err(TokenError::BadFiller { offset }),
            "{}",
            String::from_utf8_lossy(buf)
        );
    }
}

#[test]
fn filler_followed_by_hash_nul_or_end_is_accepted() {
    assert_eq!(names(b"#---#AFM"), ["AFM"]);
    assert_eq!(names(b"#---\0#AFM"), ["AFM"]);
    assert_eq!(names(b"#AFM#---"), ["AFM"]);
    assert_eq!(names(b"#---"), Vec::<String>::new());
    assert_eq!(names(b"#---#---#---"), Vec::<String>::new());
    // A truncated fragment after a whole filler is still tolerated.
    assert_eq!(names(b"#---#--"), Vec::<String>::new());
}

#[test]
fn partial_filler_at_the_very_end_is_tolerated() {
    assert_eq!(names(b"#ADFPREF#-"), ["ADF"]);
    assert_eq!(names(b"#ADFPREF#--"), ["ADF"]);
    assert_eq!(names(b"#ADFPREF#"), ["ADF"]);
    assert_eq!(names(b"#"), Vec::<String>::new());
}

#[test]
fn malformed_top_level_input_is_an_error() {
    assert_eq!(
        all_tokens(b"ABC"),
        Err(TokenError::UnexpectedByte {
            offset: 0,
            byte: b'A'
        })
    );
    assert_eq!(
        all_tokens(b"#ADFPREF\0\0xyz"),
        Err(TokenError::UnexpectedByte {
            offset: 10,
            byte: b'x'
        })
    );
    assert_eq!(
        all_tokens(b"#AB"),
        Err(TokenError::TruncatedToken { offset: 0 })
    );
    assert_eq!(
        all_tokens(b"#ADFPREF#AB"),
        Err(TokenError::TruncatedToken { offset: 8 })
    );
    assert_eq!(
        all_tokens(b"#-x"),
        Err(TokenError::TruncatedToken { offset: 0 })
    );
    assert_eq!(
        all_tokens(b"#AB#CD"),
        Err(TokenError::BadName { offset: 0 })
    );
    assert_eq!(all_tokens(b"#A\0C"), Err(TokenError::BadName { offset: 0 }));
    assert_eq!(
        all_tokens(b"#A\xffC"),
        Err(TokenError::BadName { offset: 0 })
    );
    // A bad item inside a token surfaces from the tokenizer, not just from
    // walking the value.
    assert!(matches!(
        all_tokens(b"#ADFAREAd85x"),
        Err(TokenError::BadNumber { offset: 8 })
    ));
    assert!(matches!(
        all_tokens(b"#ADFABC"),
        Err(TokenError::TruncatedItem { .. })
    ));
}

#[test]
fn iterators_stop_after_the_first_error() {
    let mut t = Tokens::new(b"#ADFPREF#AB#ADFCRST");
    assert!(t.next().unwrap().is_ok());
    assert!(t.next().unwrap().is_err());
    assert!(t.next().is_none());
    let mut i = Value {
        bytes: b"AREAd8x0RANG",
    }
    .items();
    assert!(i.next().unwrap().is_ok());
    assert!(i.next().unwrap().is_err());
    assert!(i.next().is_none());
}

#[test]
fn value_helpers() {
    let toks = all_tokens(b"#AFM#DFMd100").unwrap();
    assert!(toks[0].value.is_empty());
    assert_eq!(toks[0].value.bytes(), b"");
    assert!(!toks[1].value.is_empty());
    assert_eq!(toks[1].value.bytes(), b"d100");
}

#[test]
fn error_display_and_error_trait() {
    fn is_error<E: std::error::Error>(_: &E) {}
    let all = [
        TokenError::BadCommandName,
        TokenError::LengthOutOfRange { len: 1 },
        TokenError::TruncatedHead { have: 3 },
        TokenError::BadHead { offset: 4 },
        TokenError::UnexpectedReply {
            expected: *b"IMG ",
            found: *b"STAT",
        },
        TokenError::UnexpectedByte { offset: 0, byte: 1 },
        TokenError::TruncatedToken { offset: 0 },
        TokenError::BadName { offset: 0 },
        TokenError::BadFiller { offset: 0 },
        TokenError::TruncatedItem { offset: 0 },
        TokenError::BadNumber { offset: 0 },
        TokenError::BlobPastEnd {
            offset: 0,
            wanted: 2,
            available: 1,
        },
        TokenError::BadValue { token: *b"pst" },
        TokenError::ValueOutOfRange { field: "x" },
    ];
    for e in &all {
        is_error(e);
        assert_ne!(e.to_string(), "");
    }
}

// ---------------------------------------------------------------------------
// STAT errors
// ---------------------------------------------------------------------------

#[test]
fn stat_paper_empty() {
    let e = first_stat_error(STAT_DATA).unwrap().unwrap();
    assert_eq!(e.part, *b"ADF ");
    assert_eq!(e.reason, *b"PE  ");
    assert!(e.is_paper_empty());
    assert!(!e.is_paper_jam());
}

#[test]
fn stat_paper_jam_and_other_tokens() {
    // DESIGN.md names `err ADF PJ`; the recorded form pads codes to 4 bytes.
    let e = first_stat_error(b"#NRD#ERRADF PJ  ").unwrap().unwrap();
    assert!(e.is_paper_jam());
    assert!(!e.is_paper_empty());
}

#[test]
fn stat_reply_with_filler_value_bytes_is_an_error() {
    assert!(first_stat_error(b"#---d001#ERRADF PE  ").is_err());
}

#[test]
fn stat_without_errors() {
    assert_eq!(first_stat_error(b"").unwrap(), None);
    assert_eq!(first_stat_error(b"#---#---").unwrap(), None);
    assert_eq!(first_stat_error(b"#NRD#WAR").unwrap(), None);
}

#[test]
fn stat_reports_every_error_token() {
    let all: Vec<_> = stat_errors(b"#ERRADF PE  #ERRFB1 CVO ")
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(all[1].part, *b"FB1 ");
    assert_eq!(all[1].reason, *b"CVO ");
}

#[test]
fn stat_malformed_is_an_error() {
    assert!(first_stat_error(b"#ERRADF P").is_err());
    assert!(first_stat_error(b"junk").is_err());
}

#[test]
fn stat_error_needs_part_then_reason_as_codes() {
    for bad in [
        &b"#ERRd001ADF PE  "[..],
        b"#ERRADF d001",
        b"#ERRADF h002ab",
        b"#ERRADF ",
        b"#ERR",
    ] {
        assert!(
            matches!(first_stat_error(bad), Err(TokenError::BadValue { .. })),
            "{}",
            String::from_utf8_lossy(bad)
        );
    }
    // Items after the first two are tolerated.
    let e = first_stat_error(b"#ERRADF PE  d001").unwrap().unwrap();
    assert_eq!((e.part, e.reason), (*b"ADF ", *b"PE  "));
    // A later malformed ERR is reported by the iterator, after the good one.
    let all: Vec<_> = stat_errors(b"#ERRADF PE  #ERR").collect();
    assert!(all[0].is_ok());
    assert!(all[1].is_err());
}

// ---------------------------------------------------------------------------
// IMG replies. DERIVED FROM PROTOTYPE (scan.ts), NOT FROM A CAPTURE: the
// token spellings and the `typ` value form (`IMGA`: the prototype reads
// character 3 of the value) are assumptions drawn from the prototype's parser.
// ---------------------------------------------------------------------------

/// A 64-byte `IMG ` reply: head, tokens, `#---` filler, NUL padding. Panics
/// if the tokens do not fit the 52 bytes after the head.
fn img_reply(data_len: u32, tokens: &[u8]) -> Vec<u8> {
    assert!(
        tokens.len() <= 52,
        "test body of {} bytes does not fit the 52 bytes after the head",
        tokens.len()
    );
    let mut v = encode_command_head("IMG ", data_len).unwrap().to_vec();
    v.extend_from_slice(tokens);
    while v.len() + 4 <= 64 {
        v.extend_from_slice(b"#---");
    }
    v.resize(64, 0);
    v
}

#[test]
#[should_panic(expected = "does not fit")]
fn img_reply_helper_panics_on_an_overlong_body() {
    let _ = img_reply(0, &[b'#'; 53]);
}

/// Parse an `IMG ` reply and collect its events (or the first error).
fn img_events(buf: &[u8]) -> Result<Vec<ImgEvent>, TokenError> {
    parse_img_reply(buf)?.events().collect()
}

fn pst(width: u32, padding: u32, height_estimate: u32) -> ImgEvent {
    ImgEvent::PageStart(PageStart {
        width,
        padding,
        height_estimate,
    })
}

#[allow(clippy::trivially_copy_pass_by_ref)] // call sites pass byte-string literals
fn err_event(part: &[u8; 4], reason: &[u8; 4]) -> ImgEvent {
    ImgEvent::Error(DeviceError {
        part: *part,
        reason: *reason,
    })
}

#[test]
fn derived_img_first_block_of_front_side() {
    let buf = img_reply(0x10_0000, b"#typIMGA#psti0002550i0000010i0004200");
    assert_eq!(parse_img_reply(&buf).unwrap().data_len, 0x10_0000);
    assert_eq!(
        img_events(&buf).unwrap(),
        [ImgEvent::Side(Side::A), pst(2550, 10, 4200)]
    );
}

#[test]
fn derived_img_page_end_on_back_side() {
    let buf = img_reply(0x3000, b"#typIMGB#peni0002550i0004187");
    assert_eq!(parse_img_reply(&buf).unwrap().data_len, 0x3000);
    assert_eq!(
        img_events(&buf).unwrap(),
        [
            ImgEvent::Side(Side::B),
            ImgEvent::PageEnd(PageEnd {
                width: 2550,
                height: 4187
            })
        ]
    );
}

#[test]
fn derived_img_events_come_in_wire_order_with_any_number_encoding() {
    // `pst`/`pen` before `typ`: the order is the caller's to interpret.
    let buf = img_reply(0, b"#pstd850x0000010i0001550#pend850i0001550#typIMGA");
    assert_eq!(
        img_events(&buf).unwrap(),
        [
            pst(850, 16, 1550),
            ImgEvent::PageEnd(PageEnd {
                width: 850,
                height: 1550
            }),
            ImgEvent::Side(Side::A),
        ]
    );
}

#[test]
fn img_page_start_belongs_to_the_side_before_it() {
    // Literal 64-byte input: side A, its page start, then side B.
    let buf: &[u8; 64] = b"IMG x0000000#typIMGA#pstd001d000d001#typIMGB#---#---#---#---#---";
    assert_eq!(
        img_events(buf).unwrap(),
        [
            ImgEvent::Side(Side::A),
            pst(1, 0, 1),
            ImgEvent::Side(Side::B)
        ]
    );
}

#[test]
fn img_literal_front_page_start_with_hex_data_length() {
    let buf: &[u8; 64] = b"IMG x0100000#typIMGA#psti0002550i0000010i0004200#---#---#---#---";
    let r = parse_img_reply(buf).unwrap();
    assert_eq!(r.data_len, 0x10_0000);
    assert_eq!(
        r.events().collect::<Result<Vec<_>, _>>().unwrap(),
        [ImgEvent::Side(Side::A), pst(2550, 10, 4200)]
    );
}

#[test]
fn img_literal_reply_with_nul_padding_and_two_tokens() {
    let buf: &[u8; 64] =
        b"IMG xABCDEF0#typIMGB#peni0002550i0004187#lftd001#---\0\0\0\0\0\0\0\0\0\0\0\0";
    let r = parse_img_reply(buf).unwrap();
    assert_eq!(r.data_len, 0x0ABC_DEF0);
    assert_eq!(
        img_events(buf).unwrap(),
        [
            ImgEvent::Side(Side::B),
            ImgEvent::PageEnd(PageEnd {
                width: 2550,
                height: 4187
            }),
            ImgEvent::SheetsLeft(1),
        ]
    );
}

#[test]
fn img_no_sheets_left_in_every_number_encoding() {
    for tok in [&b"#lftd000"[..], b"#lfti0000000", b"#lftx0000000"] {
        let events = img_events(&img_reply(0, tok)).unwrap();
        assert_eq!(events, [ImgEvent::SheetsLeft(0)], "{tok:?}");
        assert!(events[0].is_no_sheets_left(), "{tok:?}");
    }
    for tok in [&b"#lftd002"[..], b"#lfti0000002", b"#lftx0000002"] {
        let events = img_events(&img_reply(0, tok)).unwrap();
        assert_eq!(events, [ImgEvent::SheetsLeft(2)], "{tok:?}");
        assert!(!events[0].is_no_sheets_left(), "{tok:?}");
    }
}

#[test]
fn img_repeated_lft_keeps_both_events_in_order() {
    // The first zero ends the job; a later non-zero must not un-end it. That
    // is the caller's latch, so both events have to be visible, in order.
    let events = img_events(&img_reply(0, b"#lftd000#lftd002")).unwrap();
    assert_eq!(events, [ImgEvent::SheetsLeft(0), ImgEvent::SheetsLeft(2)]);
    assert!(events[0].is_no_sheets_left());
    assert!(!events[1].is_no_sheets_left());
}

#[test]
fn derived_img_waiting_reply_has_nothing() {
    let buf = img_reply(0, b"");
    assert_eq!(parse_img_reply(&buf).unwrap().data_len, 0);
    assert_eq!(img_events(&buf).unwrap(), []);
    // Padding that is not a whole number of fillers.
    let mut v = encode_command_head("IMG ", 0).unwrap().to_vec();
    v.extend_from_slice(b"#typIMGA#---#--");
    assert_eq!(img_events(&v).unwrap(), [ImgEvent::Side(Side::A)]);
}

#[test]
fn img_attention_events_keep_cancel_and_other_codes_apart_and_in_order() {
    let events = img_events(&img_reply(0, b"#atnCAN ")).unwrap();
    assert_eq!(events, [ImgEvent::Attention(*b"CAN ")]);
    assert!(events[0].is_cancel());
    let events = img_events(&img_reply(0, b"#atnTRDT")).unwrap();
    assert_eq!(events, [ImgEvent::Attention(*b"TRDT")]);
    assert!(!events[0].is_cancel());
    // A cancel followed by another attention is still a cancel in the stream.
    let events = img_events(&img_reply(0, b"#atnCAN #atnTRDT")).unwrap();
    assert_eq!(
        events,
        [ImgEvent::Attention(*b"CAN "), ImgEvent::Attention(*b"TRDT")]
    );
    assert!(events[0].is_cancel());
    assert!(!events[1].is_cancel());
    // The prototype tests the first three bytes (`startsWith("CAN")`).
    let events = img_events(&img_reply(0, b"#atnCANX")).unwrap();
    assert!(events[0].is_cancel());
    let events = img_events(&img_reply(0, b"#atnCA  ")).unwrap();
    assert!(!events[0].is_cancel());
    // And a non-attention event is never a cancel or an end of job.
    assert!(!ImgEvent::SheetsLeft(0).is_cancel());
    assert!(!ImgEvent::Side(Side::A).is_no_sheets_left());
}

#[test]
fn img_errors_are_not_collapsed() {
    let events = img_events(&img_reply(0, b"#errADF PE  #errADF PJ  ")).unwrap();
    assert_eq!(
        events,
        [err_event(b"ADF ", b"PE  "), err_event(b"ADF ", b"PJ  ")]
    );
    let ImgEvent::Error(first) = events[0] else {
        panic!()
    };
    let ImgEvent::Error(second) = events[1] else {
        panic!()
    };
    assert!(first.is_paper_empty() && !first.is_paper_jam());
    assert!(second.is_paper_jam() && !second.is_paper_empty());
    // Both spellings are accepted.
    assert_eq!(
        img_events(&img_reply(0, b"#ERRADF PE  ")).unwrap(),
        [err_event(b"ADF ", b"PE  ")]
    );
}

#[test]
fn img_unknown_well_formed_tokens_are_skipped() {
    let buf = img_reply(0, b"#XYZd001#typIMGA#QQQh002ab#lftd001");
    assert_eq!(
        img_events(&buf).unwrap(),
        [ImgEvent::Side(Side::A), ImgEvent::SheetsLeft(1)]
    );
}

#[test]
fn img_events_stop_after_the_first_error() {
    // Valid event, bad `typ`, then a valid event that must not be reached.
    let buf = img_reply(0, b"#lftd001#typIMGC#lftd002");
    let reply = parse_img_reply(&buf).unwrap();
    let mut it = reply.events();
    assert_eq!(it.next(), Some(Ok(ImgEvent::SheetsLeft(1))));
    assert!(matches!(it.next(), Some(Err(TokenError::BadValue { .. }))));
    assert_eq!(it.next(), None);
    assert_eq!(it.next(), None);
    // The same for a tokenizer error.
    let buf = img_reply(0, b"#lftd001#AB#lftd002");
    let reply = parse_img_reply(&buf).unwrap();
    let mut it = reply.events();
    assert_eq!(it.next(), Some(Ok(ImgEvent::SheetsLeft(1))));
    assert!(matches!(it.next(), Some(Err(_))));
    assert_eq!(it.next(), None);
}

#[test]
fn img_typ_needs_a_four_byte_code_first_ending_in_a_or_b() {
    for ok in [
        &b"#typIMGA"[..],
        b"#typXXXA",
        b"#typIMGAd001",
        b"#typIMGAh001z",
    ] {
        assert_eq!(
            img_events(&img_reply(0, ok)).unwrap(),
            [ImgEvent::Side(Side::A)],
            "{}",
            String::from_utf8_lossy(ok)
        );
    }
    assert_eq!(
        img_events(&img_reply(0, b"#typIMGB")).unwrap(),
        [ImgEvent::Side(Side::B)]
    );
    for bad in [
        &b"#typh00A0123456789"[..],
        b"#typh004IMGA",
        b"#typd001IMGA",
        b"#typi0000001IMGA",
        b"#typx0000001IMGA",
        b"#typIMGC",
        b"#typIMGa",
        b"#typ",
    ] {
        assert!(
            img_events(&img_reply(0, bad)).is_err(),
            "{}",
            String::from_utf8_lossy(bad)
        );
    }
}

#[test]
fn img_error_needs_two_codes_first() {
    for bad in [
        &b"#errd001ADF PE  "[..],
        b"#errADF d001",
        b"#errADF h002ab",
        b"#errADF ",
        b"#err",
        b"#ERRd001ADF PE  ",
        b"#ERRADF ",
    ] {
        assert!(
            img_events(&img_reply(0, bad)).is_err(),
            "{}",
            String::from_utf8_lossy(bad)
        );
    }
    // Items after the first two are tolerated.
    assert_eq!(
        img_events(&img_reply(0, b"#errADF PE  d001")).unwrap(),
        [err_event(b"ADF ", b"PE  ")]
    );
}

#[test]
fn derived_img_malformed_replies() {
    assert!(matches!(
        parse_img_reply(STAT_HEAD),
        Err(TokenError::UnexpectedReply {
            expected: [b'I', b'M', b'G', b' '],
            found: [b'S', b'T', b'A', b'T']
        })
    ));
    assert!(matches!(
        parse_img_reply(b"IMG x00"),
        Err(TokenError::TruncatedHead { have: 7 })
    ));
    // pst/pen with too few numbers, wrong item kinds, negative sizes.
    for toks in [
        &b"#psti0002550i0000010"[..],
        b"#pstADF ",
        b"#pst",
        b"#peni0002550",
        b"#peni-000001i0000001",
        b"#typIM",
        b"#typIMGC",
        b"#typ",
        b"#lftADF ",
        b"#lft",
        b"#atn",
    ] {
        assert!(
            img_events(&img_reply(0, toks)).is_err(),
            "{}",
            String::from_utf8_lossy(toks)
        );
    }
}

#[test]
fn img_rejections_that_stay_errors() {
    // Decided not to change: unpadded codes, `i+`, short pst/pen, junk before
    // the first token.
    for toks in [
        &b"#atnCAN"[..],
        b"#lfti+000001",
        b"#pstd001d000",
        b"#pend001",
        b"junk#lftd001",
    ] {
        assert!(
            img_events(&img_reply(0, toks)).is_err(),
            "{}",
            String::from_utf8_lossy(toks)
        );
    }
}

// ---------------------------------------------------------------------------
// PARA builder
// ---------------------------------------------------------------------------

#[test]
fn para_matches_the_prototype_string_for_300_dpi_q95_native_jpeg() {
    // scan.ts: `#ADFDPLXSKEWCRP #COLC024#FMTJPG #JPGd095` + res + `#BSZi1048576#ACQ`
    // + pad(0) pad(0) pad(8.5*300) pad(14*300).
    let want: &[u8] = b"#ADFDPLXSKEWCRP #COLC024#FMTJPG #JPGd095#RSMd300#RSSd300#BSZi1048576#ACQi0000000i0000000i0002550i0004200";
    let p = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    assert_eq!(build_para(&p).unwrap(), want);
}

#[test]
fn para_raw_format_and_high_resolution_forms() {
    let p = ParaParams::us_legal(300, ImageFormat::Raw);
    assert_eq!(
        build_para(&p).unwrap(),
        b"#ADFDPLXSKEWCRP #COLC024#FMTRAW #RSMd300#RSSd300#BSZi1048576#ACQi0000000i0000000i0002550i0004200"
    );
    // The prototype switches to `i` + 7 digits above 999 dpi.
    let p = ParaParams::us_legal(1200, ImageFormat::Raw);
    let s = build_para(&p).unwrap();
    assert!(
        s.windows(24).any(|w| w == b"#RSMi0001200#RSSi0001200"),
        "{}",
        String::from_utf8_lossy(&s)
    );
    // 8.5 in at 75 dpi is 637.5 px; the prototype's Math.round gives 638.
    let p = ParaParams::us_legal(75, ImageFormat::Raw);
    assert_eq!(p.area.width, 638);
    assert_eq!(p.area.height, 1050);
    assert_eq!(ParaParams::us_legal(600, ImageFormat::Raw).area.width, 5100);
    assert_eq!(
        ParaParams::us_legal(600, ImageFormat::Raw).area.height,
        8400
    );
}

#[test]
fn para_output_tokenizes_back() {
    let p = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    let s = build_para(&p).unwrap();
    assert_eq!(
        names(&s),
        ["ADF", "COL", "FMT", "JPG", "RSM", "RSS", "BSZ", "ACQ"]
    );
    let toks = all_tokens(&s).unwrap();
    assert_eq!(
        token_items(&toks, b"ADF", 0),
        [
            Item::Code(*b"DPLX"),
            Item::Code(*b"SKEW"),
            Item::Code(*b"CRP ")
        ]
    );
    assert_eq!(token_items(&toks, b"JPG", 0), [Item::Decimal(95)]);
    assert_eq!(
        token_items(&toks, b"ACQ", 0),
        [Item::Int(0), Item::Int(0), Item::Int(2550), Item::Int(4200)]
    );
}

#[test]
fn para_leaves_out_the_correction_flags_that_are_off_and_stays_well_formed() {
    let tail: &[u8] =
        b"#COLC024#FMTJPG #JPGd095#RSMd300#RSSd300#BSZi1048576#ACQi0000000i0000000i0002550i0004200";
    let base = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    for (skew, crop, head, codes) in [
        (
            true,
            true,
            &b"#ADFDPLXSKEWCRP "[..],
            vec![*b"DPLX", *b"SKEW", *b"CRP "],
        ),
        (true, false, &b"#ADFDPLXSKEW"[..], vec![*b"DPLX", *b"SKEW"]),
        (false, true, &b"#ADFDPLXCRP "[..], vec![*b"DPLX", *b"CRP "]),
        (false, false, &b"#ADFDPLX"[..], vec![*b"DPLX"]),
    ] {
        let s = build_para(&ParaParams {
            skew,
            crop,
            ..base.clone()
        })
        .unwrap();
        assert_eq!(s, [head, tail].concat(), "skew {skew}, crop {crop}");
        // The same bytes read back as the same tokens, whatever is absent.
        assert_eq!(
            names(&s),
            ["ADF", "COL", "FMT", "JPG", "RSM", "RSS", "BSZ", "ACQ"]
        );
        let toks = all_tokens(&s).unwrap();
        let want: Vec<Item> = codes.into_iter().map(Item::Code).collect();
        assert_eq!(token_items(&toks, b"ADF", 0), want);
        // The acquisition area does not depend on the flags.
        assert_eq!(
            token_items(&toks, b"ACQ", 0),
            [Item::Int(0), Item::Int(0), Item::Int(2550), Item::Int(4200)]
        );
    }
    // The prototype's choice stays both on.
    assert!(base.skew && base.crop);
}

#[test]
fn para_carries_a_non_default_jpeg_quality_as_three_digits() {
    for (quality, token) in [(1, "#JPGd001"), (80, "#JPGd080"), (100, "#JPGd100")] {
        let p = ParaParams::us_legal(300, ImageFormat::Jpeg { quality });
        let s = build_para(&p).unwrap();
        assert_eq!(
            String::from_utf8(s.clone()).unwrap(),
            format!(
                "#ADFDPLXSKEWCRP #COLC024#FMTJPG {token}#RSMd300#RSSd300#BSZi1048576\
                 #ACQi0000000i0000000i0002550i0004200"
            )
        );
        let toks = all_tokens(&s).unwrap();
        assert_eq!(token_items(&toks, b"JPG", 0), [Item::Decimal(quality)]);
    }
}

#[test]
fn para_puts_extra_adf_codes_in_the_adf_run_and_extra_tokens_after_acq() {
    let base = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    // Nothing extra: the prototype's bytes.
    assert_eq!(
        build_para(&base).unwrap(),
        b"#ADFDPLXSKEWCRP #COLC024#FMTJPG #JPGd095#RSMd300#RSSd300#BSZi1048576\
          #ACQi0000000i0000000i0002550i0004200"
    );
    let p = ParaParams {
        adf_flags: vec![*b"PEDT", *b"LDF "],
        extra: b"#PAGd000#LAMOFF #eDCOFF ".to_vec(),
        ..base.clone()
    };
    let s = build_para(&p).unwrap();
    assert_eq!(
        s,
        b"#ADFDPLXSKEWCRP PEDTLDF #COLC024#FMTJPG #JPGd095#RSMd300#RSSd300#BSZi1048576\
          #ACQi0000000i0000000i0002550i0004200#PAGd000#LAMOFF #eDCOFF "
    );
    // It reads back as tokens: the codes in the ADF run, the extras whole.
    assert_eq!(
        names(&s),
        [
            "ADF", "COL", "FMT", "JPG", "RSM", "RSS", "BSZ", "ACQ", "PAG", "LAM", "eDC"
        ]
    );
    let toks = all_tokens(&s).unwrap();
    assert_eq!(
        token_items(&toks, b"ADF", 0),
        [
            Item::Code(*b"DPLX"),
            Item::Code(*b"SKEW"),
            Item::Code(*b"CRP "),
            Item::Code(*b"PEDT"),
            Item::Code(*b"LDF ")
        ]
    );
    assert_eq!(token_items(&toks, b"PAG", 0), [Item::Decimal(0)]);
    assert_eq!(token_items(&toks, b"LAM", 0), [Item::Code(*b"OFF ")]);
    // The codes follow whatever correction flags are on.
    let uncorrected = ParaParams {
        skew: false,
        crop: false,
        adf_flags: vec![*b"PEDT"],
        ..base
    };
    assert!(
        build_para(&uncorrected)
            .unwrap()
            .starts_with(b"#ADFDPLXPEDT#COLC024")
    );
}

#[test]
fn para_refuses_extra_codes_and_tokens_that_would_break_the_request() {
    let base = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    for code in [
        *b"#PAG",
        *b"DPLX",
        *b"SKEW",
        *b"CRP ",
        *b"AB\nC",
        [b'A', b'B', b'C', 0xff],
    ] {
        assert!(check_adf_flag(code).is_err(), "{code:?}");
        let p = ParaParams {
            adf_flags: vec![code],
            ..base.clone()
        };
        assert_eq!(
            build_para(&p),
            Err(TokenError::ValueOutOfRange { field: "adf flag" }),
            "{code:?}"
        );
    }
    for code in [*b"PEDT", *b"LDF ", *b"FAST", *b"DFL1"] {
        assert_eq!(check_adf_flag(code), Ok(()), "{code:?}");
    }
    let nine = ParaParams {
        adf_flags: vec![*b"PEDT"; MAX_ADF_FLAGS + 1],
        ..base.clone()
    };
    assert!(build_para(&nine).is_err());
    for extra in [
        &b"PAGd000"[..],
        b"#PA",
        b"#PAGd000#",
        b"#P-Gd000",
        b"#ACQi0000000",
        b"#BSZi0065536",
        b"#PAGd000#PAGd002",
        b"#PAGd000\n",
        b"#PAG\xffd000",
    ] {
        assert!(check_para_extra(extra).is_err(), "{extra:?}");
        let p = ParaParams {
            extra: extra.to_vec(),
            ..base.clone()
        };
        assert_eq!(
            build_para(&p),
            Err(TokenError::ValueOutOfRange {
                field: "extra parameters"
            }),
            "{extra:?}"
        );
    }
    // 256 bytes: `#PAG` and 63 decimals of four bytes each is the longest.
    let longest = [b"#PAG".as_slice(), "d000".repeat(63).as_bytes()].concat();
    assert_eq!(longest.len(), MAX_PARA_EXTRA);
    assert_eq!(check_para_extra(&longest), Ok(()));
    let long = [longest.as_slice(), b" "].concat();
    assert!(check_para_extra(&long).unwrap_err().contains("longer than"));
    for extra in [
        &b""[..],
        b"#PAGd000",
        b"#QITOFF ",
        b"#eDCOFF #LAMOFF ",
        b"#AFM",
        b"#GMMUG18#LAMOFF #eDCOFF #PAGd000",
        b"#XYZi-000200x00000ffOFF ",
    ] {
        assert_eq!(check_para_extra(extra), Ok(()), "{extra:?}");
    }
}

#[test]
fn para_extra_values_must_decode_whole_within_their_own_token_and_never_as_a_blob() {
    let base = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    for extra in [
        // Truncated decimal, integer and hex.
        &b"#PAGd00"[..],
        b"#PAGd0",
        b"#PAGi000000",
        b"#PAGx000000",
        // Not digits.
        b"#PAGd0x0",
        b"#PAGdabc",
        b"#PAGi00000a0",
        // A blob prefix, even a short or well-sized one, takes in what follows.
        b"#FOOh008#PAGd000",
        b"#FOOh000",
        b"#FOOh001A",
        b"#FOOh008",
        b"#FOOOFF h008",
        // A good token cannot rescue a bad one after it.
        b"#PAGd000#FOOd0",
    ] {
        assert!(check_para_extra(extra).is_err(), "{extra:?}");
        let p = ParaParams {
            extra: extra.to_vec(),
            ..base.clone()
        };
        assert_eq!(
            build_para(&p),
            Err(TokenError::ValueOutOfRange {
                field: "extra parameters"
            }),
            "{extra:?}"
        );
    }
    assert!(check_para_extra(b"#FOOh001A").unwrap_err().contains("blob"));
    // Every good extra reads back, owned tokens first, extras whole after.
    for (extra, expected) in [
        (&b"#PAGd000"[..], vec![Item::Decimal(0)]),
        (b"#PAGd000d001", vec![Item::Decimal(0), Item::Decimal(1)]),
        (b"#PAGi-000200", vec![Item::Int(-200)]),
        (b"#PAGx00000ff", vec![Item::Hex(255)]),
        (b"#PAGOFF ", vec![Item::Code(*b"OFF ")]),
    ] {
        let p = ParaParams {
            extra: extra.to_vec(),
            ..base.clone()
        };
        let s = build_para(&p).unwrap();
        let toks = all_tokens(&s).unwrap();
        assert_eq!(toks.len(), 9);
        assert_eq!(toks[8].name, *b"PAG");
        assert_eq!(token_items(&toks, b"PAG", 0), expected, "{extra:?}");
        assert_eq!(toks[7].name, *b"ACQ");
        assert_eq!(token_items(&toks, b"ACQ", 0).len(), 4);
    }
}

#[test]
fn adf_codes_must_be_plain_codes_so_none_reads_as_a_number_or_blob() {
    let base = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    // Printable and without '#', but under the item grammar these start a
    // blob or a number and would swallow the following `#COLC024`.
    for code in [
        *b"h008", *b"i000", *b"d000", *b"x000", *b"pedt", *b"P DT", *b"1SCN", *b"    ", *b"PeDT",
        *b"PE-T",
    ] {
        assert!(check_adf_flag(code).is_err(), "{code:?}");
        let p = ParaParams {
            adf_flags: vec![code],
            ..base.clone()
        };
        assert_eq!(
            build_para(&p),
            Err(TokenError::ValueOutOfRange { field: "adf flag" }),
            "{code:?}"
        );
    }
    for code in [*b"PEDT", *b"LDF ", *b"AB  ", *b"A1B2", *b"A   "] {
        assert_eq!(check_adf_flag(code), Ok(()), "{code:?}");
        let p = ParaParams {
            adf_flags: vec![code],
            ..base.clone()
        };
        let s = build_para(&p).unwrap();
        let toks = all_tokens(&s).unwrap();
        assert_eq!(
            token_items(&toks, b"ADF", 0).last(),
            Some(&Item::Code(code)),
            "{code:?}"
        );
        assert_eq!(toks[1].name, *b"COL");
    }
}

#[test]
fn a_directly_built_request_refuses_a_code_given_twice() {
    let base = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    let twice = ParaParams {
        adf_flags: vec![*b"PEDT", *b"LDF ", *b"PEDT"],
        ..base.clone()
    };
    assert_eq!(
        build_para(&twice),
        Err(TokenError::ValueOutOfRange { field: "adf flag" })
    );
    assert!(
        check_adf_flags(&twice.adf_flags)
            .unwrap_err()
            .contains("twice")
    );
    let once = ParaParams {
        adf_flags: vec![*b"PEDT", *b"LDF "],
        ..base
    };
    assert!(build_para(&once).is_ok());
}

#[test]
fn para_rejects_out_of_range_values() {
    let ok = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    for q in [0, 101, 999, 1000] {
        let p = ParaParams {
            format: ImageFormat::Jpeg { quality: q },
            ..ok.clone()
        };
        assert!(
            matches!(build_para(&p), Err(TokenError::ValueOutOfRange { .. })),
            "q={q}"
        );
    }
    for q in [1, 100] {
        let p = ParaParams {
            format: ImageFormat::Jpeg { quality: q },
            ..ok.clone()
        };
        assert!(build_para(&p).is_ok());
    }
    for p in [
        ParaParams {
            dpi: 0,
            ..ok.clone()
        },
        ParaParams {
            dpi: 10_000_000,
            ..ok.clone()
        },
        ParaParams {
            block_size: 10_000_000,
            ..ok.clone()
        },
        ParaParams {
            area: AcquisitionArea {
                width: 10_000_000,
                ..ok.area
            },
            ..ok.clone()
        },
    ] {
        assert!(matches!(
            build_para(&p),
            Err(TokenError::ValueOutOfRange { .. })
        ));
    }
    // Absurd dpi must not overflow while computing the default area.
    let _ = ParaParams::us_legal(u32::MAX, ImageFormat::Raw);
}

// ---------------------------------------------------------------------------
// Never panic
// ---------------------------------------------------------------------------

fn exercise(buf: &[u8]) {
    let _ = parse_head(buf);
    let _ = parse_reply(buf);
    if let Ok(r) = parse_img_reply(buf) {
        let _ = r.events().count();
    }
    let _ = first_stat_error(buf);
    for t in Tokens::new(buf).flatten() {
        let _ = t.value.items().count();
    }
    if let Ok(r) = parse_reply(buf) {
        let _ = r.tokens().count();
    }
}

#[test]
fn arbitrary_truncations_and_mutations_never_panic() {
    let (resa, _) = resa_body();
    let mut img = img_reply(0x1000, b"#typIMGA#psti0002550i0000010i0004200");
    img.extend_from_slice(b"#errADF PJ  #atnCAN #lftd000");
    for fixture in [
        STAT_HEAD, STAT_DATA, INFO_HEAD, INFO_DATA, CAPA_HEAD, CAPA_DATA, &resa, &img,
    ] {
        for n in 0..=fixture.len() {
            exercise(&fixture[..n]);
        }
        for i in 0..fixture.len() {
            for b in [0u8, b'#', 0xff, b'h', b'd', b'i', b'x', b'-', b'0'] {
                let mut m = fixture.to_vec();
                m[i] = b;
                exercise(&m);
            }
        }
    }
}

#[test]
fn pseudo_random_garbage_never_panics() {
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    // Bias towards the bytes the parser cares about.
    let alphabet = *b"#\0dixh0123456789abcDEF-ADFPE ";
    for _ in 0..2000 {
        let len = usize::try_from(next() % 80).unwrap();
        let buf: Vec<u8> = (0..len)
            .map(|_| {
                let r = next();
                if r & 1 == 0 {
                    alphabet[usize::try_from((r >> 8) % alphabet.len() as u64).unwrap()]
                } else {
                    u8::try_from((r >> 16) & 0xff).unwrap()
                }
            })
            .collect();
        exercise(&buf);
    }
}
