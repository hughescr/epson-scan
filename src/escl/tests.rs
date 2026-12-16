//! The eSCL status parser (from XML fixtures built from the element names in
//! `DESIGN.md`: `<pwg:State>`, `<scan:AdfState>`), the token sanitiser and
//! the certificate pin file.

use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;

use super::parse::{MAX_BODY, parse_status};
use super::pin::{PinFile, to_hex};
use super::{
    AdfFault, AdfState, EsclStatus, MAX_TOKEN_CHARS, ParseError, PwgState, sanitise_token,
};
use crate::testdir::Scratch;
use crate::trigger::Feeder;

/// The document as the ES-C320W sends it with an empty feeder (the design's
/// observed values), in the usual layout.
const OBSERVED_EMPTY: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<scan:ScannerStatus xmlns:pwg="http://www.pwg.org/schemas/2010/12/sm" xmlns:scan="http://schemas.hp.com/imaging/escl/2011/05/03" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <pwg:Version>2.9</pwg:Version>
  <pwg:State>Idle</pwg:State>
  <scan:AdfState>ScannerAdfEmpty</scan:AdfState>
</scan:ScannerStatus>
"#;

fn doc(state: &str, adf: &str) -> String {
    format!(
        "<scan:ScannerStatus xmlns:pwg=\"p\" xmlns:scan=\"s\"><pwg:Version>2.9</pwg:Version>\
         <pwg:State>{state}</pwg:State><scan:AdfState>{adf}</scan:AdfState></scan:ScannerStatus>"
    )
}

fn status(xml: &str) -> EsclStatus {
    parse_status(xml.as_bytes()).unwrap_or_else(|e| panic!("{e}: {xml}"))
}

fn adf(xml: &str) -> AdfState {
    status(xml).adf
}

// ---- parsing: the values ---------------------------------------------------------------

#[test]
fn the_observed_empty_feeder_reply_parses() {
    assert_eq!(
        status(OBSERVED_EMPTY),
        EsclStatus {
            state: PwgState::Idle,
            adf: AdfState::Empty
        }
    );
}

#[test]
fn the_expected_loaded_value_is_loaded() {
    let s = status(&doc("Idle", "ScannerAdfLoaded"));
    assert_eq!(s.adf, AdfState::Loaded);
    assert_eq!(s.adf.feeder(), Some(Feeder::Loaded));
    assert_eq!(AdfState::Empty.feeder(), Some(Feeder::Empty));
}

#[test]
fn every_pwg_state_is_known_and_others_keep_their_token() {
    for (token, want) in [
        ("Idle", PwgState::Idle),
        ("Processing", PwgState::Processing),
        ("Testing", PwgState::Testing),
        ("Stopped", PwgState::Stopped),
        ("Down", PwgState::Down),
        ("Napping", PwgState::Unknown("Napping".to_owned())),
    ] {
        let got = status(&doc(token, "ScannerAdfEmpty")).state;
        assert_eq!(got, want);
        assert_eq!(got.token(), token);
    }
}

#[test]
fn any_other_adf_value_is_unknown_with_its_literal_and_gives_no_reading() {
    for token in ["ScannerAdfFuture", "loaded", "scanneradfjam"] {
        let got = adf(&doc("Idle", token));
        assert_eq!(got, AdfState::Unknown(token.to_owned()));
        assert_eq!(got.feeder(), None, "{token}");
    }
}

#[test]
fn processing_is_a_known_state_that_gives_no_reading() {
    let got = adf(&doc("Idle", "ScannerAdfProcessing"));
    assert_eq!(got, AdfState::Processing);
    assert_eq!(got.feeder(), None);
}

#[test]
fn every_standard_fault_value_is_known_says_what_it_is_and_gives_no_reading() {
    for (token, want, says) in [
        ("ScannerAdfJam", AdfFault::Jam, "a paper jam in the feeder"),
        (
            "ScannerAdfMispick",
            AdfFault::Mispick,
            "that the feeder failed to pick up a sheet",
        ),
        (
            "ScannerAdfHatchOpen",
            AdfFault::HatchOpen,
            "that the feeder cover is open",
        ),
        (
            "ScannerAdfDuplexPageTooShort",
            AdfFault::DuplexPageTooShort,
            "that a sheet is too short for two-sided scanning",
        ),
        (
            "ScannerAdfDuplexPageTooLong",
            AdfFault::DuplexPageTooLong,
            "that a sheet is too long for two-sided scanning",
        ),
        (
            "ScannerAdfMultipickDetected",
            AdfFault::MultipickDetected,
            "that the feeder picked up more than one sheet at once",
        ),
        (
            "ScannerAdfInputTrayFailed",
            AdfFault::InputTrayFailed,
            "a fault in the feeder's input tray",
        ),
        (
            "ScannerAdfInputTrayOverloaded",
            AdfFault::InputTrayOverloaded,
            "that the feeder's input tray is overloaded",
        ),
    ] {
        let got = adf(&doc("Idle", token));
        assert_eq!(got, AdfState::Fault(want), "{token}");
        assert_eq!(got.feeder(), None, "{token}");
        assert_eq!(want.describe(), says, "{token}");
        assert_eq!(AdfFault::from_token(token), Some(want));
    }
    assert_eq!(AdfFault::from_token("ScannerAdfProcessing"), None);
    assert_eq!(AdfFault::from_token("ScannerAdfEmpty"), None);
}

#[test]
fn a_reply_without_an_adf_state_is_missing_not_empty() {
    let xml = "<scan:ScannerStatus><pwg:State>Idle</pwg:State></scan:ScannerStatus>";
    assert_eq!(adf(xml), AdfState::Missing);
    assert_eq!(AdfState::Missing.feeder(), None);
    // An element with no text has no token either.
    for empty in [
        "<scan:AdfState/>",
        "<scan:AdfState></scan:AdfState>",
        "<scan:AdfState>  </scan:AdfState>",
    ] {
        let xml =
            format!("<scan:ScannerStatus><pwg:State>Idle</pwg:State>{empty}</scan:ScannerStatus>");
        assert_eq!(adf(&xml), AdfState::Missing, "{empty}");
    }
}

// ---- parsing: layout and namespace variations --------------------------------------------

#[test]
fn whitespace_around_values_and_between_elements_does_not_matter() {
    let xml = "\r\n\t<scan:ScannerStatus>\r\n\r\n  <pwg:State>\n\t Idle \r\n</pwg:State>\n\
               <scan:AdfState>\n  ScannerAdfLoaded\n</scan:AdfState >\n</scan:ScannerStatus >\n\n";
    assert_eq!(
        status(xml),
        EsclStatus {
            state: PwgState::Idle,
            adf: AdfState::Loaded
        }
    );
}

#[test]
fn the_prefixes_are_not_significant_only_the_local_names() {
    for xml in [
        // Other prefixes.
        "<ns0:ScannerStatus xmlns:ns0=\"s\" xmlns:ns1=\"p\"><ns1:State>Idle</ns1:State>\
         <ns0:AdfState>ScannerAdfEmpty</ns0:AdfState></ns0:ScannerStatus>",
        // A default namespace, no prefixes at all.
        "<ScannerStatus xmlns=\"http://schemas.hp.com/imaging/escl/2011/05/03\"><State>Idle</State>\
         <AdfState>ScannerAdfEmpty</AdfState></ScannerStatus>",
        // Prefixes swapped between the two elements.
        "<a:ScannerStatus><b:State>Idle</b:State><c:AdfState>ScannerAdfEmpty</c:AdfState></a:ScannerStatus>",
    ] {
        assert_eq!(
            status(xml),
            EsclStatus {
                state: PwgState::Idle,
                adf: AdfState::Empty
            },
            "{xml}"
        );
    }
}

#[test]
fn element_order_attributes_comments_and_cdata_are_tolerated() {
    let xml = "<?xml version='1.0'?><!-- made by a scanner -->\
        <scan:ScannerStatus xmlns:scan='s' id=\"1\" note='a &gt; b'>\
        <scan:AdfState lang=\"en\" ><![CDATA[ScannerAdfLoaded]]></scan:AdfState>\
        <!-- <pwg:State>Down</pwg:State> -->\
        <pwg:State kind='x'>Processing</pwg:State></scan:ScannerStatus>";
    assert_eq!(
        status(xml),
        EsclStatus {
            state: PwgState::Processing,
            adf: AdfState::Loaded
        }
    );
}

#[test]
fn state_elements_deeper_in_the_document_are_not_the_scanners_state() {
    let xml = "<scan:ScannerStatus><pwg:State>Idle</pwg:State>\
        <scan:Jobs><pwg:JobInfo><pwg:State>Down</pwg:State>\
        <scan:AdfState>ScannerAdfJam</scan:AdfState></pwg:JobInfo></scan:Jobs>\
        <scan:AdfState>ScannerAdfEmpty</scan:AdfState></scan:ScannerStatus>";
    assert_eq!(
        status(xml),
        EsclStatus {
            state: PwgState::Idle,
            adf: AdfState::Empty
        }
    );
}

#[test]
fn a_hostile_value_is_sanitised_and_bounded() {
    let evil = format!("Jam\u{1b}[31m\nLine two{}", "x".repeat(500));
    let got = adf(&doc("Idle", &evil));
    let AdfState::Unknown(token) = got else {
        panic!("not unknown");
    };
    assert_eq!(token.chars().count(), MAX_TOKEN_CHARS);
    assert!(token.starts_with("Jam\\x1B[31m\\x0ALine two"), "{token}");
    assert!(token.ends_with("..."), "{token}");
    assert!(
        token.chars().all(|c| c.is_ascii_graphic() || c == ' '),
        "{token}"
    );
}

#[test]
fn untrusted_text_keeps_printable_ascii_escapes_the_rest_and_is_bounded() {
    assert_eq!(
        sanitise_token("ScannerAdf_Jam-2.1:x"),
        "ScannerAdf_Jam-2.1:x"
    );
    assert_eq!(
        sanitise_token("a b\u{e9}\u{1b}\"<\\"),
        "a b\\xC3\\xA9\\x1B\"<\\\\"
    );
    assert_eq!(
        crate::escl::render_untrusted("line\r\nnext"),
        "line\\x0D\\x0Anext"
    );
    let long = sanitise_token(&"y".repeat(100));
    assert_eq!(long.len(), MAX_TOKEN_CHARS);
    assert!(long.ends_with("..."));
    // Escapes are never cut in half.
    let escaped = crate::escl::render_untrusted(&"\n".repeat(30));
    assert!(escaped.len() <= MAX_TOKEN_CHARS);
    assert!(
        escaped.trim_end_matches("...").ends_with("\\x0A"),
        "{escaped}"
    );
    assert_eq!(sanitise_token(""), "");
}

// ---- parsing: malformed input -------------------------------------------------------------

#[test]
fn malformed_input_is_an_error_never_a_panic() {
    let cases: [(&[u8], ParseError); 15] = [
        (b"", ParseError::Empty),
        (b"  \r\n\t ", ParseError::Empty),
        (b"just some text", ParseError::Empty),
        (b"\xff\xfe\x00<\x00s\x00", ParseError::NotText),
        (b"<html><body>404 Not Found</body></html>", ParseError::WrongRoot),
        (b"<scan:ScannerStatus><pwg:State>Idle</pwg:State>", ParseError::Malformed),
        (b"<scan:ScannerStatus><pwg:State>Idle</scan:State></scan:ScannerStatus>", ParseError::Malformed),
        (b"<scan:ScannerStatus></pwg:State></scan:ScannerStatus>", ParseError::Malformed),
        (b"<scan:ScannerStatus><pwg:State", ParseError::Malformed),
        (b"<scan:ScannerStatus><pwg:State>Idle</pwg:State></scan:ScannerStatus><x>", ParseError::Malformed),
        (b"<scan:ScannerStatus/>", ParseError::MissingState),
        (b"<scan:ScannerStatus><scan:AdfState>ScannerAdfEmpty</scan:AdfState></scan:ScannerStatus>", ParseError::MissingState),
        (b"<!DOCTYPE x [<!ENTITY a \"b\">]><scan:ScannerStatus><pwg:State>Idle</pwg:State></scan:ScannerStatus>", ParseError::Doctype),
        (b"<scan:ScannerStatus><pwg:State>Idle<</pwg:State></scan:ScannerStatus>", ParseError::Malformed),
        (b"<scan:ScannerStatus><!-- never closed <pwg:State>Idle</pwg:State></scan:ScannerStatus>", ParseError::Malformed),
    ];
    for (input, want) in cases {
        assert_eq!(
            parse_status(input),
            Err(want),
            "{:?}",
            String::from_utf8_lossy(input)
        );
    }
}

#[test]
fn an_oversized_reply_is_refused_before_it_is_read() {
    let mut big = doc("Idle", "ScannerAdfEmpty").into_bytes();
    big.extend(std::iter::repeat_n(b' ', MAX_BODY));
    assert_eq!(parse_status(&big), Err(ParseError::TooLarge));
}

#[test]
fn deeply_nested_input_does_not_overflow_the_stack() {
    let mut xml = String::from("<scan:ScannerStatus>");
    for _ in 0..5000 {
        xml.push_str("<a>");
    }
    for _ in 0..5000 {
        xml.push_str("</a>");
    }
    xml.push_str("</scan:ScannerStatus>");
    assert!(parse_status(xml.as_bytes()).is_err());
}

#[test]
fn every_prefix_of_a_good_document_parses_or_errors_without_panicking() {
    let bytes = OBSERVED_EMPTY.as_bytes();
    let mut ok = 0;
    for end in 0..=bytes.len() {
        if parse_status(&bytes[..end]).is_ok() {
            ok += 1;
        }
    }
    // Only the whole document (and the whole without its trailing newline)
    // is a status document.
    assert!((1..=2).contains(&ok), "{ok}");
}

// ---- the pin file ------------------------------------------------------------------------------

#[test]
fn a_missing_pin_file_is_no_pin() {
    let dir = Scratch::new("pin-missing");
    assert_eq!(PinFile::new(&dir.path("pin.json")).load().unwrap(), None);
}

#[test]
fn a_stored_pin_loads_back_and_is_owner_only() {
    let dir = Scratch::new("pin-store");
    let path = dir.path("sub/pin.json");
    let pin = PinFile::new(&path);
    let fingerprint = [0xab_u8; 32];
    pin.store_new(&fingerprint).unwrap();
    assert_eq!(pin.load().unwrap(), Some(fingerprint));
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains(&to_hex(&fingerprint)), "{text}");
}

#[test]
fn a_pin_is_never_replaced() {
    let dir = Scratch::new("pin-twice");
    let pin = PinFile::new(&dir.path("pin.json"));
    pin.store_new(&[1; 32]).unwrap();
    let err = pin.store_new(&[2; 32]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(pin.load().unwrap(), Some([1; 32]));
}

#[test]
fn a_symlinked_pin_dangling_or_not_is_an_error_not_no_pin() {
    let dir = Scratch::new("pin-link");
    let real = PinFile::new(&dir.path("real/pin.json"));
    real.store_new(&[3; 32]).unwrap();
    let link = dir.path("pin.json");
    std::os::unix::fs::symlink(dir.path("real/pin.json"), &link).unwrap();
    let err = PinFile::new(&link).load().unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

    let dangling = dir.path("dangling.json");
    std::os::unix::fs::symlink(dir.path("nowhere.json"), &dangling).unwrap();
    let pin = PinFile::new(&dangling);
    assert_eq!(
        pin.load().unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );
    // Nor is a pin written through it.
    assert!(pin.store_new(&[4; 32]).is_err());
    assert!(!dir.path("nowhere.json").exists());
}

#[test]
fn a_pin_directory_others_can_write_to_is_refused() {
    let dir = Scratch::new("pin-dir");
    let pin = PinFile::new(&dir.path("pins/pin.json"));
    pin.store_new(&[5; 32]).unwrap();
    assert_eq!(
        fs::metadata(dir.path("pins")).unwrap().permissions().mode() & 0o777,
        0o700,
        "created owner-only"
    );
    fs::set_permissions(dir.path("pins"), fs::Permissions::from_mode(0o777)).unwrap();
    assert_eq!(
        pin.load().unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );
    fs::set_permissions(dir.path("pins"), fs::Permissions::from_mode(0o700)).unwrap();
}

#[test]
fn a_race_to_pin_the_same_certificate_is_not_an_error() {
    let dir = Scratch::new("pin-race");
    let pin = PinFile::new(&dir.path("pin.json"));
    assert_eq!(pin.store_new(&[6; 32]).unwrap(), super::pin::Stored::New);
    assert_eq!(pin.store_new(&[6; 32]).unwrap(), super::pin::Stored::Same);
    let leftovers: Vec<_> = fs::read_dir(dir.path("."))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn a_pin_file_that_is_not_a_pin_is_invalid_data_not_no_pin() {
    let dir = Scratch::new("pin-bad");
    for text in [
        "",
        "not json",
        "{}",
        "{\"version\":1,\"sha256\":\"abc\"}",
        "{\"version\":2,\"sha256\":\"00\"}",
    ] {
        let path = dir.path("pin.json");
        fs::write(&path, text).unwrap();
        let err = PinFile::new(&path).load().unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{text:?}");
    }
}

#[test]
fn hex_is_lower_case_and_64_digits() {
    let mut fingerprint = [0_u8; 32];
    fingerprint[0] = 0x0f;
    fingerprint[31] = 0xa0;
    let hex = to_hex(&fingerprint);
    assert_eq!(hex.len(), 64);
    assert!(hex.starts_with("0f00") && hex.ends_with("00a0"), "{hex}");
}
