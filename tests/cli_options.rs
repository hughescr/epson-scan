//! Command-line options of `scand process` that need no filesystem or OCR.

use std::ffi::OsString;

use scand::pipeline::cli::parse_args;

fn args(list: &[&str]) -> Vec<OsString> {
    list.iter().map(OsString::from).collect()
}

fn parse(extra: &[&str]) -> Result<(), String> {
    let mut list = vec!["--out", "o.pdf"];
    list.extend_from_slice(extra);
    list.push("a.jpg");
    parse_args(&args(&list)).map(drop)
}

#[test]
fn b03_reader_timeout_takes_5_to_1800_seconds() {
    for ok in ["5", "120", "300", "1800"] {
        parse(&["--reader-timeout", ok]).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    for bad in ["4", "1801", "0", "-5", "x", "", "1e3", "5.5"] {
        let error = parse(&["--reader-timeout", bad]).expect_err(bad);
        assert!(error.contains("--reader-timeout"), "{bad}: {error}");
    }
    assert!(parse(&["--reader-timeout"]).is_err());
}

#[test]
fn the_engine_resolution_options_take_bounded_whole_numbers() {
    for ok in ["50", "200", "2400"] {
        parse(&["--paddle-max-dpi", ok]).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    for bad in ["49", "2401", "0", "x", "", "200.5", "-1"] {
        let error = parse(&["--paddle-max-dpi", bad]).expect_err(bad);
        assert!(error.contains("--paddle-max-dpi"), "{bad}: {error}");
    }
    for ok in ["200704", "4194304", "16777216"] {
        parse(&["--ovis-max-pixels", ok]).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    for bad in ["200703", "16777217", "0", "x", "4e6"] {
        let error = parse(&["--ovis-max-pixels", bad]).expect_err(bad);
        assert!(error.contains("--ovis-max-pixels"), "{bad}: {error}");
    }
    for option in ["--paddle-max-dpi", "--ovis-max-pixels", "--engine-dir"] {
        assert!(parse(&[option]).is_err(), "{option} without a value");
    }
    // Without an engine reader the engine directory is not looked at.
    parse(&["--engine-dir", "/nonexistent"]).unwrap();
}

#[test]
fn the_page_input_options_take_off_or_a_bounded_print_size() {
    for ok in ["0", "14", "16", "32"] {
        parse(&["--ovis-glyph-px", ok]).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    for bad in ["1", "13", "33", "-14", "x", "", "16.5", "1e1"] {
        let error = parse(&["--ovis-glyph-px", bad]).expect_err(bad);
        assert!(error.contains("--ovis-glyph-px"), "{bad}: {error}");
    }
    assert!(parse(&["--ovis-glyph-px"]).is_err());
    // A switch with no value, on its own or with the print size.
    parse(&["--ovis-compact"]).unwrap();
    parse(&["--ovis-compact", "--ovis-glyph-px", "16"]).unwrap();
}

#[test]
fn a06_allow_remote_readers_is_an_explicit_flag() {
    let spec = "openai:http://10.0.0.5:8080/v1#m";
    assert!(parse(&["--reader", spec]).is_err());
    parse(&["--allow-remote-readers", "--reader", spec]).unwrap();
    // Order does not matter: the flag may come after the reader.
    parse(&["--reader", spec, "--allow-remote-readers"]).unwrap();
}
