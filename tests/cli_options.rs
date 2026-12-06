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
fn a06_allow_remote_readers_is_an_explicit_flag() {
    let spec = "openai:http://10.0.0.5:8080/v1#m";
    assert!(parse(&["--reader", spec]).is_err());
    parse(&["--allow-remote-readers", "--reader", spec]).unwrap();
    // Order does not matter: the flag may come after the reader.
    parse(&["--reader", spec, "--allow-remote-readers"]).unwrap();
}
