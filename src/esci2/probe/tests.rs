// `assert!(x.is_empty())` reads better here than `assert_eq!(x, [])`.
#![allow(clippy::assert_is_empty)]

use super::*;
use crate::esci2::fixtures::{
    CAPA_DATA, CAPA_HEAD, FIN_HEAD, INFO_DATA, INFO_HEAD, STAT_DATA, STAT_HEAD,
};
use crate::esci2::frame::{TYPE_LOCK, TYPE_PASSTHROUGH, TYPE_UNLOCK};
use crate::esci2::testutil::{Fake, Handle, Step, ack, head64, hex, lock_granted, reply};
use crate::esci2::transcript::Replay;

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|s| (*s).to_string()).collect()
}

fn text(out: &[u8]) -> &str {
    std::str::from_utf8(out).unwrap()
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

#[test]
fn parse_args_takes_a_host() {
    assert_eq!(
        parse_args(&strings(&["scanner.local"])).unwrap(),
        ProbeArgs {
            host: "scanner.local".into(),
            record: None
        }
    );
}

#[test]
fn parse_args_takes_record_before_or_after_the_host() {
    let want = ProbeArgs {
        host: "10.0.0.5".into(),
        record: Some(PathBuf::from("t.txt")),
    };
    assert_eq!(
        parse_args(&strings(&["10.0.0.5", "--record", "t.txt"])).unwrap(),
        want
    );
    assert_eq!(
        parse_args(&strings(&["--record", "t.txt", "10.0.0.5"])).unwrap(),
        want
    );
    assert_eq!(
        parse_args(&strings(&["--record=t.txt", "10.0.0.5"])).unwrap(),
        want
    );
}

#[test]
fn parse_args_rejects_bad_usage() {
    for bad in [
        &[][..],
        &["--record"],
        &["--record", "t.txt"],
        &["a", "b"],
        &["a", "--bogus"],
        &["a", "--record", "x", "--record", "y"],
        &["--record="],
        &[""],
    ] {
        let err = parse_args(&strings(bad)).unwrap_err();
        assert!(err.contains("usage"), "{bad:?}: {err}");
    }
}

// ---------------------------------------------------------------------------
// Token formatting, against the recorded fixtures
// ---------------------------------------------------------------------------

fn format(data: &[u8]) -> String {
    let mut out = Vec::new();
    write_tokens(data, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn stat_fixture_formats_exactly() {
    assert_eq!(format(STAT_DATA), "  ERR 'ADF ' 'PE  '\n");
}

#[test]
fn empty_data_prints_a_placeholder() {
    assert_eq!(format(b""), "  (no tokens)\n");
}

#[test]
fn info_fixture_formats_every_kind_of_item() {
    let out = format(INFO_DATA);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 23, "{out}");
    for want in [
        "  ADF 'TYPE' 'FEED'",
        "  ADF 'DPLX' '1SCN'",
        "  ADF 'PREF'",
        "  ADF 'AREA' 850 1550",
        "  ADF 'OVSN' 0 0",
        "  IMX 65535 65535",
        "  PRD blob[8] 45 53 2d 43 33 32 30 57",
        "  PRV blob[17] 30 38 2e 31 30 2e 47 46 ...",
        "  S/N blob[16] 5a 5a 5a 5a 31 32 33 34 ...",
        "  DSZ 1536",
        "  AFM",
        "  DFM 100",
        "  EXI",
    ] {
        assert!(lines.contains(&want), "missing {want:?} in\n{out}");
    }
}

#[test]
fn capa_fixture_formats_negative_numbers_and_code_lists() {
    let out = format(CAPA_DATA);
    for want in [
        "  ADF 'RSMS' 'LIST' 200 300 600",
        "  RSM 'LIST' 50 75 100 150 200 240 300 360 400 600",
        "  CR2 'RANG' -200 200",
        "  LAM 'LIST' 'ON  ' 'OFF '",
        "  GMT 'LIST' 'RED ' 'GRN ' 'BLU ' 'MONO'",
        "  FMT 'LIST' 'JPG '",
    ] {
        assert!(out.lines().any(|l| l == want), "missing {want:?} in\n{out}");
    }
}

#[test]
fn hex_numbers_and_unprintable_code_bytes_are_readable() {
    assert_eq!(format(b"#ABCx000001f"), "  ABC 0x1f\n");
    assert_eq!(format(b"#ABC\x01\x02AB"), "  ABC '\\x01\\x02AB'\n");
}

#[test]
fn a_token_error_prints_what_came_before_then_fails() {
    let mut out = Vec::new();
    let err = write_tokens(b"#ADFTYPEFEED#BADd8", &mut out).unwrap_err();
    assert!(matches!(err, ProbeError::Token(_)), "{err:?}");
    let t = text(&out);
    assert!(t.starts_with("  ADF 'TYPE' 'FEED'\n"), "{t}");
    assert!(t.lines().last().unwrap().starts_with("  ! "), "{t}");
}

#[test]
fn an_output_failure_is_reported() {
    struct Closed;
    impl Write for Closed {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let err = write_tokens(STAT_DATA, &mut Closed).unwrap_err();
    assert!(matches!(err, ProbeError::Output(_)), "{err:?}");
}

// ---------------------------------------------------------------------------
// The probe session
// ---------------------------------------------------------------------------

/// What the real scanner says to lock, FS X, INFO, CAPA, STAT, FIN.
fn probe_script(stat_head: &[u8], stat_data: &[u8]) -> Vec<Step> {
    let mut steps = vec![Step::Reply(lock_granted()), Step::Reply(ack())];
    for (head, data) in [
        (INFO_HEAD, INFO_DATA),
        (CAPA_HEAD, CAPA_DATA),
        (stat_head, stat_data),
    ] {
        steps.push(Step::Reply(reply(head)));
        if !data.is_empty() {
            steps.push(Step::Reply(
                data.chunks(100).flat_map(reply).collect::<Vec<u8>>(),
            ));
        }
    }
    steps.push(Step::Reply(reply(FIN_HEAD)));
    steps.push(Step::Silent);
    steps
}

fn probe_fake() -> (Fake, Handle) {
    Fake::new(probe_script(STAT_HEAD, STAT_DATA))
}

#[test]
fn probe_prints_info_capa_and_stat_sections() {
    let (fake, _) = probe_fake();
    let mut out = Vec::new();
    run_probe(fake, &mut out).unwrap();
    let t = text(&out);
    let at = |s: &str| t.find(s).unwrap_or_else(|| panic!("no {s:?} in\n{t}"));
    assert!(at("INFO (304 bytes)\n") < at("CAPA (364 bytes)\n"));
    assert!(at("CAPA (364 bytes)\n") < at("STAT (12 bytes)\n"));
    assert!(t.ends_with("STAT (12 bytes)\n  ERR 'ADF ' 'PE  '\n"), "{t}");
    assert!(t.contains("\n  ADF 'AREA' 850 1550\n"), "{t}");
}

#[test]
fn probe_never_sends_para_or_trdt_and_closes_cleanly() {
    let (fake, handle) = probe_fake();
    run_probe(fake, &mut Vec::new()).unwrap();
    let requests = handle.requests();
    // lock, FS X, INFO + data, CAPA + data, STAT + data, FIN, unlock.
    assert_eq!(requests.len(), 10, "{requests:?}");
    assert_eq!(requests[0].0, TYPE_LOCK);
    assert_eq!(requests[9].0, TYPE_UNLOCK);
    let commands: Vec<&[u8]> = requests
        .iter()
        .filter(|(t, p)| *t == TYPE_PASSTHROUGH && p.len() == 20)
        .map(|(_, p)| &p[8..12])
        .collect();
    assert_eq!(commands, [b"INFO", b"CAPA", b"STAT", b"FIN "]);
    let sent = handle.written();
    for forbidden in [&b"PARA"[..], b"TRDT", b"IMG "] {
        assert!(!sent.windows(4).any(|w| w == forbidden));
    }
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn probe_with_a_clean_stat_prints_no_tokens() {
    let (fake, _) = Fake::new(probe_script(&head64("STAT", 0, b""), b""));
    let mut out = Vec::new();
    run_probe(fake, &mut out).unwrap();
    assert!(
        text(&out).ends_with("STAT (0 bytes)\n  (no tokens)\n"),
        "{}",
        text(&out)
    );
}

#[test]
fn probe_session_error_is_returned_after_a_clean_close_attempt() {
    let mut steps = vec![Step::Reply(lock_granted()), Step::Reply(ack())];
    steps.push(Step::ReplyThenEof(hex(
        "49 53 20 00 00 0c 00000040 0000 49",
    )));
    let (fake, handle) = Fake::new(steps);
    let mut out = Vec::new();
    let err = run_probe(fake, &mut out).unwrap_err();
    assert!(matches!(err, ProbeError::Session(_)), "{err:?}");
    assert!(out.is_empty());
    assert!(
        handle
            .written()
            .ends_with(&hex("49 53 21 01 00 0c 00000000 0000"))
    );
}

#[test]
fn probe_token_error_still_closes_the_session() {
    let bad = b"#ADFTYPE#BADd8";
    let head = head64("INFO", u32::try_from(bad.len()).unwrap(), b"");
    let mut steps = vec![Step::Reply(lock_granted()), Step::Reply(ack())];
    steps.push(Step::Reply(reply(&head)));
    steps.push(Step::Reply(reply(bad)));
    steps.push(Step::Reply(reply(FIN_HEAD)));
    steps.push(Step::Silent);
    let (fake, handle) = Fake::new(steps);
    let mut out = Vec::new();
    let err = run_probe(fake, &mut out).unwrap_err();
    assert!(matches!(err, ProbeError::Token(_)), "{err:?}");
    assert!(
        handle
            .written()
            .ends_with(&hex("49 53 21 01 00 0c 00000000 0000"))
    );
    assert_eq!(handle.steps_left(), 0);
}

// ---------------------------------------------------------------------------
// The command line
// ---------------------------------------------------------------------------

#[test]
fn run_with_a_bad_command_prints_usage_and_exits_two() {
    for args in [&["bogus"][..], &["probe"], &["probe", "a", "b"]] {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = run(&strings(args), &mut out, &mut err, |_| {
            Err::<Fake, _>(io::Error::other("must not connect"))
        });
        assert_eq!(code, 2, "{args:?}");
        assert!(out.is_empty());
        assert!(text(&err).contains("usage"), "{}", text(&err));
    }
}

#[test]
fn run_reports_a_connection_failure_and_exits_one() {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = run(
        &strings(&["probe", "no.such.host"]),
        &mut out,
        &mut err,
        |h| {
            assert_eq!(h, "no.such.host");
            Err::<Fake, _>(io::Error::from(io::ErrorKind::ConnectionRefused))
        },
    );
    assert_eq!(code, 1);
    assert!(out.is_empty());
    assert!(text(&err).contains("no.such.host"), "{}", text(&err));
}

#[test]
fn run_probe_command_succeeds_with_exit_zero() {
    let (fake, _) = probe_fake();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = run(
        &strings(&["probe", "scanner.local"]),
        &mut out,
        &mut err,
        |_| Ok(fake),
    );
    assert_eq!(code, 0, "{}", text(&err));
    assert!(err.is_empty());
    assert!(text(&out).contains("INFO (304 bytes)"));
}

#[test]
fn run_exits_one_when_the_session_fails() {
    let steps = vec![Step::Reply(lock_granted()), Step::Silent];
    let (fake, _) = Fake::new(steps);
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = run(&strings(&["probe", "h"]), &mut out, &mut err, |_| Ok(fake));
    assert_eq!(code, 1);
    assert!(!err.is_empty());
}

#[test]
fn run_with_record_writes_a_transcript_that_replays_to_the_same_output() {
    let path = std::env::temp_dir().join(format!("scand-probe-{}.txt", std::process::id()));
    let (fake, _) = probe_fake();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let args = strings(&["probe", "scanner.local", "--record", path.to_str().unwrap()]);
    let code = run(&args, &mut out, &mut err, |_| Ok(fake));
    assert_eq!(code, 0, "{}", text(&err));

    let transcript = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(transcript.starts_with('#'), "{transcript}");
    let mut replay = Replay::parse(&transcript).unwrap();
    let mut again = Vec::new();
    run_probe(&mut replay, &mut again).unwrap();
    replay.finish().unwrap();
    assert_eq!(again, out);
}

#[test]
fn run_with_an_unwritable_record_path_fails_before_connecting() {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let args = strings(&["probe", "h", "--record", "/nonexistent-dir/x/y.txt"]);
    let code = run(&args, &mut out, &mut err, |_| -> io::Result<Fake> {
        panic!("must not connect")
    });
    assert_eq!(code, 1);
    assert!(
        text(&err).contains("/nonexistent-dir/x/y.txt"),
        "{}",
        text(&err)
    );
}
