// `assert!(x.is_empty())` reads better here than `assert_eq!(x, [])`.
#![allow(clippy::assert_is_empty)]

use super::*;
use crate::esci2::fixtures::{
    CAPA_DATA, CAPA_HEAD, FIN_HEAD, INFO_DATA, INFO_HEAD, STAT_DATA, STAT_HEAD,
};
use crate::esci2::frame::{
    MAX_PAYLOAD_LEN, TYPE_LOCK, TYPE_LOCK_REPLY, TYPE_PASSTHROUGH, TYPE_PASSTHROUGH_REPLY,
    TYPE_UNLOCK, decode_passthrough_header,
};
use crate::esci2::testutil::{
    Fake, Handle, Io, Step, ack, can_steps, empty_ack, frame_bytes, head64, hex, lock_granted,
    lock_refused, reply, to_hex, welcome,
};
use crate::esci2::token::{ImageFormat, TokenError};

// ---------------------------------------------------------------------------
// Literal wire bytes, written by hand (not produced by the codec).
// ---------------------------------------------------------------------------

/// Lock request: `IS`, type 2100, 000c, payload size 7, zero; SANE's payload.
const LOCK: &str = "49 53 21 00 00 0c 00000007 0000  01 a0 04 00 00 01 2c";
/// `FS X` passthrough: size 10 = 8 + 2; data header (len 2, reply 1); 1c 58.
const FS_X: &str = "49 53 20 00 00 0c 0000000a 0000  00000002 00000001  1c 58";
/// `FIN ` command, no payload: head is 12 bytes, reply length 0x40.
const FIN: &str =
    "49 53 20 00 00 0c 00000014 0000  0000000c 00000040  46 49 4e 20 78 30 30 30 30 30 30 30";
/// Unlock: type 2101, empty payload.
const UNLOCK: &str = "49 53 21 01 00 0c 00000000 0000";
/// `INFOx0000000` with reply length 64.
const INFO_CMD: &str =
    "49 53 20 00 00 0c 00000014 0000  0000000c 00000040  49 4e 46 4f 78 30 30 30 30 30 30 30";
/// Read of 0x130 = 304 bytes of data: empty payload, reply length 0x130.
const INFO_DATA_READ: &str = "49 53 20 00 00 0c 00000008 0000  00000000 00000130";
/// `PARAx0000003` head alone, reply length 0 (the empty ack frame follows).
const PARA3_HEAD: &str =
    "49 53 20 00 00 0c 00000014 0000  0000000c 00000000  50 41 52 41 78 30 30 30 30 30 30 33";
/// The 3-byte payload `ABC`, reply length 64.
const PARA3_PAYLOAD: &str = "49 53 20 00 00 0c 0000000b 0000  00000003 00000040  41 42 43";

fn open_steps() -> Vec<Step> {
    vec![Step::Reply(lock_granted()), Step::Reply(ack())]
}

fn fin_steps() -> Vec<Step> {
    vec![Step::Reply(reply(FIN_HEAD)), Step::Silent]
}

fn script(parts: &[Vec<Step>]) -> Vec<Step> {
    parts.concat()
}

/// A no-payload command whose reply head is `head` and data is `data`, the
/// data coming back as frames of at most `frame` bytes.
fn cmd_steps(head: &[u8], data: &[u8], frame: usize) -> Vec<Step> {
    let mut steps = vec![Step::Reply(reply(head))];
    if !data.is_empty() {
        steps.push(Step::Reply(
            data.chunks(frame).flat_map(reply).collect::<Vec<u8>>(),
        ));
    }
    steps
}

fn open(steps: Vec<Step>) -> (Session<Fake>, Handle) {
    let (fake, handle) = Fake::new(steps);
    (Session::open(fake).expect("open"), handle)
}

fn stat_ok() -> Vec<Step> {
    cmd_steps(&head64("STAT", 0, b""), b"", 1)
}

/// What the session wrote, one entry per request frame: `LOCK`, `UNLOCK`,
/// `FS X`, a command name (`STAT`, `FIN`, `IMG`, ...), `READ n` for a data
/// read of reply length `n`, `PAYLOAD n` for a command payload of `n` bytes.
fn sent(handle: &Handle) -> Vec<String> {
    handle
        .requests()
        .iter()
        .map(|(frame_type, payload)| match *frame_type {
            TYPE_LOCK => "LOCK".to_string(),
            TYPE_UNLOCK => "UNLOCK".to_string(),
            _ => {
                let header = decode_passthrough_header(payload).unwrap();
                let body = &payload[8..];
                if body == [0x1c, 0x58] {
                    "FS X".to_string()
                } else if body.is_empty() {
                    format!("READ {}", header.reply_len)
                } else if body.len() == 12 && body[4] == b'x' {
                    String::from_utf8_lossy(&body[..4]).trim_end().to_string()
                } else {
                    format!("PAYLOAD {}", body.len())
                }
            }
        })
        .collect()
}

/// The complete request sequence the session sent.
#[track_caller]
fn assert_sent(handle: &Handle, expected: &[&str]) {
    assert_eq!(sent(handle), expected, "{}", to_hex(&handle.written()));
}

/// As [`assert_sent`] for a scan: the fixed opening (lock, `FS X`, `STAT`,
/// `PARA` head and payload, `TRDT`) followed by `tail`.
#[track_caller]
fn assert_scan_sent(handle: &Handle, tail: &[&str]) {
    let para_len = build_para(&params()).unwrap().len();
    let mut expected: Vec<String> = ["LOCK", "FS X", "STAT", "PARA"]
        .iter()
        .map(ToString::to_string)
        .collect();
    expected.push(format!("PAYLOAD {para_len}"));
    expected.push("TRDT".to_string());
    expected.extend(tail.iter().map(ToString::to_string));
    assert_eq!(sent(handle), expected, "{}", to_hex(&handle.written()));
}

// ---------------------------------------------------------------------------
// Open and close
// ---------------------------------------------------------------------------

#[test]
fn open_writes_lock_then_fs_x_exactly() {
    let (session, handle) = open(open_steps());
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FS_X}")))
    );
    drop(session);
}

#[test]
fn open_reads_the_welcome_frame_first() {
    let (_session, handle) = open(open_steps());
    assert_eq!(handle.unread(), 0);
    // The whole welcome frame has been read before the first byte is written.
    let trace = handle.trace();
    let first_write = trace
        .iter()
        .position(|io| matches!(io, Io::Write(_)))
        .expect("the lock request was written");
    let read_before: usize = trace[..first_write]
        .iter()
        .map(|io| if let Io::Read(n) = io { *n } else { 0 })
        .sum();
    assert_eq!(read_before, welcome().len(), "{trace:?}");
}

#[test]
fn close_writes_fin_then_unlock_exactly() {
    let (session, handle) = open(script(&[open_steps(), fin_steps()]));
    session.close().expect("close");
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FS_X} {FIN} {UNLOCK}")))
    );
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn dropping_an_open_session_still_sends_fin_and_unlock() {
    let (session, handle) = open(script(&[open_steps(), fin_steps()]));
    drop(session);
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FS_X} {FIN} {UNLOCK}")))
    );
}

#[test]
fn close_reports_a_bad_fin_reply_but_still_unlocks() {
    let steps = script(&[
        open_steps(),
        vec![Step::Reply(reply(&head64("STAT", 0, b""))), Step::Silent],
    ]);
    let (session, handle) = open(steps);
    let err = session.close().unwrap_err();
    assert!(
        matches!(err, SessionError::Token(TokenError::UnexpectedReply { .. })),
        "{err:?}"
    );
    assert_sent(&handle, &["LOCK", "FS X", "FIN", "UNLOCK"]);
}

#[test]
fn lock_refused_is_an_error_and_nothing_more_is_sent() {
    let (fake, handle) = Fake::new(vec![Step::Reply(lock_refused())]);
    let err = Session::open(fake).err().expect("must fail");
    match err {
        SessionError::LockRefused { reply } => assert_eq!(reply, [0x15]),
        other => panic!("{other:?}"),
    }
    assert_eq!(to_hex(&handle.written()), to_hex(&hex(LOCK)));
}

#[test]
fn fs_x_refused_sends_fin_then_unlock() {
    // The lock is held and the scanner's mode is unknown: always FIN, unlock.
    let (fake, handle) = Fake::new(vec![
        Step::Reply(lock_granted()),
        Step::Reply(reply(&[0x15])),
        Step::Reply(reply(FIN_HEAD)),
        Step::Silent,
    ]);
    let err = Session::open(fake).err().expect("must fail");
    assert!(matches!(err, SessionError::Protocol(_)), "{err:?}");
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FS_X} {FIN} {UNLOCK}")))
    );
}

#[test]
fn a_missing_welcome_frame_is_tolerated_like_the_prototype() {
    let (fake, _handle) = Fake::with_initial(vec![], open_steps());
    assert!(Session::open(fake).is_ok());
}

#[test]
fn a_partial_welcome_frame_then_a_timeout_is_an_error() {
    let (fake, handle) = Fake::with_initial(welcome()[..5].to_vec(), open_steps());
    let err = Session::open(fake).err().expect("must fail");
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::TimedOut),
        "{err:?}"
    );
    assert!(handle.written().is_empty());
}

#[test]
fn a_closed_connection_instead_of_a_welcome_frame_is_an_error() {
    let (fake, handle) = Fake::with_initial(vec![], open_steps());
    handle.close_after_queue();
    let err = Session::open(fake).err().expect("must fail");
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof),
        "{err:?}"
    );
}

#[test]
fn a_bad_frame_magic_is_a_frame_error() {
    let (fake, _) = Fake::with_initial(b"XX0000000000".to_vec(), vec![]);
    let err = Session::open(fake).err().expect("must fail");
    assert!(matches!(err, SessionError::Frame(_)), "{err:?}");
}

// ---------------------------------------------------------------------------
// Command exchange
// ---------------------------------------------------------------------------

#[test]
fn command_without_payload_is_one_passthrough_then_a_data_read() {
    let steps = script(&[
        open_steps(),
        cmd_steps(INFO_HEAD, INFO_DATA, 1000),
        fin_steps(),
    ]);
    let (mut session, handle) = open(steps);
    let data = session.info().expect("info");
    assert_eq!(data, INFO_DATA);
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FS_X} {INFO_CMD} {INFO_DATA_READ}")))
    );
}

#[test]
fn command_with_payload_is_two_passthroughs() {
    let steps = script(&[
        open_steps(),
        vec![
            Step::Reply(empty_ack()),
            Step::Reply(reply(&head64("PARA", 0, b"#parOK  "))),
        ],
    ]);
    let (mut session, handle) = open(steps);
    let r = session.command("PARA", b"ABC").expect("command");
    assert_eq!(r.body.len(), 52);
    assert!(r.data.is_empty());
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FS_X} {PARA3_HEAD} {PARA3_PAYLOAD}")))
    );
}

#[test]
fn data_is_concatenated_across_frames_until_the_length_is_met() {
    let steps = script(&[
        open_steps(),
        cmd_steps(CAPA_HEAD, CAPA_DATA, 100),
        fin_steps(),
    ]);
    let (mut session, _handle) = open(steps);
    assert_eq!(session.capa().expect("capa"), CAPA_DATA);
}

#[test]
fn one_byte_reads_work() {
    let steps = script(&[
        open_steps(),
        cmd_steps(INFO_HEAD, INFO_DATA, 70),
        fin_steps(),
    ]);
    let (fake, handle) = Fake::new(steps);
    handle.read_chunk(1);
    let mut session = Session::open(fake).expect("open");
    assert_eq!(session.info().expect("info"), INFO_DATA);
}

#[test]
fn resa_returns_its_data_block() {
    let blob = b"#PRVh004\x00\x01#\x02";
    let head = head64("RESA", u32::try_from(blob.len()).unwrap(), b"");
    let steps = script(&[open_steps(), cmd_steps(&head, blob, 100), fin_steps()]);
    let (mut session, handle) = open(steps);
    assert_eq!(session.resa().expect("resa"), blob);
    // The command name goes out as `RESA`.
    let requests = handle.requests();
    assert_eq!(&requests[2].1[8..], b"RESAx0000000");
}

#[test]
fn a_reply_with_the_wrong_name_is_a_token_error_and_the_session_closes() {
    let steps = script(&[open_steps(), cmd_steps(INFO_HEAD, b"", 1), fin_steps()]);
    let (mut session, handle) = open(steps);
    let err = session.stat_data().unwrap_err();
    assert!(
        matches!(err, SessionError::Token(TokenError::UnexpectedReply { .. })),
        "{err:?}"
    );
    assert_sent(&handle, &["LOCK", "FS X", "STAT", "FIN", "UNLOCK"]);
}

#[test]
fn a_short_reply_is_a_token_error() {
    let steps = script(&[open_steps(), vec![Step::Reply(reply(b"STATx00"))]]);
    let (mut session, _) = open(steps);
    let err = session.stat_data().unwrap_err();
    assert!(
        matches!(
            err,
            SessionError::Token(TokenError::TruncatedHead { have: 7 })
        ),
        "{err:?}"
    );
}

#[test]
fn operations_after_an_error_report_closed_and_send_nothing() {
    let steps = script(&[open_steps(), cmd_steps(INFO_HEAD, b"", 1), fin_steps()]);
    let (mut session, handle) = open(steps);
    assert!(session.stat_data().is_err());
    let before = handle.written();
    assert!(matches!(session.stat(), Err(SessionError::Closed)));
    assert!(matches!(session.info(), Err(SessionError::Closed)));
    assert_eq!(handle.written(), before);
    session.close().expect("nothing left to close");
    assert_eq!(handle.written(), before);
}

// ---------------------------------------------------------------------------
// STAT
// ---------------------------------------------------------------------------

#[test]
fn stat_returns_device_errors_from_the_data_block() {
    let steps = script(&[
        open_steps(),
        cmd_steps(STAT_HEAD, STAT_DATA, 100),
        fin_steps(),
    ]);
    let (mut session, _) = open(steps);
    let errors = session.stat().expect("stat");
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].part, *b"ADF ");
    assert!(errors[0].is_paper_empty());
}

#[test]
fn stat_without_data_has_no_errors() {
    let steps = script(&[open_steps(), stat_ok(), fin_steps()]);
    let (mut session, _) = open(steps);
    assert!(session.stat().expect("stat").is_empty());
}

#[test]
fn stat_data_is_the_raw_block() {
    let steps = script(&[
        open_steps(),
        cmd_steps(STAT_HEAD, STAT_DATA, 100),
        fin_steps(),
    ]);
    let (mut session, _) = open(steps);
    assert_eq!(session.stat_data().expect("stat"), STAT_DATA);
}

// ---------------------------------------------------------------------------
// Declared lengths are budgeted
// ---------------------------------------------------------------------------

#[test]
fn a_declared_data_length_over_the_budget_is_a_protocol_error() {
    let over = u32::try_from(MAX_PAYLOAD_LEN + 1).unwrap();
    let steps = script(&[
        open_steps(),
        cmd_steps(&head64("INFO", over, b""), b"", 1),
        fin_steps(),
    ]);
    let (mut session, handle) = open(steps);
    let err = session.info().unwrap_err();
    assert!(matches!(err, SessionError::Protocol(_)), "{err:?}");
    // The data read was never even requested; the session closed instead.
    assert_sent(&handle, &["LOCK", "FS X", "INFO", "FIN", "UNLOCK"]);
}

#[test]
fn a_frame_larger_than_the_codec_budget_is_a_frame_error() {
    let mut huge = hex("49 53 20 00 00 0c 01000001 0000");
    huge.extend_from_slice(&[0; 16]);
    let steps = script(&[open_steps(), vec![Step::Reply(huge)]]);
    let (mut session, _) = open(steps);
    let err = session.stat_data().unwrap_err();
    assert!(
        matches!(err, SessionError::Frame(FrameError::PayloadTooLarge { .. })),
        "{err:?}"
    );
}

#[test]
fn more_data_than_declared_is_a_protocol_error() {
    let head = head64("INFO", 4, b"");
    let steps = script(&[
        open_steps(),
        vec![Step::Reply(reply(&head)), Step::Reply(reply(b"123456"))],
        fin_steps(),
    ]);
    let (mut session, _) = open(steps);
    let err = session.info().unwrap_err();
    assert!(matches!(err, SessionError::Protocol(_)), "{err:?}");
}

#[test]
fn a_run_of_empty_data_frames_is_a_protocol_error_not_a_spin() {
    let head = head64("INFO", 4, b"");
    let empties: Vec<u8> = (0..64).flat_map(|_| empty_ack()).collect();
    let steps = script(&[
        open_steps(),
        vec![Step::Reply(reply(&head)), Step::Reply(empties)],
        fin_steps(),
    ]);
    let (mut session, _) = open(steps);
    let err = session.info().unwrap_err();
    assert!(matches!(err, SessionError::Protocol(_)), "{err:?}");
}

#[test]
fn a_few_empty_data_frames_are_tolerated() {
    let head = head64("INFO", 4, b"");
    let mut frames = empty_ack();
    frames.extend(reply(b"1234"));
    let steps = script(&[
        open_steps(),
        vec![Step::Reply(reply(&head)), Step::Reply(frames)],
    ]);
    let (mut session, _) = open(steps);
    assert_eq!(session.info().expect("info"), b"1234");
}

// ---------------------------------------------------------------------------
// The scanner hanging up
// ---------------------------------------------------------------------------

#[test]
fn eof_in_the_middle_of_a_frame_is_an_error_not_a_hang_and_unlock_is_still_sent() {
    // The reply frame header promises 64 bytes; 20 arrive, then the
    // connection closes.
    let mut cut = hex("49 53 20 00 00 0c 00000040 0000");
    cut.extend_from_slice(&head64("STAT", 0, b"")[..20]);
    let steps = script(&[open_steps(), vec![Step::ReplyThenEof(cut)]]);
    let (mut session, handle) = open(steps);
    let err = session.stat_data().unwrap_err();
    // The first error (the truncated read) is the one reported.
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof),
        "{err:?}"
    );
    assert_sent(&handle, &["LOCK", "FS X", "STAT", "FIN", "UNLOCK"]);
}

#[test]
fn eof_in_the_middle_of_a_header_is_an_error() {
    let steps = script(&[open_steps(), vec![Step::ReplyThenEof(hex("49 53 20"))]]);
    let (mut session, _) = open(steps);
    let err = session.stat_data().unwrap_err();
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof),
        "{err:?}"
    );
}

#[test]
fn eof_in_the_middle_of_a_command_data_block_is_an_error() {
    let head = head64("INFO", 10, b"");
    let steps = script(&[
        open_steps(),
        vec![
            Step::Reply(reply(&head)),
            Step::ReplyThenEof(reply(b"1234")),
        ],
    ]);
    let (mut session, handle) = open(steps);
    // One complete 4-byte frame then EOF with 6 bytes still owed.
    let err = session.info().unwrap_err();
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof),
        "{err:?}"
    );
    assert_sent(
        &handle,
        &["LOCK", "FS X", "INFO", "READ 10", "FIN", "UNLOCK"],
    );
}

#[test]
fn a_read_timeout_surfaces_as_an_io_error() {
    let steps = script(&[open_steps(), vec![Step::Silent]]);
    let (mut session, _) = open(steps);
    let err = session.stat_data().unwrap_err();
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::TimedOut),
        "{err:?}"
    );
}

// ---------------------------------------------------------------------------
// PARA reply check (the prototype's regular expression)
// ---------------------------------------------------------------------------

#[test]
fn para_reply_check_follows_the_prototype() {
    // Accepted: a plain OK, nothing at all, filler only, and an exact `#parOK`
    // even beside an error token (the prototype lets `#parOK` win).
    for ok in [
        &b"#parOK  "[..],
        b"",
        b"#---#---",
        b"#parOK  #errADF PE  ",
        b"#parOK",
        b"#pa",
    ] {
        assert!(
            !para_reply_rejected(ok),
            "{:?}",
            String::from_utf8_lossy(ok)
        );
    }
    // Rejected: any `#par` not followed by OK, any `#err`, any FAIL, matched
    // without regard to case (the prototype's `i` flag).
    for bad in [
        &b"#parNG  "[..],
        b"#par",
        b"#errADF PE  ",
        b"#ERRADF PE  ",
        b"xxFAILxx",
        b"fail",
        b"#PARNG  ",
        b"#parok  #parNG",
    ] {
        assert!(
            para_reply_rejected(bad),
            "{:?}",
            String::from_utf8_lossy(bad)
        );
    }
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------

fn params() -> ParaParams {
    ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 })
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Start(Side, u32, u32, u32),
    Data(Side, Vec<u8>),
    End(Side, u32, u32),
}

/// A sink method that fails (with "disk full") instead of recording its call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FailAt {
    Started,
    Data,
    Ended,
}

#[derive(Default)]
struct Log {
    calls: Vec<Call>,
    fail_at: Option<FailAt>,
}

impl Log {
    fn failing(at: FailAt) -> Self {
        Log {
            calls: Vec::new(),
            fail_at: Some(at),
        }
    }
}

impl ScanSink for Log {
    fn side_started(&mut self, side: Side, p: PageStart) -> io::Result<()> {
        if self.fail_at == Some(FailAt::Started) {
            return Err(io::Error::other("disk full"));
        }
        self.calls
            .push(Call::Start(side, p.width, p.padding, p.height_estimate));
        Ok(())
    }
    fn data(&mut self, side: Side, chunk: &[u8]) -> io::Result<()> {
        if self.fail_at == Some(FailAt::Data) {
            return Err(io::Error::other("disk full"));
        }
        self.calls.push(Call::Data(side, chunk.to_vec()));
        Ok(())
    }
    fn side_ended(&mut self, side: Side, p: PageEnd) -> io::Result<()> {
        if self.fail_at == Some(FailAt::Ended) {
            return Err(io::Error::other("disk full"));
        }
        self.calls.push(Call::End(side, p.width, p.height));
        Ok(())
    }
}

fn start(side: Side) -> Call {
    Call::Start(side, 850, 10, 155)
}
fn data(side: Side, bytes: &[u8]) -> Call {
    Call::Data(side, bytes.to_vec())
}
fn end(side: Side) -> Call {
    Call::End(side, 850, 155)
}

/// STAT (clean), PARA (ok) and TRDT replies.
fn scan_prefix() -> Vec<Step> {
    script(&[
        open_steps(),
        stat_ok(),
        vec![
            Step::Reply(empty_ack()),
            Step::Reply(reply(&head64("PARA", 0, b"#parOK  "))),
        ],
        cmd_steps(&head64("TRDT", 0, b""), b"", 1),
    ])
}

/// One `IMG ` poll answered with `tokens` and (optionally) data frames.
fn img(tokens: &[u8], chunks: &[&[u8]]) -> Vec<Step> {
    let total: usize = chunks.iter().map(|c| c.len()).sum();
    let mut steps = vec![Step::Reply(reply(&head64(
        "IMG ",
        u32::try_from(total).unwrap(),
        tokens,
    )))];
    if total > 0 {
        steps.push(Step::Reply(
            chunks.iter().flat_map(|c| reply(c)).collect::<Vec<u8>>(),
        ));
    }
    steps
}

type ScanResult = Result<ScanSummary, ScanError>;

/// The session error of a failed scan (panics on success).
fn error_of(result: &ScanResult) -> &SessionError {
    match result {
        Err(e) => &e.error,
        Ok(s) => panic!("scan succeeded: {s:?}"),
    }
}

/// The completed sides of a failed scan (panics on success).
fn completed_of(result: &ScanResult) -> &[Side] {
    match result {
        Err(e) => &e.completed,
        Ok(s) => panic!("scan succeeded: {s:?}"),
    }
}

fn run_scan(steps: Vec<Step>) -> (ScanResult, Log, usize, Handle) {
    run_scan_with(steps, ScanLimits::default(), Log::default())
}

fn run_scan_with(
    steps: Vec<Step>,
    limits: ScanLimits,
    mut log: Log,
) -> (ScanResult, Log, usize, Handle) {
    let (mut session, handle) = open(steps);
    let mut idles = 0;
    let result = session.scan(&params(), limits, &mut log, || idles += 1);
    if result.is_ok() {
        session.close().expect("close");
    }
    (result, log, idles, handle)
}

/// `FIN ` and unlock are the last two requests, and each appears exactly once
/// in the whole sequence.
#[track_caller]
fn assert_closed_cleanly(handle: &Handle) {
    let all = sent(handle);
    let tail = &all[all.len().saturating_sub(2)..];
    assert_eq!(tail, ["FIN", "UNLOCK"], "{all:?}");
    assert_eq!(all.iter().filter(|c| *c == "FIN").count(), 1, "{all:?}");
    assert_eq!(all.iter().filter(|c| *c == "UNLOCK").count(), 1, "{all:?}");
    assert_eq!(all.iter().filter(|c| *c == "LOCK").count(), 1, "{all:?}");
}

#[test]
fn stat_paper_empty_refuses_to_scan_and_still_closes_cleanly() {
    let steps = script(&[
        open_steps(),
        cmd_steps(STAT_HEAD, STAT_DATA, 100),
        fin_steps(),
    ]);
    let (result, log, idles, handle) = run_scan(steps);
    match error_of(&result) {
        SessionError::Device { error } => assert!(error.is_paper_empty()),
        other => panic!("{other:?}"),
    }
    assert!(completed_of(&result).is_empty());
    assert!(log.calls.is_empty());
    assert_eq!(idles, 0);
    // STAT, its data read, FIN and unlock; no PARA or TRDT.
    let sent = handle.written();
    for forbidden in [&b"PARA"[..], b"TRDT", b"IMG "] {
        assert!(
            !sent.windows(4).any(|w| w == forbidden),
            "{}",
            String::from_utf8_lossy(forbidden)
        );
    }
    assert_closed_cleanly(&handle);
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn a_duplex_two_sheet_scan_reaches_the_sink_in_exact_order() {
    let steps = script(&[
        scan_prefix(),
        // Sheet 1 front, two frames in the first block.
        img(b"#typIMGA#pstd850d010d155", &[b"A1A1A1", b"a2a2"]),
        img(b"", &[]), // idle 1
        img(b"#typIMGA", &[b"A3A3A3"]),
        img(b"#typIMGA#pend850d155", &[]), // page end, no data: idle 2
        // Sheet 1 back.
        img(b"#typIMGB#pstd850d010d155", &[b"B1B1"]),
        img(b"#typIMGB", &[b"B2B2B2", b"B3"]),
        img(b"#typIMGB#pend850d155#lftd001", &[b"B4"]), // data and page end together
        // Sheet 2 front.
        img(b"#typIMGA#pstd850d010d155", &[b"C1C1", b"C2C2"]),
        img(b"#typIMGA#pend850d155", &[b"C3"]),
        img(b"", &[]), // idle 3
        // Sheet 2 back: whole page in one reply.
        img(b"#typIMGB#pstd850d010d155#pend850d155", &[b"D1D1D1"]),
        img(b"#lftd000", &[]), // no sheets left, no idle
        fin_steps(),
    ]);
    let (result, log, idles, handle) = run_scan(steps);
    let summary = result.expect("scan");
    assert_eq!(summary.completed, [Side::A, Side::B, Side::A, Side::B]);
    assert_eq!(idles, 3);
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"A1A1A1"),
            data(Side::A, b"a2a2"),
            data(Side::A, b"A3A3A3"),
            end(Side::A),
            start(Side::B),
            data(Side::B, b"B1B1"),
            data(Side::B, b"B2B2B2"),
            data(Side::B, b"B3"),
            data(Side::B, b"B4"),
            end(Side::B),
            start(Side::A),
            data(Side::A, b"C1C1"),
            data(Side::A, b"C2C2"),
            data(Side::A, b"C3"),
            end(Side::A),
            start(Side::B),
            data(Side::B, b"D1D1D1"),
            end(Side::B),
        ]
    );
    // Bytes per page, concatenated.
    let mut pages: Vec<(Side, Vec<u8>)> = Vec::new();
    for call in &log.calls {
        match call {
            Call::Start(s, ..) => pages.push((*s, Vec::new())),
            Call::Data(_, d) => pages.last_mut().unwrap().1.extend_from_slice(d),
            Call::End(..) => {}
        }
    }
    assert_eq!(
        pages,
        [
            (Side::A, b"A1A1A1a2a2A3A3A3".to_vec()),
            (Side::B, b"B1B1B2B2B2B3B4".to_vec()),
            (Side::A, b"C1C1C2C2C3".to_vec()),
            (Side::B, b"D1D1D1".to_vec()),
        ]
    );
    // The scan is over, so the close is the only thing after the last IMG.
    assert_closed_cleanly(&handle);
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn scan_sends_para_built_by_the_codec_then_trdt_then_img_polls() {
    let steps = script(&[scan_prefix(), img(b"#lftd000", &[]), fin_steps()]);
    let (result, _log, _idles, handle) = run_scan(steps);
    result.expect("scan");
    let requests = handle.requests();
    // lock, FS X, STAT, PARA head, PARA payload, TRDT, IMG, FIN, unlock
    assert_eq!(requests.len(), 9, "{requests:?}");
    assert_eq!(requests[0].0, TYPE_LOCK);
    assert_eq!(requests[8].0, TYPE_UNLOCK);
    let payload_of = |i: usize| requests[i].1[8..].to_vec();
    assert_eq!(payload_of(2), b"STATx0000000");
    let para = build_para(&params()).unwrap();
    assert_eq!(
        payload_of(3),
        format!("PARAx{:07x}", para.len()).into_bytes()
    );
    assert_eq!(payload_of(4), para);
    assert_eq!(payload_of(5), b"TRDTx0000000");
    assert_eq!(payload_of(6), b"IMG x0000000");
    // The PARA payload goes out with expected reply length 64 and its head
    // with 0.
    assert_eq!(
        decode_passthrough_header(&requests[3].1).unwrap().reply_len,
        0
    );
    assert_eq!(
        decode_passthrough_header(&requests[4].1).unwrap().reply_len,
        64
    );
    assert_eq!(
        decode_passthrough_header(&requests[6].1).unwrap().reply_len,
        64
    );
}

#[test]
fn a_rejected_para_stops_before_trdt_and_closes() {
    let steps = script(&[
        open_steps(),
        stat_ok(),
        vec![
            Step::Reply(empty_ack()),
            Step::Reply(reply(&head64("PARA", 0, b"#parNG  "))),
        ],
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(error_of(&result), SessionError::Protocol(_)),
        "{result:?}"
    );
    assert!(log.calls.is_empty());
    assert!(!handle.written().windows(4).any(|w| w == b"TRDT"));
    assert_closed_cleanly(&handle);
}

#[test]
fn cancel_mid_scan_is_a_typed_error_answered_with_can_then_the_session_closes() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#atnCAN ", &[]),
        can_steps(),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Cancelled));
    assert!(result.as_ref().unwrap_err().cancel_failure.is_none());
    assert!(completed_of(&result).is_empty());
    assert_eq!(log.calls, [start(Side::A), data(Side::A, b"AA")]);
    // The cancel is answered with CAN, whose reply is read, before FIN and
    // unlock.
    assert_scan_sent(&handle, &["IMG", "READ 2", "IMG", "CAN", "FIN", "UNLOCK"]);
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn a_can_the_scanner_does_not_answer_still_ends_the_session() {
    // The scanner says nothing to CAN (the read times out); FIN and unlock
    // are still sent, and the scan still ends as cancelled.
    let steps = script(&[
        scan_prefix(),
        img(b"#atnCAN ", &[]),
        vec![Step::Silent],
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Cancelled));
    match &result.as_ref().unwrap_err().cancel_failure {
        Some(SessionError::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::TimedOut),
        other => panic!("{other:?}"),
    }
    assert_scan_sent(&handle, &["IMG", "CAN", "FIN", "UNLOCK"]);
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn a_can_the_scanner_refuses_still_ends_the_session() {
    let steps = script(&[
        scan_prefix(),
        img(b"#atnCAN ", &[]),
        vec![Step::Reply(reply(&head64("CAN ", 0, b"#errADF PJ  ")))],
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Cancelled));
    assert!(matches!(
        result.as_ref().unwrap_err().cancel_failure,
        Some(SessionError::Device { .. })
    ));
    assert_scan_sent(&handle, &["IMG", "CAN", "FIN", "UNLOCK"]);
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn a_can_whose_reply_is_not_a_can_reply_still_ends_the_session() {
    let steps = script(&[
        scan_prefix(),
        img(b"#atnCAN ", &[]),
        vec![Step::Reply(reply(FIN_HEAD))],
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Cancelled));
    assert!(matches!(
        result.as_ref().unwrap_err().cancel_failure,
        Some(SessionError::Token(_))
    ));
    assert_scan_sent(&handle, &["IMG", "CAN", "FIN", "UNLOCK"]);
}

#[test]
fn a_scan_that_is_not_cancelled_sends_no_can() {
    // A finished scan, a device error and a stall: none of them is a cancel
    // request from the scanner.
    let finished = script(&[scan_prefix(), img(b"#lftd000", &[]), fin_steps()]);
    let (result, _log, _idles, handle) = run_scan(finished);
    result.expect("scan");
    assert_scan_sent(&handle, &["IMG", "FIN", "UNLOCK"]);

    let failed = script(&[scan_prefix(), img(b"#errADF PJ  ", &[]), fin_steps()]);
    let (result, _log, _idles, handle) = run_scan(failed);
    assert!(matches!(error_of(&result), SessionError::Device { .. }));
    assert!(result.as_ref().unwrap_err().cancel_failure.is_none());
    assert_scan_sent(&handle, &["IMG", "FIN", "UNLOCK"]);
}

#[test]
fn only_a_cancel_attention_code_cancels() {
    let steps = script(&[
        scan_prefix(),
        img(b"#atnTRDT", &[]),
        img(b"#lftd000", &[]),
        fin_steps(),
    ]);
    let (result, _log, idles, _handle) = run_scan(steps);
    result.expect("scan");
    assert_eq!(idles, 1);
}

#[test]
fn a_device_error_mid_scan_names_the_completed_side_and_still_unlocks() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#pend850d155", &[b"AAAA"]),
        img(b"#typIMGB#pstd850d010d155", &[b"BB"]),
        img(b"#errADF PJ  ", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    match error_of(&result) {
        SessionError::Device { error } => assert!(error.is_paper_jam()),
        other => panic!("{other:?}"),
    }
    assert_eq!(completed_of(&result), [Side::A]);
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"AAAA"),
            end(Side::A),
            start(Side::B),
            data(Side::B, b"BB"),
        ]
    );
    assert_closed_cleanly(&handle);
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn a_page_end_in_a_reply_with_no_data_counts_as_completed_before_an_error_in_it() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AAAA"]),
        img(b"#typIMGA#pend850d155#errADF PJ  ", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Device { .. }));
    assert_eq!(completed_of(&result), [Side::A]);
    assert_eq!(log.calls.last(), Some(&end(Side::A)));
}

#[test]
fn a_page_end_in_a_reply_whose_data_was_never_read_is_not_completed() {
    // The error comes first in the reply, so its data block is not read and
    // the page cannot be called complete.
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AAAA"]),
        img(b"#typIMGA#pend850d155#errADF PJ  ", &[b"ZZ"]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Device { .. }));
    assert!(completed_of(&result).is_empty());
    assert_eq!(log.calls, [start(Side::A), data(Side::A, b"AAAA")]);
}

#[test]
fn the_first_lft_zero_latches_and_a_later_nonzero_does_not_undo_it() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pend850d155#lftd000#lftd002", &[]),
        // Nothing more is scripted: polling again would be a read timeout.
        fin_steps(),
    ]);
    let (result, _log, idles, handle) = run_scan(steps);
    let summary = result.expect("scan");
    assert_eq!(summary.completed, [Side::A]);
    assert_eq!(idles, 0);
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn lft_zero_in_a_reply_with_data_still_delivers_the_data_then_ends() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pend850d155#lftd000", &[b"ZZ"]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    result.expect("scan");
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"AA"),
            data(Side::A, b"ZZ"),
            end(Side::A)
        ]
    );
}

#[test]
fn lft_nonzero_alone_keeps_polling() {
    let steps = script(&[
        scan_prefix(),
        img(b"#lftd002", &[]),
        img(b"#lftd000", &[]),
        fin_steps(),
    ]);
    let (result, _log, idles, _handle) = run_scan(steps);
    result.expect("scan");
    assert_eq!(idles, 1);
}

#[test]
fn side_attribution_typ_applies_to_the_whole_reply_even_after_pst() {
    // `pst` comes before `typ` in the reply; the prototype's first pass makes
    // the reply's typ apply to it.
    let steps = script(&[
        scan_prefix(),
        img(b"#pstd850d010d155#typIMGB", &[b"BB"]),
        img(b"#typIMGB#pend850d155#lftd000", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    result.expect("scan");
    assert_eq!(
        log.calls,
        [start(Side::B), data(Side::B, b"BB"), end(Side::B)]
    );
}

#[test]
fn side_attribution_defaults_to_a_when_no_typ_has_been_seen() {
    let steps = script(&[
        scan_prefix(),
        img(b"#pstd850d010d155", &[b"AA"]),
        img(b"#pend850d155#lftd000", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    result.expect("scan");
    assert_eq!(
        log.calls,
        [start(Side::A), data(Side::A, b"AA"), end(Side::A)]
    );
}

#[test]
fn side_attribution_a_later_reply_without_typ_keeps_the_previous_side() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGB#pstd850d010d155", &[b"B1"]),
        img(b"", &[b"B2"]),
        img(b"#pend850d155#lftd000", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    result.expect("scan");
    assert_eq!(
        log.calls,
        [
            start(Side::B),
            data(Side::B, b"B1"),
            data(Side::B, b"B2"),
            end(Side::B)
        ]
    );
}

#[test]
fn side_attribution_in_a_mixed_reply_events_follow_the_latest_typ_and_data_the_last() {
    // `typ A, pen, typ B, pst` in one reply with data: the page end is A's
    // (latest typ before it), the page start is B's, the data is the reply's
    // last typ (B, as in the prototype), and the page end is delivered after
    // the data of its reply.
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pend850d155#typIMGB#pstd850d010d155", &[b"BB"]),
        img(b"#typIMGB#pend850d155#lftd000", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    result.expect("scan");
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"AA"),
            start(Side::B),
            data(Side::B, b"BB"),
            end(Side::A),
            end(Side::B),
        ]
    );
}

#[test]
fn image_data_outside_a_page_is_a_protocol_error() {
    let steps = script(&[scan_prefix(), img(b"#typIMGA", &[b"AA"]), fin_steps()]);
    let (result, log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(error_of(&result), SessionError::Protocol(_)),
        "{result:?}"
    );
    assert!(log.calls.is_empty());
    assert_closed_cleanly(&handle);
}

#[test]
fn a_page_end_without_a_start_is_a_protocol_error() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pend850d155", &[]),
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(error_of(&result), SessionError::Protocol(_)),
        "{result:?}"
    );
    assert_closed_cleanly(&handle);
}

#[test]
fn a_second_page_start_on_an_open_side_is_a_protocol_error() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pstd850d010d155", &[]),
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(error_of(&result), SessionError::Protocol(_)),
        "{result:?}"
    );
    assert_closed_cleanly(&handle);
}

#[test]
fn lft_zero_with_a_page_still_open_keeps_polling_until_the_page_ends() {
    // The job is done when `lft` zero has been seen AND no page is open.
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#lftd000", &[b"AA"]),
        img(b"#typIMGA", &[b"A2"]),
        img(b"#typIMGA#pend850d155", &[]),
        fin_steps(),
    ]);
    let (result, log, idles, handle) = run_scan(steps);
    let summary = result.expect("scan");
    assert_eq!(summary.completed, [Side::A]);
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"AA"),
            data(Side::A, b"A2"),
            end(Side::A)
        ]
    );
    assert_eq!(idles, 0);
    assert_scan_sent(
        &handle,
        &["IMG", "READ 2", "IMG", "READ 2", "IMG", "FIN", "UNLOCK"],
    );
}

#[test]
fn a_stall_with_a_page_open_says_so() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#lftd000", &[b"AA"]),
        img(b"", &[]),
        img(b"", &[]),
        img(b"", &[]),
        fin_steps(),
    ]);
    let limits = ScanLimits {
        max_idle_polls: 2,
        ..ScanLimits::default()
    };
    let (result, _log, _idles, handle) = run_scan_with(steps, limits, Log::default());
    match error_of(&result) {
        SessionError::Stalled { idle_polls, open } => {
            assert_eq!(*idle_polls, 2);
            assert_eq!(open, &[Side::A]);
        }
        other => panic!("{other:?}"),
    }
    let text = result.as_ref().unwrap_err().to_string();
    assert!(text.contains("page still open"), "{text}");
    assert_closed_cleanly(&handle);
}

#[test]
fn an_img_data_length_over_the_budget_is_a_protocol_error_and_the_session_closes() {
    let over = u32::try_from(MAX_PAYLOAD_LEN + 1).unwrap();
    let steps = script(&[
        scan_prefix(),
        vec![Step::Reply(reply(&head64(
            "IMG ",
            over,
            b"#typIMGA#pstd850d010d155",
        )))],
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    match error_of(&result) {
        SessionError::Protocol(why) => assert!(why.contains("16777217"), "{why}"),
        other => panic!("{other:?}"),
    }
    assert!(log.calls.is_empty());
    // No data read was requested after the IMG poll.
    let requests = handle.requests();
    let last_img = requests
        .iter()
        .rposition(|(t, p)| *t == TYPE_PASSTHROUGH && p.ends_with(b"IMG x0000000"))
        .unwrap();
    assert_eq!(requests.len(), last_img + 1 + 2);
    assert_closed_cleanly(&handle);
}

#[test]
fn a_malformed_token_is_reported_at_its_position_after_the_events_before_it() {
    // Events act in wire order: the page start is delivered, then the bad
    // `typ` is the first problem.
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#typXXXX", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(error_of(&result), SessionError::Token(_)),
        "{result:?}"
    );
    assert_eq!(log.calls, [start(Side::A)]);
    assert_scan_sent(&handle, &["IMG", "FIN", "UNLOCK"]);
}

#[test]
fn a_sink_error_in_side_started_aborts_the_scan_and_cleans_up() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) =
        run_scan_with(steps, ScanLimits::default(), Log::failing(FailAt::Started));
    assert!(
        matches!(error_of(&result), SessionError::Sink(e) if e.to_string() == "disk full"),
        "{result:?}"
    );
    assert!(log.calls.is_empty());
    assert!(completed_of(&result).is_empty());
    // The data block was never read.
    assert_scan_sent(&handle, &["IMG", "FIN", "UNLOCK"]);
}

#[test]
fn a_sink_error_in_data_aborts_the_scan_and_cleans_up() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) =
        run_scan_with(steps, ScanLimits::default(), Log::failing(FailAt::Data));
    assert!(
        matches!(error_of(&result), SessionError::Sink(e) if e.to_string() == "disk full"),
        "{result:?}"
    );
    assert_eq!(log.calls, [start(Side::A)]);
    assert_scan_sent(&handle, &["IMG", "READ 2", "FIN", "UNLOCK"]);
}

#[test]
fn a_sink_error_in_side_ended_aborts_the_scan_and_cleans_up() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#pend850d155", &[b"AA"]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) =
        run_scan_with(steps, ScanLimits::default(), Log::failing(FailAt::Ended));
    assert!(
        matches!(error_of(&result), SessionError::Sink(e) if e.to_string() == "disk full"),
        "{result:?}"
    );
    assert_eq!(log.calls, [start(Side::A), data(Side::A, b"AA")]);
    assert!(completed_of(&result).is_empty());
    assert_scan_sent(&handle, &["IMG", "READ 2", "FIN", "UNLOCK"]);
}

#[test]
fn the_scanner_hanging_up_inside_img_data_is_an_error_and_cleans_up() {
    // The IMG head declares 10 bytes; 4 arrive, then the connection closes.
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        vec![Step::Reply(reply(&head64("IMG ", 10, b"#typIMGA")))],
        vec![Step::ReplyThenEof(reply(b"1234"))],
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(error_of(&result), SessionError::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof),
        "{result:?}"
    );
    assert_eq!(
        log.calls,
        [start(Side::A), data(Side::A, b"AA"), data(Side::A, b"1234")]
    );
    assert_scan_sent(
        &handle,
        &["IMG", "READ 2", "IMG", "READ 10", "FIN", "UNLOCK"],
    );
}

#[test]
fn the_scanner_hanging_up_between_polls_keeps_the_first_error_and_sends_unlock() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        vec![Step::ReplyThenEof(hex(
            "49 53 a0 00 38 0c 00000040 0000 49 4d",
        ))],
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(error_of(&result), SessionError::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof),
        "{result:?}"
    );
    assert_eq!(log.calls.len(), 2);
    assert_scan_sent(&handle, &["IMG", "READ 2", "IMG", "FIN", "UNLOCK"]);
}

#[test]
fn a_scan_works_over_one_byte_reads() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AAAA", b"aa"]),
        img(b"#typIMGA#pend850d155#lftd000", &[]),
        fin_steps(),
    ]);
    let (fake, handle) = Fake::new(steps);
    handle.read_chunk(1);
    let mut session = Session::open(fake).expect("open");
    let mut log = Log::default();
    session
        .scan(&params(), ScanLimits::default(), &mut log, || {})
        .expect("scan");
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"AAAA"),
            data(Side::A, b"aa"),
            end(Side::A)
        ]
    );
}

#[test]
fn error_display_names_the_cause() {
    let e = ScanError {
        error: SessionError::Device {
            error: DeviceError {
                part: *b"ADF ",
                reason: *b"PJ  ",
            },
        },
        completed: vec![Side::A, Side::B],
        cancel_failure: None,
    };
    let text = e.to_string();
    assert!(text.contains("ADF") && text.contains("PJ"), "{text}");
    assert!(text.contains("2 side"), "{text}");
    assert!(std::error::Error::source(&e).is_some());
    assert!(SessionError::Closed.to_string().contains("closed"));
    assert!(
        SessionError::LockRefused { reply: vec![0x15] }
            .to_string()
            .contains("15")
    );
    assert!(SessionError::Cancelled.to_string().contains("cancel"));
    let io_err = SessionError::Io(io::Error::other("boom"));
    assert!(std::error::Error::source(&io_err).is_some());
    assert!(std::error::Error::source(&SessionError::Closed).is_none());
}

// ---------------------------------------------------------------------------
// Reply frame types are checked
// ---------------------------------------------------------------------------

/// The failing protocol error's text, which must name the offending type.
fn protocol_text(err: &SessionError) -> &str {
    match err {
        SessionError::Protocol(why) => why,
        other => panic!("expected a protocol error, got {other:?}"),
    }
}

#[test]
fn a_welcome_frame_of_the_wrong_type_is_a_protocol_error_and_nothing_is_sent() {
    let wrong = frame_bytes(TYPE_LOCK_REPLY, &[0x01, 0x04, 0x00, 0x00, 0x00]);
    let (fake, handle) = Fake::with_initial(wrong, open_steps());
    let err = Session::open(fake).err().expect("must fail");
    assert!(protocol_text(&err).contains("0xa100"), "{err}");
    assert_sent(&handle, &[]);
}

#[test]
fn a_lock_reply_of_the_wrong_type_is_a_protocol_error_and_the_lock_is_cleaned_up() {
    // A passthrough reply where the lock reply belongs: the lock may be held.
    let (fake, handle) = Fake::new(vec![
        Step::Reply(frame_bytes(TYPE_PASSTHROUGH_REPLY, &[ACK])),
        Step::Reply(reply(FIN_HEAD)),
        Step::Silent,
    ]);
    let err = Session::open(fake).err().expect("must fail");
    assert!(protocol_text(&err).contains("0xa000"), "{err}");
    assert_sent(&handle, &["LOCK", "FIN", "UNLOCK"]);
}

#[test]
fn an_fs_x_reply_of_the_wrong_type_is_a_protocol_error() {
    let (fake, handle) = Fake::new(vec![
        Step::Reply(lock_granted()),
        Step::Reply(frame_bytes(TYPE_LOCK_REPLY, &[ACK])),
        Step::Reply(reply(FIN_HEAD)),
        Step::Silent,
    ]);
    let err = Session::open(fake).err().expect("must fail");
    assert!(protocol_text(&err).contains("0xa100"), "{err}");
    assert_sent(&handle, &["LOCK", "FS X", "FIN", "UNLOCK"]);
}

#[test]
fn a_command_head_reply_of_the_wrong_type_is_a_protocol_error() {
    let steps = script(&[
        open_steps(),
        vec![Step::Reply(frame_bytes(
            TYPE_PASSTHROUGH,
            &head64("STAT", 0, b""),
        ))],
        fin_steps(),
    ]);
    let (mut session, handle) = open(steps);
    let err = session.stat_data().unwrap_err();
    assert!(protocol_text(&err).contains("0x2000"), "{err}");
    assert_sent(&handle, &["LOCK", "FS X", "STAT", "FIN", "UNLOCK"]);
}

#[test]
fn a_data_frame_of_the_wrong_type_is_a_protocol_error() {
    let head = head64("INFO", 4, b"");
    let steps = script(&[
        open_steps(),
        vec![
            Step::Reply(reply(&head)),
            Step::Reply(frame_bytes(TYPE_LOCK_REPLY, b"1234")),
        ],
        fin_steps(),
    ]);
    let (mut session, handle) = open(steps);
    let err = session.info().unwrap_err();
    assert!(protocol_text(&err).contains("0xa100"), "{err}");
    assert_sent(
        &handle,
        &["LOCK", "FS X", "INFO", "READ 4", "FIN", "UNLOCK"],
    );
}

#[test]
fn the_empty_ack_of_a_command_head_must_be_a_passthrough_reply() {
    let steps = script(&[
        open_steps(),
        vec![Step::Reply(frame_bytes(TYPE_LOCK_REPLY, &[]))],
        fin_steps(),
    ]);
    let (mut session, handle) = open(steps);
    let err = session.command("PARA", b"ABC").unwrap_err();
    assert!(protocol_text(&err).contains("0xa100"), "{err}");
    assert_sent(&handle, &["LOCK", "FS X", "PARA", "FIN", "UNLOCK"]);
}

#[test]
fn a_non_empty_ack_of_a_command_head_is_a_protocol_error_and_the_payload_is_not_sent() {
    let steps = script(&[open_steps(), vec![Step::Reply(reply(b"junk"))], fin_steps()]);
    let (mut session, handle) = open(steps);
    let err = session.command("PARA", b"ABC").unwrap_err();
    assert!(matches!(err, SessionError::Protocol(_)), "{err:?}");
    // The head went out; the payload (PAYLOAD 3) did not.
    assert_sent(&handle, &["LOCK", "FS X", "PARA", "FIN", "UNLOCK"]);
}

// ---------------------------------------------------------------------------
// Cleanup after an uncertain lock
// ---------------------------------------------------------------------------

#[test]
fn a_lock_request_written_and_then_a_failed_read_still_cleans_up() {
    let (fake, handle) = Fake::new(vec![
        Step::ReadError(io::ErrorKind::ConnectionReset),
        Step::Reply(reply(FIN_HEAD)),
        Step::Silent,
    ]);
    let err = Session::open(fake).err().expect("must fail");
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::ConnectionReset),
        "{err:?}"
    );
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FIN} {UNLOCK}")))
    );
}

#[test]
fn a_partly_written_lock_request_still_cleans_up() {
    let (fake, handle) = Fake::new(vec![Step::Silent, Step::Silent]);
    // The first write call takes 5 bytes of the lock request, the next fails.
    handle.fail_write(0, 5);
    let err = Session::open(fake).err().expect("must fail");
    assert!(matches!(err, SessionError::Io(_)), "{err:?}");
    let lock = hex(LOCK);
    let mut want = lock[..5].to_vec();
    want.extend(hex(FIN));
    want.extend(hex(UNLOCK));
    assert_eq!(to_hex(&handle.written()), to_hex(&want));
}

#[test]
fn a_lost_fs_x_reply_sends_fin_then_unlock_once_each() {
    let (fake, handle) = Fake::new(vec![
        Step::Reply(lock_granted()),
        Step::Silent,
        Step::Reply(reply(FIN_HEAD)),
        Step::Silent,
    ]);
    let err = Session::open(fake).err().expect("must fail");
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::TimedOut),
        "{err:?}"
    );
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FS_X} {FIN} {UNLOCK}")))
    );
}

#[test]
fn a_refused_lock_with_a_well_formed_reply_sends_nothing_more() {
    let (fake, handle) = Fake::new(vec![
        Step::Reply(lock_refused()),
        Step::Reply(reply(FIN_HEAD)),
        Step::Silent,
    ]);
    assert!(matches!(
        Session::open(fake).err(),
        Some(SessionError::LockRefused { .. })
    ));
    assert_sent(&handle, &["LOCK"]);
}

#[test]
fn a_failed_fin_write_still_attempts_unlock_and_keeps_the_first_error() {
    let (session, handle) = open(open_steps());
    // Write calls: 0 lock, 1 FS X, 2 FIN (fails), 3 unlock.
    handle.fail_write(2, 0);
    let err = session.close().unwrap_err();
    assert!(
        matches!(&err, SessionError::Io(e) if e.to_string().contains("scripted write error")),
        "{err:?}"
    );
    assert_sent(&handle, &["LOCK", "FS X", "UNLOCK"]);
}

#[test]
fn a_failed_fin_write_after_an_error_keeps_the_error_that_caused_the_cleanup() {
    let steps = script(&[open_steps(), vec![Step::Silent]]);
    let (mut session, handle) = open(steps);
    // Write calls: 0 lock, 1 FS X, 2 STAT, 3 FIN (fails), 4 unlock.
    handle.fail_write(3, 0);
    let err = session.stat_data().unwrap_err();
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::TimedOut),
        "{err:?}"
    );
    assert_sent(&handle, &["LOCK", "FS X", "STAT", "UNLOCK"]);
}

#[test]
fn a_bad_fin_reply_then_a_failed_unlock_write_reports_the_fin_error() {
    let steps = script(&[
        open_steps(),
        vec![Step::Reply(reply(&head64("STAT", 0, b""))), Step::Silent],
    ]);
    let (session, handle) = open(steps);
    handle.fail_write(3, 0);
    let err = session.close().unwrap_err();
    assert!(
        matches!(err, SessionError::Token(TokenError::UnexpectedReply { .. })),
        "{err:?}"
    );
    // Four write calls were made: the failed unlock is the fourth.
    let writes = handle
        .trace()
        .iter()
        .filter(|io| matches!(io, Io::Write(_)))
        .count();
    assert_eq!(writes, 4);
}

#[test]
fn cleanup_after_an_error_is_attempted_once_even_when_dropped_afterwards() {
    let steps = script(&[open_steps(), vec![Step::Silent], fin_steps()]);
    let (mut session, handle) = open(steps);
    assert!(session.stat_data().is_err());
    drop(session);
    assert_sent(&handle, &["LOCK", "FS X", "STAT", "FIN", "UNLOCK"]);
}

// ---------------------------------------------------------------------------
// Bounded interrupts
// ---------------------------------------------------------------------------

/// A transport whose every call is interrupted (until a runaway guard trips).
struct Interrupting {
    welcome: Vec<u8>,
    reads: usize,
    writes: usize,
    interrupt_reads: bool,
    interrupt_writes: bool,
}

impl Read for Interrupting {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.welcome.is_empty() {
            let n = buf.len().min(self.welcome.len());
            buf[..n].copy_from_slice(&self.welcome[..n]);
            self.welcome.drain(..n);
            return Ok(n);
        }
        self.reads += 1;
        if self.interrupt_reads && self.reads < 10_000 {
            return Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        Err(io::Error::other("runaway read loop"))
    }
}

impl Write for Interrupting {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        self.writes += 1;
        if self.interrupt_writes && self.writes < 10_000 {
            return Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        Err(io::Error::other("runaway write loop"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn endless_interrupted_reads_end_in_an_error() {
    let mut io = Interrupting {
        welcome: Vec::new(),
        reads: 0,
        writes: 0,
        interrupt_reads: true,
        interrupt_writes: false,
    };
    let err = Session::open(&mut io).err().expect("must fail");
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::Interrupted),
        "{err:?}"
    );
    assert!(io.reads < 100, "{} interrupted reads", io.reads);
}

#[test]
fn endless_interrupted_writes_end_in_an_error_and_cleanup_is_bounded_too() {
    let mut io = Interrupting {
        welcome: welcome(),
        reads: 0,
        writes: 0,
        interrupt_reads: false,
        interrupt_writes: true,
    };
    let err = Session::open(&mut io).err().expect("must fail");
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::Interrupted),
        "{err:?}"
    );
    // Lock, FIN and unlock each give up after a few interrupted attempts.
    assert!(io.writes < 100, "{} interrupted writes", io.writes);
}

// ---------------------------------------------------------------------------
// Scan limits
// ---------------------------------------------------------------------------

#[test]
fn scan_limits_default_to_two_minutes_of_polling_and_2000_sides() {
    assert_eq!(
        ScanLimits::default(),
        ScanLimits {
            max_idle_polls: 2400,
            max_sides: 2000
        }
    );
    // 2400 polls at the 50 ms idle wait is two minutes.
    assert_eq!(IDLE_POLL * 2400, Duration::from_secs(120));
}

fn limits(max_idle_polls: usize, max_sides: usize) -> ScanLimits {
    ScanLimits {
        max_idle_polls,
        max_sides,
    }
}

#[test]
fn too_many_idle_polls_end_the_scan_with_a_stalled_error_after_cleanup() {
    let steps = script(&[
        scan_prefix(),
        img(b"", &[]),
        img(b"", &[]),
        img(b"", &[]),
        img(b"#lftd002", &[]),
        fin_steps(),
    ]);
    let (result, _log, idles, handle) = run_scan_with(steps, limits(3, 2000), Log::default());
    match error_of(&result) {
        SessionError::Stalled { idle_polls, open } => {
            assert_eq!(*idle_polls, 3);
            assert!(open.is_empty());
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(idles, 3);
    assert_scan_sent(&handle, &["IMG", "IMG", "IMG", "IMG", "FIN", "UNLOCK"]);
}

#[test]
fn a_stall_error_carries_the_completed_sides() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#pend850d155", &[b"AA"]),
        img(b"", &[]),
        img(b"", &[]),
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan_with(steps, limits(1, 2000), Log::default());
    assert!(matches!(error_of(&result), SessionError::Stalled { .. }));
    assert_eq!(completed_of(&result), [Side::A]);
    assert_closed_cleanly(&handle);
}

#[test]
fn data_and_page_events_reset_the_idle_count() {
    // Two idle polls at a time never reach a limit of two.
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"A1"]),
        img(b"", &[]),
        img(b"", &[]),
        img(b"#typIMGA", &[b"A2"]),
        img(b"", &[]),
        img(b"", &[]),
        img(b"#typIMGA#pend850d155", &[]),
        img(b"", &[]),
        img(b"", &[]),
        img(b"#lftd000", &[]),
        fin_steps(),
    ]);
    let (result, _log, idles, _handle) = run_scan_with(steps, limits(2, 2000), Log::default());
    result.expect("scan");
    assert_eq!(idles, 7);
}

#[test]
fn too_many_sides_end_the_scan_with_a_typed_error_after_cleanup() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#pend850d155", &[b"AA"]),
        img(b"#typIMGB#pstd850d010d155#pend850d155", &[b"BB"]),
        img(b"#typIMGA#pstd850d010d155#pend850d155", &[b"CC"]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan_with(steps, limits(2400, 2), Log::default());
    assert!(matches!(
        error_of(&result),
        SessionError::TooManySides { limit: 2 }
    ));
    assert_eq!(completed_of(&result), [Side::A, Side::B]);
    // The third page never reached the sink.
    assert_eq!(
        log.calls
            .iter()
            .filter(|c| matches!(c, Call::Start(..)))
            .count(),
        2
    );
    assert_scan_sent(
        &handle,
        &["IMG", "READ 2", "IMG", "READ 2", "IMG", "FIN", "UNLOCK"],
    );
}

// ---------------------------------------------------------------------------
// Completed sides are not lost
// ---------------------------------------------------------------------------

#[test]
fn a_device_error_in_a_reply_with_data_still_completes_the_other_sides_page() {
    // A and B are both open. The failing reply ends A's page, switches to B
    // and reports a jam, declaring data for B: B's data is never read, but A
    // owes nothing more.
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGB#pstd850d010d155", &[b"BB"]),
        img(b"#typIMGA#pend850d155#typIMGB#errADF PJ  ", &[b"ZZ"]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    match error_of(&result) {
        SessionError::Device { error } => assert!(error.is_paper_jam()),
        other => panic!("{other:?}"),
    }
    assert_eq!(completed_of(&result), [Side::A]);
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"AA"),
            start(Side::B),
            data(Side::B, b"BB"),
            end(Side::A),
        ]
    );
    assert_closed_cleanly(&handle);
}

#[test]
fn a_cancel_in_a_reply_with_data_completes_the_other_sides_page_too() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGB#pstd850d010d155", &[b"BB"]),
        img(b"#typIMGA#pend850d155#typIMGB#atnCAN ", &[b"ZZ"]),
        can_steps(),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Cancelled));
    assert_eq!(completed_of(&result), [Side::A]);
    assert_eq!(log.calls.last(), Some(&end(Side::A)));
}

#[test]
fn a_data_read_failure_still_completes_the_other_sides_page() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGB#pstd850d010d155", &[b"BB"]),
        vec![Step::Reply(reply(&head64(
            "IMG ",
            10,
            b"#typIMGA#pend850d155#typIMGB",
        )))],
        vec![Step::ReplyThenEof(reply(b"1234"))],
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Io(_)));
    assert_eq!(completed_of(&result), [Side::A]);
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"AA"),
            start(Side::B),
            data(Side::B, b"BB"),
            data(Side::B, b"1234"),
            end(Side::A),
        ]
    );
}

#[test]
fn a_sink_error_in_data_still_completes_the_other_sides_page() {
    // The sink fails on the first data call of the failing reply (side B);
    // A's page end was already seen and A owes nothing, so it is delivered.
    struct FailOnB(Vec<Call>);
    impl ScanSink for FailOnB {
        fn side_started(&mut self, side: Side, p: PageStart) -> io::Result<()> {
            self.0
                .push(Call::Start(side, p.width, p.padding, p.height_estimate));
            Ok(())
        }
        fn data(&mut self, side: Side, chunk: &[u8]) -> io::Result<()> {
            if chunk == b"1234" {
                return Err(io::Error::other("disk full"));
            }
            self.0.push(Call::Data(side, chunk.to_vec()));
            Ok(())
        }
        fn side_ended(&mut self, side: Side, p: PageEnd) -> io::Result<()> {
            self.0.push(Call::End(side, p.width, p.height));
            Ok(())
        }
    }
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGB#pstd850d010d155", &[b"BB"]),
        img(b"#typIMGA#pend850d155#typIMGB", &[b"1234"]),
        fin_steps(),
    ]);
    let (mut session, _handle) = open(steps);
    let mut sink = FailOnB(Vec::new());
    let err = session
        .scan(&params(), ScanLimits::default(), &mut sink, || {})
        .unwrap_err();
    assert!(matches!(err.error, SessionError::Sink(_)), "{err:?}");
    assert_eq!(err.completed, [Side::A]);
    assert_eq!(sink.0.last(), Some(&end(Side::A)));
}

#[test]
fn a_failing_side_ended_does_not_hide_the_device_error() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pend850d155#errADF PJ  ", &[]),
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) =
        run_scan_with(steps, ScanLimits::default(), Log::failing(FailAt::Ended));
    // The device error wins; the page whose end could not be delivered is
    // not completed.
    assert!(
        matches!(error_of(&result), SessionError::Device { .. }),
        "{result:?}"
    );
    assert!(completed_of(&result).is_empty());
    assert_closed_cleanly(&handle);
}

#[test]
fn a_failing_side_ended_does_not_hide_a_cancel() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pend850d155#atnCAN ", &[]),
        can_steps(),
        fin_steps(),
    ]);
    let (result, _log, _idles, _handle) =
        run_scan_with(steps, ScanLimits::default(), Log::failing(FailAt::Ended));
    assert!(
        matches!(error_of(&result), SessionError::Cancelled),
        "{result:?}"
    );
}

#[test]
fn a_protocol_error_after_a_completed_page_carries_the_completed_sides() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#pend850d155", &[b"AA"]),
        img(b"#typIMGA", &[b"ZZ"]),
        fin_steps(),
    ]);
    let (result, _log, _idles, _handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Protocol(_)));
    assert_eq!(completed_of(&result), [Side::A]);
}

#[test]
fn an_io_error_after_a_completed_page_carries_the_completed_sides() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#pend850d155", &[b"AA"]),
        vec![Step::Silent],
    ]);
    let (result, _log, _idles, _handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Io(_)));
    assert_eq!(completed_of(&result), [Side::A]);
}

// ---------------------------------------------------------------------------
// Errors are not masked by later garbage
// ---------------------------------------------------------------------------

#[test]
fn a_device_error_is_reported_even_when_a_later_token_is_garbage() {
    for tail in [&b"#lftFAIL"[..], b"#lftd00"] {
        let mut tokens = b"#typIMGA#pend850d155#errADF PJ  ".to_vec();
        tokens.extend_from_slice(tail);
        let steps = script(&[
            scan_prefix(),
            img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
            img(&tokens, &[]),
            fin_steps(),
        ]);
        let (result, log, _idles, handle) = run_scan(steps);
        match error_of(&result) {
            SessionError::Device { error } => assert!(error.is_paper_jam()),
            other => panic!("{other:?} for {tail:?}"),
        }
        assert_eq!(completed_of(&result), [Side::A]);
        assert_eq!(log.calls.last(), Some(&end(Side::A)));
        assert_closed_cleanly(&handle);
    }
}

#[test]
fn the_typ_pre_pass_ignores_other_bad_tokens_and_stops_at_a_tokenizer_error() {
    // `typ B` precedes the first tokenizer error, so it names the reply's
    // side; the page start is delivered, then the garbage is the problem.
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGB#pstd850d010d155#lftFAIL#lftd0", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    assert!(
        matches!(error_of(&result), SessionError::Token(_)),
        "{result:?}"
    );
    assert_eq!(log.calls, [start(Side::B)]);
}

// ---------------------------------------------------------------------------
// Status and start replies are checked in both regions
// ---------------------------------------------------------------------------

#[test]
fn stat_reports_errors_in_the_reply_token_region_both_spellings() {
    for tokens in [&b"#ERRADF PE  "[..], b"#errADF PE  "] {
        let steps = script(&[
            open_steps(),
            cmd_steps(&head64("STAT", 0, tokens), b"", 1),
            fin_steps(),
        ]);
        let (mut session, _) = open(steps);
        let errors = session.stat().expect("stat");
        assert_eq!(errors.len(), 1, "{tokens:?}");
        assert!(errors[0].is_paper_empty());
    }
}

#[test]
fn stat_reports_lowercase_errors_in_the_data_block() {
    let steps = script(&[
        open_steps(),
        cmd_steps(&head64("STAT", 12, b""), b"#errADF PJ  ", 100),
        fin_steps(),
    ]);
    let (mut session, _) = open(steps);
    let errors = session.stat().expect("stat");
    assert_eq!(errors.len(), 1);
    assert!(errors[0].is_paper_jam());
}

#[test]
fn stat_lists_each_error_once_across_both_regions() {
    let same = script(&[
        open_steps(),
        cmd_steps(&head64("STAT", 12, b"#ERRADF PE  "), b"#ERRADF PE  ", 100),
    ]);
    let (mut session, _) = open(same);
    assert_eq!(session.stat().expect("stat").len(), 1);

    let different = script(&[
        open_steps(),
        cmd_steps(&head64("STAT", 12, b"#ERRADF PJ  "), b"#ERRADF PE  ", 100),
    ]);
    let (mut session, _) = open(different);
    let errors = session.stat().expect("stat");
    assert_eq!(errors.len(), 2);
    assert!(errors[0].is_paper_jam() && errors[1].is_paper_empty());
}

#[test]
fn scan_refuses_to_start_on_an_error_in_the_stat_reply_region() {
    for tokens in [&b"#ERRADF PJ  "[..], b"#errADF PJ  "] {
        let steps = script(&[
            open_steps(),
            cmd_steps(&head64("STAT", 0, tokens), b"", 1),
            fin_steps(),
        ]);
        let (result, log, _idles, handle) = run_scan(steps);
        match error_of(&result) {
            SessionError::Device { error } => assert!(error.is_paper_jam()),
            other => panic!("{other:?}"),
        }
        assert!(completed_of(&result).is_empty());
        assert!(log.calls.is_empty());
        assert_sent(&handle, &["LOCK", "FS X", "STAT", "FIN", "UNLOCK"]);
    }
}

#[test]
fn scan_refuses_to_start_on_a_lowercase_error_in_the_stat_data() {
    let steps = script(&[
        open_steps(),
        cmd_steps(&head64("STAT", 12, b""), b"#errADF PE  ", 100),
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Device { .. }));
    assert_sent(
        &handle,
        &["LOCK", "FS X", "STAT", "READ 12", "FIN", "UNLOCK"],
    );
}

/// STAT (clean) and PARA (ok) replies, then the given TRDT reply steps.
fn scan_with_trdt(trdt: Vec<Step>) -> Vec<Step> {
    script(&[
        open_steps(),
        stat_ok(),
        vec![
            Step::Reply(empty_ack()),
            Step::Reply(reply(&head64("PARA", 0, b"#parOK  "))),
        ],
        trdt,
        fin_steps(),
    ])
}

#[test]
fn a_device_error_in_the_trdt_reply_ends_the_scan_with_that_error() {
    for (head_tokens, data) in [
        (&b"#errADF PJ  "[..], &b""[..]),
        (b"#ERRADF PJ  ", b""),
        (b"", b"#errADF PJ  "),
        (b"", b"#ERRADF PJ  "),
    ] {
        let len = u32::try_from(data.len()).unwrap();
        let steps = scan_with_trdt(cmd_steps(&head64("TRDT", len, head_tokens), data, 100));
        let (result, log, _idles, handle) = run_scan(steps);
        match error_of(&result) {
            SessionError::Device { error } => assert!(error.is_paper_jam()),
            other => panic!("{other:?} for {head_tokens:?} {data:?}"),
        }
        assert!(log.calls.is_empty());
        // No IMG poll was sent after the failed start.
        assert!(!sent(&handle).iter().any(|c| c == "IMG"));
        assert_closed_cleanly(&handle);
    }
}

#[test]
fn a_rejected_trdt_reply_ends_the_scan_in_either_region() {
    for (head_tokens, data) in [(&b"#parNG  "[..], &b""[..]), (b"", b"FAIL"), (b"#err", b"")] {
        let len = u32::try_from(data.len()).unwrap();
        let steps = scan_with_trdt(cmd_steps(&head64("TRDT", len, head_tokens), data, 100));
        let (result, _log, _idles, handle) = run_scan(steps);
        match error_of(&result) {
            SessionError::Protocol(why) => assert!(why.contains("TRDT rejected"), "{why}"),
            other => panic!("{other:?} for {head_tokens:?} {data:?}"),
        }
        assert!(!sent(&handle).iter().any(|c| c == "IMG"));
        assert_closed_cleanly(&handle);
    }
}

#[test]
fn the_para_rejection_message_shows_the_region_that_matched() {
    let steps = script(&[
        open_steps(),
        stat_ok(),
        vec![
            Step::Reply(empty_ack()),
            Step::Reply(reply(&head64("PARA", 0, b"#parNG  "))),
        ],
        fin_steps(),
    ]);
    let (result, _log, _idles, _handle) = run_scan(steps);
    let why = protocol_text(error_of(&result));
    assert!(
        why.contains("PARA rejected") && why.contains("reply token region"),
        "{why}"
    );
    assert!(why.contains("#parNG"), "{why}");

    // The match is in the data block, the token region is clean.
    let steps = script(&[
        open_steps(),
        stat_ok(),
        vec![Step::Reply(empty_ack())],
        cmd_steps(&head64("PARA", 6, b"#parOK  "), b"#parNG", 100),
        fin_steps(),
    ]);
    let (result, _log, _idles, _handle) = run_scan(steps);
    let why = protocol_text(error_of(&result));
    assert!(why.contains("data block"), "{why}");
    assert!(why.contains("#parNG"), "{why}");
    assert!(!why.contains("#parOK"), "{why}");
}

// ---------------------------------------------------------------------------
// Same-side rollover and the end of the job
// ---------------------------------------------------------------------------

#[test]
fn a_pen_then_pst_for_the_same_side_ends_the_page_then_starts_the_next() {
    // The data of the rollover reply belongs to the page it starts
    // (an assumption awaiting a real capture).
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pend850d155#pstd850d010d155", &[b"CC"]),
        img(b"#typIMGA#pend850d155#lftd000", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    let summary = result.expect("scan");
    assert_eq!(summary.completed, [Side::A, Side::A]);
    assert_eq!(
        log.calls,
        [
            start(Side::A),
            data(Side::A, b"AA"),
            end(Side::A),
            start(Side::A),
            data(Side::A, b"CC"),
            end(Side::A),
        ]
    );
}

#[test]
fn a_second_pen_on_a_side_without_a_pst_between_is_a_protocol_error() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pend850d155#pend850d155", &[]),
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Protocol(_)));
    assert_closed_cleanly(&handle);
}

#[test]
fn a_second_pst_after_a_rollover_without_a_pen_is_a_protocol_error() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#typIMGA#pend850d155#pstd850d010d155#pstd850d010d155", &[]),
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(matches!(error_of(&result), SessionError::Protocol(_)));
    assert_eq!(completed_of(&result), [Side::A]);
    assert_closed_cleanly(&handle);
}

// ---------------------------------------------------------------------------
// Memory bounds
// ---------------------------------------------------------------------------

#[test]
fn control_reply_data_over_64_kib_is_a_protocol_error_and_is_never_requested() {
    let steps = script(&[
        open_steps(),
        cmd_steps(&head64("INFO", 65_537, b""), b"", 1),
        fin_steps(),
    ]);
    let (mut session, handle) = open(steps);
    let err = session.info().unwrap_err();
    assert!(protocol_text(&err).contains("65537"), "{err}");
    assert_sent(&handle, &["LOCK", "FS X", "INFO", "FIN", "UNLOCK"]);
}

#[test]
fn control_reply_data_of_exactly_64_kib_is_accepted() {
    let blob = vec![b'x'; 65_536];
    let head = head64("INFO", 65_536, b"");
    let steps = script(&[open_steps(), cmd_steps(&head, &blob, 8_000)]);
    let (mut session, _) = open(steps);
    assert_eq!(session.info().expect("info").len(), 65_536);
}

#[test]
fn image_data_blocks_may_exceed_the_control_budget() {
    let big = vec![b'x'; 200_000];
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#pend850d155#lftd000", &[&big]),
        fin_steps(),
    ]);
    let (result, log, _idles, _handle) = run_scan(steps);
    result.expect("scan");
    assert_eq!(log.calls.len(), 3);
}

#[test]
fn the_receive_buffer_grows_exactly_not_by_doubling() {
    // One 70,000-byte data frame does not fit the 64 KiB start buffer; a
    // doubling `Vec` would grow to 128 KiB.
    let big = vec![b'x'; 70_000];
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#pend850d155#lftd000", &[&big]),
        fin_steps(),
    ]);
    let (mut session, _handle) = open(steps);
    let mut log = Log::default();
    session
        .scan(&params(), ScanLimits::default(), &mut log, || {})
        .expect("scan");
    let cap = session.rx.buf.capacity();
    assert!(cap >= 70_012, "{cap}");
    assert!(cap < 100_000, "capacity {cap} after one 70,012-byte frame");
}

#[test]
fn frames_are_consumed_with_a_cursor_not_shifted_one_by_one() {
    // 600 reply frames of 100 bytes (about 67 KiB on the wire) in one read of
    // the 64 KiB buffer: at most a couple of compactions, not one per frame.
    let blob = vec![b'x'; 60_000];
    let head = head64("INFO", 60_000, b"");
    let steps = script(&[open_steps(), cmd_steps(&head, &blob, 100)]);
    let (mut session, _) = open(steps);
    assert_eq!(session.info().expect("info"), blob);
    assert!(
        session.rx.shifts <= 3,
        "{} compactions for 600 frames",
        session.rx.shifts
    );
}
