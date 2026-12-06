// `assert!(x.is_empty())` reads better here than `assert_eq!(x, [])`.
#![allow(clippy::assert_is_empty)]

use super::*;
use crate::esci2::fixtures::{
    CAPA_DATA, CAPA_HEAD, FIN_HEAD, INFO_DATA, INFO_HEAD, STAT_DATA, STAT_HEAD,
};
use crate::esci2::frame::{
    MAX_PAYLOAD_LEN, TYPE_LOCK, TYPE_PASSTHROUGH, TYPE_UNLOCK, decode_passthrough_header,
};
use crate::esci2::testutil::{
    Fake, Handle, Step, ack, empty_ack, head64, hex, lock_granted, lock_refused, reply, to_hex,
    welcome,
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
    assert!(handle.written().ends_with(&hex(UNLOCK)));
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
fn fs_x_refused_unlocks_but_sends_no_fin() {
    let (fake, handle) = Fake::new(vec![
        Step::Reply(lock_granted()),
        Step::Reply(reply(&[0x15])),
        Step::Silent,
    ]);
    let err = Session::open(fake).err().expect("must fail");
    assert!(matches!(err, SessionError::Protocol(_)), "{err:?}");
    assert_eq!(
        to_hex(&handle.written()),
        to_hex(&hex(&format!("{LOCK} {FS_X} {UNLOCK}")))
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
    assert!(handle.written().ends_with(&hex(&format!("{FIN} {UNLOCK}"))));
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
    let requests = handle.requests();
    assert_eq!(
        requests.len(),
        2 /* open */ + 1 /* INFO */ + 2, /* FIN + unlock */
        "{requests:?}"
    );
    assert!(handle.written().ends_with(&hex(&format!("{FIN} {UNLOCK}"))));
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
    assert!(handle.written().ends_with(&hex(UNLOCK)));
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
fn eof_in_the_middle_of_image_data_is_an_error() {
    let head = head64("INFO", 10, b"");
    let steps = script(&[
        open_steps(),
        vec![
            Step::Reply(reply(&head)),
            Step::ReplyThenEof(reply(b"1234")),
        ],
    ]);
    let (mut session, _) = open(steps);
    // One complete 4-byte frame then EOF with 6 bytes still owed.
    let err = session.info().unwrap_err();
    assert!(
        matches!(&err, SessionError::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof),
        "{err:?}"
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

#[derive(Default)]
struct Log {
    calls: Vec<Call>,
    fail_on_data: bool,
}

impl ScanSink for Log {
    fn side_started(&mut self, side: Side, p: PageStart) -> io::Result<()> {
        self.calls
            .push(Call::Start(side, p.width, p.padding, p.height_estimate));
        Ok(())
    }
    fn data(&mut self, side: Side, chunk: &[u8]) -> io::Result<()> {
        if self.fail_on_data {
            return Err(io::Error::other("disk full"));
        }
        self.calls.push(Call::Data(side, chunk.to_vec()));
        Ok(())
    }
    fn side_ended(&mut self, side: Side, p: PageEnd) -> io::Result<()> {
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

fn run_scan(steps: Vec<Step>) -> (Result<ScanSummary, SessionError>, Log, usize, Handle) {
    let (mut session, handle) = open(steps);
    let mut log = Log::default();
    let mut idles = 0;
    let result = session.scan(&params(), &mut log, || idles += 1);
    if result.is_ok() {
        session.close().expect("close");
    }
    (result, log, idles, handle)
}

fn assert_closed_cleanly(handle: &Handle) {
    assert!(
        handle.written().ends_with(&hex(&format!("{FIN} {UNLOCK}"))),
        "FIN and unlock must be the last two things written: {}",
        to_hex(&handle.written())
    );
}

#[test]
fn stat_paper_empty_refuses_to_scan_and_still_closes_cleanly() {
    let steps = script(&[
        open_steps(),
        cmd_steps(STAT_HEAD, STAT_DATA, 100),
        fin_steps(),
    ]);
    let (result, log, idles, handle) = run_scan(steps);
    match result {
        Err(SessionError::Device { error, completed }) => {
            assert!(error.is_paper_empty());
            assert!(completed.is_empty());
        }
        other => panic!("{other:?}"),
    }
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
        matches!(result, Err(SessionError::Protocol(_))),
        "{result:?}"
    );
    assert!(log.calls.is_empty());
    assert!(!handle.written().windows(4).any(|w| w == b"TRDT"));
    assert_closed_cleanly(&handle);
}

#[test]
fn cancel_mid_scan_is_a_typed_error_and_the_session_closes() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        img(b"#atnCAN ", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    match result {
        Err(SessionError::Cancelled { completed }) => assert!(completed.is_empty()),
        other => panic!("{other:?}"),
    }
    assert_eq!(log.calls, [start(Side::A), data(Side::A, b"AA")]);
    assert_closed_cleanly(&handle);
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
    match result {
        Err(SessionError::Device { error, completed }) => {
            assert!(error.is_paper_jam());
            assert_eq!(completed, [Side::A]);
        }
        other => panic!("{other:?}"),
    }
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
    match result {
        Err(SessionError::Device { completed, .. }) => assert_eq!(completed, [Side::A]),
        other => panic!("{other:?}"),
    }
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
    match result {
        Err(SessionError::Device { completed, .. }) => assert!(completed.is_empty()),
        other => panic!("{other:?}"),
    }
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
        matches!(result, Err(SessionError::Protocol(_))),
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
        matches!(result, Err(SessionError::Protocol(_))),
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
        matches!(result, Err(SessionError::Protocol(_))),
        "{result:?}"
    );
    assert_closed_cleanly(&handle);
}

#[test]
fn ending_the_job_with_a_page_still_open_is_a_protocol_error() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#lftd000", &[b"AA"]),
        fin_steps(),
    ]);
    let (result, _log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(result, Err(SessionError::Protocol(_))),
        "{result:?}"
    );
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
    match result {
        Err(SessionError::Protocol(why)) => assert!(why.contains("16777217"), "{why}"),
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
fn a_malformed_token_region_is_a_token_error_before_the_sink_is_touched() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155#typXXXX", &[]),
        fin_steps(),
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    assert!(matches!(result, Err(SessionError::Token(_))), "{result:?}");
    assert!(log.calls.is_empty());
    assert_closed_cleanly(&handle);
}

#[test]
fn a_sink_error_aborts_the_scan_and_the_session_closes() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        fin_steps(),
    ]);
    let (mut session, handle) = open(steps);
    let mut log = Log {
        fail_on_data: true,
        ..Log::default()
    };
    let err = session.scan(&params(), &mut log, || {}).unwrap_err();
    assert!(
        matches!(&err, SessionError::Sink(e) if e.to_string() == "disk full"),
        "{err:?}"
    );
    assert_closed_cleanly(&handle);
}

#[test]
fn the_scanner_hanging_up_mid_scan_keeps_the_first_error_and_sends_unlock() {
    let steps = script(&[
        scan_prefix(),
        img(b"#typIMGA#pstd850d010d155", &[b"AA"]),
        vec![Step::ReplyThenEof(hex(
            "49 53 20 00 00 0c 00000040 0000 49 4d",
        ))],
    ]);
    let (result, log, _idles, handle) = run_scan(steps);
    assert!(
        matches!(&result, Err(SessionError::Io(e)) if e.kind() == io::ErrorKind::UnexpectedEof),
        "{result:?}"
    );
    assert_eq!(log.calls.len(), 2);
    assert!(handle.written().ends_with(&hex(UNLOCK)));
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
    session.scan(&params(), &mut log, || {}).expect("scan");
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
    let e = SessionError::Device {
        error: DeviceError {
            part: *b"ADF ",
            reason: *b"PJ  ",
        },
        completed: vec![Side::A, Side::B],
    };
    let text = e.to_string();
    assert!(text.contains("ADF") && text.contains("PJ"), "{text}");
    assert!(text.contains("2 side"), "{text}");
    assert!(SessionError::Closed.to_string().contains("closed"));
    assert!(
        SessionError::LockRefused { reply: vec![0x15] }
            .to_string()
            .contains("15")
    );
    let cancelled = SessionError::Cancelled {
        completed: vec![Side::A],
    };
    assert!(cancelled.to_string().contains("cancel"));
    let io_err = SessionError::Io(io::Error::other("boom"));
    assert!(std::error::Error::source(&io_err).is_some());
    assert!(std::error::Error::source(&SessionError::Closed).is_none());
}
