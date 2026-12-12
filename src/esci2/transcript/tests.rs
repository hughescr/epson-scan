use std::io::Cursor;

use super::*;
use crate::esci2::fixtures::{CAPA_DATA, CAPA_HEAD, FIN_HEAD, INFO_DATA, INFO_HEAD};
use crate::esci2::session::{ScanLimits, ScanSink, Session};
use crate::esci2::testutil::{Fake, Step, ack, empty_ack, head64, hex, lock_granted, reply};
use crate::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};

/// A transport over fixed input and a captured output.
struct Pipe {
    input: Cursor<Vec<u8>>,
    output: Vec<u8>,
}

fn pipe(input: &[u8]) -> Pipe {
    Pipe {
        input: Cursor::new(input.to_vec()),
        output: Vec::new(),
    }
}

impl Read for Pipe {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.input.read(buf)
    }
}

impl Write for Pipe {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.output.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

#[test]
fn recording_logs_one_line_per_io_call() {
    let mut log = Vec::new();
    let mut rec = Recording::new(pipe(&[1, 2, 3, 4, 5]), &mut log);
    let mut buf = [0u8; 3];
    assert_eq!(rec.read(&mut buf).unwrap(), 3);
    assert_eq!(rec.write(&[0x0a, 0xff]).unwrap(), 2);
    assert_eq!(rec.read(&mut buf).unwrap(), 2);
    assert_eq!(rec.read(&mut buf).unwrap(), 0);
    drop(rec);
    assert_eq!(
        String::from_utf8(log).unwrap(),
        "< 010203\n> 0aff\n< 0405\n<\n"
    );
}

#[test]
fn recording_passes_bytes_through_unchanged() {
    let mut log = Vec::new();
    let mut rec = Recording::new(pipe(b"hello"), &mut log);
    let mut got = Vec::new();
    rec.read_to_end(&mut got).unwrap();
    rec.write_all(b"world").unwrap();
    rec.flush().unwrap();
    let (inner, _) = rec.into_parts();
    assert_eq!(got, b"hello");
    assert_eq!(inner.output, b"world");
}

#[test]
fn recording_logs_only_what_the_inner_transport_accepted() {
    struct Short;
    impl Read for Short {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Ok(0)
        }
    }
    impl Write for Short {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            Ok(buf.len().min(2))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut log = Vec::new();
    let mut rec = Recording::new(Short, &mut log);
    assert_eq!(rec.write(&[1, 2, 3, 4]).unwrap(), 2);
    drop(rec);
    assert_eq!(String::from_utf8(log).unwrap(), "> 0102\n");
}

#[test]
fn recording_comments_become_hash_lines() {
    let mut log = Vec::new();
    let mut rec = Recording::new(pipe(b""), &mut log);
    rec.comment("scand probe").unwrap();
    rec.comment("two\nlines").unwrap();
    drop(rec);
    assert_eq!(
        String::from_utf8(log).unwrap(),
        "# scand probe\n# two\n# lines\n"
    );
}

#[test]
fn recording_notes_transport_errors_as_comments_and_passes_them_on() {
    struct Failing;
    impl Read for Failing {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::TimedOut, "slow"))
        }
    }
    impl Write for Failing {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("broken"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut log = Vec::new();
    let mut rec = Recording::new(Failing, &mut log);
    assert_eq!(
        rec.read(&mut [0u8; 4]).unwrap_err().kind(),
        io::ErrorKind::TimedOut
    );
    assert!(rec.write(&[1]).is_err());
    drop(rec);
    let text = String::from_utf8(log).unwrap();
    assert!(text.lines().all(|l| l.starts_with('#')), "{text}");
    assert_eq!(text.lines().count(), 2, "{text}");
}

/// A log that fails every write and flush, numbering its errors.
struct BadLog(usize);

impl Write for BadLog {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        self.0 += 1;
        Err(io::Error::other(format!("log full {}", self.0)))
    }
    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::other("log flush failed"))
    }
}

#[test]
fn a_failing_log_never_changes_what_the_io_calls_return() {
    let mut rec = Recording::new(pipe(b"abc"), BadLog(0));
    let mut buf = [0u8; 3];
    assert_eq!(rec.read(&mut buf).unwrap(), 3);
    assert_eq!(buf, *b"abc");
    assert_eq!(rec.write(&[1, 2]).unwrap(), 2);
    rec.flush().unwrap();
    let (inner, _) = rec.into_parts();
    assert_eq!(inner.output, [1, 2]);
}

#[test]
fn the_first_log_error_is_remembered_and_exposed() {
    let mut rec = Recording::new(pipe(b"abc"), BadLog(0));
    assert!(rec.log_error().is_none());
    let mut buf = [0u8; 3];
    rec.read_exact(&mut buf).unwrap();
    rec.write_all(&[1]).unwrap();
    rec.flush().unwrap();
    // The first failure is kept; later I/O is not logged at all.
    assert_eq!(rec.log_error().unwrap().to_string(), "log full 1");
    let taken = rec.take_log_error().unwrap();
    assert_eq!(taken.to_string(), "log full 1");
    assert!(rec.log_error().is_none());
}

#[test]
fn a_good_log_leaves_no_error() {
    let mut log = Vec::new();
    let mut rec = Recording::new(pipe(b"abc"), &mut log);
    rec.read_exact(&mut [0u8; 3]).unwrap();
    rec.comment("hello").unwrap();
    assert!(rec.log_error().is_none());
}

#[test]
fn a_failing_comment_is_returned_and_remembered() {
    let mut rec = Recording::new(pipe(b""), BadLog(0));
    assert!(rec.comment("x").is_err());
    assert!(rec.log_error().is_some());
}

#[test]
fn a_log_flush_error_is_remembered_but_the_inner_flush_result_is_returned() {
    struct FlushFails(&'static str);
    impl Write for FlushFails {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::other(self.0))
        }
    }
    // The transport's own flush error is returned unchanged.
    let mut rec = Recording::new(
        FlushFails("inner flush failed"),
        FlushFails("log flush failed"),
    );
    assert_eq!(rec.flush().unwrap_err().to_string(), "inner flush failed");
    assert_eq!(rec.log_error().unwrap().to_string(), "log flush failed");
}

// ---------------------------------------------------------------------------
// Replay: parsing
// ---------------------------------------------------------------------------

#[test]
fn replay_parse_accepts_comments_blank_lines_spacing_and_either_case() {
    let text = "# a header\n\n< 49 53 AB\n  > 0aFF  \n   # indented comment\n<\n";
    let mut replay = Replay::parse(text).unwrap();
    let mut buf = [0u8; 8];
    assert_eq!(replay.read(&mut buf).unwrap(), 3);
    assert_eq!(buf[..3], [0x49, 0x53, 0xab]);
    replay.write_all(&[0x0a, 0xff]).unwrap();
    assert_eq!(replay.read(&mut buf).unwrap(), 0);
    replay.finish().unwrap();
}

#[test]
fn replay_parse_rejects_bad_lines_with_the_line_number() {
    for (text, line, what) in [
        ("< 01\n> 0\n", 2, "odd"),
        ("< 01\n< 0g\n", 2, "hex"),
        ("# ok\n? 01\n", 2, "marker"),
        ("01\n", 1, "marker"),
    ] {
        let err = Replay::parse(text).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{text:?}");
        let msg = err.to_string();
        assert!(msg.contains(&format!("line {line}")), "{msg}");
        assert!(msg.contains(what), "{msg}");
    }
}

#[test]
fn replay_parse_rejects_whitespace_inside_a_hex_byte() {
    for text in ["> 0 1\n", "< 01 2\n", "< 4 953\n", ">\t0\t1\n"] {
        let err = Replay::parse(text).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{text:?}");
        assert!(err.to_string().contains("line 1"), "{err}");
    }
    // Whole bytes separated by whitespace are fine.
    Replay::parse("> 01 02\t03\n< 0a  ff\n").unwrap();
}

#[test]
fn replay_parse_rejects_scanner_bytes_after_an_end_of_stream_marker() {
    for text in ["< 01\n<\n< 02\n", "<\n> 01\n< 02\n", "<\n<\n< 03\n"] {
        let err = Replay::parse(text).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{text:?}");
        let msg = err.to_string();
        assert!(msg.contains("end of the stream"), "{msg}");
    }
    // Writes after it (the session's goodbye) and repeated markers are fine.
    Replay::parse("< 01\n<\n> 02\n<\n").unwrap();
}

#[test]
fn replay_write_marker_with_no_bytes_is_rejected() {
    // A read of zero bytes is an end-of-stream marker; a write of nothing
    // has no meaning and the recorder never emits it.
    let err = Replay::parse(">\n").unwrap_err();
    assert!(err.to_string().contains("line 1"), "{err}");
}

// ---------------------------------------------------------------------------
// Replay: reads and writes compare as streams
// ---------------------------------------------------------------------------

#[test]
fn replay_merges_consecutive_reads_and_splits_long_ones() {
    let mut replay = Replay::parse("< 010203\n< 0405\n< 06\n").unwrap();
    let mut buf = [0u8; 4];
    assert_eq!(replay.read(&mut buf).unwrap(), 4);
    assert_eq!(buf, [1, 2, 3, 4]);
    assert_eq!(replay.read(&mut buf).unwrap(), 2);
    assert_eq!(buf[..2], [5, 6]);
    replay.finish().unwrap();

    let mut replay = Replay::parse("< 010203\n< 0405\n").unwrap();
    let mut one = [0u8; 1];
    let mut got = Vec::new();
    for _ in 0..5 {
        assert_eq!(replay.read(&mut one).unwrap(), 1);
        got.push(one[0]);
    }
    assert_eq!(got, [1, 2, 3, 4, 5]);
}

#[test]
fn replay_accepts_writes_merged_or_split_differently_from_the_recording() {
    // Recorded as two writes; the session sends one.
    let mut replay = Replay::parse("> 0102\n> 030405\n").unwrap();
    replay.write_all(&[1, 2, 3, 4, 5]).unwrap();
    replay.finish().unwrap();
    // Recorded as one write; the session sends five.
    let mut replay = Replay::parse("> 0102030405\n").unwrap();
    for b in [1u8, 2, 3, 4, 5] {
        replay.write_all(&[b]).unwrap();
    }
    replay.finish().unwrap();
}

#[test]
fn replay_write_mismatch_reports_offset_and_both_sides() {
    let mut replay = Replay::parse("> 0102030405\n").unwrap();
    replay.write_all(&[1, 2]).unwrap();
    let err = replay.write(&[3, 0xff, 5]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    let msg = err.to_string();
    assert!(msg.contains("offset 3"), "{msg}");
    assert!(msg.contains("ff"), "{msg}");
    assert!(msg.contains("04"), "{msg}");
}

#[test]
fn replay_write_mismatch_offset_counts_from_the_start_of_the_stream() {
    let mut replay = Replay::parse("> 01\n< 02\n> 0304\n").unwrap();
    replay.write_all(&[1]).unwrap();
    let mut b = [0u8];
    replay.read_exact(&mut b).unwrap();
    let err = replay.write(&[3, 9]).unwrap_err();
    assert!(err.to_string().contains("offset 2"), "{err}");
}

#[test]
fn replay_write_past_the_end_is_an_error() {
    let mut replay = Replay::parse("> 01\n").unwrap();
    replay.write_all(&[1]).unwrap();
    let err = replay.write(&[2]).unwrap_err();
    assert!(err.to_string().contains("end of the transcript"), "{err}");
}

#[test]
fn replay_read_while_a_write_is_expected_is_an_error() {
    let mut replay = Replay::parse("> 01\n< 02\n").unwrap();
    let err = replay.read(&mut [0u8; 4]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("expects a write"), "{err}");
}

#[test]
fn replay_write_while_scanner_bytes_are_unread_is_an_error() {
    let mut replay = Replay::parse("< 0102\n> 03\n").unwrap();
    let mut one = [0u8];
    replay.read_exact(&mut one).unwrap();
    let err = replay.write(&[3]).unwrap_err();
    assert!(err.to_string().contains("unread"), "{err}");
}

#[test]
fn replay_read_past_the_end_is_an_error_but_an_eof_marker_reads_zero() {
    let mut replay = Replay::parse("< 01\n").unwrap();
    replay.read_exact(&mut [0u8]).unwrap();
    let err = replay.read(&mut [0u8]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

    // Each end-of-stream line is one read that returns 0.
    let mut replay = Replay::parse("< 01\n<\n<\n").unwrap();
    replay.read_exact(&mut [0u8]).unwrap();
    assert_eq!(replay.read(&mut [0u8]).unwrap(), 0);
    assert_eq!(replay.read(&mut [0u8]).unwrap(), 0);
    assert_eq!(
        replay.read(&mut [0u8]).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    // Everything was consumed, but a read was rejected on the way.
    assert!(replay.finish().is_err());

    // Without a rejected read the same transcript finishes cleanly.
    let mut replay = Replay::parse("< 01\n<\n<\n").unwrap();
    replay.read_exact(&mut [0u8]).unwrap();
    assert_eq!(replay.read(&mut [0u8]).unwrap(), 0);
    assert_eq!(replay.read(&mut [0u8]).unwrap(), 0);
    replay.finish().unwrap();
}

#[test]
fn replay_rejected_write_consumes_nothing() {
    // Mismatch in the middle of a write: the matching prefix is not taken.
    let mut replay = Replay::parse("> 0102030405\n").unwrap();
    assert!(replay.write(&[1, 2, 0xff]).is_err());
    replay.write_all(&[1, 2, 3, 4, 5]).unwrap();

    // A write that runs past the end of the transcript.
    let mut replay = Replay::parse("> 01\n").unwrap();
    assert!(replay.write(&[1, 2]).is_err());
    replay.write_all(&[1]).unwrap();

    // A write that spans a segment boundary and then mismatches.
    let mut replay = Replay::parse("> 01\n< 02\n> 03\n").unwrap();
    assert!(replay.write(&[1, 9]).is_err());
    replay.write_all(&[1]).unwrap();
    let mut one = [0u8];
    replay.read_exact(&mut one).unwrap();
    assert_eq!(one, [2]);
    replay.write_all(&[3]).unwrap();
}

#[test]
fn replay_error_offsets_ignore_rejected_writes() {
    let mut replay = Replay::parse("> 0102030405\n").unwrap();
    assert!(replay.write(&[1, 2, 0xff]).is_err());
    replay.write_all(&[1, 2]).unwrap();
    let err = replay.write(&[9]).unwrap_err();
    assert!(err.to_string().contains("offset 2"), "{err}");
}

#[test]
fn replay_finish_fails_after_any_rejected_call_even_if_all_was_consumed() {
    // A rejected write that is later retried correctly.
    let mut replay = Replay::parse("> 01\n").unwrap();
    assert!(replay.write(&[2]).is_err());
    replay.write_all(&[1]).unwrap();
    let err = replay.finish().unwrap_err();
    assert!(err.to_string().contains("rejected"), "{err}");

    // A rejected read.
    let mut replay = Replay::parse("> 01\n< 02\n").unwrap();
    assert!(replay.read(&mut [0u8]).is_err());
    replay.write_all(&[1]).unwrap();
    replay.read_exact(&mut [0u8]).unwrap();
    assert!(replay.finish().is_err());
}

#[test]
fn replay_finish_reports_unconsumed_transcript() {
    let mut replay = Replay::parse("< 0102\n> 03\n").unwrap();
    replay.read_exact(&mut [0u8]).unwrap();
    let err = replay.finish().unwrap_err();
    assert!(err.to_string().contains("not fully replayed"), "{err}");
}

// ---------------------------------------------------------------------------
// Round trip: record a session against a scripted fake, then replay it
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Collect {
    events: Vec<String>,
}

impl ScanSink for Collect {
    fn side_started(&mut self, side: Side, p: PageStart) -> io::Result<()> {
        self.events
            .push(format!("start {side:?} {} {}", p.width, p.height_estimate));
        Ok(())
    }
    fn data(&mut self, side: Side, chunk: &[u8]) -> io::Result<()> {
        self.events.push(format!("data {side:?} {chunk:02x?}"));
        Ok(())
    }
    fn side_ended(&mut self, side: Side, p: PageEnd) -> io::Result<()> {
        self.events
            .push(format!("end {side:?} {}x{}", p.width, p.height));
        Ok(())
    }
}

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

fn full_script() -> Vec<Step> {
    let mut steps = vec![Step::Reply(lock_granted()), Step::Reply(ack())];
    // INFO and CAPA with data in several frames.
    steps.push(Step::Reply(reply(INFO_HEAD)));
    steps.push(Step::Reply(
        INFO_DATA.chunks(100).flat_map(reply).collect::<Vec<u8>>(),
    ));
    steps.push(Step::Reply(reply(CAPA_HEAD)));
    steps.push(Step::Reply(
        CAPA_DATA.chunks(128).flat_map(reply).collect::<Vec<u8>>(),
    ));
    // STAT (clean), PARA, TRDT.
    steps.push(Step::Reply(reply(&head64("STAT", 0, b""))));
    steps.push(Step::Reply(empty_ack()));
    steps.push(Step::Reply(reply(&head64("PARA", 0, b"#parOK  "))));
    steps.push(Step::Reply(reply(&head64("TRDT", 0, b""))));
    // One duplex sheet with an idle poll.
    steps.extend(img(b"#typIMGA#pstd850d010d155", &[b"AAAA", b"aa"]));
    steps.extend(img(b"", &[]));
    steps.extend(img(b"#typIMGA#pend850d155", &[b"A!"]));
    steps.extend(img(b"#typIMGB#pstd850d010d155#pend850d155", &[b"BBB"]));
    steps.extend(img(b"#lftd000", &[]));
    steps.push(Step::Reply(reply(FIN_HEAD)));
    steps.push(Step::Silent);
    steps
}

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    info: Vec<u8>,
    capa: Vec<u8>,
    completed: Vec<Side>,
    events: Vec<String>,
    idles: usize,
}

fn drive<T: Read + Write>(io: T) -> Outcome {
    let mut session = Session::open(io).expect("open");
    let info = session.info().expect("info");
    let capa = session.capa().expect("capa");
    let params = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    let mut sink = Collect::default();
    let mut idles = 0;
    let summary = session
        .scan(&params, ScanLimits::default(), &mut sink, || idles += 1)
        .expect("scan");
    session.close().expect("close");
    Outcome {
        info,
        capa,
        completed: summary.completed,
        events: sink.events,
        idles,
    }
}

#[test]
fn a_recorded_session_replays_to_the_same_results() {
    for chunk in [usize::MAX, 7, 1] {
        let (fake, handle) = Fake::new(full_script());
        handle.read_chunk(chunk);
        let mut log = Vec::new();
        let recorded = drive(Recording::new(fake, &mut log));
        let text = String::from_utf8(log).unwrap();

        // The stream read starts with the welcome frame, the stream written
        // with the lock request, however the I/O calls were split.
        let joined = |marker: &str| -> String {
            text.lines()
                .filter_map(|l| l.strip_prefix(marker))
                .collect::<Vec<_>>()
                .concat()
                .replace(' ', "")
        };
        // The scanner's headers carry `38 0c` where the client sends `00 0c`.
        assert!(joined("< ").starts_with("49538000380c"), "{text}");
        assert!(joined("> ").starts_with("4953210000"), "{text}");
        assert_eq!(recorded.completed, [Side::A, Side::B]);
        assert_eq!(recorded.idles, 1);
        assert_eq!(recorded.info, INFO_DATA);

        let mut replay = Replay::parse(&text).unwrap();
        let replayed = drive(&mut replay);
        assert_eq!(replayed, recorded, "read chunk {chunk}");
        replay.finish().unwrap();
        // The recorded bytes written equal what the fake saw.
        let written: Vec<u8> = text
            .lines()
            .filter_map(|l| l.strip_prefix("> "))
            .flat_map(hex)
            .collect();
        assert_eq!(written, handle.written());
    }
}

#[test]
fn a_session_that_deviates_from_the_recording_is_caught() {
    let (fake, _handle) = Fake::new(full_script());
    let mut log = Vec::new();
    drive(Recording::new(fake, &mut log));
    let text = String::from_utf8(log).unwrap();
    // Replay it against a session that asks for CAPA before INFO.
    let mut replay = Replay::parse(&text).unwrap();
    let mut session = Session::open(&mut replay).expect("open");
    let err = session.capa().unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("transcript"), "{msg}");
    assert!(msg.contains("offset"), "{msg}");
}
