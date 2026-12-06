use std::io::Cursor;
use std::sync::mpsc;

use super::{Event, LineEnd, STDERR_TAIL, drain, pump, read_line_bounded};
use crate::reader::ReadError;

fn lines(input: &[u8], max: usize) -> Vec<Result<String, &'static str>> {
    let mut reader = Cursor::new(input.to_vec());
    let mut line = Vec::new();
    let mut out = Vec::new();
    loop {
        match read_line_bounded(&mut reader, &mut line, max).unwrap() {
            LineEnd::Line => out.push(Ok(String::from_utf8_lossy(&line).into_owned())),
            LineEnd::TooLong => {
                out.push(Err("too long"));
                return out;
            }
            LineEnd::Eof => return out,
        }
    }
}

#[test]
fn bounded_lines_split_on_newlines_and_keep_a_last_unterminated_line() {
    assert_eq!(
        lines(b"one\ntwo\n\nlast", 100),
        [
            Ok("one".to_owned()),
            Ok("two".to_owned()),
            Ok(String::new()),
            Ok("last".to_owned())
        ]
    );
    assert_eq!(lines(b"", 10), []);
    assert_eq!(lines(b"\n", 10), [Ok(String::new())]);
}

#[test]
fn a_line_over_the_limit_stops_the_read_without_buffering_it() {
    assert_eq!(lines(b"abc\n", 3), [Ok("abc".to_owned())]);
    assert_eq!(lines(b"abcd\n", 3), [Err("too long")]);
    // Across buffer refills too: the reader below hands out 2 bytes at a time.
    let mut reader = std::io::BufReader::with_capacity(2, Cursor::new(b"abcdefgh\n".to_vec()));
    let mut line = Vec::new();
    assert!(matches!(
        read_line_bounded(&mut reader, &mut line, 5).unwrap(),
        LineEnd::TooLong
    ));
    assert!(line.len() <= 5, "never held more than the limit");
}

fn terminal(input: &[u8]) -> Event {
    let (sender, receiver) = mpsc::channel();
    pump(Cursor::new(input.to_vec()), &sender);
    receiver.recv().unwrap()
}

#[test]
fn the_reader_thread_sends_only_the_terminal_event() {
    let input = b"{\"type\":\"system\"}\nnot json\n\xff\xfe\n{\"type\":\"result\",\"subtype\":\"success\",\"result\":\"hi\"}\nafter\n";
    match terminal(input) {
        Event::Done(Ok(text)) => assert_eq!(text, "hi"),
        _ => panic!("expected the result"),
    }
    assert!(matches!(terminal(b"{\"type\":\"system\"}\n"), Event::Eof));
    assert!(matches!(terminal(b""), Event::Eof));
}

#[test]
fn an_error_result_is_terminal_too() {
    let input = b"{\"type\":\"result\",\"subtype\":\"error_during_execution\",\"is_error\":true,\"result\":\"boom\"}\n";
    assert!(matches!(
        terminal(input),
        Event::Done(Err(ReadError::Protocol(_)))
    ));
}

#[test]
fn stderr_is_drained_to_the_end_and_only_its_tail_kept() {
    let mut text = Vec::new();
    for i in 0..5000 {
        text.extend_from_slice(format!("line {i}\n").as_bytes());
    }
    let (sender, receiver) = mpsc::channel();
    drain(Cursor::new(text), &sender);
    let tail = receiver.recv().unwrap();
    assert!(tail.len() <= STDERR_TAIL);
    assert!(tail.ends_with("line 4999"), "{tail:?}");
}
