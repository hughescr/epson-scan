//! The engine servers' per-request phase timings, as `scand` reports them.
//!
//! For each request a server writes a line of phase timings and then the
//! request's own line on its stderr (`engine/*/ARCHITECTURE.md`, "stderr"):
//! counts and seconds only. The drain of a server's stderr matches every line
//! against exactly those two formats, words and punctuation as the servers
//! write them and every field a plain decimal number, and keeps only the
//! numbers of a line that matches. Any other line (the load message, an error,
//! a line a changed server might write with words in it) is never kept or
//! forwarded. The report's line ([`render`]) is written by `scand` from the
//! numbers alone, so no text of the server's reaches a log.
//!
//! The limit of that guarantee: a forwarded line carries only numbers, in
//! the known format, and only for a request this client sent; but the
//! numbers are what the server wrote. A compromised engine process could
//! still encode information in their digits (some tens of digits a request),
//! and they reach the log. The check keeps text out; it does not make the
//! numbers trustworthy.
//!
//! A server's record is kept only for a request this client opened and has
//! not yet handed on ([`Ledger`]), and at most [`MAX_KEPT`] requests are
//! kept per reader, so a server that writes lines for other ids, or a run
//! that never takes the timings, holds no more than that.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::EngineKind;

/// The literal pieces of `paddle-serve`'s timings line around its 12
/// numbers: crops, batches, patches, steps, tokens, regrows; preprocess,
/// vision, vision wait, prefill, decode, wall.
const PADDLE_TIMINGS: &[&str] = &[
    "paddle-serve: timings: ",
    " crops, ",
    " batches, ",
    " patches, ",
    " steps, ",
    " tokens, ",
    " regrows; preprocess ",
    ", vision ",
    " (wait ",
    "), prefill ",
    ", decode ",
    ", wall ",
    " s",
];

/// The literal pieces of `ovis-serve`'s timings line around its 13 numbers:
/// pages, rows, steps, tokens; prep, prep wait, vision, embed, prefill,
/// decode (GPU), decode (wall), detok, total.
const OVIS_TIMINGS: &[&str] = &[
    "ovis-serve: timings: ",
    " pages, ",
    " rows, ",
    " steps, ",
    " tokens; prep ",
    " (wait ",
    "), vision ",
    ", embed ",
    ", prefill ",
    ", decode ",
    " gpu / ",
    " wall, detok ",
    ", total ",
    " s",
];

/// The pieces of a request's line after the program's name, around its five
/// numbers: id, items, ok, failed, seconds. The line may end with
/// [`PANICKED_TAIL`] instead of the last piece's end.
const REQUEST: &[&str] = &[": request ", ": ", " items, ", " ok, ", " failed, ", " s"];

/// What a request's line ends with after an engine panic.
const PANICKED_TAIL: &str = ", engine panicked, exiting";

/// The longest stderr line looked at; a longer one is skipped whole.
pub(super) const MAX_LINE: usize = 1024;

/// Whether `token` is a plain decimal number: digits, and at most one point
/// with digits on both sides.
fn is_number(token: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    match token.split_once('.') {
        Some((whole, part)) => digits(whole) && digits(part),
        None => digits(token),
    }
}

/// The numbers of `line` if it is exactly `pieces[0]`, a number, `pieces[1]`,
/// a number, and so on, ending with the last piece; `None` otherwise.
fn numbers<'l>(line: &'l str, pieces: &[&str]) -> Option<Vec<&'l str>> {
    if line.len() > MAX_LINE {
        return None;
    }
    let (first, others) = pieces.split_first()?;
    let mut rest = line.strip_prefix(first)?;
    let mut out = Vec::with_capacity(others.len());
    for piece in others {
        let end = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        let (number, after) = rest.split_at(end);
        if !is_number(number) {
            return None;
        }
        out.push(number);
        rest = after.strip_prefix(piece)?;
    }
    rest.is_empty().then_some(out)
}

/// The timings pieces of `kind`'s server.
fn timings_pieces(kind: EngineKind) -> &'static [&'static str] {
    match kind {
        EngineKind::Paddle => PADDLE_TIMINGS,
        EngineKind::Ovis => OVIS_TIMINGS,
    }
}

/// `kind`'s timings line as its numbers, if `line` is one.
pub(super) fn parse_timings(kind: EngineKind, line: &str) -> Option<Vec<f64>> {
    numbers(line, timings_pieces(kind))?
        .into_iter()
        .map(|n| n.parse::<f64>().ok().filter(|x| x.is_finite()))
        .collect()
}

/// The request id and the server's seconds of `kind`'s request line, if
/// `line` is one.
pub(super) fn parse_request(kind: EngineKind, line: &str) -> Option<(u64, f64)> {
    let rest = line.strip_prefix(kind.program())?;
    let rest = rest.strip_suffix(PANICKED_TAIL).map_or(rest, |cut| cut);
    let found = numbers(rest, REQUEST)?;
    let id = found.first()?.parse::<u64>().ok()?;
    let seconds = found
        .last()?
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())?;
    Some((id, seconds))
}

/// What a server's stderr said about one request.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Record {
    /// The timings line's numbers, in its order (`None`: the server wrote
    /// no timings line before the request's line).
    pub timings: Option<Vec<f64>>,
    /// The server's seconds for the request.
    pub seconds: f64,
}

/// One request as this client sent it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Sent {
    pub id: u64,
    pub items: usize,
    /// From the start of the write to the reply (or the failure).
    pub host: Duration,
    /// Whether the request failed as a whole (its server was discarded).
    pub failed: bool,
}

/// The most requests of one reader whose timings are kept until they are
/// taken ([`Ledger::take`]); past it the oldest are dropped, and counted.
pub(super) const MAX_KEPT: usize = 256;

/// The requests one reader sent and what its servers' stderr said about
/// them, by request id. Shared with the stderr drain of each server. Only
/// requests this client has opened ([`Ledger::open`]) and not yet taken are
/// known: a server's record of any other id is dropped, and at most
/// [`MAX_KEPT`] requests are kept, so nothing grows if nobody takes them.
#[derive(Debug, Default)]
pub(super) struct Ledger {
    book: Mutex<Book>,
    arrived: Condvar,
}

/// What a [`Ledger`] keeps.
#[derive(Debug, Default)]
struct Book {
    /// The requests opened and not yet taken, oldest first: their records
    /// are accepted.
    open: VecDeque<u64>,
    /// The servers' records of open requests.
    records: HashMap<u64, Record>,
    /// The open requests that were sent, in order.
    sent: Vec<Sent>,
    /// Requests dropped unread because more than [`MAX_KEPT`] were open.
    dropped: usize,
}

impl Ledger {
    /// Request `id` is about to be sent: its server's record is accepted
    /// from now on (the server writes it before its reply). The oldest
    /// requests over [`MAX_KEPT`] are dropped.
    pub(super) fn open(&self, id: u64) {
        let mut book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        book.open.push_back(id);
        while book.open.len() > MAX_KEPT {
            if let Some(old) = book.open.pop_front() {
                book.records.remove(&old);
                book.sent.retain(|s| s.id != old);
                book.dropped += 1;
            }
        }
    }

    /// A server's record of request `id`: kept only if `id` is open.
    pub(super) fn record(&self, id: u64, record: Record) {
        let mut book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        if book.open.contains(&id) {
            book.records.insert(id, record);
            drop(book);
            self.arrived.notify_all();
        }
    }

    /// A request this client sent (kept only if it is open).
    pub(super) fn sent(&self, sent: Sent) {
        let mut book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        if book.open.contains(&sent.id) {
            book.sent.push(sent);
        }
    }

    /// Every request sent since the last call, each with its server's
    /// record, and how many requests were dropped unread since then. The
    /// record of a request that did not fail is waited for up to `wait` in
    /// all (the server writes it before its reply, but the drain may not
    /// have read it yet). The requests taken are closed: a record of one
    /// that comes later is dropped.
    pub(super) fn take(&self, wait: Duration) -> (Vec<(Sent, Option<Record>)>, usize) {
        let until = Instant::now() + wait;
        let mut book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            let missing = book
                .sent
                .iter()
                .any(|s| !s.failed && !book.records.contains_key(&s.id));
            let left = until.saturating_duration_since(Instant::now());
            if !missing || left.is_zero() {
                break;
            }
            book = self
                .arrived
                .wait_timeout(book, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        let sent = std::mem::take(&mut book.sent);
        let out = sent
            .iter()
            .map(|s| (*s, book.records.remove(&s.id)))
            .collect();
        book.open.retain(|id| !sent.iter().any(|s| s.id == *id));
        (out, std::mem::take(&mut book.dropped))
    }

    /// How many records and sent requests it holds (for the tests).
    #[cfg(test)]
    fn held(&self) -> (usize, usize, usize) {
        let book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        (book.open.len(), book.records.len(), book.sent.len())
    }
}

/// The line that says `dropped` requests' timings of reader `reader` were
/// not kept.
pub(super) fn render_dropped(reader: &str, dropped: usize) -> String {
    format!("engine request: {reader}: the timings of {dropped} earlier requests were not kept")
}

/// The stderr drain's reading of one server's lines: a timings line waits
/// for the request's line that follows it.
#[derive(Debug)]
pub(super) struct Lines {
    kind: EngineKind,
    timings: Option<Vec<f64>>,
}

impl Lines {
    pub(super) fn new(kind: EngineKind) -> Self {
        Self {
            kind,
            timings: None,
        }
    }

    /// Look at one line (without its newline); only the two formats count.
    pub(super) fn line(&mut self, line: &str, ledger: &Ledger) {
        if let Some(timings) = parse_timings(self.kind, line) {
            self.timings = Some(timings);
        } else if let Some((id, seconds)) = parse_request(self.kind, line) {
            ledger.record(
                id,
                Record {
                    timings: self.timings.take(),
                    seconds,
                },
            );
        }
    }
}

/// The report's line for one request of reader `reader` (its label): what
/// was sent, the server's phase timings (or that it gave none), and the
/// time this client saw. Numbers and the label only.
pub(super) fn render(
    reader: &str,
    kind: EngineKind,
    sent: &Sent,
    record: Option<&Record>,
) -> String {
    let mut line = format!(
        "engine request: {reader} #{}: {} items sent",
        sent.id, sent.items
    );
    if sent.failed {
        line.push_str(", failed");
    }
    match record.and_then(|r| r.timings.as_deref()) {
        Some(t) if kind == EngineKind::Paddle && t.len() == 12 => {
            let _ = write!(
                line,
                "; {:.0} crops, {:.0} batches, {:.0} patches, {:.0} steps, {:.0} tokens, \
                 {:.0} regrows; preparation {:.3} s, vision {:.3} s (waited {:.3} s), \
                 prefill {:.3} s, decode {:.3} s, wall {:.3} s",
                t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11]
            );
        }
        Some(t) if kind == EngineKind::Ovis && t.len() == 13 => {
            let _ = write!(
                line,
                "; {:.0} pages, {:.0} rows, {:.0} steps, {:.0} tokens; preparation {:.3} s \
                 (waited {:.3} s), vision {:.3} s, embed {:.3} s, prefill {:.3} s, \
                 decode {:.3} s (wall {:.3} s), detok {:.3} s, wall {:.3} s",
                t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12]
            );
        }
        _ => line.push_str("; no phase timings from the server"),
    }
    if let Some(record) = record {
        let _ = write!(line, "; server {:.2} s", record.seconds);
    }
    let _ = write!(line, "; host {:.3} s", sent.host.as_secs_f64());
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    const PADDLE_LINE: &str = "paddle-serve: timings: 48 crops, 1 batches, 31584 patches, \
        190 steps, 1270 tokens, 0 regrows; preprocess 0.016, vision 2.970 (wait 2.985), \
        prefill 0.468, decode 0.716, wall 4.240 s";
    const OVIS_LINE: &str = "ovis-serve: timings: 3 pages, 3 rows, 410 steps, 1200 tokens; \
        prep 0.120 (wait 0.010), vision 1.500, embed 0.020, prefill 0.900, decode 6.100 gpu / \
        6.400 wall, detok 0.003, total 9.100 s";

    #[test]
    fn the_servers_timings_lines_give_their_numbers() {
        assert_eq!(
            parse_timings(EngineKind::Paddle, PADDLE_LINE),
            Some(vec![
                48.0, 1.0, 31584.0, 190.0, 1270.0, 0.0, 0.016, 2.970, 2.985, 0.468, 0.716, 4.240
            ])
        );
        assert_eq!(
            parse_timings(EngineKind::Ovis, OVIS_LINE).map(|t| t.len()),
            Some(13)
        );
        // A line of the other engine is not this one's.
        assert_eq!(parse_timings(EngineKind::Ovis, PADDLE_LINE), None);
        assert_eq!(
            parse_request(
                EngineKind::Paddle,
                "paddle-serve: request 17: 48 items, 47 ok, 1 failed, 9.81 s"
            ),
            Some((17, 9.81))
        );
        assert_eq!(
            parse_request(
                EngineKind::Ovis,
                "ovis-serve: request 3: 2 items, 0 ok, 2 failed, 0.50 s, engine panicked, exiting"
            ),
            Some((3, 0.5))
        );
    }

    #[test]
    fn a_line_that_is_not_exactly_the_format_is_never_kept() {
        let bad = [
            // Words where a number goes.
            PADDLE_LINE.replace("48 crops", "invoice crops"),
            PADDLE_LINE.replace("4.240", "4.240e3"),
            PADDLE_LINE.replace("0.716", "-0.716"),
            PADDLE_LINE.replace("0.716", "NaN"),
            PADDLE_LINE.replace("0.716", ".716"),
            PADDLE_LINE.replace("0.716", "0."),
            PADDLE_LINE.replace("0.716", "0.7.16"),
            // Anything before, after or between the pieces.
            format!("{PADDLE_LINE} Dear Sir"),
            format!("x{PADDLE_LINE}"),
            PADDLE_LINE.replace(" crops, ", " crops of the letter, "),
            PADDLE_LINE.replace(", ", ",  "),
            "paddle-serve: model loaded in 0.12 s".to_owned(),
            "paddle-serve: internal error at src/api.rs:12".to_owned(),
            "paddle-serve: timings:".to_owned(),
            String::new(),
        ];
        for line in &bad {
            assert_eq!(parse_timings(EngineKind::Paddle, line), None, "{line}");
        }
        for line in [
            "paddle-serve: request 17: 48 items, 47 ok, 1 failed, 9.81 s and more",
            "paddle-serve: request 17: secret items, 47 ok, 1 failed, 9.81 s",
            "paddle-serve: request -1: 48 items, 47 ok, 1 failed, 9.81 s",
            "paddle-serve: request 1.5: 48 items, 47 ok, 1 failed, 9.81 s",
            "ovis-serve: request 17: 48 items, 47 ok, 1 failed, 9.81 s",
        ] {
            assert_eq!(parse_request(EngineKind::Paddle, line), None, "{line}");
        }
    }

    #[test]
    fn a_timings_line_goes_with_the_request_line_after_it() {
        let ledger = Ledger::default();
        for id in [4, 5, 6] {
            ledger.open(id);
        }
        let mut lines = Lines::new(EngineKind::Paddle);
        for line in [
            "paddle-serve: model loaded in 0.12 s",
            PADDLE_LINE,
            "a line with page text in it",
            "paddle-serve: request 4: 48 items, 48 ok, 0 failed, 4.25 s",
            // A request with no timings line before it.
            "paddle-serve: request 5: 1 items, 1 ok, 0 failed, 0.10 s",
        ] {
            lines.line(line, &ledger);
        }
        for (id, items) in [(4, 48), (5, 1), (6, 2)] {
            ledger.sent(Sent {
                id,
                items,
                host: Duration::from_millis(4300),
                failed: id == 6,
            });
        }
        let (taken, dropped) = ledger.take(Duration::from_millis(10));
        assert_eq!(dropped, 0);
        let rendered: Vec<String> = taken
            .iter()
            .map(|(sent, record)| {
                render("engine:paddle", EngineKind::Paddle, sent, record.as_ref())
            })
            .collect();
        assert_eq!(
            rendered[0],
            "engine request: engine:paddle #4: 48 items sent; 48 crops, 1 batches, 31584 patches, \
             190 steps, 1270 tokens, 0 regrows; preparation 0.016 s, vision 2.970 s (waited \
             2.985 s), prefill 0.468 s, decode 0.716 s, wall 4.240 s; server 4.25 s; host 4.300 s"
        );
        assert_eq!(
            rendered[1],
            "engine request: engine:paddle #5: 1 items sent; no phase timings from the server; \
             server 0.10 s; host 4.300 s"
        );
        assert_eq!(
            rendered[2],
            "engine request: engine:paddle #6: 2 items sent, failed; no phase timings from the \
             server; host 4.300 s"
        );
        assert!(rendered.iter().all(|l| !l.contains("text")));
        // Taken once, and nothing is held after.
        assert!(ledger.take(Duration::ZERO).0.is_empty());
        assert_eq!(ledger.held(), (0, 0, 0));
    }

    #[test]
    fn a_record_of_a_request_not_in_flight_is_dropped() {
        let ledger = Ledger::default();
        let mut lines = Lines::new(EngineKind::Paddle);
        // A server writing lines for ids this client never sent: none kept.
        for id in 0..1000 {
            lines.line(PADDLE_LINE, &ledger);
            lines.line(
                &format!("paddle-serve: request {id}: 1 items, 1 ok, 0 failed, 0.10 s"),
                &ledger,
            );
        }
        assert_eq!(ledger.held(), (0, 0, 0));
        // A record that comes after its request was taken is dropped too.
        ledger.open(7);
        ledger.sent(Sent {
            id: 7,
            items: 1,
            host: Duration::from_millis(5),
            failed: true,
        });
        assert_eq!(ledger.take(Duration::ZERO).0.len(), 1);
        lines.line(
            "paddle-serve: request 7: 1 items, 1 ok, 0 failed, 0.10 s",
            &ledger,
        );
        assert_eq!(ledger.held(), (0, 0, 0));
    }

    #[test]
    fn requests_nobody_takes_are_held_to_the_limit_and_counted() {
        let ledger = Ledger::default();
        let mut lines = Lines::new(EngineKind::Paddle);
        for id in 0..1000_u64 {
            ledger.open(id);
            lines.line(
                &format!("paddle-serve: request {id}: 1 items, 1 ok, 0 failed, 0.10 s"),
                &ledger,
            );
            ledger.sent(Sent {
                id,
                items: 1,
                host: Duration::from_millis(5),
                failed: false,
            });
            let (open, records, sent) = ledger.held();
            assert!(open <= MAX_KEPT && records <= MAX_KEPT && sent <= MAX_KEPT);
        }
        let (taken, dropped) = ledger.take(Duration::ZERO);
        assert_eq!(taken.len(), MAX_KEPT);
        assert_eq!(dropped, 1000 - MAX_KEPT);
        // The newest are kept, with their records.
        assert_eq!(taken[0].0.id, 1000 - MAX_KEPT as u64);
        assert!(taken.iter().all(|(_, record)| record.is_some()));
        assert_eq!(
            render_dropped("engine:paddle", dropped),
            "engine request: engine:paddle: the timings of 744 earlier requests were not kept"
        );
        assert_eq!(ledger.held(), (0, 0, 0));
    }

    #[test]
    fn an_ovis_request_reports_its_own_phases() {
        let ledger = Ledger::default();
        ledger.open(0);
        let mut lines = Lines::new(EngineKind::Ovis);
        lines.line(OVIS_LINE, &ledger);
        lines.line(
            "ovis-serve: request 0: 3 items, 3 ok, 0 failed, 9.20 s",
            &ledger,
        );
        ledger.sent(Sent {
            id: 0,
            items: 3,
            host: Duration::from_secs(10),
            failed: false,
        });
        let (sent, record) = &ledger.take(Duration::ZERO).0[0];
        assert_eq!(
            render("engine:ovis", EngineKind::Ovis, sent, record.as_ref()),
            "engine request: engine:ovis #0: 3 items sent; 3 pages, 3 rows, 410 steps, 1200 \
             tokens; preparation 0.120 s (waited 0.010 s), vision 1.500 s, embed 0.020 s, \
             prefill 0.900 s, decode 6.100 s (wall 6.400 s), detok 0.003 s, wall 9.100 s; \
             server 9.20 s; host 10.000 s"
        );
    }
}
