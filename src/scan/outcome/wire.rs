//! A [`JobResult`] as JSON, for the pipe between the daemon and its job
//! worker (`crate::daemon::worker`). Both ends are this program, so the form
//! is private to it: every field is kept, and reading it back gives an equal
//! result. The one loss: an [`io::ErrorKind`] this program does not list
//! (24 common kinds are) comes back as [`io::ErrorKind::Other`].
//!
//! The JSON holds what the result holds: the published file's path (a name a
//! model may have written) and error messages. It goes only through the pipe
//! and is never logged.

use std::io;
use std::path::PathBuf;

use serde_json::{Map, Value, json};

use super::{Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus, SpoolFate};
use crate::esci2::token::DeviceError;
use crate::trigger::Feeder;

/// The error kinds carried by name; any other is sent as `Other`.
const KINDS: [io::ErrorKind; 24] = [
    io::ErrorKind::NotFound,
    io::ErrorKind::PermissionDenied,
    io::ErrorKind::ConnectionRefused,
    io::ErrorKind::ConnectionReset,
    io::ErrorKind::HostUnreachable,
    io::ErrorKind::NetworkUnreachable,
    io::ErrorKind::ConnectionAborted,
    io::ErrorKind::NotConnected,
    io::ErrorKind::AddrInUse,
    io::ErrorKind::AddrNotAvailable,
    io::ErrorKind::NetworkDown,
    io::ErrorKind::BrokenPipe,
    io::ErrorKind::AlreadyExists,
    io::ErrorKind::WouldBlock,
    io::ErrorKind::InvalidInput,
    io::ErrorKind::InvalidData,
    io::ErrorKind::TimedOut,
    io::ErrorKind::WriteZero,
    io::ErrorKind::StorageFull,
    io::ErrorKind::Interrupted,
    io::ErrorKind::Unsupported,
    io::ErrorKind::UnexpectedEof,
    io::ErrorKind::OutOfMemory,
    io::ErrorKind::Other,
];

fn kind_name(kind: io::ErrorKind) -> String {
    format!("{kind:?}")
}

fn kind_from(name: &str) -> io::ErrorKind {
    KINDS
        .iter()
        .copied()
        .find(|kind| kind_name(*kind) == name)
        .unwrap_or(io::ErrorKind::Other)
}

fn feeder_name(feeder: Option<Feeder>) -> Value {
    match feeder {
        Some(Feeder::Empty) => json!("empty"),
        Some(Feeder::Loaded) => json!("loaded"),
        None => Value::Null,
    }
}

fn failure_json(failure: &Failure) -> Value {
    match failure {
        Failure::Unreachable(kind) => json!({"kind": "unreachable", "io": kind_name(*kind)}),
        Failure::Busy => json!({"kind": "busy"}),
        Failure::Device(e) => json!({"kind": "device", "part": e.part, "reason": e.reason}),
        Failure::Cancelled => json!({"kind": "cancelled"}),
        Failure::Stalled => json!({"kind": "stalled"}),
        Failure::ConnectionLost(kind) => {
            json!({"kind": "connection-lost", "io": kind_name(*kind)})
        }
        Failure::Protocol(why) => json!({"kind": "protocol", "why": why}),
        Failure::Spool(why) => json!({"kind": "spool", "why": why}),
        Failure::Limit(why) => json!({"kind": "limit", "why": why}),
        Failure::NotStarted(why) => json!({"kind": "not-started", "why": why}),
        Failure::Interrupted => json!({"kind": "interrupted"}),
    }
}

fn document_json(document: &Document) -> Value {
    match document {
        Document::Published {
            path,
            pages,
            incomplete,
            model_named,
        } => json!({
            "published": path.to_string_lossy(),
            "pages": pages,
            "incomplete": incomplete,
            "model_named": model_named,
        }),
        Document::NotPublished(why) => {
            let (kind, text) = match why {
                NoDocument::NothingScanned => ("nothing-scanned", None),
                NoDocument::KeptByPolicy => ("kept-by-policy", None),
                NoDocument::AllBlank => ("all-blank", None),
                NoDocument::Failed(why) => ("failed", Some(why)),
                NoDocument::VisionTimeout(why) => ("vision-timeout", Some(why)),
                NoDocument::Deferred => ("deferred", None),
            };
            json!({"not_published": kind, "why": text})
        }
    }
}

/// The result as a JSON object.
#[must_use]
pub fn to_json(result: &JobResult) -> Value {
    json!({
        "job_id": result.job_id,
        "scan": match &result.scan {
            ScanEnd::Complete => json!("complete"),
            ScanEnd::EmptyFeeder => json!("empty-feeder"),
            ScanEnd::Failed(failure) => json!({"failed": failure_json(failure)}),
        },
        "link": match result.scanner.link {
            Link::Up => "up",
            Link::Lost => "lost",
        },
        "feeder": feeder_name(result.scanner.feeder),
        "sides_scanned": result.sides_scanned,
        "blank_dropped": result.blank_dropped,
        "show_through_dropped": result.show_through_dropped,
        "document": document_json(&result.document),
        "spool": match &result.spool {
            SpoolFate::Removed => Value::Null,
            SpoolFate::Kept(dir) => json!(dir.to_string_lossy()),
        },
        "warnings": result.warnings,
    })
}

fn text(map: &Map<String, Value>, key: &str) -> Result<String, String> {
    map.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("{key} is not text"))
}

fn count(map: &Map<String, Value>, key: &str) -> Result<usize, String> {
    map.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("{key} is not a count"))
}

fn flag(map: &Map<String, Value>, key: &str) -> Result<bool, String> {
    map.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("{key} is not true or false"))
}

fn counts(map: &Map<String, Value>, key: &str) -> Result<Vec<usize>, String> {
    map.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key} is not a list"))?
        .iter()
        .map(|n| {
            n.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("{key} holds a value that is not a count"))
        })
        .collect()
}

fn code(map: &Map<String, Value>, key: &str) -> Result<[u8; 4], String> {
    let bytes: Vec<u8> = map
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key} is not a list"))?
        .iter()
        .map(|b| b.as_u64().and_then(|b| u8::try_from(b).ok()))
        .collect::<Option<_>>()
        .ok_or_else(|| format!("{key} holds a value that is not a byte"))?;
    bytes
        .try_into()
        .map_err(|_| format!("{key} is not four bytes"))
}

fn failure_from(value: &Value) -> Result<Failure, String> {
    let map = value.as_object().ok_or("a failure is not an object")?;
    let io = || {
        map.get("io")
            .and_then(Value::as_str)
            .map_or(io::ErrorKind::Other, kind_from)
    };
    Ok(match text(map, "kind")?.as_str() {
        "unreachable" => Failure::Unreachable(io()),
        "busy" => Failure::Busy,
        "device" => Failure::Device(DeviceError {
            part: code(map, "part")?,
            reason: code(map, "reason")?,
        }),
        "cancelled" => Failure::Cancelled,
        "stalled" => Failure::Stalled,
        "connection-lost" => Failure::ConnectionLost(io()),
        "protocol" => Failure::Protocol(text(map, "why")?),
        "spool" => Failure::Spool(text(map, "why")?),
        "limit" => Failure::Limit(text(map, "why")?),
        "not-started" => Failure::NotStarted(text(map, "why")?),
        "interrupted" => Failure::Interrupted,
        other => return Err(format!("unknown failure kind {other:?}")),
    })
}

fn document_from(value: &Value) -> Result<Document, String> {
    let map = value.as_object().ok_or("the document is not an object")?;
    if map.contains_key("published") {
        return Ok(Document::Published {
            path: PathBuf::from(text(map, "published")?),
            pages: count(map, "pages")?,
            incomplete: flag(map, "incomplete")?,
            model_named: flag(map, "model_named")?,
        });
    }
    let why = || text(map, "why");
    Ok(Document::NotPublished(
        match text(map, "not_published")?.as_str() {
            "nothing-scanned" => NoDocument::NothingScanned,
            "kept-by-policy" => NoDocument::KeptByPolicy,
            "all-blank" => NoDocument::AllBlank,
            "failed" => NoDocument::Failed(why()?),
            "vision-timeout" => NoDocument::VisionTimeout(why()?),
            "deferred" => NoDocument::Deferred,
            other => return Err(format!("unknown kind of unpublished document {other:?}")),
        },
    ))
}

/// The result back from [`to_json`]'s form.
///
/// # Errors
/// What in the JSON is not a result's.
pub fn from_json(value: &Value) -> Result<JobResult, String> {
    let map = value.as_object().ok_or("the result is not an object")?;
    let scan = match map.get("scan") {
        Some(Value::String(s)) if s == "complete" => ScanEnd::Complete,
        Some(Value::String(s)) if s == "empty-feeder" => ScanEnd::EmptyFeeder,
        Some(Value::Object(o)) => ScanEnd::Failed(failure_from(
            o.get("failed").ok_or("the scan's failure is missing")?,
        )?),
        _ => return Err("the scan's end is not one this program writes".to_owned()),
    };
    let link = match text(map, "link")?.as_str() {
        "up" => Link::Up,
        "lost" => Link::Lost,
        other => return Err(format!("unknown link {other:?}")),
    };
    let feeder = match map.get("feeder") {
        Some(Value::Null) | None => None,
        Some(Value::String(s)) if s == "empty" => Some(Feeder::Empty),
        Some(Value::String(s)) if s == "loaded" => Some(Feeder::Loaded),
        _ => return Err("the feeder is not one this program writes".to_owned()),
    };
    let spool = match map.get("spool") {
        Some(Value::Null) | None => SpoolFate::Removed,
        Some(Value::String(dir)) => SpoolFate::Kept(PathBuf::from(dir)),
        _ => return Err("the spool is not a path".to_owned()),
    };
    let warnings = map
        .get("warnings")
        .and_then(Value::as_array)
        .ok_or("the warnings are not a list")?
        .iter()
        .map(|w| w.as_str().map(str::to_owned).ok_or("a warning is not text"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(JobResult {
        job_id: text(map, "job_id")?,
        scan,
        scanner: ScannerStatus { link, feeder },
        sides_scanned: count(map, "sides_scanned")?,
        blank_dropped: counts(map, "blank_dropped")?,
        show_through_dropped: counts(map, "show_through_dropped")?,
        document: document_from(map.get("document").ok_or("the document is missing")?)?,
        spool,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> JobResult {
        JobResult {
            job_id: "20261206-143012-ab12".to_owned(),
            scan: ScanEnd::Complete,
            scanner: ScannerStatus {
                link: Link::Up,
                feeder: Some(Feeder::Empty),
            },
            sides_scanned: 6,
            blank_dropped: vec![1, 3],
            show_through_dropped: vec![3],
            document: Document::Published {
                path: PathBuf::from("/tmp/out/2026-12-06 Bill.pdf"),
                pages: 4,
                incomplete: false,
                model_named: true,
            },
            spool: SpoolFate::Removed,
            warnings: vec!["page 2: one warning".to_owned()],
        }
    }

    fn round_trip(result: &JobResult) -> JobResult {
        let text = to_json(result).to_string();
        let value: Value = serde_json::from_str(&text).unwrap();
        from_json(&value).unwrap()
    }

    #[test]
    fn every_kind_of_result_comes_back_equal() {
        let failures = [
            Failure::Unreachable(io::ErrorKind::ConnectionRefused),
            Failure::Busy,
            Failure::Device(DeviceError {
                part: *b"ADF ",
                reason: [b'P', b'J', 0xff, b' '],
            }),
            Failure::Cancelled,
            Failure::Stalled,
            Failure::ConnectionLost(io::ErrorKind::TimedOut),
            Failure::Protocol("a frame".to_owned()),
            Failure::Spool("disk".to_owned()),
            Failure::Limit("too many sides".to_owned()),
            Failure::NotStarted("no out dir".to_owned()),
            Failure::Interrupted,
        ];
        let documents = [
            NoDocument::NothingScanned,
            NoDocument::KeptByPolicy,
            NoDocument::AllBlank,
            NoDocument::Failed("page 2".to_owned()),
            NoDocument::VisionTimeout("page 3".to_owned()),
            NoDocument::Deferred,
        ];
        let mut results = vec![base()];
        for failure in failures {
            results.push(JobResult {
                scan: ScanEnd::Failed(failure),
                scanner: ScannerStatus {
                    link: Link::Lost,
                    feeder: None,
                },
                ..base()
            });
        }
        for document in documents {
            results.push(JobResult {
                scan: ScanEnd::EmptyFeeder,
                scanner: ScannerStatus {
                    link: Link::Up,
                    feeder: Some(Feeder::Loaded),
                },
                document: Document::NotPublished(document),
                spool: SpoolFate::Kept(PathBuf::from("/tmp/spool/job")),
                ..base()
            });
        }
        for result in &results {
            assert_eq!(&round_trip(result), result);
        }
    }

    #[test]
    fn an_error_kind_it_does_not_list_comes_back_as_other() {
        let result = JobResult {
            scan: ScanEnd::Failed(Failure::Unreachable(io::ErrorKind::Deadlock)),
            ..base()
        };
        assert_eq!(
            round_trip(&result).scan,
            ScanEnd::Failed(Failure::Unreachable(io::ErrorKind::Other))
        );
    }

    #[test]
    fn a_damaged_form_is_an_error_not_a_guess() {
        for bad in [
            json!(null),
            json!({}),
            json!({"scan": "complete"}),
            {
                let mut v = to_json(&base());
                v["scan"] = json!({"failed": {"kind": "exploded"}});
                v
            },
            {
                let mut v = to_json(&base());
                v["blank_dropped"] = json!([-1]);
                v
            },
        ] {
            assert!(from_json(&bad).is_err(), "{bad}");
        }
    }
}
