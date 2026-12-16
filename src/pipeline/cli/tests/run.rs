//! `scand process` end to end on files in a scratch directory, with a fake
//! recogniser in place of Apple Vision (Vision does not run in the sandbox).
//!
//! These tests cover what the command does to the filesystem: the staging
//! file, the no-replace publish, the sidecar and dump files, and the checks
//! that must fail before any OCR or upload happens (the recogniser records
//! whether it was called).

use std::cell::Cell;
use std::ffi::OsString;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::super::run_with;
use crate::vision::{self, Point, Rect, VisionError};

const JPEG: &[u8] = include_bytes!("../../../../tests/fixtures/tiny-baseline.jpg");

/// A scratch directory that removes itself.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("scand-run-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir.canonicalize().unwrap())
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// A page image in the directory.
    fn page(&self, name: &str) -> PathBuf {
        let path = self.path(name);
        fs::write(&path, JPEG).unwrap();
        path
    }

    /// The names in the directory, sorted.
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // Directories a test made unwritable must be removable again.
        let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn mode(path: &Path) -> u32 {
    fs::metadata(path).unwrap().permissions().mode() & 0o777
}

/// A small count as a coordinate multiplier.
fn f(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(0))
}

fn line(text: &str, y: f64) -> vision::Line {
    let right = 1.0 + 50.0 * f(text.split(' ').count()) - 5.0;
    let bounds = Rect {
        x: 1.0,
        y,
        width: right - 1.0,
        height: 10.0,
    };
    let corners = [
        Point { x: 1.0, y },
        Point { x: right, y },
        Point {
            x: right,
            y: y + 10.0,
        },
        Point {
            x: 1.0,
            y: y + 10.0,
        },
    ];
    let words = text
        .split(' ')
        .enumerate()
        .map(|(i, w)| {
            let bounds = Rect {
                x: 1.0 + 50.0 * f(i),
                y,
                width: 45.0,
                height: 10.0,
            };
            vision::Word {
                text: w.to_owned(),
                bounds,
                corners: [
                    Point {
                        x: bounds.x,
                        y: bounds.y,
                    },
                    Point {
                        x: bounds.x + 45.0,
                        y: bounds.y,
                    },
                    Point {
                        x: bounds.x + 45.0,
                        y: bounds.y + 10.0,
                    },
                    Point {
                        x: bounds.x,
                        y: bounds.y + 10.0,
                    },
                ],
            }
        })
        .collect();
    vision::Line {
        text: text.to_owned(),
        candidates: vec![text.to_owned()],
        bounds,
        corners,
        words,
    }
}

fn page_with(text: &str) -> vision::Page {
    vision::Page {
        width: 16,
        height: 16,
        lines: vec![line(text, 2.0)],
    }
}

/// What a run printed, its status, and how often it asked Vision.
struct Run {
    status: u8,
    stderr: String,
    recognised: usize,
}

fn go_with(args: &[OsString], during: &dyn Fn()) -> Run {
    go_text(args, "Hello world", during)
}

/// A run in which Vision reads `text` on every page.
fn go_text(args: &[OsString], text: &str, during: &dyn Fn()) -> Run {
    go_page(args, &|| page_with(text), during)
}

/// A run in which Vision reads the page `make` builds on every page.
fn go_page(args: &[OsString], make: &dyn Fn() -> vision::Page, during: &dyn Fn()) -> Run {
    let recognised = Cell::new(0);
    let mut err = Vec::new();
    let status = run_with(args, &mut err, &|images: &[Vec<u8>]| {
        recognised.set(recognised.get() + 1);
        during();
        images.iter().map(|_| Ok(make())).collect()
    });
    Run {
        status,
        stderr: String::from_utf8(err).unwrap(),
        recognised: recognised.get(),
    }
}

/// `--out OUT PAGE`.
fn simple(out: &Path, page: &Path, extra: &[&str]) -> Vec<OsString> {
    let mut list = vec![OsString::from("--out"), out.as_os_str().to_owned()];
    list.extend(extra.iter().map(OsString::from));
    list.push(page.as_os_str().to_owned());
    list
}

fn go(args: &[OsString]) -> Run {
    go_with(args, &|| {})
}

// ---- A1: the staging file -------------------------------------------------

#[test]
fn a01_a_part_file_that_is_already_there_is_left_alone() {
    let dir = Scratch::new("a01-existing");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    fs::write(dir.path("out.pdf.part"), "precious").unwrap();
    let run = go(&simple(&out, &page, &[]));
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert_eq!(
        fs::read_to_string(dir.path("out.pdf.part")).unwrap(),
        "precious"
    );
}

#[test]
fn a01_a_symlink_at_the_old_staging_name_is_not_followed() {
    let dir = Scratch::new("a01-symlink");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let victim = dir.path("victim.txt");
    fs::write(&victim, "keep me").unwrap();
    symlink(&victim, dir.path("out.pdf.part")).unwrap();
    let run = go(&simple(&out, &page, &[]));
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep me");
}

#[test]
fn a01_the_published_file_is_owner_only() {
    let dir = Scratch::new("a01-mode");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let run = go(&simple(&out, &page, &[]));
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert_eq!(mode(&out), 0o600);
}

#[test]
fn a01_a_failed_run_leaves_nothing_behind_and_touches_nothing_else() {
    let dir = Scratch::new("a01-fail");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    fs::write(dir.path("out.pdf.part"), "precious").unwrap();
    let mut err = Vec::new();
    let recognise = |images: &[Vec<u8>]| -> Vec<Result<vision::Page, VisionError>> {
        images
            .iter()
            .map(|_| Err(VisionError::UndecodableImage))
            .collect()
    };
    let status = run_with(&simple(&out, &page, &[]), &mut err, &recognise);
    assert_eq!(status, 1);
    assert_eq!(dir.names(), ["out.pdf.part", "p.jpg"]);
    assert_eq!(
        fs::read_to_string(dir.path("out.pdf.part")).unwrap(),
        "precious"
    );
}

#[test]
fn a_vision_read_that_timed_out_twice_fails_with_status_8_and_writes_nothing() {
    let dir = Scratch::new("vision-timeout");
    let one = dir.page("p1.jpg");
    let two = dir.page("p2.jpg");
    let out = dir.path("out.pdf");
    let mut args = simple(&out, &one, &["--expected", "", "--dump-readings", ""]);
    args[3] = dir.path("out.json").into_os_string();
    args[5] = dir.path("dump").into_os_string();
    args.push(two.into_os_string());
    let mut err = Vec::new();
    // The first page reads; the second timed out on the first read and on
    // the retry (what the watched pool gives).
    let recognise = |images: &[Vec<u8>]| -> Vec<Result<vision::Page, VisionError>> {
        images
            .iter()
            .enumerate()
            .map(|(k, _)| {
                if k == 1 {
                    Err(VisionError::TimedOut {
                        limit: std::time::Duration::from_secs(162),
                        read: vision::ReadKind::Page,
                    })
                } else {
                    Ok(page_with("Hello world"))
                }
            })
            .collect()
    };
    let status = run_with(&args, &mut err, &recognise);
    let text = String::from_utf8(err).unwrap();
    assert_eq!(status, vision::EXIT_VISION_TIMEOUT, "{text}");
    assert!(
        text.contains(
            "page 2: Vision did not answer within 162 s (first read of the page; tried twice)"
        ),
        "{text}"
    );
    assert!(text.contains("nothing was written"), "{text}");
    assert!(!text.contains("Hello"), "{text}");
    // No PDF, no sidecar, no staging file, and the dump directory is gone.
    assert_eq!(dir.names(), ["p1.jpg", "p2.jpg"]);
}

#[test]
fn a_timeout_wins_over_an_ordinary_vision_error_on_an_earlier_page() {
    let dir = Scratch::new("vision-timeout-order");
    let one = dir.page("p1.jpg");
    let two = dir.page("p2.jpg");
    let out = dir.path("out.pdf");
    let mut args = simple(&out, &one, &[]);
    args.push(two.into_os_string());
    let mut err = Vec::new();
    let recognise = |images: &[Vec<u8>]| -> Vec<Result<vision::Page, VisionError>> {
        images
            .iter()
            .enumerate()
            .map(|(k, _)| {
                if k == 0 {
                    Err(VisionError::Request("failed".to_owned()))
                } else {
                    Err(VisionError::TimedOut {
                        limit: std::time::Duration::from_secs(162),
                        read: vision::ReadKind::Page,
                    })
                }
            })
            .collect()
    };
    let status = run_with(&args, &mut err, &recognise);
    let text = String::from_utf8(err).unwrap();
    assert_eq!(status, vision::EXIT_VISION_TIMEOUT, "{text}");
    assert!(text.contains("page 2: Vision did not answer"), "{text}");
    assert_eq!(dir.names(), ["p1.jpg", "p2.jpg"]);
}

#[test]
fn an_orientation_re_read_that_timed_out_fails_the_run_and_names_the_read() {
    let dir = Scratch::new("vision-timeout-turned");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let calls = Cell::new(0);
    let mut err = Vec::new();
    // The first pass reads the page; the forced turn's re-read times out.
    let recognise = |images: &[Vec<u8>]| -> Vec<Result<vision::Page, VisionError>> {
        calls.set(calls.get() + 1);
        images
            .iter()
            .map(|_| {
                if calls.get() == 1 {
                    Ok(page_with("Hello world"))
                } else {
                    Err(VisionError::TimedOut {
                        limit: std::time::Duration::from_secs(130),
                        read: vision::ReadKind::Page,
                    })
                }
            })
            .collect()
    };
    let status = run_with(
        &simple(&out, &page, &["--orientation", "180"]),
        &mut err,
        &recognise,
    );
    let text = String::from_utf8(err).unwrap();
    assert_eq!(status, vision::EXIT_VISION_TIMEOUT, "{text}");
    assert!(
        text.contains(
            "page 1: Vision did not answer within 130 s (re-read of the turned page; tried twice)"
        ),
        "{text}"
    );
    assert_eq!(dir.names(), ["p.jpg"]);
}

// ---- A2: no replacing -----------------------------------------------------

#[test]
fn a02_an_existing_destination_is_never_replaced() {
    let dir = Scratch::new("a02-exists");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    fs::write(&out, "an earlier scan").unwrap();
    let run = go(&simple(&out, &page, &[]));
    assert_eq!(run.status, 1);
    assert!(run.stderr.contains("already exists"), "{}", run.stderr);
    assert_eq!(fs::read_to_string(&out).unwrap(), "an earlier scan");
    assert_eq!(run.recognised, 0, "fail before any OCR");
    assert_eq!(dir.names(), ["out.pdf", "p.jpg"]);
}

#[test]
fn a02_out_may_not_be_an_input() {
    let dir = Scratch::new("a02-input");
    let page = dir.page("p.jpg");
    let run = go(&simple(&page, &page, &[]));
    assert_eq!(run.status, 1);
    assert_eq!(fs::read(&page).unwrap(), JPEG);
    assert_eq!(run.recognised, 0);
}

#[test]
fn a02_a_destination_that_appears_during_the_run_is_not_replaced() {
    let dir = Scratch::new("a02-race");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let late = out.clone();
    let run = go_with(&simple(&out, &page, &[]), &move || {
        fs::write(&late, "appeared meanwhile").unwrap();
    });
    assert_eq!(run.status, 1);
    assert!(run.stderr.contains("already exists"), "{}", run.stderr);
    assert_eq!(fs::read_to_string(&out).unwrap(), "appeared meanwhile");
    assert_eq!(dir.names(), ["out.pdf", "p.jpg"], "no staging file left");
}

// ---- A3: aliases and the sidecar --------------------------------------------

#[test]
fn a03_expected_may_not_be_the_output_or_an_input_however_it_is_spelled() {
    let dir = Scratch::new("a03-alias");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let link = dir.path("link.json");
    symlink(&page, &link).unwrap();
    let respelled = dir.path("sub/../out.pdf");
    fs::create_dir(dir.path("sub")).unwrap();
    for expected in [out.clone(), page.clone(), link, respelled] {
        let mut list = simple(&out, &page, &[]);
        list.insert(2, OsString::from("--expected"));
        list.insert(3, expected.clone().into_os_string());
        let run = go(&list);
        assert_eq!(run.status, 1, "{expected:?}: {}", run.stderr);
        assert_eq!(run.recognised, 0, "{expected:?}: fail before any OCR");
        assert_eq!(fs::read(&page).unwrap(), JPEG);
        assert!(!out.exists());
    }
}

#[test]
fn a03_the_dump_directory_may_not_be_an_input_or_the_output() {
    let dir = Scratch::new("a03-dump");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    for dump in [page.clone(), out.clone(), dir.path("sub/../p.jpg")] {
        let run = go(&simple(
            &out,
            &page,
            &["--dump-readings", dump.to_str().unwrap()],
        ));
        assert_eq!(run.status, 1, "{dump:?}: {}", run.stderr);
        assert_eq!(run.recognised, 0);
        assert_eq!(fs::read(&page).unwrap(), JPEG);
    }
}

#[test]
fn a03_the_sidecar_is_written_owner_only_before_the_pdf_is_published() {
    let dir = Scratch::new("a03-sidecar");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let expected = dir.path("out.json");
    let run = go(&simple(
        &out,
        &page,
        &["--expected", expected.to_str().unwrap()],
    ));
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert_eq!(mode(&expected), 0o600);
    assert_eq!(dir.names(), ["out.json", "out.pdf", "p.jpg"]);
}

#[test]
fn a03_a_sidecar_that_cannot_be_published_stops_the_run_before_the_pdf_is() {
    let dir = Scratch::new("a03-order");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let expected = dir.path("out.json");
    let late = expected.clone();
    let run = go_with(
        &simple(&out, &page, &["--expected", expected.to_str().unwrap()]),
        &move || fs::write(&late, "appeared meanwhile").unwrap(),
    );
    assert_eq!(run.status, 1);
    assert!(!out.exists(), "the PDF is published last: {}", run.stderr);
    assert_eq!(fs::read_to_string(&expected).unwrap(), "appeared meanwhile");
    assert_eq!(dir.names(), ["out.json", "p.jpg"]);
}

#[test]
fn a03_a_sidecar_in_a_missing_directory_fails_before_any_ocr() {
    let dir = Scratch::new("a03-missing");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let expected = dir.path("no-such-dir/out.json");
    let run = go(&simple(
        &out,
        &page,
        &["--expected", expected.to_str().unwrap()],
    ));
    assert_eq!(run.status, 1);
    assert_eq!(run.recognised, 0);
    assert!(!out.exists());
}

// ---- A15: truncated JPEGs ----------------------------------------------------

#[test]
fn a15_a_jpeg_without_an_end_marker_is_refused_before_any_work() {
    let dir = Scratch::new("a15-truncated");
    let page = dir.path("cut.jpg");
    fs::write(&page, &JPEG[..JPEG.len() - 10]).unwrap();
    let out = dir.path("out.pdf");
    let run = go(&simple(&out, &page, &[]));
    assert_eq!(run.status, 1);
    assert!(run.stderr.contains("cut.jpg"), "{}", run.stderr);
    assert_eq!(run.recognised, 0);
    assert!(!out.exists());
}

#[test]
fn a15_trailing_zero_padding_after_the_end_marker_is_fine() {
    let dir = Scratch::new("a15-padded");
    let page = dir.path("padded.jpg");
    let mut bytes = JPEG.to_vec();
    bytes.extend_from_slice(&[0; 32]);
    fs::write(&page, bytes).unwrap();
    let out = dir.path("out.pdf");
    let run = go(&simple(&out, &page, &[]));
    assert_eq!(run.status, 0, "{}", run.stderr);
}

// ---- A16: the dump directory -------------------------------------------------

#[test]
fn a16_a_dump_directory_that_is_not_empty_is_refused_before_any_ocr() {
    let dir = Scratch::new("a16-stale");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let dump = dir.path("dump");
    fs::create_dir(&dump).unwrap();
    fs::write(dump.join("page-1-old.txt"), "stale").unwrap();
    let run = go(&simple(
        &out,
        &page,
        &["--dump-readings", dump.to_str().unwrap()],
    ));
    assert_eq!(run.status, 1);
    assert_eq!(run.recognised, 0);
    assert_eq!(
        fs::read_to_string(dump.join("page-1-old.txt")).unwrap(),
        "stale"
    );
}

// ---- A17: the destination must be writable before any OCR -----------------------

#[test]
fn a17_a_destination_directory_that_cannot_be_written_fails_before_any_ocr() {
    let dir = Scratch::new("a17-readonly");
    let page = dir.page("p.jpg");
    fs::create_dir(dir.path("locked")).unwrap();
    fs::set_permissions(dir.path("locked"), fs::Permissions::from_mode(0o555)).unwrap();
    let out = dir.path("locked/out.pdf");
    let run = go(&simple(&out, &page, &[]));
    fs::set_permissions(dir.path("locked"), fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(run.status, 1);
    assert_eq!(run.recognised, 0, "the page must not be read before this");
}

#[test]
fn a17_a_missing_destination_directory_fails_before_any_ocr() {
    let dir = Scratch::new("a17-missing");
    let page = dir.page("p.jpg");
    let out = dir.path("nowhere/out.pdf");
    let run = go(&simple(&out, &page, &[]));
    assert_eq!(run.status, 1);
    assert_eq!(run.recognised, 0);
}

// ---- A8: words that miss the text layer are reported, and --strict refuses them ----

/// "Hello world" with a second line whose words have no width: no writer can
/// place them, and no geometry can save them.
fn page_with_a_lost_line() -> vision::Page {
    let mut lost = line("lost words", 20.0);
    for w in &mut lost.words {
        w.bounds.width = 0.0;
    }
    lost.corners = [Point {
        x: f64::NAN,
        y: 0.0,
    }; 4];
    vision::Page {
        width: 16,
        height: 16,
        lines: vec![line("Hello world", 2.0), lost],
    }
}

#[test]
fn a8_by_default_the_pdf_is_published_and_the_missing_words_are_reported() {
    let dir = Scratch::new("a8-default");
    let out = dir.path("out.pdf");
    let args = simple(&out, &dir.page("p.jpg"), &[]);
    let run = go_page(&args, &page_with_a_lost_line, &|| {});
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert!(out.exists());
    assert!(
        run.stderr
            .contains("2 words are missing from the text layer"),
        "{}",
        run.stderr
    );
    assert!(run.stderr.contains("page 1"), "{}", run.stderr);
}

#[test]
fn a8_strict_refuses_to_publish_a_pdf_that_lost_words() {
    let dir = Scratch::new("a8-strict");
    let out = dir.path("out.pdf");
    let args = simple(&out, &dir.page("p.jpg"), &["--strict"]);
    let run = go_page(&args, &page_with_a_lost_line, &|| {});
    assert_eq!(run.status, 1, "{}", run.stderr);
    assert!(!out.exists(), "nothing is published");
    assert_eq!(dir.names(), ["p.jpg"], "and nothing is left behind");
    assert!(
        run.stderr
            .contains("2 words are missing from the text layer"),
        "{}",
        run.stderr
    );
    assert!(run.stderr.contains("--strict"), "{}", run.stderr);
}

#[test]
fn a8_strict_is_quiet_when_every_word_is_in_the_text_layer() {
    let dir = Scratch::new("a8-strict-ok");
    let out = dir.path("out.pdf");
    let args = simple(&out, &dir.page("p.jpg"), &["--strict"]);
    let run = go_with(&args, &|| {});
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert!(out.exists());
    assert!(!run.stderr.contains("missing"), "{}", run.stderr);
}

// ---- A5: nothing of the document in the default output --------------------------

/// A one-shot HTTP server on a free loopback port that reads one request and
/// answers it. Returns the port.
fn stub(status: &str, body: String) -> u16 {
    stub_recording(status, body).0
}

/// [`stub`] that also keeps the request it was sent (head and body).
fn stub_recording(status: &str, body: String) -> (u16, Arc<Mutex<Vec<u8>>>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let status = status.to_owned();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&seen);
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut data = Vec::new();
        let mut chunk = [0u8; 8192];
        let (header_end, length) = loop {
            let n = stream.read(&mut chunk).unwrap_or(0);
            if n == 0 {
                return;
            }
            data.extend_from_slice(&chunk[..n]);
            if let Some(at) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&data[..at]).to_ascii_lowercase();
                let length = head
                    .lines()
                    .find_map(|l| {
                        l.strip_prefix("content-length:")?
                            .trim()
                            .parse::<usize>()
                            .ok()
                    })
                    .unwrap_or(0);
                break (at + 4, length);
            }
        };
        while data.len() < header_end + length {
            let n = stream.read(&mut chunk).unwrap_or(0);
            if n == 0 {
                break;
            }
            data.extend_from_slice(&chunk[..n]);
        }
        *record.lock().unwrap() = data;
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes());
    });
    (port, seen)
}

fn completion(text: &str) -> String {
    serde_json::json!({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
        .to_string()
}

const INVOICE: &str = "Please remit payment within thirty days of receipt of this invoice today";
const INVOICE_FIXED: &str =
    "Please remit paymont within thirty days of receipt of this invoice today";

/// Two readers agree on one replacement; a third fails with a private body.
fn invoice_args(dir: &Scratch) -> Vec<OsString> {
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let (a, b) = (
        stub("200 OK", completion(INVOICE_FIXED)),
        stub("200 OK", completion(INVOICE_FIXED)),
    );
    let c = stub(
        "500 Internal Server Error",
        "LEAKED-BODY ZEBRAFISH".to_owned(),
    );
    let mut args = vec![OsString::from("--out"), out.into_os_string()];
    for (port, model) in [(a, "m1"), (b, "m2"), (c, "m3")] {
        args.push(OsString::from("--reader"));
        args.push(OsString::from(format!(
            "openai:http://127.0.0.1:{port}/v1#{model}"
        )));
    }
    args.push(page.into_os_string());
    args
}

#[test]
fn a05_the_default_stderr_holds_no_document_text() {
    let dir = Scratch::new("a05-default");
    let args = invoice_args(&dir);
    let run = go_text(&args, INVOICE, &|| {});
    assert_eq!(run.status, 0, "{}", run.stderr);
    for secret in [
        "payment",
        "paymont",
        "Please",
        "invoice",
        "LEAKED-BODY",
        "ZEBRAFISH",
    ] {
        assert!(
            !run.stderr.contains(secret),
            "{secret} leaked:\n{}",
            run.stderr
        );
    }
    // What it does say: the counts, the word index, readers and error kinds.
    assert!(run.stderr.contains("1 replaced"), "{}", run.stderr);
    assert!(
        run.stderr
            .contains("replaced word 2 (openai:http://127.0.0.1:"),
        "{}",
        run.stderr
    );
    assert!(run.stderr.contains("HTTP status 500"), "{}", run.stderr);
}

#[test]
fn a05_show_text_prints_the_words_and_the_raw_diagnostics() {
    let dir = Scratch::new("a05-show");
    let mut args = invoice_args(&dir);
    args.insert(0, OsString::from("--show-text"));
    let run = go_text(&args, INVOICE, &|| {});
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert!(run.stderr.contains("payment -> paymont"), "{}", run.stderr);
    assert!(run.stderr.contains("LEAKED-BODY"), "{}", run.stderr);
}

#[test]
fn a17_readings_are_written_only_when_dump_readings_is_given() {
    let dir = Scratch::new("a17-dump");
    let port = stub("200 OK", completion(INVOICE_FIXED));
    let reader = format!("openai:http://127.0.0.1:{port}/v1#m1");
    let dump = dir.path("dump");
    let args = simple(
        &dir.path("out.pdf"),
        &dir.page("p.jpg"),
        &[
            "--reader",
            &reader,
            "--dump-readings",
            dump.to_str().unwrap(),
        ],
    );
    let run = go_text(&args, INVOICE, &|| {});
    assert_eq!(run.status, 0, "{}", run.stderr);
    let names: Vec<String> = fs::read_dir(&dump)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names.len(), 1, "{names:?}");
    assert!(
        fs::read_to_string(dump.join(&names[0]))
            .unwrap()
            .contains("paymont"),
        "the reading is in the file"
    );
}

#[test]
fn a05_a_failed_run_prints_no_document_text_either() {
    let dir = Scratch::new("a05-failure");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let mut err = Vec::new();
    let recognise = |images: &[Vec<u8>]| -> Vec<Result<vision::Page, VisionError>> {
        images
            .iter()
            .map(|_| {
                Err(VisionError::MissingWordBox {
                    word: "ZEBRAFISH".to_owned(),
                    line: "a line about ZEBRAFISH".to_owned(),
                })
            })
            .collect()
    };
    let status = run_with(&simple(&out, &page, &[]), &mut err, &recognise);
    let text = String::from_utf8(err).unwrap();
    assert_eq!(status, 1);
    assert!(!text.contains("ZEBRAFISH"), "{text}");
    assert!(text.contains("page 1"), "{text}");
}

#[test]
fn a_run_that_goes_well_publishes_one_pdf_and_leaves_nothing_else() {
    let dir = Scratch::new("good");
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let run = go(&simple(&out, &page, &[]));
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert_eq!(dir.names(), ["out.pdf", "p.jpg"]);
    assert!(fs::read(&out).unwrap().starts_with(b"%PDF-"));
}

// ---- the tiebreak step ------------------------------------------------------------

/// The 30 x 40 page image holds one line of the text in boxes 2 px wide, so
/// that every word's picture lies inside the image.
fn tiny_page(text: &str) -> vision::Page {
    let words: Vec<vision::Word> = text
        .split(' ')
        .enumerate()
        .map(|(i, w)| {
            let x = 0.5 + 2.2 * f(i);
            let bounds = Rect {
                x,
                y: 5.0,
                width: 2.0,
                height: 10.0,
            };
            vision::Word {
                text: w.to_owned(),
                bounds,
                corners: [
                    Point { x, y: 5.0 },
                    Point { x: x + 2.0, y: 5.0 },
                    Point {
                        x: x + 2.0,
                        y: 15.0,
                    },
                    Point { x, y: 15.0 },
                ],
            }
        })
        .collect();
    let right = 0.5 + 2.2 * f(words.len());
    let bounds = Rect {
        x: 0.5,
        y: 5.0,
        width: right - 0.5,
        height: 10.0,
    };
    vision::Page {
        width: 30,
        height: 40,
        lines: vec![vision::Line {
            text: text.to_owned(),
            candidates: vec![text.to_owned()],
            bounds,
            corners: [
                Point { x: 0.5, y: 5.0 },
                Point { x: right, y: 5.0 },
                Point { x: right, y: 15.0 },
                Point { x: 0.5, y: 15.0 },
            ],
            words,
        }],
    }
}

/// The two readers disagree with each other and with Vision about word 3.
const FIRST_FIX: &str = "Please remit paymont within thirty days of receipt of this invoice today";
const SECOND_FIX: &str = "Please remit paymant within thirty days of receipt of this invoice today";

/// What the tiebreak tests start from: two readers that disagree about word 3
/// (the second word of three alternatives), the tiebreaker at `tiebreak_port`
/// and the sidecar JSON next to the PDF. Returns the arguments and the
/// sidecar's path.
fn tiebreak_args(dir: &Scratch, tiebreak: Option<u16>, extra: &[&str]) -> (Vec<OsString>, PathBuf) {
    let page = dir.page("p.jpg");
    let out = dir.path("out.pdf");
    let expected = dir.path("expected.json");
    let (a, b) = (
        stub("200 OK", completion(FIRST_FIX)),
        stub("200 OK", completion(SECOND_FIX)),
    );
    let mut args = vec![
        OsString::from("--out"),
        out.into_os_string(),
        OsString::from("--expected"),
        expected.clone().into_os_string(),
    ];
    for (port, model) in [(a, "m1"), (b, "m2")] {
        args.push(OsString::from("--reader"));
        args.push(OsString::from(format!(
            "openai:http://127.0.0.1:{port}/v1#{model}"
        )));
    }
    if let Some(port) = tiebreak {
        args.push(OsString::from("--tiebreak"));
        args.push(OsString::from(format!(
            "openai:http://127.0.0.1:{port}/v1#judge"
        )));
    }
    args.extend(extra.iter().map(OsString::from));
    args.push(page.into_os_string());
    (args, expected)
}

fn go_tiny(args: &[OsString]) -> Run {
    go_page(args, &|| tiny_page(INVOICE), &|| {})
}

/// The words of the sidecar JSON, in order.
fn expected_words(path: &Path) -> Vec<String> {
    let json: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    json["pages"][0]["lines"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|l| l["words"].as_array().unwrap().iter())
        .map(|w| w["text"].as_str().unwrap().to_owned())
        .collect()
}

/// The words of the first page of the PDF at `path`, read back with `lopdf`
/// (the text a PDF viewer would find, not what the program says it wrote).
fn pdf_words(path: &Path) -> Vec<String> {
    let doc = lopdf::Document::load_mem(&fs::read(path).unwrap()).expect("a PDF lopdf can read");
    doc.extract_text(&[1])
        .expect("text of page 1")
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

/// The body of the one request a recording stub saw.
fn request_body(seen: &Arc<Mutex<Vec<u8>>>) -> String {
    let data = seen.lock().unwrap().clone();
    let text = String::from_utf8_lossy(&data).into_owned();
    text.split_once("\r\n\r\n")
        .map_or(String::new(), |(_, body)| body.to_owned())
}

#[test]
fn without_a_tiebreak_tier_nothing_is_asked_and_the_summary_says_nothing_of_it() {
    let dir = Scratch::new("tb-none");
    let (args, expected) = tiebreak_args(&dir, None, &[]);
    let run = go_tiny(&args);
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert!(run.stderr.contains("1 disputed"), "{}", run.stderr);
    // No tier's summary line and no request line (the scratch path, which
    // may hold the word, is no such line).
    let tier_summary = |line: &str| {
        line.match_indices("tiebreak ").any(|(at, _)| {
            let rest = &line[at + "tiebreak ".len()..];
            rest.split_once(": ").is_some_and(|(tier, counts)| {
                !tier.contains(char::is_whitespace)
                    && counts
                        .split_once(" sent")
                        .is_some_and(|(n, _)| n.parse::<usize>().is_ok())
            })
        })
    };
    assert!(
        !run.stderr
            .lines()
            .any(|line| line.contains("tiebreak request:") || tier_summary(line)),
        "{}",
        run.stderr
    );
    // Vision's word stands.
    assert_eq!(expected_words(&expected)[2], "payment");
}

/// The answer `{"<key>": "<letter>"}` to a request about the one dispute of
/// [`tiebreak_args`], whose key is that of dispute 1 at a first request.
fn answer(letter: &str) -> String {
    let key = crate::tiebreak::request::slot_key(0, 0, 1).unwrap();
    completion(&format!("{{\"{key}\": \"{letter}\"}}"))
}

#[test]
fn the_tiebreaker_settles_the_dispute_and_the_pdf_text_follows() {
    let dir = Scratch::new("tb-settle");
    let (port, seen) = stub_recording("200 OK", answer("B"));
    let (args, expected) = tiebreak_args(&dir, Some(port), &[]);
    let run = go_tiny(&args);
    assert_eq!(run.status, 0, "{}", run.stderr);
    let body = request_body(&seen);
    // Which word is candidate B depends on which reader answered first.
    let chosen = if body.contains("B. \\\"paymont\\\"") {
        "paymont"
    } else {
        "paymant"
    };
    // The PDF itself, read back with lopdf, holds the chosen word; the
    // sidecar agrees.
    let words = pdf_words(&dir.path("out.pdf"));
    assert_eq!(words[2], chosen, "{words:?}");
    assert_eq!(words.len(), 12, "{words:?}");
    assert_eq!(expected_words(&expected), words);
    assert!(
        run.stderr.contains("1 to another candidate"),
        "{}",
        run.stderr
    );
    assert!(run.stderr.contains("1 requests"), "{}", run.stderr);
    // The request: one image, the gap in the document text, no candidate in
    // place of the gap.
    assert_eq!(body.matches("data:image/png;base64,").count(), 1, "{body}");
    let gap = format!(
        "[[{}]]",
        crate::tiebreak::request::slot_key(0, 0, 1).unwrap()
    );
    assert!(
        body.contains(&format!("Please remit {gap} within")),
        "{body}"
    );
    // No omission is reported for the page.
    assert!(!run.stderr.contains("missing from"), "{}", run.stderr);
}

#[test]
fn the_default_stderr_holds_no_word_of_the_disputes_and_show_text_lists_them() {
    let dir = Scratch::new("tb-privacy");
    let port = stub("200 OK", answer("B"));
    let (args, _) = tiebreak_args(&dir, Some(port), &[]);
    let run = go_tiny(&args);
    assert_eq!(run.status, 0, "{}", run.stderr);
    for secret in ["payment", "paymont", "paymant", "Please", "invoice"] {
        assert!(
            !run.stderr.contains(secret),
            "{secret} leaked:\n{}",
            run.stderr
        );
    }
    assert!(run.stderr.contains("tiebreak openai:"), "{}", run.stderr);

    let dir = Scratch::new("tb-privacy-show");
    let port = stub("200 OK", answer("B"));
    let (args, _) = tiebreak_args(&dir, Some(port), &["--show-text"]);
    let run = go_tiny(&args);
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert!(run.stderr.contains("tiebreak word 2"), "{}", run.stderr);
    assert!(run.stderr.contains("payment"), "{}", run.stderr);
    assert!(run.stderr.contains("paymont"), "{}", run.stderr);
}

#[test]
fn a_failing_tiebreaker_never_fails_the_document() {
    let dir = Scratch::new("tb-fail");
    let port = stub("500 Internal Server Error", "LEAKED-BODY".to_owned());
    let (args, expected) = tiebreak_args(&dir, Some(port), &[]);
    let run = go_tiny(&args);
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert!(run.stderr.contains("HTTP status 500"), "{}", run.stderr);
    assert!(!run.stderr.contains("LEAKED-BODY"), "{}", run.stderr);
    assert_eq!(expected_words(&expected)[2], "payment");
    assert!(dir.path("out.pdf").exists());
}

#[test]
fn an_answer_that_is_not_the_strict_shape_leaves_vision_s_word() {
    let dir = Scratch::new("tb-prose");
    let port = stub("200 OK", completion("I think it is B."));
    let (args, expected) = tiebreak_args(&dir, Some(port), &[]);
    let run = go_tiny(&args);
    assert_eq!(run.status, 0, "{}", run.stderr);
    assert!(run.stderr.contains("1 invalid"), "{}", run.stderr);
    assert_eq!(expected_words(&expected)[2], "payment");
}

#[test]
fn context_none_sends_no_document_text() {
    let dir = Scratch::new("tb-context-none");
    let (port, seen) = stub_recording("200 OK", answer("A"));
    let (args, expected) = tiebreak_args(&dir, Some(port), &["--tiebreak-context", "none"]);
    let run = go_tiny(&args);
    assert_eq!(run.status, 0, "{}", run.stderr);
    let body = request_body(&seen);
    assert!(!body.contains("Please"), "{body}");
    assert!(!body.contains("[["), "{body}");
    assert!(body.contains("image_url"), "{body}");
    assert!(run.stderr.contains("1 to Vision's word"), "{}", run.stderr);
    assert_eq!(expected_words(&expected)[2], "payment");
}

/// `scand process --duplex --pdf-images original` at 150 dpi on the
/// printed sheet's frames (the back showing the front's print through),
/// with `extra`, Vision reading nothing: the frames and the published PDF.
fn printed_sheet_pdf(tag: &str, extra: &[&str]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    use crate::pipeline::place::tests::printed_frames;
    let dir = Scratch::new(tag);
    let (front, back) = printed_frames();
    fs::write(dir.path("side-0001.jpg"), &front).unwrap();
    fs::write(dir.path("side-0002.jpg"), &back).unwrap();
    let out = dir.path("out.pdf");
    let mut list = vec![OsString::from("--out"), out.as_os_str().to_owned()];
    for arg in ["--dpi", "150", "--duplex", "--pdf-images", "original"]
        .iter()
        .chain(extra)
    {
        list.push(arg.into());
    }
    list.push(dir.path("side-0001.jpg").into_os_string());
    list.push(dir.path("side-0002.jpg").into_os_string());
    let run = go_page(
        &list,
        &|| vision::Page {
            width: 1275,
            height: 1650,
            lines: Vec::new(),
        },
        &|| {},
    );
    assert_eq!(run.status, 0, "{}", run.stderr);
    let pdf = fs::read(&out).unwrap();
    (front, back, pdf)
}

/// Whether `needle` is somewhere in `hay`.
fn holds(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn a_placed_face_whose_show_through_was_removed_is_stored_as_its_cleaned_page() {
    use crate::geometry::StandardSize;
    use crate::pipeline::place::tests::{DPI, printed_frames};
    use crate::pipeline::place::{Also, Sheet, place_sheet};
    let (front, back) = printed_frames();
    let placed = place_sheet(
        Sheet {
            front: &front,
            back: Some(&back),
        },
        DPI,
        StandardSize::Letter,
        Also {
            judge: None,
            clean: true,
        },
    )
    .unwrap();
    assert!(placed.front.cleaned.is_none());
    let cleaned = placed.back.unwrap().cleaned.expect("the ghost is removed");
    let (front, back, pdf) = printed_sheet_pdf("cleaned-placed", &["--page-geometry", "mac"]);
    // The back's picture is its cleaned page's picture, no larger than the
    // scanner's JPEG and never that JPEG; the front, which the removal did
    // not change, keeps its JPEG drawn through the placement.
    stored_as_its_picture(&pdf, &cleaned, &back);
    assert!(holds(&pdf, &front));
    // With nothing removed, both keep the scanner's JPEG.
    let (front, back, pdf) = printed_sheet_pdf(
        "kept-placed",
        &["--page-geometry", "mac", "--bleed-through", "keep"],
    );
    assert!(holds(&pdf, &front) && holds(&pdf, &back));
    assert!(!holds(&pdf, &cleaned.picture) && !holds(&pdf, &cleaned.read));
}

/// `pdf` stores the cleaned side `cleaned` (scanned as `scanned`) as its
/// picture: no larger than the scanner's JPEG, with the read page's size,
/// and neither the scanner's JPEG nor (where they differ) the page the
/// readers read.
fn stored_as_its_picture(pdf: &[u8], cleaned: &crate::pipeline::place::CleanPage, scanned: &[u8]) {
    let header = |jpeg: &[u8]| {
        let h = crate::imageio::ImageHeader::read(jpeg).unwrap();
        (h.width, h.height)
    };
    assert!(cleaned.picture.len() <= scanned.len());
    assert_eq!(header(&cleaned.picture), header(&cleaned.read));
    assert!(holds(pdf, &cleaned.picture));
    assert!(!holds(pdf, scanned));
    if cleaned.picture != cleaned.read {
        assert!(!holds(pdf, &cleaned.read));
    }
}

#[test]
fn an_unplaced_face_whose_show_through_was_removed_is_stored_as_its_cleaned_page() {
    use crate::pipeline::place::tests::{DPI, printed_frames};
    let (front, back) = printed_frames();
    let (_, [front_cleaned, back_cleaned]) =
        crate::pipeline::place::clean_pair(&front, &back, DPI).unwrap();
    assert!(front_cleaned.is_none());
    let cleaned = back_cleaned.expect("the ghost is removed");
    let (front, back, pdf) = printed_sheet_pdf("cleaned-unplaced", &[]);
    stored_as_its_picture(&pdf, &cleaned, &back);
    assert!(holds(&pdf, &front));
    let (front, back, pdf) = printed_sheet_pdf("kept-unplaced", &["--bleed-through", "keep"]);
    assert!(holds(&pdf, &front) && holds(&pdf, &back));
    assert!(!holds(&pdf, &cleaned.picture) && !holds(&pdf, &cleaned.read));
}

#[test]
fn page_geometry_mac_places_each_sheet_on_a_letter_page_before_it_is_read() {
    use crate::pipeline::place::tests::{DPI, frame};
    let dir = Scratch::new("geometry-mac");
    let (front, back) = (frame(1.0, false), frame(1.0, true));
    fs::write(dir.path("side-0001.jpg"), &front).unwrap();
    fs::write(dir.path("side-0002.jpg"), &back).unwrap();
    let out = dir.path("out.pdf");
    let seen: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
    let mut err = Vec::new();
    let mut list = vec![OsString::from("--out"), out.as_os_str().to_owned()];
    for arg in [
        "--dpi",
        "150",
        "--duplex",
        "--page-geometry",
        "mac",
        "--pdf-images",
        "original",
    ] {
        list.push(arg.into());
    }
    list.push(dir.path("side-0001.jpg").into_os_string());
    list.push(dir.path("side-0002.jpg").into_os_string());
    assert!((DPI - 150.0).abs() < f64::EPSILON);
    let status = run_with(&list, &mut err, &|images: &[Vec<u8>]| {
        seen.lock().unwrap().extend(images.iter().cloned());
        images
            .iter()
            .map(|_| Ok(page_with("Hello world")))
            .collect()
    });
    let stderr = String::from_utf8(err).unwrap();
    assert_eq!(status, 0, "{stderr}");
    assert!(
        stderr.contains("page geometry: pages 1 and 2: letter, paper, angle "),
        "{stderr}"
    );
    // Vision read the placed pages, never the frames.
    let seen = seen.into_inner().unwrap();
    assert!(!seen.is_empty());
    assert!(seen.iter().all(|image| *image != front && *image != back));
    // Two exact Letter pages, each the scanner's JPEG untouched, clipped.
    let pdf = fs::read(&out).unwrap();
    let doc = lopdf::Document::load_mem(&pdf).unwrap();
    let pages = doc.get_pages();
    assert_eq!(pages.len(), 2);
    for id in pages.values() {
        let media: Vec<f64> = doc
            .get_object(*id)
            .unwrap()
            .as_dict()
            .unwrap()
            .get(b"MediaBox")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|v| f64::from(v.as_float().unwrap()))
            .collect();
        assert_eq!(media, [0.0, 0.0, 612.0, 792.0]);
    }
    for jpeg in [&front, &back] {
        assert!(pdf.windows(jpeg.len()).any(|w| w == jpeg.as_slice()));
    }
    assert_eq!(
        pdf.windows(b"0 0 612 792 re W n".len())
            .filter(|w| *w == b"0 0 612 792 re W n")
            .count(),
        2
    );
}

#[test]
fn a_tiebreak_on_another_host_is_refused_before_any_ocr() {
    let dir = Scratch::new("tb-remote");
    let (mut args, _) = tiebreak_args(&dir, None, &[]);
    args.insert(0, OsString::from("--tiebreak"));
    args.insert(1, OsString::from("openai:http://api.example.com/v1#big"));
    let run = go_tiny(&args);
    assert_eq!(run.status, 2, "{}", run.stderr);
    assert!(run.stderr.contains("api.example.com"), "{}", run.stderr);
    assert_eq!(run.recognised, 0);
}
