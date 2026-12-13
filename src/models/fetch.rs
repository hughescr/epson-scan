//! Fetching from Hugging Face: the [`Fetch`] trait (the tests give a fake
//! hub), and [`Curl`], which runs the system's `/usr/bin/curl`.
//!
//! `curl` is run with an explicit argument vector (no shell), with `-q`
//! first so that no `~/.curlrc` adds options, headers or credentials;
//! `--proto =https --proto-redir =https --tlsv1.2`, so that it speaks
//! HTTPS only, also after Hugging Face's redirect to its download network;
//! `--fail`, so that an HTTP error is an error and its page is not taken for
//! the file; and no token, cookie or `.netrc`. Its output goes to a pipe
//! that this program reads, counts and hashes: `curl` never opens a file.
//! The host is trusted for nothing: every file is checked against its
//! pinned SHA-256 before it is used.

use std::io::{self, Read};
use std::process::{Command, Stdio};

/// Where models are fetched from.
pub const HUB: &str = "https://huggingface.co";

/// The system's `curl`.
const CURL: &str = "/usr/bin/curl";

/// The `User-Agent` sent: the program's name only.
const USER_AGENT: &str = "scand-model-install";

/// Why a fetch did not finish.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchError {
    /// The server said the URL is not there (HTTP 401, 403 or 404:
    /// Hugging Face answers 401 for a repository that does not exist).
    NotFound(u16),
    /// The sink refused the bytes (more than expected); holds why.
    Refused(String),
    /// Anything else: no network, a reset connection, a server error.
    Failed(String),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(code) => write!(f, "not found (HTTP {code})"),
            Self::Refused(why) | Self::Failed(why) => write!(f, "{why}"),
        }
    }
}

/// The receiver of a fetch's bytes; an error stops the fetch.
pub type Sink<'a> = dyn FnMut(&[u8]) -> Result<(), String> + 'a;

/// Something that fetches URLs below [`HUB`].
pub trait Fetch {
    /// Give the bytes of `url` from byte `offset` on to `sink`, as they
    /// come.
    ///
    /// # Errors
    /// See [`FetchError`].
    fn fetch(&mut self, url: &str, offset: u64, sink: &mut Sink<'_>) -> Result<(), FetchError>;
}

/// [`Fetch`] with `/usr/bin/curl`.
pub struct Curl;

/// The argument vector for fetching `url` from byte `offset` on, to
/// standard output, with the HTTP status of the last response written to
/// standard error as the last line.
#[must_use]
pub fn curl_args(url: &str, offset: u64) -> Vec<String> {
    let mut args: Vec<String> = [
        "-q",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--max-redirs",
        "5",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--tlsv1.2",
        "--user-agent",
        USER_AGENT,
        "--connect-timeout",
        "30",
        // A transfer slower than 1 kB/s for a minute has stalled.
        "--speed-limit",
        "1024",
        "--speed-time",
        "60",
        "--write-out",
        "%{stderr}\n%{http_code}\n",
        "--output",
        "-",
    ]
    .iter()
    .map(|&s| s.to_owned())
    .collect();
    if offset > 0 {
        args.push("--continue-at".to_owned());
        args.push(offset.to_string());
    }
    args.push("--".to_owned());
    args.push(url.to_owned());
    args
}

/// The HTTP status on the last line of `curl`'s standard error, and the
/// rest of it.
fn split_status(stderr: &str) -> (Option<u16>, String) {
    let text = stderr.trim_end();
    match text.rsplit_once('\n') {
        Some((rest, last)) => (last.trim().parse().ok(), rest.trim().to_owned()),
        None => (text.trim().parse().ok(), String::new()),
    }
}

impl Fetch for Curl {
    fn fetch(&mut self, url: &str, offset: u64, sink: &mut Sink<'_>) -> Result<(), FetchError> {
        if !url.starts_with(&format!("{HUB}/")) {
            return Err(FetchError::Failed(format!("refused to fetch {url}")));
        }
        let mut child = Command::new(CURL)
            .args(curl_args(url, offset))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| FetchError::Failed(format!("{CURL}: {e}")))?;
        let mut stdout = child.stdout.take().expect("piped");
        let mut stderr = child.stderr.take().expect("piped");
        let errors = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        let mut buf = vec![0_u8; 1 << 20];
        let mut refused = None;
        loop {
            match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Err(why) = sink(&buf[..n]) {
                        refused = Some(why);
                        let _ = child.kill();
                        break;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => {
                    refused = Some(format!("reading from curl: {e}"));
                    let _ = child.kill();
                    break;
                }
            }
        }
        drop(stdout);
        let status = child.wait();
        let (code, message) = split_status(&errors.join().unwrap_or_default());
        if let Some(why) = refused {
            return Err(FetchError::Refused(why));
        }
        match status {
            Ok(s) if s.success() => Ok(()),
            Ok(s) => match code {
                Some(c @ (401 | 403 | 404)) => Err(FetchError::NotFound(c)),
                _ => Err(FetchError::Failed(if message.is_empty() {
                    format!("curl {s}")
                } else {
                    message
                })),
            },
            Err(e) => Err(FetchError::Failed(format!("{CURL}: {e}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{curl_args, split_status};

    #[test]
    fn curl_speaks_https_only_ignores_curlrc_and_resumes_by_offset() {
        let args = curl_args("https://huggingface.co/a/b/resolve/0123/x.json", 0);
        assert_eq!(args[0], "-q", "-q must come first to be honoured");
        for pair in [
            ["--proto", "=https"],
            ["--proto-redir", "=https"],
            ["--output", "-"],
        ] {
            assert!(
                args.windows(2).any(|w| w[0] == pair[0] && w[1] == pair[1]),
                "{pair:?} in {args:?}"
            );
        }
        for flag in ["--fail", "--tlsv1.2", "--location"] {
            assert!(args.iter().any(|a| a == flag), "{flag}");
        }
        assert!(!args.iter().any(|a| a == "--continue-at"));
        assert!(
            !args
                .iter()
                .any(|a| a.contains("uthorization") || a == "--netrc" || a == "-n")
        );
        assert_eq!(
            &args[args.len() - 2..],
            ["--", "https://huggingface.co/a/b/resolve/0123/x.json"]
        );
        let resumed = curl_args("https://huggingface.co/x", 1234);
        assert!(
            resumed
                .windows(2)
                .any(|w| w[0] == "--continue-at" && w[1] == "1234")
        );
    }

    #[test]
    fn the_status_is_the_last_line_of_standard_error() {
        assert_eq!(
            split_status("curl: (22) The requested URL returned error: 404\n\n404\n"),
            (
                Some(404),
                "curl: (22) The requested URL returned error: 404".to_owned()
            )
        );
        assert_eq!(split_status("\n200\n"), (Some(200), String::new()));
        assert_eq!(
            split_status("curl: (6) Could not resolve host\n\n000\n").0,
            Some(0)
        );
    }
}
