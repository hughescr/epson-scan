//! Reader specs as the command line takes them: what is refused before any
//! connection is made, and which lists of readers are one voice twice.

use std::ffi::OsString;

use scand::pipeline::cli::parse_args;
use scand::reader::from_spec;

fn args(list: &[&str]) -> Vec<OsString> {
    list.iter().map(OsString::from).collect()
}

fn refused(spec: &str) {
    assert!(from_spec(spec).is_err(), "{spec:?} should be refused");
}

#[test]
fn a06_userinfo_cannot_redirect_the_connection() {
    // Without the check this connects to evil.example.
    refused("openai:http://localhost@evil.example/v1#m");
    refused("openai:http://user:secret@127.0.0.1:1234/v1#m");
    refused("openai:http://127.0.0.1:1234@evil.example:80/v1#m");
}

#[test]
fn a06_queries_fragments_dot_segments_and_bad_hosts_are_refused() {
    refused("openai:http://127.0.0.1:1234/v1?model=x#m");
    refused("openai:http://127.0.0.1:1234?x=1#m");
    refused("openai:http://127.0.0.1:1234/../admin#m");
    refused("openai:http://127.0.0.1:1234/v1/./x#m");
    refused("openai:http:///v1#m");
    refused("openai:http://:1234/v1#m");
    refused("openai:http://127.0.0.1:/v1#m");
    refused("openai:http://127.0.0.1:99999/v1#m");
    refused("openai:http://127.0.0.1:0/v1#m");
    refused("openai:http://127.0.0.1:12x/v1#m");
    refused("openai:http://127.0.0.1 :1234/v1#m");
}

#[test]
fn a06_a_host_that_is_not_this_machine_is_refused_unless_allowed() {
    refused("openai:http://evil.example/v1#m");
    refused("openai:http://10.0.0.5:8080/v1#m");
    refused("openai:http://localhost.evil.example/v1#m");
    for ok in [
        "openai:http://127.0.0.1:1234/v1#m",
        "openai:http://localhost:1234/v1#m",
        "openai:http://[::1]:1234/v1#m",
        "lmstudio:m",
    ] {
        assert!(from_spec(ok).is_ok(), "{ok:?} should be accepted");
    }
    let error = parse_args(&args(&[
        "--out",
        "o.pdf",
        "--reader",
        "openai:http://evil.example/v1#m",
        "a.jpg",
    ]))
    .err()
    .expect("remote refused");
    assert!(error.contains("--reader"), "{error}");
}

#[test]
fn a07_the_same_reader_twice_is_refused_however_it_is_spelled() {
    for pair in [
        ["claude:haiku", "claude:haiku"],
        ["lmstudio:m", "lmstudio:m"],
        ["lmstudio:m", "openai:http://127.0.0.1:1234/v1#m"],
        ["lmstudio:m", "openai:http://localhost:1234/v1#m"],
        ["lmstudio:m", "openai:http://LOCALHOST:1234/v1/#m"],
        [
            "openai:http://127.0.0.1:9/v1#m",
            "openai:http://localhost:9/v1#m",
        ],
        // The scope is how a reader is used, not who it is.
        ["lmstudio:m", "block=lmstudio:m"],
    ] {
        let error = parse_args(&args(&[
            "--out", "o.pdf", "--reader", pair[0], "--reader", pair[1], "a.jpg",
        ]))
        .err()
        .unwrap_or_else(|| panic!("{pair:?} should be refused"));
        assert!(error.contains("same reader"), "{pair:?}: {error}");
    }
}

#[test]
fn b03_the_spec_timeout_is_the_readers_deadline() {
    use std::net::TcpListener;
    use std::time::{Duration, Instant};

    use scand::reader::{ReadError, SpecOptions, from_spec_with};

    // A server that accepts and never answers.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let holder = std::thread::spawn(move || {
        let held = listener.accept();
        std::thread::sleep(Duration::from_secs(3));
        drop(held);
    });
    let options = SpecOptions {
        timeout: Duration::from_millis(300),
        ..SpecOptions::default()
    };
    let reader = from_spec_with(&format!("openai:http://127.0.0.1:{port}/v1#m"), &options).unwrap();
    let started = Instant::now();
    let result = reader.read(b"\xff\xd8abc", "image/jpeg");
    assert!(
        matches!(result, Err(ReadError::Timeout(d)) if d == Duration::from_millis(300)),
        "{result:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(2));
    holder.join().unwrap();
}

#[test]
fn a07_different_readers_are_fine() {
    for pair in [
        ["claude:haiku", "claude:sonnet"],
        ["lmstudio:m", "lmstudio:n"],
        ["lmstudio:m", "openai:http://127.0.0.1:1235/v1#m"],
        ["lmstudio:m", "openai:http://127.0.0.1:1234/v2#m"],
        ["lmstudio:m", "claude:m"],
    ] {
        parse_args(&args(&[
            "--out", "o.pdf", "--reader", pair[0], "--reader", pair[1], "a.jpg",
        ]))
        .unwrap_or_else(|e| panic!("{pair:?}: {e}"));
    }
}
