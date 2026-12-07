use super::{Endpoint, EndpointError};

fn parse(base: &str) -> Endpoint {
    Endpoint::parse(base).unwrap_or_else(|e| panic!("{base}: {e}"))
}

fn bad(base: &str) -> EndpointError {
    Endpoint::parse(base).expect_err(base)
}

#[test]
fn fields_are_parsed_not_reconstructed() {
    let e = parse("http://127.0.0.1:1234/v1");
    assert_eq!(e.host, "127.0.0.1");
    assert_eq!(e.port, Some(1234));
    assert_eq!(e.segments, ["v1"]);

    let e = parse("HTTP://LocalHost/api/v1/");
    assert_eq!(e.host, "localhost");
    assert_eq!(e.port, None);
    assert_eq!(e.segments, ["api", "v1"]);

    let e = parse("http://[::1]:8080");
    assert_eq!(
        (e.host.as_str(), e.port, e.segments.len()),
        ("[::1]", Some(8080), 0)
    );

    let e = parse("http://host//a//b");
    assert_eq!(e.segments, ["a", "b"], "empty segments are dropped");
}

#[test]
fn urls_are_built_by_appending_segments() {
    assert_eq!(
        parse("http://127.0.0.1:1234/v1").chat_completions_url(),
        "http://127.0.0.1:1234/v1/chat/completions"
    );
    assert_eq!(
        parse("http://127.0.0.1:1234/v1/").chat_completions_url(),
        "http://127.0.0.1:1234/v1/chat/completions"
    );
    assert_eq!(
        parse("http://h").chat_completions_url(),
        "http://h/chat/completions"
    );
    assert_eq!(parse("http://H:80/a").base_url(), "http://h:80/a");
}

#[test]
fn userinfo_queries_fragments_and_odd_characters_are_refused() {
    for base in [
        "http://localhost@evil.example/v1",
        "http://user:pw@127.0.0.1:1234/v1",
        "http://@127.0.0.1/v1",
        "http://127.0.0.1:1234/v1?x=1",
        "http://127.0.0.1:1234?x",
        "http://127.0.0.1:1234/v1#frag",
        "http://127.0.0.1:1234/v1%2f",
        "http://127.0.0.1 :1234/v1",
        "http://127.0.0.1:1234/v 1",
        "http://127.0.0.1:1234\\v1",
        "http://127.0.0.1:1234/v1\n",
        "http://h\u{e9}st/v1",
    ] {
        assert!(
            matches!(bad(base), EndpointError::Bad(_)),
            "{base:?} should be refused"
        );
    }
}

#[test]
fn hosts_ports_and_dot_segments_are_checked() {
    for base in [
        "http://",
        "http:///v1",
        "http://:1234/v1",
        "http://127.0.0.1:/v1",
        "http://127.0.0.1:0/v1",
        "http://127.0.0.1:65536/v1",
        "http://127.0.0.1:12ab/v1",
        "http://127.0.0.1:-1/v1",
        "http://a:1:2/v1",
        "http://[::1/v1",
        "http://[]/v1",
        "http://[host]/v1",
        "http://[::1]x/v1",
        "http://ho$t/v1",
        "http://127.0.0.1:1234/../v1",
        "http://127.0.0.1:1234/v1/./x",
        "http://127.0.0.1:1234/v1/..",
    ] {
        assert!(
            matches!(bad(base), EndpointError::Bad(_)),
            "{base:?} should be refused"
        );
    }
}

#[test]
fn only_http_is_accepted() {
    for base in ["https://host/v1", "ftp://host/v1", "host/v1", "", "//host"] {
        assert_eq!(bad(base), EndpointError::NotHttp, "{base:?}");
    }
}

#[test]
fn error_text_does_not_echo_the_url() {
    for base in [
        "http://user:hunter2@host/v1",
        "http://host/v1?token=hunter2",
    ] {
        let text = bad(base).to_string();
        assert!(!text.contains("hunter2"), "{text}");
    }
}

#[test]
fn loopback_hosts_are_this_machine_and_nothing_else() {
    for base in [
        "http://localhost/v1",
        "http://127.0.0.1/v1",
        "http://127.1.2.3:9/v1",
        "http://[::1]:1234/v1",
        "http://LOCALHOST/v1",
    ] {
        assert!(parse(base).is_loopback(), "{base}");
    }
    for base in [
        "http://10.0.0.5/v1",
        "http://example.com/v1",
        "http://localhost.example.com/v1",
        "http://127.0.0.1.example.com/v1",
        "http://0.0.0.0/v1",
        "http://[::2]/v1",
    ] {
        assert!(!parse(base).is_loopback(), "{base}");
    }
}

#[test]
fn identity_treats_localhost_and_the_default_port_as_the_same_server() {
    let id = |base| parse(base).identity();
    assert_eq!(
        id("http://localhost:1234/v1"),
        id("http://127.0.0.1:1234/v1")
    );
    assert_eq!(id("http://h/v1"), id("http://H:80/v1/"));
    assert_ne!(id("http://h:81/v1"), id("http://h/v1"));
    assert_ne!(id("http://h/v1"), id("http://h/v2"));
    assert_ne!(id("http://a/v1"), id("http://b/v1"));
}

#[test]
fn an_ipv6_literal_is_one_host_however_it_is_written() {
    let id = |base| parse(base).identity();
    let one = id("http://[::1]:1234/v1");
    for spelling in [
        "http://[0:0:0:0:0:0:0:1]:1234/v1",
        "http://[0000:0000:0000:0000:0000:0000:0000:0001]:1234/v1",
        "http://[0::1]:1234/v1",
    ] {
        assert_eq!(id(spelling), one, "{spelling}");
    }
    assert_eq!(
        id("http://[FE80:0:0:0:0:0:0:ABCD]/v1"),
        id("http://[fe80::abcd]/v1")
    );
    // An IPv4-mapped address is that IPv4 host.
    assert_eq!(
        id("http://[::ffff:127.0.0.1]:1234/v1"),
        id("http://127.0.0.1:1234/v1")
    );
    assert_eq!(
        id("http://[::ffff:7f00:1]:1234/v1"),
        id("http://localhost:1234/v1")
    );
    assert_ne!(id("http://[::1]:1234/v1"), id("http://[::2]:1234/v1"));
    assert_ne!(id("http://[::1]:1234/v1"), id("http://127.0.0.1:1234/v1"));
}

#[test]
fn every_spelling_of_the_ipv6_loopback_and_ipv4_mapped_loopback_is_loopback() {
    for base in [
        "http://[::1]/v1",
        "http://[0:0:0:0:0:0:0:1]/v1",
        "http://[0000:0000:0000:0000:0000:0000:0000:0001]/v1",
        "http://[::ffff:127.0.0.1]/v1",
        "http://[::FFFF:7f00:1]/v1",
        "http://[::ffff:127.9.9.9]/v1",
    ] {
        assert!(parse(base).is_loopback(), "{base}");
    }
    for base in [
        "http://[::]/v1",
        "http://[::2]/v1",
        "http://[::ffff:10.0.0.1]/v1",
        "http://[::ffff:128.0.0.1]/v1",
        "http://[2001:db8::1]/v1",
    ] {
        assert!(!parse(base).is_loopback(), "{base}");
    }
}
