//! The eSCL status client against an in-process TLS server with a
//! self-signed certificate generated here (`rcgen`, a dev-dependency).
//!
//! What these prove: the client sends exactly one `GET /eSCL/ScannerStatus`
//! and nothing else (the server records every byte it receives after the
//! handshake), it accepts the scanner's self-signed certificate on first
//! contact and pins it, it refuses a different certificate afterwards without
//! sending a request, and bad replies, timeouts and refused connections are
//! errors, not hangs.

use std::fs;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use scand::escl::https::{HttpsStatusClient, request_bytes};
use scand::escl::pin::{PinFile, to_hex};
use scand::escl::{AdfState, PwgState, StatusError, StatusSource, Target};

const STATUS_XML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
<scan:ScannerStatus xmlns:pwg=\"p\" xmlns:scan=\"s\"><pwg:Version>2.9</pwg:Version>\
<pwg:State>Idle</pwg:State><scan:AdfState>ScannerAdfEmpty</scan:AdfState></scan:ScannerStatus>";

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "scand-escl-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A self-signed certificate and its key, as the scanner has.
struct Identity {
    cert: CertificateDer<'static>,
    key: Vec<u8>,
}

fn identity() -> Identity {
    let rcgen::CertifiedKey { cert, signing_key } =
        rcgen::generate_simple_self_signed(vec!["Scanner.local".to_owned()]).unwrap();
    Identity {
        cert: cert.der().clone(),
        key: signing_key.serialize_der(),
    }
}

fn server_config(identity: &Identity, tls12_only: bool) -> Arc<ServerConfig> {
    #[allow(deprecated)] // ring's provider lacks post-quantum key exchange; irrelevant here
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let builder = if tls12_only {
        ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS12])
            .unwrap()
    } else {
        ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
    };
    let key = PrivateKeyDer::from(PrivatePkcs8KeyDer::from(identity.key.clone()));
    Arc::new(
        builder
            .with_no_client_auth()
            .with_single_cert(vec![identity.cert.clone()], key)
            .unwrap(),
    )
}

/// What the server sends for one connection.
#[derive(Clone)]
enum Reply {
    /// These exact bytes after the request.
    Bytes(Vec<u8>),
    /// Read the request and say nothing for this long.
    Silent(Duration),
}

fn ok(body: &str) -> Reply {
    Reply::Bytes(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes(),
    )
}

/// A TLS server on a loopback port. For each connection it records every
/// byte the client sends after the handshake (empty if the handshake fails).
struct Server {
    port: u16,
    received: Arc<Mutex<Vec<Vec<u8>>>>,
    handle: Option<JoinHandle<()>>,
}

impl Server {
    fn start(identity: &Identity, replies: Vec<Reply>) -> Self {
        Self::start_with(server_config(identity, false), replies)
    }

    fn start_with(config: Arc<ServerConfig>, replies: Vec<Reply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let received = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&received);
        let handle = thread::spawn(move || {
            for reply in replies {
                let Ok((tcp, _)) = listener.accept() else {
                    return;
                };
                let bytes = serve_one(&config, tcp, &reply);
                log.lock().unwrap().push(bytes);
            }
        });
        Self {
            port,
            received,
            handle: Some(handle),
        }
    }

    fn target(&self) -> Target {
        Target {
            host: "127.0.0.1".to_owned(),
            port: self.port,
        }
    }

    /// Wait for every scripted connection to be served and return what each
    /// one received.
    fn finish(mut self) -> Vec<Vec<u8>> {
        self.handle.take().unwrap().join().unwrap();
        self.received.lock().unwrap().clone()
    }
}

fn serve_one(config: &Arc<ServerConfig>, tcp: TcpStream, reply: &Reply) -> Vec<u8> {
    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let conn = ServerConnection::new(Arc::clone(config)).unwrap();
    let mut tls = StreamOwned::new(conn, tcp);
    let mut got = Vec::new();
    let mut buf = [0_u8; 4096];
    // Read the request head (the handshake happens inside the first read).
    while !got.windows(4).any(|w| w == b"\r\n\r\n") {
        match tls.read(&mut buf) {
            Ok(0) | Err(_) => return got,
            Ok(n) => got.extend_from_slice(&buf[..n]),
        }
    }
    match reply {
        Reply::Bytes(bytes) => {
            let _ = tls.write_all(bytes);
            let _ = tls.flush();
        }
        Reply::Silent(wait) => thread::sleep(*wait),
    }
    // Everything else the client sends before it closes is recorded too.
    tls.conn.send_close_notify();
    let _ = tls.flush();
    let _ = tls.sock.set_read_timeout(Some(Duration::from_millis(300)));
    while let Ok(n) = tls.read(&mut buf) {
        if n == 0 {
            break;
        }
        got.extend_from_slice(&buf[..n]);
    }
    got
}

fn client(dir: &Scratch) -> HttpsStatusClient {
    HttpsStatusClient::new(&dir.path("pin.json"), Duration::from_secs(5))
}

fn expected_request(port: u16) -> Vec<u8> {
    format!(
        "GET /eSCL/ScannerStatus HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: text/xml\r\nConnection: close\r\n\r\n"
    )
    .into_bytes()
}

fn sha256(der: &[u8]) -> [u8; 32] {
    let d = ring::digest::digest(&ring::digest::SHA256, der);
    d.as_ref().try_into().unwrap()
}

// ---- the request -------------------------------------------------------------------------------

#[test]
fn the_client_sends_exactly_one_get_of_the_status_path_and_nothing_else() {
    let id = identity();
    let server = Server::start(&id, vec![ok(STATUS_XML)]);
    let dir = Scratch::new("exact");
    let target = server.target();
    let status = client(&dir).status(&target).unwrap();
    assert_eq!(status.state, PwgState::Idle);
    assert_eq!(status.adf, AdfState::Empty);
    let received = server.finish();
    assert_eq!(received.len(), 1, "one connection");
    assert_eq!(
        String::from_utf8_lossy(&received[0]),
        String::from_utf8(expected_request(target.port)).unwrap()
    );
    // And that is what the public builder says it sends.
    assert_eq!(
        request_bytes(&target).unwrap(),
        expected_request(target.port)
    );
}

#[test]
fn the_default_port_is_left_out_of_the_host_header() {
    let target = Target {
        host: "scanner.local".to_owned(),
        port: 443,
    };
    let text = String::from_utf8(request_bytes(&target).unwrap()).unwrap();
    assert!(text.contains("\r\nHost: scanner.local\r\n"), "{text}");
    let target = Target {
        host: "192.0.2.220".to_owned(),
        port: 8443,
    };
    let text = String::from_utf8(request_bytes(&target).unwrap()).unwrap();
    assert!(text.contains("\r\nHost: 192.0.2.220:8443\r\n"), "{text}");
}

#[test]
fn a_host_that_could_inject_a_header_or_a_path_is_refused_and_nothing_is_sent() {
    let id = identity();
    let server = Server::start(&id, vec![]);
    let dir = Scratch::new("badhost");
    let mut c = client(&dir);
    for host in [
        "",
        "a b",
        "evil\r\nX-Injected: 1",
        "host/../path",
        "host?x=1",
        "ho\0st",
        "h\u{e9}st",
        "host@evil",
        "host#frag",
    ] {
        let target = Target {
            host: host.to_owned(),
            port: server.port,
        };
        assert!(request_bytes(&target).is_none(), "{host:?}");
        assert!(
            matches!(c.status(&target), Err(StatusError::BadTarget)),
            "{host:?}"
        );
    }
    assert!(server.finish().is_empty(), "nothing was connected to");
}

#[test]
fn a_bracketed_ipv6_literal_and_a_dotted_name_are_plain_hosts() {
    for host in [
        "[::1]",
        "[fe80::1]",
        "Scanner.local.",
        "Scanner.local",
        "192.0.2.220",
        "scan-ner_1",
    ] {
        let target = Target {
            host: host.to_owned(),
            port: 443,
        };
        assert!(request_bytes(&target).is_some(), "{host}");
    }
}

// ---- replies -------------------------------------------------------------------------------------

#[test]
fn a_chunked_reply_and_a_reply_without_a_length_are_read_whole() {
    let id = identity();
    let (a, b) = STATUS_XML.split_at(60);
    let chunked = format!(
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{a}\r\n{:x}\r\n{b}\r\n0\r\n\r\n",
        a.len(),
        b.len()
    );
    let to_eof = format!("HTTP/1.0 200 OK\r\nConnection: close\r\n\r\n{STATUS_XML}");
    let server = Server::start(
        &id,
        vec![
            Reply::Bytes(chunked.into_bytes()),
            Reply::Bytes(to_eof.into_bytes()),
        ],
    );
    let dir = Scratch::new("shapes");
    let mut c = client(&dir);
    let target = server.target();
    for _ in 0..2 {
        assert_eq!(c.status(&target).unwrap().adf, AdfState::Empty);
    }
    let _ = server.finish();
}

#[test]
fn an_error_status_a_redirect_and_garbage_are_errors_and_a_redirect_is_not_followed() {
    let id = identity();
    let status_line = |line: &str| {
        Reply::Bytes(
            format!("{line}\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi").into_bytes(),
        )
    };
    let server = Server::start(
        &id,
        vec![
            status_line("HTTP/1.1 404 Not Found"),
            status_line("HTTP/1.1 503 Service Unavailable"),
            Reply::Bytes(
                b"HTTP/1.1 301 Moved\r\nLocation: https://127.0.0.1:1/other\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .to_vec(),
            ),
            Reply::Bytes(b"this is not http at all\r\n\r\n".to_vec()),
            ok("<html>not a status document</html>"),
        ],
    );
    let dir = Scratch::new("errors");
    let mut c = client(&dir);
    let target = server.target();
    for _ in 0..4 {
        assert!(matches!(c.status(&target), Err(StatusError::Http(_))));
    }
    assert!(matches!(c.status(&target), Err(StatusError::Parse(_))));
    let received = server.finish();
    assert_eq!(received.len(), 5, "no redirect was followed, no retry made");
    for request in received {
        assert_eq!(request, expected_request(target.port));
    }
}

#[test]
fn a_reply_that_never_ends_is_cut_off_at_the_size_limit() {
    let id = identity();
    let mut huge = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
    huge.extend(std::iter::repeat_n(b'x', 512 * 1024));
    let server = Server::start(&id, vec![Reply::Bytes(huge)]);
    let dir = Scratch::new("huge");
    let target = server.target();
    assert!(matches!(
        client(&dir).status(&target),
        Err(StatusError::Http(_) | StatusError::Parse(_))
    ));
    let _ = server.finish();
}

#[test]
fn a_scanner_that_stops_answering_is_a_timeout_not_a_hang() {
    let id = identity();
    let server = Server::start(&id, vec![Reply::Silent(Duration::from_secs(3))]);
    let dir = Scratch::new("silent");
    let target = server.target();
    let started = Instant::now();
    let mut c = HttpsStatusClient::new(&dir.path("pin.json"), Duration::from_millis(500));
    let error = c.status(&target).unwrap_err();
    assert!(
        matches!(&error, StatusError::Io(k) if matches!(k, io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock)),
        "{error:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    let _ = server.finish();
}

#[test]
fn a_refused_connection_and_a_plain_http_server_are_errors() {
    let dir = Scratch::new("refused");
    let closed = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let target = Target {
        host: "127.0.0.1".to_owned(),
        port: closed,
    };
    assert!(matches!(
        client(&dir).status(&target),
        Err(StatusError::Io(io::ErrorKind::ConnectionRefused))
    ));

    // A server that speaks plain HTTP on the port.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        if let Ok((mut tcp, _)) = listener.accept() {
            let _ = tcp.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n");
            thread::sleep(Duration::from_millis(200));
        }
    });
    let target = Target {
        host: "127.0.0.1".to_owned(),
        port,
    };
    let error = client(&dir).status(&target).unwrap_err();
    assert!(
        matches!(error, StatusError::Tls(_) | StatusError::Io(_)),
        "{error:?}"
    );
    handle.join().unwrap();
}

#[test]
fn a_tls_1_2_only_scanner_works() {
    let id = identity();
    let server = Server::start_with(server_config(&id, true), vec![ok(STATUS_XML)]);
    let dir = Scratch::new("tls12");
    let target = server.target();
    assert_eq!(client(&dir).status(&target).unwrap().adf, AdfState::Empty);
    let _ = server.finish();
}

// ---- the certificate pin ---------------------------------------------------------------------------

#[test]
fn the_certificate_is_pinned_on_first_contact_and_accepted_again() {
    let id = identity();
    let server = Server::start(&id, vec![ok(STATUS_XML), ok(STATUS_XML)]);
    let dir = Scratch::new("pin-first");
    let target = server.target();
    let mut c = client(&dir);
    assert!(
        PinFile::new(&dir.path("pin.json"))
            .load()
            .unwrap()
            .is_none()
    );
    c.status(&target).unwrap();
    let want = sha256(id.cert.as_ref());
    assert_eq!(
        PinFile::new(&dir.path("pin.json")).load().unwrap(),
        Some(want)
    );
    assert!(
        fs::read_to_string(dir.path("pin.json"))
            .unwrap()
            .contains(&to_hex(&want))
    );
    // A new client (a restart of the daemon) reads the pin back.
    client(&dir).status(&target).unwrap();
    let _ = server.finish();
}

#[test]
fn a_different_certificate_is_refused_and_no_request_is_sent_to_it() {
    let genuine = identity();
    let impostor = identity();
    let first = Server::start(&genuine, vec![ok(STATUS_XML)]);
    let dir = Scratch::new("pin-mismatch");
    client(&dir).status(&first.target()).unwrap();
    let _ = first.finish();

    let second = Server::start(&impostor, vec![ok(STATUS_XML)]);
    let target = second.target();
    let error = client(&dir).status(&target).unwrap_err();
    assert!(matches!(error, StatusError::PinMismatch), "{error:?}");
    let received = second.finish();
    assert_eq!(received.len(), 1);
    assert!(
        received[0].is_empty(),
        "no request reached the impostor: {:?}",
        received[0]
    );
    // The pin is untouched.
    assert_eq!(
        PinFile::new(&dir.path("pin.json")).load().unwrap(),
        Some(sha256(genuine.cert.as_ref()))
    );
}

#[test]
fn a_certificate_is_not_pinned_by_a_reply_that_is_not_a_status() {
    let id = identity();
    let server = Server::start(&id, vec![ok("<html/>")]);
    let dir = Scratch::new("pin-after-good");
    let target = server.target();
    assert!(client(&dir).status(&target).is_err());
    assert!(!dir.path("pin.json").exists(), "only a good status pins");
    let _ = server.finish();
}

#[test]
fn a_damaged_pin_file_is_an_error_and_the_scanner_is_not_contacted() {
    let id = identity();
    let server = Server::start(&id, vec![]);
    let dir = Scratch::new("pin-damaged");
    fs::write(dir.path("pin.json"), "garbage").unwrap();
    let target = server.target();
    assert!(matches!(
        client(&dir).status(&target),
        Err(StatusError::Pin(_))
    ));
    assert_eq!(server.finish().len(), 0);
}
