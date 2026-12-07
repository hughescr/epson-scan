//! The eSCL status client against an in-process TLS server with a
//! self-signed certificate generated here (`rcgen`, a dev-dependency).
//!
//! What these prove: the client sends exactly one `GET /eSCL/ScannerStatus`
//! and nothing else (the server records every byte it receives after the
//! handshake, and every connection it accepts, scripted or not), it accepts
//! the scanner's self-signed certificate on first contact and pins it (or
//! only the configured one), it refuses a different certificate afterwards
//! without sending a request, a redirect is not followed (its target sees no
//! connection), an endless reply is cut off early (the server counts what it
//! managed to send), one deadline bounds a peer that sends a byte at a time,
//! and bad replies, timeouts and refused connections are errors, not hangs.

use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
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
    /// These bytes one at a time, with this pause before each.
    Dribble(Vec<u8>, Duration),
    /// A `200` head and then `x` without end, counting the bytes that were
    /// sent before the client went away.
    Endless(Arc<AtomicUsize>),
}

fn ok(body: &str) -> Reply {
    Reply::Bytes(ok_bytes(body))
}

fn ok_bytes(body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// A TLS server on a loopback port. It accepts every connection until it is
/// finished: the scripted ones are served, and for each it records every
/// byte the client sent after the handshake (empty if the handshake
/// failed); any connection beyond the script is recorded too, with the raw
/// bytes it carried, so "nothing was contacted" is observed, not assumed.
struct Server {
    addr: SocketAddr,
    received: Arc<Mutex<Vec<Vec<u8>>>>,
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Server {
    fn start(identity: &Identity, replies: Vec<Reply>) -> Self {
        Self::start_with(server_config(identity, false), replies)
    }

    /// A listener that serves nothing and counts every connection.
    fn counting() -> Self {
        Self::start_with(server_config(&identity(), false), Vec::new())
    }

    fn start_with(config: Arc<ServerConfig>, replies: Vec<Reply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let received = Arc::new(Mutex::new(Vec::new()));
        let done = Arc::new(AtomicBool::new(false));
        let log = Arc::clone(&received);
        let finished = Arc::clone(&done);
        let handle = thread::spawn(move || {
            let mut replies = replies.into_iter();
            loop {
                let Ok((tcp, _)) = listener.accept() else {
                    return;
                };
                if finished.load(Ordering::SeqCst) {
                    return;
                }
                let bytes = match replies.next() {
                    Some(reply) => serve_one(&config, tcp, &reply),
                    None => drain_raw(tcp),
                };
                log.lock().unwrap().push(bytes);
            }
        });
        Self {
            addr,
            received,
            done,
            handle: Some(handle),
        }
    }

    fn target(&self) -> Target {
        Target { addr: self.addr }
    }

    /// Stop accepting and return what each connection received, in order.
    fn finish(mut self) -> Vec<Vec<u8>> {
        // Let a connection that is on its way arrive first.
        thread::sleep(Duration::from_millis(100));
        self.done.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        self.handle.take().unwrap().join().unwrap();
        self.received.lock().unwrap().clone()
    }
}

fn drain_raw(mut tcp: TcpStream) -> Vec<u8> {
    let _ = tcp.set_read_timeout(Some(Duration::from_millis(300)));
    let mut got = Vec::new();
    let _ = tcp.read_to_end(&mut got);
    got
}

fn serve_one(config: &Arc<ServerConfig>, tcp: TcpStream, reply: &Reply) -> Vec<u8> {
    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    // Each small write leaves at once (no Nagle delay): a dribbling reply
    // really arrives a byte at a time.
    tcp.set_nodelay(true).unwrap();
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
        Reply::Dribble(bytes, pause) => {
            for b in bytes {
                thread::sleep(*pause);
                if tls.write_all(&[*b]).and_then(|()| tls.flush()).is_err() {
                    return got;
                }
            }
        }
        Reply::Endless(sent) => {
            let _ = tls.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
            let chunk = [b'x'; 16 * 1024];
            let _ = tls.sock.set_write_timeout(Some(Duration::from_secs(2)));
            // Stop at 64 MiB whatever happens: the client must have gone
            // long before.
            while sent.load(Ordering::SeqCst) < 64 * 1024 * 1024 {
                if tls.write_all(&chunk).and_then(|()| tls.flush()).is_err() {
                    break;
                }
                sent.fetch_add(chunk.len(), Ordering::SeqCst);
            }
            return got;
        }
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

fn expected_request(addr: SocketAddr) -> Vec<u8> {
    format!(
        "GET /eSCL/ScannerStatus HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAccept: text/xml\r\nConnection: close\r\n\r\n",
        addr.port()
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
        String::from_utf8(expected_request(target.addr)).unwrap()
    );
    // And that is what the public builder says it sends.
    assert_eq!(request_bytes(&target), expected_request(target.addr));
}

#[test]
fn the_host_header_is_the_numeric_address_and_the_default_port_is_left_out() {
    let text = |addr: &str| {
        String::from_utf8(request_bytes(&Target {
            addr: addr.parse().unwrap(),
        }))
        .unwrap()
    };
    assert!(
        text("192.0.2.220:443").contains("\r\nHost: 192.0.2.220\r\n"),
        "{}",
        text("192.0.2.220:443")
    );
    assert!(text("192.0.2.220:8443").contains("\r\nHost: 192.0.2.220:8443\r\n"));
    assert!(text("[fd00::5]:443").contains("\r\nHost: [fd00::5]\r\n"));
    // The interface of a link-local address is not part of the header.
    assert!(text("[fe80::1%1]:8443").contains("\r\nHost: [fe80::1]:8443\r\n"));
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
    // Where the redirect points: it counts every connection.
    let elsewhere = Server::counting();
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
                format!(
                    "HTTP/1.1 301 Moved\r\nLocation: https://{}/eSCL/ScannerStatus\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    elsewhere.addr
                )
                .into_bytes(),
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
    assert_eq!(received.len(), 5, "no retry was made");
    for request in received {
        assert_eq!(request, expected_request(target.addr));
    }
    assert!(
        elsewhere.finish().is_empty(),
        "the redirect's target was never contacted"
    );
}

#[test]
fn a_reply_that_never_ends_is_cut_off_early_at_the_size_limit() {
    let id = identity();
    let sent = Arc::new(AtomicUsize::new(0));
    let server = Server::start(&id, vec![Reply::Endless(Arc::clone(&sent))]);
    let dir = Scratch::new("huge");
    let target = server.target();
    let started = Instant::now();
    let error = client(&dir).status(&target).unwrap_err();
    assert!(matches!(error, StatusError::Http(_)), "{error:?}");
    assert!(started.elapsed() < Duration::from_secs(5));
    let _ = server.finish();
    // The client stops reading at its limit (128 KiB) and closes: the
    // server's writes fail long before its 64 MiB. What it got out is the
    // limit plus what the socket buffers on both sides absorbed.
    let total = sent.load(Ordering::SeqCst);
    assert!(total < 16 * 1024 * 1024, "the server sent {total} bytes");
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
        matches!(&error, StatusError::Io(io::ErrorKind::TimedOut)),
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
fn a_peer_that_sends_one_byte_at_a_time_is_cut_off_at_the_one_deadline() {
    // Every read makes progress well inside any per-read timeout, so only an
    // absolute deadline over the whole request ends it: the whole reply
    // would take about 40 s.
    let id = identity();
    let server = Server::start(
        &id,
        vec![Reply::Dribble(
            ok_bytes(STATUS_XML),
            Duration::from_millis(100),
        )],
    );
    let dir = Scratch::new("dribble");
    let target = server.target();
    let started = Instant::now();
    let mut c = HttpsStatusClient::new(&dir.path("pin.json"), Duration::from_secs(1));
    let error = c.status(&target).unwrap_err();
    let took = started.elapsed();
    assert!(
        matches!(&error, StatusError::Io(io::ErrorKind::TimedOut)),
        "{error:?}"
    );
    assert!(took < Duration::from_millis(1800), "{took:?}");
    assert!(!dir.path("pin.json").exists(), "no status, no pin");
    let _ = server.finish();
}

#[test]
fn a_refused_connection_and_a_plain_http_server_are_errors() {
    let dir = Scratch::new("refused");
    let closed = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap()
    };
    assert!(matches!(
        client(&dir).status(&Target { addr: closed }),
        Err(StatusError::Io(io::ErrorKind::ConnectionRefused))
    ));

    // A server that speaks plain HTTP on the port.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        if let Ok((mut tcp, _)) = listener.accept() {
            let _ = tcp.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n");
            thread::sleep(Duration::from_millis(200));
        }
    });
    let error = client(&dir).status(&Target { addr }).unwrap_err();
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
fn the_certificate_is_pinned_on_first_contact_reported_once_and_accepted_again() {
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
    assert_eq!(c.take_enrolment(), Some(want), "the enrolment is reported");
    assert_eq!(c.take_enrolment(), None, "once");
    assert_eq!(c.verified_fingerprint(), Some(want));
    // A new client (a restart of the daemon) reads the pin back, and that
    // is not an enrolment.
    let mut again = client(&dir);
    again.status(&target).unwrap();
    assert_eq!(again.take_enrolment(), None);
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
        "no application byte reached the impostor: {:?}",
        received[0]
    );
    // The pin is untouched.
    assert_eq!(
        PinFile::new(&dir.path("pin.json")).load().unwrap(),
        Some(sha256(genuine.cert.as_ref()))
    );
}

#[test]
fn a_configured_fingerprint_is_required_on_first_contact_with_no_trust_on_first_use() {
    let genuine = identity();
    let impostor = identity();
    let dir = Scratch::new("pin-configured");
    let configured = Some(sha256(genuine.cert.as_ref()));

    let wrong = Server::start(&impostor, vec![ok(STATUS_XML)]);
    let error = client(&dir)
        .with_fingerprint(configured)
        .status(&wrong.target())
        .unwrap_err();
    assert!(matches!(error, StatusError::PinMismatch), "{error:?}");
    let received = wrong.finish();
    assert!(received[0].is_empty(), "{:?}", received[0]);
    assert!(!dir.path("pin.json").exists(), "nothing was pinned");

    let right = Server::start(&genuine, vec![ok(STATUS_XML)]);
    let mut c = client(&dir).with_fingerprint(configured);
    c.status(&right.target()).unwrap();
    assert_eq!(c.take_enrolment(), configured);
    assert_eq!(
        PinFile::new(&dir.path("pin.json")).load().unwrap(),
        configured
    );
    let _ = right.finish();
}

#[test]
fn a_pin_that_disagrees_with_the_configured_fingerprint_contacts_nothing() {
    let genuine = identity();
    let dir = Scratch::new("pin-disagree");
    PinFile::new(&dir.path("pin.json"))
        .store_new(&sha256(genuine.cert.as_ref()))
        .unwrap();
    let server = Server::start(&genuine, vec![]);
    let error = client(&dir)
        .with_fingerprint(Some([9; 32]))
        .status(&server.target())
        .unwrap_err();
    assert!(matches!(error, StatusError::Pin(_)), "{error:?}");
    assert!(server.finish().is_empty(), "no connection was made");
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
    assert!(server.finish().is_empty(), "no connection was made");
}

#[test]
fn a_symlinked_pin_file_is_an_error_and_the_scanner_is_not_contacted() {
    let id = identity();
    let server = Server::start(&id, vec![]);
    let dir = Scratch::new("pin-symlink");
    std::os::unix::fs::symlink(dir.path("elsewhere.json"), dir.path("pin.json")).unwrap();
    assert!(matches!(
        client(&dir).status(&server.target()),
        Err(StatusError::Pin(_))
    ));
    assert!(server.finish().is_empty(), "no connection was made");
    assert!(!dir.path("elsewhere.json").exists());
}
