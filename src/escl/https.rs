//! The HTTPS client for the one status request.
//!
//! This is a separate, minimal client for eSCL only: the reader path's HTTP
//! client is built without TLS on purpose and stays that way.
//!
//! # How certificate checking is relaxed, and where
//!
//! The scanner's certificate is self-signed, so there is no certificate
//! authority to check it against, and its name is not one a certificate
//! authority would vouch for. Instead of switching verification off, this
//! client replaces rustls's verifier with a pinning one
//! (`PinningVerifier`), used for this client's connections to the scanner
//! and nothing else:
//!
//! - On first contact any certificate is accepted, and its SHA-256
//!   fingerprint is remembered. It is written to the pin file only after the
//!   scanner has also given a good status reply on that connection.
//! - On every later connection the certificate must be byte-for-byte the
//!   pinned one. Otherwise the handshake fails before any request byte is
//!   sent ([`StatusError::PinMismatch`]).
//! - The handshake signature is still checked against the certificate's key
//!   (`verify_tls12_signature`, `verify_tls13_signature`), so the peer must
//!   hold the pinned key.
//! - The certificate's name and validity dates are not checked (a printer's
//!   certificate is often expired or named for another host).
//!
//! - With `scanner_fingerprint` configured, first contact must present that
//!   certificate: there is no trust on first use. A pin file that disagrees
//!   with the configured fingerprint fails closed.
//! - A pin file that cannot be read (a symlink, not a regular file, not a
//!   pin) fails closed before any connection is made.
//!
//! The only request ever built is [`request_bytes`]: `GET /eSCL/ScannerStatus`
//! with fixed headers. Redirects are not followed and nothing is retried.
//!
//! # One deadline
//!
//! The client's timeout is one absolute deadline for the whole request:
//! connect, every read and write of the TLS handshake, the request, and
//! every read of the reply. Before each underlying socket operation the
//! socket's timeout is set to the time left ([`DeadlineStream`]), so a peer
//! that sends one byte at a time cannot stretch the request past it. The
//! address is numeric: no resolver is asked.

use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{
    CertificateError, ClientConfig, ClientConnection, DigitallySignedStruct, Error as TlsError,
    OtherError, SignatureScheme,
};

use super::parse::parse_status;
use super::pin::{Fingerprint, PinFile, Stored};
use super::{EsclStatus, STATUS_PATH, StatusError, StatusSource, Target};

/// The default HTTPS port: left out of the `Host` header.
const HTTPS_PORT: u16 = 443;

/// The most bytes read from one reply (head and body).
const MAX_REPLY: usize = 128 * 1024;

/// The exact bytes of the request for `target`. The `Host` header is the
/// numeric address (an IPv6 one in brackets, without its interface).
#[must_use]
pub fn request_bytes(target: &Target) -> Vec<u8> {
    let ip = match target.addr.ip() {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => format!("[{v6}]"),
    };
    let host = if target.addr.port() == HTTPS_PORT {
        ip
    } else {
        format!("{ip}:{}", target.addr.port())
    };
    format!(
        "GET {STATUS_PATH} HTTP/1.1\r\nHost: {host}\r\nAccept: text/xml\r\nConnection: close\r\n\r\n"
    )
    .into_bytes()
}

/// A socket whose every read and write is bounded by what is left of one
/// absolute deadline. See "One deadline" in the module documentation.
pub struct DeadlineStream {
    tcp: TcpStream,
    deadline: Instant,
}

impl DeadlineStream {
    #[must_use]
    pub fn new(tcp: TcpStream, deadline: Instant) -> Self {
        Self { tcp, deadline }
    }

    /// Set the socket's timeouts to the time left, or fail if none is.
    fn arm(&self) -> io::Result<()> {
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the request's deadline passed",
            ));
        }
        self.tcp.set_read_timeout(Some(left))?;
        self.tcp.set_write_timeout(Some(left))
    }
}

impl Read for DeadlineStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.arm()?;
        self.tcp.read(buf).map_err(timed_out)
    }
}

impl Write for DeadlineStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.arm()?;
        self.tcp.write(buf).map_err(timed_out)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.tcp.flush()
    }
}

/// A socket timeout reads as `WouldBlock` on macOS: it is the deadline.
fn timed_out(e: io::Error) -> io::Error {
    if e.kind() == io::ErrorKind::WouldBlock {
        io::Error::new(io::ErrorKind::TimedOut, "the request's deadline passed")
    } else {
        e
    }
}

/// What the verifier saw, for the caller to read after the handshake.
#[derive(Debug, Default)]
struct Seen {
    fingerprint: Option<Fingerprint>,
    mismatch: bool,
}

/// Accepts the one certificate it was told to expect, or (with no pin yet)
/// any first certificate. See the module documentation.
#[derive(Debug)]
struct PinningVerifier {
    expected: Option<Fingerprint>,
    algorithms: WebPkiSupportedAlgorithms,
    seen: Arc<Mutex<Seen>>,
}

fn fingerprint_of(der: &[u8]) -> Fingerprint {
    let digest = ring::digest::digest(&ring::digest::SHA256, der);
    let mut out = [0_u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

impl ServerCertVerifier for PinningVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        let fingerprint = fingerprint_of(end_entity.as_ref());
        let mut seen = self
            .seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        seen.fingerprint = Some(fingerprint);
        match self.expected {
            Some(pinned) if pinned != fingerprint => {
                seen.mismatch = true;
                Err(TlsError::InvalidCertificate(CertificateError::Other(
                    OtherError(Arc::new(PinMismatch)),
                )))
            }
            _ => Ok(ServerCertVerified::assertion()),
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

#[derive(Debug)]
struct PinMismatch;

impl std::fmt::Display for PinMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("certificate is not the pinned one")
    }
}

impl std::error::Error for PinMismatch {}

/// Fetches `GET /eSCL/ScannerStatus` over TLS, pinning the certificate.
pub struct HttpsStatusClient {
    pin: PinFile,
    timeout: Duration,
    configured: Option<Fingerprint>,
    enrolled: Option<Fingerprint>,
    verified: Option<Fingerprint>,
}

impl HttpsStatusClient {
    /// `timeout` bounds the whole request (connect, handshake, reply).
    #[must_use]
    pub fn new(pin_file: &Path, timeout: Duration) -> Self {
        Self {
            pin: PinFile::new(pin_file),
            timeout,
            configured: None,
            enrolled: None,
            verified: None,
        }
    }

    /// First contact must present this certificate (`scanner_fingerprint`).
    #[must_use]
    pub fn with_fingerprint(mut self, fingerprint: Option<Fingerprint>) -> Self {
        self.configured = fingerprint;
        self
    }
}

fn provider() -> CryptoProvider {
    // ring's provider is marked deprecated for lacking post-quantum key
    // exchange; a printer on the home network offers none and needs none, and
    // ring avoids a C toolchain dependency.
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider()
}

fn io_error(e: &io::Error) -> StatusError {
    match e
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<TlsError>())
    {
        Some(tls) => StatusError::Tls(tls.to_string()),
        None => StatusError::Io(e.kind()),
    }
}

fn connect(addr: SocketAddr, deadline: Instant) -> Result<TcpStream, StatusError> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(StatusError::Io(io::ErrorKind::TimedOut));
    }
    TcpStream::connect_timeout(&addr, left).map_err(|e| StatusError::Io(timed_out(e).kind()))
}

fn http_error(why: &str) -> StatusError {
    StatusError::Http(why.to_owned())
}

/// Read the reply until it is complete, ends, or is too long. Returns the
/// body of a `200` reply.
fn read_reply(
    stream: &mut rustls::Stream<'_, ClientConnection, DeadlineStream>,
) -> Result<Vec<u8>, StatusError> {
    let mut data = Vec::new();
    let mut buf = [0_u8; 4096];
    loop {
        if let Some(body) = split_reply(&data, false)? {
            return Ok(body);
        }
        if data.len() > MAX_REPLY {
            return Err(http_error("the reply is too long"));
        }
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            // The scanner closed without a TLS close: that ends the reply.
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(io_error(&e)),
        }
    }
    split_reply(&data, true)?.ok_or_else(|| http_error("the reply ended early"))
}

/// The body of the reply in `data`, if it is complete (`eof`: the connection
/// has ended, so a reply without a length is complete). `Ok(None)` means
/// more is needed.
fn split_reply(data: &[u8], eof: bool) -> Result<Option<Vec<u8>>, StatusError> {
    let Some(head_end) = data.windows(4).position(|w| w == b"\r\n\r\n") else {
        return if eof {
            Err(http_error("no HTTP reply head"))
        } else {
            Ok(None)
        };
    };
    let head = String::from_utf8_lossy(&data[..head_end]);
    let body = &data[head_end + 4..];
    let mut lines = head.split("\r\n");
    let mut status_line = lines.next().unwrap_or("").split_whitespace();
    let version = status_line.next().unwrap_or("");
    let code = status_line.next().unwrap_or("");
    if !version.starts_with("HTTP/1.") {
        return Err(http_error("not an HTTP reply"));
    }
    if code != "200" {
        return Err(StatusError::Http(format!(
            "status {}",
            super::sanitise_token(code)
        )));
    }
    let mut length = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let (name, value) = (name.trim(), value.trim());
        if name.eq_ignore_ascii_case("content-length") {
            length = Some(
                value
                    .parse::<usize>()
                    .map_err(|_| http_error("bad Content-Length"))?,
            );
        } else if name.eq_ignore_ascii_case("transfer-encoding")
            && value.eq_ignore_ascii_case("chunked")
        {
            chunked = true;
        }
    }
    if chunked {
        return match dechunk(body) {
            Err(()) => Err(http_error("bad chunked body")),
            Ok(Some(whole)) => Ok(Some(whole)),
            Ok(None) if eof => Err(http_error("the chunked body ended early")),
            Ok(None) => Ok(None),
        };
    }
    match length {
        Some(n) if n > MAX_REPLY => Err(http_error("the reply is too long")),
        Some(n) if body.len() >= n => Ok(Some(body[..n].to_vec())),
        Some(_) if eof => Err(http_error("the body ended early")),
        None if eof => Ok(Some(body.to_vec())),
        Some(_) | None => Ok(None),
    }
}

/// Decode a chunked body. `Ok(None)` if it is not all here yet.
fn dechunk(mut body: &[u8]) -> Result<Option<Vec<u8>>, ()> {
    let mut out = Vec::new();
    loop {
        let Some(line_end) = body.windows(2).position(|w| w == b"\r\n") else {
            return Ok(None);
        };
        let line = std::str::from_utf8(&body[..line_end]).map_err(|_| ())?;
        let size = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size, 16).map_err(|_| ())?;
        if size == 0 {
            return Ok(Some(out));
        }
        let start = line_end + 2;
        let end = start.checked_add(size).ok_or(())?;
        if end.checked_add(2).ok_or(())? > body.len() {
            return Ok(None);
        }
        out.extend_from_slice(&body[start..end]);
        if out.len() > MAX_REPLY {
            return Err(());
        }
        body = &body[end + 2..];
    }
}

impl StatusSource for HttpsStatusClient {
    fn take_enrolment(&mut self) -> Option<Fingerprint> {
        self.enrolled.take()
    }

    fn verified_fingerprint(&self) -> Option<Fingerprint> {
        self.verified
    }

    fn status(&mut self, target: &Target) -> Result<EsclStatus, StatusError> {
        self.verified = None;
        let request = request_bytes(target);
        let deadline = Instant::now() + self.timeout;
        let pinned = self
            .pin
            .load()
            .map_err(|e| StatusError::Pin(format!("cannot read ({}): {e}", e.kind())))?;
        let expected = match (pinned, self.configured) {
            (Some(pin), Some(configured)) if pin != configured => {
                return Err(StatusError::Pin(
                    "the pin file and scanner_fingerprint name different certificates".to_owned(),
                ));
            }
            (pin, configured) => pin.or(configured),
        };

        let seen = Arc::new(Mutex::new(Seen::default()));
        let provider = Arc::new(provider());
        let verifier = PinningVerifier {
            expected,
            algorithms: provider.signature_verification_algorithms,
            seen: Arc::clone(&seen),
        };
        let config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| StatusError::Tls(e.to_string()))?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(verifier))
            .with_no_client_auth();
        let mut conn = ClientConnection::new(
            Arc::new(config),
            ServerName::IpAddress(target.addr.ip().into()),
        )
        .map_err(|e| StatusError::Tls(e.to_string()))?;

        let mut tcp = DeadlineStream::new(connect(target.addr, deadline)?, deadline);
        // Handshake first, on its own: the pin is checked, and a mismatch
        // ends the connection, before a byte of the request is written.
        while conn.is_handshaking() {
            if let Err(e) = conn.complete_io(&mut tcp) {
                let mismatch = seen
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .mismatch;
                return Err(if mismatch {
                    StatusError::PinMismatch
                } else {
                    io_error(&e)
                });
            }
        }
        let mut stream = rustls::Stream::new(&mut conn, &mut tcp);
        stream.write_all(&request).map_err(|e| io_error(&e))?;
        stream.flush().map_err(|e| io_error(&e))?;
        let body = read_reply(&mut stream)?;
        let status = parse_status(&body).map_err(StatusError::Parse)?;

        let fingerprint = seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fingerprint
            .ok_or_else(|| StatusError::Tls("no certificate was seen".to_owned()))?;
        if pinned.is_none() {
            match self.pin.store_new(&fingerprint) {
                Ok(Stored::New) => self.enrolled = Some(fingerprint),
                Ok(Stored::Same) => {}
                Err(e) => {
                    return Err(StatusError::Pin(format!(
                        "cannot write ({}): {e}",
                        e.kind()
                    )));
                }
            }
        }
        self.verified = Some(fingerprint);
        Ok(status)
    }
}
