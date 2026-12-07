//! The base URL of an OpenAI-compatible server, parsed before any connection.
//!
//! The page image goes to whatever host a reader spec names, so the spec is
//! parsed strictly instead of handed to an HTTP client as a string. A string
//! such as `http://localhost@evil.example/v1` would connect to `evil.example`
//! (everything before the `@` is userinfo), and a query or a `..` segment can
//! send the request to another path. [`Endpoint::parse`] accepts only
//!
//! ```text
//! http://HOST[:PORT][/SEGMENT]...
//! ```
//!
//! with these rules:
//!
//! - The scheme is `http`. The build has no TLS, so `https` is refused rather
//!   than silently downgraded.
//! - No userinfo (`@`), no query (`?`), no fragment (`#`), no whitespace,
//!   control character, backslash, percent escape or non-ASCII character.
//! - The host is a registered name (letters, digits, `-`, `.`, `_`), an IPv4
//!   address, or a bracketed IPv6 address, and not empty.
//! - The port, if present, is digits only and in `1..=65535`.
//! - The path is a list of segments joined by `/`. Empty segments (a trailing
//!   or doubled slash) are dropped; `.` and `..` are refused. The request
//!   goes to the segments with `chat/completions` appended as two more
//!   segments ([`Endpoint::chat_completions_url`]).
//!
//! [`Endpoint::is_loopback`] says whether the host is the machine itself
//! (`localhost`, `127.0.0.0/8`, `[::1]`); any other host needs the explicit
//! `--allow-remote-readers` opt-in because the page image leaves the Mac.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::str::FromStr;

/// Why a base URL was refused. The text never echoes the URL, which may hold
/// a password.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointError {
    /// Not `http://`: another scheme, or no scheme.
    NotHttp,
    /// A rule of the grammar was broken; the text says which.
    Bad(&'static str),
}

impl fmt::Display for EndpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotHttp => f.write_str(
                "only plain http:// base URLs are supported (a local server; this build has no TLS)",
            ),
            Self::Bad(why) => write!(f, "bad base URL: {why}"),
        }
    }
}

impl std::error::Error for EndpointError {}

/// A parsed `http://host[:port]/path` base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// The host, lower case; an IPv6 address keeps its brackets.
    pub host: String,
    /// The port, if the URL had one.
    pub port: Option<u16>,
    /// The path segments, without empty ones.
    pub segments: Vec<String>,
}

/// The port of `http` when a URL names none.
const DEFAULT_PORT: u16 = 80;

/// The address a host is, if it is an IP literal: an IPv4 address, or an IPv6
/// one in brackets. An IPv4-mapped IPv6 address is returned as the IPv4
/// address it maps, so that it compares and classifies as that host.
fn ip_literal(host: &str) -> Option<IpAddr> {
    let ip = match host.strip_prefix('[') {
        Some(inner) => IpAddr::V6(inner.strip_suffix(']')?.parse::<Ipv6Addr>().ok()?),
        None => IpAddr::V4(host.parse::<Ipv4Addr>().ok()?),
    };
    Some(ip.to_canonical())
}

fn host_ok(host: &str) -> Result<(), EndpointError> {
    if host.is_empty() {
        return Err(EndpointError::Bad("the host is empty"));
    }
    if let Some(inner) = host.strip_prefix('[') {
        let inner = inner
            .strip_suffix(']')
            .ok_or(EndpointError::Bad("an unclosed [ in the host"))?;
        // A bracketed host must be an IPv6 address, not just look like one.
        return if inner.parse::<Ipv6Addr>().is_ok() {
            Ok(())
        } else {
            Err(EndpointError::Bad("the IPv6 host is not an address"))
        };
    }
    if host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_'))
    {
        Ok(())
    } else {
        Err(EndpointError::Bad(
            "the host has characters a host name cannot",
        ))
    }
}

fn port_of(text: &str) -> Result<u16, EndpointError> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(EndpointError::Bad("the port is not a number"));
    }
    text.parse::<u16>()
        .ok()
        .filter(|&p| p != 0)
        .ok_or(EndpointError::Bad("the port is not from 1 to 65535"))
}

impl Endpoint {
    /// Parse a base URL (see the module docs for the grammar).
    ///
    /// # Errors
    /// [`EndpointError::NotHttp`] unless the URL starts with `http://`,
    /// [`EndpointError::Bad`] for anything else the grammar refuses.
    pub fn parse(base: &str) -> Result<Self, EndpointError> {
        let scheme_end = base.find("://").ok_or(EndpointError::NotHttp)?;
        if !base[..scheme_end].eq_ignore_ascii_case("http") {
            return Err(EndpointError::NotHttp);
        }
        let rest = &base[scheme_end + 3..];
        if !rest.is_ascii()
            || rest
                .bytes()
                .any(|b| b.is_ascii_control() || b == b' ' || b == b'\\')
        {
            return Err(EndpointError::Bad(
                "it holds a space, control character, backslash or non-ASCII character",
            ));
        }
        for (mark, why) in [
            ('@', "user information (user@host) is not allowed"),
            ('?', "a query is not allowed"),
            ('#', "a fragment is not allowed"),
            ('%', "percent escapes are not allowed"),
        ] {
            if rest.contains(mark) {
                return Err(EndpointError::Bad(why));
            }
        }
        let (authority, path) = rest.find('/').map_or((rest, ""), |at| rest.split_at(at));
        let (host, port) = if authority.starts_with('[') {
            let close = authority
                .find(']')
                .ok_or(EndpointError::Bad("an unclosed [ in the host"))?;
            let (host, after) = authority.split_at(close + 1);
            match after.strip_prefix(':') {
                Some(port) => (host, Some(port_of(port)?)),
                None if after.is_empty() => (host, None),
                None => return Err(EndpointError::Bad("text after the IPv6 host")),
            }
        } else {
            match authority.split_once(':') {
                Some((host, port)) => (host, Some(port_of(port)?)),
                None => (authority, None),
            }
        };
        host_ok(host)?;
        let host = host.to_ascii_lowercase();
        // An IP literal is kept as the address it is, in one spelling.
        let host = match ip_literal(&host) {
            Some(IpAddr::V6(v6)) => format!("[{v6}]"),
            _ => host,
        };
        let mut segments = Vec::new();
        for segment in path.split('/').filter(|s| !s.is_empty()) {
            if segment == "." || segment == ".." {
                return Err(EndpointError::Bad("a . or .. path segment is not allowed"));
            }
            segments.push(segment.to_owned());
        }
        Ok(Self {
            host,
            port,
            segments,
        })
    }

    /// `http://host[:port][/segment]...`, the canonical base URL.
    #[must_use]
    pub fn base_url(&self) -> String {
        let mut url = format!("http://{}", self.host);
        if let Some(port) = self.port {
            url.push(':');
            url.push_str(&port.to_string());
        }
        for segment in &self.segments {
            url.push('/');
            url.push_str(segment);
        }
        url
    }

    /// The URL of the chat completions call: the base's segments with
    /// `chat` and `completions` appended.
    #[must_use]
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url())
    }

    /// Whether the host is this machine: `localhost`, an address in
    /// `127.0.0.0/8`, `::1` (however it is written), or an IPv4-mapped
    /// address of `127.0.0.0/8` (`::ffff:127.0.0.1`). The host is judged as
    /// the address it parses to, never as text.
    #[must_use]
    pub fn is_loopback(&self) -> bool {
        self.host == "localhost" || ip_literal(&self.host).is_some_and(|ip| ip.is_loopback())
    }

    /// A string that is equal for two endpoints that reach the same server:
    /// `localhost` and `127.0.0.1` are one host, a missing port is port 80,
    /// and an IP literal is compared as the address it is (`::1`,
    /// `0:0:0:0:0:0:0:1` and `[::1]` are one host; `::ffff:127.0.0.1` is
    /// `127.0.0.1`).
    #[must_use]
    pub fn identity(&self) -> String {
        let host = if self.host == "localhost" {
            "127.0.0.1".to_owned()
        } else if let Some(ip) = ip_literal(&self.host) {
            match ip {
                IpAddr::V4(v4) => v4.to_string(),
                IpAddr::V6(v6) => format!("[{v6}]"),
            }
        } else {
            self.host.clone()
        };
        format!(
            "{host}:{}/{}",
            self.port.unwrap_or(DEFAULT_PORT),
            self.segments.join("/")
        )
    }
}

impl FromStr for Endpoint {
    type Err = EndpointError;

    fn from_str(base: &str) -> Result<Self, Self::Err> {
        Self::parse(base)
    }
}

impl fmt::Display for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.base_url())
    }
}

#[cfg(test)]
mod tests;
