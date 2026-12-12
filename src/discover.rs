//! Finding the scanner on the network (`DESIGN.md` "Trigger", "Measured
//! facts").
//!
//! The daemon sees discovery through [`Discovery`], so its loop is tested
//! without a network. [`mdns`] is the real source: a pure-Rust Bonjour
//! browser for `_uscan._tcp` (eSCL status, port 443). [`StaticHost`] stands
//! in for it when the owner sets `scanner_address`.
//!
//! # What an announcement may steer
//!
//! Bonjour answers come from any device on the network, so an announcement
//! may only name an address on the local network: an IPv4 private
//! (RFC 1918) or link-local (169.254/16) address, or an IPv6 unique local
//! (`fc00::/7`) or link-local address with its interface kept. Loopback,
//! unspecified, multicast, public and IPv4-mapped addresses are ignored
//! ([`acceptable_announced`]). The address found is only a candidate: the
//! daemon starts a job only on the address whose eSCL certificate it has
//! just verified against the pin, and the ESC/I-2 job goes to that same
//! address on the configured port (1865), never to a port or address that an
//! `_scanner._tcp` announcement names.
//!
//! That binding is not authentication: ESC/I-2 is plaintext and
//! unauthenticated, so a device that can take over the scanner's address
//! (or sits on the path) can read or replace the page data.

pub mod mdns;

use std::fmt;
use std::net::{IpAddr, SocketAddr};

/// The ESC/I-2 port, unless the configuration says otherwise.
pub const DEFAULT_ESCI2_PORT: u16 = 1865;

/// The eSCL HTTPS port, when discovery does not say.
pub const DEFAULT_ESCL_PORT: u16 = 443;

/// A scanner that is announced, and where its status is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Endpoint {
    /// The eSCL status address: numeric, with the HTTPS port (and, for an
    /// IPv6 link-local address, its interface).
    pub status: SocketAddr,
}

/// A change in what is announced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoveryEvent {
    /// The scanner is announced (or its address or port changed).
    Appeared(Endpoint),
    /// The announcement is gone (goodbye or expiry).
    Disappeared,
}

impl fmt::Display for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (eSCL)", self.status)
    }
}

/// Whether an announced address may be used. See the module documentation.
/// `scope` is the interface index (0: none).
#[must_use]
pub fn acceptable_announced(ip: IpAddr, scope: u32) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_private() || v4.is_link_local(),
        IpAddr::V6(v6) => {
            if v6.to_ipv4_mapped().is_some() {
                return false;
            }
            if v6.is_unique_local() {
                return true;
            }
            v6.is_unicast_link_local() && scope != 0
        }
    }
}

/// What the daemon asks of discovery. Never blocks.
pub trait Discovery {
    /// The changes since the last call, oldest first (a bounded batch).
    fn poll(&mut self) -> Vec<DiscoveryEvent>;
}

/// `scanner_address`: the scanner is always "announced" at one address;
/// whether it is there is up to the status poll.
pub struct StaticHost {
    endpoint: Option<Endpoint>,
}

impl StaticHost {
    #[must_use]
    pub fn new(endpoint: Endpoint) -> Self {
        Self {
            endpoint: Some(endpoint),
        }
    }
}

impl Discovery for StaticHost {
    fn poll(&mut self) -> Vec<DiscoveryEvent> {
        self.endpoint
            .take()
            .map(DiscoveryEvent::Appeared)
            .into_iter()
            .collect()
    }
}

#[cfg(test)]
mod tests;
