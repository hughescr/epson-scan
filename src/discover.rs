//! Finding the scanner on the network (`DESIGN.md` "Trigger", "Measured
//! facts").
//!
//! The daemon sees discovery through [`Discovery`], so its loop is tested
//! without a network. [`mdns`] is the real source: a pure-Rust Bonjour
//! browser for `_uscan._tcp` (eSCL status, port 443) and `_scanner._tcp`
//! (ESC/I-2, port 1865). [`StaticHost`] stands in for it when the owner gives
//! `--host`.

pub mod mdns;

use std::fmt;

/// The ESC/I-2 port, when discovery does not say.
pub const DEFAULT_ESCI2_PORT: u16 = 1865;

/// The eSCL HTTPS port, when discovery does not say.
pub const DEFAULT_ESCL_PORT: u16 = 443;

/// A scanner that is announced, and how to reach it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// A name or an address to connect to (an IPv4 address from Bonjour).
    pub host: String,
    /// The eSCL status port (HTTPS).
    pub escl_port: u16,
    /// The ESC/I-2 port.
    pub esci2_port: u16,
}

/// A change in what is announced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscoveryEvent {
    /// The scanner is announced (or its address or port changed).
    Appeared(Endpoint),
    /// The announcement is gone (goodbye or expiry).
    Disappeared,
}

impl fmt::Display for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (eSCL port {}, ESC/I-2 port {})",
            self.host, self.escl_port, self.esci2_port
        )
    }
}

/// What the daemon asks of discovery. Never blocks.
pub trait Discovery {
    /// The changes since the last call, oldest first.
    fn poll(&mut self) -> Vec<DiscoveryEvent>;
}

/// `--host`: the scanner is always "announced" at one address; whether it is
/// there is up to the status poll.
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
