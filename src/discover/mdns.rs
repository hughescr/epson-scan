//! Bonjour discovery with the `mdns-sd` crate.
//!
//! The design leaves the choice open between spawning `dns-sd` and a
//! library. A pure-Rust browser was chosen: it needs no child process to
//! start, parse and reap, its events are typed (no scraping of `dns-sd`
//! output), and it can be fed canned data in tests.
//!
//! Two layers, so that the logic is tested on canned data:
//!
//! * [`ServiceNotice`]: the facts the daemon needs from one mDNS event, and
//!   [`notice_from_event`], the translation from the crate's `ServiceEvent`.
//! * [`Browser`]: a pure state machine from notices to
//!   [`DiscoveryEvent`]s.
//!
//! [`MdnsDiscovery`] runs the crate's daemon thread and feeds the two layers.

use std::net::{IpAddr, Ipv6Addr};

use mdns_sd::{ServiceDaemon, ServiceEvent, instance_name_unescaped};

use super::{DEFAULT_ESCI2_PORT, Discovery, DiscoveryEvent, Endpoint};

/// `_uscan._tcp`: eSCL, the status port.
pub const USCAN: &str = "_uscan._tcp.local.";
/// `_scanner._tcp`: ESC/I-2.
pub const SCANNER: &str = "_scanner._tcp.local.";

/// Which service a notice is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Uscan,
    Scanner,
}

impl Kind {
    fn of(ty_domain: &str) -> Option<Self> {
        if ty_domain.eq_ignore_ascii_case(USCAN) {
            Some(Self::Uscan)
        } else if ty_domain.eq_ignore_ascii_case(SCANNER) {
            Some(Self::Scanner)
        } else {
            None
        }
    }
}

/// One mDNS fact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServiceNotice {
    /// A service instance resolved.
    Resolved {
        kind: Kind,
        /// The instance's full name.
        instance: String,
        /// The unescaped instance name (`ES-C320W Scanner`).
        label: String,
        addrs: Vec<IpAddr>,
        port: u16,
    },
    /// A service instance went away.
    Removed { kind: Kind, instance: String },
}

/// The notice for one `mdns-sd` event, if it is one the daemon uses.
#[must_use]
pub fn notice_from_event(event: &ServiceEvent) -> Option<ServiceNotice> {
    match event {
        ServiceEvent::ServiceResolved(resolved) => {
            let kind = Kind::of(&resolved.ty_domain)?;
            let mut addrs: Vec<IpAddr> = resolved
                .addresses
                .iter()
                .map(mdns_sd::ScopedIp::to_ip_addr)
                .collect();
            addrs.sort();
            Some(ServiceNotice::Resolved {
                kind,
                instance: resolved.fullname.clone(),
                label: instance_name_unescaped(&resolved.fullname),
                addrs,
                port: resolved.port,
            })
        }
        ServiceEvent::ServiceRemoved(ty_domain, fullname) => Some(ServiceNotice::Removed {
            kind: Kind::of(ty_domain)?,
            instance: fullname.clone(),
        }),
        _ => None,
    }
}

/// An IPv6 address worth connecting to: not link-local (it would need a zone
/// to connect), loopback, unspecified or multicast.
fn usable_v6(addr: Ipv6Addr) -> bool {
    let link_local = addr.segments()[0] & 0xffc0 == 0xfe80;
    !(link_local || addr.is_loopback() || addr.is_unspecified() || addr.is_multicast())
}

/// The host to connect to: the lowest IPv4 address, else the lowest usable
/// IPv6 address in brackets.
fn choose_host(addrs: &[IpAddr]) -> Option<String> {
    let v4 = addrs
        .iter()
        .filter_map(|a| match a {
            IpAddr::V4(v4) => Some(*v4),
            IpAddr::V6(_) => None,
        })
        .min();
    if let Some(v4) = v4 {
        return Some(v4.to_string());
    }
    addrs
        .iter()
        .filter_map(|a| match a {
            IpAddr::V6(v6) if usable_v6(*v6) => Some(*v6),
            _ => None,
        })
        .min()
        .map(|v6| format!("[{v6}]"))
}

/// The status service as last resolved.
struct StatusService {
    instance: String,
    host: String,
    port: u16,
}

/// From notices to discovery events.
pub struct Browser {
    name_match: String,
    status: Option<StatusService>,
    /// The ESC/I-2 service's instance and port.
    esci2: Option<(String, u16)>,
}

impl Browser {
    /// `name_match`: only instances whose name contains this text (case
    /// blind) are the scanner.
    #[must_use]
    pub fn new(name_match: &str) -> Self {
        Self {
            name_match: name_match.to_lowercase(),
            status: None,
            esci2: None,
        }
    }

    fn matches(&self, label: &str) -> bool {
        label.to_lowercase().contains(&self.name_match)
    }

    fn appeared(&self) -> Vec<DiscoveryEvent> {
        self.status
            .as_ref()
            .map(|s| {
                DiscoveryEvent::Appeared(Endpoint {
                    host: s.host.clone(),
                    escl_port: s.port,
                    esci2_port: self.esci2.as_ref().map_or(DEFAULT_ESCI2_PORT, |(_, p)| *p),
                })
            })
            .into_iter()
            .collect()
    }

    /// Take one notice.
    pub fn on_notice(&mut self, notice: ServiceNotice) -> Vec<DiscoveryEvent> {
        match notice {
            ServiceNotice::Resolved {
                kind,
                instance,
                label,
                addrs,
                port,
            } => {
                if port == 0 || !self.matches(&label) {
                    return Vec::new();
                }
                match kind {
                    Kind::Uscan => {
                        let Some(host) = choose_host(&addrs) else {
                            return Vec::new();
                        };
                        self.status = Some(StatusService {
                            instance,
                            host,
                            port,
                        });
                    }
                    Kind::Scanner => self.esci2 = Some((instance, port)),
                }
                self.appeared()
            }
            ServiceNotice::Removed { kind, instance } => match kind {
                Kind::Uscan => {
                    if self.status.as_ref().is_some_and(|s| s.instance == instance) {
                        self.status = None;
                        vec![DiscoveryEvent::Disappeared]
                    } else {
                        Vec::new()
                    }
                }
                Kind::Scanner => {
                    if self.esci2.as_ref().is_some_and(|(i, _)| *i == instance) {
                        self.esci2 = None;
                    }
                    Vec::new()
                }
            },
        }
    }
}

/// Why discovery could not start.
#[derive(Debug)]
pub struct StartError(pub String);

impl std::fmt::Display for StartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot start Bonjour discovery: {}", self.0)
    }
}

impl std::error::Error for StartError {}

/// The real source.
pub struct MdnsDiscovery {
    browser: Browser,
    daemon: ServiceDaemon,
    status_rx: mdns_sd::Receiver<ServiceEvent>,
    esci2_rx: mdns_sd::Receiver<ServiceEvent>,
}

impl MdnsDiscovery {
    /// Start browsing.
    ///
    /// # Errors
    /// [`StartError`] if the mDNS daemon cannot start (no usable network
    /// interface, or the Local Network permission was refused).
    pub fn start(name_match: &str) -> Result<Self, StartError> {
        let fail = |e: mdns_sd::Error| StartError(e.to_string());
        let daemon = ServiceDaemon::new().map_err(fail)?;
        let status_rx = daemon.browse(USCAN).map_err(fail)?;
        let esci2_rx = daemon.browse(SCANNER).map_err(fail)?;
        Ok(Self {
            browser: Browser::new(name_match),
            daemon,
            status_rx,
            esci2_rx,
        })
    }
}

impl Discovery for MdnsDiscovery {
    fn poll(&mut self) -> Vec<DiscoveryEvent> {
        // The ESC/I-2 service first, so that a status service resolving in
        // the same poll is announced with the right port at once.
        let events: Vec<ServiceEvent> = self
            .esci2_rx
            .try_iter()
            .chain(self.status_rx.try_iter())
            .collect();
        events
            .iter()
            .filter_map(notice_from_event)
            .flat_map(|notice| self.browser.on_notice(notice))
            .collect()
    }
}

impl Drop for MdnsDiscovery {
    fn drop(&mut self) {
        // Stops the crate's thread; the reply is not needed.
        let _ = self.daemon.shutdown();
    }
}
