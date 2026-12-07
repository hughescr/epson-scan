//! Bonjour discovery with the `mdns-sd` crate.
//!
//! The design leaves the choice open between spawning `dns-sd` and a
//! library. A pure-Rust browser was chosen: it needs no child process to
//! start, parse and reap, its events are typed (no scraping of `dns-sd`
//! output), and it can be fed canned data in tests.
//!
//! Only `_uscan._tcp` (eSCL) is browsed. The ESC/I-2 port is configuration,
//! not something an announcement may steer (see the parent module).
//!
//! Two layers, so that the logic is tested on canned data:
//!
//! * [`ServiceNotice`]: the facts the daemon needs from one mDNS event, and
//!   [`notice_from_event`], the translation from the crate's `ServiceEvent`.
//! * [`Browser`]: a pure state machine from notices to
//!   [`DiscoveryEvent`]s. It keeps only acceptable addresses
//!   ([`super::acceptable_announced`]), prefers IPv4, then IPv6 unique
//!   local, then IPv6 link-local with its interface, and says nothing when
//!   an announcement repeats what it already said (announcement churn costs
//!   nothing downstream).
//!
//! [`MdnsDiscovery`] runs the crate's daemon thread and feeds the two layers,
//! at most [`MAX_EVENTS_PER_POLL`] events per call.

use std::net::{IpAddr, SocketAddr, SocketAddrV6};

use mdns_sd::{ServiceDaemon, ServiceEvent, instance_name_unescaped};

use super::{Discovery, DiscoveryEvent, Endpoint, acceptable_announced};

/// `_uscan._tcp`: eSCL, the status port.
pub const USCAN: &str = "_uscan._tcp.local.";

/// The most mDNS events taken in one poll; the rest wait for the next.
pub const MAX_EVENTS_PER_POLL: usize = 64;

/// The most addresses looked at in one announcement.
const MAX_ADDRS: usize = 32;

/// An announced address and its interface index (0: none).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Announced {
    pub ip: IpAddr,
    pub scope: u32,
}

/// One mDNS fact about the eSCL service.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServiceNotice {
    /// A service instance resolved.
    Resolved {
        /// The instance's full name.
        instance: String,
        /// The unescaped instance name (`ES-C320W Scanner`).
        label: String,
        addrs: Vec<Announced>,
        port: u16,
    },
    /// A service instance went away.
    Removed { instance: String },
}

/// The notice for one `mdns-sd` event, if it is one the daemon uses.
#[must_use]
pub fn notice_from_event(event: &ServiceEvent) -> Option<ServiceNotice> {
    match event {
        ServiceEvent::ServiceResolved(resolved) => {
            if !resolved.ty_domain.eq_ignore_ascii_case(USCAN) {
                return None;
            }
            let mut addrs: Vec<Announced> = resolved
                .addresses
                .iter()
                .take(MAX_ADDRS)
                .map(|scoped| match scoped {
                    mdns_sd::ScopedIp::V6(v6) => Announced {
                        ip: IpAddr::V6(*v6.addr()),
                        scope: v6.scope_id().index,
                    },
                    other => Announced {
                        ip: other.to_ip_addr(),
                        scope: 0,
                    },
                })
                .collect();
            addrs.sort();
            Some(ServiceNotice::Resolved {
                instance: resolved.fullname.clone(),
                label: instance_name_unescaped(&resolved.fullname),
                addrs,
                port: resolved.port,
            })
        }
        ServiceEvent::ServiceRemoved(ty_domain, fullname)
            if ty_domain.eq_ignore_ascii_case(USCAN) =>
        {
            Some(ServiceNotice::Removed {
                instance: fullname.clone(),
            })
        }
        _ => None,
    }
}

/// The address to ask: the lowest acceptable IPv4 address, else the lowest
/// IPv6 unique local one, else the lowest IPv6 link-local one (with its
/// interface).
#[must_use]
pub fn choose_addr(addrs: &[Announced], port: u16) -> Option<SocketAddr> {
    let usable = || addrs.iter().filter(|a| acceptable_announced(a.ip, a.scope));
    if let Some(v4) = usable().filter(|a| a.ip.is_ipv4()).min() {
        return Some(SocketAddr::new(v4.ip, port));
    }
    let v6 = |link_local: bool| {
        usable()
            .filter_map(|a| match a.ip {
                IpAddr::V6(v6) if v6.is_unicast_link_local() == link_local => Some((v6, a.scope)),
                _ => None,
            })
            .min()
    };
    if let Some((ip, _)) = v6(false) {
        return Some(SocketAddr::V6(SocketAddrV6::new(ip, port, 0, 0)));
    }
    v6(true).map(|(ip, scope)| SocketAddr::V6(SocketAddrV6::new(ip, port, 0, scope)))
}

/// The status service as last announced.
struct StatusService {
    instance: String,
    addr: SocketAddr,
}

/// From notices to discovery events.
pub struct Browser {
    name_match: String,
    status: Option<StatusService>,
}

impl Browser {
    /// `name_match`: only instances whose name contains this text (case
    /// blind) are the scanner.
    #[must_use]
    pub fn new(name_match: &str) -> Self {
        Self {
            name_match: name_match.to_lowercase(),
            status: None,
        }
    }

    fn matches(&self, label: &str) -> bool {
        label.to_lowercase().contains(&self.name_match)
    }

    /// Take one notice.
    pub fn on_notice(&mut self, notice: ServiceNotice) -> Vec<DiscoveryEvent> {
        match notice {
            ServiceNotice::Resolved {
                instance,
                label,
                addrs,
                port,
            } => {
                if port == 0 || !self.matches(&label) {
                    return Vec::new();
                }
                let Some(addr) = choose_addr(&addrs, port) else {
                    return Vec::new();
                };
                if self
                    .status
                    .as_ref()
                    .is_some_and(|s| s.instance == instance && s.addr == addr)
                {
                    // The same announcement again: nothing changed.
                    return Vec::new();
                }
                self.status = Some(StatusService { instance, addr });
                vec![DiscoveryEvent::Appeared(Endpoint { status: addr })]
            }
            ServiceNotice::Removed { instance } => {
                if self.status.as_ref().is_some_and(|s| s.instance == instance) {
                    self.status = None;
                    vec![DiscoveryEvent::Disappeared]
                } else {
                    Vec::new()
                }
            }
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
        Ok(Self {
            browser: Browser::new(name_match),
            daemon,
            status_rx,
        })
    }
}

impl Discovery for MdnsDiscovery {
    fn poll(&mut self) -> Vec<DiscoveryEvent> {
        let events: Vec<ServiceEvent> = self
            .status_rx
            .try_iter()
            .take(MAX_EVENTS_PER_POLL)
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
