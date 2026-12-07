//! Discovery on canned mDNS data: the pure browser, the translation from the
//! `mdns-sd` crate's events, and the static `scanner_address` source.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV6};

use mdns_sd::{ServiceEvent, ServiceInfo};

use super::mdns::{Announced, Browser, ServiceNotice, USCAN, choose_addr, notice_from_event};
use super::{Discovery, DiscoveryEvent, Endpoint, StaticHost, acceptable_announced};

const USCAN_NAME: &str = "ES-C320W Scanner._uscan._tcp.local.";
const SCANNER_IP: Ipv4Addr = Ipv4Addr::new(192, 168, 1, 220);

fn plain(ip: &str) -> Announced {
    Announced {
        ip: ip.parse().unwrap(),
        scope: 0,
    }
}

fn resolved(label: &str, addrs: &[Announced], port: u16) -> ServiceNotice {
    ServiceNotice::Resolved {
        instance: format!("{label}._uscan._tcp.local."),
        label: label.to_owned(),
        addrs: addrs.to_vec(),
        port,
    }
}

fn uscan(addrs: &[Announced], port: u16) -> ServiceNotice {
    resolved("ES-C320W Scanner", addrs, port)
}

fn appeared(addr: &str) -> DiscoveryEvent {
    DiscoveryEvent::Appeared(Endpoint {
        status: addr.parse().unwrap(),
    })
}

fn v4() -> Announced {
    Announced {
        ip: IpAddr::V4(SCANNER_IP),
        scope: 0,
    }
}

fn browser() -> Browser {
    Browser::new("ES-C320W")
}

fn removed(instance: &str) -> ServiceNotice {
    ServiceNotice::Removed {
        instance: instance.to_owned(),
    }
}

// ---- the browser -------------------------------------------------------------------------------

#[test]
fn the_scanner_appears_when_its_escl_service_resolves() {
    let mut b = browser();
    assert_eq!(
        b.on_notice(uscan(&[v4()], 443)),
        [appeared("192.168.1.220:443")]
    );
}

#[test]
fn an_identical_announcement_is_coalesced_and_a_changed_one_is_announced() {
    let mut b = browser();
    assert_eq!(b.on_notice(uscan(&[v4()], 443)).len(), 1);
    for _ in 0..100 {
        assert!(b.on_notice(uscan(&[v4()], 443)).is_empty());
    }
    assert_eq!(
        b.on_notice(uscan(&[plain("192.168.1.221")], 443)),
        [appeared("192.168.1.221:443")]
    );
    assert_eq!(
        b.on_notice(uscan(&[plain("192.168.1.221")], 8443)),
        [appeared("192.168.1.221:8443")]
    );
}

#[test]
fn only_a_service_whose_name_matches_is_the_scanner_ignoring_case() {
    let mut b = browser();
    assert!(
        b.on_notice(resolved("HP LaserJet 4200", &[v4()], 443))
            .is_empty()
    );
    assert!(
        !b.on_notice(resolved("es-c320w scanner", &[v4()], 443))
            .is_empty()
    );
    let mut other = Browser::new("laserjet");
    assert!(
        !other
            .on_notice(resolved("HP LaserJet 4200", &[v4()], 443))
            .is_empty()
    );
}

#[test]
fn removal_of_the_resolved_instance_is_a_disappearance() {
    let mut b = browser();
    b.on_notice(uscan(&[v4()], 443));
    assert_eq!(
        b.on_notice(removed(USCAN_NAME)),
        [DiscoveryEvent::Disappeared]
    );
    assert_eq!(
        b.on_notice(uscan(&[v4()], 443)),
        [appeared("192.168.1.220:443")]
    );
}

#[test]
fn removals_that_are_not_the_status_service_in_use_change_nothing() {
    let mut b = browser();
    assert!(b.on_notice(removed(USCAN_NAME)).is_empty());
    b.on_notice(uscan(&[v4()], 443));
    assert!(b.on_notice(removed("Other._uscan._tcp.local.")).is_empty());
    assert_eq!(
        b.on_notice(removed(USCAN_NAME)),
        [DiscoveryEvent::Disappeared]
    );
}

#[test]
fn only_private_or_link_local_unicast_addresses_are_accepted() {
    let ok = [
        ("10.1.2.3", 0),
        ("172.16.0.1", 0),
        ("192.168.1.9", 0),
        ("169.254.10.10", 0),
        ("fd12:3456::1", 0),
        ("fe80::1", 4),
    ];
    for (ip, scope) in ok {
        assert!(acceptable_announced(ip.parse().unwrap(), scope), "{ip}");
    }
    let refused = [
        ("127.0.0.1", 0),
        ("0.0.0.0", 0),
        ("224.0.0.251", 0),
        ("255.255.255.255", 0),
        ("8.8.8.8", 0),
        ("100.64.0.1", 0),
        ("::1", 0),
        ("::", 0),
        ("ff02::fb", 0),
        ("2001:db8::5", 0),
        ("::ffff:10.0.0.1", 0),
        // Link-local without its interface cannot be reached.
        ("fe80::1", 0),
    ];
    for (ip, scope) in refused {
        assert!(!acceptable_announced(ip.parse().unwrap(), scope), "{ip}");
    }
}

#[test]
fn ipv4_is_preferred_then_unique_local_then_scoped_link_local() {
    let ll = Announced {
        ip: "fe80::1".parse().unwrap(),
        scope: 7,
    };
    let ula = plain("fd00::9");
    let public = plain("8.8.8.8");
    let loopback = plain("127.0.0.1");
    assert_eq!(
        choose_addr(
            &[ll, ula, public, loopback, plain("192.168.1.221"), v4()],
            443
        ),
        Some("192.168.1.220:443".parse().unwrap())
    );
    assert_eq!(
        choose_addr(&[ll, ula, public], 443),
        Some("[fd00::9]:443".parse().unwrap())
    );
    assert_eq!(
        choose_addr(&[ll, public], 443),
        Some(SocketAddr::V6(SocketAddrV6::new(
            "fe80::1".parse().unwrap(),
            443,
            0,
            7
        ))),
        "the interface is kept"
    );
    assert_eq!(
        choose_addr(&[public, loopback, plain("fe80::2")], 443),
        None
    );
}

#[test]
fn an_announcement_with_no_acceptable_address_changes_nothing() {
    let mut b = browser();
    b.on_notice(uscan(&[v4()], 443));
    // A hostile announcement pointing at a public or loopback address.
    assert!(
        b.on_notice(uscan(&[plain("8.8.8.8"), plain("127.0.0.1")], 443))
            .is_empty()
    );
    assert!(b.on_notice(uscan(&[], 443)).is_empty());
}

#[test]
fn a_service_on_port_zero_is_ignored() {
    let mut b = browser();
    assert!(b.on_notice(uscan(&[v4()], 0)).is_empty());
}

// ---- the translation from the crate's events -----------------------------------------------------

fn info(ty: &str, name: &str, port: u16) -> ServiceInfo {
    ServiceInfo::new(
        ty,
        name,
        "Scanner.local.",
        "192.168.1.220",
        port,
        &[("is", "adf")][..],
    )
    .unwrap()
}

#[test]
fn a_resolved_event_becomes_a_notice_with_the_unescaped_name() {
    let event = ServiceEvent::ServiceResolved(Box::new(
        info(USCAN, "ES-C320W Scanner", 443).as_resolved_service(),
    ));
    assert_eq!(
        notice_from_event(&event),
        Some(ServiceNotice::Resolved {
            instance: USCAN_NAME.to_owned(),
            label: "ES-C320W Scanner".to_owned(),
            addrs: vec![v4()],
            port: 443
        })
    );
}

#[test]
fn a_removed_event_becomes_a_removed_notice_and_the_rest_are_not_notices() {
    assert_eq!(
        notice_from_event(&ServiceEvent::ServiceRemoved(
            USCAN.to_owned(),
            USCAN_NAME.to_owned()
        )),
        Some(removed(USCAN_NAME))
    );
    for event in [
        ServiceEvent::SearchStarted(USCAN.to_owned()),
        ServiceEvent::ServiceFound(USCAN.to_owned(), USCAN_NAME.to_owned()),
        ServiceEvent::SearchStopped(USCAN.to_owned()),
        ServiceEvent::ServiceRemoved(
            "_scanner._tcp.local.".to_owned(),
            "ES-C320W Scanner._scanner._tcp.local.".to_owned(),
        ),
    ] {
        assert_eq!(notice_from_event(&event), None, "{event:?}");
    }
    // The `_scanner` (ESC/I-2) service is not used: its port is not steered
    // by announcements.
    for ty in ["_http._tcp.local.", "_scanner._tcp.local."] {
        let other = ServiceEvent::ServiceResolved(Box::new(
            info(ty, "ES-C320W Scanner", 1866).as_resolved_service(),
        ));
        assert_eq!(notice_from_event(&other), None, "{ty}");
    }
}

#[test]
fn the_whole_chain_from_a_crate_event_to_a_discovery_event() {
    let mut b = browser();
    let events = [
        ServiceEvent::SearchStarted(USCAN.to_owned()),
        ServiceEvent::ServiceResolved(Box::new(
            info(USCAN, "ES-C320W Scanner", 443).as_resolved_service(),
        )),
        ServiceEvent::ServiceResolved(Box::new(
            info(USCAN, "ES-C320W Scanner", 443).as_resolved_service(),
        )),
        ServiceEvent::ServiceRemoved(USCAN.to_owned(), USCAN_NAME.to_owned()),
    ];
    let got: Vec<DiscoveryEvent> = events
        .iter()
        .filter_map(notice_from_event)
        .flat_map(|n| b.on_notice(n))
        .collect();
    assert_eq!(
        got,
        [appeared("192.168.1.220:443"), DiscoveryEvent::Disappeared]
    );
}

// ---- scanner_address --------------------------------------------------------------------------

#[test]
fn a_static_host_appears_once_and_never_disappears() {
    let ep = Endpoint {
        status: "192.168.1.220:443".parse().unwrap(),
    };
    let mut s = StaticHost::new(ep);
    assert_eq!(s.poll(), [DiscoveryEvent::Appeared(ep)]);
    assert!(s.poll().is_empty());
    assert!(s.poll().is_empty());
}
