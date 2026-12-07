//! Discovery on canned mDNS data: the pure browser, the translation from the
//! `mdns-sd` crate's events, and the static `--host` source.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use mdns_sd::{ServiceEvent, ServiceInfo};

use super::mdns::{Browser, Kind, SCANNER, ServiceNotice, USCAN, notice_from_event};
use super::{Discovery, DiscoveryEvent, Endpoint, StaticHost};

const USCAN_NAME: &str = "ES-C320W Scanner._uscan._tcp.local.";
const SCANNER_NAME: &str = "ES-C320W Scanner._scanner._tcp.local.";
const SCANNER_IP: Ipv4Addr = Ipv4Addr::new(192, 168, 1, 220);

fn resolved(kind: Kind, label: &str, addrs: &[IpAddr], port: u16) -> ServiceNotice {
    let suffix = match kind {
        Kind::Uscan => "_uscan._tcp.local.",
        Kind::Scanner => "_scanner._tcp.local.",
    };
    ServiceNotice::Resolved {
        kind,
        instance: format!("{label}.{suffix}"),
        label: label.to_owned(),
        addrs: addrs.to_vec(),
        port,
    }
}

fn uscan(addrs: &[IpAddr], port: u16) -> ServiceNotice {
    resolved(Kind::Uscan, "ES-C320W Scanner", addrs, port)
}

fn endpoint(host: &str, escl: u16, esci2: u16) -> DiscoveryEvent {
    DiscoveryEvent::Appeared(Endpoint {
        host: host.to_owned(),
        escl_port: escl,
        esci2_port: esci2,
    })
}

fn v4() -> IpAddr {
    IpAddr::V4(SCANNER_IP)
}

fn browser() -> Browser {
    Browser::new("ES-C320W")
}

// ---- the browser -------------------------------------------------------------------------------

#[test]
fn the_scanner_appears_when_its_escl_service_resolves() {
    let mut b = browser();
    assert_eq!(
        b.on_notice(uscan(&[v4()], 443)),
        [endpoint("192.168.1.220", 443, 1865)]
    );
}

#[test]
fn the_esci2_port_is_taken_from_the_scanner_service_when_it_is_announced() {
    let mut b = browser();
    // The ESC/I-2 service resolves first: nothing to do yet (no status port).
    assert!(
        b.on_notice(resolved(Kind::Scanner, "ES-C320W Scanner", &[v4()], 1866))
            .is_empty()
    );
    assert_eq!(
        b.on_notice(uscan(&[v4()], 443)),
        [endpoint("192.168.1.220", 443, 1866)]
    );
    // It changes later: the endpoint is announced again with the new port.
    assert_eq!(
        b.on_notice(resolved(Kind::Scanner, "ES-C320W Scanner", &[v4()], 1865)),
        [endpoint("192.168.1.220", 443, 1865)]
    );
}

#[test]
fn a_scanner_service_with_no_escl_service_is_not_an_appearance() {
    let mut b = browser();
    assert!(
        b.on_notice(resolved(Kind::Scanner, "ES-C320W Scanner", &[v4()], 1865))
            .is_empty()
    );
}

#[test]
fn a_re_announcement_is_announced_again_so_the_feeder_is_read_again() {
    let mut b = browser();
    let first = b.on_notice(uscan(&[v4()], 443));
    assert_eq!(b.on_notice(uscan(&[v4()], 443)), first);
}

#[test]
fn only_a_service_whose_name_matches_is_the_scanner_ignoring_case() {
    let mut b = browser();
    assert!(
        b.on_notice(resolved(Kind::Uscan, "HP LaserJet 4200", &[v4()], 443))
            .is_empty()
    );
    assert!(
        !b.on_notice(resolved(Kind::Uscan, "es-c320w scanner", &[v4()], 443))
            .is_empty()
    );
    // The match text is the owner's: another scanner's name works too.
    let mut other = Browser::new("laserjet");
    assert!(
        !other
            .on_notice(resolved(Kind::Uscan, "HP LaserJet 4200", &[v4()], 443))
            .is_empty()
    );
}

#[test]
fn removal_of_the_resolved_instance_is_a_disappearance() {
    let mut b = browser();
    b.on_notice(uscan(&[v4()], 443));
    assert_eq!(
        b.on_notice(ServiceNotice::Removed {
            kind: Kind::Uscan,
            instance: USCAN_NAME.to_owned()
        }),
        [DiscoveryEvent::Disappeared]
    );
    // And it can come back.
    assert_eq!(
        b.on_notice(uscan(&[v4()], 443)),
        [endpoint("192.168.1.220", 443, 1865)]
    );
}

#[test]
fn removals_that_are_not_the_status_service_in_use_change_nothing() {
    let mut b = browser();
    // Before anything resolved.
    assert!(
        b.on_notice(ServiceNotice::Removed {
            kind: Kind::Uscan,
            instance: USCAN_NAME.to_owned()
        })
        .is_empty()
    );
    b.on_notice(uscan(&[v4()], 443));
    // The other service going away, or another instance.
    assert!(
        b.on_notice(ServiceNotice::Removed {
            kind: Kind::Scanner,
            instance: SCANNER_NAME.to_owned()
        })
        .is_empty()
    );
    assert!(
        b.on_notice(ServiceNotice::Removed {
            kind: Kind::Uscan,
            instance: "Other._uscan._tcp.local.".to_owned()
        })
        .is_empty()
    );
    // Still there: the real removal still works.
    assert_eq!(
        b.on_notice(ServiceNotice::Removed {
            kind: Kind::Uscan,
            instance: USCAN_NAME.to_owned()
        }),
        [DiscoveryEvent::Disappeared]
    );
}

#[test]
fn an_ipv4_address_is_preferred_and_the_lowest_is_chosen() {
    let mut b = browser();
    let link_local: IpAddr = Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1).into();
    let high: IpAddr = Ipv4Addr::new(192, 168, 1, 221).into();
    assert_eq!(
        b.on_notice(uscan(&[link_local, high, v4()], 443)),
        [endpoint("192.168.1.220", 443, 1865)]
    );
}

#[test]
fn a_global_ipv6_address_is_used_in_brackets_and_a_link_local_one_never() {
    let mut b = browser();
    let global: IpAddr = "2001:db8::5".parse().unwrap();
    let link_local: IpAddr = "fe80::1".parse().unwrap();
    assert_eq!(
        b.on_notice(uscan(&[link_local, global], 443)),
        [endpoint("[2001:db8::5]", 443, 1865)]
    );
    // Only a link-local address (it needs a zone to connect): not usable.
    let mut c = browser();
    assert!(c.on_notice(uscan(&[link_local], 443)).is_empty());
    let mut d = browser();
    assert!(d.on_notice(uscan(&[], 443)).is_empty());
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
            kind: Kind::Uscan,
            instance: USCAN_NAME.to_owned(),
            label: "ES-C320W Scanner".to_owned(),
            addrs: vec![v4()],
            port: 443
        })
    );
    let event = ServiceEvent::ServiceResolved(Box::new(
        info(SCANNER, "ES-C320W Scanner", 1865).as_resolved_service(),
    ));
    let Some(ServiceNotice::Resolved { kind, port, .. }) = notice_from_event(&event) else {
        panic!("not a notice");
    };
    assert_eq!((kind, port), (Kind::Scanner, 1865));
}

#[test]
fn a_removed_event_becomes_a_removed_notice_and_the_rest_are_not_notices() {
    assert_eq!(
        notice_from_event(&ServiceEvent::ServiceRemoved(
            USCAN.to_owned(),
            USCAN_NAME.to_owned()
        )),
        Some(ServiceNotice::Removed {
            kind: Kind::Uscan,
            instance: USCAN_NAME.to_owned()
        })
    );
    for event in [
        ServiceEvent::SearchStarted(USCAN.to_owned()),
        ServiceEvent::ServiceFound(USCAN.to_owned(), USCAN_NAME.to_owned()),
        ServiceEvent::SearchStopped(USCAN.to_owned()),
        ServiceEvent::ServiceRemoved(
            "_http._tcp.local.".to_owned(),
            "x._http._tcp.local.".to_owned(),
        ),
    ] {
        assert_eq!(notice_from_event(&event), None, "{event:?}");
    }
    let other = ServiceEvent::ServiceResolved(Box::new(
        info("_http._tcp.local.", "ES-C320W Web", 80).as_resolved_service(),
    ));
    assert_eq!(notice_from_event(&other), None);
}

#[test]
fn the_whole_chain_from_a_crate_event_to_a_discovery_event() {
    let mut b = browser();
    let events = [
        ServiceEvent::SearchStarted(USCAN.to_owned()),
        ServiceEvent::ServiceResolved(Box::new(
            info(SCANNER, "ES-C320W Scanner", 1865).as_resolved_service(),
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
        [
            endpoint("192.168.1.220", 443, 1865),
            DiscoveryEvent::Disappeared
        ]
    );
}

// ---- --host --------------------------------------------------------------------------------------

#[test]
fn a_static_host_appears_once_and_never_disappears() {
    let ep = Endpoint {
        host: "192.168.1.220".to_owned(),
        escl_port: 443,
        esci2_port: 1865,
    };
    let mut s = StaticHost::new(ep.clone());
    assert_eq!(s.poll(), [DiscoveryEvent::Appeared(ep)]);
    assert!(s.poll().is_empty());
    assert!(s.poll().is_empty());
}
