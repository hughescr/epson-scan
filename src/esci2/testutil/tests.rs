//! The scan-script builders, checked against the codec and the real session.
#![allow(clippy::assert_is_empty, clippy::items_after_statements)]

use std::io;

use super::{
    Fake, PEN, PST, ScanScript, Step, assert_released, fin_steps, img_reply, scan_prefix, sent,
    stat_paper_empty,
};
use crate::esci2::frame::{Decoded, TYPE_PASSTHROUGH_REPLY, decode_frame};
use crate::esci2::session::{ScanLimits, ScanSink, Session};
use crate::esci2::token::{
    ImageFormat, ImgEvent, PageEnd, PageStart, ParaParams, Side, parse_img_reply,
};

/// The reply frames of `steps` in wire order, as (type, payload).
fn frames(steps: &[Step]) -> Vec<(u16, Vec<u8>)> {
    let mut out = Vec::new();
    for step in steps {
        let Step::Reply(bytes) = step else { continue };
        let mut at = 0;
        while at < bytes.len() {
            match decode_frame(&bytes[at..]).expect("a well-formed frame") {
                Decoded::Frame(f) => {
                    out.push((f.frame_type, f.payload.to_vec()));
                    at += f.consumed;
                }
                Decoded::NeedMore(n) => panic!("truncated frame, {n} more bytes needed"),
            }
        }
    }
    out
}

#[test]
fn an_img_reply_is_a_64_byte_img_head_declaring_exactly_its_data() {
    let steps = img_reply(b"#typIMGA#pstd850d010d155", &[b"AAAA", b"bb"]);
    let all = frames(&steps);
    // The head frame, then one frame per chunk.
    assert_eq!(all.len(), 3);
    assert!(all.iter().all(|(t, _)| *t == TYPE_PASSTHROUGH_REPLY));
    assert_eq!(all[0].1.len(), 64);
    let head = parse_img_reply(&all[0].1).expect("an IMG reply");
    assert_eq!(head.data_len, 6);
    let events: Vec<ImgEvent> = head.events().map(Result::unwrap).collect();
    assert_eq!(
        events,
        [
            ImgEvent::Side(Side::A),
            ImgEvent::PageStart(PageStart {
                width: 850,
                padding: 10,
                height_estimate: 155
            })
        ]
    );
    assert_eq!(all[1].1, b"AAAA");
    assert_eq!(all[2].1, b"bb");
}

#[test]
fn an_img_reply_without_data_has_one_frame_and_no_data_step() {
    let steps = img_reply(b"#lftd000", &[]);
    assert_eq!(steps.len(), 1);
    let all = frames(&steps);
    let head = parse_img_reply(&all[0].1).unwrap();
    assert_eq!(head.data_len, 0);
    let events: Vec<ImgEvent> = head.events().map(Result::unwrap).collect();
    assert_eq!(events, [ImgEvent::SheetsLeft(0)]);
}

#[test]
fn the_page_tokens_are_the_ones_the_session_tests_use() {
    assert_eq!(PST, b"#pstd850d010d155");
    assert_eq!(PEN, b"#pend850d155");
}

/// The `IMG ` replies of a script (each as its parsed events and data length).
fn img_events(steps: &[Step]) -> Vec<(Vec<ImgEvent>, u32)> {
    frames(steps)
        .iter()
        .filter_map(|(_, payload)| {
            let reply = parse_img_reply(payload).ok()?;
            let events = reply.events().map(Result::unwrap).collect();
            Some((events, reply.data_len))
        })
        .collect()
}

#[test]
fn a_duplex_sheet_script_has_the_events_of_two_pages_and_no_sheets_left_on_its_last_reply() {
    let steps = ScanScript::new().sheet(b"FRONT", b"BACK", 3).steps();
    let replies = img_events(&steps);
    // Front: pst + FRO, NT, pen. Back: pst + BAC, K, pen.
    assert_eq!(replies.len(), 6);
    let page_start = PageStart {
        width: 850,
        padding: 10,
        height_estimate: 155,
    };
    let page_end = PageEnd {
        width: 850,
        height: 155,
    };
    assert_eq!(
        replies[0],
        (
            vec![ImgEvent::Side(Side::A), ImgEvent::PageStart(page_start)],
            3
        )
    );
    assert_eq!(replies[1], (vec![ImgEvent::Side(Side::A)], 2));
    assert_eq!(
        replies[2],
        (
            vec![ImgEvent::Side(Side::A), ImgEvent::PageEnd(page_end)],
            0
        )
    );
    assert_eq!(
        replies[3],
        (
            vec![ImgEvent::Side(Side::B), ImgEvent::PageStart(page_start)],
            3
        )
    );
    assert_eq!(replies[4], (vec![ImgEvent::Side(Side::B)], 1));
    assert_eq!(
        replies[5],
        (
            vec![
                ImgEvent::Side(Side::B),
                ImgEvent::PageEnd(page_end),
                ImgEvent::SheetsLeft(0)
            ],
            0
        )
    );
    // Only the last reply says no sheets are left.
    let lft = replies
        .iter()
        .filter(|(events, _)| events.contains(&ImgEvent::SheetsLeft(0)))
        .count();
    assert_eq!(lft, 1);
}

#[test]
fn raw_adds_neither_lft_nor_fin() {
    let raw = ScanScript::new().sheet(b"F", b"B", 10).raw();
    let replies = img_events(&raw);
    assert!(
        replies
            .iter()
            .all(|(e, _)| !e.contains(&ImgEvent::SheetsLeft(0)))
    );
    let finished = ScanScript::new().sheet(b"F", b"B", 10).steps();
    assert_eq!(finished.len(), raw.len() + fin_steps().len());
}

#[test]
fn an_empty_page_has_a_start_reply_with_no_data() {
    let replies = img_events(&ScanScript::new().side(Side::A, b"", 10).raw());
    assert_eq!(replies.len(), 2);
    assert_eq!(replies[0].1, 0);
}

#[test]
fn a_script_drives_the_real_session_and_the_sink_gets_the_bytes_back() {
    #[derive(Default)]
    struct Collect {
        pages: Vec<(Side, Vec<u8>)>,
        ended: usize,
    }
    impl ScanSink for Collect {
        fn side_started(&mut self, side: Side, _page: PageStart) -> io::Result<()> {
            self.pages.push((side, Vec::new()));
            Ok(())
        }
        fn data(&mut self, _side: Side, chunk: &[u8]) -> io::Result<()> {
            self.pages.last_mut().unwrap().1.extend_from_slice(chunk);
            Ok(())
        }
        fn side_ended(&mut self, _side: Side, _page: PageEnd) -> io::Result<()> {
            self.ended += 1;
            Ok(())
        }
    }
    let script = ScanScript::new()
        .sheet(b"front-1", b"back-1", 4)
        .sheet(b"front-2", b"back-2", 100)
        .steps();
    let (fake, handle) = Fake::new(script);
    let mut session = Session::open(fake).unwrap();
    let mut sink = Collect::default();
    let para = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    let summary = session
        .scan(&para, ScanLimits::default(), &mut sink, || {})
        .expect("the scripted scan runs");
    session.close().unwrap();
    assert_eq!(
        summary.completed,
        [Side::A, Side::B, Side::A, Side::B],
        "{sink_pages:?}",
        sink_pages = sink.pages
    );
    assert_eq!(
        sink.pages,
        [
            (Side::A, b"front-1".to_vec()),
            (Side::B, b"back-1".to_vec()),
            (Side::A, b"front-2".to_vec()),
            (Side::B, b"back-2".to_vec()),
        ]
    );
    assert_eq!(sink.ended, 4);
    assert_released(&handle);
    assert_eq!(handle.steps_left(), 0);
}

#[test]
fn the_scan_prefix_and_the_empty_feeder_script_have_the_documented_wire_shape() {
    // Opening, a clean STAT, PARA and TRDT accepted: the session scans a
    // sheetless job (the job ends at once with no sheets left).
    let script = ScanScript::new().reply(b"#lftd000", &[]).steps();
    assert_eq!(script.len(), scan_prefix().len() + 1 + fin_steps().len());
    let (fake, handle) = Fake::new(script);
    let mut session = Session::open(fake).unwrap();
    struct Nothing;
    impl ScanSink for Nothing {
        fn side_started(&mut self, _: Side, _: PageStart) -> io::Result<()> {
            Ok(())
        }
        fn data(&mut self, _: Side, _: &[u8]) -> io::Result<()> {
            Ok(())
        }
        fn side_ended(&mut self, _: Side, _: PageEnd) -> io::Result<()> {
            Ok(())
        }
    }
    let para = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    let summary = session
        .scan(&para, ScanLimits::default(), &mut Nothing, || {})
        .unwrap();
    assert!(summary.completed.is_empty());
    session.close().unwrap();
    let all = sent(&handle);
    assert_eq!(all[..3], ["LOCK", "FS X", "STAT"]);
    assert_released(&handle);

    // The empty feeder as the real scanner reports it.
    let script = [super::open_steps(), stat_paper_empty(), fin_steps()].concat();
    let (fake, handle) = Fake::new(script);
    let mut session = Session::open(fake).unwrap();
    let errors = session.stat().unwrap();
    assert_eq!(errors.len(), 1);
    assert!(errors[0].is_paper_empty());
    session.close().unwrap();
    assert_eq!(sent(&handle).len(), 6, "{:?}", sent(&handle));
    assert_released(&handle);
}
