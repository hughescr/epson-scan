use super::*;

// Header layout, from the prototype's `header()`: "IS", type, 0x000c, size
// (bytes 6..10), two zero bytes.
#[test]
fn header_bytes_match_prototype_layout() {
    assert_eq!(
        encode_header(TYPE_PASSTHROUGH, 0x0102_0304),
        [
            0x49, 0x53, 0x20, 0x00, 0x00, 0x0c, 0x01, 0x02, 0x03, 0x04, 0x00, 0x00
        ]
    );
    assert_eq!(
        encode_header(TYPE_UNLOCK, 0),
        [0x49, 0x53, 0x21, 0x01, 0x00, 0x0c, 0, 0, 0, 0, 0, 0]
    );
}

#[test]
fn header_round_trips() {
    for ty in [
        TYPE_PASSTHROUGH,
        TYPE_LOCK,
        TYPE_UNLOCK,
        TYPE_WELCOME,
        TYPE_LOCK_REPLY,
        0,
        0xffff,
    ] {
        for len in [0, 1, 7, 0x1_0000, 0x0102_0304, u32::MAX] {
            let bytes = encode_header(ty, len);
            assert_eq!(
                decode_header(&bytes),
                Ok(FrameHeader {
                    frame_type: ty,
                    payload_len: len
                })
            );
        }
    }
}

#[test]
fn decode_header_ignores_trailing_bytes() {
    let mut v = encode_header(TYPE_LOCK, 7).to_vec();
    v.extend_from_slice(&LOCK_PAYLOAD);
    assert_eq!(decode_header(&v).unwrap().payload_len, 7);
}

#[test]
fn decode_header_rejects_short_and_bad_magic() {
    let good = encode_header(TYPE_LOCK, 7);
    for n in 0..HEADER_LEN {
        assert_eq!(
            decode_header(&good[..n]),
            Err(FrameError::ShortBuffer {
                needed: HEADER_LEN,
                have: n
            })
        );
    }
    let mut bad = good;
    bad[0] = b'X';
    assert_eq!(
        decode_header(&bad),
        Err(FrameError::BadMagic { found: *b"XS" })
    );
    let mut bad = good;
    bad[1] = 0;
    assert_eq!(
        decode_header(&bad),
        Err(FrameError::BadMagic { found: *b"I\0" })
    );
}

#[test]
fn constants_match_prototype() {
    assert_eq!(TYPE_PASSTHROUGH, 0x2000);
    assert_eq!(TYPE_LOCK, 0x2100);
    assert_eq!(TYPE_UNLOCK, 0x2101);
    assert_eq!(TYPE_WELCOME, 0x8000);
    assert_eq!(TYPE_LOCK_REPLY, 0xa100);
    assert_eq!(LOCK_PAYLOAD, [0x01, 0xa0, 0x04, 0x00, 0x00, 0x01, 0x2c]);
    assert_eq!(FS_X, [0x1c, b'X']);
    assert_eq!(ACK, 6);
    assert_eq!(HEADER_LEN_FIELD, 12);
}

#[test]
fn passthrough_header_bytes_and_round_trip() {
    assert_eq!(encode_passthrough_header(2, 1), [0, 0, 0, 2, 0, 0, 0, 1]);
    assert_eq!(
        encode_passthrough_header(0, 0x0102_0304),
        [0, 0, 0, 0, 1, 2, 3, 4]
    );
    for (p, r) in [(0, 0), (12, 64), (u32::MAX, u32::MAX)] {
        assert_eq!(
            decode_passthrough_header(&encode_passthrough_header(p, r)),
            Ok(PassthroughHeader {
                payload_len: p,
                reply_len: r
            })
        );
    }
    assert_eq!(
        decode_passthrough_header(&[0; 7]),
        Err(FrameError::ShortBuffer { needed: 8, have: 7 })
    );
}

#[test]
fn passthrough_frame_for_fs_x() {
    // Prototype: passthru(Buffer.from([0x1c, 0x58]), 1)
    let f = encode_passthrough_frame(&FS_X, 1).unwrap();
    let mut want = encode_header(TYPE_PASSTHROUGH, 10).to_vec();
    want.extend_from_slice(&[0, 0, 0, 2, 0, 0, 0, 1, 0x1c, 0x58]);
    assert_eq!(f, want);
}

// The next three tests spell the whole frame out by hand from the layout in
// DESIGN.md (`IS`, type, `00 0c`, 4-byte size at bytes 6..10, two zero
// bytes), without the production header encoder.

#[test]
fn passthrough_frame_literal_bytes() {
    // `FS X`, 1 reply byte expected: frame payload = 8-byte data header + 2.
    assert_eq!(
        encode_passthrough_frame(&FS_X, 1).unwrap(),
        [
            0x49, 0x53, 0x20, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, // frame
            0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, // data header
            0x1c, 0x58, // FS X
        ]
    );
    // `STATx0000000`, 64 reply bytes expected: payload size 8 + 12 = 20.
    assert_eq!(
        encode_passthrough_frame(b"STATx0000000", 64).unwrap(),
        [
            0x49, 0x53, 0x20, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, // frame
            0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x40, // data header
            b'S', b'T', b'A', b'T', b'x', b'0', b'0', b'0', b'0', b'0', b'0', b'0',
        ]
    );
}

#[test]
fn lock_frame_literal_bytes() {
    assert_eq!(
        encode_lock_frame(),
        [
            0x49, 0x53, 0x21, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, // frame
            0x01, 0xa0, 0x04, 0x00, 0x00, 0x01, 0x2c, // payload
        ]
    );
}

#[test]
fn unlock_frame_literal_bytes() {
    assert_eq!(
        encode_unlock_frame(),
        [
            0x49, 0x53, 0x21, 0x01, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
        ]
    );
}

#[test]
fn passthrough_frame_empty_payload_read_request() {
    // Prototype `readExactly`: empty payload, expected reply length N.
    assert_eq!(
        encode_passthrough_frame(&[], 0x130).unwrap(),
        [
            0x49, 0x53, 0x20, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, // frame
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x30, // data header
        ]
    );
}

#[test]
fn passthrough_frame_decodes_back() {
    let f = encode_passthrough_frame(b"STATx0000000", 64).unwrap();
    let Decoded::Frame(fr) = decode_frame(&f).unwrap() else {
        panic!("incomplete")
    };
    assert_eq!(fr.frame_type, TYPE_PASSTHROUGH);
    assert_eq!(fr.consumed, f.len());
    let dh = decode_passthrough_header(fr.payload).unwrap();
    assert_eq!(dh.payload_len, 12);
    assert_eq!(dh.reply_len, 64);
    assert_eq!(&fr.payload[PASSTHROUGH_HEADER_LEN..], b"STATx0000000");
}

#[test]
fn lock_and_unlock_frames() {
    let l = encode_lock_frame();
    assert_eq!(&l[..HEADER_LEN], &encode_header(TYPE_LOCK, 7));
    assert_eq!(&l[HEADER_LEN..], &LOCK_PAYLOAD);
    assert_eq!(encode_unlock_frame(), encode_header(TYPE_UNLOCK, 0));
}

fn frame_bytes(ty: u16, payload: &[u8]) -> Vec<u8> {
    let mut v = encode_header(ty, u32::try_from(payload.len()).unwrap()).to_vec();
    v.extend_from_slice(payload);
    v
}

#[test]
fn decode_complete_frame_and_zero_length_frame() {
    let b = frame_bytes(TYPE_LOCK_REPLY, &[ACK]);
    assert_eq!(
        decode_frame(&b),
        Ok(Decoded::Frame(Frame {
            frame_type: TYPE_LOCK_REPLY,
            payload: &[ACK],
            consumed: 13
        }))
    );
    let b = frame_bytes(TYPE_WELCOME, &[]);
    assert_eq!(
        decode_frame(&b),
        Ok(Decoded::Frame(Frame {
            frame_type: TYPE_WELCOME,
            payload: &[],
            consumed: 12
        }))
    );
}

#[test]
fn decode_leaves_trailing_bytes_to_caller() {
    let mut b = frame_bytes(TYPE_LOCK_REPLY, &[ACK]);
    b.extend_from_slice(b"junk");
    let Ok(Decoded::Frame(f)) = decode_frame(&b) else {
        panic!()
    };
    assert_eq!(f.consumed, 13);
}

#[test]
fn decode_ignores_header_length_field_like_the_prototype() {
    // The prototype never looks at bytes 4..6; neither do we.
    let mut b = frame_bytes(TYPE_LOCK_REPLY, &[ACK]);
    b[4] = 0x00;
    b[5] = 0x10;
    assert!(matches!(decode_frame(&b), Ok(Decoded::Frame(_))));
}

#[test]
fn decode_every_split_point_of_two_frames() {
    let f1 = frame_bytes(TYPE_PASSTHROUGH, b"0123456789");
    let f2 = frame_bytes(TYPE_WELCOME, b"abc");
    let mut all = f1.clone();
    all.extend_from_slice(&f2);

    for k in 0..=all.len() {
        let head = &all[..k];
        match decode_frame(head).unwrap() {
            Decoded::NeedMore(n) => {
                assert!(n > 0, "split {k}: NeedMore(0)");
                if k < HEADER_LEN {
                    assert_eq!(n, HEADER_LEN - k, "split {k}");
                } else {
                    assert_eq!(n, f1.len() - k, "split {k}");
                }
                assert!(k < f1.len(), "split {k}: asked for more of a full frame");
            }
            Decoded::Frame(f) => {
                assert!(k >= f1.len(), "split {k}: frame before it is complete");
                assert_eq!(f.consumed, f1.len());
                assert_eq!(f.frame_type, TYPE_PASSTHROUGH);
                assert_eq!(f.payload, b"0123456789");
                // The remainder decodes as the second frame, or asks for the rest.
                match decode_frame(&head[f.consumed..]).unwrap() {
                    Decoded::NeedMore(n) => {
                        let have = k - f1.len();
                        assert!(n > 0);
                        if have < HEADER_LEN {
                            assert_eq!(n, HEADER_LEN - have);
                        } else {
                            assert_eq!(n, f2.len() - have);
                        }
                    }
                    Decoded::Frame(g) => {
                        assert_eq!(k, all.len());
                        assert_eq!(g.frame_type, TYPE_WELCOME);
                        assert_eq!(g.payload, b"abc");
                    }
                }
            }
        }
    }
}

#[test]
fn growing_buffer_loop_collects_both_frames() {
    let f1 = frame_bytes(TYPE_PASSTHROUGH, b"0123456789");
    let f2 = frame_bytes(TYPE_WELCOME, b"abc");
    let mut all = f1;
    all.extend_from_slice(&f2);
    for chunk in 1..=all.len() {
        let mut rx: Vec<u8> = Vec::new();
        let mut got: Vec<(u16, Vec<u8>)> = Vec::new();
        for piece in all.chunks(chunk) {
            rx.extend_from_slice(piece);
            while let Decoded::Frame(f) = decode_frame(&rx).unwrap() {
                got.push((f.frame_type, f.payload.to_vec()));
                let n = f.consumed;
                rx.drain(..n);
            }
        }
        assert!(rx.is_empty(), "chunk {chunk}");
        assert_eq!(
            got,
            vec![
                (TYPE_PASSTHROUGH, b"0123456789".to_vec()),
                (TYPE_WELCOME, b"abc".to_vec())
            ],
            "chunk {chunk}"
        );
    }
}

#[test]
fn need_more_tells_exactly_how_much_completes_the_frame() {
    let b = frame_bytes(TYPE_PASSTHROUGH, &[7; 100]);
    let Ok(Decoded::NeedMore(n)) = decode_frame(&b[..30]) else {
        panic!()
    };
    assert_eq!(n, b.len() - 30);
    assert!(matches!(decode_frame(&b[..30 + n]), Ok(Decoded::Frame(_))));
}

#[test]
fn bad_magic_is_reported_as_soon_as_seen() {
    assert_eq!(
        decode_frame(b"X"),
        Err(FrameError::BadMagic { found: [b'X', 0] })
    );
    assert_eq!(
        decode_frame(b"IX"),
        Err(FrameError::BadMagic { found: *b"IX" })
    );
    assert!(matches!(decode_frame(b"I"), Ok(Decoded::NeedMore(11))));
    assert!(matches!(decode_frame(b""), Ok(Decoded::NeedMore(12))));
    let mut b = frame_bytes(TYPE_WELCOME, &[]);
    b.extend_from_slice(b"HTTP/1.1 200 OK\r\n");
    let Ok(Decoded::Frame(f)) = decode_frame(&b) else {
        panic!()
    };
    assert!(matches!(
        decode_frame(&b[f.consumed..]),
        Err(FrameError::BadMagic { .. })
    ));
}

#[test]
fn budget_is_16_mib() {
    assert_eq!(MAX_PAYLOAD_LEN, 16_777_216);
}

#[test]
fn decode_accepts_a_declared_size_exactly_at_the_budget() {
    // Only the 12-byte header is present: nothing large is allocated.
    let h = encode_header(TYPE_PASSTHROUGH, u32::try_from(MAX_PAYLOAD_LEN).unwrap());
    assert_eq!(decode_frame(&h), Ok(Decoded::NeedMore(MAX_PAYLOAD_LEN)));
}

#[test]
fn decode_rejects_a_declared_size_one_byte_over_the_budget() {
    let over = u32::try_from(MAX_PAYLOAD_LEN).unwrap() + 1;
    let h = encode_header(TYPE_PASSTHROUGH, over);
    assert_eq!(
        decode_frame(&h),
        Err(FrameError::PayloadTooLarge {
            len: MAX_PAYLOAD_LEN + 1
        })
    );
}

#[test]
fn decode_rejects_huge_declared_sizes_without_panicking() {
    for len in [0x0200_0000, 0x7fff_ffff, 0x8000_0000, u32::MAX] {
        let h = encode_header(TYPE_PASSTHROUGH, len);
        assert!(
            matches!(decode_frame(&h), Err(FrameError::PayloadTooLarge { .. })),
            "{len:#x}"
        );
    }
}

#[test]
fn decode_rejects_oversize_even_when_payload_bytes_follow() {
    let mut h = encode_header(TYPE_PASSTHROUGH, u32::MAX).to_vec();
    h.extend_from_slice(&[0; 64]);
    assert!(matches!(
        decode_frame(&h),
        Err(FrameError::PayloadTooLarge { .. })
    ));
}

#[test]
fn encode_passthrough_accepts_a_frame_payload_exactly_at_the_budget() {
    let payload = vec![0u8; MAX_PAYLOAD_LEN - PASSTHROUGH_HEADER_LEN];
    let f = encode_passthrough_frame(&payload, 0).unwrap();
    assert_eq!(f.len(), HEADER_LEN + MAX_PAYLOAD_LEN);
    assert_eq!(
        decode_header(&f).unwrap().payload_len,
        u32::try_from(MAX_PAYLOAD_LEN).unwrap()
    );
}

#[test]
fn encode_passthrough_rejects_one_byte_over_the_budget() {
    // Zeroed pages are not touched: the encoder must refuse before copying.
    let payload = vec![0u8; MAX_PAYLOAD_LEN - PASSTHROUGH_HEADER_LEN + 1];
    assert_eq!(
        encode_passthrough_frame(&payload, 0),
        Err(FrameError::PayloadTooLarge {
            len: MAX_PAYLOAD_LEN + 1
        })
    );
}

#[test]
fn error_display_and_error_trait() {
    fn is_error<E: std::error::Error>(_: &E) {}
    let e = FrameError::BadMagic { found: *b"XY" };
    is_error(&e);
    assert_ne!(e.to_string(), "");
}

#[test]
fn payload_too_large_display_describes_the_budget() {
    let s = FrameError::PayloadTooLarge { len: 20_000_000 }.to_string();
    assert!(s.contains("20000000"), "{s}");
    assert!(s.contains("16777216"), "{s}");
    assert!(!s.contains("32-bit"), "{s}");
}
