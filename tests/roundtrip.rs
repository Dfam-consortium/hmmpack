//! Reference models and blobs. The `.hmmz` files were written by hmmpack 0.1.0; every
//! later build must decode them to exactly the same text.

const CASES: [(&str, &[u8], &[u8]); 4] = [
    ("dfam_human", include_bytes!("data/dfam_human.hmm"), include_bytes!("data/dfam_human.hmmz")),
    ("dfam_danio", include_bytes!("data/dfam_danio.hmm"), include_bytes!("data/dfam_danio.hmmz")),
    ("pfam_structured", include_bytes!("data/pfam_structured.hmm"), include_bytes!("data/pfam_structured.hmmz")),
    ("pfam_plain", include_bytes!("data/pfam_plain.hmm"), include_bytes!("data/pfam_plain.hmmz")),
];

#[test]
fn reference_blobs_decode_exactly() {
    for (name, text, blob) in CASES {
        assert_eq!(hmmpack::decode(blob).unwrap(), text, "{name}");
    }
}

#[test]
fn encode_round_trips_and_is_stable() {
    for (name, text, blob) in CASES {
        let (enc, info) = hmmpack::encode_with_info(text).unwrap();
        assert_eq!(hmmpack::decode(&enc).unwrap(), text, "{name}");
        // Encoder output may legitimately change between versions (the decoder defines the
        // format), but an unintended change should be noticed.
        if blob[0] != 0 {
            assert_eq!(info.kind, hmmpack::Kind::Structured, "{name}");
            assert_eq!(enc, blob, "{name}: structured blob changed");
        } else {
            assert_eq!(info.kind, hmmpack::Kind::PlainSmaller, "{name}");
        }
    }
}

#[test]
fn structured_blobs_are_much_smaller_than_text() {
    for (name, text, blob) in CASES.iter().filter(|c| c.0.starts_with("dfam")) {
        assert!(blob.len() * 5 < text.len(), "{name}");
    }
}

#[test]
fn unusual_models_fall_back_to_plain() {
    // A value with four decimals cannot be coded structurally but must still round-trip.
    let text = String::from_utf8(CASES[0].1.to_vec()).unwrap().replacen("1.38629", "1.3863", 1);
    let (blob, info) = hmmpack::encode_with_info(text.as_bytes()).unwrap();
    assert_eq!(info.kind, hmmpack::Kind::Fallback);
    assert_eq!(hmmpack::decode(&blob).unwrap(), text.as_bytes());
}

#[test]
fn damaged_blobs_never_panic() {
    assert!(hmmpack::decode(&[]).is_err());
    assert!(hmmpack::decode(&[1, 2, 3]).is_err());
    for (_, _, blob) in CASES {
        for cut in (0..blob.len()).step_by(blob.len() / 97 + 1) {
            let _ = hmmpack::decode(&blob[..cut]);
        }
        let mut seed = 0x2545f4914f6cdd1du64;
        for _ in 0..300 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mut b = blob.to_vec();
            let i = 1 + (seed as usize >> 8) % (b.len() - 1);
            b[i] ^= 1 << (seed & 7);
            let _ = hmmpack::decode(&b);
        }
    }
}

#[test]
fn damaged_numbers_are_detected() {
    // Flipping bits in the numeric streams must give an error or the original text,
    // never different numbers.
    let (_, text, blob) = CASES[1];
    let fields = |t: &[u8]| hmmpack::hmmio::tokens(t).map(<[u8]>::to_vec).collect::<Vec<_>>();
    let numbers = |t: &[u8]| {
        let start = t.windows(5).position(|w| w == b"\nHMM ").unwrap();
        fields(&t[start..])
    };
    let want = numbers(text);
    let (mut errors, mut same) = (0, 0);
    for i in (blob.len() / 2..blob.len() - 8).step_by(7) {
        let mut b = blob.to_vec();
        b[i] ^= 0x10;
        match hmmpack::decode(&b) {
            Err(_) => errors += 1,
            Ok(t) => {
                assert_eq!(numbers(&t), want, "byte {i}");
                same += 1;
            }
        }
    }
    assert!(errors > 0, "errors {errors}, unchanged {same}");
}

#[test]
fn damaged_blobs_never_decode_to_different_text() {
    // The CRC covers the whole decoded text, header and annotation included: a damaged
    // blob gives an error or the original text, never anything else.
    for (name, text, blob) in CASES.iter().filter(|c| c.2[0] != 0) {
        let mut errors = 0;
        for i in 1..blob.len() {
            for bit in [0x01u8, 0x80] {
                let mut b = blob.to_vec();
                b[i] ^= bit;
                match hmmpack::decode(&b) {
                    Err(_) => errors += 1,
                    Ok(t) => assert_eq!(&t[..], &text[..], "{name}: byte {i} bit {bit:#x}"),
                }
            }
        }
        assert!(errors > 0, "{name}");
    }
}
