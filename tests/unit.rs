// SPDX-License-Identifier: GPL-2.0-or-later
//! Unit and adversarial/malformed-input resilience tests for `liblzraven`.

use std::io::Cursor;

use lzraven::{
    bcj::{apply_forward_bcj, apply_inverse_bcj},
    decode, decode_into, decode_pbzm, decode_pbzm_chunk, decode_pbzm_chunk_prefix,
    decode_with_limit, encode, encode_pbzm_with_options, encode_with_options, inspect_stream,
    is_lzraven_stream, list_pbzm_chunks, quantized_dict_size, select_dict_index, BcjMode,
    EncodeOptions, Error, PbzmReader, LZRAVEN_MAGIC, PBZM_MAGIC,
};

fn raw_stream(blocks: &[(u16, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&LZRAVEN_MAGIC.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for &(flags, payload) in blocks {
        let hdr = ((payload.len() as u32) << 12) | (flags as u32 & 0xFFF);
        out.extend_from_slice(&hdr.to_le_bytes());
        out.extend_from_slice(payload);
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

#[test]
fn test_quantized_dict_size() {
    assert_eq!(quantized_dict_size(0), 65536);
    assert_eq!(quantized_dict_size(1), 81920);
    assert_eq!(quantized_dict_size(2), 98304);
    assert_eq!(quantized_dict_size(3), 114688);
    assert_eq!(quantized_dict_size(4), 131072);
    assert_eq!(quantized_dict_size(12), 524288);
    assert_eq!(quantized_dict_size(28), 8 * 1024 * 1024);
    assert_eq!(quantized_dict_size(63), 7u64 << 29);
}

#[test]
fn test_empty_and_raw_streams() {
    let empty = raw_stream(&[]);
    assert!(is_lzraven_stream(&empty));
    assert_eq!(decode(&empty).unwrap(), b"");

    let msg = b"Hello, clean-room LZRAVEN raw block!";
    let s = raw_stream(&[(0x001, msg)]);
    let info = inspect_stream(&s).unwrap();
    assert_eq!(info.blocks.len(), 1);
    assert!(info.blocks[0].is_raw());
    assert_eq!(decode(&s).unwrap(), msg);

    let mut buf = vec![0u8; msg.len()];
    let n = decode_into(&s, &mut buf).unwrap();
    assert_eq!(n, msg.len());
    assert_eq!(&buf[..n], msg);

    assert!(matches!(
        decode_with_limit(&s, msg.len() - 1),
        Err(Error::OutputLimitExceeded { .. })
    ));
}

#[test]
fn test_header_and_framing_rejections() {
    // Truncated stream
    assert!(matches!(decode(&[]), Err(Error::TruncatedStream)));
    assert!(matches!(decode(&[0x2B, 0x00, 0xCA, 0xEC]), Err(Error::TruncatedStream)));

    // Bad magic
    let mut bad = raw_stream(&[]);
    bad[0] ^= 1;
    assert!(matches!(decode(&bad), Err(Error::InvalidMagic(_))));

    // Non-zero reserved param bits (all 26 bits)
    for bit in 0..26u32 {
        let mut s = raw_stream(&[]);
        let p = 1u32 << bit;
        s[4..8].copy_from_slice(&p.to_le_bytes());
        assert!(matches!(decode(&s), Err(Error::InvalidHeaderParams(_))));
    }

    // All 64 dict indices in bits [31:26] accepted
    for idx in 0..64u32 {
        let mut s = raw_stream(&[(0x001, b"ok")]);
        let p = idx << 26;
        s[4..8].copy_from_slice(&p.to_le_bytes());
        assert_eq!(decode(&s).unwrap(), b"ok");
    }

    // Missing terminator
    let mut no_term = raw_stream(&[(0x001, b"abc")]);
    no_term.truncate(no_term.len() - 4);
    assert!(matches!(decode(&no_term), Err(Error::MissingTerminator)));

    // Truncated block payload
    let mut trunc_blk = raw_stream(&[(0x001, b"abcdef")]);
    trunc_blk.truncate(trunc_blk.len() - 6);
    assert!(matches!(decode(&trunc_blk), Err(Error::TruncatedBlock { .. })));

    // Invalid coded block payload length (not multiple of 4)
    let bad_pl = raw_stream(&[(0x000, &[1, 2, 3, 4, 5])]);
    assert!(matches!(decode(&bad_pl), Err(Error::InvalidRansPayload { .. })));
}

#[test]
fn test_pbzm_container_and_reader() {
    let chunk0_plain = b"first raw chunk payload";
    let chunk1_plain = b"second chunk wrapped in lzraven raw block";
    let chunk1_lzr = raw_stream(&[(0x001, chunk1_plain)]);

    let mut container = Vec::new();
    container.extend_from_slice(&PBZM_MAGIC);
    container.extend_from_slice(&(8 * 1024 * 1024u64).to_be_bytes());
    // Chunk 0: stored raw (comp == unc)
    container.extend_from_slice(&(chunk0_plain.len() as u64).to_be_bytes());
    container.extend_from_slice(&(chunk0_plain.len() as u64).to_be_bytes());
    container.extend_from_slice(chunk0_plain);
    // Chunk 1: LZRAVEN-framed
    container.extend_from_slice(&(chunk1_plain.len() as u64).to_be_bytes());
    container.extend_from_slice(&(chunk1_lzr.len() as u64).to_be_bytes());
    container.extend_from_slice(&chunk1_lzr);

    let (hdr, entries) = list_pbzm_chunks(&container).unwrap();
    assert_eq!(hdr.chunk_size, 8 * 1024 * 1024);
    assert_eq!(entries.len(), 2);
    assert!(!entries[0].is_lzraven);
    assert!(entries[1].is_lzraven);

    let mut expected = Vec::new();
    expected.extend_from_slice(chunk0_plain);
    expected.extend_from_slice(chunk1_plain);
    assert_eq!(decode_pbzm(&container).unwrap(), expected);

    // Streaming PbzmReader
    let mut reader = PbzmReader::new(Cursor::new(&container)).unwrap();
    assert_eq!(reader.header().chunk_size, 8 * 1024 * 1024);
    assert_eq!(reader.next_chunk().unwrap().as_deref(), Some(chunk0_plain.as_slice()));
    assert_eq!(reader.next_chunk().unwrap().as_deref(), Some(chunk1_plain.as_slice()));
    assert_eq!(reader.next_chunk().unwrap(), None);

    // Prefix decode & size mismatch
    assert_eq!(decode_pbzm_chunk_prefix(&chunk1_lzr, 12).unwrap(), &chunk1_plain[..12]);
    assert!(matches!(
        decode_pbzm_chunk(&chunk1_lzr, Some(chunk1_plain.len() + 5)),
        Err(Error::PbzmSizeMismatch { .. })
    ));

    // Bad pbzm magic
    let mut bad_pbzm = container.clone();
    bad_pbzm[3] = b'x';
    assert!(matches!(decode_pbzm(&bad_pbzm), Err(Error::InvalidPbzmMagic(_))));
}

#[test]
fn test_adversarial_random_inputs_never_panic() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for case in 0..2000 {
        let len = (next_u64() as usize) % 256;
        let mut buf = Vec::with_capacity(len + 16);
        if case % 2 == 0 {
            // Valid stream header + random coded block framing
            buf.extend_from_slice(&LZRAVEN_MAGIC.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            let psize = (len & !3).max(4);
            let flags = (next_u64() as u32) & 0xFFE; // coded block with random BCJ flags
            buf.extend_from_slice(&(((psize as u32) << 12) | flags).to_le_bytes());
            for _ in 0..psize {
                buf.push(next_u64() as u8);
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
        } else {
            for _ in 0..len {
                buf.push(next_u64() as u8);
            }
        }
        // Must return Ok or Err cleanly — NEVER panic!
        let _ = decode_with_limit(&buf, 1024 * 1024);
    }
}

#[test]
fn test_c_ffi_exports() {
    let msg = b"FFI roundtrip test payload";
    let stream = raw_stream(&[(0x001, msg)]);
    let mut dst = vec![0u8; 128];
    let n = unsafe {
        lzraven::ffi::lzraven_decode(dst.as_mut_ptr(), dst.len(), stream.as_ptr(), stream.len())
    };
    assert_eq!(n, msg.len());
    assert_eq!(&dst[..n], msg);

    let np = unsafe {
        lzraven::ffi::lzraven_decode_prefix(dst.as_mut_ptr(), 10, stream.as_ptr(), stream.len())
    };
    assert_eq!(np, 10);
    assert_eq!(&dst[..10], &msg[..10]);

    let nc = unsafe {
        lzraven::ffi::lzraven_decode_pbzm_chunk(
            dst.as_mut_ptr(),
            dst.len(),
            stream.as_ptr(),
            stream.len(),
            msg.len(),
        )
    };
    assert_eq!(nc, msg.len());
    assert_eq!(&dst[..nc], msg);

    // C FFI encode -> decode roundtrip
    let big_msg = b"FFI encode-decode roundtrip test payload! ".repeat(20);
    let mut comp_buf = vec![0u8; big_msg.len() * 2 + 1024];
    let enc_n = unsafe {
        lzraven::ffi::lzraven_encode(
            comp_buf.as_mut_ptr(),
            comp_buf.len(),
            big_msg.as_ptr(),
            big_msg.len(),
        )
    };
    assert!(enc_n > 0 && enc_n < big_msg.len());
    let mut dec_buf = vec![0u8; big_msg.len() + 64];
    let dec_n = unsafe {
        lzraven::ffi::lzraven_decode(
            dec_buf.as_mut_ptr(),
            dec_buf.len(),
            comp_buf.as_ptr(),
            enc_n,
        )
    };
    assert_eq!(dec_n, big_msg.len());
    assert_eq!(&dec_buf[..dec_n], big_msg.as_slice());
}

#[test]
fn test_bcj_forward_inverse_bijectivity() {
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u8 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u8
    };

    // Random + dense E8/E9/BL/ADRP buffers across all flags and non-zero block offsets!
    for &flags in &[0x002u16, 0x402, 0x802, 0xC02, 0x004, 0x006, 0x406, 0x806, 0xC06] {
        for &len in &[63usize, 64, 65, 67, 128, 4096, 8197] {
            let mut orig = vec![0u8; 4096 + len];
            for (i, b) in orig.iter_mut().enumerate() {
                *b = match i % 7 {
                    0 => 0xE8,
                    1 => 0xE9,
                    2 => 0x00,
                    3 => 0xFF,
                    4 => 0x94,
                    5 => 0x90,
                    _ => next_u8(),
                };
            }
            let mut buf = orig.clone();
            apply_forward_bcj(&mut buf, 4096, len, flags);
            apply_inverse_bcj(&mut buf, 4096, len, flags);
            assert_eq!(buf, orig, "BCJ bijectivity failed flags=0x{flags:03x} len={len}");
        }
    }
}

#[test]
fn test_encoder_and_pbzm_self_roundtrip() {
    assert_eq!(select_dict_index(0), 0);
    assert_eq!(select_dict_index(65536), 0);
    assert_eq!(select_dict_index(65537), 1);
    assert_eq!(select_dict_index(8 * 1024 * 1024), 28);

    // Self roundtrip on empty, tiny, compressible, raw+BCJ, forced-coded, and pbzm multi-chunk
    for data in [
        vec![],
        vec![0x42],
        b"A".repeat(64),
        b"Hello LZRAVEN encoder! ".repeat(500),
    ] {
        let comp = encode(&data);
        assert_eq!(decode(&comp).unwrap(), data);
    }

    // Multi-chunk pbzm with small 4 KiB chunks (mix of compressible and incompressible chunks)
    let mut mixed = b"Repeated structured record 0123456789\n".repeat(200);
    let mut s = 0xCAFE_BABEu64;
    for _ in 0..5000 {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        mixed.push(s as u8);
    }
    mixed.extend_from_slice(&b"Another compressible chunk! ".repeat(200));

    let pbzm = encode_pbzm_with_options(&mixed, 4096, EncodeOptions::default());
    let (_hdr, chunks) = list_pbzm_chunks(&pbzm).unwrap();
    assert!(chunks.len() >= 3);
    assert!(chunks.iter().any(|c| c.is_lzraven));
    assert!(chunks.iter().any(|c| !c.is_lzraven));
    assert_eq!(decode_pbzm(&pbzm).unwrap(), mixed);

    // Forced raw+BCJ and forced coded+BCJ self-roundtrip
    let sample = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".repeat(20);
    for bcj in [BcjMode::None, BcjMode::ForceArm64(2), BcjMode::ForceX86, BcjMode::ForceBoth(3)] {
        let c_coded = encode_with_options(
            &sample,
            EncodeOptions { bcj, force_coded: true, ..EncodeOptions::default() },
        );
        assert_eq!(decode(&c_coded).unwrap(), sample);
        let c_raw = encode_with_options(
            &sample,
            EncodeOptions { bcj, force_raw: true, ..EncodeOptions::default() },
        );
        assert_eq!(decode(&c_raw).unwrap(), sample);
    }

    // Presets: fast(), default(), best()
    let preset_data = b"The quick brown fox jumps over the lazy dog. 0123456789\n".repeat(400);
    for opts in [EncodeOptions::fast(), EncodeOptions::default(), EncodeOptions::best()] {
        let comp = encode_with_options(&preset_data, opts);
        assert_eq!(decode(&comp).unwrap(), preset_data);
    }
}
