// SPDX-License-Identifier: GPL-2.0-or-later
//! Exhaustive bidirectional clean-room differential verification against Apple's public
//! `<compression.h>` black-box oracle (`COMPRESSION_LZRAVEN = 0xD05`) on macOS 27+.
//!
//! Tests all three roundtrip directions:
//! 1. macOS `libcompression` encode -> `liblzraven-rs` decode
//! 2. `liblzraven-rs` encode -> macOS `libcompression` decode
//! 3. `liblzraven-rs` encode -> `liblzraven-rs` decode

#![cfg(target_os = "macos")]

use std::path::Path;
use std::process::Command;

use lzraven::{
    decode, decode_pbzm, decode_prefix, decode_with_limit, encode, encode_pbzm_with_options,
    encode_with_options, inspect_stream, list_pbzm_chunks, BcjMode, EncodeOptions,
};

const COMPRESSION_LZRAVEN: i32 = 0xD05;

#[link(name = "compression")]
extern "C" {
    fn compression_encode_buffer(
        dst_buffer: *mut u8,
        dst_size: usize,
        src_buffer: *const u8,
        src_size: usize,
        scratch_buffer: *mut std::ffi::c_void,
        algorithm: i32,
    ) -> usize;

    fn compression_decode_buffer(
        dst_buffer: *mut u8,
        dst_size: usize,
        src_buffer: *const u8,
        src_size: usize,
        scratch_buffer: *mut std::ffi::c_void,
        algorithm: i32,
    ) -> usize;
}

fn oracle_encode(src: &[u8]) -> Vec<u8> {
    let cap = (src.len().saturating_mul(2)).saturating_add(65536);
    let mut dst = vec![0u8; cap];
    let n = unsafe {
        compression_encode_buffer(
            dst.as_mut_ptr(),
            dst.len(),
            src.as_ptr(),
            src.len(),
            std::ptr::null_mut(),
            COMPRESSION_LZRAVEN,
        )
    };
    assert!(
        n > 0 || src.is_empty(),
        "oracle encode failed for len={}",
        src.len()
    );
    dst.truncate(n);
    dst
}

fn oracle_decode(src: &[u8], cap: usize) -> Vec<u8> {
    let mut dst = vec![0u8; cap.max(1)];
    let n = unsafe {
        compression_decode_buffer(
            dst.as_mut_ptr(),
            dst.len(),
            src.as_ptr(),
            src.len(),
            std::ptr::null_mut(),
            COMPRESSION_LZRAVEN,
        )
    };
    dst.truncate(n);
    dst
}

/// Verify all 3 roundtrip directions:
/// (1) Apple encode -> Rust decode
/// (2) Rust encode  -> Apple decode
/// (3) Rust encode  -> Rust decode
fn assert_bidirectional(label: &str, data: &[u8], opts: EncodeOptions) -> (Vec<u8>, Vec<u8>) {
    // 1. Apple -> Rust
    let apple_comp = oracle_encode(data);
    let dec_from_apple = decode(&apple_comp)
        .unwrap_or_else(|e| panic!("[{label}] Apple->Rust decode failed: {e}"));
    assert_eq!(
        dec_from_apple, data,
        "[{label}] Apple->Rust byte mismatch (len={})",
        data.len()
    );

    // 2. Rust -> Apple
    let rust_comp = encode_with_options(data, opts);
    let dec_from_rust_apple = oracle_decode(&rust_comp, data.len().saturating_add(4096));
    assert_eq!(
        dec_from_rust_apple.len(),
        data.len(),
        "[{label}] Rust->Apple decode length mismatch (got {}, exp {}, comp={})",
        dec_from_rust_apple.len(),
        data.len(),
        rust_comp.len()
    );
    assert_eq!(
        dec_from_rust_apple, data,
        "[{label}] Rust->Apple byte mismatch (len={})",
        data.len()
    );

    // 3. Rust -> Rust
    let dec_from_rust_self = decode(&rust_comp)
        .unwrap_or_else(|e| panic!("[{label}] Rust->Rust decode failed: {e}"));
    assert_eq!(
        dec_from_rust_self, data,
        "[{label}] Rust->Rust byte mismatch (len={})",
        data.len()
    );

    // Bonus: prefix decode on both Apple and Rust streams
    if data.len() >= 128 {
        let p_a = decode_prefix(&apple_comp, 100)
            .unwrap_or_else(|e| panic!("[{label}] Apple prefix failed: {e}"));
        assert_eq!(p_a, &data[..100]);
        let p_r = decode_prefix(&rust_comp, 100)
            .unwrap_or_else(|e| panic!("[{label}] Rust prefix failed: {e}"));
        assert_eq!(p_r, &data[..100]);
    }

    (apple_comp, rust_comp)
}

/// Verify Rust encode -> Apple decode AND Rust decode (for custom options like class 5 >8MiB
/// or forced raw+BCJ modes that Apple's encoder itself won't emit).
fn assert_rust_to_apple(label: &str, data: &[u8], opts: EncodeOptions) -> Vec<u8> {
    let rust_comp = encode_with_options(data, opts);
    let apple_dec = oracle_decode(&rust_comp, data.len().saturating_add(4096));
    assert_eq!(
        apple_dec.len(),
        data.len(),
        "[{label}] Rust->Apple length mismatch (got {}, exp {})",
        apple_dec.len(),
        data.len()
    );
    assert_eq!(apple_dec, data, "[{label}] Rust->Apple byte mismatch");
    let rust_dec =
        decode(&rust_comp).unwrap_or_else(|e| panic!("[{label}] Rust->Rust failed: {e}"));
    assert_eq!(rust_dec, data, "[{label}] Rust->Rust byte mismatch");
    rust_comp
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }
}

#[test]
fn stage1_exhaustive_small_sizes_and_boundaries() {
    let mut rng = XorShift64(0x1111_2222_3333_4444);

    // Exhaustive EVERY size 0..=2048 across all 3 directions!
    // Mix compressible, repetitive, and random content across sizes.
    for sz in 0..=2048usize {
        let data: Vec<u8> = match sz % 4 {
            0 => (0..sz).map(|i| b"ABCDABCD1234"[i % 12]).collect(),
            1 => vec![(sz & 0xFF) as u8; sz],
            2 => rng.bytes(sz),
            _ => (0..sz)
                .map(|i| ((i.wrapping_mul(17) ^ (i >> 3)) & 0x0F) as u8)
                .collect(),
        };
        assert_bidirectional(&format!("exhaustive_sz_{sz}"), &data, EncodeOptions::default());
    }
    eprintln!("Stage 1a: Exhaustive sizes 0..=2048 (2,049 inputs x 3 directions) PASSED!");

    // Exact block & quantized-dictionary boundary edges up to 8 MiB!
    let boundary_sizes = [
        65535usize,
        65536,
        65537,
        81919,
        81920,
        81921,
        131071,
        131072,
        131073,
        262143,
        262144,
        262145,
        524287,
        524288,
        524289,
        1_048_576,
        2_097_152,
        4_194_304,
        8_388_608,
    ];
    for &sz in &boundary_sizes {
        let mut data = Vec::with_capacity(sz);
        // Semi-structured periodic + varied blocks so both coded & multi-block paths fire cleanly
        let unit = b"LZRAVEN-BOUNDARY-TEST-PAYLOAD-0123456789abcdef\n";
        while data.len() < sz {
            let rem = sz - data.len();
            let take = rem.min(unit.len());
            data.extend_from_slice(&unit[..take]);
            if data.len() < sz && (data.len() % 4096) < unit.len() {
                let idx = data.len() - 1;
                data[idx] ^= ((data.len() >> 12) & 0xFF) as u8;
            }
        }
        let (ac, rc) = assert_bidirectional(&format!("boundary_{sz}"), &data, EncodeOptions::default());
        if sz >= 1_048_576 {
            eprintln!(
                "  boundary {:>9} B: Apple={:>7} B ({:6.2}x), Rust={:>7} B ({:6.2}x)",
                sz,
                ac.len(),
                sz as f64 / ac.len() as f64,
                rc.len(),
                sz as f64 / rc.len() as f64
            );
        }
    }
}

#[test]
fn stage2_3_4_grammar_stress_all_rungs_reps_and_distance_classes() {
    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABEu64);

    // 1. Every period 1..=64
    for period in 1..=64 {
        let pat: Vec<u8> = (0..period).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let data: Vec<u8> = pat.iter().copied().cycle().take(4096).collect();
        assert_bidirectional(&format!("period_{period}"), &data, EncodeOptions::default());
    }

    // 2. Exhaustive length ladder sweep (s1=0..15, esc10, rung2, esc14, saturation 330/348)
    let mut ladder_buf = Vec::new();
    for len in 1..=360usize {
        let ch = (len as u8).wrapping_mul(19).wrapping_add(3);
        ladder_buf.extend(std::iter::repeat_n(ch, len));
        ladder_buf.push(ch ^ 0x5A);
        ladder_buf.push(ch ^ 0xA5);
    }
    assert_bidirectional("length_ladder_full_1_to_360", &ladder_buf, EncodeOptions::default());

    // 3. Deliberate rep0..rep3 LRU rotation + all 4 lam literal depths (0, 1, 2, 3+)
    let p0 = rng.bytes(32);
    let p1 = rng.bytes(32);
    let p2 = rng.bytes(32);
    let p3 = rng.bytes(32);
    let mut rep_stress = Vec::with_capacity(65536);
    for round in 0..120usize {
        // Rotate through rep0, rep1, rep2, rep3 with 0, 1, 2, 3, 4 mismatched literals between them!
        let pats = [&p0, &p1, &p2, &p3];
        let pat = pats[round % 4];
        rep_stress.extend_from_slice(pat);
        // Short rep (len=1) + 1..5 literals exercising lam=0,1,2,3,4
        rep_stress.push(pat[0]);
        for k in 0..=(round % 5) {
            rep_stress.push(((round * 13 + k * 29) & 0xFF) as u8);
        }
    }
    assert_bidirectional("rep0_to_rep3_and_lam0_to_4", &rep_stress, EncodeOptions::default());

    // 4. Distance classes 0..=4 (up to 4 MiB gap)
    let mut dist_buf = Vec::with_capacity(3 * 1024 * 1024);
    let anchors: Vec<Vec<u8>> = (0..16).map(|_| rng.bytes(64)).collect();
    for (idx, &gap) in [8usize, 64, 300, 1500, 5000, 20000, 80000, 300000, 1_200_000, 2_100_000]
        .iter()
        .enumerate()
    {
        dist_buf.extend_from_slice(&anchors[idx]);
        dist_buf.extend(std::iter::repeat_n((idx as u8).wrapping_mul(7), gap));
        dist_buf.extend_from_slice(&anchors[idx]);
        for mut_i in 0..6 {
            let mut copy = anchors[idx].clone();
            copy[mut_i * 7] ^= 0x11;
            dist_buf.extend_from_slice(&copy);
        }
    }
    assert_bidirectional("distance_classes_0_to_4", &dist_buf, EncodeOptions::default());

    // 5. Distance class 5 (> 16 MiB distance!) emitted by OUR encoder with window=24 MiB -> Apple decoder!
    let far_anchor = rng.bytes(128);
    let mut class5_buf = Vec::with_capacity(18 * 1024 * 1024);
    class5_buf.extend_from_slice(&far_anchor);
    class5_buf.extend(std::iter::repeat_n(0x33u8, 17 * 1024 * 1024));
    class5_buf.extend_from_slice(&far_anchor);
    class5_buf.extend_from_slice(&far_anchor);
    let c5_comp = assert_rust_to_apple(
        "distance_class_5_17MiB",
        &class5_buf,
        EncodeOptions {
            window_size: 20 * 1024 * 1024,
            ..EncodeOptions::default()
        },
    );
    eprintln!(
        "  distance class 5 (17 MiB far repeat): {} B -> {} B (Rust->Apple & Rust->Rust PASS!)",
        class5_buf.len(),
        c5_comp.len()
    );
}

#[test]
fn stage5_multiblock_raw_coded_transitions_and_pbzm() {
    let mut rng = XorShift64(0x5555_6666_7777_8888);

    // coded (512K) -> raw (512K) -> coded (100K)
    let mut m1 = vec![0x42u8; 524_288];
    m1.extend_from_slice(&rng.bytes(524_288));
    m1.extend_from_slice(&vec![0x43u8; 100_000]);
    let (ac1, rc1) = assert_bidirectional("coded_raw_coded", &m1, EncodeOptions::default());
    let ai1 = inspect_stream(&ac1).unwrap();
    let ri1 = inspect_stream(&rc1).unwrap();
    assert_eq!(ai1.blocks.len(), 3);
    assert_eq!(ri1.blocks.len(), 3);
    assert!(!ri1.blocks[0].is_raw() && ri1.blocks[1].is_raw() && !ri1.blocks[2].is_raw());

    // raw (512K) -> coded (512K) -> raw (512K) -> coded (70B)
    let mut m2 = rng.bytes(524_288);
    m2.extend_from_slice(&vec![0xABu8; 524_288]);
    m2.extend_from_slice(&rng.bytes(524_288));
    m2.extend_from_slice(&[0xCDu8; 70]);
    assert_bidirectional("raw_coded_raw_coded", &m2, EncodeOptions::default());

    // Truncated block-0 prefix decode on BOTH Apple and Rust streams
    for (tag, comp) in [("apple", &ac1), ("rust", &rc1)] {
        let info = inspect_stream(comp).unwrap();
        let blk0_end = info.blocks[0].payload_offset + info.blocks[0].payload_size;
        let pref = decode_prefix(&comp[..blk0_end], 65536).unwrap();
        assert_eq!(pref, &m1[..65536], "prefix mismatch on {tag}");
    }

    // pbzm encode -> list -> decode EVERY chunk with BOTH Apple and Rust!
    let pbzm_bytes = encode_pbzm_with_options(&m1, 256 * 1024, EncodeOptions::default());
    let (_hdr, chunks) = list_pbzm_chunks(&pbzm_bytes).unwrap();
    assert_eq!(chunks.len(), 5);
    assert_eq!(decode_pbzm(&pbzm_bytes).unwrap(), m1);
    let mut apple_rebuilt = Vec::new();
    for c in &chunks {
        let payload = &pbzm_bytes[c.payload_offset..c.payload_offset + c.compressed_size as usize];
        if c.is_lzraven {
            let dec = oracle_decode(payload, c.uncompressed_size as usize + 64);
            assert_eq!(dec.len(), c.uncompressed_size as usize);
            apple_rebuilt.extend_from_slice(&dec);
        } else {
            apple_rebuilt.extend_from_slice(payload);
        }
    }
    assert_eq!(apple_rebuilt, m1, "pbzm chunks Rust->Apple parity mismatch");

    // Small-dictionary wraparound: 64 KiB dict on 600 KiB multi-block input
    // with repeating phrases at 32 KiB (in-window) and 100 KiB (beyond-window).
    let mut wrap_buf = Vec::with_capacity(600_000);
    let mut chunk_a = vec![0u8; 4096];
    for (i, b) in chunk_a.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37) ^ (i >> 3)) & 0xFF) as u8;
    }
    while wrap_buf.len() < 600_000 {
        wrap_buf.extend_from_slice(&chunk_a);
        wrap_buf.extend_from_slice(&rng.bytes(28_672));
    }
    wrap_buf.truncate(600_000);
    let wrap_comp = assert_rust_to_apple(
        "small_dict_64k_wraparound",
        &wrap_buf,
        EncodeOptions {
            window_size: 65_536,
            ..EncodeOptions::default()
        },
    );
    let wrap_info = inspect_stream(&wrap_comp).unwrap();
    assert_eq!(wrap_info.quantized_dict_size, 65_536);
    assert!(wrap_info.blocks.len() >= 2);
}

#[test]
fn stage6_all_bcj_modes_and_raw_plus_bcj() {
    let td = std::env::temp_dir().join(format!("lzraven_bcj_bidir_{}", std::process::id()));
    std::fs::create_dir_all(&td).unwrap();
    let c_path = td.join("bcj_synth.c");
    let mut src = String::from("#include <stdint.h>\nvolatile uint64_t g_sink[512];\n");
    for i in 0..512 {
        src.push_str(&format!(
            "__attribute__((noinline)) uint64_t f{i}(uint64_t x) {{ return g_sink[{i}] + x * {}; }}\n",
            i * 7 + 3
        ));
    }
    for g in 0..60 {
        src.push_str(&format!(
            "__attribute__((noinline)) uint64_t grp{g}(uint64_t x) {{\n  uint64_t s = x + {g};\n"
        ));
        for j in 0..128 {
            let idx = (g * 37 + j * 13) % 512;
            src.push_str(&format!("  s = f{idx}(s ^ {});\n", (g * 1000 + j) & 0xFFFF));
        }
        src.push_str("  return s;\n}\n");
    }
    std::fs::write(&c_path, src).unwrap();

    let arm_so = td.join("synth_arm64.dylib");
    let x86_so = td.join("synth_x86_64.dylib");
    assert!(Command::new("clang")
        .args(["-O1", "-target", "arm64-apple-macos14", "-shared"])
        .arg(&c_path)
        .arg("-o")
        .arg(&arm_so)
        .status()
        .unwrap()
        .success());
    assert!(Command::new("clang")
        .args(["-O1", "-target", "x86_64-apple-macos14", "-shared"])
        .arg(&c_path)
        .arg("-o")
        .arg(&x86_so)
        .status()
        .unwrap()
        .success());

    let arm_raw = std::fs::read(&arm_so).unwrap();
    let x86_raw = std::fs::read(&x86_so).unwrap();
    let _ = std::fs::remove_dir_all(&td);

    let trim_zeros = |b: &[u8]| -> Vec<u8> {
        let s = b.iter().position(|&x| x != 0).unwrap_or(0) & !3;
        let e = (b.iter().rposition(|&x| x != 0).map(|i| i + 1).unwrap_or(0) + 3).min(b.len()) & !3;
        b[s..e].to_vec()
    };
    let arm_u = trim_zeros(&arm_raw);
    let x86_u = trim_zeros(&x86_raw);
    let mut arm_big = arm_u.clone();
    while arm_big.len() < 620_000 {
        let c = arm_big.clone();
        arm_big.extend_from_slice(&c);
    }
    arm_big.truncate(620_000);
    let mut x86_big = x86_u.clone();
    while x86_big.len() < 620_000 {
        let c = x86_big.clone();
        x86_big.extend_from_slice(&c);
    }
    x86_big.truncate(620_000);

    // 1. All 4 ARM64 alignment phases (Auto + Forced) single-block & multi-block -> BOTH directions!
    for phase in 0..4u8 {
        let mut shifted = vec![0xAAu8; phase as usize];
        shifted.extend_from_slice(&arm_u);
        let (ac, rc) = assert_bidirectional(
            &format!("arm64_auto_phase{phase}"),
            &shifted,
            EncodeOptions::default(),
        );
        let ai = inspect_stream(&ac).unwrap();
        let ri = inspect_stream(&rc).unwrap();
        assert!(ai.blocks.iter().any(|b| b.has_arm64_bcj() && b.arm64_phase() == phase));
        assert!(ri.blocks.iter().any(|b| b.has_arm64_bcj() && b.arm64_phase() == phase));

        let mut shifted_big = vec![0x55u8; phase as usize];
        shifted_big.extend_from_slice(&arm_big);
        let rc_big = assert_rust_to_apple(
            &format!("arm64_forced_multiblock_phase{phase}"),
            &shifted_big,
            EncodeOptions {
                bcj: BcjMode::ForceArm64(phase),
                ..EncodeOptions::default()
            },
        );
        let ri_big = inspect_stream(&rc_big).unwrap();
        assert!(ri_big.blocks.len() >= 2);
        assert!(ri_big.blocks.iter().all(|b| b.has_arm64_bcj() && b.arm64_phase() == phase));
    }

    // 2. x86-64 BCJ (Auto + Forced multi-block)
    let (ac_x, rc_x) = assert_bidirectional("x86_64_auto", &x86_u, EncodeOptions::default());
    assert!(inspect_stream(&ac_x).unwrap().blocks.iter().any(|b| b.has_x86_bcj()));
    assert!(inspect_stream(&rc_x).unwrap().blocks.iter().any(|b| b.has_x86_bcj()));
    assert_rust_to_apple(
        "x86_64_forced_multiblock",
        &x86_big,
        EncodeOptions {
            bcj: BcjMode::ForceX86,
            ..EncodeOptions::default()
        },
    );

    // 3. Combined ARM64 + x86 (0x006, 0x406, 0x806, 0xC06) on BOTH single-block and multi-block!
    let mut mixed = arm_u.clone();
    mixed.extend_from_slice(&x86_u);
    let (ac_m, _) = assert_bidirectional("mixed_006_auto", &mixed, EncodeOptions::default());
    assert!(inspect_stream(&ac_m).unwrap().blocks.iter().any(|b| b.has_arm64_bcj() && b.has_x86_bcj()));
    for phase in 0..4u8 {
        let mut mixed_big = arm_big[..300_000].to_vec();
        mixed_big.extend_from_slice(&x86_big[..300_000]);
        let rc = assert_rust_to_apple(
            &format!("mixed_forced_0x{:03x}", 0x006u16 | ((phase as u16) << 10)),
            &mixed_big,
            EncodeOptions {
                bcj: BcjMode::ForceBoth(phase),
                ..EncodeOptions::default()
            },
        );
        let ri = inspect_stream(&rc).unwrap();
        assert!(ri.blocks.len() >= 2);
        assert!(ri.blocks.iter().all(|b| b.has_arm64_bcj() && b.has_x86_bcj() && b.arm64_phase() == phase));
    }

    // 4. Raw + BCJ combinations (0x003, 0x403, 0x005, 0x007, 0xC07) -> Rust encode -> Apple decode!
    let mut soup = arm_u[..4096].to_vec();
    soup.extend_from_slice(&x86_u[..4096]);
    for (tag, bcj, exp_flags) in [
        ("raw_arm64_003", BcjMode::ForceArm64(0), 0x003u16),
        ("raw_arm64_403", BcjMode::ForceArm64(1), 0x403u16),
        ("raw_x86_005", BcjMode::ForceX86, 0x005u16),
        ("raw_both_007", BcjMode::ForceBoth(0), 0x007u16),
        ("raw_both_c07", BcjMode::ForceBoth(3), 0xC07u16),
    ] {
        let rc = assert_rust_to_apple(
            tag,
            &soup,
            EncodeOptions {
                bcj,
                force_raw: true,
                ..EncodeOptions::default()
            },
        );
        let ri = inspect_stream(&rc).unwrap();
        assert_eq!(ri.blocks[0].flags, exp_flags);
    }

    // 5. Synthetic x86 E8/E9 boundary torture (overlapping E8, non-matching MSB followed by E8 at +1..+5, end-of-block)
    let mut x86_torture = vec![0x90u8; 2048];
    for i in (0..1900).step_by(17) {
        x86_torture[i] = if (i & 1) == 0 { 0xE8 } else { 0xE9 };
        x86_torture[i + 1] = 0xE8;
        x86_torture[i + 2] = 0x00;
        x86_torture[i + 3] = 0x10;
        x86_torture[i + 4] = [0x00, 0xFF, 0x01, 0xE8, 0x7F][i % 5];
        x86_torture[i + 5] = 0xE9;
        x86_torture[i + 6] = 0xFF;
        x86_torture[i + 7] = 0xFF;
        x86_torture[i + 8] = 0x00;
        x86_torture[i + 9] = 0xFF;
    }
    assert_rust_to_apple(
        "x86_e8_e9_boundary_torture",
        &x86_torture,
        EncodeOptions {
            bcj: BcjMode::ForceX86,
            force_coded: true,
            ..EncodeOptions::default()
        },
    );
}

#[test]
fn stage7_local_real_world_corpus_bidirectional() {
    // Test real open-source local files (our own Rust CLI binary, sources, bootloader sources, JSON, docs)
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let candidate_paths = [
        "/Users/user/liblzraven-rs/target/release/lzraven",
        "/Users/user/liblzraven-rs/target/release/liblzraven.dylib",
        "/Users/user/liblzraven-rs/src/decoder.rs",
        "/Users/user/liblzraven-rs/src/encoder.rs",
        "/Users/user/lzraven-re/docs/FORMAT.md",
        "/Users/user/lzraven-re/results/stage3_dfa.json",
        "/Users/user/scripts/gravity_firmware/beatdrop.py",
    ];
    for p in candidate_paths {
        if let Ok(b) = std::fs::read(p) {
            let name = Path::new(p)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string();
            files.push((name, b));
        }
    }
    // Also grab up to 25 source files from /Users/user/bootloader/src if present
    if let Ok(rd) = std::fs::read_dir("/Users/user/bootloader/src") {
        let mut bl_files: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        bl_files.sort();
        for p in bl_files.into_iter().take(25) {
            if let Ok(b) = std::fs::read(&p) {
                files.push((
                    format!("bootloader/{}", p.file_name().unwrap().to_string_lossy()),
                    b,
                ));
            }
        }
    }

    assert!(!files.is_empty(), "No local corpus files found");
    let mut total_orig = 0usize;
    let mut total_apple = 0usize;
    let mut total_rust = 0usize;
    for (name, data) in &files {
        let (ac, rc) = assert_bidirectional(name, data, EncodeOptions::default());
        total_orig += data.len();
        total_apple += ac.len();
        total_rust += rc.len();
    }
    eprintln!(
        "Stage 7 local corpus ({} files, {} B): Apple={} B ({:.2}x), Rust={} B ({:.2}x)",
        files.len(),
        total_orig,
        total_apple,
        total_orig as f64 / total_apple as f64,
        total_rust,
        total_orig as f64 / total_rust as f64
    );
}

#[test]
fn stage8_high_volume_3000_bidirectional_fuzz_and_corruption() {
    let mut rng = XorShift64(0xCAFE_F00D_1234_5678);

    // 3,000 randomized diverse inputs tested across ALL THREE directions!
    // Covers: tiny, medium, large, binary, low-entropy, Markov, structured records,
    // repeated/mutated matches (matched literals), and synthetic ARM64/x86 instruction soup.
    let mut total_bytes = 0usize;
    for i in 0..3000usize {
        let len = match i % 10 {
            0 => (rng.next() as usize) % 64,
            1 => 64 + (rng.next() as usize) % 128,
            2 | 3 => 128 + (rng.next() as usize) % 1024,
            4..=6 => 512 + (rng.next() as usize) % 4096,
            7 | 8 => 2048 + (rng.next() as usize) % 12288,
            _ => 4096 + (rng.next() as usize) % 24576,
        };
        let alphabet_size = [2usize, 3, 4, 8, 16, 32, 64, 128, 256][i % 9];
        let mut data = Vec::with_capacity(len);
        let mode = i % 6;
        while data.len() < len {
            match mode {
                0 => {
                    // Pure random over alphabet
                    data.push((rng.next() as usize % alphabet_size) as u8);
                }
                1 => {
                    // LZ77 match-heavy with 1-byte mismatches (hits matched literals & rep slots)
                    if (rng.next() & 3) != 0 && data.len() >= 16 {
                        let d = 1 + (rng.next() as usize % data.len().min(4096));
                        let l = (1 + (rng.next() as usize % 80)).min(len - data.len());
                        for _ in 0..l {
                            let b = data[data.len() - d];
                            data.push(b);
                        }
                        if (rng.next() & 1) == 0 && !data.is_empty() {
                            let last = data.len() - 1;
                            data[last] ^= (rng.next() as u8) | 1;
                        }
                    } else {
                        data.push((rng.next() as usize % alphabet_size) as u8);
                    }
                }
                2 => {
                    // Run-length / sparse bursts
                    let b = (rng.next() as usize % alphabet_size) as u8;
                    let run = (1 + (rng.next() as usize % 40)).min(len - data.len());
                    data.extend(std::iter::repeat_n(b, run));
                }
                3 => {
                    // Structured 16-byte records with incrementing counters
                    let rec_id = (data.len() / 16) as u32;
                    let mut rec = [0u8; 16];
                    rec[0..4].copy_from_slice(&rec_id.to_le_bytes());
                    rec[4..8].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
                    for x in &mut rec[8..16] {
                        *x = (rng.next() as usize % alphabet_size) as u8;
                    }
                    let take = (len - data.len()).min(16);
                    data.extend_from_slice(&rec[..take]);
                }
                4 => {
                    // Synthetic ARM64 BL/ADRP instruction soup
                    let w: u32 = match rng.next() & 3 {
                        0 => 0x9400_0000 | ((rng.next() as u32) & 0x0000_FFFF),
                        1 => 0x97FF_0000 | ((rng.next() as u32) & 0x0000_FFFF),
                        2 => 0x9000_0000 | (((rng.next() as u32) & 0x3) << 29) | (((rng.next() as u32) & 0x7FFF) << 5),
                        _ => rng.next() as u32,
                    };
                    let bytes = w.to_le_bytes();
                    let take = (len - data.len()).min(4);
                    data.extend_from_slice(&bytes[..take]);
                }
                _ => {
                    // Synthetic x86 E8/E9 soup
                    if (rng.next() & 3) == 0 && len - data.len() >= 5 {
                        data.push(if (rng.next() & 1) == 0 { 0xE8 } else { 0xE9 });
                        let disp = (rng.next() as i32) % 32768;
                        data.extend_from_slice(&disp.to_le_bytes());
                    } else {
                        data.push(rng.next() as u8);
                    }
                }
            }
        }
        total_bytes += data.len();
        let bcj = match i % 16 {
            0 => BcjMode::ForceArm64((i % 4) as u8),
            1 => BcjMode::ForceX86,
            2 => BcjMode::ForceBoth((i % 4) as u8),
            3 => BcjMode::None,
            _ => BcjMode::Auto,
        };
        assert_bidirectional(
            &format!("fuzz3000_{i}_m{mode}_len{len}"),
            &data,
            EncodeOptions {
                bcj,
                ..EncodeOptions::default()
            },
        );
    }
    eprintln!(
        "Stage 8a: 3,000 randomized bidirectional fuzz inputs ({:.2} MiB x 3 directions) PASSED!",
        total_bytes as f64 / (1024.0 * 1024.0)
    );

    // 1,000 single-bit-flip + truncation differential checks on BOTH Apple-encoded and Rust-encoded streams
    let base_plain: Vec<u8> = (0..16384)
        .map(|i| ((i * 7 + (i >> 5) * 13) % 23) as u8)
        .collect();
    for (src_name, base_comp) in [("apple_stream", oracle_encode(&base_plain)), ("rust_stream", encode(&base_plain))] {
        let mut both_accept = 0usize;
        let mut stricter = 0usize;
        let mut weaker = 0usize;
        for flip in 0..500usize {
            let mut mut_comp = base_comp.clone();
            if flip % 5 == 0 {
                // Random truncation
                let new_len = (rng.next() as usize) % mut_comp.len();
                mut_comp.truncate(new_len);
            } else {
                let byte_idx = (rng.next() as usize) % mut_comp.len();
                let bit_idx = (rng.next() as u8) & 7;
                mut_comp[byte_idx] ^= 1u8 << bit_idx;
            }
            let apple_out = oracle_decode(&mut_comp, 65536);
            let ours_res = decode_with_limit(&mut_comp, 65536);
            match (apple_out.is_empty(), ours_res) {
                (false, Ok(ours)) => {
                    assert_eq!(ours, apple_out, "Divergence on {src_name} corruption #{flip}");
                    both_accept += 1;
                }
                (false, Err(_)) => stricter += 1,
                (true, Ok(_)) => weaker += 1,
                (true, Err(_)) => {}
            }
        }
        assert_eq!(weaker, 0, "liblzraven weaker than Apple on {src_name}!");
        eprintln!(
            "Stage 8b ({src_name}, 500 corruptions): both_accept={both_accept}, stricter={stricter}, weaker={weaker}"
        );
    }
}
