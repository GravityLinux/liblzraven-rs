// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room differential verification against Apple's public `<compression.h>`
//! black-box oracle (`COMPRESSION_LZRAVEN = 0xD05`) on macOS 27+.

#![cfg(target_os = "macos")]

use std::process::Command;

use lzraven::{decode, decode_prefix, decode_with_limit, inspect_stream};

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
    assert!(n > 0 || src.is_empty(), "oracle encode failed for len={}", src.len());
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

fn assert_roundtrip(label: &str, data: &[u8]) -> Vec<u8> {
    let comp = oracle_encode(data);
    let dec = decode(&comp).unwrap_or_else(|e| panic!("[{label}] decode failed: {e}"));
    assert_eq!(dec.len(), data.len(), "[{label}] length mismatch");
    assert_eq!(dec, data, "[{label}] byte mismatch");
    // Also verify prefix decoding when len >= 128
    if data.len() >= 128 {
        let p = decode_prefix(&comp, 100).unwrap_or_else(|e| panic!("[{label}] prefix failed: {e}"));
        assert_eq!(p, &data[..100], "[{label}] prefix mismatch");
    }
    comp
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
fn stage1_sizes_and_raw_blocks() {
    let mut rng = XorShift64(0x1111_2222_3333_4444);
    for &sz in &[0, 1, 2, 15, 16, 31, 32, 33, 62, 63, 64, 65, 66, 100, 127, 128, 129, 255, 256, 1024] {
        assert_roundtrip(&format!("zeros_{sz}"), &vec![0u8; sz]);
        assert_roundtrip(&format!("A_{sz}"), &vec![b'A'; sz]);
        assert_roundtrip(&format!("rand_{sz}"), &rng.bytes(sz));
    }
}

#[test]
fn stage2_3_4_patterns_ladders_distances_and_reps() {
    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABEu64);

    // Every period 1..=64
    for period in 1..=64 {
        let pat: Vec<u8> = (0..period).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let data: Vec<u8> = pat.iter().copied().cycle().take(4096).collect();
        assert_roundtrip(&format!("period_{period}"), &data);
    }

    // Long runs exercising length ladder s1=0..15, esc10, rung2, esc14, saturation 330/348
    let mut ladder_buf = Vec::new();
    for len in [1, 2, 3, 10, 11, 12, 17, 18, 19, 27, 28, 43, 44, 91, 92, 140, 200, 329, 330, 331, 332, 347, 348, 349, 500, 1000] {
        let ch = (len as u8).wrapping_mul(19).wrapping_add(3);
        ladder_buf.extend(std::iter::repeat_n(ch, len));
        ladder_buf.push(ch ^ 0x5A);
    }
    assert_roundtrip("length_ladder_sweep", &ladder_buf);

    // Deliberate repeat-slot rotation and fresh matches across classes 0..4
    let mut dist_buf = Vec::with_capacity(2 * 1024 * 1024);
    let anchors: Vec<Vec<u8>> = (0..16).map(|_| rng.bytes(64)).collect();
    for (idx, dist_gap) in [8usize, 64, 300, 1500, 5000, 20000, 80000, 300000, 1_200_000]
        .iter()
        .enumerate()
    {
        dist_buf.extend_from_slice(&anchors[idx]);
        dist_buf.extend(std::iter::repeat_n((idx as u8).wrapping_mul(7), *dist_gap));
        dist_buf.extend_from_slice(&anchors[idx]);
        // Repeat with slight mutations to force matched literals + rep0..3!
        for mut_i in 0..8 {
            let mut copy = anchors[idx].clone();
            copy[mut_i * 7] ^= 0x11;
            dist_buf.extend_from_slice(&copy);
        }
    }
    assert_roundtrip("distance_classes_0_to_4_and_reps", &dist_buf);
}

#[test]
fn stage5_multiblock_and_mixed_raw_coded() {
    let mut rng = XorShift64(0x5555_6666_7777_8888);

    // coded (512K) -> raw (512K) -> coded (100K)
    let mut m1 = vec![0x42u8; 524_288];
    m1.extend_from_slice(&rng.bytes(524_288));
    m1.extend_from_slice(&vec![0x43u8; 100_000]);
    let c1 = assert_roundtrip("coded_raw_coded", &m1);
    let info1 = inspect_stream(&c1).unwrap();
    assert_eq!(info1.blocks.len(), 3);
    assert!(!info1.blocks[0].is_raw());
    assert!(info1.blocks[1].is_raw());
    assert!(!info1.blocks[2].is_raw());

    // raw (512K) -> coded (512K) -> raw (512K) -> coded (70B)
    let mut m2 = rng.bytes(524_288);
    m2.extend_from_slice(&vec![0xABu8; 524_288]);
    m2.extend_from_slice(&rng.bytes(524_288));
    m2.extend_from_slice(&[0xCDu8; 70]);
    assert_roundtrip("raw_coded_raw_coded", &m2);

    // Verify prefix decode on truncated multi-block stream (only block 0 downloaded!)
    let blk0_end = info1.blocks[0].payload_offset + info1.blocks[0].payload_size;
    let trunc_blk0 = &c1[..blk0_end];
    let pref = decode_prefix(trunc_blk0, 65536).unwrap();
    assert_eq!(pref, &m1[..65536]);
}

#[test]
fn stage6_arm64_and_x86_bcj_filters() {
    // Compile our own synthetic C program into linked ARM64 and x86-64 dylibs (zero Apple binaries!)
    let td = std::env::temp_dir().join(format!("lzraven_bcj_test_{}", std::process::id()));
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
    let mut arm = trim_zeros(&arm_raw);
    let mut x86 = trim_zeros(&x86_raw);
    while arm.len() < 600_000 {
        let copy = arm.clone();
        arm.extend_from_slice(&copy);
    }
    while x86.len() < 600_000 {
        let copy = x86.clone();
        x86.extend_from_slice(&copy);
    }
    arm.truncate(600_000);
    x86.truncate(600_000);

    // Verify all 4 ARM64 alignment phases on the unique compiled dylib AND across >512 KiB multi-block!
    let arm_unique = trim_zeros(&arm_raw);
    let x86_unique = trim_zeros(&x86_raw);
    for phase in 0..4usize {
        let mut shifted_u = vec![0xAAu8; phase];
        shifted_u.extend_from_slice(&arm_unique);
        let comp_u = assert_roundtrip(&format!("arm64_unique_phase{phase}"), &shifted_u);
        let info_u = inspect_stream(&comp_u).unwrap();
        assert!(
            info_u.blocks.iter().any(|b| b.has_arm64_bcj() && b.arm64_phase() == phase as u8),
            "expected ARM64 BCJ phase {phase}, got {:?}",
            info_u.blocks
        );

        let mut shifted = vec![0xAAu8; phase];
        shifted.extend_from_slice(&arm);
        let _ = assert_roundtrip(&format!("arm64_multiblock_phase{phase}"), &shifted);
    }

    // x86-64 BCJ (unique + multi-block)
    let comp_x86_u = assert_roundtrip("x86_64_unique", &x86_unique);
    let info_x86_u = inspect_stream(&comp_x86_u).unwrap();
    assert!(info_x86_u.blocks.iter().any(|b| b.has_x86_bcj()));
    let _ = assert_roundtrip("x86_64_multiblock", &x86);

    // Mixed ARM64 + x86-64 in one block (flags=0x006)
    let mut mixed = arm_unique.clone();
    mixed.extend_from_slice(&x86_unique);
    let comp_mix = assert_roundtrip("mixed_arm64_x86_006", &mixed);
    let info_mix = inspect_stream(&comp_mix).unwrap();
    assert!(info_mix.blocks.iter().any(|b| b.has_arm64_bcj() && b.has_x86_bcj()));
}

#[test]
fn stage7_randomized_differential_fuzz_and_bitflips() {
    let mut rng = XorShift64(0xCAFE_F00D_1234_5678);

    // 400 randomized heterogeneous payloads (low entropy, Markov, structured, mixed, binary)
    for i in 0..400usize {
        let len = match i % 5 {
            0 => (rng.next() as usize) % 256,
            1 => 64 + (rng.next() as usize) % 4096,
            2 => 4096 + (rng.next() as usize) % 32768,
            3 => 1024 + (rng.next() as usize) % 16384,
            _ => 64 + (rng.next() as usize) % 8192,
        };
        let alphabet_size = [2usize, 4, 8, 16, 32, 64, 256][i % 7];
        let mut data = Vec::with_capacity(len);
        let mut pos = 0;
        while pos < len {
            if (rng.next() & 7) == 0 && pos >= 16 {
                // Inject deliberate back-reference with occasional 1-byte mismatch (triggers matched literals!)
                let d = 1 + (rng.next() as usize % pos.min(4096));
                let l = (1 + (rng.next() as usize % 64)).min(len - pos);
                for _ in 0..l {
                    let b = data[data.len() - d];
                    data.push(b);
                }
                if (rng.next() & 3) == 0 && !data.is_empty() {
                    let last = data.len() - 1;
                    data[last] ^= 0x0F;
                }
                pos += l;
            } else {
                data.push((rng.next() as usize % alphabet_size) as u8);
                pos += 1;
            }
        }
        assert_roundtrip(&format!("fuzz_{i}_len{len}"), &data);
    }

    // Single-bit flip differential check: whenever BOTH Apple and liblzraven accept a mutated
    // stream, their decoded bytes MUST be 100% identical (and liblzraven is allowed to be
    // stricter via the st[i]>>32 == 1 tail invariant, never weaker!).
    let base_plain: Vec<u8> = (0..16384)
        .map(|i| ((i * 7 + (i >> 5) * 13) % 23) as u8)
        .collect();
    let base_comp = oracle_encode(&base_plain);
    let mut both_accept = 0usize;
    let mut stricter = 0usize;
    let mut weaker = 0usize;
    for flip in 0..300usize {
        let mut mut_comp = base_comp.clone();
        let byte_idx = (rng.next() as usize) % mut_comp.len();
        let bit_idx = (rng.next() as u8) & 7;
        mut_comp[byte_idx] ^= 1u8 << bit_idx;

        let apple_out = oracle_decode(&mut_comp, 65536);
        let ours_res = decode_with_limit(&mut_comp, 65536);
        match (apple_out.is_empty(), ours_res) {
            (false, Ok(ours)) => {
                assert_eq!(ours, apple_out, "Divergence on accepted bit-flip #{flip}");
                both_accept += 1;
            }
            (false, Err(_)) => {
                stricter += 1;
            }
            (true, Ok(_)) => {
                weaker += 1;
            }
            (true, Err(_)) => {}
        }
    }
    assert_eq!(weaker, 0, "liblzraven accepted a mutated stream that Apple rejected!");
    eprintln!(
        "Bit-flip differential (300 flips): both_accept={both_accept}, stricter={stricter}, weaker={weaker}"
    );
}
