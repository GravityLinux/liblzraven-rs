// SPDX-License-Identifier: GPL-2.0-or-later
//! Inverse executable (BCJ) filters for ARM64 and x86 code blocks.
//!
//! Independently derived and bit-exact verified against macOS's public `<compression.h>`
//! (`COMPRESSION_LZRAVEN`, `0xD05`).
//!
//! Key invariants:
//! - Blocks shorter than 64 bytes are never filtered, regardless of flags.
//! - Filter offsets are stream-global (`block_start + off`), not block-relative.
//! - Filters run in a post-stream pass over all decoded blocks so cross-block LZ77
//!   matches and matched literals observe the pre-inverse-BCJ bytes.
//! - When both flag bit 1 (ARM64) and bit 2 (x86) are set (`flags & 6 == 6`),
//!   the inverse x86 filter runs first, followed by the inverse ARM64 filter.

/// Minimum block length for BCJ filtering.
pub const BCJ_MIN_BLOCK_LEN: usize = 64;

/// Block flag bit indicating ARM64 BCJ filter.
pub const FLAG_BCJ_ARM64: u16 = 0x002;
/// Block flag bit indicating x86 BCJ filter.
pub const FLAG_BCJ_X86: u16 = 0x004;

/// Apply inverse BCJ filter(s) indicated by `flags` to `buf[block_start..block_start + block_len]`.
pub fn apply_inverse_bcj(buf: &mut [u8], block_start: usize, block_len: usize, flags: u16) {
    if block_len < BCJ_MIN_BLOCK_LEN {
        return;
    }
    if (flags & FLAG_BCJ_X86) != 0 {
        inverse_bcj_x86(buf, block_start, block_len);
    }
    if (flags & FLAG_BCJ_ARM64) != 0 {
        let phase = ((flags >> 10) & 3) as usize;
        inverse_bcj_arm64(buf, block_start, block_len, phase);
    }
}

/// Apply forward BCJ filter(s) indicated by `flags` to `buf[block_start..block_start + block_len]`.
///
/// Exact inverse of [`apply_inverse_bcj`]: when both ARM64 and x86 flags are set,
/// forward ARM64 runs first, then forward x86 (reverse of decoder's x86-then-ARM64 order).
pub fn apply_forward_bcj(buf: &mut [u8], block_start: usize, block_len: usize, flags: u16) {
    if block_len < BCJ_MIN_BLOCK_LEN {
        return;
    }
    if (flags & FLAG_BCJ_ARM64) != 0 {
        let phase = ((flags >> 10) & 3) as usize;
        forward_bcj_arm64(buf, block_start, block_len, phase);
    }
    if (flags & FLAG_BCJ_X86) != 0 {
        forward_bcj_x86(buf, block_start, block_len);
    }
}

/// Forward x86 `CALL` (`0xE8`) / `JMP` (`0xE9`) BCJ filter (exact inverse of [`inverse_bcj_x86`]).
pub fn forward_bcj_x86(buf: &mut [u8], block_start: usize, block_len: usize) {
    if block_len < BCJ_MIN_BLOCK_LEN {
        return;
    }
    let mut i = 0usize;
    let end = block_len - 4;
    while i < end {
        let idx = block_start + i;
        let op = buf[idx];
        if op == 0xE8 || op == 0xE9 {
            let msb = buf[idx + 4];
            if msb == 0x00 || msb == 0xFF {
                let val = u32::from_le_bytes([
                    buf[idx + 1],
                    buf[idx + 2],
                    buf[idx + 3],
                    msb,
                ]);
                let r25 = val & 0x01FF_FFFF;
                let pos = (idx + 1) as u32;
                let v25 = r25.wrapping_add(pos) & 0x01FF_FFFF;
                let out_msb = if (v25 & 0x0100_0000) != 0 { 0xFF } else { 0x00 };
                buf[idx + 1] = ((v25 >> 16) & 0xFF) as u8;
                buf[idx + 2] = ((v25 >> 8) & 0xFF) as u8;
                buf[idx + 3] = (v25 & 0xFF) as u8;
                buf[idx + 4] = out_msb;
            }
            i += 4;
        } else {
            i += 1;
        }
    }
}

/// Forward ARM64 `BL` and `ADRP` BCJ filter with byte alignment `phase` (`0..=3`)
/// (exact inverse of [`inverse_bcj_arm64`]).
pub fn forward_bcj_arm64(buf: &mut [u8], block_start: usize, block_len: usize, phase: usize) {
    if block_len < BCJ_MIN_BLOCK_LEN {
        return;
    }
    let mut off = phase & 3;
    while off + 4 <= block_len {
        let pos = block_start + off;
        let w = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        if (w & 0xFC00_0000) == 0x9400_0000 {
            let top3 = w & 0x0380_0000;
            if top3 == 0 || top3 == 0x0380_0000 {
                let v24 = (w & 0x00FF_FFFF).wrapping_add((pos >> 2) as u32) & 0x00FF_FFFF;
                let imm26 = if (v24 & 0x0080_0000) != 0 {
                    v24 | 0x0300_0000
                } else {
                    v24
                };
                let nw = 0x9400_0000 | imm26;
                buf[pos..pos + 4].copy_from_slice(&nw.to_le_bytes());
            }
        } else if (w & 0x9F00_0000) == 0x9000_0000 {
            let mid2 = (w >> 22) & 3;
            if mid2 == 0 || mid2 == 3 {
                let imm21 = (((w >> 5) & 0x0007_FFFF) << 2) | ((w >> 29) & 3);
                let r20 = imm21 & 0x000F_FFFF;
                let v20 = r20.wrapping_add((pos >> 12) as u32) & 0x000F_FFFF;
                let hi2 = (v20 >> 18) & 3;
                let b17 = if (v20 & 0x0002_0000) != 0 { 3u32 } else { 0u32 };
                let lo17 = v20 & 0x0001_FFFF;
                let nw = (w & 0x9F00_001F) | (hi2 << 29) | (b17 << 22) | (lo17 << 5);
                buf[pos..pos + 4].copy_from_slice(&nw.to_le_bytes());
            }
        }
        off += 4;
    }
}

/// Lightweight fixed-size open-addressed hash set for counting repeated BCJ target addresses.
///
/// Tracks whether a 32-bit key has been seen before with zero heap allocation.
struct TinySeenSet {
    slots: [u32; 2048],
}

impl TinySeenSet {
    const EMPTY: u32 = u32::MAX;

    #[inline]
    fn new() -> Self {
        Self {
            slots: [Self::EMPTY; 2048],
        }
    }

    /// Insert `key` (remapped so `u32::MAX` is avoided); returns `true` if `key` was already present.
    #[inline(always)]
    fn insert_was_seen(&mut self, key: u32) -> bool {
        let k = if key == Self::EMPTY { 0xFFFF_FFFE } else { key };
        let h = ((k.wrapping_mul(2654435761)) >> 21) as usize;
        // 2-way probe keeps lookup O(1) while handling collisions cleanly.
        let s0 = self.slots[h];
        if s0 == k {
            return true;
        }
        let h1 = (h + 1) & 2047;
        let s1 = self.slots[h1];
        if s1 == k {
            return true;
        }
        if s0 == Self::EMPTY {
            self.slots[h] = k;
        } else {
            self.slots[h1] = k;
        }
        false
    }
}

/// Heuristically detect whether a block benefits from ARM64 (and its best alignment phase `0..3`)
/// and/or x86 BCJ filtering by measuring target deduplication gain.
pub fn detect_bcj_flags(block: &[u8]) -> u16 {
    if block.len() < BCJ_MIN_BLOCK_LEN {
        return 0;
    }

    let mut flags = 0u16;

    // 1. ARM64: evaluate target deduplication gain for each alignment phase 0..4.
    let mut arm_gains = [0usize; 4];
    let mut arm_hits = [0usize; 4];
    for phase in 0..4usize {
        let mut raw_seen = TinySeenSet::new();
        let mut abs_seen = TinySeenSet::new();
        let mut raw_dups = 0usize;
        let mut abs_dups = 0usize;
        let mut hits = 0usize;
        let mut off = phase;
        while off + 4 <= block.len() {
            let w = u32::from_le_bytes([
                block[off],
                block[off + 1],
                block[off + 2],
                block[off + 3],
            ]);
            if (w & 0xFC00_0000) == 0x9400_0000 {
                let top3 = w & 0x0380_0000;
                if top3 == 0 || top3 == 0x0380_0000 {
                    let raw = w & 0x00FF_FFFF;
                    let abs = raw.wrapping_add((off >> 2) as u32) & 0x00FF_FFFF;
                    hits += 1;
                    if raw_seen.insert_was_seen(raw) {
                        raw_dups += 1;
                    }
                    if abs_seen.insert_was_seen(abs) {
                        abs_dups += 1;
                    }
                }
            } else if (w & 0x9F00_0000) == 0x9000_0000 {
                let mid2 = (w >> 22) & 3;
                if mid2 == 0 || mid2 == 3 {
                    let immlo = (w >> 29) & 3;
                    let immhi = (w >> 5) & 0x3_FFFF;
                    let r20 = (immhi << 2) | immlo;
                    let v20 = r20.wrapping_add((off >> 12) as u32) & 0xF_FFFF;
                    // Tag ADRP keys with bit 24 so they stay disjoint from BL keys.
                    let raw_k = r20 | 0x0100_0000;
                    let abs_k = v20 | 0x0100_0000;
                    hits += 1;
                    if raw_seen.insert_was_seen(raw_k) {
                        raw_dups += 1;
                    }
                    if abs_seen.insert_was_seen(abs_k) {
                        abs_dups += 1;
                    }
                }
            }
            off += 4;
        }
        arm_hits[phase] = hits;
        arm_gains[phase] = abs_dups.saturating_sub(raw_dups);
    }
    let (best_phase, &best_gain) = arm_gains
        .iter()
        .enumerate()
        .max_by_key(|&(_, g)| g)
        .unwrap();
    let other_avg = (arm_gains.iter().sum::<usize>() - best_gain) / 3;
    let min_arm_gain = (block.len() / 8192).max(16);
    if best_gain >= min_arm_gain
        && best_gain >= other_avg.saturating_mul(2) + 12
        && arm_hits[best_phase] >= 24
    {
        flags |= FLAG_BCJ_ARM64 | ((best_phase as u16) << 10);
    }

    // 2. x86: evaluate E8/E9 target deduplication gain.
    let mut x86_raw_seen = TinySeenSet::new();
    let mut x86_abs_seen = TinySeenSet::new();
    let mut x86_raw_dups = 0usize;
    let mut x86_abs_dups = 0usize;
    let mut x86_hits = 0usize;
    let mut i = 0usize;
    let end = block.len() - 4;
    while i < end {
        let op = block[i];
        if op == 0xE8 || op == 0xE9 {
            let msb = block[i + 4];
            if msb == 0x00 || msb == 0xFF {
                let val = u32::from_le_bytes([block[i + 1], block[i + 2], block[i + 3], msb]);
                let raw25 = val & 0x01FF_FFFF;
                let abs25 = val.wrapping_add((i + 1) as u32) & 0x01FF_FFFF;
                x86_hits += 1;
                if x86_raw_seen.insert_was_seen(raw25) {
                    x86_raw_dups += 1;
                }
                if x86_abs_seen.insert_was_seen(abs25) {
                    x86_abs_dups += 1;
                }
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    let x86_gain = x86_abs_dups.saturating_sub(x86_raw_dups);
    let min_x86_gain = (block.len() / 16384).max(16);
    if x86_gain >= min_x86_gain
        && x86_hits >= 24
        && x86_abs_dups * 10 >= x86_hits
        && x86_abs_dups > x86_raw_dups + 12
    {
        flags |= FLAG_BCJ_X86;
    }

    flags
}

/// Inverse x86 `CALL` (`0xE8`) / `JMP` (`0xE9`) BCJ filter.
///
/// Transforms matching 5-byte instructions where byte 4 is `0x00` or `0xFF`:
/// decodes the 25-bit signed big-endian target `((msb & 1) << 24) | be24(b[1..4])`,
/// subtracts `(block_start + i + 1)` modulo `2^25`, sign-extends 25 -> 32 bits,
/// and stores as little-endian `u32`. Advances by 4 on any `0xE8`/`0xE9` byte.
pub fn inverse_bcj_x86(buf: &mut [u8], block_start: usize, block_len: usize) {
    if block_len < BCJ_MIN_BLOCK_LEN {
        return;
    }
    let mut i = 0usize;
    let end = block_len - 4;
    while i < end {
        let idx = block_start + i;
        let op = buf[idx];
        if op == 0xE8 || op == 0xE9 {
            let msb = buf[idx + 4];
            if msb == 0x00 || msb == 0xFF {
                let b1 = buf[idx + 1] as u32;
                let b2 = buf[idx + 2] as u32;
                let b3 = buf[idx + 3] as u32;
                let v25 = (((msb & 1) as u32) << 24) | (b1 << 16) | (b2 << 8) | b3;
                let pos = (idx + 1) as u32;
                let r25 = v25.wrapping_sub(pos) & 0x01FF_FFFF;
                let val = if (r25 & 0x0100_0000) != 0 {
                    r25 | 0xFE00_0000
                } else {
                    r25
                };
                buf[idx + 1..idx + 5].copy_from_slice(&val.to_le_bytes());
            }
            i += 4;
        } else {
            i += 1;
        }
    }
}

/// Inverse ARM64 `BL` and `ADRP` BCJ filter with byte alignment `phase` (`0..=3`).
///
/// Walks 32-bit little-endian instructions at `off = phase, phase + 4, ...` while `off + 4 <= block_len`:
/// - `BL` (`(w & 0xFC00_0000) == 0x9400_0000`, top 3 bits of `imm26` all-0 or all-1):
///   subtracts `(pos >> 2)` modulo `2^24` and sign-extends 24 -> 26 bits.
/// - `ADRP` (`(w & 0x9F00_0000) == 0x9000_0000`, `bits[23:22]` equal `0b00` or `0b11`):
///   unpacks linearized 20-bit page number `v20 = (w[30:29] << 18) | (w[22] << 17) | w[21:5]`,
///   subtracts `(pos >> 12)` modulo `2^20`, sign-extends 20 -> 21 bits, and repacks into
///   standard ARM64 `immlo` (`[30:29]`) + `immhi` (`[23:5]`).
pub fn inverse_bcj_arm64(buf: &mut [u8], block_start: usize, block_len: usize, phase: usize) {
    if block_len < BCJ_MIN_BLOCK_LEN {
        return;
    }
    let mut off = phase & 3;
    while off + 4 <= block_len {
        let pos = block_start + off;
        let w = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        if (w & 0xFC00_0000) == 0x9400_0000 {
            let top3 = w & 0x0380_0000;
            if top3 == 0 || top3 == 0x0380_0000 {
                let v24 = (w & 0x00FF_FFFF).wrapping_sub((pos >> 2) as u32) & 0x00FF_FFFF;
                let imm26 = if (v24 & 0x0080_0000) != 0 {
                    v24 | 0x0300_0000
                } else {
                    v24
                };
                let nw = 0x9400_0000 | imm26;
                buf[pos..pos + 4].copy_from_slice(&nw.to_le_bytes());
            }
        } else if (w & 0x9F00_0000) == 0x9000_0000 {
            let mid2 = (w >> 22) & 3;
            if mid2 == 0 || mid2 == 3 {
                let v20 = (((w >> 29) & 3) << 18)
                    | ((mid2 & 1) << 17)
                    | ((w >> 5) & 0x0001_FFFF);
                let r20 = v20.wrapping_sub((pos >> 12) as u32) & 0x000F_FFFF;
                let imm21 = if (r20 & 0x0008_0000) != 0 {
                    r20 | 0x0010_0000
                } else {
                    r20
                };
                let immlo = imm21 & 3;
                let immhi = (imm21 >> 2) & 0x0007_FFFF;
                let nw = (w & 0x9F00_001F) | (immlo << 29) | (immhi << 5);
                buf[pos..pos + 4].copy_from_slice(&nw.to_le_bytes());
            }
        }
        off += 4;
    }
}
