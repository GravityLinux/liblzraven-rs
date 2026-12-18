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
