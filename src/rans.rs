// SPDX-License-Identifier: GPL-2.0-or-later
//! 8-way interleaved adaptive rANS entropy decoder (M = 2^14, 64-bit states, 32-bit refill).
//!
//! Architecture informed by `SPEC.md` (`anat0m1a/liblzraven`) and independently
//! derived and verified via clean-room black-box probing against macOS's public
//! `<compression.h>` (`COMPRESSION_LZRAVEN`, `0xD05`).

use crate::error::Error;

/// Probability scale `M = 2^14 = 16384`.
pub const PROB_BITS: u32 = 14;
pub const PROB_SCALE: u32 = 1 << PROB_BITS;
pub const PROB_MASK: u64 = (PROB_SCALE as u64) - 1;

/// Minimum normalized rANS state (`L = 2^32`).
const RANS_LOW: u64 = 1u64 << 32;

/// 16-entry inclusive cumulative distribution function (`cdf[15] == 16384`).
pub type Cdf16 = [u16; 16];

/// Uniform 16-symbol CDF: `cdf[j] = 1024 * (j + 1)`.
pub const UNIFORM_CDF: Cdf16 = [
    1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192,
    9216, 10240, 11264, 12288, 13312, 14336, 15360, 16384,
];

/// Update a 16-symbol AV1/Daala-style adaptive CDF in place after decoding `sym` (`0..16`).
///
/// Exact update rule verified via clean-room black-box probing:
/// - For `j < sym`:  `cdf[j] += (32*(j+1) - cdf[j]) >> rate`  (arithmetic shift right)
/// - For `j >= sym`: `cdf[j] -= (cdf[j] - (16384 - 32*(15-j))) >> rate`
///   (equivalently `cdf[j] += (16384 - 32*(15-j) + ((1 << rate) - 1) - cdf[j]) >> rate`)
/// - `cdf[15]` remains fixed at `16384`.
#[inline(always)]
pub fn update_cdf16(cdf: &mut Cdf16, sym: usize, rate: u32) {
    let hi_bias = (1i32 << rate) - 1;
    for (j, slot) in cdf.iter_mut().enumerate().take(15) {
        let cur = *slot as i32;
        let target = if j < sym {
            32 * (j as i32 + 1)
        } else {
            16384 - 32 * (15 - j as i32) + hi_bias
        };
        *slot = (cur + ((target - cur) >> rate)) as u16;
    }
}

/// 8-way round-robin interleaved rANS decoder reading a forward little-endian `u32` stream.
pub struct RansDecoder<'a> {
    payload: &'a [u8],
    word_idx: usize,
    word_count: usize,
    block_index: usize,
    states: [u64; 8],
    slot: usize,
}

impl<'a> RansDecoder<'a> {
    /// Initialize all 8 rANS states from a coded block payload.
    ///
    /// State 0 starts as `words[0]`; states `1..=7` are unpacked sequentially from state 0
    /// as `(lo: 32b, k: 5b, hi: kb)` bypass reads, reconstructing
    /// `st[i] = (((1 << k) | hi) << 32) | lo`.
    pub fn new(payload: &'a [u8], block_index: usize) -> Result<Self, Error> {
        if payload.len() < 4 || (payload.len() & 3) != 0 {
            return Err(Error::InvalidRansPayload {
                block_index,
                payload_len: payload.len(),
            });
        }
        let word_count = payload.len() / 4;
        let w0 = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as u64;
        let mut dec = Self {
            payload,
            word_idx: 1,
            word_count,
            block_index,
            states: [0; 8],
            slot: 0,
        };
        dec.states[0] = w0;
        for i in 1..8 {
            let lo = dec.bypass_from_slot(0, 32)? as u64;
            let k = dec.bypass_from_slot(0, 5)?;
            let hi = dec.bypass_from_slot(0, k)? as u64;
            dec.states[i] = (((1u64 << k) | hi) << 32) | lo;
        }
        dec.slot = 0;
        Ok(dec)
    }

    #[inline(always)]
    fn read_word(&mut self) -> Result<u32, Error> {
        if self.word_idx >= self.word_count {
            return Err(Error::RansUnderflow {
                block_index: self.block_index,
            });
        }
        let off = self.word_idx * 4;
        self.word_idx += 1;
        Ok(u32::from_le_bytes([
            self.payload[off],
            self.payload[off + 1],
            self.payload[off + 2],
            self.payload[off + 3],
        ]))
    }

    #[inline(always)]
    fn renorm(&mut self, s: usize) -> Result<(), Error> {
        if self.states[s] < RANS_LOW {
            let w = self.read_word()? as u64;
            self.states[s] = (self.states[s] << 32) | w;
        }
        Ok(())
    }

    #[inline(always)]
    fn bypass_from_slot(&mut self, s: usize, nbits: u32) -> Result<u32, Error> {
        if nbits == 0 {
            return Ok(0);
        }
        debug_assert!(nbits <= 32);
        self.renorm(s)?;
        let x = self.states[s];
        let mask = if nbits == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << nbits) - 1
        };
        let val = (x & mask) as u32;
        self.states[s] = x >> nbits;
        Ok(val)
    }

    /// Decode a raw uniform `nbits`-bit bypass value (`0..=32`) from the next round-robin slot.
    #[inline(always)]
    pub fn decode_bypass(&mut self, nbits: u32) -> Result<u32, Error> {
        let s = self.slot;
        self.slot = (s + 1) & 7;
        self.bypass_from_slot(s, nbits)
    }

    /// Decode an adaptive binary symbol (`1` if `x & 0x3FFF < p`, else `0`), updating `prob`
    /// with LZMA-style rate 5 (`>> 5`).
    #[inline(always)]
    pub fn decode_binary(&mut self, prob: &mut u16) -> Result<bool, Error> {
        let s = self.slot;
        self.slot = (s + 1) & 7;
        self.renorm(s)?;
        let x = self.states[s];
        let r = x & PROB_MASK;
        let p = *prob as u64;
        if r < p {
            self.states[s] = p * (x >> PROB_BITS) + r;
            *prob = (*prob).wrapping_add(((PROB_SCALE as u16) - *prob) >> 5);
            Ok(true)
        } else {
            let q = (PROB_SCALE as u64) - p;
            self.states[s] = q * (x >> PROB_BITS) + (r - p);
            *prob = (*prob).wrapping_sub(*prob >> 5);
            Ok(false)
        }
    }

    /// Decode an adaptive 16-ary symbol from `cdf` and adapt all lanes at `rate` (`6` or `7`).
    #[inline(always)]
    pub fn decode_sym16(&mut self, cdf: &mut Cdf16, rate: u32) -> Result<usize, Error> {
        let s = self.slot;
        self.slot = (s + 1) & 7;
        self.renorm(s)?;
        let x = self.states[s];
        let r = (x & PROB_MASK) as u16;
        // Count how many CDF entries are <= r (branchless-friendly 15-step scan)
        let mut sym = 0usize;
        for &c in &cdf[..15] {
            sym += usize::from(r >= c);
        }
        let cum = if sym == 0 { 0u64 } else { cdf[sym - 1] as u64 };
        let freq = (cdf[sym] as u64) - cum;
        self.states[s] = freq * (x >> PROB_BITS) + ((r as u64) - cum);
        update_cdf16(cdf, sym, rate);
        Ok(sym)
    }

    /// Verify exact payload consumption and the `state >> 32 == 1` invariant on all 8 states,
    /// returning the 32-byte uncoded block tail (`st[0..8]` low 32 bits in little-endian order).
    pub fn finish_tail(self, strict_tail_invariant: bool) -> Result<[u8; 32], Error> {
        if self.word_idx != self.word_count {
            return Err(Error::RansTrailingWords {
                block_index: self.block_index,
                remaining_words: self.word_count - self.word_idx,
            });
        }
        let mut tail = [0u8; 32];
        for (i, &st) in self.states.iter().enumerate() {
            let hi = (st >> 32) as u32;
            if strict_tail_invariant && hi != 1 {
                return Err(Error::RansTailInvariant {
                    block_index: self.block_index,
                    slot: i,
                    high_bits: hi,
                });
            }
            let lo = (st as u32).to_le_bytes();
            tail[i * 4..i * 4 + 4].copy_from_slice(&lo);
        }
        Ok(tail)
    }
}

/// Compact recorded rANS operation for two-pass adaptive encoding.
#[derive(Debug, Clone, Copy)]
enum RansOp {
    Sym { slot: u8, cum: u16, freq: u16 },
    Bypass { slot: u8, val: u32, nbits: u8 },
}

/// 8-way interleaved adaptive rANS encoder (exact mirror of [`RansDecoder`]).
///
/// Records symbol probability intervals `(cum, freq)` and bypass fields during the forward
/// model-adaptation pass, then encodes them backwards into the 8 rANS states seeded with the
/// uncoded 32-byte block tail and packs `st[1..=7]` into `st[0]` to emit the forward `u32` stream.
pub struct RansEncoder {
    ops: Vec<RansOp>,
    slot: usize,
}

impl RansEncoder {
    pub fn with_capacity(ops_cap: usize) -> Self {
        Self {
            ops: Vec::with_capacity(ops_cap),
            slot: 0,
        }
    }

    /// Record a raw uniform `nbits`-bit bypass value (`0..=32`) on the next round-robin slot.
    #[inline(always)]
    pub fn encode_bypass(&mut self, val: u32, nbits: u32) {
        debug_assert!(nbits <= 32);
        let s = self.slot;
        self.slot = (s + 1) & 7;
        if nbits > 0 {
            let mask = if nbits == 32 { u32::MAX } else { (1u32 << nbits) - 1 };
            self.ops.push(RansOp::Bypass {
                slot: s as u8,
                val: val & mask,
                nbits: nbits as u8,
            });
        }
    }

    /// Record an adaptive binary symbol (`bit = true` for match `[0, p)`, `false` for literal `[p, 16384)`),
    /// updating `prob` identically to [`RansDecoder::decode_binary`].
    #[inline(always)]
    pub fn encode_binary(&mut self, prob: &mut u16, bit: bool) {
        let s = self.slot;
        self.slot = (s + 1) & 7;
        let p = *prob;
        if bit {
            self.ops.push(RansOp::Sym {
                slot: s as u8,
                cum: 0,
                freq: p,
            });
            *prob = p.wrapping_add(((PROB_SCALE as u16) - p) >> 5);
        } else {
            self.ops.push(RansOp::Sym {
                slot: s as u8,
                cum: p,
                freq: (PROB_SCALE as u16) - p,
            });
            *prob = p.wrapping_sub(p >> 5);
        }
    }

    /// Record an adaptive 16-ary symbol `sym` (`0..16`) from `cdf` and adapt `cdf` at `rate`,
    /// identically to [`RansDecoder::decode_sym16`].
    #[inline(always)]
    pub fn encode_sym16(&mut self, cdf: &mut Cdf16, sym: usize, rate: u32) {
        debug_assert!(sym < 16);
        let s = self.slot;
        self.slot = (s + 1) & 7;
        let cum = if sym == 0 { 0u16 } else { cdf[sym - 1] };
        let freq = cdf[sym] - cum;
        debug_assert!(freq > 0);
        self.ops.push(RansOp::Sym {
            slot: s as u8,
            cum,
            freq,
        });
        update_cdf16(cdf, sym, rate);
    }

    /// Finalize the coded block by encoding all recorded ops backwards onto the 32-byte uncoded tail
    /// and packing the 8-state initialization header, returning the forward little-endian byte payload.
    pub fn finish(&self, tail: &[u8; 32]) -> Vec<u8> {
        let mut st = [0u64; 8];
        for i in 0..8 {
            let w = u32::from_le_bytes([
                tail[i * 4],
                tail[i * 4 + 1],
                tail[i * 4 + 2],
                tail[i * 4 + 3],
            ]) as u64;
            st[i] = RANS_LOW | w;
        }

        let mut rev_words: Vec<u32> = Vec::with_capacity(self.ops.len() / 2 + 16);

        for &op in self.ops.iter().rev() {
            match op {
                RansOp::Sym { slot, cum, freq } => {
                    let s = slot as usize;
                    let f = freq as u64;
                    let limit = f << 50;
                    let mut x = st[s];
                    while x >= limit {
                        rev_words.push(x as u32);
                        x >>= 32;
                    }
                    let q = x / f;
                    let r = x - q * f;
                    st[s] = (q << PROB_BITS) + r + (cum as u64);
                }
                RansOp::Bypass { slot, val, nbits } => {
                    let s = slot as usize;
                    let nb = nbits as u32;
                    let limit = 1u64 << (64 - nb);
                    let mut x = st[s];
                    while x >= limit {
                        rev_words.push(x as u32);
                        x >>= 32;
                    }
                    st[s] = (x << nb) | (val as u64);
                }
            }
        }

        // Pack st[7] down to st[1] into st[0] using reverse bypasses (hi: k, k: 5, lo: 32).
        let mut x0 = st[0];
        let mut push_bypass0 = |val: u64, nb: u32| {
            if nb == 0 {
                return;
            }
            let limit = 1u64 << (64 - nb);
            while x0 >= limit {
                rev_words.push(x0 as u32);
                x0 >>= 32;
            }
            x0 = (x0 << nb) | val;
        };

        for i in (1..8).rev() {
            let xi = st[i];
            let lo = xi & 0xFFFF_FFFF;
            let hi_full = xi >> 32;
            debug_assert!(hi_full >= 1);
            let k = 63 - hi_full.leading_zeros();
            let hi_mask = if k == 0 { 0 } else { (1u64 << k) - 1 };
            let hi = hi_full & hi_mask;
            push_bypass0(hi, k);
            push_bypass0(k as u64, 5);
            push_bypass0(lo, 32);
        }

        // Drain x0 until it fits in words[0] (< 2^32)
        while x0 >= RANS_LOW {
            rev_words.push(x0 as u32);
            x0 >>= 32;
        }
        rev_words.push(x0 as u32);

        let mut payload = Vec::with_capacity(rev_words.len() * 4);
        for &w in rev_words.iter().rev() {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        payload
    }
}
