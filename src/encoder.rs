// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room LZRAVEN (`COMPRESSION_LZRAVEN`, `0xD05`) stream encoder.
//!
//! Uses a two-pass per-block architecture:
//! 1. Pre-stream forward BCJ pass over 512 KiB blocks (matching the decoder's deferred
//!    post-stream inverse BCJ pass so cross-block LZ77 matches see pre-inverse-BCJ bytes).
//! 2. Per-block forward pass: LZ77 match finding (`rep0..rep3` + hash-chain fresh matches)
//!    updating the persistent 588-CDF + 56-binary-prob model and recording rANS operations.
//! 3. Per-block backward pass: encodes recorded ops backwards onto the uncoded 32-byte tail
//!    via [`RansEncoder`], falling back cleanly to a raw block (rolling back the model
//!    checkpoint) whenever a coded block does not save space.

use crate::bcj::{
    apply_forward_bcj, detect_bcj_flags, BCJ_MIN_BLOCK_LEN, FLAG_BCJ_ARM64, FLAG_BCJ_X86,
};
use crate::decoder::{
    quantized_dict_size, FLAG_RAW, LZRAVEN_MAGIC, MAX_BLOCK_LEN, MIN_CODED_BLOCK_LEN,
};
use crate::model::{DecoderModel, LIT_LAM_CTX};
use crate::rans::{Cdf16, RansEncoder};

/// Maximum length of a fresh-distance match (`2 + 330`).
const MAX_FRESH_MATCH_LEN: usize = 332;
/// Maximum length of a long repeat match (`18 + 330`).
const MAX_REP_MATCH_LEN: usize = 348;

/// Default LZ77 match-finder window size (8 MiB, matching Apple's encoder).
pub const DEFAULT_WINDOW_SIZE: usize = 8 * 1024 * 1024;

/// Controls executable (BCJ) filter selection during encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcjMode {
    /// Automatically detect ARM64 (with phase `0..=3`) and/or x86 code per 512 KiB block.
    Auto,
    /// Disable all BCJ filters.
    None,
    /// Force ARM64 BCJ filter with explicit alignment phase (`0..=3`).
    ForceArm64(u8),
    /// Force x86 `E8`/`E9` BCJ filter.
    ForceX86,
    /// Force both ARM64 (with alignment phase `0..=3`) and x86 BCJ filters (`flags = 0x006 | (phase << 10)`).
    ForceBoth(u8),
}

/// Configuration options for [`encode_with_options`].
#[derive(Debug, Clone, Copy)]
pub struct EncodeOptions {
    /// Maximum LZ77 match distance (default: 8 MiB; may be set higher to emit distance classes 5–6).
    pub window_size: usize,
    /// Optional explicit 6-bit quantized dictionary index for header `params[31:26]`.
    /// When `None`, auto-selected as the smallest index whose quantized size
    /// `>= min(input.len(), window_size)`.
    pub dict_index: Option<u8>,
    /// Executable BCJ filter selection mode (default: [`BcjMode::Auto`]).
    pub bcj: BcjMode,
    /// Hash-chain search depth per position (default: 32).
    pub max_chain_len: usize,
    /// Enable 1-step lazy match evaluation (default: `true`).
    pub lazy_matching: bool,
    /// Force every block to be stored raw (`flags & 1 != 0`, still honoring forced BCJ flags).
    pub force_raw: bool,
    /// Force every block of length >= 64 to be entropy-coded even if larger than raw.
    pub force_coded: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            window_size: DEFAULT_WINDOW_SIZE,
            dict_index: None,
            bcj: BcjMode::Auto,
            max_chain_len: 32,
            lazy_matching: true,
            force_raw: false,
            force_coded: false,
        }
    }
}

/// Select the smallest 6-bit dictionary index (`0..=63`) whose quantized dictionary size is `>= len`.
pub const fn select_dict_index(len: u64) -> u8 {
    let mut i = 0u8;
    while i < 63 {
        if quantized_dict_size(i) >= len {
            return i;
        }
        i += 1;
    }
    63
}

/// Encode `input` into a complete LZRAVEN stream using default [`EncodeOptions`].
pub fn encode(input: &[u8]) -> Vec<u8> {
    encode_with_options(input, EncodeOptions::default())
}

/// Encode `input` into a complete LZRAVEN stream with explicit [`EncodeOptions`].
pub fn encode_with_options(input: &[u8], opts: EncodeOptions) -> Vec<u8> {
    let dict_index = opts
        .dict_index
        .map(|i| i & 0x3F)
        .unwrap_or_else(|| select_dict_index((input.len() as u64).min(opts.window_size.max(1) as u64)));
    let params = (dict_index as u32) << 26;

    let mut out = Vec::with_capacity((input.len() / 2).max(64));
    out.extend_from_slice(&LZRAVEN_MAGIC.to_le_bytes());
    out.extend_from_slice(&params.to_le_bytes());

    if input.is_empty() {
        out.extend_from_slice(&0u32.to_le_bytes());
        return out;
    }

    // Partition into 512 KiB blocks and select per-block BCJ flags.
    let n_blocks = input.len().div_ceil(MAX_BLOCK_LEN);
    let mut block_specs: Vec<(usize, usize, u16)> = Vec::with_capacity(n_blocks);
    let mut any_bcj = false;
    for bi in 0..n_blocks {
        let start = bi * MAX_BLOCK_LEN;
        let len = (input.len() - start).min(MAX_BLOCK_LEN);
        let bcj_flags = if len < BCJ_MIN_BLOCK_LEN {
            0
        } else {
            match opts.bcj {
                BcjMode::None => 0,
                BcjMode::Auto => detect_bcj_flags(&input[start..start + len]),
                BcjMode::ForceArm64(p) => FLAG_BCJ_ARM64 | (((p & 3) as u16) << 10),
                BcjMode::ForceX86 => FLAG_BCJ_X86,
                BcjMode::ForceBoth(p) => {
                    FLAG_BCJ_ARM64 | FLAG_BCJ_X86 | (((p & 3) as u16) << 10)
                }
            }
        };
        if bcj_flags != 0 {
            any_bcj = true;
        }
        block_specs.push((start, len, bcj_flags));
    }

    // Pre-encoding BCJ pass (mirrors decoder's deferred post-stream inverse BCJ pass).
    let filtered_owned: Vec<u8>;
    let work: &[u8] = if any_bcj {
        let mut buf = input.to_vec();
        for &(start, len, bcj_flags) in &block_specs {
            if bcj_flags != 0 {
                apply_forward_bcj(&mut buf, start, len, bcj_flags);
            }
        }
        filtered_owned = buf;
        &filtered_owned
    } else {
        input
    };

    let mut model = DecoderModel::new_boxed();
    let mut matcher = if !opts.force_raw && input.len() >= MIN_CODED_BLOCK_LEN {
        Some(MatchFinder::new(
            work.len(),
            opts.window_size.max(1),
            opts.max_chain_len.max(1),
        ))
    } else {
        None
    };

    for &(block_start, block_len, bcj_flags) in &block_specs {
        if opts.force_raw || block_len < MIN_CODED_BLOCK_LEN {
            // Still advance match finder through raw blocks so subsequent coded blocks can match them!
            if let Some(mf) = matcher.as_mut() {
                mf.advance_range(work, block_start, block_start + block_len);
            }
            emit_block(&mut out, FLAG_RAW | bcj_flags, &work[block_start..block_start + block_len]);
            continue;
        }

        // Checkpoint model in case coded payload is >= raw block_len.
        let model_checkpoint = model.clone();
        let payload = encode_coded_block(
            work,
            block_start,
            block_len,
            &mut model,
            matcher.as_mut().unwrap(),
            opts.lazy_matching,
        );

        if !opts.force_coded && payload.len() >= block_len {
            // Roll back persistent model (raw blocks do not mutate model or prev_block_len).
            *model = *model_checkpoint;
            emit_block(&mut out, FLAG_RAW | bcj_flags, &work[block_start..block_start + block_len]);
        } else {
            emit_block(&mut out, bcj_flags, &payload);
        }
    }

    // Mandatory 0x00000000 stream terminator.
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

#[inline]
fn emit_block(out: &mut Vec<u8>, flags: u16, payload: &[u8]) {
    let hdr = ((payload.len() as u32) << 12) | ((flags as u32) & 0xFFF);
    out.extend_from_slice(&hdr.to_le_bytes());
    out.extend_from_slice(payload);
}

#[inline(always)]
fn encode_length_ladder(
    enc: &mut RansEncoder,
    s1_cdfs: &mut [Cdf16; 4],
    esc10: &mut Cdf16,
    rung2_cdfs: &mut [Cdf16; 4],
    esc14: &mut Cdf16,
    pos_state: usize,
    v: usize,
) {
    debug_assert!(v <= 330);
    if v <= 9 {
        enc.encode_sym16(&mut s1_cdfs[pos_state], v, 6);
    } else if v <= 25 {
        enc.encode_sym16(&mut s1_cdfs[pos_state], 10, 6);
        enc.encode_sym16(esc10, v - 10, 6);
    } else if v <= 73 {
        let t = v + 150;
        let s1 = t >> 4;
        let r2 = t & 15;
        enc.encode_sym16(&mut s1_cdfs[pos_state], s1, 6);
        enc.encode_sym16(&mut rung2_cdfs[pos_state], r2, 6);
    } else if v <= 329 {
        let t = v + 150;
        let e = (t >> 4) - 14;
        let r2 = t & 15;
        enc.encode_sym16(&mut s1_cdfs[pos_state], 14, 6);
        enc.encode_sym16(esc14, e, 6);
        enc.encode_sym16(&mut rung2_cdfs[pos_state], r2, 6);
    } else {
        enc.encode_sym16(&mut s1_cdfs[pos_state], 15, 6);
    }
}

/// Decompose a fresh match distance (`1 <= dist <= 2^32`) into `(cmd_class, d1, d2, nb_bypass, bval)`.
#[inline(always)]
fn decompose_distance(dist: usize) -> (usize, usize, usize, u32, u32) {
    debug_assert!(dist >= 1);
    let d = dist - 1;
    if d < 256 {
        (0, d >> 4, d & 15, 0, 0)
    } else {
        let d2 = d & 15;
        let q = (d >> 4) as u64;
        let kk = (63 - q.leading_zeros()) as usize; // >= 4
        let nb = (kk - 2) as u32;
        let class = kk >> 2;
        debug_assert!(class <= 6, "distance {dist} exceeds LZRAVEN class 6 range");
        let top = ((q >> nb) as usize) - 4; // 0..=3
        let d1 = ((kk & 3) << 2) | top;
        let bval = (q & ((1u64 << nb) - 1)) as u32;
        (class, d1, d2, nb, bval)
    }
}

#[derive(Debug, Clone, Copy)]
enum MatchKind {
    Rep { slot: usize, len: usize },
    Fresh { dist: usize, len: usize },
}

impl MatchKind {
    #[inline(always)]
    fn len(self) -> usize {
        match self {
            MatchKind::Rep { len, .. } | MatchKind::Fresh { len, .. } => len,
        }
    }

    #[inline(always)]
    fn score(self) -> i32 {
        match self {
            MatchKind::Rep { slot, len } => {
                if slot == 0 && len == 1 {
                    15
                } else {
                    (len as i32) * 16 - (slot as i32) * 2 + 12
                }
            }
            MatchKind::Fresh { dist, len } => {
                let cost_penalty = if dist <= 256 {
                    6
                } else if dist <= 4096 {
                    12
                } else if dist <= 65536 {
                    18
                } else if dist <= 1_048_576 {
                    24
                } else {
                    32
                };
                (len as i32) * 16 - cost_penalty
            }
        }
    }
}

fn encode_coded_block(
    work: &[u8],
    block_start: usize,
    block_len: usize,
    model: &mut DecoderModel,
    mf: &mut MatchFinder,
    lazy_matching: bool,
) -> Vec<u8> {
    let mut enc = RansEncoder::with_capacity(block_len / 2 + 64);

    // 1. Block length zigzag delta
    let delta = (block_len as i64) - (model.prev_block_len as i64);
    model.prev_block_len = block_len;
    if delta == 0 {
        enc.encode_bypass(0, 5);
    } else {
        let raw_v = if delta > 0 {
            ((delta as u64) << 1) | 1
        } else {
            (-delta as u64) << 1
        };
        let nb = 63 - raw_v.leading_zeros();
        let rem = (raw_v & ((1u64 << nb) - 1)) as u32;
        enc.encode_bypass(nb, 5);
        enc.encode_bypass(rem, nb);
    }

    let coded_end = block_start + block_len - 32;
    let mut pos = block_start;

    // 2. At stream position 0, first byte is raw 8-bit bypass
    if pos == 0 {
        enc.encode_bypass(work[0] as u32, 8);
        mf.insert(work, 0);
        pos = 1;
    }

    // 3. Symbol grammar loop
    while pos < coded_end {
        let max_len_rem = coded_end - pos;
        let best = mf.find_best(work, pos, max_len_rem, &model.reps);

        // Optional 1-step lazy match check: if pos+1 yields a meaningfully stronger match,
        // emit a literal at pos and take the better match on the next iteration.
        let chosen = if let Some(m) = best {
            let take_lazy = lazy_matching
                && m.len() < 32
                && pos + 1 < coded_end
                && !matches!(m, MatchKind::Rep { slot: 0, len } if len >= 4);
            if take_lazy {
                mf.insert(work, pos);
                let next_best = mf.find_best(work, pos + 1, coded_end - (pos + 1), &model.reps);
                if let Some(nm) = next_best {
                    if nm.score() >= m.score() + 20 {
                        None
                    } else {
                        Some(m)
                    }
                } else {
                    Some(m)
                }
            } else {
                mf.insert(work, pos);
                Some(m)
            }
        } else {
            mf.insert(work, pos);
            None
        };

        let pos_state = pos & 3;
        let state = model.state;

        match chosen {
            None => {
                // Emit literal byte
                enc.encode_binary(&mut model.is_match[state][pos_state], false);
                let byte = work[pos];
                let hi = (byte >> 4) as usize;
                let lo = (byte & 15) as usize;
                let prev_b = work[pos - 1];
                let p2 = (prev_b >> 6) as usize;
                let lam = LIT_LAM_CTX[state];
                if lam < 3 {
                    let mb = work[pos - model.reps[0]];
                    let m_hi = (mb >> 4) as usize;
                    enc.encode_sym16(&mut model.lit_mat_hi[lam][p2][m_hi], hi, 6);
                    if hi == m_hi {
                        enc.encode_sym16(&mut model.lit_mat_lo[lam][(mb & 15) as usize], lo, 6);
                    } else {
                        enc.encode_sym16(&mut model.lit_norm_lo[p2][pos_state][hi], lo, 7);
                    }
                } else {
                    enc.encode_sym16(&mut model.lit_norm_hi[p2][pos_state], hi, 7);
                    enc.encode_sym16(&mut model.lit_norm_lo[p2][pos_state][hi], lo, 7);
                }
                model.on_literal();
                pos += 1;
            }
            Some(MatchKind::Rep { slot, len }) => {
                enc.encode_binary(&mut model.is_match[state][pos_state], true);
                if slot == 0 && len == 1 {
                    enc.encode_sym16(&mut model.cmd[state], 7, 6);
                    model.on_short_rep();
                } else if len <= 17 {
                    enc.encode_sym16(&mut model.cmd[state], 8 + slot, 6);
                    enc.encode_sym16(&mut model.rep_short[pos_state], len - 2, 6);
                    model.on_rep(slot);
                } else {
                    enc.encode_sym16(&mut model.cmd[state], 12 + slot, 6);
                    encode_length_ladder(
                        &mut enc,
                        &mut model.rep_s1,
                        &mut model.rep_esc10,
                        &mut model.rep_rung2,
                        &mut model.rep_esc14,
                        pos_state,
                        len - 18,
                    );
                    model.on_rep(slot);
                }
                mf.advance_range(work, pos + 1, pos + len);
                pos += len;
            }
            Some(MatchKind::Fresh { dist, len }) => {
                enc.encode_binary(&mut model.is_match[state][pos_state], true);
                let (class, d1, d2, nb, bval) = decompose_distance(dist);
                enc.encode_sym16(&mut model.cmd[state], class, 6);
                encode_length_ladder(
                    &mut enc,
                    &mut model.match_s1[class],
                    &mut model.match_esc10,
                    &mut model.match_rung2,
                    &mut model.match_esc14,
                    pos_state,
                    len - 2,
                );
                enc.encode_sym16(&mut model.dist_d1[class], d1, 7);
                enc.encode_sym16(&mut model.dist_d2[class], d2, 7);
                if nb > 0 {
                    enc.encode_bypass(bval, nb);
                }
                model.on_fresh_match(dist);
                mf.advance_range(work, pos + 1, pos + len);
                pos += len;
            }
        }
    }

    // Advance match finder over the uncoded 32-byte tail so subsequent blocks can match into it.
    mf.advance_range(work, coded_end, block_start + block_len);

    let mut tail = [0u8; 32];
    tail.copy_from_slice(&work[coded_end..block_start + block_len]);
    enc.finish(&tail)
}

/// Hash-chain LZ77 match finder with 3-byte near table and 4-byte full-window hash chain.
struct MatchFinder {
    head4: Vec<u32>,
    prev4: Vec<u32>,
    head3: Vec<u32>,
    window_size: usize,
    chain_mask: usize,
    max_chain: usize,
}

const HASH4_BITS: u32 = 17;
const HASH4_SIZE: usize = 1 << HASH4_BITS;
const HASH3_BITS: u32 = 14;
const HASH3_SIZE: usize = 1 << HASH3_BITS;
const NIL: u32 = u32::MAX;

impl MatchFinder {
    fn new(input_len: usize, window_size: usize, max_chain: usize) -> Self {
        let cap = input_len.min(window_size).next_power_of_two().max(64);
        Self {
            head4: vec![NIL; HASH4_SIZE],
            prev4: vec![NIL; cap],
            head3: vec![NIL; HASH3_SIZE],
            window_size,
            chain_mask: cap - 1,
            max_chain,
        }
    }

    #[inline(always)]
    fn hash4(data: &[u8], pos: usize) -> usize {
        let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        ((v.wrapping_mul(2654435761)) >> (32 - HASH4_BITS)) as usize
    }

    #[inline(always)]
    fn hash3(data: &[u8], pos: usize) -> usize {
        let v = (data[pos] as u32) | ((data[pos + 1] as u32) << 8) | ((data[pos + 2] as u32) << 16);
        ((v.wrapping_mul(2654435761)) >> (32 - HASH3_BITS)) as usize
    }

    #[inline(always)]
    fn insert(&mut self, data: &[u8], pos: usize) {
        if pos + 3 <= data.len() {
            let h3 = Self::hash3(data, pos);
            self.head3[h3] = pos as u32;
        }
        if pos + 4 <= data.len() {
            let h4 = Self::hash4(data, pos);
            let old = self.head4[h4];
            self.prev4[pos & self.chain_mask] = old;
            self.head4[h4] = pos as u32;
        }
    }

    fn advance_range(&mut self, data: &[u8], start: usize, end: usize) {
        // For very long matches (> 64 bytes, e.g. zero runs), insert endpoints to stay fast.
        if end.saturating_sub(start) > 64 {
            for p in start..start + 16 {
                self.insert(data, p);
            }
            for p in end.saturating_sub(16)..end {
                self.insert(data, p);
            }
        } else {
            for p in start..end {
                self.insert(data, p);
            }
        }
    }

    #[inline(always)]
    fn match_len(data: &[u8], a: usize, b: usize, max_len: usize) -> usize {
        let mut l = 0usize;
        while l + 8 <= max_len
            && data[a + l..a + l + 8] == data[b + l..b + l + 8]
        {
            l += 8;
        }
        while l < max_len && data[a + l] == data[b + l] {
            l += 1;
        }
        l
    }

    fn find_best(
        &self,
        data: &[u8],
        pos: usize,
        max_len_rem: usize,
        reps: &[usize; 4],
    ) -> Option<MatchKind> {
        let max_rep = max_len_rem.min(MAX_REP_MATCH_LEN);
        let max_fresh = max_len_rem.min(MAX_FRESH_MATCH_LEN);

        let mut best: Option<MatchKind> = None;
        let mut best_score = 0i32;

        // 1. Check all 4 repeat slots (including short-rep len=1 on rep0!)
        for (slot, &dist) in reps.iter().enumerate() {
            if dist == 0 || dist > pos {
                continue;
            }
            let src = pos - dist;
            if data[src] != data[pos] {
                continue;
            }
            let len = Self::match_len(data, src, pos, max_rep);
            if len >= 2 || (slot == 0 && len == 1) {
                let cand = MatchKind::Rep { slot, len };
                let sc = cand.score();
                if sc > best_score {
                    best_score = sc;
                    best = Some(cand);
                }
                // Immediate accept for very long rep match
                if len >= 128 {
                    return best;
                }
            }
        }

        if max_fresh < 3 {
            return best;
        }

        // 2. Check 3-byte near match (within 4096 bytes)
        if pos + 3 <= data.len() {
            let h3 = Self::hash3(data, pos);
            let cand_pos = self.head3[h3];
            if cand_pos != NIL {
                let cp = cand_pos as usize;
                if cp < pos {
                    let dist = pos - cp;
                    if dist <= 4096 && dist <= self.window_size && data[cp..cp + 3] == data[pos..pos + 3] {
                        let len = Self::match_len(data, cp, pos, max_fresh);
                        if len >= 3 {
                            let cand = MatchKind::Fresh { dist, len };
                            let sc = cand.score();
                            if sc > best_score {
                                best_score = sc;
                                best = Some(cand);
                            }
                        }
                    }
                }
            }
        }

        if max_fresh < 4 || pos + 4 > data.len() {
            return best;
        }

        // 3. Walk 4-byte hash chain up to max_chain steps within window_size
        let h4 = Self::hash4(data, pos);
        let mut cur = self.head4[h4];
        let min_pos = pos.saturating_sub(self.window_size);
        let mut steps = 0usize;
        let mut best_fresh_len = 3usize;

        while cur != NIL && steps < self.max_chain {
            let cp = cur as usize;
            if cp >= pos || cp < min_pos {
                break;
            }
            // Quick reject using tail byte of current best fresh length
            if best_fresh_len < max_fresh
                && data[cp + best_fresh_len] == data[pos + best_fresh_len]
                && data[cp..cp + 4] == data[pos..pos + 4]
            {
                let len = Self::match_len(data, cp, pos, max_fresh);
                if len >= 4 {
                    let dist = pos - cp;
                    let cand = MatchKind::Fresh { dist, len };
                    let sc = cand.score();
                    if sc > best_score {
                        best_score = sc;
                        best = Some(cand);
                        best_fresh_len = len;
                        if len >= max_fresh || len >= 128 {
                            break;
                        }
                    }
                }
            }
            let next = self.prev4[cp & self.chain_mask];
            if next >= cur {
                break;
            }
            cur = next;
            steps += 1;
        }

        best
    }
}
