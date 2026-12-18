// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room LZRAVEN (`COMPRESSION_LZRAVEN`, `0xD05`) stream encoder.
//!
//! Architecture:
//! 1. Pre-stream forward BCJ pass over 512 KiB blocks (matching the decoder's deferred
//!    post-stream inverse BCJ pass so cross-block LZ77 matches see pre-inverse-BCJ bytes).
//! 2. Per-block forward pass: BT4 + Hash2/Hash3 match finder paired with an LZMA-style
//!    articulation-point optimal forward DP parser over live fixed-point rANS bit costs
//!    (including `lit`, `short_rep`, `rep0..3`, `fresh` matches of length `2..=332`,
//!    `lit + rep0`, and `match + lit + rep0` compound transitions), updating the
//!    persistent 588-CDF + 56-binary-prob model and recording rANS operations.
//! 3. Per-block backward pass: encodes recorded ops backwards onto the uncoded 32-byte tail
//!    via [`RansEncoder`], falling back cleanly to a raw block (rolling back the model
//!    checkpoint) whenever a coded block does not save space.

use std::sync::OnceLock;

use crate::bcj::{
    apply_forward_bcj, detect_bcj_flags, BCJ_MIN_BLOCK_LEN, FLAG_BCJ_ARM64, FLAG_BCJ_X86,
};
use crate::decoder::{
    quantized_dict_size, FLAG_RAW, LZRAVEN_MAGIC, MAX_BLOCK_LEN, MIN_CODED_BLOCK_LEN,
};
use crate::model::{DecoderModel, LIT_LAM_CTX, NEXT_STATE_LITERAL};
use crate::rans::{Cdf16, RansEncoder};

/// Maximum length of a fresh-distance match (`2 + 330`).
const MAX_FRESH_MATCH_LEN: usize = 332;
/// Maximum length of a long repeat match (`18 + 330`).
const MAX_REP_MATCH_LEN: usize = 348;

/// Default LZ77 match-finder window size (8 MiB, matching Apple's encoder).
pub const DEFAULT_WINDOW_SIZE: usize = 8 * 1024 * 1024;

/// Fixed-point shift for bit costs (`1 << 6 = 64` units per bit).
const PRICE_SHIFT: u32 = 6;
const PRICE_INF: u32 = u32::MAX / 4;

/// Soft limit for articulation-point DP lookahead before closing the window.
const OPT_SOFT_LIMIT: usize = 1536;
/// DP node ring/scratch length (must exceed `OPT_SOFT_LIMIT + MAX_REP_MATCH_LEN * 2 + 2`).
const OPT_BUF_LEN: usize = 2560;
/// Refresh cached length/command/distance price tables every N emitted symbols (steady-state).
const PRICE_REFRESH_SYMS: usize = 64;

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
    /// BT4 / match-finder search depth per position (default: 96).
    pub max_chain_len: usize,
    /// Enable 1-step lazy match evaluation when `optimal_parsing` is `false` (default: `true`).
    pub lazy_matching: bool,
    /// Enable LZMA-style live-bit-cost optimal DP parsing (default: `true`).
    pub optimal_parsing: bool,
    /// Fast-accept match length threshold for skipping DP on long runs (default: 128).
    pub nice_len: usize,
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
            max_chain_len: 64,
            lazy_matching: true,
            optimal_parsing: true,
            nice_len: 160,
            force_raw: false,
            force_coded: false,
        }
    }
}

impl EncodeOptions {
    /// Faster preset using greedy + 1-step lazy parsing with shallower BT4 search.
    pub fn fast() -> Self {
        Self {
            max_chain_len: 20,
            optimal_parsing: false,
            lazy_matching: true,
            nice_len: 64,
            ..Self::default()
        }
    }

    /// Higher-ratio preset with deeper BT4 search and higher fast-accept threshold.
    pub fn best() -> Self {
        Self {
            max_chain_len: 192,
            optimal_parsing: true,
            nice_len: 256,
            ..Self::default()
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
        .unwrap_or_else(|| {
            select_dict_index((input.len() as u64).min(opts.window_size.max(1) as u64))
        });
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
        Some(Bt4MatchFinder::new(
            work.len(),
            opts.window_size.max(1),
            opts.max_chain_len.max(1),
        ))
    } else {
        None
    };

    for &(block_start, block_len, bcj_flags) in &block_specs {
        if opts.force_raw || block_len < MIN_CODED_BLOCK_LEN {
            if let Some(mf) = matcher.as_mut() {
                mf.skip_range(work, block_start, block_start + block_len);
            }
            emit_block(
                &mut out,
                FLAG_RAW | bcj_flags,
                &work[block_start..block_start + block_len],
            );
            continue;
        }

        // Fast-path skip for clearly incompressible blocks (encrypted / already-compressed data)
        // when not forced coded and not BCJ-filtered.
        if !opts.force_coded
            && bcj_flags == 0
            && block_len >= 65_536
            && looks_incompressible(&work[block_start..block_start + block_len])
        {
            if let Some(mf) = matcher.as_mut() {
                mf.skip_range(work, block_start, block_start + block_len);
            }
            emit_block(
                &mut out,
                FLAG_RAW,
                &work[block_start..block_start + block_len],
            );
            continue;
        }

        // Checkpoint model in case coded payload is >= raw block_len.
        let model_checkpoint = model.clone();
        let payload = if opts.optimal_parsing {
            encode_coded_block_optimal(
                work,
                block_start,
                block_len,
                &mut model,
                matcher.as_mut().unwrap(),
                opts.nice_len.clamp(16, MAX_FRESH_MATCH_LEN),
            )
        } else {
            encode_coded_block_fast(
                work,
                block_start,
                block_len,
                &mut model,
                matcher.as_mut().unwrap(),
                opts.lazy_matching,
            )
        };

        if !opts.force_coded && payload.len() >= block_len {
            // Roll back persistent model (raw blocks do not mutate model or prev_block_len).
            *model = *model_checkpoint;
            emit_block(
                &mut out,
                FLAG_RAW | bcj_flags,
                &work[block_start..block_start + block_len],
            );
        } else {
            emit_block(&mut out, bcj_flags, &payload);
        }
    }

    // Mandatory 0x00000000 stream terminator.
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// Fast zero-order entropy + 4-byte match density probe to skip DP on already-compressed blocks.
fn looks_incompressible(block: &[u8]) -> bool {
    // Sample 8 KiB evenly spaced in 16 x 512-byte strides.
    let stride = block.len() / 16;
    let mut hist = [0u32; 256];
    let mut seen4 = [0u32; 1024];
    let mut hits4 = 0u32;
    let mut total_bytes = 0u32;

    for s in 0..16 {
        let base = s * stride;
        let slice = &block[base..base + 512];
        for &b in slice {
            hist[b as usize] += 1;
        }
        total_bytes += 512;
        for w in slice.windows(4) {
            let v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            let h = ((v.wrapping_mul(2654435761)) >> 22) as usize;
            if seen4[h] == v && v != 0 {
                hits4 += 1;
            } else {
                seen4[h] = v;
            }
        }
    }

    if hits4 > 80 {
        return false;
    }

    let inv = 1.0 / (total_bytes as f64);
    let mut entropy = 0.0f64;
    for &c in &hist {
        if c > 0 {
            let p = (c as f64) * inv;
            entropy -= p * p.log2();
        }
    }
    entropy > 7.95
}

#[inline]
fn emit_block(out: &mut Vec<u8>, flags: u16, payload: &[u8]) {
    let hdr = ((payload.len() as u32) << 12) | ((flags as u32) & 0xFFF);
    out.extend_from_slice(&hdr.to_le_bytes());
    out.extend_from_slice(payload);
}

/// Global lookup table mapping rANS frequency `f in 1..=16384` to `-log2(f / 16384) * 64`.
fn freq_price_table() -> &'static [u16; 16385] {
    static TABLE: OnceLock<Box<[u16; 16385]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([0u16; 16385]);
        t[0] = (14u16 << PRICE_SHIFT) + 64;
        for f in 1..=16384usize {
            let bits = -((f as f64) / 16384.0).log2();
            t[f] = (bits * ((1u32 << PRICE_SHIFT) as f64)).round() as u16;
        }
        t
    })
}

/// Cached fixed-point bit prices derived from the live `DecoderModel`.
struct PriceTable {
    fp: &'static [u16; 16385],
    is_match_0: [[u16; 4]; 14],
    is_match_1: [[u16; 4]; 14],
    cmd: [[u16; 16]; 14],
    match_len: [[[u16; 331]; 4]; 7],
    rep_len: [[u16; 349]; 4],
    dist_d1: [[u16; 16]; 7],
    dist_d2: [[u16; 16]; 7],
}

impl PriceTable {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            fp: freq_price_table(),
            is_match_0: [[0; 4]; 14],
            is_match_1: [[0; 4]; 14],
            cmd: [[0; 16]; 14],
            match_len: [[[0; 331]; 4]; 7],
            rep_len: [[0; 349]; 4],
            dist_d1: [[0; 16]; 7],
            dist_d2: [[0; 16]; 7],
        })
    }

    #[inline(always)]
    fn cdf_sym_price(fp: &[u16; 16385], cdf: &Cdf16, sym: usize) -> u16 {
        let lo = if sym == 0 { 0 } else { cdf[sym - 1] };
        let hi = cdf[sym];
        fp[(hi - lo) as usize]
    }

    fn refresh(&mut self, m: &DecoderModel) {
        let fp = self.fp;
        for st in 0..14 {
            for ps in 0..4 {
                // In RansDecoder::decode_binary, `r < p` decodes `true` (is_match = 1)
                // and `r >= p` decodes `false` (is_match = 0, literal).
                let p = m.is_match[st][ps] as usize;
                self.is_match_0[st][ps] = fp[16384 - p];
                self.is_match_1[st][ps] = fp[p];
            }
            let mut prev = 0u16;
            for sym in 0..16 {
                let cur = m.cmd[st][sym];
                self.cmd[st][sym] = fp[(cur - prev) as usize];
                prev = cur;
            }
        }

        for cls in 0..7 {
            let mut prev1 = 0u16;
            let mut prev2 = 0u16;
            for sym in 0..16 {
                let c1 = m.dist_d1[cls][sym];
                self.dist_d1[cls][sym] = fp[(c1 - prev1) as usize];
                prev1 = c1;
                let c2 = m.dist_d2[cls][sym];
                self.dist_d2[cls][sym] = fp[(c2 - prev2) as usize];
                prev2 = c2;
            }
        }

        // Precompute length ladder prices for fresh matches (v in 0..=330)
        let mut m_esc10 = [0u16; 16];
        let mut m_esc14 = [0u16; 16];
        let mut m_r2 = [[0u16; 16]; 4];
        for sym in 0..16 {
            m_esc10[sym] = Self::cdf_sym_price(fp, &m.match_esc10, sym);
            m_esc14[sym] = Self::cdf_sym_price(fp, &m.match_esc14, sym);
            for ps in 0..4 {
                m_r2[ps][sym] = Self::cdf_sym_price(fp, &m.match_rung2[ps], sym);
            }
        }

        for cls in 0..7 {
            for ps in 0..4 {
                let mut s1p = [0u16; 16];
                let mut prev = 0u16;
                for sym in 0..16 {
                    let cur = m.match_s1[cls][ps][sym];
                    s1p[sym] = fp[(cur - prev) as usize];
                    prev = cur;
                }
                let tbl = &mut self.match_len[cls][ps];
                tbl[..10].copy_from_slice(&s1p[..10]);
                let p10 = s1p[10];
                for i in 0..16 {
                    tbl[10 + i] = p10 + m_esc10[i];
                }
                for (s1, &ps1) in s1p.iter().enumerate().take(14).skip(11) {
                    let base = 16 * s1 - 150;
                    for r2 in 0..16 {
                        tbl[base + r2] = ps1 + m_r2[ps][r2];
                    }
                }
                let p14 = s1p[14];
                for (e, &me) in m_esc14.iter().enumerate() {
                    let base = 16 * (e + 14) - 150;
                    let pe = p14 + me;
                    for r2 in 0..16 {
                        tbl[base + r2] = pe + m_r2[ps][r2];
                    }
                }
                tbl[330] = s1p[15];
            }
        }

        // Precompute repeat length prices (len in 2..=348; 2..=17 short, 18..=348 long ladder)
        let mut r_esc10 = [0u16; 16];
        let mut r_esc14 = [0u16; 16];
        let mut r_r2 = [[0u16; 16]; 4];
        for sym in 0..16 {
            r_esc10[sym] = Self::cdf_sym_price(fp, &m.rep_esc10, sym);
            r_esc14[sym] = Self::cdf_sym_price(fp, &m.rep_esc14, sym);
            for ps in 0..4 {
                r_r2[ps][sym] = Self::cdf_sym_price(fp, &m.rep_rung2[ps], sym);
            }
        }
        for ps in 0..4 {
            let tbl = &mut self.rep_len[ps];
            for i in 0..16 {
                tbl[2 + i] = Self::cdf_sym_price(fp, &m.rep_short[ps], i);
            }
            let mut s1p = [0u16; 16];
            for (sym, slot) in s1p.iter_mut().enumerate() {
                *slot = Self::cdf_sym_price(fp, &m.rep_s1[ps], sym);
            }
            tbl[18..28].copy_from_slice(&s1p[..10]);
            let p10 = s1p[10];
            for i in 0..16 {
                tbl[28 + i] = p10 + r_esc10[i];
            }
            for (s1, &ps1) in s1p.iter().enumerate().take(14).skip(11) {
                let base = 18 + 16 * s1 - 150;
                for r2 in 0..16 {
                    tbl[base + r2] = ps1 + r_r2[ps][r2];
                }
            }
            let p14 = s1p[14];
            for (e, &re) in r_esc14.iter().enumerate() {
                let base = 18 + 16 * (e + 14) - 150;
                let pe = p14 + re;
                for r2 in 0..16 {
                    tbl[base + r2] = pe + r_r2[ps][r2];
                }
            }
            tbl[348] = s1p[15];
        }
    }

    /// Exact literal price (including `is_match = 0`) using live `model` literal CDFs.
    #[inline(always)]
    fn literal_price(
        &self,
        model: &DecoderModel,
        work: &[u8],
        pos: usize,
        state: usize,
        rep0: usize,
    ) -> u32 {
        let pos_state = pos & 3;
        let byte = work[pos];
        let hi = (byte >> 4) as usize;
        let lo = (byte & 15) as usize;
        let p2 = (work[pos - 1] >> 6) as usize;
        let lam = LIT_LAM_CTX[state];
        let sym_cost = if lam < 3 {
            let mb = work[pos - rep0];
            let m_hi = (mb >> 4) as usize;
            let p_hi = Self::cdf_sym_price(self.fp, &model.lit_mat_hi[lam][p2][m_hi], hi) as u32;
            let p_lo = if hi == m_hi {
                Self::cdf_sym_price(self.fp, &model.lit_mat_lo[lam][(mb & 15) as usize], lo) as u32
            } else {
                Self::cdf_sym_price(self.fp, &model.lit_norm_lo[p2][pos_state][hi], lo) as u32
            };
            p_hi + p_lo
        } else {
            let p_hi = Self::cdf_sym_price(self.fp, &model.lit_norm_hi[p2][pos_state], hi) as u32;
            let p_lo =
                Self::cdf_sym_price(self.fp, &model.lit_norm_lo[p2][pos_state][hi], lo) as u32;
            p_hi + p_lo
        };
        (self.is_match_0[state][pos_state] as u32) + sym_cost
    }

    #[inline(always)]
    fn short_rep_price(&self, state: usize, pos_state: usize) -> u32 {
        (self.is_match_1[state][pos_state] as u32) + (self.cmd[state][7] as u32)
    }

    #[inline(always)]
    fn rep_price(&self, state: usize, pos_state: usize, slot: usize, len: usize) -> u32 {
        let cmd_sym = if len <= 17 { 8 + slot } else { 12 + slot };
        (self.is_match_1[state][pos_state] as u32)
            + (self.cmd[state][cmd_sym] as u32)
            + (self.rep_len[pos_state][len] as u32)
    }

    #[inline(always)]
    fn fresh_dist_base_price(&self, state: usize, pos_state: usize, dist: usize) -> (usize, u32) {
        let (class, d1, d2, nb, _) = decompose_distance(dist);
        let base = (self.is_match_1[state][pos_state] as u32)
            + (self.cmd[state][class] as u32)
            + (self.dist_d1[class][d1] as u32)
            + (self.dist_d2[class][d2] as u32)
            + (nb << PRICE_SHIFT);
        (class, base)
    }

    #[inline(always)]
    fn fresh_price(&self, state: usize, pos_state: usize, dist: usize, len: usize) -> u32 {
        let (class, base) = self.fresh_dist_base_price(state, pos_state, dist);
        base + (self.match_len[class][pos_state][len - 2] as u32)
    }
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

#[inline(always)]
fn promote_reps(reps: [u32; 4], slot: usize) -> [u32; 4] {
    match slot {
        0 => reps,
        1 => [reps[1], reps[0], reps[2], reps[3]],
        2 => [reps[2], reps[0], reps[1], reps[3]],
        3 => [reps[3], reps[0], reps[1], reps[2]],
        _ => unreachable!(),
    }
}

#[inline(always)]
fn next_state_match(s: usize) -> usize {
    if s < 9 { 9 } else { 12 }
}

#[inline(always)]
fn next_state_rep(s: usize) -> usize {
    if s < 9 { 10 } else { 13 }
}

#[inline(always)]
fn next_state_short_rep(s: usize) -> usize {
    if s < 9 { 11 } else { 13 }
}

#[inline(always)]
fn emit_block_header_delta(enc: &mut RansEncoder, model: &mut DecoderModel, block_len: usize) {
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
}

#[inline(always)]
fn emit_literal(enc: &mut RansEncoder, model: &mut DecoderModel, work: &[u8], pos: usize) {
    let pos_state = pos & 3;
    let state = model.state;
    enc.encode_binary(&mut model.is_match[state][pos_state], false);
    let byte = work[pos];
    let hi = (byte >> 4) as usize;
    let lo = (byte & 15) as usize;
    let p2 = (work[pos - 1] >> 6) as usize;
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
}

#[inline(always)]
fn emit_rep(
    enc: &mut RansEncoder,
    model: &mut DecoderModel,
    work: &[u8],
    pos: usize,
    slot: usize,
    len: usize,
) {
    let dist = model.reps[slot];
    debug_assert!(
        dist >= 1 && dist <= pos && work[pos - dist..pos - dist + len] == work[pos..pos + len],
        "INVALID REP at pos={pos} slot={slot} dist={dist} len={len}"
    );
    let pos_state = pos & 3;
    let state = model.state;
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
            enc,
            &mut model.rep_s1,
            &mut model.rep_esc10,
            &mut model.rep_rung2,
            &mut model.rep_esc14,
            pos_state,
            len - 18,
        );
        model.on_rep(slot);
    }
}

#[inline(always)]
fn emit_fresh(
    enc: &mut RansEncoder,
    model: &mut DecoderModel,
    work: &[u8],
    pos: usize,
    dist: usize,
    len: usize,
) {
    debug_assert!(
        dist >= 1 && dist <= pos && work[pos - dist..pos - dist + len] == work[pos..pos + len],
        "INVALID FRESH at pos={pos} dist={dist} len={len}"
    );
    let pos_state = pos & 3;
    let state = model.state;
    enc.encode_binary(&mut model.is_match[state][pos_state], true);
    let (class, d1, d2, nb, bval) = decompose_distance(dist);
    enc.encode_sym16(&mut model.cmd[state], class, 6);
    encode_length_ladder(
        enc,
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
}

/// Compact op encoded in each DP node.
#[derive(Debug, Clone, Copy)]
enum OptOp {
    Lit,
    ShortRep,
    Rep(u8),
    Fresh(u32),
}

/// Forward DP state at a byte offset within the current articulation-point window.
#[derive(Clone, Copy)]
struct OptNode {
    price: u32,
    state: u8,
    reps: [u32; 4],
    prev: u16,
    /// `0` => single op (`op1` spanning `prev..self`);
    /// `u16::MAX` => 2-op `Lit` at `prev` + `Rep0` spanning `prev+1..self` (len >= 1);
    /// `1..u16::MAX` => 3-op `op1` of length `mid_len` + `Lit` + `Rep0` spanning `prev+mid_len+1..self`.
    mid_len: u16,
    op1: OptOp,
}

impl OptNode {
    const EMPTY: Self = Self {
        price: PRICE_INF,
        state: 0,
        reps: [1; 4],
        prev: 0,
        mid_len: 0,
        op1: OptOp::Lit,
    };
}

/// Emitted token reconstructed from DP traceback.
#[derive(Clone, Copy)]
enum EmitTok {
    Lit,
    Rep { slot: u8, len: u16 },
    Fresh { dist: u32, len: u16 },
}

/// LZMA-style articulation-point optimal DP coded block encoder.
fn encode_coded_block_optimal(
    work: &[u8],
    block_start: usize,
    block_len: usize,
    model: &mut DecoderModel,
    mf: &mut Bt4MatchFinder,
    nice_len: usize,
) -> Vec<u8> {
    let mut enc = RansEncoder::with_capacity(block_len / 2 + 64);
    emit_block_header_delta(&mut enc, model, block_len);

    let coded_end = block_start + block_len - 32;
    let mut pos = block_start;

    if pos == 0 {
        enc.encode_bypass(work[0] as u32, 8);
        mf.skip(work, 0);
        pos = 1;
    }

    let mut pt = PriceTable::new_boxed();
    pt.refresh(model);
    let mut syms_since_refresh = 0usize;
    let mut total_syms = 0usize;

    let mut opt = vec![OptNode::EMPTY; OPT_BUF_LEN];
    let mut matches: Vec<(u16, u32)> = Vec::with_capacity(MAX_FRESH_MATCH_LEN + 4);
    let mut emitted_rev: Vec<EmitTok> = Vec::with_capacity(OPT_BUF_LEN);

    while pos < coded_end {
        let refresh_interval = if total_syms < 256 {
            16
        } else if total_syms < 1024 {
            32
        } else {
            PRICE_REFRESH_SYMS
        };
        if syms_since_refresh >= refresh_interval {
            pt.refresh(model);
            syms_since_refresh = 0;
        }

        let rem0 = coded_end - pos;
        let max_fresh0 = rem0.min(MAX_FRESH_MATCH_LEN);
        let max_rep0 = rem0.min(MAX_REP_MATCH_LEN);

        // Find fresh matches at `pos` (inserting `pos` into BT4).
        mf.find_matches(work, pos, max_fresh0, &mut matches);

        // Check all 4 repeat slots at `pos`.
        let mut best_rep_slot = 0usize;
        let mut best_rep_len = 0usize;
        let mut rep_lens = [0usize; 4];
        for slot in 0..4usize {
            let d = model.reps[slot];
            if d == 0 || d > pos || (slot > 0 && model.reps[..slot].contains(&d)) {
                continue;
            }
            let src = pos - d;
            if work[src] == work[pos] {
                let l = match_len(work, src, pos, max_rep0);
                rep_lens[slot] = l;
                if l > best_rep_len {
                    best_rep_len = l;
                    best_rep_slot = slot;
                }
            }
        }

        let longest_fresh = matches.last().map(|&(l, _)| l as usize).unwrap_or(0);

        // Fast-accept very long matches (>= nice_len) without spawning a DP window.
        if best_rep_len >= nice_len && best_rep_len >= longest_fresh {
            emit_rep(&mut enc, model, work, pos, best_rep_slot, best_rep_len);
            mf.skip_range(work, pos + 1, pos + best_rep_len);
            pos += best_rep_len;
            syms_since_refresh += 1;
            total_syms += 1;
            continue;
        }
        if longest_fresh >= nice_len {
            let (fl, fd) = *matches.last().unwrap();
            let fl = fl as usize;
            let fd = fd as usize;
            // Only fast-accept fresh if no rep is almost as long (within 2 bytes).
            if best_rep_len + 2 < fl {
                emit_fresh(&mut enc, model, work, pos, fd, fl);
                mf.skip_range(work, pos + 1, pos + fl);
                pos += fl;
                syms_since_refresh += 1;
                total_syms += 1;
                continue;
            }
        }

        // Fast-path when NO match of length >= 2 and no short-rep exists at `pos`: emit literal directly!
        if best_rep_len == 0 && longest_fresh < 2 {
            emit_literal(&mut enc, model, work, pos);
            pos += 1;
            syms_since_refresh += 1;
            total_syms += 1;
            continue;
        }

        // Initialize articulation-point DP window anchored at `win_start = pos`.
        let win_start = pos;
        let win_max_limit = (coded_end - win_start).min(OPT_BUF_LEN - 1);
        opt[0] = OptNode {
            price: 0,
            state: model.state as u8,
            reps: [
                model.reps[0] as u32,
                model.reps[1] as u32,
                model.reps[2] as u32,
                model.reps[3] as u32,
            ],
            prev: 0,
            mid_len: 0,
            op1: OptOp::Lit,
        };
        let mut len_end = 1usize;
        opt[1].price = PRICE_INF;
        let mut early_tail: Option<EmitTok> = None;

        let mut cur = 0usize;
        loop {
            let p = win_start + cur;
            let cur_price = opt[cur].price;
            let cur_state = opt[cur].state as usize;
            let cur_reps = opt[cur].reps;
            let pos_state = p & 3;
            let allow_extend = cur < OPT_SOFT_LIMIT;
            let max_target = if allow_extend {
                win_max_limit
            } else {
                len_end
            };
            let rem = max_target - cur;

            // Obtain matches for `cur` (`cur == 0` already called `mf.find_matches`).
            // Always query BT4 with full MAX_FRESH_MATCH_LEN so the binary tree invariant is never
            // truncated by DP window boundaries; the DP clamps emitted match lengths to `rem`.
            if cur > 0 {
                let mf_max = (coded_end - p).min(MAX_FRESH_MATCH_LEN);
                mf.find_matches(work, p, mf_max, &mut matches);

                // Early window break on long matches (>= nice_len) inside the DP that extend
                // significantly past any match already queued in the window.
                let cur_longest_fresh = matches.last().map(|&(l, _)| l as usize).unwrap_or(0);
                if cur_longest_fresh >= nice_len && cur + cur_longest_fresh > len_end + 16 {
                    let (fl, fd) = *matches.last().unwrap();
                    let fl = fl as usize;
                    let max_r = (coded_end - p).min(MAX_REP_MATCH_LEN);
                    let mut best_r_slot = 0usize;
                    let mut best_r_len = 0usize;
                    for (slot, &d32) in cur_reps.iter().enumerate() {
                        let d = d32 as usize;
                        if d > 0 && d <= p && work[p - d] == work[p] {
                            let rl = match_len(work, p - d, p, max_r);
                            if rl > best_r_len {
                                best_r_len = rl;
                                best_r_slot = slot;
                            }
                        }
                    }
                    if best_r_len + 2 >= fl {
                        early_tail = Some(EmitTok::Rep {
                            slot: best_r_slot as u8,
                            len: best_r_len as u16,
                        });
                    } else {
                        early_tail = Some(EmitTok::Fresh {
                            dist: fd,
                            len: fl as u16,
                        });
                    }
                    len_end = cur;
                    break;
                }
            }

            // Ensure opt slots up to any reachable end are initialized to PRICE_INF.
            let ensure_len = |opt: &mut [OptNode], len_end: &mut usize, target: usize| {
                if target > *len_end {
                    for slot in &mut opt[*len_end + 1..=target] {
                        slot.price = PRICE_INF;
                    }
                    *len_end = target;
                }
            };

            // 1. Literal (`cur -> cur + 1`) + compound `Lit + Rep0`
            let lit_cost = cur_price + pt.literal_price(model, work, p, cur_state, cur_reps[0] as usize);
            let lit_state = NEXT_STATE_LITERAL[cur_state];
            if cur < max_target {
                ensure_len(&mut opt, &mut len_end, cur + 1);
                if lit_cost < opt[cur + 1].price {
                    opt[cur + 1] = OptNode {
                        price: lit_cost,
                        state: lit_state as u8,
                        reps: cur_reps,
                        prev: cur as u16,
                        mid_len: 0,
                        op1: OptOp::Lit,
                    };
                }
                // Compound `Lit + Rep0(r)` (captures matching at cur+1 with cur's rep0 even if cur+1 is overwritten)
                let d0 = cur_reps[0] as usize;
                let p_next = p + 1;
                if cur + 2 <= max_target && d0 > 0 && d0 <= p_next && work[p_next - d0] == work[p_next] {
                    let r_max = (max_target - (cur + 1)).min(MAX_REP_MATCH_LEN);
                    let r_len = match_len(work, p_next - d0, p_next, r_max);
                    if r_len >= 1 {
                        let ps_next = p_next & 3;
                        ensure_len(&mut opt, &mut len_end, cur + 1 + r_len);
                        let sr_c = lit_cost + pt.short_rep_price(lit_state, ps_next);
                        if sr_c < opt[cur + 2].price {
                            opt[cur + 2] = OptNode {
                                price: sr_c,
                                state: next_state_short_rep(lit_state) as u8,
                                reps: cur_reps,
                                prev: cur as u16,
                                mid_len: u16::MAX,
                                op1: OptOp::Lit,
                            };
                        }
                        if r_len >= 2 {
                            let rep_st = next_state_rep(lit_state) as u8;
                            let base_r0_short = lit_cost
                                + (pt.is_match_1[lit_state][ps_next] as u32)
                                + (pt.cmd[lit_state][8] as u32);
                            let hi_s = r_len.min(17);
                            for (rl, &lp) in pt.rep_len[ps_next].iter().enumerate().take(hi_s + 1).skip(2) {
                                let c = base_r0_short + (lp as u32);
                                let target = cur + 1 + rl;
                                if c < opt[target].price {
                                    opt[target] = OptNode {
                                        price: c,
                                        state: rep_st,
                                        reps: cur_reps,
                                        prev: cur as u16,
                                        mid_len: u16::MAX,
                                        op1: OptOp::Lit,
                                    };
                                }
                            }
                            if r_len >= 18 {
                                let c = lit_cost + pt.rep_price(lit_state, ps_next, 0, r_len);
                                let target = cur + 1 + r_len;
                                if c < opt[target].price {
                                    opt[target] = OptNode {
                                        price: c,
                                        state: rep_st,
                                        reps: cur_reps,
                                        prev: cur as u16,
                                        mid_len: u16::MAX,
                                        op1: OptOp::Lit,
                                    };
                                }
                            }
                        }
                    }
                }
            }

            // 2. Short rep (`rep0 len=1`, `cur -> cur + 1`) & Repeat matches (`slot 0..4`, `len >= 2`)
            let max_rep = rem.min(MAX_REP_MATCH_LEN);
            for slot in 0..4usize {
                let d = cur_reps[slot] as usize;
                if d == 0 || d > p || (slot > 0 && cur_reps[..slot].contains(&(d as u32))) {
                    continue;
                }
                let src = p - d;
                if work[src] != work[p] {
                    continue;
                }
                let rlen = if cur == 0 {
                    rep_lens[slot].min(max_rep)
                } else {
                    match_len(work, src, p, max_rep)
                };
                if rlen == 0 {
                    continue;
                }
                if slot == 0 {
                    // Short rep (len = 1)
                    let sr_cost = cur_price + pt.short_rep_price(cur_state, pos_state);
                    if cur < max_target {
                        ensure_len(&mut opt, &mut len_end, cur + 1);
                        if sr_cost < opt[cur + 1].price {
                            opt[cur + 1] = OptNode {
                                price: sr_cost,
                                state: next_state_short_rep(cur_state) as u8,
                                reps: cur_reps,
                                prev: cur as u16,
                                mid_len: 0,
                                op1: OptOp::ShortRep,
                            };
                        }
                    }
                }
                if rlen >= 2 {
                    let target_max = cur + rlen;
                    ensure_len(&mut opt, &mut len_end, target_max);
                    let new_state = next_state_rep(cur_state) as u8;
                    let new_reps = promote_reps(cur_reps, slot);
                    let base_short = cur_price
                        + (pt.is_match_1[cur_state][pos_state] as u32)
                        + (pt.cmd[cur_state][8 + slot] as u32);
                    let base_long = cur_price
                        + (pt.is_match_1[cur_state][pos_state] as u32)
                        + (pt.cmd[cur_state][12 + slot] as u32);
                    let rlen_tbl = &pt.rep_len[pos_state];

                    let short_hi = rlen.min(17);
                    for (l, &lp) in rlen_tbl.iter().enumerate().take(short_hi + 1).skip(2) {
                        let c = base_short + (lp as u32);
                        let t = cur + l;
                        if c < opt[t].price {
                            opt[t] = OptNode {
                                price: c,
                                state: new_state,
                                reps: new_reps,
                                prev: cur as u16,
                                mid_len: 0,
                                op1: OptOp::Rep(slot as u8),
                            };
                        }
                    }
                    if rlen >= 18 {
                        for (l, &lp) in rlen_tbl.iter().enumerate().take(rlen + 1).skip(18) {
                            let c = base_long + (lp as u32);
                            let t = cur + l;
                            if c < opt[t].price {
                                opt[t] = OptNode {
                                    price: c,
                                    state: new_state,
                                    reps: new_reps,
                                    prev: cur as u16,
                                    mid_len: 0,
                                    op1: OptOp::Rep(slot as u8),
                                };
                            }
                        }
                    }

                    // Compound `Rep(slot, rlen) + Lit + Rep0(r2)`
                    if cur + rlen + 2 <= max_target {
                        let p2 = p + rlen + 1;
                        if work[p2 - d] == work[p2] {
                            let r2_max = (max_target - (cur + rlen + 1)).min(MAX_REP_MATCH_LEN);
                            let r2 = match_len(work, p2 - d, p2, r2_max);
                            if r2 >= 1 {
                                let rep_cost = if rlen <= 17 {
                                    base_short + (rlen_tbl[rlen] as u32)
                                } else {
                                    base_long + (rlen_tbl[rlen] as u32)
                                };
                                let st_after_rep = new_state as usize;
                                let mid_lit_cost = pt.literal_price(
                                    model,
                                    work,
                                    p + rlen,
                                    st_after_rep,
                                    d,
                                );
                                let st_after_lit = NEXT_STATE_LITERAL[st_after_rep];
                                let ps2 = p2 & 3;
                                let tail_cost = if r2 == 1 {
                                    pt.short_rep_price(st_after_lit, ps2)
                                } else {
                                    pt.rep_price(st_after_lit, ps2, 0, r2)
                                };
                                let total = rep_cost + mid_lit_cost + tail_cost;
                                let target = cur + rlen + 1 + r2;
                                ensure_len(&mut opt, &mut len_end, target);
                                if total < opt[target].price {
                                    let final_st = if r2 == 1 {
                                        next_state_short_rep(st_after_lit)
                                    } else {
                                        next_state_rep(st_after_lit)
                                    };
                                    opt[target] = OptNode {
                                        price: total,
                                        state: final_st as u8,
                                        reps: new_reps,
                                        prev: cur as u16,
                                        mid_len: rlen as u16,
                                        op1: OptOp::Rep(slot as u8),
                                    };
                                }
                            }
                        }
                    }
                }
            }

            // 3. Fresh matches from BT4 + Hash2 + Hash3
            if !matches.is_empty() {
                let longest = (matches.last().unwrap().0 as usize).min(rem);
                if longest >= 2 {
                    ensure_len(&mut opt, &mut len_end, cur + longest);
                    let new_state = next_state_match(cur_state) as u8;
                    let mut mi = 0usize;
                    let mut cur_dist = matches[0].1 as usize;
                    let (mut cur_class, mut dist_base) =
                        pt.fresh_dist_base_price(cur_state, pos_state, cur_dist);
                    let mut cur_m_len = (matches[0].0 as usize).min(longest);

                    for l in 2..=longest {
                        while l > cur_m_len {
                            mi += 1;
                            cur_m_len = (matches[mi].0 as usize).min(longest);
                            cur_dist = matches[mi].1 as usize;
                            let (c, b) = pt.fresh_dist_base_price(cur_state, pos_state, cur_dist);
                            cur_class = c;
                            dist_base = b;
                        }
                        let c = cur_price
                            + dist_base
                            + (pt.match_len[cur_class][pos_state][l - 2] as u32);
                        let t = cur + l;
                        if c < opt[t].price {
                            opt[t] = OptNode {
                                price: c,
                                state: new_state,
                                reps: [cur_dist as u32, cur_reps[0], cur_reps[1], cur_reps[2]],
                                prev: cur as u16,
                                mid_len: 0,
                                op1: OptOp::Fresh(cur_dist as u32),
                            };
                        }

                        // Compound `Fresh(cur_dist, l) + Lit + Rep0(r2)` at each match boundary `l == cur_m_len`
                        if l == cur_m_len && cur + l + 2 <= max_target {
                            let p2 = p + l + 1;
                            if work[p2 - cur_dist] == work[p2] {
                                let r2_max = (max_target - (cur + l + 1)).min(MAX_REP_MATCH_LEN);
                                let r2 = match_len(work, p2 - cur_dist, p2, r2_max);
                                if r2 >= 1 {
                                    let st_after_m = new_state as usize;
                                    let mid_lit_cost = pt.literal_price(
                                        model,
                                        work,
                                        p + l,
                                        st_after_m,
                                        cur_dist,
                                    );
                                    let st_after_lit = NEXT_STATE_LITERAL[st_after_m];
                                    let ps2 = p2 & 3;
                                    let tail_cost = if r2 == 1 {
                                        pt.short_rep_price(st_after_lit, ps2)
                                    } else {
                                        pt.rep_price(st_after_lit, ps2, 0, r2)
                                    };
                                    let total = c + mid_lit_cost + tail_cost;
                                    let target = cur + l + 1 + r2;
                                    ensure_len(&mut opt, &mut len_end, target);
                                    if total < opt[target].price {
                                        let final_st = if r2 == 1 {
                                            next_state_short_rep(st_after_lit)
                                        } else {
                                            next_state_rep(st_after_lit)
                                        };
                                        opt[target] = OptNode {
                                            price: total,
                                            state: final_st as u8,
                                            reps: [
                                                cur_dist as u32,
                                                cur_reps[0],
                                                cur_reps[1],
                                                cur_reps[2],
                                            ],
                                            prev: cur as u16,
                                            mid_len: l as u16,
                                            op1: OptOp::Fresh(cur_dist as u32),
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
            }

            cur += 1;
            if cur >= len_end {
                break;
            }
        }

        // Traceback from `len_end` back to `0` into `emitted_rev`, then emit in forward order.
        emitted_rev.clear();
        let mut t = len_end;
        while t > 0 {
            let node = opt[t];
            let prev = node.prev as usize;
            let span = t - prev;
            if node.mid_len == 0 {
                match node.op1 {
                    OptOp::Lit => emitted_rev.push(EmitTok::Lit),
                    OptOp::ShortRep => emitted_rev.push(EmitTok::Rep { slot: 0, len: 1 }),
                    OptOp::Rep(slot) => emitted_rev.push(EmitTok::Rep {
                        slot,
                        len: span as u16,
                    }),
                    OptOp::Fresh(dist) => emitted_rev.push(EmitTok::Fresh {
                        dist,
                        len: span as u16,
                    }),
                }
            } else if node.mid_len == u16::MAX {
                // `Lit` at prev, followed by `Rep0` of length `span - 1`
                let r_len = (span - 1) as u16;
                emitted_rev.push(EmitTok::Rep {
                    slot: 0,
                    len: r_len,
                });
                emitted_rev.push(EmitTok::Lit);
            } else {
                // `op1` of length `mid_len`, then `Lit`, then `Rep0` of length `span - mid_len - 1`
                let m_len = node.mid_len as usize;
                let r_len = (span - m_len - 1) as u16;
                emitted_rev.push(EmitTok::Rep {
                    slot: 0,
                    len: r_len,
                });
                emitted_rev.push(EmitTok::Lit);
                match node.op1 {
                    OptOp::Rep(slot) => emitted_rev.push(EmitTok::Rep {
                        slot,
                        len: m_len as u16,
                    }),
                    OptOp::Fresh(dist) => emitted_rev.push(EmitTok::Fresh {
                        dist,
                        len: m_len as u16,
                    }),
                    _ => unreachable!(),
                }
            }
            t = prev;
        }

        for &tok in emitted_rev.iter().rev() {
            match tok {
                EmitTok::Lit => {
                    emit_literal(&mut enc, model, work, pos);
                    pos += 1;
                }
                EmitTok::Rep { slot, len } => {
                    let l = len as usize;
                    emit_rep(&mut enc, model, work, pos, slot as usize, l);
                    pos += l;
                }
                EmitTok::Fresh { dist, len } => {
                    let l = len as usize;
                    emit_fresh(&mut enc, model, work, pos, dist as usize, l);
                    pos += l;
                }
            }
            syms_since_refresh += 1;
            total_syms += 1;
        }
        debug_assert_eq!(pos, win_start + len_end);

        if let Some(tail_tok) = early_tail {
            match tail_tok {
                EmitTok::Rep { slot, len } => {
                    let l = len as usize;
                    emit_rep(&mut enc, model, work, pos, slot as usize, l);
                    mf.skip_range(work, pos + 1, pos + l);
                    pos += l;
                }
                EmitTok::Fresh { dist, len } => {
                    let l = len as usize;
                    emit_fresh(&mut enc, model, work, pos, dist as usize, l);
                    mf.skip_range(work, pos + 1, pos + l);
                    pos += l;
                }
                EmitTok::Lit => unreachable!(),
            }
            syms_since_refresh += 1;
            total_syms += 1;
        }
    }

    // Advance match finder over the uncoded 32-byte tail so subsequent blocks can match into it.
    mf.skip_range(work, coded_end, block_start + block_len);

    let mut tail = [0u8; 32];
    tail.copy_from_slice(&work[coded_end..block_start + block_len]);
    enc.finish(&tail)
}

/// Faster greedy + optional 1-step lazy encoder using live `PriceTable` bit-cost scoring.
fn encode_coded_block_fast(
    work: &[u8],
    block_start: usize,
    block_len: usize,
    model: &mut DecoderModel,
    mf: &mut Bt4MatchFinder,
    lazy_matching: bool,
) -> Vec<u8> {
    let mut enc = RansEncoder::with_capacity(block_len / 2 + 64);
    emit_block_header_delta(&mut enc, model, block_len);

    let coded_end = block_start + block_len - 32;
    let mut pos = block_start;
    if pos == 0 {
        enc.encode_bypass(work[0] as u32, 8);
        mf.skip(work, 0);
        pos = 1;
    }

    let mut pt = PriceTable::new_boxed();
    pt.refresh(model);
    let mut syms = 0usize;
    let mut matches: Vec<(u16, u32)> = Vec::with_capacity(MAX_FRESH_MATCH_LEN + 4);
    let mut next_matches: Vec<(u16, u32)> = Vec::with_capacity(MAX_FRESH_MATCH_LEN + 4);

    let pick_best = |pt: &PriceTable,
                     model: &DecoderModel,
                     work: &[u8],
                     p: usize,
                     max_rem: usize,
                     cands: &[(u16, u32)]|
     -> (Option<EmitTok>, i32) {
        let st = model.state;
        let ps = p & 3;
        let lit_base = pt.literal_price(model, work, p, st, model.reps[0]) as i32;
        let mut best: Option<EmitTok> = None;
        let mut best_gain = 0i32;

        let max_rep = max_rem.min(MAX_REP_MATCH_LEN);
        for slot in 0..4usize {
            let d = model.reps[slot];
            if d == 0 || d > p || (slot > 0 && model.reps[..slot].contains(&d)) {
                continue;
            }
            if work[p - d] == work[p] {
                let l = match_len(work, p - d, p, max_rep);
                if slot == 0 && l == 1 {
                    let gain = lit_base - (pt.short_rep_price(st, ps) as i32);
                    if gain > best_gain {
                        best_gain = gain;
                        best = Some(EmitTok::Rep { slot: 0, len: 1 });
                    }
                } else if l >= 2 {
                    let gain = (l as i32) * 448 - (pt.rep_price(st, ps, slot, l) as i32);
                    if gain > best_gain {
                        best_gain = gain;
                        best = Some(EmitTok::Rep {
                            slot: slot as u8,
                            len: l as u16,
                        });
                    }
                }
            }
        }

        for &(ml, md) in cands {
            let l = (ml as usize).min(max_rem);
            if l < 2 {
                continue;
            }
            let gain = (l as i32) * 448 - (pt.fresh_price(st, ps, md as usize, l) as i32);
            if gain > best_gain {
                best_gain = gain;
                best = Some(EmitTok::Fresh {
                    dist: md,
                    len: l as u16,
                });
            }
        }
        (best, best_gain)
    };

    while pos < coded_end {
        if syms >= PRICE_REFRESH_SYMS {
            pt.refresh(model);
            syms = 0;
        }
        let rem = coded_end - pos;
        mf.find_matches(work, pos, rem.min(MAX_FRESH_MATCH_LEN), &mut matches);
        let (mut best, best_gain) = pick_best(&pt, model, work, pos, rem, &matches);

        let mut prefetched_next = false;
        if lazy_matching {
            if let Some(tok) = best {
                let blen = match tok {
                    EmitTok::Rep { len, .. } | EmitTok::Fresh { len, .. } => len as usize,
                    EmitTok::Lit => 1,
                };
                if blen < 32 && pos + 1 < coded_end {
                    let rem1 = coded_end - (pos + 1);
                    mf.find_matches(
                        work,
                        pos + 1,
                        rem1.min(MAX_FRESH_MATCH_LEN),
                        &mut next_matches,
                    );
                    prefetched_next = true;
                    let (_, next_gain) = pick_best(&pt, model, work, pos + 1, rem1, &next_matches);
                    if next_gain > best_gain + 384 {
                        best = None;
                    }
                }
            }
        }

        match best {
            None | Some(EmitTok::Lit) => {
                emit_literal(&mut enc, model, work, pos);
                pos += 1;
                syms += 1;
                if prefetched_next {
                    // `pos` was already inserted into BT4 by the lazy lookahead; consume `next_matches`!
                    let rem1 = coded_end - pos;
                    let (nb, _) = pick_best(&pt, model, work, pos, rem1, &next_matches);
                    match nb {
                        None | Some(EmitTok::Lit) => {
                            emit_literal(&mut enc, model, work, pos);
                            pos += 1;
                        }
                        Some(EmitTok::Rep { slot, len }) => {
                            let l = len as usize;
                            emit_rep(&mut enc, model, work, pos, slot as usize, l);
                            mf.skip_range(work, pos + 1, pos + l);
                            pos += l;
                        }
                        Some(EmitTok::Fresh { dist, len }) => {
                            let l = len as usize;
                            emit_fresh(&mut enc, model, work, pos, dist as usize, l);
                            mf.skip_range(work, pos + 1, pos + l);
                            pos += l;
                        }
                    }
                    syms += 1;
                }
            }
            Some(EmitTok::Rep { slot, len }) => {
                let l = len as usize;
                emit_rep(&mut enc, model, work, pos, slot as usize, l);
                let skip_start = if prefetched_next { pos + 2 } else { pos + 1 };
                mf.skip_range(work, skip_start, pos + l);
                pos += l;
                syms += 1;
            }
            Some(EmitTok::Fresh { dist, len }) => {
                let l = len as usize;
                emit_fresh(&mut enc, model, work, pos, dist as usize, l);
                let skip_start = if prefetched_next { pos + 2 } else { pos + 1 };
                mf.skip_range(work, skip_start, pos + l);
                pos += l;
                syms += 1;
            }
        }
    }

    mf.skip_range(work, coded_end, block_start + block_len);
    let mut tail = [0u8; 32];
    tail.copy_from_slice(&work[coded_end..block_start + block_len]);
    enc.finish(&tail)
}

#[inline(always)]
fn match_len(data: &[u8], a: usize, b: usize, max_len: usize) -> usize {
    let mut l = 0usize;
    while l + 8 <= max_len && data[a + l..a + l + 8] == data[b + l..b + l + 8] {
        l += 8;
    }
    while l < max_len && data[a + l] == data[b + l] {
        l += 1;
    }
    l
}

/// Binary-Tree 4-byte (`BT4`) + 2-byte/3-byte near-match LZ77 match finder.
///
/// Scales hash tables dynamically to `input_len.min(window_size)` so small inputs
/// allocate only a few KiB while multi-MiB inputs get 1M-bucket BT4 + 4-step 3-byte chain coverage.
struct Bt4MatchFinder {
    head2: Vec<u32>,
    head3: Vec<u32>,
    prev3: Vec<u32>,
    head4: Vec<u32>,
    son: Vec<u32>,
    h2_shift: u32,
    h3_shift: u32,
    h4_shift: u32,
    h2_direct: bool,
    window_size: usize,
    mask: usize,
    mask3: usize,
    max_depth: usize,
}

const NIL: u32 = u32::MAX;

impl Bt4MatchFinder {
    fn new(input_len: usize, window_size: usize, max_depth: usize) -> Self {
        let cap = input_len
            .min(window_size.saturating_add(1))
            .next_power_of_two()
            .max(64);
        let cap_bits = cap.trailing_zeros();
        let h4_bits = cap_bits.clamp(10, 20);
        let h3_bits = cap_bits.clamp(10, 17);
        let h2_bits = cap_bits.clamp(10, 16);
        let cap3 = cap.min(262_144);

        Self {
            head2: vec![NIL; 1 << h2_bits],
            head3: vec![NIL; 1 << h3_bits],
            prev3: vec![NIL; cap3],
            head4: vec![NIL; 1 << h4_bits],
            son: vec![NIL; cap * 2],
            h2_shift: 32 - h2_bits,
            h3_shift: 32 - h3_bits,
            h4_shift: 32 - h4_bits,
            h2_direct: h2_bits == 16,
            window_size,
            mask: cap - 1,
            mask3: cap3 - 1,
            max_depth,
        }
    }

    #[inline(always)]
    fn hash2(&self, data: &[u8], pos: usize) -> usize {
        let v = (data[pos] as u32) | ((data[pos + 1] as u32) << 8);
        if self.h2_direct {
            v as usize
        } else {
            (v.wrapping_mul(2654435761) >> self.h2_shift) as usize
        }
    }

    #[inline(always)]
    fn hash3(&self, data: &[u8], pos: usize) -> usize {
        let v = (data[pos] as u32) | ((data[pos + 1] as u32) << 8) | ((data[pos + 2] as u32) << 16);
        (v.wrapping_mul(2654435761) >> self.h3_shift) as usize
    }

    #[inline(always)]
    fn hash4(&self, data: &[u8], pos: usize) -> usize {
        let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        (v.wrapping_mul(2654435761) >> self.h4_shift) as usize
    }

    /// Find all strictly-longer (shortest-distance-per-length) matches at `pos` AND insert `pos`
    /// into the 2-byte, 3-byte, and BT4 tables.
    fn find_matches(
        &mut self,
        data: &[u8],
        pos: usize,
        max_len: usize,
        out: &mut Vec<(u16, u32)>,
    ) {
        out.clear();
        if max_len < 2 || pos + 2 > data.len() {
            return;
        }

        let min_pos = pos.saturating_sub(self.window_size);
        let mut best_len = 1usize;

        // 1. 2-byte near match (class 0 & near class 1: dist <= 4096)
        let h2 = self.hash2(data, pos);
        let c2 = self.head2[h2];
        self.head2[h2] = pos as u32;
        if c2 != NIL {
            let cp = c2 as usize;
            if cp < pos && cp >= min_pos {
                let dist = pos - cp;
                if dist <= 4096 && data[cp] == data[pos] && data[cp + 1] == data[pos + 1] {
                    let l = 2 + match_len(data, cp + 2, pos + 2, max_len - 2);
                    out.push((l as u16, dist as u32));
                    best_len = l;
                }
            }
        }

        if pos + 3 > data.len() {
            return;
        }

        // 2. 3-byte match via short 4-step hash chain (finds closest 3-byte match across collisions)
        let h3 = self.hash3(data, pos);
        let mut c3 = self.head3[h3];
        self.prev3[pos & self.mask3] = c3;
        self.head3[h3] = pos as u32;
        if max_len >= 3 {
            let min_pos3 = pos.saturating_sub(self.window_size.min(self.mask3));
            let mut steps3 = 0usize;
            while c3 != NIL && steps3 < 8 {
                let cp = c3 as usize;
                if cp >= pos || cp < min_pos {
                    break;
                }
                if data[cp..cp + 3] == data[pos..pos + 3] {
                    let dist = pos - cp;
                    let l = 3 + match_len(data, cp + 3, pos + 3, max_len - 3);
                    if l > best_len {
                        out.push((l as u16, dist as u32));
                        best_len = l;
                    } else if l == best_len {
                        if let Some(last) = out.last_mut() {
                            if (dist as u32) < last.1 {
                                last.1 = dist as u32;
                            }
                        }
                    }
                    // Found closest valid 3-byte match; BT4 handles >= 4-byte deeper search.
                    break;
                }
                if cp < min_pos3 {
                    break;
                }
                let next3 = self.prev3[cp & self.mask3];
                if next3 >= c3 {
                    break;
                }
                c3 = next3;
                steps3 += 1;
            }
        }

        if pos + 4 > data.len() {
            return;
        }

        // 3. BT4 binary-tree search + insertion
        // Always compare up to `tree_max` (full MAX_FRESH_MATCH_LEN) to preserve the BST ordering
        // invariant across all nodes in the bucket, even when `max_len` is smaller near block end.
        let h4 = self.hash4(data, pos);
        let mut cur = self.head4[h4];
        self.head4[h4] = pos as u32;

        let mut ptr_less = (pos & self.mask) * 2;
        let mut ptr_greater = ptr_less + 1;
        let mut len_less = 0usize;
        let mut len_greater = 0usize;
        let mut depth = self.max_depth;
        let tree_max = (data.len() - pos).min(MAX_FRESH_MATCH_LEN);

        while cur != NIL && depth > 0 {
            let cp = cur as usize;
            if cp >= pos || cp < min_pos {
                break;
            }
            depth -= 1;

            let mut l = len_less.min(len_greater);
            if l < tree_max && data[cp + l] == data[pos + l] {
                l += 1;
                while l + 8 <= tree_max && data[cp + l..cp + l + 8] == data[pos + l..pos + l + 8] {
                    l += 8;
                }
                while l < tree_max && data[cp + l] == data[pos + l] {
                    l += 1;
                }
            }

            let emit_l = l.min(max_len);
            if emit_l > best_len && emit_l >= 4 {
                let dist = (pos - cp) as u32;
                out.push((emit_l as u16, dist));
                best_len = emit_l;
            } else if emit_l == best_len && emit_l >= 4 {
                let dist = (pos - cp) as u32;
                if let Some(last) = out.last_mut() {
                    if dist < last.1 {
                        last.1 = dist;
                    }
                }
            }

            let cslot = (cp & self.mask) * 2;
            if l == tree_max {
                self.son[ptr_less] = self.son[cslot];
                self.son[ptr_greater] = self.son[cslot + 1];
                return;
            }
            if data[cp + l] < data[pos + l] {
                self.son[ptr_less] = cur;
                ptr_less = cslot + 1;
                cur = self.son[ptr_less];
                len_less = l;
            } else {
                self.son[ptr_greater] = cur;
                ptr_greater = cslot;
                cur = self.son[ptr_greater];
                len_greater = l;
            }
        }

        self.son[ptr_less] = NIL;
        self.son[ptr_greater] = NIL;
    }

    /// Insert `pos` into hash2/hash3/BT4 without collecting matches (capped depth for speed).
    fn skip(&mut self, data: &[u8], pos: usize) {
        if pos + 2 <= data.len() {
            let h2 = self.hash2(data, pos);
            self.head2[h2] = pos as u32;
        }
        if pos + 3 <= data.len() {
            let h3 = self.hash3(data, pos);
            let old3 = self.head3[h3];
            self.prev3[pos & self.mask3] = old3;
            self.head3[h3] = pos as u32;
        }
        if pos + 4 > data.len() {
            return;
        }
        let max_len = (data.len() - pos).min(MAX_FRESH_MATCH_LEN);
        let min_pos = pos.saturating_sub(self.window_size);
        let h4 = self.hash4(data, pos);
        let mut cur = self.head4[h4];
        self.head4[h4] = pos as u32;

        let mut ptr_less = (pos & self.mask) * 2;
        let mut ptr_greater = ptr_less + 1;
        let mut len_less = 0usize;
        let mut len_greater = 0usize;
        let mut depth = self.max_depth.min(16);

        while cur != NIL && depth > 0 {
            let cp = cur as usize;
            if cp >= pos || cp < min_pos {
                break;
            }
            depth -= 1;

            let mut l = len_less.min(len_greater);
            if l < max_len && data[cp + l] == data[pos + l] {
                l += 1;
                while l + 8 <= max_len && data[cp + l..cp + l + 8] == data[pos + l..pos + l + 8] {
                    l += 8;
                }
                while l < max_len && data[cp + l] == data[pos + l] {
                    l += 1;
                }
            }
            let cslot = (cp & self.mask) * 2;
            if l == max_len {
                self.son[ptr_less] = self.son[cslot];
                self.son[ptr_greater] = self.son[cslot + 1];
                return;
            }
            if data[cp + l] < data[pos + l] {
                self.son[ptr_less] = cur;
                ptr_less = cslot + 1;
                cur = self.son[ptr_less];
                len_less = l;
            } else {
                self.son[ptr_greater] = cur;
                ptr_greater = cslot;
                cur = self.son[ptr_greater];
                len_greater = l;
            }
        }
        self.son[ptr_less] = NIL;
        self.son[ptr_greater] = NIL;
    }

    fn skip_range(&mut self, data: &[u8], start: usize, end: usize) {
        if start >= end {
            return;
        }
        let span = end - start;
        // Skip interior only for huge constant runs (e.g. >128B of 0x00) or massive raw blocks.
        if span > 128 && start + 16 < end {
            let b0 = data[start];
            let looks_const = data[start..start + 16].iter().all(|&b| b == b0)
                && data[end - 16..end].iter().all(|&b| b == b0);
            if looks_const || span > 65_536 {
                for p in start..(start + 16).min(end) {
                    self.skip(data, p);
                }
                for p in end.saturating_sub(16)..end {
                    self.skip(data, p);
                }
                return;
            }
        }
        for p in start..end {
            self.skip(data, p);
        }
    }
}
