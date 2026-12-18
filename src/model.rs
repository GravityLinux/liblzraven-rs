// SPDX-License-Identifier: GPL-2.0-or-later
//! Persistent LZRAVEN adaptive probability model, 14-state DFA, and repeat-distance slots.
//!
//! Layout and table semantics verified independently via clean-room black-box probing
//! against macOS's public `<compression.h>` (`COMPRESSION_LZRAVEN`, `0xD05`), referencing
//! `SPEC.md` (`anat0m1a/liblzraven`) for high-level architecture.

use crate::rans::{Cdf16, UNIFORM_CDF};

/// Literal-after-match context class per state (`0..=4`), matching `RavGetLitLamContext.lut`.
///
/// - `0..=2`: matched literal path (3 separate `matched_hi` + `matched_lo` banks, rate 6)
/// - `3..=4`: normal literal path (shared `normal_hi` + `normal_lo`, rate 7)
pub const LIT_LAM_CTX: [usize; 14] = [4, 3, 3, 2, 1, 2, 1, 2, 1, 0, 0, 0, 0, 0];

/// State transition on decoding a literal (`cmd == 16`).
pub const NEXT_STATE_LITERAL: [usize; 14] = [0, 0, 0, 1, 3, 1, 5, 2, 7, 4, 6, 8, 4, 6];

/// Initial command frequency counts (scaled x256) for literal states (`0..=8`).
const LIT_STATE_COUNT: [u16; 16] = [17, 1, 1, 1, 1, 1, 1, 17, 17, 1, 1, 1, 1, 1, 1, 1];

/// Initial command frequency counts (scaled x256) for match states (`9..=13`).
const MAT_STATE_COUNT: [u16; 16] = [17, 17, 17, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];

const fn make_cdf_from_counts(counts: [u16; 16]) -> Cdf16 {
    let mut cdf = [0u16; 16];
    let mut sum = 0u16;
    let mut i = 0;
    while i < 16 {
        sum += counts[i] * 256;
        cdf[i] = sum;
        i += 1;
    }
    cdf
}

const LIT_CMD_CDF_INIT: Cdf16 = make_cdf_from_counts(LIT_STATE_COUNT);
const MAT_CMD_CDF_INIT: Cdf16 = make_cdf_from_counts(MAT_STATE_COUNT);

/// Complete persistent LZRAVEN decoder state (~19 KiB; persists across all blocks in a stream).
///
/// Total adaptive contexts:
/// - 56 binary probabilities (`is_match[14][4]`)
/// - 14 command CDFs (`cmd[14]`)
/// - 512 literal CDFs (`lit_mat_hi[3][4][16]` = 192, `lit_mat_lo[3][16]` = 48,
///   `lit_norm_hi[4][4]` = 16, `lit_norm_lo[4][4][16]` = 256)
/// - 62 length & distance CDFs (`rep_short[4]` = 4, `match_s1[7][4]` = 28,
///   `match_esc10` = 1, `match_rung2[4]` = 4, `match_esc14` = 1, `rep_s1[4]` = 4,
///   `rep_esc10` = 1, `rep_rung2[4]` = 4, `rep_esc14` = 1, `dist_d1[7]` = 7, `dist_d2[7]` = 7)
///
/// Total 16-ary CDFs = 14 + 512 + 62 = 588.
#[derive(Clone)]
pub struct DecoderModel {
    pub is_match: [[u16; 4]; 14],
    pub cmd: [Cdf16; 14],

    // 512 literal CDFs
    pub lit_mat_hi: [[[Cdf16; 16]; 4]; 3],
    pub lit_mat_lo: [[Cdf16; 16]; 3],
    pub lit_norm_hi: [[Cdf16; 4]; 4],
    pub lit_norm_lo: [[[Cdf16; 16]; 4]; 4],

    // 62 length & distance CDFs
    pub rep_short: [Cdf16; 4],
    pub match_s1: [[Cdf16; 4]; 7],
    pub match_esc10: Cdf16,
    pub match_rung2: [Cdf16; 4],
    pub match_esc14: Cdf16,
    pub rep_s1: [Cdf16; 4],
    pub rep_esc10: Cdf16,
    pub rep_rung2: [Cdf16; 4],
    pub rep_esc14: Cdf16,
    pub dist_d1: [Cdf16; 7],
    pub dist_d2: [Cdf16; 7],

    pub state: usize,
    pub reps: [usize; 4],
    pub prev_block_len: usize,
}

impl DecoderModel {
    /// Allocate and initialize a fresh decoder model on the heap (avoiding large stack frames).
    pub fn new_boxed() -> Box<Self> {
        let mut cmd = [LIT_CMD_CDF_INIT; 14];
        for c in &mut cmd[9..14] {
            *c = MAT_CMD_CDF_INIT;
        }
        Box::new(Self {
            is_match: [[8192u16; 4]; 14],
            cmd,
            lit_mat_hi: [[[UNIFORM_CDF; 16]; 4]; 3],
            lit_mat_lo: [[UNIFORM_CDF; 16]; 3],
            lit_norm_hi: [[UNIFORM_CDF; 4]; 4],
            lit_norm_lo: [[[UNIFORM_CDF; 16]; 4]; 4],
            rep_short: [UNIFORM_CDF; 4],
            match_s1: [[UNIFORM_CDF; 4]; 7],
            match_esc10: UNIFORM_CDF,
            match_rung2: [UNIFORM_CDF; 4],
            match_esc14: UNIFORM_CDF,
            rep_s1: [UNIFORM_CDF; 4],
            rep_esc10: UNIFORM_CDF,
            rep_rung2: [UNIFORM_CDF; 4],
            rep_esc14: UNIFORM_CDF,
            dist_d1: [UNIFORM_CDF; 7],
            dist_d2: [UNIFORM_CDF; 7],
            state: 0,
            reps: [1, 1, 1, 1],
            prev_block_len: 0,
        })
    }

    #[inline(always)]
    pub fn on_literal(&mut self) {
        self.state = NEXT_STATE_LITERAL[self.state];
    }

    #[inline(always)]
    pub fn on_fresh_match(&mut self, dist: usize) {
        self.reps = [dist, self.reps[0], self.reps[1], self.reps[2]];
        self.state = if self.state < 9 { 9 } else { 12 };
    }

    #[inline(always)]
    pub fn on_short_rep(&mut self) {
        self.state = if self.state < 9 { 11 } else { 13 };
    }

    #[inline(always)]
    pub fn on_rep(&mut self, slot: usize) -> usize {
        let dist = self.reps[slot];
        match slot {
            0 => {}
            1 => {
                self.reps[1] = self.reps[0];
                self.reps[0] = dist;
            }
            2 => {
                self.reps[2] = self.reps[1];
                self.reps[1] = self.reps[0];
                self.reps[0] = dist;
            }
            3 => {
                self.reps[3] = self.reps[2];
                self.reps[2] = self.reps[1];
                self.reps[1] = self.reps[0];
                self.reps[0] = dist;
            }
            _ => unreachable!(),
        }
        self.state = if self.state < 9 { 10 } else { 13 };
        dist
    }
}
