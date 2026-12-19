// SPDX-License-Identifier: GPL-2.0-or-later
//! Core LZRAVEN (`COMPRESSION_LZRAVEN`, `0xD05`) stream decoder.

use crate::bcj::{apply_inverse_bcj, FLAG_BCJ_ARM64, FLAG_BCJ_X86};
use crate::error::Error;
use crate::model::{DecoderModel, LIT_LAM_CTX};
use crate::rans::{Cdf16, RansDecoder};

/// LZRAVEN stream magic (`2B 00 CA EC` on disk, little-endian `0xECCA002B`).
pub const LZRAVEN_MAGIC: u32 = 0xECCA_002B;

/// Block flag bit indicating a raw (uncompressed / stored) block.
pub const FLAG_RAW: u16 = 0x001;

/// Minimum coded block uncompressed size (32B coded minimum + 32B uncoded rANS tail).
pub const MIN_CODED_BLOCK_LEN: usize = 64;

/// Maximum coded block uncompressed size (512 KiB).
pub const MAX_BLOCK_LEN: usize = 512 * 1024;

/// Metadata for a single block inside an LZRAVEN stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockHeaderInfo {
    pub index: usize,
    pub payload_offset: usize,
    pub payload_size: usize,
    pub flags: u16,
}

impl BlockHeaderInfo {
    pub fn is_raw(&self) -> bool {
        (self.flags & FLAG_RAW) != 0
    }
    pub fn has_arm64_bcj(&self) -> bool {
        (self.flags & FLAG_BCJ_ARM64) != 0
    }
    pub fn has_x86_bcj(&self) -> bool {
        (self.flags & FLAG_BCJ_X86) != 0
    }
    pub fn arm64_phase(&self) -> u8 {
        ((self.flags >> 10) & 3) as u8
    }
}

/// Metadata parsed from an LZRAVEN stream header and block framing.
#[derive(Debug, Clone)]
pub struct StreamInfo {
    pub magic: u32,
    pub dict_index: u8,
    pub quantized_dict_size: u64,
    pub blocks: Vec<BlockHeaderInfo>,
    pub consumed_bytes: usize,
}

/// Convert the 6-bit quantized dictionary index in stream header `params[31:26]` to bytes.
pub const fn quantized_dict_size(dict_index: u8) -> u64 {
    let idx = (dict_index & 0x3F) as u64;
    (4 + (idx & 3)) << (14 + (idx >> 2))
}

/// Inspect an LZRAVEN stream's header and block framing without decompressing payloads.
pub fn inspect_stream(input: &[u8]) -> Result<StreamInfo, Error> {
    let (dict_index, mut off) = parse_stream_header(input)?;
    let mut blocks = Vec::new();
    let mut terminated = false;

    while off + 4 <= input.len() {
        let bhdr = u32::from_le_bytes([input[off], input[off + 1], input[off + 2], input[off + 3]]);
        off += 4;
        if bhdr == 0 {
            terminated = true;
            break;
        }
        let payload_size = (bhdr >> 12) as usize;
        let flags = (bhdr & 0xFFF) as u16;
        let avail = input.len() - off;
        if payload_size > avail {
            return Err(Error::TruncatedBlock {
                block_index: blocks.len(),
                needed: payload_size,
                available: avail,
            });
        }
        blocks.push(BlockHeaderInfo {
            index: blocks.len(),
            payload_offset: off,
            payload_size,
            flags,
        });
        off += payload_size;
    }

    if !terminated {
        return Err(Error::MissingTerminator);
    }

    Ok(StreamInfo {
        magic: LZRAVEN_MAGIC,
        dict_index,
        quantized_dict_size: quantized_dict_size(dict_index),
        blocks,
        consumed_bytes: off,
    })
}

/// Options controlling LZRAVEN stream decoding.
#[derive(Debug, Clone, Copy)]
pub struct DecodeOptions {
    /// Maximum allowed output bytes (`usize::MAX` for unbounded).
    pub max_output: usize,
    /// Require every rANS state to drain to `state >> 32 == 1` at end of block (default: `true`).
    pub strict_tail_invariant: bool,
    /// Stop decoding once at least `prefix_stop_at` output bytes have been produced
    /// (allowing truncated streams when probing leading blocks, e.g. HTTP Range prefix reads).
    pub prefix_stop_at: Option<usize>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            max_output: usize::MAX,
            strict_tail_invariant: true,
            prefix_stop_at: None,
        }
    }
}

/// Decode a complete LZRAVEN stream into a newly allocated `Vec<u8>`.
pub fn decode(input: &[u8]) -> Result<Vec<u8>, Error> {
    decode_with_options(input, DecodeOptions::default())
}

/// Decode a complete LZRAVEN stream, rejecting if decoded output exceeds `max_output` bytes.
pub fn decode_with_limit(input: &[u8], max_output: usize) -> Result<Vec<u8>, Error> {
    decode_with_options(
        input,
        DecodeOptions {
            max_output,
            ..DecodeOptions::default()
        },
    )
}

/// Decode a complete LZRAVEN stream directly into a caller-provided slice, returning bytes written.
pub fn decode_into(input: &[u8], output: &mut [u8]) -> Result<usize, Error> {
    let mut out = Vec::with_capacity(output.len().min(MAX_BLOCK_LEN));
    decode_into_vec(
        input,
        &mut out,
        DecodeOptions {
            max_output: output.len(),
            ..DecodeOptions::default()
        },
    )?;
    output[..out.len()].copy_from_slice(&out);
    Ok(out.len())
}

/// Decode only enough leading blocks of an LZRAVEN stream (which may be truncated after the
/// needed block(s)) to recover up to `max_output` bytes of plaintext.
///
/// Inverse BCJ filters are applied to the decoded blocks before truncating to `max_output`.
/// This is designed for partial HTTP-Range probing of `pbzm` chunks (e.g., reading the first
/// YAA path inside an 8 MiB chunk after downloading only its first block).
pub fn decode_prefix(input: &[u8], max_output: usize) -> Result<Vec<u8>, Error> {
    if max_output == 0 {
        return Ok(Vec::new());
    }
    let mut out = decode_with_options(
        input,
        DecodeOptions {
            max_output: max_output.saturating_add(MAX_BLOCK_LEN),
            strict_tail_invariant: true,
            prefix_stop_at: Some(max_output),
        },
    )?;
    if out.len() > max_output {
        out.truncate(max_output);
    }
    Ok(out)
}

/// Decode an LZRAVEN stream with explicit [`DecodeOptions`].
pub fn decode_with_options(input: &[u8], opts: DecodeOptions) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    decode_into_vec(input, &mut out, opts)?;
    Ok(out)
}

fn parse_stream_header(input: &[u8]) -> Result<(u8, usize), Error> {
    if input.len() < 8 {
        return Err(Error::TruncatedStream);
    }
    let magic = u32::from_le_bytes([input[0], input[1], input[2], input[3]]);
    if magic != LZRAVEN_MAGIC {
        return Err(Error::InvalidMagic(magic));
    }
    let params = u32::from_le_bytes([input[4], input[5], input[6], input[7]]);
    if (params & 0x03FF_FFFF) != 0 {
        return Err(Error::InvalidHeaderParams(params));
    }
    let dict_index = (params >> 26) as u8;
    Ok((dict_index, 8))
}

#[inline(always)]
fn decode_length_ladder(
    dec: &mut RansDecoder<'_>,
    s1_cdfs: &mut [Cdf16; 4],
    esc10: &mut Cdf16,
    rung2_cdfs: &mut [Cdf16; 4],
    esc14: &mut Cdf16,
    pos_state: usize,
) -> Result<usize, Error> {
    let s1 = dec.decode_sym16(&mut s1_cdfs[pos_state], 6)?;
    let v = match s1 {
        0..=9 => s1,
        10 => 10 + dec.decode_sym16(esc10, 6)?,
        11..=13 => 16 * s1 + dec.decode_sym16(&mut rung2_cdfs[pos_state], 6)? - 150,
        14 => {
            let e = dec.decode_sym16(esc14, 6)?;
            let r2 = dec.decode_sym16(&mut rung2_cdfs[pos_state], 6)?;
            16 * (e + 14) + r2 - 150
        }
        15 => 330,
        _ => unreachable!(),
    };
    Ok(v)
}

fn decode_into_vec(input: &[u8], out: &mut Vec<u8>, opts: DecodeOptions) -> Result<(), Error> {
    let (_dict_index, mut off) = parse_stream_header(input)?;
    if opts.prefix_stop_at.is_none() && input.len() < 12 {
        return Err(Error::TruncatedStream);
    }

    let mut model = DecoderModel::new_boxed();
    let mut bcj_blocks: Vec<(usize, usize, u16)> = Vec::new();
    let mut block_index = 0usize;
    let mut terminated = false;

    while off + 4 <= input.len() {
        let bhdr = u32::from_le_bytes([input[off], input[off + 1], input[off + 2], input[off + 3]]);
        off += 4;
        if bhdr == 0 {
            terminated = true;
            break;
        }
        let payload_size = (bhdr >> 12) as usize;
        let flags = (bhdr & 0xFFF) as u16;
        let avail = input.len() - off;
        if payload_size > avail {
            if opts.prefix_stop_at.is_some() && !out.is_empty() {
                terminated = true;
                break;
            }
            return Err(Error::TruncatedBlock {
                block_index,
                needed: payload_size,
                available: avail,
            });
        }
        let payload = &input[off..off + payload_size];
        off += payload_size;

        let block_start = out.len();
        let block_len: usize;

        if (flags & FLAG_RAW) != 0 {
            block_len = payload.len();
            let new_len = block_start
                .checked_add(block_len)
                .ok_or(Error::OutputLimitExceeded {
                    needed: usize::MAX,
                    limit: opts.max_output,
                })?;
            if new_len > opts.max_output {
                return Err(Error::OutputLimitExceeded {
                    needed: new_len,
                    limit: opts.max_output,
                });
            }
            out.extend_from_slice(payload);
        } else {
            let mut dec = RansDecoder::new(payload, block_index)?;

            // Block length delta (zigzag-coded relative to previous coded block length)
            let nb = dec.decode_bypass(5)?;
            let delta: i64 = if nb == 0 {
                0
            } else if nb > 24 {
                return Err(Error::InvalidBlockLength {
                    block_index,
                    block_len: -1,
                });
            } else {
                let raw_v = (1u64 << nb) | (dec.decode_bypass(nb)? as u64);
                let mag = (raw_v >> 1) as i64;
                if (raw_v & 1) != 0 { mag } else { -mag }
            };

            let block_len_i64 = (model.prev_block_len as i64).saturating_add(delta);
            if block_len_i64 < (MIN_CODED_BLOCK_LEN as i64)
                || block_len_i64 > (MAX_BLOCK_LEN as i64)
            {
                return Err(Error::InvalidBlockLength {
                    block_index,
                    block_len: block_len_i64,
                });
            }
            block_len = block_len_i64 as usize;
            model.prev_block_len = block_len;

            let new_len = block_start
                .checked_add(block_len)
                .ok_or(Error::OutputLimitExceeded {
                    needed: usize::MAX,
                    limit: opts.max_output,
                })?;
            if new_len > opts.max_output {
                return Err(Error::OutputLimitExceeded {
                    needed: new_len,
                    limit: opts.max_output,
                });
            }
            out.reserve(block_len);

            let coded_end = block_start + block_len - 32;

            // At stream position 0, the very first byte is a raw 8-bit bypass literal.
            if out.is_empty() {
                let first_byte = dec.decode_bypass(8)? as u8;
                out.push(first_byte);
            }

            while out.len() < coded_end {
                let pos = out.len();
                let pos_state = pos & 3;
                let state = model.state;

                if !dec.decode_binary(&mut model.is_match[state][pos_state])? {
                    // Literal byte (two 4-bit nibbles)
                    let prev_b = out[pos - 1];
                    let p2 = (prev_b >> 6) as usize;
                    let lam = LIT_LAM_CTX[state];
                    let (hi, lo) = if lam < 3 {
                        let rep0 = model.reps[0];
                        if rep0 == 0 || rep0 > pos {
                            return Err(Error::InvalidMatchDistance {
                                block_index,
                                distance: rep0,
                                output_pos: pos,
                            });
                        }
                        let mb = out[pos - rep0];
                        let m_hi = (mb >> 4) as usize;
                        let hi = dec.decode_sym16(&mut model.lit_mat_hi[lam][p2][m_hi], 6)?;
                        let lo = if hi == m_hi {
                            dec.decode_sym16(&mut model.lit_mat_lo[lam][(mb & 15) as usize], 6)?
                        } else {
                            dec.decode_sym16(&mut model.lit_norm_lo[p2][pos_state][hi], 7)?
                        };
                        (hi, lo)
                    } else {
                        let hi = dec.decode_sym16(&mut model.lit_norm_hi[p2][pos_state], 7)?;
                        let lo = dec.decode_sym16(&mut model.lit_norm_lo[p2][pos_state][hi], 7)?;
                        (hi, lo)
                    };
                    out.push(((hi << 4) | lo) as u8);
                    model.on_literal();
                } else {
                    // Command (0..6 fresh match, 7 short rep, 8..11 rep short, 12..15 rep long)
                    let cmd = dec.decode_sym16(&mut model.cmd[state], 6)?;
                    let (dist, length) = match cmd {
                        0..=6 => {
                            let len = 2 + decode_length_ladder(
                                &mut dec,
                                &mut model.match_s1[cmd],
                                &mut model.match_esc10,
                                &mut model.match_rung2,
                                &mut model.match_esc14,
                                pos_state,
                            )?;
                            let d1 = dec.decode_sym16(&mut model.dist_d1[cmd], 7)?;
                            let d2 = dec.decode_sym16(&mut model.dist_d2[cmd], 7)?;
                            let dist = if cmd == 0 {
                                (d1 << 4) + d2 + 1
                            } else {
                                let kk = 4 * cmd + (d1 >> 2);
                                let nb_dist = (kk - 2) as u32;
                                let bval = dec.decode_bypass(nb_dist)? as usize;
                                ((4 + (d1 & 3)) << (kk + 2)) + (bval << 4) + d2 + 1
                            };
                            model.on_fresh_match(dist);
                            (dist, len)
                        }
                        7 => {
                            let dist = model.reps[0];
                            model.on_short_rep();
                            (dist, 1usize)
                        }
                        8..=11 => {
                            let len = 2 + dec.decode_sym16(&mut model.rep_short[pos_state], 6)?;
                            let dist = model.on_rep(cmd - 8);
                            (dist, len)
                        }
                        12..=15 => {
                            let len = 18 + decode_length_ladder(
                                &mut dec,
                                &mut model.rep_s1,
                                &mut model.rep_esc10,
                                &mut model.rep_rung2,
                                &mut model.rep_esc14,
                                pos_state,
                            )?;
                            let dist = model.on_rep(cmd - 12);
                            (dist, len)
                        }
                        _ => unreachable!(),
                    };

                    if dist == 0 || dist > pos {
                        return Err(Error::InvalidMatchDistance {
                            block_index,
                            distance: dist,
                            output_pos: pos,
                        });
                    }
                    if pos + length > coded_end {
                        return Err(Error::MatchOverrunsCodedRegion {
                            block_index,
                            pos,
                            length,
                            coded_end,
                        });
                    }

                    // Copy match bytes, handling overlapping (RLE / small-period) copies cleanly.
                    if dist >= length {
                        let src_start = pos - dist;
                        out.extend_from_within(src_start..src_start + length);
                    } else if dist == 1 {
                        let b = out[pos - 1];
                        out.resize(pos + length, b);
                    } else {
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }

            // Append uncoded 32-byte tail from the 8 drained rANS states.
            let tail = dec.finish_tail(opts.strict_tail_invariant)?;
            out.extend_from_slice(&tail);
        }

        if (flags & (FLAG_BCJ_ARM64 | FLAG_BCJ_X86)) != 0 {
            bcj_blocks.push((block_start, block_len, flags));
        }
        block_index += 1;

        if let Some(stop_at) = opts.prefix_stop_at {
            if out.len() >= stop_at {
                terminated = true;
                break;
            }
        }
    }

    if !terminated && !(opts.prefix_stop_at.is_some() && !out.is_empty()) {
        return Err(Error::MissingTerminator);
    }

    // Post-stream pass: apply inverse BCJ filters to all flagged blocks.
    for (block_start, block_len, flags) in bcj_blocks {
        apply_inverse_bcj(out.as_mut_slice(), block_start, block_len, flags);
    }

    Ok(())
}
