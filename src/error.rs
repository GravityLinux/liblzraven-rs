// SPDX-License-Identifier: GPL-2.0-or-later
//! Error types for LZRAVEN stream and `pbzm` container decoding.

use std::fmt;

/// Errors returned by LZRAVEN and `pbzm` decoders.
#[derive(Debug)]
pub enum Error {
    /// Stream is shorter than the minimum 12-byte framing (8-byte header + 4-byte terminator).
    TruncatedStream,
    /// Stream magic does not equal `0xECCA002B`.
    InvalidMagic(u32),
    /// Reserved low 26 bits of the stream header `params` word are non-zero.
    InvalidHeaderParams(u32),
    /// Stream ended without the mandatory `0x00000000` terminator word.
    MissingTerminator,
    /// Block payload extends past the end of the input slice.
    TruncatedBlock { block_index: usize, needed: usize, available: usize },
    /// Coded block payload size is invalid (must be >= 4 bytes and a multiple of 4).
    InvalidRansPayload { block_index: usize, payload_len: usize },
    /// Decoded block length is outside the valid `[64, 524288]` coded block range.
    InvalidBlockLength { block_index: usize, block_len: i64 },
    /// rANS state initialization or renormalization ran out of 32-bit words.
    RansUnderflow { block_index: usize },
    /// Coded block finished decoding with unconsumed 32-bit words remaining in the payload.
    RansTrailingWords { block_index: usize, remaining_words: usize },
    /// rANS state end-of-block invariant (`state >> 32 == 1`) failed.
    RansTailInvariant { block_index: usize, slot: usize, high_bits: u32 },
    /// Match distance is zero or exceeds the number of bytes decoded so far.
    InvalidMatchDistance { block_index: usize, distance: usize, output_pos: usize },
    /// Match length would write past the block's coded region (`block_len - 32`).
    MatchOverrunsCodedRegion { block_index: usize, pos: usize, length: usize, coded_end: usize },
    /// Decoded output would exceed the caller's `max_output` or output buffer capacity.
    OutputLimitExceeded { needed: usize, limit: usize },
    /// `pbzm` container header magic does not equal `b"pbzm"`.
    InvalidPbzmMagic([u8; 4]),
    /// `pbzm` container or chunk header is truncated.
    TruncatedPbzm,
    /// `pbzm` chunk decoded length does not match the header's declared uncompressed size.
    PbzmSizeMismatch { expected: usize, actual: usize },
    /// Underlying I/O error.
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TruncatedStream => write!(f, "truncated LZRAVEN stream"),
            Error::InvalidMagic(m) => write!(f, "invalid LZRAVEN magic: 0x{m:08x} (expected 0xECCA002B)"),
            Error::InvalidHeaderParams(p) => write!(f, "non-zero reserved bits in LZRAVEN header params: 0x{p:08x}"),
            Error::MissingTerminator => write!(f, "missing mandatory 0x00000000 stream terminator"),
            Error::TruncatedBlock { block_index, needed, available } => {
                write!(f, "block {block_index} truncated: needed {needed} bytes, only {available} available")
            }
            Error::InvalidRansPayload { block_index, payload_len } => {
                write!(f, "block {block_index} has invalid rANS payload length {payload_len}")
            }
            Error::InvalidBlockLength { block_index, block_len } => {
                write!(f, "block {block_index} has invalid coded block length {block_len}")
            }
            Error::RansUnderflow { block_index } => {
                write!(f, "block {block_index} rANS stream underflow")
            }
            Error::RansTrailingWords { block_index, remaining_words } => {
                write!(f, "block {block_index} has {remaining_words} unconsumed rANS u32 words")
            }
            Error::RansTailInvariant { block_index, slot, high_bits } => {
                write!(f, "block {block_index} rANS slot {slot} tail invariant failed: high32=0x{high_bits:08x} (expected 1)")
            }
            Error::InvalidMatchDistance { block_index, distance, output_pos } => {
                write!(f, "block {block_index} invalid match distance {distance} at output pos {output_pos}")
            }
            Error::MatchOverrunsCodedRegion { block_index, pos, length, coded_end } => {
                write!(f, "block {block_index} match [{pos}..+{length}] overruns coded_end {coded_end}")
            }
            Error::OutputLimitExceeded { needed, limit } => {
                write!(f, "output limit exceeded: needed {needed} bytes, limit {limit}")
            }
            Error::InvalidPbzmMagic(m) => write!(f, "invalid pbzm magic: {m:?} (expected b\"pbzm\")"),
            Error::TruncatedPbzm => write!(f, "truncated pbzm container or chunk"),
            Error::PbzmSizeMismatch { expected, actual } => {
                write!(f, "pbzm chunk uncompressed size mismatch: expected {expected}, got {actual}")
            }
            Error::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Error::Io(err)
    }
}
