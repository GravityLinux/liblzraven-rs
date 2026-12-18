// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room Rust decoder for Apple's LZRAVEN (`COMPRESSION_LZRAVEN`, enum `0xD05`)
//! compression format and `pbzm` OTA container.
//!
//! # Provenance
//!
//! This implementation was built strictly clean-room:
//! - Architectural overview referenced from `SPEC.md` of
//!   [`anat0m1a/liblzraven`](https://github.com/anat0m1a/liblzraven/blob/main/SPEC.md)
//!   (no source code from that repository was read or ported).
//! - Every constant table, bit layout, CDF update rule, state transition, distance formula,
//!   and ARM64/x86 BCJ filter rule was independently derived and verified exclusively via
//!   black-box I/O probing against Apple's public `<compression.h>` API on macOS 27.3.
//! - Zero Apple binaries were disassembled, decompiled, or otherwise introspected.

pub mod bcj;
pub mod decoder;
pub mod encoder;
pub mod error;
pub mod ffi;
pub mod model;
pub mod pbzm;
pub mod rans;

pub use decoder::{
    decode, decode_into, decode_prefix, decode_with_limit, decode_with_options, inspect_stream,
    quantized_dict_size, BlockHeaderInfo, DecodeOptions, StreamInfo, LZRAVEN_MAGIC,
};
pub use encoder::{
    encode, encode_with_options, select_dict_index, BcjMode, EncodeOptions, DEFAULT_WINDOW_SIZE,
};
pub use error::Error;
pub use pbzm::{
    decode_pbzm, decode_pbzm_chunk, decode_pbzm_chunk_prefix, encode_pbzm,
    encode_pbzm_with_options, is_lzraven_stream, list_pbzm_chunks, parse_pbzm_chunk_header,
    parse_pbzm_header, PbzmChunkEntry, PbzmHeader, PbzmReader, DEFAULT_PBZM_CHUNK_SIZE,
    PBZM_MAGIC,
};
