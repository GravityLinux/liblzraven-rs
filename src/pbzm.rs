// SPDX-License-Identifier: GPL-2.0-or-later
//! Apple `pbzm` container parser and chunk decompressor (macOS / iOS 27+ OTA payloads).
//!
//! Format:
//! - 12-byte container header: `b"pbzm"` (4 bytes) + `chunk_size` (big-endian `u64`).
//! - Sequence of chunks, each prefixed by a 16-byte big-endian header:
//!   - `uncompressed_size: u64`
//!   - `compressed_size: u64`
//! - If `compressed_size == uncompressed_size` (or payload lacks the LZRAVEN magic
//!   `0xECCA002B`), the chunk is stored raw; otherwise it is an independent LZRAVEN stream.

use std::io::Read;

use crate::decoder::{decode_prefix, decode_with_limit, LZRAVEN_MAGIC};
use crate::encoder::{encode_with_options, EncodeOptions};
use crate::error::Error;

/// Default `pbzm` nominal chunk size (8 MiB, matching Apple OS 27+ OTA payloads).
pub const DEFAULT_PBZM_CHUNK_SIZE: usize = 8 * 1024 * 1024;

/// 4-byte `pbzm` container magic.
pub const PBZM_MAGIC: [u8; 4] = *b"pbzm";

/// Parsed 12-byte `pbzm` file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PbzmHeader {
    pub chunk_size: u64,
}

/// Directory entry for a single chunk inside a `pbzm` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PbzmChunkEntry {
    pub index: usize,
    /// Byte offset of the chunk payload (immediately after the 16-byte chunk header).
    pub payload_offset: usize,
    pub uncompressed_size: u64,
    pub compressed_size: u64,
    /// True if the chunk payload begins with the LZRAVEN magic (`0xECCA002B`) and
    /// `compressed_size != uncompressed_size`.
    pub is_lzraven: bool,
}

/// Check whether a byte slice starts with the LZRAVEN stream magic (`0xECCA002B`).
#[inline]
pub fn is_lzraven_stream(data: &[u8]) -> bool {
    data.len() >= 4
        && u32::from_le_bytes([data[0], data[1], data[2], data[3]]) == LZRAVEN_MAGIC
}

/// Parse the 12-byte `pbzm` container header (`b"pbzm"` + big-endian `u64` chunk size).
pub fn parse_pbzm_header(bytes: &[u8]) -> Result<PbzmHeader, Error> {
    if bytes.len() < 12 {
        return Err(Error::TruncatedPbzm);
    }
    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != PBZM_MAGIC {
        return Err(Error::InvalidPbzmMagic(magic));
    }
    let chunk_size = u64::from_be_bytes([
        bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
    ]);
    Ok(PbzmHeader { chunk_size })
}

/// Parse a 16-byte `pbzm` chunk header `(uncompressed_size, compressed_size)` (big-endian `u64`s).
pub fn parse_pbzm_chunk_header(bytes: &[u8]) -> Result<(u64, u64), Error> {
    if bytes.len() < 16 {
        return Err(Error::TruncatedPbzm);
    }
    let unc = u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let comp = u64::from_be_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    Ok((unc, comp))
}

/// Walk a complete in-memory `pbzm` container and return its header and chunk table.
pub fn list_pbzm_chunks(data: &[u8]) -> Result<(PbzmHeader, Vec<PbzmChunkEntry>), Error> {
    let header = parse_pbzm_header(data)?;
    let mut chunks = Vec::new();
    let mut off = 12usize;

    while off < data.len() {
        if off + 16 > data.len() {
            return Err(Error::TruncatedPbzm);
        }
        let (unc, comp) = parse_pbzm_chunk_header(&data[off..off + 16])?;
        off += 16;
        let comp_usize = usize::try_from(comp).map_err(|_| Error::TruncatedPbzm)?;
        if comp_usize > data.len() - off {
            return Err(Error::TruncatedPbzm);
        }
        let payload = &data[off..off + comp_usize];
        let is_lzraven = comp != unc && is_lzraven_stream(payload);
        chunks.push(PbzmChunkEntry {
            index: chunks.len(),
            payload_offset: off,
            uncompressed_size: unc,
            compressed_size: comp,
            is_lzraven,
        });
        off += comp_usize;
    }

    Ok((header, chunks))
}

/// Decompress a single `pbzm` chunk payload (either an LZRAVEN stream or a raw stored chunk).
///
/// If `expected_uncompressed` is provided:
/// - When `chunk_data.len() == expected`, the chunk is returned verbatim (stored raw convention).
/// - Otherwise it is decoded as an LZRAVEN stream bounded by `expected` and verified for exact size.
///
/// If `expected_uncompressed` is `None`:
/// - Auto-detects via the `0xECCA002B` stream magic; non-LZRAVEN chunks are returned verbatim.
pub fn decode_pbzm_chunk(
    chunk_data: &[u8],
    expected_uncompressed: Option<usize>,
) -> Result<Vec<u8>, Error> {
    match expected_uncompressed {
        Some(expected) if chunk_data.len() == expected && !is_lzraven_stream(chunk_data) => {
            Ok(chunk_data.to_vec())
        }
        Some(expected) if chunk_data.len() == expected => {
            // Standard pbzx/pbzm convention: comp_size == unc_size means stored raw.
            Ok(chunk_data.to_vec())
        }
        Some(expected) => {
            let out = decode_with_limit(chunk_data, expected)?;
            if out.len() != expected {
                return Err(Error::PbzmSizeMismatch {
                    expected,
                    actual: out.len(),
                });
            }
            Ok(out)
        }
        None => {
            if is_lzraven_stream(chunk_data) {
                crate::decoder::decode(chunk_data)
            } else {
                Ok(chunk_data.to_vec())
            }
        }
    }
}

/// Decompress up to `max_output` leading bytes of a (possibly truncated) `pbzm` chunk payload.
///
/// Ideal for HTTP-Range probing: fetch only the first block of a chunk, pass it here, and
/// inspect the leading YAA/CPIO path header without downloading the full multi-megabyte chunk.
pub fn decode_pbzm_chunk_prefix(chunk_data: &[u8], max_output: usize) -> Result<Vec<u8>, Error> {
    if is_lzraven_stream(chunk_data) {
        decode_prefix(chunk_data, max_output)
    } else {
        let n = chunk_data.len().min(max_output);
        Ok(chunk_data[..n].to_vec())
    }
}

/// Decompress an entire in-memory `pbzm` container into a single contiguous buffer.
pub fn decode_pbzm(data: &[u8]) -> Result<Vec<u8>, Error> {
    let (_hdr, chunks) = list_pbzm_chunks(data)?;
    let total_unc: usize = chunks
        .iter()
        .try_fold(0usize, |acc, c| {
            let u = usize::try_from(c.uncompressed_size).ok()?;
            acc.checked_add(u)
        })
        .ok_or(Error::OutputLimitExceeded {
            needed: usize::MAX,
            limit: usize::MAX,
        })?;
    let mut out = Vec::with_capacity(total_unc);
    for c in chunks {
        let comp = c.compressed_size as usize;
        let unc = c.uncompressed_size as usize;
        let payload = &data[c.payload_offset..c.payload_offset + comp];
        let dec = decode_pbzm_chunk(payload, Some(unc))?;
        out.extend_from_slice(&dec);
    }
    Ok(out)
}

/// Streaming chunk-by-chunk reader over any `std::io::Read` containing a `pbzm` container.
pub struct PbzmReader<R: Read> {
    inner: R,
    header: PbzmHeader,
    chunk_buf: Vec<u8>,
}

impl<R: Read> PbzmReader<R> {
    /// Read and validate the 12-byte `pbzm` header.
    pub fn new(mut inner: R) -> Result<Self, Error> {
        let mut hdr_bytes = [0u8; 12];
        inner.read_exact(&mut hdr_bytes).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                Error::TruncatedPbzm
            } else {
                Error::Io(e)
            }
        })?;
        let header = parse_pbzm_header(&hdr_bytes)?;
        Ok(Self {
            inner,
            header,
            chunk_buf: Vec::new(),
        })
    }

    pub fn header(&self) -> PbzmHeader {
        self.header
    }

    /// Read and decompress the next chunk, returning `Ok(None)` at clean EOF.
    pub fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, Error> {
        let mut chdr = [0u8; 16];
        let mut got = 0usize;
        while got < 16 {
            let n = self.inner.read(&mut chdr[got..])?;
            if n == 0 {
                return if got == 0 {
                    Ok(None)
                } else {
                    Err(Error::TruncatedPbzm)
                };
            }
            got += n;
        }
        let (unc, comp) = parse_pbzm_chunk_header(&chdr)?;
        let unc_usize = usize::try_from(unc).map_err(|_| Error::TruncatedPbzm)?;
        let comp_usize = usize::try_from(comp).map_err(|_| Error::TruncatedPbzm)?;
        self.chunk_buf.resize(comp_usize, 0);
        self.inner.read_exact(&mut self.chunk_buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                Error::TruncatedPbzm
            } else {
                Error::Io(e)
            }
        })?;
        let dec = decode_pbzm_chunk(&self.chunk_buf, Some(unc_usize))?;
        Ok(Some(dec))
    }
}

/// Encode `input` into a `pbzm` container using default 8 MiB chunk size and [`EncodeOptions`].
pub fn encode_pbzm(input: &[u8]) -> Vec<u8> {
    encode_pbzm_with_options(input, DEFAULT_PBZM_CHUNK_SIZE, EncodeOptions::default())
}

/// Encode `input` into a `pbzm` container with explicit `chunk_size` and [`EncodeOptions`].
///
/// Each chunk is compressed independently as an LZRAVEN stream; if compression does not
/// shrink a chunk (`comp.len() >= chunk.len()`), the chunk is stored raw (`comp_size == unc_size`)
/// per standard `pbzm`/`pbzx` convention.
pub fn encode_pbzm_with_options(
    input: &[u8],
    chunk_size: usize,
    opts: EncodeOptions,
) -> Vec<u8> {
    let chunk_size = chunk_size.max(1);
    let mut out = Vec::with_capacity((input.len() / 2).max(32));
    out.extend_from_slice(&PBZM_MAGIC);
    out.extend_from_slice(&(chunk_size as u64).to_be_bytes());

    let mut off = 0usize;
    while off < input.len() {
        let end = (off + chunk_size).min(input.len());
        let chunk = &input[off..end];
        let comp = encode_with_options(chunk, opts);
        let unc_u64 = chunk.len() as u64;
        if comp.len() < chunk.len() {
            out.extend_from_slice(&unc_u64.to_be_bytes());
            out.extend_from_slice(&(comp.len() as u64).to_be_bytes());
            out.extend_from_slice(&comp);
        } else {
            // Stored raw convention: comp_size == unc_size
            out.extend_from_slice(&unc_u64.to_be_bytes());
            out.extend_from_slice(&unc_u64.to_be_bytes());
            out.extend_from_slice(chunk);
        }
        off = end;
    }

    out
}
