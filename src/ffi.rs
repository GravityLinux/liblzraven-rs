// SPDX-License-Identifier: GPL-2.0-or-later
//! Minimal C-ABI FFI exports for easy integration from C and Python (`ctypes`).

use std::slice;

use crate::decoder::{decode_into, decode_prefix};
use crate::encoder::encode;
use crate::pbzm::decode_pbzm_chunk;

/// Decode a complete LZRAVEN stream from `src[..src_len]` into `dst[..dst_cap]`.
///
/// Returns the number of bytes written to `dst`, or `0` on error (or empty stream;
/// callers needing to distinguish empty streams from errors should check `src_len == 12`).
///
/// # Safety
/// - `src` must be valid for reads of `src_len` bytes (or null if `src_len == 0`).
/// - `dst` must be valid for writes of `dst_cap` bytes (or null if `dst_cap == 0`).
#[no_mangle]
pub unsafe extern "C" fn lzraven_decode(
    dst: *mut u8,
    dst_cap: usize,
    src: *const u8,
    src_len: usize,
) -> usize {
    if src.is_null() && src_len > 0 {
        return 0;
    }
    if dst.is_null() && dst_cap > 0 {
        return 0;
    }
    let src_slice = if src_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(src, src_len)
    };
    let dst_slice = if dst_cap == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(dst, dst_cap)
    };
    decode_into(src_slice, dst_slice).unwrap_or(0)
}

/// Decode up to `dst_cap` leading bytes from a (possibly truncated) LZRAVEN stream.
///
/// Returns the number of bytes written to `dst`, or `0` on error.
///
/// # Safety
/// Same pointer validity requirements as [`lzraven_decode`].
#[no_mangle]
pub unsafe extern "C" fn lzraven_decode_prefix(
    dst: *mut u8,
    dst_cap: usize,
    src: *const u8,
    src_len: usize,
) -> usize {
    if src.is_null() || src_len == 0 || dst.is_null() || dst_cap == 0 {
        return 0;
    }
    let src_slice = slice::from_raw_parts(src, src_len);
    let dst_slice = slice::from_raw_parts_mut(dst, dst_cap);
    match decode_prefix(src_slice, dst_cap) {
        Ok(out) => {
            let n = out.len().min(dst_cap);
            dst_slice[..n].copy_from_slice(&out[..n]);
            n
        }
        Err(_) => 0,
    }
}

/// Decode a single `pbzm` chunk payload (raw or LZRAVEN-compressed) into `dst[..dst_cap]`.
///
/// If `expected_unc > 0`, enforces exact uncompressed size matching and treats
/// `src_len == expected_unc` as stored raw. Returns bytes written, or `0` on error.
///
/// # Safety
/// Same pointer validity requirements as [`lzraven_decode`].
#[no_mangle]
pub unsafe extern "C" fn lzraven_decode_pbzm_chunk(
    dst: *mut u8,
    dst_cap: usize,
    src: *const u8,
    src_len: usize,
    expected_unc: usize,
) -> usize {
    if src.is_null() && src_len > 0 {
        return 0;
    }
    if dst.is_null() && dst_cap > 0 {
        return 0;
    }
    let src_slice = if src_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(src, src_len)
    };
    let dst_slice = if dst_cap == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(dst, dst_cap)
    };
    let exp = if expected_unc > 0 { Some(expected_unc) } else { None };
    match decode_pbzm_chunk(src_slice, exp) {
        Ok(out) if out.len() <= dst_cap => {
            dst_slice[..out.len()].copy_from_slice(&out);
            out.len()
        }
        _ => 0,
    }
}

/// Encode `src[..src_len]` as an LZRAVEN (`0xD05`) stream into `dst[..dst_cap]`.
///
/// Returns the compressed byte count written to `dst`, or `0` if `dst_cap` is too small
/// or pointers are invalid.
///
/// # Safety
/// - `src` must be valid for reads of `src_len` bytes (or null if `src_len == 0`).
/// - `dst` must be valid for writes of `dst_cap` bytes (or null if `dst_cap == 0`).
#[no_mangle]
pub unsafe extern "C" fn lzraven_encode(
    dst: *mut u8,
    dst_cap: usize,
    src: *const u8,
    src_len: usize,
) -> usize {
    if src.is_null() && src_len > 0 {
        return 0;
    }
    if dst.is_null() && dst_cap > 0 {
        return 0;
    }
    let src_slice = if src_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(src, src_len)
    };
    let dst_slice = if dst_cap == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(dst, dst_cap)
    };
    let comp = encode(src_slice);
    if comp.len() > dst_slice.len() {
        return 0;
    }
    dst_slice[..comp.len()].copy_from_slice(&comp);
    comp.len()
}
