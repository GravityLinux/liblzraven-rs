/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Public C header for liblzraven (clean-room Rust implementation).
 */

#ifndef LIBLZRAVEN_H
#define LIBLZRAVEN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Decode a complete LZRAVEN stream from src[0..src_len) into dst[0..dst_cap).
 * Returns decoded byte count, or 0 on error (or empty stream).
 */
size_t lzraven_decode(
    uint8_t *dst,
    size_t dst_cap,
    const uint8_t *src,
    size_t src_len
);

/**
 * Decode up to dst_cap leading bytes from a (possibly truncated) LZRAVEN stream.
 * Returns decoded byte count, or 0 on error.
 */
size_t lzraven_decode_prefix(
    uint8_t *dst,
    size_t dst_cap,
    const uint8_t *src,
    size_t src_len
);

/**
 * Decode a single pbzm chunk payload (LZRAVEN or stored raw) into dst[0..dst_cap).
 * If expected_unc > 0, enforces exact uncompressed size matching.
 * Returns decoded byte count, or 0 on error.
 */
size_t lzraven_decode_pbzm_chunk(
    uint8_t *dst,
    size_t dst_cap,
    const uint8_t *src,
    size_t src_len,
    size_t expected_unc
);

/**
 * Encode src[0..src_len) into an LZRAVEN (0xD05) stream inside dst[0..dst_cap).
 * Returns compressed byte count, or 0 if dst_cap is insufficient.
 */
size_t lzraven_encode(
    uint8_t *dst,
    size_t dst_cap,
    const uint8_t *src,
    size_t src_len
);

#ifdef __cplusplus
}
#endif

#endif /* LIBLZRAVEN_H */
