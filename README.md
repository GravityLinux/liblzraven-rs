<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# `liblzraven-rs`

A clean-room, zero-dependency, safe Rust decoder for Apple's **LZRAVEN**
(`COMPRESSION_LZRAVEN`, enum `0xD05`) stream format and the macOS/iOS 27+ **`pbzm`**
OTA container format, with a CLI tool (`lzraven`) and C-ABI shared/static library
exports for easy integration from C or Python (`ctypes`, e.g. `gravity_firmware/beatdrop.py`).

## Provenance & Clean-Room Statement

- Built strictly clean-room from independent black-box I/O experiments against
  Apple's public `<compression.h>` API on macOS 27.3, documented in full in the
  companion archive `/Users/user/lzraven-re`.
- Architectural overview referenced from `SPEC.md` of
  [`anat0m1a/liblzraven`](https://github.com/anat0m1a/liblzraven/blob/main/SPEC.md)
  (explicitly authorized; zero source code from that repository was read or ported).
- Zero Apple binaries were disassembled, decompiled, or introspected.
- See [`SOURCES.md`](SOURCES.md) for the complete external resource log.

## Features

- **Zero external crate dependencies** (100% `std` Rust, `#![forbid]`-ready safe
  decoder core with explicit bounds checks and structured `Error` variants — no
  panics on malformed, truncated, or adversarial inputs).
- **Complete LZRAVEN (`0xD05`) format support:**
  - Stream header validation (`0xECCA002B`, reserved `params[25:0] == 0`)
  - Raw/stored and coded blocks, zigzag block-length delta coding, `dst_pos == 0`
    first-byte bypass, mandatory `0x00000000` terminator
  - 8-way interleaved 64-bit adaptive rANS (`M = 2^14`, 32-bit forward refill,
    uncoded 32-byte tail with strict `state >> 32 == 1` check)
  - Full 588-CDF + 56-binary-prob adaptive model, 14-state DFA, 3-depth matched
    literals, length ladders (`0..=330`), all 7 distance classes (`0..=6`), and
    repeat-distance slots `rep0..rep3`
  - Deferred post-stream inverse **ARM64 BCJ** (`BL` + `ADRP` with alignment phase
    bits `[11:10]`) and inverse **x86 BCJ** (`E8`/`E9` with 25-bit signed wraparound)
- **`pbzm` container & HTTP-Range chunk probing:**
  - `decode_pbzm`, `list_pbzm_chunks`, `PbzmReader<R>`, `decode_pbzm_chunk`
  - `decode_prefix` / `decode_pbzm_chunk_prefix` — decompress only Block 0 of a
    partially downloaded `pbzm` chunk to inspect leading YAA paths without fetching
    the entire 8 MiB chunk
- **CLI (`lzraven`) and C-ABI (`cdylib` / `staticlib` + [`include/lzraven.h`](include/lzraven.h))**

## Quick Start

### Build & Test

```sh
cargo build --release
cargo test --release
```

On macOS 27+, `cargo test --release` automatically runs the black-box differential
test suite (`tests/oracle_differential.rs`) against Apple's public `-lcompression`
(`0xD05`) encoder/decoder across all stages (raw/coded blocks, patterns, length
ladders, distance classes, multi-block streams, ARM64 phases 0–3, x86-64, mixed
`0x006` BCJ, 400 randomized fuzz payloads, and 300 single-bit-flip differential checks).

### CLI Usage

```sh
# Inspect stream header & block table
lzraven info -i chunk.lzraven

# Decode a raw LZRAVEN stream
lzraven decode -i chunk.lzraven -o chunk.raw

# Decode only the first 64 KiB (works on truncated block-0 HTTP-Range slices!)
lzraven decode -i chunk_block0.partial --prefix 65536 -o prefix.raw

# List chunks in a pbzm container
lzraven pbzm-list -i payload.000

# Decompress an entire pbzm container
lzraven pbzm-decode -i payload.000 -o payload.000.yaa

# Decompress a single pbzm chunk (raw or LZRAVEN, optional exact size verification)
lzraven pbzm-chunk -i chunk.bin --expected 8388608 -o chunk.raw
```

### Python `ctypes` Example (for `beatdrop.py` / HTTP-Range consumers)

```python
import ctypes

lib = ctypes.CDLL("/path/to/liblzraven.dylib")  # or liblzraven.so on Linux
lib.lzraven_decode_pbzm_chunk.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t
]
lib.lzraven_decode_pbzm_chunk.restype = ctypes.c_size_t

dst = ctypes.create_string_buffer(expected_unc)
n = lib.lzraven_decode_pbzm_chunk(dst, expected_unc, chunk_bytes, len(chunk_bytes), expected_unc)
assert n == expected_unc
plain = dst.raw[:n]
```

## License

Licensed under the GNU General Public License v2.0 or later (`GPL-2.0-or-later`).
See [`LICENSE`](LICENSE).
