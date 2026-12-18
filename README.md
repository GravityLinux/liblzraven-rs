<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# `liblzraven-rs`

A clean-room, zero-dependency, safe Rust **encoder and decoder** for Apple's
**LZRAVEN** (`COMPRESSION_LZRAVEN`, enum `0xD05`) stream format and the
macOS/iOS 27+ **`pbzm`** OTA container format, with a CLI tool (`lzraven`) and
C-ABI shared/static library exports for easy integration from C or Python
(`ctypes`, e.g. `gravity_firmware/beatdrop.py`).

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

- **Zero external crate dependencies** (100% `std` Rust, safe encoder & decoder
  core with explicit bounds checks and structured `Error` variants — no panics on
  malformed, truncated, or adversarial inputs).
- **Complete LZRAVEN (`0xD05`) decoder AND encoder:**
  - Stream header generation & validation (`0xECCA002B`, quantized dictionary
    index `params[31:26]`, reserved `params[25:0] == 0`)
  - Raw/stored (`flags & 1`) and coded blocks with automatic incompressible raw
    fallback (per-block model checkpoint/rollback), zigzag block-length delta
    coding, `dst_pos == 0` first-byte bypass, and mandatory `0x00000000` terminator
  - 8-way interleaved 64-bit adaptive rANS decoder and 2-pass backward encoder
    (`M = 2^14`, 32-bit refill/renormalization, uncoded 32-byte tail with strict
    `state >> 32 == 1` check)
  - Full 588-CDF + 56-binary-prob adaptive model, 14-state DFA, 3-depth matched
    literals, length ladders (`0..=330`), all 7 distance classes (`0..=6`), and
    repeat-distance slots `rep0..rep3` paired with a BT4 + 2B/3B-chain match
    finder and an LZMA-style articulation-point optimal DP parser over live
    fixed-point rANS bit costs (`EncodeOptions::default()` beats macOS 27.3
    `libcompression` on both local and 128 MiB OTA corpora; `EncodeOptions::fast()`
    and `EncodeOptions::best()` presets also available)
  - Forward (pre-stream) and inverse (deferred post-stream) **ARM64 BCJ** (`BL` +
    `ADRP` with alignment phase bits `[11:10]`) and **x86 BCJ** (`E8`/`E9` with
    25-bit signed wraparound), including automatic target-deduplication per-block
    BCJ detection and combined `0x006` / raw+BCJ (`0x003`, `0x005`, `0x007`) modes
- **`pbzm` container encoder, decoder & HTTP-Range chunk probing:**
  - `encode_pbzm`, `encode_pbzm_with_options`, `decode_pbzm`, `list_pbzm_chunks`,
    `PbzmReader<R>`, `decode_pbzm_chunk`
  - `decode_prefix` / `decode_pbzm_chunk_prefix` — decompress only Block 0 of a
    partially downloaded `pbzm` chunk to inspect leading YAA paths without fetching
    the entire 8 MiB chunk
- **CLI (`lzraven`) and C-ABI (`cdylib` / `staticlib` + [`include/lzraven.h`](include/lzraven.h))**
  exporting `lzraven_encode`, `lzraven_decode`, `lzraven_decode_prefix`, and
  `lzraven_decode_pbzm_chunk`.

## Quick Start

### Build & Test

```sh
cargo clippy --all-targets -- -D warnings
cargo build --release
cargo test --release -- --nocapture
```

On macOS 27+, `cargo test --release` automatically runs the full **bidirectional**
black-box differential test suite (`tests/oracle_differential.rs`) against Apple's
public `-lcompression` (`0xD05`) encoder and decoder across all three roundtrip
directions (**Apple → Rust**, **Rust → Apple**, and **Rust → Rust**):

- Exhaustive sizes `0..=2048` (2,049 inputs × 3 directions) + 19 block/dictionary
  boundaries up to 8 MiB
- Targeted grammar stress vectors covering all 4 `lam` states, `rep0..rep3` LRU
  rotations, every length ladder rung (`s1`, `esc10`, `rung2`, `esc14`, saturated
  332/348), distance classes `0..=5` (including a 17 MiB far-repeat class-5 stream
  verified by Apple's decoder), `coded ↔ raw` multi-block transitions, and 64 KiB
  small-dictionary wraparound
- All BCJ modes (`0x002`, `0x402`, `0x802`, `0xC02`, `0x004`, `0x006` + `0x406`/
  `0x806`/`0xC06`, raw+BCJ `0x003`/`0x403`/`0x005`/`0x007`/`0xC07`, and x86
  `E8`/`E9` boundary torture)
- Local real-world corpus (compiled ARM64 Mach-O binaries, Rust/C/Python sources,
  JSON, text)
- 3,000 randomized bidirectional differential fuzz payloads + 1,000 stream
  bit-flip/corruption differential checks (`weaker == 0`)

### CLI Usage

```sh
# Compress a file to an LZRAVEN stream (with automatic ARM64/x86 BCJ detection)
lzraven encode -i input.bin -o output.lzraven
lzraven encode --bcj arm64 --phase 0 --window 262144 -i code.bin -o code.lzraven

# Inspect stream header & block table
lzraven info -i output.lzraven

# Decode a raw LZRAVEN stream
lzraven decode -i output.lzraven -o restored.bin

# Decode only the first 64 KiB (works on truncated block-0 HTTP-Range slices!)
lzraven decode -i chunk_block0.partial --prefix 65536 -o prefix.raw

# Create a pbzm container (default 8 MiB chunks)
lzraven pbzm-encode --chunk-size 2097152 -i archive.yaa -o payload.pbzm

# List chunks in a pbzm container
lzraven pbzm-list -i payload.pbzm

# Decompress an entire pbzm container
lzraven pbzm-decode -i payload.pbzm -o archive.yaa

# Decompress a single pbzm chunk (raw or LZRAVEN, optional exact size verification)
lzraven pbzm-chunk -i chunk.bin --expected 8388608 -o chunk.raw
```

### Python `ctypes` Example (Encode + Decode)

```python
import ctypes

lib = ctypes.CDLL("/path/to/liblzraven.dylib")  # or liblzraven.so on Linux

lib.lzraven_encode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
lib.lzraven_encode.restype = ctypes.c_size_t

lib.lzraven_decode_pbzm_chunk.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t
]
lib.lzraven_decode_pbzm_chunk.restype = ctypes.c_size_t

# Encode
plain = b"hello lzraven " * 1000
cap = len(plain) + 4096
comp_buf = ctypes.create_string_buffer(cap)
comp_len = lib.lzraven_encode(comp_buf, cap, plain, len(plain))
comp = comp_buf.raw[:comp_len]

# Decode
dst = ctypes.create_string_buffer(len(plain))
n = lib.lzraven_decode_pbzm_chunk(dst, len(plain), comp, len(comp), len(plain))
assert n == len(plain) and dst.raw[:n] == plain
```

## License

Licensed under the GNU General Public License v2.0 or later (`GPL-2.0-or-later`).
See [`LICENSE`](LICENSE).
