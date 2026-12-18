<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# External Sources & Remote Resource Attribution

This crate (`liblzraven`) is a clean-room Rust implementation of Apple's LZRAVEN
(`COMPRESSION_LZRAVEN`, enum `0xD05`) decompressor and `pbzm` container/chunk reader.

## Authorized External Resources Used

1. **`anat0m1a/liblzraven` — `SPEC.md` only**
   - URL: <https://github.com/anat0m1a/liblzraven/blob/main/SPEC.md>
   - Authorization: Explicitly authorized by the project operator for architectural
     overview.
   - Scope: Only `SPEC.md` was read; **zero** `.c`/`.h`/`.py` source files or
     `docs/notes/*` files from `anat0m1a/liblzraven` were read, copied, or ported.

2. **Apple Public `<compression.h>` SDK Header & Public `libcompression` API**
   - Public C API (`COMPRESSION_LZRAVEN = 0xD05`, `compression_encode_buffer` /
     `compression_decode_buffer`) used strictly as a black-box oracle on macOS 27.3
     (Build `26C5035r`) for independent format identification and differential testing.
   - Zero Apple binaries were disassembled, decompiled, or introspected.

3. **Companion Clean-Room RE Archive (`/Users/user/lzraven-re`)**
   - All exact bit layouts, 14-state DFA transitions, 588-CDF contexts, adaptation
     formulas, distance formulas, and ARM64/x86 BCJ filters implemented here were
     derived and verified in `/Users/user/lzraven-re`.

4. **Apple Public macOS 27.3 OTA ZIP (End-to-End Verification Only)**
   - URL: <https://updates.cdn-apple.com/2026FallFCS/4f6f8d37-5331-4804-ac1c-7d5c26c2a8b4/com_apple_MobileAsset_MacSoftwareUpdate/0c9d0b6968cd148c7b2ce8bf7e554e47e09d4d38.zip>
   - Used solely via HTTP Range during end-to-end verification in `/Users/user/lzraven-re`;
     zero Apple payload or tuning data is stored in this repository.

5. **GNU General Public License v2 Text**
   - URL: <https://www.gnu.org/licenses/old-licenses/gpl-2.0.txt>
