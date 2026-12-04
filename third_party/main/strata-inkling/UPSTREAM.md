<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# strata-inkling: upstream Strata's Inkling engine

Source: [Niko1221/Strata](https://github.com/Niko1221/Strata) at tag v0.2.25, commit
781d7d55abe30e99eb9394a8601f68536cf99f6c (2026-12-03). It includes PR #7153 (prompt-end and shared-prefix
checkpoints on the SYCL backend, #6627), merged for v0.2.24. MIT (`LICENSE`, "2026 Niko1221 and the Strata
contributors").

## What is here

Only the files the `strata-inkling` program and its SYCL backend compile or include, at the same paths as upstream
(`engine/...`). The list came from the dependency records of upstream's own CMake build of that target. It covers:

- `engine/src/inkling2`: the core, its CMakeLists, the CPU host kernels, `sycl/` (the Intel Arc backend), and the
  CUDA backend headers the core includes;
- `engine/include/strata/...`, `engine/src/{artifact,platform,quant,image/vae}`: what the core includes from the
  rest of upstream's engine;
- `engine/cmake/strata_symbols.cmake`;
- `engine/third_party/zstd-dec`: zstd's decoder, by Meta Platforms, Inc. and affiliates, taken under BSD-3-Clause
  (`zstd-dec/LICENSE`; zstd is also offered under GPL-2.0-only);
- `engine/third_party/stb`: `stb_image.h` v2.30, MIT or the Unlicense (`stb/LICENSE`, `stb/UPSTREAM.md`).

Every file is unchanged except the one listed below. `tools/xemaya/build_inkling.sh` builds the program from here
as its own CMake project (upstream's `engine/src/inkling2/CMakeLists.txt`, SYCL on, no oneMKL).

## XeMaya's changes

All are in `engine/src/inkling2/sycl/ink_sycl_backend.cpp`, which is therefore under LGPL-3.0-or-later AND MIT. Each
change is marked `XeMaya:` in the file.

1. **Checkpoint limits from the model and the host.** Upstream's PR #7153 keeps prompt checkpoints for at most 8
   slots, each at most 256 MiB. A slot's size is now computed from the model's state at the configured context
   (`ckpt_need_bytes`). The number of slots that keep checkpoints follows a host-memory budget (`ckpt_slot_cap`):
   `XEMAYA_INK_CKPT_RAM_MIB`, otherwise a quarter of the available memory on Linux, otherwise upstream's 8. A
   `[ckpt]` line on start-up says what was chosen.
2. **Three XMX paths off on Battlemage.** On an Arc Pro B65 (spir64 JIT build, icpx 2026.2, IGC 2.42.6), upstream's
   joint_matrix kernels gave wrong logits in three places:
   - the Q8 rows of 4 to 16 tokens;
   - the FlashAttention prompt path of 32 tokens and more;
   - the exact XMX products of 128 rows and more.

   This was measured with `--kld-eval` against upstream's CPU backend: mean KL 11 to 17, top token 2 to 13%. On
   Battlemage these three paths are now off unless the user sets their switches (`STRATA_INK_NO_Q8_XMX`,
   `STRATA_INK_B70_FLASH_PREFILL`, `STRATA_INK_NO_EXACT_XMX`) or `XEMAYA_INK_XMX=1`. See `xemaya/INKLING.md`.
