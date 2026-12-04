<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Inkling on Intel Arc in XeMaya

Status on 2026-12-04: **XeMaya builds upstream Strata's Inkling engine and runs Inkling 2 Mini on an Arc Pro B65,
with logits that agree with upstream's CPU backend.** The server does not start it yet. The model catalog still
lists `inkling2` and `inkling2_loop` files as "unsupported" and does not offer to start them.

## Upstream

Upstream Strata runs Inkling in its own engine, `engine/src/inkling2` (MIT), separate from the Qwen/GLM/DeepSeek
engine XeMaya is built from. It has its own GGUF and `.strata` loader, CPU host kernels, a serve loop, and backends
for CUDA, HIP, Metal and SYCL. The SYCL backend targets Arc Alchemist (dg2) and Battlemage with 16-wide subgroups only.

Strata PR #7153, *"[Engine] SYCL (strata-inkling): implement #6627 prompt-end and shared-prefix checkpoints"*,
merged 2026-12-02 and released in v0.2.24, changes only `sycl/ink_sycl_backend.cpp`:

- **Cause.** The SYCL backend inherited the base backend's `save_prompt_checkpoint` / `restore_prompt_checkpoint`,
  which return false. On Arc, every turn of a conversation was therefore prefilled again from token 0.
- **Fix.** It saves the state the model carries between turns (the ShortConv histories, the sliding-window KV ring
  windows and the DSpark draft slot) to host memory and copies it back on restore. It is bounded by 8 slots and
  256 MiB per slot.

## In XeMaya

- `third_party/main/strata-inkling/`: upstream's engine at v0.2.25 (781d7d55, which contains #7153). It holds only
  the files the `strata-inkling` program and its SYCL backend build from, at upstream's paths. `UPSTREAM.md` there
  lists them and XeMaya's changes.
- `tools/xemaya/build_inkling.sh [BUILD_DIR] [SYCL_TARGETS]`: builds it with icpx as its own CMake project (SYCL on,
  no oneMKL) and names the program `xemaya-inkling`. The default target is spir64: the driver compiles the kernels
  on first start, and `SYCL_CACHE_PERSISTENT=1` keeps them. An ahead-of-time `intel_gpu_bmg_g31` build stops in the
  IGC of ocloc 26.40 ("SmallVector unable to grow"); it fails the same way for upstream's own build script.
- Two changes to `ink_sycl_backend.cpp`, both marked `XeMaya:`:
  1. **Checkpoint limits.** The per-slot size comes from the model's state at the configured context. The number of
     slots that keep checkpoints comes from a host-memory budget: `XEMAYA_INK_CKPT_RAM_MIB`, otherwise a quarter of
     available memory, otherwise upstream's 8. Upstream's fixed limits refuse a checkpoint at long context: the
     state is 323.7 MiB at 131072 tokens, against the 256 MiB cap. They also refuse checkpoints beyond 8 slots.
  2. **Three XMX paths off on Battlemage** (below).
- XeMaya's IGC rule (`IGC_EnableGEPSimplification=0` for IGC 2.25 to 2.31 on Xe2+) is not needed for this engine
  on the checked machine, whose IGC is 2.42.6. A machine with an affected IGC has not been checked.

## Wrong logits on Battlemage, and the fix

Upstream's SYCL backend, built unchanged, gave wrong logits on the B65: mean KL 15.5 against upstream's CPU backend
over 305 tokens, top token right 2.3% of the time, perplexity in the millions against 4.57. XeMaya's build was
bit-identical to upstream's. Feeding the same tokens in batches of different sizes (`INK_KLD_CHUNK`) and switching
paths off one at a time found three broken paths, all joint_matrix (XMX) kernels:

| Batch of tokens | Path that runs | Mean KL with it | Without it |
| --- | --- | --- | --- |
| 1 to 3, 17 to 31 | none of the three | 0.009 to 0.014 | |
| 4 to 16 | Q8 XMX rows (`STRATA_INK_NO_Q8_XMX`) | 14.0 to 16.8 | 0.0137, top-1 95.7% |
| 32 to 127 | XMX FlashAttention prompt (`STRATA_INK_B70_FLASH_PREFILL=0`) | 11.3 to 11.7 | 0.0083, top-1 94.4% |
| 128 and more | the FlashAttention path and the 128-row exact XMX products (`STRATA_INK_NO_EXACT_XMX`) | 14.9; 4.1 with FlashAttention off | 0.0082, top-1 95.4% |

A batch size that does not divide 305 leaves a smaller last batch, which takes that size's path. For example,
batches of 17 leave 16, which gave a KL of 0.77. Batches of 64 with FlashAttention off were right, so the 64-row
exact XMX products are not at fault. `STRATA_INK_NO_EXACT_XMX` turns off both the 64-row and the 128-row
products. On Battlemage, XeMaya now
turns the three paths off unless the user has set those switches or `XEMAYA_INK_XMX=1`, and says so on start-up.
The cause in the kernels or the compiler has not been found. Only spir64 JIT with icpx 2026.2 and IGC 2.42.6 was
checked; a B70 or an ahead-of-time build may behave differently.

**Cost:** a 2048-token prompt runs at 152 tokens/s instead of 678 with the wrong kernels. Decode is unchanged
(31.9 tokens/s after that prompt). Keeping the 64-row exact XMX products, with prompts in 64-token steps, was slower (105
tokens/s), so XeMaya turns off all three paths.

## Verified on an Arc Pro B65

Unless noted, runs used upstream's SQ-15 `.strata` pack of Inkling 2 Mini and XeMaya's build, against upstream's CPU backend
(`--cpu`) as the reference.

- **Logits:** `--kld-eval` over 305 tokens of the GPL's text, in batches of 1, 2, 3, 8, 16, 48, 64, 128 and all 305:
  mean KL 0.008 to 0.014, top-1 94.4 to 95.7%, perplexity 4.53 against the CPU's 4.57. `--selfcheck` passes.
- **Chat through `--serve`** (upstream's line protocol, the model's own chat template, greedy), two turns:
  - Answers are coherent. Before the fix, the second turn degenerated into repeated text.
  - With DSpark drafts, the tokens are identical to those without drafts.
  - Greedy output first differs from the CPU backend's after 39 to 71 tokens. That fits near-ties in a quantized
    model summed in a different order. The teacher-forced KL above is the closer measure.
- **Checkpoints (#6627 / #7153):** the second turn resumes from the first turn's prompt checkpoint (28 tokens
  reused; 0 with `ckpt=0`).
  - `--parallel 12` keeps checkpoints for all 12 slots, 163.7 MiB each at a 4096-token context. Upstream keeps them
    for at most 8.
  - The 12-slot run carried one conversation at a time. Concurrent conversations were not run.
- **Speed:** 34 tokens/s when decoding a chat reply. Short prompts run at 80 to 150 tokens/s.

- **GGUF:** AtomicChat's Inkling-2-Mini-AD-Q6_K.gguf against the CPU backend on the same file gives mean KL 0.011,
  top-1 94.7 to 95.4%, at batches of 1, 16, 64 and all 305. With upstream's XMX paths it gives mean KL 15.6. Speed:
  154 tokens/s prompt, 32.2 tokens/s decode.

## Not done or not verified

- The server does not start `xemaya-inkling` for Inkling files. Until it does, the catalog keeps them
  "unsupported".
- Not run: other GGUF quantizations, tool calling, images, long context (above 4096), concurrent
  conversations, the B70, an AOT build, Windows.
- The kernel-level cause of the three wrong XMX paths.
