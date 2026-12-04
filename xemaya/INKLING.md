<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Inkling on Intel Arc in XeMaya

Status on 2026-12-03: **XeMaya recognises Inkling GGUFs but cannot run them.** The model catalog lists
`inkling2` and `inkling2_loop` files as family `inkling`, state "unsupported", and does not offer to start them. No
Inkling engine code is in XeMaya yet.

## Upstream

Upstream Strata runs Inkling in its own engine, separate from the Qwen/GLM/DeepSeek engine XeMaya is built from:
`engine/src/inkling2`, MIT-licensed. It has its own GGUF loader, CPU host kernels, a serve loop, and backends for
CUDA, HIP, Metal and SYCL. The SYCL backend (`engine/src/inkling2/sycl`, built as `strata-inkling-sycl`) targets
Arc Alchemist (dg2) and Battlemage (bmg_g21, bmg_g31) with 16-wide subgroups only.

Strata PR #7153, *"[Engine] SYCL (strata-inkling): implement #6627 prompt-end and shared-prefix checkpoints"*,
merged 2026-12-02 and released in v0.2.24, changes only `sycl/ink_sycl_backend.cpp`:

- **Cause.** The SYCL backend inherited the base backend's `save_prompt_checkpoint` / `restore_prompt_checkpoint`,
  which return false. On Arc, every turn of a conversation was therefore prefilled again from token 0, while CUDA,
  HIP and Metal resumed from the checkpoint.
- **Fix.** It saves the recurrent and windowed state the model carries between turns (the ShortConv histories,
  the sliding-window KV ring windows and the DSpark draft slot) to host memory and copies it back on restore. It
  is bounded by `kMaxCkptSlots = 8` slots and `kMaxHostCkptBytes = 256 MiB` per slot.

## Porting plan

The goal is to adapt the code to XeMaya's build and runtime, not to copy it in unchanged.

1. **Vendor the engine with its notices.** Add `engine/src/inkling2` (core and `sycl/` only, about 10.5 K lines for
   the core and 6.7 K for SYCL) under its MIT license and copyright lines, recording the upstream commit. XeMaya's
   own files stay LGPL-3.0-or-later AND MIT.
2. **Build it with XeMaya's toolchain.** That means icpx with `XEMAYA_ALLOW_ICPX`, the same AOT targets as the main
   engine, and no `reqd_sub_group_size(8)`.
3. **Apply XeMaya's Intel Graphics Compiler rule.** The main engine turns off IGC's GEP simplification
   (`IGC_EnableGEPSimplification=0`) on Xe2+ GPUs with the affected IGC versions (`src/core/device.cpp`). The
   Inkling binary must start under the same rule or be checked to be unaffected.
4. **Derive the checkpoint limits.** Replace the fixed 8 slots and 256 MiB with limits computed from the model's
   state size and the host RAM the server's conversation cache already accounts for. That way a long-context
   conversation is not refused its checkpoint, and several engines on one host do not over-commit.
5. **Integrate with the server.** The server starts the Inkling binary for `inkling2*` files, with the same
   template, tool-call and reasoning handling as other models, and the catalog changes the family to
   "experimental".
6. **Verify on Arc**, with the model downloaded and authorized:
   - architecture and tokenizer IDs against the reference;
   - the kernels for each quantization the published files use;
   - a forced-token comparison with upstream's binary on the same GPU;
   - memory fit on B70, B65 and B60;
   - multi-turn checkpoint reuse (the #6627 behaviour);
   - tool calling and long context.

Nothing in steps 1 to 6 has been done.
