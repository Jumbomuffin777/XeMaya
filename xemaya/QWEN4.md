<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Qwen 4 (Qwen4-35B-A3B) in XeMaya

Status on 2026-12-03: **XeMaya recognises Qwen 4 files but cannot run Qwen 4 inference yet.** The server side
(tokenizer, chat template, reasoning controls, tool-call parsing) is in place. The GPU engine is not. This page
explains what works, what does not, and what the engine port needs.

## Why the engine refuses the file

Qwen 4's GGUF uses the architecture name `qwen4exp`, the same one as Qwen3.8-Flash-Next. XeMaya's native `qwen4exp`
path was written for Qwen3.8-Flash-Next, and its geometry is fixed at compile time: `ModelGeometry` (`include/strata/core/layout.hpp`) and roughly 200 places in
about 40 source files use these constants. Qwen 4 has a different shape:

| | Qwen3.8-Flash-Next | Qwen 4 (35B-A3B) |
|---|---|---|
| hidden size | 2560 | 2048 |
| layers | 48 + 1 MTP | 40 + 1 MTP (`block_count` 41) |
| attention heads / KV heads | 24 / 2 | 16 / 2 (head size 256) |
| routed experts / used | 512 / top-10 | 256 / top-8 |
| expert FFN | 640 | 512 (shared expert 512) |
| hyper-connections low rank | 320 | 256 |
| Engram (PLE) width | 160 | 128 (`embedding_length_per_layer_input`) |
| attention tensors | separate q / k / v / gate | fused `attn_qkv_gate` [2048, 12288] |
| SSM beta / alpha | separate | fused `ssm_beta_alpha` [2048, 64] |
| hyper-connection inject | separate | fused `hc_attn/ffn_down_inject` [8192, 260] |
| tokenizer pre-type | `qwen35` | `qwen4` (Qwen3.5's split with `ignore_merges`) |
| layers without experts | none | allowed (`expert_count` 0 on a layer: dense FFN) |

Loading a Qwen 4 file now stops at the architecture guard with a message that names Qwen 4. Before, it reported
only the first key that differed. The model catalog (`tools/xemaya/catalog.py`) lists the file as family
`qwen4`, state "unsupported", with the reason.

The plain (runtime-shaped) path that runs Qwen3.5/3.6, GLM-5, DeepSeek-V4.1 and MiniMax-M3 does not take
`qwen4exp` either: it has no hyper-connection, Engram or compressed-attention layers.

## What is done (checked without the model running)

- **Tokenizer:** `tokenizer.ggml.pre = qwen4` (llama.cpp #33626): Qwen3.5's pattern with whole-token matches taken
  first. Checked against the token ids in Qwen/Qwen4-35B-A3B's tokenizer README with the vocabulary read from
  the GGUF header (`tools/test_strata_tokenizer.py`, `STRATA_QWEN4_GGUF=<a Qwen 4 GGUF>`).
- **Chat template:** the model's own template renders. It uses transformers' `{% generation %}` block, which the
  server now accepts. Tool messages use the `tool` role, tool calls use the Qwen3-Coder XML form, and reasoning is
  compact (`<think>…</think>`, no newlines).
- **Reasoning controls, per request:** Qwen 4's template takes `reasoning_effort` `off`, `low`, `high` and `xhigh`
  (default `high`) and raises an error on any other value, so the server adapts each request:
  - `none`, `off` and `minimal` mean thinking off (`enable_thinking=false`, rendered as effort `off`).
  - `medium`, which this model has no level for, becomes `high`. `max` becomes `xhigh`.
  - `enable_thinking` still works as before.
  - `preserve_thinking` (default true in the template) passes through `chat_template_kwargs`.

  The server finds which levels the template accepts by rendering a one-line chat, so other templates are unchanged.
  Tests: `serve/test_reasoning_effort_fit.py` (`STRATA_QWEN4_TEMPLATE=<template file>` also renders the real
  template).
- **Output parsing:** compact reasoning followed by an answer or a tool call, split across stream chunks of any
  size (`serve/test_qwen4_output.py`).
- **Engram file:** see [ENGRAM.md](ENGRAM.md). `--ple` / `--shard` attach a separately published table.

## What the engine port needs

These are in dependency order. Each step needs a GPU run against llama.cpp's output to check it.

1. **Make the geometry a runtime value.** Read `ModelGeometry` from the GGUF (the plain path already does this for
   its models) and replace the compile-time constants in the qwen4exp path. This includes the router's
   fixed top-10, the PLE width of 160, and the head counts the attention kernels use as template arguments. Qwen3.8
   must still produce the same tokens.
2. **Fused tensors.** Either split `attn_qkv_gate`, `ssm_beta_alpha` and the inject tensors into views when
   loading (cheapest), or add GEMV kernels for the fused shapes. Views are enough if each part's rows are
   contiguous, which their published shapes suggest.
3. **Dense layers.** Run a layer with `expert_count` 0 as a dense FFN.
4. **Compressed attention (`compress_ratios`)**, including the MTP layer's ratio of 4. Port it from llama.cpp
   #33626 and check it against llama.cpp layer by layer.
5. **MTP:** the main file contains the `nextn` tensors. The separate `mtp-*.gguf` is the same layer for
   quantizations that leave it out.
6. **Vision:** the `mmproj` files go through the existing image-encoder path once the text model runs.
7. **Long context:** the KV cache size comes from the runtime head count. The 1M context needs the existing
   paged/host KV tiers, which have not been measured for this model.

Expert kernels are not expected to block the port. Unsloth's UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL and UD-Q8_K_XL use
these expert pairs: IQ4_XS/Q4_K, Q4_K/Q6_K, Q5_K/Q5_K, Q5_K/Q6_K, Q6_K/Q6_K and Q8_0/Q8_0, plus BF16 for the MTP
layer in UD-Q8_K_XL. All of them pass the GPU dispatch rule (`gpu_expert_supported`, which mirrors
`native_expert_supported`) at 2048 × 512. No parity run has been done at that shape yet.

## Verification still owed

Nothing here has run Qwen 4 inference. That needs the engine port above, then the model's weights, checked against
llama.cpp's output at each quantization that is to be supported.
