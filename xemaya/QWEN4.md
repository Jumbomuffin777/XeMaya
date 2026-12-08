<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Qwen 4 (Qwen4-35B-A3B) in XeMaya

Status on 2026-12-04: **Qwen 4 runs in XeMaya's plain (runtime-shaped) engine on an Intel Arc GPU, including its MTP
layer.** Correctness has been checked against llama.cpp on one quantization (unsloth UD-Q8_K_XL) with a few prompts.
That is not yet enough to call the model supported: see "Not verified" below.

On 2026-12-05, on an Arc Pro B60 (UD-IQ4_XS): retrieval is exact at 32K, 64K, 98K and 127K tokens, and a tool
call round trip through `--serve` works. The batched prompt path's output is not token-identical to the decode
windows' (the cause is not found), and the GPU's copy engine faulted twice (see below). Measured in the same
session as llama.cpp b12973 on the same card (see "Decode against llama.cpp"), XeMaya now decodes faster at every
measured context (1K to 127K tokens), with MTP on and off. Since the selection's attention moved to the split-K
kernel, decode stays at 59-64 tok/s without drafts and 73-79 tok/s with `--spec 3` up to 127K tokens.

On 2026-12-07 (0.3.0): an int8 K/V cache with the selection gives 1M cells on a 32 GB card, `--vision` reads pictures,
and the abliterated GSQ-RCO IQ3_XXS file has a recipe for each of the B70, B65 and B60 (next section).
On 2026-12-07 (0.3.1): the server streams a turn's reasoning once, and SC117's MTP update of the file is measured
on the three cards (the section after the 0.3.0 recipes).

## The 0.3.0 recipes: abliterated GSQ-RCO IQ3_XXS on the B70, B65 and B60 (2026-12-07)

The file is SC117's Qwen4-35B-A3B-abliterated GSQ-RCO IQ3_XXS (two shards): experts in IQ2_XXS, IQ2_XS, IQ3_XXS,
IQ3_S, IQ2_S and IQ1_M, the MTP block in Q4_K. The n-gram (Engram) table is ISTA-DASLab's BF16 table, attached with
`--ple` and mapped read-only, so the three processes on one host share it. Pictures: the model's BF16 `mmproj` read by
`strata-vision` (llama.cpp b12973's encoder) on the CPU with 8 threads.

```
strata --serve --native Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-ngram-BF16.gguf --max-context <cells> --kv int8 --spec 2 --vision
```

| Card (VRAM) | `--max-context` | Experts in VRAM (engine log) | Decode tok/s | Prefill tok/s, 18,944 tokens |
| --- | ---: | --- | ---: | ---: |
| B65 (32 GB) | 1,048,576 | 10,496 of 10,496 (11.70 GiB) | 73.0–84.9, mean 77.3; 99.4 on a short request | 1,189 (with `--spec 3`) |
| B60 (24 GB) | 524,288 | 10,250–10,373 (250–253 a layer) | 71.8–81.2, mean 75.8 | 963 |
| B70 (32 GB) | 1,048,576 | 10,496 of 10,496 (11.70 GiB) | 54.5–90.6, mean 67.0 | 888 |
| llama.cpp b12973 Vulkan, same files | | | 17.7–21.8 | 174 |

- **Conditions:** live services, not a controlled benchmark. Greedy, `reasoning_effort` low, 400-token answers to three
  prompts; speeds from the server's `timings`. The B70 was serving another client during its runs. Text and picture
  probes at `reasoning_effort` xhigh answered correctly on all three cards. Decode is at short contexts; a filled 1M
  context was not measured.
- **The prompt:** the slow prompt reading seen before came from `--prompt-chunk 0` (the decode windows). The default
  batched path is the one above.
- **Drafts:** `--spec 2` (one MTP draft) decoded faster than `--spec 3` and `--spec 4` on this file.
- **K/V:** `qwen4exp` takes `--kv fp16` or `--kv int8`; the selection's split-K kernel and the dense rows' kernel read
  int8 since 1b070f23b. Only `XEMAYA_QWEN4_ATTEND=gather` needs FP16 and turns `--kv int8` off.
- **Not available:** `--suffix-draft` on `qwen4exp`.

## The 0.3.1 MTP measurements: SC117's MTP update on the B70, B65 and B60 (2026-12-07)

SC117 published an MTP update of the abliterated GSQ-RCO IQ3_XXS file
(`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF`). On the live services of 2026-12-07 — the BF16 n-gram table with
`--ple`, int8 K/V with `--kv int8`, MTP drafting with `--spec 3` — it measured:

| Card | `--max-context` | Greedy decode, tok/s | Sampled decode, tok/s | Prefill, tok/s |
| --- | ---: | --- | ---: | ---: |
| B70 (32 GB) | 1,048,576 | **108.7** | 83.2 | **1,907** |
| B65 (32 GB) | 1,048,576 | **83–88.1** | 64.5 | **1,220** |
| B60 (24 GB) | 524,288 | **76.6** | 61.5 | **1,087** |

These are the latest measurements on this file; they do not erase the 0.3.0 records where those were higher (B65's
99.4 on a short request; B60's 81.2 decode). Conditions and details:
[RELEASE-0.3.1.md](RELEASE-0.3.1.md#recipes-and-speed).

## How a qwen4exp file is run

Qwen 4 and Qwen3.8-Flash-Next share the architecture name `qwen4exp`. A file whose shape is the one the native engine
has built in (Qwen3.8-Flash-Next) still goes to the native engine. Any other qwen4exp file, Qwen 4 included, goes to
the plain engine, which reads its shapes from the GGUF (`src/core/plain_qwen4.cpp`, `src/kernels/xe/qwen4.cpp`). The
plain engine follows llama.cpp's qwen4exp graph (#33626, 74e7f4465):

- **Hyper-connections:** the residual is 4 streams. Before each sub-layer a mixer (RMS norm per stream, the fused
  `hc_*_down_inject` product, SiLU, `hc_*_up`, a sigmoid-gated mean) makes the sub-layer's input. After it, the
  output enters each stream with weight 2 sigmoid(inject). The output mixer (`output_hc_*`) replaces the final norm.
- **Fused tensors:** `attn_qkv_gate` (qkv | z) and `ssm_beta_alpha` (beta | alpha) are one product each, split after.
  The GDN output gate is a sigmoid (Qwen3.5/3.6 use SiLU).
- **PLE (Engram) at layer 1:** the n-gram hash on the host, the table rows dequantized from the file's mapping, the
  key/value products, the per-stream gate, and the dilated causal convolution over a ring of past rows kept by
  position. The token history is part of the conversation state.
- **QSA attention:** up to top_k + ratio - 1 (2051) cells the attention is dense, which is exactly what the model
  computes there. Past that the indexer chooses: raw indexer keys in a ring by position; each closed 4-cell block's
  key pooled, normed and rotated to its first cell; the queries normed and rotated; the top 512 blocks plus the
  open block attended. One known difference from llama.cpp: when the open block has fewer than 3 cells, the
  selection's fixed width takes the remaining cells from the next-best block, where llama.cpp keeps whole blocks
  only. `XEMAYA_QWEN4_DENSE=1` attends every cell instead (a comparison aid, not the model's attention).
- **MTP (layer 40):** `eh_proj` of [enorm(token) | hnorm(stream)] for each stream of the trunk's residual (before the
  output mixer), the block as in the trunk (its experts are BF16), then its own head mixer (`nextn.hc_head_*`).
  `--spec N` drafts with it as for Qwen3.5/3.6.

`XEMAYA_Q4_TRACE=FILE` writes each window's rows at six points of every layer, for comparison with
`llama-eval-callback`.

## Verified on an Intel Arc Pro B65 (32 GB), UD-Q8_K_XL

The reference is llama.cpp 74e7f4465 on the CPU backend, greedy, with each step's top-5 log-probabilities.

| Check | Result |
|---|---|
| Chat prompt "capital of France", effort off (35 tokens) | Same 2 tokens (`Paris`, `<\|im_end\|>`). The runner-up log-probs are 12.115 vs 12.171 and 9.855 vs 9.866. |
| Per-layer trace, 5-token prompt | Every traced point is within 1% of the reference through layer 15. A routing near-tie at layer 16 (token 2's eighth expert) causes the later drift. |
| Open text prompt, 24 steps | Greedy output first differs at step 2, where the reference's own top two are 0.021 apart. Fed the reference's tokens at steps 3, 10, 11, 17, 18 and 19, the top-1 token matches each time. The chosen token's log-prob is within 0.2. The worst difference over the reference's top-5 is 1.1. |
| Retrieval over 3,360 tokens (840 blocks, top 512 kept) | Same 20 tokens: "The vault code is 7319 and the courier is named Ottoline Brack." The worst top-5 log-prob difference is 2.8 with the selection and 2.9 with dense attention. |
| MTP, 200 tokens | Greedy output identical with and without drafting. One draft a window: 86.8% accepted. `--spec 4`: 43% of drafts accepted, 2.29 tokens a window. |

Speed on the B65, with experts beyond its VRAM in pinned RAM:

| Run | Speed |
|---|---|
| Decode, no drafts | 35.6 tok/s |
| Decode, one draft a window | 47.9 tok/s |
| Decode, `--spec 4` | 40.3 tok/s |
| Prompt, 3,360 tokens | 55 tok/s |
| Decode after the 3,360-token prompt | 26 tok/s |

One 200-token run decoded at 1.1 tok/s and did not reproduce. In that run the adaptive tier sent most windows to the
CPU pool; the cause is not known.

## Measured on an Intel Arc Pro B60 (24 GB), UD-IQ4_XS

Unsloth's Qwen4-35B-A3B UD-IQ4_XS (two shards, 32 GB with the PLE table). Every routed expert of the 40 trunk layers
fits in the B60's VRAM (10,240 slots, 16.25 GiB; 10,496 and 16.77 GiB with the MTP layer's), so no expert is read
over PCIe while decoding. The prompts are the first 512, 8,192 and 32,768 tokens of a text (XeMaya's own
documents); greedy decoding; `--max-context` 4096 for the 512-token prompt, 16,384 and 40,960 for the longer ones,
so the QSA selection is on in every run. The prompt runs in decode windows (the code at 27fb0f344 with the fix
below).

| Run | Speed |
|---|---|
| Prompt, 512 tokens | 136 tok/s (112-115 with the MTP layer loaded) |
| Prompt, 8,192 tokens | 63.6 tok/s (128.7 s) |
| Prompt, 32,768 tokens | 61.9 tok/s (529.6 s) |
| Decode after 512 tokens, no drafts (`--spec 0`) | 52.7 tok/s |
| Decode after 512 tokens, `--spec 3` (the default) | 53.9 tok/s: 57.6% of drafts accepted, 2.14 tokens a window |
| Decode after 512 tokens, `--spec 4` | 45.2 tok/s: 42.3% accepted, 2.26 tokens a window |
| Decode after 8,192 / 32,768 tokens, no drafts | 37.8 / 38.1 tok/s |

Peak VRAM (the B60's used memory, sampled every 2 s): 19.2 GiB without the MTP layer and 20.1 GiB with it at 4,096
cells; 19.5 GiB at 16,384 and 20.6 GiB at 40,960 cells. Peak host RSS: 19.4 to 20.1 GB at 4,096 cells, 22.9 GB at
16,384 and 27.2 GB at 40,960 (the experts' pinned copy is 16.8 GB of it). Greedy output is identical with `--spec`
0, 1, 3 and 4. `--spec 1` drafts nothing (one token a window).

Before the fix, this file stopped at the first draft window of 3 or more tokens: the MTP layer's `eh_proj` input
has hc rows a token, and the rows were quantized in one launch, which takes at most 8. Why the Q8_K_XL run above with
`--spec 4` did not stop is not established.

For comparison (measured by others on the same B60 with the same file, not by XeMaya's runs): llama.cpp's SYCL
backend reads a prompt at 182 tok/s at 2K tokens, 167 at 107K and 146 at 214K, and decodes at about 47 tok/s short
and 36-38 tok/s at long context. (Its aborts during MTP drafting were seen on another configuration, a Q8 file on two
other Arc cards, not on the B60.)

## The batched prompt path on the B60 (2026-12-05), UD-IQ4_XS

The prompt now runs in chunks of batched products (`plain_prompt_qwen4.cpp`; `--prompt-chunk 0` still selects the
decode windows). Rows whose own context is at most top_k + ratio - 1 cells take the dense attention, which is the
model's there: the batched selection over those rows gave first-step log-probs up to 4.2 away from the windows' on
a 42-token chat prompt (why is not established).

**Not token-identical to the windows.** Five fixed chat prompts (34 to 1,634 tokens, effort off), greedy, 128 new
tokens, `--max-context 4096`, batched against `--prompt-chunk 0`:

| Prompt | Tokens | Top-1 equal through step | KL mean while equal |
|---|---|---|---|
| Why the sky is blue | 34 | parts at step 0 (windows 0.78 apart, batched 0.03) | - |
| Fibonacci function | 42 | 25 | 1.3e-2 |
| Train arrival | 58 | 122 | 2.9e-3 |
| Planets list | 45 | 34 | 3.2e-2 |
| Summary of 1,600 tokens | 1,634 | 6 | 2.0e-2 |
| 8,192 tokens of text, `--max-context 16384` | 8,192 | 15 (a near-tie, 0.002 apart) | 1.9e-2 |

Every output is coherent and answers the prompt. The windows are deterministic (two runs, logits bit-identical).
Every product in FP16 instead of int8 activations (`STRATA_PLAIN_DENSE_MMQ=0 STRATA_PLAIN_MMQ=0`) does not close the
gap (KL 2.6e-2 and 5.4e-2 on two of the prompts), so its source is not only the int8 activations; it is not found.
Which path is nearer llama.cpp on these prompts was not measured.

**Long-context retrieval** (a fact at a depth of a long document, the question after it, effort off, `--spec 0`):

| Prompt | Context | Depth | Answer | Prompt speed | Decode after |
|---|---|---|---|---|---|
| 32,728 tokens | 40,960 | 50% | exact | 309.5 tok/s (105.8 s) | 36.6 tok/s |
| 65,496 tokens | 73,728 | 50% | exact | 301.3 tok/s (217.4 s) | 37.2 tok/s |
| 65,496 tokens | 73,728 | 90% | exact | 306.2 tok/s (213.9 s) | 37.0 tok/s |
| 98,264 tokens | 106,496 | 50% | exact | 296.7 tok/s (331.2 s) | 35.9 tok/s |
| 126,936 tokens | 135,168 | 50% | exact | 293.8 tok/s (432.0 s) | 36.3 tok/s |

**`--serve`, tool calls:** the OpenAI-compatible endpoint (`serve.server --engine strata`, `--max-context 32768`)
with one tool (`get_weather`), `temperature` 0, `reasoning_effort` `off` and `high`: each request returned
`finish_reason: tool_calls` with a valid call (`{"city":"Lisbon","unit":"celsius"}`); the tool's result sent back
gave a correct final answer ("The weather in Lisbon right now is **19°C** with clear skies."). Passed through both
the windows and the batched prompt path. Not checked: streaming tool calls, several tools or calls in one turn,
long agent sessions.

**Speed against llama.cpp on the same B60 (superseded by "Decode against llama.cpp" below).** XeMaya's numbers
are measured (greedy, `--spec 0` unless noted); llama.cpp's were measured by others with the same file (b12973,
SYCL, 262,144-cell slot, 10 expert layers on the CPU, q8_0 KV), not in the same session:

| | XeMaya | llama.cpp |
|---|---|---|
| Decode, short context | 52.7 tok/s (53.9 with `--spec 3`) | about 47 tok/s |
| Decode after 8K / 32K | 37.0 / 36.6 tok/s | 36-38 tok/s (long context) |
| Prompt, 512 / 1,634 tokens | 708 / 499 tok/s | 182 tok/s at 2K |
| Prompt, 8,192 tokens | 324.5 tok/s | - |
| Prompt, 32,728 tokens | 309.5 tok/s | - |
| Prompt, 65,496 / 98,264 / 126,936 tokens | 301.3 / 296.7 / 293.8 tok/s | 167 tok/s at 107K |
| Prompt at 160K / 214K tokens | not run | about 157 / 146 tok/s |

What this does not show: llama.cpp holds a 262,144-cell slot on the B60 with a q8_0 cache and 10 expert layers on
the CPU; XeMaya keeps every expert in VRAM and an FP16 cache (`--kv int8` is off with the selection), and was run up
to 135,168 cells here (17.2 GiB free before the expert tier at that size). The 3,360-token B65 comparison is still the only one against llama.cpp's log-probs.

One load (01:53 UTC, a 34-token prompt, the experts' RAM copy a registered mapping, the host's free 2 MiB blocks
short of the arena) stopped with a copy-engine page fault on the B60 (`Engine memory CAT error`, `class=bcs`,
engine reset); the driver recovered. Every later run used `STRATA_ARENA_HOST_USM=1` (the copy in host USM blocks)
and none faulted (about 40 runs). Whether the registered mapping causes it is not established.

## Decode against llama.cpp, same session on the B60 (2026-12-05)

Both engines ran back to back on the same B60 with the same file (UD-IQ4_XS) and the same prompts, which are the
first 1,024, 32,768, 98,304 and 126,976 tokens of one text (XeMaya's own documents, plain text, no chat
template). Both used a 135,168-cell context, an FP16 cache, every expert in VRAM (llama.cpp `--n-cpu-moe 0`), greedy
decoding and 256 new tokens a run (llama.cpp `ignore_eos`). Each context has three runs. The first reads the prompt;
the other two decode only (llama.cpp's prompt cache, XeMaya's prompt checkpoint). The table gives the median of the
three.

- MTP on means llama.cpp `--spec-type draft-mtp --spec-draft-n-max 3` and XeMaya `--spec 3`.
- llama.cpp b12973 ran with the SYCL backend, the B60 profile's batch sizes (1,024/256), 12 threads, flash
  attention, and the PLE table on the CPU.
- XeMaya ran `--serve`, through its own driver of the engine's protocol, with `STRATA_ARENA_HOST_USM=1`.

Decode (tok/s), median of 3:

| Context | llama.cpp, MTP off | XeMaya, MTP off | llama.cpp, MTP on | XeMaya, MTP on |
|---|---|---|---|---|
| 1,024 | 59.9 | **63.8** | 54.9 | **73.4** |
| 32,768 | 41.7 | **62.4** | 46.2 | **73.7** |
| 98,304 | 25.5 | **60.4** | 33.8 | **77.8** |
| 126,976 | 21.9 | **59.7** | 31.2 | **78.6** |

Draft acceptance with MTP on: llama.cpp 36 / 42 / 46 / 50%; XeMaya 51 / 56 / 63 / 65% (1K / 32K / 98K / 127K).

Prefill (tok/s, one run each, MTP off; llama.cpp read only the part of each prompt its cache did not hold, and
XeMaya did the same at 127K):

| Prompt | llama.cpp | XeMaya |
|---|---|---|
| 1,024 tokens | 1,074 | 560 (the first request after the load) |
| 32,768 tokens | 950 (31,748 read) | 1,021 |
| 98,304 tokens | 558 (65,540 read) | 918 |
| 126,976 tokens | 398 (28,676 read) | 746 (28,670 read) |

- **Before this change:** XeMaya at the same settings decoded at 46.9 / 38.2 tok/s at 1K / 32K without drafts and
  45.1 / 36.4 tok/s with `--spec 3` (`XEMAYA_QWEN4_ATTEND=gather`, the previous kernels). It read the 32K prompt at
  332 tok/s.
- **What changed:** the selection's attention (past top_k + ratio - 1 cells, the model's QSA) first copied each
  row's 2,051 cells into a scratch buffer, then ran a kernel with one work-group a head. That pair now runs as
  `qsa_decode_attn_batch`, the split-K kernel that reads the cells from the pools through the selection. The decode,
  the MTP layer and the batched prompt's selection rows all take it.
- **Profile:** `XEMAYA_DECODE_PROFILE=1` (no graph, the stream waited for at each part) put the attention at
  11.3 ms of a token at 32K before the change and 1.3 ms after. `=2` splits the mixers and the GDN further.

**Correctness of the change:**

- **Retrieval:** a needle at 50% of 98,264 and of 126,936 tokens (`--spec 3`, 135,168 cells) is answered exactly.
- **`--serve` tool calls:** the tool call round trip passes with `reasoning_effort` `off` and `high`, using the
  batched prompt path at 32,768 cells.
- **MTP identity:** greedy output with `--spec 0` and `--spec 3` is bit-identical over 256 tokens after the 32K
  prompt, when both read the prompt in chunks of the same size.
- **Against the previous kernels:** greedy output after the 32K prompt equals the old pair's through step 14 and
  parts at a near-tie (top-2 gaps 0.14 / 0.15). With the new prompt path it parts at step 2 (gaps 0.16 / 0.05).
  The new path's first 12 tokens there are llama.cpp's.
- **Smaller configuration:** with 8 GiB of VRAM, 4 GiB allocations and no XMX (`STRATA_VRAM_LIMIT_MIB=8192
  STRATA_MAX_ALLOC_MIB=4096 STRATA_NO_XMX=1`, 8,192 cells, a 4,096-token prompt), the 32 greedy tokens are the
  full configuration's.

**Not settled:**

- The prompt's chunk size changes the output: 1,024 against 2,048-token chunks put the first-step logits up to 1.6
  apart. The engine picks the chunk size from free VRAM, which is smaller with the MTP layer loaded.
- At 135,168 cells with the MTP layer, 9,881 of 10,496 experts fit in VRAM. The rest are read from RAM.

**Copy engine:** a second fault came at 03:41 UTC with `STRATA_ARENA_HOST_USM=1`. The engine was sent SIGTERM
while it read a 98K prompt, and the copy engine faulted on a host address (`EngineClass 3 bcs`, engine reset); the
driver recovered. About 20 other starts with the variable set did not fault while they were left to finish. The host
USM copy therefore does not rule the fault out, and the variable stays an opt-in.

## Not verified, or not done

- Comparison with llama.cpp of quantizations other than UD-Q8_K_XL (UD-IQ4_XS and the abliterated GSQ-RCO IQ3_XXS
  have run, without it), and the separate `mtp-*.gguf`.
- Contexts past those above filled with text: the 1M context is allocated and served on the B65 and B70, but
  neither speed nor retrieval was measured with it full. Whether the indexer's chosen blocks equal llama.cpp's (only the
  output was compared).
- Output identity between the batched prompt path and the windows (see above), and a llama.cpp comparison of either
  past the B65's short prompts.
- Splitting the model across GPUs, and layers with `expert_count` 0 (none in this file). Pictures (`mmproj`) were
  probed on the 0.3.0 file only.
- The OpenCL CPU device (a development aid) gave different log-probs from both llama.cpp and the GPU. Not
  investigated.
- (Fixed in 0.3.0) `--kv int8` was turned off when the selection ran; now only the gather comparison needs FP16.

## Server side (checked without the model running)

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

