<!--
SPDX-FileCopyrightText: 2026 the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Changelog

## 0.4.0 — 2026-12-24

### Added

- [@sheigl](https://github.com/sheigl) contributed [NemoChonk-Nano-95B support](https://github.com/Jumbomuffin777/XeMaya/pull/8).
  The catalog discovers the model, MTP head and Pixtral projector. The server handles Mistral v15
  thinking and tool calls. The [standalone SYCL engine](INSTALL.md#nemochonk) builds separately.
- GLM-5.3 now runs the three KDA short convolutions and saves their snapshots in one kernel launch
  (thanks to [@khayashi4337](https://github.com/Jumbomuffin777/XeMaya/pull/6)). Set `STRATA_KDA_CONV3=0` for the previous path.

### Fixed

- **A stop in the middle of a prompt** (SIGTERM or SIGINT) parks the engine's own threads, drains the GPUs' queues and
  waits 50 ms (`STRATA_STOP_SETTLE_MS`) before the exit, so the runtime's direct-submission rings on the copy engine
  stop before the xe driver frees the VM (#4, a stopgap; the driver fix is upstream's). A drain that waits on a parked
  thread releases them after 1.5 s. `STRATA_STOP_PARK=0` skips the parking. Not yet run on a GPU.
- **The build with Ubuntu 24.04's kernel headers** (linux-libc-dev 6.8): `src/core/device.cpp` read `ip_ver_major`
  from the xe uapi header, which 6.8's `drm/xe_drm.h` does not have. It now reads those 2 bytes by their place, so
  older and newer headers both build (reported in #4).

## 0.3.1 — 2026-12-07

One server fix and the latest Qwen 4 MTP measurements. The engine is unchanged from 0.3.0. Qwen 4 is still
experimental; still **Linux and Intel Arc GPUs**. What was not checked is in the release notes
(`xemaya/RELEASE-0.3.1.md`).

### Fixed

- **The streamed reasoning is sent once.** The OpenAI stream carried a turn's reasoning text in two fields,
  `reasoning_content` and `reasoning` — "the same text, for a client that reads either" — so a client that read both
  showed it twice (Frontier 0.10.2's H-3 saw it from its side and reads one field now). The server sends
  `reasoning_content` alone; `serve/test_reasoning_once.py` covers the stream.

### Measured

- **Qwen 4 MTP on the three Arc Pro cards** (2026-12-07, live services): SC117's MTP-updated abliterated GSQ-RCO
  IQ3_XXS, the BF16 n-gram table (`--ple`), int8 K/V (`--kv int8`) and `--spec 3`. B70: greedy **108.7 tok/s**,
  sampled 83.2, prefill **1,907** (1,048,576 cells). B65: greedy **83–88.1**, sampled 64.5, prefill **1,220**
  (1,048,576 cells). B60: greedy **76.6**, sampled 61.5, prefill **1,087** (524,288 cells). SC117
  (`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF`) published the MTP improvements. The 0.3.0 records stand where they
  were higher: B65's 99.4 on a short request and B60's 81.2 decode.

## 0.3.0 — 2026-12-07

Qwen 4 (Qwen4-35B-A3B) now runs with **a 1M-token context on a 32 GB card**, reads **pictures**, and has a recorded
recipe for each of three Arc Pro cards. It is still experimental; still **Linux and Intel Arc GPUs**. What was
not checked is in the release notes (`xemaya/RELEASE-0.3.0.md`).

### Added

- **Qwen 4 with an int8 K/V cache and the QSA selection** (`--kv int8`): the selection's split-K kernel and the dense
  rows' kernel read int8 pools, so a 1,048,576-cell context fits on a 32 GB Arc Pro B70 or B65 with every expert in
  VRAM, and 524,288 cells on a 24 GB B60. Only the gather comparison (`XEMAYA_QWEN4_ATTEND=gather`) still needs FP16.
- **Qwen 4 pictures** (`--vision` on `qwen4exp`): a file whose rotation is imrope sections 11/11/10/0 over 64 dims is
  read as Qwen 4; picture cells hash as `<|image_pad|>` (the file's `ple.image_token_id`) in the n-gram table. The
  picture reader is the model's `mmproj` through `strata-vision` (llama.cpp b12973's encoder, on the CPU).
- **`--api-key-file`** (and `api_key_file` in a server config): the key read from a file, llama.cpp's form, so it
  stays out of the process list.
- **Checked file:** SC117's Qwen4-35B-A3B-abliterated GSQ-RCO IQ3_XXS (mixed IQ2_XXS / IQ2_XS / IQ3_XXS / IQ3_S /
  IQ2_S / IQ1_M experts, a Q4_K MTP block) with the separately published BF16 n-gram table, which several processes
  map read-only.

### Faster

- Measured with the batched prompt (the default): an 18,944-token prompt reads at 888 to 1,189 tok/s on the three
  cards, against 174 tok/s for llama.cpp b12973's Vulkan backend with the same files. The slow prompts seen in testing
  came from `--prompt-chunk 0` (the decode windows).
- `--spec 2` (one MTP draft) decodes faster than `--spec 3` or `--spec 4` on this file.

### Known

- `qwen4exp` takes `--kv fp16` or `--kv int8` only; `--suffix-draft` is not available for it.

## 0.2.0 — 2026-12-05

Adds **Qwen 4** (Qwen4-35B-A3B, in the plain engine) and **Inkling** (upstream Strata's engine, built for Arc), both
experimental; the rest of the release is fixes and two speed-ups for Qwen 4. Still **Linux and Intel Arc GPUs**. What
was not checked is in the release notes (`xemaya/RELEASE-0.2.0.md`).

### Added

- **Qwen 4 (`qwen4exp`, 2048 wide, 40 layers, 256 experts) runs in the plain engine**: hyper-connections, the fused
  projections, the PLE (Engram) table at layer 1, the QSA attention with its top-512 block selection, and the MTP layer
  for `--spec N`. Checked on an Arc Pro B65 (UD-Q8_K_XL) against llama.cpp 74e7f4465 and on an Arc Pro B60
  (UD-IQ4_XS) for retrieval up to 127K tokens and tool calls through `--serve`. Its chat template's `reasoning_effort`
  levels are mapped per request. See `xemaya/QWEN4.md`.
- **Inkling 2 Mini (and its GGUF) runs in upstream Strata's engine** (v0.2.25, with #7153's prompt checkpoints),
  built by `tools/xemaya/build_inkling.sh` as `xemaya-inkling`. The server does not start it yet. See `xemaya/INKLING.md`.
- `--engram auto|ram|lock|mmap` places the Engram table in host memory; `--ple` and `--shard` attach a table published
  separately from its model.

### Faster

- **Qwen 4's selected attention** (past top_k + ratio - 1 cells) runs as one split-K kernel (`qsa_decode_attn_batch`)
  instead of a copy and a one-work-group-per-head kernel: decode on the B60 at 32K 38.2 -> 62.4 tok/s without drafts
  and 36.4 -> 73.7 with `--spec 3`; the attention's share of a 32K token 11.3 -> 1.3 ms.
- **Qwen 4's prompt in chunks of batched products** (`plain_prompt_qwen4.cpp`; `--prompt-chunk 0` keeps the decode
  windows): 32,728 tokens read at 309.5 tok/s on the B60 (`xemaya/QWEN4.md`).

### Fixed

- **Special tokens** (CONTROL and USER_DEFINED) are their text, not the byte-level table's mapping: a DeepSeek-V4.1
  reply containing `<｜DSML｜...>` raised `KeyError` and failed with a 400, DSML tool calls included (#2).
- **DeepSeek-V4.1 IQ1_M files** whose down projection is IQ1_S load: the GPU expert dispatch takes IQ1_S (#3).
- **`--spec N` on a model without an MTP layer** (DeepSeek-V4.1, MiniMax-M3) is refused with the reason, before the
  load where possible (#5). The refusal names what the engine does instead.
- **Adaptive tier copies** go through the copy stream only from registered memory; other blobs take the pinned staging
  path (#4, hardening; the copy-engine fault's cause is not established).
- **Inkling on Battlemage** (B65): upstream's SYCL backend gave wrong logits (mean KL 15.5); three joint_matrix (XMX)
  paths are off on Battlemage unless `XEMAYA_INK_XMX=1`. A 2048-token prompt reads at 152 tok/s instead of 678 with the
  wrong kernels; decode is unchanged.

### Known change

- Qwen 4's batched prompt is not token-identical to the decode windows' prompt (mean KL 2.9e-3 to 3.2e-2 on five chat prompts;
  the cause is not found). `--prompt-chunk 0` gives the windows.

## 0.1.0-beta.1 — 2026-11-12

The first beta, still **Linux and Intel Arc GPUs**. Since the alphas the three model families have each been run
against a reference or a recorded benchmark again after the changes below; what remains unchecked is in the release
notes (`xemaya/RELEASE-0.1.0-beta.1.md`).

### Faster

- **DeepSeek-V4.1-Flash, a model larger than the VRAM (the regular 384-expert file on B70 + B65):** prefill
  20.0 -> 36.3 tok/s at 576 tokens, 36.5 -> 71.6 at 2,048 and 35.2 -> 91.8 at 8,192; the tokens after the prompt
  12.8 -> 14.7, 11.3 -> 16.2 and 8.4 -> 15.9 tok/s. The generated tokens are the same.
  - An expert the VRAM does not hold is read from the files straight into pinned memory
    (`XEMAYA_PROMPT_PINNED_READS=0` turns it off).
  - The VRAM tier's fill after a prompt reads 16 experts side by side (`XEMAYA_TIER_FILL_BATCH=0`).
  - The experts a prompt's chunk uploads stay in the tier's free slots, so the next chunks do not read them again
    (`XEMAYA_PROMPT_KEEP=0`). GLM-5.3-Flash prompts take the same path.
- **Qwen3.8-Flash-Next decode with drafts (B70 + B65, 26.8K prompt):** 77.3 -> 79.4 tok/s on code, 58.0 -> 59.9 on
  prose: the draft layer's attention on the matrix engines (`XEMAYA_MTP_ATTN=ref` turns it off) and the draft head's
  2-bit rows in bit planes (`XEMAYA_DRAFT_HEAD=ref`).

### Added

- `XEMAYA_EXPERT_UNBUFFERED=1` (opt-in, Linux): a prompt's experts are read past the file cache. Faster prompts for a
  model larger than the RAM, slower first tokens after a short prompt; the numbers are in
  `xemaya/benchmarks/2026-11-11-ds41-flash-prefill/`.
- `STRATA_PROMPT_PROFILE=1` and `STRATA_MTP_PROFILE=1` say more about where a prompt's and a draft step's time goes.

### Known change

- GLM-5.3-Flash Maya-S v2 agrees with its chat-agent reference at 125 of 128 forced tokens (126 before; the same
  median and maximum difference): the VRAM tier holds other experts after the prompt. `XEMAYA_PROMPT_KEEP=0` gives
  the earlier tier.

## 0.1.0-alpha.2 — 2026-11-11

### Fixed

- The server no longer fails to start for a DeepSeek-V4.1 model whose pack's chat template is not valid UTF-8: it
  falls back to the V4.1 template and says so (`serve/dsml.py`, with a regression test). Thanks to
  **[@bettercallcaleb](https://github.com/bettercallcaleb)** for the report and the fix
  ([#1](https://github.com/Jumbomuffin777/XeMaya/pull/1)), XeMaya's first outside contribution.

### Added

- Recorded speeds of the regular DeepSeek-V4.1-Flash file (384 experts) on two and three GPUs
  (`xemaya/benchmarks/2026-11-10-ds41-flash-384/`).

Otherwise the same engine as 0.1.0-alpha.1, rebuilt from this commit; what the build was checked on is in the
release notes (`xemaya/RELEASE-0.1.0-alpha.2.md`).

## 0.1.0-alpha.1 — 2026-11-10

The first public release: an alpha for **Linux and Intel Arc GPUs**. Built on XeStrata xe0.2.8-1.

### What is in it

- The engine for three model families, each as far as its record goes ([README](README.md#models)):
  Qwen3.8-Flash-Next (inherited from XeStrata), GLM-5.3-Flash and DeepSeek-V4.1-Flash. Layer split across several Arc GPUs, expert tiers in VRAM, RAM and on the drive,
  XMX attention for GLM and DeepSeek.
- The OpenAI- and Anthropic-compatible server, with newer Strata tool-calling and request-lifecycle fixes brought
  over, and DeepSeek-V4.1's DSML tool calls (read by the server; not exercised with the model).
- `tools/xemaya/catalog.py`: finds local GGUFs of the three families and writes server configs and tokenizers.
- A release folder for Linux (`tools/xemaya/release.sh`): the engine built with Intel oneAPI 2026.2, the
  `xemaya.sh` command (`setup`, `doctor`, `selftest`, `models`, `serve`), [INSTALL.md](INSTALL.md), checksums.
- The engine says its XeMaya version beside XeStrata's (`strata --version`).

### How it was checked

- The release build, from a clean export of the commit: 13 host tests and the GLM, DeepSeek and MiniMax kernel
  parity tests on the OpenCL CPU device pass. No GPU was opened by the release build or its checks.
- A clean install of the release archive in fresh containers without a GPU: checksums, `xemaya.sh setup`, the
  libraries resolve, the three CPU-device parity tests pass, the server answers against its mock engine.
- The server suite: 959 passed, 23 skipped on the development host; 938 passed, 44 skipped in a clean
  Ubuntu 24.04 container.
- On GPUs (2026-11-10): the release candidate built from the parent commit (the same source but for these documents), installed from its archive with the PyPI run-time, ran DeepSeek-V4.1-Flash Coder IQ2_XXS on Arc Pro B70 + B65 + B60 and matched the llama.cpp reference at 16 of 16 forced tokens on both saved prompts (median |d logprob| 0.009 and 0.010, as the development build; first prompt after the
  load 128 tok/s at 576 tokens, decode 15.6-16.1 tok/s; no kernel message). That check found the release folder
  lacking oneMath's backend under the name oneMath opens, which is fixed.
- The other GPU results (the README's table) are records of 2026-11-09 and 2026-11-10 made with development builds
  of earlier commits on Arc Pro B70 + B65 + B60. GLM-5.3 and Qwen3.8 were not rerun with the release build.
- Licences: `reuse lint` passes; gitleaks finds nothing in XeMaya's own commits.

### Experimental, not part of this release's support

- The hybrid segment (a model's last blocks in a worker on another machine): checked on the CPU device over the
  loopback only.
- The Windows build with the CUDA target: cross-compiles and links; never run.
- MiniMax-M3.1-Flash: in the source, held back from the release (the catalog lists it only with
  `XEMAYA_UNRELEASED=1`). Slow, and one run with its experts held in RAM ended in a GPU engine reset of unknown cause.
- NVIDIA and AMD GPUs, the free and contrib-llvm builds with intel/llvm, and the inherited deb/rpm packaging:
  not built or run by XeMaya.

### Known problems

- After the shared expert-tier changes, the GLM-5.3 and Qwen3.8 forced-token checks were not rerun on GPUs.

## Documentation audit (2026-11-10)

Audited source: `32c979a0a6de0c538e524ee4e8092577157f3a93`. This update changes documentation
and funding metadata, not engine behaviour. Dates below refer to existing records, not new measurements.

### Updated

- Reworked README navigation, model matrix and experimental-status presentation; added a documentation map.
- Added the implemented MiniMax-M3.1-Flash path with its limited qualification: 32/32 on the short chat
  reference, 28/32 at 3,832 tokens, slow expert streaming, and an unresolved GPU reset in a RAM-copy run.
  Vision and DSpark remain unimplemented; end-to-end serving remains unverified.
- Replaced outdated DeepSeek “decode windows only” / “not run on Arc” summary claims with the recorded
  three-GPU chunked/XMX results. Kept the full-model and API qualification gaps explicit.
- Replaced the stale one-prompt GLM summary with the later forced-reference results and recorded agent session.
  Preserved Qwen's measured gap against Strata v0.2.12 instead of asserting general superiority.
- Documented catalog discovery, optional config/tokenizer writes, family capability flags, and the distinction
  between prerequisite readiness, limited family verification and per-file runtime qualification.
- Corrected the direct CMake build instructions for Intel-only icpx, while explaining that setup retains
  the inherited intel/llvm workflow. Labeled inherited docs and repaired their README installation links.
- Standardised XeMaya branding. The case-insensitive repository search found no spaced product-name variant
  in the audited snapshot, so no existing occurrence required replacement. Upstream names, licence notices,
  commands and configuration identifiers retain their actual names.
- Added the owner's Buy Me a Coffee link to README and documentation, plus `.github/FUNDING.yml`.

### Evidence

| Documentation claim | Implemented source / existing record |
| --- | --- |
| Four catalog families, capability flags and readiness semantics | [catalog.py](tools/xemaya/catalog.py): `FAMILIES`, `describe`, `server_config`, `main` |
| MiniMax generic model block and kernels | [plain_model.cpp](src/core/plain_model.cpp), [minimax.hpp](include/strata/kernels/minimax.hpp), [minimax.cpp](src/kernels/xe/minimax.cpp), [XMX attention](src/kernels/xe/minimax_attn_xmx.cpp) |
| DeepSeek chunked/XMX path | [plain_ds41.cpp](src/core/plain_ds41.cpp), [XMX attention](src/kernels/xe/ds41_attn_xmx.cpp) |
| Recorded reference checks, speed and unresolved reset | [STATUS.md](xemaya/STATUS.md): latest handoff, MiniMax, three-GPU DeepSeek, windows 3 and 4 |
| icpx acceptance, Intel-only guard, native experts and parity targets | [CMakeLists.txt](CMakeLists.txt): `XEMAYA_ALLOW_ICPX`, IntelLLVM checks, `STRATA_NATIVE_EXPERTS`, `minimax_parity` |
| Setup's separate compiler policy and GLM model list | [setup.py](setup.py): `recorded_compiler` and GLM Maya entries |
| DeepSeek/MiniMax tokenizer additions | [strata_tokenizer.py](tools/strata_tokenizer.py): `joyai-llm`, `minimax-m2` |

### Validation scope

Documentation links and changed-file whitespace were checked locally, and the repository text was searched
for spaced XeMaya branding. No model inference, GPU job, production service change or new benchmark was run.
The full Linux lint suite and free/contrib-llvm/Windows builds were not available for this documentation audit;
those checks remain unverified. Historical test counts are attributed to STATUS, not presented as fresh runs.
