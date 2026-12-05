<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# XeMaya 0.2.0

Native inference for **Intel Arc GPUs on Linux** (SYCL / Level Zero, XMX). It runs Qwen3.8-Flash-Next, GLM-5.3-Flash and
DeepSeek-V4.1-Flash, and now two more models, both **experimental**: **Qwen 4** (Qwen4-35B-A3B) in the plain engine, and
**Inkling 2 Mini** in upstream Strata's engine, built for Arc. XeMaya is a fork of [XeStrata](https://github.com/MistVVK/XeStrata)
by MistVVK, itself a port of [Strata](https://github.com/Niko1221/Strata) by Niko1221, and targets the models and
quantisations of [Project Maya](https://github.com/mw00/project-maya) by mw00.

## What's new

- **Qwen 4 runs on Intel Arc.** Its hyper-connections, fused projections, PLE (Engram) table, QSA attention and MTP layer
  follow llama.cpp's qwen4exp graph. Retrieval is exact at 32K, 64K, 98K and 127K tokens on an Arc Pro B60
  (UD-IQ4_XS), and a tool-call round trip works through `--serve`. On the same B60 and file as llama.cpp b12973, in one
  session, XeMaya decodes faster at every context from 1K to 127K, with and without MTP drafts. Qwen 4 is not yet
  qualified: see the limitations.
- **Inkling 2 Mini runs in upstream Strata's engine** (`tools/xemaya/build_inkling.sh`, program `xemaya-inkling`), with its
  logits matching upstream's CPU backend on an Arc Pro B65. The server does not start it yet.
- **Inkling on Battlemage gave wrong logits** in upstream's SYCL backend; three joint_matrix paths are now off on
  Battlemage (`XEMAYA_INK_XMX=1` turns them back on). Prompts run slower, decode is unchanged.
- **Qwen 4's selected attention** runs as one split-K kernel: decode at 32K goes from 38.2 to 62.4 tok/s without drafts.
- **DeepSeek-V4.1 IQ1_M files** whose down projection is IQ1_S load; **`--spec N`** on a model without an MTP layer is refused
  with the reason; **special tokens** are read as their text (a DSML tool call no longer fails with a `KeyError`).
- `--engram auto|ram|lock|mmap` places the Engram table; `--ple` and `--shard` attach a separately published table.

The full list is in [CHANGELOG.md](../CHANGELOG.md).

## Speed

The numbers are the ones recorded in the repository, with their conditions. The rows do not compare with each other. Each
was measured on a **development build**: the 0.2.0 release build has not been run on a GPU (see Known limitations).

| Model and file | GPU(s) | Prefill (prompt) | Decode | Context and conditions | Recorded in |
| --- | --- | ---: | ---: | --- | --- |
| Qwen 4 (Qwen4-35B-A3B) unsloth UD-IQ4_XS | Arc Pro B60 (24 GB) | 309.5 tok/s at 32,728 tokens; 301.3 at 65,496; 296.7 at 98,264; 293.8 at 126,936 (full prompts) | 63.8 / 62.4 / 60.4 / 59.7 tok/s at 1K / 32K / 98K / 127K, no drafts; 73.4 / 73.7 / 77.8 / 78.6 with `--spec 3` | Median of three runs; 135,168 cells; every expert in VRAM; greedy. Prefill is the batched path before the split-K change (not re-run) | [QWEN4.md](QWEN4.md) |
| Qwen 4 unsloth UD-Q8_K_XL | Arc Pro B65 (32 GB) | 55 tok/s at 3,360 tokens | 35.6 tok/s no drafts; 47.9 with one draft a window; 40.3 with `--spec 4`; 26 after the 3,360-token prompt | Experts beyond the VRAM in pinned RAM; an earlier development build, before the batched prompt | [QWEN4.md](QWEN4.md) |
| Inkling 2 Mini, upstream SQ-15 `.strata` pack | Arc Pro B65 (32 GB) | 80–150 tok/s on short prompts; 152 at 2,048 tokens (XMX paths off) | 34 tok/s (a chat reply) | Up to 4,096 tokens; greedy | [INKLING.md](INKLING.md) |
| Inkling 2 Mini AtomicChat `Inkling-2-Mini-AD-Q6_K.gguf` | Arc Pro B65 (32 GB) | 154 tok/s | 32.2 tok/s | Prompt length not recorded | [INKLING.md](INKLING.md) |
| DeepSeek-V4.1-Flash regular (384 experts) IQ2_XXS | B70 + B65 | 36.3 tok/s at 576 tokens; 71.6 at 2,048; 91.8 at 8,192 | 14.7–16.2 tok/s (the 63 tokens after the prompt) | Experts beyond the VRAM; shards on a PCIe Gen 5 SSD. Measured on the 0.1.0-beta.1 code | [benchmark](benchmarks/2026-11-11-ds41-flash-prefill/README.md) |
| DeepSeek-V4.1-Flash Coder GSQ-RCO IQ2_XXS | B70 + B65 | 52.1 tok/s at 576 tokens (first prompt of a process) | 16.7 tok/s | 0.1.0-beta.1 code | [RELEASE-0.1.0-beta.1.md](RELEASE-0.1.0-beta.1.md) |
| GLM-5.3-Flash Maya-S v2 IQ2_XXS | B70 + B65 | 16.3 tok/s at 198 tokens (first prompt of a process) | 12.8 tok/s | 0.1.0-beta.1 code | [RELEASE-0.1.0-beta.1.md](RELEASE-0.1.0-beta.1.md) |
| Qwen3.8-Flash-Next GSQ-RCO IQ3_S | B70 + B65 | 1,864–1,940 tok/s at 26.8K tokens | 79.2–79.4 (code) / 59.9 (prose) tok/s | Strata v0.2.12 on the same cards: 78.7 / 59.2. 0.1.0-beta.1 code | [benchmark](benchmarks/2026-11-11-qwen-ab/README.md) |

The 0.1.0-beta.1 rows are the same as in [its notes](RELEASE-0.1.0-beta.1.md). Nothing in this table was estimated.

## Install

```bash
sha256sum -c SHA256SUMS --ignore-missing
tar -xf xemaya-0.2.0-linux-x86_64.tar.xz && cd xemaya-0.2.0
./xemaya.sh setup
./xemaya.sh doctor
./xemaya.sh models /path/to/your/models
./xemaya.sh serve <id> --port 8095 --no-api-key
```

Needs an x86-64 CPU with AVX2, an Intel Arc GPU with Intel's compute runtime (Level Zero), glibc 2.38 or later
(Ubuntu 24.04+, Fedora 40+) and Python 3.10 or later. `setup` installs Intel's SYCL and oneMKL run-time libraries
from PyPI into the folder. Details: [INSTALL.md](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.2.0/INSTALL.md).
Inkling is built and run from the source with `tools/xemaya/build_inkling.sh`, not from the release folder.

## How this release was checked

- Built from a clean export of the tagged commit with `tools/xemaya/release.sh`; its 16 host and CPU-device parity tests
  (GLM, DeepSeek and MiniMax kernel parity) pass on the OpenCL CPU device. No GPU was opened for the build.
- Installed from the archive in a clean Ubuntu 26.04 container (not 24.04 as for beta.1): checksums, `setup`, the
  CPU-device selftest and the parity tests (glm5, ds41) pass, and the server answers against its mock engine. `doctor`
  exits 1 there because the container has no GPU, as expected.
- The build's host and CPU-device tests: 16 of 16 passed (`tests.log`).
- On GPUs: not run with this release build. The Qwen 4 and Inkling numbers above are from development builds of the
  commits listed in the records.

## Known limitations

- **Qwen 4 is experimental.** Checked: two quantisations (UD-Q8_K_XL on the B65, UD-IQ4_XS on the B60), with a few
  prompts against llama.cpp on the B65 and retrieval and tool calls on the B60. Not checked: other quantisations, the
  separate `mtp-*.gguf`, contexts past 127K, the 1M context, vision, streaming tool calls, several tools in one turn,
  long agent sessions, splitting across GPUs.
- The batched prompt path is **not token-identical** to the decode windows' prompt (mean KL 2.9e-3 to 3.2e-2 on five
  chat prompts; the cause is not found). The prompt's chunk size changes the first-step logits too. `--prompt-chunk 0`
  selects the windows.
- The server's catalog still lists Qwen 4 as "unsupported" (it does not offer to start the file); the notes above are
  the basis for "experimental".
- **Copy-engine faults on the B60:** two engine resets (`Engine memory CAT error`, copy engine), each recovered by the
  driver, during the B60 runs; the second came with `STRATA_ARENA_HOST_USM=1` and a SIGTERM during a 98K prompt. Their
  cause is not established ([QWEN4.md](QWEN4.md)).
- **Inkling is not served.** Only spir64 JIT with icpx 2026.2 and IGC 2.42.6 was checked, on the B65 only; the
  Battlemage XMX kernels that are wrong have not been diagnosed. Not run: other quantisations, tool calls, images,
  contexts above 4,096, concurrent conversations, Windows.
- The 0.1.0-beta.1 limitations still apply: Reference agreement is recorded for the files and prompts above only; GLM
  agrees 125 of 128 forced tokens; the release build is icpx-only; intel/llvm, three-GPU and slow-link configurations
  were not checked again; MiniMax-M3.1-Flash is held back; DeepSeek-V4.1's tool calls and thinking are not qualified.
- A GPU on a slow or shared link can be starved by long expert streaming.

## Files

| File | |
| --- | --- |
| `xemaya-0.2.0-linux-x86_64.tar.xz` | The engine built for Intel GPUs, the server, the `xemaya.sh` command, and the complete source of the build |
| `xemaya-0.2.0-source.tar.gz` | The source alone |
| `SHA256SUMS` | Checksums of both |

Licence: LGPL-3.0-or-later, with MIT code from Strata, Project Maya and ggml / llama.cpp
([NOTICE](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.2.0/NOTICE)).
Maintainer: Jumbomuffin777.
