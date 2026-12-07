<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# XeMaya 0.3.0

Native inference for **Intel Arc GPUs on Linux** (SYCL / Level Zero, XMX). This release is about **Qwen 4**
(Qwen4-35B-A3B): a **1M-token context on one 32 GB card**, **pictures**, and a recipe for each of the Arc Pro B70, B65
and B60. Qwen 4 is still **experimental** (see the limitations). Everything 0.2.0 ran still runs the same way.

## What's new

- **1,048,576 tokens of context on a 32 GB card.** Qwen 4's selected attention now reads an int8 K/V cache
  (`--kv int8`), so the full 1M context fits on an Arc Pro B70 or B65 with every expert in VRAM; 524,288 on a 24 GB B60.
- **Pictures.** `--vision` works for Qwen 4: the model's `mmproj` is read by `strata-vision` (llama.cpp b12973's
  encoder, on the CPU), and the picture's cells enter the n-gram table as `<|image_pad|>`.
- **Prompt reading.** With the default batched prompt, an 18,944-token prompt reads at 888 to 1,189 tok/s on the three
  cards. Slow prompt reading in testing came from `--prompt-chunk 0`, which selects the decode windows.
- **`--api-key-file`** for the server (llama.cpp's form): the key stays out of the process list.
- **Model support:** SC117's **Qwen4-35B-A3B-abliterated GSQ-RCO IQ3_XXS** (experts in IQ2_XXS, IQ2_XS, IQ3_XXS,
  IQ3_S, IQ2_S and IQ1_M; the MTP block in Q4_K), with ISTA-DASLab's **BF16 n-gram (Engram) table** attached with
  `--ple` and mapped read-only, so several processes on one host share one copy.

The full list is in [CHANGELOG.md](../CHANGELOG.md).

## Recipes and speed

One process per card, one card per process, the same files on all three. The flags are the engine's (`strata --serve`,
started by the server from its config); the server adds the `mmproj` and `strata-vision` for `--vision`.

```
--native Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
--ple    Qwen4-35B-A3B-ngram-BF16.gguf
--max-context <cells> --kv int8 --spec 2 --vision
```

with `ONEAPI_DEVICE_SELECTOR=level_zero:<card>` choosing the card.

| Card (VRAM) | Context (`--max-context`) | Experts in VRAM | Decode, tok/s | Prefill, tok/s (18,944-token prompt) |
| --- | ---: | --- | ---: | ---: |
| Arc Pro **B65** (32 GB) | **1,048,576** | all (10,496 slots, 11.70 GiB) | **73.0–84.9, mean 77.3**; 99.4 on a short request | **1,189** (measured with `--spec 3`) |
| Arc Pro **B60** (24 GB) | **524,288** | 250–253 of 256 a layer; the rest in RAM | **71.8–81.2, mean 75.8** | **963** |
| Arc Pro **B70** (32 GB) | **1,048,576** | all (10,496 slots, 11.70 GiB) | **54.5–90.6, mean 67.0** (shared with another client) | **888** |
| llama.cpp b12973, **Vulkan**, same files | | | 17.7–21.8 | 174 |

**How these were measured.** Live: the three servers were in service while the measurements ran, not in a controlled
benchmark. Greedy decoding, `reasoning_effort` low, 400-token answers to three different prompts (a story, an
explanation, code with its explanation); the speeds are the server's own `timings`. The B70 was answering another
client at the same time, which is why its range is wide and its mean lower; it is not a statement that the B70 is
slower. On each card a picture probe and a text probe at `reasoning_effort` xhigh were answered correctly. The
llama.cpp row used the same model files on its Vulkan backend. The decode figures are at the short contexts of these
prompts, not at a filled 1M context (not measured for this release).

**Why `--spec 2`.** One MTP draft a step decoded faster than two or three (`--spec 3`, `--spec 4`) on this file.

**Why not 1M on the B60.** 524,288 int8 cells leave room on 24 GB for most of the experts; the B60's 3 to 6 experts a
layer that do not fit run from RAM.

## Install

```bash
sha256sum -c SHA256SUMS --ignore-missing
tar -xf xemaya-0.3.0-linux-x86_64.tar.xz && cd xemaya-0.3.0
./xemaya.sh setup
./xemaya.sh doctor
./xemaya.sh models /path/to/your/models
./xemaya.sh serve <id> --port 8095 --no-api-key
```

Needs an x86-64 CPU with AVX2, an Intel Arc GPU with Intel's compute runtime (Level Zero), glibc 2.38 or later
(Ubuntu 24.04+, Fedora 40+) and Python 3.10 or later. `setup` installs Intel's SYCL and oneMKL run-time libraries
from PyPI into the folder. Details: [INSTALL.md](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.3.0/INSTALL.md).
The picture reader (`strata-vision`) is not in the release folder: build it from `tools/vision` (the commands are at
the top of its `CMakeLists.txt`). The recipes above used one built against llama.cpp b12973.

## How this release was checked

- The recipes above ran from a development build of the commit this release is cut from (the same engine and server
  source; the release commit adds documentation and the version only).
- Built from a clean export of the release commit with `tools/xemaya/release.sh` (icpx 2026.2, contrib mode): its 16
  host and CPU-device tests pass on the OpenCL CPU device. No GPU was opened for the build.
- Installed from the archive in a clean Ubuntu 26.04 container: checksums, `setup`, the CPU-device selftest and the
  parity tests pass, and the server answers against its mock engine.
- On GPUs: the release build itself was not run on a GPU.

## Known limitations

- **Qwen 4 is experimental.** Checked for this release: the GSQ-RCO IQ3_XXS file above, a few text and picture probes,
  and speed at short contexts. Not checked: a filled 1M context (speed or retrieval), other quantisations with int8
  K/V, streaming tool calls, several tools in one turn, long agent sessions, splitting across GPUs.
- `qwen4exp` takes `--kv fp16` or `--kv int8` only, and `--suffix-draft` is not available for it.
- The batched prompt is still **not token-identical** to the decode windows' prompt (0.2.0's note); `--prompt-chunk 0`
  selects the windows, at a much slower prompt speed.
- The server's catalog still lists Qwen 4 as unsupported; it is run from an explicit server config.
- The 0.2.0 limitations otherwise still apply ([RELEASE-0.2.0.md](RELEASE-0.2.0.md#known-limitations)).

## Files

| File | |
| --- | --- |
| `xemaya-0.3.0-linux-x86_64.tar.xz` | The engine built for Intel GPUs, the server, the `xemaya.sh` command, and the complete source of the build |
| `xemaya-0.3.0-source.tar.gz` | The source alone |
| `SHA256SUMS` | Checksums of both |

Licence: LGPL-3.0-or-later, with MIT code from Strata, Project Maya and ggml / llama.cpp
([NOTICE](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.3.0/NOTICE)).
Maintainer: Jumbomuffin777.
