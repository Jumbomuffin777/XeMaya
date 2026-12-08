<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# XeMaya 0.3.1

One server fix and the latest Qwen 4 MTP measurements. The engine is unchanged from 0.3.0 — the fix is in the
server's streaming path — and everything 0.3.0 ran still runs the same way. Qwen 4 is still **experimental**;
still **Linux and Intel Arc GPUs**.

## What's new

- **The streamed reasoning is sent once** (fix). The OpenAI stream carried a turn's reasoning text in both
  `reasoning_content` and `reasoning` — the same text, "for a client that reads either" — so a client that read
  both showed it twice. Frontier 0.10.2's H-3 fixed the client side (it reads one field now); the server sends
  `reasoning_content` alone. `serve/test_reasoning_once.py` covers the stream, and the fix ran in service on the
  three cards before this release.
- **Qwen 4 MTP measured on the three Arc Pro cards** with SC117's MTP improvements (`--spec 3`): the table below.

## Recipes and speed

One process per card, one card per process, the same files on all three. The flags are the engine's (`strata --serve`,
started by the server from its config); the server adds the `mmproj` and `strata-vision` for `--vision`.

```
--native Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf   (SC117's MTP update of 2026-12-07)
--ple    Qwen4-35B-A3B-ngram-BF16.gguf
--max-context <cells> --kv int8 --spec 3 --vision
```

with `ONEAPI_DEVICE_SELECTOR=level_zero:<card>` choosing the card.

| Card (VRAM) | Context (`--max-context`) | Greedy decode, tok/s | Sampled decode, tok/s | Prefill, tok/s |
| --- | ---: | --- | ---: | ---: |
| Arc Pro **B70** (32 GB) | **1,048,576** | **108.7** | 83.2 | **1,907** |
| Arc Pro **B65** (32 GB) | **1,048,576** | **83–88.1** | 64.5 | **1,220** |
| Arc Pro **B60** (24 GB) | **524,288** | **76.6** | 61.5 | **1,087** |

**Configuration — every row.** SC117's MTP-updated abliterated GSQ-RCO IQ3_XXS
(`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF`), ISTA-DASLab's BF16 n-gram (Engram) table attached with `--ple`
and mapped read-only, int8 K/V (`--kv int8`), and MTP drafting with `--spec 3`. **SC117 published the MTP
improvements to the file**; these numbers measure that work.

**How these were measured.** Live services on 2026-12-07 — the three cards were in service while the measurements
ran, not in a controlled benchmark. Greedy decoding at temperature 0 and sampled decoding at a nonzero temperature;
the speeds are the server's own `timings`. These are the latest measurements on this file. They do not erase the
0.3.0 records where those were higher: B65's **99.4** on a short request and B60's **81.2** decode (mean 75.8) stand
as recorded. The 0.3.0 prefill rows (888 / 1,189 / 963 tok/s at an 18,944-token prompt) are superseded by the rows
above. The decode figures are at the measured contexts, not at a filled 1M context.

## Install

```bash
sha256sum -c SHA256SUMS --ignore-missing
tar -xf xemaya-0.3.1-linux-x86_64.tar.xz && cd xemaya-0.3.1
./xemaya.sh setup
./xemaya.sh doctor
./xemaya.sh models /path/to/your/models
./xemaya.sh serve <id> --port 8095 --no-api-key
```

Needs an x86-64 CPU with AVX2, an Intel Arc GPU with Intel's compute runtime (Level Zero), glibc 2.38 or later
(Ubuntu 24.04+, Fedora 40+) and Python 3.10 or later. `setup` installs Intel's SYCL and oneMKL run-time libraries
from PyPI into the folder. Details: [INSTALL.md](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.3.1/INSTALL.md).
The picture reader (`strata-vision`) is not in the release folder: build it from `tools/vision` (the commands are at
the top of its `CMakeLists.txt`).

## How this release was checked

- **Regression (the fix):** `serve/test_reasoning_once.py` fails on the 0.3.0 server (the stream carries both
  fields) and passes on this one; the full serve suite passes with it (977 passed, 24 skipped, 6949 subtests). The
  fix ran in service on the deployed cards before this release: a streamed request on the B70 showed the reasoning
  once (`reasoning_content`, no `reasoning` field) and answered correctly.
- The engine is unchanged from 0.3.0 (the same engine source as the 0.3.0 release build); the fix is in
  `serve/server.py` only.
- Built from a clean export of the release commit with `tools/xemaya/release.sh` (icpx 2026.2, contrib mode): its 16
  host and CPU-device tests pass on the OpenCL CPU device. No GPU was opened for the build.
- Installed from the archive in a clean Ubuntu 26.04 container: checksums, `setup`, the CPU-device selftest and the
  parity tests pass, and the server answers against its mock engine.
- On GPUs: the release build itself was not run on a GPU; the fix ran on the three cards in service.

## Known limitations

- **Qwen 4 is experimental.** Checked for 0.3.0 and still the case: the GSQ-RCO IQ3_XXS file, a few text and
  picture probes, and speed at the measured contexts. Not checked: a filled 1M context (speed or retrieval), other
  quantisations with int8 K/V, streaming tool calls, several tools in one turn, long agent sessions, splitting
  across GPUs.
- `qwen4exp` takes `--kv fp16` or `--kv int8` only, and `--suffix-draft` is not available for it.
- The batched prompt is still **not token-identical** to the decode windows' prompt (0.2.0's note); `--prompt-chunk 0`
  selects the windows, at a much slower prompt speed.
- The server's catalog still lists Qwen 4 as unsupported; it is run from an explicit server config.
- The 0.3.0 limitations otherwise still apply ([RELEASE-0.3.0.md](RELEASE-0.3.0.md#known-limitations)).

## Files

| File | |
| --- | --- |
| `xemaya-0.3.1-linux-x86_64.tar.xz` | The engine built for Intel GPUs, the server, the `xemaya.sh` command, and the complete source of the build |
| `xemaya-0.3.1-source.tar.gz` | The source alone |
| `SHA256SUMS` | Checksums of both |

Licence: LGPL-3.0-or-later, with MIT code from Strata, Project Maya and ggml / llama.cpp
([NOTICE](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.3.1/NOTICE)).
Maintainer: Jumbomuffin777.