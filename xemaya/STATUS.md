# XeMaya status

> **Documentation audit, 2026-11-10 (source `32c979a0a`).** Read the latest handoff first. The dated
> sections below retain historical checkpoints; their “not run”, “not started” and “unverified” statements
> describe those checkpoints, not necessarily the current implementation. No GPU work was run for this audit.
> The subsequent model catalog in `tools/xemaya/catalog.py` adds local GGUF discovery, config generation and
> DeepSeek/MiniMax tokenizer support. Template/tokenizer checks do not qualify MiniMax's end-to-end serve path.
> The reset stop in the latest handoff remains unresolved. See [CHANGELOG](../CHANGELOG.md) for audit evidence.


Updated 2026-11-10 (the hybrid segment, checked on the CPU device; then the handoff of 12:30 UTC: MiniMax-M3.1-Flash on the three Arc cards).
https://github.com/Jumbomuffin777/XeMaya. Every item below was run on the development host unless marked otherwise.

## 2026-12-30: Qwen4-35B-A3B UD-Q6_K_XL tuned on 3x Arc B580 (branch `feat/qwen4-35b-q6-b580x3`)

- **What changed:**
  - **MTP-aware `--layer-split auto`** (`src/core/plain_model.cpp`): deducts the MTP layer's tensors and 2-bit draft head from the last GPU's room so `--layer-split auto` splits 40 trunk layers + MTP as `14 / 14 / 12+MTP` across 3x 12 GiB Arc B580 (`256/256` experts resident and `direct_` GPU expert planning on all three cards, 0 MB file reads; previously `13 / 14 / 13+MTP` left GPU 2 at `251/256`).
  - **Multi-GPU batched & pipelined Qwen 4 prefill** (`src/core/plain_model.cpp`, `src/prefill/plain_prompt.cpp`, `src/prefill/plain_prompt_qwen4.cpp`, `src/prefill/plain_prompt_glm5.cpp`):
    - wired the `hc * n_embd` stream hand-off into `prompt_chunks_qwen4` for local layer splits (previously forced through decode windows at ~47-209 tok/s);
    - fixed `prompt_borrow` to always use dedicated `prompt_dev_` buffers when present instead of borrowing/evicting resident expert slots;
    - skipped unused missed-expert staging/CPU buffers (`prompt_no_miss_`, ~227 MiB/GPU saved) when all local experts are GPU-resident;
    - pipelined prompt chunks concurrently across local `direct_` stages using double-buffered `hand_host_` slots (`XEMAYA_PIPELINE_PROMPT=0` disables for A/B);
    - collapsed the `max_t`-sliced QSA indexer key-pooling loop into `q4_idx_pool_chunk` (`src/kernels/xe/qwen4.cpp`) and parallelized host PLE table lookups (`q4_ple_rows` in `src/core/plain_qwen4.cpp`) for chunks of 64+ tokens.
  - **Decode kernel fusion** (`src/kernels/xe/iq_kernels.cpp`, `src/kernels/xe/native_qsa.cpp`, `src/kernels/xe/qwen4.cpp`, `src/core/plain_qwen4.cpp`):
    - enabled mode-8 `launch_native_gu_fused` and `launch_native_down_lds` for Q6_K (`14`) and Q8_0 (`8`) routed experts;
    - fused the three `q8_1` activation quantizations in `q4_mix` (`native_qsa_rms_norm_grouped_q8_1`, `q4_hc_split_q8_1`, `q4_hc_mix_q8_1`), removing 240 kernel launches per decode token.
  - **Optional FP16 QSA indexer keys (`--qsa-idx f32|f16`) & direct-mode `MoeWindow` staging trim** (`include/strata/core/moe_window.hpp`, `src/core/moe_window.cpp`, `src/core/plain_model.cpp`, `src/core/plain_qwen4.cpp`, `src/prefill/plain_prompt_qwen4.cpp`, `src/kernels/xe/qwen4.cpp`, `src/kernels/xe/qsa_select.cpp`, `src/program/plain_generate.cpp`):
    - added opt-in `--qsa-idx f16` (default `f32`, bit-identical when omitted) storing `q4_ipool_` in FP16 (saving 16 MiB per attention layer at 256K = 64 MiB on GPU 2, 176 MiB across 3 cards) with FP16 scoring kernel `qsa_block_scores_f16`;
    - omitted the unused `16 * max_blob` (~53 MiB) PCIe miss-staging allocation in `MoeWindow` and sized `window_b` from the direct arena when all local experts fit in VRAM without `--vram-elastic`.
- **Measured (3x Arc B580, icpx 2026.3, `--layer-split auto` with `XEMAYA_SLOW_LINK_GPUS=1`, `--kv int8`, `--mmap-experts`, `safety_guard.sh`, 100% VRAM expert hit, 0 MB file reads, no kernel messages):**
  - **131K context (`--max-context 131072`), `--spec 3`:**
    - `short` (26 tok): decode **118.2 tok/s** (162/184 drafts)
    - `ctx_1024`: prefill **1,300 tok/s**, decode **95.6 tok/s**
    - `ctx_4096` (+3K): prefill **1,905 tok/s**, decode **105.2 tok/s**
    - `ctx_8192` (+4K): prefill **2,057 tok/s**, decode **88.0 tok/s**
    - `ctx_16384` (+8K): prefill **2,253 tok/s**, decode **88.4 tok/s**
    - `ctx_32768` (+16K): prefill **2,404 tok/s**, decode **96.0 tok/s**
    - `needle_8k` (8,067 tok cold): prefill **2,302 tok/s**, decode **103.9 tok/s**, exact needle retrieval
  - **131K context, `--spec 0` (no drafts):** `short` decode **66.7 tok/s**; `ctx_8192` prefill **2,578 tok/s**, decode **65.2 tok/s**.
  - **192K context (`--max-context 196608`), `--spec 3`:** 100% VRAM residency on all 3 cards (`256/256`); `ctx_4096` **1,650 tok/s** prefill / **84.2 tok/s** decode; `ctx_16384` **1,819 tok/s** / **88.6 tok/s**; `ctx_32768` **1,855 tok/s** / **98.8 tok/s**; `needle_8k` **1,789 tok/s** / **102.0 tok/s**.
  - **256K context (`--max-context 262144`), `--spec 3`:**
    - Default FP32 indexer / 384 MiB reserve: GPU 2 reached `250/256` experts (~171 MiB short), falling back to serial prefill and disk swaps.
    - With `--qsa-idx f16 --vram-reserve-mib 224`: **100% VRAM residency** (`256/256`, 0 MB file reads, GPU 2 `prompt_dev_(64)`): `short` **107.8 tok/s** decode; `ctx_4096` **895 tok/s** pp / **90.9 tok/s** dec; `ctx_16384` **918 tok/s** / **85.6 tok/s**; `ctx_32768` **919 tok/s** / **98.5 tok/s**; `needle_8k` **882 tok/s** / **103.9 tok/s** (exact retrieval).
    - With `--qsa-idx f16 --vram-reserve-mib 192`: **100% VRAM residency** (`256/256`, 0 MB file reads, GPU 0/1/2 chunks `512/256/128`): `short` **109.0 tok/s** decode; `ctx_4096` **1,260 tok/s** pp / **88.0 tok/s** dec; `ctx_16384` **1,317 tok/s** / **83.3 tok/s**; `ctx_32768` **1,325 tok/s** / **95.5 tok/s**; `needle_8k` **1,278 tok/s** / **104.2 tok/s** (30/30 bit-identical to 192K FP32).
- **Single-GPU regression checks:**
  - **1x Arc Pro B65 (32 GiB, Ryzen 9 5950X, icpx 2026.2, 256K, `--kv int8 --spec 3`, `237/256` VRAM slots, 0 MB file reads, clean kernel log):**
    - GPU routed expert latency dropped `0.021 ms` (`main`) -> `0.012 ms` (branch, 1.75x faster).
    - Without profile (`main` -> branch): `short` decode `38.7` -> **59.7 tok/s** (128/128 bit-identical); `ctx_4096` `271` -> **1,068 tok/s** pp / `73.7` -> **75.6 tok/s** dec; `ctx_16384` `877` -> **1,179 tok/s** pp / `87.9` -> **91.5 tok/s** dec; `ctx_32768` `1,075` -> **1,143 tok/s** pp / `112.0` vs **110.9 tok/s** dec; `needle_8k` `1,145` -> **1,170 tok/s** pp (exact retrieval).
    - With `--expert-profile` (branch): `short` **124.2 pp / 107.4 dec**, `ctx_4096` **1,076 pp / 106.0 dec**, `ctx_16384` **1,113 pp / 80.1 dec**, `ctx_32768` **1,099 pp / 103.1 dec**, `needle_8k` **1,145 pp / 97.0 dec**.
  - **1x Arc B580 (12 GiB, spilling `76/256` slots, `--kv int8 --max-context 16384 --spec 3 --mmap-experts`):** 64/64 tokens bit-identical to 3x B580 (`short`), clean kernel log.
  - **Small-card / non-XMX fallback (`STRATA_VRAM_LIMIT_MIB=8192 STRATA_MAX_ALLOC_MIB=4096 STRATA_NO_XMX=1`, 1x Arc B580, DP4a path, `40/256` slots):** 32/32 tokens bit-identical to 3x B580 (`short`), clean kernel log.
- **Correctness & tests:**
  - Exact token-for-token identity verified on `short` (128/128) and `needle_8k` (30/30) for: serial vs pipelined prefill at identical 256-token chunks (`604.6 -> 1,693.5 tok/s`, 2.80x), `STRATA_EXP_MODE=0` vs mode-8 Q6_K/Q8_0, unfused vs fused `q4_mix`, and default `--qsa-idx f32` (flag omitted) at 192K.
  - All 17 built host + GPU parity tests (`ctest`, including `qsa_parity`, `glm5_parity`, `ds41_parity`, `minimax_parity` on Arc B580) passed.
- **Unverified:** free and contrib-llvm modes with intel/llvm, Windows cross-build, remote segment (`--segment-last`), non-Intel GPUs and integrated graphics (UHD 770), GLM-5.3 / MiniMax pipelined prefill on real GPUs, and sustained HTTP serve load.

## 2026-12-26: NemoChonk host-RAM multi-conversation prefix cache (compile + host-test verified; live GPU swap unverified)

- **What:** park inactive `xemaya-nemochonk` conversations in host RAM (`third_party/main/strata-nemochonk/engine/src/nemochonk/nc_conv_cache.hpp`, `nc_engine.hpp`, `sycl/nc_engine_sycl.cpp`, `nc_main.cpp`) so alternating sessions no longer evict the single GPU KV buffer back to `reused=0`:
  - Parks trunk DSA K/V/indexer caches (`0..pos`), optional MTP DSA K/V/indexer cache (`0..mtp_pos`), live GDP conv/SSM states, `saved_last_h`, valid intra-conversation checkpoints (`cp.pos < live.pos`), and optional `NcEmbedSpan` provenance.
  - Auto-sizes from post-load `MemAvailable` (`min((avail - 8 GiB) / 4, 16 GiB)`, 0 if `avail <= 8 GiB`, 4 GiB fallback if unavailable), configurable via `--conv-cache-gb F|auto|off` and `--conv-cache-slots N` (default 8), with a 4 GiB live-RAM floor, pre-allocated host buffers + `std::bad_alloc` guard + RAII stream sync before unwind on D2H copy error, RAII `live_parkable` clearing on `forward_input_impl` / `step_mtp_impl` failure, and extract-before-park swap ordering.
  - `release.sh` still excludes the standalone NemoChonk engine and Intel runtime libraries; only the pure-C++ host test `nemochonk_conv_cache_test` is added to `host_tests`.
- **Checked:**
  - Host unit tests (`tests/core/nemochonk_conv_cache_test.cpp`): 44/44 checks passed under `g++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined` and `intel/llvm` `clang++ -std=c++20 -Wall -Wextra -Werror`.
  - `intel/llvm` `clang++` builds of `third_party/main/strata-nemochonk` (all four modes): `contrib` AOT (`intel_gpu_bmg_g21,intel_gpu_bmg_g31`), `contrib` `spir64`, `free` (`-DSTRATA_SYCL_NO_ONEMKL=ON`) AOT, and `free` `spir64` all link cleanly (`ldd` shows 0 `libmkl` links in free mode, 5 in contrib; `--version` prints `strata-nemochonk 0.1.84` and `--help` lists both new flags on all four).
  - oneAPI `icpx 2026.2` (`tools/xemaya/build_nemochonk.sh`, AOT `intel_gpu_bmg_g21,intel_gpu_bmg_g31`): built cleanly with zero new warnings in touched files; `env -i --version` and `--help` pass.
  - Windows MSVC cross-build (`xemaya-win-build:1`, `cmake/toolchain-windows-msvc.cmake`, `intel/llvm` `clang++`, `-DSTRATA_SYCL_NO_ONEMKL=ON`, `spir64`): compiles and links PE32+ x86-64 `strata-nemochonk.exe` (3.1 MiB) with zero new warnings in touched files. Windows AOT link requires `ocloc.exe`, which is absent from the cross-build container image.
  - `tools/lint/run.sh`: external linters (`shellcheck`, `clang-tidy`, `cppcheck`, `cmake-lint`, `codespell`, `gitleaks`, `reuse`) are not installed on the build host; `license_class.py` skipped without tag `v0.2.8`.
- **Unverified:** formal two-session GPU parity run on Arc cards; Windows runtime execution.

## 2026-12-20: NemoChonk-Nano-95B-A7B UD-Q8_K_XL in the standalone xemaya-nemochonk engine on B65+B70 (verified, with the tg@3703 caveat)

- **What:** serve Unsloth NemoChonk-Nano-95B-A7B-Preview UD-Q8_K_XL (2 shards) + external MTP Q8_0 head at depth 2,
  all 14,848 routed experts in VRAM, with Pixtral vision when the mmproj sits beside the model:
  - Engine: standalone `xemaya-nemochonk` vendored Inkling-style at `third_party/main/strata-nemochonk/` from sheigl
    Strata `feat/nemochonk-sycl` head `b28d3f708` (sheigl/Strata, pushed; 127 files; `UPSTREAM.md` there lists every change), plus the
    four cherry-picks (`08a73449b`, `c93e870c7` direct; `aa4ca3ba0` Gumbel clamp and `f9dc280b4` verify-chunk
    clamp manual), the GEMV row-invariance fix from `6c43b3b37`, and the XMX-define fix stripping the `intel_gpu_`
    AOT prefix. `tools/xemaya/build_nemochonk.sh` builds it AOT `intel_gpu_bmg_g21,intel_gpu_bmg_g31`;
    the engine is built separately via that script and is not part of the release tarball.
  - Catalog/serve/tokenizer: `FAMILIES["nemochonk"]` (own `exe`, `--model`, ctx 262144, MTP/mmproj discovered in the
    shard folder or its parent; vision only when an mmproj is found); Tekken/Pixtral/`tekken-num3` in
    `tools/strata_tokenizer.py`; `serve/nemochonk.py` renders the GGUF Mistral v15 template, streams `[THINK]` /
    `[TOOL_CALLS]` (reasoning effort is template-only), protects user-typed literals from both tokenizer special
    classes, and sends per-request pictures to the engine's own encoder (`image=` GEN keys, gated on INFO `images=1`).
    Generated server configs now carry the house `"log": "<configs>/<id>.engine.log"` key
    for every family (without it serve sends engine stderr to DEVNULL).
- **Checked / measured** (safety-guarded B65+B70 window):
  - Load: 42.75 s cold on first load, **22.48 s warm** (page-cache sensitive; median ≈23.8 s over all loads);
    placement B65 blocks 0-20 / B70 21-39, `512/512 slots/MoE` both cards, `14848/14848 (100.0%)` experts in VRAM,
    host-RAM experts 0.00 GiB. Text through serve HTTP at temp 0: `17*23` answered exactly `391`.
  - Vision on the GPU encoder: `[mmproj] 224x224 -> 71 vision tokens (rms=…, nans=0, gpu)` and
    `728x1540 -> 1484 vision tokens (…, nans=0, gpu)`, both with coherent replies; no CPU fallback.
  - Bench vs the Strata SYCL MTP bar (same binary args/files; shipped defaults, steady = 2nd repeat):

    | Cell | Measured | Bar | |
    |---|---:|---:|---|
    | prefill @512/@3703/@14855 | 756.90 / 1018.47 / 1024.37 | 753 / 1010 / 1015 | beaten |
    | decode @512 | 76.79 | 72.0 | beaten |
    | decode @3703 | 65.05 | 67.1 | **not beaten** |
    | decode @14855 | 66.41 | 64.1 | beaten |

    Prefill and decode @512/@14855 beat the recorded bar **3/3 steady-state invocations** at every size.
    Decode @3703 is within demonstrated noise: steady beats in only 1/3 invocations (65.05 / 63.95 / 71.72 vs 67.1,
    swings tracking MTP acceptance ~62% vs ~75%), and the shipped defaults (`--promote 3`) are recorded **not beaten**
    on that cell. One recorded `--promote 0` invocation reads beaten at every cell under the record-based definition,
    but promote is **inert at full 14848/14848 residency** (`pinned_mxfp4_no_host` regardless of threshold): it is not
    credited as the cause, and the catalog keeps `--promote 3` — do not flip or credit it from this evidence.
  - Correctness: MTP-vs-base greedy outputs byte-identical on 5/5 prompts (CLI, temp 0); needles exact at both
    positions (engine prompts 1713 and 4097 tokens, secret `4815162342`). Guard exits 0; journal: no NETDEV WATCHDOG,
    xe reset/fault, OOM or AER lines.
- **State:** catalog `verified` on this B65+B70 evidence against the Strata bar, with the tg@3703 caveat above in the
  family note.
- **Verified per mode (2026-12-21, B65 `0000:09:00.0` + B70 `0000:0d:00.0`; Ryzen 9 5950X 16c/32t, 125 GiB RAM):**
  the clang++ builds of the standalone engine — contrib AOT (`intel_gpu_bmg_g21,intel_gpu_bmg_g31`), contrib
  spir64, free AOT and free spir64 — each passed a load-and-chat smoke with the shipped args (ctx 262144,
  chunk 2048): load 21.7–22.2 s, placement B65 blocks 0-20 / B70 21-39 with `14848/14848 (100.0%)` experts in
  VRAM on either card pair, and `17*23` answered exactly `391` from all four binaries. Vision on each binary:
  `[mmproj] 224x224 -> 16x16 patches -> 71 vision tokens (rms=0.0750–0.0752, nans=0, gpu)` with a coherent
  description. The free-AOT binary additionally answered a needle (3426-token prompt, secret near the start)
  exactly (`4815162342`), exercising the in-tree fallback GEMM on the GPU; the contrib-AOT binary's one-repeat
  spot bench read pp@14855 1227.56 tok/s / tg 73.76 tok/s (a 1-repeat smoke, not a bench claim). No load or
  generation failures in any binary.
- **Verified on three B580s together (2026-12-21, second host — Intel Core i7-11700K 8c/16t, 45 GiB RAM,
  oneAPI 2026.2: `0000:03:00.0`, `0000:07:00.0`, `0000:0b:00.0`, Battlemage G21, plus an RTX 3060 unused by
  the Intel engine):** the contrib AOT, free AOT and contrib spir64 binaries (same U3 clang++ builds) each
  loaded with all three cards (`--gpu-ids 0,1,2`, shipped args, ctx 262144; 42 GiB available RAM at launch):
  load 166.66 s / 214.65 s / 198.80 s, identical placement blocks 0-14 / 15-29 / 30-39 with
  192/169/241 of 512 slots per MoE (5635/14848 experts = 38.0% in VRAM, 28.68 GiB host-RAM experts,
  promote auto-disabled: projected host arena 46.22 GiB exceeds headroom), and `17*23` answered exactly
  `391` from all three. Vision (contrib AOT, load 202.04 s): `[mmproj] 224x224 -> 16x16 patches -> 71
  vision tokens (rms=0.0755, nans=0, cpu=13 thr)` — on this host the encoder ran on the CPU threads, not
  the GPU — with a coherent description. The free-AOT binary additionally answered the 3426-token needle
  exactly (`4815162342`). Single-card loads (one attempt per card, same args at ctx 8192) were killed by
  the 40 GiB memory cap during load on all three cards (kernel cgroup OOM, ~41.8 GiB anon RSS at kill):
  a single 12 GiB card cannot hold enough experts on a 45 GiB host, which is why the three-card shape is
  the verified desktop2 configuration.
- **Unverified:** tool calls
  through the real GPU engine (the dialect is template/fixture/mock-engine checked, the GPU smoke was text + vision);
  long-context soaks beyond the bench prompts; Windows.
- **Limits:** serve's `_count_tokens` / context-room check counts one placeholder per image (the expanded count is
  used in run accounting); `detail: "low"` still reads the full-size image; PDFs are text-only; decode @3703 as above.
- **Tuning (2026-12-20):**
  - Knob sweep (same-window baseline steady pp 756.17/1020.50/1023.83, tg 73.82/63.97/69.01;
    placement 14848/14848 required to count):
    - `--lookup 3` (depth 2): **SHIP.** tg steady +19.4/+15.9/+7.0% @512/@3703/@14855 vs the
      same-window baseline, both reps beating both baseline reps at every size — but the @3703
      headline is inflated by a dipped baseline rep2 (MTP acceptance 61.4%); the true @3703 gain
      is +1..+16% (tightest pair +0.79%). Greedy byte-identical 5/5.
    - `--chunk 2048 --vram-reserve-gb 0.15`: **SHIP.** pp +20.3/+18.0% @3703/@14855, both reps,
      full placement first try (kv+scratch 0.89 GiB/GPU); pp@512 is a structural tie (a 512-token
      prompt fits one chunk either way), judged ship-OK with that caveat.
    - NO-SHIP: depth 3/4 (lose tg @512/@14855; their @3703 wins are dip-reversals), `--kv q8_0`
      (tg @14855 −4.7% steady, pp −6/−7% — fails the >5% bar; coherent on the checks but slower),
      `--split 19/23` (placement 93.2%/96.3% — disqualified; auto 21 is the only full-residency
      split), `--cpu-threads 16` (noise). Combined lookup+chunk keeps the pp gains; its tg@3703
      rep2 dip (65.64 vs rep1 78.47) is the known variance — the ship rests on the individual knobs,
      not on the combined run.
  - Profiling (8 invocations, no code changes): top hotspot is prefill grouped-MoE efficiency
    vs chunk tokens (marginal rate 1013 tok/s @chunk1024 → 1195 @chunk2048; chunk4096 still rising
    to 1340 but spills at 96.1%, an upper bound only). Decode verify overhead is #2 but bounded,
    not isolated (the 23–41% figure assumes an unmeasured trunk-cost range — do not quote it as
    measured). Host staging/cpu-threads/overlap/promote are inert at full residency; split 21 is
    the unique placement-clean split (20/22 derived to spill). No per-kernel timers exist in the
    SYCL engine and `intel_gpu_top` cannot read the xe cards, so per-card busy% is unmeasured.
  - Kernel (commit `08f3da687`): KS64 slab on the C64 grouped-XMX tile only
    (`launch_xmx_mxfp4_grouped`; C16/C32 stay KS32; no decode-path change). Steady pp +3.59%
    @4096 vs the baseline (**steady-only**: rep1 −1.91%, mean +0.84%) and +3.36% @14855
    (**robust**: both reps clear the historical cluster). Placement 14848/14848; 5/5 greedy
    byte-identical; needle exact. The pp512 steady 857.94 has no KS64 mechanism (C16 tile) and
    is an unexplained anomaly — **not credited**.
  - Ship: catalog defaults are now `--lookup 3 --chunk 2048 --vram-reserve-gb 0.15` alongside
    the existing mtp-depth 2 / kv bf16 / promote 3 / expert-profile off; promote stays 3 (inert),
    split and cpu-threads stay auto, state stays `verified`. Focused tests 84 passed/9 skipped;
    full serve suite 1044 passed/24 skipped/7026 subtests (baseline unchanged). Serve proof
    with the shipped config (safety-guarded): load 23.55 s with `chunk=2048` in the loaded
    line, placement 14848/14848 (kv+scratch 0.89 GiB/GPU), text `17*23` → `391`, vision `[mmproj] 224x224 -> 71
    vision tokens (…, nans=0, gpu)` with a coherent reply, one 32-token temp-0 decode coherent
    (serve-reported 59.3 tok/s, drafts 14/28 accepted); clean SIGTERM shutdown, guard status 0,
    journal 0 guard-pattern hits.

## 2026-12-14: the build with Ubuntu 24.04's xe header (reported in #4, no GPU used)

- **What:** `xe_gpu_from_xe2()` in `src/core/device.cpp` read `drm_xe_gt::ip_ver_major`, which Ubuntu 24.04's
  linux-libc-dev 6.8 `drm/xe_drm.h` lacks, so `release.sh` stopped there. It now copies the 2 bytes after
  `far_mem_regions`, where newer headers put `ip_ver_major` and 6.8 has the start of `reserved` (0 from a kernel
  without the field). The struct is 96 bytes in both.
- **Checked:** the function alone, with g++ and clang++ (`-Wall -Wextra -Werror`), against the 6.8 header and against
  torvalds/linux master's `xe_drm.h`; with the new header a static assert holds that the place is `ip_ver_major`, and a
  fake GT list reads back 20. **Unverified:** the whole engine build (no SYCL compiler here) and a run on an xe GPU.

## 2026-12-13: #4, the engine's stop parks its threads and settles before the exit (no GPU used)

- **What:** on SIGTERM / SIGINT the stop thread parks the engine's own threads (main and the noted `strata-*` ones,
  `include/strata/platform/stop_park.hpp`), drains the queues as before, waits `STRATA_STOP_SETTLE_MS` (default 50,
  0 to 1000) and `_exit`s. `STRATA_STOP_PARK=0` skips the parking. Some GPU kernels spin until a host thread raises a
  flag (`wait_flag_ge`, `doorbell_wait`), so a drain still running 1.5 s after the park releases the threads and ends
  as the drain alone did (the stop's stderr line says so). After khayashi4337's analysis on #4: on a B60 the
  drain alone left 3 of 15 stops mid-prompt with a copy-engine CAT error, park + drain + 50 ms left 0 of 12 (their
  measurement, not ours). The driver side is drm/xe work item 9963. This narrows the window on a stop; a crash or
  SIGKILL can still hit it, and it is not shown to be the cause of the reporter's fault during a prefill. #4 stays open.
- **Checked:** `stop_park_test` (new CTest entry: park, the unnoted thread left running, release) passed 20 of 20
  with gcc and clang, and 5 of 5 under ASan + UBSan. The stop handler's own text, compiled with a stub drain, exits 143
  with every noted thread parked and the unnoted one running, for each setting; with a stub drain that waits on a noted
  thread's flag, it releases the threads after 1.5 s and exits at about 1.9 s. Not run: the engine's build (no SYCL compiler on this machine), the free and contrib-llvm
  builds, the Windows cross build, and any GPU (**unverified**).

## 2026-12-08: XeMaya 0.3.1 prepared (CPU only; the release build has no GPU run)

- **Release files:** `xemaya/RELEASE-0.3.1.md` (the streamed-reasoning fix and SC117's MTP measurements on the three
  cards), CHANGELOG 0.3.1, version `0.3.1`, README and QWEN4.md. Commit 65de36ee7 on `release/0.3.1`.
- **Built** with `tools/xemaya/release.sh` from 65de36ee7 (icpx 2026.2, contrib mode, no GPU opened): 16 of 16 tests
  passed on the OpenCL CPU device.
- **Artifacts:** `xemaya-0.3.1-linux-x86_64.tar.xz` (15,882,496 bytes, sha256
  `caac007c007d78a8dde6dc0b92f30fad05bfaa84c3a90e9d7654aa07a630d1d8`), `xemaya-0.3.1-source.tar.gz` (7,683,462 bytes,
  sha256 `0819191ac513aa76d4e7844da246209dbd535f784341060486d45264c1eb8808`), `SHA256SUMS` (both verified).
- **Clean install (Ubuntu 26.04 container):** checksums OK, `setup` exit 0, `selftest --cpu` PASS, CPU-device parity
  PASS, the mock server answered a chat request.
- **Regression (the fix):** `serve/test_reasoning_once.py` 2/2 pass; the full serve suite 977 passed, 24 skipped,
  6949 subtests, 0 failed. The deployed service's `serve/server.py` is identical to this one.
- **Not run:** any GPU check of the 0.3.1 build. The fix ran in service on the deployed cards (a streamed request on
  the B70 showed the reasoning once); the MTP numbers come from the live services of 2026-12-07, not a controlled
  benchmark.

## 2026-12-07: XeMaya 0.3.0 prepared (CPU only; the release build has no GPU run)

- **Release files:** `xemaya/RELEASE-0.3.0.md` (Qwen 4 recipes for the Arc Pro B70 / B65 / B60), CHANGELOG 0.3.0, version
  `0.3.0`, README and QWEN4.md. Commit f90c2d9b3 on `xemaya/release-0.3.0`; not pushed, not tagged.
- **Built** with `tools/xemaya/release.sh` from f90c2d9b3: 16 of 16 tests passed on the OpenCL CPU device.
- **Artifacts:** `xemaya-0.3.0-linux-x86_64.tar.xz` (15,912,624 bytes, sha256
  `bf7510ec542afd5eba6136268b6b876e18b10a6496f75f25b8b4b8444df31da5`), `xemaya-0.3.0-source.tar.gz` (7,679,336 bytes,
  sha256 `df0adbb29f0912c9e2b03d69bf710543474275cf668d2fcc74bc2861887c1530`), `SHA256SUMS` (both verified).
- **Clean install (Ubuntu 26.04 container):** checksums OK, `setup` exit 0, `selftest --cpu` PASS, CPU-device parity
  PASS, the mock server answered a chat request.
- **Not run:** any GPU check of the 0.3.0 build. The recipe numbers come from live services running a development build
  of the same engine source (1b070f23b), not a controlled benchmark.

## 2026-12-05: XeMaya 0.2.0 prepared (CPU only; the release build has no GPU run)

- **Release files:** `xemaya/RELEASE-0.2.0.md`, CHANGELOG 0.2.0, version `0.2.0` in `CMakeLists.txt`, README and INSTALL
  (Qwen 4 and Inkling marked experimental). Commit 36dc365a2 on `xemaya/release-0.2.0`; not pushed, not tagged.
- **Built** with `tools/xemaya/release.sh` from 36dc365a2 (icpx 2026.2, contrib mode, CPU-only host build): 16 of 16 tests passed
  on the OpenCL CPU device (`tests.log`).
- **Artifacts** in the release-tools folder `pub-020/`: `xemaya-0.2.0-linux-x86_64.tar.xz` (15,870,088 bytes, sha256
  `9a650a9f8651a6b25760f5f93d8da4764f8dc184787160dae188ce4a15acd23a`), `xemaya-0.2.0-source.tar.gz` (7,672,356 bytes, sha256
  `8eec22a8c68eae415d864c9ec1de2b1541608ec5ec0ac512a1d3920f400036df`), `SHA256SUMS` (both verified).
- **Clean install (Ubuntu 26.04.1 container, the local image; beta.1 used 24.04):** checksums OK, `setup` exit 0, `selftest --cpu`
  PASS, glm5 and ds41 CPU-device parity PASS, `doctor` exit 1 (no GPU, expected), the mock server answered a chat request.
- **Not run:** any GPU check of the 0.2.0 build; Qwen 4 and Inkling numbers are the development builds' records.
- **Secret/privacy scan** of `xemaya/main..HEAD`: no IP addresses, e-mail addresses, home paths or key-like tokens in the added lines.
- **Open for the lead:** the release notes' Qwen 4 prefill rows are pre-split-K; the same-session post-split-K prefill numbers
  in QWEN4.md (560 / 1,021 / 918 / 746 tok/s) do not state how much of each prompt was read, so they are not in the notes.
  The Qwen 4 B60 runs predate the owner's B60 rule in AGENTS.md; confirm the owner allowed them.

## 2026-12-05: Qwen 4 on an Arc Pro B60: the batched prompt, retrieval to 127K, tool calls through `--serve`

- **Fixed:** the batched prompt path ran the QSA selection on rows whose context is still at most top_k + ratio - 1
  cells; there it did not give the windows' logits (4.2 apart on a 42-token prompt's first step). Those rows take the
  dense attention now, which is the model's there.
- **Measured (UD-IQ4_XS, B60):** prompt 708 tok/s at 512 tokens, 324.5 at 8K, 309.5 at 32K, 301.3 at 64K, 296.7 at
  98K, 293.8 at 127K; decode 52.7 tok/s short, 35.9-37.2 after 8K-98K. Retrieval exact at 32K, 64K (depths 50% and 90%), 98K and 127K tokens.
  Tool call round trip through `--serve` (OpenAI endpoint, efforts `off` and `high`): valid call, correct answer.
- **Open:** the batched path is not token-identical to the windows (five chat prompts part at steps 0 to 122, KL
  3e-3 to 3e-2; FP16 products do not close it); one load faulted the B60's copy engine with the registered RAM
  arena (none in about 40 runs with `STRATA_ARENA_HOST_USM=1`); contexts past 135,168 cells, `--kv int8` with the
  selection, multi-GPU, vision, the free mode and Windows not run. Details: [QWEN4.md](QWEN4.md).

## 2026-12-04: Inkling 2 Mini on an Arc Pro B65 (upstream Strata's engine), IQ1_S on the GPU

- **Inkling, implemented:** upstream Strata's Inkling engine at v0.2.25, which includes #7153's SYCL checkpoints,
  is vendored in `third_party/main/strata-inkling` (MIT). `tools/xemaya/build_inkling.sh` builds it as
  `xemaya-inkling`. XeMaya changes one file:
  - checkpoint limits now come from the model's state and host memory instead of 8 slots of 256 MiB;
  - three XMX paths that gave wrong logits are off on Battlemage.

  Details: [INKLING.md](INKLING.md).
- **Inkling, verified on the B65:**
  - Upstream's build, unchanged, gave wrong logits on the B65 (mean KL 15.5 against its own CPU backend).
  - With the fix, logits agree with the CPU backend for the SQ-15 pack and the Q6_K GGUF at every batch size
    checked: mean KL 0.008 to 0.014, top-1 94 to 96%.
  - Two-turn chat through `--serve` is coherent. DSpark drafting does not change the output.
  - The second turn resumes from the first turn's checkpoint, and all 12 slots keep checkpoints at
    `--parallel 12`.
  - Speed: 32 tok/s decode; 152 tok/s prompt, down from 678 with the wrong kernels.
- **Inkling, not done:** the server does not start `xemaya-inkling` yet, so the catalog keeps Inkling files
  "unsupported". Not run: tool calling, images, long context, concurrent conversations, the B70.
- **IQ1_S expert kernel (#3):** `native_expert_parity` passes on the B65 at DeepSeek-V4.1-Flash's expert shape
  (5120 x 2304) for iq1_s/iq1_s, iq1_m/iq1_m and iq1_s/iq2_xxs, with 0 failures and the GPU dequantization
  bit-exact. It had only been run on the CPU device before. No IQ1 model file was at hand, so a whole-model run is
  still to do.

## 2026-12-04: Qwen 4 inference with MTP, on one Arc card

Run on an Arc Pro B65 with unsloth's Qwen4-35B-A3B UD-Q8_K_XL, against llama.cpp 74e7f4465 on the CPU. Details and
numbers: [QWEN4.md](QWEN4.md).

- **Implemented:** the plain engine runs qwen4exp files of Qwen 4's shape (Qwen3.8-Flash-Next's shape still goes to
  the native engine). This covers the hyper-connection streams and mixers, the fused `attn_qkv_gate` and
  `ssm_beta_alpha` products, the GDN sigmoid gate, the PLE (Engram) module at layer 1, the output mixer, QSA attention
  (dense up to 2051 cells, the indexer's block selection past that) and the MTP layer for `--spec`.
- **Verified on the GPU:**
  - the same tokens as llama.cpp on a chat prompt;
  - every traced point within 1% of the reference through layer 15 on a 5-token prompt;
  - the top-1 token matching at every teacher-forced step of an open prompt, except at the reference's own 0.021 tie;
  - the same 20 tokens after a 3,360-token prompt, with the selection choosing 512 of 840 blocks;
  - identical greedy output with and without MTP drafting (86.8% of single drafts accepted).
- **Speed:** 35.6 tok/s decode without drafts and 47.9 tok/s with one draft a window.
- **Not verified:** other quantizations, contexts past 3,360 tokens, the batched prompt path (the prompt runs in decode
  windows), multi-GPU splits, `--serve`, vision. The catalog still lists Qwen 4 as not offered to start.
- **Shared code:** the MTP hand-off is `hand_w_` floats a row for Qwen 4 only; Qwen3.5/3.6 and GLM-5.3 keep
  `n_embd`. GLM-5.3 and Qwen3.6 with `--spec` were **not re-run** after this change.

## 2026-12-03: issues #2-#5, Qwen 4 (server side), Engram tables, Inkling recognition (not on a GPU)

Every item below was checked on the CPU device and with model headers only. **No GPU run was made: all GPU behaviour
is unverified.** Details: [QWEN4.md](QWEN4.md), [ENGRAM.md](ENGRAM.md), [INKLING.md](INKLING.md).

- **#2 (DeepSeek special tokens):** `token_bytes` returns CONTROL and USER_DEFINED tokens as their UTF-8 text
  (llama.cpp's rule) instead of mapping each character through the byte table. DeepSeek's U+FF5C tokens made it
  raise, so every reply failed in `loop_guard` and DSML tool calls failed. Tests: `tools/test_strata_tokenizer.py`
  (`SpecialTokenBytes`) and `serve/test_special_token_text.py` (detokenizer, loop guard, tool guard on DSML). They fail
  with the reported `KeyError` without the fix.
- **#3 (IQ1_S experts):** the GPU expert kernels now take IQ1_S as the down projection (`native_expert_supported`,
  `launch_native_down<19>`), and the load error names each projection's type. On the CPU device, parity at DeepSeek's
  expert shape 5120 x 2304 has 0 failures for iq1_s/iq1_s, iq1_m/iq1_m and iq1_s/iq2_xxs (new CTest entries). The model
  catalog now reports a file as not ready when its expert types have no GPU kernel. The IQ1_M file was not run on a GPU
  (**unverified**).
- **#4 (copy-engine CAT error on a B60):** not reproduced, and the cause is not established. Hardening: the adaptive
  tier's asynchronous copies read only this GPU's host USM or a range registered on this GPU (`copy_registered`, per
  blob), never pageable memory. `XEMAYA_SWAP_ASYNC=0` routes every swap through pinned staging, so a reporter can
  tell whether these copies are involved. The issue stays open.
- **#5 (deepseek41 options):** an explicit `--spec N` (N >= 2) for a model with no MTP layer the engine runs is refused
  with that reason, where before it was silently inert. `--prompt-cache*` and `--batch` are still refused, and the
  message now names what this path does instead: the conversation cache with the prompt-end checkpoint, and one
  request at a time.
- **Qwen 4:** recognized (catalog family `qwen4`, state unsupported; the engine's geometry guard names it). Done on the
  server side:
  - the `qwen4` pre-tokenizer, matching the published token IDs;
  - the model's own chat template (`{% generation %}`);
  - per-request `reasoning_effort` fitted to the template's levels (off/low/high/xhigh), `enable_thinking` and
    `preserve_thinking`;
  - compact-reasoning and tool-call parsing.

  **Qwen 4 inference is not implemented**: the qwen4exp engine path has Qwen3.8-Flash-Next's geometry built in
  (QWEN4.md has the port plan).
- **Engram:**
  - `--ple FILE` / `--shard FILE[,...]` fill a split model's slot from another file (checked with DeepSeek-V4.1's IQ4_NL
    table as shard 6 of 6);
  - `--engram auto|ram|lock|mmap` places the table in host memory and reports its residency at load;
  - the table's shard is no longer dropped from the page cache at start;
  - the catalog finds, validates and chooses tables.

  Speed with each placement: **unverified**.
- **Inkling:** recognized by the catalog (unsupported). Upstream's Inkling engine is not ported (INKLING.md).
- **Regression run:**
  - Python: serve + tools, 1288 passed, 28 skipped, 0 failed (1260 passed before).
  - CTest on the CPU device: 107 of 117 passed and 2 were skipped (`engram_table_test`, added later, passes on its
    own). Of the 8 failures, moss_dit_parity, qsa_dense_attn_parity, gr_parity and the hadamard iq3_xxs/iq4_nl parity
    fail the same way at `8fa414166` (built and run there). pinned_shared_test and elementwise_parity need Level Zero's
    host registration, and expert_parity and pool_test need a pack, so they cannot run on the CPU device.
  - `ds41_parity` passes.

## 2026-11-12: 0.1.0-beta.1 is published (read this first)

The tag `xemaya-0.1.0-beta.1` (commit `4f0374c19`), GitHub's latest release, not a pre-release: the owner asked for
the next release and left the step out of alpha to the session; a beta, not a stable version, because of what the
release notes list as unchecked (`xemaya/RELEASE-0.1.0-beta.1.md`).

- **Checked:** the release build's 16 tests; a clean install in an Ubuntu 24.04 container (checksums, `setup`, the
  CPU-device parity tests, the server against its mock engine); the published build on B70 + B65 through
  `gpu_job.sh`, no kernel message: DeepSeek-V4.1-Flash regular 16 of 16 on its 576-token reference (median 0.012,
  max 0.097; prompt 34.1 tok/s), the Coder file 16 of 16 (0.010, 0.155; 56.1 tok/s), GLM-5.3 Maya-S v2 125 of 128 on
  chat-agent (0.012, 0.395); the public downloads' checksums.
- **Unverified:** Qwen3.8 with the release build (its benchmark ran on the development build of the same code); the
  B60 and three-GPU configurations with this release; Ubuntu 26.04 and Fedora 44 installs; the free and
  contrib-llvm modes with intel/llvm; Windows.
- The release's files are in `<work>/release-tools/pub-beta1/`, its installed copy in `<work>/release-beta1/`, the
  GPU check's logs in `<work>/logs/release-beta1/`.

## 2026-11-12: DeepSeek-V4.1-Flash prefill, the experts kept in VRAM during the prompt

[The record](benchmarks/2026-11-11-ds41-flash-prefill/README.md), its last section. While a layer's tier has free
slots, the missed experts a chunk routes to most go into those slots and stay (`prompt_routed`,
`XEMAYA_PROMPT_KEEP=0` turns it off), so later chunks do not read them from the files again.

- **Prefill, B70 + B65:** 27.5 -> **36.3 tok/s** at 576 tokens, 47.4 -> **71.6** at 2,048, 46.2 -> **91.8** at 8,192
  (804 -> 218 GB read from the drive); against the path before 2026-11-11: 20.0, 36.5 and 35.2. The 63 tokens after
  it 13.1 -> 14.7, 11.4 -> 16.2 and 8.7 -> 15.9 tok/s (the tier is full after the prompt); the generated tokens the same.
- **Checked:** this file and the Coder file forced along their llama.cpp references, 16 of 16 each; Qwen3.8's
  benchmark unchanged (26.8K code 79.2 tok/s, prose 59.9, the same drafts kept; its prompt does not use this staging).
- **GLM-5.3 Maya-S v2 forced along chat-agent: 125 of 128** (median 0.012, max 0.395) against 126 of 128 with
  `XEMAYA_PROMPT_KEEP=0` (its record; the same median and maximum): the tier holds other experts after the prompt,
  and the misses at near ties move. Not treated as a fault; `XEMAYA_PROMPT_KEEP=0` gives the old tier.
- Unbuffered reads stay opt-in (`XEMAYA_EXPERT_UNBUFFERED=1`); not measured again with the kept experts.
- Built with icpx only: the free and contrib-llvm modes with intel/llvm, the Windows cross build, a smaller GPU, other
  makers' GPUs and MiniMax are **unverified**. The lint ran the license classes only.
- **Next:** the experts that do not fit the VRAM (57%) are still read once a chunk.

## 2026-11-11: DeepSeek-V4.1-Flash (384 experts) prefill on B70 + B65

[The record](benchmarks/2026-11-11-ds41-flash-prefill/README.md). The regular Flash file, not the Coder one; the model
is larger than the VRAM and the RAM, so a prompt reads its experts from the files.

- **Where the time was** (576 tokens, 28.1 s): the routed experts 20.0 s, the VRAM tiers' fill after the prompt 5.6 s,
  everything else 2.4 s (the attention 0.17 s). The experts' time was the prompt thread's copy of each expert from the
  source's buffer into the pinned staging (4.3 GB/s), not the GPUs and not the drive.
- **Changed:** the read-ahead threads read each expert straight into the pinned staging (`ExpertSource::read_blobs`,
  `XEMAYA_PROMPT_PINNED_READS=0` turns it off), and the tiers' fill after the prompt reads 16 experts side by side
  (`PlainModel::fill_slots`, `XEMAYA_TIER_FILL_BATCH=0`). Prefill **20.0 -> 27.5 tok/s** at 576 tokens, **36.5 ->
  47.4** at 2,048, **35.2 -> 46.2** at 8,192; the 63 tokens after it 12.8 -> 13.1, 11.3 -> 11.4 and 8.4 -> 8.7 tok/s,
  the generated tokens the same.
- **Opt-in, not the default:** `XEMAYA_EXPERT_UNBUFFERED=1` reads the prompt's experts past the file cache
  (`src/platform/unbuffered_read.cpp`, Linux): 32.8 / 60.3 / 60.8 tok/s, but the tokens after a 576- or 2,048-token
  prompt come 23% slower (the file cache is cold for the CPU pool's experts). The whole run is shorter with it at
  every length measured: the owner's choice.
- **Checked:** `ds41_parity` on the B70 and on the B65, `unbuffered_read_test`, the same generated tokens in every
  arm, no kernel message. `tools/lint/run.sh` ran only the license classes (the other lints are not installed here).
  Built with icpx only: the free and contrib-llvm modes with intel/llvm, the Windows cross build, a smaller GPU, other
  makers' GPUs, and GLM-5.3 / MiniMax / Qwen3.8 prompts through the same staging are **unverified**.
- **Next:** a chunk routes to nearly all 384 experts of a layer and none stays in VRAM during the prompt, so the
  123 GiB are read once a chunk of 1,024 tokens (8,192 tokens: 804 GB). Keep what a chunk uploads in the tier's free
  slots (43% fit), then a longer chunk. A 32K prompt was not run (about 4 TB of reads).

## 2026-11-11: 0.1.0-alpha.2, the new drive, Qwen against Strata

- **0.1.0-alpha.2 is published** (tag `xemaya-0.1.0-alpha.2`, a pre-release): pull request #1 by bettercallcaleb (a
  DSML pack template that is not valid UTF-8 no longer stops the server's start). Checked: the release build's 16
  tests, `serve/test_dsml.py` 26 passed, CI on the tagged commit, a clean install in an Ubuntu 24.04 container, the
  published build on B70 + B65 + B60 (DeepSeek-V4.1 Coder, 16 of 16 on both references), the public downloads'
  checksums. A pull request is merged locally and pushed, not with GitHub's button (its merge commit takes the
  account's primary e-mail address).
- **The model drive was replaced** (the same mountpoint; `LOCAL.md`). The release helpers that lived in the session's
  temporary folder are now in `<work>/release-tools/` (`verify_install.sh`, `gpu_smoke.sh`, patchelf).
- **Qwen3.8 decode against Strata v0.2.12** ([the record](benchmarks/2026-11-11-qwen-ab/README.md)): 77.3 / 57.8
  tok/s (code / prose at 26.8K) against 78.7 / 59.2. The measured-cost window rule is not the fix (74.9 / 59.3);
  nothing was changed in the engine. The gap on code is the draft step, about 0.5 ms a step more than Strata's at
  any context. **Next:** a per-kernel timing of `MtpDrafter::record_forward`, then the fixed cost of its launches.
- **The draft layer's attention on the matrix engines** (`qsa_split_attn_batch` in `qsa_prompt_attn.cpp`: the
  prompt's XMX kernel with a query's cells spread over work-groups and a merge; INT8 K/V, chosen from the device's
  matrix combinations, the scalar kernel otherwise, `XEMAYA_MTP_ATTN=ref` turns it off). B70 + B65, the same
  benchmark: **78.5 / 59.7 tok/s** (code / prose at 26.8K) against 77.3 / 58.0 with it off, drafts kept 164 of 195
  against 165 of 194; Strata v0.2.12 is 78.7 / 59.2. The attention is 0.197 ms a draft step (0.458 before); the
  target of 80 on code is not reached. `qsa_split_attn_parity` passes on the B70 (1.0e-06 of the output scale from
  the scalar kernel) and skips on the OpenCL CPU device, which has no matrix engines. Built with icpx only: the free
  and contrib-llvm modes with intel/llvm, a smaller GPU, the UHD 770 and the Windows cross build are **unverified**.
  The slot count is measured on the B70 alone. **Next:** the draft head (0.228 ms a step, now the largest part),
  then the routed experts (0.179).
- The draft head's 2-bit rows in bit planes (`int2_planes_gemv`, `XEMAYA_DRAFT_HEAD=ref` turns it off): the head 216 -> 130 us a draft step on the B65 (where the draft layer runs on the layer split), 26.8K code 78.5 -> 79.4 tok/s with the drafts kept (164 of 194), prose 59.7 -> 59.9; `draft_head_parity` passes on the B70, the B65 and the OpenCL CPU device. Built with icpx only: the free and contrib-llvm modes, the Windows cross build, other makers' GPUs and the other models that use `DraftHeadInt2` are unverified. Tried after it and not kept: the attention without its low FP16 halves (B65 286 -> 283 us a query over 26,800 cells, B70 167 -> 165: the matrix products are not its cost; the work-groups a card runs at once and the chunk loop's barriers are). The B70 as the last stage, by a setting (`STRATA_GPU_PCI` naming the B65, `--layer-split 24`; no code): 83.2 tok/s on the 26.8K code prompt (168 of 194 drafts kept), 59.1 on prose (125 of 247), short prompts +0.8% and +1.2% with the same drafts kept; a window costs the same 35.0 ms on the code prompt, so that reading is 4 more drafts kept in a run whose text parts from the other arm's, and the order of the cards itself is worth about 1%. The production profile is the owner's and was not changed. The drafter on the first GPU in the code (to keep 26 layers on the B70 as well) is not built.
- **Found on the way, not fixed:** on the OpenCL CPU device the scalar attention (`qsa_decode_attn.cpp`) is wrong for
  most shapes (`qsa_dense_attn_parity` there: 7 of 12 fail, off FP64 by about the output scale; it passes on the
  B70). Development parity only, no GPU path is affected.

## Release 0.1.0-alpha.1 (2026-11-10 evening; read this first)

The first public release, Linux and Intel Arc: `tools/xemaya/release.sh` builds it from a commit, `xemaya.sh` is its
command, [INSTALL.md](../INSTALL.md) its guide, [CHANGELOG](../CHANGELOG.md) what was checked.

- **Decisions of the owner (2026-11-10):** the release is an alpha for Linux and Intel Arc; Windows with CUDA and the
  hybrid segment are experimental and outside it; **MiniMax-M3.1-Flash is held back** (the catalog lists it only with
  `XEMAYA_UNRELEASED=1`, which the development host sets: `LOCAL.md`); the authors' fields of XeMaya's own commits
  were rewritten to the maintainer's GitHub identity before publication (content, messages and dates unchanged;
  the hashes cited below are the present ones), and the history before it is kept in a private archive repository.
- **Checked:** the release build's 13 host tests and three CPU-device parity tests; clean installs in Ubuntu 24.04,
  Ubuntu 26.04 and Fedora 44 containers without a GPU; serve 959 passed, 23 skipped; reuse lint, license_class,
  gitleaks over XeMaya's commits. **On GPUs** (the owner allowed one short check): the release candidate, installed
  from its archive with the PyPI run-time, DeepSeek-V4.1 Coder IQ2_XXS on B70 + B65 + B60 through `gpu_job.sh`:
  16 of 16 on both references (median 0.009 / 0.010, max 0.096 / 0.155), load 37 s, 576-token first prompt
  128 tok/s, decode 15.6-16.1 tok/s, no kernel message. Logs: `<work>/logs/release-rc2/`.
- **Published** 2026-11-10 21:32 UTC: the tag `xemaya-0.1.0-alpha.1` (commit `ce3afa7aa`), a pre-release with
  the Linux archive, the source archive and SHA256SUMS at
  https://github.com/Jumbomuffin777/XeMaya/releases/tag/xemaya-0.1.0-alpha.1; the repository is public. The published
  build itself repeated the GPU check (16 of 16 on both references, 132 tok/s first prompt at 576 tokens, no kernel
  message; `<work>/logs/release-final/`), and the archive downloaded anonymously installed and passed its checks in a
  clean Ubuntu 24.04 container.
- **Unverified:** GLM-5.3 and Qwen3.8 with the release build; any GPU but the three Arc Pro cards; the free and
  contrib-llvm modes with intel/llvm (the release is built with icpx); Windows.
- The stop on other GPU work in the handoff below still holds (the MiniMax reset is not diagnosed).
- The scripts in `tools/xemaya/` take the host's folders from the environment (`LOCAL.md` has the exports).

## Regular DeepSeek-V4.1-Flash (384 experts), two vs three GPUs, speed only (2026-11-10 22:44-22:58 UTC)

The owner asked for speeds only: **no reference comparison was run**, so these are not correctness results and are
separate from the Coder (192-expert) results above. Build: the published `0.1.0-alpha.1` release build, not rebuilt.
Model: DeepSeek-V4.1-Flash-1017-GSQ-RCO IQ2_XXS, the regular 384-expert file (129 GB), its shards and Engram file on a
PCIe Gen 3 NVMe SSD (8 GT/s x4). Each run through `gpu_job.sh` (lease, safety guard): status 0, no kernel message.
Full tables: [benchmarks/2026-11-10-ds41-flash-384](benchmarks/2026-11-10-ds41-flash-384/README.md). Logs:
`<work>/logs/ds41-flash-speed/`, `<work>/logs/ds41-flash-3gpu/`.

| 576-token prompt, 1,024-token decode | Prefill | Decode | Experts hit | Swaps |
| --- | ---: | ---: | ---: | ---: |
| B70 + B65 (`--layer-split auto` default) | 11.4 tok/s | **14.56 tok/s** | 93.7% | 8,056 |
| B70 + B65 + B60 (`XEMAYA_SLOW_LINK_GPUS=1`; blocks 0-16 / 17-33 / 34-39) | 11.2 tok/s | **11.58 tok/s** | 94.2% | 9,797 |

- **Why two GPUs win:** the B60's six fully resident blocks raise the hit rate by only 0.5 points (the most-routed
  experts already fit on two cards), while its blocks add ~17.6 ms a token (~68.7 vs ~86.3 ms): the B60's own
  execution plus the hand-off over its chipset link (7.0 GB/s); the logs do not separate those two. The CPU pool takes
  56-58% of the decode windows in both. Prefill (~11.3 tok/s) does not depend on the GPU count.
- 127-token runs, cold and warm: 10.55 / 10.60 tok/s on two GPUs, 9.76 / 9.72 on three; load 4.9-6.6 s (experts are
  read on first use, inside the prompt). Peak VRAM 59.1 GiB (two GPUs) and 80.7 GiB (three; the B60 21.7); engine RSS
  15.6-17.0 GiB.
- **XMX:** the engine reports XeStrata's XMX kernels and int8 XMX experts (oneMKL for the prompt's matrix products).
  DeepSeek's XMX attention is the default and was not disabled, but the engine does not log the attention path:
  **unverified**.

## The hybrid segment and the front-end hooks (2026-11-10, after the handoff below; no GPU was used)

Commit `0181d6adb`. A model's last blocks can run in a **segment worker** on another machine (a Windows PC
with an RTX 4090 is the target), the boundary's rows over one TCP link. `docs` for the whole feature, with the
front-end's side, the setup and the remaining work in order: FrontierUI's `docs/HYBRID.md`
(branch `fable/visual-parity`).

- Engine: `--segment-last K --remote-segment HOST:PORT` (this engine: blocks before K), `--segment-first K
  --segment-serve [HOST:]PORT` (the worker: the rest and the head), `--segment-wire f32|f16`, the secret in
  `XEMAYA_SEGMENT_TOKEN`. Code: `include/strata/hybrid/`, `src/hybrid/`, `src/platform/net.cpp`,
  `src/core/plain_segment.cpp`, and in PlainModel the segment's range, `forward_from`, `prompt_open/step/close`, the
  states' tickets. A segment's experts are read in place (`--mmap-experts` is forced).
- Server: a config's `hybrid_file` (a front-end writes it) becomes those arguments at the engine's start;
  `/v1/status` has `stages` (each stage's blocks, GPU, memory) and `hybrid`. `catalog.py --units` writes the systemd
  units and each model's `unit`, `port`, `upstream`, `blocks`, `embedding_length`, `hybrid_file` (the stages and the
  units were in the tree before this session and went in with the same commit).
- **Checked on the OpenCL CPU device** (`tools/xemaya/segment_cpu_check.sh`, logs in `logs/seg-cpu/`): MiniMax-M3.1-
  Flash Maya-S, blocks 0-44 in one engine, 45-59 in a worker over the loopback, chat template, 211-token prompt in
  chunks, 32 forced steps: **32 of 32 against the llama.cpp reference**, median |d logprob| 0.001, max 0.178 (the
  whole model in one engine: 32 of 32, 0.001, 0.120). `segment_link_test` PASS (also ASan/UBSan). serve 934 passed.
- **Windows, the CUDA target: compiled and linked, never run** (2026-11-10, `tools/xemaya/win_build.sh`, the
  contrib-llvm mode, sm_60 to sm_90, cross-built on Linux). `strata.exe` links with no warning but lld's known one
  about `sycl9.lib`. What the compiler found: `M_PI` (MSVC's `<cmath>` has none) in the three DeepSeek-V4.1 RoPE
  sources, a variable named `far` (a macro of `windows.h`) in `plain_generate.cpp`, `WINAPI` on the worker's console
  handler (the device pass warns about `__stdcall`). The Winsock branch of `src/platform/net.cpp` compiled as it was.
  `win_build.sh worker DIR` writes the folder a segment worker runs from. The PC needs, besides NVIDIA's driver:
  **`cublas64_12.dll`** (CUDA 12's cuBLAS: the toolkit, or the `nvidia-cublas-cu12` wheel's folder on `PATH`) and
  Microsoft's Visual C++ runtime (`MSVCP140.dll`, `VCRUNTIME140.dll`); read from the binaries' import tables.
- **Unverified:** any GPU, two machines, the Windows program running at all, NVIDIA's kernels on
  these models, GLM-5.3 and DeepSeek-V4.1 over the link (DeepSeek's prompts go through the windows there), a state
  saved and restored over the link on a real model, halves on a real model, the free mode.
- **Not built:** drafts (MTP), a grammar mask or logit bias, pictures with a remote segment; a RAM copy of a segment's
  experts alone (`ArenaExpertSource` loads every layer: restricting it to a segment's layers is the next engine
  step, it decides the worker's speed when its blocks exceed its VRAM); DeepSeek's cut carry in a prompt chunk;
  the link's per-request numbers in `/v1/status` (they are in the engine's stderr).
- The GPU stop of the handoff below still holds: nothing here lifts it.

## Handoff: where the work stands (2026-11-10 12:30 UTC, read this first)

- **GPU work is stopped: a GPU engine reset at 12:07:39 UTC (the owner decides whether it goes on).**
  `xe 0000:08:00.0: Fault response: Unsuccessful -EBUSY`, then `Engine reset: engine_class=bcs` (the card's copy
  engine), 16 s into the first request of a MiniMax run started for the first time **without `--mmap-experts`** (the
  experts outside VRAM in RAM: 26.29 GiB, 1,877 experts; three cards; `logs/mm-gpu/w2-warm.*`). No process had been
  signalled before it. `safety_guard.sh` stopped the job at once (exit 99); afterwards the three cards were idle
  (42 MB used each), the lease free, the gateway answering, no NIC watchdog, AER or OOM message, RAM 83 GiB available.
  The eight MiniMax runs before it, all with `--mmap-experts`, logged nothing. **Not established:** the cause. What
  differs in that run is the copies from the pinned RAM copy to the cards (the adaptive tier's exchanges, on the copy
  engine); whether a copy's address or length was wrong, or the driver refused a page of registered memory, the logs
  do not say. Until the owner says otherwise: no GPU job; and when it goes on, `--mmap-experts` stays on for MiniMax
  and the RAM copy is tried first on one card with a short request.

- **Operations.** Production Qwen (`the production unit`) is stopped and masked by the owner: leave it off,
  do not restore it. The host's other agents stay parked. GPU work is authorized on B70 + B65 + B60, one
  job at a time through `tools/xemaya/gpu_job.sh` (the lease, the safety guard, a memory cap, a time limit; it
  refuses while the production unit is active or the kernel log has a NIC, GPU, AER or OOM message). The B60 is
  named with `XEMAYA_GPUS=level_zero:0,1,2 XEMAYA_SLOW_LINK_GPUS=1`. No kernel message in any run of this session.
- **DeepSeek-V4.1** (the section "Three GPUs for DeepSeek-V4.1" below): committed and pushed (`0cb5e668f`); both
  forced references 16 of 16 on B70 + B65 + B60 with the XMX attention, 207-225 tok/s prefill, 19.5-21.7 decode.
- **MiniMax-M3.1-Flash Maya-S** (the section below): runs natively on the three cards, 32 of 32 on its chat-template
  reference. Slow so far (about 60 tok/s prefill, 2-4 tok/s decode): 30% of its experts do not fit in VRAM.
  **Next, in order:**
  1. the experts outside VRAM: the RAM copy instead of the files (the run without `--mmap-experts` ended in the
     engine reset above: find out why first, on one card), the B60's spare 3.9 GiB (a tenth layer), a tier profile at
     load, the missed experts over PCIe in decode;
  2. `mm_msa_select`'s scores are a work-item a block (FP32): a decode token at 3.8K context went 3.7 -> 2.4 tok/s
     with the selection on; score on the matrix engines or a work-group a block;
  3. the prompt profile (`STRATA_PROMPT_PROFILE=1`), then the chunked path's levers as GLM's and DeepSeek's;
  4. serve: MiniMax's chat template and tool calls (`serve/`), the vision encoder and the DSpark drafter
     (`<models>/minimax-m3.1/{vision,dspark}`, safetensors: not started; Project Maya's `src/mm3/mm3_vision.*`
     and `mm3_dspark.hpp` are the references);
  5. GLM-5.3 and Qwen3.8 forced checks again (`canon_gu_rows` now applies the experts' SwiGLU limit; the direct
     tiers are shared code): not rerun in this session.

## MiniMax-M3.1-Flash Maya-S IQ2_XXS on the Arc cards (2026-11-10)

Model: `<models>/minimax-m3.1/Maya-S/` (3 shards, 114 GB; 60 blocks, 3 leading dense, 57 x 128 experts of
14.3 MiB, 4 used; 64 heads of 128 on 4 K/V heads; the sparse attention: blocks of 128 positions, 16 taken, 1 local).
The model runs in PlainModel's generic block (`mm_`): qwen3moe's attention, `glm5_router_sigmoid` with the selection
bias, swiglu-oai (alpha 1.702, limit 7) in the dense FFN, the shared expert and the experts, and the sparse attention
of `include/strata/kernels/minimax.hpp` (`mm_msa_attn_xmx` on the matrix engines).

**What decides correctness here.** llama.cpp's CPU backend rounds a quantized product's activations to int8 a block of
256 (Q8_K); the engine rounds them a block of 32; `src/reference/mm_host.cpp` keeps floats. On the model's chat
template the three agree. On raw text without the template's first tokens (the first two references, `short` and
`mid`) the first token's row amplifies every rounding (a 2e-4 difference in a product's input moved its output by
6e-3) and no two implementations agree: those references do not decide anything.

| Check | Result |
|---|---|
| `minimax_parity` (selection, attention whole and in 16 parts, swiglu-oai) | PASS on the OpenCL CPU device and on B70, B65, B60 (the matrix-engine attention within 1.4e-6 of a double-precision reference) |
| `mm_host --ggml-acts` against llama-eval-callback, 23 tokens | token 0 equal to 4 decimals through the first block; the other tokens within 1% through the first routed blocks |
| Chat template, 211-token prompt, 32 steps: `mm_host` in floats against llama.cpp | 32 of 32, median \|d logprob\| 0.000, max 0.125 |
| the same: `mm_host --acts32 1` (the engine's rounding) against the floats | 32 of 32, mean KL 0.0003 |
| the same: **the engine on B70 + B65 + B60** (blocks 0-26, 27-50, 51-59; XMX attention; chunked prompt) | **32 of 32, median 0.000, max 0.131** |
| 3,832-token chat prompt (30 blocks: the selection is on), 32 steps, the engine on the three cards | 28 of 32, median 0.013, max 1.035; the 4 misses at reference margins 0.11, 0.18, 0.62, 1.21 |
| the same with `XEMAYA_MM_DENSE=1` (no selection) | 28 of 32, median 0.014: this prompt does not tell the selection from none |
| Raw text, 24 tokens, 16 steps: llama.cpp against `mm_host` in floats | 9 of 16 (llama.cpp's own rounding); the engine against `mm_host` 8-13 of 16 from run to run |
| the same on the host: int8 a block of 32 against floats; with the remainder rounded again (`--acts32 2`) | 9 of 16, median KL 0.20; 15 of 16, median KL 0.002 |

**Unverified:** the selection inside the model against llama.cpp's own selection (only the kernel's parity test checks
it); `mm_host` at 3.8K tokens (hours on the host); the 528-token raw reference; contexts past 3.8K; the serve path,
the chat template in `serve/`, tool calls; vision and the drafter (not started); the free mode and the Windows
cross build (built with icpx 2026.2 only).

**Speed, first runs** (three cards, `--layer-split auto`, `--mmap-experts`, greedy, `--spec 0`; one load, requests in
turn; the host's CPU was shared with reference jobs during this run, so the figures are a floor):

| Request | Prefill tok/s | TTFT s | Decode tok/s | Experts hit in VRAM |
|---|---|---|---|---|
| chat, 211 tokens, first after the load | 2.0 | 108 | 1.78 | 78% |
| 3,832 tokens (3,645 read) | 50.9 | 72 | 2.16 | 86% |
| chat again | 7.4 | 29 | 2.94 | 84% |
| 3,832 tokens again | 59.7 | 61 | 2.32 | 89% |

VRAM: B70 31.6 GB, B65 31.7 GB, B60 23.0 GB. The tier holds 4,608 of 7,296 experts (B70 69 a layer, B65 75, the
B60's 9 layers whole). Each request read 95-198 GB from the model's files: the experts outside VRAM are read from the
drive every time under `--mmap-experts`, and the CPU pool took 92% of the decode windows' time.

## Three GPUs for DeepSeek-V4.1 (2026-11-10 04:30-06:12 UTC, commit `0cb5e668f`)

Coder GSQ-RCO IQ2_XXS on B70 + B65 + B60 (`--layer-split auto` with `XEMAYA_SLOW_LINK_GPUS=1`: blocks 0-13, 14-28,
29-39, every expert in VRAM), greedy, forced along the llama.cpp v0.8.0 CPU references. Logs:
`<work>/logs/window6/`.

- A layer split now cuts anywhere (`PlainModel::DsCarry`: the closed compressed rows, the last selection and the
  candidate blocks cross a cut with the streams); a stage whose tier holds every expert plans its windows' experts on
  the GPU (`MoeWindow::direct`: no ring, a window one graph); `ds41_sink_attn_xmx` in prompt chunks and windows.
- Correctness: three stages on the OpenCL CPU device 16 of 16 on both prompts; three GPUs with the XMX attention
  16 of 16 (median 0.009, max 0.096) and 16 of 16 (0.010, 0.155). GLM-5.3 on three GPUs: 126 of 128, its baseline.
- Warm 576-token prompt: two GPUs chunked 79.9-100.0 tok/s, three GPUs 99.2-110.3, + direct 124.7-125.4, + XMX
  **206.9-209.2**; 2,876 tokens: 93.2, 93.2, 100.3, **224.8** tok/s; the first prompt after a load 15.9 -> 133.9
  (the load 6 -> 37 s: it reads all 68 GB). Decode after those prompts: 15.6-16.6, 15.1-16.1, 15.6-18.0,
  **19.5-21.7** tok/s.
- Not checked: Qwen with direct tiers on a GPU, the full 384-expert model on three GPUs.

## Works (checked)

| What | How it was checked |
|---|---|
| Builds with oneAPI icpx 2026.2 | Core, tests and parity binaries, plus the full `strata` engine (GLM and DeepSeek kernels included), with 0 errors |
| Host tests | 13 XeStrata host tests pass, plus `model_spec_test` and `ds41_manifest_test` |
| GLM-5.3-Flash kernels | `glm5_parity` PASS, 28/28, on the OpenCL CPU device and on **each Arc card** (Level Zero, 2026-11-09) |
| GLM Maya GGUFs | Maya-S v2 IQ2_XXS reads as `glm5-next` (45 trunk + 1 MTP layers, 42 MoE layers, 34 KDA layers); all its tensor types are supported; `setup.py` lists Maya-S-v2/S24/XS/M/L, pinned with sha256 |
| DeepSeek-V4.1 model spec | `model_spec_test` reads the ISTA-DASLab GSQ-RCO and Coder IQ2_XXS files (40 layers, 38 compressed, 2 Engram modules, 384 / 192 experts) |
| DeepSeek-V4.1 tensors | `ds41_manifest_test` passes both real models: 6 shards, all 1043 tensors with llama.cpp's shapes, in bounds, no unknown tensor |
| DeepSeek-V4.1 kernels | `ds41_parity` PASS, 18/18, on the CPU device and on **each Arc card** (2026-11-09): router, mHC pre/collapse, compressor, Engram gate + hash, YaRN RoPE (and its inverse), indexer, top-k, candidate blocks, sink attention |
| Serve layer | 14 upstream Strata tool-call commits ported (#4663, #4701, #4702/#4703, #4751, #5040, #5276, #5281, #5409, tool_choice required, Anthropic tool-result order). Full suite: **930 passed, 23 skipped, 0 failed** (baseline was 862) |

| F32 mHC mixers (Maya's GLM files) | PlainModel takes F32 `hc_attn_fn` / `hc_ffn_fn` (`upload(..., f32)`): the decode window multiplies them with `f32_gemv_fp32_mmvf_multi` (8 rows a launch), the prompt chunks with `f32_gemm_rows`, F32 throughout as llama.cpp's `mul_mat`. `glm5_parity` checks both products and `glm5_hc_pre` on their mixes against a double-precision host reference (T = 3, 11, 37; worst 1.2e-5) on the CPU device: PASS. A static scan of Maya-S v2's 1,412 tensors finds no other type the loader refuses (MTP experts Q2_K / Q3_K, trunk experts IQ2_XXS / IQ2_S / IQ3_XXS pass `native_expert_supported`). Not yet loaded on a GPU |
| llama.cpp reference for the window | `xemaya/reference/glm53-maya-s-v2-greedy16.json`: llama.cpp v0.8.0 (8642541b2) built CPU-only (`tools/xemaya/ref_cpu.sh`, no GPU touched), the saved 11-token prompt, 16 greedy tokens with each step's top-5 log-probabilities: " natural selection, genetic variation, and adaptation.\n\nExplanation:\n\nThe three most important ideas". Step 3 is a near-tie (" genetic" -1.552 vs " common" -1.564) |
| iq_parity fixtures | `tools/iq_fixture.py` wrote all 10 formats to `<work>/iq_fixture` (rows fetched by range request from the pinned Qwen3.8 GSQ-RCO revision). On the CPU device: **0 failures**, all 10 formats (dequantization exact, products within 9.7e-3 relative, the test's bound 2e-2). The run took about 35 minutes, most of it the OpenCL CPU compiler on the IQ4_NL kernel; a first run with a 15-minute limit timed out there |
| Element-wise kernels | `elementwise_parity` 0 failures on each Arc card (needs Level Zero; 2026-11-09) |
| GLM Maya-S v2 files | sha256 of all 3 parts recomputed before the GPU window: match Hugging Face |

## GPU window 2026-11-09 14:01-14:17 UTC (owner-approved; production Qwen stopped by the owner)

Lease: whole-host `gpulease.py run --holder xemaya-dev` (no `gpu_partitions.py` edit: its `OWNERS` are one-card
partitions, and a holder not in `OWNERS` takes the whole host). Preflight passed. Script: `tools/xemaya/gpu_window.sh`;
logs in `<work>/logs/window/`. Ended by the owner's `xemaya-window-end.sh` (Qwen healthy after 60 s).

| Step | Result |
|---|---|
| Kernel parity, B70 / B65 / B60 | `glm5_parity` PASS, `ds41_parity` PASS, `elementwise_parity` 0 failures, on all three |
| `iq_parity` | 10 "missing fixture" on all three: its test data is not on this host (not a kernel result) |
| XeMaya load of Maya-S v2 | **Refused in 1 s**: `blk.0.hc_attn_fn.weight is F32, which the native matrix-vector kernels do not take`. Maya's files keep the mHC mixers (`hc_attn_fn`, `hc_ffn_fn`, 16384 x 24) in F32; `plain_glm5.cpp`'s `hc_read` multiplies them with `native_mmvq` (quantized and BF16 rows only). Unsloth's files, which XeStrata was tested with, do not have this |
| llama.cpp reference (v0.8.0 SYCL, `--n-cpu-moe 12 -ts 34,34,24`) | Loaded in ~200 s, then took 67 s for the first 7 prompt tokens (first-run kernel compilation on three cards and/or page-cache pressure under the 60 G cap); stopped at 14:15 to protect the window. Prompt ids saved (`prompt.ids`: "The three most important ideas in the theory of evolution are" = 785,2326,1429,2989,6708,304,279,10121,315,15367,525); no reference tokens |
| Speed test | Not run (no model loaded) |

Next window needs: F32 mHC mixers in PlainModel (an F32 or F32->BF16 path in `hc_read`, checked by a CPU-device parity
test first), the iq fixtures (`python tools/iq_fixture.py --out logs/iq_fixture`, then `iq_parity logs/iq_fixture`), and a llama.cpp reference produced
beforehand on CPU or with a warmed build so the window is spent on XeMaya.

## GPU window 2: GLM-5.3-Flash Maya-S v2 on the Arc cards (2026-11-09 15:39-16:13 UTC)

Owner-approved; production Qwen stopped and the agents parked by the owner. Whole-host lease
(`gpulease.py run --holder xemaya-dev`), preflight passed, `gpu_partitions.py` untouched. Ended with
`xemaya-window-end.sh` (Qwen healthy after 60 s). Raw lines of every run:
`xemaya/bench/2026-11-09-glm53-maya-s-v2-window2.txt`; logs in `<work>/logs/window2/`.

Model: GLM-5.3-Flash Maya-S v2 IQ2_XXS (89.8 GiB, sha256-checked). Engine: `build-engine` (icpx 2026.2, JIT SPIR-V,
`SYCL_CACHE_PERSISTENT=1`), `--max-context 4096`, greedy, one process per run (load not included in the speeds).

### Correctness

| Check | Result |
|---|---|
| `glm5_parity` (incl. the F32 mixer checks), `ds41_parity` | PASS on B70, B65 and B60 |
| `iq_parity` (10 formats, real rows) | 0 failures on B70, B65 and B60 |
| First load | Stopped at `blk.3.indexer.proj.weight` (Q8_0 in Maya's file; the loader took F32/BF16 only). Fixed in the window: `upload_f32` widens Q8_0 exactly on the host. Reload succeeded |
| 16 tokens forced along the llama.cpp v0.8.0 CPU reference | **PASS**: top-1 equal at 16 of 16 steps (including the reference's near-tie at step 3), median \|d logprob\| 0.013, max 0.399 |
| Free greedy run | first 16 tokens identical to the reference |
| MTP drafts (`--spec 3`) | short prompt: the same 128 tokens as without drafts. After the 2,377-token prompt: identical to token 58, then a different pick at a near-tie (token 59: 320 at -1.996 vs 323 at -2.125, margin 0.13), as batched verify windows round differently |
| Repeatability | two runs of the same configuration gave the same 64 tokens |

### Speed (prompt of 2,377 tokens + 128 generated unless noted; TTFT = the prompt's time, the first token included)

| Configuration | Prefill tok/s | TTFT s | Decode tok/s | Experts hit in VRAM |
|---|---|---|---|---|
| 3 GPUs, old auto split (B60 7 layers) | 92.1 | 25.8 | 13.48 | 92.6% |
| 3 GPUs, `--layer-split 19,35` | 99.5 | 23.9 | 13.82 | 95.0% |
| same, `--kv-ram off` | 100.3 | 23.7 | 13.45 | 95.0% |
| same, MTP drafts `--spec 3` | 92.3 | 25.8 | **15.97** (69.8% accepted) | 93.4% |
| 3 GPUs, new auto split (B70 16, B65 17, B60 9 MoE layers) | 92.9 | 25.6 | 13.87 | 94.5% |
| 2 GPUs B70 + B65, auto (64 generated) | 92.8 | 25.6 | 12.48 | 76.7% |
| 1 GPU B70 (64 generated) | 88.7 | 26.8 | 6.15 | 41.8% |
| 3 GPUs, new auto, 11-token prompt, **512 generated** | - | - | **17.30** | 95.8% |
| same with `--spec 3` | - | - | **22.90** (84.0% accepted) | 94.9% |

Baselines (Maya's report, 2,377-token prompt + 128, second warm request): stock llama.cpp v0.8.0 SYCL 68.3 / 13.6,
grouped MUL_MAT_ID 108.9 / 14.0. XeMaya: prefill **+36-47% over stock**, 8-15% under the grouped build; decode at
2.4K context **on par** without drafts (13.4-13.9) and **+14% over the grouped build with MTP drafts** (15.97); at short
context 17.3 / 22.9 tok/s. Caveats: the baseline's prompt text was not found, so this prompt is the same length of
different text (`docs/DETAILS.md`); prefill varied 92-100 tok/s between runs with the share of experts read from the
NVMe during the prompt.

### Where the time and memory go (telemetry: xpu-smi 1 s samples, /proc/meminfo, /proc/diskstats)

- **VRAM**: B70 29.5 / 32 GiB, B65 29.5 / 32 GiB, B60 21.9 / 24 GiB (3 GPUs). The VRAM tier holds 10,427-10,690 of
  12,096 expert slots (6.8 MiB each).
- **GPU activity** (xpu-smi compute %, decode): B70 53%, B65 62%, B60 45%; prompt 26-39%. These include the cards'
  waits on the host between layers.
- **RAM**: MemAvailable stayed >= 70 GiB. Pinning all experts would need 80 GiB plus 95.7 GiB beside them, so the
  experts outside VRAM are read in place through the page cache (6.6 GiB resident complement, ~67 GiB cached).
- **PCIe**: host links measured 28.6-28.7 GB/s (B70, B65) and 7.0 GB/s (B60). No routed expert crosses PCIe in decode
  (misses run on the CPU pool, 15 workers); the adaptive tier's swaps (700-1,900 a run, 6.8 MiB each) do.
- **NVMe**: load reads 82-105 GB at 1.55-2.0 GB/s (53-60 s); a 2,377-token prompt reads 9-18 GB (0.4-0.7 GB/s);
  3-GPU decode ~0.03 GB/s. One GPU: decode reads 0.69 GB/s, so its 6.15 tok/s is NVMe/page-cache bound.
- **Decode profile** (`STRATA_WINDOW_TIMES`): a token is 42 MoE rings (GPU to host and back). Old split: the GPU took
  0.96 ms to each ring and the host 0.76-1.10 ms to answer (plan + the CPU's missed experts), the CPU the critical path.
  Giving the B60 more layers cut the answer to 0.30 ms and decode rose 11.95 -> 16.14 tok/s (short prompt). At 2.4K
  context the GPU's part grows to 1.46 ms a ring: the DSA attention.
- **Prefill profile** (`STRATA_PROMPT_PROFILE`, 2,377 tokens, the three stages summed): DSA attention 10.4 s (46%),
  routed experts 7.8 s (34%), KDA 2.6 s, shared/dense FFN 0.6 s, staging and head 0.7 s.

### Code changes made in the window (committed)

1. `upload_f32` takes Q8_0 (Maya's `indexer.proj`), widened exactly on the host.
2. `--layer-split auto`: a slow-link GPU's whole layers are sized by the file's mean routed-block bytes at 97% of its
   room (was the largest layer at 80%): the B60 gets 9 MoE layers instead of 7, and decode after 2,377 tokens went
   13.48 -> 13.87 tok/s with no manual split.

### Remaining bottlenecks and gaps (not production-ready)

1. **DSA attention** (`glm5_mla_attn`, one work-group per head, FP32 vector code; the indexer): 46% of prefill and the
   context-dependent part of decode. Next: an XMX (joint_matrix) / split-over-cells version, parity-tested on the CPU
   device first.
2. **Prefill experts** (34%) and the 9-18 GB of NVMe reads per long prompt: the page cache cannot hold the model under
   the 60 GB cap.
3. **Load time** 53-60 s, NVMe-bound at ~1.6 GB/s.
4. **42 host round trips per token**; at most ~0.3 ms each on the host now, ~1 ms on the GPU.
5. Untested: contexts beyond 2.4K, the OpenAI/Anthropic serve path, tool calls, streaming, long soaks, concurrent
   requests, and other prompts. Correctness rests on one 16-token comparison plus the kernel tests.

## Earlier handoff (2026-11-10 01:00 UTC; superseded by the one at the top)

- **2026-11-10 03:54 UTC: DeepSeek-V4.1 runs natively on the B70 + B65** (window 5, the section below this handoff).
  Steps 1 and 2 of the list here are done; step 3 (the chunked prompt path) is next.
- **No GPU window is open.** Window 4 was closed at 22:50 UTC (production Qwen healthy, lease `qwen38-strata-iq3s`).
  The host's other agents are parked by the owner. A new window needs the owner's word; then B70 + B65 only, every job under
  `tools/xemaya/safety_guard.sh`, preflight, the lease (`window4_qwen.sh` shows the form).
- **DeepSeek-V4.1 is the main line.** Done and pushed: `src/reference/ds41_host.cpp` (the whole model on the host, the
  oracle), `src/core/plain_ds41.cpp` (the block in PlainModel), the state kernels in `ds41.hpp`, IQ1_M down rows.
  Checked: see the table below. **Next, in order:**
  1. (done 2026-11-10 00:55 UTC) the 576-token prompt on the OpenCL CPU device passes: the engine's top-k and
     candidate blocks agree with llama.cpp (table below; `logs/ds41-cpu/run-long.sh mid`);
  2. in a GPU window (`tools/xemaya/window5_ds41.sh`, prepared, refuses without an open window): `ds41_parity` again, then the Coder file on B70 + B65 forced along
     `xemaya/reference/ds41-coder-{short,mid}.json` (`--spec-follow`, `--dump-logits`, `compare_ref.py --forced`),
     then prefill / decode / TTFT / VRAM residency; GLM's forced check again (the checkpoint loop was regrouped);
  3. the chunked prompt path (the prompt runs in decode windows of 8 now: correct, slow), then the full 384-expert
     model, the DeepSeek chat template and DSML tool calls in serve.
- **Qwen3.8:** benchmarked (below). XeMaya equals XeStrata 0.2.2 and trails upstream Strata v0.2.12 by 17% in prefill.
  The lever found: `STRATA_PREFILL_MMQ=0` (+7%); making it the measured default for 8K chunks is open work.
- Tools of this window: `tools/xemaya/{qwen_bench.py, make_qwen_prompts.py, window4_qwen.sh, qwen_report.py,
  ref_ds41.sh}`; raw results `xemaya/benchmarks/2026-11-09-window4-qwen/` and `<work>/logs/window4/`.

## GPU window 5: DeepSeek-V4.1-Flash's first runs on Arc (2026-11-10 03:35-03:54 UTC)

Owner-authorized (60 minutes, deadline guard at 04:26); B70 + B65 only (`level_zero:0,1`), every job under the lease and
`safety_guard.sh`; no kernel message (NIC watchdog, engine reset, AER, OOM) during the window. Closed with
`xemaya-window-end.sh` at 03:54 (Qwen loaded after 54 s, lease `qwen38-strata-iq3s`); the agents stayed parked. Logs:
`<work>/logs/window5/`. Engine: `build-engine` (icpx 2026.2), `--layer-split auto` (B70 blocks 0-19, B65
20-39; 20 MoE layers each, 172 and 156 slots a layer of 192), `--mmap-experts`, `--spec 0`, greedy.

**Correctness** (Coder GSQ-RCO IQ2_XXS, forced along the llama.cpp v0.8.0 CPU references):

| Check | Result |
|---|---|
| `ds41_parity`, `glm5_parity` on the B70 and the B65 | PASS |
| 576-token prompt, 16 steps | top-1 equal at **16 of 16**, median \|d logprob\| 0.015, max 0.076 |
| 24-token prompt, 16 steps | top-1 equal at **15 of 16**: step 3 flips at a reference margin of 0.211 (':' -0.962 in the reference, -1.136 here), which the script's near-tie rule does not excuse; median 0.002, max 0.175. The OpenCL CPU device took the reference's token there (-1.096) |
| GLM-5.3 Maya-S v2 forced along chat-agent (the checkpoint loop was regrouped for DeepSeek) | 126 of 128, median 0.012, max 0.395: window 3's count; no regression seen |
| 2,876-token prompt (coder-mid's text five times) + 64 tokens | runs to the end, no fault; not compared with a reference |
| The full 384-expert model (GSQ-RCO IQ2_XXS), 24-token prompt + 48 tokens | loads (9.1 s) and generates; **not compared with a reference** (there is none for this file yet) |

**Speed** (Coder; the prompt runs in decode windows of 8 tokens, there is no chunked path yet):

| Run | Prefill tok/s | TTFT s | Decode tok/s | Experts hit in VRAM |
|---|---|---|---|---|
| 576-token prompt, first after a load (cold tier, the files read from the drive: 234 GB) | 10.8 | 53.4 | 14.7 | 81.3% |
| 576 tokens of other order, same process (warm) | **48.5-48.9** | 11.8 | **16.3** | 99.0% |
| 24-token prompt, warm | 21.1 | 1.14 | 15.8 | 97.0% |
| 2,876-token prompt, one process from cold | 26.3 (whole prompt) | 109 | 15.9 | 95.2% |
| Full 384-expert model, 24 tokens, cold (585 of 6,540 slots filled) | 2.2 | 11.1 | 3.0 | 28.0% |

VRAM while loaded: B70 31.6 GB, B65 31.5 GB. Load 6 s (Coder). Decode does not slow with context (15.9 tok/s at 2.9K).

**Where the time goes** (`STRATA_WINDOW_TIMES`; a token or window is 40 MoE rings):

- Decode, one token a window: the GPU reaches a ring in about 0.76 ms; a warm token takes 61 ms, so about half of it is
  the host's answer and the round trip of each of the 40 rings, as GLM's 42.
- Prompt windows of 8: the GPU's part is 1.5-3.9 ms a ring (rising with the context), 60-150 ms a window, which alone
  caps the windowed prompt near 50 tok/s. **The chunked prompt path is the prefill lever**, not tuning the windows.
- Cold: the first prompt after a load reads 234 GB from the model's files in 53 s (the load drops them from the page
  cache; the tier's slots are filled a window at a time, 5,592 swaps), with the host answering a ring in 22 ms.
  Filling the tier at load from a saved profile (`--profile`, as Qwen's) is the cold-TTFT lever.

**Since the window (CPU only, 2026-11-10 04:05 UTC): the chunked prompt path is written** (`src/prefill/plain_prompt_ds41.cpp`,
chunks of up to 1,024 tokens; `XEMAYA_DS41_PROMPT=windows` gives the old path, `XEMAYA_DS41_CHUNK=N` the chunk). On the
OpenCL CPU device, one stage, forced along the llama.cpp references: 24-token prompt 16 of 16 (median 0.007, max 0.073),
576-token prompt 16 of 16 (median 0.015, max 0.099), so the chunk's compressor, candidate blocks, top-k and Engram
agree with the windows'. **Unverified: on an Arc GPU, and the two-GPU hand-off of the streams and the lagging pre**
(the CPU device runs one stage). The CPU device's profile of 576 tokens (not GPU timings): the experts 60%, the
attention and its output 23%, the projections 7%. For the CPU device `event_record` now marks with a barrier where a
device has no profiling tags.

**Next:** a GPU window for the chunked path (forced checks on B70 + B65, then prefill speed and its profile); a tier profile at
load; a llama.cpp reference for the full model and longer prompts; then decode (fewer host round trips).

## GPU window 4: Qwen3.8 Flash-Next on three engines, DeepSeek-V4.1 (2026-11-09 21:28-22:50 UTC)

Owner-approved; B70 + B65 only (`ONEAPI_DEVICE_SELECTOR=level_zero:0,1`), no B60, every job under the lease and
`safety_guard.sh` (no trip; no NIC, xe or AER message in the kernel log). Ended with `xemaya-window-end.sh`.

**Qwen3.8 Flash-Next ISTA GSQ-RCO IQ3_S**, the production profile's arguments (`qwen38-ista-iq3s.json`: layer split
26, int8 KV, 8192-token prompt chunks, `--pipeline-windows 1`, context 65,536 here, vision off), one load per run,
the same token ids to every engine (`prompts/qwen`: 26,800-token prompts of source files with a code or a prose
request, 256 greedy tokens). XeStrata and XeMaya do not have upstream's `--stream-experts`, `--trim-stage-weights`
and `--vram-reserve-mib`: they ran with `--mmap-experts` (every expert was in VRAM in all runs: 100% hits).

| Engine | 26.8K prefill tok/s | TTFT | Code decode tok/s | Prose decode tok/s | Short prompt code / prose |
|---|---|---|---|---|---|
| Upstream Strata v0.2.12 (engine 0.1.58 SYCL, the production binary), `--spec 4` | 2,211 / 2,216 | 12.1 s | 78.3 (85% of drafts kept) | 59.2 (56%) | 83.9 / 58.7 |
| XeStrata 0.2.2 (tag `xe0.2.2-1`, built here with icpx 2026.2), `--spec 4` | 1,859 / 1,876 | 14.4 s | 76.5 (83%) | 57.3 (53%) | 80.4 / 61.4 |
| **XeMaya** (`b5bf12519`), `--spec 4` | 1,842 / 1,884 | 14.6 s | 76.6 (83%) | 57.1 (53%) | 80.4 / 61.4 |
| **XeMaya**, `--spec 4`, `STRATA_PREFILL_MMQ=0` | **1,989 / 1,996** | 13.5 s | 70.1 (76%) | 60.9 (63%) | 80.2 / 61.7 |
| Upstream Strata v0.2.12, `--spec 2` | 2,188 / 2,181 | 12.3 s | 67.3 | 58.1 | 68.8 / 59.5 |
| XeStrata 0.2.2, `--spec 2` | 1,859 / 1,887 | 14.4 s | 67.6 | 59.3 | 68.9 / 62.0 |
| XeMaya, `--spec 2` | 1,832 / 1,886 | 14.7 s | 67.7 | 59.1 | 68.9 / 61.9 |

- **Against the targets** (XeStrata's historical 1,939 / 55.7 / 77.3 on B70 + B65, other prompts): prefill 1,989-1,996
  with `STRATA_PREFILL_MMQ=0` (beats it; 1,842-1,884 by default does not), prose 57-61 (beats it), code 76.6 after a
  long prompt and 80.4 after a short one (the historical figure's prompt is unknown). In this controlled A/B XeMaya
  does **not** beat upstream Strata v0.2.12's prefill (2,211) or its code decode after a long prompt (78.3).
- **Drafting cannot be turned off** for a native IQ pack on any of the three (`--spec T` needs T >= 2); `--spec 2` is
  the least drafting. Agent turns: a follow-up to a 26.8K conversation starts in 0.23-0.27 s on all three (whole
  prefix reused); a second request sharing 26.7K of prefix reuses 16,384 tokens (two chunks) on all three.
- **VRAM:** Strata 30.9 / 30.5 GiB (B70 / B65), XeStrata and XeMaya 28.5 / 27.9 GiB. Load: 10 s, 13-63 s, 15-19 s.
- **Where XeMaya loses the prefill:** the routed experts' products. Upstream's timed run spends 453 ms dequantizing
  and 2.4 s in the experts' matrix products of 26.8K tokens; XeMaya's timed run (its timing adds syncs: 1,138 tok/s)
  spends 7.1 s and 3.9 s there. The measured int8 / FP16 choice (int8 below 362 rows an expert on the B70, 181 on
  the B65) loses to FP16 everywhere at 8K chunks (+7%); 4K and 16K chunks do not help (1,844-1,872, 1,783-1,803).
- **Where it loses the decode:** the verify window costs the same (32.09 ms on both); XeMaya's draft step is 4.4 ms
  against 3.1 ms. Fixed on the way: the 2-bit draft head was never built for this file's Q6_K head (the engine's
  split row order had no host dequantizer, `b5bf12519`); built, it measured slower here (214 vs 185 us a step) and
  the engine keeps the whole head, so the decode did not change. The remaining gap is the draft layer itself.
- The router's label for production still says `strata-0.2.11-sycl`; the installed release is v0.2.12
  (`DEPLOYMENT-v0.2.12.json`, engine sha256 223c2440...). Not changed (the router's config is the owner's).

**DeepSeek-V4.1-Flash** (ISTA-DASLab GSQ-RCO IQ2_XXS; Coder: 192 experts, 68 GB; full: 384 experts, 138 GB; Engram
table 110 GB IQ4_NL):

| Check | Result |
|---|---|
| `ds41_host` (the whole model on the host in F32) forced along llama.cpp v0.8.0's CPU reference, Coder, 24-token prompt | top-1 equal 16 of 16, median \|d logprob\| 0.003, max 0.110 |
| the same, 576-token prompt (compressed rows past the top-k of 512, candidate blocks) | 16 of 16, median 0.011, max 0.043 |
| `ds41_parity` with the new state kernels (ring store, block positions, streaming compressor, cache store), B70 and B65 | PASS on both |
| The engine's block (`plain_ds41.cpp`) on the OpenCL CPU device, Coder, 24-token prompt, forced | 16 of 16, median 0.007, max 0.134 |
| The engine's block, 576-token prompt (compressed rows past the top-k, candidate blocks), CPU device | 16 of 16, median 0.009, max 0.062 |
| On an Arc GPU | **not run yet** (the block was finished after the window closed) |

Tensor types of the Coder file and the engine's kernels: Q8_0 and Q5_K projections (native_mmvq), BF16 compressor,
router and indexer weights (widened at upload), F32 mixers, IQ1_M / IQ2_XS experts (IQ1_M down rows added), IQ4_NL
Engram rows (dequantized on the host). The full model's reference and the DSML serve path are not done.

**GLM-5.3:** no GLM run in this window; the kernels are unchanged. `plain_model.cpp`'s recurrent checkpoint loop was
regrouped for the DeepSeek state: GLM's forced check must be repeated in the next window before any claim.

## The 18:46 UTC reset of 2026-11-09: what the logs show (read-only review)

- **It was not an orderly reboot and not a kernel crash that left a trace.** The previous boot's journal ends at
  18:45:24 in the middle of normal messages (containers starting, firewall lines), with no shutdown sequence; the new
  boot starts at 18:46:01 and finds the journal "corrupted or uncleanly shut down". The firmware's reset reason is
  `0x00200800: ACPI power state transition occurred` (the two clean reboots before it show `0x00080800: software
  wrote 0x6 to reset control register 0xCF9`). kdump was armed and left no dump; no panic, oops, MCE, thermal, OOM,
  hung-task, xe, NVMe or AER message in the last 16 minutes; the watchdog-reset and thermal bits are not set.
  That pattern fits a power-off and power-on from outside the OS (a held power button or a power cycle); the logs
  cannot say who or what did it.
- **No XeMaya command asked for a reboot.** None of its scripts contains one, and no reboot, poweroff or sysrq
  appears in the journal. XeMaya's last job (`window3.sh`) had finished and unloaded at 18:41:46, 3.6 minutes before
  the reset; the GPUs were idle.
- **The network:** `eno1` (RTL8126, r8169) logged a transmit timeout at 17:49:58 and at 18:29:25 (during the 64K and
  128K runs). It **recovered** after 18:29: remote logins succeeded at 18:31:48 and 18:32:35. The final
  loss began at 18:37:09 (DNS queries failing even to the gateway, then "network
  is unreachable"), with **no** kernel message and no link change, while XeMaya's agent session was running with the
  B60 loaded (its copy engine busy in bursts) and about 30 s before XeMaya reloaded the model. The earlier STATUS text
  ("clean shutdown 18:45:12", "unreachable from 18:29") was wrong on both points and is corrected here.
- **What links it to XeMaya:** timing only: three network failures in one evening, all while XeMaya used the B60
  behind the chipset, none in the four days before or in window 4 (B70 + B65 only, 80 minutes of GPU load, no
  event). **Not established:** the mechanism (chipset uplink contention is a hypothesis; a NIC firmware or driver
  stall, or something on the LAN side, would look the same from these logs), and why the third failure logged
  nothing.
- **Mitigations and what they do not cover:** the B60 is out of auto splits, every GPU job runs under
  `safety_guard.sh` (it would have stopped the job at both logged timeouts, and at the third through its gateway
  ping), engines are not SIGKILLed. Not validated: that the B60 is the cause (that needs a deliberate, owner-run
  test), and the guard cannot restore a NIC that has already stalled.

## Incident, 2026-11-09 18:29-18:46 UTC: the development host lost its network during window 3 (read this first)

- **What happened:** the onboard RTL8126 5 GbE NIC (`eno1`, r8169 driver) logged `NETDEV WATCHDOG: transmit queue 0
  timed out` at 17:49:58 and 18:29:25, the host then lost every path, and stayed unreachable until it was
  rebooted (clean shutdown 18:45:12). No kernel panic, no OOM, no GPU fault at the end.
- **Cause (most likely, from evidence):** those are the only two NIC timeouts in five boots (4 days), and they fall in
  XeMaya's two heaviest runs: the 64K prompt (17:44-17:50) and the 128K prompt (18:20-18:31). The B60 (0e:00.0) is the
  only GPU behind the chipset, and the chipset's one uplink also carries both 5 GbE NICs, Wi-Fi, SATA and USB (the B70,
  B65 and the model's NVMe are on CPU lanes). Those prompts streamed the experts the B60's VRAM missed, ~6 GB a 4K-token
  chunk at its ~7 GB/s link, for minutes on end. Production Qwen never uses the B60.
- **Also seen:** two GPU engine resets with page faults on the B70 (17:24:10, 17:38:27), exactly when XeMaya engines
  were killed with SIGKILL in the middle of GPU work. They did not take anything down.
- **Recovery:** after the reboot, no XeMaya process or lease was left; `xemaya-window-end.sh` restored the router and
  Qwen (healthy after 60 s) at 18:48.
- **Changes so it does not happen again:**
  1. `--layer-split auto` leaves a GPU on a slow host link (under half the first GPU's) out of the split unless it is
     named (`--split-device`) or `XEMAYA_SLOW_LINK_GPUS=1`: on the development host XeMaya runs on the B70 + B65 by default (window 2:
     same prefill, decode 12.5 vs 13.9 tok/s).
  2. `tools/xemaya/safety_guard.sh` wraps every GPU job in the window scripts: it stops the job at a NIC watchdog, a GPU
     engine reset or fault, an OOM kill, a hung task, an NVMe timeout, a PCIe AER error, three missed gateway pings or
     MemAvailable under 12 GiB. Tested on the host (normal exit, and a forced trip).
  3. Engines are stopped with QUIT / Ctrl-C / SIGTERM and given time to exit; no SIGKILL in the tools.
  4. No 128K run, nor any long run that streams to the B60, without the owner's explicit say.
- **Owner's decision, not done (networking is off limits to XeMaya):** the r8169 driver with the RTL8126 has known
  transmit-timeout problems under load. Options: Realtek's own r8126 driver, PCIe ASPM off for the NIC, newer firmware,
  or moving the GPU that sits behind the chipset.

## GPU window 3: GLM attention, TTFT, long context, agent use (2026-11-09 17:00-18:3x UTC)

Owner-approved; production stopped and the agents parked by the owner. B70 + B65 + B60, `--layer-split auto`, Maya-S v2
IQ2_XXS. Logs: `<work>/logs/window3/`. The XMX attention was written, tested and adopted in the window.

**Correctness.** Kernel parity on each card (glm5 incl. tiled, ds41, iq): PASS. `glm5_mla_attn_xmx` against a
double-precision reference on the B70 and the B60: worst 1.3e-7. Forced along the llama.cpp v0.8.0 CPU references:

| Prompt | Top-1 equal | Median \|d logprob\| | Mean top-5 KL | Same with the original attention |
|---|---|---|---|---|
| chat-agent (128 steps) | 126 | 0.009 | 0.007 | - |
| ctx-2377 (64) | 56 | 0.067 | 0.020 | 53, 0.072 |
| code-512 (64) | 55 | 0.094 | 0.047 | 53, 0.114, KL 0.065 |

The XMX path is as close to llama.cpp as the original or closer; the differences are on both sides (mean signed -0.04
to -0.13) and look like the two 2-bit implementations' rounding, not a bug. The "no miss outside near-ties" rule is too
strict for this; a llama.cpp GPU reference would calibrate the expected spread. Prompt-end checkpoint: resumes at the
right token (198 of 774) with and without drafts; the resumed and from-scratch replies agree for 21 (15 with drafts)
tokens, then part at a different chunking's rounding.

**Speed** (prompt read and decode by the engine; TTFT = the prompt's time):

| Prompt | Attention | Prefill tok/s | TTFT | Decode tok/s |
|---|---|---|---|---|
| 2,377 | original | 94.8 | 25.1 s | 13.97 |
| 2,377 | tiled | 105.5 | 22.5 s | 16.00 |
| 2,377 | **xmx** | **152.1-161.3** | **14.8-15.6 s** | **17.36** (20.03 with MTP drafts) |
| 8K | original / tiled / **xmx** | 92.2 / 102.5 / **204.2** | 88.9 / 80.0 / **40.2 s** | 14.77 / 17.17 / **18.62** |
| 32K | xmx | 213.1 (`--kv-ram off` 217.5) | 154 s | 13.94 (17.22; 24.31 with drafts) |
| 64K | xmx | 205.9 | 318 s | 14.45 |
| 128K | xmx, drafts | 206.9 | 634 s | 21.0 |

Baselines (2,377 tokens + 128): stock llama.cpp SYCL 68.3 / 13.6, grouped 108.9 / 14.0: XeMaya's prefill is now 2.2x
stock and 1.4x the grouped build, decode 1.24x (1.43x with drafts). Attention benchmark (B70, 4,096 tokens over 8K
cells): 12.9 s original, 4.2 s tiled, 0.236 s xmx (14 TFLOP/s). The first request after a load pays ~9 s of one-time
setup (198-token prompt in 11.3 s cold, 2.9 s warm).

**Agent session through serve/server.py** (OpenAI streaming, `read_file` tool, 7 turns, context to 22K): every turn a
valid tool call (`finish_reason` tool_calls), reasoning apart from the content, the stream well formed; each turn reused
the whole conversation (cached 4,057 ... 18,906 tokens) and read only the new tool result (~3.7K tokens) at ~180 tok/s,
~20 s a turn; decode 19-33 tok/s; a cancelled stream's next request done in 3.2 s; the Anthropic route returns tool_use.
Gap found: the same prompt sent again (a retry) is read from scratch (107 s at 22K): the checkpoint is taken after the
prompt's last token, which a recurrent model cannot read again.

**Rejected after measuring:** `STRATA_RESIDENT_PIN=1` (the pinned RAM copy: the first prompt's experts took 71.6 s,
later ones no faster) and copying a group's missed experts into the staging on 8 threads (no gain; reverted).

**Where the prompt's time goes now** (2,377 tokens, the three stages summed): routed experts ~6.3 s (about half),
KDA ~2.7 s, DSA ~2.5 s (at 64K the indexer is DSA's largest part). The stages run one after another (GPU activity
16-41% each during prompts), so overlapping chunks across GPUs is the next large prefill lever; the expert stage needs a
finer GPU-side profile first.

## Since window 2 (CPU only, not yet run on an Arc GPU)

| Change | State |
|---|---|
| `glm5_mla_attn_tiled` (`src/kernels/xe/glm5.cpp`): a token and 8 heads a work-group, the latent cells loaded 32 at a time into local memory once for those heads (the original reads each cell twice for every head), an online softmax, and in decode windows a token's cells split over work-groups and merged | `glm5_parity`'s `test_mla_tiled` against a double-precision reference (prompt chunk with tail pools, decode with 32 splits, no scratch, compact `--kv-ram` rows, 16 heads): worst 1.1e-7, PASS on the CPU device. CPU-device benchmark (`glm5_parity --bench-mla`): 1.5-1.6x on prompt chunks, 1.2-1.8x on decode windows. **Off by default** (`XEMAYA_MLA_ATTN=tiled`) until the cards confirm it; the original stays the fallback. No XMX: the CPU device here cannot test joint_matrix, and the window's GFLOP/s will show whether it is needed |
| DSA's parts in `STRATA_PROMPT_PROFILE` (projections, indexer and selection, wk_b, attention, wv_b and output) | builds |
| **Prompt-end checkpoint** (`plain_generate.cpp` serve, `PlainModel::save_recurrent` / `restore_recurrent`): GLM's recurrent layers resumed only a request extending the whole live conversation, and an agent's next turn re-renders the reply (checked with serve's `ChatTemplate`: a tool call with newlines re-renders without them), so every turn read the whole conversation again. Now the recurrent state (~140 MB) is saved once a reply's first token is out, and a request that starts with that prompt resumes after it. `XEMAYA_PROMPT_CHECKPOINT=0` turns it off | builds; the window's test compares a resumed request's tokens with the same request read from scratch |
| Server tokenizer for GLM (`tools/strata_tokenizer.py` on the Maya GGUF) | ids equal to llama.cpp's on 11- and 4,258-token texts |
| New llama.cpp CPU references (`tools/xemaya/ref_cpu_ids.sh`) | chat-agent (GLM template with a tool, 128 tokens, 7 near-ties under 0.1), code-512 (64 tokens, 3), ctx-2377 (64 tokens) in `xemaya/reference/` |
| Window 2's XeMaya output for the 2,377-token prompt against the new 64-token reference | step 0 equal; at step 1 the reference itself is a near-tie (margin under 0.1) and XeMaya took the other token, so a free run checks one step only. Window 3 forces the engine along each reference and compares every step's logits (phase 4c) |
| Window-3 tools: `make_prompts.py`, `engine_serve.py` (many requests per load, the checkpoint test), `agent_session.py` (OpenAI / Anthropic agent session, tool calls, streaming, reasoning, cancellation), `window3.sh`, `window_report.py` | self-tested on a fake engine and on server.py's mock engine |

## Unverified (built, not run on an Arc GPU)

- The tiled attention, the prompt-end checkpoint and the DSA profile split (above).
- Contexts beyond 4K, the HTTP server with the GLM engine, tool calls and streaming from the real model.
- DeepSeek-V4.1 has not run on a GPU (its PlainModel block is not written yet).

## In progress or not started

- **GLM Maya-S v2 download:** shard 1 is verified, shard 2 is downloading (log
  `<work>/logs/fetch-glm-maya-s-v2.log`). Resume with
  `tools/xemaya/fetch_hf.sh peasantsmith/GLM-5.3-Flash-Maya-GGUF Maya-S-v2-IQ2_XXS
  <models>/peasantsmith/GLM-5.3-Flash-Maya-GGUF/Maya-S-v2-IQ2_XXS 50M`. Verified files are skipped.
- **The DeepSeek-V4.1 block in PlainModel:** see PLAN, Milestone 4, for the design. Not started.
- **Remaining upstream serve commits:** these conflict with XeStrata's rewritten `server.py` and need hand ports: request
  lifecycle (#4271, #4479, #4738, #4792, #5044, #3443, #3961, #2518, #4451), answers one request late (9aea047ee,
  engine side too), fatal GPU error restart (#4350, engine side too), Anthropic context-overflow wording (247397800),
  `undeclared_tool_calls` (75acfca32), deferred tool loading (9efac55f5). The runner `<work>/conf.py`
  shows a commit's conflicts and records resolutions.
- **`setup.py` still refuses icpx** and builds its own engine with intel/llvm. Until that changes, run the engine built
  by CMake (AGENTS.md) or build intel/llvm with `tools/intel_llvm_build.py` (heavy; capped jobs only).

## Needs the owner's approval (not done)

1. A GPU window for DeepSeek-V4.1's first run on Arc (B70 + B65, the safety guard, the Coder file; bounded: parity,
   two forced prompts, one speed run) and GLM's forced re-check.
2. The NIC (r8169 / RTL8126) and whether to test the B60 hypothesis deliberately: your call.
3. The router's stale `strata-0.2.11-sycl` label for the v0.2.12 production engine: your config.

## Notes

- `gh` on the Windows PC is not logged in. `gh` on the development host is (Jumbomuffin777) and is what this work used.
- Upstream history includes a 68 MB `src2.tar`. GitHub warns but the push succeeds; history is not rewritten.
- Commit identity is repo-local: `Jumbomuffin777 <ID+Jumbomuffin777@users.noreply.github.com>`.
