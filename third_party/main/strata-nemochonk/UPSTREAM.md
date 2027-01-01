<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# strata-nemochonk: sheigl Strata fork's SYCL NemoChonk engine

Source: sheigl's Strata fork, branch `feat/nemochonk-sycl` at
`b28d3f70861aa7580bde8b29ac9f5bac97c72838` ("nemochonk-sycl: move Pixtral CPU loops off the critical
path"), pushed to github.com/sheigl/Strata. MIT (`LICENSE`, "2026 Niko1221 and
the Strata contributors").

Upstream Strata (Niko1221) now has its own SYCL port (ncsy, the `.strata` pack format); this vendored
copy is our fork's GGUF-engine SYCL port, distinct from it.

## What is here

Only the files the SYCL `strata-nemochonk` program compiles or includes, at upstream's paths. The
list came from `engine/src/nemochonk/sycl/CMakeLists.txt` at that commit and the includes of the
files it compiles. The vendored tree is 127 tracked files in total
(`git ls-files third_party/main/strata-nemochonk`). It covers:

- `engine/src/nemochonk/`: the shared host files the SYCL build compiles (`nc_main.cpp`,
  `nc_cpu_mxfp4.cpp`, `nc_cpu_mxfp4_avx2.cpp`) and the headers they include (`nc_engine.hpp`,
  `nc_config.hpp`, `nc_gguf.hpp`, `nc_iq_tables.hpp`, `nc_tekken.hpp`, `nc_tekken_unicode.hpp`,
  `nc_mmproj.hpp`, `nc_sampling.hpp`, `nc_safetensors.hpp`, `nc_http_server.hpp`, `nc_elastic.hpp`,
  `nc_cpu_mxfp4.hpp`), plus `sycl/` complete (the `nc_engine_sycl.cpp` / `nc_kernels_sycl.cpp`
  copies, the grouped-XMX kernels, the CUDA-compat and oneMKL-compat headers under `sycl/include/`,
  and its `CMakeLists.txt` (changed by XeMaya item 9 below));
- `engine/src/quant/` and `engine/include/strata/quant/`: upstream's `strata_quant` x86 layer
  (the S_K/SF4/MX8 codecs `nc_cpu_mxfp4` links, and the quant types/tiers), at the upstream paths,
  with upstream's `UPSTREAM.md` (the tiers are ggml-cpu kernels ported under flavour flags; ggml is
  MIT, pin llama.cpp `3cf03257f219afbe7334045ff7c6a06ac68c627d`). `sk_codecs.cpp` is vendored
  because the tier TUs `#include` it; it is not compiled as its own TU. The `arm/` tiers are not
  vendored (x86 host only);
- `engine/src/spec/suffix_drafter.cpp` + `engine/include/strata/spec/suffix_drafter.hpp`: the
  `strata_spec` TU the engine links;
- `engine/sycl/include/strata/{sycl_queue.hpp, ze_abi.hpp, core/device_lost.hpp}`: what
  `nc_sycl_compat.hpp` includes;
- `engine/sycl/include/strata/kernels/dp4a.hpp`: the SYCL spelling of `STRATA_DP4A`, which shadows
  `engine/include/strata/kernels/dp4a.hpp` in upstream's include order, so the CUDA spelling is not
  vendored;
- `engine/sycl/include/dpct/`: Intel's SYCLomatic (DPCT) runtime headers, patched upstream for
  oneAPI 2026.2 (`entangle`/`chunked_partition` for the removed `get_tangle_group`/
  `get_fixed_size_group`). Apache-2.0 WITH LLVM-exception (`dpct/LICENSE.TXT`);
- `engine/src/image/vae/safetensors_lite.hpp`: included by `nc_safetensors.hpp`;
- `engine/third_party/stb`: `stb_image.h` v2.30, MIT or the Unlicense (`stb/LICENSE`,
  `stb/UPSTREAM.md`; byte-identical to the copy already vendored for Inkling).

Not vendored, because the SYCL build does not compile or include them: the CUDA/HIP sources
(`nc_engine.cu`, `nc_kernels.cu`, `nc_kernels.cuh`, `nc_kquant_kernels.cu`, the CUDA
`CMakeLists.txt`), and `nc_unit_test.cpp` (its only target links the CUDA core; the SYCL
`CMakeLists.txt` defines no unit-test target). `nc_sk_dispatch.cpp` is also left out: it is the
CUDA build's S_K dispatcher, and the SYCL build links `engine/src/quant/sk_dispatch.cpp` from
`strata_quant` instead; compiling both would define the same `strata::quant::sk` symbols twice.

`nc_iq_tables.hpp` is vendored, by build dependency rather than by the exclusion the audit
preferred: `nc_gguf.hpp` includes it unconditionally and its scalar IQ dequantizers use the
`iq::` tables, so the SYCL build compiles it through that header. Provenance, recorded because the
file carries no license line and calls itself "clean-room": the N1 audit found the values
identical to ggml's codebooks (ggml is MIT; see the quant pin above). The file is vendored
unchanged from upstream.

## XeMaya's changes

The standalone build is XeMaya's own `CMakeLists.txt` at this folder's root (LGPL-3.0-or-later): it
provides the `strata_includes` / `strata_spec` / `strata_quant` targets and the SYCL flags upstream
sets in its full-engine build, then adds the vendored `sycl/CMakeLists.txt` unchanged and puts the
program at the build root. `strata_spec` compiles `suffix_drafter.cpp` only (the one spec TU this
engine links; upstream's five-TU library also serves the main engine, which is not vendored here).
`tools/xemaya/build_nemochonk.sh` drives it.

Four upstream mainline commits (the N1 audit's whole take list; no other mainline commit is taken)
and one verify-only fix land in five files, each change marked `XeMaya:` in the file. A sixth
vendored upstream file is XeMaya's own build project (item 6 below), a seventh carries a
XeMaya-only kernel change (item 7 below, tuning story T3), and item 8 below (P3 promote-arena
hardening) changes `nc_engine_sycl.cpp` again -- already one of the five, so the count of
differing files was unchanged at seven. Items 9 and 10 below (U3, 2026-12-21, XeMaya-only) make
the vendored build compiler-portable (plain intel/llvm clang++ as well as icpx) and add the
free-mode fallback: three more files differ from the `b28d3f708` base, taking the count to ten.
Item 11 below (2026-12-26, XeMaya-only) adds the host-RAM multi-conversation prefix cache in
XeMaya's own `nc_conv_cache.hpp` (LGPL-3.0-or-later) and updates `nc_main.cpp` (eleventh
differing upstream file) along with already-counted `nc_engine.hpp` and `nc_engine_sycl.cpp`.
Those mixed files are therefore under LGPL-3.0-or-later
AND MIT (see `REUSE.toml`); every other vendored
file is unchanged upstream MIT (dpct/ keeps its Apache-2.0 WITH LLVM-exception notice):

1. `engine/src/nemochonk/nc_http_server.hpp` — `08a73449b` direct take: an HTTP 400 when
   `response_format` is passed to `--port` (anything but `"type":"text"`).
2. `engine/src/nemochonk/nc_tekken.hpp` — `c93e870c7` direct take: `[AVAILABLE_TOOLS]` moves after
   `[/SYSTEM_PROMPT]`. (The commit's `terminal/serve/nemochonk_dialect.py` twin is serve wiring and
   belongs to a later story, not to this vendored engine.)
3. `engine/src/nemochonk/nc_engine.hpp` + `engine/src/nemochonk/sycl/nc_engine_sycl.cpp` —
   `f9dc280b4`: the `nc_max_verify_drafts()` helper (direct take into `nc_engine.hpp`) and, by
   manual port at the SYCL copies' matching sites, the `--chunk 1` MTP clamp, the `--lookup`
   eligibility gate, and the clamped `--lookup` proposal length.
4. `engine/src/nemochonk/sycl/nc_kernels_sycl.cpp` — `aa4ca3ba0` manual port: the Gumbel sampler's
   uniform draw is clamped below 1.0 (the top 24-bit draw rounded to exactly 1.0 gave `+inf`).
5. `engine/src/nemochonk/sycl/nc_kernels_sycl.cpp` — `6c43b3b37` (N1 verify-only) SYCL port, after
   the mandatory check: a host replica of the two GEMV accumulation orders showed the base
   `k_bf16_gemv_m` (one FMA chain) differing bitwise from `k_bf16_gemv_m1` (two chains) on 115 of
   192 rows, and the ported two-chain order matching on all 192. Ported: the two-chain accumulation
   in `k_bf16_gemv_m`, the small-M launch extended to 8 rows (cases 7/8 and the two
   `nc_bf16_linear{,_f32}` thresholds), and the one-split-count (`n_splits = 32` for `T <= 8`) in
   `nc_mqa_attention`'s 256-dim branch. The commit's other two sources have no SYCL copy here
   (`qlin_act`, `act_relu2` do not exist in the SYCL kernels; the TC-tiled threshold does not
   apply, `use_tc` is ignored in the SYCL copy).
6. `CMakeLists.txt` (this folder's root, XeMaya's own standalone project; LGPL-3.0-or-later only,
   no upstream counterpart at this path) — the `STRATA_XMX_SG16` guard fix (N2-Q1): upstream's
   condition matches `^(bmg|lnl)`, which never fires for this build's icpx-spelled default
   targets (`intel_gpu_bmg_g21,intel_gpu_bmg_g31`), so the grouped-XMX prefill compiled to its
   `return false` stub. The guard now strips the `intel_gpu_` prefix from each target before
   matching, so both the prefixed (`intel_gpu_bmg_*`/`intel_gpu_lnl_*`) and bare
   (`bmg-*`/`lnl-*`) spellings define `STRATA_XMX_SG16=1`; `spir64` still never matches. Against
   the `b28d3f708` archive this root `CMakeLists.txt` is therefore the sixth file that differs
   from base (the five cherry-pick files above plus this one; `UPSTREAM.md` is the other new
   XeMaya file).
7. `engine/src/nemochonk/sycl/nc_mxfp4_xmx_sycl.cpp` — T3 (2026-12-20, XeMaya-only, no upstream
   commit): `KS` becomes a `Cfg` template parameter (default 32, so the C16/C32 instantiations
   are behavior-identical) and the C64 tile alone selects KS64. C64 is the tile the ship
   chunk2048 prefill selects (`tokens_hint` is the chunk token count `T` from
   `nc_engine_sycl.cpp`, so 2048×10 > 32×512 takes the C64 branch; no dispatch change was
   needed). The hardcoded-32 sites move with `KS`: slab count `Kb=K/KS` (scale blocks counted
   separately as `Ksb=K>>5`), A-load `k0=kb*KS`, B-load words-per-row `KS/8` with per-word
   32-wide scale sub-block `wi>>2`, packed offset `(kb*(KS/32)+sub)*16+(wi&3)*4`, and the
   `pb` store offset `wi*8`. A 64-aligned-dims guard on the C64 branch returns `false`
   (scalar fallback) when either K dim is not 64-aligned. Variant choice and why: KS64 over a
   wider C128-class BM tile — at chunk2048 the average group is 2048×10/512 = 40 tokens, below
   even C64's BM, so BM128 would mostly add padding (and a WG1024 tile), while KS64 attacks the
   measured serialization directly: the K-loop has 2 work-group barriers per 32-wide block
   (after the combined A+B load, after MMA), so KS64 halves that cadence per token. A true
   async double-buffer was not implemented: the same threads issue the smem stores and (in the
   tensor subgroups) the MMA, and the SYCL port has no `cp.async` path to overlap a next-tile
   load with MMA, so the wider single slab (two 32-wide sub-blocks per barrier pair) is the
   realizable form. Numerics: the kk MMA step order (16-wide) and the per-32 scale decode are
   unchanged, so accumulation order is preserved by construction. SLM for C64 rises from
   ~15 KiB to ~27 KiB per work-group. Against the `b28d3f708` archive this file is therefore
   the seventh file that differs from base (the five cherry-pick files, the root
   `CMakeLists.txt`, and this one; `UPSTREAM.md` is the other new XeMaya file). The file was
   byte-identical to the vendored base before this change (verified against the vendor
   commit's copy).
8. `engine/src/nemochonk/sycl/nc_engine_sycl.cpp` — P3 promote-arena hardening (2026-12-20,
   XeMaya-only, no upstream commit; same file as item 3, so the differing-file count stays
   at seven): with `--promote > 0` at partial VRAM residency, `skip_host_for_vram` is false
   and every non-peer expert of every MoE layer is duplicated into that layer's anonymous
   host arena (~46 GiB total for Nano-95B) -- more RAM than spill hosts have, which aborted
   loads on the 45 GiB desktop2 (D1 evidence; `--promote 0` loads there in ~135 s). Both
   placed loaders (safetensors `load_moe_experts_placed` and GGUF
   `gguf_load_moe_experts_placed`) now, before arena sizing, project the total arena
   (this layer's would-be `cur_off` with `skip_host_for_vram == false`, times
   `num_moe_layers` + MTP when loaded) and compare it against 75% of MemAvailable
   (`nc_available_ram_bytes`, the one new sysinfo path; the engine had no RAM helper --
   its headroom conventions are VRAM-only -- and `_WIN32`/unknown reads treat as fits).
   On excess the load takes the exact `promote <= 0` branch (`skip_host_for_vram` +
   `pinned_mxfp4_no_host`) and logs one `[nc]` line with the GiB numbers; the decision
   is latched per load, never fires at 100% residency (all-fit gate), and placement is
   otherwise unchanged. Arena allocation is also wrapped in `try/catch (std::bad_alloc)`
   in both loaders: on failure the partial arena is freed, offsets are re-sized for the
   skip path, the fallback is logged with `what()`, and the load continues (clean error
   only if the skip-path arena itself fails, or in elastic mode where no skip path
   exists). Catalog `--promote 3` default is unchanged.
9. `CMakeLists.txt` (root, item 6's file again) + `engine/src/nemochonk/sycl/CMakeLists.txt`
   (eighth differing file; U3, 2026-12-21, XeMaya-only) -- compiler-portable build flags, no
   out-of-repo compiler wrapper needed any more. The root probes `-fp-model=precise` with
   `check_cxx_compiler_flag` at configure time: icpx accepts it (and rejects the clang
   spelling), intel/llvm clang++ does the opposite ("unknown argument '-fp-model=precise'").
   icpx keeps `-fp-model=precise` and `-qmkl=sequential` exactly as before (production flags
   unchanged, verified against the pre-change build.ninja); clang++ gets `-ffp-model=precise`
   and, in contrib mode, explicit MKL include/library linking (`find_path`/`find_library`
   over `MKLROOT`/`ONEAPI_ROOT`/`/opt/intel/oneapi` and the compiler's own tree: the
   `mkl_sycl_blas`/`mkl_sycl_lapack`/`mkl_core`/`mkl_intel_ilp64`/`mkl_sequential` set the old
   wrapper emulated; configure is FATAL if MKL is missing, never a silent wrong link).
   The same change makes `STRATA_SYCL_NO_ONEMKL` (declared as a root option here) real:
   instead of only dropping the `-qmkl` flags it selects the fallback TU of item 10 and
   defines `NC_SYCL_NO_ONEMKL=1` for the target.
10. `engine/src/nemochonk/sycl/cublas_compat_free.cpp` (new file, ninth differing file) +
    `engine/src/nemochonk/nc_mmproj.hpp` (tenth; U3, 2026-12-21, XeMaya-only) -- oneMKL-free
    fallback for free builds. The API surface actually called is small: `cublasGemmEx`
    (column-major, `CUBLAS_OP_T`/`OP_N`, BF16/FP16/F32 inputs, BF16/FP16/F32 outputs,
    `CUBLAS_COMPUTE_32F`, host float alpha/beta) from the linear kernels and the vision
    encoder, `cublasSgemmStridedBatched` (float, strided batches) from the GDP-WY prefill,
    and -- the second oneMKL dependency the first survey missed -- MKL's CPU `cblas_sgemm`
    in `nc_mmproj.hpp`'s CPU vision path (row-major, alpha 1 / beta 0). The new TU implements
    the first two with a tiled SYCL GEMM (16x16 tiles, 16-wide K slabs in local memory,
    float accumulation; unsupported dtype combinations return `CUBLAS_STATUS_NOT_SUPPORTED`),
    and `nc_mmproj.hpp` gains a plain ikj CPU SGEMM behind `NC_SYCL_NO_ONEMKL` (the `<mkl.h>`
    include is skipped in free mode). Summation order differs from oneMKL's blocked kernels
    in both fallbacks, so free-mode results are correct to float accumulation error but not
    bit-identical; the oneMKL path remains the production default. Against the `b28d3f708`
    archive this takes the differing-file count from seven to ten (the seven above plus
    `sycl/CMakeLists.txt`, `nc_mmproj.hpp`, and the new `cublas_compat_free.cpp`; `UPSTREAM.md`
    remains the other new XeMaya file).
11. `engine/src/nemochonk/nc_conv_cache.hpp` (new XeMaya file, LGPL-3.0-or-later) +
    `engine/src/nemochonk/nc_engine.hpp` + `engine/src/nemochonk/sycl/nc_engine_sycl.cpp` +
    `engine/src/nemochonk/nc_main.cpp` (eleventh differing upstream file; 2026-12-26, XeMaya-only) --
    host-RAM multi-conversation prefix cache. Previously `xemaya-nemochonk` held only a single
    active KV sequence in VRAM, so alternating sessions evicted each other on every turn
    (`reused=0`). `NcConvCache` in `nc_conv_cache.hpp` parks inactive conversations in host RAM
    (all trunk DSA K/V/indexer caches + optional MTP DSA K/V/indexer cache + live GDP recurrent
    state + `saved_last_h` + valid intra-conversation checkpoints `< live.pos` + optional
    `NcEmbedSpan` image provenance) before `reset_state()` or a conversation switch, and restores
    the longest matching parked live state or checkpoint (extracting the target before parking the
    outgoing GPU state so a tight budget never evicts the entry being restored). Budget is
    auto-sized from post-load `MemAvailable` (`min((avail - 8 GiB) / 4, 16 GiB)`, 0 when
    `avail <= 8 GiB`, configurable via `--conv-cache-gb F|auto|off` and `--conv-cache-slots N`,
    default 8), with a 4 GiB live-RAM safety floor and `std::bad_alloc` guard. Host unit tests
    live in `tests/core/nemochonk_conv_cache_test.cpp`.

## Build result (2026-12-19, this host, oneAPI 2026.2)

`tools/xemaya/build_nemochonk.sh` with its default AOT targets
(`intel_gpu_bmg_g21,intel_gpu_bmg_g31`) builds cleanly and the copy it names `xemaya-nemochonk`
runs: `--version` prints `strata-nemochonk 0.1.84`, `--help` exits 0, and both work under
`env -i` (no setvars shell). The default AOT build defines `STRATA_XMX_SG16=1` (item 6 above;
`grep -c STRATA_XMX_SG16 build.ninja` > 0 and the XMX kernel symbols are in the binary).
Unlike Inkling, no IGC/ocloc failure was hit, so the AOT default
stands; the `spir64` argument form was not built in this story and is recorded as unverified
(it also leaves the grouped-XMX prefill off: without `STRATA_XMX_SG16`,
`nc_mxfp4_grouped_xmx` returns false and the engine falls back). No GPU run and no model load were
made; `--version`/`--help` are the whole check.

An early build attempt failed in the DPCT headers (`get_tangle_group` removed in oneAPI 2026.2)
and on the CUDA spelling of `dp4a.hpp`; both were missing pieces of the vendoring closure
(this folder's `dpct/` and the SYCL `dp4a.hpp` above), fixed by vendoring them. No upstream file
content was edited for the build.

The script bundles beside the binary (`lib/`, 546 MiB total) every direct `DT_NEEDED` library of
the oneAPI runtime that `ldd` resolves — the eleven `libmkl_*` components the `-qmkl=sequential`
link names (the loader requires each NEEDED entry present, used or not; the vision path's CPU
dispatch needs the sequential dispatch libraries among them) plus `libsycl.so.9` — and prepends
`$ORIGIN/lib` to the binary's RUNPATH, so it starts outside a setvars shell. Full release
packaging (which may not need the unused MKL components) is a later story's job.

U3 (2026-12-21, compile-only; production GPU still in use, no GPU touched): plain intel/llvm
clang++ (no wrapper, no setvars) now builds the vendored tree in both modes -- contrib AOT
(`intel_gpu_bmg_g21,intel_gpu_bmg_g31`) and spir64 exit 0 with `libmkl_sycl_blas` in `ldd`,
free (`-DSTRATA_SYCL_NO_ONEMKL=ON`) AOT and spir64 exit 0 with zero `libmkl` in `ldd`;
`--version` prints `strata-nemochonk 0.1.84` in all four (clang++ binaries run with the
toolchain `lib/` on `LD_LIBRARY_PATH`, since the contrib SYCL runtime is not on the default
loader path). The icpx production path (`build_nemochonk.sh` default AOT) still exits 0 with
unchanged `-fp-model=precise`/`-qmkl=sequential` flags. Warning counts under clang++ 23 are
unchanged from the wrapper builds (contrib AOT 4082 / spir64 2649 `warning:` lines, all
vendored-code deprecations for U4; free AOT 4064 / spir64 2637, the fallback TU itself
warning-free). GPU load/smoke of the free fallback remains unverified (later story).
