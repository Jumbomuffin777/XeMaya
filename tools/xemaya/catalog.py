#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The models XeMaya can run, found on this machine, as JSON for a front-end (Frontier UI's XeMaya backend).

    catalog.py [--root DIR ...] [--configs DIR] [--engine EXE] [--write] [--tokenizers] [--pretty]

Walks the roots (default: $XEMAYA_MODEL_ROOTS, a colon-separated list) for GGUF files (a split model's first shard),
reads each header and keeps the architectures XeMaya's engines run (`general.architecture`): glm5-next, deepseek41
and qwen4exp in the plain engine (and minimax-m3, held back from the releases, where XEMAYA_UNRELEASED=1 is set),
plus nemochonk, which a family's own standalone engine (`exe`, below) runs.  Nothing is loaded and no GPU is opened.

Per model: its id, name, family, quantization, files and bytes, the context it was trained for, what the engine and
the server do with it (tools, reasoning, vision, drafting), how far it is checked (`state`: "verified" against a
reference on the Arc cards, or "experimental", with the reason in `note`), and the launch of serve/server.py for it:
the engine's arguments and the server's config file.

--units DIR (with --write) also writes a systemd user unit for each ready model, `xemaya-<family>[-n].service`, which
takes the host's GPU lease (--lease) and runs serve/server.py under tools/xemaya/safety_guard.sh on its own port
(--port-base upwards, in the catalog's order), the GPUs --gpus names; the catalog then gives each model its `unit`,
`port` and `upstream` (--listen-host).  These are the facts Frontier UI's router reads: it starts and stops models
only through their units.  Machine facts (paths, the address, the GPUs) come from the arguments, never from here.

--configs DIR is where the server configs live (default: $XEMAYA_SERVE_CONFIGS): DIR/<id>.json and the model's
tokenizer folder DIR/<id>/tokenizer.  --write writes the configs; --tokenizers also extracts each tokenizer from its
GGUF (tools/strata_tokenizer.py; seconds a model).  A model without its tokenizer folder is listed with
`"ready": false` and what is missing in `"missing"`, so a front-end shows it without offering to start it.
"""
import argparse
import json
import os
import pathlib
import re
import sys
from struct import error as struct_error

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from gguf_inspect import GGML_TYPES, Reader, Source, inspect

# general.architecture -> what XeMaya does with it.  `state` and `note` are the record of xemaya/STATUS.md: a family
# is "verified" once the engine agreed with a reference on the Arc cards.
FAMILIES = {
    "glm5-next": {
        "family": "glm-5.3", "label": "GLM-5.3", "state": "verified", "tools": True, "reasoning": True,
        "vision": False, "draft": True,
        "note": "Checked against llama.cpp on three Arc cards (126 of 128 forced tokens); agent sessions with tool "
                "calls ran through the server.",
        "args": ["--layer-split", "auto"]},
    "deepseek41": {
        "family": "deepseek-v4.1", "label": "DeepSeek-V4.1", "state": "verified", "tools": False, "reasoning": False,
        "vision": False, "draft": False,
        "note": "Checked against llama.cpp on three Arc cards (16 of 16 on both references). The server reads the "
                "model's DSML tool calls, checked without a model only; thinking is not qualified.",
        "args": ["--layer-split", "auto", "--spec", "0"]},
    "qwen4exp": {
        "family": "qwen3.8", "label": "Qwen3.8", "state": "verified", "tools": True, "reasoning": True,
        "vision": False, "draft": True,
        "note": "Benchmarked against Strata on B70 + B65 (equal decode, prefill 10-17% behind).",
        "args": []},
    "minimax-m3": {
        "family": "minimax-m3.1", "label": "MiniMax-M3.1", "state": "experimental", "tools": False,
        "reasoning": True, "vision": False, "draft": False,
        "note": "Experimental: correct on its chat template (32 of 32 forced tokens on three Arc cards) but slow "
                "(2-4 tok/s decode): 30% of its experts do not fit in VRAM. No tool calls, vision or drafting yet.",
        "args": ["--layer-split", "auto", "--mmap-experts", "--spec", "0"], "unreleased": True},
    # NemoChonk runs in its own standalone engine (third_party/main/strata-nemochonk, built as xemaya-nemochonk),
    # not the plain engine, so its entry declares how that engine is invoked: "exe" is the binary's file name
    # beside `--engine`'s (engine/xemaya-nemochonk beside engine/strata in a deploy), "model_arg"/"ctx" replace
    # the plain engine's --native/--max-context, and "mtp_glob" names the external MTP head file discovered
    # beside the model (mtp_candidates).  A family with its own "exe" also skips the plain engine's expert-kernel
    # check in describe(): the standalone engine's kernels are not that check's subject (NemoChonk's routed
    # experts are up/down MXFP4 at the 768 latent, with no gate tensor).  The server dialect (Mistral v15
    # template, [TOOL_CALLS], reasoning effort) is wired in serve/; "mmproj_glob" likewise names the Pixtral
    # vision projector discovered beside the model: found, its --mmproj arg joins the launch and the record
    # advertises vision; absent, neither (text still runs).  Serve sends images to the engine's own encoder
    # (serve/nemochonk.py, the --serve image= keys); the GPU proofs are the N7/N8 windows (see STATUS.md).
    "nemochonk": {
        "family": "nemochonk-nano-95b", "label": "NemoChonk-Nano-95B", "state": "verified", "tools": True,
        "reasoning": True, "vision": True, "draft": False,
        "note": "Checked on B65+B70 against the Strata SYCL bar (UD-Q8_K_XL + MTP depth 2): prefill and decode "
                "@512/@14855 beat the recorded bar 3/3 steady-state invocations; decode @3703 without lookup was "
                "within demonstrated noise (steady 1/3). Tuning (T1/T3): --lookup 3 adds decode (+19.4/+15.9/+7.0% "
                "steady @512/@3703/@14855 vs the same-window baseline, but the @3703 headline is inflated by a "
                "dipped baseline rep — true gain +1..+16%); --chunk 2048 --vram-reserve-gb 0.15 adds prefill "
                "+20/+18% @3703/@14855 (@512 tie is structural: one chunk either way); the KS64-on-C64 kernel adds "
                "+3.59% steady @4096 (rep1 -1.91%, mean +0.84% — a steady-only win) and +3.36% @14855 (robust), "
                "with a pp512 857.94 anomaly not credited. --promote 3 is inert at full 14848/14848 VRAM residency: "
                "it is not credited for any result and must not be flipped on this evidence. The server renders "
                "the Mistral v15 template with [TOOL_CALLS] and reasoning effort (checked with templates, fixtures "
                "and the mock engine) and sends image parts to the engine's own Pixtral encoder, GPU-checked in "
                "N7; limits and tuning detail in STATUS.md.",
        "exe": "xemaya-nemochonk", "model_arg": "--model", "ctx": 262144,
        "args": ["--gpus", "2", "--gpu-ids", "0,1", "--ctx", "262144", "--kv", "bf16", "--lookup", "3",
                 "--chunk", "2048", "--vram-reserve-gb", "0.15", "--promote", "3",
                 "--expert-profile", "off"],
        "mtp_glob": "mtp-*.gguf", "mtp_arg": "--mtp-gguf", "mtp_args": ["--mtp-depth", "2"],
        "mmproj_glob": "mmproj-*.gguf", "mmproj_arg": "--mmproj"},
}
# Inkling (inkling2, and inkling2_loop for its looped-core layout): upstream Strata runs it in a separate engine
# (engine/src/inkling2, `strata-inkling`, with a SYCL backend for Arc); XeMaya builds it (tools/xemaya/build_inkling.sh)
# but its server does not start it yet, so the files stay unsupported here
# (xemaya/INKLING.md), so its files are listed with the reason and not offered to start.
INKLING = {
    "family": "inkling", "label": "Inkling", "state": "unsupported", "tools": True, "reasoning": True,
    "vision": True, "draft": False,
    "note": "Recognised; XeMaya builds upstream Strata's Inkling engine (xemaya-inkling) but its server does not start it yet.",
    "args": [],
    "requires": "the server starting xemaya-inkling (upstream Strata's strata-inkling, built by tools/xemaya/build_inkling.sh; xemaya/INKLING.md)"}
FAMILIES["inkling2"] = INKLING
FAMILIES["inkling2_loop"] = INKLING
# qwen4exp is two models' architecture: Qwen3.8-Flash-Next (the shape the engine's qwen4exp path is built for:
# core/layout.hpp's ModelGeometry, 2560 wide, 48 layers, 24 query heads) and Qwen 4 (Qwen4-35B-A3B: 2048 wide, 40
# layers, 16 heads, 256 experts, fused projections).  A qwen4exp file of any other shape is listed under this entry,
# never as Qwen3.8: the plain engine runs it (src/core/plain_qwen4.cpp), checked from the command line only
# (xemaya/QWEN4.md), so it is listed and not yet offered to start.
QWEN38_SHAPE = {"embedding_length": 2560, "trunk_layers": 48, "attention.head_count": 24}
QWEN4 = {
    "family": "qwen4", "label": "Qwen 4", "state": "unsupported", "tools": True, "reasoning": True,
    "vision": True, "draft": True,
    "note": "Runs in the plain engine with its MTP layer, checked against llama.cpp from the command line on one "
            "Arc card (UD-Q8_K_XL only); the server path is not checked yet, so it is listed and not offered to "
            "start.",
    "args": [],
    "requires": "a server check of the plain engine's Qwen 4 path (qwen4exp at {shape}; xemaya/QWEN4.md)"}
# The Engram (per-layer n-gram) table: one tensor, in a shard of its own in the two-shard layout (unsloth's Qwen 4,
# ISTA-DASLab's DeepSeek-V4.1).  Read by row from the file mapping, never put in VRAM.  Its row is 128 values (Qwen 4)
# or the Engram head width (DeepSeek-V4.1), so only types with blocks of 32 or fewer values can store it: the
# K-quants (256) cannot (unsloth's engram README), and the engine reads it through ggml's host dequantizers.
ENGRAM_TENSOR = "per_layer_token_embd.weight"
ENGRAM_TYPES = {"F32": 1, "F16": 1, "BF16": 1, "Q8_0": 32, "Q5_0": 32, "Q5_1": 32, "Q4_0": 32, "Q4_1": 32,
                "IQ4_NL": 32}
# The table chosen when the model's own is absent (XEMAYA_ENGRAM_TYPES overrides, most preferred first): Q8_0 is
# within 0.5% of BF16 at half its size and is the one table two instances of different quants can share.
ENGRAM_PREFERENCE = ["Q8_0", "Q5_1", "IQ4_NL", "BF16"]
# A family marked "unreleased" is in the source and not in a release: it is listed only where XEMAYA_UNRELEASED=1
# is set (development).  MiniMax-M3.1 is held back from 0.1.0-alpha.1: slow, and one run ended in a GPU engine reset.
if os.environ.get("XEMAYA_UNRELEASED") != "1":
    FAMILIES = {k: v for k, v in FAMILIES.items() if not v.get("unreleased")}
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def header(path):
    """The metadata of a GGUF file (no tensor table)."""
    r = Reader(Source(str(path)))
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    _version, _n_t, n_kv = r.u("I"), r.u("Q"), r.u("Q")
    meta = {}
    for _ in range(n_kv):
        k = r.string()
        meta[k] = r.value(r.u("I"))
    return meta


def first_shards(roots):
    for root in roots:
        root = pathlib.Path(root)
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.gguf")):
            m = SHARD.search(p.name)
            if m and m.group(1) != "00001":
                continue
            if p.name.startswith(("mmproj", "mtp-")):   # auxiliary files (vision projector, MTP head): not models
                continue
            yield p


def shards_of(first):
    m = SHARD.search(first.name)
    if not m:
        return [first]
    n = int(m.group(2))
    return [first.with_name(SHARD.sub(f"-{i:05d}-of-{m.group(2)}.gguf", first.name)) for i in range(1, n + 1)]


def slug(text):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9.]+", "-", text.lower())).strip("-")


TYPE_IDS = {v: k for k, v in GGML_TYPES.items()}


def type_id(name):
    """A ggml type id from gguf_inspect's name for it ("IQ1_S", or "type<N>" for one it does not name)."""
    if name in TYPE_IDS:
        return TYPE_IDS[name]
    return int(name[4:]) if name.startswith("type") and name[4:].isdigit() else -1


# The engine's GPU expert kernels, as strata::kernels::native_expert_supported (src/kernels/xe/iq_kernels.cpp) answers
# it: the engine refuses a layer it has no kernel for at load ("no expert kernel for MoE layer N's types"), so the
# catalog does not call such a file ready (#3).  Keep the two in step; test_catalog.py pins the cases.
_IN_IQ_GEMM = {16, 17, 18, 19, 20, 21, 22, 23, 29, 42} | set(range(144, 150))
_GU_OTHER = {12, 13, 14, 8, 6, 2, 3, 10, 11}
_DOWN = {20, 23, 42, 6, 7, 8, 2, 3, 14, 10, 11, 12, 13, 16, 17, 18, 21, 22, 29, 19} | set(range(144, 150))


def _qk(t):
    return 32 if t in (20, 6, 7, 8, 2, 3) else 64 if t == 42 else 128 if 144 <= t <= 149 else 256


def gpu_expert_supported(gu, d, n_embd, n_ff, up=-1):
    if up >= 0 and up != gu:   # gate and up of different types: each as a gate/up type of its own
        return (up != 30 and gu != 30 and gpu_expert_supported(gu, d, n_embd, n_ff)
                and gpu_expert_supported(up, d, n_embd, n_ff))
    if gu == 30 or d == 30:    # BF16: both sides
        return gu == 30 and d == 30 and n_embd > 0 and n_ff > 0 and n_embd % 32 == 0 and n_ff % 32 == 0
    gu_ok = gu != 20 if gu in _IN_IQ_GEMM else gu in _GU_OTHER
    return (gu_ok and d in _DOWN and n_embd > 0 and n_ff > 0 and n_embd % _qk(gu) == 0 and n_ff % _qk(d) == 0
            and n_embd % 256 == 0)


_EXPERTS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")


def expert_gaps(tensors):
    """The MoE layers whose expert types the engine has no GPU kernel for: [(layer, gate, up, down, n_embd, n_ff)]."""
    layers = {}
    for t in tensors:
        m = _EXPERTS.match(t["name"])
        if m:
            layers.setdefault(int(m.group(1)), {})[m.group(2)] = t
    gaps = []
    for layer in sorted(layers):
        p = layers[layer]
        gate, up, down = p.get("gate") or p.get("gate_up"), p.get("up") or p.get("gate_up"), p.get("down")
        if gate is None or up is None or down is None:
            gaps.append((layer, "missing", "missing", "missing", 0, 0))
            continue
        n_embd = int(gate["dims"][0])
        n_ff = int(gate["dims"][1]) // (2 if "gate" not in p else 1)
        if not gpu_expert_supported(type_id(gate["type"]), type_id(down["type"]), n_embd, n_ff, type_id(up["type"])):
            gaps.append((layer, gate["type"], up["type"], down["type"], n_embd, n_ff))
    return gaps


def describe_gaps(gaps):
    by = {}
    for layer, g, u, d, ne, nf in gaps:
        by.setdefault((g, u, d, ne, nf), []).append(layer)
    parts = []
    for (g, u, d, ne, nf), layers in by.items():
        where = f"blk.{layers[0]}" + (f" and {len(layers) - 1} more" if len(layers) > 1 else "")
        parts.append(f"{where}: gate {g}, up {u}, down {d} at {ne} x {nf}")
    return f"GPU expert kernels for {len(gaps)} MoE layers' types (" + "; ".join(parts) + ")"


def qwen4exp_shape(meta):
    arch = "qwen4exp"
    trunk = int(meta.get(f"{arch}.block_count") or 0) - int(meta.get(f"{arch}.nextn_predict_layers") or 0)
    return {"embedding_length": int(meta.get(f"{arch}.embedding_length") or 0), "trunk_layers": trunk,
            "attention.head_count": int(meta.get(f"{arch}.attention.head_count") or 0)}


def family_of(arch, meta):
    """The catalog entry of a file: qwen4exp by its shape (Qwen3.8-Flash-Next's, else Qwen 4's entry), the rest by
    architecture."""
    if arch == "qwen4exp" and arch in FAMILIES and qwen4exp_shape(meta) != QWEN38_SHAPE:
        s = qwen4exp_shape(meta)
        fam = dict(QWEN4)
        fam["requires"] = QWEN4["requires"].format(shape=f"{s['embedding_length']} x {s['trunk_layers']} layers")
        return fam
    return FAMILIES.get(arch)


def split_keys(meta):
    return (int(meta.get("split.no") or 0), int(meta.get("split.count") or 0), int(meta.get("split.tensors.count") or 0))


def engram_rows(meta, arch):
    """The table's rows the model's own keys give (the sum of its heads' vocabularies), or 0 when they do not."""
    sizes = meta.get(f"{arch}.ple.head_vocab_sizes")
    return int(sum(sizes)) if isinstance(sizes, list) and sizes else 0


def engram_width(meta, arch):
    return int(meta.get(f"{arch}.embedding_length_per_layer_input") or 0)


def engram_check(table, meta, arch, n_shards, slot):
    """Why `table` (a header from inspect) cannot be this model's Engram shard `slot` (0-based), or "" when it can: the
    single tensor of the right name, width and rows, a type that can store it, and the split keys of that slot (as
    llama.cpp checks a --ple file)."""
    ts = table["tensors"]
    if len(ts) != 1 or ts[0]["name"] != ENGRAM_TENSOR:
        return f"not an Engram table (holds {len(ts)} tensors)"
    t = ts[0]
    if t["type"] not in ENGRAM_TYPES:
        return f"its type {t['type']} cannot store the table or has no host dequantizer"
    width, rows = engram_width(meta, arch), engram_rows(meta, arch)
    if width and int(t["dims"][0]) != width:
        return f"rows of {t['dims'][0]} values, the model reads {width}"
    # the heads' vocabularies end to end, padded (Qwen 4's to a multiple of 512: 160,003,086 -> 160,003,584 rows)
    if rows and not rows <= int(t["dims"][1]) < rows + 4096:
        return f"{t['dims'][1]} rows, the model's n-gram heads need {rows}"
    no, count, total = split_keys(table["meta"])
    want_total = int(meta.get("split.tensors.count") or 0)
    if count != n_shards or no != slot or (want_total and total != want_total):
        return (f"declares itself shard {no + 1} of {count} ({total} tensors), the model's table is shard "
                f"{slot + 1} of {n_shards} ({want_total} tensors)")
    return ""


def engram_candidates(first):
    """Files that may hold an Engram table for the model of `first`: beside it or its folder, or in an `engram/` folder
    there (unsloth's layout: <repo>/<quant>/ and <repo>/engram/*.gguf_file; ISTA-DASLab's: <repo>/*Engram*.gguf)."""
    seen, out = set(), []
    for d in (first.parent, first.parent / "engram", first.parent.parent, first.parent.parent / "engram"):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            name = p.name.lower()
            if p.is_file() and ("engram" in name or "ngram" in name) and (name.endswith(".gguf") or
                                                                          name.endswith(".gguf_file")):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    out.append(p)
    return out


def mtp_candidates(first, pattern):
    """Files beside the model of `first` matching `pattern` (a family's "mtp_glob", e.g. mtp-*.gguf, or its
    "mmproj_glob", e.g. mmproj-*.gguf): in the model's own folder or the folder above it (unsloth's layout:
    <repo>/<quant>/ shards and <repo>/mtp-*.gguf / <repo>/mmproj-*.gguf in the parent).  The model file itself
    is never its own sibling file."""
    seen, out = set(), []
    for d in (first.parent, first.parent.parent):
        if not d.is_dir():
            continue
        for p in sorted(d.glob(pattern)):
            rp = p.resolve()
            if p.is_file() and rp != first.resolve() and rp not in seen:
                seen.add(rp)
                out.append(p)
    return out


def engine_exe(family, engine):
    """The binary a family's server config runs: its own "exe" (a file name beside `--engine`'s binary, so
    engine/xemaya-nemochonk beside engine/strata in a deploy), or `--engine` itself for the plain engine."""
    if engine is None:
        return None
    return str(pathlib.Path(engine).parent / family["exe"]) if family.get("exe") else str(engine)


def engram_preference():
    env = os.environ.get("XEMAYA_ENGRAM_TYPES", "")
    return [t.strip().upper() for t in env.split(",") if t.strip()] or ENGRAM_PREFERENCE


def mem_available():
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def describe(first, configs, engine):
    try:
        meta = header(first)
    except (OSError, ValueError, KeyError, IndexError) as e:
        return {"path": str(first), "error": f"unreadable header: {e}"}
    arch = meta.get("general.architecture")
    fam = family_of(arch, meta)
    if fam is None:
        return None
    files = shards_of(first)
    tables = []
    for f in files:
        try:
            tables.append(inspect(str(f)) if f.is_file() else None)
        except (OSError, ValueError, KeyError, IndexError, struct_error) as e:
            return {"path": str(f), "error": f"unreadable header: {e}"}
    # the Engram table: in which shard, which file, and the tables that can stand in for it (--ple)
    engram = None
    has_ple = any(k.startswith((f"{arch}.ple.", f"{arch}.engram.")) for k in meta)
    slot = next((i for i, t in enumerate(tables) if t and any(x["name"] == ENGRAM_TENSOR for x in t["tensors"])), None)
    absent = [i for i, t in enumerate(tables) if t is None]
    if slot is None and has_ple and len(absent) == 1:
        slot = absent[0]   # the one shard missing is the table's: another file may stand in for it
    if has_ple and slot is not None:
        own = tables[slot]
        tabs = []
        for p in engram_candidates(first):
            try:
                h = inspect(str(p))
            except (OSError, ValueError, KeyError, IndexError, struct_error):
                continue
            if h["tensors"] and h["tensors"][0]["name"] == ENGRAM_TENSOR and len(h["tensors"]) == 1:
                why = engram_check(h, meta, arch, len(files), slot)
                tabs.append({"path": str(p), "type": h["tensors"][0]["type"], "bytes": p.stat().st_size,
                             "compatible": not why, **({"reason": why} if why else {})})
        engram = {"tensor": ENGRAM_TENSOR, "shard": slot + 1, "tables": tabs, "selected": None}
        if own is not None:
            t = next(x for x in own["tensors"] if x["name"] == ENGRAM_TENSOR)
            engram.update(selected=str(files[slot]), type=t["type"], bytes=files[slot].stat().st_size,
                          own=True, dims=[int(d) for d in t["dims"]])
        else:
            ok = [t for t in tabs if t["compatible"]]
            pref = engram_preference()
            ok.sort(key=lambda t: pref.index(t["type"]) if t["type"] in pref else len(pref))
            if ok:
                engram.update(selected=ok[0]["path"], type=ok[0]["type"], bytes=ok[0]["bytes"], own=False)
        if engram["selected"] is not None:
            # RAM-preferred: the table read through the page cache stays resident when the host has the room; the
            # engine maps it read-only and shared, so two instances of the same file hold one copy
            avail = mem_available()
            engram["placement"] = "ram" if avail and avail >= engram["bytes"] + (16 << 30) else "mmap"
    missing_files = [str(f) for i, f in enumerate(files) if not f.is_file()
                     and not (engram and engram["selected"] and engram.get("own") is False and i == slot)]
    stem = SHARD.sub("", first.name).removesuffix(".gguf")
    mid = "xemaya-" + slug(stem)
    name = meta.get("general.name") or stem
    quant = next((q for q in ("IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K_M", "Q5_K_M",
                              "Q6_K", "Q8_0") if q.lower() in stem.lower()), None)
    trained = int(meta.get(f"{arch}.context_length") or 0)
    # the context a start asks for by default: the K/V cache is VRAM the experts do not get (a family's own
    # engine keys its "ctx" in its args instead, and takes it as the default here too)
    default_ctx = fam.get("ctx") or min(trained or 32768, 32768)
    # the plain engine is told its model by --native/--max-context; a family's own engine declares its
    # "model_arg" (--model) and carries its context in its "args"
    args = [fam.get("model_arg", "--native"), str(first)]
    if not fam.get("model_arg"):
        args += ["--max-context", str(default_ctx)]
    # the external MTP head, when the family declares one and a file is beside the model: its file and the
    # family's "mtp_args" follow the model argument; without a file the args are omitted (base mode)
    mtp = None
    if fam.get("mtp_glob"):
        found = mtp_candidates(first, fam["mtp_glob"])
        mtp = {"selected": str(found[0]) if found else None, "candidates": [str(p) for p in found]}
        if found:
            args += [fam["mtp_arg"], str(found[0]), *fam.get("mtp_args", [])]
    # the vision projector, discovered the same way: a family's "mmproj_glob" names it (e.g. mmproj-*.gguf in
    # the model folder or the folder above it, unsloth's layout).  Found, its arg joins the launch after the
    # MTP head's and this record advertises vision; absent, no arg and no vision for this record (the model
    # still runs as text) - vision follows the file actually beside this model, not the family's word alone.
    mmproj = None
    vision = fam["vision"]
    if fam.get("mmproj_glob"):
        found = mtp_candidates(first, fam["mmproj_glob"])
        mmproj = {"selected": str(found[0]) if found else None, "candidates": [str(p) for p in found]}
        vision = bool(found)
        if found:
            args += [fam["mmproj_arg"], str(found[0])]
    args += fam["args"]
    if engram and engram["selected"] and engram.get("own") is False:
        args += ["--ple", engram["selected"]]
    exe = engine_exe(fam, engine)
    out = {
        "id": mid, "name": f"{name}" + (f" · {quant}" if quant and quant not in name else ""),
        "family": fam["family"], "family_label": fam["label"], "architecture": arch, "quantization": quant,
        "path": str(first), "files": len(files),
        "bytes": sum(f.stat().st_size for i, f in enumerate(files) if f.is_file()
                      and not (engram and engram.get("own") is False and i == engram["shard"] - 1))
        + (engram["bytes"] if engram and engram.get("own") is False and engram.get("bytes") else 0),
        "context_trained": trained, "context_default": default_ctx,
        # for a front-end that plans a hybrid segment: the blocks, and the floats a row has where they are cut
        "blocks": int(meta.get(f"{arch}.block_count") or 0), "embedding_length": int(meta.get(f"{arch}.embedding_length") or 0),
        "state": fam["state"], "note": fam["note"],
        "capabilities": {"tools": fam["tools"], "reasoning": fam["reasoning"], "vision": vision,
                         "streaming": True, "draft": fam["draft"]},
        "engine_args": args, "ready": True, "missing": [],
    }
    if engram is not None:
        out["engram"] = engram
        out["bytes_engram"] = engram.get("bytes") or 0
    if mtp is not None:
        out["mtp"] = mtp
    if mmproj is not None:
        out["mmproj"] = mmproj
    if fam.get("exe") and exe is not None:
        out["exe"] = exe
    if missing_files:
        out["ready"] = False
        out["missing"].append(f"{len(missing_files)} of {len(files)} model files")
    # a family with its own "exe" runs a standalone engine: the plain engine's expert-kernel mirror
    # (expert_gaps) does not describe its kernels, so it is not applied to it (see the FAMILIES comment)
    gaps = [] if fam.get("exe") else expert_gaps([t for tab in tables if tab for t in tab["tensors"]])
    if gaps:
        out["ready"] = False
        out["missing"].append(describe_gaps(gaps))
    if fam.get("requires"):
        out["ready"] = False
        out["missing"].append(fam["requires"])
    if configs is not None:
        tok = configs / mid / "tokenizer"
        out["config"] = str(configs / f"{mid}.json")
        out["hybrid_file"] = str(configs / f"{mid}.hybrid.json")   # serve/server.py's hybrid_plan: a front-end writes it
        out["tokenizer"] = str(tok)
        if not (tok / "tokenizer.json").is_file():
            out["ready"] = False
            out["missing"].append("the tokenizer folder (catalog.py --write --tokenizers)")
    if exe is None or not pathlib.Path(exe).is_file():
        out["ready"] = False
        out["missing"].append("the engine binary")
    return out


def server_config(model, engine):
    # the model's own engine binary when describe() resolved one (a family's "exe"), else the --engine given.
    # "log" is the house form <configs>/<id>.engine.log beside the config file: serve sends engine stderr there,
    # and without the key it goes to DEVNULL (serve/server.py StrataEngine), so every generated config carries it.
    return {"exe": model.get("exe") or str(engine), "args": model["engine_args"], "cwd": str(pathlib.Path(model["tokenizer"]).parent),
            "tokenizer": model["tokenizer"], "model_name": model["id"], "arch": model["architecture"],
            "hybrid_file": model["hybrid_file"],
            "log": str(pathlib.Path(model["config"]).parent / f"{model['id']}.engine.log")}

UNIT = """[Unit]
Description=XeMaya {name} (Frontier router model {mid})
After=network-online.target
[Service]
Type=simple
{env_file}ExecStart={lease} run --holder {holder} --memory-budget-gib {budget} --note "XeMaya {family}; exclusive GPU lease; never evicts the always-on model" -- {guard} --log {log} -- /bin/bash -c {cmd}
MemoryHigh={mem_high}G
MemoryMax={mem_max}G
KillMode=mixed
KillSignal=SIGINT
TimeoutStopSec=300
Restart=no
SuccessExitStatus=130 143
"""


def unit_names(models):
    """xemaya-<family>, with -2, -3 ... for a family's further files: stable while the set of models is."""
    seen, out = {}, []
    for m in models:
        base = "xemaya-" + slug(m["family"]).replace(".", "")
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
    return out


def write_units(models, a, configs):
    units = pathlib.Path(a.units)
    units.mkdir(parents=True, exist_ok=True)
    logs = pathlib.Path(a.log_dir) if a.log_dir else configs / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    server = HERE.parent.parent / "serve" / "server.py"
    for i, (m, name) in enumerate(zip(models, unit_names(models))):
        m["port"] = a.port_base + i
        m["upstream"] = f"http://{a.listen_host}:{m['port']}"
        if not m["ready"]:
            continue
        m["unit"] = f"{name}.service"
        run = (f"{a.setup + ' >/dev/null 2>&1; ' if a.setup else ''}"
               f"export ONEAPI_DEVICE_SELECTOR={a.gpus} ZES_ENABLE_SYSMAN=1 SYCL_CACHE_PERSISTENT=1"
               f"{' XEMAYA_SLOW_LINK_GPUS=1' if a.slow_link_gpus else ''}; "
               f"exec {a.python} {server} --engine strata --config {m['config']} --host {a.listen_host} "
               f"--port {m['port']}{'' if a.env_file else ' --no-api-key'}")
        text = UNIT.format(name=m["name"], mid=m["id"], lease=a.lease, holder=name, budget=a.memory_gib,
                           family=m["family_label"], guard=a.guard or (HERE / "safety_guard.sh"),
                           log=logs / f"{name}.guard.log", cmd="'" + run.replace("'", "'\\''") + "'",
                           mem_high=a.memory_gib + 6, mem_max=a.memory_gib + 12,
                           env_file=f"EnvironmentFile={a.env_file}\n" if a.env_file else "")
        (units / m["unit"]).write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", help="a folder to search (repeatable; default $XEMAYA_MODEL_ROOTS)")
    ap.add_argument("--configs", default=os.environ.get("XEMAYA_SERVE_CONFIGS"),
                    help="the folder of the server configs and tokenizers")
    ap.add_argument("--engine", default=os.environ.get("XEMAYA_ENGINE"), help="the engine binary (strata)")
    ap.add_argument("--write", action="store_true", help="write each ready model's server config")
    ap.add_argument("--tokenizers", action="store_true", help="with --write: extract missing tokenizers first")
    ap.add_argument("--units", help="with --write: write each ready model's systemd user unit into this folder")
    ap.add_argument("--port-base", type=int, default=18140, help="the first model's port (default 18140)")
    ap.add_argument("--listen-host", default="127.0.0.1", help="the address the servers listen on")
    ap.add_argument("--gpus", default="level_zero:0,1", help="ONEAPI_DEVICE_SELECTOR for the servers")
    ap.add_argument("--slow-link-gpus", action="store_true", help="let --layer-split auto use a slow-link GPU")
    ap.add_argument("--lease", default="gpulease.py", help="the GPU lease program (its `run` subcommand)")
    ap.add_argument("--guard", help="safety_guard.sh (default: the one beside this script)")
    ap.add_argument("--python", default=sys.executable, help="the Python that runs serve/server.py")
    ap.add_argument("--setup", default="", help="a shell command run before the server (the SYCL runtime's setvars)")
    ap.add_argument("--env-file", help="a systemd EnvironmentFile with STRATA_API_KEY (none: no API key)")
    ap.add_argument("--memory-gib", type=int, default=72, help="host memory a server may take (the lease budget)")
    ap.add_argument("--log-dir", help="the safety guard's logs (default: CONFIGS/logs)")
    ap.add_argument("--pretty", action="store_true")
    a = ap.parse_args()
    roots = a.root or [r for r in os.environ.get("XEMAYA_MODEL_ROOTS", "").split(":") if r]
    configs = pathlib.Path(a.configs) if a.configs else None
    models, skipped = [], []
    for first in first_shards(roots):
        d = describe(first, configs, a.engine)
        if d is None:
            continue
        (skipped if "error" in d else models).append(d)
    if a.write and configs is not None:
        configs.mkdir(parents=True, exist_ok=True)
        for m in models:
            tok = pathlib.Path(m["tokenizer"])
            if a.tokenizers and not (tok / "tokenizer.json").is_file():
                try:
                    import strata_tokenizer
                    tok.parent.mkdir(parents=True, exist_ok=True)
                    strata_tokenizer.extract(m["path"], str(tok.parent))   # it writes OUT/tokenizer
                    m["missing"] = [x for x in m["missing"] if "tokenizer" not in x]
                    m["ready"] = not m["missing"]
                except (ValueError, KeyError, OSError, ImportError) as e:   # a tokenizer it does not take: not ready
                    m["missing"] = [x for x in m["missing"] if "tokenizer" not in x] + [f"the tokenizer ({e})"]
                    m["ready"] = False
            if a.engine and (tok / "tokenizer.json").is_file():
                pathlib.Path(m["config"]).write_text(json.dumps(server_config(m, a.engine), indent=1) + "\n")
        if a.units:
            write_units(models, a, configs)
    doc = {"service": "xemaya", "catalog_version": 1, "roots": roots, "engine": a.engine,
           "families": sorted({v["family"] for v in FAMILIES.values()} | ({QWEN4["family"]} if "qwen4exp" in FAMILIES
                                                                                       else set())),
           "models": models, "unreadable": skipped}
    json.dump(doc, sys.stdout, indent=1 if a.pretty else None, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
