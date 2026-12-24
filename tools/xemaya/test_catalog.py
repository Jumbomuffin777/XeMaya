# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/xemaya/catalog.py on synthetic GGUF headers (no tensor data, no GPU):

  * a file whose routed experts the engine has no GPU kernel for is not `ready` (#3), and IQ1_S experts are runnable;
  * qwen4exp at Qwen 4's shape is listed as Qwen 4, never as Qwen3.8, and not offered to start;
  * the Engram table: found in its own shard, or chosen from an engram/ folder when that shard is absent (--ple), and
    a table of another slot, width or type refused with the reason.
  * nemochonk (its own standalone engine): ready with 2 shards, `--mtp-gguf` beside the model (and omitted
    without one), the engine binary beside `--engine`'s in its server config, and no plain-engine expert check.

    python3 -m unittest tools/xemaya/test_catalog.py -v
"""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catalog  # noqa: E402

TYPES = {"F32": 0, "F16": 1, "Q4_0": 2, "Q5_1": 7, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ2_XXS": 16,
         "IQ1_S": 19, "IQ4_NL": 20, "IQ4_XS": 23, "IQ1_M": 29, "BF16": 30, "MXFP4": 39}


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _val(v):
    if isinstance(v, bool):
        return struct.pack("<I", 7) + struct.pack("<?", v)
    if isinstance(v, int):
        return struct.pack("<I", 10) + struct.pack("<Q", v)
    if isinstance(v, float):
        return struct.pack("<I", 6) + struct.pack("<f", v)
    if isinstance(v, str):
        return struct.pack("<I", 8) + _str(v)
    if isinstance(v, list):
        return struct.pack("<I", 9) + struct.pack("<I", 10) + struct.pack("<Q", len(v)) + b"".join(
            struct.pack("<Q", x) for x in v)
    raise TypeError(v)


def write_gguf(path, meta, tensors):
    """A GGUF header: the metadata and the tensor directory, no data (the catalog reads headers only)."""
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta))
    for k, v in meta.items():
        out += _str(k) + _val(v)
    off = 0
    for name, dims, ty in tensors:
        out += _str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<I", TYPES[ty]) + struct.pack("<Q", off)
        off += 64
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(out)


def qwen4_meta(n_embd=2048, blocks=41, nextn=1, heads=16, **extra):
    m = {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B",
         "qwen4exp.block_count": blocks, "qwen4exp.nextn_predict_layers": nextn, "qwen4exp.embedding_length": n_embd,
         "qwen4exp.attention.head_count": heads, "qwen4exp.context_length": 1048576,
         "qwen4exp.embedding_length_per_layer_input": 128, "qwen4exp.ple.layers": [1],
         "qwen4exp.ple.head_vocab_sizes": [100, 200, 186], "tokenizer.ggml.pre": "qwen4"}
    m.update(extra)
    return m


def nemochonk_meta(**extra):
    m = {"general.architecture": "nemochonk", "general.name": "NemoChonk-Nano-95B-A7B-Preview",
         "nemochonk.block_count": 40, "nemochonk.embedding_length": 3072, "nemochonk.context_length": 1048576,
         "nemochonk.expert_count": 512, "tokenizer.ggml.pre": "tekken-num3"}
    m.update(extra)
    return m


def nemochonk_experts(layer):
    # UD-Q8_K_XL's routed experts: up/down MXFP4 at the 768 latent, 4096 wide, 512 experts, no gate tensor
    return [(f"blk.{layer}.ffn_up_exps.weight", [768, 4096, 512], "MXFP4"),
            (f"blk.{layer}.ffn_down_exps.weight", [4096, 768, 512], "MXFP4")]


def experts(layer, gate, up, down, n_embd=2048, n_ff=512, n_expert=256):
    return [(f"blk.{layer}.ffn_gate_exps.weight", [n_embd, n_ff, n_expert], gate),
            (f"blk.{layer}.ffn_up_exps.weight", [n_embd, n_ff, n_expert], up),
            (f"blk.{layer}.ffn_down_exps.weight", [n_ff, n_embd, n_expert], down)]


def split(no, count=2, total=4):
    return {"split.no": no, "split.count": count, "split.tensors.count": total}


class GpuExpertRule(unittest.TestCase):
    """The mirror of strata::kernels::native_expert_supported, on the pairs the engine's own CTest runs."""

    def t(self, name):
        return TYPES[name] if name in TYPES else {"q4_K": 12, "q5_1": 7, "q8_0": 8, "q5_K": 13, "q6_K": 14}[name]

    def test_engine_ctest_pairs_are_supported(self):
        for g, d, ne, nf in [("Q4_K", "Q5_1", 2560, 640), ("Q4_K", "Q8_0", 2560, 640), ("Q8_0", "Q8_0", 2560, 640),
                             ("Q6_K", "Q6_K", 2048, 512), ("BF16", "BF16", 2048, 512), ("IQ1_M", "IQ1_M", 5120, 2304),
                             ("IQ2_XXS", "IQ1_M", 5120, 2304)]:
            self.assertTrue(catalog.gpu_expert_supported(TYPES[g], TYPES[d], ne, nf), (g, d))

    def test_iq1_s_experts_are_supported(self):   # #3: DeepSeek-V4.1-Flash GSQ-RCO IQ1_M's layer 0
        self.assertTrue(catalog.gpu_expert_supported(TYPES["IQ1_S"], TYPES["IQ1_S"], 5120, 2304, TYPES["IQ1_S"]))
        self.assertTrue(catalog.gpu_expert_supported(TYPES["IQ1_S"], TYPES["IQ2_XXS"], 5120, 2304))

    def test_types_without_a_kernel_are_refused(self):
        self.assertFalse(catalog.gpu_expert_supported(TYPES["IQ4_NL"], TYPES["Q8_0"], 2048, 512))   # IQ4_NL gate/up
        self.assertFalse(catalog.gpu_expert_supported(TYPES["Q5_1"], TYPES["Q8_0"], 2048, 512))     # Q5_1 gate/up
        self.assertFalse(catalog.gpu_expert_supported(TYPES["Q4_K"], TYPES["MXFP4"], 2048, 512))    # MXFP4 down
        self.assertFalse(catalog.gpu_expert_supported(TYPES["BF16"], TYPES["Q8_0"], 2048, 512))     # BF16 one side
        self.assertFalse(catalog.gpu_expert_supported(TYPES["Q4_K"], TYPES["Q8_0"], 2000, 512))     # not 256-wide


class Describe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = self.root / "strata"
        self.engine.write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def describe(self, first):
        return catalog.describe(Path(first), None, str(self.engine))

    def test_unsupported_expert_types_are_not_ready(self):
        f = self.root / "m" / "M-00001-of-00001.gguf"
        write_gguf(f, {"general.architecture": "deepseek41", "deepseek41.block_count": 2,
                       "deepseek41.embedding_length": 2048},
                   experts(0, "Q4_K", "Q4_K", "MXFP4") + experts(1, "Q5_1", "Q5_1", "Q8_0"))
        d = self.describe(f)
        self.assertFalse(d["ready"])
        msg = " ".join(d["missing"])
        self.assertIn("2 MoE layers", msg)
        self.assertIn("down MXFP4", msg)
        self.assertIn("gate Q5_1", msg)

    def test_iq1_s_experts_are_ready(self):
        f = self.root / "m" / "M-00001-of-00001.gguf"
        write_gguf(f, {"general.architecture": "deepseek41", "deepseek41.block_count": 1,
                       "deepseek41.embedding_length": 5120}, experts(0, "IQ1_S", "IQ1_S", "IQ1_S", 5120, 2304, 384))
        d = self.describe(f)
        self.assertTrue(d["ready"], d["missing"])

    def nemochonk_layout(self, with_mtp=True, second_shard=True, with_mmproj=False):
        """The real host layout: UD-Q8_K_XL shards in a quant folder, the mtp-*.gguf head and the
        mmproj-BF16.gguf vision projector in its parent."""
        repo = self.root / "NemoChonk-Nano-95B-A7B-Preview-GGUF"
        root = repo / "UD-Q8_K_XL"
        stem = "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL"
        first = root / f"{stem}-00001-of-00002.gguf"
        write_gguf(first, {**nemochonk_meta(), **split(0)}, nemochonk_experts(3) + nemochonk_experts(4))
        if second_shard:
            write_gguf(root / f"{stem}-00002-of-00002.gguf", split(1), [("token_embd.weight", [3072, 262144], "BF16")])
        mtp = repo / "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
        if with_mtp:
            write_gguf(mtp, {}, [])
        if with_mmproj:
            write_gguf(repo / "mmproj-BF16.gguf", {}, [])
        return first, mtp, repo

    def nemochonk_engine(self):
        exe = self.root / "xemaya-nemochonk"   # beside the dummy --engine (self.engine) in self.root
        exe.write_bytes(b"")
        return exe

    def test_nemochonk_is_ready_with_the_mtp_head_beside_it(self):
        first, mtp, _ = self.nemochonk_layout()
        exe = self.nemochonk_engine()
        configs = self.root / "configs"
        tok = configs / "xemaya-nemochonk-nano-95b-a7b-preview-ud-q8-k-xl" / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "tokenizer.json").write_text("{}")
        d = catalog.describe(first, configs, str(self.engine))
        self.assertTrue(d["ready"], d["missing"])
        self.assertEqual(d["id"], "xemaya-nemochonk-nano-95b-a7b-preview-ud-q8-k-xl")
        self.assertEqual(d["architecture"], "nemochonk")
        self.assertEqual(d["family"], "nemochonk-nano-95b")
        self.assertEqual(d["family_label"], "NemoChonk-Nano-95B")
        self.assertEqual(d["state"], "verified")   # N7/N8 GPU evidence vs the Strata bar (tg@3703 caveat in the note)
        self.assertEqual(d["files"], 2)
        self.assertEqual(d["context_trained"], 1048576)
        self.assertEqual(d["context_default"], 262144)
        self.assertEqual(d["capabilities"], {"tools": True, "reasoning": True, "vision": False,
                                             "streaming": True, "draft": False})
        self.assertNotIn("engram", d)               # no ple keys: the Engram check skips cleanly
        self.assertEqual(d["mtp"]["selected"], str(mtp))
        self.assertEqual(d["exe"], str(exe))
        args = d["engine_args"]
        self.assertEqual(args, ["--model", str(first), "--mtp-gguf", str(mtp), "--mtp-depth", "2",
                                "--gpus", "2", "--gpu-ids", "0,1", "--ctx", "262144", "--kv", "bf16",
                                "--lookup", "3", "--chunk", "2048", "--vram-reserve-gb", "0.15",
                                "--promote", "3", "--expert-profile", "off"])
        cfg = catalog.server_config(d, self.engine)
        self.assertEqual(cfg["exe"], str(exe))      # the standalone engine beside engine/strata, not strata itself
        self.assertEqual(cfg["arch"], "nemochonk")
        self.assertEqual(cfg["args"], args)
        # N9: generated configs carry the house log path (serve otherwise sends engine stderr to DEVNULL),
        # and nothing else changes: the key set is exactly the pre-fix keys plus "log"
        self.assertEqual(cfg["log"], str(configs / "xemaya-nemochonk-nano-95b-a7b-preview-ud-q8-k-xl.engine.log"))
        self.assertEqual(set(cfg), {"exe", "args", "cwd", "tokenizer", "model_name", "arch", "hybrid_file", "log"})

    def test_nemochonk_mmproj_beside_it_adds_the_arg_and_vision(self):
        first, mtp, repo = self.nemochonk_layout(with_mmproj=True)
        proj = repo / "mmproj-BF16.gguf"               # the parent folder, as on this host
        self.nemochonk_engine()
        d = self.describe(first)
        self.assertTrue(d["ready"], d["missing"])
        self.assertEqual(d["mmproj"]["selected"], str(proj))
        self.assertTrue(d["capabilities"]["vision"])
        self.assertEqual(d["engine_args"], ["--model", str(first), "--mtp-gguf", str(mtp), "--mtp-depth", "2",
                                            "--mmproj", str(proj),
                                            "--gpus", "2", "--gpu-ids", "0,1", "--ctx", "262144", "--kv", "bf16",
                                            "--lookup", "3", "--chunk", "2048", "--vram-reserve-gb", "0.15",
                                            "--promote", "3", "--expert-profile", "off"])

    def test_nemochonk_without_an_mmproj_file_has_no_vision_or_arg(self):
        first, _, _ = self.nemochonk_layout()          # no mmproj anywhere
        self.nemochonk_engine()
        d = self.describe(first)
        self.assertTrue(d["ready"], d["missing"])      # text still runs
        self.assertIsNone(d["mmproj"]["selected"])
        self.assertEqual(d["mmproj"]["candidates"], [])
        self.assertFalse(d["capabilities"]["vision"])
        self.assertNotIn("--mmproj", d["engine_args"])

    def test_nemochonk_mmproj_in_the_same_folder_is_found(self):
        first, _, _ = self.nemochonk_layout()
        self.nemochonk_engine()
        proj = first.parent / "mmproj-BF16.gguf"       # beside the shards, not in the parent
        write_gguf(proj, {}, [])
        d = self.describe(first)
        self.assertEqual(d["mmproj"]["selected"], str(proj))
        self.assertTrue(d["capabilities"]["vision"])
        self.assertEqual(d["engine_args"][2:4], ["--mtp-gguf", d["mtp"]["selected"]])
        i = d["engine_args"].index("--mmproj")
        self.assertEqual(d["engine_args"][i:i + 2], ["--mmproj", str(proj)])

    def test_nemochonk_without_an_mtp_file_runs_without_mtp_args(self):
        first, _, _ = self.nemochonk_layout(with_mtp=False)
        self.nemochonk_engine()
        d = self.describe(first)
        self.assertTrue(d["ready"], d["missing"])
        self.assertIsNone(d["mtp"]["selected"])
        self.assertEqual(d["engine_args"], ["--model", str(first), "--gpus", "2", "--gpu-ids", "0,1",
                                            "--ctx", "262144", "--kv", "bf16", "--lookup", "3",
                                            "--chunk", "2048", "--vram-reserve-gb", "0.15", "--promote", "3",
                                            "--expert-profile", "off"])

    def test_nemochonk_mtp_head_in_the_same_folder_is_found(self):
        first, mtp, _ = self.nemochonk_layout(with_mtp=False)
        self.nemochonk_engine()
        write_gguf(first.parent / mtp.name, {}, [])   # beside the shards, not in the parent
        d = self.describe(first)
        self.assertEqual(d["mtp"]["selected"], str(first.parent / mtp.name))
        self.assertEqual(d["engine_args"][2:4], ["--mtp-gguf", str(first.parent / mtp.name)])

    def test_nemochonk_missing_a_shard_is_not_ready(self):
        first, _, _ = self.nemochonk_layout(second_shard=False)
        self.nemochonk_engine()
        d = self.describe(first)
        self.assertFalse(d["ready"])
        self.assertTrue(any("1 of 2 model files" in m for m in d["missing"]), d["missing"])

    def test_nemochonk_without_its_engine_is_not_ready(self):
        first, _, _ = self.nemochonk_layout()         # no xemaya-nemochonk beside the dummy strata
        d = self.describe(first)
        self.assertFalse(d["ready"])
        self.assertTrue(any(m == "the engine binary" for m in d["missing"]), d["missing"])

    def test_first_shards_skips_auxiliary_files(self):
        first, mtp, repo = self.nemochonk_layout()
        write_gguf(repo / "mmproj-BF16.gguf", {}, [])
        self.assertEqual(list(catalog.first_shards([self.root])),
                         [first])                     # neither the mtp head nor mmproj is a model

    def test_qwen38_shape_is_qwen38(self):
        f = self.root / "q38" / "Q-00001-of-00001.gguf"
        write_gguf(f, qwen4_meta(n_embd=2560, blocks=48, nextn=0, heads=24), experts(0, "Q4_K", "Q4_K", "Q5_1", 2560, 640))
        d = self.describe(f)
        self.assertEqual(d["family"], "qwen3.8")

    def test_qwen4_is_its_own_family_and_not_offered(self):
        f = self.root / "UD-Q8_K_XL" / "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
        write_gguf(f, {**qwen4_meta(), **split(0)}, experts(0, "Q8_0", "Q8_0", "Q8_0"))
        write_gguf(f.with_name("Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf"), split(1),
                   [("per_layer_token_embd.weight", [128, 512], "Q8_0")])
        d = self.describe(f)
        self.assertEqual(d["family"], "qwen4")
        self.assertFalse(d["ready"])
        self.assertTrue(any("2048 x 40 layers" in m for m in d["missing"]), d["missing"])
        self.assertEqual(d["engram"]["shard"], 2)
        self.assertTrue(d["engram"]["own"])
        self.assertEqual(d["engram"]["type"], "Q8_0")

    def test_inkling_is_listed_and_not_offered(self):
        for arch in ("inkling2", "inkling2_loop"):
            with self.subTest(arch=arch):
                f = self.root / arch / "Inkling-Mini-Q8_0.gguf"
                write_gguf(f, {"general.architecture": arch}, [("token_embd.weight", [256, 512], "Q8_0")])
                d = self.describe(f)
                self.assertEqual(d["family"], "inkling")
                self.assertFalse(d["ready"])
                self.assertTrue(any("strata-inkling" in m for m in d["missing"]), d["missing"])

    def test_engram_from_the_engram_folder_when_the_table_shard_is_absent(self):
        repo = self.root / "Qwen4-35B-A3B-GGUF"
        f = repo / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        write_gguf(f, {**qwen4_meta(), **split(0)}, experts(0, "Q4_K", "Q4_K", "Q5_K"))
        # the quant's own table file (shard 2) is not downloaded; three tables are in engram/
        write_gguf(repo / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", split(1),
                   [("per_layer_token_embd.weight", [128, 512], "IQ4_NL")])
        write_gguf(repo / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file", split(1),
                   [("per_layer_token_embd.weight", [128, 512], "Q8_0")])
        write_gguf(repo / "engram" / "Qwen4-35B-A3B-engram-wrong-slot.gguf_file", split(0),
                   [("per_layer_token_embd.weight", [128, 512], "Q8_0")])
        write_gguf(repo / "engram" / "Qwen4-35B-A3B-engram-wide.gguf_file", split(1),
                   [("per_layer_token_embd.weight", [256, 512], "Q8_0")])
        write_gguf(repo / "engram" / "Qwen4-35B-A3B-engram-Q6_K.gguf_file", split(1),
                   [("per_layer_token_embd.weight", [128, 512], "Q6_K")])
        d = self.describe(f)
        e = d["engram"]
        self.assertFalse(e["own"])
        self.assertEqual(e["type"], "Q8_0")                 # the preferred one of the compatible tables
        self.assertEqual(d["engine_args"][-2:], ["--ple", e["selected"]])
        self.assertFalse(any("model files" in m for m in d["missing"]), d["missing"])
        why = {Path(t["path"]).name: t.get("reason", "") for t in e["tables"]}
        self.assertIn("shard 1 of 2", why["Qwen4-35B-A3B-engram-wrong-slot.gguf_file"])
        self.assertIn("256 values", why["Qwen4-35B-A3B-engram-wide.gguf_file"])
        self.assertIn("Q6_K", why["Qwen4-35B-A3B-engram-Q6_K.gguf_file"])
        self.assertEqual(why["Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"], "")

    def test_engram_preference_from_the_environment(self):
        repo = self.root / "R"
        f = repo / "Q" / "Qwen4-35B-A3B-Q-00001-of-00002.gguf"
        write_gguf(f, {**qwen4_meta(), **split(0)}, experts(0, "Q4_K", "Q4_K", "Q5_K"))
        for ty in ("IQ4_NL", "Q8_0"):
            write_gguf(repo / "engram" / f"Qwen4-35B-A3B-engram-{ty}.gguf_file", split(1),
                       [("per_layer_token_embd.weight", [128, 512], ty)])
        os.environ["XEMAYA_ENGRAM_TYPES"] = "IQ4_NL"
        try:
            self.assertEqual(self.describe(f)["engram"]["type"], "IQ4_NL")
        finally:
            del os.environ["XEMAYA_ENGRAM_TYPES"]

    def test_missing_table_and_no_alternative_is_not_ready(self):
        f = self.root / "Z" / "Qwen4-35B-A3B-Z-00001-of-00002.gguf"
        write_gguf(f, {**qwen4_meta(), **split(0)}, experts(0, "Q4_K", "Q4_K", "Q5_K"))
        d = self.describe(f)
        self.assertIsNone(d["engram"]["selected"])
        self.assertTrue(any("1 of 2 model files" in m for m in d["missing"]), d["missing"])


if __name__ == "__main__":
    unittest.main()
