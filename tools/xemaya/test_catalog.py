# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/xemaya/catalog.py on synthetic GGUF headers (no tensor data, no GPU):

  * a file whose routed experts the engine has no GPU kernel for is not `ready` (#3), and IQ1_S experts are runnable;
  * qwen4exp at Qwen 4's shape is listed as Qwen 4, never as Qwen3.8, and not offered to start;
  * the Engram table: found in its own shard, or chosen from an engram/ folder when that shard is absent (--ple), and
    a table of another slot, width or type refused with the reason.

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
