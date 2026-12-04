<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Engram tables in XeMaya

An Engram table (GGUF tensor `per_layer_token_embd.weight`) is the per-layer n-gram embedding that DeepSeek-V4.1
and Qwen 4 add to some layers' input. It is large and cold: DeepSeek-V4.1-Flash's is about 103 GiB at IQ4_NL,
and Qwen 4's is 11.5 to 41 GB depending on precision. Each token reads a few rows from it, each 64 to 512 bytes.
XeMaya reads it on the CPU from host memory and never copies it to VRAM.

## Layout: the table is a shard of its own

Both models publish the table as the last shard of a split GGUF. It holds that one tensor, and its `split.no`,
`split.count` and `split.tensors.count` match the model's other shards. A model's compute weights and its table
therefore load independently:

- The table can be stored once and shared by every quantization of the model. Qwen 4 publishes BF16, Q8_0, Q5_1 and
  IQ4_NL tables, and each quantization's own table file may be missing.
- **`--ple FILE`** (also `--shard FILE[,FILE...]`, the same option as llama.cpp #31185) fills a split model's slot
  from FILE. The slot comes from FILE's own `split.no`. The file named in the model's sequence is then neither
  required nor read. A table from another split (different `split.count` or `split.tensors.count`) is refused
  when loading, and so is a slot given twice.
- Without `--ple` the table is found where the model's shard sequence names it, as before.

The model catalog (`tools/xemaya/catalog.py`) finds tables next to the model, in an `engram/` folder beside it, or
one level up. It checks each table against the model: a single tensor of the right name, an accepted type
(F32, F16, BF16, Q8_0, Q5_0, Q5_1, Q4_0, Q4_1, IQ4_NL), the model's row width
(`embedding_length_per_layer_input`), at least as many rows as the model's head vocabularies sum to (tables are
padded), and matching split keys. If there are several, it picks one by `XEMAYA_ENGRAM_TYPES` (default
Q8_0, Q5_1, IQ4_NL, BF16) and adds `--ple` to the engine arguments when the model's own slot is empty. The table's
bytes are reported separately from the model's (`bytes_engram`).

## Placement: `--engram auto|ram|lock|mmap`

The table is read through the GGUF's read-only file mapping, so its pages live in the page cache.

| placement | what it does | when |
|---|---|---|
| `mmap` (or `ssd`) | demand paging from the drive with read-ahead off (`MADV_RANDOM`), so a row read faults one page, not a window. The kernel reclaims the pages under pressure. | the table is larger than the RAM can spare |
| `ram` | the same mapping, read into the page cache by a background thread from the start (`MADV_POPULATE_READ`, or one read per page on older kernels), so the first tokens don't wait on the drive. Still reclaimable. | the RAM holds it |
| `lock` | `ram`, then `mlock`, so the pages cannot be reclaimed. Needs `ulimit -l` at least the table's size; if refused, the table stays `ram`. | a dedicated host |
| `auto` (default) | `ram` when MemAvailable (or the cgroup limit, if lower) holds the table plus 16 GiB, otherwise `mmap` | |

At load the engine prints the table's type, size, shard and file, the placement chosen and why, and how much of it is
resident now (`mincore`).

The engine no longer drops the table's shard from the page cache at start. The other shards are still dropped on
Level Zero so their VRAM allocations find free RAM. The table never goes to VRAM, so dropping it only threw away
pages that another engine on the same table may be using.

## Two engines, one table

Every process that maps the same file shares one copy of its page cache. Two engines started with the same
`--ple` table hold it in RAM once, and `ram` placement in
the second instance finds the pages already resident. `free`/MemAvailable count the table once. Each process's
RSS includes the pages it has touched, so adding up RSS across processes overstates RAM use. Use `mincore`
residency (printed at load) or the page cache figure instead.

Note: this sharing needs both engines to map the same file. Two copies of the table, even identical ones, are
cached twice.

## Status

- Done: `--ple`/`--shard`, the split checks, the catalog's discovery, validation and choice, `--engram`
  placement with residency reporting, and the table kept out of the start-up cache drop. Tests:
  `gguf_split_test`, `engram_table_test`, `tools/xemaya/test_catalog.py`.
- Checked against a real file: DeepSeek-V4.1-Flash's IQ4_NL table attached with `--ple` (slot 6 of 6), a
  duplicate slot refused. The catalog was checked against Qwen 4's published table header (Q8_0).
- Not done: Qwen 4 inference (see [QWEN4.md](QWEN4.md)). The Qwen3.8-Flash-Next path keeps its own PLE handling.
  `--engram` applies to the plain path (DeepSeek-V4.1).
- Not measured: tokens per second with `mmap` against `ram` on a table larger than RAM.
