# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""#2: the serve paths that failed on DeepSeek-V4.1's special tokens.  Their text carries U+FF5C (and U+2581), which
the byte-level alphabet does not have, so strata_tokenizer.token_bytes() raised and the reply ended in a 400: every
reply ending on <｜end▁of▁sentence｜> through the loop guard (rewind -> follow -> piece -> Detokenizer.push), and every
DSML tool call through the stream decoder (Detokenizer.push on ｜DSML｜).

    python -m unittest serve.test_special_token_text -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import strata_tokenizer as ST  # noqa: E402
from serve import loop_guard as LG  # noqa: E402
from serve.server import Detokenizer  # noqa: E402

EOS_TEXT = "<｜end▁of▁sentence｜>"
DSML_TEXT = "｜DSML｜"


def deepseek_like() -> ST.Tokenizer:
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    types = [1] * 256
    tokens += [EOS_TEXT, DSML_TEXT]
    types += [3, 4]
    return ST.Tokenizer(tokens, [], token_types=types)


class SpecialTokenText(unittest.TestCase):
    def setUp(self):
        self.tok = deepseek_like()
        self.eos, self.dsml = 256, 257

    def test_stream_decoder_emits_the_dsml_marker(self):
        d = Detokenizer(self.tok)
        text = "".join(d.push(t) for t in list(b"call ") + [self.dsml] + list(b"invoke"))
        self.assertEqual(text, "call " + DSML_TEXT + "invoke")
        self.assertFalse(d.pending())

    def test_loop_guard_follows_and_rewinds_past_the_end_of_sentence(self):
        g = LG.LoopGuard(pieces=lambda: Detokenizer(self.tok).push)
        ids = list(b"The answer is 391.") + [self.eos]
        for t in ids:
            g.push(t)
        g.rewind(ids)          # the path of #2's case 1: rewind -> follow -> piece -> Detokenizer.push
        g.follow(self.eos)

    def test_tool_safe_guard_follows_a_dsml_call(self):
        g = LG.ToolSafeGuard(pieces=lambda: Detokenizer(self.tok).push)
        ids = list(b"ok ") + [self.dsml] + list(b"tool_calls") + [self.dsml] + [self.eos]
        for t in ids:
            g.push(t)
        g.rewind(ids)


if __name__ == "__main__":
    unittest.main()
