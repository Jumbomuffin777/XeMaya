# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Qwen 4's replies through the server's output parser.  Qwen 4 writes its reasoning compact, `<think>` + reasoning +
`</think>` with no newlines (Qwen3.5 wrote "<think>\\n...\\n</think>\\n\\n"), straight into the answer or into a
Qwen3-Coder-form call (`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`);
with reasoning_effort off its generation prompt ends in an empty `<think></think>`.  Fed in small pieces, as a stream
arrives, so a tag split across pieces is covered.

    python -m unittest serve.test_qwen4_output -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from serve.frontend import OutputParser  # noqa: E402

TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                "required": ["city"]}}]


def run(text, thinking=True, step=3):
    p = OutputParser(thinking=thinking, tools=TOOLS)
    evs = []
    for i in range(0, len(text), step):
        evs += p.feed(text[i:i + step])
    evs += p.finish("stop")
    joined = {}
    for e in evs:
        if e.kind in ("reasoning", "content"):
            joined[e.kind] = joined.get(e.kind, "") + e.text
    calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
    return joined.get("reasoning", ""), joined.get("content", ""), calls


class Qwen4Output(unittest.TestCase):
    def test_compact_reasoning_then_a_call(self):
        for step in (1, 3, 7, 64):
            with self.subTest(step=step):
                r, c, calls = run("The user wants weather.</think><tool_call>\n<function=get_weather>\n"
                                  "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", step=step)
                self.assertEqual(r.strip(), "The user wants weather.")
                self.assertEqual(c.strip(), "")
                self.assertEqual(calls, [("get_weather", {"city": "Paris"})])

    def test_compact_reasoning_then_the_answer(self):
        for step in (1, 5, 64):
            with self.subTest(step=step):
                r, c, calls = run("17 x 23: 340 + 51.</think>391", step=step)
                self.assertEqual(r.strip(), "17 x 23: 340 + 51.")
                self.assertEqual(c, "391")
                self.assertEqual(calls, [])

    def test_thinking_off_answers_directly(self):
        # effort off: the prompt already holds <think></think>, so the reply is the answer alone
        r, c, calls = run("Paris.", thinking=False)
        self.assertEqual((r, c, calls), ("", "Paris.", []))


if __name__ == "__main__":
    unittest.main()
