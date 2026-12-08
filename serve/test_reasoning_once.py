# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The OpenAI stream sends a turn's reasoning once (fixed in 0.3.1).  The stream used to carry the same text in
both `reasoning_content` and `reasoning` — "llama.cpp's reasoning_content and vLLM's reasoning: the same text, for
a client that reads either" — so a client that read both showed the reasoning twice (Frontier 0.10.2's H-3 saw it
from its side and reads one field now; the server sends `reasoning_content` alone here).

    python -m unittest serve.test_reasoning_once -v
"""
from __future__ import annotations

import threading
import unittest

from serve.frontend import Event
from serve.server import _openai_chunks


class _Stub:
    """The little of a Service that `_openai_chunks` reads; the run is handed in, so no engine is needed."""

    model = "stub"
    aliases = {"stub"}

    class _Engine:
        info = {"version": "test"}

    engine = _Engine()

    def model_for(self, req):
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model


class ReasoningOnce(unittest.TestCase):
    def _deltas(self):
        def run():
            yield ("event", Event("reasoning", "thinking text"))
            yield ("event", Event("content", "the answer"))
            yield ("done", {"finish": "stop", "completion_tokens": 2, "reasoning_tokens": 1})

        chunks = list(_openai_chunks(_Stub(), {"model": "stub"}, [1, 2, 3], None, [], 100,
                                     threading.Event(), run=run()))
        return [c["choices"][0]["delta"] for c in chunks if c.get("choices")]

    def test_reasoning_is_sent_once(self):
        deltas = self._deltas()
        self.assertEqual("".join(d.get("reasoning_content") or "" for d in deltas), "thinking text")
        # 0.3.1: the duplicate `reasoning` field is gone, so a client that reads both no longer shows it twice
        self.assertFalse([d for d in deltas if "reasoning" in d], "a delta still carries the `reasoning` field")

    def test_reasoning_does_not_leak_into_content(self):
        deltas = self._deltas()
        self.assertEqual("".join(d.get("content") or "" for d in deltas), "the answer")
        self.assertNotIn("thinking text", "".join(d.get("content") or "" for d in deltas))


if __name__ == "__main__":
    unittest.main()