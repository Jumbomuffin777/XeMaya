# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Service.fit_effort: a request's reasoning effort in the form the model's template takes.

Qwen 4's template (Qwen/Qwen4-35B-A3B) renders reasoning_effort xhigh, high, low and off (default high, with
preserve_thinking on by default), raises on any other level and on enable_thinking=true beside reasoning_effort=off;
enable_thinking=false is effort off.  The server says enable_thinking=true unless thinking is asked off, so without
fitting, "off" passed through chat_template_kwargs and an OpenAI client's "medium" were errors.

    python -m unittest serve.test_reasoning_effort_fit -v
    STRATA_QWEN4_TEMPLATE=qwen4.jinja ... also renders Qwen 4's own template (its GGUF's tokenizer.chat_template)
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, effort_kwargs  # noqa: E402
from serve.server import Service  # noqa: E402

# Qwen 4's effort rules, written out (not its template): levels xhigh/high/low/off, the conflicts raise
QWEN4_LIKE = """{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- if enable_thinking is none -%}{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
{%- if reasoning_effort == 'off' -%}{{- raise_exception('Conflicting thinking settings') -}}{%- endif -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('Conflicting') -}}{%- endif -%}
{%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}
{%- if effort == 'off' -%}{{- '<think></think>' -}}{%- else -%}{{- '<think>' -}}{%- endif -%}{%- endif -%}
"""
PLAIN = """{%- for m in messages -%}{{- m.content -}}{%- endfor -%}{%- if reasoning_effort -%}[{{ reasoning_effort }}]{%- endif -%}"""


class Stub:
    """The two Service methods on a template alone (they read nothing else of the service)."""
    EFFORT_ORDER = Service.EFFORT_ORDER
    effort_levels = Service.effort_levels
    fit_effort = Service.fit_effort

    def __init__(self, source):
        f = tempfile.NamedTemporaryFile("w", suffix=".jinja", delete=False, encoding="utf-8")
        f.write(source)
        f.close()
        self.template = ChatTemplate(f.name)
        os.unlink(f.name)

    def render(self, **kwargs):
        kw = {"enable_thinking": True, **self.fit_effort(kwargs)}   # as Service.render_prompt
        return self.template.render([{"role": "user", "content": "hi"}], tools=None, add_generation_prompt=True, **kw)


class Qwen4Effort(unittest.TestCase):
    def setUp(self):
        self.s = Stub(QWEN4_LIKE)

    def test_levels_found(self):
        self.assertEqual(self.s.effort_levels(), ("low", "high", "xhigh"))

    def test_each_level_from_the_api(self):
        for given, effort in [("low", "low"), ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh"),
                              ("medium", "high"), ("none", "off"), ("off", "off"), ("minimal", "off")]:
            with self.subTest(given=given):
                text = self.s.render(**effort_kwargs(given))
                self.assertIn(f"Reasoning effort is set to {effort}.", text)
                self.assertEqual(text.endswith("<think></think>"), effort == "off")

    def test_chat_template_kwargs_as_given(self):
        # chat_template_kwargs reach the template as they are: reasoning_effort "off" is thinking off, no conflict
        self.assertIn("set to off.", self.s.render(reasoning_effort="off"))
        self.assertIn("set to off.", self.s.render(enable_thinking=False))
        self.assertIn("set to high.", self.s.render())                       # the default
        self.assertIn("set to high.", self.s.render(reasoning_effort="medium"))
        self.assertIn("set to low.", self.s.render(reasoning_effort="low", preserve_thinking=False))

    def test_a_template_without_levels_is_left_alone(self):
        s = Stub(PLAIN)
        self.assertEqual(s.effort_levels(), ("low", "medium", "high", "xhigh"))
        self.assertTrue(s.render(reasoning_effort="medium").endswith("[medium]"))


@unittest.skipUnless(os.environ.get("STRATA_QWEN4_TEMPLATE"), "STRATA_QWEN4_TEMPLATE: Qwen 4's chat template")
class Qwen4OwnTemplate(unittest.TestCase):
    def test_levels_and_off(self):
        s = Stub(Path(os.environ["STRATA_QWEN4_TEMPLATE"]).read_text(encoding="utf-8"))
        self.assertEqual(s.effort_levels(), ("low", "high", "xhigh"))
        for given, effort in [("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "xhigh"),
                              ("none", "off")]:
            with self.subTest(given=given):
                text = s.render(**effort_kwargs(given))
                self.assertTrue(text.startswith(f"<|im_start|>system\nReasoning effort is set to {effort}."), text[:80])
        self.assertTrue(s.render(reasoning_effort="off").endswith("<think></think>"))
        self.assertTrue(s.render().endswith("<think>"))


if __name__ == "__main__":
    unittest.main()
