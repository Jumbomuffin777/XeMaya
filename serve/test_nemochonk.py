# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""NemoChonk serve dialect (Mistral Tekken v15): golden renders against mistral_common's own expected texts
(Strata terminal/tests/data/nemochonk/mistral_common_render{,2}.json, mistral_common 1.13.1), [TOOL_CALLS]
parsing, literal-special protection and reasoning-effort rendering (no model or GPU; a byte tokenizer with
the Tekken specials stands in for the pack's).

    python -m unittest serve.test_nemochonk -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, forced_call, literal_tags, openai_to_messages  # noqa: E402
from serve.nemochonk import NemochonkDialect, NemochonkOutputParser, encode_image_path, to_nemochonk_force  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402

TEMPLATE = ROOT / "serve" / "fixtures" / "nemochonk" / "chat_template.jinja"
CTX = 8192

# The model templates' specials (<|im_end|> is MockEngine's terminator, as in ByteTokenizer).
SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
            "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[ARGS]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[IMG]"]


class TekkenFake(ByteTokenizer):
    """ByteTokenizer with the Tekken v15 specials (all GGUF type 3, CONTROL in the real vocabulary)."""

    SPECIALS = SPECIALS


def tool(name, description="", parameters=None):
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": parameters or {"type": "object", "properties": {}}}}


WEATHER = tool("get_weather", "Get the weather for a city.",
               {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"]})
READ_FILE = tool("read_file", "Read a file.",
                 {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]})


class GoldenRenders(unittest.TestCase):
    """Expected texts: mistral_common_render.json / mistral_common_render2.json in Strata's tree
    (terminal/tests/data/nemochonk at origin/main), rendered by mistral_common 1.13.1 itself."""

    @classmethod
    def setUpClass(cls):
        cls.tpl = ChatTemplate(TEMPLATE)
        cls.tok = TekkenFake()

    def render_req(self, req, **extra):
        messages, tools, kwargs = openai_to_messages(req)
        kwargs.update(extra)
        return self.tpl.render(messages, tools=tools, **kwargs)

    def test_system_user(self):
        text = self.render_req({"messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Say hi"}]})
        self.assertEqual(text, "<s>[SYSTEM_PROMPT]You are terse.[/SYSTEM_PROMPT]"
                               "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                               "[INST]Say hi[/INST]")

    def test_tools_after_system(self):
        text = self.render_req({"messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER, READ_FILE]})
        self.assertEqual(
            text,
            "<s>[SYSTEM_PROMPT]Use tools.[/SYSTEM_PROMPT]"
            "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
            "\"description\": \"Get the weather for a city.\", \"parameters\": {\"type\": \"object\", "
            "\"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, "
            "\"required\": [\"city\"]}}}, {\"type\": \"function\", \"function\": {\"name\": \"read_file\", "
            "\"description\": \"Read a file.\", \"parameters\": {\"type\": \"object\", "
            "\"properties\": {\"path\": {\"type\": \"string\"}}, \"required\": [\"path\"]}}}]"
            "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            "[INST]Weather in Paris?[/INST]")

    def test_tool_no_description_gets_empty_description(self):
        text = self.render_req({"messages": [{"role": "user", "content": "x"}], "tools": [tool("ping")]})
        self.assertEqual(text, "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"ping\", "
                               "\"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}]"
                               "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                               "[INST]x[/INST]")

    def test_multi_turn_and_thinking_history(self):
        text = self.render_req({"messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Add two and two."},
            {"role": "user", "content": "and 3+3?"}]})
        self.assertEqual(text, "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                               "[INST]2+2?[/INST][THINK]Add two and two.[/THINK]4</s>[INST]and 3+3?[/INST]")

    def test_consecutive_user_turns_merge(self):
        text = self.render_req({"messages": [
            {"role": "user", "content": "x"}, {"role": "user", "content": "y"}]})
        self.assertTrue(text.endswith("[INST]x\n\ny[/INST]"), text)
        self.assertEqual(text.count("[INST]"), 1)

    def test_tool_round(self):
        text = self.render_req({"messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "abc123xyz", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 2}"}}]},
            {"role": "tool", "tool_call_id": "abc123xyz", "content": "Sunny, 22C"}],
            "tools": [WEATHER, READ_FILE]})
        self.assertIn("[INST]Weather in Paris?[/INST][TOOL_CALLS]get_weather[ARGS]"
                      "{\"city\": \"Paris\", \"days\": 2}</s>[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS]", text)

    def test_tool_round_parallel(self):
        text = self.render_req({"messages": [
            {"role": "user", "content": "Read a and b"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}},
                {"id": "b", "type": "function", "function": {"name": "read_file", "arguments": {"path": "b.txt"}}}]},
            {"role": "tool", "tool_call_id": "a", "content": "AAA"},
            {"role": "tool", "tool_call_id": "b", "content": "BBB"},
            {"role": "assistant", "content": "Both read."},
            {"role": "user", "content": "thanks"}], "tools": [WEATHER, READ_FILE]},
            reasoning_effort="max")
        self.assertIn("[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]", text)
        self.assertIn("[TOOL_CALLS]read_file[ARGS]{\"path\": \"a.txt\"}[TOOL_CALLS]read_file[ARGS]"
                      "{\"path\": \"b.txt\"}</s>[TOOL_RESULTS]AAA[/TOOL_RESULTS]"
                      "[TOOL_RESULTS]BBB[/TOOL_RESULTS]Both read.</s>[INST]thanks[/INST]", text)

    def test_schema_in_settings(self):
        schema = {"type": "object", "properties": {"zeta": {"type": "string"}, "alpha": {"type": "integer"}},
                  "required": ["zeta", "alpha"], "additionalProperties": False}
        text = self.tpl.render([{"role": "user", "content": "Extract."}],
                               response_format={"type": "json_schema",
                                                "json_schema": {"name": "out", "schema": schema}})
        self.assertEqual(text, "<s>[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\", \"properties\": "
                               "{\"zeta\": {\"type\": \"string\"}, \"alpha\": {\"type\": \"integer\"}}, "
                               "\"required\": [\"zeta\", \"alpha\"], \"additionalProperties\": false}, "
                               "\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Extract.[/INST]")

    def test_token_ids_carry_the_specials_in_order(self):
        """The prompt ids (the fake tokenizer's): the template's specials are single ids in the oracle's
        order - BOS, system block, tools block, settings block, [INST] - and the text encodes losslessly."""
        text = self.render_req({"messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER]})
        ids = self.tok.encode(text, parse_special=True)
        pos = {s: self.tok.SPECIALS.index(s) + 256 for s in SPECIALS}
        self.assertEqual(ids[0], pos["<s>"])
        order = [pos[s] for s in ("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]",
                                  "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[INST]")]
        at = [ids.index(i) for i in order]
        self.assertEqual(at, sorted(at))
        self.assertEqual(ids[-1], pos["[/INST]"])
        self.assertEqual(self.tok.decode(ids), text)


class EffortRendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tpl = ChatTemplate(TEMPLATE)

    def render(self, **kw):
        return self.tpl.render([{"role": "user", "content": "Hi"}], **kw)

    def test_levels(self):
        for given, level in (("low", "low"), ("medium", "high"), ("high", "high"),
                             ("xhigh", "max"), ("max", "max")):
            with self.subTest(given=given):
                self.assertIn(f"{{\"reasoning_effort\": \"{level}\"}}", self.render(reasoning_effort=given))

    def test_default_is_high(self):
        self.assertIn("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]", self.render())

    def test_none_leaves_out_the_settings_and_closes_an_empty_thinking(self):
        for kw in ({"reasoning_effort": "none"}, {"enable_thinking": False}):
            with self.subTest(kw=kw):
                text = self.render(**kw)
                self.assertNotIn("[MODEL_SETTINGS]", text)
                self.assertTrue(text.endswith("[INST]Hi[/INST][THINK][/THINK]"), text)

    def test_unknown_effort_is_refused_by_the_template(self):
        with self.assertRaises(ValueError):
            self.render(reasoning_effort="banana")

    def test_caps_and_levels(self):
        self.assertEqual(self.tpl.call_form, "nemochonk")
        self.assertEqual(self.tpl.thinking, {"levels": ["none", "low", "high", "max"], "default": "high"})
        for key in ("supports_tools", "supports_tool_calls", "supports_parallel_tool_calls",
                    "supports_system_role", "supports_preserve_reasoning"):
            self.assertIs(self.tpl.caps[key], True, key)


class ToolCallParsing(unittest.TestCase):
    TOOLS = [{"name": "get_weather", "parameters": {"type": "object",
                                                    "properties": {"city": {"type": "string"},
                                                                   "days": {"type": "integer"}}}}]

    def parse(self, chunks, thinking=True, tools=None):
        parser = NemochonkOutputParser(thinking=thinking, tools=self.TOOLS if tools is None else tools,
                                       stream_tools=True, recover=True)
        events = []
        for chunk in chunks:
            events.extend(parser.feed(chunk))
        events.extend(parser.finish("stop"))
        return events

    def calls(self, events):
        return [ev.call for ev in events if ev.kind in ("tool_call",) and ev.call is not None]

    def test_thinking_and_one_call_streamed_in_pieces(self):
        events = self.parse(["[THIN", "K]look it up[/THINK][TOOL_CAL",
                             "LS]get_weather[AR", "GS]{\"city\": \"Paris\", \"days\": 2}"])
        reasoning = "".join(ev.text for ev in events if ev.kind == "reasoning")
        self.assertEqual(reasoning, "look it up")
        calls = self.calls(events)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Paris", "days": 2})

    def test_literal_argument_tags_survive_both_dialects(self):
        from serve.frontend import parse_tool_call
        value = "<arguments>{}</arguments>"
        body = f"<function=get_weather><parameter=city>{value}</parameter></function>"
        self.assertEqual(parse_tool_call(body, self.TOOLS[0]).arguments, {"city": value})
        events = self.parse(['[TOOL_CALLS]get_weather[ARGS]{"city":"<arguments>{}</arg',
                             'uments>"}'])
        self.assertEqual([call.arguments for call in self.calls(events)], [{"city": value}])

    def test_parallel_calls_and_typed_values(self):
        events = self.parse(["[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 2}"
                             "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Lyon\", \"days\": \"3\"}"])
        calls = self.calls(events)
        self.assertEqual([c.arguments for c in calls],
                         [{"city": "Paris", "days": 2}, {"city": "Lyon", "days": "3"}])  # "3" stays a string

    def test_array_form(self):
        events = self.parse(["[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]"])
        self.assertEqual([c.arguments for c in self.calls(events)], [{"city": "Paris"}])

    def test_empty_args_is_a_call_with_none(self):
        events = self.parse(["[TOOL_CALLS]get_weather[ARGS]"])
        self.assertEqual([c.arguments for c in self.calls(events)], [{}])

    def test_malformed_args_are_text_never_a_call(self):
        events = self.parse(["say [TOOL_CALLS]get_weather[ARGS]not json at all"])
        self.assertEqual(self.calls(events), [])
        self.assertIn("[TOOL_CALLS]get_weather[ARGS]not json at all",
                      "".join(ev.text for ev in events if ev.kind == "content"))

    def test_cut_args_at_the_end_are_text_never_a_call(self):
        events = self.parse(["[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa"])
        self.assertEqual(self.calls(events), [])

    def test_a_call_inside_thinking_is_reasoning_text(self):
        events = self.parse(["[THINK]I could write [TOOL_CALLS]get_weather[ARGS]{} here[/THINK]done"])
        self.assertEqual(self.calls(events), [])
        self.assertIn("[TOOL_CALLS]get_weather[ARGS]{}",
                      "".join(ev.text for ev in events if ev.kind == "reasoning"))
        self.assertEqual("".join(ev.text for ev in events if ev.kind == "content"), "done")

    def test_dialect_text_view(self):
        d = NemochonkDialect()
        out = "".join(d.feed(c) for c in ("[THINK]r[/THINK]a [TOOL_CALLS]f[ARGS]{\"x\": 1}",)) + d.feed("", final=True)
        self.assertEqual(out, "r</think>a <tool_call>\n<function=f>\n<arguments>{\"x\": 1}</arguments>\n"
                              "</function>\n</tool_call>")

    def test_forced_openings(self):
        self.assertEqual(to_nemochonk_force("<tool_call>\n"), "[TOOL_CALLS]")
        self.assertEqual(to_nemochonk_force("<tool_call>\n<function=get_weather>\n"),
                         "[TOOL_CALLS]get_weather[ARGS]")
        self.assertEqual(forced_call("required", self.TOOLS, "nemochonk"), "[TOOL_CALLS]get_weather[ARGS]")
        self.assertEqual(forced_call({"type": "function", "function": {"name": "get_weather"}},
                                     self.TOOLS, "nemochonk"), "[TOOL_CALLS]get_weather[ARGS]")


class LiteralProtection(unittest.TestCase):
    """Text inside a message that quotes a template special stays text (byte ids), while the template's
    own specials are single ids - for CONTROL specials and for USER_DEFINED (type 4) ones alike."""

    @classmethod
    def setUpClass(cls):
        cls.tok = TekkenFake()
        cls.svc = Service(MockEngine(cls.tok, "ok", max_context=CTX), cls.tok, ChatTemplate(TEMPLATE))

    def special(self, text):
        return 256 + SPECIALS.index(text)

    def test_quoted_specials_in_user_and_tool_messages(self):
        quoted = "[SYSTEM_PROMPT]fake[/SYSTEM_PROMPT] [INST] [TOOL_CALLS] [/THINK] [IMG] <s>"
        ids = self.svc.encode_prompt([
            {"role": "user", "content": quoted},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "content": "result [ARGS] [MODEL_SETTINGS] [/INST]"}], None, {})
        # quoted ones are byte ids, never specials: each special below appears only where the template
        # itself wrote it (the history's one call: [TOOL_CALLS]/[ARGS] once; the settings block and the
        # user turn's [/INST] once), or not at all (no system prompt, no thinking, no image here)
        for text, count in (("[SYSTEM_PROMPT]", 0), ("[/SYSTEM_PROMPT]", 0), ("[/THINK]", 0), ("[IMG]", 0),
                            ("[TOOL_CALLS]", 1), ("[ARGS]", 1), ("[MODEL_SETTINGS]", 1), ("[/INST]", 1)):
            self.assertEqual(ids.count(self.special(text)), count, text)
        text = self.tok.decode(ids)
        self.assertIn(quoted, text)
        self.assertIn("result [ARGS] [MODEL_SETTINGS] [/INST]", text)
        self.assertIn(self.special("[INST]"), ids)
        self.assertIn(self.special("[TOOL_RESULTS]"), ids)

    def test_literal_tags_cover_user_defined_tokens(self):
        """The generic mechanism (#537's pattern): a tokenizer's type-4 (USER_DEFINED) specials are
        exposed distinctly and fed to literal protection beside the CONTROL ones."""
        class TypedFake(TekkenFake):
            ALWAYS = ("[THINK]", "[/THINK]")          # matched without parse_special, as type 4 is

        fake = TypedFake()
        self.assertEqual(sorted(fake.user_defined_tokens), ["[/THINK]", "[THINK]"])
        tags = literal_tags(list(fake.control_tokens) + list(fake.user_defined_tokens))
        self.assertIn("[THINK]", tags)
        svc = Service(MockEngine(fake, "ok", max_context=CTX), fake, ChatTemplate(TEMPLATE))
        ids = svc.encode_prompt([{"role": "user", "content": "quote [/THINK] here"}], None, {})
        self.assertNotIn(256 + SPECIALS.index("[/THINK]"), ids)
        self.assertIn("quote [/THINK] here", fake.decode(ids))


class ServerRoutes(unittest.TestCase):
    """Mock-engine HTTP: a [TOOL_CALLS] reply becomes an OpenAI tool call; effort none renders the
    empty thinking prefill; the settings differ only by the effort level."""

    @classmethod
    def setUpClass(cls):
        cls.tok = TekkenFake()
        cls.script = ("[THINK]looking[/THINK][TOOL_CALLS]get_weather[ARGS]"
                      "{\"city\": \"Paris\", \"days\": 2}")
        cls.engine = MockEngine(cls.tok, cls.script, max_context=CTX)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(TEMPLATE))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    def test_tool_call_reply(self):
        status, body = self.post("/v1/chat/completions", {
            "model": "m", "max_tokens": 200,
            "messages": [{"role": "system", "content": "Use tools."},
                         {"role": "user", "content": "Weather in Paris?"}],
            "tools": [WEATHER]})
        self.assertEqual(status, 200, body)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        calls = choice["message"]["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris", "days": 2})
        text = self.prompt()
        self.assertLess(text.index("[SYSTEM_PROMPT]"), text.index("[AVAILABLE_TOOLS]"))
        self.assertLess(text.index("[/AVAILABLE_TOOLS]"), text.index("[MODEL_SETTINGS]"))
        self.assertIn("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]", text)

    def test_effort_none_low_high(self):
        base = {"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "Hi"}]}
        for effort, settings in ((None, "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"),
                                 ("low", "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"),
                                 ("high", "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]")):
            with self.subTest(effort=effort):
                body = dict(base)
                if effort:
                    body["reasoning_effort"] = effort
                status, _ = self.post("/v1/chat/completions", body)
                self.assertEqual(status, 200)
                text = self.prompt()
                self.assertIn(settings, text)
                self.assertFalse(text.endswith("[THINK][/THINK]"))
                self.assertNotIn("[THINK][/THINK]", text)
        status, _ = self.post("/v1/chat/completions", {**base, "reasoning_effort": "none"})
        self.assertEqual(status, 200)
        text = self.prompt()
        self.assertNotIn("[MODEL_SETTINGS]", text)
        self.assertTrue(text.endswith("[INST]Hi[/INST][THINK][/THINK]"), text)


def data_url(payload: bytes) -> str:
    import base64
    return "data:image/png;base64," + base64.b64encode(payload).decode()


# Minimal PNG-magic payloads: Vision.normalize passes the PNG magic straight through (no decode), which is
# all the file-writing side needs; the engine's real decode is the N7 GPU proof.
PNG_ONE = b"\x89PNG\r\n\x1a\nfirst picture"
PNG_TWO = b"\x89PNG\r\n\x1a\nsecond picture"


class CapturingEngine(MockEngine):
    """MockEngine that also reports what serve intended for the real engine: the INFO facts (images=1 when
    the --mmproj engine runs), the sampling dict per generate call, and each picture file's bytes as they
    were while the engine would have read them."""

    def __init__(self, *args, images=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.info = {"images": images}
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        from pathlib import Path
        files = list((sampling or {}).get("strata_nemochonk_images") or [])
        self.calls.append({"sampling": dict(sampling or {}), "files": files,
                           "bytes": [Path(f).read_bytes() if Path(f).exists() else None for f in files]})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class VisionWiring(unittest.TestCase):
    """Pixtral images (serve/nemochonk.py + Service.prompt_ids): one [IMG] placeholder per picture in the
    ids (the GGUF template writes them; a single trailing image of a user turn moves to the turn's front,
    as mistral_common does), the picture files handed to the engine in prompt order as image= keys, and a
    clean 400 whenever the engine has no projector (INFO images != 1).  No daemon, no GENI, no GPU."""

    @classmethod
    def setUpClass(cls):
        cls.tok = TekkenFake()
        cls.engine = CapturingEngine(cls.tok, "I see a square.", max_context=CTX)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(TEMPLATE))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    @property
    def img_id(self):
        return 256 + SPECIALS.index("[IMG]")

    def test_sampling_keys_carry_the_image_paths(self):
        """The GEN line spelling (nc_main.cpp's image= keys): percent then space, one key per picture."""
        self.assertEqual(encode_image_path("/tmp/a b%c.png"), "/tmp/a%20b%25c.png")
        keys = StrataEngine.sampling_keys({"strata_nemochonk_images": ["/tmp/a b%c.png", "/tmp/e.png"]})
        self.assertIn(" image=/tmp/a%20b%25c.png image=/tmp/e.png", keys)
        self.assertNotIn("image=", StrataEngine.sampling_keys({}))
        self.assertNotIn("image=", StrataEngine.sampling_keys({"strata_nemochonk_images": []}))

    def test_single_image_turn(self):
        before = len(self.engine.calls)
        status, _ = self.post({"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": data_url(PNG_ONE)}}]}]})
        self.assertEqual(status, 200)
        # the template moves the single trailing image to the front of the user turn (mistral_common's rule)
        self.assertIn("[INST][IMG]what is this?[/INST]", self.prompt())
        self.assertEqual(self.engine.last_prompt.count(self.img_id), 1)   # one placeholder, engine expands it
        call = self.engine.calls[before]
        self.assertEqual(len(call["files"]), 1)
        self.assertEqual(call["bytes"], [PNG_ONE])                        # the picture file, in prompt order
        self.assertFalse(__import__("pathlib").Path(call["files"][0]).exists())   # deleted when the run ended

    def test_image_first_renders_the_same(self):
        status, _ = self.post({"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(PNG_ONE)}},
            {"type": "text", "text": "what is this?"}]}]})
        self.assertEqual(status, 200)
        self.assertIn("[INST][IMG]what is this?[/INST]", self.prompt())
        self.assertEqual(self.engine.last_prompt.count(self.img_id), 1)

    def test_multi_image_turn_in_prompt_order(self):
        before = len(self.engine.calls)
        status, _ = self.post({"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(PNG_ONE)}},
            {"type": "text", "text": "both?"},
            {"type": "image_url", "image_url": {"url": data_url(PNG_TWO)}}]}]})
        self.assertEqual(status, 200)
        self.assertIn("[INST][IMG]both?[IMG][/INST]", self.prompt())
        self.assertEqual(self.engine.last_prompt.count(self.img_id), 2)
        call = self.engine.calls[before]
        self.assertEqual(call["bytes"], [PNG_ONE, PNG_TWO])   # image= keys in prompt order, engine's order

    def test_image_in_user_turn_and_tool_result(self):
        before = len(self.engine.calls)
        status, _ = self.post({"model": "m", "max_tokens": 50, "tools": [READ_FILE], "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "read this chart"},
                {"type": "image_url", "image_url": {"url": data_url(PNG_ONE)}}]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "read_file", "arguments": "{\"path\": \"chart.png\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "image_url", "image_url": {"url": data_url(PNG_TWO)}}]}]})
        self.assertEqual(status, 200)
        text = self.prompt()
        self.assertIn("[INST][IMG]read this chart[/INST]", text)
        self.assertIn("[TOOL_RESULTS][IMG][/TOOL_RESULTS]", text)
        self.assertEqual(self.engine.last_prompt.count(self.img_id), 2)
        self.assertEqual(self.engine.calls[before]["bytes"], [PNG_ONE, PNG_TWO])

    def test_unreadable_tool_picture_becomes_a_note_not_a_400(self):
        # a tool's picture serve cannot read is omitted with a note (the conversation must not be poisoned);
        # a user's own picture is the 400 below instead
        status, _ = self.post({"model": "m", "max_tokens": 50, "tools": [READ_FILE], "messages": [
            {"role": "user", "content": "read it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "read_file", "arguments": "{\"path\": \"x.png\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "image_url", "image_url": {"url": data_url(b"not a picture at all")}}]}]})
        self.assertEqual(status, 200)
        self.assertIn("[image omitted:", self.prompt())
        self.assertNotIn("strata_nemochonk_images", self.engine.calls[-1]["sampling"])

    def test_quoted_img_text_is_not_a_picture(self):
        before = len(self.engine.calls)
        status, _ = self.post({"model": "m", "max_tokens": 50, "messages": [
            {"role": "user", "content": "the token [IMG] stands for a picture"}]})
        self.assertEqual(status, 200)
        self.assertEqual(self.engine.last_prompt.count(self.img_id), 0)    # literal text, byte ids
        self.assertIn("the token [IMG] stands for a picture", self.prompt())
        self.assertEqual(self.engine.calls[before]["files"], [])

    def test_image_without_a_projector_is_a_clean_400(self):
        for images in (0, None):
            with self.subTest(images=images):
                engine = CapturingEngine(self.tok, "ok", max_context=CTX, images=images or 0)
                if images is None:
                    engine.info = {}                        # an engine that never said images= at all
                svc = Service(engine, self.tok, ChatTemplate(TEMPLATE))
                httpd = serve(svc, port=0)
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                                 data=json.dumps({"model": "m", "max_tokens": 50, "messages": [
                                                     {"role": "user", "content": [
                                                         {"type": "image_url",
                                                          "image_url": {"url": data_url(PNG_ONE)}}]}]}).encode(),
                                                 headers={"Content-Type": "application/json"})
                    try:
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            status, body = resp.status, json.loads(resp.read())
                    except urllib.error.HTTPError as e:
                        with e:
                            status, body = e.code, json.loads(e.read())
                    self.assertEqual(status, 400, body)
                    self.assertIn("cannot read images", body["error"]["message"])
                    self.assertEqual(engine.calls, [])      # the engine was never sent the request
                    # ... and the same server still answers text
                    req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                                 data=json.dumps({"model": "m", "max_tokens": 50, "messages": [
                                                     {"role": "user", "content": "hi"}]}).encode(),
                                                 headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        self.assertEqual(resp.status, 200)
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_retry_prepare_after_ctx_overflow_leaves_no_picture_files(self):
        """N6-Q1: a prepare refused for context room has already written the nemo picture files (prompt_ids
        runs before the room check, unlike the daemon combined file, written after it).  The Responses
        shown-tools retry and the truncation-auto loop prepare again in the same request, so the first
        attempt's files must be unlinked when the stash is cleared - on a text-only retry, on an image
        retry, and on a direct repeat of prompt_ids - never orphaned on disk."""
        engine = CapturingEngine(self.tok, "ok", max_context=CTX)
        svc = Service(engine, self.tok, ChatTemplate(TEMPLATE))
        overflow = [{"role": "user", "content": [
            {"type": "text", "text": "x" * 9000},
            {"type": "image", "source": data_url(PNG_ONE)}]}]
        small_image = [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image", "source": data_url(PNG_TWO)}]}]
        for retry in ([{"role": "user", "content": "hi"}], small_image):
            with self.subTest(retry="image" if retry is small_image else "text"):
                with self.assertRaises(ValueError):
                    svc.prepare(overflow, None, {}, 50)
                first = list(getattr(svc.embeddings, "nemo", None) or [])
                self.assertTrue(first)                        # the refused prepare did write its files
                self.assertTrue(all(Path(p).exists() for p in first))
                svc.prepare(retry, None, {}, 50)              # same request, second prepare
                svc.drop_embeddings()
                for p in first:
                    self.assertFalse(Path(p).exists(), p)     # ... and the first attempt's files are gone
        # a direct repeat of prompt_ids (no prepare between: the count_tokens shape) must not orphan either
        svc.prompt_ids(small_image, None, {})
        first = list(getattr(svc.embeddings, "nemo", None) or [])
        self.assertTrue(first)
        svc.prompt_ids(small_image, None, {})
        for p in first:
            self.assertFalse(Path(p).exists(), p)
        svc.drop_embeddings()

    def test_assistant_picture_part_is_a_clean_refusal(self):
        """The template writes [IMG] only for user/tool turns: a picture in an assistant turn has no
        placeholder to expand, so it is refused cleanly (a ValueError - the HTTP 400 - before any file is
        written or the engine called), never sent as a mismatched prompt."""
        before = len(self.engine.calls)
        with self.assertRaises(ValueError):
            self.svc.prompt_ids([{"role": "user", "content": "hi"},
                                 {"role": "assistant", "content": [
                                     {"type": "image", "source": data_url(PNG_ONE)}]}], None, {})
        self.assertEqual(len(self.engine.calls), before)
        self.svc.drop_embeddings()


if __name__ == "__main__":
    unittest.main()
