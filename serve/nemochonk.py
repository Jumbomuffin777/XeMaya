# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/nemochonk.py - NemoChonk-Nano-95B's tool-call and thinking text (Mistral Tekken v15) for the server.

The model writes (its own chat template; the tags are control tokens, so they decode to their text):

    [THINK]reasoning[/THINK]answer text</s>
    [THINK]reasoning[/THINK][TOOL_CALLS]NAME[ARGS]{"k": "v"}</s>
    [TOOL_CALLS]NAME[ARGS]{...}[TOOL_CALLS]NAME2[ARGS]{...}</s>     (one tag per parallel call)

and, as accepted but never written by the template: `[TOOL_CALLS][{"name": NAME, "arguments": {...}}, ...]`.

NemochonkDialect turns that stream into the text serve's OutputParser reads: the thinking bare (the
parser opens in its reasoning when thinking is on) and closed with `</think>` where the answer or a call
begins, a whole call as `<tool_call>` with the arguments as their own JSON object (`<arguments>{...}`
`</arguments>`, which parse_tool_call reads with every value's type as written).
A call is held until its JSON object is whole: a half-written call is never run. A malformed `[ARGS]` body
is text as written (never a call with invented arguments), an empty one a call with none; a `[TOOL_CALLS]`
inside `[THINK]` is reasoning text; a stray `[/THINK]` outside a block is dropped. Ported narrowly from
Strata's terminal/serve/nemochonk_dialect.py (feat 77905c176/c93e870c7 lineage, engine order in
nc_tekken.hpp), re-expressed in this server's translator pattern (serve/dsml.py).
"""
from __future__ import annotations

import json
import re

from serve.frontend import Event, OutputParser

THINK, THINK_END = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
MAX_NAME_CHARS = 256
MAX_ARGS_CHARS = 4 * 1024 * 1024
MAX_GAP_CHARS = 64          # whitespace after [ARGS] / [TOOL_CALLS] before anything else

_ARRAY_OPEN = re.compile(r"\[\s*\{")
_ARRAY_WAIT = re.compile(r"\[\s+")
_NAME_STOPS = (ARGS, CALLS, THINK, THINK_END)


def _partial_at(buf: str, tags) -> int:
    """Where the tail of `buf` starts a proper prefix of one of `tags` (so it must wait for more text); -1 when it does not."""
    start = max(0, len(buf) - max(len(t) for t in tags) + 1)
    j = buf.find("[", start)
    while j >= 0:
        tail = buf[j:]
        if any(t.startswith(tail) and t != tail for t in tags):
            return j
        j = buf.find("[", j + 1)
    return -1


def _earliest(buf: str, tags):
    best, which = -1, None
    for t in tags:
        i = buf.find(t)
        if i >= 0 and (best < 0 or i < best):
            best, which = i, t
    return best, which


def _scan_balanced(s: str, open_ch: str, close_ch: str) -> int:
    """`s` starts (after whitespace) with `open_ch`: the index just past its matching `close_ch` (strings and
    escapes respected), -1 while it is not closed yet, -2 when `s` does not start with it."""
    i = 0
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s):
        return -1
    if s[i] != open_ch:
        return -2
    depth, in_str, esc = 0, False, False
    for k in range(i, len(s)):
        c = s[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return k + 1 if c == close_ch else -2
    return -1


def call_text(name: str, args: dict) -> str:
    """One whole call in the form OutputParser reads (the arguments as the model's own JSON object)."""
    # Preserve literal closing tags inside JSON strings through the shared streaming parser.
    payload = json.dumps(args, ensure_ascii=False).replace("<", r"\u003c")
    return (f"<tool_call>\n<function={name.strip()}>\n<arguments>{payload}"
            f"</arguments>\n</function>\n</tool_call>")


class NemochonkDialect:
    """Stateful: one per reply. feed() -> the text OutputParser reads (thinking in <think> tags)."""

    def __init__(self, *, max_args_chars: int = MAX_ARGS_CHARS, thinking: bool = True):
        self.state = "text"          # text | think | name | args | array
        self.buf = ""
        self.name = ""
        self.calls = 0
        self.max_args_chars = max_args_chars
        self._call_text = ""         # what the open call has consumed so far, as written (text when it is no call)
        # OutputParser(thinking=True) starts inside the reasoning, so a [THINK] block needs no <think>
        # opener written for it (it would come back as reasoning text); the block's end is a </think>, and
        # content that arrives before any block closes the (never opened) reasoning first.
        self._parser_reasoning = thinking

    @property
    def held(self) -> str:
        """Text held back: a partial tag, or an open call not yet whole."""
        return self.buf or (self._call_text if self.state in ("name", "args", "array") else "")

    def feed(self, text: str = "", final: bool = False) -> str:
        return self._render(self.feed_channels(text, final=final), final)

    def _render(self, chunks, final: bool = False) -> str:
        parts = []
        for kind, chunk in chunks:
            if kind == "reasoning":
                parts.append(chunk)          # bare: the parser is in its reasoning (or reads it as content)
            else:
                if self._parser_reasoning:
                    parts.append("</think>")
                    self._parser_reasoning = False
                parts.append(chunk)
        if final and self._parser_reasoning:
            parts.append("</think>")
            self._parser_reasoning = False
        return "".join(parts)

    def feed_channels(self, text: str = "", final: bool = False) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while True:
            if not self._step(out, final):
                break
        if final:
            self._flush(out)
        return [(k, t) for k, t in out if t]

    def _hold_or_pass(self, tags, kind: str, out: list, final: bool) -> bool:
        """No tag in the buffer: pass the text on, except a partial tag at its end; True when something moved (never loops)."""
        hold = -1 if final else _partial_at(self.buf, tags)
        end = len(self.buf) if hold < 0 else hold
        if end:
            out.append((kind, self.buf[:end]))
            self.buf = self.buf[end:]
        return False

    def _step(self, out: list, final: bool) -> bool:
        s = self.state
        if s == "text":
            i, tag = _earliest(self.buf, (THINK, CALLS))
            if tag is None:
                stray = self.buf.find(THINK_END)
                if stray >= 0:                                       # a stray [/THINK] outside a thinking block: dropped
                    if stray:
                        out.append(("content", self.buf[:stray]))
                    self.buf = self.buf[stray + len(THINK_END):]
                    return True
                return self._hold_or_pass((THINK, CALLS, THINK_END), "content", out, final)
            stray = self.buf.find(THINK_END)
            if 0 <= stray < i:
                out.append(("content", self.buf[:stray]))
                self.buf = self.buf[stray + len(THINK_END):]
                return True
            if i:
                out.append(("content", self.buf[:i]))
            self.buf = self.buf[i + len(tag):]
            if tag == THINK:
                self.state = "think"
            else:
                self.state, self.name, self._call_text = "name", "", CALLS
            return True
        if s == "think":
            i = self.buf.find(THINK_END)
            if i < 0:
                return self._hold_or_pass((THINK_END,), "reasoning", out, final)
            if i:
                out.append(("reasoning", self.buf[:i]))
            self.buf = self.buf[i + len(THINK_END):]
            self.state = "text"
            return True
        if s == "name":
            return self._step_name(out, final)
        if s == "args":
            return self._step_args(out, final)
        if s == "array":
            return self._step_array(out, final)
        return False

    def _abort(self, out: list) -> None:
        """What the call consumed so far was no call: it is text as it was written."""
        if self._call_text:
            out.append(("content", self._call_text))
        self._call_text, self.name, self.state = "", "", "text"

    def _step_name(self, out: list, final: bool) -> bool:
        stripped = self.buf.lstrip()
        if not self.name and stripped.startswith("["):                # the array form: [TOOL_CALLS][{"name": ..., "arguments": ...}]
            if _ARRAY_OPEN.match(stripped):
                self.state = "array"
                return True
            if (stripped == "[" or _ARRAY_WAIT.fullmatch(stripped)) and not final:
                return False                                           # could still become either: wait for the next character
        i, tag = _earliest(self.buf, _NAME_STOPS)
        if tag is None:
            if len(self.name) + len(self.buf) > MAX_NAME_CHARS:      # no name: text
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
                return False
            if final:
                self._call_text += self.buf
                self.name += self.buf
                self.buf = ""
                self._abort(out)
                return False
            hold = _partial_at(self.buf, _NAME_STOPS)
            end = len(self.buf) if hold < 0 else hold
            self.name += self.buf[:end]
            self._call_text += self.buf[:end]
            self.buf = self.buf[end:]
            return False
        self.name += self.buf[:i]
        self._call_text += self.buf[:i]
        self.buf = self.buf[i + len(tag):]
        if tag == ARGS:
            if not self.name.strip() or len(self.name) > MAX_NAME_CHARS or any(c in self.name for c in "<>\n"):
                self._call_text += tag
                self._abort(out)
                return True
            self._call_text += tag
            self.state = "args"
            return True
        # another structural tag before [ARGS]: the call never got its arguments, so it is not run; the text stays as it was written, the tag is read again
        self.buf = tag + self.buf
        self._abort(out)
        return True

    def _step_args(self, out: list, final: bool) -> bool:
        end = _scan_balanced(self.buf, "{", "}")
        if end == -2:                                                # not a JSON object
            stripped = self.buf.lstrip()
            nxt, tag = _earliest(stripped, (CALLS, THINK, THINK_END))
            if not final and nxt < 0 and any(t.startswith(stripped) for t in (CALLS, THINK, THINK_END)):
                return False                                         # half of the next tag: wait for the rest
            if not stripped or nxt == 0:                           # [ARGS] followed by nothing or by the next tag: a call with no arguments
                if not stripped and not final and len(self.buf) <= MAX_GAP_CHARS:
                    return False
                self.buf = stripped
                self._emit(out, {})
                return True
            self._call_text += self.buf[:len(self.buf) - len(stripped)]
            self.buf = stripped
            self._abort(out)                                         # non-JSON after [ARGS]: it is text; whatever follows goes on as text too
            return True
        if end == -1:
            if not self.buf.strip():
                if final or len(self.buf) > MAX_GAP_CHARS:
                    self.buf = ""
                    self._emit(out, {})
                    return True
                return False
            if len(self.buf) > self.max_args_chars:                  # a JSON object that never closes: not a call
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
                return False
            if final:                                                # the reply ended inside the arguments: text, never run
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
            return False
        raw, self.buf = self.buf[:end].strip(), self.buf[end:]
        try:
            args = json.loads(raw)
        except ValueError:
            args = None
        if not isinstance(args, dict):
            self._call_text += raw
            self._abort(out)
            return True
        self._emit(out, args)
        return True

    def _emit(self, out: list, args: dict) -> None:
        out.append(("content", call_text(self.name.strip(), args)))
        self.calls += 1
        self.state, self.name, self._call_text = "text", "", ""

    def _step_array(self, out: list, final: bool) -> bool:
        end = _scan_balanced(self.buf, "[", "]")
        if end == -2 or (end == -1 and final):
            self._call_text += self.buf
            self.buf = ""
            self._abort(out)
            return False
        if end == -1:
            if len(self.buf) > self.max_args_chars:
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
            return False
        raw, self.buf = self.buf[:end].strip(), self.buf[end:]
        try:
            items = json.loads(raw)
        except ValueError:
            items = None
        if not isinstance(items, list) or not items or not all(isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("arguments", {}), (dict, str)) for x in items):
            self._call_text += raw
            self._abort(out)
            return True
        for x in items:
            args = x.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = None
                if not isinstance(args, dict):
                    continue
            out.append(("content", call_text(x["name"].strip(), args)))
            self.calls += 1
        self.state, self.name, self._call_text = "text", "", ""
        return True

    def _flush(self, out: list) -> None:
        """The reply ended: what is held goes out as what it is.  An open call has been settled by _step with final=True; text and thinking pass."""
        if self.buf:
            kind = "reasoning" if self.state == "think" else "content"
            out.append((kind, self.buf))
            self.buf = ""
        self.state = "text" if self.state != "think" else "think"


class NemochonkOutputParser(OutputParser):
    """OutputParser for NemoChonk: the model's [THINK] / [TOOL_CALLS] text is read through NemochonkDialect
    as the <think> / <tool_call> forms OutputParser reads (serve/dsml.py's pattern)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        thinking = kwargs.get("thinking", args[0] if args else True)
        self.nemo = NemochonkDialect(thinking=bool(thinking))

    def feed(self, delta: str):
        # one channel chunk at a time through the parser.  An empty delta still reaches the parser:
        # its finish() drives the end of a held call through feed("").
        out = []
        for kind, chunk in self.nemo.feed_channels(delta):
            out += super().feed(self.nemo._render([(kind, chunk)]))
        if not out and not delta:
            out += super().feed("")
        return out

    def finish(self, reason: str | None = None):
        out = []
        for kind, chunk in self.nemo.feed_channels("", final=True):
            out += super().feed(self.nemo._render([(kind, chunk)], final=True))
        return out + super().finish(reason)

    @property
    def clean(self) -> bool:
        """No tag is held back anywhere: a clean point to stop the thinking at."""
        return not getattr(self, "buf", "") and not self.nemo.held


def to_nemochonk_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in NemoChonk's: `<tool_call>\\n<function=NAME>\\n` -> `[TOOL_CALLS]NAME[ARGS]`."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALLS + ((m.group(1) + ARGS) if m.group(1) else "")


# --- Pictures.  Unlike the models serve encodes through its own vision daemon (strata-vision embeddings
# over GENI), the standalone NemoChonk engine encodes pictures itself: it is started with --mmproj <the
# Pixtral projector> (its INFO line then says images=1), the chat template writes one [IMG] placeholder per
# picture (token id 10 in the real vocabulary; a single trailing image of a user turn moves to the front of
# the turn, in the GGUF template itself), and serve sends one `image=<path>` key per picture, in prompt
# order, on the GEN line; the engine reads each file, encodes it and expands that placeholder in place
# (nc_main.cpp's --serve loop; Strata feat 99ba8478b "wire Pixtral mmproj vision through serve").  What is
# wired here is only the file side: the picture files of one request and their protocol spelling.  Ported
# from Strata's nemochonk_kind.py (feat b28d3f708), which delegates the writing to hy4_kind.write_images.
IMG = "[IMG]"
NO_IMAGES_REPLY = ("this NemoChonk engine was started without a Pixtral mmproj vision projector "
                   "(--mmproj PATH), so it cannot read images")


def encode_image_path(path) -> str:
    """A file path as the protocol's `image=` value: percent as %25, spaces as %20 (the engine decodes both)."""
    return str(path).replace("%", "%25").replace(" ", "%20")


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """The picture files of one request, in prompt order, for the engine to read: each source (a data: URL,
    an http(s) URL, a local path, or bytes already fetched) is read by `load`, made one of the formats the
    engine decodes (JPEG, PNG, BMP, GIF: `normalize`, which turns an EXIF-rotated JPEG upright and converts
    WebP and the rest to PNG) and written under a unique per-request name (`<hash>-<nonce>-<idx>.<ext>`) so
    one request's cleanup never unlinks a follow-up request's copy of the same picture in multi-turn chat.
    Returns the paths; the caller deletes them when the request ends.  A source that cannot be read is a
    ValueError (a 400 that says so), and files already written for this request are removed."""
    import hashlib
    import secrets
    import tempfile
    from pathlib import Path
    base = Path(folder) if folder else Path(tempfile.gettempdir()) / "xemaya-nemochonk-images"
    base.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(6)
    out: list[str] = []
    try:
        for idx, src in enumerate(sources):
            if cancel is not None and cancel.is_set():
                raise ValueError("the request was cancelled")
            data = normalize(src if isinstance(src, bytes) else load(src))
            ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if data[:3] == b"\xff\xd8\xff" \
                else ".bmp" if data[:2] == b"BM" else ".gif" if data[:3] == b"GIF" else ".img"
            p = base / f"{hashlib.sha256(data).hexdigest()[:24]}-{nonce}-{idx}{ext}"
            p.write_bytes(data)
            out.append(str(p))
    except Exception:
        for p in out:
            Path(p).unlink(missing_ok=True)
        raise
    return out


# The template's reasoning levels (nemochonk-chat_template.jinja: low, high or max; thinking off has no
# [MODEL_SETTINGS] block - ChatTemplate renders that, frontend.py): a client's words -> the template's.
# Strata's dialect table: medium is high, xhigh is max.
NEMOCHONK_EFFORT = {"none": None, "off": None, "minimal": "low", "disabled": None, "false": None,
                    "low": "low", "medium": "high", "high": "high",
                    "xhigh": "max", "max": "max", "maximum": "max"}
