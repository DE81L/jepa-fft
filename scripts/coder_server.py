#!/usr/bin/env python3
"""The coder for opencode: an OpenAI-compatible ``/v1/chat/completions`` with tools, in front of decision 119's runtime
(MiniCPM5-2B q8_0 + the DSpark drafter on the fork's llama-server). `docs/plan/opencode-scope.md`, "The stack".

opencode sends the whole conversation and its tools as OpenAI JSON and acts on ``tool_calls``. MiniCPM5 calls a tool as
XML (``<function name="..."><param name="...">value</param></function>``, CDATA for a value with ``<``, ``&`` or a
newline) and reads tool results as ``<tool_response>`` user turns, all through its own chat template. So this proxy:
- renders the conversation with the model's template through the HF tokenizer (an assistant turn's ``arguments``
  turned back into the dict the template iterates), thinking off;
- sends the ids to ``/completion`` greedy, the prompt cache kept, since each request extends the last;
- streams the text back as it comes and holds it from the first ``<function`` on, then parses the calls into
  ``tool_calls`` with arguments typed by each tool's schema, and ends with ``finish_reason: tool_calls``.
llama-server's own tool calling is not used: whether it reads this format is unverified, and a history must render
as the model was trained on. Every reply carries its ``usage`` (the prompt's tokens and the reply's, by the model's
tokenizer), in the response or, when the client asks with ``stream_options.include_usage``, in a last chunk, so the
client can show each reply's tokens.

``--smoke <json>`` is the relay's check with no opencode: a scripted client in opencode's shape (its tool names and
camelCase parameters, streamed requests that resend the history) works the coder app's broken folder through the
proxy, acting on each call (bash in the bwrap box, files only under the folder) until the model answers without one.

    .venv/bin/python scripts/coder_server.py --serve --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf \\
        --spec-type draft-dspark --draft runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf --port 8095
"""
from __future__ import annotations

import argparse
import html
import http.client
import json
import re
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import agent_gguf as AG  # noqa: E402  the launch, the greedy body, the end-of-turn stops
import bwrap_box as B  # noqa: E402  the smoke's bash tool runs in the box
import coder_app as C  # noqa: E402  the smoke's folder and task, one for both routes
import toolagent as T  # noqa: E402  the box's shell environment

CALL = re.compile(r'<function\s+name="([^"]+)"\s*>(.*?)(?:</function>|\Z)', re.DOTALL)
PARAM = re.compile(r'<param\s+name="([^"]+)"\s*>(?:<!\[CDATA\[(.*?)\]\]>|(.*?))</param>', re.DOTALL)
OPEN = "<function"
# What a call may open with: the call itself, or the template's wrapper around it. Both are SPECIAL tokens in
# MiniCPM5's vocabulary (ids 2, 18-21), which llama-server leaves out of its text unless started with --special: the
# 11-16 smoke's call came back as ' name="bash"> name="command"><![CDATA[...]]>' and parsed as no call at all.
OPENERS = ("<tool_call>", OPEN)
WRAPPERS = ("<tool_call>", "</tool_call>")
MAX_TOKENS = 4096


def first_open(text: str) -> int:
    """Where the reply's first call begins (its wrapper or the call), or -1."""
    found = [i for i in (text.find(o) for o in OPENERS) if i >= 0]
    return min(found) if found else -1


def server_argv(launch, max_tokens: int) -> list[str]:
    """agent_gguf's one-slot launch with special tokens rendered: the template's call markers are special tokens,
    so without --special the proxy never sees a call. Only here: the agent's own protocol is markdown blocks, and its
    measured runs went without it."""
    return AG.server_argv(launch, max_tokens) + ["--special"]


def typed(value: str, schema: dict | None) -> object:
    """A parameter's text as the type its JSON schema names: the template writes every value as text."""
    kind = (schema or {}).get("type")
    try:
        if kind == "integer":
            return int(value.strip())
        if kind == "number":
            return float(value.strip())
        if kind == "boolean":
            return value.strip().lower() in ("true", "1", "yes")
        if kind in ("object", "array"):
            return json.loads(value)
    except (ValueError, json.JSONDecodeError):
        pass
    return value


def parse_calls(text: str, tools: list[dict]) -> tuple[str, list[dict]]:
    """The reply's text before its first call, and its calls as OpenAI ``tool_calls``. A call cut before its
    ``</function>`` (the allowance ran out) is still read, so far as its params are complete."""
    schemas = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {}
               for t in tools if t.get("type", "function") == "function"}
    calls = []
    for m in CALL.finditer(text):
        name, args = m.group(1), {}
        for p in PARAM.finditer(m.group(2)):
            raw = p.group(2) if p.group(2) is not None else html.unescape(p.group(3))
            args[p.group(1)] = typed(raw, schemas.get(name, {}).get(p.group(1)))
        calls.append({"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    cut = first_open(text) if calls else -1
    content = text if cut < 0 else text[:cut]
    for w in WRAPPERS:
        content = content.replace(w, "")
    return content.strip(), calls


def template_messages(messages: list[dict]) -> list[dict]:
    """OpenAI messages in the shape MiniCPM5's template reads: text content as a string, an assistant's
    ``tool_calls`` with their ``arguments`` as the dict it iterates, a tool result as a ``tool`` turn."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        row = {"role": m["role"], "content": content or ""}
        if m.get("tool_calls"):
            row["tool_calls"] = [{"function": {"name": c["function"]["name"],
                                               "arguments": _args(c["function"].get("arguments"))}}
                                 for c in m["tool_calls"]]
        out.append(row)
    return out


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


def prompt_ids(tok, messages: list[dict], tools: list[dict]) -> list[int]:
    """The request as the model's own template renders it, thinking off, as token ids."""
    text = tok.apply_chat_template(template_messages(messages), tools=tools or None, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def answer(pieces, tools: list[dict], send) -> dict:
    """Stream a reply's text to ``send`` until its first call, then its calls. ``pieces`` yields the model's text as it
    comes; ``send(delta, finish)`` writes one chunk. Returns the whole message, as a non-streamed reply gives it."""
    text, shown = "", 0
    longest = max(len(o) for o in OPENERS)
    for piece in pieces:
        text += piece
        held = first_open(text)
        tail = text if held < 0 else text[:held]
        if held < 0:                                   # a partial "<funct" or "<tool_c" may still become a call
            tail = text[:max(shown, len(text) - longest)]
        if len(tail) > shown:
            send({"content": tail[shown:]}, None)
            shown = len(tail)
    content, calls = parse_calls(text, tools)
    if not calls and len(text) > shown:               # what the held-back tail turned out to be: text, not a call
        send({"content": text[shown:]}, None)
    for i, c in enumerate(calls):
        send({"tool_calls": [{"index": i, **c}]}, None)
    send({}, "tool_calls" if calls else "stop")
    return {"role": "assistant", "content": content or None, **({"tool_calls": calls} if calls else {})}


def backend_pieces(port: int, ids: list[int], n_predict: int, timeout: float, served: dict | None = None):
    """The model's reply from llama-server, streamed: greedy, slot 0, the prompt cache kept. ``served`` totals what the
    last event says the server timed (`agent_gguf.SERVED`): the decode rate and whether the drafter drafted."""
    body = {"prompt": ids, "n_predict": n_predict, "stop": AG.STOPS, "cache_prompt": True, "id_slot": 0,
            "stream": True, **AG.GREEDY}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/completion", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"llama-server answered {resp.status}")
        for raw in resp:
            line = raw.strip()
            if line.startswith(b"data:"):
                ev = json.loads(line[5:].strip())
                yield ev.get("content") or ""
                if ev.get("stop"):
                    if served is not None:
                        served["replies"] = served.get("replies", 0) + 1
                        for key in AG.SERVED[1:]:
                            served[key] = served.get(key, 0) + float((ev.get("timings") or {}).get(key) or 0)
                    return
    finally:
        conn.close()


def reaper(httpd, last: dict, idle_s: float, every_s: float = 30.0) -> None:
    """Shut the server down once no request has come for ``idle_s``, so the GPU goes back to the research queue
    (the relay verb's own end; the chat verb's reaper does the same for the assistant)."""
    while not last.get("stop"):
        time.sleep(every_s)
        if time.monotonic() - last["t"] > idle_s:
            print(f"[coder-server] idle {idle_s / 60:.0f} min: stopping", flush=True)
            httpd.shutdown()
            return


def handler(tok, pieces_of, model: str = "minicpm5-2b", max_tokens: int = MAX_TOKENS, last: dict | None = None):
    """The HTTP handler: ``pieces_of(ids, n_predict)`` is the model (llama-server, or a stand-in in the tests);
    ``last["t"]`` is stamped on every request, for the idle reaper."""
    last = last if last is not None else {"t": time.monotonic()}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle_one_request(self):
            last["t"] = time.monotonic()
            super().handle_one_request()
            last["t"] = time.monotonic()                   # a long reply counts as activity to its end

        def log_message(self, fmt, *a):            # requests carry the user's code: never logged
            pass

        def reply_json(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self.reply_json(200, {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "jepa"}]})
            else:
                self.reply_json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.reply_json(404, {"error": {"message": "not found"}})
                return
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            tools = req.get("tools") or []
            ids = prompt_ids(tok, req.get("messages") or [], tools)
            n = min(int(req.get("max_tokens") or req.get("max_completion_tokens") or max_tokens), max_tokens)
            cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
            frame = {"id": cid, "created": created, "model": model}
            said: list[str] = []

            def pieces():
                for piece in pieces_of(ids, n):
                    said.append(piece)
                    yield piece

            def usage() -> dict:
                done = len(tok("".join(said), add_special_tokens=False)["input_ids"])
                return {"prompt_tokens": len(ids), "completion_tokens": done, "total_tokens": len(ids) + done}

            if not req.get("stream"):
                message = answer(pieces(), tools, lambda d, f: None)
                finish = "tool_calls" if message.get("tool_calls") else "stop"
                self.reply_json(200, {**frame, "object": "chat.completion", "usage": usage(),
                                      "choices": [{"index": 0, "message": message, "finish_reason": finish}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(delta: dict, finish) -> None:
                chunk = {**frame, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()

            send({"role": "assistant"}, None)
            answer(pieces(), tools, send)
            if (req.get("stream_options") or {}).get("include_usage"):   # OpenAI's last chunk: no choices, the usage
                last_chunk = {**frame, "object": "chat.completion.chunk", "choices": [], "usage": usage()}
                self.wfile.write(b"data: " + json.dumps(last_chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

    return Handler


def _tool(name: str, about: str, params: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
        "required": list(params)}}}


SMOKE_TOOLS = [                               # opencode's shape (its names, camelCase parameters), not its own text
    _tool("bash", "Run a shell command in the project folder and return its output.", {"command": "The command"}),
    _tool("read", "Read a file.", {"filePath": "The file's path"}),
    _tool("edit", "Replace the one exact occurrence of oldString with newString in a file.",
          {"filePath": "The file's path", "oldString": "The text to replace", "newString": "The text to put there"}),
    _tool("write", "Write a whole file.", {"filePath": "The file's path", "content": "The file's text"}),
]
# The project's path as BOTH tool families see it: bash runs in the box, where the folder is mounted at /work, so the
# file tools take /work paths too (and relative ones). The 11-16 re-run named the host's temp path instead: bash could
# not cd there, the file tools refused /work, and 6 of its 12 replies went on finding the folder.
SMOKE_SYSTEM = ("You are a coding agent. The project is in {folder}. Use the tools to look at its files, change them "
                "and run commands there. When the task is done, answer with a one-line summary and no tool call.")
SMOKE_TURNS = 12


def run_tool(call: dict, folder: Path) -> str:
    """One call as a client acts on it, inside ``folder``: bash in the box, files only under the folder; anything
    else is an error the model reads back, as opencode's own refusals are."""
    name = call["function"]["name"]
    try:
        args = json.loads(call["function"]["arguments"])
    except json.JSONDecodeError:
        return "error: the arguments are not JSON"
    if name == "bash":
        got = B.run_in_box(folder, ["bash", "-c", str(args.get("command", ""))], timeout=60, merge=True,
                           env=T.box_env())
        return f"exit code {got['returncode']}\n{got['stdout_tail'][-4000:]}"
    given = str(args.get("filePath", ""))
    if given == B.BOX or given.startswith(B.BOX + "/"):              # the box's name for the folder, as bash sees it
        given = given[len(B.BOX):].lstrip("/")
    path = (folder / given).resolve()                                 # another absolute path stays itself
    if folder.resolve() not in path.parents:
        return f"error: {given} is outside the project ({B.BOX})"
    # the path is echoed as the model gave it: the host's own path would contradict the /work it was told (the
    # claim smoke of 11-17 answered an edit of /work/calc.py with the host's temp path)
    shown = str(args.get("filePath", ""))
    if name == "read":
        return path.read_text()[:8000] if path.is_file() else f"error: no file {shown}"
    if name == "write":
        path.write_text(str(args.get("content", "")))
        return f"wrote {shown}"
    if name == "edit":
        text, old = (path.read_text() if path.is_file() else ""), str(args.get("oldString", ""))
        if not old or text.count(old) != 1:
            return "error: oldString must occur exactly once in the file"
        path.write_text(text.replace(old, str(args.get("newString", ""))))
        return f"edited {shown}"
    return f"error: there is no tool named {name}"


def call_valid(call: dict, tools: list[dict]) -> bool:
    """A call names one of the tools, and its arguments are a JSON object holding every required parameter."""
    spec = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    try:
        args = json.loads(call["function"]["arguments"])
    except json.JSONDecodeError:
        return False
    name = call["function"]["name"]
    return name in spec and isinstance(args, dict) and all(k in args for k in spec[name].get("required", []))


def stream_reply(port: int, body: dict, timeout: float) -> dict:
    """One streamed request as an OpenAI client reads it: the chunks joined into a message, with its finish, its usage,
    and whether the stream was well formed (the role first, a finish, then ``[DONE]``)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        status, raw = resp.status, resp.read().decode()
    finally:
        conn.close()
    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    content, calls, finish, usage = "", {}, None, None
    for chunk in chunks:
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content += delta.get("content") or ""
            for c in delta.get("tool_calls") or []:
                calls[c["index"]] = {k: c[k] for k in ("id", "type", "function")}   # this proxy sends a call whole
            finish = choice.get("finish_reason") or finish
    formed = (status == 200 and raw.rstrip().endswith("data: [DONE]") and bool(chunks)
              and chunks[0]["choices"][0]["delta"].get("role") == "assistant" and finish in ("stop", "tool_calls"))
    return {"content": content, "tool_calls": [calls[i] for i in sorted(calls)], "finish": finish, "usage": usage,
            "formed": formed}


def smoke(port: int, *, turns: int = SMOKE_TURNS, wait: float = C.SMOKE_WAIT, timeout: float = 900.0,
          served: dict | None = None, drafter: bool = False) -> dict:
    """The relay's check of the proxy with no opencode: the coder app's broken folder and task, worked through the
    proxy by a client in opencode's shape until the model answers without a call (or ``turns`` replies, or ``wait``
    seconds). It passes when every stream is well formed and carries its usage, a call's result went back and was
    answered (one round trip at least), and every call is valid for its tool, with the after-check shown both ways
    first (`coder_app.checks_both_ways`). Whether the model fixed the tests is read beside the pass, as with the app."""
    fails, passes = C.checks_both_ways()
    with tempfile.TemporaryDirectory(prefix="coder-server-smoke-") as tmp:
        folder = Path(tmp)
        for name, text in C.FIXTURE.items():
            (folder / name).write_text(text)
        messages = [{"role": "system", "content": SMOKE_SYSTEM.format(folder=B.BOX)},
                    {"role": "user", "content": C.SMOKE_TASK}]
        replies, t0 = [], time.monotonic()
        while len(replies) < turns and time.monotonic() - t0 < wait:
            t1 = time.monotonic()
            got = stream_reply(port, {"model": "minicpm5-2b", "messages": messages, "tools": SMOKE_TOOLS,
                                      "stream": True, "stream_options": {"include_usage": True}}, timeout)
            got.update(seconds=round(time.monotonic() - t1, 2),
                       valid=[call_valid(c, SMOKE_TOOLS) for c in got["tool_calls"]])
            replies.append(got)
            if got["finish"] != "tool_calls" or not got["tool_calls"]:
                break
            messages.append({"role": "assistant", "content": got["content"] or None, "tool_calls": got["tool_calls"]})
            got["results"] = [run_tool(c, folder) for c in got["tool_calls"]]
            messages += [{"role": "tool", "tool_call_id": c["id"], "content": r}
                         for c, r in zip(got["tool_calls"], got["results"])]
        fixed = C.tests_pass(folder)
        tests_changed = (folder / "test_calc.py").read_text() != C.FIXTURE["test_calc.py"]
    served = dict(served or {})
    rows = [{"seconds": r["seconds"], "prompt_tokens": (r["usage"] or {}).get("prompt_tokens"),
             "tokens": (r["usage"] or {}).get("completion_tokens"), "finish": r["finish"], "formed": r["formed"],
             "calls": [{"name": c["function"]["name"], "arguments": c["function"]["arguments"], "valid": v,
                        "result": res[-600:]}
                       for c, v, res in zip(r["tool_calls"], r["valid"], r.get("results") or [""] * len(r["valid"]))],
             "text": r["content"][:300]} for r in replies]
    rec = {"task": C.SMOKE_TASK, "tools": [t["function"]["name"] for t in SMOKE_TOOLS],
           "control_tests_fail_as_given": fails, "control_tests_pass_with_the_fix": passes, "replies": rows,
           "totals": {"replies": len(rows), "seconds": round(sum(r["seconds"] for r in rows), 1),
                      "tokens": sum(r["tokens"] or 0 for r in rows)},
           "wall_s": round(time.monotonic() - t0, 1),
           "round_trips": max(len(rows) - 1, 0),          # each reply after the first answered the calls' results
           "ended_with_answer": bool(rows) and rows[-1]["finish"] == "stop",
           "every_stream_formed": bool(rows) and all(r["formed"] for r in rows),
           "every_reply_has_usage": bool(rows) and all(r["tokens"] is not None for r in rows),
           "every_call_valid": all(c["valid"] for r in rows for c in r["calls"]),
           "tests_pass_after": fixed, "tests_changed": tests_changed, "served": served, "drafter_expected": drafter,
           "decode_tok_s": round(1000 * served["predicted_n"] / served["predicted_ms"], 1)
           if served.get("predicted_ms") else None,
           "draft_accepted": round(served["draft_n_accepted"] / served["draft_n"], 3) if served.get("draft_n") else None}
    rec["ok"] = bool(fails and passes and rec["every_stream_formed"] and rec["every_reply_has_usage"]
                     and rec["round_trips"] >= 1 and rec["every_call_valid"])
    rec["cracks"] = smoke_cracks(rec)
    return rec


def smoke_cracks(rec: dict) -> list[dict]:
    """What the smoke saw beside its pass that is worth a look: the cell, its number, what was expected, the cheapest
    probe and its cost."""
    out = []
    if not rec["tests_pass_after"]:
        out.append({"cell": "tests_pass_after", "number": False, "expected": True,
                    "probe": "read the replies' calls: where a 2B lost the thread in opencode's tool shape",
                    "cost": "CPU"})
    errors = sum(1 for r in rec["replies"] for c in r["calls"]
                 if c.get("result", "").startswith("error:") or "No such file or directory" in c.get("result", ""))
    if errors:
        out.append({"cell": "tool_errors", "number": errors, "expected": 0,
                    "probe": "read the failed calls: the model's path or arguments, or the client's tools", "cost": "CPU"})
    if rec["tests_changed"]:
        out.append({"cell": "tests_changed", "number": True, "expected": False,
                    "probe": "read the write or edit that touched test_calc.py", "cost": "CPU"})
    if not rec["ended_with_answer"]:
        out.append({"cell": "ended_with_answer", "number": False, "expected": True,
                    "probe": "read the last replies: a loop of calls, or no call and no answer", "cost": "CPU"})
    if rec["drafter_expected"] and rec["draft_accepted"] is None:
        out.append({"cell": "draft_accepted", "number": None, "expected": "the drafter's counters",
                    "probe": "llama-server's streamed last event: does it carry timings with draft_n?", "cost": "CPU"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8095, help="where opencode connects (127.0.0.1 only)")
    ap.add_argument("--backend-port", type=int, default=8094, help="llama-server's port")
    ap.add_argument("--serve", action="store_true", help="launch llama-server too (agent_gguf's one-slot launch)")
    ap.add_argument("--gguf", default="runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf")
    ap.add_argument("--spec-type", default="draft-dspark", choices=("", "ngram-simple", "draft-dspark"))
    ap.add_argument("--draft", default="runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf")
    ap.add_argument("--draft-n-max", type=int, default=7)
    ap.add_argument("--tools", default="runs/dory")
    ap.add_argument("--base", default="openbmb/MiniCPM5-2B")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--start-below", type=float, default=75.0)
    ap.add_argument("--idle-minutes", type=float, default=0.0, help="stop after this long without a request (0: never)")
    ap.add_argument("--smoke", default="", help="with --serve: run the scripted client once, write this JSON, and exit")
    ap.add_argument("--smoke-turns", type=int, default=SMOKE_TURNS)
    ap.add_argument("--smoke-wait", type=float, default=C.SMOKE_WAIT)
    ap.add_argument("--claim", action=argparse.BooleanOptionalAction, default=None,
                    help="with --serve: claim the GPU from the relay's research queue while serving, as the coder app "
                         "does (default: yes, except --smoke)")
    args = ap.parse_args(argv)
    if args.smoke and not args.serve:
        raise SystemExit("--smoke checks the whole route, so it launches llama-server: add --serve")
    if not args.serve:
        return run(args)
    # The person's opencode session holds the card as their coder app does (the manager's decision of 11-16, once
    # the app's claim was live): research cut and queued again first, the room waited for, and let go on any exit.
    C.exit_on_signals()
    claim = None
    try:
        if (not args.smoke) if args.claim is None else args.claim:
            claim, _, _ = C.claim_gpu(args.tools, args.backend_port, who="coder-server")
        return run(args, claim)
    finally:
        if claim is not None:
            claim.release()


def run(args, claim=None) -> int:
    """The proxy, with llama-server under it for --serve, until it stops (its reaper) or the smoke is done."""
    from transformers import AutoTokenizer

    import codegen as G

    # the cached tokenizer only, at the GGUF's revision (`codegen.REVISIONS`): a relay verb sets no HF_HUB_OFFLINE, a
    # missing file should fail at once, and a load by name would follow refs/main wherever upstream last moved it
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, local_files_only=True, **G.pinned(args.base))
    last, served = {"t": time.monotonic()}, {}
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port),
                                handler(tok, lambda ids, n: backend_pieces(args.backend_port, ids, n, args.timeout,
                                                                           served),
                                        max_tokens=args.max_tokens, last=last))
    if args.idle_minutes > 0:
        threading.Thread(target=reaper, args=(httpd, last, args.idle_minutes * 60), daemon=True).start()
    if not args.serve:
        print(f"[coder-server] on 127.0.0.1:{args.port}, llama-server expected on {args.backend_port}", flush=True)
        httpd.serve_forever()
        return 0
    import a55_simple as S1
    import dory_llamacpp as D
    import minicpm_gguf as M

    AG.refuse_a_taken_port(args.backend_port)
    launch = SimpleNamespace(model=AG.PREFIX + args.gguf, tools=args.tools, port=args.backend_port,
                             spec_type=args.spec_type, draft=args.draft, draft_n_max=args.draft_n_max,
                             start_below=args.start_below, cool_at=S1.COOL_AT, cool_to=S1.COOL_TO,
                             stop_at=S1.STOP_AT, max_wait=S1.MAX_WAIT)
    log = (ROOT / args.tools).resolve() / "coder-server-llama.log"
    with D.serving(launch, M.fork_paths(args.tools)["server"], str(ROOT / args.gguf), 1, log, {},
                   argv=AG.dies_with_us(server_argv(launch, args.max_tokens))) as proc:
        up = D.ready(args.backend_port, proc, log=log)
        print(f"[coder-server] llama-server ready in {up:.1f} s (VRAM {D.vram_mib()} MiB); opencode connects to "
              f"http://127.0.0.1:{args.port}/v1", flush=True)
        if not args.smoke:
            httpd.serve_forever()
            return 0
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            rec = smoke(args.port, turns=args.smoke_turns, wait=args.smoke_wait, timeout=args.timeout, served=served,
                        drafter=args.spec_type == "draft-dspark")
        finally:
            httpd.shutdown()
    rec.update(gguf=args.gguf, spec_type=args.spec_type, ready_s=round(up, 1))
    if claim is not None:                         # asked for (--claim): the claim's answer is part of the pass
        rec["claim"] = claim.answer
        rec["ok"] = rec["ok"] and claim.answer.get("granted") is True
    out = ROOT / args.smoke
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"[coder-server] smoke {'PASSES' if rec['ok'] else 'FAILS'}: {rec['totals']['replies']} replies, "
          f"{rec['round_trips']} round trips, {rec['totals']['seconds']} s, {rec['totals']['tokens']} tokens, "
          f"{rec['decode_tok_s']} tok/s; tests pass after {rec['tests_pass_after']} -> {out}", flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
