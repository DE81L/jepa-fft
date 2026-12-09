"""coder_server: opencode's OpenAI requests in MiniCPM5's own template, its XML calls back as tool_calls typed by the
tools' schemas, the text streamed until the first call and the calls after it, through a real HTTP round trip on a
stand-in model, and the real template rendering a history with a call in it as the model reads one. Every reply
carries its usage (a last chunk only when the stream asks); the smoke's tools stay inside the folder and its calls are
checked against their tools; the smoke passes a model that calls and answers, and fails one whose calls are invalid or
that never calls."""
from __future__ import annotations

import http.client
import json
import sys
import threading
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import coder_server as S  # noqa: E402
from test_bwrap_box import needs_box  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "line": {"type": "integer"}, "dry": {"type": "boolean"}, "text": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}}]
REPLY = ('I will fix it.\n<function name="edit"><param name="path">a.py</param><param name="line">3</param>'
         '<param name="dry">false</param><param name="text"><![CDATA[def f(x):\n    return x < 2 & 1]]></param>'
         '</function>\n<function name="read"><param name="path">b &amp; c.py</param></function>')


def test_calls_are_parsed_and_typed_by_the_tools_schema():
    content, calls = S.parse_calls(REPLY, TOOLS)
    assert content == "I will fix it." and [c["function"]["name"] for c in calls] == ["edit", "read"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "a.py", "line": 3, "dry": False,
                                                             "text": "def f(x):\n    return x < 2 & 1"}
    assert json.loads(calls[1]["function"]["arguments"]) == {"path": "b & c.py"}     # entities read back
    cut = S.parse_calls('<function name="read"><param name="path">x.py</param>', TOOLS)  # the allowance ran out
    assert json.loads(cut[1][0]["function"]["arguments"]) == {"path": "x.py"}
    assert S.parse_calls("Just an answer.", TOOLS) == ("Just an answer.", [])


def test_history_maps_to_the_templates_shape():
    got = S.template_messages([
        {"role": "user", "content": [{"type": "text", "text": "fix "}, {"type": "text", "text": "a.py"}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                               "function": {"name": "read", "arguments": '{"path": "a.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "def f(): pass"}])
    assert got[0] == {"role": "user", "content": "fix a.py"}
    assert got[1]["tool_calls"] == [{"function": {"name": "read", "arguments": {"path": "a.py"}}}]
    assert got[2] == {"role": "tool", "content": "def f(): pass"}


def test_the_text_streams_until_the_first_call_and_the_calls_come_after():
    sent = []
    message = S.answer(iter(REPLY), TOOLS, lambda delta, finish: sent.append((delta, finish)))   # a character a piece
    text = "".join(d.get("content", "") for d, _ in sent)
    assert text.strip() == "I will fix it." and "<func" not in text
    assert [d["tool_calls"][0]["function"]["name"] for d, _ in sent if "tool_calls" in d] == ["edit", "read"]
    assert sent[-1] == ({}, "tool_calls") and message["content"] == "I will fix it."
    plain = []
    S.answer(iter("No tools needed: 4 < 5."), TOOLS, lambda d, f: plain.append((d, f)))
    assert "".join(d.get("content", "") for d, _ in plain) == "No tools needed: 4 < 5." and plain[-1][1] == "stop"


class Tok:
    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, enable_thinking):
        return json.dumps([messages, tools])

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [len(text)]}


def serve(pieces_of):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.handler(Tok(), pieces_of))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def post(port, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    return resp.status, resp.read().decode()


def test_an_http_round_trip_streams_chunks_and_answers_whole():
    asked = []
    httpd = serve(lambda ids, n: (asked.append((ids, n)) or iter([REPLY[:20], REPLY[20:]])))
    try:
        port = httpd.server_address[1]
        body = {"messages": [{"role": "user", "content": "fix a.py"}], "tools": TOOLS, "max_tokens": 99999}
        status, raw = post(port, {**body, "stream": True})
        chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        assert status == 200 and raw.rstrip().endswith("data: [DONE]") and asked[0][1] == S.MAX_TOKENS
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        status, whole = post(port, body)
        msg = json.loads(whole)["choices"][0]
        assert msg["finish_reason"] == "tool_calls" and len(msg["message"]["tool_calls"]) == 2
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/v1/models")
        assert json.loads(conn.getresponse().read())["data"][0]["id"] == "minicpm5-2b"
    finally:
        httpd.shutdown()


def test_the_reaper_stops_an_idle_server_and_a_request_resets_its_clock():
    import time

    last = {"t": time.monotonic()}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.handler(Tok(), lambda ids, n: iter(["ok"]), last=last))
    done = threading.Event()
    threading.Thread(target=lambda: (httpd.serve_forever(), done.set()), daemon=True).start()
    try:
        time.sleep(0.2)
        before = last["t"]
        post(httpd.server_address[1], {"messages": [{"role": "user", "content": "hi"}]})
        assert last["t"] > before                                          # a request is activity
        threading.Thread(target=S.reaper, args=(httpd, last, 0.3, 0.05), daemon=True).start()
        assert done.wait(5)                                                # idle past 0.3 s: the server stops
    finally:
        last["stop"] = True
        httpd.server_close()


def test_the_models_own_template_renders_a_call_and_its_result_as_it_was_trained():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("openbmb/MiniCPM5-2B", local_files_only=True,
                                                         trust_remote_code=True)
    except OSError:
        pytest.skip("MiniCPM5-2B's tokenizer is not cached here")
    history = [{"role": "user", "content": "fix a.py"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                   "name": "edit", "arguments": json.dumps({"path": "a.py", "text": "x < 1\ny"})}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    text = tok.apply_chat_template(S.template_messages(history), tools=TOOLS, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    assert '<function name="edit"><param name="path">a.py</param><param name="text"><![CDATA[x < 1\ny]]></param>' in text
    assert "<tool_response>\nok\n</tool_response>" in text and '"name": "read"' in text
    assert S.prompt_ids(tok, history, TOOLS) == tok(text, add_special_tokens=False)["input_ids"]


def test_a_call_in_its_wrapper_streams_no_wrapper_and_is_parsed():
    """With --special the template's wrapper comes through as text: it must neither reach the client as content nor
    hide the call (the 11-16 smoke)."""
    reply = ('<tool_call><function name="read"><param name="path">a.py</param></function></tool_call>')
    sent = []
    message = S.answer(iter(reply), TOOLS, lambda d, f: sent.append((d, f)))     # a character a piece
    assert "".join(d.get("content", "") for d, _ in sent) == "" and message["content"] is None
    assert [d["tool_calls"][0]["function"]["name"] for d, _ in sent if "tool_calls" in d] == ["read"]
    assert sent[-1] == ({}, "tool_calls")
    assert S.parse_calls("Let me look.\n" + reply, TOOLS)[0] == "Let me look."


def test_the_server_renders_special_tokens_and_is_otherwise_agent_ggufs():
    launch = SimpleNamespace(model="gguf:runs/minicpm5-gguf/m.gguf", tools="runs/dory", port=8094,
                             spec_type="draft-dspark", draft="runs/minicpm5-gguf/d.gguf", draft_n_max=7)
    argv = S.server_argv(launch, 4096)
    assert argv[-1] == "--special" and argv[:-1] == S.AG.server_argv(launch, 4096)


def test_the_servers_launch_is_under_the_parent_death_kill_and_renders_special_tokens(monkeypatch):
    """The re-check's SHOULD 5: pins the launch wrap at coder_server's own call site, with --special."""
    import shutil

    from test_agent_gguf import Launched, free_port, stand_in_launch

    captured: dict = {}
    stand_in_launch(monkeypatch, captured)
    monkeypatch.setattr(S.C, "exit_on_signals", lambda: None)        # pytest's own signals stay as they are
    with pytest.raises(Launched):
        S.main(["--serve", "--no-claim", "--port", "0", "--backend-port", str(free_port())])
    argv = captured["argv"]
    assert argv[-1] == "--special" and "--port" in argv
    if shutil.which("setpriv"):
        assert argv[:4] == ["setpriv", "--pdeathsig", "KILL", "--"]


def test_the_server_claims_the_gpu_before_its_launch_and_lets_go_after(monkeypatch, tmp_path):
    """The opencode route holds the card as the coder app does: the claim stands when llama-server starts, goes on any
    way out, and a refused claim starts nothing."""
    import threading

    from test_agent_gguf import Launched, free_port, stand_in_launch

    state = tmp_path / "agent"
    state.mkdir()
    monkeypatch.setattr(S.C, "agent_state", lambda config=None: state)
    monkeypatch.setattr(S.C, "exit_on_signals", lambda: None)
    monkeypatch.setattr(S.C, "gpu_free_mib", lambda: None)

    def agent(answer):                                    # the relay agent's half, as the app sees it
        def run():
            for _ in range(500):
                try:
                    pid = json.loads((state / "claim.json").read_text())["pid"]
                    (state / "claim-ack.json").write_text(json.dumps({"pid": pid, **answer}))
                    return
                except (OSError, ValueError, KeyError):
                    threading.Event().wait(0.01)
        threading.Thread(target=run, daemon=True).start()

    captured: dict = {}
    stand_in_launch(monkeypatch, captured)
    import dory_llamacpp
    launch = dory_llamacpp.serving

    def serving(*a, **kw):
        captured["claimed_at_launch"] = (state / "claim.json").exists()
        return launch(*a, **kw)
    monkeypatch.setattr(dory_llamacpp, "serving", serving)
    agent({"granted": True, "cut": None})
    with pytest.raises(Launched):
        S.main(["--serve", "--port", "0", "--backend-port", str(free_port())])
    claim = json.loads((state / "claim-ack.json").read_text())
    assert captured["claimed_at_launch"] and claim["granted"] and not (state / "claim.json").exists()
    captured.clear()
    agent({"granted": False, "reason": "your own chat session holds the GPU"})
    with pytest.raises(SystemExit, match="your own chat"):
        S.main(["--serve", "--port", "0", "--backend-port", str(free_port())])
    assert "argv" not in captured and not (state / "claim.json").exists(), "refused: nothing launched, nothing held"


def test_the_templates_call_markers_are_special_tokens():
    """Why --special: llama-server leaves special tokens out of its text, and these are the call's markers."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("openbmb/MiniCPM5-2B", local_files_only=True,
                                                         trust_remote_code=True)
    except OSError:
        pytest.skip("MiniCPM5-2B's tokenizer is not cached here")
    special = {t.content for t in tok.added_tokens_decoder.values() if t.special}
    assert {"<function", "</function>", "<param", "</param>", "<tool_call>", "</tool_call>"} <= special


def test_every_reply_carries_its_usage_and_a_stream_only_when_it_asks():
    httpd = serve(lambda ids, n: iter(["Just ", "an answer."]))
    try:
        port, body = httpd.server_address[1], {"messages": [{"role": "user", "content": "hi"}]}
        whole = json.loads(post(port, body)[1])
        assert whole["usage"] == {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}   # Tok's one token
        _, raw = post(port, {**body, "stream": True, "stream_options": {"include_usage": True}})
        chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["total_tokens"] == 2
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop" and raw.rstrip().endswith("data: [DONE]")
        _, raw = post(port, {**body, "stream": True})
        assert '"usage"' not in raw
    finally:
        httpd.shutdown()


def test_the_smokes_files_stay_in_the_folder_and_calls_are_checked_against_their_tools(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    read = lambda path: S.run_tool({"function": {"name": "read", "arguments": json.dumps({"filePath": path})}}, tmp_path)
    assert read("a.py") == "x = 1\n" and read(str(tmp_path / "a.py")) == "x = 1\n"
    assert "outside the project" in read("/etc/hostname") and "outside the project" in read("../a.py")
    edit = {"function": {"name": "edit", "arguments": json.dumps({"filePath": "a.py", "oldString": "1",
                                                                  "newString": "2"})}}
    assert S.run_tool(edit, tmp_path).startswith("edited") and (tmp_path / "a.py").read_text() == "x = 2\n"
    assert "exactly once" in S.run_tool(edit, tmp_path)                      # the old text is gone
    valid = lambda name, args: S.call_valid({"function": {"name": name, "arguments": args}}, S.SMOKE_TOOLS)
    assert valid("read", '{"filePath": "a.py"}') and not valid("read", '{"path": "a.py"}')
    assert not valid("patch", '{"filePath": "a.py"}') and not valid("read", "a.py")


def test_the_file_tools_take_the_boxs_path_as_bash_sees_it(tmp_path):
    """The 11-16 re-run: bash ran in the box (the folder at /work) while the file tools refused /work, and half its
    replies went on finding the folder. Both families now agree; a path that only starts like /work is not it."""
    (tmp_path / "a.py").write_text("x = 1\n")
    call = lambda name, **kw: S.run_tool({"function": {"name": name, "arguments": json.dumps(kw)}}, tmp_path)
    assert call("read", filePath="/work/a.py") == "x = 1\n" and call("read", filePath="a.py") == "x = 1\n"
    assert call("edit", filePath="/work/a.py", oldString="1", newString="2") == "edited /work/a.py"   # as given
    assert (tmp_path / "a.py").read_text() == "x = 2\n"
    assert "outside the project" in call("read", filePath="/workshop/a.py")
    assert S.SMOKE_SYSTEM.format(folder=S.B.BOX).count("/work") == 1


class Scripted:
    """A stand-in model answering turn by turn, its whole reply as the proxy's one piece."""

    def __init__(self, *replies: str) -> None:
        self.replies, self.n = replies, 0

    def __call__(self, ids, n):
        self.n += 1
        return iter([self.replies[min(self.n, len(self.replies)) - 1]])


FIX = ('<function name="edit"><param name="filePath">calc.py</param><param name="oldString">a - b</param>'
       '<param name="newString">a + b</param></function>')
RUN = '<function name="bash"><param name="command">python3 -m unittest test_calc</param></function>'


def _smoke(model) -> dict:
    httpd = serve(model)
    try:
        return S.smoke(httpd.server_address[1], wait=60)
    finally:
        httpd.shutdown()


@needs_box
def test_the_smoke_passes_a_model_that_calls_and_answers_and_fails_bad_or_absent_calls():
    rec = _smoke(Scripted(FIX, RUN, "Fixed add()."))
    assert rec["ok"] and rec["tests_pass_after"] and not rec["tests_changed"] and rec["round_trips"] == 2
    assert [r["finish"] for r in rec["replies"]] == ["tool_calls", "tool_calls", "stop"] and rec["cracks"] == []
    assert rec["every_reply_has_usage"] and rec["totals"]["replies"] == 3
    assert rec["replies"][1]["calls"][0]["result"].startswith("exit code 0")       # the tests ran, and passed
    bad = _smoke(Scripted('<function name="patch"><param name="diff">x</param></function>', "Done."))
    assert not bad["ok"] and not bad["every_call_valid"] and bad["round_trips"] == 1
    never = _smoke(Scripted("I would change calc.py."))
    assert not never["ok"] and never["round_trips"] == 0 and not never["tests_pass_after"]
    assert {c["cell"] for c in never["cracks"]} == {"tests_pass_after"}
    lost = '<function name="read"><param name="filePath">/tmp/elsewhere/calc.py</param></function>'
    wandered = _smoke(Scripted(lost, FIX, RUN, "Fixed add()."))
    assert wandered["ok"] and [c for c in wandered["cracks"] if c["cell"] == "tool_errors"][0]["number"] == 1
