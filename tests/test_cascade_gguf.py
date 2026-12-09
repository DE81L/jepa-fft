"""The cascade on llama.cpp (`scripts/cascade_gguf.py`, `docs/plan/cascade-llamacpp.md`): one task down each path on a
scripted server, the stops read as the HF criteria read them, and the stream's parser on a real socket."""
from __future__ import annotations

import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import cascade_gguf as C  # noqa: E402

OPEN, CLOSE = "<think>", "</think>"
GOOD = "```python\ndef f(x):\n    return x + 1\n```\n"
BAD = "```python\ndef f(x):\n    return x - 1\n```\n"
TAIL = "This adds one to its argument, and here is a long explanation of why that is so. " * 3
TASK = {"set": "humanevalplus", "task": {"task_id": "T/1", "entry_point": "f", "prompt": "def f(x):\n    '''add one'''\n"}}


class Tok:
    """The HF tokenizer's stand-in: one id a character, the thinking tags one id each, a template that prefills the
    block when thinking is on (MiniCPM5's)."""

    def ids(self, text: str) -> list[int]:
        out, i = [], 0
        while i < len(text):
            tag = next((t for t in (OPEN, CLOSE) if text.startswith(t, i)), None)
            out.append((1 if tag == OPEN else 2) if tag else ord(text[i]) + 10)
            i += len(tag) if tag else 1
        return out

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": self.ids(text)}

    def decode(self, ids, skip_special_tokens: bool = True, **_kw) -> str:
        return "".join(OPEN if t == 1 else CLOSE if t == 2 else chr(t - 10) for t in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False) -> str:
        return "U:" + messages[-1]["content"] + "\nA:" + (OPEN + "\n" if enable_thinking else "")


class Server:
    """A scripted llama-server: a request is answered by ``script(kind, k)``'s text, one token an event, under the
    server's own stops (n_predict, a stop string, the end). It keeps every request and whether its stream was closed
    before its end, which is a cancel."""

    def __init__(self, script, *, send_ids: bool = True) -> None:
        self.tok, self.script, self.send_ids, self.calls = Tok(), script, send_ids, []
        self.seeds = {C.G.sample_seed(C.G.SAMPLE_SEED, TASK["task"]["task_id"], k): k for k in range(2, C.CAP + 1)}

    def ask(self, body: dict):
        prompt = self.tok.decode(body["prompt"])
        if "seed" in body:
            kind, k = "draw", self.seeds[body["seed"]]
        elif OPEN not in prompt:
            kind, k = "greedy", 1
        else:
            kind, k = ("thought", 0) if prompt.endswith(OPEN + "\n") else ("answer", 0)
        call = {"kind": kind, "k": k, "body": body, "prompt": prompt, "cancelled": False, "sent": 0}
        self.calls.append(call)
        return self.events(call, self.tok.ids(self.script(kind, k)))

    def events(self, call: dict, ids: list[int]):
        body, done = call["body"], False
        try:
            for n, t in enumerate(ids):
                piece = self.tok.decode([t])
                if n >= body["n_predict"] or piece in body["stop"]:
                    done = True
                    yield {"content": "", "stop": True, "stop_type": "limit" if n >= body["n_predict"] else "word",
                           "stopping_word": "" if n >= body["n_predict"] else piece, "timings": {"predicted_n": n}}
                    return
                call["sent"] = n + 1
                yield {"content": piece, "stop": False, **({"tokens": [t]} if self.send_ids else {})}
            done = True
            yield {"content": "", "stop": True, "stop_type": "eos", "timings": {"predicted_n": len(ids)}}
        finally:
            call["cancelled"] = not done

    def kinds(self) -> list[str]:
        return [c["kind"] + (str(c["k"]) if c["kind"] == "draw" else "") for c in self.calls]


class Check:
    """The visible tests' stand-in: a program passes when it adds one."""

    def __init__(self) -> None:
        self.codes = []

    def __call__(self, c: dict, code) -> dict:
        self.codes.append(code)
        ok = bool(code) and "return x + 1" in code
        return {"passed": ok, "status": "passed" if ok else ("failed" if code else "no-code")}


def run(script, **kw):
    server, check = Server(script, send_ids=kw.pop("send_ids", True)), Check()
    return C.run_task(TASK, server.tok, server.ask, check, **kw), server, check


def test_sample_1_passes_and_nothing_else_is_asked_and_the_answer_stop_cuts_its_tail():
    row, server, check = run(lambda kind, k: GOOD + TAIL)
    assert server.kinds() == ["greedy"] and row["picked"] == 1 and row["defaulted"] is False and row["fallback"] is None
    assert row["answer_stopped"] is True and server.calls[0]["cancelled"] is True          # the stream was closed
    assert "return x + 1" in row["reply"] and len(row["reply"]) < len(GOOD) + C.AA.EVERY + 1 and row["cut"] is False
    assert row["new_tokens"] == server.calls[0]["sent"] < len(GOOD + TAIL)
    assert len(check.codes) == 1 and row["samples"][0]["visible"]["passed"] is True
    assert set(row["seconds_by"]) == set(C.PARTS) and row["seconds_by"]["draws"] == 0 and row["seconds"] >= 0
    body = server.calls[0]["body"]
    assert body["temperature"] == 0 and body["top_k"] == 1 and "seed" not in body and body["n_predict"] == C.G.MAX_NEW_TOKENS
    assert body["id_slot"] == 0 and body["cache_prompt"] is True and body["stop"] == C.M.STOPS and body["min_p"] == 0.0


def test_the_draw_runs_three_samples_one_to_a_slot_and_the_first_passing_in_draw_order_is_submitted():
    row, server, check = run(lambda kind, k: BAD if kind == "greedy" or k == 2 else GOOD + TAIL)
    assert sorted(server.kinds()) == ["draw2", "draw3", "draw4", "greedy"] and row["picked"] == 3 and row["defaulted"] is False
    assert len(check.codes) == 3                                       # samples 1, 2, 3: the check stops at the first pass
    assert [s["k"] for s in row["samples"]] == [1, 2, 3, 4] and row["samples"][3]["visible"] is None
    assert row["samples"][1]["visible"]["passed"] is False and row["samples"][2]["visible"]["passed"] is True
    draws = sorted((c for c in server.calls if c["kind"] == "draw"), key=lambda c: c["k"])
    assert [c["body"]["id_slot"] for c in draws] == [0, 1, 2]
    for c in draws:
        b = c["body"]
        assert (b["temperature"], b["top_p"], b["top_k"]) == (0.7, 0.8, 20) and b["samplers"] == ["temperature", "top_k", "top_p"]
        assert b["seed"] == C.G.sample_seed(C.G.SAMPLE_SEED, "T/1", c["k"]) and b["prompt"] == server.calls[0]["body"]["prompt"]
    assert len({c["body"]["seed"] for c in draws}) == 3 and row["samples"][2]["seed"] == draws[1]["body"]["seed"]
    assert "return x + 1" in row["reply"] and row["new_tokens"] == sum(s["new_tokens"] for s in row["samples"])


def test_the_server_is_launched_with_three_slots_sharing_the_context_and_hit_1s_launch_is_unchanged():
    argv = C.M.server_args(Path("/s"), "m.gguf", ctx=C.SLOTS * C.SLOT_CTX, parallel=C.SLOTS)
    assert argv[argv.index("--parallel") + 1] == "3" and argv[argv.index("--ctx-size") + 1] == "12288"
    one = C.M.server_args(Path("/s"), "m.gguf")
    assert one[one.index("--parallel") + 1] == "1" and [a for a in argv if a not in ("3", "12288")] == [a for a in one if a not in ("1", str(C.D.CTX))]
    with pytest.raises(SystemExit, match="one to a slot"):
        C.main(["--gguf", "x.gguf", "--out", "o.jsonl", "--slots", "2"])


def fallback_script(thought: str, answer: str):
    return lambda kind, k: {"greedy": BAD, "draw": BAD, "thought": thought, "answer": answer}[kind]


def test_with_a_drafter_the_greedy_replies_are_drafted_and_the_draws_ask_not_to_be():
    row, server, _ = run(fallback_script("t" + CLOSE, "\n\n" + GOOD), spec="draft-dspark")
    assert sorted(server.kinds()) == ["answer", "draw2", "draw3", "draw4", "greedy", "thought"] and row["spec"] == "draft-dspark"
    for c in server.calls:
        asked_off = c["body"].get("speculative.n_max") == 0
        assert asked_off is (c["kind"] == "draw"), c["kind"]
    plain, plain_server, _ = run(fallback_script("t" + CLOSE, "\n\n" + GOOD))
    assert plain["spec"] is None and all("speculative.n_max" not in c["body"] for c in plain_server.calls)
    # nothing else of a request moves: a drafted run asks what the plain run asks
    strip = lambda b: {k: v for k, v in b.items() if k != "speculative.n_max"}  # noqa: E731
    assert sorted(map(json.dumps, (strip(c["body"]) for c in server.calls))) == sorted(json.dumps(c["body"]) for c in plain_server.calls)
    argv = C.M.server_args(Path("/s"), "m.gguf", ctx=C.SLOTS * C.SLOT_CTX, parallel=C.SLOTS, spec="draft-dspark", draft="d.gguf")
    assert argv[argv.index("--spec-type") + 1] == "draft-dspark" and argv[argv.index("-md") + 1] == "d.gguf"
    assert argv[argv.index("--parallel") + 1] == "3"


def test_a_finished_drafted_stream_carries_its_counts_and_the_summary_adds_them():
    def ask(body):
        yield {"content": "ab", "stop": False, "tokens": [1, 2]}
        yield {"content": "", "stop": True, "stop_type": "eos",
               "timings": {"predicted_n": 2, "draft_n": 14, "draft_n_accepted": 9}}

    got = C.reply(ask, {"n_predict": 8})
    assert (got["draft_n"], got["draft_n_accepted"]) == (14, 9)
    row = run(lambda kind, k: GOOD)[0]
    assert row["samples"][0]["draft_n"] is None                       # a plain server sends no counts
    drafted = json.loads(json.dumps(row))
    drafted["samples"][0].update(draft_n=14, draft_n_accepted=9, seconds=2.0, new_tokens=50)
    assert C.summary([drafted, row])["drafted"] == {"replies": 1, "draft_n": 14, "accepted": 9}
    # the rate is read on the drafted row alone: the plain row ran on the real clock against an instant server, so its
    # sample 1 took 0 or 1 ms and reads no rate or an absurd one (jepa-r4's catch: this assert was flaky on the pair)
    assert C.summary([drafted])["sample1_tok_s"] == {"mean": 25.0, "median": 25.0, "max": 25.0}
    assert C.summary([row])["drafted"] == {"replies": 0, "draft_n": 0, "accepted": 0}


def test_a_resume_does_not_mix_a_drafted_row_with_a_plain_one(tmp_path):
    path = tmp_path / "rows.jsonl"
    assert C.decoded_otherwise(path, "q8", None) == []
    path.write_text(json.dumps({"task_id": "a", "quant": "q8"}) + "\n" + json.dumps({"task_id": "b", "quant": "q8", "spec": None}) + "\n")
    assert C.decoded_otherwise(path, "q8", None) == []                # the smoke's rows carry no spec key: plain
    assert C.decoded_otherwise(path, "q8", "draft-dspark") == [("q8", None)]
    assert C.decoded_otherwise(path, "q4", None) == [("q8", None)]


def test_a_thought_the_budget_cuts_is_closed_with_the_early_stop_text_and_answered_from_its_own_ids():
    thought = "".join(f"step {i}: think about the sum. " for i in range(40))
    row, server, _ = run(fallback_script(thought, GOOD + TAIL), budget=40)
    assert server.kinds()[0] == "greedy" and server.kinds()[-2:] == ["thought", "answer"] and row["picked"] == "fallback"
    think, ans = server.calls[-2], server.calls[-1]
    assert think["body"]["n_predict"] == 40 and think["body"]["stop"] == [CLOSE, *C.M.STOPS] and think["body"]["id_slot"] == 0
    assert ans["prompt"] == think["prompt"] + thought[:40] + C.B.THINK_EARLY_STOP        # the thought's own ids, then the close
    assert ans["body"]["n_predict"] == C.P.BASE_MAX_NEW_TOKENS and ans["body"]["id_slot"] == 0
    fb = row["fallback"]
    assert fb["think_forced"] and not fb["think_closed"] and not fb["repeat_stopped"] and fb["think_tokens"] == 40
    assert row["reply"].startswith(thought[:40].strip()) and C.B.THINK_EARLY_STOP.strip() in row["reply"] and "return x + 1" in row["reply"]
    assert fb["answer_stopped"] is True and row["answer_stopped"] is True and fb["visible"]["passed"] is True
    assert fb["new_tokens"] == 40 + len(Tok().ids(C.B.THINK_EARLY_STOP)) + fb["answer"]["new_tokens"]
    assert row["new_tokens"] == sum(s["new_tokens"] for s in row["samples"]) + fb["new_tokens"]


def test_a_thought_that_closes_itself_keeps_its_own_close_and_gets_no_early_stop_text():
    row, server, _ = run(fallback_script("add one to x" + CLOSE + "never sent", "\n\n" + GOOD + TAIL))
    think, ans = server.calls[-2], server.calls[-1]
    assert think["cancelled"] is False and ans["prompt"] == think["prompt"] + "add one to x" + CLOSE
    fb = row["fallback"]
    assert fb["think_closed"] and not fb["think_forced"] and fb["think_tokens"] == len("add one to x")
    assert row["picked"] == "fallback" and row["reply"].startswith("add one to x" + CLOSE) and C.B.THINK_EARLY_STOP.strip() not in row["reply"]
    assert C.P.extract_code(row["reply"], "f") is not None and "return x + 1" in C.P.extract_code(row["reply"], "f")


@pytest.mark.parametrize("send_ids", [True, False])
def test_a_looping_thought_is_cancelled_by_the_repeat_detector_on_the_servers_ids_or_the_tokenizers(send_ids):
    loop = "the sum is x plus one. " * 60
    row, server, _ = run(fallback_script(loop, GOOD), send_ids=send_ids)
    think, ans = server.calls[-2], server.calls[-1]
    fb = row["fallback"]
    assert fb["repeat_stopped"] and fb["think_forced"] and think["cancelled"] is True and fb["ids_from_server"] is send_ids
    assert think["sent"] < C.THINK_BUDGET and think["sent"] % C.REPEAT_EVERY == 0 and think["sent"] >= C.P.REPEAT_STOP["min_tokens"]
    assert ans["prompt"] == think["prompt"] + loop[:think["sent"]] + C.B.THINK_EARLY_STOP and row["picked"] == "fallback"
    # the mutant: with no detector the same thought runs to its budget
    quiet = C.reply(server.ask, C.request(think["body"]["prompt"], C.THINK_BUDGET, 0, stops=[CLOSE]))
    assert quiet["cancelled"] is None and quiet["stop"] == "limit" and quiet["new_tokens"] == C.THINK_BUDGET


def test_a_fallback_that_fails_its_visible_check_submits_sample_1_by_default():
    row, server, check = run(fallback_script("think" + CLOSE, "\n\n" + BAD))
    assert row["picked"] == 1 and row["defaulted"] is True and row["fallback"]["visible"]["passed"] is False
    assert row["reply"] == BAD.strip() and len(check.codes) == 5          # four samples and the fallback
    assert server.kinds()[-2:] == ["thought", "answer"]


def test_a_thought_that_ends_without_closing_gets_no_answer_as_hf_leaves_an_ended_row_alone():
    row, server, _ = run(fallback_script("I cannot do this.", GOOD))
    fb = row["fallback"]
    assert server.kinds()[-1] == "thought" and fb["think_ended"] and not fb["think_forced"] and fb["answer"] is None
    assert fb["reply"] == "I cannot do this." and row["defaulted"] is True and row["picked"] == 1


def test_the_answer_stop_reads_a_thinking_reply_only_after_its_close():
    """The first HF build fired inside the thought, where a draft defined the entry point (jepa-r4's catch, 2026-11-05).
    Here the thought is call 1, which reads no answer stop, and call 2 reads the row HF would have written, thought and
    close in front, as a thinking row."""
    draft = "a draft:\n```python\ndef f(x):\n    return 0\n```\nno, add one"
    assert C.answer_fired(draft, "f", thinking=True) is False              # no close yet: no answer to read
    assert C.answer_fired(draft, "f", thinking=False) is True              # the mutant: the draft read as the answer
    assert C.answer_fired(draft + CLOSE + "\n\n" + GOOD + TAIL, "f", thinking=True) is True
    # the fence's line is read as done once text follows it: an answer read up to its last ``` may still be a code
    # line's '```' (FreshFn/49), so the stop waits one check (the fence's change of 2026-11-17)
    assert C.answer_fired(draft + CLOSE + "\n\n" + GOOD, "f", thinking=True) is False
    row, server, _ = run(fallback_script(draft + CLOSE, "\n\n" + GOOD + TAIL))
    assert server.calls[-2]["cancelled"] is False                          # the draft did not stop the thought
    assert row["picked"] == "fallback" and "return x + 1" in C.P.extract_code(row["reply"], "f")


def test_the_summary_counts_each_path_and_one_users_seconds_by_part():
    rows = [run(lambda kind, k: GOOD)[0],
            run(lambda kind, k: BAD if kind == "greedy" else GOOD)[0],
            run(fallback_script("t" + CLOSE, "\n\n" + GOOD))[0],
            run(fallback_script("t" + CLOSE, "\n\n" + BAD))[0],
            run(fallback_script("loop it. " * 80, GOOD))[0]]
    s = C.summary(rows)
    assert s["tasks"] == 5 and s["picks"] == {"sample1": 1, "draw": 1, "fallback": 2, "sample1_by_default": 1}
    assert s["drew"] == 4 and s["fell_back"] == 3
    assert s["fallback"] == {"closed_itself": 2, "forced_at_budget": 0, "repeat_stopped": 1, "ended_unclosed": 0, "ids_from_server": 3}
    assert set(s["seconds_by_part_mean"]) == set(C.PARTS) and s["seconds"]["mean"] >= 0 and s["new_tokens"]["mean"] > 0
    assert C.summary([]) == {"tasks": 0}
    # the cracks: here every reply came at once and with ids, and the one path nobody went down is named
    assert [c["cell"] for c in C.cracks_of(rows, None)] == ["paths.fallback_forced_at_budget"]
    slow = json.loads(json.dumps(rows))
    slow[1]["samples"][1]["first_s"] = 6.5                    # a draw that queued behind a stream its client had closed
    slow[2]["fallback"]["ids_from_server"] = False
    got = {c["cell"]: c["number"] for c in C.cracks_of(slow, {"draw_settings": {"samplers": ["top_k", "top_p", "temperature"]}})}
    assert got["first_s.max"] == 6.5 and got["fallback.ids_from_server"] == 2 and got["draw.samplers"] == ["top_k", "top_p", "temperature"]
    assert C.cracks_of([], None) == [] and all(c["probe"] and c["cost"] for c in C.cracks_of(slow, None))


def test_the_start_checks_refuse_a_gguf_that_does_not_render_the_blocks_close(monkeypatch):
    tok = Tok()

    def server(render_close: bool):
        def post(port, route, body, timeout):
            if route == "/tokenize":
                return {"tokens": tok.ids(body["content"])}
            if route == "/detokenize":
                text = tok.decode(body["tokens"])
                return {"content": text if render_close else text.replace(CLOSE, "")}
            return {"generation_settings": {"samplers": ["temperature", "top_k", "top_p"], "seed": 1, "top_k": 20, "x": 0},
                    "tokens": [5]}
        return post

    monkeypatch.setattr(C.M, "post_json", server(True))
    ok = C.start_checks(0, tok, [TASK], 1.0)
    assert ok["holds"] and ok["close_renders"] and ok["early_stop_renders"] and ok["returns_tokens"] is True
    assert ok["draw_settings"] == {"samplers": ["temperature", "top_k", "top_p"], "seed": 1, "top_k": 20}
    monkeypatch.setattr(C.M, "post_json", server(False))
    bad = C.start_checks(0, tok, [TASK], 1.0)
    assert bad["close_renders"] is False and bad["early_stop_renders"] is False and bad["holds"] is False and bad["close_text"] == ""


def test_with_a_drafter_the_start_checks_say_whether_greedy_drafts_and_a_draw_asked_not_to_does_not(monkeypatch):
    tok = Tok()

    def server(honours: bool, drafts: bool = True):
        def post(port, route, body, timeout):
            if route == "/tokenize":
                return {"tokens": tok.ids(body["content"])}
            if route == "/detokenize":
                return {"content": tok.decode(body["tokens"])}
            off = body.get("speculative.n_max") == 0
            n = 0 if (off and honours) or not drafts else 21
            return {"generation_settings": {"samplers": C.SAMPLERS}, "tokens": [5], "timings": {"draft_n": n, "draft_n_accepted": n // 2}}
        return post

    monkeypatch.setattr(C.M, "post_json", server(True))
    assert "speculation" not in C.start_checks(0, tok, [TASK], 1.0)                       # a plain server is asked nothing
    ok = C.start_checks(0, tok, [TASK], 1.0, spec="draft-dspark")["speculation"]
    assert ok["greedy_drafts"] and ok["draws_do_not_draft"] and (ok["greedy_draft_n"], ok["draw_draft_n"]) == (21, 0)
    assert C.cracks_of([], {"speculation": ok}) == []
    monkeypatch.setattr(C.M, "post_json", server(False))                                  # the fork ignores the field
    deaf = C.start_checks(0, tok, [TASK], 1.0, spec="draft-dspark")["speculation"]
    assert deaf["greedy_drafts"] and not deaf["draws_do_not_draft"]
    assert [c["cell"] for c in C.cracks_of([], {"speculation": deaf})] == ["speculation.draw_draft_n"]
    monkeypatch.setattr(C.M, "post_json", server(True, drafts=False))                     # a drafter that drafts nothing
    idle = C.start_checks(0, tok, [TASK], 1.0, spec="draft-dspark")["speculation"]
    assert [c["cell"] for c in C.cracks_of([], {"speculation": idle})] == ["speculation.greedy_draft_n"]


def test_named_tasks_are_run_in_the_order_named_and_an_unknown_one_is_refused(monkeypatch):
    table = [{"set": "s", "task": {"task_id": f"T/{i}"}} for i in range(5)]
    monkeypatch.setattr(C.A, "tasks_of", lambda sets, limit: table)
    args = type("A", (), {"sets": "s", "limit": 0, "tasks": "T/3,T/1"})()
    assert [c["task"]["task_id"] for c in C.tasks_asked(args)] == ["T/3", "T/1"]
    args.tasks = ""
    assert C.tasks_asked(args) == table
    args.tasks = "T/9"
    with pytest.raises(SystemExit, match="T/9"):
        C.tasks_asked(args)


def test_the_stream_is_parsed_event_by_event_and_closing_it_drops_the_connection():
    """`stream_completion` on a real socket: llama-server's event lines, and a cancel, which is the client going."""
    gone = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["stream"] is True and body["n_predict"] == 7
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for i in range(200_000):
                    self.wfile.write(b"data: " + json.dumps({"content": f"t{i} ", "stop": False, "tokens": [i]}).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                gone.set()                                         # the client closed the stream mid-reply

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        got = C.reply(lambda body: C.stream_completion(port, body, 10.0), {"prompt": [1], "n_predict": 7},
                      stop_when=lambda text, ids: "enough" if len(ids) >= 24 else None, every=8)
        assert got["cancelled"] == "enough" and got["ids"] == list(range(24)) and got["text"].startswith("t0 t1 ")
        assert got["new_tokens"] == 24 and got["ids_from_server"] is True and got["first_s"] is not None
        assert gone.wait(10.0)                                     # the server saw its client go
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_a_finished_stream_reports_the_servers_own_count_and_stop():
    server = Server(lambda kind, k: "ab")
    got = C.reply(server.ask, C.request(Tok().ids("U:x\nA:"), 10, 0))
    assert got["text"] == "ab" and got["stop"] == "eos" and got["cancelled"] is None and got["new_tokens"] == 2
    cut = C.answer(server.ask, C.request(Tok().ids("U:x\nA:"), 1, 0), "f")
    assert cut["cut"] is True and cut["stop"] == "limit" and cut["answer_stopped"] is False and cut["text"] == "a"
    with pytest.raises(RuntimeError, match="refused"):
        C.reply(lambda body: iter([{"error": {"message": "no slot"}}]), {})
