#!/usr/bin/env python3
"""Decision 117's default cascade served from llama.cpp, one user's seconds a task (wall 2; `docs/plan/cascade-llamacpp.md`:
jepa-r4 designs and reads, jepa-5a builds, 2026-11-10).

The HF cascade was read off committed rows (`early_stop_cost.py`): 0.795 at cap 4 with the 512 fallback, 26.4 s a task
live. Hit 1 decoded MiniCPM5-2B through llama.cpp 4.4x faster at batch 1. This runs the whole cascade live on one
`llama-server` (three slots), so what a user waits is measured, with its draws, its checks and its fallback.

One task, in the HF cascade's order:
1. **Sample 1**: greedy, no thinking, `codegen.MAX_NEW_TOKENS`, the answer stop.
2. **Its visible check** (`codebars.visible_tests` at codeagent's settings), timed: the user waits for it too. A pass
   submits sample 1.
3. **Samples 2-4 at once**, one to a slot, at the draw's decoding (`codeagent.DECODING`, in HF's sampler order) and
   each under its own seed (`codegen.sample_seed`), the answer stop on each. Checked in draw order; the first that
   passes is submitted.
4. **The thinking fallback** where none of the four passes, in two calls on one slot: the thought is streamed to the
   512 budget with `</think>` as its stop and `bench_product.repeat_detector` read on its ids every 16 tokens (a loop
   cancels it); a thought that did not close gets `bridge.THINK_EARLY_STOP` appended, as the bridge's budget writes
   it; then the answer continues from the kept KV. It is submitted only if it passes visibly, else sample 1
   (`early_stop_cost`'s `if_visible`, the variant that reads 0.795).
5. **The answer stop** is read client-side on the stream: every 8 tokens `answer_anatomy.live_answer` and `both_stop`
   on the text so far, and the stream is closed when it fires (the server frees the slot when its client goes). Stop
   strings cannot carry the rule: the main guard must follow the entry point's def in the defining block.

Prompts go as the HF tokenizer's ids, as in hit 1. Each row is one task: the submitted reply (what codebars scores),
its pick, every reply and visible verdict with its seconds, and the task's wall time end to end, the product metric.
The pass@1 read against the HF cascade's verdicts is jepa-r4's.

With ``--spec draft-dspark --draft <gguf>`` the server drafts (hit 1b: 1.72x plain on a greedy reply). The greedy
replies take it: sample 1, the thought and the answer after it. The draws ask not to be drafted (`NO_DRAFT`), since
a verified draft is not bit-exact and a draw's seed must go on meaning one reply. A drafted row is its own row.

    .venv/bin/python scripts/cascade_gguf.py --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf --tools runs/dory \\
        --out docs/log/eval/minicpm5-2b-q8-cascade/standard-replies.jsonl --json docs/log/cascade-gguf.json --resume
"""
from __future__ import annotations

import argparse
import http.client
import json
import statistics
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a55_simple as S1  # noqa: E402  the CPU guard between tasks, the resumable exit
import answer_anatomy as AA  # noqa: E402  the answer stop, as the HF criterion reads it
import bench_product as P  # noqa: E402  the chat text, the extractor, the repeat detector, the allowances
import codeagent as A  # noqa: E402  the draw's decoding, the visible tests' settings, the task table
import codebars as CB  # noqa: E402  the visible tests
import codegen as G  # noqa: E402  the bar's prompt, the draw's seeds
import dory_llamacpp as D  # noqa: E402  the built fork's server, the heat watch, VRAM
import minicpm_gguf as M  # noqa: E402  hit 1's launch, stops, vocab check
import thermal_probe as TP  # noqa: E402  Overheat
from jepa.mind import bridge as B  # noqa: E402  the early-stop text and the thinking tags' ids

CAP = 4                               # decision 117's default: sample 1 and one sub-batch of three
THINK_BUDGET = 512                    # ... with the 512 thinking fallback
REPEAT_EVERY = 16                     # `bridge._think_budget_processor`'s repeat_every
SLOTS, SLOT_CTX = 3, 4096             # the draw's three samples at once; a slot holds a thought and its answer
# HF applies the temperature first, then top-k, then top-p; llama.cpp's default order puts the temperature last, which
# takes the nucleus from the untempered distribution (a wider one at 0.7)
SAMPLERS = ["temperature", "top_k", "top_p"]
OFF = {"repeat_penalty": 1.0, "min_p": 0.0, "typical_p": 1.0, "n_probs": 0}     # what codeagent's sampler does not apply
# With a drafter (--spec), the greedy replies are drafted and the draws are not: hit 1b read that a verified draft is
# not bit-exact (speculation changed the code on 10 of 20 tasks), and a draw's seed must go on meaning one reply. This
# is llama-server's per-request field; whether the fork takes it is read at the start and written as a crack if not.
NO_DRAFT = {"speculative.n_max": 0}
SPEC_PROBE_TOKENS = 32                # the start check's two short replies: one drafted, one asked not to be
OUT = "docs/log/cascade-gguf.json"
PARTS = ("sample1", "check1", "draws", "draw_checks", "fallback", "fallback_check")


def say(message: str) -> None:
    print(f"[cascade-gguf] {message}", flush=True)


# ----- the stream ------------------------------------------------------------------------------------------------------

def stream_completion(port: int, body: dict, timeout: float):
    """POST /completion with the stream on, yielding each event as it arrives. Closing the generator closes the
    connection: that is how a reply is cancelled, since the server ends a task whose client has gone."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/completion", body=json.dumps({**body, "stream": True}).encode(),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"/completion answered {resp.status}: {resp.read()[:300]!r}")
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                return
            yield json.loads(payload)
    finally:
        conn.close()


def request(ids: list[int], n_predict: int, slot: int, *, stops=M.STOPS, seed: int | None = None,
            draft: bool = True) -> dict:
    """One completion's body: the prompt as token ids, the KV kept, the slot pinned. No seed is the greedy reply; a seed
    is a draw at codeagent's decoding in HF's sampler order. ``draft`` False asks a server launched with a drafter not
    to draft for this request (`NO_DRAFT`); a server without one is sent nothing about it."""
    body = {"prompt": ids, "n_predict": n_predict, "stop": list(stops), "cache_prompt": True, "id_slot": slot,
            "return_tokens": True, **OFF, **({} if draft else NO_DRAFT)}
    if seed is None:
        return {**body, "temperature": 0, "top_k": 1, "top_p": 1.0}
    return {**body, **A.DECODING, "samplers": SAMPLERS, "seed": int(seed)}


def reply(ask, body: dict, *, stop_when=None, every: int = 1, clock=time.perf_counter) -> dict:
    """One streamed completion, read to its end or until ``stop_when(text, ids)`` names a reason (read every ``every``
    tokens), at which the stream is closed. ``ids`` are the server's when it sends them (``ids_from_server``); a
    reader that needs ids without them takes the HF tokenizer's of the text. ``new_tokens`` is the server's count on a
    finished stream and the events' on a cancelled one."""
    t0 = clock()
    text, ids, n, checked, final, why, first = "", [], 0, 0, None, None, None
    events = ask(body)
    try:
        for ev in events:
            if ev.get("error"):
                raise RuntimeError(f"the server refused a completion: {ev['error']}")
            first = clock() - t0 if first is None else first
            piece, got = ev.get("content") or "", [int(t) for t in ev.get("tokens") or []]
            text += piece
            ids += got
            if ev.get("stop"):
                final = ev
                break
            n += len(got) or (1 if piece else 0)
            if stop_when is not None and n - checked >= every:
                checked = n
                why = stop_when(text, ids)
                if why:
                    break
    finally:
        getattr(events, "close", lambda: None)()           # a generator's close drops the connection: the cancel
    timings = (final or {}).get("timings") or {}
    kind = None if final is None else (final.get("stop_type") or ("limit" if final.get("stopped_limit") else
                                                                  "word" if final.get("stopped_word") else "eos"))
    return {"text": text, "ids": ids, "ids_from_server": bool(ids), "seconds": round(clock() - t0, 3),
            # the wait for the first event: long after a cancelled reply on the same slot, if the server went on decoding it
            "first_s": None if first is None else round(first, 3),
            "new_tokens": int(timings.get("predicted_n") or (final or {}).get("tokens_predicted") or n),
            "cancelled": why, "stop": why or kind, "stopping_word": (final or {}).get("stopping_word") or None,
            "decode_tok_s": timings.get("predicted_per_second"), "prompt_new": timings.get("prompt_n"),
            # with a drafter, on a stream that reached its end: tokens drafted and tokens of them the target kept
            "draft_n": timings.get("draft_n"), "draft_n_accepted": timings.get("draft_n_accepted")}


def answer_fired(text: str, entry: str, thinking: bool) -> bool:
    """The HF criterion's reading (`bench_product.answer_stop_criteria`): the answer a decode-time stop may read, and
    whether the main guard after the entry point's def, or the defining block's fence, has been written."""
    answer = AA.live_answer(text, thinking)
    return bool(answer) and AA.both_stop(answer, entry) is not None


def answer(ask, body: dict, entry: str, *, before: str = "", thinking: bool = False, clock=time.perf_counter) -> dict:
    """A reply under the answer stop. ``before`` is what the reply's text follows in the row HF would have written
    (the fallback's thought and its close), so the stop reads the same text the HF criterion reads."""
    got = reply(ask, body, every=AA.EVERY, clock=clock,
                stop_when=lambda text, ids: "answer_stop" if answer_fired(before + text, entry, thinking) else None)
    return {**got, "answer_stopped": got["cancelled"] == "answer_stop", "cut": got["stop"] == "limit"}


def thought(ask, body: dict, tok, close_id: int, *, clock=time.perf_counter) -> dict:
    """The fallback's first call: the thought alone, to its budget (the body's n_predict) or its own close (the stop
    string), with the repeat detector read on its ids every REPEAT_EVERY tokens as the bridge's processor reads them.
    ``closed``: the model closed the block itself. ``ended``: it stopped without closing (HF leaves an ended row
    alone, so no answer follows). Neither: the budget or a loop cut it, and the early-stop text closes it."""
    def loops(text: str, ids: list[int]) -> str | None:
        row = ids or tok(text, add_special_tokens=False)["input_ids"]
        return "repeat_stop" if P.repeat_detector(row, **P.REPEAT_STOP) else None

    got = reply(ask, body, stop_when=loops, every=REPEAT_EVERY, clock=clock)
    text, ids = got["text"], list(got["ids"])
    closed = (got["stop"] == "word" and got["stopping_word"] == P.THINK_CLOSE) or P.THINK_CLOSE in text or close_id in ids
    if P.THINK_CLOSE in text:
        text = text[:text.index(P.THINK_CLOSE)]
    if close_id in ids:
        ids = ids[:ids.index(close_id)]
    if not got["ids_from_server"]:
        ids = [int(t) for t in tok(text, add_special_tokens=False)["input_ids"]]
    return {**got, "text": text, "ids": ids, "closed": closed, "repeat_stopped": got["cancelled"] == "repeat_stop",
            "ended": not closed and got["cancelled"] is None and got["stop"] != "limit"}


# ----- one task --------------------------------------------------------------------------------------------------------

def kept(got: dict, **more) -> dict:
    """What a row keeps of one reply: its text as the reply, and not its ids."""
    return {**{k: v for k, v in got.items() if k not in ("ids", "text")}, "reply": got["text"].strip(), **more}


def run_task(c: dict, tok, ask, check, *, budget: int = THINK_BUDGET, seed: int = G.SAMPLE_SEED, spec: str | None = None,
             clock=time.perf_counter) -> dict:
    """The cascade on one task (the module's docstring), as one row. ``ask(body)`` streams a completion; ``check(c,
    code)`` is the visible tests' verdict. ``seconds`` is the task's wall time end to end: tokenizing, every reply,
    every check. ``spec`` names the server's speculative decoding, if any: sample 1 and the fallback's two calls are
    then drafted, and the draws ask not to be."""
    task, entry = c["task"], c["task"]["entry_point"]
    prompt = G.INSTRUCTION.format(prompt=task["prompt"].strip())
    by = dict.fromkeys(PARTS, 0.0)
    t0 = clock()

    def verdict(text: str, part: str) -> dict:
        t = clock()
        v = check(c, P.extract_code(text, entry))
        took = clock() - t
        by[part] += took
        return {"passed": bool(v["passed"]), "status": str(v["status"]), "seconds": round(took, 3)}

    ids = tok(P.base_chat_text(tok, prompt, thinking=False), add_special_tokens=False)["input_ids"]
    t = clock()
    first = answer(ask, request(ids, G.MAX_NEW_TOKENS, 0), entry, clock=clock)
    by["sample1"] = clock() - t
    samples = [kept(first, k=1, drawn="greedy", seed=None, visible=verdict(first["text"], "check1"))]
    picked, submitted, fallback = (1, first, None) if samples[0]["visible"]["passed"] else (None, None, None)

    if picked is None:                                      # samples 2..CAP at once, one to a slot, checked in draw order
        seeds = {k: G.sample_seed(seed, task["task_id"], k) for k in range(2, CAP + 1)}
        t = clock()
        with ThreadPoolExecutor(max_workers=CAP - 1) as pool:
            jobs = {k: pool.submit(answer, ask, request(ids, G.MAX_NEW_TOKENS, k - 2, seed=seeds[k], draft=not spec),
                                   entry, clock=clock) for k in seeds}
            draws = {k: job.result() for k, job in jobs.items()}
        by["draws"] = clock() - t
        for k, got in draws.items():
            samples.append(kept(got, k=k, drawn="sampled", seed=seeds[k], visible=None))
        for k, got in draws.items():
            samples[k - 1]["visible"] = verdict(got["text"], "draw_checks")
            if samples[k - 1]["visible"]["passed"]:
                picked, submitted = k, got
                break

    if picked is None:                                      # the thinking fallback: the thought, its close, the answer
        _open, close_id, early = B.think_budget_ids(tok)
        think_ids = tok(P.base_chat_text(tok, prompt, thinking=True), add_special_tokens=False)["input_ids"]
        t = clock()
        th = thought(ask, request(think_ids, budget, 0, stops=[P.THINK_CLOSE, *M.STOPS]), tok, close_id, clock=clock)
        close_text, close_ids = (P.THINK_CLOSE, [close_id]) if th["closed"] else (B.THINK_EARLY_STOP, list(early))
        if th["ended"]:
            close_text, ans = "", None
        else:
            ans = answer(ask, request(think_ids + th["ids"] + close_ids, P.BASE_MAX_NEW_TOKENS, 0), entry,
                         before=th["text"] + close_text, thinking=True, clock=clock)
        by["fallback"] = clock() - t
        whole = th["text"] + close_text + (ans["text"] if ans else "")
        fallback = {"reply": whole.strip(), "think_tokens": th["new_tokens"], "think_seconds": th["seconds"],
                    "think_first_s": th["first_s"],
                    "think_closed": th["closed"], "think_forced": not th["closed"] and not th["ended"],
                    "repeat_stopped": th["repeat_stopped"], "think_ended": th["ended"], "think_budget": budget,
                    "ids_from_server": th["ids_from_server"],
                    "new_tokens": th["new_tokens"] + (0 if th["closed"] or th["ended"] else len(early))
                                  + (ans["new_tokens"] if ans else 0),
                    "answer": kept(ans) if ans else None, "cut": bool(ans and ans["cut"]),
                    "answer_stopped": bool(ans and ans["answer_stopped"]), "visible": verdict(whole, "fallback_check")}
        if fallback["visible"]["passed"]:
            picked = "fallback"

    if picked == "fallback":
        row = {"reply": fallback["reply"], "cut": fallback["cut"], "answer_stopped": fallback["answer_stopped"]}
    else:                                                   # a sample that passed, or sample 1 by default
        chosen = submitted or first
        row = {"reply": chosen["text"].strip(), "cut": chosen["cut"], "answer_stopped": chosen["answer_stopped"]}
    return {"task_id": task["task_id"], "set": c["set"], **row,
            "picked": picked if picked is not None else 1, "defaulted": picked is None,
            "new_tokens": sum(s["new_tokens"] for s in samples) + (fallback["new_tokens"] if fallback else 0),
            "seconds": round(clock() - t0, 3), "seconds_by": {k: round(v, 3) for k, v in by.items()},
            "samples": samples, "fallback": fallback, "spec": spec or None,
            "model": M.BASE, "backend": "llama.cpp", "cap": CAP, "thinking": "cascade", "batch": 1}


# ----- the run ---------------------------------------------------------------------------------------------------------

def summary(rows: list[dict]) -> dict:
    """The run in one record: how each task was answered, and one user's seconds and tokens a task, whole and by part.
    No pass@1: codebars scores the submitted replies and jepa-r4's read pairs them with the HF cascade's."""
    def stats(xs: list[float]) -> dict:
        return {"mean": round(statistics.fmean(xs), 3), "median": round(statistics.median(xs), 3), "max": round(max(xs), 3)}

    if not rows:
        return {"tasks": 0}
    picks = {"sample1": sum(1 for r in rows if r["picked"] == 1 and not r["defaulted"]),
             "draw": sum(1 for r in rows if r["picked"] in range(2, CAP + 1)),
             "fallback": sum(1 for r in rows if r["picked"] == "fallback"),
             "sample1_by_default": sum(1 for r in rows if r["defaulted"])}
    falls = [r["fallback"] for r in rows if r["fallback"]]
    replies = [s for r in rows for s in r["samples"]] + [f["answer"] for f in falls if f["answer"]]
    firsts = [r["samples"][0] for r in rows if r["samples"][0]["seconds"] > 0]
    drafted = [s for s in replies if s.get("draft_n")]
    return {"tasks": len(rows), "picks": picks, "seconds": stats([r["seconds"] for r in rows]),
            "seconds_by_part_mean": {k: round(statistics.fmean(r["seconds_by"][k] for r in rows), 3) for k in PARTS},
            "new_tokens": stats([r["new_tokens"] for r in rows]),
            # sample 1's rate as its user waits it (tokens over the reply's wall time): what a drafter moves
            **({"sample1_tok_s": stats([s["new_tokens"] / s["seconds"] for s in firsts])} if firsts else {}),
            # a drafter's counts are on streams that reached their end; the answer stop closes most before it
            "drafted": {"replies": len(drafted), "draft_n": sum(s["draft_n"] for s in drafted),
                        "accepted": sum(s.get("draft_n_accepted") or 0 for s in drafted)},
            "drew": sum(1 for r in rows if len(r["samples"]) > 1), "fell_back": len(falls),
            "fallback": {"closed_itself": sum(1 for f in falls if f["think_closed"]),
                         "forced_at_budget": sum(1 for f in falls if f["think_forced"] and not f["repeat_stopped"]),
                         "repeat_stopped": sum(1 for f in falls if f["repeat_stopped"]),
                         "ended_unclosed": sum(1 for f in falls if f["think_ended"]),
                         "ids_from_server": sum(1 for f in falls if f["ids_from_server"])},
            "answer_stopped": sum(1 for s in replies if s.get("answer_stopped")), "replies": len(replies),
            "cut": sum(1 for s in replies if s.get("cut"))}


SLOW_FIRST = 2.0      # seconds to a request's first event: more means it queued behind something


def cracks_of(rows: list[dict], checks: dict | None) -> list[dict]:
    """Where the run's own record says the server did not behave as the build assumes (CLAUDE.md: every reading records
    its cracks): a request that waited for its first event (a cancelled stream still decoding on its slot), token ids
    the server did not send, a sampler order it did not take, a path no task went down."""
    out: list[dict] = []

    def crack(cell: str, number, expected, probe: str, cost: str = "minutes, CPU") -> None:
        out.append({"cell": cell, "number": number, "expected": expected, "probe": probe, "cost": cost})

    falls = [r["fallback"] for r in rows if r["fallback"]]
    waits = ([s["first_s"] for r in rows for s in r["samples"]] + [f["think_first_s"] for f in falls]
             + [f["answer"]["first_s"] for f in falls if f["answer"]])
    waits = [w for w in waits if w is not None]
    if waits and max(waits) > SLOW_FIRST:
        crack("first_s.max", max(waits), f"under {SLOW_FIRST} s",
              "the server's log at that request: was its slot still decoding a stream the client had closed?")
    if falls and not all(f["ids_from_server"] for f in falls):
        crack("fallback.ids_from_server", sum(1 for f in falls if f["ids_from_server"]), len(falls),
              "the fork's /completion: does it take return_tokens? Without ids the detector and call 2 read the HF tokenizer's")
    echoed = ((checks or {}).get("draw_settings") or {}).get("samplers")
    if echoed is not None and list(echoed) != SAMPLERS:
        crack("draw.samplers", list(echoed), SAMPLERS, "the fork's sampler names: the draw may run in llama.cpp's own order")
    spec = (checks or {}).get("speculation")
    if spec and not spec["greedy_drafts"]:
        crack("speculation.greedy_draft_n", spec["greedy_draft_n"], "above 0",
              "the server's log at launch: a drafter that loads and drafts nothing leaves every reply at the plain rate")
    if spec and not spec["draws_do_not_draft"]:
        crack("speculation.draw_draft_n", spec["draw_draft_n"], 0,
              "the fork does not take speculative.n_max on a request: the draws are drafted too, so a draw is no longer "
              "its seed's plain reply; turning it off then needs a second server or the fork's own field")
    if rows:
        s = summary(rows)
        for name, n in {**s["picks"], "fallback_repeat_stopped": s["fallback"]["repeat_stopped"],
                        "fallback_forced_at_budget": s["fallback"]["forced_at_budget"]}.items():
            if n == 0:
                crack(f"paths.{name}", 0, "at least 1", "no task went down this path here: a task that does, by the HF record",
                      "a smoke task")
    return out


def start_checks(port: int, tok, asked: list[dict], timeout: float, *, spec: str | None = None) -> dict:
    """Hit 1's vocab check, and the fallback's own: the GGUF must write the block's close as the text the stop string
    and the scorer look for, and the early-stop ids as the early-stop text. A close that does not render could never
    stop the thought, and every block would be closed twice. With ``spec``, two short replies say what only the fork
    can: that a greedy reply is drafted, and that a draw asking not to be is not (`NO_DRAFT`)."""
    first = asked[:M.VOCAB_TEXTS]
    prompts = [G.INSTRUCTION.format(prompt=c["task"]["prompt"].strip()) for c in first]
    out = M.vocab_check(port, tok, [P.base_chat_text(tok, p, thinking=False) for p in prompts], prompts, timeout)
    _open, close_id, early = B.think_budget_ids(tok)
    close = M.post_json(port, "/detokenize", {"tokens": [close_id]}, timeout).get("content")
    said = M.post_json(port, "/detokenize", {"tokens": list(early)}, timeout).get("content")
    out.update(close_renders=close == P.THINK_CLOSE, early_stop_renders=said == B.THINK_EARLY_STOP, close_text=close)
    out["holds"] = bool(out["holds"] and out["close_renders"] and out["early_stop_renders"])
    # one token of a draw, not streamed: what the server says it applied (the sampler order, the seed), and whether
    # it returns token ids at all. A stream the answer stop closes never reaches the event that carries these.
    ids = tok(P.base_chat_text(tok, prompts[0], thinking=False), add_special_tokens=False)["input_ids"]
    probe = M.post_json(port, "/completion", {**request(ids, 1, 0, seed=1), "stream": False}, timeout)
    echoed = probe.get("generation_settings") or {}
    out["draw_settings"] = {k: echoed.get(k) for k in ("samplers", "temperature", "top_k", "top_p", "min_p",
                                                       "repeat_penalty", "seed") if k in echoed}
    out["returns_tokens"] = bool(probe.get("tokens"))
    if spec:
        def drafted(body: dict) -> dict:
            return M.post_json(port, "/completion", {**body, "stream": False}, timeout).get("timings") or {}

        greedy = drafted(request(ids, SPEC_PROBE_TOKENS, 0))
        draw = drafted(request(ids, SPEC_PROBE_TOKENS, 1, seed=1, draft=False))
        out["speculation"] = {"spec": spec, "probe_tokens": SPEC_PROBE_TOKENS,
                              "greedy_draft_n": greedy.get("draft_n"), "greedy_draft_n_accepted": greedy.get("draft_n_accepted"),
                              "draw_draft_n": draw.get("draft_n"), "greedy_drafts": bool(greedy.get("draft_n")),
                              "draws_do_not_draft": not draw.get("draft_n")}
    return out


def decoded_otherwise(path: Path, quant: str, spec: str | None) -> list[tuple]:
    """The (quant, spec) pairs a rows file holds other than this run's. --resume takes whatever its file holds (G4's
    re-run would have resumed a broken run from the old directory), and a drafted reply is not the plain one."""
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]
    return sorted({(r.get("quant"), r.get("spec")) for r in rows} - {(quant, spec)}, key=str)


def tasks_asked(args) -> list[dict]:
    """The board's tasks in order, or the ones named (--tasks: the smoke's, one down each path)."""
    asked = A.tasks_of([n for n in args.sets.split(",") if n], args.limit)
    if not args.tasks:
        return asked
    want = [t for t in args.tasks.split(",") if t]
    by_id = {c["task"]["task_id"]: c for c in asked}
    missing = [t for t in want if t not in by_id]
    if missing:
        raise SystemExit(f"--tasks: not in {args.sets}: {', '.join(missing)}")
    return [by_id[t] for t in want]


def run(args) -> int:
    from transformers import AutoTokenizer

    p = M.fork_paths(args.tools)
    gguf = ROOT / args.gguf
    if not M.usable_gguf(gguf):
        raise SystemExit(f"{args.gguf} is no usable GGUF: minicpm_gguf.py --mode convert comes first")
    path = ROOT / args.out
    if path.exists() and not args.resume:
        raise SystemExit(f"{args.out} exists: --resume goes on from it, or move it aside")
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, **G.pinned(args.base))
    asked = tasks_asked(args)
    have = M.done_ids(path)
    other = decoded_otherwise(path, gguf.stem, args.spec or None)
    if other:
        raise SystemExit(f"{args.out} holds rows decoded as {other}, not as this run ({gguf.stem}, {args.spec or None}): "
                         f"a row is one quant and one decode, so a resume does not mix them")
    todo = [c for c in asked if c["task"]["task_id"] not in have]
    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine")
    seen: dict = {}
    spec = args.spec or None
    draft = str(ROOT / args.draft) if args.draft else None
    if spec == "draft-dspark" and not (draft and Path(draft).exists()):
        raise SystemExit(f"no drafter GGUF at {args.draft!r}: minicpm_gguf.py --mode convert --drafter comes first")
    argv = M.server_args(p["server"], str(gguf), port=args.port, ctx=args.slots * SLOT_CTX, parallel=args.slots,
                         spec=spec, draft=draft, draft_n_max=args.draft_n_max)
    visible = A.Visible()

    def ask(body: dict):
        return stream_completion(args.port, body, args.timeout)

    if todo:
        path.parent.mkdir(parents=True, exist_ok=True)
        log = Path(args.tools) / f"cascade-{gguf.stem}{'-' + spec if spec else ''}.log"
        try:
            with D.serving(args, p["server"], str(gguf), 1, log, seen, argv=argv) as proc:
                up = D.ready(args.port, proc, log=log)
                say(f"llama-server on {gguf.name}{' + ' + spec if spec else ''}, {args.slots} slots, ready in {up:.1f} s; "
                    f"{len(todo)} tasks to go, {len(have)} done; VRAM {D.vram_mib()} MiB")
                checks = start_checks(args.port, tok, asked, args.timeout, spec=spec)
                (path.parent / M.VOCAB_FILE).write_text(json.dumps({"gguf": gguf.name, **checks}, indent=1) + "\n", encoding="utf-8")
                say(f"start checks: tokenize {checks['tokenize_equal']}/{checks['texts']}, detokenize "
                    f"{checks['detokenize_equal']}/{checks['texts']}, the close renders {checks['close_renders']}, the "
                    f"early stop renders {checks['early_stop_renders']}; holds {checks['holds']}")
                if not (checks["close_renders"] and checks["early_stop_renders"]):
                    raise SystemExit(f"the GGUF writes the block's close as {checks['close_text']!r}: the fallback cannot "
                                     f"see a thought close, so it is not run")
                if spec:
                    say(f"speculation: {checks['speculation']}")
                with open(path, "a", encoding="utf-8") as f:
                    for n, c in enumerate(todo, start=1):
                        guard.check()
                        try:
                            row = run_task(c, tok, ask, visible, spec=spec)
                        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError) as exc:
                            if seen.get("overheat"):               # the watch ended the server: the relay resumes this
                                raise TP.Overheat(seen["overheat"]) from exc
                            raise
                        row.update(quant=gguf.stem, slots=args.slots, vram_mib=D.vram_mib())
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        say(f"{n}/{len(todo)} {row['task_id']}: picked {row['picked']}{' by default' if row['defaulted'] else ''}, "
                            f"{row['new_tokens']} tokens in {row['seconds']} s; CPU hottest {guard.hottest} °C, {guard.pauses} pauses")
        except S1.OVERHEATS as exc:
            say(f"STOPPED: {exc}. The rows so far are in {args.out}; --resume goes on from them.")
            return S1.OVERHEAT_EXIT
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()] if path.exists() else []
    rows = [r for r in rows if r["task_id"] in {c["task"]["task_id"] for c in asked}]
    kept_checks = path.parent / M.VOCAB_FILE
    checks = json.loads(kept_checks.read_text(encoding="utf-8")) if kept_checks.exists() else None
    out = {"what": "decision 117's default cascade served from llama.cpp: one user's seconds and tokens a task",
           "design": "docs/plan/cascade-llamacpp.md", "replies": args.out, "gguf": args.gguf, "server": argv[1:],
           "spec": spec, "draft": args.draft or None,
           "cap": CAP, "think_budget": THINK_BUDGET, "decoding": {"draw": {**A.DECODING, "samplers": SAMPLERS}, "off": OFF},
           "start_checks": checks, "asked": len(asked), "complete": len(rows) == len(asked), **summary(rows),
           "cracks": cracks_of(rows, checks)}
    (ROOT / args.json).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    say(f"{out['tasks']} of {len(asked)} tasks; "
        + (f"picks {out['picks']}; {out['seconds']['mean']} s a task mean, {out['seconds']['median']} median; " if rows else "")
        + f"wrote {args.json}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default=M.BASE)
    ap.add_argument("--tools", default=str(D.TOOLS), help="the Dory fork's tools directory (its built server)")
    ap.add_argument("--gguf", required=True, help="the GGUF to serve (hit 1's pick)")
    ap.add_argument("--out", required=True, help="the rows, one a task (docs/log/eval/<row>/standard-replies.jsonl)")
    ap.add_argument("--json", default=OUT, help="the run's summary")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sets", default=M.SETS)
    ap.add_argument("--limit", type=int, default=0, help="the first N tasks of each set (0: all)")
    ap.add_argument("--tasks", default="", help="only these task ids, comma-separated, in this order (the smoke)")
    ap.add_argument("--slots", type=int, default=SLOTS, help="the server's slots: the draw's samples run one to a slot")
    ap.add_argument("--spec", default="", choices=("", *M.SPEC_TYPES),
                    help="the fork's speculative decoding for the greedy replies (hit 1b); the draws ask not to be drafted")
    ap.add_argument("--draft", default="", help="draft-dspark: the drafter GGUF (minicpm_gguf.py --mode convert --drafter)")
    ap.add_argument("--draft-n-max", type=int, default=M.DSPARK_N_MAX)
    ap.add_argument("--timeout", type=float, default=900.0, help="a stream's read timeout: longer than a heat pause")
    ap.add_argument("--port", type=int, default=M.PORT)
    ap.add_argument("--cool-at", type=float, default=S1.COOL_AT)
    ap.add_argument("--cool-to", type=float, default=S1.COOL_TO)
    ap.add_argument("--stop-at", type=float, default=S1.STOP_AT)
    ap.add_argument("--max-wait", type=float, default=S1.MAX_WAIT)
    ap.add_argument("--start-below", type=float, default=75.0, help="wait for the CPU to cool below this first")
    args = ap.parse_args(argv)
    if args.slots < CAP - 1:
        raise SystemExit(f"--slots {args.slots}: the draw's {CAP - 1} samples run at once, one to a slot")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
