#!/usr/bin/env python3
"""Wall 3's budget close (the registration: docs/plan/wall3-close-claim.md): when a think reply is still thinking
at its budget, close the thinking and let the model answer from what it has thought.

On LiveCodeBench v6 the stock MiniCPM5-2B was still thinking at 13,824 new tokens on 375 of 1,055 problems, and
none of those replies holds code; of the think replies that ended, 92.65% passed. This reads a seeded sample of
30 of the 375. Each is thought again on the product runtime (the stock q8_0 GGUF with the stock drafter on
llama.cpp, greedy, the harness's prompt sent as token ids, the cascade's request); a thought cut at the budget is
closed with the bridge's registered early-stop text (Qwen3's own budget forcing, row A38 step 6) by prefill, and
the answer is generated from there to the board's 768 new tokens. The replies are scored by the harness's own
scorer, and the read says how many of the closed replies passed, with exact bounds. An attempt: a direction,
never a row.

    python3 scripts/lcb_close.py --mode choose --tasks runs/lcb-v6/wall3-close-tasks.json
    python3 scripts/lcb_close.py --mode run --tasks runs/lcb-v6/wall3-close-tasks.json \\
        --out docs/log/eval/lcb-v6-minicpm5/replies-think-close-sample.jsonl --score <score.json>
    python3 scripts/lcb_close.py --mode read --tasks ... --rows <rows> --score <score> --json <read>
"""
from __future__ import annotations

import argparse
import http.client
import json
import random
import sys
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import lcb_sample_read as SR  # noqa: E402  the exact bounds
import lcb_v6 as L  # noqa: E402  the harness's prompt, extraction, scorer and its selfcheck

THINK_ROWS = "docs/log/eval/lcb-v6-minicpm5/replies-budget13824-think.jsonl"
MODE = "think-close"
SAMPLE, SEED = 30, 20261128          # the registered sample of the 375
THINK_BUDGET, ANSWER_TOKENS = 13824, 768
BAR = 0.10                           # the one-sided 95% lower bound of the closed replies' pass share
ERRORS = (-1, -5)                    # the scorer's own faults (the worker, the runner): never a verdict on the code


def say(message: str) -> None:
    print(f"[lcb-close] {message}", flush=True)


# ---- the sample ---------------------------------------------------------------------------------------------------------

def cut_ids(rows: list[dict]) -> list[str]:
    """The think replies that were still thinking at the budget, by id, sorted."""
    return sorted(r["question_id"] for r in rows if r.get("finish") == "length")


def choose(ids: list[str], n: int = SAMPLE, seed: int = SEED) -> list[str]:
    """The registered sample: the ids sorted, one Fisher-Yates shuffle under ``seed``, the first ``n``."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return ids[:n]


def choose_doc(rows: list[dict], n: int, seed: int) -> dict:
    ids = cut_ids(rows)
    picked = choose(ids, n, seed)
    return {"what": "wall 3's budget close: the registered sample of the think replies still thinking at the "
                    "budget (docs/plan/wall3-close-claim.md), written before any decode",
            "from": THINK_ROWS, "seed": seed, "n": len(picked), "of": len(ids), "ids": picked}


# ---- one completion -----------------------------------------------------------------------------------------------------

def reply(events, clock=time.perf_counter) -> dict:
    """One streamed completion read to its end: the text, the server's token ids, how it stopped, its timings."""
    t0, text, ids, n, final = clock(), "", [], 0, None
    try:
        for ev in events:
            if ev.get("error"):
                raise RuntimeError(f"the server refused a completion: {ev['error']}")
            piece, got = ev.get("content") or "", [int(t) for t in ev.get("tokens") or []]
            text += piece
            ids += got
            if ev.get("stop"):
                final = ev
                break
            n += len(got) or (1 if piece else 0)
    finally:
        getattr(events, "close", lambda: None)()              # a generator's close drops the connection
    timings = (final or {}).get("timings") or {}
    kind = None if final is None else (final.get("stop_type") or ("limit" if final.get("stopped_limit") else
                                                                  "word" if final.get("stopped_word") else "eos"))
    return {"text": text, "ids": ids, "seconds": round(clock() - t0, 3),
            "new_tokens": int(timings.get("predicted_n") or (final or {}).get("tokens_predicted") or n),
            "stop": kind, "stopping_word": (final or {}).get("stopping_word") or None,
            "decode_tok_s": timings.get("predicted_per_second"), "prompt_n": timings.get("prompt_n"),
            "cache_n": timings.get("cache_n"), "prompt_ms": timings.get("prompt_ms"),
            "draft_n": timings.get("draft_n"), "draft_n_accepted": timings.get("draft_n_accepted")}


def think(events, close_id: int, close_text: str) -> dict:
    """The thought read to its end and named: `closed` (it wrote its own close), `cut` (the budget ended it) or
    `ended` (the model stopped without closing). Its ids stop before the close, when there is one."""
    got = reply(events)
    text, ids = got["text"], list(got["ids"])
    closed = close_id in ids or close_text in text
    if close_id in ids:
        ids = ids[:ids.index(close_id)]
    if close_text in text:
        text = text[:text.index(close_text)]
    cut = got["stop"] == "limit"
    return {**{k: v for k, v in got.items() if k not in ("text", "ids")}, "text": text, "ids": ids,
            "closed": closed, "cut": not closed and cut, "ended": not closed and not cut}


def outcome(th: dict) -> str:
    if th["closed"]:
        return "closed_by_itself"
    if th["cut"]:
        return "cut"
    if th["ended"]:
        return "ended_unclosed"
    raise SystemExit(f"a thought of a fourth kind: stop {th['stop']!r}")


def prompt_ids(tok, messages: list[dict]) -> list[int]:
    """The harness's think prompt: the chat template with the generation prompt and ``enable_thinking=True``,
    tokenized without the tokenizer's own special tokens (the template writes the beginning-of-text token itself).
    MiniCPM5's template then ends by OPENING the think block (``<think>`` and a line break: two tokens), which is
    what the committed think rows' prompts hold. The first smoke rendered it without the keyword, two tokens
    short, and its control caught that (0 of 4 counts equal): a thought then began outside an opened block."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return [int(t) for t in tok(text, add_special_tokens=False)["input_ids"]]


def close_row(stock: dict, tok, ask, C, P, M, close_id: int, early: list[int], *, gguf: str, spec: str | None,
              model: str, think_budget: int = THINK_BUDGET, answer_tokens: int = ANSWER_TOKENS,
              clock=time.perf_counter) -> dict:
    """One sampled row: its thought on this runtime, its outcome, the close where the budget ended it, and the answer.
    The thought's token ids are not written (13,824 numbers a row): their count is, with the server's own prompt
    counts, which is what the read's controls compare."""
    t0 = clock()
    ids = prompt_ids(tok, stock["messages"])
    # The thought's prompt is not cached across rows: the server's prompt count is then the whole prompt, which the
    # read compares with the committed row's. The answer's prompt is cached (it is the thought's own sequence).
    thought = ask({**C.request(ids, think_budget, 0, stops=[P.THINK_CLOSE, *M.STOPS]), "cache_prompt": False})
    th = think(thought, close_id, P.THINK_CLOSE)
    kind = outcome(th)
    close_ids = list(early) if kind == "cut" else ([close_id] if kind == "closed_by_itself" else [])
    ans = reply(ask(C.request(ids + th["ids"] + close_ids, answer_tokens, 0, stops=list(M.STOPS)))) if close_ids else None
    content = (ans or {}).get("text") or ""
    return {"question_id": stock["question_id"], "mode": MODE, "gguf": gguf, "spec": spec, "model": model,
            "runtime": "llama.cpp q8_0 + DSpark (decision 119)" if spec == "draft-dspark" else "llama.cpp q8_0, no drafter",
            "messages": stock["messages"], "reply": content, "reasoning_chars": len(th["text"]),
            "finish": "stop" if ans and ans["stop"] != "limit" else "length",
            "usage": {"completion_tokens": th["new_tokens"] + len(close_ids) + ((ans or {}).get("new_tokens") or 0),
                      "prompt_tokens": th["prompt_n"]},
            "seconds": round(clock() - t0, 3), "decode_tok_s": th.get("decode_tok_s"),
            "extracted": L.extract_code(content),
            "decoding": {"temperature": 0, "top_p": 1, "max_tokens": answer_tokens},
            "outcome": kind, "prompt": {"n": th["prompt_n"], "cache_n": th.get("cache_n")},
            "thought": {"n_ids": len(th["ids"]), "seconds": th["seconds"], "new_tokens": th["new_tokens"],
                        "stop": th["stop"], "decode_tok_s": th.get("decode_tok_s"), "draft_n": th.get("draft_n"),
                        "draft_n_accepted": th.get("draft_n_accepted")},
            "close_ids": len(close_ids),
            "answer": None if ans is None else {k: v for k, v in ans.items() if k not in ("text", "ids")}}


# ---- the read -----------------------------------------------------------------------------------------------------------

def counts(flags: list[bool]) -> dict:
    k, n = sum(1 for f in flags if f), len(flags)
    return {"k": k, "n": n, "share": round(k / n, 4) if n else None,
            "two_sided95": [round(100 * x, 2) for x in SR.exact_interval(k, n)] if n else None,
            "one_sided95_lower": round(100 * SR.exact_lower(k, n), 2) if n else None}


def read_doc(tasks: dict, rows: list[dict], verdicts: dict, think_rows_of: dict, partial: bool = False) -> dict:
    """What the closed replies did, against the registered bar, with its controls and its words. ``partial`` is the
    smoke's read: the sample's first rows, and never a verdict (a smoke of four reads its controls, not a rate)."""
    controls = []
    ids = tasks["ids"]

    def control(name: str, holds: bool, detail: str) -> None:
        controls.append({"control": name, "holds": bool(holds), "detail": detail})

    if partial:
        control("the rows are the registered sample's first rows", ids[:len(rows)] == [r["question_id"] for r in rows],
                f"{len(rows)} of {len(ids)} rows, in the sample's order")
    else:
        control("the rows are the registered sample, whole", sorted(r["question_id"] for r in rows) == sorted(ids),
                f"{len(rows)} rows for {len(ids)} chosen")
    committed = {r["question_id"]: (think_rows_of.get(r["question_id"], {}).get("usage") or {}).get("prompt_tokens")
                 for r in rows}
    mine = {r["question_id"]: r["prompt"]["n"] for r in rows}
    wrong = [q for q, n in committed.items() if mine[q] != n]
    detail = ", ".join(f"{q}: {mine[q]} against {committed[q]}" for q in wrong[:4])
    control("the prompt is the harness's: its token count equals the committed row's", not wrong,
            f"{len(rows) - len(wrong)} of {len(rows)} equal" + (f" ({detail})" if detail else ""))

    def whole(got: dict) -> int:
        """A request's prompt as the server counts it: what it processed and what it took from the cache."""
        return (got.get("prompt_n") or 0) + (got.get("cache_n") or 0)

    off = [r["question_id"] for r in rows if r["outcome"] == "cut" and
           whole(r["answer"]) != r["prompt"]["n"] + r["thought"]["n_ids"] + r["close_ids"]]
    control("the close was prefill: the answer's prompt is the prompt, the thought and the close together", not off,
            f"{len(rows) - len(off)} of {len(rows)} equal ({off[:4]} off)")
    control("every sampled row was scored", all(r["question_id"] in verdicts for r in rows),
            f"{sum(1 for r in rows if r['question_id'] in verdicts)} of {len(rows)}")
    errors = [q for q in verdicts if verdicts[q] is None]
    control("not every verdict is a scoring error", not (verdicts and len(errors) == len(verdicts)),
            f"{len(errors)} errors of {len(verdicts)}")
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["outcome"], []).append(r)
    closed = by.get("cut", [])
    got = {"closed": counts([verdicts.get(r["question_id"]) is True for r in closed]),
           "closed_that_answered": counts([r["answer"]["stop"] != "limit" for r in closed]),
           "closed_with_code": counts([bool((r.get("extracted") or "").strip()) for r in closed])}
    k, n, lower = got["closed"]["k"], got["closed"]["n"], got["closed"]["one_sided95_lower"]
    all_cut = tasks.get("of")
    if partial:
        verdict, met = f"a smoke of {len(rows)} rows, read for its controls: never a rate", None
    elif closed and lower is not None and lower / 100 > BAR:
        projected = round(k / n * all_cut, 1)
        verdict = (f"a crack: with the thinking closed at the budget, {k} of {n} replies that were still thinking "
                   f"ended as answers that pass (one-sided 95% lower bound {lower}); projected on the {all_cut} cut "
                   f"think replies, about {projected} passes and {round(projected / 10.55, 2)} points of the think row")
        met = True
    elif closed:
        verdict = (f"the close at the budget is not shown to recover replies at this size: {k} of {n} passed "
                   f"(one-sided 95% lower bound {lower}); hit again, or change design")
        met = False
    else:
        verdict, met = "no reply was cut at the budget in this run: nothing was closed, nothing is read", None
    speeds = sorted(r["thought"]["decode_tok_s"] for r in rows if r["thought"].get("decode_tok_s"))
    answer_seconds = sorted(r["answer"]["seconds"] for r in closed)
    think_seconds = sorted(r["thought"]["seconds"] for r in rows)
    failed = sum(1 for r in closed if r["answer"]["stop"] != "limit") - k
    unanswered = sum(1 for r in closed if r["answer"]["stop"] == "limit")
    return {"what": "wall 3's budget close read: the think replies still thinking at the budget, closed and answered, "
                    "scored by the harness's scorer (an attempt at its size; never a row)",
            "registration": "docs/plan/wall3-close-claim.md", "mode": MODE, "smoke": partial,
            "sample": {"n": tasks["n"], "of": all_cut, "seed": tasks.get("seed")},
            "decode": {"think_budget": THINK_BUDGET, "answer_tokens": ANSWER_TOKENS, "greedy": True},
            "controls": controls, "controls_hold": all(c["holds"] for c in controls),
            "outcomes": {name: len(group) for name, group in sorted(by.items())},
            "closed_by_itself": {"rows": len(by.get("closed_by_itself", [])),
                                 "passed": sum(1 for r in by.get("closed_by_itself", [])
                                               if verdicts.get(r["question_id"]) is True)},
            **got,
            "bar": {"one_sided95_lower_above": BAR, "met": met}, "verdict": verdict,
            "reference": {"finished_think_pass_share": 92.65,
                          "what": "the think replies that ended at 13,824 (lcb-v6-budget-read-final.json)"},
            "floor": {"passed": 0, "what": "the cut replies pass nothing today"},
            "ceiling": {"passed": n, "what": "every closed reply passes"},
            "speed": {"think_tok_s_median": speeds[len(speeds) // 2] if speeds else None,
                      "think_seconds_median": think_seconds[len(think_seconds) // 2] if think_seconds else None,
                      "answer_seconds_median": answer_seconds[len(answer_seconds) // 2] if answer_seconds else None,
                      "seconds_total": round(sum(r["seconds"] for r in rows), 1)},
            "cracks": ([] if met else ([
                {"cell": "closed replies that answered and failed", "number": max(failed, 0), "expected": 0,
                 "cheapest_probe": "their code against the tests, on disk", "cost": "CPU"},
                {"cell": "closed replies that did not answer within the allowance", "number": unanswered,
                 "expected": 0,
                 "cheapest_probe": "their text: a second loop after the close? (lcb_cut_read.py's measures)",
                 "cost": "CPU"}] if closed else []))}


# ---- the run ------------------------------------------------------------------------------------------------------------

def start_checks(port: int, tok, messages: list[list[dict]], timeout: float) -> dict:
    """The cascade's start checks on this run's prompts: the GGUF's vocabulary against the HF tokenizer's on the
    harness's own prompts, the block's close rendered as the stop string looks for it, and the early-stop ids
    rendered as the early-stop text (a close that does not render could never stop a thought)."""
    import bench_product as P
    import minicpm_gguf as M
    from jepa.mind import bridge as B

    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
    out = M.vocab_check(port, tok, texts, [m[-1]["content"] for m in messages], timeout)
    _open, close_id, early = B.think_budget_ids(tok)
    close = M.post_json(port, "/detokenize", {"tokens": [close_id]}, timeout).get("content")
    said = M.post_json(port, "/detokenize", {"tokens": list(early)}, timeout).get("content")
    out.update(close_renders=close == P.THINK_CLOSE, early_stop_renders=said == B.THINK_EARLY_STOP,
               close_text=close)
    out["holds"] = bool(out["holds"] and out["close_renders"] and out["early_stop_renders"])
    return out


def score_rows(rows: list[dict], data_dir: str) -> dict:
    """The harness's scorer on every row's extracted code: `{id: true, false or None}`, None for a fault of the
    scoring path; its selfcheck runs first, through the production route."""
    from concurrent.futures import ProcessPoolExecutor

    L.selfcheck_scoring(None)
    wanted = {r["question_id"] for r in rows}
    scratch = Path(data_dir) / "close-score-scratch"
    found = L.write_payloads(Path(data_dir), wanted, scratch)
    if found != len(wanted):
        raise SystemExit(f"{len(wanted) - found} ids are not in release_v6")
    jobs = [(scratch / f"{r['question_id']}.json", r["extracted"], L.TEST_TIMEOUT) for r in rows]
    out = {}
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            for r, (results, _meta) in zip(rows, pool.map(L._score_task, jobs, chunksize=1)):
                out[r["question_id"]] = None if (not results or any(x in ERRORS for x in results)) \
                    else all(x is True for x in results)
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)
    return out


def smoke_rows(ids: list, have: set, limit: int) -> list:
    """The rows a run still decodes: without a limit every row not yet done; the smoke's are the sample's FIRST N,
    done or not. (On 2026-12-02 a resumed smoke whose file held its four decoded the NEXT four, and its read then
    refused the eight: the job stopped eight minutes in.)"""
    return [q for q in ids[:limit] if q not in have] if limit else [q for q in ids if q not in have]


def rows_are_readable(ids: list, rows: list, limit: int) -> bool:
    """Whether the rows on disk may be scored and read as a part: the sample's first rows, in the sample's order,
    and at least as many as the run set out to decode (the smoke's N; without a limit, all of them)."""
    got = [r["question_id"] for r in rows]
    return bool(got) and ids[:len(got)] == got and len(got) >= min(limit or len(ids), len(ids))


def run(args) -> int:
    import a55_simple as S1
    import bench_product as P
    import cascade_gguf as C
    import codegen as G
    import dory_llamacpp as D
    import minicpm_gguf as M
    import thermal_probe as TP
    from jepa.mind import bridge as B
    from transformers import AutoTokenizer

    tasks = json.loads((ROOT / args.tasks).read_text(encoding="utf-8"))
    stock = {r["question_id"]: r for r in L.iter_lines_of_replies(ROOT / THINK_ROWS)}
    lost = [q for q in tasks["ids"] if q not in stock]
    if lost:
        raise SystemExit(f"{THINK_ROWS} holds no row for {lost[:4]}: the sample was not drawn from it")
    p = M.fork_paths(args.tools)
    gguf = ROOT / args.gguf
    if not M.usable_gguf(gguf):
        raise SystemExit(f"{args.gguf} is no usable GGUF: minicpm_gguf.py --mode convert comes first")
    out = ROOT / args.out
    if out.exists() and not args.resume:
        raise SystemExit(f"{args.out} exists: --resume goes on from it, or move it aside")
    have = {q for q, mode in L.done_keys(out) if mode == MODE}
    todo = smoke_rows(tasks["ids"], have, args.limit)
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, **G.pinned(args.base))
    _open, close_id, early = B.think_budget_ids(tok)
    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine")
    seen: dict = {}
    spec = args.spec or None
    draft = str(ROOT / args.draft) if args.draft else None
    if spec == "draft-dspark" and not (draft and Path(draft).exists()):
        raise SystemExit(f"no drafter GGUF at {args.draft!r}: minicpm_gguf.py --mode convert --drafter comes first")
    argv = M.server_args(p["server"], str(gguf), port=args.port, ctx=args.ctx, parallel=1, spec=spec, draft=draft,
                         draft_n_max=args.draft_n_max)

    def ask(body: dict):
        return C.stream_completion(args.port, body, args.timeout)

    if todo:
        out.parent.mkdir(parents=True, exist_ok=True)
        log = Path(args.tools) / f"lcb-close-{gguf.stem}{'-' + spec if spec else ''}.log"
        try:
            with D.serving(args, p["server"], str(gguf), 1, log, seen, argv=argv) as proc:
                up = D.ready(args.port, proc, log=log)
                say(f"llama-server on {gguf.name}{' + ' + spec if spec else ''} ready in {up:.1f} s; {len(todo)} "
                    f"rows to go, {len(have)} done; VRAM {D.vram_mib()} MiB")
                checks = start_checks(args.port, tok, [stock[q]["messages"] for q in todo[:3]], args.timeout)
                (out.parent / "think-close-vocab-check.json").write_text(
                    json.dumps({"gguf": gguf.name, **checks}, indent=1) + "\n", encoding="utf-8")
                if not checks["holds"]:
                    raise SystemExit(f"the start checks do not hold: {checks}")
                say(f"start checks hold: tokenize {checks['tokenize_equal']}/{checks['texts']}, the close renders, "
                    f"the early stop renders")
                with open(out, "a", encoding="utf-8") as fh:
                    for n, q in enumerate(todo, start=1):
                        guard.check()
                        try:
                            row = close_row(stock[q], tok, ask, C, P, M, close_id, early, gguf=gguf.name, spec=spec,
                                            model=args.base, think_budget=args.think_budget,
                                            answer_tokens=args.answer_tokens)
                        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError,
                                OSError) as exc:
                            if seen.get("overheat"):               # the watch ended the server; the relay resumes this
                                raise TP.Overheat(seen["overheat"]) from exc
                            raise
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                        said = row["answer"]["stop"] if row["answer"] else "none"
                        say(f"  {n}/{len(todo)} {q}: thought {row['outcome']} ({row['thought']['new_tokens']} tokens "
                            f"in {row['thought']['seconds']} s); answer {said}; CPU hottest {guard.hottest} °C")
        except S1.OVERHEATS as exc:
            say(f"STOPPED: {exc}. The rows so far are in {args.out}; --resume goes on from them.")
            return S1.OVERHEAT_EXIT
    rows = list(L.iter_lines_of_replies(out))
    whole = sorted(r["question_id"] for r in rows) == sorted(tasks["ids"])
    part = rows_are_readable(tasks["ids"], rows, args.limit)
    if not (whole or part):
        say(f"{len(rows)} of {len(tasks['ids'])} rows on disk: the sample is not whole, so it is not scored")
        return 0
    verdicts = score_rows(rows, args.data_dir)
    path = ROOT / args.score
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"what": "the harness's scorer on the budget close's sampled rows: a verdict a row "
                                       "(true, false), or null for a fault of the scoring path",
                                "rows": str(args.out), "scorer": "lcb_v6._score_task at the harness's test timeout",
                                "verdicts": verdicts}, indent=1) + "\n", encoding="utf-8")
    say(f"scored {len(verdicts)} rows: {sum(1 for v in verdicts.values() if v is True)} pass, "
        f"{sum(1 for v in verdicts.values() if v is None)} scoring faults; wrote {args.score}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=("choose", "run", "read"))
    ap.add_argument("--tasks", default="runs/lcb-v6/wall3-close-tasks.json")
    ap.add_argument("--n", type=int, default=SAMPLE, help="choose: the sample's size")
    ap.add_argument("--seed", type=int, default=SEED, help="choose: the shuffle's seed")
    ap.add_argument("--think-budget", type=int, default=THINK_BUDGET)
    ap.add_argument("--answer-tokens", type=int, default=ANSWER_TOKENS)
    ap.add_argument("--base", default="openbmb/MiniCPM5-2B")
    ap.add_argument("--gguf", default="runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf")
    ap.add_argument("--tools", default="runs/dory")
    ap.add_argument("--spec", default="draft-dspark", choices=("", "ngram-simple", "draft-dspark"))
    ap.add_argument("--draft", default="runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf")
    ap.add_argument("--draft-n-max", type=int, default=7)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--data-dir", default="runs/lcb-v6-data")
    ap.add_argument("--out", default="docs/log/eval/lcb-v6-minicpm5/replies-think-close-sample.jsonl")
    ap.add_argument("--score", default="docs/log/frontier/wall3-close-score.json")
    ap.add_argument("--rows", default="docs/log/eval/lcb-v6-minicpm5/replies-think-close-sample.jsonl")
    ap.add_argument("--json", default="docs/log/frontier/wall3-close-read.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="run: only the sample's first N rows (the smoke)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="read: the smoke's read of the sample's first rows; its controls, never a rate")
    ap.add_argument("--cool-at", type=float, default=85.0)
    ap.add_argument("--cool-to", type=float, default=75.0)
    ap.add_argument("--stop-at", type=float, default=90.0)
    ap.add_argument("--max-wait", type=float, default=600.0)
    ap.add_argument("--start-below", type=float, default=0.0)
    args = ap.parse_args(argv)
    if args.mode == "choose":
        doc = choose_doc(list(L.iter_lines_of_replies(ROOT / THINK_ROWS)), args.n, args.seed)
        path = ROOT / args.tasks
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        say(f"{doc['n']} of {doc['of']} cut think replies, seed {doc['seed']}: {doc['ids'][:5]} ...; wrote {args.tasks}")
        return 0
    if args.mode == "run":
        return run(args)
    tasks = json.loads((ROOT / args.tasks).read_text(encoding="utf-8"))
    rows = list(L.iter_lines_of_replies(ROOT / args.rows))
    verdicts = json.loads((ROOT / args.score).read_text(encoding="utf-8"))["verdicts"]
    stock = {r["question_id"]: r for r in L.iter_lines_of_replies(ROOT / THINK_ROWS)}
    doc = read_doc(tasks, rows, verdicts, stock, partial=args.allow_partial)
    path = ROOT / args.json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for c in doc["controls"]:
        say(f"{'holds' if c['holds'] else 'FAILS'}: {c['control']} -- {c['detail']}")
    c = doc["closed"]
    say(f"closed {c['n']}: answered {doc['closed_that_answered']['k']}, with code {doc['closed_with_code']['k']}, "
        f"passed {c['k']} (two-sided 95% {c['two_sided95']}, one-sided lower {c['one_sided95_lower']})")
    say(f"bar met: {doc['bar']['met']}; verdict: {doc['verdict']}")
    return 0 if doc["controls_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
