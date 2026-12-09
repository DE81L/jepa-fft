#!/usr/bin/env python3
"""Row A38 step 9's guard (a): A39 v2's long answers with no system message (`docs/plan/endgame.md`, "A38 step 9,
pre-registered 2026-10-04 before any code: no system message on an impersonal task turn that recalls nothing").

    .venv/bin/python scripts/a38_step9_long.py --mode run --json docs/log/a38-step9-long.json --resume
    python3 scripts/a38_step9_long.py --mode score --json docs/log/a38-step9-long.json

Step 8's long-answer guard ran the chat verb's line over the whole of `configs/a39v2-long-test.txt` as one
conversation and tested nothing of step 8: every task turn after the first recalled a reply the self memory had kept,
so every one kept its system message. Step 9's guard asks A39 v2's 80 long requests (40 explain, 40 code, the cells
read from the script's ``# cell:`` lines by `build_long_answers.parse_script`; its tell and ask turns are not asked)
each as a new user's first turn on a fresh memory, so an impersonal one goes with no system message.

``--mode run`` (GPU). Before the model loads, each request is read on the stub product under A41 v1.2 with the setting
at "impersonal" (`bench_product.stub_seeing`): its task reading, whether it is about the user, and whether its prompt
went bare -- what the GPU run should do; nothing is refused, because a request that is no task, or one about the user,
keeps its system message and the guard reports how many went bare. Then the shipped assistant is loaded once
(`bench_product.load_product_mind`), its thinking controls read, and row A38 step 9's arm set and read back
(`bench_product.step9_specs`, `STEP9_READ_BACK`: step 6's thinking line and the setting). Each request is a new user's
first turn (memory reset, no history) streamed into chat.py's own sink (`chat.StreamOut`, its output discarded), its
first byte timed as chat.py times it -- from the turn's start to the first piece -- and recorded in chat.py's metrics'
form: the bridge's counters read before and after the turn (the clock's and the budget's cuts, trims, new tokens, the
loop stop, the thinking and the blocks the budget closed) and the turn's reading (``task_turn``, ``about_user``,
``no_system``). The JSON is rewritten after every turn; ``--resume`` continues it, asking again only what is missing or
raised.

The score is A39's own reading of the turns (`eval_long_answers.score_arm`), and the bars are fields
(``verdict.passes``): not cut >= 0.95 per cell, explain and code, and pooled (a turn is cut when the budget, the clock
or the loop stop ended a generation of it, it was trimmed, or its reply ends in "[cut]"; a forced close of the think
block is not a cut), and the first byte <= 3.0 s on every turn. Reported beside them: how many were asked bare, per
cell and against the CPU's reading, the replies left empty, and the peak GPU memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_product as P  # noqa: E402
import build_long_answers as BLA  # noqa: E402  the script's cells, read off its '# cell:' lines
import chat as CH  # noqa: E402  the sink and the counters chat.py measures a turn with
import eval_long_answers as ELA  # noqa: E402  A39's reading of the turns and its bars

from jepa.mind.system import NO_SYSTEM_IMPERSONAL  # noqa: E402

SCRIPT = "configs/a39v2-long-test.txt"
ROW = P.STEP9_ROW
RULE = P.STEP7_RULE
ARM = P.NOSYS_IMPERSONAL
N_LONG = {"explain": 40, "code": 40}   # as registered: A39 v2's 80 long requests
GUARD = ("Long answers with no system message: A39 v2's 80 long requests (40 explain, 40 code), each a new user's "
         "first turn on a fresh memory through step 9's arm, so an impersonal one goes with no system message; not cut "
         ">= 0.95 per cell and pooled, and the first byte <= 3.0 s on every turn; how many were asked bare reported")
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def long_requests(path) -> list[dict]:
    """The script's long requests in order, each with its cell and template; refused unless they are A39 v2's 40
    explain and 40 code requests."""
    rows = [r for r in BLA.parse_script(path) if r["cell"] in BLA.LONG_CELLS]
    got = {cell: sum(1 for r in rows if r["cell"] == cell) for cell in BLA.LONG_CELLS}
    if got != N_LONG:
        raise SystemExit(f"{path}: {got} long requests, and the guard is registered on {N_LONG}")
    return rows


def cpu_reading(requests: list[dict], *, product=None) -> dict:
    """Each request a new user's first turn on the stub product under A41 v1.2 with the setting at "impersonal": its
    routes, task reading, whether it is about the user, and whether its prompt went bare. ``product`` stands in for
    the stub (a test's)."""
    mind, seen = P.stub_seeing(RULE, NO_SYSTEM_IMPERSONAL, product)
    per = []
    for r in requests:
        got = P.step9_reading(mind, seen, r["text"])
        per.append({"routes": got["routes"], "task_turn": got["task_turn"], "about_user": got["about_user"],
                    "bare": got["no_system"] > 0})
    return {"rule": RULE, "setting": NO_SYSTEM_IMPERSONAL, "n": len(per), "bare": sum(p["bare"] for p in per),
            "bare_by_cell": {cell: sum(1 for p, r in zip(per, requests) if p["bare"] and r["cell"] == cell)
                             for cell in BLA.LONG_CELLS},
            "per_request": per}


def ask(mind, text: str) -> dict:
    """One request as a new user's first turn, measured as `scripts/chat.py` measures a turn: the bridge's counters
    read before and after it, its sink begun on the turn's clock, and the turn kept in chat.py's metrics' form, with
    the reasoning as its length only (the reply is the answer the user was shown)."""
    mind.reset_memory()
    bridge = mind.bridge
    clock_before, trims_before = CH.bridge_counts(mind)
    cut_before, grew_before = CH.bridge_tokens(mind)
    loops_before = CH.bridge_loops(mind)
    thought_before, open_before, forced_before = CH.bridge_thinking(mind)
    bare_before = int(getattr(bridge, "n_no_system", 0))
    sink = CH.StreamOut(write=lambda piece: None)
    t = time.time()
    sink.begin(t)
    reply, answers, routes = mind.turn_detail(text, history=[], assistant=True, stream=sink)
    seconds = time.time() - t
    clock_after, trims_after = CH.bridge_counts(mind)
    cut_after, grew_after = CH.bridge_tokens(mind)
    loops_after = CH.bridge_loops(mind)
    thought_after, open_after, forced_after = CH.bridge_thinking(mind)
    streamed = sink.n > 0
    turn = getattr(mind, "last_turn", None) or {}
    return {"input": text, "reply": str(reply), "seconds": seconds, "kind": "question" if answers else "statement",
            "route": routes[0] if routes and len(set(routes)) == 1 else ("mixed" if routes else None),
            "routes": [str(r) for r in routes],
            "bridge_hit_time": clock_after - clock_before, "bridge_trimmed": trims_after - trims_before,
            "bridge_hit_tokens": cut_after - cut_before, "bridge_new_tokens": grew_after - grew_before,
            "bridge_hit_loop": loops_after - loops_before,
            "first_byte_s": sink.first_s if streamed else seconds, "streamed": streamed,
            "thinking_chars": [len(x) for x in list(getattr(bridge, "thoughts", []))[thought_before:thought_after]],
            "bridge_think_open": open_after - open_before, "think_forced": forced_after - forced_before,
            "task_turn": turn.get("task_turn"), "about_user": turn.get("about_user"),
            "no_system": int(getattr(bridge, "n_no_system", 0)) - bare_before, "error": None}


def key(n: int) -> str:
    return f"t{n:02d}"


def score(state: dict, *, n_boot: int, seed: int) -> dict:
    """A39's reading of the turns (`eval_long_answers.score_arm`, on the requests as its script) and the guard's bars
    as fields; None until every request has a turn that did not raise."""
    requests = state["requests"]
    turns = [state["turns"].get(key(n)) for n in range(1, len(requests) + 1)]
    if not requests or any(t is None or t.get("error") for t in turns):
        return {"complete": False, "score": None, "verdict": None}
    metrics = {"transcript": turns, "a39": {"peak_gpu_mb": state.get("peak_gpu_mb")},
               "config": {"stream": True, "bridge_chat_max_new_tokens": P.V2_CHAT_MAX_NEW_TOKENS,
                          "history_tokens": P.V2_HISTORY_TOKENS, "git_head": state.get("git_head")}}
    arm = ELA.score_arm(metrics, requests, n_boot=n_boot, seed=seed)
    cpu = (state.get("cpu") or {}).get("per_request") or []
    bare = [bool(t.get("no_system")) for t in turns]
    reported = {"asked_bare": sum(bare),
                "asked_bare_by_cell": {cell: sum(1 for b, r in zip(bare, requests) if b and r["cell"] == cell)
                                       for cell in BLA.LONG_CELLS},
                "cpu_bare": (state.get("cpu") or {}).get("bare"),
                "differ_from_cpu": [key(n) for n, (b, c) in enumerate(zip(bare, cpu), 1) if b != c.get("bare")],
                "empty_replies": sum(1 for t in turns if not str(t.get("reply", "")).strip()),
                "think_forced": sum(1 for t in turns if t.get("think_forced")),
                "peak_gpu_mb": state.get("peak_gpu_mb"), "gpu_ok": arm["gpu_ok"]}
    verdict = {"not_cut": {"rule": f"not cut >= {ELA.BARS['not_cut']} per cell (explain, code) and pooled",
                           "explain": arm["cells"]["explain"]["not_cut"]["value"],
                           "code": arm["cells"]["code"]["not_cut"]["value"], "pool": arm["pool"]["not_cut"]["value"],
                           "passes": bool(arm["not_cut_ok"])},
               "first_byte": {"rule": f"the first byte <= {ELA.BARS['first_byte_s']} s on every long turn",
                              "max_s": arm["first_byte"]["max_s"], "passes": bool(arm["first_byte"]["every_turn_ok"])}}
    verdict["passes"] = bool(verdict["not_cut"]["passes"] and verdict["first_byte"]["passes"])
    return {"complete": True, "score": {k: v for k, v in arm.items() if k not in ("told", "ask_tell_turns")},
            "reported": reported, "verdict": verdict}


def run(args, *, load=None) -> dict:
    """``--mode run``: the CPU reading, then every request through the arm, the artefact rewritten after each turn.
    ``load`` stands in for `bench_product.load_product_mind` (a test's stub)."""
    requests = long_requests(args.script)
    cpu = cpu_reading(requests)
    spec = P.step9_specs(RULE)[ARM]
    state = {"script": "scripts/a38_step9_long.py", "row": ROW, "guard": GUARD,
             "pre_registration": P.STEP9_PRE_REGISTRATION, "git_head": P.BG.git_head(), "started_utc": utc(),
             "set": {"path": str(args.script), "sha256": P.BG.sha256_file(args.script), "n": len(requests),
                     "cells": dict(N_LONG)},
             "checkpoint": args.checkpoint, "checkpoint_sha256": P.BG.sha256_file(args.checkpoint),
             "arm": {"name": ARM, "spec": asdict(spec), "what": P.ARM_WHAT[ARM]},
             "protocol": "each request a new user's first turn: memory reset, no history, assistant routes, streamed "
                         "into chat.py's sink, the first byte from the turn's start to its first piece (chat.py's "
                         "StreamOut), the turn recorded in chat.py's metrics' form",
             "requests": requests, "cpu": cpu, "controls": {}, "turns": {}}
    out_path = Path(args.json)
    if args.resume and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for field in ("set", "arm", "checkpoint_sha256"):
            if old.get(field) != state[field]:
                raise SystemExit(f"--resume refused for {args.json}: its {field} changed")
        state["turns"] = {k: v for k, v in (old.get("turns") or {}).items() if not v.get("error")}
        state["resumed_from"] = (old.get("resumed_from") or []) + [old.get("started_utc")]

    def save() -> None:
        state.update(score(state, n_boot=args.boot, seed=args.seed))
        P.BG.write_json(out_path, state)

    if load is None:
        from jepa.encoder import pick_device

        mind = P.load_product_mind(args.checkpoint, args.worth, str(pick_device(args.device)))[0]
    else:
        mind = load(args.checkpoint, args.worth, args.device)[0]
    S6 = P._step6()
    state["controls"] = {"flag_thinking": S6.flag_thinking_control(mind.bridge),
                         "early_stop": S6.early_stop_control(mind.bridge._tokenizer),
                         "effective_settings": P.effective_settings(mind, spec)}
    moved = {k: state["controls"]["effective_settings"].get(k) for k, v in P.STEP9_READ_BACK.items()
             if state["controls"]["effective_settings"].get(k) != v}
    if moved:
        state["stopped"] = f"inside its settings the arm read back {moved}"
        save()
        raise SystemExit(state["stopped"])
    save()
    in_a_row = 0
    with P.arm_settings(mind, spec):
        for n, r in enumerate(requests, 1):
            if key(n) in state["turns"]:
                continue
            try:
                turn = ask(mind, r["text"])
            except Exception as exc:  # noqa: BLE001  recorded, asked again on a resume; five in a row stop
                P._free_cuda()
                turn = {"input": r["text"], "reply": "", "seconds": 0.0, "error": f"{type(exc).__name__}: {exc}"}
            state["turns"][key(n)] = turn
            state.update(CH.peak_gpu_mb())
            save()
            say(f"[{ARM}] {n}/{len(requests)} {r['cell']}: " + (f"error {turn['error']}" if turn["error"] else
                f"{turn['seconds']:.0f}s, first byte {turn['first_byte_s']:.2f}s, no system {turn['no_system']}, "
                f"forced {turn['think_forced']}, cut {ELA.turn_cut(turn)}"))
            in_a_row = in_a_row + 1 if turn["error"] else 0
            if in_a_row >= P.MAX_CONSECUTIVE_ERRORS:
                state["stopped"] = f"{P.MAX_CONSECUTIVE_ERRORS} turns in a row raised; the last: {turn['error']}"
                save()
                raise SystemExit(state["stopped"])
    state["finished_utc"] = utc()
    save()
    return state


def render_md(state: dict) -> str:
    v, rep, sc = state.get("verdict"), state.get("reported") or {}, state.get("score") or {}
    cpu = state.get("cpu") or {}
    lines = ["# A38 step 9 — long answers with no system message (guard a)", "",
             f"git `{(state.get('git_head') or '?')[:12]}`. {state.get('guard')}.", "",
             f"- Requests: {state['set']['n']} from {state['set']['path']} (explain {N_LONG['explain']}, code "
             f"{N_LONG['code']}), each a new user's first turn on a fresh memory through {ARM}.",
             f"- On the stub product (CPU), {cpu.get('bare')} of {cpu.get('n')} would go bare "
             f"({', '.join(f'{c} {k}' for c, k in (cpu.get('bare_by_cell') or {}).items())}).",
             f"- Complete: {state.get('complete')}" + (f"; stopped: {state['stopped']}" if state.get("stopped") else "")
             + "."]
    if not v:
        return "\n".join(lines + ["", "**Not scored yet.**", ""]) + "\n"
    lines += [f"- Asked bare: {rep['asked_bare']} of {state['set']['n']} ("
              + ", ".join(f"{c} {k}" for c, k in rep["asked_bare_by_cell"].items()) + f"); differ from the CPU's reading: "
              f"{', '.join(rep['differ_from_cpu']) or 'none'}. Replies left empty: {rep['empty_replies']}. Blocks closed by "
              f"the budget: {rep['think_forced']}. Peak GPU {rep['peak_gpu_mb']} MB (reported, < 5,600: "
              f"{rep['gpu_ok']}).",
              f"- Median turn {sc.get('whole_turn_long', {}).get('median_s')} s, slowest "
              f"{sc.get('whole_turn_long', {}).get('max_s')} s (reported).", "",
              f"1. {v['not_cut']['rule']}: explain {v['not_cut']['explain']}, code {v['not_cut']['code']}, pooled "
              f"{v['not_cut']['pool']}, passes = {v['not_cut']['passes']}.",
              f"2. {v['first_byte']['rule']}: slowest {v['first_byte']['max_s']} s, passes = {v['first_byte']['passes']}.",
              "", f"**Guard (a) passes: {v['passes']}.**", ""]
    return "\n".join(lines) + "\n"


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "score"), required=True,
                    help="run: every long request through the arm (GPU); score: the bars read again off the JSON")
    ap.add_argument("--json", default="docs/log/a38-step9-long.json")
    ap.add_argument("--md", default=None, help="the .md beside the JSON by default")
    ap.add_argument("--script", default=SCRIPT, help="A39 v2's long-answer set, its cells on '# cell:' lines")
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    md = Path(args.md) if args.md else Path(args.json).with_suffix(".md")
    try:
        if args.mode == "run":
            state = run(args)
        else:
            state = json.loads(Path(args.json).read_text(encoding="utf-8"))
            state.update(score(state, n_boot=args.boot, seed=args.seed))
            P.BG.write_json(args.json, state)
    finally:
        # Rendered from what was last written, however the mode ended, so a stop says why.
        if Path(args.json).is_file():
            md.write_text(render_md(json.loads(Path(args.json).read_text(encoding="utf-8"))), encoding="utf-8")
    say(f"{args.mode}: complete {state.get('complete')}, guard (a) passes "
        f"{(state.get('verdict') or {}).get('passes')}; wrote {args.json} and {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
