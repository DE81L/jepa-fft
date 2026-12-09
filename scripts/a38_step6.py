#!/usr/bin/env python3
"""Row A38 step 6: thinking with Qwen3's own budget, the benchmark half (`docs/plan/endgame.md`, "A38
step 6, pre-registered 2026-10-02 before any code"; `docs/research/06-iterative-refinement-and-beyond-gpu.md`,
Part D).

Step 4 measured thinking on the chat route at 2,048 tokens. It was the strongest arm on four tasks and
lost HumanEval, because 58 of its 68 failures there were think blocks that never closed. Qwen3 ships a
remedy (`qwen3-tech`, `qwen-quickstart-budget`): a block still open after B tokens gets a fixed sentence
and ``</think>``, and the model answers from what it has thought. The arm here is the shipped line with
``--think --think-budget 1536``: B = 1,536, then the shipped 2,048-token chat cap for the answer, greedy,
loop stop off, no tools, A41 v1.1's routing. That is `bench_product`'s ``product-v2-think-budget`` read
through ``arm_specs("v1.1")``, which drives the product's own flag (`bridge.TextBridge.think_budget`).

Greedy decoding is identical up to B. So a step-4 thinking reply that went to chat whole, that v1.1's
plan sends there the same way, that ended within B tokens with its block closed, and that was not cut,
is the same reply here, and it carries over. Every other item is re-run (`carry_reasons`). Before any bar:

* **the carry-over check**: ``--check`` carried items per task, drawn by seed, are re-run and must
  reproduce step 4's reply byte for byte, in step 4's form (what the model wrote, think block included:
  `bench_product.product_turn`'s ``as_written``). One mismatch stops the step;
* **liveness**: every item whose block step 4 left unclosed must come back forced closed, all of them,
  because greedy decoding reaches B on step 4's path. A miss voids the run (``void``).

The bars are fields. Per task, the merged accuracy must be at least the stronger of base and product-v2,
minus 0.03, read on the point. The merged accuracy takes the re-run's record where an item was re-run
and step 4's elsewhere; base and product-v2 are per question, from step 4's run JSONs. The paired 95 %
interval against that baseline is reported. Also reported: forced closes, blocks still open, cuts and
seconds of the re-runs.

``--mode plan`` (CPU, no model) writes the selection and its counts into the artefact, which ``--mode run
--resume`` then continues; plan mode never writes over a run's results. ``--mode run`` (the laptop's GPU)
first records its controls: the thinking switch read on the flag path itself (`flag_thinking_control`),
the budget's text in the loaded tokenizer, and the arm's settings read back. It then rewrites the JSON
after every item. A question that raises is recorded and scored 0, and five in a row stop the run.
``--resume`` continues, but refuses an artefact whose results were made by other code for generation or
scoring, another routing rule or another checkpoint (`code_fingerprint`); a commit that changes none of
these is no reason to refuse. However the run ends, the .md is rendered from the JSON, so a stop says why.
The artefacts are
``docs/log/a38-step6.json`` and ``.md``, and the re-run records go to ``docs/log/a38-step6-records.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import a38_step5 as S5  # noqa: E402  step 4's records and runs, read as step 5 read them
import bench_product as P  # noqa: E402

from jepa.mind import bridge as B  # noqa: E402

ARM = P.BUDGETED
BUDGET = P.THINK_BUDGET_TOKENS
RULE = P.WHOLE_TURN_V11
BAR = 0.03
TASKS = S5.TASKS
CHAT = "chat"
# A step-4 route that is not chat whole, or one v1.1's plan changes: the path to B is not step 4's.
OFF_PATH = ("route", "v1.1")
FRESH_KEYS = ("correct", "reply_correct", "route_ok", "routes", "think_forced", "think_unclosed", "cut",
              "new_tokens", "seconds", "error")
PRE_REGISTRATION = ("docs/plan/endgame.md, 'A38 step 6, pre-registered 2026-10-02 before any code: thinking with "
                    "Qwen3's own budget'")
# The files whose content decides what this arm generates and how it is scored. A resume compares their
# fingerprint (`code_fingerprint`) and not the commit: logs and docs land on main all day, and a resume
# after one of those commits must not throw away hours of finished questions.
CODE_FILES = ("src/jepa/mind/bridge.py", "scripts/bench_product.py", "scripts/a38_step6.py")
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --------------------------------------------------------------------------------------
# pure parts (tested without a model)
# --------------------------------------------------------------------------------------

def carry_reasons(rec: dict, routes, *, budget: int = BUDGET) -> list[str]:
    """Why step 4's think reply ``rec`` cannot stand for the budgeted arm's; empty when it carries
    over. ``routes`` is what v1.1's plan gives the item's prompt (`v11_routes`).

    * ``route``: step 4 did not send it to chat whole (a piece told or asked, or several pieces);
    * ``v1.1``: v1.1's plan routes it otherwise than step 4 recorded;
    * ``tokens``: it ran past B tokens, or the record does not say how far it ran;
    * ``unclosed``: its block never closed;
    * ``cut``: the 2,048 budget, the clock or the loop stop ended it;
    * ``error``: the question raised.
    """
    step4 = list(rec.get("routes") or [])
    why = []
    if step4 != [CHAT]:
        why.append("route")
    if list(routes) != step4:
        why.append("v1.1")
    n = rec.get("new_tokens")
    if n is None or int(n) > budget:
        why.append("tokens")
    if rec.get("think_unclosed"):
        why.append("unclosed")
    if rec.get("cut"):
        why.append("cut")
    if rec.get("error"):
        why.append("error")
    return why


def plan(think: dict, items: dict, *, n_check: int, seed: int, routes, budget: int = BUDGET) -> dict:
    """Per task: the items to re-run (``rerun``, each with its reasons under ``why``), how many carry
    over, the carry-over check (``check``, carried items drawn by seed), and ``unclosed``, the items the
    liveness control reads. ``items`` maps (task, id) to the item, whose prompt must be step 4's;
    ``routes`` is v1.1's plan for a prompt."""
    out = {}
    for task in TASKS:
        ids = sorted(i for t, i in think if t == task)
        why: dict[str, list[str]] = {}
        carried = []
        for i in ids:
            rec, item = think[(task, i)], items.get((task, i))
            if item is None:
                raise SystemExit(f"{task} {i}: step 4 asked it and these items hold no such question")
            if P._sha(item.prompt) != rec["prompt_sha256"]:
                raise SystemExit(f"{task} {i}: the prompt is not step 4's; the items moved")
            reasons = carry_reasons(rec, routes(item.prompt), budget=budget)
            if reasons:
                why[i] = reasons
            else:
                carried.append(i)
        rng = random.Random(f"{seed}:{task}")
        out[task] = {"n": len(ids), "rerun": [i for i in ids if i in why], "why": why, "carried": len(carried),
                     "check": sorted(rng.sample(carried, min(n_check, len(carried)))),
                     "unclosed": [i for i in ids if think[(task, i)].get("think_unclosed")]}
    return out


def counts(todo: dict) -> dict:
    """The selection in numbers, per task and over all five: items, re-runs, carried, checked, the
    liveness items and how many of those are off step 4's path (the route changed, so the argument
    that greedy reaches B again does not hold for them), and re-runs by reason (an item may have
    several)."""
    out: dict = {}
    for task in TASKS:
        t = todo[task]
        out[task] = {"n": t["n"], "rerun": len(t["rerun"]), "carried": t["carried"], "check": len(t["check"]),
                     "unclosed": len(t["unclosed"]),
                     "unclosed_off_path": sum(1 for i in t["unclosed"] if set(OFF_PATH) & set(t["why"].get(i, ()))),
                     "by_reason": dict(sorted(Counter(r for rs in t["why"].values() for r in rs).items()))}
    keys = ("n", "rerun", "carried", "check", "unclosed", "unclosed_off_path")
    out["all"] = {k: sum(out[task][k] for task in TASKS) for k in keys}
    return out


def liveness(todo: dict, fresh: dict) -> dict:
    """The control that can fail: every item whose block step 4 left unclosed came back with its block
    closed by the budget (``think_forced``), all of them. Greedy decoding reaches B on step 4's path,
    so a miss means the budget did not act. ``off_path`` lists the ones whose route step 4 or v1.1
    changed, where that argument does not hold; as pre-registered, they count all the same. With no
    such item at all the control reads nothing and does not pass."""
    tasks, missed = {}, []
    for task in TASKS:
        t = todo[task]
        miss = [i for i in t["unclosed"] if not (fresh.get(f"{task}:{i}") or {}).get("think_forced")]
        tasks[task] = {"n": len(t["unclosed"]), "forced": len(t["unclosed"]) - len(miss), "missed": miss,
                       "off_path": [i for i in t["unclosed"] if set(OFF_PATH) & set(t["why"].get(i, ()))]}
        missed += [f"{task}:{i}" for i in miss]
    n = sum(t["n"] for t in tasks.values())
    return {"rule": "every item whose think block step 4 left unclosed comes back think_forced; one miss voids the run",
            "tasks": tasks, "n": n, "n_forced": n - len(missed), "missed": missed, "passes": bool(n) and not missed}


def bars(scores: dict, base: dict, v2: dict, *, n_boot: int, seed: int) -> dict:
    """Per task, the merged accuracy against the stronger of base and product-v2 (by accuracy on the
    same questions): it passes at no more than ``BAR`` below it, on the point, compared exactly to
    1e-9. The paired difference against each reference is reported, the stronger's with its 95 %
    interval as the bar's."""
    out: dict = {"rule": f"per task, the budgeted arm's merged accuracy >= the stronger of base and product-v2 "
                         f"- {BAR} (per question, step 4's runs; on the point, the paired 95 % interval reported)",
                 "bar": BAR, "tasks": {}}
    for task in TASKS:
        mine = scores.get(task) or {}
        refs = {name: ref for name, ref in (("base", base.get(task) or {}), ("product-v2", v2.get(task) or {}))
                if any(i in ref for i in mine)}
        if not refs:
            out["tasks"][task] = {"passes": None, "why": "no step-4 records" if not mine else "no reference run"}
            continue
        accs, diffs = {}, {}
        for name, ref in refs.items():
            common = [i for i in sorted(mine) if i in ref]
            accs[name] = float(np.mean([ref[i] for i in common]))
            diffs[name] = P.paired([mine[i] for i in common], [ref[i] for i in common], labels=(ARM, name),
                                   n_boot=n_boot, seed=seed)
        stronger = max(accs, key=accs.get)
        out["tasks"][task] = {"budgeted": float(np.mean(list(mine.values()))), "n": len(mine), "references": accs,
                              "against": stronger, "threshold": accs[stronger] - BAR,
                              "minus_stronger": diffs[stronger], "minus": diffs,
                              "passes": bool(diffs[stronger]["value"] >= -BAR - 1e-9)}
    out["passes_all"] = all(t["passes"] is True for t in out["tasks"].values())
    return out


def reported(todo: dict, fresh: dict) -> dict:
    """Per task, of the re-runs: the blocks the budget closed, those still open at the end, the cuts,
    the route failures, the questions that raised (scored 0), and their median seconds and new tokens.
    Reported, not gated."""
    out = {}
    for task in TASKS:
        rows = [fresh[f"{task}:{i}"] for i in todo[task]["rerun"] if f"{task}:{i}" in fresh]
        secs = [float(r.get("seconds") or 0.0) for r in rows]
        toks = [int(r["new_tokens"]) for r in rows if r.get("new_tokens") is not None]
        out[task] = {"n_rerun": len(rows), "forced": sum(1 for r in rows if r.get("think_forced")),
                     "still_unclosed": sum(1 for r in rows if r.get("think_unclosed")),
                     "cut": sum(1 for r in rows if r.get("cut")),
                     "route_failures": sum(1 for r in rows if not r.get("route_ok")),
                     "errors": sum(1 for r in rows if r.get("error")),
                     "median_seconds": float(np.median(secs)) if secs else None,
                     "median_new_tokens": float(np.median(toks)) if toks else None}
    return out


# --------------------------------------------------------------------------------------
# the items, the plan and the run
# --------------------------------------------------------------------------------------

def v11_routes(text: str) -> list[str]:
    """The routes A41 v1.1's plan alone gives a prompt, before any model or gate (`eval_routing.plan_routes`)."""
    from eval_routing import plan_routes

    return plan_routes(text, RULE)


def load_items(args) -> dict:
    """Step 4's items, built by `bench_product.build_items` at step 4's seed 0: through `datasets` where it
    is installed (the laptop), and from the rows API's cache where it is not (``--rows-cache``, the VPS),
    as `eval_routing.bench_items` reads them for A41's CPU checks. `plan` checks every prompt against
    step 4's."""
    import eval_routing as ER

    items, _meta = ER.bench_items(fetch=True, cache=ROOT / args.rows_cache, seed=0, tasks=list(TASKS))
    return items


def prepare(args) -> tuple[dict, list[dict], dict, dict]:
    """Step 4's think records by (task, id), its run JSONs, the items by (task, id), and the plan."""
    think = S5.think_records(args.step4_records.split(","))
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.step4_runs.split(",")]
    items = {(it.task, it.id): it for task_items in load_items(args).values() for it in task_items}
    todo = plan(think, items, n_check=args.check, seed=args.seed, routes=v11_routes)
    return think, runs, items, todo


def code_fingerprint(checkpoint) -> dict:
    """What decides this arm's replies and scores, part by part: the sha256 of each of `CODE_FILES`, A41
    v1.1's routing rule (`system.whole_turn_fingerprint`, which covers v1's and v1.1's sections only, so
    v1.2 added beside it does not move it), and the reader checkpoint's sha256."""
    from jepa.mind.system import whole_turn_fingerprint

    return {**{path: P.BG.sha256_file(ROOT / path) for path in CODE_FILES},
            f"whole_turn {RULE}": whole_turn_fingerprint(RULE), "checkpoint": P.BG.sha256_file(checkpoint)}


def header(args, todo: dict) -> dict:
    """What a run is, recorded with it. ``fingerprint`` (`code_fingerprint`) is what `run` compares
    before it adds results to an artefact that holds some; ``git_head`` is information only."""
    return {"row": "A38 step 6", "half": "benchmark", "pre_registration": PRE_REGISTRATION, "arm": ARM,
            "budget": BUDGET, "whole_turn": RULE, "early_stop_text": B.THINK_EARLY_STOP,
            "spec": asdict(P.arm_specs(RULE)[ARM]), "git_head": P.BG.git_head(),
            "fingerprint": code_fingerprint(args.checkpoint), "config": vars(args), "plan": todo,
            "counts": counts(todo), "fresh": {}, "check": {}, "started_utc": utc()}


def write_json(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def plan_only(args) -> dict:
    """``--mode plan``: the selection and its counts, written where the run will resume from, and
    never over a run's results."""
    _think, _runs, _items, todo = prepare(args)
    out_path = Path(args.json)
    if out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if old.get("fresh") or old.get("check"):
            raise SystemExit(f"{args.json} holds a run's results; --mode plan would write over them")
    state = {**header(args, todo), "mode": "plan", "written_utc": utc()}
    write_json(out_path, state)
    return state


def resume_problem(old: dict, state: dict) -> str | None:
    """Why ``old`` cannot be continued into ``state``, or None. The plan must be the same. An artefact
    that holds results must also have the same ``fingerprint`` (`code_fingerprint`): the same code for
    generation and scoring, the same routing rule and the same reader, so merged results never mix two
    versions. A commit that changes none of these (a log, a doc) is no reason to throw results away, and
    a plan with no results can be run with anything; that is how a plan written on the VPS is run on the
    laptop."""
    if old.get("plan") != state["plan"]:
        return "the plan changed (step 4's records, the items, v1.1's routing or the seed)"
    if not (old.get("fresh") or old.get("check")):
        return None
    was, now = old.get("fingerprint") or {}, state["fingerprint"]
    moved = sorted(k for k in set(was) | set(now) if was.get(k) != now.get(k))
    if not moved:
        return None
    return (f"what decides this arm's replies and scores changed since its results were made ({', '.join(moved)}), "
            "so its results and this run's would mix two versions: start a new --json and --records without "
            "--resume, or run with the code and the checkpoint that made them")


def run(args, *, turn_fn, controls: dict | None = None) -> dict:
    """Run the plan through ``turn_fn(item) -> out`` (the product, `bench_product.product_turn` with
    ``as_written``): the carry-over check first, task by task, then the re-runs, with the artefact
    written after every item; then liveness, the bars and the verdict.

    A question that raises is recorded with its ``error`` and scored 0, CUDA's cache is freed, and the
    run goes on; five in a row stop it, as `bench_product.run_arm_task` does. A recorded question is
    never asked again on a resume, so a deterministic failure cannot stop every resume at the same item.
    An errored check proved nothing, so ``carry_over_ok`` is then False. A run that stops for any reason
    says why in ``stopped``, and `main` renders the .md from what it last wrote."""
    think, runs, items, todo = prepare(args)
    spec = P.arm_specs(RULE)[ARM]
    out_path = Path(args.json)
    state = {**header(args, todo), "mode": "run", "controls": controls or {}}
    if args.resume and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        problem = resume_problem(old, state)
        if problem:
            raise SystemExit(f"--resume refused for {args.json}: {problem}")
        state.update({k: old.get(k) or {} for k in ("fresh", "check")})
    records = open(args.records, "a", encoding="utf-8")
    in_a_row = [0]

    def save() -> None:
        write_json(out_path, state)

    def stop(why: str) -> None:
        state["stopped"] = why
        save()
        raise SystemExit(why)

    def one(task: str, item_id: str) -> dict:
        item = items[(task, item_id)]
        try:
            out = turn_fn(item)
        except Exception as exc:  # noqa: BLE001  recorded and scored 0; five in a row stop the run
            P._free_cuda()
            out = {"reply": "", "routes": [], "seconds": 0.0, "bridge": {}, "error": f"{type(exc).__name__}: {exc}"}
        rec = P.make_record(item, spec, out, P.score_reply(item, out.get("reply", ""), exec_timeout=args.exec_timeout))
        records.write(json.dumps(rec, default=str) + "\n")
        records.flush()
        return rec

    def count_error(rec: dict, key: str) -> None:
        """After the item is saved: the fifth error in a row stops the run."""
        in_a_row[0] = in_a_row[0] + 1 if rec.get("error") else 0
        if in_a_row[0] >= P.MAX_CONSECUTIVE_ERRORS:
            stop(f"{P.MAX_CONSECUTIVE_ERRORS} questions in a row failed with an error; the last, {key}: {rec['error']}")

    total = sum(len(todo[t]["rerun"]) for t in TASKS)
    say(f"plan: {json.dumps(state['counts']['all'])}; {len(state['check'])} checks and {len(state['fresh'])} re-runs "
        "already done")
    try:
        for task in TASKS:
            for item_id in todo[task]["check"]:
                key = f"{task}:{item_id}"
                if key not in state["check"]:
                    rec = one(task, item_id)
                    state["check"][key] = {"same_reply": None if rec.get("error") else
                                           rec["reply"] == think[(task, item_id)]["reply"],
                                           "error": rec.get("error"), "think_forced": rec.get("think_forced"),
                                           "seconds": rec["seconds"], "new_tokens": rec.get("new_tokens")}
                    save()
                    say(f"[{task}] check {item_id}: same reply {state['check'][key]['same_reply']}, "
                        f"{rec['seconds']:.0f}s" + (f", error {rec['error']}" if rec.get("error") else ""))
                    count_error(rec, key)
                if state["check"][key]["same_reply"] is False:
                    stop(f"carry-over check failed on {key}: the budgeted reply differs from step 4's")
            got = [state["check"][f"{task}:{i}"]["same_reply"] for i in todo[task]["check"]]
            say(f"{task}: carry-over check {sum(1 for s in got if s)} of {len(got)} identical"
                + (f", {sum(1 for s in got if s is None)} errored" if None in got else ""))
        done = len(state["fresh"])
        for task in TASKS:
            for n, item_id in enumerate(todo[task]["rerun"], 1):
                key = f"{task}:{item_id}"
                if key in state["fresh"]:
                    continue
                rec = one(task, item_id)
                state["fresh"][key] = {k: rec.get(k) for k in FRESH_KEYS}
                save()
                done += 1
                block = "forced" if rec.get("think_forced") else "still open" if rec.get("think_unclosed") else "closed"
                say(f"[{task}] {n}/{len(todo[task]['rerun'])} ({done}/{total}) {item_id}: correct {rec['correct']}, "
                    f"block {block}, {rec.get('new_tokens')} tokens, {rec['seconds']:.0f}s"
                    + (f", error {rec['error']}" if rec.get("error") else ""))
                count_error(rec, key)
    except BaseException as exc:
        # A stop has said why already; anything else (an interrupt, a failure outside the question) says it
        # here, so the artefact, and the .md `main` renders from it, never reads as a run in progress.
        state.setdefault("stopped", f"{type(exc).__name__}: {exc}")
        save()
        raise
    finally:
        records.close()

    fresh = {tuple(k.split(":", 1)): v for k, v in state["fresh"].items()}
    scores = {task: S5.merged(task, think, fresh) for task in TASKS}
    base = {task: S5.per_question(runs, P.BASE, task) for task in TASKS}
    v2 = {task: S5.per_question(runs, P.V2, task) for task in TASKS}
    state["liveness"] = liveness(todo, state["fresh"])
    state["void"] = not state["liveness"]["passes"]
    state["bars"] = bars(scores, base, v2, n_boot=args.boot, seed=args.seed)
    state["reported"] = reported(todo, state["fresh"])
    planned = sum(len(todo[t]["check"]) for t in TASKS)
    same = [c["same_reply"] for c in state["check"].values()]
    verdict = {"carry_over_ok": len(same) == planned and all(s is True for s in same),
               "liveness_ok": state["liveness"]["passes"], "bars_ok": state["bars"]["passes_all"]}
    state["verdict"] = {**verdict, "benchmark_half_passes": all(verdict.values()),
                        "note": "thinking with the budget ships into the relay chat verb only if this and every "
                                "streaming bar (configs/a38-step6-stream.json, verdict.step6_passes) hold"}
    state["finished_utc"] = utc()
    save()
    return state


def render_md(state: dict) -> str:
    c = state["counts"]
    lines = [f"# A38 step 6: thinking with Qwen3's own budget ({state['budget']} tokens), the benchmark half", "",
             f"Arm `{state['arm']}` (A41 {state['whole_turn']} routing). A step-4 reply carries over when it went to "
             f"chat whole, v1.1 routes it the same way, it ended within {state['budget']} tokens with its block "
             "closed, and it was not cut. Every other item is re-run.", "",
             "| task | items | re-run | carried | checked | unclosed in step 4 (off path) | re-runs by reason |",
             "|---|---|---|---|---|---|---|"]
    for task in TASKS:
        t = c[task]
        why = ", ".join(f"{k} {v}" for k, v in t["by_reason"].items()) or "-"
        lines.append(f"| {task} | {t['n']} | {t['rerun']} | {t['carried']} | {t['check']} | {t['unclosed']} "
                     f"({t['unclosed_off_path']}) | {why} |")
    a = c["all"]
    lines += [f"| all | {a['n']} | {a['rerun']} | {a['carried']} | {a['check']} | {a['unclosed']} "
              f"({a['unclosed_off_path']}) | |", ""]
    if state.get("stopped"):
        lines += [f"**Stopped before any bar: {state['stopped']}.**", ""]
    if "bars" not in state:
        return "\n".join(lines)
    b, live = state["bars"], state["liveness"]
    lines += ["| task | budgeted | against | threshold | minus it [95 %] | passes |", "|---|---|---|---|---|---|"]
    for task, t in b["tasks"].items():
        if t.get("passes") is None:
            lines.append(f"| {task} | - | - | - | - | {t.get('why')} |")
            continue
        d = t["minus_stronger"]
        lines.append(f"| {task} | {t['budgeted']:.3f} | {t['against']} {t['references'][t['against']]:.3f} | "
                     f"{t['threshold']:.3f} | {d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {t['passes']} |")
    v = state["verdict"]
    errored = [k for k, c in state["check"].items() if c.get("error")]
    lines += ["", f"- Carry-over check: {len(state['check'])} items re-run, identical: {v['carry_over_ok']}"
                  + (f" ({len(errored)} raised: {', '.join(errored)})" if errored else "") + ".",
              f"- Liveness: {live['n_forced']} of {live['n']} blocks step 4 left open came back forced closed "
              f"(missed: {', '.join(live['missed']) or 'none'}); void: {state['void']}.",
              "- Re-runs: " + "; ".join(f"{task} {r['n_rerun']} ({r['forced']} forced, {r['still_unclosed']} still "
                                        f"open, {r['cut']} cut, {r['errors']} raised, median "
                                        f"{r['median_seconds'] or 0:.0f} s)"
                                        for task, r in state["reported"].items()) + ".",
              "", f"**Benchmark half passes: {v['benchmark_half_passes']}** (bars {v['bars_ok']}, liveness "
              f"{v['liveness_ok']}, carry-over {v['carry_over_ok']}).", ""]
    return "\n".join(lines)


def early_stop_control(tok) -> dict:
    """What the budget writes, in the loaded tokenizer. `bridge.think_budget_ids` refuses a tokenizer
    whose ids for `bridge.THINK_EARLY_STOP` do not decode back to it, so the run never starts on one."""
    open_id, close_id, early = B.think_budget_ids(tok)
    decoded = tok.decode(early, skip_special_tokens=True)
    return {"open_id": open_id, "close_id": close_id, "early_ids": early, "decoded": decoded,
            "verbatim": decoded == B.THINK_EARLY_STOP, "max_new_tokens": BUDGET + len(early) + P.V2_CHAT_MAX_NEW_TOKENS}


def flag_thinking_control(bridge) -> dict:
    """The arm's thinking switch, read on its own path: one chat turn rendered through the bridge's own
    template keywords (`TextBridge._template_kwargs`, which a thinking chat call reads with ``_think_now``
    set) with thinking on and off. The two must differ, and the one with thinking on must not hold the
    empty block the template writes when it is off; otherwise the arm is product-v2 under another name.
    `bench_product.thinking_liveness` cannot fail this way: it reads step 4's override, which this arm
    does not use."""
    tok = bridge._tokenizer
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    was = bridge._think_now

    def render(on: bool) -> str:
        bridge._think_now = on
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           **bridge._template_kwargs(None))
        finally:
            bridge._think_now = was

    off, on = render(False), render(True)
    empty = f"{B.THINK_OPEN}\n\n{B.THINK_CLOSE}"
    if on == off or empty in on:
        raise SystemExit("the bridge's own path renders a thinking chat turn " +
                         ("as it renders one without thinking" if on == off else "with the empty think block") +
                         ": the budgeted arm would not think, and its run would measure nothing")
    return {"differs": True, "empty_block_when_on": False, "off_tail": off[-60:], "on_tail": on[-60:]}


def run_controls(mind, spec) -> dict:
    """The controls a run records before any question: the flag path thinks, the budget's text is
    verbatim in this tokenizer, and the arm's settings as read back inside it."""
    return {"flag_thinking": flag_thinking_control(mind.bridge),
            "early_stop": early_stop_control(mind.bridge._tokenizer),
            "effective_settings": P.effective_settings(mind, spec)}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("plan", "run"), required=True,
                    help="plan: the selection and its counts, CPU and no model; run: the GPU half")
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--step4-runs", default=",".join(S5.STEP4_RUNS))
    ap.add_argument("--step4-records", default=",".join(S5.STEP4_RECORDS))
    ap.add_argument("--rows-cache", default="runs/a41-rows",
                    help="where the rows API's copy of the five datasets is cached, read where `datasets` is not "
                         "installed (eval_routing.fetch_rows)")
    ap.add_argument("--check", type=int, default=5, help="carried items per task re-run as the carry-over check")
    ap.add_argument("--exec-timeout", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--json", default="docs/log/a38-step6.json")
    ap.add_argument("--md", default="docs/log/a38-step6.md")
    ap.add_argument("--records", default="docs/log/a38-step6-records.jsonl")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "plan":
        state = plan_only(args)
        Path(args.md).write_text(render_md(state), encoding="utf-8")
        say(f"plan: {json.dumps(state['counts']['all'])}; wrote {args.json} and {args.md}")
        return 0
    mind, _kwargs, _prov = P.load_product_mind(args.checkpoint, args.worth, args.device)
    spec = P.arm_specs(RULE)[ARM]
    recorded = run_controls(mind, spec)
    try:
        with P.arm_settings(mind, spec):
            state = run(args, turn_fn=lambda item: P.product_turn(mind, item.prompt, stream=spec.stream,
                                                                  as_written=True),
                        controls=recorded)
    finally:
        # Rendered from what the run last wrote, however it ended: a stop or a failure leaves the .md
        # saying so and why, never the plan's table under a run that has stopped.
        if Path(args.json).is_file():
            Path(args.md).write_text(render_md(json.loads(Path(args.json).read_text(encoding="utf-8"))),
                                     encoding="utf-8")
    say(f"benchmark half passes: {state['verdict']['benchmark_half_passes']}; wrote {args.json} and {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
