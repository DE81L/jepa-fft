#!/usr/bin/env python3
"""Row A38 step 5: thinking at the flag's own budget, 4,096 tokens (`docs/plan/endgame.md`, "A38 step
5, pre-registered 2026-10-02 before any code").

Step 4 measured thinking on the chat route at 2,048 tokens; the flag runs at 4,096, and 58 of
HumanEval's 68 failures were think blocks the 2,048 budget cut. Greedy decoding stops at the budget and
changes nothing before it, so a reply whose think block closed within 2,048 tokens is the same reply at
4,096. This step therefore re-runs, through step 4's own arm with only the budget raised
(``bench_product.ARM_SPECS["product-v2-think"]`` at ``chat_max_new_tokens=4096``), **only the items
whose think block did not close** in step 4, on all five tasks, and carries every other item over.

The carry-over is checked, not assumed: ``--check`` closed items per task, drawn by seed, are re-run
too and must reproduce step 4's reply byte for byte. One mismatch stops the step before any bar is read.

Bars, as step 4's, computed here as fields: GSM8K think-4096 >= base - 0.03 on step 2's 100; HumanEval,
ARC, MMLU and HellaSwag think-4096 >= product-v2 - 0.03, one-sided, on the point. Reported: the share of
re-run blocks still unclosed at 4,096 and their seconds. The JSON is rewritten after every item and
``--resume`` continues; one artefact, ``docs/log/a38-step5.json`` (and ``.md``), and the re-run
records in ``docs/log/a38-step5-records.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_product as P  # noqa: E402

ARM = "product-v2-think-4096"
BUDGET = 4096
BAR = 0.03
TASKS = ("gsm8k", "humaneval", "arc", "mmlu", "hellaswag")
# Step 4's artefacts: its run JSONs (base and product-v2 per question) and records (step 4's replies).
STEP4_RUNS = ("docs/log/a38-step4-gsm8k.json", "docs/log/a38-product-humaneval.json", "docs/log/a38-product-mc.json")
STEP4_RECORDS = ("docs/log/a38-step4-gsm8k-records.jsonl", "docs/log/a38-product-humaneval-records.jsonl",
                 "docs/log/a38-product-mc-records.jsonl")
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


# --------------------------------------------------------------------------------------
# pure parts (tested without a model)
# --------------------------------------------------------------------------------------

def think_records(paths) -> dict[tuple[str, str], dict]:
    """Step 4's think-arm records by (task, id), the last line winning (a resumed run appends)."""
    out: dict = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("arm") == P.THINK:
                    out[(rec["task"], rec["id"])] = rec
    return out


def per_question(runs: list[dict], arm: str, task: str) -> dict[str, int]:
    """``{id: correct}`` for one arm and task from step 4's run JSONs."""
    for run in runs:
        cell = ((run.get("results") or {}).get(arm) or {}).get(task)
        if cell:
            return {q["id"]: int(q["correct"]) for q in cell["per_question"]}
    return {}


def cut_at_budget(rec: dict) -> bool:
    """A step 4 reply the 2,048 budget ended: its think block never closed, or the answer after a
    closed block ran into the budget (``cut``, read off the bridge's counters). Amended 2026-10-02 after
    the first run's carry-over check stopped on mmlu:professional_law:11359, whose block closed and whose
    answer ended in "[cut]": at 4,096 it continues, so it is not a reply that carries over."""
    return bool(rec.get("think_unclosed") or rec.get("cut"))


def plan(think: dict, *, n_check: int, seed: int) -> dict[str, dict]:
    """Per task: the items to re-run (step 4's reply cut by the budget, `cut_at_budget`) and the
    carry-over check (uncut items drawn by seed)."""
    out = {}
    for task in TASKS:
        ids = sorted(i for t, i in think if t == task)
        rerun = [i for i in ids if cut_at_budget(think[(task, i)])]
        closed = [i for i in ids if not cut_at_budget(think[(task, i)])]
        rng = random.Random(f"{seed}:{task}")
        out[task] = {"n": len(ids), "rerun": rerun, "check": sorted(rng.sample(closed, min(n_check, len(closed))))}
    return out


def merged(task: str, think: dict, fresh: dict) -> dict[str, int]:
    """Think-4096's correct per id: the fresh record where the item was re-run, step 4's elsewhere."""
    ids = [i for t, i in think if t == task]
    return {i: int((fresh.get((task, i)) or think[(task, i)])["correct"]) for i in ids}


def bars(scores: dict, base: dict, v2: dict, *, n_boot: int, seed: int) -> dict:
    """Step 4's bars on the merged replies, each a field: GSM8K against base, the rest against
    product-v2, one-sided, on the point (fractions compared exactly, to 1e-9)."""
    out: dict = {"tasks": {}, "bar": BAR}
    for task, mine in scores.items():
        ref_name, ref = ("base", base[task]) if task == "gsm8k" else ("product-v2", v2[task])
        common = [i for i in sorted(mine) if i in ref]
        if not common:
            continue
        diff = P.paired([mine[i] for i in common], [ref[i] for i in common], labels=(ARM, ref_name),
                        n_boot=n_boot, seed=seed)
        vs_base = P.paired([mine[i] for i in common if i in base[task]], [base[task][i] for i in common
                                                                          if i in base[task]],
                           labels=(ARM, "base"), n_boot=n_boot, seed=seed)
        out["tasks"][task] = {"against": ref_name, "think_4096": float(np.mean([mine[i] for i in common])),
                              "reference": float(np.mean([ref[i] for i in common])), "minus_reference": diff,
                              "minus_base": vs_base, "n": len(common),
                              "passes": bool(diff["value"] >= -BAR - 1e-9)}
    out["passes_all"] = bool(out["tasks"]) and all(t["passes"] for t in out["tasks"].values())
    return out


# --------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------

def run(args, *, turn_fn=None) -> dict:
    """Re-run the planned items through ``turn_fn(item) -> out`` (the product, by default), checking
    the carry-over first, task by task, and write the artefact after every item."""
    think = think_records(args.step4_records.split(","))
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.step4_runs.split(",")]
    todo = plan(think, n_check=args.check, seed=args.seed)
    out_path = Path(args.json)
    state = {"row": "A38 step 5", "pre_registration": "docs/plan/endgame.md, 'A38 step 5, pre-registered "
             "2026-10-02 before any code'", "arm": ARM, "budget": BUDGET, "config": vars(args),
             "plan": todo, "fresh": {}, "check": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.resume and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if old.get("plan") != todo:
            raise SystemExit("--resume refused: the plan (step 4's records or the seed) changed")
        state.update({k: old[k] for k in ("fresh", "check")})
    items = {(it.task, it.id): it for task_items in P.build_items(list(TASKS), seed=0).values() for it in task_items}
    spec = replace(P.ARM_SPECS[P.THINK], name=ARM, chat_max_new_tokens=BUDGET)
    records = open(args.records, "a", encoding="utf-8")

    def save() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(out_path) + ".tmp")
        tmp.write_text(json.dumps(state, indent=1, default=str) + "\n", encoding="utf-8")
        tmp.replace(out_path)

    def one(task: str, item_id: str) -> dict:
        item = items[(task, item_id)]
        old = think[(task, item_id)]
        if P._sha(item.prompt) != old["prompt_sha256"]:
            raise SystemExit(f"{task} {item_id}: the prompt is not step 4's; the items moved")
        out = turn_fn(item)
        rec = P.make_record(item, spec, out, P.score_reply(item, out.get("reply", ""), exec_timeout=args.exec_timeout))
        records.write(json.dumps(rec, default=str) + "\n")
        records.flush()
        return rec

    try:
        for task in TASKS:
            for item_id in todo[task]["check"]:
                key = f"{task}:{item_id}"
                if key in state["check"]:
                    continue
                rec = one(task, item_id)
                same = rec["reply"] == think[(task, item_id)]["reply"]
                state["check"][key] = {"same_reply": same, "seconds": rec["seconds"]}
                save()
                if not same:
                    state["stopped"] = f"carry-over check failed on {key}: the 4,096 reply differs from step 4's"
                    save()
                    raise SystemExit(state["stopped"])
            say(f"{task}: carry-over check {len(todo[task]['check'])} of {len(todo[task]['check'])} identical")
        for task in TASKS:
            for n, item_id in enumerate(todo[task]["rerun"], 1):
                key = f"{task}:{item_id}"
                if key in state["fresh"]:
                    continue
                rec = one(task, item_id)
                state["fresh"][key] = {k: rec[k] for k in ("correct", "reply_correct", "think_unclosed", "seconds",
                                                          "new_tokens", "cut", "route_ok")}
                save()
                say(f"[{task}] {n}/{len(todo[task]['rerun'])} {item_id}: correct {rec['correct']}, "
                    f"{'still unclosed' if rec['think_unclosed'] else 'closed'}, {rec['seconds']:.0f}s")
    finally:
        records.close()

    fresh = {tuple(k.split(":", 1)): v for k, v in state["fresh"].items()}
    scores = {task: merged(task, think, fresh) for task in TASKS}
    base = {task: per_question(runs, P.BASE, task) for task in TASKS}
    v2 = {task: per_question(runs, P.V2, task) for task in TASKS}
    state["bars"] = bars(scores, base, v2, n_boot=args.boot, seed=args.seed)
    reruns = list(state["fresh"].values())
    state["reported"] = {"n_rerun": len(reruns), "still_unclosed": sum(1 for r in reruns if r["think_unclosed"]),
                         "median_seconds_rerun": float(np.median([r["seconds"] for r in reruns])) if reruns else None}
    state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    return state


def render_md(state: dict) -> str:
    b = state["bars"]
    lines = [f"# A38 step 5: thinking at {state['budget']} tokens", "",
             f"Re-run {state['reported']['n_rerun']} items whose think block did not close at 2,048 "
             f"({state['reported']['still_unclosed']} still unclosed at {state['budget']}); every other item carried "
             f"over from step 4 (checked identical on {len(state['check'])} items).", "",
             "| task | think-4096 | reference | minus reference | minus base | passes |", "|---|---|---|---|---|---|"]
    for task, t in b["tasks"].items():
        d, db = t["minus_reference"], t["minus_base"]
        lines.append(f"| {task} | {t['think_4096']:.3f} | {t['against']} {t['reference']:.3f} | {d['value']:+.3f} "
                     f"[{d['lo']:+.3f}, {d['hi']:+.3f}] | {db['value']:+.3f} | {t['passes']} |")
    lines += ["", f"**Every bar holds: {b['passes_all']}.**", ""]
    return "\n".join(lines)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", default="checkpoints/mind-reader-qwen3-call.pt")
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--step4-runs", default=",".join(STEP4_RUNS))
    ap.add_argument("--step4-records", default=",".join(STEP4_RECORDS))
    ap.add_argument("--check", type=int, default=5, help="closed items per task re-run as the carry-over check")
    ap.add_argument("--exec-timeout", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--json", default="docs/log/a38-step5.json")
    ap.add_argument("--md", default="docs/log/a38-step5.md")
    ap.add_argument("--records", default="docs/log/a38-step5-records.jsonl")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    mind, _kwargs, _prov = P.load_product_mind(args.checkpoint, args.worth, args.device)
    spec = replace(P.ARM_SPECS[P.THINK], name=ARM, chat_max_new_tokens=BUDGET)
    with P.arm_settings(mind, spec):
        state = run(args, turn_fn=lambda item: P.product_turn(mind, item.prompt, stream=spec.stream))
    Path(args.md).write_text(render_md(state), encoding="utf-8")
    say(f"every bar holds: {state['bars']['passes_all']}; wrote {args.json} and {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
