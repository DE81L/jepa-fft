#!/usr/bin/env python3
"""Do budget-forced thinking blocks end in a repetition loop? (note 39 §3, recipe 1; jepa-r4, 2026-11-04).

MiniCPM5-2B's greedy thinking row runs into the 1,536-token budget on 509 of 542 replies (decision 96). DeepSeek-R1
reports that greedy decoding of long reasoning "results in higher repetition rates" (`deepseek-r1`, D.1). So some of
those forced closes may be loops of the decoding, not reasoning that would end with more room. This reads the
committed thinking replies on the CPU, and for every reply measures its thinking text's tail, the model's own words
before the product's early-stop sentence:
- ``ends_in_cycle``: its last words are at least MIN_CYCLES identical repeats of one unit of 1–60 words;
- ``tail_dup``: the share of the tail's WORD_N-grams that already occurred earlier in the tail;
- ``looped`` = ends_in_cycle, or tail_dup ≥ LOOP_DUP.
The thresholds are fixed here before the script read any reply. Replies that closed their block themselves are the
control: they should rarely loop, or the measure flags ordinary prose. The result is descriptive, never a claim. Pass
outcomes come from the row's own score file, the standard score, split by looped and not.

    python3 scripts/thinking_loops.py --rows minicpm5-2b-nf4-think,qwen35-4b-nf4-think --json docs/log/thinking-loops.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EARLY_STOP = "Considering the limited time by the user, I have to give the solution based on the thinking directly now."
TAIL_WORDS, WORD_N, LOOP_DUP, MIN_CYCLES, MAX_UNIT, MIN_SPAN = 300, 8, 0.5, 3, 60, 15


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def think_text(reply: str) -> str | None:
    """The thinking block's own text: everything before ``</think>``, without the product's early-stop sentence."""
    at = reply.find("</think>")
    if at < 0:
        return None
    text = reply[:at]
    if text.lstrip().startswith("<think>"):
        text = text.lstrip()[len("<think>"):]
    stop = text.rfind(EARLY_STOP)
    return text[:stop] if stop >= 0 else text


def ends_in_cycle(words: list[str], min_cycles: int = MIN_CYCLES, max_unit: int = MAX_UNIT,
                  min_span: int = MIN_SPAN) -> int:
    """The shortest unit length u such that the text ends in ``min_cycles`` identical units of u words, spanning at
    least ``min_span`` words (so "0, 0, 0" in code is not a loop); 0 if none. The budget can cut the last repeat
    anywhere inside a unit, so up to u − 1 trailing words are dropped before the units are compared."""
    for u in range(1, max_unit + 1):
        if u * min_cycles < min_span:
            continue
        for drop in range(u):
            w = words[:len(words) - drop] if drop else words
            if len(w) < min_cycles * u:
                break
            last = w[-u:]
            if all(w[len(w) - (k + 1) * u:len(w) - k * u] == last for k in range(1, min_cycles)):
                return u
    return 0


def tail_dup(words: list[str], n: int = WORD_N, tail: int = TAIL_WORDS) -> float | None:
    """The share of the tail's n-grams that already occurred earlier in the tail; None for a tail too short."""
    w = words[-tail:]
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    if not grams:
        return None
    seen, dup = set(), 0
    for g in grams:
        if g in seen:
            dup += 1
        seen.add(g)
    return dup / len(grams)


def measure(reply: str) -> dict:
    text = think_text(reply)
    if text is None:
        return {"think": False}
    words = re.findall(r"\S+", text)
    cycle = ends_in_cycle(words)
    dup = tail_dup(words)
    return {"think": True, "words": len(words), "cycle_unit": cycle, "tail_dup": None if dup is None else round(dup, 4),
            "looped": bool(cycle or (dup is not None and dup >= LOOP_DUP))}


def outcomes(score_path: Path) -> dict[str, int]:
    d = json.loads(score_path.read_text(encoding="utf-8"))
    return {t["task_id"]: int(t["correct"]) for s in d["sets"].values() for t in s["per_task"]}


def group(rows: list[dict], passed: dict[str, int]) -> dict:
    n = len(rows)
    looped = [r for r in rows if r["m"]["looped"]]
    clean = [r for r in rows if not r["m"]["looped"]]
    dups = [r["m"]["tail_dup"] for r in rows if r["m"].get("tail_dup") is not None]

    def rate(rs):
        xs = [passed[r["task_id"]] for r in rs if r["task_id"] in passed]
        return {"n": len(xs), "pass": round(float(np.mean(xs)), 4) if xs else None}

    return {"n": n, "looped": len(looped), "ends_in_cycle": sum(1 for r in rows if r["m"]["cycle_unit"]),
            "tail_dup_quantiles": ({str(q): round(float(np.quantile(dups, q)), 4) for q in (0.1, 0.5, 0.9)}
                                   if dups else None),
            "tail_dup_at_least": {str(t): sum(1 for x in dups if x >= t) for t in (0.3, 0.5, 0.7)},
            "pass_looped": rate(looped), "pass_not_looped": rate(clean)}


def read_row(name: str) -> dict:
    base = ROOT / "docs/log/eval" / name
    rows = jsonl(base / "standard-replies.jsonl")
    passed = outcomes(base / "standard.json")
    for r in rows:
        r["m"] = measure(r.get("reply") or "")
    think = [r for r in rows if r["m"]["think"]]
    forced = [r for r in think if r.get("think_forced")]
    closed = [r for r in think if not r.get("think_forced")]
    return {"row": name, "replies": len(rows), "with_think": len(think), "forced": group(forced, passed),
            "self_closed": group(closed, passed),
            "examples_looped": [{"task_id": r["task_id"], "cycle_unit": r["m"]["cycle_unit"],
                                 "tail_dup": r["m"]["tail_dup"]} for r in forced if r["m"]["looped"]][:10]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, help="comma-separated row names under docs/log/eval/")
    ap.add_argument("--json", required=True)
    args = ap.parse_args(argv)
    out = {"what": "repetition loops at the end of thinking blocks, forced closes against self-closed ones; descriptive",
           "source": "note 39 §3, recipe 1 (deepseek-r1 D.1: greedy decoding of long reasoning repeats)",
           "thresholds": {"tail_words": TAIL_WORDS, "word_n": WORD_N, "loop_dup": LOOP_DUP, "min_cycles": MIN_CYCLES,
                          "max_unit": MAX_UNIT, "min_span": MIN_SPAN, "fixed": "in the script, before it read any reply"},
           "early_stop_sentence": EARLY_STOP, "pass_score": "the row's standard score (base + plus inputs)",
           "rows": [read_row(n.strip()) for n in args.rows.split(",") if n.strip()]}
    path = ROOT / args.json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for r in out["rows"]:
        f, c = r["forced"], r["self_closed"]
        print(f"[thinking-loops] {r['row']}: forced {f['n']}, looped {f['looped']} (cycle {f['ends_in_cycle']}), pass "
              f"looped {f['pass_looped']['pass']} vs not {f['pass_not_looped']['pass']}; self-closed {c['n']}, looped "
              f"{c['looped']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
