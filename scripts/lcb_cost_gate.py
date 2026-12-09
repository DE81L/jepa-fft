#!/usr/bin/env python3
"""A cost gate before a comparand's full run (the ladder's third rung, `docs/plan/lcb-comparands.md`).

A job's cost is said before it runs, and a cold read reads it. For a model that always thinks the cost is its
thought's length, and that is on no card: a reply of 300 tokens makes the full release an hour or two, and one of
3,000 makes it a day. So the job first decodes a probe -- the first N problems, through the harness's own run --
and this step reads the probe's rows and says what the full release would take. Over `--max-hours` it stops the
job there, before the full run. The estimate is written either way: a number with a script and an artefact.

THE COST IS THE MEAN: `n` times a probe row's mean seconds, the client's, prefill in, with the cut rows in. A
median is not the full run's cost (the rungs' cold read, L1): a probe of 12 rows of 300 tokens and 4 cut at the
4,096 budget has a median of 300 tokens and a mean of 1,225, and on medians read 1.6 h where the truth is 6.7.
The medians are said beside the cost and gate nothing. The ceiling is said too: `n` times the probe's longest
reply at the rate the server reported.

The probe is the release's first rows in the harness's sorted order, not a random sample: a convenience, and said
on the record.

    .venv/bin/python scripts/lcb_cost_gate.py --probe runs/lcb-comparand/lfm25-26b-gguf/probe-replies.jsonl \\
        --n 1055 --max-hours 4 --json docs/log/frontier/lcb-comparand-lfm25-26b-gguf-cost.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import lcb_v6 as L


def say(message: str) -> None:
    print(f"[cost-gate] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """The parser by name, so a job config's argv runs through it in a test."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe", required=True, help="the probe's rows (a replies file the harness's run wrote)")
    ap.add_argument("--n", type=int, required=True, help="the full run's replies")
    ap.add_argument("--max-hours", type=float, required=True, help="over this, the job stops before the full run")
    ap.add_argument("--json", required=True)
    ap.add_argument("--flag", default="", help="written to the record as `flag` when set (a licence line)")
    return ap


def estimate(tokens: list[int], seconds: list[float], rates: list[float], n: int) -> dict:
    """The hours `n` replies would take, from the probe's own rows. `cost_hours` is the mean's, and it is the gate's;
    the medians are said beside it and gate nothing. None where the probe gives nothing to count on. Pure."""
    out = {"cost_hours": None, "by_median_seconds_h": None, "by_tokens_median_h": None, "by_tokens_p75_h": None,
           "ceiling_hours": None}
    if seconds:
        out["cost_hours"] = round(n * statistics.mean(seconds) / 3600, 2)
        out["by_median_seconds_h"] = round(n * statistics.median(seconds) / 3600, 2)
    if tokens and rates:
        rate = statistics.median(rates)
        out["by_tokens_median_h"] = round(n * statistics.median(tokens) / rate / 3600, 2)
        out["by_tokens_p75_h"] = round(n * sorted(tokens)[int(0.75 * len(tokens))] / rate / 3600, 2)
        out["ceiling_hours"] = round(n * max(tokens) / rate / 3600, 2)
    return out


def gate(args) -> int:
    rows = [r for r in L.iter_lines_of_replies(ROOT / args.probe) if not r.get("smoke")]
    if not rows:
        raise SystemExit(f"{args.probe} holds no probe rows")
    tokens = [(r.get("usage") or {}).get("completion_tokens") or 0 for r in rows]
    seconds = [r["seconds"] for r in rows if r.get("seconds")]
    rates = [r["decode_tok_s"] for r in rows if r.get("decode_tok_s")]
    est = estimate(tokens, seconds, rates, args.n)
    cost = est["cost_hours"]
    holds = cost is not None and cost <= args.max_hours
    cut = [r for r in rows if r.get("finish") == "length"]
    out = {
        "what": "a comparand's cost, said from a probe before its full run (docs/plan/lcb-comparands.md): what the "
                "full release would take at the probe's MEAN seconds a row, the cut rows in; over the cap, the job "
                "stopped there",
        "probe": args.probe, "probe_rows": len(rows),
        "probe_is": "the release's first rows in the harness's sorted order",
        "cut_at_the_budget": len(cut),
        "cut_rows_with_code": sum(1 for r in cut if (r.get("extracted") or "").strip()),
        "completion_tokens": {"mean": round(statistics.mean(tokens), 1), "median": statistics.median(tokens),
                              "p75": sorted(tokens)[int(0.75 * len(tokens))], "max": max(tokens)},
        "rate_tokens_per_s_median": round(statistics.median(rates), 2) if rates else None,
        "seconds": {"mean": round(statistics.mean(seconds), 2) if seconds else None,
                    "median": round(statistics.median(seconds), 2) if seconds else None},
        "n": args.n, "max_hours": args.max_hours,
        "estimate_hours": est,
        "holds": holds,
    }
    if args.flag:
        out["flag"] = args.flag
    json_path = ROOT / args.json
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    say(f"{len(rows)} probe rows ({len(cut)} cut at the budget), a mean of {out['seconds']['mean']} s and "
        f"{out['completion_tokens']['mean']:.0f} completion tokens a row at {out['rate_tokens_per_s_median']} tokens "
        f"a second: {args.n} replies would take about {cost} h by the mean (by the medians "
        f"{est['by_median_seconds_h']} and {est['by_tokens_median_h']} h; the ceiling {est['ceiling_hours']} h) "
        f"against a cap of {args.max_hours} h; "
        f"{'the full run goes on' if holds else 'OVER THE CAP: the job stops before the full run'}; wrote {args.json}")
    return 0 if holds else 1


def main(argv=None) -> int:
    return gate(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
