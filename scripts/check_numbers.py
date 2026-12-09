#!/usr/bin/env python3
"""The page's numbers, read back out of the artefacts they cite (docs/RESULTS.md, README.md). Exit 1 when one differs.

    python3 scripts/check_numbers.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "log"          # the artefacts keep the paths they were written at


def load(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def main() -> int:
    checks = []

    def check(label: str, ok: bool, got, want) -> None:
        checks.append((label, bool(ok), got, want))

    # --- speed
    spec = load("minicpm5-gguf-spec.json")
    reading = spec["verdict"]["reading"]
    m = re.search(r"(\d+\.\d+) tok/s end to end against (\d+\.\d+).*?(\d+\.\d+)x", reading)
    check("speed: 179 against 18.3, 9.8x, read from the verdict", m is not None
          and round(float(m.group(1))) == 179 and round(float(m.group(2)), 1) == 18.3
          and round(float(m.group(3)), 1) == 9.8, reading, "179 / 18.3 / 9.8x")
    q8 = spec["quants"]["q8_0"]
    check("speed: q8_0 without the drafter, 80 against 18.3", round(q8["tok_s_median"]) == 80
          and round(q8["hf_tok_s_median"], 1) == 18.3, (q8["tok_s_median"], q8["hf_tok_s_median"]), "80 / 18.3")

    # --- LiveCodeBench v6
    def row(rel: str, mode: str, passed: int, pct: float, lo: float, hi: float) -> None:
        d = load(rel)["modes"][mode]
        check(f"LiveCodeBench {rel} [{mode}]", d["passed"] == passed and round(d["pass@1"], 2) == pct
              and round(d["bootstrap95"][0], 2) == lo and round(d["bootstrap95"][1], 2) == hi,
              (d["passed"], d["pass@1"], d["bootstrap95"]), (passed, pct, (lo, hi)))

    row("frontier/lcb-v6-minicpm5.json", "no-think", 434, 41.14, 38.10, 44.08)
    row("frontier/lcb-v6-minicpm5.json", "think", 388, 36.78, 33.93, 39.72)
    row("frontier/lcb-v6-budget-no-think.json", "no-think", 485, 45.97, 42.94, 49.00)
    row("frontier/lcb-v6-budget-read-final.json", "think", 630, 59.72, 56.68, 62.75)
    cut = load("frontier/lcb-v6-budget-read-final.json")["modes"]["think"]["cut"]
    check("LiveCodeBench think: 35.6% of the replies were cut at the budget", abs(cut["share"] - 35.6) < 0.055
          and cut["with_code"] == 0, cut["share"], "35.6")
    closed = load("frontier/wall3-close-row.json")
    r, half = closed["row"], closed["closed_half"]
    check("the close: 73.27 [70.62, 75.92], 773 of 1,055; 143 of 375 closed replies pass",
          r["passed"] == 773 and round(r["pass@1"], 2) == 73.27 and [round(x, 2) for x in r["bootstrap95"]] == [70.62, 75.92]
          and half["rows"] == 375 and half["passed"] == 143 and closed["controls_hold"],
          (r, half["rows"], half["passed"]), "73.27 / 773 / 143 of 375")

    # --- selection
    best = load("bestofn/minicpm5-2b-nf4/bestofn.json")["claim"]["cells"]
    pooled = best["pooled"]
    check("selection: 0.78 against 0.68 on 541 tasks, 56 wins and 0 losses",
          pooled["n"] == 541 and round(pooled["selected"]["pass"], 2) == 0.78 and round(pooled["floor"]["pass"], 2) == 0.68
          and pooled["won"] == 56 and pooled["lost"] == 0, pooled, "0.78 / 0.68 / 541 / 56-0")

    # --- the agent
    claim = load("agent-claim-read.json")["A1"]
    check("the agent on X-double-prime: 54 of 73 against 14, 40 wins and 0 losses",
          claim["n"] == 73 and claim["agent_passed"] == 54 and claim["floor_passed"] == 14
          and claim["won"] == 40 and claim["lost"] == 0, claim, "54 / 14 / 40-0")
    check("the agent: 77 seconds an exercise", round(load("agent-claim-read.json")["seconds"]["agent"]["mean_per_exercise"]) == 77,
          load("agent-claim-read.json")["seconds"]["agent"]["mean_per_exercise"], "77")
    vs = load("exercism-minicpm5-2b-gguf-xpp-agent-vs-floor.json")["vs_floor"]
    check("the agent on X-prime: 57 of 80 against 16", vs["n"] == 80 and vs["mine"] == 57 and vs["theirs"] == 16, vs, "57 / 16")

    # --- the memory layer
    bar = load("a55-product-sealed-p5-bar-e.json")
    e1 = bar["E1"]
    check("the memory: 76% of 87 held-out facts, interval 67 to 84, bar 70, ceiling 86",
          e1["n"] == 87 and round(100 * e1["value"]) == 76 and round(100 * e1["lo"]) == 67 and round(100 * e1["hi"]) == 84
          and bar["registered"]["E1"]["bar"] == 0.7 and round(100 * bar["ceiling"]["value"]) == 86,
          (e1, bar["registered"]["E1"]["bar"], bar["ceiling"]["value"]), "76 / 67-84 / 0.7 / 86")

    # --- the honesty controls
    cells = load("frontier/wall3-nulldraw-cells.json")["cells"]
    c0, b0 = cells["0"], cells["B0"]
    check("a reply is a draw: 24 of 50 the same text, 6 lost and 2 gained; 15 of 60 end on a re-run",
          c0["same_reply"] == 24 and c0["n"] == 50 and c0["verdict"]["lost"] == 6 and c0["verdict"]["gained"] == 2
          and b0["rerun_ended"] == 15 and b0["n"] == 60, (c0["same_reply"], c0["verdict"]["lost"], c0["verdict"]["gained"], b0["rerun_ended"]),
          "24 / 6-2 / 15 of 60")

    bad = 0
    drafter = load("frontier/lcb-drafter-control.json")["measures"]["total"]["verdicts"]
    check("the drafter: 13 verdicts of 120 move, 7 against and 6 for",
          drafter["n"] == 120 and drafter["agree"] == 107 and drafter["lost"] == 7 and drafter["gained"] == 6, drafter,
          "13 of 120 / 7-6")
    for label, ok, got, want in checks:
        if not ok:
            bad += 1
            print(f"BAD: {label}\n     got {got}\n     want {want}")
    print(f"{len(checks) - bad} of {len(checks)} numbers are what their files say")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
