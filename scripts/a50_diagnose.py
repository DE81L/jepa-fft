#!/usr/bin/env python3
"""Row A50, reported and not barred: where a product row's answer is lost (`docs/plan/endgame.md`, "A50,
pre-registered 2026-10-05 before any code: past the window."; the score is `scripts/a50_window.py --mode score`).

A product row passes three points on the way to a right answer: the supporting sentence (qa1's last fact about the
person asked) is stored by the paste, shown to the model (in the document view, or as a recalled entry), and then
read into a reply that commits to its room. The score reports each point's rate as a mean over a length's rows; this
reads them jointly, row by row, so a wrong answer is placed at the first point it was lost: not stored, stored but
not shown, or shown and then declined (rule v2 reads no room: `a50_window.read_room`'s "declined", "uncommitted" or
"no_room"), committed for another person, or the wrong room committed. Whether the question's recall held the
sentence is counted beside it: the budgeted view shows lines recall did not return. Each cell sits beside the same
length's window arm (plain Qwen3 on the text cut to what fits: the arm the bars compare with) and its ceiling arm
(the supporting sentence alone with the question), read off the same runs.

    python3 scripts/a50_diagnose.py --runs docs/log/a50-run-window.json,docs/log/a50-run-ceiling.json,\\
        docs/log/a50-run-product.json,docs/log/a50-run-product-budgeted.json \\
        --json docs/log/a50-diagnosis.json --md docs/log/a50-diagnosis.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import a50_window as W  # noqa: E402

from jepa.cliutil import csv_list, flatten  # noqa: E402

DECLINED = ("declined", "uncommitted", "no_room")
STAGES = ("not_stored", "not_shown", "shown_declined", "shown_wrong_room", "shown_other_person", "right")


def stage(rec: dict) -> str:
    """Where a done product row's answer ended, in the order the answer is built."""
    got = W.scored(rec.get("reply", ""), rec["person"], rec["target"])
    if got["correct"]:
        return "right"
    if not rec["paste"]["support_stored"]:
        return "not_stored"
    if not (rec["turn"]["support_shown"] or rec["turn"].get("support_sentence_shown")):
        return "not_shown"
    if got["how"] in DECLINED:
        return "shown_declined"
    if got["how"] == "other_person":
        return "shown_other_person"
    return "shown_wrong_room"


def diagnose(runs: list[dict]) -> dict:
    by_arm = {got["header"]["arm"]: got for got in runs}
    out: dict = {"row": W.ROW, "rule_sha256": W.rule_fingerprint(), "stages": list(STAGES), "arms": {}, "references": {}}
    for arm in (W.WINDOW, W.CEILING):
        got = by_arm.get(arm)
        if got is None:
            continue
        for r in got["records"]:
            if r.get("status") != "done":
                continue
            cell = out["references"].setdefault(arm, {}).setdefault(r["length"], {"n": 0, "right": 0})
            cell["n"] += 1
            cell["right"] += W.scored(r.get("reply", ""), r["person"], r["target"])["correct"]
    for arm in W.PRODUCT_ARMS:
        got = by_arm.get(arm)
        if got is None:
            continue
        cells: dict = {}
        for r in got["records"]:
            if r.get("status") != "done":
                continue
            cell = cells.setdefault(r["length"], {"n": 0, **{s: 0 for s in STAGES}, "how": Counter(),
                                                  "recalled": 0, "shown": 0, "shown_lines": [], "prompt_tokens": [],
                                                  "think_forced": 0})
            cell["n"] += 1
            cell[stage(r)] += 1
            cell["recalled"] += int(bool(r["turn"]["support_recalled"]))
            cell["shown"] += int(bool(r["turn"]["support_shown"] or r["turn"].get("support_sentence_shown")))
            cell["how"][W.scored(r.get("reply", ""), r["person"], r["target"])["how"]] += 1
            cell["shown_lines"].append(r["turn"].get("shown_lines"))
            cell["prompt_tokens"] += [c["prompt_tokens"] for c in r["turn"]["chats"]]
            cell["think_forced"] += int(any(c.get("think_forced") for c in r["turn"]["chats"]))
        for L, cell in cells.items():
            shown = cell["n"] - cell["not_stored"] - cell["not_shown"]
            cell["how"] = dict(cell["how"])
            cell["right_when_shown"] = None if not shown else round(cell["right"] / shown, 4)
            cell["shown_lines_median"] = W._median(cell.pop("shown_lines"))
            cell["prompt_tokens_median"] = W._median(cell.pop("prompt_tokens"))
        out["arms"][arm] = {L: cells[L] for L in W.REGISTERED + W.OPTIONAL if L in cells}
    return out


def render_md(d: dict) -> str:
    lines = ["# A50: where a product row's answer is lost (reported, not barred)", "",
             "Each done row placed at the first point its answer was lost: the supporting sentence not stored, not "
             "shown, or shown and then declined (no room committed), committed for another person, or the wrong "
             "room. Recalled counts the rows whose recall held the sentence. Beside it, the same length's window arm "
             "(plain Qwen3 on the cut text) and ceiling arm (the supporting sentence alone).", ""]
    refs = d["references"]
    for arm, cells in d["arms"].items():
        lines += [f"## {arm}", "", "| length | n | right | not stored | not shown | shown, declined | "
                  "shown, other person | shown, wrong room | right when shown | recalled | window right | ceiling right |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for L, c in cells.items():
            win, ceil = (refs.get(W.WINDOW) or {}).get(L), (refs.get(W.CEILING) or {}).get(L)
            lines.append(f"| {L} | {c['n']} | {c['right']} | {c['not_stored']} | {c['not_shown']} | "
                         f"{c['shown_declined']} | {c['shown_other_person']} | {c['shown_wrong_room']} | "
                         f"{c['right_when_shown']} | {c['recalled']} | "
                         + (f"{win['right']}/{win['n']}" if win else "-") + " | "
                         + (f"{ceil['right']}/{ceil['n']}" if ceil else "-") + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=csv_list(str), nargs="+", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", default=None)
    args = ap.parse_args(argv)
    paths = flatten(args.runs)
    d = diagnose([W.read_json(p) for p in paths])
    d["runs"] = paths
    Path(args.json).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    md = render_md(d)
    if args.md:
        Path(args.md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
