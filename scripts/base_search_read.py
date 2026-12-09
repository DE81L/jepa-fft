#!/usr/bin/env python3
"""Phase 1 of decision 90's campaign, read by the rule fixed in `docs/plan/frontier-campaign.md` before any number
existed. It answers two questions: which never-benchmarked small base wins the base search, and which base Phase 2
amplifies. It writes one JSON, so nobody reads a winner by hand.

Per candidate (a registry row in `configs/leaderboard.json`, scored by evalmodel's standard pipeline):
- pass@1 per set (HE+ n=164, MBPP+ n=378) with 95% intervals, then pooled (n=542). Only a complete run is read;
  a missing set leaves the candidate unranked.
- The TEMPLATE CHECK on the raw replies. A no-think row whose replies contain a `<think>` block comes from a template
  that thinks anyway, and is refused. Scoring strips thinking, which would hide it.
- The measured THROUGHPUT: standard tasks per second of wall time, taken from the job manifest's codegen step, thermal
  pauses included. This is the tie-break, because laptop throughput is the campaign's budget. Each row's pause share
  and unpaused rate sit beside it (`base_search_thermal.py`), so a tie-break carried partly by the weather is visible.
- The dtype (nf4 or bf16) is carried and never read as a model difference on its own.
- Exact McNemar against each comparator, on the tasks both answered. The comparators are the strongest existing
  no-think rows, re-scored on both sets, so the pairing is on the pooled 542. The preview's old HE+-only rows are
  paired beside, for continuity, and never decide.
- A row refused for its FORMAT carries no pass@1 and no pairing: its numbers measure the extractor, not the model, and
  would be copied into a table as a capability reading. A format-tolerant diagnostic, if one exists, is named.

The candidate winner is the highest pooled pass@1. If the top two are not separated (paired McNemar p >= 0.05), the
one with the higher throughput wins. The Phase-2 base is the candidate winner only if it beats the strongest
comparator (won > lost and exact McNemar p < 0.05, the guard against the winner's curse). Otherwise that comparator
is the base, and the reading says "no new base". The licence flag travels with the base. Separately, the best
publishable base is named against the strongest unflagged comparator. Cross-model gaps carry their intervals, never a
point. The strongest comparator is the one with the higher pooled pass@1 when every comparator is complete, the
measure the candidates rank by, and the higher HE+ otherwise.

    python3 scripts/base_search_read.py --candidates qwen35-4b-nf4,qwen35-2b-nf4
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import bench_product as P  # noqa: E402  the scorer's own code extractor
import codebars as B  # noqa: E402
import evalmodel as V  # noqa: E402

# frontier-campaign.md, Phase 1: the strongest existing no-think rows, re-scored on BOTH sets through the candidates'
# own pipeline, so the Phase-2 base test pairs on the pooled 542 rather than HE+'s 164 (jepa-a1's power pin).
COMPARATORS = ("qwen25-coder3b-nf4", "qwen3-17b-nothink")
PREVIEW_COMPARATORS = ("qwen2.5-coder-3b-nf4", "qwen3-1.7b-nothink")   # the old HE+-only rows the preview read
THERMAL = "docs/log/base-search-thermal.json"
OUT = "docs/log/base-search-read.json"
ALPHA = 0.05


def say(message: str) -> None:
    print(f"[base-search-read] {message}", flush=True)


def pooled(bars: dict) -> dict[str, bool]:
    """Every scored task of every set, keyed set:task, so two rows pair on exactly the tasks both answered."""
    return {f"{s}:{t}": v for s in V.SETS if s in bars for t, v in bars[s]["per"].items()}


EXTRACT_LOSS_MAX = 0.05   # the 4B and MiniCPM5 lose 0 of their defined entries; Granite's markdown-wrapped fences lose 75%


def load_tasks() -> dict:
    """Every standard task by id, for the entry point the extraction check reads."""
    return {t["task_id"]: t for s in V.SETS for t in B.load(s)}


def extraction_loss(path: Path, tasks: dict) -> dict | None:
    """How often the scorer's own extractor loses a function the raw reply DID define: the share of replies that
    define the task's entry point but whose extracted code does not. A template that buries its code is a FORMAT
    failure. Granite 4.2 wraps its python block inside a markdown fence, and the extractor then takes the empty
    markdown block. The pre-registration says such a row is reported as such, never scored as incapable. None when
    the replies file is absent."""
    if not path.exists():
        return None
    defines = lost = 0
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        task = tasks.get(r.get("task_id"))
        if task is None:
            continue
        entry, reply = task["entry_point"], r.get("reply", "")
        # P.defines, line-anchored on the exact name, on both sides of the ratio. A substring test would count
        # `def count_x` as defining `count`, a false loss on a lossy row (jepa-a1's cold read).
        if P.defines(reply, entry):
            defines += 1
            lost += not P.defines(P.extract_code(reply, entry) or "", entry)
    return {"defines": defines, "lost": lost, "rate": round(lost / defines, 4) if defines else 0.0}


THINK = re.compile(r"<think>(.*?)(?:</think>|$)", re.S)


def thinks(reply: str) -> bool:
    """A reply THINKS when a `<think>` block holds something. An empty `<think></think>` is how some templates
    switch thinking off: Granite 4.2 prefills one under enable_thinking=False (note 35). It must not count."""
    return any(m.group(1).strip() for m in THINK.finditer(reply))


def think_blocks(path: Path) -> int | None:
    """How many raw replies think (a non-empty `<think>` block); None when the replies file is absent."""
    if not path.exists():
        return None
    return sum(thinks(json.loads(x).get("reply", "")) for x in path.read_text().split("\n") if x.strip())


def throughput(name: str, tasks: int, root: Path) -> dict | None:
    """Standard tasks per second of wall time, thermal pauses included, summed over EVERY manifest of `eval-<name>`.
    Each manifest contributes its first codegen step, evalmodel's standard step. A run that heat-stopped and was
    resumed leaves one manifest per piece; the newest alone would count only the remainder and inflate the rate
    (jepa-a1's cold read). This assumes the pieces form one resume chain: a second full run would double-count, and
    none has been made. Only a manifest whose job is exactly `eval-<name>` counts: the glob alone also matches the
    candidate's thinking row and its smoke (`eval-<name>-think-…`), whose seconds would join the no-think row's
    (the 2026-10-30 cold review). None when the job has not published."""
    secs, used = 0.0, []
    for path in sorted(glob.glob(str(root / f"docs/log/jobs/eval-{name}-*.json"))):
        manifest = json.loads(Path(path).read_text())
        if manifest.get("name") != f"eval-{name}":
            continue
        step = next((s for s in manifest.get("steps", []) if s.get("script") == "codegen.py"), None)
        if step and step.get("seconds"):
            secs += step["seconds"]
            used.append(str(Path(path).relative_to(root)))
    if not secs:
        return None
    return {"tasks_per_s": round(tasks / secs, 4), "seconds": round(secs, 1), "manifests": used}


def read_row(row: dict, root: Path) -> tuple[dict, dict]:
    """One row's per-set and pooled pass@1 (pooled only when every set is present), its dtype and flag."""
    bars = {s: b for s, b in V.bars_of(row, root).items() if s in V.SETS}
    spec = row.get("spec") or ""
    tag = spec[spec.rfind("(") + 1:-1].strip().lower() if spec.endswith(")") and "(" in spec else ""
    out = {"spec": spec, "dtype": tag or "bf16", "flag": row.get("flag"),    # "(nf4)" -> nf4; "(Q5_K_M)" -> q5_k_m; none: bf16
           "per_set": {s: {k: bars[s][k] for k in ("value", "lo", "hi", "n")} for s in bars},
           "complete": all(s in bars for s in V.SETS)}
    if out["complete"]:
        xs = [int(v) for v in pooled(bars).values()]
        lo, hi = B.interval(xs)
        out["pooled"] = {"value": round(float(np.mean(xs)), 4), "lo": lo, "hi": hi, "n": len(xs)}
    return out, bars


def beats(pair: dict) -> bool:
    """The pre-registered "beats": more tasks won than lost, and exact McNemar p < 0.05."""
    return pair["won"] > pair["lost"] and pair["mcnemar_p"] < ALPHA


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidates", required=True, help="registry row names, comma-separated")
    ap.add_argument("--comparators", default=",".join(COMPARATORS), help="the strongest existing no-think rows")
    ap.add_argument("--preview-comparators", default=",".join(PREVIEW_COMPARATORS),
                    help="old HE+-only rows paired beside for continuity; a row absent from the registry is skipped")
    ap.add_argument("--thermal", default=THERMAL, help="base_search_thermal.py's record; absent leaves it unread")
    ap.add_argument("--registry", default=V.REGISTRY)
    ap.add_argument("--json", default=OUT)
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    root = Path(args.root)
    rows = json.loads((root / args.registry).read_text())["rows"]
    names = [n for n in args.candidates.split(",") if n]
    comps = [n for n in args.comparators.split(",") if n]
    for n in names + comps:
        if n not in rows:
            raise SystemExit(f"{n!r} is not a row of {args.registry}")

    tasks = load_tasks()
    comp, comp_bars = {}, {}
    for n in comps:
        comp[n], comp_bars[n] = read_row(rows[n], root)
        # A comparator is the bar, so it is never refused. But one whose format loses its own functions is
        # UNDERSTATED, which makes 'beats' easier: the direction the test must not lean (jepa-a1). So report it.
        comp[n]["extraction"] = extraction_loss(root / V.paths_for(n)["standard_replies"], tasks)
        ex = comp[n]["extraction"]
        comp[n]["understated"] = bool(ex and ex["rate"] > EXTRACT_LOSS_MAX)
    he = "humanevalplus"
    scored = [n for n in comps if he in comp[n]["per_set"]]
    if not scored:
        raise SystemExit("no comparator carries HE+")
    by = "pooled" if all(comp[n]["complete"] for n in scored) else he

    def strength(n: str) -> float:
        return comp[n]["pooled"]["value"] if by == "pooled" else comp[n]["per_set"][he]["value"]

    strongest = max(scored, key=strength)
    publishable = [n for n in scored if not comp[n]["flag"]]
    strongest_pub = max(publishable, key=strength) if publishable else None
    preview = {}
    for n in (x for x in args.preview_comparators.split(",") if x in rows):
        _, preview[n] = read_row(rows[n], root)
    thermal_path = root / args.thermal
    thermal = json.loads(thermal_path.read_text())["rows"] if thermal_path.exists() else {}

    cand, cand_bars = {}, {}
    for n in names:
        cand[n], cand_bars[n] = read_row(rows[n], root)
        replies = root / V.paths_for(n)["standard_replies"]
        cand[n]["think_blocks"] = think_blocks(replies)
        cand[n]["template_ok"] = cand[n]["think_blocks"] == 0
        cand[n]["extraction"] = extraction_loss(replies, tasks)
        cand[n]["throughput"] = throughput(n, cand[n].get("pooled", {}).get("n", 0), root) if cand[n]["complete"] else None
        t = thermal.get(n) or {}
        cand[n]["thermal"] = ({k: t.get(k) for k in ("pause_share", "active_tasks_per_s")}
                              | {k: t["governor"].get(k) for k in ("pauses", "hottest_c")}
                              if t.get("pause_share") is not None else None)
        cand[n]["vs"] = {c: V.paired(pooled(cand_bars[n]), pooled(comp_bars[c])) for c in comps}
        cand[n]["format_failed"] = False
        if not cand[n]["complete"]:
            cand[n]["status"] = "incomplete: not ranked"
        elif not cand[n]["template_ok"]:
            cand[n]["status"] = ("no raw replies to check: not ranked" if cand[n]["think_blocks"] is None
                                 else f"template thinks anyway ({cand[n]['think_blocks']} <think> replies): not ranked")
        elif cand[n]["extraction"]["rate"] > EXTRACT_LOSS_MAX:
            ex = cand[n]["extraction"]
            cand[n]["status"] = (f"format breaks extraction ({ex['lost']}/{ex['defines']} defined entries lost): not "
                                 f"ranked; a format failure, not a capability reading")
            diag = root / f"docs/log/eval/{n}/format-tolerant.json"
            cand[n].update(format_failed=True, per_set=None, pooled=None, vs=None,
                           diagnostic=str(diag.relative_to(root)) if diag.exists() else None)
        else:
            cand[n]["status"] = "ranked"

    ranked = sorted((n for n in names if cand[n]["status"] == "ranked"),
                    key=lambda n: cand[n]["pooled"]["value"], reverse=True)
    out = {"what": "decision 90 Phase 1: the base search's candidate winner and the Phase-2 base",
           "registration": "docs/plan/frontier-campaign.md, Phase 1 (fixed before any number)",
           "rule": __doc__.split("\n\n")[2].replace("\n", " "),
           "candidates": cand, "comparators": comp, "strongest_comparator": strongest, "strongest_by": by,
           "strongest_publishable_comparator": strongest_pub, "ranked": ranked,
           # a comparator whose format loses its functions is understated, so a 'beats' against it leans
           # toward the candidate; listed so the base reading is never taken against an understated bar unseen
           "understated_comparators": [c for c in comps if comp[c]["understated"]],
           "notes": ["dtype is carried; an nf4-vs-bf16 difference is never read as a model difference on its own",
                     "a cross-model gap is read from the intervals and the paired test, never from the point",
                     "comparators are re-scored on both sets, so a candidate-vs-comparator pairing is on the tasks both "
                     "answered (the pooled 542 when both are complete)",
                     "the Qwen3.5-4B row was scored before the sandbox fix (guard 3edef1b1a55b3587); none of its 542 "
                     "standard replies imports an affected module (jepa-a1's check), so its scores stand",
                     "a candidate's licence is unverified until docs/research/35 reads its model card",
                     "throughput includes thermal pauses, by rule; each row's pause share and unpaused rate are beside "
                     "it, and the tie record says whether the unpaused rate picks the same row (reported, not decided by)",
                     "runner_up_vs_strongest is reported, not decided by: phase2_hinges_on_tie_break says whether the "
                     "base reading would differ had the tie-break gone the other way"]}
    if not ranked:
        out.update(candidate_winner=None, phase2_base=strongest, no_new_base=True, phase2_flag=comp[strongest]["flag"])
        say(f"no candidate ranked yet; the Phase-2 base stays {strongest}")
    else:
        winner, tie = ranked[0], None
        if len(ranked) > 1:
            second = ranked[1]
            pair = V.paired(pooled(cand_bars[winner]), pooled(cand_bars[second]))
            tie = {"top": winner, "second": second, "pair": pair, "separated": pair["mcnemar_p"] < ALPHA}
            if not tie["separated"]:
                tw, ts = (cand[x]["throughput"] for x in (winner, second))
                if tw and ts:
                    tie["by"] = "throughput"
                    if ts["tasks_per_s"] > tw["tasks_per_s"]:
                        winner = second
                    hw, hs = (cand[x]["thermal"] for x in (ranked[0], second))
                    if hw and hs:
                        tie["active_rate"] = {ranked[0]: hw["active_tasks_per_s"], second: hs["active_tasks_per_s"]}
                        tie["active_rate_agrees"] = max(tie["active_rate"], key=tie["active_rate"].get) == winner
                else:
                    tie["by"] = "pass@1 (throughput unknown for one of the two, so the tie-break could not be read)"
            tie["winner"] = winner
        vs = cand[winner]["vs"][strongest]
        new = beats(vs)
        out.update(candidate_winner=winner, tie_break=tie, phase2_vs_strongest=vs, no_new_base=not new,
                   phase2_base=winner if new else strongest,
                   phase2_flag=cand[winner]["flag"] if new else comp[strongest]["flag"])
        if tie:
            other = tie["second"] if winner == tie["top"] else tie["top"]
            ovs = cand[other]["vs"][strongest]
            out["runner_up_vs_strongest"] = {"candidate": other, "pair": ovs, "beats": beats(ovs)}
            out["phase2_hinges_on_tie_break"] = not tie["separated"] and beats(ovs) != new
        out["he_only_preview"] = {x: {c: V.paired(pooled(cand_bars[x]), pooled(b)) for c, b in preview.items()}
                                  for x in ([tie["top"], tie["second"]] if tie else [winner])}
        if strongest_pub:
            pub_vs = cand[winner]["vs"][strongest_pub]
            pub_new = beats(pub_vs) and not cand[winner]["flag"]
            out["best_publishable"] = {"base": winner if pub_new else strongest_pub, "vs": pub_vs,
                                       "against": strongest_pub}
        say(f"candidate winner {winner} (pooled {cand[winner]['pooled']['value']}); vs {strongest} "
            f"{vs['won']}-{vs['lost']} p {vs['mcnemar_p']:.3g} -> Phase-2 base {out['phase2_base']}"
            f"{' (no new base)' if not new else ''}")
    (root / args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    say(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
