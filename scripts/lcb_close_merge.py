#!/usr/bin/env python3
"""The row "think, closed at the budget" (`docs/plan/wall3-close-claim.md`, the spend): the plain think row at
13,824 on LiveCodeBench v6, with every reply that was still thinking closed and answered (`scripts/lcb_close.py`, the
full close), merged from three artefacts on disk. It decodes nothing and re-scores nothing: a CPU read.

- the plain row's per-task verdicts: `lcb-v6-minicpm5-budget.json` (the final think row as `lcb_budget_read.py
  --final` reads it), 1,055 tasks;
- the closed half: `wall3-close-all-tasks.json`, the 375 cut think ids (the spend's own tasks);
- the closed replies' verdicts: `wall3-close-full-score.json` (the full close's scorer);
- the full close's read: `wall3-close-full-read.json` (its controls and its bar, which the row needs).

The words are the spend's, fixed before any submit. The row is SAID only when every control holds here, the full
close's own controls hold, and its bar is met; otherwise the artefact says what it has and why it stops.

    python3 scripts/lcb_close_merge.py --json docs/log/frontier/wall3-close-row.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bench_general as BG  # noqa: E402  the exact paired test

PLAIN = "docs/log/frontier/lcb-v6-minicpm5-budget.json"
CLOSED = "docs/log/frontier/wall3-close-all-tasks.json"
SCORE = "docs/log/frontier/wall3-close-full-score.json"
READ = "docs/log/frontier/wall3-close-full-read.json"
DRAWS = 10000                       # a bootstrap's resamples: the harness's own number


def say(message: str) -> None:
    print(f"[close-merge] {message}", flush=True)


def bootstrap(flags: list, seed: int = 0, draws: int = 10000) -> list:
    """A 95% bootstrap interval of a share, seed 0, 10,000 resamples: the harness's own."""
    rng = random.Random(seed)
    n = len(flags)
    xs = sorted(sum(rng.choices(flags, k=n)) / n for _ in range(draws))
    return [xs[int(0.025 * draws)], xs[int(0.975 * draws) - 1]]


def merge(plain: dict, closed_ids: list, verdicts: dict, read: dict) -> dict:
    """`plain`: the final think row's per-task verdicts by task id. `verdicts`: the closed replies' by task id
    (true, false or None for a fault). `read`: the full close's read."""
    controls = []

    def control(name: str, holds: bool, detail: str) -> None:
        controls.append({"control": name, "holds": bool(holds), "detail": detail})

    control("the plain row is whole", len(plain) == 1055, f"{len(plain)} tasks")
    closed = sorted(set(closed_ids))
    outside = [q for q in closed if q not in plain]
    control("the closed half is the registered set, inside the plain row", len(closed) == 375 and not outside,
            f"{len(closed)} ids" + (f", {len(outside)} outside" if outside else ""))
    passing = [q for q in closed if plain.get(q) is True]
    control("the plain row passes none of the closed half (its floor)", not passing,
            f"{len(passing)} of the closed half pass without the close")
    missing = [q for q in closed if q not in verdicts or verdicts[q] is None]
    control("every closed reply is scored, none a fault", not missing,
            f"{len(closed) - len(missing)} of {len(closed)} scored" + (f" ({missing[:4]} not)" if missing else ""))
    control("the full close's own controls hold", bool(read.get("controls_hold")), f"{len(read.get('controls', []))} controls")
    met = (read.get("bar") or {}).get("met")
    control("the full close's bar is met (the closed replies' lower bound above 0.10)", met is True, f"met: {met}")
    holds = all(c["holds"] for c in controls)

    merged = dict(plain)
    merged.update({q: bool(verdicts[q]) for q in closed if q in verdicts and verdicts[q] is not None})
    finished = [q for q in plain if q not in set(closed)]
    n, passed = len(plain), sum(1 for v in plain.values() if v)
    k, nk = sum(1 for q in closed if merged.get(q)), len(closed)
    f, fp = len(finished), sum(1 for q in finished if plain.get(q))
    assert sum(1 for v in merged.values() if v) == fp + k
    won = sum(1 for q in closed if merged.get(q) and not plain.get(q))
    lost = sum(1 for q in closed if plain.get(q) and not merged.get(q))
    p = BG.mcnemar_exact(won, lost) if (won or lost) else 1.0
    total_flags = [1 if merged[q] else 0 for q in plain]
    closed_flags = [1 if merged.get(q) else 0 for q in closed]
    lo, hi = bootstrap(total_flags, draws=DRAWS)
    klo, khi = bootstrap(closed_flags, draws=DRAWS) if closed else [None, None]
    share = passed / n if n else None
    out = {
        "what": "the row 'think, closed at the budget': the plain think row at 13,824 with every reply still thinking "
                "closed with the bridge's early-stop text and answered within 768, merged from the artefacts on disk",
        "registration": "docs/plan/wall3-close-claim.md (the spend)",
        "sources": {},
        "controls": controls, "controls_hold": holds,
        "n": n, "plain": {"passed": passed, "pass@1": round(100 * share, 2) if share is not None else None},
        "finished_half": {"rows": f, "passed": fp},
        "closed_half": {"rows": nk, "passed": k, "share": round(k / nk, 4) if nk else None,
                        "bootstrap95": [round(klo, 4), round(khi, 4)] if nk else None},
        "row": {"passed": fp + k, "pass@1": round(100 * (fp + k) / n, 2) if n else None,
                "bootstrap95": [round(100 * lo, 2), round(100 * hi, 2)] if n else None},
        "against_plain": {"won": won, "lost": lost, "mcnemar_p": p},
        "is_row": holds,
        "verdict": None,
    }
    if not holds:
        out["verdict"] = "the row is not said: " + "; ".join(c["control"] for c in controls if not c["holds"])
    else:
        r, b = out["row"], out["row"]["bootstrap95"]
        c, cb = out["closed_half"], out["closed_half"]["bootstrap95"]
        text = (f"with the thinking closed at the budget, the think row at 13,824 reads {r['pass@1']:.2f} "
                f"[{b[0]:.2f}, {b[1]:.2f}]: the closed replies pass {k} of {nk} [{100 * cb[0]:.2f}, {100 * cb[1]:.2f}], "
                f"the {f} that ended unchanged")
        if won > lost and p < 0.05:
            text += (f"; the closed row passes more tasks than the plain think row (won {won}, lost {lost}; exact "
                     f"McNemar p {p:.2g})")
        out["verdict"] = text
    return out


def load(path: Path):
    raw = path.read_bytes()
    return json.loads(raw), {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plain", default=PLAIN)
    ap.add_argument("--closed", default=CLOSED)
    ap.add_argument("--score", default=SCORE)
    ap.add_argument("--read", default=READ)
    ap.add_argument("--json", default="docs/log/frontier/wall3-close-row.json")
    args = ap.parse_args(argv)
    sources, files = {}, {}
    for name, rel in (("plain", args.plain), ("closed", args.closed), ("score", args.score), ("read", args.read)):
        path = ROOT / rel
        if not path.exists():
            say(f"the row is not said: {rel} is not on disk yet")
            return 1
        files[name], sources[rel] = load(path)
    plain = {t["qid"]: bool(t["passed"]) for t in files["plain"]["modes"]["think"]["per_task"]}
    verdicts = files["score"].get("verdicts") or {}
    out = merge(plain, files["closed"].get("ids", []), verdicts, files["read"])
    out["sources"] = sources
    path = ROOT / args.json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for c in out["controls"]:
        say(f"{'holds' if c['holds'] else 'FAILS'}: {c['control']} -- {c['detail']}")
    say(out["verdict"] + f"; wrote {args.json}")
    return 0 if out["is_row"] else 1


if __name__ == "__main__":
    sys.exit(main())
