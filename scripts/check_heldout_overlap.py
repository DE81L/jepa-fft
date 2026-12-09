#!/usr/bin/env python3
"""How close a held-out set comes to the sets its rule was designed on.

Two independent authors that are both language models, given similar briefs, write similar
sentences: A41 v3's fresh held-out set came back with v2's "show me how to tie a bowline knot step
by step" word for word, at the same position. An exact-match check misses the near copies, so this
reads every held-out line's nearest design line by the Jaccard overlap of their content words
(`bridge.content_words`, the same words the A35 leak check reads), and writes one JSON artefact:
the exact copies, the lines at or over ``--near`` (with their nearest design line), and the
distribution, so a set is cleaned before anything is scored on it.

CPU, seconds. ``--held`` and ``--design`` are JSONL files; ``--field`` names the text field (the
first of a comma-separated list that a row has is read).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind.bridge import content_words  # noqa: E402


def read_rows(path, fields: list[str]) -> list[dict]:
    """JSONL rows (the text in the first of ``fields`` a row has; a list, such as A37a's distractors,
    is one row per item, ids ``<id>:<n>``, and an item that is a dict is read by its "text", as A43's
    conversation turns are), or a ``.txt`` phrasing file: one line a text under ``## <section>``
    headers, ``#`` lines skipped, ids ``<section>:<n>``."""
    if str(path).endswith(".txt"):
        rows, section, n = [], "", 0
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                section, n = line[3:].strip(), 0
            elif line.strip() and not line.lstrip().startswith("#"):
                n += 1
                rows.append({"id": f"{section}:{n}", "text": line.strip()})
        return rows
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        row = json.loads(line)
        text = next((row[f] for f in fields if f in row), None)
        if isinstance(text, list):
            # A conversation's turns are dicts with a "text", A42's questions dicts with a "q", A1-A3's
            # episode questions dicts with a "question"; their other keys ("role", "gold", "answers")
            # must not pad the words. Anything else as it is.
            def item_text(t):
                if isinstance(t, dict):
                    return str(next((t[k] for k in ("text", "q", "message", "question") if k in t), t))
                return str(t)
            rows.extend({"id": f"{row.get('id')}:{n}", "text": item_text(t)} for n, t in enumerate(text, 1))
        elif text is not None:
            rows.append({"id": row.get("id"), "text": str(text)})
    return rows


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def nearest(held: list[dict], design: list[dict]) -> list[dict]:
    bags = [(d, set(content_words(d["text"]))) for d in design]
    out = []
    for h in held:
        mine = set(content_words(h["text"]))
        best, score = None, -1.0
        for d, theirs in bags:
            s = jaccard(mine, theirs)
            if s > score:
                best, score = d, s
        out.append({"id": h["id"], "text": h["text"], "nearest_id": None if best is None else best["id"],
                    "nearest_text": None if best is None else best["text"], "jaccard": max(score, 0.0),
                    "exact": best is not None and " ".join(h["text"].lower().split()) in
                    {" ".join(d["text"].lower().split()) for d, _ in bags}})
    return out


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--held", required=True)
    ap.add_argument("--design", required=True, help="comma-separated JSONL files")
    ap.add_argument("--field", default="message,text,turns")
    ap.add_argument("--near", type=float, default=0.6, help="a Jaccard at or over this is a near copy")
    ap.add_argument("--json", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    fields = [f for f in args.field.split(",") if f]
    held = read_rows(args.held, fields)
    if not held:
        # A set read as empty compares nothing and would print "0 exact": a pass that cannot fail
        # (2026-10-02, A43 v2's conversations under the old default fields).
        raise SystemExit(f"no held-out rows read from {args.held} with fields {fields}; name the text field with --field")
    design =[r for p in args.design.split(",") if p for r in read_rows(p, fields)]
    rows = nearest(held, design)
    scores = sorted(r["jaccard"] for r in rows)
    report = {"held": args.held, "design": args.design.split(","), "n_held": len(held), "n_design": len(design),
              "near": args.near, "n_exact": sum(r["exact"] for r in rows),
              "n_near": sum(r["jaccard"] >= args.near for r in rows),
              "quantiles": {q: scores[int(q * (len(scores) - 1))] for q in (0.5, 0.9, 0.99)} if scores else {},
              "flagged": [r for r in rows if r["exact"] or r["jaccard"] >= args.near]}
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"{report['n_exact']} exact and {report['n_near']} at Jaccard >= {args.near} of {len(held)} held-out lines "
          f"against {len(design)} design lines; median nearest {report['quantiles'].get(0.5)}; wrote {args.json}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
