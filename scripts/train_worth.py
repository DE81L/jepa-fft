#!/usr/bin/env python3
"""Fit the write gate: a logistic head over the frozen encoder's key, and the two cuts it is read at.

    .venv/bin/python scripts/train_worth.py --checkpoint checkpoints/mind-reader.pt \\
        --train data/mind/gate_train.jsonl --dev data/mind/gate_dev.jsonl \\
        --out checkpoints/mind-worth.npz --json docs/log/mind-worth.json --md docs/log/mind-worth.md

The gate's input is the **key**: the frozen backbone's pooled vector, the same address retrieval
uses. No compressor is involved, so this runs on the backbone alone (``--backbone``); pass
``--checkpoint`` as well as, or instead of, a name and the backbone comes from a reader
checkpoint, which is what makes the scorer's ``encoder_id`` match the memories it will gate
(`src/jepa/mind/memory.py`, ``attach_worth``). With a bare ``--backbone`` no ``encoder_id`` is
recorded and no memory refuses the scorer -- that is for a smoke, not for a release.

**Two cuts, two prices** (`docs/plan/endgame.md`, decision 9 as amended 2026-09-18):

``worth_reject``       chosen at exchange rate **1/3**: one lost fact costs three admitted noise
                       lines, because a fact refused at the write can never come back while a
                       noise line in the buffer still has to survive sleep.
``worth_consolidate``  chosen at exchange rate **3**: one admitted falsehood costs three lost
                       facts, because here it becomes long-term memory.

Both are chosen on **dev**, never on the keys the head was fitted on: a cut chosen on scores
that are too good lands too high. Every cost in the report comes with what bounds it -- admit
everything, reject everything, and the oracle's zero -- because a cost with no floor beside it
cannot be read. ``control_shuffled_labels`` is the mutant: the same fit on permuted labels, whose
dev AUROC must sit at 0.5. If it does not, the number above it is not measuring the gate.

Rows are one JSON object per line, ``{"text": ..., "label": 0|1, "source": ...}``, with 1 for
something worth learning. ``source`` is free-form and is reported as its own cell, because a
pooled error rate over "told facts" and "small talk" is a mean over two different problems.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_reader as ER  # noqa: E402  git_head, sha256_file, write_json, peak_rss_mb: one implementation
from jepa.mind.worth import WorthScorer, auroc, choose_thresholds  # noqa: E402

REJECT_RATE = 1.0 / 3.0
CONSOLIDATE_RATE = 3.0


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def read_gate_rows(path, *, limit: int | None = None, seed: int = 0) -> list[dict]:
    """Gate rows from a JSONL file, validated. Sampled rather than truncated when ``limit`` is
    set: a gate file may be grouped by source, and the first N lines of a grouped file are one
    source."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("text", "label"):
                if key not in row:
                    raise ValueError(f"{path}:{n} has no {key!r}")
            if row["label"] not in (0, 1, True, False):
                raise ValueError(f"{path}:{n} label {row['label']!r} is not 0 or 1")
            if not str(row["text"]).strip():
                raise ValueError(f"{path}:{n} has an empty text")
            rows.append({"text": str(row["text"]), "label": int(row["label"]), "source": str(row.get("source", "unset"))})
    if not rows:
        raise ValueError(f"{path} holds no gate rows")
    if limit is not None and len(rows) > limit:
        idx = np.random.default_rng(seed).permutation(len(rows))[:limit]
        rows = [rows[i] for i in sorted(idx)]
    return rows


def embed_keys(backbone, texts: list[str], *, batch: int = 64, log=None) -> np.ndarray:
    """``[n, d_key]`` unit vectors: the backbone's pooled output, which is the memory's address.

    Batched in the order given, because mean/CLS pooling is masked and so does not depend on
    what a sentence was batched with (`src/jepa/mind/encoder.py`).
    """
    out = np.zeros((len(texts), backbone.dim), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(texts), batch):
        chunk = texts[s:s + batch]
        out[s:s + len(chunk)] = backbone(chunk)[2].float().cpu().numpy()
        if log and (s // batch) % 20 == 0:
            log(f"  embedded {min(s + batch, len(texts))}/{len(texts)} ({time.time() - t0:.0f}s)")
    return out


# --------------------------------------------------------------------------------------
# Scoring the gate
# --------------------------------------------------------------------------------------

def error_rates(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """What a cut does to one cell: an input is rejected when its score is **below** it, which
    is ``LatentMemory``'s own rule."""
    admitted = scores >= threshold
    facts, noise = labels == 1, labels == 0
    n_f, n_n = int(facts.sum()), int(noise.sum())
    return {
        "n": int(labels.size), "n_facts": n_f, "n_noise": n_n,
        "fact_reject_rate": None if n_f == 0 else float((~admitted & facts).sum() / n_f),
        "noise_admit_rate": None if n_n == 0 else float((admitted & noise).sum() / n_n),
        "mean_score_facts": None if n_f == 0 else float(scores[facts].mean()),
        "mean_score_noise": None if n_n == 0 else float(scores[noise].mean()),
    }


def by_source(rows: list[dict], scores: np.ndarray, labels: np.ndarray, thresholds: dict) -> dict:
    """Per source, then the pool: no bare mean over cells that are different problems."""
    sources = sorted({r["source"] for r in rows})
    out: dict = {}
    for name, cut in thresholds.items():
        cells = {src: error_rates(scores[[i for i, r in enumerate(rows) if r["source"] == src]],
                                  labels[[i for i, r in enumerate(rows) if r["source"] == src]], cut)
                 for src in sources}
        out[name] = {"threshold": cut, "pooled": error_rates(scores, labels, cut), "by_source": cells}
    return out


def fit_scorer(keys: np.ndarray, labels: np.ndarray, *, l2: float, seed: int) -> WorthScorer:
    return WorthScorer().fit(keys, labels, l2=l2, seed=seed)


def thin_curve(choice: dict, keep: int = 512) -> dict:
    """``choose_thresholds`` returns one point per distinct score, which on 20k dev rows is 20k
    points times four arrays in a report nobody plots at that resolution. Evenly spaced points
    are kept, the chosen cut among them; the cut itself is a field of its own either way."""
    curve = choice.get("curve") or {}
    n = len(curve.get("threshold", []))
    if n <= keep:
        return choice
    idx = sorted(set(np.linspace(0, n - 1, keep).round().astype(int).tolist()))
    choice["curve"] = {k: [v[i] for i in idx] for k, v in curve.items()}
    choice["curve_thinned_from"] = n
    return choice


def render_markdown(report: dict) -> str:
    cuts = report["thresholds"]
    lines = [f"# The write gate: `{report['out']}`", "",
             f"{time.strftime('%Y-%m-%d')}. `scripts/train_worth.py`, backbone `{report['encoder']['backbone']}` "
             f"(pooling `{report['encoder']['pooling']}`, d={report['encoder']['d_key']}), "
             f"encoder_id `{report['encoder']['encoder_id']}`. "
             f"{report['data']['train']['n']} train rows, {report['data']['dev']['n']} dev rows, git "
             f"`{str(report.get('git_head'))[:7]}`.", "",
             "## Separation", "",
             "| | AUROC | what it is |", "|---|---|---|",
             f"| dev | {report['auroc']['dev']:.3f} | the number the thresholds are chosen on |",
             f"| train | {report['auroc']['train']:.3f} | fitted on these keys; above dev by construction |",
             f"| control: shuffled labels, dev | {report['control_shuffled_labels']['auroc_dev']:.3f} | "
             "the mutant. A gate fitted on permuted labels separates nothing, so this is 0.5; if it is not, "
             "the row above is reading something other than the label |", "",
             "## The two cuts", "",
             "| | threshold | exchange rate | cost | admit-all | reject-all | oracle | lost facts | admitted noise |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in ("worth_reject", "worth_consolidate"):
        c = report["choice"][name]
        lines.append(f"| `{name}` | {cuts[name]:.4f} | {c['exchange_rate']:.3f} | {c['cost']:.1f} | "
                     f"{c['cost_admit_all']:.1f} | {c['cost_reject_all']:.1f} | {c['cost_ceiling_oracle']:.1f} | "
                     f"{c['lost_facts']} | {c['admitted_noise']} |")
    lines += ["", f"Cost is `lost_facts + rate * admitted_noise` on dev; the floor is the better of admit-all and "
              f"reject-all ({report['choice']['worth_reject']['cost_floor_trivial']:.1f} and "
              f"{report['choice']['worth_consolidate']['cost_floor_trivial']:.1f}), the ceiling is the oracle's 0. "
              f"A gate whose cost does not beat its floor is not worth attaching.", ""]
    if not report["band"]["ordered"]:
        lines += [f"**The two cuts are out of order** (`worth_reject` {cuts['worth_reject']:.4f} is above "
                  f"`worth_consolidate` {cuts['worth_consolidate']:.4f}). Decision 9 prices them apart so that a band "
                  "is left in which recurrence and retrieval use decide; there is none here.", ""]
    lines += ["## Error rates per source, at each cut", "",
              "| cut | source | n | facts rejected | noise admitted |", "|---|---|---|---|---|"]
    for name in ("worth_reject", "worth_consolidate"):
        cell = report["errors"][name]
        for src, e in list(cell["by_source"].items()) + [("**pooled**", cell["pooled"])]:
            fr = "-" if e["fact_reject_rate"] is None else f"{e['fact_reject_rate']:.3f}"
            na = "-" if e["noise_admit_rate"] is None else f"{e['noise_admit_rate']:.3f}"
            lines.append(f"| `{name}` | {src} | {e['n']} | {fr} | {na} |")
    lines += ["", f"Wall time {report.get('seconds', 0):.0f} s, peak RSS {report.get('peak_rss_mb', 0):.0f} MB.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", default="data/mind/gate_train.jsonl")
    ap.add_argument("--dev", default="data/mind/gate_dev.jsonl")
    ap.add_argument("--out", default="checkpoints/mind-worth.npz")
    ap.add_argument("--json", default=None, help="default docs/log/<out stem>.json")
    ap.add_argument("--md", default=None, help="default docs/log/<out stem>.md")
    ap.add_argument("--checkpoint", default=None, help="reader checkpoint: its backbone, and its encoder_id")
    ap.add_argument("--backbone", default=None, help="a backbone name or directory, when there is no checkpoint yet")
    ap.add_argument("--pooling", default="auto", choices=("auto", "cls", "mean"))
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--l2", type=float, default=1e-2)
    ap.add_argument("--limit", type=int, default=None, help="sample at most this many rows from each file")
    ap.add_argument("--reject-rate", type=float, default=REJECT_RATE, help="exchange rate for worth_reject (decision 9)")
    ap.add_argument("--consolidate-rate", type=float, default=CONSOLIDATE_RATE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    stem = Path(args.out).stem
    args.json = args.json or f"docs/log/{stem}.json"
    args.md = args.md or f"docs/log/{stem}.md"
    if not args.checkpoint and not args.backbone:
        raise SystemExit("one of --checkpoint or --backbone is needed: the gate reads the encoder's key")

    from transformers.utils import logging as hf_logging

    from jepa.encoder import pick_device
    from jepa.mind.encoder import Backbone, load_encoder

    hf_logging.disable_progress_bar()
    t0 = time.time()
    device = pick_device(args.device)
    train = read_gate_rows(args.train, limit=args.limit, seed=args.seed)
    dev = read_gate_rows(args.dev, limit=args.limit, seed=args.seed + 1)
    y_tr = np.array([r["label"] for r in train])
    y_dev = np.array([r["label"] for r in dev])
    for name, y in (("train", y_tr), ("dev", y_dev)):
        if y.min() == y.max():
            raise SystemExit(f"the {name} rows are all label {int(y[0])}; a gate needs both classes")

    encoder_id = None
    if args.checkpoint:
        encoder = load_encoder(args.checkpoint, device)
        backbone, encoder_id = encoder.backbone, encoder.encoder_id
        if args.backbone and args.backbone != backbone.name:
            print(f"--backbone {args.backbone} ignored: the checkpoint names {backbone.name}", flush=True)
    else:
        # No encoder_id: `LatentMemory.attach_worth` only refuses when both sides name one, so a
        # scorer fitted this way attaches to any memory. Fine for a smoke, wrong for a release.
        backbone = Backbone.from_pretrained(args.backbone, device=device, pooling=args.pooling, max_len=args.max_len)
    print(f"{len(train)} train / {len(dev)} dev rows; keys from {backbone.name} ({backbone.dim}d, {backbone.pooling}) "
          f"on {device}", flush=True)

    log = lambda s: print(s, flush=True)  # noqa: E731
    k_tr = embed_keys(backbone, [r["text"] for r in train], batch=args.batch, log=log)
    k_dev = embed_keys(backbone, [r["text"] for r in dev], batch=args.batch, log=log)

    scorer = fit_scorer(k_tr, y_tr, l2=args.l2, seed=args.seed)
    s_tr, s_dev = scorer.predict(k_tr), scorer.predict(k_dev)
    # The mutant: the same fit on permuted labels. It must not separate the dev set.
    shuffled = np.random.default_rng(args.seed).permutation(y_tr)
    control = fit_scorer(k_tr, shuffled, l2=args.l2, seed=args.seed)

    reject = thin_curve(choose_thresholds(s_dev, y_dev, exchange_rate=args.reject_rate))
    consolidate = thin_curve(choose_thresholds(s_dev, y_dev, exchange_rate=args.consolidate_rate))
    # The same function prices any cut on this score (`jepa.mind.worth.choose_thresholds`); at
    # the consolidation stage what it returns is ``worth_consolidate``, so it is renamed here
    # rather than left under a field name that would be read as the other cut.
    consolidate["worth_consolidate"] = consolidate.pop("worth_reject")
    cuts = {"worth_reject": reject["worth_reject"], "worth_consolidate": consolidate["worth_consolidate"]}

    scorer.meta = {**scorer.meta, "encoder_id": encoder_id, "backbone": backbone.name, "pooling": backbone.pooling,
                   "d_key": backbone.dim, "max_len": backbone.max_len,
                   "worth_reject": cuts["worth_reject"], "worth_consolidate": cuts["worth_consolidate"],
                   "auroc_dev": auroc(s_dev, y_dev), "train": str(args.train), "dev": str(args.dev),
                   "git_head": ER.git_head(), "written": time.strftime("%Y-%m-%d")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scorer.save(args.out)

    report = {
        "script": "scripts/train_worth.py", "args": vars(args), "git_head": ER.git_head(), "out": str(args.out),
        "encoder": {"backbone": backbone.name, "pooling": backbone.pooling, "d_key": backbone.dim,
                    "encoder_id": encoder_id, "checkpoint": args.checkpoint, "device": str(device)},
        "data": {side: {"path": str(path), "sha256": ER.sha256_file(path), "n": len(rows),
                        "n_facts": int(sum(r["label"] for r in rows)),
                        "by_source": dict(Counter(f"{r['source']}/{r['label']}" for r in rows))}
                 for side, path, rows in (("train", args.train, train), ("dev", args.dev, dev))},
        "auroc": {"dev": auroc(s_dev, y_dev), "train": auroc(s_tr, y_tr)},
        "control_shuffled_labels": {"auroc_dev": auroc(control.predict(k_dev), y_dev),
                                    "auroc_train_on_its_own_labels": auroc(control.predict(k_tr), shuffled),
                                    "what": "the same fit on permuted train labels; its dev AUROC is 0.5 when the "
                                            "AUROC above is reading the label and not the split"},
        "thresholds": cuts,
        "choice": {"worth_reject": reject, "worth_consolidate": consolidate},
        "band": {"ordered": cuts["worth_reject"] <= cuts["worth_consolidate"],
                 "width": cuts["worth_consolidate"] - cuts["worth_reject"],
                 "what": "between the two cuts an entry is admitted but not consolidated on worth alone, and "
                         "recurrence or retrieval use decides (decision 9, amended 2026-09-18)"},
        "errors": by_source(dev, s_dev, y_dev, cuts),
        "fit": scorer.meta,
    }
    report["seconds"], report["peak_rss_mb"] = time.time() - t0, ER.peak_rss_mb()
    ER.write_json(args.json, report)
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text(render_markdown(report), encoding="utf-8")
    print(f"AUROC dev {report['auroc']['dev']:.3f} (shuffled-label control {report['control_shuffled_labels']['auroc_dev']:.3f})")
    print(f"worth_reject {cuts['worth_reject']:.4f} at rate {args.reject_rate:.3f}: cost {reject['cost']:.1f} "
          f"against admit-all {reject['cost_admit_all']:.1f} / reject-all {reject['cost_reject_all']:.1f}")
    print(f"worth_consolidate {cuts['worth_consolidate']:.4f} at rate {args.consolidate_rate:.3f}: cost "
          f"{consolidate['cost']:.1f} against admit-all {consolidate['cost_admit_all']:.1f} / reject-all "
          f"{consolidate['cost_reject_all']:.1f}")
    print(f"wrote {args.out}, {args.json}, {args.md}  ({report['seconds']:.0f}s, peak RSS {report['peak_rss_mb']:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
