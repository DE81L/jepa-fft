#!/usr/bin/env python3
"""Row A35 v1, stage K0: where in Qwen3-1.7B the write decision can be read (`docs/plan/endgame.md`,
"A35 v1, pre-registered 2026-09-30", and "A35 K0's open details, fixed 2026-10-01 before its run").

The gate today is a logistic head on the encoder's 384-d key (`checkpoints/mind-worth.npz`). A35
moves the decision into the model: the same head, fitted the same way (`WorthScorer`'s IRLS, l2 0.01),
on one layer's pooled state of the reader's own language model with **every adapter off** -- the
published Qwen3-1.7B, one no-grad forward, no memory. K0 asks which state, on 4,000 train and 4,000
dev rows of the gate's own data (`train_worth.read_gate_rows`, the same seeds), over

  layers {7, 14, 21, 28} x pooling {last token, mean} x input {plain sentence, prompted}

where "prompted" is the sentence inside one fixed question (`PROMPT`) through the chat template,
thinking off. Each configuration is fitted on train and priced on dev at decision 9's two cuts, each
chosen on dev (`choose_thresholds`: the write at 1/3, consolidation at 3); its cost is the sum. Beside
them, on the same rows:

  linear-4k      the linear gate refitted on the same 4,000 train keys: the same-data baseline
  linear-shipped the shipped gate, fitted on all 40,000: reported
  zero-shot      the prompted model's own Yes-against-No logit, no fit: the floor
  M1             the pick refitted on shuffled labels: dev AUROC must sit in [0.45, 0.55]

The pick is the lowest dev cost. K0 STOPs when the pick is worse than linear-4k with the paired
interval over dev rows excluding 0 (per-row cost at each one's own cuts, `row_costs`).

One JSON artefact (``--json``). About 10-15 min on the RTX 3060: 16,000 forwards and 17 fits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jepa.mind import lm_state  # noqa: E402  (the forward and the pooling: one implementation, the system's)
from jepa.mind.lm_state import INPUTS, LAYERS, POOLS, config_name, pool  # noqa: E402,F401
from jepa.mind.worth import WorthScorer, auroc, choose_thresholds  # noqa: E402

# Decision 9's prices, as `scripts/train_worth.py` charges them: at the write a lost fact costs three
# admitted noise lines (rate 1/3), at consolidation an admitted noise line costs three lost facts.
REJECT_RATE, CONSOLIDATE_RATE = 1.0 / 3.0, 3.0
L2 = 1e-2
# The one question the prompted input asks, fixed before the run. Its answer token is read as the
# zero-shot floor; its last state is what the prompted heads read.
PROMPT = ("Someone you work for as a personal assistant just said this to you:\n\n{text}\n\n"
          "Should you keep it in your long-term memory about them? Answer Yes or No.")
YES, NO = "Yes", "No"
M1_BAND = (0.45, 0.55)
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


# --------------------------------------------------------------------------------------
# pure parts (tested without a model)
# --------------------------------------------------------------------------------------

def row_costs(scores, labels, cut: float, rate: float) -> np.ndarray:
    """Each row's cost at one cut, the way `choose_thresholds` adds them up: a fact below the cut is
    lost (1), noise at or above it is admitted (``rate``)."""
    s, y = np.asarray(scores, float), np.asarray(labels).astype(bool)
    return np.where(y, (s < cut).astype(float), rate * (s >= cut).astype(float))


def price(scores, labels) -> dict:
    """Both of decision 9's cuts chosen on these scores, their costs, and each row's total cost."""
    reject = choose_thresholds(scores, labels, exchange_rate=REJECT_RATE)
    consolidate = choose_thresholds(scores, labels, exchange_rate=CONSOLIDATE_RATE)
    per_row = (row_costs(scores, labels, reject["worth_reject"], REJECT_RATE)
               + row_costs(scores, labels, consolidate["worth_reject"], CONSOLIDATE_RATE))
    return {"auroc": auroc(scores, labels), "cost": float(reject["cost"] + consolidate["cost"]),
            "cost_reject": reject["cost"], "cost_consolidate": consolidate["cost"],
            "worth_reject": reject["worth_reject"], "worth_consolidate": consolidate["worth_reject"],
            "fact_recall_at_write": reject["fact_recall"], "noise_admit_at_write": reject["noise_admit_rate"],
            "per_row": per_row}


def paired_cost(a: np.ndarray, b: np.ndarray, *, n_boot: int, seed: int) -> dict:
    """``sum(a) - sum(b)`` over the same dev rows, with a 95 % bootstrap interval over the rows."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    draws = np.array([d[rng.integers(0, d.size, d.size)].sum() for _ in range(n_boot)]) if n_boot else np.array([d.sum()])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"value": float(d.sum()), "lo": float(lo), "hi": float(hi), "n": int(d.size)}


def decide(configs: dict, linear: dict, *, n_boot: int, seed: int) -> dict:
    """The pick (lowest dev cost) and K0's STOP rule against the same-data linear gate."""
    name = min(configs, key=lambda k: (configs[k]["cost"], k))
    diff = paired_cost(configs[name]["per_row"], linear["per_row"], n_boot=n_boot, seed=seed)
    return {"pick": name, "pick_cost": configs[name]["cost"], "linear_cost": linear["cost"],
            "pick_minus_linear": diff, "stop": bool(diff["lo"] > 0),
            "rule": "STOP when the pick's dev cost exceeds linear-4k's with the paired 95% interval over rows above 0"}


def single_token(tok, word: str) -> int:
    ids = tok.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise SystemExit(f"{word!r} is {len(ids)} tokens in this vocabulary; the zero-shot floor needs one")
    return int(ids[0])


# --------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------

def features(model, texts: list[str], *, prompted: bool, layers, batch: int, max_len: int, yes: int, no: int,
             prompt: str = PROMPT):
    """Pooled states ``{(layer, pool): [n, d]}`` for the texts, and (prompted) the Yes-minus-No logit.
    ``prompt`` is the question a prompted input asks (``{text}`` is the line); A35's by default, and
    another probe's own (`scripts/self_route_probe.py`) where it reads a different decision.

    The forward and the pooling are `jepa.mind.lm_state.features`, the code `system.Mind`'s v4 self route
    runs, with every pooling, the answer logit, and this probe's progress line every 25 batches."""
    kind = "prompted" if prompted else "plain"
    return lm_state.features(model, texts, prompted=prompted, layers=layers, batch=batch, max_len=max_len,
                             prompt=prompt, yes=yes, no=no,
                             progress=lambda done, total, seconds: say(f"  {kind}: {done}/{total} ({seconds:.0f}s)"))


def fit_price(x_tr, y_tr, x_dev, y_dev, *, seed: int) -> dict:
    scorer = WorthScorer().fit(x_tr, y_tr, l2=L2, seed=seed)
    return price(scorer.predict(x_dev), y_dev)


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "per_row"}


def run(args) -> dict:
    import torch  # noqa: F401  (the reader and the encoder need it; imported here so the module is numpy-only)
    from train_worth import embed_keys, read_gate_rows

    from jepa.encoder import pick_device
    from jepa.mind.encoder import load_encoder
    from jepa.mind.reader import load_reader

    device = pick_device(args.device)
    train = read_gate_rows(args.train, limit=args.limit, seed=args.seed)
    dev = read_gate_rows(args.dev, limit=args.limit, seed=args.seed + 1)
    y_tr = np.array([r["label"] for r in train])
    y_dev = np.array([r["label"] for r in dev])
    say(f"{len(train)} train / {len(dev)} dev rows (facts {y_tr.mean():.3f} / {y_dev.mean():.3f})")
    report: dict = {"row": "A35", "stage": "K0", "config": vars(args), "prompt": PROMPT,
                    "rates": {"reject": REJECT_RATE, "consolidate": CONSOLIDATE_RATE}, "l2": L2,
                    "data": {"n_train": len(train), "n_dev": len(dev), "facts_train": float(y_tr.mean()),
                             "facts_dev": float(y_dev.mean())}}

    # The linear gate, on the encoder's keys: refitted on these rows, and as shipped.
    encoder = load_encoder(args.checkpoint, device)
    k_tr = embed_keys(encoder.backbone, [r["text"] for r in train], batch=64)
    k_dev = embed_keys(encoder.backbone, [r["text"] for r in dev], batch=64)
    linear = fit_price(k_tr, y_tr, k_dev, y_dev, seed=args.seed)
    shipped = price(WorthScorer.load(args.worth).predict(k_dev), y_dev)
    report["linear_4k"], report["linear_shipped"] = strip(linear), strip(shipped)
    say(f"linear-4k dev cost {linear['cost']:.1f} (AUROC {linear['auroc']:.4f}); shipped {shipped['cost']:.1f}")
    del encoder

    reader = load_reader(args.checkpoint, device)
    model = reader.model
    yes, no = single_token(model.tok, YES), single_token(model.tok, NO)
    configs: dict = {}
    feats = {}
    for inp in INPUTS:
        f_tr, _ = features(model, [r["text"] for r in train], prompted=inp == "prompted", layers=args.layers,
                           batch=args.batch, max_len=args.max_len, yes=yes, no=no)
        f_dev, margin = features(model, [r["text"] for r in dev], prompted=inp == "prompted", layers=args.layers,
                                 batch=args.batch, max_len=args.max_len, yes=yes, no=no)
        if margin is not None:
            zero = price(1.0 / (1.0 + np.exp(-margin.astype(np.float64))), y_dev)
            report["zero_shot"] = strip(zero)
            say(f"zero-shot dev cost {zero['cost']:.1f} (AUROC {zero['auroc']:.4f})")
        for layer in args.layers:
            for how in POOLS:
                name = config_name(inp, layer, how)
                configs[name] = fit_price(f_tr[(layer, how)], y_tr, f_dev[(layer, how)], y_dev, seed=args.seed)
                feats[name] = (f_tr[(layer, how)], f_dev[(layer, how)])
                say(f"{name}: dev cost {configs[name]['cost']:.1f}, AUROC {configs[name]['auroc']:.4f}")
    report["configs"] = {k: strip(v) for k, v in configs.items()}
    verdict = decide(configs, linear, n_boot=args.boot, seed=args.seed)
    # M1 at the pick: the same fit on permuted labels must not separate dev.
    x_tr, x_dev = feats[verdict["pick"]]
    shuffled = np.random.default_rng(args.seed).permutation(y_tr)
    m1 = auroc(WorthScorer().fit(x_tr, shuffled, l2=L2, seed=args.seed).predict(x_dev), y_dev)
    verdict["m1_auroc_dev"] = m1
    verdict["m1_in_band"] = bool(M1_BAND[0] <= m1 <= M1_BAND[1])
    verdict["vs_shipped"] = paired_cost(configs[verdict["pick"]]["per_row"], shipped["per_row"], n_boot=args.boot,
                                        seed=args.seed)
    if "zero_shot" in report:
        verdict["zero_shot_below_pick"] = bool(report["zero_shot"]["cost"] > configs[verdict["pick"]]["cost"])
    report["verdict"] = verdict
    return report


def heldout_lines(path) -> list[dict]:
    """B2's lines: the merged held-out set's ``remember`` (1) and ``not`` (0) rows with their cells;
    ``report`` rows (questions, disputes, leaks) are scored by no bar."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [{"id": r["id"], "text": r["text"], "label": int(r["label"] == "remember"), "cell": r["cell"]}
            for r in rows if r["label"] in ("remember", "not")]


def b2(head_scores, linear_scores, labels, cells, head_cuts: dict, linear_cuts: dict, *, n_boot: int,
       seed: int) -> dict:
    """B2 as registered: decision 9's cost per line, head minus the shipped linear gate, each at its own
    dev cuts, paired over lines (bar: the interval entirely below 0), and facts refused at the write
    (bar: head <= linear + 0.02). Per cell, then pooled."""
    y = np.asarray(labels)

    def per_line(scores, cuts):
        return (row_costs(scores, y, cuts["reject"], REJECT_RATE) + row_costs(scores, y, cuts["consolidate"],
                                                                              CONSOLIDATE_RATE))

    head_cost, lin_cost = per_line(head_scores, head_cuts), per_line(linear_scores, linear_cuts)
    facts = y == 1
    refused = {"head": float((np.asarray(head_scores)[facts] < head_cuts["reject"]).mean()),
               "linear": float((np.asarray(linear_scores)[facts] < linear_cuts["reject"]).mean())}
    diff = paired_cost(head_cost, lin_cost, n_boot=n_boot, seed=seed)
    out = {"n": int(y.size), "head_cost": float(head_cost.sum()), "linear_cost": float(lin_cost.sum()),
           "head_minus_linear": diff, "cost_ok": bool(diff["hi"] < 0), "facts_refused": refused,
           "facts_refused_ok": bool(refused["head"] <= refused["linear"] + 0.02), "cells": {}}
    for cell in sorted(set(cells)):
        sel = np.array([c == cell for c in cells])
        out["cells"][cell] = {"n": int(sel.sum()), "head_cost": float(head_cost[sel].sum()),
                              "linear_cost": float(lin_cost[sel].sum())}
    out["passes"] = bool(out["cost_ok"] and out["facts_refused_ok"])
    return out


def k1a(args) -> dict:
    """K1a: the pick fitted on the linear gate's 40,000 train rows, its two cuts on dev, M1, and B2
    once on the held-out set (with M3, B2's scores permuted), the head saved for K1b."""
    from train_worth import embed_keys, read_gate_rows

    from jepa.encoder import pick_device
    from jepa.mind.encoder import load_encoder
    from jepa.mind.reader import load_reader

    k0 = json.loads(Path(args.k0).read_text(encoding="utf-8"))
    if k0["verdict"]["stop"]:
        raise SystemExit(f"K0 stopped ({args.k0}); there is no K1")
    pick = k0["verdict"]["pick"]
    inp, layer_s, how = pick.split("/")
    layer = int(layer_s[1:])
    device = pick_device(args.device)
    train = read_gate_rows(args.train, limit=args.train_limit, seed=args.seed)
    dev = read_gate_rows(args.dev, limit=args.dev_limit, seed=args.seed + 1)
    held = heldout_lines(args.heldout)
    y_tr, y_dev = np.array([r["label"] for r in train]), np.array([r["label"] for r in dev])
    y_held = np.array([h["label"] for h in held])
    say(f"K1a at {pick}: {len(train)} train, {len(dev)} dev, {len(held)} held-out lines")
    report: dict = {"row": "A35", "stage": "K1a", "pick": pick, "config": vars(args),
                    "data": {"n_train": len(train), "n_dev": len(dev), "n_held": len(held)}}

    # The shipped linear gate on the held-out lines, at its own stored cuts (chosen on its dev).
    encoder = load_encoder(args.checkpoint, device)
    shipped = WorthScorer.load(args.worth)
    lin_held = shipped.predict(embed_keys(encoder.backbone, [h["text"] for h in held], batch=64))
    lin_cuts = {"reject": float(shipped.meta["worth_reject"]), "consolidate": float(shipped.meta["worth_consolidate"])}
    del encoder

    model = load_reader(args.checkpoint, device).model
    yes, no = single_token(model.tok, YES), single_token(model.tok, NO)
    kw = dict(prompted=inp == "prompted", layers=(layer,), batch=args.batch, max_len=args.max_len, yes=yes, no=no)

    def feats(texts):
        return features(model, texts, **kw)[0][(layer, how)]

    x_tr = feats([r["text"] for r in train])
    head = WorthScorer().fit(x_tr, y_tr, l2=L2, seed=args.seed)
    s_dev = head.predict(feats([r["text"] for r in dev]))
    dev_price = price(s_dev, y_dev)
    head_cuts = {"reject": dev_price["worth_reject"], "consolidate": dev_price["worth_consolidate"]}
    report["dev"] = strip(dev_price)
    head.meta = {"row": "A35", "stage": "K1a", "config": pick, "worth_reject": head_cuts["reject"],
                 "worth_consolidate": head_cuts["consolidate"], "checkpoint": args.checkpoint, "l2": L2,
                 "n_train": len(train), "train": args.train, "dev": args.dev}
    Path(args.head).parent.mkdir(parents=True, exist_ok=True)
    head.save(args.head)

    shuffled = np.random.default_rng(args.seed).permutation(y_tr)
    m1 = auroc(WorthScorer().fit(x_tr, shuffled, l2=L2, seed=args.seed).predict(feats([r["text"] for r in dev[:2000]])),
               y_dev[:2000])
    report["m1"] = {"auroc_dev": m1, "in_band": bool(M1_BAND[0] <= m1 <= M1_BAND[1])}

    head_held = head.predict(feats([h["text"] for h in held]))
    cells = [h["cell"] for h in held]
    report["b2"] = b2(head_held, lin_held, y_held, cells, head_cuts, lin_cuts, n_boot=args.boot, seed=args.seed)
    permuted = np.random.default_rng(args.seed + 7).permutation(head_held)
    report["m3"] = b2(permuted, lin_held, y_held, cells, head_cuts, lin_cuts, n_boot=args.boot, seed=args.seed)
    report["m3_ok"] = not report["m3"]["cost_ok"]
    report["b2_valid"] = bool(report["m1"]["in_band"] and report["m3_ok"])
    report["verdict"] = {"b2_passes": report["b2"]["passes"], "valid": report["b2_valid"],
                         "next": "K1b (integration, cost) and K2" if report["b2"]["passes"] and report["b2_valid"]
                         else "stop: K2 is skipped (pre-registered)"}
    report["head"] = {"path": args.head}
    return report


def constrained_write_cut(scores, labels, *, max_refused: float) -> dict:
    """The write cut (decision 9 at rate 1/3) with the lowest cost among cuts that refuse at most
    ``max_refused`` of the facts; the most permissive cut wins a tie, as `choose_thresholds` does."""
    curve = choose_thresholds(scores, labels, exchange_rate=REJECT_RATE)["curve"]
    n_facts = int(np.asarray(labels).astype(bool).sum())
    best = None
    for cut, lost, cost in zip(curve["threshold"], curve["lost_facts"], curve["cost"]):
        if n_facts and lost / n_facts > max_refused + 1e-12:
            continue
        if best is None or cost < best["cost"] - 1e-12:
            best = {"cut": float(cut), "cost": float(cost), "facts_refused": lost / n_facts if n_facts else None}
    if best is None:
        raise ValueError("no cut refuses few enough facts")
    return best


def k2a(args) -> dict:
    """A35 v2a: K1a's head, its two cuts chosen on natural speech (the spent v1 held-out set), then B2
    once on the fresh held-out set; M3 as v1's; M1 on all dev rows of the gate."""
    from train_worth import embed_keys, read_gate_rows

    from jepa.encoder import pick_device
    from jepa.mind.encoder import load_encoder
    from jepa.mind.reader import load_reader

    head = WorthScorer.load(args.head)
    k1a_report = json.loads(Path(args.k1a).read_text(encoding="utf-8"))
    pick = head.meta.get("config")
    if pick != k1a_report["pick"] or int(head.meta.get("n_train", 0)) != int(k1a_report["data"]["n_train"]):
        raise SystemExit(f"{args.head} is not K1a's head (config {pick}, n_train {head.meta.get('n_train')})")
    inp, layer_s, how = pick.split("/")
    layer = int(layer_s[1:])
    device = pick_device(args.device)
    dev_nat, held = heldout_lines(args.natural_dev), heldout_lines(args.heldout)
    y_nat, y_held = np.array([h["label"] for h in dev_nat]), np.array([h["label"] for h in held])
    encoder = load_encoder(args.checkpoint, device)
    shipped = WorthScorer.load(args.worth)
    lin_nat = shipped.predict(embed_keys(encoder.backbone, [h["text"] for h in dev_nat], batch=64))
    lin_held = shipped.predict(embed_keys(encoder.backbone, [h["text"] for h in held], batch=64))
    lin_cuts = {"reject": float(shipped.meta["worth_reject"]), "consolidate": float(shipped.meta["worth_consolidate"])}
    del encoder
    model = load_reader(args.checkpoint, device).model
    yes, no = single_token(model.tok, YES), single_token(model.tok, NO)
    kw = dict(prompted=inp == "prompted", layers=(layer,), batch=args.batch, max_len=args.max_len, yes=yes, no=no)

    def feats(texts):
        return features(model, texts, **kw)[0][(layer, how)]

    s_nat = head.predict(feats([h["text"] for h in dev_nat]))
    lin_refused_nat = float((lin_nat[y_nat == 1] < lin_cuts["reject"]).mean())
    write = constrained_write_cut(s_nat, y_nat, max_refused=lin_refused_nat + 0.02)
    consolidate = choose_thresholds(s_nat, y_nat, exchange_rate=CONSOLIDATE_RATE)
    head_cuts = {"reject": write["cut"], "consolidate": consolidate["worth_reject"]}
    report: dict = {"row": "A35", "stage": "v2a", "pick": pick, "config": vars(args), "head_meta": head.meta,
                    "natural_dev": {"n": len(dev_nat), "auroc_head": auroc(s_nat, y_nat),
                                    "auroc_linear": auroc(lin_nat, y_nat), "linear_facts_refused": lin_refused_nat,
                                    "write": write, "consolidate_cut": head_cuts["consolidate"]},
                    "cuts": {"head": head_cuts, "linear": lin_cuts}}
    head_held = head.predict(feats([h["text"] for h in held]))
    cells = [h["cell"] for h in held]
    report["b2"] = b2(head_held, lin_held, y_held, cells, head_cuts, lin_cuts, n_boot=args.boot, seed=args.seed)
    report["held_out_auroc"] = {"head": auroc(head_held, y_held), "linear": auroc(lin_held, y_held)}
    permuted = np.random.default_rng(args.seed + 7).permutation(head_held)
    report["m3"] = b2(permuted, lin_held, y_held, cells, head_cuts, lin_cuts, n_boot=args.boot, seed=args.seed)
    report["m3_ok"] = not report["m3"]["cost_ok"]
    if args.m1_rows:
        train = read_gate_rows(args.train, limit=args.train_limit, seed=args.seed)
        dev = read_gate_rows(args.dev, limit=args.m1_rows, seed=args.seed + 1)
        y_tr = np.array([r["label"] for r in train])
        shuffled = np.random.default_rng(args.seed).permutation(y_tr)
        m1 = WorthScorer().fit(feats([r["text"] for r in train]), shuffled, l2=L2, seed=args.seed)
        a = auroc(m1.predict(feats([r["text"] for r in dev])), np.array([r["label"] for r in dev]))
        report["m1"] = {"auroc_dev": a, "n_dev": len(dev), "in_band": bool(M1_BAND[0] <= a <= M1_BAND[1])}
    report["verdict"] = {"b2_passes": report["b2"]["passes"], "m3_ok": report["m3_ok"],
                         "m1_in_band": (report.get("m1") or {}).get("in_band")}
    return report


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("k0", "k1a", "v2a"), default="k0")
    ap.add_argument("--k1a", default="docs/log/a35-k1a.json", help="v2a: K1a's artefact, which names the head's fit")
    ap.add_argument("--natural-dev", default="configs/a35-heldout.jsonl",
                    help="v2a: natural lines the cuts are chosen on (the spent v1 held-out set)")
    ap.add_argument("--m1-rows", type=int, default=10000, help="v2a: gate dev rows M1 is read on (0 skips M1)")
    ap.add_argument("--k0", default="docs/log/a35-k0.json", help="k1a: K0's artefact, which names the pick")
    ap.add_argument("--heldout", default="configs/a35-heldout.jsonl", help="k1a: B2's held-out set")
    ap.add_argument("--head", default="checkpoints/mind-worth-lm.npz", help="k1a: where the head is saved")
    ap.add_argument("--train-limit", type=int, default=40000, help="k1a: the linear gate's own 40,000 train rows")
    ap.add_argument("--dev-limit", type=int, default=10000, help="k1a: dev rows the two cuts are chosen on")
    ap.add_argument("--checkpoint", default="checkpoints/mind-reader-qwen3-call.pt")
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz")
    ap.add_argument("--train", default="data/mind/gate_train.jsonl")
    ap.add_argument("--dev", default="data/mind/gate_dev.jsonl")
    ap.add_argument("--limit", type=int, default=4000)
    ap.add_argument("--layers", type=lambda s: tuple(int(x) for x in s.split(",")), default=LAYERS)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json", default="docs/log/a35-k0.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "v2a":
        report = k2a(args)
        report["seconds"] = time.time() - START
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
        b, nd = report["b2"], report["natural_dev"]
        say(f"natural dev AUROC head {nd['auroc_head']:.3f} vs linear {nd['auroc_linear']:.3f}; write cut "
            f"{nd['write']['cut']:.3f}; B2 head {b['head_cost']:.1f} vs linear {b['linear_cost']:.1f} "
            f"[{b['head_minus_linear']['lo']:.1f}, {b['head_minus_linear']['hi']:.1f}]; facts refused "
            f"{b['facts_refused']['head']:.3f} vs {b['facts_refused']['linear']:.3f}; passes {b['passes']}; wrote {args.json}")
        return 0
    if args.mode == "k1a":
        report = k1a(args)
        report["seconds"] = time.time() - START
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
        b = report["b2"]
        say(f"B2: head cost {b['head_cost']:.1f} against linear {b['linear_cost']:.1f} (diff "
            f"{b['head_minus_linear']['value']:.1f} [{b['head_minus_linear']['lo']:.1f}, {b['head_minus_linear']['hi']:.1f}]); "
            f"facts refused {b['facts_refused']['head']:.3f} vs {b['facts_refused']['linear']:.3f}; passes {b['passes']}; "
            f"M1 {report['m1']['auroc_dev']:.3f}; M3 fails the bar {report['m3_ok']}; wrote {args.json}")
        return 0
    report = run(args)
    report["seconds"] = time.time() - START
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    v = report["verdict"]
    say(f"pick {v['pick']} cost {v['pick_cost']:.1f} against linear-4k {v['linear_cost']:.1f} "
        f"(diff {v['pick_minus_linear']['value']:.1f} [{v['pick_minus_linear']['lo']:.1f}, "
        f"{v['pick_minus_linear']['hi']:.1f}]); {'STOP' if v['stop'] else 'continue to K1'}; M1 AUROC "
        f"{v['m1_auroc_dev']:.3f}; wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
