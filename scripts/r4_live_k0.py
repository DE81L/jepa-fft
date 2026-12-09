#!/usr/bin/env python3
"""Row A14 R4, K0 of the live replay: does the rebuild reproduce the recall the label runs recorded?

    flock /tmp/jepa-heavy.lock nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python scripts/r4_live_k0.py \\
        --episodes data/mind/episodes_train.jsonl \\
        --records docs/log/a31-labels-train-hopoff-records.jsonl \\
        --keys-cache runs/r4-data/train-keys.npz --json docs/log/r4-live-k0.json

Pre-registered in `docs/plan/endgame.md` row A14 ("R4, pre-registered 2026-09-29"): the live
replay (`r1_replay.LiveReplaySource`) rebuilds each episode through ``tell_many`` and the shipped
gate and hands the reader its **first look** at k=4. K0: on ``episodes_train.jsonl`` that first
look equals the ``recalled_ids`` of `a31-labels-train-hopoff` (the hop-off label run, whose
answers are first looks unless the reader refused and looked again) on **>= 95 %** of first looks,
in order. Exit 4 below it.

**What is compared.** A record is a first look when it carries no ``p_abstain_first_look`` (no
second look replaced it); its ``recalled_ids`` must equal the replay's, in reading order. A
second-look record carries ``recalled_ids_first_look`` in newer runs (compared the same way) and
nothing in older ones (counted as not comparable, and the replay's first look is checked to be a
subset of the wider second look, reported only). The bar reads first looks alone.

**What is replayed.** `r1_replay.rebuild_live` and `r1_replay.first_looks` -- the functions the
training source calls -- over a `Mind` whose encoder is the memory's key encoder alone
(`t2_k0.KeyEncoder`: the key is what files and recalls an entry, and what the gate reads; latents
move no id, `docs/research/22-memory-reader-interface.md`, "How the numbers here were made"), the
shipped gate, ``--sleep-every`` (0: the suite's clock, the label runs'). CPU; torch only for keys
missing from ``--keys-cache``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_reader as ER  # noqa: E402  sha256_file
import r1_replay as RP  # noqa: E402  the live rebuild and first look the training source uses
import t2_k0 as T2  # noqa: E402  KeyEncoder, load_keys, NullReader, BACKBONE

EXIT_FAIL = 4
BAR = 0.95


def compute_keys(texts: list[str], *, device: str = "cpu", batch: int = 128) -> dict:
    """`t2_k0.compute_keys` on a chosen device (the laptop's GPU does 150k sentences in minutes)."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    from jepa.mind.encoder import Backbone  # noqa: PLC0415

    if device == "cpu":
        torch.set_num_threads(2)
    bb = Backbone.from_pretrained(T2.BACKBONE, device=device)
    out = {}
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            chunk = texts[s:s + batch]
            out.update(zip(chunk, bb(chunk)[2].float().cpu().numpy().astype(np.float32)))
            if (s // batch) % 50 == 0:
                print(f"  keys {min(s + batch, len(texts))}/{len(texts)}", flush=True)
    return out


def load_keys(texts: list[str], cache: str | None, *, device: str = "cpu", check: int = 16) -> tuple[dict, dict]:
    """`t2_k0.load_keys`' rule (a cache, a recomputed sample that must agree) on ``device``; the
    cache is written when it did not exist."""
    import random  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    need = sorted(set(texts))
    have, info = {}, {"cache": cache, "n_texts": len(need), "device": device}
    if cache and Path(cache).is_file():
        with np.load(cache) as z:
            got = dict(zip(z["texts"].tolist(), z["keys"]))
        have = {t: np.asarray(got[t], np.float32) for t in need if t in got}
        info["n_from_cache"] = len(have)
    missing = [t for t in need if t not in have]
    sample = random.Random(0).sample(sorted(have), min(check, len(have))) if have else []
    fresh = compute_keys(missing + sample, device=device) if (missing or sample) else {}
    if sample:
        cos = [float(fresh[t] @ have[t] / (np.linalg.norm(fresh[t]) * np.linalg.norm(have[t]))) for t in sample]
        info["cache_check"] = {"n": len(sample), "min_cos": min(cos)}
        if min(cos) < 0.999:   # fp16/bf16 on a GPU against a CPU cache
            info["cache_dropped"] = True
            fresh, missing, have = compute_keys(need, device=device), need, {}
    have.update({t: fresh[t] for t in missing})
    info["n_computed"] = len(missing)
    if cache and missing:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        names = sorted(have)
        np.savez(cache, texts=np.array(names), keys=np.stack([have[t] for t in names]))
    return have, info


def keys_mind(keys: dict, worth, *, k: int = 4, sleep_every: int | None = None):
    """A `Mind` over the memory's key encoder and the shipped gate, the suite's memory config."""
    from jepa.mind.memory import LatentMemory  # noqa: PLC0415
    from jepa.mind.system import Mind  # noqa: PLC0415

    encoder = T2.KeyEncoder(keys, str(worth.meta.get("encoder_id", T2.BACKBONE + "|cls")).split("|lm:")[0] + "|keys")
    memory = LatentMemory(encoder.d_key, config=Mind.config_for(worth), worth=worth, encoder_id=encoder.encoder_id)
    return Mind(encoder, T2.NullReader(), memory, k=k, sleep_every=sleep_every)


def texts_of(units) -> list[str]:
    """Every sentence `tell_many` encodes and every question, the key cache's contents."""
    from jepa.mind.system import split_sentences  # noqa: PLC0415

    return sorted({s for u in units for ln in u.lines for s in split_sentences(ln["text"])}
                  | {q["question"] for u in units for q in u.questions})


def compare(recorded: dict[str, dict], live: dict[str, list[int]]) -> dict:
    """First looks recorded against the replay's; see the module docstring for what counts."""
    out = Counter()
    misses = []
    for qid, rec in recorded.items():
        mine = live.get(qid)
        if mine is None:
            out["not_replayed"] += 1
            continue
        first = rec.get("recalled_ids_first_look")
        if rec.get("p_abstain_first_look") is None and first is None:
            first = rec.get("recalled_ids") or []
        elif first is None:
            out["second_look_not_comparable"] += 1
            out["second_look_superset"] += int(set(mine) <= set(rec.get("recalled_ids") or []))
            continue
        out["first_looks"] += 1
        same = [int(e) for e in first] == list(mine)
        out["first_look_equal"] += int(same)
        out["first_look_same_set"] += int(set(map(int, first)) == set(mine))
        if not same and len(misses) < 20:
            misses.append({"qid": qid, "recorded": list(map(int, first)), "live": list(mine)})
    n = out["first_looks"]
    rate = None if not n else round(out["first_look_equal"] / n, 4)
    return {"counts": dict(out), "first_look_equal_rate": rate,
            "first_look_same_set_rate": None if not n else round(out["first_look_same_set"] / n, 4),
            "bar": BAR, "passes": rate is not None and rate >= BAR, "misses": misses}


def run(args) -> tuple[dict, int]:
    from eval_mind import read_episodes  # noqa: PLC0415
    from jepa.mind.worth import WorthScorer  # noqa: PLC0415

    t0 = time.time()
    sha = ER.sha256_file(args.episodes)
    if args.expect_sha and sha != args.expect_sha:
        raise SystemExit(f"{args.episodes} is sha {sha}, not the pinned {args.expect_sha}")
    units = read_episodes(args.episodes)
    if args.limit:
        units = units[: args.limit]
    recorded = {r["id"]: r for r in RP.read_records({"hopoff": args.records})["hopoff"]
                if str(r["unit"]) in {u.uid for u in units}}
    worth = WorthScorer.load(args.worth)
    keys, key_info = load_keys(texts_of(units), args.keys_cache, device=args.device, check=args.check_cache)
    mind = keys_mind(keys, worth, k=args.k, sleep_every=args.sleep_every or None)
    live = {}
    for n, u in enumerate(units, 1):
        RP.rebuild_live(mind, u)
        for q, got in zip(u.questions, RP.first_looks(mind, [q["question"] for q in u.questions], k=args.k)):
            live[q["qid"]] = [int(r.entry_id) for r in got]
        if n % 100 == 0:
            print(f"  replayed {n}/{len(units)}", flush=True)
    cmp = compare(recorded, live)
    report = {"script": "scripts/r4_live_k0.py", "args": vars(args),
              "pre_registered": "docs/plan/endgame.md row A14, 'R4, pre-registered 2026-09-29' (K0 of the live replay)",
              "episodes": {"path": args.episodes, "sha256": sha, "n_units": len(units)},
              "records": {"path": args.records, "sha256": ER.sha256_file(args.records), "n_told_true": len(recorded)},
              "worth": {"path": args.worth, "worth_reject": worth.meta.get("worth_reject")},
              "keys": key_info, "k": args.k, "sleep_every": args.sleep_every or None, **cmp,
              "verdict": "PASS" if cmp["passes"] else "FAIL", "seconds": round(time.time() - t0, 1)}
    return report, 0 if cmp["passes"] else EXIT_FAIL


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", default="data/mind/episodes_train.jsonl")
    ap.add_argument("--expect-sha", default="fb02ffd2977ea62ee6092ed689fa070daea2a7a81732287e121b8bf901fa4ab2",
                    help="episodes_train.jsonl's pin (docs/log/a31-gate-data-manifest.json); '' to skip")
    ap.add_argument("--records", default="docs/log/a31-labels-train-hopoff-records.jsonl")
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--sleep-every", type=int, default=0, help="0: the suite's clock (one sleep after the episode)")
    ap.add_argument("--limit", type=int, default=None, help="the first N episodes only (a smoke run; K0 reads all)")
    ap.add_argument("--keys-cache", default=None, help="an .npz of texts and keys; written when absent")
    ap.add_argument("--check-cache", type=int, default=16)
    ap.add_argument("--device", default="cpu", help="where the keys are computed (cuda on the laptop)")
    ap.add_argument("--json", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    report, code = run(args)
    ER.write_json(args.json, report)
    print(f"R4 live-replay K0: {report['verdict']} (exit {code}); first looks equal "
          f"{report['first_look_equal_rate']} over {report['counts'].get('first_looks')} (bar {BAR}); "
          f"{report['counts']}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
