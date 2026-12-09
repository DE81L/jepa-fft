#!/usr/bin/env python3
"""Row A14 T2, K0: does a correction retire the true older version of the fact it corrects?

    flock /tmp/jepa-heavy.lock nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python scripts/t2_k0.py \\
        --episodes runs/attr-data/episodes_dev.jsonl --limit 150 --limit-complement --seed 0 \\
        --keys-cache /tmp/mri-devkeys.npz --json docs/log/t2-k0.json --md docs/log/t2-k0.md

Pre-registered in `docs/plan/endgame.md` row A14 ("T2, pre-registered 2026-09-29", K0): on the
dev complement, which T1 already read, so this is design and not a result. **Rule:** retire
precision >= 0.90 over cue-marked updates with recall >= 0.80; the floor is the one that
maximises recall subject to precision >= 0.90 (the highest such floor on a tie), frozen here.
If recall < 0.80 at it, K0 fails (exit 4) and K1 is not run.

**What is replayed.** Each episode's lines are told, one line per `Mind.tell_many` call, into a
fresh numpy `LatentMemory` through the real `Mind` at ``tell_unit="retire"``: the shipped gate
(`checkpoints/mind-worth.npz`, `Mind.config_for`), no clocked sleep (the suite's
``--sleep-every 0``; the buffer's own capacity sleep still runs), the keys of the encoder that
files the memory (`BAAI/bge-small-en-v1.5`, CLS, as `encoder.Backbone`). No reader: latents are
stood in by the key (`docs/research/22-memory-reader-interface.md`, "How the numbers here were
made"), which only the same-address rule reads. Keys come from ``--keys-cache`` when it holds a
text; the rest are computed, and a sample of the cache is recomputed and must agree (else the
cache is dropped).

**Ground truth** is the episode file's own metadata: an ``update`` line names the fact it
``supersedes``. A correction is the sentence `Mind` marks (the one after a run of refused or
nameless sentences of its line). A retirement is **true** when the retired entry was written by
the superseded line from a sentence that names someone (`bind.mentions`); a retirement by a
correction on any other line is false. **Precision** = true / retirements by update corrections
(pre-registered: "over cue-marked updates"); ``precision_all`` also counts retirements by
corrections on non-update lines. **Recall** = true / update corrections whose superseded line
wrote an entry still live when the correction arrived, counted in the floor-``inf`` replay (so
the denominator is the same at every floor).

**Floors and ceilings** (fields of the JSON): the **ceiling** is the share of the recall
denominator whose true target passes the subject filter at all (what any floor can reach); the
**floors** are two rules evaluated on the same candidate lists: a random same-subject candidate
(expected precision) and the nearest key with no subject filter (the mutant the filter exists
for). **Wrong retirements that touch support**: a false retirement whose entry was written by a
line that is support of a question, per question kind, and the *questions* whose support it took
over each kind's count (what a paired bar reads); ``n_wrong_in_chain`` counts the false ones that
took an earlier version of the same fact (v1 when v3 corrects v2). Episode-cluster bootstrap 95 %
intervals at the frozen floor. CPU; torch only if keys are missing from the cache (or to check it).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_reader as ER  # noqa: E402  sha256_file, write_json
from eval_mind import read_episodes  # noqa: E402  the suite's own draw
from jepa.mind.bind import mentions, subject_of  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import TELL_RETIRE, Mind, _names_subject  # noqa: E402
from jepa.mind.types import Encoded  # noqa: E402
from jepa.mind.worth import WorthScorer  # noqa: E402

EXIT_FAIL = 4
EXIT_DATA = 3
PIN_DEV = "56f93c2fe81f8d8cd5bb90e8620c0898ce3fab66e010036c8ec1360a709b2376"
BACKBONE = "BAAI/bge-small-en-v1.5"
BAR = {"precision": 0.90, "recall": 0.80}
DEFAULT_FLOORS = [-1.0, *[round(0.30 + 0.025 * i, 3) for i in range(27)], float("inf")]


# --------------------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------------------

class KeyEncoder:
    """`types.Encoder` over precomputed keys; latents are the key itself, ``[1, d]``."""

    K = 1

    def __init__(self, keys: dict[str, np.ndarray], encoder_id: str):
        self.keys = keys
        self.d_key = self.d_lat = int(next(iter(keys.values())).shape[0])
        self.encoder_id = encoder_id

    def encode(self, texts, *, as_query: bool = False):
        return [Encoded(key=self.keys[t], latents=self.keys[t][None, :].astype(np.float16)) for t in texts]


def compute_keys(texts: list[str], *, batch: int = 64) -> dict[str, np.ndarray]:
    """The memory's keys (`encoder.Backbone`'s pooled vector), on the CPU. Torch, and only here."""
    import torch

    from jepa.mind.encoder import Backbone

    torch.set_num_threads(2)
    bb = Backbone.from_pretrained(BACKBONE, device="cpu")
    out = {}
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            chunk = texts[s:s + batch]
            pooled = bb(chunk)[2].float().cpu().numpy().astype(np.float32)
            out.update(zip(chunk, pooled))
            print(f"  keys {min(s + batch, len(texts))}/{len(texts)}", flush=True)
    return out


def load_keys(texts: list[str], cache: str | None, *, check: int, seed: int) -> tuple[dict, dict]:
    need = sorted(set(texts))
    have: dict[str, np.ndarray] = {}
    info = {"cache": cache, "n_texts": len(need)}
    if cache and Path(cache).is_file():
        with np.load(cache) as z:
            got = dict(zip(z["texts"].tolist(), z["keys"]))
        have = {t: np.asarray(got[t], np.float32) for t in need if t in got}
        info["n_from_cache"] = len(have)
    missing = [t for t in need if t not in have]
    sample = random.Random(seed).sample(sorted(have), min(check, len(have))) if have else []
    fresh = compute_keys(missing + sample) if (missing or sample) else {}
    if sample:
        cos = [float(fresh[t] @ have[t] / (np.linalg.norm(fresh[t]) * np.linalg.norm(have[t]))) for t in sample]
        info["cache_check"] = {"n": len(sample), "min_cos": min(cos)}
        if min(cos) < 0.9999:
            print(f"the key cache disagrees with the backbone (min cos {min(cos):.5f}): recomputing all", flush=True)
            info["cache_dropped"] = True
            return compute_keys(need), info
    have.update({t: fresh[t] for t in missing})
    info["n_computed"] = len(missing)
    return have, info


# --------------------------------------------------------------------------------------
# The replay
# --------------------------------------------------------------------------------------

class ProbeMind(Mind):
    """`Mind` that notes, at every correction that reaches the subject rule, the candidates it
    saw -- the only way to evaluate the floor rules on exactly the lists `_retire_for` reads."""

    def _retire_for(self, key, sentence, *, exclude):
        subject = subject_of(sentence)
        cands = [(eid, sim, self._subjects.get(eid) is not None and _names_subject(self._subjects[eid], subject))
                 for eid, sim in self.memory.retire_candidates(key, exclude=(exclude,))]
        self.probe.append(cands)
        return super()._retire_for(key, sentence, exclude=exclude)


def names_someone(sentence: str) -> bool:
    got = mentions(sentence)
    return bool(got["relations"] or got["names"] or got["user"])


class NullReader:
    def answer(self, question, memories, *, max_new_tokens=24):
        return "I don't know"


def replay(unit, encoder, worth, floor: float, **mind_kw) -> list[dict]:
    """One episode at one floor: a row per correction with its ground truth. ``mind_kw`` goes to
    `Mind` (row A14 T3's ``retire_attr_theta`` and ``attr_path``, `scripts/t3_k0.py`)."""
    memory = LatentMemory(encoder.d_key, config=Mind.config_for(worth), worth=worth, encoder_id=encoder.encoder_id)
    mind = ProbeMind(encoder, NullReader(), memory, sleep_every=None, tell_unit=TELL_RETIRE, retire_floor=floor,
                     **mind_kw)
    mind.probe = []
    by_fact = {ln["fact_id"]: i for i, ln in enumerate(unit.lines) if ln["fact_id"]}
    written: list[list[tuple[int, str]]] = []          # per line: (entry id, sentence) of each write
    lines_of: dict[int, set[int]] = defaultdict(set)  # entry id -> the lines whose writes returned it
    support = defaultdict(set)                        # line index -> kinds of question it supports
    asked = defaultdict(set)                          # line index -> the questions it supports
    for q in unit.questions:
        for fid in q["support"]:
            if fid in by_fact:
                support[by_fact[fid]].add(q["kind"])
                asked[by_fact[fid]].add((q["qid"], q["kind"]))
    older = {ln["fact_id"]: ln["supersedes"] for ln in unit.lines if ln["fact_id"]}

    def chain(fact_id):
        """Every earlier version of a fact: what it supersedes, and what that superseded."""
        out, f = set(), older.get(fact_id)
        while f and f not in out:
            out.add(f)
            f = older.get(f)
        return out
    rows = []
    for i, ln in enumerate(unit.lines):
        before, probed = len(mind.retirements), len(mind.probe)
        tell = mind.tell_many([ln["text"]])[0]
        written.append([(w.entry_id, s) for w, s in zip(tell.writes, tell.sentences) if w.entry_id is not None])
        for eid, _ in written[-1]:
            lines_of[eid].add(i)
        new = mind.retirements[before:]
        cands = mind.probe[probed:]
        at = 0
        for r in new:
            row = {"unit": unit.uid, "line": i, "type": ln["type"], "why": r["why"], "retired": r["retired"],
                   "sim": r["sim"], **({"agree": r["agree"]} if "agree" in r else {})}
            # `_retire_for` ran ("low_score": row A14 T5's scorer, `scripts/t5_k0.py`)
            if r["why"] in ("retired", "below_floor", "disagree", "no_candidate", "no_subject", "low_score"):
                row["cands"] = cands[at]
                at += 1
            target_line = by_fact.get(ln["supersedes"]) if ln["type"] == "update" and ln["supersedes"] else None
            targets = set() if target_line is None else {e for e, s in written[target_line] if names_someone(s)}
            row["update"] = ln["type"] == "update"
            row["targets"] = sorted(targets)
            row["target_lines"] = [] if target_line is None else [target_line]
            row["target_live"] = any(memory.entry(e) is not None and not memory.entry(e)["retired"] for e in targets)
            if r["retired"] is not None:
                row["true"] = r["retired"] in targets
                touched = sorted({k for li in lines_of[r["retired"]] for k in support.get(li, ())})
                row["retired_supports"] = touched
                row["retired_lines"] = sorted(lines_of[r["retired"]])
                row["retired_questions"] = sorted({q for li in row["retired_lines"] for q in asked.get(li, ())})
                # An earlier version of the same fact than the one corrected (v1 when v3 corrects
                # v2): not the target, and not another fact either.
                row["in_chain"] = any(unit.lines[li]["fact_id"] in chain(ln["fact_id"]) for li in row["retired_lines"])
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------

def score(rows: list[dict], denom_keys: set, n_questions: dict[str, int]) -> dict:
    upd = [r for r in rows if r["update"]]
    ret_upd = [r for r in upd if r["retired"] is not None]
    ret_all = [r for r in rows if r["retired"] is not None]
    tp = sum(r["true"] for r in ret_upd)
    hit = sum(1 for r in ret_upd if r["true"] and (r["unit"], r["line"]) in denom_keys)
    wrong = [r for r in ret_all if not r["true"]]
    touch = Counter(k for r in wrong for k in r["retired_supports"])
    # Questions (not lines) whose support a wrong retirement took, per kind, over the kind's count:
    # the share of a row's questions put at risk, which is what its paired bar reads.
    lost = {q for r in wrong for q in map(tuple, r["retired_questions"])}
    lost_by = Counter(kind for _, kind in lost)
    return {"n_corrections": len(rows), "n_update_corrections": len(upd), "n_retired": len(ret_all),
            "n_retired_update": len(ret_upd), "n_true": tp,
            "precision": None if not ret_upd else round(tp / len(ret_upd), 4),
            "precision_all": None if not ret_all else round(tp / len(ret_all), 4),
            "recall": None if not denom_keys else round(hit / len(denom_keys), 4),
            "n_wrong": len(wrong), "n_wrong_in_chain": sum(1 for r in wrong if r["in_chain"]),
            "n_wrong_touching_support": sum(1 for r in wrong if r["retired_supports"]),
            "wrong_touching_support_by_kind": dict(sorted(touch.items())),
            "questions_losing_support": {k: {"n": lost_by.get(k, 0), "of": n,
                                             "share": round(lost_by.get(k, 0) / n, 4) if n else None}
                                         for k, n in sorted(n_questions.items())},
            "n_true_touching_support": sum(1 for r in ret_all if r["true"] and r["retired_supports"])}


def choose(curve: list[dict]) -> dict | None:
    ok = [c for c in curve if c["precision"] is not None and c["precision"] >= BAR["precision"]
          and c["floor"] != float("inf")]
    if not ok:
        return None
    best = max(c["recall"] for c in ok)
    return max((c for c in ok if c["recall"] == best), key=lambda c: c["floor"])


def boot(rows: list[dict], denom_keys: set, *, n: int, seed: int) -> dict:
    units = sorted({r["unit"] for r in rows} | {u for u, _ in denom_keys})
    by = defaultdict(list)
    for r in rows:
        by[r["unit"]].append(r)
    den = Counter(u for u, _ in denom_keys)
    rng = np.random.default_rng(seed)
    prec, rec = [], []
    for _ in range(n):
        pick = rng.integers(0, len(units), len(units))
        tp = ret = hit = d = 0
        for j in pick:
            u = units[j]
            for r in by[u]:
                if r["update"] and r["retired"] is not None:
                    ret += 1
                    tp += r["true"]
                    hit += r["true"] and (u, r["line"]) in denom_keys
            d += den[u]
        if ret:
            prec.append(tp / ret)
        if d:
            rec.append(hit / d)
    ci = lambda xs: [round(float(np.quantile(xs, 0.025)), 4), round(float(np.quantile(xs, 0.975)), 4)]  # noqa: E731
    return {"precision_ci95": ci(prec), "recall_ci95": ci(rec), "n_boot": n}


def floors_of_rules(rows_inf: list[dict], denom_keys: set) -> dict:
    """The floor rules, on the candidate lists the floor-``inf`` replay saw (nothing retired
    there, so every list is the unperturbed one)."""
    rand_p, near_true, near_n, reach = [], 0, 0, 0
    for r in rows_inf:
        if not r["update"] or "cands" not in r:
            continue
        cands, targets = r["cands"], set(r["targets"])
        same = [c for c in cands if c[2]]
        if same:
            rand_p.append(sum(c[0] in targets for c in same) / len(same))
        if cands:
            near_n += 1
            near_true += cands[0][0] in targets
        if (r["unit"], r["line"]) in denom_keys and any(c[0] in targets for c in same):
            reach += 1
    return {"random_same_subject_precision": None if not rand_p else round(float(np.mean(rand_p)), 4),
            "nearest_key_no_subject_precision": None if not near_n else round(near_true / near_n, 4),
            "ceiling_recall_subject_reachable": None if not denom_keys else round(reach / len(denom_keys), 4)}


def sim_hist(rows_inf: list[dict]) -> dict:
    """The nearest same-subject cosine at each update correction, split by whether that
    candidate is the true target: where a floor can separate them."""
    out = {"true": [], "false": []}
    for r in rows_inf:
        if r["update"] and r.get("cands"):
            same = [c for c in r["cands"] if c[2]]
            if same:
                out["true" if same[0][0] in set(r["targets"]) else "false"].append(round(same[0][1], 4))
    return {k: {"n": len(v), "quantiles": None if not v else
                [round(float(np.quantile(v, q)), 4) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)]}
            for k, v in out.items()}


def _jsonable(obj):
    """Infinite floors as the string ``"inf"``: strict JSON has no Infinity."""
    if isinstance(obj, float) and not np.isfinite(obj):
        return "inf" if obj > 0 else "-inf"
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def render(rep: dict) -> str:
    fz = rep["frozen"]
    lines = ["# Row A14 T2, K0: does a correction retire the true older version?", "",
             f"Episodes: `{rep['episodes']['path']}` sha `{rep['episodes']['sha256'][:8]}`, {rep['episodes']['n_units']} "
             f"(the dev complement), {rep['n_corrections']} corrections, {rep['denominator']} update corrections with a "
             "live older version (the recall denominator).", "",
             f"**Verdict: {rep['verdict']}**. Frozen floor **{fz['floor'] if fz else None}**.", "",
             "| floor | retired (update) | true | precision | precision (all) | recall | wrong (earlier in chain) | "
             "questions losing support: single / update / twohop |",
             "|---|---|---|---|---|---|---|---|"]
    for c in rep["curve"]:
        q = c["questions_losing_support"]
        lost = " / ".join(f"{q[k]['n']}/{q[k]['of']}" if k in q else "—" for k in ("single", "update", "twohop"))
        lines.append(f"| {c['floor']} | {c['n_retired_update']} | {c['n_true']} | {c['precision']} | "
                     f"{c['precision_all']} | {c['recall']} | {c['n_wrong']} ({c['n_wrong_in_chain']}) | {lost} |")
    lines += ["", f"Ceiling and floors: `{json.dumps(rep['ceiling_and_floors'])}`",
              f"At the frozen floor: `{json.dumps(rep.get('frozen_ci'))}`",
              f"Nearest same-subject cosine, true vs false: `{json.dumps(rep['nearest_same_subject_sim'])}`",
              f"Why corrections retired nothing (floor inf): `{json.dumps(rep['why_inf'])}`", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--episodes", default="runs/attr-data/episodes_dev.jsonl")
    ap.add_argument("--expect-sha", default=PIN_DEV)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--limit-complement", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz")
    ap.add_argument("--keys-cache", default=None, help="an .npz of texts and keys; missing texts are computed")
    ap.add_argument("--check-cache", type=int, default=16, help="cached keys recomputed to validate the cache")
    ap.add_argument("--floors", default=",".join(str(f) for f in DEFAULT_FLOORS))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    sha = ER.sha256_file(args.episodes)
    if args.expect_sha and sha != args.expect_sha:
        print(f"{args.episodes} is sha {sha}, not the pinned {args.expect_sha}", file=sys.stderr)
        return EXIT_DATA
    units = read_episodes(args.episodes, limit=args.limit, seed=args.seed, complement=args.limit_complement)
    from jepa.mind.system import split_sentences

    texts = [s for u in units for ln in u.lines for s in split_sentences(ln["text"])]
    worth = WorthScorer.load(args.worth)
    keys, key_info = load_keys(texts, args.keys_cache, check=args.check_cache, seed=args.seed)
    encoder = KeyEncoder(keys, str(worth.meta.get("encoder_id", BACKBONE + "|cls")).split("|lm:")[0] + "|k0-keys")
    floors = sorted(float(f) for f in args.floors.split(","))
    if float("inf") not in floors:
        floors.append(float("inf"))
    by_floor = {}
    for f in floors:
        by_floor[f] = [row for u in units for row in replay(u, encoder, worth, f)]
        print(f"floor {f}: {sum(r['retired'] is not None for r in by_floor[f])} retired", flush=True)
    rows_inf = by_floor[float("inf")]
    denom = {(r["unit"], r["line"]) for r in rows_inf if r["update"] and r["target_live"]}
    n_questions = dict(Counter(q["kind"] for u in units for q in u.questions))
    curve = [{"floor": f, **score(by_floor[f], denom, n_questions)} for f in floors]
    frozen = choose(curve)
    text_of = {u.uid: [ln["text"] for ln in u.lines] for u in units}
    passes = frozen is not None and frozen["recall"] is not None and frozen["recall"] >= BAR["recall"]
    rep = {"row": "A14 T2 K0", "bar": BAR,
           "rule": "the floor maximising recall subject to precision >= 0.90 (highest on a tie); K0 passes if its "
                   "recall >= 0.80",
           "episodes": {"path": args.episodes, "sha256": sha, "n_units": len(units), "limit": args.limit,
                        "complement": bool(args.limit_complement), "seed": args.seed},
           "worth": {"path": args.worth, "worth_reject": worth.meta.get("worth_reject")},
           "keys": key_info, "n_corrections": len(rows_inf), "denominator": len(denom),
           "why_inf": dict(Counter(r["why"] for r in rows_inf)),
           "by_line_type_inf": dict(Counter(r["type"] for r in rows_inf)),
           "curve": curve, "frozen": frozen,
           "frozen_ci": None if frozen is None else boot(by_floor[frozen["floor"]], denom, n=args.boot, seed=args.seed),
           "ceiling_and_floors": floors_of_rules(rows_inf, denom),
           "nearest_same_subject_sim": sim_hist(rows_inf),
           "verdict": "PASS" if passes else "FAIL",
           "wrong_retirements": [] if frozen is None else
           [{**{k: r[k] for k in ("unit", "line", "type", "sim", "retired_supports", "in_chain", "retired_questions")},
             "said": text_of[r["unit"]][r["line"]],
             "retired_text": [text_of[r["unit"]][li] for li in r["retired_lines"]],
             "true_target_text": [text_of[r["unit"]][li] for li in r["target_lines"]]}
            for r in by_floor[frozen["floor"]] if r["retired"] is not None and not r["true"]],
           "seconds": round(time.time() - t0, 1)}
    rep = _jsonable(rep)
    ER.write_json(args.json, rep)
    if args.md:
        Path(args.md).write_text(render(rep), encoding="utf-8")
    print(render(rep), flush=True)
    return 0 if passes else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
