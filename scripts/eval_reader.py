#!/usr/bin/env python3
"""Reader-only evaluation: can the reader answer from a fact's latents, with no memory between?

    .venv/bin/python scripts/eval_reader.py --ckpt checkpoints/mind-reader-pilot.pt \\
        --data data/mind/dev.jsonl --json docs/log/mind-reader-pilot-eval.json \\
        --md docs/log/mind-reader-pilot-eval.md --compare-to docs/log/mind-reader-text-eval.json

Each task brings its own facts (support and distractors, in their given order), so nothing here
depends on retrieval, the gate or sleep: this is the reader's number, and the system's number
(`scripts/eval_mind.py`) can only be lower. It is also acceptance row **A7**
(`docs/plan/endgame.md`): reconstruct held-out sentences from their latents.

Every number is written beside what bounds it, as fields of the same JSON, because a readout
number without them has been wrong in this repo before (`docs/log/decoder-probe-result.md`):

    floor_shuffled   every question reads **another** question's facts. A reader that still
                     answers is answering from the question or from its own weights.
    floor_none       no memory at all, the same checkpoint. Trained with fact dropout, the
                     right behaviour here is to say it does not know.
    ceiling_text     the ceiling twin: the same LM and LoRA recipe trained and evaluated with
                     the raw sentences as prompt text. Evaluate that checkpoint with this same
                     script and pass its JSON as ``--compare-to``; a ``none``-form report passed
                     the same way lands as ``floor_closed_book``.

The checkpoint says which ``encoder_form`` wrote its latents (a compressor over the frozen
backbone, or the reader's own LM under a second adapter) and which ``memory_injection`` reads
them (soft input tokens, projected key/value entries at every layer, both, or the encoder's own
stored key/value states in the ``gist`` mode); it is loaded accordingly
and both are named in the report. ``--encoder-form``, ``--enc-lora-r`` and ``--memory-injection``
only *assert* what was expected, so a run pointed at the wrong file stops instead of quietly
reporting the other one. The floors are unaffected by the injection: ``floor_shuffled`` swaps
``Example.entries``, which is what both injections read.

Per source x kind: exact match and token F1 under SQuAD normalisation, abstention precision
and recall, the stale-answer rate on ``update`` tasks (the prediction is a value the fact used
to have), each with a 95% bootstrap interval over questions.

``--hop`` adds acceptance row **A12**'s reader-only section (`evaluate_hop`): on every two-hop
task the reader is handed the bridge fact and the distractors, emits a query *vector* from the
hidden state at its ``<query>`` position, and that vector's recall of the answer fact's key is
reported against two floors in the same object -- the question's own key, which is what a
single recall is addressed with today, and a random unit vector. The three-arm reading step
beside it says what the retrieval is worth in F1: the bridge alone, the bridge plus the hop's
top-1, and the bridge plus the true answer fact as the ceiling. It needs a checkpoint trained
with ``train_reader.py --hop-weight``.

``--hop-at`` reads the same head at other positions (row **A31**'s pre-pilot): ``query`` is the
trained layout, the ``<query>`` token right after the question; ``answer`` puts it after the
answer cue and ``answer+1`` after the cue and the first token of the gold answer, teacher-forced
-- where a think step fired during the answer would read the head untrained. A comma-separated
list scores every position in one process against the same items, keys, floors and reading
arms; the ``hop`` section's top level is the first position listed (``query`` by default, so a
report written before the flag reads the same), ``hop_at`` names it, and ``positions`` holds one
block per position with the same fields, so the three are one table.

Scoring is ``jepa.mind.data``'s (SQuAD normalisation, abstention scored as a class). A local copy
of the same rules is the fallback where that module cannot be imported, and the report's
``scoring`` field says which one produced the numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import string
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.cliutil import csv_list, flatten  # noqa: E402

IDK = "I don't know"
KINDS = ("single", "update", "twohop", "idk")
MODES = ("true", "shuffled", "none")
# A31's pre-pilot: where the <query> token sits, as `Example.hop_after` (`jepa.mind.reader`).
HOP_AT = {"query": None, "answer": 0, "answer+1": 1}


# --------------------------------------------------------------------------------------
# Tasks: the minimal reader of `jepa.mind.data`'s schema (docs/plan/endgame.md)
# --------------------------------------------------------------------------------------

def read_tasks(path, *, sources=None, kinds=None, split=None, limit=None, seed=0) -> list[dict]:
    """Tasks from a JSONL file, validated, filtered, and **sampled rather than truncated**: a
    task file may be grouped by source, and the first N lines of a grouped file are one source
    (the LongMemEval lesson, `src/jepa/benchmarks/longmemeval.py`)."""
    tasks = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            missing = [k for k in ("id", "source", "kind", "facts", "question", "answers") if k not in t]
            if missing:
                raise ValueError(f"{path}:{n} has no {missing}")
            if t["kind"] not in KINDS:
                raise ValueError(f"{path}:{n} kind {t['kind']!r} is not one of {KINDS}")
            t.setdefault("support", [])
            t.setdefault("meta", {})
            if t["kind"] == "idk":
                t["answers"] = [IDK]
            if not t["answers"]:
                raise ValueError(f"{path}:{n} has no answers")
            if any(not 0 <= i < len(t["facts"]) for i in t["support"]):
                raise ValueError(f"{path}:{n} support {t['support']} indexes outside its {len(t['facts'])} facts")
            if sources and t["source"] not in sources:
                continue
            if kinds and t["kind"] not in kinds:
                continue
            if split and t.get("split") not in (None, split):
                continue
            tasks.append(t)
    if limit is not None and len(tasks) > limit:
        random.Random(seed).shuffle(tasks)
        tasks = tasks[:limit]
    return tasks


def clip_facts(facts: list[str], support: list[int], max_entries: int) -> list[str]:
    """At most ``max_entries`` facts, order kept, support kept: the earliest distractors go
    first, which is also what a bounded recall ordered by recency would drop."""
    if len(facts) <= max_entries:
        return list(facts)
    sup = sorted(set(support))
    keep = set(sup[-max_entries:])
    for i in range(len(facts) - 1, -1, -1):
        if len(keep) >= max_entries:
            break
        keep.add(i)
    return [f for i, f in enumerate(facts) if i in keep]


# --------------------------------------------------------------------------------------
# Scoring: `jepa.mind.data`'s, the one implementation every evaluator shares. The functions
# below it are a LOCAL COPY with the same rules, kept only so this script still runs where
# that module is missing or mid-edit -- delete them once WP-C's module is committed.
# --------------------------------------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation) | set("\u2018\u2019\u201c\u201d\u2013\u2014\u2026")


def _local_normalize_answer(s: str) -> str:
    """SQuAD's normalisation: lower case, punctuation deleted, articles dropped, single spaces."""
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def _local_is_abstention(pred: str) -> bool:
    """Said, not implied: an empty prediction is not an abstention."""
    return _local_normalize_answer(pred).startswith(("i dont know", "i do not know"))


def _local_pair_f1(pred: str, gold: str) -> float:
    p, g = _local_normalize_answer(pred).split(), _local_normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def _local_score(pred: str, golds, pair) -> float:
    """Abstention is a class, not a string: right when the gold abstains, wrong when it does
    not, and never a source of partial credit through the words "I" and "know"."""
    if any(_local_is_abstention(g) for g in golds):
        return float(_local_is_abstention(pred))
    if _local_is_abstention(pred):
        return 0.0
    return max(pair(pred, g) for g in golds)


def _local_exact_match(pred: str, golds) -> float:
    return _local_score(pred, golds, lambda p, g: float(_local_normalize_answer(p) == _local_normalize_answer(g)))


def _local_token_f1(pred: str, golds) -> float:
    return _local_score(pred, golds, _local_pair_f1)


try:
    from jepa.mind.data import exact_match, is_abstention, normalize_answer, token_f1  # noqa: E402

    SCORING = "jepa.mind.data"
except Exception:  # noqa: BLE001  absent, or another work package is halfway through editing it
    normalize_answer, exact_match, token_f1, is_abstention = (_local_normalize_answer, _local_exact_match,
                                                              _local_token_f1, _local_is_abstention)
    SCORING = "local copy in scripts/eval_reader.py (replace with jepa.mind.data)"


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------

def bootstrap_ratio(num: np.ndarray, den: np.ndarray, *, n_boot: int = 1000, seed: int = 0) -> dict:
    """``sum(num) / sum(den)`` over questions, with the 2.5 / 97.5 percentiles over ``n_boot``
    resamples **of the questions**. A mean is the case ``den = 1``; a precision or a rate over
    a sub-population is the case where ``den`` selects it, and then the denominator is
    resampled too, which is what makes the interval honest for a small cell. ``n`` is the
    denominator's count, the number of questions the value is actually over. A resample with an
    empty denominator has no value and is left out; ``n_defined`` says how many had one."""
    n = len(num)
    total = float(den.sum()) if n else 0.0
    if total <= 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    draws = []
    chunk = max(1, min(n_boot, 2_000_000 // n))
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - s), n))
        d, m = den[idx].sum(1), num[idx].sum(1)
        ok = d > 0
        draws.append(m[ok] / d[ok])
    draws = np.concatenate(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) else (float("nan"), float("nan"))
    return {"value": float(num.sum() / total), "lo": float(lo), "hi": float(hi), "n": int(round(total)),
            "n_defined": int(len(draws))}


def summarise(records: list[dict], *, n_boot: int = 1000, seed: int = 0) -> dict:
    """One cell: EM and F1 over its questions, the abstention statistics, and the stale rate
    over its ``update`` questions."""
    n = len(records)
    em = np.array([r["em"] for r in records], dtype=float)
    f1 = np.array([r["f1"] for r in records], dtype=float)
    abst = np.array([r["abstained"] for r in records], dtype=float)
    gold_idk = np.array([r["kind"] == "idk" for r in records], dtype=float)
    upd = np.array([r["kind"] == "update" for r in records], dtype=float)
    stale = np.array([r["stale"] for r in records], dtype=float)
    ones = np.ones(n)
    kw = {"n_boot": n_boot, "seed": seed}
    return {
        "n": n,
        "em": bootstrap_ratio(em, ones, **kw),
        "f1": bootstrap_ratio(f1, ones, **kw),
        "f1_answerable": bootstrap_ratio(f1 * (1 - gold_idk), 1 - gold_idk, **kw),
        "abstain_rate": bootstrap_ratio(abst, ones, **kw),
        # of the times it said it did not know, how often that was the right thing to say
        "abstain_precision": bootstrap_ratio(abst * gold_idk, abst, **kw),
        # of the questions about things never told, how often it said so (A3's first number)
        "abstain_recall": bootstrap_ratio(abst * gold_idk, gold_idk, **kw),
        # of the answerable questions, how often it committed to an answer (A3's second)
        "answer_rate_answerable": bootstrap_ratio((1 - abst) * (1 - gold_idk), 1 - gold_idk, **kw),
        "stale_rate": bootstrap_ratio(stale * upd, upd, **kw),
    }


def breakdown(records: list[dict], *, n_boot: int = 1000, seed: int = 0) -> dict:
    out = {"overall": summarise(records, n_boot=n_boot, seed=seed), "by_source": {}, "by_source_kind": {}}
    for src in sorted({r["source"] for r in records}):
        rows = [r for r in records if r["source"] == src]
        out["by_source"][src] = summarise(rows, n_boot=n_boot, seed=seed)
        for kind in KINDS:
            cell = [r for r in rows if r["kind"] == kind]
            if cell:
                out["by_source_kind"][f"{src}/{kind}"] = summarise(cell, n_boot=n_boot, seed=seed)
    return out


# --------------------------------------------------------------------------------------
# The three modes
# --------------------------------------------------------------------------------------

def donors(tasks: list[dict], seed: int = 0) -> list[int]:
    """For each task, the index of another task whose facts it will be handed in the shuffled
    floor. A derangement over a seeded order, skipping any donor that would hand over the
    recipient's own support sentences or a sentence containing its answer: neighbours in a
    SQuAD article share both, and a floor that contains the answer is not a floor."""
    n = len(tasks)
    if n < 2:
        return list(range(n))
    norm = normalize_answer
    order = list(range(n))
    random.Random(seed).shuffle(order)
    where = {t: k for k, t in enumerate(order)}
    blobs = [norm(" ".join(t["facts"])) for t in tasks]
    out = []
    for i, t in enumerate(tasks):
        own = {t["facts"][j] for j in t["support"]}
        golds = [g for g in (norm(a) for a in t["answers"]) if g and t["kind"] != "idk"]
        pick = None
        for step in range(n // 2, n // 2 + min(n - 1, 50)):
            j = order[(where[i] + step) % n]
            if j == i:
                continue
            if pick is None:
                pick = j
            if own & set(tasks[j]["facts"]) or any(g in blobs[j] for g in golds):
                continue
            pick = j
            break
        out.append(pick if pick is not None else order[(where[i] + 1) % n])
    return out


def entries_for(tasks: list[dict], mode: str, max_entries: int, seed: int = 0) -> list[list[str]]:
    if mode == "true":
        return [clip_facts(t["facts"], t["support"], max_entries) for t in tasks]
    if mode == "none":
        return [[] for _ in tasks]
    if mode == "shuffled":
        d = donors(tasks, seed)
        return [clip_facts(tasks[j]["facts"], tasks[j]["support"], max_entries) for j in d]
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def evaluate_qa(model, tasks: list[dict], *, mode: str = "true", batch: int = 32, max_new_tokens: int = 24,
                seed: int = 0, log=None) -> list[dict]:
    """One record per question: the prediction and how it scored."""
    from jepa.mind.reader import Example

    em_fn, f1_fn = exact_match, token_f1
    entries = entries_for(tasks, mode, model.cfg.max_entries, seed)
    order = sorted(range(len(tasks)), key=lambda i: (sum(len(f) for f in entries[i]), i))
    preds = [""] * len(tasks)
    t0 = time.time()
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        out = model.generate([Example("qa", entries[i], tasks[i]["question"]) for i in idx], max_new_tokens)
        for i, p in zip(idx, out):
            preds[i] = p
        if log and (s // batch) % 10 == 0:
            log(f"  [{min(s + batch, len(order))}/{len(order)} {mode}] {time.time() - t0:.0f}s")
    records = []
    for t, p in zip(tasks, preds):
        stale = [a for a in t.get("meta", {}).get("stale_answers", []) if a]
        records.append({"id": t["id"], "source": t["source"], "kind": t["kind"], "pred": p,
                        "em": em_fn(p, t["answers"]), "f1": f1_fn(p, t["answers"]),
                        "abstained": float(is_abstention(p)),
                        "stale": float(bool(stale) and em_fn(p, stale) == 1.0)})
    return records


def ae_sentences(tasks: list[dict], n: int, seed: int = 0, fits=None) -> tuple[list[str], int]:
    """``(sentences, n_too_long)``: up to ``n`` of the tasks' fact sentences, sampled.

    ``fits`` rejects the sentences the reader's **target window** cannot hold. A sentence
    longer than ``max_ae_tokens`` has its target truncated by `reader.assemble`, so it can
    never be reconstructed exactly and its token accuracy is over a prefix of it; A7 asks
    about sentences the reader is trained to repeat (`train_reader.ae_ok` filters the same
    way), so an over-long one is dropped and **counted in the report** rather than scored.
    """
    pool = sorted({f.strip() for t in tasks for f in t["facts"] if f.strip()})
    random.Random(seed).shuffle(pool)
    if fits is None:
        return pool[:n], 0
    kept = [s for s in pool if fits(s)]
    return kept[:n], len(pool) - len(kept)


def evaluate_ae(model, sentences: list[str], *, mode: str = "true", batch: int = 32, max_new_tokens: int = 64,
                generate: bool = True) -> list[dict]:
    """Autoencoding, A7: the teacher-forced token accuracy the row is written in, and what a
    free-running decode gives (exact sentence match, and token F1 so a near miss is visible).
    ``shuffled`` reads the next sentence's latents and is scored against its own sentence."""
    import torch
    from jepa.mind.reader import Example

    f1_fn = token_f1
    n = len(sentences)
    source = sentences if mode == "true" else [sentences[(i + max(1, n // 2)) % n] for i in range(n)]
    order = sorted(range(n), key=lambda i: (len(sentences[i]), i))
    rows = [None] * n
    was_training = model.training
    model.eval()
    try:
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            with torch.no_grad():
                out = model([Example("ae", [source[i]], target=sentences[i]) for i in idx])
            gen = model.generate([Example("ae", [source[i]]) for i in idx], max_new_tokens) if generate else [None] * len(idx)
            for k, i in enumerate(idx):
                rows[i] = {"token_acc": float(out["per_example_acc"][k]), "nll": float(out["per_example_nll"][k]),
                           "exact": None if gen[k] is None else float(gen[k].strip() == sentences[i].strip()),
                           "gen_f1": None if gen[k] is None else f1_fn(gen[k], [sentences[i]]),
                           "pred": gen[k], "sentence": sentences[i]}
    finally:
        model.train(was_training)
    return rows


def summarise_ae(rows: list[dict], *, n_boot: int = 1000, seed: int = 0) -> dict:
    n = len(rows)
    out = {"n": n}
    for key in ("token_acc", "nll", "exact", "gen_f1"):
        vals = [r[key] for r in rows]
        if n and all(v is not None for v in vals):
            arr = np.array(vals, dtype=float)
            out[key] = bootstrap_ratio(arr, np.ones(n), n_boot=n_boot, seed=seed)
    return out


# --------------------------------------------------------------------------------------
# A12: the latent hop. The reader emits a query vector; does it find what it is missing?
# --------------------------------------------------------------------------------------

def hop_items(tasks: list[dict], max_entries: int) -> list[dict]:
    """One hop item per two-hop task: the state a first recall that found the bridge leaves,
    and the fact a second recall has to find.

    ``support`` on a ``twohop`` task is ``[bridge, answer]``, bridge first (`jepa.mind.data`).
    So the entries are every fact **but** the answer — the bridge and the task's distractors, in
    their given order — and the target is the answer fact. One slot of the reader's window is
    kept free, so the ``hop`` arm and its gold twin below hand over the same number of entries
    and differ only in whether the retrieval was right.
    """
    out = []
    for t in tasks:
        support = list(t.get("support", []))
        if t["kind"] != "twohop" or len(support) < 2 or support[0] == support[1]:
            continue
        facts, bridge_i, answer_i = t["facts"], support[0], support[1]
        left_idx = [i for i in range(len(facts)) if i != answer_i]
        entries = clip_facts([facts[i] for i in left_idx], [left_idx.index(bridge_i)], max(1, max_entries - 1))
        if facts[bridge_i] not in entries:
            continue
        out.append({"id": t["id"], "source": t["source"], "question": t["question"], "answers": list(t["answers"]),
                    "facts": list(facts), "entries": entries, "target": facts[answer_i], "bridge": facts[bridge_i]})
    return out


def _hop_ranks(rank: np.ndarray, *, n_boot: int = 1000, seed: int = 0) -> dict:
    ones = np.ones(len(rank))
    kw = {"n_boot": n_boot, "seed": seed}
    return {"n": int(len(rank)),
            "recall_at_1": bootstrap_ratio((rank == 0).astype(float), ones, **kw),
            "recall_at_3": bootstrap_ratio((rank < 3).astype(float), ones, **kw),
            "mean_rank": bootstrap_ratio(rank.astype(float), ones, **kw)}


def _hop_read(em: np.ndarray, f1: np.ndarray, *, n_boot: int = 1000, seed: int = 0) -> dict:
    ones = np.ones(len(f1))
    kw = {"n_boot": n_boot, "seed": seed}
    return {"n": int(len(f1)), "em": bootstrap_ratio(em, ones, **kw), "f1": bootstrap_ratio(f1, ones, **kw)}


def _generate_for(model, examples: list, batch: int, max_new_tokens: int) -> list[str]:
    """Greedy answers in the caller's order, batched by prompt size the way `evaluate_qa` is."""
    order = sorted(range(len(examples)), key=lambda i: (sum(len(str(e)) for e in examples[i].entries), i))
    out = [""] * len(examples)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        for i, p in zip(idx, model.generate([examples[i] for i in idx], max_new_tokens)):
            out[i] = p
    return out


def evaluate_hop(model, tasks: list[dict], *, pool_n: int = 200, read_n: int = 400, batch: int = 32,
                 max_new_tokens: int = 24, n_boot: int = 1000, seed: int = 0, hop_at: tuple = ("query",),
                 log=None) -> dict | None:
    """Acceptance row **A12**, the reader's half, with both of its floors.

    Retrieval: for every two-hop task the reader is handed the bridge and the distractors, emits
    a query vector from the hidden state at its ``<query>`` position, and that vector is scored
    against the keys of the task's own facts plus ``pool_n`` other dev facts. The answer fact's
    rank among them gives ``recall_at_1`` and ``recall_at_3``, against two floors in the same
    object: **the question's own key**, which is what a single recall is keyed by today and the
    thing A12 asks the emitted query to beat, and **a random unit vector**, which is chance.

    Reading: the same items answered three ways, so what the retrieval is worth is visible as
    F1 — with the bridge alone, with the bridge plus whatever the hop retrieved, and with the
    bridge plus the true answer fact, which is the ceiling the second arm can reach. The three
    hand the reader the same number of entries.

    ``hop_at`` (row A31's pre-pilot) reads the same head at more than one position -- ``query``,
    ``answer``, ``answer+1``, as `HOP_AT` maps them onto `Example.hop_after` -- in one call. The
    items, the candidate keys, both floors and the bridge-only and gold reading arms are shared;
    what differs per position is the emitted query, its ranks and the hop reading arm built on
    its top-1. The top level of the report is the first position listed and ``positions`` holds
    every block, so a default call is today's report with two keys added.

    Reader-only throughout: no memory, no gate, no sleep. A12 is scored end to end in
    `scripts/eval_mind.py`; this says whether the mechanism itself works.
    """
    import torch

    from jepa.mind.reader import Example

    if getattr(model, "query_head", None) is None:
        raise ValueError("this checkpoint has no query head; train one with "
                         "scripts/train_reader.py --hop-weight 1.0 (acceptance row A12)")
    positions = list(dict.fromkeys(hop_at))
    if not positions or any(p not in HOP_AT for p in positions):
        raise ValueError(f"hop_at names positions among {', '.join(HOP_AT)}; got {list(hop_at)!r}")
    items = hop_items(tasks, model.cfg.max_entries)
    if len(items) < 2:
        return None
    texts = list(dict.fromkeys(f for t in tasks for f in t["facts"]))
    col = {t: i for i, t in enumerate(texts)}
    n_texts = len(texts)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            keys = model.fact_keys(texts).float().cpu().numpy()
            order = sorted(range(len(items)), key=lambda i: (len(items[i]["entries"]), i))
            emitted = {pos: np.zeros((len(items), keys.shape[1]), dtype=np.float32) for pos in positions}
            for pos in positions:
                # The gold answer rides on the example for the positions behind the cue, which
                # take their tokens from it; at `query` it is never read (`Example.hop_after`),
                # so that arm is the sequence the head was trained at.
                for s in range(0, len(order), batch):
                    idx = order[s:s + batch]
                    q = model.query_vectors([Example("hop", items[i]["entries"], items[i]["question"],
                                                     items[i]["answers"][0], hop_after=HOP_AT[pos]) for i in idx])
                    emitted[pos][idx] = q.float().cpu().numpy()
                    if log and (s // batch) % 10 == 0:
                        log(f"  [{min(s + batch, len(order))}/{len(order)} hop queries at {pos}]")
            # The floor A12 names: the question's own key, which is exactly what the single
            # recall the system does today is addressed with.
            prefix = model.cfg.query_prefix
            qkey = model.fact_keys([prefix + it["question"] for it in items]).float().cpu().numpy()
        rng = np.random.default_rng(seed)
        rand = rng.normal(size=(len(items), keys.shape[1])).astype(np.float32)
        rand /= np.linalg.norm(rand, axis=1, keepdims=True).clip(min=1e-9)
        # Neither floor depends on where the head is read: scored once, carried by every block.
        floor_scores = {"floor_question_key": qkey @ keys.T, "floor_random": rand @ keys.T}
        head_scores = {pos: emitted[pos] @ keys.T for pos in positions}

        pool_rng = np.random.default_rng(seed + 1)
        floor_ranks = {k: np.zeros(len(items), dtype=np.int64) for k in floor_scores}
        head_ranks = {pos: np.zeros(len(items), dtype=np.int64) for pos in positions}
        top1 = {pos: [] for pos in positions}
        n_cand = []
        for n, it in enumerate(items):
            own = list(dict.fromkeys(col[t] for t in it["facts"]))
            seen = set(own)
            extra: list[int] = []
            if n_texts > len(seen) and pool_n > 0:
                draw = pool_rng.choice(n_texts, size=min(n_texts, pool_n + len(seen)), replace=False)
                extra = [int(x) for x in draw if x not in seen][:pool_n]
            cand = np.array(own + extra, dtype=np.int64)
            n_cand.append(len(cand))
            at = int(np.nonzero(cand == col[it["target"]])[0][0])
            for key, S in floor_scores.items():
                row = S[n, cand]
                floor_ranks[key][n] = int((row > row[at]).sum())
            for pos, S in head_scores.items():
                row = S[n, cand]
                head_ranks[pos][n] = int((row > row[at]).sum())
                top1[pos].append(int(cand[int(np.argmax(row))]))

        # ``read_n=0`` is retrieval only: the generation passes are most of this function's
        # cost, and a training loop scoring the head between steps wants none of them.
        read_idx: list[int] = []
        if read_n:
            read_idx = list(range(len(items)))
            if len(read_idx) > read_n:
                shuffled = list(read_idx)
                random.Random(seed).shuffle(shuffled)
                read_idx = sorted(shuffled[:read_n])

        def read_arm(name: str, tail_of) -> list[str]:
            examples = [Example("qa", list(items[i]["entries"]) + tail_of(i), items[i]["question"]) for i in read_idx]
            preds = _generate_for(model, examples, batch, max_new_tokens)
            if log:
                log(f"  [{len(preds)} read, arm {name}]")
            return preds

        # The bridge-only floor and the gold ceiling are the same whatever the position; the hop
        # arm -- the bridge plus the head's top-1 -- is one generation pass per position.
        hop_arms, shared = {}, {}
        if read_idx:
            for pos in positions:
                hop_arms[pos] = read_arm(f"hop at {pos}", lambda i, pos=pos: [texts[top1[pos][i]]])
            shared["bridge_only"] = read_arm("bridge_only", lambda i: [])
            shared["gold"] = read_arm("gold", lambda i: [items[i]["target"]])
    finally:
        model.train(was_training)

    def cells(rows: list[int], pos: str) -> dict:
        idx = np.array(rows, dtype=np.int64)
        out = {"n": len(rows), "n_candidates_mean": float(np.mean([n_cand[i] for i in rows])),
               "emitted": _hop_ranks(head_ranks[pos][idx], n_boot=n_boot, seed=seed)}
        for key in floor_scores:
            out[key] = _hop_ranks(floor_ranks[key][idx], n_boot=n_boot, seed=seed)
        pick = [k for k, i in enumerate(read_idx) if i in set(rows)]
        if pick:
            read = {"n": len(pick)}
            for name, preds in (("hop", hop_arms[pos]), ("bridge_only", shared["bridge_only"]), ("gold", shared["gold"])):
                em = np.array([exact_match(preds[k], items[read_idx[k]]["answers"]) for k in pick], dtype=float)
                f1 = np.array([token_f1(preds[k], items[read_idx[k]]["answers"]) for k in pick], dtype=float)
                read[name] = _hop_read(em, f1, n_boot=n_boot, seed=seed)
            hit = np.array([float(texts[top1[pos][read_idx[k]]] == items[read_idx[k]]["target"]) for k in pick], dtype=float)
            read["retrieved_is_gold"] = bootstrap_ratio(hit, np.ones(len(pick)), n_boot=n_boot, seed=seed)
            out["reading"] = read
        return out

    def block(pos: str) -> dict:
        """The report body at one position: overall, per source, and A12's two clauses."""
        out = {"overall": cells(list(range(len(items))), pos), "by_source": {}}
        for src in sorted({it["source"] for it in items}):
            rows = [i for i, it in enumerate(items) if it["source"] == src]
            if rows:
                out["by_source"][src] = cells(rows, pos)
        o = out["overall"]
        emit, floor = o["emitted"]["recall_at_1"]["value"], o["floor_question_key"]["recall_at_1"]["value"]
        read = o.get("reading", {})
        hop_f1 = read.get("hop", {}).get("f1", {}).get("value")
        base_f1 = read.get("bridge_only", {}).get("f1", {}).get("value")
        gain = None if hop_f1 is None or base_f1 is None else hop_f1 - base_f1
        out["acceptance_A12_reader"] = {
            "beats_the_question_key": {"emitted_recall_at_1": emit, "floor_question_key_recall_at_1": floor,
                                       "floor_random_recall_at_1": o["floor_random"]["recall_at_1"]["value"],
                                       "passes": bool(emit is not None and floor is not None and emit > floor)},
            "reading_gain_over_bridge_only": {"f1_hop": hop_f1, "f1_bridge_only": base_f1, "gain": gain, "bar": 0.10,
                                              "ceiling_gold": read.get("gold", {}).get("f1", {}).get("value"),
                                              "passes": bool(gain is not None and gain >= 0.10)},
            "note": "reader-only. A12's bar is end to end through Mind (scripts/eval_mind.py); this is the reader's half, "
                    "and the entries here are the task's own facts rather than a recall's."}
        return out

    # The top level is the first position asked for -- `query` unless the caller says otherwise
    # -- so a report written before `hop_at` existed reads exactly as it did; `positions` carries
    # every block, the first included, so one run is one table.
    blocks = {pos: block(pos) for pos in positions}
    return {"n_items": len(items), "n_tasks": len(tasks), "pool_n": pool_n, "read_n": len(read_idx),
            "n_fact_keys": n_texts, "max_entries": int(model.cfg.max_entries),
            **blocks[positions[0]], "hop_at": positions[0], "positions": blocks}


def evaluate_all(model, tasks: list[dict], *, ae_n: int = 500, batch: int = 32, max_new_tokens: int = 24,
                 n_boot: int = 1000, seed: int = 0, floors: bool = True, ae_generate: bool = True,
                 hop: bool = False, hop_pool: int = 200, hop_read_n: int = 400, hop_at: tuple = ("query",),
                 log=None) -> tuple[dict, dict]:
    """The whole report body and the per-question records. ``floors=False`` is the cheap form
    a training loop calls between steps; a number it prints is a progress line, not a claim.

    ``hop=True`` adds A12's section (`evaluate_hop`) over whichever two-hop tasks are in
    ``tasks``; it needs a checkpoint with a query head and is off by default, so every report
    written before A12 is the report it was."""
    form = model.cfg.memory_form
    report: dict = {"memory_form": form, "question_form": model.cfg.question_form,
                    "encoder_form": getattr(model.cfg, "encoder_form", "compressor"),
                    "memory_injection": getattr(model.cfg, "memory_injection", "embed"), "scoring": SCORING}
    records = {"true": evaluate_qa(model, tasks, mode="true", batch=batch, max_new_tokens=max_new_tokens, seed=seed, log=log)}
    report["metrics"] = breakdown(records["true"], n_boot=n_boot, seed=seed)
    if floors and form != "none":
        for mode in ("shuffled", "none"):
            records[mode] = evaluate_qa(model, tasks, mode=mode, batch=batch, max_new_tokens=max_new_tokens, seed=seed, log=log)
            report[f"floor_{mode}"] = breakdown(records[mode], n_boot=n_boot, seed=seed)
    cap = int(model.cfg.max_ae_tokens)
    sentences, n_too_long = [], 0
    if form != "none" and ae_n > 0:
        def fits(sentence: str) -> bool:
            return len(model.tok(" " + sentence, add_special_tokens=False)["input_ids"]) <= cap

        sentences, n_too_long = ae_sentences(tasks, ae_n, seed, fits=fits)
    if len(sentences) >= 2:
        true_rows = evaluate_ae(model, sentences, mode="true", batch=batch, generate=ae_generate)
        ae = summarise_ae(true_rows, n_boot=n_boot, seed=seed)
        shuf_rows = evaluate_ae(model, sentences, mode="shuffled", batch=batch, generate=floors and ae_generate)
        ae["floor_shuffled"] = summarise_ae(shuf_rows, n_boot=n_boot, seed=seed)
        ae["ceiling"] = ("teacher-forced text copy: the `text` arm's ae.token_acc, merged by --compare-to as "
                         "ceiling_text; 1.0 by construction if that arm copies perfectly")
        # What the number is over, in the same object: sentences past the target window are not
        # scored, and a report where most of the corpus was dropped is a report about short facts.
        ae["max_ae_tokens"], ae["n_too_long"] = cap, n_too_long
        report["ae"] = ae
        records["ae"] = true_rows
        acc, floor = ae["token_acc"]["value"], ae["floor_shuffled"]["token_acc"]["value"]
        report["acceptance_A7"] = {"token_acc": acc, "bar": 0.80, "floor_shuffled": floor, "floor_bar": 0.25,
                                   "passes_bar": bool(acc is not None and acc >= 0.80),
                                   "floor_under_bar": bool(floor is not None and floor < 0.25),
                                   "applies": form == "latents", "n_scored": len(sentences),
                                   "n_too_long_for_max_ae_tokens": n_too_long, "max_ae_tokens": cap}
    if hop:
        got = evaluate_hop(model, tasks, pool_n=hop_pool, read_n=hop_read_n, batch=batch,
                           max_new_tokens=max_new_tokens, n_boot=n_boot, seed=seed, hop_at=tuple(hop_at), log=log)
        if got is None:
            raise SystemExit("--hop was asked for and these tasks hold fewer than two usable two-hop items; "
                             "filter with --kinds twohop and check the split")
        report["hop"] = got
    return report, records


# --------------------------------------------------------------------------------------
# Provenance and io, shared with train_reader.py
# --------------------------------------------------------------------------------------

def git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj) -> None:
    """Whole-file, through a temporary name: a run that dies mid-write leaves the last good
    artefact, which is the point of writing it incrementally."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def peak_rss_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def fmt_ci(cell: dict | None, digits: int = 3) -> str:
    if not cell or cell.get("value") is None:
        return "-"
    return f"{cell['value']:.{digits}f} [{cell['lo']:.{digits}f}, {cell['hi']:.{digits}f}]"


def fmt_v(cell: dict | None, digits: int = 3) -> str:
    return "-" if not cell or cell.get("value") is None else f"{cell['value']:.{digits}f}"


def merge_comparisons(report: dict, paths: list[str]) -> None:
    """A ``text``-form report becomes ``ceiling_text``, a ``none``-form one ``floor_closed_book``;
    anything else is kept under its own tag so nothing passed in is silently dropped."""
    for p in paths:
        other = json.loads(Path(p).read_text(encoding="utf-8"))
        form = other.get("memory_form")
        key = {"text": "ceiling_text", "none": "floor_closed_book"}.get(form, f"compare_{Path(p).stem}")
        report[key] = {"from": str(p), "checkpoint": other.get("checkpoint", {}).get("path"), "memory_form": form,
                       "data_sha256": other.get("data", {}).get("sha256"), "metrics": other.get("metrics"),
                       "ae": other.get("ae")}
        mine, theirs = report.get("data", {}), other.get("data", {})
        if any(mine.get(k) != theirs.get(k) for k in ("sha256", "n_tasks", "seed", "limit")):
            report[key]["warning"] = "scored on a different task file or sample than this report; not a matched comparison"


def render_markdown(report: dict) -> str:
    m = report["metrics"]
    fs, fn = report.get("floor_shuffled"), report.get("floor_none")
    ct, cb = report.get("ceiling_text"), report.get("floor_closed_book")
    lines = [f"# Reader-only evaluation: `{report.get('checkpoint', {}).get('path', '?')}`", "",
             f"{time.strftime('%Y-%m-%d')}. `scripts/eval_reader.py`, memory form `{report['memory_form']}`, question form "
             f"`{report['question_form']}`, encoder form `{report.get('encoder_form', 'compressor')}`, "
             f"memory injection `{report.get('memory_injection', 'embed')}`, "
             f"{m['overall']['n']} questions from `{report.get('data', {}).get('path', '?')}`, "
             f"git `{str(report.get('git_head'))[:7]}`. Intervals are 95% bootstrap over questions. Each task is read with its "
             "own facts, so this is the reader's number and no memory is involved.", "",
             "| cell | n | EM | F1 | floor: shuffled F1 | floor: no memory F1 | floor: closed book F1 | ceiling: text F1 |",
             "|---|---|---|---|---|---|---|---|"]

    def other(rep, key):
        if not rep:
            return "-"
        src = rep.get("metrics", rep)
        cell = src.get("overall") if key == "overall" else (src.get("by_source_kind", {}).get(key) or src.get("by_source", {}).get(key))
        return fmt_v((cell or {}).get("f1"))

    rows = [("overall", m["overall"])] + [(k, v) for k, v in m["by_source"].items()] + list(m["by_source_kind"].items())
    for key, cell in rows:
        lines.append(f"| {key} | {cell['n']} | {fmt_ci(cell['em'])} | {fmt_ci(cell['f1'])} | {other(fs, key)} | "
                     f"{other(fn, key)} | {other(cb, key)} | {other(ct, key)} |")
    o = m["overall"]
    lines += ["", "## Abstention and stale answers", "",
              "| | value | what it is |", "|---|---|---|",
              f"| abstain recall | {fmt_ci(o['abstain_recall'])} | of questions about things never told, said it did not know (A3 asks 0.70) |",
              f"| answer rate, answerable | {fmt_ci(o['answer_rate_answerable'])} | of answerable questions, committed to an answer (A3 asks 0.85) |",
              f"| abstain precision | {fmt_ci(o['abstain_precision'])} | of the times it abstained, the question was unanswerable |",
              f"| F1, answerable only | {fmt_ci(o['f1_answerable'])} | |",
              f"| stale-answer rate | {fmt_ci(o['stale_rate'])} | of `update` questions, answered with a value the fact used to have (A2 asks 0.20 or less) |"]
    if fs:
        lines.append(f"| abstain rate under shuffled memory | {fmt_ci(fs['overall']['abstain_rate'])} | the floor's behaviour: it should abstain, not invent |")
    if fn:
        lines.append(f"| abstain rate with no memory | {fmt_ci(fn['overall']['abstain_rate'])} | |")
    ae = report.get("ae")
    if ae:
        f = ae["floor_shuffled"]
        ceil = (ct or {}).get("ae") or {}
        skipped = ("" if not ae.get("n_too_long") else
                   f" {ae['n_too_long']} sentence(s) of the pool were past the reader's {ae.get('max_ae_tokens')}-token "
                   "target window and are not scored: this row is about sentences the reader is trained to repeat.")
        lines += ["", "## Autoencoding (A7): the latent carries content", "",
                  f"{ae['n']} held-out sentences. Token accuracy is teacher-forced, the form the row's bar is written in; "
                  f"exact match and token F1 are from a free-running greedy decode.{skipped}", "",
                  "| | true latents | floor: another sentence's latents | ceiling: text copy |", "|---|---|---|---|",
                  f"| token accuracy (teacher-forced) | {fmt_ci(ae.get('token_acc'))} | {fmt_ci(f.get('token_acc'))} | {fmt_v(ceil.get('token_acc'))} |",
                  f"| exact sentence (generated) | {fmt_ci(ae.get('exact'))} | {fmt_ci(f.get('exact'))} | {fmt_v(ceil.get('exact'))} |",
                  f"| token F1 (generated) | {fmt_ci(ae.get('gen_f1'))} | {fmt_ci(f.get('gen_f1'))} | {fmt_v(ceil.get('gen_f1'))} |"]
        a7 = report.get("acceptance_A7", {})
        if a7.get("applies"):
            lines += ["", f"A7 bar 0.80: **{'met' if a7['passes_bar'] else 'not met'}** at {a7['token_acc']:.3f}. "
                      f"Shuffled floor {a7['floor_shuffled']:.3f} against the row's 0.25: "
                      f"**{'under' if a7['floor_under_bar'] else 'over'}**. A teacher-forced floor on natural English is set by how "
                      "predictable the next word is from the words before it, not by the latent, so read the gap and not the floor alone."]
    if report.get("hop"):
        lines += hop_markdown(report["hop"])
    for key in ("ceiling_text", "floor_closed_book"):
        if report.get(key, {}).get("warning"):
            lines += ["", f"**{key}: {report[key]['warning']}.**"]
    lines += ["", f"Scoring: {report.get('scoring')}. Wall time {report.get('seconds', 0):.0f} s, peak RSS {report.get('peak_rss_mb', 0):.0f} MB.", ""]
    return "\n".join(lines)


def hop_markdown(hop: dict) -> list[str]:
    """A12's section, as markdown lines. Shared with `scripts/train_reader.py`, which writes the
    same table for a ``--hop-only`` run that never produces a QA report."""
    ho = hop["overall"]
    a12 = hop["acceptance_A12_reader"]

    def num(x, digits: int = 3) -> str:
        return "-" if x is None else f"{x:.{digits}f}"

    lines = ["", "## The latent hop (A12): the reader emits its own query", "",
             f"{hop['n_items']} two-hop items. Each is handed the bridge fact and the task's distractors — the state "
             f"after a first recall that found the bridge — and emits a query vector from the hidden state at its "
             f"`<query>` position. That vector is scored against {ho['n_candidates_mean']:.0f} keys on average: the "
             f"task's own facts plus {hop['pool_n']} other dev facts, all written by the frozen backbone. No token is "
             "decoded to produce it.", "",
             "| query | n | recall@1 | recall@3 | mean rank |", "|---|---|---|---|---|"]
    for key, label in (("emitted", "**emitted (the head)**"), ("floor_question_key", "floor: the question's own key"),
                       ("floor_random", "floor: a random unit vector")):
        cell = ho[key]
        lines.append(f"| {label} | {cell['n']} | {fmt_ci(cell['recall_at_1'])} | {fmt_ci(cell['recall_at_3'])} | "
                     f"{fmt_ci(cell['mean_rank'], 1)} |")
    for src, cell in hop["by_source"].items():
        lines.append(f"| emitted, {src} | {cell['n']} | {fmt_ci(cell['emitted']['recall_at_1'])} | "
                     f"{fmt_ci(cell['emitted']['recall_at_3'])} | {fmt_ci(cell['emitted']['mean_rank'], 1)} |")
        lines.append(f"| the question's key, {src} | {cell['n']} | {fmt_ci(cell['floor_question_key']['recall_at_1'])} | "
                     f"{fmt_ci(cell['floor_question_key']['recall_at_3'])} | "
                     f"{fmt_ci(cell['floor_question_key']['mean_rank'], 1)} |")
    read = ho.get("reading")
    if read:
        lines += ["", f"Then the reading step, reader-only, on {read['n']} of them: the same question answered with the "
                  "bridge alone, with the bridge plus whatever the hop retrieved, and with the bridge plus the true "
                  "answer fact. All three hand the reader the same number of entries, so the difference is the "
                  "retrieval and nothing else.", "",
                  "| entries | n | EM | F1 |", "|---|---|---|---|",
                  f"| bridge only (floor) | {read['bridge_only']['n']} | {fmt_ci(read['bridge_only']['em'])} | {fmt_ci(read['bridge_only']['f1'])} |",
                  f"| **bridge + the hop's top-1** | {read['hop']['n']} | {fmt_ci(read['hop']['em'])} | {fmt_ci(read['hop']['f1'])} |",
                  f"| bridge + the answer fact (ceiling) | {read['gold']['n']} | {fmt_ci(read['gold']['em'])} | {fmt_ci(read['gold']['f1'])} |",
                  "", f"The hop's top-1 **was** the answer fact {fmt_ci(read['retrieved_is_gold'])} of the time."]
    beats, gain = a12["beats_the_question_key"], a12["reading_gain_over_bridge_only"]
    lines += ["", "A12's retrieval clause — the emitted query finds the answer fact more often than the question's own "
              f"key does — is **{'met' if beats['passes'] else 'not met'}** here: "
              f"{num(beats['emitted_recall_at_1'])} against {num(beats['floor_question_key_recall_at_1'])} "
              f"(chance {num(beats['floor_random_recall_at_1'])}). The reading gain over bridge-only is "
              f"{num(gain['gain'])} against a bar of {gain['bar']:.2f} and a gold-retrieval ceiling of "
              f"{num(gain['ceiling_gold'])}. {a12['note']}"]
    positions = hop.get("positions") or {}
    if len(positions) > 1 or hop.get("hop_at", "query") != "query":
        lines += hop_positions_markdown(positions)
    return lines


def hop_positions_markdown(positions: dict) -> list[str]:
    """Row A31's pre-pilot as one table: the same head read at each position, per cell, with the
    floors and the reading floor and ceiling — which do not move with the position — as rows."""

    def named(block: dict) -> list[tuple[str, dict]]:
        return [("all", block["overall"])] + list(block["by_source"].items())

    def reading(cell: dict, arm: str, key: str = "f1") -> str:
        read = cell.get("reading")
        return "-" if not read else fmt_ci(read[arm][key] if key else read[arm])

    lines = ["", "### The same head read at other positions (A31's pre-pilot)", "",
             "`query` is the trained layout, the `<query>` token right after the question. `answer` puts it after "
             "the answer cue and `answer+1` after the cue and the first token of the gold answer, teacher-forced and "
             "unlabelled: where a think step fired during the answer would read the head untrained. The head, the "
             "items, the candidate keys, both floors and the reading floor and ceiling are the same in every row; "
             "only the position the state is taken from moves. A position whose recall@1 falls to the question-key "
             "floor is one the head does not transfer to.", "",
             "| position | cell | n | recall@1 | recall@3 | mean rank | bridge + top-1 F1 | top-1 was the answer fact |",
             "|---|---|---|---|---|---|---|---|"]
    for pos, block in positions.items():
        for cell_name, cell in named(block):
            lines.append(f"| **{pos}** | {cell_name} | {cell['n']} | {fmt_ci(cell['emitted']['recall_at_1'])} | "
                         f"{fmt_ci(cell['emitted']['recall_at_3'])} | {fmt_ci(cell['emitted']['mean_rank'], 1)} | "
                         f"{reading(cell, 'hop')} | {reading(cell, 'retrieved_is_gold', '')} |")
    first = next(iter(positions.values()))
    for key, label in (("floor_question_key", "floor: the question's own key"),
                       ("floor_random", "floor: a random unit vector")):
        for cell_name, cell in named(first):
            lines.append(f"| {label} | {cell_name} | {cell['n']} | {fmt_ci(cell[key]['recall_at_1'])} | "
                         f"{fmt_ci(cell[key]['recall_at_3'])} | {fmt_ci(cell[key]['mean_rank'], 1)} | - | - |")
    for arm, label in (("bridge_only", "reading floor: bridge only"),
                       ("gold", "reading ceiling: bridge + the answer fact")):
        for cell_name, cell in named(first):
            if cell.get("reading"):
                lines.append(f"| {label} | {cell_name} | {cell['reading']['n']} | - | - | - | "
                             f"{reading(cell, arm)} | {'1.000' if arm == 'gold' else '-'} |")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/mind/dev.jsonl")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--records", default=None, help="optional JSONL of per-question predictions")
    ap.add_argument("--compare-to", type=csv_list(str), nargs="+", default=[], help="other eval JSONs: a text-form one becomes ceiling_text")
    ap.add_argument("--sources", type=csv_list(str), nargs="+", default=[])
    ap.add_argument("--kinds", type=csv_list(str, choices=KINDS), nargs="+", default=[])
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ae-n", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--adapter-gain", type=float, default=1.0,
                    help="row A20's dial (decision 30): the read adapter's delta multiplied by this, with the "
                         "memory left live. 1.0 is the trained setting and what every earlier evaluation used; "
                         "0.0 is the published model still reading the prefix, which is the floor that says how "
                         "much of this reading is the adapter's. The floors are computed at the same gain")
    ap.add_argument("--no-floors", action="store_true", help="skip floor_shuffled and floor_none (a smoke, never a result)")
    # A12, the latent hop. Off by default: a checkpoint without a query head cannot emit one.
    ap.add_argument("--hop", action="store_true",
                    help="add the A12 section: the reader emits a query vector after reading the bridge, and its "
                         "recall of the answer fact is reported against the question's own key and a random vector")
    ap.add_argument("--hop-pool", type=int, default=200,
                    help="other dev facts whose keys join the task's own as candidates for the emitted query")
    ap.add_argument("--hop-read-n", type=int, default=400,
                    help="how many hop items also get the three-arm reading step (bridge only / hop / gold)")
    ap.add_argument("--hop-at", type=csv_list(str, choices=tuple(HOP_AT)), nargs="+", default=["query"],
                    help="where the head is read (A31's pre-pilot): query is the trained layout, answer puts the "
                         "<query> token after the answer cue, answer+1 after the first gold answer token; a "
                         "comma-separated list scores every position in one run and the first is the top level")
    # The checkpoint already says what it is; these are here so a config can say what it *expected*
    # and a run that was pointed at the wrong file stops instead of quietly reporting the other one.
    ap.add_argument("--encoder-form", choices=("compressor", "lm"), default=None,
                    help="assert the checkpoint's encoder form; it is read from the file either way")
    ap.add_argument("--enc-lora-r", type=int, default=None, help="assert the checkpoint's encoder adapter rank")
    ap.add_argument("--memory-injection", choices=("embed", "kv", "both", "gist", "ced"), default=None,
                    help="assert where the checkpoint's memory enters the LM; it is read from the file either way")
    args = ap.parse_args(argv)
    args.compare_to, args.sources, args.kinds = flatten(args.compare_to), flatten(args.sources), flatten(args.kinds)
    args.hop_at = flatten(args.hop_at)

    from transformers.utils import logging as hf_logging

    from jepa.encoder import pick_device
    from jepa.mind.reader import load_reader

    hf_logging.disable_progress_bar()
    t0 = time.time()
    device = pick_device(args.device)
    tasks = read_tasks(args.data, sources=args.sources or None, kinds=args.kinds or None, split=args.split,
                       limit=args.limit, seed=args.seed)
    if not tasks:
        raise SystemExit(f"no tasks in {args.data} after filtering")
    print(f"{len(tasks)} tasks from {args.data}; loading {args.ckpt} on {device}", flush=True)
    reader = load_reader(args.ckpt, device, merge=False)
    model = reader.model
    for flag, want, got in (("--encoder-form", args.encoder_form, model.cfg.encoder_form),
                            ("--enc-lora-r", args.enc_lora_r, model.cfg.enc_r),
                            ("--memory-injection", args.memory_injection, model.cfg.memory_injection)):
        if want is not None and want != got:
            raise SystemExit(f"{args.ckpt} was trained with {flag[2:].replace('-', '_')}={got!r}, not {want!r}")
    # Row A20's dial, around everything including the floors, so a swept point is internally
    # consistent: the shuffled and empty-memory arms have to be read at the same gain as the arm
    # they bound, or the floor belongs to a different model from the number above it.
    import contextlib
    gain_ctx = contextlib.nullcontext() if args.adapter_gain == 1.0 else model.adapter_gain(args.adapter_gain)
    if args.adapter_gain != 1.0:
        print(f"read adapter at gain {args.adapter_gain:g}: this is NOT the checkpoint as trained", flush=True)
    with gain_ctx:
        report, records = evaluate_all(model, tasks, ae_n=args.ae_n, batch=args.batch,
                                       max_new_tokens=args.max_new_tokens,
                                       n_boot=args.boot, seed=args.seed, floors=not args.no_floors, hop=args.hop,
                                       hop_pool=args.hop_pool, hop_read_n=args.hop_read_n, hop_at=tuple(args.hop_at),
                                       log=lambda s: print(s, flush=True))
    report = {"script": "scripts/eval_reader.py", "args": vars(args), "git_head": git_head(),
              "checkpoint": {"path": str(args.ckpt), "config": reader.info, "encoder_id": reader.encoder_id},
              "data": {"path": str(args.data), "sha256": sha256_file(args.data), "n_tasks": len(tasks), "seed": args.seed,
                       "limit": args.limit, "by_source_kind": dict(Counter(f"{t['source']}/{t['kind']}" for t in tasks))},
              **report}
    merge_comparisons(report, args.compare_to)
    report["seconds"], report["peak_rss_mb"] = time.time() - t0, peak_rss_mb()
    write_json(args.json, report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_markdown(report), encoding="utf-8")
    if args.records:
        with open(args.records, "w", encoding="utf-8") as fh:
            for mode, rows in records.items():
                for r in rows:
                    fh.write(json.dumps({"mode": mode, **r}) + "\n")
    o = report["metrics"]["overall"]
    print(f"EM {fmt_ci(o['em'])}  F1 {fmt_ci(o['f1'])}  "
          f"floor_shuffled F1 {fmt_v(report.get('floor_shuffled', {}).get('overall', {}).get('f1'))}  "
          f"floor_none F1 {fmt_v(report.get('floor_none', {}).get('overall', {}).get('f1'))}")
    if "ae" in report:
        print(f"AE token acc {fmt_ci(report['ae'].get('token_acc'))}  shuffled {fmt_v(report['ae']['floor_shuffled'].get('token_acc'))}")
    if "hop" in report:
        h = report["hop"]["overall"]
        print(f"hop recall@1 {fmt_ci(h['emitted']['recall_at_1'])}  question-key floor "
              f"{fmt_v(h['floor_question_key']['recall_at_1'])}  random floor {fmt_v(h['floor_random']['recall_at_1'])}")
        if "reading" in h:
            print(f"hop reading F1 {fmt_ci(h['reading']['hop']['f1'])}  bridge only "
                  f"{fmt_v(h['reading']['bridge_only']['f1'])}  gold {fmt_v(h['reading']['gold']['f1'])}")
        if len(report["hop"]["positions"]) > 1:
            for pos, blk in report["hop"]["positions"].items():
                cell = blk["overall"]
                per_src = "  ".join(f"{src} {fmt_v(c['emitted']['recall_at_1'])}" for src, c in blk["by_source"].items())
                print(f"hop at {pos:9s} recall@1 {fmt_ci(cell['emitted']['recall_at_1'])}  {per_src}")
    print(f"wrote {args.json}" + (f" and {args.md}" if args.md else "") + f"  ({report['seconds']:.0f}s, peak RSS {report['peak_rss_mb']:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
