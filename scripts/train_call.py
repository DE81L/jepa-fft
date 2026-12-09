#!/usr/bin/env python3
"""Row A31's call route: train the reader to call memory, with everything it already does frozen.

    .venv/bin/python scripts/train_call.py \\
        --init-from checkpoints/mind-reader-qwen3-hop.pt --worth checkpoints/mind-worth.npz \\
        --episodes data/mind/episodes_train.jsonl --labels runs/a31-call-labels-train.jsonl \\
        --dev-episodes data/mind/episodes_dev.jsonl --dev-labels runs/a31-call-labels-dev.jsonl \\
        --out checkpoints/mind-reader-qwen3-call.pt \\
        --json docs/log/mind-reader-qwen3-call.json --md docs/log/mind-reader-qwen3-call.md

Pre-registered in `docs/plan/endgame.md` row A31 ("Next route", 2026-09-24, and "Bar (1)
amended") before any code. The label is an **outcome**: call iff the hop fired at step 0 made
the answer strictly better than the hop off (`scripts/a31_call_labels.py`). What learns is
`reader.CallHead` -- a decision token copied from the query token, a non-affine LayerNorm and a
``Linear(d_lm, 1)`` scored in float32 -- and its own LoRA pair (``call``, rank 4 on every adapted
layer), live for the one decision forward and stacked on the read adapter. **Everything else is
frozen** (`freeze_to_call`), so the answering is bit-identical by construction, and the written
checkpoint is asserted to hold every non-call tensor bit-equal to the initialisation
(`assert_non_call_unchanged`).

**Inputs, and why the latents are replayed.** The labels file has one row per question: ``qid``,
``unit``, ``kind``, ``label`` and, joined from the call dump (``eval_mind.py --dump-call``), the
first look's ``entry_ids`` in the order the reader read them and a ``latent_sha1`` per entry
(`eval_mind.latent_sha1`, float16 bytes). A labels file without the join is joined here with
``--dump``. Dumping the latents themselves would be ~42 GB, so each episode is **replayed**: a
fresh `system.Mind` built as `Mind.load` builds one (the worth gate's thresholds, no clocked
sleep unless ``--sleep-every``), told the episode's lines with ``tell_many``, slept once -- what
`scripts/eval_mind.py`'s ``run_unit`` does before it asks -- and each question's latents are
read back by entry id in the dumped order and **checked against every hash**. A row with any
mismatch is dropped and counted; more than 1 % of entries mismatched stops the run
(`ReplayMismatch`), because the state trained on would no longer be the state the label run
decided on. A question whose first look recalled nothing never reaches the reader, decides
nothing at ask time, and is left out (counted).

**The question is assembled exactly as at ask time**: ``Example("qa", latents, question)`` with
the first look's entries oldest first, the prompt through the read adapter with no grad
(`ReaderModel._prefill`, the decode's own), then the decision token under the call adapter with
grad (`ReaderModel.call_logits`) -- the number `generate_scored` compares with tau.

**On words (row A54a, decision 46).** When ``--init-from`` is a text reader (``memory_form="text"``,
T17 after its hop head), the call is trained on **the words the label run's first look handed it**:
``eval_mind.py --reader text --dump-call`` writes them per question (`eval_mind.first_look_words`:
``words``, ``read_as``, ``sims``), `scripts/a31_call_labels.py` joins them onto the label rows, and the
question is ``Example("qa", words, question)`` -- the strings in the order the text reader read them,
which is how its own decode lays them out. There is nothing to replay: a text reader builds no encoder,
so no memory can be rebuilt here, and the strings are the reader's input itself, not a hash of it. So
no `Mind` is built, ``--worth`` and ``--sleep-every`` are refused (read by nothing), every row must carry
as many strings as entry ids, and the tally counts the strings that were a reconstruction. Bar (1)'s
second floor, the first recall's top cosine, is read here from ``sims`` (``floor_top_cosine``, better
orientation); R4's gate does not exist for a text reader (decision 46 refuses its think dump). Latent
rows train as they always did, and their report is the bytes it was.

**Split, loss, stop.** 20 % of the train **episodes** are held out (``--holdout``, by unit id,
asserted disjoint from the fitted episodes and from every dev episode). Loss: binary cross-entropy
with ``pos_weight = negatives / positives`` of the **fitted** fold only. AdamW, ``--lr-adapter``
1e-4 on the pair, ``--lr-head`` 1e-3 on the head and token, weight decay 0.01, micro-batch 16,
``--epochs`` 3, early stop on the held-out AUROC against the label (the best epoch's call state is
the one written; ``--patience`` epochs without improvement ends the run). ``--select separation`` (row
A54a's amendment (a), `EpochSelector`) writes instead the epoch with the best held-out twohop-vs-idk
AUROC among those whose label AUROC beats the held-out floors, falling back to that rule where none
does; patience then counts on it, and the report and the checkpoint say which rule picked.

**Every number beside its floor and ceiling.** Held-out, per epoch: AUROC of the call probability
against the label, all kinds pooled and per kind, beside ``p_abstain``'s (at its better
orientation, generous to the floor) and the untrained head's (epoch 0). Dev (``--dev-*``), bar (1)
as amended: AUROC twohop vs idk of the call probability and of ``p_abstain`` with bootstrap
intervals, the label read as a score on the same split (the ceiling for "agreeing with the
label"), and AUROC against the dev outcome label, all kinds and per kind. The other two floors bar
(1) names -- the first recall's top cosine and R4's gate -- are the level-0 control's
(`scripts/fit_fire_gate.py --labels-from`), read on the same dev questions.

Writes the checkpoint (under 50 MiB, asserted) and the JSON/MD artefacts, the JSON after every
epoch, so a run that dies leaves what it measured. Progress lines as it goes. GPU job: submitted
by the managing session only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

KINDS = ("single", "update", "twohop", "idk")
# What trains, and nothing else: the head and its token, and the pair on every adapted layer,
# whose names share no prefix (`reader.ReaderModel.freeze_except`).
CALL_PREFIXES = ("call_head.",)
CALL_CONTAINS = (".call_lora_",)
# The share of replayed entries whose hash may disagree with the dump before the run stops.
MISMATCH_LIMIT = 0.01
# ...checked once this many entries have been replayed, and again at the end of every pass.
MISMATCH_MIN_ENTRIES = 500


class ReplayMismatch(RuntimeError):
    """The replayed memory does not hold the vectors the label run read."""


# --------------------------------------------------------------------------------------
# Rows: labels, the dump, the split
# --------------------------------------------------------------------------------------

def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_rows(labels_path, dump_path=None, *, words: bool = False) -> list[dict]:
    """One row per labelled question with ``qid``, ``unit``, ``kind``, ``label`` (0/1),
    ``entry_ids`` and ``latent_sha1``. From a labels file that already carries the dump's join
    (`scripts/a31_call_labels.py` with ``--dump-*``), or joined here from ``dump_path``; where
    both carry ids they must agree. Refuses a duplicate id, a label row the dump lacks, and a unit
    or kind that differs between the two files.

    With ``words`` (a text reader's call, row A54a) each row also carries ``words``, ``read_as`` and
    ``sims`` from a text dump, and a row without one string per entry id is refused."""
    rows, seen = [], set()
    for r in read_jsonl(labels_path):
        qid = r.get("qid", r.get("id"))
        if qid in seen:
            raise ValueError(f"{labels_path}: question id {qid!r} appears twice")
        seen.add(qid)
        label = r.get("label", r.get("call"))
        if label not in (0, 1, True, False):
            raise ValueError(f"{labels_path}: {qid} has label {label!r}; the outcome label is 0 or 1")
        rows.append({"qid": str(qid), "unit": str(r["unit"]), "kind": str(r["kind"]), "label": int(label),
                     "entry_ids": r.get("entry_ids"), "latent_sha1": r.get("latent_sha1")})
        if words:
            rows[-1].update({"words": r.get("words"), "read_as": r.get("read_as"), "sims": r.get("sims")})
    if dump_path is not None:
        dump = {}
        for d in read_jsonl(dump_path):
            if d["qid"] in dump:
                raise ValueError(f"{dump_path}: question id {d['qid']!r} appears twice")
            dump[d["qid"]] = d
        missing = [r["qid"] for r in rows if r["qid"] not in dump]
        if missing:
            raise ValueError(f"{len(missing)} labelled questions are not in {dump_path} (e.g. {missing[:3]})")
        for r in rows:
            d = dump[r["qid"]]
            for key in ("unit", "kind"):
                if str(d[key]) != r[key]:
                    raise ValueError(f"{r['qid']} has {key} {d[key]!r} in the dump and {r[key]!r} in the labels")
            ids, shas = [int(e) for e in d["entry_ids"]], list(d["latent_sha1"])
            if r["entry_ids"] is not None and ([int(e) for e in r["entry_ids"]], list(r["latent_sha1"])) != (ids, shas):
                raise ValueError(f"{r['qid']}: the labels file and the dump name different first-look entries")
            r["entry_ids"], r["latent_sha1"] = ids, shas
            if words:
                if "words" not in d:
                    raise ValueError(f"{dump_path} carries no words: it is a latents dump, and a text reader's call "
                                     "trains on what it read (eval_mind.py --reader text --dump-call)")
                if r["words"] is not None and list(r["words"]) != list(d["words"]):
                    raise ValueError(f"{r['qid']}: the labels file and the dump carry different first-look words")
                r.update({"words": list(d["words"]), "read_as": d.get("read_as"), "sims": d.get("sims")})
    for r in rows:
        if r["entry_ids"] is None or r["latent_sha1"] is None:
            raise ValueError(f"{r['qid']} has no first-look entry ids; pass the call dump with --dump")
        r["entry_ids"] = [int(e) for e in r["entry_ids"]]
        if len(r["entry_ids"]) != len(r["latent_sha1"]):
            raise ValueError(f"{r['qid']}: {len(r['entry_ids'])} entry ids against {len(r['latent_sha1'])} hashes")
        if words:
            if r["words"] is None:
                raise ValueError(f"{r['qid']} has no first-look words: a text reader's call trains on the words its "
                                 "first look read; pass a text dump (eval_mind.py --reader text --dump-call)")
            r["words"] = [str(w) for w in r["words"]]
            for key in ("words", "read_as", "sims"):
                if r[key] is not None and len(r[key]) != len(r["entry_ids"]):
                    raise ValueError(f"{r['qid']}: {len(r['entry_ids'])} entry ids against {len(r[key])} {key}")
    return rows


def split_by_episode(units, frac: float, seed: int) -> tuple[list[str], list[str]]:
    """``(fitted, held_out)`` unit ids: ``frac`` of the distinct episodes, drawn by a seeded
    shuffle of the sorted ids, held out whole. Asserted disjoint."""
    ids = sorted(set(str(u) for u in units))
    if not 0.0 < frac < 1.0 or len(ids) < 2:
        raise ValueError(f"a held-out fraction in (0, 1) of at least two episodes, got {frac} of {len(ids)}")
    random.Random(seed).shuffle(ids)
    n_held = max(1, int(round(frac * len(ids))))
    held, fit = sorted(ids[:n_held]), sorted(ids[n_held:])
    assert_disjoint(fit, held, "fitted", "held-out")
    return fit, held


def assert_disjoint(a, b, name_a: str, name_b: str) -> None:
    both = sorted(set(a) & set(b))
    if both:
        raise AssertionError(f"the {name_a} and {name_b} episodes share {len(both)} ids (e.g. {both[:3]}): the split "
                             "leaks, and a number read on it would be in-sample")


def pos_weight_of(rows: list[dict]) -> float:
    """``negatives / positives`` over these rows -- the fitted fold's, and never the held-out's."""
    pos = sum(r["label"] for r in rows)
    if pos == 0 or pos == len(rows):
        raise ValueError(f"the fitted fold has {pos} positives of {len(rows)}; a weighted BCE needs both classes")
    return (len(rows) - pos) / pos


# --------------------------------------------------------------------------------------
# AUROC, with its better orientation and a bootstrap interval
# --------------------------------------------------------------------------------------

def auroc(scores, labels) -> float | None:
    """Mann-Whitney AUROC with average ranks for ties; None when one class is empty."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auroc_block(scores, labels, *, n_boot: int = 0, seed: int = 0, better: bool = False) -> dict:
    """AUROC, n per class, and a 95 % bootstrap interval over questions. ``better`` reads the
    score at whichever orientation is higher (for an untrained floor, which is generous to it)."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    a = auroc(s, y)
    flip = bool(better and a is not None and a < 0.5)
    out = {"auroc": None if a is None else round(1.0 - a if flip else a, 4), "n_pos": int(y.sum()),
           "n_neg": int((~y).sum()), "flipped": flip}
    if a is not None and n_boot:
        rng = np.random.default_rng(seed)
        got = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(s), len(s))
            b = auroc(s[idx], y[idx])
            if b is not None:
                got.append(1.0 - b if flip else b)
        if got:
            out["ci95"] = [round(float(np.quantile(got, 0.025)), 4), round(float(np.quantile(got, 0.975)), 4)]
    return out


def score_report(rows: list[dict], call: list[float], p_abstain: list[float], *, n_boot: int = 0,
                 seed: int = 0, top_cosine: list[float] | None = None) -> dict:
    """Against the outcome label, pooled and per kind, and twohop vs idk: the call probability,
    ``p_abstain`` (better orientation) and, for twohop vs idk, the label read as a score (what a
    caller reproducing the label exactly would get there) with 1.0 above it. With ``top_cosine``
    (row A54a's words, from the dump's ``sims``) the first recall's top cosine is a second floor
    beside ``p_abstain``, read the same way; without it the report is what it was."""
    labels = [r["label"] for r in rows]
    kinds = [r["kind"] for r in rows]
    out = {"n": len(rows), "positives": int(sum(labels)),
           "vs_label": {"call": auroc_block(call, labels, n_boot=n_boot, seed=seed),
                        "floor_p_abstain": auroc_block(p_abstain, labels, n_boot=n_boot, seed=seed, better=True),
                        "ceiling": 1.0},
           "vs_label_by_kind": {}}
    if top_cosine is not None:
        out["vs_label"]["floor_top_cosine"] = auroc_block(top_cosine, labels, n_boot=n_boot, seed=seed, better=True)
    for k in sorted(set(kinds), key=lambda k: (KINDS.index(k) if k in KINDS else len(KINDS), k)):
        idx = [i for i, kk in enumerate(kinds) if kk == k]
        out["vs_label_by_kind"][k] = {
            "n": len(idx), "positives": int(sum(labels[i] for i in idx)),
            "call": auroc_block([call[i] for i in idx], [labels[i] for i in idx]),
            "floor_p_abstain": auroc_block([p_abstain[i] for i in idx], [labels[i] for i in idx], better=True)}
    pair = [i for i, k in enumerate(kinds) if k in ("twohop", "idk")]
    is_two = [kinds[i] == "twohop" for i in pair]
    out["twohop_vs_idk"] = {
        "call": auroc_block([call[i] for i in pair], is_two, n_boot=n_boot, seed=seed),
        "floor_p_abstain": auroc_block([p_abstain[i] for i in pair], is_two, n_boot=n_boot, seed=seed, better=True),
        "label_as_score": auroc_block([labels[i] for i in pair], is_two), "ceiling": 1.0}
    if top_cosine is not None:
        out["twohop_vs_idk"]["floor_top_cosine"] = auroc_block([top_cosine[i] for i in pair], is_two, n_boot=n_boot,
                                                               seed=seed, better=True)
    return out


def top_cosines(rows: list[dict]) -> list[float] | None:
    """The first recall's top cosine per row (``max(sims)``), or None when any row lacks ``sims`` -- a floor
    read over some rows only would not be the floor of the same questions."""
    if not rows or any(not r.get("sims") for r in rows):
        return None
    return [float(max(r["sims"])) for r in rows]


# --------------------------------------------------------------------------------------
# Which epoch is written
# --------------------------------------------------------------------------------------

# ``label`` is A31's rule and the default; ``separation`` is row A54a's amendment (a).
SELECT_RULES = ("label", "separation")


def epoch_metrics(held: dict, *, words: bool) -> dict:
    """An epoch's two selection numbers off its held-out block -- the call's AUROC against the label and its
    twohop-vs-idk AUROC -- and the floors the first must beat for the epoch to be admissible under ``separation``:
    ``p_abstain``, and on words the first recall's top cosine (bar (1)(ii)'s shape). A floor that could not be read
    makes the epoch inadmissible: an epoch is never admitted on missing data."""
    floors = {"p_abstain": held["vs_label"]["floor_p_abstain"]["auroc"]}
    if words:
        floors["top_cosine"] = (held["vs_label"].get("floor_top_cosine") or {}).get("auroc")
    label = held["vs_label"]["call"]["auroc"]
    return {"label_auroc": label, "separation_auroc": held["twohop_vs_idk"]["call"]["auroc"], "floors": floors,
            "admissible": label is not None and all(f is not None and label > f for f in floors.values())}


class EpochSelector:
    """Which epoch's call state is written, by ``--select``; offered every trained epoch's held-out block in turn.

    ``label`` is A31's rule, unchanged: the highest held-out AUROC against the outcome label, the earlier epoch on
    a tie, and an epoch with no AUROC never picked. ``separation`` is row A54a's amendment (a): among the
    **admissible** epochs -- those whose label AUROC beats every held-out floor (`epoch_metrics`) -- the highest
    held-out twohop-vs-idk AUROC, the quantity bar (1)(i) reads; if no epoch is admissible, A31's rule. Both are
    one ordering (`key`): every admissible epoch above every other, admissible ones by separation and the rest by
    label AUROC. Patience counts on it: an epoch that does not become the pick is a stale one. Why: A31's five seeds
    failed bar (1)(i) in 3 of 5 while label AUROC barely moved (seed 4's held-out separation went 0.43, 0.80,
    0.64), and A31's record names this lever. Only held-out train episodes decide; dev never does."""

    def __init__(self, rule: str = "label", *, words: bool = False) -> None:
        if rule not in SELECT_RULES:
            raise ValueError(f"--select is one of {SELECT_RULES}, got {rule!r}")
        self.rule, self.words = rule, bool(words)
        self.best_key = self.best_epoch = self.best_label_auroc = None
        self.epochs: list[dict] = []

    def key(self, m: dict):
        if m["label_auroc"] is None:
            return None
        if self.rule == "label":
            return (m["label_auroc"],)
        if m["admissible"] and m["separation_auroc"] is not None:
            return (1, m["separation_auroc"])
        return (0, m["label_auroc"])

    def note(self, epoch: int, held: dict) -> None:
        """An epoch that is no candidate (the untrained head), recorded beside the others."""
        self.epochs.append({"epoch": epoch, **epoch_metrics(held, words=self.words), "candidate": False})

    def offer(self, epoch: int, held: dict) -> bool:
        """Whether this epoch is the pick now (the caller keeps its call state)."""
        m = epoch_metrics(held, words=self.words)
        k = self.key(m)
        better = k is not None and (self.best_key is None or k > self.best_key)
        self.epochs.append({"epoch": epoch, **m, "candidate": True})
        if better:
            self.best_key, self.best_epoch, self.best_label_auroc = k, epoch, m["label_auroc"]
        return better

    @property
    def picked_by(self) -> str | None:
        if self.best_key is None:
            return None
        if self.rule == "label":
            return "label_auroc"
        return "separation" if self.best_key[0] == 1 else "label_auroc_fallback"

    def record(self) -> dict:
        return {"rule": self.rule, "picked_by": self.picked_by, "best_epoch": self.best_epoch,
                "admissible_if": "held-out AUROC vs the label > every held-out floor ("
                                 + ", ".join(["p_abstain"] + (["top_cosine"] if self.words else [])) + ")",
                "what": "among admissible epochs the highest held-out twohop-vs-idk AUROC; with none admissible, "
                        "the highest held-out AUROC vs the label (A31's rule); patience counts on this ordering",
                "epochs": [dict(e) for e in self.epochs]}


# --------------------------------------------------------------------------------------
# The replay
# --------------------------------------------------------------------------------------

def latent_sha1(latents) -> str:
    """The dump's own hash (`eval_mind.latent_sha1`), so there is one definition of it."""
    from eval_mind import latent_sha1 as dumped  # noqa: PLC0415  eval_mind is heavy; only here

    return dumped(latents)


def read_units(path) -> dict[str, dict]:
    """``{unit id: {"texts": [...], "questions": {qid: text}}}`` through `eval_mind.read_episodes`,
    the reader of the run the labels came from, so the lines told are the lines it told."""
    from eval_mind import read_episodes  # noqa: PLC0415

    return {u.uid: {"texts": list(u.texts), "questions": {q["qid"]: q["question"] for q in u.questions}}
            for u in read_episodes(path)}


class Replayer:
    """Rebuilds an episode's memory and hands back each question's first-look latents, checked.

    ``mind`` is a `system.Mind` (`build_mind`); a replay is ``reset_memory``, ``tell_many`` of
    the episode's lines, one ``sleep`` -- what `scripts/eval_mind.py`'s ``run_unit`` does before
    its first question. The tallies are over every entry of every question replayed so far."""

    def __init__(self, mind, units: dict[str, dict], *, limit: float = MISMATCH_LIMIT,
                 min_entries: int = MISMATCH_MIN_ENTRIES) -> None:
        self.mind, self.units = mind, units
        self.limit, self.min_entries = float(limit), int(min_entries)
        self.entries = self.bad_entries = self.rows_dropped = self.rows_kept = 0

    def episode(self, unit: str, rows: list[dict]) -> list[tuple[dict, list[np.ndarray]]]:
        self.mind.reset_memory()
        self.mind.tell_many(self.units[unit]["texts"])
        self.mind.sleep()
        out = self.gather(self.mind.memory, rows)
        if self.entries >= self.min_entries:
            self.check()
        return out

    def gather(self, memory, rows: list[dict]) -> list[tuple[dict, list[np.ndarray]]]:
        """Each row's latents by entry id, in the dumped order, every hash checked; a row with a
        missing entry or a wrong hash is dropped and counted, never trained on."""
        out = []
        for r in rows:
            got, ok = [], True
            for eid, sha in zip(r["entry_ids"], r["latent_sha1"]):
                z = memory.latents(int(eid))
                self.entries += 1
                if z is None or latent_sha1(z) != sha:
                    self.bad_entries += 1
                    ok = False
                    continue
                got.append(np.asarray(z))
            if ok:
                out.append((r, got))
                self.rows_kept += 1
            else:
                self.rows_dropped += 1
        return out

    def check(self) -> None:
        if self.entries and self.bad_entries / self.entries > self.limit:
            raise ReplayMismatch(
                f"{self.bad_entries} of {self.entries} replayed entries do not hash to what the dump recorded "
                f"(> {self.limit:.0%}): the rebuilt memory is not the one the labels were decided on. Check the "
                "checkpoint, the worth gate, --sleep-every and the episodes file against the dump run's")

    def tally(self) -> dict:
        return {"entries": self.entries, "bad_entries": self.bad_entries, "rows_kept": self.rows_kept,
                "rows_dropped": self.rows_dropped,
                "bad_rate": None if not self.entries else round(self.bad_entries / self.entries, 6)}


class WordsSource:
    """`Replayer`'s place for a text reader (row A54a): each row's first-look **words**, as the label run's text
    reader read them (`eval_mind.first_look_words`, joined by `scripts/a31_call_labels.py`). Nothing is rebuilt:
    the strings are that reader's input itself. ``episode``, ``check`` and ``tally`` are `Replayer`'s, so the run
    reads either the same way; the tally counts the strings that were a reconstruction (an entry with no words)."""

    def __init__(self, units: dict[str, dict]) -> None:
        self.units = units
        self.entries = self.reconstructed = self.rows_kept = 0

    def episode(self, unit: str, rows: list[dict]) -> list[tuple[dict, list[str]]]:
        if unit not in self.units:
            raise ValueError(f"episode {unit!r} is not in the episodes file")
        out = []
        for r in rows:
            if len(r["words"]) != len(r["entry_ids"]):
                raise ValueError(f"{r['qid']}: {len(r['entry_ids'])} entry ids against {len(r['words'])} strings")
            self.entries += len(r["words"])
            self.reconstructed += sum(1 for k in (r.get("read_as") or []) if k != "words")
            self.rows_kept += 1
            out.append((r, list(r["words"])))
        return out

    def check(self) -> None:
        """Nothing to check against: the strings are what the label run read, not a rebuild of it."""

    def tally(self) -> dict:
        return {"source": "the call dump's first-look words (no replay)", "entries": self.entries,
                "strings_not_from_the_archive": self.reconstructed, "rows_kept": self.rows_kept, "rows_dropped": 0}


# --------------------------------------------------------------------------------------
# The model: build, freeze, one step, the checkpoint
# --------------------------------------------------------------------------------------

def reads_words(init_from) -> bool:
    """Whether the reader the call is trained on reads words (a ``memory_form="text"`` checkpoint, row A54a):
    then its rows are the dump's first-look words and nothing is replayed. Read off the checkpoint, so a run cannot
    hand a text reader latents or a latent reader strings."""
    from jepa.mind.encoder import read_checkpoint  # noqa: PLC0415  torch

    return read_checkpoint(init_from)["config"].get("memory_form") == "text"


def build_call_model(init_from, device, *, call_r: int = 4, **build_kw):
    """The init checkpoint's reader with the call route added: every tensor it has loaded, the
    call head and pair fresh (and nothing else fresh), the decision token copied from the query
    token. ``build_kw`` passes ``lm``/``tokenizer``/``backbone`` through (the tests' tiny models).
    Returns the model and the init checkpoint."""
    from jepa.mind.encoder import read_checkpoint  # noqa: PLC0415  torch
    from jepa.mind.reader import CALL, ReaderConfig, ReaderModel  # noqa: PLC0415

    ckpt = read_checkpoint(init_from)
    if ckpt["config"].get("call_head"):
        raise ValueError(f"{init_from} already has a call head; train_call starts from a reader without one")
    cfg = ReaderConfig.from_json({**ckpt["config"], "call_head": True, "call_r": int(call_r), "call_alpha": None})
    model = ReaderModel.build(cfg, device, **build_kw)
    fresh = model.load_trainable_state(ckpt["state"], allow_missing=(CALL,))
    calls = {n for n, _ in model.trainable_named() if ReaderModel.is_call_name(n)}
    if set(fresh) != calls:
        raise AssertionError(f"the tensors left at their initialisation are not exactly the call route: "
                             f"{sorted(set(fresh) ^ calls)[:4]}")
    model.init_call_from_query()
    return model, ckpt


def freeze_to_call(model) -> list[str]:
    """Stop the gradient everywhere but the call route, and prove that is what is left."""
    keep = model.freeze_except(CALL_PREFIXES, contains=CALL_CONTAINS)
    calls = {n for n, _ in model.trainable_named() if model.is_call_name(n)}
    if set(keep) != calls:
        raise AssertionError(f"what trains is not the call route: {sorted(set(keep) ^ calls)[:4]}")
    return keep


def make_optimizer(model, lr_adapter: float, lr_head: float, weight_decay: float):
    import torch  # noqa: PLC0415

    named = [(n, p) for n, p in model.trainable_named() if p.requires_grad]
    pair = [p for n, p in named if ".call_lora_" in n]
    head = [p for n, p in named if n.startswith("call_head.")]
    if len(pair) + len(head) != len(named):
        raise AssertionError("a parameter outside the call route has a gradient")
    groups = [{"params": ps, "lr": lr, "weight_decay": weight_decay, "name": name}
              for ps, lr, name in ((pair, lr_adapter, "call_pair"), (head, lr_head, "call_head")) if ps]
    return torch.optim.AdamW(groups)


def train_step(model, opt, examples, labels, pos_weight: float, *, clip: float = 1.0) -> float:
    """One weighted-BCE step on the call logits. Returns the loss.

    In **eval** mode: gradients flow either way, and a dropout in the read adapter (the prompt
    pass, and the pair the call pair stacks on) would train the head on a state the decode never
    produces."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    model.eval()
    logits = model.call_logits(examples)
    target = torch.tensor([float(x) for x in labels], dtype=torch.float32, device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits, target,
                                              pos_weight=torch.tensor(float(pos_weight), device=logits.device))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for _, p in model.trainable_named() if p.requires_grad], clip)
    opt.step()
    return float(loss.detach())


def score(model, examples, *, batch: int = 16) -> tuple[list[float], list[float]]:
    """Call probability and ``p_abstain`` per example, in order, batched by entry count as the
    reader batches at ask time."""
    import torch  # noqa: PLC0415

    model.eval()
    call, p = [0.0] * len(examples), [0.0] * len(examples)
    order = sorted(range(len(examples)), key=lambda i: (len(examples[i].entries), i))
    with torch.no_grad():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            logit, pa = model.call_logits([examples[i] for i in idx], with_p_abstain=True)
            for j, i in enumerate(idx):
                call[i] = float(torch.sigmoid(logit[j]))
                p[i] = float(pa[j]) if pa is not None else 0.0
    return call, p


def call_state(model) -> dict:
    return {n: p.detach().cpu().clone() for n, p in model.trainable_named() if model.is_call_name(n)}


def load_call_state(model, state: dict) -> None:
    import torch  # noqa: PLC0415

    own = dict(model.trainable_named())
    with torch.no_grad():
        for n, t in state.items():
            own[n].copy_(t.to(own[n].device, own[n].dtype))


def assert_non_call_unchanged(init_state: dict, saved_state: dict) -> dict:
    """Every tensor of the init checkpoint is in the written one, **bit-equal**; what is new is
    the call route and nothing else. Raises AssertionError naming what moved."""
    import torch  # noqa: PLC0415
    from jepa.mind.reader import ReaderModel  # noqa: PLC0415

    missing = sorted(set(init_state) - set(saved_state))
    changed = sorted(n for n in init_state if n in saved_state and not torch.equal(init_state[n], saved_state[n]))
    extra = sorted(n for n in set(saved_state) - set(init_state) if not ReaderModel.is_call_name(n))
    if missing or changed or extra:
        raise AssertionError(f"the written checkpoint changed what it must not: missing {missing[:3]}, changed "
                             f"{changed[:3]} ({len(changed)}), new non-call {extra[:3]}")
    return {"tensors_unchanged": len(init_state),
            "call_tensors_added": len(set(saved_state) - set(init_state))}


def build_mind(reader, *, worth_path=None, k: int = 4, sleep_every: int | None = None):
    """A `Mind` over this reader and its encoder, with a memory built as `Mind.load` builds a
    fresh one: the worth gate and the thresholds calibrated with it (`Mind.config_for`)."""
    from jepa.mind.memory import LatentMemory  # noqa: PLC0415
    from jepa.mind.system import Mind  # noqa: PLC0415
    from jepa.mind.worth import WorthScorer  # noqa: PLC0415

    worth = WorthScorer.load(worth_path) if worth_path else None
    enc = reader.encoder
    memory = LatentMemory(enc.d_key, config=Mind.config_for(worth), worth=worth, encoder_id=enc.encoder_id)
    return Mind(enc, reader, memory, k=k, sleep_every=sleep_every)


# --------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------

def _by_unit(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["unit"], []).append(r)
    return out


def _cells(rows: list[dict]) -> dict:
    c = Counter(r["kind"] for r in rows)
    p = Counter(r["kind"] for r in rows if r["label"])
    return {k: {"n": c[k], "positives": p[k]} for k in sorted(c)}


def _examples(pairs, units) -> tuple[list, list[dict]]:
    from jepa.mind.reader import Example  # noqa: PLC0415

    return ([Example("qa", list(z), units[r["unit"]]["questions"][r["qid"]]) for r, z in pairs], [r for r, _ in pairs])


def _replayed(replayer: Replayer, by_unit: dict, unit_ids: list[str], units) -> tuple[list, list[dict]]:
    examples, rows = [], []
    for u in unit_ids:
        ex, rs = _examples(replayer.episode(u, by_unit[u]), units)
        examples.extend(ex)
        rows.extend(rs)
    return examples, rows


def write_report(report: dict, json_path, md_path) -> None:
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(json_path) + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(json_path)
    Path(md_path).write_text(render_md(report), encoding="utf-8")


def _a(block: dict | None) -> str:
    if not block or block.get("auroc") is None:
        return "-"
    ci = block.get("ci95")
    return f"{block['auroc']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def render_md(r: dict) -> str:
    words = r.get("reads") == "words"
    title = "row A54a's call on words (A31's recipe)" if words else "row A31's call route"
    lines = [f"# {Path(r['args']['out']).stem}: {title}", "",
             f"`{r['command']}`", "",
             f"Init `{r['args']['init_from']}`, call pair rank {r['args']['call_r']}; everything else frozen. "
             f"Status: **{r['status']}**.", "",
             "## Data", "",
             f"Fitted episodes {r['split']['n_fit_units']}, held-out {r['split']['n_held_units']} (disjoint, "
             f"asserted). pos_weight {r['pos_weight']:.3f} (fitted fold only). Questions with no first-look recall "
             f"left out: {r['rows']['no_recall']}.", "",
             "| split | kind | n | positives |", "|---|---|---|---|"]
    for split in ("fit", "held"):
        for k, c in r["rows"][f"{split}_by_kind"].items():
            lines.append(f"| {split} | {k} | {c['n']} | {c['positives']} |")
    source = f"Words (no replay): {json.dumps(r.get('words'))}" if words else f"Replay: {json.dumps(r.get('replay'))}"
    lines += ["", source, "", "## Held-out train episodes, per epoch", "",
              "| epoch | AUROC vs label (call) | floor p_abstain | twohop vs idk (call) | floor p_abstain |",
              "|---|---|---|---|---|"]
    for e in r["epochs"]:
        h = e["held_out"]
        lines.append(f"| {e['epoch']} | {_a(h['vs_label']['call'])} | {_a(h['vs_label']['floor_p_abstain'])} | "
                     f"{_a(h['twohop_vs_idk']['call'])} | {_a(h['twohop_vs_idk']['floor_p_abstain'])} |")
    lines += ["", f"Best epoch: {r.get('best_epoch')}. Train episodes share the told split the reader trained on "
              "(leak caveat, `docs/log/2026-09-23.md` 03:50): only dev decides.", ""]
    sel = r.get("selection")
    if sel:
        lines += [f"Selected by `--select {sel['rule']}`: epoch {sel['best_epoch']}, picked by {sel['picked_by']} "
                  f"({sel['what']}; admissible if {sel['admissible_if']}).", "",
                  "| epoch | AUROC vs label | twohop vs idk | floors | admissible | candidate |", "|---|---|---|---|---|---|"]
        for e in sel["epochs"]:
            floors = ", ".join(f"{k} {'-' if v is None else f'{v:.3f}'}" for k, v in e["floors"].items())
            lines.append(f"| {e['epoch']} | {_a({'auroc': e['label_auroc']})} | {_a({'auroc': e['separation_auroc']})} "
                         f"| {floors} | {e['admissible']} | {e['candidate']} |")
        lines.append("")
    dev = r.get("dev")
    if dev:
        t = dev["twohop_vs_idk"]
        lines += ["## Dev (bar (1) as amended)", "",
                  f"n {dev['n']}, positives {dev['positives']}.", "",
                  "| read | call | floor p_abstain | label as score | ceiling |", "|---|---|---|---|---|",
                  f"| twohop vs idk | {_a(t['call'])} | {_a(t['floor_p_abstain'])} | {_a(t['label_as_score'])} | 1.0 |",
                  f"| vs outcome label, all kinds | {_a(dev['vs_label']['call'])} | "
                  f"{_a(dev['vs_label']['floor_p_abstain'])} | - | 1.0 |", "",
                  "Per kind against the label:", "", "| kind | n | positives | call | floor p_abstain |",
                  "|---|---|---|---|---|"]
        for k, c in dev["vs_label_by_kind"].items():
            lines.append(f"| {k} | {c['n']} | {c['positives']} | {_a(c['call'])} | {_a(c['floor_p_abstain'])} |")
        if words:
            lines += ["", f"The first recall's top cosine (the dump's `sims`), bar (1)'s second floor: twohop vs idk "
                      f"{_a(t.get('floor_top_cosine'))}; vs the outcome label {_a(dev['vs_label'].get('floor_top_cosine'))}. "
                      "R4's gate, the third, does not exist for a text reader (decision 46 refuses its think dump).", ""]
        else:
            lines += ["", "The other floors of bar (1) -- the first recall's top cosine and R4's gate -- are the level-0 "
                      "control's (`docs/log/a31-call-level0.json`), on the same dev questions.", ""]
    ck = r.get("checkpoint")
    if ck:
        lines += ["## Checkpoint", "", f"`{ck['path']}`, {ck['mib']:.1f} MiB; {ck['tensors_unchanged']} tensors "
                  f"bit-equal to the init, {ck['call_tensors_added']} call tensors added.", ""]
    return "\n".join(lines) + "\n"


def run(args, **build_kw) -> dict:
    import torch  # noqa: PLC0415
    from jepa.mind.reader import MAX_CHECKPOINT_BYTES, MindReader, save_checkpoint  # noqa: PLC0415

    t0 = time.time()

    def say(msg: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Row A54a: a text reader's call trains on the words its label run read, and nothing is replayed.
    words = reads_words(args.init_from)
    if words and (args.worth or args.sleep_every):
        raise ValueError("--worth and --sleep-every say how the replay rebuilds a memory, and a text reader's call "
                         "trains on the dump's words with no replay: each would be read by nothing")
    rows = load_rows(args.labels, args.dump, words=words)
    no_recall = [r for r in rows if not r["entry_ids"]]
    rows = [r for r in rows if r["entry_ids"]]
    units = read_units(args.episodes)
    unknown = sorted({r["unit"] for r in rows} - set(units))
    if unknown:
        raise ValueError(f"{len(unknown)} labelled units are not in {args.episodes} (e.g. {unknown[:3]})")
    fit_units, held_units = split_by_episode([r["unit"] for r in rows], args.holdout, args.seed)
    if args.limit:
        fit_units, held_units = fit_units[:args.limit], held_units[:max(1, args.limit // 4)]
    dev_rows = dev_units = None
    if args.dev_labels:
        dev_rows = [r for r in load_rows(args.dev_labels, args.dev_dump, words=words) if r["entry_ids"]]
        dev_units = read_units(args.dev_episodes)
        assert_disjoint(list(units), sorted({r["unit"] for r in dev_rows}), "train", "dev")
    by_unit = _by_unit(rows)
    fit_rows = [r for u in fit_units for r in by_unit[u]]
    held_rows = [r for u in held_units for r in by_unit[u]]
    pos_weight = pos_weight_of(fit_rows)
    report = {"script": "scripts/train_call.py", "command": "python3 " + " ".join(sys.argv), "args": report_args(args),
              "status": "running", "rule": "label = 1 iff step-0 F1 > hop-off F1 strictly (scripts/a31_call_labels.py)",
              "split": {"n_fit_units": len(fit_units), "n_held_units": len(held_units), "disjoint": True,
                        "holdout": args.holdout, "seed": args.seed, "by": "episode (unit id)"},
              "rows": {"no_recall": len(no_recall), "fit_by_kind": _cells(fit_rows), "held_by_kind": _cells(held_rows),
                       "dev_by_kind": _cells(dev_rows) if dev_rows else None},
              "pos_weight": pos_weight, "pos_weight_from": "fitted fold only", "epochs": []}
    # Only on words, so a latents run's report is the bytes it was.
    tally_key = "words" if words else "replay"
    if words:
        report["reads"] = "words"
    say(f"{len(fit_rows)} fitted questions over {len(fit_units)} episodes, {len(held_rows)} held out over "
        f"{len(held_units)}; pos_weight {pos_weight:.3f}; {len(no_recall)} with no first-look recall left out")

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = build_call_model(args.init_from, device, call_r=args.call_r, **build_kw)
    if words:
        replayer = WordsSource(units)
    else:
        reader = MindReader(model, batch_size=args.batch)
        mind = build_mind(reader, worth_path=args.worth, k=args.k, sleep_every=args.sleep_every or None)
        replayer = Replayer(mind, units)
    trained = freeze_to_call(model)
    counts = model.trainable_counts()
    report["trainable"] = {"names": len(trained), "call_params": counts.get("call"), "counts": counts}
    say(f"built on {device}: {len(trained)} call tensors, {counts.get('call')} parameters train, nothing else")
    opt = make_optimizer(model, args.lr_adapter, args.lr_head, args.weight_decay)

    def floors_of(rs: list[dict]) -> dict:
        # Bar (1)'s top-cosine floor, from the words dump's ``sims``; nothing on latents.
        return {"top_cosine": top_cosines(rs)} if words else {}

    def held_out(epoch: int) -> dict:
        ex, rs = _replayed(replayer, by_unit, held_units, units)
        call, p = score(model, ex, batch=args.batch)
        return {"epoch": epoch, "held_out": score_report(rs, call, p, **floors_of(rs))}

    best, stale = None, 0
    selector = EpochSelector(args.select, words=words)
    separation = args.select == "separation"
    first = held_out(0)
    report["epochs"].append({**first, "note": "the untrained head: a floor"})
    report[tally_key] = replayer.tally()
    selector.note(0, first["held_out"])
    if separation:
        # Only under row A54a's rule, so a run at A31's default writes the report it always wrote.
        report["selection"] = selector.record()
    write_report(report, args.json, args.md)
    say(f"epoch 0 (untrained): held-out AUROC vs label {first['held_out']['vs_label']['call']['auroc']}, "
        f"p_abstain {first['held_out']['vs_label']['floor_p_abstain']['auroc']}")
    rng = random.Random(args.seed)
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = list(fit_units)
        rng.shuffle(order)
        losses: list[float] = []
        for w in range(0, len(order), args.window):
            ex, rs = _replayed(replayer, by_unit, order[w:w + args.window], units)
            idx = list(range(len(ex)))
            rng.shuffle(idx)
            for s in range(0, len(idx), args.micro_batch):
                part = idx[s:s + args.micro_batch]
                losses.append(train_step(model, opt, [ex[i] for i in part], [rs[i]["label"] for i in part], pos_weight))
                step += 1
                if step % args.log_every == 0:
                    say(f"epoch {epoch} step {step} episodes {min(w + args.window, len(order))}/{len(order)} "
                        f"loss {np.mean(losses[-args.log_every:]):.4f}")
        replayer.check()
        got = held_out(epoch)
        got["train_loss"] = round(float(np.mean(losses)), 5) if losses else None
        got["steps"] = step
        report["epochs"].append(got)
        report[tally_key] = replayer.tally()
        auc = got["held_out"]["vs_label"]["call"]["auroc"]
        say(f"epoch {epoch}: loss {got['train_loss']}, held-out AUROC vs label {auc}, twohop vs idk "
            f"{got['held_out']['twohop_vs_idk']['call']['auroc']}")
        if selector.offer(epoch, got["held_out"]):
            best, stale = call_state(model), 0
            report["best_epoch"] = epoch
        else:
            stale += 1
        if separation:
            report["selection"] = selector.record()
            last = selector.epochs[-1]
            say(f"epoch {epoch}: admissible {last['admissible']} (floors {last['floors']}); the pick is epoch "
                f"{selector.best_epoch}, by {selector.picked_by}")
        write_report(report, args.json, args.md)
        if stale >= args.patience:
            say(f"no held-out gain for {stale} epoch(s): stopping")
            break
    if best is None:
        raise RuntimeError("no epoch produced a held-out AUROC; nothing to write")
    load_call_state(model, best)

    fit = {"best_epoch": report["best_epoch"], "held_out_auroc_vs_label": selector.best_label_auroc,
           "labels": str(args.labels), "init_from": str(args.init_from)}
    if separation:
        # Which rule picked, and every epoch's two numbers, in the checkpoint as well as the report.
        fit.update({"select": "separation", "picked_by": selector.picked_by,
                    "per_epoch": [{k: e[k] for k in ("epoch", "label_auroc", "separation_auroc", "floors", "admissible",
                                                      "candidate")} for e in selector.epochs]})
    size = save_checkpoint(args.out, model, {"call_fit": fit})
    written = torch.load(str(args.out), map_location="cpu", weights_only=True)
    unchanged = assert_non_call_unchanged(ckpt["state"], written["state"])
    if size >= MAX_CHECKPOINT_BYTES:
        raise AssertionError(f"{args.out} is {size} bytes, over {MAX_CHECKPOINT_BYTES}")
    report["checkpoint"] = {"path": str(args.out), "bytes": size, "mib": size / 2 ** 20, **unchanged}
    say(f"wrote {args.out}: {size / 2 ** 20:.1f} MiB, {unchanged['tensors_unchanged']} tensors bit-equal to the init")

    if dev_rows:
        dev_by_unit = _by_unit(dev_rows)
        dev_replayer = WordsSource(dev_units) if words else Replayer(mind, dev_units)
        ex, rs = _replayed(dev_replayer, dev_by_unit, sorted(dev_by_unit), dev_units)
        dev_replayer.check()
        call, p = score(model, ex, batch=args.batch)
        report["dev"] = {**score_report(rs, call, p, n_boot=args.boot, seed=args.seed, **floors_of(rs)),
                         tally_key: dev_replayer.tally()}
        say(f"dev: twohop vs idk {report['dev']['twohop_vs_idk']['call']['auroc']} (p_abstain "
            f"{report['dev']['twohop_vs_idk']['floor_p_abstain']['auroc']}); vs label "
            f"{report['dev']['vs_label']['call']['auroc']} (p_abstain {report['dev']['vs_label']['floor_p_abstain']['auroc']})")
    report["status"] = "done"
    report["seconds"] = round(time.time() - t0, 1)
    write_report(report, args.json, args.md)
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init-from", default="checkpoints/mind-reader-qwen3-hop.pt")
    ap.add_argument("--worth", default=None, help="the write gate the label run used (checkpoints/mind-worth.npz)")
    ap.add_argument("--episodes", default="data/mind/episodes_train.jsonl")
    ap.add_argument("--labels", default="runs/a31-call-labels-train.jsonl")
    ap.add_argument("--dump", default=None, help="the call dump, if the labels file does not carry its join")
    ap.add_argument("--dev-episodes", default="data/mind/episodes_dev.jsonl")
    ap.add_argument("--dev-labels", default=None)
    ap.add_argument("--dev-dump", default=None)
    ap.add_argument("--out", default="checkpoints/mind-reader-qwen3-call.pt")
    ap.add_argument("--json", default="docs/log/mind-reader-qwen3-call.json")
    ap.add_argument("--md", default="docs/log/mind-reader-qwen3-call.md")
    ap.add_argument("--call-r", type=int, default=4)
    ap.add_argument("--lr-adapter", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1, help="epochs in a row that do not become the pick, then stop")
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--window", type=int, default=8, help="episodes replayed and shuffled together")
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--sleep-every", type=int, default=0, help="as eval_mind's: 0 is the one sleep after the last line")
    ap.add_argument("--batch", type=int, default=16, help="scoring batch")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="fitted episodes, for a smoke run")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", choices=SELECT_RULES, default="label",
                    help="which epoch is written (EpochSelector): 'label' (A31's rule, the default) the best held-out "
                         "AUROC vs the outcome label; 'separation' (row A54a's amendment (a)) the best held-out "
                         "twohop-vs-idk AUROC among epochs whose label AUROC beats the held-out floors, else A31's")
    return ap


def report_args(args) -> dict:
    """The run's arguments as its report records them: ``vars(args)``, less ``select`` at A31's default, so a run at
    the default writes the report it always wrote; a run at ``separation`` records it (and a ``selection`` block)."""
    out = dict(vars(args))
    if out.get("select") == "label":
        del out["select"]
    return out


def main(argv=None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
