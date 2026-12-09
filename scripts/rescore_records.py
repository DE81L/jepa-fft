#!/usr/bin/env python3
"""Re-score an `eval_mind.py` records file by **containment**, for row A14. Reads; never re-runs.

    python3 scripts/rescore_records.py --records docs/log/mind-eval-bridge-records.jsonl \\
        --tasks data/mind/episodes_test.jsonl data/mind/test.jsonl \\
        --json docs/log/mind-eval-bridge-rescored.json --md docs/log/mind-eval-bridge-rescored.md

**Why this exists.** Row A14 (`docs/plan/endgame.md`, decision 16) asks the system to answer *in
sentences*, and the suite that measured it scored them as spans: `jepa.mind.data.token_f1` and
`exact_match`, the SQuAD scorer, against a one- or two-word gold. A right sentence is punished
for its words ("You live in Ashenreach now." against "Ashenreach" is 0.33 F1) and an exact match
is unreachable for any sentence at all. So the bridge's published numbers
(`docs/log/mind-eval-bridge.json`, `ea76a0f`) -- A1 0.402, A2 latest value 0.028, A4 0.184 -- are
not readable as the row's numbers, and the run's **own gold-text ceiling** is what proves it: the
same model handed the gold told lines themselves reads 0.521 / 0.138 / 0.336. A ceiling at 0.52
for perfect input is a fact about the instrument, not about the system
(`docs/log/2026-09-19.md`, "A14 suite, first run").

**The metric, then.** *Containment*, and **`jepa.mind.data.contains` itself, not a copy of it**:
the normalised gold string occurring as a whole-token substring of the normalised prediction,
with the abstention kept a class on both sides. `eval_mind.py` scores a new run's records with
that same function, so a row re-read here and a row measured there cannot drift apart -- which is
the only reason this artefact may be laid beside `mind-eval-bridge.json` at all. Token F1 and
exact match are carried beside every cell for the same reason, and a span contains itself, so the
latent reader's arm is read by the identical rule and the comparison the row exists for holds.

On the update cell the row's two clauses become: **latest value contained**
(``latest_value_contains``), and **stale value contained while the latest is not**
(``stale_rate_contains``) -- a sentence that says "you grew up in Almaty, after living in Hanoi"
has answered with the latest value and is not a stale answer. That pair is `eval_mind.score`'s
own rule, written here because `data.contains` is deliberately one-sided.
``stale_contains_any``, the stale value contained whatever else is there, is reported beside it.

**Nothing is re-run.** The records carry the prediction, `f1`, `em`, `abstained` and `stale` as
the run wrote them; the gold answers and the superseded values are in the task files the run
read, joined by id. Every number here is therefore the same run's, re-read -- no model is loaded,
no memory is built, and no GPU is needed. What the join costs is that the task files must be the
ones the run used: `--tasks` takes both schemas, because `eval_mind.py` reads its episodes and
its A4 block from two different files.

**The join, which is the one thing that can be silently wrong.** `eval_mind.py` keys an episode
question `f"{episode['id']}-q{j}"` by its **index in the episode's own question list** (`ep-test-
000001-q0`), and a task question by the task's own id (`squad-56e...`). So:

* an object with ``questions`` is an *episode* (`data/mind/episodes_test.jsonl`): every question
  contributes ``<id>-q<index>``, its ``answers``, and its question-level ``stale_answers``;
* an object with ``question`` and ``answers`` is a *task* (`data/mind/test.jsonl`): it
  contributes its own ``id`` and ``meta.stale_answers``.

A record whose id is in neither is **counted and named** (`join.n_unmatched`,
`join.unmatched_by_arm`, `join.unmatched_ids`), never dropped in silence, and a record whose kind
disagrees with its task's is counted too (`join.kind_mismatch`) -- an off-by-one in the question
index would otherwise join cleanly and score nonsense. On a records file written *after* the
instrument change of 2026-09-19, which carries the run's own ``contains``, the join is checked
against it outright (`join.contains_mismatch`, None where no record carried one).

**The report.** Per arm, per kind and per source-kind, with the pool beside and never instead
(`CLAUDE.md`: no bare mean over cells that are different problems); every number a value with an
`n` and a seeded 95% bootstrap interval over questions, from `eval_reader.bootstrap_ratio`'s own
rule so these intervals and the suite's are one implementation. `acceptance` then reads row A14's
five bars off the arm named by ``--row-arm``, each with the floor arm's and the ceiling arm's
value of the same number beside it, and the span metric it replaces beside that.

**Cross-attribution** (`--cross LABEL=RECORDS ...`, row A14's M3, pre-registered 2026-09-28): of
the same records, how often a wrong, unrefused answer is a value the user told about *someone
else* in the episode -- contained in a told line that is not the question's support -- and how
often it is pure invention. It needs the episodes' told lines, so ``--tasks`` must hold the
episodes file the runs read (``--expect-episodes-sha`` pins it). See ``CROSS_DEFINITION``.

Numpy and the standard library only: this runs under a bare `python3` as well as under `.venv`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_reader as ER  # noqa: E402  the suite's own report io and bootstrap
from jepa.cliutil import csv_list, flatten  # noqa: E402
# Row A14's scorer itself, not a copy of it: `eval_mind.py` scores a new run's records with this
# same function, so an artefact re-read here and one measured there cannot drift apart.
from jepa.mind.data import contains, is_abstention  # noqa: E402

IDK = "I don't know"
KINDS = ("single", "update", "twohop", "idk")

# Row A14's bars, copied from the acceptance table of `docs/plan/endgame.md` (decision 16) so a
# run prints pass or fail beside every number. A bar is changed there, with a measured reason,
# never here. The metric under them is containment; the bars themselves are unchanged, because
# decision 16 wrote them for an answerer that answers in sentences.
BARS = {
    "A1": (0.75, "ge"),
    "A2_latest": (0.70, "ge"),
    "A2_stale": (0.20, "le"),
    "A3_abstain_recall": (0.70, "ge"),
    "A3_answer_rate": (0.85, "ge"),
    "A4": (0.40, "ge"),
}

# Every metric in a cell, as (numerator, denominator) over the cell's questions. A rate over a
# sub-population is the case where the denominator selects it, and then the denominator is
# resampled too, which is what makes the interval honest for a small cell (`eval_reader`). The
# four containment names are `eval_mind.contains_metrics`'s, so a cell of this artefact and a
# cell of a run measured after the instrument change carry the same keys.
METRICS = ("em", "f1", "f1_answerable", "contains", "contains_answerable", "abstain_rate",
           "abstain_recall", "answer_rate_answerable", "latest_value_contains", "stale_rate_contains",
           "stale_contains_any", "stale_rate")


# --------------------------------------------------------------------------------------
# The metric: row A14's scorer, used and not re-implemented
# --------------------------------------------------------------------------------------

def update_scores(pred: str, answers, stale) -> dict:
    """Row A2 under containment: the latest value contained, and the stale value instead of it.

    A *stale answer* is one that gives the superseded value **and not** the current one, which is
    what keeps "you grew up in Almaty, after living in Hanoi" a right answer rather than a stale
    one. `jepa.mind.data.contains` is deliberately one-sided about that ("a pair of calls and not
    this function's business"), and this is that pair -- the same one `eval_mind.score` writes on
    a record, so a re-read cell and a measured cell mean the same thing.

    ``stale_contains_any`` is the sentence carrying both values, counted, and is reported beside
    the clause so the difference between the two readings is visible rather than assumed.
    """
    latest = contains(pred, answers)
    any_stale = float(bool(stale) and contains(pred, stale) == 1.0)
    return {"contains": latest, "stale_contains": float(any_stale and not latest),
            "stale_contains_any": any_stale}


# --------------------------------------------------------------------------------------
# Reading: the records, and the gold the run read them against
# --------------------------------------------------------------------------------------

def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                try:
                    yield n, json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: not valid JSON: {exc}") from None


def read_records(path) -> list[dict]:
    """The records `eval_mind.py --records` wrote, validated on the fields this script reads."""
    out = []
    for n, r in _jsonl(path):
        missing = [k for k in ("id", "arm", "kind", "source", "pred") if k not in r]
        if missing:
            raise ValueError(f"{path}:{n} has no {missing}")
        out.append(r)
    if not out:
        raise ValueError(f"{path} holds no records")
    return out


def read_gold(paths) -> tuple[dict, list[dict]]:
    """``{question id: {answers, stale, kind, source}}`` from task files of either schema.

    Both schemas, because `eval_mind.py` reads its episodes from one file and its A4 block from
    another, and the ids it writes are formed differently in the two (see this module's
    docstring). A duplicate id across the files is counted and the first wins: two files that
    disagree about a question is a data problem to see, not a reason to refuse to report.
    """
    gold: dict[str, dict] = {}
    files: list[dict] = []
    for path in paths:
        n_objects = n_questions = n_dup = 0
        shapes: Counter = Counter()
        for n, obj in _jsonl(path):
            n_objects += 1
            if "id" not in obj:
                raise ValueError(f"{path}:{n} has no id")
            if isinstance(obj.get("questions"), list):
                shapes["episode"] += 1
                rows = [(f"{obj['id']}-q{j}", q, list(q.get("stale_answers") or []))
                        for j, q in enumerate(obj["questions"])]
            elif "question" in obj and "answers" in obj:
                shapes["task"] += 1
                rows = [(str(obj["id"]), obj, list((obj.get("meta") or {}).get("stale_answers") or []))]
            else:
                raise ValueError(f"{path}:{n} is neither an episode (no 'questions') nor a task "
                                 f"(no 'question'/'answers')")
            for qid, q, stale in rows:
                kind = str(q.get("kind", "single"))
                answers = [IDK] if kind == "idk" else [str(a) for a in (q.get("answers") or [])]
                if not answers:
                    raise ValueError(f"{path}:{n}: question {qid} has no answers")
                n_questions += 1
                if qid in gold:
                    n_dup += 1
                    continue
                gold[qid] = {"answers": answers, "stale": [str(s) for s in stale if s], "kind": kind,
                             "source": str(obj.get("source", q.get("source", "told")))}
        files.append({"path": str(path), "sha256": ER.sha256_file(path), "n_objects": n_objects,
                      "n_questions": n_questions, "n_duplicate_ids": n_dup,
                      "schema": "+".join(sorted(shapes)) or "empty"})
    if not gold:
        raise ValueError(f"no questions in {list(paths)}")
    return gold, files


def rescore(records: list[dict], gold: dict) -> tuple[list[dict], dict]:
    """Join each record to its question and add ``contains`` and the update fields.

    Returns the scored records and the join report. A record with no question is **not** scored
    and **not** dropped in silence: it is counted, its arm named and its id kept, because a join
    that quietly matched half the file would move every number in this artefact and show nothing.
    """
    scored: list[dict] = []
    unmatched: Counter = Counter()
    unmatched_ids: list[str] = []
    mismatch = abstention_mismatch = checked = contains_mismatch = 0
    for r in records:
        want = gold.get(str(r["id"]))
        if want is None:
            unmatched[str(r.get("arm"))] += 1
            if len(unmatched_ids) < 20:
                unmatched_ids.append(str(r["id"]))
            continue
        if str(r.get("kind")) != want["kind"]:
            mismatch += 1
        pred = str(r["pred"])
        row = dict(r)
        row["answers"] = want["answers"]
        row["stale_answers"] = want["stale"]
        row["gold_abstains"] = float(any(is_abstention(a) for a in want["answers"]))
        scores = update_scores(pred, want["answers"], want["stale"])
        # The run's own verdict on whether this answer was a refusal, kept rather than recomputed,
        # so A3 here reproduces the artefact's A3 exactly. A disagreement would mean
        # `is_abstention` has changed since the run, and is counted rather than quietly resolved.
        said_no = float(is_abstention(pred))
        recorded = r.get("abstained")
        if recorded is not None and float(recorded) != said_no:
            abstention_mismatch += 1
        row["abstained"] = said_no if recorded is None else float(recorded)
        # A cross-check that can fail. A records file written *after* the instrument change of
        # 2026-09-19 carries the run's own containment (`eval_mind.score`), computed against the
        # gold the run held in memory; re-deriving it here through the join must agree. A wrong
        # join would otherwise produce a plausible number and no complaint. None where no record
        # carried one, so "checked and agreed" is never confused with "never checked".
        for key in ("contains", "stale_contains"):
            if r.get(key) is not None:
                checked += 1
                contains_mismatch += float(r[key]) != scores[key]
        row.update(scores)
        scored.append(row)
    return scored, {"n_records": len(records), "n_scored": len(scored),
                    "n_unmatched": int(sum(unmatched.values())), "unmatched_by_arm": dict(sorted(unmatched.items())),
                    "unmatched_ids": unmatched_ids, "kind_mismatch": mismatch,
                    "abstention_mismatch": abstention_mismatch,
                    "contains_checked": checked,
                    "contains_mismatch": None if not checked else int(contains_mismatch),
                    "note": ("a record whose id names no question is counted here and left out of every cell; "
                             "kind_mismatch counts records whose recorded kind disagrees with the joined "
                             "question's, which is what an off-by-one in the question index would look like; "
                             "contains_mismatch re-derives the run's own containment through the join where the "
                             "records carry one, and is None on a file written before they did")}


# --------------------------------------------------------------------------------------
# The tables
# --------------------------------------------------------------------------------------

def _null() -> dict:
    return {"value": None, "lo": None, "hi": None, "n": 0}


def _boot(pairs: dict, n: int, *, n_boot: int, seed: int) -> dict:
    """Every metric of one cell on **one** resample of that cell's questions.

    The draw is `eval_reader.bootstrap_ratio`'s own -- same seed, same chunking, same percentiles
    -- so a number here has the interval that function would give it (pinned by a test); it is
    taken once per cell instead of once per metric because a cell has a dozen of them and the
    suite has forty cells, and because metrics of the same questions belong on the same resample.
    """
    out = {}
    rng = np.random.default_rng(seed)
    chunk = max(1, min(n_boot, 2_000_000 // max(n, 1)))
    draws: dict[str, list] = {k: [] for k in pairs}
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - s), n))
        for key, (num, den) in pairs.items():
            d, m = den[idx].sum(1), num[idx].sum(1)
            ok = d > 0
            draws[key].append(m[ok] / d[ok])
    for key, (num, den) in pairs.items():
        total = float(den.sum())
        if total <= 0:
            out[key] = _null()
            continue
        got = np.concatenate(draws[key])
        lo, hi = np.percentile(got, [2.5, 97.5]) if len(got) else (float("nan"), float("nan"))
        out[key] = {"value": float(num.sum() / total), "lo": float(lo), "hi": float(hi),
                    "n": int(round(total)), "n_defined": int(len(got))}
    return out


def cell(rows: list[dict], *, n_boot: int = 1000, seed: int = 0) -> dict:
    """One cell of the table: containment, the span metrics beside it, and the rates.

    Every metric keeps the shape `eval_reader.summarise` gives it, so a cell of this artefact and
    a cell of `mind-eval-bridge.json` can be read side by side. An empty cell reports ``None``
    with ``n`` 0 and not 0.0: a cell with no update question has no stale rate, and a zero there
    would read as an arm that never gave a stale answer.
    """
    n = len(rows)
    if n == 0:
        return {"n": 0, **{k: _null() for k in METRICS}}
    f1 = np.array([float(r.get("f1") or 0.0) for r in rows])
    em = np.array([float(r.get("em") or 0.0) for r in rows])
    con = np.array([r["contains"] for r in rows], dtype=float)
    abst = np.array([r["abstained"] for r in rows], dtype=float)
    idk = np.array([r["gold_abstains"] for r in rows], dtype=float)
    upd = np.array([float(r["kind"] == "update") for r in rows])
    stale = np.array([r["stale_contains"] for r in rows], dtype=float)
    stale_any = np.array([r["stale_contains_any"] for r in rows], dtype=float)
    old_stale = np.array([float(r.get("stale") or 0.0) for r in rows])
    ones, answerable = np.ones(n), 1 - idk
    pairs = {
        "em": (em, ones), "f1": (f1, ones), "f1_answerable": (f1 * answerable, answerable),
        "contains": (con, ones), "contains_answerable": (con * answerable, answerable),
        "abstain_rate": (abst, ones),
        # of the questions about things never told, how often it said so (A3's first number)
        "abstain_recall": (abst * idk, idk),
        # of the answerable questions, how often it committed to an answer (A3's second)
        "answer_rate_answerable": ((1 - abst) * answerable, answerable),
        # A2's two clauses over the update questions, under `eval_mind.contains_metrics`'s names.
        "latest_value_contains": (con * upd, upd), "stale_rate_contains": (stale * upd, upd),
        "stale_contains_any": (stale_any * upd, upd),
        # the published metric beside the new one: exact match against the superseded value
        "stale_rate": (old_stale * upd, upd),
    }
    return {"n": n, **_boot(pairs, n, n_boot=n_boot, seed=seed)}


def arm_tables(rows: list[dict], *, n_boot: int, seed: int) -> dict:
    """The pool, and the cells the pool must never stand in for."""
    kw = {"n_boot": n_boot, "seed": seed}
    out = {"n_scored": len(rows), "pool": cell(rows, **kw), "by_kind": {}, "by_source": {}, "by_source_kind": {}}
    for kind in KINDS:
        got = [r for r in rows if r["kind"] == kind]
        if got:
            out["by_kind"][kind] = cell(got, **kw)
    for src in sorted({r["source"] for r in rows}):
        here = [r for r in rows if r["source"] == src]
        out["by_source"][src] = cell(here, **kw)
        for kind in KINDS:
            got = [r for r in here if r["kind"] == kind]
            if got:
                out["by_source_kind"][f"{src}/{kind}"] = cell(got, **kw)
    return out


# --------------------------------------------------------------------------------------
# Row A14's acceptance block
# --------------------------------------------------------------------------------------

def _cells(rows: list[dict], a4_source: str, *, n_boot: int, seed: int) -> dict:
    """The four cells the row is read from, each on its own block.

    A1, A2 and A3 are the **episodes**' rows and A4 is the A4 block's, and the two cannot be
    pooled: the SQuAD block's questions are ``kind: single`` as well, so a single cell that did
    not separate them would fold A4's number into A1's.
    """
    episodes = [r for r in rows if r["source"] != a4_source]
    a4 = [r for r in rows if r["source"] == a4_source]
    kw = {"n_boot": n_boot, "seed": seed}
    return {"A1": cell([r for r in episodes if r["kind"] == "single"], **kw),
            "A2": cell([r for r in episodes if r["kind"] == "update"], **kw),
            "A3": cell(episodes, **kw),
            "A4": cell(a4, **kw)}


# The row's clauses, in the order and under the **names `eval_mind._a14` gives them**, so a
# clause of this artefact and the same clause of a run measured after the instrument change are
# looked up by one key: (clause, which cell, which metric of it, which bar, the span number it
# replaces, what it is).
CLAUSES = (
    ("A1_contains", "A1", "contains", "A1", "f1",
     "told facts among noise, one sleep, paraphrased questions; the single-fact cell"),
    ("A2_latest_value_contains", "A2", "latest_value_contains", "A2_latest", "em",
     "a fact told, then changed: the latest value inside the answer"),
    ("A2_stale_answer_rate_contains", "A2", "stale_rate_contains", "A2_stale", "stale_rate",
     "the superseded value inside the answer and the latest one not"),
    ("A3_abstain_recall", "A3", "abstain_recall", "A3_abstain_recall", "abstain_recall",
     "of the questions about things never told, how often it said so"),
    ("A3_answer_rate_answerable", "A3", "answer_rate_answerable", "A3_answer_rate", "answer_rate_answerable",
     "of the answerable questions, how often it committed to an answer"),
    ("A4_contains", "A4", "contains_answerable", "A4", "f1_answerable",
     "open-domain sentence memory: the A4 block's answerable questions"),
)


def _clause(what: str, cell_name: str, here: dict, floor: dict, ceiling: dict, key: str, bar_key: str,
            span: str) -> dict:
    """One clause: its value with the interval, its bar and verdict, its floor and its ceiling.

    ``span_scorer`` is the number this one replaces -- the span scorer's reading of the *same*
    questions, with its own floor and ceiling and no verdict of its own -- carried under the key
    `eval_mind` carries it under, so the change of metric can be seen rather than taken on trust.
    """
    bar, direction = BARS[bar_key]
    got = here.get(key) or _null()
    value = got.get("value")
    passes = None if value is None else (value >= bar if direction == "ge" else value <= bar)
    return {"what": what, "metric": key, "cell": cell_name, "n": got.get("n"),
            "value": value, "lo": got.get("lo"), "hi": got.get("hi"),
            "bar": bar, "direction": direction, "passes": passes,
            "floor": (floor.get(key) or _null()).get("value"),
            "ceiling": (ceiling.get(key) or _null()).get("value"),
            "span_scorer": {"scorer": span, "value": (here.get(span) or _null()).get("value"),
                            "floor": (floor.get(span) or _null()).get("value"),
                            "ceiling": (ceiling.get(span) or _null()).get("value")}}


def acceptance(rows: dict[str, list[dict]], *, row_arm: str, floor_arm: str, ceiling_arm: str,
               a4_source: str, n_boot: int, seed: int) -> dict:
    """Row A14's five bars under containment, each between its floor arm and its ceiling arm."""
    kw = {"a4_source": a4_source, "n_boot": n_boot, "seed": seed}
    here = _cells(rows.get(row_arm, []), **kw)
    floor = _cells(rows.get(floor_arm, []), **kw)
    ceiling = _cells(rows.get(ceiling_arm, []), **kw)
    names = {"A1": "episodes/single", "A2": "episodes/update", "A3": "episodes",
             "A4": f"{a4_source}/answerable"}
    out = {
        "row": "A14", "metric": "contains", "arm": row_arm, "floor_arm": floor_arm, "ceiling_arm": ceiling_arm,
        "what": ("row A14 re-read from the same run's records with containment in place of the span scorer; every "
                 "bar is the one in docs/plan/endgame.md, decision 16, and every clause is under the key "
                 "`eval_mind.py`'s own acceptance.A14 gives it"),
    }
    for name, which, key, bar_key, span, what in CLAUSES:
        out[name] = _clause(what, names[which], here[which], floor[which], ceiling[which], key, bar_key, span)
    out["A2_stale_contains_any"] = (here["A2"].get("stale_contains_any") or _null()).get("value")
    out["A2_note"] = ("stale_contains_any is the superseded value inside the answer whatever else is there; the "
                      "clause above it is the row's -- stale and **not** the latest -- which is what keeps "
                      "\"you lived in Veldhorst and now live in Almen\" a right answer rather than a stale one")
    out["A3_note"] = ("the two floors are the two degenerate readers: always answering scores 0 on the first "
                      "clause and 1 on the second, always abstaining the reverse, so only both together are a "
                      "bar. A3 is the row containment does not touch -- both clauses are counts of refusals, "
                      "identical under either scorer -- so the span number beside each is the number itself, and "
                      "the refusals are the run's own is_abstention verdicts off the records, not recomputed, so "
                      "this artefact and the one it re-scores cannot disagree about which answers were refusals")
    out["A5"] = {"what": "unchanged by this script and carrying no verdict: consolidation is decided at the sleep "
                         "that precedes every question, so no scorer and no answerer can move it; the row's two "
                         "rates are in the artefact this re-scores (acceptance.A5)"}
    return out


def verdicts(acc: dict) -> dict:
    return {name: acc[name]["passes"] for name, *_ in CLAUSES}


# --------------------------------------------------------------------------------------
# Cross-attribution: a told value given for the wrong person (row A14, M3)
# --------------------------------------------------------------------------------------

# The lines a user *told*: a statement or a change of one. Chit-chat ("noise") holds no value
# anyone could be asked about, so a prediction found only there is counted as invented.
TOLD_LINE_TYPES = ("fact", "update")

# Every wrong answer lands in exactly one bucket, checked in this order: a decoy line first, so a
# value that is in a decoy line *and* the support is still a decoy (the pre-registered rule reads
# "contained in a told line that is not its support"); the overlap is counted beside it.
BUCKETS = ("correct", "refused", "cross", "stale_line", "support_only", "invented")

CROSS_DEFINITION = (
    "**Cross-attribution** (row A14, M3, pre-registered 2026-09-28): a prediction that is wrong (does not contain "
    "the gold, `jepa.mind.data.contains`), is not a refusal (the run's own `abstained`), and is itself contained -- "
    "the suite's containment rule, `contains(line, [pred])` -- in a told line (type fact or update) of the same "
    "episode that is neither one of the question's support lines nor a line those support lines supersede (a "
    "superseded value is A2's stale answer, counted apart as `stale_line`). **Invented** is its complement among "
    "wrong unrefused answers: contained in no told line of the episode at all. `support_only` is a wrong answer "
    "found only in a support line (a two-hop bridge name, say). For idk questions every unrefused answer is wrong, "
    "so `cross_share_wrong` there is the share of answered never-told questions that are decoys.")


def read_episode_lines(paths) -> dict[str, dict]:
    """``{question id: {lines, support, superseded}}`` for every episode question in ``paths``.

    Task-schema objects (the A4 block) are skipped: they have no told episode to attribute to.
    ``superseded`` is the transitive chain the support lines replace, so an update question's old
    value is kept out of the decoys and read as the stale answer it is.
    """
    out: dict[str, dict] = {}
    for path in paths:
        for _, obj in _jsonl(path):
            if not isinstance(obj.get("questions"), list):
                continue
            lines = [ln for ln in obj.get("lines", []) if ln.get("type") in TOLD_LINE_TYPES]
            replaces = {ln.get("fact_id"): ln.get("supersedes") for ln in lines}
            for j, q in enumerate(obj["questions"]):
                support = {str(s) for s in (q.get("support") or [])}
                superseded, todo = set(), list(support)
                while todo:
                    older = replaces.get(todo.pop())
                    if older and older not in superseded:
                        superseded.add(older)
                        todo.append(older)
                out.setdefault(f"{obj['id']}-q{j}", {"lines": lines, "support": support,
                                                     "superseded": superseded - support})
    return out


def _decoy_lines(ctx: dict) -> list[dict]:
    """The told lines a right reader had no business answering from: not support, not superseded."""
    skip = ctx["support"] | ctx["superseded"]
    return [ln for ln in ctx["lines"] if ln.get("fact_id") not in skip]


def attribute(row: dict, ctx: dict) -> dict:
    """One scored record's bucket (``BUCKETS``) and the decoy line it came from, if any."""
    if row["contains"] == 1.0:
        return {"bucket": "correct"}
    if row["abstained"] == 1.0:
        return {"bucket": "refused"}
    pred = str(row["pred"])

    def inside(ln: dict) -> bool:
        return contains(str(ln.get("text", "")), [pred]) == 1.0

    in_support = any(inside(ln) for ln in ctx["lines"] if ln.get("fact_id") in ctx["support"])
    decoy = next((ln for ln in _decoy_lines(ctx) if inside(ln)), None)
    if decoy is not None:
        return {"bucket": "cross", "line": decoy.get("text"), "also_in_support": in_support}
    if any(inside(ln) for ln in ctx["lines"] if ln.get("fact_id") in ctx["superseded"]):
        return {"bucket": "stale_line"}
    return {"bucket": "support_only" if in_support else "invented"}


def cross_cell(rows: list[dict], *, n_boot: int = 1000, seed: int = 0) -> dict:
    """The rates of one cell, each with its n and a bootstrap interval over questions.

    Three denominators, because they answer three questions: over **all** questions (how often
    the reader hands back someone else's value), over the **answered** ones, and over the **wrong
    unrefused** ones (of its confident mistakes, what share are decoys and what share invention).
    """
    n = len(rows)
    counts = Counter(r["bucket"] for r in rows)
    base = {"n": n, "counts": {b: counts.get(b, 0) for b in BUCKETS},
            "cross_also_in_support": sum(1 for r in rows if r.get("also_in_support"))}
    names = ("cross_rate", "invented_rate", "cross_share_answered", "invented_share_answered",
             "cross_share_wrong", "invented_share_wrong")
    if n == 0:
        return {**base, **{k: _null() for k in names}}
    b = {k: np.array([float(r["bucket"] == k) for r in rows]) for k in BUCKETS}
    answered = 1 - np.array([float(r["abstained"]) for r in rows])
    wrong = b["cross"] + b["stale_line"] + b["support_only"] + b["invented"]
    ones = np.ones(n)
    pairs = {"cross_rate": (b["cross"], ones), "invented_rate": (b["invented"], ones),
             "cross_share_answered": (b["cross"], answered), "invented_share_answered": (b["invented"], answered),
             "cross_share_wrong": (b["cross"], wrong), "invented_share_wrong": (b["invented"], wrong)}
    return {**base, **_boot(pairs, n, n_boot=n_boot, seed=seed)}


def cross_attribution(records: list[dict], gold: dict, lines: dict, *, n_boot: int, seed: int,
                      n_examples: int = 10) -> dict:
    """Every arm's cross-attribution, per kind and pooled, over the records that are episode questions."""
    scored, join = rescore(records, gold)
    rows_by_arm: dict[str, list[dict]] = {}
    no_episode = 0
    for r in scored:
        ctx = lines.get(str(r["id"]))
        if ctx is None:
            no_episode += 1
            continue
        rows_by_arm.setdefault(str(r["arm"]), []).append({**r, **attribute(r, ctx)})
    # A record that names no episode question (the A4 block's, when --tasks holds only episodes)
    # is left out by the join; its sources are named so "unmatched" is never read as a broken join.
    unmatched_sources = Counter(str(r.get("source")) for r in records if str(r["id"]) not in gold)
    kw = {"n_boot": n_boot, "seed": seed}
    arms = {}
    for arm, rows in sorted(rows_by_arm.items()):
        arms[arm] = {"pool": cross_cell(rows, **kw),
                     "by_kind": {k: cross_cell([r for r in rows if r["kind"] == k], **kw)
                                 for k in KINDS if any(r["kind"] == k for r in rows)},
                     "examples": [{"id": r["id"], "kind": r["kind"], "pred": r["pred"], "answers": r["answers"][:3],
                                   "decoy_line": r["line"], "also_in_support": r["also_in_support"]}
                                  for r in rows if r["bucket"] == "cross"][:n_examples]}
    return {"join": {**{k: join[k] for k in ("n_records", "n_scored", "n_unmatched", "kind_mismatch",
                                             "abstention_mismatch", "contains_checked", "contains_mismatch")},
                     "n_not_episode": no_episode, "unmatched_by_source": dict(sorted(unmatched_sources.items()))},
            "arms": arms}


# The arms of an `eval_mind.py` records file the row's number is read beside: the ceiling is the
# acceptance table's (the same reader on the gold told lines, and on their gold latents), the
# floors are the closed-book and shuffled-memory arms. Lower is better here, so a "ceiling" arm is
# the one expected near 0 -- the reference that shows the rate can be low when the input is right.
CROSS_REFERENCES = {"row": "true", "ceiling": ("text", "gold"), "floor": ("shuffled", "closed_book")}


def render_cross_markdown(report: dict) -> str:
    out = ["# Row A14, M3: cross-attribution on the suite records", "", report["definition"], "",
           f"Written by `scripts/rescore_records.py --cross` from the records alone; nothing was re-run. Episodes "
           f"`{report['episodes'][0]['path']}` (sha256 `{report['episodes'][0]['sha256']}`"
           + (", equal to the pinned laptop build" if report.get("episodes_sha_ok") else "") + ").", ""]
    for label, got in report["files"].items():
        j = got["join"]
        out += [f"## {label}", "", f"`{got['path']}` (sha256 {got['sha256'][:12]}); {j['n_scored']} of "
                f"{j['n_records']} records joined to an episode question; {j['n_unmatched']} name none "
                f"(by source: {j['unmatched_by_source']}), {j['kind_mismatch']} kind mismatches, "
                f"{j['abstention_mismatch']} abstention mismatches, the records' own containment re-derived "
                f"through the join disagreed on {j['contains_mismatch']} of {j['contains_checked']}.", "",
                "| arm | cell | n | cross / all | cross / wrong unrefused | invented / all | invented / wrong unrefused "
                "| counts (correct, refused, cross, stale_line, support_only, invented) |",
                "|---|---|---|---|---|---|---|---|"]
        order = [CROSS_REFERENCES["row"], *CROSS_REFERENCES["ceiling"], *CROSS_REFERENCES["floor"]]
        for arm in [a for a in order if a in got["arms"]] + [a for a in got["arms"] if a not in order]:
            table = got["arms"][arm]
            for name, c in [("pool", table["pool"])] + list(table["by_kind"].items()):
                cnt = c["counts"]
                out.append(f"| {arm} | {name} | {c['n']} | {ER.fmt_ci(c['cross_rate'])} | "
                           f"{ER.fmt_ci(c['cross_share_wrong'])} (n={c['cross_share_wrong']['n']}) | "
                           f"{ER.fmt_ci(c['invented_rate'])} | {ER.fmt_ci(c['invented_share_wrong'])} | "
                           f"{', '.join(str(cnt[b]) for b in BUCKETS)} |")
        ex = got["arms"].get(CROSS_REFERENCES["row"], {}).get("examples", [])
        if ex:
            out += ["", f"Cross-attributions of arm `{CROSS_REFERENCES['row']}`, first {len(ex)}:", ""]
            out += [f"- `{e['id']}` ({e['kind']}): said \"{e['pred']}\", gold \"{e['answers'][0]}\"; from "
                    f"\"{e['decoy_line']}\"" for e in ex]
        out.append("")
    out += [f"{report['seconds']:.1f}s.", ""]
    return "\n".join(out)


def main_cross(args) -> int:
    """``--cross LABEL=PATH ...``: the cross-attribution artefact over one or more records files."""
    t0 = time.time()
    gold, files = read_gold(args.tasks)
    lines = read_episode_lines(args.tasks)
    if not lines:
        raise ValueError(f"no episode questions in {args.tasks}: cross-attribution needs the told lines")
    report = {"script": "scripts/rescore_records.py --cross",
              "what": "row A14, M3: how often a wrong, unrefused answer is a value told about someone else",
              "definition": CROSS_DEFINITION, "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git_head": ER.git_head(), "episodes": [f for f in files if "episode" in f["schema"]],
              "tasks": files, "references": {k: v for k, v in CROSS_REFERENCES.items()},
              "n_boot": args.n_boot, "seed": args.seed, "files": {}}
    if args.expect_episodes_sha:
        report["episodes_sha_expected"] = args.expect_episodes_sha
        report["episodes_sha_ok"] = any(f["sha256"] == args.expect_episodes_sha for f in report["episodes"])
        if not report["episodes_sha_ok"]:
            print(f"episodes sha256 {[f['sha256'] for f in report['episodes']]} != {args.expect_episodes_sha}",
                  file=sys.stderr)
            return 4
    for spec in args.cross:
        label, _, path = spec.partition("=")
        if not path:
            label, path = Path(spec).stem, spec
        got = cross_attribution(read_records(path), gold, lines, n_boot=args.n_boot, seed=args.seed)
        report["files"][label] = {"path": path, "sha256": ER.sha256_file(path), **got}
        row = got["arms"].get(CROSS_REFERENCES["row"])
        if row:
            for name, c in [("pool", row["pool"])] + list(row["by_kind"].items()):
                print(f"{label:>10} {name:>7} n={c['n']:<5} cross/all {ER.fmt_ci(c['cross_rate'])}  "
                      f"cross/wrong-unrefused {ER.fmt_ci(c['cross_share_wrong'])} (n={c['cross_share_wrong']['n']})  "
                      f"invented/wrong-unrefused {ER.fmt_ci(c['invented_share_wrong'])}")
    report["seconds"], report["peak_rss_mb"] = time.time() - t0, ER.peak_rss_mb()
    ER.write_json(args.json, report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_cross_markdown(report), encoding="utf-8")
    print(f"wrote {args.json}" + (f" and {args.md}" if args.md else "") + f"  ({report['seconds']:.1f}s)")
    return 0


# --------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------

def _verdict(passes) -> str:
    return "----" if passes is None else ("PASS" if passes else "FAIL")


def render_markdown(report: dict) -> str:
    acc, join = report["acceptance"], report["join"]
    out = [f"# {Path(report['records']['path']).name}, re-scored by containment", "",
           report["metric"]["definition"], "",
           f"Written by `scripts/rescore_records.py` from the records of one run; nothing was re-run. "
           f"Joined {join['n_scored']} of {join['n_records']} records to "
           f"{sum(f['n_questions'] for f in report['tasks'])} questions in "
           f"{', '.join('`' + f['path'] + '`' for f in report['tasks'])}; "
           f"{join['n_unmatched']} record(s) unmatched"
           + (f" ({join['unmatched_by_arm']})" if join["n_unmatched"] else "")
           + f", {join['kind_mismatch']} kind mismatch(es)"
           + (f", and the records' own containment re-derived through the join disagreed on "
              f"{join['contains_mismatch']} of {join['contains_checked']}" if join["contains_checked"] else "")
           + ".", "",
           f"Arm **{acc['arm']}**, floor **{acc['floor_arm']}**, ceiling **{acc['ceiling_arm']}**.", "",
           "| clause | metric | value | bar | verdict | floor | ceiling | span scorer (value / floor / ceiling) |",
           "|---|---|---|---|---|---|---|---|"]
    for name, *_ in CLAUSES:
        clause = acc[name]
        sign = {"ge": ">=", "le": "<=", "gt": ">"}[clause["direction"]]
        span = clause["span_scorer"]
        out.append(f"| {name} | {clause['metric']} (n={clause['n']}) | "
                   f"{ER.fmt_ci(clause)} | {sign} {clause['bar']:.2f} | {_verdict(clause['passes'])} | "
                   f"{_num(clause['floor'])} | {_num(clause['ceiling'])} | "
                   f"{span['scorer']} {_num(span['value'])} / {_num(span['floor'])} / {_num(span['ceiling'])} |")
    out += ["", "## Every arm, per kind, with the pool beside", "",
            "| arm | cell | n | contains | f1 | em | abstain rate | latest value | stale rate |",
            "|---|---|---|---|---|---|---|---|---|"]
    for arm in sorted(report["arms"]):
        table = report["arms"][arm]
        cells = [("pool", table["pool"])]
        cells += [(f"kind: {k}", v) for k, v in table["by_kind"].items()]
        cells += [(f"source: {k}", v) for k, v in table["by_source"].items()]
        cells += [(k, v) for k, v in table["by_source_kind"].items()]
        for name, got in cells:
            out.append(f"| {arm} | {name} | {got['n']} | {ER.fmt_ci(got.get('contains'))} | "
                       f"{ER.fmt_v(got.get('f1'))} | {ER.fmt_v(got.get('em'))} | "
                       f"{ER.fmt_v(got.get('abstain_rate'))} | {ER.fmt_v(got.get('latest_value_contains'))} | "
                       f"{ER.fmt_v(got.get('stale_rate_contains'))} |")
    if join["n_unmatched"]:
        out += ["", f"Unmatched ids (first {len(join['unmatched_ids'])}): "
                    + ", ".join(f"`{i}`" for i in join["unmatched_ids"])]
    out += ["", f"Records `{report['records']['path']}` (sha256 {report['records']['sha256'][:12]}), "
                f"{report['seconds']:.1f}s.", ""]
    return "\n".join(out)


def _num(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", default=None, help="the JSONL `eval_mind.py --records` wrote")
    ap.add_argument("--cross", nargs="+", default=None, metavar="LABEL=RECORDS",
                    help="instead of the containment report: the cross-attribution artefact (row A14, M3) over "
                         "these records files; --tasks must hold the episodes the runs read")
    ap.add_argument("--expect-episodes-sha", default=None,
                    help="with --cross: refuse (exit 4) unless an episodes file has this sha256")
    ap.add_argument("--tasks", type=csv_list(str), nargs="+", required=True,
                    help="the task file(s) the run read: episodes and tasks are both accepted")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--row-arm", default="true", help="the arm the row is read from")
    ap.add_argument("--floor-arm", default="floor_latent_reader")
    ap.add_argument("--ceiling-arm", default="ceiling_bridge_gold_text")
    ap.add_argument("--a4-source", default="squad", help="the source that is the A4 block, not an episode row")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.tasks = flatten(args.tasks)
    if args.cross:
        return main_cross(args)
    if not args.records:
        ap.error("--records is required unless --cross is given")

    t0 = time.time()
    records = read_records(args.records)
    gold, files = read_gold(args.tasks)
    scored, join = rescore(records, gold)

    by_arm: dict[str, list[dict]] = {}
    for r in scored:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    seen: Counter = Counter(str(r["arm"]) for r in records)

    # The record arm names, which are not the report keys `eval_mind.py` files them under
    # (`latent_reader` is written into `floor_latent_reader`): either spelling is accepted, so a
    # config can name the arm the way the artefact it came from names it.
    def resolve(name: str) -> str:
        if name in by_arm or name in seen:
            return name
        for prefix in ("floor_", "ceiling_", "arm_"):
            if name.startswith(prefix) and name[len(prefix):] in seen:
                return name[len(prefix):]
        return name

    row_arm, floor_arm, ceiling_arm = resolve(args.row_arm), resolve(args.floor_arm), resolve(args.ceiling_arm)
    kw = {"n_boot": args.n_boot, "seed": args.seed}
    arms = {arm: {"n_records": seen[arm], "n_unmatched": join["unmatched_by_arm"].get(arm, 0),
                  **arm_tables(rows, **kw)}
            for arm, rows in sorted(by_arm.items())}
    for arm in sorted(set(seen) - set(by_arm)):
        arms[arm] = {"n_records": seen[arm], "n_unmatched": join["unmatched_by_arm"].get(arm, 0),
                     "n_scored": 0, "pool": cell([], **kw), "by_kind": {}, "by_source": {}, "by_source_kind": {}}
    acc = acceptance(by_arm, row_arm=row_arm, floor_arm=floor_arm, ceiling_arm=ceiling_arm,
                     a4_source=args.a4_source, **kw)

    report = {
        "script": "scripts/rescore_records.py",
        "what": ("row A14 re-scored by containment from the records of one eval_mind.py run; no model was "
                 "loaded, nothing was re-run, and every arm of the file is reported"),
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": ER.git_head(),
        "metric": {"name": "contains",
                   "definition": ("**Containment**: the normalised gold answer occurring as a whole-token, "
                                  "contiguous, in-order run inside the normalised prediction "
                                  "(`jepa.mind.data.normalize_answer`, the SQuAD rule). A gold abstention is the "
                                  "abstention class on both sides, as `exact_match` treats it. Token F1 and exact "
                                  "match are carried beside every cell -- they are the numbers this re-reads."),
                   "why": ("the suite scored sentence answers as spans, so its own gold-text ceiling read 0.521 F1 "
                           "and 0.138 exact match on perfect input (docs/log/2026-09-19.md, 'A14 suite, first "
                           "run'); a ceiling that low for perfect input is a fact about the instrument")},
        "records": {"path": str(args.records), "sha256": ER.sha256_file(args.records), "n": len(records),
                    "arms": dict(sorted(seen.items()))},
        "tasks": files,
        "join": join,
        "bars": {k: {"bar": v[0], "direction": v[1]} for k, v in BARS.items()},
        "arms": arms,
        "acceptance": acc,
        "passes": verdicts(acc),
        "n_boot": args.n_boot, "seed": args.seed,
    }
    report["seconds"], report["peak_rss_mb"] = time.time() - t0, ER.peak_rss_mb()
    ER.write_json(args.json, report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_markdown(report), encoding="utf-8")

    for name, *_ in CLAUSES:
        clause = acc[name]
        sign = {"ge": ">=", "le": "<=", "gt": ">"}[clause["direction"]]
        print(f"{_verdict(clause['passes'])}  {name}: {_num(clause['value'])} {sign} {clause['bar']:.2f}  "
              f"(floor {_num(clause['floor'])}, ceiling {_num(clause['ceiling'])}, "
              f"{clause['span_scorer']['scorer']} {_num(clause['span_scorer']['value'])})")
    print(f"      {join['n_scored']}/{join['n_records']} records joined, {join['n_unmatched']} unmatched, "
          f"{join['kind_mismatch']} kind mismatches, {join['abstention_mismatch']} abstention mismatches, "
          f"containment cross-check {join['contains_mismatch']} of {join['contains_checked']}; "
          f"arms {sorted(arms)}")
    print(f"wrote {args.json}" + (f" and {args.md}" if args.md else "") + f"  ({report['seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
