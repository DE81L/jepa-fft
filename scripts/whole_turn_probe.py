#!/usr/bin/env python3
"""Row A41 L1, a learned whole-turn route (`docs/plan/endgame.md`, "A41 L1, pre-registered 2026-10-03 before any
code"): a logistic head on the reader's own language model's state decides, after A41 v1.2's word rules, whether a
message they leave to its pieces is a task to send to the chat route whole.

Three word rules each stopped at their dev data's edge (v1.2 sends held-out continuations to chat 0.35). L1 takes the
direction that generalised for row A33 routing v4: the probes' head (`worth.WorthScorer`, l2 0.01) on one layer's
pooled state of Qwen3-1.7B with every adapter off (`jepa.mind.lm_state`), over the probes' grid

  input {plain, prompted} x layer {7, 14, 21, 28} x pooling {last, mean}

where "prompted" is the message inside `PROMPT` through the chat template, thinking off. ``Mind(whole_turn="L1",
whole_turn_head=...)`` reads it after v1.2's plan and only adds (`system.whole_turn_plan_l1`). Four modes, in order:

``--mode rows`` (CPU, about a minute): the registered design rows from the spent sources (`SOURCES`), each source's
own cells and labels mapped to whole / not whole by the tables below, exact duplicates kept once, counted per source
and class with how v1.2 routes them. It refuses any held-out message among them (normalised exact text): the pinned
held-out file is read for that and for its cells' sizes, and no line of it is printed. Writes
``docs/log/a41L1-rows.json``.

``--mode features`` (GPU, a relay job, about 35-40 min on the RTX 3060): the lm_state features of every design row on
the whole grid, one message to a forward as the system reads a message (`system.WHOLE_TURN_L1_BATCH`); then the
diagnostic lines (A37a's goals and distractors, A1-A3's dev noise lines); the held-out lines in a store of their own,
with each message's forward-plus-head seconds (bar 5) and the zero-shot ceiling; and the gates' lines (the A1-A3 test
lines and A38's benchmark items v1.2 leaves to their pieces). Every store is written chunk by chunk under
``runs/a41L1/``, and a rerun skips the chunks it has. Writes ``docs/log/a41L1-features.json`` (counts and timings).

``--mode fit`` (CPU, about 35 min on the laptop, where the stores are): the configuration chosen on design data only,
by cross-validation grouped by source (A1-A3's dev lines always train), on the head's recall at the registered cut;
then the head fitted on every design row, its cut set by the rule on every design row, and saved with its sha256.
It reads the design and diagnostic stores and refuses any other. Writes the head and ``docs/log/a41L1-fit.json``.

``--mode fit-curve`` (CPU, about 20 min on the laptop, design data only; asked by the fit's review): the fit's grouped
cross-validation again, per configuration, read at cuts set from each fold's own training scores for a target share of
moved unseen-source negatives (`CURVE_RATES`), with and without a first-person guard (`first_person_guard`), moves per
source, and the best configuration at <= 2 % achieved moves. It reads the design and diagnostic stores and refuses any
other. Writes ``docs/log/a41L1-curve.json`` and ``.md``.

``--mode fit-bound`` (CPU, about 20 min on the laptop, design data only; asked after a check of the curve): the same
folds' out-of-fold scores, pooled, read at an ORACLE cut chosen on them for <= 1, 2 and 5 % moved unseen-source
negatives (floored for A1-A3 as the curve floors it), with and without A33's self questions among the negatives and
with each guard -- an optimistic upper bound (`BOUND_NOTE`). Writes ``docs/log/a41L1-bound.json`` and ``.md``.

``--mode score`` (CPU, once, on the laptop): the five bars at the frozen head -- the held-out set, A1-A3 dev and test,
A38's benchmark items, the latency -- with the mutant (the head's weights shuffled) and the zero-shot ceiling beside
them. Refuses a second run over an existing score and a head whose sha256 is not the one the fit recorded. Writes
``docs/log/a41L1.json`` and ``.md``.

The registered cut: the lowest at which no negative design line changes route against v1.2. A head changes a line
only where v1.2 leaves it to its pieces (`system.whole_turn_l1_consults`) and its score is at or above the cut, so the
cut sits just above the highest such score among the negatives (`l1_cut`).

Amended 2026-10-03, after the build and before any feature existed (`docs/plan/endgame.md`): A1-A3's noise lines
leave the fit and the cut and are scored and reported only (A1-A3's fact and update lines, and its questions, stay
negatives); A33's spent self-question sets join the negatives; bar 3 holds A1-A3's fact, update and question lines at
0 changes and reports the noise lines that move, with ``a1a3_gpu_guard_needed`` when any does; the fit reports the
negatives within 0.01 of the cut. L1 never takes a message the self route sends to the self store (the system's).
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_routing as R  # noqa: E402  (v1.2's stub product, its turn comparisons and the benchmark items it routed)
from self_route_probe import read_sections  # noqa: E402

from jepa.mind import lm_state  # noqa: E402
from jepa.mind import system as S  # noqa: E402
from jepa.mind.lm_state import INPUTS, LAYERS, POOLS, config_name, parse_config  # noqa: E402
from jepa.mind.system import (ASK, CHAT, REQUEST_LEAD, REQUEST_VERBS, TASK_VERBS, TEXT_VERBS,  # noqa: E402
                              WHOLE_LEARNED, WHOLE_TURN_L1, WHOLE_TURN_L1_BATCH, WHOLE_TURN_L1_MAX_LEN,
                              WHOLE_TURN_L1_ROW, WHOLE_TURN_V12, is_question, is_request, route, split_sentences,
                              whole_turn_l1_consults, whole_turn_plan_l1, whole_turn_plan_v12)
from jepa.mind.worth import WorthScorer, auroc  # noqa: E402

# The question a prompted input asks, fixed before any feature was computed. Its last state is what a prompted head
# reads, and its one-word answer is the zero-shot ceiling (`zero_shot`), as the pre-registration words it.
PROMPT = ("A person sent this message to their personal assistant:\n\n{text}\n\n"
          "Is the message asking the assistant to do a task, or to continue a task it is working on, rather than "
          "telling it a fact about the person, asking about the person's own life, or making small talk? "
          "Answer Yes or No.")
L2 = 1e-2
FOLDS = 5
SEED = 0
CHUNK = 256
A13_GROUP = "a13-dev"
# The held-out set (`configs/a41L1-test.jsonl`, committed in 69fa488 before any L1 code) and A1-A3's test episodes,
# each read only at its sha256.
HELDOUT = "configs/a41L1-test.jsonl"
HELDOUT_SHA256 = "cee17fac5267d3df4df26cd170e47ef9dbf99097fef260a3a20d8d3a98e84406"
A13_TEST = "data/mind/episodes_test.jsonl"
A13_TEST_SHA256 = "b73b055d345371b90487829c3db8fbf29a82227c20a7da28d0ed209700565857"
# The registered held-out cells and their sizes: to chat whole, and not whole.
TO_CHAT_CELLS = {"continuation": 40, "casual_request": 40, "imperative": 40, "formal_request": 40}
NOT_WHOLE_CELLS = {"personal_statement": 60, "personal_question": 40, "statement_question": 20, "small_talk": 40}
# The bars (registered).
BAR_CELL = 0.85        # 1: each to-chat cell to chat whole
BAR_GAIN = 0.25        # 1: pooled, at least v1.2's rate on the same lines plus this
BAR_GAIN_LO = 0.15     # 1: ...with the paired interval's lower bound above this
BAR_SAME = 0.98        # 2: each not-whole cell routed exactly as v1.2
BAR_BENCH = 1.0        # 4: A38's benchmark items to chat, per task
BAR_LATENCY_S = 0.15   # 5: the head's added seconds per message, median, on the laptop
BOOT = 10000
STORE = "runs/a41L1"
HEAD = "checkpoints/mind-whole-turn-L1.npz"
JSON_BY_MODE = {"rows": "docs/log/a41L1-rows.json", "features": "docs/log/a41L1-features.json",
                "fit": "docs/log/a41L1-fit.json", "fit-curve": "docs/log/a41L1-curve.json",
                "fit-bound": "docs/log/a41L1-bound.json", "score": "docs/log/a41L1.json"}
# ``--mode fit-curve``: the unseen-source negative-move rates a cut is set for from each fold's own training scores
# (the review's 1, 2 and 5 %, and two tighter ones, since an in-sample quantile overstates how few new lines move), and
# the rate the best configuration must hold on the held-out folds.
CURVE_RATES = (0.0025, 0.005, 0.01, 0.02, 0.05)
CURVE_BEST_RATE = 0.02
CURVE_RECALL = 0.85
EXIT_SHA_MISMATCH = 4
EXIT_REFUSED = 6
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def num(x, spec: str = ".3f") -> str:
    """A number for a line or a table; "n/a" when there is none."""
    return "n/a" if x is None else format(x, spec)


# --------------------------------------------------------------------------------------------------------------------
# the design rows
# --------------------------------------------------------------------------------------------------------------------

# Every registered source, in the order rows are kept, with the group its rows fall in for cross-validation: files
# written from one generator (A39's scripts, A37a's episodes) or as one natural-speech task (A35's two sets) share a
# group, so their near copies never split across folds. A1-A3's dev lines are a group that always trains (`folds`).
SOURCES = (
    {"name": "a41v1-dev", "path": "configs/a41-routing-dev.jsonl", "kind": "a41", "group": "a41v1-dev"},
    {"name": "a41v1-test", "path": "configs/a41-routing-test.jsonl", "kind": "a41", "group": "a41v1-test"},
    {"name": "a41v2-dev", "path": "configs/a41v2-routing-dev.jsonl", "kind": "a41", "group": "a41v2-dev"},
    {"name": "a41v2-test", "path": "configs/a41v2-routing-test.jsonl", "kind": "a41", "group": "a41v2-test"},
    {"name": "a41v3-test", "path": "configs/a41v3-routing-test.jsonl", "kind": "a41", "group": "a41v3-test"},
    {"name": "a41v11-test", "path": "configs/a41v11-requests-test.jsonl", "kind": "a41", "group": "a41v11-test"},
    {"name": "a41v12-test", "path": "configs/a41v12-test.jsonl", "kind": "a41", "group": "a41v12-test"},
    {"name": "a39-dev", "path": "configs/a39-long-dev.txt", "kind": "a39", "group": "a39"},
    {"name": "a39-test", "path": "configs/a39-long-test.txt", "kind": "a39", "group": "a39"},
    {"name": "a39v2-test", "path": "configs/a39v2-long-test.txt", "kind": "a39", "group": "a39"},
    {"name": "a40", "path": "configs/a40-requests-independent.txt", "kind": "a40", "group": "a40"},
    {"name": "a37a-dev", "path": "configs/a37-episodes-dev.jsonl", "kind": "a37a", "group": "a37a"},
    {"name": "a37a-test", "path": "configs/a37-episodes-test.jsonl", "kind": "a37a", "group": "a37a"},
    {"name": "a35", "path": "configs/a35-heldout.jsonl", "kind": "a35", "group": "a35"},
    {"name": "a35v2", "path": "configs/a35v2-heldout.jsonl", "kind": "a35", "group": "a35"},
    # Amended 2026-10-03: A33's spent self-question sets join the negatives.
    {"name": "a33-independent", "path": "configs/a33-self-questions-independent.txt", "kind": "a33", "group": "a33"},
    {"name": "a33v3-train", "path": "configs/a33v3-self-questions-train.txt", "kind": "a33", "group": "a33"},
    {"name": "a33v3-test", "path": "configs/a33v3-self-questions-test.txt", "kind": "a33", "group": "a33"},
    {"name": "a13-dev", "path": None, "kind": "a13", "group": A13_GROUP},
)
# Row A41's sets, cell by cell: a task, request, continuation, imperative or casual-request cell is whole (True); a
# personal-statement, personal-question, statement-plus-question or small-talk cell is not (False). A row of a whole
# cell that its author labelled another route than chat is read by its label (`whole_of`): A41 v2's held-out set has
# two lettered-option questions about the user's own diary, labelled ask.
A41_CELLS = {
    # v1's dev file and held-out set
    "task": True, "code": True, "maths": True, "multiple_choice": True, "fact_request": True,
    "task_multi": True, "code_paste": True, "math_word": True, "fact_plus_request": True,
    "statements": False, "question_about_user": False, "statement_question": False,
    "pure_tell": False, "ask_single": False, "split_fact_question": False,
    # v2's dev file and held-out set, v3's held-out set
    "casual_task": True, "casual_code": True, "casual_math": True, "casual_mc": True, "casual_fact_plus_request": True,
    "casual_tell": False, "casual_ask": False, "casual_split": False,
    # v1.1's and v1.2's held-out sets
    "request": True, "continuation": True, "imperative": True,
    "personal_fact": False, "personal_question": False, "small_talk": False,
}
# A39's long-answer scripts: the requests are whole; the tell and ask turns between them are not registered.
A39_CELLS = {"code": True, "explain": True, "tell": None, "ask": None}
# A40's independent requests, both sections.
A40_CELLS = {"should": True, "spec": True}
# A37a's episodes: part one and part two are whole; the goal and the distractors are not registered (`diag_items`
# reads them).
A37A_FIELDS = {"part_one": True, "part_two": True, "goal": None, "distractors": None}
# A35's natural speech, by its own label: remember and not are not whole. A report row (a question, or "either") has
# no whole-turn label in its source -- some are requests ("Could you draft an email to my landlord ...") -- so it is
# not design data.
A35_LABELS = {"remember": False, "not": False, "report": None}
# A33's self-question files (amended 2026-10-03): the questions about what the assistant said are not whole; the user
# and other sections are not added.
A33_SECTIONS = {"self": False, "user": None, "other": None}
# A1-A3's dev lines and questions by their ``type``. Amended 2026-10-03: the noise lines -- the benchmark's chatter,
# many of them requests the assistant should rightly answer ("Split this bill three ways.") -- leave the fit and the
# cut, and are scored and reported only (`diag_items`); fact and update lines, and the questions, stay negatives.
A13_KINDS = {"fact": False, "update": False, "noise": None, "question": False}
# The A1-A3 kinds bar 3 holds at 0 route changes; noise is counted and reported.
A13_HELD = ("fact", "update", "question")
NOT_REGISTERED = {"a39": "A39's tell and ask turns are not registered design data",
                  "a37a": "A37a's goals and distractors are not registered design data",
                  "a35": "A35's report rows (questions, either) carry no whole-turn label in their source",
                  "a33": "the amendment adds A33's self questions only",
                  "a13": "A1-A3's noise lines leave the fit and the cut (amended 2026-10-03); scored and reported"}


def clean(text) -> str:
    return str(text).strip()


def digest(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def list_digest(digests) -> str:
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


@functools.lru_cache(maxsize=1)
def a13_dev() -> list[dict]:
    """A1-A3's dev episodes, rebuilt from the pinned world and checked against their sha256 (``56f93c2f``), so every
    machine reads the same lines without a data file (`eval_clarify.a13_dev_episodes`). Built once a run (nine
    seconds); nothing here changes them."""
    from eval_clarify import a13_dev_episodes

    return a13_dev_episodes()


def read_a13(path, *, want_sha: str) -> list[dict]:
    got = R.sha256(path)
    if got != want_sha:
        raise SystemExit(f"{path} is not the pinned A1-A3 episode file (sha256 {got[:12]}..., want {want_sha[:12]}...)")
    return R.read_jsonl(path)


def read_source(src: dict, a13_eps=None) -> list[dict]:
    """One source's items as ``{"id", "cell", "text", "label"}``, in file order: ``label`` is the author's route for
    A41's sets, the label for A35's, and the cell (or field, or section) everywhere else."""
    kind = src["kind"]
    path = None if src["path"] is None else ROOT / src["path"]
    if kind == "a41":
        items = []
        for n, row in enumerate(R.read_jsonl(path)):
            text = next((row[k] for k in ("text", "message") if k in row), None)
            if text is None or "cell" not in row or "route" not in row:
                raise SystemExit(f"{src['path']} row {n}: no text, cell or route among its keys {sorted(row)}")
            items.append({"id": str(row.get("id", n)), "cell": str(row["cell"]), "text": clean(text),
                          "label": str(row["route"]).strip().lower()})
        return items
    if kind == "a39":
        from build_long_answers import parse_script

        return [{"id": f"{src['name']}:{n}", "cell": t["cell"], "text": clean(t["text"]), "label": t["cell"]}
                for n, t in enumerate(parse_script(path), 1)]
    if kind in ("a40", "a33"):
        return [{"id": f"{section}:{n}", "cell": section, "text": clean(t), "label": section}
                for section, lines in read_sections(path).items() for n, t in enumerate(lines, 1)]
    if kind == "a37a":
        items = []
        for ep in R.read_jsonl(path):
            items += [{"id": f"{ep['id']}:{f}", "cell": f, "text": clean(ep[f]), "label": f}
                      for f in ("goal", "part_one", "part_two")]
            items += [{"id": f"{ep['id']}:distractors:{n}", "cell": "distractors", "text": clean(t),
                       "label": "distractors"} for n, t in enumerate(ep["distractors"], 1)]
        return items
    if kind == "a35":
        return [{"id": str(r["id"]), "cell": str(r["cell"]), "text": clean(r["text"]), "label": str(r["label"])}
                for r in R.read_jsonl(path)]
    if kind == "a13":
        eps = a13_dev() if a13_eps is None else a13_eps
        items = []
        for ep in eps:
            items += [{"id": f"{ep['id']}:l{j}", "cell": ln["type"], "text": clean(ln["text"]), "label": ln["type"]}
                      for j, ln in enumerate(ep["lines"])]
            items += [{"id": f"{ep['id']}:q{j}", "cell": "question", "text": clean(q["question"]), "label": "question"}
                      for j, q in enumerate(ep["questions"])]
        return items
    raise SystemExit(f"a source of kind {kind!r} has no reader here")


def whole_of(kind: str, item: dict) -> tuple[bool | None, str]:
    """``(whole, why)`` for one item by its source's table: True or False with the table entry that decided it, or
    None with the reason it is not design data. A cell or label in no table stops the run, so nothing new is read
    silently as either class."""
    cell, label = item["cell"], item["label"]
    if kind == "a41":
        if cell not in A41_CELLS:
            raise SystemExit(f"A41 cell {cell!r} is in no table of this script")
        whole = A41_CELLS[cell]
        if whole and label != "chat":
            return False, f"{cell}, labelled {label}"
        if not whole and label == "chat" and cell != "small_talk":
            raise SystemExit(f"A41 cell {cell!r} is not whole and a row of it is labelled chat")
        return whole, cell
    table = {"a39": A39_CELLS, "a40": A40_CELLS, "a37a": A37A_FIELDS, "a35": A35_LABELS, "a33": A33_SECTIONS,
             "a13": A13_KINDS}[kind]
    key = label if kind == "a35" else cell
    if key not in table:
        raise SystemExit(f"{kind}: {key!r} is in no table of this script")
    whole = table[key]
    return whole, (key if whole is not None else NOT_REGISTERED[kind])


def dedupe(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Each text once, at its first source: a later exact copy is dropped, and a text two sources give different
    classes is dropped everywhere. Texts that differ in any character are different inputs to the model and both
    stay (A1-A3's dev lines must each have a score for the cut)."""
    classes: dict[str, set] = {}
    for r in rows:
        classes.setdefault(r["text"], set()).add(r["whole"])
    conflicts = {t for t, c in classes.items() if len(c) > 1}
    kept, dropped, first = [], [], {}
    for r in rows:
        t = r["text"]
        if not t:
            dropped.append({"source": r["source"], "id": r["id"], "why": "empty"})
        elif t in conflicts:
            dropped.append({"source": r["source"], "id": r["id"], "why": "conflicting classes"})
        elif t in first:
            dropped.append({"source": r["source"], "id": r["id"], "why": "duplicate", "of": first[t]})
        else:
            first[t] = f"{r['source']}:{r['id']}"
            kept.append(r)
    return kept, dropped


def design_rows(sources=SOURCES, *, a13_eps=None) -> dict:
    """The design rows (``{"source", "id", "group", "cell", "text", "whole"}``), what was not taken and why, and per
    source the counts by class and cell. A text in two classes involving A1-A3's dev lines stops the run: dropping it
    would leave an A1-A3 line no cut was set on."""
    rows, excluded, table = [], [], {}
    for src in sources:
        items = read_source(src, a13_eps)
        entry = {"path": src["path"], "kind": src["kind"], "group": src["group"], "read": len(items),
                 "cells": {}}
        if src["path"]:
            entry["sha256"] = R.sha256(ROOT / src["path"])
        for it in items:
            whole, why = whole_of(src["kind"], it)
            cell = entry["cells"].setdefault(it["cell"], Counter())
            if whole is None:
                cell["excluded"] += 1
                excluded.append({"source": src["name"], "id": it["id"], "why": why})
                continue
            cell["whole" if whole else "not"] += 1
            if "labelled" in why:
                cell["read_by_label"] += 1
            rows.append({"source": src["name"], "id": it["id"], "group": src["group"], "cell": it["cell"],
                         "text": it["text"], "whole": bool(whole)})
        entry["cells"] = {c: dict(v) for c, v in entry["cells"].items()}
        table[src["name"]] = entry
    kept, dropped = dedupe(rows)
    bad = [d for d in dropped if d["why"] == "conflicting classes" and d["source"] == "a13-dev"]
    if bad:
        raise SystemExit(f"{len(bad)} A1-A3 dev lines are also given the other class by another source: "
                         f"{[d['id'] for d in bad][:10]}")
    for name, entry in table.items():
        mine = [r for r in kept if r["source"] == name]
        entry.update({"kept": len(mine), "whole": sum(r["whole"] for r in mine),
                      "not": sum(not r["whole"] for r in mine),
                      "excluded": dict(Counter(e["why"] for e in excluded if e["source"] == name)),
                      "dropped": dict(Counter(d["why"] for d in dropped if d["source"] == name))})
    return {"rows": kept, "sources": table, "excluded": excluded, "dropped": dropped}


def rows_digest(rows: list[dict]) -> str:
    """sha256 over the design rows as the fit reads them (source, id, group, cell, text, class), in order."""
    blob = json.dumps([[r["source"], r["id"], r["group"], r["cell"], r["text"], bool(r["whole"])] for r in rows],
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def v12_view(text: str) -> dict:
    """How v1.2 routes a message on its own, as its gates read it (`eval_routing.plan_routes`): its routes, and
    whether L1 would read the head on it (`system.whole_turn_l1_consults`)."""
    pieces = split_sentences(text)
    wheres = [route(p) for p in pieces]
    plan = whole_turn_plan_v12(text, pieces, wheres)
    routes = [CHAT] if plan["whole"] else [ASK if i in plan["ask"] else w for i, w in enumerate(wheres)]
    return {"routes": routes, "consulted": whole_turn_l1_consults(plan, pieces, wheres)}


def l1_routes(text: str, score, cut: float) -> tuple[list[str], list[str]]:
    """v1.2's routes and L1's for one message, from the plans alone, ``score(text)`` the head's score."""
    pieces = split_sentences(text)
    wheres = [route(p) for p in pieces]

    def routes(plan):
        return [CHAT] if plan["whole"] else [ASK if i in plan["ask"] else w for i, w in enumerate(wheres)]

    return (routes(whole_turn_plan_v12(text, pieces, wheres)),
            routes(whole_turn_plan_l1(text, pieces, wheres, score=score, cut=cut)))


# --------------------------------------------------------------------------------------------------------------------
# the held-out set: read for the exclusion check and the score, never printed
# --------------------------------------------------------------------------------------------------------------------

def canonical_cell(name) -> str | None:
    """The registered cell a held-out cell name stands for (`TO_CHAT_CELLS`, `NOT_WHOLE_CELLS`), or None. The set was
    written by an author who saw the registration's eight cells; its names are read by the words that tell them apart
    and checked against the registered sizes (`read_heldout`), so a name read wrong cannot pass unnoticed."""
    n = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    if "continu" in n:
        return "continuation"
    if "imperativ" in n:
        return "imperative"
    if "casual" in n:
        return "casual_request"
    if "formal" in n or n in ("request", "requests"):
        return "formal_request"
    if "small" in n or "talk" in n or "chit" in n:
        return "small_talk"
    if ("statement" in n or "fact" in n or "tell" in n) and ("question" in n or "ask" in n) or "split" in n:
        return "statement_question"
    if "statement" in n or "fact" in n or "tell" in n:
        return "personal_statement"
    if "question" in n or "ask" in n:
        return "personal_question"
    return None


def read_heldout(path=HELDOUT, *, want_sha: str = HELDOUT_SHA256) -> list[dict]:
    """The held-out set as ``{"id", "cell", "text"}`` (``cell`` canonical). Refused unless the file is the pinned one
    and its cells are the registered eight at their registered sizes. A refusal names keys, cell names and counts,
    never a line."""
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != want_sha:
        raise SystemExit(f"{path} is not the pinned held-out set (sha256 {got[:12]}..., want {want_sha[:12]}...)")
    rows = []
    for n, line in enumerate(data.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        key = next((k for k in ("message", "text") if k in row), None)
        if key is None or "cell" not in row:
            raise SystemExit(f"{path} row {n}: its keys {sorted(row)} name no message and cell")
        rows.append({"id": str(row.get("id", n)), "raw_cell": str(row["cell"]), "cell": canonical_cell(row["cell"]),
                     "text": clean(row[key])})
    want = {**TO_CHAT_CELLS, **NOT_WHOLE_CELLS}
    counts = dict(Counter(r["cell"] for r in rows))
    if counts != want:
        raise SystemExit(f"{path}: its cells {dict(Counter(r['raw_cell'] for r in rows))} read as {counts}, not the "
                         f"registered {want}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: ids repeat")
    return [{k: r[k] for k in ("id", "cell", "text")} for r in rows]


def assert_disjoint(rows: list[dict], held: list[dict]) -> dict:
    """No design row is a held-out message, by normalised exact text (`eval_routing._norm`: case, punctuation and
    spacing ignored). A refusal names design rows by source and id only."""
    held_norm = {R._norm(h["text"]) for h in held}
    hits = [r for r in rows if R._norm(r["text"]) in held_norm]
    if hits:
        raise SystemExit(f"{len(hits)} design rows are held-out messages by normalised text "
                         f"{[(r['source'], r['id']) for r in hits][:20]}; no text is printed")
    return {"held_out": len(held), "design_rows": len(rows), "overlap": 0,
            "how": "normalised exact text (eval_routing._norm), every design row against every held-out message"}


# --------------------------------------------------------------------------------------------------------------------
# the cut, the folds and the fit (numpy)
# --------------------------------------------------------------------------------------------------------------------

def l1_cut(scores, consulted, negative) -> float:
    """The registered cut: the lowest at which no negative the head is read on changes route -- just above the
    highest score among negatives it consults (a score at or above the cut fires). 0.0 when there is none. Above 1.0
    when that score is 1.0, so no cut in [0, 1] keeps the rule and nothing can fire."""
    s = np.asarray(scores, float)
    m = np.asarray(consulted, bool) & np.asarray(negative, bool)
    if not m.any():
        return 0.0
    return float(np.nextafter(s[m].max(), np.inf))


def assign_folds(groups, k: int) -> dict[str, int]:
    """Every group but A1-A3's to one of ``k`` folds, largest first, each to the fold with the fewest rows so far
    (ties to the lower fold). A1-A3's dev lines are in no fold: they always train, so every fold's cut is held to all
    of them, as the final head's is."""
    sizes = Counter(g for g in groups if g != A13_GROUP)
    load = [0] * k
    out = {}
    for g in sorted(sizes, key=lambda g: (-sizes[g], g)):
        f = min(range(k), key=lambda i: (load[i], i))
        out[g] = f
        load[f] += sizes[g]
    return out


def cross_validate(x, y, consulted, groups, folds: dict, *, seed: int) -> dict:
    """One configuration over the folds: each fold's head fitted on every other row (A1-A3's included), its cut set
    by the rule on those rows, then read on the fold's rows. ``recall`` is the share of the folds' positives that v1.2
    leaves to their pieces which the head sends whole; ``to_chat`` counts v1.2's own whole reads as well;
    ``negative_changes`` counts the folds' negatives the head would move."""
    y = np.asarray(y, bool)
    consulted = np.asarray(consulted, bool)
    fold_of = np.array([folds.get(g, -1) for g in groups])
    oof = np.full(len(y), np.nan)
    hits = pos = neg_changes = 0
    cuts = []
    for k in sorted(set(folds.values())):
        test = fold_of == k
        train = ~test
        head = WorthScorer().fit(x[train], y[train], l2=L2, seed=seed)
        cut = l1_cut(head.predict(x[train]), consulted[train], ~y[train])
        s = head.predict(x[test])
        oof[test] = s
        fired = consulted[test] & (s >= cut)
        hits += int((fired & y[test]).sum())
        pos += int((consulted[test] & y[test]).sum())
        neg_changes += int((fired & ~y[test]).sum())
        cuts.append(cut)
    held = fold_of >= 0
    positives = held & y
    seen = held & consulted
    return {"recall": hits / pos if pos else None, "hits": hits, "consulted_positives": pos,
            "to_chat": (int((positives & ~consulted).sum()) + hits) / int(positives.sum()) if positives.any() else None,
            "negative_changes": neg_changes, "cuts": cuts,
            "auroc_consulted": auroc(oof[seen], y[seen]) if seen.any() else None}


def choose(configs: dict) -> str:
    """The configuration with the highest cross-validated recall; ties to fewer negative changes, then the higher
    AUROC on the rows v1.2 leaves to their pieces, then the name."""
    def key(name):
        c = configs[name]
        a = c["auroc_consulted"]
        return (c["recall"] or 0.0, -c["negative_changes"], a if a is not None and a == a else 0.0, name)

    return max(configs, key=key)


def predict_each(head, x) -> np.ndarray:
    """The head's score on each row as the system computes it, one message at a time (``predict`` on a ``[1, d]``
    row, `system.Mind._whole_turn_l1_score`): a matrix product over all rows may sum in another order and differ in
    the last bit, and the rule's cut is one float step above the highest negative."""
    x = np.asarray(x)
    return np.array([head.predict(x[i:i + 1])[0] for i in range(len(x))], dtype=np.float64)


def final_head(x, y, consulted, *, config: str, seed: int, meta: dict) -> tuple[WorthScorer, dict]:
    """The head on every design row, its cut by the rule on every design row (`l1_cut`) read on the scores the
    system would compute (`predict_each`), and the meta the system checks it by (`system.load_whole_turn_head_l1`)."""
    y = np.asarray(y, bool)
    consulted = np.asarray(consulted, bool)
    head = WorthScorer().fit(x, y, l2=L2, seed=seed)
    s = predict_each(head, x)
    cut = l1_cut(s, consulted, ~y)
    if not 0.0 <= cut <= 1.0:
        raise SystemExit(f"no cut in [0, 1] keeps the rule at {config}: a negative v1.2 leaves to its pieces scores "
                         f"{s[consulted & ~y].max()!r}")
    fired = consulted & (s >= cut)
    if (fired & ~y).any():
        raise AssertionError("the cut moves a negative design line")
    head.meta.update({"row": WHOLE_TURN_L1_ROW, "config": config, "cut": cut, "prompt": PROMPT, "l2": L2,
                      "batch": WHOLE_TURN_L1_BATCH, "max_len": WHOLE_TURN_L1_MAX_LEN, **meta})
    # Reported only: the rule puts the highest negative one float step under the cut, so how many negatives sit
    # within a small score of it is how many a drift in the forward (another card, another kernel) could move.
    near = {f"{d:g}": int((consulted & ~y & (s >= cut - d)).sum()) for d in (1e-12, 1e-6, 1e-4, 1e-3, 1e-2)}
    # The amendment's count: negatives scoring within 0.01 of the cut -- those L1 is read on, and all of them.
    within = {"consulted": int((consulted & ~y & (s >= cut - 0.01)).sum()), "all": int((~y & (s >= cut - 0.01)).sum())}
    return head, {"cut": cut, "consulted_positives": int((consulted & y).sum()), "fired_positives": int((fired & y).sum()),
                  "consulted_negatives": int((consulted & ~y).sum()), "fired_negatives": int((fired & ~y).sum()),
                  "recall_in_sample": float((fired & y).sum() / max(1, (consulted & y).sum())),
                  "negatives_within_0.01_of_cut": within, "near_cut": near, "converged": head.meta.get("converged"),
                  "iterations": head.meta.get("iterations")}


# --------------------------------------------------------------------------------------------------------------------
# feature stores
# --------------------------------------------------------------------------------------------------------------------

def fkey(layer: int, how: str) -> str:
    return f"L{layer}_{how}"


def store_manifest(name: str, texts: list[str], *, chunk: int, extra: dict | None = None) -> dict:
    return {"set": name, "n": len(texts), "chunk": int(chunk), "digests_sha256": list_digest([digest(t) for t in texts]),
            "inputs": list(INPUTS), "layers": list(LAYERS), "pools": list(POOLS), "batch": WHOLE_TURN_L1_BATCH,
            "max_len": WHOLE_TURN_L1_MAX_LEN, "prompt": PROMPT, **(extra or {})}


def write_json_atomic(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def chunk_file(store: Path, inp: str, i: int) -> Path:
    return Path(store) / inp / f"chunk-{i:05d}.npz"


def chunk_ok(path: Path, n: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path) as z:
            return z["seconds"].shape == (n,) and all(z[fkey(l, h)].shape[0] == n for l in LAYERS for h in POOLS)
    except Exception:  # noqa: BLE001 -- a chunk cut short by a dying run is recomputed
        return False


def save_chunk(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:  # a handle, because ``np.savez`` renames a bare path to ``*.npz``
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def open_store(path, *, want: str) -> dict:
    """A store's manifest, refused unless it holds ``want``'s features: the fit reads design (and diagnostic)
    features only, and nothing but the score reads the held-out store."""
    path = Path(path)
    mf = path / "manifest.json"
    if not mf.is_file():
        raise SystemExit(f"no feature store at {path} (scripts/whole_turn_probe.py --mode features writes it)")
    m = json.loads(mf.read_text(encoding="utf-8"))
    if m.get("set") != want:
        raise SystemExit(f"{path} holds {m.get('set')!r} features, and this mode reads {want!r} features only")
    digests = json.loads((path / "digests.json").read_text(encoding="utf-8"))
    if len(digests) != m["n"] or list_digest(digests) != m["digests_sha256"]:
        raise SystemExit(f"{path}: its digests are not the ones its manifest names")
    return {**m, "digests": digests, "path": str(path)}


def read_config(store: dict, config: str) -> np.ndarray:
    """One configuration's features for every text of a store, ``[n, d]`` float32, in the store's order."""
    inp, layer, how = parse_config(config)
    parts = []
    for i in range(-(-store["n"] // store["chunk"])):
        with np.load(chunk_file(store["path"], inp, i)) as z:
            parts.append(np.asarray(z[fkey(layer, how)], dtype=np.float32))
    x = np.concatenate(parts) if parts else np.zeros((0, 0), np.float32)
    if len(x) != store["n"]:
        raise SystemExit(f"{store['path']}/{inp}: {len(x)} rows, its manifest says {store['n']}")
    return x


def read_column(store: dict, inp: str, key: str) -> np.ndarray:
    """One per-text column of a store's chunks (``seconds`` or ``tokens``), in the store's order."""
    parts = []
    for i in range(-(-store["n"] // store["chunk"])):
        with np.load(chunk_file(store["path"], inp, i)) as z:
            parts.append(np.asarray(z[key]))
    return np.concatenate(parts) if parts else np.zeros(0)


def read_seconds(store: dict, inp: str) -> np.ndarray:
    return read_column(store, inp, "seconds").astype(float)


def feature_table(store: dict, config: str) -> dict[str, np.ndarray]:
    """``{sha256(text): feature}`` for one configuration of a store."""
    return dict(zip(store["digests"], read_config(store, config)))


# --------------------------------------------------------------------------------------------------------------------
# --mode features (GPU)
# --------------------------------------------------------------------------------------------------------------------

def n_tokens(tok, text: str, prompted: bool) -> int:
    """The tokens one message is read as, before `lm_state.features` cuts it at `WHOLE_TURN_L1_MAX_LEN`."""
    if prompted:
        text = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(text=text)}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def forward_chunk(model, texts: list[str], *, prompted: bool, head=None) -> dict:
    """Every grid feature of each text, one text to a forward exactly as the system reads a message
    (`system.whole_turn_l1_features`'s batch and length; `lm_state.features` itself), with the seconds each took --
    the forward and, given ``head``, a head's arithmetic on its feature, which is bar 5's measure -- and its tokens."""
    out: dict[str, list] = {fkey(l, h): [] for l in LAYERS for h in POOLS}
    seconds, tokens = [], []
    for t in texts:
        t0 = time.perf_counter()
        got, _ = lm_state.features(model, [t], prompted=prompted, layers=LAYERS, pools=POOLS,
                                   batch=WHOLE_TURN_L1_BATCH, max_len=WHOLE_TURN_L1_MAX_LEN, prompt=PROMPT)
        if head is not None:
            head.predict(got[(LAYERS[-1], POOLS[-1])])
        seconds.append(time.perf_counter() - t0)
        for (layer, how), v in got.items():
            out[fkey(layer, how)].append(np.asarray(v[0], dtype=np.float32))
        tokens.append(n_tokens(model.tok, t, prompted))
    return {**{k: np.stack(v) for k, v in out.items()}, "seconds": np.asarray(seconds, float),
            "tokens": np.asarray(tokens, np.int64)}


def compute_store(model, path, name: str, texts: list[str], *, chunk: int = CHUNK, extra: dict | None = None,
                  head=None) -> dict:
    """One store under ``path``: its manifest and digests first, then each input's chunks, each written whole and
    atomically, so a rerun skips every chunk it has (`chunk_ok`). A store holding other texts is refused, never
    overwritten."""
    path = Path(path)
    manifest = store_manifest(name, texts, chunk=chunk, extra=extra)
    mf = path / "manifest.json"
    if mf.is_file():
        if json.loads(mf.read_text(encoding="utf-8")) != manifest:
            raise SystemExit(f"{path} holds another store than this run computes (its manifest differs); move it away "
                             "to compute it again")
    else:
        write_json_atomic(path / "digests.json", [digest(t) for t in texts])
        write_json_atomic(mf, manifest)
    for inp in INPUTS:
        t0, done = time.time(), 0
        starts = list(range(0, len(texts), chunk))
        todo = sum(not chunk_ok(chunk_file(path, inp, i), len(texts[s:s + chunk])) for i, s in enumerate(starts))
        for i, s in enumerate(starts):
            part = texts[s:s + chunk]
            f = chunk_file(path, inp, i)
            if chunk_ok(f, len(part)):
                continue
            arrays = forward_chunk(model, part, prompted=inp == "prompted", head=head)
            save_chunk(f, arrays)
            done += 1
            rate = (time.time() - t0) / done
            say(f"{name}/{inp}: chunk {i + 1}/{len(starts)} ({min(s + chunk, len(texts))}/{len(texts)} texts, "
                f"{1000 * arrays['seconds'].mean():.1f} ms a text, about {rate * (todo - done) / 60:.1f} min left "
                f"for {name}/{inp})")
    return manifest


def zero_shot(model, texts: list[str], *, batch: int = 16, max_new_tokens: int = 3) -> list[str]:
    """The ceiling the pre-registration reports: the same model, adapters off, asked `PROMPT` through its chat
    template with thinking off, greedy, its first words decoded (`parse_answer` reads them)."""
    import torch

    tok, lm = model.tok, model.lm
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    out: list[str] = []
    with model.adapters_off(), torch.no_grad():
        for s in range(0, len(texts), batch):
            chunk = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(text=t)}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
                     for t in texts[s:s + batch]]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
            gen = lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def parse_answer(text) -> str | None:
    """``"yes"``, ``"no"``, or None when the first word is neither."""
    m = re.match(r"\s*([A-Za-z]+)", str(text or ""))
    word = m.group(1).lower() if m else ""
    return word if word in ("yes", "no") else None


A13_NOISE = "a13-dev-noise"


def diag_items(a13_eps=None) -> list[dict]:
    """Reported only, never fitted or cut on: A37a's goals and distractors (v1.2's dev check kept them as v1.1 routes
    them, so a goal is still told) and A1-A3's dev noise lines (amended 2026-10-03: out of the fit and the cut, scored
    and reported; bar 3 lists the ones whose route changes). Each text once. ``a13_eps`` are A1-A3's dev episodes,
    rebuilt when not given."""
    out, seen = [], set()

    def add(source, rid, text):
        text = clean(text)
        if text and text not in seen:
            seen.add(text)
            out.append({"source": source, "id": rid, "text": text})

    for path in ("configs/a37-episodes-dev.jsonl", "configs/a37-episodes-test.jsonl"):
        for ep in R.read_jsonl(ROOT / path):
            add("a37a-goal", f"{ep['id']}:goal", ep["goal"])
            for n, t in enumerate(ep["distractors"], 1):
                add("a37a-distractor", f"{ep['id']}:distractors:{n}", t)
    for ep in (a13_dev() if a13_eps is None else a13_eps):
        for j, ln in enumerate(ep["lines"]):
            if ln["type"] == "noise":
                add(A13_NOISE, f"{ep['id']}:l{j}", ln["text"])
    return out


def a13_texts(eps: list[dict]) -> list[str]:
    return sorted({clean(ln["text"]) for ep in eps for ln in ep["lines"]}
                  | {clean(q["question"]) for ep in eps for q in ep["questions"]})


def bench_prompts() -> tuple[dict | None, dict]:
    """A38's benchmark items as A41 v1.2's gate routed them (`eval_routing.bench_items`: the `datasets` library
    where it is installed, the rows API cached in ``runs/a41-rows/`` otherwise), or None and why not."""
    try:
        items, meta = R.bench_items(fetch=True, cache=ROOT / "runs/a41-rows", seed=0)
    except Exception as exc:  # noqa: BLE001 -- a network failure leaves bar 4 to the score, which builds them again
        return None, {"ran": False, "why": f"{type(exc).__name__}: {exc}"}
    return items, meta


def load_model(checkpoint: str, device: str):
    """The reader's model (its language model, tokenizer and ``adapters_off``), as the system holds it."""
    from jepa.encoder import pick_device
    from jepa.mind.reader import load_reader

    return load_reader(checkpoint, pick_device(device)).model


def latency(seconds) -> dict:
    s = np.asarray(seconds, float)
    if not s.size:
        return {"n": 0}
    return {"n": int(s.size), "median_s": float(np.median(s)), "p95_s": float(np.quantile(s, 0.95)),
            "mean_s": float(s.mean()), "max_s": float(s.max())}


def features_mode(args) -> dict:
    design = design_rows()
    rows = design["rows"]
    want = json.loads(Path(args.rows_json).read_text(encoding="utf-8"))["rows_sha256"]
    if rows_digest(rows) != want:
        raise SystemExit(f"the design rows are not the ones {args.rows_json} counted ({rows_digest(rows)[:12]}... "
                         f"against {want[:12]}...); run --mode rows and commit it first")
    held = read_heldout(args.heldout)
    assert_disjoint(rows, held)
    diag = diag_items()
    eps = read_a13(args.a13_test, want_sha=A13_TEST_SHA256)
    a13 = a13_texts(eps)
    a13_consulted = [t for t in a13 if v12_view(t)["consulted"]]
    items, bench_meta = bench_prompts()
    bench = {"ran": bench_meta.get("ran", False), **({"why": bench_meta["why"]} if "why" in bench_meta else {})}
    bench_consulted: list[str] = []
    if items is not None:
        bench["tasks"] = {}
        for task, its in items.items():
            mine = [clean(it.prompt) for it in its if v12_view(clean(it.prompt))["consulted"]]
            bench["tasks"][task] = {"items": len(its), "consulted": len(mine)}
            bench_consulted += mine
        bench["step1_problems"] = bench_meta.get("step1_problems")
    gates = list(dict.fromkeys(a13_consulted + sorted(set(bench_consulted))))
    sets = {"design": [r["text"] for r in rows], "diag": [d["text"] for d in diag],
            "heldout": [h["text"] for h in held], "gates": gates}
    say(f"texts: design {len(rows)}, diagnostics {len(diag)}, held-out {len(held)}, gates {len(gates)} (A1-A3 test "
        f"{len(a13_consulted)} of {len(a13)} unique texts left to their pieces by v1.2; benchmark items "
        f"{len(bench_consulted)})")
    model = load_model(args.checkpoint, args.device)
    d = int(getattr(model, "d_lm", None) or model.lm.config.hidden_size)
    # What the states are computed in, recorded with every store and carried by the head, which refuses a reader
    # that computes in anything else (`system.load_whole_turn_head_l1`, amended after the audit).
    dtype, device = S.whole_turn_l1_compute(model)
    if dtype is None or device is None:
        raise SystemExit(f"the reader's language model does not say the dtype and device it computes in ({dtype}, "
                         f"{device})")
    compute = {"dtype": dtype, "device": device}
    root = Path(args.out)
    per_text = len(INPUTS) * len(LAYERS) * len(POOLS) * d * 4
    have = sum(f.stat().st_size for f in root.rglob("*.npz")) if root.exists() else 0
    need = sum(len(v) for v in sets.values()) * per_text - have
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if need > 0 and free < 1.1 * need:
        raise SystemExit(f"{root} needs about {need / 2**30:.1f} GB more and the disk has {free / 2**30:.1f} GB free")
    say(f"model loaded, states {d} wide; the stores need about {max(need, 0) / 2**30:.1f} GB more under {root}")
    # One forward of each input before any clock is read, so no message's seconds carry the first call's set-up.
    for inp in INPUTS:
        forward_chunk(model, ["Warm-up."], prompted=inp == "prompted")
    timing_head = WorthScorer()
    timing_head.w, timing_head.b = np.random.default_rng(SEED).normal(size=d), 0.0
    timing_head.mean, timing_head.scale = np.zeros(d), np.ones(d)
    report: dict = {"row": "A41 L1", "mode": "features", "config": vars(args), "prompt": PROMPT,
                    "grid": {"inputs": list(INPUTS), "layers": list(LAYERS), "pools": list(POOLS)},
                    "batch": WHOLE_TURN_L1_BATCH, "max_len": WHOLE_TURN_L1_MAX_LEN, "d": d, **compute,
                    "rows_sha256": want, "a13_test": {"path": args.a13_test, "sha256": A13_TEST_SHA256,
                                                     "episodes": len(eps), "unique": len(a13),
                                                     "consulted": len(a13_consulted)},
                    "bench": bench, "heldout": {"path": args.heldout, "sha256": HELDOUT_SHA256, "n": len(held)},
                    "diag": dict(Counter(x["source"] for x in diag)), "stores": {}}
    for name in ("design", "diag", "heldout", "gates"):
        extra = {**({"rows_sha256": want} if name == "design" else {}), **compute}
        manifest = compute_store(model, root / name, name, sets[name], chunk=args.chunk, extra=extra,
                                 head=timing_head if name == "heldout" else None)
        store = open_store(root / name, want=name)
        entry = {"n": manifest["n"], "digests_sha256": manifest["digests_sha256"], "path": str(root / name)}
        for inp in INPUTS:
            secs, toks = read_seconds(store, inp), read_column(store, inp, "tokens")
            entry[inp] = {"seconds": float(np.sum(secs)), "ms_per_text": 1000 * float(np.mean(secs)) if len(secs) else None,
                          "truncated": int(np.sum(toks > WHOLE_TURN_L1_MAX_LEN)),
                          "max_tokens": int(np.max(toks)) if len(toks) else 0}
        report["stores"][name] = entry
        if name == "heldout":
            # Bar 5's measure: one message's forward plus a head's arithmetic, per input.
            report["latency"] = {inp: latency(read_seconds(store, inp)) for inp in INPUTS}
            ceiling_path = root / name / "ceiling.json"
            ceiling = json.loads(ceiling_path.read_text(encoding="utf-8")) if ceiling_path.is_file() else None
            if ceiling is None or ceiling.get("digests") != store["digests"]:
                answers = zero_shot(model, sets[name])
                ceiling = {"digests": store["digests"], "answers": answers,
                           "parsed": [parse_answer(a) for a in answers], "prompt": PROMPT}
                write_json_atomic(ceiling_path, ceiling)
            report["ceiling"] = {"n": len(ceiling["parsed"]), "unparsed": sum(p is None for p in ceiling["parsed"]),
                                 "how": "greedy, 3 new tokens, adapters off, chat template, thinking off; the first "
                                        "word read as yes or no (per-cell rates are the score's)"}
        say(f"{name}: done ({entry['n']} texts)")
    torch = sys.modules.get("torch")  # imported by the model's loading; the peak is the card's, when there is one
    if torch is not None and torch.cuda.is_available():
        report["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    report["seconds"] = time.time() - START
    return report


# --------------------------------------------------------------------------------------------------------------------
# --mode fit (CPU)
# --------------------------------------------------------------------------------------------------------------------

def fit_mode(args, design: dict | None = None) -> dict:
    """The configuration chosen by cross-validation on design data, the head fitted and cut on every design row and
    saved, and the diagnostics read at it. ``design`` is `design_rows`'s, computed here by default."""
    store = open_store(args.design_store, want="design")
    design = design_rows() if design is None else design
    rows = design["rows"]
    if rows_digest(rows) != store.get("rows_sha256") or [digest(r["text"]) for r in rows] != store["digests"]:
        raise SystemExit(f"{args.design_store} holds the features of other design rows than these")
    y = np.array([r["whole"] for r in rows], bool)
    consulted = np.array([v12_view(r["text"])["consulted"] for r in rows], bool)
    groups = [r["group"] for r in rows]
    folds = assign_folds(groups, args.folds)
    say(f"{len(rows)} design rows ({int(y.sum())} whole, {int((~y).sum())} not; v1.2 leaves {int((consulted & y).sum())} "
        f"whole and {int((consulted & ~y).sum())} not to their pieces); folds {folds}")
    configs = {}
    for inp in INPUTS:
        for layer in LAYERS:
            for how in POOLS:
                name = config_name(inp, layer, how)
                configs[name] = cross_validate(read_config(store, name), y, consulted, groups, folds, seed=args.seed)
                c = configs[name]
                say(f"{name}: recall {num(c['recall'])} ({c['hits']}/{c['consulted_positives']}), negatives moved "
                    f"{c['negative_changes']}, AUROC {num(c['auroc_consulted'])}")
    pick = choose(configs)
    # The head carries what its feature was computed in, and the system refuses a reader that computes otherwise.
    if not (store.get("dtype") and store.get("device")):
        raise SystemExit(f"{args.design_store} records no dtype and device its features were computed in")
    head, final = final_head(read_config(store, pick), y, consulted, config=pick, seed=args.seed,
                             meta={"rows_sha256": store["rows_sha256"], "design_digests_sha256": store["digests_sha256"],
                                   "checkpoint": args.checkpoint, "folds": args.folds, "seed": args.seed,
                                   "dtype": store["dtype"], "device": store["device"]})
    head_path = Path(args.head)
    head_path.parent.mkdir(parents=True, exist_ok=True)
    head.save(head_path)
    sha = hashlib.sha256(head_path.read_bytes()).hexdigest()
    s = predict_each(head, read_config(store, pick))
    fired = consulted & (s >= final["cut"])
    by_source = {}
    for src in dict.fromkeys(r["source"] for r in rows):
        m = np.array([r["source"] == src for r in rows])
        by_source[src] = {"whole": int((m & y).sum()), "whole_consulted": int((m & y & consulted).sum()),
                          "whole_fired": int((m & y & fired).sum()), "not": int((m & ~y).sum()),
                          "not_consulted": int((m & ~y & consulted).sum()), "not_fired": int((m & ~y & fired).sum())}
    report = {"row": "A41 L1", "mode": "fit", "config": vars(args), "prompt": PROMPT, "l2": L2,
              "rule": "the lowest cut at which no A1-A3 dev line and no negative design line changes route against "
                      "v1.2 (a line changes only where v1.2 leaves it to its pieces and the score is at or above the cut)",
              "choose_by": "cross-validated recall of the positives v1.2 leaves to their pieces, each fold cut by the "
                           "rule on its training rows; ties to fewer negatives moved, then AUROC, then the name",
              "rows": {"n": len(rows), "whole": int(y.sum()), "not": int((~y).sum()),
                       "consulted_whole": int((consulted & y).sum()), "consulted_not": int((consulted & ~y).sum()),
                       "rows_sha256": store["rows_sha256"]},
              "folds": folds, "configs": configs, "pick": pick, "final": final, "by_source": by_source,
              "head": {"path": str(head_path), "sha256": sha, "config": pick, "cut": final["cut"]},
              "heldout_read": False}
    if Path(args.diag_store).is_dir():
        report["diag"] = diag_report(open_store(args.diag_store, want="diag"), head, final["cut"])
    return report


def diag_report(store: dict, head, cut: float) -> dict:
    """Per diagnostic source, how many lines v1.2 leaves to their pieces and how many of those the head sends whole
    (for A1-A3's noise lines, the route changes bar 3 reports), and how many the head would fire on wherever it were
    read (``fired_if_read``). Reported only."""
    items = diag_items()
    if [digest(d["text"]) for d in items] != store["digests"]:
        raise SystemExit(f"{store['path']} holds other diagnostic lines than these")
    s = predict_each(head, read_config(store, head.meta["config"]))
    out: dict = {}
    for d, score in zip(items, s):
        entry = out.setdefault(d["source"], {"n": 0, "consulted": 0, "fired": 0, "fired_if_read": 0})
        entry["n"] += 1
        entry["fired_if_read"] += int(score >= cut)
        if v12_view(d["text"])["consulted"]:
            entry["consulted"] += 1
            entry["fired"] += int(score >= cut)
    return out


# --------------------------------------------------------------------------------------------------------------------
# --mode fit-curve (CPU, design data only): the trade-off the fit's review asked for
# --------------------------------------------------------------------------------------------------------------------
# The fit's review (`docs/plan/endgame.md`, "A41 L1's fit reviewed 2026-10-03: the held-out score is HELD"): under the
# fit's grouped cross-validation the pick moved 332 of 1,794 (18.5 %) negatives from sources it had not trained on,
# because the registered cut, one step above the highest training negative, does not bound moves on new text. This
# mode reads the same folds, at cuts set from each fold's own training scores for a target share of moved negatives,
# with and without a first-person guard, and never opens the held-out or gates stores.

# The first-person guard: the head may not fire on a message that names the user in the first person (as a word)
# unless it also asks the assistant for something.
FIRST_PERSON_WORDS = frozenset("i i'm im i've ive i'd i'll me my mine myself we we're we've we'd we'll us our ours "
                               "ourselves".split())
_GUARD_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
# A request put to the assistant in the second person: "can/could/would/will you", "please", "I'd like you to", "you
# could ...", "would you mind".
_ASKS_ASSISTANT = re.compile(
    r"\b(?:can|could|would|will|won't|wouldn't|couldn't|can't)\s+(?:you|u|ya)\b|\b(?:please|pls|plz|kindly)\b"
    r"|\b(?:want|need|like|love)\s+(?:you|u)\s+to\b|\b(?:you|u)\s+(?:could|can|should|might|must|need\s+to|have\s+to)\b"
    r"|\b(?:do|would)\s+(?:you|u)\s+mind\b", re.I)
# ...or a sentence that opens, after politeness and "you" (`system.REQUEST_LEAD`), with a verb of a task: the request
# verbs, the task verbs and the text verbs the word rules read ("Give me ...", "you write the intro", "Carry on with
# my essay.").
_GUARD_LEAD = REQUEST_LEAD | frozenset("pls plz kindly hey hi hello right alright great next first then".split())
_GUARD_VERBS = REQUEST_VERBS | TASK_VERBS | TEXT_VERBS | frozenset({"carry"})


def guard_words(text) -> list[str]:
    return _GUARD_WORD.findall(str(text).lower().replace("’", "'"))


_CLAUSE = re.compile(r"[.!?;\n]+")


def asks_assistant(text) -> bool:
    """Does the message ask the assistant for something: a second-person request (`_ASKS_ASSISTANT`) or a clause that
    opens with a task verb after politeness (`_GUARD_LEAD`, `_GUARD_VERBS`)? Clauses are cut at sentence punctuation
    whatever the case after it, so casual text ("... friday off. keep it short") is read as written."""
    if _ASKS_ASSISTANT.search(str(text)):
        return True
    for piece in _CLAUSE.split(str(text)):
        said = guard_words(piece)
        at = 0
        while at < len(said) and said[at] in _GUARD_LEAD:
            at += 1
        if at < len(said) and said[at] in _GUARD_VERBS:
            return True
    return False


def first_person_guard(text) -> bool:
    """True when the head may not fire on ``text``: it has a first-person subject or possessive (`FIRST_PERSON_WORDS`,
    as a word) and asks the assistant for nothing (`asks_assistant`). One pure function, applied the same way to every
    line the curve reads."""
    return any(w in FIRST_PERSON_WORDS for w in guard_words(text)) and not asks_assistant(text)


# The statement-only variant (asked after the strict guard blocked 191 of the 409 positives, most of them questions
# about a task): a question is never blocked. A message is a question when it has a "?" anywhere or opens -- after a
# greeting or a filler -- with a question word or an auxiliary (casual spellings too: "whats", "cant").
QUESTION_STARTS = frozenset("how what why when where which who whose can could would will should shall may is are am "
                            "was were do does did have has".split())
_CASUAL_QUESTION_STARTS = frozenset("whats hows wheres whos whens whys cant couldnt wouldnt wont shouldnt isnt arent "
                                    "wasnt werent dont doesnt didnt havent hasnt".split())
_OPENING_FILLERS = frozenset("ok okay so hey hi hello um uh erm hmm well right alright oh and but also btw anyway quick q "
                             "yo".split())


def is_declarative(text) -> bool:
    """No "?" anywhere, and the first word after any greeting or filler (`_OPENING_FILLERS`) is not a question word
    or an auxiliary (`QUESTION_STARTS`, with its contractions and casual spellings)."""
    if "?" in str(text):
        return False
    said = guard_words(text)
    at = 0
    while at < len(said) and said[at] in _OPENING_FILLERS:
        at += 1
    if at == len(said):
        return True
    first = said[at]
    return first.split("'")[0] not in QUESTION_STARTS and first not in _CASUAL_QUESTION_STARTS


def statement_guard(text) -> bool:
    """The statement-only first-person guard: True when the head may not fire on ``text`` -- a declarative message
    (`is_declarative`) with a first-person subject or possessive that asks the assistant for nothing (as
    `first_person_guard`). "I need to write thank-you cards for ..." is blocked; "how do i fix ..." and "can you ..."
    are left to the head."""
    return is_declarative(text) and first_person_guard(text)


# The settings the curve reads: no guard, the strict one, the statement-only one.
CURVE_GUARDS = {"none": None, "strict": first_person_guard, "statement": statement_guard}


def cut_at_rate(scores, rate: float, *, n: int | None = None) -> float:
    """The lowest cut at which at most ``rate`` of ``n`` negatives fire (a score at or above the cut fires).
    ``scores`` are those of the negatives that can fire; ``n``, all of them, by default as many as there are scores (a
    guard's blocked negatives never fire and still count). One float step above the (m+1)-th highest score, ``m =
    floor(rate * n)``; 0.0 when all of them may fire. At ``rate`` 0 it is the registered rule's cut (`l1_cut`)."""
    s = np.sort(np.asarray(scores, float))[::-1]
    n = s.size if n is None else int(n)
    m = int(np.floor(rate * n + 1e-9))
    if m >= s.size:
        return 0.0
    return float(np.nextafter(s[m], np.inf))


def fold_cuts(s_train, *, y, consulted, a13, allowed, rates=CURVE_RATES) -> dict:
    """One fold's cuts, each set on that fold's own training scores (in sample), never its held-out rows: the
    registered rule (one step above the highest negative the head could move, A1-A3's included); and, for each target
    rate, the lowest cut at which at most that share of the consulted non-A1-A3 training negatives move
    (`cut_at_rate`; ``quantile``), floored one step above the highest A1-A3 negative that could move (``a13_floor``),
    because bar 3 still holds A1-A3's lines at 0 changes (``cut``). ``allowed`` is where the head may fire at all (the
    guard's complement, or everywhere)."""
    y, consulted, a13, allowed = (np.asarray(v, bool) for v in (y, consulted, a13, allowed))
    s = np.asarray(s_train, float)
    a13_floor = l1_cut(s, consulted & allowed & a13, ~y)
    pool = consulted & ~y & ~a13
    out = {"registered": l1_cut(s, consulted & allowed, ~y), "a13_floor": a13_floor, "rates": {}}
    for rate in rates:
        q = cut_at_rate(s[pool & allowed], rate, n=int(pool.sum()))
        out["rates"][rate] = {"quantile": q, "cut": max(q, a13_floor)}
    return out


def fired_at(s, cut: float, *, consulted, allowed) -> np.ndarray:
    """Where the head moves a line at ``cut``: v1.2 leaves it to its pieces, the guard (if any) allows it, and its
    score is at or above the cut."""
    return np.asarray(consulted, bool) & np.asarray(allowed, bool) & (np.asarray(s, float) >= cut)


def pooled(folds: list[dict], cut_of, *, y, consulted, allowed) -> dict:
    """Recall of the consulted positives and the share of consulted negatives moved, on the held-out folds pooled, each
    fold at its own cut (``cut_of(fold)``), and every held-out row's firing (``fired``, row order)."""
    y, consulted, allowed = (np.asarray(v, bool) for v in (y, consulted, allowed))
    fired = np.zeros(len(y), bool)
    for f in folds:
        test = f["test"]
        fired[test] = fired_at(f["s_test"], cut_of(f), consulted=consulted[test], allowed=allowed[test])
    held = np.zeros(len(y), bool)
    for f in folds:
        held |= f["test"]
    pos, neg = held & consulted & y, held & consulted & ~y
    hits, moved = int((fired & pos).sum()), int((fired & neg).sum())
    return {"recall": hits / int(pos.sum()) if pos.any() else None, "hits": hits, "positives": int(pos.sum()),
            "rate": moved / int(neg.sum()) if neg.any() else None, "moved": moved, "negatives": int(neg.sum()),
            "fired": fired}


def by_source(fired, sources, *, y, consulted, held) -> dict:
    """Per source, the held-out positives and negatives v1.2 leaves to their pieces and how many of each moved."""
    out: dict = {}
    for src in dict.fromkeys(np.asarray(sources)[np.asarray(held, bool)]):
        m = (np.asarray(sources) == src) & np.asarray(held, bool) & np.asarray(consulted, bool)
        out[str(src)] = {"whole": int((m & y).sum()), "hits": int((m & y & fired).sum()),
                         "not": int((m & ~y).sum()), "moved": int((m & ~y & fired).sum())}
    return out


def diag_moved(folds: list[dict], cut_of, diag: dict | None) -> dict | None:
    """The diagnostic lines (A1-A3's dev noise, A37a's goals and distractors) each fold's head moves at its cut, per
    source, averaged over the folds: no fold trained on them, so each fold's count is an unseen-source count."""
    if diag is None:
        return None
    out: dict = {}
    for src in dict.fromkeys(diag["sources"]):
        m = diag["sources"] == src
        counts = [int((fired_at(f["s_diag"], cut_of(f), consulted=diag["consulted"], allowed=diag["allowed"])
                       & m).sum()) for f in folds]
        out[str(src)] = {"n": int(m.sum()), "consulted": int((m & diag["consulted"]).sum()),
                         "moved_mean": float(np.mean(counts)), "moved_by_fold": counts}
    return out


def curve_config(folds: list[dict], *, y, consulted, a13, guards: dict, sources, diag=None) -> dict:
    """One configuration's curve over its folds (each ``{"train", "test", "s_train", "s_test"}``, masks over the rows,
    and ``s_diag``), for each guard setting (``guards``: the setting's name and where it blocks the head, None for no
    guard): the registered rule's cut, per source, and, with no guard, what each guard alone would change at that same
    cut; then each target rate's pooled recall and achieved held-out rate."""
    y, consulted, a13 = (np.asarray(v, bool) for v in (y, consulted, a13))
    held = np.zeros(len(y), bool)
    for f in folds:
        held |= f["test"]
    out: dict = {}
    for setting, blocked in guards.items():
        allowed = np.ones(len(y), bool) if blocked is None else ~np.asarray(blocked, bool)
        dg = None if diag is None else {**diag, "allowed": np.ones(len(diag["sources"]), bool) if blocked is None
                                        else ~diag["guards"][setting]}
        for f in folds:
            tr = f["train"]
            f[setting] = fold_cuts(f["s_train"], y=y[tr], consulted=consulted[tr], a13=a13[tr], allowed=allowed[tr])
        reg = pooled(folds, lambda f: f[setting]["registered"], y=y, consulted=consulted, allowed=allowed)
        entry = {"registered": {**{k: v for k, v in reg.items() if k != "fired"},
                                "cuts": [f[setting]["registered"] for f in folds],
                                "by_source": by_source(reg["fired"], sources, y=y, consulted=consulted, held=held),
                                "diag": diag_moved(folds, lambda f: f[setting]["registered"], dg)},
                 "rates": {}}
        if blocked is None:
            # Each guard's own effect at this same cut: the hits it would block and the moves it would save.
            entry["registered"]["guard_effect"] = {
                g: {src: {"hits_blocked": int((reg["fired"] & np.asarray(b, bool) & y & (sources == src)).sum()),
                          "moves_saved": int((reg["fired"] & np.asarray(b, bool) & ~y & (sources == src)).sum())}
                    for src in entry["registered"]["by_source"]}
                for g, b in guards.items() if b is not None}
        for rate in CURVE_RATES:
            got = pooled(folds, lambda f: f[setting]["rates"][rate]["cut"], y=y, consulted=consulted, allowed=allowed)
            bare = pooled(folds, lambda f: f[setting]["rates"][rate]["quantile"], y=y, consulted=consulted,
                          allowed=allowed)
            entry["rates"][f"{rate:g}"] = {
                "target": rate, "recall": got["recall"], "hits": got["hits"], "achieved_rate": got["rate"],
                "moved": got["moved"], "cuts": [f[setting]["rates"][rate]["cut"] for f in folds],
                "a13_floor_binds": sum(f[setting]["rates"][rate]["cut"] > f[setting]["rates"][rate]["quantile"]
                                       for f in folds),
                "without_a13_floor": {"recall": bare["recall"], "achieved_rate": bare["rate"]},
                "by_source": by_source(got["fired"], sources, y=y, consulted=consulted, held=held),
                "diag": diag_moved(folds, lambda f: f[setting]["rates"][rate]["cut"], dg)}
        out[setting] = entry
    return out


def curve_best(configs: dict, *, rate: float = CURVE_BEST_RATE) -> dict:
    """The configuration, guard setting and target with the highest cross-validated recall among those whose achieved
    held-out move rate is at most ``rate`` (ties to the lower rate, then the name), and whether its recall reaches
    `CURVE_RECALL`; beside it the best at the ``rate`` target itself, whatever it achieved."""
    entries = [(name, setting, key, e) for name, c in configs.items() for setting in CURVE_GUARDS
               for key, e in c[setting]["rates"].items()]

    def pick(cands):
        if not cands:
            return None
        name, setting, key, e = max(cands, key=lambda t: (t[3]["recall"] or 0.0, -(t[3]["achieved_rate"] or 0.0),
                                                          t[0], t[1]))
        return {"config": name, "guard": setting, "target": e["target"], "recall": e["recall"],
                "achieved_rate": e["achieved_rate"], "reaches": bool((e["recall"] or 0.0) >= CURVE_RECALL)}

    held_to = [t for t in entries if t[3]["achieved_rate"] is not None and t[3]["achieved_rate"] <= rate + 1e-12]
    best = pick(held_to) or {"config": None, "reaches": False}
    best["rule"] = (f"the highest CV recall among (configuration, guard setting of {', '.join(CURVE_GUARDS)}, target) "
                    f"whose achieved held-out move rate is <= {rate:g}; reaches = recall >= {CURVE_RECALL}")
    return {"best": best, "best_at_target": pick([t for t in entries if t[3]["target"] == rate])}


def cv_setup(args, design: dict | None = None) -> SimpleNamespace:
    """What fit-curve and fit-bound read before any fit, the same way: the design store, its rows checked against it,
    the classes, v1.2's consults, the groups, A1-A3's rows, the sources, each guard's blocks, the fit's folds, the
    diagnostic store and its lines, and the fit's artefact. Only the design and diagnostic stores are opened."""
    store = open_store(args.design_store, want="design")
    design = design_rows() if design is None else design
    rows = design["rows"]
    if rows_digest(rows) != store.get("rows_sha256") or [digest(r["text"]) for r in rows] != store["digests"]:
        raise SystemExit(f"{args.design_store} holds the features of other design rows than these")
    y = np.array([r["whole"] for r in rows], bool)
    consulted = np.array([v12_view(r["text"])["consulted"] for r in rows], bool)
    groups = [r["group"] for r in rows]
    a13 = np.array([g == A13_GROUP for g in groups])
    guards = {g: None if fn is None else np.array([fn(r["text"]) for r in rows], bool) for g, fn in CURVE_GUARDS.items()}
    folds = assign_folds(groups, args.folds)
    diag, dstore = None, None
    if Path(args.diag_store).is_dir():
        dstore = open_store(args.diag_store, want="diag")
        items = diag_items()
        if [digest(d["text"]) for d in items] != dstore["digests"]:
            raise SystemExit(f"{args.diag_store} holds other diagnostic lines than these")
        diag = {"sources": np.array([d["source"] for d in items]),
                "consulted": np.array([v12_view(d["text"])["consulted"] for d in items], bool),
                "guards": {g: np.array([fn(d["text"]) for d in items], bool) for g, fn in CURVE_GUARDS.items()
                           if fn is not None}}
    fit = json.loads(Path(args.fit_json).read_text(encoding="utf-8")) if Path(args.fit_json).is_file() else None
    blocks = {g: {"whole": int((b & y & consulted).sum()), "not_a13": int((b & ~y & consulted & ~a13).sum()),
                  "a13": int((b & a13 & consulted).sum())} for g, b in guards.items() if b is not None}
    say(f"{len(rows)} design rows; folds {folds}; of {int((y & consulted).sum())} positives and "
        f"{int((~y & consulted & ~a13).sum())} non-A1-A3 negatives v1.2 leaves to their pieces the guards block "
        f"{blocks}")
    return SimpleNamespace(store=store, rows=rows, y=y, consulted=consulted, groups=groups, a13=a13,
                           sources=np.array([r["source"] for r in rows]), guards=guards, folds=folds,
                           fold_of=np.array([folds.get(g, -1) for g in groups]), diag=diag, dstore=dstore, fit=fit,
                           blocks=blocks)


def cv_folds(setup: SimpleNamespace, name: str, *, seed: int) -> list[dict]:
    """One configuration's grouped-CV fold models, fitted exactly as the fit's `cross_validate` fits them (the same
    folds, l2 and seed; A1-A3's dev lines in every fold's training), with each fold's training, held-out and
    diagnostic scores."""
    x = read_config(setup.store, name)
    xd = None if setup.dstore is None else read_config(setup.dstore, name)
    out = []
    for i, k in enumerate(sorted(set(setup.folds.values()))):
        test = setup.fold_of == k
        train = ~test
        head = WorthScorer().fit(x[train], setup.y[train], l2=L2, seed=seed)
        out.append({"i": i, "train": train, "test": test, "s_train": head.predict(x[train]),
                    "s_test": head.predict(x[test]), "s_diag": None if xd is None else head.predict(xd)})
    return out


def grid_names() -> list[str]:
    return [config_name(inp, layer, how) for inp in INPUTS for layer in LAYERS for how in POOLS]


def curve_mode(args, design: dict | None = None) -> dict:
    """``--mode fit-curve``: the fit's grouped cross-validation, read at cuts set for a target share of moved
    negatives, with and without the first-person guard. Reads the design and diagnostic stores only."""
    setup = cv_setup(args, design)
    y, consulted, a13, guards, sources = setup.y, setup.consulted, setup.a13, setup.guards, setup.sources
    rows, folds, fit, blocks = setup.rows, setup.folds, setup.fit, setup.blocks
    configs: dict = {}
    for name in grid_names():
        fold_rows = cv_folds(setup, name, seed=args.seed)
        c = configs[name] = curve_config(fold_rows, y=y, consulted=consulted, a13=a13, guards=guards, sources=sources,
                                         diag=setup.diag)
        if fit is not None and name in fit.get("configs", {}):
            reg, was = c["none"]["registered"], fit["configs"][name]
            c["reproduces_fit"] = bool(reg["hits"] == was["hits"] and reg["moved"] == was["negative_changes"]
                                       and reg["cuts"] == was["cuts"])
        at = "; ".join(f"{g} {num(c[g]['rates'][f'{CURVE_BEST_RATE:g}']['recall'])} (achieved "
                       f"{num(c[g]['rates'][f'{CURVE_BEST_RATE:g}']['achieved_rate'])})" for g in CURVE_GUARDS)
        say(f"{name}: registered cut recall {num(c['none']['registered']['recall'])}, moves "
            f"{num(c['none']['registered']['rate'])}; at the {CURVE_BEST_RATE:g} target: {at}")
    report = {"row": "A41 L1", "mode": "fit-curve", "config": vars(args), "l2": L2, "seed": args.seed,
              "folds": folds, "folds_match_fit": None if fit is None else folds == fit.get("folds"),
              "rates": list(CURVE_RATES),
              "rate_is": "moved / consulted non-A1-A3 negatives of the held-out folds, pooled; each fold's cut set from "
                         "its own training scores (in sample), floored so no A1-A3 line that could move does",
              "guards": {"none": "the head may fire on any message v1.2 leaves to its pieces",
                         "strict": "first_person_guard: not on a message with a first-person subject or possessive (as "
                                   "a word) that asks the assistant for nothing (a second-person request, please, or a "
                                   "clause opening with a task verb)",
                         "statement": "statement_guard: the strict guard on declarative messages only (no '?', and no "
                                      "question word or auxiliary first); a question is left to the head"},
              "rows": {"n": len(rows), "consulted_whole": int((y & consulted).sum()),
                       "consulted_not_a13": int((~y & consulted & ~a13).sum()),
                       "a13_consulted": int((a13 & consulted).sum()), "guard_blocks": blocks},
              "configs": configs, **curve_best(configs), "heldout_read": False, "gates_read": False}
    return report


def curve_md(report: dict) -> str:
    """The curve's table: per configuration, recall at each registered target (1, 2, 5 %) with the rate it achieved,
    guard off and on, and the registered cut's own numbers."""
    shown = ("0.01", "0.02", "0.05")
    blocks = "; ".join(f"{g} blocks {v['whole']} of those positives and {v['not_a13']} of those negatives"
                       for g, v in report["rows"]["guard_blocks"].items())
    lines = ["# A41 L1: the fit's trade-off curve (design data only)", "",
             f"{report['rows']['n']} design rows; grouped 5-fold CV as the fit ran it. Recall of the "
             f"{report['rows']['consulted_whole']} positives v1.2 leaves to their pieces, at cuts set from each fold's "
             f"training scores for a target share of moved unseen-source negatives "
             f"(of {report['rows']['consulted_not_a13']}), with the rate each achieved held out. Guards: {blocks}.", "",
             "| configuration | guard | registered cut: recall / moved | " + " | ".join(f"target {t}" for t in shown)
             + " |", "|---|---|---|" + "---|" * len(shown)]
    for name, c in report["configs"].items():
        for setting in CURVE_GUARDS:
            reg = c[setting]["registered"]
            cells = [f"{num(c[setting]['rates'][t]['recall'])} ({num(c[setting]['rates'][t]['achieved_rate'])})"
                     for t in shown]
            lines.append(f"| {name} | {setting} | {num(reg['recall'])} / {num(reg['rate'])} | " + " | ".join(cells)
                         + " |")
    b = report["best"]
    lines += ["", f"**Best at <= {CURVE_BEST_RATE:g} unseen-source moves (achieved):** "
                  + (f"{b['config']}, guard {b['guard']}, target {b['target']:g}: recall {num(b['recall'])} at "
                     f"{num(b['achieved_rate'])}; reaches {CURVE_RECALL}: {b['reaches']}."
                     if b.get("config") else "none holds it.")]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------------
# --mode fit-bound (CPU, design data only): an optimistic upper bound
# --------------------------------------------------------------------------------------------------------------------
# A read-only check of fit-curve found that its cuts, set from training scores, are never stricter than the registered
# cut, so the stricter cuts where a <= 2 % rate could exist were never read. This mode reads them with an oracle: the
# cut is chosen on the pooled out-of-fold scores of the held-out folds themselves, so what it reports is an upper
# bound on what any cut set without those folds could hold. If even the bound misses recall 0.85 at <= 2 %, no cut
# rule does.
BOUND_RATES = (0.01, 0.02, 0.05)
# A33's self questions: the product's self route claims them before L1 reads them (amendment rule 3), so as negatives
# they overstate L1's misfires; the bound is read with and without them.
A33_SOURCES = ("a33-independent", "a33v3-train", "a33v3-test")
BOUND_NOTE = ("an optimistic upper bound: each cut is chosen on the pooled out-of-fold scores of the held-out folds "
              "themselves, so no rule that sets its cut without them can do better than this")


def oracle_cut(neg_scores, neg_floors, rate: float, *, n: int) -> float:
    """The lowest single cut ``c`` at which at most ``rate`` of ``n`` negatives move, each negative read at
    ``max(c, its fold's A1-A3 floor)``: a negative under its own floor never moves, so it is `cut_at_rate` over those
    that clear theirs (``n`` counts all of them, a guard's blocked ones included)."""
    s, fl = np.asarray(neg_scores, float), np.asarray(neg_floors, float)
    return cut_at_rate(s[s >= fl], rate, n=n)


def bound_config(folds: list[dict], *, y, consulted, a13, guards: dict, sources, without, diag=None) -> dict:
    """One configuration's bound: the out-of-fold scores of the held-out folds, pooled, read at the oracle cut for each
    target share of moved consulted negatives, each fold floored (as fit-curve floors it) one step above the highest
    A1-A3 training negative its head could move; per guard setting (``guards``), over all the negatives (``all``) and
    without the rows ``without`` marks (``without_a33``: out of the rate's numerator and denominator alike)."""
    y, consulted, a13 = (np.asarray(v, bool) for v in (y, consulted, a13))
    n = len(y)
    held, s_oof, fold_ix = np.zeros(n, bool), np.full(n, np.nan), np.full(n, -1)
    for i, f in enumerate(folds):
        f["i"] = i
        held |= f["test"]
        s_oof[f["test"]] = f["s_test"]
        fold_ix[f["test"]] = i
    pos = held & consulted & y
    out: dict = {}
    for negset, excl in (("all", np.zeros(n, bool)), ("without_a33", np.asarray(without, bool))):
        neg = held & consulted & ~y & ~excl
        for setting, blocked in guards.items():
            allowed = np.ones(n, bool) if blocked is None else ~np.asarray(blocked, bool)
            dg = None if diag is None else {**diag, "allowed": np.ones(len(diag["sources"]), bool) if blocked is None
                                            else ~diag["guards"][setting]}
            floors = [l1_cut(f["s_train"], consulted[f["train"]] & allowed[f["train"]] & a13[f["train"]],
                             ~y[f["train"]]) for f in folds]
            row_floor = np.full(n, np.inf)
            row_floor[held] = np.asarray(floors)[fold_ix[held]]
            can = neg & allowed
            entry = {"negatives": int(neg.sum()), "positives": int(pos.sum()), "a13_floors": floors, "rates": {}}
            for rate in BOUND_RATES:
                c = oracle_cut(s_oof[can], row_floor[can], rate, n=int(neg.sum()))
                cuts = [max(c, fl) for fl in floors]
                fired = held & consulted & allowed & (s_oof >= np.maximum(c, row_floor))
                hits, moved = int((fired & pos).sum()), int((fired & neg).sum())
                entry["rates"][f"{rate:g}"] = {
                    "target": rate, "cut": c, "cuts_by_fold": cuts, "a13_floor_binds": sum(fl > c for fl in floors),
                    "recall": hits / int(pos.sum()) if pos.any() else None, "hits": hits, "moved": moved,
                    "rate": moved / int(neg.sum()) if neg.any() else None,
                    "by_source": by_source(fired, sources, y=y, consulted=consulted, held=held),
                    "diag": diag_moved(folds, lambda f, cuts=cuts: cuts[f["i"]], dg)}
            out[f"{negset}/{setting}"] = entry
    return out


def bound_best(configs: dict, *, rate: float = CURVE_BEST_RATE) -> dict:
    """The highest recall at the ``rate`` oracle cut over every configuration and setting, and whether it reaches
    `CURVE_RECALL` -- an upper bound (`BOUND_NOTE`)."""
    key = f"{rate:g}"
    entries = [(name, setting, s["rates"][key]) for name, c in configs.items() for setting, s in c["bound"].items()]
    name, setting, e = max(entries, key=lambda t: (t[2]["recall"] or 0.0, -(t[2]["rate"] or 0.0), t[0], t[1]))
    return {"config": name, "setting": setting, "target": rate, "cut": e["cut"], "recall": e["recall"],
            "rate": e["rate"], "reaches": bool((e["recall"] or 0.0) >= CURVE_RECALL), "note": BOUND_NOTE}


def bound_mode(args, design: dict | None = None) -> dict:
    """``--mode fit-bound``: the oracle bound on the fit's grouped cross-validation (`bound_config`), every
    configuration, with and without A33's self questions among the negatives, with no guard, the strict guard and the
    statement-only one. Reads the design and diagnostic stores only."""
    setup = cv_setup(args, design)
    y, consulted = setup.y, setup.consulted
    without = np.isin(setup.sources, A33_SOURCES)
    configs: dict = {}
    for name in grid_names():
        folds = cv_folds(setup, name, seed=args.seed)
        c = configs[name] = {"bound": bound_config(folds, y=y, consulted=consulted, a13=setup.a13, guards=setup.guards,
                                                   sources=setup.sources, without=without, diag=setup.diag)}
        if setup.fit is not None and name in setup.fit.get("configs", {}):
            # The folds are the fit's: at the registered cut they give its hits, moves and cuts.
            for f in folds:
                f["registered"] = l1_cut(f["s_train"], consulted[f["train"]], ~y[f["train"]])
            reg = pooled(folds, lambda f: f["registered"], y=y, consulted=consulted, allowed=np.ones(len(y), bool))
            was = setup.fit["configs"][name]
            c["reproduces_fit"] = bool(reg["hits"] == was["hits"] and reg["moved"] == was["negative_changes"]
                                       and [f["registered"] for f in folds] == was["cuts"])
        at = "; ".join(f"{s} {num(e['rates'][f'{CURVE_BEST_RATE:g}']['recall'])}" for s, e in c["bound"].items())
        say(f"{name}: recall at the {CURVE_BEST_RATE:g} oracle cut: {at}")
    return {"row": "A41 L1", "mode": "fit-bound", "config": vars(args), "l2": L2, "seed": args.seed,
            "note": BOUND_NOTE, "folds": setup.folds,
            "folds_match_fit": None if setup.fit is None else setup.folds == setup.fit.get("folds"),
            "rates": list(BOUND_RATES),
            "rate_is": "moved / consulted negatives of the held-out folds, pooled (non-A1-A3; 'without_a33' leaves "
                       "A33's self questions out of both); one oracle cut over the pooled out-of-fold scores, each fold "
                       "floored one step above the highest A1-A3 training negative its head could move",
            "settings": {"all": "every consulted non-A1-A3 negative", "without_a33": f"less {', '.join(A33_SOURCES)}",
                         "none": "no guard", "strict": "first_person_guard", "statement": "statement_guard"},
            "rows": {"n": len(setup.rows), "consulted_whole": int((y & consulted).sum()),
                     "consulted_not_a13": int((~y & consulted & ~setup.a13).sum()),
                     "consulted_a33": int((~y & consulted & without).sum()), "guard_blocks": setup.blocks},
            "configs": configs, "bound_best": bound_best(configs), "heldout_read": False, "gates_read": False}


def bound_md(report: dict) -> str:
    """The bound's table: per configuration and setting, recall at the 1, 2 and 5 % oracle cuts."""
    shown = [f"{r:g}" for r in BOUND_RATES]
    lines = ["# A41 L1: an optimistic bound on the fit's trade-off (design data only)", "",
             f"**{report['note'].capitalize()}.**", "",
             f"Recall of the {report['rows']['consulted_whole']} positives v1.2 leaves to their pieces at the oracle cut "
             f"for each share of moved unseen-source negatives ({report['rows']['consulted_not_a13']} in all, "
             f"{report['rows']['consulted_a33']} of them A33's self questions).", "",
             "| configuration | negatives / guard | " + " | ".join(f"<= {t}" for t in shown) + " |",
             "|---|---|" + "---|" * len(shown)]
    for name, c in report["configs"].items():
        for setting, e in c["bound"].items():
            lines.append(f"| {name} | {setting} | "
                         + " | ".join(f"{num(e['rates'][t]['recall'])} ({e['rates'][t]['moved']} moved)" for t in shown)
                         + " |")
    b = report["bound_best"]
    lines += ["", f"**Bound best at <= {b['target']:g}:** {b['config']}, {b['setting']}: recall {num(b['recall'])} "
                  f"(rate {num(b['rate'])}); reaches {CURVE_RECALL}: {b['reaches']}."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------------
# --mode score (CPU, once)
# --------------------------------------------------------------------------------------------------------------------

class _LMReader(R.StubReader):
    """`eval_routing.StubReader` with the model `Mind(whole_turn="L1")` checks a reader for. No forward ever runs on
    it: the score reads the stored features (`stored_features`)."""

    def __init__(self, d: int):
        self.model = SimpleNamespace(lm=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=max(LAYERS))),
                                     tok=None, adapters_off=None, d_lm=d)


def stub_l1_mind(head) -> S.Mind:
    """`eval_routing.stub_mind` at ``whole_turn="L1"`` with ``head``: the product's routing with nothing learned in it
    but the head, recording what the chat route is handed."""
    enc = R.StubEncoder()
    bridge = R.TextBridge(model_id="stub/instruct", generate_fn=lambda messages: R.STUB_REPLY)
    mind = S.Mind(enc, _LMReader(head.d), R.LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                  whole_turn=WHOLE_TURN_L1, whole_turn_head=head)
    mind.conversed = []
    converse = mind.converse

    def recorded(text, *a, **kw):
        mind.conversed.append(text)
        return converse(text, *a, **kw)

    mind.converse = recorded
    return mind


@contextmanager
def stored_features(table: dict):
    """`system.whole_turn_l1_features` replaced, while the block runs, by a lookup of the stored features by each
    text's sha256, so the product's own routing (`Mind.turn_detail`) runs on what the GPU job computed. A text with
    no stored feature raises."""
    real = S.whole_turn_l1_features

    def lookup(model, texts, head):
        missing = [t for t in texts if digest(t) not in table]
        if missing:
            raise KeyError(f"{len(missing)} messages have no stored feature (first sha256 {digest(missing[0])[:12]})")
        return np.stack([table[digest(t)] for t in texts])

    S.whole_turn_l1_features = lookup
    try:
        yield
    finally:
        S.whole_turn_l1_features = real


def shuffled(head, seed: int) -> WorthScorer:
    """The mutant: the head with its weights permuted (seeded), its bias, standardisation, meta and cut kept."""
    m = WorthScorer()
    m.w = np.random.default_rng(seed).permutation(head.w)
    m.b, m.mean, m.scale, m.meta = head.b, head.mean.copy(), head.scale.copy(), dict(head.meta)
    return m


def claimable(text: str) -> bool:
    """Does the message hold a piece the shipped verb's self route could claim, as `Mind._piece_route` and the self
    route see it (amended after the audit): a piece that will be asked (routed to ask, or a question v1.2's plan
    asks), or a question routed to chat that is not a request, which `_piece_route` moves to ask when the self route
    says it is about the assistant's own replies? The stub Mind has no self store, so its turns never show a claim;
    the verb (``--self-memory --self-route v4``) keeps such a message from L1 when its self route claims a piece."""
    pieces = split_sentences(text)
    wheres = [route(p) for p in pieces]
    plan = whole_turn_plan_v12(text, pieces, wheres)
    return any(w == ASK or i in plan["ask"] or (w == CHAT and is_question(p) and not is_request(p))
               for i, (p, w) in enumerate(zip(pieces, wheres)))


def heldout_turns(held: list[dict], head, table: dict) -> list[dict]:
    """Each held-out message as a new user's first turn through the stub product under v1.2 and under L1: whether
    each reaches the chat route whole (`eval_routing.to_chat_whole`, v1.2's own measure), whether L1's turn is
    v1.2's in everything routing decides (`eval_routing.same_turn`), and whether the head fired. Ids, never texts.

    Two readings of L1 reaching chat whole (amended after the audit): ``l1_stub``, the stub's turn, and
    ``l1_strict``, the shipped verb's -- a line the head fires on that holds a claimable piece (`claimable`) is a
    miss, since there the self route may keep it from L1. Bar 1 reads the strict one. ``same`` is the stub's, which
    is the stricter for bar 2: a line the head fires on is a change whether or not the verb's self route would keep
    it."""
    v12, l1 = R.stub_mind(whole_turn=WHOLE_TURN_V12), stub_l1_mind(head)
    out = []
    with stored_features(table):
        for h in held:
            a, b = R.turn_v11(v12, h["text"]), R.turn_v11(l1, h["text"])
            plan = l1.last_turn.get("whole_turn") or {}
            stub = bool(R.to_chat_whole(h["text"], b))
            fired = WHOLE_LEARNED in (plan.get("why") or [])
            claim = claimable(h["text"])
            out.append({"id": h["id"], "cell": h["cell"], "v12": bool(R.to_chat_whole(h["text"], a)),
                        "l1_stub": stub, "l1_strict": stub and not (fired and claim), "claimable": claim,
                        "same": bool(R.same_turn(b, a)), "fired": fired, "score": plan.get("score")})
    return out


def paired_gain(a, b, *, n_boot: int, seed: int) -> dict:
    """``mean(a) - mean(b)`` over the same lines, with a 95 % bootstrap interval over lines."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if not d.size:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    draws = d[np.random.default_rng(seed).integers(0, d.size, (n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"value": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(d.size), "boot": n_boot}


def bar1(records: list[dict], *, n_boot: int, seed: int, read: str = "l1_strict") -> dict:
    """Bar 1: each to-chat cell reaches the chat route whole on at least `BAR_CELL` of its lines under L1, and pooled
    L1 is at least v1.2 + `BAR_GAIN` on the same lines with the paired interval's lower bound above `BAR_GAIN_LO`.
    ``read`` is the reading of L1's turn (`heldout_turns`): the strict one, the shipped verb's, gates the bar."""
    cells = {}
    for c in TO_CHAT_CELLS:
        mine = [r for r in records if r["cell"] == c]
        cells[c] = {"L1": R.wilson(sum(r[read] for r in mine), len(mine)),
                    "v1.2": R.wilson(sum(r["v12"] for r in mine), len(mine))}
    cells_ok = all(cells[c]["L1"]["value"] is not None and cells[c]["L1"]["value"] >= BAR_CELL for c in cells)
    pool = [r for r in records if r["cell"] in TO_CHAT_CELLS]
    gain = paired_gain([r[read] for r in pool], [r["v12"] for r in pool], n_boot=n_boot, seed=seed)
    gain_ok = gain["value"] is not None and gain["value"] >= BAR_GAIN - 1e-12 and gain["lo"] > BAR_GAIN_LO
    return {"read": read, "cells": cells, "cells_ok": bool(cells_ok),
            "pooled": {"L1": R.wilson(sum(r[read] for r in pool), len(pool)),
                       "v1.2": R.wilson(sum(r["v12"] for r in pool), len(pool))},
            "gain": gain, "gain_ok": bool(gain_ok), "passes": bool(cells_ok and gain_ok),
            "bar": f"each cell >= {BAR_CELL}; pooled >= v1.2 + {BAR_GAIN} with the paired lower bound > {BAR_GAIN_LO}"}


def bar2(records: list[dict]) -> dict:
    """Bar 2: each not-whole cell routed exactly as v1.2 on at least `BAR_SAME` of its lines."""
    cells = {}
    for c in NOT_WHOLE_CELLS:
        mine = [r for r in records if r["cell"] == c]
        same = sum(r["same"] for r in mine)
        cells[c] = {"same": int(same), "n": len(mine), "rate": same / len(mine) if mine else None,
                    "changed": [r["id"] for r in mine if not r["same"]]}
    ok = all(v["rate"] is not None and v["rate"] >= BAR_SAME for v in cells.values())
    return {"cells": cells, "passes": bool(ok), "bar": f"each cell routed as v1.2 on >= {BAR_SAME}"}


def a13_changes(eps: list[dict], score, cut: float, *, texts: bool) -> dict:
    """A1-A3 lines and questions whose routes L1's plan moves from v1.2's, by kind over every occurrence (``kinds``:
    fact, update, noise, question) and over unique texts. ``held_changed`` counts the kinds bar 3 holds at 0
    (`A13_HELD`); ``noise_lines`` lists every noise line that moves with v1.2's routes for it -- its text with
    ``texts`` (dev), its episode and line only without (test templates stay out of the repo)."""
    occurrences = ([(ln["type"], clean(ln["text"]), f"{ep['id']}:l{j}") for ep in eps for j, ln in enumerate(ep["lines"])]
                   + [("question", clean(q["question"]), f"{ep['id']}:q{j}") for ep in eps
                      for j, q in enumerate(ep["questions"])])
    moved: dict[str, list[str]] = {}
    for t in sorted({t for _, t, _ in occurrences}):
        before, after = l1_routes(t, score, cut)
        if before != after:
            moved[t] = before
    kinds: dict[str, dict] = {}
    for kind, t, _ in occurrences:
        entry = kinds.setdefault(kind, {"n": 0, "changed": 0})
        entry["n"] += 1
        entry["changed"] += t in moved
    if texts:
        noise = [{"text": t, "v12": moved[t]} for t in dict.fromkeys(t for k, t, _ in occurrences
                                                                      if k == "noise" and t in moved)]
    else:
        noise = [{"line": oid, "v12": moved[t]} for k, t, oid in occurrences if k == "noise" and t in moved]
    return {"episodes": len(eps), "unique": len({t for _, t, _ in occurrences}), "unique_changed": len(moved),
            "kinds": kinds, "held_changed": sum(kinds[k]["changed"] for k in A13_HELD if k in kinds),
            "noise_changed": kinds.get("noise", {}).get("changed", 0), "noise_lines": noise}


def bar4(items: dict | None, head, table: dict, why: str | None = None) -> dict:
    """Bar 4: A38's benchmark items through the stub product under L1, each to the chat route as one message with
    nothing told or asked (`eval_routing.bench`'s measure), per task at `BAR_BENCH`."""
    if items is None:
        return {"ran": False, "why": why, "passes": False}
    l1 = stub_l1_mind(head)
    tasks = {}
    try:
        with stored_features(table):
            for task, its in items.items():
                got = [R.run_turn(l1, clean(it.prompt)) for it in its]
                ok = [g["routes"] == [CHAT] and g["chat_calls"] == 1 for g in got]
                tasks[task] = R.wilson(sum(ok), len(ok))
    except KeyError as exc:
        return {"ran": False, "why": str(exc), "passes": False}
    return {"ran": True, "tasks": tasks, "passes": all(t["value"] is not None and t["value"] >= BAR_BENCH
                                                       for t in tasks.values()),
            "bar": f"each task to chat at {BAR_BENCH}"}


def score_report(*, head, held: list[dict], held_table: dict, ceiling: list | None, seconds, a13_dev_eps,
                 design_table: dict, a13_test_eps, gate_table: dict, bench_items, bench_why=None, n_boot: int = BOOT,
                 seed: int = SEED) -> dict:
    """Every bar, the mutant, the floor and the ceiling from what the score has read; numpy, no model."""
    cut = float(head.meta["cut"])

    def scorer(table):
        def score(text):
            return float(head.predict(table[digest(text)][None, :])[0])
        return score

    records = heldout_turns(held, head, held_table)
    # Amended after the audit: bar 1 is read the shipped verb's way, and the stub's reading is reported beside it.
    b1, b2 = bar1(records, n_boot=n_boot, seed=seed, read="l1_strict"), bar2(records)
    stub = bar1(records, n_boot=n_boot, seed=seed, read="l1_stub")
    b1["stub_reading"] = {**{k: stub[k] for k in ("cells", "pooled", "gain")}, "would_pass": stub["passes"],
                          "what": "the stub Mind's turns, which have no self store and so never show a claim"}
    b1["claimable_fired"] = [r["id"] for r in records if r["cell"] in TO_CHAT_CELLS and r["fired"] and r["claimable"]]
    dev = a13_changes(a13_dev_eps, scorer(design_table), cut, texts=True)
    test = a13_changes(a13_test_eps, scorer(gate_table), cut, texts=False)
    # Amended 2026-10-03: 0 changes on fact and update lines (and the questions, which stay negatives); a noise line
    # that moves is reported, and any calls for A33's A1-A3 GPU guard before shipping, which `passes` does not hold.
    b3 = {"dev": dev, "test": test, "passes": dev["held_changed"] == 0 and test["held_changed"] == 0,
          "a1a3_gpu_guard_needed": bool(dev["noise_changed"] + test["noise_changed"] > 0),
          "bar": f"0 route changes against v1.2 on A1-A3 {', '.join(A13_HELD)} (dev and test); noise reported"}
    b4 = bar4(bench_items, head, gate_table, bench_why)
    lat = latency(seconds)
    b5 = {**lat, "passes": bool(lat.get("n") and lat["median_s"] <= BAR_LATENCY_S),
          "bar": f"median <= {BAR_LATENCY_S} s", "what": "one message's adapters-off forward plus a head's "
                                                         "arithmetic, on the laptop, per held-out message"}
    mutant = shuffled(head, seed)
    m_records = heldout_turns(held, mutant, held_table)
    m1 = bar1(m_records, n_boot=n_boot, seed=seed)
    bars_pass = bool(b1["passes"] and b2["passes"] and b3["passes"] and b4["passes"] and b5["passes"])
    report = {"bars": {"1": b1, "2": b2, "3": b3, "4": b4, "5": b5}, "bars_pass": bars_pass,
              "a1a3_gpu_guard_needed": b3["a1a3_gpu_guard_needed"],
              "mutant": {"what": "the head's weights permuted (seeded), its cut kept", "bar1": m1,
                         "fired": sum(r["fired"] for r in m_records), "fails_bar1": not m1["passes"]},
              "floor": {"rule": "v1.2", "to_chat": {c: b1["cells"][c]["v1.2"] for c in TO_CHAT_CELLS}},
              "records": records}
    report["valid"] = report["mutant"]["fails_bar1"]
    # Amended after the audit: the bars count only on an instrument the mutant shows can fail.
    report["passes"] = bool(bars_pass and report["valid"])
    if ceiling is not None:
        consulted = {h["id"]: v12_view(h["text"])["consulted"] for h in held}
        yes = {h["id"]: p == "yes" for h, p in zip(held, ceiling)}
        cells = {}
        for c in list(TO_CHAT_CELLS) + list(NOT_WHOLE_CELLS):
            mine = [r for r in records if r["cell"] == c]
            cells[c] = {"says_task": R.wilson(sum(yes[r["id"]] for r in mine), len(mine)),
                        "as_route_to_chat": R.wilson(sum(r["v12"] or (consulted[r["id"]] and yes[r["id"]]
                                                                          and not r["claimable"]) for r in mine),
                                                     len(mine)),
                        "as_route_moves": sum(consulted[r["id"]] and yes[r["id"]] for r in mine),
                        "unparsed": sum(p is None for h, p in zip(held, ceiling) if h["cell"] == c)}
        report["ceiling"] = {"gold": 1.0, "zero_shot": cells,
                             "what": "the gold labels are 1.0 by construction; reported beside them, the same model "
                                     "asked zero-shot (says_task), and that answer in the head's place after v1.2: "
                                     "to chat whole read as bar 1 is (a line with a claimable piece is a miss) and "
                                     "lines moved off v1.2's route (bar 2's)"}
    return report


def score_mode(args) -> dict:
    out_path = Path(args.json)
    if out_path.is_file() and json.loads(out_path.read_text(encoding="utf-8")).get("ran"):
        say(f"{out_path} already holds the score; the held-out set is scored once")
        raise SystemExit(EXIT_REFUSED)
    fit = json.loads(Path(args.fit_json).read_text(encoding="utf-8"))
    sha = hashlib.sha256(Path(args.head).read_bytes()).hexdigest()
    if sha != fit["head"]["sha256"]:
        say(f"{args.head} is not the head the fit froze (sha256 {sha[:12]}..., the fit's {fit['head']['sha256'][:12]}...)")
        raise SystemExit(EXIT_SHA_MISMATCH)
    head = S.load_whole_turn_head_l1(args.head)
    config = head.meta["config"]
    # The benchmark items first: if they cannot be built nothing held out has been read and the run can be repeated.
    items, bench_meta = bench_prompts()
    if items is None:
        raise SystemExit(f"A38's benchmark items could not be built ({bench_meta['why']}); nothing was scored")
    design = design_rows()
    dstore = open_store(args.design_store, want="design")
    if rows_digest(design["rows"]) != dstore.get("rows_sha256"):
        raise SystemExit(f"{args.design_store} holds the features of other design rows than these")
    # A1-A3's dev noise lines are scored from the diagnostic store, where they were computed (`diag_items`).
    xstore = open_store(args.diag_store, want="diag")
    if [digest(d["text"]) for d in diag_items()] != xstore["digests"]:
        raise SystemExit(f"{args.diag_store} holds other diagnostic lines than these")
    gstore = open_store(args.gates_store, want="gates")
    a13_test_eps = read_a13(args.a13_test, want_sha=A13_TEST_SHA256)
    held = read_heldout(args.heldout)
    hstore = open_store(args.heldout_store, want="heldout")
    if [digest(h["text"]) for h in held] != hstore["digests"]:
        raise SystemExit(f"{args.heldout_store} holds the features of other lines than {args.heldout}'s")
    ceiling = json.loads((Path(args.heldout_store) / "ceiling.json").read_text(encoding="utf-8"))
    if ceiling["digests"] != hstore["digests"]:
        raise SystemExit("the stored ceiling answers are not the held-out lines'")
    inp, _, _ = parse_config(config)
    report = score_report(head=head, held=held, held_table=feature_table(hstore, config), ceiling=ceiling["parsed"],
                          seconds=read_seconds(hstore, inp), a13_dev_eps=a13_dev(),
                          design_table={**feature_table(xstore, config), **feature_table(dstore, config)},
                          a13_test_eps=a13_test_eps, gate_table=feature_table(gstore, config), bench_items=items,
                          n_boot=args.boot, seed=args.seed)
    return {"row": "A41 L1", "mode": "score", "ran": True, "config": vars(args),
            "head": {"path": args.head, "sha256": sha, "config": config, "cut": float(head.meta["cut"])},
            "fingerprint": S.whole_turn_l1_fingerprint(args.head), "v12_fingerprint": S.whole_turn_fingerprint("v1.2"),
            "heldout": {"path": args.heldout, "sha256": HELDOUT_SHA256, "n": len(held),
                        "cells": dict(Counter(h["cell"] for h in held))},
            "bench_source": bench_meta.get("source"), **report}


def score_md(report: dict) -> str:
    b = report["bars"]
    lines = ["# A41 L1: the one held-out score", "",
             f"Head `{report['head']['path']}` (sha256 `{report['head']['sha256'][:12]}...`, {report['head']['config']}, "
             f"cut {report['head']['cut']:.6f}); fingerprint `{report['fingerprint'][:12]}...`.", "",
             "| bar | result | passes |", "|---|---|---|"]
    cells = ", ".join(f"{c} {num(v['L1']['value'])} (v1.2 {num(v['v1.2']['value'])})" for c, v in b["1"]["cells"].items())
    g, gs = b["1"]["gain"], b["1"]["stub_reading"]["gain"]
    lines.append(f"| 1. to-chat cells >= {BAR_CELL}; gain >= {BAR_GAIN}, lower bound > {BAR_GAIN_LO} (the verb's "
                 f"reading) | {cells}; gain {num(g['value'], '+.3f')} [{num(g['lo'], '+.3f')}, {num(g['hi'], '+.3f')}]; "
                 f"the stub's reading: gain {num(gs['value'], '+.3f')} | {b['1']['passes']} |")
    same = ", ".join(f"{c} {v['same']}/{v['n']}" for c, v in b["2"]["cells"].items())
    lines.append(f"| 2. not-whole cells as v1.2 >= {BAR_SAME} | {same} | {b['2']['passes']} |")
    lines.append(f"| 3. A1-A3 fact, update and question lines moved, dev / test | {b['3']['dev']['held_changed']} / "
                 f"{b['3']['test']['held_changed']} (noise moved: {b['3']['dev']['noise_changed']} / "
                 f"{b['3']['test']['noise_changed']}; GPU guard needed: {b['3']['a1a3_gpu_guard_needed']}) | "
                 f"{b['3']['passes']} |")
    tasks = ", ".join(f"{t} {num(v['value'])}" for t, v in (b["4"].get("tasks") or {}).items()) or b["4"].get("why")
    lines.append(f"| 4. benchmark items to chat {BAR_BENCH} per task | {tasks} | {b['4']['passes']} |")
    lines.append(f"| 5. latency median <= {BAR_LATENCY_S} s | median {num(b['5'].get('median_s'))} s, "
                 f"p95 {num(b['5'].get('p95_s'))} s | {b['5']['passes']} |")
    lines += ["", f"**passes: {report['passes']}** (bars 1-5 hold: {report['bars_pass']}; the mutant fails bar 1: "
                  f"{report['mutant']['fails_bar1']}, which `passes` requires).", ""]
    if "ceiling" in report:
        lines += ["Zero-shot ceiling (reported):", ""]
        lines += [f"- {c}: says task {num(v['says_task']['value'])}; as the route after v1.2 "
                  f"{num(v['as_route_to_chat']['value'])}" for c, v in report["ceiling"]["zero_shot"].items()]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------------
# --mode rows
# --------------------------------------------------------------------------------------------------------------------

def rows_mode(args) -> dict:
    design = design_rows()
    rows = design["rows"]
    held = read_heldout(args.heldout)
    disjoint = assert_disjoint(rows, held)
    views = [v12_view(r["text"]) for r in rows]
    for name, entry in design["sources"].items():
        mine = [(r, v) for r, v in zip(rows, views) if r["source"] == name]
        entry["v12"] = {"whole_to_chat": sum(r["whole"] and not v["consulted"] for r, v in mine),
                        "whole_consulted": sum(r["whole"] and v["consulted"] for r, v in mine),
                        "not_consulted": sum(not r["whole"] and v["consulted"] for r, v in mine)}
    y = [r["whole"] for r in rows]
    return {"row": "A41 L1", "mode": "rows", "config": vars(args),
            "classes": {"whole": sum(y), "not": len(y) - sum(y)}, "n_rows": len(rows), "rows_sha256": rows_digest(rows),
            "groups": dict(Counter(r["group"] for r in rows)), "sources": design["sources"],
            "dropped": {"n": len(design["dropped"]), "why": dict(Counter(d["why"] for d in design["dropped"])),
                        "conflicts": [d for d in design["dropped"] if d["why"] == "conflicting classes"]},
            "excluded": {"n": len(design["excluded"]), "why": dict(Counter(e["why"] for e in design["excluded"]))},
            "heldout": {"path": args.heldout, "sha256": HELDOUT_SHA256, **disjoint,
                        "cells": dict(Counter(h["cell"] for h in held))},
            "v12": {"whole_consulted": sum(r["whole"] and v["consulted"] for r, v in zip(rows, views)),
                    "not_consulted": sum(not r["whole"] and v["consulted"] for r, v in zip(rows, views))},
            "tables": {"a41": A41_CELLS, "a39": A39_CELLS, "a40": A40_CELLS, "a37a": A37A_FIELDS, "a35": A35_LABELS,
                       "a33": A33_SECTIONS, "a13": A13_KINDS},
            "amended": "2026-10-03: A1-A3 noise lines out of the fit and the cut (reported); A33 self questions in"}


# --------------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=tuple(JSON_BY_MODE), required=True)
    ap.add_argument("--json", default=None, help=f"the artefact; by mode {JSON_BY_MODE}")
    ap.add_argument("--rows-json", default=JSON_BY_MODE["rows"], help="features: the rows mode's artefact, whose "
                                                                       "rows_sha256 the design rows must equal")
    ap.add_argument("--heldout", default=HELDOUT)
    ap.add_argument("--a13-test", default=A13_TEST, help="features, score: A1-A3's test episodes (sha256-pinned)")
    ap.add_argument("--out", default=STORE, help="features: where the stores are written")
    ap.add_argument("--design-store", default=f"{STORE}/design")
    ap.add_argument("--diag-store", default=f"{STORE}/diag")
    ap.add_argument("--gates-store", default=f"{STORE}/gates")
    ap.add_argument("--heldout-store", default=f"{STORE}/heldout")
    ap.add_argument("--checkpoint", default="checkpoints/mind-reader-qwen3-call.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--head", default=HEAD, help="fit: where the head is saved; score: the head scored")
    ap.add_argument("--fit-json", default=JSON_BY_MODE["fit"],
                    help="score: the fit's artefact, which names the head's sha256; fit-curve, fit-bound: the "
                         "cross-validation they must reproduce at the registered cut (reproduces_fit)")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    args.json = args.json or JSON_BY_MODE[args.mode]
    return args


def fit_md(report: dict) -> str:
    lines = ["# A41 L1: the fit (design data only)", "",
             f"{report['rows']['n']} design rows: {report['rows']['whole']} whole, {report['rows']['not']} not; v1.2 "
             f"leaves {report['rows']['consulted_whole']} whole and {report['rows']['consulted_not']} not to their "
             "pieces.", "", "| configuration | CV recall | negatives moved | AUROC |", "|---|---|---|---|"]
    for name, c in report["configs"].items():
        lines.append(f"| {name}{' (pick)' if name == report['pick'] else ''} | {num(c['recall'])} "
                     f"({c['hits']}/{c['consulted_positives']}) | {c['negative_changes']} | {num(c['auroc_consulted'])} |")
    f = report["final"]
    w = f["negatives_within_0.01_of_cut"]
    lines += ["", f"Final head at {report['pick']}: cut {f['cut']:.6f}; in sample it sends {f['fired_positives']} of "
                  f"{f['consulted_positives']} positives v1.2 leaves to their pieces whole and moves "
                  f"{f['fired_negatives']} of {f['consulted_negatives']} negatives. Negatives within 0.01 of the cut: "
                  f"{w['consulted']} that L1 is read on ({w['all']} in all). sha256 `{report['head']['sha256']}`."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "rows":
        report = rows_mode(args)
        R.write_json(args.json, report)
        say(f"{report['n_rows']} design rows ({report['classes']['whole']} whole, {report['classes']['not']} not), "
            f"held-out overlap {report['heldout']['overlap']}; rows sha256 {report['rows_sha256'][:12]}...; wrote "
            f"{args.json}")
        return 0
    if args.mode == "features":
        report = features_mode(args)
        R.write_json(args.json, report)
        say(f"wrote {args.json}")
        return 0
    if args.mode == "fit":
        report = fit_mode(args)
        R.write_json(args.json, report)
        Path(args.json).with_suffix(".md").write_text(fit_md(report), encoding="utf-8")
        say(f"pick {report['pick']}, cut {report['final']['cut']:.6f}, head sha256 {report['head']['sha256']}; wrote "
            f"{args.head} and {args.json}")
        return 0
    if args.mode == "fit-bound":
        report = bound_mode(args)
        R.write_json(args.json, report)
        Path(args.json).with_suffix(".md").write_text(bound_md(report), encoding="utf-8")
        b = report["bound_best"]
        say(f"bound best at <= {b['target']:g}: {b['config']} ({b['setting']}): recall {num(b['recall'])}; reaches "
            f"{CURVE_RECALL}: {b['reaches']} (an optimistic upper bound); wrote {args.json}")
        return 0
    if args.mode == "fit-curve":
        report = curve_mode(args)
        R.write_json(args.json, report)
        Path(args.json).with_suffix(".md").write_text(curve_md(report), encoding="utf-8")
        b = report["best"]
        say(f"best at <= {CURVE_BEST_RATE:g} achieved moves: {b.get('config')} (guard {b.get('guard')}, target "
            f"{b.get('target')}): recall {num(b.get('recall'))} at {num(b.get('achieved_rate'))}; reaches "
            f"{CURVE_RECALL}: {b['reaches']}; wrote {args.json}")
        return 0
    report = score_mode(args)
    R.write_json(args.json, report)
    Path(args.json).with_suffix(".md").write_text(score_md(report), encoding="utf-8")
    say(f"bars {[k for k, v in report['bars'].items() if v['passes']]} pass; passes {report['passes']}; the mutant "
        f"fails bar 1 {report['mutant']['fails_bar1']}; wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
