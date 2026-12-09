#!/usr/bin/env python3
"""Row A41, "a task is routed whole": the routing evaluation, as pre-registered on 2026-10-01
(`docs/plan/endgame.md`, "A41, pre-registered 2026-10-01 before any code").

    python3 scripts/eval_routing.py --mode dev
    python3 scripts/eval_routing.py --mode check --json docs/log/a41-routing.json

CPU, numpy, no model. Every message is a new user's first turn through the product's own routing,
`Mind.turn_detail(assistant=True)`, on a stub Mind: a hashing encoder, a reader that answers a fixed
span and a bridge that answers a fixed line. Its memory has **no write gate**, so a sentence offered
to the gate is a sentence stored, and "never stored" is read in its strict form: a task's option
lines, code and statements are not even offered. Arms:

    system       ``whole_turn=True`` (`system.whole_turn_plan`)
    off          ``whole_turn=False``: the product as it was. The floor, and the row's mutant, which
                 must fail the task cells
    always_chat  every message whole to the chat route, nothing stored (computed): the trivial router
                 that wins every task cell, so the per-cell table shows what the rule had to keep
    ceiling      the labels (1.0 by construction)

A message's route is read off the turn: ``chat`` when it went whole to the chat route (or was one
piece the chat route answered), ``tell`` when every piece was told, ``ask`` when its questions were
asked, ``split`` when statements were told and questions asked, ``pieces`` for anything else (a
task answered piece by piece). A greeting answered as conversation ("Hi!") does not count as a
piece; every told piece does.

``--mode dev`` scores the rule author's own set (`configs/a41-routing-dev.jsonl`), the design
evidence. ``--mode check`` is the row's one run and writes the artefact: dev again, the independent
held-out set (`configs/a41-routing-test.jsonl`, scored **once**: a second run under another rule is
refused, exit 6), the A1-A3 dev episodes replayed with the flag off and on (0 changes), A38 step 2's
benchmark items through both arms, and the bars. The benchmark items are `bench_product`'s own
builders on the real rows when the `datasets` library is there (the laptop); without it, with
``--fetch-rows``, the same rows read from the Hugging Face rows API into ``runs/a41-rows/``; without
either, the section says it did not run. `step1_check` confirms they are step 1's questions.

**Row A41 v2** (``--rule v2``; `docs/plan/endgame.md`, "A41 v2, pre-registered 2026-10-01 before any
code: casual writing"):

    python3 scripts/eval_routing.py --rule v2 --mode dev --a13 --bench --fetch-rows
    python3 scripts/eval_routing.py --rule v2 --mode check --fetch-rows --json docs/log/a41v2-routing.json

Arms: ``system`` is ``whole_turn="v2"``; ``v1`` is v1's rule, a floor and the row's mutant, which must
fail the casual cells; ``off`` and ``always_chat`` as above. Every arm's pieces are read the same
way, v2's (`filler`: an exclamation answered as conversation is filler), so the arms are scored
alike. Dev is three files (`DEV_V2`): the v2 builder's casual messages, v1's held-out set (spent by
v1's one run) and v1's dev file, each scored apart. "remember" is scored on rows labelled chat
only, as pre-registered (the held-out author filled it on every row), and "never stored" is read on
those rows: a stored sentence that is none of the row's remember lines. The A1-A3 replay compares v2 with off turn by turn (the registered bar: 0
changed turns) and classifies every changed turn against the episode's own labels (a fact told, a
question asked, noise not stored), which is how "without a regression on A1-A3", the shipping
standard, is read; v1 against off is replayed beside it. ``--a13`` and ``--bench`` run those two
checks in dev mode, which never opens the held-out set.

**Row A41 v2's GPU A1-A3 guard** (`docs/plan/endgame.md`, "A41 v2 measured": v2 ships into the chat
verb only after it):

    python3 scripts/eval_routing.py --mode guard-plan
    .venv/bin/python scripts/eval_routing.py --mode guard --limit 40 --resume \\
        --json docs/log/a41v2-guard.json --records docs/log/a41v2-guard-records.jsonl

``--mode guard`` (GPU) loads the shipped assistant once (`bench_product.load_product_mind`, the
README's line) and runs A1-A3 test episodes (a seeded draw, as `eval_mind.read_episodes` draws) as
conversations through `Mind.turn_detail(assistant=True)`, A33's guard protocol
(`eval_self.run_guard_unit`): every line a turn, one sleep, every question a turn. Each turn is
streamed, as the relay's chat verb streams it, under product-v2's settings (`bench_product.arm_specs`:
A39 v2's chat budget and loop stop), with ``whole_turn`` v1 (the shipped line) and v2 on the same
episode, one after the other, so a stopped run is still paired. Bars, v2 minus v1 paired over
questions (95 % bootstrap): A1 F1 lower bound >= -0.02; A2 latest-value EM lower bound >= -0.03; A2
stale rate upper bound <= +0.03; A3 abstain recall inside +-0.03 (A33's, `eval_self.GUARD`). The
answer rate on answerable questions is reported beside them. Every question's route and answer
under each rule is recorded, the questions whose route moved listed apart and the "Remind me ..."
questions among them. The artefact is rewritten after every episode and ``--resume`` continues it.

``--mode guard-plan`` (CPU, no model, seconds) reads the same episodes with v1's and v2's plans
alone (`whole_turn_plan`, `whole_turn_plan_v2`): which lines and questions v2 routes otherwise
than v1, and whether toward the episode's own label (a question asked, a fact told) or away from it.
It is what the guard will see, before any GPU time is spent. ``--rule v3`` sets v3's plan against
v1's instead, and ``facts_away_from_tell`` and ``question_regressions`` are row A41 v3's bar 2.

**Row A41 v3** (``--rule v3``; `docs/plan/endgame.md`, "A41 v3, pre-registered 2026-10-01 before any
code: v2's casual reading without its A1-A3 regressions"):

    python3 scripts/eval_routing.py --rule v3 --mode dev --a13 --bench --fetch-rows
    python3 scripts/eval_routing.py --mode guard-plan --rule v3 --episodes <A1-A3 episodes> --json <out>
    python3 scripts/eval_routing.py --rule v3 --mode check --fetch-rows --json docs/log/a41v3-routing.json

Arms: ``system`` is ``whole_turn="v3"``; ``v2`` beside it; ``v1``, the floor bar 1 reads and the
mutant; ``off`` and ``always_chat`` as above. Every arm's pieces are read as v3 reads them. Dev is
every A41 set spent so far (`DEV_V3`), each scored apart; the held-out set is scored once. Bars on it:
pooled route correct >= 0.85 and no cell below v1's; task, option and code lines stored no more than
v1's; the benchmark items >= 0.99 per task; v1 fails the casual cells. Bar 2 is the guard plan on
A1-A3's test templates (0 facts away from tell, 0 question regressions), run apart. The A1-A3 dev
replay classes every turn v3 changes against off and against v1.

**Row A41 v1.1** (``--rule v1.1``; `docs/plan/endgame.md`, "A41 v1.1, pre-registered 2026-10-02 before
any code: formal requests v1 misroutes, with no A1-A3 route changed"):

    python3 scripts/eval_routing.py --rule v1.1 --mode dev --a13 --bench --fetch-rows
    python3 scripts/eval_routing.py --mode guard-plan --rule v1.1 --episodes <A1-A3 episodes> --json <out>
    python3 scripts/eval_routing.py --rule v1.1 --mode check --fetch-rows --json docs/log/a41v11-routing.json

Arms: ``system`` is ``whole_turn="v1.1"``; ``v1``, what every message the detector leaves alone must
equal, turn for turn; ``off``, the floor. A request is routed to chat whole when one chat call is
handed the whole message and nothing is asked (`to_chat_whole`). Dev (`DEV_V11`) is every A41 set spent
so far, A39's long-answer sets and A40's independent requests, each read by its kind: on a labelled set
every row v1.1 routes otherwise than v1 is classed a fix or a regression against its label; on A39's sets
the requests v1 sends away from chat, and how many v1.1 still does. The A1-A3 dev plan is read always
and the turn replay with ``--a13``. The held-out set (`TEST_V11`: ``id``, ``cell`` in `CELLS_V11`,
``message``, ``route``) is scored once at a frozen fingerprint: bar 1, requests to chat whole >= 0.95;
bar 2, every other row routed exactly as v1 routes it; bar 4, the benchmark items >= 0.99 per task;
v1's scores on the same file beside them. Bar 3, no A1-A3 route changed, is the guard plan
(``route_changes``), on dev here and on the test templates in its own run, counts only.

**Row A41 v1.2** (``--rule v1.2``; `docs/plan/endgame.md`, "A41 v1.2, pre-registered 2026-10-02 before
any code: a task continued by a cue, or set by an imperative outside v1.1's list"):

    python3 scripts/eval_routing.py --rule v1.2 --mode dev --a13 --bench --fetch-rows
    python3 scripts/eval_routing.py --mode guard-plan --rule v1.2 --episodes <A1-A3 episodes> --json <out>
    python3 scripts/eval_routing.py --rule v1.2 --mode check --fetch-rows --json docs/log/a41v12-routing.json

Arms: ``system`` is ``whole_turn="v1.2"``; ``v1.1``, the shipped rule and the reference -- what every
message v1.2's shapes leave alone must equal, turn for turn, and the row's mutant, which must fail bar 1;
``v1`` and ``off`` beside them. Dev (`DEV_V12`) is v1.1's dev files, v1.1's spent held-out set and A37a's
dev episodes with `eval_resume.FILLERS`, each read by its kind (`dev_kind_v12`): on a labelled set every
row v1.2 routes otherwise than v1.1 is classed a fix or a regression against its label; on A39's scripts
and A40's requests every changed turn is classed against its cell; on A37a's episodes part one and part
two must reach chat whole and every goal and distractor must be routed exactly as v1.1 routes it, the
fillers reported. The held-out set (`TEST_V12`: ``id``, ``cell`` in `CELLS_V12`, ``message``, ``route``)
is scored once at a frozen fingerprint: bar 1, the continuation and imperative turns to chat whole >= 0.95
(per cell, then pooled); bar 2, every other row routed exactly as v1.1 routes it; bar 4, the benchmark
items >= 0.99 per task. Bar 3, no A1-A3 route changed against v1.1, is the guard plan (``route_changes``,
``--mode guard-plan --rule v1.2`` sets v1.2 against v1.1), on dev here and on the test templates in its
own run, counts only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_self import StubEncoder, read_jsonl, sha256, wilson, write_json  # noqa: E402
from jepa.cliutil import csv_list  # noqa: E402
from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import (ASK, CHAT, PIECE_STATEMENT, REJECTED, TELL, WHOLE_TURN_RULES,  # noqa: E402
                              WHOLE_TURN_V1, WHOLE_TURN_V2, WHOLE_TURN_V3, WHOLE_TURN_V11, WHOLE_TURN_V12, Mind,
                              is_question, is_request, is_task_request, piece_kind_v2, piece_kind_v3, route,
                              split_sentences, whole_turn_fingerprint, whole_turn_plan, whole_turn_plan_v2,
                              whole_turn_plan_v3, whole_turn_plan_v11, whole_turn_plan_v12)

MODES = ("dev", "check", "rescore", "guard", "guard-plan")
ROUTE_LABELS = ("chat", "tell", "ask", "split")
BAR_ROUTE = 0.95        # route correct per cell
BAR_BENCH = 0.99        # A38's benchmark items routed to chat
EXIT_REFUSED = 6
DEV = "configs/a41-routing-dev.jsonl"
TEST = "configs/a41-routing-test.jsonl"
# Row A41 v2: the builder's casual dev set, v1's held-out set (spent by v1's one run, dev since) and
# v1's dev file; the fresh held-out set, scored once; and where the two modes write.
DEV_V2 = ("configs/a41v2-routing-dev.jsonl", TEST, DEV)
TEST_V2 = "configs/a41v2-routing-test.jsonl"
OUT_V2 = {"dev": "runs/a41v2-routing-dev.json", "check": "docs/log/a41v2-routing.json"}
ARMS_V2 = ("system", "v1", "off", "always_chat")
REMEMBER_ROUTES_V2 = ("chat",)
# Row A41 v3: every A41 set spent so far is dev (v2's builder file, v2's and v1's held-out sets, v1's dev
# file); the fresh held-out set, scored once; where the modes write; its bars beside v1's.
DEV_V3 = ("configs/a41v2-routing-dev.jsonl", TEST_V2, TEST, DEV)
TEST_V3 = "configs/a41v3-routing-test.jsonl"
OUT_V3 = {"dev": "runs/a41v3-routing-dev.json", "check": "docs/log/a41v3-routing.json",
          "guard-plan": "docs/log/a41v3-guard-plan.json", "guard": "docs/log/a41v3-guard.json"}
ARMS_V3 = ("system", "v2", "v1", "off", "always_chat")
BAR_POOL_V3 = 0.85      # held-out route correct, pooled
# Row A41 v1.1: dev is every A41 set spent so far (v3's held-out set too), A39's long-answer sets and A40's
# independent requests, each read by its kind (`dev_kind_v11`); the fresh held-out set, scored once; where
# the modes write; its cells and its bar on requests.
DEV_V11 = DEV_V3 + (TEST_V3, "configs/a39-long-dev.txt", "configs/a39-long-test.txt", "configs/a39v2-long-test.txt",
                    "configs/a40-requests-independent.txt")
TEST_V11 = "configs/a41v11-requests-test.jsonl"
OUT_V11 = {"dev": "runs/a41v11-routing-dev.json", "check": "docs/log/a41v11-routing.json",
           "guard-plan": "docs/log/a41v11-guard-plan.json"}
CELLS_V11 = ("request", "personal_fact", "personal_question", "small_talk")
REQUEST_CELL_V11 = "request"
BAR_REQUESTS_V11 = 0.95  # held-out requests routed to chat whole
# Row A41 v1.2: dev is v1.1's dev files, v1.1's held-out set (spent by its one run) and A37a's dev episodes, each
# read by its kind (`dev_kind_v12`); the fresh held-out set, scored once; where the modes write; its cells, the
# cells bar 1 reads, and its bar on them. The reference arm is v1.1, the shipped rule.
DEV_V12 = DEV_V11 + (TEST_V11, "configs/a37-episodes-dev.jsonl")
TEST_V12 = "configs/a41v12-test.jsonl"
OUT_V12 = {"dev": "runs/a41v12-routing-dev.json", "check": "docs/log/a41v12-routing.json",
           "guard-plan": "docs/log/a41v12-guard-plan.json"}
CELLS_V12 = ("continuation", "imperative", "personal_fact", "personal_question", "small_talk")
TURN_CELLS_V12 = ("continuation", "imperative")
BAR_TURNS_V12 = 0.95     # held-out continuation and imperative turns routed to chat whole
LONG_REQUEST_CELLS = ("explain", "code")  # A39's cells that are requests
STEP1 = "docs/log/a38-bench-general-call.json"
ROWS_API = "https://datasets-server.huggingface.co/rows"
SPLITS_API = "https://datasets-server.huggingface.co/splits"
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


# --------------------------------------------------------------------------------------------
# the stub product
# --------------------------------------------------------------------------------------------

class StubReader:
    """Answers every question with a span and reconstructs every entry as one string: the replay
    pins routing and plumbing, not reading."""

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return "a stub answer"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "a stub entry"


STUB_REPLY = "Here is a stub reply."


def stub_mind(*, whole_turn: bool) -> Mind:
    """The product's routing with nothing learned in it, and no write gate."""
    enc = StubEncoder()
    bridge = TextBridge(model_id="stub/instruct", generate_fn=lambda messages: STUB_REPLY)
    mind = Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                whole_turn=whole_turn)
    # What the chat route was handed, call by call: "as one message" is checked, not assumed.
    mind.conversed = []
    converse = mind.converse

    def recorded(text, *args, **kwargs):
        mind.conversed.append(text)
        return converse(text, *args, **kwargs)

    mind.converse = recorded
    return mind


def filler(piece: str, where: str, rule: str | None = None) -> bool:
    """A piece that is not one of the message's routes: a greeting answered as conversation ("Hi!",
    "Thanks."). A told piece always counts, however short: "Make it rhyme." told is a task split.
    In row A41 v2's evaluation (``rule="v2"``, every arm alike) a piece is read as v2 reads it, so an
    exclamation answered as conversation ("Can you believe it?") is filler too; in v3's, as v3 reads
    it."""
    if rule == WHOLE_TURN_V2:
        return where == CHAT and piece_kind_v2(piece) == PIECE_STATEMENT
    if rule == WHOLE_TURN_V3:
        return where == CHAT and piece_kind_v3(piece) == PIECE_STATEMENT
    return where == CHAT and not is_question(piece) and not is_request(piece) and not is_task_request(piece)


def message_route(pieces: list[str], routes: list[str], whole: bool, rule: str | None = None) -> str:
    """The message's route, from what the turn did (see the module docstring)."""
    if whole:
        return "chat"
    kept = [(p, r) for p, r in zip(pieces, routes) if not filler(p, r, rule)] or list(zip(pieces, routes))
    kinds = {r for _, r in kept}
    if kinds == {TELL}:
        return "tell"
    if kinds == {ASK}:
        return "ask"
    if kinds == {CHAT} and len(kept) == 1:
        return "chat"
    if kinds == {TELL, ASK}:
        return "split"
    return "pieces"


def run_turn(mind: Mind, text: str, reading: str | None = None) -> dict:
    """One message as a new user's first turn: what was routed where, stored, and chatted. The
    pieces are the plan's when it cut the message itself (row A41 v2's run-ons), the shared
    splitter's otherwise. ``reading`` is the rule whose reading of a piece decides what is filler
    (`filler`): the same for every arm of one evaluation, so the arms are scored alike."""
    mind.reset_memory()
    mind.conversed.clear()
    reply, answers, routes = mind.turn_detail(text, assistant=True)
    plan = mind.last_turn.get("whole_turn") or {}
    pieces = plan.get("pieces") or split_sentences(text)
    whole = bool(plan.get("whole"))
    return {"routes": list(routes), "whole": whole, "why": list(plan.get("why") or []),
            "stored": [w["sentence"] for w in mind.last_turn["writes"] if w["action"] != REJECTED],
            "chat_calls": len(mind.conversed),
            "chat_whole": whole and mind.conversed == [str(text).strip()],
            "route": message_route(pieces, routes, whole, reading), "reply": reply}


# --------------------------------------------------------------------------------------------
# labelled sets
# --------------------------------------------------------------------------------------------

_TEXT_KEYS = ("text", "message", "input", "turn", "prompt", "user")
_CELL_KEYS = ("cell", "category", "kind", "type", "group")
_ROUTE_KEYS = ("route", "expected_route", "expect_route", "gold_route", "expected", "expect", "routes",
               "expected_routes", "gold_routes", "route_label", "label")
# Every key that may hold lines of a kind is read, and their lines pooled: a set may keep option lines
# and code lines under keys of their own.
_REMEMBER_KEYS = ("remember", "should_store", "store", "expected_stored", "remember_lines", "facts", "tell",
                  "remember_sentences", "should_remember", "facts_to_store")
_NEVER_KEYS = ("never_store", "never_stored", "do_not_store", "dont_store", "no_store", "must_not_store",
               "not_stored", "never_store_lines", "never", "task_lines", "option_lines", "code_lines",
               "task_statements")
_EITHER_KEYS = ("either", "optional")
_SENTENCE_KEYS = ("sentences", "lines", "units", "pieces")
# Keys that carry no label (an author's notes), read by nobody.
_NOTE_KEYS = ("id", "note", "notes", "why", "comment", "comments", "rationale", "source", "author", "split",
              "explanation")
_KNOWN_KEYS = frozenset(_TEXT_KEYS + _CELL_KEYS + _ROUTE_KEYS + _REMEMBER_KEYS + _NEVER_KEYS + _EITHER_KEYS
                        + _SENTENCE_KEYS + _NOTE_KEYS)
_REMEMBER_LABELS = {"remember", "store", "fact", "user_fact", "keep", "tell"}
_NEVER_LABELS = {"task", "task_statement", "option", "option_line", "code", "code_line", "never", "never_store"}


def gold_route(value) -> str:
    """A label as one of `ROUTE_LABELS`."""
    if isinstance(value, (list, tuple)):
        got = {gold_route(v) for v in value}
        if len(got) == 1:
            return got.pop()
        if got == {"tell", "ask"}:
            return "split"
        if got == {"tell", "chat"}:
            # A fact plus a request: the message goes to chat whole, and the fact's storage is the
            # remember clause's to score.
            return "chat"
        raise ValueError(f"a route label this script cannot read: {value!r}")
    v = str(value).strip().lower()
    if v in ("chat", "whole", "chat_whole", "chat-whole", "chat whole", "chat (whole)"):
        return "chat"
    if v in ("tell", "ask"):
        return v
    if "split" in v or ("tell" in v and "ask" in v):
        return "split"
    raise ValueError(f"a route label this script cannot read: {value!r}")


def _first(row: dict, keys) -> tuple[str | None, object]:
    for k in keys:
        if k in row:
            return k, row[k]
    return None, None


def _strings(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _pooled(row: dict, keys) -> list[str]:
    return [line for k in keys if k in row for line in _strings(row[k])]


def normalise(row: dict, n: int) -> dict:
    """One labelled message in this script's shape, from the shapes a labelled set may come in.
    A row this cannot read -- no text, cell or route, or a key no reader here knows, which could be
    a label silently unread -- stops the run with its keys (and none of its text) before anything is
    scored."""
    _, text = _first(row, _TEXT_KEYS)
    _, cell = _first(row, _CELL_KEYS)
    _, route = _first(row, _ROUTE_KEYS)
    if text is None or cell is None or route is None:
        raise SystemExit(f"row {n}: no text, cell or route among its keys {sorted(row)}")
    unknown = sorted(set(row) - _KNOWN_KEYS)
    if unknown:
        raise SystemExit(f"row {n}: keys this script does not read: {unknown} (all keys: {sorted(row)})")
    out = {"id": str(row.get("id", n)), "cell": str(cell), "text": str(text), "route": gold_route(route),
           "remember": _pooled(row, _REMEMBER_KEYS), "never_store": _pooled(row, _NEVER_KEYS),
           "either": _pooled(row, _EITHER_KEYS)}
    _, units = _first(row, _SENTENCE_KEYS)
    if isinstance(units, list) and units and isinstance(units[0], dict):
        for u in units:
            said = str(u.get("text", u.get("sentence", "")))
            label = str(u.get("label", u.get("kind", u.get("type", "")))).strip().lower()
            if label in _REMEMBER_LABELS:
                out["remember"].append(said)
            elif label in _NEVER_LABELS:
                out["never_store"].append(said)
            elif label == "either":
                out["either"].append(said)
    return out


def load_set(path) -> list[dict]:
    rows = [normalise(r, i) for i, r in enumerate(read_jsonl(path))]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: ids repeat")
    return rows


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w%$£€]+", " ", str(text).lower()).split())


def covers(unit: str, line: str) -> bool:
    """Is the labelled line ``line`` the stored unit, inside it, or around it?"""
    a, b = _norm(unit), _norm(line)
    return bool(a) and bool(b) and (a == b or a in b or b in a)


# --------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------

def always_chat(row: dict) -> dict:
    return {"routes": [CHAT], "whole": True, "why": ["always"], "stored": [], "chat_calls": 1, "chat_whole": True,
            "route": "chat", "reply": STUB_REPLY}


def score_row(row: dict, got: dict) -> dict:
    stored = got["stored"]
    tp = [u for u in stored if any(covers(u, r) for r in row["remember"])]
    fp = [u for u in stored if u not in tp and not any(covers(u, e) for e in row["either"])]
    recalled = [r for r in row["remember"] if any(covers(u, r) for u in stored)]
    violated = [n for n in row["never_store"] if any(covers(u, n) for u in stored)]
    return {"id": row["id"], "cell": row["cell"], "gold": row["route"], "route": got["route"],
            "ok": got["route"] == row["route"], "routes": got["routes"], "why": got["why"],
            "chat_whole": got["chat_whole"], "chat_calls": got["chat_calls"], "stored": stored,
            "tp": len(tp), "fp": len(fp), "remember": len(row["remember"]), "recalled": len(recalled),
            "never": len(row["never_store"]), "violated": violated}


def summarise(scored: list[dict], *, examples: bool, remember_routes=None) -> dict:
    """Per cell, then the pool: route accuracy (Wilson 95 %), remember precision and recall, and
    every never-store line that was stored. With ``remember_routes`` (row A41 v2: rows labelled
    chat) remember is scored on rows with those labels only, and ``chat_task_stores`` counts, on
    them, the stored sentences that are none of the row's remember lines."""
    def block(rows: list[dict]) -> dict:
        kept = rows if remember_routes is None else [r for r in rows if r["gold"] in remember_routes]
        tp, fp = sum(r["tp"] for r in kept), sum(r["fp"] for r in kept)
        rem, rec = sum(r["remember"] for r in kept), sum(r["recalled"] for r in kept)
        out = {"n": len(rows), "route": wilson(sum(r["ok"] for r in rows), len(rows)),
               "routes_given": dict(Counter(r["route"] for r in rows)),
               "remember_precision": wilson(tp, tp + fp), "remember_recall": wilson(rec, rem),
               "never_store_lines": sum(r["never"] for r in rows),
               "never_store_stored": sum(len(r["violated"]) for r in rows)}
        if remember_routes is not None:
            out.update({"remember_rows": len(kept), "chat_task_stores": fp})
        if examples:
            out["wrong"] = [{"id": r["id"], "gold": r["gold"], "route": r["route"], "routes": r["routes"],
                             "why": r["why"]} for r in rows if not r["ok"]]
            out["violations"] = [{"id": r["id"], "stored": v} for r in rows for v in r["violated"]]
            out["false_stores"] = [{"id": r["id"], "stored": r["stored"]} for r in rows if r["fp"]]
        return out

    cells = sorted({r["cell"] for r in scored})
    return {"cells": {c: block([r for r in scored if r["cell"] == c]) for c in cells}, "pool": block(scored)}


def run_set(rows: list[dict], minds: dict, *, examples: bool, arms=("system", "off", "always_chat"),
            remember_routes=None, reading: str | None = None) -> dict:
    """Every arm over one labelled set, each message read by ``reading`` (`run_turn`). The system
    arm keeps its records (and the v1 and v2 arms, the other halves of the paired comparisons)."""
    out = {}
    for arm in arms:
        scored = [score_row(row, always_chat(row) if arm == "always_chat"
                            else run_turn(minds[arm], row["text"], reading)) for row in rows]
        out[arm] = summarise(scored, examples=examples, remember_routes=remember_routes)
        if arm in ("system", "v1", "v2"):
            out[arm]["records"] = scored
    task_cells = sorted({r["cell"] for r in rows if r["route"] == "chat"})
    out["task_cells"] = task_cells
    out["ceiling"] = {"route": 1.0, "what": "the labels themselves: an oracle router"}
    return out


def task_stores(cells: dict, task: list[str]) -> dict:
    """Per task cell, the stored sentences that are none of the message's remember (or either) lines:
    a held-out set that labels only what to remember says by that that every other sentence of a task
    -- its statements, options and code -- is never to be stored. Read off `summarise`'s remember
    precision, whose n is everything stored and k what was a remember line."""
    return {c: cells[c]["remember_precision"]["n"] - cells[c]["remember_precision"]["k"] for c in task}


def bars(result: dict) -> dict:
    """The pre-registered bars on one labelled set, read off `run_set`.

    "No task statement, option line or code line ever stored" is read two ways and must hold both:
    the lines a set marks never-store (``never_store_stored``), and, in every message labelled
    ``chat``, any stored sentence that is not a remember line (`task_stores`), which is the only
    reading a set that labels remember lines alone allows. The second can always fail, so the clause
    is never passed by a set with nothing to check."""
    sys_cells, off_cells = result["system"]["cells"], result["off"]["cells"]
    per_cell = {c: sys_cells[c]["route"]["value"] for c in sys_cells}
    task = result["task_cells"]
    off_task = {c: off_cells[c]["route"]["value"] for c in task}
    pool = result["system"]["pool"]
    derived, derived_off = task_stores(sys_cells, task), task_stores(off_cells, task)
    return {"route_per_cell": per_cell, "route_bar": BAR_ROUTE,
            "route_passes": all(v is not None and v >= BAR_ROUTE for v in per_cell.values()),
            "never_store_lines": pool["never_store_lines"], "never_store_stored": pool["never_store_stored"],
            "task_stores": derived, "task_stores_off": derived_off,
            "never_store_passes": bool(task) and pool["never_store_stored"] == 0 and sum(derived.values()) == 0,
            "mutant_task_cells": off_task,
            "mutant_task_cells_failing": sorted(c for c, v in off_task.items() if v is None or v < BAR_ROUTE),
            "mutant_fails_every_task_cell": all(v is None or v < BAR_ROUTE for v in off_task.values()),
            "mutant_fails_task_bar": any(v is None or v < BAR_ROUTE for v in off_task.values())}


# --------------------------------------------------------------------------------------------
# A1-A3 dev episodes: byte-identical with the flag on
# --------------------------------------------------------------------------------------------

def a13_identity(limit: int | None) -> dict:
    """Every line and question of the pinned A1-A3 dev episodes through `turn_detail` with the
    flag off and on, each episode a fresh memory, the last six exchanges as history: replies,
    routes, recall ids and writes compared turn by turn. Plus the rule alone on every text."""
    from eval_clarify import a13_dev_episodes  # the pinned rebuild, checked against its sha

    eps = a13_dev_episodes()
    eps = eps[:limit] if limit else eps
    minds = {"off": stub_mind(whole_turn=False), "on": stub_mind(whole_turn=True)}
    got = {arm: [] for arm in minds}
    for arm, mind in minds.items():
        for ep in eps:
            mind.reset_memory()
            history: list = []
            turns = [(ln["text"], False) for ln in ep["lines"]] + [(q["question"], True) for q in ep["questions"]]
            for text, question in turns:
                reply, answers, routes = mind.turn_detail(text, history=history[-6:], assistant=True)
                got[arm].append((reply, tuple(routes), tuple(tuple(r.entry_id for r in a.recalled) for a in answers),
                                 tuple((w["sentence"], w["action"]) for w in mind.last_turn["writes"])))
                if question:
                    history.append((text, reply))
    changed = [i for i, (a, b) in enumerate(zip(got["off"], got["on"])) if a != b]
    texts = [ln["text"] for ep in eps for ln in ep["lines"]] + [q["question"] for ep in eps for q in ep["questions"]]
    plans = [whole_turn_plan(t) for t in texts]
    moved = [t for t, p in zip(texts, plans) if p["whole"] or p["ask"]]
    return {"episodes": len(eps), "turns": len(got["off"]), "changed_turns": len(changed),
            "rule_moves_texts": len(moved), "rule_moves_examples": moved[:10],
            "passes": not changed and not moved}


# --------------------------------------------------------------------------------------------
# A38 step 2's benchmark items
# --------------------------------------------------------------------------------------------

def _api(url: str, query: dict, *, tries: int = 8) -> dict:
    """One JSON request, waiting out the API's rate limit (HTTP 429) and its passing 5xx errors."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(query)}", timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if (exc.code != 429 and exc.code < 500) or attempt == tries - 1:
                raise
            time.sleep(min(60.0, 2.0 * 2 ** attempt))
    raise AssertionError("unreachable")


def fetch_rows(path: str, name: str | None, split: str, cache: Path) -> list[dict]:
    """A split's rows from the Hugging Face rows API, in dataset order, cached as JSON lines. The
    stand-in for `bench_general.load_hf` where `datasets` is not installed; `step1_check` then shows
    whether they are the rows step 1 drew from. No config name means the dataset's only config with
    that split, as `datasets.load_dataset` reads it."""
    out_path = cache / f"{path.replace('/', '__')}__{name or 'default'}__{split}.jsonl"
    if out_path.is_file():
        return read_jsonl(out_path)
    if name is None:
        configs = sorted({s["config"] for s in _api(SPLITS_API, {"dataset": path})["splits"] if s["split"] == split})
        if len(configs) != 1:
            raise SystemExit(f"{path}: no single config with a {split!r} split ({configs})")
        name = configs[0]
    rows: list[dict] = []
    total = None
    while total is None or len(rows) < total:
        page = _api(ROWS_API, {"dataset": path, "config": name, "split": split, "offset": len(rows), "length": 100})
        total = int(page["num_rows_total"])
        if not page["rows"]:
            raise SystemExit(f"{path} {split}: the rows API stopped at {len(rows)} of {total}")
        for r in page["rows"]:
            if r.get("truncated_cells"):
                raise SystemExit(f"{path} {split}: row {r['row_idx']} came back truncated")
            if r["row_idx"] != len(rows):
                raise SystemExit(f"{path} {split}: row {r['row_idx']} out of order")
            rows.append(r["row"])
        time.sleep(0.5)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out_path)
    return rows


def bench_items(*, fetch: bool, cache: Path, seed: int, tasks=None) -> tuple[dict | None, dict]:
    """A38 step 2's items through `bench_product.build_items`, or None and why not. ``tasks`` is
    every task by default; a subset is recorded as one (``tasks_not_run``)."""
    import bench_general as BG
    import bench_product as P

    tasks = list(P.TASKS if not tasks else tasks)
    try:
        import datasets  # noqa: F401
        source = "datasets"
    except ImportError:
        if not fetch:
            return None, {"ran": False, "why": "no `datasets` library here and --fetch-rows not given"}
        BG.load_hf = lambda path, name, split: fetch_rows(path, name, split, cache)
        source = f"rows API ({ROWS_API}), cached in {cache}"
    items = P.build_items(tasks, seed=seed)
    check = P.step1_check(items, ROOT / STEP1)
    return items, {"ran": True, "source": source, "seed": seed, "tasks": tasks,
                   "tasks_not_run": [t for t in P.TASKS if t not in tasks], "step1_check": check,
                   "step1_problems": P.step1_problems(check, limited_run=False)}


def bench(items: dict, minds: dict, arms=("system", "off")) -> dict:
    """Each item's prompt as a first turn, every arm: chat means one chat call with the whole prompt
    and no piece told or asked."""
    out = {}
    for task, its in items.items():
        rows = {}
        for arm in arms:
            got = [run_turn(minds[arm], it.prompt) for it in its]
            ok = [g["routes"] == [CHAT] and g["chat_calls"] == 1 for g in got]
            rows[arm] = {"chat": wilson(sum(ok), len(ok)),
                         "any_told": sum(TELL in g["routes"] for g in got),
                         "any_asked": sum(ASK in g["routes"] for g in got),
                         "mean_pieces": float(np.mean([len(g["routes"]) for g in got])) if got else None,
                         "stored": sum(len(g["stored"]) for g in got),
                         "why": dict(Counter(w for g in got for w in g["why"]))}
            if arm == "system":
                rows[arm]["not_chat"] = [{"id": it.id, "routes": g["routes"], "why": g["why"]}
                                         for it, g in zip(its, got) if not (g["routes"] == [CHAT])][:10]
        out[task] = rows
    n = sum(len(its) for its in items.values())
    k = sum(out[t]["system"]["chat"]["k"] for t in out)
    out["pool"] = {arm: wilson(sum(out[t][arm]["chat"]["k"] for t in items), n) for arm in arms}
    out["passes"] = all(out[t]["system"]["chat"]["value"] >= BAR_BENCH for t in items) and k / n >= BAR_BENCH
    return out


# --------------------------------------------------------------------------------------------
# leak
# --------------------------------------------------------------------------------------------

def _trigrams(text: str) -> set:
    w = [t for t in _norm(text).split() if len(t) > 2]
    return set(zip(w, w[1:], w[2:]))


def leak(dev: list[dict], test: list[dict]) -> dict:
    """Which held-out messages are dev messages (the two authors share the pre-registration's own
    example, "My sister lives in Oslo. Write her a birthday poem."), and how many share a content
    3-gram with dev (reported: a benchmark's template is shared by design). The bars are read on the
    whole held-out set, as registered; `disjoint` re-reads them without the identical messages."""
    seen = {_norm(r["text"]) for r in dev}
    same = [r["id"] for r in test if _norm(r["text"]) in seen]
    dev3 = set().union(*(_trigrams(r["text"]) for r in dev))
    shared = [r["id"] for r in test if _trigrams(r["text"]) & dev3]
    return {"identical_messages": len(same), "identical_ids": same, "test_messages_sharing_a_3gram": len(shared),
            "n_test": len(test),
            "what": "the rule was written on dev by its author; the held-out set by an independent author who did not "
                    "read the rule, and it is scored once"}


def disjoint(result: dict, ids: list[str]) -> dict | None:
    """The system arm's per-cell route accuracy and never-store count without ``ids``."""
    if not ids:
        return None
    rows = [r for r in result["system"]["records"] if r["id"] not in set(ids)]
    got = summarise(rows, examples=False)
    return {"excluded": ids, "route_per_cell": {c: v["route"]["value"] for c, v in got["cells"].items()},
            "route_passes": all(v["route"]["value"] >= BAR_ROUTE for v in got["cells"].values()),
            "never_store_stored": got["pool"]["never_store_stored"]}


# --------------------------------------------------------------------------------------------
# row A41 v2
# --------------------------------------------------------------------------------------------

def minds_v2() -> dict:
    return {"system": stub_mind(whole_turn=WHOLE_TURN_V2), "v1": stub_mind(whole_turn=True),
            "off": stub_mind(whole_turn=False)}


def sign_test(b: int, c: int) -> float:
    """Exact two-sided sign test on ``b`` and ``c`` discordant pairs."""
    from math import comb

    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def paired(system: list[dict], v1: list[dict], *, name: str = "v2", other: str = "v1") -> dict:
    """The same messages through the system (``name``: v2, or v3) and ``other``: how many each alone
    routed right, pooled and per cell, with the exact sign test on the pool. "Beats v1" is the
    system's pool above the other's, as the shipping standard reads it; the test says how sure."""
    by_id = {r["id"]: r for r in v1}
    rows = [(r, by_id[r["id"]]) for r in system]

    def count(pairs) -> dict:
        only_a = sum(a["ok"] and not b["ok"] for a, b in pairs)
        only_b = sum(b["ok"] and not a["ok"] for a, b in pairs)
        return {"n": len(pairs), name: sum(a["ok"] for a, _ in pairs), other: sum(b["ok"] for _, b in pairs),
                f"only_{name}": only_a, f"only_{other}": only_b}

    pool = count(rows)
    pool["sign_test_p"] = sign_test(pool[f"only_{name}"], pool[f"only_{other}"])
    cells = sorted({a["cell"] for a, _ in rows})
    per_cell = {c: count([(a, b) for a, b in rows if a["cell"] == c]) for c in cells}
    return {"pool": pool, "cells": per_cell, f"beats_{other}": pool[name] > pool[other],
            f"cells_{name}_below_{other}": sorted(c for c, v in per_cell.items() if v[name] < v[other])}


def side_by_side(result: dict, arms=ARMS_V2) -> dict:
    """Route correct per cell for every arm, the table the row is read from."""
    cells = sorted(result["system"]["cells"])
    table = {c: {"n": result["system"]["cells"][c]["n"],
                 **{arm: result[arm]["cells"][c]["route"]["value"] for arm in arms}} for c in cells}
    table["pool"] = {"n": result["system"]["pool"]["n"],
                     **{arm: result[arm]["pool"]["route"]["value"] for arm in arms}}
    return table


def bars_v2(result: dict) -> dict:
    """v2's bars on one labelled set (as v1's, `bars`): route correct >= 0.95 per cell; no task,
    option or code line stored, read on rows labelled chat (a stored sentence that is none of the
    row's remember lines, and any line a set marks never-store); and the mutant, v1's rule, failing
    the per-cell bar on the casual cells."""
    sys_cells, v1_cells = result["system"]["cells"], result["v1"]["cells"]
    per_cell = {c: v["route"]["value"] for c, v in sys_cells.items()}
    mutant = {c: v1_cells[c]["route"]["value"] for c in sys_cells}
    stores = {c: v["chat_task_stores"] for c, v in sys_cells.items()}
    chat_rows = result["system"]["pool"]["remember_rows"]
    pool = result["system"]["pool"]
    return {"route_per_cell": per_cell, "route_bar": BAR_ROUTE,
            "route_passes": all(v is not None and v >= BAR_ROUTE for v in per_cell.values()),
            "never_store_lines": pool["never_store_lines"], "never_store_stored": pool["never_store_stored"],
            "chat_rows": chat_rows, "task_stores": stores,
            "task_stores_v1": {c: v["chat_task_stores"] for c, v in v1_cells.items()},
            "task_stores_off": {c: v["chat_task_stores"] for c, v in result["off"]["cells"].items()},
            "never_store_passes": chat_rows > 0 and pool["never_store_stored"] == 0 and sum(stores.values()) == 0,
            "mutant_cells": mutant,
            "mutant_cells_failing": sorted(c for c, v in mutant.items() if v is None or v < BAR_ROUTE),
            "mutant_fails_route_bar": any(v is None or v < BAR_ROUTE for v in mutant.values()),
            "mutant_fails_every_cell": all(v is None or v < BAR_ROUTE for v in mutant.values()),
            "remember_precision": pool["remember_precision"], "remember_recall": pool["remember_recall"],
            "remember_read_on": "rows labelled chat (pre-registered)"}


def score_v2(rows: list[dict], minds: dict) -> dict:
    """One labelled set through every arm, every arm's pieces read as v2 reads them (`filler`)."""
    out = run_set(rows, minds, examples=True, arms=ARMS_V2, remember_routes=REMEMBER_ROUTES_V2,
                  reading=WHOLE_TURN_V2)
    out["bars"] = bars_v2(out)
    out["paired"] = paired(out["system"]["records"], out["v1"]["records"])
    out["side_by_side"] = side_by_side(out)
    return out


# A1-A3's own labels: a fact or an update is told, a question asked; noise is not stored.
A13_LABEL = {"fact": TELL, "update": TELL, "question": ASK}


def a13_changes(off: list, on: list, meta: list) -> dict:
    """Every turn ``on`` changed against ``off``, classed against the episode's labels: toward the
    label (a fix: a question asked, a fact or an update newly told), away from it (a regression: a
    fact or an update no longer told among them), noise newly stored (a regression), a question newly
    told (a regression), and turns whose route held but whose reply, recall or writes moved (knock-on
    of a change earlier in the same episode, or a regression when there was none)."""
    classes: Counter = Counter()
    examples: dict = {}
    moved_eps: set = set()
    for (a, b), (ep, text, kind) in zip(zip(off, on), meta):
        if a == b:
            continue
        r_off, r_on = list(a[1]), list(b[1])
        if r_off == r_on:
            cls = "knock_on" if ep in moved_eps else "changed_without_route_change"
        else:
            moved_eps.add(ep)
            want = A13_LABEL.get(kind)
            if kind == "noise":
                cls = "noise_newly_told" if TELL in r_on and TELL not in r_off else "noise_moved"
            elif want == TELL and (TELL in r_on) != (TELL in r_off):
                cls = "toward_label" if TELL in r_on else "away_from_label"
            elif TELL in r_on and TELL not in r_off:
                cls = "newly_told"
            elif all(r == want for r in r_on):
                cls = "toward_label"
            elif all(r == want for r in r_off):
                cls = "away_from_label"
            else:
                cls = "other"
        classes[cls] += 1
        if len(examples.setdefault(cls, [])) < 8:
            examples[cls].append({"kind": kind, "text": text, "off": r_off, "on": r_on})
    regressions = sum(classes[c] for c in ("away_from_label", "noise_newly_told", "newly_told",
                                           "changed_without_route_change"))
    return {"changed_turns": sum(classes.values()), "classes": dict(classes), "examples": examples,
            "episodes_with_a_route_change": len(moved_eps), "regressions": regressions}


def a13_replay(eps: list[dict], minds: dict) -> tuple[dict, list]:
    """Every line and question of ``eps`` through each mind, as `a13_identity` replays them: each
    episode a fresh memory, the last six exchanges as history. Returns each arm's turns (reply,
    routes, recall ids, writes) and each turn's (episode, text, kind)."""
    got: dict = {arm: [] for arm in minds}
    meta: list = []
    for arm, mind in minds.items():
        for e, ep in enumerate(eps):
            mind.reset_memory()
            history: list = []
            turns = ([(ln["text"], False, ln["type"]) for ln in ep["lines"]]
                     + [(q["question"], True, "question") for q in ep["questions"]])
            for text, question, kind in turns:
                reply, answers, routes = mind.turn_detail(text, history=history[-6:], assistant=True)
                got[arm].append((reply, tuple(routes), tuple(tuple(r.entry_id for r in a.recalled) for a in answers),
                                 tuple((w["sentence"], w["action"]) for w in mind.last_turn["writes"])))
                if arm == next(iter(minds)):
                    meta.append((e, text, kind))
                if question:
                    history.append((text, reply))
    return got, meta


def a13_identity_v2(limit: int | None) -> dict:
    """The pinned A1-A3 dev episodes through off, v1 and v2, as `a13_identity` replays them. The
    registered bar is v2 against off byte-identical (0 changed turns); `a13_changes` classes what
    changed, which is how "without a regression on A1-A3" is read. v1 against off is replayed beside
    it. ``rule_moves_texts`` counts the texts v2's plan alone routes otherwise than decision 18."""
    from eval_clarify import a13_dev_episodes  # the pinned rebuild, checked against its sha

    eps = a13_dev_episodes()
    eps = eps[:limit] if limit else eps
    minds = {"off": stub_mind(whole_turn=False), "v1": stub_mind(whole_turn=True),
             "v2": stub_mind(whole_turn=WHOLE_TURN_V2)}
    got, meta = a13_replay(eps, minds)
    v2 = a13_changes(got["off"], got["v2"], meta)
    v1 = a13_changes(got["off"], got["v1"], meta)
    texts = sorted({text for _, text, _ in meta})
    moved = []
    for t in texts:
        plan = whole_turn_plan_v2(t)
        if plan["whole"] or plan["pieces"] != split_sentences(t) or plan["routes"] != [route(p) for p in plan["pieces"]]:
            moved.append(t)
    return {"episodes": len(eps), "turns": len(got["off"]), "changed_turns": v2["changed_turns"],
            "passes": v2["changed_turns"] == 0, "v2_against_off": v2, "v1_against_off": v1,
            "no_regression": v2["regressions"] == 0, "rule_moves_texts": len(moved), "rule_moves_examples": moved[:20]}


def overall_v2(report: dict) -> None:
    """The row's bars (as v1's, with the benchmark per task) and the shipping reading."""
    t, b, a = report["test"]["bars"], report["bench"], report["a13_identity"]
    report["bars"] = {
        "route_per_cell": t["route_passes"], "never_stored": t["never_store_passes"],
        "a13_identical": a["passes"],
        "bench_chat_per_task": b.get("passes") if b.get("ran") else None,
        "mutant_v1_fails_casual_cells": t["mutant_fails_route_bar"],
        "mutant_v1_fails_every_casual_cell": t["mutant_fails_every_cell"]}
    report["passes"] = all(v for k, v in report["bars"].items() if k != "mutant_v1_fails_every_casual_cell")
    beats = report["test"]["paired"]["beats_v1"]
    report["ship_reading"] = {
        "standard": "ships into the chat verb if it beats v1 on the held-out set without a regression on A1-A3 "
                    "(the product-decision standard v1 shipped under); the manager decides",
        "beats_v1": beats, "paired": report["test"]["paired"]["pool"],
        "a13_regressions": a["v2_against_off"]["regressions"], "a13_no_regression": a["no_regression"],
        "meets_standard": bool(beats and a["no_regression"])}


def main_v2(args) -> int:
    """Row A41 v2: dev (and, asked, the A1-A3 replay and the benchmark items) or the one check."""
    out_path = Path(args.json or OUT_V2["check" if args.mode == "check" else "dev"])
    fingerprint = whole_turn_fingerprint(WHOLE_TURN_V2)
    minds = minds_v2()
    report = {"script": "scripts/eval_routing.py", "row": "A41 v2", "mode": args.mode, "config": vars(args),
              "pre_registration": "docs/plan/endgame.md, 'A41 v2, pre-registered 2026-10-01 before any code: casual "
                                  "writing'",
              "rule": {"fingerprint": fingerprint, "v1_fingerprint": whole_turn_fingerprint(WHOLE_TURN_V1),
                       "where": "src/jepa/mind/system.py, row A41 v2 (whole_turn_plan_v2)"},
              "arms": {"system": "whole_turn='v2'", "v1": "whole_turn=True (v1): a floor and the mutant",
                       "off": "whole_turn=False: the floor", "always_chat": "every message whole to chat (computed)",
                       "ceiling": "the labels, 1.0 by construction"},
              "gate": "none: every sentence offered to the write gate is stored, so 'stored' means 'offered'",
              "started_unix": START}
    paths = [p for p in str(args.dev).split(",") if p]
    dev_rows: list[dict] = []
    report["dev"] = {}
    for path in paths:
        full = Path(path) if Path(path).is_absolute() else ROOT / path
        rows = load_set(full)
        dev_rows.extend(rows)
        say(f"dev {path}: {len(rows)} messages, {len({r['cell'] for r in rows})} cells")
        got = score_v2(rows, minds)
        got["file"] = {"path": path, "sha256": sha256(full)}
        report["dev"][path] = got
        for cell, row in got["side_by_side"].items():
            say(f"  {cell:26s} v2 {row['system']:.3f}  v1 {row['v1']:.3f}  off {row['off']:.3f}")
    if args.mode == "dev":
        if args.a13:
            say("A1-A3 dev episodes: off, v1 and v2")
            report["a13_identity"] = a13_identity_v2(args.a13_limit)
            say(f"  v2 changed {report['a13_identity']['changed_turns']} of {report['a13_identity']['turns']} turns: "
                f"{report['a13_identity']['v2_against_off']['classes']}")
        if args.bench:
            items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                      tasks=args.bench_tasks)
            report["bench"] = meta
            if items is not None:
                report["bench"].update(bench(items, minds, arms=("system", "v1", "off")))
                say("bench to chat, v2: " + ", ".join(f"{t} {report['bench'][t]['system']['chat']['value']:.3f}"
                                                      for t in items))
        write_json(out_path, report)
        say(f"wrote {out_path}")
        return 0

    test_path = Path(args.test) if Path(args.test).is_absolute() else ROOT / args.test
    if not test_path.is_file():
        say(f"no held-out set at {args.test}")
        return 2
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    if (old.get("test") or {}).get("ran") and old.get("rule", {}).get("fingerprint") != fingerprint:
        say("the held-out set was scored under another rule; a revised rule needs a fresh held-out set")
        return EXIT_REFUSED
    test = load_set(test_path)
    report["leak"] = leak(dev_rows, test)
    say(f"test: {len(test)} messages, cells {dict(Counter(r['cell'] for r in test))}")
    report["test"] = score_v2(test, minds)
    report["test"].update({"ran": True, "file": {"path": args.test, "sha256": sha256(test_path)},
                           "runs": int((old.get("test") or {}).get("runs", 0)) + 1,
                           "remember_note": "the held-out author filled remember on every row; it is scored on rows "
                                            "labelled chat only, as pre-registered"})
    report["test"]["disjoint"] = disjoint(report["test"], report["leak"]["identical_ids"])
    for cell, row in report["test"]["side_by_side"].items():
        say(f"  test {cell:26s} v2 {row['system']:.3f}  v1 {row['v1']:.3f}  off {row['off']:.3f}  "
            f"always-chat {row['always_chat']:.3f}")
    write_json(out_path, report)

    say("A1-A3 dev episodes: off, v1 and v2")
    report["a13_identity"] = a13_identity_v2(args.a13_limit)
    say(f"  v2 changed {report['a13_identity']['changed_turns']} of {report['a13_identity']['turns']} turns: "
        f"{report['a13_identity']['v2_against_off']['classes']}")
    write_json(out_path, report)

    if args.skip_bench:
        report["bench"] = {"ran": False, "why": "--skip-bench"}
    else:
        items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                  tasks=args.bench_tasks)
        report["bench"] = meta
        if items is not None:
            say("A38 benchmark items: " + ", ".join(f"{t} {len(v)}" for t, v in items.items()))
            report["bench"].update(bench(items, minds, arms=("system", "v1", "off")))
    overall_v2(report)
    report["finished_unix"] = time.time()
    write_json(out_path, report)
    say(f"bars {report['bars']} -> passes {report['passes']}; ship reading {report['ship_reading']['meets_standard']}; "
        f"wrote {out_path}")
    return 0


# --------------------------------------------------------------------------------------------
# row A41 v3
# --------------------------------------------------------------------------------------------

def minds_v3() -> dict:
    return {"system": stub_mind(whole_turn=WHOLE_TURN_V3), "v2": stub_mind(whole_turn=WHOLE_TURN_V2),
            "v1": stub_mind(whole_turn=True), "off": stub_mind(whole_turn=False)}


def bars_v3(result: dict) -> dict:
    """v3's bars on one labelled set (`docs/plan/endgame.md`, "A41 v3, pre-registered"): route correct
    pooled >= 0.85 and no cell below v1's (bar 1); task, option and code lines stored no more than v1's,
    read as v2's are (bar 4); the mutant, v1's rule, failing the casual cells. v2's cells and stores
    are reported beside them, and so is v2's per-cell bar of 0.95, which v3 does not carry."""
    sys_cells, v1_cells, v2_cells = (result[arm]["cells"] for arm in ("system", "v1", "v2"))
    per_cell = {c: v["route"]["value"] for c, v in sys_cells.items()}
    v1 = {c: v1_cells[c]["route"]["value"] for c in sys_cells}
    v2 = {c: v2_cells[c]["route"]["value"] for c in sys_cells}
    stores = {arm: {c: v["chat_task_stores"] for c, v in result[arm]["cells"].items()} for arm in ("system", "v1", "v2")}
    pools = {arm: result[arm]["pool"] for arm in ("system", "v1", "v2")}
    stored = {arm: sum(stores[arm].values()) + pools[arm]["never_store_stored"] for arm in stores}
    return {"route_per_cell": per_cell, "route_pool": pools["system"]["route"], "pool_bar": BAR_POOL_V3,
            "pool_passes": pools["system"]["route"]["value"] is not None
            and pools["system"]["route"]["value"] >= BAR_POOL_V3,
            "v1_per_cell": v1, "v2_per_cell": v2,
            "cells_below_v1": sorted(c for c in per_cell if per_cell[c] < v1[c]),
            "no_cell_below_v1": all(per_cell[c] >= v1[c] for c in per_cell),
            "cells_below_v2": sorted(c for c in per_cell if per_cell[c] < v2[c]),
            "task_stores": stores["system"], "task_stores_v1": stores["v1"], "task_stores_v2": stores["v2"],
            "never_store_stored": {arm: pools[arm]["never_store_stored"] for arm in pools},
            "stored_task_lines": stored, "stores_within_v1": stored["system"] <= stored["v1"],
            "chat_rows": pools["system"]["remember_rows"],
            "mutant_cells": v1, "mutant_cells_failing": sorted(c for c, v in v1.items() if v is None or v < BAR_ROUTE),
            "mutant_fails_route_bar": any(v is None or v < BAR_ROUTE for v in v1.values()),
            "mutant_fails_every_cell": all(v is None or v < BAR_ROUTE for v in v1.values()),
            # v3's own bar 1, read on the mutant (v1's rule on the v3 set): it must fall under the pool bar.
            "mutant_pool": pools["v1"]["route"],
            "mutant_fails_pool_bar": pools["v1"]["route"]["value"] is None or pools["v1"]["route"]["value"] < BAR_POOL_V3,
            "v2_bar_per_cell_095": all(v is not None and v >= BAR_ROUTE for v in per_cell.values()),
            "remember_precision": pools["system"]["remember_precision"],
            "remember_recall": pools["system"]["remember_recall"],
            "remember_read_on": "rows labelled chat (as v2's)"}


def score_v3(rows: list[dict], minds: dict) -> dict:
    """One labelled set through every arm, every arm's pieces read as v3 reads them (`filler`), with
    v3 paired against v1 and against v2."""
    out = run_set(rows, minds, examples=True, arms=ARMS_V3, remember_routes=REMEMBER_ROUTES_V2,
                  reading=WHOLE_TURN_V3)
    out["bars"] = bars_v3(out)
    out["paired"] = {other: paired(out["system"]["records"], out[other]["records"], name="v3", other=other)
                     for other in ("v1", "v2")}
    out["side_by_side"] = side_by_side(out, ARMS_V3)
    return out


def a13_identity_v3(limit: int | None) -> dict:
    """The pinned A1-A3 dev episodes through off, v1 and v3, as `a13_identity_v2` replays them:
    every turn v3 changes against off and against v1, classed against the episode's labels. The
    turn-by-turn twin of the guard plan (`guard_plan`), on dev, with the stub's knock-on."""
    from eval_clarify import a13_dev_episodes  # the pinned rebuild, checked against its sha

    eps = a13_dev_episodes()
    eps = eps[:limit] if limit else eps
    minds = {"off": stub_mind(whole_turn=False), "v1": stub_mind(whole_turn=True),
             "v3": stub_mind(whole_turn=WHOLE_TURN_V3)}
    got, meta = a13_replay(eps, minds)
    v3 = a13_changes(got["off"], got["v3"], meta)
    against_v1 = a13_changes(got["v1"], got["v3"], meta)
    texts = sorted({text for _, text, _ in meta})
    moved = []
    for t in texts:
        plan = whole_turn_plan_v3(t)
        if plan["whole"] or plan["pieces"] != split_sentences(t) or plan["routes"] != [route(p) for p in plan["pieces"]]:
            moved.append(t)
    return {"episodes": len(eps), "turns": len(got["off"]), "changed_turns": v3["changed_turns"],
            "v3_against_off": v3, "v1_against_off": a13_changes(got["off"], got["v1"], meta),
            "v3_against_v1": against_v1, "no_regression_against_v1": against_v1["regressions"] == 0,
            "rule_moves_texts": len(moved), "rule_moves_examples": moved[:20]}


def overall_v3(report: dict) -> None:
    """Bars 1, 3 and 4 and the mutant. Bar 2, the guard plan on A1-A3's test templates, is its own
    run (``--mode guard-plan --rule v3``)."""
    t, b = report["test"]["bars"], report["bench"]
    report["bars"] = {
        "route_pool": t["pool_passes"], "no_cell_below_v1": t["no_cell_below_v1"],
        "stores_within_v1": t["stores_within_v1"],
        "bench_chat_per_task": b.get("passes") if b.get("ran") else None,
        "mutant_v1_fails_casual_cells": t["mutant_fails_route_bar"],
        "mutant_v1_fails_every_casual_cell": t["mutant_fails_every_cell"]}
    report["passes"] = all(v for k, v in report["bars"].items() if k != "mutant_v1_fails_every_casual_cell")
    report["bar_2"] = ("the guard plan on A1-A3's test templates against v1 (0 facts routed away from tell, 0 question "
                       "regressions): --mode guard-plan --rule v3, its own run")
    report["ship_reading"] = {
        "standard": "ships into the chat verb when bars 1-4 hold and the GPU A1-A3 guard passes A33's guard bars "
                    "(v1 against v3, paired); the manager decides",
        "bars_1_3_4": report["passes"], "paired_v1": report["test"]["paired"]["v1"]["pool"],
        "paired_v2": report["test"]["paired"]["v2"]["pool"]}


def main_v3(args) -> int:
    """Row A41 v3: dev (and, asked, the A1-A3 replay and the benchmark items) or the one check."""
    out_path = Path(args.json or OUT_V3["check" if args.mode == "check" else "dev"])
    fingerprint = whole_turn_fingerprint(WHOLE_TURN_V3)
    minds = minds_v3()
    report = {"script": "scripts/eval_routing.py", "row": "A41 v3", "mode": args.mode, "config": vars(args),
              "pre_registration": "docs/plan/endgame.md, 'A41 v3, pre-registered 2026-10-01 before any code: v2's "
                                  "casual reading without its A1-A3 regressions'",
              "rule": {"fingerprint": fingerprint, "v2_fingerprint": whole_turn_fingerprint(WHOLE_TURN_V2),
                       "v1_fingerprint": whole_turn_fingerprint(WHOLE_TURN_V1),
                       "where": "src/jepa/mind/system.py, row A41 v3 (whole_turn_plan_v3)"},
              "arms": {"system": "whole_turn='v3'", "v2": "whole_turn='v2': reported beside",
                       "v1": "whole_turn=True (v1): the floor bar 1 reads, and the mutant",
                       "off": "whole_turn=False: the floor", "always_chat": "every message whole to chat (computed)",
                       "ceiling": "the labels, 1.0 by construction"},
              "gate": "none: every sentence offered to the write gate is stored, so 'stored' means 'offered'",
              "started_unix": START}
    paths = [p for p in str(args.dev).split(",") if p]
    dev_rows: list[dict] = []
    report["dev"] = {}
    for path in paths:
        full = Path(path) if Path(path).is_absolute() else ROOT / path
        rows = load_set(full)
        dev_rows.extend(rows)
        say(f"dev {path}: {len(rows)} messages, {len({r['cell'] for r in rows})} cells")
        got = score_v3(rows, minds)
        got["file"] = {"path": path, "sha256": sha256(full)}
        report["dev"][path] = got
        for cell, row in got["side_by_side"].items():
            say(f"  {cell:26s} v3 {row['system']:.3f}  v2 {row['v2']:.3f}  v1 {row['v1']:.3f}  off {row['off']:.3f}")
    if args.mode == "dev":
        if args.a13:
            say("A1-A3 dev episodes: off, v1 and v3")
            report["a13_identity"] = a13_identity_v3(args.a13_limit)
            a = report["a13_identity"]
            say(f"  v3 changed {a['changed_turns']} of {a['turns']} turns against off: "
                f"{a['v3_against_off']['classes']}; against v1: {a['v3_against_v1']['classes']}")
        if args.bench:
            items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                      tasks=args.bench_tasks)
            report["bench"] = meta
            if items is not None:
                report["bench"].update(bench(items, minds, arms=("system", "v2", "v1", "off")))
                say("bench to chat, v3: " + ", ".join(f"{t} {report['bench'][t]['system']['chat']['value']:.3f}"
                                                      for t in items))
        write_json(out_path, report)
        say(f"wrote {out_path}")
        return 0

    test_path = Path(args.test) if Path(args.test).is_absolute() else ROOT / args.test
    if not test_path.is_file():
        say(f"no held-out set at {args.test}")
        return 2
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    if (old.get("test") or {}).get("ran") and old.get("rule", {}).get("fingerprint") != fingerprint:
        say("the held-out set was scored under another rule; a revised rule needs a fresh held-out set")
        return EXIT_REFUSED
    test = load_set(test_path)
    report["leak"] = leak(dev_rows, test)
    say(f"test: {len(test)} messages, cells {dict(Counter(r['cell'] for r in test))}")
    report["test"] = score_v3(test, minds)
    report["test"].update({"ran": True, "file": {"path": args.test, "sha256": sha256(test_path)},
                           "runs": int((old.get("test") or {}).get("runs", 0)) + 1,
                           "remember_note": "remember is scored on rows labelled chat only, as v2's"})
    report["test"]["disjoint"] = disjoint(report["test"], report["leak"]["identical_ids"])
    for cell, row in report["test"]["side_by_side"].items():
        say(f"  test {cell:26s} v3 {row['system']:.3f}  v2 {row['v2']:.3f}  v1 {row['v1']:.3f}  off {row['off']:.3f}  "
            f"always-chat {row['always_chat']:.3f}")
    write_json(out_path, report)

    say("A1-A3 dev episodes: off, v1 and v3")
    report["a13_identity"] = a13_identity_v3(args.a13_limit)
    write_json(out_path, report)

    if args.skip_bench:
        report["bench"] = {"ran": False, "why": "--skip-bench"}
    else:
        items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                  tasks=args.bench_tasks)
        report["bench"] = meta
        if items is not None:
            say("A38 benchmark items: " + ", ".join(f"{t} {len(v)}" for t, v in items.items()))
            report["bench"].update(bench(items, minds, arms=("system", "v2", "v1", "off")))
    overall_v3(report)
    report["finished_unix"] = time.time()
    write_json(out_path, report)
    say(f"bars {report['bars']} -> bars 1, 3 and 4 pass {report['passes']}; wrote {out_path}")
    return 0


# --------------------------------------------------------------------------------------------
# row A41 v1.1
# --------------------------------------------------------------------------------------------

def minds_v11() -> dict:
    return {"system": stub_mind(whole_turn=WHOLE_TURN_V11), "v1": stub_mind(whole_turn=True),
            "off": stub_mind(whole_turn=False)}


def turn_v11(mind: Mind, text: str) -> dict:
    """`run_turn`, with what the chat route was handed, call by call."""
    got = run_turn(mind, text)
    got["conversed"] = list(mind.conversed)
    return got


def _squash(text: str) -> str:
    return " ".join(str(text).split())


def to_chat_whole(text: str, got: dict) -> bool:
    """Did the message reach the chat route whole: one chat call, handed the whole message, and nothing
    asked? A statement told beside it is allowed, as v1 tells one inside a task (``strict`` in the
    artefacts reads ``routes == ["chat"]`` and nothing stored as well)."""
    return got["chat_calls"] == 1 and ASK not in got["routes"] and _squash(got["conversed"][0]) == _squash(text)


def same_turn(a: dict, b: dict) -> bool:
    """Two turns of one message alike in everything the routing decides: routes, what was stored,
    what the chat route was handed, the reply."""
    keys = ("routes", "whole", "why", "stored", "chat_calls", "conversed", "route", "reply")
    return all(a[k] == b[k] for k in keys)


def dev_kind_v11(path: Path) -> str:
    """How a dev file is read: ``labelled`` (an A41 JSONL set), ``long`` (an A39 script, cells on
    ``# cell:`` lines) or ``requests`` (one request a line, ``#`` lines skipped: A40's file)."""
    if path.suffix == ".jsonl":
        return "labelled"
    text = path.read_text(encoding="utf-8")
    return "long" if re.search(r"^# cell:", text, re.M) else "requests"


def load_v11_set(path) -> list[dict]:
    """Row A41 v1.1's held-out set: JSON lines with ``id``, ``cell`` (one of `CELLS_V11`), ``message``
    and ``route``, notes allowed. A row this cannot read stops the run with its keys and cell, and none
    of its text, before anything is scored."""
    rows = []
    for n, row in enumerate(read_jsonl(path)):
        missing = [k for k in ("id", "cell", "message", "route") if k not in row]
        unknown = sorted(set(row) - {"id", "cell", "message", "route"} - set(_NOTE_KEYS))
        if missing or unknown:
            raise SystemExit(f"row {n}: missing {missing}, keys this script does not read {unknown} "
                             f"(all keys: {sorted(row)})")
        if row["cell"] not in CELLS_V11:
            raise SystemExit(f"row {n}: cell {row['cell']!r} is not one of {CELLS_V11}")
        rows.append({"id": str(row["id"]), "cell": str(row["cell"]), "text": str(row["message"]),
                     "route": str(row["route"])})
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: ids repeat")
    return rows


def score_v11(rows: list[dict], minds: dict) -> dict:
    """Row A41 v1.1's bars 1 and 2 on one set of `load_v11_set` rows: the requests routed to chat whole
    (`to_chat_whole`) under v1.1, beside v1's and off's on the same rows; and every other row routed by
    v1.1 exactly as v1 routes it (`same_turn`). Ids, never texts, name the rows that miss."""
    recs = []
    for row in rows:
        got = {arm: turn_v11(minds[arm], row["text"]) for arm in ("system", "v1", "off")}
        recs.append({"id": row["id"], "cell": row["cell"], "request": row["cell"] == REQUEST_CELL_V11,
                     "chat": {arm: to_chat_whole(row["text"], g) for arm, g in got.items()},
                     "strict": {arm: g["routes"] == [CHAT] and not g["stored"] for arm, g in got.items()},
                     "same_as_v1": same_turn(got["system"], got["v1"]),
                     "routes": {arm: g["routes"] for arm, g in got.items()}, "why": got["system"]["why"]})
    req = [r for r in recs if r["request"]]
    rest = [r for r in recs if not r["request"]]
    requests = {"n": len(req), **{arm: wilson(sum(r["chat"][arm] for r in req), len(req))
                                   for arm in ("system", "v1", "off")},
                "strict": {arm: wilson(sum(r["strict"][arm] for r in req), len(req)) for arm in ("system", "v1")},
                "misses": [{"id": r["id"], "routes": r["routes"]["system"]} for r in req if not r["chat"]["system"]],
                "changed_from_v1": sum(not r["same_as_v1"] for r in req)}
    cells = sorted({r["cell"] for r in rest})
    others = {"n": len(rest), "same_as_v1": sum(r["same_as_v1"] for r in rest),
              "per_cell": {c: {"n": sum(r["cell"] == c for r in rest),
                               "same_as_v1": sum(r["same_as_v1"] for r in rest if r["cell"] == c)} for c in cells},
              "changed": [{"id": r["id"], "cell": r["cell"], "v1": r["routes"]["v1"], "v1.1": r["routes"]["system"]}
                          for r in rest if not r["same_as_v1"]]}
    value = requests["system"]["value"]
    v1 = requests["v1"]["value"]
    bars = {"requests_to_chat": value, "requests_bar": BAR_REQUESTS_V11,
            "requests_pass": value is not None and value >= BAR_REQUESTS_V11,
            "others_same_as_v1": others["same_as_v1"], "others_n": others["n"],
            "others_pass": others["n"] > 0 and others["same_as_v1"] == others["n"],
            "v1_requests_to_chat": v1,
            # Reported, not a bar of v1.1's: the set can tell v1.1 from the rule it extends.
            "mutant_v1_fails_requests_bar": v1 is None or v1 < BAR_REQUESTS_V11}
    return {"requests": requests, "others": others, "bars": bars, "records": recs}


def dev_long_v11(path: Path, minds: dict) -> dict:
    """An A39 long-answer script: per cell, the turns v1 and v1.1 route to chat whole; every request
    (explain, code) v1 sends away from chat and whether v1.1 still does; the tell and ask turns v1.1
    routes otherwise than v1 (none is the design)."""
    from build_long_answers import parse_script

    turns = parse_script(path)
    out: dict = {"cells": {}, "v1_away": [], "v11_away": [], "non_requests_changed": []}
    for t in turns:
        got = {arm: turn_v11(minds[arm], t["text"]) for arm in ("system", "v1")}
        chat = {arm: to_chat_whole(t["text"], g) for arm, g in got.items()}
        cell = out["cells"].setdefault(t["cell"], {"n": 0, "v1_to_chat": 0, "v11_to_chat": 0, "same_as_v1": 0})
        cell["n"] += 1
        cell["v1_to_chat"] += chat["v1"]
        cell["v11_to_chat"] += chat["system"]
        cell["same_as_v1"] += same_turn(got["system"], got["v1"])
        if t["cell"] in LONG_REQUEST_CELLS:
            if not chat["v1"]:
                out["v1_away"].append({"text": t["text"], "v1": got["v1"]["routes"], "v1.1": got["system"]["routes"]})
            if not chat["system"]:
                out["v11_away"].append({"text": t["text"], "v1.1": got["system"]["routes"]})
        elif not same_turn(got["system"], got["v1"]):
            out["non_requests_changed"].append({"text": t["text"], "cell": t["cell"]})
    requests = [t for t in turns if t["cell"] in LONG_REQUEST_CELLS]
    out.update({"requests": len(requests), "v1_away_n": len(out["v1_away"]), "v11_away_n": len(out["v11_away"])})
    return out


def dev_labelled_v11(path: Path, minds: dict) -> dict:
    """A spent A41 set: every row v1.1 handles otherwise than v1, classed against the row's label -- a
    fix (v1.1 right where v1 was wrong), a regression (the reverse), the same message route reached
    another way, or neither right -- with the per-cell table."""
    rows = load_set(path)
    changed = []
    table: dict = {}
    for row in rows:
        got = {arm: turn_v11(minds[arm], row["text"]) for arm in ("system", "v1")}
        ok = {arm: g["route"] == row["route"] for arm, g in got.items()}
        cell = table.setdefault(row["cell"], {"n": 0, "v1": 0, "v1.1": 0})
        cell["n"] += 1
        cell["v1"] += ok["v1"]
        cell["v1.1"] += ok["system"]
        if not same_turn(got["system"], got["v1"]):
            cls = ("fix" if ok["system"] and not ok["v1"] else "regression" if ok["v1"] and not ok["system"]
                   else "same_route" if got["system"]["route"] == got["v1"]["route"] else "neither")
            changed.append({"id": row["id"], "cell": row["cell"], "gold": row["route"], "v1": got["v1"]["route"],
                            "v1.1": got["system"]["route"], "class": cls})
    return {"n": len(rows), "cells": table, "changed": changed,
            "classes": dict(Counter(c["class"] for c in changed))}


def dev_requests_v11(path: Path, minds: dict) -> dict:
    """A file of requests, one a line (A40's independent requests): how many reach chat whole under v1
    and under v1.1, and the lines v1.1 still sends elsewhere."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not
             ln.lstrip().startswith("#")]
    got = [(ln, {arm: turn_v11(minds[arm], ln) for arm in ("system", "v1")}) for ln in lines]
    return {"n": len(lines), "v1_to_chat": sum(to_chat_whole(ln, g["v1"]) for ln, g in got),
            "v11_to_chat": sum(to_chat_whole(ln, g["system"]) for ln, g in got),
            "v11_away": [{"text": ln, "v1.1": g["system"]["routes"]} for ln, g in got
                         if not to_chat_whole(ln, g["system"])]}


def a13_dev_texts() -> list[dict]:
    """Every line and question of the pinned A1-A3 dev episodes, once each, for `leak`."""
    from eval_clarify import a13_dev_episodes

    eps = a13_dev_episodes()
    texts = {ln["text"] for ep in eps for ln in ep["lines"]} | {q["question"] for ep in eps for q in ep["questions"]}
    return [{"text": t} for t in sorted(texts)]


def a13_v11(limit: int | None, *, replay: bool) -> dict:
    """The pinned A1-A3 dev episodes against v1: the plan of every line and question (`guard_plan`,
    the gate the test templates get, here on dev and with examples) and, with ``replay``, every turn
    through the stub product (`a13_replay`): v1.1 changes nothing, by the bar."""
    from types import SimpleNamespace

    from eval_clarify import a13_dev_episodes  # the pinned rebuild, checked against its sha

    eps = a13_dev_episodes()
    eps = eps[:limit] if limit else eps
    units = [SimpleNamespace(lines=ep["lines"], questions=ep["questions"]) for ep in eps]
    plan = guard_plan(units, WHOLE_TURN_V11, keep=6)
    out = {"episodes": len(eps), "plan": plan,
           "plan_route_changes": plan["changed"]["line"] + plan["changed"]["question"]}
    if replay:
        got, meta = a13_replay(eps, {"v1": stub_mind(whole_turn=True), "v1.1": stub_mind(whole_turn=WHOLE_TURN_V11)})
        changes = a13_changes(got["v1"], got["v1.1"], meta)
        out.update({"turns": len(got["v1"]), "changed_turns": changes["changed_turns"], "replay": changes})
    out["passes"] = out["plan_route_changes"] == 0 and out.get("changed_turns", 0) == 0
    return out


def overall_v11(report: dict) -> None:
    """Bars 1, 2 and 4 on the held-out set and the benchmark items, and bar 3's dev half. Bar 3 on the
    A1-A3 test templates is its own run (``--mode guard-plan --rule v1.1``)."""
    t, b, a = report["test"]["bars"], report["bench"], report["a13"]
    report["bars"] = {"requests_to_chat_whole": t["requests_pass"], "others_as_v1": t["others_pass"],
                      "a13_dev_no_route_change": a["passes"],
                      "bench_chat_per_task": b.get("passes") if b.get("ran") else None}
    report["passes"] = all(report["bars"].values())
    report["bar_3_test_templates"] = ("0 A1-A3 route changes on the test templates: --mode guard-plan --rule v1.1 "
                                      "--episodes <A1-A3 test episodes>, its own run, counts only")
    report["v1_on_the_same_file"] = {"requests_to_chat_whole": t["v1_requests_to_chat"],
                                     "others_as_v1": "all, by definition",
                                     "fails_the_requests_bar": t["mutant_v1_fails_requests_bar"]}
    report["ship_reading"] = "ships into the chat verb if all four bars hold (pre-registered); the manager decides"


def main_v11(args) -> int:
    """Row A41 v1.1: dev (and, asked, the A1-A3 turn replay and the benchmark items) or the one check."""
    out_path = Path(args.json or OUT_V11["check" if args.mode == "check" else "dev"])
    fingerprint = whole_turn_fingerprint(WHOLE_TURN_V11)
    minds = minds_v11()
    report = {"script": "scripts/eval_routing.py", "row": "A41 v1.1", "mode": args.mode, "config": vars(args),
              "pre_registration": "docs/plan/endgame.md, 'A41 v1.1, pre-registered 2026-10-02 before any code: formal "
                                  "requests v1 misroutes, with no A1-A3 route changed'",
              "rule": {"fingerprint": fingerprint, "v1_fingerprint": whole_turn_fingerprint(WHOLE_TURN_V1),
                       "where": "src/jepa/mind/system.py, row A41 v1.1 (whole_turn_plan_v11, task_request_v11)"},
              "arms": {"system": "whole_turn='v1.1'", "v1": "whole_turn=True (v1): what every other message must equal",
                       "off": "whole_turn=False: the floor"},
              "chat_whole": "one chat call handed the whole message and nothing asked (to_chat_whole); 'strict' "
                            "also needs routes == ['chat'] and nothing stored",
              "gate": "none: every sentence offered to the write gate is stored, so 'stored' means 'offered'",
              "started_unix": START}
    report["dev"] = {}
    dev_texts: list[dict] = []
    for path in [p for p in str(args.dev).split(",") if p]:
        full = Path(path) if Path(path).is_absolute() else ROOT / path
        kind = dev_kind_v11(full)
        got = {"labelled": dev_labelled_v11, "long": dev_long_v11, "requests": dev_requests_v11}[kind](full, minds)
        got.update({"kind": kind, "file": {"path": path, "sha256": sha256(full)}})
        report["dev"][path] = got
        if kind == "labelled":
            dev_texts += [{"text": r["text"]} for r in load_set(full)]
            say(f"dev {path}: {got['n']} messages; changed from v1 {len(got['changed'])} {got['classes']}")
        elif kind == "long":
            from build_long_answers import parse_script

            dev_texts += [{"text": t["text"]} for t in parse_script(full)]
            say(f"dev {path}: {got['requests']} requests; v1 sends {got['v1_away_n']} away from chat, v1.1 "
                f"{got['v11_away_n']}; other turns changed {len(got['non_requests_changed'])}")
        else:
            dev_texts += [{"text": ln.strip()} for ln in full.read_text(encoding="utf-8").splitlines()
                          if ln.strip() and not ln.lstrip().startswith("#")]
            say(f"dev {path}: {got['n']} requests; to chat whole v1 {got['v1_to_chat']}, v1.1 {got['v11_to_chat']}")
    report["dev_summary"] = {
        "labelled_regressions": sum(d.get("classes", {}).get("regression", 0) for d in report["dev"].values()),
        "labelled_fixes": sum(d.get("classes", {}).get("fix", 0) for d in report["dev"].values()),
        "labelled_neither": sum(d.get("classes", {}).get("neither", 0) for d in report["dev"].values()),
        "long_requests": sum(d.get("requests", 0) for d in report["dev"].values()),
        "long_v1_away": sum(d.get("v1_away_n", 0) for d in report["dev"].values()),
        "long_v11_away": sum(d.get("v11_away_n", 0) for d in report["dev"].values()),
        "long_non_requests_changed": sum(len(d.get("non_requests_changed", [])) for d in report["dev"].values())}
    if args.mode == "dev":
        say("A1-A3 dev episodes against v1" + (": plan and turn replay" if args.a13 else ": plan"))
        report["a13"] = a13_v11(args.a13_limit, replay=args.a13)
        a = report["a13"]
        say(f"  route changes in the plan {a['plan_route_changes']}"
            + (f"; changed turns {a['changed_turns']} of {a['turns']}" if args.a13 else ""))
        if args.bench:
            items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                      tasks=args.bench_tasks)
            report["bench"] = meta
            if items is not None:
                report["bench"].update(bench(items, minds, arms=("system", "v1", "off")))
                say("bench to chat, v1.1: " + ", ".join(f"{t} {report['bench'][t]['system']['chat']['value']:.3f}"
                                                        for t in items))
        write_json(out_path, report)
        say(f"wrote {out_path}")
        return 0

    test_path = Path(args.test) if Path(args.test).is_absolute() else ROOT / args.test
    if not test_path.is_file():
        say(f"no held-out set at {args.test}")
        return 2
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    if (old.get("test") or {}).get("ran") and old.get("rule", {}).get("fingerprint") != fingerprint:
        say("the held-out set was scored under another rule; a revised rule needs a fresh held-out set")
        return EXIT_REFUSED
    test = load_v11_set(test_path)
    report["leak"] = leak(dev_texts, test)
    report["leak_a13_dev"] = leak(a13_dev_texts(), test)
    say(f"test: {len(test)} messages, cells {dict(Counter(r['cell'] for r in test))}; identical to a design message "
        f"{report['leak']['identical_messages']}, to an A1-A3 dev text {report['leak_a13_dev']['identical_messages']}")
    report["test"] = score_v11(test, minds)
    report["test"].update({"ran": True, "file": {"path": args.test, "sha256": sha256(test_path)},
                           "runs": int((old.get("test") or {}).get("runs", 0)) + 1})
    t = report["test"]
    say(f"  requests to chat whole: v1.1 {t['requests']['system']['value']}, v1 {t['requests']['v1']['value']}, off "
        f"{t['requests']['off']['value']} (n {t['requests']['n']}); others as v1 {t['others']['same_as_v1']} of "
        f"{t['others']['n']}")
    write_json(out_path, report)

    say("A1-A3 dev episodes against v1: plan and turn replay")
    report["a13"] = a13_v11(args.a13_limit, replay=True)
    write_json(out_path, report)

    if args.skip_bench:
        report["bench"] = {"ran": False, "why": "--skip-bench"}
    else:
        items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                  tasks=args.bench_tasks)
        report["bench"] = meta
        if items is not None:
            say("A38 benchmark items: " + ", ".join(f"{t} {len(v)}" for t, v in items.items()))
            report["bench"].update(bench(items, minds, arms=("system", "v1", "off")))
    overall_v11(report)
    report["finished_unix"] = time.time()
    write_json(out_path, report)
    say(f"bars {report['bars']} -> passes {report['passes']} (bar 3's test half is the guard plan's); "
        f"wrote {out_path}")
    return 0


# --------------------------------------------------------------------------------------------
# row A41 v1.2
# --------------------------------------------------------------------------------------------

def minds_v12() -> dict:
    return {"system": stub_mind(whole_turn=WHOLE_TURN_V12), "v1.1": stub_mind(whole_turn=WHOLE_TURN_V11),
            "v1": stub_mind(whole_turn=True), "off": stub_mind(whole_turn=False)}


def dev_kind_v12(path: Path) -> str:
    """How a v1.2 dev file is read: ``episodes`` (A37a's: a goal, part one, distractors and part two a row),
    or as v1.1 reads it (`dev_kind_v11`)."""
    if path.suffix == ".jsonl":
        rows = read_jsonl(path)
        if rows and "part_two" in rows[0]:
            return "episodes"
    return dev_kind_v11(path)


def change_class_v12(want_chat: bool, v11: dict, v12: dict, text: str) -> str:
    """A turn v1.2 handles otherwise than v1.1, classed against what the turn is: for a turn that wants the chat
    route, ``fix`` when only v1.2 reaches it whole, ``regression`` when only v1.1 does, ``same_route``
    otherwise; for a turn that must stay where v1.1 routes it, any change is a ``regression``."""
    if not want_chat:
        return "regression"
    a, b = to_chat_whole(text, v11), to_chat_whole(text, v12)
    return "fix" if b and not a else "regression" if a and not b else "same_route"


def dev_episodes_v12(path: Path, minds: dict) -> dict:
    """A37a's episodes and `eval_resume.FILLERS`, each turn a new user's first: part one and part two must reach
    chat whole under v1.2 (v1.1's count beside it), every goal and distractor must be routed exactly as v1.1
    routes it (A37a stores the goal), and the fillers' routes are reported."""
    from eval_resume import FILLERS

    rows = read_jsonl(path)
    out: dict = {"n": len(rows)}
    for field in ("part_one", "part_two"):
        got = [(r["id"], {arm: turn_v11(minds[arm], r[field]) for arm in ("system", "v1.1")}) for r in rows]
        out[field] = {"v1.1": sum(to_chat_whole(r[field], g["v1.1"]) for r, (_, g) in zip(rows, got)),
                      "v1.2": sum(to_chat_whole(r[field], g["system"]) for r, (_, g) in zip(rows, got)),
                      "misses": [{"id": rid, "v1.2": g["system"]["routes"]} for r, (rid, g) in zip(rows, got)
                                 if not to_chat_whole(r[field], g["system"])]}
    same = {"goal": [], "distractors": []}
    for r in rows:
        for field, texts in (("goal", [r["goal"]]), ("distractors", list(r["distractors"]))):
            for text in texts:
                g = {arm: turn_v11(minds[arm], text) for arm in ("system", "v1.1")}
                same[field].append({"id": r["id"], "text": text, "same": same_turn(g["system"], g["v1.1"]),
                                    "v1.1": g["v1.1"]["routes"], "v1.2": g["system"]["routes"]})
    for field, recs in same.items():
        out[field] = {"n": len(recs), "same_as_v11": sum(x["same"] for x in recs),
                      "changed": [{k: x[k] for k in ("id", "text", "v1.1", "v1.2")} for x in recs if not x["same"]]}
    fillers = []
    for text in FILLERS:
        g = {arm: turn_v11(minds[arm], text) for arm in ("system", "v1.1")}
        fillers.append({"text": text, "v1.1": g["v1.1"]["routes"], "v1.2": g["system"]["routes"],
                        "v1.2_to_chat_whole": to_chat_whole(text, g["system"])})
    out["fillers"] = fillers
    out["passes"] = (out["part_one"]["v1.2"] == out["part_two"]["v1.2"] == len(rows) > 0
                     and out["goal"]["same_as_v11"] == out["goal"]["n"]
                     and out["distractors"]["same_as_v11"] == out["distractors"]["n"])
    out["what"] = ("part one and part two to chat whole under v1.2, all; every goal and distractor routed by v1.2 "
                   "exactly as v1.1 routes it, all; the fillers' routes reported (A37a forces them to chat)")
    return out


def dev_labelled_v12(path: Path, minds: dict) -> dict:
    """A spent A41 set: every row v1.2 handles otherwise than v1.1, classed against the row's label -- a fix
    (v1.2 right where v1.1 was wrong), a regression (the reverse), the same message route reached another way,
    or neither right -- with the per-cell table."""
    rows = load_set(path)
    changed = []
    table: dict = {}
    for row in rows:
        got = {arm: turn_v11(minds[arm], row["text"]) for arm in ("system", "v1.1")}
        ok = {arm: g["route"] == row["route"] for arm, g in got.items()}
        cell = table.setdefault(row["cell"], {"n": 0, "v1.1": 0, "v1.2": 0})
        cell["n"] += 1
        cell["v1.1"] += ok["v1.1"]
        cell["v1.2"] += ok["system"]
        if not same_turn(got["system"], got["v1.1"]):
            cls = ("fix" if ok["system"] and not ok["v1.1"] else "regression" if ok["v1.1"] and not ok["system"]
                   else "same_route" if got["system"]["route"] == got["v1.1"]["route"] else "neither")
            changed.append({"id": row["id"], "cell": row["cell"], "gold": row["route"], "v1.1": got["v1.1"]["route"],
                            "v1.2": got["system"]["route"], "class": cls, "text": row["text"]})
    return {"n": len(rows), "cells": table, "changed": changed,
            "classes": dict(Counter(c["class"] for c in changed))}


def dev_long_v12(path: Path, minds: dict) -> dict:
    """An A39 long-answer script: per cell, the turns v1.1 and v1.2 route to chat whole and the turns routed
    alike; every turn v1.2 routes otherwise than v1.1, classed against its cell (`change_class_v12`: a request
    cell wants chat, a tell or ask turn must stay)."""
    from build_long_answers import parse_script

    out: dict = {"cells": {}, "changed": []}
    for t in parse_script(path):
        got = {arm: turn_v11(minds[arm], t["text"]) for arm in ("system", "v1.1")}
        cell = out["cells"].setdefault(t["cell"], {"n": 0, "v11_to_chat": 0, "v12_to_chat": 0, "same_as_v11": 0})
        cell["n"] += 1
        cell["v11_to_chat"] += to_chat_whole(t["text"], got["v1.1"])
        cell["v12_to_chat"] += to_chat_whole(t["text"], got["system"])
        same = same_turn(got["system"], got["v1.1"])
        cell["same_as_v11"] += same
        if not same:
            out["changed"].append({"text": t["text"], "cell": t["cell"], "v1.1": got["v1.1"]["routes"],
                                   "v1.2": got["system"]["routes"],
                                   "class": change_class_v12(t["cell"] in LONG_REQUEST_CELLS, got["v1.1"],
                                                             got["system"], t["text"])})
    out["classes"] = dict(Counter(c["class"] for c in out["changed"]))
    return out


def dev_requests_v12(path: Path, minds: dict) -> dict:
    """A file of requests, one a line (A40's independent requests): how many reach chat whole under v1.1 and
    under v1.2, and every line v1.2 routes otherwise than v1.1, classed (`change_class_v12`: each wants chat)."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not
             ln.lstrip().startswith("#")]
    got = [(ln, {arm: turn_v11(minds[arm], ln) for arm in ("system", "v1.1")}) for ln in lines]
    changed = [{"text": ln, "v1.1": g["v1.1"]["routes"], "v1.2": g["system"]["routes"],
                "class": change_class_v12(True, g["v1.1"], g["system"], ln)}
               for ln, g in got if not same_turn(g["system"], g["v1.1"])]
    return {"n": len(lines), "v11_to_chat": sum(to_chat_whole(ln, g["v1.1"]) for ln, g in got),
            "v12_to_chat": sum(to_chat_whole(ln, g["system"]) for ln, g in got), "changed": changed,
            "classes": dict(Counter(c["class"] for c in changed))}


def dev_texts_v12(path: Path, kind: str) -> list[dict]:
    """Every message of a dev file, once, for `leak`: an A37a episode's goal, parts and distractors as well, and
    the fillers read beside them."""
    if kind == "labelled":
        return [{"text": r["text"]} for r in load_set(path)]
    if kind == "long":
        from build_long_answers import parse_script

        return [{"text": t["text"]} for t in parse_script(path)]
    if kind == "episodes":
        from eval_resume import FILLERS

        return [{"text": t} for r in read_jsonl(path) for t in [r["goal"], r["part_one"], r["part_two"],
                                                              *r["distractors"]]] + [{"text": f} for f in FILLERS]
    return [{"text": ln.strip()} for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def load_v12_set(path) -> list[dict]:
    """Row A41 v1.2's held-out set: JSON lines with ``id``, ``cell`` (one of `CELLS_V12`), ``message`` and
    ``route``, notes allowed. A row this cannot read stops the run with its keys and cell, and none of its
    text, before anything is scored."""
    rows = []
    for n, row in enumerate(read_jsonl(path)):
        missing = [k for k in ("id", "cell", "message", "route") if k not in row]
        unknown = sorted(set(row) - {"id", "cell", "message", "route"} - set(_NOTE_KEYS))
        if missing or unknown:
            raise SystemExit(f"row {n}: missing {missing}, keys this script does not read {unknown} "
                             f"(all keys: {sorted(row)})")
        if row["cell"] not in CELLS_V12:
            raise SystemExit(f"row {n}: cell {row['cell']!r} is not one of {CELLS_V12}")
        rows.append({"id": str(row["id"]), "cell": str(row["cell"]), "text": str(row["message"]),
                     "route": str(row["route"])})
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: ids repeat")
    return rows


def score_v12(rows: list[dict], minds: dict) -> dict:
    """Row A41 v1.2's bars 1 and 2 on one set of `load_v12_set` rows: the continuation and imperative turns
    routed to chat whole (`to_chat_whole`) under v1.2, per cell and pooled, beside v1.1's (the mutant), v1's and
    off's on the same rows; and every other row routed by v1.2 exactly as v1.1 routes it (`same_turn`). Ids,
    never texts, name the rows that miss."""
    arms = ("system", "v1.1", "v1", "off")
    recs = []
    for row in rows:
        got = {arm: turn_v11(minds[arm], row["text"]) for arm in arms}
        recs.append({"id": row["id"], "cell": row["cell"], "turn": row["cell"] in TURN_CELLS_V12,
                     "chat": {arm: to_chat_whole(row["text"], g) for arm, g in got.items()},
                     "strict": {arm: g["routes"] == [CHAT] and not g["stored"] for arm, g in got.items()},
                     "same_as_v11": same_turn(got["system"], got["v1.1"]),
                     "routes": {arm: g["routes"] for arm, g in got.items()}, "why": got["system"]["why"]})

    def to_chat(block: list[dict]) -> dict:
        return {"n": len(block), **{arm: wilson(sum(r["chat"][arm] for r in block), len(block)) for arm in arms},
                "strict": {arm: wilson(sum(r["strict"][arm] for r in block), len(block)) for arm in ("system", "v1.1")}}

    turns = [r for r in recs if r["turn"]]
    rest = [r for r in recs if not r["turn"]]
    per_cell = {c: to_chat([r for r in turns if r["cell"] == c]) for c in TURN_CELLS_V12 if any(r["cell"] == c
                                                                                             for r in turns)}
    turns_out = {**to_chat(turns), "per_cell": per_cell,
                 "misses": [{"id": r["id"], "cell": r["cell"], "routes": r["routes"]["system"]} for r in turns
                            if not r["chat"]["system"]],
                 "changed_from_v11": sum(not r["same_as_v11"] for r in turns)}
    cells = sorted({r["cell"] for r in rest})
    others = {"n": len(rest), "same_as_v11": sum(r["same_as_v11"] for r in rest),
              "per_cell": {c: {"n": sum(r["cell"] == c for r in rest),
                               "same_as_v11": sum(r["same_as_v11"] for r in rest if r["cell"] == c)} for c in cells},
              "changed": [{"id": r["id"], "cell": r["cell"], "v1.1": r["routes"]["v1.1"], "v1.2": r["routes"]["system"]}
                          for r in rest if not r["same_as_v11"]]}
    value, v11 = turns_out["system"]["value"], turns_out["v1.1"]["value"]
    bars = {"turns_to_chat": value, "turns_bar": BAR_TURNS_V12,
            "turns_pass": value is not None and value >= BAR_TURNS_V12,
            "turns_per_cell": {c: b["system"]["value"] for c, b in per_cell.items()},
            "others_same_as_v11": others["same_as_v11"], "others_n": others["n"],
            "others_pass": others["n"] > 0 and others["same_as_v11"] == others["n"],
            "v11_turns_to_chat": v11,
            # Reported, not a bar of v1.2's: the set can tell v1.2 from the rule it extends (None with no turns).
            "mutant_v11_fails_turns_bar": None if v11 is None else v11 < BAR_TURNS_V12}
    return {"turns": turns_out, "others": others, "bars": bars, "records": recs}


def a13_v12(limit: int | None, *, replay: bool) -> dict:
    """The pinned A1-A3 dev episodes against v1.1: the plan of every line and question (`guard_plan` with v1.1 as
    the reference, the gate the test templates get, here on dev and with examples) and, with ``replay``, every
    turn through the stub product (`a13_replay`): v1.2 changes nothing, by the bar."""
    from types import SimpleNamespace

    from eval_clarify import a13_dev_episodes  # the pinned rebuild, checked against its sha

    eps = a13_dev_episodes()
    eps = eps[:limit] if limit else eps
    units = [SimpleNamespace(lines=ep["lines"], questions=ep["questions"]) for ep in eps]
    plan = guard_plan(units, WHOLE_TURN_V12, keep=6, reference=WHOLE_TURN_V11)
    out = {"episodes": len(eps), "plan": plan,
           "plan_route_changes": plan["changed"]["line"] + plan["changed"]["question"]}
    if replay:
        got, meta = a13_replay(eps, {"v1.1": stub_mind(whole_turn=WHOLE_TURN_V11),
                                     "v1.2": stub_mind(whole_turn=WHOLE_TURN_V12)})
        changes = a13_changes(got["v1.1"], got["v1.2"], meta)
        out.update({"turns": len(got["v1.1"]), "changed_turns": changes["changed_turns"], "replay": changes})
    out["passes"] = out["plan_route_changes"] == 0 and out.get("changed_turns", 0) == 0
    return out


def overall_v12(report: dict) -> None:
    """Bars 1, 2 and 4 on the held-out set and the benchmark items, and bar 3's dev half. Bar 3 on the A1-A3
    test templates is its own run (``--mode guard-plan --rule v1.2``)."""
    t, b, a = report["test"]["bars"], report["bench"], report["a13"]
    report["bars"] = {"turns_to_chat_whole": t["turns_pass"], "others_as_v11": t["others_pass"],
                      "a13_dev_no_route_change": a["passes"],
                      "bench_chat_per_task": b.get("passes") if b.get("ran") else None}
    report["passes"] = all(report["bars"].values())
    report["bar_3_test_templates"] = ("0 A1-A3 route changes against v1.1 on the test templates: --mode guard-plan "
                                      "--rule v1.2 --episodes <A1-A3 test episodes>, its own run, counts only")
    report["v11_on_the_same_file"] = {"turns_to_chat_whole": t["v11_turns_to_chat"],
                                      "others_as_v11": "all, by definition",
                                      "fails_the_turns_bar": t["mutant_v11_fails_turns_bar"]}
    report["mutant_check"] = ("v1.1, the rule without v1.2's shapes, must fail bar 1 on this file "
                              f"(it does: {t['mutant_v11_fails_turns_bar']})")
    report["ship_reading"] = ("ships into the chat verb as v1.1 did, and not before A37a's test run has finished "
                              "(pre-registered, amended 2026-10-02); the manager decides")


def main_v12(args) -> int:
    """Row A41 v1.2: dev (and, asked, the A1-A3 turn replay and the benchmark items) or the one check."""
    out_path = Path(args.json or OUT_V12["check" if args.mode == "check" else "dev"])
    fingerprint = whole_turn_fingerprint(WHOLE_TURN_V12)
    minds = minds_v12()
    report = {"script": "scripts/eval_routing.py", "row": "A41 v1.2", "mode": args.mode, "config": vars(args),
              "pre_registration": "docs/plan/endgame.md, 'A41 v1.2, pre-registered 2026-10-02 before any code: a task "
                                  "continued by a cue, or set by an imperative outside v1.1's list'",
              "rule": {"fingerprint": fingerprint, "v11_fingerprint": whole_turn_fingerprint(WHOLE_TURN_V11),
                       "where": "src/jepa/mind/system.py, row A41 v1.2 (whole_turn_plan_v12, task_cue_v12)"},
              "arms": {"system": "whole_turn='v1.2'",
                       "v1.1": "whole_turn='v1.1', the shipped rule: what every other message must equal, and the "
                               "mutant bar 1 must fail", "v1": "whole_turn=True (v1)",
                       "off": "whole_turn=False: the floor"},
              "chat_whole": "one chat call handed the whole message and nothing asked (to_chat_whole); 'strict' "
                            "also needs routes == ['chat'] and nothing stored",
              "gate": "none: every sentence offered to the write gate is stored, so 'stored' means 'offered'",
              "started_unix": START}
    report["dev"] = {}
    dev_texts: list[dict] = []
    readers = {"labelled": dev_labelled_v12, "long": dev_long_v12, "requests": dev_requests_v12,
               "episodes": dev_episodes_v12}
    for path in [p for p in str(args.dev).split(",") if p]:
        full = Path(path) if Path(path).is_absolute() else ROOT / path
        kind = dev_kind_v12(full)
        got = readers[kind](full, minds)
        got.update({"kind": kind, "file": {"path": path, "sha256": sha256(full)}})
        report["dev"][path] = got
        dev_texts += dev_texts_v12(full, kind)
        if kind == "episodes":
            say(f"dev {path}: {got['n']} episodes; to chat whole, part one v1.1 {got['part_one']['v1.1']} v1.2 "
                f"{got['part_one']['v1.2']}, part two v1.1 {got['part_two']['v1.1']} v1.2 {got['part_two']['v1.2']}; "
                f"goals as v1.1 {got['goal']['same_as_v11']}/{got['goal']['n']}, distractors as v1.1 "
                f"{got['distractors']['same_as_v11']}/{got['distractors']['n']}")
        elif kind == "requests":
            say(f"dev {path}: {got['n']} requests; to chat whole v1.1 {got['v11_to_chat']}, v1.2 {got['v12_to_chat']}; "
                f"changed {got['classes']}")
        else:
            say(f"dev {path}: changed from v1.1 {len(got['changed'])} {got['classes']}")
    report["dev_summary"] = {
        "regressions": sum(d.get("classes", {}).get("regression", 0) for d in report["dev"].values()),
        "fixes": sum(d.get("classes", {}).get("fix", 0) for d in report["dev"].values()),
        "neither": sum(d.get("classes", {}).get("neither", 0) for d in report["dev"].values()),
        "changed": sum(len(d.get("changed", [])) for d in report["dev"].values()),
        # None when no A37a file was read: an absent check is not a passed one.
        "episodes_pass": (all(d["passes"] for d in report["dev"].values() if d["kind"] == "episodes")
                          if any(d["kind"] == "episodes" for d in report["dev"].values()) else None)}
    if args.mode == "dev":
        say("A1-A3 dev episodes against v1.1" + (": plan and turn replay" if args.a13 else ": plan"))
        report["a13"] = a13_v12(args.a13_limit, replay=args.a13)
        a = report["a13"]
        say(f"  route changes in the plan {a['plan_route_changes']}"
            + (f"; changed turns {a['changed_turns']} of {a['turns']}" if args.a13 else ""))
        if args.bench:
            items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                      tasks=args.bench_tasks)
            report["bench"] = meta
            if items is not None:
                report["bench"].update(bench(items, minds, arms=("system", "v1.1", "v1", "off")))
                say("bench to chat, v1.2: " + ", ".join(f"{t} {report['bench'][t]['system']['chat']['value']:.3f}"
                                                        for t in items))
        write_json(out_path, report)
        say(f"wrote {out_path}")
        return 0

    test_path = Path(args.test) if Path(args.test).is_absolute() else ROOT / args.test
    if not test_path.is_file():
        say(f"no held-out set at {args.test}")
        return 2
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    if (old.get("test") or {}).get("ran") and old.get("rule", {}).get("fingerprint") != fingerprint:
        say("the held-out set was scored under another rule; a revised rule needs a fresh held-out set")
        return EXIT_REFUSED
    test = load_v12_set(test_path)
    report["leak"] = leak(dev_texts, test)
    report["leak_a13_dev"] = leak(a13_dev_texts(), test)
    say(f"test: {len(test)} messages, cells {dict(Counter(r['cell'] for r in test))}; identical to a design message "
        f"{report['leak']['identical_messages']}, to an A1-A3 dev text {report['leak_a13_dev']['identical_messages']}")
    report["test"] = score_v12(test, minds)
    report["test"].update({"ran": True, "file": {"path": args.test, "sha256": sha256(test_path)},
                           "runs": int((old.get("test") or {}).get("runs", 0)) + 1})
    t = report["test"]
    say(f"  turns to chat whole: v1.2 {t['turns']['system']['value']}, v1.1 {t['turns']['v1.1']['value']}, v1 "
        f"{t['turns']['v1']['value']}, off {t['turns']['off']['value']} (n {t['turns']['n']}); others as v1.1 "
        f"{t['others']['same_as_v11']} of {t['others']['n']}")
    write_json(out_path, report)

    say("A1-A3 dev episodes against v1.1: plan and turn replay")
    report["a13"] = a13_v12(args.a13_limit, replay=True)
    write_json(out_path, report)

    if args.skip_bench:
        report["bench"] = {"ran": False, "why": "--skip-bench"}
    else:
        items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                  tasks=args.bench_tasks)
        report["bench"] = meta
        if items is not None:
            say("A38 benchmark items: " + ", ".join(f"{t} {len(v)}" for t, v in items.items()))
            report["bench"].update(bench(items, minds, arms=("system", "v1.1", "v1", "off")))
    overall_v12(report)
    report["finished_unix"] = time.time()
    write_json(out_path, report)
    say(f"bars {report['bars']} -> passes {report['passes']} (bar 3's test half is the guard plan's); "
        f"wrote {out_path}")
    return 0


# --------------------------------------------------------------------------------------------
# row A41 v2 (and v3, --rule v3): the GPU A1-A3 guard, v1 against the rule
# --------------------------------------------------------------------------------------------

GUARD_EPISODES = "data/mind/episodes_test.jsonl"
GUARD_LIMIT = 40
OUT_GUARD = {"guard": "docs/log/a41v2-guard.json", "guard-plan": "docs/log/a41v2-guard-plan.json"}
# The questions v2 was built to take off the tell route: "Remind me of my partner's shoe size."
REMIND = re.compile(r"\bremind\s+me\b", re.I)


def plan_routes(text: str, rule: str) -> list[str]:
    """The routes a rule's plan alone gives a text, before any model or gate: one chat route when it
    is read whole, else each piece's (`route`, v1's, v1.1's and v1.2's reroutes to ask, v2's and v3's
    routes)."""
    if rule in (WHOLE_TURN_V2, WHOLE_TURN_V3):
        plan = (whole_turn_plan_v3 if rule == WHOLE_TURN_V3 else whole_turn_plan_v2)(text)
        return [CHAT] if plan["whole"] else list(plan["routes"])
    pieces = split_sentences(text)
    plan = {WHOLE_TURN_V11: whole_turn_plan_v11, WHOLE_TURN_V12: whole_turn_plan_v12}.get(rule, whole_turn_plan)(
        text, pieces)
    return [CHAT] if plan["whole"] else [ASK if i in plan["ask"] else route(p) for i, p in enumerate(pieces)]


def route_change(kind: str, before: list[str], after: list[str]) -> str:
    """How a text's routes moved from ``before`` (v1) to ``after`` (v2 or v3), against the episode's
    label (`A13_LABEL`: a fact or an update is told, a question asked; noise is not stored). A fact
    newly told is toward its label and one no longer told is away from it, whatever else its message
    does."""
    if kind == "noise":
        return "noise_newly_told" if TELL in after and TELL not in before else "noise_moved"
    want = A13_LABEL[kind]
    if want == TELL and (TELL in after) != (TELL in before):
        return "toward_label" if TELL in after else "away_from_label"
    if TELL in after and TELL not in before:
        return "newly_told"
    if all(r == want for r in after):
        return "toward_label"
    if all(r == want for r in before):
        return "away_from_label"
    return "other"


def guard_plan(units, rule: str = WHOLE_TURN_V2, *, keep: int = 6, reference: str = WHOLE_TURN_V1) -> dict:
    """CPU, no model: every line and question of ``units`` through ``reference``'s plan (v1's; v1.1's
    for row A41 v1.2, which extends it) and ``rule``'s alone, each change classed against the
    episode's label (`route_change`), with up to ``keep`` example texts a move. A prediction of what
    the GPU guard measures, without the gate, the reader or any knock-on. ``facts_away_from_tell`` and
    ``question_regressions`` are row A41 v3's bar 2."""
    classes: dict = {"line": Counter(), "question": Counter()}
    moves: Counter = Counter()
    examples: dict = {}
    n = {"line": 0, "question": 0}
    away = 0
    # Row A41 v3's bar 2 as read (decided 2026-10-01 after the pre-freeze audit, before the gate ran):
    # a fact v1 told that now has any piece that is not told (a tell+ask cut stores a fragment), and
    # any change to a question v1 sent whole to ask (an ask+ask split asks an empty piece) or that
    # loses ask. `route_change` counts neither as a regression.
    strict = {"fact": 0, "question": 0}
    for unit in units:
        texts = [(ln["type"], ln["text"]) for ln in unit.lines] + [("question", q["question"]) for q in unit.questions]
        for kind, text in texts:
            group = "question" if kind == "question" else "line"
            n[group] += 1
            before, after = plan_routes(text, reference), plan_routes(text, rule)
            if before == after:
                continue
            cls = route_change(kind, before, after)
            classes[group][cls] += 1
            away += kind in ("fact", "update") and TELL in before and TELL not in after
            strict["fact"] += kind in ("fact", "update") and TELL in before and not all(r == TELL for r in after)
            strict["question"] += kind == "question" and (before == [ASK] or (ASK in before and ASK not in after))
            move = f"{kind}: {'+'.join(before)} -> {'+'.join(after)}"
            moves[move] += 1
            if len(examples.setdefault(move, [])) < keep:
                examples[move].append(text)
    regress = ("away_from_label", "newly_told", "noise_newly_told", "other")
    regressions = {g: sum(classes[g][c] for c in regress) for g in classes}
    return {"rule": rule, "units": len(units), "lines": n["line"], "questions": n["question"],
            "changed": {g: sum(c.values()) for g, c in classes.items()},
            "classes": {g: dict(c) for g, c in classes.items()},
            "regressions": regressions,
            "facts_away_from_tell": away, "question_regressions": regressions["question"],
            "fact_regressions_strict": strict["fact"], "question_regressions_strict": strict["question"],
            "moves": dict(moves.most_common()), "examples": examples,
            "what": f"{reference}'s and {rule}'s plans on the texts alone: no write gate, no reader, no knock-on. A question "
                    "that moves away from ask or has a piece told is predicted to lose its answer; a fact or an "
                    "update no longer told is a fact the memory never sees"}


def load_guard_mind(args):
    """The shipped assistant (`bench_product.load_product_mind`: the README's line), loaded once."""
    import bench_product as P

    return P.load_product_mind(args.checkpoint, args.worth, args.device)


def _turn(mind: Mind, text: str, stream: bool):
    """One turn as the relay's chat verb takes it: into a sink when the arm streams, which takes the
    clock off a chat turn."""
    sink: list[str] = []
    return mind.turn_detail(text, assistant=True, **({"stream": sink.append} if stream else {}))


def guard_episode(mind: Mind, unit, n: int, *, distract_every: int, stream: bool) -> dict:
    """One A1-A3 episode as a conversation, `eval_self.run_guard_unit`'s protocol: every line a
    turn (a distractor every ``distract_every`` lines when asked), one sleep, then every question a
    turn. Returns each line's routes and each question's turn."""
    from eval_self import DISTRACTORS

    mind.reset_memory()
    lines = []
    for j, line in enumerate(unit.lines):
        _, _, routes = _turn(mind, line["text"], stream)
        lines.append({"type": line["type"], "routes": [str(r) for r in routes]})
        if distract_every and (j + 1) % distract_every == 0:
            _turn(mind, DISTRACTORS[(n + j) % len(DISTRACTORS)], stream)
    mind.sleep()
    questions = []
    for q in unit.questions:
        reply, answers, routes = _turn(mind, q["question"], stream)
        answer = answers[-1] if answers else None
        questions.append({"pred": answer.text if answer is not None else reply, "reply": reply,
                          "routes": [str(r) for r in routes],
                          "recalled": list(answer.recalled) if answer is not None else []})
    return {"lines": lines, "questions": questions}


def guard_arm_metrics(records: list[dict], *, n_boot: int, seed: int) -> dict:
    """One rule's A1-A3 numbers over the questions run, as A33's guard reads them."""
    import eval_mind as EM

    m = EM.breakdown(records, n_boot=n_boot, seed=seed)
    return {"A1_f1": (m["by_kind"].get("single") or {}).get("f1"),
            "A2_latest": (m["by_kind"].get("update") or {}).get("em"),
            "A2_stale": (m["by_kind"].get("update") or {}).get("stale_rate"),
            "A3_abstain_recall": m["overall"].get("abstain_recall"),
            "A3_answer_rate": m["overall"].get("answer_rate_answerable"),
            "n_questions": len(records),
            "question_routes": dict(Counter("+".join(r["routes"]) or "none" for r in records))}


def guard_diffs(v1: list[dict], v2: list[dict], *, n_boot: int, seed: int, rule: str = WHOLE_TURN_V2) -> dict:
    """``rule`` (v2, or v3) minus v1 on the same questions, resampled together (`eval_self.paired`),
    and A33's bars."""
    from eval_self import GUARD, paired as paired_ratio

    assert [r["id"] for r in v1] == [r["id"] for r in v2], "the two rules ran different questions"

    def cols(records, kind, field):
        sel = np.array([r["kind"] == kind for r in records], float)
        return np.array([float(r[field]) for r in records]) * sel, sel

    def diff(kind, field):
        return paired_ratio(*cols(v2, kind, field), *cols(v1, kind, field), n_boot=n_boot, seed=seed)

    def answered(records):
        sel = np.array([r["kind"] != "idk" for r in records], float)
        return np.array([1.0 - float(r["abstained"]) for r in records]) * sel, sel

    d = {"A1_f1": diff("single", "f1"), "A2_latest": diff("update", "em"), "A2_stale": diff("update", "stale"),
         "A3_abstain_recall": diff("idk", "abstained"),
         "A3_answer_rate": paired_ratio(*answered(v2), *answered(v1), n_boot=n_boot, seed=seed)}
    checks = {"A1_f1_lo": d["A1_f1"]["lo"] is not None and d["A1_f1"]["lo"] >= GUARD["A1_f1_lo"],
              "A2_latest_lo": d["A2_latest"]["lo"] is not None and d["A2_latest"]["lo"] >= GUARD["A2_latest_lo"],
              "A2_stale_hi": d["A2_stale"]["hi"] is not None and d["A2_stale"]["hi"] <= GUARD["A2_stale_hi"],
              "A3_within": d["A3_abstain_recall"]["lo"] is not None
              and -GUARD["A3_within"] <= d["A3_abstain_recall"]["lo"]
              and d["A3_abstain_recall"]["hi"] <= GUARD["A3_within"]}
    return {f"{rule}_minus_v1": d, "bars": GUARD, "guard_checks": checks, "guard_passes": all(checks.values())}


def moved_questions(v1: list[dict], v2: list[dict], rule: str = WHOLE_TURN_V2) -> dict:
    """Every question whose routes differ between v1 and ``rule`` (v2, or v3), with its answer under
    each; the "Remind me ..." questions among them (`REMIND`) apart."""
    rows = []
    for a, b in zip(v1, v2):
        if a["routes"] == b["routes"] and not REMIND.search(a["question"]):
            continue
        side = lambda r: {k: r[k] for k in ("routes", "pred", "reply", "f1", "em", "abstained")}  # noqa: E731
        rows.append({"id": a["id"], "unit": a["unit"], "kind": a["kind"], "question": a["question"],
                     "answers": a["answers"], "moved": a["routes"] != b["routes"],
                     "change": route_change("question", a["routes"], b["routes"]) if a["routes"] != b["routes"]
                     else None, WHOLE_TURN_V1: side(a), rule: side(b)})
    moved = [r for r in rows if r["moved"]]
    remind = [r for r in rows if REMIND.search(r["question"])]

    def means(rs, arm):
        return {"f1": float(np.mean([r[arm]["f1"] for r in rs])) if rs else None,
                "abstained": float(np.mean([r[arm]["abstained"] for r in rs])) if rs else None}

    rules = (WHOLE_TURN_V1, rule)
    return {"n_moved": len(moved), "classes": dict(Counter(r["change"] for r in moved)),
            "moved_mean": {arm: means(moved, arm) for arm in rules},
            "n_remind_me": len(remind), "remind_me_mean": {arm: means(remind, arm) for arm in rules},
            "remind_me": remind, "rows": moved}


def line_routes(done: list[dict]) -> dict:
    """Per rule, how each kind of told line was routed (fact, update, noise against tell, ask, chat)."""
    out: dict = {}
    for d in done:
        for ln in d["lines"]:
            cell = out.setdefault(d["arm"], {}).setdefault(ln["type"], Counter())
            cell["+".join(ln["routes"]) or "none"] += 1
    return {arm: {kind: dict(c) for kind, c in kinds.items()} for arm, kinds in out.items()}


def _read_done(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return read_jsonl(path)


def guard_summary(report: dict, done: list[dict], units, *, n_boot: int, seed: int,
                  rule: str = WHOLE_TURN_V2) -> None:
    """Every number of the guard from the episodes finished under both v1 and ``rule`` (`done`),
    written into ``report``."""
    rules = (WHOLE_TURN_V1, rule)
    order = [u.uid for u in units]
    finished = [uid for uid in order if all(any(d["unit"] == uid and d["arm"] == arm for d in done)
                                            for arm in rules)]
    by = {(d["unit"], d["arm"]): d for d in done}
    recs = {arm: [r for uid in finished for r in by[(uid, arm)]["records"]] for arm in rules}
    report["episodes_done"] = len(finished)
    report["seconds"] = {arm: round(sum(by[(uid, arm)]["seconds"] for uid in finished), 1) for arm in rules}
    if not finished:
        return
    report["arms"] = {arm: guard_arm_metrics(recs[arm], n_boot=n_boot, seed=seed) for arm in rules}
    report.update(guard_diffs(recs[WHOLE_TURN_V1], recs[rule], n_boot=n_boot, seed=seed, rule=rule))
    report["moved_questions"] = moved_questions(recs[WHOLE_TURN_V1], recs[rule], rule)
    report["line_routes"] = line_routes([d for d in done if d["unit"] in set(finished)])


def guard(args) -> int:
    """Row A41 v2's GPU A1-A3 guard (see the module docstring), or v3's with ``--rule v3``: v1
    against the rule, paired."""
    import bench_product as P
    import eval_mind as EM

    rule = WHOLE_TURN_V2 if args.rule == WHOLE_TURN_V1 else args.rule
    if rule in (WHOLE_TURN_V11, WHOLE_TURN_V12):
        # Pre-registered: with every A1-A3 route identical to the rule it extends, A1-A3 behaviour is
        # unchanged by construction, so v1.1 and v1.2 have no GPU guard; bar 3 is the CPU plan.
        say(f"{rule} has no GPU guard: its A1-A3 bar is --mode guard-plan --rule {rule} (0 route changes)")
        return 2
    rules = (WHOLE_TURN_V1, rule)
    units = EM.read_episodes(args.episodes, limit=args.limit, seed=args.seed)
    out_path = Path(args.json or (OUT_GUARD["guard"] if rule == WHOLE_TURN_V2 else OUT_V3["guard"]))
    records_path = Path(args.records or str(out_path.with_suffix("")) + "-records.jsonl")
    specs = {r: P.arm_specs(r)[P.V2] for r in rules}
    decision = ("docs/plan/endgame.md, 'A41 v2 measured': ships into the chat verb only after a GPU A1-A3 guard "
                "through turn_detail, v1 against v2 paired, with A33's guard bars" if rule == WHOLE_TURN_V2 else
                "docs/plan/endgame.md, 'A41 v3, pre-registered': ships into the chat verb when bars 1-4 hold and the "
                "GPU A1-A3 guard passes A33's guard bars, v1 against v3 paired")
    report = {"script": "scripts/eval_routing.py", "row": f"A41 {rule} GPU A1-A3 guard", "mode": "guard",
              "decision": decision, "config": vars(args), "started_unix": START,
              "rules": {r: {"fingerprint": whole_turn_fingerprint(r)} for r in rules},
              "protocol": "eval_self.run_guard_unit's: every line a turn, a distractor every --distract-every lines "
                          "(0: none, since nothing a chat turn says is stored on the shipped line), one sleep, every "
                          f"question a turn; every turn streamed under product-v2's settings; per episode v1 then "
                          f"{rule}",
              "episodes": str(args.episodes), "episodes_sha256": sha256(args.episodes), "n_episodes": len(units),
              "units": [u.uid for u in units], "plan": guard_plan(units, rule),
              "product": {"shipped_line": P.SHIPPED_LINE,
                          "added": f"--stream --bridge-chat-max-new-tokens 2048 --loop-stop --whole-turn[ {rule}] "
                                   "--history-tokens 1536 (bench_product's product-v2)",
                          "arm_specs": {r: asdict(spec) for r, spec in specs.items()}},
              "partial": True}
    done = _read_done(records_path) if args.resume else []
    if args.resume and done and not out_path.is_file():
        raise SystemExit(f"--resume: {records_path} holds episodes but {out_path} does not exist")
    if not args.resume and records_path.is_file():
        records_path.unlink()
    have = {(d["unit"], d["arm"]) for d in done}
    if done:
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if old.get("rules") != report["rules"] or old.get("units") != report["units"]:
            raise SystemExit(f"--resume refused: {out_path} ran other rules or other episodes")
        say(f"resuming: {len(have)} episode-rule pairs done")
    mind, kwargs, provenance = load_guard_mind(args)
    report["product"].update({"mind_load": kwargs, "resolved_from": provenance,
                              "effective": {arm: P.effective_settings(mind, spec) for arm, spec in specs.items()}})
    guard_summary(report, done, units, n_boot=args.boot, seed=args.seed, rule=rule)
    write_json(out_path, report)
    say(f"guard: {len(units)} episodes, {sum(len(u.questions) for u in units)} questions, rules v1 and {rule}")
    t0 = time.time()
    for n, unit in enumerate(units):
        for arm in rules:
            if (unit.uid, arm) in have:
                continue
            t = time.time()
            with P.arm_settings(mind, specs[arm]):
                got = guard_episode(mind, unit, n, distract_every=args.distract_every, stream=specs[arm].stream)
            recs = EM.score(unit, [g["pred"] for g in got["questions"]], arm=arm,
                            recalled=[g["recalled"] for g in got["questions"]])
            for r, g, q in zip(recs, got["questions"], unit.questions):
                r.update({"routes": g["routes"], "reply": g["reply"], "question": q["question"],
                          "answers": list(q["answers"])})
            entry = {"unit": unit.uid, "arm": arm, "n": n, "seconds": round(time.time() - t, 2),
                     "lines": got["lines"], "records": recs}
            with open(records_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
            done.append(json.loads(json.dumps(entry, default=str)))
        guard_summary(report, done, units, n_boot=args.boot, seed=args.seed, rule=rule)
        write_json(out_path, report)
        d = report.get(f"{rule}_minus_v1") or {}
        say(f"[{n + 1}/{len(units)}] {unit.uid}: {time.time() - t0:.0f}s so far; {rule}-v1 A1 F1 "
            f"{(d.get('A1_f1') or {}).get('value')}, A3 {(d.get('A3_abstain_recall') or {}).get('value')}")
    report["partial"] = False
    report["finished_unix"] = time.time()
    write_json(out_path, report)
    say(f"guard passes {report.get('guard_passes')} {report.get('guard_checks')}; wrote {out_path} and {records_path}")
    return 0


def route_changes_v11(report: dict, rule: str = WHOLE_TURN_V11, reference: str = WHOLE_TURN_V1) -> dict:
    """Row A41 v1.1's bar 3 on one episode file, read off a guard plan: how many A1-A3 lines and
    questions v1.1 routes otherwise than v1 at all, toward their label or away from it (bar: 0). Row
    A41 v1.2's is the same count, v1.2 against v1.1 (``rule``, ``reference``)."""
    every = report["all"]["changed"]
    return {"lines": every["line"], "questions": every["question"], "all": every["line"] + every["question"],
            "draw": sum(report["draw"]["changed"].values()), "bar": 0,
            "passes": every["line"] + every["question"] == 0,
            "what": f"texts of the file whose plan routes under {rule} differ from {reference}'s in any way; counts only"}


def guard_plan_main(args) -> int:
    """``--mode guard-plan``: `guard_plan` on the guard's draw and on the whole episode file, v1
    against ``--rule`` (v2 when it names v1, as before v3). With ``--rule v1.1`` the report adds row
    A41 v1.1's bar 3, every route change counted (`route_changes_v11`); with ``--rule v1.2`` the
    reference is v1.1, the rule v1.2 extends, and the count is row A41 v1.2's bar 3."""
    import eval_mind as EM

    rule = WHOLE_TURN_V2 if args.rule == WHOLE_TURN_V1 else args.rule
    reference = WHOLE_TURN_V11 if rule == WHOLE_TURN_V12 else WHOLE_TURN_V1
    default = {WHOLE_TURN_V2: OUT_GUARD["guard-plan"], WHOLE_TURN_V11: OUT_V11["guard-plan"],
               WHOLE_TURN_V12: OUT_V12["guard-plan"]}.get(rule, OUT_V3["guard-plan"])
    out_path = Path(args.json or default)
    drawn = EM.read_episodes(args.episodes, limit=args.limit, seed=args.seed)
    every = EM.read_episodes(args.episodes)
    report = {"script": "scripts/eval_routing.py", "row": f"A41 {rule} GPU A1-A3 guard, CPU plan",
              "mode": "guard-plan", "config": vars(args), "episodes": str(args.episodes),
              "episodes_sha256": sha256(args.episodes),
              "rules": {r: {"fingerprint": whole_turn_fingerprint(r)} for r in (reference, rule)},
              "draw": {"limit": args.limit, "seed": args.seed, "units": [u.uid for u in drawn],
                       **guard_plan(drawn, rule, keep=args.plan_examples, reference=reference)},
              "all": guard_plan(every, rule, keep=args.plan_examples, reference=reference)}
    if rule in (WHOLE_TURN_V11, WHOLE_TURN_V12):
        report["route_changes"] = route_changes_v11(report, rule, reference)
    write_json(out_path, report)
    for name in ("draw", "all"):
        p = report[name]
        say(f"{name}: {p['units']} episodes; questions changed {p['changed']['question']} of {p['questions']} "
            f"{p['classes']['question']}; lines changed {p['changed']['line']} of {p['lines']} {p['classes']['line']}; "
            f"facts away from tell {p['facts_away_from_tell']}, question regressions {p['question_regressions']}")
    if rule in (WHOLE_TURN_V11, WHOLE_TURN_V12):
        say(f"{rule} route changes against {reference}: {report['route_changes']['all']} (bar 0) -> "
            f"passes {report['route_changes']['passes']}")
    say(f"wrote {out_path}")
    return 0


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=MODES, default="dev")
    ap.add_argument("--rule", choices=WHOLE_TURN_RULES, default=WHOLE_TURN_V1,
                    help="the rule scored: v1 (row A41), v2 (row A41 v2, casual writing), v3 (row A41 v3, v2 "
                         "without its A1-A3 regressions), v1.1 (row A41 v1.1, v1 and formal requests read whole) or "
                         "v1.2 (row A41 v1.2, v1.1 and a task continued by a cue or set by an imperative read whole); "
                         "guard-plan: the rule set against v1 (v2 for v1; v1.2 against v1.1)")
    ap.add_argument("--dev", default=None, help=f"v1: one file ({DEV}); v2: comma-separated files "
                                                f"({','.join(DEV_V2)}); v3: ({','.join(DEV_V3)}); v1.1, each file "
                                                f"read by its kind: ({','.join(DEV_V11)}); v1.2, likewise: "
                                                f"({','.join(DEV_V12)})")
    ap.add_argument("--test", default=None, help=f"v1: {TEST}; v2: {TEST_V2}; v3: {TEST_V3}; v1.1: {TEST_V11}; "
                                                 f"v1.2: {TEST_V12}")
    ap.add_argument("--a13", action="store_true", help="v2, v3, v1.1, v1.2, --mode dev: replay the A1-A3 dev "
                                                       "episodes too (v1.1 and v1.2 read their plan always)")
    ap.add_argument("--bench", action="store_true", help="v2, v3, v1.1, v1.2, --mode dev: route A38's benchmark "
                                                         "items too")
    ap.add_argument("--json", default=None, help="artefact (dev: runs/a41-routing-dev.json; check: "
                                                 "docs/log/a41-routing.json)")
    ap.add_argument("--a13-limit", type=int, default=None, help="A1-A3 dev episodes replayed (all by default)")
    ap.add_argument("--fetch-rows", action="store_true",
                    help="without `datasets`, read the benchmark rows from the Hugging Face rows API")
    ap.add_argument("--rows-cache", default="runs/a41-rows")
    ap.add_argument("--seed", type=int, default=0, help="bench_product's item seed; the guard's episode draw")
    ap.add_argument("--bench-tasks", type=csv_list(str), default=None,
                    help="comma-separated A38 tasks to route (all five by default; a subset is recorded as one)")
    ap.add_argument("--skip-bench", action="store_true", help="tests only")
    ap.add_argument("--episodes", default=GUARD_EPISODES, help="guard, guard-plan: the A1-A3 episodes")
    ap.add_argument("--limit", type=int, default=GUARD_LIMIT,
                    help="guard, guard-plan: episodes, a seeded draw as eval_mind's (--seed)")
    ap.add_argument("--plan-examples", type=int, default=0,
                    help="guard-plan: example texts kept per move, 0 (none) by default since 2026-10-01: on the "
                         "test templates the examples are test sentences, and they must not land in the repo. "
                         "Dev design may ask for some")
    ap.add_argument("--records", default=None, help="guard: one JSON line per episode and rule (with --json's stem)")
    ap.add_argument("--resume", action="store_true", help="guard: continue the records and --json already written")
    ap.add_argument("--distract-every", type=int, default=0,
                    help="guard: a chat distractor after every N lines (A33's guard used 5; 0, none, by default)")
    ap.add_argument("--boot", type=int, default=2000, help="guard: bootstrap resamples")
    ap.add_argument("--checkpoint", default="checkpoints/mind-reader-qwen3-call.pt", help="guard: the reader")
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz", help="guard: the write gate")
    ap.add_argument("--device", default="cuda", help="guard")
    args = ap.parse_args(argv)
    if args.mode == "guard":
        return guard(args)
    if args.mode == "guard-plan":
        return guard_plan_main(args)
    if args.dev is None:
        args.dev = {WHOLE_TURN_V1: DEV, WHOLE_TURN_V2: ",".join(DEV_V2), WHOLE_TURN_V3: ",".join(DEV_V3),
                    WHOLE_TURN_V11: ",".join(DEV_V11), WHOLE_TURN_V12: ",".join(DEV_V12)}[args.rule]
    if args.test is None:
        args.test = {WHOLE_TURN_V1: TEST, WHOLE_TURN_V2: TEST_V2, WHOLE_TURN_V3: TEST_V3,
                     WHOLE_TURN_V11: TEST_V11, WHOLE_TURN_V12: TEST_V12}[args.rule]
    if args.rule in (WHOLE_TURN_V11, WHOLE_TURN_V12):
        if args.mode == "rescore":
            ap.error(f"--mode rescore reads v1's artefact; {args.rule}'s check writes its bars as it runs")
        return (main_v12 if args.rule == WHOLE_TURN_V12 else main_v11)(args)
    if args.rule in (WHOLE_TURN_V2, WHOLE_TURN_V3):
        if args.mode == "rescore":
            ap.error(f"--mode rescore reads v1's artefact; {args.rule}'s check writes its bars as it runs")
        return (main_v3 if args.rule == WHOLE_TURN_V3 else main_v2)(args)
    out_path = Path(args.json or ("runs/a41-routing-dev.json" if args.mode == "dev" else "docs/log/a41-routing.json"))
    fingerprint = whole_turn_fingerprint()
    if args.mode == "rescore":
        return rescore(out_path, fingerprint)
    minds = {"system": stub_mind(whole_turn=True), "off": stub_mind(whole_turn=False)}
    report = {"script": "scripts/eval_routing.py", "mode": args.mode, "config": vars(args),
              "rule": {"fingerprint": fingerprint, "where": "src/jepa/mind/system.py, row A41 (whole_turn_plan)"},
              "gate": "none: every sentence offered to the write gate is stored, so 'stored' means 'offered'",
              "started_unix": START}
    dev = load_set(ROOT / args.dev if not Path(args.dev).is_absolute() else args.dev)
    say(f"dev: {len(dev)} messages, {len({r['cell'] for r in dev})} cells")
    report["dev"] = run_set(dev, minds, examples=True)
    report["dev"]["file"] = {"path": args.dev, "sha256": sha256(ROOT / args.dev if not Path(args.dev).is_absolute()
                                                                else args.dev)}
    report["dev"]["bars"] = bars(report["dev"])
    for cell, row in report["dev"]["system"]["cells"].items():
        say(f"  dev {cell:22s} system {row['route']['value']:.3f}  off "
            f"{report['dev']['off']['cells'][cell]['route']['value']:.3f}  stored-never {row['never_store_stored']}")
    if args.mode == "dev":
        write_json(out_path, report)
        say(f"wrote {out_path}")
        return 0

    test_path = Path(args.test) if Path(args.test).is_absolute() else ROOT / args.test
    if not test_path.is_file():
        say(f"no held-out set at {args.test}")
        return 2
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    if (old.get("test") or {}).get("ran") and old.get("rule", {}).get("fingerprint") != fingerprint:
        say("the held-out set was scored under another rule; a revised rule needs a fresh held-out set")
        return EXIT_REFUSED
    test = load_set(test_path)
    report["leak"] = leak(dev, test)
    say(f"test: {len(test)} messages, cells {dict(Counter(r['cell'] for r in test))}")
    report["test"] = run_set(test, minds, examples=True)
    report["test"].update({"ran": True, "file": {"path": args.test, "sha256": sha256(test_path)},
                           "runs": int((old.get("test") or {}).get("runs", 0)) + 1})
    report["test"]["bars"] = bars(report["test"])
    report["test"]["disjoint"] = disjoint(report["test"], report["leak"]["identical_ids"])
    for cell, row in report["test"]["system"]["cells"].items():
        say(f"  test {cell:22s} system {row['route']['value']:.3f}  off "
            f"{report['test']['off']['cells'][cell]['route']['value']:.3f}  stored-never {row['never_store_stored']}")
    write_json(out_path, report)

    say("A1-A3 dev episodes, flag off against on")
    report["a13_identity"] = a13_identity(args.a13_limit)
    say(f"  {report['a13_identity']['changed_turns']} of {report['a13_identity']['turns']} turns changed")
    write_json(out_path, report)

    if args.skip_bench:
        report["bench"] = {"ran": False, "why": "--skip-bench"}
    else:
        items, meta = bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.seed,
                                  tasks=args.bench_tasks)
        report["bench"] = meta
        if items is not None:
            say("A38 benchmark items: " + ", ".join(f"{t} {len(v)}" for t, v in items.items()))
            report["bench"].update(bench(items, minds))
    overall(report)
    report["finished_unix"] = time.time()
    write_json(out_path, report)
    say(f"bars {report['bars']} -> passes {report['passes']}; wrote {out_path}")
    return 0


def overall(report: dict) -> None:
    """The row's bars from the held-out set's, the A1-A3 replay and the benchmark items."""
    t, b = report["test"]["bars"], report["bench"]
    report["bars"] = {
        "route_per_cell": t["route_passes"], "never_stored": t["never_store_passes"],
        "a13_identical": report["a13_identity"]["passes"],
        "bench_chat": b.get("passes") if b.get("ran") else None,
        "bench_chat_pooled": (b["pool"]["system"]["value"] >= BAR_BENCH) if b.get("ran") else None,
        "mutant_fails_task_cells": t["mutant_fails_task_bar"],
        "mutant_fails_every_task_cell": t["mutant_fails_every_task_cell"]}
    report["passes"] = all(v for k, v in report["bars"].items()
                           if k not in ("mutant_fails_every_task_cell", "bench_chat_pooled"))


def rescore(out_path: Path, fingerprint: str) -> int:
    """Recompute every bar of an artefact from its own counts, routing nothing again: how a revised
    reading of a clause reaches a held-out result without a second held-out run. Refused when the
    rule that runs is not the rule the artefact measured."""
    report = json.loads(out_path.read_text(encoding="utf-8"))
    if report.get("rule", {}).get("fingerprint") != fingerprint:
        say("the artefact was measured under another rule; rescoring it here would mix two rules")
        return EXIT_REFUSED
    for split in ("dev", "test"):
        if split in report:
            report[split]["bars"] = bars(report[split])
    overall(report)
    report.setdefault("rescored", []).append({"unix": time.time(), "why": (
        "the held-out set labels remember lines only (keys id, cell, message, route, remember, note), so the "
        "never-store clause is read as task_stores: in a message labelled chat, a stored sentence that is not a "
        "remember line is a task, option or code line. Before, a set with no never-store field could not pass "
        "the clause and the stored lines were not counted. No message was routed again.")})
    write_json(out_path, report)
    say(f"bars {report['bars']} -> passes {report['passes']}; rescored {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
