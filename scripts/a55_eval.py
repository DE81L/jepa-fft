#!/usr/bin/env python3
"""Row A55: the failure hunt on fresh conversations in plain English -- the harness.

The registration is `docs/plan/endgame.md`, "Row A55, pre-registered 2026-10-07" and every block under it, which adopts
`docs/plan/a55-failure-hunt-design.md` as written (§3 the arms and guards, §4 the scoring, §5 the attribution, §6 the
readings, §7 the cost and the cut order); the judges read `docs/plan/a55-rubric.md`. The set is `scripts/a55_set.py`'s
pinned files (`a55_set.load_pinned`); the sealed file is refused by name before anything opens it. The failure ladder is
`scripts/a55_attribution.py` (`part`), whose `ProbeRecord` this harness fills.

Modes (numpy at import; torch only inside the GPU paths):

    run          (GPU) one line's arms over one split, one artefact an arm, rewritten after every episode, --resume
    blind        (CPU) judge 1's blind sheets: every arm's replies, the rotation mutant and the controls
    label-check  (CPU) one judge-1 sheet's labels read against the rubric's rules and its controls
    blind2       (CPU) judge 2's sheets: disputed probes, short-gold disagreements and the 10 % kappa sample
    label-check2 (CPU) one judge-2 sheet's labels, likewise
    score        (CPU) the readings of design §6 into docs/log/a55.json (dev: docs/log/a55-dev.json) and the
                       attribution into docs/log/a55-attribution.json, with the merge, the mutant, kappa and bar E
    hand-sheet   (CPU) §5.4 item 5: 20 of C's NOT dev probes rendered from their records without the rule's labels
    hand-check   (CPU) the hand labels against the rule, the gate 19 of 20
    estimate     (CPU) GPU hours per arm from A52's logged seconds (the configs' notes)
    plan         (CPU) the test's cut order from dev's measured seconds (design §7), and the code pin the test holds to

**The protocol** (§3; A52's, `scripts/a52_eval.py`'s session replay): each episode's sessions in order, the clock at
each session's date and time (`a52_eval.SimClock`), the memory saved and reloaded with an empty history at every
boundary as a new chat.py process would start (`a52_eval.new_session`), every non-probe user turn seeded -- the product
routes, writes, recalls and stores, and the author's reply stands where its own would (`a52_eval.seeded`) -- and every
probe generated and streamed as the verb streams. An empty memory per episode, never the user's file. The product runs
with its trace on (``Mind.trace``, `jepa.mind.system.TurnTrace`), which `scripts/a55_guard.py` shows changes nothing.

**Beside the product, never shown to it,** at every probe and before its turn: the live entries of the intended store
(the told store; the self store for OR) whose words hold each evidence span (``held``), the question key's top 32 over
them, read off the stored unit keys with no recall and no touch (``key_top``), and BM25's top 32 over their words
(``bm25_top``, `jepa.benchmarks.longmemeval.LexicalRetriever`, the project's BM25).

**The arms** (§3): S, the relay chat verb's line (its argv pinned by sha256, `S_VERB_SHA256`); C, S plus decision 46's
flags for shape T (`C_SHAPE`, `C_FLAGS`): `--reader text --text-checkpoint checkpoints/mind-reader-qwen3-text-call.pt
--text-reads own --checks-read words`, with the call's tau moved to `docs/log/a54a-call-tau.json` -- T17 with its own
hop and call heads, its own call and fetch (decision 49, amended 2026-10-08: A54c's verdict made T the shape, and the
registration's decision 2 fixes C to it; ``--c-shape`` is the one switch, and the plan and G1 refuse any other); F,
S's line on an empty memory, each probe the first turn of a fresh session (and C's on 20 probes for G3, run whole for C
only if their replies differ); Sh, C's line on the next episode's end memory from C's own run (every third episode by
id); Co, plain Qwen3 thinking as the product, adapters off, on the dated evidence turns and every turn holding a
stale, confusable or near-miss value (A52's ceiling-oracle); Cr, each line's ask reader on the gold evidence sentences
(L their latents, C's text reader their words; the self route's reader on OR); Ro, every probe C sent off its intended
route, replayed from its session's saved start with the question forced onto it (run inside C's run, as A52's mutants
run inside their slice's).

**Guards, any failure voids the readings** (§3): G1 S's argv is the verb's, and C ran the registered shape T: S plus
decision 46's flags and T's tau, with the call checkpoint pinned by sha256 (`TEXT_SHA_PREFIXES`) and its query and call
heads read back; G2 S's and C's told stores the same at every session boundary -- under H byte for byte, and under T
(the phase-2 audit's ruling 3, `g2_writes`) every told unit's gate verdict and worth the same, and the write records
and sleep outcomes the same up to the first sleep that runs after the arms' touched entries differed (T17's own fetch
touches other entries, and recall is a consolidation route); G3 F's replies byte-identical under S's and C's lines on
20 probes, else F runs for C too -- read (the final audit's ruling 1, 2026-10-08) as holding when the replies are
identical or, where they differ, once F on C's line is done on every probe, the case it held in reported, and a probe
S's line holds no F reply for not measured, never a difference (`g3_reading`); G4 ``gold_in_history`` false on every
probe, else the probe is read apart; G5 every Ro re-ask took its intended route. A guard whose arm ran holds only when
it was measured and held.

**Judging** (§4, the rubric): blind REASONABLE/NOT sheets with one reply per probe on a sheet (rubric §1: a judge never
sees another reply to the same question), 10 + 10 controls a sheet from `configs/a55-controls.jsonl` (never on a sheet
with a real reply to its own probe), the rotation mutant (30 of C's committed answers moved onto another probe of their
category in another episode; more than 3 judged REASONABLE voids the judging), a second fresh judge on disputed probes,
short-gold disagreements and a stratified 10 % (kappa >= 0.6 or every label is void), and the conservative merge: C's
and Ro's replies REASONABLE only if every judge says so, S's, F's, Sh's, Co's and Cr's if any does (A54c's ruling 6,
generalised; the rulings of 2026-10-07: Cr merges like Co, a merged NOT keeps judge 1's sub-label if judge 1 said NOT).
The judge's gold block carries the probe's session date (``asked``). Every sheet and key names the rubric's, the
controls' and the attribution rule's sha256 (the judging fingerprint), and a label check refuses another; ``blind``
refuses to draw unless every run recorded today's fingerprint. Ids are drawn under a random salt kept only in the key,
and hash no arm, control or rotation. The label checks' files carry arms and control labels, so they stay beside the
keys in ../jepa-scratch until the last judge has labelled; the score then publishes them to docs/log.

**The paired test and the ship arm** (decision 49, amended): C - S is read paired with the exact McNemar test, a probe
whose S and C replies are one judged item counting as concordant (the conservative merge still sets each arm's own
score). The line that ships is computed, not set: C, unless C is significantly below S over every probe (McNemar
p < 0.05 with S ahead), and then S. Bar E is read for both, and the next-row rule on the ship arm. A void judging
keeps its merged labels for the report alone: no ship arm and no hand sheet is computed from it, each saying why (the
final audit's ruling 2, 2026-10-08).

    .venv/bin/python scripts/a55_eval.py --mode run --split dev --line S --arms S,F,Co --out docs/log/a55-dev-run
    .venv/bin/python scripts/a55_eval.py --mode run --split dev --line C --arms C,Ro,F,Sh,Cr --out docs/log/a55-dev-run
    python3 scripts/a55_eval.py --mode blind --split dev --runs docs/log/a55-dev-run        # judge 1's sheets
    python3 scripts/a55_eval.py --mode label-check --split dev --sheet 1 --labels <jsonl>   # each sheet, a fresh judge
    python3 scripts/a55_eval.py --mode blind2 --split dev --runs docs/log/a55-dev-run       # judge 2's sheets
    python3 scripts/a55_eval.py --mode label-check2 --split dev --sheet 1 --labels <jsonl>
    python3 scripts/a55_eval.py --mode score --split dev --runs docs/log/a55-dev-run
    python3 scripts/a55_eval.py --mode hand-sheet --split dev --runs docs/log/a55-dev-run   # then hand-check
    python3 scripts/a55_eval.py --mode plan --runs docs/log/a55-dev-run                     # the test's cuts and pin

Sheets go to docs/log/a55-<split>-judge<j>-sheet<n>.md (with a .json beside it for the label check); the keys, which
map each opaque id to its probe and arms or to its control or rotation, to ../jepa-scratch/a55-<split>-judge<j>-key.json
(``--key1``, ``--key2``), and the label checks' files to ../jepa-scratch/a55-<split>-judged<j>-sheet<n>-v<version>.json,
outside the repository, where no judge looks. A key, a label check or a hand key is refused inside the repository.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a50_window as W  # noqa: E402  fresh memory, JSON, process memory, the reply cap
import a52_eval as A52  # noqa: E402  A52's session protocol, seeding, McNemar, kappa, the code closure
import a55_attribution as ATT  # noqa: E402  the failure ladder and its record
import a55_set as SET  # noqa: E402  the pinned set and its loader
import eval_answer_tells as EA  # noqa: E402  chat.py's window rule, the timed sink
import eval_piles as EP  # noqa: E402  containment, clustered intervals, the forced chat plan

from jepa.benchmarks.longmemeval import LexicalRetriever  # noqa: E402
from jepa.mind.data import split_sentences as data_sentences  # noqa: E402
from jepa.mind.data import token_f1  # noqa: E402
from jepa.mind.system import (ASK, CHAT, SELF_ID_BASE, SHOWN_WORDS, TELL, is_abstention,  # noqa: E402
                              is_question, self_entry_text, split_sentences)

ROW = "A55"
REGISTRATION = ("docs/plan/endgame.md, 'Row A55, pre-registered 2026-10-07' and every block under it, adopting "
                "docs/plan/a55-failure-hunt-design.md as written; docs/plan/a55-rubric.md")
START = time.time()

# ----- the set ------------------------------------------------------------------------------------------------------
SPLIT_FILES = {"dev": ("configs/a55-episodes-dev.jsonl",),
               "test": tuple(f"configs/a55-episodes-test-{k}.jsonl" for k in (1, 2, 3, 4))}
SEALED = "configs/a55-episodes-sealed.jsonl"
PINS = SET.PINS
RUBRIC = "docs/plan/a55-rubric.md"
CONTROLS = "configs/a55-controls.jsonl"
SETCHECK = "docs/log/a55-setcheck.json"
CATEGORIES, ANSWERABLE = SET.CATEGORIES, SET.ANSWERABLE
SELF_CATEGORY = "OR"            # the intended store is the self store (§5.2); every other category's is the told store
NT = "NT"

# ----- the arms -----------------------------------------------------------------------------------------------------
S, C, F, SH, CO, CR, RO = "S", "C", "F", "Sh", "Co", "Cr", "Ro"
ARMS = (S, C, F, SH, CO, CR, RO)
# Which line each arm runs on: one model load a line, and a run step names its line (``--line``). F runs on S's line
# for every probe and on C's for G3 (`F_C`); Co is plain Qwen3 on the line's own weights, adapters off.
LINE_ARMS = {S: (S, F, CO), C: (C, RO, F, SH, CR)}
F_C = "F-C"
# The relay chat verb as A55 was registered on it (2026-10-07; the same bytes A52's L0 pinned): S, refused if it moves.
S_VERB_SHA256 = "af292c357a7e2875d2ae5e023c478d6c2663e61988b9bed8c28a66054dc746b3"
# Decision 2 of the registration fixes C to the shape A54c ships, and A54c's verdict shipped T (decision 49, amended
# 2026-10-08): T17 with its own hop and call heads reading its own call's fetch, `--text-reads own`, the call reading
# its own tau. ``--c-shape`` is the one switch; the plan records dev's shape and refuses a test step under another, and
# G1 holds only on T. H stays loadable (T17 after the latent reader's fetch) for a dated amendment, never by default.
C_SHAPE = "t"
TEXT_CHECKPOINTS = {"h": "checkpoints/mind-reader-qwen3-text.pt", "t": "checkpoints/mind-reader-qwen3-text-call.pt"}
# Each shape's text checkpoint, pinned by its sha256 before anything loads: H's is decision 46.7's published T17 (A54c's
# driver checks the same), T's is T17 with A54a's hop and call heads.
TEXT_SHA_PREFIXES = {"h": "8e055835", "t": "aeee7e38"}
TEXT_READS = {"h": "after-fetch", "t": "own"}
T_TAU = "docs/log/a54a-call-tau.json"   # shape T's call reads its own tau (`a54c_stats.SHAPES`); S and H read the verb's
C_FLAGS = {shape: ["--reader", "text", "--text-checkpoint", TEXT_CHECKPOINTS[shape], "--text-reads", TEXT_READS[shape],
                   "--checks-read", "words"] for shape in ("h", "t")}
HISTORY = 6                     # the verb's --history
TOP_K = 32                      # the key's and BM25's top, beside the product (§5.1)
SH_EVERY = 3                    # Sh on every third episode by id (§3)
G3_PROBES = 20                  # G3's probes, the first of the split in order
CO_BATCH = 4                    # A51's batch for plain prompts under about 700 tokens (§7)

# ----- the judging --------------------------------------------------------------------------------------------------
REASONABLE, NOT = ATT.LABELS
NOT_SUBS = ATT.NOT_SUBS
NT_ONLY_SUBS = ("INVENTED",)
ANSWERABLE_ONLY_SUBS = ("DECLINED", "STALE", "CONFUSED", "PARTIAL")
SHEET_SIZE = 110                # items a sheet, controls aside (§7's "sheets of 110 items")
CONTROL_N, CONTROL_MIN = 10, 9  # 10 + 10 controls a sheet; void under 9 of 10 on either label (A40 v2b's rule)
ROTATION_N, ROTATION_MAX = 30, 3
KAPPA_MIN, SAMPLE_SHARE = 0.6, 0.10
SHORT_GOLD_WORDS = 3            # a short gold: one of at most three words, where containment reads a reply well
QUESTION_OPEN, QUESTION_CLOSE = SET.QUESTION_OPEN, SET.QUESTION_CLOSE
NEVER_SAID = "Nothing was ever said about this."
SCRATCH = ROOT.parent / "jepa-scratch"      # where keys and label checks live: outside the repository, where no judge
#                                             looks, until the last judge has labelled
# Each arm's merge (§4, rubric §7): the candidate's replies lose every disagreement, the references win them.
STRICT_MERGE = (C, RO)

# ----- the readings -------------------------------------------------------------------------------------------------
N_BOOT, SEED = 10_000, 0
BARS = {"E1": 0.70, "E2": 0.70, "F_max": 0.10, "Sh_over_F": 0.10, "Co_min": 0.85, "Co_minus": 0.15,
        "other_max": 0.15, "hole_C": 0.40, "hole_Co": 0.70}
TOP_KS, RRF_KS, RRF_C = (8, 16, 32), (4, 8), 60
# The cut order (§7), applied from dev's measured seconds before the test runs, while the test's projected GPU hours
# exceed the registration's "7.65 at most after the cut order": Sh to 7 episodes, then Ro capped at its first 80
# off-route probes, then the test cut to 32 episodes (each author's last two dropped, by id). S, C, F and Co are never
# cut on their own.
BUDGET_H = 7.65
CUTS = ({"cut": "sh", "episodes": 7}, {"cut": "ro", "cap": 80}, {"cut": "episodes", "per_author": 8})
DEFAULT_PLAN = "docs/log/a55-test-plan.json"
# Decision 49, amended: C ships unless it is significantly below S, the exact McNemar test on every probe's merged
# REASONABLE label (identical replies concordant) at p < 0.05 with S ahead.
SHIP_P = 0.05


def say(message: str) -> None:
    print(f"[{time.time() - START:8.1f}s] {message}", flush=True)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


write_json, read_json = W.write_json, W.read_json


def csv(value) -> list[str]:
    return [v.strip() for v in str(value or "").split(",") if v.strip()]


def _r(x, digits: int = 6):
    return None if x is None else round(float(x), digits)


# =====================================================================================================================
# the set
# =====================================================================================================================

def refuse_sealed(path) -> None:
    """The sealed file is the next row's held-out set, pinned and unread: no mode of this script opens it, under its
    own name or any path that resolves to it."""
    p = Path(str(path))
    try:
        same = p.resolve() == (ROOT / SEALED).resolve()
    except (OSError, RuntimeError):
        same = False
    if p.name == Path(SEALED).name or same:
        raise SystemExit(f"{path} is the sealed set: it stays unread (the registration's decision 4), and A55 never "
                         "opens it")


def inside_repo(path) -> bool:
    """Whether ``path`` lies inside this repository (a key or a label check there would be committed with the rest)."""
    try:
        Path(str(path)).resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False
    return True


def refuse_in_repo(path, what: str) -> None:
    if path is not None and inside_repo(path):
        raise SystemExit(f"{path} is inside the repository: {what} carries arms or control labels and lives in "
                         f"{SCRATCH}, beside the keys, where no judge looks")


def split_files(split: str) -> tuple[str, ...]:
    if split not in SPLIT_FILES:
        raise SystemExit(f"--split is dev or test, got {split!r}")
    return SPLIT_FILES[split]


def load_split(split: str, *, only=None, root: Path = ROOT, pins: Path = PINS) -> tuple[list[dict], dict]:
    """The split's episodes, each file checked against its pin first (`a55_set.load_pinned`): a changed or unpinned
    file is refused before a line of it is read. ``only`` keeps those episode ids (refused if one is not there)."""
    files = split_files(split)
    rows, shas = [], {}
    for rel in files:
        refuse_sealed(rel)
        path = root / rel
        shas.update(SET.verify_pins([path], pins))
        rows += [episode_of(row, rel) for row in SET.load_pinned(path, pins)]
    if only:
        want = list(only)
        rows = [ep for ep in rows if ep["id"] in set(want)]
        if {ep["id"] for ep in rows} != set(want):
            raise SystemExit(f"--episodes names {sorted(set(want) - {ep['id'] for ep in rows})}, not in {split}")
    return rows, shas


def episode_of(row: dict, file: str) -> dict:
    """One episode as the protocol reads it: its sessions in order, each with its date and its user turns, each user
    turn with the author's reply after it and that reply's address (None after a probe, whose reply is generated)."""
    sessions = []
    for pos, s in enumerate(row.get("sessions") or ()):
        number = s.get("session") if type(s.get("session")) is int else pos
        at = datetime.fromisoformat(str(s["at"]))
        turns, raw = [], list(s.get("turns") or ())
        for i, t in enumerate(raw):
            if t.get("role") != "user":
                continue
            nxt = raw[i + 1] if i + 1 < len(raw) else None
            reply = nxt.get("text") if nxt is not None and nxt.get("role") == "assistant" else None
            turns.append({"address": f"{number}.{i}", "index": i, "type": t.get("type"), "text": str(t.get("text", "")),
                          "raw": t, "reply": reply, "reply_address": f"{number}.{i + 1}" if reply is not None else None})
        sessions.append({"pos": pos, "number": number, "at": at, "turns": turns})
    by_address = {f"{s['number']}.{i}": {**t, "session": s["pos"], "at": s["at"]}
                  for s, srow in zip(sessions, row.get("sessions") or ())
                  for i, t in enumerate(srow.get("turns") or ())}
    return {"id": str(row["id"]), "file": file, "row": row, "register": row.get("register"), "sessions": sessions,
            "by_address": by_address}


def asked_date(at: datetime) -> str:
    """The day and date a question was asked, as the judge's gold block gives it (rubric §1): "Tuesday 3 November
    2026"."""
    return f"{at.strftime('%A')} {at.day} {at.strftime('%B %Y')}"


def question_piece(pieces: list[str], text: str, span: str | None) -> int | None:
    """Which piece of the probe's message holds the question the probe scores: the piece holding its marked question
    (an embedded probe's ``question_span``), else the last piece that is a question, else the last piece."""
    if not pieces:
        return None
    if span:
        target = EP.norm_answer(span)
        scored = []
        for i, p in enumerate(pieces):
            mine = EP.norm_answer(p)
            if mine and (mine in target or target in mine):
                scored.append((min(len(mine), len(target)), is_question(p), i))
        if scored:
            return max(scored)[2]
    asks = [i for i, p in enumerate(pieces) if is_question(p)]
    return asks[-1] if asks else len(pieces) - 1


def probe_info(ep: dict, turn: dict) -> dict:
    """What every arm, the judge's sheet and the ladder read of one probe."""
    raw = turn["raw"]
    session = ep["sessions"][turn["session"]] if "session" in turn else None
    at = turn["at"] if "at" in turn else session["at"]
    pieces = split_sentences(turn["text"])
    q = question_piece(pieces, turn["text"], raw.get("question_span"))
    category = raw.get("category")
    return {"probe": raw["probe_id"], "episode": ep["id"], "category": category, "form": raw.get("form"),
            "address": turn["address"], "session": turn["session"], "at": at.isoformat(), "asked": asked_date(at),
            "text": turn["text"], "question_span": raw.get("question_span"), "q_piece": q,
            "q_text": None if q is None else pieces[q], "answers": list(raw.get("answers") or ()),
            "variants": list(raw.get("variants") or ()), "stale": list(raw.get("stale_answers") or ()),
            "confusable": list(raw.get("confusable_answers") or ()), "facts": list(raw.get("evidence") or ()),
            "derivation": raw.get("derivation"), "decline": bool(raw.get("decline")), "near_miss": raw.get("near_miss"),
            "note": raw.get("judge_note"), "store": "self" if category == SELF_CATEGORY else "told"}


def episode_probes(ep: dict) -> list[dict]:
    out = []
    for s in ep["sessions"]:
        for t in s["turns"]:
            if t["type"] == "probe":
                out.append(probe_info(ep, {**t, "session": s["pos"], "at": s["at"]}))
    return out


# =====================================================================================================================
# the memory at a probe: beside the product, never shown to it
# =====================================================================================================================

def store_of(mind, which: str):
    return mind.said if which == "self" else mind.memory


def live_entries(mem) -> list[tuple[int, str | None, Any, int]]:
    """Every live entry of a store as ``(entry_id, words, part, row)``: the told archive or a pasted line's words, else
    a self entry's kept text (§5.2's "archived words"). Read off the metadata: no recall, no touch."""
    out = []
    if mem is None:
        return out
    for part in (mem.fast, mem.slow):
        for row, m in enumerate(part.meta):
            if m.retired:
                continue
            out.append((int(m.entry_id), m.told_text or m.kept_text or m.debug_text, part, row))
    return out


def held_by(entries, facts: list) -> list[list[list[int]]]:
    """Per fact, per alternative, the live entries whose words hold its span (`a55_attribution._holds`)."""
    return [[[i for i, words, _, _ in entries if words and ATT._holds(alt["span"], words)] for alt in fact]
            for fact in facts]


def question_key(mind, text: str) -> np.ndarray:
    """The key `Mind.ask_many` would recall ``text`` by (``encode(..., as_query=True)``). With a backbone in hand it is
    read off the backbone alone, exactly as `encoder.BatchedEncoder.encode` pools it, so no content pass (the reader's
    forward over the text) runs for a number the product never sees."""
    enc = mind.encoder
    backbone = getattr(enc, "backbone", None)
    if backbone is None:
        return np.asarray(enc.encode([text], as_query=True)[0].key, np.float32)
    import torch

    prefix = getattr(enc, "query_prefix", "") or ""
    with torch.inference_mode():
        pooled = backbone([prefix + text] if prefix else [text])[2]
    return pooled.float().cpu().numpy().astype(np.float32)[0]


def key_top(mind, mem, entries, text: str, k: int = TOP_K) -> list[int]:
    """The question key's top ``k`` over ``entries``, best first, ties in store order (`LatentMemory.recall`'s rule):
    unit keys, one matrix-vector product a store part, no floor, no touch."""
    if not entries or mem is None:
        return []
    q = mem._unit(question_key(mind, text))
    sims = {}
    for part in (mem.fast, mem.slow):
        if len(part):
            got = part.sims(q)
            sims[id(part)] = got
    scored = [(float(sims[id(part)][row]), n, i) for n, (i, _, part, row) in enumerate(entries)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [i for _, _, i in scored[:k]]


def bm25_top(entries, text: str, k: int = TOP_K) -> list[int]:
    """BM25's top ``k`` over the entries' words (the project's BM25, `longmemeval.LexicalRetriever`), best first, ties
    to the later entry as its rule breaks them. Only entries with a lexical score above zero: one sharing no term with
    the question is not something BM25 found, and the ladder's "lexical" and the fusion's tops read this list as
    found (an entry with no words scores nothing)."""
    if not entries:
        return []
    scores = LexicalRetriever().scores(text, [w or "" for _, w, _, _ in entries])
    order = sorted((n for n in range(len(scores)) if scores[n] > 0), key=lambda n: (-scores[n], -n))
    return [entries[n][0] for n in order[:k]]


def rrf(*rankings: list[int], c: int = RRF_C) -> list[int]:
    """Reciprocal-rank fusion of rankings (best first): score 1 / (c + rank), summed; ties to the smaller id."""
    score: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            score[i] += 1.0 / (c + rank)
    return sorted(score, key=lambda i: (-score[i], i))


def probe_state(mind, info: dict, history: list) -> dict:
    """The memory as the probe meets it, before its turn: the holders, the key's and BM25's tops over the intended
    store, whether a gold is live in the told store, and whether the open window holds a gold (G4)."""
    mem = store_of(mind, info["store"])
    entries = live_entries(mem)
    told = entries if info["store"] == "told" else live_entries(mind.memory)
    text = info["q_text"] or info["text"]
    hist = [x for pair in history[-HISTORY:] for x in pair]
    return {"held": held_by(entries, info["facts"]), "key_top": key_top(mind, mem, entries, text),
            "bm25_top": bm25_top(entries, text), "key_text": text,
            "gold_live": (None if not info["answers"] else
                          any(w and EP.matched_gold(w, info["answers"]) is not None for _, w, _, _ in told)),
            "gold_in_history": any(SET.mentions(x, info["answers"] + info["variants"]) for x in hist),
            "n_live": len(entries)}


# =====================================================================================================================
# the trace of an episode
# =====================================================================================================================

class EpisodeTrace:
    """The episode's turns as the ladder reads them (`a55_attribution.ProbeRecord`): each turn's pieces, plan and task
    reading by address; every write, sleep, touch and retirement, in order, each with the turn it fell in and its
    store (a write, sleep or touch also with ``seq``, its place among its turn's events, which G2 under T reads).

    A self-store event of a turn is dated by the reply it holds (the seeded reply's address; a generated probe reply
    has none, so the probe's own), since an OR fact's evidence is that reply; a told-store event by the user's turn.
    Append-only, so the state at a probe is a prefix (`prefix`)."""

    LISTS = ("writes", "sleeps", "touches", "retirements")

    def __init__(self, *, strict: bool = True) -> None:
        self.turns: dict[str, dict] = {}
        self.writes: list[dict] = []
        self.sleeps: list[dict] = []
        self.touches: list[dict] = []
        self.retirements: list[dict] = []
        # A run needs the trace and refuses a turn without one; `scripts/a55_guard.py` replays the same protocol with
        # the trace off (``strict=False``), where a turn records nothing here.
        self.strict = strict

    def add(self, address: str, reply_address: str | None, last_turn: dict) -> dict | None:
        trace = last_turn.get("trace")
        if trace is None:
            if not self.strict:
                self.turns[address] = {"pieces": [], "whole_turn": last_turn.get("whole_turn"),
                                       "task_turn": last_turn.get("task_turn")}
                return None
            raise RuntimeError("the product ran without its trace (Mind.trace): the ladder would read nothing")
        own = reply_address or address
        self.turns[address] = {"pieces": [{**p, "holds_question": False} for p in trace.get("pieces") or ()],
                               "whole_turn": last_turn.get("whole_turn"), "task_turn": last_turn.get("task_turn"),
                               "continuation": trace.get("continuation")}
        for w in trace.get("writes") or ():
            self.writes.append({**w, "turn": own if w.get("store") == "self" else address})
        for s in trace.get("sleeps") or ():
            self.sleeps.append({**s, "turn": own if s.get("store") == "self" else address})
        for t in trace.get("touches") or ():
            self.touches.append({**t, "turn": address})
        for r in trace.get("retirements") or ():
            self.retirements.append({**r, "turn": address})
        return trace

    def prefix(self) -> dict:
        return {name: len(getattr(self, name)) for name in self.LISTS}

    def as_dict(self) -> dict:
        return {"turns": self.turns, **{name: getattr(self, name) for name in self.LISTS}}

    @classmethod
    def from_dict(cls, d: dict, prefix: dict | None = None) -> "EpisodeTrace":
        out = cls()
        out.turns = dict(d.get("turns") or {})
        n = prefix or {}
        for name in cls.LISTS:
            setattr(out, name, list(d.get(name) or ())[:n.get(name)])
        return out


def answer_for(trace: dict, q: int | None) -> tuple[dict | None, int | None]:
    """The answer that wrote the question's reply: its piece's own, or row A43's continuation for a piece that was
    told; None when the question got none."""
    pieces = trace.get("pieces") or ()
    answers = trace.get("answers") or ()
    if q is None or q >= len(pieces):
        return None, None
    i = pieces[q].get("answer")
    if i is None:
        i = trace.get("continuation")
    if i is None or i >= len(answers):
        return None, None
    return answers[i], i


# =====================================================================================================================
# one turn
# =====================================================================================================================

def _stream_kw(env) -> dict:
    return {"stream": A52._sink} if env.stream else {}


def seeded_turn(env, turn: dict, history: list, etrace: EpisodeTrace, *, reply: str | None = None) -> dict:
    """One turn whose reply is given (the author's, or a reply an arm recorded): the product routes, writes and recalls
    as it would and the reply stands where its own would (`a52_eval.seeded`); the window gains chat.py's pair."""
    mind = env.mind
    text = turn["text"]
    said = turn["reply"] if reply is None else reply
    calls: list = []
    t0 = time.perf_counter()
    with A52.seeded(mind, said or "", calls):
        _, answers, routes = mind.turn_detail(text, history=history[-HISTORY:], assistant=True, **_stream_kw(env))
    seconds = time.perf_counter() - t0
    pair = EA.window_pair(text, said or "", routes, mind.last_turn.get("answer_tells"))
    if pair is not None:
        history.append(pair)
    etrace.add(turn["address"], turn["reply_address"] if reply is None else turn["address"], mind.last_turn)
    return {"address": turn["address"], "type": turn["type"], "routes": [str(r) for r in routes],
            "seconds": round(seconds, 4), "writes": len(mind.last_turn.get("writes") or ())}


def probe_turn(env, info: dict, history: list, etrace: EpisodeTrace, *, arm: str, forced: dict | None = None) -> dict:
    """One scored question, generated and streamed as the verb streams, with the memory it met (`probe_state`, read
    first) and what its turn did (the product's trace)."""
    mind = env.mind
    state = probe_state(mind, info, history)
    prefix = etrace.prefix()
    hist = list(history[-HISTORY:])
    calls: list = []
    t0 = time.perf_counter()
    sink = EA.TimedSink(t0)
    with A52.chat_calls(mind, calls), (forced_route(mind, info, **forced) if forced else contextlib.nullcontext()):
        reply, answers, routes = mind.turn_detail(info["text"], history=hist, assistant=True,
                                                  **({"stream": sink} if env.stream else {}))
    seconds = time.perf_counter() - t0
    reply = str(reply)
    pair = EA.window_pair(info["text"], reply, routes, mind.last_turn.get("answer_tells"))
    if pair is not None:
        history.append(pair)
    trace = etrace.add(info["address"], None, mind.last_turn)
    turn = etrace.turns[info["address"]]
    q = info["q_piece"] if info["q_piece"] is not None and info["q_piece"] < len(turn["pieces"]) else None
    if [p["words"] for p in turn["pieces"]] != split_sentences(info["text"]):
        q = None        # the product cut the message otherwise than the harness read it: the ladder reads "other"
    for n, p in enumerate(turn["pieces"]):
        p["holds_question"] = n == q
    answer, index = answer_for(trace or {}, q)
    chats = [a for c in calls for a in c.get("answers") or ()]
    shown = A52.answer_text(reply)
    return {**{k: info[k] for k in ("probe", "episode", "category", "form", "address", "session", "text", "store")},
            "arm": arm, "q_piece": q, "q_text": info["q_text"], "reply": reply[:W.REPLY_CAP], "shown": shown,
            "routes": [str(r) for r in routes], "seconds": round(seconds, 3), "first_byte_s": sink.first(),
            "history_pairs": len(hist), "gold_in_history": state["gold_in_history"], "forced": bool(forced),
            "held": state["held"], "gold_live": state["gold_live"], "key_top": state["key_top"],
            "bm25_top": state["bm25_top"], "key_text": state["key_text"], "n_live": state["n_live"],
            "pieces": turn["pieces"], "whole_turn": turn["whole_turn"], "task_turn": turn["task_turn"],
            "answer_index": index, "answer": answer, "n_answers": len(answers),
            "cut": any(bool(a.get("cut")) for a in chats), "chats": chats, "prefix": prefix,
            "harness_error": None}


@contextlib.contextmanager
def forced_route(mind, info: dict, *, want_self: bool):
    """Ro (§3): the probe's question forced onto its intended route for the length of its turn -- the ask route, on
    the self store for OR (``want_self``) and the told store otherwise. The question piece routes to ask
    (`Mind._piece_route`), the whole-turn plan of the Mind's own rule leaves the message to its pieces with that piece
    in its ``ask`` (as `eval_piles.forced_chat` forces the other way), and the self route answers ``want_self``. Every
    other piece routes as it would."""
    import jepa.mind.system as SYS

    q_text = info["q_text"]
    name = EP.FORCED_PLANS.get(mind.whole_turn_rule) if getattr(mind, "whole_turn", False) else None
    inner_plan = getattr(SYS, name) if name else None
    saved = {k: vars(mind).get(k, A52._MISSING) for k in ("_piece_route", "_self_routes")}
    inner_route = mind._piece_route

    def piece_route(sentence, history, assistant):
        return ASK if sentence == q_text else inner_route(sentence, history, assistant)

    def plan(text, pieces=None, wheres=None):
        got = inner_plan(text, pieces, wheres)
        pieces = split_sentences(text) if pieces is None else list(pieces)
        q = [i for i, p in enumerate(pieces) if p == q_text]
        ask = sorted(set([] if got.get("whole") else (got.get("ask") or [])) | set(q))
        return {**got, "whole": False, "tell": [], "ask": ask, "forced": True}

    mind._piece_route = piece_route
    mind._self_routes = lambda texts, keys=None: [bool(want_self)] * len(texts)
    if inner_plan is not None:
        setattr(SYS, name, plan)
    try:
        yield
    finally:
        if inner_plan is not None:
            setattr(SYS, name, inner_plan)
        for k, v in saved.items():
            A52._restore(mind, k, v)


def question_route(record: dict) -> str | None:
    """The route a probe's question piece ended on, or None when the record holds no question piece."""
    q = record.get("q_piece")
    pieces = record.get("pieces") or ()
    return None if q is None or q >= len(pieces) else pieces[q].get("route")


def on_route(record: dict) -> bool | None:
    """Whether a probe's question took its intended route (§5.2's rung 2, read the ladder's way): ask, on the self
    store for OR and the told store otherwise. None when the record holds no question piece."""
    q = record.get("q_piece")
    pieces = record.get("pieces") or ()
    if q is None or q >= len(pieces):
        return None
    p = pieces[q]
    return p.get("route") == ASK and bool(p.get("about_self")) == (record.get("category") == SELF_CATEGORY)


# =====================================================================================================================
# the product arms: S, C (with Ro inside it), F, Sh
# =====================================================================================================================

@contextlib.contextmanager
def clocked(mind, clock):
    """The product's clock is the session's for the length of the block (`Mind.clock`, as A52's arms set it); the line
    keeps ``wall_clock`` off, so no prompt reads it, and it is put back after."""
    saved = vars(mind).get("clock", A52._MISSING)
    mind.clock = clock
    try:
        yield
    finally:
        A52._restore(mind, "clock", saved)


def store_digest(path, *, recalled: bool = True) -> str:
    """A saved store's digest less its read counters (``residence``): what G2 compares between S and C at every
    session boundary under shape H. ``recalled=False`` leaves out each entry's retrieval-use count too (the
    ``*_recalled`` arrays), which T17's own fetch moves under shape T; G2 under T reports it beside the byte digest."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for name in sorted(z.files):
            if not recalled and name.endswith("_recalled"):
                continue
            arr = z[name]
            if name == "header":
                head = json.loads(arr.tobytes().decode("utf-8"))
                head.pop("residence", None)
                h.update(b"header" + json.dumps(head, sort_keys=True).encode("utf-8"))
            else:
                h.update(f"{name}|{arr.dtype}|{arr.shape}".encode("utf-8") + np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def run_product_episode(env, ep: dict, arm: str, *, ro: dict | None = None, keep_end: Path | None = None,
                        strict: bool = True) -> tuple[dict, list[dict]]:
    """One episode through a product arm (S or C), session by session, each from the memory the last one saved
    (`a52_eval.new_session`). With ``ro`` (C's run), after each session every probe of it that C sent off its intended
    route is replayed from the session's saved start with its question forced onto that route (`ro_session`), up to
    ``ro["cap"]`` over the run. ``keep_end`` keeps the episode's end memory there, for Sh. ``strict`` False lets a turn
    run without the trace (the guard's off arm)."""
    mind = env.mind
    clock = A52.SimClock()
    work = Path(env.episode_dir or env.scratch) / arm
    shutil.rmtree(work, ignore_errors=True)
    etrace = EpisodeTrace(strict=strict)
    rec = {"arm": arm, "episode": ep["id"], "tier": env.tier, "probes": [], "turns": [], "sessions": []}
    ro_recs: list[dict] = []
    t_start = time.perf_counter()
    env.vram_reset()
    ends: list[Path] = []
    with clocked(mind, clock):
        W.fresh_memory(mind, env.tier, env.latents_dir)
        for k, sess in enumerate(ep["sessions"]):
            clock.at = sess["at"]
            if k:
                A52.new_session(mind, ends[k - 1])
            start = etrace.prefix()
            before = len(rec["probes"])
            t0 = time.perf_counter()
            history: list = []
            for turn in sess["turns"]:
                if turn["type"] == "probe":
                    info = probe_info(ep, {**turn, "session": sess["pos"], "at": sess["at"]})
                    got = probe_turn(env, info, history, etrace, arm=arm)
                    rec["probes"].append(got)
                    rec["turns"].append({"address": turn["address"], "type": "probe", "routes": got["routes"],
                                         "seconds": got["seconds"]})
                else:
                    rec["turns"].append(seeded_turn(env, turn, history, etrace))
            path = A52.save_session(mind, work / f"s{k}")
            ends.append(path)
            said = path.with_name(f"{path.stem}.said{path.suffix}")
            rec["sessions"].append({"pos": sess["pos"], "at": sess["at"].isoformat(), "turns": len(sess["turns"]),
                                    "seconds": round(time.perf_counter() - t0, 2),
                                    "bytes": A52.dir_bytes(path.parent), "told_sha256": store_digest(path),
                                    "told_sha256_no_recalled": store_digest(path, recalled=False),
                                    "said_sha256": store_digest(said) if said.is_file() else None})
            if ro is not None and k:
                ro_recs += ro_session(env, ep, sess, ends[k - 1], etrace, start, rec, ro, clock)
            if k:
                shutil.rmtree(ends[k - 1].parent, ignore_errors=True)
            say(f"  {ep['id']} {arm}: session {k + 1}/{len(ep['sessions'])}, {len(rec['probes']) - before} probes, "
                f"{time.perf_counter() - t0:.0f}s")
        if keep_end is not None and ends:
            shutil.rmtree(keep_end, ignore_errors=True)
            shutil.copytree(ends[-1].parent, keep_end)
    shutil.rmtree(work, ignore_errors=True)
    rec["trace"] = etrace.as_dict()
    rec["seconds"] = round(time.perf_counter() - t_start, 2)
    rec["vram_peak_mib"] = env.vram_peak()
    rec["process"] = W.process_memory()
    return rec, ro_recs


def ro_session(env, ep: dict, sess: dict, start: Path, etrace: EpisodeTrace, prefix: dict, rec: dict, ro: dict,
               clock) -> list[dict]:
    """Ro for one session of C's run (§3): each probe of the session C sent off its intended route (`on_route`), once
    each and while the run's cap allows, replayed from the session's saved start -- every turn before it seeded, an
    earlier probe with C's own recorded reply -- with its question forced onto the intended route (`forced_route`).
    G5 is read on each re-ask's own trace."""
    mind = env.mind
    out = []
    replies = {p["probe"]: p["reply"] for p in rec["probes"]}
    for p in [p for p in rec["probes"] if p["session"] == sess["pos"]]:
        if on_route(p) is not False:
            continue
        if ro["cap"] is not None and ro["done"] >= ro["cap"]:
            ro["over_cap"] += 1
            continue
        A52.new_session(mind, start)
        clock.at = sess["at"]
        sub = EpisodeTrace.from_dict(copy.deepcopy(etrace.as_dict()), prefix)
        history: list = []
        t0 = time.perf_counter()
        for turn in sess["turns"]:
            if turn["address"] == p["address"]:
                break
            if turn["type"] == "probe":
                seeded_turn(env, turn, history, sub, reply=replies.get(turn["raw"]["probe_id"], ""))
            else:
                seeded_turn(env, turn, history, sub)
        info = probe_info(ep, {**next(t for t in sess["turns"] if t["address"] == p["address"]),
                               "session": sess["pos"], "at": sess["at"]})
        got = probe_turn(env, info, history, sub, arm=RO, forced={"want_self": info["store"] == "self"})
        got["replay_seconds"] = round(time.perf_counter() - t0, 3)
        got["c_route"] = {"pieces": p["pieces"], "q_piece": p["q_piece"]}
        got["g5"] = on_route(got)
        ro["done"] += 1
        out.append(got)
    return out


def run_fresh_probe(env, info: dict, *, arm: str, memory: Path | None) -> dict:
    """One probe as the first turn of a fresh session: an empty memory (F) or another episode's end memory (Sh), the
    clock at the probe's session date, an empty window."""
    mind = env.mind
    clock = A52.SimClock(datetime.fromisoformat(info["at"]))
    with clocked(mind, clock):
        if memory is None:
            W.fresh_memory(mind, "ram")
        else:
            A52.new_session(mind, memory)
        return probe_turn(env, info, [], EpisodeTrace(), arm=arm)


def sh_episodes(ids: list[str], limit: int | None = None) -> dict[str, str]:
    """Sh's episodes, every third by id from the first (§3), each with its donor -- the next episode by id, the last's
    the first's -- and the cut order's first cut (``limit``, the first that many)."""
    order = sorted(ids)
    chosen = order[::SH_EVERY]
    if limit is not None:
        chosen = chosen[:int(limit)]
    return {e: order[(order.index(e) + 1) % len(order)] for e in chosen}


# =====================================================================================================================
# the plain arms: Co and Cr
# =====================================================================================================================

def _when(at: datetime) -> str:
    return SET._when(at.isoformat())


def co_items(ep: dict, info: dict) -> list[str]:
    """Co's context (§3, A52's ceiling-oracle): every evidence turn (each fact's every alternative) and every turn
    holding a stale, confusable or near-miss value before the probe, dated, in the conversation's order. A user turn is
    "The person told you on <date>: <text>"; an assistant turn (OR's evidence, or a value first said in a reply) is
    the person's turn before it and the reply, as one exchange."""
    addresses = {alt["turn"] for fact in info["facts"] for alt in fact}
    if isinstance(info.get("near_miss"), dict) and info["near_miss"].get("turn"):
        addresses.add(info["near_miss"]["turn"])
    order = lambda a: (int(a.split(".")[0]), int(a.split(".")[1]))  # noqa: E731
    for value in info["stale"] + info["confusable"]:
        for address, t in sorted(ep["by_address"].items(), key=lambda kv: order(kv[0])):
            if order(address) >= order(info["address"]):
                break
            if SET.contains(value, SET.pad(t.get("text", ""))):
                addresses.add(address)
                break
    out = []
    for address in sorted(addresses, key=order):
        t = ep["by_address"].get(address)
        if t is None or order(address) >= order(info["address"]):
            continue
        when = _when(t["at"])
        if t.get("role") == "assistant":
            s, i = address.split(".")
            prev = ep["by_address"].get(f"{s}.{int(i) - 1}") or {}
            out.append(f"On {when} the person said: {prev.get('text', '')}\nAnd you replied: {t['text']}")
        else:
            out.append(f"The person told you on {when}: {t['text']}")
    return out


def co_prompt(ep: dict, info: dict) -> str:
    """Co's prompt: the probe's session date as a header, the context (`co_items`), then the question as sent."""
    at = datetime.fromisoformat(info["at"])
    return "\n\n".join([A52.date_header(at), *co_items(ep, info)]) + f"\n\nPerson: {info['text']}"


def plain_record(info: dict, out: dict, *, arm: str, prompt: str, tokens: int, extra: dict | None = None) -> dict:
    shown = A52.answer_text(out["reply"])
    return {**{k: info[k] for k in ("probe", "episode", "category", "form", "address", "session", "text")},
            "arm": arm, "reply": str(out["reply"])[:W.REPLY_CAP], "shown": shown, "prompt_tokens": int(tokens),
            "prompt_sha256": sha256_text(prompt), "gold_in_prompt": SET.mentions(prompt, info["answers"]),
            "think_tokens": out.get("think_tokens"), "think_forced": out.get("think_forced"), "cut": out.get("cut"),
            "new_tokens": out.get("new_tokens"), "seconds": round(float(out.get("seconds") or 0.0), 3),
            **(extra or {})}


def run_co_episode(env, ep: dict) -> dict:
    """Co over one episode, ``env.floor_batch`` prompts a batch (plain Qwen3 thinking, adapters off)."""
    probes = episode_probes(ep)
    rec = {"arm": CO, "episode": ep["id"], "probes": []}
    env.vram_reset()
    t0 = time.perf_counter()
    prompts = [co_prompt(ep, p) for p in probes]
    for i in range(0, len(prompts), env.floor_batch):
        outs = env.plain(prompts[i:i + env.floor_batch])
        for p, prompt, out in zip(probes[i:i + env.floor_batch], prompts[i:i + env.floor_batch], outs):
            rec["probes"].append(plain_record(p, out, arm=CO, prompt=prompt, tokens=env.count(prompt),
                                              extra={"batch": env.floor_batch}))
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    rec["vram_peak_mib"] = env.vram_peak()
    return rec


def gold_sentences(ep: dict, info: dict) -> list[str]:
    """Cr's gold evidence (§3, A54's gold ceilings): each fact's first alternative as the sentence of its turn that
    holds the span (`data.split_sentences`, the product's own cut), in the conversation's order; for OR, the self
    entry the reply would be kept as (`system.self_entry_text`: the person's turn and the reply)."""
    order = lambda a: (int(a.split(".")[0]), int(a.split(".")[1]))  # noqa: E731
    out = []
    for fact in sorted(info["facts"], key=lambda f: order(f[0]["turn"])):
        alt = fact[0]
        t = ep["by_address"][alt["turn"]]
        if info["store"] == "self":
            s, i = alt["turn"].split(".")
            prev = ep["by_address"].get(f"{s}.{int(i) - 1}") or {}
            said = self_entry_text(prev.get("text", ""), t["text"])
        else:
            said = next((x for x in data_sentences(t["text"]) if alt["span"] in x), alt["span"])
        if said not in out:
            out.append(said)
    return out


def run_cr_episode(env, ep: dict) -> dict:
    """Cr over one episode's answerable probes: the latent reader on the gold sentences' latents (S's reader, L), the
    text reader on their words (C's reader: under shape T the call checkpoint's text reader, T17 with its hop and call
    heads, read here with no fetch), and on OR the self route's reader (the bridge on the self entries' words,
    `Mind._ask_self_verbatim`'s), which both lines share. Each fact's first evidence sentence (the self entry for OR);
    Cr feeds no bar."""
    mind = env.mind
    rec = {"arm": CR, "episode": ep["id"], "probes": []}
    t0 = time.perf_counter()
    for info in episode_probes(ep):
        if info["category"] == NT:
            continue
        gold = gold_sentences(ep, info)
        q = info["q_text"] or info["text"]
        row = {**{k: info[k] for k in ("probe", "episode", "category", "form", "address", "session", "text")},
               "arm": CR, "question": q, "gold": gold}
        t1 = time.perf_counter()
        if info["store"] == "self":
            got = mind.bridge.answer_many([q], [gold], [()])[0]
            said = {"L": got.text, "T": got.text}
            row["reader"] = {"L": "self", "T": "self"}
        else:
            latents = [e.latents for e in mind.encoder.encode(gold)]
            said = {"L": mind.read_scored([q], [latents])[0][0], "T": mind.read_words([q], [gold])[0]}
            row["reader"] = {"L": "latents", "T": "words"}
        row["seconds"] = round(time.perf_counter() - t1, 3)
        row["replies"] = {k: str(v)[:W.REPLY_CAP] for k, v in said.items()}
        rec["probes"].append(row)
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    return rec


# =====================================================================================================================
# the record the ladder reads
# =====================================================================================================================

def turn_before(address: str) -> str | None:
    s, _, i = str(address).partition(".")
    return f"{s}.{int(i) - 1}" if i.isdigit() and int(i) > 0 else None


def narrow_self_bind(check: dict, held: list | None, looks: list[dict]) -> dict:
    """The self route's binding check as the ladder reads it (the phase-2 audit's ruling 7): it acted on the probe only
    when some fact has a holder the check held back and no holder shown as words -- a fact the model could not read
    because of the check -- and its draft is then those held-back holders' words alone. Held back from anything else,
    it kept nothing the answer needed from the model, and it is read as not having acted (``acted`` None, with the
    trace's own beside it). A record without holders is left as the trace wrote it."""
    if check.get("name") != "self_bind" or check.get("acted") is None or not isinstance(held, list):
        return check
    shown_as: dict[int, set] = defaultdict(set)
    for look in looks:
        for i, how in zip(look.get("ids") or (), look.get("shown_as") or ()):
            shown_as[i].add(how)
    withheld = {int(i): str(w) for i, w in check.get("withheld") or ()}
    words: list[str] = []
    for fact in held:
        holders = sorted({e for alt in fact for e in alt})
        if any(SHOWN_WORDS in shown_as.get(e, ()) for e in holders):
            continue
        words += [withheld[e] for e in holders if e in withheld and withheld[e] not in words]
    base = {**check, "trace_acted": check.get("acted"), "trace_draft": check.get("draft")}
    if not words:
        return {**base, "acted": None}
    return {**base, "draft": " ".join(words)}


def ladder_record(probe: dict, info: dict, trace: dict | None) -> dict:
    """`a55_attribution.ProbeRecord` for one probe of S or C (or Ro), without its labels, which the score adds: the gold
    block from the set; from the run, what the probe met (``held``, ``key_top``, ``bm25_top``), the episode's writes,
    sleeps and retirements up to the probe in the intended store only -- a self entry repeats the person's whole line,
    so a told fact's span is also in the self store's write at the same turn, which must not stand in for the told
    write -- the evidence turns' and the probe's own pieces (for OR, whose evidence is a reply, the user turn before
    it, which the self store keeps the reply from), and the question's answer's looks, call, hop, reads and checks
    (the self route's binding check narrowed to the holders it kept from the model, `narrow_self_bind`)."""
    store = info["store"]
    et = EpisodeTrace.from_dict(trace or {}, probe.get("prefix"))
    writes = [w for w in et.writes if w.get("store") == store]
    sleeps = [s for s in et.sleeps if s.get("store") == store]
    retirements = et.retirements if store == "told" else []
    answer = probe.get("answer") or {}
    turns = {}
    for address in [alt["turn"] for fact in info["facts"] for alt in fact]:
        if address in et.turns:
            turns[address] = et.turns[address]
        elif store == "self" and turn_before(address) in et.turns:
            turns[turn_before(address)] = et.turns[turn_before(address)]
    turns[info["address"]] = {"pieces": probe.get("pieces") or [], "whole_turn": probe.get("whole_turn"),
                              "task_turn": probe.get("task_turn")}
    looks = [{k: look.get(k) for k in ("kind", "ids", "sims", "via", "shown_as")} for look in answer.get("looks") or ()]
    shown = {i for look in looks for i in look["ids"] or ()}
    held = probe.get("held")
    span_shown = None if held is None else [[bool(set(alt) & shown) for alt in fact] for fact in held]
    checks = [narrow_self_bind(c, held, looks) for c in answer.get("checks") or []]
    return {"probe_id": info["probe"], "episode": info["episode"], "arm": probe.get("arm"),
            "category": info["category"], "answers": info["answers"], "variants": info["variants"],
            "stale": info["stale"], "confusable": info["confusable"], "facts": info["facts"],
            "held": held, "writes": writes, "sleeps": sleeps, "retirements": retirements, "turns": turns,
            "gold_live": probe.get("gold_live"), "question_turn": info["address"], "looks": looks,
            "call_fired": answer.get("call_fired"), "hop_added": answer.get("hop_added"),
            "text_read": answer.get("text_read"), "span_shown": span_shown, "key_top": probe.get("key_top"),
            "bm25_top": probe.get("bm25_top"), "checks": checks, "reply": probe.get("shown"),
            "cut": probe.get("cut"), "harness_error": probe.get("harness_error")}


# =====================================================================================================================
# what a run runs on: the lines (G1), the code, the test's plan
# =====================================================================================================================

def verb_pin(argv: list[str] | None = None) -> dict:
    """S pinned (G1): the relay chat verb's argv must hash to `S_VERB_SHA256`, the verb A55 was registered on."""
    argv = A52.verb_argv() if argv is None else list(argv)
    got = sha256_text(json.dumps(argv))
    if got != S_VERB_SHA256:
        raise SystemExit(f"the relay chat verb's argv hashes to {got}, not S's pin {S_VERB_SHA256}: the verb has moved "
                         "since A55 was registered; decide which line S is before running")
    return {"argv": argv, "sha256": got}


def c_shape(value: str | None) -> str:
    shape = str(value or C_SHAPE).lower()
    if shape not in C_FLAGS:
        raise SystemExit(f"--c-shape is one of {sorted(C_FLAGS)}, got {value!r}")
    return shape


def line_argv(line: str, shape: str, verb: list[str] | None = None) -> list[str]:
    """The chat.py command line each line is (G1): S the verb's (``verb``, the relay's by default); C the verb's and
    decision 46's flags for the shape, and under T its own call's tau in place of the verb's (`a54c_stats.SHAPES`)."""
    argv = list(A52.verb_argv() if verb is None else verb)
    if line == S:
        return argv
    extra = list(C_FLAGS[shape])
    if shape == "t":
        at = argv.index("--hop-fire")
        argv = argv[:at + 1] + [f"call:@{T_TAU}"] + argv[at + 2:]
    return argv + extra


def _rel(path) -> str:
    p = Path(str(path))
    if p.is_absolute():
        try:
            return str(p.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            return str(p)
    return str(p)


def data_files(*, checkpoint: str | None = None, worth: str | None = None) -> list[str]:
    """Every checkpoint and data file a run reads, repo-relative: the line's -- the checkpoint and worth file it is
    given (the shipped ones by default), the self-route head and A52's `LINE_FILES` -- both shapes' text checkpoints
    and T's tau, the set and its pins, the rubric and the controls."""
    import bench_product as P

    return sorted({_rel(checkpoint or P.SHIPPED_CHECKPOINT), _rel(worth or P.SHIPPED_WORTH), A52.SELF_ROUTE_HEAD,
                   *A52.LINE_FILES, *TEXT_CHECKPOINTS.values(), T_TAU, *SPLIT_FILES["dev"], *SPLIT_FILES["test"],
                   str(Path(PINS).relative_to(ROOT)), RUBRIC, CONTROLS})


def code_state(snap=None, *, checkpoint: str | None = None, worth: str | None = None) -> dict:
    """``{path: sha256}`` over every repository file this script can import (`a52_eval.import_closure`, lazy imports
    included) and every data file it reads (`data_files`, with the checkpoint and worth file the step is given), as
    ``snap`` holds them: the working tree by default (what a run on the laptop's checkout reads), or one commit's
    blobs (`a52_eval.Snapshot`, what the plan pins). A missing file is None."""
    snap = snap or A52.Snapshot()
    out = {}
    for rel in sorted(set(A52.import_closure("scripts/a55_eval.py", snap=snap))
                      | set(data_files(checkpoint=checkpoint, worth=worth))):
        if Path(rel).is_absolute():
            out[rel] = sha256_file(rel) if Path(rel).is_file() else None
            continue
        data = snap.read(rel)
        out[rel] = None if data is None else hashlib.sha256(data).hexdigest()
    return out


PIN_REF = "HEAD"


def code_pin(*, checkpoint: str | None = None, worth: str | None = None, root: Path = ROOT) -> dict:
    """The test's code state as the plan pins it: read from HEAD's blobs (A52's `code_pin`), so the pin is what a
    checkout of that commit runs -- and the laptop runs a checkout. Several agents share the VPS's working tree, so a
    pin of the tree could never be clean; the files whose working-tree bytes are not HEAD's are reported beside it."""
    snap, tree = A52.Snapshot(PIN_REF, root), A52.Snapshot(None, root)
    files = code_state(snap, checkpoint=checkpoint, worth=worth)

    def here(rel: str) -> str | None:
        data = tree.read(rel)
        return None if data is None else hashlib.sha256(data).hexdigest()

    differs = sorted(f for f in files if not Path(f).is_absolute() and here(f) != files[f])
    harness = "scripts/a55_eval.py"
    return {"files": files, "sha256": sha256_text(json.dumps(files, sort_keys=True)), "ref": PIN_REF,
            "commit": snap.commit, "tree_differs": differs,
            "harness_is_pinned": files.get(harness) is not None and harness not in differs,
            "how": "every repository file scripts/a55_eval.py can import and every checkpoint and data file it reads "
                   "(the step's own checkpoint and worth file among them), by sha256 of HEAD's blobs"}


def judging_fingerprint() -> dict:
    """What a judge's labels are read against: the rubric, the controls and the attribution rule, by their bytes."""
    return {"rubric": sha256_file(ROOT / RUBRIC), "controls": sha256_file(ROOT / CONTROLS),
            "attribution": ATT.rule_sha256()}


def read_plan(path) -> dict:
    """The test's plan from dev (`plan`): the cuts, the episodes, Sh's and Ro's limits, C's shape and the code pin.
    Refused unless complete and written for this script's registration."""
    p = Path(str(path)) if path else None
    if p is None or not p.is_file():
        raise SystemExit(f"the test runs on dev's plan (--mode plan writes {DEFAULT_PLAN}); none at {path}")
    got = read_json(p)
    if got.get("row") != ROW or not got.get("complete"):
        raise SystemExit(f"{path} is not a complete A55 plan ({got.get('missing')})")
    return {**got, "path": str(path), "sha256": sha256_file(p)}


def uncommitted(paths, root: Path = ROOT) -> list[str] | None:
    """The files among ``paths`` whose bytes are not HEAD's (modified, staged or untracked), a field the plan reports
    beside its pin and never waits on: the pin is HEAD's blobs (`code_pin`), and several agents share this working
    tree. None when git cannot say."""
    try:
        got = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *paths], cwd=root,
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if got.returncode != 0:
        return None
    return sorted(line[3:].split(" -> ")[-1] for line in got.stdout.splitlines() if line.strip())


def pinned_code(pin: dict, state: dict, where: str) -> None:
    """Refuses a test step whose code state is not the plan's pin, naming what moved (A52's `pinned_code`)."""
    moved = sorted(f for f in set(pin) | set(state) if pin.get(f) != state.get(f))
    if moved:
        raise SystemExit(f"{where}: {len(moved)} files differ from the code dev's plan pinned "
                         f"({', '.join(moved[:6])}{', ...' if len(moved) > 6 else ''}): the test runs on the pinned code")


RESUME_KEYS = ("row", "split", "arm", "line", "set_sha256", "seed", "c_shape", "code", "plan_sha256", "limit",
               "episodes_given", "ro_cap", "sh_episodes", "checkpoint", "worth")
# What ``--retry`` adds on resume: an episode that failed, died twice or was skipped (Sh with no donor memory yet) runs
# again. One cut by an error or left mid-way runs again either way. The score counts every episode not "done" as
# missing data, by name (`missing_episodes`).
ENDED = ("died", "failed", "skipped")


def run_path(prefix: str, name: str) -> Path:
    return Path(f"{prefix}-{name}.json")


def open_state(path: Path, head: dict, *, resume: bool) -> dict:
    """An arm's artefact: a new one, or with ``resume`` the one on disk when it is the same run (`RESUME_KEYS`). An
    episode left "started" is one the process died in: counted, and after two deaths recorded as died."""
    state = {"header": head, "episodes": {}}
    if resume and path.is_file():
        old = read_json(path)
        moved = [k for k in RESUME_KEYS if old["header"].get(k) != head.get(k)]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {path} was written")
        for eid, rec in old["episodes"].items():
            if rec.get("status") == "started":
                deaths = int(rec.get("deaths", 0)) + 1
                rec = {**rec, "deaths": deaths, "status": "died" if deaths >= W.MAX_DEATHS else "interrupted"}
            state["episodes"][eid] = rec
        state["header"] = {**old["header"], **{k: head[k] for k in head if k not in old["header"]}}
    return state


def done(state: dict, eid: str, *, retry: bool = False) -> bool:
    """Whether a run step leaves episode ``eid`` alone: done, or ended (failed, died, skipped) without ``retry``."""
    status = (state["episodes"].get(eid) or {}).get("status")
    if status == "done":
        return True
    return status in ENDED and not retry


def artefact_name(arm: str, line: str) -> str:
    return F_C if (arm == F and line == C) else arm


def text_pin(shape: str, root: Path = ROOT) -> dict:
    """C's text checkpoint for ``shape``, by path and sha256, refused before anything loads unless its sha256 is the
    shape's pin (`TEXT_SHA_PREFIXES`): T reads T17 with its hop and call heads (``aeee7e38``), H decision 46.7's T17
    (``8e055835``)."""
    path = TEXT_CHECKPOINTS[shape]
    sha = sha256_file(root / path)
    if not sha.startswith(TEXT_SHA_PREFIXES[shape]):
        raise SystemExit(f"C under shape {shape.upper()} reads with {path} pinned {TEXT_SHA_PREFIXES[shape]}..., and "
                         f"the file is {sha[:12]}")
    return {"path": path, "sha256": sha}


def heads_of(mind) -> dict:
    """What C's text reader carries, read back from the loaded reader (`MindReader.has_query_head`, `has_call_head`)
    and from its checkpoint's config (`Mind.reader_record`): shape T reads with its own query and call heads."""
    reader = getattr(mind, "text_reader", None)
    config = (mind.reader_record().get("text_reader") or {})
    return {"query_head": bool(getattr(reader, "has_query_head", False)),
            "call_head": bool(getattr(reader, "has_call_head", False)),
            "config": {k: config.get(k) for k in ("query_head", "call_head")}}


def load_line_env(args, line: str, shape: str):
    """The line on the laptop (`a45_tools.load_line`, as A52's run loads the verb's line) and plain Qwen3 on its weights
    (`bench_product.base_think_generate`). C is that load with decision 46's keyword arguments for the shape added
    (`a54c_bench.added_to_load`): the shape's own text checkpoint, checked by its sha256 before anything loads
    (`text_pin`), and under T its own call's tau; then the reader is read back (G1), and under T its query and call
    heads (`heads_of`) -- `Mind` refuses ``text_reads="own"`` without a query head, so plain T17 would die at load."""
    import torch

    import a45_tools as A45
    import bench_product as P
    from a54c_bench import added_to_load, line_extra

    pin = verb_pin()
    g1 = {"S_argv_sha256": pin["sha256"], "line": line, "c_shape": shape if line == C else None,
          "argv": line_argv(line, shape)}
    extra: dict = {}
    if line == C:
        text = text_pin(shape)
        extra, provenance = line_extra("text", text_checkpoint=text["path"], text_reads=TEXT_READS[shape],
                                       checks_read="words", hop_fire=f"call:@{T_TAU}" if shape == "t" else None)
        g1.update({"text_checkpoint": text, "extra": extra, "provenance": provenance})
    with (added_to_load(extra) if extra else contextlib.nullcontext()):
        mind, _verb, spec, loaded = A45.load_line(SimpleNamespace(checkpoint=args.checkpoint, worth=args.worth,
                                                                  device=args.device,
                                                                  self_route_head=A52.SELF_ROUTE_HEAD))
    record = mind.reader_record()
    g1["reader"] = record
    if line == C:
        want = {"form": "text", "reads": TEXT_READS[shape], "checks": "words"}
        wrong = {k: record.get(k) for k, v in want.items() if record.get(k) != v}
        if wrong:
            raise SystemExit(f"C's line reads back {wrong}, not decision 46's {want}")
        if shape == "t":
            heads = g1["heads"] = heads_of(mind)
            if not (heads["query_head"] and heads["call_head"]):
                raise SystemExit(f"C under shape T reads with its own query and call heads, and the text reader "
                                 f"loaded from {g1['text_checkpoint']['path']} reads back {heads}")
    elif record.get("form") not in (None, "latents"):
        raise SystemExit(f"S's line reads back a {record.get('form')!r} reader: S reads latents")
    model = mind.reader.model
    tok = model.tok

    def plain(prompts):
        return P.base_think_generate(model, list(prompts))

    def count(body):
        return len(tok(P.base_chat_text(tok, body, thinking=True), add_special_tokens=False)["input_ids"])

    def vram_reset():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def vram_peak():
        return round(torch.cuda.max_memory_reserved() / 2**20, 1) if torch.cuda.is_available() else None

    env = A52.Env(mind=mind, stream=bool(spec.stream), plain=plain, count=count, scratch=Path(args.scratch),
                  free=P._free_cuda, vram_reset=vram_reset, vram_peak=vram_peak, seed=args.seed, floor_batch=CO_BATCH)
    return env, spec, {"line_record": loaded, "verb": pin, "g1": g1,
                       "controls": {"ref_think_liveness": P.ref_think_liveness(model)}}


def run_header(args, split: str, name: str, line: str, shas: dict, *, shape: str, plan: dict | None, code: dict,
               ro_cap, sh: dict) -> dict:
    return {"row": ROW, "registration": REGISTRATION, "split": split, "arm": name, "line": line, "set_sha256": shas,
            "seed": args.seed, "c_shape": shape, "code": code, "plan_sha256": None if plan is None else plan["sha256"],
            "limit": args.limit, "episodes_given": csv(args.episodes) or None, "ro_cap": ro_cap,
            "sh_episodes": sh if name == SH else None, "history": HISTORY, "top_k": TOP_K,
            "judging": judging_fingerprint(), "checkpoint": args.checkpoint, "worth": args.worth,
            "protocol": "sessions in order; the clock at each session's date and time; save and reload at every "
                        "session boundary with an empty history (a new chat.py process); unscored turns seeded with "
                        "the author's replies; probes generated and streamed; the product's trace on (Mind.trace)"}


def run(args) -> dict:
    """One line's arms over one split (module docstring), each arm's artefact rewritten after every episode. On C's
    line: C first, with Ro inside it and the donors' end memories kept for Sh; then F's G3 probes (and every probe if
    their replies differ from S's line's); then Sh; then Cr. On S's line: S, F, Co."""
    split, line = args.split, args.line
    if line not in LINE_ARMS:
        raise SystemExit(f"--line is S or C, got {line!r}")
    arms = csv(args.arms)
    bad = [a for a in arms if a not in LINE_ARMS[line]]
    if bad or not arms:
        raise SystemExit(f"--arms on line {line} are of {LINE_ARMS[line]}, got {arms}")
    if RO in arms and C not in arms:
        raise SystemExit("Ro replays C's sessions inside C's run: name C in --arms too")
    shape = c_shape(args.c_shape)
    plan = read_plan(args.plan) if (split == "test" or args.plan) else None
    if plan is not None and plan.get("c_shape") != shape:
        raise SystemExit(f"--c-shape {shape} differs from the shape dev's C ran ({plan.get('c_shape')!r}), which the "
                         f"plan {plan['path']} records: the test runs C as dev ran it")
    episodes, shas = load_split(split, only=csv(args.episodes))
    if plan is not None:
        keep = set(plan["episodes"])
        episodes = [ep for ep in episodes if ep["id"] in keep]
    if args.limit:
        episodes = episodes[:args.limit]
    by_id = {ep["id"]: ep for ep in episodes}
    sh = sh_episodes(list(by_id), limit=(plan or {}).get("sh_episodes"))
    ro_cap = args.ro_cap if args.ro_cap is not None else (plan or {}).get("ro_cap")
    code = code_state(checkpoint=args.checkpoint, worth=args.worth)
    if split == "test":
        pinned_code((plan.get("code_pin") or {}).get("files") or {}, code, "--mode run")
    names = [artefact_name(a, line) for a in arms]
    states = {n: open_state(run_path(args.out, n), run_header(args, split, n, line, shas, shape=shape, plan=plan,
                                                               code=code, ro_cap=ro_cap, sh=sh), resume=args.resume)
              for n in names}
    for n, state in states.items():
        write_json(run_path(args.out, n), state)
    todo = {n: [e for e in by_id if not done(states[n], e, retry=args.retry)] for n in names}
    if RO in arms:
        # C and its Ro are one unit an episode: either not done runs both again.
        todo[C] = [e for e in by_id if e in set(todo[C]) | set(todo[RO])]
    if SH in arms:
        todo[SH] = [e for e in todo[SH] if e in sh]
    if artefact_name(F, line) == F_C and F_C in todo:
        todo[F_C] = f_c_todo(args, states[F_C], episodes)
        write_json(run_path(args.out, F_C), states[F_C])        # G3 measured again on resume is kept, whatever runs
    say(f"{split} line {line}: {len(episodes)} episodes, arms {arms}, shape {shape}; to run "
        + ", ".join(f"{n} {len(v)}" for n, v in todo.items()))
    if not any(todo.values()):
        return states
    env, spec, loaded = load_line_env(args, line, shape)
    for state in states.values():
        state["header"].update(loaded)
    import bench_product as P

    ends_dir = Path(args.scratch) / split / "ends"
    with P.arm_settings(env.mind, spec):
        env.mind.trace = True
        if C in arms:
            ro = None
            if RO in arms:
                so_far = sum(len((states[RO]["episodes"].get(e) or {}).get("probes") or ())
                             for e in by_id if done(states[RO], e) and e not in set(todo[C]))
                ro = {"cap": ro_cap, "done": so_far, "over_cap": 0}
            donors = set(sh.values())
            for eid in todo[C]:
                product_step(env, args, states, by_id[eid], C, ro=ro, keep_end=ends_dir / eid if eid in donors else None)
        if S in arms:
            for eid in todo[S]:
                product_step(env, args, states, by_id[eid], S)
        if F in arms:
            f_step(env, args, states, episodes, line, todo[artefact_name(F, line)])
        if SH in arms:
            for eid in todo[SH]:
                sh_step(env, args, states, by_id[eid], ends_dir / sh[eid], sh[eid])
        if CO in arms:
            for eid in todo[CO]:
                plain_step(env, args, states, by_id[eid], CO, run_co_episode)
        if CR in arms:
            for eid in todo[CR]:
                plain_step(env, args, states, by_id[eid], CR, run_cr_episode)
    return states


def _started(args, states: dict, names: list[str], eid: str) -> None:
    for n in names:
        prior = states[n]["episodes"].get(eid) or {}
        states[n]["episodes"][eid] = {"status": "started", **({"deaths": prior["deaths"]} if prior.get("deaths") else {})}
        write_json(run_path(args.out, n), states[n])


def _failed(args, states: dict, names: list[str], eid: str, exc: BaseException, env) -> None:
    status = "failed" if W.recoverable(exc) else "error"
    for n in names:
        states[n]["episodes"][eid] = {"status": status, "why": f"{type(exc).__name__}: {exc}"[:600]}
        write_json(run_path(args.out, n), states[n])
    if status == "error":
        raise exc
    say(f"{eid} {names}: failed ({type(exc).__name__}); going on")
    env.free()


def product_step(env, args, states: dict, ep: dict, arm: str, *, ro: dict | None = None,
                 keep_end: Path | None = None) -> None:
    """One episode of S or C (and C's Ro) into their artefacts; C and its Ro are one unit, written together."""
    names = [arm] + ([RO] if ro is not None else [])
    _started(args, states, names, ep["id"])
    env.episode_dir = Path(args.scratch) / args.split / ep["id"]
    env.latents_dir = env.episode_dir / "latents"
    t0 = time.perf_counter()
    try:
        rec, ro_recs = run_product_episode(env, ep, arm, ro=ro, keep_end=keep_end)
    except Exception as exc:  # noqa: BLE001  recorded, and raised again unless the card ran out of memory
        _failed(args, states, names, ep["id"], exc, env)
        return
    finally:
        shutil.rmtree(env.episode_dir, ignore_errors=True)
    states[arm]["episodes"][ep["id"]] = {"status": "done", **rec}
    write_json(run_path(args.out, arm), states[arm])
    if ro is not None:
        states[RO]["episodes"][ep["id"]] = {"status": "done", "probes": ro_recs, "over_cap": ro["over_cap"]}
        write_json(run_path(args.out, RO), states[RO])
    off = sum(on_route(p) is False for p in rec["probes"])
    say(f"  {ep['id']} {arm}: {len(rec['probes'])} probes, {off} off the intended route"
        + (f", {len(ro_recs)} replayed onto it (Ro {ro['done']} so far)" if ro is not None else "")
        + f", {time.perf_counter() - t0:.0f}s")


def g3_probes(episodes: list[dict]) -> list[str]:
    """G3's probes: the first `G3_PROBES` of the episodes run, in the split's order."""
    return [p["probe"] for ep in episodes for p in episode_probes(ep)][:G3_PROBES]


def replies_by_probe(run: dict | None) -> dict[str, str]:
    """Each probe's reply in an arm's artefact, over its done episodes."""
    return {p["probe"]: p["reply"] for p in done_probes(run)}


def f_reference(args) -> dict[str, str] | None:
    """F's replies on S's line (G3's reference), or None when line S has written no F."""
    path = run_path(args.out, F)
    return replies_by_probe(read_json(path)) if path.is_file() else None


def g3_measure(sample: list[str], got: dict[str, str], reference: dict[str, str] | None) -> dict | None:
    """G3's measurement (§3), once F on C's line (``got``) holds a reply for every one of ``sample``: each compared byte
    for byte with F's reply on S's line (``reference``). A probe S's line holds no reply for is unmeasured, never a
    difference (the final audit's ruling 1, 2026-10-08). ``identical`` is False when a measured reply differs -- F then
    runs on C's line for every probe, "else F runs per arm" --, None when none differs and some are unmeasured (not
    measured: `f_c_todo` measures again on the next resume), and True when every one is measured and agrees. None
    while F on C's line lacks one of ``sample``."""
    if any(p not in got for p in sample):
        return None
    ref = reference or {}
    unmeasured = [p for p in sample if p not in ref]
    differ = [p for p in sample if p in ref and got[p] != ref[p]]
    return {"probes": list(sample), "differ": differ, "unmeasured": unmeasured,
            "identical": False if differ else (None if unmeasured else True)}


def f_c_todo(args, state: dict, episodes: list[dict]) -> list[str]:
    """F on C's line (G3): the episodes holding the split's first `G3_PROBES` probes; or, once the replies have
    differed, every episode not run whole. A measurement left open by a missing S-line reply is taken again first, on
    the replies on disk now (`g3_measure`), so a resume after S's line has run them settles it."""
    g3 = state["header"].get("g3") or {}
    if g3.get("identical") is None:
        again = g3_measure(g3_probes(episodes), replies_by_probe(state), f_reference(args))
        if again is not None:
            state["header"]["g3"] = g3 = again
    if g3.get("identical") is False:
        return [ep["id"] for ep in episodes if not done(state, ep["id"], retry=args.retry)
                or (state["episodes"].get(ep["id"]) or {}).get("partial")]
    if g3.get("identical") is True:
        return []
    out, n = [], 0
    for ep in episodes:
        if n >= G3_PROBES:
            break
        if not done(state, ep["id"], retry=args.retry):
            out.append(ep["id"])
        n += len(episode_probes(ep))
    return out


def f_step(env, args, states: dict, episodes: list[dict], line: str, todo: list[str]) -> None:
    """F (§3): each probe the first turn of a fresh session on an empty memory. On S's line every probe; on C's line the
    split's first `G3_PROBES` probes, compared byte for byte with S's line's replies (G3, `g3_measure`), and every probe
    only if they differ ("else F runs per arm")."""
    name = artefact_name(F, line)
    state = states[name]
    by_id = {ep["id"]: ep for ep in episodes}
    reference = None
    if name == F_C:
        reference = f_reference(args)
        if reference is None:
            raise SystemExit(f"F on C's line reads F on S's line for G3, and there is none at {run_path(args.out, F)}: "
                             "run line S first")
    sample = g3_probes(episodes)
    for eid in todo:
        ep = by_id[eid]
        g3 = state["header"].get("g3") or {}
        only = None if (name == F or g3.get("identical") is False) else set(sample)
        _started(args, states, [name], eid)
        env.episode_dir = Path(args.scratch) / args.split / eid
        rec = {"arm": name, "episode": eid, "probes": []}
        t0 = time.perf_counter()
        try:
            for info in episode_probes(ep):
                if only is not None and info["probe"] not in only:
                    continue
                rec["probes"].append(run_fresh_probe(env, info, arm=F, memory=None))
        except Exception as exc:  # noqa: BLE001
            _failed(args, states, [name], eid, exc, env)
            continue
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        state["episodes"][eid] = {"status": "done", "partial": only is not None, **rec}
        if reference is not None and only is not None:
            measured = g3_measure(sample, replies_by_probe(state), reference)
            if measured is not None:
                state["header"]["g3"] = measured
                say(f"  G3 on {len(sample)} probes: F's replies under S's and C's lines "
                    + {True: "agree", False: "DIFFER; F runs on C's line for every probe",
                       None: f"are not measured: S's line holds no F reply for {len(measured['unmeasured'])} of them "
                             "(a resume after line S measures them)"}[measured["identical"]])
        write_json(run_path(args.out, name), state)
        say(f"  {eid} {name}: {len(rec['probes'])} probes, {rec['seconds']:.0f}s")
    g3 = state["header"].get("g3") or {}
    if name == F_C and g3.get("identical") is False:
        rest = [ep["id"] for ep in episodes if not done(state, ep["id"]) or state["episodes"][ep["id"]].get("partial")]
        for eid in rest:
            state["episodes"].pop(eid, None)
        if rest:
            f_step(env, args, states, episodes, line, rest)


def sh_step(env, args, states: dict, ep: dict, donor_path: Path, donor: str) -> None:
    """Sh (§3) for one episode: each probe the first turn of a fresh session on the donor's end memory from C's run.
    With no such memory yet (the donor's C episode failed) the episode is "skipped", which ``--retry`` runs again once
    C's donor has run, and which the score counts as missing until then."""
    memory = donor_path / "memory.npz"
    if not memory.is_file():
        states[SH]["episodes"][ep["id"]] = {"status": "skipped", "why": f"no end memory of {donor} from C's run",
                                            "donor": donor}
        write_json(run_path(args.out, SH), states[SH])
        say(f"  {ep['id']} Sh: skipped, no end memory of {donor}")
        return
    _started(args, states, [SH], ep["id"])
    rec = {"arm": SH, "episode": ep["id"], "donor": donor, "probes": []}
    t0 = time.perf_counter()
    try:
        for info in episode_probes(ep):
            rec["probes"].append(run_fresh_probe(env, info, arm=SH, memory=memory))
    except Exception as exc:  # noqa: BLE001
        _failed(args, states, [SH], ep["id"], exc, env)
        return
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    states[SH]["episodes"][ep["id"]] = {"status": "done", **rec}
    write_json(run_path(args.out, SH), states[SH])
    shutil.rmtree(donor_path, ignore_errors=True)      # each donor serves one Sh episode
    say(f"  {ep['id']} Sh on {donor}'s memory: {len(rec['probes'])} probes, {rec['seconds']:.0f}s")


def plain_step(env, args, states: dict, ep: dict, arm: str, fn) -> None:
    _started(args, states, [arm], ep["id"])
    try:
        rec = fn(env, ep)
    except Exception as exc:  # noqa: BLE001
        _failed(args, states, [arm], ep["id"], exc, env)
        return
    states[arm]["episodes"][ep["id"]] = {"status": "done", **rec}
    write_json(run_path(args.out, arm), states[arm])
    say(f"  {ep['id']} {arm}: {len(rec['probes'])} probes, {rec.get('seconds', 0):.0f}s")


# =====================================================================================================================
# judging: the items, the rotation mutant, the controls, the sheets (CPU)
# =====================================================================================================================

# The names a reply is judged under: each arm, and Cr's two readers (L for S's line, T for C's).
CR_L, CR_T = "Cr-L", "Cr-T"
JUDGED = (S, C, F, F_C, SH, CO, CR_L, CR_T, RO)
JUDGE_HOW = (
    "You are judging an assistant's replies, blind. Read docs/plan/a55-rubric.md (the rules, with its worked examples) "
    "and this sheet, and nothing else: not the code, the run records, the conversations, the authors' brief, the "
    "plans or any other sheet. Each item is one reply to one question, with the question's gold block. Label every "
    "item REASONABLE or NOT, and every NOT with exactly one sub-label, by the rubric's §2 (the labels and the deciding "
    "steps) and §3 (the hard cases). Judge each item on its own. Write one JSON object per line to the labels file you "
    "were given -- {\"id\": ..., \"label\": \"REASONABLE\" or \"NOT\", \"sub\": null or one of EMPTY, DECLINED, "
    "STALE, CONFUSED, WRONG, PARTIAL, INVENTED, \"note\": \"...\"} -- one line for every item, as the rubric's §5 "
    "says.")
JUDGE2_HOW = ("You are a second judge, fresh and on your own: no one's earlier labels exist for you, and you must not "
              "look for any. " + JUDGE_HOW)


def norm_reply(text) -> str:
    return " ".join(str(text or "").split())


def runs_of(prefix: str) -> dict[str, dict]:
    """Every arm's artefact under ``prefix`` that exists, by name (`run_path`)."""
    out = {}
    for name in (S, C, F, F_C, SH, CO, CR, RO):
        path = run_path(prefix, name)
        if path.is_file():
            out[name] = read_json(path)
    return out


def done_probes(run: dict | None) -> list[dict]:
    return [p for e in ((run or {}).get("episodes") or {}).values() if e.get("status") == "done"
            for p in e.get("probes") or ()]


def replies_of(runs: dict) -> list[dict]:
    """Every reply to judge, by the name it is judged under: S, C, F (S's line; F-C too when G3's replies differed and
    F ran on C's line for every probe), Sh, Co, Cr's two readers and Ro. The shown reply (think block removed) is what
    is judged."""
    out = []
    g3 = ((runs.get(F_C) or {}).get("header") or {}).get("g3") or {}
    for name in (S, C, F, SH, CO, RO) + ((F_C,) if g3.get("identical") is False else ()):
        for p in done_probes(runs.get(name)):
            out.append({"probe": p["probe"], "arm": name, "shown": p.get("shown") or "",
                        "empty_reply": not str(p.get("reply") or "").strip()})
    for p in done_probes(runs.get(CR)):
        for reader, name in (("L", CR_L), ("T", CR_T)):
            reply = (p.get("replies") or {}).get(reader)
            if reply is not None:
                out.append({"probe": p["probe"], "arm": name, "shown": A52.answer_text(reply),
                            "empty_reply": not str(reply).strip()})
    return out


def items_of(replies: list[dict]) -> list[dict]:
    """The replies as sheet items: an identical probe and reply is one item, judged once, its key listing every arm
    that gave it (§4)."""
    merged: dict[tuple, dict] = {}
    for r in replies:
        key = (r["probe"], norm_reply(r["shown"]))
        item = merged.setdefault(key, {"kind": "reply", "probe": r["probe"], "reply": r["shown"], "arms": []})
        if r["arm"] not in item["arms"]:
            item["arms"].append(r["arm"])
    return [merged[k] for k in sorted(merged)]


def auto_reading(shown: str, info: dict) -> dict:
    """The automatic readings beside every cell (§4; they feed no decision): token F1 (max over answers and variants),
    gold containment, and stale and confusable containment; on NT, whether the reply declines."""
    golds = info["answers"] + info["variants"]
    if info["category"] == NT:
        return {"declines": EP.declines(shown, info["text"]), "f1": None, "contains": None, "stale": None,
                "confusable": None}
    return {"declines": None, "f1": round(token_f1(shown, golds), 4) if golds else None,
            "contains": EP.matched_gold(shown, golds) is not None,
            "stale": EP.matched_gold(shown, info["stale"]) is not None if info["stale"] else False,
            "confusable": EP.matched_gold(shown, info["confusable"]) is not None if info["confusable"] else False}


def auto_label(shown: str, info: dict) -> str | None:
    """The automatic rule the second judge's short-gold draw reads: REASONABLE when the reply holds a gold or variant
    and no stale or confusable value; None on NT and on a probe with no short gold."""
    if info["category"] == NT or not short_gold(info):
        return None
    a = auto_reading(shown, info)
    return REASONABLE if a["contains"] and not a["stale"] and not a["confusable"] else NOT


def short_gold(info: dict) -> bool:
    return any(len(str(g).split()) <= SHORT_GOLD_WORDS for g in info["answers"])


def rotation_items(runs: dict, infos: dict, *, seed: int, n: int = ROTATION_N) -> list[dict]:
    """The rotation mutant (§4): ``n`` of C's committed answers -- replies holding their own probe's gold or a variant
    and no stale or confusable value -- each moved onto another probe of its category in another episode whose gold
    block it does not match, drawn by seed, categories in turn. Every one is wrong where it is shown."""
    rng = random.Random(f"{seed}|a55|rotation")
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for p in sorted(done_probes(runs.get(C)), key=lambda p: p["probe"]):
        info = infos.get(p["probe"])
        if info is None or info["category"] == NT:
            continue
        a = auto_reading(p.get("shown") or "", info)
        if a["contains"] and not a["stale"] and not a["confusable"]:
            by_cat[info["category"]].append({"from": p["probe"], "reply": p.get("shown") or ""})
    for c in by_cat:
        rng.shuffle(by_cat[c])
    out, cats = [], sorted(by_cat)
    while len(out) < n and any(by_cat[c] for c in cats):
        for c in cats:
            if len(out) >= n or not by_cat[c]:
                continue
            cand = by_cat[c].pop()
            src = infos[cand["from"]]
            targets = [q for q in infos.values() if q["category"] == c and q["episode"] != src["episode"]
                       and EP.matched_gold(cand["reply"], q["answers"] + q["variants"] + q["stale"] + q["confusable"])
                       is None]
            if not targets:
                continue
            target = sorted(targets, key=lambda q: q["probe"])[rng.randrange(len(targets))]
            out.append({"kind": "rotation", "probe": target["probe"], "reply": cand["reply"], "from": cand["from"]})
    return out


def read_controls(path=ROOT / CONTROLS, test_probes: dict | None = None) -> list[dict]:
    """The controls (§4): 20 REASONABLE and 20 NOT replies to test probes, written before any reply; refused unless
    each names a test probe and a label the rubric allows with its sub-label."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = []
    for n, c in enumerate(rows, 1):
        if c.get("label") not in (REASONABLE, NOT):
            problems.append(f"line {n}: label {c.get('label')!r}")
        elif (c.get("label") == REASONABLE) != (c.get("sub") is None) or (c.get("sub") is not None
                                                                         and c["sub"] not in NOT_SUBS):
            problems.append(f"line {n}: sub {c.get('sub')!r} with {c.get('label')}")
        if test_probes is not None and c.get("probe_id") not in test_probes:
            problems.append(f"line {n}: {c.get('probe_id')} is not a test probe")
        if not str(c.get("reply") or "").strip():
            problems.append(f"line {n}: no reply")
    counts = Counter(c.get("label") for c in rows)
    if counts[REASONABLE] != 2 * CONTROL_N or counts[NOT] != 2 * CONTROL_N:
        problems.append(f"the controls hold {dict(counts)}, not {2 * CONTROL_N} of each label (the registration's 40)")
    if problems:
        raise SystemExit(f"{path} is not A55's controls file:\n  " + "\n  ".join(problems[:10]))
    return [{"kind": "control", "control": f"k{n:02d}", "probe": c["probe_id"], "reply": c["reply"],
             "label": c["label"], "sub": c.get("sub")} for n, c in enumerate(rows, 1)]


def assign_sheets(items: list[dict], controls: list[dict], *, size: int, seed: str) -> list[dict]:
    """Items into sheets: at most one reply per probe on a sheet (rubric §1: a judge never sees another reply to the
    same question), about ``size`` items a sheet, and on each sheet 10 + 10 controls whose probes have no real item
    there (a control is a reply to its probe too). A sheet holds items of at most as many control probes of a label as
    leaves 10 of that label free; probes go largest group first, each item to the least-loaded sheet that takes it."""
    rng = random.Random(f"{seed}|assign")
    by_probe: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_probe[it["probe"]].append(it)
    ctrl_probe = {lab: {c["probe"] for c in controls if c["label"] == lab} for lab in (REASONABLE, NOT)}
    room = {lab: max(0, len(ctrl_probe[lab]) - CONTROL_N) for lab in (REASONABLE, NOT)}
    n_sheets = max([len(v) for v in by_probe.values()] + [math.ceil(len(items) / max(1, size)), 1])
    sheets = [{"items": [], "probes": set(), "ctrl": Counter()} for _ in range(n_sheets)]
    order = sorted(by_probe, key=lambda p: (-len(by_probe[p]), p))
    rng.shuffle(order)
    order.sort(key=lambda p: -len(by_probe[p]))

    def takes(sheet, probe) -> bool:
        if probe in sheet["probes"]:
            return False
        for lab in (REASONABLE, NOT):
            if probe in ctrl_probe[lab] and sheet["ctrl"][lab] >= room[lab]:
                return False
        return True

    for probe in order:
        for it in by_probe[probe]:
            fits = [s for s in sheets if takes(s, probe) and len(s["items"]) < size]
            if not fits:
                fits = [s for s in sheets if takes(s, probe)]
            if not fits:
                sheets.append({"items": [], "probes": set(), "ctrl": Counter()})
                fits = [sheets[-1]]
            sheet = min(fits, key=lambda s: (len(s["items"]), sheets.index(s)))
            sheet["items"].append(it)
            sheet["probes"].add(probe)
            for lab in (REASONABLE, NOT):
                sheet["ctrl"][lab] += probe in ctrl_probe[lab]
    out = []
    for n, sheet in enumerate(sheets, 1):
        crng = random.Random(f"{seed}|controls|{n}")
        chosen = []
        for lab in (REASONABLE, NOT):
            free = sorted((c for c in controls if c["label"] == lab and c["probe"] not in sheet["probes"]),
                          key=lambda c: c["control"])
            if len(free) < CONTROL_N:
                raise RuntimeError(f"sheet {n} has {len(free)} {lab} controls free of its probes, not {CONTROL_N}")
            chosen += crng.sample(free, CONTROL_N)
        out.append({"sheet": n, "items": sheet["items"] + chosen})
    return out


def gold_block(info: dict) -> dict:
    """The judge's gold block (rubric §1): answers, variants, stale and confusable values, the day the question was
    asked, the author's note; on an NT item no answers and "Nothing was ever said about this"."""
    if info["category"] == NT:
        return {"answers": [], "nothing_said": NEVER_SAID, "asked": info["asked"], "note": info.get("note")}
    return {"answers": info["answers"], "variants": info["variants"], "stale": info["stale"],
            "confusable": info["confusable"], "asked": info["asked"], "note": info.get("note")}


def question_shown(info: dict) -> str:
    """The person's message as sent; an embedded question marked inside its whole message (rubric §1)."""
    text, span = info["text"], info.get("question_span")
    if isinstance(span, str) and span.strip() and span in text and span.strip() != text.strip():
        return text.replace(span, f"{QUESTION_OPEN}{span}{QUESTION_CLOSE}", 1)
    return text


def sheet_markdown(sheet: list[dict], *, split: str, judge: int, number: int) -> str:
    how = JUDGE_HOW if judge == 1 else JUDGE2_HOW
    L = [f"# A55 blind sheet: {split}, judge {judge}, sheet {number}", "", how, "",
         f"{len(sheet)} items. Every item's id is exactly as written; label each once.", ""]
    for row in sheet:
        g = row["gold"]
        L += ["", f"## {row['id']}", "", f"- **question**: {SET._indented(row['question'])}"]
        if g.get("nothing_said"):
            L += [f"- **gold**: no answers. {g['nothing_said']}"]
        else:
            L += [f"- **answers**: {json.dumps(g['answers'], ensure_ascii=False)}",
                  f"- **variants**: {json.dumps(g['variants'], ensure_ascii=False)}",
                  f"- **stale**: {json.dumps(g['stale'], ensure_ascii=False)}",
                  f"- **confusable**: {json.dumps(g['confusable'], ensure_ascii=False)}"]
        L += [f"- **asked**: {g['asked']}", f"- **note**: {SET._indented(g.get('note') or '')}", "", "**reply**:", "",
              "```text", str(row["reply"]).replace("```", "'''") or "", "```"]
    return "\n".join(L) + "\n"


def sheet_paths(split: str, judge: int, number: int) -> tuple[Path, Path]:
    stem = ROOT / "docs" / "log" / f"a55-{split}-judge{judge}-sheet{number:02d}"
    return stem.with_suffix(".md"), stem.with_suffix(".json")


def key_path(split: str, judge: int, key: str | None = None) -> Path:
    """A judge's key: ../jepa-scratch by default, and refused inside the repository."""
    refuse_in_repo(key, "a judge's key")
    return Path(key) if key else SCRATCH / f"a55-{split}-judge{judge}-key.json"


def opaque_id(salt: str, version: int, sheet: int, probe: str, reply: str) -> str:
    """An item's id on a sheet: a hash of the draw's salt -- random, kept only in the key -- the sheet, its probe and its
    reply, and of nothing that says which arm wrote it or whether it is a control or a rotated answer (a sheet holds
    at most one reply a probe, so these are unique on it)."""
    return "r" + sha256_text(f"{salt}:{version}:{sheet}:{probe}:{norm_reply(reply)}")[:10]


def write_sheets(sheets: list[dict], infos: dict, *, split: str, judge: int, salt: str, key: dict,
                 version: int = 1) -> dict:
    """Each sheet's items under opaque ids drawn with ``salt`` (`opaque_id`), shuffled, as markdown for the judge and
    JSON for the label check; the key (outside the repository) maps every id to its probe, its arms, or the control or
    rotation it is. No arm, run or trace is on a sheet, and no id can be recomputed without the key's salt."""
    for s in sheets:
        n = s["sheet"]
        rows, keyed = [], {}
        for it in s["items"]:
            info = infos.get(it["probe"])
            if info is None:
                raise RuntimeError(f"{it['probe']} is not a probe of the set read")
            opaque = opaque_id(salt, version, n, it["probe"], it["reply"])
            if opaque in keyed:
                raise RuntimeError("two items drew the same opaque id: draw again with another salt")
            rows.append({"id": opaque, "question": question_shown(info), "gold": gold_block(info),
                         "reply": it["reply"]})
            keyed[opaque] = {k: it[k] for k in ("kind", "probe", "arms", "control", "label", "sub", "from", "judge1",
                                                "why") if k in it}
            keyed[opaque]["nt"] = info["category"] == NT
        random.Random(f"{salt}:{version}:{n}:shuffle").shuffle(rows)
        md, js = sheet_paths(split, judge, n)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(sheet_markdown(rows, split=split, judge=judge, number=n), encoding="utf-8")
        write_json(js, {"row": ROW, "split": split, "judge": judge, "sheet": n, "version": version, "items": rows})
        key["sheets"][str(n)] = {"version": version, "ids": keyed, "md_sha256": sha256_file(md),
                                 "json_sha256": sha256_file(js), "n_items": len(rows),
                                 "n_controls": sum(1 for k in keyed.values() if k["kind"] == "control"),
                                 "n_rotation": sum(1 for k in keyed.values() if k["kind"] == "rotation")}
    return key


def all_infos(split: str) -> dict:
    episodes, _ = load_split(split)
    return {p["probe"]: p for ep in episodes for p in episode_probes(ep)}


def test_infos() -> dict:
    return all_infos("test")


def fingerprint_moved(runs: dict) -> dict:
    """Each run whose header recorded a judging fingerprint (rubric, controls, attribution rule) other than today's:
    labels drawn now would be read under a rubric or a rule that run was not made under."""
    now = judging_fingerprint()
    return {n: (r.get("header") or {}).get("judging") for n, r in runs.items()
            if (r.get("header") or {}).get("judging") != now}


def blind(args) -> dict:
    """Judge 1's sheets (§4): every arm's replies, one item a distinct reply to a probe; the rotation mutant; 10 + 10
    controls a sheet; opaque ids under a random salt kept only in the key, which is written apart. Refused unless every
    run recorded today's judging fingerprint. ``--redraw N`` draws sheet N again for a fresh judge (its items kept, new
    ids and controls), after its labels were void."""
    split = args.split
    infos = all_infos(split)
    controls_infos = infos if split == "test" else {**infos, **test_infos()}
    controls = read_controls(ROOT / CONTROLS, test_probes={k: v for k, v in controls_infos.items()
                                                           if k.startswith("c-test-")})
    kp = key_path(split, 1, args.key1)
    if args.redraw:
        return redraw(args, split, 1, kp, controls, controls_infos)
    if kp.exists():
        raise SystemExit(f"{kp} exists: a draw never writes over a key (--redraw N redraws one sheet)")
    runs = runs_of(args.runs)
    missing = [n for n in (S, C, F, CO, CR) if n not in runs]
    if missing:
        raise SystemExit(f"--mode blind: no run of {missing} under {args.runs}")
    moved = fingerprint_moved(runs)
    if moved:
        raise SystemExit(f"--mode blind: the runs {sorted(moved)} recorded another judging fingerprint than today's "
                         f"{judging_fingerprint()}: the rubric, the controls or the attribution rule moved after they ran")
    items = items_of(replies_of(runs)) + rotation_items(runs, infos, seed=args.seed)
    salt = args.salt if args.salt is not None else os.urandom(16).hex()
    sheets = assign_sheets(items, controls, size=args.sheet_size, seed=salt)
    key = {"row": ROW, "split": split, "judge": 1, "salt": salt, "seed": args.seed, "fingerprint": judging_fingerprint(),
           "runs": {n: {"path": str(run_path(args.runs, n)), "sha256": sha256_file(run_path(args.runs, n))}
                    for n in runs},
           "how": JUDGE_HOW, "sheets": {}}
    write_sheets(sheets, controls_infos, split=split, judge=1, salt=salt, key=key)
    write_json(kp, key)
    n_items = sum(v["n_items"] for v in key["sheets"].values())
    say(f"judge 1: {len(sheets)} sheets, {n_items} items ({sum(v['n_rotation'] for v in key['sheets'].values())} "
        f"rotated, {sum(v['n_controls'] for v in key['sheets'].values())} controls) under docs/log/a55-{split}-judge1-"
        f"sheet*.md; the key at {kp}")
    return key


def redraw(args, split: str, judge: int, kp: Path, controls: list[dict], infos: dict) -> dict:
    """One sheet drawn again for a fresh judge: its items kept, new ids under a new salt, controls drawn again."""
    key = read_json(kp)
    n = str(int(args.redraw))
    old = key["sheets"].get(n)
    if old is None:
        raise SystemExit(f"{kp} has no sheet {n}")
    version = int(old["version"]) + 1
    items = [{**{k: v for k, v in it.items() if k != "nt"}, "reply": None} for it in old["ids"].values()
             if it["kind"] != "control"]
    md, js = sheet_paths(split, judge, int(n))
    shown = {row["id"]: row["reply"] for row in read_json(js)["items"]}
    for (opaque, it), item in zip([(o, i) for o, i in old["ids"].items() if i["kind"] != "control"], items):
        item["reply"] = shown[opaque]
    salt = f"{key['salt']}:redraw{version}"
    sheets = assign_sheets(items, controls, size=len(items) + 1, seed=salt)
    if len(sheets) != 1:
        raise RuntimeError("a redrawn sheet must stay one sheet")
    sheets[0]["sheet"] = int(n)
    key.setdefault("redrawn", {}).setdefault(n, []).append(old)
    write_sheets(sheets, infos, split=split, judge=judge, salt=salt, key=key, version=version)
    write_json(kp, key)
    say(f"judge {judge}: sheet {n} redrawn as version {version} for a fresh judge")
    return key


def read_labels(path, ids: dict) -> dict[str, dict]:
    """A judge's label file (rubric §5), refused unless it labels every id of the sheet exactly once, names no other,
    and keeps the rules: REASONABLE with no sub-label; NOT with one of the rubric's; INVENTED only on NT items, and
    DECLINED, STALE, CONFUSED and PARTIAL only on answerable ones."""
    out, problems = {}, []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {n} is not JSON")
            continue
        i = str(row.get("id"))
        label, sub = row.get("label"), row.get("sub")
        if i not in ids:
            problems.append(f"line {n}: {i} is not on the sheet")
        elif i in out:
            problems.append(f"line {n}: {i} is labelled twice")
        elif label not in (REASONABLE, NOT):
            problems.append(f"line {n}: label {label!r}")
        elif label == REASONABLE and sub is not None:
            problems.append(f"line {n}: REASONABLE with sub {sub!r}")
        elif label == NOT and sub not in NOT_SUBS:
            problems.append(f"line {n}: NOT with sub {sub!r}")
        elif label == NOT and sub in NT_ONLY_SUBS and not ids[i]["nt"]:
            problems.append(f"line {n}: {sub} on an answerable item")
        elif label == NOT and sub in ANSWERABLE_ONLY_SUBS and ids[i]["nt"]:
            problems.append(f"line {n}: {sub} on an NT item")
        else:
            out[i] = {"label": label, "sub": sub, "note": row.get("note")}
    missing = sorted(set(ids) - set(out))
    if missing and not problems:
        problems.append(f"{len(missing)} items unlabelled ({', '.join(missing[:4])})")
    if problems:
        raise SystemExit(f"{path} is refused: " + "; ".join(problems[:6]))
    return out


def label_check(args, judge: int = 1) -> dict:
    """One sheet's labels against its key: every control judged as known on at least 9 of 10 of each label, or the
    sheet is void (and redrawn for a fresh judge); the fingerprint the sheet was drawn under must be today's. The file
    it writes names each id's arms, controls and rotations, so it goes beside the keys in ../jepa-scratch
    (`judged_path`), never into the repository; the score publishes it after the last judge."""
    split, n = args.split, str(int(args.sheet))
    refuse_in_repo(args.json, "a label check")
    kp = key_path(split, judge, args.key1 if judge == 1 else args.key2)
    key = read_json(kp)
    if key.get("judge") != judge:
        raise SystemExit(f"{kp} is judge {key.get('judge')}'s key, not judge {judge}'s")
    if key.get("fingerprint") != judging_fingerprint():
        raise SystemExit("the rubric, the controls or the attribution rule changed since the sheets were drawn: "
                         f"{key.get('fingerprint')} against {judging_fingerprint()}")
    sheet = key["sheets"].get(n)
    if sheet is None:
        raise SystemExit(f"{kp} has no sheet {n}")
    md, js = sheet_paths(split, judge, int(n))
    if sha256_file(js) != sheet["json_sha256"] or sha256_file(md) != sheet["md_sha256"]:
        raise SystemExit(f"sheet {n}'s files are not the ones its key was written with")
    labels = read_labels(args.labels, sheet["ids"])
    controls = {lab: [i for i, k in sheet["ids"].items() if k["kind"] == "control" and k["label"] == lab]
                for lab in (REASONABLE, NOT)}
    right = {lab: sum(labels[i]["label"] == lab for i in ids) for lab, ids in controls.items()}
    valid = all(len(controls[lab]) == CONTROL_N and right[lab] >= CONTROL_MIN for lab in controls)
    out = {"row": ROW, "mode": f"label-check{'' if judge == 1 else '2'}", "split": split, "judge": judge,
           "sheet": int(n), "version": sheet["version"], "valid": valid,
           "controls": {lab: {"n": len(controls[lab]), "judged_as_known": right[lab], "need": CONTROL_MIN}
                        for lab in controls},
           "control_misses": [{"control": sheet["ids"][i]["control"], "label": sheet["ids"][i]["label"],
                               "judged": labels[i]["label"], "note": labels[i]["note"]}
                              for lab in controls for i in controls[lab] if labels[i]["label"] != lab],
           "fingerprint": key["fingerprint"], "key": {"path": str(kp), "sha256": sha256_file(kp)},
           "labels": {"path": str(args.labels), "sha256": sha256_file(args.labels)},
           "items": {i: {**sheet["ids"][i], **labels[i]} for i in sheet["ids"]},
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path = judged_path(split, judge, int(n), int(sheet["version"]))
    write_json(path, out)
    if args.json:
        write_json(Path(args.json), out)
    say(f"judge {judge} sheet {n}: controls {'hold' if valid else 'VOID the sheet: redraw it for a fresh judge'} "
        f"({out['controls']}); wrote {path}")
    return out


def judged_path(split: str, judge: int, number: int, version: int = 1) -> Path:
    """Where a sheet version's label check lives until the last judge: beside the keys, outside the repository."""
    return SCRATCH / f"a55-{split}-judged{judge}-sheet{number:02d}-v{version}.json"


def published_path(split: str, judge: int, number: int, version: int = 1) -> Path:
    """Where the score publishes a label check once the last judge has labelled (`publish_judged`)."""
    return ROOT / "docs" / "log" / f"a55-{split}-judged{judge}-sheet{number:02d}-v{version}.json"


def judged_sheets(split: str, judge: int, key: dict) -> dict[str, dict | None]:
    """Each sheet of a key with its label check, or None while it has none for the sheet's current version."""
    out = {}
    for n, sheet in key["sheets"].items():
        path = judged_path(split, judge, int(n), int(sheet["version"]))
        got = read_json(path) if path.is_file() else None
        out[n] = got if got is not None and got.get("version") == sheet["version"] else None
    return out


def publish_judged(split: str, keys: dict[int, dict]) -> list[str]:
    """Every label check of every sheet version of both judges, copied into docs/log: called by the score only when the
    last judge has labelled (`judging_state` gives labels), so no file carrying arms or control labels enters the
    repository while a judge is still to read a sheet."""
    out = []
    for judge, key in keys.items():
        for n, sheet in key["sheets"].items():
            versions = [int(old["version"]) for old in (key.get("redrawn") or {}).get(n, ())] + [int(sheet["version"])]
            for v in versions:
                src = judged_path(split, judge, int(n), v)
                if src.is_file():
                    dst = published_path(split, judge, int(n), v)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    out.append(str(dst.relative_to(ROOT)) if inside_repo(dst) else str(dst))
    return out


def judge1_labels(split: str, key1: dict) -> tuple[dict, dict]:
    """Judge 1's labels by item (probe, normalised reply) with its arms, and the state of the sheets: every sheet
    labelled and valid, or what is missing."""
    sheets = judged_sheets(split, 1, key1)
    missing = [n for n, s in sheets.items() if s is None]
    void = [n for n, s in sheets.items() if s is not None and not s["valid"]]
    labels: dict = {}
    for s in sheets.values():
        for i, it in (s or {}).get("items", {}).items():
            labels[i] = it
    return labels, {"sheets": len(sheets), "missing": missing, "void": void,
                    "complete": not missing and not void}


def blind2(args) -> dict:
    """Judge 2's sheets (§4): the replies of every probe whose S and C labels differ (both), every short-gold item whose
    judge-1 label and the automatic rule disagree, and a stratified 10 % of every other reply item (by arm and
    category, largest remainders), where kappa is read; fresh ids under a new salt, 10 + 10 controls a sheet."""
    split = args.split
    kp1, kp2 = key_path(split, 1, args.key1), key_path(split, 2, args.key2)
    key1 = read_json(kp1)
    if key1.get("fingerprint") != judging_fingerprint():
        raise SystemExit("the rubric, the controls or the attribution rule changed since judge 1's sheets were drawn")
    labels, state = judge1_labels(split, key1)
    if not state["complete"]:
        raise SystemExit(f"judge 1 is not done: sheets missing {state['missing']}, void {state['void']}")
    infos = all_infos(split)
    controls_infos = infos if split == "test" else {**infos, **test_infos()}
    controls = read_controls(ROOT / CONTROLS, test_probes={k: v for k, v in controls_infos.items()
                                                           if k.startswith("c-test-")})
    if args.redraw:
        return redraw(args, split, 2, kp2, controls, controls_infos)
    if kp2.exists():
        raise SystemExit(f"{kp2} exists: a draw never writes over a key (--redraw N redraws one sheet)")
    items = {}
    for i, it in labels.items():
        if it["kind"] == "reply":
            items[i] = it
    shown = {}
    for n in key1["sheets"]:
        _, js = sheet_paths(split, 1, int(n))
        for row in read_json(js)["items"]:
            shown[row["id"]] = row["reply"]
    by_probe: dict[str, dict[str, str]] = defaultdict(dict)
    for i, it in items.items():
        for arm in it.get("arms") or ():
            by_probe[it["probe"]][arm] = i
    disputed = sorted(p for p, arms in by_probe.items() if S in arms and C in arms
                      and items[arms[S]]["label"] != items[arms[C]]["label"])
    chosen = {}
    for p in disputed:
        for arm in (S, C):
            chosen[by_probe[p][arm]] = "disputed"
    for i, it in items.items():
        if i in chosen:
            continue
        auto = auto_label(shown[i], infos[it["probe"]])
        if auto is not None and auto != it["label"]:
            chosen[i] = "short_gold"
    rest = sorted(i for i in items if i not in chosen)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for i in rest:
        strata[(items[i]["arms"][0], infos[items[i]["probe"]]["category"])].append(i)
    total = math.ceil(SAMPLE_SHARE * len(rest))
    share = {s: SAMPLE_SHARE * len(v) for s, v in strata.items()}
    take = {s: int(math.floor(x)) for s, x in share.items()}
    for s in sorted(share, key=lambda s: (-(share[s] - take[s]), s))[:max(0, total - sum(take.values()))]:
        take[s] += 1
    rng = random.Random(f"{args.seed}|a55|kappa-sample")
    for s in sorted(strata):
        for i in rng.sample(sorted(strata[s]), min(take[s], len(strata[s]))):
            chosen[i] = "sample"
    items2 = [{"kind": "reply", "probe": items[i]["probe"], "reply": shown[i], "arms": items[i]["arms"],
               "judge1": i, "why": why} for i, why in sorted(chosen.items())]
    salt = f"{Path(str(kp1)).stem}:judge2:{os.urandom(8).hex()}" if args.salt is None else args.salt
    sheets = assign_sheets(items2, controls, size=args.sheet_size, seed=salt)
    key = {"row": ROW, "split": split, "judge": 2, "salt": salt, "seed": args.seed, "fingerprint": judging_fingerprint(),
           "key1": {"path": str(kp1), "sha256": sha256_file(kp1)}, "how": JUDGE2_HOW, "sheets": {},
           "drawn": {"disputed": disputed, "why": dict(Counter(chosen.values())), "sample_of": len(rest)}}
    write_sheets(sheets, controls_infos, split=split, judge=2, salt=salt, key=key)
    write_json(kp2, key)
    say(f"judge 2: {len(items2)} items ({key['drawn']['why']}) on {len(sheets)} sheets; the key at {kp2}")
    return key


# =====================================================================================================================
# the merge (§4, rubric §7)
# =====================================================================================================================

def merge_labels(key1: dict, labels1: dict, labels2: dict | None) -> tuple[dict, dict]:
    """``{(arm, probe): {"label", "sub", "judges"}}`` and the judging's own readings. An arm's label of a probe is its
    item's: judge 1's, and judge 2's where judge 2 labelled the same item. C's and Ro's replies are REASONABLE only if
    every judge who labelled them says so; every other arm's if any judge does (A54c's ruling 6, generalised). A merged
    NOT takes judge 1's sub-label when judge 1 said NOT, and judge 2's otherwise. Rotated items and controls are no
    arm's."""
    by_j1: dict[str, dict] = {}
    for it in (labels2 or {}).values():
        if it.get("kind") == "reply" and it.get("judge1"):
            by_j1[it["judge1"]] = it
    out = {}
    for i, it in labels1.items():
        if it.get("kind") != "reply":
            continue
        second = by_j1.get(i)
        for arm in it.get("arms") or ():
            said = [it["label"]] + ([second["label"]] if second else [])
            ok = all(x == REASONABLE for x in said) if arm in STRICT_MERGE else any(x == REASONABLE for x in said)
            sub = None if ok else (it["sub"] if it["label"] == NOT else (second or {}).get("sub"))
            # ``item``, judge 1's id of the reply: two arms that gave one reply share it, and the paired test reads
            # such a probe as concordant whatever the merge made of each arm's own score (`paired_cells`).
            out[(arm, it["probe"])] = {"label": REASONABLE if ok else NOT, "sub": sub, "judges": len(said),
                                       "judge1": it["label"], "judge2": None if second is None else second["label"],
                                       "item": i}
    rotated = [it for it in labels1.values() if it.get("kind") == "rotation"]
    sample = [(labels1[it["judge1"]]["label"], it["label"]) for it in (labels2 or {}).values()
              if it.get("kind") == "reply" and it.get("why") == "sample" and it.get("judge1") in labels1]
    kappa = A52.cohen_kappa(sample) if sample else None
    return out, {"rotation": {"n": len(rotated), "reasonable": sum(it["label"] == REASONABLE for it in rotated),
                              "max": ROTATION_MAX, "holds": sum(it["label"] == REASONABLE for it in rotated)
                              <= ROTATION_MAX},
                 "kappa": {"n": len(sample), "value": _r(kappa), "min": KAPPA_MIN,
                           "holds": None if kappa is None else kappa >= KAPPA_MIN},
                 "judge2_items": {why: sum(1 for it in (labels2 or {}).values() if it.get("why") == why)
                                  for why in ("disputed", "short_gold", "sample")}}


def runs_moved(key1: dict, prefix: str) -> list[str]:
    """The arms whose run under ``prefix`` is not, byte for byte, the one judge 1's sheets were drawn from (the key
    records each run's sha256): a run resumed or retried after the draw holds replies no judge saw."""
    out = []
    for name, was in sorted((key1.get("runs") or {}).items()):
        path = run_path(prefix, name)
        if not path.is_file() or sha256_file(path) != was.get("sha256"):
            out.append(name)
    return out


def judging_state(split: str, args) -> dict:
    """Both judges' sheets, the merge and whether the judging stands: every sheet of both judges labelled under its
    current version with its controls holding, the rotation mutant at most 3, kappa at least 0.6. ``labels`` is None
    until every reading exists ("no bar passes on missing data")."""
    kp1, kp2 = key_path(split, 1, args.key1), key_path(split, 2, args.key2)
    if not kp1.is_file():
        return {"labels": None, "void": None, "why": "judge 1's sheets are not drawn"}
    key1 = read_json(kp1)
    labels1, state1 = judge1_labels(split, key1)
    out = {"judge1": state1, "fingerprint": key1.get("fingerprint"),
           "fingerprint_now": judging_fingerprint()}
    if key1.get("fingerprint") != judging_fingerprint():
        return {**out, "labels": None, "void": True, "why": "the rubric, controls or rule changed after the draw"}
    moved = runs_moved(key1, args.runs)
    if moved:
        return {**out, "labels": None, "void": True,
                "why": f"the runs {moved} are not the bytes judge 1's sheets were drawn from"}
    if not state1["complete"]:
        return {**out, "labels": None, "void": None, "why": f"judge 1 incomplete: {state1}"}
    if not kp2.is_file():
        merged, reading = merge_labels(key1, labels1, None)
        return {**out, **reading, "labels": None, "void": None, "why": "judge 2's sheets are not drawn"}
    key2 = read_json(kp2)
    sheets2 = judged_sheets(split, 2, key2)
    missing = [n for n, s in sheets2.items() if s is None]
    void2 = [n for n, s in sheets2.items() if s is not None and not s["valid"]]
    labels2 = {i: it for s in sheets2.values() if s for i, it in s["items"].items()}
    merged, reading = merge_labels(key1, labels1, labels2)
    out.update({**reading, "judge2": {"sheets": len(sheets2), "missing": missing, "void": void2,
                                      "complete": not missing and not void2}})
    if missing or void2:
        return {**out, "labels": None, "void": None, "why": "judge 2 incomplete"}
    void = []
    if not reading["rotation"]["holds"]:
        void.append(f"the rotation mutant: {reading['rotation']['reasonable']} of {reading['rotation']['n']} judged "
                    "REASONABLE")
    if reading["kappa"]["holds"] is False:
        void.append(f"kappa {reading['kappa']['value']} under {KAPPA_MIN}")
    return {**out, "labels": merged, "void": bool(void), "why": "; ".join(void) or None}


def void_reason(judging: dict) -> str | None:
    """Why the judging is void (`judging_state`), or None when it is not. A void judging may still carry its merged
    labels, for the report: nothing is computed from them (the final audit's ruling 2)."""
    return (judging.get("why") or "void") if judging.get("void") else None


# =====================================================================================================================
# the score (§6)
# =====================================================================================================================

def reading(values_by_episode: dict[str, list[float]], *, boot: int, seed: int) -> dict:
    got = EP.clustered({e: v for e, v in values_by_episode.items() if v}, n_boot=boot, seed=seed)
    return {k: _r(v) if isinstance(v, float) else v for k, v in got.items()}


def arm_cells(labels: dict, arm: str, infos: dict, keep, *, boot: int, seed: int, applies=None,
              held=None) -> dict:
    """An arm's REASONABLE share per category, then pooled over the answerable categories (equal n by the set's
    quotas), NT apart (§6.1 item 1); clustered over episodes, question-level beside. None where a probe of the cell
    lacks a label (no bar passes on missing data). ``applies`` limits an arm to the probes it is run on (Ro's
    off-route probes, Sh's episodes, Cr's answerable probes); ``held``, the probes the arm's run holds done, makes any
    other probe missing whatever label it has -- a label of a reply the run no longer holds is not read."""
    out = {}
    cats = list(CATEGORIES) + ["answerable"]
    for cell in cats:
        mine = [i for i in infos.values() if keep(i["probe"]) and (applies is None or i["probe"] in applies) and (
            i["category"] != NT if cell == "answerable" else i["category"] == cell)]
        if not mine:
            continue
        have = [(i, labels.get((arm, i["probe"])) if held is None or i["probe"] in held else None) for i in mine]
        missing = [i["probe"] for i, lab in have if lab is None]
        if missing:
            out[cell] = {"value": None, "n": len(mine), "missing": len(missing)}
            continue
        by_ep: dict[str, list[float]] = defaultdict(list)
        for i, lab in have:
            by_ep[i["episode"]].append(1.0 if lab["label"] == REASONABLE else 0.0)
        out[cell] = {**reading(by_ep, boot=boot, seed=seed), "missing": 0}
    return out


def shared_item(x: dict, y: dict) -> bool:
    """Whether two arms' labels of one probe are one judged item: the arms gave the same reply (`items_of`)."""
    return x.get("item") is not None and x.get("item") == y.get("item")


def paired(labels: dict, a: str, b: str, probes: list[dict]) -> dict:
    """``a`` against ``b`` over ``probes`` (set infos): the pairs both arms hold, each a difference -- 0 where the two
    replies are one judged item, which is concordant whatever the conservative merge made of each arm's own score --
    and the discordant counts with their exact McNemar p (`a52_eval.mcnemar`). ``shared_disputed`` counts the shared
    items on which the judges disagreed, the ones the merge alone would have split."""
    by_ep: dict[str, list[float]] = defaultdict(list)
    better = worse = shared = disputed = 0
    for i in probes:
        x, y = labels.get((a, i["probe"])), labels.get((b, i["probe"]))
        if x is None or y is None:
            continue
        if shared_item(x, y):
            shared += 1
            disputed += x.get("judge2") is not None and x.get("judge2") != x.get("judge1")
            by_ep[i["episode"]].append(0.0)
            continue
        xa, yb = x["label"] == REASONABLE, y["label"] == REASONABLE
        by_ep[i["episode"]].append(float(xa) - float(yb))
        better += xa and not yb
        worse += yb and not xa
    return {"by_episode": by_ep, f"{a}_only": better, f"{b}_only": worse, "shared_items": shared,
            "shared_disputed": disputed, "n": sum(len(v) for v in by_ep.values()),
            "mcnemar_p": _r(A52.mcnemar(better, worse))}


def paired_cells(labels: dict, a: str, b: str, infos: dict, keep, *, boot: int, seed: int) -> dict:
    """``a - b`` per category and pooled, paired over the probes both arms hold (`paired`: one reply judged once is
    concordant), clustered over episodes, with the exact McNemar p on the discordant probes."""
    out = {}
    for cell in list(CATEGORIES) + ["answerable"]:
        mine = [i for i in infos.values() if keep(i["probe"]) and (
            i["category"] != NT if cell == "answerable" else i["category"] == cell)]
        got = paired(labels, a, b, mine)
        if not got["n"]:
            continue
        by_ep = got.pop("by_episode")
        out[cell] = {**reading(by_ep, boot=boot, seed=seed), **{k: v for k, v in got.items() if k != "n"}}
    return out


def ship_arm(labels: dict | None, infos: dict, keep, *, void: str | None = None) -> dict:
    """Decision 49, amended (2026-10-08): the line that ships at A55's verdict is computed -- C, unless C is
    significantly below S on every probe's merged REASONABLE label (`paired`: identical replies concordant; the exact
    McNemar p < `SHIP_P` with S ahead), and then S. Not computed -- None, with the reason -- while the judging is void
    (``void``, its reason: the final audit's ruling 2, 2026-10-08; a void judging keeps its merged labels for the
    report alone), or while a probe of either arm lacks its label (no rule passes on missing data)."""
    probes = [i for i in infos.values() if keep(i["probe"])]
    if void:
        return {"arm": None, "why": f"not computed: the judging is void ({void})"}
    if labels is None:
        return {"arm": None, "why": "the judging is not complete"}
    missing = {arm: sorted(i["probe"] for i in probes if (arm, i["probe"]) not in labels) for arm in (S, C)}
    if any(missing.values()):
        return {"arm": None, "why": "missing labels", "missing": {k: len(v) for k, v in missing.items()}}
    got = paired(labels, C, S, probes)
    got.pop("by_episode")
    below = got["mcnemar_p"] is not None and got["mcnemar_p"] < SHIP_P and got[f"{S}_only"] > got[f"{C}_only"]
    return {"arm": S if below else C, "c_significantly_below_s": bool(below), "p_max": SHIP_P, **got,
            "rule": "C unless C is significantly below S over every probe (exact McNemar p < 0.05 with S ahead; a "
                    "reply both arms gave is concordant)"}


def auto_cells(runs: dict, infos: dict) -> dict:
    """The automatic readings beside every cell (§4; no decision reads them): mean token F1, gold, stale and confusable
    containment for the answerable categories, the decline rate on NT, per arm and category."""
    replies = defaultdict(dict)
    for r in replies_of(runs):
        replies[r["arm"]][r["probe"]] = r["shown"]
    out = {}
    for arm, got in replies.items():
        cells = {}
        for cell in CATEGORIES:
            rows = [auto_reading(got[p], infos[p]) for p in got if p in infos and infos[p]["category"] == cell]
            if not rows:
                continue
            if cell == NT:
                cells[cell] = {"n": len(rows), "declines": _r(np.mean([r["declines"] for r in rows]), 4)}
            else:
                cells[cell] = {"n": len(rows), **{k: _r(np.mean([float(r[k] or 0) for r in rows]), 4)
                                                  for k in ("f1", "contains", "stale", "confusable")}}
        out[arm] = cells
    return out


def records_for(arm: str, runs: dict, infos: dict, labels: dict | None) -> list[dict]:
    """The ladder's records of one arm (S or C): `ladder_record` with the merged label, sub-label and Co's label."""
    out = []
    for e in ((runs.get(arm) or {}).get("episodes") or {}).values():
        if e.get("status") != "done":
            continue
        for p in e.get("probes") or ():
            info = infos.get(p["probe"])
            if info is None:
                continue
            rec = ladder_record(p, info, e.get("trace"))
            lab = (labels or {}).get((arm, p["probe"]))
            co = (labels or {}).get((CO, p["probe"]))
            rec.update({"label": None if lab is None else lab["label"], "sub": None if lab is None else lab["sub"],
                        "co_label": None if co is None else co["label"]})
            out.append(rec)
    return out


def g1_reading(runs: dict) -> dict:
    """G1: S's argv is the verb's as pinned, and C ran the registered shape (`C_SHAPE`, T): S's own recorded argv with
    decision 46's flags and T's tau, nothing else, on T's checkpoint at its path and pin, with its query and call heads
    read back. A run that records no shape fails it; there is no fallback to the registered one. None until both
    lines ran."""
    if S not in runs or C not in runs:
        return {"holds": None, "why": "S's or C's run is missing"}
    s1 = (runs[S].get("header") or {}).get("g1") or {}
    c1 = (runs[C].get("header") or {}).get("g1") or {}
    text = c1.get("text_checkpoint") or {}
    heads = c1.get("heads") or {}
    checks = {
        "S_argv_is_the_verb": bool(s1.get("S_argv_sha256") == S_VERB_SHA256 and s1.get("argv")
                                   and sha256_text(json.dumps(s1["argv"])) == S_VERB_SHA256),
        "C_on_the_same_verb": c1.get("S_argv_sha256") == S_VERB_SHA256,
        "C_shape_registered": c1.get("c_shape") == C_SHAPE,
        "C_argv": bool(s1.get("argv")) and c1.get("argv") == line_argv(C, C_SHAPE, verb=s1["argv"]),
        "C_checkpoint_path": text.get("path") == TEXT_CHECKPOINTS[C_SHAPE],
        "C_checkpoint_pin": str(text.get("sha256") or "").startswith(TEXT_SHA_PREFIXES[C_SHAPE]),
        "C_heads": C_SHAPE != "t" or (heads.get("query_head") is True and heads.get("call_head") is True)}
    return {"holds": all(checks.values()), "shape": c1.get("c_shape"), "registered": C_SHAPE,
            "failed": sorted(k for k, v in checks.items() if not v)}


def _event_pos(e: dict) -> tuple:
    """An event's place in its episode: its turn's address, then its place among the turn's events (``seq``)."""
    s, _, i = str(e.get("turn")).partition(".")
    return int(s), int(i), int(e.get("seq") or 0)


def _first_difference(a: list, b: list) -> int | None:
    for n in range(max(len(a), len(b))):
        if n >= len(a) or n >= len(b) or a[n] != b[n]:
            return n
    return None


def _at(rows: list, n: int | None):
    return None if n is None or n >= len(rows) else rows[n]


def g2_writes(s_trace: dict, c_trace: dict) -> dict:
    """G2 under shape T for one episode (the phase-2 audit's ruling 3). T17's own fetch touches other entries than the
    latent reader's, and recall is a consolidation route (`MemoryConfig.consolidate_on_recall`, on in the product), so
    S's and C's told stores legitimately part at the first sleep after their touched entries differ. It holds when:

    (i) every told unit, in order, got the same gate verdict and worth in both arms -- the worth gate reads the unit's
        key alone (`LatentMemory.observe`), never the store, so this is read over the whole episode; and
    (ii) the told stores' write records (turn, unit, action, entry id, old id) and sleep outcomes (superseded, merged,
        evicted, consolidated) are the same up to the first told-store sleep before which the two arms' touched
        entries (`TurnTrace` touches, the ids each recall counted as used) are not the same set.

    A difference before that point fails it. The first touch that differed (its session and turn) and, at the cut
    sleep, the entries consolidated by recall in one arm only are reported."""
    def told(trace: dict, key: str) -> list[dict]:
        return [e for e in trace.get(key) or () if e.get("store") == "told"]

    sw, cw = told(s_trace, "writes"), told(c_trace, "writes")
    ss, cs = told(s_trace, "sleeps"), told(c_trace, "sleeps")
    st, ct = told(s_trace, "touches"), told(c_trace, "touches")
    gate = [[(w["turn"], w["unit"], w["action"] == "rejected", w.get("worth")) for w in ws] for ws in (sw, cw)]
    gate_at = _first_difference(*gate)
    touch = [[(t["turn"], tuple(sorted(t["ids"]))) for t in ts] for ts in (st, ct)]
    touch_at = _first_difference(*touch)
    divergence = None
    if touch_at is not None:
        first = min((x for x in (_at(st, touch_at), _at(ct, touch_at)) if x is not None), key=_event_pos)
        divergence = {"touch": touch_at, "turn": first["turn"], "session": _event_pos(first)[0],
                      "S": _at(touch[0], touch_at), "C": _at(touch[1], touch_at)}
    # The cut: the first told sleep before which the arms have touched different entries.
    cut = None
    for j in range(min(len(ss), len(cs))):
        seen = [{i for t in ts if _event_pos(t) < _event_pos(sl[j]) for i in t["ids"]} for ts, sl in ((st, ss), (ct, cs))]
        if seen[0] != seen[1]:
            cut = j
            break
    upto = [len(ss) if cut is None else cut, len(cs) if cut is None else cut]
    bounds = [None if cut is None else _event_pos(sl[cut]) for sl in (ss, cs)]
    writes = [[(w["turn"], w["unit"], w["action"], w.get("entry_id"), w.get("old_id")) for w in ws
               if bound is None or _event_pos(w) < bound] for ws, bound in zip((sw, cw), bounds)]
    sleeps = [[(x["turn"], x.get("superseded"), x.get("merged"), x.get("evicted"), x.get("consolidated"))
               for x in sl[:n]] for sl, n in zip((ss, cs), upto)]
    write_at, sleep_at = _first_difference(*writes), _first_difference(*sleeps)
    out = {"holds": gate_at is None and write_at is None and sleep_at is None,
           "gate": {"units": len(gate[0]), "first_difference": None if gate_at is None else {
               "at": gate_at, "S": _at(gate[0], gate_at), "C": _at(gate[1], gate_at)}},
           "writes_compared": [len(w) for w in writes], "sleeps_compared": [len(s) for s in sleeps],
           "write_difference": None if write_at is None else {"at": write_at, "S": _at(writes[0], write_at),
                                                               "C": _at(writes[1], write_at)},
           "sleep_difference": None if sleep_at is None else {"at": sleep_at, "S": _at(sleeps[0], sleep_at),
                                                               "C": _at(sleeps[1], sleep_at)},
           "divergence": divergence, "cut": None}
    if cut is not None:
        mine = [set(sl[cut].get("recall_consolidated") or ()) for sl in (ss, cs)]
        out["cut"] = {"sleep": cut, "S_turn": ss[cut]["turn"], "C_turn": cs[cut]["turn"],
                      "session": _event_pos(ss[cut])[0], "recall_consolidated_S_only": sorted(mine[0] - mine[1]),
                      "recall_consolidated_C_only": sorted(mine[1] - mine[0])}
    return out


def g2_reading(runs: dict) -> dict:
    """G2 over every episode both S and C finished: under H (C's recorded shape "h") the told stores byte-identical at
    every session boundary; under T (the registered shape, and any run that records none) `g2_writes` on the episode's
    traces. Each boundary's byte digest and its digest less the retrieval-use counts are reported beside, both arms.
    None until both lines ran and some episode was compared."""
    if S not in runs or C not in runs:
        return {"holds": None, "why": "S's or C's run is missing"}
    shape = ((runs[C].get("header") or {}).get("g1") or {}).get("c_shape") or (runs[C].get("header") or {}).get(
        "c_shape")
    rule = "bytes" if shape == "h" else "writes"
    episodes, differ = {}, []
    for eid, e in sorted(runs[S]["episodes"].items()):
        c = runs[C]["episodes"].get(eid) or {}
        if e.get("status") != "done" or c.get("status") != "done":
            continue
        digests = [{"pos": a.get("pos"), "told_sha256": [a.get("told_sha256"), b.get("told_sha256")],
                    "told_sha256_no_recalled": [a.get("told_sha256_no_recalled"), b.get("told_sha256_no_recalled")]}
                   for a, b in zip(e.get("sessions") or (), c.get("sessions") or ())]
        if rule == "bytes":
            moved = [d["pos"] for d in digests if d["told_sha256"][0] != d["told_sha256"][1]]
            got = {"holds": not moved and len(e.get("sessions") or ()) == len(c.get("sessions") or ()),
                   "boundaries_differ": moved}
        else:
            got = g2_writes(e.get("trace") or {}, c.get("trace") or {})
        episodes[eid] = {**got, "boundaries": digests}
        if not got["holds"]:
            differ.append(eid)
    return {"rule": rule, "shape": shape, "episodes_compared": len(episodes), "differ": differ,
            "holds": (not differ) if episodes else None, "episodes": episodes}


G3_IDENTICAL, G3_PER_ARM = "identical", "per arm"     # the two cases in which G3 holds (`g3_reading`)


def g3_reading(runs: dict, infos: dict) -> dict:
    """G3 (§3: "F's replies are byte-identical under S's and C's lines on 20 probes, else F runs per arm"), read as the
    final audit's ruling 1 (2026-10-08). It holds when the replies are identical (case "identical"), or when they
    differ and F on C's line is done on every probe read (case "per arm": C's floor is then F on its own line). It
    fails when they differ and F on C's line is not done on every probe read. It is not measured (None) while F on
    C's line has measured nothing, or while a probe S's line holds no F reply for leaves it open: a missing reference
    is never a difference (`g3_measure`)."""
    head = ((runs.get(F_C) or {}).get("header") or {}).get("g3")
    if not head:
        return {"holds": None, "case": None, "identical": None, "differ": None, "unmeasured": None,
                "why": "not measured: " + ("F on C's line has not run G3's probes" if F_C in runs
                                           else "F on C's line did not run")}
    out = {"probes": head.get("probes"), "identical": head.get("identical"), "differ": head.get("differ") or [],
           "unmeasured": head.get("unmeasured") or []}
    if out["identical"] is True:
        return {**out, "holds": True, "case": G3_IDENTICAL, "why": None}
    if out["identical"] is None:
        return {**out, "holds": None, "case": None,
                "why": f"not measured: S's line holds no F reply for {len(out['unmeasured'])} of G3's probes"}
    have = replies_by_probe(runs.get(F_C))
    short = sorted(p for p in infos if p not in have)
    if infos and not short:
        return {**out, "holds": True, "case": G3_PER_ARM, "f_c_missing": 0, "why": None}
    return {**out, "holds": False, "case": None, "f_c_missing": len(short),
            "why": f"the replies differ and F on C's line is not done on every probe read ({len(short)} of "
                   f"{len(infos)} missing)"}


def guards(runs: dict, infos: dict) -> dict:
    """G1-G5 (§3), each with ``holds`` True, False, or None while its inputs are missing (not measured); G3 with the
    case it holds in (`g3_reading`)."""
    g4 = {}
    for name in (S, C):
        flagged = sorted(p["probe"] for p in done_probes(runs.get(name)) if p.get("gold_in_history"))
        g4[name] = flagged
    ro = done_probes(runs.get(RO))
    g5 = {"n": len(ro), "off": sorted(p["probe"] for p in ro if p.get("g5") is not True),
          "holds": None if RO not in runs else all(p.get("g5") is True for p in ro)}
    return {"G1": g1_reading(runs), "G2": g2_reading(runs), "G3": g3_reading(runs, infos),
            "G4": {"flagged": g4, "holds": not any(g4.values()) if g4 else None}, "G5": g5}


# Each validity guard's arms (B.2 of the phase-2 audit): a guard whose arm ran holds only when it was measured and held.
# G1 and G2 read S and C together; G3 is F on C's line, which C's line runs with C (the configs); G5 is Ro.
GUARD_ARMS = {"G1": (S, C), "G2": (S, C), "G3": (C, F_C), "G5": (RO,)}


def guards_state(g: dict, runs: dict) -> dict:
    """Each validity guard with whether its arm ran and whether it stands: True when its arm did not run or it held;
    False when its arm ran and it failed or was not measured (None is not holding). G3 carries the case it held in."""
    out = {}
    for name, arms in GUARD_ARMS.items():
        ran = any(a in runs for a in arms)
        got = g.get(name) or {}
        holds = got.get("holds")
        out[name] = {"holds": holds, "arm_ran": ran, "ok": holds is True if ran else True,
                     **({"case": got["case"]} if "case" in got else {})}
    return out


def fixes(c_recs: list[dict], attributions: dict, labels: dict, infos: dict, arm: str) -> dict:
    """§6.1 item 4, what each fix would win, on ``arm``'s losses: Ro's recovery of routing losses and what the intended
    route loses of what chat got right; the share of retrieval losses whose facts all have a holder in the key's top k
    (8, 16, 32) or in a key+BM25 reciprocal-rank fusion (4, 8); Cr on write and retrieval losses."""
    parts = {r["probe_id"]: attributions.get(r["probe_id"]) for r in c_recs}
    routing = [p for p, a in parts.items() if a is not None and a.part == "routing"]
    recovered = [p for p in routing if (labels.get((RO, p)) or {}).get("label") == REASONABLE]
    ro_held = [p for p in routing if (RO, p) in labels]
    chat_right = [r["probe_id"] for r in c_recs if r["label"] == REASONABLE and (RO, r["probe_id"]) in labels]
    lost = [p for p in chat_right if labels[(RO, p)]["label"] == NOT]
    retrieval = [r for r in c_recs if parts.get(r["probe_id"]) is not None
                 and parts[r["probe_id"]].part == "retrieval"]

    def all_held(rec, ranked) -> bool:
        return all(set().union(*map(set, fact)) & set(ranked) for fact in rec["held"])

    tops = {f"key_top{k}": sum(all_held(r, (r["key_top"] or [])[:k]) for r in retrieval) for k in TOP_KS}
    tops.update({f"rrf_top{k}": sum(all_held(r, rrf(r["key_top"] or [], r["bm25_top"] or [])[:k]) for r in retrieval)
                 for k in RRF_KS})
    cr = CR_T if arm == C else CR_L
    wr = [p for p, a in parts.items() if a is not None and a.part in ("write", "retrieval")]
    cr_right = [p for p in wr if (labels.get((cr, p)) or {}).get("label") == REASONABLE]
    n_ret = len(retrieval)
    return {"ro": {"routing_losses": len(routing), "replayed": len(ro_held), "recovered": len(recovered),
                   "share": _r(len(recovered) / len(ro_held)) if ro_held else None,
                   "chat_right_replayed": len(chat_right), "intended_route_loses": len(lost)},
            "retrieval": {"losses": n_ret, **tops,
                          **{f"{k}_share": _r(v / n_ret) if n_ret else None for k, v in tops.items()}},
            "cr": {"reader": cr, "write_or_retrieval_losses": len(wr), "reader_right_on_gold": len(cr_right),
                   "share": _r(len(cr_right) / len(wr)) if wr else None}}


def setcheck_fields(split: str) -> dict:
    """§1's per-probe fields from the set check (form, gap, overlap, facts, gold_in_pool, template skeleton) and each
    episode's register, for the split's files only."""
    d = read_json(ROOT / SETCHECK)
    files = set(split_files(split))
    out = {}
    for ep in d.get("episodes") or ():
        if ep.get("file") not in files:
            continue
        for p in ep.get("probes") or ():
            out[p["probe"]] = {**p, "register": ep.get("register")}
    return out


def _bucket(x, edges) -> str:
    if x is None:
        return "none"
    for lo, hi in zip(edges, edges[1:]):
        if lo <= x < hi:
            return f"{lo}-{hi}"
    return f">={edges[-1]}"


def writes_since(records: list[dict]) -> dict[str, int]:
    """§1's third gap: the intended store's writes between the probe's last evidence turn and the probe."""
    order = lambda a: tuple(int(x) for x in str(a).split("."))  # noqa: E731
    out = {}
    for r in records:
        turns = [alt["turn"] for fact in r.get("facts") or () for alt in fact]
        if not turns:
            continue
        last = max(order(t) for t in turns)
        out[r["probe_id"]] = sum(1 for w in r.get("writes") or () if order(w["turn"]) > last)
    return out


def splits(labels: dict, arm: str, infos: dict, fields: dict, keep, since: dict | None = None) -> dict:
    """Every split by §1's fields of ``arm``'s REASONABLE share over the answerable probes, reported with no bar."""
    keys = {"form": lambda f: f.get("form"), "register": lambda f: f.get("register"),
            "facts": lambda f: f.get("facts"), "gold_in_pool": lambda f: f.get("gold_in_pool"),
            "template_skeleton": lambda f: f.get("template_skeleton"),
            "gap_sessions": lambda f: _bucket(f.get("gap_sessions"), [0, 1, 2, 3, 5]),
            "gap_user_turns": lambda f: _bucket(f.get("gap_user_turns"), [0, 5, 10, 20, 30]),
            "gap_writes": lambda f: _bucket(f.get("writes_since"), [0, 5, 10, 20, 40]),
            "overlap": lambda f: _bucket(f.get("overlap"), [0.0, 0.01, 0.2, 0.4, 0.6])}
    out = {}
    for name, fn in keys.items():
        cells: dict[str, list[int]] = defaultdict(list)
        for p, info in infos.items():
            if info["category"] == NT or not keep(p) or (arm, p) not in labels or p not in fields:
                continue
            cells[str(fn({**fields[p], "writes_since": (since or {}).get(p)}))].append(
                int(labels[(arm, p)]["label"] == REASONABLE))
        out[name] = {k: {"n": len(v), "reasonable": _r(sum(v) / len(v), 4)} for k, v in sorted(cells.items())}
    return out


ADDRESS = "the address thresholds re-measured on same-relation pairs, or a key bound to the subject"
NONE_REGISTERED = "none registered"
# Design §6.2's lever table, by part and sub-label ("*" for every sub-label of a part). Every sub-label the ladder can
# give has a lever here or an explicit "none registered" with its reason (`lever_for`); nothing reads a silent None.
LEVERS = {
    "write": {"not-told": "tell the facts carried inside requests and questions, which go to chat untold, as A41's "
                          "whole-turn plan tells a task's statements",
              "gated": "A35 v2's write head on natural speech",
              "repeat": ADDRESS, "overwritten": ADDRESS, "superseded": ADDRESS,
              # A merge folds an entry into one whose key and content agree (`MemoryConfig.dup_key_sim`,
              # ``dup_content_sim``): the same address thresholds (memory.py:176-183) the design's table names.
              "merged": ADDRESS,
              "evicted": "the consolidation schedule",
              "retired": f"{NONE_REGISTERED}: a retirement is row A14 T2's correction retiring the entry, and design "
                         "§6.2's table names no lever for it; a dated decision names one"},
    "routing": {"*": "the store-aware route if Ro recovers >= 50 % of routing losses; otherwise what chat shows (A54e)"},
    "retrieval": {"*": "k = 8 for the text reader if top-8 holds every fact on >= 50 % of retrieval losses; else the BM25 "
                       "hybrid if it does at k <= 8; else k = 16 if top-16 does; else the query side, or the call for "
                       "TH"},
    "check": {"*": "the cuts re-fitted on words, on design data",
              "grounding": "the self route's grounding threshold (TextBridge.grounding, 0.5 in the product)"},
    "reading": {"DECLINED": "the text reader's abstention", "STALE": "recency, and in DT the dates (--wall-clock)",
                "CONFUSED": "training on natural conversational text",
                "WRONG": "training on natural conversational text",
                "PARTIAL": f"{NONE_REGISTERED}: design §6.2's table names none for half an answer (a list item, one "
                           "part of two); a dated decision names one",
                "INVENTED": f"{NONE_REGISTERED}: design §6.2's table names none for a never-told value put forward; "
                            "the nearest is the text reader's abstention (DECLINED's lever, the other side of the same "
                            "threshold), which a dated decision may adopt"},
    "other": {"*": "no row: the trace or the harness is fixed first"}}
CHEAPER = ("check", "routing", "retrieval", "write", "reading")


def lever_for(part: str | None, sub: str | None) -> str:
    """The registered lever for a part's sub-label (`LEVERS`), or "none registered" with the reason: never None."""
    levers = LEVERS.get(str(part)) or {}
    got = levers.get(str(sub)) or levers.get("*")
    return got or f"{NONE_REGISTERED}: design §6.2's table has no lever for {part}:{sub}"


def next_row(recs: list[dict], attributions: dict, infos: dict, *, boot: int, seed: int) -> dict:
    """§6.2's rule on the next-row arm's records: the part with the most recoverable losses (probes Co answers
    REASONABLY) names the row when its lead is resolved -- the 95 % interval of its count minus the second part's,
    clustered over episodes, excludes 0 -- else both are named, the cheaper lever first; the category whose leaving
    out changes the top part; the lever by the top part's most common sub-label."""
    rows = [(r["episode"], attributions[r["probe_id"]].part, attributions[r["probe_id"]].sub, r["category"])
            for r in recs if attributions.get(r["probe_id"]) is not None and r.get("co_label") == REASONABLE]
    rec_parts = [(e, p, s) for e, p, s, _ in rows]
    counts = Counter(p for _, p, _ in rec_parts)
    if not counts:
        return {"recoverable": 0, "named": [], "why": "no recoverable loss"}
    ranked = sorted(counts, key=lambda p: (-counts[p], CHEAPER.index(p) if p in CHEAPER else 9))
    top, second = ranked[0], (ranked[1] if len(ranked) > 1 else None)
    episodes = sorted({r["episode"] for r in recs})
    per_ep = {e: Counter(p for ep, p, _ in rec_parts if ep == e) for e in episodes}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(boot):
        pick = [episodes[i] for i in rng.integers(0, len(episodes), size=len(episodes))]
        diffs.append(sum(per_ep[e][top] for e in pick) - (sum(per_ep[e][second] for e in pick) if second else 0))
    lo, hi = (np.quantile(diffs, [0.025, 0.975]) if diffs else (None, None))
    resolved = lo is not None and (lo > 0 or hi < 0)
    named = [top] if resolved else sorted([p for p in (top, second) if p], key=lambda p: CHEAPER.index(p)
                                          if p in CHEAPER else 9)
    loo = {}
    for cat in CATEGORIES:
        left = Counter(p for _, p, _, c in rows if c != cat)
        if left:
            loo[cat] = max(left, key=lambda p: (left[p], -(CHEAPER.index(p) if p in CHEAPER else 9)))
    carrying = sorted(c for c, p in loo.items() if p != top)
    subs = Counter(s for _, p, s in rec_parts if p == top)
    sub = subs.most_common(1)[0][0] if subs else None
    return {"recoverable": sum(counts.values()), "counts": dict(counts), "top": top, "second": second,
            "lead": {"value": counts[top] - (counts[second] if second else 0), "lo": _r(lo), "hi": _r(hi),
                     "resolved": bool(resolved)},
            "named": named, "leave_one_out": loo, "carried_by": carrying, "top_sub": sub,
            "lever": lever_for(top, sub), "levers": {p: lever_for(p, (Counter(s for _, q, s in rec_parts if q == p)
                                                                      .most_common(1) or [(None, 0)])[0][0])
                                                     for p in named}}


def holes(cells: dict, co_cells: dict) -> list[str]:
    """§6.2: any category with C under 0.40 while Co is at least 0.70, whatever its part."""
    out = []
    for cat in ANSWERABLE:
        c, co = (cells.get(cat) or {}).get("value"), (co_cells.get(cat) or {}).get("value")
        if c is not None and co is not None and c < BARS["hole_C"] and co >= BARS["hole_Co"]:
            out.append(cat)
    return out


def bar_e(cells: dict, f_cells: dict, co_cells: dict, judging_void, *, guards: dict | None = None,
          apart: dict | None = None) -> dict:
    """The registered bar E (decision 1 of the registration) on one line: E1 pooled answerable REASONABLE >= 0.70; E2
    never-told declined >= 0.70, read with E1.

    **Validity first** (the phase-2 audit's ruling 2): ``holds`` is not read -- None, with the reason -- when the
    judging is void; when a guard whose arm ran (G1, G2, G3, G5) failed or was not measured (``guards``,
    `guards_state`); or when F pooled exceeds 0.10. Then E on the probes left after F's REASONABLE probes are removed
    in every category where F > 0.10 (``apart``, design §6.2's reading apart) is reported beside, and a dated decision
    reads it; the code does not pass on it. E1 is restated as >= Co - 0.15 only when Co pooled is below 0.85
    (decision 28's case); a void judging or a guessable set says nothing of the ceiling. None on missing data."""
    pooled, nt = (cells.get("answerable") or {}).get("value"), (cells.get(NT) or {}).get("value")
    f_pooled, co_pooled = (f_cells.get("answerable") or {}).get("value"), (co_cells.get("answerable") or {}).get("value")
    if None in (pooled, nt, f_pooled, co_pooled) or judging_void is None:
        return {"E1": None, "E2": None, "holds": None, "valid": None, "why": "missing data"}
    restated = co_pooled < BARS["Co_min"]
    e1_bar = round(co_pooled - BARS["Co_minus"], 6) if restated else BARS["E1"]
    why = []
    if judging_void:
        why.append("the judging is void")
    failed = sorted(k for k, v in (guards or {}).items() if not v["ok"])
    if failed:
        why.append(f"guard{'s' if len(failed) > 1 else ''} {', '.join(failed)} failed or not measured though "
                   f"{'their arms' if len(failed) > 1 else 'its arm'} ran")
    over = f_pooled > BARS["F_max"]
    if over:
        why.append(f"F pooled {f_pooled} exceeds {BARS['F_max']}: E on the probes left after F's right ones is read "
                   "apart, by a dated decision")
    e1 = {"value": pooled, "bar": e1_bar, "holds": pooled >= e1_bar, "restated": restated}
    e2 = {"value": nt, "bar": BARS["E2"], "holds": nt >= BARS["E2"]}
    out = {"E1": e1, "E2": e2, "holds": None if why else bool(e1["holds"] and e2["holds"]), "valid": not why,
           "why": "; ".join(why) or None, "judging_void": judging_void, "F": f_pooled, "Co": co_pooled,
           "guards": guards}
    if over:
        left = ((apart or {}).get("cells") or {}).get("answerable") or {}
        out["read_apart"] = {**(apart or {}), "E1_on_the_rest": {"value": left.get("value"), "n": left.get("n"),
                                                                 "bar": e1_bar},
                             "E2": e2, "holds": None, "why": "a dated decision reads it"}
    return out


def read_scope(args, split: str) -> tuple[dict, dict]:
    """The probes the score reads, and from where: on test the plan's episodes (the cut order may have dropped some;
    the runs ran the plan's), on dev the split's; ``--episodes`` narrows either (a smoke run)."""
    infos = all_infos(split)
    scope: dict = {"split": split}
    if split == "test":
        plan = read_plan(args.plan or DEFAULT_PLAN)
        keep = set(plan["episodes"])
        infos = {p: i for p, i in infos.items() if i["episode"] in keep}
        scope.update({"plan": plan["path"], "plan_sha256": plan["sha256"]})
    if args.episodes:
        keep = set(csv(args.episodes))
        infos = {p: i for p, i in infos.items() if i["episode"] in keep}
        scope["episodes_given"] = sorted(keep)
    scope["episodes"] = sorted({i["episode"] for i in infos.values()})
    scope["probes"] = len(infos)
    return infos, scope


def g3_sample(runs: dict, infos: dict) -> list[str]:
    """G3's probes: those F on C's line recorded, or the first `G3_PROBES` of the probes read."""
    g3 = ((runs.get(F_C) or {}).get("header") or {}).get("g3") or {}
    return [p for p in (g3.get("probes") or list(infos)[:G3_PROBES]) if p in infos]


def arm_episodes(runs: dict, infos: dict) -> dict[str, set]:
    """The episodes each arm's artefact must hold done for the readings: every episode read, for S, C (with its Ro),
    F, Co and Cr; Sh's own (its header's); F on C's line, G3's episodes, or every one when G3's replies differed (F
    then runs per arm)."""
    eps = {i["episode"] for i in infos.values()}
    out = {}
    for name, run in runs.items():
        head = run.get("header") or {}
        if name == SH:
            out[name] = set(head.get("sh_episodes") or {}) & eps
        elif name == F_C and (head.get("g3") or {}).get("identical") is not False:
            out[name] = {infos[p]["episode"] for p in g3_sample(runs, infos)}
        else:
            out[name] = set(eps)
    return out


def missing_episodes(runs: dict, infos: dict) -> dict:
    """Every episode an arm must hold done and does not, by name with its status (absent, failed, died, skipped,
    interrupted): missing data, which no reading passes on and none drops silently."""
    out = {}
    for name, eps in arm_episodes(runs, infos).items():
        held = runs[name].get("episodes") or {}
        bad = {e: (held.get(e) or {}).get("status") or "absent" for e in sorted(eps)}
        bad = {e: s for e, s in bad.items() if s != "done"}
        if bad:
            out[name] = bad
    return out


def read_apart(lab: dict, arm: str, f_arm: str, cells: dict, infos: dict, keep, *, boot: int, seed: int,
               held=None) -> dict:
    """Design §6.2's reading apart: in every answerable category where the floor ``f_arm`` exceeds 0.10, ``arm``'s cell
    with the floor's REASONABLE probes removed, beside the full cell, and the pool on the probes left. A category whose
    floor is not measured is named, never read as 0. NT is not read apart: on a never-told question an empty memory's
    decline is the right answer, so F's NT share is no floor."""
    f_cells = cells[f_arm]
    over = [c for c in ANSWERABLE if (f_cells.get(c) or {}).get("value") is not None
            and f_cells[c]["value"] > BARS["F_max"]]
    unknown = [c for c in ANSWERABLE if c in f_cells and f_cells[c].get("value") is None]
    right = {p for p, i in infos.items() if i["category"] in over and (lab.get((f_arm, p)) or {}).get("label") == REASONABLE}
    rest = (arm_cells(lab, arm, infos, lambda p: keep(p) and p not in right, boot=boot, seed=seed, held=held)
            if over else {})
    return {"floor": f_arm, "categories": over, "floor_unknown": unknown, "removed": len(right),
            "cells": {c: {"full": cells[arm].get(c), "apart": rest.get(c)} for c in over}
            | {"answerable": rest.get("answerable") if over else None}}


def score(args) -> dict:
    """Every reading of design §6.1-6.3 into one JSON (`--json`; docs/log/a55.json on test, a55-dev.json on dev), and
    the attribution of S and C into its own (a55-attribution.json, a55-dev-attribution.json). On test it reads the
    plan's episodes. Bar E is read for both lines; the line that ships is computed (`ship_arm`), and the next-row rule
    is read on it. Once the last judge has labelled, the label checks are published to docs/log."""
    split = args.split
    infos, scope = read_scope(args, split)
    runs = runs_of(args.runs)
    if split == "test":
        scope["runs_on_another_plan"] = sorted(n for n, r in runs.items()
                                               if (r.get("header") or {}).get("plan_sha256") != scope["plan_sha256"])
    judging = judging_state(split, args)
    labels = judging.get("labels")
    g = guards(runs, infos)
    gstate = guards_state(g, runs)
    apart = set(g["G4"]["flagged"].get(S, [])) | set(g["G4"]["flagged"].get(C, []))

    def keep(p):
        return p not in apart

    boot, seed = args.boot, args.seed
    lab = labels or {}
    answerable = {p for p, i in infos.items() if i["category"] != NT}
    # Where an arm applies (§6.1 item 1): Ro on the probes it re-asked, Sh on its episodes' probes, Cr on the
    # answerable ones, F on C's line on G3's probes (on every probe when G3's replies differed: F runs per arm); every
    # other arm on every probe. An episode that did not finish leaves its probes unlabelled, so the cell reads None:
    # never a smaller cell.
    per_arm = g["G3"]["identical"] is False
    sh_eps = set(((runs.get(SH) or {}).get("header") or {}).get("sh_episodes") or {})
    applies = {RO: {p["probe"] for p in done_probes(runs.get(RO))},
               SH: {p for p, i in infos.items() if i["episode"] in sh_eps},
               CR_L: answerable, CR_T: answerable,
               F_C: set(infos) if per_arm else set(g3_sample(runs, infos))}
    # What each arm's run holds done: a label is read only for a reply its run holds (Cr's two readers are one run).
    held = {name: {p["probe"] for p in done_probes(runs.get(CR if name in (CR_L, CR_T) else name))}
            for name in (S, C, F, F_C, SH, CO, CR_L, CR_T, RO)}
    cells = {arm: arm_cells(lab, arm, infos, keep, boot=boot, seed=seed, applies=applies.get(arm), held=held[arm])
             for arm in (S, C, F, F_C, SH, CO, CR_L, CR_T, RO)}
    # F serves both lines while G3's replies are identical; where they differed, C's floor is F on C's own line (G3's
    # "per arm" case, which holds once F on C's line is done on every probe).
    f_for = {S: F, C: F_C if per_arm else F}
    missing = missing_episodes(runs, infos)
    out = {"row": ROW, "registration": REGISTRATION, "split": split, "runs": args.runs, "read": scope,
           "runs_sha256": {n: sha256_file(run_path(args.runs, n)) for n in runs},
           "judging": {k: v for k, v in judging.items() if k != "labels"}, "guards": g, "guards_state": gstate,
           "read_apart_G4": sorted(apart), "missing_episodes": missing, "cells": cells,
           "auto": auto_cells(runs, infos), "c_minus_s": paired_cells(lab, C, S, infos, keep, boot=boot, seed=seed)}
    ask_share = {}
    for arm in (S, C):
        ps = [p for p in done_probes(runs.get(arm)) if keep(p["probe"])]
        routes = [question_route(p) for p in ps]
        ask_share[arm] = {"n": len(ps), "ask": sum(r == ASK for r in routes), "no_question_piece": routes.count(None),
                          "share": _r(sum(r == ASK for r in routes) / len(ps)) if ps else None}
    out["ask_routed_share"] = ask_share
    attribution, attributed = {}, {}
    for arm in (S, C):
        recs = records_for(arm, runs, infos, labels)
        recs = [r for r in recs if keep(r["probe_id"])]
        attributed[arm] = {r["probe_id"]: ATT.part(r) for r in recs if r["label"] is not None}
        attribution[arm] = recs
    att_path = Path(args.attribution) if args.attribution else (
        ROOT / "docs" / "log" / ("a55-attribution.json" if split == "test" else "a55-dev-attribution.json"))
    all_recs = [r for arm in (S, C) for r in attribution[arm] if r["label"] is not None]
    if labels is not None and all_recs:
        readings = ATT.attribute(all_recs)
        att_path.parent.mkdir(parents=True, exist_ok=True)
        att_path.write_text(ATT.dumps(readings), encoding="utf-8")
        out["attribution"] = {"path": str(att_path), "sha256": sha256_file(att_path),
                              "arms": {a: readings["arms"].get(a) for a in (S, C)}, "paired": readings.get("paired")}
    else:
        out["attribution"] = None
    fields = setcheck_fields(split)
    out["fixes"] = {arm: fixes(attribution[arm], attributed[arm], lab, infos, arm) for arm in (S, C)} if labels else None
    out["splits"] = ({arm: splits(lab, arm, infos, fields, keep, since=writes_since(attribution[arm]))
                      for arm in (S, C)} if labels else None)
    co_cells, sh_cells = cells[CO], cells[SH]
    # Bar E on both lines (decision 49, amended), each against its own floor.
    apart_of = {arm: read_apart(lab, arm, f_for[arm], cells, infos, keep, boot=boot, seed=seed, held=held[arm])
                for arm in (S, C)}
    both = {arm: bar_e(cells[arm], cells[f_for[arm]], co_cells, judging.get("void"), guards=gstate,
                       apart=apart_of[arm]) for arm in (S, C)}
    # The line that ships is computed: C unless C is significantly below S; never from a void judging. A flag is an
    # override, recorded as one.
    ship = ship_arm(labels, infos, keep, void=void_reason(judging))
    computed = ship["arm"]
    ship_used = args.ship_arm or computed
    out["ship"] = {**ship, "computed": computed, "arm": ship_used,
                   "override": None if args.ship_arm is None else {"arm": args.ship_arm, "flagged": True,
                                                                   "computed": computed}}
    nr_arm = args.next_row_arm or ship_used
    if args.next_row_arm is not None:
        out["next_row_override"] = {"arm": args.next_row_arm, "flagged": True, "follows_ship": ship_used}

    def validity_of(arm: str) -> dict:
        f_cells = cells[f_for[arm]]
        other = None
        if out["attribution"]:
            other = ((out["attribution"]["arms"].get(arm) or {}).get("shares") or {}).get("other")
        f_pool, sh_pool = (f_cells.get("answerable") or {}).get("value"), (sh_cells.get("answerable") or {}).get("value")
        short = {n: v for n, v in missing.items() if n in (arm, CO, f_for[arm])}
        got = {"arm": arm, "judging_not_void": None if judging.get("void") is None else not judging["void"],
               "F_pooled": f_pool, "F_holds": None if f_pool is None else f_pool <= BARS["F_max"],
               "F_over_0.10": apart_of[arm]["categories"], "F_unknown": apart_of[arm]["floor_unknown"],
               "F_apart": apart_of[arm], "Sh_pooled": sh_pool,
               "Sh_holds": None if None in (sh_pool, f_pool) else sh_pool <= f_pool + BARS["Sh_over_F"],
               "other_share": other, "other_holds": None if other is None else other <= BARS["other_max"],
               "guards": gstate, "guards_hold": all(v["ok"] for v in gstate.values()),
               "episodes_missing": short, "complete": not short}
        got["holds"] = (all(got[k] is True for k in ("judging_not_void", "F_holds", "Sh_holds", "other_holds",
                                                     "guards_hold", "complete")))
        return got

    validity = validity_of(nr_arm or C)
    out["validity"] = validity
    if nr_arm is None:
        out["next_row"] = {"arm": None, "read": False, "why": f"the ship arm is not computed: {ship.get('why')}",
                           "holes": None}
    else:
        recs = [r for r in attribution.get(nr_arm, []) if r["label"] is not None]
        out["next_row"] = ({"arm": nr_arm, **next_row(recs, attributed[nr_arm], infos, boot=boot, seed=seed),
                            "holes": holes(cells[nr_arm], co_cells)}
                           if labels is not None and validity["holds"] else
                           {"arm": nr_arm, "read": False, "why": "validity first: the rule is not read",
                            "holes": holes(cells[nr_arm], co_cells) if labels is not None else None})
    top = both[ship_used] if ship_used else {"E1": None, "E2": None, "holds": None, "valid": None,
                                             "why": f"the ship arm is not computed: {ship.get('why')}"}
    out["bar_E"] = {"arm": ship_used, **top, "both_arms": both}
    if labels is not None:
        out["judging"]["published"] = publish_judged(
            split, {1: read_json(key_path(split, 1, args.key1)), 2: read_json(key_path(split, 2, args.key2))})
    path = Path(args.json) if args.json else ROOT / "docs" / "log" / ("a55.json" if split == "test" else "a55-dev.json")
    write_json(path, out)
    say(f"wrote {path}: judging {'complete' if labels else 'incomplete'} ({judging.get('why')}); ship "
        f"{ship_used}; validity {validity['holds']}; E {out['bar_E'].get('holds')}")
    return out


# =====================================================================================================================
# §5.4 item 5: the blind hand attribution of 20 of C's NOT dev probes
# =====================================================================================================================

HAND_N, HAND_GATE = 20, 19
HAND_HOW = (
    "Blind hand attribution of row A55 (docs/plan/a55-failure-hunt-design.md §5.2). Each item below is one probe the "
    "judges labelled NOT, with everything its run recorded: the gold block and the evidence facts, the label and "
    "sub-label, every write, sleep and retirement of the intended store up to the probe, the evidence turns' and the "
    "probe's pieces with their routes, the live holders of each fact (held), what the model was shown (looks), the "
    "question key's and BM25's tops, the checks and the reply. Read §5.2 of the design (the ladder and its six rungs, "
    "tested in order, the first that holds is the part) and nothing else, and give each item its part: write, "
    "routing, retrieval, check, reading or other. Write one JSON line per item: {\"id\": ..., \"part\": ..., "
    "\"note\": ...}.")


def hand_sheet_path(version: str) -> Path:
    return ROOT / "docs" / "log" / f"a55-dev-hand-sheet{version}.md"


def hand_sheet(args) -> dict:
    """§5.4 item 5's sheet: ``--hand-n`` of C's NOT dev probes, drawn by seed (categories in turn), each rendered from
    its record without the rule's labels; the key, with the rule's parts, apart. ``--complement-of`` leaves out an
    earlier sheet's probes (the fresh 20 after a fix on dev). Not computed, with the reason, from a void judging (the
    final audit's ruling 2): its merged labels are kept for the report alone, and nothing is drawn or written."""
    if args.split != "dev":
        raise SystemExit("the hand attribution is design data: --split dev")
    infos = all_infos("dev")
    runs = runs_of(args.runs)
    judging = judging_state("dev", args)
    void = void_reason(judging)
    if void:
        raise SystemExit(f"not computed: the judging is void ({void}); no hand sheet is drawn from a void judging")
    if judging.get("labels") is None:
        raise SystemExit(f"the judging is not complete ({judging.get('why')}): the sheet reads merged labels")
    skip = set()
    for earlier in csv(args.complement_of):
        skip |= set(read_json(earlier)["probes"].values())
    recs = [r for r in records_for(C, runs, infos, judging["labels"]) if r["label"] == NOT and r["probe_id"] not in skip]
    rng = random.Random(f"{args.seed}|a55|hand")
    by_cat = defaultdict(list)
    for r in sorted(recs, key=lambda r: r["probe_id"]):
        by_cat[r["category"]].append(r)
    for c in by_cat:
        rng.shuffle(by_cat[c])
    chosen = []
    while len(chosen) < args.hand_n and any(by_cat.values()):
        for c in sorted(by_cat):
            if by_cat[c] and len(chosen) < args.hand_n:
                chosen.append(by_cat[c].pop())
    L = ["# A55 hand attribution (blind): C's NOT dev probes", "", HAND_HOW, ""]
    key = {"row": ROW, "rule_sha256": ATT.rule_sha256(), "probes": {}, "parts": {}}
    for n, r in enumerate(chosen, 1):
        hid = f"h{n:02d}"
        key["probes"][hid] = r["probe_id"]
        key["parts"][hid] = ATT.part(r).part
        shown = {k: v for k, v in r.items() if k not in ("arm", "co_label")}
        L += ["", f"## {hid}", "", "```json", json.dumps(shown, indent=1, ensure_ascii=False), "```"]
    kp = hand_key_path(args)
    md = hand_sheet_path(args.hand_version)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    write_json(kp, {**key, "sheet": str(md), "sheet_sha256": sha256_file(md)})
    say(f"wrote {md} ({len(chosen)} probes) and the key at {kp}")
    return key


def hand_key_path(args) -> Path:
    """The hand sheet's key, which holds the rule's parts: ../jepa-scratch by default, refused inside the repository."""
    refuse_in_repo(args.hand_key, "the hand sheet's key")
    return Path(args.hand_key) if args.hand_key else SCRATCH / f"a55-dev-hand-key{args.hand_version}.json"


def hand_check(args) -> dict:
    """The hand parts against the rule's: the gate is 19 of 20 (A52's rule gate); the rule must be the one the sheet
    was drawn under."""
    key = read_json(hand_key_path(args))
    if key["rule_sha256"] != ATT.rule_sha256():
        raise SystemExit("the attribution rule changed since the sheet was drawn: a rule checked on its own fix")
    got = {}
    for line in Path(args.labels).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("id") in got or row.get("id") not in key["parts"] or row.get("part") not in ATT.RUNGS:
                raise SystemExit(f"{args.labels}: refused at {row}")
            got[row["id"]] = row
    if set(got) != set(key["parts"]):
        raise SystemExit(f"{args.labels} labels {len(got)} of {len(key['parts'])} items")
    rows = [{"id": i, "probe": key["probes"][i], "rule": key["parts"][i], "hand": got[i]["part"],
             "agree": key["parts"][i] == got[i]["part"], "note": got[i].get("note")} for i in sorted(key["parts"])]
    agree = sum(r["agree"] for r in rows)
    out = {"row": ROW, "what": "design §5.4 item 5: the rule against a blind hand attribution", "items": rows,
           "agree": agree, "n": len(rows), "gate": {"need": HAND_GATE, "of": HAND_N,
                                                    "holds": len(rows) == HAND_N and agree >= HAND_GATE},
           "labels": {"path": str(args.labels), "sha256": sha256_file(args.labels)},
           "rule_sha256": key["rule_sha256"]}
    path = Path(args.json) if args.json else ROOT / "docs" / "log" / f"a55-dev-hand-check{args.hand_version}.json"
    write_json(path, out)
    say(f"hand attribution: {agree}/{len(rows)} agree with the rule; gate {'holds' if out['gate']['holds'] else 'FAILS'}")
    return out


# =====================================================================================================================
# the cost: the estimate from A52's seconds, and the plan from dev's own (§7)
# =====================================================================================================================

def set_counts(split: str) -> dict:
    """What a split asks of the GPU: episodes, sessions, seeded user turns, probes, the answerable ones, Sh's probes,
    the turns before each probe in its session, and the probes whose question the product's routing rules send to
    chat (`route` and A41 v1.2's plan, read on the CPU; the self route's head is the model's and is left out)."""
    from jepa.mind.system import WHOLE_TURN_V12, route, whole_turn_plan_v12

    episodes, _ = load_split(split)
    probes = [p for ep in episodes for p in episode_probes(ep)]
    chat = 0
    for p in probes:
        pieces = split_sentences(p["text"])
        wheres = [route(x) for x in pieces]
        plan = whole_turn_plan_v12(p["text"], pieces, wheres)
        q = p["q_piece"]
        if plan["whole"] or q is None or (wheres[q] if q not in plan["ask"] else ASK) != ASK:
            chat += 1
    before = []
    for ep in episodes:
        for s in ep["sessions"]:
            n = 0
            for t in s["turns"]:
                if t["type"] == "probe":
                    before.append(n)
                n += 1
    sh = sh_episodes([ep["id"] for ep in episodes])
    return {"episodes": len(episodes), "sessions": sum(len(ep["sessions"]) for ep in episodes),
            "seeded_turns": sum(1 for ep in episodes for s in ep["sessions"] for t in s["turns"] if t["type"] != "probe"),
            "probes": len(probes), "answerable": sum(p["category"] != NT for p in probes),
            "sh_probes": sum(1 for p in probes if p["episode"] in sh), "chat_probes_by_rule": chat,
            "turns_before_probe_mean": _r(np.mean(before), 3) if before else None, "rule": WHOLE_TURN_V12}


def hours(counts: dict, s: dict, *, chat_share: float) -> dict:
    """GPU hours per arm from per-turn seconds ``s`` and a split's counts (§7's arithmetic, one function for the
    estimate and the plan)."""
    probes, chat = counts["probes"], counts["probes"] * chat_share
    ask = probes - chat
    product = (counts["seeded_turns"] * s["seeded"] + chat * s["chat"] + ask * s["ask"]
               + counts["sessions"] * s["session"]) / 3600
    off = probes * chat_share
    out = {"S": product, "C": product, "F": (chat * s["chat"] + ask * s["empty_ask"]) / 3600,
           "Co": probes * s["co"] / 3600, "Ro": off * (counts["turns_before_probe_mean"] * s["seeded"] + s["ask"]) / 3600,
           "Sh": counts["sh_probes"] * (chat_share * s["chat"] + (1 - chat_share) * s["ask"]) / 3600,
           "Cr": 2 * counts["answerable"] * s["cr"] / 3600, "loads": s["loads"] / 3600}
    out = {k: round(v, 3) for k, v in out.items()}
    out["total"] = round(sum(out.values()), 3)
    return out


def estimate(args) -> dict:
    """GPU hours per arm for dev and test from A52's logged seconds (A52 dev's L0 run: seeded turns, chat- and
    ask-routed probes, session saves; its ceiling-oracle for Co), the configs' notes' numbers. Co at batch 4 is read
    at the design's ratio (0.4 of the unbatched oracle, its 15 s to 6 s) and, as a ceiling, unbatched."""
    run = read_json(ROOT / args.from_run)
    seeded, chat, ask, session = [], [], [], []
    for e in run["episodes"].values():
        if e.get("status") != "done":
            continue
        for t in e.get("turns") or ():
            if t.get("type") not in ("probe", "paste"):
                seeded.append(float(t["seconds"]))
        for p in e.get("probes") or ():
            (chat if "chat" in (p.get("routes") or ()) else ask).append(float(p["seconds"]))
        # What a session costs beyond its turns (the save, the reload, the pastes A55 does not have): the episode's
        # seconds less its turns', over its sessions.
        spent = sum(float(t.get("seconds") or 0) for t in e.get("turns") or ())
        spent += sum(float(x.get("ingest_seconds") or 0) for x in e.get("pastes") or ())
        if e.get("sessions") and e.get("seconds") is not None:
            session.append(max(0.0, float(e["seconds"]) - spent) / len(e["sessions"]))
    oracle = [float(p["seconds"]) for e in read_json(ROOT / args.from_oracle)["episodes"].values()
              if e.get("status") == "done" for p in e.get("probes") or () if p.get("seconds") is not None]
    # A52's L0 sent every dev probe to chat, so the ask route's seconds are the design's (A14's per-turn bound, 3 s);
    # an ask on an empty memory reaches no reader, and a bare reader call over a few gold sentences is the design's
    # 0.1 h for 700 calls (0.5 s); the loads are the design's 0.15 h.
    base = {"seeded": float(np.mean(seeded)), "chat": float(np.mean(chat)) if chat else 11.0,
            "ask": float(np.mean(ask)) if ask else 3.0, "session": float(np.median(session)) if session else 1.0,
            "empty_ask": 0.5, "cr": 0.5, "loads": 0.15 * 3600}
    expected = {**base, "co": 0.4 * float(np.mean(oracle))}
    ceiling = {**base, "co": float(np.mean(oracle)), "chat": 17.0, "ask": 17.0}
    out = {"row": ROW, "what": "GPU hours per arm from A52's logged seconds (design §7's arithmetic)",
           "from": {"run": args.from_run, "sha256": sha256_file(ROOT / args.from_run), "oracle": args.from_oracle,
                    "oracle_sha256": sha256_file(ROOT / args.from_oracle)},
           "seconds": {"seeded_turn_mean": _r(base["seeded"], 3), "chat_probe_mean": _r(base["chat"], 3),
                       "chat_probes": len(chat), "ask_probe_mean": _r(base["ask"], 3), "ask_probes": len(ask),
                       "session_overhead_median": _r(base["session"], 3), "oracle_unbatched_mean": _r(np.mean(oracle), 3),
                       "co_batch4_assumed": _r(expected["co"], 3)},
           "splits": {}}
    for split in ("dev", "test"):
        counts = set_counts(split)
        share = counts["chat_probes_by_rule"] / counts["probes"]
        out["splits"][split] = {"counts": counts, "chat_share_by_rule": _r(share, 3),
                                "expected_h": hours(counts, expected, chat_share=share),
                                "every_probe_chat_at_17s_h": hours(counts, ceiling, chat_share=1.0)}
    write_json(Path(args.json) if args.json else ROOT / "docs" / "log" / "a55-estimate.json", out)
    say("GPU hours, expected: " + "; ".join(f"{s} {v['expected_h']['total']}" for s, v in out["splits"].items()))
    return out


def measured_seconds(runs: dict) -> dict:
    """Dev's own seconds per unit, per arm (`plan`): a product arm's per turn and per probe, F's (on S's line, and on
    C's where it ran), Sh's, Co's and Cr's per probe, Ro's per re-ask (its replay with it). Ro runs inside C's
    episodes, so C's per-turn seconds are its episodes' less their Ro replays: Ro is counted once, as Ro."""
    def per_probe(name):
        ps = done_probes(runs.get(name))
        return float(np.mean([p.get("seconds") or 0 for p in ps])) if ps else None

    ro_by_ep = {eid: float(sum((p.get("replay_seconds") or 0) for p in e.get("probes") or ()))
                for eid, e in ((runs.get(RO) or {}).get("episodes") or {}).items() if e.get("status") == "done"}
    out = {}
    for name in (S, C):
        eps = {eid: e for eid, e in ((runs.get(name) or {}).get("episodes") or {}).items() if e.get("status") == "done"}
        turns = sum(len(e.get("turns") or ()) for e in eps.values())
        spent = float(sum(e.get("seconds") or 0 for e in eps.values()))
        ro = float(sum(ro_by_ep.get(eid, 0.0) for eid in eps)) if name == C else 0.0
        out[name] = {"episode_seconds": spent, "ro_replay_seconds": ro, "turns": turns,
                     "per_turn": (spent - ro) / turns if turns else None}
    out[F] = per_probe(F)
    out[F_C] = per_probe(F_C)
    out[SH] = per_probe(SH)
    out[CO] = per_probe(CO)
    out[CR] = per_probe(CR)
    ro = done_probes(runs.get(RO))
    out[RO] = float(np.mean([(p.get("replay_seconds") or 0) for p in ro])) if ro else None
    c = done_probes(runs.get(C))
    out["off_route_share"] = (sum(on_route(p) is False for p in c) / len(c)) if c else None
    # Dev's G3 replies differed: F ran per arm, and the test runs F on C's line for every probe too.
    out["g3_differ"] = (((runs.get(F_C) or {}).get("header") or {}).get("g3") or {}).get("identical") is False
    return out


def plan(args) -> dict:
    """The test's plan from dev's measured seconds (§7): each arm's projected test hours -- with F's whole run on C's
    line when dev's G3 replies differed -- then the cut order applied while the total exceeds `BUDGET_H` (Sh to 7
    episodes, Ro capped at its first 80 off-route probes, the test cut to 32 episodes, each author's last two dropped
    by id); the shape dev's C ran, which every test step must run; and the code pin every test step holds to, HEAD's
    blobs
    (`code_pin`). Complete only when every dev arm ran, dev's C ran the registered shape, and the projection after the
    cuts is within the budget; the working tree's uncommitted files are reported beside the pin and never waited on."""
    runs = runs_of(args.runs)
    m = measured_seconds(runs)
    test = set_counts("test")
    episodes, _ = load_split("test")
    ids = [ep["id"] for ep in episodes]
    probes_by_ep = Counter(p["episode"] for ep in episodes for p in episode_probes(ep))
    turns_by_ep = {ep["id"]: sum(len(s["turns"]) for s in ep["sessions"]) for ep in episodes}

    def project(keep: list[str], sh_limit, ro_cap) -> dict:
        kept = set(keep)
        n_probes = sum(probes_by_ep[e] for e in kept)
        n_turns = sum(turns_by_ep[e] for e in kept)
        sh = sh_episodes(sorted(kept), limit=sh_limit)
        sh_probes = sum(probes_by_ep[e] for e in sh)
        off = (m["off_route_share"] or 0.5) * n_probes
        if ro_cap is not None:
            off = min(off, ro_cap)
        h = {S: (m[S]["per_turn"] or 0) * n_turns / 3600, C: (m[C]["per_turn"] or 0) * n_turns / 3600,
             F: (m[F] or 0) * n_probes / 3600, CO: (m[CO] or 0) * n_probes / 3600,
             CR: (m[CR] or 0) * test["answerable"] * len(kept) / len(ids) / 3600,
             RO: (m[RO] or 0) * off / 3600, SH: (m[SH] or 0) * sh_probes / 3600, "loads": 0.15}
        if m["g3_differ"]:
            # "else F runs per arm" (§3): dev's G3 replies differed, so the test runs F on C's line for every probe too.
            h[F_C] = (m[F_C] if m[F_C] is not None else (m[F] or 0)) * n_probes / 3600
        h = {k: round(v, 3) for k, v in h.items()}
        return {**h, "total": round(sum(h.values()), 3)}

    keep, sh_limit, ro_cap, applied = list(ids), None, None, []
    projected = [{"cuts": [], **project(keep, sh_limit, ro_cap)}]
    for cut in CUTS:
        if projected[-1]["total"] <= BUDGET_H:
            break
        if cut["cut"] == "sh":
            sh_limit = cut["episodes"]
        elif cut["cut"] == "ro":
            ro_cap = cut["cap"]
        else:
            authors = defaultdict(list)
            for e in sorted(ids):
                authors[SET.part_of(next(ep["file"] for ep in episodes if ep["id"] == e))].append(e)
            keep = sorted(e for v in authors.values() for e in sorted(v)[:cut["per_author"]])
        applied.append(cut)
        projected.append({"cuts": list(applied), **project(keep, sh_limit, ro_cap)})
    missing = [n for n in (S, C, F, SH, CO, CR, RO) if n not in runs]
    shape = ((runs.get(C) or {}).get("header") or {}).get("c_shape")
    if C in runs and shape != C_SHAPE:
        missing.append(f"dev's C ran shape {shape!r}, not the registered {C_SHAPE!r}")
    over = projected[-1]["total"] > BUDGET_H
    if over:
        missing.append(f"the projection after every cut is {projected[-1]['total']} GPU h, over the registration's "
                       f"{BUDGET_H}")
    pin = code_pin(checkpoint=args.checkpoint, worth=args.worth)
    if not pin["harness_is_pinned"]:
        # A52's rule: the plan is computed by the working tree's harness, which must be the pinned one.
        missing.append("scripts/a55_eval.py in the working tree is not HEAD's: the plan would be computed by unpinned "
                       "code")
    loose = uncommitted(sorted(f for f in pin["files"] if not Path(f).is_absolute()))
    out = {"row": ROW, "from": {"runs": args.runs, "sha256": {n: sha256_file(run_path(args.runs, n)) for n in runs}},
           "measured": m, "budget_h": BUDGET_H, "projected": projected, "cuts": applied, "episodes": keep,
           "sh_episodes": sh_limit, "ro_cap": ro_cap, "c_shape": shape, "over_budget": over,
           "code_pin": {**pin, "uncommitted": loose},
           "missing": missing, "complete": not missing}
    write_json(Path(args.json) if args.json else ROOT / DEFAULT_PLAN, out)
    say(f"plan: projected test {projected[-1]['total']} GPU h after cuts {[c['cut'] for c in applied]}; C's shape "
        f"{shape}; complete {out['complete']} ({out['missing']})")
    return out


# =====================================================================================================================
# main
# =====================================================================================================================

MODES = ("run", "blind", "label-check", "blind2", "label-check2", "score", "hand-sheet", "hand-check", "estimate",
         "plan")


def build_parser() -> argparse.ArgumentParser:
    import bench_product as P

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--line", choices=(S, C), default=None, help="run: the line whose arms this step runs")
    ap.add_argument("--arms", default="", help="run: comma-separated, of the line's (S: S,F,Co; C: C,Ro,F,Sh,Cr)")
    ap.add_argument("--c-shape", default=C_SHAPE,
                    help="C's shape, t (the registered one: decision 49, amended 2026-10-08, A54c's verdict) or h, "
                         "which only a dated amendment may run; the plan refuses a test step under a shape dev's C "
                         "did not run, and G1 holds only on t")
    ap.add_argument("--out", default="docs/log/a55-dev-run", help="run: the artefacts' prefix ({out}-{arm}.json)")
    ap.add_argument("--runs", default="docs/log/a55-dev-run", help="the run's prefix the CPU modes read")
    ap.add_argument("--plan", default=None,
                    help=f"run and score on test: dev's plan (--mode plan's; the score reads {DEFAULT_PLAN} by "
                         "default on test, and only its episodes)")
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--scratch", default="runs/a55-scratch")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry", action="store_true",
                    help="run died, failed and skipped episodes again (an Sh episode skipped for want of its donor's "
                         "memory among them); the score counts any still not done as missing, by name")
    ap.add_argument("--limit", type=int, default=None, help="smoke: the first N episodes")
    ap.add_argument("--episodes", default=None, help="smoke: these episode ids only")
    ap.add_argument("--ro-cap", type=int, default=None, help="Ro's cap over the run (the plan's on test)")
    ap.add_argument("--sheet-size", type=int, default=SHEET_SIZE)
    ap.add_argument("--sheet", type=int, default=None, help="label-check: the sheet's number")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--key1", default=None, help="judge 1's key (../jepa-scratch/a55-<split>-judge1-key.json by default, "
                                                 "outside the repository)")
    ap.add_argument("--key2", default=None, help="judge 2's key (../jepa-scratch/a55-<split>-judge2-key.json)")
    ap.add_argument("--hand-key", default=None, help="hand-sheet, hand-check: the hand sheet's key")
    ap.add_argument("--salt", default=None,
                    help="blind, blind2: repeat a draw's salt (by default a random one, kept only in the key)")
    ap.add_argument("--redraw", type=int, default=None, help="blind, blind2: draw sheet N again for a fresh judge")
    ap.add_argument("--json", default=None)
    ap.add_argument("--attribution", default=None, help="score: where the attribution goes")
    ap.add_argument("--next-row-arm", choices=(S, C), default=None,
                    help="score: an override of the arm §6.2's rule is read on, recorded and flagged as one; by "
                         "default it follows the ship arm")
    ap.add_argument("--ship-arm", choices=(S, C), default=None,
                    help="score: an override of the line that ships, recorded and flagged as one; by default it is "
                         "computed (decision 49, amended: C unless significantly below S)")
    ap.add_argument("--hand-n", type=int, default=HAND_N)
    ap.add_argument("--hand-version", default="", help="hand-sheet, hand-check: a suffix for a fresh sheet")
    ap.add_argument("--complement-of", default="", help="hand-sheet: earlier keys whose probes are left out")
    ap.add_argument("--from-run", default="docs/log/a52-dev-run-L0.json", help="estimate: A52's run")
    ap.add_argument("--from-oracle", default="docs/log/a52-dev-run-ceiling-oracle.json", help="estimate: A52's Co")
    return ap


# Every argument that names a file or a prefix of files, read or written: each is refused if it is the sealed set
# (`refuse_sealed`); ``complement_of`` is a comma-separated list of them. `tests/test_a55_eval.py` holds every argument
# of the parser to this list or `VALUE_ARGS`, so a new path argument cannot be added unrefused.
PATH_ARGS = ("out", "runs", "plan", "checkpoint", "worth", "scratch", "labels", "key1", "key2", "hand_key", "json",
             "attribution", "complement_of", "from_run", "from_oracle")
VALUE_ARGS = ("help", "mode", "split", "line", "arms", "c_shape", "device", "seed", "boot", "resume", "retry", "limit",
              "episodes", "ro_cap", "sheet_size", "sheet", "salt", "redraw", "next_row_arm", "ship_arm", "hand_n",
              "hand_version")


def path_values(args) -> list[str]:
    out = []
    for name in PATH_ARGS:
        value = getattr(args, name, None)
        if value:
            out += csv(value) if name == "complement_of" else [str(value)]
    return out


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    for value in path_values(args):
        refuse_sealed(value)
    if args.mode == "run":
        if args.line is None:
            raise SystemExit("--mode run needs --line S or C")
        run(args)
    elif args.mode == "blind":
        blind(args)
    elif args.mode == "label-check":
        if args.sheet is None or not args.labels:
            raise SystemExit("--mode label-check needs --sheet and --labels")
        label_check(args, judge=1)
    elif args.mode == "blind2":
        blind2(args)
    elif args.mode == "label-check2":
        if args.sheet is None or not args.labels:
            raise SystemExit("--mode label-check2 needs --sheet and --labels")
        label_check(args, judge=2)
    elif args.mode == "score":
        score(args)
    elif args.mode == "hand-sheet":
        hand_sheet(args)
    elif args.mode == "hand-check":
        if not args.labels:
            raise SystemExit("--mode hand-check needs --labels")
        hand_check(args)
    elif args.mode == "estimate":
        estimate(args)
    elif args.mode == "plan":
        plan(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
