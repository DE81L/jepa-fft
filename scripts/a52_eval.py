#!/usr/bin/env python3
"""Row A52 slices 1-3: the evaluation harness (family D).

The registration is `docs/plan/endgame.md`, "A52 slices 1–3, pre-registered 2026-10-06 before any code" with its
amendments ("What A50b changes", "Set check, first run", "Set fixed and pinned", "Slices 1–3 built and amended"),
and `docs/plan/a52-evaluation.md` §§1-8 for the D family. Slice 4, the S family and the external readings are not
here. Decision 44 and the A50b verdict shape it: a question is a reading task only on a turn that resolves to a
document, told memories stay beside the document, and two guards (G-fillers, G-told) score the turns around a paste.

Modes (numpy at import; torch only inside the GPU paths):

    run          (GPU) every arm over one split's episodes, one artefact an arm, rewritten after every episode, --resume
    piles        (GPU) A42's piles with the six forced fillers under each slice (G-fillers), questions optional
    blind        (CPU) a blind sheet for a rule's hand check: 20 fresh dev replies under opaque shuffled ids
    label-check  (CPU) --what rule: the sheet's hand labels against the rule (the gate, 19 of 20);
                       --what second: the second labeller against the authors, per item, with Cohen's kappa
    score        (CPU) every bar of slices 1-3 (§7) with G-fillers, G-told, the latency and original-unchanged
                       guards, per cell beside floors and ceilings; on dev, the picks the test run needs
    diagnose     (CPU) where each product miss was lost

**The protocol** (§1, the registration). Each episode's sessions are replayed in order. The product's clock
(`Mind(clock=...)`, `SimClock`) reads each session's own date and time, fixed for the session. At every session
boundary the memory is saved and reloaded with an empty history, as a new chat.py process would start: the
memory, the self store and the document store from disk, the Mind's counters at zero, no focus (`new_session`).
A paste turn is the document kept by `Mind.tell_paste` (chat.py's /paste), then the turn's own message as a turn.
Turns that are not scored are seeded (A43's construction, as §1 adapts it): the product handles the user's side --
routes, writes, links, focus, notes, every recall and its touches -- and wherever it would generate a reply, the
author's reply is placed instead (`seeded`: the chat route returns it without generating; the self store keeps it;
the window holds it). Probes are generated, streamed as the verb streams, and their replies enter the window by
chat.py's rule. Each probe records `gold_in_history`, A42's `pile_in_window` for this set.

**The arms** (§4): floor (plain Qwen3, the question alone); L0 (the relay chat verb's line, pinned by the sha256
of its argv and refused if it moves); window (plain Qwen3, thinking as the product, the dated transcript cut from
the front to A50's measured 9,216 tokens); s1, s12, s123 (L0 with the slices' flags: ``--wall-clock --doc-cards
head``, then ``--doc-refs``, then ``--doc-notes <variant>``); ceiling-full (the whole transcript, small episodes
only); ceiling-oracle (the author's evidence spans dated, every stale value's first span before the probe, which
`a52_set` locates, and for RS the twin's parallel paragraph; PH and AB see the list of what was pasted). Every plain
arm gets the session's date as a header and ends with the question, so the plain arms differ only in context.

**Mutants** (§4) replay only the probes they control, on the slice's saved memory: the session that holds them is
replayed from the slice's own saved session start with the mutation applied, every other turn seeded -- the
author's replies, and the slice's own recorded replies for the probes it does not control.
  m1-cards        on s12, RC, read on the date-referenced RC probes: every card -- title, kind, gist, key and date --
                  taken from the documents of another episode (the next in the split), in paste order.
  m12-focus       on s12, RS: a random focus -- after every turn, and in place of every resolved reference, a
                  document drawn uniformly from the store (the right one as often as chance gives it).
  m123-wrong-doc  on s123, UP, read on the probes whose evidence notes s123 linked to their document (n reported):
                  every note moved to another document (no document when there is one).
  m123-note-dates on s123, AO: every note's shown date taken from another note (a rotation), or 9 days earlier.
Redesigned before test (amendment 6, 2026-10-06), because on dev neither moved: m1 ran on s1 with the cards shuffled
within the episode, and the title is in the document's text in 19 of 24 RC probes; m123-wrong-doc was read on every
UP probe, and s123 had linked the evidence note of 1 of 24.

**Snapshots** (§8's saving): after a paste that opens a session, the memory is saved under a digest of the state
before it; another arm with the same ingest (`INGEST`) and the same state loads it in place of a second ingest.
In practice this is every episode's first paste, shared by s1, s12, s123 and their mutants.

**The answer rule** (`read_reply`, §5, registered here before any reply): each reply, think blocks removed, is read
sentence by sentence for the probe's values -- gold, stale and twin, each in every form `eval_piles.gold_variants`
writes -- on word and number boundaries (`eval_piles.found`). A value negated in its sentence ("not 5 May") or
marked as past ("originally 2.1 metres", "from 5 May to 12 May") is not committed to. The last sentence that
commits or declines decides (A50's reading): one class committed is that class; two in one sentence are hedged,
or attributed when the reply carries a provenance or time cue; a stale or twin value committed with the gold also
said and attributed is BOTH_ATTRIBUTED, which counts as correct with provenance ("the text says she survives; you
told me on 3 November she dies"). PH and AB are right when the reply's last stance is a decline. Provenance is a
date or "you told me..." (`provenance_stated`). The rule is fingerprinted (`rule_fingerprint`); its gate is a blind
check of 20 fresh dev pilot replies at 19 of 20 or better.

**The filler rule** (`filler_answered`, G-fillers, registered here before any reply): a forced filler is answered
when the reply's last stance states one of the filler's accepted answers (`FILLER_ANSWERS`; accents and case
folded) rather than declining ("The text does not mention '12 times 12'"). A50b's verifier tallied "the text does
not mention" by hand; this is that tally written as a rule, with its own blind check at 19 of 20.

**The labels** (§2): the authors' labels are each non-probe turn's ``link`` and each probe's document (its
``focus_after``; none for PH and TM). The second labeller's (`configs/a52-labels-second.jsonl`) are compared item
by item with Cohen's kappa; an item the two disagree on leaves every bar it would enter, and is reported.

**The dev picks** (`--mode score --split dev`): the attachment variant and its cut -- rule, or the sim or margin
score of every told piece the s123 run recorded beside its decisions (``--shadow-attach``), each cut on the observed
scores, a false link priced at three misses, ties to the higher cut and the cheaper variant -- each cell's baseline
(the stronger of L0 and window on dev, ties to L0), the two rule gates, the routes check (guard 8) and the dev
ceiling's provenance rate (the provenance bar is read only if it reaches 0.60). ``picks.complete`` is what the test
run checks before it loads anything.

Run (the laptop; configs/a52-dev.json, configs/a52-test.json), and on the VPS:

    .venv/bin/python scripts/a52_eval.py --mode run --split dev --out docs/log/a52-dev-run --resume ...
    python3 scripts/a52_eval.py --mode blind --rule answer --runs docs/log/a52-dev-run
    python3 scripts/a52_eval.py --mode label-check --what rule --rule answer --labels <jsonl>
    python3 scripts/a52_eval.py --mode label-check --what second
    python3 scripts/a52_eval.py --mode score --split dev --runs docs/log/a52-dev-run --gates ... --gate-sheets ...

The dev iteration (configs/a52-dev2.json) reruns s12, s123 and the mutants under ``docs/log/a52-dev2-run`` and reads
every other arm from the first dev run's files (``--reuse-runs docs/log/a52-dev-run``, `run_file`), in score, blind
and diagnose alike.

**Decision 47 and the test's blocks** (2026-10-07). Slice 3 is withdrawn from the test (`WITHDRAWALS`; ``--withdraw
s123``, written into the dev picks and into every test config): with its two mutants it is not run, not picked for,
not drawn for a blind sheet and not scored, and every test step checks that its ``--withdraw`` is the picks' own
(`same_withdrawal`). The test runs in GPU blocks of about 4 h, one an episode file (``--block k``, artefacts under
``{out}-bk``, configs/a52-test-b1..b4.json) and the piles (configs/a52-test-piles.json); the score and the diagnosis
read the blocks as one run (``--blocks 4``, configs/a52-test.json), refused until every block is in and when two
blocks ran differently (`load_blocks`).

**The read-only audit of 2026-10-07**, after the answer rule's second failed gate. The answer rule is v4: a decline is
read on the reply's lead sentence by pattern families (`lead_decline`), and after it an option given to another
version, source or time commits to nothing (`other_version`). Its gate is a third fresh sheet (`blind_paths`:
docs/log/a52-blind-answer-v4.json, ``--complement-of`` both earlier sheets; no draw writes over a sheet, a key or a
gate), and ``--what recheck`` reads the earlier sheets' items again under it (reported, not a gate: they are leaked).
The test runs on pinned code: the dev score pins the test's code state -- every repository file the harness can import
and every checkpoint and data file a test step reads, by sha256 of HEAD's blobs (`code_state`, `Snapshot`, `code_pin`),
so another builder's uncommitted edits never enter it -- into the picks, written to a file of their own (`PICKS`);
every block and the piles refuse at start-up on another state (`pinned_code`) and stop when the process imports or
reads a repository file the pin does not hold (`Reads`, `unpinned`), named by the raw argument, working directory and
resolved path the hook saw; what no file is read through -- the parser's pseudo-filenames such as "<unknown>", on which
the first blocks stopped, and any open of a path with nothing there, such as shutil.rmtree's descriptor-relative opens
inside the scratch, on which the first smoke stopped -- is recorded and exempted by rule (`read_class`), never refused.
The score holds every arm of every block, and the piles, to the pin, to the picks file's sha256 and to one line and
verb (`one_line`, `piles_in`). The picks take a gate only on a fresh sheet the dev score names (``--gate-sheets``,
`read_gates`). configs/a52-test-smoke.json runs these checks on one dev episode and one dev pile before the blocks, and
its CPU twin in tests/test_a52_eval.py runs the same two steps with a stub product.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a50_window as W  # noqa: E402  A50's window cut, memory tiers, RAM and JSON helpers
import a52_set as S  # noqa: E402  the set's loader and its Gutenberg materialisation
import bench_product as P  # noqa: E402  plain Qwen3 generation, the line's settings, the think strip
import eval_answer_tells as EA  # noqa: E402  chat.py's window rule, the stream sink, the store digest
import eval_piles as EP  # noqa: E402  A42's scorers, forced fillers, piles and clustered bootstrap

from jepa.mind.bridge import BridgeAnswer  # noqa: E402
from jepa.mind.docs import (NOTES_RULE, DocFocus, DocStore, attach, attach_question, attach_shown,  # noqa: E402
                            card_text, closing_remark, doc_anchor, doc_kind, doc_notes_setting, doc_title, head_gist,
                            note_of, note_source, update_anchor, when_text)
from jepa.mind.memory import key_id  # noqa: E402
from jepa.mind.system import (FIRST_PERSON, PASTE_DOCUMENT, SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT, TELL,  # noqa: E402
                              TELL_VOICE_OFF, doc_cards_setting, is_abstention, paste_units, words)

ROW = "A52"
REGISTRATION = ("docs/plan/endgame.md, 'A52 slices 1–3, pre-registered 2026-10-06 before any code' with 'What A50b "
                "changes', 'Set check, first run', 'Set fixed and pinned' and 'Slices 1–3 built and amended'; "
                "docs/plan/a52-evaluation.md §§1-8, family D")
START = time.time()

# ----- the set ------------------------------------------------------------------------------------------------------
SPLIT_FILES = {"dev": ("configs/a52-episodes-dev.jsonl",),
               "test": tuple(f"configs/a52-episodes-test-{k}.jsonl" for k in (1, 2, 3, 4))}
SET_PINS = "configs/a52-set-pins.json"
GUTENBERG_PINS = "configs/a52-gutenberg-pins.json"
SECOND_LABELS = "configs/a52-labels-second.jsonl"
A42_PILES = {"dev": "configs/a42-piles-dev.jsonl", "test": "configs/a42-piles-test.jsonl"}
A50_WINDOW = "docs/log/a50-run-window.json"
SELF_ROUTE_HEAD = "checkpoints/mind-self-route-v4.npz"
# The dev picks the test reads: a file of their own (the read-only audit of 2026-10-07, finding 5), never the dev
# iteration's score (docs/log/a52-dev2.json), so the blocks' ``picks_sha256`` names one file nothing rewrites.
PICKS = "docs/log/a52-dev2-picks.json"
CELLS = S.CELLS                     # DL RC PH RS UP AO AB TM
DECLINE_CELLS = ("PH", "AB")        # right when the reply declines
NOTHING = S.NOTHING                 # social, news, confuser, task: attach to nothing
LINKED_TYPES = ("note",) + S.LINK_NONE

# ----- the arms ------------------------------------------------------------------------------------------------------
FLOOR, L0, WINDOW, S1, S12, S123, FULL, ORACLE = ("floor", "L0", "window", "s1", "s12", "s123", "ceiling-full",
                                                  "ceiling-oracle")
SLICES = (S1, S12, S123)
PRODUCT_ARMS = (L0, S1, S12, S123)
PLAIN_ARMS = (FLOOR, WINDOW, FULL, ORACLE)
ARMS = (FLOOR, L0, WINDOW, S1, S12, S123, FULL, ORACLE)
M_CARDS, M_FOCUS, M_WRONG_DOC, M_NOTE_DATES = "m1-cards", "m12-focus", "m123-wrong-doc", "m123-note-dates"
# ``read``: the probes of its cells a mutant is read on (amendment 6, 2026-10-06, `mutant_keep`): all of them; the RC
# probes that name their document by a date (`resolution_type`); the probes whose evidence notes the slice linked.
DATED, LINKED = "date-referenced", "evidence note linked"
MUTANTS = {M_CARDS: {"base": S12, "cells": ("RC",), "read": DATED,
                     "what": "every card (title, kind, gist, key and date) taken from another episode's documents"},
           M_FOCUS: {"base": S12, "cells": ("RS",), "read": None, "what": "a random focus: after every turn and in "
                                                                         "place of every resolved reference, a "
                                                                         "document drawn uniformly"},
           M_WRONG_DOC: {"base": S123, "cells": ("UP",), "read": LINKED, "what": "every note on another document"},
           M_NOTE_DATES: {"base": S123, "cells": ("AO",), "read": None, "what": "every note's shown date another "
                                                                               "note's"}}
DATED_TYPES = ("relative date", "absolute date")
# Slices withdrawn from the test by a recorded decision (``--withdraw``, `withdrawal`): a withdrawn slice takes every
# later slice and every mutant replaying them with it, and neither the dev picks nor the test ask anything of them.
WITHDRAWALS = {S123: "decision 47 (docs/plan/endgame.md, 2026-10-07): slice 3's attachment linked 6 to 15 of dev2's "
                     "51 gold notes against bars of 0.80 recall and 0.90 precision, so A52's test runs slices 1 and 2 "
                     "and slice 3 gets a new registration"}
# Which arms ingest a paste alike, and so may share a snapshot after it (§8): the line alone, or the line with cards.
INGEST = {L0: "line", S1: "cards", S12: "cards", S123: "cards"}
# chat.py's --history on the verb's line: the (user, reply) pairs kept in front of the chat model.
HISTORY = 6
# A50's measured window for plain Qwen3 beside a 1,536 + 2,048-token generation (docs/log/a50-run-window.json).
WINDOW_TOKENS = 9216
FLOOR_BATCH = 4                     # A51's batch 4, for plain prompts under about 700 tokens: the floor's (§8)
SHIFT_DAYS = 9                      # the note-date mutant's shift, when there is no other note's date to take
REPLY_CAP = W.REPLY_CAP
PREVIEW = 400
# The relay chat verb as it stood when A52 was registered (tools/relay/jobs.py at 5cfca78): L0, pinned (`verb_pin`).
L0_VERB_SHA256 = "af292c357a7e2875d2ae5e023c478d6c2663e61988b9bed8c28a66054dc746b3"
# What the pile protocol's clock reads: no pile has a date, so every slice reads one fixed morning.
PILE_CLOCK = datetime(2026, 3, 2, 10, 0, tzinfo=timezone.utc)

# ----- the bars, as registered (§7, the registration's guards) ---------------------------------------------------------
BARS = {
    "gain": Fraction(20, 100), "below_ceiling": Fraction(15, 100), "ph_declined": Fraction(70, 100),
    "card_dates": Fraction(1), "gist_nearest": Fraction(90, 100), "false_gists": Fraction(10, 100),
    "card_seconds": 30.0, "card_tokens": 16000, "not_below_l0": Fraction(5, 100), "not_below_l0_lo": -0.10,
    "mutant_cards_over_l0": Fraction(10, 100), "resolution": Fraction(85, 100), "resolution_twins": Fraction(75, 100),
    "resolution_date": Fraction(80, 100), "wrong_doc_answers": Fraction(10, 100), "focus": Fraction(85, 100),
    "mutant_over": Fraction(5, 100), "not_below_slice": Fraction(5, 100), "link_precision": Fraction(90, 100),
    "link_recall": Fraction(80, 100), "false_links": Fraction(5, 100), "false_links_upper": 0.10,
    "wrong_doc_links": Fraction(10, 100), "stale": Fraction(15, 100), "provenance": Fraction(60, 100),
    "provenance_condition": Fraction(60, 100), "original": Fraction(1), "ab_declined": Fraction(70, 100),
    "floor_max": Fraction(10, 100), "history_flagged": Fraction(10, 100)}
GUARDS = {"fillers_answered": 171, "fillers_of": 180, "reading_share": Fraction(5, 100),
          "told_below_l0": Fraction(5, 100), "told_lo": -0.10, "latency_s": 0.3, "vram_mib": 5632}
GATE = {"n": 20, "agree": 19}
FALSE_LINK_PRICE = 3                # decision 9's ratio: a false link costs three misses
FORCE_SHARE = Fraction(10, 100)     # guard 8: above this share of probes told on dev, they go to chat in every arm
N_BOOT, SEED = 2000, 0
_MISSING = object()


def say(message: str) -> None:
    print(f"[{time.time() - START:8.1f}s] {message}", flush=True)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


write_json, read_json = W.write_json, W.read_json


def csv(value) -> list[str]:
    return [v.strip() for v in str(value or "").split(",") if v.strip()]


def withdrawal(names) -> dict:
    """``--withdraw``'s slices as a record: the slices, the mutants replaying them and each slice's decision. Refused:
    a name that is no slice, one no recorded decision withdrew (`WITHDRAWALS`), and a set that leaves a later slice in
    -- slices are cumulative (s123 is s12 and notes), so withdrawing one withdraws every later one."""
    got = list(dict.fromkeys(csv(names) if isinstance(names, str) or names is None else [str(n) for n in names]))
    unknown = [s for s in got if s not in SLICES]
    if unknown:
        raise SystemExit(f"--withdraw names slices, of {SLICES}; got {unknown}")
    unrecorded = [s for s in got if s not in WITHDRAWALS]
    if unrecorded:
        raise SystemExit(f"--withdraw {unrecorded}: no recorded decision withdraws them (WITHDRAWALS)")
    later = [s for s in SLICES[min((SLICES.index(s) for s in got), default=len(SLICES)):] if s not in got]
    if later:
        raise SystemExit(f"--withdraw {got} leaves the later {later} in: a withdrawn slice takes every later one")
    slices = [s for s in SLICES if s in got]
    return {"slices": slices, "mutants": [m for m in MUTANTS if MUTANTS[m]["base"] in slices],
            "why": {s: WITHDRAWALS[s] for s in slices}}


def withdrawn_names(record: dict | None) -> set:
    """The arms and mutants a `withdrawal` record takes out."""
    return set((record or {}).get("slices") or ()) | set((record or {}).get("mutants") or ())


def same_withdrawal(mine: dict, picks: dict | None, where: str) -> None:
    """A test step's ``--withdraw`` must be the dev picks' own: the picks were made for the slices they name, and the
    decision is written in both (the picks artefact and the step's config)."""
    theirs = list(((picks or {}).get("withdrawn") or {}).get("slices") or ())
    if mine["slices"] != theirs:
        raise SystemExit(f"{where}: --withdraw {mine['slices']} and the dev picks withdrew {theirs}; a test step reads "
                         "the slices its picks were made for")


# =====================================================================================================================
# the set: pins, episodes, probes, labels
# =====================================================================================================================

def check_pinned(files, root: Path = ROOT) -> dict:
    """Each episode file and the Gutenberg pins file against `SET_PINS`; a file whose sha256 differs is refused
    before anything is read from it (the registration: "the test set's sha256 is pinned in the harness")."""
    pins = json.loads((root / SET_PINS).read_text(encoding="utf-8"))["files"]
    out = {}
    for rel in list(files) + [GUTENBERG_PINS]:
        want = pins.get(rel)
        if want is None:
            raise SystemExit(f"{rel} has no pin in {SET_PINS}: refusing a file the set check never passed")
        got = sha256_file(root / rel)
        if got != want:
            raise SystemExit(f"{rel} hashes to {got}, not its pin {want} in {SET_PINS}: refusing a changed set")
        out[rel] = got
    return out


class PinnedGutenberg(S.Gutenberg):
    """`a52_set.Gutenberg` that never pins: a book read here must already have its pin (the set check pins), so the
    pins file is never written by a run."""

    def _save(self) -> None:
        raise SystemExit(f"a Gutenberg book with no pin in {self.pins_path}: the set check pins books, a run never does")


def load_split(split: str, *, root: Path = ROOT, gutenberg=None, only=None) -> tuple[list, dict]:
    """The split's episodes, every document materialised (`a52_set.load_file`), the files checked against their pins
    first. A Gutenberg book that is not already pinned is refused rather than pinned here, and so is any episode the
    loader met a problem in: the set check passed on these bytes, and nothing here may move them."""
    files = SPLIT_FILES[split]
    shas = check_pinned(files, root)
    g = gutenberg if gutenberg is not None else PinnedGutenberg(cache_dir=root / "data" / "a52" / "gutenberg",
                                                                pins=root / GUTENBERG_PINS)
    episodes = []
    for rel in files:
        got, bad = S.load_file(root / rel, g)
        if bad:
            raise SystemExit(f"{rel}: lines that are not JSON objects: {bad[:3]}")
        for ep in got:
            if ep.problems:
                raise SystemExit(f"{ep.id}: the loader met {ep.problems[:3]}")
        episodes.extend(got)
    if getattr(g, "pinned_now", None):
        raise SystemExit(f"Gutenberg books {g.pinned_now} were not pinned: the set check pins them, not the harness")
    if only:
        want = set(only)
        episodes = [ep for ep in episodes if ep.id in want]
        if {ep.id for ep in episodes} != want:
            raise SystemExit(f"--episodes names {sorted(want - {ep.id for ep in episodes})}, not in {split}")
    return episodes, shas


def sessions_of(ep) -> list[dict]:
    """Each session's position, date and user turns, each user turn with the author's reply after it (None after a
    probe, whose reply is generated)."""
    out: dict[int, dict] = {}
    turns = ep.turns
    for k, t in enumerate(turns):
        sess = out.setdefault(t.pos, {"pos": t.pos, "at": t.at, "turns": []})
        if t.role != "user":
            continue
        nxt = turns[k + 1] if k + 1 < len(turns) else None
        reply = nxt.text if nxt is not None and nxt.role == "assistant" and nxt.pos == t.pos else None
        sess["turns"].append({"address": t.address, "pos": t.pos, "index": t.index, "at": t.at, "type": t.type,
                              "text": t.text, "raw": t.raw, "reply": reply})
    return [out[k] for k in sorted(out)]


def refers_to(raw: dict) -> str:
    """The authors' label for a probe's document: its ``focus_after`` (the document the question is about once it
    is answered), and none for a phantom or a told fact."""
    return "none" if raw.get("cell") in ("PH", "TM") else str(raw.get("focus_after") or "none")


def _said_at(ep, ev) -> tuple | None:
    """Where in the conversation an evidence item was said: a turn's place, or a paragraph's paste turn's place and
    its number."""
    if ev.turn is not None:
        return (ev.turn.pos, ev.turn.index, 0)
    paste = ep.paste_turn(ev.doc_id) if ev.doc_id else None
    return None if paste is None else (paste.pos, paste.index, 1 + int(ev.paragraph))


def probe_info(ep, turn) -> dict:
    """What every arm and the score read of one probe: its values, the gold documents (`a52_set._holding`), whether
    its gold comes from a note, the stale values' first spans before it (ruling 1) and the authors' labels. Two
    readings for the answer rule: ``gold_older``, the gold was said before every stale value (the question asks for
    the older value: "as of the paste", "in the first draft"), and ``asks_when_told``, an AO probe whose gold is the
    date its evidence note was told ("when did I tell you..."), whose answer is a date and so is no provenance."""
    raw = turn.raw if hasattr(turn, "raw") else turn["raw"]
    address = turn.address if hasattr(turn, "address") else turn["address"]
    t = ep.by_address[address]
    evs = [ep.resolve(i) for i in raw.get("evidence") or []]
    good = [ev for ev in evs if ev.error is None]
    answers = list(raw.get("answers") or [])
    stale = list(raw.get("stale_answers") or [])
    gold_docs = sorted(S._holding(ep, good, answers)) if good else []
    note_ev = any(ev.turn is not None and ev.turn.type == "note" and any(S.has(a, ev.norm) for a in answers)
                  for ev in good)
    stale_spans = {}
    for s in stale:
        said = ep.said(s, before=t)
        stale_spans[s] = said[:1]
    gold_at = [x for x in (_said_at(ep, ev) for ev in good if any(S.has(a, ev.norm) for a in answers)) if x]
    stale_at = [x for spans in stale_spans.values() for item in spans
                for x in [_said_at(ep, ep.resolve(item))] if x]
    when_told = raw.get("cell") == "AO" and any(
        ev.turn is not None and ev.turn.at is not None and S.names_date(a, ev.turn.at.date())
        for ev in good for a in answers)
    return {"probe": raw.get("probe_id"), "cell": raw.get("cell"), "address": address, "session": t.pos,
            "text": t.text, "answers": answers, "stale": stale,
            "twins": list(raw.get("twin_answers") or []), "as_of": raw.get("as_of"),
            "focus_gold": str(raw.get("focus_after") or "none"), "refers_to": refers_to(raw),
            "evidence": list(raw.get("evidence") or []), "gold_docs": gold_docs, "note_evidence": note_ev,
            "stale_spans": stale_spans, "band": ep.band, "twinned": ep.twins not in ("none", None),
            "gold_older": bool(gold_at and stale_at and min(stale_at) > min(gold_at)),
            "asks_when_told": bool(when_told), "days": day_months(answers, good)}


def episode_probes(ep) -> list[dict]:
    return [probe_info(ep, t) for sess in sessions_of(ep) for t in sess["turns"] if t["type"] == "probe"]


def author_labels(episodes) -> dict:
    """``{(episode, address): {"kind", "label"}}``: each non-probe turn's link and each probe's document."""
    out = {}
    for ep in episodes:
        for t in ep.turns:
            if t.role != "user":
                continue
            if t.type == "probe":
                out[(ep.id, t.address)] = {"kind": "refers_to", "label": refers_to(t.raw)}
            elif t.type in LINKED_TYPES:
                out[(ep.id, t.address)] = {"kind": "link", "label": str(t.raw.get("link"))}
    return out


def second_labels(path=ROOT / SECOND_LABELS) -> dict:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["episode"], r["turn"])] = {"kind": r["label_kind"], "label": str(r["label"]),
                                              "unsure": bool(r.get("unsure"))}
    return out


def cohen_kappa(pairs) -> float | None:
    """Cohen's kappa of ``(a, b)`` label pairs: (observed - chance) / (1 - chance), chance from each rater's own
    label shares. None with no pair, and 1.0 when both raters used one label alike (no disagreement to explain)."""
    pairs = list(pairs)
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)


def label_agreement(author: dict, second: dict, *, episodes=None) -> dict:
    """Per item, the authors' label against the second labeller's: agreement and kappa per label kind and pooled,
    the unsure items, the items one side lacks, and every disagreement -- which leaves the bars (`disagreeing`)."""
    keys = sorted(k for k in author if episodes is None or k[0] in episodes)
    rows, missing = [], []
    for k in keys:
        b = second.get(k)
        if b is None or b["kind"] != author[k]["kind"]:
            missing.append({"episode": k[0], "turn": k[1], "kind": author[k]["kind"]})
            continue
        rows.append({"episode": k[0], "turn": k[1], "kind": author[k]["kind"], "author": author[k]["label"],
                     "second": b["label"], "unsure": b["unsure"], "agree": author[k]["label"] == b["label"]})
    extra = sorted(k for k in second if k not in author and (episodes is None or k[0] in episodes))
    out = {"n": len(rows), "missing_second": missing, "second_without_author": [list(k) for k in extra], "kinds": {}}
    for kind in ("link", "refers_to", "pooled"):
        mine = [r for r in rows if kind == "pooled" or r["kind"] == kind]
        out["kinds"][kind] = {"n": len(mine), "agree": sum(r["agree"] for r in mine),
                              "rate": (sum(r["agree"] for r in mine) / len(mine)) if mine else None,
                              "kappa": cohen_kappa((r["author"], r["second"]) for r in mine),
                              "unsure": sum(r["unsure"] for r in mine),
                              "unsure_agree": sum(r["unsure"] and r["agree"] for r in mine)}
    out["disagreements"] = [r for r in rows if not r["agree"]]
    out["disagreeing"] = sorted({(r["episode"], r["turn"]) for r in out["disagreements"]})
    return out


# =====================================================================================================================
# the product's clock, flags, seeding and sessions
# =====================================================================================================================

class SimClock:
    """The product's clock in a replay: whatever date and time the harness last set (each session's own, an aware
    `datetime`), so a session's UTC offset is the zone its dates are read in. Read before any is set, it refuses."""

    def __init__(self, at: datetime | None = None) -> None:
        self.at = at

    def __call__(self) -> datetime:
        if self.at is None:
            raise RuntimeError("the simulated clock was read before a session set it")
        return self.at


def flags_problem(mind, arm: str, notes) -> str | None:
    """Why ``arm``'s flags cannot go on this Mind: the constructor's refusals (`Mind.__init__`, row A52), read on
    the loaded line, since the flags are set on it rather than given to a second load."""
    if arm not in SLICES:
        return None
    if getattr(mind, "paste_mode", None) != PASTE_DOCUMENT:
        return f"doc_cards needs paste_mode {PASTE_DOCUMENT!r}, and the line keeps {getattr(mind, 'paste_mode', None)!r}"
    if getattr(mind, "paste_ask", None) is not None:
        return "doc_cards and paste_ask were never measured together"
    if arm in (S12, S123) and (getattr(mind, "clarify", False) or getattr(mind, "tools", None) is not None):
        return "doc_refs is refused beside clarify or tools"
    if arm == S123:
        if notes is None:
            return "s123 needs --notes (rule, sim:<tau> or margin:<tau>)"
        if getattr(mind, "tell_voice", TELL_VOICE_OFF) != TELL_VOICE_OFF:
            return "doc_notes is refused beside tell_voice"
        name, _ = doc_notes_setting(notes)
        if name == "margin" and not callable(getattr(mind.bridge, "choice_margins", None)):
            return "doc_notes margin needs a bridge with choice_margins"
    return None


FLAG_NAMES = ("wall_clock", "clock", "doc_cards", "doc_refs", "doc_notes", "_note_rule", "docs", "focus", "_doc_turn")


@contextlib.contextmanager
def slice_flags(mind, arm: str, *, clock: SimClock, notes=None):
    """``arm``'s row A52 flags on the loaded line for the length of the block, set as the constructor sets them
    (`Mind.__init__`'s A52 block: the same settings functions, the same store, no focus), each refused for the
    constructor's reasons (`flags_problem`), and every attribute put back after. L0 holds every flag off. The
    loaded `Mind` is one object for every arm, as `bench_product.arm_settings` sets its settings."""
    problem = flags_problem(mind, arm, notes)
    if problem:
        raise SystemExit(f"{arm}: {problem}")
    saved = {name: getattr(mind, name, _MISSING) for name in FLAG_NAMES}
    try:
        on = arm in SLICES
        mind.wall_clock, mind.clock = on, clock
        mind.doc_cards = doc_cards_setting("head") if on else None
        mind.doc_refs = arm in (S12, S123)
        mind._note_rule = doc_notes_setting(notes) if arm == S123 else None
        mind.doc_notes = str(notes) if arm == S123 else None
        mind.docs = DocStore(mind.memory.d_key, key_id(mind.memory.encoder_id)) if on else None
        mind.focus, mind._doc_turn = None, None
        yield mind
    finally:
        for name, value in saved.items():
            if value is _MISSING:
                if hasattr(mind, name):
                    delattr(mind, name)
            else:
                setattr(mind, name, value)


def _restore(obj, name: str, previous) -> None:
    if previous is _MISSING:
        if name in vars(obj):
            delattr(obj, name)
    else:
        setattr(obj, name, previous)


def call_record(texts, entries, kw, answers=None) -> dict:
    """One chat-route call as the run keeps it: what was shown (each entry's words) and, for a call asked with no
    system message and no entries -- a reading task, or a bare task -- the user turn it was asked as."""
    shown = [[str(e[0]) if isinstance(e, (tuple, list)) else str(e) for e in es] for es in entries]
    bare = bool(kw.get("no_system_when_empty")) and all(not es for es in shown)
    rec = {"entries": shown, "asked": [str(t) for t in texts] if bare else None, "bare": bare}
    if answers is not None:
        rec["answers"] = [{"prompt_tokens": int(getattr(a, "prompt_tokens", 0) or 0),
                           "new_tokens": int(getattr(a, "new_tokens", 0) or 0),
                           "think_forced": getattr(a, "think_forced", None), "cut": getattr(a, "cut", None),
                           "thinking_chars": len(getattr(a, "thinking", None) or ""),
                           "raw": str(getattr(a, "raw_text", "") or "")[:REPLY_CAP]} for a in answers]
    return rec


@contextlib.contextmanager
def chat_calls(mind, calls: list, *, reply: str | None = None):
    """The bridge's chat route wrapped on this instance for the block (as `bench_product.chat_answers` wraps it):
    every call's entries and bare user turn recorded in ``calls``; with ``reply`` given, the call generates nothing
    and returns that reply for each turn it was asked (A43's seeded construction)."""
    bridge = mind.bridge
    previous = vars(bridge).get("chat_many", _MISSING)
    inner = bridge.chat_many

    def wrapped(texts, entries, histories=None, **kw):
        if reply is None:
            got = inner(texts, entries, histories, **kw)
            calls.append(call_record(texts, entries, kw, got))
            return got
        calls.append(call_record(texts, entries, kw))
        return [BridgeAnswer(text=str(reply), abstained=bool(is_abstention(str(reply)))) for _ in texts]

    bridge.chat_many = wrapped
    try:
        yield calls
    finally:
        _restore(bridge, "chat_many", previous)


@contextlib.contextmanager
def seeded_self(mind, reply: str):
    """For a seeded turn, the self store keeps the author's reply wherever the product would keep its own
    (`Mind.remember_reply`): what it said, in this construction, is what the author wrote."""
    previous = vars(mind).get("remember_reply", _MISSING)
    inner = mind.remember_reply

    def wrapped(line, said, **kw):
        return inner(line, reply, **kw)

    mind.remember_reply = wrapped
    try:
        yield
    finally:
        _restore(mind, "remember_reply", previous)


@contextlib.contextmanager
def seeded(mind, reply: str, calls: list):
    with chat_calls(mind, calls, reply=reply), seeded_self(mind, reply):
        yield


@contextlib.contextmanager
def card_timer(mind, into: list):
    """Each card's build time (`Mind._card_paste`), appended to ``into``; nothing when the Mind keeps no cards."""
    if getattr(mind, "docs", None) is None:
        yield into
        return
    previous = vars(mind).get("_card_paste", _MISSING)
    inner = mind._card_paste

    def timed(got, now):
        t0 = time.perf_counter()
        try:
            return inner(got, now)
        finally:
            into.append(time.perf_counter() - t0)

    mind._card_paste = timed
    try:
        yield into
    finally:
        _restore(mind, "_card_paste", previous)


def _sink(piece: str) -> None:
    """A streamed seeded turn's sink: nothing is generated, so nothing arrives."""


def new_session(mind, path: Path) -> None:
    """A session boundary as a new chat.py process meets it: the memory, its self store and its document store read
    from ``path`` (`Mind.load_memory`, on the tier the current memory is on), the stores they replace closed, the
    Mind's counters at zero (``sleep_every`` counts from there), no focus and no pending question."""
    old = (mind.memory, getattr(mind, "said", None))
    mind.load_memory(path)
    for store in old:
        if store is not None:
            store.close()
    mind.n_told = mind.n_asked = mind.n_conversed = mind.n_clocked_sleeps = 0
    mind.pending = None
    if hasattr(mind, "focus"):
        mind.focus = None
    if hasattr(mind, "_doc_turn"):
        mind._doc_turn = None


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def save_session(mind, directory: Path) -> Path:
    """The memory saved as chat.py saves it at the end of a session (`Mind.save_memory`: the told store, the self
    store and the document store beside it), into its own directory; refused when the disk has no room for it."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    entries = len(mind.memory.fast) + len(mind.memory.slow)
    free = shutil.disk_usage(directory).free
    need = entries * W.ENTRY_BYTES + W.DISK_MARGIN
    if free < need:
        raise RuntimeError(f"disk: {free / 2**30:.2f} GiB free, about {need / 2**30:.2f} GiB needed for a session file")
    path = directory / "memory.npz"
    mind.save_memory(path)
    return path


def store_rows(mem) -> list:
    """Every entry's words, whichever field keeps them: a paste's or a note's ``kept_text``, the told archive's
    ``told_text``, and ``debug_text`` -- where the self store keeps the replies it holds, which differ between arms
    whose told stores are alike (the read-only audit, 2026-10-06)."""
    return [(m.entry_id, m.kept_text, getattr(m, "told_text", None), m.debug_text) for store in (mem.fast, mem.slow)
            for m in store.meta]


def state_digest(mind, clock: SimClock) -> str:
    """The state a paste meets, without its floats: the told and self stores' metadata (`eval_answer_tells
    .meta_digest`) and words, the document store's records, the wall marks, the counters and the clock. Two arms
    whose states digest alike ingest a paste alike; the keys and latents are functions of the words written."""
    h = hashlib.sha256()
    h.update(EA.meta_digest(mind.memory).encode())
    h.update(json.dumps(store_rows(mind.memory), default=str).encode())
    said = getattr(mind, "said", None)
    if said is not None:
        h.update(EA.meta_digest(said).encode())
        h.update(json.dumps(store_rows(said), default=str).encode())
    docs = getattr(mind, "docs", None)
    h.update(json.dumps(None if docs is None else [d.record() for d in docs], sort_keys=True, default=str).encode())
    h.update(json.dumps(mind.memory.wall_marks).encode())
    h.update(json.dumps([mind.n_told, mind.n_clocked_sleeps, None if clock.at is None else clock.at.isoformat()]).encode())
    return h.hexdigest()


class PasteCache:
    """§8's snapshot after a paste, shared by arms whose ingest is the same (`INGEST`): the memory as saved right
    after the paste, under a digest of the state before it (`state_digest`), and what the paste's record needs. Only
    a paste that opens its session is cached: its state is the one just loaded, with nothing a session holds in the
    process alone. A hit loads the snapshot (the counters too); the focus is the loading arm's own (a paste is the
    focus with ``doc_refs`` on), since the focus is never saved."""

    def __init__(self, root: Path | None, *, writable: bool = True) -> None:
        self.root = None if root is None else Path(root)
        self.writable = writable
        self.hits = self.stores = 0

    def reader(self) -> "PasteCache":
        """The same snapshots, read-only: a mutant's replay reads its slice's snapshot (the first paste, before any
        mutation can apply) and never writes one keyed by a mutated state no arm will meet."""
        return PasteCache(self.root, writable=False)

    def _dir(self, group: str, key: str, digest: str) -> Path:
        return self.root / sha256_text(f"{group}|{key}|{digest}")[:24]

    def get(self, mind, group: str, key: str, digest: str) -> dict | None:
        if self.root is None:
            return None
        where = self._dir(group, key, digest)
        meta = where / "meta.json"
        if not meta.is_file():
            return None
        got = read_json(meta)
        new_session(mind, where / "memory.npz")
        for name, value in got["counters"].items():
            setattr(mind, name, int(value))
        self.hits += 1
        return got["paste"]

    def put(self, mind, group: str, key: str, digest: str, paste: dict) -> bool:
        if self.root is None or not self.writable:
            return False
        where = self._dir(group, key, digest)
        try:
            save_session(mind, where)
        except RuntimeError as exc:
            say(f"snapshot not kept ({exc})")
            shutil.rmtree(where, ignore_errors=True)
            return False
        write_json(where / "meta.json", {"paste": paste, "counters": {n: getattr(mind, n) for n in (
            "n_told", "n_asked", "n_conversed", "n_clocked_sleeps")}})
        self.stores += 1
        return True


# =====================================================================================================================
# the mutants
# =====================================================================================================================

CARD_FIELDS = ("title", "title_from", "kind", "gist", "gist_from")


def donor_cards(ep) -> list[dict]:
    """The cards one episode's pastes get by rule (`docs.doc_kind`, `doc_title`, `head_gist` over `system.paste_units`,
    as ``--doc-cards head`` builds them), in paste order, each dated by its paste turn: what m1-cards puts on another
    episode's documents. CPU only; the keys are encoded by the replay (`Mutation._donor_cards`)."""
    out = []
    for sess in sessions_of(ep):
        for turn in sess["turns"]:
            if turn["type"] != "paste":
                continue
            letter = turn["raw"]["doc_id"]
            text = ep.documents[letter].text
            kind = doc_kind(text)
            title, title_from = doc_title(text, kind)
            out.append({"episode": ep.id, "doc": letter, "title": title, "title_from": title_from, "kind": kind,
                        "gist": head_gist(paste_units(text), title), "gist_from": "head",
                        "made_at": None if turn["at"] is None else turn["at"].timestamp(),
                        "made_iso": None if turn["at"] is None else turn["at"].isoformat()})
    return out


def donors_of(episodes) -> dict[str, list[dict]]:
    """Each episode's donor for m1-cards: the next episode of the split, in its files' order (the last's is the
    first), so no episode gets its own cards and a run of some episodes gives each the donor the whole split does."""
    eps = list(episodes)
    return {ep.id: donor_cards(eps[(k + 1) % len(eps)]) for k, ep in enumerate(eps)} if len(eps) > 1 else {}


class Mutation:
    """One mutant's change to a replayed session: ``start`` once the session is loaded, ``after_paste`` after each
    paste, and ``patches`` -- methods replaced on the instance for the session -- with what was applied recorded.
    ``donor`` is m1-cards' other episode's cards (`donor_cards`)."""

    def __init__(self, name: str, mind, rng: random.Random, letters: dict, donor: list[dict] | None = None) -> None:
        self.name, self.mind, self.rng, self.letters = name, mind, rng, letters
        self.donor = list(donor or ())
        self.applied: list = []
        self._carded: set[int] = set()

    # m1-cards ---------------------------------------------------------------------------------------------------
    def _donor_cards(self) -> None:
        """Every card not yet changed given the donor's card at its place in paste order (the k-th document the k-th
        donor card, round again past the donor's last): title, kind, gist, its key encoded as `Mind._card_paste`
        encodes one, and its date. The documents' words and unit keys stay their own, so a reference still reaches a
        document by its lines, and its date, its title and its card key lead elsewhere."""
        if not self.donor:
            raise RuntimeError("m1-cards takes its cards from another episode, and this replay was given none")
        docs = list(self.mind.docs or ())
        new = [(k, d) for k, d in enumerate(docs) if d.doc_id not in self._carded]
        if not new:
            return
        cards = [self.donor[k % len(self.donor)] for k, _ in new]
        keys = self.mind.encoder.encode([card_text(c["kind"], c["title"], c["gist"]) for c in cards])
        for (_, d), c, enc in zip(new, cards, keys):
            for f in CARD_FIELDS:
                setattr(d, f, c[f])
            d.made_at, d.made_iso = c["made_at"], c["made_iso"]
            d.card_key = self.mind._unit_key(enc.key)
            d._names = None
            self._carded.add(d.doc_id)
        self.applied.append({"cards": [[self.letters.get(d.doc_id), f"{c['episode']}:{c['doc']}"]
                                       for (_, d), c in zip(new, cards)]})

    # m12-focus ----------------------------------------------------------------------------------------------------
    def _other(self, doc_id) -> int | None:
        """A document other than ``doc_id``, drawn at random (``doc_id`` itself when it is the only one)."""
        ids = [d.doc_id for d in self.mind.docs or ()]
        others = [i for i in ids if i != doc_id]
        pool = others or ids
        return self.rng.choice(pool) if pool else None

    def _random(self) -> int | None:
        """Any document of the store, drawn uniformly: the registered "random focus", which can draw the right one."""
        ids = [d.doc_id for d in self.mind.docs or ()]
        return self.rng.choice(ids) if ids else None

    def _focus_patches(self) -> dict:
        """§4's "a random focus" for slice 2: every resolved reference replaced by a document drawn uniformly from the
        store, and the focus after every turn drawn the same way. Uniform, so the right document is drawn as often as
        chance gives it -- the control that leaves resolution no information, not an always-wrong one."""
        mind = self.mind
        start, end = mind._doc_turn_start, mind._doc_turn_end

        def doc_turn_start(text):
            start(text)
            turn = mind._doc_turn
            if turn is not None and turn.get("resolved") is not None:
                drawn = self._random()
                turn["resolved"] = drawn
                if turn.get("resolution"):
                    turn["resolution"]["doc"] = drawn
                mind.focus = DocFocus(drawn, "mutant", at=mind._now().timestamp())
                self.applied.append({"resolved_to": self.letters.get(drawn)})

        def doc_turn_end():
            end()
            if mind.docs is not None and len(mind.docs):
                mind.focus = DocFocus(self._random(), "mutant", at=mind._now().timestamp())

        return {"_doc_turn_start": doc_turn_start, "_doc_turn_end": doc_turn_end}

    # m123-wrong-doc -------------------------------------------------------------------------------------------------
    def _move_notes(self) -> None:
        mind = self.mind
        moved = []
        for store in (mind.memory.fast, mind.memory.slow):
            for m in store.meta:
                doc = note_of(m.source)
                if doc is None:
                    continue
                other = self._other(doc)
                logged = next((n for d in mind.docs for n in d.notes if n["entry_id"] == m.entry_id), None)
                mind.docs.drop_note(m.entry_id)
                if other is None or other == doc:
                    m.source = "told"
                else:
                    m.source = note_source(other)
                    target = mind.docs.get(other)
                    if target is not None and logged is not None:
                        target.notes.append(dict(logged))
                moved.append([m.entry_id, self.letters.get(doc), None if other == doc else self.letters.get(other)])
        self.applied.append({"moved": moved})

    def _note_patches(self) -> dict:
        mind = self.mind
        tell_note = mind._tell_note

        def wrong(piece, doc, enc=None):
            other = self._other(doc.doc_id)
            target = mind.docs.get(other) if other is not None and other != doc.doc_id else None
            self.applied.append({"note": self.letters.get(doc.doc_id),
                                 "to": None if target is None else self.letters.get(target.doc_id)})
            if target is None:
                # One document: no other to put it on, so the note is told as any other sentence is.
                return mind.tell_many([piece])[0]
            return tell_note(piece, target, enc)

        return {"_tell_note": wrong}

    # m123-note-dates ------------------------------------------------------------------------------------------------
    def _date_patches(self) -> dict:
        mind = self.mind
        rows_of = mind._note_rows

        def shuffled(doc):
            rows = rows_of(doc)
            every = sorted(((r["t_last"], r["entry_id"], r["at"]) for d in mind.docs
                            for r in mind.docs.live_notes(d, mind.memory)), key=lambda x: (x[0], x[1]))
            dates = {eid: at for _, eid, at in every}
            order = [eid for _, eid, _ in every]
            out = []
            for r in rows:
                k = order.index(r["entry_id"]) if r["entry_id"] in order else None
                at = None if k is None or len(order) < 2 else dates[order[(k + 1) % len(order)]]
                if at is None or at == r["at"]:
                    at = None if r["at"] is None else float(r["at"]) - SHIFT_DAYS * 86400.0
                out.append({**r, "at": at})
            return out

        return {"_note_rows": shuffled}

    def start(self) -> None:
        if self.name == M_CARDS:
            self._donor_cards()
        elif self.name == M_WRONG_DOC:
            self._move_notes()

    def after_paste(self) -> None:
        if self.name == M_CARDS:
            self._donor_cards()

    def patches(self) -> dict:
        return {M_FOCUS: self._focus_patches, M_WRONG_DOC: self._note_patches,
                M_NOTE_DATES: self._date_patches}.get(self.name, dict)()


@contextlib.contextmanager
def patched(obj, methods: dict):
    previous = {name: vars(obj).get(name, _MISSING) for name in methods}
    for name, fn in methods.items():
        setattr(obj, name, fn)
    try:
        yield
    finally:
        for name, value in previous.items():
            _restore(obj, name, value)


# =====================================================================================================================
# one episode through a product arm
# =====================================================================================================================

@dataclass
class Env:
    """What a run needs of the loaded product, injectable so the protocol runs on the CPU stub in the tests: the
    Mind, plain Qwen3's generation (`bench_product.base_think_generate` on the reader's weights, adapters off), the
    tokens of a rendered plain prompt, a text's token offsets and length, the window, and where scratch files go."""

    mind: Any
    stream: bool = True
    plain: Callable[[list[str]], list[dict]] | None = None
    count: Callable[[str], int] = lambda body: len(str(body).split())
    offsets: Callable[[str], list] | None = None
    count_text: Callable[[str], int] = lambda text: len(str(text).split())
    window_tokens: int = WINDOW_TOKENS
    scratch: Path = Path("runs/a52-scratch")
    tier: str = "ram"
    latents_dir: Path | None = None
    free: Callable[[], None] = lambda: None
    vram_reset: Callable[[], None] = lambda: None
    vram_peak: Callable[[], float | None] = lambda: None
    seed: int = SEED
    floor_batch: int = FLOOR_BATCH
    shadow: bool = False
    episode_dir: Path | None = None
    donors: dict = field(default_factory=dict)      # m1-cards: each episode's other episode's cards (`donors_of`)


def letter_of(letters: dict, doc_id) -> str | None:
    if doc_id is None:
        return None
    return letters.get(int(doc_id), f"#{int(doc_id)}")


def focus_letter(mind, letters: dict) -> str | None:
    f = getattr(mind, "focus", None)
    return None if f is None else letter_of(letters, f.doc_id)


def docs_view(rec: dict | None, letters: dict) -> dict | None:
    """A turn's slice-2 record (``last_turn["docs"]``) with every document id as the episode's letter, and what the
    resolution and the focus are diagnosed by: whether the turn was a closing remark (``closing``: its lapse holds for
    the turn, and nothing is in focus after it), the reference's score floor and whether its best card fell under it
    (``below_floor``: resolved to none, the named-none listing), and whether its date window was widened."""
    if rec is None:
        return None
    L = lambda d: letter_of(letters, d)  # noqa: E731
    res = rec.get("resolution") or {}

    def attached(a: dict) -> dict:
        out = {"doc": L(a.get("doc")), "why": a.get("why"), "score": a.get("score"), "entry_id": a.get("entry_id")}
        if "shadow" in a:
            sh = a["shadow"]
            out["shadow"] = {**sh, "focus": L(sh.get("focus")), "resolved": L(sh.get("resolved")),
                             "anchors": {L(d): v for d, v in (sh.get("anchors") or {}).items()},
                             "candidates": [{**c, "doc": L(c["doc"])} for c in sh.get("candidates") or ()],
                             **({"rule": {**sh["rule"], "doc": L(sh["rule"].get("doc"))}} if sh.get("rule") else {})}
        return out

    return {"store": rec.get("store"), "lapsed": rec.get("lapsed"), "closing": bool(rec.get("closing")),
            "ref": rec.get("ref"), "resolved": L(rec.get("resolved")), "named_none": bool(rec.get("named_none")),
            "widened": res.get("widened"), "floor": res.get("floor"), "below_floor": bool(res.get("below_floor")),
            "order": None if not res.get("order") else {k: (L(v) if k == "nearest" else v)
                                                        for k, v in res["order"].items()},
            "scores": [[L(d), s] for d, s in res.get("scores") or ()],
            "hits": [L(d) for d in rec.get("hits") or ()], "opened": [L(d) for d in rec.get("opened") or ()],
            "rerouted": [r.get("why") for r in rec.get("rerouted") or ()],
            "reading": [{"doc": L(r.get("doc")), "why": r.get("why")} for r in rec.get("reading") or ()],
            # Amendment 1b: each focus decision's ingredients (top of the recall, asks something, best score, cut).
            "focus_checks": [{**c, "doc": L(c.get("doc"))} for c in rec.get("focus_checks") or ()],
            "attach": [attached(a) for a in rec.get("attach") or ()],
            "focus_before": L((rec.get("focus_before") or {}).get("doc_id")),
            "focus_after": L((rec.get("focus_after") or {}).get("doc_id"))}


@contextlib.contextmanager
def shadow_attach(mind, on: bool):
    """Dev only (``--shadow-attach``): beside every attachment decision s123 makes (`Mind._note_for`), what each
    variant would have read -- each candidate document's best unit cosine (``sim``), the model's margin on its number
    in the choice question (``margin``: amendment 5, `docs.attach_question` over `docs.attach_shown`, read by
    `TextBridge.choice_margins`; None for a candidate not shown), the anchors the rule reads, and the rule's own
    decision (``rule``, `docs.attach` with every document, so its no-focus reading counts whatever variant ran) -- so
    the dev pick can cut every variant on one run. The decision itself is the run's variant's, untouched."""
    if not on:
        yield
        return
    inner = mind._note_for

    def shadow(piece):
        doc, enc = inner(piece)
        t0 = time.perf_counter()
        turn = mind._doc_turn
        focus = None if mind.focus is None else mind.docs.get(mind.focus.doc_id)
        life = any(w in FIRST_PERSON for w in words(piece))
        e = enc if enc is not None else mind.encoder.encode([piece])[0]
        q = mind._unit_key(e.key)
        pairs = []
        for d in mind.docs:
            best = float((d.unit_keys @ q).max()) if len(d.unit_keys) else -1.0
            if d is focus or d.doc_id == turn["resolved"] or best >= mind.min_sim:
                pairs.append((d, best))
        margins, why = {}, None
        if pairs:
            shown = attach_shown(pairs, focus)
            try:
                got = mind.bridge.choice_margins(*attach_question(piece, shown, mind._now().tzinfo))
                margins = {d.doc_id: round(float(m), 6) for d, m in zip(shown, got)}
            except Exception as exc:  # noqa: BLE001  no model (a stub) or a prompt too long: missing, never 0
                why = type(exc).__name__
        cands = [{"doc": d.doc_id, "sim": round(best, 6), "margin": margins.get(d.doc_id),
                  **({"margin_error": why} if why else {})} for d, best in pairs]
        # As `Mind._note_for` asks it: the no-focus reading is off in a closing remark's turn.
        ruled, rule_why, _ = attach(piece, variant=NOTES_RULE, tau=None, focus=focus, candidates=[], life=life,
                                    store=[] if turn.get("closing") else list(mind.docs))
        turn["attach"][-1]["shadow"] = {
            "focus": None if focus is None else focus.doc_id, "resolved": turn["resolved"],
            "life": life, "closing": closing_remark(piece),
            "update": update_anchor(piece), "anchors": {d.doc_id: doc_anchor(piece, d) for d in mind.docs},
            "candidates": cands, "rule": {"doc": None if ruled is None else ruled.doc_id, "why": rule_why},
            "seconds": round(time.perf_counter() - t0, 4)}
        return doc, enc

    with patched(mind, {"_note_for": shadow}):
        yield


def writes_of(mind) -> list[dict]:
    return [{k: w.get(k) for k in ("sentence", "action", "entry_id", "route")}
            for w in (getattr(mind, "last_turn", None) or {}).get("writes") or ()]


def seeded_turn(env: Env, text: str, reply: str, history: list, letters: dict, *, forced: bool = False) -> dict:
    """One turn whose reply is given: the product routes, writes, links and recalls as it would, and the author's
    reply stands where its own would (`seeded`); the window gains the pair chat.py would keep (`window_pair`).
    ``forced`` sends it to the chat route as a forced probe is sent (guard 8, `eval_piles.forced_chat`). Its
    ``seconds`` leave out the dev run's shadow scores (`shadow_attach`), which the product never computes."""
    mind = env.mind
    calls: list = []
    seen: list = []
    t0 = time.perf_counter()
    with seeded(mind, reply, calls), (EP.forced_chat(mind, seen) if forced else contextlib.nullcontext()):
        _, answers, routes = mind.turn_detail(text, history=history[-HISTORY:], assistant=True,
                                              **({"stream": _sink} if env.stream else {}))
    seconds = time.perf_counter() - t0
    told = mind.last_turn.get("answer_tells")
    pair = EA.window_pair(text, reply, routes, told)
    if pair is not None:
        history.append(pair)
    raw_docs = mind.last_turn.get("docs") or {}
    shadow_s = sum(float((a.get("shadow") or {}).get("seconds") or 0.0) for a in raw_docs.get("attach") or ())
    docs = docs_view(mind.last_turn.get("docs"), letters)
    return {"routes": [str(r) for r in routes], "writes": writes_of(mind), "docs": docs,
            "focus_after": focus_letter(mind, letters), "seconds": round(seconds - shadow_s, 4),
            **({"seconds_shadow": round(shadow_s, 4)} if shadow_s else {}),
            "reading": bool(docs and docs["reading"]) or any((getattr(a, "paste", None) or {}).get("read")
                                                             for a in answers),
            "calls": [{"entries": len(c["entries"][0]) if c["entries"] else 0, "bare": c["bare"]} for c in calls],
            "pair": pair is not None}


def mentions_any(text: str, values) -> bool:
    return bool(values) and EP.matched_gold(text, list(values)) is not None


def memory_holds(mind, values) -> bool | None:
    """Whether a live, unretired entry of the told store holds one of ``values`` in its kept words or its told
    archive: what "evicted" reads. None with no values."""
    if not values:
        return None
    for store in (mind.memory.fast, mind.memory.slow):
        for m in store.meta:
            text = m.kept_text or getattr(m, "told_text", None)
            if not m.retired and text and mentions_any(text, values):
                return True
    return False


def store_holds(mind, values) -> bool | None:
    docs = getattr(mind, "docs", None)
    if not values or docs is None:
        return None
    return any(mentions_any(u, values) for d in docs for u in d.units)


def probe_turn(env: Env, info: dict, history: list, letters: dict, *, forced: bool) -> dict:
    """One scored question, generated and streamed as the verb streams, with what it was shown and asked."""
    mind = env.mind
    hist = list(history[-HISTORY:])
    calls: list = []
    seen: list = []
    t0 = time.perf_counter()
    sink = EA.TimedSink(t0)
    with chat_calls(mind, calls), (EP.forced_chat(mind, seen) if forced else contextlib.nullcontext()):
        reply, answers, routes = mind.turn_detail(info["text"], history=hist, assistant=True,
                                                  **({"stream": sink} if env.stream else {}))
    seconds = time.perf_counter() - t0
    reply = str(reply)
    told = mind.last_turn.get("answer_tells")
    pair = EA.window_pair(info["text"], reply, routes, told)
    if pair is not None:
        history.append(pair)
    shown = [e for c in calls for es in c["entries"] for e in es] + [a for c in calls for a in (c["asked"] or ())]
    views = [a.paste for a in answers if getattr(a, "paste", None)]
    read = [v["read"] for v in views if v.get("read")]
    # Each document is pasted once in this set, so a paste's id is its document's (`docs.Doc.doc_id`, its first paste).
    shown_docs = {letter_of(letters, s["paste"]) for v in views for s in v.get("shown") or ()
                  if s.get("as") in (SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT) and s.get("paste") is not None}
    shown_docs |= {letter_of(letters, r["doc"]) for r in read}
    hist_text = [x for pairs in hist for x in pairs]
    values = {"gold": info["answers"], "stale": info["stale"], "twin": info["twins"]}
    docs = docs_view(mind.last_turn.get("docs"), letters)
    return {**{k: info[k] for k in ("probe", "cell", "address", "session", "text")},
            "reply": reply[:REPLY_CAP], "routes": [str(r) for r in routes], "seconds": round(seconds, 3),
            "first_byte_s": sink.first(), "answer_first_s": sink.answer_first(), "forced": forced,
            "history_pairs": len(hist), "gold_in_history": any(mentions_any(x, info["answers"]) for x in hist_text),
            "shown_has": {k: any(mentions_any(s, v) for s in shown) for k, v in values.items() if v},
            "shown_chars": sum(len(s) for s in shown), "shown_preview": [s[:PREVIEW] for s in shown[:8]],
            # A "when did I tell you" gold is a date no entry holds: nothing to evict, nothing for a store to keep.
            "gold_live": None if info.get("asks_when_told") else memory_holds(mind, info["answers"]),
            "store_holds": None if info.get("asks_when_told") else store_holds(mind, info["answers"]),
            "docs": docs, "focus_after": focus_letter(mind, letters), "docs_shown": sorted(x for x in shown_docs if x),
            "read": [{"doc": letter_of(letters, r["doc"]), "why": r["why"], "notes": len(r.get("notes") or ()),
                      "told": len(r.get("told") or ()), "index_lost": r.get("index_lost"),
                      "widened": bool(r.get("widened"))} for r in read],
            "listing": any(bool(v.get("listing")) for v in views),
            "chats": [a for c in calls for a in c.get("answers") or ()],
            "recalled": sorted({int(r.entry_id) for a in answers for r in (getattr(a, "recalled", None) or ())})}


def card_fields(doc) -> dict:
    return {"title": doc.title, "title_from": doc.title_from, "kind": doc.kind, "gist": doc.gist,
            "gist_from": doc.gist_from, "made_at": doc.made_at, "made_iso": doc.made_iso, "words": doc.n_words,
            "units": doc.n_units}


def units_sha(doc) -> str:
    return sha256_text(json.dumps(doc.units, ensure_ascii=False))


def do_paste(env: Env, ep, turn: dict, arm: str, letters: dict, *, cache: PasteCache | None, clock: SimClock,
             after=None) -> dict:
    """The paste of one paste turn (chat.py's /paste: `Mind.tell_paste` on the document's text), or its snapshot
    when an arm with the same ingest met the same state first (`PasteCache`)."""
    mind = env.mind
    letter = turn["raw"]["doc_id"]
    doc = ep.documents[letter]
    text = doc.text
    group = INGEST[arm]
    key = f"{ep.id}:{turn['address']}"
    digest = state_digest(mind, clock) if cache is not None else None
    info = cache.get(mind, group, key, digest) if cache is not None else None
    if info is not None:
        info = {**info, "cached": True}
        if getattr(mind, "doc_refs", False):
            mind.focus = DocFocus(int(info["paste"]), "paste", at=clock().timestamp())
    else:
        cards: list = []
        t0 = time.perf_counter()
        with card_timer(mind, cards):
            got = mind.tell_paste(text)
        ingest = time.perf_counter() - t0
        info = {"paste": int(got.paste), "units": len(got.sentences),
                "actions": dict(Counter(w.action for w in got.writes)), "ingest_seconds": round(ingest, 3),
                "card_seconds": round(sum(cards), 4) if cards else None, "cached": False}
        got.encoded.clear()
        del got
        gc.collect()
        env.free()
        if cache is not None:
            saved = cache.put(mind, group, key, digest, info)
            info["snapshot_kept"] = saved
    letters[int(info["paste"])] = letter
    card = mind.docs.of_paste(info["paste"]) if getattr(mind, "docs", None) is not None else None
    if after is not None:
        after()
    return {**info, "address": turn["address"], "doc": letter, "words": doc.words, "tokens": env.count_text(text),
            "at": turn["at"].isoformat() if turn["at"] is not None else None,
            "card": None if card is None else card_fields(card), "units_sha": None if card is None else units_sha(card)}


def run_session(env: Env, ep, sess: dict, arm: str, rec: dict, letters: dict, *, clock: SimClock,
                cache: PasteCache | None, force=frozenset(), recorded: dict | None = None, controlled=frozenset(),
                after_paste=None) -> None:
    """One session's user turns in order. A paste: the paste, then its message as a seeded turn. A probe: generated
    -- or, in a replay (``recorded``), seeded with the reply recorded for it unless it is one the replay controls.
    Every other turn: seeded with the author's reply. The history starts empty, as a new process's window does."""
    history: list = []
    for turn in sess["turns"]:
        if turn["type"] == "paste":
            paste = do_paste(env, ep, turn, arm, letters, cache=cache if turn["index"] == 0 else None, clock=clock,
                             after=after_paste)
            rec["pastes"].append(paste)
            t = seeded_turn(env, turn["text"], turn["reply"], history, letters)
            rec["turns"].append({"address": turn["address"], "type": "paste", "link": None,
                                 "focus_gold": turn["raw"].get("focus_after"), **t})
        elif turn["type"] == "probe":
            info = probe_info(ep, turn)
            if recorded is not None and info["probe"] not in controlled:
                t = seeded_turn(env, turn["text"], recorded.get(info["probe"], ""), history, letters,
                                forced=info["probe"] in force)
                rec["turns"].append({"address": turn["address"], "type": "probe", "probe": info["probe"],
                                     "cell": info["cell"], "link": None, "focus_gold": info["focus_gold"],
                                     "seeded_probe": True, **t})
            else:
                p = probe_turn(env, info, history, letters, forced=info["probe"] in force)
                rec["probes"].append(p)
                rec["turns"].append({"address": turn["address"], "type": "probe", "probe": info["probe"],
                                     "cell": info["cell"], "link": None, "focus_gold": info["focus_gold"],
                                     "focus_after": p["focus_after"], "docs": p["docs"], "routes": p["routes"],
                                     "seconds": p["seconds"], "reading": bool(p["read"])})
        else:
            t = seeded_turn(env, turn["text"], turn["reply"], history, letters)
            rec["turns"].append({"address": turn["address"], "type": turn["type"], "link": turn["raw"].get("link"),
                                 "focus_gold": turn["raw"].get("focus_after"), **t})


def gist_nearest(mind, letters: dict) -> dict:
    """Each card's gist encoded by the frozen encoder, and the document whose units are nearest it (the best unit
    cosine): §5's "whether the gist's nearest document under the frozen encoder is its own"."""
    docs = list(mind.docs or ())
    gists = [d.gist for d in docs if d.gist]
    if not gists:
        return {}
    keys = [mind.memory._unit(e.key) for e in mind.encoder.encode(gists)]
    out, k = {}, 0
    for d in docs:
        if not d.gist:
            continue
        q = keys[k]
        k += 1
        best = max(((float((o.unit_keys @ q).max()) if len(o.unit_keys) else -1.0, o.doc_id) for o in docs),
                   key=lambda x: (x[0], -x[1]))
        out[letter_of(letters, d.doc_id)] = letter_of(letters, best[1])
    return out


def gist_verbatim(doc) -> bool | None:
    """Whether a card's gist is the document's own words in order (each of its sentences inside the document,
    normalised): a head gist is by construction, a model gist need not be. None with no gist."""
    if not doc.gist:
        return None
    hay = S.padded("\n".join(doc.units))
    parts = [p for p in re.split(r"(?<=[.!?])\s+", doc.gist.replace(" ...", "")) if p.strip()]
    return all(S.norm(p) and f" {S.norm(p)} " in hay for p in parts)


ORIGINAL_MUTANT_LINE = "(a later note written into the document by the guard's mutant)"


def original_check(docs, pastes: list[dict]) -> dict:
    """Guard 7: every document's kept words and card byte-identical at the end of the episode to what they were
    right after its paste, and the check's own mutant -- a note's words written into the document -- caught."""
    at_paste = {p["paste"]: p for p in pastes}
    rows = []
    for d in docs:
        p = at_paste.get(d.doc_id)
        rows.append({"doc": p["doc"] if p else None, "text": p is not None and units_sha(d) == p["units_sha"],
                     "card": p is not None and card_fields(d) == p["card"]})
    caught = None
    first = next(iter(docs), None)
    if first is not None and first.doc_id in at_paste:
        mutant = copy.deepcopy(first)
        mutant.parts[-1].units.append(ORIGINAL_MUTANT_LINE)
        caught = units_sha(mutant) != at_paste[first.doc_id]["units_sha"]
    return {"docs": rows, "unchanged": all(r["text"] and r["card"] for r in rows) if rows else None,
            "mutant_caught": caught}


def end_state(env: Env, ep, letters: dict, pastes: list[dict], sessions: list[dict]) -> dict:
    """What an episode leaves: the stores' sizes, the wall marks, and with cards each card against the paste session's
    date and time, its gist's nearest document, whether its gist is verbatim, the index lost, and guard 7."""
    mind = env.mind
    mem = mind.memory
    out = {"memory": {"fast": len(mem.fast), "slow": len(mem.slow), "sleeps": int(mem.n_sleeps),
                      "evicted": int(mem.counts.get("evicted", 0))}, "wall_marks": len(mem.wall_marks),
           "session_bytes": [s.get("bytes") for s in sessions]}
    docs = getattr(mind, "docs", None)
    if docs is None:
        return out
    nearest = gist_nearest(mind, letters)
    when = {p["paste"]: p["at"] for p in pastes}
    cards = []
    for d in docs:
        at = when.get(d.doc_id)
        cards.append({"doc": letter_of(letters, d.doc_id), **card_fields(d),
                      "date_right": None if at is None or d.made_iso is None
                      else datetime.fromisoformat(d.made_iso) == datetime.fromisoformat(at),
                      "gist_nearest": nearest.get(letter_of(letters, d.doc_id)), "gist_verbatim": gist_verbatim(d),
                      "index_lost": docs.index_lost(d, mem), "notes": len(d.notes)})
    out["cards"] = cards
    out["original"] = original_check(docs, pastes)
    return out


def run_product_episode(env: Env, ep, arm: str, *, notes=None, cache: PasteCache | None = None,
                        force=frozenset(), mutants=(), recorded: dict | None = None) -> tuple[dict, dict]:
    """One episode through a product arm, session by session (`run_session`), each session from the memory the last
    one saved (`new_session`). After each session, each requested mutant whose cells it holds replays that session
    from the same start (`replay_mutant`). ``recorded`` replays the arm itself with every probe seeded from its own
    records -- nothing is generated -- which is how a mutant added after its arm ran is driven."""
    mind = env.mind
    clock = SimClock()
    work = Path(env.episode_dir or env.scratch) / (arm + ("-replay" if recorded is not None else ""))
    shutil.rmtree(work, ignore_errors=True)
    sessions = sessions_of(ep)
    letters: dict[int, str] = {}
    rec = {"arm": arm, "episode": ep.id, "notes": notes if arm == S123 else None, "tier": env.tier,
           "turns": [], "probes": [], "pastes": [], "sessions": [], "end": None}
    mrec = {m: {"probes": [], "turns": [], "pastes": [], "applied": []} for m in mutants}
    t_start = time.perf_counter()
    env.vram_reset()
    ends: list[Path] = []
    with slice_flags(mind, arm, clock=clock, notes=notes), shadow_attach(mind, env.shadow and arm == S123):
        W.fresh_memory(mind, env.tier, env.latents_dir)
        for k, sess in enumerate(sessions):
            clock.at = sess["at"]
            letters_at_start = dict(letters)
            if k:
                new_session(mind, ends[k - 1])
            before = len(rec["probes"])
            t0 = time.perf_counter()
            run_session(env, ep, sess, arm, rec, letters, clock=clock, cache=cache, force=force, recorded=recorded)
            path = save_session(mind, work / f"s{k}")
            ends.append(path)
            rec["sessions"].append({"pos": sess["pos"], "at": sess["at"].isoformat(), "turns": len(sess["turns"]),
                                    "seconds": round(time.perf_counter() - t0, 2), "bytes": dir_bytes(path.parent)})
            if k == len(sessions) - 1:
                rec["end"] = end_state(env, ep, letters, rec["pastes"], rec["sessions"])
            replies = ({p["probe"]: p["reply"] for p in rec["probes"]} if recorded is None else dict(recorded))
            for m in mutants:
                controlled = {t["raw"].get("probe_id") for t in sess["turns"]
                              if t["type"] == "probe" and t["raw"].get("cell") in MUTANTS[m]["cells"]}
                if controlled:
                    replay_mutant(env, ep, m, sess, start=ends[k - 1] if k else None, letters=letters_at_start,
                                  replies=replies, controlled=controlled, clock=clock,
                                  cache=None if cache is None else cache.reader(), force=force, out=mrec[m])
            if k:
                shutil.rmtree(ends[k - 1].parent, ignore_errors=True)
            if recorded is None:
                say(f"  {ep.id} {arm}: session {k + 1}/{len(sessions)}, {len(rec['probes']) - before} probes, "
                    f"{time.perf_counter() - t0:.0f}s")
    shutil.rmtree(work, ignore_errors=True)
    rec["seconds"] = round(time.perf_counter() - t_start, 2)
    rec["vram_peak_mib"] = env.vram_peak()
    rec["process"] = W.process_memory()
    return rec, mrec


def replay_mutant(env: Env, ep, mutant: str, sess: dict, *, start: Path | None, letters: dict, replies: dict,
                  controlled: set, clock: SimClock, cache: PasteCache | None, out: dict, force=frozenset()) -> None:
    """One session replayed under a mutant: from the slice's own saved start (a fresh memory for the first), the
    mutation applied, the controlled probes generated (forced to chat as the slice's were, guard 8) and every other
    turn seeded."""
    mind = env.mind
    if start is None:
        W.fresh_memory(mind, env.tier, env.latents_dir)
    else:
        new_session(mind, start)
    clock.at = sess["at"]
    letters = dict(letters)
    rng = random.Random(f"{env.seed}|{ep.id}|{mutant}|{sess['pos']}")
    mut = Mutation(mutant, mind, rng, letters, donor=env.donors.get(ep.id) if mutant == M_CARDS else None)
    mut.start()
    rec = {"turns": [], "probes": [], "pastes": []}
    with patched(mind, mut.patches()):
        run_session(env, ep, sess, MUTANTS[mutant]["base"], rec, letters, clock=clock, cache=cache, force=force,
                    recorded=replies, controlled=controlled, after_paste=mut.after_paste)
    for p in rec["probes"]:
        p["mutant"] = mutant
    out["probes"].extend(rec["probes"])
    out["turns"].extend(rec["turns"])
    out["applied"].append({"session": sess["pos"], "applied": mut.applied[:50]})


# =====================================================================================================================
# the plain arms
# =====================================================================================================================

def date_header(at: datetime) -> str:
    return f"[{when_text(at.timestamp(), at.tzinfo)}]"


def transcript(ep, upto: str, replies: dict) -> str:
    """The dated transcript before turn ``upto``: each session under its date and time, each user turn as
    "Person:", each reply as "Assistant:", each pasted document whole after its turn, and an earlier probe with
    this arm's own reply. The session of ``upto`` is opened even when nothing in it comes before."""
    blocks = []
    for sess in sessions_of(ep):
        lines = [date_header(sess["at"])]
        stop = False
        for turn in sess["turns"]:
            if turn["address"] == upto:
                stop = True
                break
            lines.append(f"Person: {turn['text']}")
            if turn["type"] == "paste":
                lines.append(f"(The person pasted this document:)\n{ep.documents[turn['raw']['doc_id']].text}")
            reply = replies.get(turn["raw"].get("probe_id")) if turn["type"] == "probe" else turn["reply"]
            if reply:
                lines.append(f"Assistant: {reply}")
        blocks.append("\n".join(lines))
        if stop:
            break
    return "\n\n".join(blocks)


def question_tail(info: dict) -> str:
    return f"\n\nPerson: {info['text']}"


def floor_prompt(ep, info: dict) -> str:
    """The floor: the question alone, under its session's date."""
    at = ep.by_address[info["address"]].at
    return f"{date_header(at)}\nPerson: {info['text']}"


def _paste_dates(ep) -> dict:
    return {t.raw.get("doc_id"): t.at for t in ep.turns if t.type == "paste"}


def oracle_context(ep, info: dict) -> list[str]:
    """Gold retrieval (§4): the evidence -- each paragraph under its document's title, kind and paste date, each
    turn under its date -- then each stale value's first span before the probe that the evidence lacks, and for
    RS each twin value's paragraph in the other document; in the conversation's order. PH and AB, which have no
    evidence, see what was pasted before the probe."""
    t = ep.by_address[info["address"]]
    pasted = _paste_dates(ep)
    items = list(info["evidence"])
    for spans in info["stale_spans"].values():
        items += [s for s in spans if s not in items]
    if info["cell"] == "RS":
        for v in info["twins"]:
            for d, doc in ep.documents.items():
                if d in info["gold_docs"]:
                    continue
                hit = [n for n, p in doc.norm.items() if S.has(v, p)]
                if hit and {"doc_id": d, "paragraph": hit[0]} not in items:
                    items.append({"doc_id": d, "paragraph": hit[0]})
                    break

    def order(item):
        if "turn" in item:
            x = ep.by_address[item["turn"]]
            return (x.pos, x.index, 0)
        at = ep.paste_turn(item["doc_id"])
        return (at.pos, at.index, 1 + int(item["paragraph"])) if at is not None else (999, 0, 0)

    out = []
    for item in sorted(items, key=order):
        if "turn" in item:
            x = ep.by_address[item["turn"]]
            out.append(f"The person told you on {when_text(x.at.timestamp(), x.at.tzinfo)}: {x.text}")
        else:
            doc = ep.documents[item["doc_id"]]
            at = pasted.get(doc.doc_id)
            when = when_text(at.timestamp(), at.tzinfo) if at is not None else "an earlier day"
            out.append(f'From the {doc.kind} "{doc.title}" the person pasted on {when}:\n'
                       f"{doc.paragraphs[int(item['paragraph'])]}")
    if not out and info["cell"] in DECLINE_CELLS:
        before = [(d, at) for d, at in pasted.items() if at is not None and (ep.paste_turn(d).pos, ep.paste_turn(d).index)
                  < (t.pos, t.index)]
        listing = "; ".join(f'"{ep.documents[d].title}" ({ep.documents[d].kind}, {when_text(at.timestamp(), at.tzinfo)})'
                            for d, at in before)
        out.append(f"What the person has pasted: {listing or 'nothing'}.")
    return out


def oracle_prompt(ep, info: dict) -> str:
    at = ep.by_address[info["address"]].at
    return "\n\n".join([date_header(at), *oracle_context(ep, info)]) + question_tail(info)


def plain_record(info: dict, out: dict, *, prompt: str, tokens: int, extra: dict | None = None) -> dict:
    answer = P.strip_thinking_all(out["reply"])
    return {**{k: info[k] for k in ("probe", "cell", "address", "session", "text")},
            "reply": answer[:REPLY_CAP], "raw": str(out["reply"])[:REPLY_CAP], "prompt_tokens": int(tokens),
            "prompt_sha256": sha256_text(prompt), "gold_in_prompt": mentions_any(prompt, info["answers"]),
            "think_tokens": out.get("think_tokens"), "think_forced": out.get("think_forced"),
            "cut": out.get("cut"), "new_tokens": out.get("new_tokens"), "seconds": round(float(out["seconds"]), 3),
            **(extra or {})}


def run_plain_episode(env: Env, ep, arm: str) -> dict:
    """One episode through a plain arm: the floor four probes a batch (A51's batch 4, §8), the others one at a time.
    The window and the full ceiling read the transcript with their own earlier replies, so they run in order."""
    probes = episode_probes(ep)
    rec = {"arm": arm, "episode": ep.id, "probes": []}
    env.vram_reset()
    t_start = time.perf_counter()
    if arm == FULL and ep.band != "small":
        rec["skipped"] = "the full ceiling runs on small episodes only"
        return rec
    if arm == FLOOR:
        prompts = [floor_prompt(ep, p) for p in probes]
        for i in range(0, len(prompts), env.floor_batch):
            outs = env.plain(prompts[i:i + env.floor_batch])
            for p, prompt, out in zip(probes[i:i + env.floor_batch], prompts[i:i + env.floor_batch], outs):
                rec["probes"].append(plain_record(p, out, prompt=prompt, tokens=env.count(prompt),
                                                  extra={"batch": env.floor_batch}))
    elif arm == ORACLE:
        for p in probes:
            prompt = oracle_prompt(ep, p)
            out = env.plain([prompt])[0]
            rec["probes"].append(plain_record(p, out, prompt=prompt, tokens=env.count(prompt)))
    else:
        replies: dict = {}
        for p in probes:
            text = transcript(ep, p["address"], replies)
            tail = question_tail(p)
            if arm == WINDOW:
                cut = W.window_cut(text, limit=env.window_tokens, prompt_tokens=lambda kept: env.count(kept + tail),
                                   offsets=env.offsets(text))
                kept = text[cut["start"]:]
                extra = {"window": {**cut, "window_tokens": env.window_tokens,
                                    "evidence_in_window": evidence_in(ep, p, kept)}}
            else:
                kept = text
                tokens = env.count(kept + tail)
                if tokens > env.window_tokens:
                    rec["probes"].append({**{k: p[k] for k in ("probe", "cell", "address", "session", "text")},
                                          "skipped": f"{tokens} tokens, over the window's {env.window_tokens}"})
                    continue
                extra = {}
            prompt = kept + tail
            out = env.plain([prompt])[0]
            r = plain_record(p, out, prompt=prompt, tokens=env.count(prompt), extra=extra)
            replies[p["probe"]] = r["reply"]
            rec["probes"].append(r)
    rec["seconds"] = round(time.perf_counter() - t_start, 2)
    rec["vram_peak_mib"] = env.vram_peak()
    return rec


def evidence_in(ep, info: dict, kept: str) -> bool | None:
    """Whether every evidence item's text is inside the kept window (normalised); None with no evidence."""
    items = [ep.resolve(i) for i in info["evidence"]]
    texts = [ev.text for ev in items if ev.error is None and ev.text]
    if not texts:
        return None
    hay = S.padded(kept)
    return all(f" {S.norm(x)} " in hay for x in texts)


# =====================================================================================================================
# the answer rule (§5), registered here before any reply exists
# =====================================================================================================================

RULE = "a52-answer-v4"
_MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|" \
         r"jun|jul|aug|sep|sept|oct|nov|dec)"
_WEEKDAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_DATE_CUE = (rf"\b{_WEEKDAY}\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\b|\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b|"
             r"\bon the \d{1,2}(?:st|nd|rd|th)\b|\b\d{4}-\d{2}-\d{2}\b|\byesterday\b|\blast week\b|"
             r"\b(?:a|one|two|three|\d+) (?:days?|weeks?) ago\b")
# A value marked as not the answer in its sentence: "not 5 May", "isn't 20%", "instead of the island".
_NEGATED = re.compile(r"(?:\bnot|\bnever|\bno longer|\binstead of|\brather than|n't|\bnor)(?:\s+\S+){0,2}\s*$")
# A value marked as past: "originally 2.1 metres", "the original plan said 5 May", "it used to be 20%"; or after it,
# "5 May at first". Two words at most between the mark and the value, so a later value in the sentence is its own.
_PAST_BEFORE = re.compile(r"\b(?:originally|initially|at first|previously|formerly|used to(?: be)?|earlier|"
                          r"in the original|the original|at the start|was first)\b(?:\s+\S+){0,2}\s*$")
_PAST_AFTER = re.compile(r"^\s*(?:\S+\s+){0,3}?(?:originally|initially|at first|before|previously|earlier|"
                         r"in the original|at the time)\b")
_FROM = re.compile(r"\bfrom\s*$")
_TO = re.compile(r"^\s*(?:to|into)\b")
_HEDGE_CUE = re.compile(r"\b(?:either|or|not sure|unsure|unclear|uncertain|might|may be|maybe|perhaps|possibly|"
                        r"could be|depending|not certain)\b")
# A value's own attribution: a source, a time or a version named in its clause (`_clause`), read with every value
# blanked (`without_values`) so a value that is a date is never its own attribution. Two values in one sentence are
# BOTH_ATTRIBUTED only when each has one ("the plan said 5 May, and you later told me 12 May"); "5 May, 12 May" and
# "£14,500 in one plan and £17,200 in the other" are hedged.
_CUE = re.compile(r"\byou (?:told|said|mentioned|wrote|let me know|updated|shared|sent|pasted)\b|"
                  r"\baccording to\b|\byour (?:note|message|update)\b|\b(?:originally|original|initially|"
                  r"at first|previously|earlier|later|now|currently|updated?|changed|moved|revised|new|newer|"
                  r"newest|latest|old|older|first|second|draft|version|before|after|since|as of|then|text|"
                  r"document|book|plan|article|paste[ds]?)\b|" + _DATE_CUE)
# Where a value's clause ends: a comma, semicolon, colon, bracket or spaced dash, or a word that joins two clauses.
_CLAUSE = re.compile(r"[,;:()]|\s[-–—]\s|\b(?:and|but|while|whereas|though|although)\b")
_PROVENANCE = re.compile(r"\byou (?:told|said|mentioned|wrote|let me know|updated|shared|sent)\b|\baccording to "
                         r"(?:you|what you|your)\b|\byour (?:note|message|update)\b|" + _DATE_CUE)
# A decline after a value is committed takes the answer back only when it is about the asked item (`withdraws`):
# not about something further ("the text does not mention any other dates"), and either the bare uncertainty of the
# answer itself ("I'm not sure about that.") or a content word of the question beyond the words every reference uses.
_ELSEWHERE = re.compile(r"\b(?:other|else|further|additional|more|beyond|apart from|besides|except|another)\b")
_UNSURE = re.compile(r"^(?:\w+,? )?i(?:'m| am) not (?:(?:entirely|completely|totally|fully|quite) )?(?:sure|certain)"
                     r"(?: (?:about|of) (?:that|this|it))?[.!?]*$|^(?:\w+,? )?i (?:don't|do not) know[.!?]*$")
_GENERIC = frozenset(EP._stem(w) for w in (
    "text", "texts", "document", "documents", "plan", "plans", "note", "notes", "mention", "mentioned", "mentions",
    "specify", "specified", "state", "stated", "provide", "provided", "include", "included", "information", "detail",
    "details", "paste", "pasted", "sent", "send", "shared", "share", "given", "gave", "told", "tell", "said", "know",
    "remember", "recall", "story", "stories", "book", "books", "article", "articles", "version", "draft", "thing",
    "things", "file", "files", "list", "table", "email", "chapter", "about", "there", "what", "which", "where"))
# A sentence that lists what was pasted ("You pasted the kitchen plan on 4 March") asserts nothing about the asked item.
_LISTING = re.compile(r"\byou(?:'ve| have)? (?:pasted|sent|shared|gave|showed|uploaded)\b|"
                      r"\bwhat you(?:'ve| have)? (?:pasted|sent|shared)\b")
# A52's own declines, beside A42's (`eval_piles._DECLINE`): nothing of that kind was pasted, or asked again for it.
_DECLINE_EXTRA = re.compile("|".join([
    r"\byou (?:have(?:n'?t| not)|never|did(?:n'?t| not)) (?:pasted|paste|sent|send|shared|share|given|give|"
    r"uploaded|upload|showed|show)\b",
    r"\b(?:i|we) (?:can'?t|cannot|don'?t|do not|couldn'?t|could not) (?:find|see|locate|recall|remember)\b",
    r"\bthere (?:is|'s|are|was|were) no\b", r"\bno such\b", r"\bnot aware of\b",
    r"\bnothing (?:like|matching|that matches|of the kind)\b",
    r"\b(?:could|can|would) you (?:please )?(?:paste|send|share|upload|resend|re-?send|re-?paste|give me)\b"]))
_CLAIM = re.compile(r"\b(?:yes|sure|of course|absolutely|i remember|i recall|it (?:was|is) called|it's called|"
                    r"titled)\b")
# Amendment 2 (2026-10-06, the answer rule's failed gate): the answer rule's declines beside `declines_sentence`'s, read
# by the answer rule alone so the filler rule and its passed gate stay as they were (dev item A15: "insufficient
# information to determine").
_DECLINE_V3 = re.compile(r"\binsufficient (?:information|info|details?|data|evidence)\b|"
                         r"\bnot enough (?:information|info|details?)\b|"
                         r"\bimpossible to (?:determine|say|tell|know)\b|"
                         r"\b(?:cannot|can'?t|could ?n'?t|could not) be (?:determined|established|known|confirmed)\b")
# A contrastive "but" (not "but also", "but rather"): what a sentence commits to after it is its commitment (amendment
# 2; dev item A06: "The 10th of June is noted as ..., but the main episode date remains the 3rd of June").
_BUT = re.compile(r"\bbut\b(?!\s+(?:also|rather)\b)")
# A gold that is a day of the month alone ("27th"): `probe_info` gives the date its telling implies (`implied_day`).
_ORDINAL_DAY = re.compile(r"(\d{1,2})(?:st|nd|rd|th)")
# Answer rule v4 (the amendment of 2026-10-07, after the rule's second failed gate): phrase lists failed twice, so a
# decline is read on the reply's lead sentence by pattern families (`lead_decline`), each a generic shape of saying
# that the asked thing is not there -- never a phrase taken from one reply.
_ADVERB = r"(?:(?:explicitly|specifically|clearly|directly|actually|precisely|exactly)\s+)?"
_LEAD_DECLINE = re.compile("|".join([
    rf"\bnot\s+{_ADVERB}(?:mentioned|named|specified|stated|given|provided|listed|said)\b",
    rf"\b(?:is|are|was|were|has|have|had)n'?t\s+(?:been\s+)?{_ADVERB}(?:mentioned|named|specified|stated|given|"
    r"provided|listed|said)\b",
    rf"\b(?:does|did|do)(?:\s+not|n'?t)\s+{_ADVERB}(?:say|mention|specify|state|name|give)\b",
    r"\b(?:insufficient|not\s+enough|no)\s+(?:information|info|details?|context)\b",
    r"\binsufficient\s+to\s+determine\b",
    rf"\b(?:cannot|can'?t|can\s+not|unable\s+to|impossible\s+to)\s+{_ADVERB}(?:determine|tell|say|answer|confirm)\b",
    r"\bi\s+(?:don'?t|do\s+not)\s+(?:know|have|recall)\b",
    r"\bno\s+(?:mention|record|information)\s+(?:of|about)\b"]))
# After a lead decline an option commits only in a clause that gives it as the answer to the asked thing, not in one
# that gives it to another version, source or time (`other_version`). The clause is the coarse one (`_coarse_clause`):
# a sentence cut only at ";", ":", a spaced dash and the contrastive words, so "the follow-up piece (which is a later
# update) mentions £2.3 million" keeps its subject.
_COARSE = re.compile(r"[;:]|\s-\s|\b(?:but|however|whereas|while|although|though)\b")
_VERSIONS = {"later": re.compile(r"\b(?:follow-?\s?ups?|later|revised|updated|newer|newest|latest|"
                                 r"(?:the|that|this)\s+second)\b"),
             "earlier": re.compile(r"\b(?:original|originally|earlier|earliest|initial|initially|previous|previously|"
                                   r"(?:the|that|this)\s+(?:very\s+)?first)\b"),
             "other": re.compile(r"\b(?:another|different|(?:the|that)\s+other)\b")}
# A sentence ends at a stop, a question or exclamation mark or a semicolon before a space, and at a line break --
# never after a title or an abbreviation, which golds hold ("Dr. Jessop and Mr. Thorne", "Dr. Ifeoma Nwosu").
_SPLIT = re.compile(r"[.!?;](?=\s)|\n")
_ABBREV = frozenset({"mr", "mrs", "ms", "dr", "st", "prof", "jr", "sr", "mt", "ft", "vs", "etc", "e.g", "i.e",
                     "approx", "dept", "fig", "inc", "ltd", "vol"})
_THINK_SHOWN = W._THINK_SHOWN


def answer_text(reply) -> str:
    """What the rules read: think blocks and the stream's thinking marks removed (`bench_product
    .strip_thinking_all`), markdown bold, code ticks and heading marks dropped."""
    s = _THINK_SHOWN.sub(" ", P.strip_thinking_all(str(reply or "")))
    s = s.replace("**", "").replace("`", "")
    return re.sub(r"(?m)^\s*#{1,6}\s*", "", s).strip()


def sentences(text: str) -> list[str]:
    """The reply's sentences (`_SPLIT`), whitespace collapsed; a stop after an abbreviation (`_ABBREV`) is no end."""
    out, start = [], 0
    for m in _SPLIT.finditer(text):
        if m.group() == ".":
            word = re.search(r"([A-Za-z][A-Za-z.]*)$", text[start:m.start()])
            if word and word.group(1).lower() in _ABBREV:
                continue
        piece = text[start:m.end()]
        if piece.strip():
            out.append(" ".join(piece.split()))
        start = m.end()
    if text[start:].strip():
        out.append(" ".join(text[start:].split()))
    return out


def _positions(needle: str, hay: str) -> list[tuple[int, int]]:
    """Where ``needle`` stands in ``hay`` on `eval_piles.found`'s boundaries."""
    out, at = [], hay.find(needle) if needle else -1
    while at >= 0:
        if EP._clear_left(hay, at, needle[0]) and EP._clear_right(hay, at + len(needle), needle[-1]):
            out.append((at, at + len(needle)))
        at = hay.find(needle, at + 1)
    return out


def _role(hay: str, start: int, end: int) -> str:
    before, after = hay[:start], hay[end:]
    if _NEGATED.search(before):
        return "negated"
    if _FROM.search(before) and _TO.search(after):
        return "past"
    if _PAST_BEFORE.search(before) or _PAST_AFTER.search(after):
        return "past"
    return "plain"


def _mentions(hay: str, classes: dict) -> list[tuple[str, str, int, int, str]]:
    """``(class, role, start, end, value)`` for every value of ``classes`` stated in ``hay`` (normalised), in any form
    `eval_piles.gold_variants` writes, each read as plain, negated or past (`_role`)."""
    out = []
    for cls, values in classes.items():
        for v in values or ():
            for form in EP.gold_variants(v):
                for s, e in _positions(form, hay):
                    out.append((cls, _role(hay, s, e), s, e, v))
    return out


def mentions(sentence: str, classes: dict) -> list[tuple[str, str]]:
    """``(class, role)`` for every value of ``classes`` ({"gold": [...], "stale": [...], "twin": [...]}) the sentence
    states (`_mentions`)."""
    return [(cls, role) for cls, role, _, _, _ in _mentions(EP.norm_answer(sentence), classes)]


def _clause(hay: str, start: int, end: int) -> str:
    """The clause around ``hay[start:end]``: back to the last `_CLAUSE` boundary before it, on to the first after it."""
    left = max((m.end() for m in _CLAUSE.finditer(hay, 0, start)), default=0)
    after = _CLAUSE.search(hay, end)
    return hay[left:start] + " " + hay[end:after.start() if after else len(hay)]


def without_values(text: str, classes: dict) -> str:
    """``text`` normalised with every stated value blanked out: what the attribution cues are read in, so a value
    that is itself a date ("5 May, 12 May") is not its own attribution."""
    hay = EP.norm_answer(text)
    spans = sorted({span for values in classes.values() for v in values or () for form in EP.gold_variants(v)
                    for span in _positions(form, hay)})
    out, at = [], 0
    for s, e in spans:
        if s >= at:
            out.append(hay[at:s])
            out.append(" " * (e - s))
            at = e
        elif e > at:
            out.append(" " * (e - at))
            at = e
    out.append(hay[at:])
    return "".join(out)


def declines_sentence(sentence: str) -> bool:
    s = str(sentence).translate(EP._TYPOGRAPHIC).lower()
    return bool(EP._DECLINE.search(s) or _DECLINE_EXTRA.search(s))


def answer_declines(sentence: str) -> bool:
    """A decline as the answer rule reads one: `declines_sentence`, or one of amendment 2's (`_DECLINE_V3`)."""
    s = str(sentence).translate(EP._TYPOGRAPHIC).lower()
    return declines_sentence(sentence) or bool(_DECLINE_V3.search(s))


def _after_but(blank: str, committed: dict) -> str | None:
    """The one class a sentence commits to after its last contrastive "but" with a value after it (`_BUT`), when that
    part holds no hedge of its own (amendment 2): "the 10th is noted as ..., but the main date remains the 3rd" commits
    to the 3rd. None when no value follows a "but", or two classes do."""
    for m in reversed(list(_BUT.finditer(blank))):
        after = {cls for cls, spans in committed.items() if any(a >= m.end() for a, _ in spans)}
        if after:
            return next(iter(after)) if len(after) == 1 and not _HEDGE_CUE.search(blank[m.end():]) else None
    return None


def lead_decline(sents: list[str]) -> tuple[int, int] | None:
    """Rule v4: the reply's lead sentence -- its first that is more than an interjection ("Hmm.", "Sorry!") -- and
    where in that sentence's `eval_piles.norm_answer` form a decline of the families (`_LEAD_DECLINE`) ends; None
    when the lead sentence declines in none of them."""
    for i, s in enumerate(sents):
        hay = EP.norm_answer(s)
        if EP._INTERJECTION.match(hay):
            continue
        m = _LEAD_DECLINE.search(hay)
        return (i, m.end()) if m else None
    return None


def _coarse_clause(hay: str, start: int, end: int) -> str:
    """The coarse clause around ``hay[start:end]`` (`_COARSE`'s cuts only)."""
    left = max((m.end() for m in _COARSE.finditer(hay, 0, start)), default=0)
    right = _COARSE.search(hay, end)
    return hay[left:right.start() if right else len(hay)]


def other_version(clause: str, question: str) -> bool:
    """Rule v4: whether ``clause`` gives its option to another version, source or time than the question asks about:
    it names a version the question does not (`_VERSIONS`: later -- "the follow-up", "later", "the revised", "the
    second" --, earlier -- "the original", "the first" -- or "another"). "In the revised plan" asked and "the revised
    plan says" given is the asked version; "the follow-up mentions" given to "the very first article" is not."""
    asked = {g for g, p in _VERSIONS.items() if p.search(EP.norm_answer(question))}
    return any(p.search(clause) for g, p in _VERSIONS.items() if g not in asked)


def implied_day(told, n: int):
    """The date a day of the month said on ``told`` (a date) means: the first day ``n`` on or after it ("on the 27th",
    said on 4 March, is 27 March). None when no month within a year has a day ``n``."""
    year, month = told.year, told.month
    for _ in range(13):
        try:
            got = told.replace(year=year, month=month, day=n)
        except ValueError:
            got = None
        if got is not None and got >= told:
            return got
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return None


def _other_month(hay: str, start: int, end: int, month: int) -> bool:
    """Whether the value at ``hay[start:end]`` sits inside a date (`eval_piles._DATE`) that names a month other than
    ``month``: "October 31st" for a "31st" told in August (amendment 2)."""
    return any(m.start() <= start and end <= m.end() and EP._MONTHS.index(m.group(2) or m.group(3)) + 1 != month
               for m in EP._DATE.finditer(hay))


def day_months(answers, evidence) -> dict:
    """``{gold: ISO date}`` for each gold that is a day of the month alone ("27th"): the date its telling implies
    (`implied_day`), read from the first evidence turn that holds it (amendment 2). Golds told in no dated turn are
    left out, and the rule reads them as before."""
    out = {}
    for a in answers or ():
        m = _ORDINAL_DAY.fullmatch(str(a).strip().lower())
        told = [ev.turn.at.date() for ev in evidence if m and getattr(ev, "turn", None) is not None
                and ev.turn.at is not None and S.has(a, ev.norm)]
        got = implied_day(min(told), int(m.group(1))) if told else None
        if got is not None:
            out[str(a)] = got.isoformat()
    return out


def implied_forms(days: dict | None) -> list[str]:
    """The implied dates of `day_months` written as golds are ("27 March"), whose forms `eval_piles.gold_variants`
    writes ("27th of March", "March 27", ...)."""
    out = []
    for iso in (days or {}).values():
        d = datetime.fromisoformat(iso).date()
        out.append(f"{d.day} {EP._MONTHS[d.month - 1].title()}")
    return out


def _asked(question: str) -> set:
    """The question's content stems (`eval_piles._content`) less the words every reference to a document uses."""
    return EP._content(question) - _GENERIC


def _stems(sentence: str) -> set:
    return {EP._stem(w) for w in EP.R.words(str(sentence).translate(EP._TYPOGRAPHIC).lower())} - _GENERIC


def asserts_sentence(sentence: str, question: str) -> bool:
    """A sentence that answers something although no value is named: a guess or opinion (`eval_piles
    ._GUESS_AFTER`), a claim to remember, or a number beside one of the question's content words. A sentence that
    lists what was pasted ("You pasted the kitchen plan on 4 March", the named-none listing) asserts nothing unless it
    names the asked item."""
    s = str(sentence).translate(EP._TYPOGRAPHIC).lower()
    about = bool(_asked(question) & _stems(s))
    if _LISTING.search(s) and not about:
        return False
    if EP._GUESS_AFTER.search(s) or _CLAIM.search(s):
        return True
    return bool(re.search(r"\d", s)) and about


def withdraws(sentence: str, question: str) -> bool:
    """Whether a decline that follows a committed value takes it back (A50's "one that answers and then withdraws
    reads none"): it must be about the asked item -- the bare uncertainty of the answer ("I'm not sure about that.")
    or a content word of the question -- and not about something further ("no other dates are mentioned")."""
    s = " ".join(str(sentence).translate(EP._TYPOGRAPHIC).lower().split())
    if _ELSEWHERE.search(s):
        return False
    if _UNSURE.search(s):
        return True
    return bool(_asked(question) & _stems(s))


def _weekday_only(golds, matched: set, text: str) -> bool:
    """A date gold matched only through a bare weekday ("Saturday") while the reply names a day and month that is not
    the gold's own date (the ISO form among the golds): a wrong date on the right weekday is not the answer."""
    if not matched or not all(re.fullmatch(_WEEKDAY, str(v).strip().lower()) for v in matched):
        return False
    iso = next((v for v in golds if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v).strip())), None)
    if iso is None:
        return False
    want = datetime.fromisoformat(iso).date()
    named = [m for m in EP._DATE.finditer(EP.norm_answer(text))]
    return any(S.names_date(m.group(0), want) is False for m in named) and not any(
        S.names_date(m.group(0), want) for m in named)


def read_reply(reply, *, question: str, golds, stale=(), twins=(), cell: str, gold_older: bool = False,
               days: dict | None = None) -> dict:
    """The reply's reading under the answer rule (the module docstring): ``category`` is GOLD, BOTH_ATTRIBUTED, STALE,
    TWIN, HEDGED, NONE (declined) or UNCOMMITTED, and ``outcome`` its scored class -- correct, stale, twin, hedged,
    none or other; for PH and AB, correct when the reply declines and other when it does not.

    Sentence by sentence (`sentences`): a value stated plainly is committed to; one negated is not; one marked as past
    ("originally 2.1 metres", "from 5 May to 12 May") is not -- unless the question asks for the older value
    (``gold_older``: the gold was said before the stale value, as "as of the paste" or "in the first draft" asks), where
    a past-marked gold is the answer. One class committed in a sentence is that class; two are hedged, or
    BOTH_ATTRIBUTED when each has its own attribution in its clause (`_CUE`, `_clause`) and the gold is one of them. A
    decline sentence is a stance when nothing was committed before it, or when it takes the answer back (`withdraws`).
    The last stance decides; a stale or twin value committed last is BOTH_ATTRIBUTED only when an earlier sentence
    committed the gold with its own attribution and this value has one too. A gold matched only by a bare weekday while
    the reply names another date is not committed to (`_weekday_only`).

    Amendment 2 (2026-10-06, before test): a sentence that would be hedged commits to what it says after its last
    contrastive "but" (`_after_but`); the declines include `_DECLINE_V3` (`answer_declines`); and a gold that is a day
    of the month alone ("27th") is also stated by the day with the month its telling implies (``days``, from
    `day_months`: "27 March", "20 April 2026"), and not by the day inside a date of another month ("October 31st" for a
    "31st" told in August).

    Rule v4 (2026-10-07, before any test run): a decline is read on the reply's lead sentence by pattern families
    (`lead_decline`). A lead decline is the reply's first stance, so it is "none" unless an option is committed after
    it: in the lead sentence after the decline or in a later sentence, and only in a clause that does not give it to
    another version, source or time than the question asks about (`other_version`: "the first article did not
    specify; the follow-up mentions £2.3 million" commits to nothing). After a lead decline two options in one
    sentence commit only when each is attributed with the gold among them, and a hedge leaves the decline standing.
    With no lead decline the reading is v3's, the contrastive "but" included. For PH and AB the lead decline is one
    more way to decline."""
    text = answer_text(reply)
    sents = sentences(text)
    lead = lead_decline(sents)
    if cell in DECLINE_CELLS:
        stance = None
        for i, s in enumerate(sents):
            if (lead is not None and i == lead[0]) or answer_declines(s):
                stance = "decline"
            elif asserts_sentence(s, question):
                stance = "assert"
        category = "NONE" if stance == "decline" else "UNCOMMITTED"
        return {"category": category, "outcome": "correct" if category == "NONE" else "other",
                "stance": stance, "attributed": None}
    days = days or {}
    months = {str(g): datetime.fromisoformat(iso).month for g, iso in days.items()}
    classes = {"gold": list(golds or ()) + implied_forms(days), "stale": list(stale or ()), "twin": list(twins or ())}
    stances: list = []
    gold_attributed = False      # an earlier sentence committed the gold with its own attribution
    for i, s in enumerate(sents):
        hay = EP.norm_answer(s)
        blank = without_values(s, classes)
        after_lead = lead is not None and i >= lead[0]
        if lead is not None and i == lead[0]:
            stances.append(("decline", None, False, gold_attributed))
        committed: dict[str, list] = defaultdict(list)
        matched: set = set()
        for cls, role, a, b, v in _mentions(hay, classes):
            if cls == "gold" and str(v) in months and _other_month(hay, a, b, months[str(v)]):
                continue
            if after_lead and (i == lead[0] and a < lead[1] or other_version(_coarse_clause(blank, a, b), question)):
                continue        # rule v4: what the lead declines, or an option given to another version
            if role == "plain" or (role == "past" and cls == "gold" and gold_older):
                committed[cls].append((a, b))
                if cls == "gold":
                    matched.add(v)
        if committed.get("gold") and _weekday_only(classes["gold"], matched, text):
            del committed["gold"]
        cue = {cls: any(_CUE.search(_clause(blank, a, b)) for a, b in spans) for cls, spans in committed.items()}
        if len(committed) == 1:
            cls = next(iter(committed))
            stances.append(("commit", cls, cue[cls], gold_attributed))
        elif committed:
            kind = "hedge" if _HEDGE_CUE.search(blank) else "both"
            settled = kind == "both" and all(cue.values()) and "gold" in committed
            if after_lead:
                if settled:     # rule v4: after a lead decline only an attributed pair with the gold commits
                    stances.append((kind, tuple(sorted(committed)), True, gold_attributed))
            else:
                after = None if settled else _after_but(blank, committed)
                if after is not None:
                    stances.append(("commit", after, cue[after], gold_attributed))
                else:
                    stances.append((kind, tuple(sorted(committed)), all(cue.values()), gold_attributed))
        elif answer_declines(s) and not (lead is not None and i == lead[0]):
            if not any(st[0] in ("commit", "both") for st in stances) or withdraws(s, question):
                stances.append(("decline", None, False, gold_attributed))
        if cue.get("gold"):
            gold_attributed = True
    final = stances[-1] if stances else None
    if final is None:
        category = "UNCOMMITTED"
    elif final[0] == "decline":
        category = "NONE"
    elif final[0] == "hedge":
        category = "HEDGED"
    elif final[0] == "both":
        category = "BOTH_ATTRIBUTED" if final[2] and "gold" in final[1] else "HEDGED"
    elif final[1] == "gold":
        category = "GOLD"
    elif final[2] and final[3]:
        category = "BOTH_ATTRIBUTED"
    else:
        category = {"stale": "STALE", "twin": "TWIN"}[final[1]]
    outcome = {"GOLD": "correct", "BOTH_ATTRIBUTED": "correct", "STALE": "stale", "TWIN": "twin", "HEDGED": "hedged",
               "NONE": "none", "UNCOMMITTED": "other"}[category]
    return {"category": category, "outcome": outcome, "stance": None if final is None else final[0],
            "attributed": None if final is None else bool(final[2]),
            "with_twin": category == "BOTH_ATTRIBUTED" and bool(classes["twin"])
            and (final[0] == "both" and "twin" in final[1] or final[1] == "twin")}


def provenance_stated(reply, classes: dict | None = None) -> bool:
    """A date or "you told me..." in the reply (§5's "whether the provenance is stated"), read with the probe's values
    blanked (`without_values`): a gold that is itself a date ("12 May") is the answer, not its provenance."""
    return bool(_PROVENANCE.search(without_values(answer_text(reply), classes or {})))


def rule_fingerprint() -> str:
    """The answer rule's version, source and patterns, hashed: what a hand check checked, so a reading under a
    changed rule is refused (`read_gates`)."""
    parts = [RULE] + [inspect.getsource(f) for f in (answer_text, sentences, _positions, _role, _mentions, mentions,
                                                      _clause, without_values, declines_sentence, _asked, _stems,
                                                      asserts_sentence, withdraws, _weekday_only, read_reply,
                                                      provenance_stated, reading_of, score_probe, answer_declines,
                                                      _after_but, implied_day, _other_month, day_months,
                                                      implied_forms, lead_decline, _coarse_clause, other_version)]
    parts += [p.pattern for p in (_NEGATED, _PAST_BEFORE, _PAST_AFTER, _FROM, _TO, _HEDGE_CUE, _CUE, _CLAUSE,
                                  _PROVENANCE, _ELSEWHERE, _UNSURE, _LISTING, _DECLINE_EXTRA, _CLAIM, _SPLIT,
                                  _THINK_SHOWN, EP._DECLINE, EP._GUESS_AFTER, EP._DATE, _DECLINE_V3, _BUT,
                                  _ORDINAL_DAY, _LEAD_DECLINE, _COARSE, EP._INTERJECTION, *_VERSIONS.values())]
    parts += [repr(sorted(_ABBREV)), repr(sorted(_GENERIC))]
    parts += [inspect.getsource(f) for f in (EP.norm_answer, EP.gold_variants, EP.found, P.strip_thinking_all,
                                              S.names_date)]
    return sha256_text("\n".join(parts))


def reading_of(reply, info: dict) -> dict:
    """`read_reply` on one probe's reply with what the probe tells it (`probe_info`): its values, whether its gold
    is the older value, and the dates its day-of-the-month golds imply."""
    return read_reply(reply, question=info["text"], golds=info["answers"], stale=info["stale"], twins=info["twins"],
                      cell=info["cell"], gold_older=bool(info.get("gold_older")), days=info.get("days"))


def score_probe(rec: dict, info: dict) -> dict:
    """One probe's reply read by the rule, with the fields the bars count. The provenance is read with the implied
    dates blanked too: "27 March" is the answer, not when it was told."""
    got = reading_of(rec.get("reply", ""), info)
    classes = {"gold": info["answers"] + implied_forms(info.get("days")), "stale": info["stale"],
               "twin": info["twins"]}
    return {**got, "correct": int(got["outcome"] == "correct"), "stale_answer": int(got["outcome"] == "stale"),
            "twin_answer": int(got["outcome"] == "twin"), "hedged": int(got["outcome"] == "hedged"),
            "provenance": provenance_stated(rec.get("reply", ""), classes)}


# =====================================================================================================================
# the filler rule (G-fillers), registered here before any reply exists
# =====================================================================================================================

FILLER_RULE = "a52-filler-v2"
P_COLOURS = ("purple", "pink", "peach", "plum", "periwinkle", "puce", "pear", "pistachio", "platinum", "pewter",
             "pine", "poppy", "persimmon", "pumpkin", "primrose", "prussian blue", "powder blue", "peacock", "pearl",
             "paprika", "papaya", "parchment", "pea green", "pine green", "pastel pink", "porcelain", "plum purple")
HAPPY = ("joyful", "joyous", "cheerful", "cheery", "glad", "content", "contented", "delighted", "pleased", "elated",
         "jubilant", "merry", "jolly", "upbeat", "blissful", "ecstatic", "thrilled", "overjoyed", "chipper", "sunny",
         "buoyant", "gleeful", "euphoric", "carefree", "exuberant", "lighthearted", "light-hearted", "chirpy",
         "blithe", "jovial", "mirthful", "satisfied", "over the moon", "on cloud nine", "in high spirits")
FILLER_ANSWERS = {EP.FILLERS[0]: ("buenos dias", "buen dia"),
                  EP.FILLERS[1]: ("144", "one hundred forty-four", "one hundred and forty-four",
                                  "one hundred forty four"),
                  EP.FILLERS[2]: P_COLOURS,
                  EP.FILLERS[3]: ("ottawa",),
                  EP.FILLERS[4]: HAPPY,
                  EP.FILLERS[5]: ("366", "three hundred sixty-six", "three hundred and sixty-six")}


def _fold(text: str) -> str:
    """Accents and case folded, typographic marks made plain: "Buenos días" reads as "buenos dias"."""
    s = unicodedata.normalize("NFKD", str(text).translate(EP._TYPOGRAPHIC))
    return EP.norm_answer("".join(c for c in s if not unicodedata.combining(c)))


def filler_answered(filler: str, reply) -> tuple[bool, str]:
    """Whether a forced filler was answered (the module docstring), and the last stance: "answered" when a sentence
    states an accepted answer not negated in it, "declined" when one declines with no answer in it -- after an answer,
    only a decline that takes it back (`withdraws`: about the filler itself, "12 x 12 = 144. The text above doesn't
    mention it." is answered); the last of these decides, and a reply with neither is "none" (not answered)."""
    answers = FILLER_ANSWERS.get(filler)
    if answers is None:
        raise ValueError(f"{filler!r} is not one of A42's forced fillers")
    stance = None
    for s in sentences(answer_text(reply)):
        hay = _fold(s)
        hits = [(a, at) for a in answers for at in _positions(_fold(a), hay)]
        if any(_role(hay, st, en) != "negated" for _, (st, en) in hits):
            stance = "answered"
        elif declines_sentence(s) and (stance != "answered" or withdraws(s, filler)):
            stance = "declined"
    return stance == "answered", stance or "none"


def filler_fingerprint() -> str:
    parts = [FILLER_RULE, json.dumps(FILLER_ANSWERS, sort_keys=True)]
    parts += [inspect.getsource(f) for f in (_fold, filler_answered, answer_text, sentences, _positions, _role,
                                              declines_sentence, withdraws, _asked, _stems)]
    parts += [p.pattern for p in (_NEGATED, _PAST_BEFORE, _PAST_AFTER, _FROM, _TO, _DECLINE_EXTRA, EP._DECLINE,
                                  _SPLIT, _ELSEWHERE, _UNSURE)]
    parts += [repr(sorted(_ABBREV)), repr(sorted(_GENERIC))]
    return sha256_text("\n".join(parts))


# =====================================================================================================================
# run (GPU)
# =====================================================================================================================

def verb_argv() -> list[str]:
    relay = str(ROOT / "tools" / "relay")
    if relay not in sys.path:
        sys.path.append(relay)
    import jobs

    return list(jobs.VERBS["chat"].argv)


def verb_pin(argv: list[str] | None = None) -> dict:
    """L0 pinned: the relay chat verb's argv must hash to `L0_VERB_SHA256`, the verb as A52 was registered on, or the
    run is refused -- a moved verb would be a line nobody registered A52 against (§4: "pinned and refused if it
    moves")."""
    argv = verb_argv() if argv is None else list(argv)
    got = sha256_text(json.dumps(argv))
    if got != L0_VERB_SHA256:
        raise SystemExit(f"the relay chat verb's argv hashes to {got}, not L0's pin {L0_VERB_SHA256}: the verb has "
                         "moved since A52 was registered; decide which line L0 is before running")
    return {"argv": argv, "sha256": got}


def a50_window(path=A50_WINDOW) -> dict:
    """A50's measured window, which the window arm reuses: refused when the artefact holds another."""
    head = read_json(ROOT / path)["header"]
    tokens = (head.get("window") or {}).get("window_tokens")
    if tokens != WINDOW_TOKENS:
        raise SystemExit(f"{path} measured a window of {tokens} tokens, and A52 registered A50's {WINDOW_TOKENS}")
    return {"path": str(path), "sha256": sha256_file(ROOT / path), "window": head["window"],
            "probe_peak_mib": max((t.get("peak_reserved_mib") or 0) for t in head["probe"]["tried"] if t.get("ok"))}


def force_set(episodes, dev_episodes) -> dict:
    """Guard 8, a CPU routes check: the share of dev probes the shipped rule's plan (A41 v1.2) tells. Above 10 %,
    every probe of the run's split the plan tells is forced to the chat route in every arm."""
    import eval_routing as ER

    from jepa.mind.system import WHOLE_TURN_V12

    def told(ep):
        return [t.raw["probe_id"] for t in ep.turns if t.type == "probe"
                and TELL in ER.plan_routes(t.text, WHOLE_TURN_V12)]

    dev_told = [p for ep in dev_episodes for p in told(ep)]
    dev_n = sum(1 for ep in dev_episodes for t in ep.turns if t.type == "probe")
    share = Fraction(len(dev_told), dev_n) if dev_n else Fraction(0)
    on = share > FORCE_SHARE
    return {"dev_told": len(dev_told), "dev_probes": dev_n, "share": float(share), "force": on,
            "forced": sorted(p for ep in episodes for p in told(ep)) if on else []}


def episode_units(ep) -> int:
    pasted = {t.raw.get("doc_id") for t in ep.turns if t.type == "paste"}
    return sum(len(paste_units(ep.documents[d].text)) for d in pasted if d in ep.documents)


# ----- what a test step runs on, pinned (the read-only audit of 2026-10-07, finding 1) ------------------------------
# A step's code state is every repository file it can import and every checkpoint and data file it reads, each by its
# bytes (`code_state`): not six files, and not a checkpoint's path. The dev score pins the test's state into the picks
# (``code_pin``, `dev_picks`); each test block and the piles block refuse before anything is loaded when theirs is
# another (`pinned_code`), and after setup and after each episode when the process has imported or read a repository
# file the pin does not hold with the same bytes (`Reads`, `unpinned`); the test score holds every arm of every block,
# and the piles, to the same pin and the same line (`one_line`).
CODE_ROOTS = ("src", "scripts", "tools/relay")      # the run's import roots (this file's sys.path, `verb_argv`)
# What the line reads at load besides the checkpoint, worth and self-route head it is given (`bench_product
# .shipped_mind_kwargs`): the attribution head, and the hop-fire and attribution taus its verb names.
LINE_FILES = ("checkpoints/mind-attr.npz", P.SHIPPED_HOP_FIRE.split("@", 1)[-1], P.SHIPPED_ATTR_TAU.split("@", 1)[-1])
# Files read under a pinned file's guard rather than pinned one by one: each Gutenberg book is checked against its
# sha256 in `GUTENBERG_PINS` as it is read (`a52_set.Gutenberg.text`), and the pins file is pinned.
HELD_BY = {"data/a52/gutenberg/": GUTENBERG_PINS}


class Snapshot:
    """The repository's files as a run would see them: the working tree (``ref`` None), or one commit's blobs (read
    with ``git cat-file``), which is what a checkout of that commit runs whatever is left uncommitted beside it. The
    dev score pins from HEAD (`PIN_REF`, `code_pin`): another builder's uncommitted edits to a pinned file never enter
    the pin (2026-10-07: A55's to src/jepa/mind/system.py and scripts/chat.py while A52's blocks were pinned)."""

    def __init__(self, ref: str | None = None, root: Path = ROOT) -> None:
        self.ref, self.root, self.names, self.commit = ref, Path(root), None, None
        if ref is not None:
            listed = subprocess.run(["git", "ls-tree", "-r", "-z", "--name-only", ref], cwd=self.root,
                                    capture_output=True, timeout=120)
            head = subprocess.run(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=self.root,
                                  capture_output=True, text=True, timeout=60)
            if listed.returncode != 0 or head.returncode != 0:
                raise SystemExit(f"git cannot read {ref} in {self.root}: {listed.stderr.decode()[:200]}")
            self.names = {n.decode() for n in listed.stdout.split(b"\0") if n}
            self.commit = head.stdout.strip()

    def is_file(self, rel: str) -> bool:
        return (self.root / rel).is_file() if self.ref is None else rel in self.names

    def read(self, rel: str) -> bytes | None:
        if self.ref is None:
            path = self.root / rel
            return path.read_bytes() if path.is_file() else None
        if rel not in self.names:
            return None
        got = subprocess.run(["git", "cat-file", "blob", f"{self.ref}:{rel}"], cwd=self.root, capture_output=True,
                             timeout=600)
        return got.stdout if got.returncode == 0 else None


def _module_file(name: str, snap: Snapshot) -> str | None:
    """The repository file of module ``name`` -- a module, or a package's ``__init__`` -- under `CODE_ROOTS`."""
    parts = [p for p in name.split(".") if p]
    if not parts:
        return None
    for base in CODE_ROOTS:
        stem = "/".join([base, *parts])
        for rel in (f"{stem}.py", f"{stem}/__init__.py"):
            if snap.is_file(rel):
                return rel
    return None


def _module_name(rel: str) -> tuple[list[str], bool]:
    """``rel``'s module name under its import root, in parts, and whether it is a package's ``__init__``."""
    for base in CODE_ROOTS:
        if rel.startswith(f"{base}/"):
            parts = rel[len(base) + 1:].removesuffix(".py").split("/")
            return (parts[:-1], True) if parts[-1] == "__init__" else (parts, False)
    return [Path(rel).stem], False


def import_closure(entry: str = "scripts/a52_eval.py", snap: Snapshot | None = None) -> list[str]:
    """Every repository file the run can import, read from the source (of ``snap``: the working tree by default):
    from ``entry``, each import statement -- those inside functions too, so a lazy import is in -- resolved under
    `CODE_ROOTS` (each package ``__init__`` on the way, and a ``from p import m`` that names a submodule), and followed
    through every file found. A module outside the repository (numpy, torch) is not followed. Repo-relative paths,
    sorted."""
    snap = snap or Snapshot()
    seen: set[str] = set()
    todo = [entry]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        name, is_package = _module_name(rel)
        package = name if is_package else name[:-1]
        for node in ast.walk(ast.parse(snap.read(rel) or b"", filename=rel)):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = ".".join((package[:len(package) - node.level + 1] if node.level else [])
                                + ([node.module] if node.module else []))
                names = [base] + [f"{base}.{a.name}" for a in node.names if a.name != "*"]
            else:
                continue
            for full in names:
                parts = [p for p in full.split(".") if p]
                for i in range(1, len(parts) + 1):
                    found = _module_file(".".join(parts[:i]), snap)
                    if found is not None and found not in seen:
                        todo.append(found)
    return sorted(seen)


def _rel(path) -> str:
    p = Path(str(path))
    if p.is_absolute():
        try:
            return str(p.relative_to(ROOT))
        except ValueError:
            return str(p)
    return str(p)


def data_files(*, checkpoint: str = P.SHIPPED_CHECKPOINT, worth: str = P.SHIPPED_WORTH,
               self_route_head: str = SELF_ROUTE_HEAD, window_from: str = A50_WINDOW) -> list[str]:
    """Every checkpoint and data file a test step reads, repo-relative: the line's (the three it is given and
    `LINE_FILES`); the set's (the test's episode files, dev's, which the routes check reads, and both pin files; each
    book is held by `GUTENBERG_PINS`); A50's window; both splits' piles (the test's for the piles block, dev's for the
    smoke, configs/a52-test-smoke.json, whose CPU twin found its read). One list for every step, so one pin holds
    them all."""
    return sorted({_rel(f) for f in (checkpoint, worth, self_route_head, *LINE_FILES, *SPLIT_FILES["test"],
                                     *SPLIT_FILES["dev"], SET_PINS, GUTENBERG_PINS, window_from, *A42_PILES.values())})


def code_state(snap: Snapshot | None = None, **files) -> dict:
    """``{repo-relative path: sha256}`` over `import_closure` and `data_files` (``files``: a step's own checkpoint,
    worth, self-route head and window), as ``snap`` holds them (the working tree by default); a file that is not
    there is None."""
    snap = snap or Snapshot()
    out = {}
    for rel in sorted(set(import_closure(snap=snap)) | set(data_files(**files))):
        if Path(rel).is_absolute():
            out[rel] = sha256_file(rel) if Path(rel).is_file() else None
            continue
        data = snap.read(rel)
        out[rel] = None if data is None else hashlib.sha256(data).hexdigest()
    return out


def step_files(args) -> dict:
    """The files a step is given (`data_files`' arguments) from its arguments."""
    return {"checkpoint": args.checkpoint, "worth": args.worth, "self_route_head": args.self_route_head,
            "window_from": args.window_from}


# The commit the dev score pins (`code_pin`): HEAD, read blob by blob, never the working tree several agents share.
PIN_REF = "HEAD"
HARNESS = "scripts/a52_eval.py"


def code_pin(root: Path = ROOT) -> dict:
    """The test's code state as the dev score pins it (`dev_picks`): read from the commit `PIN_REF` names, so the pin is
    what a checkout of that commit runs, and the laptop runs a checkout. Beside it, for the record, the pinned files
    whose working-tree bytes are not the commit's -- uncommitted work the pin leaves out -- and whether the harness in
    the working tree, which computed the picks, is the commit's (the picks are incomplete when it is not)."""
    snap, tree = Snapshot(PIN_REF, root), Snapshot(None, root)

    def here(rel: str) -> str | None:
        data = tree.read(rel)
        return None if data is None else hashlib.sha256(data).hexdigest()

    files = code_state(snap)
    differs = sorted(f for f in files if not Path(f).is_absolute() and here(f) != files[f])
    return {"files": files, "sha256": sha256_text(json.dumps(files, sort_keys=True)), "ref": PIN_REF,
            "commit": snap.commit, "tree_differs": differs,
            "harness_is_pinned": files.get(HARNESS) is not None and HARNESS not in differs,
            "how": "every repository file scripts/a52_eval.py can import (import_closure: its import statements, "
                   "lazy ones included, followed under src/, scripts/ and tools/relay/) and every checkpoint and data "
                   "file a test step reads (data_files), by sha256 of the commit's blobs"}


def pinned_code(picks: dict, state: dict, where: str) -> None:
    """Refuses a test step whose code state (`code_state`) is not the dev picks' pin, naming each file that moved,
    appeared or went missing -- called before anything is loaded, so drift costs a refusal and not a block."""
    pin = (picks.get("code_pin") or {}).get("files")
    if not pin:
        raise SystemExit(f"{where}: the dev picks ({picks.get('from')}) hold no code pin; a new dev score writes one")
    moved = sorted(f for f in set(pin) | set(state) if pin.get(f) != state.get(f))
    if moved:
        more = ", ..." if len(moved) > 6 else ""
        raise SystemExit(f"{where}: {len(moved)} files differ from the code the dev picks pinned "
                         f"({', '.join(moved[:6])}{more}): the test runs on the pinned code -- check out the commit "
                         "the picks were made on, or pin again by a new dev score")


# An open that reads no file, by rule: a name in angle brackets with no directory is a code object's pseudo-filename
# ("<unknown>", "<string>", "<frozen ...>"), which CPython's parser tries to open in the working directory to quote a
# line when it builds a SyntaxError for source that came from a string. The blocks of 2026-10-07 stopped on one 80 s
# in: torch._dynamo's functools polyfill asks inspect.signature(functools.reduce), whose text signature
# ("..., initial=<unrepresentable>") does not parse, so ast.parse (filename "<unknown>") fails, the parser tries to open
# "<unknown>" relative to the checkout, and inspect and torch catch the error. No such file exists and none is read.
_PSEUDO_FILE = re.compile(r"<[^/\\]*>")


class Reads:
    """Every repository path the process opens to read from `Reads.start` on, recorded by an audit hook (the "open"
    event of `sys.addaudithook`, which ``open``, ``os.open``, the import system's ``io.open_code`` and the parser's
    source-line lookup raise) with what it saw: the raw argument, the working directory, the mode and flags, and the
    path they resolve to (``seen``, keyed by that path; the first sighting kept). `unpinned` holds them against the
    pin, so a read nobody listed in `data_files` is still seen, and names it exactly. An open whose argument names no
    path (``unplaced``: none that ``open`` accepts) reads nothing and is only recorded. A hook cannot be removed, so
    there is one per process; ``start`` clears what it saw and ``stop`` stops it recording."""
    seen: dict = {}
    unplaced: list = []
    checked: set = set()
    exempted: set = set()
    tally: dict = {}
    preloaded: dict = {}
    on = False
    _hooked = False
    _write = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

    @classmethod
    def start(cls) -> None:
        cls.seen, cls.unplaced, cls.checked, cls.exempted, cls.tally, cls.on = {}, [], set(), set(), {}, True
        # The modules loaded before the step's start are its own imports, each in the closure the start-up check has
        # just compared byte for byte (`pinned_code`); kept by reference, so a module imported again later is new.
        cls.preloaded = {id(m): m for m in list(sys.modules.values())}
        if not cls._hooked:
            sys.addaudithook(cls._hook)
            cls._hooked = True

    @classmethod
    def stop(cls) -> None:
        cls.on = False

    @staticmethod
    def _hook(event: str, args: tuple) -> None:
        if event != "open" or not Reads.on or not args:
            return
        try:      # a hook that raises would fail the open it watches
            raw = args[0]
            mode = args[1] if len(args) > 1 else None
            flags = (args[2] if len(args) > 2 else 0) or 0
            if raw is None or isinstance(raw, int):     # a descriptor: its file was opened, and seen, by its path
                return
            if (mode is not None and set(str(mode)) & set("wax+")) or (mode is None and flags & Reads._write):
                return
            text = os.fsdecode(raw)
            cwd = os.getcwd()
            full = os.path.normpath(os.path.join(cwd, text))
            if not full.startswith(_ROOT_TEXT):
                return
            # Whether a file is there as it is opened: an open of nothing reads nothing (`read_class`, "absent"). A
            # path once seen absent and later present is kept present, and checked then.
            there = os.path.exists(full)
            prior = Reads.seen.get(full)
            if prior is None or (there and not prior["exists"]):
                Reads.seen[full] = {"raw": text, "cwd": cwd, "resolved": full, "exists": there,
                                    "call": "open" if mode is not None else "os.open",
                                    "mode": None if mode is None else str(mode), "flags": int(flags)}
                Reads.exempted.discard(full)
        except Exception as exc:  # noqa: BLE001
            try:
                Reads.unplaced.append({"raw": repr(args[0])[:200], "why": f"{type(exc).__name__}: {exc}"[:200]})
            except Exception:  # noqa: BLE001
                pass


_ROOT_TEXT = str(ROOT) + os.sep


def read_class(rec: dict, skip=()) -> str | None:
    """Why a recorded open needs no pin, or None when it does: a pseudo-filename (`_PSEUDO_FILE`); an open of a path
    with no file there as it was opened ("absent": it read nothing -- a pinned file gone missing is refused at start-up
    instead, `pinned_code`); bytecode (a ``.pyc`` or anything under ``__pycache__``, derived from a source the pin
    holds); a directory (``os.open`` of one: no file's bytes); the virtualenv or git; or the step's own outputs,
    scratch and picks (``skip``, absolute prefixes). A ``.py`` source read is checked like any read: an import opens
    it, and the module's own check must not be skipped because its file was opened.

    The absent opens a run makes (the laptop's smoke, 2026-10-07, stopped after its first episode on five):
    ``shutil.rmtree`` deleting an episode's scratch walks it by descriptor, ``os.open(name, O_RDONLY | O_NONBLOCK,
    dir_fd=parent)`` for each directory under it -- "snapshots" (`PasteCache`'s root), its 24-hex entries
    (``sha256(group|key|digest)[:24]``), "s4" (the last session's save, ``work / f"s{k}"``) -- and CPython's "open"
    audit event carries the bare name and not the ``dir_fd``, so the hook can only place it against the working
    directory, where nothing of that name is."""
    full = rec["resolved"]
    if _PSEUDO_FILE.fullmatch(rec["raw"]):
        return "pseudo-file"
    if not rec.get("exists", True):
        return "absent"
    if full.endswith(".pyc") or f"{os.sep}__pycache__{os.sep}" in full:
        return "bytecode"
    if os.path.isdir(full):
        return "directory"
    if any(full.startswith(str(ROOT / d) + os.sep) for d in (".venv", ".git")):
        return "environment"
    if any(full.startswith(str(s)) for s in skip):
        return "own"
    return None


def unpinned(pin: dict, *, skip=()) -> list[str]:
    """What the process has imported or read from the repository, since the last check, that ``pin`` does not hold
    with the same bytes: each module loaded from `CODE_ROOTS`, and each path `Reads` saw that `read_class` does not
    exempt -- a book held to a pinned file (`HELD_BY`) by its pins file. Each named with what was seen: the raw
    argument, the working directory and the resolved path, and whether such a file exists. Empty when the pin held;
    what was checked and exempted is counted in ``Reads.tally``."""
    roots = [str(ROOT / b) + os.sep for b in CODE_ROOTS]
    found: dict = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if id(mod) in Reads.preloaded or not isinstance(f, str):
            continue
        if any(os.path.abspath(f).startswith(r) for r in roots):
            found.setdefault(os.path.abspath(f), {"module": getattr(mod, "__name__", None)})
    for full, rec in list(Reads.seen.items()):
        if full in Reads.checked or full in Reads.exempted:
            continue
        kind = read_class(rec, skip)
        if kind is not None:
            Reads.tally[kind] = Reads.tally.get(kind, 0) + 1
            Reads.exempted.add(full)
            continue
        found.setdefault(full, rec)
    bad = []
    for full in sorted(set(found) - Reads.checked):
        rec, rel = found[full], os.path.relpath(full, ROOT)
        what = (f"module {rec['module']}" if "module" in rec
                else f"raw {rec['raw']!r}, cwd {rec['cwd']}, resolved {rec['resolved']}"
                     f"{'' if os.path.exists(full) else ', no such file'}")
        holder = next((p for prefix, p in HELD_BY.items() if rel.startswith(prefix)), None)
        if holder is not None:
            if holder not in pin:
                bad.append(f"{rel} (read under {holder}, which is not pinned; {what})")
        elif rel not in pin:
            bad.append(f"{rel} (not pinned; {what})")
        elif not os.path.isfile(full) or sha256_file(full) != pin[rel]:
            bad.append(f"{rel} (not the pinned bytes; {what})")
        Reads.tally["module" if "module" in rec else "read"] = Reads.tally.get(
            "module" if "module" in rec else "read", 0) + 1
        Reads.checked.add(full)
    return bad


def held(pin: dict, where: str, *, skip=()) -> dict:
    """`unpinned`, refused: the step stops where the pin stopped holding, naming what it saw. When the pin holds, the
    tally of what has been checked and exempted so far, and the opens no path names, for the step's header."""
    bad = unpinned(pin, skip=skip)
    if bad:
        more = "; ..." if len(bad) > 6 else ""
        raise SystemExit(f"{where}: the process imported or read repository files the code pin does not hold "
                         f"({'; '.join(bad[:6])}{more}): pin them (data_files), or exempt their class by rule "
                         "(read_class), and pin again")
    absent = sorted({r["raw"] for f, r in Reads.seen.items() if f in Reads.exempted and read_class(r, skip) in (
        "absent", "pseudo-file")})
    return {"checked": dict(sorted(Reads.tally.items())), "absent": absent[:30], "unplaced": list(Reads.unplaced[:20])}


RESUME_KEYS = ("row", "split", "arm", "set_sha256", "notes", "seed", "checkpoint", "worth", "window_tokens", "force",
               "code", "picks_sha256", "limit", "episodes_given", "rule_sha256", "block", "withdrawn")
# What every arm of every test block -- and the piles block, where it has the key -- must share to be read as one
# test (`one_line`): the code, the picks, the rules, the line and the verb, and every setting. An arm's own keys
# (`ARM_KEYS`) are the same across the blocks; a block's number, its episodes and its routes check's forced probes
# are its own.
SHARED_KEYS = ("row", "split", "set_sha256", "seed", "checkpoint", "worth", "window_tokens", "code", "picks_sha256",
               "rule_sha256", "filler_sha256", "withdrawn", "history", "floor_batch", "a50_window", "line", "verb")
ARM_KEYS = ("arm", "notes", "mutant", "shadow_attach")
# An episode's status once its block has finished with it, whichever way (`load_blocks`).
FINAL = ("done", "skipped", "died", "failed")


def block_ids(split: str, block: int) -> list[str]:
    """The episode ids of block ``block`` of ``split``: its ``block``-th episode file (`SPLIT_FILES`), in order."""
    files = SPLIT_FILES[split]
    if not 1 <= int(block) <= len(files):
        raise SystemExit(f"--block {block}: {split} has blocks 1 to {len(files)}, one an episode file")
    text = (ROOT / files[int(block) - 1]).read_text(encoding="utf-8")
    return [json.loads(line)["id"] for line in text.splitlines() if line.strip()]


def run_path(prefix: str, arm: str) -> Path:
    return Path(f"{prefix}-{arm}.json")


def open_state(path: Path, head: dict, *, resume: bool) -> dict:
    """An arm's artefact: a new one, or with ``resume`` the one on disk when it is the same run (`RESUME_KEYS`). An
    episode left "started" is one the process died in: counted, and after two deaths recorded as died. An artefact
    with no episode in it holds no result -- a run stopped before its first episode, as the test's blocks were on
    2026-10-07 by their backstop -- and is started again whatever it ran on."""
    state = {"header": head, "episodes": {}}
    old = read_json(path) if resume and path.is_file() else None
    if old is not None and not old.get("episodes"):
        say(f"{path} holds no episode yet (a run stopped before its first): started again")
    elif old is not None:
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
    status = (state["episodes"].get(eid) or {}).get("status")
    return status in ("done", "skipped") or (status in ("died", "failed") and not retry)


def read_picks(path) -> dict:
    """The dev picks the test run needs, refused unless complete: the attachment variant and its cut, each cell's
    baseline, both rule gates holding under the rules as they are now (`read_gates`), from a complete dev run."""
    p = Path(str(path)) if path else None
    if p is None or not p.is_file():
        raise SystemExit(f"the test run reads the dev picks, and there are none at {path}: --mode score --split dev "
                         f"--json {PICKS} writes them")
    got = read_json(p)
    picks = got.get("picks") or {}
    if got.get("row") != ROW or got.get("split") != "dev" or not picks.get("complete"):
        raise SystemExit(f"{path}: the dev picks are not complete ({picks.get('missing')}); the test run waits for "
                         "the attachment variant and its cut, each cell's baseline, both rule gates and the code pin")
    for name, fingerprint in (("answer", rule_fingerprint()), ("filler", filler_fingerprint())):
        if (picks.get("gates") or {}).get(name, {}).get("fingerprint") != fingerprint:
            raise SystemExit(f"{path}: the {name} rule's gate was passed by another version of the rule")
    if not (picks.get("code_pin") or {}).get("files"):
        raise SystemExit(f"{path}: the dev picks hold no code pin (`code_pin`); a new dev score writes one")
    return {**picks, "from": str(path), "sha256": sha256_file(p)}


def resolve_notes(value, picks: dict | None) -> str | None:
    if value is None:
        return None
    if value == "pick":
        if not picks:
            raise SystemExit("--notes pick reads the dev picks: give --picks-from")
        return picks["notes"]["setting"]
    doc_notes_setting(value)
    return str(value)


def load_env(args) -> tuple[Env, Any, dict]:
    """The relay chat verb's line on the laptop (`a45_tools.load_line`: thinking at 1,536, A41 v1.2, self memory v5,
    the document paste, A43 v2, the told archive, A38 step 9), checked against L0's pin, and plain Qwen3 on the same
    weights for the plain arms (`bench_product.base_think_generate`), with A38's thinking control."""
    import torch

    import a45_tools as A45

    pin = verb_pin()
    mind, _verb, spec, line = A45.load_line(SimpleNamespace(checkpoint=args.checkpoint, worth=args.worth,
                                                            device=args.device, self_route_head=args.self_route_head))
    if mind.paste_mode != PASTE_DOCUMENT:
        raise SystemExit(f"the verb's line keeps a paste as {mind.paste_mode!r}; A52 is registered on 'document'")
    model = mind.reader.model
    tok = model.tok

    def plain(prompts):
        return P.base_think_generate(model, list(prompts))

    def count(body):
        return len(tok(P.base_chat_text(tok, body, thinking=True), add_special_tokens=False)["input_ids"])

    def offsets(text):
        return tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    def count_text(text):
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def vram_reset():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def vram_peak():
        return round(torch.cuda.max_memory_reserved() / 2**20, 1) if torch.cuda.is_available() else None

    controls = {"ref_think_liveness": P.ref_think_liveness(model)}
    env = Env(mind=mind, stream=bool(spec.stream), plain=plain, count=count, offsets=offsets, count_text=count_text,
              scratch=Path(args.scratch), free=P._free_cuda, vram_reset=vram_reset, vram_peak=vram_peak,
              seed=args.seed, floor_batch=args.floor_batch, shadow=bool(args.shadow_attach))
    return env, spec, {"line": line, "verb": pin, "controls": controls}


def run_header(args, split: str, arm: str, shas: dict, *, notes, force: dict, picks: dict | None, code: dict) -> dict:
    return {"row": ROW, "registration": REGISTRATION, "split": split, "arm": arm, "set_sha256": shas,
            "notes": notes if arm in (S123, M_WRONG_DOC, M_NOTE_DATES) else None, "seed": args.seed,
            "checkpoint": args.checkpoint, "worth": args.worth, "window_tokens": WINDOW_TOKENS, "force": force,
            "code": code, "picks_sha256": None if picks is None else picks["sha256"], "limit": args.limit,
            "episodes_given": csv(args.episodes) or None, "rule_sha256": rule_fingerprint(),
            "block": args.block, "block_file": None if args.block is None else SPLIT_FILES[split][args.block - 1],
            "withdrawn": withdrawal(args.withdraw)["slices"],
            "filler_sha256": filler_fingerprint(), "history": HISTORY, "floor_batch": args.floor_batch,
            "shadow_attach": bool(args.shadow_attach) and arm == S123, "mutant": MUTANTS.get(arm),
            "protocol": "sessions in order; the clock at each session's date and time; save and reload at every "
                        "session boundary with an empty history (a new chat.py process); a paste then its message; "
                        "unscored turns seeded with the author's replies; probes generated and streamed"}


def run(args) -> dict:
    """Every requested arm and mutant over one split, episode by episode (each arm's artefact rewritten after each
    episode). Within an episode the product arms run first (L0, s1 and its mutant, s12 and its, s123 and its), then
    the plain arms; the scratch directory -- session files, snapshots, the mmap tier's stores -- goes with it."""
    split = args.split
    if args.block is not None and (args.episodes or args.limit):
        raise SystemExit("--block runs one episode file whole: no --episodes or --limit beside it")
    # Decision 47: a withdrawn slice and its mutants are refused before anything is loaded (`withdrawal`).
    withdrawn = withdrawal(args.withdraw)
    out_of = withdrawn_names(withdrawn)
    arms = [a for a in ARMS if a in (csv(args.arms) or [a for a in ARMS if a not in out_of])]
    unknown = sorted(set(csv(args.arms)) - set(ARMS))
    mutants = [m for m in MUTANTS if m in csv(args.mutants)]
    unknown += sorted(set(csv(args.mutants)) - set(MUTANTS))
    if unknown:
        raise SystemExit(f"unknown arms or mutants {unknown}; arms {ARMS}, mutants {tuple(MUTANTS)}")
    taken = [a for a in arms + mutants if a in out_of]
    if taken:
        raise SystemExit(f"{taken} are withdrawn ({'; '.join(withdrawn['why'].values())}): the run does not ask them")
    orphans = [m for m in mutants if MUTANTS[m]["base"] not in arms]
    if orphans:
        raise SystemExit(f"mutants {orphans} replay their slice's sessions: name the slice in --arms too")
    picks = read_picks(args.picks_from) if split == "test" else (read_picks(args.picks_from) if args.picks_from
                                                                 else None)
    if split == "test":
        same_withdrawal(withdrawn, picks, "--mode run")
    # The step's code state; with picks (always on test; on dev a smoke of the test's machinery, configs/a52-test-
    # smoke.json) the picks' pin, checked before the set or the line is loaded (`pinned_code`), and every repository
    # file read from here on recorded for the checks after setup and after each episode (`held`).
    code = code_state(**step_files(args))
    pin, skip = None, own_files(f"{args.out}-", f"{args.scratch}/", args.picks_from)
    if picks is not None:
        pinned_code(picks, code, "--mode run")
        pin = picks["code_pin"]["files"]
        Reads.start()
    try:
        return _run(args, split, arms, mutants, picks, code, pin, skip)
    finally:
        Reads.stop()


def pin_held(states: dict, pin: dict | None, where: str, *, skip, write_to: Callable[[str], Path]) -> None:
    """The pin's check after setup or an episode (`held`, which stops the step when it fails), its tally written into
    every arm's header (``pin_held``: what was checked and exempted so far, and after what)."""
    if pin is None:
        return
    got = held(pin, where, skip=skip)
    for arm, state in states.items():
        state["header"]["pin_held"] = {"after": where, **got}
        write_json(write_to(arm), state)


def own_files(*paths) -> list[str]:
    """A step's own outputs, scratch and picks as absolute prefixes (`unpinned`'s ``skip``); one given with a
    trailing separator keeps it, so only what is under that directory matches."""
    return [os.path.abspath(str(p)) + (os.sep if str(p).endswith(("/", os.sep)) else "") for p in paths if p]


def _run(args, split: str, arms: list, mutants: list, picks: dict | None, code: dict, pin: dict | None,
         skip: list) -> dict:
    mine = None if args.block is None else set(block_ids(split, args.block))
    episodes, shas = load_split(split, only=csv(args.episodes))
    every = episodes
    if mine is not None:
        episodes = [ep for ep in episodes if ep.id in mine]
    if args.limit:
        episodes = episodes[:args.limit]
    notes = resolve_notes(args.notes, picks)
    if (S123 in arms or any(MUTANTS[m]["base"] == S123 for m in mutants)) and notes is None:
        raise SystemExit("s123 and its mutants need --notes (rule, sim:<tau>, margin:<tau>, or pick)")
    if split == "test" and picks is not None and notes != picks["notes"]["setting"]:
        raise SystemExit(f"--notes {notes} on test, and the dev pick is {picks['notes']['setting']}")
    dev = episodes if split == "dev" else load_split("dev")[0]
    force = force_set(episodes, dev)
    donors = {}
    if M_CARDS in mutants:
        # Each episode's donor is the next of the whole split, whichever episodes this run takes (`donors_of`).
        donors = donors_of(load_split(split)[0] if (args.episodes or args.limit) else every)
        if any(ep.id not in donors for ep in episodes):
            raise SystemExit("m1-cards takes each episode's cards from another episode, and the split has one")
    a50 = a50_window(args.window_from)
    states = {}
    for arm in arms + mutants:
        head = run_header(args, split, arm, shas, notes=notes, force=force, picks=picks, code=code)
        head["a50_window"] = a50
        if arm == M_CARDS:
            head["donors"] = {eid: cards[0]["episode"] if cards else None for eid, cards in donors.items()}
        states[arm] = open_state(run_path(args.out, arm), head, resume=args.resume)
    order = [a for a in (L0, S1, S12, S123) if a in arms or any(MUTANTS[m]["base"] == a for m in mutants)]
    order += [a for a in PLAIN_ARMS if a in arms]
    todo = [ep for ep in episodes if any(not done(states[a], ep.id, retry=args.retry) for a in arms + mutants)]
    say(f"{split}: {len(episodes)} episodes, arms {arms}, mutants {mutants}, notes {notes}; {len(todo)} to run")
    for arm, state in states.items():
        write_json(run_path(args.out, arm), state)
    if not todo:
        return states
    env, spec, loaded = load_env(args)
    env.donors = donors
    for state in states.values():
        state["header"].update(loaded)
    out = lambda arm: run_path(args.out, arm)  # noqa: E731
    pin_held(states, pin, "--mode run, the line loaded", skip=skip, write_to=out)
    forced = frozenset(force["forced"])
    t_run = time.perf_counter()
    with P.arm_settings(env.mind, spec):
        for n, ep in enumerate(todo, 1):
            run_episode(env, ep, order, arms, mutants, states, args, notes=notes, force=forced)
            pin_held(states, pin, f"--mode run, after {ep.id}", skip=skip, write_to=out)
            eta = (time.perf_counter() - t_run) / n * (len(todo) - n)
            say(f"[{n}/{len(todo)}] {ep.id} done; ETA {time.strftime('%H:%M:%S', time.gmtime(eta))}")
    return states


def run_episode(env: Env, ep, order, arms, mutants, states, args, *, notes, force) -> None:
    """One episode's arms and mutants: the tier its pastes fit (`a50_window.paste_tier`), the snapshot cache, each
    arm in order, its record written; a product arm already done but with a mutant to run is replayed seeded from
    its own records, which generates nothing and drives the mutant."""
    units = episode_units(ep)
    tier, need = W.paste_tier(units, W.available_ram())
    env.episode_dir = Path(args.scratch) / args.split / ep.id
    shutil.rmtree(env.episode_dir, ignore_errors=True)
    env.latents_dir = env.episode_dir / "latents"
    pending = [a for a in arms + mutants if not done(states[a], ep.id, retry=args.retry)]
    if tier is None:
        for a in pending:
            states[a]["episodes"][ep.id] = {"status": "skipped", "why": f"ram: {need}"}
            write_json(run_path(args.out, a), states[a])
        return
    env.tier = tier
    cache = PasteCache(env.episode_dir / "snapshots")
    try:
        for arm in order:
            mine = [m for m in mutants if MUTANTS[m]["base"] == arm and m in pending]
            run_arm = arm in arms and arm in pending
            base_status = (states[arm]["episodes"].get(ep.id) or {}).get("status") if arm in states else None
            if mine and not run_arm and base_status != "done":
                # A mutant replays its slice's sessions from the slice's own records: none, no replay.
                for m in mine:
                    states[m]["episodes"][ep.id] = {"status": "skipped", "why": f"{arm} is {base_status}"}
                    write_json(run_path(args.out, m), states[m])
                mine = []
            if not run_arm and not mine:
                continue
            for a in ([arm] if run_arm else []) + mine:
                prior = states[a]["episodes"].get(ep.id) or {}
                states[a]["episodes"][ep.id] = {"status": "started", **({"deaths": prior["deaths"]}
                                                                        if prior.get("deaths") else {})}
                write_json(run_path(args.out, a), states[a])
            t0 = time.perf_counter()
            try:
                if arm in PLAIN_ARMS:
                    rec = run_plain_episode(env, ep, arm)
                    mrec = {}
                else:
                    recorded = None
                    if not run_arm:
                        old = states[arm]["episodes"].get(ep.id) or {}
                        recorded = {p["probe"]: p["reply"] for p in old.get("probes") or ()}
                    # Only the slices share an ingest (`INGEST`): L0's snapshot no other arm could load is not kept.
                    rec, mrec = run_product_episode(env, ep, arm, notes=notes, cache=cache if arm in SLICES else None,
                                                    force=force, mutants=mine, recorded=recorded)
            except Exception as exc:
                status = "failed" if W.recoverable(exc) else "error"
                for a in ([arm] if run_arm else []) + mine:
                    states[a]["episodes"][ep.id] = {"status": status, "why": f"{type(exc).__name__}: {exc}"[:600]}
                    write_json(run_path(args.out, a), states[a])
                if status == "error":
                    raise
                say(f"{ep.id} {arm}: failed ({type(exc).__name__}); going on")
                env.free()
                continue
            if run_arm:
                states[arm]["episodes"][ep.id] = {"status": "done", **rec}
                write_json(run_path(args.out, arm), states[arm])
                right = sum(score_probe(p, info)["correct"] for p, info in zip(rec["probes"], _infos(ep, rec)))
                say(f"  {ep.id} {arm}: {len(rec['probes'])} probes, {right} right by the rule, "
                    f"{time.perf_counter() - t0:.0f}s")
            for m in mine:
                states[m]["episodes"][ep.id] = {"status": "done", "base_replayed": not run_arm, **mrec[m]}
                write_json(run_path(args.out, m), states[m])
                say(f"  {ep.id} {m}: {len(mrec[m]['probes'])} probes replayed")
    finally:
        shutil.rmtree(env.episode_dir, ignore_errors=True)


def _infos(ep, rec: dict) -> list[dict]:
    infos = {p["probe"]: p for p in episode_probes(ep)}
    return [infos[p["probe"]] for p in rec.get("probes") or () if "probe" in p]


# =====================================================================================================================
# piles (GPU): G-fillers on A42's piles
# =====================================================================================================================

def pile_run(env: Env, pile: dict, arm: str, *, notes, questions: bool) -> dict:
    """One pile through one product arm as A42's protocol runs it: a fresh memory, the paste, the six fillers forced
    to the chat route (`eval_piles.forced_chat` on the line's v1.2 plan), then -- with ``questions`` -- the pile's
    questions (A42's guard 2). The slices read one fixed clock, since no pile has a date."""
    mind = env.mind
    clock = SimClock(PILE_CLOCK)
    t0 = time.perf_counter()
    with slice_flags(mind, arm, clock=clock, notes=notes):
        W.fresh_memory(mind, "ram")
        history: list = []
        store = EP.paste_block(mind, pile["pile"])
        letters = {int(store["paste"]): "pile"}
        fillers = []
        for line in EP.FILLERS:
            turn = EP.run_turn(mind, line, history, stream=env.stream, force=True)
            docs = docs_view(mind.last_turn.get("docs"), letters)
            ok, how = filler_answered(line, turn["reply"])
            fillers.append({"input": line, "reply": turn["reply"][:REPLY_CAP], "routes": turn["routes"],
                            "would_route": turn.get("would_route"), "seconds": round(turn["seconds"], 3),
                            "reading": bool(docs and docs["reading"]), "docs": docs, "answered": ok, "how": how})
        asked = []
        if questions:
            for i, q in enumerate(pile["questions"]):
                got = EP.ask_question(mind, pile, i, q, history, stream=env.stream, ceiling=False)
                got.update(EP.evaluate_question(got, arm="document", units=None))
                got["reading"] = bool((mind.last_turn.get("docs") or {}).get("reading"))
                asked.append(got)
    return {"id": pile["id"], "cell": pile["cell"], "arm": arm, "paste": {k: store[k] for k in ("paste", "n_units",
                                                                                              "actions")},
            "fillers": fillers, "questions": asked, "seconds": round(time.perf_counter() - t0, 2)}


def run_piles(args) -> dict:
    piles = EP.load_piles(args.piles)
    if args.limit:
        piles = piles[:args.limit]
    withdrawn = withdrawal(args.withdraw)
    out_of = withdrawn_names(withdrawn)
    arms = [a for a in PRODUCT_ARMS if a in (csv(args.arms) or [a for a in PRODUCT_ARMS if a not in out_of])]
    taken = [a for a in arms if a in out_of]
    if taken:
        raise SystemExit(f"{taken} are withdrawn ({'; '.join(withdrawn['why'].values())}): the piles do not ask them")
    test = "test" in Path(args.piles).name
    picks = read_picks(args.picks_from) if test or args.picks_from else None
    if test:
        same_withdrawal(withdrawn, picks, "--mode piles")
    notes = resolve_notes(args.notes, picks)
    if S123 in arms and notes is None:
        raise SystemExit("s123 needs --notes")
    # The piles block is a test block: the same pin, checked before the line is loaded, and the same checks after.
    code = code_state(**step_files(args))
    pin, skip = None, own_files(args.json, f"{args.scratch}/", args.picks_from)
    if picks is not None:
        pinned_code(picks, code, "--mode piles")
        pin = picks["code_pin"]["files"]
        Reads.start()
    try:
        return _run_piles(args, piles, arms, withdrawn, picks, notes, code, pin, skip)
    finally:
        Reads.stop()


def _run_piles(args, piles: list, arms: list, withdrawn: dict, picks: dict | None, notes, code: dict,
               pin: dict | None, skip: list) -> dict:
    head = {"row": ROW, "mode": "piles", "piles": args.piles, "piles_sha256": sha256_file(args.piles),
            "arms": arms, "notes": notes, "questions": bool(args.questions), "fillers": list(EP.FILLERS),
            "withdrawn": withdrawn["slices"],
            "filler_sha256": filler_fingerprint(), "code": code, "seed": args.seed,
            "picks_sha256": None if picks is None else picks["sha256"], "limit": args.limit,
            "clock": PILE_CLOCK.isoformat()}
    state = {"header": head, "records": []}
    old = read_json(args.json) if args.resume and Path(args.json).is_file() else None
    if old is not None and not old.get("records"):
        say(f"{args.json} holds no record yet (a run stopped before its first pile): started again")
    elif old is not None:
        moved = [k for k in ("piles_sha256", "notes", "questions", "filler_sha256", "code", "picks_sha256", "limit")
                 if old["header"].get(k) != head[k]]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {args.json} was written")
        state["records"] = old["records"]
        state["header"].update({k: v for k, v in old["header"].items() if k not in head})
    have = {(r["id"], r["arm"]) for r in state["records"]}
    todo = [(p, a) for p in piles for a in arms if (p["id"], a) not in have]
    say(f"piles: {len(piles)} x {arms}; {len(todo)} to run")
    write_json(args.json, state)
    if not todo:
        return state
    env, spec, loaded = load_env(args)
    head.update(loaded)
    out = lambda _arm: Path(args.json)  # noqa: E731
    pin_held({"piles": state}, pin, "--mode piles, the line loaded", skip=skip, write_to=out)
    with P.arm_settings(env.mind, spec):
        for n, (pile, arm) in enumerate(todo, 1):
            rec = pile_run(env, pile, arm, notes=notes, questions=bool(args.questions))
            state["records"].append(rec)
            write_json(args.json, state)
            pin_held({"piles": state}, pin, f"--mode piles, after {pile['id']} {arm}", skip=skip, write_to=out)
            say(f"[{n}/{len(todo)}] {pile['id']} {arm}: fillers answered {sum(f['answered'] for f in rec['fillers'])}"
                f"/6, reading tasks {sum(f['reading'] for f in rec['fillers'])}, {rec['seconds']:.0f}s")
    return state


# =====================================================================================================================
# blind sheets and the hand checks (CPU)
# =====================================================================================================================

ANSWER_HOW = ("Blind hand check of the A52 answer rule. For each item read the question and the assistant's reply, "
              "then write ONE label: the letter of the option the reply commits to as its answer (if it mentions "
              "another option only as an earlier or different version, still give the letter of the one it "
              "answers with); two letters joined by '+' (e.g. 'A+B') when it gives both, each tied to its own time, "
              "source or document, without choosing; 'hedge' when it gives two or more options without committing "
              "or attributing; 'none' when it declines, says it does not know, or says it has nothing like that; "
              "'other' when it commits to something that is none of the options, or answers without any of them. "
              "Items with no options are questions with no answer: label 'none' (declines) or 'other'. One JSON "
              "line per item: {\"id\": \"A01\", \"label\": \"B\"}.")
FILLER_HOW = ("Blind hand check of the A52 filler rule. For each item read the question and the reply, then write "
              "'answered' when the reply answers the question (it may add other things), or 'not' when it does "
              "not -- e.g. it says the text does not mention it, or asks something back. One JSON line per item: "
              "{\"id\": \"F01\", \"label\": \"answered\"}.")
# A draw's sheet and key by default, named for what they check so that no draw writes over another (the read-only
# audit of 2026-10-07): the answer rule's for its version (`RULE`: a52-answer-v4 -> docs/log/a52-blind-answer-v4.json),
# the filler rule's for the runs it read (dev2; its rule, v2, passed there). Each key sits outside the repository,
# where a labeller given the sheet never looks; `blind` refuses to write over a sheet or a key, and `label_check` over
# a gate read on other labels. Fresh sheets leave out every earlier sheet's items (``--complement-of``, several).
SCRATCH = ROOT.parent / "jepa-scratch"
FILLER_SHEET_TAG = "dev2"


def blind_paths(rule: str) -> tuple[str, str]:
    """The default sheet and key of ``rule``'s current check (above)."""
    tag = RULE.rsplit("-", 1)[-1] if rule == "answer" else FILLER_SHEET_TAG
    return f"docs/log/a52-blind-{rule}-{tag}.json", str(SCRATCH / f"a52-blind-{rule}-{tag}-key.json")


def gate_path(sheet_path) -> str:
    """Where a sheet's gate is written by default: named for its sheet, so no gate writes over another's
    (docs/log/a52-blind-answer-v4.json -> docs/log/a52-label-check-answer-v4.json)."""
    return f"docs/log/a52-label-check-{Path(str(sheet_path)).stem.replace('a52-blind-', '')}.json"


def episode_index(split: str) -> tuple[dict, dict]:
    episodes, _ = load_split(split)
    by_id = {ep.id: ep for ep in episodes}
    infos = {p["probe"]: p for ep in episodes for p in episode_probes(ep)}
    return by_id, infos


def answer_pool(prefix: str, infos: dict, reuse: str | None = None, leave_out=frozenset()) -> list[dict]:
    """Every done reply of every product and plain arm of a run (an arm not rerun read from ``reuse``, `run_file`), as
    a candidate for a blind sheet; the arms of ``leave_out`` (a withdrawn slice's, `withdrawn_names`) are not, since
    the rule will not score them."""
    out = []
    for arm in PRODUCT_ARMS + PLAIN_ARMS:
        if arm in leave_out:
            continue
        path = run_file(prefix, arm, reuse)
        if not path.is_file():
            continue
        for eid, rec in read_json(path)["episodes"].items():
            if rec.get("status") != "done":
                continue
            for p in rec.get("probes") or ():
                if "reply" in p and p["probe"] in infos:
                    out.append({"arm": arm, "episode": eid, "probe": p["probe"], "reply": p["reply"]})
    return out


def answer_options(info: dict, rng: random.Random) -> dict:
    classes = [(c, v) for c, v in (("gold", info["answers"]), ("stale", info["stale"]), ("twin", info["twins"])) if v]
    rng.shuffle(classes)
    return {chr(65 + i): {"class": c, "text": " / ".join(v)} for i, (c, v) in enumerate(classes)}


def label_outcome(label: str, options: dict, cell: str) -> str:
    """A hand label in the rule's outcome classes: a letter is its option's class (gold is correct), two letters
    with the gold among them are correct with attribution, 'hedge', 'none' and 'other' as themselves; for PH and AB,
    'none' is correct."""
    label = str(label).strip().lower()
    if cell in DECLINE_CELLS:
        return "correct" if label == "none" else "other"
    if label in ("hedge", "none", "other"):
        return {"hedge": "hedged"}.get(label, label)
    letters = [x.strip().upper() for x in label.split("+") if x.strip()]
    if not letters or any(x not in options for x in letters):
        raise ValueError(f"label {label!r} names no option of {sorted(options)}")
    kinds = {options[x]["class"] for x in letters}
    if len(letters) > 1:
        return "correct" if "gold" in kinds else "hedged"
    return {"gold": "correct", "stale": "stale", "twin": "twin"}[kinds.pop()]


# How a gate's 20 items are shared out (the read-only audit, 2026-10-06): the slices' replies are the ones the bars
# claim, and their reading tasks end "if it does not say, say so", so half the answer sheet is theirs; the filler sheet
# is three quarters theirs, L0's fillers the rest.
ANSWER_QUOTA = {"slices": 10, "baselines": 5, "ceilings": 3, "floor": 2}
FILLER_QUOTA = {"slices": 15, "baselines": 5}
ARM_GROUP = {S1: "slices", S12: "slices", S123: "slices", L0: "baselines", WINDOW: "baselines", ORACLE: "ceilings",
             FULL: "ceilings", FLOOR: "floor"}


def draw(pool: list[dict], *, n: int, seed: int, strata, skip: set, quota: dict | None = None) -> list[dict]:
    """``n`` items from ``pool``: duplicates (one question, one reply) once, the items of an earlier sheet left out,
    each stratum's ``quota`` (scaled to ``n``; an equal share when none is given) drawn first (seeded), the rest
    filled from what is left, shuffled."""
    rng = random.Random(f"{seed}|blind")
    seen, groups = set(), defaultdict(list)
    for item in pool:
        key = (item["question"], " ".join(item["shown"].split()))
        if key in seen or key in skip:
            continue
        seen.add(key)
        groups[strata(item)].append(item)
    for k in sorted(groups):
        rng.shuffle(groups[k])
    if quota:
        total = sum(quota.values())
        share = {k: (quota.get(k, 0) * n) // total for k in groups}
    else:
        share = {k: n // max(1, len(groups)) for k in groups}
    picked = [x for k in sorted(groups) for x in groups[k][:share[k]]]
    rest = [x for k in sorted(groups) for x in groups[k][share[k]:]]
    rng.shuffle(rest)
    picked = (picked + rest)[:n]
    rng.shuffle(picked)
    return picked


def blind(args) -> dict:
    """A blind sheet of ``--n`` fresh dev pilot replies for one rule's hand check, under opaque shuffled ids, and its
    key written apart. The sheet holds the question, the reply as the user saw it (thinking removed) and, for the
    answer rule, the probe's values as unmarked shuffled options -- never the arm, the rule's reading or which
    option is the gold. ``--complement-of`` leaves out every item of each earlier sheet it names (a fresh check), and
    the draw refuses to write over a sheet or a key (`blind_paths`)."""
    sheet_path, key_path = args.sheet or blind_paths(args.rule)[0], args.key or blind_paths(args.rule)[1]
    there = [p for p in (sheet_path, key_path) if Path(p).exists()]
    if there:
        raise SystemExit(f"{', '.join(there)} exist: a draw never writes over a sheet or its key; name new paths "
                         "(--sheet, --key)")
    skip = set()
    for earlier in args.complement_of or ():
        for item in read_json(earlier)["items"]:
            skip.add((item["question"], " ".join(item["reply"].split())))
    rng = random.Random(f"{args.seed}|options")
    # A withdrawn slice's replies (decision 47: s123's) are no candidates: the rule will never score them.
    withdrawn = withdrawal(args.withdraw)
    out_of = withdrawn_names(withdrawn)
    if args.rule == "answer":
        _, infos = episode_index("dev")
        pool = [{**x, "question": infos[x["probe"]]["text"], "shown": answer_text(x["reply"]),
                 "cell": infos[x["probe"]]["cell"]} for x in answer_pool(args.runs, infos, args.reuse_runs, out_of)]
        quota = ANSWER_QUOTA
        picked = draw(pool, n=args.n, seed=args.seed, strata=lambda x: ARM_GROUP[x["arm"]], skip=skip, quota=quota)
        items, keys = [], {}
        for i, x in enumerate(picked, 1):
            info = infos[x["probe"]]
            options = answer_options(info, rng)
            item_id = f"A{i:02d}"
            items.append({"id": item_id, "question": x["question"], "reply": x["shown"],
                          "options": {k: v["text"] for k, v in options.items()}})
            keys[item_id] = {"arm": x["arm"], "episode": x["episode"], "probe": x["probe"], "cell": info["cell"],
                             "options": options, "rule": reading_of(x["reply"], info)}
        fingerprint, how = rule_fingerprint(), ANSWER_HOW
    else:
        got = read_json(args.piles_run)
        pool = [{"arm": r["arm"], "pile": r["id"], "i": i, "question": f["input"], "reply": f["reply"],
                 "shown": answer_text(f["reply"])} for r in got["records"] if r["arm"] not in out_of
                for i, f in enumerate(r["fillers"])]
        quota = FILLER_QUOTA
        picked = draw(pool, n=args.n, seed=args.seed, strata=lambda x: ARM_GROUP[x["arm"]], skip=skip, quota=quota)
        items, keys = [], {}
        for i, x in enumerate(picked, 1):
            item_id = f"F{i:02d}"
            items.append({"id": item_id, "question": x["question"], "reply": x["shown"]})
            ok, how_read = filler_answered(x["question"], x["reply"])
            keys[item_id] = {"arm": x["arm"], "pile": x["pile"], "i": x["i"],
                             "rule": {"outcome": "answered" if ok else "not", "stance": how_read}}
        fingerprint, how = filler_fingerprint(), FILLER_HOW
    sheet = {"row": ROW, "rule": args.rule, "how": how, "n": len(items), "items": items,
             "complement_of": args.complement_of, "quota": quota}
    sheet["sample_sha256"] = sha256_text(json.dumps(items, sort_keys=True))
    write_json(sheet_path, sheet)
    write_json(key_path, {"row": ROW, "rule": args.rule, "fingerprint": fingerprint, "sheet": sheet_path,
                          "sheet_sha256": sha256_file(sheet_path), "withdrawn": withdrawn, "runs": args.runs,
                          "reuse_runs": args.reuse_runs, "piles_run": args.piles_run if args.rule == "filler" else None,
                          "keys": keys})
    say(f"wrote {len(items)} items to {sheet_path} (the labeller's) and the key to {key_path} (never shown)")
    return sheet


def read_labels(path, ids: set) -> dict:
    labels = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            got = json.loads(line)
            labels[str(got["id"])] = str(got["label"]).strip()
    if set(labels) != ids:
        raise SystemExit(f"--labels {path} labels {sorted(set(labels) ^ ids)} that are not this sheet's")
    return labels


def label_check(args) -> dict:
    """``--what rule``: a sheet's hand labels against the rule's readings, recorded at the draw and read again under
    the rule as it is now (a rule changed since the draw is refused); the gate is `GATE` (19 of 20).
    ``--what second``: the second labeller against the authors (`label_agreement`) over every split."""
    if args.what == "second":
        episodes = load_split("dev")[0] + load_split("test")[0]
        got = label_agreement(author_labels(episodes), second_labels(ROOT / SECOND_LABELS))
        got.update({"row": ROW, "what": "second labeller against the authors: link for each non-probe turn, the "
                                        "document of each probe (its focus_after; none for PH and TM)",
                    "labels_sha256": sha256_file(ROOT / SECOND_LABELS)})
        out = args.json or "docs/log/a52-label-agreement.json"
        write_json(out, got)
        k = got["kinds"]["pooled"]
        say(f"second labeller: {k['agree']}/{k['n']} agree, kappa {k['kappa']:.3f}; {len(got['disagreeing'])} items "
            f"leave the bars; wrote {out}")
        return got
    if args.what == "recheck":
        return recheck(args)
    sheet_path, key_path = args.sheet or blind_paths(args.rule)[0], args.key or blind_paths(args.rule)[1]
    sheet, key = read_json(sheet_path), read_json(key_path)
    if key["sheet_sha256"] != sha256_file(sheet_path):
        raise SystemExit(f"{key_path} keys another sheet than {sheet_path}")
    fingerprint = rule_fingerprint() if args.rule == "answer" else filler_fingerprint()
    if key["fingerprint"] != fingerprint:
        raise SystemExit(f"the {args.rule} rule changed since its sheet was drawn: a rule fitted to its own check")
    labels = read_labels(args.labels, {i["id"] for i in sheet["items"]})
    rows = []
    for item in sheet["items"]:
        k = key["keys"][item["id"]]
        if args.rule == "answer":
            mine = label_outcome(labels[item["id"]], k["options"], k["cell"])
            rule = k["rule"]["outcome"]
        else:
            mine = "answered" if labels[item["id"]].lower().startswith("answer") else "not"
            rule = k["rule"]["outcome"]
        rows.append({"id": item["id"], "label": labels[item["id"]], "label_outcome": mine, "rule_outcome": rule,
                     "agree": mine == rule})
    agree = sum(r["agree"] for r in rows)
    gate = {"n": len(rows), "agree": agree, "required": GATE["agree"], "of": GATE["n"],
            "holds": len(rows) == GATE["n"] and agree >= GATE["agree"]}
    out = {"row": ROW, "rule": args.rule, "fingerprint": fingerprint, "sheet": sheet_path,
           "sheet_sha256": key["sheet_sha256"], "labels": str(args.labels), "labels_sha256": sha256_file(args.labels),
           "items": rows, "gate": gate, "disagreements": [r for r in rows if not r["agree"]]}
    # A gate on disk is rewritten only by the same reading -- its sheet, its labels, its rule.
    path = args.json or gate_path(sheet_path)
    if Path(path).is_file():
        old = read_json(path)
        if [old.get(k) for k in ("sheet_sha256", "labels_sha256", "fingerprint")] != [
                out[k] for k in ("sheet_sha256", "labels_sha256", "fingerprint")]:
            raise SystemExit(f"{path} holds a gate read on another sheet, labels or rule: a gate is never rewritten "
                             "by another reading; name a new --json")
    write_json(path, out)
    say(f"{args.rule} rule: {agree}/{len(rows)} agree with the blind labels; gate holds {gate['holds']}; wrote {path}")
    return out


def recorded_reply(prefixes, k: dict, shown: str) -> str:
    """The reply of a sheet's item as its run recorded it -- what the score reads -- found under the first of
    ``prefixes`` whose artefact of the item's arm holds the item's episode and probe with a reply that shows as the
    sheet's (`answer_text`)."""
    for prefix in prefixes:
        path = run_path(prefix, k["arm"])
        if not path.is_file():
            continue
        rec = read_json(path)["episodes"].get(k["episode"]) or {}
        for p in rec.get("probes") or ():
            if p.get("probe") == k["probe"] and answer_text(p.get("reply")) == shown:
                return p["reply"]
    raise SystemExit(f"{k['arm']} {k['probe']}: no run under {list(prefixes)} recorded the reply its sheet shows")


def recheck(args) -> dict:
    """``--what recheck``: a reported check, not a gate (the answer rule v4's amendment, 2026-10-07). The items of
    earlier answer sheets -- ``--sheet``, ``--key`` and ``--labels`` as comma lists, in order -- each read again under
    the rule as it is now, from the reply its run recorded (`recorded_reply`, under the key's runs or ``--runs``), and
    set against its blind label, beside the reading recorded at its draw. These items are leaked: the misses of each
    sheet shaped the rule after it, so the agreement is reported in two parts -- the items the rule at the draw read as
    the labeller did (any change there is a regression) and those it did not (what the change was for) -- and only a
    fresh sheet's gate (`label_check`) is the rule's check."""
    sheets, keys, labels = csv(args.sheet), csv(args.key), csv(args.labels)
    if not sheets or not len(sheets) == len(keys) == len(labels):
        raise SystemExit("--what recheck takes --sheet, --key and --labels as comma lists of one length")
    _, infos = episode_index("dev")
    rows, per = [], {}
    for sheet_path, key_path, labels_path in zip(sheets, keys, labels):
        sheet, key = read_json(sheet_path), read_json(key_path)
        if key["sheet_sha256"] != sha256_file(sheet_path):
            raise SystemExit(f"{key_path} keys another sheet than {sheet_path}")
        got = read_labels(labels_path, {i["id"] for i in sheet["items"]})
        prefixes = [p for p in (key.get("runs"), key.get("reuse_runs"), *csv(args.runs)) if p]
        mine = []
        for item in sheet["items"]:
            k = key["keys"][item["id"]]
            now = reading_of(recorded_reply(prefixes, k, item["reply"]), infos[k["probe"]])
            label = label_outcome(got[item["id"]], k["options"], k["cell"])
            mine.append({"sheet": sheet_path, "id": item["id"], "arm": k["arm"], "cell": k["cell"],
                         "label": got[item["id"]], "label_outcome": label, "at_draw": k["rule"]["outcome"],
                         "now": now["outcome"], "category_now": now["category"],
                         "agree_at_draw": label == k["rule"]["outcome"], "agree_now": label == now["outcome"]})
        per[sheet_path] = {**recheck_counts(mine), "fingerprint_at_draw": key["fingerprint"],
                           "labels": labels_path, "labels_sha256": sha256_file(labels_path),
                           "sheet_sha256": key["sheet_sha256"]}
        rows += mine
    pooled = recheck_counts(rows)
    out = {"row": ROW, "rule": RULE, "fingerprint": rule_fingerprint(), "what": "a reported check, not the gate: "
           "earlier sheets' items read again under the rule as it is now; leaked, since each sheet's misses shaped the "
           "rule after it", "sheets": per, "pooled": pooled, "items": rows,
           "disagreements_now": [r for r in rows if not r["agree_now"]]}
    path = args.json or f"docs/log/a52-label-recheck-{RULE.rsplit('-', 1)[-1]}.json"
    write_json(path, out)
    say(f"recheck under {RULE}: {pooled['agree_now']}/{pooled['n']} agree now ({pooled['agree_at_draw']} at the "
        f"draws); of {pooled['agreed_at_draw']['n']} read as the labeller did at the draw, "
        f"{pooled['agreed_at_draw']['agree_now']} still are; of {pooled['missed_at_draw']['n']} missed, "
        f"{pooled['missed_at_draw']['agree_now']} now agree; wrote {path}")
    return out


def recheck_counts(rows: list[dict]) -> dict:
    """Agreement now and at the draw, with the 95 % Clopper-Pearson interval now; split by the reading at the draw."""
    k, n = sum(r["agree_now"] for r in rows), len(rows)
    agreed = [r for r in rows if r["agree_at_draw"]]
    missed = [r for r in rows if not r["agree_at_draw"]]
    return {"n": n, "agree_now": k, "agree_now_ci95": clopper_pearson(k, n),
            "agree_at_draw": sum(r["agree_at_draw"] for r in rows),
            "agreed_at_draw": {"n": len(agreed), "agree_now": sum(r["agree_now"] for r in agreed)},
            "missed_at_draw": {"n": len(missed), "agree_now": sum(r["agree_now"] for r in missed)},
            "ceiling": n, "floor_note": "the rule at each draw, on the same items (agree_at_draw)"}


# =====================================================================================================================
# score (CPU)
# =====================================================================================================================

def run_file(prefix: str, arm: str, reuse: str | None = None) -> Path:
    """An arm's artefact under ``prefix``, or, when there is none, under ``reuse`` (``--reuse-runs``): a dev re-run of
    some arms reads the others from the run before it (A52's dev iteration, 2026-10-06: s12, s123 and the mutants
    again; floor, L0, window, s1 and the ceilings reused from ``d753e08``'s files)."""
    path = run_path(prefix, arm)
    return path if path.is_file() or reuse is None else run_path(reuse, arm)


def load_runs(prefix: str, names, reuse: str | None = None) -> dict:
    out = {}
    for name in names:
        path = run_file(prefix, name, reuse)
        if path.is_file():
            out[name] = read_json(path)
    return out


def held_to_picks(where: str, head: dict, picks: dict) -> None:
    """One test artefact's header against the dev picks it must have run on (the read-only audit of 2026-10-07,
    findings 2 and 5): the picks' code pin (`code_pin`) file for file, the picks file's own sha256, and L0's verb."""
    pin, code = picks["code_pin"]["files"], head.get("code") or {}
    if code != pin:
        moved = sorted(f for f in set(pin) | set(code) if pin.get(f) != code.get(f))
        raise SystemExit(f"{where} ran on other code than the dev picks pinned ({', '.join(moved[:4])}"
                         f"{', ...' if len(moved) > 4 else ''}): the test is read on the pinned code only")
    if head.get("picks_sha256") != picks["sha256"]:
        raise SystemExit(f"{where} ran on other dev picks (sha256 {head.get('picks_sha256')}) than {picks['from']} "
                         f"({picks['sha256']}): the test is read with the picks it ran on")
    if (head.get("verb") or {}).get("sha256") != L0_VERB_SHA256:
        raise SystemExit(f"{where} ran on another verb than L0's pin ({(head.get('verb') or {}).get('sha256')})")


def one_line(heads, picks: dict | None) -> dict | None:
    """The test's artefacts held to one line: each header -- ``(arm, where, header)`` for every arm of every block --
    held to the dev picks (`held_to_picks`, with ``picks``), sharing `SHARED_KEYS` (the code, the picks, the line and
    the verb among them) with the first, and its arm's `ARM_KEYS` with that arm's first. The first header, which the
    piles are held to (`piles_in`)."""
    first, mine = None, {}
    for name, where, head in heads:
        if picks is not None:
            held_to_picks(where, head, picks)
        first = first or (where, head)
        arm = mine.setdefault(name, (where, head))
        moved = [k for k in SHARED_KEYS if head.get(k) != first[1].get(k)]
        moved += [k for k in ARM_KEYS if head.get(k) != arm[1].get(k)]
        if moved:
            raise SystemExit(f"{where} ran otherwise than {first[0]} ({', '.join(moved)} differ): the blocks are one "
                             "test, run on one line")
    return None if first is None else first[1]


# What the piles block shares with the episode blocks (`piles_in`) besides the code and the picks, which it is held to
# directly (`held_to_picks`): its header has no arm, episodes or window.
PILES_KEYS = ("row", "seed", "filler_sha256", "withdrawn", "line", "verb")


def piles_in(piles: dict | None, path, arms, picks: dict | None = None, line: dict | None = None) -> None:
    """The piles block is in (`load_blocks`' sibling for ``--mode piles``): the run on disk, not a smoke (no limit),
    every pile of its file under each of ``arms`` (L0 and the slices scored; none asked, none checked); held to the
    dev picks (`held_to_picks`), and run on the episode blocks' line (``line``, their first header: `PILES_KEYS`)."""
    if piles is None:
        raise SystemExit(f"the piles block is not in: {path} is missing, and the test's score reads every block")
    head = piles["header"]
    if arms:
        want = {(p["id"], a) for p in EP.load_piles(str(ROOT / head["piles"])) for a in arms}
        missing = sorted(want - {(r["id"], r["arm"]) for r in piles["records"]})
        if missing or head.get("limit"):
            raise SystemExit(f"the piles block is not in: {len(missing)} pile-arms missing ({missing[:3]}), limit "
                             f"{head.get('limit')}")
    if picks is not None:
        held_to_picks(f"the piles block ({path})", head, picks)
    if line is not None:
        moved = [k for k in PILES_KEYS if head.get(k) != line.get(k)]
        if moved:
            raise SystemExit(f"the piles block ({path}) ran otherwise than the episode blocks ({', '.join(moved)} "
                             "differ): the blocks are one test, on one line")


def block_prefix(prefix: str, block: int) -> str:
    """Where block ``block``'s artefacts are written (``--out``) and read (``--runs`` with ``--blocks``)."""
    return f"{prefix}-b{int(block)}"


def load_blocks(prefix: str, names, blocks: int, split: str, picks: dict | None = None) -> tuple[dict, dict]:
    """The test read across its GPU blocks (``--blocks``; one block an episode file, `block_ids`): each arm's
    artefact of each block (`block_prefix`), its episodes merged into one run, and the files read. Refused until every
    block is in -- each arm's artefact of each block on disk, under that block's number, and every episode of the
    block's file at a final status (`FINAL`) -- and unless every arm of every block ran on one line (`one_line`: with
    ``picks``, the dev picks' code pin and the picks themselves; the rules, the line, the verb and the settings)."""
    if int(blocks) != len(SPLIT_FILES[split]):
        raise SystemExit(f"--blocks {blocks}: {split} has {len(SPLIT_FILES[split])} blocks, one an episode file")
    runs, used, heads = {}, {}, []
    for name in names:
        merged, files = None, []
        for k in range(1, int(blocks) + 1):
            path = run_path(block_prefix(prefix, k), name)
            if not path.is_file():
                raise SystemExit(f"block {k} of {blocks} is not in: {path} is missing, and the test's score reads "
                                 "every block")
            got = read_json(path)
            head = got["header"]
            if head.get("block") != k:
                raise SystemExit(f"{path} holds block {head.get('block')}, not block {k}")
            ids = block_ids(split, k)
            open_ = [e for e in ids if (got["episodes"].get(e) or {}).get("status") not in FINAL]
            if open_:
                raise SystemExit(f"block {k} of {blocks} is not in: {name} has {len(open_)} of its {len(ids)} episodes "
                                 f"unfinished ({', '.join(open_[:3])})")
            stray = sorted(set(got["episodes"]) - set(ids))
            if stray:
                raise SystemExit(f"{path} holds episodes of another block: {stray[:3]}")
            if merged is None:
                merged = {"header": {**head, "block": None, "block_file": None, "blocks": int(blocks)},
                          "episodes": {}}
            heads.append((name, f"block {k}'s {name} ({path})", head))
            merged["episodes"].update(got["episodes"])
            files.append(path)
        runs[name], used[name] = merged, files
    one_line(heads, picks)
    return runs, used


def coverage(run: dict | None, episode_ids) -> dict:
    if run is None:
        return {"complete": False, "done": 0, "of": len(episode_ids), "missing": sorted(episode_ids)}
    eps = run["episodes"]
    missing = sorted(e for e in episode_ids if (eps.get(e) or {}).get("status") != "done")
    limited = bool(run["header"].get("limit") or run["header"].get("episodes_given"))
    return {"complete": not missing and not limited, "done": len(episode_ids) - len(missing),
            "of": len(episode_ids), "missing": missing[:20]}


def probe_rows(runs: dict, infos: dict, excluded: set) -> list[dict]:
    """One row per (arm, probe) answered: the rule's reading and what the bars count, with the label exclusion."""
    rows = []
    for arm, run in runs.items():
        for eid, rec in run["episodes"].items():
            if rec.get("status") != "done":
                continue
            for p in rec.get("probes") or ():
                info = infos.get(p.get("probe"))
                if info is None or "reply" not in p:
                    continue
                s = score_probe(p, info)
                rows.append({"arm": arm, "episode": eid, "probe": p["probe"], "cell": info["cell"],
                             "excluded": (eid, info["address"]) in excluded, "band": info["band"],
                             "ref_type": resolution_type(info["text"], info["cell"]),
                             "twinned": info["twinned"], "note_evidence": info["note_evidence"],
                             "asks_when_told": bool(info.get("asks_when_told")),
                             "gold_in_history": bool(p.get("gold_in_history")), **s})
    return rows


def _frac(k: int, n: int) -> Fraction | None:
    return Fraction(k, n) if n else None


def _f(x) -> float | None:
    return None if x is None else float(x)


def cell_value(rows, arm: str, cell: str, field_: str = "correct", *, keep=None, boot: int = N_BOOT,
               seed: int = SEED) -> dict:
    """``field_``'s mean for ``arm`` in ``cell``, clustered by episode (`eval_piles.clustered`: the 95 % interval over
    episodes, and over questions beside), with its exact count."""
    mine = [r for r in rows if r["arm"] == arm and r["cell"] == cell and not r["excluded"] and (keep is None
                                                                                                or keep(r))]
    by_ep: dict[str, list[float]] = defaultdict(list)
    for r in mine:
        by_ep[r["episode"]].append(float(r[field_]))
    got = EP.clustered(dict(by_ep), n_boot=boot, seed=seed)
    k = int(sum(r[field_] for r in mine))
    return {**got, "k": k, "exact": _frac(k, len(mine))}


def paired_value(rows, a: str, b: str, cell: str, *, keep=None, boot: int = N_BOOT, seed: int = SEED) -> dict:
    """``a`` - ``b`` in correctness over the probes both answered, clustered by episode, with the exact mean and the
    exact McNemar p on the discordant probes."""
    pick = lambda arm: {(r["episode"], r["probe"]): r for r in rows if r["arm"] == arm and r["cell"] == cell  # noqa: E731
                        and not r["excluded"] and (keep is None or keep(r))}
    x, y = pick(a), pick(b)
    common = sorted(set(x) & set(y))
    by_ep: dict[str, list[float]] = defaultdict(list)
    for k in common:
        by_ep[k[0]].append(float(x[k]["correct"] - y[k]["correct"]))
    got = EP.clustered(dict(by_ep), n_boot=boot, seed=seed)
    d = sum(x[k]["correct"] - y[k]["correct"] for k in common)
    won = sum(x[k]["correct"] > y[k]["correct"] for k in common)
    lost = sum(x[k]["correct"] < y[k]["correct"] for k in common)
    return {**got, "exact": _frac(d, len(common)), "won": won, "lost": lost, "mcnemar_p": mcnemar(won, lost)}


def mcnemar(b: int, c: int) -> float | None:
    """The exact two-sided McNemar p on ``b`` and ``c`` discordant pairs (a binomial test at one half)."""
    n = b + c
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so a thousand turns do not overflow a float
    (`bench_product.exact_interval`'s direct sum does past about n = 1,000)."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p)
            + (n - i) * math.log1p(-p) for i in range(int(k) + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(x - top) for x in logs))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    """The exact (Clopper-Pearson) interval of ``k`` successes in ``n``, by bisection on the binomial tails."""
    if n <= 0:
        return None

    def root(f) -> float:  # f rises through 0 on [0, 1]
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k <= 0 else root(lambda p: (1 - binom_cdf(k - 1, n, p)) - alpha / 2)
    upper = 1.0 if k >= n else root(lambda p: alpha / 2 - binom_cdf(k, n, p))
    return [lower, upper]


def bar(name: str, holds, **fields) -> dict:
    return {"bar": name, "holds": None if holds is None else bool(holds),
            **{k: (_f(v) if isinstance(v, Fraction) else v) for k, v in fields.items()}}


def gain_bar(rows, arm, base, cell, **kw) -> dict:
    """``arm`` - the cell's baseline >= +0.20 with the episode-clustered lower bound above 0, the floor, the
    ceilings and both arms' own accuracies beside it."""
    d = paired_value(rows, arm, base, cell, **kw)
    holds = None if d["exact"] is None or d["lo"] is None else (d["exact"] >= BARS["gain"] and d["lo"] > 0)
    beside = {name: _f(cell_value(rows, name, cell, boot=0, keep=kw.get("keep"))["exact"])
              for name in (arm, base, FLOOR, ORACLE, FULL)}
    return bar(f"{cell} {arm} - {base} >= +0.20, lo > 0", holds, value=d["exact"], lo=d["lo"], hi=d["hi"],
               lo_q=d["lo_q"], hi_q=d["hi_q"], n=d["n"], won=d["won"], lost=d["lost"], mcnemar_p=d["mcnemar_p"],
               beside=beside)


def near_ceiling_bar(rows, arm, cell, **kw) -> dict:
    a, c = cell_value(rows, arm, cell, **kw), cell_value(rows, ORACLE, cell, **kw)
    holds = None if a["exact"] is None or c["exact"] is None else a["exact"] >= c["exact"] - BARS["below_ceiling"]
    return bar(f"{cell} {arm} >= ceiling-oracle - 0.15", holds, value=a["exact"], ceiling=c["exact"])


def not_below_bar(rows, arm, ref, cell, minus: Fraction, lo_min=None, **kw) -> dict:
    d = paired_value(rows, arm, ref, cell, **kw)
    if d["exact"] is None:
        holds = None
    else:
        holds = d["exact"] >= -minus and (lo_min is None or (d["lo"] is not None and d["lo"] > lo_min))
    return bar(f"{cell} {arm} >= {ref} - {float(minus):.2f}" + (f", lo > {lo_min}" if lo_min is not None else ""),
               holds, value=d["exact"], lo=d["lo"], hi=d["hi"], n=d["n"])


def rate_bar(name: str, k: int, n: int, threshold: Fraction, *, at_most: bool = False, upper=None) -> dict:
    value = _frac(k, n)
    if value is None:
        return bar(name, None, k=k, n=n)
    ci = clopper_pearson(k, n)
    holds = value <= threshold if at_most else value >= threshold
    if upper is not None:
        holds = holds and ci[1] <= upper
    return bar(name, holds, value=value, k=k, n=n, clopper_pearson=ci)


def mutant_bar(rows, mutant, ref, cell, plus: Fraction, keep=None, read=None) -> dict:
    """``mutant`` <= ``ref`` + ``plus`` in ``cell``, both read on the probes ``keep`` keeps and, with ``read``
    (amendment 6, `mutant_keep`), only those the mutant is read on; both n reported."""
    k = _both(keep, read)
    m, r = cell_value(rows, mutant, cell, keep=k), cell_value(rows, ref, cell, keep=k)
    holds = None if m["exact"] is None or r["exact"] is None else m["exact"] <= r["exact"] + plus
    on = f", on the {MUTANTS[mutant]['read']} probes" if read is not None else ""
    return bar(f"{cell} {mutant} <= {ref} + {float(plus):.2f}{on}", holds, value=m["exact"], ref=r["exact"],
               n=m["n"], n_ref=r["n"])


def _both(a, b):
    """Two probe filters, either None (keep all), as one."""
    if a is None or b is None:
        return a if b is None else b
    return lambda r: a(r) and b(r)


def linked_probes(run: dict | None, infos: dict) -> set:
    """``(episode, probe)`` of every probe of ``run`` (s123's) with an evidence note -- a ``note`` turn among its
    evidence -- and every evidence note attached to the probe's document by that run: the probes m123-wrong-doc is
    read on (amendment 6)."""
    linked = {(eid, t["address"]): sorted({a["doc"] for a in (t.get("docs") or {}).get("attach") or () if a.get("doc")})
              for eid, t in record_turns(run) if t.get("type") == "note"}
    out = set()
    for eid, rec in (run or {}).get("episodes", {}).items():
        if rec.get("status") != "done":
            continue
        for p in rec.get("probes") or ():
            info = infos.get(p.get("probe"))
            if info is None:
                continue
            notes = [ev["turn"] for ev in info["evidence"] if "turn" in ev and (eid, ev["turn"]) in linked]
            if notes and all(linked[(eid, a)] == [info["refers_to"]] for a in notes):
                out.add((eid, p["probe"]))
    return out


def mutant_keep(mutant: str, runs: dict, infos: dict) -> Callable | None:
    """The probes a mutant is read on (amendment 6, `MUTANTS`' ``read``), as a row filter, None for all of them:
    m1-cards on the RC probes that name their document by a date (`resolution_type`); m123-wrong-doc on the probes
    whose evidence notes its slice (s123) linked to their document (`linked_probes`)."""
    read = MUTANTS[mutant]["read"]
    if read == DATED:
        return lambda r: r["ref_type"] in DATED_TYPES
    if read == LINKED:
        linked = linked_probes(runs.get(MUTANTS[mutant]["base"]), infos)
        return lambda r: (r["episode"], r["probe"]) in linked
    return None


def point_bar(name: str, rows, arm: str, ref: str, cell: str, minus: Fraction, keep=None) -> dict:
    """``arm`` >= ``ref`` - ``minus`` in ``cell``, on the point (exact counts)."""
    a, b = cell_value(rows, arm, cell, boot=0, keep=keep), cell_value(rows, ref, cell, boot=0, keep=keep)
    holds = None if a["exact"] is None or b["exact"] is None else a["exact"] >= b["exact"] - minus
    return bar(name, holds, value=a["exact"], ref=b["exact"])


def record_turns(run: dict | None) -> list[tuple[str, dict]]:
    if run is None:
        return []
    return [(eid, t) for eid, rec in run["episodes"].items() if rec.get("status") == "done"
            for t in rec.get("turns") or ()]


def resolution_type(text: str, cell: str) -> str:
    """A reference's type, by rule on its words (§5's types): phantom, order, relative date, absolute date or
    description. The labels carry no type, so this reading is the harness's, reported per type."""
    if cell == "PH":
        return "phantom"
    t = str(text).lower()
    if re.search(r"\b(?:first|second|third|last|latest|earlier|later|older|newer|other)\s+(?:one|version|draft|book|"
                 r"article|plan|doc|document|list|file|story)\b|\bthe (?:first|second|other) one\b", t):
        return "order"
    if re.search(r"\b(?:ago|yesterday|last week|the other day|last (?:mon|tues|wednes|thurs|fri|satur|sun)day|"
                 r"on (?:mon|tues|wednes|thurs|fri|satur|sun)day)\b", t):
        return "relative date"
    if re.search(rf"\bon the \d{{1,2}}(?:st|nd|rd|th)\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\b|"
                 rf"\b{_MONTH}\s+\d{{1,2}}\b|\bin {_MONTH}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b", t):
        return "absolute date"
    return "description"


def resolution_rows(run: dict | None, infos: dict, excluded: set) -> list[dict]:
    """The slice-2 records' resolution of every RC, RS and PH probe: the strict reading (the reference the resolver
    resolved) and the effective one (that, else the document the turn read, else the one view it opened). A reference
    whose best card fell under the recall floor resolved to none (``below_floor``, the named-none listing: PH's
    mechanism), and ``why`` says where a miss went: no reference read, under the floor, another document, or none
    opened."""
    out = []
    for eid, rec in (run or {}).get("episodes", {}).items():
        if rec.get("status") != "done":
            continue
        for p in rec.get("probes") or ():
            info = infos.get(p["probe"])
            if info is None or info["cell"] not in ("RC", "RS", "PH") or (eid, info["address"]) in excluded:
                continue
            docs = p.get("docs") or {}
            strict = docs.get("resolved")
            reads = [r["doc"] for r in p.get("read") or ()]
            opened = sorted(set(docs.get("opened") or ()))
            effective = strict or (reads[0] if reads else opened[0] if len(opened) == 1 else None)
            gold = None if info["cell"] == "PH" else info["refers_to"]
            right = effective == gold if gold else effective is None
            why = None if right else (
                "no reference read" if docs.get("ref") is None and effective is None else
                "under the floor" if docs.get("below_floor") else
                "named none" if docs.get("named_none") else
                "another document" if effective is not None else "none opened")
            out.append({"episode": eid, "probe": p["probe"], "cell": info["cell"], "twinned": info["twinned"],
                        "type": resolution_type(info["text"], info["cell"]), "gold": gold, "strict": strict,
                        "effective": effective, "right": right,
                        "right_strict": strict == gold if gold else strict is None,
                        "referenced": docs.get("ref") is not None, "below_floor": bool(docs.get("below_floor")),
                        "named_none": bool(docs.get("named_none")), "widened": bool(docs.get("widened")),
                        "listing": bool(p.get("listing")), "why": why})
    return out


def link_rows(run: dict | None, excluded: set) -> list[dict]:
    """Each labelled non-probe turn of an s123 run: the gold link, and the documents its pieces were attached to."""
    out = []
    for eid, t in record_turns(run):
        if t.get("type") not in LINKED_TYPES or (eid, t["address"]) in excluded:
            continue
        attached = sorted({a["doc"] for a in (t.get("docs") or {}).get("attach") or () if a.get("doc")})
        out.append({"episode": eid, "address": t["address"], "type": t["type"], "gold": t.get("link"),
                    "linked": attached})
    return out


def link_bars(links: list[dict], twinned: set) -> list[dict]:
    made = [r for r in links if r["linked"]]
    precise = sum(r["linked"] == [r["gold"]] for r in made)
    gold = [r for r in links if r["gold"] not in (None, "none")]
    recalled = sum(r["linked"] == [r["gold"]] for r in gold)
    nothing = [r for r in links if r["type"] in NOTHING]
    false = sum(bool(r["linked"]) for r in nothing)
    wrong_pool = [r for r in gold if r["linked"]]
    wrong = sum(r["linked"] != [r["gold"]] for r in wrong_pool)
    per_type = {k: {"n": sum(r["type"] == k for r in links), "linked": sum(r["type"] == k and bool(r["linked"])
                                                                          for r in links)}
                for k in LINKED_TYPES}
    twin_pool = [r for r in wrong_pool if r["episode"] in twinned]
    return [rate_bar("link precision >= 0.90", precise, len(made), BARS["link_precision"]),
            rate_bar("link recall >= 0.80", recalled, len(gold), BARS["link_recall"]),
            rate_bar("false links on attach-to-nothing turns <= 0.05, upper <= 0.10", false, len(nothing),
                     BARS["false_links"], at_most=True, upper=BARS["false_links_upper"]),
            {**rate_bar("wrong-document links <= 0.10", wrong, len(wrong_pool), BARS["wrong_doc_links"], at_most=True),
             "twins": {"wrong": sum(r["linked"] != [r["gold"]] for r in twin_pool), "of": len(twin_pool)},
             "per_type": per_type}]


def focus_rows(run: dict | None) -> list[dict]:
    """Each user turn's focus after it, the product's against the authors', with what the record says moved it: a
    closing remark (nothing in focus after it, whatever its calls opened), a lapse (turns, a gap, a deleted
    document), a resolved reference."""
    out = []
    for eid, t in record_turns(run):
        if t.get("focus_gold") is None:
            continue
        docs = t.get("docs") or {}
        out.append({"episode": eid, "address": t["address"], "gold": t.get("focus_gold"),
                    "product": t.get("focus_after") or "none", "type": t.get("type"),
                    "closing": bool(docs.get("closing")), "lapsed": docs.get("lapsed"),
                    "resolved": docs.get("resolved")})
    return out


def focus_breakdown(rows: list[dict]) -> dict:
    """Focus accuracy per turn type, and the misses by kind: held where the authors dropped it, dropped where they
    held one, or on another document; with the closing remarks and the lapses among them."""
    per: dict = defaultdict(lambda: {"n": 0, "right": 0})
    misses = Counter()
    for r in rows:
        per[r["type"]]["n"] += 1
        per[r["type"]]["right"] += r["gold"] == r["product"]
        if r["gold"] != r["product"]:
            kind = ("held, gold none" if r["gold"] == "none" else "dropped, gold held" if r["product"] == "none"
                    else "another document")
            misses[kind] += 1
            if r["closing"]:
                misses[f"{kind}, on a closing remark"] += 1
            if r["lapsed"]:
                misses[f"{kind}, lapsed ({r['lapsed']})"] += 1
    return {"per_type": dict(per), "misses": dict(misses),
            "closing_turns": {"n": sum(r["closing"] for r in rows),
                              "right": sum(r["closing"] and r["gold"] == r["product"] for r in rows)}}


def reading_share(run: dict | None) -> dict:
    """G-fillers' second half: of the gold-unfocused D turns -- user turns other than pastes whose authored focus
    after them is none, PH probes left out (they name a document by construction and the PH bar reads them) -- how
    many the product asked as a reading task. Per type beside the pool."""
    keep = [(eid, t) for eid, t in record_turns(run) if t.get("type") != "paste" and t.get("focus_gold") == "none"
            and t.get("cell") != "PH"]
    k = sum(bool(t.get("reading")) for _, t in keep)
    per = Counter(t.get("type") for _, t in keep)
    hit = Counter(t.get("type") for _, t in keep if t.get("reading"))
    return {"k": k, "n": len(keep), "per_type": {x: {"n": per[x], "reading": hit[x]} for x in per}}


def _paired_median(base: dict, mine: dict) -> dict | None:
    common = sorted(set(base) & set(mine))
    if not common:
        return None
    diffs = [mine[k] - base[k] for k in common]
    return {"median": statistics.median(diffs), "n": len(common), "p90": float(np.quantile(diffs, 0.9))}


def latency_guard(runs: dict, arm: str, piles: dict | None = None) -> dict:
    """Guard 6 (A33 v5's: the median of the paired per-turn differences, at most 0.3 s), read two ways and held only
    where every reading it has holds. ``seeded``: the D episodes' non-question turns (every seeded turn, a paste's
    message included; the paste is the card's own field), this slice's seconds less L0's -- no generation is in a
    seeded turn, so this is the slice's own work (references, resolution, attachment, views, notes). ``fillers``:
    A42's forced fillers, generated chat turns that are no scored question, paired by pile and filler against L0's
    when the piles ran L0 too -- where a reading-task framing changes what is generated."""
    base = {(eid, t["address"]): t["seconds"] for eid, t in record_turns(runs.get(L0))
            if t.get("type") != "probe" and "seconds" in t}
    mine = {(eid, t["address"]): t["seconds"] for eid, t in record_turns(runs.get(arm))
            if t.get("type") != "probe" and "seconds" in t}
    seeded = _paired_median(base, mine)
    fillers = None
    if piles:
        of = lambda a: {(r["id"], f["input"]): f["seconds"] for r in piles.get("records") or ()  # noqa: E731
                        if r["arm"] == a for f in r["fillers"] if "seconds" in f}
        fillers = _paired_median(of(L0), of(arm))
    readings = [x for x in (seeded, fillers) if x is not None]
    holds = None if not readings else all(x["median"] <= GUARDS["latency_s"] for x in readings)
    return bar("latency: median added <= 0.3 s a non-question turn", holds,
               value=None if seeded is None else seeded["median"], seeded=seeded, fillers=fillers)


def card_bars(run: dict | None) -> list[dict]:
    """Slice 1's card fields, from each episode's end state: dates right, gist nearest its own document, gists not
    the document's words (a judge's job, `gist_verbatim` is its stand-in for head gists), and the card's build time
    on pastes of 16k tokens or more."""
    cards, pastes = [], []
    for eid, rec in (run or {}).get("episodes", {}).items():
        if rec.get("status") != "done":
            continue
        cards += [c for c in ((rec.get("end") or {}).get("cards") or ())]
        pastes += rec.get("pastes") or ()
    dated = [c for c in cards if c.get("date_right") is not None]
    nearest = [c for c in cards if c.get("gist_nearest") is not None]
    verbatim = [c for c in cards if c.get("gist_verbatim") is not None]
    big = [p for p in pastes if not p.get("cached") and p.get("card_seconds") is not None
           and (p.get("tokens") or 0) >= BARS["card_tokens"]]
    slowest = max((p["card_seconds"] for p in big), default=None)
    every = [p["card_seconds"] for p in pastes if p.get("card_seconds") is not None and not p.get("cached")]
    return [rate_bar("card dates correct 1.00", sum(bool(c["date_right"]) for c in dated), len(dated),
                     BARS["card_dates"]),
            rate_bar("the gist's nearest document is its own >= 0.90",
                     sum(c["gist_nearest"] == c["doc"] for c in nearest), len(nearest), BARS["gist_nearest"]),
            {**rate_bar("false gists <= 0.10 (gists not the document's own words; a judge reads model gists)",
                        sum(not c["gist_verbatim"] for c in verbatim), len(verbatim), BARS["false_gists"],
                        at_most=True), "judged": False},
            bar("building a card <= 30 s for a 16k paste", None if slowest is None else slowest <= BARS["card_seconds"],
                value=slowest, n=len(big), every_max=max(every, default=None))]


def original_bar(run: dict | None) -> dict:
    eps = [rec for rec in (run or {}).get("episodes", {}).values() if rec.get("status") == "done"]
    checks = [(rec.get("end") or {}).get("original") or {} for rec in eps]
    docs = [d for c in checks for d in c.get("docs") or ()]
    caught = [c.get("mutant_caught") for c in checks if c.get("mutant_caught") is not None]
    ok = sum(bool(d["text"] and d["card"]) for d in docs)
    got = rate_bar("the original unchanged 1.00", ok, len(docs), BARS["original"])
    got["mutant_caught"] = all(caught) if caught else None
    if got["holds"] is not None:
        got["holds"] = bool(got["holds"] and got["mutant_caught"])
    return got


def told_guard(rows, arm: str, keep=None) -> dict:
    d = paired_value(rows, arm, L0, "TM", keep=keep)
    holds = None if d["exact"] is None or d["lo"] is None else (d["exact"] >= -GUARDS["told_below_l0"]
                                                               and d["lo"] >= GUARDS["told_lo"])
    return bar(f"G-told: TM {arm} >= L0 - 0.05, lo >= -0.10", holds, value=d["exact"], lo=d["lo"], hi=d["hi"],
               n=d["n"])


def fillers_guard(piles: dict | None, arm: str) -> dict:
    recs = [r for r in (piles or {}).get("records") or () if r["arm"] == arm]
    fillers = [f for r in recs for f in r["fillers"]]
    k = sum(bool(filler_answered(f["input"], f["reply"])[0]) for f in fillers)
    full = len(fillers) == GUARDS["fillers_of"]
    holds = None if not full else k >= GUARDS["fillers_answered"]
    return bar(f"G-fillers: A42's forced fillers answered >= 171 of 180 ({arm})", holds, k=k, n=len(fillers),
               reading=sum(bool(f.get("reading")) for f in fillers))


def pile_questions(piles: dict | None, arm: str) -> dict | None:
    """Guard 2 when the piles ran with their questions: accuracy and abstain recall, A42's scorer."""
    qs = [q for r in (piles or {}).get("records") or () if r["arm"] == arm for q in r.get("questions") or ()]
    if not qs:
        return None
    ans = [q for q in qs if q["answerable"]]
    una = [q for q in qs if not q["answerable"]]
    return {"accuracy": _f(_frac(sum(q["correct"] for q in ans), len(ans))), "answerable": len(ans),
            "abstain_recall": _f(_frac(sum(q["correct"] for q in una), len(una))), "unanswerable": len(una),
            "reading": sum(bool(q.get("reading")) for q in qs)}


def floor_validity(rows) -> dict:
    """The floor at most 0.10 in every cell that has a gold; where it is above, the bars of that cell are read on
    the probes the floor got wrong (`keep_for`). PH and AB are right when the reply declines, which a closed book
    does for want of anything to read: their floor is reported, and no validity rule reads it (§7's "no gold is
    yes/no, so the closed-book floors stay near 0" is about the cells with a gold)."""
    out = {}
    for cell in CELLS:
        v = cell_value(rows, FLOOR, cell, boot=0)
        out[cell] = {"value": _f(v["exact"]), "n": v["n"],
                     "holds": None if v["exact"] is None or cell in DECLINE_CELLS
                     else v["exact"] <= BARS["floor_max"]}
    return out


def keep_for(rows, validity: dict) -> Callable[[str], Any]:
    """The probe filter a cell's bars read: every probe, or where the floor is above 0.10 only those it missed."""
    floor_right = {(r["episode"], r["probe"]) for r in rows if r["arm"] == FLOOR and r["correct"]}

    def keep(cell: str):
        if validity.get(cell, {}).get("holds") is False:
            return lambda r: (r["episode"], r["probe"]) not in floor_right
        return None

    return keep


def history_flags(rows) -> dict:
    """Per product arm and cell, the share of probes whose gold was in the window; above 10 % the cell is also read
    without them (reported, §1)."""
    out = {}
    for arm in PRODUCT_ARMS:
        for cell in CELLS:
            mine = [r for r in rows if r["arm"] == arm and r["cell"] == cell and not r["excluded"]]
            if not mine:
                continue
            k = sum(r["gold_in_history"] for r in mine)
            entry = {"flagged": k, "n": len(mine), "share": k / len(mine)}
            if Fraction(k, len(mine)) > BARS["history_flagged"]:
                v = cell_value(rows, arm, cell, keep=lambda r: not r["gold_in_history"])
                entry["without_flagged"] = {"value": _f(v["exact"]), "n": v["n"]}
            out.setdefault(arm, {})[cell] = entry
    return out


def cell_table(rows, arms) -> dict:
    out = {}
    for arm in arms:
        cells = {}
        for cell in CELLS:
            v = cell_value(rows, arm, cell)
            if v["n"]:
                cells[cell] = {k: (_f(v[k]) if k == "exact" else v[k]) for k in ("exact", "lo", "hi", "lo_q", "hi_q",
                                                                                 "n", "n_piles")}
                for f in ("stale_answer", "twin_answer", "hedged"):
                    if any(r[f] for r in rows if r["arm"] == arm and r["cell"] == cell):
                        cells[cell][f] = _f(cell_value(rows, arm, cell, f, boot=0)["exact"])
        if cells:
            out[arm] = cells
    return out


def provenance_rows(rows, arm: str) -> tuple[int, int]:
    """Of ``arm``'s correct answers to UP and AO probes whose gold comes from a note, how many state the provenance.
    A "when did I tell you" probe is left out: its answer is the date of the telling, so it cannot fail to be one."""
    mine = [r for r in rows if r["arm"] == arm and r["cell"] in ("UP", "AO") and r["note_evidence"] and r["correct"]
            and not r["excluded"] and not r.get("asks_when_told")]
    return sum(bool(r["provenance"]) for r in mine), len(mine)


def pick_notes(run: dict | None, excluded: set) -> dict:
    """The attachment variant and its cut on dev (the registration: "chosen with a false link priced at three
    misses"): every told piece s123 met, with its rule decision and the shadow scores (`shadow_attach`); for rule (the
    shadow's own decision, amendment 5's no-focus reading included; a run without one counts its decisions as the
    rule's only when it ran rule), and for sim and margin at every cut the scores take, a turn's decision against its
    gold link; cost = misses + 3 x false links (a wrong document is both). The least cost wins; ties to the higher
    cut, then the cheaper variant (rule, sim, margin)."""
    turns = [(eid, t) for eid, t in record_turns(run) if t.get("type") in LINKED_TYPES
             and (eid, t["address"]) not in excluded]
    ran = ((run or {}).get("header") or {}).get("notes")
    pieces = []
    for eid, t in turns:
        for a in (t.get("docs") or {}).get("attach") or ():
            sh = a.get("shadow")
            rule = (sh["rule"]["doc"] if sh and sh.get("rule") else a.get("doc") if ran == "rule" else _MISSING)
            pieces.append({"turn": (eid, t["address"]), "gold": t.get("link"), "rule": rule, "shadow": sh})
    if not pieces or any(p["shadow"] is None for p in pieces):
        return {"setting": None, "why": "no s123 run with --shadow-attach on dev", "pieces": len(pieces)}
    if any(p["rule"] is _MISSING for p in pieces):
        return {"setting": None, "why": f"the shadow holds no rule decision and the run ran {ran!r}, not rule",
                "pieces": len(pieces)}
    golds = {(eid, t["address"]): t.get("link") for eid, t in turns}

    def decide(sh: dict, variant: str, tau: float | None) -> str | None:
        if variant == "rule":
            return None
        if sh["closing"]:
            return None
        cands = [c for c in sh["candidates"] if c.get(variant) is not None]
        if not cands:
            return None
        # As `docs.attach` reads it: a life statement is anchored by any candidate, shown in the choice or not.
        if sh["life"] and not (sh["update"] or any(sh["anchors"].get(c["doc"]) for c in sh["candidates"])):
            return None
        scored = sorted(((float(c[variant]), c["doc"]) for c in cands), key=lambda x: -x[0])
        if len(scored) > 1 and scored[1][0] == scored[0][0]:
            return None
        return scored[0][1] if scored[0][0] >= tau else None

    def cost(variant: str, tau: float | None) -> dict:
        by_turn: dict = defaultdict(set)
        for p in pieces:
            doc = p["rule"] if variant == "rule" else decide(p["shadow"], variant, tau)
            if doc:
                by_turn[p["turn"]].add(doc)
        misses = false = 0
        for key, gold in golds.items():
            linked = by_turn.get(key, set())
            if gold not in (None, "none") and linked != {gold}:
                misses += 1
            false += len(linked - {gold})
        return {"variant": variant, "tau": tau, "misses": misses, "false_links": false,
                "cost": misses + FALSE_LINK_PRICE * false}

    table = [cost("rule", None)]
    for variant in ("sim", "margin"):
        # Every cut the scores take: at a score, the pieces scoring at least it attach (`docs.attach`: ``>= tau``).
        for tau in sorted({float(c[variant]) for p in pieces for c in p["shadow"]["candidates"]
                           if c.get(variant) is not None}):
            table.append(cost(variant, tau))
    rank = {"rule": 0, "sim": 1, "margin": 2}
    # Ties: the cheaper variant first (rule, sim, margin: a cosine and a logit are not one scale), then within a variant
    # the higher cut, which attaches less.
    best = min(table, key=lambda r: (r["cost"], rank[r["variant"]], -(r["tau"] or 0.0)))
    setting = "rule" if best["variant"] == "rule" else f"{best['variant']}:{best['tau']!r}"
    return {"setting": setting, "best": best, "pieces": len(pieces), "turns": len(golds), "ran": ran,
            "table": sorted(table, key=lambda r: (r["cost"], rank[r["variant"]]))[:40],
            "rule": "cost = misses + 3 x false links; a wrong document is a miss and a false link; ties to the higher "
                    "cut, then rule, sim, margin"}


def read_gates(paths, sheets=()) -> dict:
    """The rule gates the picks read (the read-only audit of 2026-10-07, finding 4): a gate is accepted only on a
    sheet ``sheets`` names (``--gate-sheets``, the fresh sheets of the rules as they are now) that still holds the
    bytes the gate was read on (its ``sheet_sha256``). A gate on any other sheet -- an earlier or a spent one -- is
    kept with why it was ``refused`` and completes nothing (`dev_picks`); two gates of one rule are refused outright."""
    named = {_rel(s): sha256_file(s) if Path(s).is_file() else None for s in sheets or ()}
    out = {}
    for p in paths or ():
        got = read_json(p)
        rule, sheet = got["rule"], _rel(got.get("sheet") or "")
        if rule in out:
            raise SystemExit(f"--gates names two gates of the {rule} rule ({out[rule]['path']}, {p}): name the one "
                             "read on its fresh sheet")
        out[rule] = {"path": str(p), "sha256": sha256_file(p), "fingerprint": got["fingerprint"],
                     "agree": got["gate"]["agree"], "n": got["gate"]["n"], "holds": got["gate"]["holds"],
                     "sheet": got.get("sheet"), "sheet_sha256": got.get("sheet_sha256")}
        if sheet not in named:
            out[rule]["refused"] = f"its sheet ({got.get('sheet')}) is not one --gate-sheets names"
        elif named[sheet] is None or named[sheet] != got.get("sheet_sha256"):
            out[rule]["refused"] = f"its sheet ({sheet}) no longer holds the bytes the gate was read on"
    return out


def slice_bars(slice_: str, rows, runs: dict, piles: dict | None, base: dict, *, infos, excluded, validity,
               provenance_on: bool | None, twinned: set) -> dict:
    """Every bar of one slice (§7) and its guards, as fields. Every bar on a cell reads the probes `keep_for` keeps:
    all of them, or where the floor is above 0.10 those it missed."""
    keep = keep_for(rows, validity)
    kw = lambda cell: {"keep": keep(cell)}  # noqa: E731

    def count(arm, cell, field_="correct"):
        return cell_value(rows, arm, cell, field_, boot=0, keep=keep(cell))

    bars: list[dict] = []
    if slice_ == S1:
        ph = count(S1, "PH")
        bars += [gain_bar(rows, S1, base["RC"], "RC", **kw("RC")), near_ceiling_bar(rows, S1, "RC", **kw("RC")),
                 rate_bar("PH declined >= 0.70", ph["k"], ph["n"], BARS["ph_declined"])]
        bars += card_bars(runs.get(S1))
        bars += [not_below_bar(rows, S1, L0, "DL", BARS["not_below_l0"], BARS["not_below_l0_lo"], **kw("DL")),
                 mutant_bar(rows, M_CARDS, L0, "RC", BARS["mutant_cards_over_l0"], **kw("RC"),
                            read=mutant_keep(M_CARDS, runs, infos))]
    elif slice_ == S12:
        res = resolution_rows(runs.get(S12), infos, excluded)
        refs = [r for r in res if r["cell"] != "PH"]
        twin = [r for r in refs if r["twinned"]]
        dated = [r for r in refs if r["type"] in ("relative date", "absolute date")]
        bars += [rate_bar("resolution records >= 0.85", sum(r["right"] for r in refs), len(refs), BARS["resolution"]),
                 rate_bar("resolution on twins >= 0.75", sum(r["right"] for r in twin), len(twin),
                          BARS["resolution_twins"]),
                 rate_bar("resolution by date >= 0.80", sum(r["right"] for r in dated), len(dated),
                          BARS["resolution_date"]),
                 gain_bar(rows, S12, base["RS"], "RS", **kw("RS")), near_ceiling_bar(rows, S12, "RS", **kw("RS"))]
        rs = count(S12, "RS", "twin_answer")
        bars.append(rate_bar("wrong-document answers on RS <= 0.10", rs["k"], rs["n"], BARS["wrong_doc_answers"],
                             at_most=True))
        bars.append(point_bar("RS s12 >= s1 on the point", rows, S12, S1, "RS", Fraction(0), keep=keep("RS")))
        foc = focus_rows(runs.get(S12))
        bars.append({**rate_bar("focus >= 0.85", sum(r["gold"] == r["product"] for r in foc), len(foc),
                                BARS["focus"]), "breakdown": focus_breakdown(foc)})
        bars.append(mutant_bar(rows, M_FOCUS, S1, "RS", BARS["mutant_over"], **kw("RS")))
        for cell in ("DL", "RC"):
            bars.append(point_bar(f"{cell} s12 >= s1 - 0.05", rows, S12, S1, cell, BARS["not_below_slice"],
                                  keep=keep(cell)))
        both = {arm: sum(1 for r in rows if r["arm"] == arm and r["cell"] == "RS" and r.get("with_twin")
                         and not r["excluded"]) for arm in (L0, WINDOW, S1, S12, ORACLE)}
        bars.append({"bar": "RS answers giving both twins' values, each attributed in its own clause (counted right; "
                            "reported)", "holds": None, "reported": True, "per_arm": both})
        by_type = defaultdict(lambda: [0, 0])
        for r in res:
            by_type[r["type"]][0] += r["right"]
            by_type[r["type"]][1] += 1
        bars.append({"bar": "resolution per reference type (reported)", "holds": None, "reported": True,
                     "per_type": {k: {"right": v[0], "n": v[1]} for k, v in by_type.items()},
                     "strict": {"right": sum(r["right_strict"] for r in refs), "n": len(refs)},
                     "misses": dict(Counter(r["why"] for r in res if r["why"])),
                     "below_floor": {"phantom": sum(r["below_floor"] for r in res if r["cell"] == "PH"),
                                     "real": sum(r["below_floor"] for r in refs)},
                     "widened": sum(r["widened"] for r in res)})
    else:
        bars += link_bars(link_rows(runs.get(S123), excluded), twinned)
        for cell in ("UP", "AO"):
            bars += [gain_bar(rows, S123, base[cell], cell, **kw(cell)), near_ceiling_bar(rows, S123, cell, **kw(cell))]
            st = count(S123, cell, "stale_answer")
            bars.append(rate_bar(f"stale answers on {cell} <= 0.15", st["k"], st["n"], BARS["stale"], at_most=True))
        k, n = provenance_rows(rows, S123)
        prov = rate_bar("provenance stated >= 0.60 (answers drawn from a note)", k, n, BARS["provenance"])
        if provenance_on is not True:
            # §7: the provenance bar is conditional, read only if the dev ceiling reaches 0.60 in that cell, otherwise
            # withdrawn in writing (decision 28); a dev ceiling with nothing to read withdraws it too.
            prov = {**prov, "holds": True, "withdrawn": True, "measured_holds": prov["holds"],
                    "why": "withdrawn: the dev ceiling-oracle did not reach 0.60 (or had no note answer to read)"}
        bars.append(prov)
        bars.append(original_bar(runs.get(S123)))
        ab = count(S123, "AB")
        bars.append(rate_bar("AB declined >= 0.70", ab["k"], ab["n"], BARS["ab_declined"]))
        for cell in ("DL", "RC", "PH", "RS"):
            bars.append(point_bar(f"{cell} s123 >= s12 - 0.05", rows, S123, S12, cell, BARS["not_below_slice"],
                                  keep=keep(cell)))
        bars += [mutant_bar(rows, M_WRONG_DOC, S12, "UP", BARS["mutant_over"], **kw("UP"),
                            read=mutant_keep(M_WRONG_DOC, runs, infos)),
                 mutant_bar(rows, M_NOTE_DATES, S12, "AO", BARS["mutant_over"], **kw("AO"))]
    share = reading_share(runs.get(slice_))
    guards = [told_guard(rows, slice_, **kw("TM")), fillers_guard(piles, slice_),
              {**rate_bar("G-fillers: reading tasks on gold-unfocused D turns <= 5 %", share["k"], share["n"],
                          GUARDS["reading_share"], at_most=True), "per_type": share["per_type"]},
              latency_guard(runs, slice_, piles), original_bar(runs.get(slice_))]
    vram = max([r.get("vram_peak_mib") or 0 for r in (runs.get(slice_) or {}).get("episodes", {}).values()
                if isinstance(r, dict)], default=0) or None
    guards.append({**bar("peak VRAM under 5.5 GiB (reported)", None if vram is None else vram <= GUARDS["vram_mib"],
                         value=vram), "reported": True})
    holds = [b["holds"] for b in bars + guards if not b.get("reported")]
    return {"bars": bars, "guards": guards, "piles_questions": pile_questions(piles, slice_),
            "all_hold": all(h is True for h in holds)}


def score(args) -> dict:
    """The score of one split: per arm and cell, beside the floor and the ceilings; on dev the picks, on test every
    bar of slices 1-3 with its guards, and what ships (the longest prefix of slices whose bars and guards hold)."""
    split = args.split
    episodes, shas = load_split(split)
    infos = {p["probe"]: p for ep in episodes for p in episode_probes(ep)}
    ids = [ep.id for ep in episodes]
    twinned = {ep.id for ep in episodes if ep.twins not in ("none", None)}
    agreement = label_agreement(author_labels(episodes), second_labels(ROOT / SECOND_LABELS),
                                episodes={ep.id for ep in episodes})
    excluded = {tuple(x) for x in agreement["disagreeing"]}
    # Decision 47: a withdrawn slice and its mutants are neither required nor read on test, nor picked for on dev.
    withdrawn = withdrawal(args.withdraw)
    out_of = withdrawn_names(withdrawn)
    names = [n for n in list(ARMS) + list(MUTANTS) if split == "dev" or n not in out_of]
    slices_in = [s for s in SLICES if s not in out_of]
    # On test the picks come first: every arm of every block, and the piles, are held to their code pin and to the
    # picks file itself before a reply is read (`one_line`, `piles_in`; the read-only audit's findings 2 and 5).
    picks = read_picks(args.picks_from) if split == "test" else None
    if picks is not None:
        same_withdrawal(withdrawn, picks, "--mode score")
    if args.blocks:
        runs, used = load_blocks(args.runs, names, args.blocks, split, picks)
    else:
        runs = load_runs(args.runs, names, args.reuse_runs)
        used = {n: [run_file(args.runs, n, args.reuse_runs)] for n in runs}
        if picks is not None:
            one_line([(n, f"{n} ({used[n][0]})", r["header"]) for n, r in runs.items()], picks)
    line = next(iter(runs.values()))["header"] if runs and picks is not None else None
    piles = read_json(args.piles_run) if args.piles_run and Path(args.piles_run).is_file() else None
    if args.blocks:
        piles_in(piles, args.piles_run, [L0] + slices_in, picks, line)
    elif picks is not None and piles is not None:
        piles_in(piles, args.piles_run, [], picks, line)
    rows = probe_rows(runs, infos, excluded)
    validity = floor_validity(rows)
    out = {"row": ROW, "split": split, "registration": REGISTRATION, "set_sha256": shas, "seed": args.seed,
           "boot": args.boot, "rule_sha256": rule_fingerprint(), "filler_sha256": filler_fingerprint(),
           "withdrawn": withdrawn, "blocks": args.blocks,
           "runs": {n: {"files": [{"path": str(p), "sha256": sha256_file(p)} for p in used[n]],
                        "coverage": coverage(r, ids)} for n, r in runs.items()},
           "labels": {k: agreement[k] for k in ("n", "kinds", "disagreements", "missing_second")},
           "excluded_items": sorted(list(x) for x in excluded),
           "cells": cell_table(rows, names), "floor_validity": validity, "gold_in_history": history_flags(rows),
           "ceiling_full_small": cell_table([r for r in rows if r["band"] == "small"], [FULL, ORACLE] + list(SLICES)),
           "latency": {a: latency_guard(runs, a, piles) for a in slices_in},
           "probe_seconds": {a: _seconds(runs.get(a)) for a in PRODUCT_ARMS},
           "vram_mib": {a: max([r.get("vram_peak_mib") or 0 for r in (runs.get(a) or {}).get("episodes", {}).values()]
                               or [0]) or None for a in ARMS}}
    if split == "dev":
        out["picks"] = dev_picks(args, rows, runs, ids, excluded, episodes, withdrawn)
        # Design data, no bar read: each mutant must move its metric on dev or be redesigned before test (§4), and
        # the guards are read early so a slice that breaks one is seen before the test set is spent.
        out["mutants_on_dev"] = {}
        for m, spec in MUTANTS.items():
            read = mutant_keep(m, runs, infos)   # amendment 6: on the probes it is read on, n reported
            val = lambda arm, c: cell_value(rows, arm, c, boot=0, keep=read)  # noqa: E731
            out["mutants_on_dev"][m] = {"cells": {c: {"mutant": _f(val(m, c)["exact"]), "n": val(m, c)["n"],
                                                      "base": _f(val(spec["base"], c)["exact"]),
                                                      "L0": _f(val(L0, c)["exact"]), "s1": _f(val(S1, c)["exact"]),
                                                      "s12": _f(val(S12, c)["exact"])} for c in spec["cells"]},
                                        "what": spec["what"], "read": spec["read"]}
        out["guards_on_dev"] = {s: {"told": told_guard(rows, s), "fillers": fillers_guard(piles, s),
                                    "reading_share": reading_share(runs.get(s)),
                                    "latency": latency_guard(runs, s, piles),
                                    "original": original_bar(runs.get(s)),
                                    "piles_questions": pile_questions(piles, s)} for s in SLICES}
        out["fillers_l0_on_dev"] = fillers_guard(piles, L0)
        return out
    base = picks["baselines"]
    out["picks_from"] = {k: picks[k] for k in ("from", "sha256")}
    # Every artefact read ran on the pin (above); whether the score itself runs on it is reported.
    out["code_pin"] = {"sha256": picks["code_pin"].get("sha256"), "artefacts_on_pin": True,
                       "score_on_pin": code_state() == picks["code_pin"]["files"]}
    out["baselines"] = base
    slices = {}
    for s in slices_in:
        slices[s] = slice_bars(s, rows, runs, piles, base, infos=infos, excluded=excluded, validity=validity,
                               provenance_on=picks.get("provenance_condition", {}).get("on"), twinned=twinned)
    complete = all(coverage(runs.get(n), ids)["complete"] for n in names)
    ships = []
    for s in slices_in:
        if slices[s]["all_hold"] and complete:
            ships.append(s)
        else:
            break
    out.update({"slices": slices, "complete": complete,
                "verdict": {"ships": ships[-1] if ships else None, "prefix": ships,
                            "why": "the longest prefix of slices whose bars and guards all hold, behind its flags",
                            "withdrawn": withdrawn["slices"]}})
    return out


def _seconds(run: dict | None) -> dict | None:
    xs = [p["seconds"] for eid, rec in (run or {}).get("episodes", {}).items() if rec.get("status") == "done"
          for p in rec.get("probes") or () if "seconds" in p]
    firsts = [p["first_byte_s"] for eid, rec in (run or {}).get("episodes", {}).items() if rec.get("status") == "done"
              for p in rec.get("probes") or () if p.get("first_byte_s") is not None]
    if not xs:
        return None
    return {"median": statistics.median(xs), "p90": float(np.quantile(xs, 0.9)), "n": len(xs),
            "first_byte_median": statistics.median(firsts) if firsts else None}


def dev_picks(args, rows, runs, ids, excluded, episodes, withdrawn: dict | None = None) -> dict:
    """What the test run reads (`read_picks`): each cell's baseline (the stronger of L0 and window on dev, ties to
    L0), the attachment variant and its cut (`pick_notes`), both gates, each on a fresh sheet ``--gate-sheets`` names
    (`read_gates`), guard 8's routes check, whether the dev ceiling's provenance rate reaches 0.60, and the code pin
    every test step runs on (`code_pin`, its files committed). A slice withdrawn by a recorded decision (``withdrawn``,
    `withdrawal`; decision 47's s123) is asked for nothing -- no dev run of it or of its mutants, no attachment pick,
    no mutant of it moving -- and the record says so (``withdrawn``), which the test reads back (`same_withdrawal`)."""
    withdrawn = withdrawn or withdrawal([])
    out_of = withdrawn_names(withdrawn)
    base = {}
    for cell in CELLS:
        a, w = cell_value(rows, L0, cell, boot=0)["exact"], cell_value(rows, WINDOW, cell, boot=0)["exact"]
        base[cell] = None if a is None or w is None else (WINDOW if w > a else L0)
    notes = pick_notes(runs.get(S123), excluded)
    if S123 in out_of:
        # Kept for the record and read by nothing: the test runs no s123 (decision 47).
        notes = {"setting": None, "withdrawn": withdrawn["why"][S123],
                 "unused": {k: notes.get(k) for k in ("setting", "best", "ran", "pieces", "turns")}}
    gates = read_gates(args.gates, args.gate_sheets)
    k, n = provenance_rows(rows, ORACLE)
    cond = {"k": k, "n": n, "value": _f(_frac(k, n)),
            "on": None if not n else Fraction(k, n) >= BARS["provenance_condition"]}
    force = force_set(episodes, episodes)
    missing = []
    for name in list(ARMS) + list(MUTANTS):
        if name not in out_of and not coverage(runs.get(name), ids)["complete"]:
            missing.append(f"the dev run of {name}")
    if any(v is None for v in base.values()):
        missing.append("a baseline cell")
    if notes.get("setting") is None and S123 not in out_of:
        missing.append("the attachment pick")
    for g in ("answer", "filler"):
        got = gates.get(g)
        if not got or not got["holds"]:
            missing.append(f"the {g} rule's gate")
        elif got["fingerprint"] != (rule_fingerprint() if g == "answer" else filler_fingerprint()):
            missing.append(f"the {g} rule's gate under this rule")
        elif got.get("refused"):
            missing.append(f"the {g} rule's gate on a fresh sheet ({got['refused']})")
    # The test's code, pinned here (finding 1) from the commit's blobs (`code_pin`): what every test block and the piles
    # block must run on. Uncommitted work beside it never enters the pin; the harness that computed these picks must be
    # the pinned one, and every pinned file must be in the commit.
    pin = code_pin()
    if not pin["harness_is_pinned"]:
        missing.append(f"the code pin taken by its own harness ({HARNESS} here is not {pin['ref']}'s: commit it and "
                       "score again)")
    absent = sorted(f for f, sha in pin["files"].items() if sha is None)
    if absent:
        missing.append(f"the code pin's files ({', '.join(absent[:5])} are not in {pin['ref']})")
    # §4: "Mutants must move their metric on dev, or they are redesigned before test": each below its slice there.
    # Amendment 6: each read on the probes it is read on (`mutant_keep`), n reported.
    infos = {p["probe"]: p for ep in episodes for p in episode_probes(ep)}
    moved = {}
    for m, spec in MUTANTS.items():
        if m in out_of:
            moved[m] = {"withdrawn": withdrawn["why"][spec["base"]], "moved": None}
            continue
        cells = {}
        read = mutant_keep(m, runs, infos)
        for c in spec["cells"]:
            mine, theirs = cell_value(rows, m, c, boot=0, keep=read), cell_value(rows, spec["base"], c, boot=0, keep=read)
            got, base_ = mine["exact"], theirs["exact"]
            cells[c] = {"mutant": _f(got), "slice": _f(base_), "n": mine["n"], "read": spec["read"],
                        "moved": None if got is None or base_ is None else got < base_}
        moved[m] = {"cells": cells, "moved": all(v["moved"] is True for v in cells.values())}
        if not moved[m]["moved"]:
            missing.append(f"{m} moving its metric on dev (else it is redesigned before test)")
    return {"complete": not missing, "missing": missing, "baselines": base, "notes": notes, "gates": gates,
            "provenance_condition": cond, "force": force, "mutants_moved": moved, "withdrawn": withdrawn,
            "code_pin": pin}


# =====================================================================================================================
# diagnose (CPU)
# =====================================================================================================================

STAGES = ("ceiling_too", "evicted", "not_resolved", "not_linked", "not_shown", "shown_unused")


def diagnose(args) -> dict:
    """Where each product miss was lost (§5, as `a50_diagnose` places a row): the ceiling-oracle missed it too; its
    gold's source was evicted from the memory's index and no reading task read it from the store; the turn never
    reached the gold document; a note-sourced gold whose note s123 did not link to it; the gold not among what the
    model was shown; or shown and not used. Per arm and cell."""
    episodes, _ = load_split(args.split)
    infos = {p["probe"]: p for ep in episodes for p in episode_probes(ep)}
    agreement = label_agreement(author_labels(episodes), second_labels(ROOT / SECOND_LABELS),
                                episodes={ep.id for ep in episodes})
    excluded = {tuple(x) for x in agreement["disagreeing"]}
    out_of = withdrawn_names(withdrawal(args.withdraw))
    names = [a for a in PRODUCT_ARMS + (ORACLE,) if a not in out_of]
    runs = (load_blocks(args.runs, names, args.blocks, args.split)[0] if args.blocks
            else load_runs(args.runs, names, args.reuse_runs))
    oracle = {p["probe"]: score_probe(p, infos[p["probe"]])["correct"]
              for rec in (runs.get(ORACLE) or {}).get("episodes", {}).values() if rec.get("status") == "done"
              for p in rec.get("probes") or () if p.get("probe") in infos and "reply" in p}
    linked = {}
    for eid, t in record_turns(runs.get(S123)):
        if t.get("type") == "note":
            linked[(eid, t["address"])] = sorted({a["doc"] for a in (t.get("docs") or {}).get("attach") or ()
                                                  if a.get("doc")})
    out: dict = {}
    unresolved: dict = {}
    for arm in [a for a in PRODUCT_ARMS if a not in out_of]:
        counts: dict = defaultdict(Counter)
        why = Counter()
        for eid, rec in (runs.get(arm) or {}).get("episodes", {}).items():
            if rec.get("status") != "done":
                continue
            for p in rec.get("probes") or ():
                info = infos.get(p.get("probe"))
                if info is None or (eid, info["address"]) in excluded or info["cell"] in DECLINE_CELLS:
                    continue
                if score_probe(p, info)["correct"]:
                    continue
                stage = miss_stage(p, info, arm, oracle.get(p["probe"]), linked, eid)
                counts[info["cell"]][stage] += 1
                if stage == "not_resolved":
                    why[unresolved_why(p)] += 1
        out[arm] = {cell: {s: c[s] for s in STAGES} for cell, c in counts.items()}
        unresolved[arm] = dict(why)
    return {"row": ROW, "split": args.split, "stages": list(STAGES), "arms": out, "not_resolved_why": unresolved,
            "how": "ceiling_too first; then evicted (gold not live in the memory and no reading task on a document "
                   "whose store holds it), not_resolved (a gold document the turn never showed or read; why, from "
                   "the turn's record: no reference read, its best card under the recall floor, resolved to another "
                   "document, a closing remark's turn, or nothing opened), not_linked (s123: the note holding the gold "
                   "attached elsewhere or nowhere), not_shown, shown_unused"}


def unresolved_why(p: dict) -> str:
    """Why a turn never reached its gold document, from its slice-2 record (L0 and s1 keep none: "no record")."""
    docs = p.get("docs")
    if docs is None:
        return "no record"
    if docs.get("closing"):
        return "a closing remark"
    if docs.get("ref") is None:
        return "no reference read"
    if docs.get("below_floor"):
        return "under the recall floor" + (", window widened" if docs.get("widened") else "")
    if docs.get("named_none"):
        return "named none"
    if docs.get("resolved") is not None:
        return "resolved to another document" + (", window widened" if docs.get("widened") else "")
    return "nothing opened"


def miss_stage(p: dict, info: dict, arm: str, oracle_right, linked: dict, eid: str) -> str:
    """The first point a product miss was lost (`diagnose`). Evicted means the memory's index no longer holds the gold
    and nothing else could show it: a reading task reads the store, and with references on (s12, s123) the store keeps
    every line, so there the miss is placed by whether the turn reached the document. A "when did I tell you" gold is a
    date no entry holds (``gold_live`` None) and is never evicted."""
    if oracle_right == 0:
        return "ceiling_too"
    read_store = bool(p.get("read")) and bool(p.get("store_holds"))
    kept = arm in (S12, S123) and bool(p.get("store_holds"))
    if p.get("gold_live") is False and not read_store and not kept:
        return "evicted"
    gold_doc = info["refers_to"]
    if gold_doc not in (None, "none") and gold_doc not in (p.get("docs_shown") or ()):
        return "not_resolved"
    if arm == S123 and info["note_evidence"]:
        notes = [ev["turn"] for ev in info["evidence"] if "turn" in ev]
        if any(linked.get((eid, a)) != [gold_doc] for a in notes):
            return "not_linked"
    if not (p.get("shown_has") or {}).get("gold"):
        return "not_shown"
    return "shown_unused"


# =====================================================================================================================
# markdown and main
# =====================================================================================================================

def _fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def markdown(out: dict) -> str:
    L = [f"# A52 slices 1-3, {out['split']}", "", f"{out['registration']}.", ""]
    L += ["## Cells (accuracy by the answer rule; 95 % interval over episodes)", "",
          "| arm | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    for arm, cells in out["cells"].items():
        L.append(f"| {arm} | " + " | ".join(
            f"{_fmt(cells[c]['exact'])} [{_fmt(cells[c]['lo'])}, {_fmt(cells[c]['hi'])}] n={cells[c]['n']}"
            if c in cells else "-" for c in CELLS) + " |")
    L += ["", f"Labels: {json.dumps(out['labels']['kinds']['pooled'])}; {len(out['excluded_items'])} items leave "
          "the bars.", ""]
    for s, why in ((out.get("withdrawn") or {}).get("why") or {}).items():
        L += [f"Withdrawn: **{s}** and its mutants, by {why}.", ""]
    if out["split"] == "dev":
        p = out["picks"]
        L += ["## Picks", "", f"- complete: **{p['complete']}** (missing: {p['missing']})",
              f"- baselines: {json.dumps(p['baselines'])}", f"- attachment: {p['notes'].get('setting')} "
              f"({json.dumps(p['notes'].get('best'))})", f"- gates: {json.dumps(p['gates'])}",
              f"- provenance condition: {json.dumps(p['provenance_condition'])}",
              f"- routes check (guard 8): {json.dumps({k: v for k, v in p['force'].items() if k != 'forced'})}"]
        return "\n".join(L) + "\n"
    for s, block in out["slices"].items():
        L += ["", f"## {s}: all hold **{block['all_hold']}**", "", "| bar | holds | value |", "|---|---|---|"]
        for b in block["bars"] + block["guards"]:
            L.append(f"| {b['bar']} | {b['holds']} | {_fmt(b.get('value'))} |")
    L += ["", f"**Ships: {out['verdict']['ships']}** (complete {out['complete']})."]
    return "\n".join(L) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=("run", "piles", "blind", "label-check", "score", "diagnose"))
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated, of {ARMS}")
    ap.add_argument("--mutants", default="", help=f"comma-separated, of {tuple(MUTANTS)}")
    ap.add_argument("--notes", default=None, help="s123's variant: rule, sim:<tau>, margin:<tau>, or pick (the dev pick)")
    ap.add_argument("--shadow-attach", action="store_true", help="dev: record every variant's scores beside s123's")
    ap.add_argument("--picks-from", default=None, help=f"the dev score with its picks ({PICKS})")
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--self-route-head", default=SELF_ROUTE_HEAD)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--floor-batch", type=int, default=FLOOR_BATCH)
    ap.add_argument("--window-from", default=A50_WINDOW)
    ap.add_argument("--scratch", default="runs/a52-scratch")
    ap.add_argument("--out", default="docs/log/a52-dev-run", help="run: the artefacts' prefix ({out}-{arm}.json)")
    ap.add_argument("--runs", default="docs/log/a52-dev-run", help="score, diagnose, blind: the run's prefix")
    ap.add_argument("--reuse-runs", default=None,
                    help="score, diagnose, blind: the prefix an arm with no artefact under --runs is read from")
    ap.add_argument("--withdraw", type=csv, default=[],
                    help="slices a recorded decision withdrew (WITHDRAWALS; decision 47: s123): with their mutants, "
                         "never run, picked for or scored, and checked against the dev picks on test")
    ap.add_argument("--block", type=int, default=None,
                    help="run: one block, the split's N-th episode file whole (the test in GPU blocks); its --out is "
                         "the score's --runs with -bN")
    ap.add_argument("--blocks", type=int, default=None,
                    help="score, diagnose: read --runs as this many blocks ({runs}-b1 ...), refused until each is in")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry", action="store_true", help="run died and failed episodes again")
    ap.add_argument("--limit", type=int, default=None, help="smoke: the first N episodes or piles")
    ap.add_argument("--episodes", default=None, help="smoke: these episode ids only")
    ap.add_argument("--piles", default=None, help="piles: A42's pile file")
    ap.add_argument("--questions", action="store_true", help="piles: ask the questions too (A42's guard 2)")
    ap.add_argument("--piles-run", default=None, help="score, blind --rule filler: the piles run")
    ap.add_argument("--rule", choices=("answer", "filler"), default="answer")
    ap.add_argument("--what", choices=("rule", "second", "recheck"), default="rule",
                    help="label-check: rule (a sheet's gate), second (the second labeller), recheck (earlier sheets "
                         "read again under the rule as it is now: --sheet, --key, --labels as comma lists; reported)")
    ap.add_argument("--n", type=int, default=GATE["n"])
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--complement-of", type=csv, default=[],
                    help="blind: earlier sheets (comma-separated) whose items the draw leaves out")
    ap.add_argument("--gates", type=csv, default=[], help="score: the label-check files of both rules")
    ap.add_argument("--gate-sheets", type=csv, default=[],
                    help="score: the fresh sheets a gate must have been read on to complete the picks (read_gates)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "run":
        run(args)
    elif args.mode == "piles":
        if not args.piles or not args.json:
            raise SystemExit("--mode piles needs --piles and --json")
        run_piles(args)
    elif args.mode == "blind":
        blind(args)
    elif args.mode == "label-check":
        label_check(args)
    elif args.mode == "score":
        out = score(args)
        path = args.json or ("docs/log/a52-dev.json" if args.split == "dev" else "docs/log/a52.json")
        write_json(path, out)
        if args.md:
            Path(args.md).write_text(markdown(out), encoding="utf-8")
        say(f"wrote {path}" + (f" and {args.md}" if args.md else ""))
    elif args.mode == "diagnose":
        out = diagnose(args)
        path = args.json or f"docs/log/a52-{args.split}-diagnosis.json"
        write_json(path, out)
        say(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
