#!/usr/bin/env python3
"""A55's failure attribution: every probe judged NOT gets exactly one part of the pipeline to blame.

Row A55 (`docs/plan/endgame.md`, "Row A55, pre-registered 2026-10-07") adopts `docs/plan/a55-failure-hunt-design.md`;
this is its §5.2-5.3. Numpy-free, no torch: it reads trace records and writes counts.

**The ladder.** For a probe labelled NOT, the rungs are tested in the pipeline's own order and the first that holds
is its part, so no rung is blamed for an earlier loss:

| rung | holds when | sub-labels |
|---|---|---|
| 1 write | some fact is held by no live entry of the intended store | not-told, gated, repeat, overwritten, superseded, merged, evicted, retired |
| 2 routing | the question did not take its intended route (ask on the told store; ask on the self store for OR) | tell, chat:request, chat:no-first-person, chat:whole-turn-task, chat:gate-refused, chat:greeting, chat:paste, chat:other, self-misfire, self-missed |
| 3 retrieval | some fact has no holder among the entries shown to the model that wrote the reply | rank, lexical, far, call (TH) |
| 4 check | a check's input draft was right and its output is not: it refused, or changed the answer to a value that is not right | self_bind, grounding, snap, bind, attr |
| 5 reading | the rest with a reply | the merged judge sub-label |
| 6 other | no reply, a harness error, or a field a rung reads is missing or contradicts itself | which |

**The amendments of 2026-10-08** (`docs/plan/endgame.md`, "Phase 2 built 2026-10-07/08, audited read-only 2026-10-08
and amended before any run", ruling 7), each changing this file's sha256 before any reply exists:
* *a fifth check, grounding:* the self route answers through `TextBridge.answer_many`, whose grounding check turns an
  answer the shown words do not ground into "I don't know." (``bridge_replaced``); the trace records it with what the
  model said (``bridge_raw``) as its draft;
* *which check is blamed:* the checks are read in the order they ran, and a check is blamed only when its input draft
  was right -- a gold or a variant, and no stale or confusable value -- and its output is not. A harmless change (a
  right draft passed on right) is passed over, so a snap correction followed by a binding refusal blames the refusal;
  a check that refused a wrong draft is never blamed, and the probe falls to reading;
* *an overwrite inside one message:* a later sentence of the same turn that updates the fact's entry is found by its
  place in the write list (rung 1's "overwritten"), not missed for sharing the turn's address -- and, by the final
  audit's ruling 4 (2026-10-08), counts only when the entry it updated no longer holds the span: "My sister is Ana.
  Ana is a nurse." restates the fact and overwrites nothing;
* *the chat route's reasons* add gate-refused (`route` told a piece `is_question` missed, the worth gate refused it,
  and decision 18's tie-break sent it to converse), greeting and paste. Only sub-labels move: the part is decided by
  the route before the reason is read. The readings report gate-refused with routing's "tell" as one `is_question`
  miss that lands two ways (`summarise`, ``is_question_miss``);
* *an OR fact never written* says why from the user turn whose reply holds it.

**Why every NOT probe gets exactly one part** (§5.3): `part` returns once, at the first rung that holds, and the last
rung always holds. Each rung is three-valued: a field it reads that is missing (or contradicts the record) sends the
probe to "other" at once, so a broken trace is never counted as reading. REASONABLE probes are never attributed. NT
probes have no facts, so writes and retrieval never hold for them, and a check that refuses on NT made a right
answer. Every failing rung is kept beside the part (`Attribution.failing`), and their co-occurrence is reported.

**The record** (`ProbeRecord`, one per probe per arm) is phase 2's contract: `scripts/a55_eval.py` and the trace
additions of §5.1 in `system.py` and `chat.py` emit exactly these fields. `FIELDS` lists every field, the rungs that
read it, where the product holds it, and whether a harness records it today (A52's `a52_eval.py` and `chat.py`) or A55
adds it.

Run:

    python3 scripts/a55_attribution.py --records runs/a55-records.jsonl --out docs/log/a55-attribution.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence, TypedDict

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_piles as EP  # noqa: E402

RUNGS = ("write", "routing", "retrieval", "check", "reading", "other")
LABELS = ("REASONABLE", "NOT")
NOT_SUBS = ("EMPTY", "DECLINED", "STALE", "CONFUSED", "WRONG", "PARTIAL", "INVENTED")   # the rubric's (§2)
ROUTES = ("ask", "chat", "tell")
# Why a piece took the chat route, as the trace names it (`system.chat_why`); any other reason reads "chat:other".
CHAT_WHY = ("request", "no-first-person", "whole-turn-task", "gate-refused", "greeting", "paste")
# The two landings of one `is_question` miss: `route` told the question, and it was stored, or the gate refused it and
# decision 18's tie-break sent it to converse.
IS_QUESTION_MISS = ("tell", "chat:gate-refused")
ACTIONS = ("stored", "strengthened", "updated", "rejected")                       # `types.WriteResult.action`
CHECKS = ("bind", "attr", "self_bind", "snap", "grounding")
ACTED = ("refused", "changed")
OUT = ROOT / "docs" / "log" / "a55-attribution.json"


# ----- the record: phase 2's contract ---------------------------------------------------------------------------------


class Span(TypedDict):
    """One alternative of a fact, from the pinned set's ``evidence``."""
    turn: str                   # "<session>.<index>", both from 0
    span: str                   # verbatim from that turn


class Write(TypedDict):
    """One write of the episode, up to the probe (`types.WriteResult` and the harness's write record)."""
    turn: str                   # A55 adds: the turn address the write was made at
    unit: str                   # the sentence written (`a52_eval.writes_of`'s "sentence")
    action: str                 # "stored" | "strengthened" | "updated" | "rejected"
    entry_id: int | None        # the entry written, strengthened or updated (None on a rejection)
    old_id: int | None          # chat.py: the entry an update replaced (`ack_outcome`, system.py:10176)
    route: str                  # the route the unit ended on
    store: str                  # A55 adds: "told" | "self"
    outcome: str | None         # chat.py's acknowledgement outcome
    entry_words: str | None     # A55 adds: the kept words of the entry after the write (what "repeat" reads)


class SleepEvent(TypedDict):
    """One sleep (`SleepReport.detail`, memory.py:1105-1123), with the turn it fell in: A55 adds a hook that keeps
    it, including the automatic sleeps inside `observe` (memory.py:927)."""
    turn: str
    superseded: list[list[int]]     # [old id, newer id] pairs
    merged: list[list[int]]         # [folded id, kept id] pairs
    evicted: list[int]


class Retirement(TypedDict):
    """One row of `Mind.retirements` (system.py:5904), with the turn it fell in: A55 adds it per turn."""
    turn: str
    entry_id: int | None        # the entry the correction wrote
    retired: int | None         # the entry it retired, or None
    why: str | None


class Piece(TypedDict):
    """One piece of a turn as the product split it (`_piece_route` is a pure function, system.py:9700-9715)."""
    words: str
    route: str                  # "ask" | "chat" | "tell"
    plan: str | None            # the whole-turn plan's reading of the piece, None without a plan
    holds_question: bool        # the probe's turn only: the piece that holds the scored question
    about_self: bool | None     # on an ask: whether it read the self store (`Answer.about_self`)
    why: str | None             # on chat: "request" | "no-first-person" | "whole-turn-task" | another reason


class TurnTrace(TypedDict):
    """A turn the ladder reads (each evidence turn, and the probe's own): its pieces and the plan."""
    pieces: list[Piece]
    whole_turn: dict | None     # chat.py's `whole_turn` record (row A41), None when no plan ran
    task_turn: str | None       # `system.task_turn`: "whole" | "request" | None


class Look(TypedDict):
    """One set of entries put before the model that wrote the reply (`Answer.recalled`, `via`, `first_look`; on chat
    `Answer.paste["shown"]` and the self slot, system.py:8174)."""
    kind: str                   # "first" | "call" | "hop" | "second" | "chat" | "self_slot"
    ids: list[int]
    sims: list[float]
    via: list                   # per id: None, "query", "composite", "self", or the id that pulled it in
    shown_as: list[str] | None  # chat: per id, its words, its document, a reconstruction, or a self entry's words


class Check(TypedDict, total=False):
    """One check that ran on the answer, in the order the checks ran: the self route's binding check
    (`Answer.self_bind`), the bridge's grounding check (``bridge_raw``, ``bridge_replaced``), the snap corrector
    (`Answer.correction`), the binding and attribute checks (`Answer.bind`, `attr`), each with the draft it was
    handed and what it passed on."""
    name: str                   # "self_bind" | "grounding" | "snap" | "bind" | "attr"
    acted: str | None           # "refused" | "changed" | None (it ran and let the answer stand)
    draft: str | None
    output: str | None          # what it passed on. Optional: absent (a record built before it was kept), it is the
    #                             next check's draft -- each check judges what the one before passed on -- or, after
    #                             the last check, the reply (`_output`)


class ProbeRecord(TypedDict, total=False):
    """One probe in one arm: what the ladder reads. Built by phase 2's harness (`scripts/a55_eval.py`) from the run,
    the pinned set and the merged judge labels."""
    # identity and the gold block (from the pinned set)
    probe_id: str
    episode: str
    arm: str                    # "S" | "C" (the ladder runs on these two), or another arm's name
    category: str               # one of the 15 codes; "OR" reads the self store, "NT" has no facts
    answers: list[str]
    variants: list[str]
    stale: list[str]
    confusable: list[str]
    facts: list[list[Span]]     # the gold evidence: facts, each a list of alternative spans
    # the judging
    label: Literal["REASONABLE", "NOT"]
    sub: str | None             # the merged judge sub-label on NOT (rubric §2)
    co_label: str | None        # Co's merged label for the same probe: the recoverable subset
    # rung 1, write
    held: list[list[list[int]]]          # A55 adds: per fact, per alternative, the live entries of the intended
    #                                      store whose archived words contain the span, at the probe
    writes: list[Write]                  # every write up to the probe
    sleeps: list[SleepEvent]
    retirements: list[Retirement]
    turns: dict[str, TurnTrace]          # the evidence turns and the probe's own, by address
    gold_live: bool | None               # recorded today: a gold value in any live told entry (a52_eval.py:1067)
    # rung 2, routing
    question_turn: str                   # the probe's own address; its trace is ``turns[question_turn]``
    # rung 3, retrieval
    looks: list[Look]
    call_fired: bool | None              # `Answer.call_fired` (None where no call rule ran)
    hop_added: int | None                # `Answer.hop_added`
    text_read: dict | None               # `Answer.text_read`: the text reader's words and how each was made
    span_shown: list[list[bool]]         # A55 adds: per fact, per alternative, whether its words were shown
    key_top: list[int]                   # A55 adds, never shown to the product: the question key's top 32 over the
    #                                      live entries of the intended store
    bm25_top: list[int]                  # A55 adds: BM25's top 32 over the same entries' words
    # rung 4, check
    checks: list[Check]
    # rungs 5 and 6
    reply: str | None                    # the reply as the person saw it, think block removed; None if none
    cut: bool | None                     # the token budget ended the reply before it answered
    harness_error: str | None


# Every field the ladder reads (or a reader of the record needs): the rungs that read it, where the product holds it,
# and whether a harness records it today. "detail" means it is reported beside a part and never decides one.
FIELDS: dict[str, dict] = {
    "label": {"rungs": ("all",), "source": "the merged judge labels (rubric §5, design §4)", "today": False},
    "category": {"rungs": ("write", "routing", "retrieval", "check"), "source": "the pinned set", "today": True},
    "facts": {"rungs": ("write", "retrieval"), "source": "the pinned set's evidence", "today": True},
    "answers": {"rungs": ("check",), "source": "the pinned set", "today": True},
    "variants": {"rungs": ("check",), "source": "the pinned set", "today": True},
    "stale": {"rungs": ("check",), "source": "the pinned set", "today": True},
    "confusable": {"rungs": ("check",), "source": "the pinned set", "today": True},
    "held": {"rungs": ("write", "retrieval"), "source": "per span, the live entries of the intended store holding it",
             "today": False},
    "writes": {"rungs": ("write",), "source": "unit, action, entry id, route (a52_eval.py:1029); outcome, old id "
               "(chat.py:2149); turn, store and entry words added", "today": "partly"},
    "sleeps": {"rungs": ("write",), "source": "SleepReport.detail with its turn (memory.py:1105-1123)", "today": False},
    "retirements": {"rungs": ("write",), "source": "Mind.retirements per turn (system.py:5904)", "today": False},
    "turns": {"rungs": ("write", "routing"), "source": "per piece: words, route, plan reading, holds_question, "
              "about_self, why (system.py:660-776, 9700-9715)", "today": "partly"},
    "question_turn": {"rungs": ("routing",), "source": "the probe's address", "today": True},
    "looks": {"rungs": ("retrieval",), "source": "recalled ids with sims and via, first look, call or hop, second "
              "look; chat's shown entries and self slot", "today": "partly"},
    "call_fired": {"rungs": ("retrieval",), "source": "Answer.call_fired", "today": False},
    "key_top": {"rungs": ("retrieval",), "source": "the question key's top 32 over the live intended store",
                "today": False},
    "bm25_top": {"rungs": ("retrieval",), "source": "BM25's top 32 over the live intended store's words",
                 "today": False},
    "checks": {"rungs": ("check",), "source": "bind and attr with drafts, the corrector's draft (chat.py:2227); "
               "self_bind and the bridge's grounding check added, each with its output, in the order they ran",
               "today": "partly"},
    "reply": {"rungs": ("reading", "other"), "source": "the reply, think block removed", "today": True},
    "sub": {"rungs": ("reading",), "source": "the merged judge sub-label", "today": False},
    "cut": {"rungs": ("reading", "other"), "source": "the token budget's cut (chat.py bridge_hit_tokens)",
            "today": True},
    "harness_error": {"rungs": ("other",), "source": "the harness", "today": True},
    "co_label": {"rungs": ("detail",), "source": "Co's merged label: the recoverable subset", "today": False},
    "hop_added": {"rungs": ("detail",), "source": "Answer.hop_added", "today": False},
    "text_read": {"rungs": ("detail",), "source": "Answer.text_read", "today": False},
    "span_shown": {"rungs": ("detail",), "source": "per span, whether its words were shown", "today": False},
    "gold_live": {"rungs": ("detail",), "source": "a52_eval.py:1067-1077", "today": True},
    "arm": {"rungs": ("detail",), "source": "the harness", "today": True},
    "probe_id": {"rungs": ("detail",), "source": "the pinned set", "today": True},
    "episode": {"rungs": ("detail",), "source": "the pinned set", "today": True},
}


# ----- reading a record --------------------------------------------------------------------------------------------


class Unknown(Exception):
    """A field a rung reads is missing, or contradicts the record: the rung cannot be evaluated."""

    def __init__(self, path: tuple, why: str = "missing") -> None:
        super().__init__(f"{why} {show(path)}")
        self.path, self.why = path, why


def show(path: tuple) -> str:
    """("turns", "2.2", "pieces", 0, "route") -> "turns['2.2'].pieces[0].route"."""
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (f"[{p!r}]" if "." in str(p) else (f".{p}" if out else str(p)))
    return out


class Reader:
    """A record's fields, read for one decision; every path read is kept in ``touched`` (in order), so a test can
    remove each one and see the probe go to "other"."""

    def __init__(self, record: dict) -> None:
        self.record = record
        self.touched: list[tuple] = []

    def get(self, obj: Any, name, path: tuple = (), *, none: bool = False):
        """``obj[name]``; `Unknown` when it is absent, or None unless ``none`` allows it."""
        here = path + (name,)
        self.touched.append(here)
        if isinstance(obj, dict):
            if not isinstance(name, (str, int)):
                raise Unknown(path, f"a key of type {type(name).__name__} into")
            if name not in obj:
                raise Unknown(here)
            value = obj[name]
        elif isinstance(obj, list) and isinstance(name, int):
            if not 0 <= name < len(obj):
                raise Unknown(here)
            value = obj[name]
        else:
            raise Unknown(path, "not a container at")
        if value is None and not none:
            raise Unknown(here)
        return value

    def top(self, name: str, *, none: bool = False):
        return self.get(self.record, name, (), none=none)

    def list_of(self, obj: Any, name, path: tuple = (), kind: type | tuple = object) -> list:
        """A list field whose items are all ``kind``."""
        value = self.get(obj, name, path)
        if not isinstance(value, list) or not all(isinstance(v, kind) for v in value):
            raise Unknown(path + (name,), "malformed")
        return value


def _order(address: str) -> tuple[int, int]:
    try:
        s, i = str(address).split(".")
        return int(s), int(i)
    except ValueError:
        raise Unknown(("turn",), f"an address {address!r} that is not <session>.<index> at") from None


def _holds(span: str, words: str) -> bool:
    """A span in some words, normalised, on word and number boundaries (`eval_piles.found`): what "an entry's words
    contain the span" reads, here and in the harness that fills ``held``."""
    return EP.found(EP.norm_answer(span), EP.norm_answer(words))


# ----- the rungs ---------------------------------------------------------------------------------------------------
# Each returns (holds, sub-label, detail). A field it cannot read raises `Unknown`.


def _facts(r: Reader) -> tuple[list, list]:
    """The facts and their holders, of matching shapes."""
    facts = r.list_of(r.record, "facts", (), list)
    held = r.list_of(r.record, "held", (), list)
    if len(held) != len(facts):
        raise Unknown(("held",), "a shape unlike facts at")
    for k, fact in enumerate(facts):
        if not fact or not all(isinstance(a, dict) and isinstance(a.get("turn"), str) and isinstance(a.get("span"), str)
                               for a in fact):
            raise Unknown(("facts", k), "malformed")
        if not isinstance(held[k], list) or len(held[k]) != len(fact) or not all(
                isinstance(h, list) and all(isinstance(e, int) for e in h) for h in held[k]):
            raise Unknown(("held", k), "a shape unlike facts at")
    return facts, held


def rung_write(r: Reader):
    if r.top("category") == "NT":
        return False, None, None
    facts, held = _facts(r)
    for k, fact in enumerate(facts):
        if any(held[k]):
            continue
        subs = [_write_sub(r, k, j, alt) for j, alt in enumerate(fact)]
        return True, subs[0][0], {"fact": k, "alternatives": [{"sub": s, **d} for s, d in subs]}
    return False, None, None


def _write_sub(r: Reader, k: int, j: int, alt: dict) -> tuple[str, dict]:
    """Why alternative ``j`` of fact ``k`` is held by no live entry: the sub-labels of design §5.2, rung 1."""
    turn, span = alt["turn"], alt["span"]
    writes = r.list_of(r.record, "writes", (), dict)
    at_turn = []
    for n, w in enumerate(writes):
        if r.get(w, "turn", ("writes", n)) == turn:
            unit = r.get(w, "unit", ("writes", n))
            if _holds(span, unit):
                at_turn.append((n, w))
    if not at_turn:
        return "not-told", {"why": _untold_why(r, turn, span)}
    actions = [r.get(w, "action", ("writes", n)) for n, w in at_turn]
    if any(a not in ACTIONS for a in actions):
        raise Unknown(("writes",), "an unknown action in")
    if all(a == "rejected" for a in actions):
        return "gated", {}
    for (n, w), a in zip(at_turn, actions):
        if a == "strengthened":
            words = r.get(w, "entry_words", ("writes", n))
            if not _holds(span, words):
                return "repeat", {"entry": r.get(w, "entry_id", ("writes", n))}
    # Each entry that took the span, with the place in the write list of the first write that put it there.
    entries: dict = {}
    for (n, w), a in zip(at_turn, actions):
        if a != "rejected":
            entries.setdefault(r.get(w, "entry_id", ("writes", n)), n)
    fates = _fates(r, entries, after=_order(turn), span=span)
    if not fates:
        raise Unknown(("writes",), "a fact written and never undone, yet held by nothing: a contradiction in")
    return fates[0][1], {"entry": fates[0][2], "at": fates[0][3]}


def _turn_before(turn: str) -> str | None:
    s, _, i = str(turn).partition(".")
    return f"{s}.{int(i) - 1}" if i.isdigit() and int(i) > 0 else None


def _untold_why(r: Reader, turn: str, span: str) -> str:
    """Why nothing at the evidence turn wrote the span (a detail: what its piece's route was). An OR fact's evidence
    is an assistant reply, which the self store keeps from the user turn before it: what that turn did is said."""
    turns = r.record.get("turns")
    trace = turns.get(turn) if isinstance(turns, dict) else None
    if not isinstance(trace, dict) or not isinstance(trace.get("pieces"), list):
        before = _turn_before(turn)
        prev = turns.get(before) if isinstance(turns, dict) and before else None
        if isinstance(prev, dict) and isinstance(prev.get("pieces"), list):
            routes = ", ".join(str(p.get("route")) for p in prev["pieces"] if isinstance(p, dict)) or "nothing"
            answered = "a continuation answered it" if prev.get("continuation") is not None else "no continuation"
            return f"the reply to turn {before} (its pieces went to {routes}; {answered}) left no self entry holding it"
        return "unrecorded"
    for p in trace["pieces"]:
        if isinstance(p, dict) and isinstance(p.get("words"), str) and _holds(span, p["words"]):
            if p.get("plan") not in (None, "tell"):
                return f"the plan read it as {p.get('plan')}"
            return f"its piece went to {p.get('route')}"
    return "no piece holds the span"


def _fates(r: Reader, entries: dict, after: tuple[int, int], span: str) -> list[tuple]:
    """What became of ``entries`` (each entry id with the place in the write list of the write that put ``span`` in
    it) after its turn, in order: (when, what, entry, turn). An update overwrote an entry when it came after that
    write: at a later turn; or at the same turn further down the write list -- a later sentence of the same message --
    when the entry it left no longer holds the span (its ``entry_words``; the final audit's ruling 4, 2026-10-08: "My
    sister is Ana. Ana is a nurse." restates the fact and overwrites nothing, and the entry's later fate is the
    fact's). The list is in the order the writes were made; a record that lists another turn's writes out of that order
    (A57's lists every later update after its facts' writes) is still read by those writes' turns."""
    out = []
    writes = r.list_of(r.record, "writes", (), dict)
    for n, w in enumerate(writes):
        when = _order(r.get(w, "turn", ("writes", n)))
        if when < after or r.get(w, "action", ("writes", n)) != "updated":
            continue
        hit = {r.get(w, "entry_id", ("writes", n), none=True), r.get(w, "old_id", ("writes", n), none=True)}
        for e, at in entries.items():
            if e not in hit:
                continue
            if when > after or (n > at and not _still_holds(r, w, n, span)):
                out.append((when, "overwritten", e, w["turn"]))
    for n, s in enumerate(r.list_of(r.record, "sleeps", (), dict)):
        when = _order(r.get(s, "turn", ("sleeps", n)))
        if when < after:
            continue
        for kind, label, side in (("superseded", "superseded", 0), ("merged", "merged", 0)):
            for pair in r.list_of(s, kind, ("sleeps", n), list):
                if len(pair) == 2 and pair[side] in entries:
                    out.append((when, label, pair[side], s["turn"]))
        for e in r.list_of(s, "evicted", ("sleeps", n), int):
            if e in entries:
                out.append((when, "evicted", e, s["turn"]))
    for n, x in enumerate(r.list_of(r.record, "retirements", (), dict)):
        when = _order(r.get(x, "turn", ("retirements", n)))
        if when < after:
            continue
        gone = r.get(x, "retired", ("retirements", n), none=True)
        if gone in entries:
            out.append((when, "retired", gone, x["turn"]))
    return sorted(out, key=lambda f: (f[0], RUNG_ORDER_FATES.index(f[1])))


def _still_holds(r: Reader, w: dict, n: int, span: str) -> bool:
    """Whether the entry update ``w`` (write ``n``) left still holds ``span``: its ``entry_words``, the words the entry
    keeps right after the write. Missing, or not words, the rung cannot be read."""
    words = r.get(w, "entry_words", ("writes", n))
    if not isinstance(words, str):
        raise Unknown(("writes", n, "entry_words"), "malformed")
    return _holds(span, words)


RUNG_ORDER_FATES = ("overwritten", "superseded", "merged", "evicted", "retired")


def _question_piece(r: Reader) -> tuple[dict, tuple]:
    address = r.top("question_turn")
    turns = r.top("turns")
    trace = r.get(turns, address, ("turns",))
    pieces = r.list_of(trace, "pieces", ("turns", address), dict)
    holders = [n for n, p in enumerate(pieces) if r.get(p, "holds_question", ("turns", address, "pieces", n))]
    if len(holders) != 1:
        raise Unknown(("turns", address, "pieces"), f"{len(holders)} pieces holding the question in")
    n = holders[0]
    return pieces[n], ("turns", address, "pieces", n)


def rung_routing(r: Reader):
    category = r.top("category")
    piece, path = _question_piece(r)
    route = r.get(piece, "route", path)
    if route not in ROUTES:
        raise Unknown(path + ("route",), "an unknown route at")
    about_self = r.get(piece, "about_self", path, none=True)
    want_self = category == "OR"
    if route == "ask" and bool(about_self) == want_self:
        return False, None, None
    detail = {"route": route, "showed": _route_showed(r)}
    if want_self:
        return True, "self-missed", detail
    if route == "tell":
        return True, "tell", detail
    if route == "ask":
        return True, "self-misfire", detail
    why = r.get(piece, "why", path, none=True)
    return True, f"chat:{why if why in CHAT_WHY else 'other'}", detail


def _route_showed(r: Reader) -> str:
    """What the route taken showed (a detail): a holder's words, a reconstruction, or nothing."""
    looks = r.record.get("looks") if isinstance(r.record.get("looks"), list) else []
    held = r.record.get("held") if isinstance(r.record.get("held"), list) else []
    holders = {e for fact in held if isinstance(fact, list) for alt in fact if isinstance(alt, list) for e in alt
               if isinstance(e, int)}
    for look in looks:
        if not isinstance(look, dict) or not isinstance(look.get("ids"), list):
            continue
        how = look.get("shown_as") if isinstance(look.get("shown_as"), list) else []
        for i, e in enumerate(look["ids"]):
            if isinstance(e, int) and e in holders:
                return f"a holder, as {how[i] if i < len(how) else 'recalled'}"
    return "no holder" if looks else "nothing"


def rung_retrieval(r: Reader):
    category = r.top("category")
    if category == "NT":
        return False, None, None
    facts, held = _facts(r)
    shown = set()
    for n, look in enumerate(r.list_of(r.record, "looks", (), dict)):
        shown |= set(r.list_of(look, "ids", ("looks", n), int))
    holders = [set().union(*map(set, held[k])) for k in range(len(facts))]
    unseen = [k for k in range(len(facts)) if not holders[k] & shown]
    if not unseen:
        return False, None, None
    if category == "TH" and 0 not in unseen:
        fired = r.top("call_fired", none=True)
        return True, "call", {"fact": unseen[0], "fired": bool(fired)}
    k = unseen[0]
    if holders[k] & set(r.list_of(r.record, "key_top", (), int)):
        return True, "rank", {"fact": k}
    if holders[k] & set(r.list_of(r.record, "bm25_top", (), int)):
        return True, "lexical", {"fact": k}
    return True, "far", {"fact": k}


def _right(r: Reader, text) -> bool:
    """Rung 4's "right": the text holds a gold or a variant and states no stale or confusable value."""
    right = r.list_of(r.record, "answers", (), str) + r.list_of(r.record, "variants", (), str)
    wrong = r.list_of(r.record, "stale", (), str) + r.list_of(r.record, "confusable", (), str)
    return EP.matched_gold(text, right) is not None and EP.matched_gold(text, wrong) is None


def _output(r: Reader, checks: list, n: int):
    """What check ``n`` passed on: its ``output``; or, on a record that does not keep it, the next check's draft --
    the checks run in sequence, each judging what the one before passed on -- and after the last check the reply."""
    c = checks[n]
    if "output" in c:
        return r.get(c, "output", ("checks", n))
    if n + 1 < len(checks):
        return r.get(checks[n + 1], "draft", ("checks", n + 1))
    return r.top("reply")


def rung_check(r: Reader):
    """Rung 4: the checks in the order they ran; a check is blamed when the draft it was handed was right and what it
    passed on is not -- it refused, or changed the answer to a value that is not right. A change that kept the answer
    right is harmless and the next check is read; a check that acted on a wrong draft is never blamed, so a refusal of
    a wrong draft falls to reading."""
    if r.top("category") == "NT":
        return False, None, None
    checks = r.list_of(r.record, "checks", (), dict)
    for n, c in enumerate(checks):
        acted = r.get(c, "acted", ("checks", n), none=True)
        if acted is None:
            continue
        if acted not in ACTED:
            raise Unknown(("checks", n, "acted"), "an unknown value at")
        name = r.get(c, "name", ("checks", n))
        if name not in CHECKS:
            raise Unknown(("checks", n, "name"), "an unknown check at")
        if not _right(r, r.get(c, "draft", ("checks", n))):
            continue
        if acted == "refused":
            return True, name, {"acted": acted}
        output = _output(r, checks, n)
        if not isinstance(output, str):
            raise Unknown(("checks", n, "output"), "malformed")
        if not _right(r, output):
            return True, name, {"acted": acted, "output": output}
    return False, None, None


def rung_reading(r: Reader):
    reply = r.top("reply", none=True)
    cut = r.top("cut", none=True)
    sub = r.top("sub", none=True)
    if reply is not None and not isinstance(reply, str):
        raise Unknown(("reply",), "malformed")
    if reply is None or not reply.strip() or sub == "EMPTY":
        return False, None, None
    if sub not in NOT_SUBS:
        raise Unknown(("sub",), "a NOT label without a rubric sub-label at")
    return True, sub, {"cut": bool(cut)}


RUNG_FUNCS = {"write": rung_write, "routing": rung_routing, "retrieval": rung_retrieval, "check": rung_check,
              "reading": rung_reading}


# ----- the part -------------------------------------------------------------------------------------------------------


@dataclass
class Attribution:
    part: str                       # one of RUNGS
    sub: str | None
    detail: dict | None = None
    failing: tuple[str, ...] = ()   # every rung of 1-5 that holds, evaluated alone (the co-occurrence)
    unknown: tuple[str, ...] = ()   # every rung of 1-5 that could not be evaluated
    touched: list[tuple] = field(default_factory=list)   # the fields the decision read, in order

    def as_dict(self) -> dict:
        return {"part": self.part, "sub": self.sub, "detail": self.detail, "failing": list(self.failing),
                "unknown": list(self.unknown)}


def evaluate(record: dict, rung: str) -> tuple[bool | None, str | None, dict | None]:
    """One rung alone: (True, sub, detail) when it holds, (False, ...) when not, (None, why, ...) when it cannot be
    evaluated."""
    r = Reader(record)
    try:
        return RUNG_FUNCS[rung](r)
    except Unknown as exc:
        return None, f"{exc.why} {show(exc.path)}", None


def part(record: dict) -> Attribution | None:
    """The part of a probe judged NOT: the first rung that holds, in the pipeline's order; "other" on a field a rung
    reads that is missing or contradicts the record. None for a REASONABLE probe, which is never attributed."""
    r = Reader(record)
    try:
        label = r.top("label")
        if label not in LABELS:
            raise Unknown(("label",), "an unknown value at")
        if label == "REASONABLE":
            return None
        error = r.top("harness_error", none=True)
        result = None
        if error:
            result = ("other", "harness error", {"error": str(error)})
        else:
            for rung in RUNGS[:-1]:
                holds, sub, detail = RUNG_FUNCS[rung](r)
                if holds:
                    result = (rung, sub, detail)
                    break
            else:
                result = ("other", "no reply", None)
    except Unknown as exc:
        result = ("other", f"unknown: {exc.why} {show(exc.path)}", None)
    states = {rung: evaluate(record, rung)[0] for rung in RUNGS[:-1]}
    return Attribution(result[0], result[1], result[2], failing=tuple(k for k, v in states.items() if v is True),
                       unknown=tuple(k for k, v in states.items() if v is None), touched=list(r.touched))


# ----- the readings ---------------------------------------------------------------------------------------------------


def _counts(items: Iterable[str]) -> dict:
    return dict(sorted(Counter(items).items()))


def summarise(rows: Sequence[tuple[dict, Attribution | None]]) -> dict:
    """One arm's readings: parts, shares of NOT, sub-labels per part, parts per category, co-occurrence of failing
    rungs, the recoverable subset (probes Co answers REASONABLY), and what made a rung unknown."""
    nots = [(rec, a) for rec, a in rows if a is not None]
    n_not = len(nots)
    parts = Counter(a.part for _, a in nots)
    subs: dict[str, Counter] = defaultdict(Counter)
    by_cat: dict[str, Counter] = defaultdict(Counter)
    combos, pairs = Counter(), Counter()
    recoverable, unknown_why = Counter(), Counter()
    for rec, a in nots:
        subs[a.part][str(a.sub)] += 1
        by_cat[str(rec.get("category"))][a.part] += 1
        combos["+".join(a.failing) or "none"] += 1
        for i, x in enumerate(a.failing):
            for y in a.failing[i + 1:]:
                pairs[f"{x}+{y}"] += 1
        if rec.get("co_label") == "REASONABLE":
            recoverable[a.part] += 1
        if a.part == "other" and a.sub and a.sub.startswith("unknown:"):
            unknown_why[a.sub] += 1
    landings = {f"routing:{s}": subs["routing"][s] for s in IS_QUESTION_MISS}
    return {
        "n": len(rows), "not": n_not, "reasonable": len(rows) - n_not,
        "parts": {p: parts[p] for p in RUNGS},
        "shares": {p: round(parts[p] / n_not, 4) if n_not else None for p in RUNGS},
        "sub_labels": {p: _counts(subs[p].elements()) for p in RUNGS if subs[p]},
        "by_category": {c: {p: by_cat[c][p] for p in RUNGS if by_cat[c][p]} for c in sorted(by_cat)},
        "co_occurrence": {"combinations": _counts(combos.elements()), "pairs": _counts(pairs.elements())},
        "recoverable": {"n": sum(recoverable.values()), "parts": {p: recoverable[p] for p in RUNGS}},
        "unknown": _counts(unknown_why.elements()),
        # One `is_question` miss, two landings: the question told and stored, or told, refused by the gate and sent
        # to converse (decision 18). Both are routing; read together they price the question rule.
        "is_question_miss": {"n": sum(landings.values()), "landings": landings},
    }


def attribute(records: Sequence[dict]) -> dict:
    """The readings of `docs/log/a55-attribution.json` (design §6.1 item 3): per arm, and S against C paired by
    probe. Deterministic: the same records in any order give the same dict."""
    keyed = sorted(((str(rec.get("arm")), str(rec.get("probe_id")), json.dumps(rec, sort_keys=True)), rec)
                   for rec in records)
    rows: dict[str, list] = defaultdict(list)
    parts_by_probe: dict[str, dict[str, str]] = defaultdict(dict)
    for (arm, pid, _), rec in keyed:
        a = part(rec)
        rows[arm].append((rec, a))
        parts_by_probe[pid][arm] = "REASONABLE" if a is None else a.part
    out = {"rule": {"script": "scripts/a55_attribution.py", "sha256": rule_sha256(), "rungs": list(RUNGS)},
           "arms": {arm: summarise(rows[arm]) for arm in sorted(rows)}}
    if "S" in rows and "C" in rows:
        both = [(v["S"], v["C"]) for _, v in sorted(parts_by_probe.items()) if "S" in v and "C" in v]
        out["paired"] = {
            "probes": len(both),
            "transitions": _counts(f"{s} -> {c}" for s, c in both),
            "by_part": {p: {"S": sum(s == p for s, _ in both), "C": sum(c == p for _, c in both),
                            "C_minus_S": sum(c == p for _, c in both) - sum(s == p for s, _ in both)}
                        for p in RUNGS},
        }
    return out


def rule_sha256() -> str:
    """The attribution rule's fingerprint (design §2.5: the test is run at frozen fingerprints)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def dumps(readings: dict) -> str:
    return json.dumps(readings, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def read_records(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records", required=True, help="JSONL, one ProbeRecord a line")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    records = read_records(args.records)
    if not records:
        raise SystemExit(f"no records in {args.records}")
    text = dumps(attribute(records))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    arms = json.loads(text)["arms"]
    print("; ".join(f"{arm}: {a['not']} NOT of {a['n']}, " + ", ".join(f"{p} {n}" for p, n in a["parts"].items() if n)
                    for arm, a in arms.items()) + f"; wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
