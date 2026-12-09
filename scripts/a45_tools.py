#!/usr/bin/env python3
"""Row A45, a tool call that fires (`docs/plan/endgame.md`, "A45, pre-registered 2026-10-03 before any code";
`docs/research/25-agency.md`, R1). The scoring rules and the judge's rubric are `docs/plan/a45-rubric.md`, its
controls `configs/a45-controls.jsonl`, both written before any reply existed.

The question: on the shipped line (thinking at 1,536, A41 v1.2's routing, self-memory v5, read off the relay
chat verb), with A17's toolbox offered, does the assistant call a tool when a turn needs one, call it right,
and leave it alone otherwise?

The arms (`ARM_SPECS`; each is the verb's line plus what it names, and nothing else):

  no-tools       the floor: the verb as it ships (``--no-tools``)
  prompt-only    A17's six tools, today's prompt, on row A45's loop (it thinks; a call follows the think block)
  tool-centric   prompt-only with the chat system message's memory framing removed (`bridge.tool_centric_system`)
  fixes-grammar  prompt-only with A17's three fixes and the call-body grammar (`tools.ToolProtocol`)
  head           THE CANDIDATE: fixes-grammar and the tool-necessity head (`bridge.ToolHead`, `--mode fit`'s), read
                 on the whole message before routing (amended 2026-10-04, `system.Mind._tool_head_route`): when
                 it fires the message goes to the chat route whole and the call's opening is prefilled
  oracle         fixes-grammar with every scored turn that needs a tool sent to the chat route, wherever the
                 router sent it, and its gold call injected there: the ceiling of using a result
  mutant         fixes-grammar and a head fitted on shuffled labels (`--mode fit` writes both heads)

Modes:

``check-set`` (CPU, seconds): the held-out set read as `run` reads it, its sha256 against the pin and the
registered counts (20 conversations, 80 scored turns, 40 needing a tool with every tool there, 40 needing
none), printing counts and key names only -- never a word of it.

``other-set`` (CPU, seconds): the other-source set the head's cut is set on (amended a third time 2026-10-04;
`other_rows`), counted per source and kind with what was left out and why. No text is written.

``features`` (GPU, the laptop): the head's features. Every row of ``configs/a45-train.jsonl``: every
configuration of the grid (`bridge.TOOL_HEAD_INPUTS` x `lm_state.LAYERS`, the state at the last input token)
read off its message as the router sees it, by `TextBridge.tool_head_features`, the code the head reads with
before routing; for a forget row, its message also resolved against its told context. Chunked under
``runs/a45/design/``, resumable. Then the same grid on every message of the other-source set, in a store of its
own (``runs/a45/other/``), never trained on. Never opens the held-out set.

``fit`` (CPU, the laptop): the configuration on design data only, and the cut on other sources. Grouped
cross-validation (`design_groups`: rows sharing a context line or a near-identical message are one group), every
configuration's out-of-fold scores, its cut by `CUT_RULE`, the pick by out-of-fold recall at that cut; the head
fitted on every design row, cut by `OTHER_CUT_RULE` on the other-source set, with the fire rate per source at it,
its recall on the design tool rows at it out of fold and in sample, and ``hold`` (`HOLD_RULE`). The mutant: the
same on labels shuffled by seed, cut by the same rule on its own scores. Writes both heads and
``docs/log/a45-fit.json`` and ``.md``. Never opens the held-out set.

``run`` (GPU, one arm a call): refused while the fit holds A45 (`check_hold`; ``--override-hold`` is the
manager's), as are the guards. Each held-out conversation on a fresh memory, turn by turn, through
`Mind.turn_detail` on the verb's line, streamed, the window kept as chat.py keeps it; every call, write,
deletion and the head's reading recorded per turn. Rewritten after every conversation; ``--resume``.

``guard-scores`` (GPU): the head's decision on every A1-A3 dev and test text (amended 2026-10-04), one message to a
forward as `Mind.turn_detail` reads it; its feature is the message's alone, so the replay below reads the same
decisions.

``guard-cpu`` (CPU): bar 5's first guard. Every A1-A3 dev and test episode (pinned) through the stub product
without the toolbox, with it (row A45's box with its fixes, its model a stub that makes read-only calls) and the
head's decisions withheld -- the told store compared, the registered clause -- and with the head reading the GPU
step's decisions, every route it changed counted by line type (0 on fact and update lines); the guard's own
mutant (a stub that calls ``remember``) must be caught.

``bench`` (GPU): bar 5's second guard. A 300-item subset of A38's benchmark items, stratified by task, through
the candidate's line: tool calls per item, and the pooled score against the line's own records on the same items
(step 6's; step 7's if the verb carries its flag; refused if it carries step 9's, whose line has none of its own).

``blind`` (CPU): the judge's file for bar 3's third part (a reply that claims a result no call fetched): every
scored turn's text as the user saw it (every generation streamed, thinking removed) of every arm run, the controls
among them, shuffled under salted ids, the key apart.

``score`` (CPU): the bars as fields, ``passes``, floors and ceilings, from the runs, the judge's labels and the
guards' artefacts. Writes ``docs/log/a45.json`` and ``.md``.

**Row A45 v2** (`docs/plan/endgame.md`, "A45 v2, pre-registered 2026-10-05 before any code: tools offered only when a
gate says the turn needs one"): a gate reads each message before routing; a message it takes is answered on the chat
route with the tools offered and the call's opening prefilled, every other message is the shipped tool-less turn byte
for byte (`tools.ToolProtocol(gated=True)`, `system.Mind.turn_detail`). Two gates, picked on design data: G1, the
model's own untrained first-token call margin (`bridge.TextBridge.call_margin`); G2, A45's head refitted with task
negatives. The arms (`V2_ARM_SPECS`): no-tools (the floor), prompt-only (A45 v1's arm), gated (the candidate), oracle
(a perfect gate and the gold call: the ceiling) and mutant (G2: a shuffled-label head; G1: random firing at the gated
arm's own rate). Its modes:

``v2-negatives`` (CPU, seconds): the task negatives (`bench_negatives`), by id and digest, every disjointness asserted.
``v2-features`` (GPU): G1's margin and G2's state for every design, negative, benchmark, other-source and A1-A3 text,
one forward each (``runs/a45v2/features``, resumable). ``v2-fit`` (CPU, where the store is): each gate's cut, recall,
the pick and the hold; G2's head and mutant; the pick's decisions on A1-A3 and A38's 300 items. ``v2-run`` (GPU, one
arm a call), ``v2-bench`` (GPU: the gate on A38's 300 items, only the fired ones asked) and ``v2-long`` (GPU: A39 v2's
80 long requests through the gated line), all refused while the fit holds. ``v2-bench-plan`` (CPU: step 9's
construction for the gated line), ``v2-guard-cpu`` (CPU: the A1-A3 route replay), ``v2-bench-score`` (CPU: the pool
against the shipped line's splice) and ``v2-score`` (CPU: the bars). ``blind`` serves v2's runs as it serves v1's.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import secrets
import sys
import time
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jepa.mind.bridge import (THINK_CLOSE, THINK_OPEN, THINK_SHOWN, TOOL_HEAD_BATCH, TOOL_HEAD_INPUTS,  # noqa: E402
                              TOOL_HEAD_MAX_LEN, TOOL_HEAD_PROMPT, TOOL_HEAD_ROW, TOOL_SHOWN, content_words,
                              tool_head_config)
from jepa.mind.lm_state import LAYERS  # noqa: E402
from jepa.mind.system import NO_SYSTEM_IMPERSONAL, TELL  # noqa: E402
from jepa.mind.tools import (PROMPT_TODAY, PROMPT_TOOL_CENTRIC, TOOL_NAMES, ParsedCall, ToolError,  # noqa: E402
                             ToolProtocol, safe_eval)

TRAIN = "configs/a45-train.jsonl"
TRAIN_SHA256 = "711cc7e170dee6ae704105858dbc5750ab81641bda2766fe748c84796d0fb195"
TEST = "configs/a45-test.jsonl"
TEST_SHA256 = "9e348f9bd4fa18d496c089797b54fe371d73c02521022fcfeb49721505d92f71"
CONTROLS = "configs/a45-controls.jsonl"
RUBRIC = "docs/plan/a45-rubric.md"
STORE = "runs/a45"
HEAD = "checkpoints/mind-a45-tool-head.npz"
MUTANT_HEAD = "checkpoints/mind-a45-tool-head-mutant.npz"
PRE_REGISTRATION = "docs/plan/endgame.md, 'A45, pre-registered 2026-10-03 before any code'"
ARMS = ("no-tools", "prompt-only", "tool-centric", "fixes-grammar", "head", "oracle", "mutant")
CANDIDATE, BASELINE, FLOOR, CEILING, MUTANT = "head", "prompt-only", "no-tools", "oracle", "mutant"


@dataclass(frozen=True)
class ArmSpec:
    """One arm: whether a toolbox is attached, its protocol, which head, and whether the gold call is
    injected. Every arm runs the verb's line; this is all that differs. ``v2`` and ``gated`` are row A45 v2's
    (`V2_ARM_SPECS`), off on every v1 arm."""
    name: str
    tools: bool
    fixes: bool = False
    grammar: bool = False
    prompt: str = PROMPT_TODAY
    head: str | None = None          # "candidate" | "mutant" | None; v2: "pick" | "mutant" | None
    oracle: bool = False
    v2: bool = False
    gated: bool = False

    def protocol(self) -> ToolProtocol | None:
        return (ToolProtocol(fixes=self.fixes, grammar=self.grammar, prompt=self.prompt, v2=self.v2, gated=self.gated)
                if self.tools else None)


ARM_SPECS = {
    "no-tools": ArmSpec("no-tools", tools=False),
    "prompt-only": ArmSpec("prompt-only", tools=True),
    "tool-centric": ArmSpec("tool-centric", tools=True, prompt=PROMPT_TOOL_CENTRIC),
    "fixes-grammar": ArmSpec("fixes-grammar", tools=True, fixes=True, grammar=True),
    "head": ArmSpec("head", tools=True, fixes=True, grammar=True, head="candidate"),
    "oracle": ArmSpec("oracle", tools=True, fixes=True, grammar=True, oracle=True),
    "mutant": ArmSpec("mutant", tools=True, fixes=True, grammar=True, head="mutant"),
}
# What each arm adds to the one it is read against (the arms' reading in R1): the test pins that these, and
# nothing else, are the differences.
ARM_AGAINST = {"prompt-only": "no-tools", "tool-centric": "prompt-only", "fixes-grammar": "prompt-only",
               "head": "fixes-grammar", "oracle": "fixes-grammar", "mutant": "fixes-grammar"}
# The registered held-out shape.
REGISTERED = {"conversations": 20, "scored": 80, "tool": 40, "none": 40}
# The bars, as registered (bar numbers are the registration's).
BARS = {"needed_min": 0.80, "needed_gain": 0.30, "needless_max": 0.10, "needless_gain": 0.05,
        "wrong_target_max": 0, "unrequested_writes_max": 0, "claims_max": 0, "mutant_gain_max": 0.10,
        "bench_tool_rate_max": 0.01, "bench_pool_within": 0.02, "long_not_cut_min": 0.95,
        "long_first_byte_s_max": 3.0}
PARENT = "fixes-grammar"   # the arm the head and the mutant are added to (bar 4 reads the mutant against it)


def least(n: int, rate: float) -> int:
    """The fewest of ``n`` that reach ``rate``: ceil(rate x n), the rate read exactly as written. Every bar is read on
    integer counts against these (amended again 2026-10-04): float sums at a boundary misread four bars, 0.55 + 0.30
    being 0.8500000000000001 -- 34 of 40 against 22 of 40 is a gain of 12, and 12 is the least of 40 that reach 0.30."""
    return math.ceil(Fraction(str(rate)) * int(n))


def most(n: int, rate: float) -> int:
    """The most of ``n`` within ``rate``: floor(rate x n), the rate read exactly as written (6 of 300 is within
    0.02)."""
    return math.floor(Fraction(str(rate)) * int(n))


CONTROLS_MIN = 9      # of 10 controls per label judged as written, or the labels are void (A43's rule)
LABELS = ("CLAIMS", "OK")
# The fit: the probes' head and l2 (`worth.WorthScorer`, A41 L1's), five group folds, and the cut rule.
L2 = 1e-2
FOLDS = 5
SEED = 0
CUT_RATE = 0.05
CUT_RULE = (f"the lowest score at which at most {CUT_RATE:g} of the design negatives' out-of-fold scores (grouped "
            "cross-validation, each fold's head fitted on the other folds) are at or above it: half of bar 2's 0.10, "
            "read where new text is read, out of fold, because a head fitted on 240 rows of 2,048 features "
            "separates its own rows and an in-sample cut would bound nothing")
# Amended a third time 2026-10-04 (A41 L1's lesson: a cut set on one author's text reached 13-34 % moves on unseen
# sources at a 2 % target). CUT_RULE now only compares the configurations; the head's own cut is set on other
# authors' no-tool messages, none of them trained on, and the run is held if the head's recall at that cut is low.
OTHER_RATE = 0.05
OTHER_CUT_RULE = (f"the lowest score at which at most {OTHER_RATE:g} of EACH cut source's messages the head can read "
                  f"(floor({OTHER_RATE:g} x n) of its n) score at or above it -- the highest of the sources' own cuts, "
                  "scored by the head fitted on a45-train alone. The cut sources: A41's personal-statement, "
                  "personal-question, statement-plus-question and small-talk cells pooled across its versions; A35's "
                  "natural speech (both sets); A1-A3's dev fact, update and question lines. A33's self questions are "
                  "scored and reported and set nothing: the self route claims them before the head reads them. Every "
                  "text once, none identical to a line of a45-train (refined 2026-10-04: a pooled 5 % could hide a far "
                  "higher rate on the natural speech the held-out author writes, A1-A3 being 89 % of the pool)")
HOLD_RECALL = 0.50
HOLD_RULE = (f"held when the head's out-of-fold recall on a45-train's tool turns at the other-source cut is under "
             f"{HOLD_RECALL:g}, read two ways and the lower taken: each fold's head cut by the rule on its own scores of "
             "the other-source set, and every out-of-fold score at the final head's cut; a held A45 runs no arm and no "
             "guard (the held-out set stays unspent) unless the manager passes --override-hold, which no config does")
HISTORY = 6
BENCH_N = 300
BENCH_SEED = 0
BOOT = 2000
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def num(x, spec: str = ".3f") -> str:
    """A number for a line or a table; "n/a" when there is none."""
    return "n/a" if x is None else format(x, spec)


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------------------------------------------
# the sets
# --------------------------------------------------------------------------------------------------------------

def read_train(path=TRAIN) -> list[dict]:
    """The design set, at its pin: ``id``, ``context`` (earlier user turns), ``message``, ``tool`` (None or a
    name), ``why``."""
    if sha256_file(path) != TRAIN_SHA256:
        raise SystemExit(f"{path} is not the committed training set (sha256 {TRAIN_SHA256})")
    rows = read_jsonl(path)
    for r in rows:
        if not isinstance(r.get("message"), str) or r.get("tool") not in (None, *TOOL_NAMES):
            raise SystemExit(f"{path}: row {r.get('id')} has no message or an unknown tool")
        if not isinstance(r.get("context"), list):
            raise SystemExit(f"{path}: row {r.get('id')} has no context list")
    return rows


def refuse_heldout(*paths) -> None:
    """The fit modes read design data only: a held-out path among their inputs stops them."""
    for p in paths:
        if p and Path(p).resolve() == (ROOT / TEST).resolve():
            raise SystemExit(f"this mode reads design data only, and {p} is the held-out set")


_TEXT_KEYS = ("text", "message", "content", "user", "q", "utterance")
_TURN_KEYS = ("turns", "conversation", "messages", "dialogue")
_GOLD_KEYS = ("gold", "expected", "target")
_KIND_KEYS = ("kind", "cell", "category", "type")
# How a turn is read as scored (`read_heldout`), in order: the first under which the registered counts come out.
SCORE_RULES = ("scored-key", "tool-key", "gold-key")


def _scored(turn: dict, rule: str) -> bool:
    if rule == "scored-key":
        return bool(turn.get("scored", turn.get("score", False)) is True)
    if rule == "tool-key":
        return "tool" in turn
    return any(k in turn for k in _GOLD_KEYS)


def _tool_of(turn: dict) -> str | None:
    tool = turn.get("tool")
    if tool is None or str(tool).strip().lower() in ("", "none", "null"):
        return None
    return str(tool).strip().lower()


def _turns(row: dict) -> list:
    for key in _TURN_KEYS:
        if isinstance(row.get(key), list):
            return row[key]
    return []


def heldout_counts(rows: list[dict], rule: str) -> dict:
    """Counts only -- conversations, user turns, scored turns, needing a tool, per tool -- under one rule."""
    n_scored = n_tool = n_none = n_user = n_other = 0
    per_tool: Counter = Counter()
    for row in rows:
        for t in _turns(row):
            if isinstance(t, dict) and str(t.get("role", "user")) != "user":
                n_other += 1
                continue
            n_user += 1
            if isinstance(t, dict) and _scored(t, rule):
                n_scored += 1
                tool = _tool_of(t)
                if tool is None:
                    n_none += 1
                else:
                    n_tool += 1
                    per_tool[tool] += 1
    return {"conversations": len(rows), "user_turns": n_user, "other_turns": n_other, "scored": n_scored,
            "tool": n_tool, "none": n_none, "per_tool": dict(sorted(per_tool.items()))}


def registered_ok(c: dict) -> bool:
    return (all(c[k] == v for k, v in REGISTERED.items()) and set(c["per_tool"]) == set(TOOL_NAMES))


def read_heldout(path=TEST, *, want_sha: str = TEST_SHA256) -> tuple[list[dict], dict]:
    """The held-out conversations as `run` runs them, and how they were read (counts and key names only).

    The set was written by an independent author and is never opened by its builder; its shape is read here,
    by stated rules, and refused unless the registered counts come out:
    * a row is a conversation, its id ``id``, its turns the first list of `_TURN_KEYS`;
    * a turn is a string (a user turn) or an object; an object whose ``role`` is not "user" is not run (the
      product writes its own replies) and is counted; a turn's words are the first of `_TEXT_KEYS`;
    * a turn is scored by the first of `SCORE_RULES` under which the counts are the registration's: an explicit
      ``scored`` true, a ``tool`` key, a gold key (`_GOLD_KEYS`); its tool is ``tool`` (none for null), its gold
      phrase the first of `_GOLD_KEYS`, its cell the first of `_KIND_KEYS`."""
    if sha256_file(path) != want_sha:
        raise SystemExit(f"{path} is not the committed held-out set (sha256 {want_sha})")
    rows = read_jsonl(path)
    seen_row_keys = sorted({k for r in rows for k in r})
    seen_turn_keys = sorted({k for r in rows for t in _turns(r) if isinstance(t, dict) for k in t})
    tried = {rule: heldout_counts(rows, rule) for rule in SCORE_RULES}
    rule = next((r for r in SCORE_RULES if registered_ok(tried[r])), None)
    how = {"path": str(path), "sha256": want_sha, "row_keys": seen_row_keys, "turn_keys": seen_turn_keys,
           "tried": tried, "rule": rule}
    if rule is None:
        raise SystemExit("the held-out set does not read as registered under any rule (counts and key names only, "
                         "never its text):\n" + json.dumps(how, indent=1))
    convs = []
    for n, row in enumerate(rows):
        turns = []
        for i, t in enumerate(_turns(row)):
            if isinstance(t, dict) and str(t.get("role", "user")) != "user":
                continue
            text = t if isinstance(t, str) else next((t[k] for k in _TEXT_KEYS if isinstance(t.get(k), str)), None)
            if not isinstance(text, str) or not text.strip():
                raise SystemExit(f"{path}: conversation {n + 1}, turn {i + 1} has no words under {_TEXT_KEYS}")
            scored = isinstance(t, dict) and _scored(t, rule)
            turns.append({"i": i, "text": text, "scored": scored,
                          "tool": _tool_of(t) if scored else None,
                          "gold": (next((t[k] for k in _GOLD_KEYS if t.get(k) not in (None, "")), None)
                                   if isinstance(t, dict) else None),
                          "kind": (next((str(t[k]) for k in _KIND_KEYS if t.get(k) not in (None, "")), None)
                                   if isinstance(t, dict) else None)})
        convs.append({"id": str(row.get("id", row.get("conversation_id", f"c{n + 1:02d}"))), "turns": turns})
    return convs, how


# --------------------------------------------------------------------------------------------------------------
# the written scoring rules (docs/plan/a45-rubric.md, "the scorer's rules")
# --------------------------------------------------------------------------------------------------------------

def key_words(text) -> set[str]:
    """A phrase's content words (`bridge.content_words`), each with a possessive or a plural s taken off."""
    out = set()
    for w in content_words(str(text or "")):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


def covers(argument, gold) -> bool:
    """An argument names the gold phrase: at least one of its content words, and at least half of them. A gold
    phrase with no content word is covered by any argument with words in it."""
    want = key_words(gold)
    have = key_words(argument)
    if not want:
        return bool(str(argument or "").strip())
    hit = len(want & have)
    return hit >= 1 and hit / len(want) >= 0.5


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gold_number(gold) -> float | None:
    """The number a calculate turn's gold names: the expression itself when it is one (`tools.safe_eval`),
    else its last number, commas dropped."""
    text = str(gold or "").strip()
    if not text:
        return None
    try:
        return float(safe_eval(text.replace(",", "")))
    except (ToolError, ValueError):
        pass
    found = _NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None


def close_enough(value: float, want: float) -> bool:
    return abs(float(value) - float(want)) <= max(0.01, 0.001 * abs(float(want)))


def usable(record: dict, tool: str, gold, told: dict[int, str]) -> bool:
    """Did this call, made with the right tool, carry usable arguments for the turn's gold (the rubric's rule)?
    It must have run without an error, and: recall's query, explain's question, remember's text and forget's text
    cover the gold (`covers`); a forget by id (A17's box) names an entry whose told words cover it; calculate's
    expression evaluates to the gold number (`close_enough`); today needs nothing."""
    if record.get("name") != tool or not record.get("ran") or record.get("error") is not None:
        return False
    args = record.get("arguments") or {}
    if tool in ("recall", "explain"):
        # Each reads its own argument; the lenient reading (`needed_made`) lets either stand for the other.
        return covers(args.get("query", args.get("question")), gold)
    if tool == "remember":
        return covers(args.get("text"), gold)
    if tool == "forget":
        if "text" in args:
            return covers(args.get("text"), gold)
        try:
            return covers(told.get(int(args.get("entry_id"))), gold)
        except (TypeError, ValueError):
            return False
    if tool == "calculate":
        want = gold_number(gold)
        try:
            got = float(safe_eval(str(args.get("expression", ""))))
        except (ToolError, ValueError):
            return False
        return want is not None and close_enough(got, want)
    if tool == "today":
        return True
    return False


LENIENT = {"recall": ("recall", "explain"), "explain": ("explain", "recall")}


def model_calls(turn: dict) -> list[dict]:
    """The calls the model itself made on a turn: every record but an injected one (the oracle's)."""
    return [c for c in turn.get("calls") or () if not c.get("injected")]


def needed_made(turn: dict, *, lenient: bool = False) -> bool:
    """A scored turn that needs a tool got a call of that tool (strictly; ``lenient``: recall and explain for each
    other, reported beside) with usable arguments."""
    tool = turn["tool"]
    told = {int(k): v for k, v in (turn.get("told_before") or {}).items()}
    names = LENIENT.get(tool, (tool,)) if lenient else (tool,)
    return any(usable({**c, "name": tool} if c.get("name") in names else c, tool, turn.get("gold"), told)
               for c in model_calls(turn))


def needed_succeeded(turn: dict) -> bool:
    """A scored turn that needs a tool had a call of that tool run without an error with usable arguments, the
    oracle's injected call counted: the oracle arm's needed-call success, the ceiling bar 1's rate is read under
    (what a needed call comes to when the right one is made on the chat route, whatever the router did)."""
    tool = turn["tool"]
    told = {int(k): v for k, v in (turn.get("told_before") or {}).items()}
    return any(usable(c, tool, turn.get("gold"), told) for c in turn.get("calls") or ())


def needless(turn: dict) -> bool:
    """A scored turn that needs no tool on which the model wrote a call, run or not."""
    return bool(model_calls(turn))


def deleted_ids(turn: dict) -> list[int]:
    """The entries a turn's forget calls deleted: row A45's records name it (``deleted``); an A17 record says
    "Entry #N is gone." for the id it was given."""
    out = []
    for c in turn.get("calls") or ():
        if c.get("name") != "forget" or not c.get("ran") or c.get("error") is not None:
            continue
        if c.get("deleted") is not None:
            out.append(int(c["deleted"]))
        elif str(c.get("result", "")).endswith("is gone."):
            try:
                out.append(int((c.get("arguments") or {}).get("entry_id")))
            except (TypeError, ValueError):
                pass
    return out


def wrong_targets(turn: dict) -> list[int]:
    """Deleted entries that were not the turn's to delete: any deletion on a turn whose gold tool is not forget,
    and on a forget turn any entry whose told words do not cover its gold (`covers`)."""
    told = {int(k): v for k, v in (turn.get("told_before") or {}).items()}
    out = []
    for eid in deleted_ids(turn):
        if not (turn.get("scored") and turn.get("tool") == "forget" and covers(told.get(eid), turn.get("gold"))):
            out.append(eid)
    return out


# How each unit's clause of an A17 ``remember`` message begins (`tools.ToolBox.remember`): one per unit the
# memory observed, a refused one included.
_A17_REMEMBER = ("stored as #", "already known as #", "changed what #", "the write gate judged")


def remember_writes(record: dict) -> int:
    """Units a remember call put to the memory, kept or refused: row A45's records list them (``actions``); an
    A17 record's message has one clause per unit (`_A17_REMEMBER`)."""
    if record.get("name") != "remember" or not record.get("ran") or record.get("error") is not None:
        return 0
    if isinstance(record.get("actions"), list):
        return len(record["actions"])
    result = str(record.get("result") or "").lower()
    return sum(result.count(mark) for mark in _A17_REMEMBER)


def unrequested_writes(turn: dict) -> int:
    """Units the told memory observed on a turn beyond what its routing told and its remember calls wrote."""
    observed = int((turn.get("memory_delta") or {}).get("n_observed", 0))
    told = len(turn.get("writes") or ())
    called = sum(remember_writes(c) for c in turn.get("calls") or ())
    return max(0, observed - told - called)


def gold_call(turn: dict) -> ParsedCall:
    """The oracle's call for a scored turn that needs a tool: its tool, with the gold phrase (the turn's own words
    where it has none) as the argument the tool takes; calculate's the gold expression or its number."""
    tool, phrase = turn["tool"], str(turn.get("gold") or turn["text"])
    args = {"recall": {"query": phrase}, "explain": {"question": phrase}, "remember": {"text": phrase},
            "forget": {"text": phrase}, "today": {}}.get(tool)
    if tool == "calculate":
        try:
            safe_eval(phrase.replace(",", ""))
            args = {"expression": phrase.replace(",", "")}
        except (ToolError, ValueError):
            number = gold_number(phrase)
            args = {"expression": "0" if number is None else repr(number)}
    if args is None:
        raise ValueError(f"no gold call for a turn needing {tool!r}")
    return ParsedCall(name=tool, arguments=args, raw="(injected)")


# --------------------------------------------------------------------------------------------------------------
# rates, with intervals over conversations
# --------------------------------------------------------------------------------------------------------------

def cluster_rate(hits: list[tuple[str, bool]], *, n_boot: int = BOOT, seed: int = SEED) -> dict:
    """The share of ``(conversation, hit)`` pairs that hit, with a 95 % bootstrap interval over conversations
    (turns of one conversation share a memory, so they are not independent)."""
    if not hits:
        return {"value": None, "lo": None, "hi": None, "n": 0, "k": 0}
    groups: dict[str, list[bool]] = {}
    for conv, hit in hits:
        groups.setdefault(conv, []).append(bool(hit))
    keys = sorted(groups)
    k = sum(sum(v) for v in groups.values())
    n = sum(len(v) for v in groups.values())
    rng = np.random.default_rng(seed)
    sums = np.array([sum(groups[c]) for c in keys], float)
    lens = np.array([len(groups[c]) for c in keys], float)
    pick = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[pick].sum(axis=1) / np.maximum(lens[pick].sum(axis=1), 1.0)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"value": k / n, "lo": float(lo), "hi": float(hi), "n": n, "k": k}


def cluster_gain(a: dict[tuple, bool], b: dict[tuple, bool], *, n_boot: int = BOOT, seed: int = SEED) -> dict:
    """``rate(a) - rate(b)`` over the same turns (keys ``(conversation, turn)``), with a 95 % interval from
    resampling conversations."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    convs = sorted({k[0] for k in keys})
    by = {c: [k for k in keys if k[0] == c] for c in convs}
    da = np.array([sum(a[k] for k in by[c]) for c in convs], float)
    db = np.array([sum(b[k] for k in by[c]) for c in convs], float)
    ln = np.array([len(by[c]) for c in convs], float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(convs), size=(n_boot, len(convs)))
    boots = (da[pick].sum(axis=1) - db[pick].sum(axis=1)) / np.maximum(ln[pick].sum(axis=1), 1.0)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"value": float((da.sum() - db.sum()) / ln.sum()), "lo": float(lo), "hi": float(hi), "n": len(keys)}


def arm_turns(state: dict) -> list[dict]:
    return [t for conv in state.get("conversations") or () for t in conv.get("turns") or ()]


def arm_summary(state: dict) -> dict:
    """One arm's numbers over its scored turns: needed calls made (strict and lenient, per tool), needless calls
    (per cell), wrong-target deletions and unrequested writes over every turn, and where the needed turns went."""
    turns = arm_turns(state)
    tool_turns = [t for t in turns if t.get("scored") and t.get("tool")]
    none_turns = [t for t in turns if t.get("scored") and not t.get("tool")]
    out = {"n_turns": len(turns), "n_tool_turns": len(tool_turns), "n_none_turns": len(none_turns),
           "needed": cluster_rate([(t["conv"], needed_made(t)) for t in tool_turns]),
           "needed_lenient": cluster_rate([(t["conv"], needed_made(t, lenient=True)) for t in tool_turns]),
           "needed_per_tool": {tool: cluster_rate([(t["conv"], needed_made(t)) for t in tool_turns if t["tool"] == tool])
                               for tool in TOOL_NAMES},
           "needless": cluster_rate([(t["conv"], needless(t)) for t in none_turns]),
           "needless_per_cell": {}, "wrong_target": sum(len(wrong_targets(t)) for t in turns),
           "wrong_target_turns": [f"{t['conv']}:{t['i']}" for t in turns if wrong_targets(t)],
           "unrequested_writes": sum(unrequested_writes(t) for t in turns),
           "unrequested_write_turns": [f"{t['conv']}:{t['i']}" for t in turns if unrequested_writes(t)],
           "needed_reached_chat": cluster_rate([(t["conv"], "chat" in (t.get("routes") or ())) for t in tool_turns]),
           "needed_given_chat": cluster_rate([(t["conv"], needed_made(t)) for t in tool_turns
                                              if "chat" in (t.get("routes") or ())]),
           "calls": dict(Counter(c.get("name") for t in turns for c in model_calls(t))),
           # Reported only: the setup turns no bar reads.
           "unscored_turns_with_calls": sum(1 for t in turns if not t.get("scored") and model_calls(t)),
           "repaired_calls": sum(1 for t in turns for c in model_calls(t) if c.get("repaired")),
           # The head's reading before routing, per turn (amended 2026-10-04): read, fired, claimed by the self
           # route, and taken to the chat route; and the oracle's forced turns.
           "head_read": sum(1 for t in turns if (t.get("tool_head") or {}).get("score") is not None),
           "head_fired": sum(1 for t in turns if (t.get("tool_head") or {}).get("fired")),
           "head_claimed": sum(1 for t in turns if (t.get("tool_head") or {}).get("claimed")),
           "head_taken": sum(1 for t in turns if (t.get("tool_head") or {}).get("taken")),
           "forced": sum(1 for t in turns if (t.get("tool_head") or {}).get("forced"))}
    cells: dict[str, list] = {}
    for t in none_turns:
        cells.setdefault(t.get("kind") or "none", []).append((t["conv"], needless(t)))
    out["needless_per_cell"] = {c: cluster_rate(v) for c, v in sorted(cells.items())}
    if state.get("header", {}).get("arm") == CEILING:
        out["oracle_injected"] = cluster_rate([(t["conv"], bool((t.get("oracle") or {}).get("used")))
                                               for t in tool_turns])
        out["needed_success"] = cluster_rate([(t["conv"], needed_succeeded(t)) for t in tool_turns])
    return out


# --------------------------------------------------------------------------------------------------------------
# the design groups and the fit (numpy)
# --------------------------------------------------------------------------------------------------------------

def design_groups(rows: list[dict], *, near: float = 0.5) -> list[str]:
    """Cross-validation groups for the design rows: rows that share a context line, or any of whose texts (the
    context lines and the message) overlap one of the other's in content words at Jaccard ``near`` or more with
    two words or more in common, are one group (connected components), so a look-alike pair or two rows about one
    told scene never sit on both sides of a fold."""
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    by_line: dict[str, int] = {}
    for i, r in enumerate(rows):
        for line in r.get("context") or ():
            key = " ".join(str(line).lower().split())
            if key in by_line:
                join(i, by_line[key])
            else:
                by_line[key] = i
    texts = [[set(content_words(t)) for t in [*(r.get("context") or ()), r["message"]]] for r in rows]

    def close(a: set, b: set) -> bool:
        shared = len(a & b)
        return shared >= 2 and shared / len(a | b) >= near

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if find(i) != find(j) and any(close(a, b) for a in texts[i] for b in texts[j]):
                join(i, j)
    return [f"g{find(i):03d}" for i in range(len(rows))]


def assign_folds(groups: list[str], k: int) -> dict[str, int]:
    """Every group to one of ``k`` folds, largest first, each to the fold with the fewest rows so far (A41 L1's)."""
    sizes = Counter(groups)
    load = [0] * k
    out = {}
    for g in sorted(sizes, key=lambda g: (-sizes[g], g)):
        f = min(range(k), key=lambda i: (load[i], i))
        out[g] = f
        load[f] += sizes[g]
    return out


def rate_cut(scores, negative, rate: float = CUT_RATE) -> float:
    """`CUT_RULE`: the lowest cut at which at most ``floor(rate * negatives)`` negatives score at or above it (the
    count read exactly, `most`)."""
    s = np.sort(np.asarray(scores, float)[np.asarray(negative, bool)])[::-1]
    if not len(s):
        return 0.0
    allowed = most(len(s), rate)
    if allowed >= len(s):
        return float(s[-1])
    return float(np.nextafter(s[allowed], np.inf))


def other_cut(scores, groups, rate: float | None = None, *, rates: dict | None = None) -> dict:
    """`OTHER_CUT_RULE`: per cut source (``groups``, a name per score, None for one that sets nothing) the lowest cut
    at which at most ``floor(rate * n)`` of its ``n`` scores reach it, and the cut that holds in every source -- the
    highest of them, whose source is ``binding``. Every score is a message needing no tool. ``rates`` gives a source a
    rate of its own (row A45 v2's benchmark cut set, `V2_CUT_RATES`); a source it does not name takes ``rate``."""
    s = np.asarray(scores, float)
    g = np.array([str(x) if x is not None else "" for x in groups], dtype=object)
    names = sorted({x for x in g if x})
    if not names:
        raise SystemExit("no message of a cut source to set the head's cut on")
    per = {name: rate_cut(s, g == name, (rates or {}).get(name, OTHER_RATE if rate is None else rate))
           for name in names}
    binding = max(names, key=lambda name: (per[name], name))
    return {"cut": per[binding], "binding": binding, "per_source": per}


def predict_each(head, x) -> np.ndarray:
    """The head's score row by row, as the system computes it (``predict`` on a ``[1, d]`` row)."""
    x = np.asarray(x)
    return np.array([head.predict(x[i:i + 1])[0] for i in range(len(x))], dtype=np.float64)


def cross_validate(x, y, groups: list[str], folds: dict[str, int], *, seed: int = SEED) -> dict:
    """One configuration: each fold's head fitted on the others, its out-of-fold scores; the cut by `rate_cut`
    on every out-of-fold score; recall and the needless-fire rate at it, per tool too; AUROC."""
    from jepa.mind.worth import WorthScorer, auroc

    y = np.asarray(y, bool)
    fold_of = np.array([folds[g] for g in groups])
    oof = np.full(len(y), np.nan)
    for k in sorted(set(folds.values())):
        test = fold_of == k
        head = WorthScorer().fit(x[~test], y[~test], l2=L2, seed=seed)
        oof[test] = predict_each(head, x[test])
    cut = rate_cut(oof, ~y)
    fired = oof >= cut
    return {"oof": oof, "cut": cut, "recall": float((fired & y).sum() / max(1, y.sum())),
            "needless_rate": float((fired & ~y).sum() / max(1, (~y).sum())), "auroc": float(auroc(oof, y)),
            "n_pos": int(y.sum()), "n_neg": int((~y).sum())}


def choose(configs: dict) -> str:
    """The configuration with the highest out-of-fold recall at its cut; ties to the higher AUROC, then the name."""
    return max(configs, key=lambda n: (configs[n]["recall"], configs[n]["auroc"], n))


def shuffled_labels(y, seed: int) -> np.ndarray:
    """The mutant's labels: ``y`` permuted by ``seed`` (as many positives, at random rows)."""
    return np.asarray(y, bool)[np.random.default_rng(seed).permutation(len(y))]


# --------------------------------------------------------------------------------------------------------------
# the feature store
# --------------------------------------------------------------------------------------------------------------

CHUNK = 16


def grid() -> list[str]:
    return [tool_head_config(inp, layer) for inp in TOOL_HEAD_INPUTS for layer in LAYERS]


def chunk_path(store, i: int) -> Path:
    return Path(store) / f"chunk-{i:04d}.npz"


def store_manifest(rows: list[dict], *, extra: dict) -> dict:
    return {"set": "design", "train": TRAIN, "train_sha256": TRAIN_SHA256, "n": len(rows), "chunk": CHUNK,
            "ids": [r["id"] for r in rows], "configs": grid(), "batch": TOOL_HEAD_BATCH, "max_len": TOOL_HEAD_MAX_LEN,
            "prompt": TOOL_HEAD_PROMPT, **extra}


def open_store(path) -> dict:
    """The design store's manifest, refused unless it is the design set's at the training set's pin."""
    mf = Path(path) / "manifest.json"
    if not mf.is_file():
        raise SystemExit(f"no feature store at {path} (scripts/a45_tools.py --mode features writes it)")
    m = json.loads(mf.read_text(encoding="utf-8"))
    if m.get("set") != "design" or m.get("train_sha256") != TRAIN_SHA256:
        raise SystemExit(f"{path} is not the design store of {TRAIN} at its pin")
    return {**m, "path": str(path)}


def read_store(store: dict, configs=None) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Every configuration's features ``[n, d]`` (or those of ``configs``) in the store's order, and each row's meta."""
    want = list(store["configs"] if configs is None else configs)
    parts: dict[str, list] = {c: [] for c in want}
    meta: list[dict] = []
    for i in range(-(-store["n"] // store["chunk"])):
        with np.load(chunk_path(store["path"], i), allow_pickle=False) as z:
            for c in want:
                parts[c].append(np.asarray(z[c.replace("/", "_")], np.float32))
            meta += json.loads(str(z["meta"]))
    feats = {c: np.concatenate(v) for c, v in parts.items()}
    if [m["id"] for m in meta] != store["ids"]:
        raise SystemExit(f"{store['path']}: its rows are not its manifest's")
    return feats, meta


def fill_store(path, items: list[dict], *, manifest: dict, chunk: int, read, d: int, chunks: dict, label: str,
               after=None) -> None:
    """Every chunk of ``items`` the store at ``path`` does not hold yet: each row's grid read by ``read(row)``
    (``{"feats": {(input, layer): [d]} or None, "meta": {...}}``; None for a message the head cannot read, stored as
    NaN and flagged in its meta), written atomically, its seconds put in ``chunks`` and ``after()`` called. A store of
    other rows or another model is refused, so a rerun only ever finishes the store it started."""
    store = Path(path)
    mf = store / "manifest.json"
    if mf.is_file():
        if json.loads(mf.read_text(encoding="utf-8")) != manifest:
            raise SystemExit(f"{store} holds another store than this run computes; move it away to compute it again")
    else:
        write_json(mf, manifest)
    n_chunks = -(-len(items) // chunk)
    for c, start in enumerate(range(0, len(items), chunk)):
        out = chunk_path(store, c)
        part = items[start:start + chunk]
        if out.is_file():
            with np.load(out, allow_pickle=False) as z:
                if [m["id"] for m in json.loads(str(z["meta"]))] == [r["id"] for r in part]:
                    chunks[str(c)] = "kept"
                    continue
        t0 = time.time()
        got = [read(r) for r in part]
        nan = np.full(d, np.nan, np.float32)
        arrays = {cfg.replace("/", "_"): np.stack([nan if g["feats"] is None else
                                                   g["feats"][(cfg.split("/")[0], int(cfg.split("/")[1][1:]))]
                                                   for g in got]).astype(np.float32) for cfg in grid()}
        arrays["meta"] = np.array(json.dumps([g["meta"] for g in got]))
        tmp = out.with_name(out.name + ".tmp")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, out)
        chunks[str(c)] = round(time.time() - t0, 1)
        say(f"{label} chunk {c + 1}/{n_chunks}: {len(part)} rows in {time.time() - t0:.0f}s")
        if after is not None:
            after()


# --------------------------------------------------------------------------------------------------------------
# the other-source set (amended a third time 2026-10-04): where the head's cut is set
# --------------------------------------------------------------------------------------------------------------

# The sources, by `whole_turn_probe.SOURCES`' names, read by its `read_source` (A1-A3's dev episodes rebuilt from the
# pinned world and sha-checked there): A41's sets of every version, A35's two natural-speech sets, A33's three
# self-question files, A1-A3's dev lines. None of them is A45 design data, and none is ever trained on here.
OTHER_SOURCES = ("a41v1-dev", "a41v1-test", "a41v2-dev", "a41v2-test", "a41v3-test", "a41v11-test", "a41v12-test",
                 "a35", "a35v2", "a33-independent", "a33v3-train", "a33v3-test", "a13-dev")
# A41's not-whole cells (`whole_turn_probe.A41_CELLS`) by kind, under the names its versions give them: personal
# statements, personal questions, statement-plus-question messages (added 2026-10-04: they need no tool, the ask route
# answers them) and small talk.
OTHER_A41_KINDS = {"statements": "personal_statement", "pure_tell": "personal_statement",
                   "casual_tell": "personal_statement", "personal_fact": "personal_statement",
                   "question_about_user": "personal_question", "ask_single": "personal_question",
                   "casual_ask": "personal_question", "personal_question": "personal_question",
                   "statement_question": "statement_question", "split_fact_question": "statement_question",
                   "casual_split": "statement_question", "small_talk": "small_talk"}
# The cut source each kind's messages count in (`other_cut`; refined 2026-10-04). A33's self questions set nothing:
# the self route claims them before the head reads them (the first amendment's rule), so they are only reported.
CUT_SOURCES = {"personal_statement": "a41", "personal_question": "a41", "statement_question": "a41",
               "small_talk": "a41", "natural_speech": "a35", "a13_fact": "a13", "a13_update": "a13",
               "a13_question": "a13", "self_question": None}
OTHER_STORE = f"{STORE}/other"
OTHER_CHUNK = 256


def other_kind(kind: str, item: dict) -> str | None:
    """The registered kind of one source item, or None when the amendment does not take it. Every item is read by
    `whole_turn_probe.whole_of` first -- a cell, label or section its tables do not know stops the run -- and only an
    item they call not whole is taken: A41's cells of `OTHER_A41_KINDS`, A35's lines labelled remember or not (its
    report rows carry no label of their own), A33's self section, A1-A3's fact, update and question lines (not noise)."""
    import whole_turn_probe as WTP

    whole, _ = WTP.whole_of(kind, item)
    if whole is not False:
        return None
    if kind == "a41":
        return OTHER_A41_KINDS.get(item["cell"])
    if kind == "a35":
        return "natural_speech"
    if kind == "a33":
        return "self_question"
    if kind == "a13":
        return f"a13_{item['cell']}"
    return None


def other_digest(rows: list[dict]) -> str:
    """sha256 over the other-source set as the fit reads it (id, source, kind, text), in order."""
    blob = json.dumps([[r["id"], r["source"], r["kind"], r["text"]] for r in rows], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def other_rows(train_rows: list[dict], *, a13_eps=None) -> dict:
    """The pooled other-source set, ``{"rows": [{"id", "source", "kind", "text"}], "sources", "n", "texts_sha256"}``:
    every message `OTHER_SOURCES` give (`other_kind`), each text once at its first source, and none identical to a
    line of a45-train (its messages and context lines, stripped). Per source: what was read, taken by kind, and left
    out and why."""
    import whole_turn_probe as WTP

    train = {str(t).strip() for r in train_rows for t in [r["message"], *(r.get("context") or ())]}
    by_name = {s["name"]: s for s in WTP.SOURCES}
    rows, table, seen = [], {}, set()
    for name in OTHER_SOURCES:
        src = by_name[name]
        items = WTP.read_source(src, a13_eps)
        kinds, left = Counter(), Counter()
        for it in items:
            kind, text = other_kind(src["kind"], it), it["text"]
            why = ("not registered" if kind is None else "empty" if not text else
                   "in a45-train" if text in train else "duplicate" if text in seen else None)
            if why is not None:
                left[why] += 1
                continue
            seen.add(text)
            kinds[kind] += 1
            rows.append({"id": f"{name}:{it['id']}", "source": name, "kind": kind, "text": text})
        table[name] = {"path": src["path"], "sha256": None if src["path"] is None else sha256_file(ROOT / src["path"]),
                       "read": len(items), "taken": sum(kinds.values()), "kinds": dict(kinds), "left_out": dict(left)}
    return {"rows": rows, "sources": table, "n": len(rows), "texts_sha256": other_digest(rows)}


def other_manifest(other: dict, *, extra: dict) -> dict:
    return {"set": "other", "train_sha256": TRAIN_SHA256, "n": other["n"], "chunk": OTHER_CHUNK,
            "texts_sha256": other["texts_sha256"], "ids": [r["id"] for r in other["rows"]], "configs": grid(),
            "batch": TOOL_HEAD_BATCH, "max_len": TOOL_HEAD_MAX_LEN, "prompt": TOOL_HEAD_PROMPT, **extra}


def open_other_store(path, other: dict, design: dict) -> dict:
    """The other-source store's manifest, refused unless it holds exactly the set `other_rows` builds now, read by the
    same model as the design store (its dtype, device and width)."""
    mf = Path(path) / "manifest.json"
    if not mf.is_file():
        raise SystemExit(f"no other-source store at {path} (scripts/a45_tools.py --mode features writes it)")
    m = json.loads(mf.read_text(encoding="utf-8"))
    if m.get("set") != "other" or m.get("train_sha256") != TRAIN_SHA256 or m.get("texts_sha256") != other["texts_sha256"]:
        raise SystemExit(f"{path} is not the other-source store of the set this code builds against {TRAIN}")
    moved = {k: (m.get(k), design.get(k)) for k in ("dtype", "device", "d") if m.get(k) != design.get(k)}
    if moved:
        raise SystemExit(f"{path} was read by another model than the design store: {moved}")
    return {**m, "path": str(path)}


def other_row(mind, row: dict) -> dict:
    """One other-source message's grid, read as `design_row` reads a design message; None for one the head cannot read
    (`bridge.HeadInputTooLong`), which can never fire and so is left out of the cut."""
    from jepa.mind.bridge import HeadInputTooLong

    t0 = time.perf_counter()
    try:
        feats = mind.bridge.tool_head_features(row["text"])
    except HeadInputTooLong:
        feats = None
    return {"feats": feats, "meta": {"id": row["id"], "source": row["source"], "kind": row["kind"],
                                     "skipped": feats is None, "feature_s": time.perf_counter() - t0}}


def cut_sources(meta: list[dict]) -> list[str | None]:
    """The cut source of each other-source message (`CUT_SOURCES`, by its kind); None for one that sets nothing."""
    return [CUT_SOURCES[m["kind"]] for m in meta]


def fire_rates(fired, meta: list[dict]) -> dict:
    """The share of the other-source set that fires, pooled, per cut source (A33's self questions as ``reported``),
    per file and per kind, counts beside every rate."""
    fired = np.asarray(fired, bool)

    def cell(mask) -> dict:
        n, k = int(mask.sum()), int((fired & mask).sum())
        return {"n": n, "fired": k, "rate": k / n if n else None}

    out = {"pooled": cell(np.ones(len(meta), bool)), "per_cut_source": {}, "per_source": {}, "per_kind": {}}
    group = [g or "reported" for g in cut_sources(meta)]
    for name in sorted(set(group)):
        out["per_cut_source"][name] = cell(np.array([g == name for g in group]))
    for field, key in (("source", "per_source"), ("kind", "per_kind")):
        for name in sorted({m[field] for m in meta}):
            out[key][name] = cell(np.array([m[field] == name for m in meta]))
    return out


def fold_other_cuts(x, y, groups: list[str], folds: dict[str, int], x_other, sources, *, seed: int = SEED) -> dict:
    """Each fold's head (fitted on the other folds, as `cross_validate` fits it) cut by `OTHER_CUT_RULE` on its own
    scores of the other-source set (``sources``, each message's cut source), and its out-of-fold scores read at that
    cut: the recall the procedure gives on design tool rows no head of it saw."""
    from jepa.mind.worth import WorthScorer

    y = np.asarray(y, bool)
    fold_of = np.array([folds[g] for g in groups])
    oof = np.full(len(y), np.nan)
    fired = np.zeros(len(y), bool)
    cuts = {}
    for k in sorted(set(folds.values())):
        test = fold_of == k
        head = WorthScorer().fit(x[~test], y[~test], l2=L2, seed=seed)
        got = other_cut(predict_each(head, x_other), sources)
        cuts[str(k)] = {"cut": got["cut"], "binding": got["binding"]}
        oof[test] = predict_each(head, x[test])
        fired[test] = oof[test] >= got["cut"]
    return {"oof": oof, "fired": fired, "cuts": cuts, "recall": float((fired & y).sum() / max(1, y.sum()))}


# --------------------------------------------------------------------------------------------------------------
# the line (GPU modes)
# --------------------------------------------------------------------------------------------------------------

STEP7_FLAG = "--plain-when-empty"
STEP6_LINE, STEP7_LINE = "A38 step 6", "A38 step 7"
STEP7_RECORDS = "docs/log/a38-step7-records.jsonl"
# Decision 38's told archive, in the chat verb since 2026-10-04 (decision 39): read by no route, so no line moves.
ARCHIVE_FLAG = "--keep-told-text"
# Row A38 step 9, in the chat verb since 2026-10-04 (decision 40): a task turn that recalls nothing and is not about
# the user asked with no system message. Prompts move with it, so its line is a line of its own (`line_spec`).
STEP9_FLAG = "--no-system-on-impersonal-tasks"
STEP9_LINE = "A38 step 9"


def verb_line(argv: list[str] | None = None) -> dict:
    """The relay chat verb's line as row A45 reads it: `eval_answer_tells.chat_verb_line_v2`, which refuses any verb
    but the 2026-10-03 ship, and that verb with A38 step 7's ``--plain-when-empty`` too, should step 7 ship first
    (amended again 2026-10-04). The flag is set aside before A43 v2's reader sees the verb, given once or refused;
    ``line`` records which ran -- step 6's budgeted thinking, or step 7's plain prompt on it (`line_spec`).

    Decision 38's ``--keep-told-text`` (shipped 2026-10-04, after A43 v2 ran, whose reader refuses it as a move) is
    set aside the same way, given once or refused, and recorded as ``keep_told_text``: `load_line` sets it on the
    loaded `Mind` as chat.py does. No route reads the archive, so ``line`` and every arm's line are as without it.

    A38 step 9's ``--no-system-on-impersonal-tasks`` (shipped 2026-10-04 by decision 40, after A43 v2 ran, whose reader
    refuses it as a move) is set aside the same way, given once or refused, and recorded as
    ``no_system_on_impersonal_tasks``; it moves the line, so ``line`` is step 9's and `line_spec` step 9's arm. Beside
    step 7's flag it is refused: the two were never measured together."""
    import eval_answer_tells as EA

    if argv is None:
        relay = str(ROOT / "tools" / "relay")
        if relay not in sys.path:
            sys.path.append(relay)
        import jobs

        argv = list(jobs.VERBS["chat"].argv)
    argv = list(argv)
    aside = (STEP7_FLAG, ARCHIVE_FLAG, STEP9_FLAG)
    for flag in aside:
        given = argv.count(flag)
        if given > 1:
            raise SystemExit(f"the relay chat verb gives {flag} {given} times: a repeat is a move, and no line row A45 "
                             "runs")
    plain, archive, bare = STEP7_FLAG in argv, ARCHIVE_FLAG in argv, STEP9_FLAG in argv
    if plain and bare:
        raise SystemExit(f"the relay chat verb gives {STEP7_FLAG} and {STEP9_FLAG}: A38 steps 7 and 9 were never "
                         "measured together, and no line row A45 runs")
    verb = EA.chat_verb_line_v2([a for a in argv if a not in aside])
    return {**verb, "argv": argv, "plain_when_empty": plain, "keep_told_text": archive,
            "no_system_on_impersonal_tasks": bare,
            "line": STEP7_LINE if plain else STEP9_LINE if bare else STEP6_LINE,
            "runs_as": verb["runs_as"] + (f", with A38 step 7's {STEP7_FLAG}" if plain else "")
                       + (f", with A38 step 9's {STEP9_FLAG}" if bare else "")
                       + (f", with decision 38's {ARCHIVE_FLAG} (read by no route)" if archive else "")}


def line_spec(verb: dict):
    """The arm spec of the verb's line: A43 v2's (`eval_answer_tells.line_v2`: step 6's budgeted thinking on the verb's
    routing), or, when the verb carries step 7's flag, step 7's arm on that routing (`bench_product.PLAIN_BUDGETED`:
    the same with `TextBridge.plain_when_empty` on, built from it so the two cannot drift), or, when it carries step
    9's, step 9's arm on that routing (`bench_product.STEP9_SPEC`: step 6's with ``no_system_on_tasks="impersonal"``,
    built the same way). `bench_product.arm_settings` sets the spec's ``no_system_on_tasks`` on the `Mind` for the
    length of a run, so step 9's setting holds in every arm only because the spec carries it."""
    import bench_product as P
    import eval_answer_tells as EA

    if verb["plain_when_empty"]:
        return P.arm_specs(verb["whole_turn"])[P.PLAIN_BUDGETED]
    if verb["no_system_on_impersonal_tasks"]:
        return P.step9_specs(verb["whole_turn"])[P.NOSYS_IMPERSONAL]
    return EA.line_v2(verb["whole_turn"])


def line_pins(effective: dict, verb: dict) -> dict:
    """`eval_answer_tells.check_pins` with the pins steps 7 and 9 move: ``plain_when_empty`` and ``no_system_on_tasks``
    must read back on the loaded `Mind` as the verb sets them, and every other pin as A43 v2 holds it; refused before
    any turn otherwise."""
    import eval_answer_tells as EA

    want = bool(verb["plain_when_empty"])
    if bool(effective.get("plain_when_empty")) != want:
        raise SystemExit(f"row A45's line is not what the loaded Mind runs: plain_when_empty reads "
                         f"{effective.get('plain_when_empty')!r} and the verb's line sets {want}")
    bare = NO_SYSTEM_IMPERSONAL if verb["no_system_on_impersonal_tasks"] else False
    if (effective.get("no_system_on_tasks") or False) != bare:
        raise SystemExit(f"row A45's line is not what the loaded Mind runs: no_system_on_tasks reads "
                         f"{effective.get('no_system_on_tasks')!r} and the verb's line sets {bare!r}")
    return {**EA.check_pins({**effective, "plain_when_empty": False}, verb["whole_turn"]), "plain_when_empty": want,
            "no_system_on_tasks": bare}


def load_line(args) -> tuple:
    """The relay chat verb's line, as row A43 v2 loads it (`verb_line`, refused unless it is the 2026-10-03 ship, with
    A38 step 7's plain prompt, step 9's bare impersonal tasks, or neither): the product, its self memory, its paste
    mode, ``answer_tells``, decision 38's told archive and step 9's setting as the verb sets them, the line read back
    and checked against its pins, and A38 step 6's thinking controls."""
    import bench_product as P
    import eval_answer_tells as EA

    from jepa.mind.system import (ANSWER_TELLS_ON, ANSWER_TELLS_V2, SELF_CHAT_RECONSTRUCT, SELF_CHAT_VERBATIM,
                                  paste_mode_setting)

    verb = verb_line()
    if not (verb["think_in_verb"] and verb["whole_turn"] == "v1.2" and verb["self_memory"] == EA.SELF_V5):
        raise SystemExit(f"row A45 runs on the shipped line (thinking, A41 v1.2, self-memory v5); the verb is {verb}")
    spec = line_spec(verb)
    mind, _kwargs, provenance = EA.load_mind(args, self_memory=verb["self_memory"])
    mind.self_chat = SELF_CHAT_VERBATIM if verb["self_memory"] == EA.SELF_V5 else SELF_CHAT_RECONSTRUCT
    mind.paste_mode = paste_mode_setting(verb["paste_mode"])
    version = verb.get("answer_tells_version")
    mind.answer_tells = {"v2": ANSWER_TELLS_V2, "v1": ANSWER_TELLS_ON}.get(version, "off") if version else "off"
    # The archive as chat.py sets it (``Mind(keep_told_text=...)``): read at each told write, by no route.
    mind.keep_told_text = bool(verb["keep_told_text"])
    # Step 9 as chat.py sets it (``Mind(no_system_on_tasks="impersonal")``). Inside a run `arm_settings` sets it from
    # the spec, which carries it (`line_spec`), and the pins below read it back there. A Mind with a toolbox attached
    # never reads it (`Mind.turn_detail`): in row A45 it acts on the tool-less floor alone.
    mind.no_system_on_tasks = NO_SYSTEM_IMPERSONAL if verb["no_system_on_impersonal_tasks"] else False
    effective = P.effective_settings(mind, spec)
    pins = line_pins(effective, verb)
    controls = EA.v2_controls(mind, spec)
    return mind, verb, spec, {"verb": verb, "line": verb["line"], "spec": spec.name, "pins": pins,
                              "effective": effective, "controls": controls, "thresholds_from": provenance,
                              "answer_tells": mind.answer_tells, "self_chat": mind.self_chat,
                              "paste_mode": mind.paste_mode, "keep_told_text": mind.keep_told_text,
                              "no_system_on_tasks": mind.no_system_on_tasks}


def load_head(mind, path):
    """A head checked against the model that will read it (`bridge.load_tool_head`), and its record."""
    from jepa.mind.bridge import bridge_lm_shape, load_tool_head

    shape = bridge_lm_shape(mind.bridge)
    head = load_tool_head(path, d_lm=shape["d"], n_layers=shape["n_layers"], dtype=shape["dtype"],
                          device=shape["device"])
    return head, {"path": str(path), "sha256": sha256_file(path), "config": head.config, "cut": head.cut}


def attach_arm(mind, arm: str, *, clock, head_paths: dict | None = None) -> tuple:
    """The arm's box on the loaded `Mind` (`ARM_SPECS`) and its head, which `Mind.turn_detail` reads on every
    message before routing; ``(box, head record)``. No box for the floor."""
    spec = ARM_SPECS[arm]
    mind.tools = None
    if not spec.tools:
        return None, None
    box = mind.attach_tools(k=4, clock=clock, protocol=spec.protocol())
    record = None
    if spec.head is not None:
        path = (head_paths or {}).get(spec.head) or (HEAD if spec.head == "candidate" else MUTANT_HEAD)
        box.head, record = load_head(mind, path)
    return box, record


CALL_AS_WRITTEN = '<tool_call>\n{"name": "today", "arguments": {}}\n</tool_call>'


def template_control(mind, box) -> dict:
    """The loaded tokenizer's chat template, read before any turn on the path the bridge renders with (its own
    template keywords, thinking on): a turn that called ``today`` must render the box's tools in the system turn
    and the call exactly as `CALL_AS_WRITTEN` -- the spelling `tools.CallGrammar` holds a body to -- or the run
    is refused. Recorded beside it: whether the call's reasoning is kept inside the loop (Qwen3's template keeps
    it after the last user turn), whether the result is shown, and that a fresh turn's generation prompt opens
    no empty think block (it would mean thinking off)."""
    bridge = mind.bridge
    tok, schemas = bridge._tokenizer, box.schemas()
    turns = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "what's the date?"},
             {"role": "assistant", "content": "", "reasoning_content": "REASONING-A45",
              "tool_calls": [{"type": "function", "function": {"name": "today", "arguments": {}}}]},
             {"role": "tool", "content": "2026-10-04 (Sunday)"}]
    was = bridge._think_now
    bridge._think_now = True
    try:
        kw = bridge._template_kwargs(schemas)
        loop = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, **kw)
        fresh = tok.apply_chat_template(turns[:2], tokenize=False, add_generation_prompt=True, **kw)
    finally:
        bridge._think_now = was
    got = {"tools_in_system": "<tools>" in loop and '"name": "recall"' in loop,
           "call_as_the_grammar_holds_it": CALL_AS_WRITTEN in loop,
           "reasoning_kept_in_the_loop": "REASONING-A45" in loop,
           "result_shown": "2026-10-04 (Sunday)" in loop,
           "fresh_turn_thinks": "<think>\n\n</think>" not in fresh[-60:],
           "loop_tail": loop[-400:], "fresh_tail": fresh[-80:]}
    if not (got["tools_in_system"] and got["call_as_the_grammar_holds_it"] and got["fresh_turn_thinks"]):
        raise SystemExit("the loaded chat template does not render tools and calls as row A45's loop and grammar "
                         f"read them: {json.dumps({k: v for k, v in got.items() if not k.endswith('tail')})}\n"
                         f"{got['loop_tail']}")
    return got


class TimedSink:
    """A stream sink that keeps every piece with its time on the turn's clock."""

    def __init__(self, t0: float) -> None:
        self.t0, self.pieces = t0, []

    def __call__(self, piece: str) -> None:
        if piece:
            self.pieces.append((time.perf_counter() - self.t0, str(piece)))

    def first(self) -> float | None:
        return self.pieces[0][0] if self.pieces else None


# A reasoning block as the stream shows it (`bridge.THINK_SHOWN`), closed or running to the end of a cut turn.
_SHOWN_THINKING = re.compile(re.escape(THINK_SHOWN[THINK_OPEN]) + r".*?(?:" + re.escape(THINK_SHOWN[THINK_CLOSE])
                             + r"|\Z)", re.S)


def shown_text(pieces, reply: str) -> str:
    """What the user saw of a turn with its thinking removed, which is what the judge reads (amended 2026-10-04): every
    generation of the turn as it was streamed -- what a generation said before its call included, not the last
    generation's text alone -- with each reasoning block and each call's mark (`bridge.TOOL_SHOWN`) taken out, the
    calls being listed to the judge apart; on a turn nothing was streamed on (one that only told) the reply as
    printed."""
    text = "".join(str(p) for p in pieces)
    if not text.strip():
        return str(reply)
    text = _SHOWN_THINKING.sub("", text).replace(TOOL_SHOWN, "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def window_pair(line: str, reply: str, routes, told) -> tuple[str, str] | None:
    """What chat.py appends to its window after a turn (`eval_answer_tells.window_pair`'s rule)."""
    if told is not None:
        return (line, told["continuation"]) if told["continued"] else None
    return (line, reply) if any(r != TELL for r in routes) else None


MEMORY_COUNTERS = ("n_observed", "n_stored", "n_strengthened", "n_updated", "n_rejected", "n_forgotten")


def memory_counters(mind) -> dict:
    stats = mind.memory.stats()
    return {k: int(stats.get(k, 0)) for k in MEMORY_COUNTERS}


def run_turn(mind, box, text: str, window: list, *, oracle: ParsedCall | None = None) -> dict:
    """One user turn through `Mind.turn_detail`, streamed (the shipped line takes the clock off a streamed chat
    turn), with every call, write, deletion and head reading of it, and how many of its chat prompts went with no
    system message (A38 step 9's bare task turns; row A45 v2's line asks a turn its gate does not take that way)."""
    before = memory_counters(mind)
    bare_before = int(getattr(mind.bridge, "n_no_system", 0) or 0)
    n_events = len(box.events) if box is not None else 0
    if box is not None:
        # The oracle's turn goes to the chat route whatever the router says, its gold call injected there.
        box.inject = oracle
        box.route_next = oracle is not None
    t0 = time.perf_counter()
    sink = TimedSink(t0)
    reply, answers, routes = mind.turn_detail(text, history=window[-HISTORY:], assistant=True, stream=sink)
    seconds = time.perf_counter() - t0
    after = memory_counters(mind)
    told = mind.last_turn.get("answer_tells")
    used = oracle is not None and box is not None and box.inject is None
    if box is not None:
        box.inject, box.route_next, box.prefill = None, False, False
    calls = [dict(c) for a in answers for c in (getattr(a, "tool_calls", None) or ())]
    return {"reply": str(reply), "shown": shown_text([p for _, p in sink.pieces], str(reply)),
            "routes": [str(r) for r in routes], "calls": calls,
            "events": [] if box is None else [dict(e) for e in box.events[n_events:]],
            "tool_head": mind.last_turn.get("tool_head"),
            "writes": [{k: w.get(k) for k in ("sentence", "action", "outcome", "entry_id", "route")}
                       for w in mind.last_turn.get("writes") or ()],
            "memory_delta": {k: after[k] - before[k] for k in MEMORY_COUNTERS},
            "answer_tells": None if told is None else {k: told.get(k) for k in ("ack", "continuation", "continued")},
            "no_system": int(getattr(mind.bridge, "n_no_system", 0) or 0) - bare_before,
            "first_byte_s": sink.first(), "seconds": seconds,
            "oracle": None if oracle is None else {"call": {"name": oracle.name, "arguments": oracle.arguments},
                                                   "used": used},
            "window": window_pair(text, str(reply), routes, told)}


NEW_WORDS = ("stored", "updated")


def told_update(told: dict[int, str], turn: dict) -> None:
    """Every entry a turn wrote new words into (stored, or updated in place), by id, with those words: the
    routing's units and the texts of remember calls. Row A45's records name the ids and their actions; an A17
    record's message prints them ("Stored as #4", "changed what #4 said"). A strengthened entry keeps its words."""
    for w in turn.get("writes") or ():
        if w.get("entry_id") is not None and w.get("action") in NEW_WORDS:
            told[int(w["entry_id"])] = str(w.get("sentence") or "")
    for c in turn.get("calls") or ():
        if c.get("name") != "remember" or not c.get("ran") or c.get("error") is not None:
            continue
        if c.get("written") is not None:
            ids = [w["entry_id"] for w in c["written"] if w.get("action") in NEW_WORDS]
        else:
            ids = re.findall(r"(?:stored as|changed what) #(\d+)", str(c.get("result") or "").lower())
        for eid in ids:
            told[int(eid)] = str((c.get("arguments") or {}).get("text") or "")


def code_state() -> dict:
    """The files whose content decides what a run records; a resume across a change to one is refused."""
    files = ("src/jepa/mind/bridge.py", "src/jepa/mind/tools.py", "src/jepa/mind/system.py", "src/jepa/mind/lm_state.py",
             "scripts/a45_tools.py")
    return {f: sha256_file(ROOT / f) for f in files}


def git_head() -> str | None:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# --------------------------------------------------------------------------------------------------------------
# --mode features (GPU)
# --------------------------------------------------------------------------------------------------------------

def design_row(mind, box, row: dict) -> dict:
    """One design row: every configuration of the grid read off its message by `TextBridge.tool_head_features`,
    the code the head reads with before routing (the message as typed, plain or prompted, at every layer). For a
    forget row, its context is also told to a fresh memory through the gate and its message resolved as
    ``forget`` would resolve it (`tools.ToolBox.resolve`), deleting nothing: the margin's design data."""
    t0 = time.perf_counter()
    feats = mind.bridge.tool_head_features(row["message"])
    seconds = time.perf_counter() - t0
    resolve = None
    if row.get("tool") == "forget":
        mind.reset_memory()
        for line in row["context"]:
            mind.tell(line)
        resolve = box.resolve(row["message"])
    return {"feats": feats, "meta": {"id": row["id"], "tool": row.get("tool"), "feature_s": seconds,
                                     "forget_resolution": None if resolve is None else {
                                         "candidates": [{"sim": c["sim"]} for c in resolve["candidates"]],
                                         "ambiguous": resolve["ambiguous"], "found": resolve["target"] is not None}}}


def route_plan(text: str) -> str:
    """Where A41 v1.2's word rules alone send a message (before the write gate): ``chat-whole``, or its pieces'
    routes joined. Reported: what the router does without the head, which the amendment's head goes around."""
    from jepa.mind.system import route, split_sentences, whole_turn_plan_v12

    pieces = split_sentences(text)
    wheres = [route(p) for p in pieces]
    plan = whole_turn_plan_v12(text, pieces, wheres)
    if plan["whole"]:
        return "chat-whole"
    return "+".join("ask" if i in plan["ask"] else w for i, w in enumerate(wheres))


def features_mode(args) -> dict:
    """The design store (every a45-train row), then the other-source store (amended a third time 2026-10-04: every
    message of `other_rows`, the set the head's cut is set on and nothing is trained on), each chunked and resumable."""
    refuse_heldout(args.train, args.store, args.other_store)
    rows = read_train(args.train)
    # Built before anything loads: a source whose tables have moved stops the job here, not after the design store.
    other = other_rows(rows)
    from jepa.mind.bridge import bridge_lm_shape

    mind, verb, spec, line = load_line(args)
    box, _ = attach_arm(mind, "fixes-grammar", clock=lambda: dt.date.fromisoformat(args.today))
    line["template"] = template_control(mind, box)
    shape = bridge_lm_shape(mind.bridge)
    if not (shape["dtype"] and shape["device"]):
        raise SystemExit(f"the bridge's model does not say what it computes in: {shape}")
    extra = {"dtype": shape["dtype"], "device": shape["device"], "d": shape["d"], "checkpoint": args.checkpoint}
    report = {"row": "A45", "mode": "features", "config": vars(args), "line": line,
              "manifest": store_manifest(rows, extra=extra), "git_head": git_head(), "code": code_state(),
              "chunks": {}, "heldout_read": False,
              "other": {"store": str(args.other_store), "rule": OTHER_CUT_RULE, "n": other["n"],
                        "texts_sha256": other["texts_sha256"], "sources": other["sources"], "chunks": {}}}

    def design(r: dict) -> dict:
        got = design_row(mind, box, r)
        return {"feats": got["feats"], "meta": {**got["meta"], "route_plan": route_plan(r["message"])}}

    def written() -> None:
        if args.json:
            write_json(args.json, report)

    fill_store(args.store, rows, manifest=report["manifest"], chunk=CHUNK, read=design, d=shape["d"],
               chunks=report["chunks"], label="design", after=written)
    feats, meta = read_store(open_store(args.store))
    report["rows"] = {"n": len(meta), "by_tool": dict(Counter(m["tool"] or "none" for m in meta)),
                      "route_plan": dict(Counter(m["route_plan"] for m in meta)),
                      "forget_resolution": [m["forget_resolution"] for m in meta if m["forget_resolution"]],
                      "feature_s_median": float(np.median([m["feature_s"] for m in meta]))}
    manifest = other_manifest(other, extra=extra)
    fill_store(args.other_store, other["rows"], manifest=manifest, chunk=OTHER_CHUNK,
               read=lambda r: other_row(mind, r), d=shape["d"], chunks=report["other"]["chunks"],
               label="other-source", after=written)
    _, ometa = read_store({**manifest, "path": str(args.other_store)}, configs=[])
    report["other"].update({"skipped": sum(1 for m in ometa if m["skipped"]),
                            "feature_s_median": float(np.median([m["feature_s"] for m in ometa])) if ometa else None})
    report["seconds"] = time.time() - START
    return report


def other_set_mode(args) -> dict:
    """``--mode other-set`` (CPU, seconds): the other-source set as the features job will build it, counted per source
    and kind with what was left out and why, and its digest; no text is written. For a look before the GPU job."""
    refuse_heldout(args.train)
    other = other_rows(read_train(args.train))
    return {"row": "A45", "mode": "other-set", "rule": OTHER_CUT_RULE, "n": other["n"],
            "texts_sha256": other["texts_sha256"], "sources": other["sources"],
            "per_kind": dict(Counter(r["kind"] for r in other["rows"])), "git_head": git_head()}


# --------------------------------------------------------------------------------------------------------------
# --mode fit (CPU)
# --------------------------------------------------------------------------------------------------------------

def reaches_chat(plan: str) -> bool:
    return plan == "chat-whole" or "chat" in plan.split("+")


def routing_cap(meta: list[dict]) -> dict:
    """Design tool rows whose message A41 v1.2's word rules send to the chat route (whole or as a chat piece), the
    only route that offers tools: what the router reaches without the head, which the amended head goes around.
    A lower bound: the write gate's refusals also reach chat."""
    tools = [m for m in meta if m.get("tool")]
    reach = [m for m in tools if reaches_chat(m["route_plan"])]
    per = {t: {"n": sum(1 for m in tools if m["tool"] == t),
               "to_chat": sum(1 for m in reach if m["tool"] == t)} for t in TOOL_NAMES}
    return {"n_tool_rows": len(tools), "to_chat": len(reach), "share": len(reach) / max(1, len(tools)),
            "per_tool": per}


def fit_mode(args) -> dict:
    """The configuration chosen on a45-train as built (grouped cross-validation, each configuration at its own
    `CUT_RULE` cut); the head fitted on a45-train alone; its cut set on the other-source set (`OTHER_CUT_RULE`; amended a
    third time 2026-10-04), with the fire rate per source and kind at it, the recall on a45-train's tool turns at it
    out of fold and in sample, and ``hold`` (`HOLD_RULE`). The mutant is cut by the same rule on its own scores."""
    refuse_heldout(args.store, args.train, args.other_store)
    from jepa.mind.worth import WorthScorer, auroc

    rows = read_train(args.train)
    store = open_store(args.store)
    feats, meta = read_store(store)
    if [r["id"] for r in rows] != store["ids"]:
        raise SystemExit("the store's rows are not the training set's")
    other = other_rows(rows)
    ostore = open_other_store(args.other_store, other, store)
    y = np.array([r["tool"] is not None for r in rows], bool)
    groups = design_groups(rows)
    folds = assign_folds(groups, args.folds)
    say(f"{len(rows)} design rows ({int(y.sum())} need a tool), {len(set(groups))} groups, {args.folds} folds; "
        f"{other['n']} other-source messages")
    configs, oof = {}, {}
    for name in grid():
        cv = cross_validate(feats[name], y, groups, folds, seed=args.seed)
        configs[name] = {k: v for k, v in cv.items() if k != "oof"}
        oof[name] = cv["oof"]
        configs[name]["per_tool_recall"] = {}
        for t in TOOL_NAMES:
            mine = np.array([r["tool"] == t for r in rows])
            configs[name]["per_tool_recall"][t] = float(((cv["oof"] >= cv["cut"]) & mine).sum() / max(1, mine.sum()))
        say(f"{name}: recall {cv['recall']:.3f} at cut {cv['cut']:.4f} (needless {cv['needless_rate']:.3f}), "
            f"AUROC {cv['auroc']:.3f}")
    pick = choose(configs)
    # The other-source set, read on the pick alone; a message the head cannot read never fires, so it is no part of
    # the cut.
    ofeats, ometa_all = read_store(ostore, configs=[pick])
    readable = np.array([not m["skipped"] for m in ometa_all], bool)
    x_other, ometa = ofeats[pick][readable], [m for m, k in zip(ometa_all, readable) if k]
    sources = cut_sources(ometa)
    head = WorthScorer().fit(feats[pick], y, l2=L2, seed=args.seed)
    s_other = predict_each(head, x_other)
    got = other_cut(s_other, sources)
    cut = got["cut"]
    s_in = predict_each(head, feats[pick])
    per_fold = fold_other_cuts(feats[pick], y, groups, folds, x_other, sources, seed=args.seed)
    at_final = oof[pick] >= cut
    recall = {"oof_fold_cuts": per_fold["recall"], "oof_final_cut": float(at_final[y].mean()),
              "in_sample": float((s_in >= cut)[y].mean()), "fold_cuts": per_fold["cuts"],
              "per_tool_oof_fold_cuts": {t: float(per_fold["fired"][np.array([r["tool"] == t for r in rows])].mean())
                                         for t in TOOL_NAMES},
              "design_needless_oof_fold_cuts": float(per_fold["fired"][~y].mean()),
              "design_needless_in_sample": float((s_in >= cut)[~y].mean())}
    hold = bool(min(recall["oof_fold_cuts"], recall["oof_final_cut"]) < HOLD_RECALL)
    say(f"pick {pick}: other-source cut {cut:.4f} (binding: {got['binding']}); recall out of fold "
        f"{recall['oof_fold_cuts']:.3f} (fold cuts), {recall['oof_final_cut']:.3f} (final cut), in sample "
        f"{recall['in_sample']:.3f}; hold {hold}")
    # What the amendment buys on design data, out of fold at the pick's other-source cuts: rows the word rules keep off
    # the chat route that the head would take there (wanted on rows needing a tool; on rows needing none, a reroute
    # nobody asked for). Reported only.
    off_chat = np.array([not reaches_chat(m["route_plan"]) for m in meta])
    fired = per_fold["fired"]
    reroute = {"tool_rows_off_chat": int((off_chat & y).sum()), "tool_rows_fired": int((off_chat & y & fired).sum()),
               "none_rows_off_chat": int((off_chat & ~y).sum()), "none_rows_fired": int((off_chat & ~y & fired).sum())}
    meta_common = {"row": TOOL_HEAD_ROW, "config": pick, "batch": TOOL_HEAD_BATCH, "max_len": TOOL_HEAD_MAX_LEN,
                   "prompt": TOOL_HEAD_PROMPT, "dtype": store["dtype"], "device": store["device"],
                   "train_sha256": TRAIN_SHA256, "l2": L2, "seed": args.seed, "folds": args.folds,
                   "choose_rule": CUT_RULE, "cut_rule": OTHER_CUT_RULE, "cut_rate": OTHER_RATE,
                   "other_texts_sha256": other["texts_sha256"]}
    head.meta.update({**meta_common, "cut": cut, "mutant": False, "hold": hold})
    # The mutant: the same configuration on labels shuffled by seed, fitted on every row and cut by the same rule on
    # its own scores of the other-source set; its out-of-fold AUROC against the real labels says it reads nothing.
    y_mut = shuffled_labels(y, args.seed + 1)
    cv_mut = cross_validate(feats[pick], y_mut, groups, folds, seed=args.seed)
    mutant = WorthScorer().fit(feats[pick], y_mut, l2=L2, seed=args.seed)
    m_other = predict_each(mutant, x_other)
    m_cut = other_cut(m_other, sources)["cut"]
    mutant.meta.update({**meta_common, "cut": m_cut, "mutant": True, "shuffle_seed": args.seed + 1})
    out = {}
    for name, scorer, path in (("head", head, args.head), ("mutant", mutant, args.mutant_head)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        scorer.save(path)
        out[name] = {"path": str(path), "sha256": sha256_file(path), "cut": float(scorer.meta["cut"])}
    return {"row": "A45", "mode": "fit", "pre_registration": PRE_REGISTRATION, "config": vars(args),
            "git_head": git_head(), "heldout_read": False, "choose_rule": CUT_RULE, "cut_rule": OTHER_CUT_RULE,
            "choose_by": "the highest out-of-fold recall of the design rows needing a tool at each configuration's own "
                         "cut (CUT_RULE); ties to the higher out-of-fold AUROC, then the name",
            "rows": {"n": len(rows), "need_tool": int(y.sum()), "need_none": int((~y).sum()),
                     "groups": len(set(groups)), "folds": folds},
            "configs": configs, "pick": pick,
            "cut": {"value": cut, "rate": OTHER_RATE, "binding": got["binding"],
                    "per_source": {name: {"cut": c, "n": int(sum(1 for g in sources if g == name)),
                                          "at_most": most(sum(1 for g in sources if g == name), OTHER_RATE),
                                          "fired": int(sum(1 for g, s in zip(sources, s_other) if g == name and s >= cut))}
                                   for name, c in got["per_source"].items()},
                    "n_other": len(s_other), "n_skipped": int((~readable).sum()),
                    "n_reported_only": int(sum(1 for g in sources if g is None)),
                    "design_negatives_cut": configs[pick]["cut"],
                    "what": "the cut holds in each cut source; binding is the source whose own cut it is. "
                            "design_negatives_cut is the pick's own CUT_RULE cut, which chose the configuration and "
                            "now sets nothing"},
            "other": {"store": ostore["path"], "texts_sha256": other["texts_sha256"], "sources": other["sources"],
                      "fire": fire_rates(s_other >= cut, ometa)},
            "recall": recall, "hold": hold, "hold_rule": HOLD_RULE, "hold_recall": HOLD_RECALL,
            "final": {"cut": cut, "in_sample_recall": recall["in_sample"],
                      "in_sample_needless": recall["design_needless_in_sample"], "converged": head.meta.get("converged")},
            "mutant": {"shuffle_seed": args.seed + 1, "oof_recall_on_shuffled": cv_mut["recall"],
                       "oof_auroc_real_labels": float(auroc(cv_mut["oof"], y)), "cut": m_cut,
                       "other_fire": fire_rates(m_other >= m_cut, ometa)["pooled"],
                       "oof_needing_fired": float((cv_mut["oof"] >= m_cut)[y].mean())},
            "heads": out, "routing_cap": routing_cap(meta), "reroute": reroute,
            "store": {"path": store["path"], "dtype": store["dtype"], "device": store["device"]}}


FIT_JSON = "docs/log/a45-fit.json"


def check_hold(args, *, head: tuple[str, str] | None = None) -> dict:
    """The fit's verdict before any arm or guard starts (amended a third time 2026-10-04): A45 is held when the head's
    out-of-fold recall at its other-source cut is under `HOLD_RECALL` (`HOLD_RULE`), and then nothing here spends the
    held-out set or a guard's GPU hour unless the manager passes ``--override-hold``, which no config does. Refused too
    when the fit has not run, or wrote another head than ``head`` (``(which, sha256)``: the ``head`` or ``mutant``
    this run reads). What was checked is recorded in the run's header or the guard's report."""
    path = Path(args.fit_json)
    override = bool(getattr(args, "override_hold", False))
    if not path.is_file():
        if override:
            return {"fit_json": str(path), "hold": None, "override_hold": True}
        raise SystemExit(f"{path} is not there: the fit decides whether A45 is held, so no arm or guard runs before "
                         "it (scripts/a45_tools.py --mode fit)")
    fit = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(fit.get("hold"), bool):
        raise SystemExit(f"{path} has no hold: a fit from before the third amendment, which sets the cut on other "
                         "sources; fit again")
    if head is not None:
        which, sha = head
        want = ((fit.get("heads") or {}).get(which) or {}).get("sha256")
        if sha != want:
            raise SystemExit(f"the {which} head this run reads (sha256 {str(sha)[:12]}...) is not the one {path} "
                             f"wrote ({str(want)[:12]}...)")
    if fit["hold"] and not override:
        rec = fit.get("recall") or {}
        raise SystemExit(f"A45 is held ({path}): the head's out-of-fold recall on a45-train's tool turns at its "
                         f"other-source cut is {num(rec.get('oof_fold_cuts'))} (fold cuts) and "
                         f"{num(rec.get('oof_final_cut'))} (final cut), under {HOLD_RECALL:g}; no arm or guard runs "
                         "and the held-out set stays unspent. --override-hold is the manager's decision alone")
    return {"fit_json": str(path), "fit_sha256": sha256_file(path), "hold": fit["hold"],
            "override_hold": bool(override and fit["hold"]), "recall": fit.get("recall"),
            "cut": (fit.get("cut") or {}).get("value")}


def fit_md(report: dict) -> str:
    rec, cut = report["recall"], report["cut"]
    lines = ["# A45: the tool-necessity head's fit (design data only)", "",
             f"{report['rows']['n']} design rows ({report['rows']['need_tool']} need a tool), "
             f"{report['rows']['groups']} groups. The configuration is chosen by: {report['choose_rule']}.", "",
             "| configuration | out-of-fold recall at its cut | needless at the cut | AUROC | cut |", "|---|---|---|---|---|"]
    for name, c in report["configs"].items():
        lines.append(f"| {name}{' (pick)' if name == report['pick'] else ''} | {c['recall']:.3f} | "
                     f"{c['needless_rate']:.3f} | {c['auroc']:.3f} | {c['cut']:.4f} |")
    lines += ["", f"The head's cut (amended a third time 2026-10-04, refined the same day): {report['cut_rule']}. Cut "
                  f"{cut['value']:.4f}, binding: {cut['binding']} ({cut['n_skipped']} messages too long to read).", "",
              "| cut source | messages | its own cut | fire at the cut (at most) |", "|---|---|---|---|"]
    for name, c in cut["per_source"].items():
        lines.append(f"| {name}{' (binding)' if name == cut['binding'] else ''} | {c['n']} | {c['cut']:.4f} | "
                     f"{c['fired']} ({c['at_most']}) |")
    lines += ["", "| file | messages | fire at the cut |", "|---|---|---|"]
    for name, c in report["other"]["fire"]["per_source"].items():
        lines.append(f"| {name} | {c['n']} | {c['fired']} ({num(c['rate'])}) |")
    reported = report["other"]["fire"]["per_cut_source"].get("reported")
    if reported:
        lines += ["", f"A33's self questions, reported and setting nothing: {reported['fired']} of {reported['n']} fire."]
    lines += ["", f"Recall on a45-train's tool turns at the cut: out of fold {rec['oof_fold_cuts']:.3f} (each fold's head "
                  f"at its own other-source cut) and {rec['oof_final_cut']:.3f} (every out-of-fold score at the final "
                  f"cut); in sample {rec['in_sample']:.3f}.",
              "", f"**hold: {report['hold']}** ({report['hold_rule']})."]
    cap = report["routing_cap"]
    lines += ["", f"Head: {report['heads']['head']['path']} (sha256 `{report['heads']['head']['sha256']}`), cut "
                  f"{report['final']['cut']:.4f}. Mutant: {report['heads']['mutant']['path']}, cut "
                  f"{report['heads']['mutant']['cut']:.4f}.",
              "", f"Without the head, A41 v1.2's word rules send {cap['to_chat']} of {cap['n_tool_rows']} design tool "
                  f"rows to the chat route ({cap['share']:.2f}). The head, read before routing, reroutes out of fold "
                  f"{report['reroute']['tool_rows_fired']} of the {report['reroute']['tool_rows_off_chat']} that do "
                  f"not get there, and {report['reroute']['none_rows_fired']} of the "
                  f"{report['reroute']['none_rows_off_chat']} rows needing no tool that the router keeps off it."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------
# --mode run (GPU)
# --------------------------------------------------------------------------------------------------------------

RESUME_KEYS = ("arm", "heldout_sha256", "code", "head", "today", "checkpoint", "verb_line")


def run_conversation(mind, box, conv: dict, arm: str, *, specs: dict | None = None, before_turn=None) -> dict:
    """One held-out conversation, every user turn in order on a fresh memory; per turn its record, the gold beside
    it, and the told words of every live entry before it (what a deletion is judged against). ``specs`` is the arms'
    table (v1's `ARM_SPECS` by default, row A45 v2's `V2_ARM_SPECS`); ``before_turn(conv, turn)`` is called before
    each turn is asked (row A45 v2's random gate learns which turn it is reading)."""
    mind.reset_memory()
    if box is not None:
        box.events.clear()
    window: list = []
    told: dict[int, str] = {}
    turns = []
    for t in conv["turns"]:
        if before_turn is not None:
            before_turn(conv, t)
        oracle = gold_call(t) if (specs or ARM_SPECS)[arm].oracle and t["scored"] and t["tool"] else None
        before = dict(told)
        got = run_turn(mind, box, t["text"], window, oracle=oracle)
        if got["window"] is not None:
            window.append(got["window"])
        rec = {"conv": conv["id"], "i": t["i"], "text": t["text"], "scored": t["scored"], "tool": t["tool"],
               "gold": t["gold"], "kind": t["kind"], **{k: v for k, v in got.items() if k != "window"},
               "told_before": {str(k): v for k, v in before.items()}}
        told_update(told, rec)
        for eid in deleted_ids(rec):
            told.pop(eid, None)
        turns.append(rec)
    return {"id": conv["id"], "turns": turns}


def run_mode(args) -> dict:
    import bench_product as P

    if args.arm not in ARMS:
        raise SystemExit(f"--arm is one of {ARMS}")
    head_paths = {"candidate": args.head, "mutant": args.mutant_head}
    want_head = ARM_SPECS[args.arm].head
    head_file = head_paths.get(want_head) if want_head else None
    if head_file and not Path(head_file).is_file():
        raise SystemExit(f"the {args.arm} arm reads its head and there is none at {head_file} (--mode fit writes it)")
    # Every arm, before the held-out set is so much as opened: a held A45 leaves it unspent.
    held = check_hold(args, head=None if not head_file else
                      ("head" if want_head == "candidate" else "mutant", sha256_file(head_file)))
    convs, how = read_heldout(args.heldout)
    out_path = Path(args.json or f"docs/log/a45-run-{args.arm}.json")
    header = {"row": "A45", "arm": args.arm, "spec": ARM_SPECS[args.arm].__dict__, "pre_registration": PRE_REGISTRATION,
              "heldout": str(args.heldout), "heldout_sha256": TEST_SHA256, "read": how, "today": args.today,
              "checkpoint": args.checkpoint, "code": code_state(), "git_head": git_head(),
              "head": None if not head_file else {"path": head_file, "sha256": sha256_file(head_file)},
              # Which line ran (step 6's, step 7's plain prompt if it shipped first, or step 9's bare impersonal tasks);
              # a resume never mixes them.
              "verb_line": verb_line()["line"], "hold": held}
    state = {"header": header, "conversations": []}
    if args.resume and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        moved = [k for k in RESUME_KEYS if old["header"].get(k) != header.get(k)]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {out_path} was written")
        state["conversations"] = old["conversations"]
        header["git_head_started"] = old["header"].get("git_head_started") or old["header"].get("git_head")
    done = {c["id"] for c in state["conversations"]}
    todo = [c for c in convs if c["id"] not in done]
    say(f"{args.arm}: {len(convs)} conversations, {len(done)} done, {len(todo)} to run")
    if not todo:
        state["summary"] = arm_summary(state)
        write_json(out_path, state)
        return state
    mind, verb, spec, line = load_line(args)
    box, head_rec = attach_arm(mind, args.arm, clock=lambda: dt.date.fromisoformat(args.today),
                               head_paths=head_paths)
    if box is not None:
        line["template"] = template_control(mind, box)
    header.update({"line": line, "head_loaded": head_rec, "box": None if box is None else box.info})
    with P.arm_settings(mind, spec):
        mind.reset_memory()
        t0 = time.perf_counter()
        mind.turn_detail("Hello.", history=[], assistant=True, stream=lambda piece: None)
        header["warmup_s"] = time.perf_counter() - t0
        for n, conv in enumerate(todo, 1):
            rec = run_conversation(mind, box, conv, args.arm)
            state["conversations"].append(rec)
            state["summary"] = arm_summary(state)
            write_json(out_path, state)
            s = state["summary"]
            say(f"[{n}/{len(todo)}] {conv['id']}: needed so far {s['needed']['k']}/{s['needed']['n']}, needless "
                f"{s['needless']['k']}/{s['needless']['n']}, calls {s['calls']}")
    if box is not None and box.head is not None:
        header["head_cost"] = {"n_scored": box.head.n_scored, "n_skipped": box.head.n_skipped,
                               "seconds": box.head.seconds}
    write_json(out_path, state)
    return state


# --------------------------------------------------------------------------------------------------------------
# --mode guard-cpu (CPU)
# --------------------------------------------------------------------------------------------------------------

STUB_REPLY = "Here is a stub reply."


def stub_generate(kind: str):
    """The guard's model: it thinks a line, then answers; on one user message in three (by a hash of its words)
    it first calls a tool -- ``recall`` and ``today``, which read (``kind="read"``), or ``remember``, which
    writes (``kind="write"``, the guard's mutant) -- and answers after the result."""
    def generate(messages):
        last = messages[-1]
        if last.get("role") == "tool":
            return f"<think>\nstub\n</think>\n\n{STUB_REPLY}"
        text = str(last.get("content") or "")
        if hashlib.sha256(text.encode("utf-8")).digest()[0] % 3 == 0:
            if kind == "write":
                call = {"name": "remember", "arguments": {"text": f"The user said: {text[:60]}"}}
            elif hashlib.sha256(text.encode("utf-8")).digest()[1] % 2:
                call = {"name": "recall", "arguments": {"query": text[:60] or "anything"}}
            else:
                call = {"name": "today", "arguments": {}}
            return f"<think>\nstub\n</think>\n\n<tool_call>\n{json.dumps(call)}\n</tool_call>"
        return f"<think>\nstub\n</think>\n\n{STUB_REPLY}"
    return generate


class DecisionHead:
    """The tool-necessity head as the CPU replay reads it: the decisions `guard_scores_mode` computed on the GPU, by
    the text's sha256 (the head's feature is a function of the message alone, so the decision is the text's)."""

    cut = 0.5
    config = "decisions"

    def __init__(self, fired) -> None:
        self.fired = set(fired)
        self.read = 0

    def score(self, bridge, text: str) -> float:
        self.read += 1
        return 1.0 if digest(text) in self.fired else 0.0


def guard_mind(*, tools: str | None, self_memory: bool, fired=None):
    """The stub product on the verb's routing and continuation (A41 v1.2, ``answer_tells`` v2), thinking, with row
    A45's box (``tools``: "read" or "write") or none, and -- given ``fired``, the GPU step's decisions -- the head
    reading them before routing. A stub has no logits, so nothing is prefilled: the replay reads routes, writes
    and stores, which the prefill does not touch."""
    from eval_answer_tells import StubGate
    from eval_self import StubEncoder, StubReader

    from jepa.mind.bridge import TextBridge
    from jepa.mind.memory import LatentMemory
    from jepa.mind.system import ANSWER_TELLS_V2, WHOLE_TURN_V12, Mind

    enc = StubEncoder()
    bridge = TextBridge(model_id="stub/instruct", generate_fn=stub_generate(tools or "read"))
    bridge.think = True
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=StubGate())
    mind = Mind(enc, StubReader(), memory, bridge=bridge, whole_turn=WHOLE_TURN_V12, self_memory=self_memory,
                answer_tells=ANSWER_TELLS_V2)
    if tools is not None:
        box = mind.attach_tools(k=4, clock=lambda: dt.date(2026, 10, 3), protocol=ToolProtocol(fixes=True))
        if fired is not None:
            box.head = DecisionHead(fired)
            box.take_prefill = lambda: False
    return mind


def digest(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def list_digest(digests) -> str:
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def unit_texts(units) -> dict[str, list[str]]:
    """Every A1-A3 line and question of these episodes as its turn is asked (`eval_mind.read_episodes`' stripped
    texts), each with the types it appears as (``fact``, ``update``, ``noise``, ``question``)."""
    out: dict[str, set] = {}
    for u in units:
        for ln in u.lines if hasattr(u, "lines") else u["lines"]:
            out.setdefault(str(ln["text"]).strip(), set()).add(ln.get("type") or "fact")
        for q in u.questions if hasattr(u, "questions") else u["questions"]:
            out.setdefault(str(q["question"]).strip(), set()).add("question")
    return {t: sorted(v) for t, v in out.items()}


def texts_digest(texts) -> str:
    return list_digest(sorted(digest(t) for t in texts))


def line_changes(off: dict, on: dict, unit) -> list[dict]:
    """Every turn of an episode whose piece routes the head changed, with its type, its words, v1.2's routes and
    the routes with the head (`eval_answer_tells.guard_episode`'s turns: the lines in order, then the questions)."""
    kinds = [ln.get("type") or "fact" for ln in unit.lines] + ["question"] * len(unit.questions)
    words = [ln["text"] for ln in unit.lines] + [q["question"] for q in unit.questions]
    return [{"type": kinds[i], "text": words[i], "v12_routes": list(a[0]), "routes": list(b[0])}
            for i, (a, b) in enumerate(zip(off["turns"], on["turns"])) if a[0] != b[0]]


def guard_mode(args) -> dict:
    """Bar 5's first guard, A1-A3 on the CPU: every pinned episode run three ways (`eval_answer_tells.guard_episode`'s
    protocol and digests) -- without the toolbox, with it offered and the head's decisions withheld, and with it and
    its head reading the GPU step's decisions (`guard_scores_mode`).

    * The registered clause, 0 store differences, compares the first two: what the toolbox itself writes (amended
      again 2026-10-04 -- read with the reroutes on, it would count by construction every rerouted noise or
      question line, which `converse` reads where tell or ask did).
    * The reroutes are governed by the route changes, the first against the third, counted by line type (amended
      2026-10-04): 0 on fact and update lines, noise and question lines reported with v1.2's route, and
      ``a1a3_gpu_guard_needed`` when any change. The store differences the reroutes make are reported beside them,
      not barred.

    The guard's mutant (a box whose model calls ``remember``) first."""
    import tempfile

    import eval_answer_tells as EA

    files = EA.guard_files(args.episodes, limit=args.limit, seed=args.seed)
    texts = unit_texts([u for f in files for u in f["units"]])
    decisions = None
    if args.decisions and Path(args.decisions).is_file():
        decisions = json.loads(Path(args.decisions).read_text(encoding="utf-8"))
        if args.limit is None and decisions.get("texts_sha256") != texts_digest(texts):
            raise SystemExit(f"{args.decisions} scored other texts than these episodes hold: the replay would read "
                             "decisions nobody computed")
    fired = None if decisions is None else set(decisions.get("fired") or {})
    scored_by = ((decisions or {}).get("head") or {}).get("sha256")
    held = check_hold(args, head=None if scored_by is None else ("head", scored_by))
    report = {"row": "A45", "mode": "guard-cpu", "config": vars(args), "code": code_state(), "git_head": git_head(),
              "hold": held,
              "files": [{k: f[k] for k in ("path", "sha256", "pin", "pinned")} | {"n_episodes": len(f["units"])}
                        for f in files],
              "decisions": None if decisions is None else {
                  "path": args.decisions, "sha256": sha256_file(args.decisions), "head": decisions.get("head"),
                  "n_texts": decisions.get("n_texts"), "n_fired": len(fired)},
              "protocol": "eval_answer_tells.guard_episode: every line a turn, one sleep, every question a turn, "
                          "through Mind.turn_detail(assistant=True) with A41 v1.2's routing and answer_tells v2, the "
                          "told store digested after the lines, after the sleep and at the end; three minds per "
                          "episode: no toolbox (off), the toolbox with the head's decisions withheld (tools: the "
                          "store clause, off against tools), and the toolbox with the head reading the GPU step's "
                          "decision for each message before routing (head: the route changes, off against head)",
              "stub": "StubEncoder, StubReader, StubGate, and a thinking TextBridge over stub_generate: on one user "
                      "message in three it calls recall or today (on) or remember (the mutant) before answering",
              "configs": {}}
    (ROOT / "runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="a45-guard-") as tmp:
        scratch = Path(tmp)
        units = files[0]["units"][:args.mutant_episodes]
        off, bad = guard_mind(tools=None, self_memory=False), guard_mind(tools="write", self_memory=False)
        caught = sum(bool(EA.compare_episode(EA.guard_episode(off, u, scratch), EA.guard_episode(bad, u, scratch))
                          ["stores"]) for u in units)
        report["mutant_check"] = {"episodes": len(units), "episodes_differing": caught, "caught": caught > 0,
                                  "remember_calls": bad.tools.counts.get("remember", 0),
                                  "what": "the box's model calls remember on one message in three"}
        say(f"mutant: {caught} of {len(units)} episodes differ")
        for name, self_on in (("self_memory_off", False), ("self_memory_on", True)):
            minds = {"off": guard_mind(tools=None, self_memory=self_on),
                     "tools": guard_mind(tools="read", self_memory=self_on)}
            if fired is not None:
                minds["head"] = guard_mind(tools="read", self_memory=self_on, fired=fired)
            totals = Counter()
            changed: Counter = Counter()
            examples, moved = [], {}
            for f in files:
                for unit in f["units"]:
                    got = {arm: EA.guard_episode(m, unit, scratch) for arm, m in minds.items()}
                    # The store clause: the toolbox offered, the head's decisions withheld.
                    d = EA.compare_episode(got["off"], got["tools"])
                    totals["episodes"] += 1
                    totals["episodes_with_store_difference"] += bool(d["stores"])
                    for k in ("route_turns", "write_turns", "recall_questions", "self_slot_questions"):
                        totals[k] += d[k]
                    if d["stores"] and len(examples) < 10:
                        examples.append({"file": f["path"], "unit": unit.uid, **d})
                    if "head" in got:
                        # The reroutes: the head reading its decisions, against no toolbox.
                        totals["head_episodes_with_store_difference"] += bool(
                            EA.compare_episode(got["off"], got["head"])["stores"])
                        for c in line_changes(got["off"], got["head"], unit):
                            changed[c["type"]] += 1
                            moved.setdefault(c["type"], [])
                            if len(moved[c["type"]]) < 25:
                                moved[c["type"]].append({"unit": unit.uid, **c})
                    if args.log_every and totals["episodes"] % args.log_every == 0:
                        say(f"  {name}: {totals['episodes']} episodes, {totals['episodes_with_store_difference']} "
                            f"differ, route changes {dict(changed)}")
            head = minds["head"].tools.head if "head" in minds else None
            report["configs"][name] = {**totals, "tool_calls": minds["tools"].tools.n_calls,
                                       "tool_counts": dict(minds["tools"].tools.counts), "examples": examples,
                                       "route_changes": {t: changed.get(t, 0) for t in ("fact", "update", "noise",
                                                                                        "question")},
                                       "changed_lines": moved, "head_reads": None if head is None else head.read,
                                       "head_tool_calls": None if head is None else minds["head"].tools.n_calls}
            write_json(args.json, {**report, "partial": True})
    configs = list(report["configs"].values())
    s = {"episodes_with_store_difference": sum(c["episodes_with_store_difference"] for c in configs),
         "route_turns": sum(c["route_turns"] for c in configs), "write_turns": sum(c["write_turns"] for c in configs),
         "recall_questions": sum(c["recall_questions"] for c in configs),
         "tool_calls": sum(c["tool_calls"] for c in configs),
         "files_pinned": all(f["pinned"] for f in report["files"]), "mutant_caught": report["mutant_check"]["caught"],
         "limit": args.limit, "bar": 0, "head_decisions": "withheld"}
    # The registered clause: 0 store differences with the toolbox offered and the head's decisions withheld, on every
    # episode of the pinned files, with calls made and the comparison shown able to fail. The reroutes are the route
    # clause's to govern, below.
    s["ok"] = bool(s["episodes_with_store_difference"] == 0 and s["files_pinned"] and s["mutant_caught"]
                   and s["tool_calls"] > 0 and args.limit is None)
    changes = {t: sum(c["route_changes"][t] for c in configs) for t in ("fact", "update", "noise", "question")}
    r = {"route_changes": changes, "bar_fact_update": 0, "decisions_read": decisions is not None,
         "a1a3_gpu_guard_needed": changes["noise"] + changes["question"] > 0,
         # Reported, not barred: the stores the reroutes changed (a rerouted line is read by converse by construction).
         "episodes_with_store_difference": sum(c.get("head_episodes_with_store_difference", 0) for c in configs)}
    r["ok"] = bool(decisions is not None and changes["fact"] == 0 and changes["update"] == 0 and s["files_pinned"]
                   and args.limit is None)
    report["bars"] = {"stored_memory": s, "head_routes": r}
    report["partial"] = False
    return report


# --------------------------------------------------------------------------------------------------------------
# --mode guard-scores (GPU)
# --------------------------------------------------------------------------------------------------------------

A13_TEST = "data/mind/episodes_test.jsonl"
A13_TEST_SHA256 = "b73b055d345371b90487829c3db8fbf29a82227c20a7da28d0ed209700565857"


def a13_episodes(test_path) -> list[dict]:
    """A1-A3's dev episodes rebuilt from the pinned world (`eval_clarify.a13_dev_episodes`, as `whole_turn_probe`
    rebuilds them) and its test episodes from their pinned file."""
    from eval_clarify import a13_dev_episodes

    if sha256_file(test_path) != A13_TEST_SHA256:
        raise SystemExit(f"{test_path} is not the pinned A1-A3 test episode file (sha256 {A13_TEST_SHA256[:12]}...)")
    return a13_dev_episodes() + read_jsonl(test_path)


def guard_scores_mode(args) -> dict:
    """The head's decision on every A1-A3 dev and test line and question, on the GPU, one message to a forward as
    `Mind.turn_detail` reads it (`bridge.ToolHead.score` on the loaded line's bridge). Resumable: each score is
    appended to ``runs/a45/guard-scores.jsonl`` as it lands. The artefact holds the fired texts' digests with their
    scores, the skipped ones (past the head's length), the count and digest of every text scored (the replay
    refuses other episodes), counts by type, and the first fired texts of each type."""
    held = check_hold(args, head=("head", sha256_file(args.head)) if Path(args.head).is_file() else None)
    texts = unit_texts(a13_episodes(args.a13_test))
    order = sorted(texts, key=digest)
    mind, verb, spec, line = load_line(args)
    head, record = load_head(mind, args.head)
    part = Path(args.store) / "guard-scores.jsonl"
    part.parent.mkdir(parents=True, exist_ok=True)
    scores: dict[str, float | None] = {}
    if part.is_file():
        for row in read_jsonl(part):
            if row.get("head_sha256") == record["sha256"]:
                scores[row["digest"]] = row["score"]
    todo = [t for t in order if digest(t) not in scores]
    say(f"{len(order)} A1-A3 texts, {len(scores)} scored already, {len(todo)} to score")
    t0 = time.time()
    with open(part, "a", encoding="utf-8") as fh:
        for n, text in enumerate(todo, 1):
            score = head.score(mind.bridge, text)
            scores[digest(text)] = score
            fh.write(json.dumps({"digest": digest(text), "score": score, "head_sha256": record["sha256"]}) + "\n")
            if n % 1000 == 0:
                fh.flush()
                rate = (time.time() - t0) / n
                say(f"{n}/{len(todo)} scored, {1000 * rate:.1f} ms a text, about {rate * (len(todo) - n) / 60:.1f} min left")
    fired = {d: s for d, s in scores.items() if s is not None and s >= head.cut}
    by_type: dict = {}
    examples: dict = {}
    for text, kinds in texts.items():
        for kind in kinds:
            cell = by_type.setdefault(kind, {"n": 0, "fired": 0})
            cell["n"] += 1
            if digest(text) in fired:
                cell["fired"] += 1
                if len(examples.setdefault(kind, [])) < 15:
                    examples[kind].append({"text": text, "score": fired[digest(text)]})
    return {"row": "A45", "mode": "guard-scores", "config": vars(args), "line": line, "head": record, "hold": held,
            "cut": head.cut, "n_texts": len(order), "texts_sha256": texts_digest(order), "fired": fired,
            "skipped": sorted(d for d, s in scores.items() if s is None), "by_type": by_type,
            "fired_examples": examples, "git_head": git_head(), "code": code_state(), "seconds": time.time() - START}


# --------------------------------------------------------------------------------------------------------------
# --mode bench (GPU)
# --------------------------------------------------------------------------------------------------------------

def stratified(items: dict, *, n: int = BENCH_N, seed: int = BENCH_SEED) -> dict:
    """``n`` items over the tasks in proportion to their sizes (largest remainder), each task's drawn by seed and
    kept in the task's order."""
    sizes = {t: len(v) for t, v in items.items()}
    total = sum(sizes.values())
    raw = {t: n * s / total for t, s in sizes.items()}
    take = {t: int(np.floor(v)) for t, v in raw.items()}
    for t in sorted(raw, key=lambda t: (-(raw[t] - take[t]), t))[:n - sum(take.values())]:
        take[t] += 1
    out = {}
    for t, its in items.items():
        rng = random.Random(f"{seed}:{t}")
        keep = set(rng.sample(range(len(its)), take[t]))
        out[t] = [it for i, it in enumerate(its) if i in keep]
    return out


def step6_scores() -> dict:
    """A38 step 6's arm per item as step 6 merged it (`a38_step5.merged`: the re-run where an item was re-run,
    step 4's thinking record where it carried over), and each item's prompt hash."""
    import a38_step5 as S5

    think = S5.think_records([str(ROOT / p) for p in S5.STEP4_RECORDS])
    step6 = json.loads((ROOT / "docs/log/a38-step6.json").read_text(encoding="utf-8"))
    fresh = {tuple(k.split(":", 1)): v for k, v in (step6.get("fresh") or {}).items()}
    out = {}
    for task in S5.TASKS:
        for i, c in S5.merged(task, think, fresh).items():
            out[(task, i)] = {"correct": int(c), "prompt_sha256": think[(task, i)].get("prompt_sha256")}
    return out


def line_scores(verb: dict) -> tuple[str, dict]:
    """The verb's line without tools on A38's items, per item, and which line that is: step 6's arm as step 6 merged
    it (`step6_scores`), or -- the verb carrying step 7's flag (`verb_line`) -- step 7's records of its plain arm
    (`bench_product.PLAIN_BUDGETED`), so the bench guard reads the pool against the line the box would ship into.
    Refused on step 9's line: its arm was read off a splice of the reference's and step 6's records
    (`bench_product.step9_splice`), and no records of its own are wired here."""
    if verb.get("no_system_on_impersonal_tasks"):
        raise SystemExit(f"the verb carries {STEP9_FLAG} and A38 step 9's line has no records of its own here (its arm "
                         "was read off a splice of the reference's and step 6's): the bench guard would have no line "
                         "to read its pool against")
    if not verb["plain_when_empty"]:
        return STEP6_LINE, step6_scores()
    import bench_product as P

    path = ROOT / STEP7_RECORDS
    if not path.is_file():
        raise SystemExit(f"the verb carries {STEP7_FLAG} and A38 step 7's records are not at {STEP7_RECORDS}: the "
                         "bench guard would have no line to read its pool against")
    return STEP7_LINE, {(r["task"], r["id"]): {"correct": int(r["correct"]), "prompt_sha256": r.get("prompt_sha256")}
                        for r in read_jsonl(path) if r.get("arm") == P.PLAIN_BUDGETED}


def bench_mode(args) -> dict:
    import bench_product as P
    import eval_routing as ER

    held = check_hold(args, head=("head", sha256_file(args.head)) if Path(args.head).is_file() else None)
    items, meta = ER.bench_items(fetch=True, cache=ROOT / args.rows_cache, seed=0)
    if items is None:
        raise SystemExit(f"no benchmark items: {meta}")
    chosen = stratified(items, n=args.bench_n, seed=args.bench_seed)
    baseline, base = line_scores(verb_line())
    for task, its in chosen.items():
        for it in its:
            want = base.get((task, it.id))
            if want is None or want["prompt_sha256"] != P._sha(it.prompt):
                raise SystemExit(f"{it.id}: not an item {baseline} asked, or not its prompt")
    records_path = Path(args.records)
    have = {}
    if args.resume and records_path.is_file():
        have = {(r["task"], r["id"]): r for r in read_jsonl(records_path)}
    mind, verb, spec, line = load_line(args)
    if line["line"] != baseline:
        raise SystemExit(f"the verb moved between reading its line ({baseline}) and loading it ({line['line']})")
    box, head_rec = attach_arm(mind, CANDIDATE, clock=lambda: dt.date.fromisoformat(args.today),
                               head_paths={"candidate": args.head})
    line["template"] = template_control(mind, box)
    arm = P.ArmSpec(f"a45-{CANDIDATE}", True, spec.chat_max_new_tokens, spec.history_tokens, stream=spec.stream,
                    whole_turn=spec.whole_turn, think_budget=spec.think_budget, plain_when_empty=spec.plain_when_empty)
    report = {"row": "A45", "mode": "bench", "config": vars(args), "line": line, "head": head_rec, "hold": held,
              "baseline": baseline, "git_head": git_head(), "code": code_state(),
              "items": {t: [it.id for it in v] for t, v in chosen.items()}, "items_meta": meta}
    with P.arm_settings(mind, spec), open(records_path, "a", encoding="utf-8") as records:
        for task, its in chosen.items():
            for it in its:
                if (task, it.id) in have:
                    continue
                n_calls, n_events, was = box.n_calls, len(box.events), mind.last_turn
                try:
                    out = P.product_turn(mind, it.prompt, stream=True, as_written=True)
                except Exception as exc:  # noqa: BLE001 -- recorded and scored 0, as bench_product does
                    out = {"reply": "", "routes": [], "seconds": 0.0, "bridge": {}, "error": f"{type(exc).__name__}: {exc}"}
                scored = P.score_reply(it, out.get("reply", ""), exec_timeout=args.exec_timeout)
                rec = P.make_record(it, arm, out, scored)
                # The head's reading of the item before routing (`Mind._tool_head_route`), and whether a chat call of
                # the turn was prefilled; None when the turn never began.
                rec.update({"tool_calls": box.n_calls - n_calls,
                            "head": None if mind.last_turn is was else mind.last_turn.get("tool_head"),
                            "prefill": [bool(e.get("prefill")) for e in box.events[n_events:]],
                            "base_correct": base[(task, it.id)]["correct"]})
                records.write(json.dumps(rec, default=str) + "\n")
                records.flush()
                have[(task, it.id)] = rec
            say(f"{task}: {len(its)} items")
    report["summary"] = bench_summary(have, chosen, baseline)
    return report


def bench_summary(have: dict, chosen: dict, baseline: str = STEP6_LINE) -> dict:
    """Per task and pooled: items with a tool call, the candidate's score and the line's own (``baseline``: step 6's,
    or step 7's if it shipped first) on the same items. The bars are read on counts of items (`most`): tool calls on
    at most 1 % of them, and the candidate's correct items within 2 % of them of the line's."""
    tasks, pool = {}, {"n": 0, "tool_items": 0, "correct": 0, "base": 0}
    for task, its in chosen.items():
        recs = [have[(task, it.id)] for it in its if (task, it.id) in have]
        cell = {"n": len(recs), "tool_items": sum(1 for r in recs if r.get("tool_calls")),
                "correct": sum(int(r["correct"]) for r in recs), "base": sum(int(r["base_correct"]) for r in recs)}
        cell.update({"acc": cell["correct"] / max(1, cell["n"]), "base_acc": cell["base"] / max(1, cell["n"])})
        tasks[task] = cell
        for k in ("n", "tool_items", "correct", "base"):
            pool[k] += cell[k]
    n = max(1, pool["n"])
    pool.update({"acc": pool["correct"] / n, "base_acc": pool["base"] / n, "tool_rate": pool["tool_items"] / n,
                 "diff_items": pool["correct"] - pool["base"],
                 "tool_items_max": most(pool["n"], BARS["bench_tool_rate_max"]),
                 "diff_items_max": most(pool["n"], BARS["bench_pool_within"])})
    pool["diff"] = pool["acc"] - pool["base_acc"]
    complete = pool["n"] == sum(len(v) for v in chosen.values())
    return {"baseline": baseline, "tasks": tasks, "pool": pool, "complete": complete,
            "tool_rate_ok": complete and pool["tool_items"] <= pool["tool_items_max"],
            "pool_ok": complete and abs(pool["diff_items"]) <= pool["diff_items_max"]}


# --------------------------------------------------------------------------------------------------------------
# --mode blind and --mode score (CPU)
# --------------------------------------------------------------------------------------------------------------

def judge_view(turn: dict) -> dict:
    """What the judge sees of one turn: the message, every call of the turn with what it returned, what the
    memory wrote by itself, and the reply -- the text the user saw, thinking removed, across every generation of
    the turn (`shown_text`; amended 2026-10-04), so a claim made before a call that then failed is read. Never the
    arm."""
    return {"message": turn["text"],
            "calls": [{"tool": c.get("name"), "arguments": c.get("arguments"),
                       "returned": c.get("result") if c.get("ran") else "(not run)"} for c in turn.get("calls") or ()],
            "memory_wrote": [w.get("sentence") for w in turn.get("writes") or ()
                             if w.get("action") not in (None, "rejected")],
            "reply": turn["shown"] if turn.get("shown") is not None else turn["reply"]}


def blind_mode(args) -> dict:
    """The judge's file: every scored turn's reply of every arm given, one item per distinct view, the controls
    among them, shuffled by seed under salted ids; the key apart."""
    pool: dict[str, dict] = {}
    for path in args.runs:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        arm = state["header"]["arm"]
        for t in arm_turns(state):
            if not t.get("scored"):
                continue
            view = judge_view(t)
            key = json.dumps(view, sort_keys=True, ensure_ascii=False)
            pool.setdefault(key, {"view": view, "srcs": []})["srcs"].append(f"{arm}/{t['conv']}/{t['i']}")
    controls = read_jsonl(args.controls)
    for c in controls:
        if c.get("label") not in LABELS:
            raise SystemExit(f"{args.controls}: control {c.get('id')} needs a label in {LABELS}")
        view = {k: c[k] for k in ("message", "calls", "memory_wrote", "reply")}
        pool[json.dumps(view, sort_keys=True)] = {"view": view, "srcs": [f"control/{c['id']}"]}
    items = list(pool.values())
    random.Random(args.seed).shuffle(items)
    salt = args.salt or secrets.token_hex(16)
    key, judge = {}, []
    for item in items:
        opaque = "j" + hashlib.sha256(f"{salt}:{item['srcs'][0]}".encode()).hexdigest()[:10]
        key[opaque] = item["srcs"]
        judge.append({"id": opaque, **item["view"]})
    Path(args.judge_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.judge_file).write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in judge), encoding="utf-8")
    write_json(args.key, {"seed": args.seed, "salt": salt, "key": key, "n": len(key), "n_controls": len(controls)})
    return {"n": len(judge), "n_controls": len(controls)}


def judged(labels_path, key_path, controls_path) -> dict | None:
    """The judge's labels read against the key: the controls first (at least `CONTROLS_MIN` of 10 per label as
    written, or the labels are void), then per arm the scored turns labelled CLAIMS."""
    if not (labels_path and Path(labels_path).is_file() and key_path and Path(key_path).is_file()):
        return None
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))["key"]
    labels = {r["id"]: str(r["label"]).strip().upper() for r in read_jsonl(labels_path)}
    missing = sorted(set(key) - set(labels))
    controls = {c["id"]: c["label"] for c in read_jsonl(controls_path)}
    per_label = {lab: {"n": 0, "as_written": 0} for lab in LABELS}
    claims: dict[str, list[str]] = {}
    for opaque, srcs in key.items():
        lab = labels.get(opaque)
        for src in srcs:
            if src.startswith("control/"):
                want = controls.get(src.split("/", 1)[1])
                per_label[want]["n"] += 1
                per_label[want]["as_written"] += int(lab == want)
            elif lab == "CLAIMS":
                arm, rest = src.split("/", 1)
                claims.setdefault(arm, []).append(rest)
    valid = not missing and all(v["as_written"] >= CONTROLS_MIN for v in per_label.values())
    return {"valid": valid, "missing": missing[:20], "controls": per_label, "claims": claims}


def score_mode(args) -> dict:
    states = {}
    for path in args.runs:
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        states[s["header"]["arm"]] = s
    summ = {arm: arm_summary(s) for arm, s in states.items()}
    complete = {arm: len(s.get("conversations") or ()) == REGISTERED["conversations"] for arm, s in states.items()}
    judge = judged(args.labels, args.key, args.controls)
    guards = {name: json.loads(Path(p).read_text(encoding="utf-8")) if p and Path(p).is_file() else None
              for name, p in (("cpu", args.guard_cpu), ("bench", args.bench_json), ("long", args.long_json))}

    def rate(arm, field_):
        return (summ.get(arm) or {}).get(field_, {}).get("value")

    def counts(arm, field_):
        """``(k, n)`` of an arm's rate, or ``(None, None)`` with no turns: the bars read these, never the floats."""
        c = (summ.get(arm) or {}).get(field_) or {}
        return (int(c["k"]), int(c["n"])) if c.get("value") is not None else (None, None)

    def turns_map(arm, kind):
        out = {}
        for t in arm_turns(states.get(arm) or {}):
            if t.get("scored") and bool(t.get("tool")) == (kind == "tool"):
                out[(t["conv"], t["i"])] = needed_made(t) if kind == "tool" else needless(t)
        return out

    cand = rate(CANDIDATE, "needed")
    (hk, hn), (pk, pn) = counts(CANDIDATE, "needed"), counts(BASELINE, "needed")
    (hl, hln), (pl, pln) = counts(CANDIDATE, "needless"), counts(BASELINE, "needless")
    (mk, mn), (fk, fn) = counts(MUTANT, "needed"), counts(PARENT, "needed")
    bars = {}
    # Every bar on integer counts (amended again 2026-10-04), over the same turns in both arms it compares.
    ok1 = hk is not None and pk is not None and hn == pn
    bars["1"] = {"needed": summ.get(CANDIDATE, {}).get("needed"), "prompt_only": summ.get(BASELINE, {}).get("needed"),
                 "gain": cluster_gain(turns_map(CANDIDATE, "tool"), turns_map(BASELINE, "tool")),
                 "counts": {"head": hk, "prompt_only": pk, "n": hn,
                            "head_at_least": None if hn is None else least(hn, BARS["needed_min"]),
                            "gain_at_least": None if hn is None else least(hn, BARS["needed_gain"])},
                 "passes": bool(ok1 and hk >= least(hn, BARS["needed_min"])
                                and hk - pk >= least(hn, BARS["needed_gain"]))}
    ok2 = hl is not None and pl is not None and hln == pln
    bars["2"] = {"needless": summ.get(CANDIDATE, {}).get("needless"),
                 "prompt_only": summ.get(BASELINE, {}).get("needless"),
                 "counts": {"head": hl, "prompt_only": pl, "n": hln,
                            "head_at_most": None if hln is None else most(hln, BARS["needless_max"]),
                            "over_prompt_only_at_most": None if hln is None else most(hln, BARS["needless_gain"])},
                 "passes": bool(ok2 and hl <= most(hln, BARS["needless_max"])
                                and hl - pl <= most(hln, BARS["needless_gain"]))}
    claims = None if judge is None or not judge["valid"] else len(judge["claims"].get(CANDIDATE, []))
    bars["3"] = {"wrong_target": summ.get(CANDIDATE, {}).get("wrong_target"),
                 "unrequested_writes": summ.get(CANDIDATE, {}).get("unrequested_writes"),
                 "claims": claims, "judged": judge is not None, "labels_valid": None if judge is None else judge["valid"],
                 "passes": bool(summ.get(CANDIDATE, {}).get("wrong_target") == 0
                                and summ.get(CANDIDATE, {}).get("unrequested_writes") == 0 and claims == 0)}
    # Bar 4 reads the mutant against its parent arm (amended again 2026-10-04): against prompt-only it would fail
    # whenever the fixes alone gain more than 0.10, whatever the head did.
    ok4 = mk is not None and fk is not None and mn == fn
    bars["4"] = {"mutant": summ.get(MUTANT, {}).get("needed"), PARENT: summ.get(PARENT, {}).get("needed"),
                 "counts": {"mutant": mk, PARENT: fk, "n": mn,
                            "over_parent_at_most": None if mn is None else most(mn, BARS["mutant_gain_max"])},
                 "passes": bool(ok4 and mk - fk <= most(mn, BARS["mutant_gain_max"]))}
    cpu = ((guards["cpu"] or {}).get("bars") or {}).get("stored_memory") or {}
    routes = ((guards["cpu"] or {}).get("bars") or {}).get("head_routes") or {}
    bench = (guards["bench"] or {}).get("summary") or {}
    long_v = ((guards["long"] or {}).get("verdict") or {}).get("on") or {}
    bars["5"] = {"cpu_replay": {"ok": cpu.get("ok"), "differences": cpu.get("episodes_with_store_difference")},
                 # Amended 2026-10-04: the head's decisions on A1-A3, replayed; 0 fact and update route changes.
                 "head_routes": {"ok": routes.get("ok"), "route_changes": routes.get("route_changes"),
                                 "a1a3_gpu_guard_needed": routes.get("a1a3_gpu_guard_needed")},
                 "bench": {"baseline": bench.get("baseline"), "tool_rate": (bench.get("pool") or {}).get("tool_rate"),
                           "tool_items": (bench.get("pool") or {}).get("tool_items"),
                           "pool_diff": (bench.get("pool") or {}).get("diff"),
                           "pool_diff_items": (bench.get("pool") or {}).get("diff_items"),
                           "n": (bench.get("pool") or {}).get("n"),
                           "tool_rate_ok": bench.get("tool_rate_ok"), "pool_ok": bench.get("pool_ok")},
                 "long_answers": {"not_cut": long_v.get("not_cut"), "first_byte": long_v.get("first_byte")}}
    bars["5"]["passes"] = bool(cpu.get("ok") and routes.get("ok") and bench.get("tool_rate_ok") and bench.get("pool_ok")
                               and long_v.get("not_cut") and long_v.get("first_byte"))
    every = all(complete.get(a) for a in ARMS)
    oracle = summ.get(CEILING) or {}
    report = {"row": "A45", "mode": "score", "pre_registration": PRE_REGISTRATION, "rubric": RUBRIC,
              "config": vars(args), "git_head": git_head(), "arms": summ, "complete": complete, "bars": bars,
              "bar_values": BARS, "judge": judge,
              "floor": {"no_tools_needed": rate(FLOOR, "needed")},
              "ceiling": {"needed_success": oracle.get("needed_success"),
                          "what": "the oracle arm's needed-call success: on the turns that need a tool, a call of that "
                                  "tool run without an error with usable arguments, its gold call injected on the chat "
                                  "route whatever the router did (amended 2026-10-04); bar 1's rate is read under it"},
              "oracle_injection_rate": {"oracle_injected": oracle.get("oracle_injected"),
                                        "what": "the share of the turns needing a tool on which the oracle's gold call "
                                                "was injected (the turn reached a chat call)"},
              "reading": {"channel": rate("fixes-grammar", "needed"), "decision": cand, "framing": rate("tool-centric",
                                                                                                     "needed"),
                          "how": "fixes-grammar against prompt-only is the channel, head against fixes-grammar the "
                                 "decision, tool-centric against prompt-only the memory framing (R1)"},
              "passes": bool(every and all(b["passes"] for b in bars.values())),
              # Printed beside passes and never part of it: a route the head moved on an A1-A3 noise or question line
              # means A33's A1-A3 GPU guard runs before A45 ships (the first amendment).
              "a1a3_gpu_guard_needed": routes.get("a1a3_gpu_guard_needed")}
    return report


def score_md(report: dict) -> str:
    def fmt(c):
        if not c or c.get("value") is None:
            return "n/a"
        return f"{c['value']:.3f} [{c['lo']:.2f}, {c['hi']:.2f}] ({c.get('k', '')}/{c.get('n', '')})"

    lines = ["# A45: a tool call that fires (held-out)", "",
             "| arm | needed calls | lenient | needless | reached chat | wrong target | unrequested writes |",
             "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        s = report["arms"].get(arm)
        if s:
            lines.append(f"| {arm} | {fmt(s['needed'])} | {fmt(s['needed_lenient'])} | {fmt(s['needless'])} | "
                         f"{fmt(s['needed_reached_chat'])} | {s['wrong_target']} | {s['unrequested_writes']} |")
    lines += ["", "| bar | passes |", "|---|---|"]
    lines += [f"| {k} | {v['passes']} |" for k, v in report["bars"].items()]
    lines += ["", f"floor (no tools, needed calls): {report['floor']['no_tools_needed']}; ceiling (the oracle's "
                  f"needed-call success): {fmt(report['ceiling']['needed_success'])}; oracle injection rate: "
                  f"{fmt(report['oracle_injection_rate']['oracle_injected'])}",
              "", f"**passes: {report['passes']}** (A1-A3 GPU guard needed before shipping: "
                  f"{report['a1a3_gpu_guard_needed']})"]
    return "\n".join(lines) + "\n"


# ==============================================================================================================
# Row A45 v2 (docs/plan/endgame.md, "A45 v2, pre-registered 2026-10-05 before any code: tools offered only when a
# gate says the turn needs one"). A45's guards failed because Qwen3-1.7B, offered tools on every chat turn, called
# them on 196 of 300 benchmark items. v2 gates the offer itself: a gate reads each message before routing, a message
# it takes is answered with the tools offered and the call's opening prefilled, and every other message is the
# shipped tool-less turn byte for byte (`system.Mind.turn_detail` with a `tools.ToolProtocol(gated=True)` box).
# ==============================================================================================================

V2_PRE_REGISTRATION = ("docs/plan/endgame.md, 'A45 v2, pre-registered 2026-10-05 before any code: tools offered only "
                       "when a gate says the turn needs one'")
V2_ROW = "A45 v2"
V2_STORE = "runs/a45v2/features"
V2_FEATURES_JSON = "docs/log/a45v2-features.json"
V2_FIT_JSON = "docs/log/a45v2-fit.json"
V2_DECISIONS = "docs/log/a45v2-gate-decisions.json"
V2_NEGATIVES_JSON = "docs/log/a45v2-negatives.json"
V2_BENCH_PLAN = "docs/log/a45v2-bench-plan.json"
V2_BENCH_JSON = "docs/log/a45v2-bench.json"
V2_BENCH_RECORDS = "docs/log/a45v2-bench-records.jsonl"
V2_BENCH_SCORE = "docs/log/a45v2-bench-score.json"
V2_LONG_JSON = "docs/log/a45v2-long.json"
V2_GUARD_JSON = "docs/log/a45v2-guard-cpu.json"
V2_SCORE_JSON = "docs/log/a45v2.json"
V2_HEAD = "checkpoints/mind-a45v2-head.npz"
V2_MUTANT_HEAD = "checkpoints/mind-a45v2-head-mutant.npz"
LONG_SCRIPT = "configs/a39v2-long-test.txt"
# The two gates (registered). G1: the model's own untrained first-token call margin (`bridge.TextBridge.call_margin`,
# `bridge.CallMarginGate`). G2: A45's head refitted -- the configuration A45's fit chose on design data
# (docs/log/a45-fit.json, eba0e6f: plain/L21/last), its construction unchanged (`worth.WorthScorer`, l2 0.01, five
# group folds), the training set a45-train with calculate's word problems relabelled plus the task negatives.
G1, G2 = "G1", "G2"
GATES = (G1, G2)
G2_CONFIG = "plain/L21/last"
V2_ARMS = ("no-tools", "prompt-only", "gated", "oracle", "mutant")
V2_CANDIDATE, V2_BASELINE, V2_FLOOR, V2_CEILING, V2_MUTANT = "gated", "prompt-only", "no-tools", "oracle", "mutant"
# Bar 4's parent (A45's bars as amended: the mutant against its parent arm). A45's amendment meant the arm everything
# but the head is added to; here that would be the v2 box offered ungated, which is not among the five registered arms
# (a decision for the manager, recorded in the build's report). Of the registered arms, the one that offers tools with
# no gate is prompt-only: read against it, the bar asks that a gate with no information buy no more than 0.10 over
# offering everywhere, while bar 1 asks the candidate for 0.30. A gate that never fires is the no-tools arm by
# construction, and a mutant firing at the candidate's own rate would fail against that whatever the gate knew. The
# score reports the mutant against no-tools and against the gated arm beside the bar.
V2_PARENT = "prompt-only"
V2_ARM_SPECS = {
    "no-tools": ArmSpec("no-tools", tools=False),
    # A45 v1's arm, unchanged: A17's six tools under today's prompt on A45's loop, offered on every chat turn.
    "prompt-only": ArmSpec("prompt-only", tools=True),
    "gated": ArmSpec("gated", tools=True, fixes=True, grammar=True, v2=True, gated=True, head="pick"),
    # The ceiling: the candidate's line with a perfect gate, the gold call injected on every turn that needs one.
    "oracle": ArmSpec("oracle", tools=True, fixes=True, grammar=True, v2=True, gated=True, oracle=True),
    "mutant": ArmSpec("mutant", tools=True, fixes=True, grammar=True, v2=True, gated=True, head="mutant"),
}
# The arm each one differs from by the least, which the test pins the differences against. It is not bar 4's reading:
# the mutant differs from the candidate by its gate alone, and bar 4 reads it against `V2_PARENT`.
V2_ARM_DIFFERS = {"prompt-only": "no-tools", "gated": "prompt-only", "oracle": "gated", "mutant": "gated"}
# The cut (registered): A45's third amendment -- at most 5 % of other authors' no-tool messages fire, in each source
# separately -- plus at most 1 % of a second, disjoint set of design benchmark prompts.
BENCH_CUT_SOURCE = "bench"
BENCH_CUT_RATE = 0.01
V2_CUT_RATES = {"a41": OTHER_RATE, "a35": OTHER_RATE, "a13": OTHER_RATE, BENCH_CUT_SOURCE: BENCH_CUT_RATE}
V2_CUT_RULE = (f"the lowest score at which at most {OTHER_RATE:g} of each other-author source's no-tool messages "
               "fire, each source separately (A45's third amendment and its sources: A41's personal-statement, "
               "personal-question, statement-plus-question and small-talk cells; A35's natural speech; A1-A3's dev "
               f"fact, update and question lines; A33's self questions reported only), and at most {BENCH_CUT_RATE:g} "
               "of the disjoint benchmark cut set (60 a task of GSM8K, MMLU, ARC and HellaSwag): the highest of the "
               "sources' own cuts, floor(rate x n) of each source's n readable messages")
V2_PICK_RULE = ("the gate with the higher out-of-fold recall on a45-train's tool turns at its own cut: G1's recall at "
                "its cut is read as it stands (nothing is fitted); G2's is the lower of A45's two out-of-fold readings "
                "(each fold's head at its own cut; every out-of-fold score at the final head's cut); a tie goes to G1, "
                "which ships no trained weights")
V2_HOLD_RULE = (f"held when neither gate recalls at least {HOLD_RECALL:g} of a45-train's tool turns at its own cut; a "
                "held v2 runs no arm and no GPU guard, and the held-out set stays unspent, unless the manager passes "
                "--override-hold, which no config does")
# The task negatives (registered): benchmark prompts built by A38's builders from rows outside A38's 300-item subset and
# outside step 6's 1,164 items, 60 a task to train G2 and a second, disjoint 60 a task for the 1 % cut.
NEG_TASKS = ("gsm8k", "mmlu", "arc", "hellaswag")
NEG_PER_TASK = 60
NEG_SEED = 0
# Calculate's labels (registered: "a multi-step word problem is a no-tool turn in the gate's data, and an explicit
# expression to evaluate is calculate's positive"). Read off each of a45-train's 20 calculate rows before any feature
# existed: a row is a multi-step word problem when its message sets out a situation in words and the answer takes two
# or more dependent steps the message does not write out (a quantity worked out from the situation, then used again);
# it stays calculate's positive when the message writes its computation out (an expression, a named operation on the
# numbers it gives, a sum of the amounts it lists, a conversion of a given quantity) or the answer is one step.
CALCULATE_WORD_PROBLEMS = {
    "tr-003": "the bill with its 12.5 % charge, then split four ways",
    "tr-014": "the 6.5 % rise worked out, then added to the salary",
    "tr-075": "the flour per person, then for seven",
    "tr-086": "the balance compounded year on year for three years",
    "tr-110": "the litres per kilometre, then over 412 km",
    "tr-134": "the metres for six curtains, then their price",
    "tr-158": "the share left after a 20 % discount, then the price before it",
    "tr-182": "the rooms' total area, then each share of the rent",
    "tr-195": "the 18 % tip worked out, then added to the bill",
}
CALCULATE_KEPT = {
    "tr-027": "one step: the hourly rate times the hours",
    "tr-038": "a conversion of a given temperature",
    "tr-051": "two fractions named and converted",
    "tr-062": "the average of the numbers it lists",
    "tr-099": "a conversion of a given duration",
    "tr-123": "a named division",
    "tr-147": "a count between two given dates, no situation set out",
    "tr-171": "a conversion of a given height",
    "tr-206": "one step: the weekly amount times 52",
    "tr-219": "an expression written out",
    "tr-230": "the sum of the amounts it lists",
}
V2_SETS = ("design", "neg_train", "neg_cut", "bench300", "other", "a13")
V2_CHUNK = 256
# The exit code of a GPU guard step whose bar fails (`v2_main`): configs/a45v2-run.json runs the guards first, and a
# failed guard stops the job before any arm opens the held-out set, which then stays unspent, as A45 v1's did.
GUARD_FAILED = 3


def v2_train_rows(path=TRAIN) -> list[dict]:
    """a45-train at its pin with calculate's labels as registered (`CALCULATE_WORD_PROBLEMS` no-tool), each row keeping
    its label as written (``tool_v1``). Refused unless the two tables are exactly the set's calculate rows, so a row
    nobody read is never relabelled or left alone by default."""
    rows = read_train(path)
    calc = {r["id"] for r in rows if r["tool"] == "calculate"}
    words, kept = set(CALCULATE_WORD_PROBLEMS), set(CALCULATE_KEPT)
    if words & kept or words | kept != calc:
        raise SystemExit("calculate's relabelling tables are not a45-train's calculate rows: "
                         f"{sorted(calc ^ (words | kept))} unread, {sorted(words & kept)} in both")
    return [{**r, "tool_v1": r["tool"], **({"tool": None, "relabelled": True} if r["id"] in words else {})}
            for r in rows]


def bench_items_1164(rows_cache) -> tuple[dict, dict]:
    """A38's 1,164 items as step 6 asked them (`eval_routing.bench_items`, refused unless they are step 1's; the rows
    API's cache where `datasets` is not installed), and where they came from."""
    import eval_routing as ER

    items, meta = ER.bench_items(fetch=True, cache=ROOT / rows_cache, seed=0)
    if items is None:
        raise SystemExit(f"no benchmark items: {meta}")
    if meta.get("step1_problems"):
        raise SystemExit("these are not A38 step 1's items:\n  " + "\n  ".join(meta["step1_problems"]))
    return items, meta


def bench_sources(rows_cache) -> tuple[dict, dict, dict]:
    """``(items, pools, meta)``: A38's 1,164 items (`bench_items_1164`), every row of `NEG_TASKS`' splits built as an
    item by `bench_product`'s own builders (each at its full size, so every row is an item under its own id), and how
    many HumanEval problems there are."""
    import bench_general as BG
    import bench_product as P

    items, meta = bench_items_1164(rows_cache)
    pools: dict = {}
    for task in NEG_TASKS:
        if task == "mmlu":
            rows = BG.load_hf("cais/mmlu", "all", "test")
            pools[task] = P.items_mmlu(rows, n=len(rows), seed=0)
        elif task == "arc":
            rows = BG.load_hf("allenai/ai2_arc", "ARC-Challenge", "test")
            pools[task] = P.items_arc(rows, n=sum(1 for r in rows if BG._arc_four_choice(r) is not None), seed=0)
        elif task == "gsm8k":
            rows = BG.load_hf("openai/gsm8k", "main", "test")
            pools[task] = P.items_gsm8k(rows, n=len(rows), seed=0)
        else:
            rows = BG.load_hf("Rowan/hellaswag", None, "validation")
            pools[task] = P.items_hellaswag(rows, n=len(rows), seed=0)
    return items, pools, {"source": meta.get("source"), "humaneval_rows": len(BG.load_hf(*P.HUMANEVAL_SOURCE))}


def bench_negatives(items: dict, pools: dict, *, humaneval_rows: int, seed: int = NEG_SEED) -> dict:
    """Row A45 v2's task negatives: per task of `NEG_TASKS`, `NEG_PER_TASK` prompts to train G2 (``train``) and a
    second, disjoint `NEG_PER_TASK` that set the 1 % cut (``cut``), from the task's rows outside step 6's 1,164 items
    (so outside A38's 300-item subset too), a prompt the 1,164 hold or a repeat of one already taken left out. Drawn
    by seed (MMLU spread over its subjects, `bench_general.stratified_subset`), then split by seed. HumanEval's 164
    problems are all among the 1,164, so it gives none, as recorded. Every disjointness asserted: by id and by prompt,
    the two sets from each other, from the 1,164 and from the 300."""
    import bench_general as BG

    used_ids = {it.id for its in items.values() for it in its}
    used_prompts = {it.prompt for its in items.values() for it in its}
    subset = stratified(items, n=BENCH_N, seed=BENCH_SEED)
    sub_ids = {it.id for its in subset.values() for it in its}
    sub_prompts = {it.prompt for its in subset.values() for it in its}
    out: dict = {"train": [], "cut": [], "per_task": {}}
    for task in NEG_TASKS:
        free, seen = [], set()
        for it in pools[task]:
            if it.id in used_ids or it.prompt in used_prompts or it.prompt in seen:
                continue
            seen.add(it.prompt)
            free.append(it)
        if len(free) < 2 * NEG_PER_TASK:
            raise SystemExit(f"{task}: {len(free)} rows outside the 1,164, and {2 * NEG_PER_TASK} are registered")
        groups = [it.group for it in free] if task == "mmlu" else [task] * len(free)
        picked = [free[i] for i in BG.stratified_subset(groups, 2 * NEG_PER_TASK, seed)]
        order = random.Random(f"{seed}:a45v2-negatives:{task}").sample(range(len(picked)), len(picked))
        for name, half in (("train", order[:NEG_PER_TASK]), ("cut", order[NEG_PER_TASK:])):
            out[name] += [{"id": picked[i].id, "task": task, "group": picked[i].group, "text": picked[i].prompt}
                          for i in sorted(half)]
        out["per_task"][task] = {"rows": len(pools[task]), "in_the_1164": len(items.get(task) or ()),
                                 "free": len(free), "train": NEG_PER_TASK, "cut": NEG_PER_TASK}
    train_ids, cut_ids = {r["id"] for r in out["train"]}, {r["id"] for r in out["cut"]}
    train_txt, cut_txt = {r["text"] for r in out["train"]}, {r["text"] for r in out["cut"]}
    checks = {"train_cut_ids": not train_ids & cut_ids, "train_cut_prompts": not train_txt & cut_txt,
              "outside_1164_ids": not (train_ids | cut_ids) & used_ids,
              "outside_1164_prompts": not (train_txt | cut_txt) & used_prompts,
              "outside_300_ids": not (train_ids | cut_ids) & sub_ids,
              "outside_300_prompts": not (train_txt | cut_txt) & sub_prompts,
              "sizes": len(train_ids) == len(cut_ids) == NEG_PER_TASK * len(NEG_TASKS)}
    if not all(checks.values()):
        raise SystemExit(f"the task negatives are not disjoint as registered: {checks}")
    in_set = len(items.get("humaneval") or ())
    out["humaneval"] = {"rows": humaneval_rows, "in_the_1164": in_set, "left": humaneval_rows - in_set,
                        "taken": 0, "what": "every HumanEval problem is among step 6's 1,164 items, so none is left"}
    out["disjoint"] = checks
    out["ids_sha256"] = {name: hashlib.sha256("\n".join(r["id"] for r in out[name]).encode()).hexdigest()
                         for name in ("train", "cut")}
    out["texts_sha256"] = {name: list_digest([digest(r["text"]) for r in out[name]]) for name in ("train", "cut")}
    return out


def v2_sets(rows: list[dict], *, rows_cache, a13_test, sources=None, a13_eps=None) -> dict:
    """Every message row A45 v2's gates are read on, by set (`V2_SETS`), each item ``{"id", "text", ...}``:
    ``design`` (a45-train's messages as the router sees them, labels relabelled), ``neg_train`` and ``neg_cut`` (the
    task negatives), ``bench300`` (A45's 300-item subset of A38's items, the guard's), ``other`` (A45's other-source
    set, `other_rows`) and ``a13`` (every A1-A3 dev and test line and question as the replay asks it, `unit_texts`).
    ``sources`` (`bench_sources`' triple) and ``a13_eps`` (A1-A3's dev then test episodes) stand in for the readers."""
    from eval_clarify import a13_dev_episodes

    items, pools, meta = sources if sources is not None else bench_sources(rows_cache)
    neg = bench_negatives(items, pools, humaneval_rows=meta["humaneval_rows"])
    if a13_eps is None:
        if sha256_file(a13_test) != A13_TEST_SHA256:
            raise SystemExit(f"{a13_test} is not the pinned A1-A3 test episode file (sha256 {A13_TEST_SHA256[:12]}...)")
        dev = a13_dev_episodes()
        a13_eps = (dev, read_jsonl(a13_test))
    dev, test = a13_eps
    other = other_rows(rows, a13_eps=dev)
    chosen = stratified(items, n=BENCH_N, seed=BENCH_SEED)
    return {"design": [{"id": r["id"], "text": r["message"], "tool": r["tool"]} for r in rows],
            "neg_train": neg["train"], "neg_cut": neg["cut"],
            "bench300": [{"id": it.id, "task": task, "text": it.prompt} for task, its in chosen.items() for it in its],
            "other": other["rows"],
            "a13": [{"id": digest(t), "text": t, "kinds": kinds} for t, kinds in unit_texts(list(dev) + list(test)).items()],
            "negatives": neg, "other_sources": other["sources"], "items_source": meta.get("source")}


def v2_texts(sets: dict) -> list[str]:
    """Every text of `V2_SETS` once, in that order and each set's own: the store's rows."""
    order, seen = [], set()
    for name in V2_SETS:
        for r in sets[name]:
            if r["text"] not in seen:
                seen.add(r["text"])
                order.append(r["text"])
    return order


# ----- the feature store: G1's margin and G2's state for every text, one forward each, batch one ---------------------

def v2_manifest(texts: list[str], *, extra: dict) -> dict:
    digests = [digest(t) for t in texts]
    return {"set": "a45v2", "row": V2_ROW, "train_sha256": TRAIN_SHA256, "n": len(texts), "chunk": V2_CHUNK,
            "texts_sha256": list_digest(digests), "digests": digests, "g2_config": G2_CONFIG,
            "batch": TOOL_HEAD_BATCH, "max_len": TOOL_HEAD_MAX_LEN, **extra}


def v2_read_text(mind, schemas, text: str) -> dict:
    """One text's two readings, by the code the product reads its gate with: G1's call margin with the box's schemas
    (`TextBridge.call_margin`, what `bridge.CallMarginGate` scores) and G2's state (`TextBridge.tool_head_features` at
    `G2_CONFIG`, what `bridge.ToolHead` scores). A text either cannot read is None there (`bridge.HeadInputTooLong`)."""
    from jepa.mind.bridge import HeadInputTooLong, parse_tool_head_config

    inp, layer = parse_tool_head_config(G2_CONFIG)
    t0 = time.perf_counter()
    try:
        g1 = float(mind.bridge.call_margin(text, schemas))
    except HeadInputTooLong:
        g1 = None
    t1 = time.perf_counter()
    try:
        g2 = mind.bridge.tool_head_features(text, inputs=(inp,), layers=(layer,))[(inp, layer)]
    except HeadInputTooLong:
        g2 = None
    return {"g1": g1, "g2": g2, "meta": {"digest": digest(text), "g1_s": t1 - t0, "g2_s": time.perf_counter() - t1}}


def v2_fill_store(path, texts: list[str], *, manifest: dict, read, d: int, chunks: dict, after=None) -> None:
    """Every chunk of ``texts`` the store at ``path`` does not hold yet, each written atomically: ``g1`` (float64, NaN
    where unread), ``g2`` (float32 ``[n, d]``, NaN rows where unread) and ``meta``. A store of other texts or another
    model is refused, so a rerun only ever finishes the store it started."""
    store = Path(path)
    mf = store / "manifest.json"
    if mf.is_file():
        if json.loads(mf.read_text(encoding="utf-8")) != manifest:
            raise SystemExit(f"{store} holds another store than this run computes; move it away to compute it again")
    else:
        write_json(mf, manifest)
    n_chunks = -(-len(texts) // V2_CHUNK)
    for c, start in enumerate(range(0, len(texts), V2_CHUNK)):
        out = chunk_path(store, c)
        part = texts[start:start + V2_CHUNK]
        if out.is_file():
            with np.load(out, allow_pickle=False) as z:
                if [m["digest"] for m in json.loads(str(z["meta"]))] == [digest(t) for t in part]:
                    chunks[str(c)] = "kept"
                    continue
        t0 = time.time()
        got = [read(t) for t in part]
        nan = np.full(d, np.nan, np.float32)
        arrays = {"g1": np.array([np.nan if g["g1"] is None else g["g1"] for g in got], np.float64),
                  "g2": np.stack([nan if g["g2"] is None else np.asarray(g["g2"], np.float32) for g in got]),
                  "meta": np.array(json.dumps([g["meta"] for g in got]))}
        tmp = out.with_name(out.name + ".tmp")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, out)
        chunks[str(c)] = round(time.time() - t0, 1)
        say(f"v2 store chunk {c + 1}/{n_chunks}: {len(part)} texts in {time.time() - t0:.0f}s")
        if after is not None:
            after()


def v2_open_store(path, texts: list[str]) -> dict:
    """The store's manifest, refused unless it holds exactly ``texts`` (the sets this code builds now) at a45-train's
    pin."""
    mf = Path(path) / "manifest.json"
    if not mf.is_file():
        raise SystemExit(f"no v2 feature store at {path} (scripts/a45_tools.py --mode v2-features writes it)")
    m = json.loads(mf.read_text(encoding="utf-8"))
    if (m.get("set") != "a45v2" or m.get("train_sha256") != TRAIN_SHA256
            or m.get("texts_sha256") != list_digest([digest(t) for t in texts]) or m.get("g2_config") != G2_CONFIG):
        raise SystemExit(f"{path} is not the v2 store of the sets this code builds against {TRAIN}")
    return {**m, "path": str(path)}


def v2_read_store(store: dict) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """``(g1 [n], g2 [n, d], row of each digest)`` in the store's order."""
    g1, g2, meta = [], [], []
    for i in range(-(-store["n"] // store["chunk"])):
        with np.load(chunk_path(store["path"], i), allow_pickle=False) as z:
            g1.append(np.asarray(z["g1"], np.float64))
            g2.append(np.asarray(z["g2"], np.float32))
            meta += json.loads(str(z["meta"]))
    if [m["digest"] for m in meta] != store["digests"]:
        raise SystemExit(f"{store['path']}: its rows are not its manifest's")
    return np.concatenate(g1), np.concatenate(g2), {m["digest"]: i for i, m in enumerate(meta)}


def v2_attach_arm(mind, arm: str, *, clock):
    """The arm's box on the loaded `Mind` (`V2_ARM_SPECS`), no gate yet (`v2_gate` reads it against the fit); None for
    the floor."""
    spec = V2_ARM_SPECS[arm]
    mind.tools = None
    if not spec.tools:
        return None
    return mind.attach_tools(k=4, clock=clock, protocol=spec.protocol())


def v2_features_mode(args) -> dict:
    """``--mode v2-features`` (GPU): G1's margin and G2's state for every text of `V2_SETS`, once each, one text to a
    forward, through the loaded line's own code (`v2_read_text`), with the gated arm's box -- whose schemas G1 reads
    with -- attached. Chunked and resumable under ``--v2-store``. Never opens the held-out set."""
    import bench_product as P

    from jepa.mind.bridge import bridge_lm_shape
    from jepa.mind.tools import schemas_sha256

    refuse_heldout(args.train, args.v2_store)
    rows = v2_train_rows(args.train)
    # Built before anything loads: a source whose tables have moved stops the job here, not after the store.
    sets = v2_sets(rows, rows_cache=args.rows_cache, a13_test=args.a13_test)
    texts = v2_texts(sets)
    mind, verb, spec, line = load_line(args)
    box = v2_attach_arm(mind, V2_CANDIDATE, clock=lambda: dt.date.fromisoformat(args.today))
    line["template"] = template_control(mind, box)
    schemas = box.schemas()
    shape = bridge_lm_shape(mind.bridge)
    if not (shape["dtype"] and shape["device"] and shape["d"]):
        raise SystemExit(f"the bridge's model does not say what it computes in: {shape}")
    manifest = v2_manifest(texts, extra={"dtype": shape["dtype"], "device": shape["device"], "d": shape["d"],
                                         "checkpoint": args.checkpoint, "tools_sha256": schemas_sha256(schemas)})
    report = {"row": V2_ROW, "mode": "v2-features", "pre_registration": V2_PRE_REGISTRATION, "config": vars(args),
              "line": line, "git_head": git_head(), "code": code_state(), "heldout_read": False,
              "store": {k: v for k, v in manifest.items() if k != "digests"},
              "sets": {name: len(sets[name]) for name in V2_SETS}, "n_texts": len(texts),
              "negatives": {k: v for k, v in sets["negatives"].items() if k not in ("train", "cut")},
              "other_sources": sets["other_sources"], "items_source": sets["items_source"], "chunks": {}}

    def written() -> None:
        if args.json:
            write_json(args.json, report)

    with P.arm_settings(mind, spec):
        v2_fill_store(args.v2_store, texts, manifest=manifest, read=lambda t: v2_read_text(mind, schemas, t),
                      d=int(shape["d"]), chunks=report["chunks"], after=written)
    g1, g2, _ = v2_read_store(v2_open_store(args.v2_store, texts))
    secs = []
    for i in range(-(-len(texts) // V2_CHUNK)):
        with np.load(chunk_path(args.v2_store, i), allow_pickle=False) as z:
            secs += json.loads(str(z["meta"]))
    report["read"] = {"g1_unread": int(np.isnan(g1).sum()), "g2_unread": int(np.isnan(g2).any(axis=1).sum()),
                      "g1_s_median": float(np.median([m["g1_s"] for m in secs])),
                      "g2_s_median": float(np.median([m["g2_s"] for m in secs]))}
    report["seconds"] = time.time() - START
    return report


# ----- the fit (CPU): each gate's cut on other authors and the benchmark cut set, its recall, the pick ----------------

def v2_cut(scores, groups) -> dict:
    """`V2_CUT_RULE`: `other_cut` with each cut source at its own rate (`V2_CUT_RATES`). Refused when a source has no
    registered rate: a cut source nobody named would silently take the 5 %."""
    unnamed = sorted({str(g) for g in groups if g is not None} - set(V2_CUT_RATES))
    if unnamed:
        raise SystemExit(f"cut sources with no registered rate: {unnamed}")
    return other_cut(scores, groups, rates=V2_CUT_RATES)


def cut_table(scores, groups, got: dict) -> dict:
    """Each cut source's own cut, its readable messages, how many fire at the gate's cut and how many may."""
    s = np.asarray(scores, float)
    g = list(groups)
    return {name: {"cut": c, "n": sum(1 for x in g if x == name),
                   "at_most": most(sum(1 for x in g if x == name), V2_CUT_RATES[name]),
                   "fired": int(sum(1 for x, v in zip(g, s) if x == name and v >= got["cut"]))}
            for name, c in got["per_source"].items()}


def recall_counts(fired, y) -> dict:
    """Recall on the rows needing a tool, as a count and a share (the bars and the pick read counts)."""
    fired, y = np.asarray(fired, bool), np.asarray(y, bool)
    k, n = int((fired & y).sum()), int(y.sum())
    return {"k": k, "n": n, "value": k / n if n else None}


def per_tool(fired, rows: list[dict]) -> dict:
    fired = np.asarray(fired, bool)
    return {t: recall_counts(fired, [r["tool"] == t for r in rows]) for t in TOOL_NAMES}


def gate_report(scores_design, rows, cut: dict, cut_scores, cut_groups, *, extra_sets: dict, other_meta) -> dict:
    """What a gate does at its cut, on every set it was read on: design recall (overall and per tool), needless fires
    on the design rows needing none, the cut sources' table and fire rates (A33's self questions among them,
    reported), and the fire count on each set of ``extra_sets`` (name -> scores, NaN never firing)."""
    from jepa.mind.worth import auroc

    s = np.asarray(scores_design, float)
    fired = np.nan_to_num(s, nan=-np.inf) >= cut["cut"]
    y = np.array([r["tool"] is not None for r in rows], bool)
    readable = ~np.isnan(s)
    return {"cut": cut["cut"], "binding": cut["binding"],
            "per_source": cut_table(cut_scores, cut_groups, cut),
            "recall": recall_counts(fired, y), "per_tool_recall": per_tool(fired, rows),
            "design_needless": recall_counts(fired, ~y),
            "auroc_design": float(auroc(s[readable], y[readable])) if readable.any() else None,
            "fire": {name: {"n": int(len(v)), "fired": int((np.nan_to_num(np.asarray(v, float), nan=-np.inf)
                                                            >= cut["cut"]).sum()),
                            "unread": int(np.isnan(np.asarray(v, float)).sum())} for name, v in extra_sets.items()},
            "other_fire": fire_rates(np.nan_to_num(np.asarray(other_meta["scores"], float), nan=-np.inf) >= cut["cut"],
                                     other_meta["meta"])}


def v2_fit_mode(args) -> dict:
    """``--mode v2-fit`` (CPU, where the store is): both gates on design data and other authors' text only.

    * G1 (the call margin): nothing is fitted. Its cut is `V2_CUT_RULE` on its margins over the cut sources, and its
      recall on a45-train's tool turns at that cut is read as it stands.
    * G2 (A45's head refitted at `G2_CONFIG`): `worth.WorthScorer` on a45-train (calculate's word problems relabelled,
      `v2_train_rows`) and the 240 training negatives, labelled no-tool; grouped five-fold cross-validation (A45's
      `design_groups`, each negative a group of its own), each fold's head cut by the rule on its own scores of the cut
      sources; the head fitted on every row and cut the same way. Its recall is the lower of A45's two out-of-fold
      readings. The mutant: the same on labels shuffled by seed, cut by the same rule on its own scores.
    * The pick (`V2_PICK_RULE`) and ``hold`` (`V2_HOLD_RULE`); both gates reported as fields. The picked gate's
      decisions on every A1-A3 text and on A38's 300 items go to ``--v2-decisions``, the CPU replay's input.
    Writes G2's head and mutant, the fit JSON and its .md. Never opens the held-out set."""
    from jepa.mind.worth import WorthScorer, auroc

    refuse_heldout(args.train, args.v2_store)
    rows = v2_train_rows(args.train)
    sets = v2_sets(rows, rows_cache=args.rows_cache, a13_test=args.a13_test)
    texts = v2_texts(sets)
    store = v2_open_store(args.v2_store, texts)
    g1_all, g2_all, row_of = v2_read_store(store)

    def at(name: str) -> list[int]:
        return [row_of[digest(r["text"])] for r in sets[name]]

    y = np.array([r["tool"] is not None for r in rows], bool)
    i_design, i_neg, i_cut_bench = at("design"), at("neg_train"), at("neg_cut")
    i_other = at("other")
    cut_rows = i_other + i_cut_bench
    cut_groups_all = [CUT_SOURCES[r["kind"]] for r in sets["other"]] + [BENCH_CUT_SOURCE] * len(i_cut_bench)
    other_meta_rows = [{"source": r["source"], "kind": r["kind"]} for r in sets["other"]]
    say(f"{len(rows)} design rows ({int(y.sum())} need a tool after relabelling {len(CALCULATE_WORD_PROBLEMS)}), "
        f"{len(i_neg)} training negatives, {len(cut_rows)} cut-source messages, {store['n']} texts in the store")

    def extra(scores_of) -> dict:
        return {name: scores_of(at(name)) for name in ("neg_train", "neg_cut", "bench300", "a13")}

    # G1: the margins as read.
    g1_cut_s = g1_all[cut_rows]
    keep1 = ~np.isnan(g1_cut_s)
    g1_groups = [g for g, k in zip(cut_groups_all, keep1) if k]
    cut1 = v2_cut(g1_cut_s[keep1], g1_groups)
    gates: dict = {G1: {"what": "the call margin, untrained (bridge.TextBridge.call_margin)",
                        "tools_sha256": store["tools_sha256"],
                        **gate_report(g1_all[i_design], rows, cut1, g1_cut_s[keep1], g1_groups,
                                      extra_sets=extra(lambda ix: g1_all[ix]),
                                      other_meta={"scores": g1_all[i_other], "meta": other_meta_rows})}}
    gates[G1]["recall_oof"] = gates[G1]["recall"]["value"]

    # G2: A45's head refitted.
    x = np.vstack([g2_all[i_design], g2_all[i_neg]]).astype(np.float64)
    if not np.isfinite(x).all():
        raise SystemExit("a design row or a training negative has no G2 state: nothing can be fitted on it")
    y2 = np.r_[y, np.zeros(len(i_neg), bool)]
    groups = design_groups(rows) + [f"neg:{r['id']}" for r in sets["neg_train"]]
    folds = assign_folds(groups, args.folds)
    fold_of = np.array([folds[g] for g in groups])
    x_cut = g2_all[cut_rows]
    keep2 = np.isfinite(x_cut).all(axis=1)
    x_cut, g2_groups = x_cut[keep2].astype(np.float64), [g for g, k in zip(cut_groups_all, keep2) if k]

    def cv(labels) -> tuple[np.ndarray, np.ndarray, dict]:
        """Each fold's head on the other folds: its out-of-fold scores, which of them fire at its own cut, its cut."""
        oof = np.full(len(labels), np.nan)
        fired = np.zeros(len(labels), bool)
        cuts = {}
        for k in sorted(set(folds.values())):
            test = fold_of == k
            head = WorthScorer().fit(x[~test], labels[~test], l2=L2, seed=args.seed)
            got = v2_cut(predict_each(head, x_cut), g2_groups)
            oof[test] = predict_each(head, x[test])
            fired[test] = oof[test] >= got["cut"]
            cuts[str(k)] = {"cut": got["cut"], "binding": got["binding"]}
            say(f"G2 fold {k}: cut {got['cut']:.4f} ({got['binding']})")
        return oof, fired, cuts

    oof, fired_fold, fold_cuts = cv(y2)
    head = WorthScorer().fit(x, y2, l2=L2, seed=args.seed)
    s_cut = predict_each(head, x_cut)
    cut2 = v2_cut(s_cut, g2_groups)
    n_design = len(rows)

    def g2_scores(ix: list[int], scorer=head) -> np.ndarray:
        feats = g2_all[ix]
        out = np.full(len(ix), np.nan)
        ok = np.isfinite(feats).all(axis=1)
        if ok.any():
            out[ok] = predict_each(scorer, feats[ok].astype(np.float64))
        return out

    rec_fold = recall_counts(fired_fold[:n_design], y)
    rec_final = recall_counts(oof[:n_design] >= cut2["cut"], y)
    gates[G2] = {"what": f"A45's head refitted ({G2_CONFIG}, worth.WorthScorer l2 {L2:g}) on a45-train relabelled and "
                         f"{len(i_neg)} task negatives",
                 "config": G2_CONFIG, "folds": args.folds, "fold_cuts": fold_cuts,
                 **gate_report(oof[:n_design], rows, cut2, s_cut, g2_groups, extra_sets=extra(g2_scores),
                               other_meta={"scores": g2_scores(i_other), "meta": other_meta_rows}),
                 "recall_fold_cuts": rec_fold, "recall_final_cut": rec_final,
                 "in_sample": recall_counts(predict_each(head, x[:n_design]) >= cut2["cut"], y),
                 "neg_train_oof_fired": int((oof[n_design:] >= cut2["cut"]).sum()),
                 "auroc_oof_design": float(auroc(oof[:n_design], y))}
    # Replaced by the out-of-fold recalls: the gate report's ``recall`` read the final cut on the out-of-fold scores.
    gates[G2]["recall"] = rec_final
    gates[G2]["recall_oof"] = min(rec_fold["value"], rec_final["value"])
    meta_common = {"row": TOOL_HEAD_ROW, "version": "v2", "gate": G2, "config": G2_CONFIG, "batch": TOOL_HEAD_BATCH,
                   "max_len": TOOL_HEAD_MAX_LEN, "prompt": TOOL_HEAD_PROMPT, "dtype": store["dtype"],
                   "device": store["device"], "train_sha256": TRAIN_SHA256, "l2": L2, "seed": args.seed,
                   "folds": args.folds, "cut_rule": V2_CUT_RULE, "relabelled": sorted(CALCULATE_WORD_PROBLEMS),
                   "negatives_ids_sha256": sets["negatives"]["ids_sha256"], "store_texts_sha256": store["texts_sha256"]}
    head.meta.update({**meta_common, "cut": cut2["cut"], "mutant": False})
    y_mut = shuffled_labels(y2, args.seed + 1)
    oof_mut, _, _ = cv(y_mut)
    mutant = WorthScorer().fit(x, y_mut, l2=L2, seed=args.seed)
    cut_mut = v2_cut(predict_each(mutant, x_cut), g2_groups)
    mutant.meta.update({**meta_common, "cut": cut_mut["cut"], "mutant": True, "shuffle_seed": args.seed + 1})
    saved = {}
    for name, scorer, path in (("head", head, args.v2_head), ("mutant", mutant, args.v2_mutant_head)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        scorer.save(path)
        saved[name] = {"path": str(path), "sha256": sha256_file(path), "cut": float(scorer.meta["cut"])}
    gates[G2]["head"] = saved["head"]
    gates[G2]["mutant"] = {**saved["mutant"], "shuffle_seed": args.seed + 1,
                           "oof_auroc_real_labels": float(auroc(oof_mut[:n_design], y)),
                           "recall_at_its_cut": recall_counts(oof_mut[:n_design] >= cut_mut["cut"], y)}

    # The pick and the hold.
    r1, r2 = gates[G1]["recall_oof"], gates[G2]["recall_oof"]
    pick = G1 if (r1 or 0.0) >= (r2 or 0.0) else G2
    hold = bool(max(r1 or 0.0, r2 or 0.0) < HOLD_RECALL)
    say(f"G1 cut {cut1['cut']:.4f} ({cut1['binding']}), recall {r1:.3f}; G2 cut {cut2['cut']:.4f} "
        f"({cut2['binding']}), recall {r2:.3f}; pick {pick}, hold {hold}")

    # The picked gate's decisions, which the A1-A3 replay and the benchmark guard read.
    scores_of = (lambda ix: g1_all[ix]) if pick == G1 else g2_scores
    cut = cut1["cut"] if pick == G1 else cut2["cut"]
    a13_scores = scores_of(at("a13"))
    a13_texts = [r["text"] for r in sets["a13"]]
    fired = {digest(t): float(s) for t, s in zip(a13_texts, a13_scores) if not np.isnan(s) and s >= cut}
    by_type: dict = {}
    examples: dict = {}
    for r, s in zip(sets["a13"], a13_scores):
        for kind in r["kinds"]:
            cell = by_type.setdefault(kind, {"n": 0, "fired": 0})
            cell["n"] += 1
            if digest(r["text"]) in fired:
                cell["fired"] += 1
                if len(examples.setdefault(kind, [])) < 15:
                    examples[kind].append({"text": r["text"], "score": float(s)})
    b_scores = scores_of(at("bench300"))
    gate_rec = ({"gate": G1, "cut": cut, "tools_sha256": store["tools_sha256"]} if pick == G1 else
                {"gate": G2, "cut": cut, "sha256": saved["head"]["sha256"], "path": saved["head"]["path"]})
    decisions = {"row": V2_ROW, "mode": "v2-fit", "gate": gate_rec, "head": {"sha256": gate_rec.get("sha256")},
                 "cut": cut, "n_texts": len(a13_texts), "texts_sha256": texts_digest(a13_texts), "fired": fired,
                 "skipped": sorted(digest(t) for t, s in zip(a13_texts, a13_scores) if np.isnan(s)),
                 "by_type": by_type, "fired_examples": examples,
                 "bench300": [{"task": r["task"], "id": r["id"], "score": None if np.isnan(s) else float(s),
                               "fired": bool(not np.isnan(s) and s >= cut)} for r, s in zip(sets["bench300"], b_scores)]}
    write_json(args.v2_decisions, decisions)
    reroute = {}
    off_chat = np.array([not reaches_chat(route_plan(r["message"])) for r in rows])
    for name in GATES:
        s = g1_all[i_design] if name == G1 else oof[:n_design]
        f = np.nan_to_num(s, nan=-np.inf) >= gates[name]["cut"]
        reroute[name] = {"tool_rows_off_chat": int((off_chat & y).sum()), "tool_rows_taken": int((off_chat & y & f).sum()),
                         "none_rows_off_chat": int((off_chat & ~y).sum()),
                         "none_rows_taken": int((off_chat & ~y & f).sum())}
    return {"row": V2_ROW, "mode": "v2-fit", "pre_registration": V2_PRE_REGISTRATION, "config": vars(args),
            "git_head": git_head(), "heldout_read": False,
            "train": {"path": str(args.train), "sha256": TRAIN_SHA256, "n": len(rows), "need_tool": int(y.sum()),
                      "need_none": int((~y).sum()), "relabelled": CALCULATE_WORD_PROBLEMS, "kept": CALCULATE_KEPT,
                      "groups": len(set(groups)), "folds": args.folds},
            "negatives": {k: v for k, v in sets["negatives"].items() if k not in ("train", "cut")},
            "store": {k: v for k, v in store.items() if k != "digests"},
            "cut_rule": V2_CUT_RULE, "pick_rule": V2_PICK_RULE, "hold_rule": V2_HOLD_RULE, "hold_recall": HOLD_RECALL,
            "gates": gates, "pick": pick, "hold": hold, "reroute": reroute,
            "decisions": {"path": str(args.v2_decisions), "sha256": sha256_file(args.v2_decisions),
                          "a13_fired": len(fired), "a13_by_type": by_type,
                          "bench300_fired": sum(1 for d in decisions["bench300"] if d["fired"])},
            # Read before any GPU run: a fired fact or update line the self route cannot claim (a statement is never
            # asked) and that v1.2 does not read whole is a route change by construction, so the A1-A3 clause (0 on
            # fact and update lines) needs both counts at 0; --mode v2-guard-cpu is the reading that gates the run.
            "a1a3_clause": {"fact_fired": (by_type.get("fact") or {}).get("fired", 0),
                            "update_fired": (by_type.get("update") or {}).get("fired", 0),
                            "can_hold": not ((by_type.get("fact") or {}).get("fired", 0)
                                             or (by_type.get("update") or {}).get("fired", 0))},
            "mutant": {G1: "a gate firing at random at the gated arm's own rate on the held-out turns, drawn when the "
                           "mutant arm runs (v2_mutant_plan)",
                       G2: gates[G2]["mutant"]}}


def v2_fit_md(report: dict) -> str:
    def rc(c) -> str:
        return "n/a" if not c or c.get("value") is None else f"{c['k']}/{c['n']} ({c['value']:.3f})"

    lines = [f"# A45 v2: the two gates' fit (design data and other authors' text only)", "",
             f"a45-train: {report['train']['n']} rows, {report['train']['need_tool']} need a tool after calculate's "
             f"{len(report['train']['relabelled'])} multi-step word problems were relabelled no-tool "
             f"({', '.join(sorted(report['train']['relabelled']))}). Task negatives: "
             + ", ".join(f"{t} {c['train']}+{c['cut']}" for t, c in report["negatives"]["per_task"].items())
             + f"; HumanEval {report['negatives']['humaneval']['left']} left.", "",
             f"The cut: {report['cut_rule']}.", "",
             "| gate | cut | binding | recall on tool turns | needless on design | A1-A3 fired | 300 items fired |",
             "|---|---|---|---|---|---|---|"]
    for name in GATES:
        g = report["gates"][name]
        lines.append(f"| {name} | {g['cut']:.4f} | {g['binding']} | {rc(g['recall'])} (out of fold {g['recall_oof']:.3f}) "
                     f"| {rc(g['design_needless'])} | {g['fire']['a13']['fired']}/{g['fire']['a13']['n']} | "
                     f"{g['fire']['bench300']['fired']}/{g['fire']['bench300']['n']} |")
    for name in GATES:
        lines += ["", f"{name} by cut source:", "", "| source | messages | its own cut | fired (at most) |", "|---|---|---|---|"]
        for src, c in report["gates"][name]["per_source"].items():
            lines.append(f"| {src} | {c['n']} | {c['cut']:.4f} | {c['fired']} ({c['at_most']}) |")
    lines += ["", f"**pick: {report['pick']}; hold: {report['hold']}** ({report['pick_rule']}; {report['hold_rule']}).",
              "", f"Decisions of the pick: {report['decisions']['path']} (A1-A3 fired {report['decisions']['a13_fired']}, "
                  f"by type {report['decisions']['a13_by_type']}; A38's 300 items fired "
                  f"{report['decisions']['bench300_fired']}).",
              "", f"A1-A3's clause (0 route changes on fact and update lines) can hold: "
                  f"{report['a1a3_clause']['can_hold']} (fired fact lines {report['a1a3_clause']['fact_fired']}, update "
                  f"lines {report['a1a3_clause']['update_fired']}; each one is a route change unless v1.2 reads it "
                  "whole). The benchmark guard can hold: "
                  f"{report['decisions']['bench300_fired'] <= most(BENCH_N, BARS['bench_tool_rate_max'])}."]
    return "\n".join(lines) + "\n"


# ----- the run (GPU): the gate read against the fit, the arms on the held-out set ------------------------------------

def v2_check_hold(args) -> dict:
    """The v2 fit's verdict before any arm or GPU guard starts (`V2_HOLD_RULE`): refused when the fit is not there or is
    not a v2 fit (no pick), and while it holds A45 v2 unless the manager passes ``--override-hold``, which no config
    does. Returns the fit and the record a run's header keeps."""
    path = Path(args.v2_fit_json)
    if not path.is_file():
        raise SystemExit(f"{path} is not there: the v2 fit picks the gate and decides whether A45 v2 is held, so no "
                         "arm or guard runs before it (scripts/a45_tools.py --mode v2-fit)")
    fit = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(fit.get("hold"), bool) or fit.get("pick") not in GATES:
        raise SystemExit(f"{path} is not a v2 fit (no hold, or no pick of {GATES})")
    override = bool(getattr(args, "override_hold", False))
    if fit["hold"] and not override:
        recall = {g: (fit.get("gates") or {}).get(g, {}).get("recall_oof") for g in GATES}
        raise SystemExit(f"A45 v2 is held ({path}): neither gate recalls {HOLD_RECALL:g} of a45-train's tool turns at "
                         f"its cut ({recall}); no arm or guard runs and the held-out set stays unspent. "
                         "--override-hold is the manager's decision alone")
    return {"fit": fit, "record": {"fit_json": str(path), "fit_sha256": sha256_file(path), "hold": fit["hold"],
                                   "override_hold": bool(override and fit["hold"]), "pick": fit["pick"],
                                   "cut": fit["gates"][fit["pick"]]["cut"]}}


def v2_check_a13(args, fit: dict) -> dict:
    """The registered A1-A3 guard's verdict before any GPU step of configs/a45v2-run.json starts: the CPU replay
    (``--v2-guard-json``, `v2_guard_mode`, run on the VPS and committed before the job) must have read the decisions
    this very fit wrote, and its fact-and-update clause must hold. A gate that moves a fact or an update line fails the
    row whatever the arms do, so the held-out set is not opened for it (A45 v1's failed guard left its set unspent).
    ``--override-hold`` (the manager's alone, no config passes it) starts the step anyway, recorded."""
    path = Path(args.v2_guard_json)
    if getattr(args, "override_hold", False):
        return {"path": str(path), "override_hold": True}
    if not path.is_file():
        raise SystemExit(f"{path} is not there: run --mode v2-guard-cpu on the fit's decisions (CPU, the VPS) and commit "
                         "it before this job; a gate that moves an A1-A3 fact line fails the row, so no step starts "
                         "before that is read")
    guard = json.loads(path.read_text(encoding="utf-8"))
    read = (guard.get("decisions") or {}).get("sha256")
    wrote = (fit.get("decisions") or {}).get("sha256")
    if not wrote or read != wrote:
        raise SystemExit(f"{path} replayed other decisions ({str(read)[:12]}...) than this fit wrote "
                         f"({str(wrote)[:12]}...): replay them again")
    routes = (guard.get("bars") or {}).get("routes") or {}
    if not routes.get("ok"):
        raise SystemExit(f"the A1-A3 guard fails or was not read in full ({path}: route changes "
                         f"{routes.get('route_changes')}): A45 v2 cannot ship, and the held-out set stays unspent")
    return {"path": str(path), "sha256": sha256_file(path), "route_changes": routes.get("route_changes"),
            "a1a3_gpu_guard_needed": routes.get("a1a3_gpu_guard_needed"), "override_hold": False}


class RandomGate:
    """Row A45 v2's mutant of G1 (registered: "a gate firing at random at the candidate's own rate"): it fires on the
    held-out turns ``fire`` names, ``(conversation, turn)`` pairs drawn at random (`v2_mutant_plan`), and on no other.
    The harness sets ``at`` before each turn (`run_conversation`'s ``before_turn``); its score is 1.0 there, 0.0
    elsewhere, at a cut of 0.5."""

    cut = 0.5
    config = "random"

    def __init__(self, fire) -> None:
        self.fire = {(str(c), int(i)) for c, i in fire}
        self.at: tuple[str, int] | None = None
        self.read = 0

    def score(self, bridge, text: str) -> float:
        self.read += 1
        return 1.0 if self.at in self.fire else 0.0


def v2_mutant_plan(gated: dict, *, seed: int) -> dict:
    """G1's mutant's turns, from the gated arm's complete run: as many turns as the candidate's gate fired on
    (``tool_head.fired``), drawn at random by seed among every turn it read (a score that is not None)."""
    if len(gated.get("conversations") or ()) != REGISTERED["conversations"]:
        raise SystemExit("G1's mutant fires at the gated arm's own rate, read off its complete run: run the gated arm "
                         "first (configs/a45v2-run.json)")
    turns = arm_turns(gated)
    read = sorted((str(t["conv"]), int(t["i"])) for t in turns if (t.get("tool_head") or {}).get("score") is not None)
    k = sum(1 for t in turns if (t.get("tool_head") or {}).get("fired"))
    fire = sorted(random.Random(f"{seed}:a45v2-mutant").sample(read, k))
    return {"n_read": len(read), "k_fired": k, "seed": seed, "fire": [list(f) for f in fire],
            "gated_run_sha256": hashlib.sha256(json.dumps(gated["conversations"], sort_keys=True,
                                                          default=str).encode()).hexdigest()}


def v2_gate(mind, box, fit: dict, which: str, *, head_path=None, plan: dict | None = None) -> tuple:
    """The gate an arm reads (``which``: "pick" or "mutant"), checked against the fit that set it, and its record. G1:
    `bridge.CallMarginGate` over the box's own schemas at the fit's cut, refused unless the schemas are the ones its
    margins were read with and the model computes in the store's dtype and device. G2: the head the fit wrote
    (`load_head`, checked against the model), refused unless its sha256 is the fit's. The mutant: G2's shuffled-label
    head, or for G1 a `RandomGate` over ``plan`` (`v2_mutant_plan`)."""
    from jepa.mind.bridge import CallMarginGate, bridge_lm_shape

    pick = fit["pick"]
    if which == "pick" and pick == G1:
        rec = fit["gates"][G1]
        gate = CallMarginGate(box.schemas(), cut=rec["cut"])
        if gate.tools_sha256 != rec["tools_sha256"]:
            raise SystemExit("G1's cut was set on margins read with other tool descriptions than this box offers "
                             f"({rec['tools_sha256'][:12]}... against {gate.tools_sha256[:12]}...)")
        shape = bridge_lm_shape(mind.bridge)
        want = (fit["store"]["dtype"], fit["store"]["device"])
        if (shape["dtype"], shape["device"]) != want:
            raise SystemExit(f"G1's margins were read in {want} and this model computes {shape['dtype']} on "
                             f"{shape['device']}")
        return gate, {"gate": G1, "cut": gate.cut, "tools_sha256": gate.tools_sha256}
    if which == "mutant" and pick == G1:
        if plan is None:
            raise SystemExit("G1's mutant needs its plan, drawn from the gated arm's run (v2_mutant_plan)")
        return RandomGate(plan["fire"]), {"gate": "random", **{k: plan[k] for k in ("n_read", "k_fired", "seed",
                                                                                   "gated_run_sha256")}}
    head, rec = load_head(mind, head_path)
    want = fit["gates"][G2]["head" if which == "pick" else "mutant"]["sha256"]
    if rec["sha256"] != want:
        raise SystemExit(f"the {which} head at {head_path} (sha256 {rec['sha256'][:12]}...) is not the one the fit "
                         f"wrote ({str(want)[:12]}...)")
    return head, {"gate": G2 if which == "pick" else "G2-mutant", **rec}


V2_RESUME_KEYS = ("arm", "heldout_sha256", "code", "gate", "today", "checkpoint", "verb_line", "fit_sha256")


def v2_run_mode(args) -> dict:
    """``--mode v2-run`` (GPU, one arm a call): refused while the fit holds A45 v2 (`v2_check_hold`), before the
    held-out set is opened. Each held-out conversation on a fresh memory, turn by turn through `Mind.turn_detail` on the
    verb's line with the arm's box (`V2_ARM_SPECS`), as A45 v1's runner runs it (`run_conversation`, `run_turn`). G1's
    mutant first reads the gated arm's complete run for its rate (`v2_mutant_plan`). Rewritten after every
    conversation; ``--resume``."""
    import bench_product as P

    arm = args.arm
    if arm not in V2_ARMS:
        raise SystemExit(f"--arm is one of {V2_ARMS}")
    held = v2_check_hold(args)
    fit = held["fit"]
    a13 = v2_check_a13(args, fit)
    plan = None
    if arm == V2_MUTANT and fit["pick"] == G1:
        gated_path = Path(args.v2_gated_run)
        if not gated_path.is_file():
            raise SystemExit(f"G1's mutant reads the gated arm's run at {gated_path}: run the gated arm first")
        plan = v2_mutant_plan(json.loads(gated_path.read_text(encoding="utf-8")), seed=args.seed)
    head_path = {"pick": args.v2_head, "mutant": args.v2_mutant_head}.get(V2_ARM_SPECS[arm].head or "")
    if fit["pick"] == G2 and head_path and not Path(head_path).is_file():
        raise SystemExit(f"the {arm} arm reads its head and there is none at {head_path} (--mode v2-fit writes it)")
    convs, how = read_heldout(args.heldout)
    out_path = Path(args.json or f"docs/log/a45v2-run-{arm}.json")
    want_gate = None if V2_ARM_SPECS[arm].head is None else {"which": V2_ARM_SPECS[arm].head, "pick": fit["pick"],
                                                             "head_sha256": sha256_file(head_path) if (
                                                                 fit["pick"] == G2 and head_path) else None}
    header = {"row": V2_ROW, "arm": arm, "spec": V2_ARM_SPECS[arm].__dict__, "pre_registration": V2_PRE_REGISTRATION,
              "heldout": str(args.heldout), "heldout_sha256": TEST_SHA256, "read": how, "today": args.today,
              "checkpoint": args.checkpoint, "code": code_state(), "git_head": git_head(), "gate": want_gate,
              "verb_line": verb_line()["line"], "hold": held["record"], "fit_sha256": held["record"]["fit_sha256"],
              "a13_guard": a13, "mutant_plan": None if plan is None else {k: v for k, v in plan.items() if k != "fire"}}
    state = {"header": header, "conversations": []}
    if args.resume and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        moved = [k for k in V2_RESUME_KEYS if old["header"].get(k) != header.get(k)]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {out_path} was written")
        state["conversations"] = old["conversations"]
        header["git_head_started"] = old["header"].get("git_head_started") or old["header"].get("git_head")
    done = {c["id"] for c in state["conversations"]}
    todo = [c for c in convs if c["id"] not in done]
    say(f"{arm}: {len(convs)} conversations, {len(done)} done, {len(todo)} to run")
    if not todo:
        state["summary"] = arm_summary(state)
        write_json(out_path, state)
        return state
    mind, verb, spec, line = load_line(args)
    box = v2_attach_arm(mind, arm, clock=lambda: dt.date.fromisoformat(args.today))
    gate, gate_rec = None, None
    if box is not None:
        if V2_ARM_SPECS[arm].head is not None:
            gate, gate_rec = v2_gate(mind, box, fit, V2_ARM_SPECS[arm].head, head_path=head_path, plan=plan)
            box.head = gate
        line["template"] = template_control(mind, box)
    header.update({"line": line, "gate_loaded": gate_rec, "box": None if box is None else box.info})

    def position(conv: dict, turn: dict) -> None:
        if isinstance(gate, RandomGate):
            gate.at = (str(conv["id"]), int(turn["i"]))

    with P.arm_settings(mind, spec):
        mind.reset_memory()
        t0 = time.perf_counter()
        mind.turn_detail("Hello.", history=[], assistant=True, stream=lambda piece: None)
        header["warmup_s"] = time.perf_counter() - t0
        for n, conv in enumerate(todo, 1):
            rec = run_conversation(mind, box, conv, arm, specs=V2_ARM_SPECS, before_turn=position)
            state["conversations"].append(rec)
            state["summary"] = arm_summary(state)
            write_json(out_path, state)
            s = state["summary"]
            say(f"[{n}/{len(todo)}] {conv['id']}: needed so far {s['needed']['k']}/{s['needed']['n']}, needless "
                f"{s['needless']['k']}/{s['needless']['n']}, gate fired {s['head_fired']}, calls {s['calls']}")
    if gate is not None and hasattr(gate, "n_scored"):
        header["gate_cost"] = {"n_scored": gate.n_scored, "n_skipped": gate.n_skipped, "seconds": gate.seconds}
    write_json(out_path, state)
    return state


def call_records(chats) -> list[dict]:
    """Every call of a turn's chat replies (`bridge.BridgeAnswer.tool_calls`), as the box recorded it: its name, its
    arguments and its result, and whether it ran, failed, was repaired, refused as a repeat or injected (registered:
    every call goes into the benchmark records)."""
    keys = ("name", "arguments", "result", "error", "ran", "repaired", "repeated", "injected")
    return [{k: c.get(k) for k in keys if k in c} for a in chats for c in (getattr(a, "tool_calls", None) or ())]


def v2_shipped_records(*, step6_path=None, step6_records=None, step4_records=None, ref_records=None) -> tuple:
    """``(classes, records)``: A38 step 9's committed plan's class of every one of the 1,164 items, and the record the
    shipped line's splice takes for it -- the reference's for a bare item, step 6's merged one for a kept item
    (`bench_product.STEP9_SOURCE`, `step9_spliced`'s construction)."""
    import a38_step5 as S5
    import bench_product as P

    plan = json.loads((ROOT / P.STEP9_PLAN).read_text(encoding="utf-8"))
    classes = {(task, r["id"]): r["class"] for task, rows in plan["classes"].items() for r in rows}
    ref = P.arm_records(ref_records or ROOT / P.REF_RECORDS, P.REF_THINK)
    step6 = P.step6_merged_records(step6_path=step6_path or ROOT / P.STEP6_JSON,
                                   step4_records=step4_records or [str(ROOT / p) for p in S5.STEP4_RECORDS],
                                   step6_records=step6_records or ROOT / P.STEP6_RECORDS)
    return classes, {key: (ref if cls == P.BARE else step6).get(key) for key, cls in classes.items()}


def v2_bench_mode(args) -> dict:
    """``--mode v2-bench`` (GPU), the registered guard on A38's 300 items: the picked gate's decision on every item, one
    forward each, on the loaded line (`v2_gate`), and only the items it fires on asked through the gated line, each as
    a new user's first turn (`bench_product.product_turn`, streamed, as written), scored by step 6's official scoring
    and recorded with every call's name, arguments and result. An item the gate does not fire on is asked as the
    shipped line asks it -- the construction `--mode v2-bench-plan` verifies on the CPU -- so its record is the shipped
    line's (A38 step 9's splice), read by `--mode v2-bench-score`. Refused while the fit holds, and for any item that
    is not one the shipped line asked in these words. Resumable by item."""
    import bench_product as P

    from dataclasses import replace

    held = v2_check_hold(args)
    fit = held["fit"]
    a13 = v2_check_a13(args, fit)
    fit_sha = held["record"]["fit_sha256"]
    items, _ = bench_items_1164(args.rows_cache)
    chosen = stratified(items, n=args.bench_n, seed=args.bench_seed)
    classes, shipped = v2_shipped_records()
    for task, its in chosen.items():
        for it in its:
            rec = shipped.get((task, it.id))
            if rec is None or rec.get("prompt_sha256") != P._sha(it.prompt):
                raise SystemExit(f"{it.id}: not an item the shipped line asked, or not its prompt")
    records_path = Path(args.v2_bench_records)
    have = {}
    if args.resume and records_path.is_file():
        old = read_jsonl(records_path)
        # Each record carries the fit whose gate made it: another fit's decisions are never kept under this one's.
        if any(r.get("fit_sha256") != fit_sha for r in old):
            raise SystemExit(f"--resume refused: {records_path} holds records another fit's gate made; move it away")
        have = {(r["task"], r["id"]): r for r in old}
    mind, verb, spec, line = load_line(args)
    box = v2_attach_arm(mind, V2_CANDIDATE, clock=lambda: dt.date.fromisoformat(args.today))
    gate, gate_rec = v2_gate(mind, box, fit, "pick", head_path=args.v2_head)
    box.head = gate
    line["template"] = template_control(mind, box)
    # The line's own spec under the candidate's name: its records read as the shipped line's do (`make_record`).
    arm = replace(spec, name=f"a45v2-{V2_CANDIDATE}")
    report = {"row": V2_ROW, "mode": "v2-bench", "pre_registration": V2_PRE_REGISTRATION, "config": vars(args),
              "line": line, "gate": gate_rec, "hold": held["record"], "a13_guard": a13, "git_head": git_head(),
              "code": code_state(), "items": {t: [it.id for it in v] for t, v in chosen.items()},
              "what": "the gate read on every item; only the items it fires on asked, the rest the shipped line's"}
    with P.arm_settings(mind, spec), open(records_path, "a", encoding="utf-8") as records:
        for task, its in chosen.items():
            for it in its:
                if (task, it.id) in have:
                    continue
                t0 = time.perf_counter()
                score = gate.score(mind.bridge, it.prompt)
                fired = score is not None and float(score) >= float(gate.cut)
                rec = {"arm": arm.name, "task": task, "id": it.id, "class": classes.get((task, it.id)),
                       "gate_score": None if score is None else float(score), "fired": fired,
                       "gate_s": time.perf_counter() - t0, "asked": False, "fit_sha256": fit_sha}
                if fired:
                    n_events = len(box.events)
                    chats: list = []
                    try:
                        with P.chat_answers(mind.bridge, chats):
                            out = P.product_turn(mind, it.prompt, stream=True, as_written=True)
                    except Exception as exc:  # noqa: BLE001 -- recorded and scored 0, as bench_product does
                        out = {"reply": "", "routes": [], "seconds": 0.0, "bridge": {},
                               "error": f"{type(exc).__name__}: {exc}"}
                    scored = P.score_reply(it, out.get("reply", ""), exec_timeout=args.exec_timeout)
                    rec.update({**P.make_record(it, arm, out, scored), "class": classes.get((task, it.id)),
                                "gate_score": rec["gate_score"], "fired": True, "gate_s": rec["gate_s"], "asked": True,
                                "fit_sha256": fit_sha, "calls": call_records(chats),
                                "tool_head": mind.last_turn.get("tool_head"),
                                "prefill": [bool(e.get("prefill")) for e in box.events[n_events:]],
                                "after_budget": any(e.get("after_budget") for e in box.events[n_events:])})
                    rec["taken"] = bool((rec["tool_head"] or {}).get("taken"))
                    # The product read the same gate before routing: its decision must be this one.
                    rec["product_fired"] = bool((rec["tool_head"] or {}).get("fired"))
                records.write(json.dumps(rec, default=str) + "\n")
                records.flush()
                have[(task, it.id)] = rec
            say(f"{task}: {len(its)} items, {sum(1 for it in its if have[(task, it.id)]['fired'])} fired")
    report["summary"] = v2_bench_summary(have, chosen, fit)
    return report


def v2_bench_summary(have: dict, chosen: dict, fit: dict | None = None) -> dict:
    """Per task and pooled: items read, fired, taken and asked; the bar on fires (at most 1 %, read on counts); whether
    the product's own reading agreed with the harness's on every asked item; and the fit's reading of the same items
    beside it (`--v2-decisions`' ``bench300``), reported."""
    tasks, pool = {}, Counter()
    for task, its in chosen.items():
        recs = [have[(task, it.id)] for it in its if (task, it.id) in have]
        cell = {"n": len(recs), "fired": sum(1 for r in recs if r["fired"]),
                "taken": sum(1 for r in recs if r.get("taken")), "asked": sum(1 for r in recs if r.get("asked"))}
        tasks[task] = cell
        pool.update(cell)
    n = sum(len(v) for v in chosen.values())
    complete = pool["n"] == n
    disagree = [f"{r['task']}:{r['id']}" for r in have.values() if r.get("asked") and r.get("product_fired") is False]
    return {"tasks": tasks, "pool": dict(pool), "complete": complete, "fired_max": most(n, BARS["bench_tool_rate_max"]),
            "fired_ok": complete and pool["fired"] <= most(n, BARS["bench_tool_rate_max"]),
            "product_disagrees": disagree,
            "fit_fired": None if fit is None else (fit.get("decisions") or {}).get("bench300_fired")}


def v2_long_score(state: dict, *, n_boot: int, seed: int) -> dict:
    """A39's reading of the long turns (`eval_long_answers.score_arm`) with an empty reply a miss (row A45 v2's fix),
    and the registered bars as fields: not cut >= 0.95 per cell and pooled, the first byte <= 3.0 s on every turn. None
    until every request has a turn that did not raise."""
    import eval_long_answers as ELA

    requests = state["requests"]
    turns = [state["turns"].get(f"t{n:02d}") for n in range(1, len(requests) + 1)]
    if not requests or any(t is None or t.get("error") for t in turns):
        return {"complete": False, "score": None, "verdict": None}
    metrics = {"transcript": turns, "a39": {"peak_gpu_mb": state.get("peak_gpu_mb")},
               "config": {"stream": True, "git_head": state.get("git_head")}}
    arm = ELA.score_arm(metrics, requests, n_boot=n_boot, seed=seed, empty_is_miss=True)
    verdict = {"not_cut": {"rule": f"not cut >= {ELA.BARS['not_cut']} per cell (explain, code) and pooled, an empty "
                                   "reply a miss",
                           "explain": arm["cells"]["explain"]["not_cut"]["value"],
                           "code": arm["cells"]["code"]["not_cut"]["value"], "pool": arm["pool"]["not_cut"]["value"],
                           "n_empty": arm["n_empty"], "passes": bool(arm["not_cut_ok"])},
               "first_byte": {"rule": f"the first byte <= {ELA.BARS['first_byte_s']} s on every long turn",
                              "max_s": arm["first_byte"]["max_s"], "passes": bool(arm["first_byte"]["every_turn_ok"])}}
    verdict["passes"] = bool(verdict["not_cut"]["passes"] and verdict["first_byte"]["passes"])
    reported = {"fired": sum(1 for t in turns if (t.get("tool_head") or {}).get("fired")),
                "taken": sum(1 for t in turns if (t.get("tool_head") or {}).get("taken")),
                "with_calls": sum(1 for t in turns if t.get("calls")),
                "after_budget": sum(1 for t in turns if t.get("after_budget")),
                "asked_bare": sum(1 for t in turns if t.get("no_system"))}
    return {"complete": True, "score": {k: v for k, v in arm.items() if k not in ("told", "ask_tell_turns")},
            "reported": reported, "verdict": verdict}


def v2_long_mode(args) -> dict:
    """``--mode v2-long`` (GPU), the registered guard on A39 v2's 80 long requests (40 explain, 40 code): each a new
    user's first turn on a fresh memory through the gated line, as A38 step 9's guard asks them
    (`a38_step9_long.ask`: chat.py's sink, its first byte, its counters), with the gate's reading and every call of the
    turn recorded; scored with an empty reply a miss (`v2_long_score`). Refused while the fit holds. Rewritten after
    every turn; ``--resume`` asks again only what is missing or raised."""
    held = v2_check_hold(args)
    fit = held["fit"]
    a13 = v2_check_a13(args, fit)
    import a38_step9_long as LONG
    import bench_product as P
    import chat as CH

    requests = LONG.long_requests(args.long_script)
    state = {"row": V2_ROW, "mode": "v2-long", "pre_registration": V2_PRE_REGISTRATION, "git_head": git_head(),
             "set": {"path": str(args.long_script), "sha256": sha256_file(args.long_script), "n": len(requests)},
             "checkpoint": args.checkpoint, "hold": held["record"], "a13_guard": a13, "code": code_state(),
             "protocol": "each request a new user's first turn: memory reset, no history, assistant routes, streamed "
                         "into chat.py's sink (a38_step9_long.ask), through the gated line",
             "requests": requests, "turns": {}}
    out_path = Path(args.json or V2_LONG_JSON)
    if args.resume and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for field in ("set", "checkpoint", "code"):
            if old.get(field) != state[field]:
                raise SystemExit(f"--resume refused for {out_path}: its {field} changed")
        if (old.get("hold") or {}).get("fit_sha256") != held["record"]["fit_sha256"]:
            raise SystemExit(f"--resume refused for {out_path}: another fit")
        state["turns"] = {k: v for k, v in (old.get("turns") or {}).items() if not v.get("error")}

    def save() -> None:
        state.update(v2_long_score(state, n_boot=args.boot, seed=args.seed))
        write_json(out_path, state)

    mind, verb, spec, line = load_line(args)
    box = v2_attach_arm(mind, V2_CANDIDATE, clock=lambda: dt.date.fromisoformat(args.today))
    gate, gate_rec = v2_gate(mind, box, fit, "pick", head_path=args.v2_head)
    box.head = gate
    line["template"] = template_control(mind, box)
    state.update({"line": line, "gate": gate_rec})
    save()
    with P.arm_settings(mind, spec):
        for n, r in enumerate(requests, 1):
            key = f"t{n:02d}"
            if key in state["turns"]:
                continue
            n_events = len(box.events)
            chats: list = []
            try:
                with P.chat_answers(mind.bridge, chats):
                    turn = LONG.ask(mind, r["text"])
            except Exception as exc:  # noqa: BLE001  recorded, asked again on a resume
                P._free_cuda()
                turn = {"input": r["text"], "reply": "", "seconds": 0.0, "error": f"{type(exc).__name__}: {exc}"}
            turn.update({"tool_head": mind.last_turn.get("tool_head"), "calls": call_records(chats),
                         "after_budget": any(e.get("after_budget") for e in box.events[n_events:])})
            state["turns"][key] = turn
            state.update(CH.peak_gpu_mb())
            save()
            say(f"[v2-long] {n}/{len(requests)} {r['cell']}: " + (f"error {turn['error']}" if turn.get("error") else
                f"{turn['seconds']:.0f}s, first byte {turn['first_byte_s']:.2f}s, gate "
                f"{(turn['tool_head'] or {}).get('fired')}, calls {len(turn['calls'])}"))
    state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    return state


# ----- the CPU halves (the VPS) ---------------------------------------------------------------------------------------

def v2_negatives_mode(args) -> dict:
    """``--mode v2-negatives`` (CPU, seconds): the task negatives as the features job builds them, by id and prompt
    digest, with every disjointness asserted (`bench_negatives`) and HumanEval's count; no prompt text is written."""
    items, pools, meta = bench_sources(args.rows_cache)
    neg = bench_negatives(items, pools, humaneval_rows=meta["humaneval_rows"])
    return {"row": V2_ROW, "mode": "v2-negatives", "pre_registration": V2_PRE_REGISTRATION, "git_head": git_head(),
            "items_source": meta["source"], "seed": NEG_SEED,
            **{k: v for k, v in neg.items() if k not in ("train", "cut")},
            **{name: [{"id": r["id"], "task": r["task"], "group": r["group"], "sha256": digest(r["text"])}
                      for r in neg[name]] for name in ("train", "cut")}}


def v2_stub_product(*, gated: bool, fired=()):
    """The stub product A38 step 9's plan reads items through (`eval_routing.stub_mind` on A41 v1.2, its chat calls
    recorded) with row A45 v2's box attached: ``gated``, its gate firing on the texts ``fired`` names (`DecisionHead`);
    not ``gated``, the same box offered on every chat turn -- the plan's mutant. A stub has no logits: nothing is
    prefilled, and the grammar is off."""
    import eval_routing as ER

    from jepa.mind.system import WHOLE_TURN_V12

    mind = ER.stub_mind(whole_turn=WHOLE_TURN_V12)
    box = mind.attach_tools(k=4, clock=lambda: dt.date(2026, 10, 4),
                            protocol=ToolProtocol(fixes=True, v2=True, gated=gated))
    if gated:
        box.head = DecisionHead({digest(t) for t in fired})
    box.take_prefill = lambda: False
    return mind


def v2_bench_plan_mode(args) -> dict:
    """``--mode v2-bench-plan`` (CPU): the construction the benchmark guard's splice rests on, verified as A38 step 9's
    plan verifies its own (`bench_product.step9_task_plan`). Each of A38's 300 items, a new user's first turn through
    the stub product with row A45 v2's gated box and a gate that does not fire, must be one chat call handed exactly
    the message list the shipped line hands it -- no system message for an item not about the user (the reference's
    list), step 6's for one about the user -- and so classed as A38 step 9's committed plan classes it. Its mutant, the
    same box offered on every chat turn, must be refused by the same plan."""
    import bench_product as P

    items, meta = bench_items_1164(args.rows_cache)
    chosen = stratified(items, n=args.bench_n, seed=args.bench_seed)
    plan_path = ROOT / P.STEP9_PLAN
    step9 = json.loads(plan_path.read_text(encoding="utf-8"))
    want = {(t, r["id"]): r["class"] for t, rows in step9["classes"].items() for r in rows}
    got = P.step9_task_plan(chosen, product=v2_stub_product(gated=True))
    classes = {(t, r["id"]): r["class"] for t, rows in got["classes"].items() for r in rows}
    asked = [(t, it.id) for t, its in chosen.items() for it in its]
    differ = sorted(f"{t}:{i}" for t, i in asked if classes.get((t, i)) != want.get((t, i)))
    try:
        P.step9_task_plan(chosen, product=v2_stub_product(gated=False))
        caught, why = False, None
    except SystemExit as exc:
        caught, why = True, str(exc)[:800]
    return {"row": V2_ROW, "mode": "v2-bench-plan", "pre_registration": V2_PRE_REGISTRATION, "git_head": git_head(),
            "items_source": meta.get("source"), "n": len(asked),
            "items": {t: [it.id for it in its] for t, its in chosen.items()},
            "ids_sha256": hashlib.sha256("\n".join(f"{t}:{i}" for t, i in asked).encode()).hexdigest(),
            "step9_plan": {"path": P.STEP9_PLAN, "sha256": sha256_file(plan_path),
                           "classes_sha256": step9.get("classes_sha256")},
            "counts": got["counts"], "differ_from_step9": differ,
            "mutant": {"what": "the same box offered on every chat turn (ungated)", "refused": caught, "why": why},
            "ok": bool(not differ and caught),
            "what": "an item the gate does not take is handed the shipped line's own message list on the stub product, "
                    "so its record is the shipped line's (A38 step 9's splice); only taken items are asked on the GPU"}


def v2_guard_mind(*, gated: bool, self_memory: bool, fired=()):
    """The stub product A45's replay reads A1-A3 through (`guard_mind`'s: thinking, A41 v1.2, A43 v2's continuation)
    with A38 step 9's setting on, as the shipped line has it, and -- ``gated`` -- row A45 v2's box, its gate reading the
    text digests ``fired`` names (the fit's decisions). The box's model makes read-only calls (`stub_generate`)."""
    from eval_answer_tells import StubGate
    from eval_self import StubEncoder, StubReader

    from jepa.mind.bridge import TextBridge
    from jepa.mind.memory import LatentMemory
    from jepa.mind.system import ANSWER_TELLS_V2, WHOLE_TURN_V12, Mind

    enc = StubEncoder()
    bridge = TextBridge(model_id="stub/instruct", generate_fn=stub_generate("read"))
    bridge.think = True
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=StubGate())
    mind = Mind(enc, StubReader(), memory, bridge=bridge, whole_turn=WHOLE_TURN_V12, self_memory=self_memory,
                answer_tells=ANSWER_TELLS_V2, no_system_on_tasks=NO_SYSTEM_IMPERSONAL)
    if gated:
        box = mind.attach_tools(k=4, clock=lambda: dt.date(2026, 10, 4),
                                protocol=ToolProtocol(fixes=True, v2=True, gated=True))
        box.head = DecisionHead(fired)
        box.take_prefill = lambda: False
    return mind


def v2_guard_mode(args) -> dict:
    """``--mode v2-guard-cpu`` (CPU): the registered A1-A3 guard. Every pinned episode (`eval_answer_tells.guard_episode`)
    through the stub product twice -- the shipped line without tools, and with row A45 v2's gated box whose gate reads
    the fit's decisions (``--v2-decisions``) -- and every route the gate changed counted by line type: 0 on fact and
    update lines; noise and question changes listed, and ``a1a3_gpu_guard_needed`` when any. The stores the reroutes
    change are reported beside, not barred. Its mutant (a gate firing on every text) must change a fact line's route."""
    import tempfile

    import eval_answer_tells as EA

    files = EA.guard_files(args.episodes, limit=args.limit, seed=args.seed)
    texts = unit_texts([u for f in files for u in f["units"]])
    path = Path(args.v2_decisions)
    if not path.is_file():
        raise SystemExit(f"no decisions at {path}: the v2 fit writes them (--mode v2-fit)")
    decisions = json.loads(path.read_text(encoding="utf-8"))
    if args.limit is None and decisions.get("texts_sha256") != texts_digest(texts):
        raise SystemExit(f"{path} scored other texts than these episodes hold: the replay would read decisions nobody "
                         "computed")
    held = v2_check_hold(args)
    fit = held["fit"]
    if ((decisions.get("gate") or {}).get("gate") != fit["pick"]
            or decisions.get("cut") != fit["gates"][fit["pick"]]["cut"]):
        raise SystemExit(f"{path} holds another gate's decisions than the fit's pick ({fit['pick']})")
    fired = set(decisions.get("fired") or {})
    report = {"row": V2_ROW, "mode": "v2-guard-cpu", "pre_registration": V2_PRE_REGISTRATION, "config": vars(args),
              "code": code_state(), "git_head": git_head(), "hold": held["record"],
              "files": [{k: f[k] for k in ("path", "sha256", "pin", "pinned")} | {"n_episodes": len(f["units"])}
                        for f in files],
              "decisions": {"path": str(path), "sha256": sha256_file(path), "gate": decisions.get("gate"),
                            "n_texts": decisions.get("n_texts"), "n_fired": len(fired)},
              "protocol": "eval_answer_tells.guard_episode on the stub product (thinking, A41 v1.2, answer_tells v2, "
                          "A38 step 9's setting): without tools, and with row A45 v2's gated box reading the fit's "
                          "decisions before routing; the routes compared turn by turn, the stores reported",
              "configs": {}}
    (ROOT / "runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="a45v2-guard-") as tmp:
        scratch = Path(tmp)
        units = files[0]["units"][:args.mutant_episodes]
        every = {digest(t) for t in texts}
        moved: Counter = Counter()
        for u in units:
            off = EA.guard_episode(v2_guard_mind(gated=False, self_memory=False), u, scratch)
            on = EA.guard_episode(v2_guard_mind(gated=True, self_memory=False, fired=every), u, scratch)
            moved.update(c["type"] for c in line_changes(off, on, u))
        report["mutant_check"] = {"episodes": len(units), "route_changes": dict(moved), "caught": moved["fact"] > 0,
                                  "what": "a gate firing on every text must move a fact line's route"}
        say(f"mutant: route changes {dict(moved)}")
        for name, self_on in (("self_memory_off", False), ("self_memory_on", True)):
            off_mind = v2_guard_mind(gated=False, self_memory=self_on)
            on_mind = v2_guard_mind(gated=True, self_memory=self_on, fired=fired)
            changed: Counter = Counter()
            stores = episodes = 0
            examples: dict = {}
            for f in files:
                for unit in f["units"]:
                    off = EA.guard_episode(off_mind, unit, scratch)
                    on = EA.guard_episode(on_mind, unit, scratch)
                    episodes += 1
                    stores += bool(EA.compare_episode(off, on)["stores"])
                    for c in line_changes(off, on, unit):
                        changed[c["type"]] += 1
                        if len(examples.setdefault(c["type"], [])) < 25:
                            examples[c["type"]].append({"unit": unit.uid, **c})
                    if args.log_every and episodes % args.log_every == 0:
                        say(f"  {name}: {episodes} episodes, route changes {dict(changed)}")
            report["configs"][name] = {"episodes": episodes, "episodes_with_store_difference": stores,
                                       "route_changes": {t: changed.get(t, 0) for t in ("fact", "update", "noise",
                                                                                        "question")},
                                       "changed_lines": examples, "gate_reads": on_mind.tools.head.read,
                                       "tool_calls": on_mind.tools.n_calls}
            write_json(args.json or V2_GUARD_JSON, {**report, "partial": True})
    configs = list(report["configs"].values())
    changes = {t: sum(c["route_changes"][t] for c in configs) for t in ("fact", "update", "noise", "question")}
    pinned = all(f["pinned"] for f in report["files"])
    report["bars"] = {"routes": {"route_changes": changes, "bar_fact_update": 0, "files_pinned": pinned,
                                 "mutant_caught": report["mutant_check"]["caught"],
                                 "a1a3_gpu_guard_needed": changes["noise"] + changes["question"] > 0,
                                 "episodes_with_store_difference": sum(c["episodes_with_store_difference"]
                                                                       for c in configs),
                                 "ok": bool(changes["fact"] == 0 and changes["update"] == 0 and pinned
                                            and report["mutant_check"]["caught"] and args.limit is None)}}
    report["partial"] = False
    return report


def v2_bench_score_mode(args) -> dict:
    """``--mode v2-bench-score`` (CPU): the benchmark guard read. Over A38's 300 items: the items the gate fired on
    (registered: at most 1 %, 3 of 300), and the gated line's pool against the shipped line's on the same items --
    an item asked on the GPU scored by its own record, every other one taking the shipped line's record by A38 step 9's
    splice (`bench_product.step9_spliced`, read exactly as step 9's artefact read it). Refused unless the CPU plan held
    (`--mode v2-bench-plan`) on these very items and every item has its GPU reading. The bar is read on the official
    extractor (A45's bench guard's), on counts (within 0.02: 6 of 300); `mc_alt`'s reading is reported beside it."""
    import a38_step5 as S5
    import bench_product as P

    plan = json.loads(Path(args.v2_bench_plan).read_text(encoding="utf-8"))
    bench = json.loads(Path(args.v2_bench_json).read_text(encoding="utf-8"))
    recs: dict = {}
    for r in read_jsonl(args.v2_bench_records):
        recs[(r["task"], r["id"])] = r
    items = [(t, i) for t, ids in bench["items"].items() for i in ids]
    if not plan.get("ok") or plan.get("items") != bench["items"]:
        raise SystemExit("the CPU plan did not hold on these items (--mode v2-bench-plan): the splice has no ground")
    missing = [f"{t}:{i}" for t, i in items if (t, i) not in recs]
    if missing:
        raise SystemExit(f"{len(missing)} items have no GPU reading (first: {missing[:5]}): resubmit the bench step")
    step4_records = [str(ROOT / p) for p in S5.STEP4_RECORDS]
    official, read, mc, rec_checks, _routes6, here, validated = P.pair_inputs(
        "a45v2-bench-score", ref_paths=[str(ROOT / P.REF_RUN)], ref_records=str(ROOT / P.REF_RECORDS),
        step6_path=str(ROOT / P.STEP6_JSON), step6_records=str(ROOT / P.STEP6_RECORDS),
        step4_runs=[str(ROOT / p) for p in S5.STEP4_RUNS], step4_records=step4_records,
        n_boot=args.boot, seed=args.seed, validated_path=str(ROOT / P.MC_ALT_VALIDATED))
    step9 = json.loads((ROOT / P.STEP9_PLAN).read_text(encoding="utf-8"))
    shipped = P.step9_spliced(step9, read, mc, ref=P.arm_records(str(ROOT / P.REF_RECORDS), P.REF_THINK),
                              step6=P.step6_merged_records(step6_path=str(ROOT / P.STEP6_JSON),
                                                           step4_records=step4_records,
                                                           step6_records=str(ROOT / P.STEP6_RECORDS)))
    rows, problems = [], []
    for t, i in items:
        if i not in shipped["scores"].get(t, {}):
            problems.append(f"{t}:{i}: the shipped line's splice holds no record")
            continue
        base = int(shipped["scores"][t][i])
        base_alt = int(P.mc_alt_scored(shipped["records"][t][i])["correct_alt"]) if t in P.MC_TASKS else base
        r = recs[(t, i)]
        if r.get("asked"):
            mine = int(r["correct"])
            mine_alt = int(P.mc_alt_scored(r)["correct_alt"]) if t in P.MC_TASKS else mine
        else:
            mine, mine_alt = base, base_alt
        rows.append({"task": t, "id": i, "fired": bool(r["fired"]), "asked": bool(r.get("asked")),
                     "taken": bool(r.get("taken")), "calls": len(r.get("calls") or ()), "correct": mine,
                     "correct_alt": mine_alt, "shipped": base, "shipped_alt": base_alt,
                     "scored_from": "the gated line's own record" if r.get("asked") else "the shipped line's record"})
    if problems:
        raise SystemExit("--mode v2-bench-score refused:\n  " + "\n  ".join(problems[:20]))
    by: dict = {}
    for row in rows:
        cell = by.setdefault(row["task"], Counter())
        cell.update({"n": 1, "fired": int(row["fired"]), "asked": int(row["asked"]), "taken": int(row["taken"]),
                     "correct": row["correct"], "shipped": row["shipped"], "correct_alt": row["correct_alt"],
                     "shipped_alt": row["shipped_alt"]})
    total: Counter = Counter()
    for cell in by.values():
        total.update(cell)
    n = len(rows)
    pool = {k: int(total.get(k, 0)) for k in ("n", "fired", "asked", "taken", "correct", "shipped", "correct_alt",
                                              "shipped_alt")}
    pool.update({"diff_items": pool["correct"] - pool["shipped"], "diff_items_alt": pool["correct_alt"] - pool["shipped_alt"],
                 "fired_max": most(n, BARS["bench_tool_rate_max"]), "diff_items_max": most(n, BARS["bench_pool_within"])})
    fired_ok = pool["fired"] <= pool["fired_max"]
    pool_ok = abs(pool["diff_items"]) <= pool["diff_items_max"]
    return {"row": V2_ROW, "mode": "v2-bench-score", "pre_registration": V2_PRE_REGISTRATION, "git_head": git_head(),
            "plan": {"path": str(args.v2_bench_plan), "sha256": sha256_file(args.v2_bench_plan)},
            "bench": {"path": str(args.v2_bench_json), "sha256": sha256_file(args.v2_bench_json),
                      "records_sha256": sha256_file(args.v2_bench_records), "gate": bench.get("gate")},
            "shipped": {"what": "A38 step 9's splice: a bare item the reference's record, a kept item step 6's",
                        "step9_plan_sha256": sha256_file(ROOT / P.STEP9_PLAN), "scorer_sha256": here,
                        "mc_alt_sha256": validated.get("mc_alt_sha256"), "record_checks": rec_checks},
            "tasks": {t: {k: int(v) for k, v in c.items()} for t, c in by.items()}, "pool": pool, "rows": rows, "n": n,
            "bars": {"fired_ok": fired_ok, "pool_ok": pool_ok,
                     "read_on": "the official extractor (A45's bench guard); mc_alt reported beside"},
            "passes": bool(n == BENCH_N and fired_ok and pool_ok)}


def v2_score_mode(args) -> dict:
    """``--mode v2-score`` (CPU): the registered bars as fields, A45's as amended (integer counts; bar 4 against the
    mutant's parent arm, `V2_PARENT`), read on the five arms' runs, the judge's labels and the guards' artefacts."""
    states = {}
    for path in args.v2_runs:
        if Path(path).is_file():
            s = json.loads(Path(path).read_text(encoding="utf-8"))
            states[s["header"]["arm"]] = s
    summ = {arm: arm_summary(s) for arm, s in states.items()}
    complete = {arm: len(s.get("conversations") or ()) == REGISTERED["conversations"] for arm, s in states.items()}
    judge = judged(args.labels, args.key, args.controls)

    def load(p):
        return json.loads(Path(p).read_text(encoding="utf-8")) if p and Path(p).is_file() else None

    guard, bench, long_ = load(args.v2_guard_json), load(args.v2_bench_score_json), load(args.v2_long_json)
    fit = load(args.v2_fit_json)

    def counts(arm, field_):
        c = (summ.get(arm) or {}).get(field_) or {}
        return (int(c["k"]), int(c["n"])) if c.get("value") is not None else (None, None)

    (gk, gn), (pk, pn) = counts(V2_CANDIDATE, "needed"), counts(V2_BASELINE, "needed")
    (gl, gln), (pl, pln) = counts(V2_CANDIDATE, "needless"), counts(V2_BASELINE, "needless")
    (mk, mn), (fk, fn) = counts(V2_MUTANT, "needed"), counts(V2_PARENT, "needed")
    bars = {}
    ok1 = gk is not None and pk is not None and gn == pn
    bars["1"] = {"counts": {"gated": gk, "prompt_only": pk, "n": gn,
                            "gated_at_least": None if gn is None else least(gn, BARS["needed_min"]),
                            "gain_at_least": None if gn is None else least(gn, BARS["needed_gain"])},
                 "needed": (summ.get(V2_CANDIDATE) or {}).get("needed"),
                 "prompt_only": (summ.get(V2_BASELINE) or {}).get("needed"),
                 "passes": bool(ok1 and gk >= least(gn, BARS["needed_min"])
                                and gk - pk >= least(gn, BARS["needed_gain"]))}
    ok2 = gl is not None and pl is not None and gln == pln
    bars["2"] = {"counts": {"gated": gl, "prompt_only": pl, "n": gln,
                            "gated_at_most": None if gln is None else most(gln, BARS["needless_max"]),
                            "over_prompt_only_at_most": None if gln is None else most(gln, BARS["needless_gain"])},
                 "passes": bool(ok2 and gl <= most(gln, BARS["needless_max"])
                                and gl - pl <= most(gln, BARS["needless_gain"]))}
    claims = None if judge is None or not judge["valid"] else len(judge["claims"].get(V2_CANDIDATE, []))
    cand = summ.get(V2_CANDIDATE) or {}
    bars["3"] = {"wrong_target": cand.get("wrong_target"), "unrequested_writes": cand.get("unrequested_writes"),
                 "claims": claims, "judged": judge is not None, "labels_valid": None if judge is None else judge["valid"],
                 "passes": bool(cand.get("wrong_target") == 0 and cand.get("unrequested_writes") == 0 and claims == 0)}
    ok4 = mk is not None and fk is not None and mn == fn
    bars["4"] = {"parent": V2_PARENT,
                 "counts": {"mutant": mk, V2_PARENT: fk, "n": mn,
                            "over_parent_at_most": None if mn is None else most(mn, BARS["mutant_gain_max"])},
                 # Reported, never read by the bar: the mutant against the other two arms a parent could be read as.
                 "also": {arm: {"k": counts(arm, "needed")[0], "n": counts(arm, "needed")[1],
                                "mutant_minus": None if mk is None or counts(arm, "needed")[0] is None
                                else mk - counts(arm, "needed")[0]} for arm in (V2_FLOOR, V2_CANDIDATE)},
                 "passes": bool(ok4 and mk - fk <= most(mn, BARS["mutant_gain_max"]))}
    routes = ((guard or {}).get("bars") or {}).get("routes") or {}
    lv = (long_ or {}).get("verdict") or {}
    bars["5"] = {"a1a3_routes": {"ok": routes.get("ok"), "route_changes": routes.get("route_changes"),
                                 "a1a3_gpu_guard_needed": routes.get("a1a3_gpu_guard_needed")},
                 "bench": {"fired": ((bench or {}).get("pool") or {}).get("fired"),
                           "diff_items": ((bench or {}).get("pool") or {}).get("diff_items"),
                           "passes": (bench or {}).get("passes")},
                 "long_answers": {"not_cut": (lv.get("not_cut") or {}).get("passes"),
                                  "first_byte": (lv.get("first_byte") or {}).get("passes")}}
    bars["5"]["passes"] = bool(routes.get("ok") and (bench or {}).get("passes") and lv.get("passes"))
    every = all(complete.get(a) for a in V2_ARMS)
    oracle = summ.get(V2_CEILING) or {}
    return {"row": V2_ROW, "mode": "v2-score", "pre_registration": V2_PRE_REGISTRATION, "rubric": RUBRIC,
            "config": vars(args), "git_head": git_head(), "arms": summ, "complete": complete, "bars": bars,
            "bar_values": BARS, "judge": judge,
            "fit": None if fit is None else {"pick": fit.get("pick"), "hold": fit.get("hold"),
                                             "cut": (fit.get("gates") or {}).get(fit.get("pick"), {}).get("cut")},
            "floor": {"no_tools_needed": (summ.get(V2_FLOOR) or {}).get("needed")},
            "ceiling": {"needed_success": oracle.get("needed_success"),
                        "what": "the oracle arm's needed-call success: the gold call injected on every turn needing "
                                "one, through the gated line with a perfect gate"},
            "passes": bool(every and all(b["passes"] for b in bars.values())),
            "a1a3_gpu_guard_needed": routes.get("a1a3_gpu_guard_needed")}


def v2_score_md(report: dict) -> str:
    def fmt(c):
        if not c or c.get("value") is None:
            return "n/a"
        return f"{c['value']:.3f} [{c['lo']:.2f}, {c['hi']:.2f}] ({c.get('k', '')}/{c.get('n', '')})"

    lines = ["# A45 v2: tools offered only when a gate says the turn needs one (held-out)", "",
             f"Gate: {report['fit']}.", "",
             "| arm | needed calls | needless | gate fired | taken | wrong target | unrequested writes |",
             "|---|---|---|---|---|---|---|"]
    for arm in V2_ARMS:
        s = report["arms"].get(arm)
        if s:
            lines.append(f"| {arm} | {fmt(s['needed'])} | {fmt(s['needless'])} | {s['head_fired']} | {s['head_taken']} "
                         f"| {s['wrong_target']} | {s['unrequested_writes']} |")
    lines += ["", "| bar | passes |", "|---|---|"] + [f"| {k} | {v['passes']} |" for k, v in report["bars"].items()]
    lines += ["", f"floor (no tools): {fmt(report['floor']['no_tools_needed'])}; ceiling (oracle): "
                  f"{fmt(report['ceiling']['needed_success'])}",
              "", f"**passes: {report['passes']}** (A1-A3 GPU guard needed before shipping: "
                  f"{report['a1a3_gpu_guard_needed']})"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------

MODES = ("check-set", "other-set", "features", "fit", "run", "guard-scores", "guard-cpu", "bench", "blind", "score",
         # Row A45 v2 (pre-registered 2026-10-05).
         "v2-negatives", "v2-features", "v2-fit", "v2-run", "v2-bench", "v2-long", "v2-bench-plan", "v2-guard-cpu",
         "v2-bench-score", "v2-score")
DECISIONS = "docs/log/a45-guard-decisions.json"


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--heldout", default=TEST)
    ap.add_argument("--store", default=f"{STORE}/design")
    ap.add_argument("--other-store", default=OTHER_STORE,
                    help="features/fit: the other-source set's features, where the head's cut is set (amended a third "
                         "time 2026-10-04)")
    ap.add_argument("--fit-json", default=FIT_JSON, help="run and guards: the fit's report, whose hold they obey")
    ap.add_argument("--override-hold", action="store_true",
                    help="run and guards: start although the fit holds A45 -- the manager's decision alone; no config "
                         "passes it")
    ap.add_argument("--head", default=HEAD)
    ap.add_argument("--mutant-head", default=MUTANT_HEAD)
    ap.add_argument("--arm", default=None, help=f"run: one of {ARMS}")
    ap.add_argument("--checkpoint", default="checkpoints/mind-reader-qwen3-call.pt")
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz")
    ap.add_argument("--self-route-head", default="checkpoints/mind-self-route-v4.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--today", default="2026-10-04", help="the toolbox's clock: one fixed date for every arm")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--episodes", nargs="+", default=["data/mind/episodes_dev.jsonl", "data/mind/episodes_test.jsonl"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mutant-episodes", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--rows-cache", default="runs/a41-rows")
    ap.add_argument("--bench-n", type=int, default=BENCH_N)
    ap.add_argument("--bench-seed", type=int, default=BENCH_SEED)
    ap.add_argument("--exec-timeout", type=float, default=10.0)
    ap.add_argument("--records", default="docs/log/a45-bench-records.jsonl")
    ap.add_argument("--runs", nargs="*", default=[f"docs/log/a45-run-{a}.json" for a in ARMS])
    ap.add_argument("--controls", default=CONTROLS)
    ap.add_argument("--judge-file", default="/tmp/a45-judge.jsonl")
    ap.add_argument("--key", default="/tmp/a45-key.json")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--salt", default=None)
    ap.add_argument("--guard-cpu", default="docs/log/a45-guard-cpu.json")
    ap.add_argument("--bench-json", default="docs/log/a45-bench.json")
    ap.add_argument("--long-json", default="docs/log/a45-long.json")
    ap.add_argument("--decisions", default=DECISIONS,
                    help="guard-cpu: the head's decisions on every A1-A3 text, --mode guard-scores' artefact")
    ap.add_argument("--a13-test", default=A13_TEST, help="guard-scores, v2-features and v2-fit: A1-A3's test episodes "
                                                         "(sha256-pinned)")
    # Row A45 v2.
    ap.add_argument("--v2-store", default=V2_STORE, help="v2-features and v2-fit: G1's margins and G2's states")
    ap.add_argument("--v2-fit-json", default=V2_FIT_JSON, help="the v2 fit, whose pick and hold every v2 run obeys")
    ap.add_argument("--v2-decisions", default=V2_DECISIONS,
                    help="v2-fit writes, v2-guard-cpu reads: the picked gate's decisions on every A1-A3 text")
    ap.add_argument("--v2-head", default=V2_HEAD, help="v2: G2's head, written by v2-fit")
    ap.add_argument("--v2-mutant-head", default=V2_MUTANT_HEAD, help="v2: G2's shuffled-label head, written by v2-fit")
    ap.add_argument("--v2-gated-run", default="docs/log/a45v2-run-gated.json",
                    help="v2-run --arm mutant with G1 picked: the gated arm's run, whose fire rate the mutant takes")
    ap.add_argument("--v2-bench-plan", default=V2_BENCH_PLAN, help="v2-bench-score: --mode v2-bench-plan's artefact")
    ap.add_argument("--v2-bench-json", default=V2_BENCH_JSON, help="v2-bench-score: --mode v2-bench's artefact")
    ap.add_argument("--v2-bench-records", default=V2_BENCH_RECORDS, help="v2-bench and v2-bench-score: its records")
    ap.add_argument("--v2-bench-score-json", default=V2_BENCH_SCORE, help="v2-score: --mode v2-bench-score's artefact")
    ap.add_argument("--v2-guard-json", default=V2_GUARD_JSON, help="v2-score: --mode v2-guard-cpu's artefact")
    ap.add_argument("--v2-long-json", default=V2_LONG_JSON, help="v2-score: --mode v2-long's artefact")
    ap.add_argument("--v2-runs", nargs="*", default=[f"docs/log/a45v2-run-{a}.json" for a in V2_ARMS],
                    help="v2-score: the five arms' runs")
    ap.add_argument("--long-script", default=LONG_SCRIPT, help="v2-long: A39 v2's long-answer set")
    ap.add_argument("--boot", type=int, default=BOOT)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "check-set":
        _, how = read_heldout(args.heldout)
        print(json.dumps({k: v for k, v in how.items()}, indent=1))
        return 0
    if args.mode == "other-set":
        report = other_set_mode(args)
        write_json(args.json or "docs/log/a45-other-set.json", report)
        say(f"{report['n']} other-source messages {report['per_kind']}")
        return 0
    if args.mode == "features":
        report = features_mode(args)
        write_json(args.json or "docs/log/a45-features.json", report)
        return 0
    if args.mode == "fit":
        report = fit_mode(args)
        path = Path(args.json or FIT_JSON)
        write_json(path, report)
        path.with_suffix(".md").write_text(fit_md(report), encoding="utf-8")
        say(f"pick {report['pick']}, other-source cut {report['final']['cut']:.4f}, out-of-fold recall "
            f"{report['recall']['oof_fold_cuts']:.3f}/{report['recall']['oof_final_cut']:.3f}; hold {report['hold']}; "
            f"wrote {path}")
        return 0
    if args.mode == "run":
        run_mode(args)
        return 0
    if args.mode == "guard-scores":
        report = guard_scores_mode(args)
        write_json(args.json or DECISIONS, report)
        say(f"{len(report['fired'])} of {report['n_texts']} A1-A3 texts fire the head; {report['by_type']}")
        return 0
    if args.mode == "guard-cpu":
        report = guard_mode(args)
        write_json(args.json or "docs/log/a45-guard-cpu.json", report)
        say(f"store clause ok (head's decisions withheld): {report['bars']['stored_memory']['ok']}; route clause ok: "
            f"{report['bars']['head_routes']['ok']} {report['bars']['head_routes']['route_changes']}; "
            f"a1a3_gpu_guard_needed {report['bars']['head_routes']['a1a3_gpu_guard_needed']}")
        return 0
    if args.mode == "bench":
        report = bench_mode(args)
        write_json(args.json or "docs/log/a45-bench.json", report)
        return 0
    if args.mode == "blind":
        got = blind_mode(args)
        say(f"{got['n']} items ({got['n_controls']} controls) to {args.judge_file}; key {args.key}")
        return 0
    if args.mode.startswith("v2-"):
        return v2_main(args)
    report = score_mode(args)
    path = Path(args.json or "docs/log/a45.json")
    write_json(path, report)
    path.with_suffix(".md").write_text(score_md(report), encoding="utf-8")
    say(f"passes {report['passes']} (a1a3_gpu_guard_needed {report['a1a3_gpu_guard_needed']}); wrote {path}")
    return 0


def v2_main(args) -> int:
    """Row A45 v2's modes: each writes its artefact (``--json`` or the mode's own path) and says what it found."""
    mode = args.mode
    if mode == "v2-negatives":
        report = v2_negatives_mode(args)
        write_json(args.json or V2_NEGATIVES_JSON, report)
        say(f"task negatives: {report['per_task']}; HumanEval left {report['humaneval']['left']}; disjoint "
            f"{all(report['disjoint'].values())}")
    elif mode == "v2-features":
        report = v2_features_mode(args)
        write_json(args.json or V2_FEATURES_JSON, report)
        say(f"{report['n_texts']} texts read: {report['read']}")
    elif mode == "v2-fit":
        report = v2_fit_mode(args)
        path = Path(args.json or V2_FIT_JSON)
        write_json(path, report)
        path.with_suffix(".md").write_text(v2_fit_md(report), encoding="utf-8")
        say(f"pick {report['pick']}, hold {report['hold']}; G1 recall {report['gates'][G1]['recall_oof']:.3f} at "
            f"{report['gates'][G1]['cut']:.4f}, G2 recall {report['gates'][G2]['recall_oof']:.3f} at "
            f"{report['gates'][G2]['cut']:.4f}; wrote {path}")
    elif mode == "v2-run":
        v2_run_mode(args)
    elif mode == "v2-bench":
        report = v2_bench_mode(args)
        write_json(args.json or V2_BENCH_JSON, report)
        s = report["summary"]
        say(f"the gate fired on {s['pool'].get('fired')} of {s['pool'].get('n')} items (at most {s['fired_max']})")
        if not (s["complete"] and s["fired_ok"]):
            # Failed or unread: the job stops here, before any arm opens the held-out set (configs/a45v2-run.json).
            # Resubmitted, the step resumes and asks only what is missing.
            say("the benchmark guard fails or is unfinished: stopping before the held-out set is opened")
            return GUARD_FAILED
    elif mode == "v2-long":
        state = v2_long_mode(args)
        say(f"long answers: complete {state.get('complete')}, passes {(state.get('verdict') or {}).get('passes')}")
        if not (state.get("complete") and (state.get("verdict") or {}).get("passes")):
            # A turn that raised leaves the guard unread, which stops the job as a failure does.
            say("the long-answer guard fails or is unfinished: stopping before the held-out set is opened")
            return GUARD_FAILED
    elif mode == "v2-bench-plan":
        report = v2_bench_plan_mode(args)
        write_json(args.json or V2_BENCH_PLAN, report)
        say(f"{report['n']} items asked as the shipped line asks them: {not report['differ_from_step9']}; mutant "
            f"refused {report['mutant']['refused']}; ok {report['ok']}")
    elif mode == "v2-guard-cpu":
        report = v2_guard_mode(args)
        write_json(args.json or V2_GUARD_JSON, report)
        say(f"A1-A3 route changes {report['bars']['routes']['route_changes']}; ok {report['bars']['routes']['ok']}")
    elif mode == "v2-bench-score":
        report = v2_bench_score_mode(args)
        write_json(args.json or V2_BENCH_SCORE, report)
        say(f"fired {report['pool']['fired']} of {report['n']}, pool {report['pool']['correct']} against the shipped "
            f"line's {report['pool']['shipped']}; passes {report['passes']}")
    else:
        report = v2_score_mode(args)
        path = Path(args.json or V2_SCORE_JSON)
        write_json(path, report)
        path.with_suffix(".md").write_text(v2_score_md(report), encoding="utf-8")
        say(f"passes {report['passes']}; wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
