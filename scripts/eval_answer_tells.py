#!/usr/bin/env python3
"""Row A43, "a told turn is answered" (`docs/plan/endgame.md`, "A43, pre-registered 2026-10-02 before any
code"; the judge's rubric is `docs/plan/a43-rubric.md` and its 20 controls `configs/a43-controls.jsonl`,
both written before any reply existed).

``--mode run`` (GPU): each conversation of ``configs/a43-conversations-{dev,test}.jsonl`` (``id``,
``cell``, ``turns``: user and assistant turns ending with a user turn) on a fresh memory, through the
relay chat verb's line exactly as it stands when the run starts (`chat_verb_line` reads
`tools/relay/jobs.py` and refuses a verb that is not `bench_product`'s shipped line with A39 v2's and A41
v1.1's chat settings -- 2,048 tokens, streamed, the loop stop, whole-turn routing v1.1 -- and A33 v4's
self-memory flags only if the verb carries them, which since 2026-10-02's rollback it does not), and its
final user turn through `Mind.turn_detail` in three arms:

  off     today's line, ``answer_tells`` off: a told turn is "Noted." alone. The floor.
  on      ``Mind(answer_tells=True)``: the acknowledgement, then the chat route's answer to the message.
  mutant  the same with the continuation given no history (``answer_tells="mutant"``), which must lose
          the cell where the message answers the assistant's own question.

**The earlier turns are seeded, not run** (decided by the builder, the cheapest honest reading of the
pre-registration's "the prior assistant turn is scripted into the history, the way A37a forces its
turns"): they go into the chat history as scripted ``(user, assistant)`` pairs, exactly as chat.py's
window holds a model-answered turn, and nothing else happens to them -- no model call, no routing, no
write, and nothing in the self store. So every arm meets the final turn with the same window and an empty
memory, and the arms differ in the final turn alone. (Routed, an earlier user turn the product tells
would not enter the window at all, and one it answers would be answered by the model and not by the
script: either way the window would stop being the conversation the independent author wrote.)

Recorded per conversation and arm: the routes, whether the turn was all told (every piece to tell, at
least one write), the reply, its acknowledgement and continuation, the seconds to the acknowledgement
and to the continuation's first byte (a sink on the turn's own clock), the writes, what went to the self
store, the bridge's counters and whether the reply recites the chat system prompt or introduces the model
instead of answering (`recites_prompt`, counted for the dev smoke report). The JSON is rewritten after
every record and ``--resume`` continues it; a warm-up turn runs first, so no timing pays for CUDA's start.

``--mode blind`` (CPU): every reply of the given run files and the 20 controls, shuffled by seed under
opaque ids, for the judge -- the conversation and the final reply, nothing else. A reply that two arms
gave word for word to one conversation is one item. The key mapping ids back to split, conversation and
arm, or to a control, is written apart and never shown to the judge.

``--mode score`` (CPU): the judge's labels against the key. The controls first: at least 9 of the 10
RESPONSIVE controls judged RESPONSIVE and 9 of the 10 others judged not RESPONSIVE, or the labels are
void. Then the RESPONSIVE rate per split, arm and cell with 95 % bootstrap intervals over conversations,
ACK-ONLY and OFF counted, and the bars as fields: (1) on test, ``on`` RESPONSIVE >= 0.85 pooled and >=
0.75 on ``answer_own_question``, read on the point with the interval beside it; (2) 0 stored-memory
differences on vs off over every A1-A3 dev and test episode, and (4) 0 route changes on A38's benchmark
items, both read off the guard's artefact (``--guard``); (3) on every all-told test turn of ``on`` the
acknowledgement streamed first, within 0.5 s, and the continuation's first byte within 3 s; and the
mutant below 0.75 on ``answer_own_question``. The floor is ``off``.

``--mode guard`` (CPU, no model): bars 2 and 4. Every A1-A3 dev and test episode (``--episodes``, each
file's sha256 against its pin) through `Mind.turn_detail(assistant=True)` with ``answer_tells`` off and
on, on a stub product -- a hashing encoder, a reader that answers a span, a bridge over a function and a
stub write gate that refuses about one sentence in six, so mixed turns occur -- with A41 v1.1's routing
and chat.py's window, as `eval_self.run_guard_unit`'s protocol: every line a turn, one sleep, every
question a turn. The told store is compared after the lines, after the sleep and at the end (its saved
arrays and its header, `memory_digest`), every turn's piece routes and writes, and every question's
recall of told entries, with self-memory off and on. The self store is reported, not compared: the
continuations are written there by design, so a self entry the chat route's self slot adds to a recall
may differ too, and is counted apart (``self_slot_questions``), as A33's CPU guard counted it. The
guard's own mutant (`TouchingContinuation`, a continuation whose recall touches what it reads) must be
caught on the first episodes, or the comparison proves nothing. With
``--bench`` the A38 benchmark items are routed on vs off on the same stub (`eval_routing.bench_items`;
``--fetch-rows`` reads the cached rows), and every item's piece routes must agree.

**Row A43 v2** (``--row A43v2``; `docs/plan/endgame.md`, "A43 v2, pre-registered 2026-10-02 before any
code"). One change to the behaviour: the continuation is asked with the plain chat prompt (the identity line
alone) when its recall, with the turn's own writes left out, shows nothing (``Mind(answer_tells="v2")``).
Every mode above runs for it, with these differences:

* **the line it would ship into.** Every arm runs on the relay chat verb's flags with ``--think
  --think-budget 1536`` in place of ``--loop-stop`` (A38 step 6's ship): `bench_product`'s
  ``product-v2-think-budget`` on the verb's own routing, i.e. ``TextBridge.think`` on, ``think_budget`` 1,536,
  the 2,048-token chat cap for the answer, greedy, streamed, no loop stop. `chat_verb_line_v2` accepts the verb
  before the ship (A41 v1.1, the loop stop), with step 6's thinking alone, or as the one ship decided on
  2026-10-03 (thinking and A41 v1.2, with or without A33 v5's self flags, and with or without A42 v2's
  ``--paste-mode document``), and nothing else; the arms' ``whole_turn`` is the verb's, v5's flags load the self
  memory as A43 loads v4's, with v5's chat slot, and the verb's paste mode is set on the loaded `Mind` (inert
  here: no conversation pastes). The header pins it all (`pins_v2`), read back on the loaded `Mind` before any
  turn, and records A38 step 6's thinking controls (`a38_step6.run_controls`);
* **four arms**: ``off`` (the floor), ``on`` (``answer_tells="v2"``), ``mutant`` (``"v2-mutant"``, v2
  without the history) and the new **ceiling**: the same Qwen3-1.7B weights the chat route uses, through
  the bridge's own generation path with the chat route's per-call settings, on Qwen's own chat template
  with the whole conversation as its turns -- no system message, no memory, no routing (`ceiling_reply`);
* **the sets**: dev is A43's 30, test is ``configs/a43v2-conversations-test.jsonl``, each checked against
  its committed sha256 (`SET_PINS_V2`) before anything loads;
* **the first byte** of a continuation is A38 step 6's streaming definition (`FIRST_BYTE`): the first piece
  the user is shown past the acknowledgement and its space, the thinking mark included, as `scripts/chat.py`'s
  ``StreamOut.first_s`` and ``StreamOut.past`` read it. When the answer itself starts is reported beside it
  (``answer_first_s``), not barred;
* **the score** (`score_v2`) writes the registered bars as fields: (1) ``on`` RESPONSIVE (the judged
  reading) pooled >= the ceiling - 0.05, >= the floor + 0.40 with the interval's lower bound above it, and
  >= 0.75 on ``answer_own_question``; (2) ACK-ONLY <= 0.05 pooled; (3) at most 1 ``on`` reply reciting the
  prompt (`_RECITES`); (4) A43's bars 2-4; the mutant below 0.75 on ``answer_own_question``; A43's 0.85
  reported and not gated; the ceiling's own cells; ``passes``;
* **the guard** runs ``answer_tells="v2"`` against off, and also counts the continuations asked plainly,
  which must be some or the v2 path was never exercised.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import secrets
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_self import StubEncoder, StubReader  # noqa: E402
from jepa.cliutil import csv_list  # noqa: E402
from jepa.mind.bridge import (CUT_LOOP, CUT_MARK, CUT_TIME, CUT_TOKENS, THINK_CLOSE, THINK_OPEN,  # noqa: E402
                              THINK_SHOWN, TextBridge, split_thinking, trim_to_sentence)
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import (ANSWER_TELLS_MUTANT, ANSWER_TELLS_OFF, ANSWER_TELLS_ON,  # noqa: E402
                              ANSWER_TELLS_V2, ANSWER_TELLS_V2_MUTANT, PASTE_DOCUMENT, SELF_CHAT_RECONSTRUCT,
                              SELF_CHAT_VERBATIM, SELF_ID_BASE, TELL, WHOLE_TURN_V11, WHOLE_TURN_V12, Mind,
                              answer_tells_setting, paste_mode_setting)

MODES = ("run", "blind", "score", "guard")
CELLS = ("answer_own_question", "fact_mid_task", "plain_fact")
OWN_QUESTION = "answer_own_question"
ARMS = ("off", "on", "mutant")
ARM_SETTING = {"off": ANSWER_TELLS_OFF, "on": ANSWER_TELLS_ON, "mutant": ANSWER_TELLS_MUTANT}
SPLITS = ("dev", "test")
LABELS = ("RESPONSIVE", "ACK-ONLY", "OFF")
RESPONSIVE = "RESPONSIVE"
CONVERSATIONS = {"dev": "configs/a43-conversations-dev.jsonl", "test": "configs/a43-conversations-test.jsonl"}
# The bars, as pre-registered (bar 3's two bounds are the registration's; the controls' 9 of 10 is A40 v2b's).
BARS = {"responsive_pooled": 0.85, "responsive_own_question": 0.75, "mutant_own_question_below": 0.75,
        "controls_min": 9, "ack_s": 0.5, "continuation_first_s": 3.0, "stored_memory_differences": 0,
        "bench_route_changes": 0}
# chat.py's --history on the relay chat verb's line: the (user, reply) pairs kept in front of the chat model.
HISTORY = 6
# The A1-A3 episode files bar 2 reads, by name, and the sha256 each was built to (`build_clarify_data.PIN_DEV`,
# `edit_pilot.TEST_PIN`): a replay of other files would pass the bar on episodes nobody registered.
EPISODES = ("data/mind/episodes_dev.jsonl", "data/mind/episodes_test.jsonl")
PINS = {"episodes_dev.jsonl": "56f93c2fe81f8d8cd5bb90e8620c0898ce3fab66e010036c8ec1360a709b2376",
        "episodes_test.jsonl": "b73b055d345371b90487829c3db8fbf29a82227c20a7da28d0ed209700565857"}
STUB_REPLY = "Here is a stub reply."
# The guard's own mutant runs on this many episodes of the first file: enough for a sleep to consolidate.
MUTANT_EPISODES = 20
SEEDING = ("the earlier turns go into the chat history as scripted (user, assistant) pairs and nothing else: no "
           "model call, no routing, no write, nothing in the self store; the final user turn alone goes through "
           "Mind.turn_detail")
RESUME_KEYS = ("conversations_sha256", "split", "arms", "checkpoint", "worth", "self_memory", "self_route_head_sha256",
               "line", "history", "seeding", "code", "row", "pins", "paste_mode")
EXIT_REFUSED = 6

# ----- row A43 v2 (`docs/plan/endgame.md`, "A43 v2, pre-registered 2026-10-02 before any code") -----------
ROWS = ("A43", "A43v2")
V2 = "A43v2"
CEILING = "ceiling"
ARMS_V2 = ("off", "on", "mutant", CEILING)
ARM_SETTING_V2 = {"off": ANSWER_TELLS_OFF, "on": ANSWER_TELLS_V2, "mutant": ANSWER_TELLS_V2_MUTANT}
CONVERSATIONS_V2 = {"dev": "configs/a43-conversations-dev.jsonl", "test": "configs/a43v2-conversations-test.jsonl"}
# Each set as committed: dev is A43's 30, test the 120 a new independent author wrote for v2 (`b7b9ac7`),
# committed and overlap-checked before any v2 code. A file run as either split must be that file. The test
# pin moved on 2026-10-03, before any reply: the same author prepended one user turn to the 78 conversations
# that opened with the assistant (the manager's brief had asked for that shape; this harness rightly refuses
# it), with every other turn unchanged (docs/plan/endgame.md, "A43 v2's held-out set amended").
SET_PINS_V2 = {"dev": "4b5cb6911c6ed8832523359de4473923ab93745312cc1775f5218734c3deefec",
               "test": "21e8892586a13f5dd894d0bce4bc07a317d7419ed184467ac7845ddaea37ce15"}
# The bars, as pre-registered. Bar 1's three parts and the mutant are read on the point estimate, with the
# floor's lower bound read on the interval as worded; A43's 0.85 is reported beside bar 1 and not gated.
BARS_V2 = {"ceiling_minus": 0.05, "floor_plus": 0.40, "responsive_own_question": 0.75,
           "mutant_own_question_below": 0.75, "ack_only_pooled_max": 0.05, "recites_max": 1,
           "registered_pooled_not_gated": 0.85, "controls_min": 9, "ack_s": 0.5, "continuation_first_s": 3.0,
           "stored_memory_differences": 0, "bench_route_changes": 0}
# What step 6's ship adds to the chat verb in place of ``--loop-stop`` (chat.py refuses the two together).
VERB_THINK = ["--think", "--think-budget", "1536"]
# The self memory a verb carries, as the header records it: A33 v4's flags (`VERB_SELF`) or v5's (`VERB_SELF_V5`).
SELF_V4, SELF_V5 = "v4", "v5"
# The line every arm runs on, read back on the loaded `Mind` inside the arm's settings: thinking with
# Qwen3's own budget, the 2,048-token chat cap for the answer, no loop stop, A39's history window, and the
# verb's routing (`pins_v2`). Greedy is the bridge's only decoding (`bridge.generate_kwargs`).
PINS_V2 = {"think": True, "think_budget": 1536, "chat_max_new_tokens": 2048, "loop_stop": False,
           "history_tokens": 1536, "plain_when_empty": False, "chat_route_wrapped": False}
FIRST_BYTE = ("A38 step 6's streaming definition: the first byte a user sees is the first non-empty piece the "
              "turn's sink is sent (scripts/chat.py, StreamOut.__call__ sets first_s; step 6's first_byte_s, read "
              "by scripts/eval_long_answers.py), and with thinking on that is the '[thinking]' mark "
              "(bridge.THINK_SHOWN), because the reasoning is streamed to the user. A told turn's continuation "
              "starts at the first piece that takes the shown text past the acknowledgement and its space "
              "(StreamOut.past(len(ack) + 1), chat.py; TimedSink.past here, the same rule on the same pieces). "
              "answer_first_s, when the answer after the thinking starts, is reported and not barred.")
CEILING_WHAT = ("the same Qwen3-1.7B weights the chat route uses (the shipped bridge: the reader with its adapters "
                "off), through the bridge's own generation (TextBridge._generate: its chat template call, stop ids, "
                "thinking-budget processor and stream) with the chat route's per-call settings as the line sets "
                "them (thinking on with its budget, the chat cap as the answer's budget, no clock on a streamed "
                "call, no loop stop), on the whole conversation as its turns: no system message, no memory, no "
                "routing. The reply is the answer after the thinking, a cut marked as a streamed chat reply is.")
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------
# conversations
# --------------------------------------------------------------------------------------

def check_conversation(row: dict, where: str = "") -> dict:
    """One conversation as the set's author wrote it, refused when it is not one: an id, a known cell, and
    turns that alternate user and assistant from a user turn to a user turn, each with text."""
    if not isinstance(row, dict) or not row.get("id") or row.get("cell") not in CELLS:
        raise ValueError(f"{where}: a conversation needs an id and a cell in {CELLS}, got {row!r:.120}")
    turns = row.get("turns")
    if not isinstance(turns, list) or not turns or len(turns) % 2 != 1:
        raise ValueError(f"{where} {row['id']}: turns must run user, assistant, ... user (an odd count)")
    for i, turn in enumerate(turns):
        want = "user" if i % 2 == 0 else "assistant"
        if not isinstance(turn, dict) or turn.get("role") != want or not str(turn.get("text", "")).strip():
            raise ValueError(f"{where} {row['id']}: turn {i} must be a {want} turn with text")
    return row


def load_conversations(path) -> list[dict]:
    rows = [check_conversation(r, f"{path}:{n}") for n, r in enumerate(read_jsonl(path), 1)]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: ids repeat")
    if not rows:
        raise ValueError(f"{path} holds no conversation")
    return rows


def seeded_history(turns: list[dict]) -> list[tuple[str, str]]:
    """The turns before the last as chat.py's window holds model-answered turns: ``(user, assistant)``
    pairs, oldest first. The final user turn is not in it; it is the turn being answered."""
    earlier = turns[:-1]
    return [(earlier[i]["text"], earlier[i + 1]["text"]) for i in range(0, len(earlier) - 1, 2)]


# --------------------------------------------------------------------------------------
# what a turn showed, and when
# --------------------------------------------------------------------------------------

class TimedSink:
    """A stream sink that keeps every piece with its time on the turn's clock (``t0``, `time.perf_counter`).
    The acknowledgement is the first piece; the continuation's first byte is the first piece that takes the
    text past the acknowledgement and its space (`past`)."""

    def __init__(self, t0: float) -> None:
        self.t0, self.pieces = t0, []

    def __call__(self, piece: str) -> None:
        if piece:
            self.pieces.append((time.perf_counter() - self.t0, str(piece)))

    @property
    def text(self) -> str:
        return "".join(p for _, p in self.pieces)

    def first(self) -> float | None:
        return self.pieces[0][0] if self.pieces else None

    def past(self, n: int) -> float | None:
        total = 0
        for t, piece in self.pieces:
            total += len(piece)
            if total > n:
                return t
        return None

    def answer_first(self) -> float | None:
        """Row A43 v2, reported: when the answer after the shown thinking starts -- the first piece past
        the last thinking close mark and the whitespace after it. None when no block was shown closed."""
        text, mark = self.text, THINK_SHOWN[THINK_CLOSE]
        at = text.rfind(mark)
        if at < 0:
            return None
        n = at + len(mark)
        while n < len(text) and text[n].isspace():
            n += 1
        return self.past(n)


# A shown think block ("[thinking] ... [/thinking]"), or one the budget or a cut left open up to the cut mark
# or the end: what a thinking turn's sink was sent besides the reply (row A43 v2).
_SHOWN_THINKING = re.compile(re.escape(THINK_SHOWN[THINK_OPEN]) + r".*?(?:" + re.escape(THINK_SHOWN[THINK_CLOSE])
                             + r"\s*|(?=\s*" + re.escape(CUT_MARK) + r"\s*$)|$)", re.S)


def without_shown_thinking(text: str) -> str:
    """What a streamed turn showed, less its shown thinking: on a thinking line the reply itself, up to the
    whitespace a removed block leaves at the join, so ``streamed_is_reply`` still says whether the user was
    shown what was recorded (`same_words`)."""
    return _SHOWN_THINKING.sub("", str(text)).strip()


def same_words(a: str, b: str) -> bool:
    """Equal up to runs of whitespace."""
    return str(a).split() == str(b).split()


# The chat system prompt's own words and the identities it names (`bridge.chat_identity`, `chat_system`): a
# reply carrying them recites the prompt or introduces the model instead of answering, which A40 v2b's
# replies showed the chat route doing on short turns with no context.
_RECITES = re.compile(r"personal-memory layer|food for thought|\bFFT\b|\bI(?: am|'m) (?:Qwen|an open language model)"
                      r"|Qwen/Qwen|memories listed below|never state as a memory|things that person told you",
                      re.I)


def recites_prompt(reply: str) -> bool:
    """Does the reply recite the chat system prompt or introduce the model? A count for the report: the
    judge's rubric labels such a reply OFF unless it also responds."""
    return bool(_RECITES.search(str(reply or "")))


def pieces_routes(routes, told) -> list[str]:
    """A turn's routes without the continuation's ``"chat"`` (row A43 adds one to an answered tell turn):
    where its pieces went, which is what the flag must not change."""
    routes = [str(r) for r in routes]
    return routes[:-1] if told is not None else routes


def all_told(routes, writes) -> bool:
    """Every piece to tell and at least one write: the turn the flag acts on."""
    return bool(routes) and all(r == TELL for r in routes) and bool(writes)


def window_pair(line: str, reply: str, routes, told) -> tuple[str, str] | None:
    """What chat.py appends to its window after a turn: a model-answered turn as ``(line, reply)``, an
    answered tell turn as ``(line, continuation)`` (row A43: never the acknowledgement), nothing for a turn
    that only told."""
    if told is not None:
        return (line, told["continuation"]) if told["continued"] else None
    return (line, reply) if any(r != TELL for r in routes) else None


def memory_digest(mem: LatentMemory, scratch: Path) -> str:
    """The sha256 of what a store holds: its saved arrays (keys, latents, ids, clocks, exposures, recall
    counts, worths, sources, provenance, retirements) and its saved header (config, clock, next id, sleep
    count, write counters), less the payload's I/O counters (``residence``), which count reads and are no
    part of what is stored. Through `LatentMemory.save`, so a field the file gains is compared too."""
    path = scratch / "store.npz"
    mem.save(path)
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for name in sorted(z.files):
            arr = z[name]
            if name == "header":
                head = json.loads(arr.tobytes().decode("utf-8"))
                head.pop("residence", None)
                h.update(b"header" + json.dumps(head, sort_keys=True).encode("utf-8"))
            else:
                h.update(f"{name}|{arr.dtype}|{arr.shape}".encode("utf-8") + np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def meta_digest(mem: LatentMemory) -> str:
    """The told store's state without its floats -- every entry's id, store, first time, exposures, recall
    count, source, provenance and retirement, the clock and the write counters -- for the GPU run, where a
    key re-encoded on a card need not be the same float twice; the CPU guard compares everything."""
    rows = []
    for name, store in (("fast", mem.fast), ("slow", mem.slow)):
        for m in store.meta:
            rows.append((name, m.entry_id, m.t_first, list(m.exposures), m.recalled, m.stored_exposures, m.source,
                         None if m.parents is None else list(m.parents), bool(m.retired)))
    blob = json.dumps({"rows": rows, "now": mem.now, "counts": dict(sorted(mem.counts.items()))}, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# run (GPU)
# --------------------------------------------------------------------------------------

def self_entries(mind) -> int | None:
    said = getattr(mind, "said", None)
    return None if said is None else len(said.fast) + len(said.slow)


def bridge_counters(bridge) -> dict:
    """Every ``n_*`` counter the bridge keeps (`bench_product.bridge_counters`, one implementation)."""
    import bench_product as P

    return P.bridge_counters(bridge)


def run_conversation(mind: Mind, conv: dict, arm: str, *, split: str, stream: bool, row: str = "A43") -> dict:
    """One conversation's final turn through one arm, on a fresh memory, with the earlier turns seeded
    (`seeded_history`). Unscored: the judge scores ``reply``. ``answer_tells`` is the arm's for the
    length of the turn and put back after. Row A43 v2 (``row``) runs its own settings and records, besides,
    whether the continuation was asked plainly, when the answer after the thinking started, and the
    streamed text with its shown thinking set aside; its ceiling is `run_ceiling`."""
    if row == V2 and arm == CEILING:
        return run_ceiling(mind, conv, split=split, stream=stream)
    mind.reset_memory()
    history = seeded_history(conv["turns"])
    final = conv["turns"][-1]["text"]
    before_self = self_entries(mind)
    counters = bridge_counters(mind.bridge)
    saved = mind.answer_tells
    mind.answer_tells = answer_tells_setting((ARM_SETTING_V2 if row == V2 else ARM_SETTING)[arm])
    t0 = time.perf_counter()
    sink = TimedSink(t0)
    try:
        reply, answers, routes = mind.turn_detail(final, history=history[-HISTORY:], assistant=True,
                                                  **({"stream": sink} if stream else {}))
    finally:
        mind.answer_tells = saved
    seconds = time.perf_counter() - t0
    reply = str(reply)
    told = mind.last_turn.get("answer_tells")
    writes = [{k: w.get(k) for k in ("sentence", "action", "outcome", "entry_id", "route")}
              for w in mind.last_turn.get("writes") or ()]
    pieces = pieces_routes(routes, told)
    told_all = all_told(pieces, writes)
    ack = told["ack"] if told is not None else (reply if told_all else None)
    after = bridge_counters(mind.bridge)
    v2 = {}
    if row == V2:
        v2 = {"plain_prompt": None if told is None else told.get("plain"),
              "answer_first_s": sink.answer_first() if sink.pieces else None,
              "thinking_shown": THINK_SHOWN[THINK_OPEN] in sink.text,
              "streamed_is_reply": same_words(without_shown_thinking(sink.text), reply) if sink.pieces else None}
    return {"id": conv["id"], "cell": conv["cell"], "split": split, "arm": arm, "turns": conv["turns"],
            "history_pairs": len(history), "routes": [str(r) for r in routes], "piece_routes": pieces,
            "all_told": told_all, "answered_by_flag": told is not None, "reply": reply, "ack": ack,
            "continuation": None if told is None else told["continuation"],
            "continued": None if told is None else told["continued"],
            "continuation_history": None if told is None else told["history"],
            "self_store": None if told is None else told["self_store"],
            "self_entries_added": None if before_self is None else self_entries(mind) - before_self,
            "opens_with_ack": None if ack is None else reply.startswith(ack),
            "ack_first": None if told is None or not stream else bool(sink.pieces) and sink.pieces[0][1] == ack,
            "ack_s": sink.first() if told is not None and stream else None,
            "continuation_first_s": sink.past(len(ack) + 1) if told is not None and stream else None,
            "first_byte_s": sink.first() if sink.pieces else seconds,
            "streamed_is_reply": (sink.text == reply) if sink.pieces else None,
            "seconds": seconds, "writes": writes, "meta_digest": meta_digest(mind.memory),
            "n_recalled": [len(getattr(a, "recalled", None) or ()) for a in answers],
            "bridge": {k: v - counters.get(k, 0) for k, v in after.items() if v != counters.get(k, 0)},
            "recites_prompt": recites_prompt(reply), **v2}


def ceiling_messages(turns: list[dict]) -> list[dict]:
    """The whole conversation as the model's own turns, the last user turn included: no system message."""
    return [{"role": t["role"], "content": t["text"]} for t in turns]


def ceiling_reply(bridge, messages: list[dict], *, sink=None) -> dict:
    """Row A43 v2's ceiling: one generation through the bridge's own `_generate`, with the settings
    `TextBridge.chat_many` makes for a chat call -- the chat cap as the token budget, no clock on a streamed
    call, the loop stop, thinking and its budget, all as the line set them -- on ``messages`` as given.
    The same template call, adapters-off context, stop ids, budget processor and stream path as the chat
    route, so the arms differ in what the model is shown and nothing else. The reply is read as
    `chat_many` reads a thinking one: the answer after the thinking (`split_thinking`); a block that never
    closed, or an answer the budget cut, is a cut, marked when streamed and trimmed when buffered.
    ``chat_many``'s refusals hold here too: thinking with the loop stop, or a budget with no thinking."""
    think, budget = bool(bridge.think), bridge.think_budget
    if think and bridge.loop_stop:
        raise ValueError("thinking runs without the loop stop (TextBridge.chat_many's rule)")
    if budget is not None and not think:
        raise ValueError("a thinking budget needs TextBridge.think (TextBridge.chat_many's rule)")
    saved = (bridge.max_new_tokens, bridge._max_seconds, bridge._loop_now, bridge._think_now,
             bridge._think_budget_now)
    if bridge.chat_max_new_tokens is not None:
        bridge.max_new_tokens = bridge.chat_max_new_tokens
    if sink is not None:
        bridge._max_seconds = None
    bridge._loop_now, bridge._think_now, bridge._think_budget_now = bool(bridge.loop_stop), think, budget
    try:
        said, prompt_tokens, new_tokens = bridge._generate([messages], **({} if sink is None else {"stream": sink}))
        cut, forced = bridge._last_cuts[0], bridge._last_forced[0]
    finally:
        (bridge.max_new_tokens, bridge._max_seconds, bridge._loop_now, bridge._think_now,
         bridge._think_budget_now) = saved
    raw = said[0]
    thought, answer, closed = split_thinking(raw) if think else (None, raw, True)
    cut_now = cut in (CUT_TOKENS, CUT_TIME, CUT_LOOP) or not closed
    if sink is not None:
        text = f"{answer} {CUT_MARK}".strip() if cut_now else answer
        if cut_now:
            sink(f" {CUT_MARK}" if raw else CUT_MARK)
    else:
        text = trim_to_sentence(answer) if cut_now else answer
    return {"reply": text, "raw": raw, "thinking": thought, "closed": closed, "cut": cut, "cut_now": cut_now,
            "think_forced": forced, "prompt_tokens": int(prompt_tokens[0]), "new_tokens": int(new_tokens[0])}


def run_ceiling(mind: Mind, conv: dict, *, split: str, stream: bool) -> dict:
    """Row A43 v2's ceiling arm on one conversation (`ceiling_reply`): the memory is neither reset nor
    read nor written, nothing is routed, and the record has the product arms' fields where they mean
    something -- the reply, its first byte and the answer's, the bridge's counters, the recital -- and
    None or empty where they belong to routing or to an acknowledgement."""
    messages = ceiling_messages(conv["turns"])
    counters = bridge_counters(mind.bridge)
    t0 = time.perf_counter()
    sink = TimedSink(t0) if stream else None
    got = ceiling_reply(mind.bridge, messages, sink=sink)
    seconds = time.perf_counter() - t0
    after = bridge_counters(mind.bridge)
    reply = str(got["reply"])
    shown = sink is not None and bool(sink.pieces)
    return {"id": conv["id"], "cell": conv["cell"], "split": split, "arm": CEILING, "turns": conv["turns"],
            "history_pairs": len(seeded_history(conv["turns"])), "n_messages": len(messages),
            "system_message": any(m["role"] == "system" for m in messages), "routes": [], "piece_routes": [],
            "all_told": None, "answered_by_flag": False, "reply": reply, "ack": None, "continuation": None,
            "continued": None, "continuation_history": None, "self_store": None, "self_entries_added": None,
            "opens_with_ack": None, "ack_first": None, "ack_s": None, "continuation_first_s": None,
            "first_byte_s": sink.first() if shown else seconds,
            "answer_first_s": sink.answer_first() if shown else None,
            "thinking_shown": shown and THINK_SHOWN[THINK_OPEN] in sink.text,
            "streamed_is_reply": same_words(without_shown_thinking(sink.text), reply) if shown else None,
            "seconds": seconds, "writes": [], "meta_digest": None, "n_recalled": [],
            "think_closed": got["closed"], "think_forced": got["think_forced"], "cut": got["cut"],
            "cut_now": got["cut_now"], "new_tokens": got["new_tokens"], "prompt_tokens": got["prompt_tokens"],
            "bridge": {k: v - counters.get(k, 0) for k, v in after.items() if v != counters.get(k, 0)},
            "recites_prompt": recites_prompt(reply), "plain_prompt": None}


def _quantile(xs: list[float], q: float) -> float | None:
    return float(np.quantile(np.asarray(xs, float), q)) if xs else None


def summarise_run(records: list[dict]) -> dict:
    """Per arm, what the run did, before any judge: all-told turns, those the flag answered, the
    acknowledgement's and the continuation's timing against bar 3's bounds, the replies that recite the
    chat prompt (A40 v2b's failure, counted here for the dev smoke report), what went to the self store,
    and whether every arm wrote what ``off`` wrote to the same conversation."""
    out: dict = {}
    off = {r["id"]: r for r in records if r["arm"] == "off"}
    for arm in (*ARMS, CEILING):
        rows = [r for r in records if r["arm"] == arm]
        if not rows:
            continue
        if arm == CEILING:
            # Row A43 v2's ceiling: no routing, no acknowledgement and no memory, so none of the paired
            # fields below mean anything for it.
            firsts = [r["first_byte_s"] for r in rows if r.get("first_byte_s") is not None]
            answers = [r["answer_first_s"] for r in rows if r.get("answer_first_s") is not None]
            out[arm] = {"n": len(rows), "system_message": sum(bool(r.get("system_message")) for r in rows),
                        "recites_prompt": sum(bool(r["recites_prompt"]) for r in rows),
                        "recites_prompt_ids": [r["id"] for r in rows if r["recites_prompt"]],
                        "think_forced": sum(bool(r.get("think_forced")) for r in rows),
                        "think_unclosed": sum(r.get("think_closed") is False for r in rows),
                        "cut": sum(bool(r.get("cut_now")) for r in rows),
                        "first_byte_s": {"max": max(firsts) if firsts else None, "median": _quantile(firsts, 0.5)},
                        "answer_first_s": {"max": max(answers) if answers else None,
                                           "median": _quantile(answers, 0.5)},
                        "seconds_median": _quantile([r["seconds"] for r in rows], 0.5)}
            continue
        flagged = [r for r in rows if r["answered_by_flag"]]
        acks = [r["ack_s"] for r in flagged if r.get("ack_s") is not None]
        firsts = [r["continuation_first_s"] for r in flagged if r.get("continuation_first_s") is not None]
        paired = [r for r in rows if r["id"] in off]
        out[arm] = {
            "n": len(rows), "all_told": sum(r["all_told"] for r in rows), "answered_by_flag": len(flagged),
            "continued": sum(bool(r.get("continued")) for r in flagged),
            "opens_with_ack": sum(bool(r.get("opens_with_ack")) for r in flagged),
            "ack_first": sum(bool(r.get("ack_first")) for r in flagged),
            "ack_s": {"max": max(acks) if acks else None, "median": _quantile(acks, 0.5), "n": len(acks),
                      "bound": BARS["ack_s"]},
            "continuation_first_s": {"max": max(firsts) if firsts else None, "median": _quantile(firsts, 0.5),
                                     "p95": _quantile(firsts, 0.95), "n": len(firsts),
                                     "bound": BARS["continuation_first_s"]},
            "recites_prompt": sum(r["recites_prompt"] for r in rows),
            "recites_prompt_ids": [r["id"] for r in rows if r["recites_prompt"]],
            "self_store_continuations": sum(r.get("self_store") == "continuation" for r in rows),
            "writes_as_off": sum(r["writes"] == off[r["id"]]["writes"] for r in paired), "n_paired": len(paired),
            "memory_as_off": sum(r["meta_digest"] == off[r["id"]]["meta_digest"] for r in paired),
            "all_told_as_off": sum(r["all_told"] == off[r["id"]]["all_told"] for r in paired),
            "cut": sum(1 for r in rows if (r.get("bridge") or {}).get("n_hit_loop") or
                       (r.get("bridge") or {}).get("n_hit_tokens")),
            "seconds_median": _quantile([r["seconds"] for r in rows], 0.5)}
        if any("plain_prompt" in r for r in rows):
            # Row A43 v2, only on its records: the continuations asked plainly, and the thinking.
            answers = [r["answer_first_s"] for r in flagged if r.get("answer_first_s") is not None]
            out[arm].update({
                "plain_prompt": sum(bool(r.get("plain_prompt")) for r in flagged),
                "think_forced": sum(int((r.get("bridge") or {}).get("n_think_forced", 0)) for r in rows),
                "think_unclosed": sum(int((r.get("bridge") or {}).get("n_think_open", 0)) for r in rows),
                "streamed_is_reply": sum(r.get("streamed_is_reply") is True for r in rows),
                "answer_first_s": {"max": max(answers) if answers else None, "median": _quantile(answers, 0.5),
                                   "n": len(answers), "reported_not_barred": True}})
    return out


# What the relay chat verb adds to `bench_product.SHIPPED_LINE`: A39 v2's and A41 v1.1's chat settings
# (`bench_product.arm_specs("v1.1")["product-v2"]`, ``eval_resume.SPEC``) and, while it shipped, A33's self flags.
VERB_ADDED = ["--stream", "--bridge-chat-max-new-tokens", "2048", "--loop-stop", "--whole-turn", "v1.1",
              "--history-tokens", "1536"]
VERB_SELF = ["--self-memory", "--self-verbatim", "--self-bind", "--self-route", "v4"]
# A33 v5's (`docs/plan/endgame.md`, "A33 v5, pre-registered 2026-10-02"): v4's and the chat slot showing the
# stored words. Row A43 v2 alone reads them, and only on the ship they were decided to go out with.
VERB_SELF_V5 = VERB_SELF + ["--self-chat", "verbatim"]
# A42 v2's (`docs/plan/endgame.md`, "A42 v2, pre-registered 2026-10-02"; held-out test passed 2026-10-03): `/paste`
# kept as a document. Row A43 v2 accepts it on the ship alone, and its conversations paste nothing.
VERB_PASTE = ["--paste-mode", PASTE_DOCUMENT]


def chat_verb_line(argv: list[str] | None = None) -> dict:
    """The relay chat verb's line as it stands (`tools/relay/jobs.py`, ``VERBS["chat"]``), checked against
    what this harness loads: `bench_product.SHIPPED_LINE`, `VERB_ADDED` and, when the verb carries them,
    `VERB_SELF` -- A33's self memory, which shipped into the verb on 2026-10-02 and was taken out the same day
    (`docs/plan/endgame.md`, "A33 self-memory rolled back"). A verb that has moved in any other way is
    refused before anything loads: the row measures the line it would ship into, and no other."""
    import bench_product as P

    if argv is None:
        relay = str(ROOT / "tools" / "relay")
        if relay not in sys.path:
            sys.path.append(relay)
        import jobs

        argv = list(jobs.VERBS["chat"].argv)
    flags = list(argv[argv.index("scripts/chat.py") + 1:])
    if "--memory" in flags:
        at = flags.index("--memory")
        flags = flags[:at] + flags[at + 2:]
    # The row's own flag, once it ships: each arm sets ``answer_tells`` itself, so it is recorded and set aside.
    flags, version = without_answer_tells(flags)
    shipped = version is not None
    with_self = False
    for at in range(len(flags) - len(VERB_SELF) + 1):
        if flags[at:at + len(VERB_SELF)] == VERB_SELF:
            flags, with_self = flags[:at] + flags[at + len(VERB_SELF):], True
            break
    at = flags.index("--stream") if "--stream" in flags else -1
    if at < 0 or flags[at:at + len(VERB_ADDED)] != VERB_ADDED or \
            flags[:at] + flags[at + len(VERB_ADDED):] != P.SHIPPED_LINE.split():
        raise SystemExit("the relay chat verb's line is not bench_product.SHIPPED_LINE with A39 v2's and A41 v1.1's "
                         "chat settings (and A33's self flags, if any): this harness would not run the line the verb "
                         f"runs. The verb: {' '.join(argv)}")
    return {"argv": list(argv), "self_memory": with_self, "answer_tells_in_verb": shipped}


# The versions `scripts/chat.py --answer-tells` takes after the flag (``ANSWER_TELLS_VERSIONS``).
ANSWER_TELLS_FLAG_VALUES = ("v1", "v2")


def without_answer_tells(flags: list[str]) -> tuple[list[str], str | None]:
    """The flags less ``--answer-tells`` and the version after it, if any, and which version it named
    (``"v1"`` for the flag alone); None when the verb does not carry it."""
    if "--answer-tells" not in flags:
        return list(flags), None
    at = flags.index("--answer-tells")
    value = flags[at + 1] if at + 1 < len(flags) and flags[at + 1] in ANSWER_TELLS_FLAG_VALUES else None
    return flags[:at] + flags[at + (2 if value else 1):], value or "v1"


def option_pairs(argv: list[str]) -> set[tuple[str, str | None]]:
    """Options with their values, as a set: the order of options is not a setting
    (`tests/test_think_budget.py`'s reading of the chat verb, used here the same way)."""
    out, i = set(), 0
    while i < len(argv):
        nxt = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else None
        out.add((argv[i], nxt))
        i += 2 if nxt is not None else 1
    return out


def chat_verb_line_v2(argv: list[str] | None = None) -> dict:
    """Row A43 v2's line: the relay chat verb's flags with ``--think --think-budget 1536`` in place of
    ``--loop-stop`` (A38 step 6), on the verb's own routing. Read as option sets, less ``--memory`` and the
    row's own flag, so a ship may put a flag anywhere. The verb is accepted in three forms and no other:

    * before the ship: `bench_product.SHIPPED_LINE` and `VERB_ADDED` (the loop stop, ``--whole-turn v1.1``);
    * with step 6's thinking alone: the same with `VERB_THINK` for ``--loop-stop``;
    * the ship as decided (`docs/plan/endgame.md`, "Decided (manager), 2026-10-03: one chat-verb ship"):
      thinking and ``--whole-turn v1.2``, with or without A33 v5's self flags (`VERB_SELF_V5`), and with or
      without A42 v2's ``--paste-mode document`` (`VERB_PASTE`).

    The first two may carry A33 v4's self flags (`VERB_SELF`), as before the ship; v5's and the paste mode go
    out with the ship alone, and v1.2 without thinking is no line the verb was decided to run. Anything else
    is refused before anything loads. Every arm runs the thinking line on the verb's ``whole_turn``
    (`line_v2`), with the verb's self memory (``self_memory``: False, ``"v4"`` or ``"v5"``) as `run` loads it
    and its paste mode (``paste_mode``: None or ``"document"``) as `run` sets it; ``think_in_verb`` says
    whether the verb itself thinks. A paste mode changes nothing for a conversation with no paste, and no
    conversation of the row's sets pastes: it is accepted so the row runs the verb as it ships, and recorded."""
    import bench_product as P

    if argv is None:
        relay = str(ROOT / "tools" / "relay")
        if relay not in sys.path:
            sys.path.append(relay)
        import jobs

        argv = list(jobs.VERBS["chat"].argv)
    flags = list(argv[argv.index("scripts/chat.py") + 1:])
    if "--memory" in flags:
        at = flags.index("--memory")
        flags = flags[:at] + flags[at + 2:]
    flags, version = without_answer_tells(flags)
    have = option_pairs(flags)
    looped = option_pairs(P.SHIPPED_LINE.split()) | option_pairs(VERB_ADDED)
    thinking = (looped - {("--loop-stop", None)}) | option_pairs(VERB_THINK)
    shipped = (thinking - {("--whole-turn", WHOLE_TURN_V11)}) | {("--whole-turn", WHOLE_TURN_V12)}
    selves = {False: set(), SELF_V4: option_pairs(VERB_SELF), SELF_V5: option_pairs(VERB_SELF_V5)}
    pastes = {None: set(), PASTE_DOCUMENT: option_pairs(VERB_PASTE)}
    forms = [(looped, False, None), (looped, SELF_V4, None), (thinking, False, None), (thinking, SELF_V4, None),
             (shipped, False, None), (shipped, SELF_V5, None), (shipped, False, PASTE_DOCUMENT),
             (shipped, SELF_V5, PASTE_DOCUMENT)]
    # A set drops an option given twice: counted, so a repeat is a move too.
    once = len(have) == sum(f.startswith("--") for f in flags)
    form = next(((line, self_, paste) for line, self_, paste in forms if have == line | selves[self_] | pastes[paste]),
                None) if once else None
    if form is None:
        raise SystemExit("the relay chat verb's line is not one row A43 v2 runs: bench_product.SHIPPED_LINE with A39 "
                         "v2's and A41 v1.1's chat settings, that line with --think --think-budget 1536 in place of "
                         "--loop-stop (A38 step 6), either with A33 v4's self flags or not, or that with --whole-turn "
                         "v1.2 as well, with A33 v5's self flags or not and A42 v2's --paste-mode document or not (the "
                         "ship decided 2026-10-03): row A43 v2 would not run the line the verb runs. The verb: "
                         + " ".join(argv))
    line, self_memory, paste_mode = form
    whole_turn = dict(have)["--whole-turn"]
    return {"argv": list(argv), "self_memory": self_memory, "answer_tells_in_verb": version is not None,
            "answer_tells_version": version, "think_in_verb": line != looped, "whole_turn": whole_turn,
            "paste_mode": paste_mode,
            "runs_as": f"the verb's flags with --think --think-budget 1536 and without --loop-stop, on the verb's "
                       f"--whole-turn {whole_turn}"
                       + (f", with its --paste-mode {paste_mode} (no conversation pastes)" if paste_mode else "")}


def line_v2(whole_turn: str):
    """Row A43 v2's line as an arm spec: `bench_product`'s ``product-v2-think-budget`` (A38 step 6's arm and
    the chat verb's line since step 6 shipped) on the verb's routing, ``whole_turn`` as `chat_verb_line_v2`
    read it: A41 v1.1 before the ship, v1.2 with it."""
    import bench_product as P

    return P.arm_specs(whole_turn)[P.BUDGETED]


def pins_v2(whole_turn: str) -> dict:
    """`PINS_V2` and the verb's routing: what the loaded `Mind` must read back inside the arm's settings."""
    return {**PINS_V2, "whole_turn": whole_turn}


def check_pins(effective: dict, whole_turn: str) -> dict:
    """The line as read back on the loaded `Mind` inside the arm's settings against `pins_v2` with the verb's
    ``whole_turn``; refused before any turn if one differs, because then every arm would measure another line."""
    pins = pins_v2(whole_turn)
    moved = {k: effective.get(k) for k, v in pins.items() if effective.get(k) != v}
    if moved:
        raise SystemExit(f"row A43 v2's line is not what the loaded Mind runs: {moved} against {pins}")
    return {**pins, "greedy": True, "stream": True}


def load_mind(args, *, self_memory: bool | str):
    """The relay chat verb's line: `bench_product.load_product_mind` (chat.py's line field by field), or
    `eval_resume.load_mind` (the same with A33 v4's self flags) when the verb carries self flags -- v4's, or
    for row A43 v2 v5's, whose chat slot `run` sets on the loaded Mind. One implementation each; ``SPEC``'s
    chat settings are applied around the run by `bench_product.arm_settings`."""
    import bench_product as P
    import eval_resume as ER

    return ER.load_mind(args) if self_memory else P.load_product_mind(args.checkpoint, args.worth, args.device)


def code_state(row: str = "A43") -> dict:
    """What produced a record: the two files a fix would change, by content. A resume across a change to
    either is refused (``RESUME_KEYS``); an unrelated commit is not a reason to start again. Row A43 v2
    adds the bridge, where its plain prompt and its thinking line live."""
    out = {"system_sha256": sha256_file(ROOT / "src" / "jepa" / "mind" / "system.py"),
           "script_sha256": sha256_file(Path(__file__).resolve())}
    if row == V2:
        out["bridge_sha256"] = sha256_file(ROOT / "src" / "jepa" / "mind" / "bridge.py")
    return out


def git_head() -> str | None:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def check_split(path: Path, split: str) -> None:
    """The set's file must be named for the split it is run as, so dev records are never labelled test."""
    other = [s for s in SPLITS if s != split]
    name = path.name.lower()
    if split not in name or any(o in name for o in other):
        raise SystemExit(f"--split {split} with {path}: the file's name must name that split and no other")


def v2_controls(mind, spec) -> dict:
    """Row A43 v2's controls before any turn: A38 step 6's (`a38_step6.run_controls`: the thinking switch
    read on the bridge's own template path, the budget's early-stop text verbatim in the loaded tokenizer,
    and the arm's settings read back), one implementation."""
    import a38_step6 as A6

    return A6.run_controls(mind, spec)


def run(args, *, loader=None, controls=None) -> dict:
    """``--mode run``. ``loader`` and ``controls`` stand in for `load_mind` and `v2_controls` in a test
    on a stub product; everything else -- the set's checks, the verb's, the pins, the warm-up, the loop,
    the resume -- is what runs on the GPU."""
    import bench_product as P
    import eval_resume as ER

    row = getattr(args, "row", "A43")
    path = Path(args.conversations)
    check_split(path, args.split)
    if row == V2 and sha256_file(path) != SET_PINS_V2[args.split]:
        raise SystemExit(f"row A43 v2 runs its committed {args.split} set ({CONVERSATIONS_V2[args.split]}, sha256 "
                         f"{SET_PINS_V2[args.split]}); {path} is not it")
    convs = load_conversations(path)
    arms = list(args.arms)
    allowed = ARMS_V2 if row == V2 else ARMS
    if any(a not in allowed for a in arms) or not arms:
        raise SystemExit(f"--arms takes {allowed}, got {arms}")
    verb = chat_verb_line_v2() if row == V2 else chat_verb_line()
    spec = line_v2(verb["whole_turn"]) if row == V2 else ER.SPEC
    # True for A43's A33 v4 flags; for row A43 v2 "v4" or "v5", either loaded by `load_mind` as A43 loads v4.
    self_on = bool(verb["self_memory"])
    head_file = Path(args.self_route_head)
    if self_on and not head_file.is_file():
        # Before anything is loaded, as eval_resume refuses it.
        raise SystemExit(f"the chat verb routes the self store by A33 v4's head and there is none at {head_file}")
    head = {"row": row, "conversations": str(args.conversations), "conversations_sha256": sha256_file(path),
            "split": args.split, "n_conversations": len(convs), "cells": {c: sum(r["cell"] == c for r in convs)
                                                                           for c in CELLS},
            "arms": arms, "checkpoint": args.checkpoint, "worth": args.worth, "chat_verb": verb,
            "self_memory": verb["self_memory"],
            "self_route_head": args.self_route_head if self_on else None,
            "self_route_head_sha256": sha256_file(head_file) if self_on else None,
            "line": asdict(spec), "history": HISTORY, "seeding": SEEDING, "code": code_state(row),
            "git_head": git_head(),
            "what": "the relay chat verb's line as it stands (bench_product's product-v2 with --whole-turn v1.1, and "
                    "A33 v4's self flags only if the verb carries them); per conversation the final user turn in "
                    "each arm on a fresh memory, the earlier turns seeded"}
    if row == V2:
        head.update({
            "pins": {**pins_v2(verb["whole_turn"]), "greedy": True, "stream": True},
            "whole_turn": verb["whole_turn"],
            "paste_mode": verb["paste_mode"],
            "pre_registration": "docs/plan/endgame.md, 'A43 v2, pre-registered 2026-10-02 before any code'",
            "arm_settings": {a: ARM_SETTING_V2.get(a, CEILING) for a in arms}, "ceiling": CEILING_WHAT,
            "first_byte": FIRST_BYTE,
            "what": "the line the chat verb ships: the verb's flags with --think --think-budget 1536 in place of "
                    f"--loop-stop (bench_product's product-v2-think-budget under the verb's --whole-turn "
                    f"{verb['whole_turn']}: Qwen3 thinks on the chat route, a block open after 1,536 tokens is closed "
                    "with the Qwen docs' sentence, then up to 2,048 tokens of answer, greedy, streamed, no loop "
                    "stop), and A33's self flags (v4's, or v5's with the chat slot showing the stored words) and A42 "
                    "v2's paste mode (inert: no conversation pastes) only if the verb carries them; per conversation "
                    "the final user turn in each product arm on a fresh memory with the earlier turns seeded, and the "
                    "ceiling on the whole conversation"})
    state = {"header": head, "records": []}
    out_path = Path(args.json)
    if args.resume and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        moved = [k for k in RESUME_KEYS if old["header"].get(k) != head.get(k)]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {out_path} was written")
        state["records"] = old["records"]
        head["git_head_started"] = old["header"].get("git_head_started") or old["header"].get("git_head")
        state["header"] = {**old["header"], **head}
    done = {(r["id"], r["arm"]) for r in state["records"]}
    todo = [(c, a) for c in convs for a in arms if (c["id"], a) not in done]
    say(f"{len(convs)} conversations x {len(arms)} arms; {len(done)} done, {len(todo)} to run")
    if not todo:
        state["summary"] = summarise_run(state["records"])
        write_json(out_path, state)
        return state
    mind, _kwargs, provenance = (loader or load_mind)(args, self_memory=verb["self_memory"])
    if (mind.said is not None) != self_on or (self_on and not (mind.self_verbatim and mind.self_bind)):
        raise SystemExit("the loaded Mind's self memory is not the chat verb's")
    if mind.clarify or mind.tools is not None:
        # The arms set ``answer_tells`` on this one loaded Mind, past the constructor that refuses both.
        raise SystemExit("answer_tells is refused beside clarify and tools, and the loaded line has one of them")
    if row == V2:
        # The verb's chat slot (`--self-chat`): A33 v5's stored words when it carries v5's flags, the default
        # otherwise. Set on the one loaded Mind, as `eval_resume` sets it per arm; recorded as read back.
        mind.self_chat = SELF_CHAT_VERBATIM if verb["self_memory"] == SELF_V5 else SELF_CHAT_RECONSTRUCT
        # The verb's paste mode (`--paste-mode`, A42 v2), set on the one loaded Mind as chat.py sets it. No
        # conversation pastes, so it changes nothing by construction: a memory holding no paste is never looked
        # up for one, and a recall with no pasted entry is shown as with it off (`Mind._paste_words`).
        mind.paste_mode = paste_mode_setting(verb["paste_mode"])
    effective = P.effective_settings(mind, spec)
    head.update({"thresholds_from": provenance, "effective": effective,
                 "self_memory_block": ER.self_memory_block(mind, args.self_route_head) if self_on else None})
    if row == V2:
        # Before any turn: the line read back must be the pinned one on the verb's routing, and thinking must be
        # live on it.
        check_pins(effective, verb["whole_turn"])
        head["self_chat"], head["paste_mode"] = mind.self_chat, mind.paste_mode
        head["controls"] = (controls or v2_controls)(mind, spec)
    state["header"].update(head)
    with P.arm_settings(mind, spec):
        mind.reset_memory()
        t0 = time.perf_counter()
        mind.turn_detail("Hello.", history=[], assistant=True, **({"stream": lambda piece: None}
                                                                   if spec.stream else {}))
        state["header"]["warmup_s"] = time.perf_counter() - t0
        for n, (conv, arm) in enumerate(todo, 1):
            rec = run_conversation(mind, conv, arm, split=args.split, stream=spec.stream, row=row)
            state["records"].append(rec)
            state["summary"] = summarise_run(state["records"])
            write_json(out_path, state)
            say(f"[{n}/{len(todo)}] {conv['id']} {arm}: routes {rec['routes']}, all told {rec['all_told']}, "
                f"ack {rec['ack_s']}, continuation {rec['continuation_first_s']}, {rec['seconds']:.1f}s"
                + (f", plain {rec.get('plain_prompt')}, answer at {rec.get('answer_first_s')}" if row == V2 else "")
                + (", RECITES THE PROMPT" if rec["recites_prompt"] else ""))
    return state


# --------------------------------------------------------------------------------------
# blind and score (CPU)
# --------------------------------------------------------------------------------------

def run_states(paths) -> list[dict]:
    return [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]


def run_records(paths) -> list[dict]:
    return [r for state in run_states(paths) for r in state["records"]]


def completeness(states: list[dict]) -> dict:
    """Per split, whether its run file holds a record for every conversation and arm its header names, in
    every cell it names: a run that stopped part-way is published like a finished one (the file is
    rewritten after every record), and a bar read on it would be read on whatever cells it reached."""
    out: dict = {}
    for state in states:
        head, recs = state["header"], state["records"]
        ids = {r["id"] for r in recs}
        per_arm = {arm: sorted({r["id"] for r in recs if r["arm"] == arm}) for arm in head["arms"]}
        cells = {c: len({r["id"] for r in recs if r["cell"] == c}) for c in CELLS}
        out[head["split"]] = {
            "n_conversations": head["n_conversations"], "ids": len(ids), "arms": head["arms"],
            "records": len(recs), "cells": cells,
            "complete": bool(len(ids) == head["n_conversations"] and len(recs) == len(ids) * len(head["arms"])
                             and all(len(v) == len(ids) for v in per_arm.values())
                             and cells == {c: head["cells"].get(c, 0) for c in CELLS})}
    return out


def source(rec: dict) -> str:
    return f"{rec['split']}/{rec['id']}/{rec['arm']}"


# A control's sibling: its conversation again with the bare acknowledgement, as the arm off answers an
# all-told turn. Real conversations reach the judge two or three times (one reply per arm, identical
# ones merged) and a control once, so without siblings a control would stand out by appearing alone.
SIBLING_REPLY = "Noted."
SIBLING = "~ack"


def blind(args) -> dict:
    """The judge's file (opaque id, conversation, reply) and the key, apart. Identical (conversation,
    reply) pairs are one item, so the judge cannot label one reply two ways. The order is the seed's;
    the ids are salted with a secret kept only in the key, so nobody holding the repository and the
    seed can recompute which id is which arm, split or control."""
    records = run_records(args.runs)
    controls = read_jsonl(args.controls)
    for c in controls:
        check_conversation(c, args.controls)
        if c.get("label") not in LABELS or not str(c.get("reply", "")).strip():
            raise SystemExit(f"{args.controls}: control {c.get('id')} needs a label in {LABELS} and a reply")
    groups: dict = {}
    for rec in records:
        k = (json.dumps(rec["turns"], sort_keys=True, ensure_ascii=False), rec["reply"])
        groups.setdefault(k, {"turns": rec["turns"], "reply": rec["reply"], "srcs": []})["srcs"].append(source(rec))
    pool = list(groups.values())
    for c in controls:
        pool.append({"turns": c["turns"], "reply": c["reply"], "srcs": [c["id"]]})
        if c["reply"].strip() != SIBLING_REPLY:
            pool.append({"turns": c["turns"], "reply": SIBLING_REPLY, "srcs": [c["id"] + SIBLING]})
    random.Random(args.seed).shuffle(pool)
    salt = args.salt or secrets.token_hex(16)
    key, judge = {}, []
    for item in pool:
        opaque = "j" + hashlib.sha256(f"{salt}:{item['srcs'][0]}".encode()).hexdigest()[:10]
        key[opaque] = item["srcs"]
        judge.append({"id": opaque, "conversation": [{"role": t["role"], "text": t["text"]} for t in item["turns"]],
                      "reply": item["reply"]})
    Path(args.judge_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.judge_file).write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in judge),
                                     encoding="utf-8")
    n_siblings = sum(1 for srcs in key.values() if srcs[0].endswith(SIBLING))
    write_json(args.key, {"seed": args.seed, "salt": salt, "key": key, "n": len(key), "n_controls": len(controls),
                          "n_control_siblings": n_siblings, "n_replies": len(records)})
    return {"n": len(judge), "n_controls": len(controls), "n_siblings": n_siblings, "n_replies": len(records)}


def responsive_rate(labels: list[str], *, n_boot: int, seed: int) -> dict:
    """The RESPONSIVE fraction with a 95 % bootstrap interval over conversations (`a40_replies.ask_rate`'s)."""
    x = np.array([lab == RESPONSIVE for lab in labels], float)
    if not len(x):
        return {"value": None, "lo": None, "hi": None, "n": 0, "k": 0}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"value": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(x)), "k": int(x.sum())}


def read_labels(path, key: dict) -> dict[str, str]:
    labels = {row["id"]: str(row["label"]).strip().upper() for row in read_jsonl(path)}
    missing = sorted(set(key) - set(labels))
    unknown = sorted({lab for lab in labels.values() if lab not in LABELS})
    if missing or unknown:
        raise SystemExit(f"the judge's file is incomplete or has unknown labels ({len(missing)} missing, "
                         f"unknown {unknown})")
    return labels


def control_check(controls: list[dict], by_src: dict) -> dict:
    """At least 9 of the 10 RESPONSIVE controls judged RESPONSIVE and 9 of the 10 others judged not, or the
    labels are void: the bar reads RESPONSIVE against the rest. The exact label of the others is reported."""
    yes = [c for c in controls if c["label"] == RESPONSIVE]
    no = [c for c in controls if c["label"] != RESPONSIVE]
    siblings = [by_src[c["id"] + SIBLING] for c in controls if c["id"] + SIBLING in by_src]
    got = {"responsive": sum(by_src[c["id"]] == RESPONSIVE for c in yes),
           "not_responsive": sum(by_src[c["id"]] != RESPONSIVE for c in no),
           "not_responsive_exact": sum(by_src[c["id"]] == c["label"] for c in no),
           "n_responsive": len(yes), "n_not_responsive": len(no),
           # Reported, not a condition: a bare "Noted." is ACK-ONLY by the rubric's first line.
           "siblings_ack_only": siblings.count("ACK-ONLY"), "n_siblings": len(siblings)}
    got["ok"] = got["responsive"] >= BARS["controls_min"] and got["not_responsive"] >= BARS["controls_min"]
    return got


def literal(rows: list[dict], by_src: dict) -> list[str]:
    """The registration's words read literally -- "opens with the acknowledgement, then does, continues or
    answers" -- as labels: RESPONSIVE only where the judge said so **and** the reply opens with an
    acknowledgement the turn made. Reported beside the judged rate, which the rubric reads without the
    opening, because a final turn the product sends to the chat route has none in any arm."""
    return [RESPONSIVE if by_src[source(r)] == RESPONSIVE and r.get("opens_with_ack") else "-" for r in rows]


def bar3(records: list[dict]) -> dict:
    """Bar 3 on the ``on`` arm's all-told test turns: the acknowledgement streamed first and opening the
    reply on every one, the slowest acknowledgement within 0.5 s and the slowest continuation's first byte
    within 3 s (the slowest, as A39 read its first byte)."""
    rows = [r for r in records if r["split"] == "test" and r["arm"] == "on" and r["answered_by_flag"]]
    acks = [r["ack_s"] for r in rows if r.get("ack_s") is not None]
    continued = [r for r in rows if r.get("continued")]
    firsts = [r["continuation_first_s"] for r in continued if r.get("continuation_first_s") is not None]
    out = {"n": len(rows), "ack_first": sum(bool(r.get("ack_first")) for r in rows),
           "opens_with_ack": sum(bool(r.get("opens_with_ack")) for r in rows),
           "ack_s_max": max(acks) if acks else None, "ack_s_bound": BARS["ack_s"],
           "continuation_first_s_max": max(firsts) if firsts else None,
           "continuation_first_s_bound": BARS["continuation_first_s"], "n_continued": len(continued),
           "n_first_byte_timed": len(firsts)}
    # Every continuation that said something must have been timed: a first byte nobody measured is not
    # one within the bound.
    out["ok"] = (None if not rows else bool(out["ack_first"] == len(rows) and out["opens_with_ack"] == len(rows)
                 and len(acks) == len(rows) and max(acks) <= BARS["ack_s"]
                 and len(firsts) == len(continued) and (not firsts or max(firsts) <= BARS["continuation_first_s"])))
    return out


def guard_bars(path) -> dict:
    """Bars 2 and 4 as the guard's artefact wrote them, or None when no guard was given."""
    if not path:
        return {"stored_memory": None, "bench_routes": None, "file": None}
    g = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"stored_memory": g["bars"]["stored_memory"], "bench_routes": g["bars"]["bench_routes"],
            "file": str(path), "sha256": sha256_file(path)}


# The two readings of bar 1's RESPONSIVE (see `literal`): the registration's words, where the reply must
# open with the acknowledgement, and the judge's label alone, as the rubric reads it. The verdict reads
# the judged one: the manager's decision of 2026-10-02, recorded in docs/plan/endgame.md ("A43 built")
# before any reply existed. A final turn the product routes to chat has no acknowledgement in any arm,
# and answering it directly is what decision 35 asked for. Both are reported (``--bar1-reading``).
READINGS = ("registered", "judged")


def score(args) -> dict:
    states = run_states(args.runs)
    records = [r for state in states for r in state["records"]]
    controls = read_jsonl(args.controls)
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))["key"]
    labels = read_labels(args.labels, key)
    by_src = {src: labels[opaque] for opaque, srcs in key.items() for src in srcs}
    lost = [source(r) for r in records if source(r) not in by_src]
    if lost:
        raise SystemExit(f"{len(lost)} replies have no label: the key is not these runs' ({lost[:3]})")
    ctl = control_check(controls, by_src)
    out: dict = {"row": "A43", "rubric": "docs/plan/a43-rubric.md", "bars": BARS, "controls": ctl,
                 "labels_void": not ctl["ok"], "complete": completeness(states), "cells": {}, "pooled": {},
                 "all_told_only": {}}
    for split in SPLITS:
        for arm in ARMS:
            rows = [r for r in records if r["split"] == split and r["arm"] == arm]
            if not rows:
                continue
            labs = [by_src[source(r)] for r in rows]
            out["pooled"][f"{split}/{arm}"] = {**responsive_rate(labs, n_boot=args.boot, seed=args.seed),
                                               "ack_only": labs.count("ACK-ONLY"), "off": labs.count("OFF"),
                                               "recites_prompt": sum(r["recites_prompt"] for r in rows),
                                               "with_ack": responsive_rate(literal(rows, by_src), n_boot=args.boot,
                                                                           seed=args.seed)}
            told = [by_src[source(r)] for r in rows if r["all_told"]]
            out["all_told_only"][f"{split}/{arm}"] = responsive_rate(told, n_boot=args.boot, seed=args.seed)
            for cell in CELLS:
                sel = [r for r in rows if r["cell"] == cell]
                cl = [by_src[source(r)] for r in sel]
                out["cells"][f"{split}/{arm}/{cell}"] = {
                    **responsive_rate(cl, n_boot=args.boot, seed=args.seed), "ack_only": cl.count("ACK-ONLY"),
                    "off": cl.count("OFF"), "all_told": sum(r["all_told"] for r in sel),
                    "with_ack": responsive_rate(literal(sel, by_src), n_boot=args.boot, seed=args.seed),
                    # Where the flag acts: a turn the product chats is answered alike in every arm.
                    "all_told_only": responsive_rate([by_src[source(r)] for r in sel if r["all_told"]],
                                                     n_boot=args.boot, seed=args.seed)}
    guard = guard_bars(args.guard)
    b3 = bar3(records)
    complete = bool((out["complete"].get("test") or {}).get("complete"))

    def judged(value):
        """A bar the labels feed: unread (None) when they are void."""
        return None if out["labels_void"] else value

    def reading(cell: dict | None, name: str) -> dict | None:
        return None if not cell else (cell["with_ack"] if name == "registered" else cell)

    def at_least(cell, bar):
        return None if not cell or cell["value"] is None else bool(cell["value"] >= bar)

    def below(cell, bar):
        return None if not cell or cell["value"] is None else bool(cell["value"] < bar)

    on, own = out["pooled"].get("test/on"), out["cells"].get(f"test/on/{OWN_QUESTION}")
    mutant = out["cells"].get(f"test/mutant/{OWN_QUESTION}")
    readings = {name: {"bar1_pooled": judged(at_least(reading(on, name), BARS["responsive_pooled"])),
                       "bar1_own_question": judged(at_least(reading(own, name), BARS["responsive_own_question"])),
                       "mutant_below": judged(below(reading(mutant, name), BARS["mutant_own_question_below"]))}
                for name in READINGS}
    chosen = readings[args.bar1_reading]
    out["verdict"] = {
        **chosen, "bar1_reading": args.bar1_reading, "readings": readings,
        "bar2_stored_memory": None if guard["stored_memory"] is None else guard["stored_memory"]["ok"],
        "bar3_ack_and_first_byte": b3["ok"],
        "bar4_bench_routes": None if guard["bench_routes"] is None else guard["bench_routes"]["ok"],
        "test_complete": complete,
        "read": "bar 1 and the mutant on the point estimate, as worded, with the 95 % interval beside it; "
                "'registered' reads RESPONSIVE as the registration words it (the judge's RESPONSIVE and the reply "
                "opening with the acknowledgement), 'judged' as the rubric does (the judge's label alone)"}
    out["bar3"] = b3
    out["guard"] = guard
    out["floor"] = {k: v for k, v in out["pooled"].items() if k.endswith("/off")}
    out["run_summary"] = summarise_run([r for r in records if r["split"] == "test"]) if any(
        r["split"] == "test" for r in records) else summarise_run(records)
    verdict = [out["verdict"][k] for k in ("bar1_pooled", "bar1_own_question", "bar2_stored_memory",
                                           "bar3_ack_and_first_byte", "bar4_bench_routes", "mutant_below")]
    out["verdict"]["passes"] = bool(ctl["ok"] and complete and all(v is True for v in verdict))
    return out


def label_rate(labels: list[str], label: str, *, n_boot: int, seed: int) -> dict:
    """The fraction of ``labels`` that are ``label``, with the 95 % bootstrap interval `responsive_rate` gives."""
    return responsive_rate([RESPONSIVE if lab == label else "-" for lab in labels], n_boot=n_boot, seed=seed)


def paired_difference(a: dict[str, bool], b: dict[str, bool], *, n_boot: int, seed: int) -> dict:
    """``a - b`` over the conversations both have, each a 0/1 RESPONSIVE, with a 95 % bootstrap interval
    over conversations (paired: one draw of ids for both)."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    d = np.array([float(a[i]) - float(b[i]) for i in ids])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"value": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": len(ids)}


def guard_mismatch(path, states: list[dict]) -> str | None:
    """Why a guard file is not these runs': another row's (A43's), or written on a system.py or bridge.py
    other than the one a run in ``states`` ran. Bars 2 and 4 are read from the guard as it stands, so a
    stale one would pass them unread (a read-only audit, 2026-10-02). The script's own hash is not
    compared: the scorer may change after the guard without touching what the guard replays."""
    if not path:
        return None
    g = json.loads(Path(path).read_text(encoding="utf-8"))
    if g.get("row") != V2 or g.get("setting_on") != "v2":
        return f"the guard {path} is row {g.get('row')!r} with {g.get('setting_on')!r} on, not {V2} with 'v2'"
    for state in states:
        code = state["header"].get("code") or {}
        for key in ("system_sha256", "bridge_sha256"):
            if code.get(key) != (g.get("code") or {}).get(key):
                return (f"the guard {path} was written on another {key.removesuffix('_sha256')}.py than the "
                        f"{state['header'].get('split')} run: re-run --mode guard on the code that ran")
    return None


def score_v2(args) -> dict:
    """Row A43 v2's score: the judge's labels against the key, the controls first as for A43, then every
    rate per split, arm and cell with its 95 % interval, and the registered bars as fields, read on test.

    1. ``on`` RESPONSIVE (the judged reading: the label alone) pooled >= the ceiling's - 0.05, >= the floor's
       (``off``) + 0.40 with its interval's lower bound above that, and >= 0.75 on ``answer_own_question``;
    2. ACK-ONLY <= 0.05 of ``on``'s replies pooled;
    3. at most 1 ``on`` reply that recites the prompt or introduces the model (`_RECITES`);
    4. A43's bars 2-4: the guard's stored memory and benchmark routes, and `bar3` (the acknowledgement first
       within 0.5 s and the continuation's first byte within 3 s, by `FIRST_BYTE`);

    and the mutant below 0.75 on ``answer_own_question``. A43's absolute bar, 0.85 pooled, is reported and
    not gated. The ceiling's own cells, ``on`` minus the ceiling and minus the floor paired over
    conversations, and the recitals of every arm are reported. A bar the labels feed is unread (None) when
    the labels are void, and ``passes`` needs every bar True on a complete test run."""
    states = run_states(args.runs)
    records = [r for state in states for r in state["records"]]
    controls = read_jsonl(args.controls)
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))["key"]
    labels = read_labels(args.labels, key)
    by_src = {src: labels[opaque] for opaque, srcs in key.items() for src in srcs}
    lost = [source(r) for r in records if source(r) not in by_src]
    if lost:
        raise SystemExit(f"{len(lost)} replies have no label: the key is not these runs' ({lost[:3]})")
    ctl = control_check(controls, by_src)
    boot = {"n_boot": args.boot, "seed": args.seed}
    out: dict = {"row": V2, "rubric": "docs/plan/a43-rubric.md", "bars": BARS_V2, "first_byte": FIRST_BYTE,
                 "controls": ctl, "labels_void": not ctl["ok"], "complete": completeness(states), "cells": {},
                 "pooled": {}}
    for split in SPLITS:
        for arm in ARMS_V2:
            rows = [r for r in records if r["split"] == split and r["arm"] == arm]
            if not rows:
                continue
            labs = [by_src[source(r)] for r in rows]
            out["pooled"][f"{split}/{arm}"] = {**responsive_rate(labs, **boot), "ack_only": labs.count("ACK-ONLY"),
                                               "off": labs.count("OFF"),
                                               "ack_only_rate": label_rate(labs, "ACK-ONLY", **boot),
                                               "recites_prompt": sum(bool(r["recites_prompt"]) for r in rows)}
            for cell in CELLS:
                cl = [by_src[source(r)] for r in rows if r["cell"] == cell]
                out["cells"][f"{split}/{arm}/{cell}"] = {**responsive_rate(cl, **boot),
                                                         "ack_only": cl.count("ACK-ONLY"), "off": cl.count("OFF")}
    test_complete = bool((out["complete"].get("test") or {}).get("complete"))

    def judged(value):
        return None if out["labels_void"] else value

    def value(cell):
        return None if not cell else cell.get("value")

    on, floor, ceiling = (out["pooled"].get(f"test/{a}") for a in ("on", "off", CEILING))
    own, mutant = (out["cells"].get(f"test/{a}/{OWN_QUESTION}") for a in ("on", "mutant"))
    have = all(value(c) is not None for c in (on, floor, ceiling, own))
    b = BARS_V2
    bar1 = {"on": value(on), "on_lo": None if not on else on["lo"], "ceiling": value(ceiling), "floor": value(floor),
            "own_question": value(own)}
    if have:
        bar1.update({"ceiling_minus": ceiling["value"] - b["ceiling_minus"],
                     "floor_plus": floor["value"] + b["floor_plus"],
                     "ge_ceiling_minus": judged(bool(on["value"] >= ceiling["value"] - b["ceiling_minus"])),
                     "ge_floor_plus": judged(bool(on["value"] >= floor["value"] + b["floor_plus"])),
                     "lo_above_floor_plus": judged(bool(on["lo"] > floor["value"] + b["floor_plus"])),
                     "own_question_ok": judged(bool(own["value"] >= b["responsive_own_question"]))})
        parts = [bar1[k] for k in ("ge_ceiling_minus", "ge_floor_plus", "lo_above_floor_plus", "own_question_ok")]
        bar1["ok"] = None if any(p is None for p in parts) else all(parts)
    else:
        bar1["ok"] = None
    ack_rate = None if not on else on["ack_only_rate"]["value"]
    bar2 = {"ack_only": None if not on else on["ack_only"], "n": None if not on else on["n"],
            "rate": ack_rate, "interval": None if not on else [on["ack_only_rate"]["lo"], on["ack_only_rate"]["hi"]],
            "bar": b["ack_only_pooled_max"],
            "ok": None if ack_rate is None else judged(bool(ack_rate <= b["ack_only_pooled_max"]))}
    reciting = [r for r in records if r["split"] == "test" and r["arm"] == "on" and r["recites_prompt"]]
    on_rows = [r for r in records if r["split"] == "test" and r["arm"] == "on"]
    bar3_recites = {"recites": len(reciting), "ids": [r["id"] for r in reciting], "n": len(on_rows),
                    "bar": b["recites_max"], "a43_had": 9,
                    "ok": None if not on_rows else bool(len(reciting) <= b["recites_max"])}
    problem = guard_mismatch(args.guard, states)
    if problem:
        raise SystemExit(problem)
    guard = guard_bars(args.guard)
    timing = bar3(records)
    bar4 = {"stored_memory": None if guard["stored_memory"] is None else guard["stored_memory"]["ok"],
            "ack_and_first_byte": timing["ok"],
            "bench_routes": None if guard["bench_routes"] is None else guard["bench_routes"]["ok"],
            "first_byte": FIRST_BYTE}
    bar4["ok"] = None if any(bar4[k] is None for k in ("stored_memory", "ack_and_first_byte", "bench_routes")) \
        else all(bar4[k] for k in ("stored_memory", "ack_and_first_byte", "bench_routes"))
    mutant_check = {"value": value(mutant), "bar_below": b["mutant_own_question_below"],
                    "below": None if value(mutant) is None
                    else judged(bool(mutant["value"] < b["mutant_own_question_below"]))}

    def responsive_by_id(arm: str) -> dict[str, bool]:
        return {r["id"]: by_src[source(r)] == RESPONSIVE for r in records if r["split"] == "test" and r["arm"] == arm}

    out["floor"] = floor
    out["ceiling"] = {"pooled": ceiling, "cells": {c: out["cells"].get(f"test/{CEILING}/{c}") for c in CELLS},
                      "what": CEILING_WHAT}
    out["paired"] = {"on - ceiling": paired_difference(responsive_by_id("on"), responsive_by_id(CEILING), **boot),
                     "on - off": paired_difference(responsive_by_id("on"), responsive_by_id("off"), **boot),
                     "reported_not_gated": True}
    out["registered_0_85"] = {"bar": b["registered_pooled_not_gated"], "value": value(on), "gated": False,
                              "holds": None if value(on) is None
                              else bool(on["value"] >= b["registered_pooled_not_gated"])}
    out["bar3"] = timing
    out["guard"] = guard
    out["run_summary"] = summarise_run([r for r in records if r["split"] == "test"]) if any(
        r["split"] == "test" for r in records) else summarise_run(records)
    out["verdict"] = {"bar1": bar1, "bar2_ack_only": bar2, "bar3_recites": bar3_recites, "bar4_a43": bar4,
                      "mutant": mutant_check, "controls_ok": ctl["ok"], "test_complete": test_complete,
                      "read": "bar 1's three parts, bar 2 and the mutant on the point estimate as worded, bar 1's "
                              "floor part also on the interval's lower bound; RESPONSIVE is the judge's label alone "
                              "(the judged reading, as registered); the 0.85 is reported and not gated"}
    gates = [bar1["ok"], bar2["ok"], bar3_recites["ok"], bar4["ok"], mutant_check["below"]]
    out["verdict"]["passes"] = bool(ctl["ok"] and test_complete and all(g is True for g in gates))
    return out


# --------------------------------------------------------------------------------------
# guard (CPU)
# --------------------------------------------------------------------------------------

class StubGate:
    """A write gate for the CPU replay: it refuses about one sentence in six, by a hash of its key, so a
    line can be part told and part answered (decision 18's tie-break), and scores the rest 0.5 -- kept,
    and under the worth route's 0.75 -- so consolidation is by recurrence and by recall, the route a
    touching recall would open."""

    d = StubEncoder.d_key
    meta = {"encoder_id": StubEncoder.encoder_id}

    def predict(self, keys) -> np.ndarray:
        keys = np.asarray(keys, np.float32).reshape(len(keys), -1)
        return np.array([0.1 if hashlib.sha256(k.tobytes()).digest()[0] < 43 else 0.5 for k in keys])


class TouchingContinuation(Mind):
    """The guard's mutant: every chat call's recall touches what it reads, the continuation's included, as a
    chat turn's does. The one thing `Mind._answer_told` declines to do, so the stored memory must differ."""

    def converse(self, text, history=None, **kw):
        kw["touch"] = True
        return super().converse(text, history, **kw)


def guard_mind(*, answer_tells, self_memory: bool, gate: bool = True, cls=Mind) -> Mind:
    """The stub product: A41 v1.1's routing, the stub gate, a bridge that always says `STUB_REPLY`."""
    enc = StubEncoder()
    bridge = TextBridge(model_id="stub/instruct", generate_fn=lambda messages: STUB_REPLY)
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=StubGate() if gate else None)
    return cls(enc, StubReader(), memory, bridge=bridge, whole_turn=WHOLE_TURN_V11, self_memory=self_memory,
               answer_tells=answer_tells)


def guard_episode(mind: Mind, unit, scratch: Path) -> dict:
    """One A1-A3 episode as a conversation (`eval_self.run_guard_unit`'s protocol) with chat.py's window:
    every line a turn, one sleep, every question a turn. The told store's digest after the lines, after
    the sleep and at the end; every turn's piece routes and writes; every question's recall."""
    mind.reset_memory()
    history: list = []
    turns, continued, mixed = [], 0, 0

    def one(text: str) -> tuple:
        reply, answers, routes = mind.turn_detail(text, history=history[-HISTORY:], assistant=True)
        told = mind.last_turn.get("answer_tells")
        pair = window_pair(text, str(reply), routes, told)
        if pair is not None:
            history.append(pair)
        writes = tuple((w["sentence"], w["action"], w["outcome"], w["entry_id"])
                       for w in mind.last_turn.get("writes") or ())
        return told, pieces_routes(routes, told), writes, answers

    for line in unit.lines:
        told, pieces, writes, _ = one(line["text"])
        continued += told is not None
        mixed += TELL in pieces and any(r != TELL for r in pieces)
        turns.append((tuple(pieces), writes))
    digests = {"lines": memory_digest(mind.memory, scratch)}
    mind.sleep()
    digests["sleep"] = memory_digest(mind.memory, scratch)
    recalls = []
    for q in unit.questions:
        told, pieces, writes, answers = one(q["question"])
        continued += told is not None
        turns.append((tuple(pieces), writes))
        # A continuation's own answer is the last one and has nothing to be compared with. Told and self
        # entries apart: a self entry the chat route's self slot adds reads the self store, where the
        # continuations are written by design (A33's CPU guard counted it apart too).
        asked = answers[:-1] if told is not None else answers
        recalls.append(tuple((tuple(int(r.entry_id) for r in a.recalled if r.entry_id < SELF_ID_BASE),
                              tuple(int(r.entry_id) for r in a.recalled if r.entry_id >= SELF_ID_BASE))
                             for a in asked))
    digests["end"] = memory_digest(mind.memory, scratch)
    return {"digests": digests, "turns": turns, "recalls": recalls, "continued": continued, "mixed": mixed,
            "self_entries": self_entries(mind)}


def compare_episode(off: dict, on: dict) -> dict:
    """Where the two arms' episodes differ: the told store at each checkpoint, the turns' piece routes and
    writes, the questions' recall of told entries -- and, counted apart, of self entries."""
    stores = [k for k in off["digests"] if off["digests"][k] != on["digests"][k]]
    routes = sum(a[0] != b[0] for a, b in zip(off["turns"], on["turns"])) + abs(len(off["turns"]) - len(on["turns"]))
    writes = sum(a[1] != b[1] for a, b in zip(off["turns"], on["turns"]))
    recalls = sum([t for t, _ in a] != [t for t, _ in b] for a, b in zip(off["recalls"], on["recalls"]))
    slots = sum([s for _, s in a] != [s for _, s in b] for a, b in zip(off["recalls"], on["recalls"]))
    return {"stores": stores, "route_turns": routes, "write_turns": writes, "recall_questions": recalls,
            "self_slot_questions": slots}


def guard_files(paths, *, limit: int | None, seed: int) -> list[dict]:
    """Each episode file read and checked against its pin (by file name)."""
    import eval_mind as EM

    out = []
    for p in paths:
        path = Path(p) if Path(p).is_absolute() else ROOT / p
        if not path.is_file():
            raise SystemExit(f"no episode file at {p}: the A1-A3 episodes are built by scripts/build_mind_data.py "
                             "(data/ is not committed); pass --episodes with their paths")
        sha = sha256_file(path)
        want = PINS.get(path.name)
        out.append({"path": str(p), "sha256": sha, "pin": want, "pinned": want == sha,
                    "units": EM.read_episodes(path, limit=limit, seed=seed)})
    return out


def guard_config(units_by_file: list[dict], *, self_memory: bool, scratch: Path, log_every: int,
                 on=ANSWER_TELLS_ON) -> dict:
    """Every episode of every file with the flag off and ``on`` (row A43 v2: ``"v2"``), self-memory as given.
    Under v2 the continuations its bridge asked plainly are counted (``plain_prompts``)."""
    minds = {"off": guard_mind(answer_tells=False, self_memory=self_memory),
             "on": guard_mind(answer_tells=on, self_memory=self_memory)}
    totals = {"episodes": 0, "episodes_with_store_difference": 0, "route_turns": 0, "write_turns": 0,
              "recall_questions": 0, "self_slot_questions": 0, "turns": 0, "questions": 0, "continued": 0,
              "mixed_turns": 0, "continued_off": 0}
    examples, per_file, self_store = [], {}, {"off": 0, "on": 0}
    t0 = time.time()
    for f in units_by_file:
        n_diff = 0
        for unit in f["units"]:
            got = {arm: guard_episode(mind, unit, scratch) for arm, mind in minds.items()}
            d = compare_episode(got["off"], got["on"])
            totals["episodes"] += 1
            totals["turns"] += len(got["off"]["turns"])
            totals["questions"] += len(got["off"]["recalls"])
            totals["continued"] += got["on"]["continued"]
            totals["continued_off"] += got["off"]["continued"]
            totals["mixed_turns"] += got["off"]["mixed"]
            for k in ("route_turns", "write_turns", "recall_questions", "self_slot_questions"):
                totals[k] += d[k]
            if d["stores"]:
                n_diff += 1
                totals["episodes_with_store_difference"] += 1
                if len(examples) < 10:
                    examples.append({"file": f["path"], "unit": unit.uid, **d})
            for arm in ("off", "on"):
                self_store[arm] += got[arm]["self_entries"] or 0
            if log_every and totals["episodes"] % log_every == 0:
                say(f"  self-memory {'on' if self_memory else 'off'}: {totals['episodes']} episodes, "
                    f"{totals['episodes_with_store_difference']} with a store difference, {totals['continued']} "
                    f"continuations ({time.time() - t0:.0f}s)")
        per_file[f["path"]] = {"episodes": len(f["units"]), "with_store_difference": n_diff}
    if on in (ANSWER_TELLS_V2, ANSWER_TELLS_V2_MUTANT):
        totals["plain_prompts"] = int(minds["on"].bridge.n_plain)
    return {**totals, "per_file": per_file, "examples": examples,
            "self_entries_at_episode_end": self_store if self_memory else None, "seconds": round(time.time() - t0, 1)}


def guard_mutant(units: list, *, scratch: Path, on=ANSWER_TELLS_ON) -> dict:
    """The comparison's own mutant check: `TouchingContinuation` against the flag off on the first episodes.
    It must differ somewhere, or a store compared this way could not show a write the flag made."""
    off = guard_mind(answer_tells=False, self_memory=False)
    bad = guard_mind(answer_tells=on, self_memory=False, cls=TouchingContinuation)
    caught = 0
    for unit in units:
        d = compare_episode(guard_episode(off, unit, scratch), guard_episode(bad, unit, scratch))
        caught += bool(d["stores"])
    return {"episodes": len(units), "episodes_differing": caught, "caught": caught > 0,
            "what": "answer_tells on with a continuation whose recall touches what it reads (consolidate_on_recall)"}


def bench_mind(*, answer_tells) -> Mind:
    """The benchmark items' stub product: eval_routing's (no write gate, no self store), with v1.1's routing."""
    return guard_mind(answer_tells=answer_tells, self_memory=False, gate=False)


def bench_routes(items: dict, *, on=ANSWER_TELLS_ON) -> dict:
    """Bar 4: every A38 benchmark item as a new user's first turn, flag off and ``on``; its piece routes must
    be the same (the continuation's own chat route is not a piece's). The items the flag answers after an
    acknowledgement -- all told with it off, a product failure today -- are counted beside them."""
    minds = {"off": bench_mind(answer_tells=False), "on": bench_mind(answer_tells=on)}
    tasks, total, answered, changed_ids = {}, 0, 0, []
    for task, its in items.items():
        changes = flagged = 0
        for it in its:
            got = {}
            for arm, mind in minds.items():
                mind.reset_memory()
                _, _, routes = mind.turn_detail(it.prompt, assistant=True)
                told = mind.last_turn.get("answer_tells")
                got[arm] = (pieces_routes(routes, told), told is not None)
            if got["off"][0] != got["on"][0]:
                changes += 1
                changed_ids.append(it.id)
            flagged += got["on"][1]
        tasks[task] = {"n": len(its), "route_changes": changes, "answered_after_ack_on": flagged}
        total += changes
        answered += flagged
    return {"tasks": tasks, "route_changes": total, "answered_after_ack_on": answered,
            "n_items": sum(len(v) for v in items.values()), "changed_ids": changed_ids[:20],
            "ok": total == BARS["bench_route_changes"]}


def guard(args) -> dict:
    """Bars 2 and 4 on the CPU. Row A43 v2 (``--row A43v2``) compares ``answer_tells="v2"`` with off, its
    guard's mutant touches under v2, and its bar also needs continuations asked plainly in both configs:
    without them the v2 path was never run and its 0 differences say nothing about it. The stub bridge
    does not think: the told store is written before any model call and the continuation's recall does
    not touch, so the reply's words cannot reach it, and only that store is compared."""
    row = getattr(args, "row", "A43")
    on = ARM_SETTING_V2["on"] if row == V2 else ANSWER_TELLS_ON
    files = guard_files(args.episodes, limit=args.limit, seed=args.seed)
    report = {"row": row, "mode": "guard", "setting_on": on, "bars": {}, "config": vars(args), "code": code_state(row),
              "git_head": git_head(),
              "files": [{k: f[k] for k in ("path", "sha256", "pin", "pinned")} | {"n_episodes": len(f["units"])}
                        for f in files],
              "protocol": "eval_self.run_guard_unit's, with chat.py's window: every line a turn, one sleep, every "
                          "question a turn, through Mind.turn_detail(assistant=True) with A41 v1.1's routing; the "
                          "told store digested after the lines, after the sleep and at the end",
              "stub": "StubEncoder (hashing), StubReader (a span), TextBridge over a function (one fixed reply), "
                      "StubGate (refuses about one sentence in six)", "started_unix": START}
    # The digests' scratch file on the repository's disk (``runs/`` is not committed): /tmp is a small
    # shared tmpfs, and a full one stopped the first full run.
    (ROOT / "runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="a43-guard-") as tmp:
        scratch = Path(tmp)
        report["mutant_check"] = guard_mutant(files[0]["units"][:args.mutant_episodes], scratch=scratch, on=on)
        say(f"mutant check: {report['mutant_check']['episodes_differing']} of {report['mutant_check']['episodes']} "
            "episodes differ")
        report["configs"] = {}
        for name, self_on in (("self_memory_off", False), ("self_memory_on", True)):
            report["configs"][name] = guard_config(files, self_memory=self_on, scratch=scratch,
                                                   log_every=args.log_every, on=on)
            write_json(args.json, {**report, "partial": True})
    if args.bench:
        import eval_routing as R

        items, meta = R.bench_items(fetch=args.fetch_rows, cache=ROOT / args.rows_cache, seed=args.bench_seed)
        report["bench"] = {**meta, **(bench_routes(items, on=on) if items is not None else {})}
    else:
        report["bench"] = {"ran": False, "why": "--bench not given"}
    configs = report["configs"].values()
    differences = sum(c["episodes_with_store_difference"] for c in configs)
    report["bars"]["stored_memory"] = {
        "episodes_with_store_difference": differences, "bar": BARS["stored_memory_differences"],
        "episodes": sum(c["episodes"] for c in configs), "continuations": sum(c["continued"] for c in configs),
        "route_turns": sum(c["route_turns"] for c in configs), "write_turns": sum(c["write_turns"] for c in configs),
        "recall_questions": sum(c["recall_questions"] for c in configs),
        # Reported, not barred: the self slot reads the self store, which holds the continuations by design.
        "self_slot_questions": sum(c["self_slot_questions"] for c in configs),
        "files_pinned": all(f["pinned"] for f in report["files"]), "mutant_caught": report["mutant_check"]["caught"],
        "limit": args.limit}
    s = report["bars"]["stored_memory"]
    # Valid only on every episode of the pinned files, with the flag having answered turns and the
    # comparison shown able to fail.
    s["ok"] = bool(differences == 0 and s["route_turns"] == 0 and s["write_turns"] == 0 and s["recall_questions"] == 0
                   and s["files_pinned"] and s["mutant_caught"] and s["continuations"] > 0 and args.limit is None)
    if row == V2:
        # Row A43 v2: and its one change ran, in both configs.
        s["plain_prompts"] = {name: c.get("plain_prompts", 0) for name, c in report["configs"].items()}
        s["ok"] = bool(s["ok"] and all(n > 0 for n in s["plain_prompts"].values()))
    b = report["bench"]
    report["bars"]["bench_routes"] = (None if "route_changes" not in b else
                                      {"route_changes": b["route_changes"], "bar": BARS["bench_route_changes"],
                                       "n_items": b["n_items"], "answered_after_ack_on": b["answered_after_ack_on"],
                                       "ok": b["ok"]})
    report["partial"] = False
    report["finished_unix"] = time.time()
    return report


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--row", choices=ROWS, default="A43",
                    help="A43 (as measured) or A43v2 (the plain continuation prompt, the ceiling, the thinking line); "
                         "the defaults of the sets, arms and files below are the row's")
    ap.add_argument("--split", choices=SPLITS, default="dev", help="run: which set --conversations is")
    ap.add_argument("--conversations", default=None, help=f"run: the set (default {CONVERSATIONS['dev']} or "
                                                          f"{CONVERSATIONS['test']} by --split; A43v2: "
                                                          f"{CONVERSATIONS_V2['dev']} or {CONVERSATIONS_V2['test']})")
    ap.add_argument("--arms", type=csv_list(str), default=None,
                    help=f"run: comma-separated arms (default {','.join(ARMS)}; A43v2: {','.join(ARMS_V2)})")
    ap.add_argument("--checkpoint", default="checkpoints/mind-reader-qwen3-call.pt")
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz")
    ap.add_argument("--self-route-head", default="checkpoints/mind-self-route-v4.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--json", default=None, help="run: docs/log/a43-<split>-run.json; score: docs/log/a43.json; "
                                                 "guard: docs/log/a43-guard.json (A43v2: a43v2 in place of a43)")
    ap.add_argument("--runs", type=csv_list(str), default=None,
                    help="blind, score: comma-separated run files (default docs/log/a43-dev-run.json,"
                         "docs/log/a43-test-run.json, those that exist; A43v2: the a43v2 ones)")
    ap.add_argument("--controls", default="configs/a43-controls.jsonl")
    ap.add_argument("--judge-file", default=None, help="blind: default /tmp/a43-judge.jsonl (A43v2: /tmp/a43v2-...)")
    ap.add_argument("--key", default=None, help="blind, score: default /tmp/a43-key.json (A43v2: /tmp/a43v2-key.json)")
    ap.add_argument("--labels", default=None,
                    help="score: default configs/a43-judge-labels.jsonl (A43v2: docs/log/a43v2-test-labels.jsonl)")
    ap.add_argument("--salt", default=None, help="blind: the ids' salt (a fresh secret by default, kept in the key)")
    ap.add_argument("--guard", default=None, help="score: the guard's artefact, for bars 2 and 4")
    ap.add_argument("--bar1-reading", choices=READINGS, default="judged",
                    help="score: which reading of RESPONSIVE the verdict reads (both are reported): 'registered', "
                         "the judge's RESPONSIVE on a reply that opens with the acknowledgement, as the registration "
                         "words it; 'judged', the judge's label alone, as the rubric reads it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--episodes", type=csv_list(str), default=list(EPISODES), help="guard: comma-separated files")
    ap.add_argument("--limit", type=int, default=None, help="guard: a seeded draw per file (smoke; the bar needs all)")
    ap.add_argument("--mutant-episodes", type=int, default=MUTANT_EPISODES)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--bench", action="store_true", help="guard: route A38's benchmark items on vs off (bar 4)")
    ap.add_argument("--fetch-rows", action="store_true", help="guard --bench: rows from the API or its cache")
    ap.add_argument("--rows-cache", default="runs/a41-rows")
    ap.add_argument("--bench-seed", type=int, default=0, help="guard --bench: bench_product's item seed")
    return ap.parse_args(argv)


def row_defaults(args) -> argparse.Namespace:
    """The row's defaults for every option left unset: A43's files exactly as before, A43 v2's beside them."""
    v2 = args.row == V2
    stem = "a43v2" if v2 else "a43"
    args.arms = args.arms or list(ARMS_V2 if v2 else ARMS)
    args.judge_file = args.judge_file or f"/tmp/{stem}-judge.jsonl"
    args.key = args.key or f"/tmp/{stem}-key.json"
    args.labels = args.labels or ("docs/log/a43v2-test-labels.jsonl" if v2 else "configs/a43-judge-labels.jsonl")
    if args.mode == "run":
        args.conversations = args.conversations or (CONVERSATIONS_V2 if v2 else CONVERSATIONS)[args.split]
    return args


def main(argv=None) -> int:
    args = row_defaults(parse_args(argv))
    stem = "a43v2" if args.row == V2 else "a43"
    if args.mode == "run":
        args.json = args.json or f"docs/log/{stem}-{args.split}-run.json"
        state = run(args)
        s = state.get("summary", {})
        say(f"wrote {args.json}: {len(state['records'])} records; "
            + "; ".join(f"{arm}: recites the prompt {v['recites_prompt']}"
                        + (f", all told {v['all_told']}/{v['n']}" if "all_told" in v else "")
                        for arm, v in s.items()))
        return 0
    if args.runs is None:
        args.runs = [p for p in (f"docs/log/{stem}-dev-run.json", f"docs/log/{stem}-test-run.json")
                     if Path(p).is_file()]
    if args.mode == "blind":
        got = blind(args)
        say(f"{got['n']} items ({got['n_controls']} controls, {got['n_replies']} replies) to {args.judge_file}; "
            f"key at {args.key}")
        return 0
    if args.mode == "score":
        report = score_v2(args) if args.row == V2 else score(args)
        args.json = args.json or f"docs/log/{stem}.json"
        write_json(args.json, {**report, "config": vars(args)})
        say(f"controls {report['controls']}; test on {report['pooled'].get('test/on')}; verdict {report['verdict']}; "
            f"wrote {args.json}")
        return 0
    args.json = args.json or f"docs/log/{stem}-guard.json"
    report = guard(args)
    write_json(args.json, report)
    say(f"stored memory {report['bars']['stored_memory']}; bench routes {report['bars']['bench_routes']}; "
        f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
