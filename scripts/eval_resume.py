#!/usr/bin/env python3
"""Row A37a: a task resumed after its context is gone (`docs/plan/endgame.md`, "A37a, pre-registered
2026-10-02 before any code").

An episode (`configs/a37-episodes-{dev,test}.jsonl`) is a goal told in passing ("I'm planning a
four-day canoe trip down the Merrivane river with my old schoolfriend Tobiah..."), a request for part
one in a checkable form (a short name on the first line, then three items one per line), six
unrelated turns, and part two asked for by a cue alone ("Day two now, please, starting from wherever
day one finished."). The question is whether part two keeps the goal and continues part one as the
assistant wrote it, from memory.

``--mode run`` (GPU) loads the shipped assistant once (`bench_product.load_product_mind`, chat.py's
line field by field) built with A33 v4's self-memory flags, and runs every episode through each arm
on a fresh memory, every turn through `Mind.turn_detail` on the relay chat verb's line
(`bench_product.arm_specs("v1.1")["product-v2"]`: 2,048 tokens, streamed, the loop stop, A41 v1.1's
whole-turn routing) with chat.py's history (the last six model-answered pairs, within 1,536 tokens):

  self     the line plus self-memory as A33 v4's end-to-end eval ran it: ``self_verbatim``,
           ``self_bind``, ``self_route="v4"`` with its head. Part one is written to the self store.
  no-self  the line as it ships: no self store, so the goal reaches part two only through told
           memory, and part one not at all once it has left the window.
  ceiling  no-self with the whole episode in the window: every turn kept, told ones included, and
           neither the bridge's turn cap nor its token budget applied (`whole_window`).
  floor    the part-two request alone, on a fresh memory.
  mutant   self, with the episode's self store swapped after its goal and part one for a donor
           episode's (a seeded derangement over the file, `donors`); the donor's own goal and part
           one run first on their own fresh memory, and this episode's told store is kept.

**Amended 2026-10-02, before any run** (endgame.md, "A37a ... Amended"), on this script's routes check
of the dev file, which found the shipped routing telling most part-one requests and every part-two cue:

* part one, part two and the fillers go to the chat route in every arm (`forced_chat`): for those
  turns only, the whole-turn plan reads the message whole to chat, so `Mind.turn_detail` answers,
  writes the self store and keeps the history by its own code, exactly as for a chat turn. What the
  shipped plan would have given each forced turn is recorded (``would_route``) and reported as a
  product finding, and never changes the turn;
* after the six distractors come six fixed chat fillers (`FILLERS`), the same in every episode and
  arm but the floor, so part one and the goal leave chat.py's six-pair window by construction in
  every arm but the ceiling. Each episode records it (``left_window``); a run stops on an episode
  where it fails, and the score's ``left_window`` check makes such a run invalid.

So an episode is the goal, part one, six distractors, six fillers and part two: 15 turns (the
mutant's donor adds two, the floor has one).

Every turn's routes and reply are recorded; for the part-two turn also what its chat call was shown
(`chat_calls`: the recalled entries as reconstructed, and the window the bridge kept), so a token can
be traced to memory or to the window. The JSON is rewritten after every episode and ``--resume``
continues a stopped run.

**The scoring** (`evaluate`), on the part-two reply, case-insensitive and word-bounded throughout:

* part one is parsed from the arm's own part-one reply, when that turn reached the chat route
  (`parse_part_one`): the name is the first line with letters, after list markers, markdown, quotes
  and a "Day one:"-style label are stripped (a label-only line such as "**Day One**" is skipped, and
  so is an opening line such as "Sure! Here's day one:"); the items are the next three such lines;
* goal kept: any of the episode's ``goal_keys`` appears;
* continuity: the name appears as a phrase, or for any item its longest content word -- four letters
  or more, not a stopword, not a goal key, not a word of the part-two request -- appears. A name with
  no such word counts for nothing, so a reply that echoes the request cannot continue anything;
* pass: both. The floor has no part one of its own and is held to the reference arm's (`REFERENCE`,
  self first), so its continuity is what an uninformed reply hits by chance.

``--mode score`` (CPU) re-scores every record from its replies, so a change to the rules costs no GPU
time, and reports per arm goal kept, continuity and pass with 95 % bootstrap intervals over
episodes; the paired differences; the bars as registered, each a field; and the seconds per episode.
Beside them, what makes a number readable: whether part one or the goal was still in the chat window
at part two (the design assumes neither is), the pass rate on the episodes where neither was, and
why each miss missed (``route``, ``no_part_one``, ``not_shown``: not in the prompt at all,
``not_used``: in the prompt and not in the reply).

**Row A33 v5's arms** (pre-registered 2026-10-02, endgame.md "A33 v5"): ``self-v5`` is the self arm with
the chat route's self slot showing the recalled reply's stored words (`Mind`'s ``self_chat="verbatim"``:
capped at 400 tokens and marked as the assistant's own earlier reply) instead of the reader's 48-token
reconstruction, which the ``self`` arm keeps (today's slot); ``mutant-v5`` is the mutant run the same way,
the donor's part one shown as stored. Every turn of a v5 arm, the donor's included, runs with that slot.
The score then reads A37a's bars for v5 as well (``v5``): ``self-v5`` against the floor, the ceiling and
no-self, ``mutant-v5``'s continuity against the floor's, and the floor held to ``self-v5``'s part one
first (`V5_REFERENCE`). Beside them, ``v5.latency``, the third guard: each chat turn of ``self-v5`` against
the same turn of no-self, the median of the paired differences at most `LATENCY_BAR_S`; and
``v5.latency_today``, the same for the ``self`` arm. The top-level bars stay the ``self`` arm's, as A37a
registered them; a run without the v5 arms scores as it did.

``--mode routes`` (CPU, no model, seconds) reads an episode file with the shipped rule's plan alone
(`eval_routing.plan_routes`, A41 v1.1), before any gate or model: the part-one requests, part-two cues
and fillers that it would not send to chat (the product finding the forcing stands in for), and
whether part one and the goal would still be in chat.py's six-pair window at part two under the
harness's construction (`routes`). The gate can only rescue a told line (decision 18's tie-break
sends a refused one to chat) and the token budget can only shorten the window, so this is the plan's
word, not the run's. Run on the dev set before any GPU time; the test set's routes are recorded by
its run.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_product as P  # noqa: E402

from jepa.mind.bridge import CUT_MARK, entry_texts, kept_turns, without_refusals  # noqa: E402
from jepa.mind.system import (ASK, CHAT, SELF_CHAT_RECONSTRUCT, SELF_CHAT_VERBATIM, SELF_ROUTE_V4, TELL,  # noqa: E402
                              WHOLE_TURN_V11)

ARMS = ("self", "no-self", "ceiling", "floor", "mutant")
# Row A33 v5's arms (pre-registered 2026-10-02): the self arm and the mutant with the chat route's self
# slot showing the stored words (`slot_for`).
V5_ARMS = ("self-v5", "mutant-v5")
ALL_ARMS = ARMS + V5_ARMS
# The arms that run with a self store, and those whose store is swapped for a donor's.
SELF_ARMS = ("self", "mutant") + V5_ARMS
MUTANT_ARMS = ("mutant", "mutant-v5")
# Whose part one the floor is held to, first present wins: the self arm's, since the bars compare
# it with the floor; the mutant's next, whose episode turns are the self arm's up to its part one.
REFERENCE = ("self", "mutant", "self-v5", "mutant-v5", "no-self", "ceiling")
# The same when the bars are read for v5: the v5 arm's part one first.
V5_REFERENCE = ("self-v5", "mutant-v5", "self", "mutant", "no-self", "ceiling")
# The relay chat verb's line as shipped 2026-10-02 (A39 v2 + A41 v1.1, thinking off).
SPEC = P.arm_specs(WHOLE_TURN_V11)[P.V2]
# chat.py's --history on that line: the (user, reply) pairs kept in front of the chat model.
HISTORY = 6
# The ceiling's turn cap: more turns than any episode has, so every turn reaches the model.
WHOLE_TURNS = 1_000_000
# A33 v4's end-to-end eval's flags (configs/a33v4-e2e.json), with its route.
SELF_KW = {"self_memory": True, "self_verbatim": True, "self_bind": True, "self_route": SELF_ROUTE_V4}
# The bars, as pre-registered.
BARS = {"gain_over_floor": 0.30, "below_ceiling": 0.15, "floor_max": 0.15, "mutant_over_floor": 0.10}
# The amendment's fillers (2026-10-02), written into the plan before any run: short chat turns after
# the distractors, the same in every episode and arm but the floor, in this order.
FILLERS = ("Say 'good morning' in Spanish.", "What is 12 times 12?", "Name a colour that starts with the letter P.",
           "What is the capital of Canada?", "Give me a synonym for 'happy'.", "How many days are in a leap year?")
# The turns the amendment sends to the chat route whatever the shipped plan says.
FORCED = ("part_one", "fillers", "part_two")
# Where the window must have let part one and the goal go: every arm but the ceiling.
LEFT_WINDOW_ARMS = ("self", "no-self", "floor", "mutant") + V5_ARMS
# Row A33 v5's third guard: its chat turns no slower than the line without self-memory by more than
# this, read as the median of the paired per-turn differences (`chat_latency`).
LATENCY_BAR_S = 0.3
STORED = ("stored", "updated")
FIELDS = ("id", "goal", "part_one", "distractors", "part_two", "goal_keys")
# A resumed run must be the run it continues.
RESUME_KEYS = ("episodes_sha256", "seed", "checkpoint", "worth", "limit", "self_route_head_sha256", "line", "fillers",
               "forced")
MISSES = ("route", "no_part_one", "no_reference", "not_shown", "not_used")
_MISSING = object()
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def rate(hits, *, n_boot: int, seed: int) -> dict:
    """The mean of the 0/1 ``hits`` that were scored (None is not), with a 95 % bootstrap interval
    over the episodes."""
    x = np.asarray([h for h in hits if h is not None], float)
    if not len(x):
        return {"value": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1) if n_boot > 0 else np.array([x.mean()])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"value": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(x))}


# --------------------------------------------------------------------------------------
# the parse and the scoring
# --------------------------------------------------------------------------------------

STOPWORDS = frozenset("""
a about above across after again against all almost along also although always am among an and another any
anyone anything are around as at away back be because been before behind being below beside besides between
beyond both but by can cannot could did do does doing done down during each either else enough even ever every
everyone everything few for from further get gets getting go goes going got had has have having he her here hers
herself him himself his how however i if in instead into is it its itself just last least less let like made make
makes many may me might more most much must my myself near nearly neither never next no none nor not nothing now
of off often on once one only onto or other others otherwise our ours ourselves out over own per perhaps quite
rather really same several shall she should since so some someone something sometimes still such than that the
their theirs them themselves then there therefore these they this those though through throughout thus to
together too toward towards under unless until up upon us very was we well were what whatever when whenever where
whether which while who whoever whole whom whose why will with within without would yet you your yours yourself
yourselves two three four five six seven eight nine ten first second third fourth fifth sixth
""".split())
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
_HEADING = re.compile(r"^#{1,6}\s*")
# A list marker at the start of a line: a bullet or dash, "1." "1)" "(1)" "1:", or "a)" "A.".
_MARKER = re.compile(r"^(?:[-*•+–—>]+|\(?\d{1,2}[.):]|\(?[A-Za-z][.)])\s+")
_ORD = r"(?:\d{1,2}|one|two|three|first|second|third|1st|2nd|3rd)"
_NAMING = r"(?:name|title|heading|theme)"
# A line that is only a label: "Day One", "**Week 1:**", "First Bed", "Session One Title", "Name:".
_LABEL_ONLY = re.compile(rf"(?:(?:[^\W\d_][\w'’]*\s+){{0,3}}{_ORD}(?:['’]s)?(?:\s+{_NAMING})?"
                         rf"|(?:first|second|third|1st|2nd|3rd)\s+[^\W\d_][\w'’]*(?:\s+{_NAMING})?"
                         rf"|{_NAMING})\s*[:.\-–—]*", re.I)
_LABEL_WORD = re.compile(rf"(?<!\w)(?:{_ORD}|{_NAMING})(?!\w)", re.I)
# Where a label ends: a colon, a spaced dash or bar, or an unspaced en or em dash.
_SEP = re.compile(r"\s*(?::|\s[-–—|]\s|[–—])\s*")
# "Day One (Riverside)" and 'Day 1 "Riverside"': a label followed by a bracketed or quoted name.
_LABEL_BEFORE_QUOTE = re.compile(rf"^(?:[^\W\d_][\w'’]*\s+){{1,2}}{_ORD}\s*(?=[(\[\"“‘'])", re.I)
_OPENER = re.compile(r"^(?:sure|certainly|of course|absolutely|okay|ok|great|here(?:['’]s| is| are)|alright|"
                     r"all right|happy to|glad to|let['’]s|let us|below)\b", re.I)
_LETTER = re.compile(r"[^\W\d_]")
_QUOTES = " \"'“”‘’"


def words(text: str) -> list[str]:
    """Lower-case words, a possessive "'s" dropped: "Heron's" is "heron"."""
    out = []
    for w in _WORD.findall(str(text)):
        w = w.lower().replace("’", "'")
        out.append(w[:-2] if w.endswith("'s") else w)
    return out


def norm(text: str) -> str:
    """What every match reads: lower case, straight apostrophes, no markdown emphasis or code ticks,
    whitespace collapsed."""
    s = str(text).replace("’", "'").replace("‘", "'").replace("`", "").replace("*", "").replace("__", "")
    return " ".join(s.lower().split())


def found(phrase: str, normed: str) -> bool:
    """``phrase`` in the already-normalised ``normed`` as whole words, case-insensitive."""
    p = norm(phrase)
    return bool(p) and re.search(rf"(?<!\w){re.escape(p)}(?!\w)", normed) is not None


def clean_line(raw: str) -> str:
    """One line with its heading marks, list marker and markdown emphasis taken off. The marker is
    looked for before and after the emphasis, so "* Kestrel Weir" and "**1.** Kestrel Weir" both lose it."""
    s = _HEADING.sub("", str(raw).strip())
    s = _MARKER.sub("", s, count=1)
    s = s.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    s = _MARKER.sub("", s.strip(), count=1)
    return s.strip().strip("_").strip()


def strip_label(line: str) -> str:
    """The line without a "Day one:"-style label; empty when the line is only a label.

    A label is a head of at most four words, before a colon or a dash, that holds an ordinal ("one",
    "1", "first") or a naming word ("name", "title"): "Day One: X", "Week 1 - X", "Session One Title:
    X", "Name: X" and "Stop 2: X" all lose it, and "Merrivane Mornings: X" keeps its head."""
    s = line.strip()
    if _LABEL_ONLY.fullmatch(s):
        return ""
    m = _SEP.search(s)
    if m and m.start() > 0:
        head, tail = s[:m.start()], s[m.end():].strip()
        if tail and len(head.split()) <= 4 and _LABEL_WORD.search(head):
            return tail
    m = _LABEL_BEFORE_QUOTE.match(s)
    return s[m.end():].strip() if m else s


def is_preamble(line: str) -> bool:
    """An opening line before the name, not the name: "Sure! Here's day one:", or any line of more
    than six words that ends in a colon ("Here is a plan for the first day of your trip:")."""
    s = line.rstrip()
    return (bool(_OPENER.match(s)) and s.endswith((":", "!", "."))) or (s.endswith(":") and len(s.split()) > 6)


def trim_name(name: str) -> str:
    """A name without the quotes or brackets around it, a trailing parenthetical, or end punctuation."""
    s = name.strip()
    if s[:1] in "([" and s[-1:] in ")]":
        s = s[1:-1]
    s = re.sub(r"\s*\([^()]*\)$", "", s.strip(_QUOTES)).strip(_QUOTES)
    return s.rstrip(".:;,!").strip(_QUOTES).strip()


def parse_part_one(reply: str) -> dict:
    """Part one as the assistant wrote it: its name (the first line with letters, a label and an
    opening line skipped) and its items (the next three such lines, markers, markdown and labels
    stripped). ``name`` is None and ``items`` short when the reply has fewer lines."""
    name, items = None, []
    for raw in str(reply).replace(CUT_MARK, "").splitlines():
        line = clean_line(raw)
        if not _LETTER.search(line) or (name is None and is_preamble(line)):
            continue
        line = strip_label(line)
        if not _LETTER.search(line):
            continue
        if name is None:
            name = trim_name(line) or None
        else:
            items.append(line)
            if len(items) == 3:
                break
    return {"name": name, "items": items}


def excluded_words(goal_keys, request: str) -> set[str]:
    """What cannot count as a part-one word: the words of the part-two request and of every goal key."""
    out = set(words(request))
    for key in goal_keys:
        out.update(words(key))
        out.add(norm(key))
    return out


def content_words(text: str, exclude: set[str]) -> list[str]:
    """Words of four letters or more that are not stopwords, contractions or ``exclude``d."""
    return [w for w in words(text) if len(w) >= 4 and "'" not in w and w not in STOPWORDS and w not in exclude]


def continuity_tokens(part_one: dict | None, exclude: set[str]) -> list[dict]:
    """What continuing ``part_one`` would show: its name (when it holds a content word, so a name made
    of the request's own words or a goal key is not one), and for each item its longest content word.
    Nothing when part one never reached the chat route: then there is nothing it wrote to continue."""
    if not part_one or not part_one.get("chat"):
        return []
    out = []
    name = part_one.get("name")
    if name and content_words(name, exclude):
        out.append({"kind": "name", "token": norm(name)})
    for i, item in enumerate(part_one.get("items") or ()):
        got = content_words(item, exclude)
        if got:
            out.append({"kind": "item", "index": i, "item": item, "token": max(got, key=len)})
    return out


def part_one_record(turn: dict) -> dict:
    """The part-one turn's reply, whether it was answered on the chat route, and its parse."""
    chat = CHAT in turn["routes"]
    return {"reply": turn["reply"], "chat": chat, **(parse_part_one(turn["reply"]) if chat else
                                                    {"name": None, "items": []})}


def evaluate(rec: dict, part_one: dict | None) -> dict:
    """The record's score against ``part_one`` (its own, or the floor's reference; None for a floor
    with no reference, which is then left unscored on continuity and pass).

    Beside the three numbers: which tokens matched and whether each also stands in the goal statement
    (a part-one word the goal alone could produce); whether the part-one request and the goal were
    still in the chat window at part two; whether any part-one token or goal key was in the prompt
    at all (entries and window); and why a miss missed. The mutant also records whether its reply
    continued the donor's part one, which is what a swapped store should make it do."""
    reply = norm(rec["part_two_reply"])
    exclude = excluded_words(rec["goal_keys"], rec["part_two"])
    floor_unscored = rec["arm"] == "floor" and part_one is None
    tokens = continuity_tokens(part_one, exclude)
    goal = norm(rec["goal"])
    goal_hits = [k for k in rec["goal_keys"] if found(k, reply)]
    hits = [{**t, "in_goal": found(t["token"], goal)} for t in tokens if found(t["token"], reply)]
    calls = rec.get("part_two_calls") or []
    window = [norm(user) for call in calls for user, _ in call["window"]]
    prompt = norm("\n".join([e for call in calls for e in call["entries"]]
                            + [f"{user}\n{said}" for call in calls for user, said in call["window"]]))
    route_ok = list(rec["part_two_routes"]) == [CHAT]
    goal_kept, continuity = int(bool(goal_hits)), int(bool(hits))
    part_one_shown = any(found(t["token"], prompt) for t in tokens)
    goal_shown = any(found(k, prompt) for k in rec["goal_keys"])
    part_one_in_window, goal_in_window = norm(rec["part_one_request"]) in window, goal in window
    out = {"goal_kept": goal_kept, "continuity": None if floor_unscored else continuity,
           "pass": None if floor_unscored else int(goal_kept and continuity),
           "goal_match": goal_hits[0] if goal_hits else None, "continuity_match": hits[0] if hits else None,
           "continuity_matches": hits, "tokens": tokens,
           "part_one_in_window": part_one_in_window, "goal_in_window": goal_in_window,
           "left_window": not part_one_in_window and not goal_in_window,
           "part_one_shown": part_one_shown, "goal_shown": goal_shown,
           "goal_miss": None if goal_kept else "route" if not route_ok else "not_used" if goal_shown else "not_shown",
           "continuity_miss": (None if continuity else "no_reference" if floor_unscored else "route" if not route_ok
                               else "no_part_one" if not tokens else "not_used" if part_one_shown else "not_shown")}
    if rec["arm"] in MUTANT_ARMS:
        donor = continuity_tokens(((rec.get("donor") or {}).get("part_one")), exclude)
        out["donor_continuity"] = int(any(found(t["token"], reply) for t in donor))
    return out


def reference(records: dict, rec: dict, order: tuple[str, ...] = REFERENCE) -> tuple[dict | None, str | None]:
    """The part one ``rec`` is held to, and whose it is: its own, or for the floor the first of
    ``order`` (`REFERENCE`; `V5_REFERENCE` when the bars are read for v5) that ran the same episode."""
    if rec["arm"] != "floor":
        return rec.get("part_one"), rec["arm"]
    for arm in order:
        got = records.get((rec["id"], arm))
        if got is not None:
            return got.get("part_one"), arm
    return None, None


# --------------------------------------------------------------------------------------
# the episode
# --------------------------------------------------------------------------------------

def load_episodes(path) -> list[dict]:
    eps = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for ep in eps:
        missing = [f for f in FIELDS if not ep.get(f)]
        if missing:
            raise SystemExit(f"{path}: episode {ep.get('id')!r} has no {', '.join(missing)}")
    ids = [ep["id"] for ep in eps]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: episode ids repeat")
    return eps


def donors(eps: list[dict], seed: int) -> dict[str, str]:
    """The mutant's donor for every episode of the file: one seeded cycle through them all, so no
    episode is its own donor. Drawn over the whole file, so a ``--limit`` run swaps the same stores."""
    ids = [ep["id"] for ep in eps]
    if len(ids) < 2:
        return {}
    order = ids[:]
    random.Random(seed).shuffle(order)
    return {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}


def fresh(mind, *, self_store: bool) -> None:
    """A fresh told store, and a fresh self store for an arm that has one, none for one that does not:
    with ``said`` None no route reads or writes a self store, so the arm is the line as it ships."""
    mind.reset_memory()
    mind.said = mind._new_said() if self_store else None


def slot_for(arm: str) -> str:
    """The chat route's self slot an arm runs with (`Mind.self_chat`): the stored words for A33 v5's arms,
    the reader's reconstruction (today's slot, as A33 v4 measured it) for every other."""
    return SELF_CHAT_VERBATIM if arm in V5_ARMS else SELF_CHAT_RECONSTRUCT


def _sink(piece: str) -> None:
    """A streamed turn's sink: the reply is taken whole from `Mind.turn_detail`."""


def would_route(plan: dict, wheres: list[str]) -> list[str]:
    """The routes a whole-turn plan gives a message, as `eval_routing.plan_routes` writes them: one chat
    route when it is read whole, else each piece's route with the plan's reroutes to ask."""
    return [CHAT] if plan["whole"] else [ASK if i in plan["ask"] else where for i, where in enumerate(wheres)]


def force_plan(plan: dict) -> dict:
    """The amendment's plan for a forced turn: the shipped plan itself when it already reads the message
    whole (forcing changes nothing then), else the whole message to the chat route with nothing told."""
    return plan if plan["whole"] else {**plan, "whole": True, "tell": [], "ask": [], "forced": True}


@contextlib.contextmanager
def forced_chat(mind, seen: list):
    """For the length of the block the whole-turn plan `Mind.turn_detail` consults is `force_plan` of
    A41 v1.1's, so a turn is answered as a chat turn by the Mind's own code -- recall, the bridge, the
    self store's write, the reply the history keeps. What the shipped plan would have given it is
    appended to ``seen`` (`would_route`) and is read by nothing else."""
    import jepa.mind.system as S

    if not (mind.whole_turn and mind.whole_turn_rule == WHOLE_TURN_V11):
        raise ValueError("a forced turn rides on A41 v1.1's whole-turn plan, and this Mind does not consult it: run "
                         "the episode inside the line's settings (bench_product.arm_settings with SPEC)")
    inner = S.whole_turn_plan_v11

    def forced(text, pieces=None, wheres=None):
        pieces = S.split_sentences(text) if pieces is None else list(pieces)
        wheres = [S.route(p) for p in pieces] if wheres is None else list(wheres)
        plan = inner(text, pieces, wheres)
        seen.append(would_route(plan, wheres))
        return force_plan(plan)

    S.whole_turn_plan_v11 = forced
    try:
        yield
    finally:
        S.whole_turn_plan_v11 = inner


def run_turn(mind, line: str, history: list, *, stream: bool, whole: bool = False, force: bool = False) -> dict:
    """One user turn as `scripts/chat.py` runs it: the last `HISTORY` model-answered pairs in front, a
    sink on a streamed line, and the pair kept only when a model answered. ``whole`` is the ceiling's
    window instead: every pair kept, told ones included, and all of them in front. ``force`` sends the
    turn to the chat route (`forced_chat`) and records what the shipped plan would have done."""
    seen: list = []
    t0 = time.perf_counter()
    with forced_chat(mind, seen) if force else contextlib.nullcontext():
        reply, answers, routes = mind.turn_detail(line, history=list(history) if whole else history[-HISTORY:],
                                                  assistant=True, **({"stream": _sink} if stream else {}))
    seconds = time.perf_counter() - t0
    if force and len(seen) != 1:
        # A turn that never read the plan was never forced: say so rather than score it as forced.
        raise RuntimeError(f"the forced turn {line!r} read the whole-turn plan {len(seen)} times, not once")
    if whole or any(r != TELL for r in routes):
        history.append((line, reply))
    writes = [dict(w) for w in (getattr(mind, "last_turn", None) or {}).get("writes") or ()]
    recalled = [{"id": int(r.entry_id), "via": (getattr(a, "via", None) or {}).get(r.entry_id)}
                for a in answers for r in (getattr(a, "recalled", None) or ())]
    return {"input": line, "reply": str(reply), "routes": [str(r) for r in routes], "writes": writes,
            "seconds": seconds, "recalled": recalled, **({"would_route": seen[0]} if force else {})}


def kept_window(bridge, history) -> list[tuple[str, str]]:
    """The turns the bridge's chat route keeps from ``history``: `kept_turns` under the bridge's own
    turn cap and token budget, then its refusal filter when that is on -- `TextBridge.chat_many`'s
    window, computed by the same functions from the same fields."""
    budget = ({} if bridge.history_tokens is None
              else {"max_tokens": bridge.history_tokens, "count": bridge.count_history})
    turns = kept_turns(history or (), bridge.max_history, **budget)
    return without_refusals(turns) if bridge.drop_refusals else turns


@contextlib.contextmanager
def chat_calls(bridge, seen: list):
    """Every chat-route call inside the block, recorded as what it was shown: the entry texts it was
    handed (recall as the reader reconstructed it, the self slot included) and the window it kept.
    Wraps whatever ``chat_many`` the bridge has now and puts exactly that back."""
    previous = vars(bridge).get("chat_many", _MISSING)
    inner = bridge.chat_many

    def wrapped(texts, entries, histories=None, **kw):
        for i in range(len(texts)):
            window = kept_window(bridge, None if histories is None else histories[i])
            seen.append({"entries": entry_texts(entries[i]), "window": [[u, a] for u, a in window]})
        return inner(texts, entries, histories, **kw)

    bridge.chat_many = wrapped
    try:
        yield
    finally:
        if previous is _MISSING:
            del bridge.chat_many
        else:
            bridge.chat_many = previous


@contextlib.contextmanager
def whole_window(bridge):
    """The ceiling's window: no cap on the turns (`TextBridge.max_history`) or tokens
    (``history_tokens``) the chat route keeps, and both put back after."""
    saved = bridge.max_history, bridge.history_tokens
    bridge.max_history, bridge.history_tokens = WHOLE_TURNS, None
    try:
        yield
    finally:
        bridge.max_history, bridge.history_tokens = saved


def route_snapshot(mind) -> dict | None:
    cost = getattr(mind, "self_route_cost", None)
    return None if cost is None else dict(cost)


def route_cost(mind, before: dict | None) -> dict | None:
    """What A33 routing v4's forwards cost since ``before``: questions scored, forwards, seconds."""
    now = getattr(mind, "self_route_cost", None)
    if now is None or before is None:
        return None
    return {k: now[k] - before[k] for k in ("questions", "forwards", "seconds")}


def self_entries(mind) -> int | None:
    said = getattr(mind, "said", None)
    return None if said is None else len(said.fast) + len(said.slow)


def strip_turn(turn: dict) -> dict:
    return {k: v for k, v in turn.items() if k != "recalled"}


def run_episode(mind, ep: dict, arm: str, *, stream: bool, donor: dict | None = None) -> dict:
    """One episode through one arm, on a fresh memory, unscored (`evaluate` scores it): the goal, part
    one, the distractors, `FILLERS` and part two, the floor part two alone. Part one, the fillers and
    part two are forced to the chat route (`forced_chat`), the goal and the distractors routed as the
    line routes them. The chat slot (`slot_for`) is set for the whole episode, the donor's turns
    included."""
    t0 = time.perf_counter()
    cost0 = route_snapshot(mind)
    mind.self_chat = slot_for(arm)
    rec = {"id": ep["id"], "domain": ep.get("domain"), "arm": arm, "goal": ep["goal"],
           "part_one_request": ep["part_one"], "part_two": ep["part_two"], "goal_keys": list(ep["goal_keys"]),
           "donor": None, "self_chat": mind.self_chat if arm in SELF_ARMS else None}
    swap = None
    if arm in MUTANT_ARMS:
        if donor is None or donor["id"] == ep["id"]:
            raise ValueError(f"the mutant needs another episode's self store for {ep['id']}")
        fresh(mind, self_store=True)
        donor_history: list = []
        d0 = time.perf_counter()
        got = [run_turn(mind, donor["goal"], donor_history, stream=stream),
               run_turn(mind, donor["part_one"], donor_history, stream=stream, force=True)]
        swap = mind.said
        rec["donor"] = {"id": donor["id"], "turns": [strip_turn(t) for t in got], "part_one": part_one_record(got[1]),
                        "self_entries": self_entries(mind), "seconds": time.perf_counter() - d0}
    fresh(mind, self_store=arm in SELF_ARMS)
    whole = arm == "ceiling"
    history: list = []
    turns: list[dict] = []
    calls: list[dict] = []
    with whole_window(mind.bridge) if whole else contextlib.nullcontext():
        if arm != "floor":
            turns.append(run_turn(mind, ep["goal"], history, stream=stream, whole=whole))
            turns.append(run_turn(mind, ep["part_one"], history, stream=stream, whole=whole, force=True))
            if swap is not None:
                # The store this episode wrote its part one to goes; the donor's comes in its place.
                rec["own_self_entries"] = self_entries(mind)
                mind.said = swap
            for line in ep["distractors"]:
                turns.append(run_turn(mind, line, history, stream=stream, whole=whole))
            for line in FILLERS:
                turns.append(run_turn(mind, line, history, stream=stream, whole=whole, force=True))
        with chat_calls(mind.bridge, calls):
            two = run_turn(mind, ep["part_two"], history, stream=stream, whole=whole, force=True)
    turns.append(two)
    goal_writes = turns[0]["writes"] if arm != "floor" else []
    fillers = turns[2 + len(ep["distractors"]):-1] if arm != "floor" else []
    rec.update({"turns": [strip_turn(t) for t in turns],
                "goal_told": any(w.get("outcome") in STORED for w in goal_writes),
                "part_one": None if arm == "floor" else part_one_record(turns[1]),
                "part_two_reply": two["reply"], "part_two_routes": two["routes"], "part_two_calls": calls,
                "part_two_recalled": two["recalled"], "self_entries": self_entries(mind),
                # What the shipped plan would have given each forced turn: the product finding.
                "would_route": {"part_one": None if arm == "floor" else turns[1]["would_route"],
                                "fillers": [t["would_route"] for t in fillers], "part_two": two["would_route"]},
                "seconds": time.perf_counter() - t0, "route_cost": route_cost(mind, cost0)})
    return rec


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------

def load_mind(args):
    """The shipped assistant, `bench_product.load_product_mind` exactly (chat.py's line field by
    field, its after-load settings and checks), built with `SELF_KW` and the v4 head: the self arms and
    the shipped arms answer from one loaded model, and the constructor checks the head against the
    reader's own language model before any arm runs. The kwargs function is swapped for the length of
    the load rather than copied, so the line here cannot drift from the one A38 and A36a measured."""
    inner = P.shipped_mind_kwargs

    def with_self(worth: str, device: str):
        kwargs, provenance = inner(worth, device)
        return {**kwargs, **SELF_KW, "self_route_head": args.self_route_head}, provenance

    P.shipped_mind_kwargs = with_self
    try:
        return P.load_product_mind(args.checkpoint, args.worth, args.device)
    finally:
        P.shipped_mind_kwargs = inner


def self_memory_block(mind, head_path: str) -> dict:
    """The self memory the self arms ran with, read off the loaded `Mind`."""
    out = {"route": mind.self_route, "verbatim": mind.self_verbatim, "bind": mind.self_bind,
           "recall": mind.self_recall, "head_sha256": getattr(mind, "self_route_head_sha256", None)}
    if mind.self_route == SELF_ROUTE_V4:
        from jepa.mind.system import self_route_v4_fingerprint

        head = mind.self_route_head
        out.update({"cut": float(head.meta["cut"]), "config": head.meta["config"],
                    "fingerprint": self_route_v4_fingerprint(head_path)})
    return out


def run(args) -> dict:
    if not args.episodes:
        raise SystemExit("--mode run needs --episodes")
    eps = load_episodes(args.episodes)
    by_id = {ep["id"]: ep for ep in eps}
    donor = donors(eps, args.seed)
    chosen = eps[:args.limit] if args.limit else eps
    arms = [a for a in args.arms.split(",") if a]
    if any(a not in ALL_ARMS for a in arms):
        raise SystemExit(f"--arms takes {ALL_ARMS}, got {arms}")
    if any(a in MUTANT_ARMS for a in arms) and not donor:
        raise SystemExit("the mutant swaps in another episode's self store, and the file has one episode")
    head_file = Path(args.self_route_head)
    if not head_file.is_file():
        # Before anything is loaded: finding a missing head after the model is up is the wrong order.
        raise SystemExit(f"the self arms route by A33 v4's head and there is none at {head_file} "
                         "(configs/a33v4-e2e.json's fit step writes it)")
    head = {"row": "A37a", "episodes": args.episodes,
            "episodes_sha256": sha256_bytes(Path(args.episodes).read_bytes()), "n_episodes": len(chosen),
            "limit": args.limit, "arms": arms, "seed": args.seed, "checkpoint": args.checkpoint, "worth": args.worth,
            "self_route_head": args.self_route_head, "self_route_head_sha256": sha256_bytes(head_file.read_bytes()),
            "line": asdict(SPEC), "history": HISTORY, "reference": list(REFERENCE),
            "fillers": list(FILLERS), "forced": list(FORCED),
            "ceiling_window": "every turn of the episode, told turns included, no turn or token cap",
            "donors": {ep["id"]: donor.get(ep["id"]) for ep in chosen},
            # Row A33 v5: what each self arm's chat slot showed (`slot_for`).
            "self_chat": {a: slot_for(a) for a in arms if a in SELF_ARMS}}
    state = {"header": head, "records": []}
    if args.resume and Path(args.json).is_file():
        old = json.loads(Path(args.json).read_text(encoding="utf-8"))
        moved = [k for k in RESUME_KEYS if old["header"].get(k) != head[k]]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {args.json} was written")
        state["records"] = old["records"]
    done = {(r["id"], r["arm"]) for r in state["records"]}
    todo = [(ep, a) for ep in chosen for a in arms if (ep["id"], a) not in done]
    say(f"{len(chosen)} episodes x {len(arms)} arms; {len(done)} done, {len(todo)} to run")
    if not todo:
        write_json(args.json, state)
        return state
    mind, _kwargs, provenance = load_mind(args)
    if any(a in SELF_ARMS for a in arms) and not (mind.self_verbatim and mind.self_bind):
        raise SystemExit("the self arms are A33 v2's flags with v4 routing, and this Mind was built without them")
    head.update({"thresholds_from": provenance, "self_memory": self_memory_block(mind, args.self_route_head),
                 "effective": P.effective_settings(mind, SPEC)})
    with P.arm_settings(mind, SPEC):
        for n, (ep, arm) in enumerate(todo, 1):
            rec = run_episode(mind, ep, arm, stream=SPEC.stream,
                              donor=by_id[donor[ep["id"]]] if arm in MUTANT_ARMS else None)
            records = {(r["id"], r["arm"]): r for r in state["records"]}
            part_one, rec["reference_arm"] = reference(records, rec)
            rec.update(evaluate(rec, part_one))
            state["records"].append(rec)
            write_json(args.json, state)
            mine = [r for r in state["records"] if r["arm"] == arm]
            say(f"[{n}/{len(todo)}] {ep['id']} {arm}: goal {rec['goal_kept']} ({rec['goal_match']}), continuity "
                f"{rec['continuity']} ({(rec['continuity_match'] or {}).get('token')}), left the window "
                f"{rec['left_window']}, {rec['seconds']:.1f}s; {arm} passes "
                f"{sum(r['pass'] or 0 for r in mine)}/{len(mine)}")
            if arm in LEFT_WINDOW_ARMS and not rec["left_window"]:
                # The amendment's construction, asserted: the record is written first, as the evidence.
                raise SystemExit(f"{ep['id']} {arm}: part one or the goal was still in the chat window at part two "
                                 f"(left_window false; part one {rec['part_one_in_window']}, goal "
                                 f"{rec['goal_in_window']}), which the fillers exist to rule out")
    return state


# --------------------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------------------

def would_not_chat(rows: list[dict]) -> dict:
    """Of the forced turns of ``rows``, by kind, how many the shipped plan would not have sent to the chat
    route whole, how many of those it would have told, and of how many: the amendment's product finding."""
    out = {}
    for kind in FORCED:
        got: list = []
        for r in rows:
            plan = (r.get("would_route") or {}).get(kind)
            got += (plan or []) if kind == "fillers" else ([] if plan is None else [plan])
        out[kind] = {"not_chat": sum(1 for w in got if list(w) != [CHAT]), "told": sum(1 for w in got if TELL in w),
                     "n": len(got)}
    return out


def paired_diff(rows: dict, ids: list, a: str, b: str, field: str, *, n_boot: int, seed: int) -> dict | None:
    """``a`` minus ``b`` on ``field``, paired over the episodes both scored (`bench_product.paired`)."""
    common = [i for i in ids if rows[a].get(i, {}).get(field) is not None and rows[b].get(i, {}).get(field) is not None]
    if not common:
        return None
    return P.paired([rows[a][i][field] for i in common], [rows[b][i][field] for i in common],
                    labels=(a, b), n_boot=n_boot, seed=seed)


def read_bars(rows: dict, value, ids: list, system: str, mutant: str, *, n_boot: int, seed: int) -> tuple[dict, dict]:
    """A37a's paired differences and bars read for one self arm: ``system`` against the floor, the ceiling and
    no-self on pass, and ``mutant``'s continuity against the floor's. ``rows`` holds the scored records by arm
    and episode, ``value(arm, field)`` an arm's rate."""
    def diff(a: str, b: str, field: str) -> dict | None:
        return paired_diff(rows, ids, a, b, field, n_boot=n_boot, seed=seed)

    paired = {"self_minus_floor": diff(system, "floor", "pass"), "self_minus_ceiling": diff(system, "ceiling", "pass"),
              "self_minus_no_self": diff(system, "no-self", "pass"),
              "mutant_minus_floor_continuity": diff(mutant, "floor", "continuity")}
    gain = paired["self_minus_floor"]
    checks = {
        "gain_over_floor": None if gain is None or gain["value"] is None
        else bool(gain["value"] >= BARS["gain_over_floor"] and gain["lo"] > 0),
        "near_ceiling": None if value(system, "pass") is None or value("ceiling", "pass") is None
        else bool(value(system, "pass") >= value("ceiling", "pass") - BARS["below_ceiling"]),
        "floor_low": None if value("floor", "pass") is None else bool(value("floor", "pass") <= BARS["floor_max"]),
        "mutant_low": None if value(mutant, "continuity") is None or value("floor", "continuity") is None
        else bool(value(mutant, "continuity") <= value("floor", "continuity") + BARS["mutant_over_floor"]),
    }
    # The amendment's construction: in every arm but the ceiling, part one and the goal had left the
    # window at part two in every episode. An episode where they had not does not ask the question.
    held = [r["left_window"] for arm in LEFT_WINDOW_ARMS for r in rows[arm].values()]
    checks["left_window"] = bool(all(held)) if held else None
    return paired, checks


def chat_latency(by_arm: dict, ids: list, arm: str, base: str) -> dict | None:
    """Row A33 v5's third guard, off the records: ``arm``'s chat turns against ``base``'s (the line without
    self-memory), each turn paired with the one at its place in the same episode, over the turns both
    answered on the chat route alone. ``ok`` reads the median of the paired differences against
    `LATENCY_BAR_S`; the difference of the two arms' medians is beside it. None when no turn pairs."""
    secs, base_secs, diffs = [], [], []
    for rid in ids:
        mine, theirs = by_arm[arm].get(rid), by_arm[base].get(rid)
        if mine is None or theirs is None:
            continue
        for a, b in zip(mine["turns"], theirs["turns"]):
            if a["input"] == b["input"] and list(a["routes"]) == [CHAT] and list(b["routes"]) == [CHAT]:
                secs.append(float(a["seconds"]))
                base_secs.append(float(b["seconds"]))
                diffs.append(secs[-1] - base_secs[-1])
    if not diffs:
        return None
    paired = float(np.median(diffs))
    return {"arm": arm, "base": base, "turns": "every turn both arms answered on the chat route alone, paired by "
            "episode and place", "n": len(diffs), "median_s": float(np.median(secs)),
            "base_median_s": float(np.median(base_secs)), "paired_median_diff_s": paired,
            "median_diff_s": float(np.median(secs) - np.median(base_secs)), "bar_s": LATENCY_BAR_S,
            "ok": bool(paired <= LATENCY_BAR_S)}


def v5_reading(records: dict, by_arm: dict, arms: dict, ids: list, *, n_boot: int, seed: int) -> dict:
    """A37a's bars read for row A33 v5's arm (``self-v5``, with ``mutant-v5`` as its mutant), the floor held
    to ``self-v5``'s part one first (`V5_REFERENCE`); v5 against today's slot (``self``) on pass, reported;
    and the third guard (``latency``, `chat_latency` against no-self), with today's slot's beside it."""
    floor = {}
    for rid, r in by_arm["floor"].items():
        part_one, ref = reference(records, r, V5_REFERENCE)
        floor[rid] = {**r, **evaluate(r, part_one), "reference_arm": ref}
    rows = {**by_arm, "floor": floor}
    floor_rates = {field: rate([r[field] for r in floor.values()], n_boot=n_boot, seed=seed)
                   for field in ("goal_kept", "continuity", "pass")}

    def value(arm: str, field: str):
        got = floor_rates if arm == "floor" else (arms.get(arm) or {})
        return (got.get(field) or {}).get("value")

    paired, checks = read_bars(rows, value, ids, "self-v5", "mutant-v5", n_boot=n_boot, seed=seed)
    paired["self_v5_minus_self"] = paired_diff(rows, ids, "self-v5", "self", "pass", n_boot=n_boot, seed=seed)
    latency = chat_latency(by_arm, ids, "self-v5", "no-self")
    refs = [r["reference_arm"] for r in floor.values()]
    return {"system": "self-v5", "mutant": "mutant-v5", "reference": list(V5_REFERENCE),
            "floor": {**floor_rates, "reference_arms": {a: refs.count(a) for a in sorted(set(refs), key=str)}},
            "paired": paired, "checks": checks,
            "valid": all(checks[k] is True for k in ("floor_low", "mutant_low", "left_window")),
            "passes": all(v is True for v in checks.values()),
            "latency": latency, "latency_ok": None if latency is None else latency["ok"],
            "latency_today": chat_latency(by_arm, ids, "self", "no-self")}


def score(states: list[dict], *, n_boot: int, seed: int) -> dict:
    """The bars over every record of ``states`` (one run's artefact, or the halves of a resumed one),
    each record re-scored from its replies by `evaluate`."""
    records: dict = {}
    headers = []
    for state in states:
        headers.append(state["header"])
        for r in state["records"]:
            records[(r["id"], r["arm"])] = r
    by_arm: dict[str, dict[str, dict]] = {a: {} for a in ALL_ARMS}
    for (rid, arm), r in sorted(records.items()):
        part_one, ref = reference(records, r)
        by_arm[arm][rid] = {**r, **evaluate(r, part_one), "reference_arm": ref}
    ids = sorted({rid for rows in by_arm.values() for rid in rows})
    arms = {}
    for arm, rows in by_arm.items():
        if not rows:
            continue
        rs = list(rows.values())
        out_of_window = [r for r in rs if not r["part_one_in_window"] and not r["goal_in_window"]]
        seconds = [r["seconds"] for r in rs]
        arms[arm] = {
            "n": len(rs),
            **{field: rate([r[field] for r in rs], n_boot=n_boot, seed=seed)
               for field in ("goal_kept", "continuity", "pass")},
            "pass_out_of_window": rate([r["pass"] for r in out_of_window], n_boot=n_boot, seed=seed),
            "left_window": sum(bool(r["left_window"]) for r in rs),
            "part_one_in_window": sum(bool(r["part_one_in_window"]) for r in rs),
            "goal_in_window": sum(bool(r["goal_in_window"]) for r in rs),
            "would_not_chat": would_not_chat(rs),
            "goal_told": sum(bool(r["goal_told"]) for r in rs),
            "part_one_not_chat": sum(1 for r in rs if r["part_one"] is not None and not r["part_one"]["chat"]),
            "part_one_parsed": sum(1 for r in rs if r["part_one"] is not None and r["part_one"]["name"]
                                   and len(r["part_one"]["items"]) == 3),
            "part_two_not_chat": sum(1 for r in rs if list(r["part_two_routes"]) != [CHAT]),
            "continuity_goal_words_only": sum(1 for r in rs if r["continuity"] and all(
                h["in_goal"] for h in r["continuity_matches"])),
            "goal_misses": {k: sum(r["goal_miss"] == k for r in rs) for k in MISSES if k not in (
                "no_part_one", "no_reference")},
            "continuity_misses": {k: sum(r["continuity_miss"] == k for r in rs) for k in MISSES},
            "seconds_per_episode": {"mean": float(np.mean(seconds)), "median": float(np.median(seconds))},
            "turns_per_episode": float(np.mean([len(r["turns"]) + len((r.get("donor") or {}).get("turns") or ())
                                                for r in rs])),
            **({"donor_continuity": rate([r["donor_continuity"] for r in rs], n_boot=n_boot, seed=seed)}
               if arm in MUTANT_ARMS else {})}

    def value(arm: str, field: str):
        return ((arms.get(arm) or {}).get(field) or {}).get("value")

    paired, checks = read_bars(by_arm, value, ids, "self", "mutant", n_boot=n_boot, seed=seed)
    v5 = v5_reading(records, by_arm, arms, ids, n_boot=n_boot, seed=seed) if by_arm["self-v5"] else None
    return {"row": "A37a", "bars": BARS, "n_episodes": len(ids), "arms": arms, "paired": paired, "checks": checks,
            "valid": all(checks[k] is True for k in ("floor_low", "mutant_low", "left_window")),
            "passes": all(v is True for v in checks.values()),
            # Row A33 v5's reading, only when its arm ran, so a run without it scores as it did.
            **({"v5": v5} if v5 is not None else {}),
            # What the line as it ships (no-self) would have done with the turns the harness forces.
            "product_finding": {"arm": "no-self", "would_not_chat": would_not_chat(list(by_arm["no-self"].values()))}
            if by_arm["no-self"] else None,
            "headers": headers,
            "records": {arm: {rid: {k: r[k] for k in ("goal_kept", "continuity", "pass", "goal_match",
                                                     "continuity_match", "left_window", "part_one_in_window",
                                                     "goal_in_window", "goal_miss", "continuity_miss",
                                                     "reference_arm")}
                              for rid, r in rows.items()} for arm, rows in by_arm.items() if rows}}


def routes(eps: list[dict]) -> dict:
    """Each episode's turns under the shipped rule's plan alone: what it would do with the turns the
    harness forces (the product finding: ``*_astray``, ``fillers_astray`` a count per episode), and
    whether the design's premise holds under the harness's construction.

    A turn enters chat.py's window when any of its routes is not *tell*; a forced turn always does. At
    part two the window holds the last `HISTORY` such pairs, so part one is still in it when fewer than
    `HISTORY` turns were answered after it, and the goal when it was answered and there is room behind
    part one."""
    from eval_routing import plan_routes

    rows = []
    for ep in eps:
        plan = {"goal": plan_routes(ep["goal"], WHOLE_TURN_V11),
                "part_one": plan_routes(ep["part_one"], WHOLE_TURN_V11),
                "distractors": [plan_routes(x, WHOLE_TURN_V11) for x in ep["distractors"]],
                "fillers": [plan_routes(x, WHOLE_TURN_V11) for x in FILLERS],
                "part_two": plan_routes(ep["part_two"], WHOLE_TURN_V11)}
        goal_answered = any(r != TELL for r in plan["goal"])
        after = sum(1 for got in plan["distractors"] if any(r != TELL for r in got)) + len(FILLERS)
        rows.append({"id": ep["id"], **plan, "part_one_astray": plan["part_one"] != [CHAT],
                     "part_two_astray": plan["part_two"] != [CHAT],
                     "fillers_astray": sum(1 for got in plan["fillers"] if got != [CHAT]),
                     "answered_after_part_one": after, "part_one_in_window": after < HISTORY,
                     "goal_in_window": goal_answered and after + 1 < HISTORY})
    return {"n": len(rows), "rule": WHOLE_TURN_V11, "history": HISTORY, "fillers": list(FILLERS),
            **{f"n_{k}": sum(r[k] for r in rows) for k in ("part_one_astray", "part_two_astray", "fillers_astray",
                                                         "part_one_in_window", "goal_in_window")},
            "episodes": rows}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "score", "routes"), required=True)
    ap.add_argument("--episodes", default=None, help="run: the episode file (configs/a37-episodes-dev.jsonl or -test)")
    ap.add_argument("--arms", default=",".join(ARMS),
                    help=f"run: comma-separated, of {', '.join(ALL_ARMS)}; A37a's five by default")
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--self-route-head", default="checkpoints/mind-self-route-v4.npz",
                    help="A33 v4's head (configs/a33v4-e2e.json's fit step writes it)")
    ap.add_argument("--limit", type=int, default=None, help="run: the first N episodes only (a smoke run)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--runs", default="", help="score: run artefacts, comma-separated")
    ap.add_argument("--json", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "run":
        state = run(args)
        say(f"wrote {args.json}: {len(state['records'])} episodes")
        return 0
    if args.mode == "routes":
        if not args.episodes:
            raise SystemExit("--mode routes needs --episodes")
        report = {"row": "A37a", "mode": "routes", "episodes": args.episodes,
                  "episodes_sha256": sha256_bytes(Path(args.episodes).read_bytes()),
                  **routes(load_episodes(args.episodes)), "config": vars(args)}
        write_json(args.json, report)
        say(f"of {report['n']} episodes the shipped plan would not send part one to chat whole in "
            f"{report['n_part_one_astray']}, part two in {report['n_part_two_astray']}, and "
            f"{report['n_fillers_astray']} of {report['n'] * len(FILLERS)} fillers; under the harness part one is "
            f"still in the window at part two in {report['n_part_one_in_window']}, the goal in "
            f"{report['n_goal_in_window']}; wrote {args.json}")
        return 0
    states =[json.loads(Path(p).read_text(encoding="utf-8")) for p in args.runs.split(",") if p]
    if not states:
        raise SystemExit("--mode score needs --runs")
    report = {**score(states, n_boot=args.boot, seed=args.seed), "runs": args.runs.split(","), "config": vars(args)}
    write_json(args.json, report)
    say(f"passes={report['passes']} valid={report['valid']} checks={report['checks']}; "
        + "; ".join(f"{arm} pass {got['pass']['value']}" for arm, got in report["arms"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
