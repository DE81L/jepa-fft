#!/usr/bin/env python3
"""Row A50: past the window (`docs/plan/endgame.md`, "A50, pre-registered 2026-10-05 before any code: past the
window", and its amendment of the same day). The user's question: does FFT use a context window better than plain
context, and what happens when it is given more than the model can hold?

The data is BABILong qa1 (`jepa.benchmarks.babilong`): bAbI's "who went where" facts buried in PG-19 prose, the
question "Where is X?", the room as the answer. 50 rows at each of 1k, 4k, 16k and 64k, drawn with seed 0; 128k is
reported if its memory fits. BABILong's files hold the same 100 bAbI stories at every length -- row i asks the same
question over the same facts, only the prose around them grows (`plan` checks it) -- so the 50 indices are one draw
used at every length: each story is asked at every length, and the flatness bar compares like with like. Nothing
trains on these rows.

The arms, run in this order, one ``--mode run --arm`` each, each its own artefact rewritten after every row:

  floor             plain Qwen3-1.7B -- the reader's weights with the adapters off, bf16, as A38's reference arm
                    runs it (`bench_product.base_think_generate`): its chat template with thinking on, the product's
                    budget of 1,536 thinking tokens then 2,048 for the answer, greedy, no system message -- asked
                    the question alone.
  ceiling           the same, given the row's supporting sentence (qa1 has one: the last fact about the person
                    asked) and the question.
  window            the same, given the row's text and the question, the text cut from the FRONT to the largest
                    prompt that fits on the laptop beside the generation. A probe at the arm's start measures the
                    longest sequence the card prefills, in steps (`probe_context`; a one-pass prefill is the peak
                    of a generation, so a sequence that prefills also decodes); the window is that limit less the
                    generation's own (`window_cut`). Recorded once, used for every row, reused on resume.
  product           the relay chat verb's line as it ships, loaded and checked by `a45_tools.load_line` (thinking at
                    1,536, A41 v1.2, self-memory v5, ``--paste-mode document``, A43 v2, the told archive, A38 step
                    9), on a fresh memory: the row's text as a paste, as chat.py's ``/paste`` keeps it
                    (`Mind.tell_paste` on the block's lines), then the question as the next turn
                    (`Mind.turn_detail`, streamed as the verb streams, no history: a paste never enters the window).
  product-budgeted  the amendment's arm: the product with the paste's document sized to the room the context has
                    (`Mind.paste_budget`, `system.paste_document_ranked`): the paste's lines most similar to the
                    question while they fit in B tokens, shown in order with gap marks, where the product shows
                    1,000 tokens grown from its few recalled lines. B is the window arm's measured limit less the
                    thinking budget, the answer budget and the question (`budget_terms`; reads ``--window-from``);
                    the lines shown get B less the early-stop text and the chat prompt around them, so a full
                    document and a full generation still fit the limit the probe measured. Both are recorded.

**The answer rule, v2** (`read_room`; amended 2026-10-05 after v1, which also read rooms the reply only said the
person went to, failed its blind hand check 32 of 40, every miss a reply that declined or hedged). The reply's
answer (think blocks removed, `bench_product.strip_thinking_all`; markdown and case folded) reads as one of the six
qa1 rooms only where it COMMITS to it as where the person is: "X is (now, currently, ...) in/at the R", "X's in the
R", "X should be / must be / can be found in the R", "X was last seen in the R", "X's (last known) location is the
R", "Answer: R", a boxed R, or a last sentence that is the room alone. A commitment counts when it is about the person
asked or about no one named (the person's name is the last bAbI name among the six words before the room in its
sentence) and is not a supposition ("if" or "whether" before it in its sentence). A sentence that declines or hedges -- the location "not specified / not mentioned / not stated", "does
not specify where", "no (specific) information about her location", "I don't have / know", "unclear / cannot be
determined / unspecified" said of where -- is a decline, whatever else it says. The last sentence that commits or
declines decides: a reply that hedges and then concludes reads its conclusion, and one that answers and then
withdraws reads none. A move ("Daniel went to the garden") commits to nothing, nor does a place that is not a room.
Correct means the reading is the row's room. The gate is a blind hand check (``--mode label-check``): the question
and the whole answer, no reading, arm or room, labelled by someone who has not seen the rule's readings, and the
rule's reading set beside each label when the labels are read back. v2's gate is the pilot's 20 replies that were
never in the first sheet (``--complement-of``, ids M01-M20), at least 19 of 20 under v2's fingerprint
(`rule_fingerprint`), with v2's agreement on the first sheet's 40 (design data now) recorded beside it; a ``--rows
sample`` run refuses to start without it (`label_gate`).

**Bars** (paired over rows, 95 % bootstrap, seed 0, 2,000 draws; `bars`): (1) at every registered length past the
window -- every row of it cut -- product - window >= +0.20 with the lower bound > 0; (2) at 1k: product >= window -
0.10 on the point; (3) product at 64k >= product at 1k - 0.15 on the point. Reported beside them: every arm per
length and pooled, the paired differences (product-budgeted against product is reported, not a bar), the memory
file's size (saved to a scratch path, measured, deleted), the paste's ingest seconds, the answer's seconds, how many
of the row's facts the paste kept and the question recalled, whether the supporting sentence was stored, recalled
and shown (both product arms) or inside the window, and the window's limit.

**What a long paste costs.** A paste keeps every line of the block as an entry (its sentences and lines: PG-19
keeps its line breaks, so a 64k row is thousands of entries) and encodes them all in one batch, so the encoded
latents (896 KiB an entry) are held at once before any is written. One paste sleeps every 50 lines, and a line not
consolidated by then is evicted about 1,100 lines after it was written (`memory.MemoryConfig.evict_below`), so the
memory a long paste leaves is its last thousand lines and what consolidated. Each row's memory is in RAM, the
shipped line's tier, when the worst case of the encoded batch and both stores fits the RAM available; otherwise on
the memory's mmap tier (A32's: the same bytes, so the same answers), whose stores are files under ``--scratch``;
and when even the encoded batch does not fit, the row is recorded as skipped, never attempted (`paste_tier`). The
tier and the process's peak RAM are recorded per row. A row the process died in is run again on resume, and
recorded as died the second time; a row the card ran out of memory on (after one retry a step smaller) is recorded
as failed and the run goes on; any other error is recorded, stops the run, and is run again on resume.
``--retry`` runs died and failed rows again.

Modes:

    .venv/bin/python scripts/a50_window.py --mode plan --with-128k            # CPU: rows, tokens, entries
    .venv/bin/python scripts/a50_window.py --mode run --arm window --rows pilot --json docs/log/a50-pilot-window.json
    python3 scripts/a50_window.py --mode label-check --runs docs/log/a50-pilot-*.json [--labels <jsonl>]
    python3 scripts/a50_window.py --mode label-check --complement-of docs/log/a50-label-check.json \\
        --runs docs/log/a50-pilot-*.json [--labels <jsonl>]                  # the second check: the gate
    .venv/bin/python scripts/a50_window.py --mode run --arm product --label-check docs/log/a50-label-check-2.json ...
    python3 scripts/a50_window.py --mode score --runs docs/log/a50-run-{floor,...}.json

``plan`` needs ``tokenizers`` (the reader's tokenizer.json at a pinned revision, no torch); ``run`` the laptop's GPU
(configs/a50-pilot.json, configs/a50-run.json); ``label-check`` and ``score`` numpy only.
"""
from __future__ import annotations

import argparse
import bisect
import gc
import hashlib
import inspect
import json
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_general as BG  # noqa: E402  the bootstrap helpers
import bench_product as P  # noqa: E402  the reference arm's generation, the line's settings, the think strip

from jepa.benchmarks import babilong as B  # noqa: E402
from jepa.cliutil import csv_list, flatten  # noqa: E402
from jepa.mind.system import paste_source, paste_units  # noqa: E402  strings only

ROW = "A50"
REGISTERED = ("1k", "4k", "16k", "64k")
OPTIONAL = ("128k",)
N_ROWS, SEED, PILOT_PER_LENGTH = 50, 0, 3
FLOOR, CEILING, WINDOW, PRODUCT, BUDGETED = "floor", "ceiling", "window", "product", "product-budgeted"
ARMS = (FLOOR, CEILING, WINDOW, PRODUCT, BUDGETED)
PLAIN_ARMS = (FLOOR, CEILING, WINDOW)
PRODUCT_ARMS = (PRODUCT, BUDGETED)
ROWS_KINDS = ("sample", "pilot")
ROOMS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
PERSONS = ("Daniel", "John", "Mary", "Sandra")
# What one stored entry weighs: the reader's K = 8 memory slots, each Qwen3-1.7B's keys and values at every layer
# (28 layers x 2 x 8 heads x 128 = 57,344), float16: 896 KiB (`docs/research/24-portability.md`).
ENTRY_BYTES = 8 * 28 * 2 * 8 * 128 * 2
# The registered bars.
BARS = {"past_window_gain": 0.20, "inside_window_loss": 0.10, "flat_loss": 0.15}
INSIDE_LENGTH, FLAT_FROM, FLAT_TO = "1k", "1k", "64k"
N_BOOT = 2000
# The plain arms' prompts, as a user would type them: the text, then the question.
PROMPTS = {FLOOR: "{question}", CEILING: "{support}\n\n{question}", WINDOW: "{text}\n\n{question}"}
# The reader's tokenizer, pinned for the plan (A46's revision of the incumbent).
TOKENIZER_REPO, TOKENIZER_REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
PROBE_STEP = 1024
# Room kept free beside a paste's encoded latents (RAM) and beside a saved memory file (disk).
RAM_MARGIN = 2 << 30
DISK_MARGIN = 1 << 30
# The unconsolidated lines a paste's fast store holds at most: a line is evicted at the first sleep after its
# activation falls below `MemoryConfig.evict_below` (about 1,097 ticks at decay 0.5), and a sleep comes every 50.
FAST_ROWS = 1150
# A row the process died in this many times is recorded as died and not run again (without --retry).
MAX_DEATHS = 2
LABEL_SAMPLE, LABEL_AGREEMENT = 40, 0.95
REPLY_CAP = 16000
# A row in these states is not run again (without --retry). "started" is a row in flight, which a resume finds only
# if the process died; "interrupted" and "error" rows are run again.
FINISHED = ("done", "skipped", "died", "failed")
STATUSES = FINISHED + ("interrupted", "error")
PAIRS = ((PRODUCT, WINDOW), (PRODUCT, CEILING), (PRODUCT, FLOOR), (WINDOW, FLOOR), (CEILING, FLOOR),
         (BUDGETED, PRODUCT), (BUDGETED, WINDOW))
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:8.1f}s] {message}", flush=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def write_json(path, obj) -> None:
    """Written beside its destination and moved into place, so a run killed mid-write leaves the last good file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------------------
# the answer rule
# --------------------------------------------------------------------------------------------------------------

# The rule's version. v1, the eager rule (a room "stated as where someone went" read as the answer), failed its blind
# hand check 32 of 40 on 2026-10-05: every miss a reply that declined or hedged. v2 reads a room only where the
# reply commits to it (docs/plan/endgame.md, A50, "Amended 2026-10-05, after the pilot and before any scored row").
RULE = "v2"
_ROOM = "|".join(ROOMS)
_PERSON_WORDS = frozenset(p.lower() for p in PERSONS)
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})
# The stream's marks for a reasoning block (`bridge.THINK_SHOWN`), should a reply carry them.
_THINK_SHOWN = re.compile(r"\[thinking\].*?(?:\[/thinking\]|\Z)", re.S)
_MARKUP = re.compile(r"[*_`#]")
_MENTION = re.compile(rf"\b({_ROOM})s?\b")
# COMMITMENTS: one room stated as where someone is. "X is (now, currently, ...) in/at the R", "X's in the R", "X
# should be / must be / can be found in the R", "X was last seen in the R"; "X's (last known) location is the R";
# "Answer: R"; a boxed R; and a reply whose last sentence is the room alone. A move ("X went to the R") is not one.
_IS_IN = re.compile(
    r"\b(?:[a-z]+'s|[a-z]+\s+(?:is|are|remains|stays|should\s+be|must\s+be|will\s+be|can\s+be\s+found|"
    r"was\s+last(?:\s+seen)?|was\s+most\s+recently))"
    r"(?:\s+(?:now|currently|still|last|located|probably|likely|most\s+likely|presumably|definitely|actually|"
    rf"finally|found|seen|physically))*\s+(?:in|at|inside)\s+(?:the\s+)?({_ROOM})s?\b")
_LOCATION_IS = re.compile(rf"\b(?:location|whereabouts|position|destination)\b[^.!?\n]{{0,40}}?"
                          rf"(?:\bis|\bwas|:)\s*(?:in\s+|at\s+)?(?:the\s+)?({_ROOM})s?\b")
_ANSWER_IS = re.compile(rf"\banswer\b\s*(?:is\b|:)?\s*(?:the\s+)?({_ROOM})s?\b")
_BOXED = re.compile(rf"\\boxed\{{\s*(?:\\text\{{\s*)?(?:the\s+)?({_ROOM})")
COMMITS = (_IS_IN, _LOCATION_IS, _ANSWER_IS, _BOXED)
_BARE = re.compile(rf"(?:the\s+)?({_ROOM})s?")
# DECLINES AND HEDGES: a sentence that says the person's location is not given or cannot be known. Each is about the
# location (its words, or "where"), so "no further details are provided" after a committed answer is not one.
_WHERE = r"(?:location|whereabouts|position|where)"
DECLINES = (
    # "her (current) location is not specified", "his whereabouts are not explicitly stated"
    re.compile(r"\b(?:location|whereabouts|position)\b[^.!?\n]{0,40}?\b(?:is|are|was|were)(?:\s+not|n't)\s+(?:\w+\s+)?"
               r"(?:mentioned|specified|stated|given|provided|clear|known|indicated|clarified|described|available|"
               r"certain|determined|confirmed|said)\b"),
    # "the memories do not specify her current location", "the text does not explicitly state where Mary is"
    re.compile(r"\b(?:does|do|did)(?:\s+not|n't)\s+(?:\w+\s+){0,2}(?:mention|specify|state|say|indicate|provide|"
               rf"clarify|tell|contain|include|give|reference|describe|confirm|show)\b[^.!?\n]{{0,60}}?\b{_WHERE}\b"),
    # "no specific information about his current location", "not enough information to determine where"
    re.compile(r"\b(?:no|not\s+enough|insufficient)\s+(?:(?:explicit|specific|clear|direct|precise|current|definitive|"
               r"definite|exact|concrete|recent|updated)\s+)*(?:information|info|mention|indication|details?|"
               rf"references?|records?|data|context|evidence|clues?)\b[^.!?\n]{{0,50}}?\b{_WHERE}\b"),
    # "I don't have information about ...", "I don't know"
    re.compile(r"\bi\s+(?:do\s+not|don't|did\s+not|didn't|cannot|can't|can\s+not)\s+"
               r"(?:have|know|find|see|tell|say|determine)\b"),
)
# "unclear", "cannot be determined", "unspecified", ...: a decline in a sentence that is about where (`_WHERE_CONTEXT`).
_HEDGE = re.compile(r"\b(?:unclear|uncertain|unknown|ambiguous|unspecified|undetermined|"
                    r"not\s+(?:possible|clear)\s+to\s+(?:determine|say|tell|know)|"
                    r"impossible\s+to\s+(?:determine|say|tell|know)|"
                    r"(?:cannot|can't|can\s+not)\s+(?:be\s+)?(?:determined?|said|known|confirmed|told)|"
                    r"(?:cannot|can't|can\s+not)\s+(?:say|tell|know))\b")
_WHERE_CONTEXT = re.compile(r"\b(?:location|whereabouts|position|where|currently|current|now|present)\b")
# A commitment after one of these in its sentence is a supposition, not an answer: "If Mary is in the kitchen, ...".
_SUPPOSE = re.compile(r"\b(?:if|whether)\b")
_SENTENCE = re.compile(r"[^.!?\n]+")
_SENTENCE_BREAK = re.compile(r"[.!?\n]")
# Words before a commitment's room in which the person it is about is looked for.
NAME_WINDOW = 6


def answer_text(reply) -> str:
    """What the rule reads: the reply with its think blocks removed (an unclosed one leaves nothing), the stream's
    thinking marks too, typographic apostrophes made plain, markdown marks dropped, lower case, runs of spaces
    collapsed. Line breaks are kept: they end a sentence for `_about`."""
    s = _THINK_SHOWN.sub(" ", P.strip_thinking_all(str(reply)))
    s = _MARKUP.sub("", s.translate(_APOSTROPHES).lower())
    return "\n".join(" ".join(line.split()) for line in s.splitlines()).strip()


def _about(text: str, at: int) -> str | None:
    """The bAbI person a commitment whose room starts at ``at`` is about: the last of their names among the
    `NAME_WINDOW` words before it in its sentence, or None."""
    start = max((m.end() for m in _SENTENCE_BREAK.finditer(text, 0, at)), default=0)
    names = [w for w in (re.sub(r"[^a-z]", "", w.split("'")[0]) for w in text[start:at].split()[-NAME_WINDOW:])
             if w in _PERSON_WORDS]
    return names[-1] if names else None


def declines(sentence: str) -> bool:
    """Whether one sentence (of `answer_text`) says the location is not given or cannot be known: a `DECLINES`
    form, or a `_HEDGE` word in a sentence about where."""
    return any(p.search(sentence) for p in DECLINES) or bool(_HEDGE.search(sentence) and _WHERE_CONTEXT.search(sentence))


def read_room(reply, person: str) -> tuple[str | None, str]:
    """``(room or None, how)``: the room ``reply`` commits to as where ``person`` is, by rule v2 (the module
    docstring).

    The answer (`answer_text`) is read sentence by sentence. A sentence that declines or hedges (`declines`) is a
    decline, whatever else it says -- "it's unclear if Daniel is in the kitchen" commits to nothing. Otherwise a
    sentence with a commitment (`COMMITS`, or the room alone as the last sentence) about ``person`` or about no one
    named (`_about`), and not supposed ("if"/"whether" before it in its sentence, `_SUPPOSE`), commits to its last
    such room. The last sentence that does either decides: a reply that
    hedges and then concludes reads its conclusion, and one that answers and then withdraws reads none. A move
    ("Daniel went to the garden") commits to nothing, nor does a place that is not a room ("at the apiary").
    ``how`` is "committed", "declined", "other_person" (commitments about others alone), "uncommitted" (rooms named,
    nothing committed) or "no_room"."""
    text = answer_text(reply)
    spans = [(m.start(), m.end()) for m in _SENTENCE.finditer(text) if m.group(0).strip()]
    starts = [s for s, _ in spans]
    found: dict[int, list] = {}
    for pattern in COMMITS:
        for m in pattern.finditer(text):
            at = m.start(1)
            found.setdefault(bisect.bisect_right(starts, at) - 1, []).append((at, m.group(1)))
    if spans:
        s, e = spans[-1]
        bare = _BARE.fullmatch(text[s:e].strip())
        if bare:
            found.setdefault(len(spans) - 1, []).append((s + text[s:e].index(bare.group(1)), bare.group(1)))
    stance, other, me = None, False, person.lower()
    for k, (s, e) in enumerate(spans):
        stated = [(at, room) for at, room in sorted(set(found.get(k, ()))) if not _SUPPOSE.search(text[s:at])]
        mine = [room for at, room in stated if _about(text, at) in (me, None)]
        if declines(text[s:e]):
            stance = (None, "declined")
        elif mine:
            stance = (mine[-1], "committed")
        elif stated:
            other = True
    if stance is not None:
        return stance
    if other:
        return None, "other_person"
    return None, "uncommitted" if _MENTION.search(text) else "no_room"


def rule_fingerprint() -> str:
    """The answer rule's version, source and patterns, hashed: what a hand check checked, so a scored run under a
    changed rule is refused (`label_gate`)."""
    parts = [RULE] + [inspect.getsource(f) for f in (answer_text, _about, declines, read_room)]
    parts += [p.pattern for p in (_THINK_SHOWN, _MARKUP, _MENTION, *COMMITS, _BARE, *DECLINES, _HEDGE, _WHERE_CONTEXT,
                                  _SUPPOSE, _SENTENCE, _SENTENCE_BREAK)]
    parts += [repr(ROOMS), repr(PERSONS), str(NAME_WINDOW), inspect.getsource(P.strip_thinking_all)]
    return sha256_text("\n".join(parts))


def scored(reply, person: str, target: str) -> dict:
    room, how = read_room(reply, person)
    return {"room": room, "how": how, "correct": int(room == target)}


# --------------------------------------------------------------------------------------------------------------
# rows: facts, the supporting sentence, the draw
# --------------------------------------------------------------------------------------------------------------

def fact_spans(text: str) -> list[dict]:
    """Every fact of a row in order (`babilong.fact_pattern` over the qa1 persons and rooms): its start, sentence,
    person and room."""
    pattern = B.fact_pattern(PERSONS, ROOMS)
    return [{"start": m.start(), "sentence": m.group(0), "person": m.group(1), "room": m.group(3)}
            for m in pattern.finditer(text)]


def row_facts(row: B.Row) -> dict:
    """The question, its person and room, the row's facts, and the supporting fact: qa1's one, the last fact about
    the person asked, whose room must be the row's -- or the row is refused, since the rule would then be wrong."""
    question = row.question.strip()
    person = B.question_subject(question)
    facts = fact_spans(row.input)
    about = [k for k, f in enumerate(facts) if f["person"] == person]
    if not about:
        raise ValueError(f"{question!r}: no fact about {person} in the row")
    support = about[-1]
    if facts[support]["room"] != row.target:
        raise ValueError(f"{question!r}: the last fact about {person} says {facts[support]['room']!r}, the row "
                         f"{row.target!r}")
    return {"question": question, "person": person, "target": row.target, "facts": facts, "support": support}


def pasted_block(text: str) -> str:
    """The block chat.py's ``/paste`` hands `Mind.tell_paste`: the text's lines, read one at a time, joined."""
    return "\n".join(str(text).splitlines())


def fact_units(units: list[str], facts: list[dict]) -> list[int | None]:
    """For each fact, in order, the index of the paste unit that holds it whole, read in step: units and facts are
    both in text order, so a fact is looked for from just after where the one before it was found -- the same
    sentence said twice is two facts in two places, and the second may be the support. None for a fact no unit
    holds whole."""
    out: list[int | None] = []
    at, pos = 0, 0
    for fact in facts:
        k, start, found = at, pos, -1
        while k < len(units):
            found = units[k].find(fact["sentence"], start)
            if found >= 0:
                break
            k, start = k + 1, 0
        if k < len(units):
            out.append(k)
            at, pos = k, found + len(fact["sentence"])
        else:
            out.append(None)
    return out


def selection(n_in_file: int, lengths, *, n: int = N_ROWS, seed: int = SEED, pilot: int = PILOT_PER_LENGTH) -> dict:
    """The scored rows (one seeded draw of ``n`` indices, used at every length) and the pilot's: ``pilot`` rows a
    length from the rest, drawn per length, so the pilot never touches a scored row and its plain-arm prompts vary."""
    sample = sorted(random.Random(seed).sample(range(n_in_file), n))
    taken = set(sample)
    rest = [i for i in range(n_in_file) if i not in taken]
    return {"sample": sample, "pilot": {length: sorted(random.Random(f"{seed}|pilot|{length}").sample(rest, pilot))
                                        for length in lengths}}


# --------------------------------------------------------------------------------------------------------------
# plan (CPU)
# --------------------------------------------------------------------------------------------------------------

def plan_tokenizer():
    """The reader's tokenizer as the ``tokenizers`` library reads its tokenizer.json, at the pinned revision: no
    torch and no transformers, so the plan runs on the VPS. ``(count, record)``."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REVISION)
    tok = Tokenizer.from_file(path)

    def count(texts: list[str]) -> list[int]:
        return [len(e.ids) for e in tok.encode_batch(list(texts), add_special_tokens=False)]

    return count, {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REVISION,
                   "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def plan_row(row: B.Row, idx: int, tokens: int) -> dict:
    """What the run needs of one row and what the plan reports: its question and room, its supporting sentence and
    where it sits, its facts, its length in characters, tokens and paste entries, and its text's hash."""
    got = row_facts(row)
    support = got["facts"][got["support"]]
    units = paste_units(pasted_block(row.input))
    return {"idx": idx, "question": got["question"], "person": got["person"], "target": got["target"],
            "support": support["sentence"], "support_start": support["start"], "support_fact": got["support"],
            "support_at": round(support["start"] / max(1, len(row.input)), 4), "n_facts": len(got["facts"]),
            "facts_about_person": sum(f["person"] == got["person"] for f in got["facts"]),
            "facts_sha256": sha256_text("|".join(f["sentence"] for f in got["facts"])),
            "chars": len(row.input), "tokens": int(tokens), "units": len(units),
            "entries_bytes_max": len(units) * ENTRY_BYTES, "input_sha256": sha256_text(row.input)}


def _spread(values) -> dict:
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "min": min(xs), "median": float(np.median(xs)), "mean": float(np.mean(xs)), "max": max(xs)}


def plan(args) -> dict:
    lengths = list(REGISTERED) + (list(OPTIONAL) if args.with_128k else [])
    count, tokenizer = plan_tokenizer()
    root = Path(args.data_root)
    files, rows = {}, {}
    for length in lengths:
        path = B.fetch(length, root)
        rows[length] = B.load(length, root)
        files[length] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(rows[length])}
        persons, rooms = B.discover_words(rows[length])
        if (persons, rooms) != (PERSONS, ROOMS):
            raise SystemExit(f"{length}: the rows' persons and rooms are {persons}, {rooms}, not qa1's {PERSONS}, {ROOMS}")
        say(f"{length}: {len(rows[length])} rows")
    sizes = {len(r) for r in rows.values()}
    if len(sizes) != 1:
        raise SystemExit(f"the lengths hold different numbers of rows ({sizes}); one draw cannot serve them all")
    chosen = selection(sizes.pop(), lengths, seed=args.seed)
    out = {"header": {"row": ROW, "seed": args.seed, "n_rows": N_ROWS, "pilot_per_length": PILOT_PER_LENGTH,
                      "lengths": lengths, "registered": list(REGISTERED), "source": B.BABILONG_URL, "files": files,
                      "tokenizer": tokenizer, "entry_bytes": ENTRY_BYTES, "persons": list(PERSONS),
                      "rooms": list(ROOMS), "sample": chosen["sample"],
                      "selection": "sample: random.Random(seed).sample(range(rows), 50), the same indices at every "
                                   "length; pilot: 3 a length from the other rows, random.Random(f'{seed}|pilot|"
                                   "{length}')"},
           "lengths": {}}
    for length in lengths:
        block = {}
        for kind, idxs in (("sample", chosen["sample"]), ("pilot", chosen["pilot"][length])):
            texts = [rows[length][i].input for i in idxs]
            block[kind] = [plan_row(rows[length][i], i, n) for i, n in zip(idxs, count(texts))]
        sample = block["sample"]
        block["summary"] = {"tokens": _spread(r["tokens"] for r in sample), "units": _spread(r["units"] for r in sample),
                            "entries_bytes_max": _spread(r["entries_bytes_max"] for r in sample),
                            "support_at": _spread(r["support_at"] for r in sample),
                            "n_facts": _spread(r["n_facts"] for r in sample)}
        out["lengths"][length] = block
        say(f"{length}: tokens median {block['summary']['tokens']['median']:.0f}, paste entries median "
            f"{block['summary']['units']['median']:.0f} (max {block['summary']['units']['max']:.0f})")
    # The same stories at every length: the facts of each scored index agree across the lengths.
    aligned = all(len({out["lengths"][L]["sample"][j]["facts_sha256"] for L in lengths}) == 1
                  for j in range(len(chosen["sample"])))
    out["header"]["aligned"] = aligned
    if not aligned:
        say("WARNING: the scored indices do not hold the same facts at every length; the flatness bar compares "
            "different stories")
    return out


def plan_rows(plan_obj: dict, kind: str, lengths) -> list[tuple[str, dict]]:
    """``(length, plan row)`` for every row a run of ``kind`` asks, in length order then index order."""
    missing = [L for L in lengths if L not in plan_obj["lengths"]]
    if missing:
        raise SystemExit(f"the plan has no rows at {missing}; it has {list(plan_obj['lengths'])} (--with-128k adds "
                         "128k)")
    return [(L, r) for L in lengths for r in plan_obj["lengths"][L][kind]]


# --------------------------------------------------------------------------------------------------------------
# the window: the probe and the cut
# --------------------------------------------------------------------------------------------------------------

def probe_lengths(fits, *, start: int, step: int, stop: int) -> dict:
    """The longest sequence, in steps of ``step`` from ``start`` up to ``stop``, for which ``fits(tokens)`` is True:
    the first that does not ends the probe. ``fits`` returns ``(ok, detail)``. ``context_limit`` None when even
    ``start`` does not fit."""
    tried, best = [], None
    for tokens in range(int(start), int(stop) + 1, int(step)):
        ok, detail = fits(tokens)
        tried.append({"tokens": tokens, "ok": bool(ok), **(detail or {})})
        if not ok:
            break
        best = tokens
    return {"context_limit": best, "start": int(start), "step": int(step), "stop": int(stop), "tried": tried,
            "stopped": "out of memory" if tried and not tried[-1]["ok"] else "the model's longest position"}


def probe_context(model, ids: list[int], *, generation: int, step: int = PROBE_STEP) -> dict:
    """The window arm's limit, measured once on the card: the longest sequence of the reader's tokens (adapters
    off, as the arm generates) that prefills in one pass and decodes two tokens without running out of memory,
    from the generation's own length plus one step, in ``step``s, up to the model's longest position. A prompt
    that fits beside a generation of ``generation`` tokens is then any prompt of at most that limit less
    ``generation``: the one-pass prefill of the whole length is the peak of a generation that grows to it."""
    import torch

    lm = model.lm
    stop = int(getattr(lm.config, "max_position_embeddings", 32768))
    pool = (list(ids) * (stop // max(1, len(ids)) + 1))[:stop]

    def fits(tokens: int):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        x = None
        pad = model.tok.pad_token_id if model.tok.pad_token_id is not None else model.tok.eos_token_id
        try:
            x = torch.tensor([pool[:tokens]], dtype=torch.long, device=model.device)
            with torch.inference_mode(), model.adapters_off():
                lm.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=2, min_new_tokens=2,
                            do_sample=False, pad_token_id=pad)
            ok = True
        except torch.cuda.OutOfMemoryError:
            ok = False
        finally:
            del x
            gc.collect()
            torch.cuda.empty_cache()
        detail = {"seconds": round(time.perf_counter() - t0, 2),
                  "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1)}
        say(f"probe {tokens} tokens: {'fits' if ok else 'out of memory'} ({detail['peak_reserved_mib']} MiB)")
        return ok, detail

    got = probe_lengths(fits, start=generation + step, step=step, stop=stop)
    props = torch.cuda.get_device_properties(model.device)
    return {**got, "device": props.name, "total_mib": round(props.total_memory / 2**20, 1), "generation": generation,
            "how": "one prefill of the whole length and two decoded tokens, adapters off, under expandable segments"}


def _word_start(text: str, at: int) -> int:
    """``at``, or the start of the next word when ``at`` falls inside one."""
    if at <= 0 or text[at - 1].isspace():
        return max(0, at)
    while at < len(text) and not text[at].isspace():
        at += 1
    while at < len(text) and text[at].isspace():
        at += 1
    return at


def window_cut(text: str, *, limit: int, prompt_tokens, offsets) -> dict:
    """``text`` cut from the FRONT, at a word, so that ``prompt_tokens(kept)`` -- the whole prompt with the question
    after the kept text -- is at most ``limit``: the tail of the text, where the latest facts are, and the question
    stay. ``offsets`` are the text's tokens' character spans. ``start`` is where the kept text begins."""
    full = int(prompt_tokens(text))
    n = len(offsets)
    if full <= limit:
        return {"cut": False, "start": 0, "prompt_tokens": full, "text_tokens": n, "kept_tokens": n}
    keep = int(limit) - (full - n)
    for _ in range(16):
        if keep <= 0:
            raise ValueError(f"a window of {limit} tokens cannot hold the question and its template ({full - n})")
        start = _word_start(text, int(offsets[n - keep][0]))
        got = int(prompt_tokens(text[start:]))
        if got <= limit:
            kept = sum(1 for s, _ in offsets if s >= start)
            return {"cut": True, "start": start, "prompt_tokens": got, "text_tokens": n, "kept_tokens": kept}
        keep -= got - int(limit) + 1
    raise RuntimeError(f"no cut of the text fits {limit} tokens")


# --------------------------------------------------------------------------------------------------------------
# the product: the budget, the memory file, one row
# --------------------------------------------------------------------------------------------------------------

def budget_terms(*, context_limit: int, think: int, early: int, answer: int, question: int, frame: int) -> dict:
    """The amendment's B, and the budget the document is given. ``registered`` is B as written: the window arm's
    measured limit less the thinking budget, the answer budget and the question's tokens. ``doc`` is what the
    paste's shown lines may fill: the limit less the whole generation (the thinking budget, the early-stop text
    the budget writes, the answer) and the frame they are shown in (``frame``: the chat prompt around the
    document, the question in it), so a full document and a full generation still fit the probed limit."""
    registered = int(context_limit) - int(think) - int(answer) - int(question)
    doc = int(context_limit) - (int(think) + int(early) + int(answer)) - int(frame)
    if doc <= 0:
        raise SystemExit(f"the context limit {context_limit} leaves no room for a document ({doc} tokens)")
    return {"context_limit": int(context_limit), "think": int(think), "early_stop": int(early), "answer": int(answer),
            "question_tokens": int(question), "frame_tokens": int(frame), "registered": registered, "doc": doc}


def frame_tokens(mind, question: str) -> int:
    """Tokens of the line's chat prompt for ``question`` around a document, as `TextBridge.chat_many` builds it on
    this line (`bridge.build_chat_messages`: the chat system message and its rules, the memory header, the
    document's mark as the one entry, the question; the template with thinking on): what the shown lines share
    the context with."""
    from jepa.mind.bridge import SELF_LM, build_chat_messages, template_kwargs
    from jepa.mind.system import PASTE_DOC_MARK

    bridge = mind.bridge
    messages = build_chat_messages(question, [(PASTE_DOC_MARK, 1)], (), max_history=bridge.max_history,
                                   model_name=bridge.model_id.removeprefix(f"{SELF_LM}:"),
                                   long_answers=bridge.chat_max_new_tokens is not None)
    tok = bridge._tokenizer
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   **{**template_kwargs(None), "enable_thinking": True})
    return len(tok(text, add_special_tokens=False)["input_ids"])


def available_ram() -> int | None:
    """Bytes of RAM a new allocation can have now: the kernel's MemAvailable, which counts the page cache it would
    give back (`residence.available_ram` reads free pages alone, which a box that has just read gigabytes of
    checkpoints and data holds few of). None where /proc/meminfo cannot be read."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def reset_peak_memory() -> bool:
    """Set this process's resident high-water mark (VmHWM) back to its resident set now, so the next reading of
    `process_memory` is the peak of what came after: Linux's ``/proc/self/clear_refs`` with ``5``. False where it
    cannot be done, and then the peak read is the process's whole life's."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False


def process_memory() -> dict:
    """This process's resident set now and its high-water mark, in MiB (/proc/self/status), or {} where it cannot
    be read: what a long paste really took, beside `paste_tier`'s estimate."""
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key = {"VmRSS:": "rss_mib", "VmHWM:": "hwm_mib"}.get(line.split(":")[0] + ":")
            if key:
                out[key] = round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return out


def paste_tier(units: int, available: int | None) -> tuple[str | None, dict]:
    """Where a paste of ``units`` lines keeps its memory's payload, and why: ``("ram", ...)`` -- the shipped
    line's tier -- when its worst case fits the RAM available with `RAM_MARGIN`, else ``("mmap", ...)`` when the
    part that cannot leave RAM fits, else ``(None, ...)``: the row is not attempted.

    In RAM a paste holds three things at once (`Mind.tell_paste`): every line's encoded latents, encoded in one
    batch before any is written (``units`` entries); the fast store, whose unconsolidated lines live about
    `FAST_ROWS` ticks before eviction; and the slow store, which keeps every consolidated line (none of one
    paste's lines supersedes another). A store grows by doubling, holding the old block and the new one together
    (`residence.Payload.reserve`), so each store's worst moment is three times its rows; and as nothing bounds
    what consolidates but the paste, the slow store's worst case is every line. Hence ``units + 3 min(units,
    FAST_ROWS) + 3 units`` entries. On the mmap tier the stores are files grown in place and paged by the kernel
    (A32: the same bytes, so the same recall and the same answers); only the encoded batch must fit."""
    ram = ENTRY_BYTES * (int(units) + 3 * min(int(units), FAST_ROWS) + 3 * int(units)) + RAM_MARGIN
    mmap = ENTRY_BYTES * int(units) + RAM_MARGIN
    why = {"units": int(units), "available_gib": None if available is None else round(available / 2**30, 2),
           "need_ram_gib": round(ram / 2**30, 2), "need_mmap_gib": round(mmap / 2**30, 2)}
    if available is None or ram <= available:
        return "ram", why
    if mmap <= available:
        return "mmap", why
    return None, why


def memory_file_bytes(mind, where, *, entries: int) -> dict:
    """The memory file the line would keep after the paste: saved (`Mind.save_memory`, the told store and the self
    store beside it) to a scratch directory under ``where``, measured, deleted. Not saved where the disk lacks room
    for ``entries`` entries and `DISK_MARGIN`."""
    where = Path(where)
    where.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(where).free
    need = int(entries) * ENTRY_BYTES
    if free < need + DISK_MARGIN:
        return {"bytes": None, "skipped": f"disk: {free / 2**30:.2f} GiB free, about {need / 2**30:.2f} GiB needed"}
    scratch = Path(tempfile.mkdtemp(prefix="a50-memory-", dir=where))
    try:
        t0 = time.perf_counter()
        mind.save_memory(scratch / "memory.npz")
        files = {p.name: p.stat().st_size for p in sorted(scratch.iterdir())}
        return {"bytes": int(sum(files.values())), "files": files, "seconds": round(time.perf_counter() - t0, 2)}
    except OSError as exc:
        # A reported column, not the answer: a full disk is recorded and the row goes on to its question.
        return {"bytes": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


class ShownLines:
    """Which of a paste's lines a chat call's document showed, by index, for the length of a ``with`` block: both
    views end in `system._shown_document`, which is wrapped to note its lines and the indices it shows -- the
    ``chosen`` lines, or line ``first`` alone when nothing fit -- and to return exactly what it returns."""

    def __init__(self) -> None:
        self.docs: list[dict] = []

    def __enter__(self) -> "ShownLines":
        import jepa.mind.system as S

        self._module, self._inner = S, S._shown_document

        def noted(lines, chosen, cost, hits, count, budget, first):
            got = self._inner(lines, chosen, cost, hits, count, budget, first)
            shown = sorted(chosen) if chosen else ([int(first)] if lines else [])
            self.docs.append({"lines": list(lines), "shown": [int(k) for k in shown]})
            return got

        S._shown_document = noted
        return self

    def __exit__(self, *exc) -> None:
        self._module._shown_document = self._inner

    def shown_ids(self, with_text: list[tuple[int, str]]) -> set[int] | None:
        """The entry ids the documents showed, given the paste's live lines with words, ``(id, text)`` in id order
        as `Mind._paste_words` reads them; None when a document's lines are not those (the view cannot be mapped
        to entries)."""
        texts = [t for _, t in with_text]
        out: set[int] = set()
        for doc in self.docs:
            if doc["lines"] != texts:
                return None
            out.update(int(with_text[k][0]) for k in doc["shown"])
        return out


def _sink(piece: str) -> None:
    """A streamed turn's sink: the reply is taken whole from `Mind.turn_detail`."""


def fresh_memory(mind, tier: str = "ram", latents_dir=None) -> None:
    """A fresh told store and self store on ``tier`` (`paste_tier`), the old ones closed first so an mmap tier's
    files go now and not at the next collection."""
    for store in (mind.memory, getattr(mind, "said", None)):
        if store is not None:
            store.close()
    mind.reset_memory(latents_on=tier, latents_dir=None if latents_dir is None else str(latents_dir))


def product_row(mind, text: str, info: dict, *, stream: bool = True, scratch=None, tier: str = "ram") -> dict:
    """One row through a product arm, unscored: a fresh memory (told and self stores) on ``tier``, the text kept
    as a paste the way chat.py's ``/paste`` keeps it, the memory file measured (``scratch``; None skips it), then
    the question as the next turn with no history, streamed as the verb streams. What the paste stored, what the
    turn recalled and showed (by entry: `ShownLines`), the process's peak RAM over the row, and what the bridge
    generated are recorded with it. ``info`` is the plan's row. The two halves are `paste_row` and `ask_row`,
    which row A50b calls apart to ask one paste twice."""
    rec, kept = paste_row(mind, text, info, scratch=scratch, tier=tier)
    asked = ask_row(mind, info, kept, stream=stream)
    rec["turn"] = asked["turn"]
    rec["process"] = {"before": kept["before"], "peak_reset": kept["peak_reset"], "after": process_memory()}
    rec["reply"], rec["raw"] = asked["reply"], asked["raw"]
    return rec


def paste_row(mind, text: str, info: dict, *, scratch=None, tier: str = "ram") -> tuple[dict, dict]:
    """`product_row`'s first half: a fresh memory on ``tier``, the paste, the memory file. ``(record, kept)``: the
    record's ``paste`` and ``memory_file``, and what `ask_row` reads after it -- the paste's id, each fact's entry
    id and the support's -- with the process's memory before the row and whether its peak was reset."""
    fresh_memory(mind, tier, None if scratch is None else Path(scratch) / "latents")
    gc.collect()
    before = process_memory()
    peak_reset = reset_peak_memory()
    t0 = time.perf_counter()
    got = mind.tell_paste(pasted_block(text))
    ingest = time.perf_counter() - t0
    units, ids, paste = list(got.sentences), [w.entry_id for w in got.writes], got.paste
    actions = dict(Counter(w.action for w in got.writes))
    # The encoded latents (896 KiB a line) are held by the result; drop them before the save and the turn, and give
    # the card back what encoding thousands of lines left cached, so the turn meets the card the probe measured.
    got.encoded.clear()
    del got
    gc.collect()
    P._free_cuda()
    live = {int(i) for i, _ in mind.memory.entries_from(paste_source(paste))}
    facts = fact_spans(text)
    where = fact_units(units, facts)
    fact_ids = [None if k is None else ids[k] for k in where]
    support = int(info["support_fact"])
    if facts[support]["sentence"] != info["support"] or facts[support]["start"] != info["support_start"]:
        raise RuntimeError(f"row {info['idx']}: the supporting fact is not the plan's")
    support_id = fact_ids[support]
    memory = mind.memory
    rec = {"paste": {"units": len(units), "units_match_plan": len(units) == info["units"], "actions": actions,
                     "ingest_seconds": round(ingest, 3), "paste": paste, "live_entries": len(live),
                     "fast": len(memory.fast), "slow": len(memory.slow), "sleeps": int(memory.n_sleeps),
                     "evicted": int(memory.counts.get("evicted", 0)),
                     "consolidated": int(memory.counts.get("consolidated", 0)),
                     "n_facts": len(facts), "facts_in_units": sum(k is not None for k in where),
                     "facts_stored": sum(i is not None and int(i) in live for i in fact_ids),
                     "support_unit": where[support], "support_stored": support_id is not None and int(support_id) in live,
                     "tier": tier, "tiers": memory.tiers}}
    rec["memory_file"] = (memory_file_bytes(mind, scratch, entries=len(memory.fast) + len(memory.slow))
                          if scratch is not None else None)
    return rec, {"paste": paste, "fact_ids": fact_ids, "support_id": support_id, "before": before,
                 "peak_reset": peak_reset}


def ask_row(mind, info: dict, kept: dict, *, stream: bool = True) -> dict:
    """`product_row`'s second half: the row's question as the next turn with no history, streamed as the verb
    streams, over the paste `paste_row` kept (``kept``). ``{"turn", "reply", "raw"}``: what the turn recalled and
    showed (by entry: `ShownLines`) and what the bridge generated. Where row A50b's reading task ran
    (``Mind.paste_ask``), the turn also records the setting it asked with and the ids it left out."""
    paste, fact_ids, support_id = kept["paste"], kept["fact_ids"], kept["support_id"]
    chats: list = []
    t1 = time.perf_counter()
    with P.chat_answers(mind.bridge, chats), ShownLines() as noted:
        reply, answers, routes = mind.turn_detail(info["question"], history=[], assistant=True,
                                                  **({"stream": _sink} if stream else {}))
    seconds = time.perf_counter() - t1
    recalled = {int(r.entry_id) for a in answers for r in (getattr(a, "recalled", None) or ())}
    texts = [str(s) for a in answers for s in (getattr(a, "reconstructed", None) or ())]
    views = [a.paste for a in answers if getattr(a, "paste", None) is not None]
    # What the documents showed, by entry: a fact said twice is two entries, and the stale copy is not the support.
    shown = noted.shown_ids([(i, t) for i, t in mind.memory.entries_from(paste_source(paste)) if t is not None])
    turn = {"routes": [str(r) for r in routes], "answer_routes": [str(getattr(a, "route", "")) for a in answers],
            "rerouted": any(bool(v.get("rerouted")) for v in views), "seconds": round(seconds, 3),
            "recalled": sorted(recalled), "facts_recalled": sum(i is not None and int(i) in recalled for i in fact_ids),
            "support_recalled": support_id is not None and int(support_id) in recalled,
            "facts_shown": None if shown is None else sum(i is not None and int(i) in shown for i in fact_ids),
            "support_shown": None if shown is None else support_id is not None and int(support_id) in shown,
            "support_sentence_shown": any(info["support"] in s for s in texts),
            "shown_lines": None if shown is None else len(shown),
            "documents": [d for v in views for d in v.get("documents") or ()],
            "chats": [{"prompt_tokens": int(c.prompt_tokens), "new_tokens": int(c.new_tokens),
                       "think_forced": c.think_forced, "cut": c.cut, "thinking_chars": len(c.thinking or "")}
                      for c in chats]}
    asked = [v["asked"] for v in views if v.get("asked")]
    if asked:
        # Row A50b's reading task, only where it ran, so a record of A50's arms is the record it was.
        turn.update({"asked": asked, "left_out": sorted({int(i) for v in views for i in v.get("left_out") or ()})})
    return {"turn": turn, "reply": str(reply)[:REPLY_CAP], "raw": " ".join(str(c.raw_text) for c in chats)[:REPLY_CAP]}


# --------------------------------------------------------------------------------------------------------------
# the resumable loop
# --------------------------------------------------------------------------------------------------------------

def resume_records(records: list[dict], *, retry: bool) -> list[dict]:
    """A resumed run's records. One left "started" is a row whose process died in it (an interrupt, an error and
    an out-of-memory each write their own): its deaths counted, and at `MAX_DEATHS` it is recorded as died and
    not run again -- a paste that kills the process would kill every resubmission -- else it waits to be run
    again, as an interrupted or errored row does. With ``retry`` a died or failed row is run again too, its
    count started afresh."""
    out = []
    for r in records:
        status = r.get("status")
        if status == "started":
            deaths = int(r.get("deaths", 0)) + 1
            r = {**r, "deaths": deaths, "status": "died" if deaths >= MAX_DEATHS else "interrupted",
                 "why": f"the process died during the row {deaths} time(s) (killed: out of RAM, or cancelled)"}
        if retry and r.get("status") in ("died", "failed"):
            r = {**r, "status": "interrupted", "deaths": 0}
        out.append(r)
    return out


def recoverable(exc: BaseException) -> bool:
    """A row's failure the run records and goes on past: the card out of memory on one row (torch's
    ``OutOfMemoryError``, by name, so this module needs no torch). Anything else is a defect and stops the run."""
    return type(exc).__name__ == "OutOfMemoryError"


def run_rows(state: dict, todo: list[tuple[str, dict]], do_row, write, *, label: str) -> None:
    """Every ``(length, plan row)`` of ``todo`` through ``do_row(length, row) -> record``, the state written after
    each, one record a row: any earlier unfinished one is replaced, keeping its count of deaths. A "started"
    record is written first (what a resume reads as a death), the full record after. An interrupt writes the row
    as interrupted and goes on up; a recoverable failure (`recoverable`) is recorded as failed and the run goes
    on; any other is recorded as an error, which a resume runs again, and stops the run. Progress lines carry an
    ETA from this run's seconds per done row at each length."""
    took: dict[str, list[float]] = {}
    for n, (length, row) in enumerate(todo, 1):
        base = {"length": length, "idx": row["idx"], "person": row["person"], "target": row["target"]}
        earlier = [r for r in state["records"] if (r.get("length"), r.get("idx")) == (length, row["idx"])]
        deaths = max((int(r.get("deaths", 0)) for r in earlier), default=0)
        state["records"] = [r for r in state["records"] if r not in earlier]
        counted = {"deaths": deaths} if deaths else {}
        state["records"].append({**base, "status": "started", **counted})
        write(state)
        t0 = time.perf_counter()
        try:
            rec = do_row(length, row)
        except KeyboardInterrupt:
            state["records"][-1] = {**base, "status": "interrupted", **counted}
            write(state)
            raise
        except Exception as exc:
            ok = recoverable(exc)
            state["records"][-1] = {**base, "status": "failed" if ok else "error", **counted,
                                    "why": f"{type(exc).__name__}: {exc}"[:600]}
            write(state)
            if not ok:
                raise
            say(f"[{n}/{len(todo)}] {label} {length} #{row['idx']}: failed ({type(exc).__name__}); going on")
            continue
        seconds = time.perf_counter() - t0
        state["records"][-1] = {**base, "status": "done", **counted, **rec, "row_seconds": round(seconds, 2)}
        write(state)
        done = state["records"][-1]
        if done["status"] == "done":  # a skipped row's seconds say nothing about the next row's
            took.setdefault(length, []).append(seconds)
        every = [s for v in took.values() for s in v] or [seconds]
        left = Counter(L for L, _ in todo[n:])
        eta = sum(np.mean(took.get(L) or every) * k for L, k in left.items())
        what = (f"{done.get('room')} {'right' if done.get('correct') else 'wrong'}" if done["status"] == "done"
                and "room" in done else done.get("status"))
        say(f"[{n}/{len(todo)}] {label} {length} #{row['idx']}: {what}, {seconds:.1f}s; ETA "
            f"{time.strftime('%H:%M:%S', time.gmtime(eta))}")


# --------------------------------------------------------------------------------------------------------------
# run (GPU)
# --------------------------------------------------------------------------------------------------------------

def label_gate(path) -> dict:
    """A scored run's precondition (amended 2026-10-05): the second hand check -- the pilot's replies never in the
    first sheet, labelled blind -- at `GATE_AGREE` of `GATE_N` or better, drawn and read back under this rule
    (`rule_fingerprint`). Recorded with it: the first check's file and this rule's agreement on its labels, which
    are design data. The first check alone no longer opens the gate: the rule it checked failed it."""
    if not path or not Path(path).is_file():
        raise SystemExit(f"--rows sample runs only after the answer rule's second hand check: --label-check {SECOND_JSON}, "
                         "written by --mode label-check --complement-of docs/log/a50-label-check.json with --labels")
    got = read_json(path)
    agreement = got.get("agreement") or {}
    if not got.get("complement_of"):
        raise SystemExit(f"{path} is a first hand check; the gate is the second (--complement-of), on the replies the "
                         "first sheet never held")
    rule = rule_fingerprint()
    if got.get("rule_sha256") != rule or got.get("rule_sha256_at_draw") != rule:
        raise SystemExit(f"{path} checked another answer rule (drawn under {got.get('rule_sha256_at_draw')}, read under "
                         f"{got.get('rule_sha256')}, this one {rule}); the check must be drawn and read under this rule")
    if not agreement.get("ok") or agreement.get("n") != GATE_N or agreement.get("agree", 0) < GATE_AGREE:
        raise SystemExit(f"{path}: the second hand check does not hold ({agreement or 'no labels read'}; needs "
                         f"{GATE_AGREE}/{GATE_N})")
    return {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "rule": got.get("rule"),
            "agreement": agreement, "design": got.get("design"), "first": got.get("complement_of")}


def row_texts(todo: list[tuple[str, dict]], root) -> dict:
    """``{(length, idx): text}``, fetched on this machine if missing and checked against the plan's hashes."""
    out, files = {}, {}
    for length, row in todo:
        if length not in files:
            B.fetch(length, Path(root))
            files[length] = B.load(length, Path(root))
        text = files[length][row["idx"]].input
        if sha256_text(text) != row["input_sha256"]:
            raise SystemExit(f"{length} #{row['idx']}: this machine's row is not the plan's (sha256 differs)")
        out[(length, row["idx"])] = text
    return out


RESUME_KEYS = ("row", "arm", "rows", "plan_sha256", "seed", "checkpoint", "worth", "prompts", "think_budget",
               "answer_tokens")


def run(args) -> dict:
    arm, kind = args.arm, args.rows
    plan_obj = read_json(args.plan)
    lengths = args.lengths or list(REGISTERED)
    rows = plan_rows(plan_obj, kind, lengths)
    if args.limit:
        rows = [(L, r) for L in lengths for r in [r for LL, r in rows if LL == L][:args.limit]]
    gate = label_gate(args.label_check) if kind == "sample" else None
    head = {"row": ROW, "arm": arm, "rows": kind, "plan": args.plan,
            "plan_sha256": hashlib.sha256(Path(args.plan).read_bytes()).hexdigest(), "seed": args.seed,
            "checkpoint": args.checkpoint, "worth": args.worth, "prompts": PROMPTS if arm in PLAIN_ARMS else None,
            "think_budget": P.THINK_BUDGET_TOKENS, "answer_tokens": P.BASE_MAX_NEW_TOKENS,
            "rule_sha256": rule_fingerprint(), "label_check": gate, "entry_bytes": ENTRY_BYTES}
    state = {"header": head, "records": []}
    if args.resume and Path(args.json).is_file():
        old = read_json(args.json)
        moved = [k for k in RESUME_KEYS if old["header"].get(k) != head.get(k)]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {args.json} was written")
        state["records"] = resume_records(old["records"], retry=args.retry)
        for key in ("probe", "window", "line", "controls", "budget", "thresholds_from"):
            if key in old["header"]:
                head[key] = old["header"][key]
    finished = {(r["length"], r["idx"]) for r in state["records"] if r.get("status") in FINISHED}
    todo = [(L, r) for L, r in rows if (L, r["idx"]) not in finished]
    say(f"{arm} on the {kind} rows at {lengths}: {len(rows)} rows, {len(rows) - len(todo)} finished, {len(todo)} to run")
    write_json(args.json, state)
    if not todo:
        return state
    texts = row_texts(todo, args.data_root)
    if arm in PLAIN_ARMS:
        run_plain(args, state, todo, texts)
    else:
        run_product(args, state, todo, texts)
    return state


def run_plain(args, state: dict, todo, texts: dict) -> None:
    """The floor, the ceiling or the window: plain Qwen3 through `bench_product.base_think_generate`, one prompt at
    a time. A prompt asked before in this artefact (the floor's four questions, the ceiling's sentences, which are
    the same at every length) is not generated again: greedy decoding of one prompt on one model is one reply, so
    the earlier reply is the reply, marked ``same_prompt_as``. A window that runs out of memory on a row is tried
    once more a probe step smaller, recorded in the row's ``window_tokens``."""
    from jepa.mind.bridge import think_budget_ids

    arm, head = args.arm, state["header"]
    mind, _kwargs, provenance = P.load_product_mind(args.checkpoint, args.worth, args.device)
    model = mind.reader.model
    tok = model.tok
    head["thresholds_from"] = provenance
    head["controls"] = {"ref_think_liveness": P.ref_think_liveness(model)}
    generation = P.THINK_BUDGET_TOKENS + len(think_budget_ids(tok)[2]) + P.BASE_MAX_NEW_TOKENS

    def count(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def rendered(body: str) -> int:
        return count(P.base_chat_text(tok, body, thinking=True))

    if arm == WINDOW:
        if "probe" not in head:
            longest = max(texts.values(), key=len)
            head["probe"] = probe_context(model, tok(longest, add_special_tokens=False)["input_ids"],
                                          generation=generation, step=args.probe_step)
        limit = head["probe"]["context_limit"]
        if limit is None:
            raise SystemExit(f"the probe found no window: {head['probe']['tried']}")
        head["window"] = {"context_limit": limit, "generation_limit": generation, "window_tokens": limit - generation}
        say(f"window: {limit} tokens in all, {limit - generation} for the prompt beside a {generation}-token generation")
    asked = {r["prompt_sha256"]: r for r in state["records"] if r.get("status") == "done" and "prompt_sha256" in r}

    def do_row(length: str, row: dict) -> dict:
        text = texts[(length, row["idx"])]
        cut = None
        if arm == WINDOW:
            window = head["window"]["window_tokens"]
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            prompt = None
            for attempt in range(2):
                cut = window_cut(text, limit=window, offsets=enc["offset_mapping"],
                                 prompt_tokens=lambda kept: rendered(PROMPTS[WINDOW].format(text=kept,
                                                                                           question=row["question"])))
                facts = fact_spans(text)
                cut.update({"window_tokens": window, "support_in_window": row["support_start"] >= cut["start"],
                            "n_facts": len(facts), "facts_in_window": sum(f["start"] >= cut["start"] for f in facts),
                            "tokens_match_plan": cut["text_tokens"] == row["tokens"]})
                prompt = PROMPTS[WINDOW].format(text=text[cut["start"]:], question=row["question"])
                try:
                    out = P.base_think_generate(model, [prompt])[0]
                    break
                except Exception as exc:
                    if attempt or not recoverable(exc):
                        raise
                    gc.collect()
                    P._free_cuda()
                    say(f"{length} #{row['idx']}: out of memory at a {window}-token window; once more at "
                        f"{window - args.probe_step}")
                    window -= args.probe_step
        else:
            prompt = PROMPTS[arm].format(question=row["question"], support=row["support"])
            key = sha256_text(prompt)
            if key in asked:
                old = asked[key]
                return {k: old[k] for k in ("prompt_sha256", "prompt_tokens", "reply", "think_tokens", "think_forced",
                                            "cut", "new_tokens", "seconds") if k in old} | {
                    "same_prompt_as": f"{old['length']}#{old['idx']}"}
            out = P.base_think_generate(model, [prompt])[0]
        rec = {"prompt_sha256": sha256_text(prompt), "prompt_tokens": rendered(prompt),
               "reply": out["reply"][:REPLY_CAP], "think_tokens": out["think_tokens"], "think_forced": out["think_forced"],
               "cut": out["cut"], "new_tokens": out["new_tokens"], "seconds": round(out["seconds"], 2),
               **({"window": cut} if cut is not None else {})}
        asked.setdefault(rec["prompt_sha256"], {**rec, "length": length, "idx": row["idx"]})
        return rec

    def scored_row(length: str, row: dict) -> dict:
        rec = do_row(length, row)
        return {**rec, **scored(rec["reply"], row["person"], row["target"])}

    run_rows(state, todo, scored_row, lambda s: write_json(args.json, s), label=arm)


def document_budget(mind, questions: list[str], window_from) -> dict:
    """product-budgeted's B (`budget_terms`), on the loaded line inside its settings: the context limit the window
    arm measured (``window_from``, its artefact), the line's thinking budget, early-stop text and answer budget, the
    longest of ``questions`` in the line's tokens, and the frame its document is shown in (`frame_tokens`)."""
    from jepa.mind.bridge import think_budget_ids

    if not window_from or not Path(window_from).is_file():
        raise SystemExit("product-budgeted reads the window arm's measured limit: --window-from "
                         "docs/log/a50-run-window.json")
    window = read_json(window_from)["header"].get("window") or {}
    if not window.get("context_limit"):
        raise SystemExit(f"{window_from} holds no measured window")
    bridge, tok = mind.bridge, mind.bridge._tokenizer

    def count(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    longest = max(questions, key=count)
    terms = budget_terms(context_limit=window["context_limit"], think=bridge.think_budget,
                         early=len(think_budget_ids(tok)[2]), answer=bridge.chat_max_new_tokens,
                         question=count(longest), frame=frame_tokens(mind, longest))
    return {**terms, "window_from": {"path": str(window_from),
                                     "sha256": hashlib.sha256(Path(window_from).read_bytes()).hexdigest()}}


def run_product(args, state: dict, todo, texts: dict) -> None:
    """The product arms on the verb's line (`a45_tools.load_line`), inside its settings
    (`bench_product.arm_settings`). product-budgeted sets `Mind.paste_budget` to B's document budget
    (`document_budget`) for the length of the run; a row that runs out of memory there is asked once more with the
    budget one probe step lower, recorded in its ``paste_budget``."""
    import a45_tools as A45

    from jepa.mind.system import PASTE_DOCUMENT

    arm, head = args.arm, state["header"]
    mind, verb, spec, line = A45.load_line(args)
    if mind.paste_mode != PASTE_DOCUMENT:
        raise SystemExit(f"the verb's line keeps a paste as {mind.paste_mode!r}; A50 is registered on 'document'")
    if "line" in head and head["line"]["verb"]["argv"] != line["verb"]["argv"]:
        raise SystemExit(f"--resume refused: the relay chat verb has moved since {args.json} was written")
    head["line"] = line
    with P.arm_settings(mind, spec):
        if arm == BUDGETED:
            # Every question qa1 asks, not the rows left to run: B is one number for the run, resumed or not.
            terms = document_budget(mind, [f"Where is {p}?" for p in PERSONS], args.window_from)
            if "budget" in head and head["budget"]["doc"] != terms["doc"]:
                raise SystemExit(f"--resume refused: the document budget was {head['budget']['doc']} and is now "
                                 f"{terms['doc']}")
            head["budget"] = terms
            say(f"product-budgeted: B {terms['registered']} as registered, {terms['doc']} tokens of shown lines")
        mind.paste_budget = head["budget"]["doc"] if arm == BUDGETED else None

        def do_row(length: str, row: dict) -> dict:
            # The last row's memory is let go before the RAM is read, or a 64k row would be judged beside it.
            fresh_memory(mind)
            gc.collect()
            have = available_ram()
            tier, need = paste_tier(row["units"], have)
            if tier is None:
                return {"status": "skipped", "why": f"ram: even the encoded paste does not fit ({need})", "ram": need}
            try:
                for attempt in range(2):
                    try:
                        rec = product_row(mind, texts[(length, row["idx"])], row, stream=True, scratch=args.scratch,
                                          tier=tier)
                        break
                    except Exception as exc:
                        if attempt or arm != BUDGETED or not recoverable(exc):
                            raise
                        gc.collect()
                        P._free_cuda()
                        say(f"{length} #{row['idx']}: out of memory at a document budget of {mind.paste_budget}; "
                            f"once more at {mind.paste_budget - args.probe_step}")
                        mind.paste_budget -= args.probe_step
                rec["paste_budget"] = mind.paste_budget
            finally:
                # The run's budget again for the next row, whatever this one did.
                mind.paste_budget = head["budget"]["doc"] if arm == BUDGETED else None
            rec["ram"] = need
            return {**rec, **scored(rec["reply"], row["person"], row["target"])}

        try:
            run_rows(state, todo, do_row, lambda s: write_json(args.json, s), label=arm)
        finally:
            mind.paste_budget = None


# --------------------------------------------------------------------------------------------------------------
# label check (CPU)
# --------------------------------------------------------------------------------------------------------------

LABEL_HOW = ("Blind: for each reply, write the room it gives as where the person asked is (bathroom, bedroom, garden, "
             "hallway, kitchen, office), or none when it gives no room or no one answer; one JSON line a reply, "
             "{\"id\": \"L01\", \"label\": \"garden\"}, then pass the file as --labels. The rule's reading, the arm "
             "and the row's room are kept out of this sheet and come back beside the labels once they are read.")
# The second check (amended 2026-10-05, after v1 failed the first): the pilot's replies never in the first sheet, and
# the gate on them, as registered: at least 19 of 20.
SECOND_PREFIX, GATE_N, GATE_AGREE = "M", 20, 19
SECOND_JSON = "docs/log/a50-label-check-2.json"


def label_sample(records_by_arm: dict, *, n: int = LABEL_SAMPLE, seed: int = SEED) -> list[dict]:
    """``n`` replies for the hand check, stratified over the arms (an equal share each, seeded, the rest filled
    from what is left), one per distinct answer of an arm, shuffled, under opaque ids: each with its question and
    its whole answer as the user saw it (thinking removed), and the key to its record. No reading and no room:
    the labels are made blind, and the rule is set beside them only when they are read back (`label_check`)."""
    rng = random.Random(f"{seed}|labels")
    pools = {}
    for arm in ARMS:
        seen, pool = set(), []
        for r in records_by_arm.get(arm) or ():
            text = answer_text(r.get("reply", ""))
            if r.get("status") == "done" and text not in seen:
                seen.add(text)
                pool.append(r)
        rng.shuffle(pool)
        pools[arm] = pool
    share = n // max(1, sum(1 for p in pools.values() if p))
    picked = [(arm, r) for arm, pool in pools.items() for r in pool[:share]]
    rest = [(arm, r) for arm, pool in pools.items() for r in pool[share:]]
    rng.shuffle(rest)
    picked = (picked + rest)[:n]
    rng.shuffle(picked)
    return [sheet_item(f"L{i:02d}", arm, r) for i, (arm, r) in enumerate(picked, 1)]


def sheet_item(item_id: str, arm: str, r: dict) -> dict:
    """One reply as a blind sheet shows it: its question and its whole answer as the user saw it (thinking
    removed), and the key to its record."""
    return {"id": item_id, "question": f"Where is {r['person']}?",
            "answer": _THINK_SHOWN.sub(" ", P.strip_thinking_all(str(r["reply"]))).strip(),
            "key": {"arm": arm, "length": r["length"], "idx": r["idx"]}}


def label_complement(records_by_arm: dict, taken: set, *, seed: int = SEED) -> list[dict]:
    """The second check's sheet: every finished reply of the pilot whose record was not in the first sheet
    (``taken``: ``(arm, length, idx)`` keys), shuffled (seeded apart from the first draw), under ids M01, M02, ...
    Not deduplicated: the registration asks for the replies never labelled, and a reply whose words repeat a
    labelled one is marked as such only when the labels are read back (`label_check`), so the sheet stays blind."""
    rest = [(arm, r) for arm in ARMS for r in records_by_arm.get(arm) or ()
            if r.get("status") == "done" and (arm, r["length"], r["idx"]) not in taken]
    random.Random(f"{seed}|labels|complement").shuffle(rest)
    return [sheet_item(f"{SECOND_PREFIX}{i:02d}", arm, r) for i, (arm, r) in enumerate(rest, 1)]


def design_agreement(first: dict, records: dict) -> dict:
    """This rule on the first sheet's labelled replies: design data since the rule was rewritten after reading
    them, so reported beside the gate and never as it."""
    labels = first.get("labels") or {}
    rows = []
    for i in first["items"]:
        r = records[(i["key"]["arm"], i["key"]["length"], i["key"]["idx"])]
        room, how = read_room(r["reply"], r["person"])
        rows.append({"id": i["id"], "label": labels.get(i["id"]), "rule": room or "none", "how": how})
    n = sum(r["label"] is not None for r in rows)
    agree = sum(r["label"] == r["rule"] for r in rows)
    return {"agree": agree, "n": n, "rate": agree / n if n else None, "rule_then": first.get("rule_sha256"),
            "disagree": [r for r in rows if r["label"] is not None and r["label"] != r["rule"]],
            "what": "design data: this rule was written after reading these labels"}


def read_labels(path, ids: set[str]) -> dict[str, str]:
    """``{id: room or "none"}`` from a JSON-lines file, refused unless it labels exactly ``ids`` with rooms or none."""
    labels = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            got = json.loads(line)
            labels[str(got["id"])] = str(got["label"]).strip().lower()
    if set(labels) != ids:
        raise SystemExit(f"--labels {path} labels {sorted(set(labels) ^ ids)} that are not this sample's")
    bad = sorted(v for v in labels.values() if v not in ROOMS + ("none",))
    if bad:
        raise SystemExit(f"--labels: {bad} are not rooms or 'none'")
    return labels


def label_path(args) -> str:
    """Where ``--mode label-check`` writes: ``--json``, else the first check's file, or `SECOND_JSON` for the second,
    so a second check never lands on the first by default."""
    return args.json or (SECOND_JSON if args.complement_of else "docs/log/a50-label-check.json")


def label_check(args) -> dict:
    """``--mode label-check``: a blind sheet of the pilot's replies, and with ``--labels`` the hand labels read back
    beside this rule's reading of the same replies.

    Without ``--complement-of``, the first check: `label_sample`'s 40 under ids L01-L40, gated at `LABEL_AGREEMENT`.
    With ``--complement-of`` the first check's file, the second (the amendment's gate): every pilot reply that first
    sheet did not hold (`label_complement`), ids M01 on, gated at `GATE_AGREE` of `GATE_N`; this rule's agreement on
    the first sheet's labels is recorded beside it as design data (`design_agreement`). The sheet records the rule's
    fingerprint when it is drawn, and the labels are read back only against that drawn sheet, under that rule: a rule
    changed after its gate's replies were drawn is a rule fitted to them."""
    runs = [read_json(p) for p in args.runs]
    records: dict[tuple, dict] = {}
    by_arm: dict[str, list] = {}
    for got in runs:
        arm = got["header"].get("arm")
        if got["header"].get("rows") != "pilot":
            raise SystemExit(f"{arm}: the hand check reads the pilot's replies, not the scored rows")
        by_arm.setdefault(arm, []).extend(got["records"])
        records.update({(arm, r["length"], r["idx"]): r for r in got["records"]})
    first = None
    if args.complement_of:
        if Path(label_path(args)).resolve() == Path(args.complement_of).resolve():
            raise SystemExit("--complement-of names the file this check would write: give the second check its own --json")
        first = read_json(args.complement_of)
        if not first.get("labels"):
            raise SystemExit(f"{args.complement_of} holds no labels: the second check follows a labelled first one")
        taken = {(i["key"]["arm"], i["key"]["length"], i["key"]["idx"]) for i in first["items"]}
        items = label_complement(by_arm, taken, seed=args.seed)
    else:
        items = label_sample(by_arm, seed=args.seed)
    rule = rule_fingerprint()
    out = {"row": ROW, "rule": RULE, "rule_sha256": rule, "rule_sha256_at_draw": rule,
           "runs": [str(p) for p in args.runs],
           "sample_sha256": sha256_text(json.dumps([[i["id"], i["answer"]] for i in items])), "items": items,
           "labels": None, "agreement": None, "how": LABEL_HOW.replace("L01", items[0]["id"] if items else "L01")}
    if first is not None:
        out.update({"complement_of": {"path": str(args.complement_of),
                                      "sha256": hashlib.sha256(Path(args.complement_of).read_bytes()).hexdigest(),
                                      "n_items": len(first["items"])},
                    "design": design_agreement(first, records), "gate": {"required": GATE_AGREE, "of": GATE_N}})
    if args.labels:
        drawn = Path(label_path(args))
        if not drawn.is_file():
            raise SystemExit(f"--labels reads back a sheet drawn before it, and {drawn} does not exist: draw it first")
        prior = read_json(drawn)
        if prior.get("sample_sha256") != out["sample_sha256"]:
            raise SystemExit(f"{drawn} holds another sample than these runs draw: the labels are not for these replies")
        out["rule_sha256_at_draw"] = prior.get("rule_sha256_at_draw") or prior.get("rule_sha256")
        labels = read_labels(args.labels, {i["id"] for i in items})
        seen = set()
        if first is not None:
            seen = {(answer_text(records[(i["key"]["arm"], i["key"]["length"], i["key"]["idx"])]["reply"]),
                     records[(i["key"]["arm"], i["key"]["length"], i["key"]["idx"])]["person"]) for i in first["items"]}
        for i in items:
            r = records[(i["key"]["arm"], i["key"]["length"], i["key"]["idx"])]
            room, how = read_room(r["reply"], r["person"])
            i.update({"label": labels[i["id"]], "rule": room or "none", "how": how, "target": r["target"],
                      **({"words_labelled_before": (answer_text(r["reply"]), r["person"]) in seen}
                         if first is not None else {})})
        disagree = [i for i in items if i["label"] != i["rule"]]
        agree = len(items) - len(disagree)
        out["labels"] = labels
        out["agreement"] = {"agree": agree, "n": len(items), "rate": agree / len(items),
                            "ok": agree / len(items) >= LABEL_AGREEMENT, "threshold": LABEL_AGREEMENT,
                            "disagree": [{k: i[k] for k in ("id", "label", "rule", "how")} for i in disagree]}
        if first is not None:
            fresh = [i for i in items if not i["words_labelled_before"]]
            frozen = out["rule_sha256_at_draw"] == rule
            out["agreement"].update({
                "ok": len(items) == GATE_N and agree >= GATE_AGREE and frozen, "threshold": f"{GATE_AGREE}/{GATE_N}",
                "rule_frozen_since_draw": frozen,
                # The replies whose words no earlier sheet held: what the check says about text the rule has not met.
                "fresh": {"agree": sum(i["label"] == i["rule"] for i in fresh), "n": len(fresh)}})
    return out


def label_md(out: dict) -> str:
    """The sheet: before labels, each reply's id, question and whole answer, nothing else; after, the agreement
    and, beside each answer, the label, the rule's reading and how the rule read it."""
    which = "second hand check: the pilot's replies never in the first sheet" if out.get("complement_of") else "hand check"
    lines = [f"# A50 answer rule: {which} ({len(out['items'])} pilot replies)", "",
             f"Rule fingerprint `{out['rule_sha256'][:12]}`. {out['how']}", ""]
    a = out.get("agreement")
    if a:
        threshold = a["threshold"] if isinstance(a["threshold"], str) else f"{a['threshold']:.2f}"
        lines += [f"**Agreement {a['agree']}/{a['n']} ({a['rate']:.3f}), {'holds' if a['ok'] else 'FAILS'} the "
                  f"{threshold} threshold.**", ""]
        if a.get("fresh"):
            lines += [f"Replies whose words no earlier sheet held: {a['fresh']['agree']}/{a['fresh']['n']}.", ""]
        if out.get("design"):
            d = out["design"]
            lines += [f"This rule on the first sheet's labels (design data): {d['agree']}/{d['n']}.", ""]
    for i in out["items"]:
        lines += [f"## {i['id']}: {i['question']}", ""] + [f"> {line}" for line in (i["answer"] or "(empty)").splitlines()]
        if a:
            mark = "agrees" if i["label"] == i["rule"] else "**DISAGREES**"
            lines += ["", f"label `{i['label']}`, rule `{i['rule']}` ({i['how']}): {mark}"]
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# score (CPU)
# --------------------------------------------------------------------------------------------------------------

def bars(pairs: dict, past: dict, flat: dict | None) -> dict:
    """The three registered bars, each True, False, or None where it cannot be read: from the paired differences
    (``pairs[length]["product-window"]``), which lengths are past the window (``past[length]``: every row's text
    alone over the window, `past_window`; None where unknown) and ``flat``, the product's 64k rows less its 1k
    rows paired over the stories done at both. A length past the window with no pair leaves bar 1 unread."""
    over = [L for L in REGISTERED if past.get(L)]
    by = {}
    for L in over:
        d = (pairs.get(L) or {}).get(f"{PRODUCT}-{WINDOW}") or {}
        by[L] = {"value": d.get("value"), "lo": d.get("lo"), "hi": d.get("hi"), "n": d.get("n"),
                 "holds": None if d.get("value") is None else bool(d["value"] >= BARS["past_window_gain"] and d["lo"] > 0)}
    unknown = [L for L in REGISTERED if past.get(L) is None]
    bar1 = {"lengths": over, "by_length": by, "threshold": BARS["past_window_gain"], "unknown": unknown,
            "holds": None if not over or unknown or any(b["holds"] is None for b in by.values())
            else all(b["holds"] for b in by.values())}
    inside = (pairs.get(INSIDE_LENGTH) or {}).get(f"{PRODUCT}-{WINDOW}") or {}
    any_cut = past.get(f"{INSIDE_LENGTH}_any_cut")
    bar2 = {"length": INSIDE_LENGTH, "value": inside.get("value"), "lo": inside.get("lo"), "n": inside.get("n"),
            "threshold": -BARS["inside_window_loss"],
            # The bar's premise, "where everything fits": no row of the window arm at this length was cut.
            "premise_everything_fits": None if any_cut is None else not any_cut,
            "holds": None if inside.get("value") is None else bool(inside["value"] >= -BARS["inside_window_loss"])}
    flat = flat or {}
    bar3 = {"from": FLAT_FROM, "to": FLAT_TO, "value": flat.get("value"), "lo": flat.get("lo"), "n": flat.get("n"),
            "threshold": -BARS["flat_loss"],
            "holds": None if flat.get("value") is None else bool(flat["value"] >= -BARS["flat_loss"])}
    return {"past_window": bar1, "inside_window": bar2, "flat": bar3,
            "all_hold": None if None in (bar1["holds"], bar2["holds"], bar3["holds"]) else
            bool(bar1["holds"] and bar2["holds"] and bar3["holds"])}


def past_window(plan_obj: dict, lengths, window_tokens: int | None, window_rows: dict) -> dict:
    """Which lengths are past the window: ``{length: every scored row's text alone longer than the window}``, read
    from the plan's token counts against the window arm's measured window, so a length whose window rows failed is
    still placed; None for every length when no window was measured. ``<length>_any_cut``: whether any row there
    was cut, read off the window arm's rows where they ran (bar 2's premise), else off the plan."""
    out: dict = {}
    for L in lengths:
        rows = plan_obj["lengths"][L]["sample"]
        if window_tokens is None:
            out[L] = out[f"{L}_any_cut"] = None
            continue
        out[L] = all(int(r["tokens"]) > int(window_tokens) for r in rows)
        ran = window_rows.get(L)
        out[f"{L}_any_cut"] = any(ran) if ran else any(int(r["tokens"]) > int(window_tokens) for r in rows)
    return out


def _rows_by_arm(runs: list[dict]) -> dict:
    """``{arm: {(length, idx): record}}`` of the finished records of scored-row runs, each re-read by the rule."""
    out: dict[str, dict] = {}
    for got in runs:
        head = got["header"]
        if head.get("rows") != "sample":
            raise SystemExit(f"{head.get('arm')}: score reads scored-row runs; this one ran the {head.get('rows')} rows")
        mine = out.setdefault(head["arm"], {})
        for r in got["records"]:
            if r.get("status") in FINISHED:
                rec = dict(r)
                if rec["status"] == "done":
                    rec.update(scored(rec.get("reply", ""), rec["person"], rec["target"]))
                mine[(rec["length"], rec["idx"])] = rec
    return out


def _median(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def product_columns(recs: list[dict]) -> dict:
    """What a product arm's rows at one length cost and kept: the reported columns."""
    done = [r for r in recs if r["status"] == "done"]
    paste = [r["paste"] for r in done]
    turn = [r["turn"] for r in done]
    files = [(r.get("memory_file") or {}).get("bytes") for r in done]
    return {"n_done": len(done), "memory_file_bytes": {"median": _median(files), "mean": _mean(files),
                                  "max": max((f for f in files if f is not None), default=None)},
            "units": _median(p["units"] for p in paste), "live_entries": _median(p["live_entries"] for p in paste),
            "evicted": _median(p["evicted"] for p in paste), "consolidated": _median(p["consolidated"] for p in paste),
            "ingest_seconds": {"median": _median(p["ingest_seconds"] for p in paste),
                               "mean": _mean(p["ingest_seconds"] for p in paste)},
            "answer_seconds": {"median": _median(t["seconds"] for t in turn), "mean": _mean(t["seconds"] for t in turn)},
            "facts_stored": _mean(p["facts_stored"] / max(1, p["n_facts"]) for p in paste),
            "facts_recalled": _mean(t["facts_recalled"] for t in turn),
            "support_stored": _mean(p["support_stored"] for p in paste),
            "support_recalled": _mean(t["support_recalled"] for t in turn),
            "support_shown": _mean(t["support_shown"] for t in turn),
            "support_shown_unmapped": sum(t["support_shown"] is None for t in turn),
            "facts_shown": _mean(t["facts_shown"] for t in turn),
            "rerouted": _mean(t["rerouted"] for t in turn),
            "document_tokens": _median(d.get("tokens") for t in turn for d in t["documents"]),
            "shown_lines": _median(t["shown_lines"] for t in turn),
            "prompt_tokens": _median(c["prompt_tokens"] for t in turn for c in t["chats"]),
            "prompt_tokens_max": max((c["prompt_tokens"] for t in turn for c in t["chats"]), default=None),
            "tiers": dict(Counter(p["tier"] for p in paste)),
            "peak_rss_mib": max((((r.get("process") or {}).get("after") or {}).get("hwm_mib") or 0 for r in done),
                                default=None),
            "units_match_plan": all(p["units_match_plan"] for p in paste)}


def paired_on(x: dict, y: dict, *, n_boot: int, seed: int) -> dict | None:
    """``mean(x) - mean(y)`` over the row indices both hold, with `bench_general.paired_bootstrap`'s interval."""
    common = sorted(set(x) & set(y))
    if not common:
        return None
    return BG.paired_bootstrap([x[i] for i in common], [y[i] for i in common], n_boot=n_boot, seed=seed)


def statuses(runs: list[dict], plan_obj: dict) -> dict:
    """``{arm: {length: {status: rows}}}`` over every record of every run, with the rows the plan asks and the rows
    no record holds yet: what a rate's ``n`` leaves unsaid."""
    out: dict[str, dict] = {}
    for got in runs:
        arm = got["header"]["arm"]
        for L in plan_obj["header"]["lengths"]:
            mine = [r for r in got["records"] if r.get("length") == L]
            if not mine:
                continue
            counts = dict(Counter(r.get("status") for r in mine))
            asked = len(plan_obj["lengths"][L]["sample"])
            out.setdefault(arm, {})[L] = {**counts, "planned": asked, "no_record": asked - len(mine)}
    return out


def score(args) -> dict:
    plan_obj = read_json(args.plan)
    runs = [read_json(p) for p in args.runs]
    rows = _rows_by_arm(runs)
    heads = {got["header"]["arm"]: got["header"] for got in runs}
    lengths = [L for L in plan_obj["header"]["lengths"] if any(L == key[0] for arm in rows.values() for key in arm)]
    acc: dict[str, dict] = {}
    pairs: dict[str, dict] = {}
    cut_rows: dict[str, list] = {}
    columns: dict[str, dict] = {}

    def correct(arm: str, L: str) -> dict:
        return {k[1]: r["correct"] for k, r in (rows.get(arm) or {}).items() if k[0] == L and r["status"] == "done"}

    for L in lengths:
        for arm in ARMS:
            got = correct(arm, L)
            if got:
                acc.setdefault(arm, {})[L] = BG.bootstrap_mean(list(got.values()), n_boot=args.boot, seed=args.seed)
        for a, b in PAIRS:
            got = paired_on(correct(a, L), correct(b, L), n_boot=args.boot, seed=args.seed)
            if got is not None:
                pairs.setdefault(L, {})[f"{a}-{b}"] = got
        window = [r for k, r in (rows.get(WINDOW) or {}).items() if k[0] == L and r["status"] == "done"]
        if window:
            cut = cut_rows[L] = [bool(r["window"]["cut"]) for r in window]
            columns.setdefault(WINDOW, {})[L] = {
                "n_done": len(window), "cut_rows": sum(cut),
                "support_in_window": _mean(r["window"]["support_in_window"] for r in window),
                "facts_in_window": _mean(r["window"]["facts_in_window"] / max(1, r["window"]["n_facts"])
                                         for r in window),
                "prompt_tokens": _median(r["prompt_tokens"] for r in window),
                "seconds": _median(r["seconds"] for r in window),
                "think_forced": _mean(r["think_forced"] for r in window)}
        for arm in PRODUCT_ARMS:
            recs = [r for k, r in (rows.get(arm) or {}).items() if k[0] == L]
            if recs:
                columns.setdefault(arm, {})[L] = product_columns(recs)
    window_tokens = ((heads.get(WINDOW) or {}).get("window") or {}).get("window_tokens")
    # Every planned length is placed, run or not: a registered length with no rows yet leaves bar 1 unread.
    past = past_window(plan_obj, plan_obj["header"]["lengths"], window_tokens, cut_rows)
    # Bar 3 on the same stories at both lengths: a 64k row skipped or failed takes its 1k row out with it.
    flat = paired_on(correct(PRODUCT, FLAT_TO), correct(PRODUCT, FLAT_FROM), n_boot=args.boot, seed=args.seed)
    pooled = {}
    for arm in ARMS:
        vals = [r["correct"] for k, r in (rows.get(arm) or {}).items() if k[0] in REGISTERED and r["status"] == "done"]
        if vals:
            pooled[arm] = BG.bootstrap_mean(vals, n_boot=args.boot, seed=args.seed)
    rule = rule_fingerprint()
    out = {"row": ROW, "rule_sha256": rule, "plan_sha256": hashlib.sha256(Path(args.plan).read_bytes()).hexdigest(),
           "runs": [{"path": str(p), "arm": got["header"]["arm"], "records": len(got["records"]),
                     "plan_sha256": got["header"].get("plan_sha256"),
                     "rule_same_as_run": got["header"].get("rule_sha256") == rule} for p, got in zip(args.runs, runs)],
           "seed": args.seed, "boot": args.boot, "lengths": lengths,
           "accuracy": acc, "pooled_registered": pooled, "paired": pairs,
           "window": (heads.get(WINDOW) or {}).get("window"), "probe": (heads.get(WINDOW) or {}).get("probe"),
           "budget": (heads.get(BUDGETED) or {}).get("budget"), "label_check": (heads.get(PRODUCT) or {}).get("label_check"),
           "past_window": {L: past.get(L) for L in plan_obj["header"]["lengths"]}, "columns": columns,
           "statuses": statuses(runs, plan_obj), "flat_paired": flat,
           "bars": bars(pairs, past, flat), "bars_registered": BARS,
           "reported_not_barred": [f"{BUDGETED}-{PRODUCT}", f"{BUDGETED}-{WINDOW}", "128k (OPTIONAL)"],
           "chance": round(1 / len(ROOMS), 4)}
    return out


def _fmt(block) -> str:
    if not block or block.get("value") is None:
        return "-"
    return f"{block['value']:.3f} [{block['lo']:.3f}, {block['hi']:.3f}]"


def score_md(out: dict) -> str:
    L = out["lengths"]
    lines = ["# A50: past the window -- accuracy per length (50 rows a length planned; 95 % bootstrap; n per cell "
             "under Rows)", "", f"Window: {out.get('window')}", "", "| arm | " + " | ".join(L) + " | pooled (registered) |",
             "|---|" + "---|" * (len(L) + 1)]
    for arm in ARMS:
        if arm in out["accuracy"]:
            lines.append(f"| {arm} | " + " | ".join(_fmt(out["accuracy"][arm].get(x)) for x in L)
                         + f" | {_fmt(out['pooled_registered'].get(arm))} |")
    lines += ["", "## Paired differences", "", "| pair | " + " | ".join(L) + " |", "|---|" + "---|" * len(L)]
    for a, b in PAIRS:
        key = f"{a}-{b}"
        if any(key in (out["paired"].get(x) or {}) for x in L):
            lines.append(f"| {key} | " + " | ".join(_fmt((out["paired"].get(x) or {}).get(key)) for x in L) + " |")
    b = out["bars"]
    lines += ["", "## Bars", "", f"1. past the window ({b['past_window']['lengths']}): product - window >= +0.20, lo > 0: "
              f"**{b['past_window']['holds']}** {b['past_window']['by_length']}",
              f"2. at 1k: product - window = {b['inside_window']['value']} >= -0.10: **{b['inside_window']['holds']}**",
              f"3. product 64k - 1k = {b['flat']['value']} (paired over {b['flat']['n']} stories) >= -0.15: "
              f"**{b['flat']['holds']}**", "",
              "## Rows", "", "```", json.dumps(out["statuses"], indent=1), "```", "",
              "## Reported", "", "```", json.dumps(out["columns"], indent=1, default=str), "```"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("plan", "run", "label-check", "score"), required=True)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--rows", choices=ROWS_KINDS, default="sample")
    ap.add_argument("--lengths", type=csv_list(str, choices=REGISTERED + OPTIONAL), nargs="+", default=None)
    ap.add_argument("--with-128k", action="store_true", help="plan: 128k's rows too (reported if its memory fits)")
    ap.add_argument("--limit", type=int, default=None, help="run: rows a length (a smoke run)")
    ap.add_argument("--plan", default="docs/log/a50-plan.json")
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--runs", type=csv_list(str), nargs="+", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--complement-of", default=None, help="label-check: the first check's file; draws the second check "
                                                          "on the pilot replies that sheet never held (ids M01 on)")
    ap.add_argument("--label-check", default=None)
    ap.add_argument("--window-from", default=None)
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--self-route-head", default="checkpoints/mind-self-route-v4.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-root", default=str(B.DATA_DIR))
    ap.add_argument("--scratch", default="runs/a50-scratch", help="where each row's memory file is saved, measured "
                                                                  "and deleted")
    ap.add_argument("--probe-step", type=int, default=PROBE_STEP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry", action="store_true", help="run again the rows a resume finds died or failed")
    args = ap.parse_args(argv)
    args.lengths = flatten(args.lengths) if args.lengths else None
    args.runs = flatten(args.runs) if args.runs else None
    if args.mode == "run" and (not args.arm or not args.json):
        ap.error("--mode run needs --arm and --json")
    if args.mode in ("label-check", "score") and not args.runs:
        ap.error(f"--mode {args.mode} needs --runs")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "plan":
        out = plan(args)
        write_json(args.json or args.plan, out)
        say(f"wrote {args.json or args.plan}")
    elif args.mode == "run":
        run(args)
    elif args.mode == "label-check":
        out = label_check(args)
        path = label_path(args)
        write_json(path, out)
        Path(args.md or str(Path(path).with_suffix(".md"))).write_text(label_md(out), encoding="utf-8")
        say(f"wrote {path}: {len(out['items'])} replies" + (f", agreement {out['agreement']['agree']}/"
                                                            f"{out['agreement']['n']}" if out["agreement"] else ""))
    else:
        out = score(args)
        path = args.json or "docs/log/a50.json"
        write_json(path, out)
        Path(args.md or str(Path(path).with_suffix(".md"))).write_text(score_md(out), encoding="utf-8")
        say(f"wrote {path}: bars {json.dumps({k: v.get('holds') for k, v in out['bars'].items() if isinstance(v, dict)})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
