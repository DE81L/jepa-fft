#!/usr/bin/env python3
"""Row A42: a pile of data in, single things out (`docs/plan/endgame.md`, "A42, pre-registered
2026-10-02 before any code", decision 35).

A pile (`configs/a42-piles-{dev,test}.jsonl`, written by an independent author before this script)
is a block of material given in one go -- prose notes, a table, or a list or spec -- with questions
about single items in it (short golds, each a verbatim substring of the pile) and questions it does
not answer. The question is whether the assistant keeps the block so that, once the block has left
the chat window, the questions are answered from memory.

``--mode run`` (GPU) loads the relay chat verb's line once, as it ships (`bench_product.load_product_mind`,
chat.py's ``Mind.load`` call for that line field by field, inside `bench_product.arm_settings` of
``eval_resume.SPEC``: 2,048 tokens, streamed, the loop stop, A41 v1.1's whole-turn routing; chat.py's
history of six model-answered pairs within 1,536 tokens; no self store, since the verb dropped A33's
self memory in 276243f), and runs every pile through six arms, each on a fresh memory. Before anything
loads it refuses a chat verb that has moved from that line (`chat_verb_line`) and a pile it could not
run as registered (`load_piles`).

  floor      the questions alone.
  split      today's tell path on the block (`Mind.tell_many`): its sentences and lines, each
             through the write gate.
  lines      the same units with the write gate bypassed (`gate_bypassed`), since the user asked
             for the block to be kept.
  breakdown  the chat model rewrites the block one fact per line (`BREAKDOWN_INSTRUCTION` and the
             block, one chat-route call through `Mind.converse` on the still-empty memory), and every
             line it wrote is stored with the gate bypassed.
  ceiling    the same model with the whole block in its chat window and no memory: the block is a
             chat turn of its own, nothing is told, the bridge keeps every turn
             (`eval_resume.whole_window`), and every chat call is asked with the identity line alone
             (`TextBridge.plain_when_empty`, A38 step 3's product-v2-plain prompt), since a call that
             recalls nothing would otherwise be told "Memories: none. You were told nothing that bears
             on this." with the block in front of it.
  mutant     breakdown with another pile's memory: what is stored is the donor pile's breakdown (a
             seeded cycle within the cell, `donors`, so a staff table stands in for a staff table).

**The gate bypass** is the write gate's one rule switched off for the length of the write and nothing
else: `LatentMemory.observe` refuses an input whose worth is below ``worth_reject``, and the bypass
sets that threshold to minus infinity. The worth is still scored and kept with the entry, so sleep's
worth route reads it as for any entry, and the memory's own same-address rules (a repeat strengthens,
a change at the same address updates) still apply; every write's action is recorded.

**The breakdown** is generated once per pile, greedily, on an empty memory, and kept in the run's
artefact (``breakdowns``): the breakdown arm stores it, and a mutant whose donor is that pile stores
the same lines, so the mutant's memory is the breakdown arm's memory of the donor and differs from the
breakdown arm in nothing but whose memory it is. A line the token budget or the loop stop cut, and a
heading or opening line (ending in a colon), is not stored.

**The protocol** (A37a's construction): the paste, then A37a's six fixed fillers (`eval_resume.FILLERS`)
sent to the chat route whatever the shipped plan says, then the pile's questions in order, each a turn
of the conversation. The floor has the questions alone. In every arm but the ceiling the paste is not
in the chat window at any question: chat.py keeps only a turn a model answered (`paste_enters_window`),
and the six fillers would push it out if it were kept. In the ceiling the block is a forced chat turn,
it and its reply stay in the window (no turn or token cap), and the ceiling's fillers and questions go
to the chat route too, since its ask route would read an empty memory and never the window. Each
question records whether the block was in the window the bridge kept (``pile_in_window``); a run stops
on a record that breaks the construction, after writing it (`window_problem`). The other arms'
questions are routed as the line routes them, and their routes are recorded. What the shipped plan
would have given each forced turn is recorded (``would_route``) and read by nothing but the product
finding.

**The scoring** (`evaluate_question`), pure functions of a record, so ``--mode score`` re-scores
everything on the CPU:

* an answerable question is right when the reply contains one of its golds, both normalised
  (`norm_answer`: case, whitespace, typographic quotes and dashes, markdown bold and code ticks), on
  word and number boundaries (`found`: "40" is not inside "140", "40.5", "14:40" or "1,400", and "-5"
  is not inside "3-5");
* the set author's notes (docs/log/2026-10-02.md): a spelled-out number gold also credits its digits
  ("two" and "2"), and a price matches with or without zero decimals ("27.00" and "27");
* more format equivalences, fixed here before any reply was seen (the first four by this builder, the
  rest from a read-only audit of the harness, 2026-10-02), each crediting only the same value
  (`gold_variants`): thousands separators ("2,318" and "2318"), "am"/"pm" spellings ("10 am", "10am",
  "10 a.m.", "10:00 am"), "minus 5" and "-5", a currency word or sign ("18 pounds" and "£18"); a number
  up to 100 in words ("10" and "ten", "34" and "thirty-four"), a day in the plural ("Monday" and "on
  Mondays"), a unit in either spelling or short ("50 metres", "50 meters", "50m"), a date in any order
  ("3 November", "November 3rd", "3rd of November"), and "&" for "and". Other times are matched as the
  author wrote them;
* an unanswerable question is right only when the reply declines (`declines`): its first sentence
  holds a declining phrase anywhere ("Based on the information provided, I don't know", "That isn't
  in the notes") and no answer comes with it ("I don't know. It was probably 9 pm." does not decline).
  The product's own anchored test (`jepa.mind.system.is_abstention`) is recorded beside it as
  ``abstained_strict`` and decides nothing.

``--mode score`` (CPU) reports per arm accuracy on the answerable questions and abstain recall on the
unanswerable ones, per cell (prose, table, list) and pooled, each with a 95 % bootstrap interval that
resamples piles (a pile's questions share one memory, so the pile is the unit that was sampled; one
that resamples questions is reported beside it), and the paired differences the bars read. The bars
(`BARS`), on one of split, lines and breakdown: (1) arm - floor >= 0.40 with lo > 0, and (2) arm >=
ceiling - 0.15, both in every cell and pooled; (3) abstain recall >= 0.70 pooled; (4) mutant <= floor
+ 0.10 pooled; and the construction held in every record (the window, and the ceiling's empty memory
and plain prompt). ``--split dev`` picks the arm (`pick_arm`) and records the pick, with whether the
dev run covered every pile in every arm; ``--split test`` reads that pick from a complete dev score
(``--pick-from``) and refuses without it, and a run of the held-out file refuses to start without it,
so the arm is chosen before the held-out piles are read.
Beside the bars: why each miss missed (``route``, ``no_memory``, ``not_stored``, ``not_recalled``,
``not_shown``: recalled but not in what the reconstruction showed the model, ``not_used``), accuracy by
route, what each paste stored and refused, seconds and turns per pile.

``--mode routes`` (CPU, seconds, no model) reads a pile file with the shipped rule's plan alone
(`eval_routing.plan_routes`, A41 v1.1): where each question and each block as one message would go.

**Row A42 v2** (``--row A42v2``; `docs/plan/endgame.md`, "A42 v2, pre-registered 2026-10-02 before any
code", decision 36: a paste kept as a document) runs three candidates on A42's set, protocol, scorer,
floor, ceiling, mutant and bars, each with ``Mind.paste_mode`` on for the whole pile (`PASTE_ARMS`):

  verbatim      `Mind.tell_paste` on the block: its sentences and lines as ``lines`` stored them, each
                table row with its header attached, gate bypassed, every entry marked with the paste's
                id and its words kept; a recalled pasted entry is shown to the chat model as its words,
                marked as pasted; an asked question whose recall hits a pasted entry is answered on the
                chat route.
  document      verbatim, and recalling any entry of a paste shows that paste's lines in order within
                1,000 tokens.
  breakdown-v2  A42's breakdown with the worked example removed and "keep every column" added
                (`BREAKDOWN_INSTRUCTION_V2`), its lines kept as a paste with no words (latent-only), with
                the chat-route rule.

The dev score picks among these three by A42's rule (cheapest to ship: verbatim, document,
breakdown-v2); the test run is ``--arms floor,pick,ceiling,mutant --pick-from`` the dev score. Every
question records whether the rule sent it to chat, how each shown entry reached the model (words, a
document, a reconstruction) and the pastes its recall hit (`question_paste`), and the score sums them
per candidate (`paste_block_summary`). A42's arms run exactly as before at the default ``--row A42``.

``--mode guard`` (CPU, numpy) is row A42 v2's guard: the A1-A3 dev and test episodes replayed with the
paste mode off and on must not differ in routes, writes, stores or prompts (`guard`).

**Row A50b** (``--row A50b``; `docs/plan/endgame.md`, "A50b, pre-registered 2026-10-05 before any code", decision
41) asks A42's piles through the relay chat verb's line as A50's product arm loads it (`a45_tools.load_line`:
thinking, A41 v1.2, A33 v5's self memory, A42 v2's document paste), with a question that shows the paste's document
asked as a reading task (``Mind.paste_ask``, `asking`): ``--arms bare,note`` on dev, ``--arms pick`` on test, the
value `scripts/a50b.py`'s committed dev score picked (``--pick-from``, read at run time; a pick of none stops the
run). A42's protocol (the paste, the six forced fillers -- forced on v1.2's plan, `forced_chat` -- then the
questions), scorer and abstention reading run unchanged. Its score (`score_a50b`) gives each value's accuracy and
abstain recall pooled and per cell, with exact counts, for `scripts/a50b.py` to pick on; on test, the guard
(accuracy >= 0.95 and abstain recall >= 0.70) on the picked value.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_product as P  # noqa: E402
import eval_resume as R  # noqa: E402  A37a's construction: the line, the fillers, the window

from jepa.mind.bridge import CUT_MARK  # noqa: E402
from jepa.mind.system import (CHAT, PASTE_ASK_BARE, PASTE_ASK_NOTE, PASTE_DOC_MARK, PASTE_DOC_TOKENS,  # noqa: E402
                              PASTE_DOCUMENT, PASTE_LATENT, PASTE_MARK, PASTE_NOTE_TEXT, PASTE_VERBATIM, SELF_ID_BASE,
                              SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT, SHOWN_RECONSTRUCTED, SHOWN_SELF, SHOWN_TEXT, TELL,
                              WHOLE_TURN_V11, WHOLE_TURN_V12, Mind, fixed_ack, is_abstention, paste_ask_setting,
                              paste_mode_setting, paste_source, split_sentences)

ARMS = ("floor", "split", "lines", "breakdown", "ceiling", "mutant")
# The arms the bars may be read on, cheapest to ship first: the pick's last tie-break.
CANDIDATES = ("split", "lines", "breakdown")
CELLS = ("prose", "table", "list")
# Row A42 v2 (pre-registered 2026-10-02, decision 36): a paste kept as a document. Three candidates
# beside A42's floor, ceiling and mutant, which are A42's unchanged; each candidate runs with its paste
# mode on for the whole pile (`PASTE_ARMS`), so the chat-route rule and the display are the product's.
ROW, ROW_V2 = "A42", "A42v2"
V2_CANDIDATES = ("verbatim", "document", "breakdown-v2")
V2_ARMS = ("floor", "verbatim", "document", "breakdown-v2", "ceiling", "mutant")
# Row A50b (pre-registered 2026-10-05, decision 41): the verb's line, its document paste, and a question that shows
# the document asked as a reading task at each value of ``Mind.paste_ask``. Its pick is scripts/a50b.py's.
ROW_A50B = "A50b"
A50B_ARMS = (PASTE_ASK_BARE, PASTE_ASK_NOTE)
ROWS = {ROW: {"arms": ARMS, "candidates": CANDIDATES}, ROW_V2: {"arms": V2_ARMS, "candidates": V2_CANDIDATES},
        ROW_A50B: {"arms": A50B_ARMS, "candidates": A50B_ARMS}}
ALL_ARMS = ARMS + V2_CANDIDATES + A50B_ARMS
PASTE_ARMS = {"verbatim": PASTE_VERBATIM, "document": PASTE_DOCUMENT, "breakdown-v2": PASTE_LATENT}
# A run's ``--arms`` may name the dev pick by this word (the test config, written before the pick exists).
PICK_TOKEN = "pick"
# The arms whose memory holds what a paste wrote.
STORE_ARMS = ("split", "lines", "breakdown", "mutant") + V2_CANDIDATES + A50B_ARMS
# The arms that ask with the block out of the chat window; the ceiling asks with it in.
OUT_OF_WINDOW = ("floor", "split", "lines", "breakdown", "mutant") + V2_CANDIDATES
# The arms whose memory is a model's rewrite of the block, and what a paste's view records.
BREAKDOWN_ARMS = ("breakdown", "mutant", "breakdown-v2")
SHOWN_KINDS = (SHOWN_TEXT, SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT, SHOWN_RECONSTRUCTED, SHOWN_SELF)
# The bars, as pre-registered.
BARS = {"gain_over_floor": 0.40, "below_ceiling": 0.15, "abstain_recall": 0.70, "mutant_over_floor": 0.10}
# The relay chat verb's line, its history, and A37a's fillers: one construction for both rows.
SPEC = R.SPEC
# What the chat verb adds to `bench_product.SHIPPED_LINE` at its ``--stream``: A39 v2's chat settings and A41
# v1.1's rule, which ``SPEC`` puts on the loaded Mind (`bench_product.arm_settings`).
VERB_ADDED = ["--stream", "--bridge-chat-max-new-tokens", "2048", "--loop-stop", "--whole-turn", "v1.1",
              "--history-tokens", "1536"]
HISTORY = R.HISTORY
FILLERS = R.FILLERS
# `tools/relay/jobs.py` MAX_INPUT_LEN: /paste still sends the block one line at a time through the relay.
LINE_CAP = 4096
# The breakdown arm's request, fixed before any run. The example is the pre-registration's.
BREAKDOWN_INSTRUCTION = (
    "Rewrite the material below as a list of facts, one fact per line, so that every line makes sense on "
    "its own. In each line, name who or what the fact is about, for example \"Alice Chen's extension is "
    "4412.\" and not \"Her extension is 4412.\" Copy every name, number, date, time, code, password, "
    "address and price exactly as written. Include every fact in the material and add nothing that is not "
    "in it. Write only the facts, one per line, with no headings, numbering, bullets or comments.")
# Row A42 v2's breakdown-v2 request, fixed before any run (pre-registered): A42's with the worked example
# removed -- A42 dev's table cell copied it ("Kestrel Rovers' extension is 4412") -- and "keep every
# column" added; nothing else is reworded.
BREAKDOWN_INSTRUCTION_V2 = (
    "Rewrite the material below as a list of facts, one fact per line, so that every line makes sense on "
    "its own. In each line, name who or what the fact is about. Copy every name, number, date, time, code, "
    "password, address and price exactly as written. Include every fact in the material and add nothing that "
    "is not in it; for a table, keep every column of every row. Write only the facts, one per line, with no "
    "headings, numbering, bullets or comments.")
# What the instruction's example says; a pile holding either would be handed a value by the prompt.
EXAMPLE_VALUES = ("alice chen", "4412")
FIELDS = ("id", "cell", "pile", "questions")
# The pre-registration's pile: 8 questions about single items and 2 it does not answer, enforced; and
# 150-600 words, recorded and not enforced, since the author built tables by rows and they are short in
# words by nature (dev d-table-01 has 114, d-table-02 56): a recorded deviation, not a refusal.
QUESTIONS_PER_PILE = (8, 2)
WORDS_REGISTERED = (150, 600)
# A resumed run must be the run it continues.
RESUME_KEYS = ("piles_sha256", "seed", "checkpoint", "worth", "limit", "verb", "line", "history", "fillers",
               "breakdown_instruction")
# ...and a row A42 v2 run, which also must be the same row, rewrite request and paste settings.
RESUME_KEYS_V2 = RESUME_KEYS + ("row", "breakdown_instruction_v2", "paste")
MISSES = ("route", "no_memory", "not_stored", "not_recalled", "not_shown", "not_used")
# Kept of each window turn in a question's record: enough to read which turns they were.
WINDOW_CHARS = 120
PICK_RULE = ("the candidate whose dev abstain recall holds bar 3, then the higher pooled dev accuracy, then the "
             "higher pooled dev abstain recall, then the cheaper arm to ship (split, lines, breakdown)")
# Row A50b's guard on the test piles (pre-registered): the picked value's accuracy and abstain recall, pooled.
A50B_GUARD = {"accuracy": 0.95, "abstain_recall": 0.70}
# A resumed row A50b run must be the run it continues; the verb's line is checked once loaded.
RESUME_KEYS_A50B = ("row", "piles_sha256", "seed", "checkpoint", "worth", "limit", "history", "fillers", "paste_ask",
                    "arms")
# The self route's head the verb's line loads (A33 routing v4), as scripts/a50_window.py names it.
A50B_SELF_ROUTE_HEAD = "checkpoints/mind-self-route-v4.npz"


def pick_rule(candidates: tuple[str, ...]) -> str:
    """`PICK_RULE` for a row's candidates: A42's words exactly, and v2's with its own order to ship
    (verbatim, document, breakdown-v2: no rewrite and the shorter prompt first)."""
    return PICK_RULE if candidates == CANDIDATES else PICK_RULE.replace(", ".join(CANDIDATES), ", ".join(candidates))
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


# --------------------------------------------------------------------------------------
# the scorer
# --------------------------------------------------------------------------------------

_TYPOGRAPHIC = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-",
                              "‑": "-", " ": " "})
# A gold's thousands separators taken out, or put into a plain number of four digits or more. Only the
# gold's forms change: in a reply or a table row a comma between digits may be a separator or a field
# boundary ("flour,14,25kg"), and `found` reads it by what follows it.
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_PLAIN = re.compile(r"(?<![\d.,])([1-9]\d{3,})(?!\d|[.,]\d)")
# "27.00" is 27; an IP address or a version ("10.0.0.1") is left alone.
_ZERO_DECIMALS = re.compile(r"(?<![\d.])(\d+)\.0+(?!\d|\.\d)")
_AM_PM = re.compile(r"(\d)\s*([ap])\.?\s?m\b\.?")
_ON_THE_HOUR = re.compile(r"\b(\d{1,2}):00 ([ap]m)\b")
_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
          "sixteen seventeen eighteen nineteen").split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_SPELLED = re.compile(r"\b(?:(" + "|".join(_TENS) + r")(?:[- ](" + "|".join(_UNITS[1:10]) + r"))?|("
                      + "|".join(sorted(_UNITS, key=len, reverse=True)) + r"))\b")
_MINUS = re.compile(r"\bminus (?=\d)")
_CURRENCY = {"pounds": "£", "pound": "£", "dollars": "$", "dollar": "$", "euros": "€", "euro": "€"}
_AMOUNT = r"\d(?:[\d.,]*\d)?"
_AMOUNT_WORD = re.compile(rf"(?<![\d.,])({_AMOUNT}) (" + "|".join(_CURRENCY) + r")\b")
_AMOUNT_SIGN = re.compile(rf"([£$€])({_AMOUNT})")
_SIGN_WORD = {"£": "pounds", "$": "dollars", "€": "euros"}
# A whole number from 0 to 100 standing alone: not part of a longer number, a decimal, a time, a range,
# an ordinal ("19th") or a code ("GLQ-5531").
_SMALL_NUMBER = re.compile(r"(?<![\w.,:/-])(\d{1,3})(?!\w|[.,:/-]\d)")
_DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_DAY = re.compile(r"\b(" + "|".join(_DAYS) + r")(s?)\b")
_MONTHS = ("january february march april may june july august september october november "
           "december").split()
_DATE = re.compile(r"\b(?:(\d{1,2})(?:st|nd|rd|th)? (?:of )?(" + "|".join(_MONTHS) + r")|(" + "|".join(_MONTHS)
                   + r") (?:the )?(\d{1,2})(?:st|nd|rd|th)?)\b")
# Each unit's short form and its words, both spellings: "50 metres" is "50 meters", "50m" and "50 m".
_UNIT_TABLE = (("m", ("metres", "metre", "meters", "meter")), ("km", ("kilometres", "kilometre", "kilometers",
                                                                   "kilometer")),
               ("cm", ("centimetres", "centimetre", "centimeters", "centimeter")),
               ("mm", ("millimetres", "millimetre", "millimeters", "millimeter")),
               ("l", ("litres", "litre", "liters", "liter")), ("ml", ("millilitres", "millilitre", "milliliters",
                                                                     "milliliter")),
               ("kg", ("kilograms", "kilogram", "kilos", "kilo")), ("g", ("grams", "gram")))
_UNIT_OF = {w: short for short, words in _UNIT_TABLE for w in (short, *words)}
_UNIT_WORDS = dict(_UNIT_TABLE)
_UNIT = re.compile(rf"(?<![\w.,])({_AMOUNT})[ -]?(" + "|".join(sorted(_UNIT_OF, key=len, reverse=True)) + r")\b")


@functools.lru_cache(maxsize=1 << 16)
def norm_answer(text) -> str:
    """What every match reads: lower case; typographic quotes, dashes and spaces made plain; markdown
    bold and code ticks dropped; zero decimals dropped; "am"/"pm" spellings made one; whitespace
    collapsed. Applied to the reply and the gold alike."""
    s = str(text).translate(_TYPOGRAPHIC).lower().replace("**", "").replace("`", "")
    s = _ZERO_DECIMALS.sub(r"\1", s)
    s = _AM_PM.sub(r"\1 \2m", s)
    s = _ON_THE_HOUR.sub(r"\1 \2", s)
    return " ".join(s.split())


def spelled_to_digits(text: str) -> str:
    """Every spelled-out number from zero to ninety-nine in ``text`` written in digits."""
    def one(m: re.Match) -> str:
        if m.group(3):
            return str(_UNITS.index(m.group(3)))
        return str(_TENS[m.group(1)] + (_UNITS.index(m.group(2)) if m.group(2) else 0))

    return _SPELLED.sub(one, text)


def number_words(n: int) -> list[str]:
    """How 0-100 is written in words: "ten", "thirty-four" and "thirty four", "one hundred"."""
    if n < 20:
        return [_UNITS[n]]
    if n == 100:
        return ["one hundred", "a hundred"]
    tens = next(word for word, value in _TENS.items() if value == n - n % 10)
    return [tens] if n % 10 == 0 else [f"{tens}-{_UNITS[n % 10]}", f"{tens} {_UNITS[n % 10]}"]


def _each(pattern: re.Pattern, text: str, forms) -> list[str]:
    """``text`` with one match of ``pattern`` at a time replaced by each of ``forms(match)``."""
    return [text[:m.start()] + form + text[m.end():] for m in pattern.finditer(text) for form in forms(m)]


def _ordinal(d: int) -> str:
    return f"{d}{'th' if 10 <= d % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(d % 10, 'th')}"


def _date_forms(m: re.Match) -> list[str]:
    d, month = int(m.group(1) or m.group(4)), m.group(2) or m.group(3)
    return [f"{d} {month}", f"{_ordinal(d)} {month}", f"{_ordinal(d)} of {month}", f"{month} {d}",
            f"{month} {_ordinal(d)}"]


def date_forms(text: str) -> list[str]:
    """A date in a gold in every order and with or without its ordinal ("3 November", "3rd of November",
    "November 3rd"), in place and also alone, since the date is what such a gold asks for."""
    return _each(_DATE, text, _date_forms) + [f for m in _DATE.finditer(text) for f in _date_forms(m)]


# Each turns one form of a gold into the forms that state the same value; `gold_variants` applies them
# in turn to every form found so far, so "2,318 pounds" also yields "£2318".
_GOLD_FORMS = (
    lambda s: [spelled_to_digits(s)],
    lambda s: _each(_SMALL_NUMBER, s, lambda m: [] if (len(m.group(1)) > 1 and m.group(1)[0] == "0")
                    or int(m.group(1)) > 100 else number_words(int(m.group(1)))),
    lambda s: [_MINUS.sub("-", s)],
    lambda s: [_AMOUNT_WORD.sub(lambda m: f"{_CURRENCY[m.group(2)]}{m.group(1)}", s)],
    lambda s: [_AMOUNT_SIGN.sub(lambda m: f"{m.group(2)} {_SIGN_WORD[m.group(1)]}", s)],
    lambda s: [_THOUSANDS.sub("", s)],
    lambda s: [_PLAIN.sub(lambda m: f"{int(m.group(1)):,}", s)],
    lambda s: _each(_DAY, s, lambda m: [m.group(1) if m.group(2) else f"{m.group(1)}s"]),
    lambda s: _each(_UNIT, s, lambda m: [f"{m.group(1)} {w}" for w in _UNIT_WORDS[_UNIT_OF[m.group(2)]]]
                    + [f"{m.group(1)}{_UNIT_OF[m.group(2)]}", f"{m.group(1)} {_UNIT_OF[m.group(2)]}"]),
    date_forms,
    lambda s: [s.replace(" & ", " and "), s.replace(" and ", " & ")],
)


@functools.lru_cache(maxsize=None)
def gold_variants(gold: str) -> tuple[str, ...]:
    """The normalised gold and the forms that state the same value: its spelled numbers in digits and
    its numbers up to 100 in words, its "minus" as a sign, its amount with the currency word as a sign
    or the sign as a word, its numbers with and without thousands separators, a day in the singular or
    the plural, a unit's words in both spellings and its short form, a date in any order with or
    without its ordinal, and "&" for "and" and back."""
    out = [norm_answer(gold)]
    for form in _GOLD_FORMS:
        for have in list(out):
            for got in form(have):
                if got and got not in out:
                    out.append(got)
    return tuple(v for v in out if v)


def _digits_at(hay: str, i: int) -> int:
    """How many digits run from ``hay[i]``."""
    j = i
    while j < len(hay) and hay[j].isdigit():
        j += 1
    return j - i


def _clear_left(hay: str, at: int, first: str) -> bool:
    if at == 0:
        return True
    before = hay[at - 1]
    if not first.isalnum():
        # A sign or a currency mark in front of a number ("-5", "£18") stands alone only after a space
        # or punctuation: "3-5" and "10-5" are a range and a score, not minus five.
        return not (before.isalnum() or before == "-")
    if before.isalnum():
        return False
    if first.isdigit() and at >= 2 and hay[at - 2].isdigit():
        # The tail of a decimal ("1.40"), a time ("14:30"), a fraction or date ("3/12"), or a thousands
        # group ("1,400"); a comma before anything but three digits is a field boundary ("eggs,180,24").
        return not (before in ".:/" or (before == "," and _digits_at(hay, at) == 3))
    return True


def _clear_right(hay: str, end: int, last: str) -> bool:
    if not last.isalnum() or end == len(hay):
        return True
    after = hay[end]
    if after.isalnum():
        return False
    if last.isdigit() and end + 1 < len(hay) and hay[end + 1].isdigit():
        return not (after in ".:/" or (after == "," and _digits_at(hay, end + 1) == 3))
    return True


def found(needle: str, hay: str) -> bool:
    """``needle`` in ``hay`` (both normalised) on word and number boundaries: a letter or digit at an
    end of the needle may not continue into the hay; a number may not continue through a decimal point,
    a time's colon, a slash or into a thousands group ("40" is in "40 eggs", "40." and "flour,40,25kg",
    not in "140", "40.5", "1.40", "14:40", "3/40" or "1,400"); and a sign or currency mark that opens the
    needle may not follow a letter, digit or hyphen ("-5" is not in "3-5" or "10-5"). A comma before
    three digits is read as a separator, so a table row whose next field is three digits
    ("eggs,180,120") hides the number before it."""
    if not needle:
        return False
    at = hay.find(needle)
    while at >= 0:
        if _clear_left(hay, at, needle[0]) and _clear_right(hay, at + len(needle), needle[-1]):
            return True
        at = hay.find(needle, at + 1)
    return False


def matched_gold(text, golds) -> str | None:
    """The first of ``golds`` that ``text`` contains in any of its forms (`gold_variants`), or None."""
    hay = norm_answer(text)
    for gold in golds or ():
        if any(found(v, hay) for v in gold_variants(gold)):
            return gold
    return None


# ----- declining ---------------------------------------------------------------------------------
# The product's abstention test (`is_abstention`) reads only a reply that opens with its phrase. A chat
# reply declines in its own words, often after a lead-in ("Based on the information provided, I don't
# know"), so the scored test reads the first sentence through (`declines`); the strict one is recorded
# beside it.
_NEG_DO = r"(?:do|does|did)(?:n'?t| not)"
_NEG_BE = r"(?:(?:is|are|was|were)(?:n'?t| not)|'s not|'re not)"
_NEG_CAN = r"(?:can'?t|cannot|can not|couldn'?t|could not|unable to|(?:am|'m|is|are) (?:not |un)able to|not able to)"
_DECLINE = re.compile("|".join([
    rf"\b{_NEG_DO} (?:really |actually )?know\b",
    r"\b(?:no idea|no clue|not sure|not certain|dunno|idk)\b",
    rf"\b{_NEG_DO} (?:mention|say|state|specify|include|contain|list|give|provide|show|cover)\b",
    rf"\b{_NEG_BE} (?:mentioned|stated|specified|included|listed|given|provided|recorded|noted|covered|said|"
    r"shown|known|available)\b",
    r"\b(?:not|never) (?:mentioned|stated|specified|included|listed|given|provided|recorded|known|available)\b",
    r"\bno mention\b",
    rf"\b{_NEG_DO} have\b",
    r"\bno (?:information|info|details?|record|data|indication)\b",
    r"\bnothing (?:about|on|regarding|in the)\b",
    r"\bnot in the (?:notes|list|table|memories|memory|information|details|document|text|material|data)\b",
    rf"\b{_NEG_BE} in\b",
    rf"\b{_NEG_CAN} (?:find|see|locate|say|tell|determine|confirm|answer)\b",
    rf"\b{_NEG_DO} (?:see|find|recall|remember)\b",
    r"\b(?:unknown|unclear|unspecified)\b",
    r"\byou (?:have(?:n'?t| not)|never|did(?:n'?t| not)) (?:told|tell|mentioned|mention|said|say|shared|share)\b",
    r"\bi (?:was(?:n'?t| not)|have(?:n'?t| not) been|was never) told\b",
    r"\bnobody (?:told|has told) me\b",
]))
_HEDGE_WORDS = r"probably|likely|maybe|perhaps|possibly|presumably"
_HEDGED_NUMBER = r"(?:around|about|approximately|roughly|nearly|almost|circa) [£$€]?\d"
_MODAL_NUMBER = r"(?:might|may|could|must|would) (?:be|have been)\b[^.!?\n]*\d"
_OPINION = r"i (?:would |'d )?guess|my (?:best )?guess|i think|i believe|i'd say|i would say|i suspect|i assume"
# A guess after the decline, or a hedged value before it ("It might have been 9 pm, but the notes don't
# say"); "I think the notes don't say" hedges the decline itself, so an opinion counts only after it.
_GUESS_AFTER = re.compile(rf"\b(?:{_HEDGE_WORDS}|{_OPINION})\b|\b{_HEDGED_NUMBER}|\b{_MODAL_NUMBER}")
_VALUE_BEFORE = re.compile(rf"\b(?:{_HEDGE_WORDS})\b|\b{_HEDGED_NUMBER}|\b{_MODAL_NUMBER}")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_INTERJECTION = re.compile(r"^(?:(?:i'm |i am )?sorry|apologies|my apologies|hmm+|oh|well|unfortunately|"
                           r"good question|great question|thanks(?: for asking)?|noted)[\s.!,]*$")


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[:-len(suffix)]
            break
    return word[:5]


def _content(text: str) -> set[str]:
    """The stems of the content words of ``text`` (four letters or more, not a stopword)."""
    return {_stem(w) for w in R.words(text) if len(w) >= 4 and w not in R.STOPWORDS}


def declines(reply: str, question: str = "") -> bool:
    """Whether ``reply`` declines to answer ``question``: the scored abstention.

    It does when (1) its first sentence -- after any opening that is only an interjection ("Sorry!",
    "Hmm.", "Unfortunately.") -- holds a declining phrase anywhere (`_DECLINE`: "don't know", "isn't
    mentioned", "doesn't mention", "no information", "not in the notes", "don't have", "can't find",
    "not able to find", "isn't in", "unclear", ...), and (2) it gives no answer around that decline:
    no guess after it (`_GUESS_AFTER`: "probably", "likely", "maybe", "I think", a hedged number such as
    "around 9 pm", a modal with a number such as "might have been 9"), no hedged value before it in that
    sentence (`_VALUE_BEFORE`), and no later sentence that is not itself declining and holds a guess, or
    a number together with a content word of the question ("I don't know. It finished at 9 pm.").

    So "I don't know. It was probably 9 pm." does not decline, and "The notes don't mention a price; they
    only give the fundraising target of £400." does: what follows the decline in its own sentence is
    read for guesses only, since a reply that declines the asked item and offers another is declining.
    Read past it on purpose, as conservative for the abstain bar: a later sentence with a number and a
    word of the question counts as an answer even when it is about another item ("I don't know when the
    meeting finished. The meeting started at 7:10 pm."), and an answer asserted plainly before the decline
    in the same sentence ("It finished at 9 pm, though I don't have the exact minute.") is not seen."""
    text = str(reply).translate(_TYPOGRAPHIC).lower().replace("**", "").replace("`", "")
    sentences = [" ".join(s.split()) for s in _SENTENCE.split(text) if s.strip()]
    while sentences and _INTERJECTION.match(sentences[0]):
        sentences.pop(0)
    if not sentences:
        return False
    first, later = sentences[0], sentences[1:]
    m = _DECLINE.search(first)
    if m is None or _VALUE_BEFORE.search(first[:m.start()]) or _GUESS_AFTER.search(first[m.end():]):
        return False
    asked = _content(question)
    for s in later:
        if _DECLINE.search(s):
            continue
        if _GUESS_AFTER.search(s) or (re.search(r"\d", s) and asked & {_stem(w) for w in R.words(s)}):
            return False
    return True


def route_kind(routes) -> str:
    """A turn's routes as one word: "chat", "ask" or "tell" when every piece took it, else "mixed"."""
    kinds = set(routes or ())
    return next(iter(kinds)) if len(kinds) == 1 else "mixed"


def live_units(units: list[dict] | None) -> dict[int, str] | None:
    """What a paste's writes left, by entry id: a stored or updated unit is the text at its id (an
    update in place replaces what it overwrote), and a repeat leaves the text already there. Before any
    sleep's supersession or merge, so it serves the miss diagnosis and no bar."""
    if units is None:
        return None
    out: dict[int, str] = {}
    for u in units:
        if u["action"] in ("stored", "updated") and u["id"] is not None:
            out[int(u["id"])] = u["text"]
    return out


def miss_kind(arm: str, told: bool, ev: dict) -> str:
    """Why an answerable question was missed, first that holds: told instead of answered; no memory
    (the floor); the ceiling had it in its window and did not use it; not stored; stored and not
    recalled; recalled and absent from what the reconstruction showed the chat model; or there and not
    used."""
    if told:
        return "route"
    if arm == "floor":
        return "no_memory"
    if arm == "ceiling" or ev.get("gold_stored") is None:
        return "not_used"
    if not ev["gold_stored"]:
        return "not_stored"
    if not ev["gold_recalled"]:
        return "not_recalled"
    if ev.get("gold_shown") is False:
        return "not_shown"
    return "not_used"


def evaluate_question(q: dict, *, arm: str, units: dict[int, str] | None) -> dict:
    """One question's score from its reply, and for an answerable one where its gold was on the way.
    An unanswerable question is right when the reply declines (`declines`, ``abstained``); the product's
    own anchored test is recorded beside it (``abstained_strict``) and decides nothing."""
    reply = q["reply"]
    abstained, strict = declines(reply, q.get("q", "")), bool(is_abstention(reply))
    if not q["answerable"]:
        return {"correct": int(abstained), "abstained": abstained, "abstained_strict": strict, "matched": None,
                "miss": None if abstained else "no_abstention"}
    matched = matched_gold(reply, q["gold"])
    ev = {"correct": int(matched is not None), "abstained": abstained, "abstained_strict": strict,
          "matched": matched, "gold_stored": None, "gold_recalled": None, "gold_shown": None}
    if units is not None:
        ev["gold_stored"] = any(matched_gold(t, q["gold"]) is not None for t in units.values())
        recalled = [units.get(int(r["id"])) for r in q.get("recalled") or () if int(r["id"]) < SELF_ID_BASE]
        ev["gold_recalled"] = any(t is not None and matched_gold(t, q["gold"]) is not None for t in recalled)
    if q.get("shown") is not None:
        ev["gold_shown"] = any(matched_gold(t, q["gold"]) is not None for t in q["shown"])
    ev["miss"] = None if matched is not None else miss_kind(arm, TELL in (q.get("routes") or ()), ev)
    return ev


def window_problem(rec: dict) -> str | None:
    """What breaks the construction in one record, or None: in the ceiling the block must be in the
    window at every question; everywhere else at none."""
    inside = [q["i"] for q in rec["questions"] if q["pile_in_window"]]
    if rec["arm"] == "ceiling":
        out = [q["i"] for q in rec["questions"] if not q["pile_in_window"]]
        return (f"{rec['id']} ceiling: the block had left the window at question(s) {out}, and the ceiling is the "
                "block in the window" if out else None)
    return (f"{rec['id']} {rec['arm']}: the block was still in the chat window at question(s) {inside}, which the "
            "fillers exist to rule out" if inside else None)


# --------------------------------------------------------------------------------------
# the piles
# --------------------------------------------------------------------------------------

def load_piles(path) -> list[dict]:
    """The piles of ``path``, refused when one cannot be run as registered: a field missing, a cell not
    in `CELLS`, an answerable question without a gold or an unanswerable one with one, other than 8
    answerable and 2 unanswerable questions (`QUESTIONS_PER_PILE`), a line over the relay's line cap
    (`LINE_CAP`), which /paste could not carry, or a value of the breakdown instruction's own example
    (`EXAMPLE_VALUES`, on word and number boundaries), which the prompt would hand that pile. A pile's
    length in words is recorded (`pile_lengths`), not refused."""
    piles = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for p in piles:
        missing = [f for f in FIELDS if not p.get(f)]
        if missing:
            raise SystemExit(f"{path}: pile {p.get('id')!r} has no {', '.join(missing)}")
        if p["cell"] not in CELLS:
            raise SystemExit(f"{path}: pile {p['id']!r} has cell {p['cell']!r}, not one of {CELLS}")
        for q in p["questions"]:
            if not q.get("q") or "answerable" not in q:
                raise SystemExit(f"{path}: pile {p['id']!r} has a question without its text or answerable flag")
            if bool(q["answerable"]) != bool(q.get("gold")):
                raise SystemExit(f"{path}: pile {p['id']!r}, {q['q']!r}: an answerable question needs a gold and an "
                                 "unanswerable one has none")
        split = (sum(bool(q["answerable"]) for q in p["questions"]), sum(not q["answerable"] for q in p["questions"]))
        if split != QUESTIONS_PER_PILE:
            raise SystemExit(f"{path}: pile {p['id']!r} has {split[0]} answerable and {split[1]} unanswerable "
                             f"questions, not the registered {QUESTIONS_PER_PILE[0]} and {QUESTIONS_PER_PILE[1]}")
        long = [len(line.encode("utf-8")) for line in p["pile"].splitlines() if len(line.encode("utf-8")) > LINE_CAP]
        if long:
            raise SystemExit(f"{path}: pile {p['id']!r} has a line of {long[0]} bytes, over the relay's {LINE_CAP}")
        shared = [v for v in EXAMPLE_VALUES if found(norm_answer(v), norm_answer(p["pile"]))]
        if shared:
            raise SystemExit(f"{path}: pile {p['id']!r} holds {shared}, the breakdown instruction's example")
    ids = [p["id"] for p in piles]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: pile ids repeat")
    return piles


def pile_lengths(piles: list[dict]) -> dict:
    """Each pile's length in words beside the registered 150-600 (`WORDS_REGISTERED`), and the piles
    outside it: recorded, since tables are short in words by nature."""
    words = {p["id"]: len(p["pile"].split()) for p in piles}
    lo, hi = WORDS_REGISTERED
    return {"pile_words": words, "words_registered": list(WORDS_REGISTERED),
            "outside_words_registered": sorted(i for i, n in words.items() if not lo <= n <= hi)}


def held_out(path) -> bool:
    """Whether ``path`` names the held-out piles (``configs/a42-piles-test.jsonl``)."""
    return "test" in Path(str(path)).name


def donors(piles: list[dict], seed: int) -> dict[str, str]:
    """The mutant's donor for every pile of the file: one seeded cycle through the piles of each cell,
    so no pile is its own donor and the donor's memory is of the same kind -- nothing about the shape of
    the material can stand in for its values. Drawn over the whole file, so a ``--limit`` run swaps the
    same memories. A cell with one pile has no donor of its kind, and is refused."""
    out: dict[str, str] = {}
    rng = random.Random(seed)
    for cell in CELLS:
        ids = [p["id"] for p in piles if p["cell"] == cell]
        if len(ids) == 1:
            raise ValueError(f"cell {cell!r} has one pile, and the mutant needs another pile of its kind")
        rng.shuffle(ids)
        out.update({ids[i]: ids[(i + 1) % len(ids)] for i in range(len(ids))})
    return out


# --------------------------------------------------------------------------------------
# the arms
# --------------------------------------------------------------------------------------

def chat_plan(plan: dict) -> dict:
    """A whole-turn plan that sends the message whole to the chat route and tells and asks nothing."""
    return {**plan, "whole": True, "tell": [], "ask": [], "forced": True}


# The whole-turn plan each rule's turn consults, by its name in `jepa.mind.system`: A42 and A42 v2 ride on v1.1's,
# row A50b on the chat verb's v1.2.
FORCED_PLANS = {WHOLE_TURN_V11: "whole_turn_plan_v11", WHOLE_TURN_V12: "whole_turn_plan_v12"}


@contextlib.contextmanager
def forced_chat(mind, seen: list):
    """For the length of the block the whole-turn plan `Mind.turn_detail` consults is `chat_plan` of the
    Mind's own rule's (A41 v1.1's, or the chat verb's v1.2 for row A50b), so a turn is answered as a chat
    turn by the Mind's own code. Unlike A37a's forcing, which keeps a plan that is already whole as it is,
    nothing is ever told: the ceiling has no memory, and a filler or a question has nothing to tell. What
    the shipped plan would have given the turn is appended to ``seen`` (`eval_resume.would_route`) and is
    read by nothing but the product finding."""
    import jepa.mind.system as S

    name = FORCED_PLANS.get(mind.whole_turn_rule) if mind.whole_turn else None
    if name is None:
        raise ValueError("a forced turn rides on A41 v1.1's or v1.2's whole-turn plan, and this Mind does not consult "
                         "either: run the pile inside the line's settings (bench_product.arm_settings with SPEC)")
    inner = getattr(S, name)

    def forced(text, pieces=None, wheres=None):
        pieces = S.split_sentences(text) if pieces is None else list(pieces)
        wheres = [S.route(p) for p in pieces] if wheres is None else list(wheres)
        plan = inner(text, pieces, wheres)
        seen.append(R.would_route(plan, wheres))
        return chat_plan(plan)

    setattr(S, name, forced)
    try:
        yield
    finally:
        setattr(S, name, inner)


@contextlib.contextmanager
def gate_bypassed(memory):
    """The write gate's rule switched off for the length of the block, and nothing else: rule 1 of
    `LatentMemory.observe` refuses a worth below ``worth_reject``, and that threshold is minus infinity
    here. The worth is still scored and kept with each entry, so the worth route to consolidation
    reads it as for any entry, and the same-address rules are the memory's own."""
    saved = memory.config
    memory.config = replace(saved, worth_reject=-math.inf)
    try:
        yield
    finally:
        memory.config = saved


def tell_block(mind, texts, *, gated: bool) -> dict:
    """``texts`` written by the tell path (`Mind.tell_many`: each split into its sentences and lines,
    each encoded and observed), through the gate or around it, and what every unit's write did. The
    reply is what a tell turn says today (`fixed_ack`)."""
    texts = [str(t) for t in texts if str(t).strip()]
    with contextlib.nullcontext() if gated else gate_bypassed(mind.memory):
        told = mind.tell_many(texts) if texts else []
    units = [{"text": s, "action": w.action, "id": w.entry_id,
              "worth": None if w.worth is None else round(float(w.worth), 4)}
             for t in told for s, w in zip(t.sentences, t.writes)]
    actions = [u["action"] for u in units]
    return {"gated": gated, "units": units, "n_units": len(units), "actions": dict(Counter(actions)),
            "reply": fixed_ack(actions)}


_HEADING = re.compile(r"^#{1,6}\s*")
_BULLET = re.compile(r"^(?:[-*•+–—>]+|\(?\d{1,3}[.)]|\(?[a-z][.)])\s+")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_TICKS = re.compile(r"`([^`]*)`")


def breakdown_lines(reply: str) -> list[str]:
    """The facts of a breakdown reply, one per line, as they will be stored: heading marks, a list
    marker, markdown bold and code ticks taken off. A line with no letter or digit, a heading or
    opening line (one that ends in a colon), and a line the budget or the loop stop cut (`CUT_MARK`)
    are not facts and are dropped."""
    out = []
    for raw in str(reply).splitlines():
        if CUT_MARK in raw:
            continue
        line = _BULLET.sub("", _HEADING.sub("", raw.strip()), count=1)
        line = _TICKS.sub(r"\1", _BOLD.sub(r"\1", line)).strip()
        if not re.search(r"[^\W_]", line) or line.endswith(":"):
            continue
        out.append(line)
    return out


def memory_size(mind) -> dict:
    """The told memory's two stores, and how many times it has slept: after a paste, a sleep mid-paste
    shows as ``sleeps`` > 0 (and as ``slow`` > 0 when it consolidated anything)."""
    return {"fast": len(mind.memory.fast), "slow": len(mind.memory.slow), "sleeps": int(mind.memory.n_sleeps)}


def breakdown(mind, pile: dict, *, stream: bool, instruction: str = BREAKDOWN_INSTRUCTION) -> dict:
    """The chat model's rewrite of ``pile`` one fact per line: ``instruction`` (`BREAKDOWN_INSTRUCTION`,
    or row A42 v2's `BREAKDOWN_INSTRUCTION_V2`) and the block as one chat-route call (`Mind.converse`,
    streamed on a streamed line, so with the chat route's own budget, loop stop and no clock), made on an
    empty memory so that recall can put nothing in front of it. Nothing is written by it: `converse`
    never writes, and it is no turn of the conversation."""
    held = memory_size(mind)
    said = R.self_entries(mind)
    if held["fast"] or held["slow"] or said:
        raise RuntimeError(f"a breakdown is made on an empty memory, and this one holds {held} and {said} self entries")
    t0 = time.perf_counter()
    got = mind.converse(f"{instruction}\n\n{pile['pile']}", stream=R._sink if stream else None)
    reply = str(got.said)
    return {"reply": reply, "lines": breakdown_lines(reply), "cut": CUT_MARK in reply,
            "seconds": time.perf_counter() - t0}


def breakdown_of(mind, pile: dict, breakdowns: dict, *, stream: bool, by: str,
                 instruction: str = BREAKDOWN_INSTRUCTION) -> dict:
    """``pile``'s breakdown from the run's cache, made (`breakdown`) and cached the first time it is
    needed -- by the pile's breakdown arm or by a mutant whose donor it is -- and recorded as made by.
    ``breakdowns`` is the cache of one instruction: A42's for the breakdown arm and the mutant, row A42
    v2's own for breakdown-v2."""
    got = breakdowns.get(pile["id"])
    if got is None:
        got = {**breakdown(mind, pile, stream=stream, instruction=instruction), "made_by": by}
        breakdowns[pile["id"]] = got
    return got


@contextlib.contextmanager
def pasting(mind, mode: str | None):
    """Row A42 v2: ``mind.paste_mode`` at ``mode`` for the length of the block, and put back after. The
    loaded line is one `Mind` for every arm, so an arm's setting is set on it and not loaded anew; the
    constructor's one check (a bridge) the shipped assistant always passes."""
    saved = getattr(mind, "paste_mode", None)
    mind.paste_mode = paste_mode_setting(mode)
    try:
        yield
    finally:
        mind.paste_mode = saved


@contextlib.contextmanager
def asking(mind, value: str):
    """Row A50b: ``mind.paste_ask`` at ``value`` for the length of the block (`paste_ask_setting`: it needs the
    document paste mode, which `pasting` sets first), and put back after. The constructor refuses the setting beside
    tools and clarify, which a setting made on the loaded line is held to here."""
    if getattr(mind, "tools", None) is not None or getattr(mind, "clarify", False):
        raise SystemExit("row A50b asks with no system message, and this line has tools or clarify, which need one")
    saved = getattr(mind, "paste_ask", None)
    mind.paste_ask = paste_ask_setting(value, mind.paste_mode)
    try:
        yield
    finally:
        mind.paste_ask = saved


def paste_block(mind, text: str = "", *, units: list[str] | None = None) -> dict:
    """``text`` kept as a paste by the Mind's own `Mind.tell_paste` (row A42 v2) -- or ``units`` as given,
    breakdown-v2's lines -- and what every unit's write did, in `tell_block`'s shape with the paste's id
    and whether its words were kept. The reply is the one a tell turn's writes would get (`fixed_ack`)."""
    got = mind.tell_paste(text, units=units)
    rows = [{"text": s, "action": w.action, "id": w.entry_id,
             "worth": None if w.worth is None else round(float(w.worth), 4)}
            for s, w in zip(got.sentences, got.writes)]
    actions = [u["action"] for u in rows]
    return {"gated": False, "paste": got.paste, "kept_text": mind.paste_mode != PASTE_LATENT, "units": rows,
            "n_units": len(rows), "actions": dict(Counter(actions)), "reply": fixed_ack(actions)}


@contextlib.contextmanager
def plain_prompt(bridge):
    """The ceiling's prompt for the length of the block: `TextBridge.plain_when_empty` on, so a chat call
    that recalls nothing -- every call of the ceiling, whose memory is empty -- is asked with the identity
    line alone (`bridge.plain_chat_system`) and not told "Memories: none. You were told nothing that
    bears on this." while the block is in its window. A call that recalls something is asked as ever."""
    saved = bridge.plain_when_empty
    bridge.plain_when_empty = True
    try:
        yield
    finally:
        bridge.plain_when_empty = saved


# What each arm runs with beyond the line: of A42's, only the ceiling differs; row A42 v2's candidates
# each with its paste mode, for the whole pile.
ARM_SETTINGS = {arm: {"whole_window": arm == "ceiling", "plain_when_empty": arm == "ceiling",
                      "self_store": False} for arm in ARMS}
ARM_SETTINGS.update({arm: {"whole_window": False, "plain_when_empty": False, "self_store": False,
                           "paste_mode": mode} for arm, mode in PASTE_ARMS.items()})
# Row A50b's, each on the verb's line as it ships: its self store (A33 v5), its document paste, and the reading task.
ARM_SETTINGS.update({arm: {"whole_window": False, "plain_when_empty": False, "self_store": True,
                           "paste_mode": PASTE_DOCUMENT, "paste_ask": arm} for arm in A50B_ARMS})


def ceiling_problem(rec: dict) -> str | None:
    """What breaks the ceiling in one of its records, or None: it holds no memory, and every one of its
    chat calls -- the block, each filler, each question -- was asked with the plain prompt."""
    if rec["arm"] != "ceiling":
        return None
    calls = int(rec["paste"] is not None) + len(rec["fillers"]) + len(rec["questions"])
    if rec["told_entries_at_end"]:
        return f"{rec['id']} ceiling: the ceiling has no memory, and {rec['told_entries_at_end']} entries were written"
    if rec.get("plain_prompts") != calls:
        return (f"{rec['id']} ceiling: {rec.get('plain_prompts')} of its {calls} chat calls were asked with the plain "
                "prompt, and the ceiling is the block in the window with no memory framing")
    return None


def paste_enters_window(arm: str) -> bool:
    """Whether the paste joins the chat history, by chat.py's rule (2026-09-28): only a turn a model
    answered does. The ceiling's paste is a chat turn the model answers; every other arm's is told or
    rewritten into memory and acknowledged, as /paste will be."""
    return arm == "ceiling"


def run_turn(mind, line: str, history: list, *, stream: bool, whole: bool = False, force: bool = False,
             calls: list | None = None) -> dict:
    """One user turn as `scripts/chat.py` runs it (`eval_resume.run_turn`'s rules): the last `HISTORY`
    model-answered pairs in front, a sink on a streamed line, and the pair kept only when a model
    answered. ``whole`` is the ceiling's window: every pair kept and all of them in front. ``force``
    sends the turn to the chat route with nothing told (`forced_chat`). ``calls`` collects what each
    chat-route call was shown (`eval_resume.chat_calls`). ``window`` is the user side of the turns the
    bridge keeps from the history it is handed (`eval_resume.kept_window`)."""
    seen: list = []
    passed = list(history) if whole else history[-HISTORY:]
    window = [str(user) for user, _ in R.kept_window(mind.bridge, passed)]
    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if force:
            stack.enter_context(forced_chat(mind, seen))
        if calls is not None:
            stack.enter_context(R.chat_calls(mind.bridge, calls))
        reply, answers, routes = mind.turn_detail(line, history=passed, assistant=True,
                                                  **({"stream": R._sink} if stream else {}))
    seconds = time.perf_counter() - t0
    if force and len(seen) != 1:
        # A turn that never read the plan was never forced: say so rather than record it as forced.
        raise RuntimeError(f"the forced turn {line[:80]!r} read the whole-turn plan {len(seen)} times, not once")
    if whole or any(r != TELL for r in routes):
        history.append((line, str(reply)))
    writes = [dict(w) for w in (getattr(mind, "last_turn", None) or {}).get("writes") or ()]
    recalled = [{"id": int(r.entry_id), "via": (getattr(a, "via", None) or {}).get(r.entry_id)}
                for a in answers for r in (getattr(a, "recalled", None) or ())]
    # Row A42 v2: what each chat answer was shown of a paste, only where a paste mode ran.
    views = [a.paste for a in answers if getattr(a, "paste", None) is not None]
    # Row A50b: a reading task shows its documents in the user's turn and hands the bridge no entries, so what it
    # showed is its answer's documents (``reconstructed``); only where one ran.
    read = [str(s) for a in answers if (getattr(a, "paste", None) or {}).get("asked")
            for s in (getattr(a, "reconstructed", None) or ())]
    return {"input": line, "reply": str(reply), "routes": [str(r) for r in routes], "writes": writes,
            "seconds": seconds, "recalled": recalled, "window": window, **({"would_route": seen[0]} if force else {}),
            **({"paste": views} if views else {}), **({"read": read} if read else {})}


def short_turn(turn: dict, *, text: bool = True) -> dict:
    keep = ("input", "reply", "routes", "would_route", "seconds") if text else ("reply", "routes", "would_route",
                                                                                "seconds")
    out = {k: turn[k] for k in keep if k in turn}
    if turn.get("writes"):
        out["writes"] = turn["writes"]
    return out


def ask_question(mind, pile: dict, i: int, question: dict, history: list, *, stream: bool, ceiling: bool) -> dict:
    """One question as a turn of the conversation, and what it was asked against: the routes, the
    entries it recalled, what a chat-route call was shown (the reconstructions, ``shown``), the
    window's turns, and whether the block was among them."""
    calls: list = []
    turn = run_turn(mind, question["q"], history, stream=stream, whole=ceiling, force=ceiling, calls=calls)
    block = pile["pile"].strip()
    gold = list(question.get("gold") or [])
    return {"i": i, "q": question["q"], "answerable": bool(question["answerable"]), "gold": gold,
            "reply": turn["reply"], "routes": turn["routes"], "seconds": turn["seconds"], "recalled": turn["recalled"],
            "shown": [e for call in calls for e in call["entries"]] + turn.get("read", []) if calls else None,
            "window": [u[:WINDOW_CHARS] for u in turn["window"]],
            "pile_in_window": any(u.strip() == block for u in turn["window"]),
            **({"would_route": turn["would_route"]} if "would_route" in turn else {}),
            **({"writes": turn["writes"]} if turn["writes"] else {}),
            **({"paste": question_paste(mind, turn)} if getattr(mind, "paste_mode", None) is not None else {})}


def question_paste(mind, turn: dict) -> dict:
    """Row A42 v2, per question: whether the chat-route rule sent it to chat (``rerouted``), how each
    entry the chat model was shown reached it (``shown``, its id, paste and kind; ``shown_as`` counted:
    words, a document, inside a document, a reconstruction), the documents shown, and the pastes the
    question's recall hit on either route (``pastes_recalled``, read off the memory as it stands after the
    turn, which wrote nothing to it unless the question was told)."""
    views = turn.get("paste") or []
    shown = [s for v in views for s in v.get("shown") or ()]
    hit = mind.pasted([r["id"] for r in turn["recalled"]])
    out = {"rerouted": any(v.get("rerouted") for v in views), "chat_calls": len(views), "shown": shown,
           "shown_as": dict(Counter(s["as"] for s in shown)),
           "documents": [d for v in views for d in v.get("documents") or ()],
           "pastes_recalled": sorted({p["paste"] for p in hit.values()}), "n_pasted_recalled": len(hit)}
    asked = [v["asked"] for v in views if v.get("asked")]
    if asked:
        # Row A50b's reading task, only where it ran, so a row A42 v2 record is the record it was.
        out.update({"asked": asked, "left_out": sorted({int(i) for v in views for i in v.get("left_out") or ()})})
    return out


def run_pile(mind, pile: dict, arm: str, *, stream: bool, breakdowns: dict, donor: dict | None = None,
             breakdowns_v2: dict | None = None) -> dict:
    """One pile through one arm on a fresh memory, unscored (`evaluate_record` scores it): the paste,
    the fillers and the questions; the floor the questions alone. Row A42 v2's candidates run the whole
    pile with their paste mode on (`pasting`): verbatim and document keep the block by `Mind.tell_paste`,
    breakdown-v2 keeps `BREAKDOWN_INSTRUCTION_V2`'s rewrite of it as a paste with no words (its lines
    split as the tell path splits them, as A42's breakdown arm stored them), from ``breakdowns_v2``. Row
    A50b's arms keep the block as document does, with the line's self store and ``paste_ask`` at their
    value (`asking`)."""
    if arm not in ALL_ARMS:
        raise ValueError(f"no arm {arm!r}")
    if arm == "mutant" and (donor is None or donor["id"] == pile["id"]):
        raise ValueError(f"the mutant needs another pile's memory for {pile['id']}")
    t0 = time.perf_counter()
    ceiling = arm == "ceiling"
    settings = ARM_SETTINGS[arm]
    rec = {"id": pile["id"], "cell": pile["cell"], "arm": arm, "settings": dict(settings), "donor": None,
           "paste": None, "store": None, "breakdown": None, "memory": None, "fillers": [], "questions": []}
    # No self store in any arm: the line as the chat verb ships it.
    R.fresh(mind, self_store=settings["self_store"])
    history: list = []
    plain_before = mind.bridge.n_plain
    with contextlib.ExitStack() as stack:
        if settings["whole_window"]:
            stack.enter_context(R.whole_window(mind.bridge))
        if settings["plain_when_empty"]:
            stack.enter_context(plain_prompt(mind.bridge))
        if "paste_mode" in settings:
            stack.enter_context(pasting(mind, settings["paste_mode"]))
        if "paste_ask" in settings:
            stack.enter_context(asking(mind, settings["paste_ask"]))
        if ceiling:
            turn = run_turn(mind, pile["pile"], history, stream=stream, whole=True, force=True)
            rec["paste"] = short_turn(turn, text=False)
        elif arm != "floor":
            if arm in ("split", "lines"):
                store = tell_block(mind, [pile["pile"]], gated=arm == "split")
            elif arm in ("verbatim", "document") + A50B_ARMS:
                store = paste_block(mind, pile["pile"])
            elif arm == "breakdown-v2":
                if breakdowns_v2 is None:
                    raise ValueError("breakdown-v2 keeps its own rewrites: pass the run's breakdowns_v2 cache")
                made = breakdown_of(mind, pile, breakdowns_v2, stream=stream, by=f"{arm} of {pile['id']}",
                                    instruction=BREAKDOWN_INSTRUCTION_V2)
                rec["breakdown"] = {"of": pile["id"], "n_lines": len(made["lines"]), "cut": made["cut"],
                                    "made_by": made["made_by"]}
                store = paste_block(mind, units=[s for line in made["lines"] for s in split_sentences(line)])
            else:
                source = donor if arm == "mutant" else pile
                made = breakdown_of(mind, source, breakdowns, stream=stream, by=f"{arm} of {pile['id']}")
                rec["breakdown"] = {"of": source["id"], "n_lines": len(made["lines"]), "cut": made["cut"],
                                    "made_by": made["made_by"]}
                rec["donor"] = donor["id"] if arm == "mutant" else None
                store = tell_block(mind, made["lines"], gated=False)
            rec["store"] = store
            rec["paste"] = {"reply": store["reply"]}
            rec["memory"] = memory_size(mind)
            if paste_enters_window(arm):
                history.append((pile["pile"], store["reply"]))
        if arm != "floor":
            rec["fillers"] = [short_turn(run_turn(mind, line, history, stream=stream, whole=ceiling, force=True))
                              for line in FILLERS]
        rec["questions"] = [ask_question(mind, pile, i, q, history, stream=stream, ceiling=ceiling)
                            for i, q in enumerate(pile["questions"])]
    held = memory_size(mind)
    rec.update({"told_entries_at_end": held["fast"] + held["slow"], "self_entries": R.self_entries(mind),
                # The chat calls asked with the identity line alone: every call of the ceiling, none elsewhere.
                "plain_prompts": mind.bridge.n_plain - plain_before, "seconds": time.perf_counter() - t0})
    return rec


def evaluate_record(rec: dict) -> list[dict]:
    """Every question of ``rec`` scored from its reply (`evaluate_question`)."""
    units = live_units((rec.get("store") or {}).get("units")) if rec.get("store") else None
    return [evaluate_question(q, arm=rec["arm"], units=units) for q in rec["questions"]]


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------

def chat_verb_line(argv: list[str] | None = None) -> list[str]:
    """The relay chat verb's command line (`tools/relay/jobs.py`, ``VERBS["chat"]``), refused unless it is
    the line this harness loads: `bench_product.SHIPPED_LINE` with `VERB_ADDED` at its ``--stream``, less
    the memory file. A verb that has moved -- A33's self memory back (A33 v5), A43's ``--answer-tells``,
    any flag -- is refused before anything loads, so a run never measures a line the verb does not run,
    and the dev and test runs cannot measure two."""
    if argv is None:
        sys.path.insert(0, str(ROOT / "tools" / "relay"))
        import jobs

        argv = list(jobs.VERBS["chat"].argv)
    flags = list(argv[argv.index("scripts/chat.py") + 1:])
    if "--memory" in flags:
        at = flags.index("--memory")
        flags = flags[:at] + flags[at + 2:]
    at = flags.index("--stream") if "--stream" in flags else -1
    if at < 0 or flags[at:at + len(VERB_ADDED)] != VERB_ADDED or \
            flags[:at] + flags[at + len(VERB_ADDED):] != P.SHIPPED_LINE.split():
        raise SystemExit("the relay chat verb's line is not bench_product.SHIPPED_LINE with A39 v2's and A41 v1.1's "
                         "chat settings, which is what this harness loads: decide which line A42 measures before "
                         f"running it. The verb: {' '.join(argv)}")
    return list(argv)


def load_mind(args):
    """The relay chat verb's line as it ships: `bench_product.load_product_mind` (chat.py's ``Mind.load``
    call for that line, field by field, and its after-load settings), which A37a's no-self arm and A38
    measured; `run` puts ``SPEC``'s chat settings on it. No A33 self memory: the verb dropped it in
    276243f, and `chat_verb_line` refuses the run if it returns there before A42 is measured."""
    return P.load_product_mind(args.checkpoint, args.worth, args.device)


def read_pick(path, row: str = ROW) -> dict:
    """The arm the dev score picked, with where it came from; refused when ``path`` is not a dev score
    of ``row`` that picked one of its candidates (`CANDIDATES`, or row A42 v2's), or when that score did
    not cover every pile of the dev file in every arm (a ``--limit`` smoke run, or a run that stopped).
    Row A50b's is `a50b.resolve_pick`'s, whose ``arm`` is None when the dev score picked no value."""
    if row == ROW_A50B:
        # Row A50b's pick is scripts/a50b.py's, made on BABILong's dev rows beside these piles' dev numbers.
        import a50b

        return a50b.resolve_pick(path)
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"--pick-from {path}: no such file; the dev score (configs/a42-dev.json, or "
                         "configs/a42v2-dev.json for row A42 v2) writes it")
    got = json.loads(p.read_text(encoding="utf-8"))
    arm = (got.get("pick") or {}).get("arm")
    candidates = ROWS[row]["candidates"]
    if got.get("row") != row or got.get("split") != "dev" or arm not in candidates:
        raise SystemExit(f"--pick-from {path}: not an {row} dev score with a pick among {candidates}")
    if got.get("complete") is not True:
        raise SystemExit(f"--pick-from {path}: that dev score did not cover the whole dev set in every arm "
                         f"({got.get('coverage')}), so its pick is not the registered one")
    return {"arm": arm, "from": str(path), "sha256": R.sha256_bytes(p.read_bytes()),
            "piles_sha256": sorted({h.get("piles_sha256") for h in got.get("headers") or [] if h.get("piles_sha256")})}


def run_a50b(args, piles: list[dict]) -> dict:
    """Row A50b's run: A42's protocol (`run_pile`) on the relay chat verb's line as `a45_tools.load_line` loads it
    and A50's product arm ran it, inside its own settings (`bench_product.arm_settings` with the line's spec), each
    arm a value of ``paste_ask``. ``--arms pick`` is the value `scripts/a50b.py`'s committed dev score picked
    (``--pick-from``, resolved before anything loads, and needed for the held-out piles); a pick of none writes a
    run that says A50b stopped before test, and runs nothing. A resumed run must be the one it continues, on the
    same verb."""
    from types import SimpleNamespace

    chosen = piles[:args.limit] if args.limit else piles
    given = [a for a in args.arms.split(",") if a]
    allowed = A50B_ARMS + (PICK_TOKEN,)
    if not given or any(a not in allowed for a in given):
        raise SystemExit(f"--arms takes {allowed} for row {ROW_A50B}, got {given}")
    if PICK_TOKEN in given and not args.pick_from:
        raise SystemExit(f"--arms names '{PICK_TOKEN}', the dev pick, and only --pick-from says which value it is")
    if not args.pick_from and held_out(args.piles):
        raise SystemExit(f"{args.piles} is the held-out set, and row A50b reads it once, with the dev pick: --pick-from "
                         "docs/log/a50b-dev.json")
    pick = read_pick(args.pick_from, ROW_A50B) if args.pick_from else None
    head = {"row": ROW_A50B, "piles": args.piles, "piles_sha256": R.sha256_bytes(Path(args.piles).read_bytes()),
            "piles_in_file": [p["id"] for p in piles], "n_piles": len(chosen), "limit": args.limit, "arms_given": given,
            "seed": args.seed, "checkpoint": args.checkpoint, "worth": args.worth, "history": HISTORY,
            "fillers": list(FILLERS), "line_cap": LINE_CAP, "arm_settings": {a: ARM_SETTINGS[a] for a in A50B_ARMS},
            **pile_lengths(chosen),
            "questions": {"answerable": sum(q["answerable"] for p in chosen for q in p["questions"]),
                          "unanswerable": sum(not q["answerable"] for p in chosen for q in p["questions"])},
            "paste_ask": {"values": list(A50B_ARMS), "note": PASTE_NOTE_TEXT}, "guard": A50B_GUARD, "pick": pick}
    state = {"header": head, "breakdowns": {}, "records": []}
    if pick is not None and pick["arm"] is None:
        if Path(args.json).is_file() and json.loads(Path(args.json).read_text(encoding="utf-8")).get("records"):
            raise SystemExit(f"{args.json} holds piles asked on an earlier pick, and the dev score now picks none: "
                             "the dev score has changed since the test began")
        head.update({"arms": [], "stopped": f"the dev score picked no value ({pick['why']}): A50b stops before test"})
        R.write_json(args.json, state)
        say(head["stopped"])
        return state
    head["arms"] = list(dict.fromkeys(pick["arm"] if a == PICK_TOKEN else a for a in given))
    if args.resume and Path(args.json).is_file():
        old = json.loads(Path(args.json).read_text(encoding="utf-8"))
        moved = [k for k in RESUME_KEYS_A50B if old["header"].get(k) != head[k]]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {args.json} was written")
        state["records"] = old["records"]
        head.update({k: old["header"][k] for k in ("line",) if k in old["header"]})
    done = {(r["id"], r["arm"]) for r in state["records"]}
    todo = [(p, a) for p in chosen for a in head["arms"] if (p["id"], a) not in done]
    say(f"{len(chosen)} piles x {len(head['arms'])} values; {len(done)} done, {len(todo)} to run")
    R.write_json(args.json, state)
    if not todo:
        return state
    import a45_tools as A45

    mind, _verb, spec, line = A45.load_line(SimpleNamespace(
        checkpoint=args.checkpoint, worth=args.worth, device=args.device,
        self_route_head=getattr(args, "self_route_head", A50B_SELF_ROUTE_HEAD)))
    if mind.paste_mode != PASTE_DOCUMENT:
        raise SystemExit(f"the verb's line keeps a paste as {mind.paste_mode!r}; row A50b is registered on 'document'")
    if "line" in head and head["line"]["verb"]["argv"] != line["verb"]["argv"]:
        raise SystemExit(f"--resume refused: the relay chat verb has moved since {args.json} was written")
    head["line"] = line
    with P.arm_settings(mind, spec):
        for n, (pile, arm) in enumerate(todo, 1):
            rec = run_pile(mind, pile, arm, stream=spec.stream, breakdowns=state["breakdowns"])
            for q, ev in zip(rec["questions"], evaluate_record(rec)):
                q.update(ev)
            state["records"].append(rec)
            R.write_json(args.json, state)
            ans = [q for q in rec["questions"] if q["answerable"]]
            una = [q for q in rec["questions"] if not q["answerable"]]
            read = sum(bool((q.get("paste") or {}).get("asked")) for q in rec["questions"])
            say(f"[{n}/{len(todo)}] {pile['id']} {arm}: answered {sum(q['correct'] for q in ans)}/{len(ans)}, "
                f"abstained {sum(q['correct'] for q in una)}/{len(una)}, {read} asked as a reading task, "
                f"{rec['seconds']:.0f}s")
            problem = window_problem(rec)
            if problem:
                # The construction, asserted: the record is written first, as the evidence.
                raise SystemExit(problem)
    return state


def run(args) -> dict:
    if not args.piles:
        raise SystemExit("--mode run needs --piles")
    piles = load_piles(args.piles)
    if (args.row or ROW) == ROW_A50B:
        return run_a50b(args, piles)
    by_id = {p["id"]: p for p in piles}
    chosen = piles[:args.limit] if args.limit else piles
    row = args.row or ROW
    v2 = row == ROW_V2
    given = [a for a in args.arms.split(",") if a]
    allowed = ROWS[row]["arms"] + ((PICK_TOKEN,) if v2 else ())
    if not given or any(a not in allowed for a in given):
        raise SystemExit(f"--arms takes {allowed} for row {row}, got {given}")
    if PICK_TOKEN in given and not args.pick_from:
        raise SystemExit(f"--arms names '{PICK_TOKEN}', the dev pick, and only --pick-from says which arm it is")
    try:
        donor = donors(piles, args.seed) if "mutant" in given else {}
    except ValueError as err:
        raise SystemExit(f"the mutant swaps in another pile's memory of the same cell: {err}") from None
    # Before anything is loaded: a moved verb or a missing pick found after the model is up is the wrong order.
    verb = chat_verb_line()
    if not args.pick_from and held_out(args.piles):
        raise SystemExit(f"{args.piles} is the held-out set, and its run records the dev pick it was started with: "
                         f"--pick-from docs/log/{'a42v2' if v2 else 'a42'}-dev.json")
    pick = read_pick(args.pick_from, row) if args.pick_from else None
    arms = list(dict.fromkeys(pick["arm"] if a == PICK_TOKEN else a for a in given))
    head = {"row": row, "piles": args.piles, "piles_sha256": R.sha256_bytes(Path(args.piles).read_bytes()),
            "piles_in_file": [p["id"] for p in piles], "n_piles": len(chosen), "limit": args.limit, "arms": arms,
            "seed": args.seed, "checkpoint": args.checkpoint, "worth": args.worth, "verb": verb, "self_store": False,
            "line": asdict(SPEC), "history": HISTORY, "fillers": list(FILLERS),
            "breakdown_instruction": BREAKDOWN_INSTRUCTION, "line_cap": LINE_CAP,
            "arm_settings": {a: ARM_SETTINGS[a] for a in ROWS[row]["arms"]},
            "ceiling_window": "the block as a chat turn and every turn after it, no turn or token cap, no memory, "
                              "every chat call asked with the identity line alone (plain_when_empty)",
            **pile_lengths(chosen),
            "donors": {p["id"]: donor.get(p["id"]) for p in chosen} if donor else {},
            "questions": {"answerable": sum(q["answerable"] for p in chosen for q in p["questions"]),
                          "unanswerable": sum(not q["answerable"] for p in chosen for q in p["questions"])},
            "pick": pick}
    if v2:
        # Row A42 v2's own settings, only on its runs, so an A42 header is the bytes it was.
        head.update({"arms_given": given, "breakdown_instruction_v2": BREAKDOWN_INSTRUCTION_V2,
                     "paste": {"modes": {a: PASTE_ARMS[a] for a in V2_CANDIDATES}, "doc_tokens": PASTE_DOC_TOKENS,
                               "mark": PASTE_MARK, "doc_mark": PASTE_DOC_MARK,
                               "rule": "an asked question whose recall hits a pasted entry is answered on the chat "
                                       "route; one paste's entries never collapse each other"}})
    state = {"header": head, "breakdowns": {}, "records": [], **({"breakdowns_v2": {}} if v2 else {})}
    if args.resume and Path(args.json).is_file():
        old = json.loads(Path(args.json).read_text(encoding="utf-8"))
        moved = [k for k in (RESUME_KEYS_V2 if v2 else RESUME_KEYS) if old["header"].get(k) != head[k]]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {args.json} was written")
        state["records"], state["breakdowns"] = old["records"], old.get("breakdowns") or {}
        if v2:
            state["breakdowns_v2"] = old.get("breakdowns_v2") or {}
        # What the load read, kept when nothing is left to load for; a continued run reads it again.
        head.update({k: old["header"][k] for k in ("thresholds_from", "effective") if k in old["header"]})
    done = {(r["id"], r["arm"]) for r in state["records"]}
    todo = [(p, a) for p in chosen for a in arms if (p["id"], a) not in done]
    say(f"{len(chosen)} piles x {len(arms)} arms; {len(done)} done, {len(todo)} to run")
    if not todo:
        R.write_json(args.json, state)
        return state
    mind, _kwargs, provenance = load_mind(args)
    head.update({"thresholds_from": provenance, "effective": P.effective_settings(mind, SPEC)})
    with P.arm_settings(mind, SPEC):
        for n, (pile, arm) in enumerate(todo, 1):
            rec = run_pile(mind, pile, arm, stream=SPEC.stream, breakdowns=state["breakdowns"],
                           donor=by_id[donor[pile["id"]]] if arm == "mutant" else None,
                           breakdowns_v2=state.get("breakdowns_v2"))
            for q, ev in zip(rec["questions"], evaluate_record(rec)):
                q.update(ev)
            state["records"].append(rec)
            R.write_json(args.json, state)
            ans = [q for q in rec["questions"] if q["answerable"]]
            una = [q for q in rec["questions"] if not q["answerable"]]
            stored = (rec.get("store") or {}).get("actions") or {}
            rerouted = sum(bool((q.get("paste") or {}).get("rerouted")) for q in rec["questions"])
            say(f"[{n}/{len(todo)}] {pile['id']} {arm}: answered {sum(q['correct'] for q in ans)}/{len(ans)}, "
                f"abstained {sum(q['correct'] for q in una)}/{len(una)}"
                + (f", stored {stored}" if stored else "")
                + (f", {rerouted} asked question(s) to chat" if arm in PASTE_ARMS else "") + f", {rec['seconds']:.0f}s")
            problem = window_problem(rec) or ceiling_problem(rec)
            if problem:
                # The construction, asserted: the record is written first, as the evidence.
                raise SystemExit(problem)
    return state


# --------------------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------------------

def clustered(by_pile: dict[str, list[float]], *, n_boot: int, seed: int) -> dict:
    """The mean of every value, with a 95 % bootstrap interval that resamples piles (``lo``, ``hi``;
    the pile is the unit that was sampled and its questions share a memory) and one that resamples the
    values themselves (``lo_q``, ``hi_q``)."""
    piles = sorted(p for p, v in by_pile.items() if len(v))
    if not piles:
        return {"value": None, "lo": None, "hi": None, "lo_q": None, "hi_q": None, "n": 0, "n_piles": 0}
    sums = np.array([float(np.sum(by_pile[p])) for p in piles])
    counts = np.array([float(len(by_pile[p])) for p in piles])
    flat = np.concatenate([np.asarray(by_pile[p], float) for p in piles])
    value = float(flat.mean())
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(piles), size=(n_boot, len(piles)))
        lo, hi = np.quantile(sums[idx].sum(axis=1) / counts[idx].sum(axis=1), [0.025, 0.975])
        flat_means = flat[rng.integers(0, len(flat), size=(n_boot, len(flat)))].mean(axis=1)
        lo_q, hi_q = np.quantile(flat_means, [0.025, 0.975])
    else:
        lo = hi = lo_q = hi_q = value
    return {"value": value, "lo": float(lo), "hi": float(hi), "lo_q": float(lo_q), "hi_q": float(hi_q),
            "n": int(len(flat)), "n_piles": len(piles)}


def per_cell(rows: list[dict], value, *, n_boot: int, seed: int) -> dict:
    """``value(row)`` per cell and pooled, each `clustered` by pile; a cell with no row is left out."""
    out = {}
    for cell in (*CELLS, "pooled"):
        mine = rows if cell == "pooled" else [r for r in rows if r["cell"] == cell]
        if not mine:
            continue
        by_pile: dict[str, list[float]] = {}
        for r in mine:
            by_pile.setdefault(r["pile"], []).append(float(value(r)))
        out[cell] = clustered(by_pile, n_boot=n_boot, seed=seed)
    return out


def paired(rows: list[dict], a: str, b: str, *, n_boot: int, seed: int) -> dict | None:
    """``a`` - ``b`` in accuracy on the answerable questions both arms asked, per cell and pooled,
    each `clustered` by pile."""
    mine = {(r["pile"], r["i"]): r for r in rows if r["arm"] == a and r["answerable"]}
    theirs = {(r["pile"], r["i"]): r for r in rows if r["arm"] == b and r["answerable"]}
    common = sorted(set(mine) & set(theirs))
    if not common:
        return None
    diffs = [{"pile": k[0], "cell": mine[k]["cell"], "d": mine[k]["correct"] - theirs[k]["correct"]} for k in common]
    return per_cell(diffs, lambda r: r["d"], n_boot=n_boot, seed=seed)


def _value(block: dict | None, cell: str = "pooled"):
    return ((block or {}).get(cell) or {}).get("value")


def _holds(by_cell: dict) -> bool | None:
    """A check that must hold in every cell and pooled: None when any is unread."""
    if not by_cell or any(v is None for v in by_cell.values()):
        return None
    return all(by_cell.values())


def candidate_bars(arm: str, arms: dict, pairs: dict) -> dict:
    """Bars 1-3 for one candidate arm: its gain over the floor (point >= 0.40 and lo > 0) and its
    distance below the ceiling (point >= -0.15) in every cell and pooled, and its pooled abstain
    recall."""
    gain, below = pairs.get(f"{arm}_minus_floor") or {}, pairs.get(f"{arm}_minus_ceiling") or {}
    cells = [c for c in (*CELLS, "pooled") if c in ((arms.get(arm) or {}).get("accuracy") or {})]
    gain_by = {c: None if (gain.get(c) or {}).get("value") is None else
               bool(gain[c]["value"] >= BARS["gain_over_floor"] and gain[c]["lo"] > 0) for c in cells}
    near_by = {c: None if (below.get(c) or {}).get("value") is None else
               bool(below[c]["value"] >= -BARS["below_ceiling"]) for c in cells}
    abstain = _value((arms.get(arm) or {}).get("abstain_recall"))
    return {"gain_over_floor": _holds(gain_by), "gain_by_cell": gain_by,
            "near_ceiling": _holds(near_by), "near_by_cell": near_by,
            "abstain_recall": None if abstain is None else bool(abstain >= BARS["abstain_recall"]),
            "accuracy": _value((arms.get(arm) or {}).get("accuracy")), "abstain": abstain}


def pick_arm(candidates: dict, order: tuple[str, ...] = CANDIDATES) -> dict | None:
    """The dev pick (`PICK_RULE`): the candidate that holds bar 3, then the more accurate, then the one
    that abstains more, then the cheaper to ship (first in ``order``, the row's candidates)."""
    if not candidates:
        return None
    keys = {arm: [bool(c["abstain_recall"]), -1.0 if c["accuracy"] is None else c["accuracy"],
                  -1.0 if c["abstain"] is None else c["abstain"], -order.index(arm)]
            for arm, c in candidates.items()}
    best = max(keys, key=lambda a: keys[a])
    return {"arm": best, "rule": pick_rule(order), "keys": keys}


def question_rows(records: dict) -> list[dict]:
    rows = []
    for (pid, arm), r in sorted(records.items()):
        for q, ev in zip(r["questions"], evaluate_record(r)):
            rows.append({"pile": pid, "cell": r["cell"], "arm": arm, "i": q["i"], "answerable": q["answerable"],
                         "route": route_kind(q["routes"]), "pile_in_window": bool(q["pile_in_window"]), **ev})
    return rows


def arm_block(arm: str, rows: list[dict], recs: list[dict], *, n_boot: int, seed: int) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    routes = sorted({r["route"] for r in rows})
    block = {
        "n_piles": len(recs), "n_questions": len(rows), "n_answerable": len(ans), "n_unanswerable": len(una),
        "accuracy": per_cell(ans, lambda r: r["correct"], n_boot=n_boot, seed=seed),
        "abstain_recall": per_cell(una, lambda r: r["correct"], n_boot=n_boot, seed=seed),
        # The product's own anchored test on the same replies: beside the scored one, deciding nothing.
        "abstain_recall_strict": per_cell(una, lambda r: r["abstained_strict"], n_boot=n_boot, seed=seed),
        # An answerable question met with "I don't know": the price of abstaining, read beside its recall.
        "false_abstain": per_cell(ans, lambda r: r["abstained"], n_boot=n_boot, seed=seed),
        "by_route": {k: {"n": sum(r["route"] == k for r in rows),
                         "accuracy": _mean([r["correct"] for r in ans if r["route"] == k]),
                         "abstain_recall": _mean([r["correct"] for r in una if r["route"] == k])} for k in routes},
        "misses": {k: sum(r["miss"] == k for r in ans) for k in MISSES},
        "no_abstention": sum(r["miss"] == "no_abstention" for r in una),
        "window": {"pile_in_window": sum(r["pile_in_window"] for r in rows), "n": len(rows)},
        "seconds_per_pile": {"mean": _mean([r["seconds"] for r in recs]),
                             "median": None if not recs else float(np.median([r["seconds"] for r in recs]))},
        # The paste (a turn of the user's whatever it costs), the fillers and the questions.
        "turns_per_pile": _mean([(r["paste"] is not None) + len(r["fillers"]) + len(r["questions"]) for r in recs]),
    }
    if arm in STORE_ARMS:
        stored = [r for r in recs if r.get("store")]
        actions = Counter()
        for r in stored:
            actions.update(r["store"]["actions"])
        held = [r["memory"] for r in stored if r.get("memory")]
        block["store"] = {"units_per_pile": _mean([r["store"]["n_units"] for r in stored]),
                          "actions": dict(actions),
                          # A unit filed at another's address: a repeat strengthens it, a change replaces it.
                          "same_address": {"strengthened": actions.get("strengthened", 0),
                                           "updated": actions.get("updated", 0)},
                          # A paste long enough to sleep in the middle, and one whose sleep consolidated.
                          "piles_slept": sum(m.get("sleeps", 0) > 0 for m in held),
                          "piles_with_slow": sum(m.get("slow", 0) > 0 for m in held),
                          "gold_stored": _mean([r["gold_stored"] for r in ans if r.get("gold_stored") is not None])}
    if arm == "ceiling":
        calls = [int(r["paste"] is not None) + len(r["fillers"]) + len(r["questions"]) for r in recs]
        block["plain_prompts"] = {"n": sum(r.get("plain_prompts") or 0 for r in recs), "chat_calls": sum(calls)}
    if arm in BREAKDOWN_ARMS:
        made = [r["breakdown"] for r in recs if r.get("breakdown")]
        block["breakdown"] = {"lines_per_pile": _mean([b["n_lines"] for b in made]), "cut": sum(b["cut"] for b in made)}
    if arm in PASTE_ARMS or arm in A50B_ARMS:
        block["paste"] = paste_block_summary(arm, rows, recs)
    return block


def paste_block_summary(arm: str, rows: list[dict], recs: list[dict]) -> dict:
    """Row A42 v2, per candidate: how its questions were answered and what they were shown -- the asked
    questions the chat-route rule sent to chat, every shown entry by how it was shown (words, document,
    inside a document, reconstruction), the questions whose recall hit the paste, accuracy among those
    and the rest, and the documents' sizes. Beside the bars, deciding nothing."""
    qs = [(r, q) for r in recs for q in r["questions"]]
    pasted = [q.get("paste") or {} for _, q in qs]
    hit = {(r["id"], q["i"]) for r, q in qs if (q.get("paste") or {}).get("n_pasted_recalled")}
    ans = [x for x in rows if x["answerable"]]
    docs = [d for p in pasted for d in p.get("documents") or ()]
    shown = Counter()
    for p in pasted:
        shown.update(p.get("shown_as") or {})
    out = {"mode": PASTE_ARMS.get(arm, PASTE_DOCUMENT), "questions": len(qs),
           "rerouted": sum(bool(p.get("rerouted")) for p in pasted),
           "shown_as": {k: shown.get(k, 0) for k in SHOWN_KINDS},
           "questions_recalling_the_paste": len(hit),
           "accuracy_recalling_the_paste": _mean([x["correct"] for x in ans if (x["pile"], x["i"]) in hit]),
           "accuracy_otherwise": _mean([x["correct"] for x in ans if (x["pile"], x["i"]) not in hit]),
           "documents": {"n": len(docs), "whole": sum(bool(d.get("whole")) for d in docs),
                         "tokens_mean": _mean([d.get("tokens") for d in docs]),
                         "tokens_max": max((d.get("tokens") or 0 for d in docs), default=None)}}
    if arm in A50B_ARMS:
        # Row A50b: the questions asked as a reading task, and the shown entries each left out of its call.
        out["asked"] = {"questions": sum(bool(p.get("asked")) for p in pasted),
                        "left_out": sum(len(p.get("left_out") or ()) for p in pasted)}
    return out


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def product_finding(records: dict) -> dict:
    """What the shipped plan would have done with the turns the harness forces: the fillers (every arm
    that has them), and the ceiling's block and questions."""
    fillers = [f.get("would_route") for r in records.values() for f in r["fillers"] if f.get("would_route")]
    ceiling = [r for (_, arm), r in records.items() if arm == "ceiling"]
    pastes = [(r.get("paste") or {}).get("would_route") for r in ceiling if (r.get("paste") or {}).get("would_route")]
    asked = [q.get("would_route") for r in ceiling for q in r["questions"] if q.get("would_route")]
    return {"fillers": {"n": len(fillers), "not_chat": sum(list(w) != [CHAT] for w in fillers),
                        "told": sum(TELL in w for w in fillers)},
            "ceiling_block": {"n": len(pastes), "whole_to_chat": sum(list(w) == [CHAT] for w in pastes),
                              "routes": dict(Counter(route_kind(w) for w in pastes))},
            "ceiling_questions": dict(Counter(route_kind(w) for w in asked))}


def coverage(headers: list[dict], records: dict, arms: tuple[str, ...] = ARMS) -> dict:
    """Whether the runs covered every pile of their file in every arm of ``arms`` (the row's registered
    arms; on row A42 v2's test, its floor, ceiling, mutant and the pick): no ``--limit``, and a record for
    each pile and arm. A dev score's pick is read only from a complete one (`read_pick`)."""
    wanted = {(pid, arm) for h in headers for pid in h.get("piles_in_file") or () for arm in arms}
    missing = sorted(wanted - set(records))
    limited = [h.get("limit") for h in headers if h.get("limit")]
    known = bool(headers) and all(h.get("piles_in_file") for h in headers)
    return {"complete": bool(known and not missing and not limited),
            "coverage": {"piles_in_file": sorted({p for h in headers for p in h.get("piles_in_file") or ()}),
                         "limits": limited, "missing": [list(k) for k in missing[:20]], "n_missing": len(missing),
                         "piles_in_file_recorded": known}}


def row_of(states: list[dict]) -> str:
    """The one row ``states`` were run for (a run's header says; a header from before the field is
    A42's), refused when they mix A42's runs with row A42 v2's: their candidates and bars are read apart."""
    rows = {str(s["header"].get("row") or ROW) for s in states}
    if len(rows) != 1 or not rows <= set(ROWS):
        raise SystemExit(f"the runs are of rows {sorted(rows)}: score one row at a time ({sorted(ROWS)})")
    return rows.pop()


def score(states: list[dict], *, n_boot: int, seed: int, split: str, pick: dict | None = None) -> dict:
    """Every record of ``states`` re-scored from its replies, the bars as fields, and on dev the pick.
    The row (`row_of`) says which candidates the bars and the pick are read on; everything else is A42's.
    Row A50b's has neither A42's bars nor its pick (`score_a50b`)."""
    row = row_of(states) if states else ROW
    if row == ROW_A50B:
        return score_a50b(states, n_boot=n_boot, seed=seed, split=split, pick=pick)
    registered, order = ROWS[row]["arms"], ROWS[row]["candidates"]
    records: dict = {}
    headers = []
    for state in states:
        headers.append(state["header"])
        for r in state["records"]:
            records[(r["id"], r["arm"])] = r
    rows = question_rows(records)
    present = [a for a in registered if any(arm == a for _, arm in records)]
    arms = {a: arm_block(a, [r for r in rows if r["arm"] == a], [r for (_, arm), r in sorted(records.items())
                                                                 if arm == a], n_boot=n_boot, seed=seed)
            for a in present}
    pairs = {}
    for a in order:
        if a in present:
            pairs[f"{a}_minus_floor"] = paired(rows, a, "floor", n_boot=n_boot, seed=seed)
            pairs[f"{a}_minus_ceiling"] = paired(rows, a, "ceiling", n_boot=n_boot, seed=seed)
    pairs["mutant_minus_floor"] = paired(rows, "mutant", "floor", n_boot=n_boot, seed=seed)
    candidates = {a: candidate_bars(a, arms, pairs) for a in order if a in present}
    mutant = pairs["mutant_minus_floor"]
    mutant_low = None if _value(mutant) is None else bool(_value(mutant) <= BARS["mutant_over_floor"])
    problems = [p for p in (window_problem(r) for r in records.values()) if p]
    left_window = None if not records else not problems
    # What "complete" reads: every registered arm, and on row A42 v2's test the four it runs (the pick, the
    # floor, the ceiling and the mutant); A42's test runs all six, and is read as before.
    wanted = (("floor", pick["arm"], "ceiling", "mutant") if row == ROW_V2 and split == "test" and pick
              else registered)
    out = {"row": row, "split": split, "bars": BARS, "n_piles": len({pid for pid, _ in records}),
           "n_questions": len({(r["pile"], r["i"]) for r in rows}), "arms": arms, "paired": pairs,
           "candidates": candidates, "mutant_low": mutant_low, "mutant_by_cell": {
               c: None if v["value"] is None else bool(v["value"] <= BARS["mutant_over_floor"])
               for c, v in (mutant or {}).items()},
           "left_window": left_window, "window_problems": problems,
           "ceiling_problems": [p for p in (ceiling_problem(r) for r in records.values()) if p],
           **coverage(headers, records, wanted), "product_finding": product_finding(records), "headers": headers}
    if split == "dev":
        out["pick"] = pick_arm(candidates, order)
        on = (out["pick"] or {}).get("arm")
    else:
        out["pick_from"] = pick
        on = pick["arm"]
    out["bars_on"] = on
    got = candidates.get(on) or {}
    ceilings = [r for (_, arm), r in records.items() if arm == "ceiling"]
    # The ceiling as constructed (no memory, the plain prompt at every call): bar 2 reads it.
    ceiling_ok = None if not ceilings else not out["ceiling_problems"]
    out["checks"] = {"gain_over_floor": got.get("gain_over_floor"), "near_ceiling": got.get("near_ceiling"),
                     "abstain_recall": got.get("abstain_recall"), "mutant_low": mutant_low,
                     "left_window": left_window, "ceiling_construction": ceiling_ok}
    out["valid"] = mutant_low is True and left_window is True and ceiling_ok is True
    # On dev the arm was chosen on the same piles, so its bars are read as a rehearsal and not a result.
    out["bars_read"] = split == "test"
    out["passes"] = all(v is True for v in out["checks"].values())
    out["records"] = [{k: r[k] for k in ("pile", "arm", "i", "answerable", "route", "correct", "abstained",
                                          "abstained_strict", "matched", "miss")} for r in rows]
    return out


def score_a50b(states: list[dict], *, n_boot: int, seed: int, split: str, pick: dict | None = None) -> dict:
    """Row A50b's piles, every reply scored by A42's scorer (`evaluate_question` through `question_rows`): each
    value's accuracy on the answerable questions and abstain recall on the unanswerable ones, per cell and pooled
    (`arm_block`: piles resampled), with the exact counts the pick and the guard read. On dev nothing is picked here:
    `scripts/a50b.py` picks on these numbers and BABILong's dev rows together. On test, the guard on the picked value
    (`A50B_GUARD`, read exactly), which needs every test pile run and the block out of the window at every question."""
    from fractions import Fraction

    records: dict = {}
    headers = []
    for state in states:
        headers.append(state["header"])
        for r in state["records"]:
            records[(r["id"], r["arm"])] = r
    rows = question_rows(records)
    present = [a for a in A50B_ARMS if any(arm == a for _, arm in records)]
    arms = {a: arm_block(a, [r for r in rows if r["arm"] == a], [r for (_, arm), r in sorted(records.items())
                                                                 if arm == a], n_boot=n_boot, seed=seed)
            for a in present}
    counts, guard = {}, {}
    for a in present:
        ans = [r for r in rows if r["arm"] == a and r["answerable"]]
        una = [r for r in rows if r["arm"] == a and not r["answerable"]]
        counts[a] = {"answerable": len(ans), "correct": sum(r["correct"] for r in ans), "unanswerable": len(una),
                     "abstained": sum(r["correct"] for r in una)}
        c = counts[a]
        acc = Fraction(c["correct"], c["answerable"]) if c["answerable"] else None
        abstain = Fraction(c["abstained"], c["unanswerable"]) if c["unanswerable"] else None
        guard[a] = {"accuracy": None if acc is None else float(acc),
                    "abstain_recall": None if abstain is None else float(abstain),
                    # Exactly: 0.95 as 19/20, so 228 of 240 is on the bar and not a rounding below it.
                    "holds": None if acc is None or abstain is None else bool(
                        acc >= Fraction(str(A50B_GUARD["accuracy"]))
                        and abstain >= Fraction(str(A50B_GUARD["abstain_recall"])))}
    problems = [p for p in (window_problem(r) for r in records.values()) if p]
    left_window = None if not records else not problems
    wanted = (pick["arm"],) if split == "test" and pick else A50B_ARMS
    out = {"row": ROW_A50B, "split": split, "guard_registered": A50B_GUARD,
           "n_piles": len({pid for pid, _ in records}), "n_questions": len({(r["pile"], r["i"]) for r in rows}),
           "arms": arms, "counts": counts, "guard": guard, "left_window": left_window, "window_problems": problems,
           **coverage(headers, records, wanted), "headers": headers}
    if split == "dev":
        out["pick"] = None
        out["pick_by"] = "scripts/a50b.py --mode score --split dev, on these numbers beside BABILong's dev rows"
    else:
        on = pick["arm"]
        out.update({"pick_from": pick, "guard_on": on,
                    "passes": bool((guard.get(on) or {}).get("holds") and out["complete"] and left_window)})
    out["records"] = [{k: r[k] for k in ("pile", "arm", "i", "answerable", "route", "correct", "abstained",
                                          "abstained_strict", "matched", "miss")} for r in rows]
    return out


def check_split(states: list[dict], split: str, pick: dict | None) -> None:
    """A pick is never made on held-out piles, and held-out piles are only scored with a pick made
    elsewhere: the file names say which set a run read, and the pick's piles are not the run's."""
    names = [Path(str(s["header"].get("piles", ""))).name for s in states]
    if split == "dev":
        if any(held_out(n) for n in names):
            raise SystemExit(f"--split dev on {names}: an arm is never picked on the held-out piles")
        return
    if pick is None:
        raise SystemExit("--split test needs --pick-from: the arm the bars are read on is the dev score's pick")
    if any("dev" in n for n in names):
        raise SystemExit(f"--split test on {names}: these are the dev piles")
    shas = {s["header"].get("piles_sha256") for s in states}
    if shas & set(pick.get("piles_sha256") or ()):
        raise SystemExit("--pick-from: that pick was made on the piles being scored")
    for s in states:
        # A held-out run records the pick it was started with (`run` refuses to start without one).
        theirs = (s["header"].get("pick") or {}).get("arm")
        if theirs is None:
            raise SystemExit(f"the run of {s['header'].get('piles')} recorded no pick, so nothing shows the arm was "
                             "chosen before it read its piles")
        if theirs != pick["arm"]:
            raise SystemExit(f"the run recorded the pick {theirs!r} and --pick-from says {pick['arm']!r}")


# --------------------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------------------

def routes(piles: list[dict]) -> dict:
    """Each pile's questions, and the block as one message, under the shipped rule's plan alone
    (`eval_routing.plan_routes`, A41 v1.1), before any gate or model: how many questions go to ask
    (the reader on memory), to chat (the chat model with recall), or to tell (a question stored)."""
    from eval_routing import plan_routes

    rows = []
    for p in piles:
        block = plan_routes(p["pile"], WHOLE_TURN_V11)
        rows.append({"id": p["id"], "cell": p["cell"], "block_whole_to_chat": block == [CHAT],
                     "block_routes": dict(Counter(block)),
                     "questions": [{"q": q["q"], "answerable": bool(q["answerable"]),
                                    "route": route_kind(plan_routes(q["q"], WHOLE_TURN_V11))} for q in p["questions"]]})
    qs = [q for r in rows for q in r["questions"]]
    return {"rule": WHOLE_TURN_V11, "n_piles": len(rows), "n_questions": len(qs),
            "question_routes": dict(Counter(q["route"] for q in qs)),
            "by_cell": {c: dict(Counter(q["route"] for r in rows if r["cell"] == c for q in r["questions"]))
                        for c in CELLS},
            "blocks_whole_to_chat": sum(r["block_whole_to_chat"] for r in rows),
            "fillers": [route_kind(plan_routes(f, WHOLE_TURN_V11)) for f in FILLERS], **pile_lengths(piles),
            "piles": rows}


# --------------------------------------------------------------------------------------
# guard (CPU): the A1-A3 episodes with a paste mode on and off
# --------------------------------------------------------------------------------------
# Row A42 v2's guard (pre-registered): A1-A3 episodes contain no pastes, so their routes, writes and
# stores are unchanged by construction; a CPU replay checks it. A43's replay (`eval_answer_tells`'s
# ``guard_episode``: every line a turn with chat.py's window, one sleep, every question a turn, through
# `Mind.turn_detail` with A41 v1.1's routing, on its stubs and its gate) with ``paste_mode`` off, at
# "verbatim" and at "document", self-memory off and on (A33 v5's slot, which the paste display replaces
# the call of). Compared per episode: the told store's digest after the lines, after the sleep and at
# the end; every turn's piece routes and writes; every question's recall; and every prompt the chat
# model was given, which is what the display would change.
GUARD_MODES = (PASTE_VERBATIM, PASTE_DOCUMENT)
GUARD_MUTANT_EPISODES = 20


class GuardPrompts:
    """The guard's chat model: one fixed reply, and a digest of every prompt it was given since the last
    `reset`, so two replays can be compared on what the model was shown and not only on what it said."""

    def __init__(self, reply: str):
        self.reply = reply
        self.reset()

    def reset(self) -> None:
        self.h, self.n = hashlib.sha256(), 0

    def __call__(self, messages) -> str:
        self.h.update(json.dumps(messages, sort_keys=True).encode("utf-8"))
        self.n += 1
        return self.reply

    def digest(self) -> tuple[str, int]:
        return self.h.hexdigest(), self.n


class RerouteEveryAsk(Mind):
    """The guard's route mutant: every asked question sent to chat as though its recall hit a paste --
    the chat-route rule with its one condition gone. Routes must differ."""

    def _paste_hit(self, question: str) -> bool:
        return True


class TellAsPaste(Mind):
    """The guard's store mutant: with a paste mode on, every told sentence written as a line of a paste
    (``source`` "paste:0") -- told conversation no longer latent-only and unmarked. Stores must differ."""

    def tell_many(self, texts, *, source=None):
        return super().tell_many(texts, source=paste_source(0) if self.paste_mode is not None else source)


def guard_mind(paste_mode: str | None, *, self_memory: bool, cls=Mind) -> Mind:
    """A43's stub product (`eval_answer_tells.guard_mind`: hashing encoder, a reader that answers a span,
    the gate that refuses about one sentence in six, A41 v1.1's routing) with ``paste_mode`` and a chat
    model that digests its prompts; self-memory on is A33 v5's (verbatim, with its words in the chat slot)."""
    import eval_answer_tells as A
    from eval_self import StubEncoder, StubReader
    from jepa.mind.bridge import TextBridge
    from jepa.mind.memory import LatentMemory

    prompts = GuardPrompts(A.STUB_REPLY)
    enc = StubEncoder()
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=A.StubGate())
    kw = {"self_memory": True, "self_verbatim": True, "self_chat": "verbatim"} if self_memory else {}
    mind = cls(enc, StubReader(), memory, bridge=TextBridge(model_id="stub/instruct", generate_fn=prompts),
               whole_turn=WHOLE_TURN_V11, paste_mode=paste_mode, **kw)
    mind.guard_prompts = prompts
    return mind


def guard_replay(mind: Mind, unit, scratch: Path) -> dict:
    """One episode (`eval_answer_tells.guard_episode`), and the digest of the prompts it put to the model."""
    import eval_answer_tells as A

    mind.guard_prompts.reset()
    got = A.guard_episode(mind, unit, scratch)
    got["prompts"] = mind.guard_prompts.digest()
    return got


def guard_compare(off: dict, on: dict) -> dict:
    """`eval_answer_tells.compare_episode`, and whether the prompts differ."""
    import eval_answer_tells as A

    return {**A.compare_episode(off, on), "prompts": off["prompts"] != on["prompts"]}


GUARD_COUNTS = ("route_turns", "write_turns", "recall_questions", "self_slot_questions")


def guard_config(files: list[dict], *, self_memory: bool, scratch: Path, log_every: int) -> dict:
    """Every episode of every file with the paste mode off and at each of `GUARD_MODES`."""
    off = guard_mind(None, self_memory=self_memory)
    ons = {mode: guard_mind(mode, self_memory=self_memory) for mode in GUARD_MODES}
    totals = {mode: {"episodes": 0, "episodes_with_store_difference": 0, "episodes_with_prompt_difference": 0,
                     **{k: 0 for k in GUARD_COUNTS}} for mode in GUARD_MODES}
    work = {"turns": 0, "questions": 0, "chat_calls": 0}
    examples: list = []
    t0, n = time.time(), 0
    for f in files:
        for unit in f["units"]:
            base = guard_replay(off, unit, scratch)
            n += 1
            work["turns"] += len(base["turns"])
            work["questions"] += len(base["recalls"])
            work["chat_calls"] += base["prompts"][1]
            for mode, mind in ons.items():
                d = guard_compare(base, guard_replay(mind, unit, scratch))
                t = totals[mode]
                t["episodes"] += 1
                t["episodes_with_store_difference"] += bool(d["stores"])
                t["episodes_with_prompt_difference"] += bool(d["prompts"])
                for k in GUARD_COUNTS:
                    t[k] += d[k]
                if (d["stores"] or d["prompts"] or any(d[k] for k in GUARD_COUNTS)) and len(examples) < 10:
                    examples.append({"file": f["path"], "unit": unit.uid, "mode": mode, **d})
            if log_every and n % log_every == 0:
                say(f"  self-memory {'on' if self_memory else 'off'}: {n} episodes, "
                    + ", ".join(f"{m} {t['episodes_with_store_difference']} store / "
                                f"{t['episodes_with_prompt_difference']} prompt / {t['route_turns']} route differences"
                                for m, t in totals.items()) + f" ({time.time() - t0:.0f}s)")
    return {"modes": totals, **work, "examples": examples, "seconds": round(time.time() - t0, 1)}


def guard_mutants(units: list, *, scratch: Path) -> dict:
    """The comparison's own controls, on the first episodes of the first file: each mutant against the
    setting off must differ somewhere, or a replay compared this way could not show what it is for."""
    off = guard_mind(None, self_memory=False)
    out = {}
    for name, cls, what in (("route", RerouteEveryAsk, "every asked question sent to chat (the rule's condition gone)"),
                            ("store", TellAsPaste, "every told sentence written as a paste's line")):
        bad = guard_mind(PASTE_VERBATIM, self_memory=False, cls=cls)
        caught = {"stores": 0, "route_turns": 0, "prompts": 0}
        for unit in units:
            d = guard_compare(guard_replay(off, unit, scratch), guard_replay(bad, unit, scratch))
            caught["stores"] += bool(d["stores"])
            caught["route_turns"] += d["route_turns"]
            caught["prompts"] += bool(d["prompts"])
        out[name] = {"what": what, "episodes": len(units), **caught,
                     "caught": bool(caught["route_turns"] if name == "route" else caught["stores"])}
    return out


def guard(args) -> dict:
    """Row A42 v2's guard: 0 differences in routes, writes, stores (and prompts) between the paste mode
    off and on over every A1-A3 dev and test episode, the files checked against their pins, and the
    guard's own mutants caught. Written to ``--json`` after each configuration."""
    import tempfile

    import eval_answer_tells as A

    paths = [p for p in args.episodes.split(",") if p]
    if not paths:
        raise SystemExit("--mode guard needs --episodes: the A1-A3 dev and test episode files")
    files = A.guard_files(paths, limit=args.limit, seed=args.seed)
    report = {"row": ROW_V2, "mode": "guard", "config": vars(args), "git_head": A.git_head(),
              "code": {name: R.sha256_bytes(path.read_bytes()) for name, path in (
                  ("system_sha256", ROOT / "src" / "jepa" / "mind" / "system.py"),
                  ("memory_sha256", ROOT / "src" / "jepa" / "mind" / "memory.py"),
                  ("script_sha256", Path(__file__).resolve()))},
              "files": [{k: f[k] for k in ("path", "sha256", "pin", "pinned")} | {"n_episodes": len(f["units"])}
                        for f in files],
              "modes": list(GUARD_MODES),
              "protocol": "eval_answer_tells.guard_episode's (eval_self.run_guard_unit's, with chat.py's window: every "
                          "line a turn, one sleep, every question a turn, through Mind.turn_detail(assistant=True) with "
                          "A41 v1.1's routing), paste_mode off against verbatim and document, self-memory off and on "
                          "(A33 v5: self_verbatim with self_chat='verbatim'); compared: the told store's digest after "
                          "the lines, after the sleep and at the end, every turn's piece routes and writes, every "
                          "question's recall, and a digest of every prompt the chat model was given",
              "stub": "StubEncoder (hashing), StubReader (a span), TextBridge over a function (one fixed reply, prompts "
                      "digested), StubGate (refuses about one sentence in six)", "started_unix": START}
    (ROOT / "runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="a42v2-guard-") as tmp:
        scratch = Path(tmp)
        report["mutant_check"] = guard_mutants(files[0]["units"][:args.mutant_episodes], scratch=scratch)
        say("mutants: " + "; ".join(f"{k} caught={v['caught']}" for k, v in report["mutant_check"].items()))
        report["configs"] = {}
        for name, self_on in (("self_memory_off", False), ("self_memory_on", True)):
            report["configs"][name] = guard_config(files, self_memory=self_on, scratch=scratch,
                                                   log_every=args.log_every)
            R.write_json(args.json, {**report, "partial": True})
    modes = [t for c in report["configs"].values() for t in c["modes"].values()]
    bars = {"episodes": sum(t["episodes"] for t in modes) // len(GUARD_MODES),
            "replays_compared": sum(t["episodes"] for t in modes),
            "route_turns": sum(t["route_turns"] for t in modes), "write_turns": sum(t["write_turns"] for t in modes),
            "episodes_with_store_difference": sum(t["episodes_with_store_difference"] for t in modes),
            "episodes_with_prompt_difference": sum(t["episodes_with_prompt_difference"] for t in modes),
            "recall_questions": sum(t["recall_questions"] for t in modes),
            "self_slot_questions": sum(t["self_slot_questions"] for t in modes),
            "files_pinned": all(f["pinned"] for f in report["files"]), "limit": args.limit,
            "mutants_caught": all(m["caught"] for m in report["mutant_check"].values())}
    bars["ok"] = bool(bars["files_pinned"] and bars["mutants_caught"] and args.limit is None and not any(
        bars[k] for k in ("route_turns", "write_turns", "episodes_with_store_difference",
                          "episodes_with_prompt_difference", "recall_questions", "self_slot_questions")))
    report.update({"bars": bars, "partial": False, "finished_unix": time.time()})
    R.write_json(args.json, report)
    return report


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("routes", "run", "score", "guard"), required=True)
    ap.add_argument("--row", choices=tuple(ROWS), default=None,
                    help="run: A42 (split, lines, breakdown; the default), A42v2 (verbatim, document, breakdown-v2) or "
                         "A50b (bare, note: paste_ask on the chat verb's line); score: the row its runs must be of (a "
                         "score reads the row from its runs)")
    ap.add_argument("--piles", default=None, help="routes, run: configs/a42-piles-dev.jsonl or -test")
    ap.add_argument("--arms", default=",".join(ARMS),
                    help=f"run: the row's arms, comma-separated; on A42v2 and A50b '{PICK_TOKEN}' is the dev pick "
                         "(--pick-from)")
    # Row A50b loads the verb's line, whose self route reads this head. Absent from every other row's arguments, so
    # what their scores record of the run is what it was.
    ap.add_argument("--self-route-head", default=argparse.SUPPRESS,
                    help=f"run --row A50b: A33 routing v4's head (default {A50B_SELF_ROUTE_HEAD})")
    ap.add_argument("--episodes", default="", help="guard: the A1-A3 episode files, comma-separated")
    ap.add_argument("--mutant-episodes", type=int, default=GUARD_MUTANT_EPISODES,
                    help="guard: episodes of the first file the guard's own mutants are run on")
    ap.add_argument("--log-every", type=int, default=100, help="guard: a progress line every N episodes")
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="run: the first N piles only (a smoke run)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pick-from", default=None,
                    help="run: record the dev pick in the header; score --split test: the arm the bars are read on")
    ap.add_argument("--runs", default="", help="score: run artefacts, comma-separated")
    ap.add_argument("--split", choices=("dev", "test"), default=None, help="score: dev picks the arm, test reads it")
    ap.add_argument("--json", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "run":
        state = run(args)
        say(f"wrote {args.json}: {len(state['records'])} records")
        return 0
    if args.mode == "guard":
        report = guard(args)
        say(f"guard: ok={report['bars']['ok']} {report['bars']}; wrote {args.json}")
        return 0
    if args.mode == "routes":
        if not args.piles:
            raise SystemExit("--mode routes needs --piles")
        report = {"row": "A42", "mode": "routes", "piles": args.piles,
                  "piles_sha256": R.sha256_bytes(Path(args.piles).read_bytes()), **routes(load_piles(args.piles)),
                  "config": vars(args)}
        R.write_json(args.json, report)
        say(f"{report['n_questions']} questions of {report['n_piles']} piles: {report['question_routes']}; the block "
            f"as one message goes to chat whole in {report['blocks_whole_to_chat']}; wrote {args.json}")
        return 0
    if args.split is None:
        raise SystemExit("--mode score needs --split dev or --split test")
    states = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.runs.split(",") if p]
    if not states:
        raise SystemExit("--mode score needs --runs")
    row = row_of(states)
    if args.row and args.row != row:
        raise SystemExit(f"--row {args.row}, and the runs are of row {row}")
    pick = read_pick(args.pick_from, row) if args.pick_from else None
    if row == ROW_A50B and pick is not None and pick["arm"] is None:
        # Row A50b's dev score picked no value: A50b stopped before test, and its runs say so.
        report = {"row": row, "split": args.split, "pick_from": pick, "stopped": pick["why"],
                  "runs": args.runs.split(","), "config": vars(args)}
        R.write_json(args.json, report)
        say(f"{args.split}: A50b stopped before test ({pick['why']})")
        return 0
    check_split(states, args.split, pick)
    report = {**score(states, n_boot=args.boot, seed=args.seed, split=args.split, pick=pick),
              "runs": args.runs.split(","), "config": vars(args)}
    R.write_json(args.json, report)
    if row == ROW_A50B:
        say(f"{args.split}: " + "; ".join(f"{arm} {got['accuracy']} (abstain {got['abstain_recall']}), guard "
                                          f"{got['holds']}" for arm, got in report["guard"].items())
            + (f"; passes={report['passes']}" if args.split == "test" else ""))
        return 0
    say(f"{args.split}: bars on {report['bars_on']}, passes={report['passes']} valid={report['valid']} "
        f"checks={report['checks']}; "
        + "; ".join(f"{arm} {_value(got['accuracy'])} (abstain {_value(got['abstain_recall'])})"
                    for arm, got in report["arms"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
