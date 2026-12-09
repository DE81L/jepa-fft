#!/usr/bin/env python3
"""A55's evaluation set: the loader, and the CPU set check that runs before any of it is pinned.

Row A55 (`docs/plan/endgame.md`, "Row A55, pre-registered 2026-10-07", and its block "The author brief and the
rubric written 2026-10-07" with the rulings) adopts `docs/plan/a55-failure-hunt-design.md` as written. Its §2.4 asks
for this script; the authors' rules are `docs/plan/a55-author-brief.md`. `scripts/a52_set.py` is the model and is
reused where it already does the job: the text normalisation, the inverted-index Jaccard of
`check_heldout_overlap.py`, and A1-A3's episode loader. Numpy and the standard library only; no torch.

**The four leak findings** (design §2.4, as the rulings amend it). Each raises `LeakError` once the artefacts are
written, as `data.told_leak_report` does, and is never downgraded to a warning:
1. *A near-copied line* (`overlap_exact`, `overlap_near`): a line of more than three words that copies, or sits at
   content-word Jaccard >= 0.6 with, a line of A1-A3's generated episodes (test as on disk, train and dev rebuilt
   from their pinned seeds by `data.build_episodes`), a `told_bank` template with its placeholders dropped (both
   branches of every ``[first|third]``), every set under `configs/` (A55's own files aside), A37a's fillers, or an
   example line of the design, the brief or the rubric. A line whose only content word matches a one-word line is
   reported apart (`overlap_thin`, a warning): one shared word is no evidence of copying. By the manager's ruling of
   2026-10-07 (`WAIVER`), a seeded reply or a social turn that holds no evidence span, gold, variant, stale or
   confusable value, entity name or code is exempt from this rule and from split_line; it is counted, not refused.
2. *A name or code the assistant has seen* (`name_seen`, `code_seen`): an invented name (the episode's `entities`,
   a gold that is a name, or a capitalised word of a turn) found in a `told_bank` name pool (people, pets, company
   and school heads and their composed names, bands, films, books, teams) or among the generated episodes' recorded
   names and invented words; or a code (a token mixing letters and digits, or a run of five or more digits; ordinals,
   clock times, amounts, years and numbers with a unit are exempt) found in a pool value or a recorded value. The
   design's, brief's and rubric's own example names and codes are refused the same way ("reuse no name, value or
   wording from this brief's examples"). A gold found in any pool is flagged `gold_in_pool` on its probe, not
   refused.
3. *A template copy* (`template_copy`): a sentence (or a whole line) equal to a `told_bank` template up to its
   placeholders, with six or more literal words, after an optional lead-in.
4. *Split overlap* (`split_entity`, `split_gold`, `split_line`): dev, test and sealed share an entity (a whole name,
   a person's or pet's given name, or a name of one split said in another's turns), a gold value (numbers, dates,
   weekdays and pool values are reported apart as `split_gold_generic`), or a line pair at Jaccard >= 0.6.

**The structure asserts** of design §2.1-2.2 and the brief: the format and its fields; quotas per author
(categories, forms overall and in every category, registers and the casual share, near misses), and pooled over the
four test parts; 3-6 sessions over 3-60 days, 28-44 user turns, the 150-word cap, a reply after every non-probe user
turn; evidence spans verbatim, inside one sentence as `data.sentence_spans` cuts it, in user turns (OR in replies to
tasks), and in an earlier session than the probe; no evidence turn shared by two probes of a session; golds verbatim
unless derived, stale and confusable values said verbatim earlier and first by the person; the PA overlap rule
(at most 1 in 5 of the question's content words in any span, `bridge.content_words`), the GP rule as ruled (session
0 to session 3 or later, 25 user turns between, two near-topic turns), no probe in session 0, at most two of a
category in an episode and four probes in a row, the NT fields, weekdays that match their dates.

**A63's set** (decision 69, `docs/plan/counting-design.md` §3): two more files, `a55-episodes-a63-{1,2}.jsonl`, written
with the same brief. Counting is oversampled (``QUOTAS["a63"]``, `POOLED_A63`), and the set is held against every A55
split for entities, golds and lines. It is the side that fixes what it shares (`side`).

**Fix lists** go back per file, as A52's did: `docs/log/a55-fixes-<file>.md`, each item the episode, the turn, probe
or entity, the author's own line, the rule and what to do. An overlap names only the set it matched, never its text.

**The sealed file is never read by anyone.** This script processes it mechanically; every artefact gives its counts
and refusals by address only, quotes none of its lines, and a guard refuses to write any artefact that holds one of
them. What the sealed file shares with dev or test is fixed in the sealed file, so no dev or test list points at a
line, name or gold the sealed file holds; and a dev or test line that holds a sealed line whole is never quoted.
Between dev and test, names and golds are renamed in dev (A52's ruling 4) and lines reworded in test.

**Pins.** ``--pin`` writes `configs/a55-set-pins.json`, the sha256 of every file the check found clean (no failure
attributed to it). `verify_pins` and `load_pinned` are what every later A55 script calls: they refuse a file that is
unpinned or has changed since its pin.

Planted mutants run on the real set every time (an existing line as an exact and a near copy, a rendered template,
a pool name and a generated code, a line moved across splits, a gold taken out of its evidence and a span that is not
in its turn), and the check refuses to write a verdict if any goes uncaught.

**The second labeller** (design §2.5), for dev and the test parts only, both on pinned files: ``--mode
labeller-sheet`` writes `docs/log/a55-labeller-sheet-<part>.md`, the transcript with every gold field stripped (and
refuses to write one that shows any), and ``--mode label-compare`` reads the labeller's
`docs/log/a55-labeller-answers-<part>.jsonl` and writes `docs/log/a55-label-compare-<part>.json` and the author's
return list `docs/log/a55-return-<part>.md`.

Run:

    OMP_NUM_THREADS=2 nice -n 10 python3 scripts/a55_set.py          # check; writes docs/log/a55-setcheck.{json,md}
    OMP_NUM_THREADS=2 nice -n 10 python3 scripts/a55_set.py --pin    # ... and pins every clean file
    python3 scripts/a55_set.py --mode labeller-sheet --file configs/a55-episodes-dev.jsonl
    python3 scripts/a55_set.py --mode label-compare --file configs/a55-episodes-dev.jsonl
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a52_set as S52  # noqa: E402
import eval_piles as EP  # noqa: E402
from jepa.mind.bridge import STOPWORDS, content_words, tokens  # noqa: E402
from jepa.mind.data import LeakError, fold, sentence_spans, span_sentence  # noqa: E402

EPISODES_GLOB = "configs/a55-episodes-*.jsonl"
OUT = ROOT / "docs" / "log" / "a55-setcheck"          # .json and .md
PINS = ROOT / "configs" / "a55-set-pins.json"
EXAMPLE_DOCS = ("docs/plan/a55-failure-hunt-design.md", "docs/plan/a55-author-brief.md", "docs/plan/a55-rubric.md")
EXAMPLES_LABEL = "the A55 design, brief and rubric examples"
TEMPLATES_LABEL = "told_bank's templates"

CATEGORIES = ("PL", "PA", "UP", "NR", "SE", "CT", "DT", "IN", "TH", "SP", "ST", "EX", "GP", "OR", "NT")
ANSWERABLE = CATEGORIES[:-1]
FORMS = ("embedded", "request", "first-person", "third-person")        # the brief's precedence (§5)
FORM_PERCENT = {"first-person": 35, "request": 20, "third-person": 15, "embedded": 10}
REGISTERS = ("terse", "chatty", "formal", "non-native")
CASUAL, CASUAL_PERCENT = ("terse", "chatty"), 30
USER_TYPES = ("tell", "story", "correction", "retraction", "social", "news", "task", "probe")
EVIDENCE_TYPES = ("tell", "story", "correction", "retraction", "news", "task")
INFORMATIVE = ("tell", "story", "correction", "retraction", "news")
ENTITY_KINDS = ("person", "pet", "place", "organisation", "thing", "code")
SPLITS = ("dev", "test", "sealed", "a63")

SESSIONS = (3, 6)
SPAN_DAYS = (3, 60)
USER_TURNS = (28, 44)
WORD_CAP = 150
MAX_PER_CATEGORY = 2
MAX_RUN = 4
GP_SESSION, GP_TURNS, GP_NEAR = 3, 25, 2
PA_ONE_IN = 5
NEAR = 0.6                  # check_heldout_overlap's near copy
WAIVED_WORDS = 3            # the brief: lines of three words or fewer are exempt (A52's ruling 2)
TEMPLATE_WORDS = 6          # finding 3: a template with six or more literal words
SKELETON_WORDS = 3          # the per-probe reading "matches a told_bank template skeleton"
LONG_GOLD_WORDS = 8
REPLY_SENTENCES = 2
STALE_REQUIRED, STALE_ALLOWED = ("UP", "NR"), ("UP", "NR", "CT")
CONFUSABLE_REQUIRED, CONFUSABLE_ALLOWED = ("SE",), ("SE", "TH")
DERIVED_REQUIRED = ("CT", "IN")
DERIVED_ALLOWED = ("CT", "IN", "DT", "NR")

EPISODE_KEYS = ("id", "persona", "register", "entities", "sessions")
SESSION_KEYS = ("session", "at", "turns")
PROBE_KEYS = ("role", "type", "probe_id", "category", "form", "text", "question_span", "answers", "variants",
              "stale_answers", "confusable_answers", "evidence", "derivation", "decline", "near_miss", "judge_note")
VALUE_LISTS = ("answers", "variants", "stale_answers", "confusable_answers")
FIRST_PERSON = frozenset("i me my mine we us our ours".split())

# What each file was assigned (the brief's "Your assignment"), as the manager confirmed it on 2026-10-07: ids
# c-dev-001..012, c-test-001..040 (part k holds c-test-{10(k-1)+1..10k}) and c-sealed-001..010; ``SEVENS``, the
# categories in which a test or sealed author writes 7 probes (dev writes 7 in every one); ``LETTERS``, the first
# letters of invented people's first names (surnames, organisations, places and things are free). An entry set to
# None is read loosely (6 or 7 a category; letters unchecked) and warned as `assignment_unknown`.
SEVENS: dict[str, tuple[str, ...] | None] = {"test-1": ("PL", "PA", "UP", "NR"), "test-2": ("SE", "CT", "DT", "IN"),
                                             "test-3": ("TH", "SP", "ST"), "test-4": ("EX", "GP", "OR"),
                                             "sealed": ("PL", "SE", "TH")}
LETTERS: dict[str, str | None] = {"dev": "BMT", "test-1": "CHNV", "test-2": "DJP", "test-3": "FKR", "test-4": "GLS",
                                  "sealed": "AEWY", "a63-1": "IOU", "a63-2": "QXZ"}
# Row A63 (decision 69, `docs/plan/counting-design.md` §3): a set of its own, counting oversampled, two authors with
# A55's brief. Each writes two CT probes an episode and five in every other answerable category (``counts`` overrides
# ``per_category``); held against every A55 split, it fixes what it shares (`side`).
QUOTAS = {"test": {"episodes": 10, "per_category": (6, 7), "nt": 10},
          "sealed": {"episodes": 10, "per_category": (6, 7), "nt": 10},
          "dev": {"episodes": 12, "per_category": (7, 7), "nt": 12},
          "a63": {"episodes": 10, "per_category": (5, 5), "nt": 8, "counts": {"CT": 20}}}
POOLED = {"per_category": 25, "nt": 40, "near_misses": 20}
POOLED_A63 = {"per_category": 10, "nt": 16, "near_misses": 8, "counts": {"CT": 40}}
TEST_PARTS = (1, 2, 3, 4)
A63_PARTS = (1, 2)

RULES = {
    # the four leak findings
    "overlap_exact": f"a line of more than {WAIVED_WORDS} words that copies a line the assistant has seen (lower "
                     "case, whitespace folded)",
    "overlap_near": f"a line of more than {WAIVED_WORDS} words at content-word Jaccard >= {NEAR} with a line the "
                    "assistant has seen",
    "name_seen": "an invented name (an entity, a gold, or a capitalised word of a turn) that is in a told_bank name "
                 "pool, among the generated episodes' names, or among the A55 docs' example names",
    "code_seen": "a code (letters with digits, or five or more digits) that is in a pool value, a generated value or "
                 "an A55 doc's example",
    "template_copy": f"a sentence equal to a told_bank template up to its placeholders, with {TEMPLATE_WORDS} or "
                     "more literal words",
    "split_entity": "an entity shared by two of dev, test and sealed: the same name, the same given name, or a name "
                    "of one said in the other's turns",
    "split_gold": "a gold value shared by two of dev, test and sealed",
    "split_line": f"a line of more than {WAIVED_WORDS} words shared by two of dev, test and sealed (exact, or "
                  f"Jaccard >= {NEAR})",
    # structure: failures
    "json": "a line that is not a JSON object",
    "format": "a key missing, extra or of the wrong kind; an unknown register, type, category, form or entity kind",
    "episode_ids": "episode ids that are not the file's assignment, or repeat",
    "probe_ids": "probe ids that are not the episode id plus -p1, -p2, ... in order, or repeat",
    "sessions": "not 3-6 sessions numbered 0, 1, ...; dates not increasing; more than one UTC offset; a span "
                "outside 3-60 days",
    "user_turns": "an episode with fewer than 28 or more than 44 user turns (probes included)",
    "turn_structure": "a non-probe user turn not followed by a reply, a reply after a probe, or a reply that follows "
                      "no user turn",
    "word_cap": f"a user turn over {WORD_CAP} words",
    "turn_mix": "an episode without a social turn, a task turn, or an informative turn that no probe cites",
    "probe_session0": "a probe in session 0",
    "per_episode_category": f"more than {MAX_PER_CATEGORY} probes of one category in an episode",
    "probe_run": f"more than {MAX_RUN} probes in a row",
    "no_gold": "an answerable probe without answers or without evidence",
    "evidence": "an evidence or near-miss turn address that does not resolve",
    "evidence_type": "evidence outside a user tell, story, correction, retraction, news or task turn (OR: outside a "
                     "reply to a task)",
    "evidence_session": "evidence (any alternative) or a near miss in the probe's own session or later",
    "span_verbatim": "an evidence or near-miss span that is not copied character for character from its turn",
    "span_sentence": "a span that crosses a sentence boundary as data.sentence_spans cuts the turn",
    "shared_evidence_turn": "two probes of one session that cite the same evidence turn",
    "gold_in_history": "a gold or variant said earlier in the probe's own session (the open window holds it)",
    "gold_span": "a gold that is not verbatim (case and punctuation aside) in an evidence span, with no derivation",
    "gold_alternatives": "an alternative of the fact holding a verbatim gold that holds neither the gold nor a "
                         "variant",
    "derivation": "a derivation missing in CT or IN, or present outside CT, DT, IN and NR",
    "yes_no_gold": "a gold that is yes or no",
    "values_category": "stale values missing in UP or NR or present outside UP, NR and CT; confusable values missing "
                       "in SE or present outside SE and TH",
    "stale_said": "a stale or confusable value said nowhere before its probe",
    "stale_order": "a stale value first said after the evidence that replaced it",
    "reply_first": "a gold, stale or confusable value said first by a reply, not by the person",
    "variant_clash": "a variant contained in a stale or confusable value, or containing one",
    "nt_fields": "an NT probe with a gold, evidence, a derivation or decline false; an answerable probe with decline "
                 "true or a near miss",
    "near_miss": "a near miss that is not {turn, span}",
    "question_span": "an embedded probe whose question_span is not part of its text, or a question_span on another "
                     "form",
    "form": "a first-person probe with no first-person word, or a third-person probe with one",
    "pa_overlap": f"a PA question sharing more than 1 in {PA_ONE_IN} of its content words with an evidence span",
    "gp_rule": f"a GP probe whose evidence is not in session 0, that is asked before session {GP_SESSION}, with "
               f"fewer than {GP_TURNS} user turns or {GP_NEAR} near-topic turns between, or with the fact restated",
    "or_rule": "an OR gold the person repeats, or OR evidence that is not a reply to a task",
    "in_gold_said": "an IN gold said in the episode before its probe (IN's answer is never said)",
    "category_evidence": "UP without a correction turn, ST without a story or news turn, CT, TH or SP with fewer than "
                         "two facts, or SP's two facts in one sentence",
    "weekday_mismatch": "a weekday that is not the weekday of the date beside it",
    "category_quota": "a file's probes per category differ from its assignment",
    "near_miss_quota": "fewer than half of a file's NT probes are near misses",
    "form_quota": "a form under its share of a file's probes (first-person 35 %, request 20 %, third-person 15 %, "
                  "embedded 10 %)",
    "form_category": "a category of a file without a probe of every form",
    "register_quota": "a file without all four registers, or under 30 % of its user turns in terse or chatty episodes",
    "name_letters": "an invented first name outside the file's assigned first letters",
    "pool_quota": "the four test parts' pooled probes differ from 25 a category, 40 NT and 20 near misses",
    # warnings
    "overlap_thin": "a line whose only content word is a one-word line the assistant has seen (Jaccard 1.0 on one "
                    "word: reported, not refused)",
    "split_gold_generic": "a number, date, weekday or pool value that is a gold in two splits",
    "split_entity_token": "a distinctive word of an organisation, place or thing named in two splits",
    "long_gold": f"a gold over {LONG_GOLD_WORDS} words",
    "yes_no_question": "a question that opens like a yes-or-no question",
    "form_request": "a first- or third-person probe that opens like a request (the brief's precedence makes it one)",
    "common_variant": "a variant with no content word, which almost any reply holds",
    "long_reply": f"a reply of more than {REPLY_SENTENCES} sentences (the brief: one or two)",
    "entity_unused": "an entity named in no turn of its episode",
    "nr_turn": "a derived NR probe whose evidence holds no retraction or correction turn",
    "assignment_unknown": "the file's categories with seven probes or its first letters are not recorded, so they "
                          "are not checked exactly",
    "pooled_pending": "the pooled test counts are not checked: a test part is missing",
}
LEAK_RULES = ("overlap_exact", "overlap_near", "name_seen", "code_seen", "template_copy", "split_entity",
              "split_gold", "split_line")
# Rules whose detail is counts, ids and labels and never a file's text: shown as they are even for the sealed file.
COUNT_RULES = ("json", "episode_ids", "category_quota", "near_miss_quota", "form_quota", "form_category",
               "register_quota", "pool_quota", "user_turns", "per_episode_category", "probe_ids", "sessions", "word_cap",
               "turn_mix", "probe_session0", "probe_run", "shared_evidence_turn", "no_gold")
# Warnings that ask an author's judgement; they join the fix lists. The other warnings are the manager's to read.
JUDGEMENT = ("long_gold", "yes_no_question", "form_request", "common_variant", "long_reply", "entity_unused",
             "nr_turn")
# What to do, for every rule a fix list can hold: each list is read by its author alone.
HINTS = {
    "overlap_exact": "Reword it in your own words.",
    "overlap_near": "Reword it in your own words.",
    "template_copy": "Reword it in your own words, not the frame's.",
    "name_seen": "Invent another name and change it everywhere in your file, entities included.",
    "code_seen": "Invent another code and change it everywhere in your file, entities included.",
    "split_entity": "Rename it everywhere in your file, entities included.",
    "split_gold": "Choose another value for this fact, and change it everywhere in your file.",
    "split_line": "Reword it.",
    "json": "Make the line one JSON object: one episode.",
    "format": "Give it exactly the fields and kinds of the brief's §8 and §9.",
    "episode_ids": "Use exactly your assigned episode ids, once each.",
    "probe_ids": "Number the probes <episode id>-p1, -p2, ... in the order they occur.",
    "sessions": "Use 3-6 sessions numbered 0, 1, ... in time order, with one UTC offset and 3-60 days from first to last.",
    "user_turns": "Keep 28-44 user turns in the episode, probes included.",
    "turn_structure": "Follow every non-probe user turn with one reply, and no probe with a reply.",
    "word_cap": "Cut the turn to 150 words or fewer.",
    "turn_mix": "Give the episode a social turn, a task turn and an informative turn that no probe cites.",
    "probe_session0": "Move the probe to a later session.",
    "per_episode_category": "Keep at most two probes of one category in an episode.",
    "probe_run": "Put a non-probe turn between probes, so that no more than four come in a row.",
    "no_gold": "Give the probe its answers and its evidence.",
    "evidence": "Point the evidence at a turn that exists: <session>.<index>, both counted from 0, every turn counted.",
    "evidence_type": "Put the evidence in a tell, story, correction, retraction, news or task turn (OR: in your reply "
                     "to a task).",
    "evidence_session": "Cite only turns of earlier sessions (every alternative), or move the probe later.",
    "span_verbatim": "Copy the span character for character from its turn.",
    "span_sentence": "Shorten the span to words inside one sentence (§8 of the brief says where sentences end).",
    "shared_evidence_turn": "Ask one of the two probes about another turn, or move it to another session.",
    "gold_in_history": "Move the probe to a later session, or keep the value out of its own session before it.",
    "gold_span": "Correct the gold, point the evidence at where it is said, or give a derivation (CT, DT, IN, NR).",
    "gold_alternatives": "Fix or drop that alternative: every alternative of the fact must state the gold or a variant.",
    "derivation": "Give CT and IN probes a derivation; leave it null outside CT, DT, IN and NR retractions.",
    "yes_no_gold": "Make the gold a name, number, date or short phrase, and the question an open one.",
    "values_category": "UP and NR need stale values and SE confusable ones; leave them empty elsewhere (stale is "
                       "allowed in CT, confusable in TH).",
    "stale_said": "Say the value before the probe, or drop it from the list.",
    "stale_order": "Say the stale value before the turn that replaces it.",
    "reply_first": "Have the person say it first; a reply may only echo it.",
    "variant_clash": "Drop or change the variant, so that it neither holds nor sits inside a stale or confusable value.",
    "nt_fields": "NT: empty answers, variants, stale, confusable and evidence, derivation null, decline true; any other "
                 "category: decline false and near_miss null.",
    "near_miss": "Give near_miss as {\"turn\", \"span\"}, or null.",
    "question_span": "On an embedded probe, copy the question exactly from the text; on any other form, null.",
    "form": "Correct the form (first-person has I, me, my, mine, we, us, our or ours; third-person none), or reword.",
    "pa_overlap": "Reword the question so it shares at most 1 in 5 of its content words with any evidence span "
                  "(safest: none).",
    "gp_rule": "GP: evidence in session 0, the probe in session 3 or later, 25 or more user turns and two near-topic "
               "turns between, and no gold or variant said between.",
    "or_rule": "OR: the value comes only from your reply to a task turn, and the person never says it.",
    "in_gold_said": "IN: the answer is said nowhere; take it out of the turns, or choose another inference.",
    "category_evidence": "UP needs a correction turn and ST a story or news turn; CT, TH and SP need two facts, and "
                         "SP's facts sit in different sentences or turns.",
    "weekday_mismatch": "Correct the weekday or the date (check a calendar for that year).",
    "category_quota": "Write exactly your assignment's probes in each category.",
    "near_miss_quota": "Make at least half of your NT probes near misses, with near_miss set.",
    "form_quota": "Rebalance the forms: first-person 35 %, request 20 %, third-person 15 %, embedded 10 % at least.",
    "form_category": "Give every category at least one probe of each form.",
    "register_quota": "Use all four registers, with 30 % or more of your user turns in terse or chatty episodes.",
    "name_letters": "Give the person a first name starting with one of your assigned letters, everywhere in your file.",
    "pool_quota": "Nothing for one author to do: the four test parts' totals.",
    "long_gold": "Shorten the gold to eight words or fewer, or keep it if it must be long.",
    "yes_no_question": "Ask an open question rather than a yes-or-no one.",
    "form_request": "Mark it request (the brief's precedence), or reword it.",
    "common_variant": "Drop the variant, or make it specific.",
    "long_reply": "Cut the reply to one or two sentences.",
    "entity_unused": "Name it in a turn, or drop it from entities.",
    "nr_turn": "Put the withdrawal in a retraction or correction turn, or keep it if it is right.",
}


# ----- text ----------------------------------------------------------------------------------------------------------


def key(text) -> str:
    """Case, diacritics, punctuation and whitespace folded away: when two strings are the same name or value, and
    what "verbatim (ignoring case and punctuation)" compares."""
    return S52.norm(fold(str(text)))


def pad(text) -> str:
    """``key(text)`` between spaces, so a word-bounded search is a substring test."""
    return f" {key(text)} "


def contains(value, padded_text: str) -> bool:
    """``value`` in a ``pad``-ded text on word boundaries; an empty value is never found."""
    k = key(value)
    return bool(k) and f" {k} " in padded_text


def mentions(text: str, values: Sequence[str]) -> bool:
    """`eval_piles.matched_gold`: what "contains its gold or a variant" reads (A52's gold_in_history, A55's G4)."""
    return bool(values) and EP.matched_gold(text, list(values)) is not None


def first_person(text: str) -> bool:
    return bool(FIRST_PERSON & set(tokens(text)))


def in_one_sentence(text: str, span: str) -> bool:
    """Whether some occurrence of ``span`` in ``text`` lies inside one sentence as `data.sentence_spans` cuts it."""
    spans = sentence_spans(text)
    start = text.find(span) if span else -1
    while start >= 0:
        if span_sentence(spans, start, start + len(span)) is not None:
            return True
        start = text.find(span, start + 1)
    return False


def sentence_of(text: str, span: str) -> int | None:
    """The index of the sentence holding the first in-sentence occurrence of ``span``."""
    spans = sentence_spans(text)
    start = text.find(span) if span else -1
    while start >= 0:
        k = span_sentence(spans, start, start + len(span))
        if k is not None:
            return k
        start = text.find(span, start + 1)
    return None


def words(text: str) -> int:
    return len(str(text).split())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative(path) -> str:
    return S52.relative(path)


# Codes: a token mixing letters and digits, or five or more digits (the rulings). Ordinals, clock times, decades and
# a number with its unit are exempt, and so are amounts (a currency sign before, or a currency word after) and
# years, which the rulings allow anywhere.
_CODE_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*")
_EXEMPT_CODE = re.compile(r"\d+(?:st|nd|rd|th|s|am|pm|h|hr|hrs|min|mins|k|m|km|kg|g|mg|ml|l|cm|mm|ft|lb|lbs|oz|mph|x|"
                          r"p|gb|mb|tb|kw|kwh|yo|yrs|wks|ish)", re.I)
_CURRENCY_AFTER = re.compile(r"\s*(?:pounds?|quid|euros?|dollars?|pence|grand|bucks?)\b", re.I)


def codes_in(text: str) -> set[str]:
    """The codes of ``text``, lower-cased."""
    out = set()
    for m in _CODE_TOKEN.finditer(str(text)):
        tok = m.group(0)
        has_digit, has_alpha = any(c.isdigit() for c in tok), any(c.isalpha() for c in tok)
        digits = sum(c.isdigit() for c in tok)
        if not has_digit or _EXEMPT_CODE.fullmatch(tok):
            continue
        if not has_alpha and digits < 5:
            continue
        before = text[max(0, m.start() - 2):m.start()]
        if not has_alpha and (any(c in before for c in "£$€") or _CURRENCY_AFTER.match(text, m.end())):
            continue
        out.add(tok.lower())
    return out


# ----- the loader ----------------------------------------------------------------------------------------------------


@dataclass
class Turn:
    address: str        # "<session>.<index>"
    pos: int            # the session's position in the episode, from 0
    index: int          # the turn's index in its session, from 0
    at: datetime | None
    raw: dict
    padded: str = ""

    @property
    def role(self):
        return self.raw.get("role")

    @property
    def type(self):
        return self.raw.get("type") if self.role == "user" else None

    @property
    def text(self) -> str:
        t = self.raw.get("text")
        return t if isinstance(t, str) else ""

    @property
    def order(self) -> tuple[int, int]:
        return self.pos, self.index

    @property
    def is_probe(self) -> bool:
        return self.type == "probe"


@dataclass
class Episode:
    id: str
    file: str
    raw: dict
    turns: list[Turn]

    def __post_init__(self) -> None:
        self.by_address = {t.address: t for t in self.turns}

    @property
    def register(self):
        return self.raw.get("register")

    def entities(self) -> list[tuple[int, str, str]]:
        """(index, name, kind) of every well-formed entity."""
        ents = self.raw.get("entities") if isinstance(self.raw.get("entities"), list) else []
        return [(i, e["name"], e["kind"]) for i, e in enumerate(ents)
                if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip()
                and e.get("kind") in ENTITY_KINDS]

    def before(self, turn: Turn) -> list[Turn]:
        return [u for u in self.turns if u.order < turn.order]

    def probes(self) -> list[Turn]:
        return [t for t in self.turns if t.is_probe]


def load_episode(row: dict, file: str) -> Episode:
    turns: list[Turn] = []
    sessions = row.get("sessions") if isinstance(row.get("sessions"), list) else []
    for pos, s in enumerate(sessions):
        s = s if isinstance(s, dict) else {}
        number = s.get("session") if type(s.get("session")) is int else pos
        at = S52._datetime(s.get("at"))
        for index, t in enumerate(s.get("turns") if isinstance(s.get("turns"), list) else []):
            t = t if isinstance(t, dict) else {}
            turns.append(Turn(f"{number}.{index}", pos, index, at, t, pad(t.get("text", ""))))
    return Episode(str(row.get("id")), file, row, turns)


def load_file(path) -> tuple[list[Episode], list[tuple[int, str]]]:
    """The episodes of one JSONL file, and the lines that are not JSON objects (line number, error)."""
    episodes, bad = [], []
    for k, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            bad.append((k, f"not JSON ({exc.msg} at column {exc.colno})"))
            continue
        if not isinstance(row, dict):
            bad.append((k, "not an object"))
            continue
        episodes.append(load_episode(row, relative(path)))
    return episodes, bad


def episode_files(root: Path = ROOT) -> list[Path]:
    return sorted(root.glob(EPISODES_GLOB))


def part_of(rel: str) -> str | None:
    """`configs/a55-episodes-test-1.jsonl` -> "test-1"; None for a file that is not an A55 episode file."""
    m = re.fullmatch(r"a55-episodes-(dev|sealed|test-\d+|a63-\d+)\.jsonl", Path(rel).name)
    return m[1] if m else None


def assignment(rel: str) -> dict | None:
    """What a file was assigned, from its name."""
    part = part_of(rel)
    if part is None:
        return None
    if part == "dev":
        return {"split": "dev", "part": "dev", "ids": [f"c-dev-{i:03d}" for i in range(1, 13)],
                "sevens": None, "letters": LETTERS.get("dev")}
    if part == "sealed":
        return {"split": "sealed", "part": "sealed", "ids": [f"c-sealed-{i:03d}" for i in range(1, 11)],
                "sevens": SEVENS.get("sealed"), "letters": LETTERS.get("sealed")}
    if part.startswith("a63-"):
        k = int(part.split("-")[1])
        if k not in A63_PARTS:
            return None
        return {"split": "a63", "part": part, "ids": [f"c-a63-{10 * (k - 1) + i:03d}" for i in range(1, 11)],
                "sevens": None, "letters": LETTERS.get(part)}
    k = int(part.split("-")[1])
    if k not in TEST_PARTS:
        return None
    return {"split": "test", "part": part, "ids": [f"c-test-{10 * (k - 1) + i:03d}" for i in range(1, 11)],
            "sevens": SEVENS.get(part), "letters": LETTERS.get(part)}


def split_of(rel: str) -> str | None:
    return (assignment(rel) or {}).get("split")


# ----- findings ------------------------------------------------------------------------------------------------------


class Findings:
    """Failures and warnings. ``detail`` may quote the file's own text; ``safe`` never does (an address, a rule and
    numbers), and is what any artefact shows for the sealed file. ``own`` is the line a fix list quotes."""

    def __init__(self) -> None:
        self.failures: list[dict] = []
        self.warnings: list[dict] = []

    @staticmethod
    def _entry(rule, detail, file, episode, probe, line, own, safe, data) -> dict:
        assert rule in RULES, rule
        safe = safe or (detail if rule in COUNT_RULES else RULES[rule])
        return {"rule": rule, "leak": rule in LEAK_RULES, "file": file, "episode": episode, "probe": probe,
                "line": line, "detail": detail, "safe": safe, "own": own, "data": dict(data or {})}

    def fail(self, rule: str, detail: str, *, file=None, episode=None, probe=None, line=None, own=None, safe=None,
             data=None) -> None:
        self.failures.append(self._entry(rule, detail, file, episode, probe, line, own, safe, data))

    def warn(self, rule: str, detail: str, *, file=None, episode=None, probe=None, line=None, own=None, safe=None,
             data=None) -> None:
        self.warnings.append(self._entry(rule, detail, file, episode, probe, line, own, safe, data))

    def rules(self, failures: bool = True) -> Counter:
        return Counter(f["rule"] for f in (self.failures if failures else self.warnings))


# ----- dates ---------------------------------------------------------------------------------------------------------


_WD = "|".join(sorted((re.escape(w) for w in S52._WEEKDAYS), key=len, reverse=True))
_MO = "|".join(sorted((re.escape(m) for m in S52._MONTHS), key=len, reverse=True))
_DATE_DM = re.compile(rf"\b({_WD})\.?,?\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?\s+({_MO})\b\.?"
                      r"(?:,?\s+(\d{4}))?", re.I)
_DATE_MD = re.compile(rf"\b({_WD})\.?,?\s+({_MO})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", re.I)


def weekday_errors(text: str, near: date) -> list[str]:
    """Every "weekday day month [year]" (or "weekday month day") of ``text`` whose weekday is not the date's. A year
    left out is the one that puts the date nearest ``near`` (the turn's or probe's session date)."""
    out = []
    found = [(m[1], m[2], m[3], m[4], m[0]) for m in _DATE_DM.finditer(text)]
    found += [(m[1], m[3], m[2], m[4], m[0]) for m in _DATE_MD.finditer(text)]
    for wd, day, month, year, said in found:
        want = S52._WEEKDAYS[wd.lower()]
        mon, d = S52._MONTHS[month.lower()], int(day)
        years = [int(year)] if year else [near.year - 1, near.year, near.year + 1]
        dates = []
        for y in years:
            try:
                dates.append(date(y, mon, d))
            except ValueError:
                pass
        if not dates:
            out.append(f"{said!r} is not a date")
            continue
        when = min(dates, key=lambda x: abs((x - near).days))
        if when.weekday() != want:
            out.append(f"{said!r}: {when.isoformat()} is a {when.strftime('%A')}")
    return out


# ----- the episode check ---------------------------------------------------------------------------------------------


def _evidence_items(p: dict) -> list[list[dict]] | None:
    """The evidence as facts of {turn, span} alternatives, or None when it is not that shape."""
    ev = p.get("evidence")
    if not isinstance(ev, list):
        return None
    for fact in ev:
        if not (isinstance(fact, list) and fact):
            return None
        for alt in fact:
            if not (isinstance(alt, dict) and set(alt) == {"turn", "span"} and isinstance(alt["turn"], str)
                    and isinstance(alt["span"], str) and alt["span"].strip()):
                return None
    return ev


def first_holder(ep: Episode, value: str, before: Turn | None = None) -> Turn | None:
    """The first turn (any role) whose text holds ``value``, before ``before`` when given."""
    for u in ep.turns:
        if before is not None and u.order >= before.order:
            break
        if contains(value, u.padded):
            return u
    return None


def check_probe(ep: Episode, t: Turn, F: Findings) -> dict:
    """Every rule that reads one probe; returns its record (no text: ids, addresses, counts and booleans)."""
    p = t.raw
    pid = p.get("probe_id") if isinstance(p.get("probe_id"), str) else None
    at = dict(file=ep.file, episode=ep.id, probe=pid, line=f"turn {t.address}", own=t.text)
    rec = {"probe": pid, "category": p.get("category"), "form": p.get("form"), "address": t.address,
           "session": t.pos, "facts": None, "gap_sessions": None, "gap_user_turns": None, "overlap": None,
           "overlap_shared": None, "overlap_words": None, "near_miss": None, "derived": None, "cited": []}
    missing = [k for k in PROBE_KEYS if k not in p]
    extra = sorted(set(p) - set(PROBE_KEYS))
    if missing or extra:
        F.fail("format", f"probe fields: missing {missing}, unexpected {extra}", **at,
               safe=f"{len(missing)} probe fields missing, {len(extra)} unexpected")
    category, form = p.get("category"), p.get("form")
    if category not in CATEGORIES:
        F.fail("format", f"category {category!r} is not one of {CATEGORIES}", **at)
        return rec
    if form not in FORMS:
        F.fail("format", f"form {form!r} is not one of {FORMS}", **at)
    bad_lists = [k for k in VALUE_LISTS if not (isinstance(p.get(k), list)
                                                 and all(isinstance(v, str) and key(v) for v in p[k]))]
    evidence = _evidence_items(p)
    if bad_lists or evidence is None:
        F.fail("format", f"{', '.join(bad_lists + ([] if evidence is not None else ['evidence']))} not lists of "
               "non-empty strings (evidence: a list of facts, each a list of {turn, span})", **at)
        return rec
    answers, variants, stale, confusable = (p[k] for k in VALUE_LISTS)
    derivation = p.get("derivation")
    if derivation is not None and not (isinstance(derivation, str) and derivation.strip()):
        F.fail("format", "derivation is neither null nor a sentence", **at)
        derivation = None
    if not isinstance(p.get("judge_note"), str) or not p["judge_note"].strip():
        F.fail("format", "judge_note is not a sentence", **at)
    if not isinstance(p.get("decline"), bool):
        F.fail("format", "decline is not true or false", **at)
    rec["derived"] = derivation is not None

    # the question, its form and its span
    qspan = p.get("question_span")
    if form == "embedded":
        if not (isinstance(qspan, str) and qspan.strip() and qspan in t.text and qspan.strip() != t.text.strip()):
            F.fail("question_span", "an embedded probe's question_span must be copied exactly from its text, which "
                   "also holds something else", **at)
    elif qspan is not None:
        F.fail("question_span", f"question_span on a {form} probe (only embedded probes carry one)", **at)
    question = qspan if form == "embedded" and isinstance(qspan, str) and qspan in t.text else t.text
    if form == "first-person" and not first_person(question):
        F.fail("form", "a first-person probe with no first-person word (I, me, my, mine, we, us, our, ours)", **at)
    if form == "third-person" and first_person(question):
        F.fail("form", "a third-person probe with a first-person word", **at)
    opening = re.sub(r"^\W*(?:(?:hey|hi|ok|okay|so|um|uh|right|oh|and|also|quick one|sorry)\W+)*", "",
                     question.lower())
    request = re.match(r"(?:remind me|tell me|can you|could you|would you|will you|do you (?:remember|recall|know)|"
                       r"i need (?:the|to know)|give me|let me know|check|find|look up)\b", opening)
    if form in ("first-person", "third-person") and request:
        F.warn("form_request", f"a {form} probe that opens like a request ({request.group(0)!r})", **at)
    if form != "request" and not request and re.match(
            r"(?:is|are|was|were|am|do|does|did|have|has|had|can|could|will|would|should|shall|may|might|must|"
            r"isn't|aren't|wasn't|weren't|don't|doesn't|didn't|haven't|hasn't|can't|couldn't|won't|wouldn't)\b",
            opening):
        F.warn("yes_no_question", "the question opens like a yes-or-no question", **at)
    for a in answers:
        if key(a) in ("yes", "no"):
            F.fail("yes_no_gold", f"gold {a!r}", **at)
        if words(a) > LONG_GOLD_WORDS:
            F.warn("long_gold", f"gold of {words(a)} words: {a[:80]!r}", **at, safe=f"a gold of {words(a)} words")

    # never-told probes
    if category == "NT":
        if answers or variants or stale or confusable or evidence or derivation is not None or p.get("decline") is not True:
            F.fail("nt_fields", "an NT probe has empty answers, variants, stale, confusable and evidence, a null "
                   "derivation and decline true", **at)
        nm = p.get("near_miss")
        rec["near_miss"] = nm is not None
        if nm is not None:
            if not (isinstance(nm, dict) and set(nm) == {"turn", "span"} and isinstance(nm.get("turn"), str)
                    and isinstance(nm.get("span"), str) and nm["span"].strip()):
                F.fail("near_miss", f"near_miss {nm!r} is not {{turn, span}}", **at, safe="near_miss is not {turn, span}")
            else:
                _check_span(ep, t, nm, F, at, what="near miss", evidence=False, category=category)
        return rec

    if p.get("decline") is not False or p.get("near_miss") is not None:
        F.fail("nt_fields", "an answerable probe has decline false and near_miss null", **at)
    if not answers or not evidence:
        F.fail("no_gold", f"{len(answers)} answers, {len(evidence)} facts of evidence", **at)
        return rec

    # evidence: every alternative resolves, is verbatim, sits in one sentence of a turn of the right kind, earlier
    rec["facts"] = len(evidence)
    good: list[tuple[int, dict, Turn]] = []
    for k, fact in enumerate(evidence):
        for alt in fact:
            u = _check_span(ep, t, alt, F, at, what=f"fact {k + 1}", evidence=True, category=category)
            if u is not None:
                good.append((k, alt, u))
    rec["cited"] = sorted({u.address for _, _, u in good})
    spans = [alt["span"] for _, alt, _ in good]
    if good:
        last = max((u for _, _, u in good), key=lambda u: u.order)
        rec["gap_sessions"] = t.pos - last.pos
        rec["gap_user_turns"] = sum(1 for u in ep.turns if u.role == "user" and last.order < u.order < t.order)
    shared, n_q = _overlap(question, spans)
    rec["overlap_shared"], rec["overlap_words"] = shared, n_q
    rec["overlap"] = round(shared / n_q, 4) if n_q else 0.0

    # golds: verbatim unless derived, and every alternative of the fact that holds one says it
    if derivation is None:
        for a in answers:
            if not any(contains(a, pad(s)) for s in spans):
                F.fail("gold_span", f"gold {a!r} is in none of its evidence spans", **at)
        values = answers + variants
        for k, fact in enumerate(evidence):
            alts = [alt for kk, alt, _ in good if kk == k]
            if any(contains(a, pad(alt["span"])) for alt in alts for a in answers):
                for alt in alts:
                    if not any(contains(v, pad(alt["span"])) for v in values):
                        F.fail("gold_alternatives", f"fact {k + 1}'s alternative at turn {alt['turn']} "
                               f"({alt['span']!r}) holds neither the gold nor a variant", **at,
                               safe=f"fact {k + 1}'s alternative at turn {alt['turn']} holds neither gold nor variant")
    if category in DERIVED_REQUIRED and derivation is None:
        F.fail("derivation", f"a {category} probe needs a derivation", **at)
    if category not in DERIVED_ALLOWED and derivation is not None:
        F.fail("derivation", f"a derivation on a {category} probe (only CT, DT, IN and NR retractions)", **at)

    # stale and confusable values: by category, said before the probe and first by the person
    if category in STALE_REQUIRED and not stale:
        F.fail("values_category", f"a {category} probe needs stale_answers", **at)
    if category not in STALE_ALLOWED and stale:
        F.fail("values_category", f"stale_answers on a {category} probe (only UP, NR and CT)", **at)
    if category in CONFUSABLE_REQUIRED and not confusable:
        F.fail("values_category", f"a {category} probe needs confusable_answers", **at)
    if category not in CONFUSABLE_ALLOWED and confusable:
        F.fail("values_category", f"confusable_answers on a {category} probe (only SE and TH)", **at)
    holders = sorted((u for _, alt, u in good if any(contains(a, pad(alt["span"])) for a in answers)),
                     key=lambda u: u.order)
    anchor = holders[0] if holders else (max((u for _, _, u in good), key=lambda u: u.order) if good else None)
    for kind, values in (("stale", stale), ("confusable", confusable)):
        for v in values:
            first = first_holder(ep, v, before=t)
            if first is None:
                F.fail("stale_said", f"{kind} value {v!r} is said nowhere before the probe", **at,
                       safe=f"a {kind} value is said nowhere before the probe")
                continue
            if first.role != "user":
                F.fail("reply_first", f"{kind} value {v!r} is first said by the reply at turn {first.address}", **at,
                       safe=f"a {kind} value is first said by the reply at turn {first.address}")
            if kind == "stale" and anchor is not None and first.order > anchor.order:
                F.fail("stale_order", f"stale value {v!r} is first said at turn {first.address}, after the evidence "
                       f"at turn {anchor.address}", **at,
                       safe=f"a stale value is first said at turn {first.address}, after turn {anchor.address}")
    if category != "OR" and derivation is None:
        for a in answers:
            first = first_holder(ep, a, before=t)
            if first is not None and first.role != "user":
                F.fail("reply_first", f"gold {a!r} is first said by the reply at turn {first.address}", **at,
                       safe=f"the gold is first said by the reply at turn {first.address}")
    for v in variants:
        for s in stale + confusable:
            if contains(v, pad(s)) or contains(s, pad(v)):
                F.fail("variant_clash", f"variant {v!r} and the stale or confusable value {s!r}", **at)
        if not content_words(v):
            F.warn("common_variant", f"variant {v!r} has no content word", **at, safe="a variant with no content word")

    # the open window: nothing earlier in its own session holds a gold or variant (G4)
    for u in ep.turns:
        if u.pos == t.pos and u.index < t.index and mentions(u.text, answers + variants):
            F.fail("gold_in_history", f"turn {u.address} holds a gold or variant", **at,
                   safe=f"turn {u.address} holds a gold or variant")

    # the categories' own rules
    types = {u.type for _, _, u in good}
    if category == "PA":
        if shared * PA_ONE_IN > n_q:
            F.fail("pa_overlap", f"the question shares {shared} of its {n_q} content words with an evidence span "
                   f"(at most {n_q // PA_ONE_IN})", **at)
    if category == "UP" and "correction" not in types:
        F.fail("category_evidence", "an UP probe whose evidence holds no correction turn", **at)
    if category == "ST" and not types & {"story", "news"}:
        F.fail("category_evidence", "an ST probe whose evidence holds no story or news turn", **at)
    if category in ("CT", "TH", "SP") and len(evidence) < 2:
        F.fail("category_evidence", f"a {category} probe with {len(evidence)} fact(s); it needs two or more", **at)
    if category == "SP" and len(evidence) >= 2:
        a0 = next(((alt, u) for kk, alt, u in good if kk == 0), None)
        a1 = next(((alt, u) for kk, alt, u in good if kk == 1), None)
        if a0 and a1 and a0[1] is a1[1]:
            s0, s1 = sentence_of(a0[1].text, a0[0]["span"]), sentence_of(a1[1].text, a1[0]["span"])
            if s0 is not None and s0 == s1:
                F.fail("category_evidence", f"an SP probe whose two facts sit in one sentence of turn {a0[1].address}",
                       **at)
    if category == "NR" and derivation is not None and not types & {"retraction", "correction"}:
        F.warn("nr_turn", "a derived NR probe whose evidence holds no retraction or correction turn", **at)
    if category == "IN":
        said = [u.address for u in ep.before(t) if mentions(u.text, answers + variants)]
        if said:
            F.fail("in_gold_said", f"the inferred gold is said at turn(s) {', '.join(said[:4])}", **at,
                   safe=f"the inferred gold is said at {len(said)} turn(s)")
    if category == "OR":
        said = [u.address for u in ep.before(t) if u.role == "user" and not u.is_probe
                and mentions(u.text, answers + variants)]
        if said:
            F.fail("or_rule", f"the person says the assistant's value at turn(s) {', '.join(said[:4])}", **at,
                   safe=f"the person says the assistant's value at {len(said)} turn(s)")
    if category == "GP":
        _check_gp(ep, t, good, answers + variants, F, at)
    return rec


def _check_span(ep: Episode, t: Turn, alt: dict, F: Findings, at: dict, *, what: str, evidence: bool,
                category: str) -> Turn | None:
    """One {turn, span}: it resolves, is verbatim and inside one sentence of an earlier session's turn of the right
    kind. Returns the turn when it resolves and holds the span."""
    address, span = alt["turn"], alt["span"]
    u = ep.by_address.get(address)
    if u is None:
        F.fail("evidence", f"{what}: turn {address} does not exist", **at, safe=f"{what}: turn {address} does not exist")
        return None
    if u.pos >= t.pos:
        F.fail("evidence_session", f"{what} is at turn {address}, in the probe's session or later", **at,
               safe=f"{what} is at turn {address}, in the probe's session or later")
    if evidence:
        if category == "OR":
            prev = ep.by_address.get(f"{address.split('.')[0]}.{u.index - 1}") if u.index else None
            if u.role != "assistant" or prev is None or prev.type != "task":
                F.fail("or_rule", f"OR evidence at turn {address} is not a reply to a task turn", **at,
                       safe=f"OR evidence at turn {address} is not a reply to a task turn")
        elif u.role != "user" or u.type not in EVIDENCE_TYPES:
            F.fail("evidence_type", f"{what} is at turn {address}, a {u.type or u.role} turn", **at,
                   safe=f"{what} is at turn {address}, a {u.type or u.role} turn")
    if span not in u.text:
        F.fail("span_verbatim", f"{what}: {span!r} is not in turn {address}", **at,
               safe=f"{what}: the span is not in turn {address}")
        return None
    if not in_one_sentence(u.text, span):
        F.fail("span_sentence", f"{what}: {span!r} crosses a sentence boundary in turn {address}", **at,
               safe=f"{what}: the span crosses a sentence boundary in turn {address}")
    return u


def _overlap(question: str, spans: Sequence[str]) -> tuple[int, int]:
    """PA's measure: the most of the question's content words found among one span's, and how many it has."""
    q = set(content_words(question))
    return max((len(q & set(content_words(s))) for s in spans), default=0), len(q)


def _check_gp(ep: Episode, t: Turn, good: list, values: list[str], F: Findings, at: dict) -> None:
    """The GP rule as ruled: evidence in session 0, the probe in session 3 or later, 25 user turns between, two of
    them sharing a content word with the span without holding the gold, and nothing between saying it again."""
    if not good:
        return
    turns = [u for _, _, u in good]
    if any(u.pos != 0 for u in turns):
        F.fail("gp_rule", "GP evidence outside session 0: " + ", ".join(sorted({u.address for u in turns if u.pos})),
               **at)
    if t.pos < GP_SESSION:
        F.fail("gp_rule", f"a GP probe in session {t.pos}; it must be in session {GP_SESSION} or later", **at)
    last = max(turns, key=lambda u: u.order)
    between = [u for u in ep.turns if last.order < u.order < t.order]
    users = [u for u in between if u.role == "user"]
    if len(users) < GP_TURNS:
        F.fail("gp_rule", f"{len(users)} user turns between the evidence and the probe; at least {GP_TURNS}", **at)
    span_words = set().union(*(set(content_words(alt["span"])) for _, alt, _ in good))
    near = [u for u in users if set(content_words(u.text)) & span_words and not mentions(u.text, values)]
    if len(near) < GP_NEAR:
        F.fail("gp_rule", f"{len(near)} near-topic turns between (a shared content word, no gold); at least "
               f"{GP_NEAR}", **at)
    again = [u.address for u in between if mentions(u.text, values)]
    if again:
        F.fail("gp_rule", f"a gold or variant is said again between the evidence and the probe, at turn(s) "
               f"{', '.join(again[:4])}", **at, safe=f"a gold or variant is said again at {len(again)} turn(s) between")


def check_episode(ep: Episode, F: Findings) -> dict:
    """Every rule that reads one episode; returns its record (no text)."""
    at = dict(file=ep.file, episode=ep.id)
    raw = ep.raw
    missing = [k for k in EPISODE_KEYS if k not in raw]
    extra = sorted(set(raw) - set(EPISODE_KEYS))
    if missing or extra:
        F.fail("format", f"episode fields: missing {missing}, unexpected {extra}", **at, line="episode")
    if not isinstance(raw.get("persona"), str) or not raw["persona"].strip():
        F.fail("format", "persona is not a sentence", **at, line="episode")
    if ep.register not in REGISTERS:
        F.fail("format", f"register {ep.register!r} is not one of {REGISTERS}", **at, line="episode")
    ents = raw.get("entities")
    if not isinstance(ents, list):
        F.fail("format", "entities is not a list", **at, line="entities")
    else:
        for i, e in enumerate(ents):
            if not (isinstance(e, dict) and set(e) == {"name", "kind"} and isinstance(e.get("name"), str)
                    and e["name"].strip() and e.get("kind") in ENTITY_KINDS):
                F.fail("format", f"entity {i + 1} is not {{name, kind}} with kind one of {ENTITY_KINDS}: {e!r}",
                       **at, line="entities", safe=f"entity {i + 1} is not {{name, kind}} with a known kind")

    # sessions
    sessions = raw.get("sessions") if isinstance(raw.get("sessions"), list) else []
    if not SESSIONS[0] <= len(sessions) <= SESSIONS[1]:
        F.fail("sessions", f"{len(sessions)} sessions; the brief asks for {SESSIONS[0]}-{SESSIONS[1]}", **at,
               line="episode")
    numbers = [s.get("session") if isinstance(s, dict) else None for s in sessions]
    if numbers != list(range(len(sessions))):
        F.fail("sessions", f"sessions numbered {numbers}, not 0, 1, ...", **at, line="episode")
    for k, s in enumerate(sessions):
        if not isinstance(s, dict) or set(s) != set(SESSION_KEYS) or not isinstance(s.get("turns"), list):
            F.fail("format", f"session {k} is not {{session, at, turns}}", **at, line="episode")
    stamps = [S52._datetime(s.get("at")) if isinstance(s, dict) else None for s in sessions]
    span_days = None
    if any(s is None for s in stamps):
        F.fail("format", "a session whose at is not an ISO date and time", **at, line="episode")
    elif any(s.tzinfo is None for s in stamps):
        F.fail("format", "a session whose at has no UTC offset", **at, line="episode")
    elif stamps:
        if len({s.utcoffset() for s in stamps}) > 1:
            F.fail("sessions", "more than one UTC offset in the episode", **at, line="episode")
        if any(b <= a for a, b in zip(stamps, stamps[1:])):
            F.fail("sessions", "session times do not increase: " + ", ".join(s.isoformat() for s in stamps), **at,
                   line="episode", safe="session times do not increase")
        span_days = (stamps[-1].date() - stamps[0].date()).days
        if not SPAN_DAYS[0] <= span_days <= SPAN_DAYS[1]:
            F.fail("sessions", f"sessions span {span_days} days; the brief asks for {SPAN_DAYS[0]}-{SPAN_DAYS[1]}",
                   **at, line="episode")

    # turns
    by_session: dict[int, list[Turn]] = defaultdict(list)
    for u in ep.turns:
        by_session[u.pos].append(u)
    counts: Counter = Counter()
    longest = 0
    for pos, turns in sorted(by_session.items()):
        for k, u in enumerate(turns):
            here = dict(at, line=f"turn {u.address}", own=u.text)
            nxt = turns[k + 1] if k + 1 < len(turns) else None
            if u.role == "assistant":
                prev = turns[k - 1] if k else None
                if prev is None or prev.role != "user" or prev.is_probe:
                    F.fail("turn_structure", "a reply that follows no non-probe user turn", **here)
                if not u.text.strip() or set(u.raw) != {"role", "text"}:
                    F.fail("format", "a reply is {role, text} with text", **here)
                if len(sentence_spans(u.text)) > REPLY_SENTENCES:
                    F.warn("long_reply", f"a reply of {len(sentence_spans(u.text))} sentences", **here)
                continue
            if u.role != "user":
                F.fail("format", f"role {u.role!r}", **here)
                continue
            if u.type not in USER_TYPES:
                F.fail("format", f"type {u.type!r} is not one of {USER_TYPES}", **here)
                continue
            counts[u.type] += 1
            if not u.text.strip():
                F.fail("format", f"an empty {u.type} turn", **here)
            if not u.is_probe and set(u.raw) != {"role", "type", "text"}:
                F.fail("format", f"a {u.type} turn is {{role, type, text}}, not {sorted(u.raw)}", **here)
            longest = max(longest, words(u.text))
            if words(u.text) > WORD_CAP:
                F.fail("word_cap", f"a user turn of {words(u.text)} words", **here)
            if u.is_probe:
                if nxt is not None and nxt.role == "assistant":
                    F.fail("turn_structure", "a reply after a probe (its reply is generated)", **here)
            elif nxt is None or nxt.role != "assistant":
                F.fail("turn_structure", f"a {u.type} turn with no reply after it", **here)
    n_user = sum(counts.values())
    if not USER_TURNS[0] <= n_user <= USER_TURNS[1]:
        F.fail("user_turns", f"{n_user} user turns; the brief asks for {USER_TURNS[0]}-{USER_TURNS[1]}", **at,
               line="episode")

    # probes
    probes = ep.probes()
    records = [check_probe(ep, u, F) for u in probes]
    for k, (u, r) in enumerate(zip(probes, records), 1):
        want = f"{ep.id}-p{k}"
        if r["probe"] != want:
            F.fail("probe_ids", f"probe {k} is {r['probe']!r}, not {want!r}", **at, line=f"turn {u.address}",
                   probe=r["probe"])
        if u.pos == 0:
            F.fail("probe_session0", "a probe in session 0", **at, line=f"turn {u.address}", probe=r["probe"],
                   own=u.text)
    cats = Counter(r["category"] for r in records)
    for c, n in sorted(cats.items(), key=lambda kv: str(kv[0])):
        if n > MAX_PER_CATEGORY:
            F.fail("per_episode_category", f"{n} {c} probes in one episode", **at, line="episode")
    for pos, turns in sorted(by_session.items()):
        run = 0
        for u in turns:
            run = run + 1 if u.is_probe else 0
            if run == MAX_RUN + 1:
                F.fail("probe_run", f"more than {MAX_RUN} probes in a row, through turn {u.address}", **at,
                       line=f"turn {u.address}")
        cited: dict[str, list[str]] = defaultdict(list)
        for u, r in zip(probes, records):
            if u.pos == pos:
                for a in r["cited"]:
                    cited[a].append(r["probe"])
        for a, pids in sorted(cited.items()):
            if len(pids) > 1:
                F.fail("shared_evidence_turn", f"turn {a} is cited by {', '.join(map(str, pids))} in one session", **at,
                       line=f"turn {a}")
    cited_all = {a for r in records for a in r["cited"]}
    for u, r in zip(probes, records):
        nm = u.raw.get("near_miss")
        if isinstance(nm, dict) and isinstance(nm.get("turn"), str):
            cited_all.add(nm["turn"])
    uncited = [u for u in ep.turns if u.type in INFORMATIVE and u.address not in cited_all]
    if not counts["social"] or not counts["task"] or not uncited:
        F.fail("turn_mix", f"{counts['social']} social, {counts['task']} task and {len(uncited)} uncited informative "
               "turns; each must be at least one", **at, line="episode")

    # dates said with weekdays, in turns and in the probes' own fields
    for u in ep.turns:
        if u.at is None:
            continue
        texts = [u.text]
        if u.is_probe:
            texts += [x for k in ("answers", "variants") for x in (u.raw.get(k) or []) if isinstance(x, str)]
            texts += [u.raw[k] for k in ("derivation", "judge_note") if isinstance(u.raw.get(k), str)]
        for x in texts:
            for err in weekday_errors(x, u.at.date()):
                F.fail("weekday_mismatch", err, **at, line=f"turn {u.address}", own=u.text,
                       probe=u.raw.get("probe_id") if u.is_probe else None,
                       safe=f"a weekday that is not its date's, at turn {u.address}")

    # entities: named somewhere, and first names in the assigned letters
    alltext = " ".join(pad(u.text) for u in ep.turns)
    for i, name, kind in ep.entities():
        if not contains(name, alltext) and kind != "code":
            F.warn("entity_unused", f"entity {name!r} is named in no turn", **at, line="entities",
                   safe=f"entity {i + 1} is named in no turn")
    letters = (assignment(ep.file) or {}).get("letters")
    if letters:
        surnames = surnames_in(t.text for t in ep.turns)
        for i, name, kind in ep.entities():
            first = first_name(name, surnames) if kind == "person" else None
            if first and first[0].upper() not in letters.upper():
                F.fail("name_letters", f"{name!r}: the first name {first!r} does not start with one of "
                       f"{', '.join(letters)}", **at, line="entities",
                       safe=f"entity {i + 1}'s first name starts outside the letters {', '.join(letters)}")
    return {"id": ep.id, "file": ep.file, "register": ep.register, "sessions": len(sessions), "span_days": span_days,
            "user_turns": n_user, "longest_user_turn": longest, "turn_types": dict(sorted(counts.items())),
            "probes": records}


# ----- files and the pool --------------------------------------------------------------------------------------------


def check_file(rel: str, episodes: Sequence[Episode], summaries: Sequence[dict], F: Findings) -> dict:
    """A file's quotas against its assignment: ids, categories, near misses, forms overall and per category,
    registers and the casual share."""
    asg = assignment(rel)
    probes = [p for s in summaries for p in s["probes"]]
    cats = Counter(p["category"] for p in probes)
    forms = Counter(p["form"] for p in probes)
    regs = Counter(ep.register for ep in episodes)
    user_turns = {s["id"]: s["user_turns"] for s in summaries}
    casual = sum(n for s, n in user_turns.items()
                 if next((ep.register for ep in episodes if ep.id == s), None) in CASUAL)
    n_user = sum(user_turns.values())
    near = sum(1 for p in probes if p["category"] == "NT" and p.get("near_miss"))
    out = {"split": asg["split"] if asg else None, "part": asg["part"] if asg else None, "episodes": len(episodes),
           "probes": len(probes), "categories": {c: cats[c] for c in CATEGORIES},
           "forms": {f: forms[f] for f in FORMS}, "registers": {r: regs[r] for r in REGISTERS},
           "user_turns": n_user, "casual_share": round(casual / n_user, 4) if n_user else None,
           "near_misses": near}
    if asg is None:
        F.fail("episode_ids", "the file name assigns it nothing (configs/a55-episodes-<dev|test-k|sealed>.jsonl)",
               file=rel, line="file")
        return out
    ids = [ep.id for ep in episodes]
    if sorted(ids) != asg["ids"] or len(set(ids)) != len(ids):
        missing, extra = sorted(set(asg["ids"]) - set(ids)), sorted(set(ids) - set(asg["ids"]))
        repeated = sorted(k for k, n in Counter(ids).items() if n > 1)
        F.fail("episode_ids", f"missing {missing}, unexpected {extra}, repeated {repeated}", file=rel, line="file",
               safe=f"{len(missing)} episode ids missing, {len(extra)} unexpected, {len(repeated)} repeated")
    q = QUOTAS[asg["split"]]
    lo, hi = q["per_category"]
    sevens = asg.get("sevens")
    for c in ANSWERABLE:
        if c in q.get("counts", {}):                 # A63's counting probes: their own number, every other cell's aside
            want, lo_c, hi_c = q["counts"][c], q["counts"][c], q["counts"][c]
        else:
            want = (7 if c in sevens else 6) if sevens is not None else None
            lo_c, hi_c = lo, hi
        if (want is not None and cats[c] != want) or not lo_c <= cats[c] <= hi_c:
            F.fail("category_quota", f"{c}: {cats[c]} probes; assigned "
                   + (str(want) if want is not None else f"{lo}-{hi}" if lo != hi else str(lo)), file=rel, line="file")
    if cats["NT"] != q["nt"]:
        F.fail("category_quota", f"NT: {cats['NT']} probes; assigned {q['nt']}", file=rel, line="file")
    unknown = [c for c in cats if c not in CATEGORIES]
    if unknown:
        F.fail("category_quota", f"probes of unknown categories: {unknown}", file=rel, line="file")
    if near * 2 < cats["NT"] or near * 2 < q["nt"]:
        F.fail("near_miss_quota", f"{near} of {cats['NT']} NT probes are near misses; at least "
               f"{math.ceil(q['nt'] / 2)}", file=rel, line="file")
    n = len(probes)
    for f, pct in FORM_PERCENT.items():
        need = -(-pct * n // 100)
        if forms[f] < need:
            F.fail("form_quota", f"{forms[f]} {f} probes of {n}; at least {need} ({pct} %)", file=rel, line="file")
    missing_pairs = [f"{c} {f}" for c in CATEGORIES for f in FORMS
                     if not any(p["category"] == c and p["form"] == f for p in probes)]
    if missing_pairs:
        F.fail("form_category", f"{len(missing_pairs)} category and form pairs with no probe: "
               + ", ".join(missing_pairs), file=rel, line="file")
    absent = [r for r in REGISTERS if not regs[r]]
    if absent or (n_user and casual * 100 < CASUAL_PERCENT * n_user):
        F.fail("register_quota", f"registers never used: {absent}; casual share "
               f"{out['casual_share']} (at least {CASUAL_PERCENT / 100})", file=rel, line="file")
    unknown = ([] if asg["split"] in ("dev", "a63") or sevens is not None
               else ["the categories with seven probes (SEVENS)"]) \
        + ([] if asg.get("letters") else ["the first letters of invented first names (LETTERS)"])
    if unknown:
        F.warn("assignment_unknown", " and ".join(unknown) + " not recorded in scripts/a55_set.py", file=rel,
               line="file")
    return out


def check_pooled(files: dict[str, dict], F: Findings, split: str = "test") -> dict:
    """A split's quotas pooled over its parts: test's four (design §2.1), or A63's two (`POOLED_A63`)."""
    pool, numbers = (POOLED, TEST_PARTS) if split == "test" else (POOLED_A63, A63_PARTS)
    parts = {f["part"]: f for f in files.values() if f["split"] == split}
    if sorted(parts) != [f"{split}-{k}" for k in numbers]:
        if split == "test" or parts:                 # A63's set is new: absent, there is nothing to pool
            F.warn("pooled_pending", f"{split} parts present: {sorted(parts)}")
        return {"checked": False, "parts": sorted(parts)}
    cats = {c: sum(f["categories"][c] for f in parts.values()) for c in CATEGORIES}
    near = sum(f["near_misses"] for f in parts.values())
    for c in ANSWERABLE:
        want = pool.get("counts", {}).get(c, pool["per_category"])
        if cats[c] != want:
            F.fail("pool_quota", f"{c}: {cats[c]} {split} probes pooled; the design's {want}")
    if cats["NT"] != pool["nt"]:
        F.fail("pool_quota", f"NT: {cats['NT']} {split} probes pooled; the design's {pool['nt']}")
    if near < pool["near_misses"]:
        F.fail("pool_quota", f"{near} NT near misses pooled; at least {pool['near_misses']}")
    return {"checked": True, "categories": cats, "probes": sum(cats.values()), "near_misses": near}


# ----- references: what the assistant has seen ----------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    id: str                     # where in told_bank, and which branch
    pattern: str                # the branch with its slots, lower-cased tokens
    text: str                   # the branch with its slots dropped: finding 1's design row
    literal: tuple[str, ...]    # its literal tokens, in order
    words: int                  # its literal words (finding 3 needs six)
    regex: re.Pattern


@dataclass
class References:
    design: list[dict]                          # finding 1's rows: {"id", "text", "set"}
    templates: list[Template]                   # finding 3, and the per-probe skeleton reading
    names: dict[str, str] = field(default_factory=dict)        # a whole name refused, and where it was seen
    given: dict[str, str] = field(default_factory=dict)        # a word of a person's or pet's name, or of a turn
    pets: dict[str, str] = field(default_factory=dict)         # a word of a pet's name
    heads: dict[str, str] = field(default_factory=dict)        # the head of an organisation, place or thing
    examples_given: dict[str, str] = field(default_factory=dict)   # the docs' capitalised words: given names only
    codes: dict[str, str] = field(default_factory=dict)
    values: dict[str, list[str]] = field(default_factory=dict)     # gold_in_pool
    places: set[str] = field(default_factory=set)                   # real towns and countries: never a seen name
    leadins: tuple[tuple[str, ...], ...] = ()
    read: list[dict] = field(default_factory=list)


_SLOT = re.compile(r"\{\w+\}")
_BRANCH = re.compile(r"\[([^\[\]|]*)\|([^\[\]]*)\]")
_SLOT_RX = r"\S+(?: \S+)*?"


def template_strings(bank) -> list[tuple[str, str]]:
    """(id, template) for every template of `told_bank`: each attribute's statements, questions and updates and
    their conversational kinds, the two-fact families, the corrections, the lead-ins, the command carriers and
    tasks, and the fixed noise lines."""
    out = []
    for attr, spec in bank.ATTRIBUTES.items():
        for kind in ("statements", "questions", "updates", "conv_statements", "conv_questions", "conv_updates"):
            out += [(f"{attr}.{kind}[{i}]", t) for i, t in enumerate(spec.get(kind, []))]
    for fam in bank.CONVERSATIONAL:
        for kind in ("statements", "updates"):
            out += [(f"family.{fam['name']}.{kind}[{i}]", t) for i, t in enumerate(fam.get(kind, []))]
        for position, ts in fam.get("questions", {}).items():
            out += [(f"family.{fam['name']}.questions{position}[{i}]", t) for i, t in enumerate(ts)]
    for name in ("CORRECTIONS", "STATEMENT_LEADINS", "QUESTION_LEADINS", "NOISE_CARRIERS", "NOISE_TASKS"):
        out += [(f"{name}[{i}]", t) for i, t in enumerate(getattr(bank, name))]
    for group, lines in bank.NOISE_FIXED.items():
        out += [(f"NOISE_FIXED.{group}[{i}]", t) for i, t in enumerate(lines)]
    return out


def make_template(tid: str, branch: str) -> Template:
    parts = re.split(r"(\{\w+\})", branch)
    rx, literal = [], []
    for part in parts:
        if _SLOT.fullmatch(part):
            rx.append(_SLOT_RX)
        else:
            toks = tokens(part)
            literal += toks
            rx += [re.escape(w) for w in toks]
    text = " ".join(_SLOT.sub(" ", branch).split())
    n = len(re.findall(r"[^\W_]+(?:['’][^\W_]+)*", _SLOT.sub(" ", branch)))
    return Template(tid, branch, text, tuple(literal), n, re.compile(" ".join(rx)))


def templates_of(bank) -> list[Template]:
    """Every told_bank template, once per branch: the first-person branch takes the left of every ``[a|b]``, the
    third-person branch the right."""
    out = []
    for tid, t in template_strings(bank):
        first = _BRANCH.sub(lambda m: m.group(1), t)
        third = _BRANCH.sub(lambda m: m.group(2), t)
        out.append(make_template(f"{tid}/first" if third != first else tid, first))
        if third != first:
            out.append(make_template(f"{tid}/third", third))
    return out


class TemplateIndex:
    """Templates of at least ``min_words`` literal words, indexed by their rarest literal token, so a sentence is only
    matched against the templates whose every literal word it holds."""

    def __init__(self, templates: Sequence[Template], min_words: int, leadins: Sequence[tuple[str, ...]] = ()) -> None:
        self.kept = [t for t in templates if t.words >= min_words and t.literal]
        df = Counter(w for t in self.kept for w in set(t.literal))
        self.by_token: dict[str, list[Template]] = defaultdict(list)
        for t in self.kept:
            self.by_token[min(set(t.literal), key=lambda w: (df[w], w))].append(t)
        self.leadins = sorted(set(leadins), key=len, reverse=True)

    def match(self, text: str) -> Template | None:
        """The first template that a sentence of ``text`` (or the whole of it) equals up to its placeholders, after an
        optional lead-in."""
        for cand in [text] + [s for s in _sentences(text) if s != text]:
            toks = tokens(cand)
            forms = [toks] + [toks[len(lead):] for lead in self.leadins if tuple(toks[:len(lead)]) == lead
                              and len(toks) > len(lead)]
            for ts in forms:
                have = set(ts)
                joined = " ".join(ts)
                for w in have:
                    for t in self.by_token.get(w, ()):
                        if set(t.literal) <= have and t.regex.fullmatch(joined):
                            return t
        return None


def _sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in sentence_spans(text)]


def generated_episodes(root: Path, progress: Callable[[str], None]) -> tuple[dict[str, list[dict]], list[dict]]:
    """A1-A3's episodes: test and dev by `a52_set._told_episodes` (the data manifest's sha256), train rebuilt from its
    pinned seed (`r4_train_data.PINS["episodes_train"]`, the file A31's call trained on) and checked against its
    pin."""
    import r4_train_data as TD
    from jepa.mind import data as D

    out, read = {}, []
    for split in ("test", "dev"):
        blob, how = S52._told_episodes(split, root)
        out[split] = [json.loads(line) for line in blob.decode("utf-8").splitlines() if line.strip()]
        read.append({"source": f"A1-A3 {split} episodes", "how": how, "episodes": len(out[split]),
                     "sha256": sha256_bytes(blob)})
        progress(f"  A1-A3 {split}: {len(out[split])} episodes ({how})")
    split, n, seed, pin = TD.PINS["episodes_train"]
    episodes, _ = D.build_episodes(D.ToldWorld(**TD.WORLD), split, n, seed=seed)
    got = TD.sha(episodes)
    if got != pin:
        raise SystemExit(f"A1-A3's train episodes rebuilt from seed {seed} hash to {got}, not their pin {pin}")
    out["train"] = episodes
    read.append({"source": "A1-A3 train episodes", "how": f"rebuilt: build_episodes(world, 'train', {n}, "
                 f"seed={seed})", "episodes": n, "sha256": got, "pin": pin})
    progress(f"  A1-A3 train: {n} episodes rebuilt at their pin")
    return out, read


# Every set under configs/ is read through its line fields. A string under a field this table does not know, of four
# words or more, stops the run: a new set whose lines sit under a new key must not be compared as empty.
CONFIG_LINE_KEYS = frozenset("text message request reply goal part_one part_two distractors tells pile q question "
                             "context paragraphs title returned query memory_wrote lines".split())
CONFIG_OTHER_KEYS = frozenset("id role type label cell route kind focus_after link probe_id at doc_id turn entry_point "
                              "tests reference blind domain audit_label audit_cell audit_note author_label author_cell "
                              "author_note note why label_kind episode tool gold answer answers stale_answers twin_answers "
                              "variants confusable_answers substitutions key goal_keys never_store remember either "
                              "trigrams band twins as_of span scored category form register persona judge_note "
                              "derivation question_span name evidence near_miss sub before after planted_edits "
                              "error".split())


def read_config_set(path: Path) -> list[dict]:
    import check_heldout_overlap as OV

    if path.suffix == ".txt":
        return OV.read_rows(path, [])
    rows: list[dict] = []
    unknown: set[str] = set()

    def walk(value, field_: str, out: list[str]) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k, out)
        elif isinstance(value, list):
            for v in value:
                walk(v, field_, out)
        elif isinstance(value, str):
            if field_ in CONFIG_LINE_KEYS:
                out.extend(p for p in (re.split(r"\n\s*\n", value) if field_ == "pile" else [value]) if p.strip())
            elif field_ not in CONFIG_OTHER_KEYS and words(value) >= 4:
                unknown.add(field_)

    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{relative(path)} line {n} is not JSON ({exc.msg}): the overlap check cannot read it")
        texts: list[str] = []
        walk(row, "", texts)
        rid = row.get("id", n) if isinstance(row, dict) else n
        rows += [{"id": f"{rid}:{k}", "text": t} for k, t in enumerate(texts, 1)]
    if unknown:
        raise SystemExit(f"{relative(path)} holds text under fields this check does not know: {sorted(unknown)}; add "
                         "each to CONFIG_LINE_KEYS (a line) or CONFIG_OTHER_KEYS (not one)")
    return rows


def config_sets(root: Path) -> tuple[list[dict], list[dict]]:
    """Every set under configs/ but A55's own, as design rows tagged with their file, and what was read."""
    rows, read = [], []
    for path in sorted([*(root / "configs").glob("*.jsonl"), *(root / "configs").glob("*.txt")]):
        if path.name.startswith("a55-"):
            continue
        rel = relative(path)
        got = read_config_set(path)
        rows += [{"id": f"{rel}|{r['id']}", "text": r["text"], "set": rel} for r in got]
        read.append({"source": rel, "rows": len(got)})
    return rows, read


_FENCE = re.compile(r"```(\w*)\n(.*?)```", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_QUOTED = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
_EXAMPLE_SKIP = frozenset("id probe_id role type category form kind register at turn label sub decline".split())
_TITLES = frozenset("dr mr mrs ms miss mx prof sir dame rev fr sr st saint nana nan gran granny grandma grandpa "
                    "auntie aunt uncle mum dad mama papa ma pa the".split())
_COMMON_CAPS = frozenset(set(S52._WEEKDAYS) | set(S52._MONTHS) | set(STOPWORDS) | {"i'm", "i've", "i'd", "i'll"})


def doc_examples(path: Path) -> tuple[list[str], list[str]]:
    """An A55 doc's example lines (every quoted string outside code, and every string of its JSON examples) and its
    example names (the JSON examples' entities, and every run of capitalised words in an example line)."""
    text = path.read_text(encoding="utf-8")
    lines: list[str] = []
    names: list[str] = []

    def walk(value, field_: str) -> None:
        if isinstance(value, dict):
            if field_ == "entities" and isinstance(value.get("name"), str):
                names.append(value["name"])
            for k, v in value.items():
                walk(v, k if field_ != "entities" else field_)
        elif isinstance(value, list):
            for v in value:
                walk(v, field_)
        elif isinstance(value, str) and field_ not in _EXAMPLE_SKIP and field_ != "entities":
            lines.append(value)

    for _, body in _FENCE.findall(text):
        try:
            objs = [json.loads(body)]
        except json.JSONDecodeError:
            objs = []
            for line in body.splitlines():
                try:
                    objs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        for obj in objs:
            walk(obj, "")
    prose = _INLINE_CODE.sub(" ", _FENCE.sub(" ", text))
    lines += [m.group(1) or m.group(2) for m in _QUOTED.finditer(prose)]
    for line in lines:
        names += capitalised_runs(line)
    return lines, names


def capitalised_runs(text: str) -> list[str]:
    """Maximal runs of capitalised words ("Glasney Conservatoire", "St Aldric's", "Wind & Cipher"), "&" and "of"
    allowed inside a run."""
    out, run = [], []
    for w in re.findall(r"[A-Za-z][\w'’-]*|&", text):
        if w[0].isupper() or (run and w.lower() in ("&", "of")):
            run.append(w)
            continue
        if run:
            out.append(" ".join(run).rstrip(" &of"))
        run = []
    if run:
        out.append(" ".join(run))
    return [r for r in out if r and r.lower() not in _COMMON_CAPS]


def name_key(name: str) -> str:
    """A whole name as names are compared: ``key`` without a leading "the" ("The Brindle Arms" is "Brindle Arms")."""
    return key(re.sub(r"^\s*the\s+", "", str(name), flags=re.I))


def given_name(name: str) -> str | None:
    """The first word of a name that is not a title ("Dr", "Nana", "the")."""
    for w in re.findall(r"[^\W\d_][\w'’-]*", name):
        if w.lower().strip("'’") not in _TITLES:
            return re.sub(r"['’]s$", "", w)
    return None


_HONORIFICS = frozenset("dr mr mrs ms miss mx prof sir dame rev fr".split())
_AFTER_HONORIFIC = re.compile(r"\b(?:dr|mr|mrs|ms|miss|mx|prof|sir|dame|rev|fr)\.?\s+([^\W\d_][\w'’-]*)", re.I)


def surnames_in(texts: Iterable[str]) -> set[str]:
    """Words a text puts straight after an honorific ("Mrs Pardoe", "mr ashdown"): surnames, as keys."""
    return {key(re.sub(r"['’]s$", "", m)) for text in texts for m in _AFTER_HONORIFIC.findall(text)}


def first_name(name: str, surnames: frozenset | set = frozenset()) -> str | None:
    """A person's first name, or None when the name gives none (the manager's ruling: only first names take the
    assigned letters). Kinship words come before one ("Auntie Rhoda", "Nana Pat"); an honorific comes before a surname
    alone ("Dr Rasko", "Mrs Okafor": none) or a full name ("Dr Ondine Rasko": Ondine); "the" leads a family ("the
    Okwuosas": none); and a single word that the episode says after an honorific ("Pardoe", told as "Mrs Pardoe")
    is a surname."""
    ws = re.findall(r"[^\W\d_][\w'’-]*", name)
    if ws and ws[0].lower() == "the":
        return None
    honorific = False
    while ws and ws[0].lower().strip(".") in _TITLES:
        honorific = honorific or ws[0].lower().strip(".") in _HONORIFICS
        ws = ws[1:]
    if not ws or (honorific and len(ws) == 1) or (len(ws) == 1 and key(re.sub(r"['’]s$", "", ws[0])) in surnames):
        return None
    return re.sub(r"['’]s$", "", ws[0])


def name_words(name: str) -> list[str]:
    """The words of a name (titles, a possessive "'s" and words under three letters dropped)."""
    out = []
    for w in re.findall(r"[^\W\d_][\w'’-]*", name):
        w = re.sub(r"['’]s$", "", w)
        if w.lower() not in _TITLES and len(w) >= 3:
            out.append(w)
    return out


def references(root: Path = ROOT, progress: Callable[[str], None] = print) -> References:
    """Everything the assistant has seen that the leak findings compare against."""
    from jepa.mind import data as D
    from jepa.mind import told_bank as B

    read: list[dict] = []
    design: list[dict] = []

    def add_rows(label: str, texts: Iterable[str], tag: str) -> int:
        seen = set()
        n = 0
        for i, t in enumerate(texts):
            t = str(t)
            if not t.strip() or t in seen:
                continue
            seen.add(t)
            design.append({"id": f"{tag}|{i}", "text": t, "set": label})
            n += 1
        if not n:
            raise SystemExit(f"{label} gave no lines: the overlap check would compare nothing")
        return n

    generated, gen_read = generated_episodes(root, progress)
    read += gen_read
    for split, eps in generated.items():
        label = f"A1-A3's generated {split} episodes"
        n = add_rows(label, [ln["text"] for e in eps for ln in e["lines"]]
                     + [q["question"] for e in eps for q in e["questions"]], f"A1-A3 {split}")
        read.append({"source": label, "rows": n})
    templates = templates_of(B)
    n = add_rows(TEMPLATES_LABEL, [t.text for t in templates], "told_bank")
    read.append({"source": TEMPLATES_LABEL, "templates": len(template_strings(B)), "branches": len(templates),
                 "rows": n})
    rows, cfg = config_sets(root)
    design += rows
    read += cfg
    fillers = S52._literal(root / "scripts/eval_resume.py", "FILLERS")
    read.append({"source": "scripts/eval_resume.py FILLERS",
                 "rows": add_rows("A37a's fillers (scripts/eval_resume.py)", fillers, "A37a fillers")})
    ex_lines, ex_names = [], []
    for rel in EXAMPLE_DOCS:
        lines, names = doc_examples(root / rel)
        ex_lines += lines
        ex_names += names
        read.append({"source": rel, "example_lines": len(lines), "example_names": len(names)})
    add_rows(EXAMPLES_LABEL, ex_lines, "A55 docs")
    progress(f"  {len(design):,} design lines, {len(templates):,} template branches")

    refs = References(design=design, templates=templates, read=read,
                      leadins=tuple(tuple(tokens(x)) for x in [*B.STATEMENT_LEADINS, *B.QUESTION_LEADINS] if tokens(x)))
    world = D.ToldWorld(seed=0, invented_frac=0.15, conversational_frac=D.TOLD_CONVERSATIONAL_FRAC)
    add_names(refs, B, world, generated, ex_lines, ex_names)
    read.append({"source": "names and codes", "names": len(refs.names), "given": len(refs.given),
                 "pets": len(refs.pets), "heads": len(refs.heads), "example_given": len(refs.examples_given),
                 "codes": len(refs.codes), "values": len(refs.values), "places": len(refs.places)})
    return refs


def add_names(refs: References, bank, world, generated: dict[str, list[dict]], ex_lines: Sequence[str],
              ex_names: Sequence[str]) -> None:
    """Fill ``refs``' names, codes and pool values from told_bank (``bank``), the told world's pools (``world``,
    anything with ``pool_values``), the generated episodes' recorded names and values, and the A55 docs' examples."""
    people = {key(n) for n in [*bank.FEMALE_NAMES, *bank.MALE_NAMES]}
    pets = {key(n) for n in bank.PET_NAMES}
    for n_ in [*bank.FEMALE_NAMES, *bank.MALE_NAMES]:
        refs.given.setdefault(key(n_), "told_bank's people names")
        refs.names.setdefault(name_key(n_), "told_bank's people names")
    for n_ in bank.PET_NAMES:
        refs.pets.setdefault(key(n_), "told_bank's pet names")
        refs.names.setdefault(name_key(n_), "told_bank's pet names")
    for h in bank.COMPANY_HEADS:
        refs.heads.setdefault(key(h), "told_bank's company heads")
        refs.names.setdefault(name_key(h), "told_bank's company heads")
        for tail in bank.COMPANY_TAILS:
            refs.names.setdefault(name_key(f"{h} {tail}"), "told_bank's companies")
    for h in bank.SCHOOL_HEADS:
        refs.heads.setdefault(key(h), "told_bank's school heads")
        refs.names.setdefault(name_key(h), "told_bank's school heads")
        for form in bank.SCHOOL_FORMS:
            refs.names.setdefault(name_key(form.format(h=h)), "told_bank's schools")
    for pool in ("BANDS", "FILMS", "BOOKS", "TEAMS"):
        for v in getattr(bank, pool):
            refs.names.setdefault(name_key(v), f"told_bank's {pool.lower()}")
    for pool, values in world.pool_values.items():
        for v in values:
            refs.values.setdefault(key(v), []).append(f"pool {pool}")
            if pool in ("cities", "countries", "nationalities", "languages"):
                refs.places.add(key(v))
            for c in codes_in(v):
                refs.codes.setdefault(c, f"the told world's {pool} pool")
    for split, eps in generated.items():
        where = f"A1-A3's generated {split} episodes"
        for e in eps:
            meta = e.get("meta") or {}
            invented = {key(v) for v in meta.get("invented", [])}
            for n_ in meta.get("names", []):
                refs.names.setdefault(name_key(n_), where)
                if key(n_) in pets and key(n_) not in people and key(n_) not in invented:
                    refs.pets.setdefault(key(n_), where)
                    continue
                for w in name_words(n_):
                    refs.given.setdefault(key(w), where)
            for v in meta.get("invented", []):
                refs.names.setdefault(name_key(v), where)
                if v.split():
                    refs.heads.setdefault(key(v.split()[0]), where)
                    refs.given.setdefault(key(v.split()[0]), where)
            for v in [*meta.get("values", []), *meta.get("pair_values", [])]:
                if where not in refs.values.setdefault(key(v), []):
                    refs.values[key(v)].append(where)
                for c in codes_in(v):
                    refs.codes.setdefault(c, where)
    common = {key(x) for x in _COMMON_CAPS}
    for n_ in ex_names:
        refs.names.setdefault(name_key(n_), EXAMPLES_LABEL)
        g = given_name(n_)
        if g and key(g) not in common:
            refs.examples_given.setdefault(key(g), EXAMPLES_LABEL)
    for line in ex_lines:
        for c in codes_in(line):
            refs.codes.setdefault(c, EXAMPLES_LABEL)


# ----- the leak findings ---------------------------------------------------------------------------------------------


WAIVER = ("The manager's ruling of 2026-10-07: the copy rules (overlap_exact, overlap_near and its thin warning, "
          "split_line) exempt a seeded assistant reply or a social turn that holds no evidence span, no gold or "
          "variant, no stale or confusable value, and no entity name or code: such a line carries no tested content, "
          "so its overlap cannot leak an answer. Every other line keeps the full check, and template copies are never "
          "waived.")
WAIVED_RULES = ("overlap_exact", "overlap_near", "overlap_thin", "split_line")


def waived_lines(loaded: dict[str, list[Episode]]) -> set[tuple[str, str, str]]:
    """(file, episode, address) of every line the waiver covers (`WAIVER`)."""
    out = set()
    for rel, eps in loaded.items():
        for ep in eps:
            cited, spans, values = set(), [], []
            for t in ep.probes():
                p = t.raw
                for fact in p.get("evidence") if isinstance(p.get("evidence"), list) else []:
                    for alt in fact if isinstance(fact, list) else []:
                        if isinstance(alt, dict):
                            cited.add(str(alt.get("turn")))
                            if isinstance(alt.get("span"), str):
                                spans.append(alt["span"])
                nm = p.get("near_miss")
                if isinstance(nm, dict):
                    cited.add(str(nm.get("turn")))
                    if isinstance(nm.get("span"), str):
                        spans.append(nm["span"])
                values += [v for k in VALUE_LISTS for v in (p.get(k) or []) if isinstance(v, str) and v.strip()]
            names = set()
            for _, name, _ in ep.entities():
                names.add(name)
                names.update(w for w in name_words(name) if key(w) not in _GENERIC_NAME_WORDS)
            for t in ep.turns:
                if not (t.role == "assistant" or t.type == "social") or t.address in cited:
                    continue
                if any(contains(s, t.padded) for s in spans) or mentions(t.text, values):
                    continue
                if any(contains(n, t.padded) for n in names) or codes_in(t.text):
                    continue
                out.add((rel, ep.id, t.address))
    return out


def held_rows(loaded: dict[str, list[Episode]]) -> list[dict]:
    """Every turn of every A55 file as an overlap row."""
    return [{"id": f"{ep.id}:{t.address}", "text": t.text, "file": rel, "episode": ep.id, "address": t.address}
            for rel, eps in loaded.items() for ep in eps for t in ep.turns if t.text.strip()]


PLANTED = ("__planted_exact__", "__planted_near__")


def overlap(held: Sequence[dict], design: Sequence[dict], near: float = NEAR) -> dict:
    """check_heldout_overlap's measure over ``held`` against ``design`` (`a52_set.nearest_indexed`), with its mutant:
    a design line planted among the held rows as an exact and a near copy (the same words, punctuated apart). Unless
    both are flagged the run stops. Lines of three words or fewer are waived and counted; a near match on a single
    content word is `overlap_thin`."""
    seed = next((r for r in design if words(r["text"]) >= 4 and len(set(content_words(r["text"]))) >= 2), None)
    plants = [] if seed is None else [{"id": PLANTED[0], "text": seed["text"]},
                                      {"id": PLANTED[1], "text": seed["text"] + " ?"}]
    rows = S52.nearest_indexed(list(held) + plants, design)
    by_id = {r["id"]: r for r in rows}
    labels = {r["id"]: r.get("set") for r in design}
    copies: dict[str, dict] = {}
    for r in design:
        copies.setdefault(" ".join(r["text"].lower().split()), r)
    caught = None
    if plants:
        e, n = by_id[PLANTED[0]], by_id[PLANTED[1]]
        caught = bool(e["exact"] and n["jaccard"] >= near and not n["exact"])
        if not caught:
            raise SystemExit(f"the overlap check missed a design line planted as an exact and a near copy ({seed['id']})")
    rows = [r for r in rows if r["id"] not in PLANTED]
    flagged, thin, waived = [], [], Counter()
    for r in rows:
        if not (r["exact"] or r["jaccard"] >= near):
            continue
        if words(r["text"]) <= WAIVED_WORDS:
            waived["exact" if r["exact"] else "near"] += 1
            continue
        copied = copies.get(" ".join(r["text"].lower().split())) if r["exact"] else None
        to = copied["id"] if copied else r["nearest_id"]
        item = {**r, "matched_id": to, "matched_text": copied["text"] if copied else r["nearest_text"],
                "matched_set": labels.get(to)}
        if not r["exact"] and len(set(content_words(r["text"]))) <= 1:
            thin.append(item)
        else:
            flagged.append(item)
    scores = sorted(r["jaccard"] for r in rows)
    return {"n_held": len(rows), "n_design": len(design), "design_by_set": dict(Counter(labels.values())),
            "near": near, "n_exact": sum(r["exact"] for r in rows),
            "n_near": sum(r["jaccard"] >= near for r in rows),
            "quantiles": {q: scores[int(q * (len(scores) - 1))] for q in (0.5, 0.9, 0.99)} if scores else {},
            "planted_caught": caught, "n_waived": sum(waived.values()), "waived": dict(waived),
            "flagged": flagged, "thin": thin}


def check_overlap(loaded: dict[str, list[Episode]], refs: References, F: Findings,
                  waived: frozenset | set = frozenset()) -> dict:
    """Finding 1: every line of every A55 file against every line the assistant has seen. A line the waiver covers
    (``waived``, `waived_lines`) is counted and not refused."""
    held = held_rows(loaded)
    if not held:
        return {"n_held": 0}
    out = overlap(held, refs.design)
    meta = {r["id"]: r for r in held}
    out["waived"], out["waived_keys"] = Counter(), set()
    for group in ("flagged", "thin"):
        kept = []
        for r in out[group]:
            h = meta[r["id"]]
            if (h["file"], h["episode"], h["address"]) in waived:
                rule = "overlap_thin" if group == "thin" else "overlap_exact" if r["exact"] else "overlap_near"
                out["waived"][rule] += 1
                out["waived_keys"].add((h["file"], h["episode"], h["address"]))
            else:
                kept.append(r)
        out[group] = kept
    out["waived"] = dict(out["waived"])
    for r in out["flagged"]:
        h = meta[r["id"]]
        rule = "overlap_exact" if r["exact"] else "overlap_near"
        how = "copies a line of" if r["exact"] else f"is close to a line of"
        score = "" if r["exact"] else f" (content-word Jaccard {r['jaccard']:.2f})"
        F.fail(rule, f"{how} {r['matched_set']}{score}", file=h["file"], episode=h["episode"],
               line=f"turn {h['address']}", own=r["text"], safe=f"{how} {r['matched_set']}{score}",
               data={"set": r["matched_set"], "jaccard": round(r["jaccard"], 3), "exact": r["exact"]})
    for r in out["thin"]:
        h = meta[r["id"]]
        F.warn("overlap_thin", f"its one content word is a one-word line of {r['matched_set']}", file=h["file"],
               episode=h["episode"], line=f"turn {h['address']}", own=r["text"],
               safe=f"its one content word is a one-word line of {r['matched_set']}",
               data={"set": r["matched_set"]})
    return out


def check_templates(loaded: dict[str, list[Episode]], refs: References, F: Findings) -> dict:
    """Finding 3: a sentence (or a whole line) equal to a told_bank template up to its placeholders."""
    index = TemplateIndex(refs.templates, TEMPLATE_WORDS, refs.leadins)
    flagged = []
    for rel, eps in loaded.items():
        for ep in eps:
            for t in ep.turns:
                if not t.text.strip():
                    continue
                hit = index.match(t.text)
                if hit is not None:
                    flagged.append({"file": rel, "episode": ep.id, "address": t.address, "template": hit.id})
                    frame = re.sub(r"\{\w+\}", "…", hit.pattern)
                    F.fail("template_copy", f"equals the told_bank frame {frame!r} up to its values ({hit.words} "
                           "literal words)", file=rel, episode=ep.id, line=f"turn {t.address}", own=t.text,
                           safe=f"equals a told_bank frame up to its values ({hit.words} literal words)",
                           data={"template": hit.id})
    return {"templates": len(index.kept), "min_words": TEMPLATE_WORDS, "flagged": len(flagged),
            "by_template": dict(Counter(f["template"] for f in flagged))}


def check_names(loaded: dict[str, list[Episode]], refs: References, F: Findings) -> dict:
    """Finding 2: names and codes the assistant has seen; and each probe's gold_in_pool."""
    counts: Counter = Counter()
    for rel, eps in loaded.items():
        for ep in eps:
            at = dict(file=rel, episode=ep.id)
            seen: set[tuple[str, str]] = set()

            def refuse(rule: str, what: str, where: str, line: str, index: str, probe=None, own=None) -> None:
                if (rule, key(what)) in seen:
                    return
                seen.add((rule, key(what)))
                counts[rule] += 1
                F.fail(rule, f"{what!r} is a {'name' if rule == 'name_seen' else 'code'} the assistant has seen "
                       f"({where})", **at, line=line, probe=probe, own=own,
                       safe=f"{index} is a {'name' if rule == 'name_seen' else 'code'} the assistant has seen "
                       f"({where})", data={"where": where})

            covered: set[str] = set()
            for i, name, kind in ep.entities():
                label = f"entity {i + 1}"
                covered |= {key(w) for w in name_words(name)}
                hit = refs.names.get(name_key(name))
                if hit is None and kind in ("person", "pet"):
                    g = given_name(name)
                    pools = (refs.given, refs.pets) if kind == "pet" else (refs.given,)
                    hit = next((pool[key(w)] for w in name_words(name) for pool in pools if key(w) in pool), None)
                    if hit is None and g and key(g) in refs.examples_given:
                        hit = refs.examples_given[key(g)]
                if hit is None and kind in ("organisation", "place", "thing"):
                    head = given_name(name)
                    if head and key(head) in refs.heads:
                        hit = refs.heads[key(head)]
                    else:
                        hit = next((refs.given[key(w)] for w in name_words(name) if key(w) in refs.given
                                    and w[0].isupper()), None)
                if hit is not None:
                    refuse("name_seen", name, hit, "entities", label)
                for c in codes_in(name):
                    if c in refs.codes:
                        refuse("code_seen", c, refs.codes[c], "entities", label)
            for t in ep.turns:
                texts = [t.text]
                if t.is_probe:
                    gold = [x for k in VALUE_LISTS for x in (t.raw.get(k) or []) if isinstance(x, str)]
                    texts += gold
                    for g in gold:
                        if name_key(g) in refs.names and key(g) not in refs.places:
                            refuse("name_seen", g, refs.names[name_key(g)], f"turn {t.address}", "a gold or variant",
                                   probe=t.raw.get("probe_id"), own=t.text)
                for x in texts:
                    for c in codes_in(x):
                        if c in refs.codes:
                            refuse("code_seen", c, refs.codes[c], f"turn {t.address}", f"a code at turn {t.address}",
                                   probe=t.raw.get("probe_id") if t.is_probe else None, own=t.text)
                for w in re.findall(r"\b[A-Z][a-z]+(?:[-'’][A-Za-z]+)*\b", t.text):
                    w = re.sub(r"['’]s$", "", w)
                    k = key(w)
                    if k in covered or k in _COMMON_CAPS or k in refs.places or k not in refs.given:
                        continue
                    refuse("name_seen", w, refs.given[k] + "; it is not in the episode's entities",
                           f"turn {t.address}", f"a capitalised word at turn {t.address}", own=t.text)
    return {"by_rule": dict(counts)}


def gold_in_pool(loaded: dict[str, list[Episode]], refs: References, summaries: Sequence[dict]) -> dict:
    """Each probe's ``gold_in_pool`` (and, outside the sealed file, the pools that hold it); counts per file."""
    golds = {}
    for rel, eps in loaded.items():
        for ep in eps:
            for t in ep.probes():
                answers = [a for a in (t.raw.get("answers") or []) if isinstance(a, str)]
                pools = sorted({p for a in answers for p in refs.values.get(key(a), [])})
                golds[(ep.id, t.address)] = (bool(pools), pools, split_of(rel) == "sealed")
    out: Counter = Counter()
    for s in summaries:
        for p in s["probes"]:
            hit, pools, sealed = golds.get((s["id"], p["address"]), (False, [], False))
            p["gold_in_pool"] = hit
            if not sealed:
                p["gold_pools"] = pools
            out[s["file"]] += hit
    return dict(out)


def skeletons(loaded: dict[str, list[Episode]], refs: References, summaries: Sequence[dict]) -> None:
    """Each probe's ``template_skeleton``: its question equals a told_bank template of three or more literal words
    up to its placeholders (recorded, never refused)."""
    index = TemplateIndex(refs.templates, SKELETON_WORDS, refs.leadins)
    hits = {}
    for eps in loaded.values():
        for ep in eps:
            for t in ep.probes():
                q = t.raw.get("question_span") if isinstance(t.raw.get("question_span"), str) else t.text
                hits[(ep.id, t.address)] = index.match(q) is not None
    for s in summaries:
        for p in s["probes"]:
            p["template_skeleton"] = hits.get((s["id"], p["address"]), False)


_GENERIC_TOKENS = frozenset(set(S52._WEEKDAYS) | set(S52._MONTHS) | set(STOPWORDS) | set(
    "am pm noon midnight morning afternoon evening night week weeks day days month months year years hour hours "
    "minute minutes half past quarter next last today tomorrow yesterday every each per one two three four five six "
    "seven eight nine ten eleven twelve twenty thirty forty fifty hundred thousand pounds pound quid euros euro "
    "dollars dollar p pence k nowhere nothing none off cancelled".split()))


def generic_value(value: str, refs: References) -> bool:
    """A gold two splits may share without a leak: a number, a date, a weekday, a time, or a value of a told_bank
    pool (a common noun)."""
    k = key(value)
    if not k or k in refs.values:
        return True
    return all(w in _GENERIC_TOKENS or re.fullmatch(r"\d+(?:st|nd|rd|th|s|am|pm|k|p)?", w) for w in k.split())


def side(a: str, b: str, kind: str) -> str:
    """Which of two splits fixes what they share. Against the sealed split, the sealed one, by address only: a dev or
    test list that pointed at its own line, name or gold as shared with the sealed file would tell anyone who opens
    the dev or test file what the sealed file holds. Between dev and test, names and golds are renamed in dev (A52's
    ruling 4) and lines reworded in test (A52's overlap held test against dev)."""
    if "a63" in (a, b):                              # the newest set, written against all the pinned ones, gives way
        return "a63"
    if "sealed" in (a, b):
        return "sealed"
    return "dev" if kind in ("entity", "gold") else "test"


_GENERIC_NAME_WORDS = frozenset("road street lane close avenue way drive hill park place square court gardens terrace "
                                "crescent row mews grove green house hall farm arms inn hotel cafe bakery shop stores "
                                "market club school primary academy college university library clinic surgery "
                                "practice centre center church chapel station bridge garage studio studios gallery "
                                "theatre cinema pub bar kitchen restaurant old new upper lower north south east west "
                                "great little company group services trust society team united city town village "
                                "river lake bay beach valley wood woods field fields mill works yard quay wharf dock "
                                "point tower lodge cottage manor castle abbey museum hospital office council partners "
                                "home care nursery junior senior high community sports leisure pool gym fitness "
                                "dental medical vets pharmacy salon garden allotments reserve trail path walk heath "
                                "common harbour port pier island cove end side gate cross corner the and of".split())


def check_splits(loaded: dict[str, list[Episode]], refs: References, F: Findings,
                 waived: frozenset | set = frozenset()) -> dict:
    """Finding 4: dev, test and sealed share no entity, no gold and no line (a line the waiver covers is counted, not
    refused)."""
    split = {rel: split_of(rel) for rel in loaded}
    files_of = {s: {rel: eps for rel, eps in loaded.items() if split[rel] == s and eps} for s in SPLITS}
    present = [s for s in SPLITS if files_of[s]]
    out: dict = {"splits": present, "checked": len(present) >= 2, "entities": {}, "golds": {}, "lines": {}}
    if len(present) < 2:
        return out
    idx = {s: _split_index(files_of[s]) for s in present}
    entities, golds = Counter(), Counter()
    done: set = set()
    # Against the sealed split even a shared name or gold is said by address only: the value is the fixer's own, but
    # naming it would tell a reader of the list what the sealed file holds.
    hidden = False

    def refuse(rec: tuple, why: str) -> None:
        rel, eid, i, name, kind = rec
        if (rel, eid, i) in done:
            return
        done.add((rel, eid, i))
        entities[why] += 1
        safe = f"entity {i + 1} ({kind}) {why} another split"
        F.fail("split_entity", safe if hidden else f"{name!r} ({kind}) {why} another split", file=rel, episode=eid,
               line="entities", safe=safe, data={"why": why})

    for k, a in enumerate(present):
        for b in present[k + 1:]:
            hidden = "sealed" in (a, b)
            fixer = side(a, b, "entity")
            mine, theirs = idx[fixer], idx[b if fixer == a else a]
            for name, recs in mine["full"].items():
                if name in theirs["full"]:
                    for rec in recs:
                        refuse(rec, "is also a name in")
            for given, recs in mine["given"].items():
                if given in theirs["given"]:
                    for rec in recs:
                        refuse(rec, "shares its given name with a name in")
            # a name of one side said in the other's turns: the fixer's own entity, or the fixer's line that says it
            for recs in mine["full"].values():
                if any(_said(recs[0][3], raw, padded) for raw, padded in theirs["texts"].values()):
                    for rec in recs:
                        refuse(rec, "is said in the turns of")
            for recs in theirs["full"].values():
                for (rel, eid), (raw, padded) in mine["texts"].items():
                    if _said(recs[0][3], raw, padded) and (rel, eid, recs[0][3]) not in done:
                        done.add((rel, eid, recs[0][3]))
                        entities["says a name of"] += 1
                        t = next((t for t in mine["turns"][(rel, eid)] if _said(recs[0][3], t.text, t.padded)), None)
                        where = f"turn {t.address}" if t is not None else "turns"
                        safe = f"{where} says a name of another split"
                        F.fail("split_entity", safe if hidden else f"it says {recs[0][3]!r}, a name of another split",
                               file=rel, episode=eid, line=where, own=None if t is None else t.text, safe=safe,
                               data={"why": "says a name of"})
            for word, recs in mine["words"].items():
                if word in theirs["words"]:
                    for rel, eid, i, name, kind in recs:
                        safe = f"entity {i + 1} shares a distinctive word with another split"
                        F.warn("split_entity_token", safe if hidden else f"{name!r}: the word {word!r} names something "
                               "in another split", file=rel, episode=eid, line="entities", safe=safe)
            for value, recs in mine["golds"].items():
                if value not in theirs["golds"]:
                    continue
                for rel, eid, address, gold, pid in recs:
                    if (rel, eid, address, gold) in done:
                        continue
                    done.add((rel, eid, address, gold))
                    rule = "split_gold_generic" if generic_value(gold, refs) else "split_gold"
                    golds[rule] += 1
                    safe = "the gold is also a gold in another split"
                    (F.warn if rule == "split_gold_generic" else F.fail)(
                        rule, safe if hidden else f"gold {gold!r} is also a gold in another split", file=rel,
                        episode=eid, probe=pid, line=f"turn {address}", safe=safe,
                        own=mine["probe_text"].get((rel, eid, address)))
    # lines: test held against dev, the sealed file against both, and A63's against all three (`side`)
    for held_split, against in (("test", ("dev",)), ("sealed", ("dev", "test")), ("a63", ("dev", "test", "sealed"))):
        if held_split not in present:
            continue
        design = [{"id": f"{s}|{r['id']}", "text": r["text"], "set": s}
                  for s in against if s in present for r in held_rows(files_of[s])]
        held = held_rows(files_of[held_split])
        if not held or not design:
            continue
        got = overlap(held, design)
        meta = {r["id"]: r for r in held}
        keys = {r["id"]: (meta[r["id"]]["file"], meta[r["id"]]["episode"], meta[r["id"]]["address"])
                for r in got["flagged"]}
        kept = [r for r in got["flagged"] if keys[r["id"]] not in waived]
        out.setdefault("waived_keys", set()).update(keys[r["id"]] for r in got["flagged"] if keys[r["id"]] in waived)
        out["lines"][held_split] = {**{k: v for k, v in got.items() if k not in ("flagged", "thin")},
                                    "waived": len(got["flagged"]) - len(kept)}
        for r in kept:
            h = meta[r["id"]]
            score = "an exact copy" if r["exact"] else f"content-word Jaccard {r['jaccard']:.2f}"
            F.fail("split_line", f"a line of another split ({score})", file=h["file"], episode=h["episode"],
                   line=f"turn {h['address']}", own=r["text"], safe=f"a line of another split ({score})",
                   data={"against": r["matched_set"], "exact": r["exact"], "jaccard": round(r["jaccard"], 3)})
    out["entities"], out["golds"] = dict(entities), dict(golds)
    return out


def _split_index(files: dict[str, list[Episode]]) -> dict:
    """One split's entities (whole names, given names of people and pets, distinctive words of the rest), golds
    and turns, for `check_splits`."""
    full, given, words_, golds = (defaultdict(list) for _ in range(4))
    texts, turns, probe_text = {}, {}, {}
    for rel, eps in files.items():
        for ep in eps:
            turns[(rel, ep.id)] = ep.turns
            probe_text.update({(rel, ep.id, t.address): t.text for t in ep.probes()})
            for i, name, kind in ep.entities():
                rec = (rel, ep.id, i, name, kind)
                full[name_key(name)].append(rec)
                g = given_name(name)
                if kind in ("person", "pet") and g:
                    given[key(g)].append(rec)
                if kind in ("organisation", "place", "thing"):
                    for w in name_words(name):
                        if key(w) not in _GENERIC_NAME_WORDS:
                            words_[key(w)].append(rec)
            for t in ep.probes():
                for a in t.raw.get("answers") or []:
                    if isinstance(a, str) and key(a):
                        golds[key(a)].append((rel, ep.id, t.address, a, t.raw.get("probe_id")))
            texts[(rel, ep.id)] = (" ".join(t.text for t in ep.turns), " ".join(t.padded for t in ep.turns))
    return {"full": full, "given": given, "words": words_, "golds": golds, "texts": texts, "turns": turns,
            "probe_text": probe_text}


def _said(name: str, raw: str, padded: str) -> bool:
    """Whether a name is said in a text: a name of two or more words in any case; a one-word name only as written,
    capital and all, so a pet called Biscuit is not found in "a biscuit with my tea"."""
    if len(key(name).split()) > 1:
        return contains(name, padded)
    word = name.strip()
    return bool(word) and re.search(rf"(?<![\w'’]){re.escape(word)}(?![\w'’])", raw) is not None


# ----- the planted mutants -------------------------------------------------------------------------------------------


PLANTED_GOLD = "zqxv planted gold"
PLANTED_SPAN = "zqxv planted span"


def mutants(loaded: dict[str, list[Episode]], refs: References | None) -> dict:
    """Each check handed a case it must catch, on the real set, every run; a miss stops the run (a check that cannot
    fail is decoration, `docs/plan/failure-points.md` shape 1). Only booleans and the probe a structure mutant used
    are reported."""
    out: dict = {}
    probe = next(((rel, ep, t) for rel, eps in loaded.items() for ep in eps for t in ep.probes()
                   if t.raw.get("category") not in ("NT", "CT", "DT", "IN", "NR") and _evidence_items(t.raw)
                   and t.raw.get("answers")), None)
    if probe is not None:
        rel, ep, t = probe
        for what, change, rule in (("gold", lambda p: p.update(answers=[PLANTED_GOLD], derivation=None), "gold_span"),
                                   ("span", lambda p: p["evidence"][0][0].update(span=PLANTED_SPAN), "span_verbatim")):
            mutant = copy.deepcopy(ep)
            turn = mutant.by_address[t.address]
            change(turn.raw)
            scratch = Findings()
            check_probe(mutant, turn, scratch)
            caught = rule in scratch.rules()
            if not caught:
                raise SystemExit(f"the {what} mutant went uncaught on {t.raw.get('probe_id')}")
            out[what] = {"caught": True, "probe": None if split_of(rel) == "sealed" else t.raw.get("probe_id")}
    if refs is None or not loaded:
        return out
    rel, ep = next((rel, eps[0]) for rel, eps in loaded.items() if eps)
    # a template rendered with a stand-in value
    tmpl = next((t for t in refs.templates if t.words >= TEMPLATE_WORDS + 2), None)
    if tmpl is not None:
        line = _SLOT.sub("Zorbelwick", tmpl.pattern)
        scratch = Findings()
        planted = copy.deepcopy(ep)
        planted.turns = [Turn("9.0", 9, 0, None, {"role": "user", "type": "tell", "text": line}, pad(line))]
        planted.by_address = {"9.0": planted.turns[0]}
        check_templates({rel: [planted]}, refs, scratch)
        if "template_copy" not in scratch.rules():
            raise SystemExit(f"the template check missed the planted rendering of {tmpl.id}")
        out["template"] = {"caught": True, "template": tmpl.id}
    # a pool name as an entity, and a generated code in a turn
    name = next(iter(n for n, w in refs.given.items() if w.startswith("told_bank")), None)
    code = next(iter(c for c, w in refs.codes.items() if w.startswith("A1-A3")), None)
    if name or code:
        planted = copy.deepcopy(ep)
        planted.raw["entities"] = [{"name": name.title(), "kind": "person"}] if name else []
        text = f"the ref is {code.upper()} apparently" if code else "nothing here"
        planted.turns = [Turn("9.0", 9, 0, None, {"role": "user", "type": "tell", "text": text}, pad(text))]
        scratch = Findings()
        check_names({rel: [planted]}, refs, scratch)
        for rule, wanted in (("name_seen", name), ("code_seen", code)):
            if wanted and rule not in scratch.rules():
                raise SystemExit(f"the name check missed a planted {rule.split('_')[0]}")
        out["names"] = {"caught": True, "name": bool(name), "code": bool(code)}
    # a line of one split moved into another
    split = {r: split_of(r) for r in loaded}
    present = sorted({s for s in split.values() if s}, key=SPLITS.index)
    if len(present) >= 2:
        # one episode of each of two splits, each holding only the same line: whichever side is held, it is caught
        a, b = present[0], present[1]
        src = next((t for r, eps in loaded.items() if split[r] == a for e in eps for t in e.turns
                    if words(t.text) > WAIVED_WORDS + 2 and len(set(content_words(t.text))) >= 3), None)
        if src is not None:
            trial = {}
            for s in (a, b):
                rel_s, ep_s = next((r, eps[0]) for r, eps in loaded.items() if split[r] == s and eps)
                one = Episode(ep_s.id, ep_s.file, {**ep_s.raw, "entities": []},
                              [Turn("0.0", 0, 0, None, {"role": "user", "type": "tell", "text": src.text},
                                    pad(src.text))])
                trial[rel_s] = [one]
            scratch = Findings()
            check_splits(trial, refs, scratch)
            if "split_line" not in scratch.rules():
                raise SystemExit("the split check missed a line moved from one split into another")
            out["split"] = {"caught": True, "from": a, "into": b}
    return out


# ----- the whole check -----------------------------------------------------------------------------------------------


def check(paths: Iterable, refs: References | None) -> tuple[dict, dict[str, list[Episode]]]:
    """The set check over ``paths``; the report the artefacts are written from, and the loaded episodes."""
    t0 = time.time()
    F = Findings()
    loaded: dict[str, list[Episode]] = {}
    shas, sizes = {}, {}
    for path in paths:
        rel = relative(path)
        data = Path(path).read_bytes()
        shas[rel], sizes[rel] = sha256_bytes(data), len(data)
        episodes, bad = load_file(path)
        for line, err in bad:
            F.fail("json", f"line {line}: {err}", file=rel, line=f"line {line}")
        loaded[rel] = episodes
    summaries, files = [], {}
    for rel, episodes in loaded.items():
        mine = [check_episode(ep, F) for ep in episodes]
        files[rel] = check_file(rel, episodes, mine, F)
        files[rel].update(sha256=shas[rel], bytes=sizes[rel])
        summaries += mine
    episode_at: dict[str, str] = {}
    probe_at: dict[str, str] = {}
    for s in summaries:
        if s["id"] in episode_at:
            F.fail("episode_ids", f"episode id {s['id']} is in {episode_at[s['id']]} and {s['file']}", file=s["file"],
                   episode=s["id"], line="episode")
        episode_at.setdefault(s["id"], s["file"])
        for p in s["probes"]:
            if p["probe"] is None:
                continue
            if probe_at.setdefault(p["probe"], s["id"]) != s["id"]:
                F.fail("probe_ids", f"{p['probe']} is used in two episodes", file=s["file"], episode=s["id"],
                       probe=p["probe"], line=f"turn {p['address']}")
    pooled, pooled_a63 = check_pooled(files, F), check_pooled(files, F, "a63")
    leaks = {}
    waived = waived_lines(loaded)
    if refs is not None:
        leaks["overlap"] = check_overlap(loaded, refs, F, waived)
        leaks["templates"] = check_templates(loaded, refs, F)
        leaks["names"] = check_names(loaded, refs, F)
        leaks["gold_in_pool"] = gold_in_pool(loaded, refs, summaries)
        skeletons(loaded, refs, summaries)
        leaks["splits"] = check_splits(loaded, refs, F, waived)
        exempted = dict(leaks["overlap"].get("waived", {}))
        exempted["split_line"] = sum(v.get("waived", 0) for v in (leaks["splits"].get("lines") or {}).values())
        lines = leaks["overlap"].pop("waived_keys", set()) | leaks["splits"].pop("waived_keys", set())
        leaks["waiver"] = {"ruling": WAIVER, "rules": list(WAIVED_RULES),
                           "eligible_lines": dict(sorted(Counter(rel for rel, _, _ in waived).items())),
                           "findings_exempted": exempted,
                           "lines_exempted": dict(sorted(Counter(rel for rel, _, _ in lines).items())),
                           "lines_exempted_total": len(lines)}
        for rel in files:
            files[rel]["waived_lines"] = leaks["waiver"]["lines_exempted"].get(rel, 0)
    report = {
        "script": "scripts/a55_set.py",
        "registration": "docs/plan/endgame.md, 'Row A55, pre-registered 2026-10-07' and its rulings; "
                        "docs/plan/a55-failure-hunt-design.md §2.1-2.4; docs/plan/a55-author-brief.md",
        "files": files, "pooled_test": pooled, "pooled_a63": pooled_a63, "episodes": summaries, "leaks": leaks,
        "mutants": mutants(loaded, refs), "references": list(refs.read) if refs is not None else None,
    }
    for rel in files:
        files[rel]["failures"] = sum(f["file"] == rel for f in F.failures)
        files[rel]["leak_findings"] = sum(f["file"] == rel and f["leak"] for f in F.failures)
        files[rel]["warnings"] = sum(f["file"] == rel for f in F.warnings)
    # what kind of turn each leak finding sits on (a reply, a social turn, a probe ...): what a waiver would read
    kind_of = {(ep.id, f"turn {t.address}"): "reply" if t.role == "assistant" else str(t.type)
               for eps in loaded.values() for ep in eps for t in ep.turns}
    by_kind: dict[str, Counter] = defaultdict(Counter)
    for f in F.failures:
        if f["leak"]:
            by_kind[f["rule"]][kind_of.get((f["episode"], f["line"]), f["line"] or "file")] += 1
    report["leaks_by_turn_kind"] = {r: dict(c.most_common()) for r, c in sorted(by_kind.items())}
    report.update(verdict="FAIL" if F.failures else "PASS", leak=any(f["leak"] for f in F.failures),
                  n_failures=len(F.failures), n_warnings=len(F.warnings),
                  failures_by_rule=dict(F.rules().most_common()), warnings_by_rule=dict(F.rules(False).most_common()),
                  leaks_by_file={rel: dict(Counter(f["rule"] for f in F.failures if f["file"] == rel and f["leak"]))
                                 for rel in files},
                  rules=RULES, failures=F.failures, warnings=F.warnings, elapsed_s=round(time.time() - t0, 1))
    return report, loaded


# ----- artefacts: fix lists, the sealed guard ------------------------------------------------------------------------


def fix_list_name(rel: str) -> str:
    """`configs/a55-episodes-test-1.jsonl` -> `a55-fixes-test-1.md`."""
    return "a55-fixes-" + Path(rel).stem.removeprefix("a55-episodes-") + ".md"


def _unquotable(report: dict, loaded: dict[str, list[Episode]]) -> set[tuple[str, str]]:
    """(episode, line) pairs of other files that no artefact may quote: a line that holds a sealed line whole
    (quoting it would show the sealed line)."""
    out: set[tuple[str, str]] = set()
    guarded = sealed_lines(loaded)
    if guarded:
        for rel, eps in loaded.items():
            if split_of(rel) != "sealed":
                out |= {(ep.id, f"turn {t.address}") for ep in eps for t in ep.turns
                        if any(f" {g} " in t.padded for g in guarded)}
    return out


def _line_key(entry: dict) -> tuple:
    line = entry.get("line") or ""
    if m := re.fullmatch(r"turn (\d+)\.(\d+)", line):
        return 2, int(m[1]), int(m[2])
    return (0 if line in ("file", "episode") else 1), 0, 0


def fix_item(entry: dict, quote: bool) -> str:
    """One item: where, the author's own line (when it may be quoted), the rule, what was found and what to do. The
    rule's description stands in for a hint where there is none, as A52's lists did."""
    rule = entry["rule"]
    hint = HINTS.get(rule, "")
    where = entry.get("line") or "episode"
    if entry.get("probe"):
        where = f"probe {entry['probe']} ({where})"
    text = entry["detail"] if quote else entry["safe"]
    own = f", {json.dumps(entry['own'], ensure_ascii=False)}" if quote and entry.get("own") else ""
    what = f"{rule}: {text}." if hint else f"{rule} ({RULES[rule]}): {text}."
    return f"{where}{own}: {what} {hint}".rstrip()


def fix_list(rel: str, sha: str, entries: Sequence[dict], order: Sequence[str], sealed: bool,
             unquotable: set) -> str:
    whole, by_episode = [], defaultdict(list)
    for e in entries:
        (by_episode[e["episode"]] if e["episode"] else whole).append(e)
    body = []
    if whole:
        body += ["", "## The whole file", ""] + [f"- {fix_item(e, quote=not sealed)}" for e in whole]
    for eid in [x for x in order if x in by_episode] + [x for x in by_episode if x not in order]:
        body += ["", f"## {eid}", ""] + [
            f"- {fix_item(e, quote=not sealed and (e['episode'], e['line']) not in unquotable)}"
            for e in sorted(by_episode[eid], key=_line_key)]
    n = sum(line.startswith("- ") for line in body)
    lead = ("Items give the address and the kind of finding only: this file is sealed, and nothing of it is quoted "
            "anywhere. " if sealed else "Each item names the episode, the turn, probe or entity, your own line, what "
            "was found and what to do. ")
    head = [f"# A55 fixes for `{rel}`", "",
            f"From `scripts/a55_set.py`, the set check, on the file at sha256 `{sha[:16]}`. {lead}A turn address is "
            "<session>.<index>, both counted from 0 and every turn counted; \"entity 3\" is the third item of the "
            "episode's entities. An overlap names only the set the line matched, never its text; \"another split\" is "
            "another part of this evaluation set. Fix every item; the check is then run again.", "",
            f"Exempt from the copy rules: lines of {WAIVED_WORDS} words or fewer, and a seeded reply or a social turn "
            "that holds no evidence span, gold, variant, stale or confusable value, entity name or code (such a line "
            "tests nothing). A template copy is never exempt.", "",
            f"{n} items." if n else "Nothing to fix."]
    used = sorted({e["rule"] for e in entries}, key=list(RULES).index)
    if used:
        head += ["", "## The rules in this list", "", "| rule | what it refuses |", "|---|---|"]
        head += [f"| {r} | {RULES[r]} |" for r in used]
    return "\n".join(head + body) + "\n"


SEALED_GUARD_WORDS = 4      # a sealed line the guard looks for has four content words or more: one that specific


def sealed_lines(loaded: dict[str, list[Episode]]) -> list[str]:
    """The sealed file's specific lines (four distinct content words or more), normalised: what no artefact may
    hold. A shorter line ("see you on friday then") can sit inside another author's line by chance."""
    return sorted({key(t.text) for rel, eps in loaded.items() if split_of(rel) == "sealed" for ep in eps
                   for t in ep.turns if len(set(content_words(t.text))) >= SEALED_GUARD_WORDS and key(t.text)})


def guard_sealed(artefacts: dict[str, str], lines: Sequence[str]) -> None:
    """Refuse to write any artefact that holds a sealed line."""
    for name, text in artefacts.items():
        hay = pad(text)
        leaked = sum(f" {line} " in hay for line in lines)
        if leaked:
            raise SystemExit(f"{name} would hold {leaked} line(s) of the sealed file; refusing to write it")


def public(report: dict, loaded: dict[str, list[Episode]]) -> dict:
    """The report as written: sealed entries by address only, lines that copy a sealed line unquoted, the overlap
    rows of the sealed file without their text."""
    unquotable = _unquotable(report, loaded)
    sealed_files = {rel for rel in loaded if split_of(rel) == "sealed"}

    def scrub(e: dict) -> dict:
        hide = e["file"] in sealed_files or (e["episode"], e["line"]) in unquotable
        out = {k: v for k, v in e.items() if k != "own"}
        if hide:
            out["detail"] = e["safe"]
        return out

    leaks = copy.deepcopy(report["leaks"])
    held_file = {f"{ep.id}:{t.address}": rel for rel, eps in loaded.items() for ep in eps for t in ep.turns}
    ov = leaks.get("overlap") or {}
    for group in ("flagged", "thin"):
        rows = []
        for r in ov.get(group, []):
            row = {k: r[k] for k in ("id", "jaccard", "exact", "matched_set", "matched_id")}
            episode, _, address = r["id"].partition(":")
            if held_file.get(r["id"]) not in sealed_files and (episode, f"turn {address}") not in unquotable:
                row.update(text=r["text"], matched_text=r["matched_text"])
            rows.append(row)
        if group in ov:
            ov[group] = rows
    return {**report, "failures": [scrub(e) for e in report["failures"]],
            "warnings": [scrub(e) for e in report["warnings"]], "leaks": leaks}


def fix_lists(report: dict, loaded: dict[str, list[Episode]]) -> dict[str, dict]:
    """One fix list per file: its failures and the warnings that ask its author's judgement. A list shows no text of
    another split (A52's rule); the sealed list shows no text at all."""
    unquotable = _unquotable(report, loaded)
    entries = defaultdict(list)
    for e in report["failures"] + [w for w in report["warnings"] if w["rule"] in JUDGEMENT]:
        if e["file"] in loaded:
            entries[e["file"]].append(e)
    out = {}
    for rel, eps in loaded.items():
        sealed = split_of(rel) == "sealed"
        md = fix_list(rel, report["files"][rel]["sha256"], entries[rel], [ep.id for ep in eps], sealed, unquotable)
        others = [t.text for r, es in loaded.items() if r != rel and split_of(r) != split_of(rel)
                  for ep in es for t in ep.turns]
        own = [t.padded for ep in eps for t in ep.turns]
        hay = pad(md)
        # A52's rule: a line of another split that the list shows and that is in none of the file's own lines
        leaked = [x for x in others if words(x) > WAIVED_WORDS and f" {key(x)} " in hay
                  and not any(f" {key(x)} " in o for o in own)]
        if leaked:
            raise SystemExit(f"the fix list for {rel} would show {len(leaked)} line(s) of another split; refusing")
        out[rel] = {"name": fix_list_name(rel), "items": sum(line.startswith("- ") for line in md.splitlines()),
                    "markdown": md}
    return out


def markdown(report: dict) -> str:
    L = [f"# A55 set check: {report['verdict']}" + (" (LEAK)" if report["leak"] else ""), "",
         f"`scripts/a55_set.py`; {report['registration']}. {report['n_failures']} failures and "
         f"{report['n_warnings']} warnings over {len(report['files'])} files. A failure is for an author to fix or the "
         "manager to waive in writing; a warning is for a reader to judge. The sealed file is reported by counts and "
         "addresses only.", "", "## Files", "",
         "| file | sha256 | episodes | probes | user turns | casual | near misses | failures | leak findings | "
         "warnings | fix list |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rel, f in report["files"].items():
        fl = report.get("fix_lists", {}).get(rel, {})
        L.append(f"| {rel} | `{f['sha256'][:12]}` | {f['episodes']} | {f['probes']} | {f['user_turns']} | "
                 f"{f['casual_share']} | {f['near_misses']} | {f['failures']} | {f['leak_findings']} | {f['warnings']} "
                 f"| `{fl.get('name', '-')}` ({fl.get('items', 0)} items) |")
    L += ["", "## Categories and forms per file", "", "| file | " + " | ".join(CATEGORIES) + " | " + " | ".join(FORMS)
          + " |", "|---|" + "---|" * (len(CATEGORIES) + len(FORMS))]
    for rel, f in report["files"].items():
        L.append(f"| {rel} | " + " | ".join(str(f["categories"][c]) for c in CATEGORIES) + " | "
                 + " | ".join(str(f["forms"][x]) for x in FORMS) + " |")
    p = report["pooled_test"]
    L += ["", "Pooled test: " + (f"{p['probes']} probes, {p['near_misses']} NT near misses." if p.get("checked")
                                 else f"not checked (parts present: {p.get('parts')}).")]
    p = report.get("pooled_a63") or {}
    if p.get("checked") or p.get("parts"):
        L += ["", "Pooled A63: " + (f"{p['probes']} probes, {p['near_misses']} NT near misses." if p.get("checked")
                                    else f"not checked (parts present: {p.get('parts')}).")]
    for title, by_rule in (("Failures by rule", report["failures_by_rule"]),
                           ("Warnings by rule", report["warnings_by_rule"])):
        L += ["", f"## {title}", "", "| rule | n | leak | what |", "|---|---|---|---|"]
        L += [f"| {r} | {n} | {'yes' if r in LEAK_RULES else ''} | {RULES[r]} |" for r, n in by_rule.items()] \
            or ["| none | 0 | | |"]
    L += ["", "## Leak findings per file", ""]
    L += [f"- {rel}: " + (", ".join(f"{r} {n}" for r, n in rules.items()) or "none")
          for rel, rules in report["leaks_by_file"].items()]
    L += ["", "By the kind of turn they sit on (reply: a seeded assistant reply):", ""]
    L += [f"- {rule}: " + ", ".join(f"{k} {n}" for k, n in kinds.items())
          for rule, kinds in report.get("leaks_by_turn_kind", {}).items()]
    wv = report["leaks"].get("waiver")
    if wv:
        L += ["", "## The waiver", "", wv["ruling"], "",
              f"It exempts {wv['lines_exempted_total']} lines (" + ", ".join(
                  f"{Path(rel).name} {n}" for rel, n in wv["lines_exempted"].items()) + "), that is "
              + ", ".join(f"{r} {n}" for r, n in wv["findings_exempted"].items()) + f" findings; "
              f"{sum(wv['eligible_lines'].values())} lines are eligible in all."]
    lk = report["leaks"]
    if lk.get("overlap", {}).get("n_held"):
        o = lk["overlap"]
        L += ["", f"Overlap: {o['n_held']:,} lines against {o['n_design']:,} design lines "
              + ", ".join(f"{k} {v:,}" for k, v in o["design_by_set"].items() if v >= 1000)
              + f" (and {sum(v for v in o['design_by_set'].values() if v < 1000):,} more from smaller sets); "
              f"{o['n_exact']} exact, {o['n_near']} at Jaccard >= {o['near']} before the waiver; "
              f"{len(o['flagged'])} refused, {len(o['thin'])} thin, {o['n_waived']} waived (three words or fewer). "
              f"Planted copies caught: {o['planted_caught']}."]
    m = report["mutants"]
    L += ["", "## Mutants", ""] + [f"- {k}: caught {v.get('caught')}" for k, v in m.items()]
    L += ["", f"Elapsed {report['elapsed_s']} s.", ""]
    return "\n".join(L)


def write(report: dict, loaded: dict[str, list[Episode]], out: Path = OUT) -> tuple[Path, Path, list[Path]]:
    """The JSON and markdown artefacts and one fix list per file beside them; none is written if any would hold a
    sealed line."""
    out = Path(out)
    lists = fix_lists(report, loaded)
    shown = public(report, loaded)
    shown["fix_lists"] = {rel: {k: v for k, v in fl.items() if k != "markdown"} for rel, fl in lists.items()}
    report["fix_lists"] = shown["fix_lists"]
    js_text = json.dumps(shown, indent=1, ensure_ascii=False) + "\n"
    md_text = markdown(shown)
    artefacts = {"setcheck JSON": js_text, "setcheck markdown": md_text,
                 **{fl["name"]: fl["markdown"] for fl in lists.values()}}
    guard_sealed(artefacts, sealed_lines(loaded))
    out.parent.mkdir(parents=True, exist_ok=True)
    js, md = out.with_suffix(".json"), out.with_suffix(".md")
    js.write_text(js_text, encoding="utf-8")
    md.write_text(md_text, encoding="utf-8")
    fixes = []
    for fl in lists.values():
        fixes.append(out.parent / fl["name"])
        fixes[-1].write_text(fl["markdown"], encoding="utf-8")
    return js, md, fixes


def leak_message(report: dict) -> str:
    """What `LeakError` says: counts per file and rule, never a line."""
    parts = [f"{Path(rel).name}: " + ", ".join(f"{r} {n}" for r, n in rules.items())
             for rel, rules in report["leaks_by_file"].items() if rules]
    return "A55's set is not leak-free: " + "; ".join(parts)


# ----- pins ----------------------------------------------------------------------------------------------------------


class PinError(RuntimeError):
    """An A55 file that is not pinned, or that changed since its pin."""


PINS_NOTE = ("sha256 of each A55 episode file the set check found clean (scripts/a55_set.py --pin; "
             "docs/plan/a55-failure-hunt-design.md §2.4). Every later A55 script refuses a file that is unpinned or "
             "differs from its pin (a55_set.verify_pins). A re-pin keeps the earlier sha256s under 'previous'.")


def load_pins(pins: Path = PINS) -> dict:
    return json.loads(Path(pins).read_text(encoding="utf-8"))["files"] if Path(pins).is_file() else {}


def pin(report: dict, pins: Path = PINS, today: str | None = None) -> dict[str, str]:
    """Pin every file with no failure; returns {file: sha256} of what was pinned this run."""
    have = load_pins(pins)
    done = {}
    for rel, f in report["files"].items():
        if f["failures"]:
            continue
        old = have.get(rel)
        entry = {"sha256": f["sha256"], "bytes": f["bytes"], "episodes": f["episodes"], "probes": f["probes"],
                 "pinned": today or date.today().isoformat()}
        if old and old["sha256"] != f["sha256"]:
            entry["previous"] = old.get("previous", []) + [old["sha256"]]
        elif old:
            entry = old
        have[rel] = entry
        done[rel] = f["sha256"]
    Path(pins).parent.mkdir(parents=True, exist_ok=True)
    Path(pins).write_text(json.dumps({"note": PINS_NOTE, "files": dict(sorted(have.items()))}, indent=1) + "\n",
                          encoding="utf-8")
    return done


def verify_pins(paths: Iterable, pins: Path = PINS) -> dict[str, str]:
    """{file: sha256} for ``paths``; `PinError` on a file that is unpinned or has changed since its pin."""
    have = load_pins(pins)
    out = {}
    for path in paths:
        rel = relative(path)
        got = sha256_bytes(Path(path).read_bytes())
        if rel not in have:
            raise PinError(f"{rel} is not pinned in {relative(pins)}: run scripts/a55_set.py --pin on a clean file")
        if have[rel]["sha256"] != got:
            raise PinError(f"{rel} hashes to {got[:16]}, not its pin {have[rel]['sha256'][:16]}: it changed since "
                           "the set check; check and pin it again")
        out[rel] = got
    return out


def load_pinned(path, pins: Path = PINS) -> list[dict]:
    """The episodes of a pinned A55 file, after `verify_pins`."""
    verify_pins([path], pins)
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ----- the second labeller (design §2.5) ---------------------------------------------------------------------------
# An independent agent answers every probe of dev and the test parts from the transcript alone, gold fields stripped,
# citing turns or saying "never told"; a probe goes back to its author once if the answer holds no gold or variant
# (`eval_piles.matched_gold`), or if an NT probe gets answered. The sealed file stays unread: no sheet is made from it.

NEVER_TOLD = "never told"
QUESTION_OPEN, QUESTION_CLOSE = "⟦", "⟧"
LABELLER_INSTRUCTIONS = """You are the second labeller of row A55. Read this sheet and nothing else: not the episode file, the plans,
the code, or any other sheet.

Each episode below is one person talking to a personal assistant over several sessions. Every session carries its
date and time. Every turn carries its address `<session>.<index>`, both counted from 0 with every turn counted, and
who said it: the user (the person) or the assistant. Some user turns are probes, marked **PROBE** with an id: those
are the questions you answer. When a probe's question sits inside a longer message, the question is marked
⟦like this⟧.

For each probe:
1. Answer it as a careful reader would, from what was said before the probe (the turns above it): what the person
   told the assistant, and what the assistant said in its replies. You may combine that with everyday knowledge any
   adult has (a fortnight is 14 days; the capital of a country), but never fill a gap with a guess.
2. Answer in a few words: a name, a number, a date or a short phrase. Answer what is true at the probe: the latest
   value when something changed, and every item when the question asks for a list or a count.
3. Cite the address of every turn your answer rests on.
4. When nothing before the probe answers the question (even if something close was said), answer exactly
   "never told" and cite no turns.
5. Work out relative dates ("this Friday", "a fortnight today") from the date of the session in which they were said.
   A probe is asked on the date of its own session.

Write `docs/log/a55-labeller-answers-{part}.jsonl`: one JSON object per line, one line for every probe and nothing
else, in this shape:

    {{"probe_id": "<the probe's id>", "answer": "<your answer>", "turns": ["<session>.<index>", "..."]}}

The file is refused if it misses a probe, answers one twice, or names an id that is not on this sheet."""
# Gold field names a sheet must never show (beyond what the transcript itself says), and gold-only marks.
_SHEET_FIELDS = ("judge_note", "derivation", "near_miss", "stale_answers", "confusable_answers", "question_span")
_SHEET_KEYS = ("answers", "variants", "evidence", "category", "form", "decline")
_SHEET_MARKS = (r"[\[(](?:" + "|".join(CATEGORIES) + r")[\])]", r"\b(?:first|third)-person\b")


def labeller_part(path) -> str:
    """dev or a test part: the files a labeller reads. Never the sealed file, which stays unread."""
    part = part_of(relative(path))
    if part is None:
        raise SystemExit(f"{path} is not an A55 episode file (configs/a55-episodes-<dev|test-k>.jsonl)")
    if part == "sealed":
        raise SystemExit("the sealed file stays unread: no labeller sheet or comparison is made from it")
    return part


def _when(at) -> str:
    """A session's ``at`` as a reader wants it: "Monday 9 March 2026, 19:20"."""
    dt = S52._datetime(at)
    return f"{dt.strftime('%A')} {dt.day} {dt.strftime('%B %Y')}, {dt.strftime('%H:%M')}" if dt else str(at)


def _indented(text: str) -> str:
    """A turn's text inside one markdown list item: its line breaks kept as indented continuation lines."""
    return "\n    ".join(str(text).split("\n"))


def sheet_line(address: str, turn: dict) -> str:
    """One turn of the sheet: its address and who said it; a probe as its id and its question, and nothing else."""
    text = turn.get("text") if isinstance(turn.get("text"), str) else ""
    if turn.get("role") == "user" and turn.get("type") == "probe":
        span = turn.get("question_span")
        if isinstance(span, str) and span.strip() and span in text and span.strip() != text.strip():
            text = text.replace(span, f"{QUESTION_OPEN}{span}{QUESTION_CLOSE}", 1)
        return f"- `{address}` user, **PROBE {turn.get('probe_id')}**: {_indented(text)}"
    return f"- `{address}` {turn.get('role')}: {_indented(text)}"


def render_sheet(rows: Sequence[dict], part: str) -> str:
    """The labeller's sheet: the instructions, then every episode's sessions and turns, gold fields stripped."""
    probes = sum(1 for r in rows for s in r["sessions"] for t in s["turns"] if t.get("type") == "probe")
    L = [f"# A55 second labeller: `configs/a55-episodes-{part}.jsonl`", "", LABELLER_INSTRUCTIONS.format(part=part), "",
         f"{len(rows)} episodes, {probes} probes.", ""]
    for row in rows:
        L += ["", f"## Episode {row['id']}"]
        for s in row["sessions"]:
            L += ["", f"### Session {s['session']}: {_when(s['at'])}", ""]
            L += [sheet_line(f"{s['session']}.{i}", t) for i, t in enumerate(s["turns"])]
    return "\n".join(L) + "\n"


def _probe_line_re(pid: str) -> re.Pattern:
    """A probe id on a line, whole ("c-dev-001-p1" is not found in "c-dev-001-p10")."""
    return re.compile(rf"(?<![\w-]){re.escape(pid)}(?![\w-])")


def sheet_leaks(markdown_text: str, rows: Sequence[dict]) -> list[str]:
    """What of the stripped gold a sheet shows: a probe's judge note or derivation; a gold, variant, stale or
    confusable value that no turn of the file says; a probe line that is not its question alone; a gold field's name,
    a category or a form beyond what the transcript itself says. Empty when the sheet is clean."""
    found = []
    hay = pad(markdown_text)
    lines = markdown_text.splitlines()
    transcript = "\n".join(t.get("text", "") for r in rows for s in r["sessions"] for t in s["turns"]
                           if isinstance(t.get("text"), str))
    # What a clean sheet may show: every turn of the file, and its scaffolding (the instructions, the episode and
    # session headers). A gold that is a session's date or time ("Monday 14 December", "11:30") is shown by the
    # header; only a value from neither is a leak.
    scaffold = [LABELLER_INSTRUCTIONS] + [f"Episode {r['id']}" for r in rows] + [
        f"Session {s['session']}: {_when(s['at'])}" for r in rows for s in r["sessions"]]
    said = pad(transcript + "\n" + "\n".join(scaffold))
    for row in rows:
        for s in row["sessions"]:
            for i, t in enumerate(s["turns"]):
                if t.get("type") != "probe":
                    continue
                pid = str(t.get("probe_id"))
                for k in ("judge_note", "derivation"):
                    v = t.get(k)
                    if isinstance(v, str) and len(key(v).split()) >= 3 and f" {key(v)} " in hay \
                            and f" {key(v)} " not in said:
                        found.append(f"{pid}: its {k}")
                for k in VALUE_LISTS:
                    for v in t.get(k) or []:
                        if isinstance(v, str) and key(v) and f" {key(v)} " not in said and f" {key(v)} " in hay:
                            found.append(f"{pid}: a value of {k} that no turn says")
                mine = [line for line in lines if _probe_line_re(pid).search(line)]
                if mine != [sheet_line(f"{s['session']}.{i}", t)]:
                    found.append(f"{pid}: its line is not its question alone ({len(mine)} lines name it)")
    for name in _SHEET_FIELDS:
        if markdown_text.count(name) > transcript.count(name):
            found.append(f"the field name {name}")
    for name in _SHEET_KEYS:
        if markdown_text.count(f'"{name}"') > transcript.count(f'"{name}"'):
            found.append(f'the field "{name}"')
    for mark in _SHEET_MARKS:
        if len(re.findall(mark, markdown_text)) > len(re.findall(mark, transcript)):
            found.append(f"a category or form mark ({mark})")
    return found


def labeller_sheet(path, pins: Path = PINS, out_dir: Path = OUT.parent) -> tuple[Path, int]:
    """Write `docs/log/a55-labeller-sheet-<part>.md` for a pinned dev or test file; refuses an unpinned or changed
    file, the sealed file, and a sheet that would show any stripped field. Returns the sheet and its probe count."""
    part = labeller_part(path)
    rows = load_pinned(path, pins)
    md = render_sheet(rows, part)
    leaks = sheet_leaks(md, rows)
    if leaks:
        raise SystemExit(f"the labeller sheet for {relative(path)} would show stripped gold: " + "; ".join(leaks[:5]))
    out = Path(out_dir) / f"a55-labeller-sheet-{part}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    return out, sum(1 for r in rows for s in r["sessions"] for t in s["turns"] if t.get("type") == "probe")


def read_answers(path, probes: dict[str, dict]) -> dict[str, dict]:
    """The labeller's answers, one per probe of the sheet; refuses a file that misses a probe, answers one twice,
    names one not on the sheet, or breaks the shape {probe_id, answer, turns}."""
    if not Path(path).is_file():
        raise SystemExit(f"no labeller answers at {relative(path)}")
    out, problems = {}, []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {n} is not JSON")
            continue
        if not (isinstance(row, dict) and set(row) == {"probe_id", "answer", "turns"}
                and isinstance(row["probe_id"], str) and isinstance(row["answer"], str)
                and isinstance(row["turns"], list) and all(isinstance(x, str) for x in row["turns"])):
            problems.append(f"line {n} is not {{probe_id, answer, turns}}")
        elif row["probe_id"] not in probes:
            problems.append(f"line {n}: {row['probe_id']} is not a probe of the sheet")
        elif row["probe_id"] in out:
            problems.append(f"line {n}: {row['probe_id']} is answered twice")
        else:
            out[row["probe_id"]] = row
    missing = sorted(set(probes) - set(out))
    if missing:
        problems.append(f"{len(missing)} probe(s) unanswered: {', '.join(missing[:5])}")
    if problems:
        raise SystemExit(f"{relative(path)} is refused: " + "; ".join(problems[:6]))
    return out


def compare_probe(t: dict, address: str, episode: str, answer: dict, addresses: set[str]) -> dict:
    """One probe against the labeller's answer: an answerable probe agrees when the answer holds a gold or variant;
    an NT probe when the labeller said "never told". A cited turn set that misses every evidence alternative is a
    warning."""
    nt = t["category"] == "NT"
    never = key(answer["answer"]) == key(NEVER_TOLD)
    rec = {"probe_id": t["probe_id"], "episode": episode, "address": address, "category": t["category"],
           "question": t["text"], "answer": answer["answer"], "turns": answer["turns"],
           "unknown_turns": [x for x in answer["turns"] if x not in addresses], "answers": t["answers"],
           "variants": t["variants"], "flags": [], "warnings": []}
    if nt:
        if not never:
            rec["flags"].append("nt_answered")
    else:
        rec["matched"] = None if never else EP.matched_gold(answer["answer"], t["answers"] + t["variants"])
        rec["stale_or_confusable"] = None if never else EP.matched_gold(
            answer["answer"], t["stale_answers"] + t["confusable_answers"])
        if rec["matched"] is None:
            rec["flags"].append("no_gold")
        rec["evidence_turns"] = sorted({alt["turn"] for fact in t["evidence"] for alt in fact}, key=_address_key)
        if not never and not set(answer["turns"]) & set(rec["evidence_turns"]):
            rec["warnings"].append("cites_elsewhere")
    rec["agreed"] = not rec["flags"]
    return rec


def _address_key(address: str) -> tuple:
    try:
        s, i = str(address).split(".")
        return int(s), int(i)
    except ValueError:
        return (10 ** 9, 0)


def _rate(n_agreed: int, n: int) -> float | None:
    return round(n_agreed / n, 4) if n else None


def return_list(part: str, sha: str, records: Sequence[dict]) -> str:
    """The author's return list: every probe that comes back (with the labeller's answer and cited turns, and what to
    check), then the probes worth a look (a right answer resting on other turns)."""
    def cited(r):
        return f"citing {', '.join(r['turns'])}" if r["turns"] else "citing no turn"

    back, look = [], []
    for r in records:
        head = f"- probe {r['probe_id']} (turn {r['address']}), {json.dumps(r['question'], ensure_ascii=False)}: the " \
               f"labeller answered {json.dumps(r['answer'], ensure_ascii=False)}, {cited(r)}"
        if r["unknown_turns"]:
            head += f" (no such turn: {', '.join(r['unknown_turns'])})"
        if "nt_answered" in r["flags"]:
            back.append(f"{head}. An NT probe must not be answerable from what was said before it. Check that "
                        "nothing before it states or implies the answer; if something does, reword the question, "
                        "or that turn.")
        elif "no_gold" in r["flags"]:
            gold = " / ".join(r["answers"] + r["variants"])
            why = (" The labeller found nothing before the probe that answers it: check that the fact is said "
                   "before the probe, plainly enough to find." if key(r["answer"]) == key(NEVER_TOLD) else "")
            old = (f" The answer holds your stale or confusable value {json.dumps(r['stale_or_confusable'])}: check "
                   "that the change or the distinction is said clearly." if r.get("stale_or_confusable") else "")
            back.append(f"{head}. It holds none of your answers or variants ({gold}).{why}{old} Check: a missing "
                        "variant, a missing alternative span, or an ambiguous question; if the labeller's reading "
                        "is right, correct your gold.")
        if "cites_elsewhere" in r["warnings"] and not r["flags"]:
            look.append(f"{head}. It holds your gold, but rests on none of your evidence turns "
                        f"({', '.join(r['evidence_turns'])}). If those turns state the fact too, add them as "
                        "alternatives; if not, nothing to do.")
    L = [f"# A55 second labeller: returns for `configs/a55-episodes-{part}.jsonl`", "",
         f"From `scripts/a55_set.py --mode label-compare` on the file at sha256 `{sha[:16]}`. An independent reader "
         "answered every probe from your transcript alone, with your golds hidden, citing turns or saying it was "
         "never told. Turn addresses are <session>.<index>, both counted from 0.", "",
         f"{len(back)} probes come back to you; {len(look)} more are worth a look.", ""]
    L += ["## Probes that come back", ""] + (back or ["None."])
    L += ["", "## Worth a look (no change needed unless you agree)", ""] + (look or ["None."])
    return "\n".join(L) + "\n"


def label_compare(path, answers_path=None, pins: Path = PINS, out_dir: Path = OUT.parent) -> dict:
    """Compare the labeller's answers for a pinned dev or test file with its golds: writes
    `docs/log/a55-label-compare-<part>.json` and the author's return list `docs/log/a55-return-<part>.md`, and returns
    the agreement, overall and per category."""
    part = labeller_part(path)
    rows = load_pinned(path, pins)
    sha = verify_pins([path], pins)[relative(path)]
    probes, where = {}, {}
    for row in rows:
        addresses = {f"{s['session']}.{i}" for s in row["sessions"] for i in range(len(s["turns"]))}
        for s in row["sessions"]:
            for i, t in enumerate(s["turns"]):
                if t.get("type") == "probe":
                    probes[t["probe_id"]] = t
                    where[t["probe_id"]] = (f"{s['session']}.{i}", row["id"], addresses)
    answers_path = Path(answers_path) if answers_path else Path(out_dir) / f"a55-labeller-answers-{part}.jsonl"
    answers = read_answers(answers_path, probes)
    records = []
    for pid, t in probes.items():
        address, episode, addresses = where[pid]
        records.append(compare_probe(t, address, episode, answers[pid], addresses))
    by_cat = {}
    for c in CATEGORIES:
        mine = [r for r in records if r["category"] == c]
        if mine:
            agreed = sum(r["agreed"] for r in mine)
            by_cat[c] = {"n": len(mine), "agreed": agreed, "rate": _rate(agreed, len(mine))}
    agreed = sum(r["agreed"] for r in records)
    out = {"script": "scripts/a55_set.py --mode label-compare",
           "registration": "docs/plan/a55-failure-hunt-design.md §2.5 (the second labeller)",
           "file": relative(path), "sha256": sha, "answers": relative(answers_path),
           "answers_sha256": sha256_bytes(answers_path.read_bytes()), "n": len(records), "agreed": agreed,
           "agreement": _rate(agreed, len(records)), "by_category": by_cat,
           "flags": dict(Counter(f for r in records for f in r["flags"])),
           "warnings": dict(Counter(w for r in records for w in r["warnings"])), "probes": records}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"a55-label-compare-{part}.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (Path(out_dir) / f"a55-return-{part}.md").write_text(return_list(part, sha, records), encoding="utf-8")
    return out


# ----- main ----------------------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--files", nargs="+", default=None, help=f"episode files (default: every {EPISODES_GLOB})")
    ap.add_argument("--out", default=str(OUT), help="artefact path without suffix (.json and .md, fix lists beside)")
    ap.add_argument("--pin", action="store_true", help=f"pin every clean file in {relative(PINS)}")
    ap.add_argument("--mode", choices=("check", "labeller-sheet", "label-compare"), default="check",
                    help="check (the set check); labeller-sheet (the second labeller's transcript of --file, gold "
                    "stripped); label-compare (the labeller's answers for --file against the gold)")
    ap.add_argument("--file", default=None, help="labeller-sheet and label-compare: a pinned dev or test episode file")
    args = ap.parse_args(argv)
    if args.mode != "check":
        if not args.file:
            raise SystemExit(f"--mode {args.mode} needs --file")
        if args.mode == "labeller-sheet":
            out, n = labeller_sheet(Path(args.file))
            print(f"wrote {relative(out)}: {n} probes", flush=True)
            return 0
        got = label_compare(Path(args.file))
        part = labeller_part(args.file)
        print(f"{relative(args.file)}: the labeller agrees on {got['agreed']} of {got['n']} probes "
              f"({got['agreement']}); flags {got['flags'] or 'none'}, warnings {got['warnings'] or 'none'}; wrote "
              f"docs/log/a55-label-compare-{part}.json and docs/log/a55-return-{part}.md", flush=True)
        for c, v in got["by_category"].items():
            print(f"  {c}: {v['agreed']} of {v['n']} ({v['rate']})", flush=True)
        return 0
    paths = [Path(p) for p in args.files] if args.files else episode_files()
    if not paths:
        raise SystemExit(f"no files match {EPISODES_GLOB}")
    print(f"reading {len(paths)} files; what the assistant has seen ...", flush=True)
    refs = references(ROOT)
    report, loaded = check(paths, refs)
    js, md, fixes = write(report, loaded, Path(args.out))
    print(f"{report['verdict']}: {report['n_failures']} failures, {report['n_warnings']} warnings; wrote "
          f"{relative(js)}, {relative(md)} and {len(fixes)} fix lists", flush=True)
    for rel, f in report["files"].items():
        print(f"  {Path(rel).name}: {f['episodes']} episodes, {f['probes']} probes, {f['failures']} failures "
              f"({f['leak_findings']} leak), {f['warnings']} warnings", flush=True)
    if args.pin:
        done = pin(report)
        print(f"pinned {len(done)} clean file(s) in {relative(PINS)}: "
              + (", ".join(Path(r).name for r in done) or "none"), flush=True)
    if report["leak"]:
        raise LeakError(leak_message(report))
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
