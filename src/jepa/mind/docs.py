"""Row A52 slices 1-3: a pasted document remembered by its card, found again by reference, and told news attached
to it as dated notes (`docs/plan/a52-architecture.md` §§1-3 and 6; decision 44; the registration in
`docs/plan/endgame.md`, "A52 slices 1–3, pre-registered 2026-10-06 before any code").

**Why a store beside the memory** (the architecture, §0). A paste is not kept by the latent memory: an unconsolidated
line is evicted about 1,100 ticks after it was written (A50's 64k pastes lost a median 1,871 of 5,077 lines during
their own ingest), a told sentence within cosine 0.95 overwrites a pasted line in place, and a later paste relabels a
line it repeats. So a document gets a **document store**, `DocStore`, saved beside the memory file as
``<memory>.docs.npz`` (`system.docs_path`, beside `system.said_path`). It holds the truth about a document's words,
dates and links: every part in full, whatever the memory evicts, and a deletion reaches it (decision 44.3). It holds
text and keys only, no latents, keyed by the backbone (`memory.key_id`), so it survives a reader swap. The latent
memory is not changed: it stays the index and the reader's world, and dates are never a retrieval key there
(decision 44.1 scopes decisions 2 and 6 to it; here dates are filters and answers).

**Slice 1, the card** (`Doc`, `new_doc`, `card_text`). Built at paste time, the cheapest version as registered: a rule
title (`doc_title`), the first two sentences as the gist (`head_gist`), the kind by rule (`doc_kind`), the wall-clock
date and the size, and no model call. The card is never a latent entry: shown as text it gains nothing from a
reader's states, it would take one of the k = 4 recall slots, and a reconstruction would garble it. ``card_key`` is
the key of `card_text`, used only to find the document again (slice 2). The model's gist is an option of
`system.Mind` (``doc_cards="model"``, through `bridge.TextBridge.write_many`).

**Slice 2, references and focus** (`doc_reference`, `DocStore.resolve`, `DocFocus`, `closing_remark`). A turn that
names a pasted document ("do you remember the book I pasted a week ago?") is read by rule, its date phrase by
`when.parse_when`, and resolved over the cards by a date filter (widened once when it holds nothing), a soft kind
match and the key score. Cheapest version: date and kind filters plus the card key only, a fixed 3-turn focus, no
listing. Amended before test (amendment 3, 2026-10-06): a document named by its order or version ("the first
article", "the revised plan", "the february draft") is resolved by paste order within the kind (`ORDER_WORDS`).

**Slice 3, dated notes** (`attach`, `DocStore.live_notes`, `collapse_notes`). A told turn about a document ("they
changed the ending, Mara dies") is written as a note: a told entry whose source is ``note:<doc_id>``, which keeps its
words (decision 44.2) and bypasses the write gate (44.4); its life is its entry's. The original is never changed:
parts are written once, notes are separate entries. The view shows only the newest note on each topic, last, dated.

Numpy and the standard library at import (with `system`'s line rules and A42's view, which are numpy too).
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from .bridge import STOPWORDS
from .memory import PASTE_PREFIX, EncoderMismatch
from .system import (PASTE_DOC_MARK, PASTE_NOTE_TEXT, _after_fillers, asks_back, casual_text,  # noqa: F401
                     code_line, docs_path, find_tables, is_question_v2, is_request_v3, option_line, paste_of,
                     table_cells)
from .when import MONTHS, WEEKDAYS, Window, parse_when

DOCS_FORMAT = "jepa.mind.docs/1"
# A note's ``source``: this, then its document's id (slice 3). Not the paste prefix, so A42's paste rules leave a note
# alone: notes supersede and merge with each other and with told entries exactly as told entries do.
NOTE_PREFIX = "note:"
DOC_KINDS = ("story", "article", "code", "table", "list", "chat", "email", "text")
# The title rule's first line: at most this many words, with no closing stop (the architecture, §1).
TITLE_MAX_WORDS = 12
# What a paste with no rule title is called: its first line's opening words, marked as cut.
HEAD_TITLE_WORDS = 8
# The cheapest gist: the first two sentences (units), cut at this many words so a table row or a run-on cannot fill a
# card. A guess, not a measurement; the card shows where its gist came from (``gist_from``).
GIST_UNITS = 2
GIST_MAX_WORDS = 60
# The fixed focus of the cheapest version (slice 2): it lapses after this many turns with no reference, reading task
# or note on it (amendment 1, 2026-10-06: a plain recall hit no longer counts), and after a wall-clock gap longer than
# this.
FOCUS_TURNS = 3
FOCUS_GAP_S = 2 * 3600.0
# Amendment 7 (2026-10-06): a document longer than its reading view is seeded with this many of its best-matching
# lines, not the recall's k (4): 5 of dev's DL and RS misses were long books whose 1,000-token view lacked the line.
LONG_SEED_LINES = 8
# Amendment 1b (2026-10-07): a focus reading also needs the focused document's best recall score at least this (and
# the turn to ask something, `asks_something`); None turns focus readings off, references only. Picked by the rule
# fixed before it was read -- the smallest on a 0.01 grid at which the CPU replay of dev holds both guards, at most
# 6 of 120 gold-unfocused turns and 3 of 60 pile fillers read -- in docs/log/a52-replay.json (scripts/a52_replay.py):
# 0.60, where 0 of 120 and 3 of 60 are read, and 69 of dev's 132 document probes still are (23 by focus, 46 by
# reference; 70 with no cut).
FOCUS_READ_TAU: float | None = 0.60
# The kind rule's shares (a guess, as registered: "a rule from the ratios"): a kind holds when at least this share of
# a paste's non-empty lines are of it; dialogue is a story at a fifth of the lines.
KIND_SHARE = 0.5
DIALOGUE_SHARE = 0.2

# ----- the reference rule's words (the architecture, §2) -----------------------------------------------------------
# A kind noun names the kind of document it means; None means any kind. "document" is "doc" written out.
KIND_NOUNS = {
    "book": "story", "books": "story", "story": "story", "stories": "story", "chapter": "story", "chapters": "story",
    "article": "article", "articles": "article", "paper": "article", "papers": "article",
    "code": "code",
    "table": "table", "tables": "table", "spreadsheet": "table", "spreadsheets": "table", "data": "table",
    "list": "list", "lists": "list",
    "email": "email", "emails": "email",
    "transcript": "chat", "transcripts": "chat",
    "project": None, "projects": None, "file": None, "files": None, "doc": None, "docs": None, "document": None,
    "documents": None, "text": None, "texts": None, "notes": None, "log": None, "logs": None,
    # Amendment 3 (2026-10-06): the nouns a version is named by ("the revised plan", "that first draft").
    "plan": None, "plans": None, "draft": None, "drafts": None, "version": None, "versions": None,
    "itinerary": None, "itineraries": None,
}
OBJECT_WORDS = frozenset(KIND_NOUNS) | frozenset({"one", "ones", "thing", "things"})
# Amendment 3: a document named by its place among the pastes ("the first article", "the revised plan", "the earlier
# one"), resolved by paste order within the kind (`DocStore.resolve`): the index into that order, oldest first, -1 the
# newest. A month before a kind noun ("the february draft") names a version by its month instead (`_order_of`).
ORDER_WORDS = {"first": 0, "original": 0, "initial": 0, "earliest": 0, "earlier": 0, "older": 0, "oldest": 0,
               "second": 1, "third": 2, "fourth": 3,
               "revised": -1, "updated": -1, "newer": -1, "newest": -1, "later": -1, "latest": -1, "new": -1,
               "last": -1}
# "the new one" and "the last one" are said of too much besides a paste (a phone, a message, a round of drinks): a bare
# "one" or "thing" takes the other order words only.
LOOSE_ORDER = frozenset({"new", "last"})
# An order word before these names a part of a document, not a document: "the second chapter" is inside the book.
PART_NOUNS = frozenset({"chapter", "chapters"})
# A past hand-over verb. "pasted" and "uploaded" are said only of what the person gave the assistant; "sent", "shared",
# "gave" and "showed" count only with "you" in the three words after them ("the email I sent my boss" is not a
# reference to a paste). Read as the architecture's "hand-over verb": handed over to the assistant.
HANDOVER = frozenset({"pasted", "uploaded"})
HANDOVER_TO_YOU = frozenset({"sent", "shared", "gave", "showed"})
# "remember" or "recall" asked of the assistant: with "you" in the two words before it, or opening the turn.
RECALL_WORDS = frozenset({"remember", "remembered", "recall", "recalled"})
DETERMINERS = frozenset({"the", "that", "this", "those", "these"})
# Closing remarks (the architecture, §2): the focus lapses before such a turn is answered, and it attaches to nothing.
CLOSING_WORDS = frozenset({"nvm", "gtg", "brb", "ttyl", "bye"})
_CANT_TALK = re.compile(r"\bcan'?t\s+talk\b")
# Slice 3's update words (the architecture, §3), their plurals and "came out".
_UPDATE = re.compile(r"\b(chapters?|episodes?|seasons?|sequels?|endings?|authors?|releases?|versions?|updates?|"
                     r"dropped|came\s+out)\b")
# Words a capital letter does not make a name of: the calendar's.
_CALENDAR = frozenset(WEEKDAYS) | frozenset(MONTHS)
# ...and the common words whose capital belongs to the sentence (the read-only audit, 2026-10-06): greetings, answers
# and interjections that open speech, sentence openers, honorifics, code literals and a document's own furniture. Read
# lower-cased beside `bridge.STOPWORDS`, for a document's names and its title words alike.
COMMON_CAPITALS = frozenset("""
good morning afternoon evening night hello hiya howdy thanks thank cheers welcome bye goodbye please sorry pardon
yes yeah yep nope okay well oh ah eh hmm wow alas hey sure fine great right true false none null nil nan self
also still yet maybe perhaps however meanwhile anyway indeed besides today tonight tomorrow yesterday
mr mrs ms miss sir madam dear
note notes page part section chapter figure table total name date time
""".split())
# A capital after these, between the word before and the word, is the sentence's or the clause's: an end of sentence, a
# colon or a semicolon anywhere in the gap; or an opening quote or bracket right before the word ('"Good', "(Note").
_SENTENCE_GAP = re.compile(r"[.!?:;…]")
_OPENING = frozenset("\"“‘'([«")


def header_words(units) -> frozenset:
    """The words of a pasted table's header cells, lower-cased: a unit with a pipe or a tab that splits into two cells
    or more (`system.table_cells`), as `system.paste_units` keeps a header line. A row is written "Kestrel Rovers:
    Played 14, Points 33", so its column names would read as names inside a sentence."""
    out = set()
    for unit in units:
        for sep in ("|", "\t"):
            if sep in unit and len([c for c in table_cells(unit, sep) if c]) >= 2:
                out.update(w.lower() for w in re.findall(r"[A-Za-z]+", unit))
    return frozenset(out)

# ----- the attachment variants (slice 3) ---------------------------------------------------------------------------
NOTES_RULE, NOTES_SIM, NOTES_MARGIN = "rule", "sim", "margin"
NOTE_VARIANTS = (NOTES_RULE, NOTES_SIM, NOTES_MARGIN)
# The margin variant's question (amendment 5, 2026-10-06): the candidates' card lines as a choice among them or none
# (`attach_question`), each candidate's first-token margin read on its number (`bridge.TextBridge.choice_margins`). It
# replaced a yes/no question on each candidate's title alone, which tied same-title twins: at dev's picked cut it
# linked 1 of 50.
ATTACH_CHOICE = ("The person pasted these documents earlier:\n{options}\n\nNow they wrote this message:\n{message}\n\n"
                 "Which of the documents is the message about? Reply with its number only, or 0 if it is about none "
                 "of them.")
# One digit a candidate, so each answer is one token: at most nine candidates are shown, the focus always among them.
ATTACH_CHOICES = 9

# ----- what the model is shown --------------------------------------------------------------------------------------
# The card line heads a document's view, with today's date after it (the architecture, §§1-2).
CARD_LINE = '(The person pasted this {kind} {when}: "{title}", {words} words.{gist})'
CARD_GIST = {"head": " It opens: {gist}", "model": " In short: {gist}"}
TODAY_LINE = "(Today is {when}.)"
UNDATED = "before dates were kept"
# Slice 3's view of the notes, and the sentence the slice registered for the reading task.
NOTES_HEAD = "(Later, the person told you, newest last:)"
NOTES_TEXT = ("Answer from the text and the later notes above; where a note changes what the text says, give both "
              "with their dates.")
# A reading task's told memories and self slot (the registration: they stay in the call, under this line).
TOLD_HEAD = "Things the person told you:"
# What the chat prompt is shown when a turn named a document and none matched (slice 2's A3 for documents).
NONE_MATCHED = "(The person asked about a document they pasted, and none matches. What they pasted: {listing}.)"
# What a reading task's view says when the reference's date window held nothing and was widened once (registered:
# "the window widens once, and the reply says so"; the read-only audit, 2026-10-06).
WIDENED_LINE = "(Nothing the person pasted falls exactly in that time; the nearest is from {when}.)"
NOTE_ACK = 'Noted, about {titles}.'


def note_source(doc_id: int) -> str:
    """The ``source`` every note on document ``doc_id`` is written with."""
    return f"{NOTE_PREFIX}{int(doc_id)}"


def note_of(source) -> int | None:
    """The document a note's ``source`` names, or None for anything that is not a note."""
    text = str(source or "")
    if not text.startswith(NOTE_PREFIX):
        return None
    try:
        return int(text[len(NOTE_PREFIX):])
    except ValueError:
        return None


def when_text(unix: float | None, tz=None) -> str:
    """A date as the views say it, in ``tz`` (the clock's zone): "Tuesday 4 March 2025, 19:40". English names
    whatever the machine's locale, so two machines write one prompt."""
    if unix is None:
        return UNDATED
    t = datetime.fromtimestamp(float(unix), tz)
    return f"{WEEKDAYS[t.weekday()].title()} {t.day} {MONTHS[t.month - 1].title()} {t.year}, {t:%H:%M}"


def _tokens(text: str) -> list[str]:
    """Lower-case words with apostrophes dropped first, so "can't" is "cant" and "Mara's" is "maras": how the
    reference rule reads a turn."""
    return re.findall(r"[a-z0-9]+", str(text).lower().replace("'", "").replace("’", ""))


def _words(text: str) -> list[str]:
    """Lower-case words split at every other character, an apostrophe included, so "Mara's" holds "mara": how a
    document's names and title words are matched, as `Doc.names` reads them out of its text."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


# ----- slice 1: the card ------------------------------------------------------------------------------------------

_TITLE_LINE = re.compile(r"^\s*title\s*:\s*(\S.*?)\s*$", re.IGNORECASE)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(\S.*?)\s*#*\s*$")
_DEF = re.compile(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)")
_CHAPTER = re.compile(r"^\s*(?:chapter|chap\.)\s+(?:[0-9]+|[ivxlcdm]+|[a-z]+)\b[^\n]{0,60}$", re.IGNORECASE | re.MULTILINE)
_DIALOGUE = re.compile(r"^\s*(?:[\"“”‘']|—|--)")


def doc_kind(text: str) -> str:
    """A paste's kind by rule (the architecture, §1): code, table or list when that share of its non-empty lines are
    code lines (`system.code_line`), table rows (`system.find_tables`) or options and list items
    (`system.option_line`); a story when it has a chapter heading or a fifth of its lines open with dialogue; text
    otherwise. The model breaks ties in the architecture; the cheapest version has no model, so a tie is "text"."""
    raw = str(text).splitlines()
    lines = [ln for ln in raw if ln.strip()]
    if not lines:
        return "text"
    n = float(len(lines))
    rows, _ = find_tables(raw)
    shares = {"code": sum(code_line(ln) for ln in lines) / n, "table": len(rows) / n,
              "list": sum(option_line(ln) for ln in lines) / n}
    best = max(shares.values())
    held = [k for k, v in shares.items() if v >= KIND_SHARE and v == best]
    if len(held) == 1:
        return held[0]
    if not held and (_CHAPTER.search(str(text)) or sum(bool(_DIALOGUE.match(ln)) for ln in lines) / n >= DIALOGUE_SHARE):
        return "story"
    return "text"


def doc_title(text: str, kind: str) -> tuple[str, str]:
    """A paste's title by rule, and where it came from (the architecture, §1): a "Title:" line or a markdown heading
    among the first three non-empty lines, a code file's first ``def`` or ``class``, or a first line of at most
    `TITLE_MAX_WORDS` words with no closing stop, each ``"text"``. With none of those the first line's opening words
    stand in, marked as cut, with ``"head"``."""
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if not lines:
        return "", "head"
    for ln in lines[:3]:
        found = _TITLE_LINE.match(ln)
        if found:
            return found.group(1), "text"
        found = _HEADING.match(ln)
        if found and kind != "code":   # in code a "#" line is a comment
            return found.group(1), "text"
    if kind == "code":
        for ln in lines:
            found = _DEF.match(ln)
            if found:
                return f"{found.group(1)} {found.group(2)}", "text"
    first = lines[0]
    if len(first.split()) <= TITLE_MAX_WORDS and first[-1] not in ".!?":
        return first, "text"
    head = first.split()[:HEAD_TITLE_WORDS]
    return " ".join(head) + (" ..." if len(first.split()) > HEAD_TITLE_WORDS else ""), "head"


def _bare(line: str) -> str:
    """A line without the "Title:" or markdown "#" a title rule may have read it through."""
    found = _TITLE_LINE.match(line) or _HEADING.match(line)
    return found.group(1).strip() if found else str(line).strip()


def head_gist(units: list[str], title: str) -> str:
    """The cheapest gist: the paste's first `GIST_UNITS` sentences, the title line itself left out, cut at
    `GIST_MAX_WORDS` words."""
    kept: list[str] = []
    for unit in units:
        u = str(unit).strip()
        if not u or (not kept and _bare(u) == str(title).strip()):
            continue
        kept.append(u)
        if len(kept) == GIST_UNITS:
            break
    said = " ".join(kept).split()
    return " ".join(said[:GIST_MAX_WORDS]) + (" ..." if len(said) > GIST_MAX_WORDS else "")


# ``doc_cards="model"`` (an option, the architecture §1): one call over the paste's head and tail, at most this many
# new tokens, no clock (`bridge.TextBridge.write_many`).
GIST_HEAD_TOKENS = 1500
GIST_TAIL_TOKENS = 500
GIST_NEW_TOKENS = 80
GIST_PROMPT = ("Here is {what} a text a person pasted.\n\n{text}\n\nIn one or two plain sentences, say what this text "
               "is and what it is about. Reply with those sentences only.")
TITLE_GIST_PROMPT = ("Here is {what} a text a person pasted.\n\n{text}\n\nReply in two lines: first \"Title:\" and a "
                     "short title for it, then \"Gist:\" and one or two plain sentences saying what it is and what it is "
                     "about.")


def gist_prompt(doc: "Doc", count: Callable[[str], int]) -> tuple[str, bool]:
    """The model gist's prompt over ``doc``'s head (at most `GIST_HEAD_TOKENS`) and tail (at most
    `GIST_TAIL_TOKENS`), whole units each, with `system.PASTE_GAP` between; and whether it asks for a title too
    (when the rule found none)."""
    units = doc.units
    head, used = [], 0
    for u in units:
        used += int(count(u)) + 1
        if used > GIST_HEAD_TOKENS:
            break
        head.append(u)
    tail, used = [], 0
    for u in reversed(units[len(head):]):
        used += int(count(u)) + 1
        if used > GIST_TAIL_TOKENS:
            break
        tail.insert(0, u)
    whole = len(head) + len(tail) == len(units)
    text = "\n".join(head + tail) if whole else "\n".join([*head, "...", *tail])
    need_title = doc.title_from != "text"
    what = "all of" if whole else "the beginning and the end of"
    return (TITLE_GIST_PROMPT if need_title else GIST_PROMPT).format(what=what, text=text), need_title


def read_gist(reply: str | None, need_title: bool) -> tuple[str | None, str | None]:
    """``(title, gist)`` out of the model's reply to `gist_prompt`: with a title asked for, the "Title:" and "Gist:"
    lines (either None when its line is missing); without, the reply itself. Empty replies give nothing."""
    text = " ".join(str(reply or "").split()) if not need_title else str(reply or "")
    if not text.strip():
        return None, None
    if not need_title:
        return None, text.strip()
    title = re.search(r"^\s*title\s*:\s*(\S.*?)\s*$", text, re.IGNORECASE | re.MULTILINE)
    gist = re.search(r"^\s*gist\s*:\s*(\S.*?)\s*$", text, re.IGNORECASE | re.MULTILINE)
    return (title.group(1).strip('"') if title else None), (gist.group(1) if gist else None)


def _a(kind: str) -> str:
    return f"an {kind}" if kind[:1] in "aeiou" else f"a {kind}"


def card_text(kind: str, title: str, gist: str) -> str:
    """The sentence a card is keyed by (the architecture, §1): "A {kind} the person pasted: {title}. {gist}"."""
    head = f"{_a(kind).capitalize()} the person pasted: {str(title).strip().rstrip('.')}."
    return f"{head} {gist.strip()}" if gist and gist.strip() else head


def _unit_rows(keys, d_key: int) -> np.ndarray:
    """``keys`` as L2-normalised float32 rows ``[n, d_key]``; a zero row stays zero."""
    k = np.asarray(keys, dtype=np.float32).reshape(-1, d_key)
    norms = np.linalg.norm(k, axis=1, keepdims=True)
    return np.where(norms > 0, k / np.where(norms > 0, norms, 1.0), 0.0).astype(np.float32)


@dataclass
class Part:
    """One paste of a document: its id, when it came, and every unit of it as written, with the entry each unit was
    written to (None where none was). Written once and never edited; only a deletion reaches it."""

    paste: int
    at: float | None
    at_iso: str | None
    units: list[str]
    entry_ids: list[int | None]

    def record(self) -> dict:
        return {"paste": self.paste, "at": self.at, "at_iso": self.at_iso, "units": list(self.units),
                "entry_ids": list(self.entry_ids)}


@dataclass
class Doc:
    """A document's card and its parts (the architecture, §1). ``doc_id`` is its first paste's id. ``unit_keys`` holds
    one row per unit, in the parts' order; ``card_key`` is the key of `card_text`. ``notes`` logs ``{entry_id, at,
    at_iso}`` per note written to it (slice 3); a note's words and life are its entry's (`DocStore.live_notes`)."""

    doc_id: int
    title: str
    title_from: str
    kind: str
    gist: str
    gist_from: str
    made_at: float | None
    made_iso: str | None
    n_units: int
    n_words: int
    n_tokens: int | None
    parts: list[Part]
    unit_keys: np.ndarray
    card_key: np.ndarray
    notes: list[dict] = field(default_factory=list)
    backfilled: bool = False
    _names: frozenset | None = field(default=None, repr=False, compare=False)

    @property
    def units(self) -> list[str]:
        return [u for p in self.parts for u in p.units]

    @property
    def entry_ids(self) -> list[int | None]:
        return [i for p in self.parts for i in p.entry_ids]

    @property
    def pastes(self) -> list[int]:
        return [p.paste for p in self.parts]

    def card(self) -> str:
        return card_text(self.kind, self.title, self.gist)

    def score(self, q: np.ndarray) -> float:
        """The reference score (the architecture, §1): the larger of the question's cosine to the card's key and its
        best cosine to a unit's key."""
        best = float(self.card_key @ q)
        if len(self.unit_keys):
            best = max(best, float((self.unit_keys @ q).max()))
        return best

    def names(self) -> frozenset:
        """Words written with a capital inside a sentence of the document -- its names, as the attach rule reads
        them -- lower-cased, three letters or more. A capital that belongs to the sentence makes no name (the read-only
        audit, 2026-10-06): a word that opens a unit, a sentence, a clause after a colon, or quoted speech ('She said,
        "Good morning."'); a table's header cell (`header_words`); a function word, the calendar's, or a common
        capitalised word (`COMMON_CAPITALS`: "Thanks", "None"). A name after a closing quote ('"Hello," Odile said')
        is still one."""
        if self._names is None:
            headers = header_words(self.units)
            out = set()
            for unit in self.units:
                end = 0
                for j, m in enumerate(re.finditer(r"[A-Za-z]+", unit)):
                    tok, low, gap = m.group(0), m.group(0).lower(), unit[end:m.start()]
                    end = m.end()
                    opens = j == 0 or bool(_SENTENCE_GAP.search(gap)) or gap[-1:] in _OPENING
                    if (not opens and tok[0].isupper() and len(tok) >= 3 and low not in STOPWORDS
                            and low not in _CALENDAR and low not in COMMON_CAPITALS and low not in headers):
                        out.add(low)
            self._names = frozenset(out)
        return self._names

    def title_words(self) -> frozenset:
        """The title's words, lower-cased, three letters or more, not function words or common capitalised words."""
        return frozenset(w for w in _words(self.title) if len(w) >= 3 and w not in STOPWORDS
                         and w not in COMMON_CAPITALS)

    def summary(self) -> dict:
        """The card as an artefact or ``/docs`` reads it: everything but the parts' words and the keys."""
        return {"doc_id": self.doc_id, "title": self.title, "title_from": self.title_from, "kind": self.kind,
                "gist": self.gist, "gist_from": self.gist_from, "made_at": self.made_at, "made_iso": self.made_iso,
                "units": self.n_units, "words": self.n_words, "tokens": self.n_tokens, "pastes": self.pastes,
                "notes": len(self.notes), "backfilled": self.backfilled}

    def record(self) -> dict:
        return {**self.summary(), "parts": [p.record() for p in self.parts], "notes": [dict(n) for n in self.notes]}

    def resize(self, count: Callable[[str], int] | None) -> None:
        """Sizes again from the parts, after a deletion took a unit out."""
        units = self.units
        self.n_units = len(units)
        self.n_words = sum(len(u.split()) for u in units)
        self.n_tokens = None if count is None else int(count("\n".join(units)))
        self._names = None


def new_doc(*, paste: int, text: str, units: list[str], entry_ids: list, keys, when: datetime | None,
            count: Callable[[str], int] | None, d_key: int) -> Doc:
    """The card of one paste, by rule (slice 1's cheapest version): kind, title and gist from the text, the size, the
    date from ``when`` (an aware ``datetime``; None for a backfilled card, which has no date). ``card_key`` is left
    zero for the caller, who holds the encoder."""
    units = [str(u) for u in units]
    kind = doc_kind(text)
    title, title_from = doc_title(text, kind)
    unix = None if when is None else float(when.timestamp())
    iso = None if when is None else when.isoformat()
    part = Part(int(paste), unix, iso, units, [None if i is None else int(i) for i in entry_ids])
    doc = Doc(doc_id=int(paste), title=title, title_from=title_from, kind=kind, gist=head_gist(units, title),
              gist_from="head", made_at=unix, made_iso=iso, n_units=0, n_words=0, n_tokens=None, parts=[part],
              unit_keys=_unit_rows(keys, d_key) if len(units) else np.zeros((0, d_key), np.float32),
              card_key=np.zeros(d_key, np.float32))
    doc.resize(count)
    return doc


def card_line(doc: Doc, tz=None) -> str:
    """The line that heads a document's view: kind, date, title, size and gist (`CARD_LINE`)."""
    when = UNDATED if doc.made_at is None else f"on {when_text(doc.made_at, tz)}"
    gist = CARD_GIST.get(doc.gist_from, CARD_GIST["head"]).format(gist=doc.gist) if doc.gist else ""
    return CARD_LINE.format(kind=doc.kind, when=when, title=doc.title, words=f"{doc.n_words:,}", gist=gist)


def today_line(now: datetime) -> str:
    return TODAY_LINE.format(when=when_text(now.timestamp(), now.tzinfo))


def with_head(view: str, head: list[str], tail: list[str] = ()) -> str:
    """A42's document view (`system.paste_document`) with ``head`` lines put after its mark and ``tail`` lines after
    its body: the card line and today's date, then the paste's lines, then the notes."""
    mark, _, body = str(view).partition("\n")
    if mark != PASTE_DOC_MARK:
        raise ValueError(f"not a document view (it does not open with {PASTE_DOC_MARK!r}): {str(view)[:80]!r}")
    return "\n".join([mark, *head, *([body] if body else []), *tail])


# ----- the store ---------------------------------------------------------------------------------------------------

class DocStore:
    """Every document pasted into one memory, with its card, its parts in full and its notes' log.

    ``key_id`` is the backbone the keys are in (`memory.key_id`), checked when a saved store is opened: a key is an
    address only under the encoder that made it. Saved atomically (`save`) as ``<memory>.docs.npz``: the words and
    the records in a JSON header, the keys as two float32 arrays."""

    def __init__(self, d_key: int, key_id: str | None = None) -> None:
        self.d_key = int(d_key)
        self.key_id = None if key_id is None else str(key_id)
        self.docs: list[Doc] = []

    def __len__(self) -> int:
        return len(self.docs)

    def __iter__(self):
        return iter(self.docs)

    def get(self, doc_id) -> Doc | None:
        return next((d for d in self.docs if d.doc_id == int(doc_id)), None)

    def of_paste(self, paste) -> Doc | None:
        """The document one of whose parts is paste ``paste``."""
        return next((d for d in self.docs if int(paste) in d.pastes), None)

    def of_source(self, source) -> Doc | None:
        """The document an entry's ``source`` belongs to: a pasted line's paste, or a note's document."""
        paste = paste_of(source)
        if paste is not None:
            return self.of_paste(paste)
        doc = note_of(source)
        return None if doc is None else self.get(doc)

    def add(self, doc: Doc) -> Doc:
        if self.get(doc.doc_id) is not None:
            raise ValueError(f"the store already holds document {doc.doc_id}")
        if doc.unit_keys.shape[1:] != (self.d_key,) or doc.card_key.shape != (self.d_key,):
            raise ValueError(f"a card's keys are {self.d_key}-dimensional")
        self.docs.append(doc)
        return doc

    def delete(self, doc_id) -> Doc | None:
        doc = self.get(doc_id)
        if doc is not None:
            self.docs.remove(doc)
        return doc

    def forget_unit(self, entry_id: int, count: Callable[[str], int] | None = None) -> list[Doc]:
        """Take out every unit written to entry ``entry_id``, its words and its key, from every part that holds it: a
        deletion reaches every copy (A17's lesson). A document left with no unit is removed. Returns the documents
        changed and still held, whose cards the caller writes again (a gist may quote the forgotten line)."""
        changed: list[Doc] = []
        for doc in list(self.docs):
            keep, row, hit = [], 0, False
            for part in doc.parts:
                units, ids = [], []
                for unit, eid in zip(part.units, part.entry_ids):
                    if eid is not None and int(eid) == int(entry_id):
                        hit = True
                    else:
                        units.append(unit)
                        ids.append(eid)
                        keep.append(row)
                    row += 1
                part.units, part.entry_ids = units, ids
            if not hit:
                continue
            doc.unit_keys = doc.unit_keys[keep] if keep else np.zeros((0, self.d_key), np.float32)
            doc.parts = [p for p in doc.parts if p.units]
            if not doc.parts:
                self.docs.remove(doc)
                continue
            doc.resize(count)
            changed.append(doc)
        return changed

    def add_note(self, doc_id: int, entry_id: int, when: datetime) -> None:
        """Log a note: its entry and its date. A note written at an entry another note already holds (the same address,
        changed in place) is that note again, dated now; one moved to another document leaves the first's log."""
        doc = self.get(doc_id)
        if doc is None:
            raise ValueError(f"no document {doc_id} to note")
        self.drop_note(entry_id)
        doc.notes.append({"entry_id": int(entry_id), "at": float(when.timestamp()), "at_iso": when.isoformat()})

    def index_lost(self, doc: Doc, memory) -> int:
        """Units of ``doc`` whose entry is no longer the pasted line it was written as -- evicted, forgotten, overwritten
        by a told sentence or a note, superseded at sleep, or relabelled by a later paste (the architecture, §3:
        "these losses are reported as ``docs.index_lost``"). The store keeps their words; the memory's index lost them."""
        live = {(m.entry_id, m.source) for store in (memory.fast, memory.slow) for m in store.meta
                if str(m.source).startswith(PASTE_PREFIX)}
        return sum((eid, f"{PASTE_PREFIX}{part.paste}") not in live
                   for part in doc.parts for eid in part.entry_ids if eid is not None)

    def drop_note(self, entry_id: int) -> bool:
        for doc in self.docs:
            kept = [n for n in doc.notes if n["entry_id"] != int(entry_id)]
            if len(kept) != len(doc.notes):
                doc.notes = kept
                return True
        return False

    def live_notes(self, doc: Doc, memory) -> list[dict]:
        """The notes of ``doc`` as the memory holds them now (slice 3): every live, unretired entry whose source is
        `note_source` of it, with its words, its last tick, its date (`LatentMemory.wall_at` of that tick, else the
        logged date) and its key, oldest first. The log is pruned to these, so a forgotten, superseded or overwritten
        note leaves the card the next time it is read."""
        src = note_source(doc.doc_id)
        logged = {n["entry_id"]: n for n in doc.notes}
        rows = []
        for store in (memory.fast, memory.slow):
            for row, meta in enumerate(store.meta):
                if meta.source == src and not meta.retired and meta.kept_text is not None:
                    at = memory.wall_at(meta.t_last)
                    if at is None and meta.entry_id in logged:
                        at = logged[meta.entry_id]["at"]
                    rows.append({"entry_id": int(meta.entry_id), "text": meta.kept_text, "t_last": int(meta.t_last),
                                 "at": at, "key": np.array(store.keys[row], dtype=np.float32)})
        rows.sort(key=lambda r: (r["t_last"], r["entry_id"]))
        live = {r["entry_id"] for r in rows}
        doc.notes = [n for n in doc.notes if n["entry_id"] in live]
        return rows

    def resolve(self, ref: "Ref", qkey, now: datetime, *, floor: float) -> dict:
        """The document ``ref`` names (the architecture, §2, cheapest version): the cards inside its date window
        (widened once when none is, and the record says so), those of its kind when any is (a soft match), and the
        best by `Doc.score`, newer first on a tie, if that score reaches ``floor`` -- the recall floor (the read-only
        audit, 2026-10-06: a reference to something never pasted names no card, which is PH's mechanism). ``doc`` is
        None and ``named_none`` True when no card is left or the best is under the floor (``below_floor``); the
        caller's view then says what was pasted. ``scores`` are the best three, for the record, either way.

        Amendment 3 (2026-10-06): a reference with an order word takes, among the cards left, the one at that place in
        paste order (`ORDER_WORDS`; a place past the last names none, ``order["past"]``: "the third one" of two), and a
        month-named version ("the february draft") the card pasted nearest that month, the better key score on a tie.
        The floor still reads the best score: a reference no pasted card matches names none, whatever its order."""
        out = {"doc": None, "named_none": False, "window": None, "widened": False, "kind_matched": None,
               "candidates": 0, "scores": [], "floor": float(floor), "below_floor": False, "order": None}
        cands = list(self.docs)
        if ref.window is not None:
            window = ref.window
            inside = [d for d in cands if d.made_at is not None and d.made_at in window]
            if not inside:
                window = window.widen()
                inside = [d for d in cands if d.made_at is not None and d.made_at in window]
            out["window"], out["widened"] = window.record(), window.widened
            cands = inside
        if ref.kind is not None and cands:
            same = [d for d in cands if d.kind == ref.kind]
            out["kind_matched"] = bool(same)
            cands = same or cands
        out["candidates"] = len(cands)
        if not cands:
            out["named_none"] = True
            return out
        q = _unit_rows(qkey, self.d_key)[0]
        scored = sorted(((d.score(q), d) for d in cands),
                        key=lambda p: (-p[0], -(p[1].made_at if p[1].made_at is not None else -math.inf), -p[1].doc_id))
        out["scores"] = [[d.doc_id, round(float(s), 6)] for s, d in scored[:3]]
        if scored[0][0] < float(floor):
            out["named_none"] = out["below_floor"] = True
            return out
        if ref.order is None or (ref.order not in ORDER_WORDS and ref.window is None):
            out["doc"] = scored[0][1].doc_id
            return out
        if ref.order in ORDER_WORDS:
            # Paste order: a document's id is the memory's clock at its first paste, which only moves forward.
            ranked = sorted(cands, key=lambda d: d.doc_id)
            at = ORDER_WORDS[ref.order]
            out["order"] = {"word": ref.order, "index": at, "of": len(ranked), "past": at >= len(ranked)}
            if at >= len(ranked):
                out["named_none"] = True
                return out
            out["doc"] = ranked[at].doc_id
            return out
        # A month-named version: the card pasted nearest the month, read against the window as the turn named it.
        lo, hi = ref.window.lo.timestamp(), ref.window.hi.timestamp()
        gap = {d.doc_id: (math.inf if d.made_at is None else max(0.0, lo - d.made_at, d.made_at - hi)) for d in cands}
        best = min(scored, key=lambda p: (gap[p[1].doc_id], -p[0]))[1]
        out["order"] = {"word": ref.order, "nearest": best.doc_id, "gap_days": round(gap[best.doc_id] / 86400.0, 3)}
        out["doc"] = best.doc_id
        return out

    def listing(self, tz=None) -> str:
        """Every card in one line, newest last, for the none-matched view."""
        return "; ".join(f'"{d.title}" ({_a(d.kind)}, '
                         + ("undated" if d.made_at is None else when_text(d.made_at, tz)) + ")" for d in self.docs)

    def summary(self) -> dict:
        return {"cards": len(self.docs), "units": sum(d.n_units for d in self.docs),
                "notes_logged": sum(len(d.notes) for d in self.docs), "backfilled": sum(d.backfilled for d in self.docs)}

    # ----- persistence -----------------------------------------------------------------------------------------

    def save(self, path) -> None:
        """One ``.npz`` written beside its destination and moved into place, so a crash mid-save leaves the last one."""
        path = Path(path)
        header = {"format": DOCS_FORMAT, "key_id": self.key_id, "d_key": self.d_key,
                  "docs": [d.record() for d in self.docs]}
        empty = np.zeros((0, self.d_key), np.float32)
        arrays = {"header": np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8),
                  "unit_keys": np.concatenate([d.unit_keys for d in self.docs]) if self.docs else empty,
                  "card_keys": np.stack([d.card_key for d in self.docs]) if self.docs else empty}
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:   # a handle, because ``np.savez`` renames a bare path to ``*.npz``
            np.savez(fh, **arrays)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, *, key_id: str | None = None) -> "DocStore":
        """Open a saved store, refusing one whose keys are another backbone's (when both name theirs)."""
        with np.load(Path(path), allow_pickle=False) as z:
            header = json.loads(z["header"].tobytes().decode("utf-8"))
            if header.get("format") != DOCS_FORMAT:
                raise ValueError(f"{path} is not a {DOCS_FORMAT} file (format {header.get('format')!r})")
            theirs = header.get("key_id")
            if key_id is not None and theirs is not None and "unset" not in (key_id, theirs) and theirs != key_id:
                raise EncoderMismatch(f"{path} holds keys of {theirs!r}, not {key_id!r}: they are addresses in a "
                                      "different space")
            store = cls(int(header["d_key"]), theirs if key_id is None else key_id)
            unit_keys = np.asarray(z["unit_keys"], dtype=np.float32)
            card_keys = np.asarray(z["card_keys"], dtype=np.float32)
        at = 0
        for i, rec in enumerate(header["docs"]):
            parts = [Part(int(p["paste"]), p["at"], p["at_iso"], list(p["units"]),
                          [None if e is None else int(e) for e in p["entry_ids"]]) for p in rec["parts"]]
            n = sum(len(p.units) for p in parts)
            doc = Doc(doc_id=int(rec["doc_id"]), title=rec["title"], title_from=rec["title_from"], kind=rec["kind"],
                      gist=rec["gist"], gist_from=rec["gist_from"], made_at=rec["made_at"], made_iso=rec["made_iso"],
                      n_units=int(rec["units"]), n_words=int(rec["words"]), n_tokens=rec["tokens"], parts=parts,
                      unit_keys=unit_keys[at:at + n].copy(), card_key=card_keys[i].copy(),
                      notes=[dict(n) for n in rec["notes"]], backfilled=bool(rec.get("backfilled", False)))
            at += n
            store.docs.append(doc)
        if at != len(unit_keys):
            raise ValueError(f"{path}: the cards hold {at} units and the file {len(unit_keys)} keys")
        return store

    @classmethod
    def backfill(cls, memory, *, d_key: int, key_id: str | None, count: Callable[[str], int] | None) -> "DocStore":
        """A store for a memory that has pastes and no sidecar (the architecture, §1): one card per paste from the
        lines the memory still holds with their words, by the rules, with no dates (``backfilled``). Survivors only:
        what the memory evicted before the store existed is gone. The caller encodes the card keys."""
        found: dict[str, list] = {}
        for store in (memory.fast, memory.slow):
            for row, meta in enumerate(store.meta):
                if str(meta.source).startswith(PASTE_PREFIX) and meta.kept_text is not None:
                    found.setdefault(meta.source, []).append((int(meta.entry_id), meta.kept_text,
                                                              np.array(store.keys[row], dtype=np.float32)))
        out = cls(d_key, key_id)
        for source in sorted(found, key=lambda s: paste_of(s) or 0):
            rows = sorted(found[source], key=lambda r: r[0])
            units = [t for _, t, _ in rows]
            doc = new_doc(paste=paste_of(source), text="\n".join(units), units=units, entry_ids=[i for i, _, _ in rows],
                          keys=np.stack([k for _, _, k in rows]), when=None, count=count, d_key=d_key)
            doc.backfilled = True
            out.docs.append(doc)
        return out


# ----- slice 2: references and focus -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Ref:
    """A turn's reference to a pasted document: the object word read, the kind it names (None for any), the cue that
    made it a reference, the window its date phrase reads as (None without one), and the order or month word that
    names it among the pastes (amendment 3; None without one)."""

    noun: str
    kind: str | None
    cue: str
    window: Window | None
    order: str | None = None

    def record(self) -> dict:
        return {"noun": self.noun, "kind": self.kind, "cue": self.cue,
                "window": None if self.window is None else self.window.record(), "order": self.order}


def _order_of(toks: list[str], i: int) -> str | None:
    """The word naming the object ``toks[i]`` by its place among the pastes (amendment 3), or None: an order word
    (`ORDER_WORDS`) right before it or one word before ("the first Agnes book"), or a month right before a kind noun
    ("the february draft"), each with "the", "that" or "this" in the two words before it ("the very first article",
    "in that first draft"). Not before a part noun ("the second chapter"), and "new" and "last" only before a kind
    noun (`LOOSE_ORDER`)."""
    tok = toks[i]
    if tok in PART_NOUNS:
        return None
    for j in (i - 1, i - 2):
        if j < 0:
            return None
        w = toks[j]
        month = w in MONTHS and j == i - 1 and tok in KIND_NOUNS
        if month or (w in ORDER_WORDS and (w not in LOOSE_ORDER or tok in KIND_NOUNS)):
            return w if any(t in DETERMINERS for t in toks[max(0, j - 2):j]) else None
    return None


def doc_reference(text: str, now: datetime) -> Ref | None:
    """Does ``text`` refer to a document the person pasted (the architecture, §2)? An object word -- a kind noun, or
    "one" or "thing" -- with a cue: a hand-over verb said to the assistant ("I pasted", "sent you"), "remember" or
    "recall" asked of it ("do you remember", or opening the turn), or, with "the", "that" or "this" in the two words
    before the object, "from" and a date phrase `when.parse_when` reads after it ("the one from last week") or
    "about" after it ("that article about the dam"), or (amendment 3) an order or month word naming it among the
    pastes (`_order_of`: "the revised plan", "the earlier one", "the february draft"). A date phrase anywhere in the
    turn is the reference's window; a month naming the object is its window instead ("in <month>"). The order word is
    kept whatever the cue ("the first article I sent you"). Read only when the store holds a card."""
    toks = _tokens(text)
    # A kind noun before "one" or "thing": it says what kind of document is meant.
    objects = sorted((i for i, t in enumerate(toks) if t in OBJECT_WORDS), key=lambda i: (toks[i] not in KIND_NOUNS, i))
    if not objects:
        return None
    window = parse_when(text, now)
    said = None
    for j, t in enumerate(toks):
        if t in HANDOVER or (t in HANDOVER_TO_YOU and "you" in toks[j + 1:j + 4]):
            said = f"handover:{t}"
        elif t in RECALL_WORDS and (j == 0 or "you" in toks[max(0, j - 2):j]):
            said = f"recall:{t}"
        if said:
            break
    plain = " ".join(toks)
    for i in objects:
        tok, cue = toks[i], said
        order = _order_of(toks, i)
        determined = any(t in DETERMINERS for t in toks[max(0, i - 2):i])
        if cue is None and determined and window is not None and toks[i + 1:i + 2] == ["from"]:
            cue = "date"
        if cue is None and determined and re.search(rf"\b(?:the|that|this)\s+{tok}\s+about\b", plain):
            cue = "about"
        if cue is None and order is not None:
            cue = f"order:{order}"
        if cue is not None:
            return Ref(tok, KIND_NOUNS.get(tok), cue, parse_when(f"in {order}", now) if order in MONTHS else window,
                       order)
    return None


# Amendment 1b: the two requests to read a document that the line's request detector does not know (`is_request_v3`
# has summarise, check, show, list, find, tell and the rest, `asks_back` "remind me").
_READ_LEAD = re.compile(r"^(?:(?:can|could|would|will)\s+(?:you|u)\s+|please\s+|pls\s+|just\s+)*(?:read|quote)\b")


def asks_something(text: str) -> bool:
    """Does the turn ask something (amendment 1b, 2026-10-07): a focus reading is asked only of a turn that does. The
    line's own detectors, reused: a question as casual writing puts one (`system.is_question_v2`: a "?", or a wh-word
    or an auxiliary leading after the fillers), a request (`system.is_request_v3`: summarise, check, show, list, find,
    tell me, ...), a request for something back (`system.asks_back`: "remind me ..."), or a request to read or quote
    (`_READ_LEAD`). A sign-off ("ok bedtime, night!") asks nothing, and no word list of sign-offs is kept."""
    reading = casual_text(text)
    return (is_question_v2(text) or is_request_v3(reading) or asks_back(reading)
            or bool(_READ_LEAD.match(_after_fillers(reading))))


def closing_remark(text: str) -> bool:
    """A closing remark (the architecture, §2): nvm, gtg, brb, ttyl, bye, or "can't talk". The focus lapses before
    such a turn is answered, so "nwm, cant talk rn sry" is handled exactly as it is without a store, and it attaches
    to nothing."""
    plain = str(text).lower().replace("’", "'")
    return bool(set(_tokens(text)) & CLOSING_WORDS) or bool(_CANT_TALK.search(plain))


@dataclass
class DocFocus:
    """The document the conversation is about now (slice 2), never saved: it ends with the process. ``why`` is what
    set it (a paste, a reference, a reading task that read it, a note), ``turns_left`` the turns it outlives with no
    reference, reading task or note on it, ``at`` the wall clock of its last refresh (unix seconds)."""

    doc_id: int
    why: str
    at: float
    turns_left: int = FOCUS_TURNS

    def record(self) -> dict:
        return {"doc_id": self.doc_id, "why": self.why, "turns_left": self.turns_left, "at": self.at}


# ----- slice 3: notes -------------------------------------------------------------------------------------------------

def doc_notes_setting(value) -> tuple[str, float | None] | None:
    """``doc_notes`` as `system.Mind` holds it: None (off), ``"rule"``, ``"sim:<tau>"`` or ``"margin:<tau>"``. The two
    learned-cut variants need their cut named, because "the cut is set on design data" and a default would be a
    choice nobody made."""
    if value is None:
        return None
    name, _, cut = str(value).partition(":")
    if name == NOTES_RULE and not cut:
        return NOTES_RULE, None
    if name in (NOTES_SIM, NOTES_MARGIN) and cut:
        try:
            tau = float(cut)
        except ValueError:
            tau = math.nan
        if math.isfinite(tau):
            return name, tau
    raise ValueError(f"doc_notes is None, 'rule', 'sim:<tau>' or 'margin:<tau>' (a cut set on design data), got "
                     f"{value!r}")


def update_anchor(piece: str) -> str | None:
    """Slice 3's update word in ``piece``, or None."""
    found = _UPDATE.search(" ".join(_tokens(piece)))
    return None if found is None else found.group(0)


def doc_anchor(piece: str, doc: Doc) -> str | None:
    """A word of ``piece`` that is one of ``doc``'s names or title words, or None. Read as the names are, split at an
    apostrophe, so "Mara's brother" names Mara."""
    said = [t for t in _words(piece) if len(t) >= 3]
    names, title = doc.names(), doc.title_words()
    return next((t for t in said if t in names or t in title), None)


def attach_shown(candidates: list[tuple[Doc, float]], focus: Doc | None) -> list[Doc]:
    """The candidates the choice question shows (amendment 5): every one up to `ATTACH_CHOICES`, else the focused
    document and the best by cosine; in paste order, so a document keeps its number whatever the cosines."""
    ranked = sorted(candidates, key=lambda p: (p[0] is not focus, -float(p[1]), p[0].doc_id))[:ATTACH_CHOICES]
    return sorted((d for d, _ in ranked), key=lambda d: d.doc_id)


def attach_question(piece: str, docs: list[Doc], tz=None) -> tuple[str, list[str]]:
    """The margin variant's question (amendment 5, `ATTACH_CHOICE`): each document's card line (`card_line`) under its
    number from 1, "0" for none, then the message; and each document's label, in ``docs``' order."""
    if not 0 < len(docs) <= ATTACH_CHOICES:
        raise ValueError(f"the choice shows 1 to {ATTACH_CHOICES} documents, one digit each; got {len(docs)}")
    options = "\n".join(f"{k}. {card_line(d, tz)[1:-1]}" for k, d in enumerate(docs, 1))
    return ATTACH_CHOICE.format(options=options, message=str(piece).strip()), [str(k) for k in range(1, len(docs) + 1)]


def attach(piece: str, *, variant: str, tau: float | None, focus: Doc | None, candidates: list[tuple[Doc, float]],
           life: bool, choose: Callable[[str, list[str]], list[float]] | None = None, store=(), tz=None,
           ) -> tuple[Doc | None, str, float | None]:
    """Which document a told piece is a note on, if any (the architecture, §3): ``(doc or None, why, score)``.

    1. A closing remark attaches to nothing.
    2. ``rule`` (the cheapest version): the focused document, when the piece holds an anchor -- an update word or one
       of the document's names or title words. With nothing in focus (amendment 5, 2026-10-06), the one document of
       ``store`` (every document) the piece holds a name or title word of, and nothing when it names two or none: an
       update word names no document by itself.
    3. ``sim`` and ``margin`` read ``candidates`` -- the focused document, a referenced one and every document whose
       units reach the recall floor, each with its best unit cosine -- and a first-person life statement (``life``)
       with no anchor on any of them attaches to nothing. ``sim`` takes the best cosine at or above ``tau``;
       ``margin`` the best of the model's margins at or above ``tau``, from one question (amendment 5): the shown
       candidates' card lines as a choice among them or none (`attach_shown`, `attach_question`, its dates in
       ``tz``), and ``choose(question, labels)`` each one's margin (`bridge.TextBridge.choice_margins`). Two
       candidates tied at the top attach to nothing: a false link is priced at three misses (decision 9), so ties go
       to nothing."""
    if closing_remark(piece):
        return None, "closing", None
    if variant == NOTES_RULE:
        if focus is None:
            named = [(d, a) for d in store for a in [doc_anchor(piece, d)] if a]
            if len(named) == 1:
                return named[0][0], f"named:{named[0][1]}", None
            return None, "two named" if named else "no focus", None
        anchor = update_anchor(piece) or doc_anchor(piece, focus)
        if anchor is None:
            return None, "life" if life else "no anchor", None
        return focus, f"anchor:{anchor}", None
    if variant not in (NOTES_SIM, NOTES_MARGIN) or tau is None:
        raise ValueError(f"attach's variant is one of {NOTE_VARIANTS} with a cut for sim and margin, got {variant!r}")
    if not candidates:
        return None, "no candidate", None
    if life and not (update_anchor(piece) or any(doc_anchor(piece, d) for d, _ in candidates)):
        return None, "life", None
    if variant == NOTES_SIM:
        scored = sorted(((float(s), d) for d, s in candidates), key=lambda p: -p[0])
    else:
        if choose is None:
            raise ValueError("attach's margin variant reads the model's margins on the choice: give choose")
        shown = attach_shown(candidates, focus)
        got = list(choose(*attach_question(piece, shown, tz)))
        if len(got) != len(shown):
            raise ValueError(f"the choice gave {len(got)} margins for {len(shown)} documents")
        scored = sorted(((float(m), d) for m, d in zip(got, shown)), key=lambda p: -p[0])
    best, doc = scored[0]
    if len(scored) > 1 and scored[1][0] == best:
        return None, "tie", best
    if best < float(tau):
        return None, "below", best
    return doc, variant, best


def collapse_notes(rows: list[dict], topic_sim: float) -> list[dict]:
    """The newest note on each topic (slice 3's read-time collapse): a note with a newer note within ``topic_sim`` of
    its key is dropped, against every newer note kept or dropped -- `system.Mind.collapse`'s rule. Oldest first."""
    newest = sorted(rows, key=lambda r: (r["t_last"], r["entry_id"]), reverse=True)
    dropped = set()
    for i, older in enumerate(newest):
        if any(float(older["key"] @ newer["key"]) >= topic_sim for newer in newest[:i]):
            dropped.add(older["entry_id"])
    return [r for r in rows if r["entry_id"] not in dropped]


def notes_lines(rows: list[dict], tz=None) -> list[str]:
    """The view's notes (the architecture, §3): `NOTES_HEAD`, then each note with its date, newest last."""
    if not rows:
        return []
    return [NOTES_HEAD] + [f"- {when_text(r['at'], tz)}: {r['text']}" for r in rows]


def doc_ask_text(head: list[str], body: str, notes: list[str], told: list[str], message: str,
                 others: list[str] = ()) -> str:
    """The user's turn of a reading task (the registration, with A50b's lesson): the card line and today's date, the
    document's lines, its notes, then (a focus reading, amendment 4) ``others``, each other document the recall opened
    as its own view, the told memories and self slot under `TOLD_HEAD`, the message, then A50b's "note" sentence
    (`system.PASTE_NOTE_TEXT`) and, where notes are shown, the slice's registered sentence."""
    parts = ["\n".join(head)]
    if body:
        parts.append(body)
    if notes:
        parts.append("\n".join(notes))
    parts.extend(str(o) for o in others)
    if told:
        parts.append("\n".join([TOLD_HEAD, *(f"- {t}" for t in told)]))
    parts.append(str(message).strip())
    parts.append(PASTE_NOTE_TEXT)
    if notes:
        parts.append(NOTES_TEXT)
    return "\n\n".join(parts)


def note_ack(titles: list[str]) -> str:
    """A told turn's acknowledgement when it wrote notes: the documents named, so a wrong link is visible."""
    named = [f'"{t}"' for t in dict.fromkeys(titles)]
    return NOTE_ACK.format(titles=named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1])


__all__ = ["ATTACH_CHOICE", "ATTACH_CHOICES", "CARD_LINE", "CLOSING_WORDS", "DOCS_FORMAT", "LONG_SEED_LINES",
           "DOC_KINDS", "DocFocus", "DocStore", "Doc",
           "FOCUS_GAP_S", "FOCUS_TURNS", "GIST_HEAD_TOKENS", "GIST_MAX_WORDS", "GIST_NEW_TOKENS", "GIST_PROMPT",
           "GIST_TAIL_TOKENS", "GIST_UNITS", "HANDOVER", "HANDOVER_TO_YOU", "KIND_NOUNS", "LOOSE_ORDER", "ORDER_WORDS",
           "PART_NOUNS", "TITLE_GIST_PROMPT", "gist_prompt", "read_gist", "COMMON_CAPITALS", "WIDENED_LINE",
           "header_words",
           "NONE_MATCHED", "NOTES_HEAD", "NOTES_MARGIN", "NOTES_RULE", "NOTES_SIM", "NOTES_TEXT", "NOTE_PREFIX",
           "NOTE_VARIANTS", "OBJECT_WORDS", "Part", "RECALL_WORDS", "Ref", "TITLE_MAX_WORDS", "TODAY_LINE", "TOLD_HEAD",
           "FOCUS_READ_TAU", "asks_something",
           "attach", "attach_question", "attach_shown", "card_line", "card_text", "closing_remark", "collapse_notes",
           "doc_anchor", "doc_ask_text",
           "doc_kind", "doc_notes_setting", "doc_reference", "doc_title", "docs_path", "head_gist", "new_doc",
           "note_ack", "note_of", "note_source", "notes_lines", "today_line", "update_anchor", "when_text",
           "with_head"]
