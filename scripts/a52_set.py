#!/usr/bin/env python3
"""A52's evaluation set: the loader, and the CPU set check that runs before the test set is final.

Row A52 slices 1-3 (`docs/plan/endgame.md`, "A52 slices 1–3, pre-registered 2026-10-06", and decision 44) adopts
`docs/plan/a52-evaluation.md` §§1-8. Its §1 ("Format and the set check") and §2 (the overlap check) must pass before
the test set's sha256 is pinned and before any A52 product code. This script is both, and the loader the harness's
later modes import. Numpy and the standard library only; importable without torch.

**The loader** reads `configs/a52-episodes-*.jsonl` (the format of `docs/plan/a52-author-brief.md`) and materialises
every document. A fresh document is its `paragraphs`, numbered from 0. A Project Gutenberg document is cut from
`data/a52/gutenberg/pgN.txt` (downloaded once, never committed) exactly as the brief's "Conventions the loader
follows" say: CRLF made LF; the lines strictly between the START and END markers; paragraphs are maximal runs of
non-blank lines counted from 0; the range inclusive and absolute; the substitutions in order as
`re.sub(r'\\b' + re.escape(old) + r'\\b', new)`; then each planted edit in order, which must occur exactly once in
the range. Each raw file's sha256 is pinned in `configs/a52-gutenberg-pins.json` the first time it is read, and a
file that differs from its pin is refused: Gutenberg re-releases its files, and a re-release would move paragraph
numbers under the evidence without a word. Turns are addressed `<session>.<index>` (the session's own number; the
index counts all of its turns from 0), and evidence resolves to a turn's text or a document paragraph.

**The check** writes `docs/log/a52-setcheck.json` and `.md`, and one fix list per episode file beside them
(`docs/log/a52-fixes-<part>.md`). It applies the manager's rulings of "Set check, first run" (`docs/plan/endgame.md`,
2026-10-06), and asserts, and counts:
- every gold in its evidence, and every twin value in the twin document: compared with case, punctuation (`_`
  included) and whitespace folded away, on word boundaries. A "when did I tell you" AO gold is a date, so it is read
  against its evidence turn's session date. The gold document is the evidence document that holds the gold (an RS
  probe's evidence may also hold the twin's parallel span); the twin is its partner in the confusable pair the
  episode's RS probes name, and a twin value must occur there and not in the gold document;
- every stale value said before its probe, in a note, tell or paste turn or a document pasted earlier, not
  necessarily in the evidence (ruling 1); every place it is said is recorded for the oracle arm;
- PH and AB probes with empty golds and evidence, and the brief's `twin_answers` convention;
- the cell counts of every file, the bands and twins of dev, and the pool of the four test parts;
- 3-6 sessions over 5-30 days with increasing dates; an assistant turn after every non-probe user turn and none
  after a probe; `focus_after` and `link` naming a document already pasted, or none; at least 4 attach-to-nothing
  turns, 3 notes and 3 tells an episode;
- every probe in a later session than all its evidence, and per episode one probe two sessions or more after it;
- sizes: medium and large episodes banded by the brief's words (ruling 3), with Qwen3-1.7B tokens recorded per
  episode and never compared to a band; no episode pastes over 64k tokens, and a small episode's transcript,
  rendered as Qwen3 chat messages with each document inside its paste turn, stays at or under 9k;
- dev against test: no shared title or Gutenberg book, and none of the names ruling 4 renames in dev (by surname,
  case-sensitive); shared capitalised multi-word names and numbers with units listed, since a heuristic cannot
  decide a leak;
- the overlap check of §2: `check_heldout_overlap.py`'s rows, words, Jaccard and exact rule on every turn and every
  document paragraph of the test set against the dev set and every existing set (A37, A41, A42, A43, A43 v2, A45,
  A38 step 9c, A1-A3), and of the dev set against the existing sets. Its script reads one text field a row and
  A52's documents are nested under episodes, so this adapter builds the rows and searches them through an inverted
  index (a test holds it equal to `check_heldout_overlap.nearest`). Lines of three words or fewer are waived and
  counted (ruling 2); every other exact copy or line at Jaccard >= 0.6 fails. A paragraph of a Gutenberg book is
  reported but never failed: no author wrote it, and none can reword it.

**A fix list** holds one file's failures and the warnings that ask its author's judgement, by episode: the turn,
probe or paragraph, the author's own line, the rule and what to do. An overlap names only the matched set ("A41",
"A37 distractors", "the other split"), never its text; the dev list holds no test text and a test list no dev text,
and a list that would is refused.

A failure is what an author must fix or the manager waive in writing; a warning is reported for a reader to judge.
Two planted mutants run on the real set every time (a gold taken out of its evidence, and an exact and a near copy
of an existing line), and the check refuses to write a verdict if either goes uncaught.

Run (the token counts need the `tokenizers` package, which is in the venv and imports no torch):

    OMP_NUM_THREADS=2 flock /tmp/jepa-heavy.lock nice -n 10 .venv/bin/python scripts/a52_set.py
"""
from __future__ import annotations

import argparse
import ast
import calendar
import copy
import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EPISODES_GLOB = "configs/a52-episodes-*.jsonl"
GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt"
GUTENBERG_DIR = ROOT / "data" / "a52" / "gutenberg"
PINS = ROOT / "configs" / "a52-gutenberg-pins.json"
OUT = ROOT / "docs" / "log" / "a52-setcheck"          # .json and .md
TOLD_MANIFEST = ROOT / "docs" / "log" / "mind-data-conv-manifest.json"
QWEN = "Qwen/Qwen3-1.7B"

START_MARK = "*** START OF THE PROJECT GUTENBERG EBOOK"
END_MARK = "*** END OF"

CELLS = ("DL", "RC", "PH", "RS", "UP", "AO", "AB", "TM")
EMPTY_CELLS = ("PH", "AB")                 # declines: no gold, no evidence (convention 5)
BANDS = ("small", "medium", "large")
TWIN_KINDS = ("genre", "dated", "versions", "series", "articles", "none")   # convention 8
USER_TYPES = ("paste", "note", "tell", "social", "news", "confuser", "task", "probe")
NOTHING = ("social", "news", "confuser", "task")                # attach to nothing
LINK_NONE = ("tell",) + NOTHING                                 # link: none by definition
EVIDENCE_TURNS = ("note", "tell", "paste")

TEST_PART_CELLS = {"DL": 20, "RC": 20, "PH": 10, "RS": 20, "UP": 20, "AO": 20, "AB": 10, "TM": 15}
DEV_CELLS = {"DL": 24, "RC": 24, "PH": 12, "RS": 24, "UP": 24, "AO": 24, "AB": 12, "TM": 18}
TEST_PARTS = (1, 2, 3, 4)
POOLED_TEST = {"episodes": 40, "bands": {"small": 12, "medium": 18, "large": 10}, "twins": 30}
DEV = {"episodes": 12, "bands": {"small": 4, "medium": 5, "large": 3}, "twins": 9}

PER_EPISODE_MIN = {"nothing": 4, "note": 3, "tell": 3}
SESSIONS = (3, 6)
SPAN_DAYS = (5, 30)
# Medium and large are banded by the brief's words (ruling 3 of "Set check, first run"); a small transcript's
# "about 6,500" words is a warning, its 9k tokens a bound, as is the 64k paste. Tokens are recorded per episode.
WORDS = {"small_transcript": 6500, "medium": (6000, 18000), "large": (18000, 45000), "pasted_max": 45000}
TOKENS = {"pasted_max": 64000, "small_transcript": 9000}
GUTENBERG_MIN_WORDS = 12000
MIN_EDITS = 3
NEAR = 0.6                  # check_heldout_overlap's near copy
WAIVED_WORDS = 3            # ruling 2: lines of three words or fewer ("Night!") carry nothing to leak; counted only
LONG_GOLD_WORDS = 10        # "gold answers are short"
# Ruling 4 of "Set check, first run" (docs/plan/endgame.md): invented names shared by dev and test, renamed in dev.
RENAME_IN_DEV = ("Helen Achterberg", "Kofi Mensah", "Marcus Hale", "Marta Lindqvist", "Tomás Ferreira")

RULES = {
    # failures
    "json": "a line that is not a JSON object",
    "format": "a key missing or of the wrong kind, an unknown type, cell or twin kind",
    "gutenberg": "a Gutenberg range, substitution key or planted edit that breaks the brief's conventions",
    "episode_ids": "episode ids that are not the file's assignment, or repeat",
    "probe_ids": "a probe id used twice",
    "documents": "an episode without 1-3 documents, a twin episode without two, or a document never pasted",
    "sessions": "not 3-6 sessions, dates not increasing, or a span outside 5-30 days",
    "turn_structure": "a non-probe user turn not followed by an assistant turn, or an assistant turn after a probe",
    "links": "a focus_after or link that names no document of the episode, or one not yet pasted",
    "note_link": "a note linked to none, or a tell or attach-to-nothing turn linked to a document",
    "turn_counts": "fewer than 4 attach-to-nothing turns, 3 notes or 3 tells in an episode",
    "ph_ab": "a PH or AB probe with a gold or evidence",
    "no_gold": "a probe outside PH and AB without a gold or without evidence",
    "evidence": "evidence that does not resolve to a user note, tell or paste turn, or a paragraph in range",
    "gold_not_in_evidence": "a gold that is not in its evidence but occurs elsewhere in the episode before the probe",
    "gold_missing": "a gold that occurs nowhere in the episode before the probe",
    "stale_after_probe": "a stale value said only after its probe",
    "stale_missing": "a stale value said nowhere in the episode (no note, tell, paste or pasted document)",
    "twin_in_gold_document": "a twin value that occurs in the document whose evidence holds the gold",
    "twin_not_in_twin_document": "a twin value that occurs in no paragraph or title of the twin document",
    "twin_convention": "twin_answers where convention 6 wants [], or [] on an RS probe or an RC probe on a twin",
    "yes_no_gold": "a gold that is yes or no",
    "cell_evidence": "a DL probe without a document paragraph, an UP without a note, a TM without a tell",
    "tm_focus": "a TM probe asked while no document is in focus (G-told asks while one is)",
    "as_of": "an AO probe without a parseable as_of date",
    "probe_before_evidence": "a probe in the same session as some of its evidence, or before it",
    "no_late_probe": "an episode with no probe two or more sessions after its evidence",
    "cell_counts": "a file's probes per cell differ from its assignment",
    "bands_twins": "dev's bands or twin episodes, or the four test parts' pooled ones, differ from the assignment",
    "words_max": "an episode that pastes more than 45,000 words",
    "band_words": "a medium or large episode whose pasted words are outside the brief's band",
    "tokens": "an episode that pastes more than 64k tokens, or a small transcript over 9k",
    "dev_test_shared": "a document title or Gutenberg book in both dev and test",
    "dev_test_name": "a name ruled renamed in dev (ruling 4) that still occurs in dev and test",
    "overlap_exact": f"a line of more than {WAIVED_WORDS} words that copies an existing line, or a dev line "
                     "(lower case, whitespace folded)",
    "overlap_near": f"a line of more than {WAIVED_WORDS} words at content-word Jaccard >= 0.6 with an existing "
                    "line, or a dev line",
    # warnings
    "no_assignment": "a file whose name assigns it no counts",
    "probe_id_prefix": "a probe id that does not start with its episode id",
    "pasted_twice": "a document pasted more than once",
    "session_numbers": "sessions not numbered 1..n",
    "same_day": "two sessions on one calendar day",
    "paste_focus": "a paste whose focus_after is not the pasted document",
    "ph_ab_stale": "a PH or AB probe with stale values",
    "rc_twin_empty": "an RC probe with no twin value in a twin episode whose pair the RS probes do not name",
    "gold_in_twin_document": "a gold of a probe with twin values that also occurs in the twin document",
    "up_without_stale": "an UP probe with no stale value (a note that adds has no original)",
    "rs_untwinned": "an RS probe in an episode whose twins is none",
    "as_of_extra": "as_of on a probe outside AO",
    "as_of_future": "an AO as_of after the probe's own session date",
    "long_gold": f"a gold over {LONG_GOLD_WORDS} words (the brief: a name, number, date or phrase)",
    "small_words": "a small transcript over the brief's 'about 6,500' words",
    "gutenberg_short": f"a Gutenberg range under {GUTENBERG_MIN_WORDS:,} words",
    "substitution_unused": "a substitution key that matches nothing in its range",
    "dev_test_names": "a capitalised multi-word name in both dev and test",
    "dev_test_values": "a number with a unit in both dev and test",
    "overlap_book": "a paragraph of a Gutenberg book (no author wrote it or can reword it) flagged by the overlap check",
    "pooled_pending": "the pooled test counts are not checked: a test part is missing",
}


# ----- text ------------------------------------------------------------------------------------------------


_NON_WORD = re.compile(r"[\W_]+")


def norm(text) -> str:
    """Case, punctuation (with `_` and symbols) and whitespace folded away: what "appears verbatim" compares."""
    return " ".join(_NON_WORD.sub(" ", unicodedata.normalize("NFKC", str(text)).lower()).split())


def padded(text) -> str:
    """``norm(text)`` between spaces, so a word-bounded search is a substring test."""
    return f" {norm(text)} "


def has(needle: str, hay_padded: str) -> bool:
    """Normalised ``needle`` in a ``padded`` text on word boundaries; an empty needle is never found."""
    n = norm(needle)
    return bool(n) and f" {n} " in hay_padded


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


# ----- Project Gutenberg -------------------------------------------------------------------------------------


class PinError(RuntimeError):
    """A cached Gutenberg file whose sha256 is not its pin."""


def download(ebook: int) -> bytes:
    request = urllib.request.Request(GUTENBERG_URL.format(n=ebook), headers={"User-Agent": "jepa-a52-set-check"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


PINS_NOTE = ("sha256 of each raw Project Gutenberg file the A52 episodes reference, recorded by scripts/a52_set.py "
             "the first time it read the file; the loader refuses a file that differs (docs/plan/endgame.md, "
             "'A52 slices 1-3': 'a cached download whose sha256 is pinned at commit').")


class Gutenberg:
    """Raw Project Gutenberg files: downloaded once into ``cache_dir``, pinned by sha256 in ``pins`` the first time
    each is read, and refused whenever one differs from its pin."""

    def __init__(self, cache_dir: Path = GUTENBERG_DIR, pins: Path = PINS,
                 fetch: Callable[[int], bytes] = download) -> None:
        self.cache_dir, self.pins_path, self.fetch = Path(cache_dir), Path(pins), fetch
        self.pins: dict[str, dict] = {}
        if self.pins_path.is_file():
            self.pins = json.loads(self.pins_path.read_text(encoding="utf-8"))["ebooks"]
        self.pinned_now: list[int] = []
        self.downloaded: list[int] = []
        self._texts: dict[int, str] = {}

    def text(self, ebook: int) -> str:
        if ebook not in self._texts:
            path = self.cache_dir / f"pg{ebook}.txt"
            if not path.is_file():
                data = self.fetch(ebook)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + ".part")
                part.write_bytes(data)
                part.replace(path)
                self.downloaded.append(ebook)
            data = path.read_bytes()
            digest = sha256_bytes(data)
            pin = self.pins.get(str(ebook))
            if pin is None:
                self.pins[str(ebook)] = {"sha256": digest, "bytes": len(data), "url": GUTENBERG_URL.format(n=ebook)}
                self._save()
                self.pinned_now.append(ebook)
            elif pin["sha256"] != digest:
                raise PinError(f"{path} hashes to {digest}, not its pin {pin['sha256']} in {self.pins_path}: "
                               "Gutenberg may have re-released it. Refusing to materialise from a different text; "
                               "fetch the pinned file, or re-pin it as a recorded decision and re-check every "
                               "range, edit and gold on it")
            self._texts[ebook] = data.decode("utf-8")
        return self._texts[ebook]

    def _save(self) -> None:
        body = {"note": PINS_NOTE, "ebooks": dict(sorted(self.pins.items(), key=lambda kv: int(kv[0])))}
        self.pins_path.parent.mkdir(parents=True, exist_ok=True)
        self.pins_path.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")


def gutenberg_paragraphs(raw: str) -> list[str]:
    """Convention 1: CRLF made LF, only the lines strictly between the START and END markers, and paragraphs as
    maximal runs of non-blank lines (each kept with its line breaks), counted from 0."""
    lines = raw.replace("\r\n", "\n").split("\n")
    start = next((i for i, line in enumerate(lines) if line.startswith(START_MARK)), None)
    if start is None:
        raise ValueError(f"no line starts with {START_MARK!r}")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(END_MARK)), None)
    if end is None:
        raise ValueError(f"no line after the START marker starts with {END_MARK!r}")
    paragraphs, run = [], []
    for line in lines[start + 1:end]:
        if line.strip():
            run.append(line)
        elif run:
            paragraphs.append("\n".join(run))
            run = []
    if run:
        paragraphs.append("\n".join(run))
    return paragraphs


def substitution_pattern(old: str) -> re.Pattern:
    """Convention 3, verbatim."""
    return re.compile(r"\b" + re.escape(old) + r"\b")


def materialise_gutenberg(doc: dict, raw: str) -> tuple[dict[int, str], dict, list[str]]:
    """The range of ``raw`` that ``doc`` references, substituted and edited: (paragraphs by absolute number, facts
    for the report, problems). A problem leaves the text as far as it got, so the rest of the episode is checked."""
    g = doc["gutenberg"]
    a, b = g["paragraphs"]
    problems: list[str] = []
    try:
        book = gutenberg_paragraphs(raw)
    except ValueError as exc:
        return {}, {"ebook": g["ebook"]}, [f"ebook {g['ebook']}: {exc}"]
    if not 0 <= a <= b < len(book):
        problems.append(f"range [{a}, {b}] is outside the file's paragraphs 0..{len(book) - 1}")
    kept = {n: book[n] for n in range(max(a, 0), min(b, len(book) - 1) + 1)}
    pairs = doc.get("substitutions") or []
    patterns, counts = [], []
    for k, pair in enumerate(pairs):
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
            problems.append(f"substitution {k} is not an [old, new] pair of strings")
            continue
        old, new = pair
        if "\n" in old or not re.fullmatch(r"\w(?:.*\w)?", old, flags=re.S):
            problems.append(f"substitution key {old!r} does not start and end with a word character on one line")
        patterns.append((k, old, new, substitution_pattern(old)))
        counts.append(0)
    for n, text in kept.items():
        for i, (_, _, new, pattern) in enumerate(patterns):
            text, c = pattern.subn(new, text)
            counts[i] += c
        kept[n] = text
    unused = [old for (_, old, _, _), c in zip(patterns, counts) if c == 0]
    edits = doc.get("planted_edits") or []
    if len(edits) < MIN_EDITS:
        problems.append(f"{len(edits)} planted edits; the brief asks for at least {MIN_EDITS}")
    edit_facts = []
    for k, edit in enumerate(edits):
        before, after = (edit.get("before"), edit.get("after")) if isinstance(edit, dict) else (None, None)
        if not isinstance(before, str) or not before or not isinstance(after, str):
            problems.append(f"planted edit {k} has no before/after strings")
            continue
        if "\n" in before:
            problems.append(f"planted edit {k} ({before[:60]!r}) spans lines")
        hits = {n: text.count(before) for n, text in kept.items() if before in text}
        total = sum(hits.values())
        edit_facts.append({"edit": k, "occurrences": total, "paragraphs": sorted(hits)})
        if total == 1:
            n = next(iter(hits))
            kept[n] = kept[n].replace(before, after, 1)
            continue
        if total > 1:
            problems.append(f"planted edit {k} ({before[:60]!r}) occurs {total} times in the range, "
                            f"in paragraphs {sorted(hits)}")
            continue
        hint = _edit_hint(before, kept, book, a, b, patterns)
        problems.append(f"planted edit {k} ({before[:60]!r}) occurs 0 times in the substituted range{hint}")
    facts = {"ebook": g["ebook"], "range": [a, b], "file_paragraphs": len(book), "range_paragraphs": len(kept),
             "words": sum(len(t.split()) for t in kept.values()), "substitutions": len(pairs),
             "substitutions_unused": unused, "planted_edits": len(edits), "edits": edit_facts}
    return kept, facts, problems


def _edit_hint(before: str, kept: dict[int, str], book: list[str], a: int, b: int, patterns) -> str:
    """Where a planted edit that is not in its range would have been found: across a line break, before the
    substitutions, or in another paragraph of the book (a range or numbering off by some paragraphs)."""
    flat = sum(re.sub(r"[ \t]*\n[ \t]*", " ", text).count(before) for text in kept.values())
    if flat:
        return f"; {flat} if line breaks are read as spaces (convention 4: a before sits on one line)"
    raw = sum(book[n].count(before) for n in kept)
    if raw:
        return f"; {raw} in the range before substitution"
    outside = []
    for n, text in enumerate(book):
        if a <= n <= b:
            continue
        for _, _, new, pattern in patterns:
            text = pattern.sub(new, text)
        if before in text:
            outside.append(n)
    return f"; found outside the range in paragraphs {outside[:5]}" if outside else ""


# ----- the loader ------------------------------------------------------------------------------------------


@dataclass
class Document:
    doc_id: str
    title: str
    kind: str
    paragraphs: dict[int, str]          # absolute paragraph number -> text, in order
    gutenberg: dict | None = None       # facts of a Gutenberg document
    norm: dict[int, str] = field(default_factory=dict)      # padded, per paragraph
    norm_title: str = ""

    def __post_init__(self) -> None:
        self.norm = {n: padded(p) for n, p in self.paragraphs.items()}
        self.norm_title = padded(self.title)

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs.values())

    @property
    def words(self) -> int:
        return sum(len(p.split()) for p in self.paragraphs.values())

    def has(self, value: str, title: bool = True) -> list[str]:
        """Where ``value`` occurs in this document: its paragraphs, and its title when ``title``."""
        out = [f"{self.doc_id} ¶{n}" for n, p in self.norm.items() if has(value, p)]
        if title and has(value, self.norm_title):
            out.insert(0, f"the title of {self.doc_id}")
        return out


@dataclass
class Turn:
    address: str        # "<session>.<index>"
    pos: int            # the session's position in the episode, from 0
    index: int          # the turn's index in its session, from 0
    at: datetime | None
    raw: dict
    norm: str = ""

    @property
    def role(self) -> str | None:
        return self.raw.get("role")

    @property
    def type(self) -> str | None:
        return self.raw.get("type") if self.role == "user" else None

    @property
    def text(self) -> str:
        return str(self.raw.get("text", ""))


@dataclass
class Evidence:
    label: str
    text: str | None = None
    norm: str = ""
    turn: Turn | None = None
    doc_id: str | None = None
    paragraph: int | None = None
    error: str | None = None


@dataclass
class Episode:
    id: str
    file: str
    raw: dict
    documents: dict[str, Document]
    turns: list[Turn]
    problems: list[tuple[str, str]] = field(default_factory=list)    # (rule, detail) met while loading

    def __post_init__(self) -> None:
        self.by_address = {t.address: t for t in self.turns}

    @property
    def band(self):
        return self.raw.get("band")

    @property
    def twins(self):
        return self.raw.get("twins")

    def paste_turn(self, doc_id: str) -> Turn | None:
        """The turn in which ``doc_id`` is first pasted."""
        return next((t for t in self.turns if t.type == "paste" and t.raw.get("doc_id") == doc_id), None)

    def paste_pos(self, doc_id: str) -> int | None:
        """The session in which ``doc_id`` is first pasted."""
        t = self.paste_turn(doc_id)
        return None if t is None else t.pos

    def resolve(self, item) -> Evidence:
        if not isinstance(item, dict):
            return Evidence(repr(item), error=f"evidence item {item!r} is not an object")
        if set(item) == {"turn"}:
            address = str(item["turn"])
            t = self.by_address.get(address)
            if t is None:
                return Evidence(f"turn {address}", error=f"turn {address} does not exist")
            if t.role != "user" or t.type not in EVIDENCE_TURNS:
                return Evidence(f"turn {address}", turn=t,
                                error=f"turn {address} is a {t.type or t.role} turn, not a note, tell or paste")
            return Evidence(f"turn {address}", text=t.text, norm=t.norm, turn=t)
        if set(item) == {"doc_id", "paragraph"}:
            doc, n = self.documents.get(item["doc_id"]), item["paragraph"]
            label = f"{item['doc_id']} ¶{n}"
            if doc is None:
                return Evidence(label, error=f"document {item['doc_id']!r} is not in the episode")
            if not isinstance(n, int) or n not in doc.paragraphs:
                span = f"{min(doc.paragraphs)}..{max(doc.paragraphs)}" if doc.paragraphs else "empty"
                return Evidence(label, error=f"{doc.doc_id} has no paragraph {n!r} (it holds {span})")
            return Evidence(label, text=doc.paragraphs[n], norm=doc.norm[n], doc_id=doc.doc_id, paragraph=n)
        return Evidence(repr(item), error=f"evidence keys {sorted(item)} are neither turn nor doc_id+paragraph")

    def where(self, value: str, before: Turn | None = None, limit: int = 4) -> list[str]:
        """Every place ``value`` occurs in the episode's documents and user turns (probes aside); with ``before``,
        only what the person had pasted or said before that turn."""
        def earlier(t: Turn | None) -> bool:
            return before is None or (t is not None and (t.pos, t.index) < (before.pos, before.index))

        out = [w for d in self.documents.values() if earlier(self.paste_turn(d.doc_id)) for w in d.has(value)]
        out += [f"turn {t.address} ({t.type})" for t in self.turns
                if t.role == "user" and t.type != "probe" and earlier(t) and has(value, t.norm)]
        return out[:limit] + ([f"and {len(out) - limit} more"] if len(out) > limit else [])

    def said(self, value: str, before: Turn | None = None) -> list[dict]:
        """Where ``value`` is said, as evidence items in conversation order: a note, tell or paste turn
        (``{"turn"}``), or a paragraph of a document (``{"doc_id", "paragraph"}``) placed where it is first pasted;
        with ``before``, only what was said or pasted before that turn."""
        out, pasted = [], set()
        for t in self.turns:
            if before is not None and (t.pos, t.index) >= (before.pos, before.index):
                break
            if t.role != "user" or t.type not in EVIDENCE_TURNS:
                continue
            if has(value, t.norm):
                out.append({"turn": t.address})
            doc = self.documents.get(t.raw.get("doc_id")) if t.type == "paste" else None
            if doc is not None and doc.doc_id not in pasted:
                pasted.add(doc.doc_id)
                out += [{"doc_id": doc.doc_id, "paragraph": n} for n, p in doc.norm.items() if has(value, p)]
        return out


def location(item: dict) -> str:
    """An evidence item as the report writes it: "turn 2.4" or "A ¶7"."""
    return f"turn {item['turn']}" if "turn" in item else f"{item['doc_id']} ¶{item['paragraph']}"


def load_document(d, gutenberg: Gutenberg | None, problem: Callable[[str, str], None]) -> Document | None:
    if not isinstance(d, dict) or not isinstance(d.get("doc_id"), str) or not d["doc_id"]:
        problem("format", "a document without a doc_id")
        return None
    doc_id = d["doc_id"]
    title, kind = d.get("title"), d.get("kind")
    if not isinstance(title, str) or not title.strip():
        problem("format", f"document {doc_id} has no title")
        title = ""
    if not isinstance(kind, str) or not kind.strip():
        problem("format", f"document {doc_id} has no kind")
    if "gutenberg" in d:
        g = d["gutenberg"]
        if "paragraphs" in d:
            problem("format", f"document {doc_id} has both paragraphs and a gutenberg reference")
        if not (isinstance(g, dict) and isinstance(g.get("ebook"), int) and isinstance(g.get("paragraphs"), list)
                and len(g["paragraphs"]) == 2 and all(isinstance(x, int) for x in g["paragraphs"])):
            problem("format", f"document {doc_id}: gutenberg is not {{ebook: int, paragraphs: [a, b]}}")
            return Document(doc_id, title, str(kind), {})
        if gutenberg is None:
            raise ValueError("a Gutenberg document needs a Gutenberg cache")
        paragraphs, facts, problems = materialise_gutenberg(d, gutenberg.text(g["ebook"]))
        for p in problems:
            problem("gutenberg", f"document {doc_id} (ebook {g['ebook']}): {p}")
        return Document(doc_id, title, str(kind), paragraphs, gutenberg=facts)
    paras = d.get("paragraphs")
    if not (isinstance(paras, list) and paras and all(isinstance(p, str) and p.strip() for p in paras)):
        problem("format", f"document {doc_id} has neither non-empty paragraphs nor a gutenberg reference")
        paras = [p for p in paras if isinstance(p, str)] if isinstance(paras, list) else []
    return Document(doc_id, title, str(kind), dict(enumerate(paras)))


def _datetime(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def load_episode(row: dict, file: str, gutenberg: Gutenberg | None) -> Episode:
    problems: list[tuple[str, str]] = []

    def problem(rule: str, detail: str) -> None:
        problems.append((rule, detail))

    docs: dict[str, Document] = {}
    for d in row.get("documents") if isinstance(row.get("documents"), list) else []:
        doc = load_document(d, gutenberg, problem)
        if doc is not None:
            if doc.doc_id in docs:
                problem("format", f"doc_id {doc.doc_id} is used twice")
            docs[doc.doc_id] = doc
    turns: list[Turn] = []
    sessions = row.get("sessions") if isinstance(row.get("sessions"), list) else []
    for pos, s in enumerate(sessions):
        s = s if isinstance(s, dict) else {}
        number = s.get("session") if isinstance(s.get("session"), int) else pos + 1
        at = _datetime(s.get("at"))
        for index, t in enumerate(s.get("turns") if isinstance(s.get("turns"), list) else []):
            t = t if isinstance(t, dict) else {}
            turns.append(Turn(f"{number}.{index}", pos, index, at, t, padded(t.get("text", ""))))
    return Episode(str(row.get("id")), file, row, docs, turns, problems)


def load_file(path, gutenberg: Gutenberg | None) -> tuple[list[Episode], list[tuple[int, str]]]:
    """The episodes of one JSONL file, and the lines that are not JSON objects (line number, error)."""
    episodes, bad = [], []
    for k, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            bad.append((k, str(exc)))
            continue
        if not isinstance(row, dict):
            bad.append((k, "not an object"))
            continue
        episodes.append(load_episode(row, relative(path), gutenberg))
    return episodes, bad


def episode_files(root: Path = ROOT) -> list[Path]:
    return sorted(root.glob(EPISODES_GLOB))


# ----- findings ----------------------------------------------------------------------------------------------


class Findings:
    """Failures and warnings. ``data`` carries the structured fields a fix list is written from (the line, its own
    text, the matched set's name), so a fix list never quotes a detail, which may hold another file's text."""

    def __init__(self) -> None:
        self.failures: list[dict] = []
        self.warnings: list[dict] = []

    @staticmethod
    def _entry(rule, detail, file, episode, probe, data) -> dict:
        assert rule in RULES, rule
        return {"rule": rule, "file": file, "episode": episode, "probe": probe, "detail": detail, "data": data}

    def fail(self, rule: str, detail: str, file=None, episode=None, probe=None, data=None) -> None:
        self.failures.append(self._entry(rule, detail, file, episode, probe, data))

    def warn(self, rule: str, detail: str, file=None, episode=None, probe=None, data=None) -> None:
        self.warnings.append(self._entry(rule, detail, file, episode, probe, data))

    def rules(self, failures: bool = True) -> Counter:
        return Counter(f["rule"] for f in (self.failures if failures else self.warnings))


# ----- dates ------------------------------------------------------------------------------------------------


_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_MONTHS["sept"] = 9
_WEEKDAYS = {name.lower(): i for i, name in enumerate(calendar.day_name)}
_WEEKDAYS.update({name.lower(): i for i, name in enumerate(calendar.day_abbr)})
_WEEKDAYS.update({"tues": 1, "weds": 2, "thur": 3, "thurs": 3})
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_SLASH_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?\b")
_CLOCK = re.compile(r"\b\d{1,2}[:.]\d{2}\b|\b\d{1,2}\s?(?:am|pm)\b", re.I)
_DAY = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?")


def names_date(text: str, when: date) -> bool:
    """Whether a short date phrase names ``when`` (convention 7's gold: a note's session date "in the forms people
    use"): every day number, month, year and weekday it states agrees, and it states a day or a weekday."""
    stated = False
    for m in _ISO_DATE.finditer(text):
        try:
            if date(int(m[1]), int(m[2]), int(m[3])) != when:
                return False
        except ValueError:
            return False
        stated = True
    rest = _ISO_DATE.sub(" ", text)
    for m in _SLASH_DATE.finditer(rest):
        if (int(m[1]), int(m[2])) not in ((when.day, when.month), (when.month, when.day)):
            return False
        if m[3] and int(m[3]) % 100 != when.year % 100:
            return False
        stated = True
    for tok in norm(_CLOCK.sub(" ", _SLASH_DATE.sub(" ", rest))).split():
        if tok in _MONTHS:
            if _MONTHS[tok] != when.month:
                return False
        elif tok in _WEEKDAYS:
            if _WEEKDAYS[tok] != when.weekday():
                return False
            stated = True
        elif re.fullmatch(r"(?:19|20)\d\d", tok):
            if int(tok) != when.year:
                return False
        elif (m := _DAY.fullmatch(tok)) and 1 <= int(m[1]) <= 31:
            if int(m[1]) != when.day:
                return False
            stated = True
    return stated


# ----- the episode check ------------------------------------------------------------------------------------


def check_episode(ep: Episode, F: Findings) -> dict:
    """Every rule that reads one episode; returns its counts for the report."""
    at = dict(file=ep.file, episode=ep.id)
    for rule, detail in ep.problems:
        F.fail(rule, detail, **at)
    raw = ep.raw
    if ep.band not in BANDS:
        F.fail("format", f"band {ep.band!r} is not one of {BANDS}", **at)
    if ep.twins not in TWIN_KINDS:
        F.fail("format", f"twins {ep.twins!r} is not one of {TWIN_KINDS} (convention 8)", **at)
    if not 1 <= len(ep.documents) <= 3:
        F.fail("documents", f"{len(ep.documents)} documents; the brief allows 1-3", **at)
    if ep.twins not in ("none", None) and len(ep.documents) < 2:
        F.fail("documents", f"twins {ep.twins} with {len(ep.documents)} document(s)", **at)

    # sessions
    sessions = raw.get("sessions") if isinstance(raw.get("sessions"), list) else []
    numbers = [s.get("session") for s in sessions if isinstance(s, dict)]
    stamps = [_datetime(s.get("at")) if isinstance(s, dict) else None for s in sessions]
    if not SESSIONS[0] <= len(sessions) <= SESSIONS[1]:
        F.fail("sessions", f"{len(sessions)} sessions; the brief asks for {SESSIONS[0]}-{SESSIONS[1]}", **at)
    if numbers != list(range(1, len(sessions) + 1)):
        if len(set(numbers)) != len(numbers) or not all(isinstance(n, int) for n in numbers):
            F.fail("format", f"session numbers {numbers} are not distinct integers", **at)
        else:
            F.warn("session_numbers", f"sessions numbered {numbers}", **at)
    span = None
    if any(s is None for s in stamps):
        F.fail("format", "a session whose at is not an ISO date and time", **at)
    elif any(s.tzinfo is None for s in stamps):
        F.fail("format", "a session whose at has no UTC offset (the brief's format carries one)", **at)
    elif stamps:
        if any(b <= a for a, b in zip(stamps, stamps[1:])):
            F.fail("sessions", "session dates do not increase: " + ", ".join(s.isoformat() for s in stamps), **at)
        days = [s.date() for s in stamps]
        if len(set(days)) < len(days):
            F.warn("same_day", "two sessions on one day: " + ", ".join(map(str, days)), **at)
        span = (days[-1] - days[0]).days
        if not SPAN_DAYS[0] <= span <= SPAN_DAYS[1]:
            F.fail("sessions", f"sessions span {span} days; the brief asks for {SPAN_DAYS[0]}-{SPAN_DAYS[1]}", **at)

    # turns: structure, links, focus, counts
    docs = set(ep.documents)
    pasted: set[str] = set()
    pastes: Counter = Counter()
    counts: Counter = Counter()
    by_session: dict[int, list[Turn]] = defaultdict(list)
    for t in ep.turns:
        by_session[t.pos].append(t)
    for pos, turns in sorted(by_session.items()):
        for k, t in enumerate(turns):
            nxt = turns[k + 1] if k + 1 < len(turns) else None
            where = f"turn {t.address}"
            if t.role == "assistant":
                prev = turns[k - 1] if k else None
                if prev is None or prev.role != "user" or prev.type == "probe":
                    F.fail("turn_structure", f"{where}: an assistant turn not after a non-probe user turn", **at)
                if not t.text.strip():
                    F.fail("format", f"{where}: an empty assistant turn", **at)
                continue
            if t.role != "user":
                F.fail("format", f"{where}: role {t.role!r}", **at)
                continue
            ttype = t.type
            if ttype not in USER_TYPES:
                F.fail("format", f"{where}: type {ttype!r}", **at)
                continue
            counts[ttype] += 1
            if not t.text.strip():
                F.fail("format", f"{where}: an empty {ttype} turn", **at)
            if ttype == "probe":
                if nxt is not None and nxt.role == "assistant":
                    F.fail("turn_structure", f"{where}: an assistant turn after a probe (its reply is generated)",
                           **at)
            elif nxt is None or nxt.role != "assistant":
                F.fail("turn_structure", f"{where}: a {ttype} turn with no assistant turn after it", **at)
            if ttype == "paste":
                doc_id = t.raw.get("doc_id")
                if doc_id not in docs:
                    F.fail("links", f"{where}: pastes {doc_id!r}, which is not a document of the episode", **at)
                else:
                    pasted.add(doc_id)
                    pastes[doc_id] += 1
                    if t.raw.get("focus_after") != doc_id:
                        F.warn("paste_focus", f"{where}: pastes {doc_id}, focus_after {t.raw.get('focus_after')!r}",
                               **at)
            focus = t.raw.get("focus_after")
            if focus is None:
                F.fail("format", f"{where}: no focus_after", **at)
            elif focus != "none" and focus not in docs:
                F.fail("links", f"{where}: focus_after {focus!r} names no document", **at)
            elif focus != "none" and focus not in pasted:
                F.fail("links", f"{where}: focus_after {focus} before {focus} is pasted", **at)
            if ttype in ("note",) + LINK_NONE:
                link = t.raw.get("link")
                if link is None:
                    F.fail("format", f"{where}: a {ttype} turn without a link", **at)
                elif link != "none" and link not in docs:
                    F.fail("links", f"{where}: link {link!r} names no document", **at)
                elif ttype == "note" and link == "none":
                    F.fail("note_link", f"{where}: a note linked to none", **at)
                elif ttype in LINK_NONE and link != "none":
                    F.fail("note_link", f"{where}: a {ttype} turn linked to {link}", **at)
                elif link != "none" and link not in pasted:
                    F.fail("links", f"{where}: link {link} before {link} is pasted", **at)
    for doc_id in ep.documents:
        if not pastes[doc_id]:
            F.fail("documents", f"document {doc_id} is never pasted", **at)
        elif pastes[doc_id] > 1:
            F.warn("pasted_twice", f"document {doc_id} is pasted {pastes[doc_id]} times", **at)
    nothing = sum(counts[k] for k in NOTHING)
    for name, n in (("nothing", nothing), ("note", counts["note"]), ("tell", counts["tell"])):
        if n < PER_EPISODE_MIN[name]:
            label = "attach-to-nothing turns" if name == "nothing" else f"{name}s"
            F.fail("turn_counts", f"{n} {label}; the brief asks for at least {PER_EPISODE_MIN[name]}", **at)

    probes = [check_probe(ep, t, F) for t in ep.turns if t.type == "probe"]
    gaps = [p["gap"] for p in probes if p.get("gap") is not None]
    if not any(g >= 2 for g in gaps):
        F.fail("no_late_probe", f"no probe two or more sessions after its evidence (largest gap {max(gaps, default=None)})",
               **at)
    for doc in ep.documents.values():
        if doc.gutenberg and doc.gutenberg.get("words", 0) < GUTENBERG_MIN_WORDS:
            F.warn("gutenberg_short", f"document {doc.doc_id} (ebook {doc.gutenberg['ebook']}) keeps "
                   f"{doc.gutenberg['words']:,} words", **at)
        if doc.gutenberg and doc.gutenberg.get("substitutions_unused"):
            F.warn("substitution_unused", f"document {doc.doc_id}: keys matching nothing: "
                   + ", ".join(doc.gutenberg["substitutions_unused"]), **at)
    return {"id": ep.id, "file": ep.file, "band": ep.band, "twins": ep.twins, "twin_pair": twin_pair(ep),
            "sessions": len(sessions),
            "span_days": span, "documents": len(ep.documents), "turns": len(ep.turns),
            "notes": counts["note"], "tells": counts["tell"], "nothing": nothing,
            "nothing_by_type": {k: counts[k] for k in NOTHING}, "probes": probes}


def _gold_docs(ep: Episode, evs: Sequence[Evidence]) -> set[str]:
    """The documents a probe's evidence names: its paragraphs' documents, its notes' links, its pastes' documents."""
    out = set()
    for ev in evs:
        if ev.doc_id:
            out.add(ev.doc_id)
        elif ev.turn is not None:
            key = "link" if ev.turn.type == "note" else "doc_id" if ev.turn.type == "paste" else None
            if key and ev.turn.raw.get(key) in ep.documents:
                out.add(ev.turn.raw[key])
    return out


def _holding(ep: Episode, evs: Sequence[Evidence], answers: Sequence[str]) -> set[str]:
    """The gold document: the documents of the evidence that holds a gold (an RS probe's evidence may also hold the
    twin's parallel span, as ceiling-oracle shows it, a52-evaluation.md §4); every document the evidence names when
    none holds one (a date gold)."""
    return _gold_docs(ep, [ev for ev in evs if any(has(a, ev.norm) for a in answers)]) or _gold_docs(ep, evs)


def twin_pair(ep: Episode) -> tuple[str, str] | None:
    """The episode's confusable pair, read off its RS probes: each votes for its gold document with every other
    document holding its twin value, and the pair with most votes wins. A third document that mentions both twins
    (an issue thread naming both versions) collects a vote or two and loses."""
    votes: Counter = Counter()
    for t in ep.turns:
        if t.type != "probe" or t.raw.get("cell") != "RS":
            continue
        answers = [a for a in t.raw.get("answers") or [] if isinstance(a, str)]
        good = [ev for ev in (ep.resolve(i) for i in t.raw.get("evidence") or []) if ev.error is None]
        gold = _holding(ep, good, answers)
        for v in t.raw.get("twin_answers") or []:
            if not isinstance(v, str):
                continue
            for d, doc in ep.documents.items():
                if d not in gold and doc.has(v):
                    votes.update(tuple(sorted((g, d))) for g in gold)
    return votes.most_common(1)[0][0] if votes else None


def _focus_before(ep: Episode, turn: Turn) -> str:
    """The focus when ``turn`` is asked: the last user turn's focus_after in the same session; none on a new day."""
    prev = [t for t in ep.turns if t.pos == turn.pos and t.index < turn.index and t.role == "user"]
    return prev[-1].raw.get("focus_after", "none") if prev else "none"


def check_probe(ep: Episode, t: Turn, F: Findings) -> dict:
    p = t.raw
    pid = p.get("probe_id")
    at = dict(file=ep.file, episode=ep.id, probe=pid, data={"line": f"turn {t.address}", "text": t.text})
    cell = p.get("cell")
    rec = {"probe": pid, "cell": cell, "address": t.address, "session": t.pos, "gap": None}
    if not isinstance(pid, str) or not pid:
        F.fail("format", f"turn {t.address}: a probe without a probe_id", **at)
    elif not pid.startswith(ep.id + "-"):
        F.warn("probe_id_prefix", f"{pid} does not start with {ep.id}-", **at)
    if cell not in CELLS:
        F.fail("format", f"cell {cell!r} is not one of {CELLS}", **at)
        return rec
    lists = {k: p.get(k) for k in ("answers", "stale_answers", "twin_answers", "evidence")}
    bad = [k for k, v in lists.items() if not isinstance(v, list)]
    if bad:
        F.fail("format", f"{', '.join(bad)} missing or not a list", **at)
        return rec
    answers, stale, twins, evidence = lists["answers"], lists["stale_answers"], lists["twin_answers"], lists["evidence"]
    values = [("answers", answers), ("stale_answers", stale), ("twin_answers", twins)]
    if any(not isinstance(v, str) or not norm(v) for _, vs in values for v in vs):
        F.fail("format", "a gold, stale or twin value that is not a non-empty string", **at)
        return rec
    if "as_of" in p and cell != "AO":
        F.warn("as_of_extra", f"as_of on a {cell} probe", **at)

    if cell in EMPTY_CELLS:
        if answers or evidence:
            F.fail("ph_ab", f"answers {answers} and evidence {evidence} must both be []", **at)
        if twins:
            F.fail("twin_convention", f"a {cell} probe with twin_answers {twins}", **at)
        if stale:
            F.warn("ph_ab_stale", f"stale_answers {stale}", **at)
        return rec
    if not answers or not evidence:
        F.fail("no_gold", f"answers {answers}, evidence {evidence}", **at)

    evs = [ep.resolve(item) for item in evidence]
    for ev in evs:
        if ev.error:
            F.fail("evidence", ev.error, **at)
    good = [ev for ev in evs if ev.error is None]

    # timing: every piece of evidence in an earlier session
    positions = []
    for ev in good:
        pos = ev.turn.pos if ev.turn is not None else ep.paste_pos(ev.doc_id)
        if pos is None:
            continue                            # a document never pasted fails on its own
        if pos >= t.pos:
            F.fail("probe_before_evidence", f"evidence {ev.label} is in session {pos + 1}, the probe in session "
                   f"{t.pos + 1}", **at)
        positions.append(pos)
    if positions:
        rec["gap"] = t.pos - max(positions)

    date_ok = cell == "AO"

    def found_in(value: str) -> str | None:
        """The first evidence item holding ``value``; for an AO probe, also the evidence turn whose session date
        it names (convention 7: "when did I tell you" is answered by the note's date)."""
        for ev in good:
            if has(value, ev.norm):
                return ev.label
        if date_ok:
            for ev in good:
                if ev.turn is not None and ev.turn.at is not None and names_date(value, ev.turn.at.date()):
                    return f"the date of {ev.label} ({ev.turn.at.date()})"
        return None

    labels = ", ".join(ev.label for ev in good) or "none resolves"
    rec["found"], rec["stale_said"] = {}, {}
    for a in answers:
        if norm(a) in ("yes", "no"):
            F.fail("yes_no_gold", f"gold {a!r}", **at)
        if len(a.split()) > LONG_GOLD_WORDS:
            F.warn("long_gold", f"gold of {len(a.split())} words: {a[:80]!r}", **at)
        rec["found"][a] = found_in(a)
        if rec["found"][a]:
            continue
        elsewhere = ep.where(a, before=t)
        titles = [d for d in _gold_docs(ep, good) if has(a, ep.documents[d].norm_title)]
        note = f"; it is in the title of {', '.join(titles)}, and a title is not evidence" if titles else ""
        F.fail("gold_not_in_evidence" if elsewhere else "gold_missing", f"gold {a!r} is not in its evidence ({labels})"
               + (f"; before the probe it occurs in {', '.join(elsewhere)}" if elsewhere else "") + note, **at)
    # Stale values (ruling 1 of "Set check, first run"): said before the probe, in a note, tell or paste turn or a
    # document pasted earlier; not necessarily in the evidence. Every place is recorded, the evidence's first, so
    # the oracle arm can show one beside the evidence.
    for s in stale:
        said = ep.said(s, before=t)
        rec["stale_said"][s] = [x for x in said if x in evidence] + [x for x in said if x not in evidence]
        if said:
            continue
        later = ep.said(s)
        if later:
            F.fail("stale_after_probe", f"stale value {s!r} is first said in {location(later[0])}, after the probe "
                   f"(turn {t.address})", **at)
        else:
            F.fail("stale_missing", f"stale value {s!r} is said nowhere in the episode", **at)

    # Twin values ("the discriminating detail must appear in one twin only"): each must occur in the twin and not
    # in the gold document, and no gold in the twin. The twin is the gold document's partner in the episode's pair;
    # for a probe outside the pair (an RC on the third document), any other document that holds the value.
    twin_ok = cell == "RS" or (cell == "RC" and ep.twins not in ("none", None))
    if twins and not twin_ok:
        F.fail("twin_convention", f"a {cell} probe" + (" in an untwinned episode" if cell == "RC" else "")
               + f" with twin_answers {twins} (convention 6 wants [])", **at)
    if cell == "RS" and not twins:
        F.fail("twin_convention", "an RS probe with no twin value", **at)
    if cell == "RS" and ep.twins == "none":
        F.warn("rs_untwinned", "an RS probe in an episode whose twins is none", **at)
    gold_docs = _holding(ep, good, answers)
    pair = twin_pair(ep) if twin_ok else None
    partner = sorted(set(pair) - gold_docs) if pair and gold_docs & set(pair) else None
    rec["gold_docs"], rec["twin_doc"] = sorted(gold_docs), partner
    if cell == "RC" and twin_ok and not twins:
        # an RC probe about the third document has no twin; one about a twin owes the other's title
        if pair is None:
            F.warn("rc_twin_empty", "an RC probe with no twin value in a twin episode whose pair is unknown", **at)
        elif partner:
            F.fail("twin_convention", f"an RC probe on {', '.join(sorted(gold_docs & set(pair)))}, one of the twins, "
                   f"with no twin value (convention 6: the twin's title, {', '.join(partner)})", **at)
    for v in twins:
        in_gold = [w for d in sorted(gold_docs) for w in ep.documents[d].has(v)]
        if in_gold:
            F.fail("twin_in_gold_document", f"twin value {v!r} occurs in {', '.join(in_gold[:4])}, in the document "
                   "whose evidence holds the gold", **at)
        candidates = partner if partner is not None else [d for d in ep.documents if d not in gold_docs]
        if not any(ep.documents[d].has(v) for d in candidates):
            elsewhere = ep.where(v, before=t)
            twin = f"the twin {', '.join(partner)}" if partner else "any other document"
            F.fail("twin_not_in_twin_document", f"twin value {v!r} occurs in no paragraph or title of {twin}"
                   + (f" (before the probe it occurs in {', '.join(elsewhere)})" if elsewhere else ""), **at)
    for a in answers if twins and partner else ():
        # the brief's "one twin only" read from the gold's side; a later article citing the first one's figure is
        # realistic, so a reader judges it
        in_twin = [w for d in partner for w in ep.documents[d].has(a)]
        if in_twin:
            F.warn("gold_in_twin_document", f"gold {a!r} also occurs in the twin: {', '.join(in_twin[:4])}", **at)

    # what each cell's evidence must hold
    kinds = Counter(ev.turn.type if ev.turn is not None else "paragraph" for ev in good)
    if cell == "DL":
        if not kinds["paragraph"]:
            F.fail("cell_evidence", "a DL probe whose evidence holds no document paragraph", **at)
        else:
            ev = next(ev for ev in good if ev.doc_id)
            numbers = list(ep.documents[ev.doc_id].paragraphs)
            rank = numbers.index(ev.paragraph) / max(len(numbers) - 1, 1)
            rec["depth"] = round(rank, 3)
            rec["third"] = "beginning" if rank < 1 / 3 else "middle" if rank < 2 / 3 else "end"
    if cell == "UP":
        if not kinds["note"]:
            F.fail("cell_evidence", "an UP probe whose evidence holds no note", **at)
        if not stale:
            F.warn("up_without_stale", "an UP probe with no stale value", **at)
    if cell == "TM":
        if not kinds["tell"]:
            F.fail("cell_evidence", "a TM probe whose evidence holds no tell", **at)
        focus = _focus_before(ep, t)
        rec["focus_before"] = focus
        if focus == "none":
            F.fail("tm_focus", f"turn {t.address}: asked while no document is in focus", **at)
    if cell == "AO":
        as_of = p.get("as_of")
        try:
            when = date.fromisoformat(str(as_of)[:10])
        except ValueError:
            F.fail("as_of", f"as_of {as_of!r} is not an ISO date", **at)
        else:
            if t.at is not None and when > t.at.date():
                F.warn("as_of_future", f"as_of {when} is after the probe's session date {t.at.date()}", **at)
    return rec


# ----- sizes -------------------------------------------------------------------------------------------------


def chat_message(role: str, content: str) -> str:
    """One Qwen3 chat message as its template writes it (`<|im_start|>role\\n...<|im_end|>\\n`)."""
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def check_size(ep: Episode, count_tokens: Callable[[str], int], F: Findings) -> dict:
    """Words (the brief's bands) beside Qwen3 tokens. The transcript is every turn with each document inside its
    paste turn, rendered as chat messages (no system message, no date headers): what ceiling-full puts in the
    window."""
    at = dict(file=ep.file, episode=ep.id)
    doc_tokens = {d: count_tokens(doc.text) for d, doc in ep.documents.items()}
    pasted_words = sum(doc.words for doc in ep.documents.values())
    pasted_tokens = sum(doc_tokens.values())
    turn_words = sum(len(t.text.split()) for t in ep.turns)
    chat = 0
    for t in ep.turns:
        content = t.text
        if t.type == "paste" and t.raw.get("doc_id") in ep.documents:
            content += "\n\n" + ep.documents[t.raw["doc_id"]].text
        chat += count_tokens(chat_message(t.role or "user", content))
    out = {"pasted_words": pasted_words, "pasted_tokens": pasted_tokens, "transcript_words": turn_words + pasted_words,
           "transcript_tokens": chat, "doc_tokens": doc_tokens,
           "doc_words": {d: doc.words for d, doc in ep.documents.items()}}
    if pasted_words > WORDS["pasted_max"]:
        F.fail("words_max", f"pastes {pasted_words:,} words; the brief's ceiling is {WORDS['pasted_max']:,}", **at)
    if pasted_tokens > TOKENS["pasted_max"]:
        F.fail("tokens", f"pastes {pasted_tokens:,} tokens; the bound is {TOKENS['pasted_max']:,}", **at)
    if ep.band == "small":
        if chat > TOKENS["small_transcript"]:
            F.fail("tokens", f"a small transcript of {chat:,} tokens; the bound is {TOKENS['small_transcript']:,}",
                   **at)
        if out["transcript_words"] > WORDS["small_transcript"]:
            F.warn("small_words", f"a small transcript of {out['transcript_words']:,} words (brief: at most about "
                   f"{WORDS['small_transcript']:,})", **at)
    elif ep.band in ("medium", "large"):
        # ruling 3 of "Set check, first run": banded by the brief's words; the tokens are recorded, never compared
        lo, hi = WORDS[ep.band]
        if not lo <= pasted_words <= hi:
            F.fail("band_words", f"a {ep.band} episode pastes {pasted_words:,} words; the brief's band is "
                   f"{lo:,}-{hi:,}", **at)
    return out


# ----- files and the pool --------------------------------------------------------------------------------------


def assignment(path) -> dict | None:
    """What a file was assigned, from its name: a test part's ten episodes and cells, or dev's twelve."""
    name = Path(path).name
    m = re.fullmatch(r"a52-episodes-test-(\d+)\.jsonl", name)
    if m and int(m[1]) in TEST_PARTS:
        k = int(m[1])
        return {"split": "test", "part": k, "ids": [f"d-test-{10 * (k - 1) + i:03d}" for i in range(1, 11)],
                "cells": TEST_PART_CELLS}
    if name == "a52-episodes-dev.jsonl":
        return {"split": "dev", "part": None, "ids": [f"d-dev-{i:03d}" for i in range(1, DEV["episodes"] + 1)],
                "cells": DEV_CELLS, "bands": DEV["bands"], "twins": DEV["twins"]}
    return None


def check_file(rel: str, episodes: Sequence[Episode], summaries: Sequence[dict], F: Findings) -> dict:
    asg = assignment(rel)
    cells = Counter(p["cell"] for s in summaries for p in s["probes"])
    bands = Counter(ep.band for ep in episodes)
    twins = sum(ep.twins not in ("none", None) for ep in episodes)
    out = {"split": asg["split"] if asg else None, "part": asg["part"] if asg else None, "episodes": len(episodes),
           "probes": sum(cells.values()), "cells": {c: cells[c] for c in CELLS},
           "bands": {b: bands[b] for b in BANDS}, "twin_episodes": twins}
    if asg is None:
        F.warn("no_assignment", "no counts are assigned to this file name", file=rel)
        return out
    ids = [ep.id for ep in episodes]
    if sorted(ids) != asg["ids"]:
        missing, extra = sorted(set(asg["ids"]) - set(ids)), sorted(set(ids) - set(asg["ids"]))
        F.fail("episode_ids", f"missing {missing}, unexpected {extra}" if missing or extra
               else f"repeated ids: {sorted(k for k, n in Counter(ids).items() if n > 1)}", file=rel)
    for c in CELLS:
        if cells[c] != asg["cells"][c]:
            F.fail("cell_counts", f"{c}: {cells[c]} probes, assigned {asg['cells'][c]}", file=rel)
    if asg["split"] == "dev":
        for b in BANDS:
            if bands[b] != asg["bands"][b]:
                F.fail("bands_twins", f"{bands[b]} {b} episodes, assigned {asg['bands'][b]}", file=rel)
        if twins != asg["twins"]:
            F.fail("bands_twins", f"{twins} twin episodes, assigned {asg['twins']}", file=rel)
    return out


def check_pooled(files: dict[str, dict], F: Findings) -> dict:
    parts = {f["part"]: f for f in files.values() if f["split"] == "test"}
    if sorted(parts) != list(TEST_PARTS):
        F.warn("pooled_pending", f"test parts present: {sorted(parts)}; the pool needs {list(TEST_PARTS)}")
        return {"checked": False, "parts": sorted(parts)}
    pooled = {"checked": True, "episodes": sum(f["episodes"] for f in parts.values()),
              "bands": {b: sum(f["bands"][b] for f in parts.values()) for b in BANDS},
              "twin_episodes": sum(f["twin_episodes"] for f in parts.values()),
              "cells": {c: sum(f["cells"][c] for f in parts.values()) for c in CELLS}}
    if pooled["episodes"] != POOLED_TEST["episodes"]:
        F.fail("bands_twins", f"the test parts hold {pooled['episodes']} episodes, not {POOLED_TEST['episodes']}")
    for b in BANDS:
        if pooled["bands"][b] != POOLED_TEST["bands"][b]:
            F.fail("bands_twins", f"the test parts hold {pooled['bands'][b]} {b} episodes, assigned "
                   f"{POOLED_TEST['bands'][b]}")
    if pooled["twin_episodes"] != POOLED_TEST["twins"]:
        F.fail("bands_twins", f"the test parts hold {pooled['twin_episodes']} twin episodes, assigned "
               f"{POOLED_TEST['twins']}")
    return pooled


# ----- dev against test ---------------------------------------------------------------------------------------


_NAME = re.compile(r"[A-Z][\w'’\-]*(?:[ \t]+[A-Z][\w'’\-]*)+")
_UNIT = (r"%|per ?cent|percent|km|kilometres?|kilometers?|metres?|meters?|cm|mm|miles?|ft|feet|inch(?:es)?|kg|kilos?|"
         r"grams?|g|lbs?|oz|ounces?|tons?|tonnes?|litres?|liters?|ml|gallons?|°\s?[cf]|degrees?|mph|km/h|kph|kwh|kw|"
         r"mw|gw|watts?|volts?|hz|ghz|kb|mb|gb|tb|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|"
         r"years?|people|pupils|students|staff|members|homes|houses|acres?|hectares?|sq ?ft|square (?:feet|metres?)|"
         r"k|bn|billion|million|thousand|quid|pence|p|dollars?|euros?|pounds?")
_VALUE = re.compile(r"(?<![\w.,])([£$€¥]\s?)?(\d[\d,]*(?:\.\d+)?)(?:\s?(" + _UNIT + r"))?(?![\w])", re.I)


def names_and_values(text: str, stopwords: set[str]) -> tuple[set[str], set[str]]:
    """The heuristic of the entity check: capitalised multi-word names (leading function words dropped, a
    possessive cut) and numbers with a unit or a currency sign, normalised for comparison."""
    names = set()
    for m in _NAME.finditer(text):
        segments, run = [], []
        for w in m.group(0).replace("’", "'").split():
            if w == "I" or w.startswith("I'"):          # "Suddenly I saw" holds no name
                segments.append(run)
                run = []
            else:
                run.append(w)
        for words in segments + [run]:
            while words and words[0].lower().strip("'") in stopwords:
                words.pop(0)
            if words and words[-1].endswith("'s"):
                words[-1] = words[-1][:-2]
            if len(words) >= 2:
                names.add(" ".join(w.lower() for w in words))
    values = set()
    for m in _VALUE.finditer(text):
        sign, number, unit = m.group(1), m.group(2).replace(",", "").rstrip("."), m.group(3)
        if sign or unit:
            values.add(f"{(sign or '').strip()}{number}{' ' + unit.lower() if unit else ''}")
    return names, values


def check_dev_vs_test(loaded: dict[str, list[Episode]], F: Findings) -> dict:
    from jepa.mind.bridge import STOPWORDS

    split = {rel: (assignment(rel) or {}).get("split") for rel in loaded}
    dev = [ep for rel, eps in loaded.items() if split[rel] == "dev" for ep in eps]
    test = [ep for rel, eps in loaded.items() if split[rel] == "test" for ep in eps]
    if not dev or not test:
        return {"checked": False}
    stop = set(STOPWORDS)

    def index(episodes):
        titles, books, names, values = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
        for ep in episodes:
            texts = [t.text for t in ep.turns]
            for d in ep.documents.values():
                titles[norm(d.title)].add(ep.id)
                if d.gutenberg:
                    books[d.gutenberg["ebook"]].add(ep.id)
                texts += [d.title, d.text]
            for text in texts:
                n, v = names_and_values(text, stop)
                for x in n:
                    names[x].add(ep.id)
                for x in v:
                    values[x].add(ep.id)
        return titles, books, names, values

    dt, db, dn, dv = index(dev)
    tt, tb, tn, tv = index(test)

    def shared(a, b):
        # values with more digits first: "£21000" says more than "24 hours"
        keys = sorted(set(a) & set(b), key=lambda k: (-sum(c.isdigit() for c in str(k)), str(k)))
        return {str(k): {"dev": sorted(a[k]), "test": sorted(b[k])} for k in keys}

    out = {"checked": True, "titles": shared(dt, tt), "gutenberg": shared(db, tb), "names": shared(dn, tn),
           "values": shared(dv, tv), "n_names": [len(dn), len(tn)], "n_values": [len(dv), len(tv)]}
    # What both splits share is renamed in dev (ruling 4), so these failures go on the dev file's list; their data
    # holds dev's own words only.
    file_of = {ep.id: rel for rel, eps in loaded.items() for ep in eps}
    for title, eps in out["titles"].items():
        for eid in eps["dev"]:
            own = next(d.title for ep in dev if ep.id == eid for d in ep.documents.values() if norm(d.title) == title)
            F.fail("dev_test_shared", f"title {title!r} in dev {eps['dev']} and test {eps['test']}", file=file_of[eid],
                   episode=eid, data={"rename": own})
    for book, eps in out["gutenberg"].items():
        for eid in eps["dev"]:
            F.fail("dev_test_shared", f"Gutenberg ebook {book} in dev {eps['dev']} and test {eps['test']}",
                   file=file_of[eid], episode=eid, data={"ebook": int(book)})
    out["ruled_names"] = {}
    for name in RENAME_IN_DEV:
        # the surname, case-sensitive ("Hale" the name, not "hale" the word), so a renamed "Dr Achterberg" counts
        surname = name.split()[-1]
        in_dev = [ep.id for ep in dev if mentions(ep, surname)]
        in_test = [ep.id for ep in test if mentions(ep, surname)]
        out["ruled_names"][name] = {"dev": in_dev, "test": in_test}
        if in_test:
            for eid in in_dev:
                F.fail("dev_test_name", f"{name} (surname {surname!r}) is in dev {eid} and in test {in_test}",
                       file=file_of[eid], episode=eid, data={"rename": name})
    for name, eps in out["names"].items():
        F.warn("dev_test_names", f"{name!r}: dev {eps['dev']}, test {eps['test']}")
    for value, eps in out["values"].items():
        F.warn("dev_test_values", f"{value!r}: dev {eps['dev']}, test {eps['test']}")
    return out


def mentions(ep: Episode, name: str) -> bool:
    """Whether ``name`` stands as a whole word, case-sensitive, in a turn, title or paragraph of ``ep``."""
    pattern = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)")
    texts = [t.text for t in ep.turns] + [x for d in ep.documents.values() for x in [d.title, *d.paragraphs.values()]]
    return any(pattern.search(x) for x in texts)


# ----- the overlap check (a52-evaluation.md §2) ---------------------------------------------------------------


_A37 = (("goal", "A37 goals"), ("part_one", "A37 requests"), ("distractors", "A37 distractors"),
        ("part_two", "A37 requests"))
EXISTING = (
    # (set, file, ((field, the name a fix list gives its lines), ...)): every text field read on its own by
    # check_heldout_overlap.read_rows (a list one row per item, a dict item by its text); A42's piles split into
    # paragraphs, the unit A52's documents are read in.
    ("A37", "configs/a37-episodes-dev.jsonl", _A37),
    ("A37", "configs/a37-episodes-test.jsonl", _A37),
    ("A41", "configs/a41-routing-dev.jsonl", (("text", "A41"),)),
    ("A41", "configs/a41-routing-test.jsonl", (("message", "A41"),)),
    ("A41", "configs/a41v2-routing-dev.jsonl", (("message", "A41"),)),
    ("A41", "configs/a41v2-routing-test.jsonl", (("message", "A41"),)),
    ("A41", "configs/a41v3-routing-test.jsonl", (("message", "A41"),)),
    ("A41", "configs/a41v11-requests-test.jsonl", (("message", "A41"),)),
    ("A41", "configs/a41v12-test.jsonl", (("message", "A41"),)),
    ("A41", "configs/a41L1-test.jsonl", (("message", "A41"),)),
    ("A42", "configs/a42-piles-dev.jsonl", (("pile", "A42 piles"), ("questions", "A42 questions"))),
    ("A42", "configs/a42-piles-test.jsonl", (("pile", "A42 piles"), ("questions", "A42 questions"))),
    ("A43", "configs/a43-conversations-dev.jsonl", (("turns", "A43 conversations"),)),
    ("A43", "configs/a43-conversations-test.jsonl", (("turns", "A43 conversations"),)),
    ("A43", "configs/a43-controls.jsonl", (("turns", "A43 controls"), ("reply", "A43 controls"))),
    ("A43 v2", "configs/a43v2-conversations-test.jsonl", (("turns", "A43 v2 conversations"),)),
    ("A45", "configs/a45-test.jsonl", (("turns", "A45 conversations"),)),
    ("A45", "configs/a45-train.jsonl", (("context", "A45 training messages"), ("message", "A45 training messages"))),
    ("A45", "configs/a45-controls.jsonl", (("message", "A45 controls"), ("reply", "A45 controls"))),
    ("A38 step 9c", "configs/a38-step9c-controls.jsonl", (("message", "A38 step 9c"), ("reply", "A38 step 9c"))),
    ("A38 step 9c", "configs/a38-step9c-impersonal.txt", (("text", "A38 step 9c"),)),
    ("A38 step 9c", "configs/a38-step9c-probe.txt", (("text", "A38 step 9c"),)),
)
FILLERS_SOURCE = ("A37", "scripts/eval_resume.py", "FILLERS", "A37a fillers")   # also A42's forced fillers
TOLD_LABELS = {"lines": "A1-A3 told lines", "questions": "A1-A3 questions"}
OTHER_SPLIT = "the other split"      # what a test fix list calls a dev line, and nothing more


def episode_rows(ep: Episode) -> list[dict]:
    """Every turn and every document paragraph of an episode as check_heldout_overlap rows, each with its kind: a
    turn, a paragraph an author wrote, or a paragraph of a Gutenberg book."""
    rows = [{"id": f"{ep.id}:{t.address}", "text": t.text, "kind": "turn"} for t in ep.turns if t.text.strip()]
    for d in ep.documents.values():
        kind = "book" if d.gutenberg else "paragraph"
        rows += [{"id": f"{ep.id}:{d.doc_id}¶{n}", "text": p, "kind": kind} for n, p in d.paragraphs.items()]
    return rows


def _literal(path: Path, name: str):
    """A module-level literal read without importing its module (eval_resume imports the product)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"{name} is not a literal in {path}")


def _told_episodes(split: str, root: Path) -> tuple[bytes, str]:
    """A1-A3's episodes of one split, checked against the data manifest's sha256: data/mind's file when it is
    there, else rebuilt from the told world as `scripts/a53_j1.py` does."""
    want = json.loads((root / relative(TOLD_MANIFEST)).read_text(encoding="utf-8"))["files"][f"episodes_{split}.jsonl"]
    path = root / "data" / "mind" / f"episodes_{split}.jsonl"
    if path.is_file():
        blob, how = path.read_bytes(), f"read {relative(path)}"
    else:
        from jepa.mind import data as D
        world = D.ToldWorld(seed=0, invented_frac=0.15, conversational_frac=D.TOLD_CONVERSATIONAL_FRAC)
        episodes, _ = D.build_episodes(world, split, want["rows"], seed=0)
        blob = "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n" for e in episodes).encode()
        how = "rebuilt from the told world"
    if sha256_bytes(blob) != want["sha256"]:
        raise SystemExit(f"A1-A3's {split} episodes ({how}) hash to {sha256_bytes(blob)}, not the manifest's "
                         f"{want['sha256']}")
    return blob, how


def existing_rows(root: Path = ROOT) -> tuple[list[dict], list[dict]]:
    """Every existing set the registration names, as check_heldout_overlap rows tagged with their set; and what
    was read. A file or field that reads as empty stops the run: an empty set compares nothing and passes."""
    import check_heldout_overlap as OV

    rows: list[dict] = []
    read: list[dict] = []

    def add(name: str, label: str, source: str, field_: str, got: list[dict], how: str = "read") -> None:
        if not got:
            raise SystemExit(f"{source} read no rows for field {field_!r}: the overlap check would compare nothing")
        stem = Path(source).name
        rows.extend({"id": f"{name}|{stem}|{field_}|{r['id']}", "text": r["text"], "set": name, "label": label}
                    for r in got)
        read.append({"set": name, "label": label, "file": source, "field": field_, "rows": len(got), "how": how})

    for name, rel, fields in EXISTING:
        path = root / rel
        if not path.is_file():
            raise SystemExit(f"{rel} is missing: the overlap check needs every existing set")
        for f, label in fields:
            got = OV.read_rows(path, [f])
            if f == "pile":
                got = [{"id": f"{r['id']}¶{n}", "text": para} for r in got
                       for n, para in enumerate(p for p in re.split(r"\n\s*\n", r["text"]) if p.strip())]
            add(name, label, rel, f, got)
    name, rel, var, label = FILLERS_SOURCE
    add(name, label, rel, var, [{"id": str(n), "text": t} for n, t in enumerate(_literal(root / rel, var), 1)])
    with tempfile.TemporaryDirectory() as tmp:
        for split in ("dev", "test"):
            blob, how = _told_episodes(split, root)
            path = Path(tmp) / f"episodes_{split}.jsonl"
            path.write_bytes(blob)
            for f in ("lines", "questions"):
                add("A1-A3", TOLD_LABELS[f], f"data/mind/episodes_{split}.jsonl", f, OV.read_rows(path, [f]), how)
    return rows, read


def nearest_indexed(held: Sequence[dict], design: Sequence[dict]) -> list[dict]:
    """`check_heldout_overlap.nearest(held, design)` through an inverted index: the same content words, Jaccard,
    exact rule and nearest row (the first in design order to reach the best Jaccard). A held line sharing no word
    with a design line has Jaccard 0 against it and is never compared, which turns minutes into seconds."""
    from jepa.mind.bridge import content_words

    vocab: dict[str, int] = {}
    sizes, pairs_w, pairs_d = [], [], []
    for j, row in enumerate(design):
        words = set(content_words(row["text"]))
        sizes.append(len(words))
        for w in words:
            pairs_w.append(vocab.setdefault(w, len(vocab)))
            pairs_d.append(j)
    sizes_a = np.asarray(sizes, dtype=np.int64)
    w_arr, d_arr = np.asarray(pairs_w, dtype=np.int64), np.asarray(pairs_d, dtype=np.int64)
    order = np.argsort(w_arr, kind="stable")
    d_sorted = d_arr[order]
    starts = np.searchsorted(w_arr[order], np.arange(len(vocab) + 1))
    exact = {" ".join(row["text"].lower().split()) for row in design}
    out = []
    for h in held:
        mine = set(content_words(h["text"]))
        ids = [vocab[w] for w in mine if w in vocab]
        best, score = (0 if design else None), 0.0
        if ids:
            cand = np.concatenate([d_sorted[starts[i]:starts[i + 1]] for i in ids])
            hits, shared = np.unique(cand, return_counts=True)
            jac = shared / (len(mine) + sizes_a[hits] - shared)
            k = int(np.argmax(jac))
            best, score = int(hits[k]), float(jac[k])
        out.append({"id": h["id"], "text": h["text"],
                    "nearest_id": None if best is None else design[best]["id"],
                    "nearest_text": None if best is None else design[best]["text"], "jaccard": score,
                    "exact": best is not None and " ".join(h["text"].lower().split()) in exact})
    return out


PLANTED = ("__planted_exact__", "__planted_near__")


def overlap(held: Sequence[dict], design: Sequence[dict], near: float = NEAR) -> dict:
    """check_heldout_overlap's report over ``held`` against ``design``, with its mutant: an existing line planted
    among the held rows as an exact copy and as a near one (the same words, punctuated apart, so only the Jaccard
    path can catch it). Unless both are flagged the run stops: a check that cannot catch a copy it was handed is
    decoration (docs/plan/failure-points.md, shape 1)."""
    seed = next((r for r in design if r.get("set") and len(set(r["text"].lower().split())) >= 4), None)
    plants = [] if seed is None else [{"id": PLANTED[0], "text": seed["text"]},
                                      {"id": PLANTED[1], "text": seed["text"] + " ?"}]
    rows = nearest_indexed(list(held) + plants, design)
    by_id = {r["id"]: r for r in rows}
    caught = None
    if plants:
        e, n = by_id[PLANTED[0]], by_id[PLANTED[1]]
        caught = bool(e["exact"] and (n["jaccard"] >= near) and not n["exact"])
        if not caught:
            raise SystemExit("the overlap check missed the existing line planted as an exact and a near copy: "
                             f"{seed['text']!r}")
    rows = [r for r in rows if r["id"] not in PLANTED]
    scores = sorted(r["jaccard"] for r in rows)
    sets = Counter(r.get("set", "A52 dev") for r in design)
    kinds = {r["id"]: r.get("kind") for r in held}
    labels = {r["id"]: r.get("label", r.get("set", "?")) for r in design}
    copies: dict[str, dict] = {}
    for r in design:
        copies.setdefault(" ".join(r["text"].lower().split()), r)
    flagged, waived = [], Counter()
    for r in rows:
        if not (r["exact"] or r["jaccard"] >= near):
            continue
        if len(r["text"].split()) <= WAIVED_WORDS:
            waived["exact" if r["exact"] else "near"] += 1          # ruling 2: counted, never listed
            continue
        # the line an exact copy copies (check_heldout_overlap names only the nearest by Jaccard, which for a line
        # of no content words is the first design line), and the name of the set it matched
        copied = copies.get(" ".join(r["text"].lower().split())) if r["exact"] else None
        to = copied["id"] if copied else r["nearest_id"]
        flagged.append({**r, "kind": kinds.get(r["id"]), "exact_id": copied and copied["id"],
                        "exact_text": copied and copied["text"], "matched_set": labels.get(to)})
    return {"n_held": len(rows), "n_design": len(design), "design_by_set": dict(sets), "near": near,
            "n_exact": sum(r["exact"] for r in rows), "n_near": sum(r["jaccard"] >= near for r in rows),
            "quantiles": {q: scores[int(q * (len(scores) - 1))] for q in (0.5, 0.9, 0.99)} if scores else {},
            "planted_caught": caught, "planted_from": None if seed is None else seed["id"],
            "n_waived": sum(waived.values()), "waived": dict(waived),
            "flagged_by_kind": dict(Counter(f["kind"] for f in flagged)), "flagged": flagged}


def check_overlap(loaded: dict[str, list[Episode]], existing: Sequence[dict], F: Findings) -> dict:
    """Ruling 2 of "Set check, first run": a line of more than three words that copies a line, or sits at Jaccard
    >= 0.6 with one, is reworded by its author: a test line against the dev set and every existing set, a dev line
    against every existing set. A Gutenberg paragraph is reported, never failed: no author wrote it."""
    split = {rel: (assignment(rel) or {}).get("split") for rel in loaded}
    file_of = {ep.id: rel for rel, eps in loaded.items() for ep in eps}
    test = [r for rel, eps in loaded.items() if split[rel] == "test" for ep in eps for r in episode_rows(ep)]
    dev = [r for rel, eps in loaded.items() if split[rel] == "dev" for ep in eps for r in episode_rows(ep)]
    as_design = [dict(r, label=OTHER_SPLIT) for r in dev]
    out = {}
    for name, held, design in (("test", test, as_design + list(existing)), ("dev", dev, list(existing))):
        if not held:
            continue
        out[name] = overlap(held, design)
        for r in out[name]["flagged"]:
            rule = "overlap_book" if r["kind"] == "book" else "overlap_exact" if r["exact"] else "overlap_near"
            to, text = (r["exact_id"], r["exact_text"]) if r["exact"] else (r["nearest_id"], r["nearest_text"])
            episode, line = r["id"].split(":", 1)
            data = {"line": f"turn {line}" if r["kind"] == "turn" else line.replace("¶", " ¶"), "text": r["text"],
                    "set": r["matched_set"], "exact": r["exact"], "jaccard": round(r["jaccard"], 2)}
            (F.warn if rule == "overlap_book" else F.fail)(
                rule, f"{r['id']} {r['text'][:90]!r} ~ {to} {str(text)[:90]!r} (Jaccard {r['jaccard']:.2f})",
                file=file_of.get(episode), episode=episode, data=data)
    return out


# ----- fix lists (ruling 4) -------------------------------------------------------------------------------------


# Warnings that ask an author's judgement on their own labels; the other warnings are the manager's to read.
JUDGEMENT = ("gold_in_twin_document", "rc_twin_empty", "long_gold", "as_of_future", "small_words")
HINTS = {
    "overlap_exact": "Reword it.",
    "overlap_near": "Reword it.",
    "stale_after_probe": "A stale value must be said before its probe: drop it from stale_answers, or ask the probe "
                         "after it is said.",
    "stale_missing": "Drop it from stale_answers, or say it before the probe.",
    "twin_in_gold_document": "Choose a twin value that occurs only in the twin document.",
    "twin_not_in_twin_document": "Choose a twin value that occurs in the twin document.",
    "gold_in_twin_document": "Choose a gold value that occurs only in the gold document.",
    "gold_not_in_evidence": "Point the evidence at the paragraph or turn that holds the gold.",
    "gold_missing": "Correct the gold, or point the evidence at where it is said.",
    "band_words": "Change the band, or the pasted length.",
}


def fix_list_name(rel: str) -> str:
    """`configs/a52-episodes-test-1.jsonl` -> `a52-fixes-test-1.md`."""
    return "a52-fixes-" + Path(rel).stem.removeprefix("a52-episodes-") + ".md"


def _line_key(entry: dict) -> tuple:
    """Episode-level items first, then turns in order, then paragraphs by document and number."""
    line = (entry.get("data") or {}).get("line", "")
    if m := re.fullmatch(r"turn (\d+)\.(\d+)", line):
        return 1, "", int(m[1]), int(m[2])
    if m := re.fullmatch(r"(\S+) ¶(\d+)", line):
        return 2, m[1], int(m[2]), 0
    return 0, "", 0, 0


def fix_item(entry: dict) -> str:
    """One item of a fix list: the line, its own text, the rule and what to do; an overlap names the matched set,
    never its text."""
    rule, d = entry["rule"], entry.get("data") or {}
    hint = HINTS.get(rule, "")
    if rule in ("overlap_exact", "overlap_near"):
        how = "copies a line of" if d["exact"] else "is close to a line of"
        score = "" if d["exact"] else f" (content-word Jaccard {d['jaccard']:.2f})"
        return f"{d['line']}, {json.dumps(_clip(d['text'], 400), ensure_ascii=False)}: {rule}, {how} {d['set']}{score}. {hint}"
    what = f"{rule}: {entry['detail']}." if hint else f"{rule} ({RULES[rule]}): {entry['detail']}."
    if entry.get("probe") and d.get("line"):
        return (f"probe {entry['probe']} ({d['line']}), {json.dumps(_clip(d['text'], 400), ensure_ascii=False)}: "
                f"{what} {hint}").rstrip()
    return f"{what} {hint}".rstrip()


def fix_list(rel: str, sha: str, entries: Sequence[dict], episode_order: Sequence[str]) -> str:
    """The fix list of one episode file: its failures and judgement warnings, by episode, in its author's words.
    What the other split shares is renamed in one line for the whole file (ruling 4)."""
    whole, by_episode = [], defaultdict(list)
    renames = {"dev_test_name": defaultdict(list), "title": defaultdict(list), "ebook": defaultdict(list)}
    for e in entries:
        d = e.get("data") or {}
        if e["rule"] == "dev_test_name":
            renames["dev_test_name"][d["rename"]].append(e["episode"])
        elif e["rule"] == "dev_test_shared":
            renames["title" if "rename" in d else "ebook"][d.get("rename") or f"Gutenberg ebook {d['ebook']}"].append(
                e["episode"])
        elif e["episode"]:
            by_episode[e["episode"]].append(e)
        else:
            whole.append(f"- {fix_item(e)}")

    def where(groups):
        return "; ".join(f"{k} ({', '.join(sorted(set(v)))})" for k, v in groups.items())

    for kind, lead in (("dev_test_name", "rename everywhere in your file, surnames used alone included"),
                       ("title", "rename everywhere in your file"), ("ebook", "use another book than")):
        if renames[kind]:
            whole.append(f"- {lead}: {where(renames[kind])}.")
    body = (["", "## The whole file", ""] + whole) if whole else []
    for eid in [x for x in episode_order if x in by_episode] + [x for x in by_episode if x not in episode_order]:
        body += ["", f"## {eid}", ""] + [f"- {fix_item(e)}" for e in sorted(by_episode[eid], key=_line_key)]
    other = any((e.get("data") or {}).get("set") == OTHER_SPLIT for e in entries)
    n = sum(line.startswith("- ") for line in body)
    L = [f"# A52 fixes for `{rel}`", "",
         f"From `scripts/a52_set.py`, the set check, on the file at sha256 `{sha[:16]}`. Each item names the episode, "
         "the turn, probe or paragraph, your own line, the rule and what to do. An overlap names only the set the "
         "line matched" + ("; \"the other split\" is the other half of this evaluation set" if other else "")
         + f". Lines of {WAIVED_WORDS} words or fewer are waived and not listed. Fix every item; the check is then "
         "run again.", "", f"{n} items." if n else "Nothing to fix."]
    return "\n".join(L + body) + "\n"


def foreign_text(markdown_text: str, own: Iterable[str], foreign: Iterable[str]) -> list[str]:
    """Lines of the other split (more than three words) that a fix list shows and its own file does not hold."""
    hay = padded(markdown_text)
    own_padded = [padded(x) for x in own]
    return [x for x in foreign if len(x.split()) > WAIVED_WORDS and has(x, hay)
            and not any(has(x, o) for o in own_padded)]


def episode_texts(episodes: Iterable[Episode]) -> list[str]:
    return [x for ep in episodes for x in [t.text for t in ep.turns]
            + [y for d in ep.documents.values() for y in [d.title, *d.paragraphs.values()]] if x.strip()]


def fix_lists(F: Findings, loaded: dict[str, list[Episode]], shas: dict[str, str]) -> dict[str, dict]:
    """Ruling 4: one fix list per episode file. The dev list shows no test text and a test list no dev text; a
    list that would is refused, since an author who sees the other split's lines can echo them."""
    split = {rel: (assignment(rel) or {}).get("split") for rel in loaded}
    file_of = {ep.id: rel for rel, eps in loaded.items() for ep in eps}
    entries = defaultdict(list)
    for e in F.failures + [w for w in F.warnings if w["rule"] in JUDGEMENT]:
        rel = e["file"] or file_of.get(e["episode"])
        if rel in loaded:
            entries[rel].append(e)
    out = {}
    for rel, eps in loaded.items():
        md = fix_list(rel, shas[rel], entries[rel], [ep.id for ep in eps])
        other = "test" if split[rel] == "dev" else "dev" if split[rel] == "test" else None
        foreign = episode_texts(ep for r, es in loaded.items() if split[r] == other for ep in es)
        leaked = foreign_text(md, episode_texts(eps), foreign)
        if leaked:
            raise SystemExit(f"the fix list for {rel} would show {len(leaked)} lines of the {other} split, e.g. "
                             f"{leaked[0][:80]!r}; refusing to write it")
        out[rel] = {"name": fix_list_name(rel), "findings": len(entries[rel]),
                    "items": sum(line.startswith("- ") for line in md.splitlines()), "markdown": md}
    return out


# ----- the gold check's own mutant ----------------------------------------------------------------------------


PLANTED_GOLD = "zqxv planted gold"


def gold_mutant(loaded: dict[str, list[Episode]]) -> dict:
    """The first answerable probe with document evidence, its gold swapped for a string absent from the episode:
    the gold rule must fail it, or the check stops."""
    for eps in loaded.values():
        for ep in eps:
            for t in ep.turns:
                if t.type == "probe" and t.raw.get("cell") in ("DL", "RS") and t.raw.get("answers"):
                    mutant = copy.deepcopy(ep)
                    turn = mutant.by_address[t.address]
                    turn.raw["answers"] = [PLANTED_GOLD]
                    scratch = Findings()
                    check_probe(mutant, turn, scratch)
                    caught = any(f["rule"] == "gold_missing" for f in scratch.failures)
                    if not caught:
                        raise SystemExit(f"the gold check missed a gold planted outside the evidence of "
                                         f"{t.raw.get('probe_id')}")
                    return {"probe": t.raw.get("probe_id"), "planted": PLANTED_GOLD, "caught": caught}
    return {"probe": None, "caught": None}


# ----- the whole check ----------------------------------------------------------------------------------------


def check(paths: Iterable, *, gutenberg: Gutenberg, count_tokens: Callable[[str], int],
          existing: Sequence[dict] | None = None, existing_read: Sequence[dict] = (),
          tokenizer: dict | None = None) -> dict:
    """The set check over ``paths``; the report the artefacts are written from."""
    t0 = time.time()
    F = Findings()
    loaded: dict[str, list[Episode]] = {}
    shas: dict[str, str] = {}
    for path in paths:
        rel = relative(path)
        shas[rel] = sha256_bytes(Path(path).read_bytes())
        episodes, bad = load_file(path, gutenberg)
        for line, err in bad:
            F.fail("json", f"line {line}: {err}", file=rel)
        loaded[rel] = episodes
    episodes_out, files_out = [], {}
    for rel, episodes in loaded.items():
        summaries = []
        for ep in episodes:
            s = check_episode(ep, F)
            s["size"] = check_size(ep, count_tokens, F)
            summaries.append(s)
        files_out[rel] = check_file(rel, episodes, summaries, F)
        files_out[rel]["sha256"] = shas[rel]
        files_out[rel]["dl_thirds"] = dict(Counter(p.get("third") for s in summaries for p in s["probes"]
                                                   if p["cell"] == "DL" and p.get("third")))
        episodes_out += summaries
    seen: dict[str, str] = {}
    for s in episodes_out:
        for p in s["probes"]:
            if p["probe"] is None:
                continue                            # a probe without an id fails as format
            if p["probe"] in seen:
                F.fail("probe_ids", f"{p['probe']} is in {seen[p['probe']]} and {s['id']}", file=s["file"],
                       episode=s["id"], probe=p["probe"])
            seen.setdefault(p["probe"], s["id"])
    ids = Counter(s["id"] for s in episodes_out)
    for eid, n in ids.items():
        if n > 1:
            F.fail("episode_ids", f"episode id {eid} is used {n} times")
    pooled = check_pooled(files_out, F)
    dev_test = check_dev_vs_test(loaded, F)
    overlap_out = check_overlap(loaded, existing, F) if existing is not None else None
    mutants = {"gold": gold_mutant(loaded),
               "overlap": {k: {"caught": v["planted_caught"], "from": v["planted_from"]}
                           for k, v in (overlap_out or {}).items()}}
    gutenberg_out = [{"episode": ep.id, "doc_id": d.doc_id, "title": d.title, **d.gutenberg,
                      "sha256": gutenberg.pins.get(str(d.gutenberg["ebook"]), {}).get("sha256")}
                     for eps in loaded.values() for ep in eps for d in ep.documents.values() if d.gutenberg]
    for rel in files_out:
        files_out[rel]["failures"] = sum((f["file"] or "") == rel for f in F.failures)
    return {
        "script": "scripts/a52_set.py", "registration": "docs/plan/endgame.md, 'A52 slices 1–3, pre-registered "
        "2026-10-06'; docs/plan/a52-evaluation.md §1 (the set check) and §2 (the overlap check); the rulings of "
        "'Set check, first run' (2026-10-06)",
        "verdict": "FAIL" if F.failures else "PASS",
        "n_failures": len(F.failures), "n_warnings": len(F.warnings),
        "failures_by_rule": dict(F.rules().most_common()), "warnings_by_rule": dict(F.rules(False).most_common()),
        "rules": RULES, "files": files_out, "pooled_test": pooled,
        "fix_lists": fix_lists(F, loaded, shas),
        "bands": band_summary(episodes_out), "episodes": episodes_out,
        "gutenberg": gutenberg_out,
        "gutenberg_pins": {"file": relative(gutenberg.pins_path), "pinned_this_run": gutenberg.pinned_now,
                           "downloaded_this_run": gutenberg.downloaded},
        "tokenizer": tokenizer, "dev_vs_test": dev_test, "overlap": overlap_out, "existing_read": list(existing_read),
        "mutants": mutants, "failures": F.failures, "warnings": F.warnings,
        "elapsed_s": round(time.time() - t0, 1),
    }


def band_summary(episodes: Sequence[dict]) -> dict:
    out = {}
    for b in BANDS:
        rows = [e["size"] for e in episodes if e["band"] == b]
        if not rows:
            continue

        def span(key):
            xs = [r[key] for r in rows]
            return {"min": min(xs), "median": statistics.median(xs), "max": max(xs)}

        out[b] = {"episodes": len(rows), "pasted_words": span("pasted_words"), "pasted_tokens": span("pasted_tokens"),
                  "transcript_words": span("transcript_words"), "transcript_tokens": span("transcript_tokens")}
    return out


# ----- artefacts ----------------------------------------------------------------------------------------------


def _clip(text, n: int = 110) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def markdown(report: dict) -> str:
    L = [f"# A52 set check: {report['verdict']}", "",
         f"`scripts/a52_set.py`; {report['registration']}. {report['n_failures']} failures and "
         f"{report['n_warnings']} warnings over {len(report['files'])} files, "
         f"{len(report['episodes'])} episodes and {sum(f['probes'] for f in report['files'].values())} probes. "
         "A failure is for an author to fix or the manager to waive in writing; a warning is for a reader to judge.",
         "", "## Files", "",
         "| file | sha256 | episodes | probes | " + " | ".join(CELLS) + " | small/medium/large | twins | DL thirds | "
         "failures | fix list |",
         "|---|---|---|---|" + "---|" * len(CELLS) + "---|---|---|---|---|"]
    for rel, f in report["files"].items():
        thirds = "/".join(str(f["dl_thirds"].get(k, 0)) for k in ("beginning", "middle", "end"))
        fixes = report.get("fix_lists", {}).get(rel, {})
        L.append(f"| {rel} | `{f['sha256'][:12]}` | {f['episodes']} | {f['probes']} | "
                 + " | ".join(str(f["cells"][c]) for c in CELLS)
                 + f" | {'/'.join(str(f['bands'][b]) for b in BANDS)} | {f['twin_episodes']} | {thirds} | "
                 f"{f.get('failures', 0)} | `{fixes.get('name', '-')}` ({fixes.get('items', 0)} items) |")
    p = report["pooled_test"]
    if p.get("checked"):
        L += ["", f"Pooled test: {p['episodes']} episodes; bands "
              + ", ".join(f"{b} {p['bands'][b]}" for b in BANDS) + f"; {p['twin_episodes']} twin episodes; cells "
              + ", ".join(f"{c} {p['cells'][c]}" for c in CELLS) + "."]
    L += ["", "## Failures by rule", "", "| rule | n | what |", "|---|---|---|"]
    L += [f"| {r} | {n} | {RULES[r]} |" for r, n in report["failures_by_rule"].items()] or ["| none | 0 | |"]
    L += ["", "## Warnings by rule", "", "| rule | n | what |", "|---|---|---|"]
    L += [f"| {r} | {n} | {RULES[r]} |" for r, n in report["warnings_by_rule"].items()] or ["| none | 0 | |"]

    def listing(entries, cap=None):
        out, by_rule = [], defaultdict(list)
        for e in entries:
            by_rule[e["rule"]].append(e)
        for rule, es in by_rule.items():
            out += ["", f"### {rule} ({len(es)})", ""]
            for e in es[:cap] if cap else es:
                where = " / ".join(x for x in (e["episode"], e["probe"]) if x) or e["file"] or "set"
                out.append(f"- {where}: {_clip(e['detail'], 400)}")
            if cap and len(es) > cap:
                out.append(f"- … and {len(es) - cap} more in the JSON")
        return out

    overlap_rules = ("overlap_exact", "overlap_near", "overlap_book")
    L += ["", "## Failures"] + listing([f for f in report["failures"] if f["rule"] not in overlap_rules])
    L += ["", "## Warnings"] + listing([w for w in report["warnings"] if w["rule"] not in overlap_rules], cap=40)
    L += ["", "## Sizes per band (words; Qwen3-1.7B tokens)", "",
          "Transcript tokens: every turn as a Qwen3 chat message, each document inside its paste turn, no system "
          "message or date headers.", "",
          "| band | episodes | pasted words min / median / max | pasted tokens min / median / max | "
          "transcript words | transcript tokens |", "|---|---|---|---|---|---|"]
    for b, s in report["bands"].items():
        def mmm(key):
            return " / ".join(f"{s[key][k]:,.0f}" for k in ("min", "median", "max"))
        L.append(f"| {b} | {s['episodes']} | {mmm('pasted_words')} | {mmm('pasted_tokens')} | "
                 f"{mmm('transcript_words')} | {mmm('transcript_tokens')} |")
    L += ["", "## Episodes", "", "The twin pair is read off the RS probes (`twin_pair`); the twin rules use it.", "",
          "| episode | band | twins | pair | sessions | days | docs | pasted words | pasted tokens | "
          "transcript tokens | notes | tells | nothing | probes | max gap |", "|---|" + "---|" * 14]
    for e in report["episodes"]:
        s = e["size"]
        gaps = [p["gap"] for p in e["probes"] if p.get("gap") is not None]
        pair = "+".join(e["twin_pair"]) if e.get("twin_pair") else "-"
        L.append(f"| {e['id']} | {e['band']} | {e['twins']} | {pair} | {e['sessions']} | {e['span_days']} | "
                 f"{e['documents']} | "
                 f"{s['pasted_words']:,} | {s['pasted_tokens']:,} | {s['transcript_tokens']:,} | {e['notes']} | "
                 f"{e['tells']} | {e['nothing']} | {len(e['probes'])} | {max(gaps, default='-')} |")
    if report["gutenberg"]:
        L += ["", "## Gutenberg documents", "", f"Pins: `{report['gutenberg_pins']['file']}`.", "",
              "| episode | doc | ebook | sha256 | range | file ¶ | words | substitutions (unused) | edits (found once) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for g in report["gutenberg"]:
            once = sum(e["occurrences"] == 1 for e in g.get("edits", []))
            L.append(f"| {g['episode']} | {g['doc_id']} | {g['ebook']} | `{(g.get('sha256') or '')[:12]}` | "
                     f"{g.get('range')} | {g.get('file_paragraphs')} | {g.get('words', 0):,} | "
                     f"{g.get('substitutions')} ({len(g.get('substitutions_unused', []))}) | "
                     f"{g.get('planted_edits')} ({once}) |")
    d = report["dev_vs_test"]
    if d.get("checked"):
        L += ["", "## Dev against test", "",
              f"Shared titles: {len(d['titles'])}; shared Gutenberg books: {len(d['gutenberg'])}; shared capitalised "
              f"multi-word names: {len(d['names'])} (of {d['n_names'][0]} in dev, {d['n_names'][1]} in test); "
              f"shared numbers with units: {len(d['values'])} (of {d['n_values'][0]} and {d['n_values'][1]}). "
              "The names and values are a heuristic: each is listed for a reader to judge.", ""]
        for kind in ("titles", "gutenberg", "names", "values"):
            for k, eps in d[kind].items():
                L.append(f"- {kind[:-1] if kind != 'gutenberg' else 'ebook'} `{k}`: dev {', '.join(eps['dev'])}; "
                         f"test {', '.join(eps['test'])}")
    if report["overlap"]:
        L += ["", "## Overlap check (check_heldout_overlap's rows, words and Jaccard)", ""]
        for name, o in report["overlap"].items():
            against = "the dev set and every existing set" if name == "test" else "every existing set"
            q = o["quantiles"]
            L += [f"**{name}** ({o['n_held']:,} lines against {against}, {o['n_design']:,} lines: "
                  + ", ".join(f"{k} {v:,}" for k, v in o["design_by_set"].items())
                  + f"): {o['n_exact']} exact, {o['n_near']} at Jaccard >= {o['near']}; nearest median "
                  f"{q.get(0.5, 0):.2f}, 0.9 quantile {q.get(0.9, 0):.2f}, 0.99 quantile {q.get(0.99, 0):.2f}. "
                  f"Waived, {WAIVED_WORDS} words or fewer (ruling 2, counted only): {o['n_waived']} "
                  f"({o['waived'].get('exact', 0)} exact, {o['waived'].get('near', 0)} near). Listed: "
                  + (", ".join(f"{k} {n}" for k, n in o["flagged_by_kind"].items()) or "none")
                  + " (book: a Gutenberg paragraph, reported only). "
                  f"Planted exact and near copies caught: {o['planted_caught']}.", ""]
            for r in o["flagged"]:
                tag = "[book] " if r["kind"] == "book" else ""
                to, text = (r["exact_id"], r["exact_text"]) if r["exact"] else (r["nearest_id"], r["nearest_text"])
                score = "EXACT" if r["exact"] else f"{r['jaccard']:.2f}"
                L.append(f"- {tag}{score} `{r['id']}` {_clip(r['text'], 120)!r} ~ {r['matched_set']} `{to}` "
                         f"{_clip(text, 120)!r}")
            L.append("")
    m = report["mutants"]
    L += ["## Mutants", "", f"- gold planted outside the evidence of {m['gold']['probe']}: caught {m['gold']['caught']}"]
    L += [f"- overlap ({k}): an existing line planted as an exact and a near copy: caught {v['caught']}"
          for k, v in m["overlap"].items()]
    if report.get("tokenizer"):
        L += ["", f"Tokenizer: {report['tokenizer']['name']}, `{report['tokenizer']['file']}` "
              f"(sha256 `{report['tokenizer']['sha256'][:12]}`)."]
    L += ["", f"Elapsed {report['elapsed_s']} s.", ""]
    return "\n".join(L)


def write(report: dict, out: Path = OUT) -> tuple[Path, Path, list[Path]]:
    """The JSON and markdown artefacts, and one fix list per episode file beside them (the JSON keeps each list's
    name and item count, not its text)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    js, md = out.with_suffix(".json"), out.with_suffix(".md")
    lists = report.get("fix_lists", {})
    fixes = []
    for fl in lists.values():
        fixes.append(out.parent / fl["name"])
        fixes[-1].write_text(fl["markdown"], encoding="utf-8")
    body = {**report, "fix_lists": {rel: {k: v for k, v in fl.items() if k != "markdown"} for rel, fl in lists.items()}}
    js.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    md.write_text(markdown(report), encoding="utf-8")
    return js, md, fixes


# ----- the tokenizer ------------------------------------------------------------------------------------------


def qwen_tokenizer(path: str | None = None) -> tuple[Callable[[str], int], dict]:
    """Qwen3-1.7B's tokenizer.json through the `tokenizers` package (no torch), single-threaded."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("the token counts need the `tokenizers` package: run under .venv/bin/python") from exc
    if path is None:
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        found = sorted((hub / "models--Qwen--Qwen3-1.7B" / "snapshots").glob("*/tokenizer.json"))
        if not found:
            raise SystemExit(f"no cached {QWEN} tokenizer.json under {hub}; pass --tokenizer")
        path = str(found[-1])
    tok = Tokenizer.from_file(path)
    info = {"name": QWEN, "file": path, "sha256": sha256_bytes(Path(path).read_bytes())}
    return (lambda text: len(tok.encode(text, add_special_tokens=False).ids)), info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--files", nargs="+", default=None, help=f"episode files (default: every {EPISODES_GLOB})")
    ap.add_argument("--out", default=str(OUT), help="artefact path without suffix (.json and .md are written, and "
                    "the fix lists beside them)")
    ap.add_argument("--tokenizer", default=None, help=f"a {QWEN} tokenizer.json (default: the Hugging Face cache)")
    args = ap.parse_args(argv)
    paths = [Path(p) for p in args.files] if args.files else episode_files()
    if not paths:
        raise SystemExit(f"no files match {EPISODES_GLOB}")
    count_tokens, tokenizer = qwen_tokenizer(args.tokenizer)
    print(f"reading {len(paths)} files; existing sets for the overlap check ...", flush=True)
    existing, read = existing_rows()
    print(f"  {len(existing):,} existing lines from {len(read)} file fields", flush=True)
    try:
        report = check(paths, gutenberg=Gutenberg(), count_tokens=count_tokens, existing=existing,
                       existing_read=read, tokenizer=tokenizer)
    except PinError as exc:
        raise SystemExit(str(exc)) from exc
    js, md, fixes = write(report, Path(args.out))
    print(f"{report['verdict']}: {report['n_failures']} failures "
          f"({', '.join(f'{k} {v}' for k, v in report['failures_by_rule'].items()) or 'none'}), "
          f"{report['n_warnings']} warnings; wrote {relative(js)}, {relative(md)} and the fix lists "
          + ", ".join(relative(p) for p in fixes), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
