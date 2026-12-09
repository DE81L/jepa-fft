"""BABILong qa1: bAbI's single-supporting-fact task with the facts buried in prose.

Why this after bAbI: BABILong (RMT-team, Apache-2.0) keeps bAbI's facts and questions
and interleaves the facts with unrelated PG-19 prose at context lengths from 0k (no
prose at all) to 10M tokens. For a memory with a gate, the prose is the distractor
stream the synthetic benchmark models as noise events, so the same learner is scored
on the same six-room questions with a rising share of sentences it must decline to
learn (``docs/research/11-memory-benchmarks.md``, section 1). BABILong reports that
RAG systems get about 60% on these single-fact questions regardless of length.

The adapter reuses bAbI's vocabulary layout (``BabiVocab.from_words`` with one noise
id; the persons come from the questions and the rooms from the targets and the facts,
never from the shape of the prose, see ``discover_words``), its result record and its
two protocols. What is new is the segmentation: a row's
input is one string, so the fact sentences are found with a regex over the whole text
and the prose between them is cut into sentences, each of which becomes a noise event
whose ``text`` is that sentence. Kinds and buckets come from tracking each person's
room while streaming, checked against the row's target, so a segmentation that misses
a fact fails loudly instead of scoring.

Pure Python: the standard library plus ``jepa.stream``, ``jepa.harness`` and
``jepa.benchmarks.babi``.
"""
from __future__ import annotations

import json
import re
import shutil
import urllib.request
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Iterator

from ..harness import Checkpoint, Learner, Report, run
from ..stream import Evaluation, Event, Kind, Query
from .babi import BabiConfig, BabiResult, BabiVocab, question_person

BABILONG_URL = "https://huggingface.co/datasets/RMT-team/babilong/resolve/main/data/qa1/{length}.json"
LENGTHS = ("0k", "1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k", "512k", "1M", "10M")
DATA_DIR = Path("data/babilong")
DOWNLOAD_TIMEOUT_S = 60  # a stalled host must fail an unattended run, not hang it
VERBS = ("went to", "journeyed to", "travelled to", "moved to", "went back to")
RAG_SINGLE_FACT = 0.60  # BABILong's reported RAG accuracy on single-fact questions, any length

_VERB_ALT = "|".join(re.escape(v) for v in VERBS)


def _fact_regex(person_alt: str, room_alt: str) -> re.Pattern[str]:
    """The shape "<subject> <verb phrase> the <object>." with the subject and object
    alternations given: the one regex behind the fact pattern, the room scan and the
    prose check. Groups: 1 subject, 2 verb phrase, 3 object."""
    return re.compile(r"\b(" + person_alt + r") (" + _VERB_ALT + r") the (" + room_alt + r")\.")


# The fact shape with the words unknown. Never a source of persons: PG-19 prose has this
# shape too ("she went to the hospital." is in the 1k file; a capitalised "She" at a
# sentence start is only a matter of volume), and a pronoun taken for a person would turn
# every later sentence of that shape into a fact event. It only reports the prose that
# looks most like a fact, see ``fact_shaped_prose``.
_FACT_SHAPE = _fact_regex("[A-Za-z]+", "[a-z]+")
_QUESTION = re.compile(r"Where is (.+)\?")  # the shape ``babi.question_person`` parses
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# ----- data on disk ---------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """One BABILong row: the story with its prose, the question (the files keep the
    trailing space bAbI has before its tab) and the room."""

    input: str
    question: str
    target: str


def _path(length: str, root: Path) -> Path:
    if length not in LENGTHS:
        raise ValueError(f"length must be one of {LENGTHS}, got {length!r}")
    return Path(root) / "qa1" / f"{length}.json"


def read(path: Path) -> list[Row]:
    """Rows of one BABILong json file. ValueError when the file is not a json list of
    records with string ``input``, ``question`` and ``target``."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid json: {exc}") from None
    if not isinstance(data, list):
        raise ValueError(f"{path} should hold a json list of rows, got {type(data).__name__}")
    rows: list[Row] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ("input", "question", "target")):
            raise ValueError(f"{path} row {i} is not a record with string input/question/target: {str(item)[:80]!r}")
        rows.append(Row(item["input"], item["question"], item["target"]))
    return rows


def fetch(length: str, root: Path = DATA_DIR, url: str | None = None) -> Path:
    """Download ``qa1/{length}.json`` under ``root`` if it is missing; return its path.

    Idempotent: an existing file is returned at once, so a second call never touches
    the network. ``url`` defaults to ``BABILONG_URL`` for ``length`` and may be
    ``file://...``, which is how the test runs offline. The download times out after
    ``DOWNLOAD_TIMEOUT_S`` of silence, goes to a ``.part`` file first and leaves no
    partial file behind on failure. A download that is not a non-empty json list of
    {input, question, target} string records is deleted and rejected, so a wrong url
    fails here rather than sending the caller round the fetch/load loop.
    """
    path = _path(length, root)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url or BABILONG_URL.format(length=length), timeout=DOWNLOAD_TIMEOUT_S) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    try:
        if not read(path):
            raise ValueError(f"{path} holds no rows")
    except ValueError as exc:
        path.unlink()
        raise ValueError(f"{exc}; the file was deleted") from None
    return path


def load(length: str, root: Path = DATA_DIR) -> list[Row]:
    """Rows of one context length, as fetched under ``root``."""
    path = _path(length, root)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: run jepa.benchmarks.babilong.fetch({length!r}, root={str(root)!r}) to download it from {BABILONG_URL.format(length=length)}"
        )
    return read(path)


# ----- words, the fact regex and segmentation ------------------------------------------------


def question_subject(question: str) -> str:
    """The name a qa1 question asks about ("Where is Mary? " -> "Mary"), parsed the way
    ``babi.question_person`` does but without a vocabulary, since this is where the
    vocabulary's persons come from. ValueError for any other shape."""
    m = _QUESTION.fullmatch(question.strip())
    if m is None or not m.group(1).strip():
        raise ValueError(f"not a qa1 question: {question!r}")
    return m.group(1).strip()


def discover_words(rows: Iterable[Row]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(persons, rooms) from the labelled fields, both sorted: the persons are the
    subjects of the questions, the rooms are the targets plus the room of every fact
    whose subject is one of those persons.

    Why the labels and not a scan of the inputs for the fact shape: PG-19 prose has
    sentences of that shape ("she went to the hospital." is in the 1k file, and at the
    longer lengths a sentence-initial "She" is a matter of volume). A pronoun taken for
    a person would make every later sentence of that shape a fact event, so the noise
    counts this benchmark exists for would be scored against a wrong ground truth, and
    the shared vocabulary would train the adapter on "Where is She?". The questions
    close the set of persons. bAbI qa1 asks about all four of its persons within a few
    dozen rows, so discover over whole files rather than a small excerpt: a person the
    rows never ask about would have their facts scored as prose (``fact_shaped_prose``
    lists them). A room can still arrive through "Mary went to the church." in prose,
    which needs the name and the shape together; when that is the last thing said about
    a person who is then asked, the stream's label check fails loudly.
    """
    rows = list(rows)
    persons = {question_subject(row.question) for row in rows}
    rooms = {row.target for row in rows}
    if persons:
        pattern = _fact_regex("|".join(re.escape(w) for w in sorted(persons)), "[a-z]+")
        for row in rows:
            rooms.update(m.group(3) for m in pattern.finditer(row.input))
    return tuple(sorted(persons)), tuple(sorted(rooms))


def fact_shaped_prose(rows: Iterable[Row], persons: Iterable[str]) -> list[str]:
    """The fact-shaped spans ("<word> <verb phrase> the <word>.") whose subject is not
    one of ``persons``, in order of appearance: the prose a gate that reads text can
    least tell from a fact. They are scored as prose, which is right for a distractor,
    so this is a report, not an error. A bAbI name in the list means the rows never ask
    about that person: discover the words over more rows. The subject is matched in any
    case because the data writes these sentences in lower case."""
    known = set(persons)
    return [m.group(0) for row in rows for m in _FACT_SHAPE.finditer(row.input) if m.group(1) not in known]


def fact_pattern(persons: Iterable[str], rooms: Iterable[str]) -> re.Pattern[str]:
    """Regex for "<Person> <verb phrase> the <room>." over exactly these words, so a
    prose sentence that merely mentions a name, moves somebody to a place that is not
    a room, or moves a pronoun anywhere, is not a fact. Groups: 1 person, 2 verb
    phrase, 3 room."""
    persons, rooms = tuple(persons), tuple(rooms)
    if not persons or not rooms:
        raise ValueError("fact_pattern needs at least one person and one room")
    return _fact_regex("|".join(re.escape(w) for w in persons), "|".join(re.escape(w) for w in rooms))


def _prose_sentences(chunk: str) -> list[str]:
    """Prose between two facts as sentences: whitespace (PG-19 keeps its line breaks)
    collapsed to single spaces, split after . ! or ?, empties dropped."""
    collapsed = " ".join(chunk.split())
    return [s for s in _SENTENCE_END.split(collapsed) if s]


def _split(text: str, pattern: re.Pattern[str]) -> Iterator[tuple[str, re.Match[str] | None]]:
    """(sentence, match) in order; the match is None for prose."""
    pos = 0
    for m in pattern.finditer(text):
        for s in _prose_sentences(text[pos : m.start()]):
            yield s, None
        yield m.group(0), m
        pos = m.end()
    for s in _prose_sentences(text[pos:]):
        yield s, None


def segment(text: str, pattern: re.Pattern[str]) -> list[tuple[str, bool]]:
    """The input as (sentence, is_fact) in order. Facts are the exact matches of
    ``pattern`` over the whole text, so a fact glued to prose without a space is still
    found; the text between matches is prose, cut into sentences."""
    return [(s, m is not None) for s, m in _split(text, pattern)]


# ----- the stream ------------------------------------------------------------------------------


class BabilongStream:
    """Rows as harness items, one step per sentence. A fact is an ``Event`` with the
    (person, location, room) tokens and a kind from the room tracking, exactly as in
    ``BabiStream``. A prose sentence is a noise ``Event`` whose three tokens are the
    vocabulary's noise id and whose ``text`` is the sentence, so a learner that reads
    text sees the distractor and a learner that parses tokens rejects it. After a row's
    sentences comes one ``Evaluation`` with the row's question, and the target is
    checked against the tracking. ``continuous=False`` restarts the tracking per row
    (each row its own context, BABILong's setting); ``continuous=True`` never does.
    Iterating twice replays the identical sequence.
    """

    def __init__(self, rows: list[Row], vocab: BabiVocab, continuous: bool = False) -> None:
        if not vocab.noise_ids:
            raise ValueError("BabilongStream needs a vocabulary with a noise id: BabiVocab.from_words(persons, rooms, noise=True)")
        self.rows = rows
        self.vocab = vocab
        self.continuous = continuous
        self.cfg = BabiConfig()
        self.wave_steps: list[int] = []
        self.pattern = fact_pattern(vocab.persons, vocab.rooms)

    def __iter__(self) -> Iterator[Event | Evaluation]:
        vocab, loc, noise = self.vocab, self.vocab.loc, self.vocab.noise_ids[0]
        current: dict[int, int] = {}  # person -> room
        previous: dict[int, int] = {}  # person -> room before the most recent change
        step = 0
        for r, row in enumerate(self.rows):
            if not self.continuous:
                current, previous = {}, {}
            for sentence, match in _split(row.input, self.pattern):
                if match is None:
                    yield Event(step, "noise", (noise, noise, noise), text=sentence)
                else:
                    person, room = vocab.person_id(match.group(1)), vocab.room_id(match.group(3))
                    known = current.get(person)
                    if known is None:
                        kind: Kind = "new"
                    elif known != room:
                        kind = "update"
                        previous[person] = known
                    else:
                        kind = "repeat"
                    current[person] = room
                    yield Event(step, kind, (person, loc, room), person, loc, room, text=sentence)
                step += 1
            question = row.question.strip()
            person = question_person(question, vocab)
            if person not in current:
                raise ValueError(f"row {r}: {question!r} asked before any fact about that person")
            tracked = vocab.room_name(current[person])
            if tracked != row.target:
                raise ValueError(f"row {r}: the target says {row.target!r} but the facts say {tracked!r}")
            changed = person in previous
            query = Query(
                step,
                person,
                loc,
                row.target,
                "changed_recent" if changed else "fresh",
                vocab.room_name(previous[person]) if changed else None,
                text=question,
                aliases=(),
            )
            yield Evaluation(step, (query,))
            step += 1


# ----- evaluation ------------------------------------------------------------------------------


def _result(report: Report, n_stories: int) -> BabiResult:
    correct = sum(sum(cp.correct.values()) for cp in report.checkpoints)
    total = sum(sum(cp.total.values()) for cp in report.checkpoints)
    return BabiResult(
        report=report,
        accuracy=correct / total if total else 0.0,
        n_questions=total,
        n_stories=n_stories,
        fresh_acc=report.pooled("fresh"),
        changed_acc=report.pooled("changed_recent"),
        stale_answer_rate=report.stale_answer_rate(),
        gate_precision=report.gate_precision(),
        gate_recall=report.gate_recall(),
        n_changed=sum(cp.total["changed_recent"] for cp in report.checkpoints),
        noise_accept_rate=report.noise_accept_rate(),
        n_noise=report.gate["noise_total"],
        learn_precision=report.learn_precision(),
        learn_recall=report.learn_recall(),
        noise_write_rate=report.noise_write_rate(),
    )


def evaluate(
    rows: list[Row],
    vocab: BabiVocab,
    make_learner: Callable[[], Learner],
    reset: str = "story",
    sleep_every: int | None = None,
) -> BabiResult:
    """Score a learner on ``rows``; ``n_stories`` in the result is the number of rows.

    ``reset="story"``: a fresh learner from ``make_learner()`` per row, each run through
    the harness on its own; the checkpoints are merged with the step counter carried
    across rows. ``reset="never"``: one learner, one run over every row with the room
    tracking never reset. The noise metrics (``noise_accept_rate``, ``n_noise``) are
    the point of this benchmark: the prose sentences a learner chose to learn from.
    """
    if reset == "story":
        checkpoints: list[Checkpoint] = []
        gate: Counter = Counter()
        offset = 0
        reason: str | None = None
        for row in rows:
            part = run(BabilongStream([row], vocab), make_learner(), sleep_every)
            # ``replace`` rather than a positional rebuild, so a counter added to
            # ``Checkpoint`` is carried across rows instead of quietly lost here (the
            # slow-only and oracle counters were the first four to be at risk of it).
            checkpoints.extend(replace(cp, step=offset + cp.step) for cp in part.checkpoints)
            gate.update(part.gate)
            offset += part.checkpoints[-1].step + 1  # a row ends with its one evaluation
            reason = part.slow_only_reason
        report = Report(checkpoints, [], 1, gate, slow_only_reason=reason)
    elif reset == "never":
        part = run(BabilongStream(list(rows), vocab, continuous=True), make_learner(), sleep_every)
        report = Report(part.checkpoints, [], 1, part.gate, slow_only_reason=part.slow_only_reason)
    else:
        raise ValueError(f"reset must be 'story' or 'never', got {reset!r}")
    return _result(report, len(rows))


__all__ = [
    "BABILONG_URL",
    "BabilongStream",
    "DATA_DIR",
    "DOWNLOAD_TIMEOUT_S",
    "LENGTHS",
    "RAG_SINGLE_FACT",
    "Row",
    "VERBS",
    "discover_words",
    "evaluate",
    "fact_pattern",
    "fact_shaped_prose",
    "fetch",
    "load",
    "question_subject",
    "read",
    "segment",
]
