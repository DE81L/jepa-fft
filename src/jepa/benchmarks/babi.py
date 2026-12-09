"""bAbI task 1, single supporting fact, on the streaming harness.

Why this benchmark first: a person moves between rooms and the same question is asked
again, which is our retention / plasticity / stale-answer triad in somebody else's
data, with a closed answer set of six rooms so exact match *is* the dataset's own
metric (``docs/research/11-memory-benchmarks.md``, section 1). bAbI's stated bar is
0.95 accuracy against a chance level of one in six.

Two protocols. ``reset="story"`` is the standard one: every story is its own context
and the learner starts empty. ``reset="never"`` streams every story through one
learner, so a person's room from an earlier story is a stale memory the next story
has to overwrite, which is the continual setting this project is about.

Pure Python: the standard library plus ``jepa.stream`` and ``jepa.harness``.
"""
from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.request
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Iterator

from ..harness import Checkpoint, Learner, Report, run, slow_only_support
from ..stream import N_SPECIAL, PAD, QRY, SEP, Evaluation, Event, Kind, Query

BABI_URL = "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"
BABI_SHA256 = "84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c"
# The URL the paper gives. Dead (404) as of 2026-09; kept so the provenance is on record.
ORIGINAL_URL = "http://www.thespermwhale.com/jaseweston/babi/tasks_1-20_v1-2.tar.gz"
DATA_DIR = Path("data/babi")
DOWNLOAD_TIMEOUT_S = 60  # a stalled mirror must fail an unattended run, not hang it
LOC = "location"  # the single attribute of task 1
QA1_FILES = (
    "tasks_1-20_v1-2/en/qa1_single-supporting-fact_train.txt",
    "tasks_1-20_v1-2/en/qa1_single-supporting-fact_test.txt",
    "tasks_1-20_v1-2/en-10k/qa1_single-supporting-fact_train.txt",
    "tasks_1-20_v1-2/en-10k/qa1_single-supporting-fact_test.txt",
)
_SIZE_DIRS = {"1k": "en", "10k": "en-10k"}
_SPLITS = ("train", "test")
_QUESTION_PREFIX = "Where is "


# ----- data on disk ---------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(root: Path = DATA_DIR, url: str = BABI_URL, sha256: str = BABI_SHA256) -> Path:
    """Download the bAbI tarball (11.7 MB) and extract the four qa1 files under ``root``.

    Idempotent: returns at once when the four files exist, and reuses a tarball that
    is already on disk rather than downloading again. Only members whose path is
    exactly one of ``QA1_FILES`` (a leading ``./``, which some tar tools emit, is
    tolerated) are written, and they are written by hand rather than through
    ``TarFile.extract``, so nothing in the archive can choose its own destination.
    An archive that holds none of the four is rejected and deleted, so a wrong
    ``url``/``sha256`` pair fails here instead of sending the caller round the
    fetch/load loop. The download times out after ``DOWNLOAD_TIMEOUT_S`` of silence
    and a failed download leaves no partial file behind. ``url`` may be
    ``file://...``; that is how the test runs offline.
    """
    root = Path(root)
    if all((root / name).is_file() for name in QA1_FILES):
        return root
    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / "babi.tar.gz"
    if not tar_path.is_file():
        part = tar_path.with_name(tar_path.name + ".part")
        try:
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            part.replace(tar_path)
        finally:
            part.unlink(missing_ok=True)
    digest = _sha256(tar_path)
    if digest != sha256:
        tar_path.unlink()
        raise ValueError(f"sha256 mismatch for {tar_path}: expected {sha256}, got {digest}; the file was deleted")
    wanted = frozenset(QA1_FILES)
    written = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            name = member.name[2:] if member.name.startswith("./") else member.name
            if name not in wanted or not member.isfile():
                continue
            src = tar.extractfile(member)
            if src is None:  # pragma: no cover - isfile() already rules this out
                continue
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            written += 1
    if written == 0:
        seen = [m.name for m in members[:10]]
        tar_path.unlink()
        raise ValueError(f"{tar_path} holds none of the qa1 files {QA1_FILES}; members seen: {seen}; the file was deleted")
    return root


@dataclass(frozen=True)
class Line:
    """One raw line: ``answer`` and ``support`` are set on question lines only."""

    index: int
    text: str
    answer: str | None = None
    support: tuple[int, ...] = ()

    @property
    def is_question(self) -> bool:
        return self.answer is not None


Story = list[Line]


def parse(lines: Iterable[str]) -> list[Story]:
    """Split raw bAbI lines into stories.

    A line whose index is 1 starts a new story. A question line is
    ``text TAB answer TAB supporting-line-ids``; the text keeps the trailing space the
    files have before the tab until it is stripped here. Blank lines are ignored.
    """
    stories: list[Story] = []
    for raw in lines:
        raw = raw.rstrip("\r\n")
        if not raw.strip():
            continue
        head, _, rest = raw.partition(" ")
        index = int(head)
        if index == 1:
            stories.append([])
        if not stories:
            raise ValueError(f"line {raw!r} appears before the first story (no line numbered 1)")
        if "\t" in rest:
            parts = rest.split("\t")
            text, answer = parts[0].strip(), parts[1].strip()
            support = tuple(int(s) for s in parts[2].split()) if len(parts) > 2 else ()
            stories[-1].append(Line(index, text, answer, support))
        else:
            stories[-1].append(Line(index, rest.strip()))
    return stories


def load(split: str = "test", size: str = "1k", root: Path = DATA_DIR) -> list[Story]:
    """Parsed stories of one file. ``size`` "1k" is the ``en`` set (200 stories per
    split), "10k" the ``en-10k`` set (2000 training stories)."""
    if size not in _SIZE_DIRS:
        raise ValueError(f"size must be one of {sorted(_SIZE_DIRS)}, got {size!r}")
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
    path = Path(root) / "tasks_1-20_v1-2" / _SIZE_DIRS[size] / f"qa1_single-supporting-fact_{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run jepa.benchmarks.babi.fetch(root={str(root)!r}) to download bAbI from {BABI_URL}")
    with path.open(encoding="utf-8") as f:
        return parse(f)


# ----- vocabulary and sentence parsing ----------------------------------------------------


def _statement_room(text: str) -> str:
    """Last word of a statement without its final period: the room."""
    last = text.split()[-1]
    return last[:-1] if last.endswith(".") else last


class BabiVocab:
    """Token layout compatible with ``jepa.stream.Vocab``: specials, persons, the one
    attribute, rooms, and no noise unless ``from_words`` asks for one id of it.
    ``baselines.DictLearner`` and the harness's ``parse_fact`` path therefore work
    unchanged on bAbI.

    Persons are the first words of the statements. Rooms are the answers plus the
    object of every statement: on the real data these agree (six rooms), but a small
    excerpt can mention a room that no question in it asks about.
    """

    def __init__(self, stories: Iterable[Story]) -> None:
        persons: set[str] = set()
        rooms: set[str] = set()
        for story in stories:
            for line in story:
                if line.is_question:
                    rooms.add(line.answer)
                elif line.text.split():
                    persons.add(line.text.split()[0])
                    rooms.add(_statement_room(line.text))
        self._build(persons, rooms, noise=False)

    @classmethod
    def from_words(cls, persons: Iterable[str], rooms: Iterable[str], noise: bool = False) -> BabiVocab:
        """The same layout from word lists, for data with no story lines to scan
        (BABILong takes its persons from the questions and its rooms from the targets
        and the facts). With ``noise=True`` one noise id follows the rooms, so a prose
        sentence can be a noise event with the synthetic stream's token shape:
        ``parse_fact`` rejects the triple and ``render`` shows ``<prose>``."""
        vocab = cls.__new__(cls)
        vocab._build(set(persons), set(rooms), noise=noise)
        return vocab

    def _build(self, persons: set[str], rooms: set[str], noise: bool) -> None:
        self._persons = tuple(sorted(persons))
        self._rooms = tuple(sorted(rooms))
        start = N_SPECIAL
        self.entity_ids = tuple(range(start, start + len(self._persons)))
        start += len(self._persons)
        self.attr_ids = (start,)
        start += 1
        self.value_ids = tuple(range(start, start + len(self._rooms)))
        start += len(self._rooms)
        self.noise_ids: tuple[int, ...] = (start,) if noise else ()
        start += len(self.noise_ids)
        self.size = start
        self.loc = self.attr_ids[0]
        self._entities = frozenset(self.entity_ids)
        self._values = frozenset(self.value_ids)
        self._noise = frozenset(self.noise_ids)
        self._person_id = dict(zip(self._persons, self.entity_ids))
        self._room_id = dict(zip(self._rooms, self.value_ids))
        self._person_word = dict(zip(self.entity_ids, self._persons))
        self._room_word = dict(zip(self.value_ids, self._rooms))

    @property
    def persons(self) -> tuple[str, ...]:
        return self._persons

    @property
    def rooms(self) -> tuple[str, ...]:
        return self._rooms

    def is_entity(self, tok: int) -> bool:
        return tok in self._entities

    def is_attr(self, tok: int) -> bool:
        return tok == self.loc

    def is_value(self, tok: int) -> bool:
        return tok in self._values

    def is_noise(self, tok: int) -> bool:
        return tok in self._noise

    def parse_fact(self, tokens: tuple[int, ...]) -> tuple[int, int, int] | None:
        """Return (entity, attr, value) if ``tokens`` is a well-formed fact, else None."""
        if len(tokens) != 3:
            return None
        e, a, v = tokens
        if self.is_entity(e) and self.is_attr(a) and self.is_value(v):
            return (e, a, v)
        return None

    def render(self, tok: int) -> str:
        if tok == PAD:
            return "<pad>"
        if tok == SEP:
            return "<sep>"
        if tok == QRY:
            return "?"
        if self.is_entity(tok):
            return self._person_word[tok]
        if self.is_attr(tok):
            return LOC
        if self.is_value(tok):
            return self._room_word[tok]
        if self.is_noise(tok):
            return "<prose>"
        return f"<{tok}>"

    def render_seq(self, tokens: tuple[int, ...]) -> str:
        return " ".join(self.render(t) for t in tokens)

    def person_id(self, name: str) -> int:
        return self._person_id[name]

    def person_name(self, entity_id: int) -> str:
        return self._person_word[entity_id]

    def room_id(self, name: str) -> int:
        return self._room_id[name]

    def room_name(self, value_id: int) -> str:
        return self._room_word[value_id]


def statement_fact(text: str, vocab: BabiVocab) -> tuple[int, int, int]:
    """(person, LOC, room) ids for "<Person> <verb phrase> the <room>.": the person is
    the first word and the room the last word minus its period."""
    words = text.split()
    if len(words) < 2:
        raise ValueError(f"not a bAbI statement: {text!r}")
    person, room = words[0], _statement_room(text)
    if person not in vocab._person_id:
        raise ValueError(f"unknown person {person!r} in statement {text!r}")
    if room not in vocab._room_id:
        raise ValueError(f"unknown room {room!r} in statement {text!r}")
    return vocab.person_id(person), vocab.loc, vocab.room_id(room)


def question_person(text: str, vocab: BabiVocab) -> int:
    """Person id for "Where is X?"; the files leave a space before the tab, so strip."""
    t = text.strip()
    if not t.startswith(_QUESTION_PREFIX) or not t.endswith("?"):
        raise ValueError(f"not a qa1 question: {text!r}")
    name = t[len(_QUESTION_PREFIX) : -1].strip()
    if name not in vocab._person_id:
        raise ValueError(f"unknown person {name!r} in question {text!r}")
    return vocab.person_id(name)


# ----- the stream ---------------------------------------------------------------------------


@dataclass
class BabiConfig:
    eval_every: int = 1  # every question is its own checkpoint; the harness reads this


class BabiStream:
    """Stories as harness items: one step per line, a statement is an ``Event`` and a
    question an ``Evaluation`` holding one ``Query`` with the answer as a string.

    Kinds and buckets come from tracking each person's room while streaming, and the
    dataset's own answer column is checked against that tracking on every question,
    so a parse that disagrees with bAbI's labels fails loudly instead of scoring.
    With ``continuous=False`` the tracking restarts at every story (each story is its
    own context, the standard protocol); with ``continuous=True`` it never restarts,
    so a person's first mention in a later story is an update of a stale memory.
    Iterating twice replays the identical sequence.
    """

    def __init__(self, stories: list[Story], vocab: BabiVocab, continuous: bool = False) -> None:
        self.stories = stories
        self.vocab = vocab
        self.continuous = continuous
        self.cfg = BabiConfig()
        self.wave_steps: list[int] = []

    def __iter__(self) -> Iterator[Event | Evaluation]:
        vocab, loc = self.vocab, self.vocab.loc
        current: dict[int, int] = {}  # person -> room
        previous: dict[int, int] = {}  # person -> room before the most recent change
        step = 0
        for s, story in enumerate(self.stories):
            if not self.continuous:
                current, previous = {}, {}
            for line in story:
                if not line.is_question:
                    person, _, room = statement_fact(line.text, vocab)
                    known = current.get(person)
                    if known is None:
                        kind: Kind = "new"
                    elif known != room:
                        kind = "update"
                        previous[person] = known
                    else:
                        kind = "repeat"
                    current[person] = room
                    yield Event(step, kind, (person, loc, room), person, loc, room, text=line.text)
                else:
                    person = question_person(line.text, vocab)
                    if person not in current:
                        raise ValueError(f"story {s} line {line.index}: {line.text!r} asked before any statement about that person")
                    tracked = vocab.room_name(current[person])
                    if tracked != line.answer:
                        raise ValueError(f"story {s} line {line.index}: the answer column says {line.answer!r} but the story says {tracked!r}")
                    changed = person in previous
                    query = Query(
                        step,
                        person,
                        loc,
                        line.answer,
                        "changed_recent" if changed else "fresh",
                        vocab.room_name(previous[person]) if changed else None,
                        text=line.text,
                        aliases=(),
                    )
                    yield Evaluation(step, (query,))
                step += 1


class ValueNames:
    """Wrap a learner that answers in room ids so it answers in room names, which is
    what a real dataset's string queries are scored against.

    ``sleep`` and ``drain_consolidated`` exist on the wrapper only when the wrapped
    learner has them, because ``harness.run`` looks them up with ``getattr``.
    """

    def __init__(self, learner, vocab: BabiVocab) -> None:
        self.learner = learner
        self.vocab = vocab
        for name in ("sleep", "drain_consolidated"):
            hook = getattr(learner, name, None)
            if hook is not None:
                setattr(self, name, hook)
        # This wrapper answers for the slow store alone exactly when the thing it wraps
        # does. ``harness.slow_only_support`` reads this attribute first and would
        # otherwise inspect *this* class's ``answer``, so before this line every learner
        # behind this wrapper reported ``retention_slow_only = None`` on bAbI and
        # bAbILong -- register **C3** unanswered on the benchmarks where a fast buffer
        # masking an empty slow store matters most.
        self.answers_slow_only, inner_reason = slow_only_support(learner)
        # And the wrapped learner's own reason travels with the no, so the None in the
        # report names the store that has no split rather than naming this wrapper.
        self.slow_only_reason = None if self.answers_slow_only else f"{type(self).__name__} wraps {inner_reason}"
        pair = getattr(learner, "answer_with_slow", None)
        if pair is not None:
            # One key rendering for both answers, translated the same way. Bound here
            # rather than declared as a method because ``harness.run`` asks with
            # ``getattr``: a wrapper around a learner with no pair must not claim one.
            self.answer_with_slow = lambda query: tuple(self._named(v) for v in pair(query))

    def _named(self, out) -> str | None:
        """The room name for a value id. An id that is not a room is not an answer;
        scoring None keeps a slow store that returns an arbitrary argmax from crashing
        the run."""
        if out is None or isinstance(out, str):
            return out
        return self.vocab.room_name(out) if self.vocab.is_value(out) else None

    def observe(self, event: Event) -> bool:
        return self.learner.observe(event)

    def answer(self, query: Query, slow_only: bool = False) -> str | None:
        if slow_only:
            return self._named(self.learner.answer(query, slow_only=True))
        return self._named(self.learner.answer(query))


# ----- evaluation ----------------------------------------------------------------------------


@dataclass
class BabiResult:
    """``accuracy`` pools correct/total over all buckets and checkpoints: bAbI's own
    metric. The rest are the harness's metrics on the same run."""

    report: Report
    accuracy: float
    n_questions: int
    n_stories: int
    fresh_acc: float | None
    changed_acc: float | None
    stale_answer_rate: float | None
    gate_precision: float | None
    gate_recall: float | None
    n_changed: int
    # Noise events (prose sentences on BABILong; bAbI has none, so the rate is None
    # there): the distractor-rejection numbers the length sweep is about.
    noise_accept_rate: float | None = None
    n_noise: int = 0
    # What `gate_precision` measured until 2026-09-16: the informative share of the events
    # that *changed memory*. An ungated reference learner -- the parser oracle here -- has
    # this and has no gate precision at all, which is why both are carried rather than one
    # standing in for the other. Failure register **G9**.
    learn_precision: float | None = None
    learn_recall: float | None = None
    noise_write_rate: float | None = None

    def summary(self) -> dict[str, float | int | None]:
        return {
            "accuracy": self.accuracy,
            "n_questions": self.n_questions,
            "n_stories": self.n_stories,
            "fresh_acc": self.fresh_acc,
            "changed_acc": self.changed_acc,
            "stale_answer_rate": self.stale_answer_rate,
            "gate_precision": self.gate_precision,
            "gate_recall": self.gate_recall,
            "n_changed": self.n_changed,
            "noise_accept_rate": self.noise_accept_rate,
            "n_noise": self.n_noise,
            "learn_precision": self.learn_precision,
            "learn_recall": self.learn_recall,
            "noise_write_rate": self.noise_write_rate,
        }


def evaluate(
    stories: list[Story],
    vocab: BabiVocab,
    make_learner: Callable[[], Learner],
    reset: str = "story",
    sleep_every: int | None = None,
) -> BabiResult:
    """Score a learner on ``stories``.

    ``reset="story"``: a fresh learner from ``make_learner()`` per story, each run
    through the harness on its own; the checkpoints are merged with the step counter
    carried across stories. ``reset="never"``: one learner, one run over every story
    with the room tracking never reset.
    """
    if reset == "story":
        checkpoints: list[Checkpoint] = []
        gate: Counter = Counter()
        offset = 0
        reason: str | None = None
        for story in stories:
            part = run(BabiStream([story], vocab), make_learner(), sleep_every)
            # ``replace`` rather than a positional rebuild: a checkpoint carries the
            # slow-only and oracle counters too, and listing four of them by hand meant
            # that every field added to ``Checkpoint`` was silently dropped here and
            # surfaced as a metric that was None for no stated reason.
            checkpoints.extend(replace(cp, step=offset + cp.step) for cp in part.checkpoints)
            gate.update(part.gate)
            offset += len(story)
            reason = part.slow_only_reason
        report = Report(checkpoints, [], 1, gate, slow_only_reason=reason)
    elif reset == "never":
        part = run(BabiStream(list(stories), vocab, continuous=True), make_learner(), sleep_every)
        report = Report(part.checkpoints, [], 1, part.gate, slow_only_reason=part.slow_only_reason)
    else:
        raise ValueError(f"reset must be 'story' or 'never', got {reset!r}")
    correct = sum(sum(cp.correct.values()) for cp in report.checkpoints)
    total = sum(sum(cp.total.values()) for cp in report.checkpoints)
    return BabiResult(
        report=report,
        accuracy=correct / total if total else 0.0,
        n_questions=total,
        n_stories=len(stories),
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


# ----- training-time world for the adapter --------------------------------------------------


class BabiWorld:
    """The ``EnglishWorld`` interface that ``adapter.sample_batch`` and
    ``adapter.train_adapter`` consume, over bAbI's own five verbs and one question, so
    a statement rendered here is byte-identical to the dataset's sentence for the
    same person, verb and room."""

    STATEMENTS = (
        "{ent} went to the {val}.",
        "{ent} journeyed to the {val}.",
        "{ent} travelled to the {val}.",
        "{ent} moved to the {val}.",
        "{ent} went back to the {val}.",
    )
    QUESTIONS = ("Where is {ent}?",)

    def __init__(self, vocab: BabiVocab) -> None:
        self.vocab = vocab

    def n_statement_templates(self, a: int) -> int:
        return len(self.STATEMENTS)

    def n_question_templates(self, a: int) -> int:
        return len(self.QUESTIONS)

    def value_word(self, a: int, v: int) -> str:
        return self.vocab.room_name(v)

    def fact_text(self, e: int, a: int, v: int, template: int) -> str:
        tpl = self.STATEMENTS[template % len(self.STATEMENTS)]
        return tpl.format(ent=self.vocab.person_name(e), val=self.vocab.room_name(v))

    def key_text(self, e: int, a: int, template: int) -> str:
        tpl = self.QUESTIONS[template % len(self.QUESTIONS)]
        return tpl.format(ent=self.vocab.person_name(e))


__all__ = [
    "BABI_SHA256",
    "BABI_URL",
    "BabiConfig",
    "BabiResult",
    "BabiStream",
    "BabiVocab",
    "BabiWorld",
    "DATA_DIR",
    "LOC",
    "Line",
    "ORIGINAL_URL",
    "QA1_FILES",
    "Story",
    "ValueNames",
    "evaluate",
    "fetch",
    "load",
    "parse",
    "question_person",
    "statement_fact",
]
