"""LongMemEval: the retrieval track, and the first real-dialogue distractor stream.

Why this benchmark (``docs/research/11-memory-benchmarks.md``, section 2): it is the only
one adopted here that scores a *memory layer* on its own terms -- no generator, no judge,
no API spend -- because every turn of every haystack session carries ``has_answer``, so
the retrieval ground truth is in the file. 500 questions, MIT, three haystack sizes.

This adapter has two halves, and the second is worth more than the first.

1. **The retrieval track.** ``retrieval_metrics`` computes what the paper reports,
   ``recall_any@k``, ``recall_all@k`` and ``ndcg_any@k``, at two granularities: the turn
   (relevant = the turn's own ``has_answer`` flag) and the session (relevant = the
   session id is in ``answer_session_ids``). ``RecencyRetriever`` and
   ``LexicalRetriever`` (BM25) are the free and the honest non-neural baselines that any
   learned retriever has to beat; ``CallableRetriever`` and ``CallableScorer`` wrap a
   function, so an encoder-based retriever can be passed in from a script without this
   module ever importing torch, and ``HybridRetriever`` sums a rescaled BM25 score and a
   rescaled dense one because rank fusion is the standard thing to try when a lexical and a
   dense retriever win at opposite ends of the ranking, which here they do.

   ``LongMemEvalWorld`` is the training view the retrieval track was missing: a question
   and one of its evidence turns as a positive pair for the two-slot adapter's topic slot,
   which is the ``babi.BabiWorld`` recipe on this benchmark's own labels. Read its
   docstring before using it -- ``has_answer`` trains a retriever, never a gate -- and
   split the question ids with ``training_split`` first, because the oracle and ``_s``
   splits hold the same 500 questions.

2. **The stream** (``as_stream``). Every turn becomes an ``Event`` carrying its text:
   ``kind="new"`` when the file flags it ``has_answer``, ``kind="noise"`` otherwise, and
   every question becomes an ``Evaluation``. That makes this **the first real-dialogue
   distractor stream for the M3 gate**: until now the only thing a gate had to decline
   was synthetic noise (``stream.hard_noise_frac``) or PG-19 prose spliced between bAbI
   facts (``benchmarks.babilong``). Here the distractors are ordinary human chat turns
   from the same conversation as the evidence, written by the same people about the same
   topics.

   **What the label is, exactly.** ``has_answer`` marks the turns that answer *this
   question*. It is not a property of the turn and it is not "worth learning": most of
   the turns it leaves unflagged are ordinary durable user facts (4,311 of the 5,143 user
   turns in the oracle split's answerable questions), and a memory that stored one of
   them would be right to. The label is also not consistent across the stream, because
   each question carries its own copy of the haystack: 22 distinct turn texts in the
   oracle split are flagged under one question and unflagged under another, and
   ``LongMemEvalStream`` counts them (``contradictory_texts`` / ``contradictory_events``,
   recorded next to every gate number the way ``stream.ghost_pairs_reused`` is). So read
   the harness's ``gate_precision`` / ``gate_recall`` / ``noise_accept_rate`` here as
   *evidence retention*: the share of question-relevant turns a learner kept and the share
   of the rest it declined -- an upper bound on a retrieval-oriented store, not a
   measurement of gate quality, and one no text-reading gate can saturate, since the label
   depends on a question that has not been asked yet.

Buckets. A question is ``changed_recent`` when the caller supplies its superseded answer
in ``previous_answers``, and ``fresh`` otherwise. The paper's ``knowledge-update`` type is
where those supersessions live -- its 78 questions each carry exactly two dated evidence
sessions -- but the superseded value itself is **not in the file**: the earlier session
states it only inside free text. Typing on its own is therefore not enough to bucket by,
because a ``changed_recent`` question with ``previous=None`` gives
``Report.stale_answer_rate`` a non-empty denominator that ``Query.is_stale`` can never
fill, i.e. a flattering 0.000 for a quantity nothing measured. With no ``previous_answers``
the bucket is ``fresh``, the denominator is 0 and the harness returns None. With them, the
evidence turns of the earlier session are annotated with the superseded value and the
change point is a real ``kind="update"`` event, so a learner that never overwrites scores
``plasticity_changed`` 0.0 and ``stale_answer_rate`` 1.0 instead of a free 1.000.

Abstention. 30 of the 500 question ids end in ``_abs``. There is no answer in their
haystack and the right behaviour is to decline, not to guess, so they are excluded from
retrieval scoring and counted separately, and they carry no ``Evaluation`` in the stream.
(9 of them still flag 10 turns ``has_answer``; with ``include_abstention=True`` those
turns are streamed as noise with ``Event.hard`` set, since an unanswerable question has
nothing to learn.)

The tokens on an ``Event`` are ground truth, not a parse: an answer turn carries the
triple (question, ``answer``, the answer string's value id) so that
``baselines.DictLearner`` behind ``AnswerNames`` is a known-good reference that scores
1.000, exactly as ``BabiVocab`` does for bAbI. A real learner reads ``Event.text``.

Pure Python: the standard library plus ``jepa.stream`` and ``jepa.harness``. No numpy, no
torch, no network except in ``fetch``.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Protocol, Sequence, runtime_checkable

from ..harness import Learner, Report, run, slow_only_support
from ..stream import N_SPECIAL, PAD, QRY, SEP, Bucket, Evaluation, Event, Kind, Query, normalise

LONGMEMEVAL_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_{split}"
SPLITS = ("oracle", "s", "m")
DATA_DIR = Path("data/longmemeval")
DOWNLOAD_TIMEOUT_S = 120  # a stalled host must fail an unattended run, not hang it; the m split is 2.7 GB
DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"  # "2023/04/10 (Mon) 17:50", both for the question and the sessions
RECORD_KEYS = (
    "question_id",
    "question_type",
    "question",
    "answer",
    "question_date",
    "haystack_dates",
    "haystack_session_ids",
    "haystack_sessions",
    "answer_session_ids",
)
ABSTENTION_SUFFIX = "_abs"
KNOWLEDGE_UPDATE = "knowledge-update"  # the paper's name for a superseded fact: our changed_recent
QUESTION_TYPES = (
    "temporal-reasoning",
    "multi-session",
    KNOWLEDGE_UPDATE,
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
)
GRANULARITIES = ("turn", "session")
KS: tuple[int, ...] = (1, 3, 5, 10, 20, 50)

# The oracle split as counted on this machine 2026-09-09 (docs/research/11-memory-benchmarks.md,
# "The files, inspected 2026-09-09"). Kept as constants so a run script and the real-data
# test can assert the file they got is the file those notes describe.
ORACLE_QUESTIONS = 500
ORACLE_SESSIONS = 948
ORACLE_TURNS = 10960
ORACLE_ANSWER_TURNS = 896
ORACLE_ABSTENTION = 30
ORACLE_TYPE_COUNTS = {
    "temporal-reasoning": 133,
    "multi-session": 133,
    KNOWLEDGE_UPDATE: 78,
    "single-session-user": 70,
    "single-session-assistant": 56,
    "single-session-preference": 30,
}

# The paper's own retrieval baseline numbers are NOT recorded in
# docs/research/11-memory-benchmarks.md: section 2 states the pass condition as "turn-level
# recall that beats the paper's reported retrieval baselines" without giving them. Nothing
# is invented here; a report says they are unrecorded and points at the doc. Fill this in
# only from the paper itself, and add the row to docs/research/papers.md when you do.
PAPER_RETRIEVAL_BASELINES: dict[str, dict[str, float]] = {}
PAPER_BASELINES_SOURCE = "docs/research/11-memory-benchmarks.md section 2 (numbers not recorded there)"


# ----- data on disk ---------------------------------------------------------------------


@dataclass(frozen=True)
class Turn:
    """One chat turn. ``has_answer`` is the dataset's own turn-level retrieval ground
    truth, which is why this benchmark needs no annotation of ours."""

    role: str
    content: str
    has_answer: bool = False


@dataclass(frozen=True)
class Session:
    """One dated chat session: the retrieval unit at session granularity."""

    session_id: str
    date: str
    turns: tuple[Turn, ...]

    @property
    def timestamp(self) -> datetime:
        return parse_date(self.date)

    @property
    def has_answer(self) -> bool:
        return any(t.has_answer for t in self.turns)

    @property
    def text(self) -> str:
        """The session as one string for session-level retrieval: role-prefixed turns,
        one per line, in order."""
        return "\n".join(f"{t.role}: {t.content}" for t in self.turns)


@dataclass(frozen=True)
class Question:
    """One record. ``sessions`` is in chronological order (see ``parse_question``), so
    "latest first" is a well-defined baseline and the stream's events are in time order."""

    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str
    sessions: tuple[Session, ...]
    answer_session_ids: tuple[str, ...]

    @property
    def is_abstention(self) -> bool:
        """No answer in the haystack: the right response is to decline, not to guess, so
        these are excluded from retrieval scoring and counted on their own."""
        return self.question_id.endswith(ABSTENTION_SUFFIX)

    @property
    def is_knowledge_update(self) -> bool:
        return self.question_type == KNOWLEDGE_UPDATE

    @property
    def turns(self) -> tuple[Turn, ...]:
        """Every turn of every session in time order: the retrieval unit at turn granularity."""
        return tuple(t for s in self.sessions for t in s.turns)

    @property
    def n_answer_turns(self) -> int:
        return sum(1 for t in self.turns if t.has_answer)

    @property
    def n_answer_sessions(self) -> int:
        ids = set(self.answer_session_ids)
        return sum(1 for s in self.sessions if s.session_id in ids)


def parse_date(text: str) -> datetime:
    """"2023/04/10 (Mon) 17:50" as a datetime. Every date in the oracle split parses;
    a date that does not is a file we do not understand, so it raises rather than
    silently sorting to one end and quietly changing every recency number."""
    try:
        return datetime.strptime(text, DATE_FORMAT)
    except (TypeError, ValueError):
        raise ValueError(f"not a LongMemEval date ({DATE_FORMAT!r}): {text!r}") from None


def _parse_turn(turn, question_id, session_id) -> Turn:
    """One ``{role, content, has_answer}`` object as a ``Turn``, or ValueError.

    A turn missing ``role`` or ``content``, or that is not an object at all, is a file we
    do not understand rather than a turn with a default: guessing here would stream chat
    text with the wrong retrieval label and quietly change every number on this page.
    """
    if not isinstance(turn, Mapping):
        raise ValueError(f"record {question_id!r} session {str(session_id)!r}: turn is not an object, got {type(turn).__name__}")
    missing = [k for k in ("role", "content") if k not in turn]
    if missing:
        raise ValueError(f"record {question_id!r} session {str(session_id)!r}: turn is missing {missing}")
    return Turn(str(turn["role"]), str(turn["content"]), bool(turn.get("has_answer")))


def parse_question(record: Mapping) -> Question:
    """One json record as a ``Question``, with its sessions sorted by ``haystack_dates``.

    Sorting matters: the file's session order is not chronological for 34 of the 500
    oracle questions, and a benchmark whose question types include temporal-reasoning and
    knowledge-update cannot be scored by a "latest first" baseline, or streamed as
    events, in an order that is not time order. The sort is stable, so sessions sharing a
    timestamp keep their file order.

    Every shape below the record is checked, not just the top level. A payload that is a
    list of dicts holding ``RECORD_KEYS`` but whose turns are strings, or whose sessions
    are integers, used to raise TypeError/KeyError straight out of the field access, which
    ``fetch`` did not recognise as a bad download: it left the file on disk, and because
    ``fetch`` returns an existing file at once, every later call re-raised the same error
    and never re-downloaded. Everything this function rejects it rejects as ValueError.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"record is not a json object: {type(record).__name__}")
    missing = [k for k in RECORD_KEYS if k not in record]
    if missing:
        raise ValueError(f"record {record.get('question_id', '?')!r} is missing {missing}")
    qid = record["question_id"]
    dates, ids, sessions = record["haystack_dates"], record["haystack_session_ids"], record["haystack_sessions"]
    answer_ids = record["answer_session_ids"]
    if not (isinstance(dates, list) and isinstance(ids, list) and isinstance(sessions, list)):
        raise ValueError(f"record {qid!r}: haystack_dates/session_ids/sessions must be lists")
    if not isinstance(answer_ids, list):
        raise ValueError(f"record {qid!r}: answer_session_ids must be a list, got {type(answer_ids).__name__}")
    if not len(dates) == len(ids) == len(sessions):
        raise ValueError(f"record {qid!r}: {len(dates)} dates, {len(ids)} session ids, {len(sessions)} sessions")
    parsed: list[Session] = []
    for date, sid, turns in zip(dates, ids, sessions):
        if not isinstance(turns, list):
            raise ValueError(f"record {qid!r}: session {str(sid)!r} is not a list of turns, got {type(turns).__name__}")
        parsed.append(Session(session_id=str(sid), date=str(date), turns=tuple(_parse_turn(t, qid, sid) for t in turns)))
    parsed.sort(key=lambda s: s.timestamp)
    return Question(
        question_id=str(record["question_id"]),
        question_type=str(record["question_type"]),
        question=str(record["question"]),
        answer=str(record["answer"]),
        question_date=str(record["question_date"]),
        sessions=tuple(parsed),
        answer_session_ids=tuple(str(x) for x in record["answer_session_ids"]),
    )


def read(path: Path) -> list[Question]:
    """Questions of one split file. ValueError when the file is not a json list of
    records holding ``RECORD_KEYS``."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid json: {exc}") from None
    if not isinstance(data, list):
        raise ValueError(f"{path} should hold a json list of records, got {type(data).__name__}")
    out: list[Question] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{path} record {i} is not a dict: {str(item)[:80]!r}")
        try:
            out.append(parse_question(item))
        except (ValueError, KeyError, TypeError) as exc:
            # Every shape ``parse_question`` knows about is already a ValueError; the
            # other two are the belt to that braces, so a file this module cannot read is
            # always a ValueError to its caller and ``fetch`` can act on it.
            raise ValueError(f"{path} record {i}: {exc}") from None
    return out


def _path(split: str, root: Path) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return Path(root) / f"longmemeval_{split}.json"


def fetch(split: str = "oracle", root: Path = DATA_DIR, url: str | None = None) -> Path:
    """Download one split under ``root`` as ``longmemeval_{split}.json``; return its path.

    The remote files have no extension (``.../resolve/main/longmemeval_oracle``); the
    local copy gets ``.json`` so an editor and ``read`` agree about what it is.
    Idempotent: an existing file is returned at once, so a second call never touches the
    network. ``url`` defaults to ``LONGMEMEVAL_URL`` for ``split`` and may be
    ``file://...``, which is how the test runs offline. The download times out after
    ``DOWNLOAD_TIMEOUT_S`` of silence, goes to a ``.part`` file first and leaves no
    partial file behind on failure. A download that is not a non-empty json list of
    records with ``RECORD_KEYS`` is deleted and rejected, so a wrong url fails here
    instead of sending the caller round the fetch/load loop. "Rejected" means every way
    the payload can be wrong, not only the top level: a record whose turns are strings or
    whose sessions are integers is deleted too, because an undeleted bad file is returned
    by the next call forever (``read`` and ``parse_question`` raise ValueError for those
    shapes now, and the ``except`` here still catches the raw KeyError/TypeError of a
    shape neither of them anticipated).

    Sizes: oracle 15 MB, s 278 MB, m 2.7 GB. Validation parses the file, so ``m`` needs
    several GB of RAM and is not for the 6 GB VPS (``CLAUDE.md``); wire the adapter up on
    ``oracle`` and quote numbers from ``s``.
    """
    path = _path(split, root)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url or LONGMEMEVAL_URL.format(split=split), timeout=DOWNLOAD_TIMEOUT_S) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    try:
        if not read(path):
            raise ValueError(f"{path} holds no questions")
    except (ValueError, KeyError, TypeError) as exc:
        path.unlink()
        raise ValueError(f"{exc}; the file was deleted") from None
    return path


def load(split: str = "oracle", root: Path = DATA_DIR) -> list[Question]:
    """Questions of one split, as fetched under ``root``."""
    path = _path(split, root)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: run jepa.benchmarks.longmemeval.fetch({split!r}, root={str(root)!r}) "
            f"to download it from {LONGMEMEVAL_URL.format(split=split)}"
        )
    return read(path)


def counts(questions: Iterable[Question]) -> dict[str, int]:
    """The numbers section 2 of the benchmarks doc records, recomputed from the file."""
    questions = list(questions)
    turns = [t for q in questions for t in q.turns]
    return {
        "questions": len(questions),
        "sessions": sum(len(q.sessions) for q in questions),
        "turns": len(turns),
        "answer_turns": sum(1 for t in turns if t.has_answer),
        "abstention": sum(1 for q in questions if q.is_abstention),
        "knowledge_update": sum(1 for q in questions if q.is_knowledge_update),
    }


def subsample(questions: Sequence[Question], limit: int | None, seed: int = 0) -> list[Question]:
    """``limit`` questions, stratified by (question type, abstention) and seeded.

    Not a prefix. The file is grouped by question type -- the oracle split opens with 60
    temporal-reasoning questions and its first ``_abs`` id is at index 54 -- so
    ``questions[:limit]`` for any limit below 60 is one question type with no abstention
    question in it, and a report over it would print "0 abstention questions" and a
    one-row by-type table as if those were properties of the split. Stratifying keeps the
    mix: each stratum gets its proportional share, rounded by largest remainder, sampled
    with ``random.Random(seed)``, and the result is returned in file order so the stream's
    event order is still the file's.

    A subsample is still a subsample: the caller must say so next to any number from it.
    """
    qs = list(questions)
    if limit is None or limit >= len(qs):
        return qs
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    strata: dict[tuple[str, bool], list[int]] = {}
    for i, q in enumerate(qs):
        strata.setdefault((q.question_type, q.is_abstention), []).append(i)
    keys = sorted(strata)
    exact = {k: limit * len(strata[k]) / len(qs) for k in keys}
    take = {k: int(exact[k]) for k in keys}
    short = limit - sum(take.values())
    for k in sorted(keys, key=lambda k: (-(exact[k] - int(exact[k])), k))[:short]:
        take[k] += 1
    rng = random.Random(seed)
    chosen: list[int] = []
    for k in keys:
        idx = strata[k]
        n = min(take[k], len(idx))
        chosen.extend(idx if n == len(idx) else rng.sample(idx, n))
    return [qs[i] for i in sorted(chosen)]


# ----- the retrieval track ------------------------------------------------------------------


def items(question: Question, granularity: str = "turn") -> list[str]:
    """The strings a retriever ranks for this question, in chronological order.

    A turn is its content alone; a session is its role-prefixed turns joined by newlines.
    Each question's haystack is its own corpus -- that is the benchmark's setting, one
    user's history per question -- so ranking never crosses questions.
    """
    if granularity == "turn":
        return [t.content for t in question.turns]
    if granularity == "session":
        return [s.text for s in question.sessions]
    raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")


def relevant(question: Question, granularity: str = "turn") -> set[int]:
    """Indices into ``items(question, granularity)`` that the file marks as evidence:
    the ``has_answer`` turns, or the sessions named in ``answer_session_ids``.

    The two are not the same set of questions' worth of evidence: in the oracle split 45
    non-abstention answer *sessions* hold no ``has_answer`` turn, so session-level
    relevance is the looser label and turn-level the one the paper's retrieval table is
    about.
    """
    if granularity == "turn":
        return {i for i, t in enumerate(question.turns) if t.has_answer}
    if granularity == "session":
        wanted = set(question.answer_session_ids)
        return {i for i, s in enumerate(question.sessions) if s.session_id in wanted}
    raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")


def metric_keys(ks: Sequence[int] = KS) -> tuple[str, ...]:
    """Every key ``retrieval_metrics`` returns, in report order."""
    return tuple(f"{name}@{k}" for name in ("recall_any", "recall_all", "ndcg_any") for k in ks)


def question_metrics(ranked: Sequence[int], rel: Iterable[int], ks: Sequence[int] = KS) -> dict[str, float]:
    """The three metrics for one question's ranking. Each is 0/1 or a ratio in [0, 1].

    ``recall_any@k``  at least one relevant item in the top k.
    ``recall_all@k``  every relevant item in the top k (0 whenever there are more than k).
    ``ndcg_any@k``    binary gains with the standard log2 discount,
                      DCG@k = sum over the top k of rel_i / log2(i + 2), divided by the
                      ideal DCG of min(k, |relevant|) items.

    LongMemEval reports both recalls because its question types need different things: a
    single-session question is answered as soon as *any* evidence turn is retrieved,
    while a multi-session or knowledge-update question is answerable only if *all* of it
    is -- the second evidence session of a knowledge-update question is precisely the one
    that says the first is out of date. Reporting only recall_any would hide the failure
    this project is about, and reporting only recall_all would punish a retriever that
    found everything a single-fact question needed. nDCG adds where in the top k the
    evidence landed, which the two 0/1 recalls cannot see.
    """
    order = list(ranked)
    if len(set(order)) != len(order):
        raise ValueError("a ranking must not repeat an item index")
    rel = set(rel)
    if not rel:
        raise ValueError("a question with no relevant item cannot be scored (abstention questions are excluded)")
    out: dict[str, float] = {}
    for k in ks:
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        top = order[:k]
        hits = sum(1 for i in top if i in rel)
        dcg = sum(1.0 / math.log2(rank + 2) for rank, i in enumerate(top) if i in rel)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(k, len(rel))))
        out[f"recall_any@{k}"] = 1.0 if hits else 0.0
        out[f"recall_all@{k}"] = 1.0 if hits == len(rel) else 0.0
        out[f"ndcg_any@{k}"] = dcg / idcg if idcg else 0.0
    return out


def retrieval_metrics(ranked: Sequence[Sequence[int]], relevant: Sequence[Iterable[int]], ks: Sequence[int] = KS) -> dict[str, float]:
    """``question_metrics`` for every question, averaged over questions (macro).

    ``ranked[i]`` is question i's ranking and ``relevant[i]`` its relevant indices, as
    ``items`` and the module-level ``relevant`` produce them. Macro rather than micro
    because the benchmark's unit is the question: a question with six evidence turns must
    not count six times as much as one with a single turn. Returns zeros for every key
    when there is nothing to score, so a caller reading a table never has to special-case
    an empty run; check the count next to it.
    """
    ranked, rel_sets = list(ranked), list(relevant)
    if len(ranked) != len(rel_sets):
        raise ValueError(f"{len(ranked)} rankings for {len(rel_sets)} relevance sets")
    keys = metric_keys(ks)
    if not ranked:
        return {key: 0.0 for key in keys}
    per = [question_metrics(order, rel, ks) for order, rel in zip(ranked, rel_sets)]
    return {key: sum(p[key] for p in per) / len(per) for key in keys}


@runtime_checkable
class Retriever(Protocol):
    """Rank ``items`` for ``question``, best first, by item index.

    A ranking may be shorter than ``items`` (a retriever that only returns its top 50)
    but must not repeat an index or name one that does not exist.
    """

    def rank(self, question: str, items: Sequence[str]) -> list[int]: ...


class RecencyRetriever:
    """Latest first. The free baseline every other retriever has to beat: it reads
    nothing, and on a haystack where the evidence tends to be recent it is already
    strong. ``items`` is in chronological order (``Question.sessions`` is sorted by
    date), so this is simply the reversed index order."""

    name = "recency"

    def rank(self, question: str, items: Sequence[str]) -> list[int]:
        return list(range(len(items) - 1, -1, -1))


def tokenise(text: str) -> list[str]:
    """Lower-case whitespace tokens: the tokenisation the BM25 baseline is defined over.

    Deliberately crude and written out rather than imported, so the baseline is the same
    on every machine and nothing about it depends on a package version. Punctuation stays
    attached to its word, so "25:50." and "25:50" are different terms; that costs the
    baseline a little recall and is part of what "non-neural baseline" means here.
    """
    return text.lower().split()


class LexicalRetriever:
    """BM25 over ``tokenise``d items, written out: the honest non-neural baseline.

    Okapi BM25 with the usual constants, k1=1.5 and b=0.75, and Lucene's non-negative idf
    ``ln(1 + (N - df + 0.5) / (df + 0.5))``. The corpus is this one question's haystack,
    which is the benchmark's own setting; document frequencies therefore mean "rare in
    this user's history", which is exactly the signal a question about one remembered
    detail carries.

    Ties break towards the *later* item, so a question whose terms match nothing scores
    like ``RecencyRetriever`` rather than like its reverse; without that rule an
    all-zero-score ranking would be the worst possible order and would read as a BM25
    failure instead of as "no lexical signal".
    """

    name = "lexical"

    def __init__(self, k1: float = 1.5, b: float = 0.75, tokenizer: Callable[[str], list[str]] = tokenise) -> None:
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer

    def scores(self, question: str, items: Sequence[str]) -> list[float]:
        docs = [self.tokenizer(text) for text in items]
        n = len(docs)
        if n == 0:
            return []
        avgdl = sum(len(d) for d in docs) / n
        df: Counter = Counter()
        for doc in docs:
            df.update(set(doc))
        idf = {term: math.log(1.0 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()}
        query = [t for t in self.tokenizer(question) if t in idf]
        out: list[float] = []
        for doc in docs:
            freq = Counter(doc)
            dl = len(doc)
            norm = self.k1 * (1.0 - self.b + self.b * (dl / avgdl if avgdl else 0.0))
            total = 0.0
            for term in query:  # query-term occurrences count once each, as in the reference implementations
                f = freq.get(term, 0)
                if f:
                    total += idf[term] * f * (self.k1 + 1.0) / (f + norm)
            out.append(total)
        return out

    def rank(self, question: str, items: Sequence[str]) -> list[int]:
        return rank_by_score(self.scores(question, items))


def rank_by_score(scores: Sequence[float]) -> list[int]:
    """Item indices best first, ties broken towards the *later* item.

    One tie-break rule shared by every score-based retriever here, so a hybrid that puts
    all of its weight on one component reproduces that component's ranking exactly, ties
    included. Without a shared rule "the hybrid reduces to BM25 at weight 0" would be false
    in precisely the case where it matters most: a question whose terms match nothing gives
    an all-zero score vector, which is all ties.
    """
    return sorted(range(len(scores)), key=lambda i: (-scores[i], -i))


def minmax(scores: Sequence[float]) -> list[float]:
    """``scores`` rescaled into [0, 1] within one question's haystack; all zeros when every
    score is equal.

    The two things ``HybridRetriever`` adds are not on the same scale -- a BM25 score is an
    unbounded sum of idf terms and a cosine lives in [-1, 1] -- so summing them raw is a
    BM25 ranking with a rounding error on top. Rescaling is affine with a positive scale, so
    it changes no component's own order; that is what makes the reduction at weight 0 or 1
    exact rather than approximate. All-equal scores map to zeros rather than to ones, so a
    component with nothing to say contributes nothing instead of a constant offset.
    """
    values = [float(s) for s in scores]
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi <= lo:
        return [0.0] * len(values)
    return [(s - lo) / (hi - lo) for s in values]


@runtime_checkable
class Scorer(Protocol):
    """Score every item for ``question``: one float per item, higher is better."""

    def scores(self, question: str, items: Sequence[str]) -> list[float]: ...


class CallableScorer:
    """Any ``fn(question, items) -> one score per item`` as a ``Scorer`` and a ``Retriever``.

    ``CallableRetriever``'s sibling for anything that produces scores rather than an order.
    A dense encoder ranks by cosine, and a hybrid needs the cosines themselves rather than
    the order they imply, so a script can build one of these around torch and pass it in
    while this module stays torch-free.
    """

    def __init__(self, fn: Callable[[str, Sequence[str]], Sequence[float]], name: str = "callable") -> None:
        self.fn = fn
        self.name = name

    def scores(self, question: str, items: Sequence[str]) -> list[float]:
        out = [float(s) for s in self.fn(question, items)]
        if len(out) != len(items):
            raise ValueError(f"{self.name} returned {len(out)} scores for {len(items)} items")
        return out

    def rank(self, question: str, items: Sequence[str]) -> list[int]:
        return rank_by_score(self.scores(question, items))


class HybridRetriever:
    """BM25 and a dense score, each rescaled inside the question's haystack and summed.

    ``score = dense_weight * minmax(dense) + (1 - dense_weight) * minmax(lexical)``.

    Why it belongs in every report that quotes a dense retriever on this benchmark: the two
    families win in different places, which is exactly what
    ``docs/log/external-benchmarks-our-learner.md`` measured on the ``_s`` haystack --
    BM25 leads at the top (recall-all@5 0.485 against the frozen encoder's 0.409) and the
    encoder leads in the tail (recall-all@50 0.889 against 0.762). Rank fusion is the
    standard thing to try there, so a trained dense key that beats the frozen one has still
    not earned anything unless it also beats the sum; a reader who is not shown the sum
    cannot tell the difference.

    ``dense_weight`` 1.0 is the dense scorer alone and 0.0 is BM25 alone, ties included
    (see ``rank_by_score`` and ``minmax``), which is how the two components stay honest
    reference points for the mixture.
    """

    def __init__(self, dense: Scorer, lexical: Scorer | None = None, dense_weight: float = 0.5, name: str | None = None) -> None:
        if not 0.0 <= dense_weight <= 1.0:
            raise ValueError(f"dense_weight must be in [0, 1], got {dense_weight}")
        self.dense = dense
        self.lexical = lexical if lexical is not None else LexicalRetriever()
        self.dense_weight = float(dense_weight)
        self.name = name or f"hybrid ({_name(self.lexical)} + {_name(self.dense)}, w={self.dense_weight:g})"

    def scores(self, question: str, items: Sequence[str]) -> list[float]:
        dense = list(self.dense.scores(question, items))
        lexical = list(self.lexical.scores(question, items))
        if len(dense) != len(items) or len(lexical) != len(items):
            raise ValueError(f"{self.name}: {len(dense)} dense and {len(lexical)} lexical scores for {len(items)} items")
        w = self.dense_weight
        return [w * d + (1.0 - w) * lex for d, lex in zip(minmax(dense), minmax(lexical))]

    def rank(self, question: str, items: Sequence[str]) -> list[int]:
        return rank_by_score(self.scores(question, items))


class CallableRetriever:
    """Any ``fn(question, items) -> list[int]`` as a ``Retriever``.

    The reason this module stays torch-free: a script builds an encoder-based ranker,
    wraps it here and passes it in, so ``scripts/run_longmemeval.py`` can import torch
    lazily while the adapter and its tests never do.
    """

    def __init__(self, fn: Callable[[str, Sequence[str]], Sequence[int]], name: str = "callable") -> None:
        self.fn = fn
        self.name = name

    def rank(self, question: str, items: Sequence[str]) -> list[int]:
        return list(self.fn(question, items))


def oracle_ranking(question: Question, granularity: str = "turn") -> list[int]:
    """Evidence first, then everything else, both in chronological order: the ceiling the
    file's own labels allow. Not a retriever (it reads the answer key); it exists so a
    run has an upper bound next to its baselines and so the real-data test can check the
    metrics against a ranking whose score is known by hand."""
    rel = relevant(question, granularity)
    n = len(items(question, granularity))
    return [i for i in range(n) if i in rel] + [i for i in range(n) if i not in rel]


@dataclass(frozen=True)
class QuestionHits:
    """Which relevant items one retriever actually found for one question, per k.

    Kept because **the union of what several retrievers find is the ceiling on any way of
    combining them**, and no weighting, rank fusion or learned combiner can exceed it. That
    ceiling cannot be recovered from aggregate metrics: `recall_any@5 = 0.83` for two
    retrievers is consistent with them hitting the same 83 questions and with them hitting
    disjoint halves, and those two worlds have completely different answers to "is 0.90
    reachable by combining these".

    `found[k]` is the **relevant** indices inside the top k, not the top k itself, which is
    what makes this cheap to carry: LongMemEval averages 1.9 relevant items per question
    against ~490 candidates. From it, for any set of retrievers S:

        union_any@k  =  |set().union(*(r.found[k] for r in S))| >= 1
        union_all@k  =  set().union(*(r.found[k] for r in S)) >= rel

    `union_all` is why the found *sets* are stored rather than two booleans: a union can
    contain every relevant item when no single member does, so the all-variant is not the
    OR of the members' all-variants.
    """

    question_id: str
    question_type: str
    n_relevant: int
    found: dict[int, tuple[int, ...]]


@dataclass
class RetrievalResult:
    """One retriever at one granularity: the metrics, what they were computed over, and
    the per-question-type breakdown the paper reports (the types differ enormously -- a
    single-session question is a needle in one session, a multi-session one is not)."""

    retriever: str
    granularity: str
    ks: tuple[int, ...]
    metrics: dict[str, float]
    by_type: dict[str, dict[str, float]]
    type_counts: dict[str, int]
    n_scored: int
    n_abstention: int
    n_skipped: int  # non-abstention questions with no relevant item at this granularity
    mean_items: float
    mean_relevant: float
    # Empty by default so every existing caller and every stored result is unchanged.
    per_question: tuple[QuestionHits, ...] = ()

    def summary(self) -> dict[str, float | int | str]:
        return {
            "retriever": self.retriever,
            "granularity": self.granularity,
            "n_scored": self.n_scored,
            "n_abstention": self.n_abstention,
            "n_skipped": self.n_skipped,
            "mean_items": self.mean_items,
            "mean_relevant": self.mean_relevant,
            **self.metrics,
        }


def evaluate_retrieval(
    questions: Iterable[Question],
    retriever: Retriever,
    granularity: str = "turn",
    ks: Sequence[int] = KS,
    name: str | None = None,
) -> RetrievalResult:
    """Score ``retriever`` over ``questions`` at one granularity.

    Abstention questions are excluded and counted: there is nothing to retrieve, so any
    number computed over them would measure how confidently the retriever hallucinated
    evidence. A non-abstention question with no relevant item at this granularity (none
    in the oracle split, but a filtered or truncated haystack can produce one) is skipped
    and counted separately rather than scored as a zero.
    """
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
    ks = tuple(ks)
    rankings: list[list[int]] = []
    rel_sets: list[set[int]] = []
    by_type_rank: dict[str, list[list[int]]] = {}
    by_type_rel: dict[str, list[set[int]]] = {}
    hits: list[QuestionHits] = []
    n_abstention = n_skipped = n_items = n_relevant = 0
    for q in questions:
        if q.is_abstention:
            n_abstention += 1
            continue
        texts = items(q, granularity)
        rel = relevant(q, granularity)
        if not rel:
            n_skipped += 1
            continue
        order = list(retriever.rank(q.question, texts))
        if any(not 0 <= i < len(texts) for i in order):
            raise ValueError(f"{name or _name(retriever)} ranked an index outside 0..{len(texts) - 1} for question {q.question_id!r}")
        rankings.append(order)
        rel_sets.append(rel)
        by_type_rank.setdefault(q.question_type, []).append(order)
        by_type_rel.setdefault(q.question_type, []).append(rel)
        hits.append(QuestionHits(
            question_id=q.question_id,
            question_type=q.question_type,
            n_relevant=len(rel),
            # The relevant indices inside the top k, sorted so two runs of the same retriever
            # produce byte-identical json and a diff of two result files means something.
            found={k: tuple(sorted(i for i in order[:k] if i in rel)) for k in ks},
        ))
        n_items += len(texts)
        n_relevant += len(rel)
    n = len(rankings)
    return RetrievalResult(
        retriever=name or _name(retriever),
        granularity=granularity,
        ks=ks,
        metrics=retrieval_metrics(rankings, rel_sets, ks),
        by_type={t: retrieval_metrics(by_type_rank[t], by_type_rel[t], ks) for t in sorted(by_type_rank)},
        type_counts={t: len(v) for t, v in sorted(by_type_rank.items())},
        n_scored=n,
        n_abstention=n_abstention,
        n_skipped=n_skipped,
        mean_items=n_items / n if n else 0.0,
        mean_relevant=n_relevant / n if n else 0.0,
        per_question=tuple(hits),
    )


def _name(retriever: Retriever) -> str:
    return str(getattr(retriever, "name", type(retriever).__name__))


# ----- a trained key: training views for the two-slot adapter -------------------------------


TRAIN_ATTR = 0  # the world's one attribute: "which question does this text answer"
EVIDENCE_VALUES = 3  # value ids meaning "an evidence turn"
ORDINARY_VALUES = 1  # value ids meaning "an ordinary turn of the same session"
N_TEMPLATES = 8  # how finely ``template`` selects a turn inside the chosen kind
NEIGHBOURS = 4  # ordinary turns kept per question, nearest to an evidence turn first
# How far one value id shifts the turn it selects. Prime, so it is coprime with every pool
# size up to six -- the largest number of evidence turns any question in this dataset has --
# and two different evidence ids therefore name two different turns rather than, at a stride
# that shares a factor with the pool, silently naming the same one and pairing a text with
# itself.
VALUE_STRIDE = 7


@dataclass(frozen=True)
class WorldVocab:
    """The three id tuples ``adapter.sample_batch`` reads off a world.

    It is ``english.Vocab``'s shape and nothing more: that function only ever touches
    ``attr_ids`` and ``value_ids``, and ``adapter.train_adapter`` takes its entity list as
    an argument. Written out here so this module keeps its promise of importing nothing but
    the standard library.
    """

    entity_ids: tuple[int, ...]
    attr_ids: tuple[int, ...]
    value_ids: tuple[int, ...]


def _dedupe(texts: Iterable[str], seen: set[str] | None = None) -> tuple[str, ...]:
    """Non-empty texts in order, each at most once. ``seen`` is updated in place."""
    seen = set() if seen is None else seen
    out: list[str] = []
    for text in texts:
        if text.strip() and text not in seen:
            seen.add(text)
            out.append(text)
    return tuple(out)


def evidence_and_neighbours(question: Question, neighbours: int = NEIGHBOURS) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(this question's evidence turn texts, up to ``neighbours`` ordinary turns beside them).

    The second tuple is drawn only from the sessions that hold an evidence turn, ordered by
    how far each turn sits from the nearest evidence turn and then by position, so the first
    neighbour is usually the reply to the evidence turn itself. Deterministic and rng-free:
    the ordering is a property of the record, so two runs, two machines and the test all get
    the same views without threading a seed through.

    Texts are deduplicated and blank turns dropped, because an ordinary session repeats "Sure!"
    and a pair of identical texts teaches the topic slot nothing it does not already know.
    """
    turns = question.turns
    flagged = [i for i, t in enumerate(turns) if t.has_answer]
    if not flagged:
        return (), ()
    same_session: list[int] = []
    start = 0
    for session in question.sessions:
        end = start + len(session.turns)
        if session.has_answer:
            same_session.extend(i for i in range(start, end) if not turns[i].has_answer)
        start = end
    seen: set[str] = set()
    evidence = _dedupe((turns[i].content for i in flagged), seen)
    nearest = sorted(same_session, key=lambda i: (min(abs(i - j) for j in flagged), i))
    return evidence, _dedupe((turns[i].content for i in nearest), seen)[:neighbours]


class LongMemEvalWorld:
    """LongMemEval's own labels as training views for ``adapter.train_adapter``.

    Why this exists. ``docs/log/external-benchmarks-our-learner.md``: the frozen encoder
    loses to word counting at the top of this benchmark's ranking (recall-all@5 0.409
    against BM25's 0.485) while every synthetic result in this project that is strong is
    one where the key was *trained* -- bAbI went from 0.000 to 1.000 the day
    ``babi.BabiWorld`` gave the two-slot adapter a view of its own vocabulary. What was
    missing for this benchmark was the view, not the recipe, and the view is in the file:
    ``has_answer`` says which turns answer which question, so

        the question text  <->  one of its evidence turns

    is a positive pair for the topic slot that nothing had to annotate. Two turns of the
    same evidence session are the weaker pair: they are about the same episode of the same
    user's life without being the same claim.

    **This is a retrieval signal and NOT a gate label.** Section 2 of
    ``docs/research/11-memory-benchmarks.md`` records the correction that ``has_answer`` is
    *per-question relevance rather than per-turn informativeness*: 4,311 of the 5,143 user
    turns in the oracle split's answerable questions are unflagged while being ordinary
    durable facts a memory should keep, and 22 distinct turn texts are flagged under one
    question and unflagged under another. A world built here therefore trains a *retriever*
    -- which of this user's turns answers this question -- and must never be used to teach a
    gate what is worth learning, nor to score one. ``LongMemEvalStream`` carries the same
    warning for the same reason.

    **Leakage.** The adapter must not be shown a question it is later scored on, and the
    oracle and ``_s`` splits are *the same 500 question ids* (measured here 2026-09-10):
    ``_s`` is those questions with about 50 sessions of haystack each instead of only the
    evidence sessions. So "train on oracle, evaluate on _s" is not by itself a split -- use
    ``training_split`` to divide the ids, build this world from the training half of the
    oracle split, and pass the evaluation half through ``assert_no_training_leak`` before
    scoring. Text can still cross the halves, because ``_s`` builds every haystack from one
    shared pool of sessions, so a training question's evidence turn can appear as a
    distractor in an evaluation question's haystack; the *label* cannot, and the residual
    effect of that text overlap is adversarial rather than flattering, since the adapter was
    trained to pull that turn towards a different question.

    **What it never reads.** ``Question.answer``. Every text this world emits is a turn's
    own ``content`` or a question's own ``question``, so an adapter trained on it cannot
    have memorised an answer string; ``texts`` is the whole corpus it can produce and a test
    checks that containment.

    **The interface**, as ``adapter.sample_batch`` consumes it (``babi.BabiWorld`` is the
    reference implementation):

    - entity ``e``: one of this world's questions, ``0..len(entities) - 1``.
    - attribute ``a``: ``TRAIN_ATTR``, the only one. There is one relation in this data,
      "answers".
    - value ``v``: the *kind* of text wanted, not a value the sentence states. Ids below
      ``evidence_values`` mean "an evidence turn" and the rest mean "an ordinary turn of an
      evidence session". ``sample_batch`` draws ``v`` uniformly, so the ratio of the two
      counts is exactly the mixture of strong and weak positives. Measured over the oracle
      split's training half at the default 3:1 (2026-09-10) the topic views come out as
      0.37 question-and-evidence-turn, 0.12 question-and-same-session-turn, 0.25
      evidence-turn-and-same-session-turn, 0.09 two evidence turns of one question, and
      0.16 a text paired with itself -- that last being the 174 of 470 questions with a
      single evidence turn, which have no second one to pair it with. A self-pair is a
      no-op rather than a wrong signal, so the ratio is tuned for the strong pair's share
      rather than against it.
    - ``template``: which turn inside that kind, spread with ``v`` over the pool. It is a
      selector, not a paraphrase template. Real dialogue supplies its sentences; nothing
      here renders or invents one, which is why ``n_question_templates`` is 1.

    What the value slot learns from this is "evidence-shaped turn or ordinary chatter",
    since ``sample_batch``'s value view pairs two texts of the same ``v`` from *different*
    questions. That is a real question-independent axis rather than filler, but it is not
    what this world is for: the key is the topic slot, and only the topic slot is used by
    ``adapter.SentenceKeys``.
    """

    def __init__(
        self,
        questions: Sequence[Question],
        evidence_values: int = EVIDENCE_VALUES,
        ordinary_values: int = ORDINARY_VALUES,
        n_templates: int = N_TEMPLATES,
        neighbours: int = NEIGHBOURS,
    ) -> None:
        if evidence_values < 1 or ordinary_values < 1:
            raise ValueError(f"evidence_values and ordinary_values must both be at least 1, got {evidence_values} and {ordinary_values}")
        if n_templates < 1:
            raise ValueError(f"n_templates must be at least 1, got {n_templates}")
        if neighbours < 0:
            raise ValueError(f"neighbours must be non-negative, got {neighbours}")
        self.evidence_values = int(evidence_values)
        self.ordinary_values = int(ordinary_values)
        self.n_templates = int(n_templates)
        self.neighbours = int(neighbours)
        kept: list[Question] = []
        evidence: list[tuple[str, ...]] = []
        ordinary: list[tuple[str, ...]] = []
        self.n_abstention = 0
        self.n_without_evidence = 0
        self.n_without_neighbours = 0
        for q in questions:
            if q.is_abstention:
                # Nothing answers them, so there is no positive pair to draw.
                self.n_abstention += 1
                continue
            ev, nearby = evidence_and_neighbours(q, self.neighbours)
            if not ev:
                self.n_without_evidence += 1
                continue
            if not nearby:
                # A question whose evidence sessions are nothing but evidence turns has no
                # weak pair to give; its ordinary ids fall back to the evidence pool, which
                # costs a view rather than inventing one.
                self.n_without_neighbours += 1
            kept.append(q)
            evidence.append(ev)
            ordinary.append(nearby or ev)
        self._evidence = tuple(evidence)
        self._ordinary = tuple(ordinary)
        # Every turn of each kept question's own history. Tuples of references to strings the
        # loader already holds, so this is pointers and not copies -- about 1.5 MB for the 376
        # training questions of `_s`.
        #
        # It exists because the views above are not a retrieval pool. `evidence_and_neighbours`
        # keeps the evidence turns and at most `neighbours` ordinary ones, which on the `_s`
        # training half is `texts=2519` over `questions=376` -- **6.7 candidates per question
        # against the ~490 a retriever actually ranks**. That is the right corpus for a
        # paraphrase-style view and the wrong one for a graded teacher, which has to score the
        # candidates the metric is computed over or it is teaching a ranking of a pool that does
        # not exist at evaluation time.
        self._haystack = tuple(tuple(items(q, "turn")) for q in kept)
        self._question_texts = tuple(q.question for q in kept)
        self.question_ids = tuple(q.question_id for q in kept)
        self.question_types = tuple(q.question_type for q in kept)
        self.vocab = WorldVocab(
            entity_ids=tuple(range(len(kept))),
            attr_ids=(TRAIN_ATTR,),
            value_ids=tuple(range(self.evidence_values + self.ordinary_values)),
        )

    # ----- the interface adapter.sample_batch consumes ------------------------------------

    def n_statement_templates(self, a: int) -> int:
        return self.n_templates

    def n_question_templates(self, a: int) -> int:
        """One. The record carries a single question sentence and this world does not
        paraphrase it: a made-up rewording would be our English, not the benchmark's."""
        return 1

    def fact_text(self, e: int, a: int, v: int, template: int) -> str:
        """A turn of question ``e``: an evidence turn when ``v`` is an evidence id, an
        ordinary turn of one of its evidence sessions otherwise.

        ``(v, template)`` index the chosen pool together (``VALUE_STRIDE``) so that the two
        calls ``sample_batch`` makes with different value ids land on different turns
        whenever the question has more than one to offer.
        """
        self._check(e, a, template)
        pool = self._evidence[e] if self.is_evidence_value(v) else self._ordinary[e]
        return pool[(v * VALUE_STRIDE + template) % len(pool)]

    def key_text(self, e: int, a: int, template: int) -> str:
        """The question itself: the key its evidence turns have to match."""
        self._check(e, a, template)
        return self._question_texts[e]

    # ----- what a caller and a test need ---------------------------------------------------

    @property
    def entities(self) -> list[int]:
        """The entity list to hand ``adapter.train_adapter``."""
        return list(self.vocab.entity_ids)

    def is_evidence_value(self, v: int) -> bool:
        if not 0 <= v < len(self.vocab.value_ids):
            raise ValueError(f"value id must be in 0..{len(self.vocab.value_ids) - 1}, got {v}")
        return v < self.evidence_values

    # ----- the optional protocol `adapter.sample_batch_ids` looks for with getattr ----------

    def evidence_value_ids(self) -> tuple[int, ...]:
        """The value ids whose ``fact_text`` is a turn this benchmark labels **relevant**.

        `AdapterTrainConfig.evidence_only` draws the document side from these alone. Without
        it, `sample_batch` draws uniformly over all four value ids and one positive pair in
        four is a pair `relevant()` marks irrelevant -- measured 2026-09-17 in
        `docs/log/longmemeval-recipe-precheck.md`, where the trained key came out 0.196
        recall_any@5 *below* the frozen encoder it is built on.
        """
        return tuple(range(self.evidence_values))

    def haystack(self, e: int) -> tuple[str, ...]:
        """Every turn of question ``e``'s own history: the pool a retriever actually ranks.

        The optional protocol `adapter.sample_list_batch` looks for. A listwise teacher grades
        candidates, and the candidates have to be the ones the metric is computed over --
        `fact_text` and `distractor_text` draw from a curated handful (evidence plus at most
        `neighbours` ordinary turns), which is the right pool for a paraphrase view and the wrong
        one for a teacher.

        Chronological, deduplicated by nothing, and identical to what `items(q, "turn")` gives the
        evaluation path, so a teacher scored here and a retriever scored there rank the same list.
        """
        return self._haystack[e]

    def evidence_indices(self, e: int) -> tuple[int, ...]:
        """Where question ``e``'s evidence turns sit inside `haystack(e)`.

        Not used to build a positive/negative partition -- a graded teacher needs none, which is
        the point of the objective. It is here so a run can report what fraction of the candidate
        list was evidence and so a test can assert the teacher ranks it above chance.
        """
        wanted = set(self._evidence[e])
        return tuple(i for i, t in enumerate(self._haystack[e]) if t in wanted)

    def distractor_text(self, e: int, template: int) -> str | None:
        """An unflagged turn of question ``e``'s own evidence sessions, or None if it has none.

        The hardest negative the haystack contains and the one an in-batch negative can never
        be: same user, same episode, beside the answer (`evidence_and_neighbours` orders them
        nearest-first), and `has_answer` False, so `relevant()` says it is not an answer. This
        is the pool the world uses as a *weak positive*; `AdapterTrainConfig.hard_negatives`
        uses it as what the label says it is.

        Questions whose evidence sessions are nothing but evidence turns have no such turn --
        `__init__` counts them as `n_without_neighbours` and falls their ordinary ids back to
        the evidence pool -- so this returns None for them rather than handing back an evidence
        turn as a negative, which would teach the exact opposite of the intended lesson.
        """
        if self._ordinary[e] is self._evidence[e]:
            return None
        pool = self._ordinary[e]
        return pool[template % len(pool)] if pool else None

    def question_text(self, e: int) -> str:
        return self._question_texts[e]

    def evidence_texts(self, e: int) -> tuple[str, ...]:
        return self._evidence[e]

    def ordinary_texts(self, e: int) -> tuple[str, ...]:
        return self._ordinary[e]

    def texts(self) -> list[str]:
        """Every text this world can emit, sorted and deduplicated.

        Small -- a few texts per question -- which is why ``FrozenEncoder``'s cache makes
        adapter training cheap: the whole corpus is encoded once and every later step is a
        dictionary lookup. A caller can also prime the cache with it in one batched call.
        """
        out: set[str] = set(self._question_texts)
        for pool in (self._evidence, self._ordinary):
            for texts in pool:
                out.update(texts)
        return sorted(out)

    def summary(self) -> dict[str, float | int]:
        n = len(self.vocab.entity_ids)
        return {
            "questions": n,
            "abstention_dropped": self.n_abstention,
            "no_evidence_dropped": self.n_without_evidence,
            "no_neighbours": self.n_without_neighbours,
            "evidence_turns": sum(len(t) for t in self._evidence),
            "mean_evidence": sum(len(t) for t in self._evidence) / n if n else 0.0,
            "mean_ordinary": sum(len(t) for t in self._ordinary) / n if n else 0.0,
            "texts": len(self.texts()),
            "evidence_values": self.evidence_values,
            "ordinary_values": self.ordinary_values,
            "n_templates": self.n_templates,
        }

    def _check(self, e: int, a: int, template: int) -> None:
        if not 0 <= e < len(self.vocab.entity_ids):
            raise ValueError(f"entity must be in 0..{len(self.vocab.entity_ids) - 1}, got {e}")
        if a != TRAIN_ATTR:
            raise ValueError(f"this world has one attribute, {TRAIN_ATTR}, got {a}")
        if template < 0:
            raise ValueError(f"template must be non-negative, got {template}")


def training_split(questions: Sequence[Question], frac: float = 0.5, seed: int = 0) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(question ids the adapter may train on, question ids it may then be scored on).

    Disjoint, jointly the whole split, stratified by question type and abstention through
    ``subsample`` so each half has the split's mix, and seeded so a run is reproducible.

    It is an *id* split rather than a question split because the training views and the
    evaluation haystack come from different files: the oracle split is small enough to build
    views from, ``_s`` is the one worth quoting, and the two hold the same 500 question ids
    with different amounts of haystack around them. Splitting by id is the only thing that
    keeps a trained key honest here.
    """
    qs = list(questions)
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"frac must be in [0, 1], got {frac}")
    ids = [q.question_id for q in qs]
    if len(set(ids)) != len(ids):
        raise ValueError("question ids must be unique to split on them")
    train = {q.question_id for q in subsample(qs, round(frac * len(qs)), seed)}
    return tuple(i for i in ids if i in train), tuple(i for i in ids if i not in train)


def assert_no_training_leak(train_ids: Iterable[str], evaluated: Iterable[Question]) -> None:
    """Raise ValueError if any question about to be scored was in the adapter's training views.

    Called by the run script before it reports a single number from a trained key. The
    failure it guards against is silent and total: the oracle and ``_s`` splits share all
    500 question ids, so the obvious "train on oracle, evaluate on _s" trains on every
    question it then scores and reports a retrieval number that means nothing.
    """
    train = set(train_ids)
    overlap = sorted({q.question_id for q in evaluated} & train)
    if overlap:
        raise ValueError(
            f"{len(overlap)} of the questions being scored were in the adapter's training views "
            f"(e.g. {overlap[:5]}): the oracle and _s splits hold the same question ids, so split "
            "them with longmemeval.training_split and score only the held-out half"
        )


# ----- the stream: chat turns as gate events -------------------------------------------------


class AnswerVocab:
    """Token layout in ``jepa.stream.Vocab``'s shape: specials, one entity per question,
    one attribute (``answer``), one value per distinct answer string, one noise id.

    It exists for the same reason ``BabiVocab`` does: with it, ``baselines.DictLearner``
    behind ``AnswerNames`` is a reference learner that must score 1.000, so a broken
    adapter fails against a known-good learner instead of being discovered later. The
    triple on an answer-turn event is the dataset's annotation, not something a parser
    recovered from the chat text; a real learner reads ``Event.text`` and never sees this
    layout.

    ``extra_answers`` are answer strings that are not any question's current answer: the
    superseded values a caller passes as ``previous_answers``. They need value ids like
    any other answer, because the earlier evidence turn of a superseded fact is annotated
    with the *old* value -- that is what makes the change point in the stream real.
    """

    def __init__(self, questions: Iterable[Question], extra_answers: Iterable[str] = ()) -> None:
        questions = list(questions)
        ids: list[str] = []
        seen: set[str] = set()
        for q in questions:
            if q.question_id not in seen:
                seen.add(q.question_id)
                ids.append(q.question_id)
        answers: list[str] = sorted({q.answer for q in questions} | set(extra_answers))
        self._question_ids = tuple(ids)
        self._answers = tuple(answers)
        start = N_SPECIAL
        self.entity_ids = tuple(range(start, start + len(ids)))
        start += len(ids)
        self.attr_ids = (start,)
        self.answer = start
        start += 1
        self.value_ids = tuple(range(start, start + len(answers)))
        start += len(answers)
        self.noise_ids = (start,)
        start += 1
        self.size = start
        self._entities = frozenset(self.entity_ids)
        self._values = frozenset(self.value_ids)
        self._noise = frozenset(self.noise_ids)
        self._entity_of = dict(zip(self._question_ids, self.entity_ids))
        self._qid_of = dict(zip(self.entity_ids, self._question_ids))
        self._value_of = dict(zip(self._answers, self.value_ids))
        self._answer_of = dict(zip(self.value_ids, self._answers))

    @property
    def question_ids(self) -> tuple[str, ...]:
        return self._question_ids

    @property
    def answers(self) -> tuple[str, ...]:
        return self._answers

    def is_entity(self, tok: int) -> bool:
        return tok in self._entities

    def is_attr(self, tok: int) -> bool:
        return tok == self.answer

    def is_value(self, tok: int) -> bool:
        return tok in self._values

    def is_noise(self, tok: int) -> bool:
        return tok in self._noise

    def parse_fact(self, tokens: tuple[int, ...]) -> tuple[int, int, int] | None:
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
            return self._qid_of[tok]
        if self.is_attr(tok):
            return "answer"
        if self.is_value(tok):
            return self._answer_of[tok]
        if self.is_noise(tok):
            return "<turn>"
        return f"<{tok}>"

    def render_seq(self, tokens: tuple[int, ...]) -> str:
        return " ".join(self.render(t) for t in tokens)

    def entity_id(self, question_id: str) -> int:
        return self._entity_of[question_id]

    def question_id(self, entity_id: int) -> str:
        return self._qid_of[entity_id]

    def value_id(self, answer: str) -> int:
        return self._value_of[answer]

    def answer_text(self, value_id: int) -> str:
        return self._answer_of[value_id]


class AnswerNames:
    """``babi.ValueNames`` for this vocabulary: wrap a learner that answers in value ids
    so it answers in answer strings, which is what the string queries are scored against.
    ``sleep``, ``drain_consolidated`` and ``answer_with_slow`` are forwarded only when the
    wrapped learner has them, because ``harness.run`` looks them up with ``getattr``, and
    ``answers_slow_only`` is taken from the wrapped learner: a wrapper that did not say so
    reported ``retention_slow_only = None`` for every learner behind it."""

    def __init__(self, learner, vocab: AnswerVocab) -> None:
        self.learner = learner
        self.vocab = vocab
        for hook_name in ("sleep", "drain_consolidated"):
            hook = getattr(learner, hook_name, None)
            if hook is not None:
                setattr(self, hook_name, hook)
        self.answers_slow_only, inner_reason = slow_only_support(learner)
        self.slow_only_reason = None if self.answers_slow_only else f"{type(self).__name__} wraps {inner_reason}"
        pair = getattr(learner, "answer_with_slow", None)
        if pair is not None:
            self.answer_with_slow = lambda query: tuple(self._named(v) for v in pair(query))

    def _named(self, out) -> str | None:
        if out is None or isinstance(out, str):
            return out
        return self.vocab.answer_text(out) if self.vocab.is_value(out) else None

    def observe(self, event: Event) -> bool:
        return self.learner.observe(event)

    def answer(self, query: Query, slow_only: bool = False) -> str | None:
        if slow_only:
            return self._named(self.learner.answer(query, slow_only=True))
        return self._named(self.learner.answer(query))


@dataclass
class LongMemEvalConfig:
    eval_every: int = 1  # every question is its own checkpoint; the harness reads this


def supersession_split(question: Question) -> int:
    """How many of ``question``'s evidence turns state the value that was later replaced.

    A knowledge-update question's two dated evidence sessions are the old fact and the one
    that replaces it, so everything flagged before the *last* evidence session states the
    old value. 70 of the oracle split's 72 answerable knowledge-update questions are
    shaped that way; the other two put every flagged turn in one session, where the last
    flagged turn is the current one and the rest are the old value. A question with a
    single evidence turn has nowhere to put an earlier value and returns 0: the caller's
    ``previous`` still makes the query's staleness measurable, but the token path holds no
    change point (``LongMemEvalStream.n_change_points`` counts the difference).
    """
    evidence_sessions = [i for i, s in enumerate(question.sessions) if s.has_answer]
    if len(evidence_sessions) >= 2:
        return sum(1 for s in question.sessions[: evidence_sessions[-1]] for t in s.turns if t.has_answer)
    return max(question.n_answer_turns - 1, 0)


def label_conflicts(questions: Sequence[Question], include_abstention: bool = False) -> tuple[int, int]:
    """(distinct turn texts flagged under one question and unflagged under another, events
    carrying one of those texts).

    Each question ships its own copy of the haystack and ``has_answer`` is relative to
    *that* question, so the same sentence can be evidence in one and a distractor in the
    next: 22 texts over 44 events in the oracle split. They are the reason the gate numbers
    on this stream are an upper bound rather than a measurement -- no gate that reads text
    can be right about both copies -- and the reason the count is reported next to them,
    the way ``stream.SyntheticStream.ghost_pairs_reused`` is reported next to the noise
    numbers.
    """
    labels: dict[str, set[bool]] = {}
    for q in questions:
        if q.is_abstention and not include_abstention:
            continue
        for turn in q.turns:
            # Every turn of an abstention question is streamed as noise, whatever the file
            # flags, so its label here is False.
            labels.setdefault(turn.content, set()).add(bool(turn.has_answer) and not q.is_abstention)
    conflicted = {text for text, kinds in labels.items() if len(kinds) > 1}
    if not conflicted:
        return 0, 0
    events = sum(
        1
        for q in questions
        if include_abstention or not q.is_abstention
        for t in q.turns
        if t.content in conflicted
    )
    return len(conflicted), events


class LongMemEvalStream:
    """Chat turns as harness items: one step per turn, one ``Evaluation`` per question.

    Per question, in chronological session order: every turn is an ``Event`` whose
    ``text`` is the turn content and whose ``kind`` is ``"new"`` when the file flags it
    ``has_answer`` and ``"noise"`` otherwise, followed by an ``Evaluation`` holding one
    ``Query`` with the answer string. ``entity``, ``attr`` and ``value`` are None on
    every event, as they are for synthetic noise: nothing in the harness should treat a
    chat turn as a parsed fact. The ground-truth triple travels in ``tokens`` (see
    ``AnswerVocab``), which is what makes a reference learner possible at all.

    **The gate labels are retrieval labels.** ``has_answer`` says "this turn answers this
    question", not "this turn is worth remembering", and it is not even stable across the
    stream: ``contradictory_texts`` / ``contradictory_events`` count the turn texts that
    are evidence under one question and noise under another (22 texts, 44 events in the
    oracle split). Read ``gate_precision`` / ``gate_recall`` / ``noise_accept_rate`` on
    this stream as evidence retention -- an upper bound on retrieval-oriented storage --
    and quote the conflict counts with them. An evidence turn is ``"new"``, never
    ``"repeat"``, so ``gate_recall`` is "the share of evidence turns the learner kept"; a
    learner that deduplicates (``DictLearner`` does) reports gate_recall below 1 on a
    question whose evidence turns repeat one value while still answering it perfectly.

    **The change point is real only with ``previous_answers``.** Given the superseded
    value for a question, the evidence turns before its change point are annotated with
    that old value and the first turn that states the new one is ``kind="update"``, so a
    learner that never overwrites gets the question wrong and answers stale. Without it
    every evidence turn carries the same final answer, there is no change point, and the
    question is bucketed ``fresh`` -- not ``changed_recent`` with ``previous=None``, which
    would give ``stale_answer_rate`` a denominator it can never fill and report 0.000 for
    every learner alike.

    What to read off ``harness.Report`` for this stream: the bucket accuracies,
    ``stale_answer_rate`` and ``plasticity_changed`` (both only with ``previous_answers``;
    None otherwise), ``gate_precision``, ``gate_recall``, ``noise_accept_rate`` and
    ``consol_noise_rate``. Not ``consol_stale_rate`` or ``consol_recall``: the harness
    derives those from a table it builds out of ``event.entity``/``event.attr``, which are
    None here by design, so they would compare every consolidated fact against an empty
    table. ``interference_drop`` is None as it is for every real-data adapter (there are no
    change waves). ``evaluate_stream`` returns all of that with its caveats attached.

    Iterating twice replays the identical sequence.
    """

    def __init__(
        self,
        questions: Sequence[Question],
        vocab: AnswerVocab | None = None,
        previous_answers: Mapping[str, str] | None = None,
        include_abstention: bool = False,
    ) -> None:
        self.all_questions = list(questions)
        self.questions = [q for q in self.all_questions if not q.is_abstention]
        self.abstention = [q for q in self.all_questions if q.is_abstention]
        self.include_abstention = include_abstention
        self.previous_answers = dict(previous_answers or {})
        by_id = {q.question_id: q for q in self.questions}
        unknown = sorted(set(self.previous_answers) - set(by_id))
        if unknown:
            raise ValueError(f"previous_answers names questions that are not in the stream: {unknown[:5]}")
        for qid, old in self.previous_answers.items():
            if normalise(old) == normalise(by_id[qid].answer):
                raise ValueError(f"previous_answers[{qid!r}] is the question's current answer {old!r}: that is not a supersession")
        self.vocab = vocab or AnswerVocab(self.questions, extra_answers=self.previous_answers.values())
        unvalued = sorted(set(self.previous_answers.values()) - set(self.vocab.answers))
        if unvalued:
            raise ValueError(
                f"the vocabulary has no value id for the superseded answers {unvalued[:5]}: "
                "build it as AnswerVocab(questions, extra_answers=previous_answers.values())"
            )
        self.cfg = LongMemEvalConfig()
        self.wave_steps: list[int] = []
        # Reported with the gate numbers, never read by a learner: see ``label_conflicts``.
        self.contradictory_texts, self.contradictory_events = label_conflicts(self.all_questions, include_abstention)
        # changed_recent questions whose token path actually holds an "update" event.
        self.n_change_points = sum(1 for qid in self.previous_answers if supersession_split(by_id[qid]) > 0)

    @property
    def changed_questions(self) -> list[Question]:
        """The questions bucketed ``changed_recent``: exactly those with a superseded
        answer supplied, which is what makes their staleness measurable."""
        return [q for q in self.questions if q.question_id in self.previous_answers]

    def __iter__(self) -> Iterator[Event | Evaluation]:
        vocab, noise = self.vocab, self.vocab.noise_ids[0]
        step = 0
        for q in self.all_questions:
            if q.is_abstention:
                if not self.include_abstention:
                    continue
                # Nothing to learn: the question has no answer in its haystack, so every
                # turn is a distractor. ``hard`` marks the few the file still flags
                # has_answer (10 turns over 9 questions in the oracle split), the noise
                # that looks most like evidence.
                for turn in q.turns:
                    yield Event(step, "noise", (noise, noise, noise), text=turn.content, hard=turn.has_answer)
                    step += 1
                continue
            entity, value = vocab.entity_id(q.question_id), vocab.value_id(q.answer)
            old_answer = self.previous_answers.get(q.question_id)
            old_value = vocab.value_id(old_answer) if old_answer is not None else None
            split = supersession_split(q) if old_value is not None else 0
            seen = 0  # evidence turns of this question so far
            annotated: int | None = None  # the value id the last evidence turn carried
            for turn in q.turns:
                if turn.has_answer:
                    stated = old_value if seen < split else value
                    kind: Kind = "update" if annotated is not None and stated != annotated else "new"
                    tokens = (entity, vocab.answer, stated)
                    seen += 1
                    annotated = stated
                else:
                    kind = "noise"
                    tokens = (noise, noise, noise)
                yield Event(step, kind, tokens, None, None, None, text=turn.content)
                step += 1
            bucket: Bucket = "changed_recent" if old_answer is not None else "fresh"
            query = Query(
                step,
                entity,
                vocab.answer,
                q.answer,
                bucket,
                old_answer,
                text=q.question,
                aliases=(),
            )
            yield Evaluation(step, (query,))
            step += 1


def as_stream(
    questions: Sequence[Question],
    previous_answers: Mapping[str, str] | None = None,
    include_abstention: bool = False,
    vocab: AnswerVocab | None = None,
) -> LongMemEvalStream:
    """The questions as a ``jepa.harness.run`` stream. See ``LongMemEvalStream``.

    ``previous_answers`` maps question_id to the superseded answer of a knowledge-update
    question, which is what ``Report.stale_answer_rate`` scores against. The file does not
    carry it -- the earlier evidence session states the old value only in free text -- so
    without it a question stays in the ``fresh`` bucket and the harness reports
    ``stale_answer_rate`` and ``plasticity_changed`` as None, i.e. unmeasured. Bucketing
    knowledge-update questions ``changed_recent`` regardless, as this adapter did until
    2026-09-09, made ``stale_answer_rate`` read 0.000 for every learner including one that
    answered every superseded question with the value it should have replaced.
    """
    return LongMemEvalStream(questions, vocab=vocab, previous_answers=previous_answers, include_abstention=include_abstention)


# ----- scoring a learner on the stream -----------------------------------------------------


@dataclass
class StreamResult:
    """A learner's run over the chat-turn stream, with what each number is worth.

    ``accuracy`` pools correct/total over every question, which is the dataset's own QA
    metric. The rest are the harness's, and two of them carry conditions:

    - ``changed_acc`` and ``stale_answer_rate`` are None unless every ``changed_recent``
      question has a superseded answer in ``previous_answers``. The file does not carry
      those, so both are None by default -- unmeasured, not zero. ``n_change_points``
      says how many of the ``n_changed`` questions also got a real ``kind="update"``
      event in the token path; the rest are scorable for staleness but free for
      plasticity.
    - ``gate_precision``, ``gate_recall`` and ``noise_accept_rate`` are evidence
      retention against a per-question retrieval label, so they bound a
      retrieval-oriented store rather than measure a gate. ``contradictory_texts`` and
      ``contradictory_events`` are the size of the label's own inconsistency and belong
      next to them in anything that quotes them (``label_conflicts``).
    """

    report: Report
    accuracy: float
    n_questions: int
    n_abstention: int
    fresh_acc: float | None
    changed_acc: float | None
    stale_answer_rate: float | None
    gate_precision: float | None
    gate_recall: float | None
    noise_accept_rate: float | None
    n_changed: int
    n_change_points: int
    n_evidence: int
    n_noise: int
    contradictory_texts: int
    contradictory_events: int
    previous_covered: bool
    # What `gate_precision` measured until 2026-09-16: the informative share of the events
    # that *changed memory*. The reference learner here is ungated, so it has this and no
    # gate precision at all. Failure register **G9**.
    learn_precision: float | None = None
    learn_recall: float | None = None
    noise_write_rate: float | None = None

    def summary(self) -> dict[str, float | int | bool | None]:
        return {
            "accuracy": self.accuracy,
            "n_questions": self.n_questions,
            "n_abstention": self.n_abstention,
            "fresh_acc": self.fresh_acc,
            "changed_acc": self.changed_acc,
            "stale_answer_rate": self.stale_answer_rate,
            "gate_precision": self.gate_precision,
            "gate_recall": self.gate_recall,
            "noise_accept_rate": self.noise_accept_rate,
            "learn_precision": self.learn_precision,
            "learn_recall": self.learn_recall,
            "noise_write_rate": self.noise_write_rate,
            "n_changed": self.n_changed,
            "n_change_points": self.n_change_points,
            "n_evidence": self.n_evidence,
            "n_noise": self.n_noise,
            "contradictory_texts": self.contradictory_texts,
            "contradictory_events": self.contradictory_events,
            "previous_covered": self.previous_covered,
        }


def evaluate_stream(
    questions: Sequence[Question],
    make_learner: Callable[[AnswerVocab], Learner],
    previous_answers: Mapping[str, str] | None = None,
    include_abstention: bool = False,
    sleep_every: int | None = None,
    vocab: AnswerVocab | None = None,
) -> StreamResult:
    """Run one learner over the chat-turn stream and return the numbers with their caveats.

    ``make_learner`` is called with the stream's ``AnswerVocab`` (the reference learner
    needs it; a real one ignores it) and its result is scored through ``jepa.harness.run``.

    This is the ``babi.evaluate`` half of the template, and it exists mainly so the two
    conditional metrics cannot be read off a bare ``Report`` by accident: it returns None
    for ``stale_answer_rate`` and ``changed_acc`` whenever a ``changed_recent`` question
    lacks its superseded answer, instead of the 0.000 an unfillable denominator produces.
    """
    stream = as_stream(questions, previous_answers=previous_answers, include_abstention=include_abstention, vocab=vocab)
    report = run(stream, make_learner(stream.vocab), sleep_every)
    correct = sum(sum(cp.correct.values()) for cp in report.checkpoints)
    total = sum(sum(cp.total.values()) for cp in report.checkpoints)
    n_changed = sum(cp.total["changed_recent"] for cp in report.checkpoints)
    # Every changed_recent query must be one whose superseded answer we were given. The
    # stream guarantees that; the check is here because the metric it guards is the one
    # that reads a flattering 0.000 when it does not hold, and a caller can pass its own
    # stream shape through ``vocab``/a subclass.
    covered = n_changed == len(stream.changed_questions)
    return StreamResult(
        report=report,
        accuracy=correct / total if total else 0.0,
        n_questions=total,
        n_abstention=len(stream.abstention),
        fresh_acc=report.pooled("fresh"),
        changed_acc=report.pooled("changed_recent") if covered else None,
        stale_answer_rate=report.stale_answer_rate() if covered else None,
        gate_precision=report.gate_precision(),
        gate_recall=report.gate_recall(),
        noise_accept_rate=report.noise_accept_rate(),
        learn_precision=report.learn_precision(),
        learn_recall=report.learn_recall(),
        noise_write_rate=report.noise_write_rate(),
        n_changed=n_changed,
        n_change_points=stream.n_change_points,
        n_evidence=report.gate["accepted_informative"] + report.gate["rejected_informative"],
        n_noise=report.gate["noise_total"],
        contradictory_texts=stream.contradictory_texts,
        contradictory_events=stream.contradictory_events,
        previous_covered=covered,
    )


__all__ = [
    "ABSTENTION_SUFFIX",
    "AnswerNames",
    "AnswerVocab",
    "CallableRetriever",
    "CallableScorer",
    "DATA_DIR",
    "DATE_FORMAT",
    "DOWNLOAD_TIMEOUT_S",
    "EVIDENCE_VALUES",
    "GRANULARITIES",
    "HybridRetriever",
    "KNOWLEDGE_UPDATE",
    "KS",
    "LONGMEMEVAL_URL",
    "LexicalRetriever",
    "LongMemEvalConfig",
    "LongMemEvalStream",
    "LongMemEvalWorld",
    "NEIGHBOURS",
    "N_TEMPLATES",
    "ORACLE_ABSTENTION",
    "ORACLE_ANSWER_TURNS",
    "ORACLE_QUESTIONS",
    "ORACLE_SESSIONS",
    "ORACLE_TURNS",
    "ORACLE_TYPE_COUNTS",
    "ORDINARY_VALUES",
    "PAPER_BASELINES_SOURCE",
    "PAPER_RETRIEVAL_BASELINES",
    "QUESTION_TYPES",
    "RECORD_KEYS",
    "RecencyRetriever",
    "RetrievalResult",
    "Retriever",
    "SPLITS",
    "Scorer",
    "Session",
    "StreamResult",
    "Question",
    "TRAIN_ATTR",
    "Turn",
    "VALUE_STRIDE",
    "WorldVocab",
    "as_stream",
    "assert_no_training_leak",
    "counts",
    "evaluate_retrieval",
    "evaluate_stream",
    "evidence_and_neighbours",
    "fetch",
    "items",
    "label_conflicts",
    "load",
    "metric_keys",
    "minmax",
    "oracle_ranking",
    "parse_date",
    "parse_question",
    "question_metrics",
    "rank_by_score",
    "read",
    "relevant",
    "retrieval_metrics",
    "subsample",
    "supersession_split",
    "tokenise",
    "training_split",
]
