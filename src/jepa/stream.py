"""Synthetic streaming benchmark (milestone M0).

The benchmark is a stream of small token events describing a world of entities with
attributes. Some facts never change (stable), some are rewritten in periodic change
waves (volatile), some events are exact repeats of known facts, and some are pure noise
drawn from a separate token pool. At fixed checkpoints the stream emits queries whose
expected answer is the value the learner could have seen so far.

``hard_noise_frac`` (added 2026-09-09 for M3) turns that noise into the harder kind
``docs/plan/testing.md`` Level 3 asks for: "well-formed but never-repeated spurious
facts about entities that do not otherwise exist". Each hard-noise event is a
(entity, attribute, value) triple about a "ghost" entity that is never asserted and
never queried. It parses as a fact, so a parser cannot reject it for free; only a gate
that has learned something about the world can.

Never-repeated is load bearing, not decoration. A memory keys on (entity, attribute),
so a ghost pair drawn twice is a recurrence, and a recurrence gate would score it as a
fact rather than as noise -- the measurement would read the pool size instead of the
gate. The (ghost, attribute) pairs are therefore dealt out without replacement from a
shuffled schedule, and ``n_ghost_entities`` is sized so the schedule outlasts the run.

``recurring_noise_frac`` (added 2026-09-09 for the M3 follow-up) is the adversary that
choice leaves untested, and ``docs/log/m3-gate-result.md`` says so itself: because a
ghost fact never comes back, consolidation rejects it by counting sightings, and finding
that a recurrence rule beats never-repeating noise is close to circular. The harder case
is a *persistent false belief*: a small fixed set of (ghost, attribute, value) triples,
each stated several times across the run. It is still noise -- never asserted as a fact,
never queried, never confirmed by the world -- but counting cannot dismiss it, so it
walks into the slow store. ``Event.recurring`` marks it, and it is drawn from ghost pairs
held back from the one-shot schedule so the two kinds of hard noise never share a key.

*When* a belief is restated is part of the adversary, not decoration, and getting it
wrong hands the gate the answer. The first version of this schedule paced the r-th
statement of every belief into the r-th slice of the run and enforced a floor of half
the even spacing; that made every belief gap longer than almost every real one (measured
at ``n_steps=1200``: belief gaps min 216, median 286; real re-sighting gaps min 1,
median 101, 63% under 150), and ``RecurrenceGate(k=2, window=128)`` -- a gate already in
``jepa.gate``, with no notion of truth -- then drove belief consolidation from 1.000 to
0.000 purely because a belief's previous sighting had always fallen out of its window
while a real fact's had not. The schedule now draws the interval between two statements
of a belief from an exponential with mean ``belief_mean_gap``, which is the memoryless
shape a real fact's re-sightings have and lands on the same median here, with a start
offset drawn uniformly so a belief's story begins at a random time like a fact's. What
is still enforced is only ``belief_min_gap``, a floor an order of magnitude below the
real median: a belief stated three times in a row would be a burst that activation decay
dismisses on timing alone, and that is not the adversary either.

``query_frac`` (added 2026-09-09) is the knob ``docs/log/m3-belief-result.md`` ends by
demanding, and it exists to attack this benchmark's own result rather than to decorate
it. The only thing that separates a persistent false belief from a real fact here is
what happens after the write: the world asks about its facts and never asks about a
belief. ``gate.UnretrievedDecay`` reads exactly that -- at sleep, drop whatever nothing
has asked about since it was written -- and keeps every belief out of the slow store for
almost no cost. But "asked about" and "real" coincide in this stream *by construction*:
the generator eventually queries every asserted pair. ``query_frac`` breaks the
coincidence. A fixed random subset of the (entity, attribute) pairs, that share of them,
is all the checkpoints ever ask about; the rest are still asserted, still rewritten by
change waves, still counted and still consolidatable -- they are simply never asked for
back, which is the ordinary condition of most of what a real system stores. The subset is
drawn from a separate generator seeded by name and the questions are dropped *after* the
per-bucket sample, so the event sequence is identical at every query rate: two rates are
the same world with different questions asked of it, and at 1.0 it is the same sequence
of RNG draws the benchmark always had.

It exists to measure four things no public benchmark measures together: retention of
old facts, plasticity on new and changed facts, interference caused by change waves, and
the precision and recall of a "worth learning" gate.

Everything is deterministic given ``StreamConfig.seed`` and uses only the standard
library so it runs on the CPU-only VPS. Iterating a ``SyntheticStream`` twice replays
the identical sequence.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Iterator, Literal

Kind = Literal["new", "update", "repeat", "noise"]
Bucket = Literal["fresh", "changed_recent", "volatile_unchanged", "stable_old"]

PAD, SEP, QRY = 0, 1, 2
N_SPECIAL = 3

BUCKETS: tuple[Bucket, ...] = ("fresh", "changed_recent", "volatile_unchanged", "stable_old")
UNCHANGED_BUCKETS: tuple[Bucket, ...] = ("volatile_unchanged", "stable_old")


@dataclass(frozen=True)
class Event:
    """One stream item. ``entity``, ``attr`` and ``value`` are None for noise.

    ``hard`` marks a noise event that is a well-formed triple about a ghost entity
    (``StreamConfig.hard_noise_frac``). Its ``kind`` is still ``"noise"``, so
    ``informative`` is False and every harness metric keeps its meaning; the flag only
    lets a test or a report tell the two noise kinds apart. Its ``entity`` / ``attr`` /
    ``value`` stay None like any other noise: the ghost triple is a distractor, not a
    fact of the world, and nothing in the harness should treat it as one.

    ``recurring`` narrows that further: hard noise from the fixed belief set
    (``StreamConfig.recurring_noise_frac``), which is stated again and again instead of
    exactly once. It implies ``hard``. There are three kinds of noise in this stream and
    a report has to be able to name which one it is looking at, because they fail
    different gates: token soup fails a parser, a one-shot ghost fails a recurrence
    count, and a persistent belief fails both.
    """

    step: int
    kind: Kind
    tokens: tuple[int, ...]
    entity: int | None = None
    attr: int | None = None
    value: int | None = None
    text: str | None = None  # the sentence as written, when the stream has one
    hard: bool = False  # noise shaped like a fact (a ghost-entity triple)
    recurring: bool = False  # hard noise from the belief set, so it comes back

    @property
    def informative(self) -> bool:
        """Ground truth for the gate: only new facts and updates are worth learning."""
        return self.kind in ("new", "update")


@dataclass(frozen=True)
class Query:
    """A question and the answer that was true when it was asked.

    ``expected`` and ``previous`` are integers for the synthetic stream and strings for
    a real dataset; ``aliases`` holds the other spellings a real dataset accepts, since
    every benchmark we adopted scores an answer as correct if it matches any of them.
    ``text`` carries the question as written when there is one, so a learner that reads
    English does not have to reconstruct it from the token ids.
    """

    step: int
    entity: int
    attr: int
    expected: int | str
    bucket: Bucket
    previous: int | str | None = None  # value before the most recent change, if the pair ever changed
    text: str | None = None
    aliases: tuple[str, ...] = ()

    @property
    def tokens(self) -> tuple[int, int, int]:
        return (QRY, self.entity, self.attr)

    def matches(self, answer: int | str | None) -> bool:
        """Is ``answer`` right? Integers compare exactly; strings compare after the
        normalisation every benchmark in this space uses, and any alias counts."""
        return _same(answer, self.expected) or any(_same(answer, a) for a in self.aliases)

    def is_stale(self, answer: int | str | None) -> bool:
        return self.previous is not None and _same(answer, self.previous)


_ARTICLES = {"a", "an", "the"}


def normalise(text: str) -> str:
    """Lower-case, drop punctuation and articles, collapse whitespace.

    The convention SQuAD introduced and the knowledge-editing toolkits reuse, which is
    why our numbers can be compared with theirs at all. Kept here rather than in a
    benchmark adapter so that every adapter scores the same way.
    """
    out = "".join(" " if not (c.isalnum() or c.isspace()) else c.lower() for c in text)
    return " ".join(w for w in out.split() if w not in _ARTICLES)


def cased_words(text: str) -> list[str]:
    """``normalise(text).split()`` with the original capitalisation kept, index for index.

    The same transform minus the lower-casing, so ``cased_words(t)[i]`` is the source
    spelling of ``normalise(t).split()[i]``. Callers need this to tell a proper noun from
    an ordinary word after matching, which normalising throws away.

    Added 2026-09-10 for `templama.EvalFacts.offending_name`, where the loss was concrete:
    matching evaluation answers as bare normalised word runs made the one-word aliases
    "head" and "chair" fire on the fixed template words of "_X_ is the head of the
    government of ...", "_X_ is the head coach of ..." and "_X_ is the chair of ...",
    which deleted **100% of the P6, P286 and P488 pairs** -- three of nine relations,
    1,195 of 4,057 -- from any training world built through `templama.holdout`.
    """
    out = "".join(" " if not (c.isalnum() or c.isspace()) else c for c in text)
    return [w for w in out.split() if w.lower() not in _ARTICLES]


def _same(a, b) -> bool:
    if a is None or b is None:
        return False
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and normalise(a) == normalise(b)
    return a == b


@dataclass(frozen=True)
class Evaluation:
    """A checkpoint: the queries to answer after processing ``step``."""

    step: int
    queries: tuple[Query, ...]


@dataclass
class StreamConfig:
    n_entities: int = 40
    n_attrs: int = 4
    n_values: int = 12
    n_noise_tokens: int = 32
    n_steps: int = 2000
    volatile_frac: float = 0.5
    wave_every: int = 200
    wave_frac: float = 0.3
    eval_every: int = 100
    p_noise: float = 0.15
    p_new: float = 0.5
    p_drain: float = 0.7
    old_age: int = 200
    max_queries_per_bucket: int = 50
    noise_len: int = 3
    hard_noise_frac: float = 0.0  # share of noise events emitted as ghost-entity triples
    # Size of the ghost pool, allocated only when hard noise is on. The pool must be
    # large enough that ``n_ghost_entities * n_attrs`` (ghost, attribute) pairs outlast
    # the run's noise budget, roughly ``n_steps * p_noise * hard_noise_frac``, or hard
    # noise starts repeating and stops being the distractor Level 3 asks for: 256 x 4
    # pairs against the 300 noise events of the default 2000-step stream. The stream's
    # ``ghost_pairs_reused`` counts how often the schedule had to wrap, so a pool too
    # small to keep the promise says so instead of quietly biasing every noise number.
    n_ghost_entities: int = 256
    # Share of *hard-noise* events taken from the belief set instead of the one-shot
    # ghost schedule: 0.0 keeps the stream exactly as it was, 1.0 makes every ghost
    # triple a restatement of one of ``n_recurring_beliefs`` beliefs. Each belief is
    # stated ``recurring_repeats`` times, at intervals drawn to look like the intervals
    # between two sightings of a real fact (see ``SyntheticStream._draw_belief_gaps``),
    # and never asserted or queried as a fact.
    recurring_noise_frac: float = 0.0
    n_recurring_beliefs: int = 16
    recurring_repeats: int = 4
    # Share of the (entity, attribute) pairs the checkpoints are allowed to ask about.
    # 1.0 is the world every number before 2026-09-09 was measured on, where every
    # asserted pair is eventually queried. Below 1.0 a fixed random subset of that size
    # is chosen once per run and nothing outside it is ever queried, while everything
    # outside it is asserted and updated exactly as before: the point is a world where
    # "the system was asked about it" and "it is a real fact" stop being the same
    # statement, which is the assumption ``gate.UnretrievedDecay`` lives on
    # (``docs/log/m3-belief-result.md``). It is a property of the *world*, not of the
    # learner, so a learner cannot read it and a report has to plot against it.
    query_frac: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.n_entities, self.n_attrs, self.n_noise_tokens, self.n_steps, self.eval_every, self.wave_every) < 1:
            raise ValueError("sizes and periods must be positive")
        if self.wave_every % self.eval_every != 0:
            raise ValueError("wave_every must be a multiple of eval_every")
        if self.n_values < 2:
            raise ValueError("need at least two values so updates can change something")
        for name in ("volatile_frac", "wave_frac", "p_noise", "p_new", "p_drain", "hard_noise_frac", "recurring_noise_frac", "query_frac"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        if self.query_frac > 0 and round(self.query_frac * self.n_entities * self.n_attrs) < 1:
            # A world that means to ask about a few pairs and rounds down to none is not
            # a low query rate, it is a run with no metrics at all: every bucket would be
            # empty and every accuracy would come back None, which reads as "not measured"
            # rather than as the answer to the question the knob was turned to ask.
            raise ValueError(
                f"query_frac {self.query_frac} rounds to no asked pairs out of "
                f"{self.n_entities * self.n_attrs}: use query_frac=0.0 to mean a world that asks nothing"
            )
        if self.n_ghost_entities < 0:
            raise ValueError(f"n_ghost_entities must be non-negative, got {self.n_ghost_entities}")
        if self.hard_noise_frac > 0 and self.n_ghost_entities < 1:
            raise ValueError("hard noise needs at least one ghost entity")
        if min(self.n_recurring_beliefs, self.recurring_repeats) < 1:
            raise ValueError("n_recurring_beliefs and recurring_repeats must be positive")
        if self.recurring_noise_frac > 0:
            # A belief is a share of the *hard* noise, so asking for one without hard
            # noise is a silent no-op: the stream would emit token soup and a report
            # would say the belief world had been measured.
            if self.hard_noise_frac <= 0:
                raise ValueError("recurring_noise_frac is a share of hard noise: set hard_noise_frac > 0 as well")
            if self.n_recurring_beliefs >= self.n_ghost_entities * self.n_attrs:
                raise ValueError(
                    f"the belief set ({self.n_recurring_beliefs}) must be smaller than the ghost pool "
                    f"({self.n_ghost_entities} x {self.n_attrs} pairs): belief keys are held back from the "
                    "one-shot schedule, which still has to outlast the run"
                )


class Vocab:
    """Integer token layout: specials, then entities, attributes, values, noise.

    The last ``n_ghost_entities`` entity ids are the ghosts. They are entities as far as
    ``is_entity`` and ``parse_fact`` are concerned -- that is the point, a parser must
    not be able to reject a ghost triple -- but the stream never asserts or queries
    them, so nothing about them is ever worth learning. ``ghost_ids`` names them and
    ``real_entity_ids`` is the pool the world is built from.

    The ghosts are allocated only when ``cfg.hard_noise_frac > 0``. A stream that cannot
    emit them keeps exactly the token layout it had before hard noise existed, so every
    number recorded for the default stream still refers to the same benchmark.
    """

    def __init__(self, cfg: StreamConfig) -> None:
        start = N_SPECIAL
        n_ghost = cfg.n_ghost_entities if cfg.hard_noise_frac > 0 else 0
        self.real_entity_ids = tuple(range(start, start + cfg.n_entities))
        start += cfg.n_entities
        self.ghost_ids = tuple(range(start, start + n_ghost))
        start += n_ghost
        self.entity_ids = self.real_entity_ids + self.ghost_ids
        self.attr_ids = tuple(range(start, start + cfg.n_attrs))
        start += cfg.n_attrs
        self.value_ids = tuple(range(start, start + cfg.n_values))
        start += cfg.n_values
        self.noise_ids = tuple(range(start, start + cfg.n_noise_tokens))
        start += cfg.n_noise_tokens
        self.size = start
        self._entities = frozenset(self.entity_ids)
        self._ghosts = frozenset(self.ghost_ids)
        self._attrs = frozenset(self.attr_ids)
        self._values = frozenset(self.value_ids)
        self._noise = frozenset(self.noise_ids)

    def is_entity(self, tok: int) -> bool:
        return tok in self._entities

    def is_ghost(self, tok: int) -> bool:
        """True for an entity id the world never asserts: ground truth for a report, and
        never a signal a learner is allowed to read."""
        return tok in self._ghosts

    def is_attr(self, tok: int) -> bool:
        return tok in self._attrs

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
        if self.is_ghost(tok):
            return f"G{tok - self.ghost_ids[0]}"
        if self.is_entity(tok):
            return f"E{tok - self.entity_ids[0]}"
        if self.is_attr(tok):
            return f"A{tok - self.attr_ids[0]}"
        if self.is_value(tok):
            return f"V{tok - self.value_ids[0]}"
        if self.is_noise(tok):
            return f"N{tok - self.noise_ids[0]}"
        return f"<{tok}>"

    def render_seq(self, tokens: tuple[int, ...]) -> str:
        return " ".join(self.render(t) for t in tokens)


@dataclass
class _PairState:
    value: int
    asserted_step: int
    last_change_step: int
    volatile: bool
    previous: int | None = None


class SyntheticStream:
    """Iterate to get ``Event`` items and, at checkpoints, ``Evaluation`` items."""

    def __init__(self, cfg: StreamConfig | None = None) -> None:
        self.cfg = cfg or StreamConfig()
        self.vocab = Vocab(self.cfg)
        self.wave_steps: list[int] = []
        self.ghost_pairs_reused = 0
        # The belief set and how much of it the run actually got to say. A stream can end
        # before every belief has been stated ``recurring_repeats`` times -- a statement
        # needs a noise event to be free when it comes due, and a belief's story starts
        # at a random step -- so a report has to score against what was emitted, not
        # against what was planned.
        self.beliefs: tuple[tuple[int, int, int], ...] = ()
        self.belief_sightings = 0
        self._reset()

    def _reset(self) -> None:
        cfg, vocab = self.cfg, self.vocab
        self._rng = random.Random(cfg.seed)
        entities = list(vocab.real_entity_ids)  # ghosts are never asserted, so never volatile
        self._rng.shuffle(entities)
        n_volatile = int(round(cfg.volatile_frac * len(entities)))
        self._volatile = frozenset(entities[:n_volatile])
        pairs = [(e, a) for e in vocab.real_entity_ids for a in vocab.attr_ids]
        self._rng.shuffle(pairs)
        self._asked: frozenset[tuple[int, int]] = self._choose_asked(pairs)
        self._unasserted: list[tuple[int, int]] = pairs
        self._asserted: list[tuple[int, int]] = []
        self._state: dict[tuple[int, int], _PairState] = {}
        self._pending: deque[tuple[tuple[int, int], int]] = deque()
        self._pending_set: set[tuple[int, int]] = set()
        self._last_eval = -1
        self.wave_steps = []
        # Dealt out without replacement, so no hard-noise key is ever seen twice. Built
        # only when there are ghosts: with hard noise off this draws nothing from the
        # RNG, so the default stream replays exactly the sequence it always did.
        self._ghost_pairs: list[tuple[int, int]] = []
        self._ghost_next = 0
        self.ghost_pairs_reused = 0
        self._beliefs: list[tuple[int, int, int]] = []
        self._belief_counts: list[int] = []
        self._belief_gaps: list[list[int]] = []
        self._belief_due: list[int] = []
        self._belief_cursor = 0
        self.beliefs = ()
        self.belief_sightings = 0
        if vocab.ghost_ids:
            self._ghost_pairs = [(g, a) for g in vocab.ghost_ids for a in vocab.attr_ids]
            self._rng.shuffle(self._ghost_pairs)
            if cfg.recurring_noise_frac > 0:
                # The belief keys come off the front of the same shuffled schedule and
                # are removed from it, so a belief pair and a one-shot ghost pair can
                # never collide: without that, a one-shot ghost would occasionally
                # inherit a belief's recurrence and the "never repeated" promise the
                # rest of the hard noise makes would quietly break.
                held = self._ghost_pairs[: cfg.n_recurring_beliefs]
                del self._ghost_pairs[: cfg.n_recurring_beliefs]
                self._beliefs = [(g, a, self._rng.choice(vocab.value_ids)) for g, a in held]
                self.beliefs = tuple(self._beliefs)
                self._belief_counts = [0] * len(self._beliefs)
                self._belief_gaps = [self._draw_belief_gaps() for _ in self._beliefs]
                self._belief_due = [self._draw_belief_start(g) for g in self._belief_gaps]

    def _choose_asked(self, pairs: list[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        """The (entity, attribute) pairs this run will ever ask about: ``query_frac`` of
        them, fixed for the whole run.

        Fixed rather than resampled per checkpoint because the question being asked is
        what happens to a fact *nobody ever asks about*. Resampling would give every pair
        a retrieval eventually and would measure query latency instead of query coverage,
        which is the coincidence ``docs/log/m3-belief-result.md`` says has to be broken.

        Two details that are the difference between a knob and a confound:

        * The subset comes from its own generator, seeded from ``cfg.seed`` by name, and
          at ``query_frac`` 1.0 nothing is drawn from anything at all. Taking it from
          ``self._rng`` would shift every later draw, so turning a knob that is switched
          off would still have changed the benchmark -- and turning it *down* would change
          which facts the world asserts, which is the one thing a cost curve across query
          rates must hold still. The digests in ``tests/test_stream.py`` pin both.
        * It is not a prefix of the already-shuffled ``pairs``. ``_emit`` pops unasserted
          pairs off the end of that list, so any prefix would make "asked about" mean
          "asserted late" (or early), and the retention filter under test would be scored
          against the order the world introduces its facts in rather than against the
          query rate.
        """
        n = int(round(self.cfg.query_frac * len(pairs)))
        if n >= len(pairs):
            return frozenset(pairs)
        chooser = random.Random(f"asked-pairs:{self.cfg.seed}")
        return frozenset(chooser.sample(pairs, n))

    @property
    def asked_pairs(self) -> frozenset[tuple[int, int]]:
        """The (entity, attribute) pairs the checkpoints may ask about.

        Ground truth for a report, and never a signal a learner is allowed to read: a
        learner that knew which pairs would be queried would be told the answer to the
        question ``query_frac`` exists to ask. Everything not in here is still asserted,
        still rewritten by change waves and still consolidatable, so the difference
        between this set and the asserted pairs is exactly the part of the world a
        retrieval-based rule is blind to.
        """
        return self._asked

    def __iter__(self) -> Iterator[Event | Evaluation]:
        self._reset()
        cfg = self.cfg
        for step in range(cfg.n_steps):
            if step > 0 and step % cfg.wave_every == 0:
                self._schedule_wave(step)
            yield self._emit(step)
            if (step + 1) % cfg.eval_every == 0:
                yield Evaluation(step, tuple(self._queries(step)))
                self._last_eval = step

    def _schedule_wave(self, step: int) -> None:
        rng, cfg, vocab = self._rng, self.cfg, self.vocab
        candidates = [p for p in self._asserted if self._state[p].volatile and p not in self._pending_set]
        k = int(round(cfg.wave_frac * len(candidates)))
        for pair in rng.sample(candidates, k):
            current = self._state[pair].value
            new_value = rng.choice([v for v in vocab.value_ids if v != current])
            self._pending.append((pair, new_value))
            self._pending_set.add(pair)
        self.wave_steps.append(step)

    def _next_ghost_pair(self) -> tuple[int, int]:
        """The next unused (ghost, attribute) pair.

        Without replacement, because a repeated pair is a repeated memory key and would
        hand a recurrence gate a signal the distractor is not supposed to carry. If the
        schedule runs out the stream reshuffles and counts the wrap in
        ``ghost_pairs_reused`` rather than failing: the run stays valid, but the count
        says the pool was too small for the noise budget and the numbers should not be
        read as "never repeated".
        """
        if self._ghost_next >= len(self._ghost_pairs):
            self._rng.shuffle(self._ghost_pairs)
            self._ghost_next = 0
            self.ghost_pairs_reused += 1
        pair = self._ghost_pairs[self._ghost_next]
        self._ghost_next += 1
        return pair

    @property
    def belief_mean_gap(self) -> int:
        """Mean interval the schedule aims for between two statements of one belief.

        Half the even spacing, ``n_steps / (2 * recurring_repeats)``, so a belief's whole
        story occupies about half the run on average and there is room for the tail of
        the exponential the intervals are drawn from. At the default size of the M3 runs
        (1200 steps, four statements) that is a mean of 150 and a median of 104 steps,
        against a measured median of 101 between two sightings of a *real* fact -- which
        is the number this has to land on, and which ``tests/test_stream.py`` compares
        the two distributions on rather than taking on trust.
        """
        return max(1, self.cfg.n_steps // (2 * self.cfg.recurring_repeats))

    @property
    def belief_min_gap(self) -> int:
        """Fewest steps the schedule ever leaves between two statements of one belief.

        One percent of the run. It exists only to rule out the degenerate case -- a
        belief stated three times in a row is a burst, which activation decay and any
        windowed recurrence count dismiss on timing alone, and that is not the adversary
        being built. It is deliberately an order of magnitude below both
        ``belief_mean_gap`` and the median interval between two sightings of a real fact,
        because a floor anywhere near those would be the leak it used to be: with the old
        floor of half the even spacing, *every* belief gap was longer than *almost every*
        real one and a windowed recurrence gate separated the two on pacing alone.
        """
        return max(1, self.cfg.n_steps // 100)

    def _draw_belief_gaps(self) -> list[int]:
        """Intervals between the statements of one belief: ``recurring_repeats - 1`` of
        them, exponential with mean ``belief_mean_gap``, floored at ``belief_min_gap``.

        Exponential because that is the shape a real fact's re-sightings have: a repeat
        event picks uniformly among the asserted pairs, so the wait for the next sighting
        of any one pair is memoryless. Anything with a hard floor near its own mean --
        the even slices this used to use -- is instead a timing fingerprint a gate can
        read without knowing anything about truth.

        The draw is repeated until the belief's statements fit inside the run, so "the
        stream was long enough" is a property of the schedule rather than luck; the
        fallback after 50 tries is the minimum-gap schedule, and if even that does not
        fit the run simply ends with the belief stated fewer times, which
        ``belief_counts`` reports.
        """
        cfg, mean, floor = self.cfg, self.belief_mean_gap, self.belief_min_gap
        n = cfg.recurring_repeats - 1
        for _ in range(50):
            gaps = [max(floor, int(self._rng.expovariate(1.0 / mean))) for _ in range(n)]
            if sum(gaps) < cfg.n_steps:
                return gaps
        return [floor] * n

    def _draw_belief_start(self, gaps: list[int]) -> int:
        """Step of a belief's first statement: uniform over the room its story leaves.

        A real fact is first asserted at a random point in the run and then repeated, so
        a belief whose story always started at step 0 would be distinguishable by when it
        appeared rather than by what it is."""
        room = self.cfg.n_steps - sum(gaps)
        return self._rng.randrange(room) if room > 1 else 0

    def _next_belief(self, step: int) -> int:
        """Index of the belief to restate now, or -1 if none is due.

        Round robin from a rotating cursor over the beliefs that are due (their drawn
        interval since their last statement has elapsed) and that have not already been
        stated ``recurring_repeats`` times. Three parts, each doing one job: the cursor
        spreads the *set* out, so the beliefs take turns instead of one being hammered
        while the others wait; the drawn intervals make each belief look, in time, like a
        fact that keeps being mentioned; and the count bounds it, so a belief stays a
        small false story and is not simply stated as often as a real fact is repeated.

        The interval is measured from the statement that actually happened, not from the
        one that was planned, so a statement delayed because no noise event was free does
        not compress the next gap. A statement that comes due when no noise event is free
        is not held over -- the run may end with some beliefs stated fewer than
        ``recurring_repeats`` times, which is why ``belief_sightings``, ``belief_counts``
        and ``emitted_beliefs`` report what actually happened.
        """
        n = len(self._beliefs)
        for offset in range(n):
            i = (self._belief_cursor + offset) % n
            if self._belief_counts[i] >= self.cfg.recurring_repeats or step < self._belief_due[i]:
                continue
            self._belief_cursor = (i + 1) % n
            gaps = self._belief_gaps[i]
            seen = self._belief_counts[i]
            self._belief_counts[i] = seen + 1
            self._belief_due[i] = step + (gaps[seen] if seen < len(gaps) else 0)
            self.belief_sightings += 1
            return i
        return -1

    @property
    def belief_counts(self) -> tuple[int, ...]:
        """How many times each of ``beliefs`` was actually stated.

        A belief stated fewer than a learner's ``min_count`` times cannot be consolidated
        by anything, gate or no gate, so a report that scores "beliefs that reached the
        slow store" against beliefs the run barely stated is scoring the world's budget
        and calling it the gate's work (``scripts/run_m3_gate.py``).
        """
        return tuple(self._belief_counts)

    @property
    def emitted_beliefs(self) -> tuple[tuple[int, int, int], ...]:
        """The beliefs the run actually stated at least once: the denominator any
        "how many beliefs got in" number has to use."""
        return tuple(b for b, n in zip(self.beliefs, self._belief_counts) if n > 0)

    def _emit(self, step: int) -> Event:
        rng, cfg, vocab = self._rng, self.cfg, self.vocab
        if self._pending and rng.random() < cfg.p_drain:
            pair, new_value = self._pending.popleft()
            self._pending_set.discard(pair)
            st = self._state[pair]
            st.previous = st.value
            st.value = new_value
            st.last_change_step = step
            return Event(step, "update", (pair[0], pair[1], new_value), pair[0], pair[1], new_value)
        if rng.random() < cfg.p_noise:
            if self._ghost_pairs and rng.random() < cfg.hard_noise_frac:
                # Hard noise: a syntactically perfect fact about an entity the world
                # never asserts and never asks about. ``parse_fact`` accepts it, so the
                # only thing that separates it from a real new fact is what happens
                # later -- it is never confirmed, updated or queried.
                if self._beliefs and rng.random() < cfg.recurring_noise_frac:
                    # A persistent false belief: same triple, stated again, spread out.
                    # ``self._beliefs`` is empty unless recurring noise was asked for, so
                    # this draws nothing from the RNG on a stream that has none and the
                    # old sequences replay byte for byte. When no belief is due the event
                    # falls through to a one-shot ghost rather than being wasted.
                    i = self._next_belief(step)
                    if i >= 0:
                        ghost, attr, value = self._beliefs[i]
                        return Event(step, "noise", (ghost, attr, value), hard=True, recurring=True)
                ghost, attr = self._next_ghost_pair()
                value = rng.choice(vocab.value_ids)
                return Event(step, "noise", (ghost, attr, value), hard=True)
            toks = tuple(rng.choice(vocab.noise_ids) for _ in range(cfg.noise_len))
            return Event(step, "noise", toks)
        if self._unasserted and (not self._asserted or rng.random() < cfg.p_new):
            pair = self._unasserted.pop()
            value = rng.choice(vocab.value_ids)
            self._state[pair] = _PairState(value, step, step, pair[0] in self._volatile)
            self._asserted.append(pair)
            return Event(step, "new", (pair[0], pair[1], value), pair[0], pair[1], value)
        pair = rng.choice(self._asserted)
        st = self._state[pair]
        return Event(step, "repeat", (pair[0], pair[1], st.value), pair[0], pair[1], st.value)

    def _queries(self, step: int) -> list[Query]:
        """Bucket every asserted pair relative to the previous checkpoint and sample."""
        rng, cfg = self._rng, self.cfg
        prev = self._last_eval
        buckets: dict[Bucket, list[Query]] = {b: [] for b in BUCKETS}
        for (e, a), st in self._state.items():
            if st.asserted_step > prev:
                bucket: Bucket = "fresh"
            elif st.last_change_step > prev:
                bucket = "changed_recent"
            elif st.volatile:
                bucket = "volatile_unchanged"
            elif st.asserted_step <= step - cfg.old_age:
                bucket = "stable_old"
            else:
                continue
            buckets[bucket].append(Query(step, e, a, st.value, bucket, st.previous))
        out: list[Query] = []
        for bucket in BUCKETS:
            qs = buckets[bucket]
            if len(qs) > cfg.max_queries_per_bucket:
                qs = rng.sample(qs, cfg.max_queries_per_bucket)
            # ``query_frac`` deletes the questions about the pairs this world never asks
            # about, and does it *after* the per-bucket sample rather than before it. The
            # order is the whole design. Filtering first would shrink the population the
            # cap samples from, which changes how many draws ``rng.sample`` takes, which
            # shifts every event that follows: two query rates would then be two different
            # worlds and a cost curve across them would be comparing streams, not filters.
            # This way the event sequence is *identical* at every query rate -- same facts,
            # same waves, same noise, same order -- and an asked pair is queried exactly as
            # often as it would have been at 1.0. All that changes is that the questions
            # about the rest are gone. The price is fewer questions in total, so a low rate
            # measures the same world with a smaller sample; that is the honest shape of a
            # world that asks about less, not an artefact to correct for.
            out.extend(q for q in qs if (q.entity, q.attr) in self._asked)
        return out
