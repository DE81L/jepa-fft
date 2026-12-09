"""The "worth learning" gate (milestone M3), numpy only.

The two-stage memory writes anything that is not a near-duplicate of something it
already holds. On the synthetic stream that costs precision; on BABILong it means half
the PG-19 prose ends up in the buffer (``docs/log/2026-09-08.md``). A gate sits in front
of the write and answers one question per event: is this worth storing?

Every gate here is deliberately narrow, and every docstring says which signal it uses
and what it structurally cannot see, because the interesting result is which signal is
enough for which kind of distractor:

    AcceptAll             nothing: the baseline the others are read against
    SurpriseGate          the nearest stored key and its value (novelty / change)
    RecurrenceGate        how often this candidate has been seen (time, not content)
    DensityGate           how typical the key is for what has already been stored
    LearningProgressGate  what the write does to answers the store already gets right
    AndGate / OrGate      combinations, so the signals can be added up and measured
    ConfirmedCut          none of its own: it wraps one of the above, keeps its ranking,
                          and supplies the *threshold* the others have no way to choose,
                          from the candidates the world later came back to

``UnretrievedDecay`` is in this module but is not one of them: it is a *retention*
filter, consulted at sleep rather than at the write, because the signal it uses (nobody
has asked about this key since it was written) does not exist yet when the write happens. It is here because
``docs/log/m3-gate-result.md`` names the adversary no write-time gate can separate from a
fact -- a persistent false belief, stated several times, which a recurrence count cannot
dismiss -- and because keeping the answer to that in the same file as the gates that fail
on it is the point.

A gate is duck-typed: anything with ``decide(ctx) -> bool`` works, and
``observe_result(ctx, accepted)`` is optional. ``Gate`` is the base class that supplies
both from a single continuous ``score(ctx)``, because the Level 1 test in
``docs/plan/testing.md`` scores gate calibration as AUROC against the event's
``informative`` label, and an AUROC needs a score, not a decision.

Numpy only, no torch: this runs on the CPU-only VPS and inside the pure-Python test
suite. Everything with state is deterministic given its ``seed``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from .stream import Event


@runtime_checkable
class TentativeStore(Protocol):
    """A store a gate can experiment on: write, look, undo.

    ``LearningProgressGate`` is the reason this exists. ``write`` returns an opaque
    token that ``undo`` puts back, so the gate can measure what a write would do
    without committing to it. ``jepa.twostage.BufferStore`` is the implementation over
    the two-stage memory's fast buffer.
    """

    def read(self, key: np.ndarray) -> int | None: ...

    def write(self, key: np.ndarray, value: int) -> object: ...

    def undo(self, token: object) -> None: ...


@dataclass(frozen=True, eq=False)
class GateContext:
    """Everything a gate is allowed to know about one candidate write.

    Note what is *not* here: the event's ``kind``, the query stream, and any notion of
    which entities the world considers real. ``event`` carries ``kind`` for the harness
    and for reports; a gate that reads it is cheating and its numbers are meaningless.

    ``nearest_sim`` and ``nearest_value`` describe the store's closest entry (None when
    the store is empty), ``is_known`` is the store's own verdict that it already holds
    this key with this value, ``slots`` carries extra vectors when the key provider has
    them (a value slot next to a topic slot, say), and ``store`` is the handle a gate
    needs to try a write out.

    ``eq=False``: the key is a numpy array, so a generated ``__eq__`` would return an
    array and blow up in a boolean context.
    """

    event: Event
    key: np.ndarray
    step: int
    nearest_sim: float | None = None
    nearest_value: int | None = None
    is_known: bool = False
    slots: Mapping[str, np.ndarray] | None = None
    store: TentativeStore | None = None

    @property
    def value(self) -> int | None:
        """The value this event would write (the third token), or None if it is not a
        three-token event."""
        return self.event.tokens[2] if len(self.event.tokens) == 3 else None


class Gate:
    """Base class: a decision, a score, and an optional look at the outcome.

    ``score(ctx)`` is the continuous form of the decision, so a caller can rank
    candidates without deciding. It must not change the *gate's* state: two calls in a
    row return the same number and neither moves what the gate has learned. It may still
    touch ``ctx.store``, because for ``LearningProgressGate`` the measurement *is* a
    write followed by an undo; the store is left as it was found. ``decide(ctx)`` is the
    decision and may change the gate's state; it always leaves the score it used in
    ``last_score``, which is how ``gate_scores`` collects an AUROC from a live run
    without paying for the score twice. ``observe_result(ctx, accepted)`` is called after
    the store has acted, so a gate that models what is stored (``DensityGate``) learns
    from writes that actually happened rather than from votes it cast.

    ``accept_at`` is the threshold on the score; subclasses set it so that
    ``score >= accept_at`` is exactly the decision. ``ConfirmedCut`` is the one deliberate
    exception and says why in its own ``decide``: its threshold moves during a run, and
    keeping ``accept_at`` in step with it would make the score a combination logs a
    non-stationary transform of the ranking it exists to preserve.
    """

    name = "gate"
    accept_at: float = 0.0
    last_score: float = 0.0

    def score(self, ctx: GateContext) -> float:
        raise NotImplementedError

    def decide(self, ctx: GateContext) -> bool:
        self.last_score = float(self.score(ctx))
        return self.last_score >= self.accept_at

    def observe_result(self, ctx: GateContext, accepted: bool) -> None:
        return None

    def reset(self) -> None:
        """Forget everything learned from the stream (not the configuration)."""
        return None

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}({self.name})"


class AcceptAll(Gate):
    """Write everything: the two-stage memory's behaviour before this module existed.

    Signal used: none. Cannot see: anything at all. Its score is constant, so its AUROC
    against the informative label is exactly 0.5, and that is the point -- it is the
    reference row every other gate is read against, on every metric.
    """

    name = "accept_all"

    def score(self, ctx: GateContext) -> float:
        return 1.0

    def decide(self, ctx: GateContext) -> bool:
        self.last_score = 1.0
        return True


class SurpriseGate(Gate):
    """Accept the novel and the changed, reject the exact repeat.

    Signal used: the nearest stored key, its similarity and its value. This is exactly
    what ``TwoStageLearner.observe`` already did implicitly, made explicit so it can be
    measured next to the others.

    Cannot see: whether a novel thing is worth having. Every distractor that is not a
    duplicate of something stored is, to this gate, news -- which is why noise
    acceptance on the synthetic stream is 1.0 and why half of BABILong's prose gets in.
    """

    def __init__(self, sim_threshold: float = 0.9, novel_ok: bool = True) -> None:
        self.sim_threshold = sim_threshold
        self.novel_ok = novel_ok
        self.name = f"surprise(sim>={sim_threshold:g}{'' if novel_ok else ',no-novel'})"

    def score(self, ctx: GateContext) -> float:
        sim = ctx.nearest_sim
        near = sim is not None and sim >= self.sim_threshold
        if ctx.is_known or (near and ctx.nearest_value == ctx.value):
            return -1.0  # exact repeat: nothing to write
        if near:
            return 2.0  # same key, other value: a change, the most informative case
        if not self.novel_ok:
            return -1.0
        # Novel: the further from anything stored, the more surprising. Bounded in
        # (0, 1] so a novel key always outranks a repeat and never outranks a change.
        return 1.0 - max(min(sim if sim is not None else 0.0, 1.0), 0.0)


class RecurrenceGate(Gate):
    """Accept a candidate the ``k``-th time it is seen, and never before.

    Signal used: time, not content. A small side buffer of candidates (key and value)
    with a sighting count; the buffer is the gate's own, so nothing is written to the
    memory until the count reaches ``k``. Noise that never recurs is never written,
    which is the whole idea, and it needs no model of what noise looks like.

    Cost, and it is not small: a fact is learned on its second sighting instead of its
    first, so ``plasticity_new`` falls; and the accepted event is the *repeat*, which
    the benchmark labels uninformative, so ``gate_precision`` is charged for every fact
    it learns this way. Both numbers are reported rather than hidden -- the trade-off is
    the finding.

    Cannot see: content. A distractor that recurs (prose repeated across rows, a ghost
    triple drawn twice from a small pool, a persistent false belief) is accepted like any
    fact.

    ``window`` bounds the side buffer to the most recent candidates; None keeps them
    all, which is what the synthetic stream's few thousand steps can afford. It is worth
    being precise about what a window is and is not, because it looked briefly like an
    answer to the belief world: bounding the buffer turns this gate into "seen twice
    *recently*", which rejects anything whose sightings are further apart than the window
    is wide. That is a statement about pacing, not about truth. It defeated the first
    version of ``stream.recurring_noise_frac`` only because that schedule paced beliefs
    further apart than the world repeats its own facts; against the matched schedule the
    stream uses now, ``window=128`` lets 0.88 to 0.94 of beliefs into the slow store, and
    the tighter ``window=64`` that halves that also halves ``consol_recall`` on real
    facts (0.98 to 0.49). Beliefs and facts leave through the same door and at the same
    rate, which is the finding, and ``tests/test_gate.py`` pins it.
    """

    def __init__(self, k: int = 2, window: int | None = None, sim_threshold: float = 0.9) -> None:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if window is not None and window < 1:
            raise ValueError(f"window must be positive or None, got {window}")
        self.k = k
        self.window = window
        self.sim_threshold = sim_threshold
        self.name = f"recurrence(k={k},sim>={sim_threshold:g}" + (f",window={window})" if window else ")")
        self.accept_at = 1.0
        self.reset()

    def reset(self) -> None:
        self._keys: list[np.ndarray] = []
        self._values: list[int | None] = []
        self._counts: list[int] = []
        self._matrix: np.ndarray | None = None

    def _find(self, ctx: GateContext) -> int:
        """Index of a stored candidate with the same value and a near key, else -1."""
        if not self._keys:
            return -1
        if self._matrix is None or len(self._matrix) != len(self._keys):
            self._matrix = np.stack(self._keys)
        sims = self._matrix @ ctx.key
        same = np.array([v == ctx.value for v in self._values])
        sims = np.where(same, sims, -np.inf)
        i = int(np.argmax(sims))
        return i if sims[i] >= self.sim_threshold else -1

    def _sightings(self, ctx: GateContext) -> int:
        i = self._find(ctx)
        return (self._counts[i] + 1) if i >= 0 else 1

    def score(self, ctx: GateContext) -> float:
        """Sightings including this one, in units of ``k``: 1.0 is the acceptance point."""
        return self._sightings(ctx) / self.k

    def decide(self, ctx: GateContext) -> bool:
        i = self._find(ctx)
        if i >= 0:
            self._counts[i] += 1
            count = self._counts[i]
        else:
            self._keys.append(np.asarray(ctx.key, dtype=float))
            self._values.append(ctx.value)
            self._counts.append(1)
            self._matrix = None
            count = 1
            if self.window is not None and len(self._keys) > self.window:
                del self._keys[0], self._values[0], self._counts[0]
                self._matrix = None
        self.last_score = count / self.k
        return count >= self.k


class DensityGate(Gate):
    """Accept what looks like the things already stored: a typicality test.

    Signal used: the key's mean cosine to its ``k`` nearest *accepted* keys, compared
    with a running quantile of that same statistic over the candidates it has seen.
    That is a one-class model of the memory's own manifold, learned online, with no
    labels and no parser. On BABILong, fact sentences cluster and PG-19 prose does not,
    so this is the gate with something to say about prose.

    Three decisions worth stating, because the first two were wrong in the obvious
    version and the third is what makes this a gate rather than a knob:

    * The ring holds accepted keys (that is the manifold), but the statistic is
      collected for every candidate, accepted or not. Collecting it from accepted keys
      only is a ratchet: raising the bar removes the low scores, which raises the bar.
    * A candidate the store already holds with the same value (``ctx.is_known``) is a
      rehearsal: it adds no key to the manifold and no sample to the statistic. Counting
      rehearsals would drown the statistic in exact matches (typicality 1.0) and push
      the threshold above everything a first sighting can score.
    * ``quantile=None`` (the default) finds the threshold instead of being told it. A
      fixed quantile is a rate knob -- it rejects roughly that share of candidates -- so
      it has to be set to the share of distractors, which is exactly the thing nobody
      knows in advance and which changes between worlds (0% of a BABILong 0k row is
      prose, 97% of an 8k row is). Instead, two-means over the collected statistic looks
      for two clusters and puts the threshold between them, and refuses to split at all
      unless the split is convincing (see ``separation``). On a stream with no
      distractors it finds nothing and accepts everything, which is the right answer.
      A float for ``quantile`` keeps the old fixed-rate behaviour for comparison.

    ``sim_threshold`` is an absolute floor under the learned threshold, for a key space
    where a mean cosine below some value is nonsense whatever the quantile says.

    Cannot see: recurrence, and truth. When the distractor is drawn from the same
    distribution as a fact -- a random fingerprint for a ghost entity in the symbolic
    stream -- there is nothing to separate, by construction, and this gate is expected
    to fail there.

    State: a ring of the last ``ring`` accepted keys and a sliding window of the last
    ``stat_window`` statistics, so memory is bounded and the run is reproducible without
    sampling. The window is deliberately not a lifetime reservoir: while the manifold is
    filling, *everything* scores low, and keeping those early numbers forever smears the
    fact cluster across the distractor cluster and hides the split. Until ``warmup``
    statistics have been collected it accepts everything: with no manifold there is no
    typicality, and rejecting early would starve the model that makes it work. Because
    the window saturates at ``stat_window``, a ``warmup`` above it could never end, so
    the constructor refuses that combination instead of quietly becoming an accept-all.
    """

    def __init__(
        self,
        k: int = 8,
        quantile: float | None = None,
        warmup: int = 50,
        sim_threshold: float = 0.0,
        ring: int = 2000,
        stat_window: int = 256,
        separation: float = 3.0,
        min_cluster: float = 0.05,
        refresh: int = 8,
        seed: int = 0,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if quantile is not None and not 0.0 <= quantile <= 1.0:
            raise ValueError(f"quantile must be in [0, 1] or None, got {quantile}")
        if min(ring, stat_window, refresh) < 1:
            raise ValueError("ring, stat_window and refresh must be positive")
        if warmup < 0:
            raise ValueError(f"warmup must be non-negative, got {warmup}")
        if warmup > stat_window:
            # The statistic is a sliding window, so its length saturates at stat_window:
            # a longer warmup can never end and the gate would silently accept forever,
            # reading as "there is no density signal in this world".
            raise ValueError(f"warmup ({warmup}) cannot exceed stat_window ({stat_window}): the warmup would never end")
        self.k = k
        self.quantile = quantile
        self.warmup = warmup
        self.sim_threshold = sim_threshold
        self.ring_size = ring
        self.stat_window = stat_window
        self.separation = separation
        self.min_cluster = min_cluster
        self.refresh = refresh
        self.seed = seed  # accepted for uniformity with the other gates; nothing here samples
        self.name = f"density(k={k},q={'auto' if quantile is None else f'{quantile:g}'},warmup={warmup})"
        self.reset()

    def reset(self) -> None:
        self._ring: deque[np.ndarray] = deque(maxlen=self.ring_size)
        self._matrix: np.ndarray | None = None
        self._stats: deque[float] = deque(maxlen=self.stat_window)
        self._n_stats = 0  # statistics ever collected, for the refresh schedule
        self._threshold: float | None = None
        self._threshold_at = -1  # value of _n_stats when the threshold was last computed

    def typicality(self, key: np.ndarray) -> float:
        """Mean cosine to the ``k`` nearest accepted keys; 1.0 when nothing is stored."""
        if not self._ring:
            return 1.0
        if self._matrix is None or len(self._matrix) != len(self._ring):
            self._matrix = np.stack(self._ring)
        sims = self._matrix @ key
        k = min(self.k, len(sims))
        top = np.partition(sims, -k)[-k:]
        return float(top.mean())

    def split(self) -> float | None:
        """Two-means over the collected statistic; the boundary between the clusters, or
        None when the sample is not convincingly two things.

        The boundary is the point equally many within-cluster standard deviations from
        each centroid, which is where two Gaussians of unequal width cross: a tight
        distractor cluster under a broad fact cluster puts the line close to the
        distractors, and the midpoint would have given away the gap.

        Lloyd's algorithm in one dimension, started at the extremes, then two guards:
        each cluster must hold at least ``min_cluster`` of the sample, and the centroids
        must be at least ``separation`` times the mean within-cluster spread apart.
        The second guard is the one that matters: splitting a single Gaussian at its
        mean already gives centroids 1.6 sigma apart with half-normal spreads of 0.6
        sigma, a ratio of 2.7, so the default of 3.0 refuses that and asks for a real
        gap. Without it the gate would invent a distractor cluster in a stream that has
        none and throw away half of every world's facts.
        """
        x = np.sort(np.asarray(self._stats, dtype=float))
        n = x.size
        if n < max(8, self.warmup) or x[-1] - x[0] < 1e-9:
            return None
        lo, hi = float(x[0]), float(x[-1])
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            left, right = x[x <= mid], x[x > mid]
            if left.size == 0 or right.size == 0:
                return None
            new_lo, new_hi = float(left.mean()), float(right.mean())
            if abs(new_lo - lo) < 1e-9 and abs(new_hi - hi) < 1e-9:
                break
            lo, hi = new_lo, new_hi
        mid = 0.5 * (lo + hi)
        left, right = x[x <= mid], x[x > mid]
        if min(left.size, right.size) < self.min_cluster * n:
            return None
        s_lo, s_hi = float(left.std()), float(right.std())
        if hi - lo < self.separation * 0.5 * (s_lo + s_hi):
            return None
        if s_lo + s_hi <= 0.0:
            return mid
        return lo + (hi - lo) * s_lo / (s_lo + s_hi)

    def threshold(self) -> float | None:
        """The current acceptance threshold, or None while there is nothing to say.

        Read-only, so ``score`` can be read-only: the learned split is recomputed in
        ``observe_result``, which is where this gate is allowed to move, and at most
        every ``refresh`` statistics, since the split is the only part of this gate that
        is not O(ring).
        """
        if len(self._stats) < self.warmup:
            return None
        if self.quantile is not None:
            return max(float(np.quantile(self._stats, self.quantile)), self.sim_threshold)
        if self._threshold is None:
            return None
        return max(self._threshold, self.sim_threshold)

    def _refresh_threshold(self) -> None:
        """Recompute the learned split if ``refresh`` statistics have arrived since the
        last one. Called from ``observe_result`` only."""
        if self.quantile is None and len(self._stats) >= self.warmup and self._n_stats - self._threshold_at >= self.refresh:
            self._threshold, self._threshold_at = self.split(), self._n_stats

    def score(self, ctx: GateContext) -> float:
        """Typicality minus the current threshold: zero is exactly the decision point.

        When there is no threshold -- still in warmup, or the statistic is not
        convincingly two clusters -- it stands in as -1, the lowest a cosine can be, so
        everything is accepted and the scores are still ranked by typicality instead of
        collapsing to a constant. Accepting is the right default: with no model of the
        world, refusing to learn is the more expensive mistake.
        """
        thr = self.threshold()
        return self.typicality(np.asarray(ctx.key, dtype=float)) - (-1.0 if thr is None else thr)

    def observe_result(self, ctx: GateContext, accepted: bool) -> None:
        """Learn the manifold from what was actually stored, not from what was voted for.

        A rehearsal of something already held changes neither the ring nor the quantile,
        for the reason in the class docstring.
        """
        if ctx.is_known:
            return
        key = np.asarray(ctx.key, dtype=float)
        stat = self.typicality(key)
        if accepted:
            self._ring.append(key)
            self._matrix = None
        self._n_stats += 1
        self._stats.append(stat)
        self._refresh_threshold()


class LearningProgressGate(Gate):
    """The plan's own design: write it, look at what the memory can still answer, and
    keep the write only if nothing got worse.

    Signal used: the store's own answers. A probe set of (key, value) pairs the store
    currently gets right is kept. On a candidate: write it tentatively, re-read the
    probes, undo. Keep the write when probe accuracy fell by at most ``tolerance`` *and*
    the candidate itself is now answered correctly (a write that does not even take is
    not progress). No notion of form, no parser, no key-space assumption: the only gate
    here that transfers unchanged to any encoder.

    Cost: one probe pass (``probe_size`` reads) plus a write and an undo for every
    event, and a store that can undo a write (``ctx.store``, see ``TentativeStore``).
    That is the most expensive gate in this module by a wide margin.

    Cannot see: relevance. On a non-parametric store a novel key disturbs no neighbour,
    so probe accuracy never moves and everything novel is accepted, noise included. Its
    signal is interference, which is why it belongs in front of a parametric slow store
    (the delta-rule matrix) rather than in front of a nearest-neighbour buffer.
    """

    def __init__(self, probe_size: int = 32, tolerance: float = 0.0, seed: int = 0) -> None:
        if probe_size < 1:
            raise ValueError(f"probe_size must be at least 1, got {probe_size}")
        if tolerance < 0.0:
            raise ValueError(f"tolerance must be non-negative, got {tolerance}")
        self.probe_size = probe_size
        self.tolerance = tolerance
        self.seed = seed
        self.accept_at = -tolerance
        self.name = f"progress(probes={probe_size},tol={tolerance:g})"
        self.reset()

    def reset(self) -> None:
        self._probe_keys: list[np.ndarray] = []
        self._probe_values: list[int] = []
        self._last_correct: list[bool] = []
        self._rng = np.random.default_rng(self.seed)

    def _probe_accuracy(self, store: TentativeStore) -> tuple[float, list[bool]]:
        if not self._probe_keys:
            return 1.0, []
        correct = [store.read(k) == v for k, v in zip(self._probe_keys, self._probe_values)]
        return sum(correct) / len(correct), correct

    def _measure(self, ctx: GateContext) -> tuple[float, list[bool]]:
        """Write the candidate, re-read the probes, undo, and report what moved.

        Returns the change in probe accuracy -- or -2.0 if the write does not take at
        all, which is below any tolerance since accuracy can only move within [-1, 1] --
        together with which probes were right *before* the write.
        """
        store = ctx.store
        if store is None:
            raise ValueError("LearningProgressGate needs a store it can write to and undo: GateContext.store is None")
        before, correct = self._probe_accuracy(store)
        token = store.write(np.asarray(ctx.key, dtype=float), ctx.value)
        try:
            after, _ = self._probe_accuracy(store)
            answered = store.read(ctx.key) == ctx.value
        finally:
            store.undo(token)
        return ((after - before) if answered else -2.0), correct

    def score(self, ctx: GateContext) -> float:
        """The measurement, without deciding.

        Read-only with respect to the gate's own state: ranking a candidate must not
        prune the probe set, or a ranking call followed by a decision on a *different*
        candidate would drop probes on the strength of a measurement that was never
        acted on. It does write to the store and undo the write, which is the
        measurement itself and is what ``Gate.score`` allows.
        """
        return self._measure(ctx)[0]

    def decide(self, ctx: GateContext) -> bool:
        """Decide, and remember which probes were right, since ``observe_result`` prunes
        the probe set from exactly this pass."""
        delta, correct = self._measure(ctx)
        self._last_correct = correct
        self.last_score = float(delta)
        return self.last_score >= self.accept_at

    def observe_result(self, ctx: GateContext, accepted: bool) -> None:
        """Keep the probe set honest: drop the pairs the last pass got wrong (the store
        has moved on from them) and add the pair just written."""
        if self._last_correct and len(self._last_correct) == len(self._probe_keys):
            keep = [i for i, ok in enumerate(self._last_correct) if ok]
            self._probe_keys = [self._probe_keys[i] for i in keep]
            self._probe_values = [self._probe_values[i] for i in keep]
        self._last_correct = []
        if not accepted or ctx.value is None:
            return
        key = np.asarray(ctx.key, dtype=float)
        if len(self._probe_keys) < self.probe_size:
            self._probe_keys.append(key)
            self._probe_values.append(int(ctx.value))
        else:
            j = int(self._rng.integers(self.probe_size))
            self._probe_keys[j] = key
            self._probe_values[j] = int(ctx.value)


class _Combination(Gate):
    """Shared machinery for AndGate and OrGate.

    Every sub-gate's ``decide`` is called for every candidate, with no short circuit: a
    stateful gate that stopped seeing candidates because a cheaper gate voted first
    would silently become a different gate. The combined score is the sub-gates'
    smallest (And) or largest (Or) *margin*, ``score - accept_at``, so it is zero
    exactly where the combined decision flips even though the sub-scores are on
    different scales. It ranks; it is not calibrated.
    """

    _join = "?"

    def __init__(self, *gates: Gate) -> None:
        if not gates:
            raise ValueError("a combination needs at least one gate")
        self.gates = gates
        self.name = f"{self._join}(" + ",".join(g.name for g in gates) + ")"

    def _margins(self, ctx: GateContext) -> list[float]:
        return [float(g.score(ctx)) - g.accept_at for g in self.gates]

    def observe_result(self, ctx: GateContext, accepted: bool) -> None:
        for g in self.gates:
            g.observe_result(ctx, accepted)

    def reset(self) -> None:
        for g in self.gates:
            g.reset()


class AndGate(_Combination):
    """Accept only when every sub-gate accepts."""

    _join = "and"

    def score(self, ctx: GateContext) -> float:
        return min(self._margins(ctx))

    def decide(self, ctx: GateContext) -> bool:
        votes = [bool(g.decide(ctx)) for g in self.gates]
        self.last_score = min(g.last_score - g.accept_at for g in self.gates)
        return all(votes)


class OrGate(_Combination):
    """Accept when any sub-gate accepts."""

    _join = "or"

    def score(self, ctx: GateContext) -> float:
        return max(self._margins(ctx))

    def decide(self, ctx: GateContext) -> bool:
        votes = [bool(g.decide(ctx)) for g in self.gates]
        self.last_score = max(g.last_score - g.accept_at for g in self.gates)
        return any(votes)


class ConfirmedCut(Gate):
    """Keep another gate's ranking; supply the cut it has no way to choose.

    ``docs/log/m3-gate-result.md`` splits M3 in two and closes the first half: "the
    ranking works and the decision does not". On BABILong at 2k the surprise gate orders
    prose below facts at an area of 0.934 and then accepts 0.65 of the prose anyway,
    because nothing tells it where on that ordering to draw the line. This wraps a gate,
    passes its score through untouched, and adds one thing: a threshold on that score,
    learned from a *positive-only* sample the world hands over for free.

    Why a threshold is the hard part, and why a comparison is not. Under a two-component
    mixture the optimal cut solves pi1*f1(s) = pi0*f0(s), so its location is a function
    of the mixing proportion -- the number a gate is not allowed to know and which runs
    from 0 at BABILong 0k to about 0.97 at 8k. That is why ``DensityGate``'s two-means
    split inverts when the proportions invert, and why a fixed quantile "only works when
    it is set to the answer". A *conditional* quantile does not have that problem: the
    prior appears on both sides of "how much of the confirmed-positive population sits
    below this line" and cancels. So this gate's one knob, ``miss_rate``, is a share of
    the facts it is willing to lose, and the share of the *stream* it rejects is an
    output that must move from ~0 to ~0.97 across worlds with the configuration frozen.
    ``scripts/run_m3_gate.py`` prints ``pi_hat`` and the realised rejection rate beside
    the world's true distractor share, which the report knows and this gate does not: if
    the rejection rate comes back flat, the knob is doing the work and this design is a
    quantile with extra steps.

    **Where the positive sample comes from, and why it is not a label.** Every candidate
    -- accepted *and rejected*, because ``TwoStageLearner.observe`` calls
    ``_gate_observed(ctx, False)`` on the reject path -- goes into a bounded ledger of
    keys. It leaves the ledger *confirmed* when the world comes back to that key: either
    another event arrives near it (``confirm_on_recurrence``) or something asks a
    question there (``confirm_on_read``, wired by ``attach`` exactly as
    ``UnretrievedDecay`` wires its own retrievals). Both are observable inputs, not
    labels; ``Event.kind``, ``Event.informative`` and even ``ctx.value`` are never read
    here, and the ledger is deliberately value-agnostic so that the one perfect label
    this benchmark leaks -- every BABILong prose event carries the same ``(noise, noise,
    noise)`` triple, every ghost id sits in one contiguous block -- cannot be reached
    even by accident. Because rejections stay in the ledger, a threshold that has become
    too tight is discoverable and relaxes: this is the ratchet ``DensityGate`` dodges by
    care, avoided here by construction.

    **The estimator, which only ever decides whether to cut.** With a positive sample P
    and the unlabelled marginal U over the same window of candidates, the mixture
    ``F_U = (1-pi) F_P + pi F_N`` and ``F_N <= 1`` give
    ``pi >= (F_U(t) - F_P(t)) / (1 - F_P(t))`` at every t, tight where a region holds
    only distractors. ``pi_hat`` is that ratio maximised over a grid, each ECDF pushed
    the safe way by its own DKW band. Two guards then decide whether a cut exists at all:

      * ``pi_hat > 0`` -- the two samples differ by more than sampling error;
      * ``auroc(P, U)`` is above 0.5 by more than ``z`` standard errors -- the score
        *separates* the confirmed from the rest. Under the null (no distractors) and
        under "the score cannot see this distractor" (``stream-hard``, where a ghost's
        first sighting is drawn from the same distribution as a real fact's) both
        statistics collapse and the wrapper becomes bit-identical to its inner gate.

    The DKW band is Bonferroni-corrected by the number of recomputes so far. Without
    that the "with probability 1-2*delta a clean world produces no cut" claim would be a
    per-recompute statement made ~100 times a run, which is 5 expected chances to invent
    a distractor cluster in a world that has none -- the exact failure this exists to
    avoid, and the one that costs ``density`` its recall at babilong-0k (1.000 -> 0.794).

    **The cut itself is the ``miss_rate`` quantile of P** -- the largest observed
    positive score with at most ``miss_rate`` of the confirmed positives strictly below
    it. ``pi_hat`` never enters it.

    What ``miss_rate`` promises is recall *on the confirmed population*: at most that
    share of the facts this gate is able to confirm is given up. That is not the
    milestone's plasticity clause and the two must not be quietly equated.
    ``docs/plan/minimal-experiment.md`` states M3 as "gate_precision above 0.9 and
    noise_accept_rate below 0.05 without lowering plasticity" and names no number for the
    gap at all; the 0.02 default is taken from ``docs/log/m3-gate-result.md``, which
    restates that clause as "plasticity within 0.02 of the ungated learner" and reports
    the near-miss against it. Reading one as the other is a *choice*, recorded here
    because the argument that this is not a rate knob rests entirely on the knob coming
    from outside this file, so a reader who checks the citation has to find it. The two
    quantities have different denominators -- end-to-end plasticity is measured over every
    fact the world asserts, this quantile over the subset the world came back to -- and
    they coincide only under the SAR assumption below.

    Two things this deliberately does *not* do, recorded so they are not rebuilt:

      * There is no ``objective="bar"`` mode that places the cut where the *estimated*
        noise-acceptance falls under 0.05. That would make the threshold an explicit
        function of the estimated distractor rate, aimed at the metric the milestone
        reports -- the rate knob returning through the estimator.
        ``est_noise_accept_min``/``_max`` are still computed, because a gate that reports
        its own operating point without a label is worth having, but nothing reads them
        back. They are a *bracket* and not a point estimate on purpose: the implied
        distractor CDF divides by ``pi_hat``, which is deliberately a lower bound on the
        true share, and understating ``pi`` inflates ``F_N`` and so *understates* the
        noise that gets through -- an error always on the flattering side of the
        milestone's 0.05. ``_estimated_noise`` derives both ends and
        ``tests/test_gate.py`` pins the direction and the size of that bias on mixtures
        whose answer is known.
      * There is no retroactive rescue: the ledger holds the key of every rejected
        candidate and could re-write one when a query arrives at it, but such a write
        lands on no event, so it would improve ``gate_precision`` and
        ``noise_accept_rate`` by moving writes outside the harness's accounting.

    **What it cannot do.** It can only ever be *stricter* than its inner gate, so it
    cannot beat the ranking it is given: at an area of 0.934 against a 90% prose share
    no threshold reaches precision 0.9 and noise 0.05 at once, and the honest output on
    BABILong is a better operating point plus the number that says how much better any
    thresholder could have done. The positive sample is selected by recurrence and
    retrieval (SAR, not SCAR in Elkan-Noto's sense), so if facts that come back score
    systematically higher than facts stated once, the quantile sits too high and the
    recall loss exceeds ``miss_rate``; that is the one error direction here that costs
    facts. ``tests/test_gate.py::test_the_cut_keeps_its_recall_promise_when_the_world_asks_about_less``
    measures it, on a world where a cut is actually placed and against
    ``stream.query_frac``, by asking what share of the *informative* candidates -- the
    population the quantile does not select on -- falls below the cut it placed.
    Everything else -- warmup, a poisoned positive sample, a world with one component --
    fails toward abstention, which is the ungated learner. And the statistic wants a
    continuous component: a score that is a small set of atoms (``RecurrenceGate`` alone)
    gives the two ECDFs almost no resolution.

    **The sharpest limit, found by running it rather than by reasoning about it.** A
    quantile of the confirmed sample is only usable when ``miss_rate`` is larger than the
    share of that sample which is not a fact -- otherwise the quantile sits *inside* the
    contamination and the cut lands in the middle of the distractors. On the M0 stream
    that share is 0.029 to 0.053 against a ``miss_rate`` of 0.02, because two token-soup
    noise events land within cosine 0.9 of each other often enough to confirm one
    another, so the cut is placed below every distractor and rejects nothing. The
    contamination is a property of the world and the gate cannot know it, which is an
    honest echo of the problem this was built to solve -- with two differences that are
    the whole reason to keep it. It fails toward accept-all rather than toward throwing
    facts away. And it *says so*: ``est_noise_accept_min`` on those runs reads 1.000,
    which is exactly what ``noise_accept_rate`` measured -- a field that under-reported
    acceptance wherever noise repeated until 2026-09-16 (**G9**), though not here: the M0
    stream named above deals token-soup noise with ``recurring_noise_frac`` at its default
    0, so nothing restates a distractor and the two counts coincide. And 1.000 is the one
    value at which the estimator's optimistic bias cannot show, since it clamps there, so those
    runs are evidence that the plumbing works and not that the estimate is accurate. A
    gate that reports its own operating point, with no label and with the direction of
    its own error stated, is worth more than one that quietly cuts in the wrong place.
    Raising ``miss_rate`` past the measured contamination would fix the number and would
    be fitting the knob to the scoring stream, which is the thing this design exists not
    to do.

    **Whether the cut ever fired is a reported number, not an inference.**
    ``n_cut_rejects`` counts the candidates the inner gate accepted and the cut then
    refused. Every synthetic world in ``scripts/run_m3_gate.py`` places a cut and rejects
    nothing with it (``n_cut_rejects`` 0 everywhere, for the contamination reason above),
    so without that column a run where the cut was below the whole distribution reads
    exactly like a run where it bit -- and the reject path would first execute in
    production. ``tests/test_gate.py::test_the_cut_rejects_what_falls_below_it`` drives
    that path over a world built so the cut lands inside the candidate distribution.

    On a world whose distractors recur and are asked about, this is blind by
    construction: a persistent false belief is confirmed like a fact, enters P, and
    teaches the cut to admit it. ``tests/test_gate.py`` asserts that it *is* fooled
    there, because a confirmation channel that separated beliefs from facts would be
    reading something it cannot legitimately see.
    """

    def __init__(
        self,
        inner: Gate | None = None,
        miss_rate: float = 0.02,
        delta: float = 0.05,
        min_pos: int = 48,
        min_unlabelled: int = 128,
        window: int = 4096,
        pending: int = 2048,
        sim_threshold: float = 0.9,
        confirm_on_read: bool = True,
        confirm_on_recurrence: bool = True,
        refresh: int = 16,
        denominator_floor: float = 0.5,
        z: float = 2.0,
        seed: int = 0,
    ) -> None:
        if not 0.0 <= miss_rate < 1.0:
            raise ValueError(f"miss_rate must be in [0, 1), got {miss_rate}")
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if not 0.0 < denominator_floor < 1.0:
            raise ValueError(f"denominator_floor must be in (0, 1), got {denominator_floor}")
        if min(min_pos, min_unlabelled, window, pending, refresh) < 1:
            raise ValueError("min_pos, min_unlabelled, window, pending and refresh must be positive")
        if not confirm_on_read and not confirm_on_recurrence:
            # With both channels off nothing ever enters the positive sample, so the gate
            # would silently be its inner gate forever and a report would say the
            # calibrator had been measured.
            raise ValueError("at least one confirmation channel must be on, or nothing can ever be confirmed")
        self.inner = inner if inner is not None else SurpriseGate(sim_threshold=sim_threshold)
        self.miss_rate = miss_rate
        self.delta = delta
        self.min_pos = min_pos
        self.min_unlabelled = min_unlabelled
        self.window = window
        self.pending = pending
        self.sim_threshold = sim_threshold
        self.confirm_on_read = confirm_on_read
        self.confirm_on_recurrence = confirm_on_recurrence
        self.refresh = refresh
        self.denominator_floor = denominator_floor
        self.z = z
        self.seed = seed  # accepted for uniformity with the other gates; nothing here samples
        self.name = f"confirmed-cut(inner={self.inner.name},miss={miss_rate:g})"
        self.reset()

    # ----- state -----------------------------------------------------------------------

    def reset(self) -> None:
        self.inner.reset()
        # The pending ledger is a true ring: a preallocated (pending, d) block with a
        # write cursor, so matching a key against it is one matvec and nothing is
        # rebuilt per event. `d` is not known until the first key arrives.
        self._keys: np.ndarray | None = None
        self._pscore = np.zeros(self.pending, dtype=float)
        self._pstep = np.zeros(self.pending, dtype=np.int64)
        self._pidx = np.zeros(self.pending, dtype=np.int64)
        self._plive = np.zeros(self.pending, dtype=bool)
        self._cursor = 0
        # (candidate index, score, step). `_pos` is the confirmed subset of `_all`, so
        # both are cut back to a common index range before they are compared -- two
        # windows over different spans would read a change in the world's pace as a
        # change in shape. The step is carried for the *report* only: it is how
        # `scripts/run_m3_gate.py` computes `paid_noise_share` from ground truth the gate
        # never sees, which is the one number that separates "the confirmation channel is
        # uninformative" (the guards catch that) from "it is biased" (they do not).
        self._pos: deque[tuple[int, float, int]] = deque(maxlen=self.window)
        self._all: deque[tuple[int, float, int]] = deque(maxlen=self.window)
        self._n = 0  # candidates seen (rehearsals excluded); the gate's own monotone clock
        self._fit_at = 0
        self._threshold: float | None = None
        self.accept_at = 0.0
        self.last_score = 0.0
        # Diagnostics. Every one of these is reported rather than kept private: a run
        # where the cut silently never engaged reads exactly like a run where the signal
        # was absent, and only these columns tell the two apart.
        self.pi_hat = 0.0
        self.auroc_pu = float("nan")
        # A bracket rather than a point estimate, for the reason in the class docstring:
        # the low end divides by a deliberate lower bound on the distractor share and is
        # therefore optimistic, always in the direction that flatters the milestone's bar.
        self.est_noise_accept_min: float | None = None
        self.est_noise_accept_max: float | None = None
        self.n_pos = 0
        self.n_unlabelled = 0
        self.n_refits = 0
        self.n_confirmed_recurrence = 0
        self.n_confirmed_read = 0
        self.n_reads = 0
        self.n_censored = 0
        self.n_uncalibrated = 0
        self.n_calibrated = 0
        self.n_cut_rejects = 0
        self.refused_because = "warmup"

    def threshold(self) -> float | None:
        """The cut in force, or None while the gate is abstaining (= its inner gate)."""
        return self._threshold

    def stats(self) -> dict:
        """Everything a report needs to tell "declined to cut" from "cut and it helped".

        ``n_uncalibrated`` is the honesty column: decisions taken before any cut existed.
        A ``noise_accept_rate`` quoted over the calibrated phase alone would be the
        cheapest way for this design to look better than it is, so the pooled number is
        what the bar is judged on and this says how much of the run it covers.
        ``n_cut_rejects`` is the other one: a cut placed below the whole distribution is
        reported identically to a cut that bit, and only this column tells them apart.
        """
        return {
            "cut": self._threshold,
            "pi_hat": self.pi_hat,
            "auroc_pu": None if self.auroc_pu != self.auroc_pu else self.auroc_pu,
            "est_noise_accept_min": self.est_noise_accept_min,
            "est_noise_accept_max": self.est_noise_accept_max,
            "n_pos": self.n_pos,
            "n_unlabelled": self.n_unlabelled,
            "n_refits": self.n_refits,
            "n_uncalibrated": self.n_uncalibrated,
            "n_calibrated": self.n_calibrated,
            "n_cut_rejects": self.n_cut_rejects,
            "n_confirmed_recurrence": self.n_confirmed_recurrence,
            "n_confirmed_read": self.n_confirmed_read,
            "n_censored": self.n_censored,
            "refused_because": self.refused_because,
        }

    # ----- the decision ----------------------------------------------------------------

    def score(self, ctx: GateContext) -> float:
        """The inner gate's *margin*, ``score - accept_at``, and nothing else.

        The margin rather than the raw score so that the threshold means the same thing
        whatever is wrapped (a combination's score is already a margin on an arbitrary
        scale). It is a fixed shift of the inner score and nothing else, so the AUROC
        this gate reports is the inner gate's, unchanged -- which is the point: the
        ranking is not being touched.
        """
        return float(self.inner.score(ctx)) - self.inner.accept_at

    def decide(self, ctx: GateContext) -> bool:
        """The inner gate's vote, narrowed by the cut. Never widened.

        ``inner.decide`` is called for every candidate with no short circuit, for the
        reason ``_Combination`` gives: a stateful gate that stopped seeing candidates
        would silently become a different gate. Because this can only ever be stricter,
        "no calibration data yet" is identical to "no wrapper", and the inner gate's
        structural vetoes (a surprise gate's refusal of an exact repeat) survive intact.

        ``accept_at`` deliberately stays 0. It is the one place this class breaks the
        base class's "``score >= accept_at`` is exactly the decision" invariant, and it
        breaks it on purpose, because the alternative breaks something the design cares
        about more. ``_Combination.decide`` logs ``min(g.last_score - g.accept_at)``, so
        moving ``accept_at`` to the live cut would make the score an enclosing ``AndGate``
        records a *non-stationary* transform of the ranking: identical candidates would
        be logged under different shifts depending on when the cut last moved, and
        ``auroc`` and ``frontier`` -- the two report columns this whole design turns on --
        would be computed over that. Measured on ``WORLD`` seed 1 before this was fixed:
        the cut moved 0.0 -> 1.056 -> 1.0746 mid-run, 375 of 1245 decisions were logged
        under a nonzero shift, and the logged AUROC read 0.9072 against an undistorted
        0.9050. The cut is a *decision*, so it lives in the decision; the score stays the
        ranking it was given.
        """
        vote = bool(self.inner.decide(ctx))
        margin = float(self.inner.last_score) - self.inner.accept_at
        self.last_score = margin
        thr = self._threshold
        if thr is None:
            self.n_uncalibrated += 1
            return vote
        self.n_calibrated += 1
        if vote and margin < thr:
            self.n_cut_rejects += 1
            return False
        return vote

    def observe_result(self, ctx: GateContext, accepted: bool) -> None:
        """Collect the evidence, in an order that cannot see the future.

        Confirmation runs *before* this candidate joins the ledger, and only against
        entries strictly older in step, so a candidate can never confirm itself and a
        query arriving in the same batch can never reach back into a decision already
        taken. ``tests/test_gate.py`` pins that as prefix determinism: the first N
        decisions of a 2N-step run must equal the decisions of the N-step run.

        A rehearsal (``ctx.is_known``) is not a decision and its score is a degenerate
        atom, so it contributes no sample to either window -- the same reasoning
        ``DensityGate`` gives for its own statistic. It still *confirms*, and that split
        is load bearing: a restatement of something the memory already holds is the
        single strongest evidence the world has come back to a key, and dropping it (the
        obvious reading of "skip rehearsals") left the recurrence channel firing 15 times
        in a 1200-step run against 267 from retrieval -- which would have made this a
        retrieval filter wearing a calibrator's coat, with ``UnretrievedDecay``'s bill.
        """
        self.inner.observe_result(ctx, accepted)
        key = np.asarray(ctx.key, dtype=float)
        step = int(ctx.step)
        if self.confirm_on_recurrence:
            self.n_confirmed_recurrence += self._confirm(key, step)
        if ctx.is_known:
            return
        self._n += 1
        self._all.append((self._n, float(self.last_score), step))
        self._remember(key, float(self.last_score), step, self._n)
        if self._n - self._fit_at >= self.refresh:
            self._recompute()

    # ----- the confirmation channels ---------------------------------------------------

    def note_read(self, key: np.ndarray, step: int) -> None:
        """Something asked a question at this key: confirm whatever is pending there.

        The retrieval channel. It is the same signal ``UnretrievedDecay`` uses and it is
        legitimate for the same reason -- a system does observe its own retrievals -- but
        it is used differently, and the difference is the design's architectural claim:
        that filter spends a retrieval as a *per-item verdict*, so its bill grows as the
        world asks about less, while this spends it in aggregate to place a cut on a
        score, so it needs the query signal only to be non-zero, not near-total.
        """
        self.n_reads += 1
        if self.confirm_on_read:
            self.n_confirmed_read += self._confirm(np.asarray(key, dtype=float), int(step))

    def _confirm(self, key: np.ndarray, step: int) -> int:
        if self._keys is None:
            return 0
        sims = self._keys @ key
        hits = np.flatnonzero(self._plive & (sims >= self.sim_threshold) & (self._pstep < step))
        for j in hits:
            self._plive[j] = False
            self._pos.append((int(self._pidx[j]), float(self._pscore[j]), int(self._pstep[j])))
        return int(hits.size)

    def _remember(self, key: np.ndarray, score: float, step: int, index: int) -> None:
        if self._keys is None:
            self._keys = np.zeros((self.pending, key.size), dtype=float)
        if key.size != self._keys.shape[1]:
            raise ValueError(f"key width changed from {self._keys.shape[1]} to {key.size}: one gate, one key space")
        j = self._cursor % self.pending
        self._keys[j] = key
        self._pscore[j] = score
        self._pstep[j] = step
        self._pidx[j] = index
        self._plive[j] = True
        self._cursor += 1

    def new_episode(self) -> None:
        """A benchmark that resets the memory but not the gate starts a new episode here.

        Everything still pending is *censored*: dropped, and scored neither confirmed nor
        unconfirmed. BABILong resets the memory per row while the gate is shared, so
        without this a prose sentence from row 3 would be "confirmed" by a similar
        sentence in row 30, and step numbers from two rows would be compared as if they
        were one timeline. Scoring the leftovers as unconfirmed instead is the other
        obvious choice and is a bias, not a variance: at a row boundary almost everything
        is still pending, so the negative side would fill with the row's own facts.
        """
        self.n_censored += int(self._plive.sum())
        self._plive[:] = False
        self._cursor = 0

    def attach(self, learner):
        """Wire the retrieval channel in from outside; returns the learner.

        ``twostage.py`` has no retrieval hook and this work may not add one, so ``answer``
        is wrapped on the instance -- the pattern ``UnretrievedDecay.attach`` established,
        which this composes with (each wraps whatever was there before). Every question
        is recorded, answered or not: being asked is the signal.

        ``slow_only=True`` passes straight through without being recorded. That call is
        the harness's instrument for ``retention_slow_only``, not a question the world
        asked, and counting it here would tell this filter that every stable fact was
        retrieved at every checkpoint -- which is precisely the evidence it decides what
        to purge on. An instrument that changed what the run forgot would not be
        measuring the run.

        ``answer_with_slow`` is wrapped too, and has to be: it is the path ``harness.run``
        prefers, so a gate that wrapped only ``answer`` would drop the learner back onto
        two ``answer`` calls per query and reintroduce the extra key rendering that
        ``twostage.TwoStageLearner.answer_with_slow`` exists to remove. The ordinary half
        is recorded exactly once and the slow half not at all, which is the same rule as
        above.
        """
        inner_answer = learner.answer
        inner_pair = getattr(learner, "answer_with_slow", None)
        keys = learner.keys
        query_key = getattr(keys, "query_key", None)

        def read_key(query):
            return query_key(query) if query_key is not None else keys.match_key(query.entity, query.attr)

        def answer(query, slow_only: bool = False):
            if slow_only:
                return inner_answer(query, slow_only=True)
            self.note_read(read_key(query), getattr(query, "step", 0))
            return inner_answer(query)

        def answer_with_slow(query):
            self.note_read(read_key(query), getattr(query, "step", 0))
            return inner_pair(query)

        learner.answer = answer  # type: ignore[method-assign]
        if inner_pair is not None:
            learner.answer_with_slow = answer_with_slow  # type: ignore[method-assign]
        return learner

    # ----- the fit ---------------------------------------------------------------------

    def _samples(self) -> tuple[np.ndarray, np.ndarray]:
        """The positive sample and the unlabelled marginal over one common window.

        ``_pos`` is a subset of ``_all`` by construction, but the two deques age
        independently, so the older of the two window starts is taken and both are cut to
        it. Comparing a positive sample from long ago against a marginal from now would
        read a change in the world's pace as a change in the score distribution.
        """
        if not self._all:
            return np.empty(0), np.empty(0)
        lo = self._all[0][0]
        if self._pos and len(self._pos) == self.window:
            lo = max(lo, min(i for i, _, _ in self._pos))
        return (
            np.fromiter((s for i, s, _ in self._pos if i >= lo), dtype=float),
            np.fromiter((s for i, s, _ in self._all if i >= lo), dtype=float),
        )

    def _band(self, n: int) -> float:
        """DKW half-width at ``delta``, Bonferroni-corrected over the recomputes so far.

        Massart's constant: ``sqrt(ln(2/delta) / 2n)`` bounds the sup distance between an
        ECDF and its distribution with probability ``1 - delta``. The correction is what
        makes the abstention claim hold over a *run* rather than over one recompute; see
        the class docstring. It costs only ``sqrt(ln R)``, so a hundred refits widen the
        band by about half.
        """
        return math.sqrt(math.log(2.0 * max(1, self.n_refits) / self.delta) / (2.0 * n))

    def _excess_mass(self, pos: np.ndarray, unl: np.ndarray) -> float:
        """``max_t (F_U(t) - F_P(t)) / (1 - F_P(t))``, each ECDF pushed the safe way.

        Sorted inputs, ECDFs in the strictly-below convention ``#{x < t}/n`` to match
        "accept iff score >= t" and to keep an atom from being counted on both sides. The
        ``denominator_floor`` restriction says something true rather than merely
        convenient: a distractor population is being looked for *below* the bulk of the
        confirmed facts, and the ratio explodes in the upper tail where the denominator
        goes to zero.
        """
        n_p, n_u = pos.size, unl.size
        if n_p == 0 or n_u == 0:
            return 0.0
        eps_p, eps_u = self._band(n_p), self._band(n_u)
        grid = np.unique(np.concatenate([pos, unl]))
        f_p = np.searchsorted(pos, grid, side="left") / n_p + eps_p
        f_u = np.searchsorted(unl, grid, side="left") / n_u - eps_u
        den = 1.0 - f_p
        ok = (f_p <= self.denominator_floor) & (den > 1e-12) & (f_u > f_p)
        if not np.any(ok):
            return 0.0
        return float(np.max(np.where(ok, (f_u - f_p) / np.where(den > 1e-12, den, 1.0), 0.0)))

    def _estimated_noise(self, pos: np.ndarray, unl: np.ndarray, cut: float) -> tuple[float, float] | None:
        """Bracket on the share of distractors this cut would let through, no label used.

        ``F_N = (F_U - (1-pi) F_P) / pi`` is the distractor CDF implied by the mixture, so
        ``1 - F_N(cut)`` estimates ``noise_accept_rate`` inside the run. It is not
        reported as a point estimate, because ``pi`` is not known and the number is
        sensitive to it in one direction only.

        Substituting ``pi_hat`` for ``pi`` gives ``F_N_hat = F_N + (pi/pi_hat - 1) (F_N -
        F_P)``. ``pi_hat`` is a *lower* bound by construction (an excess mass maximised
        over a grid, each ECDF pushed the safe way), and at a cut placed under the bulk of
        the confirmed sample ``F_N > F_P``, so ``F_N_hat > F_N`` and ``1 - F_N_hat``
        *understates* the noise that gets through -- always on the flattering side of the
        milestone's ``noise_accept_rate <= 0.05``. Measured on simulated Gaussian
        mixtures (``tests/test_gate.py``): at ``pi`` 0.4 with the components one sigma
        apart the low end reads 0.446 against a true 0.561, and at ``pi`` 0.3 with them
        1.5 sigma apart it reads 0.000 against a true 0.170.

        So the low end is quoted as what it is, a lower bound, and an upper bound is
        quoted with it. ``d/dpi (1 - F_N) = (F_U - F_P) / pi^2``, so over the mixing
        proportions consistent with the estimate (``pi`` in ``[pi_hat, 1]``) the extremes
        are at the ends: ``1 - F_U(cut)`` at ``pi = 1`` -- if every candidate were a
        distractor, the noise acceptance would just be the acceptance rate -- and the low
        end itself when ``F_U < F_P``. The bracket is honest about ``pi`` and says nothing
        about whether the two-component model holds at all; it is a diagnostic, and
        nothing reads either end back into the threshold.
        """
        if self.pi_hat <= 0.0 or pos.size == 0 or unl.size == 0:
            return None
        f_p = float(np.searchsorted(pos, cut, side="left")) / pos.size
        f_u = float(np.searchsorted(unl, cut, side="left")) / unl.size
        f_n = (f_u - (1.0 - self.pi_hat) * f_p) / self.pi_hat
        lo = float(min(max(1.0 - f_n, 0.0), 1.0))
        hi = float(min(max(1.0 - f_u, lo), 1.0))
        return lo, hi

    def _recompute(self) -> None:
        """Decide whether a cut exists, and where. Called from ``observe_result`` only."""
        self._fit_at = self._n
        self.n_refits += 1
        pos, unl = self._samples()
        self.n_pos, self.n_unlabelled = int(pos.size), int(unl.size)
        self.pi_hat = 0.0
        self.auroc_pu = float("nan")
        self.est_noise_accept_min = self.est_noise_accept_max = None
        if self.n_pos < self.min_pos or self.n_unlabelled < self.min_unlabelled:
            self._threshold, self.refused_because = None, "warmup"
            return
        pos, unl = np.sort(pos), np.sort(unl)
        labels = np.concatenate([np.ones(self.n_pos, dtype=bool), np.zeros(self.n_unlabelled, dtype=bool)])
        self.auroc_pu = auroc(np.concatenate([pos, unl]), labels)
        # Standard error of a Mann-Whitney statistic under the null. The positive sample
        # is a subset of the unlabelled one, which pulls the statistic toward 0.5 and so
        # makes this guard conservative -- an error in the abstaining direction.
        se = math.sqrt((self.n_pos + self.n_unlabelled + 1.0) / (12.0 * self.n_pos * self.n_unlabelled))
        self.pi_hat = self._excess_mass(pos, unl)
        if not (self.auroc_pu - self.z * se > 0.5):
            self._threshold, self.refused_because = None, "no separation"
            return
        if self.pi_hat <= 0.0:
            self._threshold, self.refused_because = None, "one component"
            return
        # The largest observed positive score with at most `miss_rate` of the confirmed
        # positives strictly below it: a recall promise, not a rejection rate.
        self._threshold = float(pos[int(math.floor(self.miss_rate * self.n_pos))])
        self.refused_because = ""
        bracket = self._estimated_noise(pos, unl, self._threshold)
        if bracket is not None:
            self.est_noise_accept_min, self.est_noise_accept_max = bracket


class UnretrievedDecay:
    """Refuse to consolidate a memory nothing has asked about since it was written. A
    filter for sleep.

    The adversary this answers is the one ``docs/log/m3-gate-result.md`` left open: a
    persistent false belief, the same (ghost, attribute, value) triple stated several
    times across the run (``stream.recurring_noise_frac``). It is well formed, so a
    parser takes it; it is novel, so a surprise gate takes it; it is typical of the key
    space, so a density model takes it; and it *recurs*, so the one thing that kept the
    never-repeated ghosts out of the slow store -- consolidating only what has been seen
    ``min_count`` times -- takes it too. At write time it is identical to a real fact, so
    every *content* signal in this module is blind to it by construction.

    One write-time signal is not content and has to be named rather than waved away:
    timing. ``RecurrenceGate(window=...)`` asks whether the previous sighting is still
    within the last ``window`` candidates, and a distractor restated more slowly than the
    world repeats its facts fails that test. That is a real gate, but it separates
    *pacing*, not truth, and it only ever looked like an answer here because the belief
    schedule used to space its statements further apart than the stream spaces a fact's
    repeats. With the two intervals drawn to match (``stream._draw_belief_gaps``), a
    window that keeps beliefs out keeps facts out just as fast: at ``window=64``, belief
    consolidation 0.47 against ``consol_recall`` 0.49 on real facts, both from 1.00 and
    0.98. So the honest statement is not "no write-time signal exists" but "every
    write-time signal that suppresses this adversary suppresses real facts at the same
    rate", which is what makes it undecidable at the write.

    The one thing that is still different is what happens afterwards: the world asks
    about its real facts and never asks about a belief. That is a retention signal, not a
    write-time one, so it belongs at sleep, where the absence of a retrieval has had time
    to become evidence. The rule is one line: at sleep, an entry that is eligible for
    consolidation but that nothing has asked about since the value it holds was written
    is dropped from the buffer instead of promoted.

    Two things this is not, both worth stating plainly.

    *It is not the other candidate signal.* "It contradicts nothing and confirms nothing"
    is not implementable here: a belief is about a ghost entity, so no other event ever
    carries that key, so there is no competing value to disagree with and nothing for a
    consistency check to bite on. Absence of contradiction is exactly what a true fact
    stated once also looks like.

    *It is not free, and on this benchmark it is close to circular.* The cost is real
    facts that are simply never asked about since they were written: they are eligible,
    unread, and dropped, so they have to be learned again from a later mention, and a
    query that arrives before that mention is answered wrong. On the belief world the
    bill lands on ``plasticity_changed`` -- a fact rewritten by a change wave re-enters
    the buffer, becomes eligible at the next sleep with nobody having asked since, and is
    dropped, so the memory keeps answering with the value it consolidated before (1.000
    to 0.944 and 0.972 on two seeds, with ``consol_recall`` and ``retention`` unmoved).
    ``scripts/run_m3_gate.py`` reports all four next to each other, unhidden.
    The deeper caveat is that in this stream "queried" and "real" coincide by
    construction -- the generator queries every asserted pair eventually and never
    queries a ghost -- so a filter keyed on retrieval separates the two here because the
    world was built that way. It is a real mechanism (a system does observe its own
    retrievals; it is not being told a label), but its power is exactly the strength of
    the assumption that what matters gets asked about, and a world where it is false is
    a world where this filter throws facts away.

    Wiring. ``__call__(entry) -> bool`` is the keep/drop decision, which is the shape a
    ``TwoStageLearner`` consolidation hook would take; the learner has no such hook and
    this work may not add one, so ``attach(learner)`` wraps ``answer`` (to see which keys
    are retrieved) and ``sleep`` (to purge before the learner consolidates) from outside.
    Retrieval is recorded for every query the learner is asked, answered or not: being
    asked is the signal, and whether the memory could answer is what is being scored.
    """

    name = "unretrieved"

    def __init__(self, sim_threshold: float = 0.9) -> None:
        self.sim_threshold = sim_threshold
        self.reset()

    def reset(self) -> None:
        self._read_keys: list[np.ndarray] = []
        self._read_steps: list[int] = []  # when each region was last asked about
        self._matrix: np.ndarray | None = None
        self.n_reads = 0
        self.n_kept = 0
        self.n_dropped = 0

    def note_read(self, key: np.ndarray, step: int) -> None:
        """Record that something asked for this key at ``step``.

        A key already covered by an earlier read is not stored again, its region's
        timestamp is moved forward instead: the list is a set of retrieved *regions*, one
        entry per distinct question, so it stays the size of the queried world rather
        than of the query log.
        """
        self.n_reads += 1
        k = np.asarray(key, dtype=float)
        hits = self._matching(k)
        if hits.size:
            for i in hits:
                self._read_steps[int(i)] = max(self._read_steps[int(i)], int(step))
            return
        self._read_keys.append(k)
        self._read_steps.append(int(step))
        self._matrix = None

    def _matching(self, key: np.ndarray) -> np.ndarray:
        """Indices of the read regions within ``sim_threshold`` of ``key``."""
        if not self._read_keys:
            return np.empty(0, dtype=int)
        if self._matrix is None or len(self._matrix) != len(self._read_keys):
            self._matrix = np.stack(self._read_keys)
        return np.flatnonzero(self._matrix @ np.asarray(key, dtype=float) >= self.sim_threshold)

    def last_read(self, key: np.ndarray) -> int | None:
        """Step of the most recent question asked at this key, or None if there was none."""
        hits = self._matching(key)
        return max(self._read_steps[int(i)] for i in hits) if hits.size else None

    def was_read(self, key: np.ndarray) -> bool:
        """Has anything ever been asked at this key (within ``sim_threshold``)?"""
        return self.last_read(key) is not None

    def __call__(self, entry) -> bool:
        """Keep this entry (it has been read since it was written) or drop it?

        *Since it was written*, not "ever": the entry's oldest exposure is when the value
        it now holds entered the buffer, so a fact that was queried in an earlier life,
        consolidated, and then rewritten by a change wave is judged on whether anything
        has asked about it since the rewrite. Reading it as "ever asked" instead is
        strictly laxer and hides the filter's real bill: measured on the belief world it
        made the whole cost on ``plasticity_changed`` disappear, because a changed fact's
        key had always been queried at some earlier checkpoint.

        One residual laxness, stated rather than hidden: an entry whose value is
        overwritten *while it is still in the buffer* keeps its original first exposure,
        so its write step is older than its current value. The learner's own
        ``twostage.py`` records no per-value write step and this change may not add one.
        It is the rarer path -- a fact that changes after it has consolidated leaves the
        buffer first and comes back as a fresh entry, which is dated correctly.
        """
        read = self.last_read(entry.key)
        written = entry.exposures[0] if getattr(entry, "exposures", None) else None
        keep = read is not None and (written is None or read >= written)
        self.n_kept += int(keep)
        self.n_dropped += int(not keep)
        return keep

    def purge(self, learner, step: int) -> int:
        """Drop the entries about to be consolidated that nothing has asked about since
        their current value was written.

        Only entries the learner's own rule would promote at this sleep are judged:
        dropping every unread entry would throw away every fact that has not been asked
        about *yet*, which is most of a fresh buffer, and would measure impatience rather
        than retention. A dropped entry counts as an eviction in ``learner.n_evicted``,
        because that is what it is: the buffer let it go instead of promoting it, and a
        later mention has to put it back.
        """
        keep, dropped = [], 0
        for entry in learner.buffer:
            eligible = len(entry.exposures) >= learner.min_count and entry.consolidated_value != entry.value
            if eligible and not self(entry):
                dropped += 1
                continue
            keep.append(entry)
        learner.buffer = keep
        learner.n_evicted += dropped
        return dropped

    def attach(self, learner):
        """Wire this filter into a ``TwoStageLearner`` from outside; returns the learner.

        ``twostage.py`` has no consolidation hook and this change may not add one, so the
        two methods that carry the signal are wrapped on the instance: ``answer``, which
        is every retrieval the learner is asked for, and ``sleep``, which is where
        consolidation happens. The learner's own behaviour is otherwise untouched.

        ``slow_only=True`` passes through unrecorded: it is the harness's instrument for
        ``retention_slow_only``, not a retrieval the world asked for, and this filter
        purges exactly what was not retrieved. Recording it would make every stable fact
        look retrieved at every checkpoint and the filter would stop purging anything.

        ``answer_with_slow`` is wrapped on the same rule -- the ordinary half recorded
        once, the slow half not at all -- because it is the path ``harness.run`` prefers
        and a gate that left it unwrapped would put the learner back on two ``answer``
        calls per query, which is an extra key rendering and, on an encoder-backed key
        provider, a different question (``twostage.TwoStageLearner.answer_with_slow``).
        """
        inner_answer, inner_sleep = learner.answer, learner.sleep
        inner_pair = getattr(learner, "answer_with_slow", None)
        keys = learner.keys
        query_key = getattr(keys, "query_key", None)

        def read_key(query):
            return query_key(query) if query_key is not None else keys.match_key(query.entity, query.attr)

        def answer(query, slow_only: bool = False):
            if slow_only:
                return inner_answer(query, slow_only=True)
            self.note_read(read_key(query), getattr(query, "step", 0))
            return inner_answer(query)

        def answer_with_slow(query):
            self.note_read(read_key(query), getattr(query, "step", 0))
            return inner_pair(query)

        def sleep(step: int) -> None:
            self.purge(learner, step)
            inner_sleep(step)

        learner.answer = answer  # type: ignore[method-assign]
        if inner_pair is not None:
            learner.answer_with_slow = answer_with_slow  # type: ignore[method-assign]
        learner.sleep = sleep  # type: ignore[method-assign]
        return learner


def gate_scores(gate: Gate, events: Sequence[Event], ctxs: Sequence[GateContext]) -> np.ndarray:
    """Replay ``gate`` over ``ctxs`` in order and return the score it gave each one.

    The gate is driven exactly as a learner would drive it (decide, then
    ``observe_result``), so a stateful gate sees the same sequence it would see in a
    run, and the score recorded for a candidate is the one that produced its decision,
    before the gate's state moved on. ``events`` is checked against ``ctxs`` for length
    only: each context already carries its own event, and the pair of lists is how the
    caller usually holds them (events for the labels, contexts for the gate).
    """
    if len(events) != len(ctxs):
        raise ValueError(f"events and contexts must line up: {len(events)} events, {len(ctxs)} contexts")
    out = np.empty(len(ctxs), dtype=float)
    for i, ctx in enumerate(ctxs):
        accepted = bool(gate.decide(ctx))
        gate.observe_result(ctx, accepted)
        out[i] = gate.last_score
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{gate.name} produced a non-finite score; a score must be rankable")
    return out


def auroc(scores, labels) -> float:
    """Area under the ROC curve of ``scores`` against boolean ``labels``.

    The Level 1 gate-calibration test in ``docs/plan/testing.md`` wants at least 0.9
    against the event's ``informative`` label. Computed from average ranks (the
    Mann-Whitney U form), so ties are handled properly and a constant score gives
    exactly 0.5 rather than an accident of sort order. NaN when one class is missing:
    with nothing to separate there is no answer, and 0.5 would be a lie.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if scores.shape != labels.shape:
        raise ValueError(f"scores and labels must have the same shape, got {scores.shape} and {labels.shape}")
    if scores.size == 0:
        return float("nan")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ordered = scores[order]
    ranks_sorted = np.empty(ordered.size, dtype=float)
    i = 0
    while i < ordered.size:
        j = i
        while j + 1 < ordered.size and ordered[j + 1] == ordered[i]:
            j += 1
        ranks_sorted[i : j + 1] = 0.5 * (i + j) + 1.0  # average rank, 1-based
        i = j + 1
    ranks = np.empty(ordered.size, dtype=float)
    ranks[order] = ranks_sorted
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def frontier(scores, labels, recall: float = 0.98) -> dict | None:
    """The best a *threshold* on ``scores`` could ever do at this recall.

    Every design in the calibrator family narrows an existing gate's accept set, so none
    of them can beat the ROC curve of the score they are given. That makes this the
    number the M3 follow-up actually turns on, and it is computable from data the runs
    already collect (``TwoStageLearner.gate_log`` is ``(score, informative, accepted)`` per
    gated event; this function reads only the first two, and ``Report.gate_precision`` reads
    the third -- see failure register **G9**):
    sweep every threshold and keep the ones that still admit ``recall`` of the
    informative events -- the milestone's plasticity clause read as a recall target.

    Two different cuts are reported, because the two things a report wants are not at the
    same place. ``fpr`` and the ``cut`` it belongs to are the *strictest* threshold that
    clears the target: false positives only ever accumulate as a cut loosens, so that one
    really is the lowest false-positive rate available at this recall. ``precision`` is
    the *maximum* over every threshold that clears the target, which is not the same
    index -- precision is not monotone in the threshold, so loosening a cut raises it
    whenever the next candidates admitted are mostly informative. Measured on the M3 gate
    logs at recall 0.98, 10 of 18 rows had a looser threshold with strictly higher
    precision than the strictest clearing one (``surprise`` on ``stream``: 0.6152 at cut
    0.199 against 0.6107 at 0.213). Reporting the strictest cut's precision as the
    ceiling would understate the ceiling, which matters because the whole argument of
    ``docs/log/m3-gate-result.md`` is a row sitting *on* it. ``precision_cut`` and
    ``precision_recall`` say where the maximum was reached.

    So a row saying "precision 0.62 at this cut" next to "0.65 is the most any cut on
    this score could have reached" says whether the remaining gap belongs to the
    threshold or to the ranking, which is the question ``docs/log/m3-gate-result.md``
    splits M3 on. It is a *report-side* computation: it reads the ground-truth label,
    which the report has and no gate may.

    Ties are not split, because a threshold cannot split them: the sweep only stops at
    the last index of each distinct score. None when one class is missing.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if scores.shape != labels.shape:
        raise ValueError(f"scores and labels must have the same shape, got {scores.shape} and {labels.shape}")
    if not 0.0 < recall <= 1.0:
        raise ValueError(f"recall must be in (0, 1], got {recall}")
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores, ordered = scores[order], labels[order]
    tp = np.cumsum(ordered)
    fp = np.cumsum(~ordered)
    last = np.append(ordered_scores[1:] != ordered_scores[:-1], True)
    tp, fp, cuts = tp[last], fp[last], ordered_scores[last]
    i = int(np.argmax(tp / n_pos >= recall))  # strictest cut that clears the recall target
    # Loosening from there can only add candidates, so every index at or after `i` clears
    # it too and those are exactly the cuts a threshold rule could have chosen. `argmax`
    # breaks ties toward the strictest of the equally precise ones.
    precision = tp / np.maximum(tp + fp, 1)
    j = i + int(np.argmax(precision[i:]))
    return {
        "cut": float(cuts[i]),
        "recall": float(tp[i] / n_pos),
        "fpr": float(fp[i] / n_neg),
        "precision": float(precision[j]),
        "precision_cut": float(cuts[j]),
        "precision_recall": float(tp[j] / n_pos),
    }


__all__ = [
    "AcceptAll",
    "AndGate",
    "ConfirmedCut",
    "DensityGate",
    "Gate",
    "GateContext",
    "LearningProgressGate",
    "OrGate",
    "RecurrenceGate",
    "SurpriseGate",
    "TentativeStore",
    "UnretrievedDecay",
    "auroc",
    "frontier",
    "gate_scores",
]
