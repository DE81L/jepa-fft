"""Drive a learner through a ``SyntheticStream`` and score it.

A learner needs two methods and may have a third:

    observe(event) -> bool   see one event; return True if it chose to learn from it
    answer(query) -> int | str | None   the value it believes is current: a token id for
                             the synthetic stream, a string for a real dataset, where
                             the comparison is normalised and accepts the query aliases
    sleep(step) -> None      optional; called every ``sleep_every`` steps

A learner with a two-stage memory may also accept ``answer(query, slow_only=True)``,
which must answer from its slow store alone and must not touch the fast one. That is
what ``retention_slow_only`` is scored from; see ``slow_only_support`` below for how a
learner says it has such a split and what is reported when it does not.

The report pools correct/total counts per query bucket across checkpoints and derives
the metrics listed in ``docs/plan/minimal-experiment.md``.
"""
from __future__ import annotations

import inspect
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .stream import BUCKETS, UNCHANGED_BUCKETS, Event, Evaluation, Query, SyntheticStream


@runtime_checkable
class Learner(Protocol):
    def observe(self, event: Event) -> bool: ...

    def answer(self, query: Query) -> int | str | None: ...


def slow_only_support(learner: object) -> tuple[bool, str | None]:
    """Can ``learner`` answer from its slow store alone, and if not, in what words.

    Three ways to say yes, checked in this order: an explicit ``answers_slow_only``
    attribute, which is how a wrapper overrides the guess made about the thing it wraps;
    an ``answer_with_slow`` method, which returns both answers from one key rendering and
    is the path ``run`` prefers; and a ``slow_only`` keyword on ``answer``, which is how a
    learner with no paired method says it.

    A learner that says neither gets ``retention_slow_only = None`` *and this reason
    string*, never 0.0. A single-store memory did not score zero on the question, it was
    never asked it, and reporting an absence as a measured zero is
    ``docs/plan/failure-points.md`` **E7**.
    """
    flag = getattr(learner, "answers_slow_only", None)
    if flag is not None:
        if flag:
            return True, None
        # A wrapper that said no on behalf of the thing it wraps may carry that thing's
        # own reason (``benchmarks.babi.ValueNames``), which is what a reader of the None
        # actually needs: "the wrapper said no" names nothing.
        return False, getattr(learner, "slow_only_reason", None) or f"{type(learner).__name__}.answers_slow_only is False"
    if getattr(learner, "answer_with_slow", None) is not None:
        return True, None
    try:
        params = inspect.signature(learner.answer).parameters  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError):
        return False, f"{type(learner).__name__}.answer has no inspectable signature"
    if "slow_only" in params:
        return True, None
    return False, (
        f"{type(learner).__name__}.answer takes no slow_only keyword: "
        "one store, so there is no slow-store-only answer to ask for"
    )


@dataclass
class Checkpoint:
    step: int
    correct: Counter = field(default_factory=Counter)
    total: Counter = field(default_factory=Counter)
    stale: Counter = field(default_factory=Counter)  # answered with the value before the last change
    # The slow-store-only pass, and the floor and ceiling it is read against. All three
    # are per bucket, like ``correct``, because a single pooled number over buckets that
    # are different questions is the defect `docs/plan/failure-points.md` shape 3 names.
    # Appended after ``stale`` on purpose: `benchmarks.babi` and `benchmarks.babilong`
    # rebuild checkpoints positionally as ``Checkpoint(step, correct, total, stale)``, and
    # an empty ``slow_total`` is exactly "this run never asked", which reports None.
    slow_correct: Counter = field(default_factory=Counter)
    slow_total: Counter = field(default_factory=Counter)
    # What a learner whose slow store is empty scores here: it answers None to everything.
    # Measured against these queries rather than written down as 0.000, so that a query
    # type that ever accepted None would move it (`tests/test_retention_slow_only.py`).
    floor_correct: Counter = field(default_factory=Counter)
    # What a learner that consolidated every asserted pair the instant it was asserted
    # scores here: it answers the stream's own current value for the pair, and nothing for
    # a pair never asserted. This is the task ceiling (a perfect slow store), not the
    # store-capacity ceiling; for the latter run the ``oracle-write`` sleep policy arm,
    # which measures what a real slow store can hold (`jepa.sleep.OracleWrite`).
    #
    # ``oracle_total`` is its own denominator, not ``total``, and ``oracle_unscorable``
    # is why. The harness builds the oracle out of its own record of what the stream
    # asserted, and on some streams that record cannot answer the query at all: on
    # LongMemEval the events carry no (entity, attr, value) triple, so the record is
    # empty and every query looks unanswerable; on TempLAMA the record holds value *ids*
    # while queries expect value *names*, so a comparison is between an int and a str and
    # is False for a reason that has nothing to do with the world's difficulty. Scored
    # naively, both would publish a ceiling of 0.000 -- a world declared impossible --
    # which is register **E7** wearing the other hat. Those queries are counted here
    # instead and the ceiling comes back None with a reason.
    oracle_correct: Counter = field(default_factory=Counter)
    oracle_total: Counter = field(default_factory=Counter)
    oracle_unscorable: Counter = field(default_factory=Counter)

    def acc(self, *buckets: str) -> float | None:
        total = sum(self.total[b] for b in buckets)
        if total == 0:
            return None
        return sum(self.correct[b] for b in buckets) / total


# The recall the milestone's plasticity clause implies, and therefore the operating point
# a gate's ceiling must be read at. See `docs/log/m3-frontier.md`.
CEILING_RECALL = 0.98

# The numeric columns of ``Report.summary()``. ``summary`` carries two further keys,
# ``retention_slow_only_reason`` and ``retention_slow_only_ceiling_reason``, which are
# strings and are deliberately not metrics: they are what makes a None readable, and a
# table that formats every METRIC with ``:.3f`` would break on them.
METRICS = (
    "retention",
    # `retention` is gameable and this is the ungameable version of it: the accuracy of
    # the slow store *alone* on the stable_old bucket. Register **C3**: the default
    # learner's fast buffer is unbounded, so a pair that was never consolidated is still
    # answerable from stage 1, and a sleep policy that replays almost nothing scores
    # 1.000 by writing less. `docs/log/m4-sleep.md` records 12 of 45 cells where every
    # policy scored exactly the same `retention`. The two companions are not optional
    # decoration: without them 0.62 here reads as a failure on a world whose ceiling is
    # 0.64, or as a success on a world where an empty store would have scored 0.60.
    #
    # **On the synthetic stream both companions are constants**, and a reader who takes
    # them for per-cell measurements is reading a formality: the floor is 0.000 in every
    # cell (`stream._same` rejects None, so no query can be matched by a silent learner)
    # and the ceiling is 1.000 in every cell (`stream.SyntheticStream` builds a query's
    # `expected` from the same per-pair state this module's `current` record is filled
    # from). Measured over 108 cells of the M4 sweep on 2026-09-16: 108/108 exactly 0.0
    # and exactly 1.0. They earn their place on a *benchmark* stream, where neither holds
    # -- an alias-accepting query moves the floor and an unrecorded or untranslatable pair
    # makes the ceiling None. The floor and ceiling that move between arms on a fixed
    # world are run, not computed: `jepa.sleep.NeverConsolidate` and
    # `jepa.sleep.OracleWrite` (which on an over-subscribed `delta` store scores *below*
    # the reference, so it is a ceiling only where the store does not interfere).
    "retention_slow_only",
    "retention_slow_only_floor_never",
    "retention_slow_only_ceiling_oracle",
    "plasticity_new",
    "plasticity_changed",
    "stale_answer_rate",
    "unchanged_acc",
    "interference_drop",
    "gate_precision",
    "gate_recall",
    "gate_precision_ceiling",
    "gate_ceiling_recall",
    # The ceiling at the row's own recall, which is the comparable one. The fixed-0.98
    # ceiling above is where the milestone's bar sits and is not a bound on a row that
    # admits fewer informative events than that. See `Report.gate_precision_ceiling_here`.
    "gate_precision_ceiling_here",
    # Not a gate number: the share of *memory-changing* events that were informative.
    # Published beside the gate's own precision so the difference between the two is
    # visible in every row rather than being a fact about one commit. See `Report`.
    "learn_precision",
    "learn_recall",
    "noise_accept_rate",
    # Not a gate number: the share of noise events that changed memory, which an ungated
    # learner also has. Same split as `learn_precision` above, for the same reason.
    "noise_write_rate",
    "consol_noise_rate",
    "consol_stale_rate",
    "consol_recall",
)


@dataclass
class Report:
    checkpoints: list[Checkpoint]
    wave_steps: list[int]
    eval_every: int
    gate: Counter
    # (score, informative, accepted) per gated event, taken from the learner if it keeps
    # one. This is what makes the ceiling computable, and it is why the ceiling is a field
    # of every report rather than something a note's author has to remember to work out.
    # The third element is the gate's own decision and is what `gate_precision` reads; a
    # two-element log from an older learner still yields a ceiling, and a None precision.
    gate_log: list[tuple[float, bool] | tuple[float, bool, bool]] = field(default_factory=list)
    # Why ``retention_slow_only`` is None, when it is. Empty string is not used: None
    # means "it was measured", a string means "it was not, and here is why".
    slow_only_reason: str | None = None
    _frontier: dict = field(default_factory=dict, repr=False, compare=False)

    def pooled(self, *buckets: str) -> float | None:
        correct = sum(c.correct[b] for c in self.checkpoints for b in buckets)
        total = sum(c.total[b] for c in self.checkpoints for b in buckets)
        return None if total == 0 else correct / total

    def _pooled(self, numerator: str, denominator: str, *buckets: str) -> float | None:
        """``pooled`` over any pair of the checkpoint counters, for the slow-only family."""
        num = sum(getattr(c, numerator)[b] for c in self.checkpoints for b in buckets)
        den = sum(getattr(c, denominator)[b] for c in self.checkpoints for b in buckets)
        return None if den == 0 else num / den

    # ----- retention, and the two numbers it has to be read between -------------------
    #
    # `retention` alone answers "could the memory still answer this", which the fast
    # buffer can do for a pair sleep never touched. These three answer "could the *slow
    # store* still answer this", which is the question every sleep policy is actually
    # being asked. All three are pooled over ``stable_old`` only, the same bucket
    # `retention` uses, so the three are comparable term for term.

    def retention_slow_only(self) -> float | None:
        """Stable-old accuracy of the slow store alone. None when the learner has no split.

        None is not a failure and must not be filled in with 0.0 downstream; read
        ``slow_only_reason`` beside it.

        **The denominator is every ``stable_old`` query asked, not every pair consolidated.**
        So a low value means either "the slow store was asked and got it wrong" or "that pair
        was never written to the slow store at all", and this field cannot tell you which.
        Read ``consol_recall`` beside it: at 1.000 every asserted pair reached the store and
        the ambiguity is gone, which is the case in `docs/log/m5-slow-only.json` where all
        three arms consolidate everything. Below 1.000 the two causes are mixed in one number.

        This matters most for any comparison where the arms **write** differently, because
        then their denominators differ for a reason that is not the effect being measured. An
        encoder-drift arm that advances the encoder *during* the stream changes what gets
        consolidated as well as what gets retrieved, and would confound the two; one that
        fixes the encoder during writing and varies only the read encoder does not. Found by
        an adversarial review of the drift design, 2026-09-16, before the experiment was run.
        """
        return self._pooled("slow_correct", "slow_total", "stable_old")

    def retention_slow_only_floor_never(self) -> float | None:
        """What a learner that never consolidated anything scores on the same queries.

        **0.000 by construction on every synthetic world**, and it should be read as the
        constant it is there: ``stream._same`` returns False the moment either side is
        None, so no ``Query`` the synthetic stream builds can be matched by a learner that
        answers nothing, for the expected value or for any alias. Measured over 108 cells
        of the M4 sweep on 2026-09-16: 108/108 exactly 0.0.

        It is still computed rather than written down, for two reasons. On a benchmark
        stream the constant does not hold -- a query type that accepts an abstention is a
        real thing, and one has to be able to say so in a number rather than in a footnote
        -- and a floor nobody printed is a floor nobody checked. What it is *not* is a
        per-cell discriminator on a synthetic sweep: for a floor that moves between arms,
        run ``jepa.sleep.NeverConsolidate`` as a policy and read its
        ``retention_slow_only``.
        """
        return self._pooled("floor_correct", "total", "stable_old")

    def retention_slow_only_ceiling_oracle(self) -> float | None:
        """What a learner that consolidated every asserted pair the instant it was
        asserted scores on the same queries.

        Measured against the stream's own running record of the current value of every
        asserted pair, not assumed to be 1.000: a query whose expected answer is not the
        value the stream last asserted for that pair pulls it below 1.000.

        **On the synthetic stream it is nonetheless 1.000 in every cell**, and saying so
        is the honest version of emitting it: ``stream.SyntheticStream`` builds each
        ``Query``'s ``expected`` from the same per-pair state ``run`` fills ``current``
        from, so the oracle returns the query's own expected answer by construction.
        Measured over 108 cells of the M4 sweep on 2026-09-16: 108/108 exactly 1.0. It
        carries information on a *benchmark* stream, where the record can disagree with
        the query or fail to speak to it at all (see below), and it is what stops a
        synthetic result being quoted on a world whose ceiling nobody checked. For a
        ceiling that varies between arms on a fixed world -- what a real slow store can
        hold -- run ``jepa.sleep.OracleWrite``, which reaches 1.000 on ``nn`` and 0.340
        against the reference's 0.436 on an over-subscribed ``delta`` store.

        None when any ``stable_old`` query could not be scored against that record at all
        -- see ``Checkpoint.oracle_unscorable`` and ``retention_slow_only_ceiling_reason``.
        Strictly any rather than all: a ceiling quietly computed over whichever subset
        happened to be comparable is a different population from the metric it is a
        ceiling for, which is the cell-mismatch `scripts/rescore_cells.py` exists to
        refuse.

        This is the ceiling of the *task*: a perfect slow store. It is not the ceiling of
        a particular slow store's capacity -- an over-subscribed ``delta`` store cannot
        reach it, and measured on 2026-09-16 a policy that writes *everything* into that
        store scores 0.340 against the reference's 0.436, below it rather than above --
        so for the store's own number run the ``oracle-write`` policy arm
        (``jepa.sleep.OracleWrite``) and read its ``retention_slow_only``.
        """
        if sum(c.oracle_unscorable["stable_old"] for c in self.checkpoints):
            return None
        return self._pooled("oracle_correct", "oracle_total", "stable_old")

    def retention_slow_only_ceiling_reason(self) -> str | None:
        """Why the ceiling is None, when it is. None means it was measured."""
        bad = sum(c.oracle_unscorable["stable_old"] for c in self.checkpoints)
        if not bad:
            return None
        total = self.n_queries("stable_old")
        return (
            f"{bad} of {total} stable_old queries cannot be scored against the stream's own record "
            "of asserted values: the pair was never recorded, or the record and the query are in "
            "different alphabets (a value id against a value name) and the vocab offers no "
            "value_name to translate with"
        )

    def n_queries(self, *buckets: str) -> int:
        """How many queries the pooled accuracies above were taken over.

        A field, because an accuracy quoted without its n is not comparable across cells:
        `docs/plan/failure-points.md` **E18** is the count of bars in this repo written
        without one.
        """
        return sum(c.total[b] for c in self.checkpoints for b in buckets)

    def stale_answer_rate(self) -> float | None:
        """Share of changed-fact queries answered with the value from before the change.

        Isolates proactive interference: the old memory winning over the new one.
        """
        total = sum(c.total["changed_recent"] for c in self.checkpoints)
        if total == 0:
            return None
        return sum(c.stale["changed_recent"] for c in self.checkpoints) / total

    def interference_drop(self) -> float | None:
        """Mean over waves of unchanged-fact accuracy just before minus just after."""
        by_step = {c.step: c for c in self.checkpoints}
        drops: list[float] = []
        for w in self.wave_steps:
            before = by_step.get(w - 1)
            after = by_step.get(w + self.eval_every - 1)
            if before is None or after is None:
                continue
            a0 = before.acc(*UNCHANGED_BUCKETS)
            a1 = after.acc(*UNCHANGED_BUCKETS)
            if a0 is None or a1 is None:
                continue
            drops.append(a0 - a1)
        return None if not drops else sum(drops) / len(drops)

    # ----- the gate's decision, and the thing that is not it ------------------------
    #
    # These two used to be computed from the ``gate`` counters below, which `run` fills
    # from ``learner.observe(event)``. That return value is documented as *did this change
    # what the memory knows*, not *did the gate accept this*, and the two differ on every
    # event the gate admits whose key already holds that value. Measured on 2026-09-16
    # with `AcceptAll`, the designated floor arm of the gate axis: it rejected 0 of 2000
    # events and the harness booked 812 of them as rejections, reporting precision 0.3081
    # where the truth is the base rate, 0.1830 -- which is exactly what
    # `gate_precision_ceiling` said, so the floor arm beat its own ceiling. 1528 cells of
    # the committed corpus read above their ceiling and this is the largest single cause.
    # `docs/log/gate-precision-defect.md`, failure register **G9**.
    #
    # They are now read from the gate log, which is the same population the ceiling sweeps,
    # so the row and its ceiling are comparable by construction rather than by hope.

    def _decisions(self) -> list[tuple[bool, bool]]:
        """(informative, accepted) per gated event; empty when the log cannot say."""
        return [(bool(e[1]), bool(e[2])) for e in self.gate_log if len(e) >= 3]

    def gate_precision(self) -> float | None:
        """Of the events this gate accepted, the share that were informative.

        None when the learner kept no three-element gate log: a report that cannot see
        the gate's decisions has no gate precision, and the learn rate is not a stand-in.
        """
        d = self._decisions()
        accepted = [inf for inf, acc in d if acc]
        return None if not accepted else sum(accepted) / len(accepted)

    def gate_recall(self) -> float | None:
        """Of the informative events, the share this gate accepted."""
        d = self._decisions()
        informative = [acc for inf, acc in d if inf]
        return None if not informative else sum(informative) / len(informative)

    def learn_precision(self) -> float | None:
        """Of the events that *changed the memory*, the share that were informative.

        This is what `gate_precision` was until 2026-09-16, and it is a real quantity: it
        measures the buffer's deduplication as well as the gate, because an accepted
        repeat changes nothing. It is kept under its own name so the old numbers remain
        readable, and it is not a gate precision. It has no ceiling: `gate.frontier`
        sweeps thresholds on the score, and no threshold controls whether a write lands
        on a key that already holds that value.
        """
        changed = self.gate["accepted_informative"] + self.gate["accepted_uninformative"]
        return None if changed == 0 else self.gate["accepted_informative"] / changed

    def learn_recall(self) -> float | None:
        informative = self.gate["accepted_informative"] + self.gate["rejected_informative"]
        return None if informative == 0 else self.gate["accepted_informative"] / informative

    # The ceiling. `gate_precision` above is one operating point; these two say the best
    # any threshold on the same score could have reached at `CEILING_RECALL`. A precision
    # quoted without them is the half-truth that produced two retractions on 2026-09-10
    # (`docs/log/m3-frontier.md`): an area under the curve of 0.934 read as a near-miss on
    # a bar whose ceiling was 0.62.

    def gate_frontier(self, recall: float = CEILING_RECALL) -> dict[str, float] | None:
        if not self.gate_log:
            return None
        if recall not in self._frontier:
            from .gate import frontier  # local: keeps `harness` importable without it

            self._frontier[recall] = frontier(
                # Indexed, not unpacked: the log gained a third element (the gate's own
                # decision) on 2026-09-16 and a two-name unpack would raise on it.
                [e[0] for e in self.gate_log], [bool(e[1]) for e in self.gate_log], recall
            )
        return self._frontier[recall]

    def gate_precision_ceiling(self) -> float | None:
        best = self.gate_frontier()
        return None if best is None else best["precision"]

    def gate_precision_ceiling_here(self) -> float | None:
        """The ceiling read at **this row's own recall**, which is the comparable one.

        `gate_precision_ceiling` is fixed at `CEILING_RECALL` = 0.98, because that is the
        operating point the milestone's plasticity clause implies. A gate that admits less
        than 98% of the informative events is meeting a *weaker* requirement than any cut
        the frontier considered, so it can be more precise than all of them, and comparing
        the two says nothing.

        Measured on the corrected `ablation-default` grid, 2026-09-16: **35 of 45 rows read
        above `gate_precision_ceiling`, and exactly those 35 are the rows with recall below
        0.98** -- a one-to-one correspondence, so the mismatch is the whole remaining cause
        once **G9** is fixed. This field removes it by sweeping the frontier at the recall
        the row actually attained: the best precision any threshold admitting at least as
        many informative events could have reached.

        Still not a hard bound for a gate that reads more than the score. `SurpriseGate`
        consults `is_known`, which the store supplies, so it is not a threshold rule on the
        logged score and the frontier does not bound it. Both numbers are published because
        the pair is the answer: the fixed one says where the milestone's bar sits, this one
        says how much of the gap belongs to the threshold rather than the operating point.
        """
        recall = self.gate_recall()
        if recall is None or not 0.0 < recall <= 1.0:
            return None
        best = self.gate_frontier(recall)
        return None if best is None else best["precision"]

    def gate_ceiling_recall(self) -> float | None:
        """The recall the ceiling precision is actually bought at, which is not `recall`.

        `frontier` maximises precision over every cut that clears the target, and precision
        is not monotone in the threshold, so the best cut usually sits above it. Reporting
        the ceiling without this is the same error one level up.
        """
        best = self.gate_frontier()
        return None if best is None else best["precision_recall"]

    def noise_accept_rate(self) -> float | None:
        """Of the noise events, the share that was accepted.

        Read from the **gate's own decision** when a gate was consulted, and from whether
        memory changed when one was not. Unlike `gate_precision` this does not return None
        for an ungated learner, because "accept" is still defined there: with no gate to
        disagree with, what the learner wrote is what it accepted, and `run_ablation.py`
        uses ungated arms (`fifo_at_cap`) as references for exactly this field.

        The distinction matters wherever noise repeats. Recurring noise is stated again and
        again by construction (`StreamConfig.recurring_noise_frac`, the `stream-belief`
        world), and a repeat the gate accepts changes nothing: before 2026-09-16 that was
        booked as a rejection, so `AcceptAll` -- which rejects nothing -- was scored at a
        noise acceptance of 0.8768 instead of 1.0000. Under-reporting noise acceptance
        flatters every gate against M3's "noise acceptance at or below 0.05" clause, which
        is the direction that matters. Failure register **G9**.

        `noise_write_rate` carries the write-based number unconditionally, so the two are
        comparable on a gated run.
        """
        gated, total = self.gate["noise_gated"], self.gate["noise_total"]
        if gated:
            return self.gate["noise_accepted"] / gated
        return None if total == 0 else self.gate["noise_written"] / total

    def noise_write_rate(self) -> float | None:
        """Of the noise events, the share that changed memory. Defined without a gate."""
        total = self.gate["noise_total"]
        return None if total == 0 else self.gate["noise_written"] / total

    # Consolidation metrics: what the learner moved into its slow store, scored by the
    # harness against the stream's own record. None when the learner never consolidates.

    def consol_noise_rate(self) -> float | None:
        total = self.gate["consol_total"]
        return None if total == 0 else self.gate["consol_noise"] / total

    def consol_stale_rate(self) -> float | None:
        total = self.gate["consol_total"]
        return None if total == 0 else self.gate["consol_stale"] / total

    def consol_recall(self) -> float | None:
        if self.gate["consol_total"] == 0:
            return None
        pairs = self.gate["pairs_asserted"]
        return None if pairs == 0 else self.gate["pairs_consolidated"] / pairs

    def summary(self) -> dict[str, float | str | None]:
        return {
            "retention": self.pooled("stable_old"),
            "retention_slow_only": self.retention_slow_only(),
            "retention_slow_only_floor_never": self.retention_slow_only_floor_never(),
            "retention_slow_only_ceiling_oracle": self.retention_slow_only_ceiling_oracle(),
            "retention_slow_only_reason": self.slow_only_reason,
            "retention_slow_only_ceiling_reason": self.retention_slow_only_ceiling_reason(),
            "plasticity_new": self.pooled("fresh"),
            "plasticity_changed": self.pooled("changed_recent"),
            "stale_answer_rate": self.stale_answer_rate(),
            "unchanged_acc": self.pooled(*UNCHANGED_BUCKETS),
            "interference_drop": self.interference_drop(),
            "gate_precision": self.gate_precision(),
            "gate_recall": self.gate_recall(),
            "learn_precision": self.learn_precision(),
            "learn_recall": self.learn_recall(),
            "gate_precision_ceiling": self.gate_precision_ceiling(),
            "gate_precision_ceiling_here": self.gate_precision_ceiling_here(),
            "gate_ceiling_recall": self.gate_ceiling_recall(),
            "noise_accept_rate": self.noise_accept_rate(),
            "noise_write_rate": self.noise_write_rate(),
            "consol_noise_rate": self.consol_noise_rate(),
            "consol_stale_rate": self.consol_stale_rate(),
            "consol_recall": self.consol_recall(),
        }

    def pretty(self, name: str = "learner") -> str:
        lines = [f"{name}:"]
        for key, value in self.summary().items():
            if value is None:
                shown = "-"
            elif isinstance(value, float):
                shown = f"{value:.3f}"
            else:
                shown = str(value)  # the reason string beside a None
            lines.append(f"  {key:<34} {shown}")
        return "\n".join(lines)


def run(stream: SyntheticStream, learner: Learner, sleep_every: int | None = None) -> Report:
    """Drive ``learner`` through ``stream``.

    Optional learner hooks: ``sleep(step)`` is called every ``sleep_every`` steps;
    ``drain_consolidated()`` returns the token triples the learner moved into its slow
    store since the last call (a learner may also sleep on its own, e.g. when its buffer
    fills, so the harness drains after every event and after every sleep);
    ``answer_with_slow(query)`` returns the ordinary answer and the slow-store-only
    answer together, and ``answer(query, slow_only=True)`` answers from the slow store
    alone; either is what ``retention_slow_only`` is scored from.

    The slow-only pass is an instrument and must not alter the experiment it measures,
    which is why ``answer_with_slow`` is preferred wherever it exists. A second
    ``answer`` call is not free: it asks the key provider for the key again, and a
    provider that draws randomness per call (``eval_encoder.LatentKeyFn``,
    ``adapter.TextKeys``) renders a different question and moves the template stream for
    the rest of the run -- measured 2026-09-16: on a 600-step latent run ten published
    metrics moved on the ``nn`` store, ``retention`` 0.820 against 0.757, and nine moved
    on ``delta``. The paired call renders once and hands both halves the same key,
    so the two columns are two readings of one question. Pinned for ``TwoStageLearner``
    by ``tests/test_retention_slow_only.py``, both with a stateless key provider (every
    counter the ordinary path bumps, snapshotted across a whole checkpoint) and with a
    stateful one (every non-slow-only metric of a whole run, against the same run with
    the pass switched off).
    """
    checkpoints: list[Checkpoint] = []
    gate: Counter = Counter()
    sleep = getattr(learner, "sleep", None)
    drain = getattr(learner, "drain_consolidated", None)
    slow_only, slow_only_reason = slow_only_support(learner)
    # Both answers from one key rendering when the learner offers it
    # (``twostage.TwoStageLearner.answer_with_slow``). The two-call fallback is kept for
    # learners that only take the keyword, and it is not equivalent: a key provider that
    # draws randomness per call renders a different question on the second call, which
    # both desynchronises the run and makes the two columns two different questions.
    answer_pair = getattr(learner, "answer_with_slow", None) if slow_only else None
    # Optional on a benchmark vocab (`benchmarks.templama`, `benchmarks.knowedit`): turns
    # the value id the events carry into the value name the queries are scored against.
    # Without it the two are never comparable on those streams and the oracle says so.
    value_name = getattr(stream.vocab, "value_name", None)
    vocab = stream.vocab
    current: dict[tuple[int, int], int] = {}
    consolidated_pairs: set[tuple[int, int]] = set()

    def score_consolidated() -> None:
        if drain is None:
            return
        for tokens in drain() or ():
            gate["consol_total"] += 1
            fact = vocab.parse_fact(tuple(tokens))
            if fact is None:
                gate["consol_noise"] += 1
                continue
            e, a, v = fact
            if getattr(vocab, "is_ghost", None) is not None and vocab.is_ghost(e):
                # A hard-noise triple parses as a fact, which is the whole point of it
                # (`stream.hard_noise_frac`): a parser cannot reject it. Counting it as
                # a real fact here would report consol_noise 0.000 while the slow store
                # filled with ghosts, and would push consol_recall above 1.0 by adding
                # pairs that were never asserted.
                gate["consol_noise"] += 1
                continue
            consolidated_pairs.add((e, a))
            if current.get((e, a)) != v:
                gate["consol_stale"] += 1

    def oracle(query: Query) -> tuple[int | str | None, bool]:
        """What a store holding every asserted pair would answer, and whether that answer
        can be scored against this query at all.

        Three outcomes, and the third is the one worth having. Comparable as it stands;
        comparable after ``vocab.value_name`` turns the recorded id into the name the
        query expects; or not comparable, which is a ``False`` and *not* a wrong answer.
        A pair the record has never seen is in the third case too: the harness does not
        know what a perfect store would hold for it, and guessing "nothing, so the oracle
        is wrong" would publish a ceiling of 0.000 on any stream whose events the harness
        cannot parse into triples.
        """
        if (query.entity, query.attr) not in current:
            return None, False
        value = current[(query.entity, query.attr)]
        if isinstance(value, str) == isinstance(query.expected, str):
            return value, True
        if value_name is not None and isinstance(query.expected, str):
            try:
                return value_name(value), True
            except (KeyError, IndexError, TypeError, ValueError):
                return None, False
        return None, False

    for item in stream:
        if isinstance(item, Event):
            if item.kind != "noise":
                current[(item.entity, item.attr)] = item.value
            # Two different questions, and until 2026-09-16 one variable answered both.
            # `changed` is `observe`'s return value: *did the memory change*. `decided` is
            # the gate's own accept decision, read from the entry the learner appended to
            # its gate log for this event, or None when no gate was consulted. An accepted
            # event whose key already holds that value changes nothing, so the two differ
            # on every repeat -- which is why `AcceptAll`, which rejects nothing, was
            # reported as rejecting 812 of 2000 events. Failure register **G9**.
            before = len(getattr(learner, "gate_log", ()) or ())
            changed = bool(learner.observe(item))
            glog = getattr(learner, "gate_log", ()) or ()
            entry = glog[-1] if len(glog) > before else None
            decided = bool(entry[2]) if entry is not None and len(entry) >= 3 else None

            key = ("accepted" if changed else "rejected") + ("_informative" if item.informative else "_uninformative")
            gate[key] += 1
            if item.kind == "noise":
                gate["noise_total"] += 1
                if changed:
                    gate["noise_written"] += 1
                # Recurring noise is stated again and again by construction
                # (`StreamConfig.recurring_noise_frac`, the `stream-belief` world), so its
                # repeats are exactly where the two counts come apart: on that world
                # `AcceptAll` rejected nothing and was scored at a noise acceptance of
                # 0.8768 instead of 1.0000. Under-reporting noise acceptance flatters every
                # gate against M3's "noise acceptance at or below 0.05" clause, which is the
                # dangerous direction, so the gated count is the one the metric now names.
                if decided is not None:
                    gate["noise_gated"] += 1
                    if decided:
                        gate["noise_accepted"] += 1
            score_consolidated()
            if sleep is not None and sleep_every and (item.step + 1) % sleep_every == 0:
                sleep(item.step)
                score_consolidated()
        elif isinstance(item, Evaluation):
            cp = Checkpoint(step=item.step)
            for q in item.queries:
                cp.total[q.bucket] += 1
                if answer_pair is not None:
                    answer, slow_answer = answer_pair(q)
                else:
                    answer = learner.answer(q)
                    slow_answer = learner.answer(q, slow_only=True) if slow_only else None  # type: ignore[call-arg]
                if q.matches(answer):
                    cp.correct[q.bucket] += 1
                elif q.is_stale(answer):
                    cp.stale[q.bucket] += 1
                if slow_only:
                    cp.slow_total[q.bucket] += 1
                    if q.matches(slow_answer):
                        cp.slow_correct[q.bucket] += 1
                # The floor: an empty slow store answers None. Scored, not assumed, so
                # that the 0.000 in the report is this run's own number.
                if q.matches(None):
                    cp.floor_correct[q.bucket] += 1
                # The ceiling: a slow store holding the current value of every pair
                # asserted so far, scored against ``current``, the stream's own record
                # (already maintained above for `consol_stale_rate`). A query the record
                # cannot speak to counts as unscorable rather than as a miss.
                oracle_answer, scorable = oracle(q)
                if not scorable:
                    cp.oracle_unscorable[q.bucket] += 1
                else:
                    cp.oracle_total[q.bucket] += 1
                    if q.matches(oracle_answer):
                        cp.oracle_correct[q.bucket] += 1
            checkpoints.append(cp)
        else:  # pragma: no cover - defensive
            raise TypeError(f"unexpected stream item {type(item).__name__}")
    gate["pairs_asserted"] = len(current)
    gate["pairs_consolidated"] = len(consolidated_pairs)
    # A learner that keeps `(score, informative)` per event gets its ceiling scored for
    # free; one that does not reports None rather than nothing.
    # Three elements when the learner records its gate's decision, two when it does not.
    # A two-element entry is kept rather than dropped, because the ceiling only needs the
    # score and the label; it is `gate_precision` that returns None on such a log, which
    # is the honest answer and not a number borrowed from a different population.
    log = [
        (float(e[0]), bool(e[1]), bool(e[2])) if len(e) >= 3 else (float(e[0]), bool(e[1]))
        for e in (getattr(learner, "gate_log", ()) or ())
    ]
    return Report(
        checkpoints, list(stream.wave_steps), stream.cfg.eval_every, gate, log, slow_only_reason
    )


__all__ = [
    "BUCKETS",
    "CEILING_RECALL",
    "Checkpoint",
    "Learner",
    "METRICS",
    "Report",
    "run",
    "slow_only_support",
]
