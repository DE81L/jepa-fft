#!/usr/bin/env python3
"""The end-to-end acceptance suite: acceptance rows A1-A5 and A8 of `docs/plan/endgame.md`, through `Mind`.

    .venv/bin/python scripts/eval_mind.py --checkpoint checkpoints/mind-reader.pt \\
        --worth checkpoints/mind-worth.npz --episodes data/mind/episodes_test.jsonl \\
        --tasks data/mind/test.jsonl --json docs/log/mind-eval.json --md docs/log/mind-eval.md

Nothing here reads a task's facts into the prompt. Every episode gets a **fresh memory**; every
line is *told* in order through `Mind.tell`; the system *sleeps once*; every question is *asked*.
What comes back is what the whole system does, so a miss may be the gate's, the buffer's,
sleep's, retrieval's or the reader's, and the diagnostics below are what tell them apart.

**Every number has a floor and a ceiling in the same JSON** (`CLAUDE.md`), and each one is a
different way for the number above it to be wrong:

``floor_closed_book``     the same reader, no recalled entries: what the language model knows
                          anyway. The deployed system abstains here instead of asking the reader
                          at all, and ``floor_empty_memory`` is that -- a floor that cannot fail
                          and so bounds nothing, recorded because it is the system's own
                          behaviour and is worth seeing beside the one that can.
``floor_shuffled_memory`` the right number of entries, drawn from **other** lines of the same
                          episode. A reader that still answers is answering from the question.
``ceiling_gold_retrieval`` the support facts' own latents handed straight over, no retrieval: the
                          reader's number on this data, which the system's cannot beat.
``ceiling_text_oracle``   ``--text-checkpoint``: the ceiling twin reading the support *sentences*
                          as text. Skipped, with the reason recorded, when it is not supplied.

**Retrieval diagnostics.** Each question's support facts are tracked to the entry ids they were
written as, so ``support_recall_at_k`` says whether the right entry came back at all, and a wrong
answer is attributed to retrieval (the entry was not recalled) or to reading (it was). A
``twohop`` question has two of them and they fail differently -- the question is worded like the
bridge and not like the fact that answers it -- so they are also reported one by one
(``twohop_support_recall``: ``bridge``, ``answer_fact``, ``both``).

**A8** asks for a two-hop question to be reached by a second recall keyed from the first, by at
least 0.10 F1 over a single recall. Both numbers have to come from one run or they are not
comparable, so ``--hops 2`` scores the ``twohop`` cell twice on the same episodes and the same
memory: once as the system is configured, and once more with the expansion off, which is
``floor_single_recall``. The second ask does not touch the entries it returns -- retrieval use is
a consolidation route, and a baseline that moved the memory would not be one. The ceiling is the
``ceiling_gold_retrieval`` arm that already exists, read on the same cell.

**A12** is the same difference against the same floor, with the second recall keyed by a vector
the reader emits instead of by an entry's own key. ``--hops learned`` therefore asks every
episode's questions **three** ways on the one memory -- learned, ``hops=1``
(``floor_single_recall``) and ``hops=2`` (``hops2_expansion``, the A8 rule at its defaults) --
so the three retrieval rules are one run's numbers and not three runs'. The twohop cell is asked
a fourth time as the row's own floor, ``floor_random_query``: the same hop with the emitted query
replaced by a seeded random unit vector (`Mind.random_query`), same floor, same ``hop_k``, same
context cap, same second look and the same ``--hop-when``, so what separates the two arms is only
what was asked for.

``--hop-when`` says which look the hop runs on and is the one thing that moved after
`docs/log/mind-eval-hop3.md`: with the head emitting on every question that run met both of A12's
clauses and cost A1 0.091, all of it on single-fact questions the first look had already answered.
``second_look`` (the default) runs the hop only on the questions the first look refused, so the
arms below compare the learned hop *as gated* against the same single recall; ``always`` is what
hop3 measured. The learned arm's own gain is then read over fewer questions -- only the refusals
reach a hop at all -- and ``acceptance.A12.hop_when`` and ``hop_runs`` say which system produced
every number in the row.

``--hop-when during`` is row A31: no pre-answer round, and the hop fires inside the reader's
decode at the step ``--hop-fire`` picks (``step:0``, ``p_abstain:<tau>``, ``entropy:<tau>:<t_max>``),
its entries placed by ``--hop-place`` (``rebuild`` or ``tail``) at most ``--hop-max`` times, with
``--hop-reads-nothing`` and ``--hop-shuffle-query`` as its two controls and ``--random-query-seed``
as A12's floor on the system arm itself. Every record of a during-arm carries ``hop_fired``,
``hop_steps`` and ``hop_added``, the block a ``hop_during`` summary by kind, and
``acceptance.A31`` what one arm can say about the row -- twohop F1, A1 and A3 with their
intervals, fire rate and entries added per kind, seconds per question -- **without a verdict**:
every A31 bar is a comparison between arms, and that belongs to a script that reads several.
Every record of the system arm also carries ``p_abstain`` and ``hop_top3`` (the query's three best
cosines against the told store, side-effect free) for its own look and, on a second-look answer,
for the refused first look (``*_first_look``), so a fire rule is calibrated from records and not
from intervals. ``--dump-think NPZ`` is R4's data (`ThinkDump`): every look's think state at the
answer cue, fired nowhere, with the label `think_label` gives it, for `scripts/fit_fire_gate.py`.
Under ``--hop-fire call:<tau>`` the system arm's records carry ``call_prob`` and ``call_fired``
(`call_fields`) and the block a ``call`` summary by kind; ``--record-call`` (with ``--hop-max 0``)
scores the call on every look and fires nothing, for `scripts/a31_call_tau.py`. ``--dump-call``
(`CallDump`) writes the call's training input; at ``--reader text`` (row A54a) it carries the words the
text reader read on the deciding look, which `scripts/train_call.py` trains a text reader's call on.

The row's second clause is retrieval and not reading: the emitted query must find the *answering*
fact of a two-hop question more often than the question's own key does, which is
``twohop_support_recall.answer_fact_by_query`` on the learned arm against
``twohop_support_recall.answer_fact`` on the single-recall arm. Because A1 and A2 are read on the
single-recall arm too, that arm covers **every** question at ``--hops learned`` and only the
``twohop`` cell at ``--hops 2``.

That clause is read from what the emitted query **found**, not from what the reader ended up
reading, and the two are different: `Mind.hop` adds the query's entries only while the context is
under the reader's training size, so a query that asked for the right thing too late looks exactly
like a query that asked for the wrong thing when only the final context is recorded. The first
A12 run could tell them apart only by elimination (`docs/log/2026-09-19.md`), so every record of a
hopping arm now carries the query's own round: ``query_emitted``, ``query_n_candidates`` (how many
entries came back over the hop floor), ``query_best_sim``, ``query_n_added`` (how many of them had
room), ``query_found_support``/``query_found_support_each`` and ``query_support_sim``. Pooled, they
are ``acceptance.A12.query_diagnostics``, which separates a hop silenced by the floor (no
candidates, best cosine under it) from one crowded out of the context (candidates, none added).

**A11** asks for composition at sleep to lift the same two-hop cell by 0.10 *while leaving A1, A2
and A5 inside their intervals*. Both terms of that difference have to come from one run, and a
composite is written at sleep -- before any question is asked -- so the cell cannot be scored
twice on one memory the way A8's is. ``--compose`` therefore runs **every episode twice from a
fresh memory**, once composing and once not, and reports the second as the ``no_compose`` arm.
The plain arm is the system exactly as it was: same lines, same order, same sleep, no floors and
no A5 controls of its own, because those bound the row above it and are the same for both.
``recalled_sources`` on each record says whether an answer was read out of a composite, which is
the difference between the mechanism working and the numbers moving for some other reason.

**A18** (decision 24) asks the system to answer *without the memory*. At
``--consolidate-weights`` every sleep reconstructs the entries it has just consolidated and takes
a few gradient steps of plain next-token prediction on those sentences in a third LoRA adapter on
the reader (`jepa.mind.consolidate`); every unit is then asked its own questions **closed book**
-- the question alone, no entry, no key, no recall (`Mind.ask_closed_book`) -- in two arms that
are one call apart:

``closed_book_after_sleep.with_adapter``      the row: the published base under the consolidation
                                              adapter alone.
``closed_book_after_sleep.adapter_disabled``  the row's floor: the same prompt and the same decode
                                              with every adapter off, which is the base model
                                              answering from what it already knew.
``closed_book_after_sleep.through_recall``    the ceiling: the same questions out of the memory,
                                              which is A1's own arm.

The adapter trains on statements and never on questions, and the block says so with a number:
each unit checks its own questions against the text its own sleep trained on and
``training.questions_in_training_text`` is the pooled count. A1 to A5 are reported from the same
run with the adapter attached and trained -- and, because `reader.LoRALinear` applies exactly one
adapter at a time and a reading pass is under a different one, they must come back *identical* to
the run without the mechanism rather than merely inside their intervals.

**A5 is judged at consolidation**, where `docs/log/wrong-stage-result.md` showed the decision is
actually made: of the noise lines, how many reached the slow store; of the told facts, how many
are still answerable from the slow store alone. Its floor is the same episode written through an
**ungated** memory and its ceiling an **oracle** gate that refuses every noise line, both built
from the same encodings so the comparison is like for like.

**A14** (decision 16) asks the same rows of a different mouth. At ``--answerer bridge`` nothing
about the memory changes -- the same encoder, gate, sleep, recall and second look, in the code
above this line -- and what the recall is turned into words by does: the reader *reconstructs*
each recalled entry and an instruct model answers from those words in sentences. The row is a
comparison, so its arms have to come off **one memory in one run**, and this is what that means
here, in addition to every arm above:

``floor_latent_reader``      the same questions, the same memory, answered by the latent reader
                             (``answerer="reader"``, untouching): A14's comparison arm, with its
                             own retrieval report, because a bridge that answered less well than
                             the reader would not be an improvement whatever it scored.
``floor_bridge_shuffled``    the same bridge handed the **reconstructions of a shuffled recall** --
                             the very entries ``floor_shuffled_memory`` hands the reader, put into
                             words by the same reader. A bridge that still answers is answering
                             from the question and its own weights.
``ceiling_bridge_gold_text`` the same bridge handed each question's gold told lines as text, with
                             no reconstruction in the way (`Mind.answer_from_texts`, no recall at
                             all). The gap between it and the bridge arm is what the vector round
                             trip costs, which decision 16 named as the price up front.

The existing floors stay exactly as they are: ``floor_closed_book``, ``floor_shuffled_memory``,
``ceiling_gold_retrieval`` and ``ceiling_text_oracle`` are the *reader's* and bound the reader,
which is the arm A14's floor is read from. ``acceptance.A14`` carries the row's five bars -- A1,
A2 with its stale clause, A3's two, A4, and A5 reported without a verdict because the sleep that
decides consolidation happens before any question is asked and no answerer can move it -- each
with those three companions beside it, plus a ``reconstruction`` block (how often a recalled
support entry's reconstruction contains the gold answer, which is the cheapest read there is on
whether a wrong bridge answer was reconstructed wrong or read wrong), a ``grounding`` block, a
``gate`` block and a ``collapse`` block.

**Row A14's three clauses about content are read from containment** -- the gold answer inside
the answer, whole-token (`jepa.mind.data.contains`) -- because the row asks for sentences and
token F1 against a one-word span cannot read one: the bridge on the *gold told lines* read 0.521
F1 on 2026-09-19, which bounds the instrument and not the answerer. Every record and every cell
of every arm carries ``contains`` beside ``em`` and ``f1``, so a floor and a ceiling are always
read with the scorer of the value they bound, and each A14 clause keeps its span twin under
``span_scorer``. Rows A1 to A12 are the reader's and stay on F1 and EM.

``--bridge-gate reader`` (the default) is the other half of that day's finding: the reader
decides whether to answer and the bridge decides what to say, so a question the reader refused
never reaches the bridge. ``acceptance.A14.gate`` says how many questions it refused, and of
those how many were answerable (its price) and how many never told (its work).

``--bridge-collapse`` (the default) is the third: the bridge is shown **one told entry per
topic**, a told entry with a newer told entry inside the memory's ``topic_sim`` of its address
not being reconstructed at all. Recency is the memory's job -- it supersedes by that same
threshold at sleep -- and the bridge cannot do it for itself: it named the stale value and not
the latest on 0.315 of changed-fact questions against the latent reader's 0.183
(`docs/log/mind-eval-bridge-rescored.md`). The **recall does not move**: every record's
``recalled_ids``, ``support_recalled`` and ``n_recalled`` are the whole recall at either setting,
and what changes is ``reconstructed``. ``acceptance.A14.collapse`` says how often it fired, how
many entries it dropped and, on the update cell, how many of those held a support fact (its
price) and how many did not (the superseded value, which is the work). The latent-reader arm and
the gold-text ceiling are never collapsed: the reader resolves recency itself, and a ceiling has
no recall.

At ``--answerer reader`` (the default) none of the bridge arms run and nothing already measured
moves; ``contains`` is computed there too, because it is the same records scored a second way.

**Decision 46** (row A54, ``--reader text``; ``latents`` by default and then nothing here moves): the
ask route's reader is the text-trained ``--text-checkpoint``, built on the latent reader's own base
weights (`reader.load_text_twin`), handed every recalled entry's archived words -- the told archive is
kept for it -- in the latent reader's order and number, an entry with none its reconstruction, marked.
``--text-reads`` says whose call fetches during the answer (H: the latent reader's; T: the text
reader's own), ``--text-words`` picks row A54b's T-recon arm or a mutant, and ``--checks-read`` what
the binding, attribute and snap checks read. ``floor_closed_book``, ``floor_shuffled_memory`` and
``ceiling_gold_retrieval`` are then the text reader's -- its shuffled floor drawn per question and
sized from the first look, so every text arm reads the same lines and none reads the latents run's
draw -- and ``ceiling_text_oracle`` is the same reader on the support lines whole. Every record of an
arm the text reader read carries ``read_words`` and ``read_as``, and every block ``reader`` and
``text_read``.

Scoring, the bootstrap and the report io are `scripts/eval_reader.py`'s, imported rather than
copied, so the reader's number and the system's number are produced by one implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_reader as ER  # noqa: E402
from jepa.cliutil import csv_list, flatten  # noqa: E402
# Numpy and the standard library only: `jepa.mind.bridge` imports transformers inside
# `TextBridge.load` and nowhere else, so naming its defaults here costs no import.
from jepa.mind.bridge import (DEFAULT_BATCH, DEFAULT_GROUNDING, DEFAULT_MAX_NEW_TOKENS,  # noqa: E402
                              DEFAULT_MODEL, SELF_LM)
# Row A14's containment scorer, from `jepa.mind.data` directly and not through `eval_reader`:
# the span scorers there carry a local fallback for the case where this package is mid-edit, and
# containment has no second implementation to fall back to. ``ER.SCORING`` still says which
# implementation the span numbers came from.
from jepa.mind.data import contains as CONTAINS  # noqa: E402
from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.residence import parse_latents_on  # noqa: E402  row A32: the --latents-on flag's two halves
from jepa.mind.quant import PAYLOAD_DTYPES  # noqa: E402  row A32: the --payload-dtype flag
from jepa.mind.system import (ANSWERERS, BRIDGE, BRIDGE_GATES, CORRECTORS, CORRECT_DENOISE,  # noqa: E402
                              CORRECT_OFF, DEFAULT_ANSWERER, DEFAULT_BRIDGE_COLLAPSE, DEFAULT_BRIDGE_GATE,
                              DEFAULT_CONSOLIDATE_LR, DEFAULT_CONSOLIDATE_STEPS, DEFAULT_CORRECT,
                              DEFAULT_HOP_MIN_SIM, DEFAULT_HOP_WHEN, DEFAULT_TELL_UNIT, DURING, HOP_PLACES,
                              ENTRY_ORDERS, HOP_WHEN, LEARNED, READER, TELL_RETIRE, TELL_SENTENCE, TELL_UNITS,
                              VIA_QUERY, Mind, parse_hop_fire, parse_hops)
# Decision 46 (row A54): who reads the ask route's recall.
from jepa.mind.system import (CHECKS_READ, CHECKS_WORDS, READ_RECONSTRUCTED, READER_FORMS,  # noqa: E402
                              READER_LATENTS, READER_TEXT, TEXT_AFTER_FETCH, TEXT_ARCHIVE, TEXT_READS, TEXT_WORDS)

IDK = "I don't know"
KINDS = ER.KINDS
LINE_TYPES = ("fact", "noise", "update")

# A18's floor is the same questions through the same path with the consolidation adapter off, and
# the row says it must read 0.000. It is measured and not assumed -- the base model may know a
# told fact by luck, and a generator's name pool is not proof that it cannot -- so what is fixed
# here is how far above zero the floor may drift before the row is no longer readable off the
# file. 0.05 F1 is the same order as the shuffled floor this suite already reports.
CLOSED_BOOK_FLOOR_MAX = 0.05

# The bars, copied from the acceptance table of `docs/plan/endgame.md` so that a run prints
# pass or fail beside every number. A bar is changed there, with a measured reason, never here.
BARS = {
    "A1_f1": (0.75, "ge"), "A2_latest": (0.70, "ge"), "A2_stale": (0.20, "le"),
    "A3_abstain_recall": (0.70, "ge"), "A3_answer_rate": (0.85, "ge"), "A4_f1": (0.40, "ge"),
    "A5_noise_to_slow": (0.05, "le"), "A5_facts_from_slow": (0.90, "ge"),
    # A8 is the only row written as a *difference*: "beats single recall by >= 0.10 F1".
    "A8_gain": (0.10, "ge"),
    # A11's is the same shape against its own baseline: the same episodes with composition off.
    "A11_gain": (0.10, "ge"),
    # A18: closed-book F1 on told facts after sleep, from the consolidation adapter alone. Read on
    # ``f1_answerable`` -- "told facts", so the never-told questions are out of it -- of the arm
    # that has the adapter on, against the same cell of the arm that has it off (0.000 or the row
    # is unreadable) and of the recall path (the ceiling). Three clauses, three cells: the value,
    # the floor it must be measured over, and the stale clause, whose bar is the recall path's own
    # stale rate in this same run and so is passed to `row` rather than fixed here (as A12's
    # answer-fact clause is).
    "A18_closed_book": (0.30, "ge"),
    "A18_floor": (CLOSED_BOOK_FLOOR_MAX, "le"),
    "A18_stale": (None, "le"),
    # A12's first clause is A8's bar against the same floor, with the second recall keyed by the
    # reader's emitted query. Its second clause has **no fixed bar**: the emitted query is read
    # against the question's own key, measured on the same questions in the same run, so the bar
    # is passed to `row` and is None here -- and a run that did not measure the floor reports the
    # clause as unmeasured rather than as a pass.
    "A12_gain": (0.10, "ge"),
    "A12_answer_fact": (None, "gt"),
}

# A11's other clause is "A1/A2/A5 unchanged within their intervals". A1 and A2 have bootstrap
# intervals and are read against them; A5's two numbers are counts over lines and questions and
# carry none here, so they are read against the acceptance table's own like-for-like tolerance,
# the 0.02 A6 is judged at (`docs/plan/endgame.md`).
A11_A5_TOLERANCE = 0.02

# A12's unchanged clauses name their two sides after the two retrieval rules, not after A11's.
SIDES = ("learned", "single")


# --------------------------------------------------------------------------------------
# The unit of work: one memory's worth of lines, then its questions
# --------------------------------------------------------------------------------------

@dataclass
class Unit:
    """Lines told into one fresh memory, then questions asked of it.

    An episode is one unit. A4 is one unit holding every sentence of N articles, which is what
    makes it the open-domain row and not a longer episode.
    """

    uid: str
    source: str
    lines: list[dict] = field(default_factory=list)       # idx, text, type, fact_id, supersedes
    questions: list[dict] = field(default_factory=list)   # qid, question, answers, kind, support, stale_answers

    @property
    def texts(self) -> list[str]:
        return [ln["text"] for ln in self.lines]

    def lines_of(self, fact_ids) -> list[int]:
        """Indices of the lines that carry these fact ids, in the order they were told."""
        want = set(fact_ids)
        return [i for i, ln in enumerate(self.lines) if ln["fact_id"] in want]

    def chain(self, fact_ids) -> set[str]:
        """The support facts and every other version of them, followed through ``supersedes``.

        The shuffled floor draws from the lines this does *not* name. Without it an ``update``
        question's floor could be handed the fact's own earlier value, which is not a random
        other entry -- it is the stale answer, and the floor would be measuring the thing the
        row above it is trying to catch.
        """
        want, changed = set(fact_ids), True
        while changed:
            changed = False
            for ln in self.lines:
                pair = {ln["fact_id"], ln["supersedes"]} - {None}
                if len(pair) == 2 and (pair & want) and not pair <= want:
                    want |= pair
                    changed = True
        return want


def read_episodes(path, *, limit: int | None = None, limit_questions: int | None = None, seed: int = 0,
                  complement: bool = False) -> list[Unit]:
    """Episodes from a JSONL file in the schema fixed in the WP-E brief, validated.

    ``complement`` (``--limit-complement``, row A14's gate 1′) takes the episodes the seeded
    ``limit`` draw leaves **out**, in file order: fresh data from the same file for a gate whose
    first attempt already read the draw.

    ``lines`` are ordered by ``t``; ``support`` names fact ids, and a question whose support
    names a fact no line carries is refused here, because it would silently become unanswerable
    and depress a row without anybody seeing why.
    """
    units: list[Unit] = []
    for n, obj in enumerate(_jsonl(path), 1):
        for key in ("id", "lines", "questions"):
            if key not in obj:
                raise ValueError(f"{path}:{n} has no {key!r}")
        lines = []
        for j, ln in enumerate(sorted(obj["lines"], key=lambda x: (x.get("t", 0)))):
            if not str(ln.get("text", "")).strip():
                raise ValueError(f"{path}:{n} line {j} has no text")
            kind = ln.get("type", "fact")
            if kind not in LINE_TYPES:
                raise ValueError(f"{path}:{n} line {j} type {kind!r} is not one of {LINE_TYPES}")
            lines.append({"idx": j, "text": str(ln["text"]).strip(), "type": kind,
                          "fact_id": ln.get("fact_id"), "supersedes": ln.get("supersedes")})
        known = {ln["fact_id"] for ln in lines if ln["fact_id"]}
        questions = []
        for j, q in enumerate(obj["questions"]):
            kind = q.get("kind", "single")
            if kind not in KINDS:
                raise ValueError(f"{path}:{n} question {j} kind {kind!r} is not one of {KINDS}")
            support = list(q.get("support") or [])
            missing = [s for s in support if s not in known]
            if missing:
                raise ValueError(f"{path}:{n} question {j} needs fact(s) {missing} that no line carries")
            answers = [IDK] if kind == "idk" else list(q.get("answers") or [])
            if not answers:
                raise ValueError(f"{path}:{n} question {j} has no answers")
            questions.append({"qid": f"{obj['id']}-q{j}", "question": str(q["question"]).strip(), "answers": answers,
                              "kind": kind, "support": support,
                              "stale_answers": [s for s in (q.get("stale_answers") or []) if s]})
        if limit_questions is not None:
            questions = questions[:limit_questions]
        units.append(Unit(uid=str(obj["id"]), source=str(obj.get("source", "told")), lines=lines, questions=questions))
    if not units:
        raise ValueError(f"{path} holds no episodes")
    if complement and limit is None:
        raise ValueError("complement is the episodes a --limit draw leaves out: it needs --limit")
    if limit is not None and len(units) > limit:
        order = list(range(len(units)))
        random.Random(seed).shuffle(order)
        units = [units[i] for i in sorted(order[limit:] if complement else order[:limit])]
    elif complement:
        units = []                              # the draw took everything: nothing is left out
    if not units:
        raise ValueError(f"{path}: the --limit-complement of {limit} leaves no episode")
    return units


def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: not valid JSON: {exc}") from None


def squad_unit(tasks: list[dict], *, n_articles: int | None = None, limit_questions: int | None = None,
               seed: int = 0) -> Unit:
    """A4: every sentence of N test articles written into **one** memory, then their questions.

    Sentences are deduplicated by text, because the same paragraph feeds many questions and
    writing it twice would only strengthen one entry while counting as two. A question keeps the
    fact ids of its own support sentences, so the retrieval diagnostics work as they do for an
    episode.
    """
    groups: dict[str, list[dict]] = {}
    for t in tasks:
        groups.setdefault(str((t.get("meta") or {}).get("title") or "untitled"), []).append(t)
    names = sorted(groups)
    if n_articles is not None and len(names) > n_articles:
        random.Random(seed).shuffle(names)
        names = sorted(names[:n_articles])
    lines: list[dict] = []
    where: dict[str, str] = {}   # sentence -> fact id
    questions: list[dict] = []
    for name in names:
        for t in groups[name]:
            for fact in t["facts"]:
                fact = fact.strip()
                if fact and fact not in where:
                    fid = f"s{len(lines)}"
                    where[fact] = fid
                    lines.append({"idx": len(lines), "text": fact, "type": "fact", "fact_id": fid, "supersedes": None})
            support = [where[t["facts"][i].strip()] for i in t.get("support", []) if t["facts"][i].strip() in where]
            questions.append({"qid": t["id"], "question": t["question"], "answers": t["answers"], "kind": t["kind"],
                              "support": support,
                              "stale_answers": [s for s in ((t.get("meta") or {}).get("stale_answers") or []) if s]})
    if limit_questions is not None and len(questions) > limit_questions:
        random.Random(seed + 1).shuffle(questions)
        questions = sorted(questions[:limit_questions], key=lambda q: q["qid"])
    # The row is named for SQuAD but the unit is named for whatever source was actually read, so
    # a smoke run against another task file does not report its cells under "squad".
    source = Counter(t["source"] for t in tasks).most_common(1)[0][0] if tasks else "squad"
    return Unit(uid=f"{source}-{len(names)}-articles", source=source, lines=lines, questions=questions)


# --------------------------------------------------------------------------------------
# Running one unit
# --------------------------------------------------------------------------------------

@dataclass
class Options:
    k: int = 4
    seed: int = 0
    n_boot: int = 1000
    max_new_tokens: int = 24
    ask_chunk: int = 64
    floors: bool = True
    a5_controls: bool = True
    slow_only_answers: bool = True
    # A11: when the mind composes, run every unit a second time with composition off. Set False
    # for a block where the row does not apply (A4 is one memory of 2,000 sentences, and its
    # plain twin would double the most expensive block in the suite to bound a row about
    # episodes).
    compose_compare: bool = True
    # A12's comparison arms over **every** question (A1 and A2 at one recall, and the A8 rule).
    # Off in the A4 block for the same reason: both rows are read off the episodes, and asking
    # A4's questions a second and third time would pay the suite's most expensive block over
    # again to bound neither of them. A8's own twohop-cell arm is not gated on this and is what
    # it was before A12.
    other_rules: bool = True
    text_reader: object = None
    log: object = None
    # R4's dump (``--dump-think``): a `ThinkDump` fed from the system arm of every unit, or None.
    dump: object = None
    # The call route's dump (``--dump-call``): a `CallDump` fed from the system arm, or None.
    call_dump: object = None
    # Row A14, M4 (``--record-attr``): the attribute check's per-carrier scores in the records.
    record_attr: bool = False
    # Row A14 R4 (``--record-versions``): whether an older version was recalled, on update records.
    record_versions: bool = False

    def say(self, message: str) -> None:
        if self.log:
            self.log(message)


def score(unit: Unit, preds: list[str], *, arm: str, recalled: list[list] | None = None,
          support_entries: list[set] | None = None, support_each: list[list[set]] | None = None,
          via: list[dict] | None = None, sources: dict | None = None,
          queried: list | None = None, answered: list | None = None,
          corrected: list | None = None) -> list[dict]:
    """One record per question: the prediction, how it scored, and what was recalled for it.

    The keys ``em``, ``f1``, ``abstained``, ``stale``, ``kind`` and ``source`` are the ones
    `eval_reader.summarise` reads, so every cell of every arm is summarised by one function;
    ``contains`` and ``stale_contains`` are row A14's and are summarised beside them by
    `contains_metrics`, on every arm, because a floor and a ceiling have to be read with the
    same scorer as the value they bound.

    ``support_each`` is the entries of each support fact *separately*, in the order the episode
    lists them -- for a ``twohop`` question that is the bridge and then the fact that answers it,
    and the two are what A8 moves apart. ``via`` maps a recalled entry id to the entry that
    pulled it in, so a record says not only what came back but which round brought it.

    ``sources`` maps a live entry id to its ``told``/``inferred`` bit (row A11). `types.Recall`
    carries no such field -- it is a contract three packages are built against and the source bit
    is metadata, never retrieval -- so the evaluator resolves it through the memory once per unit
    and records it per question. It is what says whether an answer came out of a composite.

    ``queried`` is the ``Answer`` of each question on an arm asked with the **learned hop**, and
    None on every other arm -- the same rule as ``sources`` above: an arm that emitted no query
    must not read as an arm whose query found nothing. From it come the six ``query_*`` fields
    (row A12), which say what the emitted query's own recall returned *whether or not the
    reader's context had room for it*. Without them the difference between a query that asked for
    the wrong thing and one that asked too late is only visible by elimination, which is what
    made the first A12 run unreadable (`docs/log/2026-09-19.md`).

    ``answered`` is the ``Answer`` of each question on an arm of **row A14**, and None everywhere
    else -- so a run at ``--answerer reader`` writes exactly the record it wrote before. From it
    come ``answerer`` and ``reconstructed``: the words the bridge was actually shown, which is the
    only way to tell a wrong answer that was read wrong from one that was reconstructed wrong. The
    three ``*_reconstruct*`` counts beside them are that read made cheap -- how many of the
    reconstructions handed over belonged to a support entry and how many of *those* contain the
    gold answer string -- and they are counts, not rates, because the report sums them and divides
    once. They are None on an arm whose words did not come from a recall at all (the gold-text
    ceiling and the shuffled floor both answer `Mind.answer_from_texts`, which recalls nothing),
    where a zero would read as a reconstruction that lost the answer.

    ``corrected`` is the ``Answer`` of each question on an arm asked with **row A19's corrector**
    and None everywhere else, by the same rule as ``queried`` and ``answered``: an arm that never
    corrected anything must not read as one whose corrector changed nothing. From it come
    ``draft`` -- what the reader said before the correction, out of ``Answer.correction`` -- and
    that draft's own ``draft_f1``, ``draft_em`` and ``draft_contains`` against this question's
    gold. Those three are the whole point: the record already holds the corrected answer's
    scores, and a mechanism is judged by the pair (of the questions it got wrong, how many it
    made right; of the ones it got right, how many it broke), which cannot be computed from one
    side of it. They are None on a question the corrector did not run on -- a refusal, or one
    that recalled nothing -- where a 0.0 would be counted as a draft it ruined.

    ``bridge_new_tokens`` and ``bridge_seconds`` are read off the ``Answer`` if it carries them
    and are None otherwise: `system.Answer` has no field for either today (its ``seconds`` is the
    whole ask, retrieval included), and a fabricated token count in an artefact is worse than a
    missing one. The bridge's own totals are in the block's ``bridge`` object.
    """
    out = []
    for i, (q, pred) in enumerate(zip(unit.questions, preds)):
        stale = q["stale_answers"]
        got = [] if recalled is None else list(recalled[i])
        want = set() if support_entries is None else support_entries[i]
        here = {r.entry_id for r in got}
        hit = bool(want & here)
        each = [] if support_each is None else support_each[i]
        came = {} if via is None else (via[i] or {})
        # None, not an empty list: an arm whose sources were never resolved must not read as an
        # arm that recalled no composite.
        from_where = None if sources is None else [sources.get(r.entry_id, "gone") for r in got]
        # Row A12. ``query_sims`` is every entry the emitted query's round brought back over the
        # hop floor, by id, the ones with no room included (`Mind.hop`); ``query_key`` is None
        # when no query was emitted at all, which is what an empty first recall does.
        asked = None if queried is None else queried[i]
        sims = {} if asked is None else dict(asked.query_sims)
        found = set(sims)
        best = max(sims.values(), default=None)
        on_support = max((sims[e] for e in want if e in sims), default=None)
        # Row A14. ``said`` is aligned with ``got`` entry by entry (`system.Answer.reconstructed`
        # is in the recalled order), so a reconstruction can be attributed to the entry it came
        # from; when the two lengths disagree the words were not a recall's -- the gold-text
        # ceiling and the shuffled floor -- and the support counts are None rather than zero.
        spoke = None if answered is None else answered[i]
        said = None if spoke is None else spoke.reconstructed
        # Row A19. ``mended`` is the ``Answer`` on an arm that ran the corrector; ``audit`` is
        # None on every question of that arm it did not run on, which is where the draft fields
        # below stay None.
        mended = None if corrected is None else corrected[i]
        audit = None if mended is None else mended.correction
        draft = None if not audit else audit.get("draft")
        # ...and the recency collapse in front of it (row A14, ``--bridge-collapse``): the words
        # are the *survivors'*, so the alignment is against those and not against the recall. It
        # is the recall itself wherever the collapse did not run, which is every arm before this
        # existed, so nothing already measured is read differently.
        collapsed = None if spoke is None else getattr(spoke, "bridge_collapsed", None)
        shown = got if not collapsed else [r for r in got if r.entry_id not in set(collapsed)]
        aligned = said is not None and len(said) == len(shown)
        mine = [j for j, r in enumerate(shown) if r.entry_id in want] if aligned else []
        out.append({
            "query_emitted": None if asked is None else asked.query_key is not None,
            "query_best_sim": None if best is None else round(float(best), 4),
            "query_n_candidates": None if asked is None else len(sims),
            "query_n_added": None if asked is None else sum(1 for r in got if came.get(r.entry_id) == VIA_QUERY),
            # None, like ``support_recalled``, when the question names no support fact: there is
            # nothing for the query to have found, and a False there would be counted as a miss.
            "query_found_support": None if asked is None or not want else bool(want & found),
            "query_found_support_each": None if asked is None else [float(bool(s & found)) for s in each],
            "query_support_sim": None if on_support is None else round(float(on_support), 4),
            "recalled_sources": from_where,
            "n_inferred_recalled": None if from_where is None else sum(1 for s in from_where if s == "inferred"),
            "unit": unit.uid, "id": q["qid"], "arm": arm, "source": unit.source, "kind": q["kind"],
            "pred": pred, "em": ER.exact_match(pred, q["answers"]), "f1": ER.token_f1(pred, q["answers"]),
            # Row A14's scorer, on every record of every arm (`jepa.mind.data.contains`): the
            # gold string inside the answer, whole-token at both ends. The span scorers above
            # cannot read a sentence -- the bridge on the *gold told lines* reads 0.521 F1 --
            # and the reader's rows are unaffected, because a span contains itself.
            "contains": CONTAINS(pred, q["answers"]),
            "abstained": float(ER.is_abstention(pred)),
            "stale": float(bool(stale) and ER.exact_match(pred, stale) == 1.0),
            # ...and its stale twin: an answer holding the value the fact used to have and
            # **not** the one it has now. The second half is what keeps "you lived in Veldhorst
            # and now live in Almen" a right answer, which under exact match could not arise.
            "stale_contains": float(bool(stale) and CONTAINS(pred, stale) == 1.0
                                    and CONTAINS(pred, q["answers"]) == 0.0),
            "n_recalled": len(got), "n_support_entries": len(want),
            "support_recalled": None if not want else float(hit),
            "support_recalled_each": [float(bool(s & here)) for s in each],
            "support_recalled_all": None if not each else float(all(bool(s & here) for s in each)),
            "n_expanded": sum(1 for r in got if came.get(r.entry_id) is not None),
            "recalled_ids": [r.entry_id for r in got], "recalled_sims": [round(float(r.sim), 4) for r in got],
            "recalled_via": [came.get(r.entry_id) for r in got],
        })
        if asked is not None and getattr(asked, "hop_added_first_look", None) is not None:
            # Row A31's like-for-like cost: a second-look answer replaced a first look whose hop
            # (before the answer or inside it) may have added entries too. Only on such answers,
            # so every other record is the one it always was; `_entries_added` sums the two.
            out[-1]["hop_added_first_look"] = int(asked.hop_added_first_look)
        if asked is not None and getattr(asked, "hop_steps", None) is not None:
            # Row A31, only on an arm asked with the hop during the answer, so every other arm
            # writes the record it always wrote. ``hop_fired`` counts either look's decode: a
            # second-look answer replaced a first look that may have fired too.
            first = getattr(asked, "hop_steps_first_look", None)
            out[-1].update({
                "hop_fired": bool(asked.hop_steps) or bool(first),
                "hop_steps": list(asked.hop_steps),
                "hop_steps_first_look": None if first is None else list(first),
                # The answer's own look, as ``query_n_added`` is; the first look's is beside it.
                "hop_added": int(asked.hop_added or 0),
                # Entries the reader pushed out or could not fit to take the hop's, over both
                # looks; 0 while its cap and the system's agree (`Mind._read_during`), so anything
                # else is a finding.
                "hop_dropped": int(getattr(asked, "hop_dropped", None) or 0),
                "hop_query_fallbacks": getattr(asked, "hop_query_fallbacks", None),
            })
        if corrected is not None:
            out[-1].update({
                # Whether the corrector ran on this question at all, and what it did. None on a
                # refusal and on a question that recalled nothing, which is what a rate over
                # "answers the corrector saw" has to leave out of its denominator.
                "corrected": None if mended is None else mended.corrected,
                "correction": audit,
                "correction_ran": audit is not None,
                "correction_changed": None if audit is None else bool(audit.get("changed")),
                "draft": draft,
                "draft_em": None if draft is None else ER.exact_match(draft, q["answers"]),
                "draft_f1": None if draft is None else ER.token_f1(draft, q["answers"]),
                "draft_contains": None if draft is None else CONTAINS(draft, q["answers"]),
            })
        if answered is not None:
            out[-1].update({
                "answerer": spoke.answerer,
                "reconstructed": None if said is None else list(said),
                "n_reconstructed": None if said is None else len(said),
                "reconstructed_chars": None if said is None else sum(len(t) for t in said),
                "n_support_reconstructed": len(mine) if aligned and _fidelity_gold(q["answers"]) else None,
                "n_support_reconstructed_with_answer":
                    _has_answer(said, mine, q["answers"]) if aligned else None,
                "bridge_new_tokens": getattr(spoke, "bridge_new_tokens", None),
                "bridge_seconds": getattr(spoke, "bridge_seconds", None),
                # The grounding check, when the `Answer` carries it: what the model actually said
                # before the check, how much of it was in the words it was shown, and whether the
                # check replaced the answer with a refusal. ``getattr`` because this evaluator has
                # to run either side of that change, and because a missing field must read as "not
                # measured" and never as "nothing was replaced".
                "bridge_raw": getattr(spoke, "bridge_raw", None),
                "bridge_grounding": getattr(spoke, "bridge_grounding", None),
                "bridge_replaced": getattr(spoke, "bridge_replaced", None),
                # The reader's gate (``--bridge-gate reader``): True when the reader refused and
                # the bridge was never asked this question, False when it let it through, None
                # when no gate ran -- the reader arm, ``--bridge-gate none``, and a question that
                # recalled nothing. ``getattr`` for the reason the three fields above use it.
                "bridge_gated": getattr(spoke, "bridge_gated", None),
                # The recency collapse: which recalled entries were kept out of what the bridge
                # was shown, how many, and how many of *those* were a support entry. The last is
                # the read the row needs on the update cell -- on a changed fact the superseded
                # value is not a support fact, so a dropped non-support entry is the rule working
                # and a dropped support entry is its price -- and it is a count per question so
                # the report can sum and divide once. None wherever the collapse did not run
                # (the reader arm, --no-bridge-collapse, the text arms, a gated question and a
                # question that recalled nothing), where a 0 would read as "it looked and found
                # nothing to drop".
                "bridge_collapsed": None if collapsed is None else list(collapsed),
                "n_bridge_collapsed": None if collapsed is None else len(collapsed),
                "n_bridge_collapsed_support": None if collapsed is None else
                sum(1 for e in collapsed if e in want),
                # What the check cost, per question: the raw text scored against this question's
                # own gold, so a replaced answer that was right is countable. None when nothing
                # was replaced, so the report's denominator is the replacements.
                "bridge_raw_f1": _raw_f1(getattr(spoke, "bridge_raw", None),
                                         getattr(spoke, "bridge_replaced", None), q["answers"]),
            })
    return out


def _raw_f1(raw, replaced, answers: list[str]) -> float | None:
    """The F1 of what the bridge said *before* the grounding check replaced it, or None.

    Only on a replaced answer, and only when the check reported one: the number exists to price
    the check ("of the answers it turned into a refusal, how many were right"), and computing it
    on answers nothing replaced would fold the arm's own score back into its cost.
    """
    if not replaced or raw is None:
        return None
    return float(ER.token_f1(str(raw), answers))


def _fidelity_gold(answers: list[str]) -> list[str]:
    """The gold strings a reconstruction can be checked against, normalised, or an empty list.

    Empty on a question whose gold answer is the abstention: "I don't know" is a class and not a
    string a memory could carry (`eval_reader`'s scorer treats it as one), so counting it would
    put the unanswerable questions into a fidelity rate that is about facts.
    """
    if any(ER.is_abstention(a) for a in answers):
        return []
    return [g for g in (ER.normalize_answer(a) for a in answers) if g]


def _has_answer(said: list[str], which: list[int], answers: list[str]) -> int | None:
    """Of the reconstructions at ``which``, how many contain one of the gold answer strings.

    Normalised on both sides by the scorer's own rule (`eval_reader.normalize_answer`: lower case,
    no punctuation, no articles) and matched as a **substring**, because a reconstruction is a
    sentence and the answer is a span inside it. None where there is no gold string to look for,
    which keeps the numerator and the denominator of the report's rate over the same questions.
    """
    golds = _fidelity_gold(answers)
    if not golds:
        return None
    return sum(1 for j in which if any(g in ER.normalize_answer(said[j]) for g in golds))


def run_unit(mind: Mind, unit: Unit, opts: Options) -> dict:
    """Tell one unit into a fresh memory, sleep once, ask everything, and measure the rest."""
    questions = [q["question"] for q in unit.questions]
    # A seeded generator that does not depend on PYTHONHASHSEED: ``hash`` of a string is salted
    # per process, and a control drawn from it would differ between two runs of the same command.
    rng = np.random.default_rng(int(hashlib.sha256(f"{opts.seed}|{unit.uid}".encode()).hexdigest()[:8], 16))
    mind.reset_memory()
    records: dict[str, list[dict]] = {}

    # The system's own floor, and the only one that costs nothing: with an empty memory every
    # question recalls nothing and `Mind.ask` short-circuits, so the reader is never called.
    if opts.floors and questions:
        empty = [a.text for a in _ask(mind, questions, opts)]
        records["empty_memory"] = score(unit, empty, arm="empty_memory")

    t0 = time.time()
    tells = mind.tell_many(unit.texts)
    told_seconds = time.time() - t0
    line_entries = [t.entry_ids for t in tells]
    line_latents = [[np.asarray(e.latents) for e in t.encoded] for t in tells]
    line_keys = [[np.asarray(e.key) for e in t.encoded] for t in tells]
    line_actions = [[w.action for w in t.writes] for t in tells]
    sleep_report = mind.sleep()
    opts.say(f"  {unit.uid}: told {len(unit.lines)} lines in {told_seconds:.0f}s, slept "
             f"(consolidated {sleep_report.consolidated}, evicted {sleep_report.evicted}, kept {sleep_report.kept})")

    support_entries, support_lines, support_each, banned_lines = [], [], [], []
    for q in unit.questions:
        idx = unit.lines_of(q["support"])
        support_lines.append(idx)
        support_entries.append({e for i in idx for e in line_entries[i]})
        # Each support fact on its own, in the episode's own order: for a twohop that is the
        # bridge first (`jepa.mind.data`, meta ``bridge_first``) and then the fact it points at.
        support_each.append([{e for i in unit.lines_of([fid]) for e in line_entries[i]} for fid in q["support"]])
        banned_lines.append(set(unit.lines_of(unit.chain(q["support"]))))

    cells = {"support_entries": support_entries, "support_each": support_each}
    # Row A14: who turns the recall into words. Everything above this line is identical at either
    # answerer, which is what makes the two arms a comparison; ``answered`` is passed only when
    # the bridge is the configured arm, so a reader run writes the record it wrote before.
    bridged = mind.answerer == BRIDGE
    # Row A19, by the same rule as ``answered``: passed only when the corrector is configured, so
    # a run at --correct off writes exactly the record it wrote before this existed.
    correcting = mind.correct != CORRECT_OFF
    answers = _ask(mind, questions, opts)
    records["true"] = score(unit, [a.text for a in answers], arm="true", recalled=[a.recalled for a in answers],
                            via=[a.via for a in answers], sources=_sources(mind),
                            queried=answers if mind.hops == LEARNED else None,
                            answered=answers if bridged else None,
                            corrected=answers if correcting else None, **cells)
    for qi, (rec, a) in enumerate(zip(records["true"], answers)):
        if opts.record_versions:
            # Row A14 R4, only when asked, as an added key: every other record is unchanged.
            rec.update(version_fields(unit, unit.questions[qi], a, line_entries, support_entries[qi]))
        rec["seconds"] = round(a.seconds, 4)
        # Per look, so the next calibration of a fire rule needs no intervals (the two gaps
        # logged on 2026-09-23 at 20:50 and 23:30): p_abstain and the query's cosines, each look.
        rec.update(look_fields(mind.memory, a))
        # Only on a second-look answer, as an added key: every other record is unchanged.
        rec.update(first_look_ids(a))
        # The call route's decision or score, only where one was made (`call_fields`).
        rec.update(call_fields(a))
        # Row A14, M3's binding check, only where it judged the answer (`bind_fields`).
        rec.update(bind_fields(a))
        # Row A14, M4's attribute check, the same way (`attr_fields`).
        rec.update(attr_fields(a, scores=opts.record_attr))
        # Decision 46's text reader, only where it read (`text_read_fields`).
        rec.update(text_read_fields(a))
    if opts.dump is not None:
        opts.dump.add(mind, unit, answers, support_each)
    if opts.call_dump is not None:
        opts.call_dump.add(unit, answers)

    # Row A18, on this one memory and at this one moment: the same questions with the memory
    # switched off entirely, in two arms that differ in exactly one thing. Not gated on
    # ``--no-floors`` -- the second arm *is* the row's floor, the way ``single_recall`` is A8's,
    # and the row cannot be read without it. Neither arm touches the memory, so the recall arm
    # above is unaffected and the three are comparable question by question.
    if mind.consolidate_weights and questions:
        opts.say(f"  {unit.uid}: A18 closed book, with the consolidation adapter and without it")
        for arm, on in (("closed_book_weights", True), ("closed_book_base", False)):
            said = mind.ask_closed_book(questions, adapter=on, max_new_tokens=opts.max_new_tokens)
            records[arm] = score(unit, [a.text for a in said], arm=arm)
            for rec, a in zip(records[arm], said):
                # Which arm this record is, off the ``Answer`` and not off the loop, so a record
                # read on its own can never be taken for the other one.
                rec["closed_book"] = a.closed_book

    # A14's comparison arm, on this one memory: the latent reader, asked the same questions the
    # bridge was just asked. Not gated on ``--no-floors`` -- it is the row itself, the way
    # ``single_recall`` is A8's and A12's, and the row cannot be read without it.
    if bridged and questions:
        opts.say(f"  {unit.uid}: A14 comparison arm (the latent reader on the same memory)")
        records["latent_reader"] = _reader_arm(mind, unit, questions, opts, cells)

    # A8 and A12. The same questions, the same memory, asked again under the other retrieval
    # rules: the numbers the rows subtract have to be produced by one run or they are not
    # comparable. Not gated on ``--no-floors`` -- these are the rows themselves.
    #
    # The single-recall arm is the twohop cell at ``--hops 2`` (all A8 needs) and **every**
    # question at ``--hops learned``, because A12 also reads A1 and A2 off it: the learned hop
    # changes what every question is handed, not only a two-hop one, and a row that claimed a
    # two-hop gain while the told facts fell would not have earned it. ``other_rules`` is off in
    # the A4 block, which then keeps the twohop cell it always had.
    two = [i for i, q in enumerate(unit.questions) if q["kind"] == "twohop"]
    learned = mind.hops == LEARNED and opts.other_rules
    base = list(range(len(unit.questions))) if learned else two
    if mind.hops != 1 and base:
        records["single_recall"] = _other_rule(mind, unit, questions, opts, base, hops=1,
                                               arm="single_recall", cells=cells)
    # A12's third rule: the A8 expansion, on the twohop cell, so all three sit in one run.
    if learned and two:
        records["expand_recall"] = _other_rule(mind, unit, questions, opts, two, hops=2,
                                               arm="expand_recall", cells=cells)
        # ...and the row's **floor**: the same hop with the reader's query replaced by a seeded
        # random unit vector of the same dimension (`Mind.random_query`). Same floor, same hop_k,
        # same cap, same second look: the one thing that changes is what was asked for, which is
        # the whole of what the row claims. The twohop cell alone -- the floor bounds the gain and
        # the answer-fact clause, both of which are read there, and a second pass over every
        # question would pay for nothing the row is judged on.
        records["random_query"] = _other_rule(mind, unit, questions, opts, two, hops=LEARNED,
                                              arm="random_query", cells=cells, random_query=opts.seed)

    if opts.floors and questions and mind.reader_form == READER_TEXT:
        # Decision 46 (row A54): the floors are the **text reader's** -- nothing; the first unit's words of lines
        # drawn as the latent floor draws them, but per question and sized from the first look (`_shuffled_lines`'s
        # ``per_question``), so every text arm reads the same lines whatever its reader then did, and not the latents
        # run's lines (whose draw is sized from L's final look); the support lines' units as told, which are what
        # the archive holds for them. The latent reader's are the latents run's.
        records["closed_book"] = score(unit, _read_words(mind, questions, [[] for _ in questions], opts),
                                       arm="closed_book")
        picks = _shuffled_lines(answers, line_latents, banned_lines, rng, opts.k, per_question=f"{opts.seed}|{unit.uid}")
        records["shuffled"] = score(unit, _read_words(mind, questions, [[tells[j].sentences[0] for j in one]
                                                                        for one in picks], opts), arm="shuffled")
        gold = [[s for i in idx for s in tells[i].sentences][-(mind.max_entries or 8):] for idx in support_lines]
        records["gold"] = score(unit, _read_words(mind, questions, gold, opts), arm="gold")
    if opts.floors and questions:
        if mind.reader_form != READER_TEXT:
            # Closed book: the same reader with nothing recalled. Unlike `empty_memory` this one can
            # fail, which is what makes it a floor: if the answers are here, the memory carried nothing.
            records["closed_book"] = score(unit, _read(mind, questions, [[] for _ in questions], opts),
                                           arm="closed_book")
            shuffled = _shuffled_memories(answers, line_latents, banned_lines, rng, opts.k)
            records["shuffled"] = score(unit, _read(mind, questions, shuffled, opts), arm="shuffled")
            gold = [[z for i in idx for z in line_latents[i]][-(mind.max_entries or 8):] for idx in support_lines]
            records["gold"] = score(unit, _read(mind, questions, gold, opts), arm="gold")
        sentences = [[unit.lines[i]["text"] for i in idx] for idx in support_lines]
        if opts.text_reader is not None:
            preds = opts.text_reader.answer_batch(questions, sentences, max_new_tokens=opts.max_new_tokens)
            records["text"] = score(unit, list(preds), arm="text")
        if bridged:
            # A14's ceiling: the same instruct model reading the gold told lines, with no
            # reconstruction between them and it. The gap to the bridge arm is the round trip.
            opts.say(f"  {unit.uid}: A14 ceiling (the bridge on the gold told lines)")
            told = _from_texts(mind, questions, sentences, opts)
            records["bridge_gold_text"] = score(unit, [a.text for a in told], arm="bridge_gold_text", answered=told)
            # ...and A14's floor: the **same entries** the reader's shuffled floor was handed,
            # put into words by the same reader and given to the same model. Drawn once above, so
            # the two floors bound their two arms with one draw and not two.
            opts.say(f"  {unit.uid}: A14 floor (the bridge on a shuffled recall's reconstructions)")
            other = _from_texts(mind, questions, _reconstruct_all(mind, shuffled, opts), opts)
            records["bridge_shuffled"] = score(unit, [a.text for a in other], arm="bridge_shuffled", answered=other)

    gate = _gate_accounting(mind, unit, line_entries, line_actions, line_keys, line_latents, support_entries,
                            opts, records)
    out = {"unit": unit.uid, "source": unit.source, "n_lines": len(unit.lines), "n_questions": len(questions),
           "records": records, "gate": gate, "told_seconds": told_seconds,
           "sleep": {"consolidated": sleep_report.consolidated, "superseded": sleep_report.superseded,
                     "merged": sleep_report.merged, "evicted": sleep_report.evicted, "kept": sleep_report.kept,
                     "routes": dict(sleep_report.detail.get("routes", {}))},
           "memory": mind.memory.stats()}
    if mind.tell_unit == TELL_RETIRE:
        # Row A14 T2: every correction, what it retired, and the told line of each, so the
        # compare can say whether a retirement took the true older version (`scripts/t2_compare.py`).
        where: dict = {}
        for i, ids in enumerate(line_entries):
            for e in ids:
                if e is not None:
                    where.setdefault(e, i)
        out["retirements"] = [{**r, "line": where.get(r["entry_id"]), "retired_line": where.get(r["retired"])}
                              for r in mind.retirements]
    if mind.consolidate_weights:
        out["consolidate"] = _weights_counts(unit, sleep_report)
    if mind.composes:
        out["compose"] = _compose_counts(mind, sleep_report)
        if opts.compose_compare:
            plain, plain_gate = _plain_unit(mind, unit, opts)
            records["no_compose"] = plain
            out["gate_no_compose"] = plain_gate
    return out


def _weights_counts(unit: Unit, sleep_report) -> dict:
    """What row A18's sleep trained on, and the check that it was not the questions.

    The sentences themselves are in the `SleepReport` (`Mind.consolidate`), so the leak check is
    made here, where the unit's questions are, rather than asserted anywhere: of this episode's
    questions, how many appear in the text the adapter was trained on. It is a count in the
    artefact and not an assertion in a comment, because "we did not train on the questions" is a
    claim, and a claim with no field cannot be checked by anybody reading the file.

    The adapter trains on the reader's **reconstructions of consolidated entries**, which are
    statements; a gold answer is in them by design -- that is the fact -- and a question is not,
    which is why only the question strings are looked for.
    """
    got = dict(sleep_report.detail.get("weights") or {})
    texts = [str(t) for t in got.pop("texts", [])]
    asked = [q["question"].strip().lower() for q in unit.questions if q["question"].strip()]
    leaked = sorted({q for q in asked if any(q in t.lower() for t in texts)})
    return {**got, "n_texts": len(texts), "sample": texts[:3],
            "questions_in_training_text": len(leaked), "leaked_questions": leaked[:5],
            "what": "the reader's reconstructions of the entries this sleep consolidated, and nothing else: no "
                    "question, no gold answer and no line of the episode as it was told"}


def _other_rule(mind: Mind, unit: Unit, questions: list[str], opts: Options, which: list[int], *,
                hops, arm: str, cells: dict, random_query: int | None = None) -> list[dict]:
    """The same questions on the same memory under another retrieval rule (A8's and A12's arms).

    ``touch=False``: retrieval use is a consolidation route, and a baseline arm that moved the
    memory it is a baseline for would not be one. Scored over the whole unit and returned for
    ``which`` alone, so the record ids line up with the questions they belong to.

    ``random_query`` is A12's floor: the seed the emitted queries are replaced from for this arm
    and this arm only, restored in a ``finally`` so a raised exception cannot leave the system
    under test asking for random vectors.
    """
    preds = ["" for _ in unit.questions]
    got: list[list] = [[] for _ in unit.questions]
    vias: list[dict] = [{} for _ in unit.questions]
    asked: list = [None for _ in unit.questions]
    was = mind.random_query_seed
    if random_query is not None:
        mind.random_query_seed = int(random_query)
    try:
        answers = _ask(mind, [questions[i] for i in which], opts, hops=hops, touch=False)
    finally:
        mind.random_query_seed = was
    for i, a in zip(which, answers):
        preds[i], got[i], vias[i], asked[i] = a.text, a.recalled, a.via, a
    # Both of this function's callers ask at 1 or 2, where no query is emitted; the test is here
    # rather than assumed so that an arm added at ``learned`` carries its query diagnostics
    # instead of silently reporting None for them.
    rows = score(unit, preds, arm=arm, recalled=got, via=vias,
                 queried=asked if hops == LEARNED else None,
                 corrected=asked if mind.correct != CORRECT_OFF else None, **cells)
    for i in which:
        # Decision 46: what the text reader was handed on this arm too (`text_read_fields`; nothing at latents),
        # so a reconstruction read anywhere is counted.
        rows[i].update(text_read_fields(asked[i]))
    return [rows[i] for i in which]


def _reader_arm(mind: Mind, unit: Unit, questions: list[str], opts: Options, cells: dict) -> list[dict]:
    """Row A14's comparison arm: the same questions on the same memory, answered by the reader.

    ``touch=False`` for the reason `_other_rule` gives -- retrieval use is a consolidation route,
    and an arm that moved the memory it is an arm of would not be one. Retrieval is identical to
    the bridge's by construction (`Mind.ask_many`: the answerer changes only who reads), so the
    record's ``recalled_ids`` are the bridge arm's and the two scores differ by the mouth alone.
    """
    answers = _ask(mind, questions, opts, touch=False, answerer=READER)
    return score(unit, [a.text for a in answers], arm="latent_reader", recalled=[a.recalled for a in answers],
                 via=[a.via for a in answers], sources=_sources(mind),
                 queried=answers if mind.hops == LEARNED else None, answered=answers,
                 corrected=answers if mind.correct != CORRECT_OFF else None, **cells)


def _from_texts(mind: Mind, questions: list[str], texts: list[list[str]], opts: Options) -> list:
    """`Mind.answer_from_texts` in chunks: A14's gold-text ceiling and its shuffled floor.

    Neither arm recalls anything, so neither can touch the memory; the chunking is the bridge's
    own batching one level up, and it keeps a partial artefact honest on a block that dies.
    """
    out: list = []
    for s in range(0, len(questions), opts.ask_chunk):
        out.extend(mind.answer_from_texts(questions[s:s + opts.ask_chunk], texts[s:s + opts.ask_chunk]))
        if len(questions) > opts.ask_chunk:
            opts.say(f"    answered from text {min(s + opts.ask_chunk, len(questions))}/{len(questions)}")
    return out


def _reconstruct_all(mind: Mind, memories: list[list], opts: Options) -> list[list[str]]:
    """The reader's words for every latent set in ``memories``, one batched call per chunk.

    The shuffled floor of row A14 needs exactly what the bridge arm needs -- recalled vectors put
    back into words by the reader -- so it goes through the same `Mind._reconstruct` the ask path
    uses, flattened so a question with four entries costs one call and not four.
    """
    out: list[list[str]] = []
    for s in range(0, len(memories), opts.ask_chunk):
        chunk = memories[s:s + opts.ask_chunk]
        flat = mind._reconstruct([z for one in chunk for z in one])
        at = 0
        for one in chunk:
            out.append(flat[at:at + len(one)])
            at += len(one)
        if len(memories) > opts.ask_chunk:
            opts.say(f"    reconstructed {min(s + opts.ask_chunk, len(memories))}/{len(memories)}")
    return out


def _sources(mind: Mind) -> dict:
    """Every live entry id to its ``told``/``inferred`` bit, in one pass over both stores.

    Read once per unit and handed to ``score``; the alternative is `LatentMemory.entry` per
    recalled entry, which is a scan of the metadata each time.
    """
    return {m.entry_id: m.source for store in (mind.memory.fast, mind.memory.slow) for m in store.meta}


def _compose_counts(mind: Mind, sleep_report) -> dict:
    """What composition did to this unit: what the sleep wrote, and what is left in the memory."""
    stats = mind.memory.stats()
    detail = sleep_report.detail
    return {"on": True, "k": mind.memory.config.compose_k, "min_sim": mind.memory.config.compose_min_sim,
            "strength": mind.memory.config.compose_strength, "max": mind.memory.config.compose_max,
            # The reader's context reserved for a composite, which is a retrieval setting and not
            # a stored one, and the reason a told entry's recall cannot move with the mechanism.
            "slots": mind.compose_slots,
            # Written at the sleep this unit took, and of those, how many reached the slow store
            # in that same sleep because both their parents were already there.
            "written": int(detail.get("composed", 0)),
            "consolidated": int(detail.get("composed_consolidated", 0)),
            # Pairs whose composite was already an address in the memory (``dup_key_sim``): the
            # dedup that stops a composite from shadowing the parent it was made from.
            "skipped_duplicate": int(detail.get("composed_skipped", 0)),
            # What became of a composite when its evidence stopped saying what it said (the
            # cascades of 2026-09-19). A run whose stale-answer rate is still up needs to know
            # whether nothing was superseded or whether nothing cascaded.
            "dropped": {name: int(stats[f"n_composites_dropped_{name}"])
                        for name in ("superseded", "updated", "evicted", "duplicate")},
            "reparented": int(stats["n_composites_reparented"]),
            "n_composed_total": stats["n_composed"], "n_fast_inferred": stats["n_fast_inferred"],
            "n_slow_inferred": stats["n_slow_inferred"]}


def _plain_unit(mind: Mind, unit: Unit, opts: Options) -> tuple[list[dict], dict]:
    """A11's baseline: the same unit, from scratch, with composition switched off.

    The whole unit is replayed rather than the questions re-asked, because a composite is written
    at sleep and there is no memory in which it both exists and does not. Only the system's own
    arm is scored here -- the floors and the ceilings above are properties of the reader and the
    data, identical under both settings, and paying for them twice would double the suite to
    bound one row. The gate accounting *is* repeated, because A11's second clause is that A5 has
    not moved.
    """
    was = mind.set_compose(False)
    # ...and no second training pass on the way through (row A18). This arm sleeps over the same
    # episode a second time, and an adapter trained twice on one episode would put A18's number
    # above what one sleep buys while A11's baseline paid for it.
    trained, mind.consolidate_weights = mind.consolidate_weights, False
    try:
        mind.reset_memory()
        tells = mind.tell_many(unit.texts)
        line_entries = [t.entry_ids for t in tells]
        line_actions = [[w.action for w in t.writes] for t in tells]
        line_keys = [[np.asarray(e.key) for e in t.encoded] for t in tells]
        line_latents = [[np.asarray(e.latents) for e in t.encoded] for t in tells]
        mind.sleep()
        support_entries = [{e for i in unit.lines_of(q["support"]) for e in line_entries[i]} for q in unit.questions]
        support_each = [[{e for i in unit.lines_of([fid]) for e in line_entries[i]} for fid in q["support"]]
                        for q in unit.questions]
        answers = _ask(mind, [q["question"] for q in unit.questions], opts)
        rows = score(unit, [a.text for a in answers], arm="no_compose", recalled=[a.recalled for a in answers],
                     via=[a.via for a in answers], sources=_sources(mind),
                     queried=answers if mind.hops == LEARNED else None,
                     support_entries=support_entries, support_each=support_each)
        # No floors, no A5 controls and no slow-only reading: the baseline is the system's own
        # arm and the two gate rates A11's second clause compares.
        quiet = replace(opts, floors=False, a5_controls=False, slow_only_answers=False)
        gate = _gate_accounting(mind, unit, line_entries, line_actions, line_keys, line_latents, support_entries,
                                quiet, {})
    finally:
        mind.set_compose(was)
        mind.consolidate_weights = trained
    return rows, gate


def _ask(mind: Mind, questions: list[str], opts: Options, *, hops: int | None = None, touch: bool = True,
         answerer: str | None = None) -> list:
    """Ask in chunks, with the ``Mind``'s own ``hops`` and ``answerer`` unless an arm asks for
    another (A8 and A12 ask for a retrieval rule, A14 for a mouth)."""
    out = []
    for s in range(0, len(questions), opts.ask_chunk):
        out.extend(mind.ask_many(questions[s:s + opts.ask_chunk], k=opts.k, hops=hops, touch=touch,
                                 answerer=answerer, max_new_tokens=opts.max_new_tokens))
        if len(questions) > opts.ask_chunk:
            opts.say(f"    asked {min(s + opts.ask_chunk, len(questions))}/{len(questions)}")
    return out


def _read(mind: Mind, questions: list[str], memories: list[list], opts: Options) -> list[str]:
    out: list[str] = []
    for s in range(0, len(questions), opts.ask_chunk):
        out.extend(mind.read(questions[s:s + opts.ask_chunk], memories[s:s + opts.ask_chunk],
                             max_new_tokens=opts.max_new_tokens))
    return out


def _read_words(mind: Mind, questions: list[str], texts: list[list[str]], opts: Options) -> list[str]:
    """`_read` for decision 46's text reader (`Mind.read_words`): the floors and ceilings at --reader text."""
    out: list[str] = []
    for s in range(0, len(questions), opts.ask_chunk):
        out.extend(mind.read_words(questions[s:s + opts.ask_chunk], texts[s:s + opts.ask_chunk],
                                   max_new_tokens=opts.max_new_tokens))
    return out


def _shuffled_lines(answers: list, line_latents: list[list], banned_lines: list[set], rng, k: int, *,
                    per_question: str | None = None) -> list[list[int]]:
    """As many lines as the real recall returned entries, drawn from lines that are **not** this
    question's support or any other version of it (`Unit.chain`). A floor that could hand over
    the support sentence, or the value it replaced, is not a floor. Returned as line indices.

    The latent floor draws from the unit's one ``rng``, sized from the final answer's recall, as it
    always has. That size moves with whether the reader took a second look, and so does every later
    question's draw from the shared stream, so decision 46's text floor passes ``per_question``: each
    question then draws from a generator of its own (this string and its index) sized from its first
    look, which the text arms share (`a54b_stats`, ``first_look_ids_identical``) -- one set of lines in
    every text arm, though not the latents run's."""
    out = []
    for i, ans in enumerate(answers):
        pool = [j for j in range(len(line_latents)) if j not in banned_lines[i] and line_latents[j]]
        if not pool:
            out.append([])
            continue
        draw, look = rng, ans
        if per_question is not None:
            draw = np.random.default_rng(int(hashlib.sha256(f"{per_question}|{i}".encode()).hexdigest()[:8], 16))
            look = ans.first_look if getattr(ans, "first_look", None) is not None else ans
        want = min(len(look.recalled) or 1, max(1, k), len(pool))
        picked = draw.choice(len(pool), size=want, replace=False)
        out.append([pool[int(p)] for p in np.atleast_1d(picked)])
    return out


def _shuffled_memories(answers: list, line_latents: list[list], banned_lines: list[set], rng, k: int) -> list[list]:
    """The latent floor's entries: the first unit's latents of each line `_shuffled_lines` draws."""
    return [[line_latents[j][0] for j in one] for one in _shuffled_lines(answers, line_latents, banned_lines, rng, k)]


# --------------------------------------------------------------------------------------
# A5: what the gate did, judged at consolidation
# --------------------------------------------------------------------------------------

def _store_of(memory: LatentMemory, entry_ids) -> str | None:
    """Where an entry ended up: ``slow``, ``fast``, or None when the id no longer resolves
    (evicted, superseded or merged away). The best of several ids, because one line may have
    been written as more than one sentence."""
    best = None
    for eid in entry_ids:
        row = memory.entry(eid)
        if row is None:
            continue
        if row["store"] == "slow":
            return "slow"
        best = "fast"
    return best


# --------------------------------------------------------------------------------------
# Row A31's R4: per-look fields, the fire-gate label and the think-state dump
# --------------------------------------------------------------------------------------

def top_sims(memory: LatentMemory, vec, k: int = 3) -> list[float] | None:
    """The ``k`` largest cosines of ``vec`` against every live **told** entry's key, largest
    first; None when there is no vector. Computed off the stores' key matrices directly, so it
    touches no entry, counts no recall and moves none of the stores' own instruments
    (`memory.LatentMemory.recall` does all three): an instrument that moved the memory would
    move what the arm beside it measures."""
    if vec is None:
        return None
    q = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        return None
    q = q / norm
    sims = []
    for store in (memory.fast, memory.slow):
        n = len(store.meta)
        if n:
            told = np.array([m.parents is None for m in store.meta], dtype=bool)
            sims.append((store.keys[:n] @ q)[told])
    if not sims:
        return []
    got = np.sort(np.concatenate(sims))[::-1][:k]
    return [round(float(x), 4) for x in got]


def _asked(answer):
    """The vector a look asked the memory with, and where it came from: the think step's own
    query on R4's dump path, else the query the hop was keyed by (None where no query was
    emitted at all)."""
    if getattr(answer, "think_query", None) is not None:
        return answer.think_query, "think"
    if getattr(answer, "query_key", None) is not None:
        return answer.query_key, "asked"
    return None, None


def look_fields(memory: LatentMemory, answer) -> dict:
    """Per look of one system answer: ``p_abstain`` and the query's top-3 cosines, for the look
    the answer is and, on a second-look answer, for the refused first look it replaced
    (``Answer.first_look``). None wherever a look did not happen or emitted no query."""
    first = getattr(answer, "first_look", None)
    vec, came = _asked(answer)
    out = {"p_abstain": None if answer.p_abstain is None else round(float(answer.p_abstain), 6),
           "hop_top3": top_sims(memory, vec), "hop_top3_from": came,
           "p_abstain_first_look": None, "hop_top3_first_look": None, "hop_top3_first_look_from": None}
    if first is not None:
        vec, came = _asked(first)
        out.update({"p_abstain_first_look": None if first.p_abstain is None else round(float(first.p_abstain), 6),
                    "hop_top3_first_look": top_sims(memory, vec), "hop_top3_first_look_from": came})
    return out


def think_label(kind: str, support_each: list[set], recalled: set, live: set) -> int:
    """R4's label for one look, pre-registered (row A31, 2026-09-23): 1 when the look's recall
    **missed** a support fact -- none of that fact's entries came back -- **and** that fact is in
    the store, so a second fetch could have found it; 0 when every support fact is in the recall
    (nothing is missing), when the missing fact is in no store (nothing to find), and always on
    a never-told question (``idk``: there is nothing to fetch, which is exactly what the
    untrained rules could not tell from a two-hop)."""
    if kind == "idk":
        return 0
    for fact in support_each:
        if fact and not (fact & recalled) and (fact & live):
            return 1
    return 0


class ThinkDump:
    """R4's training data: per question and per look the reader decoded, the think state at the
    answer cue and what a gate fit reads beside it, written to one ``.npz``.

    Rows: ``qid``, ``episode``, ``kind``, ``look`` (1, or 2 for a second look), ``label``
    (`think_label`), ``hidden`` ``[N, d_lm]`` and ``query`` ``[N, d_key]`` -- **both float16**, to
    halve a file that is otherwise 150 MB for a thousand episodes; `scripts/fit_fire_gate.py`
    reads them back to float32 and says so -- ``p_abstain``, ``recall_top3`` (the look's own
    recall, the question key's cosines, largest first) and ``hop_top3`` (`top_sims` of the think
    query, side-effect free), NaN-padded to 3, ``n_recalled``, ``f1`` and ``abstained`` of that
    look's answer. ``meta`` is one JSON string. A look that recalled nothing ran no decode and
    has no state; it is counted in ``meta.n_looks_without_decode`` and not written.
    """

    def __init__(self, path: str | Path, meta: dict | None = None) -> None:
        self.path = Path(path)
        self.meta = dict(meta or {})
        self.rows: dict[str, list] = {k: [] for k in ("qid", "episode", "kind", "look", "label", "hidden", "query",
                                                        "p_abstain", "recall_top3", "hop_top3", "n_recalled",
                                                        "f1", "abstained")}
        self.skipped = 0

    @staticmethod
    def _pad3(values) -> list[float]:
        got = [float(v) for v in (values or [])][:3]
        return got + [float("nan")] * (3 - len(got))

    def add(self, mind: Mind, unit: Unit, answers: list, support_each: list[list[set]]) -> None:
        live = {m.entry_id for store in (mind.memory.fast, mind.memory.slow) for m in store.meta}
        for q, answer, each in zip(unit.questions, answers, support_each):
            first = getattr(answer, "first_look", None)
            looks = [first, answer] if first is not None else [answer]
            for n, look in enumerate(looks, 1):
                if look.think_hidden is None:
                    self.skipped += 1
                    continue
                recalled = {r.entry_id for r in look.recalled}
                self.rows["qid"].append(q["qid"])
                self.rows["episode"].append(unit.uid)
                self.rows["kind"].append(q["kind"])
                self.rows["look"].append(n)
                self.rows["label"].append(think_label(q["kind"], each, recalled, live))
                self.rows["hidden"].append(np.asarray(look.think_hidden, dtype=np.float16))
                self.rows["query"].append(np.asarray(look.think_query, dtype=np.float16))
                self.rows["p_abstain"].append(float("nan") if look.p_abstain is None else float(look.p_abstain))
                self.rows["recall_top3"].append(self._pad3(sorted((r.sim for r in look.recalled), reverse=True)))
                self.rows["hop_top3"].append(self._pad3(top_sims(mind.memory, look.think_query)))
                self.rows["n_recalled"].append(len(look.recalled))
                self.rows["f1"].append(float(ER.token_f1(look.text, q["answers"])))
                self.rows["abstained"].append(bool(ER.is_abstention(look.text)))

    def __len__(self) -> int:
        return len(self.rows["qid"])

    def write(self) -> Path:
        """The whole dump so far, written to a temporary name and moved, so a run that dies
        mid-write leaves the previous file whole."""
        n = len(self)
        arrays = {"qid": np.array(self.rows["qid"], dtype=str), "episode": np.array(self.rows["episode"], dtype=str),
                  "kind": np.array(self.rows["kind"], dtype=str),
                  "look": np.array(self.rows["look"], dtype=np.int8), "label": np.array(self.rows["label"], dtype=np.int8),
                  "p_abstain": np.array(self.rows["p_abstain"], dtype=np.float32),
                  "recall_top3": np.array(self.rows["recall_top3"], dtype=np.float32).reshape(n, 3),
                  "hop_top3": np.array(self.rows["hop_top3"], dtype=np.float32).reshape(n, 3),
                  "n_recalled": np.array(self.rows["n_recalled"], dtype=np.int16),
                  "f1": np.array(self.rows["f1"], dtype=np.float32),
                  "abstained": np.array(self.rows["abstained"], dtype=bool)}
        arrays["hidden"] = (np.stack(self.rows["hidden"]) if n else np.zeros((0, 0), dtype=np.float16))
        arrays["query"] = (np.stack(self.rows["query"]) if n else np.zeros((0, 0), dtype=np.float16))
        meta = {**self.meta, "n_rows": n, "n_looks_without_decode": self.skipped,
                "hidden_dtype": "float16", "query_dtype": "float16",
                "label_rule": "1 iff kind != idk and some support fact has none of its entries in this look's recall "
                              "and some of them in the store; else 0",
                "by_kind_look_label": {f"{k}/{look}/{lab}": c for (k, look, lab), c in sorted(Counter(
                    zip(self.rows["kind"], self.rows["look"], self.rows["label"])).items())}}
        arrays["meta"] = np.array(json.dumps(meta, default=str))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, self.path)
        return self.path


# Row A31's call route: what the reader read on the look where a caller decides

def first_look_entries(answer) -> tuple[list, int]:
    """The entries the **first** look's reader read, in the order it read them, and how many
    the hop added there and are left out. On a second-look answer that is ``answer.first_look``'s
    recall -- the refused look the call decision is taken at, never the wider second recall --
    else the answer's own. Entries the hop fetched (``via == "query"``) are dropped: a caller
    decides before any fetch, so its input is what the question's own key recalled."""
    first = getattr(answer, "first_look", None)
    look = answer if first is None else first
    via = look.via or {}
    kept = [r for r in look.recalled if via.get(r.entry_id) != VIA_QUERY]
    return kept, len(look.recalled) - len(kept)


def version_fields(unit: Unit, q: dict, answer, line_entries: list, support: set) -> dict:
    """Row A14 R4 (``--record-versions``), on update records only: whether an entry of an older
    version of the asked fact -- a line the support lines supersede, transitively, and not itself a
    support entry (an update overwritten in place keeps its old id) -- is in what the reader read
    (``superseded_recalled``) and in the first look (``superseded_recalled_first_look``; the same
    on an answer with no second look). None where the question has no older version stored."""
    if q["kind"] != "update":
        return {}
    replaces = {ln["fact_id"]: ln["supersedes"] for ln in unit.lines if ln["fact_id"]}
    older, todo = set(), [str(s) for s in q["support"]]
    while todo:
        f = replaces.get(todo.pop())
        if f and f not in older:
            older.add(f)
            todo.append(f)
    entries = {e for i in unit.lines_of(older - set(q["support"])) for e in line_entries[i]} - set(support)
    if not entries:
        return {"superseded_recalled": None, "superseded_recalled_first_look": None}
    final = {r.entry_id for r in answer.recalled}
    first = getattr(answer, "first_look", None)
    look = final if first is None else {r.entry_id for r in first.recalled}
    return {"superseded_recalled": bool(entries & final), "superseded_recalled_first_look": bool(entries & look)}


def first_look_ids(answer) -> dict:
    """``recalled_ids_first_look`` on a second-look answer (the refused look's whole recall, in
    order), and nothing on any other, so every record without a second look is unchanged."""
    first = getattr(answer, "first_look", None)
    if first is None:
        return {}
    return {"recalled_ids_first_look": [r.entry_id for r in first.recalled]}


def call_fields(answer) -> dict:
    """Row A31's call route on one system answer, as added keys and only where set: ``call_prob``
    and ``call_fired`` (`Answer`), and ``call_prob_first_look`` on a second-look answer whose
    refused first look was scored. Under ``--hop-fire call:<tau>`` the answer's pair is the first
    look's decision, inherited; under ``--record-call`` it is the answer's own look's score and
    ``call_fired`` is False. ``call_prob_first_look`` is written on every second-look answer of a
    run that scored anything -- None where the first look recalled nothing and was not scored, so
    the second look's score is never mistaken for the first's. Empty at every other rule, so those
    records are unchanged."""
    out: dict = {}
    if getattr(answer, "call_prob", None) is not None:
        out["call_prob"] = round(float(answer.call_prob), 6)
    if getattr(answer, "call_fired", None) is not None:
        out["call_fired"] = bool(answer.call_fired)
    first = getattr(answer, "first_look", None)
    if first is not None:
        p = getattr(first, "call_prob", None)
        if out or p is not None or getattr(first, "call_fired", None) is not None:
            out["call_prob_first_look"] = None if p is None else round(float(p), 6)
    return out


def bind_fields(answer) -> dict:
    """Row A14, M3's binding check on one system answer (``--bind-check``), as added keys and only
    where it judged the answer: ``bind_rejected``, ``bind_reason`` (`jepa.mind.bind.REASONS`) and
    ``bind_draft``, the answer it judged -- so a rejection's price (a right answer refused) is
    countable from the records alone. Empty with the check off, on a refusal and on a question
    that recalled nothing, so those records are the bytes they were."""
    if getattr(answer, "bind_rejected", None) is None:
        return {}
    audit = answer.bind or {}
    return {"bind_rejected": bool(answer.bind_rejected), "bind_reason": audit.get("reason"),
            "bind_draft": audit.get("draft")}


def attr_fields(answer, *, scores: bool = False) -> dict:
    """Row A14, M4's attribute check (``--attr-check``), as `bind_fields` does it: ``attr_rejected``,
    ``attr_reason`` (`jepa.mind.attr.REASONS`) and ``attr_draft`` where it judged the answer, and
    with ``scores`` (``--record-attr``) also what the tau rule needs: ``attr_top`` (the question
    head's top probability), ``attr_best`` (the best carrier's agreement), ``attr_scores`` (every
    carrier's), ``attr_asked`` and ``attr_tau``. Empty where it did not judge."""
    if getattr(answer, "attr_rejected", None) is None:
        return {}
    audit = answer.attr or {}
    out = {"attr_rejected": bool(answer.attr_rejected), "attr_reason": audit.get("reason"),
           "attr_draft": audit.get("draft")}
    if scores:
        out.update({"attr_top": audit.get("top"), "attr_best": audit.get("best"), "attr_scores": audit.get("scores"),
                    "attr_asked": audit.get("asked"), "attr_tau": audit.get("tau")})
    return out


def text_read_fields(answer) -> dict:
    """Decision 46 (row A54) on one system answer, as added keys and only where a text reader read it:
    ``read_words`` (what it was handed, in ``recalled_ids``' order), ``read_as`` (how each string was
    made: the archive's words, a reconstruction, or a mutant's mark) and ``n_read_reconstructed``; under
    shape H on a look that hopped, ``latent_pred`` and ``latent_p_abstain``, the latent reader's own
    answer to the decode whose call fetched; on a second-look answer, ``read_as_first_look``. Empty at
    --reader latents, so those records are the bytes they were."""
    out: dict = {}
    read = getattr(answer, "text_read", None)
    if read is not None:
        out.update({"read_words": list(read["words"]), "read_as": list(read["as"]),
                    "n_read_reconstructed": sum(1 for k in read["as"] if k == READ_RECONSTRUCTED)})
        if "latent_text" in read:
            out.update({"latent_pred": read["latent_text"], "latent_p_abstain": read["latent_p_abstain"]})
    first = getattr(answer, "first_look", None)
    if first is not None and getattr(first, "text_read", None) is not None:
        out["read_as_first_look"] = list(first.text_read["as"])
    return out


def parse_attr_rerank(value: str | None) -> dict:
    """``--attr-rerank lambda,M,probe`` as `Mind` keywords; {} when absent or at lambda 0, so an
    off run calls `Mind.load` exactly as before the flag existed."""
    if value is None or not str(value).strip():
        return {}
    parts = [p.strip() for p in str(value).split(",")]
    if len(parts) != 3 or not parts[2]:
        raise ValueError(f"--attr-rerank is 'lambda,M,probe', got {value!r}")
    lam, m = float(parts[0]), int(parts[1])
    if lam < 0 or m < 1:
        raise ValueError(f"--attr-rerank needs lambda >= 0 and M >= 1, got {value!r}")
    if lam == 0:
        return {}
    return {"attr_rerank": lam, "attr_rerank_m": m, "attr_rerank_path": parts[2]}


def resolve_attr_tau(value: str | None) -> tuple[float | None, dict | None]:
    """``--attr-tau``: a number, or ``@path`` to the JSON `scripts/attr_tau.py` writes (its
    ``tau.value``), resolved with provenance as `resolve_hop_fire` does. None stays None; a missing
    file or a ``tau.value`` of None ("no tau, no test run") is a ValueError, never a default.
    One implementation, `jepa.mind.attr.resolve_tau`, which `scripts/chat.py` uses too."""
    from jepa.mind.attr import resolve_tau

    return resolve_tau(value)


def call_report(records: list[dict]) -> dict | None:
    """Per kind and pooled: how many questions were scored, how many called, and the mean call
    probability. Every question is in the call rate's denominator -- one that recalled nothing
    decided nothing and did not call. None when no record carries the call route's keys."""
    if not any("call_prob" in r or "call_fired" in r for r in records):
        return None

    def cell(rows: list[dict]) -> dict:
        probs = [float(r["call_prob"]) for r in rows if r.get("call_prob") is not None]
        called = sum(1 for r in rows if r.get("call_fired"))
        return {"n": len(rows), "n_scored": len(probs), "n_called": called,
                "call_rate": called / len(rows) if rows else None,
                "call_prob_mean": float(np.mean(probs)) if probs else None}

    return {"overall": cell(records),
            "by_kind": {kind: cell([r for r in records if r["kind"] == kind])
                        for kind in KINDS if any(r["kind"] == kind for r in records)}}


def latent_sha1(latents) -> str:
    """sha1 of an entry's latents as float16 bytes (what the memory stores), so a replay that
    rebuilds the memory can prove it holds the same vectors without shipping them."""
    return hashlib.sha1(np.ascontiguousarray(np.asarray(latents, dtype=np.float16)).tobytes()).hexdigest()


def first_look_words(answer) -> tuple[list[str], list[str], list[float]]:
    """Decision 46 (row A54a): what the **text reader** was handed on the look a caller decides at -- the first
    look's strings in the order it read them, the hop's left out, one for one with `first_look_entries`' entries;
    how each was made (``read_as``: the archive's words or a reconstruction); and each entry's recall cosine
    (``sims``, the first recall's top-cosine floor of row A31's bar (1)). A look that recalled entries and carries
    no full record of what the text reader read is refused: a caller trained on words that look was never handed
    would learn some other state."""
    first = getattr(answer, "first_look", None)
    look = answer if first is None else first
    if not look.recalled:
        return [], [], []
    read = getattr(look, "text_read", None)
    if read is None or len(read["words"]) != len(look.recalled) or len(read["as"]) != len(look.recalled):
        raise ValueError(f"{look.question!r}: the first look recalled {len(look.recalled)} entries and the text reader's "
                         "record of what it read does not cover them; a words dump needs --reader text")
    via = look.via or {}
    keep = [j for j, r in enumerate(look.recalled) if via.get(r.entry_id) != VIA_QUERY]
    return ([str(read["words"][j]) for j in keep], [str(read["as"][j]) for j in keep],
            [round(float(look.recalled[j].sim), 6) for j in keep])


class CallDump:
    """The call route's training input, one JSON line per question of the system arm: ``qid``,
    ``unit``, ``kind``, ``pred`` (the final answer, for `scripts/a31_call_labels.py`'s determinism
    check against the label run), ``second_look``, the first look's ``entry_ids`` in reading order
    without the hop's (`first_look_entries`), ``latent_sha1`` per entry, ``n_hop_excluded`` and the
    first look's ``p_abstain``. Written per unit and flushed, so a run that dies keeps what it did;
    the file is truncated when the dump is opened, so a rerun never appends to an old one. Dumping
    the latents themselves would be ~42 GB on the train episodes (`docs/log/2026-09-23.md` 03:50);
    the replay rebuilds the memory per episode and checks these hashes.

    With ``words`` (``--reader text``, row A54a) every row also carries what the text reader read on that look
    (`first_look_words`: ``words``, ``read_as``, ``sims``), so `scripts/train_call.py` trains a text reader's call
    on the strings themselves -- a text reader builds no encoder, so there is no memory to replay. Without it the
    rows are the bytes they were."""

    def __init__(self, path: str | Path, *, words: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")
        self.n = 0
        self.words = bool(words)

    @staticmethod
    def rows(unit: Unit, answers: list, *, words: bool = False) -> list[dict]:
        out = []
        for q, answer in zip(unit.questions, answers):
            first = getattr(answer, "first_look", None)
            look = answer if first is None else first
            kept, dropped = first_look_entries(answer)
            row = {"qid": q["qid"], "unit": unit.uid, "kind": q["kind"], "pred": answer.text,
                   "second_look": first is not None,
                   "entry_ids": [int(r.entry_id) for r in kept],
                   "latent_sha1": [latent_sha1(r.latents) for r in kept],
                   "n_hop_excluded": dropped,
                   "p_abstain_first_look": None if look.p_abstain is None else round(float(look.p_abstain), 6)}
            if words:
                said, made, sims = first_look_words(answer)
                row.update({"words": said, "read_as": made, "sims": sims})
            out.append(row)
        return out

    def add(self, unit: Unit, answers: list) -> None:
        for row in self.rows(unit, answers, words=self.words):
            self._fh.write(json.dumps(row) + "\n")
            self.n += 1
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _gate_accounting(mind: Mind, unit: Unit, line_entries, line_actions, line_keys, line_latents, support_entries,
                     opts: Options, records: dict) -> dict:
    """A5, and the slow-store view of every question.

    The gate is judged where the decision lasts: not what was written, but what survived sleep
    into the slow store. The floor is an **ungated** memory (no scorer, everything admitted) and
    the ceiling an **oracle** gate (noise refused at the write), both replayed from the same
    encodings so nothing but the gate differs.
    """
    memory = mind.memory
    noise = [i for i, ln in enumerate(unit.lines) if ln["type"] == "noise"]
    facts = [i for i, ln in enumerate(unit.lines) if ln["type"] != "noise"]

    def tally(idx: list[int]) -> dict:
        """``gone`` is every line with no live entry at the end: refused at the write, or
        evicted, superseded or merged away since. ``rejected`` counts the first case, so the
        two overlap by design and neither is the other's complement."""
        stores = [_store_of(memory, line_entries[i]) for i in idx]
        return {"n": len(idx),
                "rejected": sum(1 for i in idx if line_actions[i] and all(a == "rejected" for a in line_actions[i])),
                "in_slow": sum(1 for s in stores if s == "slow"),
                "in_fast": sum(1 for s in stores if s == "fast"),
                "gone": sum(1 for s in stores if s is None)}

    out = {"noise_lines": tally(noise), "fact_lines": tally(facts)}
    out["noise_to_slow_rate"] = None if not noise else out["noise_lines"]["in_slow"] / len(noise)

    answerable = [i for i, q in enumerate(unit.questions) if q["support"]]
    if answerable and len(unit.questions):
        keys = [e.key for e in mind.encoder.encode([unit.questions[i]["question"] for i in answerable], as_query=True)]
        slow_hits, raw_hits, in_slow, slow_recalls = 0, 0, 0, {}
        for i, key in zip(answerable, keys):
            got = _slow_look(mind, memory, key, k=opts.k)
            raw = mind.order(memory.recall(key, k=opts.k, slow_only=True, touch=False))
            slow_recalls[i] = got
            here = {r.entry_id for r in got}
            slow_hits += int(bool(support_entries[i] & here))
            raw_hits += int(bool(support_entries[i] & {r.entry_id for r in raw}))
            in_slow += int(_store_of(memory, support_entries[i]) == "slow")
        out["answerable"] = {
            "n": len(answerable),
            "support_in_slow": in_slow / len(answerable),
            # A5's second half: the support entry is in the slow store **and** the system's own
            # retrieval rule on the question's own key brings it back. That is what "answerable
            # from the slow store alone" means for a memory; the reader's own success on it is
            # beside it.
            "answerable_from_slow": slow_hits / len(answerable),
            # The same question through the memory's **raw top-k**, which is what this was
            # measured with until 2026-09-19 and what a composite can win (`_slow_look`). The gap
            # between the two is the size of that crowding and nothing else, so both are here.
            "answerable_from_slow_raw_recall": raw_hits / len(answerable),
        }
        if opts.slow_only_answers and opts.floors:
            qs = [unit.questions[i]["question"] for i in answerable]
            kinds = None
            if mind.reader_form == READER_TEXT:
                # Decision 46: the text reader reads the slow-only recall's words, as it reads every recall.
                mems, kinds, _ = mind._payloads([slow_recalls[i] for i in answerable])
                said = _read_words(mind, qs, mems, opts)
            else:
                mems = [[r.latents for r in slow_recalls[i]] for i in answerable]
                said = _read(mind, qs, mems, opts)
            preds = ["" for _ in unit.questions]
            for pos, (i, p) in enumerate(zip(answerable, said)):
                # An empty slow-only recall is the system abstaining, as `Mind.ask` would.
                preds[i] = p if mems[pos] else mind.abstain_text
            rows = score(unit, preds, arm="slow_only")
            if kinds is not None:
                # ...and what it was handed, as on every arm it reads, so a reconstruction here is counted too.
                for pos, i in enumerate(answerable):
                    if mems[pos]:
                        rows[i].update({"read_words": list(mems[pos]), "read_as": list(kinds[pos]),
                                        "n_read_reconstructed": sum(1 for k in kinds[pos] if k == READ_RECONSTRUCTED)})
            records["slow_only"] = [rows[i] for i in answerable]
    if opts.a5_controls and noise:
        out["controls"] = _a5_controls(mind, unit, line_keys, line_latents, opts)
    return out


def _slow_look(mind: Mind, memory: LatentMemory, key, *, k: int) -> list:
    """The system's **own** retrieval rule, at one hop, over ``memory``'s slow store.

    A5 asks what the system could still answer from what it consolidated, and the system does not
    read a raw top-k: `Mind.look` recalls *told* entries at ``k`` and adds composites only in the
    slots reserved for them (row A11, ``Mind.reserved``). Reading the raw top-k here instead is
    what failed A11's unchanged clause on 2026-09-19 -- 23.6 consolidated composites per episode
    won it, and A5's fact side read 0.755 with composition against 0.894 without while
    ``support_in_slow`` was 0.965 in both arms, which is a defect of the instrument and not of the
    gate (`docs/log/mind-eval-compose2.json`).

    The control memories of `_a5_controls` are not the ``Mind``'s own, and the rule lives on the
    ``Mind`` because how many rounds of finding make an answer is the assembly's decision
    (`jepa.mind.system`); binding the memory for the call is what keeps the floor, the ceiling and
    the value it bounds measured by one implementation instead of two.
    """
    was = mind.memory
    try:
        mind.memory = memory
        got, _ = mind.look(key, k=k, hops=1, slow_only=True, touch=False)
        return got
    finally:
        mind.memory = was


def _a5_controls(mind: Mind, unit: Unit, line_keys, line_latents, opts: Options) -> dict:
    """The ungated floor and the oracle ceiling for A5, replayed on the same encodings.

    No reader and no encoder runs here: the ``Encoded`` values `Mind.tell` already produced are
    written into two more memories under two other gates, so this is numpy and costs a fraction
    of the run it bounds. Only the gate differs -- same keys, same latents, same thresholds, same
    sleep.
    """
    from jepa.mind.types import Encoded

    answerable = [i for i, q in enumerate(unit.questions) if q["support"]]
    keys = [e.key for e in mind.encoder.encode([unit.questions[i]["question"] for i in answerable], as_query=True)]
    noise = [i for i, ln in enumerate(unit.lines) if ln["type"] == "noise"]
    out: dict = {}
    for name in ("ungated", "oracle"):
        # The floor removes the gate entirely, which is the acceptance table's "ungated memory".
        # The ceiling keeps the system exactly as it is and replaces only the *write* decision
        # with an oracle, so the worth and recurrence routes at sleep are the ones being bounded.
        mem = LatentMemory(mind.memory.d_key, config=replace(mind.memory.config),
                           worth=None if name == "ungated" else mind.memory.worth,
                           encoder_id=mind.memory.encoder_id)
        written: list[list[int]] = []
        for i, ln in enumerate(unit.lines):
            ids = []
            if not (name == "oracle" and ln["type"] == "noise"):  # a perfect gate refuses noise at the write
                for key, lat in zip(line_keys[i], line_latents[i]):
                    ids.append(mem.observe(Encoded(key=key, latents=lat)).entry_id)
            written.append([e for e in ids if e is not None])
        mem.sleep()
        hits, raw_hits = 0, 0
        for i, key in zip(answerable, keys):
            want = {e for j in unit.lines_of(unit.questions[i]["support"]) for e in written[j]}
            # The same rule the value these bound is read with (`_slow_look`), and the raw top-k
            # beside it, so the floor and the ceiling are like for like in both currencies.
            hits += int(bool(want & {r.entry_id for r in _slow_look(mind, mem, key, k=opts.k)}))
            raw_hits += int(bool(want & {r.entry_id for r in mem.recall(key, k=opts.k, slow_only=True, touch=False)}))
        out[name] = {"noise_to_slow_rate": None if not noise else
                     sum(1 for i in noise if _store_of(mem, written[i]) == "slow") / len(noise),
                     "answerable_from_slow": None if not answerable else hits / len(answerable),
                     "answerable_from_slow_raw_recall": None if not answerable else raw_hits / len(answerable),
                     "n_slow": len(mem.slow), "n_fast": len(mem.fast)}
    out["what"] = ("floor: the same lines through a memory with no worth scorer, so every line is admitted; "
                   "ceiling: a gate that refuses every noise line at the write. Same encodings, same thresholds, "
                   "and both read through the system's own retrieval rule, with the memory's raw top-k beside it.")
    return out


# --------------------------------------------------------------------------------------
# Aggregating a block of units
# --------------------------------------------------------------------------------------

def pool(units: list[dict], arm: str) -> list[dict]:
    return [r for u in units for r in u["records"].get(arm, [])]


def _compose_block(units: list[dict]) -> dict:
    """What composition did over a block: the settings, the totals, and the per-unit means.

    Counts are summed and divided once, never averaged over rates: a unit that wrote no
    composite is a unit, not a missing value.
    """
    cells = [u["compose"] for u in units if u.get("compose")]
    total, dropped = Counter(), Counter()
    for c in cells:
        for name in ("written", "consolidated", "skipped_duplicate", "n_fast_inferred", "n_slow_inferred",
                     "reparented"):
            total[name] += c[name]
        dropped.update(c["dropped"])
    n = len(cells)
    first = cells[0]
    return {"on": True, "n_units": n,
            **{name: first[name] for name in ("k", "min_sim", "strength", "max", "slots")},
            "dropped": {name: int(dropped[name]) for name in ("superseded", "updated", "evicted", "duplicate")},
            "reparented": int(total["reparented"]),
            **{name: int(total[name]) for name in ("written", "consolidated", "skipped_duplicate")},
            "written_per_unit": total["written"] / n, "consolidated_per_unit": total["consolidated"] / n,
            "inferred_in_fast": int(total["n_fast_inferred"]), "inferred_in_slow": int(total["n_slow_inferred"]),
            "consolidated_rate": None if not total["written"] else total["consolidated"] / total["written"]}


def _closed_book_block(mind: Mind, units: list[dict], through_recall: list[dict], *,
                       n_boot: int, seed: int) -> dict:
    """Row A18's three arms over the same memories, and what the sleeps of this block trained.

    All three are the same questions at the same moment -- after that episode's own sleep, which
    is when A1 is asked too -- so they are a floor, a value and a ceiling of one thing and not
    three runs put beside each other:

    ``adapter_disabled``   the row's **floor**: the question alone, every adapter off, the
                           published base model answering from what it already knew. Told facts
                           are invented names and towns, so this reads at or near 0.000; if it
                           does not, the row is not readable off this file and ``readable`` below
                           says so rather than leaving it to be noticed.
    ``with_adapter``       the row's **number**: the same question, the same prompt, the same
                           decode, with the consolidation adapter switched on. One call apart
                           from the floor, so the difference between them is the adapter.
    ``through_recall``     the **ceiling**: the same questions answered the way A1 answers them,
                           out of the memory. This is A1's own arm, the block's ``metrics``,
                           repeated here so the row can be read without leaving the block.

    ``training`` is what the sleeps spent and what they spent it on, including the leak check
    each unit made (`_weights_counts`): a closed-book number from an adapter that never took a
    step would be the floor's number under the row's name, and ``total_steps`` is what says it
    was not.

    What this does **not** measure, said here because an artefact that does not say it invites
    the reading: retention. Each episode's questions are asked right after that episode's own
    sleep, so the adapter has just seen those sentences and has not yet seen the 149 episodes
    that follow. The number is what one sleep buys immediately, not what survives the next
    hundred.
    """
    kw = {"n_boot": n_boot, "seed": seed}
    weights, base = pool(units, "closed_book_weights"), pool(units, "closed_book_base")
    # Each cell is summarised **once** and then read from: the bootstrap is a second over a
    # thousand questions, and two summaries of one arm would also be two chances to disagree.
    cells = {name: (breakdown(rows, **kw) if rows else None)
             for name, rows in (("with_adapter", weights), ("adapter_disabled", base),
                                ("through_recall", through_recall))}
    trained = [u["consolidate"] for u in units if u.get("consolidate")]
    fell = [(t["loss_before"], t["loss_after"]) for t in trained
            if t.get("loss_before") is not None and t.get("loss_after") is not None]
    steps = sum(int(t.get("steps") or 0) for t in trained)
    floor = _f1_of(cells["adapter_disabled"], field="f1_answerable")
    return {
        "what": "row A18: the episode's own questions asked with the memory switched off entirely -- no entry, no "
                "key, no recall -- in two arms one call apart, beside the same questions through recall",
        "n_questions": len(weights),
        **cells,
        # The two conditions under which the row's number means what it says. Both are recorded
        # rather than asserted: a run that trips one has still produced every other row.
        "readable": bool(steps) and floor is not None and floor <= CLOSED_BOOK_FLOOR_MAX,
        "readable_note": f"the row is readable when the adapter took at least one step and the floor arm is at or "
                         f"under {CLOSED_BOOK_FLOOR_MAX} F1 on the answerable cell; this run took {steps} steps and "
                         f"its floor is {'-' if floor is None else round(floor, 4)}",
        "training": {
            "n_sleeps": len(trained), "n_sleeps_that_trained": sum(1 for t in trained if t.get("steps")),
            "steps_per_sleep": mind.consolidate_steps, "lr": mind.consolidate_lr, "total_steps": steps,
            "total_texts": sum(int(t.get("n_texts") or 0) for t in trained),
            "total_tokens": sum(int(t.get("n_tokens") or 0) for t in trained),
            "entries_gone_before_reconstruction": sum(int(t.get("n_gone") or 0) for t in trained),
            "loss_before": None if not fell else round(float(np.mean([a for a, _ in fell])), 4),
            "loss_after": None if not fell else round(float(np.mean([b for _, b in fell])), 4),
            "n_sleeps_loss_fell": sum(1 for a, b in fell if b < a),
            # The leak check, pooled: of every question of every episode, how many appeared in the
            # text its own sleep trained on. Anything but 0 makes the row's number partly a
            # memorised question and the artefact says so in one field.
            "questions_in_training_text": sum(int(t.get("questions_in_training_text") or 0) for t in trained),
            "trained_on": trained[0]["what"] if trained else None,
            "sample": trained[0].get("sample") if trained else None,
            "adapter": (mind.stats().get("consolidate") or {}).get("adapter"),
        },
        # A2's clause, on this row: of the changed facts, how often each arm answers with the value
        # the fact used to have. The recall path's own rate is the bar the row sets for the
        # weights, so the three are read together or not at all.
        "stale_rate": {name: _f1_of(cell, kind="update", field="stale_rate") for name, cell in cells.items()},
    }


def retrieval_report(records: list[dict], *, n_boot: int, seed: int) -> dict:
    """Was the right entry recalled, and when the answer was wrong, whose fault was it?"""
    rows = [r for r in records if r["support_recalled"] is not None]
    if not rows:
        return {"n": 0}
    hit = np.array([r["support_recalled"] for r in rows])
    right = np.array([r["em"] for r in rows])
    ones = np.ones(len(rows))
    out = {"n": len(rows),
           "support_recall_at_k": ER.bootstrap_ratio(hit, ones, n_boot=n_boot, seed=seed),
           "mean_recalled": float(np.mean([r["n_recalled"] for r in rows])),
           # Of the questions that were got wrong, the share whose support never came back. The
           # rest are reading failures: the entry was there and the answer still was not.
           "miss_is_retrieval": ER.bootstrap_ratio((1 - hit) * (1 - right), 1 - right, n_boot=n_boot, seed=seed),
           "f1_when_recalled": ER.bootstrap_ratio(np.array([r["f1"] for r in rows]) * hit, hit, n_boot=n_boot, seed=seed),
           "f1_when_not_recalled": ER.bootstrap_ratio(np.array([r["f1"] for r in rows]) * (1 - hit), 1 - hit,
                                                      n_boot=n_boot, seed=seed)}
    by_kind = {}
    for kind in KINDS:
        cell = [r for r in rows if r["kind"] == kind]
        if cell:
            h = np.array([r["support_recalled"] for r in cell])
            by_kind[kind] = ER.bootstrap_ratio(h, np.ones(len(cell)), n_boot=n_boot, seed=seed)
    out["support_recall_by_kind"] = by_kind
    # A8's diagnostic. A twohop question needs two entries and its key is worded like one of
    # them, so the pooled ``support_recall_at_k`` above -- which is "either of them came back" --
    # can read 1.0 while the fact that answers the question never arrives. Both, separately.
    told = [r for r in records if r.get("n_inferred_recalled") is not None]
    if told:
        out["composition"] = _composition_report(told, n_boot=n_boot, seed=seed)
        cell = [r for r in told if r["kind"] == "twohop"]
        if cell:
            out["composition"]["twohop"] = _composition_report(cell, n_boot=n_boot, seed=seed)
    two = [r for r in rows if r["kind"] == "twohop" and len(r.get("support_recalled_each") or []) == 2]
    if two:
        ones = np.ones(len(two))
        each = np.array([r["support_recalled_each"] for r in two], dtype=float)
        out["twohop_support_recall"] = {
            "n": len(two),
            "bridge": ER.bootstrap_ratio(each[:, 0], ones, n_boot=n_boot, seed=seed),
            "answer_fact": ER.bootstrap_ratio(each[:, 1], ones, n_boot=n_boot, seed=seed),
            "both": ER.bootstrap_ratio(np.array([r["support_recalled_all"] for r in two], dtype=float), ones,
                                       n_boot=n_boot, seed=seed),
            "mean_expanded": float(np.mean([r.get("n_expanded", 0) for r in two])),
            "what": "of the two facts a twohop question needs, how often each came back in the context the reader "
                    "was given; the episode lists the bridge first and the fact that answers the question second",
        }
        # A12's second clause. The same two facts, but as the **emitted query's own recall**
        # returned them -- the ones with no room in the reader's context included, which is the
        # difference between a query that asked for the wrong thing and one that asked too late.
        # Absent on an arm that emitted no query, rather than zero, which would read as a failure.
        by_query = [r for r in two if r.get("query_found_support_each")]
        if by_query:
            got = np.array([r["query_found_support_each"] for r in by_query], dtype=float)
            ones = np.ones(len(by_query))
            out["twohop_support_recall"].update({
                "n_by_query": len(by_query),
                "bridge_by_query": ER.bootstrap_ratio(got[:, 0], ones, n_boot=n_boot, seed=seed),
                "answer_fact_by_query": ER.bootstrap_ratio(got[:, 1], ones, n_boot=n_boot, seed=seed),
                "by_query_what": "the same two facts as the emitted query's own round returned them, room in the "
                                 "reader's context or not (`Answer.query_sims`); this is what A12's second clause "
                                 "is read from, because the row is about retrieval and not about what was read",
            })
    return out


def query_report(records: list[dict]) -> dict | None:
    """What the reader's emitted query found, over every question of an arm that hopped (A12).

    None on an arm that emitted no query. The point of the distribution is to separate the two
    ways a learned hop adds nothing, which look identical in ``recalled_via``: **silenced by the
    floor** -- no candidates at all, and a best cosine under it -- and **crowded out** --
    candidates found and none added, because the first round already filled the reader's context.
    The first A12 run could distinguish them only by elimination (`docs/log/2026-09-19.md`).

    Counted over every question of the arm and not over the twohop cell alone: the hop runs on
    every question, and a query emitted on a single-fact question that drags an entry in is how
    the row's unchanged clauses would be lost.
    """
    rows = [r for r in records if r.get("query_emitted") is not None]
    if not rows:
        return None
    emitted = [r for r in rows if r["query_emitted"]]
    sims = sorted(float(r["query_best_sim"]) for r in emitted if r["query_best_sim"] is not None)
    return {
        "n": len(rows),
        "n_emitted": len(emitted),
        "n_with_candidates": sum(1 for r in emitted if r["query_n_candidates"]),
        "mean_candidates": float(np.mean([r["query_n_candidates"] for r in emitted])) if emitted else 0.0,
        "mean_added": float(np.mean([r["query_n_added"] for r in emitted])) if emitted else 0.0,
        # The best cosine the query reached on a question, over the questions it was emitted on:
        # a p90 under the hop floor says the floor is what silenced it and no context would help.
        "best_sim": None if not sims else {f"p{p}": float(np.percentile(sims, p)) for p in (10, 50, 90)},
        "n_found_support": sum(1 for r in emitted if r.get("query_found_support")),
        "what": "of the questions asked with the learned hop, how many emitted a query at all (an empty first "
                "recall emits none), how many of those found anything over the hop floor, and how many of what "
                "they found had room in the reader's context. Candidates 0 with a low best_sim is a hop silenced "
                "by the floor; candidates above 0 with mean_added 0 is a hop crowded out of the context",
    }


def text_read_report(records: list[dict]) -> dict:
    """Decision 46 (row A54): what the text reader was handed over a block's system arm, per kind and pooled --
    questions read, strings handed, and how many were the archive's words, reconstructions (an entry with no
    words) or a mutant's -- with what the floors and ceilings beside it are."""
    def cell(rows: list[dict]) -> dict:
        kinds = Counter(k for r in rows for k in (r.get("read_as") or []))
        return {"n": len(rows), "n_read": sum(1 for r in rows if r.get("read_as") is not None),
                "n_strings": sum(kinds.values()), "as": dict(sorted(kinds.items())),
                "n_questions_with_a_reconstruction": sum(1 for r in rows if r.get("n_read_reconstructed"))}

    return {"overall": cell(records),
            "by_kind": {kind: cell([r for r in records if r["kind"] == kind])
                        for kind in KINDS if any(r["kind"] == kind for r in records)},
            "floors": "the text reader's own: floor_closed_book reads no words, floor_shuffled_memory the first "
                      "unit's words of lines drawn per question and sized from the first look (one draw in every "
                      "text arm, not the latents run's), "
                      "ceiling_gold_retrieval the support lines' units as told (what the archive holds for them), "
                      "ceiling_text_oracle the support lines whole"}


def _entries_added(r: dict) -> int:
    """Entries a hop put in front of the reader on one record: the during-hop's own count where
    the arm had one, the pre-answer hop's ``query_n_added`` otherwise, 0 where nothing hopped --
    **plus** what a replaced first look's hop added (``hop_added_first_look``, on second-look
    answers of either arm). One definition over both looks, so A31's "at entries added <= the
    hop-once arm's" compares like with like."""
    first = int(r.get("hop_added_first_look") or 0)
    if r.get("hop_fired") is not None:
        return int(r.get("hop_added") or 0) + first
    return int(r.get("query_n_added") or 0) + first


def _fired(r: dict) -> bool:
    """Did any hop run for this question: the during-hop fired, or a pre-answer query was
    emitted. False on an arm that never hops, which is a fire rate of zero and not a gap."""
    if r.get("hop_fired") is not None:
        return bool(r["hop_fired"])
    return bool(r.get("query_emitted"))


def hop_report(records: list[dict]) -> dict:
    """Row A31's cost side, per kind and pooled: how often a hop ran, what it added, and what a
    question cost. Every question of the arm is in every denominator -- one that recalled
    nothing never reached the reader and never fired, which is part of the rate.

    ``seconds_per_question`` is the mean of the records' ``seconds``, which `Mind.ask_many` sets
    to its call's wall time divided by the chunk: a per-kind value is therefore a mix of chunk
    averages and only the pooled one is a cost. None on an arm whose records carry no time.
    """
    def cell(rows: list[dict]) -> dict:
        secs = [float(r["seconds"]) for r in rows if r.get("seconds") is not None]
        return {"n": len(rows),
                "fire_rate": float(np.mean([_fired(r) for r in rows])) if rows else None,
                "n_fired": sum(1 for r in rows if _fired(r)),
                "entries_added_mean": float(np.mean([_entries_added(r) for r in rows])) if rows else None,
                "entries_added_total": sum(_entries_added(r) for r in rows),
                "seconds_per_question": float(np.mean(secs)) if secs else None}

    out = {"overall": cell(records),
           "by_kind": {kind: cell([r for r in records if r["kind"] == kind])
                       for kind in KINDS if any(r["kind"] == kind for r in records)}}
    during = [r for r in records if r.get("hop_fired") is not None]
    if during:
        # Both looks' decodes: a second-look answer's first look fired first, so its steps are
        # the question's first firing when it has any.
        def looks(r: dict) -> list[list[int]]:
            return [list(r.get("hop_steps_first_look") or []), list(r.get("hop_steps") or [])]

        steps = [s for r in during for look in looks(r) for s in look]
        out["first_step_hist"] = dict(sorted(Counter(min(next(look for look in looks(r) if look))
                                                     for r in during if any(looks(r))).items()))
        out["n_firings"] = len(steps)
        out["hop_dropped_total"] = sum(int(r.get("hop_dropped") or 0) for r in during)
        fell = [r.get("hop_query_fallbacks") for r in during if r.get("hop_query_fallbacks") is not None]
        out["shuffle_fallbacks"] = None if not fell else int(sum(fell))
    return out


def _composition_report(records: list[dict], *, n_boot: int, seed: int) -> dict:
    """How often an answer was read out of a composite, and how it scored when it was (A11).

    The share is over *questions* and not over entries: what the row is about is whether the
    system answered from something it inferred. ``f1_when_composite`` against
    ``f1_when_not`` is the same shape as the retrieval report's pair above, and it is the field
    that says the mechanism did the work rather than the numbers having moved for some other
    reason. Zero everywhere when nothing was composed, which is what the mutant reads.
    """
    used = np.array([1.0 if r["n_inferred_recalled"] else 0.0 for r in records])
    f1 = np.array([r["f1"] for r in records])
    ones = np.ones(len(records))
    return {"n": len(records),
            "recalled_a_composite": ER.bootstrap_ratio(used, ones, n_boot=n_boot, seed=seed),
            "mean_composites_recalled": float(np.mean([r["n_inferred_recalled"] for r in records])),
            "f1_when_composite": ER.bootstrap_ratio(f1 * used, used, n_boot=n_boot, seed=seed),
            "f1_when_not": ER.bootstrap_ratio(f1 * (1 - used), 1 - used, n_boot=n_boot, seed=seed),
            "what": "of these questions, the share whose recall included an entry the system inferred at sleep "
                    "(source='inferred'), and the F1 on either side of that split"}


def _reconstruction_report(records: list[dict]) -> dict | None:
    """Row A14's fidelity read: did the words the bridge was shown still hold the answer?

    None on an arm that reconstructed nothing, which is every arm of a reader run. Counts are
    summed and divided once -- a question that recalled three support entries is three
    reconstructions and one question, and averaging its rate with a one-entry question's would
    weight them alike.

    Two numbers, because they answer two different questions: the **entry** rate is the
    reconstruction's own fidelity (of the support entries put into words, how many still contain
    the answer), and the **question** rate is what the bridge could possibly have worked from (of
    the questions that recalled a support entry at all, how many had the answer somewhere in
    front of them). Neither is a bound on the arm's score: a reconstruction that holds the answer
    can still be read wrong, which is the whole reason both this and `retrieval_report` exist.
    """
    rows = [r for r in records if r.get("reconstructed") is not None]
    if not rows:
        return None
    n_entries = sum(r["n_reconstructed"] for r in rows)
    chars = sum(r["reconstructed_chars"] for r in rows)
    # Questions with a support entry in front of them **and** a gold string to look for: an `idk`
    # question has no answer a reconstruction could carry (`_fidelity_gold`).
    held = [r for r in rows if r.get("n_support_reconstructed")]
    n_support = sum(r["n_support_reconstructed"] for r in held)
    n_hit = sum(r["n_support_reconstructed_with_answer"] or 0 for r in held)
    return {
        "n_questions": len(rows),
        "n_reconstructed": n_entries,
        "mean_reconstructed": n_entries / len(rows),
        "mean_reconstructed_chars": None if not n_entries else chars / n_entries,
        "n_questions_with_a_support_reconstruction": len(held),
        "n_support_reconstructions": n_support,
        "support_reconstruction_has_answer": None if not n_support else n_hit / n_support,
        "questions_whose_support_reconstruction_has_the_answer":
            None if not held else sum(1 for r in held if r["n_support_reconstructed_with_answer"]) / len(held),
        "what": "of the recalled support entries the reader put back into words for the bridge, how many of those "
                "words still contain the gold answer string (normalised by the scorer's own rule and matched as a "
                "substring), per entry and then per question; and how long a reconstruction is. A wrong answer whose "
                "reconstruction held the answer was read wrong, not reconstructed wrong",
    }


def _grounding_report(records: list[dict]) -> dict | None:
    """What the bridge's grounding check did, and what it cost (`jepa.mind.bridge`).

    A non-refusal whose content words are mostly absent from the memories it was shown is
    replaced by a refusal, because the first A14 transcript showed the model inventing on turns
    that recalled nothing relevant (`docs/log/2026-09-19.md`). The check can be wrong in one
    direction that matters -- it can throw away a right answer -- so the price is reported beside
    the count: of the answers it replaced, how many had a raw text that scored F1 >= 0.5 against
    this question's own gold.

    None when no record carries the fields, which is what an evaluator running against a bridge
    without the check writes; a zero there would read as "the check ran and replaced nothing".
    """
    rows = [r for r in records if r.get("bridge_replaced") is not None]
    if not rows:
        return None
    swapped = [r for r in rows if r["bridge_replaced"]]
    # Only the replaced answers carry a raw F1 (`_raw_f1`), and only the answerable ones can have
    # one worth keeping: an `idk` question's replacement is the check doing its job.
    priced = [r for r in swapped if r.get("bridge_raw_f1") is not None and r["kind"] != "idk"]
    scores = sorted(float(r["bridge_grounding"]) for r in rows if r.get("bridge_grounding") is not None)
    return {
        "n": len(rows),
        "n_replaced": len(swapped),
        "replaced_rate": len(swapped) / len(rows),
        "n_replaced_answerable": len(priced),
        "n_replaced_that_were_right": sum(1 for r in priced if r["bridge_raw_f1"] >= 0.5),
        "replaced_that_were_right":
            None if not priced else sum(1 for r in priced if r["bridge_raw_f1"] >= 0.5) / len(priced),
        "mean_raw_f1_of_replaced": None if not priced else sum(r["bridge_raw_f1"] for r in priced) / len(priced),
        "grounding": None if not scores else {f"p{p}": float(np.percentile(scores, p)) for p in (10, 50, 90)},
        "what": "of the answers the bridge actually generated (n; a question that recalled nothing never reached "
                "the model and is not counted), how many the grounding check turned into a refusal, and of those -- "
                "the answerable ones, where a refusal is a loss -- how many had a raw text that was right anyway "
                "(token F1 >= 0.5 against the question's own gold). That second number is the price of the check, "
                "and it is reported whether or not it is small",
    }


def _answer_gate_report(records: list[dict]) -> dict | None:
    """What the reader's gate did in front of the bridge, and what it cost (``--bridge-gate``).

    The division is "the reader decides whether to answer, the bridge decides what to say"
    (row A14, 2026-09-19): a question the reader refused never reaches the bridge. Its benefit is
    already in A3's abstain recall, so what is reported here is the **two kinds of refusal it
    made**: on an answerable question a gate refusal is a lost answer, and on a never-told one it
    is the work the gate was added for. The bridge's own answer to a gated question does not
    exist -- it was never asked, which is the whole saving -- so unlike the grounding check
    (`_grounding_report`) the price cannot be scored, and the count of answerable refusals is
    reported in its place rather than left out.

    None when no record carries the field, which is every reader run and every ungated bridge
    run; a zero there would read as "the gate ran and refused nothing".
    """
    rows = [r for r in records if r.get("bridge_gated") is not None]
    if not rows:
        return None
    refused = [r for r in rows if r["bridge_gated"]]
    idk = [r for r in refused if r["kind"] == "idk"]
    return {
        "n": len(rows),
        "n_gated": len(refused),
        "gated_rate": len(refused) / len(rows),
        "n_gated_answerable": len(refused) - len(idk),
        "n_gated_never_told": len(idk),
        "n_asked_the_bridge": len(rows) - len(refused),
        "what": "of the bridge-arm questions the reader's gate judged (n; a question that recalled nothing was "
                "refused before any model ran and is not counted), how many it refused, and of those how many were "
                "answerable -- the gate's price, an answer the bridge was never allowed to try -- and how many were "
                "about something never told, which is the work it was added for. What the bridge would have said to "
                "a gated question does not exist: not asking it is the saving, so the price is a count and not a "
                "score",
    }


def _collapse_report(records: list[dict]) -> dict | None:
    """What the recency collapse kept out of the bridge's prompt, and what it cost
    (``--bridge-collapse``).

    The rule is the memory's own supersession (`MemoryConfig.topic_sim`) applied at ask time to
    what the bridge is shown, and it exists because the bridge cannot do recency for itself: it
    named the stale value and not the latest on 0.315 of changed-fact questions against the
    latent reader's 0.183 (`docs/log/mind-eval-bridge-rescored.md`). Its effect on the answers is
    in ``A2_stale_answer_rate_contains`` and ``A2_latest_value_contains``; what is reported here
    is **how often it fired and on what**, because a rule whose effect is measured and whose
    reach is not cannot be read at all.

    The ``update`` cell is reported on its own, since that is the cell the rule exists for, and
    split by whether a dropped entry was a **support** entry. Which way round to read that is
    fixed by the episode format and stated here rather than left to a label: an update question's
    support is the fact that holds the *latest* value (the superseded line is not in its
    ``support``), so ``n_dropped_not_support`` is the rule doing its work -- the stale entry taken
    out of the prompt -- and ``n_dropped_support`` is its price: the entry that answers the
    question dropped because something newer sat inside ``topic_sim`` of it.

    None when no record carries the field, which is every reader run and every
    ``--no-bridge-collapse`` run; a zero there would read as "it ran and dropped nothing".
    """
    rows = [r for r in records if r.get("n_bridge_collapsed") is not None]
    if not rows:
        return None
    fired = [r for r in rows if r["n_bridge_collapsed"]]
    dropped = sum(r["n_bridge_collapsed"] for r in rows)
    update = [r for r in rows if r.get("kind") == "update"]
    up_dropped = sum(r["n_bridge_collapsed"] for r in update)
    up_support = sum(r.get("n_bridge_collapsed_support") or 0 for r in update)
    return {
        "n": len(rows),
        "n_collapsed": len(fired),
        "collapsed_rate": len(fired) / len(rows),
        "n_dropped": dropped,
        "mean_dropped": dropped / len(rows),
        "update": {
            "n": len(update),
            "n_collapsed": sum(1 for r in update if r["n_bridge_collapsed"]),
            "collapsed_rate": None if not update else sum(1 for r in update if r["n_bridge_collapsed"]) / len(update),
            "n_dropped": up_dropped,
            "n_dropped_support": up_support,
            "n_dropped_not_support": up_dropped - up_support,
            "dropped_support_rate": None if not up_dropped else up_support / up_dropped,
        },
        "what": "of the bridge-arm questions the collapse ran on (n; a question the reader's gate refused or that "
                "recalled nothing was never shown anything, and is not counted), how many had at least one entry "
                "kept out of the prompt and how many entries in total. The `update` cell is the one the rule exists "
                "for and is split by support: an update question's support is the fact holding the LATEST value, so "
                "n_dropped_not_support is the superseded entry taken out -- the work -- and n_dropped_support is the "
                "price, the answering entry dropped because something newer was inside topic_sim of it. The recall "
                "itself did not move: every record's recalled_ids are the whole of it",
    }


def _repair_damage(rows: list[dict], field: str) -> dict:
    """The corrector's two rates over one cell of records, by the scorer ``field``.

    The pair, and never one of them: an arm that repairs a quarter of the misses while breaking a
    tenth of the hits moves the pool by almost nothing and makes the system worse where it was
    working (`docs/log/bench-strings-qwen2.md`). So the denominators are split by what the
    **draft** scored -- of the questions the first pass got wrong, the share the corrector made
    right; of the ones it got right, the share it made wrong -- which is the same arithmetic the
    string bench reports and lets the two be read against each other.

    ``field`` is ``contains`` (a binary: is the gold string in the answer, whole-token at both
    ends) or ``em``. F1 is reported as means beside these, not as a rate, because "right" has to
    be a yes or a no for a repair to be countable.
    """
    wrong = [r for r in rows if r[f"draft_{field}"] == 0.0]
    right = [r for r in rows if r[f"draft_{field}"] == 1.0]
    repaired = sum(1 for r in wrong if r[field] == 1.0)
    damaged = sum(1 for r in right if r[field] == 0.0)
    return {"n": len(rows), "n_draft_wrong": len(wrong), "n_draft_right": len(right),
            "n_repaired": repaired, "n_damaged": damaged,
            "repair": None if not wrong else repaired / len(wrong),
            "damage": None if not right else damaged / len(right),
            "draft": None if not rows else sum(r[f"draft_{field}"] for r in rows) / len(rows),
            "corrected": None if not rows else sum(r[field] for r in rows) / len(rows),
            "delta": None if not rows else (sum(r[field] for r in rows)
                                            - sum(r[f"draft_{field}"] for r in rows)) / len(rows)}


def _correction_report(records: list[dict]) -> dict | None:
    """What row A19's corrector did to this block's answers, and what it cost (``--correct``).

    The mechanism is decision 26's: the answer is re-read beside the reader's reconstructions of
    the entries it recalled and corrected where it disagrees with them about a name, a code or a
    number (`jepa.mind.correct`). On the string bench the model arm gained **+0.120** verbatim
    over the single pass at a pooled damage of 0.048 (`docs/log/bench-strings-qwen2.md`); this is
    the same read on the *system's* own questions, which is what row A19's second clause asks
    for and what the bench cannot answer -- the bench has one told fact per memory and no
    distractors of the kind a real recall brings back.

    Three things are reported, and all three because none of them stands alone: how many answers
    it **altered** (a corrector that never fires is not a mechanism), and per question kind the
    **repair** and the **damage** (`_repair_damage`) under containment, with the token-F1 means
    beside them because A1 and A4 are scored on F1 and a repair that moved containment without
    moving F1 is a repair of nothing the table reads. Per kind first and the pool after: a code
    in a told fact and a span out of a SQuAD sentence are different problems and a bare mean over
    them is the defect `CLAUDE.md` names.

    None when no record carries the fields, which is every run at ``--correct off``; a zero there
    would read as "the corrector ran and changed nothing".
    """
    rows = [r for r in records if r.get("correction_ran") is not None]
    if not rows:
        return None
    ran = [r for r in rows if r["correction_ran"]]
    kinds = sorted({r["kind"] for r in ran})
    out = {
        "n": len(rows),
        "n_corrector_ran": len(ran),
        "n_skipped": len(rows) - len(ran),
        "n_changed": sum(1 for r in ran if r["correction_changed"]),
        "changed_rate": None if not ran else sum(1 for r in ran if r["correction_changed"]) / len(ran),
        # Why it did not change what it did not change, as a count per reason: `correct.py`
        # writes one of these on every audit, and a corrector that is silently doing nothing
        # (no rare string in the draft, nothing recalled to correct against, the guard refusing
        # every rewrite) looks exactly like one that had nothing to do without it.
        "reasons": dict(Counter(str((r["correction"] or {}).get("reason")) for r in ran)),
        "by_kind": {kind: _repair_damage([r for r in ran if r["kind"] == kind], "contains") for kind in kinds},
        "pooled": _repair_damage(ran, "contains"),
        "pooled_em": _repair_damage(ran, "em"),
        "f1": {"draft": None if not ran else sum(r["draft_f1"] for r in ran) / len(ran),
               "corrected": None if not ran else sum(r["f1"] for r in ran) / len(ran),
               "delta": None if not ran else (sum(r["f1"] for r in ran) - sum(r["draft_f1"] for r in ran)) / len(ran),
               "by_kind": {kind: {"draft": sum(r["draft_f1"] for r in ran if r["kind"] == kind)
                                  / sum(1 for r in ran if r["kind"] == kind),
                                  "corrected": sum(r["f1"] for r in ran if r["kind"] == kind)
                                  / sum(1 for r in ran if r["kind"] == kind)}
                           for kind in kinds}},
        "what": "of the questions this block asked (n), how many the corrector actually looked at -- a refusal is "
                "never corrected and a question that recalled nothing has nothing to correct against, so both are "
                "in n_skipped and out of every rate below -- and of those, how many answers it altered. `repair` is "
                "over the answers the first pass got WRONG (of those, the share the corrector made right) and "
                "`damage` over the ones it got RIGHT (of those, the share it made wrong), both under the "
                "containment scorer, per question kind and then pooled; delta is the difference the two make to "
                "the cell. The token-F1 means are beside them because A1 and A4 are scored on F1. Both rates or "
                "neither: a corrector is judged by the pair",
    }
    return out


def gate_report(units: list[dict], *, key: str = "gate") -> dict:
    """A5, pooled over units by summing counts and dividing once: no mean over rates whose
    denominators differ. ``key`` is which accounting to pool -- ``gate`` is the run's own and
    ``gate_no_compose`` is A11's baseline arm, whose A5 numbers the row compares against."""
    noise = Counter()
    facts = Counter()
    ans = {"n": 0, "support_in_slow": 0.0, "answerable_from_slow": 0.0, "answerable_from_slow_raw_recall": 0.0}
    controls = {"ungated": {"noise": 0.0, "ans": 0.0, "ans_raw": 0.0, "n": 0},
                "oracle": {"noise": 0.0, "ans": 0.0, "ans_raw": 0.0, "n": 0}}
    for u in units:
        g = u.get(key)
        if not g:
            continue
        for field_name in ("n", "rejected", "in_slow", "in_fast", "gone"):
            noise[field_name] += g["noise_lines"][field_name]
            facts[field_name] += g["fact_lines"][field_name]
        cell = g.get("answerable")
        if cell:
            ans["n"] += cell["n"]
            ans["support_in_slow"] += cell["support_in_slow"] * cell["n"]
            ans["answerable_from_slow"] += cell["answerable_from_slow"] * cell["n"]
            ans["answerable_from_slow_raw_recall"] += cell.get("answerable_from_slow_raw_recall", 0.0) * cell["n"]
        for name, c in (g.get("controls") or {}).items():
            if name in controls and c.get("noise_to_slow_rate") is not None:
                controls[name]["noise"] += c["noise_to_slow_rate"] * g["noise_lines"]["n"]
                controls[name]["ans"] += (c["answerable_from_slow"] or 0.0) * (cell["n"] if cell else 0)
                controls[name]["ans_raw"] += (c.get("answerable_from_slow_raw_recall") or 0.0) * (cell["n"] if cell
                                                                                                  else 0)
                controls[name]["n"] += g["noise_lines"]["n"]
    out = {
        "noise_lines": dict(noise), "fact_lines": dict(facts),
        "noise_to_slow_rate": None if not noise["n"] else noise["in_slow"] / noise["n"],
        "noise_rejected_rate": None if not noise["n"] else noise["rejected"] / noise["n"],
        "fact_to_slow_rate": None if not facts["n"] else facts["in_slow"] / facts["n"],
        "n_answerable": ans["n"],
        "support_in_slow": None if not ans["n"] else ans["support_in_slow"] / ans["n"],
        "answerable_from_slow": None if not ans["n"] else ans["answerable_from_slow"] / ans["n"],
        "answerable_from_slow_raw_recall": None if not ans["n"] else
        ans["answerable_from_slow_raw_recall"] / ans["n"],
    }
    for name, where in (("ungated", "floor_ungated"), ("oracle", "ceiling_oracle_gate")):
        c = controls[name]
        if c["n"]:
            out[where] = {"noise_to_slow_rate": c["noise"] / c["n"],
                          "answerable_from_slow": None if not ans["n"] else c["ans"] / ans["n"],
                          "answerable_from_slow_raw_recall": None if not ans["n"] else c["ans_raw"] / ans["n"]}
    if "floor_ungated" in out:
        out["controls_note"] = (
            "floor_ungated is the memory with **no worth scorer at all**: every line is admitted, and because the "
            "score is what the worth consolidation route reads, that route is off there too. So it is not an upper "
            "bound on noise reaching the slow store -- a scorer calibrated on other noise can push more through than "
            "no scorer does, and when noise_to_slow_rate is above this floor that is what has happened. "
            "ceiling_oracle_gate keeps the scorer and replaces only the write decision.")
    return out


def contains_metrics(records: list[dict], *, n_boot: int, seed: int) -> dict:
    """Row A14's four containment numbers for one cell, in the shape `eval_reader.summarise`
    gives the span ones, so a cell carries both scorers and a caller picks by field name.

    ``contains`` is the pooled rate and ``contains_answerable`` leaves out the questions whose
    gold answer is the abstention -- A4 is read there, exactly as it is read off
    ``f1_answerable``. ``latest_value_contains`` and ``stale_rate_contains`` are A2's two
    clauses over the ``update`` questions of the cell, the same selection ``stale_rate`` uses,
    so they exist (with a null value) on a cell that has none rather than disappearing from it.
    """
    n = len(records)
    got = np.array([r["contains"] for r in records], dtype=float)
    stale = np.array([r["stale_contains"] for r in records], dtype=float)
    gold_idk = np.array([r["kind"] == "idk" for r in records], dtype=float)
    upd = np.array([r["kind"] == "update" for r in records], dtype=float)
    kw = {"n_boot": n_boot, "seed": seed}
    return {
        "contains": ER.bootstrap_ratio(got, np.ones(n), **kw),
        "contains_answerable": ER.bootstrap_ratio(got * (1 - gold_idk), 1 - gold_idk, **kw),
        "latest_value_contains": ER.bootstrap_ratio(got * upd, upd, **kw),
        "stale_rate_contains": ER.bootstrap_ratio(stale * upd, upd, **kw),
    }


def _cells(out: dict, records: list[dict]):
    """Every summarised cell of a breakdown beside the records it was summarised from, so the
    containment numbers are computed over exactly the questions the span numbers were: two
    functions choosing a cell's questions would be two chances to choose them differently."""
    yield out["overall"], records
    for src, cell in out["by_source"].items():
        yield cell, [r for r in records if r["source"] == src]
    for key, cell in out["by_source_kind"].items():
        src, kind = key.rsplit("/", 1)
        yield cell, [r for r in records if r["source"] == src and r["kind"] == kind]
    for kind, cell in out["by_kind"].items():
        yield cell, [r for r in records if r["kind"] == kind]


def breakdown(records: list[dict], *, n_boot: int, seed: int) -> dict:
    """`eval_reader.breakdown` plus a per-kind cell. The acceptance rows are written per kind
    (A1 is ``single``, A2 is ``update``) and a file may hold more than one source, so a cell
    keyed by source alone cannot carry them.

    Every cell then carries row A14's containment numbers beside its span ones
    (`contains_metrics`), on every arm and at either answerer: a row read under one scorer needs
    its floor and its ceiling under the same one, and the reader's rows do not move, because a
    span contains itself.
    """
    out = ER.breakdown(records, n_boot=n_boot, seed=seed)
    out["by_kind"] = {kind: ER.summarise([r for r in records if r["kind"] == kind], n_boot=n_boot, seed=seed)
                      for kind in KINDS if any(r["kind"] == kind for r in records)}
    for cell, rows in _cells(out, records):
        cell.update(contains_metrics(rows, n_boot=n_boot, seed=seed))
    return out


def evaluate_block(mind: Mind, units: list[Unit], opts: Options, *, label: str, on_unit=None) -> tuple[dict, list[dict]]:
    """Run every unit and summarise the block: the system's metrics, then its floors and
    ceilings as fields of the same object. Returns ``(block, per-unit results)``."""
    done: list[dict] = []
    for n, unit in enumerate(units, 1):
        opts.say(f"[{n}/{len(units)}] {label} {unit.uid}: {len(unit.lines)} lines, {len(unit.questions)} questions")
        done.append(run_unit(mind, unit, opts))
        if on_unit:
            on_unit(done)
    kw = {"n_boot": opts.n_boot, "seed": opts.seed}
    true = pool(done, "true")
    block = {"label": label, "n_units": len(done), "n_questions": len(true),
             # How the questions were asked, recorded beside what they scored: a twohop number
             # means nothing without the number of rounds of recall that produced it.
             "ask": {"k": opts.k, "hops": mind.hops, "expand_k": mind.expand_k, "expand_decay": mind.expand_decay,
                     "hop_k": mind.hop_k, "hop_min_sim": mind.hop_min_sim, "hop_when": mind.hop_when,
                     # ``hops``, ``hop_when`` and ``second_look`` in one word: "every ask",
                     # "second look only" or "never". A row read off an arm whose hop never fired
                     # has to say so here and not leave it to be worked out from three fields.
                     "hop_runs": mind.hop_runs, "compose_slots": mind.compose_slots,
                     "reader_can_hop": mind.can_hop,
                     "recall_min_sim": mind.min_sim, "abstain_threshold": mind.abstain_threshold,
                     # Row A14's refusal knob, beside the other two and for the same reason: it
                     # decides which questions are *asked* of the bridge at all. Recorded at
                     # either answerer, so an artefact is never read as one from before the gate.
                     "bridge_gate": mind.bridge_gate,
                     # ...and which entries it is *shown*: at ``bridge_collapse`` a told entry
                     # with a newer told entry inside topic_sim of it is not reconstructed. It is
                     # retrieval's neighbour and not retrieval -- the recall on every record is
                     # the whole of it -- so it belongs here, beside the floors and the cap.
                     "bridge_collapse": mind.bridge_collapse,
                     # Row A19: which corrector re-read the answers of this block. Inside ``ask``
                     # and not beside it, unlike ``answerer``: it is a setting of how a question
                     # is answered, it is recorded at every setting including "off", and it is
                     # the one addition to this object that can move what a row is scored on --
                     # so an artefact that did not say it would be read at an unknown readout.
                     "correct": mind.correct,
                     "second_look": mind.second_look, "max_entries": mind.max_entries},
             # Row A14: who turned the recall into words. Beside ``ask`` and not inside it,
             # because ``ask`` is how a question was *retrieved* and this is who then read it --
             # and because three tests pin that object exactly, so a run at --answerer reader
             # writes the retrieval record it has always written. At either answerer, so no
             # artefact can be read as the wrong arm.
             "answerer": mind.answerer,
             "metrics": breakdown(true, **kw), "retrieval": retrieval_report(true, **kw), "gate": gate_report(done),
             # Row A31's cost side on every arm, the hop-off arm included (a fire rate of zero
             # and its seconds are what the during-arms are compared against).
             "hop": hop_report(true),
             # Decision 46 (row A54): who read the recall, in every block.
             "reader": mind.reader_record()}
    if mind.reader_form == READER_TEXT:
        block["text_read"] = text_read_report(true)
    if mind.hop_when == DURING:
        # Row A31's settings, inside ``ask`` only when they are read, so every other run writes
        # the ``ask`` object it always wrote.
        block["ask"]["hop_during"] = mind.hop_during
        called = call_report(true)
        if called is not None:
            # The call route's per-kind rates, present only on a call arm or its score-only run.
            block["call"] = {**called, "record_call": bool(getattr(mind, "record_call", False))}
    if mind.random_query_seed is not None:
        block["ask"]["random_query_seed"] = mind.random_query_seed
    if mind.bridge is not None:
        block["bridge"] = dict(mind.bridge.info)
    recon = _reconstruction_report(true)
    if recon:
        block["reconstruction"] = recon
    grounded = _grounding_report(true)
    if grounded:
        block["grounding"] = grounded
    # Named ``answer_gate`` and not ``gate``: ``block["gate"]`` is A5's write gate, and two
    # different gates under one key is the kind of collision an artefact is misread through.
    at_the_gate = _answer_gate_report(true)
    if at_the_gate:
        block["answer_gate"] = at_the_gate
    # Row A14's recency collapse, by the same rule: present only where it ran, so an artefact
    # from --no-bridge-collapse cannot be read as one where nothing needed collapsing.
    collapsed = _collapse_report(true)
    if collapsed:
        block["collapse"] = collapsed
    # Row A19's corrector, by the same rule: present only where it ran, so a --correct off
    # artefact cannot be read as one whose corrector found nothing to do.
    mended = _correction_report(true)
    if mended:
        block["correction"] = mended
    hopped = query_report(true)
    if hopped:
        block["query"] = hopped
    if any(u.get("compose") for u in done):
        block["compose"] = _compose_block(done)
    if any(u.get("consolidate") for u in done):
        block["closed_book_after_sleep"] = _closed_book_block(mind, done, true, **kw)
    for arm, key in (("empty_memory", "floor_empty_memory"), ("closed_book", "floor_closed_book"),
                     ("shuffled", "floor_shuffled_memory"), ("gold", "ceiling_gold_retrieval"),
                     ("text", "ceiling_text_oracle"), ("slow_only", "slow_store_only"),
                     ("single_recall", "floor_single_recall"), ("expand_recall", "hops2_expansion"),
                     ("random_query", "floor_random_query"), ("no_compose", "no_compose"),
                     # Row A14's three arms beside the configured one, all on the same memory.
                     ("latent_reader", "floor_latent_reader"), ("bridge_shuffled", "floor_bridge_shuffled"),
                     ("bridge_gold_text", "ceiling_bridge_gold_text")):
        rows = pool(done, arm)
        if rows:
            block[key] = breakdown(rows, **kw)
            hopped = query_report(rows)
            if hopped:   # the A11 baseline arm also asks with this run's own hops
                block[key]["query"] = hopped
            if any(r.get("hop_fired") is not None for r in rows):   # A12's floor arm under A31
                block[key]["hop"] = hop_report(rows)
            if arm == "no_compose":
                # A11's baseline is a whole run of the system, so it carries the two diagnostics
                # the row's second clause is read from: its own retrieval report and its own A5.
                block[key]["retrieval"] = retrieval_report(rows, **kw)
                block[key]["gate"] = gate_report(done, key="gate_no_compose")
                block[key]["what"] = ("every episode told into a second fresh memory with composition off: the same "
                                      "lines, the same order, the same one sleep, and no composite written")
            if arm in ("single_recall", "expand_recall", "random_query"):
                # The same diagnostics on the other rules' arms, because A8's and A12's whole
                # claim is about *which* of the two support facts arrives under each of them.
                block[key]["retrieval"] = retrieval_report(rows, **kw)
                block[key]["what"] = (
                    ("the questions asked again on the same memory with one round of recall on the question's own "
                     "key, which is what every number before 2026-09-19 was produced with; the twohop cell alone "
                     "at --hops 2, every question at --hops learned, because A12 reads A1 and A2 here too")
                    if arm == "single_recall" else
                    ("the twohop cell asked again on the same memory under A8's rule: a second round keyed by each "
                     "recalled entry's own stored key, at this run's expand_k and expand_decay")
                    if arm == "expand_recall" else
                    ("A12's floor: the twohop cell asked again with the learned hop and the reader's emitted query "
                     "replaced by a seeded random unit vector of the same dimension (seeded from --seed and the "
                     "question's own text, so it is the same vector in any run of this command). Same hop floor, "
                     "same hop_k, same context cap, same second look, same hop_when -- so at hop_when='second_look' "
                     "the floor arm also asks for nothing in particular only on the questions its first look "
                     "refused: what changes is only what was asked for, which is what the row claims"))
            if arm == "latent_reader":
                # A14's comparison arm is a whole run of the system, so it carries the diagnostic
                # the row is read against: was the entry that answers the question there for both?
                block[key]["retrieval"] = retrieval_report(rows, **kw)
            if arm in ("latent_reader", "bridge_shuffled", "bridge_gold_text"):
                block[key]["what"] = (
                    ("row A14's comparison arm: the same questions on the same memory with the same recall, "
                     "answered by the latent reader instead of the bridge (untouching). Every number before "
                     "2026-09-19 was produced by this arm, so it is where the bridge has to be an improvement")
                    if arm == "latent_reader" else
                    ("row A14's floor: the same instruct model handed the reader's reconstructions of a **shuffled** "
                     "recall -- the same entries floor_shuffled_memory hands the reader, drawn once for both, from "
                     "lines that are not this question's support or any other version of it. A bridge that still "
                     "answers is answering from the question and its own weights")
                    if arm == "bridge_shuffled" else
                    ("row A14's ceiling: the same instruct model handed each question's gold told lines as text, "
                     "with no retrieval and no reconstruction in the way (`Mind.answer_from_texts`). The gap to the "
                     "bridge arm is what the vector round trip costs, which decision 16 stated as the price up "
                     "front"))
                if arm != "latent_reader":
                    block[key]["reconstruction_note"] = ("this arm answers from words it was handed, so its records "
                                                         "carry the texts under `reconstructed` and the support "
                                                         "counts are None: nothing here came out of a recall")
    if "ceiling_text_oracle" not in block:
        block["ceiling_text_oracle"] = {"skipped": "no --text-checkpoint was given, so the raw-sentence ceiling for "
                                                   "this data was not measured"}
    block["floor_empty_memory_note"] = ("a fresh memory recalls nothing and `Mind.ask` returns the abstention string "
                                        "without calling the reader, so this floor cannot fail; floor_closed_book is "
                                        "the one that can")
    block["units"] = [{k: v for k, v in u.items() if k != "records"} for u in done]
    return block, done


# --------------------------------------------------------------------------------------
# The acceptance table
# --------------------------------------------------------------------------------------

SIGNS = {"ge": "≥", "le": "≤", "gt": ">"}


def row(name: str, value, *, extra: dict | None = None, bar: float | None = None) -> dict:
    """One acceptance cell: the value, the bar it is read against, and the verdict.

    ``bar`` overrides the acceptance table's fixed number for a row whose floor is **measured in
    the same run** (A12's second clause is read against the question key's own recall on the same
    questions). A cell whose bar was never measured passes nothing: ``passes`` is None, which
    `_passes` then reports as a verdict nobody may read as a pass.
    """
    fixed, direction = BARS[name]
    bar = fixed if bar is None else float(bar)
    v = value.get("value") if isinstance(value, dict) else value
    ok = None if v is None or bar is None else (v >= bar if direction == "ge" else
                                                v <= bar if direction == "le" else v > bar)
    out = {"value": v, "bar": bar, "direction": direction, "passes": ok}
    if isinstance(value, dict):
        out["lo"], out["hi"], out["n"] = value.get("lo"), value.get("hi"), value.get("n")
    return {**out, **(extra or {})}


def acceptance(episodes: dict | None, squad: dict | None) -> dict:
    """Each row of the table this suite owns, with its bar and whether it is met."""
    out: dict = {}
    if episodes:
        m = episodes["metrics"]
        single = m["by_kind"].get("single") or {}
        update = m["by_kind"].get("update") or {}
        o = m["overall"]
        g = episodes["gate"]
        cell = {"kind": "single"}
        out["A1"] = {"what": "told facts among noise, one sleep, paraphrased questions; the single-fact cell",
                     "f1": row("A1_f1", single.get("f1")),
                     "floor_closed_book": _f1_of(episodes.get("floor_closed_book"), **cell),
                     "floor_shuffled_memory": _f1_of(episodes.get("floor_shuffled_memory"), **cell),
                     "ceiling_gold_retrieval": _f1_of(episodes.get("ceiling_gold_retrieval"), **cell),
                     "ceiling_text_oracle": _f1_of(episodes.get("ceiling_text_oracle"), **cell)}
        cell = {"kind": "update"}
        out["A2"] = {"what": "a fact told, then changed",
                     "latest_value_accuracy": row("A2_latest", update.get("em")),
                     "stale_answer_rate": row("A2_stale", update.get("stale_rate")),
                     "floor_closed_book": _f1_of(episodes.get("floor_closed_book"), **cell, field="em"),
                     "floor_shuffled_memory": _f1_of(episodes.get("floor_shuffled_memory"), **cell, field="em"),
                     "floor_shuffled_stale_rate": _f1_of(episodes.get("floor_shuffled_memory"), **cell,
                                                         field="stale_rate"),
                     "ceiling_gold_retrieval": _f1_of(episodes.get("ceiling_gold_retrieval"), **cell, field="em"),
                     "ceiling_text_oracle": _f1_of(episodes.get("ceiling_text_oracle"), **cell, field="em")}
        out["A3"] = {"what": "questions about things never told",
                     "abstain_recall": row("A3_abstain_recall", o.get("abstain_recall")),
                     "answer_rate_answerable": row("A3_answer_rate", o.get("answer_rate_answerable")),
                     "floor_always_answer": 0.0, "floor_always_abstain": 1.0,
                     "note": "the two floors are the two degenerate readers: always answering scores 0 on the first "
                             "row and 1 on the second, always abstaining the reverse, so only both together are a bar"}
        out["A5"] = {"what": "worth learning, judged at consolidation",
                     "noise_to_slow_rate": row("A5_noise_to_slow", g.get("noise_to_slow_rate")),
                     "facts_answerable_from_slow": row("A5_facts_from_slow", g.get("answerable_from_slow")),
                     "facts_answerable_from_slow_raw_recall": g.get("answerable_from_slow_raw_recall"),
                     "floor_ungated": g.get("floor_ungated"), "ceiling_oracle_gate": g.get("ceiling_oracle_gate"),
                     "definition": "a told fact counts as answerable from the slow store when its entry is live there "
                                   "and the system's own retrieval rule on the question's own key, slow store only, "
                                   "returns it (`Mind.look` at one hop: told entries at k, composites only in their "
                                   "reserved slots). The raw top-k over everything in the slow store is the "
                                   "_raw_recall field beside it, which is the same number a composite can win; the "
                                   "reader's score on the system's own recall is in slow_store_only"}
        out["A8"] = _a8(episodes)
        out["A11"] = _a11(episodes)
        out["A12"] = _a12(episodes)
        if episodes.get("closed_book_after_sleep"):
            out["A18"] = _a18(episodes)
    if squad:
        m = squad["metrics"]["overall"]
        out["A4"] = {"what": "SQuAD test articles written sentence by sentence into one memory",
                     "f1": row("A4_f1", m.get("f1_answerable") or m.get("f1")),
                     "n_entries": squad["units"][0]["memory"]["n_fast"] + squad["units"][0]["memory"]["n_slow"]
                     if squad.get("units") else None,
                     "floor_closed_book": _f1_of(squad.get("floor_closed_book"), field="f1_answerable"),
                     "floor_shuffled_memory": _f1_of(squad.get("floor_shuffled_memory"), field="f1_answerable"),
                     "ceiling_gold_retrieval": _f1_of(squad.get("ceiling_gold_retrieval"), field="f1_answerable"),
                     "ceiling_text_oracle": _f1_of(squad.get("ceiling_text_oracle"), field="f1_answerable")}
    if _answerer_of(episodes) == BRIDGE or _answerer_of(squad) == BRIDGE:
        out["A14"] = _a14(episodes, squad)
    out["passes"] = {k: _passes(v) for k, v in out.items() if k.startswith("A")}
    # Row A31 after the verdicts and outside them: every one of its bars compares two arms
    # (twohop F1 against hop-off's, entries added against hop-once's, A1 and A3 inside hop-off's
    # intervals), and one run is one arm, so it reports what it knows and decides nothing.
    if episodes:
        out["A31"] = _a31(episodes)
    return out


def _a31(episodes: dict) -> dict:
    """Row A31 as one arm can know it: the numbers the cross-arm comparison reads, nothing more.

    Written for every run and not only for ``--hop-when during``, because the row's comparison
    arms are ordinary runs -- hop off, hop once before answering -- and a script that compares
    arms should read one block of the same shape from each. ``fire_rate_by_kind`` and
    ``entries_added_by_kind`` are `hop_report`'s: the during-hop's own counts where the arm has
    them, the pre-answer hop's where it has that, zero where nothing hops.
    """
    m = episodes.get("metrics") or {}
    kinds = m.get("by_kind") or {}
    o = m.get("overall") or {}
    ask = episodes.get("ask") or {}
    hop = episodes.get("hop") or hop_report([])
    by_kind = hop.get("by_kind") or {}
    rand = episodes.get("floor_random_query") or {}

    def ci(node):
        node = node or {}
        return {k: node.get(k) for k in ("value", "lo", "hi", "n")} if node else None

    return {
        "what": "latent thinking during output: the reader's hop fires inside the answer (row A31). One arm's "
                "numbers; the bars are cross-arm and are read by a script over several of these blocks",
        "hops": ask.get("hops"), "hop_when": ask.get("hop_when"), "hop_runs": ask.get("hop_runs"),
        "hop_during": ask.get("hop_during"), "random_query_seed": ask.get("random_query_seed"),
        "hop_k": ask.get("hop_k"), "hop_min_sim": ask.get("hop_min_sim"), "k": ask.get("k"),
        "twohop_f1": ci((kinds.get("twohop") or {}).get("f1")),
        "A1_f1": ci((kinds.get("single") or {}).get("f1")),
        "A3_abstain_recall": ci(o.get("abstain_recall")),
        "A3_answer_rate_answerable": ci(o.get("answer_rate_answerable")),
        "fire_rate_by_kind": {k: v.get("fire_rate") for k, v in by_kind.items()},
        "entries_added_by_kind": {k: v.get("entries_added_mean") for k, v in by_kind.items()},
        "fire_rate": (hop.get("overall") or {}).get("fire_rate"),
        "entries_added_mean": (hop.get("overall") or {}).get("entries_added_mean"),
        "seconds_per_question": (hop.get("overall") or {}).get("seconds_per_question"),
        "shuffle_fallbacks": hop.get("shuffle_fallbacks"),
        "hop_dropped_total": hop.get("hop_dropped_total"),
        # The call route (``--hop-fire call:<tau>``): the share of each kind that called, and on
        # a --record-call run (score only, nothing fires) the mean score. None on other arms.
        "call_rate_by_kind": None if not episodes.get("call") else
        {k: v.get("call_rate") for k, v in episodes["call"]["by_kind"].items()},
        "call_prob_mean_by_kind": None if not episodes.get("call") else
        {k: v.get("call_prob_mean") for k, v in episodes["call"]["by_kind"].items()},
        "record_call": None if not episodes.get("call") else episodes["call"].get("record_call"),
        # The same arm's A12 floor, asked on the twohop cell with the query replaced by a seeded
        # random vector inside the same decode: present at --hops learned, None otherwise.
        "floor_random_query_twohop_f1": _f1_of(rand, kind="twohop"),
        "ceiling_gold_retrieval_twohop_f1": _f1_of(episodes.get("ceiling_gold_retrieval"), kind="twohop"),
        "floor_closed_book_twohop_f1": _f1_of(episodes.get("floor_closed_book"), kind="twohop"),
        "bars_pre_registered": "on the same checkpoint, at entries added <= the hop-once arm's: twohop F1 >= hop-off + "
                               "0.10, with A1 and A3 inside hop-off's intervals; a shuffled query moves the answer as "
                               "much as a random one and reads-nothing sits inside hop-off's interval; fire rate on "
                               "single and idk <= 0.25 (docs/plan/endgame.md, row A31)",
    }


def _a18(episodes: dict) -> dict:
    """Row A18: what the consolidation adapter answers closed book, between its floor and its
    ceiling, with the stale clause beside it.

    The bar is on ``f1_answerable`` -- "closed-book F1 on **told** facts" -- so the never-told
    questions, where a refusal scores 1.0, are out of both the value and its two bounds. The
    row's second clause is read as a comparison and not as a bar: no superseded fact may be
    answered from weights more often than the recall path answers it from the memory, so the
    verdict is the difference of two rates measured in this same run on these same questions.

    The row's third clause -- A1 to A5 through recall unchanged -- is not computed here, because
    its baseline is another run (`docs/log/mind-eval-qwen.json`) and this file holds one. What is
    here instead is the reason it is cheap to check: a reading pass never sees the consolidation
    adapter (`reader.LoRALinear` applies one at a time), so A1-A5 in this report must be
    *identical* to the run without the mechanism and not merely inside their intervals. A
    difference is a defect in the mechanism, not a cost of it.
    """
    block = episodes["closed_book_after_sleep"]
    got, floor, ceiling = block.get("with_adapter"), block.get("adapter_disabled"), block.get("through_recall")
    stale = block.get("stale_rate") or {}
    mine, theirs = stale.get("with_adapter"), stale.get("through_recall")
    steps = ((block.get("training") or {}).get("total_steps")) or 0
    # An adapter that took no step did not measure this row: its closed-book arm *is* its floor
    # arm, and a value here would be the base model's own knowledge under row A18's name. None,
    # so the cell reports unmeasured rather than a pass.
    value = (got or {}).get("overall", {}).get("f1_answerable") if steps else None
    return {
        "what": "sleep-time consolidation into weights: the told facts of each episode asked with the memory "
                "switched off entirely, right after the sleep that trained on them",
        "closed_book_f1": row("A18_closed_book", value),
        # The floor is a clause and not a note: the row says "closed book before any sleep
        # (0.000)", and a floor that answers is a base model that already knew the told facts,
        # under which the number above bounds nothing.
        "floor_adapter_disabled": row("A18_floor", _f1_of(floor, field="f1_answerable")),
        # ...and the second clause, as a pair with a verdict: a superseded value answered from
        # weights against the same rate on the recall path, over the same `update` questions of
        # the same run. The bar is measured here, as A12's answer-fact clause is.
        "stale_from_weights": row("A18_stale", mine, bar=theirs,
                                  extra={"through_recall": theirs}),
        "ceiling_through_recall": _f1_of(ceiling, field="f1_answerable"),
        "readable": block.get("readable"),
        "readable_note": block.get("readable_note"),
        "training": block.get("training"),
        "note": "A1-A5 in this report are through recall with the adapter attached and trained; one adapter applies "
                "at a time, so they must be identical to the run without --consolidate-weights, not merely inside "
                "their intervals. Retention is not measured: each episode's questions are asked right after its own "
                "sleep",
    }


def _answerer_of(block: dict | None) -> str | None:
    """Who turned this block's recalls into words (row A14), or None on a block from before it."""
    return (block or {}).get("answerer")


def _bridge_of(*blocks) -> dict:
    """The bridge that answered, off whichever block ran; an empty dict when none did.

    The two blocks are one ``Mind``'s, so they carry the same object and the first that exists
    is the one. A dict rather than None so a caller can read a field off it without a guard.
    """
    for block in blocks:
        got = (block or {}).get("bridge")
        if got:
            return got
    return {}


def _a8(episodes: dict) -> dict:
    """Row A8: a two-hop question reached by a second recall keyed from the first.

    The bar is a *difference* and both of its terms come from this one run -- the ``twohop`` cell
    as the system was configured, and the same cell asked again with the expansion off. A run at
    ``--hops 1`` has only one of them and says so rather than reporting a gain of zero, which
    would read like a measured failure of the mechanism instead of a mechanism never switched on.
    """
    ask = episodes.get("ask") or {}
    what = "two-hop questions answered by a second recall keyed from the first"
    hops = ask.get("hops", 1)
    cell = (episodes["metrics"]["by_kind"] or {}).get("twohop") or {}
    base = _f1_of(episodes.get("floor_single_recall"), kind="twohop")
    got = (cell.get("f1") or {}).get("value")
    if hops != 2:
        # At ``--hops learned`` the expansion *is* run, as A12's third arm, but not as the system
        # under test; its number is `A12.twohop_f1_hops2_expansion` and this row stays unmeasured
        # rather than borrowing a baseline arm's F1 and reading like a configured run.
        where = (" the A8 rule's own number on this run is acceptance.A12.twohop_f1_hops2_expansion."
                 if hops == LEARNED else "")
        return {"what": what, "hops": hops, "twohop_f1": got,
                "skipped": f"not measured: the run asked with hops={hops}, so the row's first number is not the "
                           f"system it scores; --hops 2 produces both.{where}"}
    if base is None or got is None:
        return {"what": what, "hops": hops, "twohop_f1": got,
                "skipped": "not measured: these episodes hold no twohop question"}
    two = episodes.get("retrieval", {}).get("twohop_support_recall") or {}
    one = (episodes.get("floor_single_recall", {}).get("retrieval") or {}).get("twohop_support_recall") or {}
    return {
        "what": what, "hops": hops, "expand_k": ask.get("expand_k"), "expand_decay": ask.get("expand_decay"),
        "twohop_f1_hops2": got, "twohop_f1_hops1": base,
        "gain": row("A8_gain", got - base, extra={"n": (cell.get("f1") or {}).get("n")}),
        "floor_single_recall": base,
        "ceiling_gold_retrieval": _f1_of(episodes.get("ceiling_gold_retrieval"), kind="twohop"),
        "ceiling_text_oracle": _f1_of(episodes.get("ceiling_text_oracle"), kind="twohop"),
        # What the row is really about: whether the fact that answers the question arrives.
        "support_recall_hops2": {k: (two.get(k) or {}).get("value") for k in ("bridge", "answer_fact", "both")},
        "support_recall_hops1": {k: (one.get(k) or {}).get("value") for k in ("bridge", "answer_fact", "both")},
        "note": "the bar is a difference: the twohop cell with the expansion on, less the same cell asked again on "
                "the same memory with it off. The floor is that single recall and the ceiling is gold retrieval, "
                "both read on the twohop cell and not on the pool",
    }


def _hop_when_note(hop_when, hop_runs) -> str:
    """One sentence naming the look the hop ran on, for the row's note and its markdown.

    Written once and read from both, because a row whose gain is over the refusals alone and a
    row whose gain is over every question are two different claims and the artefact has to say
    which in words, not only in a field (`docs/log/mind-eval-hop3.md`, row A12).
    """
    if hop_runs == "never":
        return ("The hop never ran in this run: hop_when='second_look' with the second look off, so the learned arm "
                "is the single recall under another name and the gain is zero by construction, not by measurement.")
    if hop_when == DURING:
        return ("The hop ran **inside the answer** (row A31): no pre-answer round on any look, the reader's decode "
                "firing where its rule said and reading what the memory returned from there on. The learned arm here "
                "is that decode, and acceptance.A31 says how often it fired and what it added.")
    if hop_when == "always":
        return ("The hop ran on the **first look of every question**, which is what mind-eval-hop3 measured: it met "
                "both clauses there and cost A1 0.091, all of it on single-fact questions the first look had already "
                "answered. Read A1_f1_unchanged before the gain.")
    return ("The hop ran on the **second look only** -- the questions the first look refused -- so a first-look "
            "answer is the single recall's answer entry for entry, which is why A1_f1_unchanged is a construction "
            "and not a finding, and why the gain is over the refused twohop questions alone rather than the cell.")


def _a12(episodes: dict) -> dict:
    """Row A12: a latent hop at ask time, the second recall keyed by the reader's own query.

    Two clauses, both from this one run. The **gain** is the twohop cell asked with the learned
    hop less the same cell asked again on the same memory at one hop -- the same floor A8 is
    read against, so the two rows are comparable and the A8 rule's own number
    (``hops2_expansion``) sits beside them as the third way of asking. The **second clause** is
    retrieval and not reading: the emitted query has to find the fact that *answers* the question
    more often than the question's own key does, which is the thing a single recall cannot do and
    the reason A8 needed a wider context to do it at all. A1, A2 and A5 are reported beside their
    single-recall values because a two-hop gain paid for with the told facts is not a gain.

    ``floor_random_query`` is the row's own floor and carries no verdict: the same hop asking for
    nothing in particular, on the same questions in the same run. It is what says whether either
    clause was earned by *what the query asked for* rather than by a second round of recall
    having happened at all.

    ``hop_when`` and ``hop_runs`` say **which look** produced every number here, because since
    `docs/log/mind-eval-hop3.md` the row has two systems in it: the hop on every question, which
    met both clauses and cost A1 0.091, and the hop gated to the second look, which can only be
    reached by a question the first look refused. The arithmetic is the same either way -- the
    floor is still the same cell at one recall, in the same run -- but a gain measured under the
    gate is a gain over the refusals alone, and the field is what stops the two being compared as
    though they were one number.
    """
    ask = episodes.get("ask") or {}
    hops = ask.get("hops", 1)
    what = "a second recall keyed by a vector the reader emits from its own hidden state, no token decoded"
    cell = (episodes["metrics"]["by_kind"] or {}).get("twohop") or {}
    got = (cell.get("f1") or {}).get("value")
    if hops != LEARNED:
        return {"what": what, "hops": hops, "twohop_f1": got,
                "skipped": f"not measured: the run asked with hops={hops}, so the learned hop never ran and only "
                           "one of the row's numbers exists; --hops learned produces both"}
    single = episodes.get("floor_single_recall") or {}
    base = _f1_of(single, kind="twohop")
    if base is None or got is None:
        return {"what": what, "hops": hops, "twohop_f1_learned": got,
                "skipped": "not measured: these episodes hold no twohop question"}
    learned_two = (episodes.get("retrieval") or {}).get("twohop_support_recall") or {}
    one_two = ((single.get("retrieval") or {}).get("twohop_support_recall") or {})
    expand = episodes.get("hops2_expansion") or {}
    expand_two = ((expand.get("retrieval") or {}).get("twohop_support_recall") or {})
    # The row's own floor: the same hop asking for nothing in particular.
    rand = episodes.get("floor_random_query") or {}
    rand_two = ((rand.get("retrieval") or {}).get("twohop_support_recall") or {})
    # The clause is read from the emitted query's **own round** -- every entry it brought back
    # over the hop floor, room in the reader's context or not -- and not from the context the
    # reader was finally handed, which is the number beside it. The two differ by exactly the
    # entries `Mind.hop` found and had no room for, and reading the clause off the second was the
    # defect that made the first A12 run unreadable (`docs/log/2026-09-19.md`).
    found = (learned_two.get("answer_fact_by_query") or {}).get("value")
    in_context = (learned_two.get("answer_fact") or {}).get("value")
    by_question_key = (one_two.get("answer_fact") or {}).get("value")
    m, g = episodes["metrics"], episodes["gate"]
    sm = single.get("by_kind") or {}
    return {
        "what": what, "hops": hops, "hop_k": ask.get("hop_k"), "hop_min_sim": ask.get("hop_min_sim"),
        # Which look the hop ran on, and whether it ran at all: "second_look" with the second look
        # off is a configured hop that never fires, and a gain of zero then has its reason here.
        "hop_when": ask.get("hop_when"), "hop_runs": ask.get("hop_runs"),
        "max_entries": ask.get("max_entries"),
        "twohop_f1_learned": got, "twohop_f1_single": base, "twohop_f1_hops2_expansion": _f1_of(expand, kind="twohop"),
        "gain": row("A12_gain", got - base, extra={"n": (cell.get("f1") or {}).get("n")}),
        # The second clause, against a floor measured on the same questions in the same run.
        "answer_fact_recall_learned": found, "answer_fact_recall_question_key": by_question_key,
        # The same fact as it reached the *reader*, which is the number the clause used to be
        # read from. Under `answer_fact_recall_learned` by whatever the context cap kept out, and
        # named so the two can never be taken for one another.
        "answer_fact_in_context_learned": in_context,
        "finds_the_answer_fact": row("A12_answer_fact", found, bar=by_question_key,
                                     extra={"n": learned_two.get("n_by_query") or learned_two.get("n"),
                                            "what": "of the two facts a twohop question needs, how often the one "
                                                    "that answers it was returned by the emitted query's own recall "
                                                    "-- room in the reader's context or not -- against how often "
                                                    "the question's own key brought it back, which is what a single "
                                                    "recall is addressed with"}),
        # How the hop behaved over every question of the arm, so a reader sees at once whether it
        # was silenced by the floor or crowded out of the context.
        "query_diagnostics": episodes.get("query"),
        "floor_single_recall": base,
        # The floor the row's own column names: the same hop with a seeded random query in place
        # of the reader's, on the same questions in the same run. Both clauses are read against
        # it -- a gain and an answer-fact recall no better than this arm's are a second round
        # having happened, not a query having asked for the right thing. Reported and not judged:
        # the verdicts stay the two clauses above, and this says what they are worth.
        "floor_random_query": _f1_of(rand, kind="twohop"),
        "answer_fact_recall_random_query": (rand_two.get("answer_fact_by_query") or {}).get("value"),
        "query_diagnostics_random_query": rand.get("query"),
        "ceiling_gold_retrieval": _f1_of(episodes.get("ceiling_gold_retrieval"), kind="twohop"),
        "ceiling_text_oracle": _f1_of(episodes.get("ceiling_text_oracle"), kind="twohop"),
        "support_recall_learned": {k: (learned_two.get(k) or {}).get("value") for k in ("bridge", "answer_fact", "both")},
        "support_recall_single": {k: (one_two.get(k) or {}).get("value") for k in ("bridge", "answer_fact", "both")},
        "support_recall_hops2": {k: (expand_two.get(k) or {}).get("value") for k in ("bridge", "answer_fact", "both")},
        "mean_recalled_learned": (episodes.get("retrieval") or {}).get("mean_recalled"),
        "mean_recalled_single": (single.get("retrieval") or {}).get("mean_recalled"),
        "A1_f1_unchanged": _unchanged((m["by_kind"].get("single") or {}).get("f1"),
                                      (sm.get("single") or {}).get("f1"), labels=SIDES),
        "A2_latest_unchanged": _unchanged((m["by_kind"].get("update") or {}).get("em"),
                                          (sm.get("update") or {}).get("em"), labels=SIDES),
        "A2_stale_unchanged": _unchanged((m["by_kind"].get("update") or {}).get("stale_rate"),
                                         (sm.get("update") or {}).get("stale_rate"), labels=SIDES),
        # A5 is reported and **not** compared: the single-recall arm is the same memory asked
        # again, and the one sleep that decided every consolidation happened before any question
        # was asked, so no setting of --hops can move either rate. A control that cannot fail is
        # decoration (`docs/plan/failure-points.md`, shape 1) and is not dressed up as one here.
        "A5_noise_to_slow": g.get("noise_to_slow_rate"), "A5_facts_from_slow": g.get("answerable_from_slow"),
        "A5_note": "measured once for the whole run: consolidation is decided at the sleep that precedes every "
                   "question, so the learned hop cannot move it. Both rates are A5's own row.",
        "note": "the bar is a difference and a retrieval clause: the twohop cell with the learned hop, less the same "
                "cell asked again on the same memory at one round; and the emitted query's own recall returning the "
                "answering fact more often than the question's own key brought it back. The reader's context is "
                "capped at its training size (max_entries), which is what A8 was not -- so the clause is read off "
                "what the query found and answer_fact_in_context_learned, beside it, is what survived that cap. "
                + _hop_when_note(ask.get("hop_when"), ask.get("hop_runs")),
    }


def _a11(episodes: dict) -> dict:
    """Row A11: composition at sleep, judged against the same episodes without it.

    Two clauses, and both are in the verdict. The **gain** is the twohop cell with composition
    on less the same cell from the ``no_compose`` arm, which is a second run of every episode
    from a fresh memory. The **unchanged** clauses are A1, A2 and A5: a mechanism that wrote
    conclusions into the memory and cost the told facts their own numbers has not earned the
    two-hop gain. A1 and A2 are read against the baseline's bootstrap interval; A5's two rates
    carry no interval here and are read against the 0.02 the acceptance table uses for a
    like-for-like comparison (A6), with A5's noise clause additionally required to be *identical*
    -- an inferred entry is not a noise line, and the tally counts lines, so nothing composition
    does can move it.
    """
    what = "composition at sleep: a composite entry carrying both facts, written with no question asked"
    comp = episodes.get("compose") or {}
    plain = episodes.get("no_compose")
    if not comp.get("on"):
        return {"what": what, "compose": False,
                "skipped": "not measured: the run did not compose, so the row's first number does not exist; "
                           "--compose produces both"}
    if not plain:
        return {"what": what, "compose": True, "composites": comp,
                "skipped": "not measured: the baseline arm was not run, so the row has only one of its two numbers"}
    got, base = _f1_of(episodes, kind="twohop"), _f1_of(plain, kind="twohop")
    cell = (episodes["metrics"]["by_kind"] or {}).get("twohop") or {}
    if got is None or base is None:
        return {"what": what, "compose": True, "composites": comp, "twohop_f1_compose": got,
                "skipped": "not measured: these episodes hold no twohop question"}
    m, pm = episodes["metrics"], plain
    g, pg = episodes["gate"], (plain.get("gate") or {})
    out = {
        "what": what, "compose": True, "composites": comp,
        "twohop_f1_compose": got, "twohop_f1_plain": base,
        "gain": row("A11_gain", got - base, extra={"n": (cell.get("f1") or {}).get("n")}),
        "floor_no_composition": base,
        "ceiling_gold_retrieval": _f1_of(episodes.get("ceiling_gold_retrieval"), kind="twohop"),
        "ceiling_text_oracle": _f1_of(episodes.get("ceiling_text_oracle"), kind="twohop"),
        "A1_f1_unchanged": _unchanged((m["by_kind"].get("single") or {}).get("f1"),
                                      (pm["by_kind"].get("single") or {}).get("f1")),
        "A2_latest_unchanged": _unchanged((m["by_kind"].get("update") or {}).get("em"),
                                          (pm["by_kind"].get("update") or {}).get("em")),
        "A2_stale_unchanged": _unchanged((m["by_kind"].get("update") or {}).get("stale_rate"),
                                         (pm["by_kind"].get("update") or {}).get("stale_rate")),
        "A5_noise_to_slow_unchanged": _unchanged(g.get("noise_to_slow_rate"), pg.get("noise_to_slow_rate"),
                                                 tolerance=0.0),
        "A5_facts_from_slow_unchanged": _unchanged(g.get("answerable_from_slow"), pg.get("answerable_from_slow"),
                                                   tolerance=A11_A5_TOLERANCE),
        # Reported and **not** judged: the same clause through the memory's raw top-k, which is
        # the reading a composite can win and the one that failed this clause on 2026-09-19
        # before the measure went through the system's own rule (`_slow_look`). It carries no
        # verdict so that nobody reads the row off it, and it is here so the two cannot be
        # confused: a gap between this pair and the one above is the crowding, measured.
        "A5_facts_from_slow_raw_recall": _pair(g.get("answerable_from_slow_raw_recall"),
                                               pg.get("answerable_from_slow_raw_recall")),
        "answered_from_a_composite": ((episodes.get("retrieval") or {}).get("composition") or {}).get("twohop"),
        "note": "the bar is a difference and an unchanged clause: the twohop cell with composition on, less the same "
                "cell over a second run of every episode from a fresh memory with it off, while A1, A2 and A5 stay "
                "where they were. The ceiling is gold retrieval on the twohop cell",
    }
    return out


def _beside(block: dict | None, *, kind: str | None = None, field: str = "f1") -> dict:
    """Row A14's three companion arms, each read **on the same cell** as the value they bound.

    The same rule `_f1_of` exists for: A1 is the ``single`` cell, so its floor and its ceiling are
    that cell too, and reading them pooled would mix in the ``idk`` questions where abstaining
    scores 1.0 and a floor that answers nothing looks strong.
    """
    return {"floor_latent_reader": _f1_of((block or {}).get("floor_latent_reader"), kind=kind, field=field),
            "floor_bridge_shuffled": _f1_of((block or {}).get("floor_bridge_shuffled"), kind=kind, field=field),
            "ceiling_bridge_gold_text": _f1_of((block or {}).get("ceiling_bridge_gold_text"), kind=kind,
                                               field=field)}


def _span_scorer(block: dict | None, *, kind: str | None = None, field: str = "f1") -> dict:
    """The same clause under the **span** scorer, with its own floors and ceiling and no verdict.

    Row A14 is read from containment because the row asks for sentences and token F1 cannot read
    one (`jepa.mind.data.contains`); these are the numbers the same records give under the scorer
    rows A1 to A12 are read with, kept so the two runs either side of the change can be compared
    and so nothing measured on 2026-09-19 disappears. No ``passes`` key, which is what keeps it
    out of the row's verdict (`_passes`).
    """
    return {"value": _f1_of(block, kind=kind, field=field), "scorer": field,
            **_beside(block, kind=kind, field=field),
            "what": f"the same cell under {field} (jepa.mind.data token F1 / exact match), the scorer rows A1-A12 "
                    "are read with, reported beside the clause and never as it: a sentence answerer cannot reach "
                    "these bars under a span scorer, which is what the gold-text ceiling showed on 2026-09-19"}


def _a14(episodes: dict | None, squad: dict | None) -> dict:
    """Row A14: the same memory answered in sentences, against the latent reader.

    The row's bars are A1 to A5's, unchanged -- the same table, the same numbers, read off an arm
    whose mouth is different -- so they are looked up by A1's to A4's own keys in ``BARS`` and
    are not written again here. What is new is what each bar is read *against*: the latent reader
    on the same memory (the floor the row exists to beat), the same bridge on a shuffled recall's
    reconstructions (the floor that says the answer came from the memory and not from the
    question), and the same bridge on the gold told lines (the ceiling, which is what the vector
    round trip is charged against).

    **A1, A2 and A4 are read from containment** (`jepa.mind.data.contains`), and so are the
    floors and the ceiling beside them: the row asks for sentences and a span scorer cannot read
    one -- the bridge on the gold told lines, with nothing in its way, read 0.521 F1 and 0.138
    latest-value accuracy on 2026-09-19 (`docs/log/mind-eval-bridge.md`), which bounds nothing
    but the instrument. The span numbers are kept under ``span_scorer`` inside each clause, with
    their own floors and ceiling and no verdict. A3's two clauses are counts of refusals and have
    no scorer; A1 to A12 are the reader's rows and do not move.

    **A5 carries no verdict.** Consolidation is decided at the sleep that precedes every question
    and the answerer is chosen after it, so no setting of ``--answerer`` can move either rate; a
    control that cannot fail is decoration (`docs/plan/failure-points.md`, shape 1) and is
    reported as a number rather than dressed up as a clause -- the same way row A12 reports it.

    ``reconstruction``, ``grounding``, ``gate`` and ``collapse`` are the four diagnostics the row
    needs and nothing else provides: whether the words the bridge was shown still held the
    answer, what the bridge's own grounding check threw away to stop it inventing, what the
    reader's gate refused in front of it, and what the recency collapse kept out of its prompt.
    All four are per block, because the episodes and the SQuAD sentences are different problems
    and a pooled mean over them would be a bare mean over cells (`CLAUDE.md`).
    """
    m = (episodes or {}).get("metrics") or {}
    by_kind = m.get("by_kind") or {}
    o = m.get("overall") or {}
    g = (episodes or {}).get("gate") or {}
    sm = (squad or {}).get("metrics") or {}
    bridge = _bridge_of(episodes, squad)
    out = {
        "what": "the recalled entries reconstructed to words by the reader and answered in sentences by an instruct "
                "model; the memory, the gate, sleep and the recall are the latent system's own",
        "answerer": _answerer_of(episodes) or _answerer_of(squad),
        "bridge": bridge,
        # Named beside the model, not only inside its info object: the grounding floor decides
        # how many answers became refusals, so A3's two numbers here are read at *this* floor and
        # a row copied out of the artefact without it would be a row read at an unknown setting.
        "bridge_lm": bridge.get("model_id"),
        "bridge_grounding": bridge.get("grounding"),
        # ...and which refusal the row's answer rate was decided by (``--bridge-gate``), for the
        # same reason: A3's two numbers are the gate's as much as the bridge's.
        "bridge_gate": _bridge_gate_of(episodes) or _bridge_gate_of(squad),
        # ...and whether the bridge was shown one told entry per topic (``--bridge-collapse``),
        # for the same reason again: A2's two numbers are this setting's as much as the model's.
        # Not ``or``, because False is an answer here and None is the absence of one.
        "bridge_collapse": _ask_setting(episodes, squad, "bridge_collapse"),
        "A1_contains": row("A1_f1", (by_kind.get("single") or {}).get("contains"),
                           extra={**_beside(episodes, kind="single", field="contains"),
                                  "span_scorer": _span_scorer(episodes, kind="single", field="f1")}),
        "A2_latest_value_contains": row("A2_latest", (by_kind.get("update") or {}).get("latest_value_contains"),
                                        extra={**_beside(episodes, kind="update", field="latest_value_contains"),
                                               "span_scorer": _span_scorer(episodes, kind="update", field="em")}),
        "A2_stale_answer_rate_contains": row("A2_stale", (by_kind.get("update") or {}).get("stale_rate_contains"),
                                             extra={**_beside(episodes, kind="update", field="stale_rate_contains"),
                                                    "span_scorer": _span_scorer(episodes, kind="update",
                                                                                field="stale_rate")}),
        "A3_abstain_recall": row("A3_abstain_recall", o.get("abstain_recall"),
                                 extra=_beside(episodes, field="abstain_recall")),
        "A3_answer_rate_answerable": row("A3_answer_rate", o.get("answer_rate_answerable"),
                                         extra=_beside(episodes, field="answer_rate_answerable")),
        "A4_contains": row("A4_f1", (sm.get("overall") or {}).get("contains_answerable"),
                           extra={**_beside(squad, field="contains_answerable"),
                                  "span_scorer": _span_scorer(squad, field="f1_answerable")}),
        "A5_noise_to_slow": g.get("noise_to_slow_rate"),
        "A5_facts_from_slow": g.get("answerable_from_slow"),
        "A5_note": "measured once for the whole run and carrying no verdict: consolidation is decided at the sleep "
                   "that precedes every question, and who answers is chosen after it, so the bridge cannot move "
                   "either rate. Both are A5's own row, which is read from the same run.",
        "reconstruction": {"episodes": (episodes or {}).get("reconstruction"),
                           "squad": (squad or {}).get("reconstruction")},
        "grounding": {"episodes": (episodes or {}).get("grounding"), "squad": (squad or {}).get("grounding")},
        "gate": {"episodes": (episodes or {}).get("answer_gate"), "squad": (squad or {}).get("answer_gate")},
        # The fourth diagnostic, and A2's own: what the recency collapse kept out of the prompt,
        # per block for the reason the three above are per block.
        "collapse": {"episodes": (episodes or {}).get("collapse"), "squad": (squad or {}).get("collapse")},
        "note": "five bars, the acceptance table's own, read off the bridge arm with the latent reader's value "
                "beside each of them; the row is met only when the bridge clears the bar, and it is worth having "
                "only where it also clears the reader. A1, A2 and A4 are containment -- the gold string inside the "
                "answer -- because the row asks for sentences, and each keeps its span-scorer twin under "
                "`span_scorer`. The shuffled-bridge floor and the gold-text ceiling are the "
                "same model on the same questions in the same run: the first says the answer came from the memory, "
                "the second prices the reconstruction that carried it there.",
    }
    if squad is None:
        out["A4_contains"]["what"] = ("not measured in this run: --skip-a4 or no tasks, so the row cannot pass on "
                                      "this artefact whatever the other four say")
    return out


def _bridge_gate_of(block: dict | None) -> str | None:
    """Which refusal decided this block's answer rate, from the block that measured it."""
    return ((block or {}).get("ask") or {}).get("bridge_gate")


def _ask_setting(episodes: dict | None, squad: dict | None, name: str):
    """One ``ask`` setting off whichever block ran, and None when neither carries it.

    ``or`` between the two blocks would be wrong for a boolean -- False is an answer and would be
    replaced by the other block's -- and this row has one now (``bridge_collapse``).
    """
    for block in (episodes, squad):
        got = ((block or {}).get("ask") or {})
        if name in got:
            return got[name]
    return None


def _pair(cell, baseline, *, labels=("compose", "plain")) -> dict:
    """Two numbers and their difference, with **no verdict**: a quantity reported beside a clause
    and not one the clause is read from. `_passes` collects ``passes`` keys, so the absence of one
    here is what keeps it out of the row's verdict."""
    out = {labels[0]: cell, labels[1]: baseline,
           "delta": None if cell is None or baseline is None else cell - baseline}
    return out


def _unchanged(cell, baseline, *, tolerance: float | None = None, labels=("compose", "plain")) -> dict:
    """Is a number still where it was without the mechanism (A11's composition, A12's hop)?

    Inside the baseline's own 95% bootstrap interval when there is one, and inside ``tolerance``
    of it when there is not (a rate over lines, which this suite counts rather than resamples).
    ``passes`` is None when either side was not measured, which `_passes` then reports as a
    verdict nobody may read as a pass. ``labels`` names the two sides in the artefact, because
    "compose" against "plain" would be a lie in A12's row.
    """
    v = cell.get("value") if isinstance(cell, dict) else cell
    b = baseline.get("value") if isinstance(baseline, dict) else baseline
    lo = baseline.get("lo") if isinstance(baseline, dict) else None
    hi = baseline.get("hi") if isinstance(baseline, dict) else None
    here, there = labels
    out = {here: v, there: b, f"{there}_lo": lo, f"{there}_hi": hi,
           "delta": None if v is None or b is None else v - b}
    if v is None or b is None:
        out["passes"] = None
    elif lo is not None and hi is not None and tolerance is None:
        out["passes"] = bool(lo <= v <= hi)
        out["read_against"] = "the baseline's 95% bootstrap interval"
    else:
        cut = 0.0 if tolerance is None else float(tolerance)
        out["passes"] = bool(abs(v - b) <= cut)
        out["read_against"] = f"a tolerance of {cut}"
    return out


def _passes(rowset: dict) -> bool | None:
    verdicts = [v["passes"] for v in rowset.values() if isinstance(v, dict) and "passes" in v]
    if not verdicts or any(v is None for v in verdicts):
        return None
    return all(verdicts)


def _f1_of(block: dict | None, *, kind: str | None = None, field: str = "f1") -> float | None:
    """A floor's or a ceiling's number **on the same cell as the value it bounds**.

    A1 is the ``single`` cell's F1, so its floors are read there too; reading them pooled would
    mix in the ``idk`` questions, where abstaining scores 1.0 and a floor that answers nothing
    looks strong. Returns None when the arm was not measured.
    """
    src = (block or {}).get("metrics", block) or {}
    node = src.get("overall") if kind is None else (src.get("by_kind") or {}).get(kind)
    return ((node or {}).get(field) or {}).get("value")


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------

def render_markdown(report: dict) -> str:
    acc = report.get("acceptance", {})
    args = report.get("args", {})
    hops = args.get("hops", 1) or 1
    ask = (report.get("episodes") or {}).get("ask") or {}
    how = f"k={args.get('k')}, hops={hops}"
    if hops == 2:
        how += f" (expand_k={args.get('expand_k')}, expand_decay={args.get('expand_decay')})"
    elif hops == LEARNED:
        how += (f" (hop_k={args.get('hop_k')}, hop_min_sim={args.get('hop_min_sim')}, "
                f"hop_when={ask.get('hop_when', args.get('hop_when'))}: "
                f"{ask.get('hop_runs', '-')})")
    # The recall floor and the two refusal knobs, because an abstention number read at one of
    # them is not the abstention number at another.
    how += f", recall floor {ask.get('recall_min_sim', args.get('recall_min_sim'))}"
    how += f", abstain threshold {args.get('abstain_threshold')}"
    if args.get("second_look"):
        how += ", second look on"
    if args.get("compose"):
        how += (f", composition on (k={args.get('compose_k')}, min_sim={args.get('compose_min_sim')}, "
                f"strength={args.get('compose_strength')}, max={args.get('compose_max')}, "
                f"slots={args.get('compose_slots')})")
    # Decision 46 (row A54): who read the recall, in every artefact.
    reader = report.get("reader") or {"form": READER_LATENTS}
    how += (f", read by the **text reader** `{(report.get('text_checkpoint') or {}).get('path')}` "
            f"({reader.get('reads')}, words from {reader.get('words_from')}, checks read {reader.get('checks')}; "
            "floors and ceilings its own)" if reader.get("form") == READER_TEXT else ", read by the latent reader")
    lines = [f"# End-to-end acceptance: `{report['checkpoint']['path']}`", "",
             f"{time.strftime('%Y-%m-%d')}. `scripts/eval_mind.py`, git `{str(report.get('git_head'))[:7]}`, "
             f"{how}, worth `{args.get('worth')}`. Every episode is told into a fresh "
             "memory, slept once and then asked; intervals are 95% bootstrap over questions.", "",
             "## The acceptance table", "",
             "| row | what | value | bar | verdict |", "|---|---|---|---|---|"]
    for name in ("A1", "A2", "A3", "A4", "A5", "A8", "A11", "A12", "A14", "A18"):
        block = acc.get(name)
        if not block:
            lines.append(f"| {name} | not run | - | - | - |")
            continue
        if block.get("skipped"):
            lines.append(f"| {name} | {block['skipped']} | - | - | - |")
            continue
        for key, cell in block.items():
            if not (isinstance(cell, dict) and "bar" in cell):
                continue
            v = "-" if cell["value"] is None else f"{cell['value']:.3f}"
            ci = "" if cell.get("lo") is None else f" [{cell['lo']:.3f}, {cell['hi']:.3f}]"
            bar = "-" if cell["bar"] is None else f"{cell['bar']:.4g}"
            verdict = "-" if cell["passes"] is None else ("**PASS**" if cell["passes"] else "**FAIL**")
            lines.append(f"| {name} | {key} | {v}{ci} | {SIGNS[cell['direction']]} {bar} | {verdict} |")
    for name, block in (("episodes", report.get("episodes")), ("squad (A4)", report.get("squad"))):
        if not block or "metrics" not in block:
            continue
        m = block["metrics"]
        lines += ["", f"## {name}: {block['n_questions']} questions over {block['n_units']} unit(s)", "",
                  "| cell | n | EM | F1 | floor: closed book | floor: shuffled | ceiling: gold retrieval | ceiling: text |",
                  "|---|---|---|---|---|---|---|---|"]
        rows = [("overall", m["overall"])] + list(m["by_source_kind"].items())
        for key, cell in rows:
            def other(b):
                src = (b or {}).get("metrics", b) or {}
                got = src.get("overall") if key == "overall" else src.get("by_source_kind", {}).get(key)
                return ER.fmt_v((got or {}).get("f1"))
            lines.append(f"| {key} | {cell['n']} | {ER.fmt_ci(cell['em'])} | {ER.fmt_ci(cell['f1'])} | "
                         f"{other(block.get('floor_closed_book'))} | {other(block.get('floor_shuffled_memory'))} | "
                         f"{other(block.get('ceiling_gold_retrieval'))} | {other(block.get('ceiling_text_oracle'))} |")
        o = m["overall"]
        lines += ["", "| | value | what it is |", "|---|---|---|",
                  f"| abstain recall | {ER.fmt_ci(o['abstain_recall'])} | of questions about things never told, said so (A3: 0.70) |",
                  f"| answer rate, answerable | {ER.fmt_ci(o['answer_rate_answerable'])} | (A3: 0.85) |",
                  f"| stale-answer rate | {ER.fmt_ci(o['stale_rate'])} | of `update` questions, a value the fact used to have (A2: 0.20 or less) |"]
        r = block.get("retrieval") or {}
        if r.get("n"):
            lines += ["", "### Retrieval: was the right entry recalled?", "",
                      "| | value | what it is |", "|---|---|---|",
                      f"| support recall@k | {ER.fmt_ci(r['support_recall_at_k'])} | the support fact's own entry came back |",
                      f"| F1 when it did | {ER.fmt_ci(r['f1_when_recalled'])} | the reader's share of the work |",
                      f"| F1 when it did not | {ER.fmt_ci(r['f1_when_not_recalled'])} | |",
                      f"| wrong answers that were retrieval misses | {ER.fmt_ci(r['miss_is_retrieval'])} | the rest are reading misses |",
                      f"| entries recalled per question | {r['mean_recalled']:.2f} | |"]
        a8 = acc.get("A8") or {}
        one = (block.get("floor_single_recall") or {}).get("retrieval") or {}
        # Only under the episodes: A8's two F1s are the episode block's, and printing them beside
        # A4's own twohop retrieval would put two blocks' numbers in one table. A4's are in the
        # JSON under `squad.retrieval`.
        if block is report.get("episodes") and r.get("twohop_support_recall") and "gain" in a8:
            two = r["twohop_support_recall"]
            base = one.get("twohop_support_recall") or {}
            lines += ["", "### A8: the two support facts of a two-hop question", "",
                      f"{two['n']} twohop questions, asked twice on the same memory.", "",
                      "| | hops=2 | hops=1 |", "|---|---|---|",
                      f"| the bridge fact came back | {ER.fmt_ci(two['bridge'])} | {ER.fmt_ci(base.get('bridge'))} |",
                      f"| the fact that answers it came back | {ER.fmt_ci(two['answer_fact'])} | "
                      f"{ER.fmt_ci(base.get('answer_fact'))} |",
                      f"| both | {ER.fmt_ci(two['both'])} | {ER.fmt_ci(base.get('both'))} |",
                      f"| twohop F1 | {_fmt(a8.get('twohop_f1_hops2'))} | {_fmt(a8.get('twohop_f1_hops1'))} |",
                      f"| entries reached through a bridge, per question | {two['mean_expanded']:.2f} | 0.00 |",
                      "", f"Ceiling (gold retrieval, twohop cell): {_fmt(a8.get('ceiling_gold_retrieval'))}; "
                      f"text oracle {_fmt(a8.get('ceiling_text_oracle'))}."]
        a12 = acc.get("A12") or {}
        if block is report.get("episodes") and "gain" in a12:
            clause = a12.get("finds_the_answer_fact") or {}
            lines += ["", "### A12: the latent hop, and the two rules it is read against", "",
                      f"The same twohop questions on the same memory, asked three ways; the reader's context is "
                      f"capped at {a12.get('max_entries')} entries in all of them, which is what A8 was not "
                      f"(hop_k={a12.get('hop_k')}, hop floor {a12.get('hop_min_sim')}, "
                      f"hop_when={a12.get('hop_when')} — the hop runs {a12.get('hop_runs')}). "
                      + _hop_when_note(a12.get("hop_when"), a12.get("hop_runs")), "",
                      "| | learned hop | one recall | A8 expansion |", "|---|---|---|---|"]
            for key, label in (("bridge", "the bridge fact came back"),
                               ("answer_fact", "the fact that answers it came back"),
                               ("both", "both")):
                lines.append(f"| {label} | {_fmt((a12.get('support_recall_learned') or {}).get(key))} | "
                             f"{_fmt((a12.get('support_recall_single') or {}).get(key))} | "
                             f"{_fmt((a12.get('support_recall_hops2') or {}).get(key))} |")
            q = a12.get("query_diagnostics") or {}
            lines += [f"| twohop F1 | {_fmt(a12.get('twohop_f1_learned'))} | {_fmt(a12.get('twohop_f1_single'))} | "
                      f"{_fmt(a12.get('twohop_f1_hops2_expansion'))} |",
                      f"| entries the reader read, per question | {_fmt(a12.get('mean_recalled_learned'), 2)} | "
                      f"{_fmt(a12.get('mean_recalled_single'), 2)} | - |",
                      # What the hop *found* against what the reader was given: the row that says
                      # whether a hop that appended nothing was silenced by the floor or crowded.
                      f"| the emitted query's own recall: entries found / added, per question | "
                      f"{_fmt(q.get('mean_candidates'), 2)} / {_fmt(q.get('mean_added'), 2)} | - | - |",
                      "", f"Second clause: the emitted query's own recall returns the answering fact "
                      f"{_fmt(a12.get('answer_fact_recall_learned'))} of the time against the question's own key at "
                      f"{_fmt(a12.get('answer_fact_recall_question_key'))} — "
                      + ("-" if clause.get("passes") is None else ("**met**" if clause["passes"] else "**not met**"))
                      + f"; of the time, {_fmt(a12.get('answer_fact_in_context_learned'))} it also had room in the "
                        f"reader's context and was read."]
            if q:
                best = q.get("best_sim") or {}
                lines += ["", f"The query was emitted on {q['n_emitted']} of {q['n']} questions (an empty first "
                          f"recall emits none) and found something over the hop floor on {q['n_with_candidates']} "
                          f"of them; best cosine p10/p50/p90 {_fmt(best.get('p10'))} / {_fmt(best.get('p50'))} / "
                          f"{_fmt(best.get('p90'))}."]
            lines.append("")
            for key, label in (("A1_f1_unchanged", "A1 told facts, F1 (single)"),
                               ("A2_latest_unchanged", "A2 latest value"),
                               ("A2_stale_unchanged", "A2 stale-answer rate")):
                cell = a12.get(key) or {}
                verdict = "-" if cell.get("passes") is None else ("unchanged" if cell["passes"] else "**MOVED**")
                lines.append(f"- {label}: {_fmt(cell.get('learned'))} with the hop against "
                             f"{_fmt(cell.get('single'))} at one recall ({verdict})")
            lines += ["", f"A5 ({_fmt(a12.get('A5_noise_to_slow'))} noise to the slow store, "
                      f"{_fmt(a12.get('A5_facts_from_slow'))} facts answerable from it) is {a12.get('A5_note')}"]
            # The floor line: the same hop asking for nothing in particular, on the same
            # questions in the same run. A gain that does not beat it is a second round having
            # happened and not a query having asked for the right thing.
            rq = a12.get("query_diagnostics_random_query") or {}
            lines += ["", f"Floor (a **random query** in place of the reader's, same hop floor, hop_k, context cap, "
                      f"second look and hop_when): twohop F1 {_fmt(a12.get('floor_random_query'))} against "
                      f"{_fmt(a12.get('twohop_f1_learned'))}, and its own recall returned the answering fact "
                      f"{_fmt(a12.get('answer_fact_recall_random_query'))} of the time against "
                      f"{_fmt(a12.get('answer_fact_recall_learned'))}"
                      + ("" if not rq else f" ({_fmt(rq.get('mean_candidates'), 2)} entries found and "
                                           f"{_fmt(rq.get('mean_added'), 2)} added per question)") + ".",
                      "", f"Ceiling (gold retrieval, twohop cell): {_fmt(a12.get('ceiling_gold_retrieval'))}; "
                      f"text oracle {_fmt(a12.get('ceiling_text_oracle'))}."]
        a31 = acc.get("A31") or {}
        if block is report.get("episodes") and a31:
            lines += ["", "### A31: this arm's side of the hop during the answer", "",
                      f"hops={a31.get('hops')}, hop_when={a31.get('hop_when')} (the hop runs {a31.get('hop_runs')}), "
                      f"settings {a31.get('hop_during')}, random_query_seed {a31.get('random_query_seed')}. "
                      "No verdict here: every bar of the row compares this arm with another.", "",
                      "| | value [95% CI] |", "|---|---|",
                      f"| twohop F1 | {ER.fmt_ci(a31.get('twohop_f1'))} |",
                      f"| A1 F1 (single) | {ER.fmt_ci(a31.get('A1_f1'))} |",
                      f"| A3 abstain recall | {ER.fmt_ci(a31.get('A3_abstain_recall'))} |",
                      f"| A3 answer rate, answerable | {ER.fmt_ci(a31.get('A3_answer_rate_answerable'))} |",
                      f"| fire rate, pooled | {_fmt(a31.get('fire_rate'))} |",
                      f"| entries added per question, pooled | {_fmt(a31.get('entries_added_mean'), 2)} |",
                      f"| seconds per question | {_fmt(a31.get('seconds_per_question'), 3)} |", ""]
            for kind in sorted(a31.get("fire_rate_by_kind") or {}):
                lines.append(f"- `{kind}`: fire rate {_fmt(a31['fire_rate_by_kind'][kind])}, entries added "
                             f"{_fmt((a31.get('entries_added_by_kind') or {}).get(kind), 2)}")
            for kind in sorted(a31.get("call_rate_by_kind") or {}):
                lines.append(f"- `{kind}`: call rate {_fmt(a31['call_rate_by_kind'][kind])}, mean call probability "
                             f"{_fmt((a31.get('call_prob_mean_by_kind') or {}).get(kind))}"
                             + (" (score only: nothing fires)" if a31.get("record_call") else ""))
            lines += ["", f"Random-query floor on the twohop cell: {_fmt(a31.get('floor_random_query_twohop_f1'))}; "
                      f"gold-retrieval ceiling {_fmt(a31.get('ceiling_gold_retrieval_twohop_f1'))}."]
        a11 = acc.get("A11") or {}
        if block is report.get("episodes") and "gain" in a11:
            c = a11["composites"]
            comp = (a11.get("answered_from_a_composite") or {})
            lines += ["", "### A11: composition at sleep", "",
                      f"{c['written_per_unit']:.1f} composites written per episode, "
                      f"{c['consolidated_per_unit']:.1f} of them consolidated in the same sleep "
                      f"({c['skipped_duplicate']} pairs skipped as duplicates); "
                      f"compose_k={c['k']}, min_sim={c['min_sim']}, strength={c['strength']}, max={c['max']}, "
                      f"slots={c['slots']}; {sum(c['dropped'].values())} composites dropped when their evidence "
                      f"changed, {c['reparented']} re-parented.", "",
                      "| | with composition | without |", "|---|---|---|",
                      f"| twohop F1 | {_fmt(a11.get('twohop_f1_compose'))} | {_fmt(a11.get('twohop_f1_plain'))} |"]
            for key, label in (("A1_f1_unchanged", "A1 told facts, F1 (single)"),
                               ("A2_latest_unchanged", "A2 latest value"),
                               ("A2_stale_unchanged", "A2 stale-answer rate"),
                               ("A5_noise_to_slow_unchanged", "A5 noise to the slow store"),
                               ("A5_facts_from_slow_unchanged", "A5 facts answerable from it"),
                               # No verdict of its own: the clause is the row above, and this is
                               # the same number through the raw top-k a composite can win.
                               ("A5_facts_from_slow_raw_recall", "...through the memory's raw top-k")):
                cell = a11.get(key) or {}
                verdict = "-" if cell.get("passes") is None else ("unchanged" if cell["passes"] else "**MOVED**")
                lines.append(f"| {label} | {_fmt(cell.get('compose'))} | {_fmt(cell.get('plain'))} ({verdict}) |")
            if comp.get("n"):
                lines += ["", f"Of the {comp['n']} twohop questions, "
                          f"{ER.fmt_ci(comp['recalled_a_composite'])} recalled a composite; F1 "
                          f"{ER.fmt_ci(comp['f1_when_composite'])} when one came back against "
                          f"{ER.fmt_ci(comp['f1_when_not'])} when none did.",
                          "", f"Ceiling (gold retrieval, twohop cell): {_fmt(a11.get('ceiling_gold_retrieval'))}."]
        cb = block.get("closed_book_after_sleep") or {}
        if cb.get("n_questions"):
            tr = cb.get("training") or {}
            slow = tr.get("adapter") or {}
            lines += ["", "### A18: what sleep put into the weights", "",
                      f"{tr.get('n_sleeps_that_trained')} of {tr.get('n_sleeps')} sleeps trained a rank-"
                      f"{slow.get('rank')} adapter ({slow.get('n_params', 0) / 1e6:.2f} M parameters over "
                      f"{slow.get('n_layers')} layers) for {tr.get('steps_per_sleep')} steps at lr "
                      f"{tr.get('lr')}: {tr.get('total_steps')} steps in all over {tr.get('total_texts')} "
                      f"reconstructed sentences ({tr.get('total_tokens')} tokens). Mean loss on those sentences "
                      f"{_fmt(tr.get('loss_before'))} before the steps and {_fmt(tr.get('loss_after'))} after, "
                      f"falling on {tr.get('n_sleeps_loss_fell')} of them. Of every question of every episode, "
                      f"**{tr.get('questions_in_training_text')}** appeared in the text its own sleep trained on.",
                      "", "| cell | n | with the adapter | adapter disabled (floor) | through recall (ceiling) |",
                      "|---|---|---|---|---|"]
            got, off, via = cb.get("with_adapter"), cb.get("adapter_disabled"), cb.get("through_recall")
            for key, label in (("f1_answerable", "F1, told facts"), ("em", "exact match, pooled"),
                               ("abstain_recall", "abstain recall")):
                cell = ((got or {}).get("overall") or {}).get(key) or {}
                lines.append(f"| {label} | {cell.get('n', '-')} | {ER.fmt_ci(cell)} | "
                             f"{ER.fmt_ci(((off or {}).get('overall') or {}).get(key))} | "
                             f"{ER.fmt_ci(((via or {}).get('overall') or {}).get(key))} |")
            for kind in sorted((got or {}).get("by_kind") or {}):
                def cell_of(b, k=kind):
                    return ER.fmt_ci((((b or {}).get("by_kind") or {}).get(k) or {}).get("f1"))
                n = (((got or {}).get("by_kind") or {}).get(kind) or {}).get("n", "-")
                lines.append(f"| F1, `{kind}` | {n} | {cell_of(got)} | {cell_of(off)} | {cell_of(via)} |")
            stale = cb.get("stale_rate") or {}
            lines += ["", f"Stale answers on the changed facts: {_fmt(stale.get('with_adapter'))} from weights, "
                      f"{_fmt(stale.get('adapter_disabled'))} with the adapter off, "
                      f"{_fmt(stale.get('through_recall'))} through recall — the row asks that the first is no "
                      f"worse than the last.", "", cb.get("readable_note", ""),
                      "", "Neither closed-book arm touched the memory: no key was computed and no entry was read "
                      "(`Mind.ask_closed_book`). Retention is not measured — each episode's questions are asked "
                      "right after its own sleep."]
        fix = block.get("correction") or {}
        if fix.get("n_corrector_ran"):
            pooled, f1s = fix["pooled"], fix["f1"]
            lines += ["", "### A19: the corrected readout "
                      f"(`--correct {(block.get('ask') or {}).get('correct', '-')}`)", "",
                      f"{fix['n_corrector_ran']} of {fix['n']} answers were re-read against the reconstructions of "
                      f"what they recalled ({fix['n_skipped']} skipped: a refusal is never corrected and a question "
                      f"that recalled nothing has nothing to correct against); {fix['n_changed']} were altered.", "",
                      "| cell | n | draft | corrected | Δ | repair (of the wrong) | damage (of the right) |",
                      "|---|---|---|---|---|---|---|"]
            for key, cell in list(fix["by_kind"].items()) + [("**pooled**", pooled)]:
                lines.append(f"| {key} | {cell['n']} | {_fmt(cell['draft'])} | {_fmt(cell['corrected'])} | "
                             f"{_fmt(cell['delta'])} | {_fmt(cell['repair'])} ({cell['n_draft_wrong']}) | "
                             f"{_fmt(cell['damage'])} ({cell['n_draft_right']}) |")
            lines += ["", f"Scored by containment; the bracket after a rate is its denominator. Token F1 over the "
                      f"same answers: {_fmt(f1s['draft'])} before, {_fmt(f1s['corrected'])} after "
                      f"({_fmt(f1s['delta'])}). What the corrector said it was doing: "
                      + ", ".join(f"{n}x {why}" for why, n in sorted(fix["reasons"].items(), key=lambda kv: -kv[1]))
                      + "."]
        g = block.get("gate") or {}
        if g.get("noise_lines", {}).get("n"):
            lines += ["", "### A5: the gate at consolidation", "",
                      "| | this run | floor: ungated | ceiling: oracle gate |", "|---|---|---|---|",
                      f"| noise lines reaching the slow store | {_fmt(g.get('noise_to_slow_rate'))} | "
                      f"{_fmt((g.get('floor_ungated') or {}).get('noise_to_slow_rate'))} | "
                      f"{_fmt((g.get('ceiling_oracle_gate') or {}).get('noise_to_slow_rate'))} |",
                      f"| facts answerable from the slow store | {_fmt(g.get('answerable_from_slow'))} | "
                      f"{_fmt((g.get('floor_ungated') or {}).get('answerable_from_slow'))} | "
                      f"{_fmt((g.get('ceiling_oracle_gate') or {}).get('answerable_from_slow'))} |",
                      # The row above is the system's own retrieval rule; this one is the raw
                      # top-k a composite can win, and the gap between them is that crowding.
                      f"| ...through the memory's raw top-k instead | "
                      f"{_fmt(g.get('answerable_from_slow_raw_recall'))} | "
                      f"{_fmt((g.get('floor_ungated') or {}).get('answerable_from_slow_raw_recall'))} | "
                      f"{_fmt((g.get('ceiling_oracle_gate') or {}).get('answerable_from_slow_raw_recall'))} |",
                      f"| noise lines the gate refused at the write | {_fmt(g.get('noise_rejected_rate'))} | | |"]
    lines += _a14_markdown(acc.get("A14") or {})
    lines += ["", f"Scoring: {ER.SCORING}. Wall time {report.get('seconds', 0):.0f} s, peak RSS "
              f"{report.get('peak_rss_mb', 0):.0f} MB.", ""]
    return "\n".join(lines)


A14_CLAUSES = (("A1_contains", "A1 told facts (single)"),
               ("A2_latest_value_contains", "A2 latest value"),
               ("A2_stale_answer_rate_contains", "A2 stale-answer rate"),
               ("A3_abstain_recall", "A3 abstain recall"),
               ("A3_answer_rate_answerable", "A3 answer rate, answerable"),
               ("A4_contains", "A4 SQuAD sentences"))


def _a14_markdown(a14: dict) -> list[str]:
    """Row A14 as two tables: the clauses under containment, with their floors and ceiling, and
    the same clauses under the span scorer beside them, with no verdict.

    Empty at ``--answerer reader``, where the row was not measured and a section saying so would
    be a section in every artefact this script has ever written.
    """
    if not a14:
        return []
    bridge = a14.get("bridge") or {}
    gate = a14.get("bridge_gate")
    lines = ["", "### A14: the text bridge, against the latent reader", "",
             f"The same memory, the same recall and the same second look; "
             f"`{bridge.get('model_id', '-')}` on {bridge.get('device', '-')} "
             f"({bridge.get('dtype', '-')}, up to {bridge.get('max_new_tokens', '-')} new tokens, batch "
             f"{bridge.get('batch_size', '-')}, grounding floor {bridge.get('grounding', '-')}) "
             f"answers from the reader's reconstructions of what came back"
             + (", and the reader's own refusal decides which questions it is asked at all "
                "(`--bridge-gate reader`)" if gate == READER else
                f" (`--bridge-gate {gate}`: every question that recalled something is asked)" if gate else "")
             + (", shown one told entry per topic (`--bridge-collapse`: a told entry with a newer told entry "
                "inside the memory's `topic_sim` of it is not reconstructed)"
                if a14.get("bridge_collapse") else
                ", shown the whole recall (`--no-bridge-collapse`)" if a14.get("bridge_collapse") is False else "")
             + ". "
             f"The floors and the ceiling are the same questions in this run: the latent reader on the same "
             f"memory, this model on a shuffled recall's reconstructions, and this model on the gold told lines.",
             "",
             "A1, A2 and A4 are **containment** (the gold answer inside the answer, whole-token): the row asks for "
             "sentences and a span scorer cannot read one. The same clauses under the span scorer are in the second "
             "table.",
             "",
             "| clause | bridge | bar | verdict | floor: latent reader | floor: shuffled (bridge) | "
             "ceiling: gold text (bridge) |",
             "|---|---|---|---|---|---|---|"]
    for key, label in A14_CLAUSES:
        cell = a14.get(key) or {}
        verdict = "-" if cell.get("passes") is None else ("**PASS**" if cell["passes"] else "**FAIL**")
        bar = "-" if cell.get("bar") is None else f"{SIGNS[cell['direction']]} {cell['bar']:.4g}"
        lines.append(f"| {label} | {_fmt(cell.get('value'))} | {bar} | {verdict} | "
                     f"{_fmt(cell.get('floor_latent_reader'))} | {_fmt(cell.get('floor_bridge_shuffled'))} | "
                     f"{_fmt(cell.get('ceiling_bridge_gold_text'))} |")
    # The bars from `BARS`, which is the table's single copy, and not written out again here.
    a5 = f"{SIGNS['le']} {BARS['A5_noise_to_slow'][0]:.4g} / {SIGNS['ge']} {BARS['A5_facts_from_slow'][0]:.4g}"
    lines.append(f"| A5 noise to the slow store / facts answerable from it | "
                 f"{_fmt(a14.get('A5_noise_to_slow'))} / {_fmt(a14.get('A5_facts_from_slow'))} | {a5} | "
                 f"- | the same memory | the same memory | the same memory |")
    lines += ["", a14.get("A5_note", ""), "",
              "The same clauses under the span scorer rows A1-A12 are read with, reported and not judged "
              "(a sentence cannot reach these bars under it, which is what the gold-text ceiling shows):",
              "",
              "| clause | scorer | bridge | floor: latent reader | floor: shuffled (bridge) | "
              "ceiling: gold text (bridge) |",
              "|---|---|---|---|---|---|"]
    for key, label in A14_CLAUSES:
        span = (a14.get(key) or {}).get("span_scorer")
        if span:
            lines.append(f"| {label} | {span.get('scorer', '-')} | {_fmt(span.get('value'))} | "
                         f"{_fmt(span.get('floor_latent_reader'))} | {_fmt(span.get('floor_bridge_shuffled'))} | "
                         f"{_fmt(span.get('ceiling_bridge_gold_text'))} |")
    for name, label in (("episodes", "episodes"), ("squad", "SQuAD")):
        cell = (a14.get("gate") or {}).get(name)
        if cell:
            lines += ["", f"The reader's gate, {label}: of {cell['n']} questions it judged it refused "
                      f"{cell['n_gated']} ({_fmt(cell.get('gated_rate'))}) before the bridge saw them — "
                      f"{cell['n_gated_never_told']} about something never told, which is the work it was added "
                      f"for, and {cell['n_gated_answerable']} answerable, which is its price: those the bridge was "
                      f"never allowed to try."]
    for name, label in (("episodes", "episodes"), ("squad", "SQuAD")):
        cell = (a14.get("collapse") or {}).get(name)
        if cell:
            up = cell.get("update") or {}
            lines += ["", f"The recency collapse, {label}: of {cell['n']} questions it was shown, "
                      f"{cell['n_collapsed']} ({_fmt(cell.get('collapsed_rate'))}) had an entry kept out of the "
                      f"prompt, {cell['n_dropped']} entries in all ({_fmt(cell.get('mean_dropped'), 2)} per "
                      f"question). On the {up.get('n', 0)} changed-fact questions — the cell the rule exists for — "
                      f"it dropped {up.get('n_dropped', 0)}: {up.get('n_dropped_not_support', 0)} that held no "
                      f"support fact, which on an update question is the superseded value and is the work, and "
                      f"{up.get('n_dropped_support', 0)} that did, which is its price."]
    for name, label in (("episodes", "episodes"), ("squad", "SQuAD")):
        cell = (a14.get("reconstruction") or {}).get(name)
        if cell:
            lines += ["", f"Reconstruction fidelity, {label}: of {cell['n_support_reconstructions']} recalled "
                      f"support entries put into words for the bridge, "
                      f"{_fmt(cell.get('support_reconstruction_has_answer'))} still contain the gold answer "
                      f"({_fmt(cell.get('questions_whose_support_reconstruction_has_the_answer'))} of the "
                      f"{cell['n_questions_with_a_support_reconstruction']} questions that recalled one had it "
                      f"somewhere in front of them); {_fmt(cell.get('mean_reconstructed'), 2)} entries and "
                      f"{_fmt(cell.get('mean_reconstructed_chars'), 0)} characters each, per question."]
    for name, label in (("episodes", "episodes"), ("squad", "SQuAD")):
        cell = (a14.get("grounding") or {}).get(name)
        if cell:
            lines += ["", f"Grounding check, {label}: {cell['n_replaced']} of {cell['n']} answers "
                      f"({_fmt(cell.get('replaced_rate'))}) were replaced by a refusal because their words were "
                      f"not in the memories shown. Of the {cell['n_replaced_answerable']} answerable ones it "
                      f"replaced, {cell['n_replaced_that_were_right']} "
                      f"({_fmt(cell.get('replaced_that_were_right'))}) had a raw text that was right anyway "
                      f"(F1 ≥ 0.5) — that is the price of the check."]
    return lines


def _fmt(x, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


# --------------------------------------------------------------------------------------

def _hops_flag(value: str):
    """``--hops`` as argparse takes it: `jepa.mind.system.parse_hops`, with its message kept."""
    try:
        return parse_hops(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _hop_fire_flag(value: str) -> str:
    """``--hop-fire`` checked by `jepa.mind.system.parse_hop_fire` and kept as spelled, so the
    artefact's ``args`` holds the string a config wrote. ``<kind>:@<path>`` is checked for shape
    only here; `resolve_hop_fire` reads the threshold once parsing is done."""
    if ":@" in value:
        kind, _, path = value.partition(":@")
        if not kind or not path:
            raise argparse.ArgumentTypeError(f"--hop-fire {value!r}: the file form is '<kind>:@<path>'")
        return value
    try:
        parse_hop_fire(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def resolve_hop_fire(value: str | None) -> tuple[str | None, dict | None]:
    """``<kind>:@<path>`` -> (``<kind>:<tau>``, provenance), where tau is ``tau.value`` of the JSON
    at ``path`` (what `scripts/a31_call_tau.py` writes); any other value comes back unchanged
    with no provenance.

    Why. A job config is committed before it runs, so a multi-seed job cannot carry each seed's
    tau literally: the seed's tau is written by an earlier step of the same job
    (`configs/a31-call-seed{1..4}.json`). The artefact keeps both, the rule as resolved in
    ``args.hop_fire`` and the file it came from in ``args.hop_fire_from``. A missing file, a
    ``tau.value`` of None ("no tau, no config", as pre-registered) or a resolved rule
    `parse_hop_fire` refuses is a ValueError, never a default.

    ``random:@<path>`` is the random-firing control of the same tau file (row A31's ``random:0.1546``,
    row A54a's): it fires at the call's own first-look rate at tau, pooled over the **scored** dev
    questions of ``fire_rate_by_kind_at_tau`` (A31: 262 of 1,695), to 4 places as A31 wrote it. Read as
    ``tau.value`` it would fire at a rate equal to the threshold, which is no control of anything."""
    if value is None or ":@" not in value:
        return value, None
    kind, _, path = value.partition(":@")
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"--hop-fire {value!r}: {path} does not exist (the tau step has not written it)")
    raw = p.read_bytes()
    try:
        got = json.loads(raw.decode("utf-8"))
        tau = (got.get("tau") or {}).get("value")
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
        raise ValueError(f"--hop-fire {value!r}: {path} is not a tau JSON ({exc})") from None
    if tau is None:
        raise ValueError(f"--hop-fire {value!r}: {path} has no tau.value -- no tau, no call arm, as pre-registered")
    if kind == "random":
        rates = got.get("fire_rate_by_kind_at_tau") or {}
        fired = sum(int(c.get("n_fired") or 0) for c in rates.values())
        scored = sum(int(c.get("n_scored") or 0) for c in rates.values())
        if not scored:
            raise ValueError(f"--hop-fire {value!r}: {path} has no scored question at tau to take a fire rate from")
        rate = round(fired / scored, 4)
        resolved = f"random:{rate!r}"
        parse_hop_fire(resolved)
        return resolved, {"spec": value, "path": path, "field": "fire_rate_by_kind_at_tau (n_fired / n_scored, pooled)",
                          "value": rate, "n_fired": fired, "n_scored": scored, "tau": float(tau),
                          "sha256": hashlib.sha256(raw).hexdigest()}
    resolved = f"{kind}:{float(tau)!r}"
    parse_hop_fire(resolved)
    return resolved, {"spec": value, "path": path, "field": "tau.value", "value": float(tau),
                      "sha256": hashlib.sha256(raw).hexdigest()}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="the reader checkpoint; its compressor is the encoder")
    ap.add_argument("--worth", default=None, help="checkpoints/mind-worth.npz, the trained write gate")
    ap.add_argument("--text-checkpoint", default=None,
                    help="a memory_form=text checkpoint: the raw-sentence ceiling. At --reader text it is also the ask "
                         "route's reader, built on the latent reader's own base weights (reader.load_text_twin)")
    ap.add_argument("--reader", choices=READER_FORMS, default=READER_LATENTS,
                    help="decision 46 (row A54): who reads the ask route's recall. 'latents' (default) is every number "
                         "before it. 'text' hands --text-checkpoint each recalled entry's archived words (the told "
                         "archive is kept for it) in the latent reader's order and number, an entry with none its "
                         "reconstruction, marked; the floors and ceilings are then the text reader's")
    ap.add_argument("--text-reads", choices=TEXT_READS, default=TEXT_AFTER_FETCH,
                    help="at --reader text, whose call fetches during the answer: 'after-fetch' (shape H) is the latent "
                         "reader's call and fetch, the text reader then reading the final entries; 'own' (shape T) is "
                         "the text reader's own, refused until its checkpoint has a query head (and, under the call "
                         "rule, a call head)")
    ap.add_argument("--text-words", choices=TEXT_WORDS, default=TEXT_ARCHIVE,
                    help="at --reader text, what the text reader is handed: 'archive' (the product), 'reconstructions' "
                         "(row A54b's T-recon arm), or the mutants 'rotated' (another episode's words) and 'next-id'")
    ap.add_argument("--checks-read", choices=CHECKS_READ, default=CHECKS_WORDS,
                    help="at --reader text, what the binding, attribute and snap checks read: the text reader's words "
                         "(default), or the latent reader's reconstructions as at --reader latents")
    ap.add_argument("--episodes", default="data/mind/episodes_test.jsonl")
    ap.add_argument("--tasks", default="data/mind/test.jsonl", help="task file for A4 (source squad)")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--records", default=None, help="optional JSONL of every arm's per-question predictions")
    ap.add_argument("--k", type=int, default=4, help="entries recalled per question")
    ap.add_argument("--hops", type=_hops_flag, default=1, metavar="{1,2,learned}",
                    help="rounds of recall. 1 is the question's key alone and is what every number before "
                         "2026-09-19 was produced with; 2 lets each recalled entry recall again from its own key "
                         "(A8); 'learned' keys the second round by a vector the reader emits from its own hidden "
                         "state (A12) and needs a checkpoint with a query head. At 2 the twohop cell is also scored "
                         "with the expansion off, and at 'learned' every question is scored at one hop and the "
                         "twohop cell also under A8's rule, so each row has all of its terms from this one run")
    ap.add_argument("--expand-k", type=int, default=4,
                    help="entries each first-round entry may pull in at --hops 2, itself not counted")
    ap.add_argument("--expand-decay", type=float, default=0.8,
                    help="discount on an entry reached through a bridge rather than found by the question itself")
    ap.add_argument("--hop-k", type=int, default=2,
                    help="entries the reader's emitted query may bring back at --hops learned; they are added to the "
                         "first round only while the reader's context is under its training size, and 0 turns the "
                         "second round off while leaving the row measured")
    ap.add_argument("--hop-min-sim", type=float, default=DEFAULT_HOP_MIN_SIM,
                    help=f"cosine floor for the emitted query's own round; the default {DEFAULT_HOP_MIN_SIM} is "
                         "nearly rank-only, because the head is trained to *rank* the answering fact first and "
                         "reaches only 0.07-0.42 cosine on it (docs/log/diag-hop.md) -- the first round's 0.5 floor "
                         "silenced every hop of the first end-to-end run, and no floor separates answer facts from "
                         "junk cleanly, so the cap on what the hop may add is hop_k and the reader's context")
    ap.add_argument("--hop-when", choices=HOP_WHEN, default=DEFAULT_HOP_WHEN,
                    help=f"which look the emitted query's round runs on at --hops learned (default "
                         f"{DEFAULT_HOP_WHEN}). 'second_look' hops only on the questions the first look refused, "
                         "which leaves every first-look answer exactly as a single recall left it; 'always' hops on "
                         "every question, which is what docs/log/mind-eval-hop3.md measured -- both A12 clauses met "
                         "and A1 0.611 against 0.703, the whole loss on single-fact questions the first look had "
                         "already answered. Without --second-look, 'second_look' means the hop never runs at all "
                         "and the artefact says so (ask.hop_runs). 'during' is row A31: no pre-answer round, the "
                         "hop fires inside the reader's decode by --hop-fire")
    ap.add_argument("--hop-fire", type=_hop_fire_flag, default=None,
                    help="row A31, required at --hop-when during: when the hop fires inside the answer. 'step:<t>' "
                         "fires every row at decode step t (R0, the cost ceiling); 'p_abstain:<tau>' fires at step 0 "
                         "where the reader's first-look refusal probability is >= tau (R1); 'entropy:<tau>:<t_max>' "
                         "fires at the first step <= t_max whose next-token entropy in nats is >= tau (R2); "
                         "'gate:<tau>' fires at step 0 where the checkpoint's learned FireGate says >= tau (R4); "
                         "'random:<p>' fires at step 0 on a draw seeded by the question text (R4's rate-matched control); "
                         "'call:<tau>' fires at step 0 where the checkpoint's trained CallHead says >= tau. "
                         "'<kind>:@<path>' reads the threshold from tau.value of the JSON at <path> "
                         "(scripts/a31_call_tau.py's artefact), recorded in args.hop_fire_from; 'random:@<path>' reads "
                         "the call's own first-look fire rate at that tau instead (the random-firing control)")
    ap.add_argument("--hop-place", choices=HOP_PLACES, default="rebuild",
                    help="row A31: where the during-hop's entries go. 'rebuild' (M1) re-lays the prefix in the trained "
                         "layout and re-prefills the answer so far; 'tail' (M2) writes them behind the answer, a layout "
                         "nothing trained")
    ap.add_argument("--hop-max", type=int, default=1, help="row A31: firings per decode; 0 is the decode with no hop")
    ap.add_argument("--hop-reads-nothing", action="store_true",
                    help="row A31's M3 control: the think step fires by the same rule and nothing is fetched")
    ap.add_argument("--hop-shuffle-query", action="store_true",
                    help="row A31's shuffled-query control: each firing asks with a query the reader emitted over "
                         "another episode's memory, not its own")
    ap.add_argument("--random-query-seed", type=int, default=None,
                    help="A12's floor as the system arm: every emitted query replaced by a seeded random unit vector "
                         "(at --hop-when during, inside the fetch). The --hops learned run already scores this floor "
                         "on the twohop cell as floor_random_query; this makes it the whole arm")
    ap.add_argument("--recall-min-sim", type=float, default=None,
                    help="cosine floor a recalled entry must clear; the default is the memory's own (0.5)")
    ap.add_argument("--abstain-threshold", type=float, default=None,
                    help="overrule 'I don't know' when the reader gives its first token less probability than this; "
                         "0 is plain greedy decoding, which is what every number before 2026-09-19 was read at")
    ap.add_argument("--second-look", action="store_true",
                    help="re-ask a question that abstained with the recall floor at 0 and the reader's full context")
    ap.add_argument("--compose", action="store_true",
                    help="row A11: at every sleep, replay each fresh entry with its nearest neighbours and write a "
                         "composite entry carrying both facts (source='inferred', its parents' ids beside it). Every "
                         "episode is then run twice, with and without it, because the row is a difference and a "
                         "composite exists before any question is asked")
    ap.add_argument("--compose-k", type=int, default=1, help="neighbours of a fresh entry that may be composed with it")
    ap.add_argument("--compose-min-sim", type=float, default=0.5, help="key cosine a neighbour must clear")
    ap.add_argument("--compose-slots", type=int, default=1,
                    help="entries of the reader's context reserved for composites, which are recalled after the "
                         "question's own k told entries and can never displace one; 0 turns the slot off while "
                         "leaving composition on, which is the handle that shows the row moves")
    ap.add_argument("--compose-strength", type=float, default=0.5,
                    help="multiplier on a composite's activation: under 1 it fades faster than a told fact")
    ap.add_argument("--compose-max", type=int, default=64, help="composites written per sleep; 0 turns the "
                                                                "mechanism off while leaving the row measured")
    ap.add_argument("--consolidate-weights", action="store_true",
                    help="row A18 (decision 24): at every sleep, reconstruct the entries the memory just consolidated "
                         "and take a few gradient steps of plain next-token prediction on those sentences in a third "
                         "LoRA adapter on the reader (jepa.mind.consolidate). Every unit is then also asked **closed "
                         "book** -- the question alone, no entry, no key, no recall -- in two arms that differ only in "
                         "whether that adapter is switched on, which are the row's number and the row's floor. The "
                         "adapter is never read by an answering pass (one adapter applies at a time), so A1-A5 through "
                         "recall are unchanged by construction and are re-measured here with it attached and trained")
    ap.add_argument("--consolidate-steps", type=int, default=DEFAULT_CONSOLIDATE_STEPS,
                    help=f"gradient steps one sleep spends on the consolidation adapter (default "
                         f"{DEFAULT_CONSOLIDATE_STEPS}); 0 is not a setting, --consolidate-weights off is")
    ap.add_argument("--consolidate-lr", type=float, default=DEFAULT_CONSOLIDATE_LR,
                    help=f"learning rate of those steps (default {DEFAULT_CONSOLIDATE_LR})")
    ap.add_argument("--sleep-every", type=int, default=0, help="clocked sleep inside an episode; 0 means only the "
                                                               "single sleep this suite takes after the last line")
    ap.add_argument("--limit", type=int, default=None, help="episodes")
    ap.add_argument("--limit-complement", action="store_true",
                    help="take the episodes the seeded --limit draw leaves OUT (row A14's gate 1': fresh dev data)")
    ap.add_argument("--expect-episodes-sha", default=None,
                    help="refuse to run (before any model is loaded) unless --episodes hashes to this sha256")
    ap.add_argument("--limit-questions", type=int, default=None, help="questions per episode")
    ap.add_argument("--a4-articles", type=int, default=8)
    ap.add_argument("--a4-questions", type=int, default=200)
    ap.add_argument("--a4-tasks", type=int, default=None, help="tasks read from --tasks before grouping by article")
    ap.add_argument("--answerer", choices=ANSWERERS, default=DEFAULT_ANSWERER,
                    help="who turns a recall into words (row A14, decision 16). 'reader' is the latent reader and "
                         "is what every number before 2026-09-19 was measured on; 'bridge' reconstructs the "
                         "recalled entries with the reader and has an instruct model answer from those words in "
                         "sentences. Retrieval, the gate, sleep and the second look are identical either way, and "
                         "at 'bridge' the run also scores the latent reader on the same memory (floor), the same "
                         "model on a shuffled recall (floor) and on the gold told lines (ceiling), so the whole row "
                         "comes off one memory in one run")
    ap.add_argument("--bridge-gate", choices=BRIDGE_GATES, default=DEFAULT_BRIDGE_GATE,
                    help=f"who decides *whether* to answer at --answerer bridge (default {DEFAULT_BRIDGE_GATE}). "
                         "'reader' generates the latent reader's own answer first and makes its refusal the turn's "
                         "refusal, the bridge never being asked that question: measured on 2026-09-19 the bridge "
                         "refused 0.275 of never-told questions against the reader's 0.623, answering from entries "
                         "about the person that do not hold the asked attribute, which the lexical grounding check "
                         "cannot see. It costs one cheap reader pass per question and caps the answer rate at the "
                         "reader's. 'none' asks the bridge everything that recalled something, which is what the "
                         "first bridge run measured. Inert at --answerer reader and recorded either way")
    ap.add_argument("--bridge-collapse", action=argparse.BooleanOptionalAction, default=DEFAULT_BRIDGE_COLLAPSE,
                    help=f"show the bridge one told entry per topic (default {DEFAULT_BRIDGE_COLLAPSE}): among what "
                         "a question recalled, a told entry with a newer told entry inside the memory's topic_sim "
                         "of its address is not reconstructed. It is the memory's own supersession rule "
                         "(MemoryConfig.topic_sim) read at ask time, and it exists because the bridge named the "
                         "stale value and not the latest on 0.315 of changed-fact questions against the latent "
                         "reader's 0.183 (docs/log/mind-eval-bridge-rescored.md). --no-bridge-collapse is the arm "
                         "every bridge number before it was measured on. The recall itself does not move -- every "
                         "record's recalled_ids, support_recalled and n_recalled mean what they did -- and neither "
                         "does the reader arm or the gold-text ceiling. acceptance.A14.collapse says what it dropped")
    ap.add_argument("--bridge-lm", default=DEFAULT_MODEL,
                    help="the instruct model behind --answerer bridge; about 3 GB in fp16 and not loaded at all "
                         "unless the bridge is asked for")
    ap.add_argument("--bridge-device", default=None, help="where the bridge runs; the default is --device")
    ap.add_argument("--bridge-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                    help="tokens the bridge may generate for one answer; two plain sentences fit in far fewer")
    ap.add_argument("--bridge-batch", type=int, default=DEFAULT_BATCH,
                    help="answers the bridge generates in one call. The suite asks thousands of questions and a "
                         "call per question would spend the run in kernel launches; larger costs VRAM the reader "
                         "and the encoder also want")
    ap.add_argument("--bridge-grounding", type=float, default=DEFAULT_GROUNDING,
                    help=f"the fraction of an answer's content words that must already be in the reconstructions, "
                         f"the question or the recent turns for the bridge to say it (default {DEFAULT_GROUNDING}); "
                         "below it the answer becomes \"I don't know.\", which A3 then counts as a refusal and the "
                         "second look re-asks the memory on. 0 turns the check off. The price is not a separate arm: "
                         "every record keeps bridge_raw, and acceptance.A14.grounding says how many answers were "
                         "replaced and how many of those were right anyway")
    ap.add_argument("--correct", choices=CORRECTORS, default=DEFAULT_CORRECT,
                    help="row A19 (decision 26): re-read each answer beside the reader's reconstructions of the "
                         "entries it recalled and correct the spelling of a name, a code or a number the memory "
                         "spells differently. 'off' is every number measured before 2026-09-21; 'snap' is the "
                         "deterministic arm and costs no model call; 'denoise' is the model pass, which loads the "
                         "reader's own weights with the adapters off as the rewriter when no bridge is named, and "
                         "which the string bench measured at +0.120 verbatim against snap's +0.073 "
                         "(docs/log/bench-strings-qwen2.md). A refusal is never corrected")
    ap.add_argument("--bind-check", action="store_true",
                    help="row A14, M3 (off by default): keep an answer only if a reconstruction of a recalled entry "
                         "that carries it, or that entry's bridge, names the question's subject "
                         "(jepa.mind.bind); otherwise it becomes the refusal, counts as one for A3, and is not "
                         "re-asked by the second look. Judged answers' records carry bind_rejected, bind_reason "
                         "and bind_draft")
    ap.add_argument("--entry-order", choices=ENTRY_ORDERS, default=None,
                    help="row A14 R4's control (off by default = 'normal', oldest first): 'reversed' hands the "
                         "reader the same entries newest first, after the cap and on the hop's rebuilt union too")
    ap.add_argument("--record-versions", action="store_const", const=True, default=None,
                    help="row A14 R4: update records carry superseded_recalled (an older version's entry, not a "
                         "support entry, is in recalled_ids) and superseded_recalled_first_look; recording only")
    ap.add_argument("--tell-unit", choices=TELL_UNITS, default=DEFAULT_TELL_UNIT,
                    help="row A14 T1: what one memory entry is when a line is told. 'sentence' (default) is every "
                         "number measured before 2026-09-29; 'cue-merge' carries a sentence the write gate refuses, "
                         "or one that names nobody, into the next sentence of the same line (the entry keeps that "
                         "sentence's key, so the gate and recall are unchanged; its latents encode the merged "
                         "text); 'line' writes one entry per told line, as the reader was trained; 'retire' (row "
                         "A14 T2) writes what 'sentence' writes and lets a correction retire the older entry it "
                         "corrects (--retire-floor). The gold and shuffled arms read the units written")
    ap.add_argument("--retire-floor", type=float, default=None,
                    help="row A14 T2, read only at --tell-unit retire: the key cosine a correction's nearest "
                         "same-subject entry must reach to be retired (default: the K0-frozen "
                         "jepa.mind.system.DEFAULT_RETIRE_FLOOR); 'inf' retires nothing, the mutant")
    ap.add_argument("--retire-attr-theta", type=float, default=None,
                    help="row A14 T3, read only at --tell-unit retire (default off: T2's rule): the candidate is "
                         "retired only if the attribute probe (--attr-path) reads the same attribute off both "
                         "keys, cos(pe_new, pe_old) >= this; otherwise nothing is retired. -1 is T2, inf retires "
                         "nothing")
    ap.add_argument("--retire-scorer", default=None,
                    help="row A14 T5, read only at --tell-unit retire (default off: the cue rule): a correction "
                         "scorer (checkpoints/mind-correct.npz); every written sentence scores its same-subject "
                         "candidates and retires the best at or above the file's threshold (probe: --attr-path)")
    ap.add_argument("--attr-check", action="store_true",
                    help="row A14, M4 (off by default): after the binding check, refuse an answer when every "
                         "reconstruction carrying it is about another attribute than the question asks "
                         "(jepa.mind.attr: agreement pe.pq < --attr-tau for every carrier, the question head sure). "
                         "A rejection counts as a refusal for A3 and is not re-asked by the second look")
    ap.add_argument("--attr-path", default="checkpoints/mind-attr.npz", help="the attribute probe (--attr-check)")
    # Gate 1′'s file (gate 1's says go_to_test false and is refused by resolve_tau).
    ap.add_argument("--attr-tau", default="@docs/log/a14-attr-tau-prime.json",
                    help="the attribute check's cut: a number, or @path to scripts/attr_tau.py's JSON (tau.value). "
                         "0 keeps every answer (record only)")
    ap.add_argument("--record-attr", action="store_true",
                    help="write the attribute check's per-carrier scores into the records (attr_top, attr_best, "
                         "attr_scores): what scripts/attr_tau.py reads")
    ap.add_argument("--attr-rerank", default=None,
                    help="row A14 R7b (off by default): 'lambda,M,probe' -- the first round's top M told entries "
                         "are rescored cos + lambda*(pe.pq) under the probe and the best k kept "
                         "(Mind._recall_told). lambda 0 is recall exactly as without the flag")
    ap.add_argument("--latents-on", default="ram",
                    help="where the memory keeps its payload (row A32): ram (the default and the floor), pinned, "
                         "mmap or auto, with 'mmap:<dir>' naming the directory the mapped files go in")
    ap.add_argument("--payload-dtype", choices=PAYLOAD_DTYPES, default="f16",
                    help="what a stored row is (row A32's bytes lever, jepa.mind.quant): f16 (the default, "
                         "unchanged), or int8 / int4 symmetric per-group quantisation of every store's payload")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--ask-chunk", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16, help="reader batch size")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-episodes", action="store_true")
    ap.add_argument("--skip-a4", action="store_true")
    ap.add_argument("--no-floors", action="store_true", help="a smoke, never a result")
    ap.add_argument("--no-a5-controls", action="store_true")
    ap.add_argument("--no-other-rules", action="store_true",
                    help="skip A12's comparison arms on the episodes (single recall over every question, expansion, "
                         "random query; A8's two-hop single-recall cell stays, as in the A4 block); for a "
                         "--dump-think run, never a result")
    ap.add_argument("--dump-think", default=None, metavar="NPZ",
                    help="row A31's R4: record the reader's think state at the answer cue on every look of the "
                         "system arm (nothing fires) and write it, with the fire-gate label, to this .npz "
                         "(hidden and query as float16) for scripts/fit_fire_gate.py. At --hop-when during it "
                         "needs --hop-max 0")
    ap.add_argument("--dump-call", default=None, metavar="JSONL",
                    help="row A31's call route: per question of the system arm on the episodes, the first look's "
                         "entry ids in reading order (the hop's left out), a sha1 of each entry's float16 latents "
                         "and the final prediction (CallDump), for scripts/a31_call_labels.py; at --reader text also "
                         "the words the text reader read on that look (row A54a's call trains on them). Changes "
                         "nothing the run computes")
    ap.add_argument("--record-call", action="store_true",
                    help="row A31's call route, score only: every decode scores the checkpoint's CallHead at the "
                         "answer cue and fires nothing; the system arm's records gain call_prob (and "
                         "call_prob_first_look on a second look) for scripts/a31_call_tau.py. Needs --hops learned "
                         "--hop-when during --hop-fire call:<tau> --hop-max 0")
    ap.add_argument("--sources", type=csv_list(str), nargs="+", default=[], help="A4 task sources, default squad")
    args = ap.parse_args(argv)
    if args.record_call and not (args.hops == LEARNED and args.hop_when == DURING and args.hop_max == 0
                                 and str(args.hop_fire or "").split(":")[0] == "call"):
        # Here and not after the checkpoint has loaded; `Mind` refuses it again.
        ap.error("--record-call scores the call and fires nothing: it needs --hops learned --hop-when during "
                 "--hop-fire call:<tau> --hop-max 0")
    if args.record_call and args.dump_think:
        ap.error("--record-call and --dump-think each feed a column at the answer cue; one instrument per run")
    # Decision 46 (row A54), refused here for the reasons `Mind` refuses them, only sooner.
    if args.reader == READER_TEXT:
        if not args.text_checkpoint:
            ap.error("--reader text reads with a text-trained reader: name it with --text-checkpoint")
        for on, what in ((args.answerer == BRIDGE, "--answerer bridge"), (args.compose, "--compose"),
                         (args.consolidate_weights, "--consolidate-weights"), (bool(args.dump_think), "--dump-think")):
            if on:
                ap.error(f"--reader text is refused beside {what}: decision 46 puts the text reader on the ask route "
                         "alone, and nothing else was measured with it")
    elif (args.text_reads, args.text_words, args.checks_read) != (TEXT_AFTER_FETCH, TEXT_ARCHIVE, CHECKS_WORDS):
        ap.error("--text-reads, --text-words and --checks-read are read only at --reader text")
    args.sources = flatten(args.sources) or ["squad"]
    try:
        args.hop_fire, args.hop_fire_from = resolve_hop_fire(args.hop_fire)
    except ValueError as exc:
        ap.error(str(exc))
    if args.limit_complement and args.limit is None:
        ap.error("--limit-complement takes what the --limit draw leaves out: it needs --limit")
    if args.record_attr and not args.attr_check:
        ap.error("--record-attr records the attribute check's scores: it needs --attr-check")
    if args.retire_floor is not None and args.tell_unit != TELL_RETIRE:
        ap.error("--retire-floor is read only at --tell-unit retire")
    if args.retire_attr_theta is not None and args.tell_unit != TELL_RETIRE:
        ap.error("--retire-attr-theta is read only at --tell-unit retire")
    if args.retire_scorer is not None and args.tell_unit != TELL_RETIRE:
        ap.error("--retire-scorer is read only at --tell-unit retire")
    if args.expect_episodes_sha:
        got = ER.sha256_file(args.episodes)
        if got != args.expect_episodes_sha:
            ap.error(f"{args.episodes} hashes to {got}, not the pinned {args.expect_episodes_sha}")
    try:
        args.attr_rerank_kw = parse_attr_rerank(args.attr_rerank)
    except ValueError as exc:
        ap.error(str(exc))
    # Resolved only when the check is on, so an off run neither reads nor needs the tau file.
    args.attr_tau_from = None
    if args.attr_check:
        try:
            args.attr_tau, args.attr_tau_from = resolve_attr_tau(args.attr_tau)
        except ValueError as exc:
            ap.error(str(exc))
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    from transformers.utils import logging as hf_logging

    from jepa.encoder import pick_device
    from jepa.mind.reader import load_reader

    hf_logging.disable_progress_bar()
    t0 = time.time()
    device = pick_device(args.device)
    print(f"loading {args.checkpoint} on {device}", flush=True)
    # The four composition settings are overrides and are only applied when the mechanism is on,
    # so a run without --compose leaves the memory's own configuration exactly as it was.
    compose_kw = ({"compose": True, "compose_k": args.compose_k, "compose_min_sim": args.compose_min_sim,
                   "compose_strength": args.compose_strength, "compose_max": args.compose_max}
                  if args.compose else {})
    # Row A14. The bridge is loaded only when it is the configured answerer: naming it at
    # --answerer reader would pay 3 GB and a minute for a model nothing would then ask.
    # ...and at ``--correct denoise`` on the reader arm, where the rewriter is the reader's own
    # weights with the adapters off (`bridge.TextBridge.from_reader`), which loads no second
    # model and is exactly what `scripts/bench_strings.py` measured the arm with.
    bridge_lm = args.bridge_lm if args.answerer == BRIDGE else (
        SELF_LM if args.correct == CORRECT_DENOISE else None)
    bridge_device = args.bridge_device or str(device)
    latents_on, latents_dir = parse_latents_on(args.latents_on)
    if bridge_lm and args.answerer == BRIDGE:
        print(f"row A14: {bridge_lm} on {bridge_device} answers from the reader's reconstructions"
              + (", on the questions the reader itself did not refuse (--bridge-gate reader)"
                 if args.bridge_gate == READER else " (ungated)")
              + (", collapsed to one told entry per topic" if args.bridge_collapse else
                 ", the whole recall (--no-bridge-collapse)"), flush=True)
    if args.correct != CORRECT_OFF:
        print(f"row A19: every answer that is not a refusal is re-read against the reconstructions of what it "
              f"recalled and corrected by '{args.correct}'"
              + (f" ({bridge_lm} rewrites)" if args.correct == CORRECT_DENOISE else " (no model call)"), flush=True)
    mind = Mind.load(args.checkpoint, device=str(device), worth_path=args.worth, k=args.k, hops=args.hops,
                     expand_k=args.expand_k, expand_decay=args.expand_decay,
                     hop_k=args.hop_k, hop_min_sim=args.hop_min_sim, hop_when=args.hop_when,
                     # Row A31's settings; `Mind` refuses any of them away from --hop-when during.
                     hop_fire=args.hop_fire, hop_place=args.hop_place, hop_max=args.hop_max,
                     hop_reads_nothing=args.hop_reads_nothing, hop_shuffle_query=args.hop_shuffle_query,
                     random_query_seed=args.random_query_seed,
                     # Row A14 R4's order control, only when given (absent: `Mind`'s own "normal").
                     **({"entry_order": args.entry_order} if args.entry_order else {}),
                     # R4's dump path; `Mind` refuses it where a decode could hop.
                     record_think=bool(args.dump_think),
                     # The call route's score-only path; `Mind` refuses it where a decode could hop.
                     **({"record_call": True} if args.record_call else {}),
                     compose_slots=args.compose_slots,
                     recall_min_sim=args.recall_min_sim, abstain_threshold=args.abstain_threshold,
                     second_look=args.second_look, **compose_kw,
                     consolidate_weights=args.consolidate_weights, consolidate_steps=args.consolidate_steps,
                     consolidate_lr=args.consolidate_lr,
                     answerer=args.answerer, bridge_gate=args.bridge_gate, bridge_collapse=args.bridge_collapse,
                     bridge_lm=bridge_lm, bridge_device=bridge_device,
                     bridge_max_new_tokens=args.bridge_max_new_tokens, bridge_batch=args.bridge_batch,
                     correct=args.correct,
                     # Row A14, M3; passed only when on, so an off run calls `Mind.load` as before.
                     **({"bind_check": True} if args.bind_check else {}),
                     # Row A14 T1; passed only away from "sentence", so a default run calls
                     # `Mind.load` as before.
                     **({"tell_unit": args.tell_unit} if args.tell_unit != TELL_SENTENCE else {}),
                     # Row A14 T2's floor, only at "retire" and only when given.
                     **({"retire_floor": args.retire_floor}
                        if args.tell_unit == TELL_RETIRE and args.retire_floor is not None else {}),
                     # Row A14 T3's veto and its probe, likewise only when given (the probe is
                     # named once: --attr-check below passes the same path).
                     **({"retire_attr_theta": args.retire_attr_theta,
                         **({} if args.attr_check else {"attr_path": args.attr_path})}
                        if args.tell_unit == TELL_RETIRE and args.retire_attr_theta is not None else {}),
                     # Row A14 T5's scorer and its probe, likewise only when given.
                     **({"retire_scorer": args.retire_scorer,
                         **({} if args.attr_check else {"attr_path": args.attr_path})}
                        if args.tell_unit == TELL_RETIRE and args.retire_scorer is not None else {}),
                     # Row A14, M4; likewise only when on.
                     **({"attr_check": True, "attr_path": args.attr_path, "attr_tau": args.attr_tau}
                        if args.attr_check else {}),
                     # Row A14 R7b; likewise only when on (lambda 0 passes nothing).
                     **args.attr_rerank_kw,
                     # Named and not left to `Mind.load`'s own default, which is "on at
                     # bridge_lm='self'" (decision 20). This suite has never phrased -- every row
                     # of it is scored on the reader's span -- and at --correct denoise it now
                     # names that bridge, so the default would have turned a transcript setting
                     # on inside the acceptance run and paid a model call per question for it.
                     phrase=False,
                     latents_on=latents_on, latents_dir=latents_dir, payload_dtype=args.payload_dtype,
                     sleep_every=args.sleep_every or None, max_new_tokens=args.max_new_tokens, batch_size=args.batch,
                     # Decision 46 (row A54), only at --reader text, so a latents run calls `Mind.load` as before.
                     # The told archive is kept there: it is what the text reader reads.
                     **({"reader_form": READER_TEXT, "text_checkpoint": args.text_checkpoint,
                         "text_reads": args.text_reads, "text_words": args.text_words,
                         "checks_read": args.checks_read, "keep_told_text": True}
                        if args.reader == READER_TEXT else {}))
    if args.bind_check:
        print("row A14, M3: an answer is kept only if an entry carrying it, or that entry's bridge, names the "
              "question's subject; otherwise it is the refusal", flush=True)
    if args.attr_check:
        print(f"row A14, M4: an answer is refused when every entry carrying it is about another attribute "
              f"(probe {args.attr_path}, tau {args.attr_tau}{', scores recorded' if args.record_attr else ''})",
              flush=True)
    if args.consolidate_weights:
        slow = (mind.stats().get("consolidate") or {}).get("adapter") or {}
        print(f"row A18: every sleep trains a third LoRA adapter (rank {slow.get('rank')}, "
              f"{slow.get('n_params', 0) / 1e6:.2f} M parameters over {slow.get('n_layers')} layers) for "
              f"{args.consolidate_steps} steps at lr {args.consolidate_lr} on the reconstructions of what it "
              "consolidated; every unit is then asked closed book with that adapter and with it off", flush=True)
    if mind.bridge is not None:
        # `Mind.load` has no parameter for it, so the floor is set on the bridge it built, as
        # `scripts/chat.py` does. The setter refuses a floor outside [0, 1], so a typo here is a
        # crash before the first episode and not a suite that silently refused every answer.
        mind.bridge.grounding = args.bridge_grounding
    text_reader = None
    if args.reader == READER_TEXT:
        # Decision 46: the ceiling twin is the text reader itself, already on the card on the latent reader's base.
        text_reader = mind.text_reader
        print(f"decision 46: {args.text_checkpoint} reads the ask route's recall as words ({args.text_reads}, "
              f"{args.text_words}); the checks read {args.checks_read}; the floors and ceilings are its own", flush=True)
    elif args.text_checkpoint:
        text_reader = load_reader(args.text_checkpoint, str(device), batch_size=args.batch)
        if text_reader.model.cfg.memory_form != "text":
            raise SystemExit(f"--text-checkpoint {args.text_checkpoint} has memory_form "
                             f"{text_reader.model.cfg.memory_form!r}, not 'text'; it is not the raw-sentence ceiling")
    dump = None
    if args.dump_think:
        dump = ThinkDump(args.dump_think, meta={"script": "scripts/eval_mind.py", "checkpoint": str(args.checkpoint),
                                                "episodes": str(args.episodes), "git_head": ER.git_head(),
                                                "k": args.k, "hops": args.hops, "hop_when": args.hop_when,
                                                "hop_k": args.hop_k, "second_look": bool(args.second_look),
                                                "seed": args.seed})
    # At --reader text the dump carries the words the text reader read (row A54a's call trains on them).
    call_dump = CallDump(args.dump_call, words=args.reader == READER_TEXT) if args.dump_call else None
    opts = Options(k=args.k, seed=args.seed, n_boot=args.boot, max_new_tokens=args.max_new_tokens,
                   ask_chunk=args.ask_chunk, floors=not args.no_floors, a5_controls=not args.no_a5_controls,
                   other_rules=not args.no_other_rules, dump=dump, call_dump=call_dump,
                   record_attr=bool(args.record_attr), record_versions=bool(args.record_versions),
                   text_reader=text_reader, log=lambda s: print(s, flush=True))

    report = {"script": "scripts/eval_mind.py", "args": vars(args), "git_head": ER.git_head(), "status": "running",
              "scoring": ER.SCORING, "device": str(device),
              "checkpoint": {"path": str(args.checkpoint), "encoder_id": mind.encoder_id, "config": mind.reader.info},
              # Decision 46 (row A54): who read the ask route's recall, named in every artefact, and the text
              # checkpoint by its bytes wherever one was read.
              "reader": mind.reader_record(),
              **({"text_checkpoint": {"path": str(args.text_checkpoint),
                                      "sha256": ER.sha256_file(args.text_checkpoint)}} if args.text_checkpoint else {}),
              # Row A14: who answered, and with what, in the header as well as in every block --
              # an artefact whose arm has to be worked out from a flag is one that gets misread.
              "answerer": mind.answerer, "bridge_gate": mind.bridge_gate,
              "bridge_collapse": mind.bridge_collapse,
              "bridge": None if mind.bridge is None else dict(mind.bridge.info),
              "worth": None if not args.worth else {"path": str(args.worth), **{k: v for k, v in
                                                    (mind.memory.worth.meta or {}).items() if k != "curve"}},
              "memory_config": dict(mind.memory.config.__dict__),
              # Row A14 T1: what one memory entry is, in the header as well as in ``args``.
              "tell_unit": mind.tell_unit,
              # Row A14 T2's floor, only at "retire", so every other artefact's header is as it was.
              **({"retire_floor": mind.retire_floor} if mind.tell_unit == TELL_RETIRE else {}),
              # Row A14 T3's theta, only when set.
              **({"retire_attr_theta": mind.retire_attr_theta}
                 if mind.tell_unit == TELL_RETIRE and mind.retire_attr_theta is not None else {}),
              # Row A14 T5's scorer, only when set.
              **({"retire_scorer": {"path": str(args.retire_scorer), "sha256": ER.sha256_file(args.retire_scorer),
                                    "floor": mind.retire_scorer.floor, "threshold": mind.retire_scorer.threshold}}
                 if mind.tell_unit == TELL_RETIRE and mind.retire_scorer is not None else {})}

    def flush(extra: dict | None = None) -> None:
        """Rewrite the artefact after every unit, so a run that dies at episode 200 leaves 199.
        `CLAUDE.md`: anything over a few minutes writes its artefact incrementally."""
        ER.write_json(args.json, {**report, **(extra or {}), "seconds": time.time() - t0,
                                  "peak_rss_mb": ER.peak_rss_mb()})

    def progress(label: str):
        return lambda done: flush({f"{label}_partial": {
            "n_units_done": len(done),
            "units": [{k: v for k, v in u.items() if k != "records"} for u in done]}})

    all_records: list[dict] = []
    if not args.skip_episodes:
        units = read_episodes(args.episodes, limit=args.limit, limit_questions=args.limit_questions, seed=args.seed,
                              complement=args.limit_complement)
        report["episodes_data"] = {"path": str(args.episodes), "sha256": ER.sha256_file(args.episodes),
                                   "n_units": len(units), "n_questions": sum(len(u.questions) for u in units),
                                   "by_kind": dict(Counter(q["kind"] for u in units for q in u.questions))}
        print(f"{len(units)} episodes, {report['episodes_data']['n_questions']} questions", flush=True)
        on_unit = progress("episodes")
        if dump is not None:
            dump.meta["episodes_sha256"] = report["episodes_data"]["sha256"]
            shown = on_unit

            def on_unit(done, shown=shown):
                shown(done)
                # Incrementally, as the artefact is: a run that dies at unit 900 leaves 875.
                if len(done) % 25 == 0:
                    dump.write()
                    print(f"  think dump: {len(dump)} looks after {len(done)} units -> {dump.path}", flush=True)
        block, done = evaluate_block(mind, units, opts, label="episode", on_unit=on_unit)
        report["episodes"] = block
        all_records += [r for u in done for rows in u["records"].values() for r in rows]
        if dump is not None:
            path = dump.write()
            report["think_dump"] = {"path": str(path), "bytes": path.stat().st_size, "n_rows": len(dump),
                                    "n_looks_without_decode": dump.skipped, "hidden_dtype": "float16"}
            print(f"think dump: {len(dump)} looks, {path.stat().st_size / 1e6:.1f} MB -> {path}", flush=True)
        if call_dump is not None:
            call_dump.close()
            report["call_dump"] = {"path": str(call_dump.path), "n_rows": call_dump.n, "latents_hashed_as": "float16",
                                   "hash": "sha1", **({"words": True} if call_dump.words else {})}
            print(f"call dump: {call_dump.n} questions -> {call_dump.path}", flush=True)
        flush()
    if not args.skip_a4:
        tasks = ER.read_tasks(args.tasks, sources=args.sources, limit=args.a4_tasks, seed=args.seed)
        if not tasks:
            print(f"no {args.sources} tasks in {args.tasks}; A4 skipped", flush=True)
            report["squad"] = {"skipped": f"no {args.sources} tasks in {args.tasks}"}
        else:
            unit = squad_unit(tasks, n_articles=args.a4_articles, limit_questions=args.a4_questions, seed=args.seed)
            report["tasks_data"] = {"path": str(args.tasks), "sha256": ER.sha256_file(args.tasks),
                                    "n_tasks": len(tasks), "n_sentences": len(unit.lines),
                                    "n_questions": len(unit.questions)}
            print(f"A4: {len(unit.lines)} sentences into one memory, {len(unit.questions)} questions", flush=True)
            # A11, A8 and A12 are rows about episodes; A4's plain twin and its comparison arms
            # would each pay the most expensive block in the suite again to bound none of them.
            # Every mechanism itself stays on here, so A4 is reported under the same system the
            # other rows were read at.
            # ...and R4's dump is the episodes' alone: its labels are defined over told support.
            block, done = evaluate_block(mind, [unit], replace(opts, compose_compare=False, other_rules=False,
                                                               dump=None, call_dump=None),
                                         label="A4", on_unit=progress("squad"))
            report["squad"] = block
            all_records += [r for u in done for rows in u["records"].values() for r in rows]
    report["acceptance"] = acceptance(report.get("episodes"), report.get("squad") if "metrics" in
                                      (report.get("squad") or {}) else None)
    report["status"] = "done"
    report["seconds"], report["peak_rss_mb"] = time.time() - t0, ER.peak_rss_mb()
    ER.write_json(args.json, report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_markdown(report), encoding="utf-8")
    if args.records:
        Path(args.records).parent.mkdir(parents=True, exist_ok=True)
        with open(args.records, "w", encoding="utf-8") as fh:
            for r in all_records:
                fh.write(json.dumps(r, default=str) + "\n")
    for name, block in sorted(report["acceptance"].items()):
        if name == "passes":
            continue
        if block.get("skipped"):
            print(f"----  {name}: {block['skipped']}")
            continue
        for key, cell in block.items():
            if isinstance(cell, dict) and "bar" in cell:
                verdict = "----" if cell["passes"] is None else ("PASS" if cell["passes"] else "FAIL")
                sign = {"ge": ">=", "le": "<=", "gt": ">"}[cell["direction"]]
                print(f"{verdict}  {name} {key}: {_fmt(cell['value'])} {sign} {_fmt(cell['bar'])}")
    # The one line that says why a learned hop added nothing, when it added nothing.
    a12 = report["acceptance"].get("A12") or {}
    diag = a12.get("query_diagnostics") or {}
    if a12.get("hop_runs"):
        print(f"      A12 hop: hop_when={a12['hop_when']}, runs {a12['hop_runs']}")
    a31 = report["acceptance"].get("A31") or {}
    if a31.get("hop_during"):
        print(f"      A31 {a31['hop_during']}: twohop F1 {ER.fmt_ci(a31.get('twohop_f1'))}, fired on "
              f"{_fmt(a31.get('fire_rate'))} of questions ({a31.get('fire_rate_by_kind')}), "
              f"{_fmt(a31.get('entries_added_mean'), 2)} entries added, "
              f"{_fmt(a31.get('seconds_per_question'), 3)} s per question")
    if diag:
        best = diag.get("best_sim") or {}
        print(f"      A12 query: emitted on {diag['n_emitted']}/{diag['n']} questions, "
              f"{diag['n_with_candidates']} found something over the hop floor; "
              f"{diag['mean_candidates']:.2f} found and {diag['mean_added']:.2f} added per question; "
              f"best cosine p10/p50/p90 {_fmt(best.get('p10'))}/{_fmt(best.get('p50'))}/{_fmt(best.get('p90'))}")
    # Row A19 in one line per block: did the corrector fire, and did it pay for itself?
    for name in ("episodes", "squad"):
        cell = (report.get(name) or {}).get("correction")
        if cell:
            pooled = cell["pooled"]
            print(f"      A19 {name}: corrected {cell['n_changed']} of {cell['n_corrector_ran']} answers; "
                  f"containment {_fmt(pooled['draft'])} -> {_fmt(pooled['corrected'])} "
                  f"({_fmt(pooled['delta'])}), repair {_fmt(pooled['repair'])} of {pooled['n_draft_wrong']} wrong, "
                  f"damage {_fmt(pooled['damage'])} of {pooled['n_draft_right']} right; "
                  f"F1 {_fmt(cell['f1']['draft'])} -> {_fmt(cell['f1']['corrected'])}")
    # Row A18 in two lines: what the sleeps trained, and where the three arms landed.
    a18 = report["acceptance"].get("A18") or {}
    if a18:
        tr = a18.get("training") or {}
        print(f"      A18 training: {tr.get('total_steps')} steps over {tr.get('total_texts')} reconstructed "
              f"sentences in {tr.get('n_sleeps_that_trained')} sleeps, loss {_fmt(tr.get('loss_before'))} -> "
              f"{_fmt(tr.get('loss_after'))}; {tr.get('questions_in_training_text')} evaluation questions appeared "
              f"in that text")
        print(f"      A18 closed book: {_fmt((a18.get('closed_book_f1') or {}).get('value'))} with the adapter, "
              f"{_fmt((a18.get('floor_adapter_disabled') or {}).get('value'))} with it off (floor), "
              f"{_fmt(a18.get('ceiling_through_recall'))} through recall (ceiling); stale from weights "
              f"{_fmt((a18.get('stale_from_weights') or {}).get('value'))} against "
              f"{_fmt((a18.get('stale_from_weights') or {}).get('through_recall'))} through recall")
    # Row A14 in two lines: what the bridge was shown, and what its grounding check threw away.
    a14 = report["acceptance"].get("A14") or {}
    for name in ("episodes", "squad"):
        cell = (a14.get("reconstruction") or {}).get(name)
        if cell:
            print(f"      A14 {name}: {_fmt(cell.get('support_reconstruction_has_answer'))} of "
                  f"{cell['n_support_reconstructions']} support reconstructions still hold the answer, "
                  f"{_fmt(cell.get('mean_reconstructed'), 2)} entries per question")
        cell = (a14.get("grounding") or {}).get(name)
        if cell:
            print(f"      A14 {name} grounding: {cell['n_replaced']}/{cell['n']} answers replaced by a refusal, "
                  f"{cell['n_replaced_that_were_right']} of {cell['n_replaced_answerable']} answerable ones were "
                  f"right anyway")
        cell = (a14.get("gate") or {}).get(name)
        if cell:
            print(f"      A14 {name} gate: the reader refused {cell['n_gated']}/{cell['n']} before the bridge saw "
                  f"them ({cell['n_gated_never_told']} never told, {cell['n_gated_answerable']} answerable)")
        cell = (a14.get("collapse") or {}).get(name)
        if cell:
            up = cell.get("update") or {}
            print(f"      A14 {name} collapse: {cell['n_collapsed']}/{cell['n']} questions had an entry kept out of "
                  f"the prompt ({cell['n_dropped']} in all); on the changed facts "
                  f"{up.get('n_dropped_not_support', 0)} superseded and {up.get('n_dropped_support', 0)} support")
    print(f"wrote {args.json}" + (f" and {args.md}" if args.md else "") +
          f"  ({report['seconds']:.0f}s, peak RSS {report['peak_rss_mb']:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
