"""The contracts between the three halves of the system, fixed before any of them is built.

Three parties meet here and none imports another: the **encoder** (torch) turns text into
latents, the **memory** (numpy) keeps latents, the **reader** (torch) turns latents back into
words. They were built in parallel by different hands against this file, so what is written
here is the interface and a change to it is a change to all three.

The unit of memory is ``Encoded``: an address and a content, both vectors. There is no text
field on purpose. ``docs/research/00-overview.md`` (decisions of 2026-09-14) records that "the
unit of memory is the vector, not the text pre-image"; a store that kept the sentence beside
the vector would let every downstream number be produced by the sentence, and nothing here
could tell. A debugging note may ride along in the memory (``MemoryConfig.keep_debug_text``),
and ``tests/test_mind_system.py`` pins that it never reaches the reader.

Decision 46 (2026-10-06, after A53 J0b: the same reader trained on text read the latent
reader's own fetch better) relabels that rule rather than erasing it: retrieval, gating and
consolidation stay on vectors, and the product's ask route may hand a text-trained reader the
words archived for the recalled entries (decision 38's told text, decision 36's pasted lines),
behind ``--reader text``, off by default. So a ``Reader`` may receive words instead of latents;
``Recall`` still carries no text, and words are fetched by entry id. Every artefact names the
reader form, and the latent reader's own results stay its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class Encoded:
    """One input, as the memory sees it.

    ``key`` is where it lives: a unit vector, compared by cosine, the only thing retrieval
    reads. ``latents`` is what it says: ``K`` content vectors, stored as float16, the only
    thing the reader reads. Splitting the two is the set-of-latents decision
    (`docs/plan/architecture.md`, design consequence 0) at its smallest: a pooled vector was
    enough to find a fact and not enough to say what it contained.
    """

    key: np.ndarray       # [d_key] float32, L2-normalised
    latents: np.ndarray   # [K, d_lat] float16


@runtime_checkable
class Encoder(Protocol):
    """Text to latents. ``as_query`` lets an asymmetric key model treat questions differently;
    the latents of a question are produced the same way as those of a statement."""

    d_key: int
    K: int
    d_lat: int

    def encode(self, texts: list[str], *, as_query: bool = False) -> list[Encoded]: ...


@runtime_checkable
class Reader(Protocol):
    """Latents (or, for a text-trained reader under decision 46, the entries' archived words) to
    an answer. ``memories`` is ordered oldest first, because the reader is what resolves a
    changed fact by recency and order is the only clock it is given."""

    def answer(self, question: str, memories: list[np.ndarray] | list[str], *, max_new_tokens: int = 24) -> str: ...

    def reconstruct(self, latents: np.ndarray, *, max_new_tokens: int = 48) -> str: ...


@dataclass
class WriteResult:
    """What the memory did with one input. ``action`` is one of ``rejected`` (the gate said
    not worth learning), ``strengthened`` (already known; an exposure was added), ``updated``
    (the same address arrived with different content: replaced in place with its exposure
    history kept when the match is still in the fast buffer, which is `TwoStageLearner.observe`'s
    change rule; written as a *new* fast entry with a new id, its inherited history marked
    spent, when the match is consolidated, so the old id stays live until sleep supersedes it)
    and ``stored`` (a new entry in the fast buffer).

    ``updated`` needs the two keys to agree almost exactly, which a symbolic stream gives and
    free English mostly does not. When it does not, both versions are stored, recall returns
    both, and recency is settled by the reader and then by sleep (`docs/plan/endgame.md`)."""

    action: str
    entry_id: int | None
    surprise: float          # 1 - cosine to the nearest stored key, in [0, 2]
    worth: float | None      # the trained gate's score in [0, 1], None when no scorer is set


@dataclass
class Recall:
    """One recalled entry. ``t_last`` is the memory clock at its latest exposure, which is what
    callers sort by to hand the reader oldest-first."""

    entry_id: int
    sim: float
    store: str               # "fast" | "slow"
    latents: np.ndarray      # [K, d_lat] float16 (float32 when the memory stores a quantised payload: row A32)
    t_first: int
    t_last: int
    debug_text: str | None = None
    inferred: bool = False   # a composite the system built from two of its own entries (row A11)


@dataclass
class SleepReport:
    consolidated: int = 0    # moved fast -> slow
    superseded: int = 0      # slow entries replaced by a newer entry on the same topic
    merged: int = 0          # near-duplicates folded together
    evicted: int = 0         # faded out of the fast buffer without being consolidated
    kept: int = 0            # still in the fast buffer afterwards
    detail: dict = field(default_factory=dict)
