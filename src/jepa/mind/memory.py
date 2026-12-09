"""``LatentMemory``: the numpy half of the system. It keeps vectors and never sees a token.

One memory, two stores and a clock (`docs/plan/endgame.md`, "What is being built"):

* the **fast buffer** takes almost everything that is said and lets it fade by ACT-R base-level
  activation, exactly as `jepa.twostage` does;
* the **slow store** holds what sleep decided to keep, and answers from a nearest-neighbour index;
* **sleep** is where "worth learning" is actually judged (`docs/log/wrong-stage-result.md`: at
  first sight a fact and a noise line look the same, so the decision that lasts is taken at
  consolidation and not at the write).

The rules are ported from the measured research components rather than re-invented, and each one
is documented where it is coded:

=====================  ========================================================================
write rule             `twostage.TwoStageLearner.observe`: repeat strengthens, change overwrites
                       in place and keeps the history, anything else is appended
spent evidence         `twostage.Entry.stored_exposures` / `sleep.fresh_exposures`
forgetting             `twostage.Entry.activation` (ACT-R, with the ``strength`` multiplier)
sleep trigger          `twostage`'s compaction trigger: ``capacity`` new entries since last sleep
rejection changes      `docs/plan/failure-points.md` **C4**, fixed here rather than reproduced
nothing
=====================  ========================================================================

What is new against `twostage` (`docs/plan/endgame.md`, "What is new"): content is a set of
latent vectors and not a value id, so "same value" is a cosine between latents; a changed fact
whose key is not invariant to its value is kept *beside* the old one and settled by recency at
read time and by supersession at sleep; and consolidation has three routes, because a person
says "my sister is called Anna" once and a recurrence-only rule forgets it.

**Composition at sleep** (acceptance row A11, 2026-09-19) adds a fourth kind of write and a
fourth route, both for *inferred* entries only. The memory keeps the numpy half of it --
``compose_candidates`` says which pairs of entries are near enough in key space to be worth
replaying together, and ``observe_inferred`` writes the composite with its two parent ids beside
it -- while the reconstruction and the re-encoding that turn a pair into one composite live in
`system.Mind.sleep`, because they need the reader and the encoder and this module holds neither.
An inferred entry is not treated as an observation: it carries a lower activation, it never
supersedes or merges over anything, and it is consolidated only once **both** its parents are in
the slow store, which is `docs/plan/architecture.md`'s design consequence 1 of 2026-09-03
("Observed facts and self-inferred facts must not be consolidated by the same rule, or the
system will confabulate its way into a confident, wrong world").

And it never outlives the content it was built from (``_drop_composites_of``, 2026-09-19): the
four ways a parent's content stops being what the reader read -- superseded at sleep, rewritten
in place by the write rule, evicted from the buffer, forgotten on request -- all delete the
composites that name it. The fifth, a merge, is the one that does not: twins agree by
construction, so their composites are re-parented onto the survivor. Without the first of those,
a superseded value survived inside a composite dated by its *newer* parent and the stale-answer
rate went 0.183 to 0.300 (`docs/log/mind-eval-compose.md`).

**A retired entry** (row A14 T2, 2026-09-29; ``retire``) is one a later correction superseded at
the write: it keeps its row and is flagged, never recalled, never consolidated and never a parent,
and it is live again if it is told again at its address. A memory that never retired anything
reads, sleeps and saves exactly as before (the flag's file column is written only when set).

**Where the payload lives** (row A32, 2026-09-23) is a setting and not a structure: each store's
``[rows, K, d_lat]`` float16 block is a `residence.Payload` -- in RAM (``ram``, the default and
the floor), in page-locked RAM (``pinned``), in a memory-mapped ``.npy`` file (``mmap``), or
``auto`` between the first and the last by `join.py`'s 40%-of-RAM rule -- and every read of a row
goes through ``_Store.fetch`` or, for a recall's rows advised together, ``_Store.fetch_many``,
which is where the tier's counters live. The keys stay a resident
float32 matrix at every tier: they are the "knows it stored somewhere". ``LatentMemory.stats``
reports the tier, the bytes and the read counters under ``residence``, and a memory saved from the
mmap tier keeps its payload in ``.npy`` sidecars beside the ``.npz``, whose members cannot be mapped.

**What a row is in bytes** (``payload_dtype``, row A32's bytes lever, 2026-09-28) is a setting
beside the tier: ``f16`` (the default; layout, file and bytes as before), ``int8`` or ``int4``
per-group quantisation (`quant`). Both stores hold the same codec -- the fast buffer is quantised
too -- and consolidation moves a row's *stored* bytes from one to the other, so a row is
quantised once, when it is written, and never again. A recall returns the decoded rows (float32
when quantised). A file says its ``payload_dtype``; ``load`` opens an ``f16`` file at any dtype
(quantising it on the way in) and refuses to widen a quantised one, which cannot give back what
it rounded away.

Numpy and the standard library only. Nothing here imports torch -- the pinned tier's allocator
is built by `residence.pinned_allocator` when that tier is asked for -- and nothing here stores
text unless ``MemoryConfig.keep_debug_text`` asks for a debugging note to ride along, or an
``observe`` is handed ``kept_text``: a deliberate exception, a line of a block the user pasted
(decision 36, row A42 v2), kept so the chat route can show it word for word.

**The told archive** (decision 38, "Memory continuity", 2026-10-03) is the other deliberate
exception, and the opposite kind: an ``observe`` handed ``told_text`` keeps the sentence the entry's
latents were encoded from, and **no route reads it**. Its one use is to re-encode the memory when the
reader changes (`read_told_archive` writes it out), because the latents are one model's own states
and die with it. It follows the content and nothing else: written where a write makes the content
(stored, updated), kept where the content is kept (a repeat, a consolidation, a merge's survivor),
gone where the content goes (superseded, folded into a twin, evicted, forgotten). So the one
invariant it has can be checked without a second model: re-encoding an archived sentence with the
encoder that wrote the memory gives back the stored latents bit for bit. Decision 46 (2026-10-06,
row A54) withdraws "no route reads it" for the ask route alone, behind ``--reader text``: a
text-trained reader is handed an entry's words (``words``) in place of its latents. The memory does
nothing new for it: the words are read by id, after the recall.

**Wall-clock marks** (row A52 slice 1, `docs/plan/a52-architecture.md` §1; decision 44.1) say when ticks
happened, beside the clock and not inside it: ``mark_wall(when)`` records that the next tick happens at
``when`` (unix seconds), a mark for a tick not yet taken replaces the last one, and ``wall_at(tick)`` reads a
tick's date back by bisection. No entry field is added, so merge, supersession and eviction need no new rule, and
a date is never a retrieval key here (decision 44.1 scopes decisions 2 and 6 to this memory). A memory that was
never marked saves and loads exactly as before: the header key ``wall_marks`` is written only when there are
marks, read only when present, and ignored by a checkout that has never heard of it.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .quant import PAYLOAD_DTYPES, codec_for
from .residence import TIERS, Payload, create_memmap, make_payload, pinned_allocator
from .types import Encoded, Recall, SleepReport, WriteResult

if TYPE_CHECKING:  # pragma: no cover - a type only; the scorer is duck-typed on ``predict``
    from .worth import WorthScorer

FORMAT = "jepa.mind.memory/1"
# A pasted entry's ``source`` starts with this, then the paste's id (decision 36, row A42 v2;
# `system.paste_source`). Two entries of one paste -- one source with this prefix -- are two lines of one
# document and never two versions of one statement, so the same-address rule (``observe``) and sleep's
# supersession and merge (``_consolidate``) leave them apart (manager, 2026-10-02). Entries of different
# pastes, and told entries, keep every rule as it was.
PASTE_PREFIX = "paste:"
_GROW_CHUNK = 16384  # past this many rows a store grows by this much instead of doubling
_TIE = 1e-6          # two cosines closer than this are the same cosine (float32 matmul noise)
_SCALAR_COLUMNS = ("id", "t_first", "strength", "recalled", "stored", "worth", "source", "exp_len")


def key_id(encoder_id: str) -> str:
    """The part of an encoder id that names the **key**: the backbone and its pooling, the first
    two ``|``-separated fields of every form (`encoder.MindEncoder.encoder_id`). The rest names
    the latents -- the compressor or the reader's own adapter, and a hash of its weights -- and
    a worth scorer never sees those. On 2026-09-19 a gate fitted beside one reader checkpoint
    was refused by the next one, whose keys were the same vectors, because the whole id was
    compared; the memory *file* still compares the whole id, because stored latents do depend
    on the rest of it."""
    return "|".join(encoder_id.split("|")[:2])


class EncoderMismatch(ValueError):
    """A memory file written by one encoder was opened for another (endgame decision 10)."""


@dataclass
class MemoryConfig:
    """Every threshold the memory reads, with what it means.

    **Taken from `src/jepa/twostage.py`**, where they were measured on the legacy stream:
    ``min_count`` 2, ``decay`` 0.5, ``evict_below`` -3.5, ``capacity`` 64. ``worth_consolidate``
    is not measured but derived: decision 9 of `docs/plan/endgame.md` prices one admitted
    falsehood at three lost facts, and for a calibrated score p that makes admitting the cheaper
    error exactly when p / (1 - p) >= 3.

    **New guesses, to be tuned on the told-facts dev set**: ``dup_key_sim``, ``dup_content_sim``,
    ``topic_sim``, ``recall_min_sim`` and ``worth_reject``. `twostage` used one ``sim_threshold``
    of 0.9 for all three similarity jobs, on random fingerprints where any cosine below 1.0 is a
    different pair. A sentence encoder has no such gap (`docs/log/2026-09-03.md`, MiniLM:
    paraphrase 0.98, same person and property with another value 0.84, a statement against its
    question 0.87, same value for another person 0.57), and no retrieval objective controls where
    those numbers sit for a given encoder (`docs/log/write-rule-result.md`), so the three jobs get
    a threshold each and the two destructive ones start conservative: storing a second entry
    costs a row and is settled by recency at read time, whereas overwriting or superseding the
    wrong entry loses a fact silently. `scripts/run_mind_stream.py` sets all three to
    `twostage`'s 0.9 for the like-for-like comparison.
    """

    # ----- write rule ------------------------------------------------------------------------
    # Key cosine at or above which an input is *the same address* as a stored entry. Then the
    # content decides: agreeing content strengthens the entry, differing content replaces it.
    dup_key_sim: float = 0.95
    # Content agreement needed to call two latent sets the same statement: the mean over the K
    # slots of the cosine between corresponding rows.
    dup_content_sim: float = 0.90
    # Key cosine at or above which a consolidating entry *supersedes* the nearest slow entry
    # instead of being appended beside it. Never above ``dup_key_sim``: whatever the write rule
    # calls the same address, sleep has to call the same topic.
    topic_sim: float = 0.90

    # ----- the trained worth score (only read when a scorer is attached) -----------------------
    # Below this the input is rejected at the write, and a rejection changes nothing (C4).
    worth_reject: float = 0.25
    # At or above this an entry is consolidated at the next sleep without having recurred.
    worth_consolidate: float = 0.75

    # ----- consolidation -------------------------------------------------------------------------
    # Recurrence route: exposures the entry has to show *since its stored content was written*.
    min_count: int = 2
    # Retrieval-use route: an entry recalled at least once since it was written is consolidated.
    consolidate_on_recall: bool = True

    # ----- forgetting ------------------------------------------------------------------------------
    # ACT-R decay exponent d in  A = ln(strength * sum((now - t + 1) ** -d)).
    decay: float = 0.5
    # Activation below which an unconsolidated fast entry is evicted at sleep. With decay 0.5 a
    # single exposure crosses -3.5 after e^7, about 1100 ticks.
    evict_below: float = -3.5

    # ----- sleep trigger ---------------------------------------------------------------------------
    # New fast entries since the last sleep that make ``observe`` call ``sleep`` on its own.
    capacity: int = 64
    auto_sleep: bool = True

    # ----- recall -----------------------------------------------------------------------------------
    # Default floor on the cosine of a recalled entry. It is also what makes retrieval use mean
    # something: every returned entry counts as used, so with no floor the recall route would
    # consolidate whatever happened to be nearest, noise included.
    recall_min_sim: float = 0.5

    # ----- composition at sleep (row A11) -------------------------------------------------------
    # Off by default, so every number measured before 2026-09-19 is reproduced by the defaults.
    # The switch lives here and not on `Mind` because composition changes what is *stored*: a
    # memory file that holds composites must say so, and it does, through this config.
    compose: bool = False
    # Neighbours of a fresh entry that may be composed with it, and the key cosine they must
    # clear. 3 and 0.35 were the first settings, chosen because 0.35 is where A8 measured a
    # bridge and the fact it points at on this backbone; measured on 2026-09-19 they wrote 43
    # composites into a 20-line episode and 91% of them consolidated, and the told entries lost
    # their own recall to the conclusions drawn from them (`docs/log/mind-eval-compose.md`). One
    # neighbour at 0.5 is the retry: the nearest pair only, at the cosine the recall floor itself
    # uses, so a composite is written where the two facts are actually about each other.
    compose_k: int = 1
    compose_min_sim: float = 0.5
    # The multiplier on a composite's base-level trace (`_Meta.strength`). At 0.5 an inferred
    # entry seen once crosses ``evict_below`` after about 270 ticks where a told fact lasts 1100:
    # a conclusion nobody confirms fades, which is design consequence 1 of 2026-09-03.
    compose_strength: float = 0.5
    # Composites written in one sleep. A bound on the reader calls a sleep can cost, not a
    # statement about how much can be inferred.
    compose_max: int = 64

    # ----- debugging --------------------------------------------------------------------------------
    # Keep the ``debug_text`` handed to ``observe``. Off by default: the unit of memory is the
    # vector, and a store that kept the sentence beside it could produce every downstream number
    # from the sentence (`src/jepa/mind/types.py`).
    keep_debug_text: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.dup_key_sim <= 1.0:
            raise ValueError(f"dup_key_sim must be in (0, 1], got {self.dup_key_sim}")
        if self.compose_k < 0 or self.compose_max < 0:
            raise ValueError(f"compose_k and compose_max are counts, got {self.compose_k} and {self.compose_max}")
        if not -1.0 <= self.compose_min_sim <= 1.0:
            raise ValueError(f"compose_min_sim is a cosine in [-1, 1], got {self.compose_min_sim}")
        if not 0.0 < self.compose_strength <= 1.0:
            raise ValueError(
                f"compose_strength must be in (0, 1], got {self.compose_strength}: it is a multiplier inside the "
                "activation's logarithm, and an inferred entry that outlived a told one would invert the rule it is for"
            )
        if not -1.0 <= self.topic_sim <= self.dup_key_sim:
            raise ValueError(
                f"topic_sim must be in [-1, dup_key_sim], got {self.topic_sim} against {self.dup_key_sim}: "
                "an input the write rule files under an existing address must also be that topic at sleep"
            )
        if self.min_count < 1 or self.capacity < 1:
            raise ValueError("min_count and capacity must be at least 1")
        if self.decay <= 0:
            raise ValueError(f"decay must be positive, got {self.decay}")


@dataclass(slots=True)
class _Meta:
    """The typed scalars beside the vectors (endgame decision 2): never a key, never an answer."""

    entry_id: int
    t_first: int
    exposures: list[int]
    source: str = "told"
    # The two entries a composite was inferred from, oldest-first in the order they were read
    # (row A11). None for everything the system was told, which is what every rule keys on: the
    # ``source`` bit alone carries no ids to check, and an entry with provenance is the only one
    # whose consolidation can be made to wait for its evidence.
    parents: tuple[int, int] | None = None
    # Multiplier on the base-level trace, inside the logarithm (`twostage.Entry.strength`).
    strength: float = 1.0
    # Times this entry was returned by a touching ``recall`` since its content was written.
    recalled: int = 0
    # How many of ``exposures`` were already spent on content that reached the slow store.
    stored_exposures: int = 0
    # The worth it was written with; None when no scorer was attached.
    worth: float | None = None
    debug_text: str | None = None
    # Retired by a correction told after it (``LatentMemory.retire``, row A14 T2): kept, never
    # recalled, never consolidated, and brought back only by being told again at its address.
    retired: bool = False
    # The entry's words, kept on purpose and not as a debugging note (decision 36, row A42 v2): a
    # line of a block the user pasted, which the chat route shows as written instead of a
    # reconstruction. Set only by an ``observe`` given ``kept_text``; a told sentence never has it, and
    # one written at the same address replaces it with its own (None), as it replaces the content.
    kept_text: str | None = None
    # The told archive (decision 38): the sentence this entry's latents were encoded from, read by no route,
    # kept only to re-encode the memory under another reader (module docstring). Set by an ``observe`` given
    # ``told_text`` where that write makes the content; a repeat keeps the content and so keeps it; it leaves
    # with the entry, whichever rule removes the entry. Never in ``kept_text``, which routes read.
    told_text: str | None = None

    @property
    def t_last(self) -> int:
        return self.exposures[-1]


class _Store:
    """One store: unit keys (float32) in a preallocated matrix that grows geometrically, the
    latents (float16) in a `residence.Payload` that grows with it, plus one ``_Meta`` per row.

    The point of the layout is that a lookup is one matrix-vector product over a contiguous
    block: `twostage` restacks a Python list of keys on every event, which is fine at 200 entries
    and is the whole cost at 100k. The keys are always resident; the payload is wherever its tier
    puts it, and every read of a row goes through ``fetch``, which counts it (row A32).
    """

    def __init__(self, d_key: int, payload: Payload | None = None) -> None:
        self.d_key = d_key
        self.keys = np.zeros((0, d_key), dtype=np.float32)
        self.payload = payload if payload is not None else Payload()
        self.meta: list[_Meta] = []
        # Live composites here, kept as the rows move so that a caller can ask "is there anything
        # inferred at all?" without walking the metadata. `system.Mind.look` asks it once per
        # question, and a scan would be the whole cost of the reserved slot on a memory that
        # holds no composites -- which is every memory with ``compose`` off.
        self.n_inferred = 0
        # Live retired rows (row A14 T2), kept as the rows move for the same reason: ``recall``
        # masks them only when there are any, so a memory that never retired reads as it did.
        self.n_retired = 0
        # The key matvec, counted and timed beside the payload fetch: the two halves of a read,
        # reported separately so a tier's cost is never mistaken for the index's.
        self.n_matvec = 0
        self.bytes_matvec = 0
        self.seconds_matvec = 0.0

    def __len__(self) -> int:
        return len(self.meta)

    @property
    def latents(self) -> np.ndarray | None:
        """The payload block as the store indexes it, None until the first write shapes it:
        ``[cap, K, d_lat]`` float16 at ``f16``, ``[cap, row_bytes]`` of stored bytes when
        quantised (`quant`). A memmap at the mmap tier and a view of pinned memory at the pinned
        tier, so ``store.latents[row]`` reads the same bytes everywhere; the rows the memory itself
        reads go through ``fetch`` so that they are counted (and decoded)."""
        return self.payload.array

    def _reserve(self, rows: int, lat_shape: tuple[int, ...]) -> None:
        n, cap = len(self.meta), self.keys.shape[0]
        if rows > cap:
            cap = max(rows, 64, 2 * cap if cap < _GROW_CHUNK else cap + _GROW_CHUNK)
            keys = np.zeros((cap, self.d_key), dtype=np.float32)
            keys[:n] = self.keys[:n]
            self.keys = keys
        if self.payload.cap < cap:
            # The payload may come back as another object: ``auto`` moves to a memmap here.
            self.payload = self.payload.reserve(cap, lat_shape, n)

    def _put(self, row: int, latents: np.ndarray, stored: np.ndarray | None) -> None:
        """One row's content: ``stored`` bytes as they are when given (a row moving between two
        stores of one codec), else ``latents`` encoded."""
        if stored is None:
            self.payload.write(row, latents)
        else:
            self.payload.write_stored(row, stored)

    def add(self, key: np.ndarray, latents: np.ndarray, meta: _Meta, *, stored: np.ndarray | None = None) -> int:
        row = len(self.meta)
        self._reserve(row + 1, latents.shape)
        self.keys[row] = key
        self._put(row, latents, stored)
        self.meta.append(meta)
        if meta.parents is not None:
            self.n_inferred += 1
        self.n_retired += meta.retired
        return row

    def extend(self, keys: np.ndarray, latents, metas: list[_Meta], *, lat_shape: tuple[int, ...] | None = None,
               stored: bool = False) -> None:
        """Append many rows at once: how ``load`` rebuilds a store, and how a test fills one.
        ``latents`` is anything sliceable by rows -- an array, or the memmap of a sidecar -- and
        is written through a chunk at a time, so a file larger than RAM streams in. With
        ``stored`` the rows are already this store's codec's bytes (a file of the same
        ``payload_dtype``) and ``lat_shape`` says the row they encode."""
        if not metas:
            return
        n = len(self.meta)
        self._reserve(n + len(metas), tuple(lat_shape) if lat_shape is not None else latents.shape[1:])
        self.keys[n : n + len(metas)] = keys
        self.payload.write_rows(n, latents, stored=stored)
        self.meta.extend(metas)
        self.n_inferred += sum(m.parents is not None for m in metas)
        self.n_retired += sum(m.retired for m in metas)

    def replace(self, row: int, key: np.ndarray, latents: np.ndarray, meta: _Meta, *,
                stored: np.ndarray | None = None) -> None:
        self.n_inferred += (meta.parents is not None) - (self.meta[row].parents is not None)
        self.n_retired += meta.retired - self.meta[row].retired
        self.keys[row] = key
        self._put(row, latents, stored)
        self.meta[row] = meta

    def write(self, row: int, latents: np.ndarray) -> None:
        """New content into an existing row: the write rule's change-in-place."""
        self.payload.write(row, latents)

    def fetch(self, row: int) -> np.ndarray:
        """A copy of one row's latents, from wherever the tier keeps them. The one read path,
        so the per-tier counters (`residence.Payload.fetch`) see every row the memory reads."""
        return self.payload.fetch(row)

    def fetch_stored(self, row: int) -> np.ndarray:
        """A copy of one row's stored bytes, counted as ``fetch`` is and not decoded."""
        return self.payload.fetch_stored(row)

    def advise(self, rows) -> None:
        """Say that ``rows`` are about to be fetched: the mmap tier starts their page-ins here."""
        self.payload.advise(rows)

    def fetch_many(self, rows, *, advise: bool = True) -> list[np.ndarray]:
        """Copies of several rows, in order, bit for bit what ``fetch`` returns for each, advised
        together first unless the caller already did (`residence.Payload.fetch_many`)."""
        return self.payload.fetch_many(rows, advise=advise)

    def close(self) -> None:
        self.payload.close()

    def sims(self, q: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        n = len(self.meta)
        out = self.keys[:n] @ q
        self.seconds_matvec += time.perf_counter() - t0
        self.n_matvec += 1
        self.bytes_matvec += n * self.d_key * 4
        return out

    def nearest(self, q: np.ndarray, *, apart: str | None = None) -> tuple[int, float]:
        """Row and cosine of the closest key; ``(-1, -inf)`` when the store is empty. ``apart`` (a
        paste's source, row A42 v2) leaves that paste's rows out, so a line of a paste is never filed
        at the address of another line of the same paste."""
        if not self.meta:
            return -1, -math.inf
        sims = self.sims(q)
        if apart is not None:
            sims = np.where(self.of_source(apart), -np.inf, sims)
        row = int(np.argmax(sims))
        return (row, float(sims[row])) if np.isfinite(sims[row]) else (-1, -math.inf)

    def of_source(self, source: str) -> np.ndarray:
        """Which rows were written with ``source``, as a mask over the store's rows."""
        return np.array([m.source == source for m in self.meta], dtype=bool)

    def keep(self, mask: np.ndarray) -> None:
        """Drop the rows where ``mask`` is False, keeping the order of the rest.

        The vacated tail is zeroed: a forgotten or evicted vector should not sit in the matrix
        waiting to be overwritten."""
        n = len(self.meta)
        if n == 0 or bool(mask.all()):
            return
        m = int(mask.sum())
        self.keys[:m] = self.keys[:n][mask]
        self.keys[m:n] = 0
        if self.payload.array is not None:
            # Chunked (`residence.Payload.keep`): the payload may be a file larger than RAM.
            self.payload.keep(mask, n)
        self.meta = [meta for meta, ok in zip(self.meta, mask) if ok]
        self.n_inferred = sum(m.parents is not None for m in self.meta)
        self.n_retired = sum(m.retired for m in self.meta)


def content_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Agreement of two latent sets: the mean over the K slots of the cosine between
    corresponding rows. Slot k of one is only ever compared with slot k of the other, because
    the compressor's K queries are positional.

    Two empty slots agree and an empty slot disagrees with a filled one, so an encoder that pads
    unused slots with zeros is not told that every statement differs from itself.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    both, neither = (na > 1e-6) & (nb > 1e-6), (na <= 1e-6) & (nb <= 1e-6)
    cos = np.where(neither, 1.0, 0.0)
    cos[both] = (a[both] * b[both]).sum(axis=1) / (na[both] * nb[both])
    return float(cos.mean())


class LatentMemory:
    """Gate, fast buffer, sleep and slow store over ``Encoded`` inputs.

    ``fast`` and ``slow`` are the two stores; ``now`` is the clock; ``n_sleeps`` and
    ``last_sleep`` let a caller see that an ``observe`` slept on its own and what that sleep did.
    Entry ids are stable for as long as the entry lives: across the move from the fast buffer to
    the slow store, and across ``save`` and ``load``. An id stops resolving once its entry has been
    superseded, folded into an older duplicate, evicted or forgotten; ``recall`` only returns live
    ids.

    ``latents_on`` says where each store's payload lives (`residence`, row A32): ``"ram"`` (the
    default), ``"pinned"``, ``"mmap"``, ``"auto"``, or a callable that builds a `residence.Payload`
    (a test's stand-in, the bench's mutant); ``latents_dir`` is where the mmap tier's files go.
    It is a property of the process and not of what is stored, which is why it is not a
    ``MemoryConfig`` field and is not compared when a file is opened: the same file opens at any
    tier and reads the same bytes.

    ``payload_dtype`` (``"f16"``, ``"int8"``, ``"int4"``; `quant`) is what a stored row *is*, and
    so, unlike the tier, it travels with the file (module docstring).
    """

    def __init__(
        self,
        d_key: int,
        *,
        config: MemoryConfig | None = None,
        worth: "WorthScorer | None" = None,
        encoder_id: str = "unset",
        latents_on="ram",
        latents_dir=None,
        payload_dtype: str = "f16",
    ) -> None:
        if d_key < 1:
            raise ValueError(f"d_key must be positive, got {d_key}")
        self.d_key = int(d_key)
        self.config = config or MemoryConfig()
        self.encoder_id = str(encoder_id)
        if not callable(latents_on) and str(latents_on) not in TIERS:
            raise ValueError(f"latents_on is one of {TIERS} or a payload factory, got {latents_on!r}")
        self.latents_on = latents_on if callable(latents_on) else str(latents_on)
        self.latents_dir = None if latents_dir is None else Path(latents_dir)
        if str(payload_dtype) not in PAYLOAD_DTYPES:
            raise ValueError(f"payload_dtype is one of {PAYLOAD_DTYPES}, got {payload_dtype!r}")
        self.payload_dtype = str(payload_dtype)
        self.codec = codec_for(self.payload_dtype)
        # Built once per memory and not per store: the pinned tier's allocator is torch's, and
        # asking for it is the moment torch is imported -- never at any other tier.
        self._allocator = pinned_allocator() if self.latents_on == "pinned" else None
        self.fast = _Store(self.d_key, self._payload())
        self.slow = _Store(self.d_key, self._payload())
        self._n_recalls = 0
        # The highest id ``bulk_add`` was handed explicitly, so a later call cannot reuse one, and
        # the ``[lo, hi]`` ranges it was handed, ascending and disjoint, which ``_new_id`` steps
        # over so the counter never issues one of them again -- even after the entry that held it
        # is forgotten. Both are saved with the memory.
        self._bulk_ids_max = -1
        self._bulk_id_ranges: list[list[int]] = []
        self.K: int | None = None
        self.d_lat: int | None = None
        self.now = 0
        # Row A52's wall-clock marks: ``[tick, unix]``, ticks ascending, one per tick that a mark dated
        # (`mark_wall`). Empty unless a caller marks, and then the file is the layout it always was.
        self._wall: list[list] = []
        self.n_sleeps = 0
        self.last_sleep: SleepReport | None = None
        self.counts: Counter = Counter()
        self._next_id = 0
        self._new_since_sleep = 0
        # The clock value up to which ``compose_candidates`` has already replayed. Saved with the
        # memory, so a file reopened tomorrow does not compose yesterday's entries again.
        self._composed_through = 0
        self.worth = None
        self.attach_worth(worth)

    def attach_worth(self, worth: "WorthScorer | None") -> None:
        """Set or remove the trained gate. A scorer is a function of the key, so one fitted on
        another encoder's keys scores arbitrarily and raises nothing; that is refused here whenever
        both sides name their encoder, and a scorer of the wrong width is refused now rather than
        at the first write."""
        if worth is not None:
            d = getattr(worth, "d", None)
            if d is not None and d != self.d_key:
                raise ValueError(f"the worth scorer reads {d}-dimensional keys and this memory's are {self.d_key}")
            theirs = (getattr(worth, "meta", None) or {}).get("encoder_id")
            if theirs is not None and "unset" not in (theirs, self.encoder_id) and key_id(theirs) != key_id(self.encoder_id):
                raise EncoderMismatch(f"the worth scorer was fitted on keys from {theirs!r}, not {self.encoder_id!r}")
        self.worth = worth

    # ----- where the payload lives (row A32) -------------------------------------------------------

    def _payload(self) -> Payload:
        return make_payload(self.latents_on, directory=self.latents_dir, allocator=self._allocator, codec=self.codec)

    @property
    def tiers(self) -> dict[str, str]:
        """The tier each store's payload is in now: what ``auto`` resolved to, per store."""
        return {"fast": self.fast.payload.tier, "slow": self.slow.payload.tier}

    def close(self) -> None:
        """Release the payloads. The mmap tier's files are deleted here, and also when the memory
        is garbage-collected, which is what `Mind.reset_memory` relies on between episodes."""
        self.fast.close()
        self.slow.close()

    def residence(self) -> dict:
        """Where the payload lives and what reading it has cost: the tier per store, the bytes
        each holds, and the counters of the two halves of a read -- the key matvec, resident at
        every tier, and the payload fetch, the tier's own. Inside ``stats``, so it reaches every
        artefact that already records the memory and needs no plumbing of its own."""
        reads: dict = {name: 0 for name in ("n_fetch", "bytes_fetched", "seconds_fetch", "seconds_decode",
                                            "n_matvec", "bytes_matvec", "seconds_matvec")}
        stores = {}
        for name, store in (("fast", self.fast), ("slow", self.slow)):
            d = store.payload.describe()
            d["bytes_used"] = store.payload.bytes_used(len(store))
            d.update(n_matvec=int(store.n_matvec), bytes_matvec=int(store.bytes_matvec),
                     seconds_matvec=float(store.seconds_matvec))
            stores[name] = d
            for key in reads:
                reads[key] += d[key]
        requested = (self.latents_on if isinstance(self.latents_on, str)
                     else getattr(self.latents_on, "__name__", type(self.latents_on).__name__))
        return {
            "requested": requested,
            "latents_dir": None if self.latents_dir is None else str(self.latents_dir),
            "tiers": self.tiers,
            "payload_dtype": self.payload_dtype,
            # Stored bytes per row, what a fetch moves: K x d_lat x 2 at f16, the padded row quantised.
            "bytes_per_row": None if self.K is None else self.codec.row_bytes((int(self.K), int(self.d_lat))),
            "n_recall": int(self._n_recalls),
            "fast": stores["fast"],
            "slow": stores["slow"],
            "reads": reads,
        }

    def _read_counters(self) -> dict:
        """The read counters alone, as they are saved: they travel with the file, so a loaded
        memory reports what reading it has cost over its life and its ``stats`` equal the saved
        one's, which `Mind.load` with a memory file is tested against."""
        out: dict = {"n_recall": int(self._n_recalls)}
        for name, store in (("fast", self.fast), ("slow", self.slow)):
            p = store.payload
            out[name] = {"n_fetch": int(p.n_fetch), "bytes_fetched": int(p.bytes_fetched),
                         "seconds_fetch": float(p.seconds_fetch), "n_matvec": int(store.n_matvec),
                         "bytes_matvec": int(store.bytes_matvec), "seconds_matvec": float(store.seconds_matvec)}
            if not self.codec.identity:  # an f16 file's header keeps exactly the keys it had
                out[name]["seconds_decode"] = float(p.seconds_decode)
        return out

    def _restore_read_counters(self, saved: dict | None) -> None:
        if not saved:
            return
        self._n_recalls = int(saved.get("n_recall", 0))
        for name, store in (("fast", self.fast), ("slow", self.slow)):
            c = saved.get(name) or {}
            p = store.payload
            p.n_fetch, p.bytes_fetched = int(c.get("n_fetch", 0)), int(c.get("bytes_fetched", 0))
            p.seconds_fetch = float(c.get("seconds_fetch", 0.0))
            p.seconds_decode = float(c.get("seconds_decode", 0.0))
            store.n_matvec, store.bytes_matvec = int(c.get("n_matvec", 0)), int(c.get("bytes_matvec", 0))
            store.seconds_matvec = float(c.get("seconds_matvec", 0.0))

    def bulk_add(self, keys, latents, *, store: str = "slow", source: str = "synthetic",
                 ids=None, now: int | None = None) -> list[int]:
        """Append rows straight into one store, past the write gate and the clock: how a synthetic
        store of a hundred thousand rows is built for the bench (`scripts/bench_residence.py`),
        which ``observe`` -- a nearest-neighbour search per row -- could not do in a day. It is
        ``_Store.extend``, the path ``load`` fills a store by, with the checks a caller needs:
        keys are normalised and refused without a direction, latents take the memory's shape
        and must be finite in float16, and the rows arrive as told entries with one exposure at
        the current clock, spent if they go into the slow store.

        Ids come from the memory's counter, or from ``ids`` when given -- ascending, unique, at or
        above the counter and above every id an earlier call gave -- which leaves the counter
        where it is, so a filler can sit in an id range the told entries never reach. The counter
        steps over every explicit id when it gets there (``_new_id``), before and after a save.
        """
        which = {"fast": self.fast, "slow": self.slow}.get(store)
        if which is None:
            raise ValueError(f"store is 'fast' or 'slow', got {store!r}")
        keys = np.asarray(keys, dtype=np.float32)
        if keys.ndim != 2 or keys.shape[1] != self.d_key:
            raise ValueError(f"keys must be [m, {self.d_key}], got {keys.shape}")
        norms = np.linalg.norm(keys, axis=1)
        if not np.isfinite(norms).all() or bool((norms < 1e-12).any()):
            raise ValueError("every key needs a direction: got a zero or non-finite row")
        keys = keys / norms[:, None]
        lat = np.asarray(latents)
        if lat.ndim != 3 or lat.shape[0] != keys.shape[0]:
            raise ValueError(f"latents must be [{keys.shape[0]}, K, d_lat], got {lat.shape}")
        if self.K is not None and tuple(lat.shape[1:]) != (self.K, self.d_lat):
            raise ValueError(f"this memory holds latents of shape {(self.K, self.d_lat)}, got {tuple(lat.shape[1:])}")
        with np.errstate(over="ignore"):
            lat = lat.astype(np.float16)
        if not np.isfinite(lat).all():
            raise ValueError("latents must be finite in float16")
        m = int(keys.shape[0])
        if ids is None:
            given = [self._new_id() for _ in range(m)]
        else:
            given = [int(i) for i in ids]
            if len(given) != m or given != sorted(set(given)) or (given and (given[0] < self._next_id
                                                                           or given[0] <= self._bulk_ids_max)):
                raise ValueError("explicit ids must be ascending, unique, at or above the memory's next id and above "
                                 "every id an earlier call gave")
            if given:
                self._bulk_ids_max = given[-1]
                self._reserve_ids(given)
        t = self.now if now is None else int(now)
        metas = [_Meta(entry_id=i, t_first=t, exposures=[t], source=str(source),
                       stored_exposures=1 if which is self.slow else 0) for i in given]
        if self.K is None and m:
            self.K, self.d_lat = int(lat.shape[1]), int(lat.shape[2])
        which.extend(keys, lat, metas)
        self.counts["bulk_added"] += m
        return given

    # ----- the clock -------------------------------------------------------------------------------

    def _tick(self, now: int | None) -> int:
        """``now=None`` advances the memory's own clock by one; an explicit ``now`` sets it.

        The clock cannot run backwards: an age would go negative and the activation of every
        entry written after ``now`` would stop being a real number."""
        if now is None:
            self.now += 1
        else:
            now = int(now)
            if now < self.now:
                raise ValueError(f"the clock cannot run backwards: now={now} after {self.now}")
            self.now = now
        return self.now

    # ----- wall-clock marks (row A52 slice 1) ------------------------------------------------------

    def mark_wall(self, when: float) -> None:
        """Record that the next tick happens at ``when`` (unix seconds). A mark for a tick that has not yet
        been taken replaces the one before it, so a turn that ticks nothing leaves no mark of its own and a turn
        that ticks leaves one. The clock does not move: a mark dates ticks and never makes one."""
        tick, when = self.now + 1, float(when)
        if not math.isfinite(when):
            raise ValueError(f"a wall-clock mark is a finite number of seconds, got {when!r}")
        if self._wall and self._wall[-1][0] == tick:
            self._wall[-1][1] = when
        else:
            self._wall.append([tick, when])

    @property
    def wall_marks(self) -> list[list]:
        """The marks as ``[tick, unix]`` pairs, ticks ascending, as a copy."""
        return [list(m) for m in self._wall]

    def wall_at(self, tick: int) -> float | None:
        """When ``tick`` happened (unix seconds): the latest mark at or before it, found by bisection; None for a
        tick before the first mark (before dates were kept)."""
        i = bisect.bisect_right([t for t, _ in self._wall], int(tick)) - 1
        return None if i < 0 else float(self._wall[i][1])

    def dates(self, entry_id: int) -> tuple[float | None, float | None] | None:
        """An entry's first and last dates (`wall_at` of its ``t_first`` and ``t_last``); None when the id no
        longer resolves."""
        found = self._find(int(entry_id))
        if found is None:
            return None
        meta = found[3]
        return self.wall_at(meta.t_first), self.wall_at(meta.t_last)

    # ----- inputs ----------------------------------------------------------------------------------

    def _unit(self, key: np.ndarray) -> np.ndarray:
        k = np.asarray(key, dtype=np.float32).reshape(-1)
        if k.shape[0] != self.d_key:
            raise ValueError(f"expected a key of width {self.d_key}, got {k.shape[0]}")
        norm = float(np.linalg.norm(k))
        if not math.isfinite(norm) or norm < 1e-12:
            raise ValueError("a key needs a direction: got a zero or non-finite vector")
        return k / norm

    def _as_latents(self, latents: np.ndarray) -> np.ndarray:
        lat = np.asarray(latents)
        if lat.ndim != 2:
            raise ValueError(f"latents must be [K, d_lat], got shape {lat.shape}")
        if self.K is not None and lat.shape != (self.K, self.d_lat):
            raise ValueError(f"this memory holds latents of shape {(self.K, self.d_lat)}, got {lat.shape}")
        with np.errstate(over="ignore"):  # an overflow becomes inf, which the next line refuses by name
            lat = lat.astype(np.float16)
        if not np.isfinite(lat).all():
            raise ValueError("latents must be finite in float16")
        return lat

    def _new_id(self) -> int:
        """The counter's next id, stepping over every range ``bulk_add`` was handed explicitly:
        without the step, ``bulk_add(ids=[5])`` on a fresh memory and six observes would give two
        live entries id 5. The ranges are ascending, so one pass in order skips them all, and a
        range the counter has passed is dropped (``_bulk_ids_max`` still refuses its reuse)."""
        i = self._next_id
        while self._bulk_id_ranges and self._bulk_id_ranges[0][1] < i:
            self._bulk_id_ranges.pop(0)
        for lo, hi in self._bulk_id_ranges:
            if lo <= i <= hi:
                i = hi + 1
        self._next_id = i + 1
        return i

    def _reserve_ids(self, given: list[int]) -> None:
        """Record explicit ids as ranges ``_new_id`` steps over: contiguous runs merged, so the
        bench's hundred thousand filler ids, handed 64 at a time, are one range and not 1,563."""
        for i in given:
            if self._bulk_id_ranges and self._bulk_id_ranges[-1][1] + 1 == i:
                self._bulk_id_ranges[-1][1] = i
            else:
                self._bulk_id_ranges.append([i, i])

    # ----- waking: the write gate ------------------------------------------------------------------

    def observe(
        self, enc: Encoded, *, now: int | None = None, source: str = "told", debug_text: str | None = None,
        kept_text: str | None = None, told_text: str | None = None
    ) -> WriteResult:
        """See one input and say what was done with it.

        ``surprise`` is 1 minus the cosine to the nearest key in *either* store, and 1.0 for a
        memory that holds nothing. It is reported whatever the action, the rejection included.

        ``kept_text`` (decision 36, row A42 v2; None everywhere else) is the input's words, kept with
        the entry whatever ``keep_debug_text`` says: a pasted line. A repeat given words relabels the
        entry it strengthens with them and its ``source`` (the same statement, now known word for
        word); a change replaces them as it replaces the content. With it None every rule is what it
        was, byte for byte.

        ``told_text`` (decision 38; None everywhere else) is the sentence ``enc.latents`` were encoded
        from, kept as the entry's archive, which no route reads (`_Meta.told_text`). It goes with the
        content this write makes -- a new entry, a change in place, the new entry beside a consolidated
        one -- and not with a repeat: a repeat keeps the stored latents, so the archive keeps the
        sentence they came from. A change made with it None leaves the entry no archive, as its old
        sentence no longer says what the entry holds. With it None everywhere every rule is what it
        was, byte for byte.
        """
        key = self._unit(enc.key)
        latents = self._as_latents(enc.latents)
        # Time passes whether or not anything is learned, as in `TwoStageLearner.observe`, which
        # sets its clock before it asks the gate. The clock is not memory content.
        t = self._tick(now)
        cfg = self.config
        worth = None if self.worth is None else float(np.asarray(self.worth.predict(key[None, :])).reshape(-1)[0])
        f_row, f_sim = self.fast.nearest(key)
        s_row, s_sim = self.slow.nearest(key)
        nearest = max(f_sim, s_sim)
        surprise = 1.0 if nearest == -math.inf else min(2.0, max(0.0, 1.0 - nearest))
        self.counts["observed"] += 1

        # Rule 1, the worth gate. A rejected input changes NOTHING. `TwoStageLearner.observe`
        # still appends an exposure when the rejected event repeats a stored entry, and sleep
        # counts exposures, so there a gate that turns a restatement away rehearses it anyway
        # and a false belief rejected three times out of four was consolidated regardless
        # (`docs/plan/failure-points.md` **C4**). That register entry also records why the line
        # could not simply be deleted there: `SurpriseGate` scores every repeat as a rejection, so
        # without it nothing would reach ``min_count``. This gate reads the key alone, so a
        # repeat of an admitted statement is admitted again and the rehearsal line has no job.
        if worth is not None and worth < cfg.worth_reject:
            self.counts["rejected"] += 1
            return WriteResult("rejected", None, surprise, worth)

        text = debug_text if cfg.keep_debug_text else None
        if str(source).startswith(PASTE_PREFIX):
            # Row A42 v2: a line of a paste is never filed at another line of the same paste -- two rows
            # of one table are two facts, however near their keys -- so the address is looked for among
            # the other entries alone, and with none near enough the line is stored as its own entry.
            f_row, f_sim = self.fast.nearest(key, apart=source)
            s_row, s_sim = self.slow.nearest(key, apart=source)
        store, row = self._same_address(f_row, f_sim, s_row, s_sim)
        if store is not None:
            meta = store.meta[row]
            if meta.retired:
                # Told again at a retired address, as a repeat or as a change: the newest thing
                # said about it, so it is live again (row A14 T2). Never reached before a retire.
                meta.retired = False
                store.n_retired -= 1
                self.counts["revived"] += 1
            if content_sim(store.fetch(row), latents) >= cfg.dup_content_sim:
                # Rule 2, a repeat: strengthened, not learned. The exposure is the whole effect;
                # for a consolidated entry it is rehearsal and is not evidence for anything new.
                # The told archive stays as it is: the latents it was encoded into are unchanged.
                meta.exposures.append(t)
                if kept_text is not None:
                    # Decision 36: a pasted line repeating a stored statement is that statement in
                    # the user's own words, so the entry keeps them and belongs to the paste.
                    meta.kept_text, meta.source = kept_text, source
                self.counts["strengthened"] += 1
                return WriteResult("strengthened", meta.entry_id, surprise, worth)
            self.counts["updated"] += 1
            if store is self.fast:
                # Rule 3, a change to something still in the buffer: `twostage`'s rule exactly.
                # Overwrite in place and keep the exposure history, which counts sightings of the
                # *address*. The key is replaced with the content so an entry stays one
                # ``Encoded``; on a symbolic stream the two keys are the same vector.
                store.keys[row] = key
                store.write(row, latents)
                meta.exposures.append(t)
                meta.worth, meta.source, meta.debug_text = worth, source, text
                meta.kept_text = kept_text
                meta.told_text = told_text
                # The id survives and its content does not, so every composite built out of that
                # content is now a stale fact with a live date. Dropping them here is the write-
                # time half of the same rule supersession takes at sleep; ``store.keep`` inside
                # renumbers rows, which is why nothing below this line reads ``row``.
                self.counts["composites_dropped_updated"] += self._drop_composites_of({meta.entry_id})
                return WriteResult("updated", meta.entry_id, surprise, worth)
            # Rule 3 against a *consolidated* entry. The slow store is not touched: the change is
            # written into the fast buffer, which is newer and wins at recall, and sleep settles
            # it. The new entry keeps the address's exposure history and marks all of it spent
            # (`twostage.Entry.stored_exposures`), which is the two-stage design's only defence
            # against noise: without the mark the old history would count again, the entry would
            # arrive at the next sleep already past ``min_count``, and a single contradicting
            # event would rewrite a consolidated fact with no recurrence behind it. Retrieval use
            # is spent in the same way, so ``recalled`` starts again from zero.
            meta = _Meta(
                entry_id=self._new_id(),
                t_first=meta.t_first,
                exposures=[*meta.exposures, t],
                source=source,
                stored_exposures=len(meta.exposures),
                worth=worth,
                debug_text=text,
                kept_text=kept_text,
                told_text=told_text,
            )
            action = "updated"
        else:
            # Rule 4: new. Stage 1 is deliberately permissive; noise gets in and fades.
            meta = _Meta(entry_id=self._new_id(), t_first=t, exposures=[t], source=source, worth=worth, debug_text=text,
                         kept_text=kept_text, told_text=told_text)
            action = "stored"
            self.counts["stored"] += 1
        if self.K is None:
            self.K, self.d_lat = int(latents.shape[0]), int(latents.shape[1])
        self.fast.add(key, latents, meta)
        self._new_since_sleep += 1
        if cfg.auto_sleep and self._new_since_sleep >= cfg.capacity:
            # `twostage`'s compaction trigger, at the tick of the event that filled the buffer.
            self._sleep(t)
        return WriteResult(action, meta.entry_id, surprise, worth)

    def _same_address(self, f_row: int, f_sim: float, s_row: int, s_sim: float) -> tuple[_Store | None, int]:
        """Which stored entry, if any, this input is filed under.

        The nearer store wins, and the fast buffer wins a tie. The tie is the ordinary case and
        not a corner: once a change to a consolidated fact has been written into the buffer, the
        buffer and the slow store hold the same address, and the next restatement has to land on
        the buffer's copy -- which is newer, and is the one collecting the fresh exposures that
        will let it supersede the other."""
        dup = self.config.dup_key_sim
        if f_sim >= dup and (s_sim < dup or f_sim >= s_sim - _TIE):
            return self.fast, f_row
        if s_sim >= dup:
            return self.slow, s_row
        return None, -1

    # ----- recall ----------------------------------------------------------------------------------

    def recall(
        self, key: np.ndarray, *, k: int = 4, min_sim: float | None = None, slow_only: bool = False,
        touch: bool = True, inferred: bool | None = None
    ) -> list[Recall]:
        """The ``k`` nearest entries over both stores (or the slow store alone), most similar first.

        Nothing is suppressed across stores. When a topic lives in both -- a consolidated fact
        and a newer statement about it still in the buffer -- both come back, each with its
        ``t_last``; the caller orders by it and the reader resolves recency. `twostage` answers
        from the buffer and never consults the slow store in that case, which needs a key that
        is invariant to the value and free English does not give one. An exact tie in similarity
        is broken toward the fast buffer, so ``k=1`` on such a topic returns the newer copy.

        ``touch`` counts a returned entry as used, which is the third consolidation route. It
        does not add an exposure: being asked about something is not being told it again.
        ``slow_only`` never reads the buffer and, like any instrument, should be called with
        ``touch=False`` by a harness that does not want to move what it measures.

        ``inferred`` selects by provenance **before ``k`` and the floor are applied**: None is
        everything, as every caller had it before row A11; False the told entries alone; True the
        composites alone. It is what lets `system.Mind.look` give a composite a slot of its own
        instead of a share of the told entries' ``k`` -- measured on 2026-09-19, composites
        competing for that ``k`` took it, and support recall of the told entry fell 0.943 to
        0.689 (`docs/log/mind-eval-compose.md`).
        """
        q = self._unit(key)
        floor = self.config.recall_min_sim if min_sim is None else float(min_sim)
        stores = [self.slow] if slow_only else [self.fast, self.slow]
        self._n_recalls += 1
        sims = np.concatenate([store.sims(q) for store in stores])
        if k < 1 or sims.size == 0:
            return []
        if inferred is not None:
            # -inf and not a filtered index array, so that ``k`` counts only what the filter
            # left: an excluded row cannot be the k-th largest, and cannot clear the floor.
            mine = np.concatenate([np.array([m.parents is not None for m in store.meta], dtype=bool)
                                   for store in stores])
            sims = np.where(mine if inferred else ~mine, sims, -np.inf)
        masked = any(store.n_retired for store in stores)
        if masked:
            # A retired entry is never recalled (row A14 T2), by the same -inf, so ``k`` is filled
            # from the live ones. Skipped on a memory that never retired, which reads as before.
            gone = np.concatenate([np.array([m.retired for m in store.meta], dtype=bool) for store in stores])
            sims = np.where(gone, -np.inf, sims)
        if k < sims.size:
            # One partition for the k-th largest cosine, then ties at it in row order, so the
            # result does not depend on how the partition happened to arrange equal values.
            kth = np.partition(sims, sims.size - k)[sims.size - k]
            above = np.flatnonzero(sims > kth)
            top = np.concatenate([above, np.flatnonzero(sims == kth)[: k - above.size]])
        else:
            top = np.arange(sims.size)
        top = top[sims[top] >= floor]
        if masked:  # even under a floor of -inf
            top = top[np.isfinite(sims[top])]
        top = top[np.lexsort((top, -sims[top]))]
        chosen = []
        for i in top:
            store, row = stores[0], int(i)
            if row >= len(store):
                store, row = stores[-1], row - len(stores[0])
            chosen.append((i, store, row))
        # Every row of this recall, in every store, is advised before any is copied, so on the
        # mmap tier their page-ins are in flight together (row A32; `residence.MmapPayload`).
        wanted = {id(s): (s, [row for _, t, row in chosen if t is s]) for _, s, _ in chosen}
        for s, rows in wanted.values():
            s.advise(rows)
        fetched = {(id(s), row): z for s, rows in wanted.values()
                   for row, z in zip(rows, s.fetch_many(rows, advise=False))}
        out: list[Recall] = []
        for i, store, row in chosen:
            meta = store.meta[row]
            if touch:
                meta.recalled += 1
            out.append(
                Recall(
                    entry_id=meta.entry_id,
                    sim=float(sims[i]),
                    store="fast" if store is self.fast else "slow",
                    latents=fetched[(id(store), row)],
                    t_first=meta.t_first,
                    t_last=meta.t_last,
                    debug_text=meta.debug_text if self.config.keep_debug_text else None,
                    inferred=meta.parents is not None,
                )
            )
        return out

    # ----- sleep -----------------------------------------------------------------------------------

    def sleep(self, *, now: int | None = None) -> SleepReport:
        """Consolidate, supersede, merge, evict. See ``_sleep`` for the rules."""
        return self._sleep(self._tick(now))

    def _fresh_exposures(self, meta: _Meta) -> int:
        """Sightings the entry has to show for its *current* content (`sleep.fresh_exposures`)."""
        return len(meta.exposures) - meta.stored_exposures

    def _parents_consolidated(self, meta: _Meta) -> bool:
        """Are both of an inferred entry's parents live in the slow store?

        A scan of the slow metadata, like ``entry`` and ``key``: an id is not a row. It is paid
        once per inferred buffer entry per sleep, and composites are capped per sleep
        (``compose_max``), so it is bounded by the same number that bounds the reader calls.
        """
        if meta.parents is None:
            return False
        return set(meta.parents) <= {m.entry_id for m in self.slow.meta}

    def _route(self, meta: _Meta) -> str | None:
        """Why this buffer entry is consolidated now, or None. Three routes, first one that holds.

        *Recurrence* is `twostage`'s rule and the only one the legacy stream exercises. *Worth*
        is the trained gate's own confidence, read from the score the entry was written with.
        *Recall* is retrieval use. The last two exist because a fact worth keeping is often said
        once (`docs/plan/endgame.md`); each is also a way in for noise that recurrence does not
        offer, which is why `scripts/run_mind_stream.py` prices the recall route separately.

        An entry with **provenance** -- a composite the system inferred from two of its own
        entries (row A11) -- takes none of those three. Its one route is that both its parents
        are in the slow store: the system may keep a conclusion once it has kept the evidence,
        and not before. That is the 2026-09-03 design consequence 1 made into a rule, and it
        closes the recall route in particular, which would otherwise let a composite that was
        merely *asked about* become long-term memory on its own say-so.
        """
        cfg = self.config
        if meta.retired:
            # A retired entry is not kept: it fades in the buffer like anything nobody repeats,
            # and it can never supersede or merge over a live slow entry on its way in.
            return None
        if meta.parents is not None:
            return "parents" if self._parents_consolidated(meta) else None
        if self._fresh_exposures(meta) >= cfg.min_count:
            return "recurrence"
        if meta.worth is not None and meta.worth >= cfg.worth_consolidate:
            return "worth"
        if cfg.consolidate_on_recall and meta.recalled >= 1:
            return "recall"
        return None

    def _activation(self, meta: _Meta, now: int) -> float:
        """ACT-R base-level activation, ``ln(strength * sum((now - t + 1) ** -decay))``.

        Summed over the exposures that are evidence for the current content. For every entry
        but one kind that is all of them. The exception is a change to a consolidated fact,
        which carries the address's spent history: counting that here would keep a single
        unconfirmed contradiction alive in the buffer, outranking the consolidated fact at
        recall, for as long as the *old* fact had been rehearsed. It fades like anything else
        seen once, which is what `twostage` does by starting such an entry from nothing.
        """
        decay = self.config.decay
        trace = meta.strength * sum((now - t + 1.0) ** -decay for t in meta.exposures[meta.stored_exposures :])
        return math.log(trace) if trace > 0 else -math.inf

    def _sleep(self, t: int) -> SleepReport:
        cfg = self.config
        report = SleepReport()
        detail = {
            "now": t,
            "consolidated_ids": [],
            "consolidated_routes": [],  # parallel to ``consolidated_ids``
            # Exclusive: each consolidated entry is booked to the first route it satisfied, in
            # the order recurrence, worth, recall. So ``recall`` counts what *only* retrieval
            # use let in, which is the number needed to price that route.
            "routes": {"recurrence": 0, "worth": 0, "recall": 0},
            "superseded": [],  # [old slow id, id that replaced it]
            "merged": [],      # [surviving id, id folded into it]
            "evicted_ids": [],
            # What the three of those did to the conclusions drawn from them (row A11). Always
            # present, and zero on a memory that holds no composites.
            "composites_reparented": 0,
            "composites_dropped_duplicate": 0,
            "composites_dropped_superseded": 0,
            "composites_dropped_evicted": 0,
        }
        fast = self.fast
        leaving = np.zeros(len(fast), dtype=bool)
        # Oldest change first, so that when two buffer entries on one topic are consolidated in
        # the same sleep the later statement is the one left standing. Inferred entries are
        # judged after all the observed ones, whatever their clock: a composite's route is that
        # both its parents are in the slow store, and a parent this very sleep consolidates has
        # to count.
        order = sorted(range(len(fast)), key=lambda r: (fast.meta[r].t_last, r))
        for row in [r for r in order if fast.meta[r].parents is None] + [r for r in order if fast.meta[r].parents is not None]:
            meta = fast.meta[row]
            route = self._route(meta)
            if route is None:
                continue
            leaving[row] = True
            detail["routes"][route] = detail["routes"].get(route, 0) + 1
            detail["consolidated_ids"].append(meta.entry_id)
            detail["consolidated_routes"].append(route)
            report.consolidated += 1
            # The stored bytes move as they are (row A32's bytes lever): a quantised row is
            # decoded only for the twin check's comparison and is never encoded a second time.
            stored = fast.fetch_stored(row)
            self._consolidate(fast.keys[row].copy(), fast.payload.decode(stored), meta, report, detail, stored=stored)
        # Eviction judges what is left: everything still in the buffer is unconsolidated.
        for row, meta in enumerate(fast.meta):
            if not leaving[row] and self._activation(meta, t) < cfg.evict_below:
                leaving[row] = True
                report.evicted += 1
                detail["evicted_ids"].append(meta.entry_id)
        fast.keep(~leaving)
        # A composite outlives its parents' *ids*, never their content, so the three things this
        # sleep did to content are followed through to the conclusions drawn from it. After the
        # loops, not inside them: every cascade may drop rows in either store, and the loops
        # above index the fast buffer by row. A merge is a re-parenting and the other two are
        # deletions, which is the difference between two entries that agreed and one entry that
        # stopped saying what it said. Measured on 2026-09-19: a composite carrying a superseded
        # value is dated by its newer parent and outlived the supersession, and the stale-answer
        # rate went 0.183 -> 0.300 (`docs/log/mind-eval-compose.md`).
        moved, twinned = self._reparent_composites(detail["merged"])
        detail["composites_reparented"], detail["composites_dropped_duplicate"] = moved, twinned
        detail["composites_dropped_superseded"] = self._drop_composites_of({old for old, _ in detail["superseded"]})
        detail["composites_dropped_evicted"] = self._drop_composites_of(set(detail["evicted_ids"]))
        for name in ("composites_reparented", "composites_dropped_duplicate",
                     "composites_dropped_superseded", "composites_dropped_evicted"):
            self.counts[name] += detail[name]
        report.kept = len(fast)
        report.detail = detail
        self._new_since_sleep = 0
        self.n_sleeps += 1
        self.counts["consolidated"] += report.consolidated
        self.counts["superseded"] += report.superseded
        self.counts["merged"] += report.merged
        self.counts["evicted"] += report.evicted
        self.last_sleep = report
        return report

    def _consolidate(self, key: np.ndarray, latents: np.ndarray, meta: _Meta, report: SleepReport, detail: dict,
                     *, stored: np.ndarray | None = None) -> None:
        """Move one entry into the slow store: supersede or append, then fold duplicates.

        ``stored`` is the entry's bytes as the fast buffer holds them, written into the slow
        store as they are; ``latents`` is what they decode to. A composite written straight here
        by ``observe_inferred`` has no stored form yet and is encoded.

        *Supersede.* If the nearest slow entry is the same topic (key cosine at or above
        ``topic_sim``) the newer content replaces it, row for row, and the old entry is gone.
        Only the nearest: a loose ``topic_sim`` is already the most destructive setting here, and
        letting one consolidation delete every neighbour inside it would square that.

        *Merge.* A slow entry at the same address (``dup_key_sim``) with agreeing content
        (``dup_content_sim``) is the same statement stored twice; the older id survives with the
        union of the exposures. The check is made against the rows this write could have
        duplicated rather than as a pass over all pairs: the write rule strengthens instead of
        duplicating, so a duplicate can only appear when a row is written, and an all-pairs
        pass is quadratic in a store meant to hold 100k entries. One matrix-vector product
        serves both checks.

        *The told archive* (decision 38) moves with the entry's metadata and needs no line here. A
        superseded entry's sentence goes with its row, which the newer entry's content and sentence
        replace. A merge keeps the survivor's sentence alone, and not the list of the twins' sentences:
        the survivor keeps its own latents, and the archive is the sentence those latents were encoded
        from. A twin's latents are dropped here, and its sentence goes with them, as its exposures are
        folded in. The list would hold words the memory no longer holds content for, and would grow
        with every restatement. Worse, a re-encode could not tell which sentence the content came from,
        so it would lose the one check the archive has: re-encoded with the encoder that wrote it, every
        archived sentence gives back its entry's stored latents bit for bit.

        Every exposure the entry has is spent by this write (``stored_exposures``).

        *A pasted entry and its own paste do neither* (row A42 v2): the rows of the slow store written by
        the same paste are left out of both checks, as two lines of one document are two facts. Against
        every other entry -- another paste's, a told one -- it supersedes and merges as any entry does.

        *An inferred entry does neither.* A composite is appended beside what is already there
        and never supersedes or merges: its own key sits between its two parents' and is often
        within ``topic_sim`` of one of them, so the ordinary rule would have a conclusion delete
        the evidence it names -- leaving the composite pointing at a parent id that no longer
        resolves, and A1 quietly losing told facts to their own paraphrases. What keeps the slow
        store from filling with near-duplicates instead is the ``dup_key_sim`` check in
        ``observe_inferred``, which refuses to write a composite that is already an address here.
        """
        cfg, slow = self.config, self.slow
        meta.stored_exposures = len(meta.exposures)
        if meta.parents is not None:
            slow.add(key, latents, meta, stored=stored)
            return
        sims = slow.sims(key)
        # Row A42 v2: a pasted entry neither supersedes nor merges with an entry of its own paste, so
        # those rows are out of both checks; every other entry is judged as it always was.
        own = slow.of_source(meta.source) if str(meta.source).startswith(PASTE_PREFIX) else None
        near = sims if own is None or not own.any() else np.where(own, -np.inf, sims)
        row = int(np.argmax(near)) if near.size else -1
        if row >= 0 and near[row] >= cfg.topic_sim:
            detail["superseded"].append([slow.meta[row].entry_id, meta.entry_id])
            report.superseded += 1
            slow.replace(row, key, latents, meta, stored=stored)
            written = row
        else:
            written = slow.add(key, latents, meta, stored=stored)
        twins = [
            int(r)
            for r in np.flatnonzero(near >= cfg.dup_key_sim)
            if r != written and content_sim(slow.fetch(r), latents) >= cfg.dup_content_sim
        ]
        if not twins:
            return
        group = [written, *twins]
        survivor = min(group, key=lambda r: slow.meta[r].entry_id)
        kept = slow.meta[survivor]
        mask = np.ones(len(slow), dtype=bool)
        for r in group:
            if r == survivor:
                continue
            other = slow.meta[r]
            # A multiset union: a history inherited from the other entry is not counted twice,
            # and two exposures in one tick of one entry are not collapsed into one.
            kept.exposures = sorted((Counter(kept.exposures) | Counter(other.exposures)).elements())
            kept.t_first = min(kept.t_first, other.t_first)
            kept.recalled += other.recalled
            kept.strength = max(kept.strength, other.strength)
            if other.worth is not None:
                kept.worth = other.worth if kept.worth is None else max(kept.worth, other.worth)
            # Twins say the same thing: if either is live the statement is (row A14 T2).
            kept.retired = kept.retired and other.retired
            if kept.kept_text is None and other.kept_text is not None:
                # ...and if either was kept word for word, so is the statement (decision 36).
                kept.kept_text, kept.source = other.kept_text, other.source
            detail["merged"].append([kept.entry_id, other.entry_id])
            report.merged += 1
            mask[r] = False
        kept.stored_exposures = len(kept.exposures)
        slow.keep(mask)

    # ----- composing at sleep (row A11) ------------------------------------------------------------

    def compose_candidates(self, *, k: int | None = None, min_sim: float | None = None,
                           max_pairs: int | None = None, since: int | None = None) -> list[tuple[int, int]]:
        """The pairs of entries sleep should try to compose, as ``(a_id, b_id)``, ordered.

        Each entry **new since the last call** is replayed with its ``compose_k`` nearest
        neighbours in key space above ``compose_min_sim``, in either store. That is the numpy
        half of row A11; the reconstruction, the joining and the re-encoding that turn one pair
        into one composite are `system.Mind.sleep`'s, because they need the reader and the
        encoder and nothing in this module may import torch.

        Three things are refused here rather than downstream. An **inferred entry is never a
        parent**, in either position: a conclusion is not evidence for another conclusion, and a
        chain of them is exactly the confident wrong world design consequence 1 warns about. A
        pair already carried by a live composite is skipped, **in either order**, which is what
        makes ``(A, B)`` and ``(B, A)`` one pair and not two. And the whole call is capped at
        ``compose_max``, because every pair it returns costs the caller two reconstructions and
        an encode.

        Calling this **marks** the memory as replayed up to the current clock, so two sleeps in a
        row do not compose the same entry twice; ``since`` overrides the mark for a caller that
        wants a particular window (a test, or a rebuild). An entry written in the same tick as
        the previous mark is not fresh, which costs at most the entries of one tick and is the
        price of keeping the bookkeeping to a single integer that saves and loads.
        """
        cfg = self.config
        width = cfg.compose_k if k is None else int(k)
        floor = cfg.compose_min_sim if min_sim is None else float(min_sim)
        cap = cfg.compose_max if max_pairs is None else int(max_pairs)
        start = self._composed_through if since is None else int(since)
        self._composed_through = self.now
        if width < 1 or cap < 1:
            return []
        rows = [(m.entry_id, m.t_first, store.keys[i])
                for store in (self.fast, self.slow)
                for i, m in enumerate(store.meta) if m.parents is None and not m.retired]
        if len(rows) < 2:
            return []
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        keys = np.stack([r[2] for r in rows]).astype(np.float32)
        # Oldest first, then by id: which pairs survive the cap must not depend on store layout.
        fresh = sorted((j for j, r in enumerate(rows) if r[1] > start), key=lambda j: (rows[j][1], rows[j][0]))
        seen = {frozenset(m.parents) for store in (self.fast, self.slow) for m in store.meta if m.parents is not None}
        out: list[tuple[int, int]] = []
        for j in fresh:
            sims = keys @ keys[j]
            sims[j] = -np.inf
            take = min(width, sims.size - 1)
            top = np.argpartition(-sims, take - 1)[:take] if take < sims.size else np.arange(sims.size)
            for i in top[np.lexsort((top, -sims[top]))]:
                if sims[i] < floor:
                    break
                pair = frozenset((int(ids[j]), int(ids[i])))
                if pair in seen:
                    continue
                seen.add(pair)
                out.append((int(ids[j]), int(ids[i])))
                if len(out) >= cap:
                    return out
        return out

    def observe_inferred(self, enc: Encoded, parents, *, strength: float | None = None) -> WriteResult:
        """Write one composite: what the system concluded from two of its own entries.

        Not an observation, and this is not ``observe``. The write gate is not asked -- a worth
        score is about a *line somebody said*, and nothing was said here. The clock does not
        advance, because no time passed outside; the composite is dated by the newer of the two
        entries it joins, so it can never outrank a genuinely newer told fact when the reader
        resolves a changed fact by recency. It does not count toward the buffer's sleep trigger,
        because it is written *by* a sleep and a sleep inside a sleep is a loop.

        The one thing it shares with ``observe`` is the duplicate radius: a composite whose key
        is already an address here (``dup_key_sim``, in either store) is **not written at all**,
        and comes back as ``rejected`` -- the one action in `types.WriteResult` that means
        nothing changed. That is the dedup that keeps a composite from shadowing the very parent
        it was made from.

        If both parents are already in the slow store the composite is consolidated in this same
        sleep (its ``_route`` is satisfied the moment it exists); otherwise it waits in the
        buffer, where it fades at ``compose_strength`` and is judged again at the next sleep.
        """
        parents = tuple(int(p) for p in parents)
        if len(parents) != 2 or parents[0] == parents[1]:
            raise ValueError(f"a composite has two distinct parents, got {parents!r}")
        key = self._unit(enc.key)
        latents = self._as_latents(enc.latents)
        cfg = self.config
        _, f_sim = self.fast.nearest(key)
        _, s_sim = self.slow.nearest(key)
        nearest = max(f_sim, s_sim)
        surprise = 1.0 if nearest == -math.inf else min(2.0, max(0.0, 1.0 - nearest))
        if nearest >= cfg.dup_key_sim:
            self.counts["compose_duplicate"] += 1
            return WriteResult("rejected", None, surprise, None)
        ticks = [row["t_last"] for row in (self.entry(p) for p in parents) if row is not None]
        t = max(ticks) if ticks else self.now
        weight = float(cfg.compose_strength if strength is None else strength)
        if not 0.0 < weight <= 1.0:
            raise ValueError(f"a composite's strength must be in (0, 1], got {weight}")
        meta = _Meta(entry_id=self._new_id(), t_first=t, exposures=[t], source="inferred", parents=parents,
                     strength=weight)
        if self.K is None:
            self.K, self.d_lat = int(latents.shape[0]), int(latents.shape[1])
        self.counts["composed"] += 1
        if self._parents_consolidated(meta):
            # Booked into the sleep that is writing it, so ``Mind.sleep``'s report counts every
            # entry that reached the slow store during it, composites included.
            report = self.last_sleep if self.last_sleep is not None else SleepReport()
            detail = report.detail
            self._consolidate(key, latents, meta, report, detail)
            report.consolidated += 1
            self.counts["consolidated"] += 1
            detail.setdefault("consolidated_ids", []).append(meta.entry_id)
            detail.setdefault("consolidated_routes", []).append("parents")
            routes = detail.setdefault("routes", {})
            routes["parents"] = routes.get("parents", 0) + 1
        else:
            self.fast.add(key, latents, meta)
        return WriteResult("stored", meta.entry_id, surprise, None)

    def _drop_composites_of(self, ids: set[int]) -> int:
        """Delete every live composite built on one of ``ids``, and return how many fell.

        The one rule behind four call sites: **a composite never outlives the content it was
        built from**. A composite is a sentence the reader made out of its parents' latents, so
        the moment a parent's content stops being what it was -- superseded at sleep, rewritten
        in place by the write rule, evicted from the buffer, forgotten on request -- the
        composite is a fact the memory no longer holds, still answerable under another id and
        with a date newer than the correction. Measured once at 0.183 -> 0.300 stale answers
        (`docs/log/mind-eval-compose.md`).

        Applied until nothing more falls, so a composite of a composite -- which
        ``compose_candidates`` does not make, and a future rule might -- cannot outlive its
        evidence either. ``ids`` themselves are not touched: the caller has already done what it
        was doing to them, and the ``updated`` write keeps its entry.
        """
        if not ids:
            return 0
        gone, dropped = set(int(i) for i in ids), 0
        while True:
            fell = 0
            for store in (self.fast, self.slow):
                mask = np.ones(len(store), dtype=bool)
                for row, meta in enumerate(store.meta):
                    if meta.parents is not None and gone & set(meta.parents):
                        mask[row] = False
                        gone.add(meta.entry_id)
                        fell += 1
                if not mask.all():
                    store.keep(mask)
            dropped += fell
            if fell == 0:
                return dropped

    def _reparent_composites(self, merged: list) -> tuple[int, int]:
        """Move the composites of a merged-away twin onto the entry that survived it.

        The one case where a parent's id dies and its content does not: a merge folds two slow
        entries that were found to be the same statement (``dup_key_sim`` *and*
        ``dup_content_sim``), so a composite built from the one that went is still true of the
        one that stayed, and deleting it would throw away a conclusion because the memory tidied
        itself. Two of them are deleted anyway, and both are the composite having stopped being
        a composite of two things: one whose parents have just become the same entry, and one
        whose pair a live composite already carries -- the later of the two goes, which is the
        same choice ``compose_candidates`` makes when it refuses a pair it has already composed.

        Returns ``(re-parented, deleted)``. ``merged`` is `SleepReport`'s own list of
        ``[surviving id, id folded into it]``, so a chain of merges in one sleep is followed.
        """
        if not merged:
            return 0, 0
        survivor_of = {int(other): int(kept) for kept, other in merged}

        def final(entry_id: int) -> int:
            seen = set()
            while entry_id in survivor_of and entry_id not in seen:
                seen.add(entry_id)
                entry_id = survivor_of[entry_id]
            return entry_id

        # Ascending id, so that when two composites end up on one pair the earlier one is the
        # one that stays and what is deleted does not depend on store layout.
        rows = sorted((m for store in (self.fast, self.slow) for m in store.meta if m.parents is not None),
                      key=lambda m: m.entry_id)
        moved: set[int] = set()
        for meta in rows:
            parents = tuple(final(p) for p in meta.parents)
            if parents != meta.parents:
                meta.parents = parents
                moved.add(meta.entry_id)
        gone: set[int] = set()
        carried: dict[frozenset, int] = {}
        for meta in rows:
            pair = frozenset(meta.parents)
            if len(pair) < 2:
                gone.add(meta.entry_id)
                continue
            first = carried.setdefault(pair, meta.entry_id)
            if first != meta.entry_id and (meta.entry_id in moved or first in moved):
                gone.add(meta.entry_id)
        if gone:
            for store in (self.fast, self.slow):
                mask = np.array([m.entry_id not in gone for m in store.meta], dtype=bool)
                if len(mask) and not mask.all():
                    store.keep(mask)
        return len(moved), len(gone)

    # ----- forgetting on request -------------------------------------------------------------------

    def forget(self, entry_id: int) -> bool:
        """Delete one entry, and every composite inferred from it, from both stores.

        False if no live entry has that id. The cascade is ``_drop_composites_of``, which is
        what makes deletion honest: a composite is a sentence the system built out of its
        parents' content, so a parent that is forgotten and a composite that still says what it
        said is the same fact still in the memory under another id. ``n_forgotten`` counts every
        entry removed, not every call.
        """
        found = self._find(int(entry_id))
        if found is None:
            return False
        _, store, row, _ = found
        mask = np.ones(len(store), dtype=bool)
        mask[row] = False
        store.keep(mask)
        self.counts["forgotten"] += 1 + self._drop_composites_of({int(entry_id)})
        return True

    def retire(self, entry_id: int) -> bool:
        """Flag one told entry as superseded by something told after it (row A14 T2).

        Not a deletion: the entry keeps its row, its key and its content, so what was retired
        can be read back (``entry``) and a wrong retirement is visible. It stops being recalled,
        is never consolidated (``_route``), fades in the buffer like any entry nobody repeats,
        and comes back if it is told again at its address (``observe``). The composites built
        on it go, as they do for every other way a parent stops being what the reader reads
        (``_drop_composites_of``). False if no live, told, unretired entry has that id.
        """
        found = self._find(int(entry_id))
        if found is None:
            return False
        _, store, _, meta = found
        if meta.retired or meta.parents is not None:
            return False
        meta.retired = True
        store.n_retired += 1
        self.counts["retired"] += 1
        self.counts["composites_dropped_retired"] += self._drop_composites_of({int(entry_id)})
        return True

    def retire_candidates(self, key: np.ndarray, *, exclude=()) -> list[tuple[int, float]]:
        """Every live, told, unretired entry as ``(entry_id, key cosine to key)``, nearest first:
        what a correction may retire (row A14 T2). The subject filter is the caller's, which
        holds the strings; the memory holds none."""
        q = self._unit(key)
        skip = {int(i) for i in exclude}
        out = []
        for store in (self.fast, self.slow):
            if not store.meta:
                continue
            sims = store.sims(q)
            for row, meta in enumerate(store.meta):
                if meta.retired or meta.parents is not None or meta.entry_id in skip:
                    continue
                out.append((meta.entry_id, float(sims[row])))
        out.sort(key=lambda p: (-p[1], p[0]))
        return out

    # ----- looking inside --------------------------------------------------------------------------

    def _find(self, entry_id: int) -> tuple[str, _Store, int, _Meta] | None:
        """Where one live id is, or None. A scan of the metadata: an id is not a row and stays an
        id across consolidation, so there is no index to read."""
        for name, store in (("fast", self.fast), ("slow", self.slow)):
            for row, meta in enumerate(store.meta):
                if meta.entry_id == entry_id:
                    return name, store, row, meta
        return None

    def entry(self, entry_id: int) -> dict | None:
        """The scalars of one live entry, as a copy; None when the id no longer resolves."""
        found = self._find(entry_id)
        if found is None:
            return None
        name, store, _, meta = found
        return {
            "entry_id": meta.entry_id,
            "store": name,
            "t_first": meta.t_first,
            "t_last": meta.t_last,
            "exposures": list(meta.exposures),
            "stored_exposures": meta.stored_exposures,
            "strength": meta.strength,
            "source": meta.source,
            # The two entries a composite was inferred from (row A11), None for anything told.
            # What `Mind.explain` and `/why` print, and what makes a deletion cascade honest.
            "parents": None if meta.parents is None else list(meta.parents),
            "recalled": meta.recalled,
            "worth": meta.worth,
            # Retired by a later correction (row A14 T2): kept, never recalled.
            "retired": meta.retired,
            # What eviction reads, and only the buffer is evicted.
            "activation": self._activation(meta, self.now) if store is self.fast else None,
        }

    # ----- words kept on purpose (decision 36, row A42 v2) -----------------------------------------

    def provenance(self, ids) -> dict[int, tuple[str, str | None]]:
        """``{entry_id: (source, kept_text)}`` for each of ``ids`` that is live, in one pass over the
        metadata: what the chat route needs to tell a pasted entry from a told one and to show it.
        `Recall` carries neither (`types.py`), and a scan per id would be ``k`` scans."""
        want = {int(i) for i in ids}
        if not want:
            return {}
        return {m.entry_id: (m.source, m.kept_text) for store in (self.fast, self.slow) for m in store.meta
                if m.entry_id in want}

    def words(self, ids=None) -> dict[int, str | None]:
        """``{entry_id: words}`` for each of ``ids`` that is live (every live entry when ``ids`` is None), in one
        pass over the metadata: the told archive's sentence (decision 38, ``told_text``), else a pasted line's
        kept words (decision 36, ``kept_text``), else None -- an entry told before the archive, a repeat of one, a
        composite, a self entry.

        Decision 46 (row A54) is the one reader of this: a text-trained reader on the ask route is handed these
        words in place of the latents, and an entry with None gets the latent reader's reconstruction instead
        (`system.Mind._payloads`). Nothing here is a key, a gate input, a write or a sleep input; the archive
        follows its content exactly as before."""
        want = None if ids is None else {int(i) for i in ids}
        return {m.entry_id: (m.told_text if m.told_text is not None else m.kept_text)
                for store in (self.fast, self.slow) for m in store.meta if want is None or m.entry_id in want}

    def entries_from(self, source: str) -> list[tuple[int, str | None]]:
        """Every live entry whose ``source`` is ``source``, as ``(entry_id, kept_text)`` in id order:
        one paste's lines, in the order they were written (ids are issued in order)."""
        return sorted((m.entry_id, m.kept_text) for store in (self.fast, self.slow) for m in store.meta
                      if m.source == source)

    def has_source(self, prefix: str) -> bool:
        """Is any live entry's ``source`` one that starts with ``prefix``? A scan that stops at the
        first; what lets a caller skip a lookup on a memory that holds no paste at all."""
        return any(m.source.startswith(prefix) for store in (self.fast, self.slow) for m in store.meta)

    @property
    def n_inferred(self) -> int:
        """Live composites in both stores, in O(1) (`_Store.n_inferred`).

        The question `system.Mind.look` asks before it spends a recall on the reserved slot, once
        per question. ``stats`` counts the same thing by walking the metadata, so the two
        disagreeing is a bug in the bookkeeping and a test says so.
        """
        return self.fast.n_inferred + self.slow.n_inferred

    def key(self, entry_id: int) -> np.ndarray | None:
        """The stored unit key of one live entry, as a copy; None when the id no longer resolves.

        The address and not the content, which is why it is not a field of ``entry``: the only
        caller is `Mind`'s two-hop expansion, which recalls a second round *from* an entry's own
        key ("My sister is called Anna." is near "Anna lives in Lisbon." through the shared name),
        and it needs the vector recall compares against and nothing else. A copy, because a
        caller that could move a stored address could silently unfile every entry around it.

        A scan of the metadata, like ``entry``: an id is not a row and stays an id across
        consolidation, so there is no index to read. The expansion does at most
        ``k * expand_k`` of these per question, which is why it is priced for the told-facts
        world of tens to thousands of entries and not for the 100k store.
        """
        found = self._find(entry_id)
        return None if found is None else found[1].keys[found[2]].copy()

    def latents(self, entry_id: int) -> np.ndarray | None:
        """The stored ``[K, d_lat]`` content of one live entry, as a copy; None when the id no
        longer resolves.

        ``key`` finds an entry, this one says what it holds. The only caller is `Mind.sleep`'s
        composition (row A11), which hands the two parents' latents to the reader to reconstruct
        the sentences the composite is built from -- the system reading its own memory to itself.
        Everything else gets latents from ``recall``, which is the path that counts retrieval
        use; this one does not touch the entry, because replaying a memory in sleep is not the
        same as it having answered something.
        """
        found = self._find(entry_id)
        return None if found is None else found[1].fetch(found[2])

    def stats(self) -> dict:
        # Two numbers, because the stores preallocate: ``bytes_used`` is the rows that hold an
        # entry and is what the saved file weighs; ``bytes_allocated`` is the matrices as they
        # stand, which after ``_reserve``'s first 64-row block is 20 MiB for ten 360M entries and
        # says nothing about what is in the memory. One field reported both ways read as the
        # memory being 6x its size (`docs/log/2026-09-19.md`, A9).
        used = allocated = 0
        for store in (self.fast, self.slow):
            n = len(store)
            allocated += store.keys.nbytes + store.payload.nbytes
            used += store.keys[:n].nbytes + store.payload.bytes_used(n)
        out = {
            "encoder_id": self.encoder_id,
            "d_key": self.d_key,
            "K": self.K,
            "d_lat": self.d_lat,
            "now": self.now,
            "n_fast": len(self.fast),
            "n_slow": len(self.slow),
            # Inferred entries per store (row A11): what the system concluded on its own, and how
            # much of it survived a sleep. Zero everywhere while ``compose`` is off.
            "n_fast_inferred": sum(1 for m in self.fast.meta if m.parents is not None),
            "n_slow_inferred": sum(1 for m in self.slow.meta if m.parents is not None),
            # Live retired entries (row A14 T2): kept, never recalled. Zero unless a correction ran.
            "n_live_retired": self.fast.n_retired + self.slow.n_retired,
            "new_since_sleep": self._new_since_sleep,
            "n_sleeps": self.n_sleeps,
            "composed_through": self._composed_through,
            "has_worth_scorer": self.worth is not None,
            "bytes_used": int(used),
            "bytes_allocated": int(allocated),
        }
        for name in ("observed", "rejected", "stored", "strengthened", "updated", "consolidated", "superseded",
                     "merged", "evicted", "forgotten", "composed", "compose_duplicate",
                     # What became of the conclusions when their evidence changed (row A11).
                     "composites_reparented", "composites_dropped_duplicate", "composites_dropped_superseded",
                     "composites_dropped_evicted", "composites_dropped_updated", "bulk_added",
                     # Row A14 T2: corrections that retired an entry, and retired entries told again.
                     "retired", "revived", "composites_dropped_retired"):
            out[f"n_{name}"] = int(self.counts[name])
        # Row A32: the tier, its bytes and the read counters. Not content, and not compared
        # across a save and a load, any more than ``bytes_allocated`` is.
        out["residence"] = self.residence()
        return out

    # ----- persistence -----------------------------------------------------------------------------

    def save(self, path, *, sidecar: bool | None = None) -> None:
        """One ``.npz``: the two stores as arrays and everything else as embedded JSON.

        No text goes in unless ``keep_debug_text`` is on or an entry kept its words on purpose (a
        pasted line, decision 36) or its told sentence as an archive (decision 38: ``told_text`` in the
        header, by row, only when some entry has one, so a file written with the archive off is the
        layout it always was); ``source`` is the told/inferred/paste bit and is not content. The
        file is written beside its destination and moved into place, so a crash mid-save leaves the
        previous memory and not half of the new one. The worth scorer is not part of the memory and
        is saved by whoever trained it.

        Provenance (row A11) rides in its own ``*_parents`` array of ``[n, 2]`` ids, with ``-1``
        for a told entry, and the replay mark in the header. Both are read back only if they are
        there, and the format number does not move: a file written before composition existed
        still opens, and a file written after it opens in a checkout that has never heard of it,
        minus the two ids. Ids are not content -- they are the same integers ``recall`` already
        returns.

        **Where the payload goes** (row A32). Inline, as members of the ``.npz``, unless
        ``sidecar`` is True -- or is None and a store is on the mmap tier, whose payload may be
        larger than RAM: then each store's rows are streamed into ``<path>.fast.npy`` and
        ``<path>.slow.npy`` beside the archive, which ``load`` can memory-map, and the header
        names them (``sidecars``). The archive's own latents members are then empty, so a
        checkout from before sidecars refuses such a file with a shape error rather than
        opening it as a memory with nothing in it.
        """
        path = Path(path)
        aside = ("mmap" in self.tiers.values()) if sidecar is None else bool(sidecar)
        sources: list[str] = []
        header = {
            "format": FORMAT,
            "encoder_id": self.encoder_id,
            "d_key": self.d_key,
            "K": self.K,
            "d_lat": self.d_lat,
            "config": asdict(self.config),
            "now": self.now,
            "next_id": self._next_id,
            "bulk_ids_max": self._bulk_ids_max,
            "bulk_id_ranges": [list(r) for r in self._bulk_id_ranges],
            "new_since_sleep": self._new_since_sleep,
            "composed_through": self._composed_through,
            "n_sleeps": self.n_sleeps,
            "counts": dict(self.counts),
            "sources": sources,
            "latents_on": self.latents_on if isinstance(self.latents_on, str) else "custom",
            "payload": "sidecar" if aside else "inline",
            "residence": self._read_counters(),
        }
        if not self.codec.identity:
            # Only when quantised, so that an f16 file is byte for byte the layout it always was.
            header["payload_dtype"] = self.payload_dtype
            header["payload_codec"] = self.codec.describe()
        if self._wall:
            # Row A52's wall-clock marks, by the same rule: only when there are any.
            header["wall_marks"] = self.wall_marks
        if aside:
            header["sidecars"] = {name: f"{path.name}.{name}.npy" for name in ("fast", "slow")}
        arrays: dict[str, np.ndarray] = {}
        pending: list[tuple[Path, Path]] = []  # sidecars written under a temporary name, moved before the archive
        lat_shape = (self.K or 0, self.d_lat or 0)
        empty = np.zeros((0, *self.codec.stored_shape(lat_shape)), self.codec.stored_dtype)
        for name, store in (("fast", self.fast), ("slow", self.slow)):
            n, metas = len(store), store.meta
            arrays[f"{name}_keys"] = store.keys[:n]
            if aside:
                arrays[f"{name}_latents"] = empty
                final = path.with_name(header["sidecars"][name])
                tmp_side = final.with_name(final.name + ".tmp")
                _write_sidecar(tmp_side, store, n, self.codec.stored_shape(lat_shape), self.codec)
                pending.append((tmp_side, final))
            else:
                arrays[f"{name}_latents"] = store.payload.rows(0, n) if store.payload.array is not None else empty
            for m in metas:
                if m.source not in sources:
                    sources.append(m.source)
            arrays[f"{name}_id"] = np.array([m.entry_id for m in metas], dtype=np.int64)
            arrays[f"{name}_t_first"] = np.array([m.t_first for m in metas], dtype=np.int64)
            arrays[f"{name}_strength"] = np.array([m.strength for m in metas], dtype=np.float64)
            arrays[f"{name}_recalled"] = np.array([m.recalled for m in metas], dtype=np.int64)
            arrays[f"{name}_stored"] = np.array([m.stored_exposures for m in metas], dtype=np.int64)
            arrays[f"{name}_worth"] = np.array([np.nan if m.worth is None else m.worth for m in metas], dtype=np.float64)
            arrays[f"{name}_source"] = np.array([sources.index(m.source) for m in metas], dtype=np.int64)
            arrays[f"{name}_exp_len"] = np.array([len(m.exposures) for m in metas], dtype=np.int64)
            arrays[f"{name}_exp"] = np.array([t for m in metas for t in m.exposures], dtype=np.int64)
            arrays[f"{name}_parents"] = np.array([[-1, -1] if m.parents is None else list(m.parents) for m in metas],
                                                 dtype=np.int64).reshape(-1, 2)
            if self.fast.n_retired or self.slow.n_retired:
                # Only when something is retired (row A14 T2), so every other file is the layout
                # it always was; ``load`` reads it only if it is there.
                arrays[f"{name}_retired"] = np.array([m.retired for m in metas], dtype=bool)
            if self.config.keep_debug_text:
                header.setdefault("debug_text", {})[name] = [m.debug_text for m in metas]
            kept = {str(row): m.kept_text for row, m in enumerate(metas) if m.kept_text is not None}
            if kept:
                # Decision 36: a pasted line's words, by row, only when some entry kept them, so a file
                # with no paste in it is the layout it always was; ``load`` reads them only if there.
                header.setdefault("kept_text", {})[name] = kept
            told = {str(row): m.told_text for row, m in enumerate(metas) if m.told_text is not None}
            if told:
                # Decision 38: the told archive, by row, by the same rule: only when some entry has one.
                header.setdefault("told_text", {})[name] = told
        arrays["header"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:  # a handle, because ``np.savez`` renames a bare path to ``*.npz``
            np.savez(fh, **arrays)
        for tmp_side, final in pending:  # the payload first, the archive that names it last
            os.replace(tmp_side, final)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, *, encoder_id: str, worth: "WorthScorer | None" = None,
             latents_on="ram", latents_dir=None, payload_dtype: str | None = None) -> "LatentMemory":
        """Open a saved memory for the encoder that wrote it, and for no other.

        A key is only an address under the encoder that produced it. Read by a different one,
        every stored entry is still there and none can be found, which looks like amnesia and
        raises nothing; so the file names its encoder and a mismatch is refused outright
        (endgame decision 10). The thresholds the memory was run with come back from the file.

        ``latents_on`` is where the payload goes **now** (row A32), whatever tier wrote the file:
        an inline payload is read as it always was; a sidecar is memory-mapped read-only and
        streamed into the new memory's own payload a chunk at a time, so a file larger than RAM
        loads onto the mmap tier without ever being held, and a loaded memory never writes into
        the file it came from. Under ``"auto"`` the file's size decides the tier, as `join.py`
        decides on the corpus's.

        ``payload_dtype`` is what the rows become (`quant`): None keeps the file's own. An ``f16``
        file opens at any dtype and is quantised on the way in, a chunk at a time; a quantised file
        opens at its own dtype and codec only -- widening it to ``f16`` would read as a memory
        that had never been rounded, and ``int8`` to ``int4`` would round twice -- and is refused
        otherwise.
        """
        path = Path(path)
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(z["header"].tobytes().decode("utf-8"))
            if header.get("format") != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file (format {header.get('format')!r})")
            if header["encoder_id"] != encoder_id:
                raise EncoderMismatch(
                    f"{path} was written by encoder {header['encoder_id']!r} and cannot be read as {encoder_id!r}: "
                    "its keys are addresses in a different space"
                )
            known = {f.name for f in fields(MemoryConfig)}
            config = MemoryConfig(**{k: v for k, v in header["config"].items() if k in known})
            written = str(header.get("payload_dtype", "f16"))
            target = written if payload_dtype is None else str(payload_dtype)
            if written != "f16" and target != written:
                raise ValueError(f"{path} holds {written} rows and cannot be opened as {target}: a quantised payload "
                                 "opens at its own payload_dtype only (an f16 file opens at any)")
            mem = cls(int(header["d_key"]), config=config, worth=worth, encoder_id=encoder_id,
                      latents_on=latents_on, latents_dir=latents_dir, payload_dtype=target)
            if written != "f16" and header.get("payload_codec") != mem.codec.describe():
                raise ValueError(f"{path} was written by codec {header.get('payload_codec')} and this checkout's "
                                 f"{target} is {mem.codec.describe()}: its bytes mean something else here")
            sidecars = header.get("sidecars") or {}
            mem.K, mem.d_lat = header["K"], header["d_lat"]
            mem.now = int(header["now"])
            mem._next_id = int(header["next_id"])
            mem._new_since_sleep = int(header["new_since_sleep"])
            mem._composed_through = int(header.get("composed_through", 0))
            # Row A52's marks, only if the file has them: a file written before them has entries with no dates.
            mem._wall = [[int(t), float(u)] for t, u in header.get("wall_marks") or ()]
            mem.n_sleeps = int(header["n_sleeps"])
            mem.counts = Counter(header["counts"])
            sources = header["sources"]
            for name, store in (("fast", mem.fast), ("slow", mem.slow)):
                # Each array is read out of the archive once: indexing an ``NpzFile`` re-reads
                # the member every time, which inside the loop below would be once per entry.
                col = {f: z[f"{name}_{f}"].tolist() for f in _SCALAR_COLUMNS}
                flat = z[f"{name}_exp"].tolist()
                # Only if the file has it: a memory written before row A11 has no provenance and
                # is read as entries with none, which is what they are.
                parents = z[f"{name}_parents"].tolist() if f"{name}_parents" in z.files else []
                retired = z[f"{name}_retired"].tolist() if f"{name}_retired" in z.files else []
                texts = header.get("debug_text", {}).get(name)
                kept = (header.get("kept_text") or {}).get(name) or {}
                told = (header.get("told_text") or {}).get(name) or {}
                metas, start = [], 0
                for i, length in enumerate(col["exp_len"]):
                    pair = parents[i] if i < len(parents) else [-1, -1]
                    metas.append(
                        _Meta(
                            entry_id=col["id"][i],
                            t_first=col["t_first"][i],
                            exposures=flat[start : start + length],
                            source=sources[col["source"][i]],
                            parents=None if pair[0] < 0 else (int(pair[0]), int(pair[1])),
                            strength=col["strength"][i],
                            recalled=col["recalled"][i],
                            stored_exposures=col["stored"][i],
                            worth=None if math.isnan(col["worth"][i]) else col["worth"][i],
                            debug_text=None if texts is None else texts[i],
                            retired=bool(retired[i]) if i < len(retired) else False,
                            kept_text=kept.get(str(i)),
                            told_text=told.get(str(i)),
                        )
                    )
                    start += length
                if not metas:
                    continue
                if name in sidecars:
                    # A view of the file; ``extend`` streams it through in chunks and the map is
                    # dropped after, so the file is neither held in RAM nor written into.
                    latents = np.load(path.with_name(sidecars[name]), mmap_mode="r")
                else:
                    latents = z[f"{name}_latents"]
                # The file's rows are this memory's stored bytes when the dtypes agree (and at f16
                # that is the float16 rows themselves); an f16 file into a quantised memory is encoded.
                store.extend(z[f"{name}_keys"], latents, metas, lat_shape=(int(mem.K), int(mem.d_lat)),
                             stored=written == target)
                del latents
            # The explicit ids from the header, so one whose entry was forgotten before the save
            # is still never reissued; a file from before they were saved falls back to the
            # live ids above the counter, which is all it can say.
            above = sorted(m.entry_id for s in (mem.fast, mem.slow) for m in s.meta if m.entry_id >= mem._next_id)
            mem._bulk_ids_max = max(int(header.get("bulk_ids_max", -1)), above[-1] if above else -1)
            if "bulk_id_ranges" in header:
                mem._bulk_id_ranges = [[int(lo), int(hi)] for lo, hi in header["bulk_id_ranges"]]
            else:
                mem._reserve_ids(above)
            mem._restore_read_counters(header.get("residence"))
        return mem


ARCHIVE_FORMAT = "jepa.mind.told-archive/1"


def read_told_archive(path) -> dict:
    """The told archive of a saved memory file (decision 38), the shape a re-encode under another reader
    would read, with the payload left on disk.

    ``entries`` is every live entry that keeps the sentence its latents were encoded from, by ascending
    id, with the metadata a re-encode keeps beside the new latents: the store, the clock (``t_first``,
    ``t_last``, the exposures and how many of them are spent), the source, the strength, the recall
    count, the worth and the retired flag. The keys stay in the memory file. They are the frozen
    backbone's, so they survive a reader swap as they are (`docs/research/24-portability.md`, section
    4). ``counts`` says what the archive does not cover, by kind: told entries written with the archive
    off or before it, composites, and pasted lines, whose words are ``kept_text``'s when kept.

    Only the header and the scalar columns are read, so a file larger than RAM costs what its metadata
    costs. The file's ``encoder_id`` is reported and not checked, because reading a memory another
    reader wrote is the point. Beside ``save`` and ``load``, this is the one reader of the archive in the
    package.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        header = json.loads(z["header"].tobytes().decode("utf-8"))
        if header.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} file (format {header.get('format')!r})")
        sources = header["sources"]
        told = header.get("told_text") or {}
        kept = header.get("kept_text") or {}
        entries: list[dict] = []
        missing: Counter = Counter()
        live = words = 0
        for name in ("fast", "slow"):
            col = {f: z[f"{name}_{f}"].tolist() for f in _SCALAR_COLUMNS}
            flat = z[f"{name}_exp"].tolist()
            parents = z[f"{name}_parents"].tolist() if f"{name}_parents" in z.files else []
            retired = z[f"{name}_retired"].tolist() if f"{name}_retired" in z.files else []
            texts, said = told.get(name) or {}, kept.get(name) or {}
            start = 0
            for i, length in enumerate(col["exp_len"]):
                exposures = flat[start:start + length]
                start += length
                live += 1
                source = sources[col["source"][i]]
                text = texts.get(str(i))
                if text is None:
                    composite = i < len(parents) and parents[i][0] >= 0
                    kind = "inferred" if composite else "paste" if source.startswith(PASTE_PREFIX) else source
                    missing[kind] += 1
                    words += kind == "paste" and said.get(str(i)) is not None
                    continue
                worth = col["worth"][i]
                entries.append({"entry_id": int(col["id"][i]), "store": name, "text": text, "source": source,
                                "t_first": int(col["t_first"][i]), "t_last": int(exposures[-1]),
                                "exposures": [int(t) for t in exposures], "stored_exposures": int(col["stored"][i]),
                                "strength": float(col["strength"][i]), "recalled": int(col["recalled"][i]),
                                "worth": None if math.isnan(worth) else float(worth),
                                "retired": bool(retired[i]) if i < len(retired) else False})
    entries.sort(key=lambda e: e["entry_id"])
    return {"format": ARCHIVE_FORMAT, "memory_format": header["format"], "encoder_id": header["encoder_id"],
            "payload_dtype": header.get("payload_dtype", "f16"), "K": header["K"], "d_lat": header["d_lat"],
            "now": int(header["now"]), "entries": entries,
            "counts": {"live": live, "archived": len(entries), "not_archived": dict(sorted(missing.items())),
                       "pastes_with_words": int(words)}}


def _write_sidecar(target: Path, store: _Store, n: int, stored_shape: tuple[int, ...], codec) -> None:
    """The live rows of one store into a ``.npy`` at ``target``, a chunk at a time, so a store
    larger than RAM is copied and never held; stored bytes as they are, under the header the
    mmap tier writes for the codec (`residence.create_memmap`). A store with no rows is a zero-row
    array, written whole, because a zero-length file cannot be mapped."""
    if n == 0 or store.payload.array is None:
        with open(target, "wb") as fh:  # a handle: ``np.save`` on a bare path appends ``.npy``
            np.save(fh, np.zeros((0, *stored_shape), codec.stored_dtype))
        return
    out = create_memmap(target, (n, *stored_shape), codec)
    step = store.payload.chunk_rows()
    for s in range(0, n, step):
        e = min(n, s + step)
        out[s:e] = store.payload.rows(s, e)
    out.flush()
    del out


__all__ = ["ARCHIVE_FORMAT", "EncoderMismatch", "LatentMemory", "MemoryConfig", "content_sim", "read_told_archive"]
