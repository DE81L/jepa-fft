#!/usr/bin/env python3
"""A60a1: the English census of Qwen3's vocabulary. CPU only; it loads the tokenizer, never a model or torch.

The contract is the pre-registration in docs/plan/endgame.md, "A60a1, pre-registered 2026-10-11"
(decision 51, row A60). Its question: how many of Qwen3's 151,936 token ids do English prose and
code use, and what would a vocabulary cut to them save in Qwen3-1.7B?

What the run does, in order:

1. It reads Qwen3-1.7B's tokenizer.json and config.json at a pinned revision. They come from the
   local Hugging Face cache's snapshot, or else from a copy downloaded once to data/a60/hf/. It then
   maps every merged token to the parents its merge joins.
2. It reads the sources, each capped at 50 MB of UTF-8 text:
   - FineWeb-Edu sample-10BT's first rows, through the datasets-server rows API and cached in
     data/a60/fineweb_edu.jsonl;
   - the standard library's *.py files;
   - LongMemEval's chat sessions;
   - BABILong qa1 and TempLAMA's test statements;
   - FLORES-200 devtest: English is held out, and Russian, Chinese and Arabic are mutant 2's sets.
   The first three sources are split into build and held-out halves by a seeded hash of (source, id).
   The build never reads the rest. The run asserts that the build and held-out sides share no id and
   no identical text.
3. It counts the ids the build produces. The kept set at threshold t holds:
   - every id seen at least t times;
   - the 256 byte tokens and every added token;
   - the closure of those under the merges that build them.
   Because of the closure, the trimmed merges reproduce any text whose ids are all kept (the argument
   is at `close_under_merges`). The run checks that claim on held-out text with a trimmed tokenizer.
4. For each threshold and each held-out source it reports:
   - the kept ids, occurrence coverage and the share of documents unchanged;
   - a seeded random floor of the same size, and the full vocabulary as the ceiling;
   - the two mutant checks and the go rule;
   - the projected saving in Qwen3-1.7B.

Outputs: docs/log/a60a1.json and .md. The kept ids for the next stage go to data/a60/kept_t{t}.json.
The core (merges, closure, split, metrics, floor, go rule) needs nothing beyond numpy, so its tests
run on the system interpreter. `tokenizers` is imported only to encode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import sysconfig
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # the snapshot in this VPS's Hugging Face cache
# Qwen3-1.7B's parameters counted once: papers.md `hub-weights-configs-2026-10-03` gives this figure
# for Lucy, whose config is Qwen3-1.7B's field for field (the hub's 2,031,739,904 for Qwen3-1.7B
# itself counts the tied embedding twice). `qwen3_unique_params` must reproduce it from the config.
UNIQUE_PARAMS_DOCUMENTED = 1_720_574_976
THRESHOLDS = (1, 2, 5)
MAX_KEPT = 80_000  # go rule: the kept set is at most this many ids
MIN_COVERAGE = 0.999  # go rule: occurrence coverage on each held-out English and code source
MUTANT1_GAP = 0.10  # mutant 1: the random set's coverage is at least this far below the census's
MUTANT2_MAX_UNCHANGED = 0.5  # mutant 2: under half of each foreign FLORES set is unchanged
BYTES_PER_PARAM = 2  # bf16, as pre-registered
MB = 1_000_000

FINEWEB_ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW/fineweb-edu"
                    "&config=sample-10BT&split=train&offset={offset}&length={length}")
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
HF_RESOLVE = "https://huggingface.co/{repo}/resolve/{rev}/{name}"
USER_AGENT = "jepa-a60a1-census (CPU vocabulary census; sequential, paced)"

SPLIT_SOURCES = ("fineweb_edu", "stdlib", "longmemeval")  # split build / held-out by a seeded hash
HELDOUT_ONLY = ("babilong_qa1", "templama", "flores_eng")  # the build never reads these
ENGLISH_CODE = SPLIT_SOURCES + HELDOUT_ONLY  # every held-out English and code source (go rule, mutant 1)
FOREIGN = {"flores_rus": "rus_Cyrl", "flores_zho": "zho_Hans", "flores_arb": "arb_Arab"}  # mutant 2

_T0 = time.time()


def say(msg: str) -> None:
    print(f"[a60a1 {time.time() - _T0:6.0f}s] {msg}", flush=True)


def rel(path: Path) -> str:
    """The path relative to the repository when it lies inside it, else as given."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _split_mb(sources_info: dict, source: str, split: str) -> float:
    """A split's text in MB, read from the run's own inputs record, so a deviation quotes the run, not a constant."""
    return ((sources_info.get(source) or {}).get(split) or {}).get("n_bytes", 0) / MB


def _kept_of(sources_info: dict, source: str) -> str:
    """'kept of read' for a source, after dedup and the cap, from the run's own inputs record."""
    info = sources_info.get(source) or {}
    return f"{info.get('n_after_cap', 0):,} of {(info.get('dedupe') or {}).get('n_in', 0):,}"


# ---- merges and the closure (pure) -----------------------------------------------------------


def parse_merges(entries: Iterable) -> list[tuple[str, str]]:
    """Each merge as a (left, right) pair.

    tokenizers writes a merge either as an "a b" string (before 0.20) or as an [a, b] pair, and both
    mean the same merge. A string splits at its one space: the byte-level alphabet maps a space to
    "Ġ", so no token holds a literal one.
    """
    out: list[tuple[str, str]] = []
    for n, m in enumerate(entries):
        if isinstance(m, str):
            parts = m.split(" ")
        elif isinstance(m, (list, tuple)):
            parts = list(m)
        else:
            raise ValueError(f"merge {n}: neither an 'a b' string nor an [a, b] pair: {m!r}")
        if len(parts) != 2 or not all(isinstance(p, str) and p for p in parts):
            raise ValueError(f"merge {n}: not exactly two tokens: {m!r}")
        out.append((parts[0], parts[1]))
    return out


def merge_parents(vocab: Mapping[str, int], merges: Sequence[tuple[str, str]]) -> dict[int, list[tuple[int, int]]]:
    """Map each merged token's id to the (left, right) id pairs of every merge that builds it.

    Qwen3's file has exactly one merge per token. The value is still a list, so that a vocabulary in
    which two merges build the same string would be closed correctly. Both pairs are needed in that
    case, because which one a word uses depends on the word.
    """
    parents: dict[int, list[tuple[int, int]]] = {}
    for n, (a, b) in enumerate(merges):
        for t in (a, b, a + b):
            if t not in vocab:
                raise ValueError(f"merge {n} ({a!r} + {b!r}): {t!r} is not in the vocabulary")
        parents.setdefault(vocab[a + b], []).append((vocab[a], vocab[b]))
    return parents


def byte_alphabet() -> dict[int, str]:
    """GPT-2's byte-to-unicode table, the 256 symbols byte-level BPE (Qwen's included) starts from.

    Printable bytes stand for themselves. The rest are shifted past U+0100, so that no symbol is a
    space or a control character.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def base_ids(vocab: Mapping[str, int], parents: Mapping[int, object]) -> set[int]:
    """The vocabulary ids that no merge builds: in byte-level BPE, the initial byte symbols."""
    return {i for i in vocab.values() if i not in parents}


def close_under_merges(ids: Iterable[int], parents: Mapping[int, Sequence[tuple[int, int]]]) -> set[int]:
    """Return `ids` plus, recursively, both parents of every merge that builds a member.

    Why this makes the trimmed merges reproduce kept text:
    - BPE builds each word step by step. At every step it applies the best-ranked merge among the
      word's adjacent pairs.
    - Every token the original run creates on the way to a word's final tokens is an ancestor of one
      of those final tokens. So when the final tokens are kept, every intermediate token is in the
      closed set too.
    - The trim keeps exactly the merges whose result is kept, so every merge the original run applied
      survives it.
    - The trimmed list is a subset of the original. The best-ranked applicable merge it offers at each
      step is therefore the original run's own choice, and the run repeats step for step.
    Without the parents, the merge that builds a kept token would have nothing to join, and the word
    would come out in smaller pieces.
    """
    kept = set(ids)
    stack = list(kept)
    while stack:
        for pair in parents.get(stack.pop(), ()):
            for p in pair:
                if p not in kept:
                    kept.add(p)
                    stack.append(p)
    return kept


def assert_closed(kept: set[int], parents: Mapping[int, Sequence[tuple[int, int]]], base: set[int],
                  added: set[int]) -> int:
    """Check that every kept id is a byte token, an added token, or a merged token whose parents are all kept.

    Returns how many merged tokens were checked, and raises at the first id that fails.
    """
    checked = 0
    for i in sorted(kept):
        if i in base or i in added:
            continue
        pairs = parents.get(i)
        if not pairs:
            raise ValueError(f"kept id {i} is neither a byte token, an added token nor a merged token")
        for a, b in pairs:
            missing = [p for p in (a, b) if p not in kept]
            if missing:
                raise ValueError(f"kept id {i} is built from ids {a} and {b}, and {missing} not kept: "
                                 "the set is not closed under its merges")
        checked += 1
    return checked


def seen_ids(build_counts: Mapping[int, int] | np.ndarray, threshold: int) -> set[int]:
    """The ids the build produced at least `threshold` times."""
    if threshold < 1:
        raise ValueError("a threshold below 1 would keep ids the build never produced")
    if isinstance(build_counts, np.ndarray):
        return {int(i) for i in np.flatnonzero(build_counts >= threshold)}
    return {int(i) for i, c in build_counts.items() if c >= threshold}


def kept_set(build_counts: Mapping[int, int] | np.ndarray, threshold: int,
             parents: Mapping[int, Sequence[tuple[int, int]]], always: set[int]) -> tuple[set[int], dict]:
    """The census's kept set at one threshold, and where its ids come from.

    The set is every id seen at least `threshold` times, plus `always` (the byte tokens and the added
    tokens), closed under the merges that build them.
    """
    seen = seen_ids(build_counts, threshold)
    kept = close_under_merges(seen | always, parents)
    return kept, {"n_seen": len(seen), "n_always_not_seen": len(always - seen),
                  "n_added_by_closure": len(kept - seen - always)}


# ---- documents, caps, the split (pure) ---------------------------------------------------------


@dataclass(frozen=True)
class Doc:
    id: str
    text: str


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_of(source: str, doc_id: str, seed: int) -> str:
    """Assign a document to 'build' or 'heldout' by the parity of a sha256 of (seed, source, id).

    That gives a seeded half which does not depend on the order documents arrive in, on
    PYTHONHASHSEED, or on the machine.
    """
    digest = hashlib.sha256(f"a60a1\x00{seed}\x00{source}\x00{doc_id}".encode("utf-8")).digest()
    return "build" if digest[0] & 1 == 0 else "heldout"


def dedupe(docs: Iterable[Doc]) -> tuple[list[Doc], dict]:
    """Drop empty texts, repeats of an id, and repeats of an identical text, keeping the first of each.

    An id that repeats must repeat its text: LongMemEval reuses a session under its own id across
    questions. Identical texts under different ids go too, since otherwise the split could put one
    copy on each side. Then the text-disjointness assertion would fire, and rightly so.
    """
    by_id: dict[str, str] = {}
    texts: set[str] = set()
    out: list[Doc] = []
    stats = {"n_in": 0, "n_empty": 0, "n_repeated_id": 0, "n_repeated_text": 0}
    for d in docs:
        stats["n_in"] += 1
        if not d.text:
            stats["n_empty"] += 1
            continue
        h = text_hash(d.text)
        if d.id in by_id:
            if by_id[d.id] != h:
                raise ValueError(f"document id {d.id!r} appears with two different texts")
            stats["n_repeated_id"] += 1
            continue
        if h in texts:
            stats["n_repeated_text"] += 1
            continue
        by_id[d.id] = h
        texts.add(h)
        out.append(d)
    stats["n_out"] = len(out)
    return out, stats


def cap_docs(docs: Sequence[Doc], cap_bytes: int, seed: int | None, source: str) -> list[Doc]:
    """Keep at most `cap_bytes` of UTF-8 text from a source.

    With a seed: shuffle the documents with that seed, then keep, in that order, every one that still
    fits. Without a seed: keep the longest prefix that fits, which is how FineWeb-Edu's first rows are
    taken.
    """
    order = list(docs)
    if seed is not None:
        random.Random(f"a60a1-cap-{seed}-{source}").shuffle(order)
    out: list[Doc] = []
    total = 0
    for d in order:
        n = len(d.text.encode("utf-8"))
        if total + n > cap_bytes:
            if seed is None:
                break
            continue
        out.append(d)
        total += n
    return out


def split_docs(source: str, docs: Sequence[Doc], seed: int) -> dict[str, list[Doc]]:
    parts: dict[str, list[Doc]] = {"build": [], "heldout": []}
    for d in docs:
        parts[split_of(source, d.id, seed)].append(d)
    return parts


def fingerprint(docs: Sequence[Doc]) -> dict:
    """Describe a set of documents: how many, their size, and one sha256 over every (id, text) pair, taken in id order."""
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda d: d.id):
        h.update(d.id.encode("utf-8") + b"\x00" + text_hash(d.text).encode("ascii") + b"\n")
    return {"n_docs": len(docs), "n_chars": sum(len(d.text) for d in docs),
            "n_bytes": sum(len(d.text.encode("utf-8")) for d in docs), "docs_sha256": h.hexdigest()}


def assert_disjoint(build: Mapping[str, Mapping[str, str]], heldout: Mapping[str, Mapping[str, str]]) -> dict:
    """Check that no held-out document shares an id or an identical text with a build document.

    Ids are compared within a source, since two sources may reuse an id. Text is compared across every
    source. Both arguments map a source to {doc id: text sha256}.
    """
    build_text: dict[str, tuple[str, str]] = {}
    for source, docs in build.items():
        for doc_id, h in docs.items():
            build_text[h] = (source, doc_id)
    n_checked = 0
    for source, docs in heldout.items():
        build_ids = set(build.get(source, {}))
        for doc_id, h in docs.items():
            if doc_id in build_ids:
                raise AssertionError(f"{source}: document {doc_id!r} is in both the build and the held-out set")
            if h in build_text:
                bs, bid = build_text[h]
                raise AssertionError(f"held-out {source} {doc_id!r} has the same text as build {bs} {bid!r}")
            n_checked += 1
    return {"build_docs": len(build_text), "heldout_docs_checked": n_checked, "shared_ids": 0, "shared_texts": 0}


# ---- held-out tallies and metrics --------------------------------------------------------------


class HeldOut:
    """One held-out source as per-document (unique id, count) arrays.

    That is enough to compute occurrence coverage and documents unchanged under any kept set, without
    keeping the text.
    """

    def __init__(self) -> None:
        self._parts: list[tuple[np.ndarray, np.ndarray]] = []
        self.ids = self.counts = self.offsets = self.tokens = None

    def add(self, ids: Sequence[int]) -> None:
        if self.ids is not None:
            raise RuntimeError("add after freeze")
        arr = np.asarray(ids, dtype=np.int64)
        if arr.size == 0:
            raise ValueError("a held-out document with no tokens")
        u, c = np.unique(arr, return_counts=True)
        self._parts.append((u, c))

    def freeze(self) -> HeldOut:
        if self.ids is None:
            if not self._parts:
                raise ValueError("a held-out source with no documents")
            lens = np.fromiter((len(u) for u, _ in self._parts), dtype=np.int64, count=len(self._parts))
            self.ids = np.concatenate([u for u, _ in self._parts])
            self.counts = np.concatenate([c for _, c in self._parts])
            self.offsets = np.zeros(len(lens), dtype=np.int64)
            self.offsets[1:] = np.cumsum(lens)[:-1]
            self.tokens = np.add.reduceat(self.counts, self.offsets)
            self._parts = []
        return self

    @property
    def n_docs(self) -> int:
        return len(self.freeze().offsets)

    @property
    def n_tokens(self) -> int:
        return int(self.freeze().tokens.sum())

    def per_doc(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each document, return the tokens whose id the mask keeps, and whether it keeps them all."""
        self.freeze()
        hit = mask[self.ids]
        kept_tokens = np.add.reduceat(np.where(hit, self.counts, 0), self.offsets)
        unchanged = np.logical_and.reduceat(hit, self.offsets)
        return kept_tokens, unchanged

    def totals(self, n_rows: int) -> np.ndarray:
        """Return each id's count over the whole source."""
        self.freeze()
        out = np.zeros(n_rows, dtype=np.int64)
        np.add.at(out, self.ids, self.counts)
        return out


def mask_of(ids: Iterable[int], n_rows: int) -> np.ndarray:
    mask = np.zeros(n_rows, dtype=bool)
    mask[np.fromiter(ids, dtype=np.int64)] = True
    return mask


def score(held: HeldOut, mask: np.ndarray) -> dict:
    """Return occurrence coverage (held-out tokens whose id is kept) and documents unchanged (every id kept)."""
    kept_tokens, unchanged = held.per_doc(mask)
    total = held.n_tokens
    return {"coverage": float(kept_tokens.sum() / total), "unchanged": float(unchanged.mean()),
            "n_unchanged": int(unchanged.sum()), "n_docs": held.n_docs, "n_tokens": total,
            "n_tokens_not_kept": int(total - kept_tokens.sum())}


def bootstrap_ci(held: HeldOut, mask: np.ndarray, n_boot: int, seed_key: str) -> dict | None:
    """Return 95 % percentile intervals for coverage and documents unchanged, resampling documents.

    The go rule reads the point estimates, as pre-registered. The intervals are reported beside them.
    """
    if n_boot <= 0:
        return None
    kept_tokens, unchanged = held.per_doc(mask)
    tokens = held.tokens
    n = len(tokens)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:8], "big"))
    cov, unch = [], []
    for start in range(0, n_boot, 200):
        idx = rng.integers(0, n, size=(min(200, n_boot - start), n))
        cov.append(kept_tokens[idx].sum(axis=1) / tokens[idx].sum(axis=1))
        unch.append(unchanged[idx].mean(axis=1))
    c, u = np.concatenate(cov), np.concatenate(unch)
    return {"coverage_ci95": [float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))],
            "unchanged_ci95": [float(np.percentile(u, 2.5)), float(np.percentile(u, 97.5))],
            "n_boot": n_boot, "unit": "document"}


def miss_profile(held: HeldOut, kept_mask: np.ndarray, ascii_mask: np.ndarray, token_text: Mapping[int, str],
                 top: int = 12) -> dict:
    """Describe the held-out tokens a kept set misses: which ids, and how many of the misses are plain ASCII.

    A diagnostic, not a bar. Misses made of names, other scripts and code rarities are what a cut
    vocabulary costs. A common English word among them would point at a fault in the census.
    """
    totals = held.totals(len(kept_mask))
    missed = np.where(kept_mask, 0, totals)
    n_missed = int(missed.sum())
    order = np.argsort(-missed, kind="stable")[:top]
    return {"n_tokens_not_kept": n_missed, "n_ids_not_kept": int((missed > 0).sum()),
            "ascii_share_of_not_kept": float(missed[ascii_mask].sum() / n_missed) if n_missed else None,
            "top_not_kept": [{"id": int(i), "text": token_text.get(int(i), ""), "count": int(missed[i])}
                             for i in order if missed[i] > 0]}


def token_texts(vocab: Mapping[str, int], added: Iterable[Mapping]) -> tuple[dict[int, str], set[int]]:
    """Return each id's text, with the byte-level symbols mapped back to bytes, and the set of ids that are plain ASCII.

    A token that is part of a UTF-8 character shows its bytes escaped.
    """
    inverse = {c: b for b, c in byte_alphabet().items()}
    texts: dict[int, str] = {}
    ascii_ids: set[int] = set()
    for tok, i in vocab.items():
        raw = bytes(inverse[c] for c in tok)
        texts[i] = raw.decode("utf-8", errors="backslashreplace")
        if all(b < 128 for b in raw):
            ascii_ids.add(i)
    for a in added:
        texts[a["id"]] = a["content"]
    return texts, ascii_ids


def random_floor(n_kept: int, always: set[int], pool: Iterable[int], seed_key: str) -> set[int]:
    """Build the floor: `n_kept` ids made of `always` (the bytes and every added token) plus ids drawn uniformly from `pool`.

    `pool` is the merged tokens. The result has the census's size, its bytes and its specials, and no
    knowledge of English. It is not closed under merges: the pre-registration defines it as random.
    """
    rest = sorted(set(pool) - set(always))
    k = n_kept - len(always)
    if k < 0 or k > len(rest):
        raise ValueError(f"cannot draw {k} ids from a pool of {len(rest)}")
    return set(always) | set(random.Random(seed_key).sample(rest, k))


def go_rule(n_kept: int, coverage: Mapping[str, float], max_kept: int = MAX_KEPT,
            min_coverage: float = MIN_COVERAGE) -> dict:
    """Apply the go rule at one threshold: at most `max_kept` ids, and coverage of at least `min_coverage` on every listed source."""
    ok = {s: bool(c >= min_coverage) for s, c in coverage.items()}
    return {"n_kept_ok": n_kept <= max_kept, "coverage_ok": ok,
            "go": bool(n_kept <= max_kept and ok and all(ok.values()))}


def mutant1(census_cov: Mapping[str, float], floor_cov: Mapping[str, float], gap: float = MUTANT1_GAP) -> dict:
    """Mutant 1: on each source, the random set's coverage is at least `gap` below the census's.

    The gap is rounded to 12 places first, so that a difference of exactly 0.10 between two floats
    (which computes as 0.0999...98) still counts as 0.10.
    """
    return {s: {"census": census_cov[s], "floor": floor_cov[s], "gap": census_cov[s] - floor_cov[s],
                "pass": bool(round(census_cov[s] - floor_cov[s], 12) >= gap)} for s in census_cov}


def mutant2(unchanged: Mapping[str, float], max_unchanged: float = MUTANT2_MAX_UNCHANGED) -> dict:
    """Mutant 2: in each foreign FLORES set, the kept set leaves under `max_unchanged` of the sentences unchanged."""
    return {s: {"unchanged": u, "pass": bool(u < max_unchanged)} for s, u in unchanged.items()}


def census(build_counts: Mapping[int, int] | np.ndarray, heldout: Mapping[str, HeldOut], *,
           parents: Mapping[int, Sequence[tuple[int, int]]], base: set[int], added: set[int], merged: set[int],
           n_rows: int, thresholds: Sequence[int], seed: int, n_boot: int, english_code: Sequence[str],
           foreign: Sequence[str]) -> tuple[dict, dict[int, set[int]]]:
    """Compute every number the pre-registration asks for, except the saving (see `projected_saving`).

    Returns the results and the kept set at each threshold. `merged` is the set of merged token ids,
    which is the floor's pool. The ceiling is the full vocabulary: bytes, merged tokens and added
    tokens. It is computed rather than assumed, and it must come out as 1.0, or the id space is wrong.
    """
    always = base | added
    ceiling_mask = mask_of(base | merged | added, n_rows)
    ceiling = {s: score(h, ceiling_mask) for s, h in heldout.items()}
    for s, c in ceiling.items():
        if c["coverage"] != 1.0 or c["unchanged"] != 1.0:
            raise AssertionError(f"{s}: the full vocabulary does not cover every held-out token: {c}")
    per_t: dict[str, dict] = {}
    kept_sets: dict[int, set[int]] = {}
    for t in thresholds:
        kept, parts = kept_set(build_counts, t, parents, always)
        n_checked = assert_closed(kept, parents, base, added)
        floor = random_floor(len(kept), always, merged, f"a60a1-floor-{seed}-{t}")
        kept_mask, floor_mask = mask_of(kept, n_rows), mask_of(floor, n_rows)
        sources = {}
        for s, h in heldout.items():
            cell = score(h, kept_mask)
            ci = bootstrap_ci(h, kept_mask, n_boot, f"a60a1-boot-{seed}-{t}-{s}")
            if ci:
                cell.update(ci)
            sources[s] = {"census": cell, "floor": score(h, floor_mask)}
        pooled_tokens = sum(sources[s]["census"]["n_tokens"] for s in english_code)
        pooled_docs = sum(sources[s]["census"]["n_docs"] for s in english_code)
        pool = {"coverage": sum(sources[s]["census"]["coverage"] * sources[s]["census"]["n_tokens"]
                                for s in english_code) / pooled_tokens,
                "unchanged": sum(sources[s]["census"]["n_unchanged"] for s in english_code) / pooled_docs,
                "n_tokens": pooled_tokens, "n_docs": pooled_docs,
                "note": "every held-out English and code source pooled, token-weighted; read the sources first"}
        per_t[str(t)] = {
            "n_kept": len(kept), **parts, "n_closure_checked": n_checked, "n_floor": len(floor),
            "sources": sources, "pool_english_code": pool,
            "mutant1": mutant1({s: sources[s]["census"]["coverage"] for s in english_code},
                               {s: sources[s]["floor"]["coverage"] for s in english_code}),
            "mutant2": mutant2({s: sources[s]["census"]["unchanged"] for s in foreign}),
            "go": go_rule(len(kept), {s: sources[s]["census"]["coverage"] for s in english_code}),
        }
        kept_sets[t] = kept
    return {"ceiling": ceiling, "thresholds": per_t, "verdict": verdict(per_t)}, kept_sets


def verdict(per_t: Mapping[str, dict]) -> dict:
    """Read the census as the pre-registration says: a mutant that fails voids it, else go if some threshold passes.

    The reading is strict: one failing mutant cell, at any threshold and in any source, voids the
    census, because the pre-registration attaches no threshold to its mutants.
    """
    m1 = [(t, s) for t, r in per_t.items() for s, c in r["mutant1"].items() if not c["pass"]]
    m2 = [(t, s) for t, r in per_t.items() for s, c in r["mutant2"].items() if not c["pass"]]
    void = bool(m1 or m2)
    go_t = [int(t) for t, r in per_t.items() if r["go"]["go"]]
    go = (not void) and bool(go_t)
    if void:
        decision = "void: a mutant check failed, so the census is read as nothing"
    elif go:
        decision = f"go to A60a2 (the go rule holds at threshold(s) {go_t})"
    else:
        decision = "A60a stops: no threshold meets the go rule; the English-only route is SmolLM2's family or A60c"
    return {"mutant1_failures": [list(x) for x in m1], "mutant2_failures": [list(x) for x in m2],
            "void": void, "go_thresholds": go_t, "go": go, "decision": decision}


# ---- the saving in Qwen3-1.7B (pure) ----------------------------------------------------------


def qwen3_unique_params(cfg: Mapping) -> int:
    """Count Qwen3ForCausalLM's parameters once each; a tied output layer is the embedding, so it is not counted twice.

    Per layer: the q, k, v and o projections (with biases when attention_bias is set), the per-head
    q and k RMSNorms (Qwen3's; a Llama-architecture config such as MiniCPM5-2B's has none), the gated MLP
    and two RMSNorms. Then the final norm, the embedding, and an untied head if there is one.
    """
    h = int(cfg["hidden_size"])
    hd = int(cfg.get("head_dim") or h // int(cfg["num_attention_heads"]))
    q = int(cfg["num_attention_heads"]) * hd
    kv = int(cfg["num_key_value_heads"]) * hd
    bias = (q + 2 * kv + h) if cfg.get("attention_bias", False) else 0
    qk_norm = 2 * hd if cfg.get("model_type", "qwen3") == "qwen3" else 0
    attention = h * q + 2 * h * kv + q * h + bias + qk_norm
    mlp = 3 * h * int(cfg["intermediate_size"])
    layer = attention + mlp + 2 * h
    embedding = int(cfg["vocab_size"]) * h
    return int(cfg["num_hidden_layers"]) * layer + h + embedding * (1 if cfg["tie_word_embeddings"] else 2)


def projected_saving(n_kept: int, cfg: Mapping) -> dict:
    """Compute the saving: rows dropped × hidden × 2 bytes per embedding matrix, and its share of the unique parameters.

    With a tied output layer there is one such matrix; an untied one is a second.
    """
    rows, hidden, tied = int(cfg["vocab_size"]), int(cfg["hidden_size"]), bool(cfg["tie_word_embeddings"])
    dropped = rows - n_kept
    if dropped < 0:
        raise ValueError(f"{n_kept} kept ids exceed the model's {rows} rows")
    matrices = 1 if tied else 2
    params = dropped * hidden * matrices
    unique = qwen3_unique_params(cfg)
    return {"rows": rows, "rows_kept": n_kept, "rows_dropped": dropped, "hidden": hidden,
            "tie_word_embeddings": tied, "matrices": matrices, "params_saved": params,
            "bytes_saved_bf16": params * BYTES_PER_PARAM, "mib_saved_bf16": params * BYTES_PER_PARAM / 2**20,
            "unique_params": unique, "share_of_unique_params": params / unique,
            "unique_params_after": unique - params}


# ---- the trimmed tokenizer (pure JSON; loading it needs tokenizers) ----------------------------


def trimmed_tokenizer_json(tok: Mapping, kept: set[int]) -> tuple[dict, dict[int, int]]:
    """Cut Qwen's tokenizer to `kept` and renumber it 0..n-1 in the original order, with the added tokens last.

    The added tokens go last because tokenizers numbers them after the model's vocabulary; given gaps
    in the ids it renumbers them itself and collides with kept ids. The trimmed tokenizer keeps the
    merges whose result is kept, and every added token. Returns the JSON and the map from old ids to
    new ones.
    """
    model = tok["model"]
    vocab = model["vocab"]
    added = sorted(tok["added_tokens"], key=lambda a: a["id"])
    added_ids = {a["id"] for a in added}
    if added_ids - kept:
        raise ValueError(f"added tokens are not kept: {sorted(added_ids - kept)}")
    in_vocab = set(vocab.values())
    # Added tokens the BPE vocabulary lists too (MiniCPM5's 22, ids 0-21; Qwen3 has none) keep their own ids, first:
    # a post-processor names them by id (MiniCPM5's template adds <s>, id 0). The other added tokens go last.
    specials = sorted(i for i in added_ids if i in in_vocab)
    if specials != list(range(len(specials))):
        raise ValueError("the added tokens the vocabulary lists are not its first ids, so they cannot keep them")
    extra = [a for a in added if a["id"] not in in_vocab]
    if extra and min(a["id"] for a in extra) <= max(vocab.values()):
        raise ValueError("an added token's id lies inside the model's vocabulary")
    post = tok.get("post_processor") or {}
    if post and post.get("type") != "ByteLevel":
        named = {i for s in (post.get("special_tokens") or {}).values() for i in s.get("ids", [])}
        # a template is kept only when it names its ids and every one is a special that keeps its id
        if post.get("type") != "TemplateProcessing" or not named or not named <= set(specials):
            raise NotImplementedError(f"a {post.get('type')} post-processor names ids that would need renumbering")
    regular_kept = sorted(i for i in kept if i not in added_ids)
    stray = [i for i in regular_kept if i not in in_vocab]
    if stray:
        raise ValueError(f"kept ids that are not tokens: {stray[:5]}")
    new = {old: n for n, old in enumerate(specials + regular_kept)}
    for k, a in enumerate(extra):
        new[a["id"]] = len(specials) + len(regular_kept) + k
    pairs = parse_merges(model["merges"])
    merges = [m for m, (a, b) in zip(model["merges"], pairs) if vocab[a + b] in kept]
    out = dict(tok)
    out["model"] = dict(model, vocab={t: new[i] for t, i in vocab.items() if i in kept}, merges=merges)
    out["added_tokens"] = [dict(a, id=new[a["id"]]) for a in added]
    return out, new


# ---- I/O: files, fetches, sources --------------------------------------------------------------


def http_get(url: str, *, tries: int = 7, pause: float = 2.0, timeout: float = 120.0) -> bytes:
    """GET with a retry on 429, 5xx and network errors, backing off exponentially (Retry-After wins)."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            retry_after = e.headers.get("Retry-After") if e.headers else None
            wait = float(retry_after) if retry_after and retry_after.isdigit() else pause * 2 ** attempt
            reason = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            wait, reason = pause * 2 ** attempt, type(e).__name__
        if attempt + 1 < tries:
            say(f"  {reason} from {url[:90]}; retry {attempt + 1}/{tries - 1} in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"{url}: gave up after {tries} tries")


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(http_get(url))
    tmp.replace(dest)
    return dest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"


def hf_file(name: str, data_dir: Path, *, repo: str = MODEL, rev: str = REVISION, fetch: bool = True) -> Path | None:
    """Return the file at the pinned revision: the local Hugging Face snapshot if it holds the file, else a copy in data/a60/hf/.

    The copy is downloaded once (with `fetch`). Without `fetch`, the function returns None when the
    file is in neither place.
    """
    snap = hf_cache_dir() / f"models--{repo.replace('/', '--')}" / "snapshots" / rev / name
    if snap.is_file():
        return snap
    dest = data_dir / "hf" / repo.replace("/", "--") / rev / name
    if dest.is_file():
        return dest
    if not fetch:
        return None
    say(f"{name}: not in the Hugging Face cache; fetching it at revision {rev[:12]}")
    return download(HF_RESOLVE.format(repo=repo, rev=rev, name=name), dest)


def read_fineweb_cache(cache: Path) -> list[dict]:
    """Read the cached rows. A last line cut short by a dead run is dropped and the file rewritten without it."""
    if not cache.is_file():
        return []
    lines = cache.read_text(encoding="utf-8").split("\n")
    rows: list[dict] = []
    for n, line in enumerate(lines):
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if any(rest for rest in lines[n + 1:]):
                raise
            say(f"  {cache.name}: dropping a cut-off last line")
            cache.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            break
    for n, r in enumerate(rows):
        if r["row_idx"] != n:
            raise ValueError(f"{cache}: row {n} holds row_idx {r['row_idx']}; delete the cache and fetch again")
    return rows


def fetch_fineweb(cache: Path, cap_bytes: int, page: int, pause: float) -> list[dict]:
    """Return FineWeb-Edu sample-10BT's first rows, in order, until `cap_bytes` of text.

    Those rows are the first row groups of the split's first shard (0000.parquet, 2.15 GB). They are
    read through the datasets-server rows API because pyarrow is not installed. Each row is cached on
    its own line, so a re-run, or a run that died, fetches only what is missing. A row whose text the
    API truncates is asked for alone; if the text is still truncated, the row is recorded as skipped,
    never used cut.
    """
    rows = read_fineweb_cache(cache)
    total = sum(len(r["text"].encode("utf-8")) for r in rows if r.get("text") is not None)
    if total >= cap_bytes:
        say(f"fineweb_edu: {len(rows):,} cached rows, {total / MB:.1f} MB; nothing to fetch")
        return rows
    say(f"fineweb_edu: {len(rows):,} cached rows, {total / MB:.1f} MB; fetching to {cap_bytes / MB:.0f} MB")
    cache.parent.mkdir(parents=True, exist_ok=True)
    pages = 0
    with cache.open("a", encoding="utf-8") as f:
        while total < cap_bytes:
            data = json.loads(http_get(FINEWEB_ROWS_URL.format(offset=len(rows), length=page)))
            got = data.get("rows") or []
            if not got:
                raise RuntimeError(f"the rows API returned no rows at offset {len(rows)}")
            for r in got:
                if r["row_idx"] != len(rows):
                    raise RuntimeError(f"expected row {len(rows)}, got {r['row_idx']}")
                row = r["row"]
                rec = {"row_idx": r["row_idx"], "id": row["id"], "dump": row.get("dump"), "text": row["text"]}
                if "text" in (r.get("truncated_cells") or []):
                    single = json.loads(http_get(FINEWEB_ROWS_URL.format(offset=r["row_idx"], length=1)))["rows"][0]
                    if "text" in (single.get("truncated_cells") or []):
                        rec["text"], rec["truncated"] = None, True
                    else:
                        rec["text"] = single["row"]["text"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows.append(rec)
                if rec["text"] is not None:
                    total += len(rec["text"].encode("utf-8"))
            f.flush()
            pages += 1
            if pages % 10 == 0:
                say(f"  fineweb_edu: {len(rows):,} rows, {total / MB:.1f} MB")
            time.sleep(pause)
    say(f"fineweb_edu: {len(rows):,} rows cached, {total / MB:.1f} MB")
    return rows


def fineweb_docs(rows: Sequence[dict]) -> tuple[list[Doc], dict]:
    docs = [Doc(r["id"], r["text"]) for r in rows if r.get("text") is not None]
    dumps = sorted({r.get("dump") for r in rows if r.get("dump")})
    return docs, {"rows_read": len(rows), "rows_truncated_skipped": sum(1 for r in rows if r.get("truncated")),
                  "dumps": dumps, "url": FINEWEB_ROWS_URL.split("&offset")[0]}


def stdlib_docs(root: Path) -> tuple[list[Doc], dict]:
    """Return every *.py file under the standard library's root, skipping site-packages and any file that is not valid UTF-8."""
    docs, not_utf8, skipped_pkgs = [], [], 0
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root)
        if any(part in ("site-packages", "dist-packages") for part in rel.parts):
            skipped_pkgs += 1
            continue
        if not p.is_file():
            continue
        try:
            text = p.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            not_utf8.append(rel.as_posix())
            continue
        docs.append(Doc(rel.as_posix(), text))
    return docs, {"root": str(root), "python": sys.version.split()[0], "files_not_utf8": not_utf8,
                  "files_in_site_packages_skipped": skipped_pkgs}


def longmemeval_docs(path: Path) -> tuple[list[Doc], dict]:
    """Return one document per chat session (its id is the session id): every turn's content, joined by blank lines."""
    data = json.loads(path.read_text(encoding="utf-8"))
    docs = []
    for e in data:
        for sid, session in zip(e["haystack_session_ids"], e["haystack_sessions"], strict=True):
            docs.append(Doc(sid, "\n\n".join(turn["content"] for turn in session)))
    return docs, {"file": rel(path), "questions": len(data), "sessions_read": len(docs)}


def babilong_docs(root: Path) -> tuple[list[Doc], dict]:
    """Return one document per sample: its input and its question (the answer is a word from the input)."""
    def length(p: Path) -> int:
        return int(p.stem.rstrip("k") or 0)
    files = sorted(root.glob("*.json"), key=length)
    if not files:
        raise FileNotFoundError(f"no BABILong files under {root}")
    docs = []
    for p in files:
        for n, row in enumerate(json.loads(p.read_text(encoding="utf-8"))):
            docs.append(Doc(f"{p.stem}/{n}", f"{row['input']}\n{row['question']}"))
    return docs, {"dir": rel(root), "files": [p.name for p in files]}


def templama_docs(path: Path) -> tuple[list[Doc], dict]:
    """Return one document per row: the cloze filled with the first answer's own spelling.

    That spelling is `original_name` when the row has one, the rule of `jepa.benchmarks.templama`'s
    `Row.statement`. Years that repeat a statement repeat its text, so `dedupe` keeps one copy.
    """
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        first = row["answer"][0]
        name = first.get("original_name") or first["name"]
        name = name[0] if isinstance(name, list) else name
        docs.append(Doc(row["id"], row["query"].replace("_X_", name)))
    return docs, {"file": rel(path), "rows": len(docs)}


def flores_devtest(archive: Path, langs: Sequence[str]) -> dict[str, list[Doc]]:
    """Read FLORES-200 devtest, one document per sentence, straight from the archive (nothing is extracted)."""
    want = {f"devtest/{lang}.devtest": lang for lang in langs}
    out: dict[str, list[Doc]] = {}
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf:
            key = "/".join(m.name.split("/")[-2:])
            if m.isfile() and key in want:
                text = tf.extractfile(m).read().decode("utf-8")
                lang = want[key]
                out[lang] = [Doc(f"{lang}/{n}", line.rstrip("\r"))
                             for n, line in enumerate(text.split("\n"), 1) if line.strip()]
    missing = set(langs) - set(out)
    if missing:
        raise FileNotFoundError(f"{archive}: no devtest file for {sorted(missing)}")
    return out


# ---- encoding ----------------------------------------------------------------------------------


def encode_docs(tokenizer, docs: Sequence[Doc], batch_bytes: int = 4 * MB) -> Iterator[list[int]]:
    """Yield each document's ids in order, encoding in batches of about `batch_bytes` with no special tokens added."""
    encode = getattr(tokenizer, "encode_batch_fast", tokenizer.encode_batch)
    batch: list[str] = []
    size = 0
    for d in docs:
        batch.append(d.text)
        size += len(d.text)
        if size >= batch_bytes:
            for e in encode(batch, add_special_tokens=False):
                yield e.ids
            batch, size = [], 0
    if batch:
        for e in encode(batch, add_special_tokens=False):
            yield e.ids


@dataclass
class Sample:
    """A held-out document kept with its text and its ids, for the trimmed tokenizer's reproduction check."""
    source: str
    id: str
    text: str
    ids: list[int]


def pick_samples(source: str, docs: Sequence[Doc], seed: int, max_docs: int, max_bytes: int) -> set[int]:
    """Pick seeded indices of up to `max_docs` documents and `max_bytes` of text for the reproduction check."""
    order = list(range(len(docs)))
    random.Random(f"a60a1-repro-{seed}-{source}").shuffle(order)
    out, total = set(), 0
    for i in order:
        if len(out) >= max_docs:
            break
        n = len(docs[i].text.encode("utf-8"))
        if total + n > max_bytes:
            continue
        out.add(i)
        total += n
    return out


def check_reproduction(tokenizer_cls, tok_json: Mapping, kept: set[int], samples: Sequence[Sample]) -> dict:
    """Re-encode, with the trimmed tokenizer, each sampled held-out document whose ids are all kept, and check it gets its original ids, renumbered.

    This checks the premise behind "documents left unchanged". A trimmed tokenizer that drifts on even
    one such document means the closure is wrong, and the census's documents-unchanged number would
    not mean what the pre-registration says.
    """
    tj, new = trimmed_tokenizer_json(tok_json, kept)
    tt = tokenizer_cls.from_str(json.dumps(tj, ensure_ascii=False))
    for a in tok_json["added_tokens"]:
        if tt.token_to_id(a["content"]) != new[a["id"]]:
            raise AssertionError(f"the trimmed tokenizer numbers {a['content']!r} {tt.token_to_id(a['content'])}, "
                                 f"not {new[a['id']]}")
    per_source: dict[str, dict] = {}
    todo = [s for s in samples if all(i in kept for i in s.ids)]
    encode = getattr(tt, "encode_batch_fast", tt.encode_batch)
    got = encode([s.text for s in todo], add_special_tokens=False) if todo else []
    for s in samples:
        per_source.setdefault(s.source, {"n_sampled": 0, "n_checked": 0, "n_mismatch": 0, "first_mismatch": None})
        per_source[s.source]["n_sampled"] += 1
    for s, e in zip(todo, got):
        cell = per_source[s.source]
        cell["n_checked"] += 1
        if e.ids != [new[i] for i in s.ids]:
            cell["n_mismatch"] += 1
            cell["first_mismatch"] = cell["first_mismatch"] or s.id
    return {"trimmed_vocab_size": tt.get_vocab_size(with_added_tokens=True), "n_merges_kept": len(tj["model"]["merges"]),
            "sources": per_source, "n_checked": sum(c["n_checked"] for c in per_source.values()),
            "n_mismatch": sum(c["n_mismatch"] for c in per_source.values())}


# ---- reports -----------------------------------------------------------------------------------


def write_md(path: Path, res: dict) -> None:
    v = res["verdict"]
    ts = list(res["thresholds"])
    word = "VOID" if v["void"] else ("GO" if v["go"] else "NO GO")
    model = res["vocabulary"]["model"]
    own = model == MODEL
    lines = [
        "# A60a1: the English census of Qwen3's vocabulary" if own else
        f"# The English census of {model}'s vocabulary (A60a1's method)",
        "",
        f"Written by `scripts/a60_vocab_census.py` (config `{res['config']}`) on {res['written']}. Every number"
        f" is in `{res['outputs']['json']}`; "
        + ("the pre-registration is `docs/plan/endgame.md`, \"A60a1, pre-registered 2026-10-11\"." if own else
           "a reading by A60a1's method and go rule, not a pre-registration of its own."),
        f"Tokenizer sha256 `{res['inputs']['tokenizer_sha256'][:16]}`, seed {res['inputs']['seed']}, runtime"
        f" {res['runtime_s']:.0f} s.",
        "",
        f"**{word}.** {v['decision']}." if own else
        f"**{word}** by A60a1's go rule (at most {MAX_KEPT:,} ids and coverage of at least {MIN_COVERAGE} on every"
        " held-out English and code source), read here as a costing, not a gate.",
        "",
        f"## Kept sets and the projected saving in {'Qwen3-1.7B' if own else model}",
        "",
        "| threshold | kept ids | seen ≥ t | added by closure | rows dropped | saved (bf16) | share of unique params | go |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in ts:
        r, s = res["thresholds"][t], res["saving"][t]
        lines.append(f"| {t} | {r['n_kept']:,} | {r['n_seen']:,} | {r['n_added_by_closure']:,} | {s['rows_dropped']:,}"
                     f" | {s['mib_saved_bf16']:.0f} MiB | {s['share_of_unique_params']:.1%} | {'yes' if r['go']['go'] else 'no'} |")
    s0 = res["saving"][ts[0]]
    lines += ["", f"Rows are the config's {s0['rows']:,} (hidden {s0['hidden']:,}, tied embeddings: {s0['tie_word_embeddings']});"
              f" unique parameters {s0['unique_params']:,}. Go needs at most {MAX_KEPT:,} ids and coverage of at least"
              f" {MIN_COVERAGE} on every held-out English and code source.", "",
              "## Occurrence coverage, per held-out source", "",
              "Census (95 % interval over documents) beside the random floor of the same size. The ceiling, the full"
              " vocabulary, is 1.0 on every source.", "",
              "| source | docs | tokens | " + " | ".join(f"t={t}" for t in ts) + " | " + " | ".join(f"floor t={t}" for t in ts) + " |",
              "|---|---|---|" + "---|" * (2 * len(ts))]
    for src in res["thresholds"][ts[0]]["sources"]:
        c0 = res["thresholds"][ts[0]]["sources"][src]["census"]
        cells = []
        for t in ts:
            c = res["thresholds"][t]["sources"][src]["census"]
            ci = c.get("coverage_ci95")
            cells.append(f"{c['coverage']:.5f}" + (f" ({ci[0]:.5f}–{ci[1]:.5f})" if ci else ""))
        floors = [f"{res['thresholds'][t]['sources'][src]['floor']['coverage']:.3f}" for t in ts]
        lines.append(f"| {src} | {c0['n_docs']:,} | {c0['n_tokens']:,} | " + " | ".join(cells) + " | " + " | ".join(floors) + " |")
    lines += ["", "## Documents unchanged (every id kept), per held-out source", "",
              "| source | " + " | ".join(f"t={t}" for t in ts) + " |", "|---|" + "---|" * len(ts)]
    for src in res["thresholds"][ts[0]]["sources"]:
        cells = [f"{res['thresholds'][t]['sources'][src]['census']['unchanged']:.3f}" for t in ts]
        lines.append(f"| {src} | " + " | ".join(cells) + " |")
    lines += ["", "## Mutant checks", "",
              f"Mutant 1 (the random set's coverage at least {MUTANT1_GAP} below the census's, every English and code"
              f" source): smallest gap " + ", ".join(
                  f"t={t} {min(c['gap'] for c in res['thresholds'][t]['mutant1'].values()):.3f}" for t in ts)
              + f"; {'pass' if not v['mutant1_failures'] else 'FAIL at ' + str(v['mutant1_failures'])}.",
              "",
              f"Mutant 2 (under half of the FLORES devtest sentences unchanged in Russian, Chinese and Arabic): "
              + "; ".join(f"t={t} " + ", ".join(f"{s.split('_')[1]} {c['unchanged']:.3f}"
                                                  for s, c in res["thresholds"][t]["mutant2"].items()) for t in ts)
              + f"; {'pass' if not v['mutant2_failures'] else 'FAIL at ' + str(v['mutant2_failures'])}.",
              "",
              "Reproduction (the run's own check of the premise, not a pre-registered bar): the trimmed tokenizer re-encodes"
              " every sampled held-out document whose ids are all kept to the same ids, renumbered: "
              + ", ".join(f"t={t} {res['reproduction'][t]['n_checked']:,} checked, {res['reproduction'][t]['n_mismatch']} differ"
                          for t in ts) + ".",
              ""]
    if res.get("misses"):
        t0 = ts[0]
        lines += [f"## What the kept set misses at t={t0} (a diagnostic, not a bar)", "",
                  "| source | tokens not kept | ids not kept | ASCII share | most frequent not kept (count) |",
                  "|---|---|---|---|---|"]
        for src, m in res["misses"][t0].items():
            share = "" if m["ascii_share_of_not_kept"] is None else f"{m['ascii_share_of_not_kept']:.2f}"
            top = ", ".join(f"`{json.dumps(x['text'], ensure_ascii=False)[1:-1].replace('|', '¦').replace('`', 'ˋ')}` ({x['count']})"
                            for x in m["top_not_kept"][:6])
            lines.append(f"| {src} | {m['n_tokens_not_kept']:,} | {m['n_ids_not_kept']:,} | {share} | {top} |")
        lines.append("")
    lines += ["## Inputs", "", "| source | split | docs | MB of text | tokens |", "|---|---|---|---|---|"]
    for src, splits in res["inputs"]["sources"].items():
        for split, f in splits.items():
            if isinstance(f, dict) and "n_docs" in f:
                lines.append(f"| {src} | {split} | {f['n_docs']:,} | {f['n_bytes'] / MB:.1f} | {f.get('n_tokens', 0):,} |")
    if res.get("deviations"):
        lines += ["", "## Deviations from the pre-registration", ""] + [f"- {d}" for d in res["deviations"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- the run -----------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL, help="the Hub model whose tokenizer.json and config.json are read")
    ap.add_argument("--revision", default=REVISION, help="its pinned snapshot")
    ap.add_argument("--kept-dir", default="", help="where the kept ids go (default: --data-dir); another model's run "
                    "must not overwrite A60a1's data/a60/kept_t*.json")
    ap.add_argument("--config", default="configs/a60a1.json", help="the config that records this run's arguments")
    ap.add_argument("--cap-mb", type=float, default=50.0, help="text per source, in MB (10^6 bytes of UTF-8)")
    ap.add_argument("--thresholds", default=",".join(map(str, THRESHOLDS)))
    ap.add_argument("--data-dir", default="data/a60")
    ap.add_argument("--json", default="docs/log/a60a1.json")
    ap.add_argument("--md", default="docs/log/a60a1.md")
    ap.add_argument("--stdlib", default=sysconfig.get_paths()["stdlib"])
    ap.add_argument("--longmemeval", default="data/longmemeval/longmemeval_oracle.json")
    ap.add_argument("--babilong", default="data/babilong/qa1")
    ap.add_argument("--templama", default="data/templama/test_with_aliases.json")
    ap.add_argument("--fineweb-page", type=int, default=100, help="rows a request (the API's maximum is 100)")
    ap.add_argument("--fetch-pause", type=float, default=0.5, help="seconds between FineWeb-Edu requests")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--repro-docs", type=int, default=500, help="held-out documents a source kept for the reproduction check")
    ap.add_argument("--repro-mb", type=float, default=5.0)
    ap.add_argument("--threads", type=int, default=2, help="tokenizers' encoding threads (RAYON_NUM_THREADS)")
    return ap.parse_args(argv)


def resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def main(argv: Sequence[str] | None = None) -> int:
    global _T0
    _T0 = time.time()
    args = parse_args(argv)
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))
    os.environ.setdefault("RAYON_RS_NUM_CPUS", str(args.threads))
    thresholds = sorted({int(x) for x in str(args.thresholds).split(",") if x.strip()})
    cap = int(args.cap_mb * MB)
    data_dir = resolve(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    kept_dir = resolve(args.kept_dir) if args.kept_dir else data_dir
    kept_dir.mkdir(parents=True, exist_ok=True)
    tok_path = hf_file("tokenizer.json", data_dir, repo=args.model, rev=args.revision)
    cfg_path = hf_file("config.json", data_dir, repo=args.model, rev=args.revision)
    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if tok_json["model"]["type"] != "BPE" or cfg.get("model_type") not in ("qwen3", "llama"):
        raise SystemExit("expected a byte-level BPE tokenizer and a qwen3 or llama config")
    vocab = tok_json["model"]["vocab"]
    parents = merge_parents(vocab, parse_merges(tok_json["model"]["merges"]))
    added = {a["id"] for a in tok_json["added_tokens"]}
    regular = set(vocab.values())
    # A tokenizer may list its special tokens in the BPE vocabulary as well (MiniCPM5's <s>, </s>, the tool-call and
    # FIM tokens; Qwen3's never are). No merge builds them and no byte text produces them, so they are added tokens,
    # always kept, and neither byte symbols nor merged tokens.
    specials = added & regular
    base = base_ids(vocab, parents) - specials
    alphabet = {vocab[c] for c in byte_alphabet().values()}
    if base != alphabet or len(base) != 256:
        raise SystemExit(f"the tokens no merge builds ({len(base)}) are not the 256 byte symbols")
    merged = regular - base - specials
    n_rows = int(cfg["vocab_size"])
    if max(regular | added) >= n_rows:
        raise SystemExit("a token id lies past the model's rows")
    unique = qwen3_unique_params(cfg)
    say(f"tokenizer {tok_path} ({len(regular):,} tokens = {len(base)} bytes + {len(merged):,} merged; "
        f"{len(added)} added); model rows {n_rows:,}, hidden {cfg['hidden_size']}, tied {cfg['tie_word_embeddings']}, "
        f"unique params {unique:,}")

    import tokenizers  # the only third-party import beyond numpy, and only here

    tokenizer = tokenizers.Tokenizer.from_file(str(tok_path))
    if tokenizer.get_vocab_size(with_added_tokens=True) != len(regular | added):
        raise SystemExit("the tokenizers library reads a different vocabulary size from the JSON")

    flores_path = data_dir / "flores200_dataset.tar.gz"
    if not flores_path.is_file():
        say("flores: fetching the FLORES-200 archive (about 25 MB)")
        download(FLORES_URL, flores_path)
    flores = flores_devtest(flores_path, ["eng_Latn", *FOREIGN.values()])

    loaders = {
        "fineweb_edu": lambda: fineweb_docs(fetch_fineweb(data_dir / "fineweb_edu.jsonl", cap, args.fineweb_page,
                                                          args.fetch_pause)),
        "stdlib": lambda: stdlib_docs(resolve(args.stdlib)),
        "longmemeval": lambda: longmemeval_docs(resolve(args.longmemeval)),
        "babilong_qa1": lambda: babilong_docs(resolve(args.babilong)),
        "templama": lambda: templama_docs(resolve(args.templama)),
        "flores_eng": lambda: (flores["eng_Latn"], {"archive": FLORES_URL, "file": "devtest/eng_Latn.devtest"}),
        **{name: (lambda lang=lang: (flores[lang], {"archive": FLORES_URL, "file": f"devtest/{lang}.devtest"}))
           for name, lang in FOREIGN.items()},
    }

    build_counts = np.zeros(n_rows, dtype=np.int64)
    heldout: dict[str, HeldOut] = {}
    samples: list[Sample] = []
    hashes: dict[str, dict[str, dict[str, str]]] = {"build": {}, "heldout": {}}
    sources_info: dict[str, dict] = {}
    for source, load in loaders.items():
        t_src = time.time()
        raw, info = load()
        docs, dd = dedupe(raw)
        del raw
        # FineWeb-Edu is "the first row groups of one shard": its cap is a prefix. Every other cap is seeded.
        capped = cap_docs(docs, cap, None if source == "fineweb_edu" else args.seed, source)
        info.update(dedupe=dd, n_after_cap=len(capped), cap_bytes=cap)
        del docs
        parts = split_docs(source, capped, args.seed) if source in SPLIT_SOURCES else {"heldout": capped}
        del capped
        for split, part in parts.items():
            fp = fingerprint(part)
            hashes[split][source] = {d.id: text_hash(d.text) for d in part}
            n_tokens = 0
            if split == "build":
                batch_ids: list[int] = []
                for ids in encode_docs(tokenizer, part):
                    batch_ids.extend(ids)
                    n_tokens += len(ids)
                    if len(batch_ids) > 4_000_000:
                        build_counts += np.bincount(np.asarray(batch_ids, dtype=np.int64), minlength=n_rows)
                        batch_ids = []
                if batch_ids:
                    build_counts += np.bincount(np.asarray(batch_ids, dtype=np.int64), minlength=n_rows)
            else:
                held = HeldOut()
                keep = pick_samples(source, part, args.seed, args.repro_docs, int(args.repro_mb * MB))
                for i, ids in enumerate(encode_docs(tokenizer, part)):
                    held.add(ids)
                    n_tokens += len(ids)
                    if i in keep:
                        samples.append(Sample(source, part[i].id, part[i].text, list(ids)))
                heldout[source] = held.freeze()
            fp["n_tokens"] = n_tokens
            info[split] = fp
            say(f"{source} {split}: {fp['n_docs']:,} docs, {fp['n_bytes'] / MB:.1f} MB, {n_tokens:,} tokens"
                f" ({time.time() - t_src:.0f}s)")
        sources_info[source] = info
        del parts

    disjoint = assert_disjoint(hashes["build"], hashes["heldout"])
    del hashes
    say(f"build and held-out are disjoint by id and by text ({disjoint['heldout_docs_checked']:,} held-out docs checked "
        f"against {disjoint['build_docs']:,} build docs)")
    build_total = int(build_counts.sum())
    say(f"build: {build_total:,} tokens, {int((build_counts > 0).sum()):,} distinct ids")

    english_code = [s for s in ENGLISH_CODE if s in heldout]
    res, kept_sets = census(build_counts, heldout, parents=parents, base=base, added=added, merged=merged,
                            n_rows=n_rows, thresholds=thresholds, seed=args.seed, n_boot=args.n_boot,
                            english_code=english_code, foreign=[s for s in FOREIGN if s in heldout])
    for t in thresholds:
        r = res["thresholds"][str(t)]
        say(f"t={t}: kept {r['n_kept']:,} (seen {r['n_seen']:,}, closure +{r['n_added_by_closure']:,}); coverage "
            + ", ".join(f"{s} {r['sources'][s]['census']['coverage']:.5f}" for s in english_code)
            + f"; go {r['go']['go']}")
    texts, ascii_ids = token_texts(vocab, tok_json["added_tokens"])
    ascii_mask = mask_of(ascii_ids, n_rows)
    misses = {str(t): {s: miss_profile(h, mask_of(kept_sets[t], n_rows), ascii_mask, texts) for s, h in heldout.items()}
              for t in thresholds}

    reproduction = {}
    for t in thresholds:
        reproduction[str(t)] = check_reproduction(tokenizers.Tokenizer, tok_json, kept_sets[t], samples)
        say(f"t={t}: the trimmed tokenizer ({reproduction[str(t)]['trimmed_vocab_size']:,} ids) reproduced "
            f"{reproduction[str(t)]['n_checked'] - reproduction[str(t)]['n_mismatch']:,} of "
            f"{reproduction[str(t)]['n_checked']:,} sampled unchanged held-out documents")

    saving = {str(t): projected_saving(len(kept_sets[t]), cfg) for t in thresholds}
    tok_sha = sha256_file(tok_path)
    for t in thresholds:
        out = kept_dir / f"kept_t{t}.json"
        out.write_text(json.dumps({"threshold": t, "tokenizer_sha256": tok_sha, "model": args.model, "revision": args.revision,
                                   "seed": args.seed, "n_kept": len(kept_sets[t]), "ids": sorted(kept_sets[t])}),
                       encoding="utf-8")

    result = {
        "row": "A60a1" if args.model == MODEL else f"A60a1's census on {args.model}",
        "preregistration": "docs/plan/endgame.md, 'A60a1, pre-registered 2026-10-11'" if args.model == MODEL else None,
        "outputs": {"json": args.json, "md": args.md},
        "script": "scripts/a60_vocab_census.py",
        "config": args.config,
        "written": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "runtime_s": None,
        "verdict": res["verdict"],
        "rules": {"max_kept": MAX_KEPT, "min_coverage": MIN_COVERAGE, "mutant1_gap": MUTANT1_GAP,
                  "mutant2_max_unchanged": MUTANT2_MAX_UNCHANGED, "thresholds": thresholds,
                  "english_code_sources": english_code, "mutant2_sources": FOREIGN,
                  "go_reads": "point estimates, as pre-registered; the 95 % intervals are reported beside them",
                  "void_reads": "any failing mutant cell at any threshold voids the census (strict reading)"},
        "vocabulary": {"model": args.model, "revision": args.revision, "tokenizer_tokens": len(regular),
                       "byte_tokens": len(base), "merged_tokens": len(merged), "added_tokens": len(added),
                       "specials_in_vocab": len(specials), "tokenizer_ids": len(regular | added),
                       "model_rows": n_rows, "rows_no_token_uses": n_rows - len(regular | added),
                       "unique_params_from_config": unique,
                       # the documented count is Qwen3-1.7B's; another model's is not checked against it
                       "unique_params_documented": UNIQUE_PARAMS_DOCUMENTED if args.model == MODEL else None,
                       "unique_params_agree": (unique == UNIQUE_PARAMS_DOCUMENTED) if args.model == MODEL else None},
        "build": {"n_tokens": build_total, "n_distinct_ids": int((build_counts > 0).sum()),
                  "sources": list(SPLIT_SOURCES)},
        "thresholds": res["thresholds"],
        "misses": misses,
        "ceiling": res["ceiling"],
        "saving": saving,
        "reproduction": reproduction,
        "disjoint": disjoint,
        "kept_files": {str(t): rel(kept_dir / f"kept_t{t}.json") for t in thresholds},
        "inputs": {"tokenizer": rel(tok_path), "tokenizer_sha256": tok_sha, "config": rel(cfg_path),
                   "config_sha256": sha256_file(cfg_path), "flores_archive_sha256": sha256_file(flores_path),
                   "seed": args.seed, "cap_bytes": cap, "tokenizers_version": tokenizers.__version__,
                   "python": sys.version.split()[0], "sources": sources_info},
        "deviations": [
            "LongMemEval: the oracle file (evidence sessions only) stands in for LongMemEval_s's full histories,"
            " which at 280 MB do not fit this VPS's free RAM (manager's brief, 2026-10-11). It changes both halves:"
            " the held-out LongMemEval cell is measured on evidence sessions too, and the chat build is"
            f" {_split_mb(sources_info, 'longmemeval', 'build'):.1f} MB against the up to 25 MB that half of the"
            " registered 50 MB cap allowed.",
            "FineWeb-Edu: the first rows of sample-10BT in order, read through the datasets-server rows API (pyarrow is"
            " not installed); they are the first row groups of its first shard, 0000.parquet.",
            "config.json was not in the local Hugging Face cache; it is read at the tokenizer's pinned revision"
            " (its sha256 is `inputs.config_sha256` in the JSON).",
            "BABILong: only qa1 is under data/babilong, so the held-out BABILong set is qa1 (every length present)."
            " The 50 MB cap, registered for the build, was applied to every source: it kept"
            f" {_kept_of(sources_info, 'babilong_qa1')} BABILong samples, seeded.",
            "Deduplication: each source drops empty texts, repeated ids and identical texts before its cap and split."
            " The text-disjointness assertion needs it only in the split sources; in TempLAMA, which is held out"
            f" only, it is a weighting choice that kept {_kept_of(sources_info, 'templama')} statements.",
        ],
        "method_notes": [
            "Documents: FineWeb-Edu rows by id; stdlib files by path; LongMemEval sessions by session id (turn"
            " contents joined by blank lines); BABILong samples (input and question) by length/index; TempLAMA"
            " statements (the cloze filled with the first answer's original_name) by row id; FLORES sentences by line.",
            "50 MB is 50,000,000 bytes of UTF-8 text a source; FineWeb-Edu's cap is a prefix of its rows, the others'"
            " a seeded sample.",
            "The floor is the census's size with its bytes and specials, the rest drawn uniformly from the merged"
            " tokens; it is not merge-closed.",
        ],
    }
    result["runtime_s"] = time.time() - _T0
    json_path, md_path = resolve(args.json), resolve(args.md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_md(md_path, result)
    v = res["verdict"]
    say(f"wrote {rel(json_path)} and {rel(md_path)}; verdict: {v['decision']}")
    bad = [t for t, r in reproduction.items() if r["n_mismatch"]]
    if bad:
        say(f"PREMISE FAILED: the trimmed tokenizer changed documents whose ids were all kept at t={bad}; "
            "the documents-unchanged numbers are not valid")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
