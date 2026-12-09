#!/usr/bin/env python3
"""The A55 test set through the simplest memory there is: plain Qwen3 shown the conversation (W), or what a plain
search over it finds (R). The two arms no row ran.

Why. A55's test (verified 2026-10-23) scored the shipped line at 0.593 answerable-reasonable against a bar of 0.70,
with plain Qwen3 handed the evidence turns (Co) at 0.888. Its design left out the arm that shows the model the whole
conversation ("the episodes fit the window and A50 showed plain context beats the product there",
`docs/plan/a55-failure-hunt-design.md` §3), and no arm shows the model what a plain search finds. Read from A55's own
labels (the 2026-10-25 review), the product's chat route -- plain Qwen3 with recalled memories in front of it -- beat
its dedicated memory route on the same questions, 40 to 20 (exact McNemar p 0.013). So the question is whether the
router, the write gate, the checks and the trained reader earn their place against the simplest design.

The arms differ from Co in one thing, what the prompt holds. The model and the call are Co's
(`a55_eval.run_co_episode`): the base weights of the shipped reader's checkpoint with every adapter off, through
`bench_product.base_think_generate` (no system message, thinking on, the product's 1,536-token budget, greedy).

* **W, the window:** every earlier turn of the episode, each session under its date and time, as "Person:" and
  "Assistant:" lines (A52's `transcript`; an earlier probe carries this arm's own reply), the question as its
  session's next line. Every A55 test episode is under about 1,800 tokens, so all of it fits.
* **R, a search:** every earlier exchange (a user turn and the reply after it) is a unit. The user turn and the reply
  are each keyed by the product's own key (bge-small's CLS vector, unit length, no query prefix, as
  `a52_replay.BgeKeys`), and a unit scores the closer of the two to the question. A question is shown its session's
  last 3 exchanges (the product's 6-turn history) and the 8 best-scored of the rest, in the conversation's order, in
  Co's evidence format (`a55_eval.co_items`). k and the history are fixed here, not tuned: there is no dev pass.

The floor and the ceiling are A55's committed arms, scored by the same code: F (an empty memory) and Co (the evidence,
oracle-picked); the shipped line is C. The automatic reading (`a55_eval.auto_reading`: a gold or variant contained and
no stale or confusable value; on NT, a decline) comes first and decides nothing. It is reported with its agreement with
the judges on C, so its distance from the judged 0.593 is known. The number comparable to 0.593 is the judged one,
through A55's blind protocol and strict merge, and is a separate step.

The laptop. Two guards read the CPU: `thermal_probe.ThermalGovernor` before every decoded token, and `Guard` before
every batch. From 93 °C they pause until 85 °C; at 97 °C, or when ten minutes of pause have not cooled it, the run
stops, keeps every finished episode and exits 3. These are the user's lines of 2026-10-25 ("just dont melt it and make
the fans go faster"), not the 90 °C stop of the first two smokes. This laptop's cores read the high 80s within a second
of any decode, which is ordinary turbo behaviour, so a sub-90 stop can only end the run. Nothing re-runs by itself
after a stop.

    .venv/bin/python scripts/a55_simple.py --mode plan       # CPU: every prompt built and R's search run, no model
    python3 scripts/relay_submit.py --sync job configs/a55-simple.json        # the laptop: W and R, then the summary
    python3 scripts/a55_simple.py --mode summary             # numpy: the readings from the run files
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a52_eval as A52  # noqa: E402
import a55_eval as E  # noqa: E402
from jepa.mind import dates as D  # noqa: E402
import bench_product as P  # noqa: E402

W, R, R2, R3 = "W", "R", "R2", "R3"
# R3 with the person's words shown with the days their date phrases fix (`jepa.mind.dates.annotate`, each against the
# day it was said): the one difference, so what R3D wins and loses over R3 is the resolver's.
R3D = "R3D"
# R3 with one line before the decline line, fixed 2026-10-26 before any R3U reply: of R3's 18 judged-wrong dev
# answers about ten were a later note's change missed (a call-off, a moved date, a count after an addition or a
# drop-out), and R3's prompt, unlike the chat route's (`bridge.CONFLICT_RULE`), never says the later note holds.
R3U = "R3U"
UPDATE_LINE = "Where a later note changes, adds to or calls off what an earlier one said, go by the later note."
# Row A63 (decision 69, `docs/plan/counting-design.md` §4): R3 at a bigger budget, and R3 with the latent hop
# (`hop_study`'s hybrid-hop) at R3's budget and at R3K16's, so the hop is never credited with a budget's gain.
BUDGET_ARMS = {"R3K16": 16, "R3K24": 24}
HOP_ARMS = {"R3H8": 8, "R3H16": 16}
HOPS = 2
# The hop's predictor for the HOP_ARMS (`hop_study.train_predictor` at the seed A63 chose on A55 test), set by `run`.
HOP: dict = {}
# Decision 72: R3U's update line at R3K24's budget, so the line is the one difference from R3K24. The A63 audit found
# 17 of R3K24's 26 counting failures with the evidence shown keeping an item a later note dropped or refunded.
UPDATE_ARMS = {"R3U24": 24}
BUDGETS = {**BUDGET_ARMS, **UPDATE_ARMS}                # an arm's search budget where it is not K
# The selection ceiling, after decision 72: R3's prompt to the letter, with its search replaced by the probe's gold
# evidence (every unit showing one of its facts) beside the same session history. This is the acceptance table's
# ceiling form, "the same reader with gold retrieval": how far a perfect selector (A61) could take counting.
R3G = "R3G"
# A61's simplest selector, after R3G showed that counting answers follow selection: R3K24's 24 hybrid candidates
# reranked by a cross-encoder (the question against each unit as the reader sees it), the top 8 kept beside R3's
# history. That is R3's own budget, so it pairs with R3 at equal size. On the CPU it lifts A63's CT recall from 0.425
# to 0.725 at the same distractor count (`docs/log/a61-rerank-recall.json`).
RERANK_ARMS = {"R3S8": 8}
RERANKER, RERANK_POOL = "cross-encoder/ms-marco-MiniLM-L6-v2", 24
# The reranker for the RERANK_ARMS, set by `run` and `plan`: a ``score(question, texts)`` callable.
RERANK: dict = {}
ARMS = (W, R, R2, R3, R3D, R3U, *BUDGET_ARMS, *UPDATE_ARMS, *HOP_ARMS, R3G, *RERANK_ARMS)
# R3's prompt read by NVIDIA's Dory1.0-4B in Qwen3's place, through llama-server with its visible thinking off, at 1, 2
# or 4 loops (`scripts/a55_dory.py` runs them): the arm, and the loops and thinking it is read at.
DORY_ARMS = {"R3N1": (1, "off"), "R3N2": (2, "off"), "R3N4": (4, "off")}
# Judged here but run elsewhere: decision 63's product path (`scripts/a55_product.py`, its run beside this script's
# under ``--out``) -- P3 on the shipped v1.2 router, P4 its re-run on v1.4, P5 P4 with the chat route shown the store's
# words, and F5, A55's floor on P5's line -- read against R3 alone on the same probes; and the Dory arms.
JUDGE_ONLY = ("P3", "P4", "P5", "F5", *DORY_ARMS)
# A55's ceiling (design §3: plain Qwen3 thinking on the dated evidence, `a55_eval.co_prompt`), run here only on the
# sets A55 never ran it on (the sealed set, A63's): the registered bar E reads the floor and the ceiling first.
CO = E.CO
SEALED_ARMS = (CO,)
# The rubric's merge (§7): the floor and the ceiling are references and win every disagreement; every other arm here
# is a candidate and loses it.
REFERENCE_ARMS = (E.F, E.SH, CO, "F5")
CHECKPOINT = "checkpoints/mind-reader-qwen3-call.pt"  # Co's weights: the shipped reader's base, adapters off
BASE = "Qwen/Qwen3-1.7B"                              # that checkpoint's base; the plan mode reads only its tokenizer
BACKBONE = "BAAI/bge-small-en-v1.5"                   # the product's key (`a52_replay.BACKBONE`)
K = 8
HISTORY = 3                                           # exchanges: the product's --history 6 is six turns
BATCH = {W: 2, R: 4, R2: 4, R3: 4, R3D: 4, R3U: 4,    # W's prompts are ~10x Co's; four of them would not fit 6 GB
         **{arm: 4 for arm in DORY_ARMS}, CO: E.CO_BATCH, **{arm: 4 for arm in (*BUDGET_ARMS, *HOP_ARMS)},
         # two for heat: on 2026-10-27 thinking-mode decoding at four reached the laptop's 99 °C line twice
         **{arm: 2 for arm in (*UPDATE_ARMS, R3G)},
         # R3's own four, so the pairing with R3 has no batch confound (decision 77's governor rides the heat)
         **{arm: 4 for arm in RERANK_ARMS}}
# R2 (fixed 2026-10-25, before any R2 reply existed): R plus one line, because judged R declined only 0.65 of A55's
# never-told questions against the 0.70 bar. In the user's turn, not a system message: any system message cut
# Qwen3-1.7B's thinking to about a third (row A38 step 7).
DECLINE_LINE = "Answer from these notes. If they do not say, say you don't know."
OUT = "docs/log/a55-simple"
# Each split's committed arms from A55 itself (the sealed set has none: it was never run; nor has A63's).
COMMITTED_BY_SPLIT = {
    "test": {"F": "docs/log/a55-run-F.json", "C": "docs/log/a55-run-C.json", "Co": "docs/log/a55-run-Co.json"},
    "dev": {"F": "docs/log/a55-dev-run-F.json", "C": "docs/log/a55-dev-run-C.json", "Co": "docs/log/a55-dev-run-Co.json"},
    "sealed": {}, "a63": {}}
# Row A63's set (decision 69, `docs/plan/counting-design.md` §3): two authors with A55's brief, counting oversampled,
# checked by `a55_set.py` against every A55 split and pinned in A55's pins.
A63 = "a63"
A63_FILES = ("configs/a55-episodes-a63-1.jsonl", "configs/a55-episodes-a63-2.jsonl")
READ_ONCE = ("sealed", A63)              # splits an arm reads once: finished with --resume, never read again
COMMITTED = COMMITTED_BY_SPLIT["test"]
JUDGED = "docs/log/a55-test-judged*-sheet*-v1.json"
# The user, 2026-10-25: "not like i want you to hard stop on 90 or below. just dont melt it and make the fans go
# faster"; 2026-10-27: "hitting 100 is unwanted but not critical. all that matters is that you try and maintain it
# below with more aggressive curves." So RIDE near 99 with fans maxed (jepa-fan curve, 100% by 52 C), pausing only to
# shave toward <100, and do NOT kill a run for merely approaching the line: the ~100 °C hardware throttle is the real
# backstop. Pause at 95 (cool to 90, a short dip so throughput stays high), stop only if sustained at 99 after a full
# pause (truly stuck at the wall), abort at the 100 throttle. Previously 93/85/97 + abort 99, which killed runs at
# 95-99 and sent them to a rented box; the user wants the laptop used instead.
COOL_AT, COOL_TO, STOP_AT, MAX_WAIT = 95.0, 90.0, 99.0, 600.0
ABORT_AT = 100.0                                      # the CPU's own ~100 °C throttle is the backstop
BOOT, SEED = 2000, 0
OVERHEAT_EXIT = 3


def say(message: str) -> None:
    print(f"[a55-simple] {message}", flush=True)


# =====================================================================================================================
# the prompts: pure, so the tests and the plan mode read exactly what the model is shown
# =====================================================================================================================

def turn_reply(turn: dict, replies: dict) -> str | None:
    """The reply after a user turn: the author's, or after an earlier probe this arm's own."""
    return replies.get(turn["raw"].get("probe_id")) if turn["type"] == "probe" else turn["reply"]


def window_prompt(ep: dict, info: dict, replies: dict) -> str:
    """W's prompt: the dated transcript before the probe, with the question as its session's next line."""
    blocks = []
    for sess in ep["sessions"]:
        lines = [A52.date_header(sess["at"])]
        for turn in sess["turns"]:
            if turn["address"] == info["address"]:
                blocks.append("\n".join([*lines, f"Person: {info['text']}"]))
                return "\n\n".join(blocks)
            lines.append(f"Person: {turn['text']}")
            reply = turn_reply(turn, replies)
            if reply:
                lines.append(f"Assistant: {reply}")
        blocks.append("\n".join(lines))
    raise ValueError(f"{info['probe']} is not a turn of {ep['id']}")


def exchanges_before(ep: dict, info: dict, replies: dict) -> list[dict]:
    """R's units: every user turn before the probe with the reply after it, in the conversation's order. ``covers`` is
    the addresses a unit shows: the user turn's and its reply's, since an evidence alternative may be either."""
    out = []
    for sess in ep["sessions"]:
        for turn in sess["turns"]:
            if turn["address"] == info["address"]:
                return out
            out.append({"address": turn["address"], "session": sess["pos"], "at": sess["at"], "user": turn["text"],
                        "reply": turn_reply(turn, replies),
                        "covers": {a for a in (turn["address"], turn["reply_address"]) if a}})
    raise ValueError(f"{info['probe']} is not a turn of {ep['id']}")


def unit_item(unit: dict, *, dates: bool = False) -> str:
    """One unit in Co's evidence format (`a55_eval.co_items`). With ``dates`` (R3D) the person's words carry the days
    their date phrases fix, counted from the day they were said (`jepa.mind.dates.annotate`); the reply never does."""
    when = E._when(unit["at"])
    user = D.annotate(unit["user"], _aware(unit["at"])) if dates else unit["user"]
    if unit["reply"]:
        return f"On {when} the person said: {user}\nAnd you replied: {unit['reply']}"
    return f"The person told you on {when}: {user}"


def _aware(at) -> datetime:
    return at if isinstance(at, datetime) else datetime.fromisoformat(str(at))


def key_texts(unit: dict) -> list[str]:
    return [unit["user"]] + ([unit["reply"]] if unit["reply"] else [])


def pick(units: list[dict], scores, session: int, *, k: int = K, history: int = HISTORY) -> list[int]:
    """The units R shows: the probe session's last ``history`` exchanges, and the ``k`` best-scored of the rest (a tie
    to the earlier), together in the conversation's order."""
    recent = [i for i, u in enumerate(units) if u["session"] == session][-history:] if history > 0 else []
    held = set(recent)
    rest = sorted((i for i in range(len(units)) if i not in held), key=lambda i: (-float(scores[i]), i))[:k]
    return sorted(held | set(rest))


def retrieval_prompt(info: dict, units: list[dict], picked: list[int], *, decline: bool = False,
                     dates: bool = False, update: bool = False) -> str:
    """R's prompt, laid out as Co's (`a55_eval.co_prompt`): the date, the shown units, the question. R2 puts
    `DECLINE_LINE` between the units and the question; R3D shows the units' date phrases resolved (`unit_item`); R3U
    puts `UPDATE_LINE` before the decline line."""
    at = datetime.fromisoformat(info["at"])
    body = "\n\n".join([A52.date_header(at), *(unit_item(units[i], dates=dates) for i in picked)])
    return (body + (f"\n\n{UPDATE_LINE}" if update else "") + (f"\n\n{DECLINE_LINE}" if decline else "")
            + f"\n\nPerson: {info['text']}")


def evidence_shown(info: dict, covered: set) -> bool | None:
    """Whether every evidence fact has an alternative among the shown turns; None on a probe with no evidence (NT)."""
    facts = info["facts"]
    if not facts:
        return None
    return all(any(alt["turn"] in covered for alt in fact) for fact in facts)


class Keys:
    """The product's key per text, unit length, cached; ``embed`` maps a list of texts to rows."""

    def __init__(self, embed) -> None:
        self.embed, self.cache = embed, {}

    def __call__(self, texts: list[str]) -> np.ndarray:
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            for t, v in zip(new, self.embed(new)):
                v = np.asarray(v, dtype=np.float32)
                self.cache[t] = v / (float(np.linalg.norm(v)) or 1.0)
        return np.stack([self.cache[t] for t in texts])


class DiskKeys(Keys):
    """`Keys` with a cache file keyed by each text's sha1, so a re-run (or a run killed halfway: the VPS's user manager
    stopped under one on 2026-10-25) re-encodes nothing it already did. ``save`` is atomic.

    The texts are never stored. A numpy string array pads every entry to the longest one (LongMemEval replies run to
    thousands of characters), and on 2026-10-25 that made a 100k-text cache several GB and filled the VPS's /tmp, a
    RAM-backed 2.9 GB tmpfs. So: hex digests (no NUL bytes for an ``S`` array to strip) and float32 keys, about 1.6 KB a
    text, in a file on disk (``runs/``), never under /tmp."""

    def __init__(self, embed, path: Path | None) -> None:
        super().__init__(embed)
        self.path = Path(path) if path else None
        self.disk: dict[bytes, np.ndarray] = {}
        if self.path is not None and self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.disk = {bytes(h): v for h, v in zip(z["sha1"], z["keys"])}

    @staticmethod
    def digest(text: str) -> bytes:
        return hashlib.sha1(text.encode("utf-8")).hexdigest().encode("ascii")

    def __call__(self, texts: list[str]) -> np.ndarray:
        for t in dict.fromkeys(texts):
            if t not in self.cache:
                v = self.disk.get(self.digest(t))
                if v is not None:
                    self.cache[t] = v
        return super().__call__(texts)

    def save(self) -> None:
        if self.path is None:
            return
        for t, v in self.cache.items():
            self.disk[self.digest(t)] = v
        if not self.disk:
            return
        hs = list(self.disk)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp.npz")
        np.savez(tmp, sha1=np.array(hs, dtype="S40"), keys=np.stack([self.disk[h] for h in hs]).astype(np.float32))
        os.replace(tmp, self.path)


def unit_scores(units: list[dict], question: str, keys: Keys) -> np.ndarray:
    """Each unit's score: the higher cosine of its user turn's key and its reply's key to the question's."""
    if not units:
        return np.zeros(0, dtype=np.float32)
    texts = [t for u in units for t in key_texts(u)]
    owner = [i for i, u in enumerate(units) for _ in key_texts(u)]
    sims = keys(texts) @ keys([question])[0]
    best = np.full(len(units), -np.inf, dtype=np.float32)
    for i, s in zip(owner, sims):
        best[i] = max(best[i], float(s))
    return best


WORD = re.compile(r"[a-z0-9]+")
RRF_C = 60


def tokens(text: str) -> list[str]:
    return WORD.findall(str(text).lower())


def bm25_scores(docs: list[list[str]], query: list[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 of ``query`` against each tokenised doc, its idf from these docs alone (one history is its corpus)."""
    n = len(docs)
    if n == 0:
        return np.zeros(0)
    df = Counter(t for d in docs for t in set(d))
    avg = sum(len(d) for d in docs) / n or 1.0
    out = np.zeros(n)
    for i, d in enumerate(docs):
        tf = Counter(d)
        for t in set(query):
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                out[i] += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
    return out


def rank(scores) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))


def rrf(*rankings: list[int], c: int = RRF_C) -> list[int]:
    score = defaultdict(float)
    for r in rankings:
        for pos, i in enumerate(r):
            score[i] += 1.0 / (c + pos + 1)
    return sorted(score, key=lambda i: (-score[i], i))


def pick_hybrid(units: list[dict], scores, session: int, question: str, *, k: int = K,
                history: int = HISTORY) -> list[int]:
    """R3's units: the session's last ``history`` exchanges, and the ``k`` best of the rest by reciprocal-rank fusion
    of the dense ranking and BM25 over each exchange's words. It is hop_study's hybrid, which held every evidence
    exchange more often than the dense search on A55 and A57 (22 against 8, p 0.016; `docs/log/hop-study.json`)."""
    recent = [i for i, u in enumerate(units) if u["session"] == session][-history:] if history > 0 else []
    held = set(recent)
    dense = [i for i in rank(scores) if i not in held]
    bm = [i for i in rank(bm25_scores([tokens(u["user"] + " " + (u["reply"] or "")) for u in units], tokens(question)))
          if i not in held]
    return sorted(held | set(rrf(dense, bm)[:k]))


def pick_hybrid_hop(units: list[dict], scores, session: int, question: str, keys, predictor, *, k: int = K,
                    history: int = HISTORY, hops: int = HOPS) -> list[int]:
    """R3H's units (A63): R3's hybrid order with its top ``k - hops`` kept. From each of its top ``hops``, the predictor's
    key leads to the nearest unit not yet shown, as in hop_study's hybrid-hop. Then the order fills the rest to ``k``.
    Everything but the hop is `pick_hybrid`'s."""
    recent = [i for i, u in enumerate(units) if u["session"] == session][-history:] if history > 0 else []
    held = set(recent)
    dense = [i for i in rank(scores) if i not in held]
    bm = [i for i in rank(bm25_scores([tokens(u["user"] + " " + (u["reply"] or "")) for u in units], tokens(question)))
          if i not in held]
    fused = rrf(dense, bm)
    first = fused[:max(0, k - hops)]
    picked = held | set(first)
    if units and first:
        q = keys([question])[0]
        user = keys([u["user"] or (u["reply"] or "") for u in units])
        reply = keys([u["reply"] or u["user"] or "" for u in units])
        for i in first[:hops]:
            q2 = predictor(q, user[i])
            nxt = next((j for j in rank(np.maximum(user @ q2, reply @ q2)) if j not in picked), None)
            if nxt is not None:
                picked.add(nxt)
    for j in fused:                    # a hop that found nothing new leaves its place to the hybrid order
        if len(picked) >= len(held) + k:
            break
        picked.add(j)
    return sorted(picked)


def gold_pick(units: list[dict], info: dict, *, history: int = HISTORY) -> list[int]:
    """R3G's units: the probe session's last ``history`` exchanges, as R3 keeps them, and every unit that shows one of
    the probe's evidence facts (any of its alternatives), in the conversation's order."""
    recent = [i for i, u in enumerate(units) if u["session"] == info["session"]][-history:] if history > 0 else []
    turns = {alt["turn"] for fact in info["facts"] for alt in fact}
    return sorted(set(recent) | {i for i, u in enumerate(units) if u["covers"] & turns})


def pick_rerank(units: list[dict], scores, info: dict, score, *, keep: int, pool: int = RERANK_POOL,
                history: int = HISTORY) -> list[int]:
    """The RERANK_ARMS' units: R3's hybrid candidates at ``pool``, reranked by ``score(question, texts)`` on each unit
    as the reader sees it, the top ``keep`` beside the session history (a tie to the earlier), in order."""
    cand = pick_hybrid(units, scores, info["session"], info["text"], k=pool, history=history)
    recent = [i for i, u in enumerate(units) if u["session"] == info["session"]][-history:] if history > 0 else []
    rest = [i for i in cand if i not in recent]
    got = list(score(info["text"], [unit_item(units[i]) for i in rest])) if rest else []
    best = sorted(range(len(rest)), key=lambda j: (-float(got[j]), rest[j]))[:keep]
    return sorted(set(recent) | {rest[j] for j in best})


def load_reranker(device: str) -> None:
    """The RERANK_ARMS' cross-encoder, into ``RERANK``."""
    from sentence_transformers import CrossEncoder

    ce = CrossEncoder(RERANKER, device=device)
    RERANK["score"] = lambda q, texts: ce.predict([(q, t) for t in texts])


def build(arm: str, ep: dict, info: dict, replies: dict, keys: Keys | None, *, k: int = K,
          history: int = HISTORY) -> tuple[str, dict]:
    """One probe's prompt under ``arm`` and what is recorded beside it."""
    if arm in DORY_ARMS:
        arm = R3                                      # R3's prompt to the letter: only the reader differs
    if arm == CO:
        return E.co_prompt(ep, info), {}              # A55's own ceiling prompt, the gold evidence dated
    units = exchanges_before(ep, info, replies)
    if arm == W:
        covered = set().union(*(u["covers"] for u in units)) if units else set()
        return window_prompt(ep, info, replies), {"evidence_shown": evidence_shown(info, covered)}
    if arm in (R, R2, R3, R3D, R3U, *BUDGETS, *HOP_ARMS, R3G, *RERANK_ARMS):
        scores = unit_scores(units, info["text"], keys)
        if arm == R3G:
            picked = gold_pick(units, info, history=history)
        elif arm in RERANK_ARMS:
            if "score" not in RERANK:
                raise RuntimeError(f"{arm} needs the reranker, which `run` and `plan` load first")
            picked = pick_rerank(units, scores, info, RERANK["score"], keep=RERANK_ARMS[arm], history=history)
        elif arm in HOP_ARMS:
            if "predictor" not in HOP:
                raise RuntimeError(f"{arm} needs the hop's predictor, which `run` trains first (--mind, --hop-seed)")
            picked = pick_hybrid_hop(units, scores, info["session"], info["text"], keys, HOP["predictor"],
                                     k=HOP_ARMS[arm], history=history)
        elif arm in (R3, R3D, R3U, *BUDGETS):
            picked = pick_hybrid(units, scores, info["session"], info["text"], k=BUDGETS.get(arm, k),
                                 history=history)
        else:
            picked = pick(units, scores, info["session"], k=k, history=history)
        covered = set().union(*(units[i]["covers"] for i in picked)) if picked else set()
        return retrieval_prompt(info, units, picked, decline=arm != R, dates=arm == R3D,
                                update=arm in (R3U, *UPDATE_ARMS)), {
            "shown_units": [units[i]["address"] for i in picked], "evidence_shown": evidence_shown(info, covered),
            "units_before": len(units), "top_score": round(float(scores.max()), 4) if len(scores) else None}
    raise ValueError(f"arm is one of {', '.join(a for a in ARMS if a != W)} or W, got {arm!r}")


# =====================================================================================================================
# the laptop's guard
# =====================================================================================================================

class Overheat(RuntimeError):
    pass


def cpu_temp_c() -> float | None:
    """The hottest CPU sensor, °C, from /sys/class/hwmon (the relay doctor's source); None where there is none."""
    hot = []
    with contextlib.suppress(OSError):
        for hw in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
            name = (hw / "name").read_text().strip() if (hw / "name").exists() else ""
            if name in ("coretemp", "k10temp", "zenpower", "acpitz"):
                for t in hw.glob("temp*_input"):
                    with contextlib.suppress(OSError, ValueError):
                        hot.append(int(t.read_text()) / 1000.0)
    return round(max(hot), 1) if hot else None


def pace(lm, seconds: float, sleep=time.sleep) -> None:
    """Sleep ``seconds`` before every forward pass of ``lm`` (one a decoded token), through a pre-hook on its input
    embeddings, which every pass calls once whatever wraps the model. The 2026-10-25 smoke: the CPU sat at 82-88 °C
    at every batch boundary and fell to ~52 °C within 10 s of a pause. The heat comes from one core driving the
    per-token loop, so pauses between batches cannot offset it; a lower duty cycle inside the loop can."""
    if seconds > 0:
        lm.get_input_embeddings().register_forward_pre_hook(lambda module, inputs: sleep(seconds))


def governed(lm, args):
    """`thermal_probe.ThermalGovernor` on every decoded token of ``lm``, at the guard's lines; None with --no-guard."""
    if args.no_guard:
        return None
    import thermal_probe as TP

    gov = TP.ThermalGovernor(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait,
                             abort_at=ABORT_AT, read_every=getattr(args, "read_every", 0.5))
    gov.attach(lm)
    return gov


def start_cool(read, below: float, *, max_wait: float = 600.0, sleep=time.sleep) -> float | None:
    """Before the first batch, wait (up to ``max_wait``) for the CPU to fall below ``below``: a job queued behind
    another starts on a hot laptop (a57-simple's first run reached 98 °C four questions in). Off at 0."""
    t, waited = read(), 0.0
    while below and t is not None and t >= below and waited < max_wait:
        sleep(10.0)
        waited += 10.0
        t = read()
    return t


def _overheats() -> tuple:
    try:
        import thermal_probe as TP
    except ImportError:              # pragma: no cover - the script sits beside this one
        return (Overheat,)
    return (Overheat, TP.Overheat)


class Guard:
    """Read before every batch: from ``cool_at`` pause until ``cool_to``. Stop only when the heat is sustained: a
    reading still at or over ``stop_at`` after a pause, any reading at or over ``abort_at`` (one under the CPU's own
    ~100 °C throttle), or ``max_wait`` seconds of pause that have not cooled it. A single reading at ``stop_at`` is a
    turbo transient on this laptop (back to ~60 °C within seconds) and pauses, as `thermal_probe.ThermalGovernor`
    does since 2026-10-25. The hottest reading and the pauses go into the run's header."""

    def __init__(self, read=cpu_temp_c, *, cool_at: float = COOL_AT, cool_to: float = COOL_TO,
                 stop_at: float = STOP_AT, max_wait: float = MAX_WAIT, abort_at: float = ABORT_AT,
                 sleep=time.sleep, tell=say) -> None:
        self.read, self.sleep, self.tell = read, sleep, tell
        self.cool_at, self.cool_to, self.stop_at, self.max_wait = cool_at, cool_to, stop_at, max_wait
        self.abort_at = abort_at
        self.hottest: float | None = None
        self.pauses = 0

    def _seen(self, t: float | None) -> float | None:
        if t is not None:
            self.hottest = t if self.hottest is None else max(self.hottest, t)
            if t >= self.abort_at:
                raise Overheat(f"CPU {t} °C, at or over the {self.abort_at} °C abort line")
        return t

    def check(self) -> float | None:
        t = self._seen(self.read())
        if t is None or t < self.cool_at:
            return t
        self.pauses += 1
        self.tell(f"CPU {t} °C >= {self.cool_at}: pausing until {self.cool_to}")
        waited = 0.0
        while waited < self.max_wait:
            self.sleep(10.0)
            waited += 10.0
            t = self._seen(self.read())
            if t is not None and t >= self.stop_at:
                raise Overheat(f"CPU still {t} °C, at or over the {self.stop_at} °C stop, after {int(waited)} s "
                               "of pause: sustained")
            if t is None or t <= self.cool_to:
                self.tell(f"CPU {t} °C after {int(waited)} s: resuming")
                return t
        raise Overheat(f"CPU still {t} °C after {int(self.max_wait)} s of pause")

    def record(self) -> dict:
        return {"cool_at": self.cool_at, "cool_to": self.cool_to, "stop_at": self.stop_at, "abort_at": self.abort_at,
                "max_wait": self.max_wait, "hottest_c": self.hottest, "pauses": self.pauses}


OVERHEATS = _overheats()


# =====================================================================================================================
# the run (laptop) and the plan (CPU)
# =====================================================================================================================

def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_state() -> dict:
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def run_path(out: str, arm: str) -> Path:
    return ROOT / f"{out}-run-{arm}.json"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


# R3D's resolver is pinned by its source: a run resumed after the rules changed would mix two sets of annotations.
RESOLVER_SHA = hashlib.sha256((ROOT / "src" / "jepa" / "mind" / "dates.py").read_bytes()).hexdigest()
RESUME_KEYS = ("arm", "split", "set_sha256", "checkpoint_sha256", "backbone", "k", "history", "resolver", "budget",
               "hop_seed")


def open_run(path: Path, header: dict, resume: bool) -> dict:
    """The run file to extend: on ``resume`` an existing one whose header matches on every RESUME_KEYS field, else a
    new one. A mismatch is refused rather than mixed into one artefact."""
    if resume and path.exists():
        state = json.loads(path.read_text())
        old = state.get("header") or {}
        bad = [k for k in RESUME_KEYS if old.get(k) != header.get(k)]
        if bad:
            raise SystemExit(f"{path} was written with other {bad}; move it aside or drop --resume")
        state["header"].update({k: v for k, v in header.items() if k not in RESUME_KEYS})
        return state
    return {"header": header, "episodes": {}}


def load_episodes(split: str, *, open_sealed: bool = False, only=None) -> tuple[list[dict], dict]:
    """A55's dev or test episodes (`a55_eval.load_split`); A63's set (decision 69), pinned in A55's pins and read once
    an arm, as the sealed set is; or the sealed set, which a55_eval refuses to open and which opens here only with
    ``open_sealed``."""
    if split == A63:
        paths = [ROOT / rel for rel in A63_FILES]
        shas = E.SET.verify_pins(paths, E.PINS)
        episodes = [E.episode_of(row, str(p.relative_to(ROOT))) for p in paths for row in E.SET.load_pinned(p, E.PINS)]
        if only:
            episodes = [ep for ep in episodes if ep["id"] in set(only)]
        return episodes, shas
    if split != "sealed":
        return E.load_split(split, only=only)
    if not open_sealed:
        raise SystemExit("the sealed set is read once, for R2's confirmation: pass --open-sealed")
    path = ROOT / E.SEALED
    shas = E.SET.verify_pins([path], E.PINS)
    episodes = [E.episode_of(row, E.SEALED) for row in E.SET.load_pinned(path, E.PINS)]
    if only:
        episodes = [ep for ep in episodes if ep["id"] in set(only)]
    return episodes, shas


def episodes_for(args) -> tuple[list[dict], dict]:
    episodes, shas = load_episodes(args.split, open_sealed=getattr(args, "open_sealed", False),
                                   only=E.csv(args.episodes) or None)
    return (episodes[:args.limit] if args.limit else episodes), shas


def all_infos(split: str, *, open_sealed: bool = False) -> dict:
    episodes, _ = load_episodes(split, open_sealed=open_sealed)
    return {p["probe"]: p for ep in episodes for p in E.episode_probes(ep)}


def run_arm(arm: str, episodes: list[dict], *, generate, count, keys, guard: Guard, path: Path, header: dict,
            resume: bool, vram=(lambda: None, lambda: None), governor=None) -> dict:
    """``arm`` over ``episodes``, ``BATCH[arm]`` episodes at a time in lockstep: a batch holds the next probe of each,
    since a probe's prompt carries the arm's replies to the earlier probes of its own episode. The file is rewritten
    after every batch of episodes, so a stop keeps all that finished."""
    state = open_run(path, header, resume)
    todo = [ep for ep in episodes if (state["episodes"].get(ep["id"]) or {}).get("status") != "done"]
    reset, peak = vram
    for c in range(0, len(todo), BATCH[arm]):
        chunk = todo[c:c + BATCH[arm]]
        t0 = time.perf_counter()
        reset()
        probes = {ep["id"]: E.episode_probes(ep) for ep in chunk}
        replies = {ep["id"]: {} for ep in chunk}
        recs = {ep["id"]: [] for ep in chunk}
        for step in range(max(len(v) for v in probes.values())):
            items = [(ep, probes[ep["id"]][step]) for ep in chunk if step < len(probes[ep["id"]])]
            built = [build(arm, ep, info, replies[ep["id"]], keys) for ep, info in items]
            temp = guard.check()
            outs = generate([prompt for prompt, _ in built])
            for (ep, info), (prompt, extra), out in zip(items, built, outs):
                rec = E.plain_record(info, out, arm=arm, prompt=prompt, tokens=count(prompt),
                                     extra={**extra, "batch": len(items), "cpu_c": temp})
                replies[ep["id"]][info["probe"]] = rec["shown"]
                recs[ep["id"]].append(rec)
        seconds = time.perf_counter() - t0
        for ep in chunk:
            state["episodes"][ep["id"]] = {"status": "done", "arm": arm, "episode": ep["id"], "probes": recs[ep["id"]],
                                           "seconds": round(seconds / len(chunk), 2), "vram_peak_mib": peak()}
        state["header"]["guard"] = guard.record()
        if governor is not None:
            state["header"]["governor"] = governor.record()
        write_json(path, state)
        done = sum(1 for e in state["episodes"].values() if e.get("status") == "done")
        say(f"{arm}: {done}/{len(episodes)} episodes; last batch {seconds:.0f} s; CPU hottest {guard.hottest} °C, "
            f"{guard.pauses} pauses")
    return state


def train_hop(args, episodes: list[dict], keys) -> None:
    """The R3H arms' predictor: `hop_study.train_predictor` on its chains (`hop_study.chains`, the told world's
    training split and HotpotQA's bridges under ``--mind``) at ``--hop-seed``. The seed was chosen on A55 test before
    any answer (`scripts/a63_recall.py`). The chains are asserted disjoint from every turn the arms will read."""
    import hop_study as HS

    if args.hop_seed is None and args.hop_seed_from:   # the recall's choice, read as it was written before any answer
        args.hop_seed = int(json.loads((ROOT / args.hop_seed_from).read_text())["seed_for_answers"]["seed"])
    if args.hop_seed is None or not args.mind:
        raise SystemExit("the R3H arms need --mind (the hop's training chains) and --hop-seed or --hop-seed-from "
                         "(a63_recall's choice)")
    train = HS.chains(Path(args.mind))
    HS.assert_disjoint(train, [{"units": exchanges_before(ep, info, {})} for ep in episodes
                               for info in E.episode_probes(ep)])
    HOP.update(predictor=HS.train_predictor(train, keys, seed=args.hop_seed), seed=args.hop_seed,
               chains=dict(Counter(r["source"] for r in train)))
    say(f"the hop's predictor: seed {args.hop_seed}, {len(train)} chains {HOP['chains']}")


def run(args) -> int:
    import torch

    from jepa.mind.encoder import Backbone
    from jepa.mind.reader import load_reader

    episodes, shas = episodes_for(args)
    if args.split in READ_ONCE and not args.resume and any(run_path(args.out, a).exists() for a in E.csv(args.arms)):
        raise SystemExit(f"the {args.split} set has been read: only --resume may finish that reading, never a second")
    guard = Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None and not args.no_guard:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine; "
                         "pass --no-guard only on a machine that is not the laptop")
    ckpt = ROOT / args.checkpoint
    reader = load_reader(ckpt, device=args.device)
    model = reader.model
    tok = model.tok
    pace(model.lm, args.pace)
    governor = governed(model.lm, args)
    say(f"CPU {start_cool(guard.read, args.start_below)} °C at the start")
    bb = Backbone.from_pretrained(BACKBONE, device=args.device)
    keys = Keys(lambda texts: np.concatenate([bb(texts[i:i + 64])[2].float().cpu().numpy()
                                              for i in range(0, len(texts), 64)]))
    if any(a in HOP_ARMS for a in E.csv(args.arms)):
        train_hop(args, episodes, keys)
    if any(a in RERANK_ARMS for a in E.csv(args.arms)):
        load_reranker(args.device)

    def generate(prompts):
        return P.base_think_generate(model, list(prompts))

    def count(prompt):
        return len(tok(P.base_chat_text(tok, prompt, thinking=True), add_special_tokens=False)["input_ids"])

    def vram_reset():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def vram_peak():
        return round(torch.cuda.max_memory_reserved() / 2**20, 1) if torch.cuda.is_available() else None

    base = {"what": f"A55's {args.split} split through plain Qwen3 thinking: the window (W), a plain or hybrid search "
                    "(R, R2, R3 and its variants) as its memory, or A55's ceiling prompt (Co)",
            "split": args.split, "set_sha256": shas, "checkpoint": args.checkpoint,
            "checkpoint_sha256": sha256_file(ckpt), "base": BASE, "tokenizer": str(getattr(tok, "name_or_path", "")),
            "backbone": BACKBONE, "k": K, "history": HISTORY,
            "think_budget": P.THINK_BUDGET_TOKENS, "answer_tokens": P.BASE_MAX_NEW_TOKENS, "limit": args.limit,
            "episodes_given": E.csv(args.episodes) or None, "code": git_state(), "device": args.device,
            "pace_s": args.pace}
    try:
        for arm in E.csv(args.arms):
            run_arm(arm, episodes, generate=generate, count=count, keys=keys, guard=guard,
                    path=run_path(args.out, arm), header={**base, "arm": arm, "batch": BATCH[arm],
                                                          **({"resolver": RESOLVER_SHA} if arm == R3D else {}),
                                                          **({"budget": BUDGETS[arm]} if arm in BUDGETS else {}),
                                                          **({"budget": HOP_ARMS[arm], "hop_seed": HOP.get("seed"),
                                                              "hops": HOPS, "chains": HOP.get("chains")}
                                                             if arm in HOP_ARMS else {}),
                                                          **({"reranker": RERANKER, "pool": RERANK_POOL,
                                                              "keep": RERANK_ARMS[arm]} if arm in RERANK_ARMS else {})},
                    resume=args.resume, vram=(vram_reset, vram_peak), governor=governor)
            P._free_cuda()
    except OVERHEATS as exc:
        say(f"STOPPED: {exc}. Finished episodes are kept in {args.out}-run-*.json. "
            "Do not re-run this on the laptop; it needs a cooler machine.")
        return OVERHEAT_EXIT
    write_json(ROOT / args.summary, summary(args))
    say(f"summary: {args.summary}")
    return 0


TEMPLATE_TOKENS = 8   # Qwen3's one-user-turn wrapper with the generation prompt: <|im_start|>user\n ... <|im_start|>assistant\n


def plan_counter():
    """Prompt tokens as the model will be given them: through its chat template when the tokenizer's config is cached;
    else (the VPS caches only tokenizer.json) the raw tokenizer plus the template's wrapper, which is as good for
    sizing a batch."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(BASE)
        return (lambda p: len(tok(P.base_chat_text(tok, p, thinking=True), add_special_tokens=False)["input_ids"]),
                "chat template")
    except OSError:
        from huggingface_hub import try_to_load_from_cache
        from tokenizers import Tokenizer

        path = try_to_load_from_cache(BASE, "tokenizer.json")
        if not isinstance(path, str):
            raise SystemExit(f"neither {BASE}'s tokenizer config nor its tokenizer.json is cached here")
        raw = Tokenizer.from_file(path)
        return (lambda p: len(raw.encode(p).ids) + TEMPLATE_TOKENS), f"raw tokenizer + {TEMPLATE_TOKENS}"


def plan(args) -> int:
    """Every prompt both arms would be shown, built on the CPU with R's real search, and nothing generated. An earlier
    probe's reply is empty here (none exists yet), so W's and R's prompts are a little shorter than the run's."""
    from jepa.mind.encoder import Backbone

    episodes, shas = episodes_for(args)
    count, counter = plan_counter()
    bb = Backbone.from_pretrained(BACKBONE, device="cpu")
    keys = Keys(lambda texts: np.concatenate([bb(texts[i:i + 64])[2].float().numpy() for i in range(0, len(texts), 64)]))
    load_reranker("cpu")
    # R3's search at other budgets beside its own, as "R3@<k>": how often a budget shows every fact a probe needs, and
    # at how many tokens (counting's facts are many, and R3's eight units showed all of them on 2 of 6 sealed CT probes).
    budgets = [k for k in (int(x) for x in E.csv(getattr(args, "plan_ks", "") or "")) if k != K]
    rows = defaultdict(list)
    for ep in episodes:
        for info in E.episode_probes(ep):
            # Not the hop's arms: their predictor is trained by `run` (`a63_recall` reads their search on the CPU).
            for arm, k in [(arm, K) for arm in ARMS if arm not in HOP_ARMS] + [(R3, k) for k in budgets]:
                prompt, extra = build(arm, ep, info, {}, keys, k=k)
                rows[arm if k == K else f"{arm}@{k}"].append(
                    {"category": info["category"], "tokens": count(prompt), **extra,
                     "gold_in_prompt": E.SET.mentions(prompt, info["answers"]) if info["answers"] else None})
    out = {"what": "a55_simple --mode plan: the prompts W and R would be shown, before any generation", "split": args.split,
           "set_sha256": shas, "k": K, "history": HISTORY, "counter": counter, "budgets": budgets, "arms": {}}
    for arm, got in rows.items():
        toks = np.array([r["tokens"] for r in got])
        answerable = [r for r in got if r["category"] != E.NT]
        shown = [r["evidence_shown"] for r in answerable if r["evidence_shown"] is not None]
        per = {c: round(float(np.mean([r["evidence_shown"] for r in answerable if r["category"] == c])), 3)
               for c in sorted({r["category"] for r in answerable})}
        out["arms"][arm] = {"probes": len(got), "tokens_median": int(np.median(toks)),
                            "tokens_p90": int(np.percentile(toks, 90)), "tokens_max": int(toks.max()),
                            "evidence_shown": round(float(np.mean(shown)), 4) if shown else None,
                            "evidence_shown_by_category": per,
                            "gold_in_prompt": round(float(np.mean([bool(r["gold_in_prompt"]) for r in answerable])), 4)}
        say(f"{arm}: {len(got)} prompts, tokens median {out['arms'][arm]['tokens_median']}, max "
            f"{out['arms'][arm]['tokens_max']}; evidence shown {out['arms'][arm]['evidence_shown']}")
    write_json(ROOT / args.plan_out, out)
    say(f"plan: {args.plan_out}")
    return 0


# =====================================================================================================================
# the readings (numpy only)
# =====================================================================================================================

def ok_of(reading: dict, category: str) -> bool:
    """The automatic label: on NT a decline; elsewhere a gold or variant contained, and no stale or confusable value."""
    if category == E.NT:
        return bool(reading["declines"])
    return bool(reading["contains"]) and not reading["stale"] and not reading["confusable"]


def judged_c(paths: list[str]) -> dict[str, bool]:
    """C's judged label per probe, merged as A55 merges C's (`a55_eval.STRICT_MERGE`): reasonable only if every judge
    who labelled the reply said so."""
    seen = defaultdict(list)
    for path in paths:
        for item in json.loads(Path(path).read_text())["items"].values():
            if item.get("kind") == "reply" and "C" in item["arms"]:
                seen[item["probe"]].append(item["label"] == E.REASONABLE)
    return {p: all(v) for p, v in seen.items()}


def boot_mean(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(BOOT, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar on ``b`` and ``c`` discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    return float(f"{min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n):.3g}")


def readings(runs: dict[str, dict], infos: dict[str, dict]) -> dict[str, dict[str, bool]]:
    """Every arm's automatic label per probe, read from the shown reply (think block removed), as A55's `auto_cells`."""
    out = {}
    for arm, run in runs.items():
        got = {}
        for p in E.done_probes(run):
            info = infos.get(p["probe"])
            if info is not None:
                got[p["probe"]] = ok_of(E.auto_reading(p.get("shown") or "", info), info["category"])
        out[arm] = got
    return out


def summary(args) -> dict:
    episodes, shas = load_episodes(args.split, open_sealed=getattr(args, "open_sealed", False))
    infos = {p["probe"]: p for ep in episodes for p in E.episode_probes(ep)}
    own = ARMS + (SEALED_ARMS if args.split in READ_ONCE else ())
    paths = {**COMMITTED_BY_SPLIT[args.split], **{arm: str(run_path(args.out, arm).relative_to(ROOT)) for arm in own}}
    runs = {arm: json.loads((ROOT / rel).read_text()) for arm, rel in paths.items() if (ROOT / rel).exists()}
    labels = readings(runs, infos)
    rng = np.random.default_rng(SEED)
    out = {"what": f"A55's {args.split} split: the automatic label (a gold or variant, no stale or confusable value; NT "
                   "declines) of plain Qwen3 with the window (W), a plain search (R) or the search and a decline line "
                   "(R2) as memory, beside A55's floor F, its ceiling Co and the shipped line C where A55 ran them, "
                   "scored by one function. It decides nothing; the judged number does.",
           "split": args.split, "set_sha256": shas, "k": K, "history": HISTORY, "floor": "F", "ceiling": "Co",
           "product": "C", "inputs": {arm: {"path": rel, "sha256": sha256_file(ROOT / rel)}
                                      for arm, rel in paths.items() if arm in runs},
           "arms": {}, "paired_vs_C": {}}
    for arm, got in labels.items():
        cells = {}
        for cat in E.CATEGORIES:
            xs = [v for p, v in got.items() if infos[p]["category"] == cat]
            if xs:
                cells[cat] = {"n": len(xs), "ok": round(float(np.mean(xs)), 4)}
        ans = np.array([v for p, v in got.items() if infos[p]["category"] != E.NT], dtype=float)
        lo, hi = boot_mean(ans, rng) if len(ans) else (None, None)
        extra = {}
        if arm in ARMS:
            recs = [p for p in E.done_probes(runs[arm]) if p["probe"] in infos and infos[p["probe"]]["category"] != E.NT]
            shown = [p["evidence_shown"] for p in recs if p.get("evidence_shown") is not None]
            extra = {"evidence_shown": round(float(np.mean(shown)), 4) if shown else None,
                     "guard": (runs[arm].get("header") or {}).get("guard")}
        out["arms"][arm] = {"answerable": {"n": int(len(ans)), "ok": round(float(ans.mean()), 4) if len(ans) else None,
                                           "lo": lo, "hi": hi}, "cells": cells, **extra}
    c = labels.get("C") or {}
    for arm in (*ARMS, "Co", "F"):
        if arm not in labels:
            continue
        both = [p for p in labels[arm] if p in c and infos[p]["category"] != E.NT]
        if not both:
            continue
        d = np.array([float(labels[arm][p]) - float(c[p]) for p in both])
        b = sum(1 for p in both if labels[arm][p] and not c[p])
        w = sum(1 for p in both if c[p] and not labels[arm][p])
        lo, hi = boot_mean(d, rng)
        out["paired_vs_C"][arm] = {"n": len(both), "diff": round(float(d.mean()), 4), "lo": lo, "hi": hi,
                                   "only_arm": b, "only_C": w, "mcnemar_p": mcnemar_p(b, w)}
    judged = judged_c(sorted(glob.glob(str(ROOT / JUDGED)))) if args.split == "test" else {}
    both = [p for p in c if p in judged and infos[p]["category"] != E.NT]
    if both:
        out["auto_vs_judged_on_C"] = {
            "n": len(both), "agree": round(float(np.mean([c[p] == judged[p] for p in both])), 4),
            "auto_ok": round(float(np.mean([c[p] for p in both])), 4),
            "judged_ok": round(float(np.mean([judged[p] for p in both])), 4)}
    return out


# =====================================================================================================================
# the judged reading: A55's blind protocol on W's and R's replies (sheets, then score)
# =====================================================================================================================

SHEETS_DIR = "runs/a55-simple-judge"                 # sheets beside the runs, not in docs/log; the key outside the repo
KEY_DIR = ROOT.parent / "jepa-scratch"
KAPPA_MIN, CONTROL_MIN, ROTATION_MAX = 0.6, 9, 3


def _split_prefix(split: str, draw: str = "") -> str:
    """The judging files' prefix. The test split's first judging keeps the names it used; another split, or a later
    round on a split (``--draw``, e.g. P5's after P4's on dev), is named for it, so no round writes over another."""
    if split == "test" and not draw:
        return ""
    return f"{split}-" + (f"{draw}-" if draw else "")


def sheet_files(judge: int, number: int, split: str = "test", draw: str = "") -> tuple[Path, Path]:
    stem = ROOT / SHEETS_DIR / f"{_split_prefix(split, draw)}judge{judge}-sheet{number:02d}"
    return stem.with_suffix(".md"), stem.with_suffix(".json")


def labels_file(judge: int, number: int, split: str = "test", draw: str = "") -> Path:
    return KEY_DIR / "a55-simple-judge" / f"{_split_prefix(split, draw)}j{judge}-labels-sheet{number:02d}.jsonl"


def key_file(judge: int, split: str = "test", draw: str = "") -> Path:
    return KEY_DIR / f"a55-simple-{_split_prefix(split, draw)}judge{judge}-key.json"


def write_judge_sheets(sheets: list[dict], infos: dict, *, judge: int, salt: str, split: str = "test",
                       draw: str = "") -> dict:
    """`a55_eval.write_sheets` with this experiment's own paths: opaque ids under ``salt``, rows shuffled, markdown for
    the judge and JSON for the label check, and the key (outside the repository) saying what each id is."""
    key = {"judge": judge, "salt": salt, "sheets": {}}
    for s in sheets:
        n, rows, keyed = s["sheet"], [], {}
        for it in s["items"]:
            info = infos[it["probe"]]
            oid = E.opaque_id(salt, 1, n, it["probe"], it["reply"])
            if oid in keyed:
                raise RuntimeError("two items drew the same opaque id: draw again with another salt")
            rows.append({"id": oid, "question": E.question_shown(info), "gold": E.gold_block(info),
                         "reply": it["reply"]})
            keyed[oid] = {k: it[k] for k in ("kind", "probe", "arms", "control", "label", "sub", "from") if k in it}
        random.Random(f"{salt}:{n}:shuffle").shuffle(rows)
        md, js = sheet_files(judge, n, split, draw)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(E.sheet_markdown(rows, split=split, judge=judge, number=n), encoding="utf-8")
        write_json(js, {"judge": judge, "sheet": n, "items": rows})
        key["sheets"][str(n)] = {"ids": keyed, "labels": str(labels_file(judge, n, split, draw)),
                                 "md": str(md.relative_to(ROOT))}
    return key


def split_infos(args) -> dict:
    """The split's probes, with A55's test probes beside them: the controls are replies to test probes."""
    test = E.all_infos("test")
    return test if args.split == "test" else {**test, **all_infos(args.split, open_sealed=args.open_sealed)}


def arm_run(args, arm: str) -> Path:
    """An arm's run file: this script's own arms beside ``--out``, as `scripts/a55_product.py` writes P3's; A55's
    committed arms (C, F, Co) where A55 wrote them."""
    path = run_path(args.out, arm)
    if path.exists() or arm not in COMMITTED_BY_SPLIT[args.split]:
        return path
    return ROOT / COMMITTED_BY_SPLIT[args.split][arm]


def judge_items(args) -> tuple[list[dict], dict, list[dict]]:
    infos = split_infos(args)
    test = {k: v for k, v in infos.items() if k.startswith("c-test-")}
    controls = E.read_controls(ROOT / E.CONTROLS, test_probes=test)
    arms = E.csv(args.arms)
    runs = {arm: json.loads(arm_run(args, arm).read_text()) for arm in arms}
    n_eps = len(load_episodes(args.split, open_sealed=args.open_sealed)[0])
    short = [arm for arm, r in runs.items()
             if sum(1 for e in r["episodes"].values() if e.get("status") == "done") < n_eps]
    if short and not args.limit:
        raise SystemExit(f"--mode sheets: {short} has not finished all {n_eps} {args.split} episodes "
                         "(judge the finished arms alone)")
    replies = [{"probe": p["probe"], "arm": arm, "shown": p.get("shown") or ""}
               for arm, r in runs.items() for p in E.done_probes(r)]
    if getattr(args, "pair", None):
        replies = [r for r in replies if r["probe"] in differing(replies, *pair_arms(args.pair))]
    items = E.items_of([r for r in replies if r["shown"].strip()])
    # The rotation mutant is a candidate's right answers moved onto other probes of the round's own split (rubric §7).
    # Until the A63 audit of 2026-10-26 it took whichever arm came first (Co's, there) and could land on the controls'
    # A55 test probes.
    candidate = next((a for a in arms if a not in REFERENCE_ARMS), arms[0])
    own = infos if args.split == "test" else {p: v for p, v in infos.items() if not p.startswith("c-test-")}
    items += E.rotation_items({E.C: runs[candidate]}, own, seed=SEED)
    return items, infos, controls


def pair_arms(pair: str) -> tuple[str, str]:
    """``--pair NEW:OLD``: a later round judging NEW where it differs from OLD (P5's round: ``P5:P4``)."""
    new, sep, old = str(pair).partition(":")
    if not (sep and new and old and new != old):
        raise SystemExit(f"--pair takes NEW:OLD, two arms, got {pair!r}")
    return new, old


def differing(replies: list[dict], new: str, old: str) -> set[str]:
    """The probes where ``new``'s reply is not ``old``'s, word for word after the ends are stripped. A probe the two
    answered with the same text keeps ``old``'s label for both: the same reply to the same question is the same
    judgment, and judging it again would only measure the judges."""
    by = {(r["arm"], r["probe"]): r["shown"].strip() for r in replies}
    return {p for (a, p), text in by.items() if a == new and by.get((old, p)) != text}


def sheets(args) -> int:
    """Judge 1's sheets over every distinct W and R reply, with 30 of R's answers rotated onto other probes (any judged
    reasonable there is a judging fault) and 10 + 10 controls a sheet (`a55_eval.assign_sheets`). With --judge 2, drawn
    once judge 1 has labelled every sheet, a fresh judge's sheets as A55 drew them (`judge2_draw`), with new ids and
    new controls."""
    items, infos, controls = judge_items(args)
    salt = os.urandom(16).hex()
    drawn = None
    if args.judge == 2:
        k1 = json.loads(key_file(1, args.split, args.draw).read_text())
        checks1, lab1 = read_labels(k1)
        if not all(c["valid"] for c in checks1.values()):
            raise SystemExit("judge 2's draw reads judge 1's labels (A55 §4): every judge-1 sheet labelled and valid "
                             "first")
        pool = []
        for s in k1["sheets"].values():
            reply = {x["id"]: x["reply"] for x in json.loads((ROOT / s["md"]).with_suffix(".json").read_text())["items"]}
            pool += [dict(v, judge1=oid, reply=reply[oid]) for oid, v in s["ids"].items() if v["kind"] == "reply"]
        contested = pair_arms(k1["pair"]) if k1.get("pair") else \
            tuple(dict.fromkeys(a for it in pool for a in it["arms"] if a not in REFERENCE_ARMS))
        items, drawn = judge2_draw(pool, {oid: v["label"] for oid, v in lab1.items()}, infos, contested, salt)
    kp = key_file(args.judge, args.split, args.draw)
    if kp.exists():
        raise SystemExit(f"{kp} exists: a draw never writes over a key")
    sheets_drawn = E.assign_sheets(items, controls, size=E.SHEET_SIZE, seed=salt)
    key = write_judge_sheets(sheets_drawn, infos, judge=args.judge, salt=salt, split=args.split, draw=args.draw)
    if args.pair:
        key["pair"] = args.pair                      # what this round judged, read back by --mode paired
    if drawn is not None:
        key["drawn"] = drawn                         # judge 2's draw, by why (A55 §4)
    write_json(kp, key)
    n_items = sum(len(s["ids"]) for s in key["sheets"].values())
    say(f"judge {args.judge}: {len(sheets_drawn)} sheets, {n_items} items under {SHEETS_DIR}/"
        f"{_split_prefix(args.split, args.draw)}judge{args.judge}-sheet*.md; labels go to "
        f"{KEY_DIR / 'a55-simple-judge'}; the key at {kp}")
    return 0


def judge2_draw(pool: list[dict], labels: dict[str, str], infos: dict, contested: tuple, seed: str) -> tuple[list, dict]:
    """Judge 2's items as A55 drew them (§4, `a55_eval.blind2`), from judge 1's ``labels`` of the reply items in
    ``pool``. Three kinds are drawn:
    - every reply of a probe whose ``contested`` arms judge 1 labelled apart: a pairing's two arms, or a round's
      candidates. A reference against a candidate decides nothing.
    - every short-gold reply where judge 1 and the automatic rule disagree (`a55_eval.auto_label`);
    - a stratified `a55_eval.SAMPLE_SHARE` of the rest, by arm and category with the largest remainders, where kappa
      is read.
    Until the sealed audit of 2026-10-26, these rounds drew the stratified sample alone (15%), so most of a pairing's
    deciding probes rested on one judge."""
    by_probe: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for it in pool:
        for arm in it["arms"]:
            if arm in contested:
                by_probe[it["probe"]][arm].add(labels[it["judge1"]])
    disputed = sorted(p for p, arms in by_probe.items() if len(set().union(*arms.values())) > 1)
    chosen = {it["judge1"]: "disputed" for it in pool
              if it["probe"] in disputed and any(a in contested for a in it["arms"])}
    for it in pool:
        if it["judge1"] not in chosen:
            auto = E.auto_label(it["reply"], infos[it["probe"]])
            if auto is not None and auto != labels[it["judge1"]]:
                chosen[it["judge1"]] = "short_gold"
    rest = [it for it in pool if it["judge1"] not in chosen]
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for it in rest:
        strata[(it["arms"][0], infos[it["probe"]]["category"])].append(it)
    total = math.ceil(E.SAMPLE_SHARE * len(rest))
    share = {s: E.SAMPLE_SHARE * len(v) for s, v in strata.items()}
    take = {s: int(math.floor(x)) for s, x in share.items()}
    for s in sorted(share, key=lambda s: (-(share[s] - take[s]), s))[:max(0, total - sum(take.values()))]:
        take[s] += 1
    rng = random.Random(f"{seed}|judge2")
    for s in sorted(strata):
        for it in rng.sample(sorted(strata[s], key=lambda x: x["judge1"]), min(take[s], len(strata[s]))):
            chosen[it["judge1"]] = "sample"
    items = [{k: v for k, v in it.items() if k != "judge1"} for it in pool if it["judge1"] in chosen]
    return items, {"disputed": disputed, "contested": list(contested), "why": dict(Counter(chosen.values())),
                   "sample_of": len(rest)}


def read_labels(key: dict) -> tuple[dict, dict]:
    """Per sheet: its control and rotation counts, and every reply item's (probe, arms, label)."""
    checks, out = {}, {}
    for n, s in key["sheets"].items():
        path = Path(s["labels"])
        got = {json.loads(line)["id"]: json.loads(line) for line in path.read_text().splitlines() if line.strip()} \
            if path.exists() else {}
        missing = [oid for oid in s["ids"] if oid not in got]
        ctrl = Counter()
        for oid, v in s["ids"].items():
            lab = (got.get(oid) or {}).get("label")
            if v["kind"] == "control":
                ctrl[(v["label"], lab == v["label"])] += 1
            elif v["kind"] == "rotation":
                ctrl[("rotation", lab == E.REASONABLE)] += 1
            elif v["kind"] == "reply" and lab is not None:
                out[oid] = {"probe": v["probe"], "arms": v["arms"], "label": lab}
        checks[n] = {"missing": len(missing), "reasonable_controls_held": ctrl[(E.REASONABLE, True)],
                     "not_controls_held": ctrl[(E.NOT, True)], "rotations_accepted": ctrl[("rotation", True)],
                     "valid": not missing and ctrl[(E.REASONABLE, True)] >= CONTROL_MIN
                     and ctrl[(E.NOT, True)] >= CONTROL_MIN}
    return checks, out


def kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    if not pairs:
        return None
    po = sum(a == b for a, b in pairs) / len(pairs)
    pa, pb = sum(a for a, _ in pairs) / len(pairs), sum(b for _, b in pairs) / len(pairs)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def judged_round(split: str, draw: str = "") -> dict:
    """One judging round, read: each sheet's controls and rotations, judge 2's kappa against judge 1, whether the round
    is valid (every sheet's controls held, >= 9 of 10 each way; at most 3 rotated answers accepted; judge 2 agreeing
    at kappa >= 0.6), and every (arm, probe)'s label under both of the rubric's merges (§7, `a55_eval.STRICT_MERGE`).
    ``labels`` is a candidate's: reasonable only if every judge who labelled the reply says so. ``labels_any`` is a
    reference's: reasonable if any judge does. Every arm a first round judges is a candidate against bar E. In a later
    round's pairing NEW:OLD, OLD is the reference and wins disagreements: the sealed audit of 2026-10-26 found the
    strict merge on OLD had given P5 a win (c-sealed-006-p2) that one judge of two had given R3."""
    k1 = json.loads(key_file(1, split, draw).read_text())
    checks1, lab1 = read_labels(k1)
    k2p = key_file(2, split, draw)
    checks2, lab2 = read_labels(json.loads(k2p.read_text())) if k2p.exists() else ({}, {})
    rotations = sum(c["rotations_accepted"] for c in checks1.values())
    merged: dict[tuple[str, str], list[bool]] = defaultdict(list)
    first: dict[tuple[str, str], bool] = {}
    for lab in (lab1, lab2):
        for v in lab.values():
            for arm in v["arms"]:
                merged[(arm, v["probe"])].append(v["label"] == E.REASONABLE)
    for v in lab1.values():
        for arm in v["arms"]:
            first[(arm, v["probe"])] = v["label"] == E.REASONABLE
    # One pair an item, whatever arms gave its text: an item two arms share was labelled once by each judge.
    pairs = [(first[(v["arms"][0], v["probe"])], v["label"] == E.REASONABLE) for v in lab2.values()
             if (v["arms"][0], v["probe"]) in first]
    k = kappa(pairs)
    valid = all(c["valid"] for c in checks1.values()) and rotations <= ROTATION_MAX and \
        (not checks2 or (all(c["valid"] for c in checks2.values()) and k is not None and k >= KAPPA_MIN))
    return {"key": k1, "checks1": checks1, "checks2": checks2, "rotations": rotations, "kappa": k,
            "kappa_n": len(pairs), "valid": valid, "labels": {key: all(v) for key, v in merged.items()},
            "labels_any": {key: any(v) for key, v in merged.items()}}


def exact_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """The exact (Clopper-Pearson) interval on ``k`` of ``n``, by bisection on the binomial tail: E2's ten never-told
    probes are too few for a bootstrap to mean anything."""
    def at_least(j: int, p: float) -> float:          # P(X >= j | p), rising in p
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(j, n + 1))

    def solve(j: int, want: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if at_least(j, mid) < want else (lo, mid)
        return (lo + hi) / 2

    a = (1 - level) / 2
    low = 0.0 if k == 0 else solve(k, a)                                # P(X >= k | low) = a
    high = 1.0 if k == n else solve(k + 1, 1 - a)                       # P(X <= k | high) = a
    return round(low, 4), round(high, 4)


def arm_reading(lab: dict[str, bool], infos: dict, rng: np.random.Generator) -> dict:
    """An arm's E1 (answerable judged reasonable, with a bootstrap interval), E2 (never-told declined, with its exact
    interval) and cells."""
    ans = np.array([float(v) for p, v in lab.items() if infos[p]["category"] != E.NT])
    nt = [v for p, v in lab.items() if infos[p]["category"] == E.NT]
    lo, hi = boot_mean(ans, rng) if len(ans) else (None, None)
    nt_lo, nt_hi = exact_interval(int(sum(nt)), len(nt)) if nt else (None, None)
    cells = {c: round(float(np.mean([v for p, v in lab.items() if infos[p]["category"] == c])), 4)
             for c in E.CATEGORIES if any(infos[p]["category"] == c for p in lab)}
    return {"E1": {"value": round(float(ans.mean()), 4) if len(ans) else None, "lo": lo, "hi": hi, "n": int(len(ans))},
            "E2": {"value": round(float(np.mean(nt)), 4) if nt else None, "lo": nt_lo, "hi": nt_hi, "n": len(nt)},
            "cells": cells}


def paired_count(a: dict[str, bool], b: dict[str, bool], infos: dict, names=("only_arm", "only_C")) -> dict:
    """``a`` against ``b`` on the answerable probes both carry a label for: how many only each got (under ``names``),
    and the exact McNemar."""
    both = [p for p in a if p in b and infos[p]["category"] != E.NT]
    only_a = sum(1 for p in both if a[p] and not b[p])
    only_b = sum(1 for p in both if b[p] and not a[p])
    return {"n": len(both), names[0]: only_a, names[1]: only_b,
            "mcnemar_p": mcnemar_p(only_a, only_b) if both else None}     # no pairs is no test, not p 1.0


def score(args) -> int:
    """The judged reading of W and R, as A55 read C (`judged_round`): E1 over answerable probes and E2 (never-told
    declined) beside C's committed judged labels, with the pairing against C."""
    infos = split_infos(args)
    rd = judged_round(args.split, args.draw)
    labels = {k: (rd["labels_any"] if k[0] in REFERENCE_ARMS else rd["labels"])[k] for k in rd["labels"]}
    judged_arms = [a for a in dict.fromkeys((*ARMS, *JUDGE_ONLY, *SEALED_ARMS, *COMMITTED_BY_SPLIT[args.split]))
                   if any(k[0] == a for k in labels)]
    # C judged on these sheets (dev: P3's re-gate puts C beside it), else A55's own judging of C (test).
    c_judged = ({p: v for (a, p), v in labels.items() if a == E.C} if E.C in judged_arms
                else judged_c(sorted(glob.glob(str(ROOT / JUDGED)))) if args.split == "test" else {})
    rng = np.random.default_rng(SEED)
    out = {"split": args.split,
           "what": f"A55's {args.split} split, judged blind under its rubric and its merge (§7: a candidate loses every "
                   "disagreement, a reference -- the floor, the ceiling -- wins it): the arms below"
                   + (", beside the shipped line C (judged in A55: E1 0.593, E2 0.75) and Co (0.888)"
                      if args.split == "test" else ""),
           "valid": rd["valid"], "sheets_judge1": rd["checks1"], "sheets_judge2": rd["checks2"],
           "rotations_accepted": rd["rotations"], "kappa": rd["kappa"], "kappa_n": rd["kappa_n"], "arms": {},
           "paired_vs_C": {}}
    for arm in judged_arms:
        lab = {p: v for (a, p), v in labels.items() if a == arm}
        out["arms"][arm] = arm_reading(lab, infos, rng)
        out["paired_vs_C"][arm] = paired_count(lab, c_judged, infos)
    write_json(ROOT / args.judged, out)
    say(f"judged: valid {rd['valid']}; " + "; ".join(f"{a} E1 {v['E1']['value']} [{v['E1']['lo']}, {v['E1']['hi']}] E2 "
                                                     f"{v['E2']['value']}" for a, v in out["arms"].items())
        + f"; kappa {rd['kappa']}; wrote {args.judged}")
    return 0


def paired(args) -> int:
    """A later round read with the first (``--pair NEW:OLD --draw <round>``; P5's, fixed before its run in
    configs/a55-product-dev-p5.json). On a probe where NEW's reply differs from OLD's both labels are the later round's,
    since both replies were on its sheets; on one where they are the same text NEW keeps OLD's first-round label.
    NEW against OLD paired over the answerable probes, and NEW's E1 and E2 beside R3's and C's first-round readings in
    `score`'s shape, so `a55_product --mode near-judged` reads NEAR_JUDGED off it. The two rounds' agreement on OLD's
    replies judged in both is the check on mixing rounds: the same text, two sets of judges."""
    new, old = pair_arms(args.pair)
    infos = split_infos(args)
    base, later = judged_round(args.split), judged_round(args.split, args.draw)
    if later["key"].get("pair") != args.pair:
        raise SystemExit(f"round {args.draw!r} judged {later['key'].get('pair')!r}, not {args.pair!r}")
    runs = {a: json.loads(arm_run(args, a).read_text()) for a in (new, old)}
    replies = [{"probe": p["probe"], "arm": arm, "shown": p.get("shown") or ""}
               for arm, r in runs.items() for p in E.done_probes(r)]
    diff = differing(replies, new, old)
    probes = sorted({r["probe"] for r in replies if r["arm"] == new})
    shown = {(r["arm"], r["probe"]): r["shown"].strip() for r in replies}
    lab = {a: {} for a in (new, old)}
    for p in probes:
        for a in (new, old):
            if (a, p) in shown and not shown[(a, p)]:
                # An empty reply never reaches a sheet. The rubric's EMPTY is a NOT, so it stays in the count rather
                # than leaving it, which favoured an arm that sometimes says nothing (`score` still drops it).
                lab[a][p] = False
                continue
            # Where the replies differ, NEW is the candidate and OLD the reference (rubric §7). The same text keeps its
            # one first-round label for both, so a merge never parts two identical replies.
            later_labels = later["labels"] if a == new else later["labels_any"]
            got = later_labels.get((a, p)) if p in diff else base["labels"].get((old, p))
            if got is not None:
                lab[a][p] = got
    again = [p for p in diff if (old, p) in base["labels"] and (old, p) in later["labels"]]
    rng = np.random.default_rng(SEED)
    first = {a: {p: v for (b, p), v in base["labels"].items() if b == a} for a in (R3, E.C)}
    out = {"split": args.split, "pair": args.pair, "draw": args.draw,
           "what": f"{new} judged where its reply differs from {old}'s (round {args.draw!r}, both replies on its sheets), "
                   f"else {old}'s first-round label; R3 and C from the first round",
           "valid": base["valid"] and later["valid"],
           "rounds": {r: {"valid": d["valid"], "rotations_accepted": d["rotations"], "kappa": d["kappa"],
                          "kappa_n": d["kappa_n"]} for r, d in (("first", base), (args.draw, later))},
           "differing": len(diff), "probes": len(probes),
           "cross_round": {"n": len(again), "agree": sum(base["labels"][(old, p)] == later["labels"][(old, p)]
                                                         for p in again),
                           "kappa": kappa([(base["labels"][(old, p)], later["labels"][(old, p)]) for p in again]),
                           # Where the two rounds' judges differ on the same text, both read by every judge (like for
                           # like); the pairing reads OLD's later label as the reference's, so a judge's dissent in the
                           # later round no longer hands NEW a win.
                           "flips": sorted(p for p in again if base["labels"][(old, p)] != later["labels"][(old, p)])},
           "paired": {f"{new}_vs_{old}": paired_count(lab[new], lab[old], infos, (f"only_{new}", f"only_{old}"))},
           # The discordant answerable probes by name, for reading the pairing by cause (which of them saw a change).
           "discordant": {f"only_{a}": sorted(p for p in lab[a] if p in lab[b] and infos[p]["category"] != E.NT
                                              and lab[a][p] and not lab[b][p])
                          for a, b in ((new, old), (old, new))},
           # Both arms as the pairing reads them; R3 and C as their own first round read them, apart, so an OLD that is
           # R3 (R3U's, R3D's, the sealed round's) is never shown with one set of labels beside a pairing of another.
           "arms": {a: arm_reading(lab[a], infos, rng) for a in (new, old)},
           # Each probe's label as the pairing reads it, so a reading over any cells (A63's CT and the rest, decision
           # 72) is made from this file alone.
           "labels": {a: dict(sorted(lab[a].items())) for a in (new, old)},
           "first_round": {a: arm_reading(first[a], infos, rng) for a in (R3, E.C) if first[a]},
           # NEW against C only: OLD's later-round labels beside C's first-round ones would count one text twice
           # (where OLD's reply is C's word for word, as on a flipped probe), so OLD's pairing with C is round one's.
           "paired_vs_C": {new: paired_count(lab[new], first[E.C], infos)}}
    write_json(ROOT / args.judged, out)
    pc = out["paired"][f"{new}_vs_{old}"]
    say(f"paired: valid {out['valid']}; {new} E1 {out['arms'][new]['E1']['value']} vs {old} "
        f"{out['arms'][old]['E1']['value']} ({pc[f'only_{new}']} vs {pc[f'only_{old}']}, p {pc['mcnemar_p']}); "
        f"differing {len(diff)}; cross-round {out['cross_round']}; wrote {args.judged}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("plan", "run", "summary", "sheets", "score", "paired"), default="summary")
    ap.add_argument("--judge", type=int, choices=(1, 2), default=1)
    ap.add_argument("--judged", default=OUT + "-judged.json")
    ap.add_argument("--draw", default="", help="sheets/score/paired: a later judging round's name on a split (P5's: "
                                                "p5), so its sheets and keys are its own")
    ap.add_argument("--pair", default="", help="sheets: judge NEW where its reply differs from OLD's, both replies "
                                               "(NEW:OLD, P5's round: P5:P4); paired: read that round with the first")
    ap.add_argument("--split", choices=("dev", "test", "sealed", A63), default="test")
    ap.add_argument("--open-sealed", action="store_true", help="read the sealed set (R2's one confirmation)")
    ap.add_argument("--arms", default="W,R")
    ap.add_argument("--episodes", default="", help="comma-separated episode ids (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="the first N episodes only (a smoke)")
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT, help="the run files' prefix: <out>-run-W.json, <out>-run-R.json")
    ap.add_argument("--summary", default=OUT + ".json")
    ap.add_argument("--plan-out", default=OUT + "-plan.json")
    ap.add_argument("--plan-ks", default="", help="plan: R3's search also at these budgets (comma-separated), as R3@k")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cool-at", type=float, default=COOL_AT)
    ap.add_argument("--cool-to", type=float, default=COOL_TO)
    ap.add_argument("--stop-at", type=float, default=STOP_AT)
    ap.add_argument("--max-wait", type=float, default=MAX_WAIT)
    ap.add_argument("--no-guard", action="store_true", help="run where no CPU sensor exists (never the laptop)")
    ap.add_argument("--pace", type=float, default=0.0, help="seconds slept before each decoded token (the laptop)")
    ap.add_argument("--read-every", type=float, default=0.5, help="the per-token governor's read interval, seconds")
    ap.add_argument("--start-below", type=float, default=0.0, help="wait for the CPU to fall below this before starting")
    ap.add_argument("--mind", default="", help="run, the R3H arms: the hop's training chains (build_mind_data's output)")
    ap.add_argument("--hop-seed", type=int, default=None, help="run, the R3H arms: the predictor's seed (a63_recall's)")
    ap.add_argument("--hop-seed-from", default="", help="run, the R3H arms: a63_recall's artefact, whose "
                                                        "seed_for_answers gives the seed")
    args = ap.parse_args(argv)
    if args.pair:
        if args.mode not in ("sheets", "paired") or not args.draw:
            raise SystemExit("--pair is a later round's (--mode sheets or paired, with its --draw)")
        args.arms = ",".join(pair_arms(args.pair))
    judged_too = (*JUDGE_ONLY, *COMMITTED_BY_SPLIT[args.split]) if args.mode in ("sheets", "score", "paired") else ()
    runnable = ARMS + (SEALED_ARMS if args.split in READ_ONCE else ())
    if bad := [a for a in E.csv(args.arms) if a not in runnable + judged_too]:
        raise SystemExit(f"--arms takes {', '.join(runnable)} (and to judge, {judged_too}), got {bad}")
    if args.mode == "paired":
        if not args.pair:
            raise SystemExit("--mode paired reads a later round: give its --pair and --draw")
        return paired(args)
    if args.mode == "plan":
        return plan(args)
    if args.mode == "run":
        return run(args)
    if args.mode == "sheets":
        return sheets(args)
    if args.mode == "score":
        return score(args)
    write_json(ROOT / args.summary, summary(args))
    say(f"summary: {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
