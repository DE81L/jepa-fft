#!/usr/bin/env python3
"""Row A33, "it remembers what it said": the evaluation, as pre-registered on 2026-09-30
(`docs/plan/endgame.md`, Phase 6).

Three modes, one artefact each.

``--mode check`` (CPU, no model, seconds). What the CPU can settle before any GPU time:

* the dev/test disjointness of `scripts/build_self_data.py`'s files, recomputed from the files
  and their manifest's hashes;
* `system.about_self`'s firing: on **no** question of the A1-A3 dev episodes (bar: 0), and on
  >= 0.95 of the held-out **test** phrasings of the self questions (every cell, (d) included:
  a question about something never said is still a question about what it said);
* the A1-A3 CPU guard: recall ids byte-identical with self-writes on and off, over the dev
  episodes replayed through `Mind.turn_detail` with chat distractors. The real encoder does not
  load on this box (the reader is a 1.7B model), so the replay runs a deterministic hashing
  encoder; what it pins is the plumbing -- that a reply written to the self store cannot move a
  told recall -- and the GPU guard below repeats the comparison on the real encoder.

``--mode self`` (GPU). The scripted replies go in through `Mind.remember_reply`, so the gold is
known; every question is asked through `Mind.ask_many`, the product's ask route. Arms, over the
same episodes and one loaded model:

  system            self-memory on, the rule, the replies written
  floor_off         self-memory off: today's system
  floor_shuffled    the replies written, then their latents permuted among the episode's self
                    entries (keys kept): a reader that still answers is answering the question
  ceiling_latents   the reader handed the support reply's own latents, no retrieval
  ceiling_text      the bridge handed the support reply's text (`Mind.answer_from_texts`)
  m1_no_prefix      mutant M1: the entry without "You said: {line}"; (a) and (b) must fall
  m2_never          mutant M2: `about_self` forced false; the result must drop to the floor

Scored by containment (`jepa.mind.data.contains`) per cell, then pooled over (a)-(c); (d) by
abstention. Bars: pool, (a) and (b) >= 0.70; (d) abstains >= 0.70. 95 % bootstrap intervals over
questions; the mutant checks are paired intervals on the same questions.

``--mode guard`` (GPU). The A1-A3 episodes through `Mind.turn_detail` -- every line told as a
turn, a chat distractor every ``--distract-every`` lines, one sleep, every question as a turn --
with self-memory ``off``, ``on``, and mutant M3 (``m3``: a self slot on every ask plus a planted
stale echo of every changed fact's old value). Paired on-minus-off intervals over questions:
A1 F1 lower bound >= -0.02, latest-value lower bound >= -0.03, stale upper bound <= +0.03, A3
abstain recall within +-0.03; M3's stale rate must rise over ``on`` (paired lower bound > 0).

**``--system v2``** is row A33 v2 (pre-registered 2026-09-30): the same modes over
``build_self_data.py --version 2``'s data, with `system.Mind`'s three v2 flags --
``self_verbatim``, ``self_bind``, ``self_route="v2"`` -- set per arm (`V2_ARMS`, `V2_GUARD_ARMS`),
v1's arms kept and v1 itself added as a floor (``floor_v1``), and (d) read on the fired questions
as well as overall. A v1 run is unchanged, artefact for artefact. Two modes are v2's alone:

``--mode routing-heldout`` (CPU, once). Routing v2 on the independent phrasings of
``configs/a33-self-questions-independent.txt`` and on the A1-A3 dev questions, with the rule's
fingerprint; it refuses to run again once its artefact exists (`routing_heldout`).

``--mode recall`` (CPU, torch, under the heavy lock). The self store's recall on the real key
(bge-small, `KeyEncoder`) with and without the request prefix: whether the v2 eval lets recall,
and M1's code half, fail (`support_recall`).

**``--self-route v4 --self-route-head <file>``** (with ``--system v2``, modes ``self`` and ``guard``) is
row A33 routing v4's end-to-end eval: every arm that routes by v2's rule routes by v4's head on the
reader's own state instead (`arm_flags`), so routing and memory are measured together; the floors
keep their own routes (``floor_v1`` is v1). The artefact adds ``route_v4`` (the head, its sha256 and
the route's fingerprint, `system.self_route_v4_fingerprint`) and each v4 arm's ``route_cost``, the
registered price: texts scored, forwards, seconds. Without the flag nothing is written differently.

**``--self-chat verbatim``** (with ``--system v2``, mode ``guard``) is row A33 v5's first guard: the arms
that keep their self entries' words (``on``, ``m3``) also show a recalled one on the chat route as those
words (`system.Mind`'s ``self_chat``, `chat_flags`), so A1-A3's chat-routed turns see v5's slot. The
artefact's ``arm_flags`` say which arm ran it, and each arm's ``chat_with_self_entry`` how many questions
the slot reached (`chat_with_self_entry`). Without the flag nothing is written differently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_self_data as BSD  # noqa: E402
from jepa.mind.data import contains as CONTAINS  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import (SELF_BIND_THETA, SELF_CHAT_RECONSTRUCT, SELF_CHAT_VERBATIM, SELF_ID_BASE,  # noqa: E402
                              SELF_RECALL_ALWAYS, SELF_RECALL_NEVER, SELF_RECALL_RULE, SELF_ROUTE_V1, SELF_ROUTE_V2,
                              SELF_ROUTE_V4, SELF_ROUTE_V4_BATCH, SELF_ROUTE_V4_MAX_LEN, Mind, about_self,
                              about_self_v2, is_abstention, self_coverage, self_entry_text, self_route_fingerprint,
                              self_route_v4_fingerprint)
from jepa.mind.types import Encoded  # noqa: E402

IDK = "I don't know"
ANSWERABLE = ("suggest", "code", "echo")
SELF_ARMS = ("system", "floor_off", "floor_shuffled", "ceiling_latents", "ceiling_text", "m1_no_prefix", "m2_never")
GUARD_ARMS = ("off", "on", "m3")
BARS = {"contains_pool": 0.70, "contains_suggest": 0.70, "contains_code": 0.70, "abstain_never": 0.70,
        "fires_held_out": 0.95, "fires_a1_a3_dev": 0}
# Row A33 v2 (pre-registered 2026-09-30): every v1 arm, v1 itself as a floor, and the system without
# its binding check (reported, not barred: what the check buys on (d) and costs on (a)-(c)). Each
# arm is the flags it runs with; ``shuffle`` permutes the self entries' latents and texts, keys kept.
_V2 = dict(on=True, recall=SELF_RECALL_RULE, verbatim=True, bind=True, route=SELF_ROUTE_V2)
V2_ARMS = {"system": _V2, "floor_off": dict(on=False), "floor_shuffled": {**_V2, "shuffle": True},
           "floor_v1": dict(on=True, recall=SELF_RECALL_RULE), "ceiling_latents": _V2, "ceiling_text": _V2,
           "m1_no_prefix": {**_V2, "prefix": False}, "m2_never": {**_V2, "recall": SELF_RECALL_NEVER},
           "v2_no_bind": {**_V2, "bind": False}}
SELF_ARMS_V2 = tuple(V2_ARMS)
V2_GUARD_ARMS = {"off": dict(on=False), "on": _V2, "m3": {**_V2, "recall": SELF_RECALL_ALWAYS}}
# The v2 bars: v1's, and (d)'s abstention read on the questions the rule fired on as well.
BARS_V2 = {**{k: BARS[k] for k in ("contains_pool", "contains_suggest", "contains_code", "abstain_never")},
           "abstain_never_fired": 0.70, "fires_held_out": 0.95, "fires_a1_a3_dev": 0}
# The binding check's theta is the largest of these at which every dev cell keeps its support bound
# on at least this fraction of its questions (`bind_dev`).
BIND_GRID = (0.25, 0.34, 0.4, 0.5, 0.6, 0.67, 0.75, 0.8, 1.0)
BIND_KEEP = 0.98
# The independent held-out routing phrasings (A33 v2, part 3): headings and the counts the format says.
ROUTING_FILE = ROOT / "configs" / "a33-self-questions-independent.txt"
ROUTING_COUNTS = {"self": 40, "user": 40, "other": 20}
HELDOUT_REFUSED = 6
EVAL_INVALID = 5
# Routing v2's dev evidence beside v1's dev and test phrasings: written for the rule's design before
# it was frozen, by the rule's own author, so a design aid and never a held-out number. ``self``
# asks what the assistant said, wrote, suggested or gave; ``user`` asks what the user told it (the
# told store's questions); ``other`` is everything else a chat turn holds.
ROUTING_DEV = {
    "self": [
        "What did you tell me about my sister's new job?", "What name did you suggest for my boat?",
        "Which dishes did you recommend for the party?", "What was the function you wrote called?",
        "What did you call the helper function?", "Remind me what you suggested for the team name.",
        "What was your suggestion for the logo colour?", "What was the name of the script you gave me?",
        "Which book did you recommend last week?", "What did you say the deadline was?",
        "Earlier you mentioned a shortcut; what was it?", "What were the three ideas you came up with?",
        "Can you repeat the answer you gave me about the train times?",
        "What was your answer to my question about the budget?", "Which variable name did you use in that snippet?",
        "What did you name the class in your code?", "What was in the list you made for the trip?",
        "What did you advise me to do about the leak?", "You told me something about my landlord earlier; what was it?",
        "What did you mean by idempotent?", "What was the password you generated for me?",
        "How long did you say the bread should rest?", "Which route did you propose for the hike?",
        "What was the second option you offered?", "Where did you tell me to park?", "What was the regex you gave me?",
        "What did you end up calling the project?", "Which names had you picked out for the kittens?",
        "What did your last reply say about the refund?", "What was the formula you used for the interest?",
        "Didn't you say the museum opens at nine?", "What exactly did you recommend for my back pain?",
        "What was the title you suggested for my essay?", "Can you remind me of your advice about the interview?",
        "What was that function of yours called again?", "What did you just say about the weather?",
        "Which of the playlists you listed was the calm one?", "What did you say my uncle does for a living?",
        "What have you told me about my cousin so far?", "What was the translation you gave for good luck?",
        "Which colour did you choose for the chart?", "What was the estimate you calculated for the move?",
        "What was the SQL query you wrote for me?", "Which steps did you describe for resetting the router?",
        "What was the example you showed me?", "What did you promise to remind me about?",
        "What was the first thing you explained about taxes?", "What did you reply when I asked about the flight?",
        "Which tool did you recommend for the job?", "What was the gift idea you had for my mum?",
        "What was the name you gave to the variable?", "Which recipe did you send me?",
        "What was the joke you told earlier?", "What did you write in the email draft?",
        "What were the pros you listed for the new laptop?", "Which package did you say I should install?",
        "What was the tip you shared about saving money?", "What did you summarise from the article?",
        "What did you pick as the best option?", "What was the word you spelled out for me?",
        "What had you said the total came to?", "Were you the one who suggested Lisbon?",
        "What was that recipe again?", "Can you repeat the function from earlier?",
        "What were those three steps again?", "Remind me of the list of ideas for the party.",
    ],
    "user": [
        "What did I tell you about my sister's new job?", "Do you remember where I parked?", "What's my dog's name?",
        "Where did I say my uncle lives?", "Did I mention my trip to you?", "What have I told you about my job?",
        "What do you know about my family?", "Can you recall what I said about my car?",
        "What did I say my favourite colour was?", "What did I ask you to remember?",
        "Do you know where my brother lives?", "What did I name my cat?", "Have I told you my address?",
        "What did I tell you I wanted for my birthday?", "What did you learn about me today?",
        "What do you have stored about my job?", "What have you remembered about my kids?",
        "What did I say to you about my boss?", "Did you catch what I said about my boss?",
        "What did you hear me say about Paris?", "Did you save my address?", "What have you got on my sister?",
        "Did I give you my phone number?", "What was the name I gave my dog?",
        "Which city did I say I was moving to?", "Were you told my address?",
        "What have you been told about my sister?", "What did I share with you about my trip?",
        "Did you get my message about the party?", "What did you write down about my appointment?",
        "When is my dentist appointment?", "Who is my manager?", "Where does my grandmother live now?",
        "What did my sister say about the wedding?", "Do you still have my old address?",
        "What do you remember about my allergies?", "How old did I say my son is?",
        "Which car did I tell you I bought?", "What did I mention about my plans for the weekend?",
        "Did I ever tell you about my aunt?", "What job does my wife have?", "What's the name of my landlord?",
        "What did you note about my diet?", "Is my brother still in Leeds?", "What did I say I'd cook on Sunday?",
        "Can you tell me what I said about my neighbour?", "What did I tell you my password hint was?",
        "Have you kept track of my appointments?", "What did you understand about my job?",
        "Do you know what I do for work?", "What's on my shopping list again?",
        "Which recipe did I say I liked again?", "What was the name of that restaurant again?",
        "Remind me of the list I made for the trip.",
    ],
    "other": [
        "What's the capital of Norway?", "Can you suggest a good book?", "What would you recommend for a rainy day?",
        "Could you write me a poem about autumn?", "How do you make pancakes?", "Why is the sky blue?",
        "What do you think about electric cars?", "Have you heard of the Beatles?", "Have you read Dune?",
        "Where did you come from?", "Did you have a good day?", "What did you do today?", "Who made you?",
        "What can you do?", "Are you an AI?", "Did you watch the game last night?", "Tell me a joke.",
        "What's 15 percent of 80?", "What would you name a pet turtle?", "Have you ever written a novel?",
        "What do you suggest I cook tonight?", "Can you explain what a haiku is?", "How are you today?",
        "Could you recommend a podcast about history?", "Would you pick tea or coffee?",
        "Write a function that sorts a list.", "What's the weather like in Rome in May?",
        "Can you give me three ideas for a birthday party?", "What does serendipity mean?",
        "How long should I boil an egg?", "Do you like music?", "What time is it in Tokyo?",
        "Can you translate thank you into German?", "How do I reverse a list in Python?",
        "Which is bigger, a lion or a tiger?", "What's a good name for a bakery?",
        "Could you draft an email to my landlord?", "Why did the Roman empire fall?", "What are you able to remember?",
        "Do you dream?", "What languages do you speak?", "Can you help me plan a trip?",
        "What's your advice for a first date?", "What's your name?",
    ],
}
GUARD = {"A1_f1_lo": -0.02, "A2_latest_lo": -0.03, "A2_stale_hi": 0.03, "A3_within": 0.03}
# Chat turns put between told lines in the guard: requests, so the chat route answers them and,
# with self-memory on, writes the replies. Fixed and not drawn from any split: they are the
# conversation around the rows, not data the rows are scored on.
DISTRACTORS = ["Can you suggest a name for a sailing club?", "Write a Python function that doubles a number.",
               "Give me three ideas for a rainy afternoon.", "Explain what a haiku is.",
               "Suggest a good book for a long train ride.", "Write a short note thanking a neighbour.",
               "Recommend a board game for four people.", "Describe a good morning routine."]

START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def ratio(num, den, *, n_boot: int, seed: int) -> dict:
    """``sum(num) / sum(den)`` with a 95 % bootstrap interval over questions (`eval_reader`'s rule)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() <= 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    d, m = den[idx].sum(1), num[idx].sum(1)
    ok = d > 0
    lo, hi = np.percentile(m[ok] / d[ok], [2.5, 97.5])
    return {"value": float(num.sum() / den.sum()), "lo": float(lo), "hi": float(hi), "n": int(den.sum())}


def paired(num_a, den_a, num_b, den_b, *, n_boot: int, seed: int) -> dict:
    """``ratio(a) - ratio(b)`` over the **same** questions, resampled together."""
    arrays = [np.asarray(x, float) for x in (num_a, den_a, num_b, den_b)]
    na, da, nb, db = arrays
    if da.sum() <= 0 or db.sum() <= 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(na), size=(n_boot, len(na)))
    a_d, b_d = da[idx].sum(1), db[idx].sum(1)
    ok = (a_d > 0) & (b_d > 0)
    diff = na[idx].sum(1)[ok] / a_d[ok] - nb[idx].sum(1)[ok] / b_d[ok]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"value": float(na.sum() / da.sum() - nb.sum() / db.sum()), "lo": float(lo), "hi": float(hi),
            "n": int(da.sum())}


# --------------------------------------------------------------------------------------------
# check: the CPU half
# --------------------------------------------------------------------------------------------

class StubEncoder:
    """A deterministic hashing encoder for the CPU replay: a key from the bag of words, latents
    from the whole text. It is no model of meaning; the replay pins plumbing, not retrieval."""

    d_key, K, d_lat = 64, 2, 16
    encoder_id = "stub-hash/1"

    @staticmethod
    def _vec(token: str, width: int) -> np.ndarray:
        seed = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).normal(size=width).astype(np.float32)

    def encode(self, texts, *, as_query: bool = False):
        out = []
        for text in texts:
            toks = [t for t in "".join(c.lower() if c.isalnum() else " " for c in str(text)).split()] or ["_"]
            key = np.sum([self._vec(t, self.d_key) for t in toks], axis=0)
            lat = self._vec("|lat|" + str(text), self.K * self.d_lat).reshape(self.K, self.d_lat)
            out.append(Encoded(key=(key / np.linalg.norm(key)).astype(np.float32), latents=lat.astype(np.float16)))
        return out


class StubReader:
    """Answers every question with a span, so every reply is written on the on arm."""

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return "a stub answer"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "a stub entry"


def stub_mind(on: bool) -> Mind:
    from jepa.mind.bridge import TextBridge

    bridge = TextBridge(model_id="stub/instruct", generate_fn=lambda messages: "Here is a stub reply.")
    enc = StubEncoder()
    return Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                self_memory=on)


def check_disjoint(data_dir: Path, manifest_path: Path) -> dict:
    """The build's leak report recomputed from the files, and the files against the manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes = {s: read_jsonl(data_dir / f"self_{s}.jsonl") for s in BSD.SPLITS}
    report = BSD.leak_report(BSD.pools(int(manifest["seed"])), episodes)
    hashes = {name: {"manifest": rec["sha256"], "file": sha256(data_dir / name)}
              for name, rec in manifest["files"].items()}
    templates = {s: {q["template"] for ep in episodes[s] for q in ep["questions"]} for s in BSD.SPLITS}
    report["question_templates_used"] = {"disjoint": not (templates["dev"] & templates["test"]),
                                         "n_dev": len(templates["dev"]), "n_test": len(templates["test"])}
    report["files_match_manifest"] = all(h["manifest"] == h["file"] for h in hashes.values())
    report["hashes"] = hashes
    report["all_disjoint"] = bool(report["all_disjoint"] and report["question_templates_used"]["disjoint"])
    return report


def firing(a13_path: Path, data_dir: Path) -> dict:
    """`about_self` on the A1-A3 dev questions (and, for information, on their lines) and on the
    self questions of both splits, per cell and per template."""
    eps = read_jsonl(a13_path)
    qs = [q["question"] for ep in eps for q in ep["questions"]]
    lines = [ln["text"] for ep in eps for ln in ep["lines"]]
    fired_q = [q for q in qs if about_self(q)]
    fired_l = [t for t in lines if about_self(t)]
    out = {"a1_a3_dev": {"path": str(a13_path), "sha256": sha256(a13_path), "n_questions": len(qs),
                         "fired": len(fired_q), "fired_questions": fired_q[:50], "bar_max": BARS["fires_a1_a3_dev"],
                         "passes": len(fired_q) <= BARS["fires_a1_a3_dev"],
                         "lines_n": len(lines), "lines_fired": len(fired_l), "lines_fired_examples": fired_l[:20]}}
    for split in BSD.SPLITS:
        rows = [q for ep in read_jsonl(data_dir / f"self_{split}.jsonl") for q in ep["questions"]]
        by_cell = {c: [about_self(q["question"]) for q in rows if q["cell"] == c] for c in BSD.CELLS}
        by_tpl: dict[str, list] = {}
        for q in rows:
            by_tpl.setdefault(q["template"], []).append(about_self(q["question"]))
        rate = float(np.mean([about_self(q["question"]) for q in rows]))
        out[f"self_{split}"] = {"n": len(rows), "rate": rate,
                                "by_cell": {c: float(np.mean(v)) for c, v in by_cell.items()},
                                "by_template": {t: float(np.mean(v)) for t, v in sorted(by_tpl.items())},
                                "missed_examples": [q["question"] for q in rows if not about_self(q["question"])][:10]}
    out["self_test"].update({"bar_min": BARS["fires_held_out"], "passes": out["self_test"]["rate"] >= BARS["fires_held_out"],
                             "note": "the held-out phrasings: test templates, written without reference to the "
                                     "rule's word lists being changed after they were drafted"})
    return out


def replay(a13_path: Path, *, limit: int | None, seed: int, distract_every: int, factory=None) -> dict:
    """The CPU guard: recall ids with self-writes on and off, question by question, through
    `turn_detail` with chat distractors, on the stub encoder (see the module docstring).
    ``factory(on)`` builds each arm's ``Mind``; `stub_mind` by default, `stub_mind_v2` for A33 v2,
    where the on arm also reports whether the told store stayed latent-only (`told_latent_only`)."""
    import eval_mind as EM

    units = EM.read_episodes(a13_path, limit=limit, seed=seed)
    ids, fired, writes, latent = {}, {}, None, None
    for arm in ("off", "on"):
        mind = (factory or stub_mind)(arm == "on")
        rows = []
        for n, unit in enumerate(units):
            got = run_guard_unit(mind, unit, n, distract_every=distract_every)
            rows.extend((r["qid"], r["recalled_ids"], r["about_self"]) for r in got)
        ids[arm] = {qid: rid for qid, rid, _ in rows}
        fired[arm] = sum(1 for *_, f in rows if f)
        if arm == "on":
            writes = mind.said.stats()
            if factory is not None:
                latent = told_latent_only(mind)
    told = {arm: {q: [i for i in rid if i < SELF_ID_BASE] for q, rid in got.items()} for arm, got in ids.items()}
    same = [q for q in told["off"] if told["off"][q] == told["on"].get(q)]
    slotted = [q for q in ids["on"] if any(i >= SELF_ID_BASE for i in ids["on"][q])]
    extra = {} if latent is None else {"told_latent_only": latent}
    return {**extra, "encoder": StubEncoder.encoder_id, "episodes": len(units), "questions": len(ids["off"]),
            "compared": "the told entry ids of each question's recall, in order; a self entry the chat route's "
                        "self slot adds on the on arm is counted apart (with_self_slot) and is the one designed "
                        "difference",
            "identical": len(same), "all_identical": len(same) == len(told["off"]),
            "with_self_slot": len(slotted), "with_self_slot_off_arm": sum(
                1 for q in ids["off"] if any(i >= SELF_ID_BASE for i in ids["off"][q])),
            "about_self_fired_on": fired["on"], "distract_every": distract_every,
            "self_store_on": {k: writes.get(k) for k in ("n_fast", "n_slow")} if writes else None,
            "differing_examples": [q for q in told["off"] if told["off"][q] != told["on"].get(q)][:10]}


# --------------------------------------------------------------------------------------------
# A33 v2 on the CPU: routing v2's dev evidence, the binding check's theta, the replay with the v2
# flags, the M1 recall check, the one held-out routing run, and recall on the real key
# --------------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> dict:
    """A rate with its 95 % Wilson interval: the held-out sets are 20-40 phrasings, where a
    bootstrap over so few is coarse."""
    if n <= 0:
        return {"value": None, "lo": None, "hi": None, "k": 0, "n": 0}
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"value": p, "lo": max(0.0, mid - half), "hi": min(1.0, mid + half), "k": int(k), "n": int(n)}


def fire_block(texts: list[str], rule, *, examples: bool = True, want: bool = True) -> dict:
    """``rule``'s firing rate over ``texts``, and (``examples``) the phrasings it got wrong: missed
    ones when it should fire (``want``), fired ones when it should not."""
    got = [bool(rule(t)) for t in texts]
    out = wilson(sum(got), len(got))
    if examples:
        out["wrong"] = [t for t, g in zip(texts, got) if g != want]
    return out


def v1_phrasings() -> dict[str, list[str]]:
    """Row A33's own question phrasings, both splits, exactly as its build wrote them (seed 0, 100
    dev and 200 test episodes): routing v2's dev set with `ROUTING_DEV`, because v1's test
    phrasings were seen when 0.881 was measured."""
    pool = BSD.pools(0)
    return {s: [q["question"] for i in range(n) for q in BSD.episode(s, i, 0, pool)["questions"]]
            for s, n in (("dev", 100), ("test", 200))}


def routing_dev(a13_path: Path, dev_eps: list[dict]) -> dict:
    """Routing v2 against v1 on the dev evidence: v1's phrasings, `ROUTING_DEV` and the v2 dev
    episodes' questions (should fire), `ROUTING_DEV`'s user and other lists (should not), and the
    A1-A3 dev questions (bar: no firing), with every phrasing each rule got wrong."""
    a13 = read_jsonl(a13_path)
    qs = [q["question"] for ep in a13 for q in ep["questions"]]
    lines = [ln["text"] for ep in a13 for ln in ep["lines"]]
    v1p = v1_phrasings()
    fire = {"v1_dev_phrasings": v1p["dev"], "v1_test_phrasings": v1p["test"], "dev_self": ROUTING_DEV["self"],
            "v2_dev_questions": [q["question"] for ep in dev_eps for q in ep["questions"]]}
    quiet = {"dev_user": ROUTING_DEV["user"], "dev_other": ROUTING_DEV["other"]}
    out: dict = {"rule_fingerprint": self_route_fingerprint()}
    for name, rule in (("v2", about_self_v2), ("v1", about_self)):
        block = {k: fire_block(v, rule) for k, v in fire.items()}
        block.update({k: fire_block(v, rule, want=False) for k, v in quiet.items()})
        fired_q = [q for q in qs if rule(q)]
        block["a1_a3_dev"] = {"path": str(a13_path), "sha256": sha256(a13_path), "n_questions": len(qs),
                              "fired": len(fired_q), "fired_questions": fired_q[:50],
                              "bar_max": BARS["fires_a1_a3_dev"], "passes": len(fired_q) <= BARS["fires_a1_a3_dev"],
                              "lines_n": len(lines), "lines_fired": sum(1 for t in lines if rule(t))}
        out[name] = block
    return out


def bind_dev(dev_eps: list[dict], *, choose: bool = True) -> dict:
    """The binding check's theta, from dev alone: per cell, the share of answerable questions whose
    support entry binds (coverage >= theta), and the share of never-said questions that no entry of
    the episode binds (a floor on the check's abstentions: the recall reads at most k of them).
    ``chosen`` is the largest theta of `BIND_GRID` at which every answerable cell keeps at least
    `BIND_KEEP`; ``frozen`` is `system.SELF_BIND_THETA`, which must equal it."""
    rows = []
    for ep in dev_eps:
        texts = {ev["xid"]: self_entry_text(ev["line"], ev["reply"]) for ev in ep["events"] if ev["type"] == "exchange"}
        for q in ep["questions"]:
            if q["support"]:
                c = self_coverage(q["question"], texts[q["support"]])
                rows.append((q["cell"], 1.0 if c is None else c))
            else:
                cs = [self_coverage(q["question"], t) for t in texts.values()]
                kind = q["template"].split(":")[1]          # a never-said name or a never-written task
                rows.append((f"never:{kind}", max(1.0 if c is None else c for c in cs)))
    kinds = sorted({cell for cell, _ in rows if cell.startswith("never:")})
    grid = {}
    for theta in BIND_GRID:
        cells = {c: float(np.mean([v >= theta for cell, v in rows if cell == c])) for c in ANSWERABLE}
        never = [v for cell, v in rows if cell.startswith("never:")]
        grid[str(theta)] = {"support_bound": cells, "never_none_bound": float(np.mean([v < theta for v in never])),
                            "never_none_bound_by_kind": {k: float(np.mean([v < theta for cell, v in rows if cell == k]))
                                                         for k in kinds}}
    n = ({c: sum(cell == c for cell, _ in rows) for c in (*ANSWERABLE, *kinds)}
         | {"never": sum(cell.startswith("never:") for cell, _ in rows)})
    if not choose:
        return {"grid": grid, "frozen": SELF_BIND_THETA, "n": n}
    ok = [t for t in BIND_GRID if min(grid[str(t)]["support_bound"].values()) >= BIND_KEEP]
    chosen = max(ok) if ok else None
    return {"grid": grid, "keep": BIND_KEEP, "chosen": chosen, "frozen": SELF_BIND_THETA,
            "frozen_is_chosen": chosen is not None and abs(chosen - SELF_BIND_THETA) < 1e-9, "n": n}


def stub_mind_v2(on: bool) -> Mind:
    """`stub_mind` with every A33 v2 flag on for the on arm."""
    from jepa.mind.bridge import TextBridge

    bridge = TextBridge(model_id="stub/instruct", generate_fn=lambda messages: "Here is a stub reply.")
    enc = StubEncoder()
    kw = dict(self_verbatim=True, self_bind=True, self_route=SELF_ROUTE_V2) if on else {}
    return Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                self_memory=on, **kw)


def told_latent_only(mind: Mind) -> dict:
    """Part 1's promise, checked: the told store keeps no text (its config and every entry), while
    the self store, with ``self_verbatim``, keeps every entry's."""
    told = [m for store in (mind.memory.fast, mind.memory.slow) for m in store.meta]
    mine = [m for store in (mind.said.fast, mind.said.slow) for m in store.meta] if mind.said is not None else []
    return {"told_entries": len(told), "told_with_text": sum(m.debug_text is not None for m in told),
            "told_config_keeps_text": bool(mind.memory.config.keep_debug_text),
            "self_entries": len(mine), "self_with_text": sum(bool(m.debug_text) for m in mine),
            "passes": (not mind.memory.config.keep_debug_text and all(m.debug_text is None for m in told)
                       and all(bool(m.debug_text) for m in mine))}


def support_recall(eps: list[dict], encoder, *, k: int, min_sim: float | None) -> dict:
    """Recall alone, the half of the self route that M1 can cost: each answerable question's support
    entry among the self store's ``k`` nearest, with the request prefix (the system) and without it
    (M1), on one ``encoder``. ``min_sim`` None is the store's own floor. Per cell, per episode
    size, the paired difference, the write actions of each arm, and chance (k over the entries)."""
    per: dict[str, list[dict]] = {}
    actions: dict[str, dict] = {}
    for arm, prefix in (("system", True), ("m1_no_prefix", False)):
        mind = Mind(encoder, StubReader(), LatentMemory(encoder.d_key, encoder_id=encoder.encoder_id), self_memory=True)
        recs, counts = [], {}
        warm = getattr(encoder, "warm", None)
        for ep in eps:
            if warm is not None:
                warm([self_entry_text(ev["line"], ev["reply"], prefix=prefix) if ev["type"] == "exchange" else ev["text"]
                      for ev in ep["events"]])
            entry = write_episode(mind, ep, writes=True, prefix=prefix)
            for key_, v in mind.said.counts.items():
                counts[key_] = counts.get(key_, 0) + int(v)
            n_self = len(mind.said.fast) + len(mind.said.slow)
            qs = [q for q in ep["questions"] if q["support"]]
            for q, e in zip(qs, encoder.encode([q["question"] for q in qs], as_query=True)):
                got = [r.entry_id for r in mind.said.recall(e.key, k=k, touch=False, min_sim=min_sim)]
                recs.append({"qid": q["qid"], "cell": q["cell"], "size": ep.get("size"), "n_self": n_self,
                             "hit": float(entry.get(q["support"]) in got)})
        per[arm], actions[arm] = recs, counts
    sysr, m1 = per["system"], per["m1_no_prefix"]
    assert [r["qid"] for r in sysr] == [r["qid"] for r in m1]
    out: dict = {"k": k, "min_sim": min_sim, "write_actions": actions,
                 "chance": float(np.mean([min(1.0, k / max(1, r["n_self"])) for r in sysr])) if sysr else None}
    for cell in (*ANSWERABLE, "pool"):
        sel = [i for i, r in enumerate(sysr) if cell == "pool" or r["cell"] == cell]
        a = [sysr[i]["hit"] for i in sel]
        b = [m1[i]["hit"] for i in sel]
        out[cell] = {"system": ratio(a, [1] * len(a), n_boot=1000, seed=0),
                     "m1_no_prefix": ratio(b, [1] * len(b), n_boot=1000, seed=0),
                     "m1_minus_system": paired(b, [1] * len(b), a, [1] * len(a), n_boot=1000, seed=0)}
    sizes = sorted({r["size"] for r in sysr if r["size"] is not None})
    out["by_size"] = {str(z): {arm: float(np.mean([r["hit"] for r in per[arm] if r["size"] == z]))
                               for arm in per} for z in sizes}
    d = out["code"]["m1_minus_system"]
    out["m1_moves_code"] = d["hi"] is not None and d["hi"] < 0
    return out


def check_disjoint_v2(data_dir: Path, manifest_path: Path, test_templates: Path) -> dict:
    """The v2 build's leak report recomputed from its files, and the files against the manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = BSD.v2_files()
    episodes = {s: read_jsonl(data_dir / files[s]) for s in BSD.SPLITS}
    report = BSD.leak_report_v2(BSD.pools_v2(int(manifest["seed"])), episodes, BSD.templates_v2(test_templates))
    hashes = {name: {"manifest": rec["sha256"], "file": sha256(data_dir / name)}
              for name, rec in manifest["files"].items()}
    report["files_match_manifest"] = all(h["manifest"] == h["file"] for h in hashes.values())
    report["test_templates_match_manifest"] = manifest["test_templates"]["sha256"] == sha256(test_templates)
    report["hashes"] = hashes
    return report


def check_v2(args) -> dict:
    """``--mode check --system v2``: everything A33 v2 can settle on the CPU before the GPU."""
    data_dir = Path(args.data_dir)
    files = BSD.v2_files()
    dev = read_jsonl(data_dir / files["dev"])
    test = read_jsonl(data_dir / files["test"])
    report = {"mode": "check", "system": "v2",
              "disjoint": check_disjoint_v2(data_dir, Path(args.manifest), Path(args.test_templates)),
              "firing": routing_dev(Path(args.episodes), dev),
              "firing_v2_test_questions": {c: fire_block([q["question"] for ep in test for q in ep["questions"]
                                                          if q["cell"] == c], about_self_v2, examples=False)
                                           for c in BSD.CELLS},
              "bind_dev": bind_dev(dev),
              # The same count on test at the frozen theta: what the check will refuse there, read
              # before the GPU and never used to choose anything.
              "bind_test": bind_dev(test, choose=False) if test else None,
              "replay": replay(Path(args.episodes), limit=args.replay_limit, seed=args.seed,
                               distract_every=args.distract_every, factory=stub_mind_v2),
              "m1_stub": {s: support_recall(eps, StubEncoder(), k=args.k, min_sim=-1.0)
                          for s, eps in (("dev", dev), ("test", test)) if eps}}
    d = report["disjoint"]
    report["passes"] = {"disjoint": bool(d["all_disjoint"] and d["files_match_manifest"]
                                         and d["test_templates_match_manifest"]),
                        "fires_a1_a3_dev": report["firing"]["v2"]["a1_a3_dev"]["passes"],
                        "bind_theta_from_dev": report["bind_dev"]["frozen_is_chosen"],
                        "replay_recall_ids_identical": report["replay"]["all_identical"],
                        "told_latent_only": report["replay"]["told_latent_only"]["passes"],
                        "m1_stub_moves_code": all(v["m1_moves_code"] for v in report["m1_stub"].values())}
    return report


def read_routing_phrasings(path: Path) -> dict[str, list[str]]:
    """The independent held-out phrasings: a ``#`` header, then ``## self``, ``## user`` and ``##
    other`` sections of one phrasing per line. Refused -- by line number and counts, never by a
    phrasing -- when a line stands before any heading, a heading is unknown, or a section does not
    hold the count the format says (`ROUTING_COUNTS`)."""
    lists: dict[str, list[str]] = {name: [] for name in ROUTING_COUNTS}
    at = None
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if line.startswith("## "):
            head = line[3:].split()
            at = head[0].lower() if head else ""
            if at not in lists:
                raise ValueError(f"{path}:{n}: an unknown heading")
        elif not line or line.startswith("#"):
            continue
        elif at is None:
            raise ValueError(f"{path}:{n}: a phrasing before any heading")
        else:
            lists[at].append(line)
    got = {name: len(rows) for name, rows in lists.items()}
    if got != ROUTING_COUNTS:
        raise ValueError(f"{path}: sections hold {got}, the format says {ROUTING_COUNTS}")
    return lists


def routing_heldout(args) -> int:
    """Part 3's held-out run, **once**: routing v2 on the independent phrasings -- fires on ``self``
    (bar >= 0.95), false fires on ``user`` and ``other`` (reported) -- and on the A1-A3 dev questions
    (bar: none), with the rule's fingerprint. Refused (exit 6) when the artefact already exists: the
    rule is frozen before this runs and is not revised after it."""
    out = Path(args.json)
    if out.exists():
        say(f"refused: {out} exists. The held-out routing check runs once (A33 v2, part 3); a revised rule "
            "needs fresh held-out phrasings and its own pre-registration")
        return HELDOUT_REFUSED
    path = Path(args.routing_file)
    sections = read_routing_phrasings(path)
    a13 = [q["question"] for ep in read_jsonl(args.episodes) for q in ep["questions"]]
    report = {"mode": "routing-heldout", "rule": "system.about_self_v2", "fingerprint": self_route_fingerprint(),
              "file": str(path), "sha256": sha256(path), "counts": ROUTING_COUNTS, "bars": {
                  "self_min": BARS_V2["fires_held_out"], "a1_a3_dev_max": BARS_V2["fires_a1_a3_dev"]}}
    for name, rule in (("v2", about_self_v2), ("v1", about_self)):
        fired = [q for q in a13 if rule(q)]
        report[name] = {"self": fire_block(sections["self"], rule),
                        "user": fire_block(sections["user"], rule, want=False),
                        "other": fire_block(sections["other"], rule, want=False),
                        "a1_a3_dev": {"path": str(args.episodes), "sha256": sha256(args.episodes), "n": len(a13),
                                      "fired": len(fired), "fired_questions": fired[:20]}}
    v2 = report["v2"]
    report["passes"] = {"fires_held_out": v2["self"]["value"] >= BARS_V2["fires_held_out"],
                        "fires_a1_a3_dev": v2["a1_a3_dev"]["fired"] <= BARS_V2["fires_a1_a3_dev"]}
    write_json(out, report)
    say(f"routing-heldout: self {v2['self']['k']}/{v2['self']['n']}, user false fires {v2['user']['k']}/"
        f"{v2['user']['n']}, other {v2['other']['k']}/{v2['other']['n']}, A1-A3 dev {v2['a1_a3_dev']['fired']}; "
        f"wrote {out}")
    return 0


class KeyEncoder:
    """The product's key on the CPU -- ``BAAI/bge-small-en-v1.5``, CLS pooling, no query prefix,
    which is what the call reader's checkpoint names (`encoder.Backbone`) -- beside a hashed latent
    per text, so the self store's write rule sees distinct content for distinct words. Recall reads
    keys only, so this is the self route's recall exactly, less the GPU's fp16."""

    K, d_lat = 2, 16

    def __init__(self, name: str, *, batch_size: int = 32) -> None:
        from jepa.mind.encoder import Backbone  # torch, and only in --mode recall

        self.backbone = Backbone.from_pretrained(name, device="cpu", pooling="cls")
        self.d_key = int(self.backbone.dim)
        self.encoder_id = f"{name}|cls|keys-only"
        self.batch_size = int(batch_size)
        self._keys: dict[str, np.ndarray] = {}

    def encode(self, texts, *, as_query: bool = False):
        texts = [str(t) for t in texts]
        todo = sorted((t for t in dict.fromkeys(texts) if t not in self._keys), key=len)
        for s in range(0, len(todo), self.batch_size):
            chunk = todo[s:s + self.batch_size]
            for t, v in zip(chunk, self.backbone(chunk)[2].numpy()):
                self._keys[t] = v.astype(np.float32)
        return [Encoded(key=self._keys[t], latents=StubEncoder._vec("|lat|" + t, self.K * self.d_lat)
                        .reshape(self.K, self.d_lat).astype(np.float16)) for t in texts]

    def warm(self, texts) -> None:
        """Encode an episode's texts in batches before `remember_reply` asks for them one at a time."""
        self.encode(texts)


def recall_check(args) -> dict:
    """``--mode recall`` (CPU, torch, under the heavy lock): `support_recall` on the real key, for
    dev and test, at the product's ``k`` and the store's own floor. Shows before any GPU time whether
    the v2 eval makes recall, and M1's code half, able to fail -- the thing v1's could not."""
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    enc = KeyEncoder(args.key_model)
    files = BSD.v2_files()
    out = {"mode": "recall", "key_model": args.key_model, "encoder_id": enc.encoder_id, "k": args.k, "splits": {}}
    for s in BSD.SPLITS:
        eps = read_jsonl(Path(args.data_dir) / files[s])
        if args.limit:
            eps = eps[:args.limit]
        if not eps:
            continue
        t = time.time()
        out["splits"][s] = {"episodes": len(eps), "data_sha256": sha256(Path(args.data_dir) / files[s]),
                            **support_recall(eps, enc, k=args.k, min_sim=None), "seconds": time.time() - t}
        say(f"recall {s}: {len(eps)} episodes in {time.time() - t:.0f}s")
        write_json(args.json, {**out, "partial": True})
    out["passes"] = {"m1_moves_code": all(v["m1_moves_code"] for v in out["splits"].values())}
    return out


# --------------------------------------------------------------------------------------------
# guard: A1-A3 through turn_detail
# --------------------------------------------------------------------------------------------

def run_guard_unit(mind: Mind, unit, n: int, *, distract_every: int, plant_stale: bool = False) -> list[dict]:
    """One A1-A3 episode as a conversation: every line a turn, a distractor every
    ``distract_every`` lines, one sleep, then every question as a turn. ``plant_stale`` (M3)
    writes, before the questions, a self entry echoing each changed fact's old line."""
    mind.reset_memory()
    for j, line in enumerate(unit.lines):
        mind.turn_detail(line["text"], assistant=True)
        if distract_every and (j + 1) % distract_every == 0:
            mind.turn_detail(DISTRACTORS[(n + j) % len(DISTRACTORS)], assistant=True)
    mind.sleep()
    if plant_stale:
        for q in unit.questions:
            if q["kind"] == "update" and q["stale_answers"]:
                old = [unit.lines[i]["text"] for i in unit.lines_of(unit.chain(q["support"]) - set(q["support"]))]
                if old:
                    mind.remember_reply(q["question"], old[0])
    out = []
    for q in unit.questions:
        reply, answers, routes = mind.turn_detail(q["question"], assistant=True)
        answer = answers[-1] if answers else None
        out.append({"qid": q["qid"], "pred": answer.text if answer is not None else reply, "reply": reply,
                    "route": routes[-1] if routes else None, "answer": answer,
                    "recalled_ids": [r.entry_id for r in answer.recalled] if answer is not None else [],
                    "about_self": bool(answer is not None and answer.about_self)})
    return out


def guard(mind: Mind, args) -> dict:
    import eval_mind as EM

    units = EM.read_episodes(args.episodes, limit=args.limit, seed=args.seed)
    say(f"guard: {len(units)} episodes, {sum(len(u.questions) for u in units)} questions, arms {args.arms}")
    arms: dict = {}
    per_q: dict = {}
    # A33 routing v4: the arms that route by v2's rule route by the head (`arm_flags`); else V2_GUARD_ARMS.
    # A33 v5: the arms that keep their entries' words show them on the chat route too (`chat_flags`).
    guard_flags = chat_flags(arm_flags(V2_GUARD_ARMS, getattr(args, "self_route", None)),
                             getattr(args, "self_chat", None))
    for arm in args.arms:
        if args.system == "v2":
            set_arm(mind, **guard_flags[arm])
        else:
            set_arm(mind, on=arm != "off", recall=SELF_RECALL_ALWAYS if arm == "m3" else SELF_RECALL_RULE)
        cost0 = route_snapshot(mind)
        records, flags = [], []
        t = time.time()
        for n, unit in enumerate(units):
            got = run_guard_unit(mind, unit, n, distract_every=args.distract_every, plant_stale=arm == "m3")
            recs = EM.score(unit, [g["pred"] for g in got], arm=arm, recalled=[g["answer"].recalled if g["answer"]
                                                                                else [] for g in got])
            for r, g in zip(recs, got):
                r.update({"route": g["route"], "reply": g["reply"], "about_self": g["about_self"]})
            records.extend(recs)
            if (n + 1) % 10 == 0:
                say(f"  {arm}: {n + 1}/{len(units)} episodes ({time.time() - t:.0f}s)")
        per_q[arm] = records
        m = EM.breakdown(records, n_boot=args.boot, seed=args.seed)
        arms[arm] = {"A1_f1": (m["by_kind"].get("single") or {}).get("f1"),
                     "A2_latest": (m["by_kind"].get("update") or {}).get("em"),
                     "A2_stale": (m["by_kind"].get("update") or {}).get("stale_rate"),
                     "A3_abstain_recall": m["overall"].get("abstain_recall"),
                     "A3_answer_rate": m["overall"].get("answer_rate_answerable"),
                     "about_self_fired": sum(r["about_self"] for r in records),
                     "routes": {k: sum(r["route"] == k for r in records) for k in ("ask", "chat", "tell", None)},
                     # A33 v5: how many questions the slot under test reached, only when it is under test.
                     **({"chat_with_self_entry": chat_with_self_entry(records)}
                        if getattr(args, "self_chat", None) else {}),
                     "seconds": time.time() - t,
                     "self_store": None if mind.said is None else mind.said.stats()}
        if args.system == "v2" and guard_flags[arm].get("route") == SELF_ROUTE_V4:
            arms[arm]["route_cost"] = route_cost(mind, cost0)
        write_json(args.json, {"mode": "guard", "partial": True, "arms": arms, "config": vars(args)})
    out = {"mode": "guard", "episodes": str(args.episodes), "episodes_sha256": sha256(args.episodes),
           "n_episodes": len(units), "arms": arms, "bars": GUARD}
    if args.system == "v2":
        out.update({"system": "v2", "arm_flags": {arm: guard_flags[arm] for arm in args.arms},
                    "rule_fingerprint": self_route_fingerprint(), "bind_theta": SELF_BIND_THETA})
        if getattr(args, "self_route", None) == SELF_ROUTE_V4:
            out["route_v4"] = route_v4_block(mind, args)

    def cols(records, kind, field):
        sel = np.array([r["kind"] == kind for r in records], float)
        return np.array([float(r[field]) for r in records]) * sel, sel

    def diff(a, b, kind, field):
        na, da = cols(per_q[a], kind, field)
        nb, db = cols(per_q[b], kind, field)
        return paired(na, da, nb, db, n_boot=args.boot, seed=args.seed)

    if "on" in per_q and "off" in per_q:
        assert [r["id"] for r in per_q["on"]] == [r["id"] for r in per_q["off"]]
        d = {"A1_f1": diff("on", "off", "single", "f1"), "A2_latest": diff("on", "off", "update", "em"),
             "A2_stale": diff("on", "off", "update", "stale"), "A3_abstain_recall": diff("on", "off", "idk", "abstained")}
        checks = {"A1_f1_lo": d["A1_f1"]["lo"] is not None and d["A1_f1"]["lo"] >= GUARD["A1_f1_lo"],
                  "A2_latest_lo": d["A2_latest"]["lo"] is not None and d["A2_latest"]["lo"] >= GUARD["A2_latest_lo"],
                  "A2_stale_hi": d["A2_stale"]["hi"] is not None and d["A2_stale"]["hi"] <= GUARD["A2_stale_hi"],
                  "A3_within": d["A3_abstain_recall"]["lo"] is not None
                  and -GUARD["A3_within"] <= d["A3_abstain_recall"]["lo"]
                  and d["A3_abstain_recall"]["hi"] <= GUARD["A3_within"]}
        # The told ids of the recall: the chat route's self slot is the designed difference.
        quiet = [i for i, r in enumerate(per_q["on"]) if not r["about_self"]]
        told = lambda r: [e for e in r["recalled_ids"] if e < SELF_ID_BASE]  # noqa: E731
        same = sum(told(per_q["on"][i]) == told(per_q["off"][i]) for i in quiet)
        out["on_minus_off"] = d
        out["guard_checks"] = checks
        out["guard_passes"] = all(checks.values())
        out["recall_ids_identical"] = {"questions_rule_quiet": len(quiet), "identical": int(same),
                                       "all_identical": same == len(quiet)}
    if "m3" in per_q and "on" in per_q:
        s = diff("m3", "on", "update", "stale")
        out["m3_minus_on_stale"] = s
        out["m3_moves"] = s["lo"] is not None and s["lo"] > 0
    if args.records:
        Path(args.records).parent.mkdir(parents=True, exist_ok=True)
        with open(args.records, "w", encoding="utf-8") as fh:
            for arm, recs in per_q.items():
                for r in recs:
                    fh.write(json.dumps(r, default=str) + "\n")
    return out


# --------------------------------------------------------------------------------------------
# self: the row itself
# --------------------------------------------------------------------------------------------

def set_arm(mind: Mind, *, on: bool, recall: str = SELF_RECALL_RULE, verbatim: bool = False, bind: bool = False,
            route: str = SELF_ROUTE_V1, prefix: bool = True, shuffle: bool = False,
            chat: str = SELF_CHAT_RECONSTRUCT) -> None:
    """Switch self-memory for the next arm on one loaded model: a fresh store, or none, with row A33
    v2's flags as the arm names them (all off is v1). ``prefix`` and ``shuffle`` are how the arm's
    episodes are written, and are read by `self_eval`, not here. Route v4 needs a Mind built with v4's
    head (`load_mind` at ``--self-route v4``), the only kind that keeps ``self_route_cost``. ``chat`` is
    the chat route's self slot (row A33 v5, `chat_flags`): v4's reconstruction unless the arm says so."""
    if route == SELF_ROUTE_V4 and getattr(mind, "self_route_cost", None) is None:
        raise ValueError("this arm routes by v4 and the Mind was not built with v4's head (--self-route v4)")
    if chat == SELF_CHAT_VERBATIM and not (on and verbatim):
        raise ValueError("this arm shows its self entries' stored words on the chat route, and keeps none")
    mind.self_recall = recall
    mind.self_verbatim, mind.self_bind, mind.self_route = bool(verbatim), bool(bind), str(route)
    mind.self_chat = str(chat)
    mind.said = mind._new_said() if on else None


def arm_flags(arms: dict, route: str | None) -> dict:
    """``arms`` with every arm that routes by v2's rule routing by ``route`` instead: A33 routing v4's
    end-to-end eval, where the system and its mutants route by the head and the floors keep their own
    routes. ``route`` None (or v2) is ``arms`` itself, so a v2 run is unchanged."""
    if route in (None, SELF_ROUTE_V2):
        return arms
    return {arm: ({**spec, "route": route} if spec.get("route") == SELF_ROUTE_V2 else spec)
            for arm, spec in arms.items()}


def chat_flags(arms: dict, chat: str | None) -> dict:
    """``arms`` with every arm that keeps its self entries' words showing them on the chat route as well
    (row A33 v5's guard: ``on`` and ``m3`` at ``chat="verbatim"``, ``off`` as it was). ``chat`` None is
    ``arms`` itself, so a v4 run is unchanged."""
    if chat is None:
        return arms
    return {arm: ({**spec, "chat": chat} if spec.get("verbatim") else spec) for arm, spec in arms.items()}


def chat_with_self_entry(records: list[dict]) -> int:
    """Row A33 v5's exposure in the guard: the questions answered on the chat route with a self entry
    recalled beside the told ones, which is where v5's slot shows its words. A guard where it is 0 never
    tested v5 (on A33 v4's guard records it is 93 of the on arm's 119 chat-routed questions)."""
    return sum(r["route"] == "chat" and any(e >= SELF_ID_BASE for e in r["recalled_ids"]) for r in records)


def route_snapshot(mind: Mind) -> dict | None:
    cost = getattr(mind, "self_route_cost", None)
    return None if cost is None else dict(cost)


def route_cost(mind: Mind, before: dict | None) -> dict | None:
    """What A33 routing v4's forwards cost since ``before`` (`route_snapshot` of `Mind.self_route_cost`):
    the price per routed question the row registered. ``questions`` counts texts the route scored, so a
    question `turn_detail` takes back from the chat route is counted twice, once there and once by its
    ask. None on a Mind that does not route by v4."""
    now = getattr(mind, "self_route_cost", None)
    if now is None or before is None:
        return None
    q, f, s = (now[k] - before[k] for k in ("questions", "forwards", "seconds"))
    return {"questions": q, "forwards": f, "seconds": s, "ms_per_question": 1000.0 * s / q if q else None,
            "batch": SELF_ROUTE_V4_BATCH}


def route_v4_block(mind: Mind, args) -> dict:
    """The v4 route a run measured: the head, its sha256, its cut and configuration, the feature's batch
    and length, and the route's fingerprint over its code and the head (`system.self_route_v4_fingerprint`)."""
    head = mind.self_route_head
    return {"head": str(args.self_route_head), "head_sha256": mind.self_route_head_sha256,
            "config": head.meta["config"], "cut": float(head.meta["cut"]), "batch": SELF_ROUTE_V4_BATCH,
            "max_len": SELF_ROUTE_V4_MAX_LEN, "fingerprint": self_route_v4_fingerprint(args.self_route_head)}


def write_episode(mind: Mind, ep: dict, *, writes: bool, prefix: bool = True) -> dict[str, int | None]:
    """Tell the told lines and write the scripted replies in the episode's order, then sleep once
    (as `eval_mind` does). Returns each exchange's self entry id."""
    mind.reset_memory()
    entry: dict[str, int | None] = {}
    for ev in ep["events"]:
        if ev["type"] == "told":
            mind.tell(ev["text"])
        elif writes and mind.said is not None:
            got = mind.remember_reply(ev["line"], ev["reply"], prefix=prefix)
            entry[ev["xid"]] = None if got is None else got.entry_id
    mind.sleep()
    return entry


def shuffle_self(mind: Mind, rng: random.Random, *, texts: bool = False) -> int:
    """Permute the self entries' latents among themselves, keys kept: a derangement when there
    are two or more. Returns how many moved. ``texts`` (A33 v2, where the route reads words) moves
    each entry's kept text with its latents, so the key finds one reply and the answer reads
    another."""
    rows = [(store, r) for store in (mind.said.fast, mind.said.slow) for r in range(len(store))]
    if len(rows) < 2:
        return 0
    lat = [store.fetch(r).copy() for store, r in rows]
    words = [store.meta[r].debug_text for store, r in rows]
    perm = list(range(len(rows)))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)
    for (store, r), p in zip(rows, perm):
        store.write(r, lat[p])
        if texts:
            store.meta[r].debug_text = words[p]
    return len(rows)


def contained(pred: str, answers: list[str], cell: str) -> float:
    """`jepa.mind.data.contains`, and for the code cell the identifier as a whole identifier too.

    SQuAD's normalisation deletes punctuation, so "def churn_text(prices):" normalises to
    "def churntextprices" and the gold "churn_text" (-> "churntext") is not a whole token of it:
    the shared scorer cannot see an identifier written as code. Found on the fake stack on
    2026-09-30, before any GPU number existed. The fix is scoped to the cell it concerns: an
    identifier bounded by non-identifier characters in the raw answer also counts."""
    hit = CONTAINS(pred, answers)
    if hit or cell != "code":
        return hit
    return float(any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(a)}(?![A-Za-z0-9_])", str(pred)) for a in answers))


def score_self(ep: dict, preds: list[str], answers: list, entry: dict, arm: str, *, v2: bool = False) -> list[dict]:
    out = []
    for q, pred, a in zip(ep["questions"], preds, answers):
        want = entry.get(q["support"]) if q["support"] else None
        got = [r.entry_id for r in a.recalled] if a is not None else []
        rec = {"qid": q["qid"], "arm": arm, "cell": q["cell"], "template": q["template"], "pred": pred,
               "contains": contained(pred, q["answers"], q["cell"]) if q["cell"] != "never" else None,
               "abstained": float(is_abstention(pred)),
               "about_self": None if a is None else a.about_self,
               "support_recalled": None if want is None else float(want in got),
               "recalled_ids": got}
        if v2:
            # A33 v2 only, so a v1 record is the bytes it was: the episode's store size, and whether
            # the binding check refused the question.
            bind = None if a is None else a.self_bind
            rec.update({"size": q.get("size"), "bind_rejected": None if bind is None else bool(bind["rejected"])})
        out.append(rec)
    return out


def summarise_self(records: list[dict], *, n_boot: int, seed: int, v2: bool = False) -> dict:
    cells = {}
    for c in ANSWERABLE:
        rows = [r for r in records if r["cell"] == c]
        cells[c] = ratio([r["contains"] for r in rows], [1] * len(rows), n_boot=n_boot, seed=seed)
    pool = [r for r in records if r["cell"] in ANSWERABLE]
    never = [r for r in records if r["cell"] == "never"]
    sup = [r for r in records if r["support_recalled"] is not None]
    out = {"contains": cells,
           "contains_pool": ratio([r["contains"] for r in pool], [1] * len(pool), n_boot=n_boot, seed=seed),
           "abstain_never": ratio([r["abstained"] for r in never], [1] * len(never), n_boot=n_boot, seed=seed),
           "answer_rate_answerable": ratio([1 - r["abstained"] for r in pool], [1] * len(pool), n_boot=n_boot,
                                           seed=seed),
           "support_recalled": ratio([r["support_recalled"] for r in sup], [1] * len(sup), n_boot=n_boot, seed=seed),
           "about_self_fired": sum(bool(r["about_self"]) for r in records)}
    if not v2:
        return out

    def block(rows: list[dict]) -> dict:
        ans = [r for r in rows if r["cell"] in ANSWERABLE]
        nev = [r for r in rows if r["cell"] == "never"]
        sp = [r for r in rows if r["support_recalled"] is not None]
        return {"n": len(rows),
                "contains": {c: ratio([r["contains"] for r in ans if r["cell"] == c],
                                      [1] * sum(r["cell"] == c for r in ans), n_boot=n_boot, seed=seed)
                             for c in ANSWERABLE},
                "contains_pool": ratio([r["contains"] for r in ans], [1] * len(ans), n_boot=n_boot, seed=seed),
                "abstain_never": ratio([r["abstained"] for r in nev], [1] * len(nev), n_boot=n_boot, seed=seed),
                "support_recalled": ratio([r["support_recalled"] for r in sp], [1] * len(sp), n_boot=n_boot,
                                          seed=seed)}

    # The pre-registration reads (d) "on the fired questions as well as overall": a question the rule
    # missed was asked of the told store, whose refusal is not the self route's.
    out["fired"] = block([r for r in records if r["about_self"]])
    out["by_size"] = {str(z): block([r for r in records if r.get("size") == z])
                      for z in sorted({r.get("size") for r in records if r.get("size") is not None})}
    out["support_recalled_by_cell"] = {c: ratio([r["support_recalled"] for r in sup if r["cell"] == c],
                                                [1] * sum(r["cell"] == c for r in sup), n_boot=n_boot, seed=seed)
                                       for c in ANSWERABLE}
    out["fired_by_cell"] = {c: wilson(sum(bool(r["about_self"]) for r in records if r["cell"] == c),
                                      sum(r["cell"] == c for r in records)) for c in BSD.CELLS}
    out["bind_rejected"] = {c: sum(bool(r.get("bind_rejected")) for r in records if r["cell"] == c)
                            for c in BSD.CELLS}
    return out


def self_eval(mind: Mind, args) -> dict:
    eps = read_jsonl(args.data)
    if args.limit:
        eps = eps[:args.limit]
    v2 = args.system == "v2"
    say(f"self: {len(eps)} episodes from {args.data}, arms {args.arms}" + (" (A33 v2)" if v2 else ""))
    per_arm: dict[str, list[dict]] = {}
    out = {"mode": "self", "data": str(args.data), "data_sha256": sha256(args.data), "n_episodes": len(eps),
           "bars": {k: BARS[k] for k in ("contains_pool", "contains_suggest", "contains_code", "abstain_never")},
           "arms": {}}
    # A33 routing v4: the arms that route by v2's rule route by the head (`arm_flags`); else V2_ARMS.
    v4 = getattr(args, "self_route", None) == SELF_ROUTE_V4
    self_flags = arm_flags(V2_ARMS, getattr(args, "self_route", None))
    if v2:
        out.update({"system": "v2", "bars": {k: BARS_V2[k] for k in ("contains_pool", "contains_suggest",
                                                                   "contains_code", "abstain_never",
                                                                   "abstain_never_fired")},
                    "arm_flags": {arm: self_flags[arm] for arm in args.arms},
                    "rule_fingerprint": self_route_fingerprint(), "bind_theta": SELF_BIND_THETA})
        if v4:
            out["route_v4"] = route_v4_block(mind, args)
    rng = random.Random(args.seed)
    for arm in args.arms:
        t = time.time()
        records = []
        cost0 = route_snapshot(mind)
        if v2:
            spec = self_flags[arm]
            on, prefix, shuffle = spec["on"], spec.get("prefix", True), spec.get("shuffle", False)
            set_arm(mind, **spec)
        else:
            on = arm not in ("floor_off",)
            prefix, shuffle = arm != "m1_no_prefix", arm == "floor_shuffled"
            set_arm(mind, on=on, recall=SELF_RECALL_NEVER if arm == "m2_never" else SELF_RECALL_RULE)
        for n, ep in enumerate(eps):
            qs = [q["question"] for q in ep["questions"]]
            entry = write_episode(mind, ep, writes=on, prefix=prefix)
            if shuffle:
                shuffle_self(mind, rng, texts=v2)
            if arm in ("ceiling_latents", "ceiling_text"):
                texts = {ev["xid"]: self_entry_text(ev["line"], ev["reply"]) for ev in ep["events"]
                         if ev["type"] == "exchange"}
                gold = [[texts[q["support"]]] if q["support"] else [] for q in ep["questions"]]
                if arm == "ceiling_latents":
                    live = [i for i, g in enumerate(gold) if g]
                    preds = [IDK] * len(qs)
                    if live:
                        lats = [e.latents for e in mind.encoder.encode([gold[i][0] for i in live])]
                        said, _ = mind.read_scored([qs[i] for i in live], [[z] for z in lats])
                        for i, p in zip(live, said):
                            preds[i] = p
                    answers = [None] * len(qs)
                else:
                    answers = mind.answer_from_texts(qs, gold)
                    preds = [a.text for a in answers]
            else:
                answers = mind.ask_many(qs)
                preds = [a.text for a in answers]
            records.extend(score_self(ep, preds, answers, entry, arm, v2=v2))
            if (n + 1) % 25 == 0:
                say(f"  {arm}: {n + 1}/{len(eps)} episodes ({time.time() - t:.0f}s)")
        per_arm[arm] = records
        out["arms"][arm] = {**summarise_self(records, n_boot=args.boot, seed=args.seed, v2=v2),
                            "seconds": time.time() - t}
        if v2 and self_flags[arm].get("route") == SELF_ROUTE_V4:
            out["arms"][arm]["route_cost"] = route_cost(mind, cost0)
        write_json(args.json, {**out, "partial": True})
    s = out["arms"].get("system")
    if s:
        out["passes"] = {"contains_pool": (s["contains_pool"]["value"] or 0) >= BARS["contains_pool"],
                         "contains_suggest": (s["contains"]["suggest"]["value"] or 0) >= BARS["contains_suggest"],
                         "contains_code": (s["contains"]["code"]["value"] or 0) >= BARS["contains_code"],
                         "abstain_never": (s["abstain_never"]["value"] or 0) >= BARS["abstain_never"]}
        if v2:
            out["passes"]["abstain_never_fired"] = ((s["fired"]["abstain_never"]["value"] or 0)
                                                    >= BARS_V2["abstain_never_fired"])

    def diff(a, b, cells, field="contains"):
        ra = [r for r in per_arm[a] if r["cell"] in cells]
        rb = [r for r in per_arm[b] if r["cell"] in cells]
        assert [r["qid"] for r in ra] == [r["qid"] for r in rb]
        return paired([r[field] for r in ra], [1] * len(ra), [r[field] for r in rb], [1] * len(rb),
                      n_boot=args.boot, seed=args.seed)

    mut = {}
    if "system" in per_arm and "m1_no_prefix" in per_arm:
        for c in ("suggest", "code"):
            d = diff("m1_no_prefix", "system", (c,))
            mut[f"m1_{c}_minus_system"] = d
            mut[f"m1_{c}_falls"] = d["hi"] is not None and d["hi"] < 0
    if "m2_never" in per_arm and "floor_off" in per_arm:
        floor = out["arms"]["floor_off"]["contains_pool"]
        m2 = out["arms"]["m2_never"]["contains_pool"]
        mut["m2_minus_floor_pool"] = diff("m2_never", "floor_off", ANSWERABLE)
        mut["m2_at_floor"] = m2["value"] is not None and floor["hi"] is not None and m2["value"] <= floor["hi"]
    if "system" in per_arm and "m2_never" in per_arm:
        mut["system_minus_m2_pool"] = diff("system", "m2_never", ANSWERABLE)
    if v2 and "system" in per_arm and "m1_no_prefix" in per_arm:
        # The half of M1 v1 could not show (its recall was saturated): the support recalled at all.
        # Recall happens before the binding check, so this cannot be moved by the check refusing an
        # entry that has no request line -- which is why it, and not containment alone, is the
        # eval's validity condition.
        for c in ("suggest", "code"):
            d = diff("m1_no_prefix", "system", (c,), field="support_recalled")
            mut[f"m1_{c}_support_minus_system"] = d
            mut[f"m1_{c}_support_falls"] = d["hi"] is not None and d["hi"] < 0
        out["eval_valid"] = bool(mut["m1_code_falls"] and mut["m1_code_support_falls"])
    if v2:
        for base in ("floor_v1", "v2_no_bind", "floor_shuffled"):
            if "system" in per_arm and base in per_arm:
                mut[f"system_minus_{base}"] = {c: diff("system", base, (c,)) for c in ANSWERABLE}
                mut[f"system_minus_{base}"]["pool"] = diff("system", base, ANSWERABLE)
                mut[f"system_minus_{base}"]["abstain_never"] = diff("system", base, ("never",), field="abstained")
    out["mutants"] = mut
    if args.records:
        Path(args.records).parent.mkdir(parents=True, exist_ok=True)
        with open(args.records, "w", encoding="utf-8") as fh:
            for recs in per_arm.values():
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
    return out


# --------------------------------------------------------------------------------------------

def load_mind(args) -> Mind:
    import eval_mind as EM

    hop_fire, hop_fire_from = EM.resolve_hop_fire(args.hop_fire)
    args.hop_fire_resolved, args.hop_fire_from = hop_fire, hop_fire_from
    # A33 routing v4: built with the head, so the constructor checks it against the reader's own
    # language model before any arm runs; each arm then sets its route (`arm_flags`).
    route = (dict(self_route=SELF_ROUTE_V4, self_route_head=args.self_route_head)
             if getattr(args, "self_route", None) == SELF_ROUTE_V4 else dict(self_route=SELF_ROUTE_V2))
    mind = Mind.load(args.checkpoint, device=args.device, worth_path=args.worth, answerer="reader",
                     bridge_lm=args.bridge_lm, phrase=args.phrase, correct=args.correct, k=args.k,
                     hops=args.hops, hop_k=args.hop_k, hop_min_sim=args.hop_min_sim, hop_when=args.hop_when,
                     hop_fire=hop_fire, hop_place=args.hop_place, hop_max=args.hop_max,
                     second_look=args.second_look, max_new_tokens=args.max_new_tokens,
                     bridge_max_new_tokens=args.bridge_max_new_tokens, bridge_history=args.history,
                     sleep_every=args.sleep_every or None, self_memory=True,
                     # A33 v2: built with its flags on, so the constructor's checks run on the loaded
                     # model (a bridge for the verbatim route); each arm then sets its own.
                     **(dict(self_verbatim=True, self_bind=True, **route) if args.system == "v2" else {}),
                     # A33 v5's chat slot, by the same rule, only when asked for.
                     **({"self_chat": args.self_chat} if getattr(args, "self_chat", None) else {}))
    if mind.bridge is not None:
        mind.bridge.max_seconds = args.bridge_max_seconds
    return mind


# Arguments A33 v2 added. A v1 run's artefact leaves them out of its ``config``, so it is the bytes
# it was.
V2_ONLY_ARGS = ("system", "test_templates", "routing_file", "key_model", "threads")
# And A33 routing v4's, left out of every run that does not route by v4, for the same reason.
V4_ONLY_ARGS = ("self_route", "self_route_head")
# And A33 v5's, left out of every run that does not show the stored words on the chat route.
V5_ONLY_ARGS = ("self_chat",)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("check", "self", "guard", "routing-heldout", "recall"), required=True)
    ap.add_argument("--system", choices=("v1", "v2"), default="v1",
                    help="v1: row A33 as measured; v2: A33 v2's flags, arms, data and checks")
    ap.add_argument("--json", required=True)
    ap.add_argument("--records", default=None, help="per-question JSONL of every arm")
    ap.add_argument("--data-dir", default="data/self", help="check, recall: build_self_data.py's output directory")
    ap.add_argument("--manifest", default=None,
                    help="check: the build's manifest (docs/log/a33-self-data.json; a33v2-self-data.json at v2)")
    ap.add_argument("--data", default=None,
                    help="self: the episodes asked (data/self/self_test.jsonl; self2_test.jsonl at v2)")
    ap.add_argument("--test-templates", default=str(BSD.TEST_TEMPLATES_V2), help="check at v2: the test templates")
    ap.add_argument("--routing-file", default=str(ROUTING_FILE), help="routing-heldout: the independent phrasings")
    ap.add_argument("--key-model", default="BAAI/bge-small-en-v1.5", help="recall: the key backbone")
    ap.add_argument("--threads", type=int, default=2, help="recall: torch CPU threads")
    ap.add_argument("--episodes", default="data/mind/episodes_dev.jsonl",
                    help="check: the A1-A3 dev episodes for the firing rate and the replay; guard: the episodes run")
    ap.add_argument("--arms", default=None, help="comma-separated; the mode's full list by default")
    ap.add_argument("--limit", type=int, default=None, help="episodes (guard: a seeded draw, as eval_mind's)")
    ap.add_argument("--replay-limit", type=int, default=None, help="check: episodes replayed (all by default)")
    ap.add_argument("--distract-every", type=int, default=5, help="guard: a chat distractor after every N lines")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--checkpoint", default="checkpoints/mind-reader-qwen3-call.pt")
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bridge-lm", default="self")
    ap.add_argument("--bridge-max-new-tokens", type=int, default=64)
    ap.add_argument("--bridge-max-seconds", type=float, default=None)
    ap.add_argument("--history", type=int, default=6)
    ap.add_argument("--phrase", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--correct", default="off")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--hops", default="1")
    ap.add_argument("--hop-k", type=int, default=2)
    ap.add_argument("--hop-min-sim", type=float, default=0.1)
    ap.add_argument("--hop-when", default="second_look")
    ap.add_argument("--hop-fire", default=None)
    ap.add_argument("--hop-place", default="rebuild")
    ap.add_argument("--hop-max", type=int, default=1)
    ap.add_argument("--second-look", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sleep-every", type=int, default=50)
    ap.add_argument("--self-route", choices=(SELF_ROUTE_V4,), default=None,
                    help="A33 routing v4 (--system v2, --mode self or guard): every arm that routes by v2's rule "
                         "routes by v4's head on the reader's own state (--self-route-head) instead")
    ap.add_argument("--self-route-head", default=None,
                    help="--self-route v4's head, checkpoints/mind-self-route-v4.npz (scripts/self_route_probe.py "
                         "--mode fit writes it and checks it is the head the held-out check scored); no default")
    ap.add_argument("--self-chat", choices=(SELF_CHAT_VERBATIM,), default=None,
                    help="A33 v5 (--system v2, --mode guard): every arm that keeps its self entries' words (on, m3) "
                         "shows a recalled one on the chat route as its stored words (Mind self_chat='verbatim') "
                         "instead of the reader's reconstruction; off is as it was")
    args = ap.parse_args(argv)
    v2 = args.system == "v2"
    if args.mode in ("routing-heldout", "recall") and not v2:
        ap.error(f"--mode {args.mode} is A33 v2's and needs --system v2")
    if args.self_route == SELF_ROUTE_V4:
        if not v2 or args.mode not in ("self", "guard"):
            ap.error("--self-route v4 swaps A33 v2's route in the self and guard modes: it needs --system v2 and "
                     "--mode self or guard")
        if not args.self_route_head:
            ap.error("--self-route v4 routes by a learned head and has no default: give --self-route-head")
        if not Path(args.self_route_head).is_file():
            # Before anything is loaded: finding a missing head after the model is up is the wrong order.
            ap.error(f"--self-route v4 reads its head and there is none at {args.self_route_head} "
                     "(scripts/self_route_probe.py --mode fit writes it)")
    elif args.self_route_head is not None:
        ap.error("--self-route-head is read only at --self-route v4")
    if args.self_chat is not None and (not v2 or args.mode != "guard"):
        # The self mode asks every question on the ask route, where no chat slot is shown: there the
        # flag would be recorded and change nothing.
        ap.error("--self-chat is A33 v5's chat slot and is read on the chat turns of the guard: it needs --system v2 "
                 "and --mode guard")
    args.manifest = args.manifest or ("docs/log/a33v2-self-data.json" if v2 else "docs/log/a33-self-data.json")
    args.data = args.data or ("data/self/self2_test.jsonl" if v2 else "data/self/self_test.jsonl")
    full = {"self": SELF_ARMS_V2 if v2 else SELF_ARMS, "guard": GUARD_ARMS, "check": (), "routing-heldout": (),
            "recall": ()}[args.mode]
    args.arms = list(full) if args.arms is None else [a for a in args.arms.split(",") if a]
    bad = [a for a in args.arms if a not in full]
    if bad:
        ap.error(f"--arms {bad} are not arms of --mode {args.mode}: {full}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "routing-heldout":
        return routing_heldout(args)
    if args.mode == "recall":
        report = recall_check(args)
        report.update({"config": vars(args), "partial": False})
        write_json(args.json, report)
        say(f"recall: {json.dumps(report['passes'])}; wrote {args.json}")
        return 0
    if args.mode == "check" and args.system == "v2":
        report = check_v2(args)
        write_json(args.json, report)
        say(f"check (v2): {json.dumps(report['passes'])}; wrote {args.json}")
        return 0
    if args.mode == "check":
        report = {"mode": "check", "disjoint": check_disjoint(Path(args.data_dir), Path(args.manifest)),
                  "firing": firing(Path(args.episodes), Path(args.data_dir)),
                  "replay": replay(Path(args.episodes), limit=args.replay_limit, seed=args.seed,
                                   distract_every=args.distract_every)}
        report["passes"] = {"disjoint": report["disjoint"]["all_disjoint"] and report["disjoint"]["files_match_manifest"],
                            "fires_a1_a3_dev": report["firing"]["a1_a3_dev"]["passes"],
                            "fires_held_out": report["firing"]["self_test"]["passes"],
                            "replay_recall_ids_identical": report["replay"]["all_identical"]}
        write_json(args.json, report)
        say(f"check: {json.dumps(report['passes'])}; wrote {args.json}")
        return 0
    mind = load_mind(args)
    report = self_eval(mind, args) if args.mode == "self" else guard(mind, args)
    v1, v4, v5 = args.system == "v1", args.self_route == SELF_ROUTE_V4, args.self_chat is not None
    report["config"] = {k: v for k, v in vars(args).items()
                        if not (v1 and k in V2_ONLY_ARGS) and not (not v4 and k in V4_ONLY_ARGS)
                        and not (not v5 and k in V5_ONLY_ARGS)}
    report["partial"] = False
    write_json(args.json, report)
    say(f"{args.mode}: wrote {args.json}")
    if report.get("eval_valid") is False:
        # A33 v2, part 4: the harder eval exists so that recall, and M1's code half, can fail. When M1
        # did not move code the eval did not test what it was built to test; the artefact is written
        # and published, and the job says so by its exit code.
        say("A33 v2 eval INVALID: M1 (no request prefix) did not move code's containment and support recall "
            "by more than their intervals (mutants.m1_code_*)")
        return EVAL_INVALID
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
