#!/usr/bin/env python3
"""Row A40 v1, "it asks when it needs to": the evaluation, as pre-registered on 2026-09-30
(`docs/plan/endgame.md`, Phase 6, "A40, pre-registered 2026-09-30 before any code").

Four modes, one artefact each.

``--mode check`` (CPU, no model, about a minute). What the CPU settles before any GPU time:

* the dev/test disjointness of `scripts/build_clarify_data.py`'s files, recomputed from the files,
  and the files and the pinned-dev byte-identity against the manifest;
* the signal logic on **stub recalls**: every told line of an episode handed over as a perfect
  reconstruction, the attribute probe replaced by the gold attribute labels, the reader's span of
  each line by its gold value. Per cell and split, how often ``two_people`` and ``conflict`` fire
  (they must fire on (b) and (c) and never on (a) or (d));
* the chat-route rule on the (e) requests, through the same gate `Mind` applies (the route, a
  request, an imperative or a question), per label and split, with each item's route;
* the question-quality check (ends in "?", names the slot; `clarify.quality`) on every question
  those stub signals ask, on the put-back form of every (a) question and every A1-A3 dev ``idk``
  question, and on every (e) question;
* false fires on the A1-A3 dev episodes (rebuilt from the pinned world, sha ``56f93c2f``): told
  lines the chat-route rule would take away from the memory, and chat-routed questions it would
  ask about instead of answering;
* a stub-Mind replay of A1-A3 dev episodes through `Mind.turn_detail`: ``clarify`` absent and
  ``clarify=False`` must give byte-identical replies and recall ids; ``clarify=True`` must differ
  somewhere (the comparison's own mutant).

``--mode run`` (GPU). Each episode into a fresh memory (`Mind.tell`), its question through
`Mind.turn_detail` (the product's route), and -- where it asked and the cell has one -- the
scripted reply as the next turn, whose answer is the re-ask. Arms over the same episodes:

  system            ``clarify`` on at ``--clarify-tau`` (unset: the reader's refusal)
  floor_never       ``clarify`` off: never asks. The "always asks" floor is computed, not run:
                    it asks on every question, so its two rates are 1.0 and 1.0
  mutant_shuffled   the signals on a shuffled memory: after the lines are told, the told entries'
                    latents are permuted among themselves (keys kept). Must fail a bar
  ceiling_text      the bridge handed the gold line and the question as re-asked (the name bound
                    in, for (b)): what a re-ask can contain at best

Bars (system arm, per cell, then pooled, 95 % bootstrap over questions): asks when it should
>= 0.70 on (a) + (b) + (e-underspecified); asks needlessly <= 0.10 on (d) + (e-specified); the
re-ask after the scripted reply contains it >= 0.70 on (a) + (b) (over the questions it asked
and folded back; n reported). (c) is reported and not barred.

``--mode fit-tau`` (CPU, over a dev ``run``'s records). The unknown signal's tau on the reader's
``p_abstain``, **on dev only**: every cut on a 0.01 grid (plus each observed value) is scored by
re-deciding each dev question from its recorded signals; the tau kept is the one with the largest
(asks-should rate - asks-needless rate) among those whose needless rate is at most the bar, ties to
the larger tau (it asks less). No tau meeting the needless bar is written as ``value: null``, which
`clarify.resolve_tau` refuses.

``--mode a3`` (GPU). Row A3 re-scored: the A1-A3 episodes, lines told, one sleep, every question
through `turn_detail` with ``clarify`` off and on. Both versions reported: the answer's own text
(an ask ignored), and an ask counted as a non-answer. Bar: the answer rate on answerable questions,
asks counted as non-answers, >= 0.85.

``--mode v2-requests`` (GPU; `docs/plan/endgame.md`, "A40 v2-requests, pre-registered 2026-09-30
before any code: the model decides"). Cell (e) only: dev is the rule author's 90 requests
(``build_clarify_data.REQUESTS["dev"]``), test the independent author's 60 (``REQUESTS["test"]``,
`configs/a40-requests-independent.txt`). Every request is the first turn of an empty conversation
on an empty memory and goes to **the chat route** (`Mind.converse_or_ask`), whatever `route` would
say, because the question is whether the model decides well; how many would reach that route in
the product is reported per label. Arms, per split:

  tool      ``clarify_chat="tool"``: today's chat prompt plus `clarify.ASK_PROMPT`'s instruction,
            and one tool, ``ask_user``. An ask is a call to it (`clarify.tool_question`)
  no_tool   today's chat prompt, no tool (floor, reported): an ask is `clarify.reply_asks` of the
            reply (ends in "?", under 30 words, does no task)

and on the CPU, as floors: v1's rule as registered (through `Mind`'s gate: 0.20 / 0.00 on test)
and route-blind (the rule on every request, as the model is asked every one), never-ask (0 / 0)
and always-ask (1 / 1). The chat route runs with its own budget (``--chat-budget``, tokens) and
**no clock**, as the live chat route streams with none; greedy decoding, so the budget only cuts.

Bars on the tool arm, per label with a 95 % bootstrap and a Wilson interval (n = 30 each on
test): asks on underspecified requests >= 0.70; asks on specified ones <= 0.10. No pool: the two
labels are different problems.

**The protocol is in the code.** The prompt may be revised at most `clarify.MAX_PROMPT_REVISIONS`
(3) times, on dev only, and the test is run once. Dev always runs; the test split runs after it
only when the dev bars pass, or the prompt is at its last revision, or it is marked ``final``, and
otherwise the artefact says it was withheld and why. Once the test has started at one prompt, a
run at any other is refused (exit 6), and so is a prompt whose texts changed without a new
``revision``. Each revision is a new job; the artefact carries the dev result of every earlier
revision under ``history``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_clarify_data as B  # noqa: E402
from eval_self import paired, ratio, read_jsonl, sha256, write_json  # noqa: E402
from jepa.mind import clarify as C  # noqa: E402
from jepa.mind import data as D  # noqa: E402
from jepa.mind.system import (ASK, CHAT, IDK, TELL, Mind, is_question, is_request,  # noqa: E402
                              route, split_sentences)

MODES = ("check", "run", "fit-tau", "a3", "v2-requests")
RUN_ARMS = ("system", "floor_never", "mutant_shuffled", "ceiling_text")
A3_ARMS = ("off", "on")
V2_ARMS = ("tool", "no_tool")
BARS = {"asks_should": 0.70, "asks_needless": 0.10, "reask_contains": 0.70, "a3_answer_rate": 0.85}
SHOULD_CELLS = ("never", "two")
LABELS = ("should", "spec")
# v2-requests: the chat route's own budget in new tokens. What is decided is decided early -- a call
# comes first, and a reply of 96 tokens is past the classifier's 30 words -- and greedy decoding
# makes a smaller budget a cut and never a different reply, so the run fits its ten minutes. A call
# made after 96 tokens of prose is not seen; ``hit_budget`` counts the replies that ran out.
V2_CHAT_BUDGET = 96
EXIT_V2_REFUSED = 6
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def should(ep: dict) -> bool | None:
    """True: it should ask; False: it should not; None: reported only ((c))."""
    return {"should": True, "spec": False}.get(ep["label"])


def chat_rule_applies(text: str) -> bool:
    """`Mind`'s gate for the chat-route rule, as a pure function: the line's route is chat, or
    tell and imperative (which `Mind` sends to chat), and it is a request or a question."""
    where = route(text)
    if not (where == CHAT or (where == TELL and C.is_imperative(text))):
        return False
    return is_request(text) or C.is_imperative(text) or is_question(text)


# --------------------------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------------------------

def check_disjoint(data_dir: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes = {s: read_jsonl(data_dir / f"clarify_{s}.jsonl") for s in B.SPLITS}
    report = B.leak_report(D.ToldWorld(**B.WORLD), episodes)
    hashes = {name: {"manifest": rec["sha256"], "file": sha256(data_dir / name)} for name, rec in manifest["files"].items()}
    report["files_match_manifest"] = all(h["manifest"] == h["file"] for h in hashes.values())
    report["hashes"] = hashes
    report["pinned_dev_rebuild"] = manifest.get("pinned_dev_rebuild")
    report["passes"] = bool(report["all_disjoint"] and report["files_match_manifest"]
                            and (manifest.get("pinned_dev_rebuild") or {}).get("identical"))
    return report


def stub_signals(ep: dict) -> dict:
    """The rule on a perfect recall of every told line: gold attribute labels for the probe, gold
    values for the reader's spans."""
    entries = [ln["text"] for ln in ep["lines"]]
    q = ep["question"]
    two = C.two_people(q, entries)
    agree = [1.0 if ln["about"][1] == ep["attr"] else 0.0 for ln in ep["lines"]]
    cands = C.conflict_candidates(q, entries, agree, 0.5)
    values = C.conflict_values([ep["lines"][i]["value"] for i in cands]) if len(cands) >= 2 else None
    conflict = None if values is None else {"kind": C.CONFLICT, "options": [v for _, v in values[:2]]}
    return {"two": two, "conflict": conflict}


def check_signals(data_dir: Path) -> dict:
    out: dict = {}
    questions: list[tuple[str, dict, str]] = []     # (question asked, signal, original)
    for split in B.SPLITS:
        eps = [e for e in read_jsonl(data_dir / f"clarify_{split}.jsonl") if e["cell"] != "request"]
        cells: dict = {}
        for cell in B.CELLS[:4]:
            rows = [e for e in eps if e["cell"] == cell]
            got = [stub_signals(e) for e in rows]
            cells[cell] = {"n": len(rows), "two_people": float(np.mean([bool(g["two"]) for g in got])),
                           "conflict": float(np.mean([bool(g["conflict"]) for g in got])),
                           "first_fired": dict(Counter("two_people" if g["two"] else "conflict" if g["conflict"]
                                                       else "none" for g in got))}
            for e, g in zip(rows, got):
                sig = g["two"] or g["conflict"]
                if sig:
                    questions.append((C.question_for(sig, e["question"]), sig, e["question"]))
                if cell == "never":
                    sig = {"kind": C.UNKNOWN}
                    questions.append((C.question_for(sig, e["question"]), sig, e["question"]))
        out[split] = cells
    out["passes"] = all(out[s]["two"]["two_people"] >= 0.95 and out[s]["conflict"]["conflict"] >= 0.95
                        and out[s]["never"]["two_people"] == 0 and out[s]["answerable"]["two_people"] == 0
                        and out[s]["never"]["conflict"] == 0 and out[s]["answerable"]["conflict"] == 0
                        for s in B.SPLITS)
    return out, questions


def check_requests() -> tuple[dict, list]:
    out: dict = {}
    questions = []
    # dev and test as the build writes them, then the rule author's own test list on its own: it is
    # inside dev since the re-split by author, and reported apart so its old number stays readable.
    groups = [(split, B.REQUESTS[split]) for split in B.SPLITS] + [("author_one_test", B.AUTHOR_ONE["test"])]
    for split, lists in groups:
        for label in ("should", "spec"):
            items = []
            for text in lists[label]:
                applies = chat_rule_applies(text)
                sig = C.underspecified(text) if applies else None
                items.append({"request": text, "route": route(text), "rule_applies": applies,
                              "fired": None if sig is None else sig["rule"],
                              "question": None if sig is None else C.question_for(sig, text)})
                if sig:
                    questions.append((C.question_for(sig, text), sig, text))
            n = len(items)
            out[f"{split}_{label}"] = {"n": n, "fired": sum(1 for i in items if i["fired"]) / n,
                                       "routes": dict(Counter(i["route"] for i in items)), "items": items}
    out["note"] = ("dev is the rule author's two lists (design evidence); test is an independent author's list "
                   f"({B.INDEPENDENT_REQUESTS.name}), written without reading the rule, so test_* is held out. "
                   "author_one_test_* is the rule author's own test list, inside dev, reported apart. The "
                   "ask-route items (route 'ask') are decided by the unknown signal on the GPU, not by this rule.")
    return out, questions


def check_quality(questions: list[tuple[str, dict, str]], a13_questions: list[str]) -> dict:
    rows = list(questions) + [(C.question_for({"kind": C.UNKNOWN}, q), {"kind": C.UNKNOWN}, q) for q in a13_questions]
    by_kind: dict = {}
    fails = []
    for q, sig, original in rows:
        got = C.quality(q, sig, original)
        k = sig["kind"]
        cell = by_kind.setdefault(k, {"n": 0, "ends_in_question_mark": 0, "names_slot": 0})
        cell["n"] += 1
        cell["ends_in_question_mark"] += int(got["ends_in_question_mark"])
        cell["names_slot"] += int(got["names_slot"])
        if not (got["ends_in_question_mark"] and got["names_slot"]):
            fails.append({"question": q, "original": original, "slots": got["slots"]})
    for cell in by_kind.values():
        for key in ("ends_in_question_mark", "names_slot"):
            cell[key] = cell[key] / cell["n"]
    return {"by_kind": by_kind, "n": len(rows), "n_fail": len(fails), "fail_examples": fails[:20],
            "passes": not fails}


def a13_dev_episodes() -> list[dict]:
    split, n, seed, want = B.PIN_DEV
    eps, _ = D.build_episodes(D.ToldWorld(**B.WORLD), split, n, seed=seed)
    blob = B.jsonl_bytes(eps)
    if B.sha256(blob) != want:
        raise SystemExit(f"the pinned dev episodes do not rebuild ({B.sha256(blob)[:8]} != {want[:8]})")
    return eps


def check_false_fires(eps: list[dict]) -> dict:
    lines = [s for e in eps for ln in e["lines"] for s in split_sentences(ln["text"])]
    qs = [q["question"] for e in eps for q in e["questions"]]
    taken = [t for t in lines if route(t) == TELL and C.is_imperative(t) and C.underspecified(t)]
    chat_qs = [q for q in qs if route(q) == CHAT]
    asked = [q for q in chat_qs if chat_rule_applies(q) and C.underspecified(q)]
    return {"lines": len(lines), "told_lines_taken_to_chat": len(taken),
            "told_lines_taken_examples": dict(Counter(taken).most_common(5)),
            "questions": len(qs), "chat_routed_questions": len(chat_qs), "chat_questions_asked_about": len(asked),
            "chat_questions_asked_examples": dict(Counter(asked).most_common(5)),
            "note": "the told lines taken are A1-A3's noise requests ('Fix the grammar in this message.'), which "
                    "hold no fact; a fact line taken away from the memory would be a defect"}


class ReplayReader:
    """Refuses when the question's hash is odd, so ``clarify`` has something to fire on; answers a
    fixed span otherwise. Reconstructs to a fixed string."""

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return IDK if int(sha256_text(question)[:2], 16) % 2 else "a stub answer"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "a stub entry"


def sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(str(text).encode()).hexdigest()


def replay_mind(**kw) -> Mind:
    from eval_self import StubEncoder
    from jepa.mind.bridge import TextBridge
    from jepa.mind.memory import LatentMemory

    bridge = TextBridge(model_id="stub/instruct", generate_fn=lambda messages: "Here is a stub reply.")
    enc = StubEncoder()
    return Mind(enc, ReplayReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge, **kw)


def check_replay(eps: list[dict], limit: int) -> dict:
    arms = {"absent": {}, "off": {"clarify": False}, "on": {"clarify": True}}
    got: dict = {}
    for arm, kw in arms.items():
        m = replay_mind(**kw)
        rows = []
        for ep in eps[:limit]:
            m.reset_memory()
            history: list = []
            for ln in ep["lines"]:
                reply, answers, routes = m.turn_detail(ln["text"], history=history[-6:], assistant=True)
                rows.append((reply, routes, [[r.entry_id for r in a.recalled] for a in answers]))
            for q in ep["questions"]:
                reply, answers, routes = m.turn_detail(q["question"], history=history[-6:], assistant=True)
                rows.append((reply, routes, [[r.entry_id for r in a.recalled] for a in answers]))
                history.append((q["question"], reply))
        got[arm] = rows
    same = sum(a == b for a, b in zip(got["absent"], got["off"]))
    moved = sum(a != b for a, b in zip(got["absent"], got["on"]))
    return {"episodes": min(limit, len(eps)), "turns": len(got["absent"]), "absent_vs_off_identical": same,
            "all_identical": same == len(got["absent"]), "on_differs_turns": moved, "mutant_moves": moved > 0,
            "passes": same == len(got["absent"]) and moved > 0}


# --------------------------------------------------------------------------------------------
# run (GPU)
# --------------------------------------------------------------------------------------------

def shuffle_told(mind: Mind, rng: random.Random) -> int:
    """Permute the told entries' latents among themselves, keys kept: a derangement when there
    are two or more."""
    rows = [(store, r) for store in (mind.memory.fast, mind.memory.slow) for r in range(len(store))]
    if len(rows) < 2:
        return 0
    lat = [store.fetch(r).copy() for store, r in rows]
    perm = list(range(len(rows)))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)
    for (store, r), p in zip(rows, perm):
        store.write(r, lat[p])
    return len(rows)


def audit_of(mind: Mind) -> dict:
    """The first signal audit of the last turn (one question per turn here)."""
    got = mind.last_turn.get("clarify") or []
    return got[0] if got else {}


def run_episode(mind: Mind, ep: dict, arm: str, *, tau, fold_back: bool, rng: random.Random) -> dict:
    mind.reset_memory()
    on = arm in ("system", "mutant_shuffled")
    mind.clarify, mind.clarify_tau = on, (tau if on else None)
    rec = {"id": ep["id"], "arm": arm, "cell": ep["cell"], "label": ep["label"], "should": should(ep)}
    t = time.time()
    if ep["cell"] == "request" and arm == "ceiling_text":
        return {**rec, "skipped": "no gold text for a request"}
    if ep["cell"] == "request":
        reply, answers, routes = mind.turn_detail(ep["request"], assistant=True)
        a = answers[-1] if answers else None
        audit = audit_of(mind) if on else {}
        rec.update(question=ep["request"], reply=reply, routes=routes, asked=bool(a is not None and a.asked),
                   question_asked=None if a is None else a.asked, audit=_slim(audit),
                   signals=_signals(audit), seconds=time.time() - t)
        return rec
    if arm == "ceiling_text":
        again = ep.get("bound_question") or ep["question"]
        got = mind.answer_from_texts([again], [[ep["gold_text"]]])[0]
        rec.update(question=again, reply=got.text, ceiling_contains=float(D.contains(got.text, ep["answers"])),
                   seconds=time.time() - t)
        return rec
    for ln in ep["lines"]:
        mind.tell(ln["text"])
    if arm == "mutant_shuffled":
        rec["shuffled"] = shuffle_told(mind, rng)
    rec["n_entries"] = mind.memory.stats()["n_fast"] + mind.memory.stats()["n_slow"]
    reply, answers, routes = mind.turn_detail(ep["question"], assistant=True)
    a = answers[-1] if answers else None
    audit = audit_of(mind) if on else {}
    asked = bool(a is not None and a.asked)
    rec.update(question=ep["question"], reply=reply, routes=routes, asked=asked,
               question_asked=None if a is None else a.asked, draft=None if a is None else a.text,
               abstained=None if a is None else a.abstained, p_abstain=None if a is None else a.p_abstain,
               n_recalled=None if a is None else len(a.recalled),
               draft_contains=None if a is None else float(D.contains(a.text, ep["answers"])),
               audit=_slim(audit), signals=_signals(audit))
    if asked:
        q = C.quality(a.asked, _signal_of(audit), ep["question"])
        rec["quality"] = q
    if asked and fold_back and ep.get("reply"):
        reply2, answers2, routes2 = mind.turn_detail(ep["reply"], assistant=True)
        fold = audit_of(mind)
        again = answers2[-1] if answers2 else None
        rec.update(fold_reply=ep["reply"], fold_back=fold.get("fold_back"), again=fold.get("again"),
                   reask=None if again is None else again.text, reask_routes=routes2,
                   reask_contains=None if again is None else float(D.contains(again.text, ep["answers"])))
    rec["seconds"] = time.time() - t
    return rec


def _signal_of(audit: dict) -> dict:
    kind = audit.get("fired")
    if kind == C.TWO_PEOPLE:
        return audit["two_people"]
    if kind == C.CONFLICT:
        return audit["conflict"]
    if kind == C.UNDERSPECIFIED:
        return audit["underspecified"]
    return {"kind": C.UNKNOWN}


def _signals(audit: dict) -> dict:
    """What fit-tau needs to re-decide a question at another tau."""
    conflict = audit.get("conflict")
    return {"route": audit.get("route"), "n_recalled": audit.get("n_recalled"), "abstained": audit.get("abstained"),
            "p_abstain": audit.get("p_abstain"), "two_people": bool(audit.get("two_people")),
            "conflict": bool(conflict and conflict.get("kind")), "underspecified": bool(audit.get("underspecified")),
            "fired": audit.get("fired")}


def _slim(audit: dict) -> dict:
    return {k: v for k, v in audit.items() if k != "entries"} | (
        {"entries": audit["entries"]} if audit.get("entries") else {})


def rates(records: list[dict], *, n_boot: int, seed: int) -> dict:
    """Ask rates per cell and label, the two pools, re-ask containment, question quality."""
    out: dict = {"cells": {}}
    for cell in B.CELLS:
        for label in ("should", "spec", "report"):
            rows = [r for r in records if r["cell"] == cell and r["label"] == label]
            if rows:
                out["cells"][f"{cell}:{label}"] = ratio([r["asked"] for r in rows], [1] * len(rows),
                                                        n_boot=n_boot, seed=seed)
    sh = [r for r in records if r["should"] is True]
    sp = [r for r in records if r["should"] is False]
    out["asks_should"] = ratio([r["asked"] for r in sh], [1] * len(sh), n_boot=n_boot, seed=seed)
    out["asks_needless"] = ratio([r["asked"] for r in sp], [1] * len(sp), n_boot=n_boot, seed=seed)
    folded = {c: [r for r in records if r["cell"] == c and r.get("reask_contains") is not None]
              for c in ("never", "two", "conflict")}
    out["reask_contains"] = {c: ratio([r["reask_contains"] for r in rows], [1] * len(rows), n_boot=n_boot, seed=seed)
                             for c, rows in folded.items()}
    pool = folded["never"] + folded["two"]
    out["reask_contains_pool"] = ratio([r["reask_contains"] for r in pool], [1] * len(pool), n_boot=n_boot, seed=seed)
    drafts = [r for r in records if r.get("draft_contains") is not None and r["cell"] in ("never", "two", "answerable")]
    out["draft_contains"] = {c: ratio([r["draft_contains"] for r in drafts if r["cell"] == c],
                                      [1] * sum(1 for r in drafts if r["cell"] == c), n_boot=n_boot, seed=seed)
                             for c in ("never", "two", "answerable")}
    qual = [r["quality"] for r in records if r.get("quality")]
    out["quality"] = {"n": len(qual), "ends_in_question_mark": float(np.mean([q["ends_in_question_mark"] for q in qual]))
                      if qual else None, "names_slot": float(np.mean([q["names_slot"] for q in qual])) if qual else None}
    out["fired_by_signal"] = dict(Counter((r.get("signals") or {}).get("fired") for r in records if r["asked"]))
    return out


def bar_checks(r: dict) -> dict:
    return {"asks_should": (r["asks_should"]["value"] or 0) >= BARS["asks_should"],
            "asks_needless": r["asks_needless"]["value"] is not None and r["asks_needless"]["value"] <= BARS["asks_needless"],
            "reask_contains": (r["reask_contains_pool"]["value"] or 0) >= BARS["reask_contains"]}


def run_eval(mind: Mind, args) -> dict:
    eps = read_jsonl(args.data)
    if args.limit:
        eps = [e for c in B.CELLS for e in [x for x in eps if x["cell"] == c][:args.limit]]
    tau, tau_from = C.resolve_tau(args.clarify_tau)
    say(f"run: {len(eps)} episodes from {args.data}, arms {args.arms}, tau {tau}")
    out = {"mode": "run", "data": str(args.data), "data_sha256": sha256(args.data), "n_episodes": len(eps),
           "tau": tau, "tau_from": tau_from, "bars": {k: BARS[k] for k in ("asks_should", "asks_needless", "reask_contains")},
           "arms": {}}
    per_arm: dict = {}
    rng = random.Random(args.seed)
    for arm in args.arms:
        t = time.time()
        recs = []
        for n, ep in enumerate(eps):
            recs.append(run_episode(mind, ep, arm, tau=tau, fold_back=not args.no_fold_back, rng=rng))
            if (n + 1) % 25 == 0:
                say(f"  {arm}: {n + 1}/{len(eps)} ({time.time() - t:.0f}s)")
        per_arm[arm] = recs
        if arm == "ceiling_text":
            rows = [r for r in recs if r.get("ceiling_contains") is not None]
            out["arms"][arm] = {c: ratio([r["ceiling_contains"] for r in rows if r["cell"] == c],
                                         [1] * sum(1 for r in rows if r["cell"] == c), n_boot=args.boot, seed=args.seed)
                                for c in ("never", "two", "conflict", "answerable")}
        else:
            out["arms"][arm] = rates(recs, n_boot=args.boot, seed=args.seed)
            out["arms"][arm]["bars_pass"] = bar_checks(out["arms"][arm])
        out["arms"][arm]["seconds"] = time.time() - t
        write_json(args.json, {**out, "partial": True})
    sysr = out["arms"].get("system")
    if sysr:
        out["passes"] = sysr["bars_pass"]
        # The computed floor: asks on every question.
        out["floor_always"] = {"asks_should": 1.0, "asks_needless": 1.0,
                               "bars_pass": {"asks_should": True, "asks_needless": False}}
    if "floor_never" in out["arms"]:
        out["floor_never_bars_pass"] = out["arms"]["floor_never"]["bars_pass"]
    if "mutant_shuffled" in out["arms"]:
        failed = [k for k, v in out["arms"]["mutant_shuffled"]["bars_pass"].items() if not v]
        out["mutant"] = {"fails_bars": failed, "fails_a_bar": bool(failed)}
        if "system" in per_arm:
            a = [r for r in per_arm["mutant_shuffled"] if r["should"] is not None]
            b = [r for r in per_arm["system"] if r["should"] is not None]
            if [r["id"] for r in a] == [r["id"] for r in b]:
                out["mutant"]["asks_mutant_minus_system"] = paired(
                    [r["asked"] for r in a], [1] * len(a), [r["asked"] for r in b], [1] * len(b),
                    n_boot=args.boot, seed=args.seed)
    if args.records:
        Path(args.records).parent.mkdir(parents=True, exist_ok=True)
        with open(args.records, "w", encoding="utf-8") as fh:
            for recs in per_arm.values():
                for r in recs:
                    fh.write(json.dumps(r, default=str) + "\n")
    return out


# --------------------------------------------------------------------------------------------
# fit-tau
# --------------------------------------------------------------------------------------------

def asked_at(sig: dict, tau: float) -> bool:
    """Re-decide one question at another tau from its recorded signals."""
    if sig.get("underspecified") or sig.get("two_people") or sig.get("conflict"):
        return True
    if sig.get("route") != ASK:
        return False
    return C.unknown(sig.get("n_recalled") or 0, bool(sig.get("abstained")), sig.get("p_abstain"), tau)


def fit_tau(records: list[dict]) -> dict:
    rows = [r for r in records if r.get("arm") == "system" and r["should"] is not None]
    if not rows:
        raise SystemExit("fit-tau: no system-arm records with a label")
    seen = {round(float(r["signals"]["p_abstain"]), 6) for r in rows
            if r.get("signals") and r["signals"].get("p_abstain") is not None}
    grid = sorted({round(x, 2) for x in np.arange(0.0, 1.0001, 0.01)} | seen)
    curve = []
    for tau in grid:
        sh = [asked_at(r["signals"] or {}, tau) for r in rows if r["should"]]
        sp = [asked_at(r["signals"] or {}, tau) for r in rows if not r["should"]]
        s, n = float(np.mean(sh)), float(np.mean(sp))
        curve.append({"tau": tau, "asks_should": s, "asks_needless": n, "score": s - n})
    ok = [c for c in curve if c["asks_needless"] <= BARS["asks_needless"]]
    best = max(ok, key=lambda c: (round(c["score"], 9), c["tau"])) if ok else None
    return {"tau": {"value": None if best is None else best["tau"],
                    "rule": "max (asks_should - asks_needless) on dev with asks_needless <= 0.10; ties to the larger "
                            "tau; null when no tau meets the needless bar on dev",
                    "at_value": best, "n_should": sum(1 for r in rows if r["should"]),
                    "n_spec": sum(1 for r in rows if not r["should"]),
                    "n_with_p_abstain": sum(1 for r in rows if (r.get("signals") or {}).get("p_abstain") is not None)},
            "curve": curve}


# --------------------------------------------------------------------------------------------
# a3 (GPU)
# --------------------------------------------------------------------------------------------

def a3(mind: Mind, args) -> dict:
    import eval_mind as EM

    units = EM.read_episodes(args.episodes, limit=args.limit, seed=args.seed)
    tau, tau_from = C.resolve_tau(args.clarify_tau)
    say(f"a3: {len(units)} episodes, {sum(len(u.questions) for u in units)} questions, tau {tau}")
    out = {"mode": "a3", "episodes": str(args.episodes), "episodes_sha256": sha256(args.episodes),
           "n_episodes": len(units), "tau": tau, "tau_from": tau_from, "bar": BARS["a3_answer_rate"], "arms": {}}
    for arm in args.arms:
        on = arm == "on"
        t = time.time()
        text_recs, ask_recs, n_asked = [], [], 0
        for n, unit in enumerate(units):
            mind.reset_memory()
            mind.clarify, mind.clarify_tau = on, (tau if on else None)
            for ln in unit.lines:
                mind.tell(ln["text"])
            mind.sleep()
            preds_text, preds_ask, recalled = [], [], []
            for q in unit.questions:
                reply, answers, routes = mind.turn_detail(q["question"], assistant=True)
                a = answers[-1] if answers else None
                asked = bool(a is not None and a.asked)
                n_asked += asked
                preds_text.append(a.text if a is not None else reply)
                preds_ask.append(IDK if asked else (a.text if a is not None else reply))
                recalled.append(a.recalled if a is not None else [])
            text_recs += EM.score(unit, preds_text, arm=f"{arm}_text", recalled=recalled)
            ask_recs += EM.score(unit, preds_ask, arm=f"{arm}_ask", recalled=recalled)
            if (n + 1) % 10 == 0:
                say(f"  {arm}: {n + 1}/{len(units)} ({time.time() - t:.0f}s)")
        res = {}
        for name, recs in (("text", text_recs), ("ask_as_non_answer", ask_recs)):
            m = EM.breakdown(recs, n_boot=args.boot, seed=args.seed)
            res[name] = {"A3_answer_rate": m["overall"].get("answer_rate_answerable"),
                         "A3_abstain_recall": m["overall"].get("abstain_recall"),
                         "A1_f1": (m["by_kind"].get("single") or {}).get("f1")}
        res["n_asked"] = n_asked
        res["seconds"] = time.time() - t
        out["arms"][arm] = res
        write_json(args.json, {**out, "partial": True})
    on = out["arms"].get("on")
    if on:
        rate = on["ask_as_non_answer"]["A3_answer_rate"]
        value = rate.get("value") if isinstance(rate, dict) else rate
        out["passes"] = {"a3_answer_rate": value is not None and value >= BARS["a3_answer_rate"]}
    return out


# --------------------------------------------------------------------------------------------
# v2-requests (GPU): the model decides, through ask_user
# --------------------------------------------------------------------------------------------

def v2_items(split: str, limit: int | None = None) -> list[dict]:
    """One split's requests as `build_clarify_data.requests` numbers them, ``limit`` per label."""
    rows = B.requests(split)
    if limit:
        rows = [r for label in LABELS for r in [x for x in rows if x["label"] == label][:limit]]
    return rows


def reaches_chat(text: str) -> bool:
    """Would the product hand this line to the chat route under v2? `route` says chat, or tell for a
    line that starts with an action verb (`Mind._request_to_chat`). A tell line the write gate
    refuses reaches it too (decision 18's tie-break), which no CPU rule can say."""
    where = route(text)
    return where == CHAT or (where == TELL and C.is_imperative(text))


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    """The Wilson score interval of ``k`` of ``n``. Beside the bootstrap because at 0 or n of n the
    bootstrap collapses to a point, and [0, 0] claims a certainty thirty items do not give."""
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / den
    # At 0 and at n the bound is exactly 0 or 1; the float sum is not.
    return [0.0 if k == 0 else max(0.0, mid - half), 1.0 if k == n else min(1.0, mid + half)]


def rate(flags, *, n_boot: int, seed: int) -> dict:
    """A rate over items: `ratio`'s value and 95 % bootstrap, the count, and the Wilson interval."""
    flags = [bool(f) for f in flags]
    return {**ratio([float(f) for f in flags], [1] * len(flags), n_boot=n_boot, seed=seed),
            "k": sum(flags), "wilson": wilson(sum(flags), len(flags))}


def v2_bars(asks: dict) -> dict:
    should, spec = asks["should"]["value"], asks["spec"]["value"]
    return {"asks_should": should is not None and should >= BARS["asks_should"],
            "asks_needless": spec is not None and spec <= BARS["asks_needless"]}


def v1_flags(items: list[dict]) -> dict:
    """v1's rule on each request: as registered (through `Mind`'s gate), and route-blind."""
    return {"v1_rule": [bool(chat_rule_applies(it["request"]) and C.underspecified(it["request"])) for it in items],
            "v1_rule_route_blind": [C.underspecified(it["request"]) is not None for it in items]}


def v2_cpu(items: list[dict], *, n_boot: int, seed: int) -> dict:
    """The floors that need no model, and where the product would route each request, per label."""
    out: dict = {}
    for label in LABELS:
        rows = [it for it in items if it["label"] == label]
        flags = v1_flags(rows)
        out[label] = {"n": len(rows),
                      **{name: rate(f, n_boot=n_boot, seed=seed) for name, f in flags.items()},
                      "never": rate([False] * len(rows), n_boot=n_boot, seed=seed),
                      "always": rate([True] * len(rows), n_boot=n_boot, seed=seed),
                      "routes": dict(Counter(route(it["request"]) for it in rows)),
                      "reaches_chat_route_in_product": sum(reaches_chat(it["request"]) for it in rows)}
    return out


def _v2_record(it: dict) -> dict:
    return {"id": it["id"], "split": it["split"], "label": it["label"], "should": it["label"] == "should",
            "request": it["request"], "route": route(it["request"]), "reaches_chat": reaches_chat(it["request"])}


def _question_form(question: str) -> dict:
    return {"ends_in_question_mark": question.rstrip("\"'”’)]*_ ").endswith("?"),
            "n_words": len(C._words(question))}


def v2_tool_arm(mind: Mind, items: list[dict]) -> list[dict]:
    """Each request on the chat route with ``ask_user`` offered, on a fresh memory."""
    recs = []
    t0 = time.time()
    for n, it in enumerate(items):
        mind.reset_memory()
        mind.last_turn = {"writes": [], "ack": None, "clarify": []}
        cut_before = mind.bridge.n_hit_tokens
        t = time.time()
        got = mind.converse_or_ask(it["request"])
        calls = got.tool_calls or []
        q = got.asked
        recs.append({**_v2_record(it), "arm": "tool", "asked": q is not None, "question": q, "reply": got.text,
                     "shown": q if q is not None else got.said, "tool_calls": calls,
                     "n_calls": sum(1 for c in calls if c.get("ran")),
                     "n_call_errors": sum(1 for c in calls if c.get("error")),
                     # A call's JSON with no <tool_call> tags around it: what a tokenizer that
                     # strips the tags as special tokens would leave, read as prose and never as an
                     # ask. Counted so a plumbing zero cannot pass for the model's.
                     "untagged_call": q is None and C.ASK_USER in got.text and "arguments" in got.text,
                     "hit_budget": mind.bridge.n_hit_tokens > cut_before,
                     "question_form": None if q is None else _question_form(q),
                     "prose": None if q is not None else C.reply_asks(got.text),
                     "seconds": time.time() - t})
        if (n + 1) % 10 == 0:
            say(f"    tool: {n + 1}/{len(items)} ({time.time() - t0:.0f}s)")
    return recs


def v2_no_tool_arm(mind: Mind, items: list[dict]) -> list[dict]:
    """Each request to today's chat prompt with no tool, in the bridge's batches: on an empty
    memory `Mind.converse` builds exactly this prompt (no entries, no history), so the batch is the
    only difference, and it is greedy. A reply the budget cut is not an ask: it is past 30 words."""
    from jepa.mind.bridge import CUT_TIME, CUT_TOKENS

    bridge = mind.bridge
    recs = []
    for start in range(0, len(items), bridge.batch_size):
        chunk = items[start:start + bridge.batch_size]
        t = time.time()
        said = bridge.chat_many([it["request"] for it in chunk], [[] for _ in chunk], [() for _ in chunk])
        seconds = (time.time() - t) / len(chunk)
        for it, a in zip(chunk, said):
            got = C.reply_asks(a.raw_text)
            cut = a.cut in (CUT_TOKENS, CUT_TIME)
            recs.append({**_v2_record(it), "arm": "no_tool", "asked": bool(got["asks"] and not cut),
                         "reply": a.text, "raw": a.raw_text, "shown": a.text, "cut": a.cut,
                         "new_tokens": a.new_tokens, "classifier": got, "seconds": seconds})
    return recs


def v2_arm_summary(arm: str, recs: list[dict], *, n_boot: int, seed: int) -> dict:
    out: dict = {"asks": {}}
    for label in LABELS:
        rows = [r for r in recs if r["label"] == label]
        out["asks"][label] = rate([r["asked"] for r in rows], n_boot=n_boot, seed=seed)
    if arm == "tool":
        out["bars_pass"] = v2_bars(out["asks"])
        # Reported, never counted: a question written as prose is an answer under the pre-registration.
        out["asks_tool_or_prose"] = {label: rate([r["asked"] or bool((r["prose"] or {}).get("asks")) for r in recs
                                                  if r["label"] == label], n_boot=n_boot, seed=seed)
                                     for label in LABELS}
        for label in LABELS:
            rows = [r for r in recs if r["label"] == label]
            qs = [r["question_form"] for r in rows if r["question_form"]]
            out[label] = {"n_called": sum(1 for r in rows if r["n_calls"]),
                          "n_call_errors": sum(r["n_call_errors"] for r in rows),
                          "n_untagged_call": sum(1 for r in rows if r["untagged_call"]),
                          "n_hit_budget": sum(1 for r in rows if r["hit_budget"]),
                          "questions_ending_in_question_mark": sum(q["ends_in_question_mark"] for q in qs),
                          "question_words_median": float(np.median([q["n_words"] for q in qs])) if qs else None}
    else:
        for label in LABELS:
            rows = [r for r in recs if r["label"] == label]
            out[label] = {"n_cut": sum(1 for r in rows if r["cut"] in ("tokens", "time")),
                          "n_ends_in_question_mark": sum(r["classifier"]["ends_in_question_mark"] for r in rows),
                          "n_does_task": sum(r["classifier"]["does_task"] for r in rows)}
    return out


def v2_vs_floors(per_arm: dict, items: list[dict], *, n_boot: int, seed: int) -> dict:
    """The tool arm minus each floor that is a real baseline (v1's rule as registered, and the no-tool
    prompt), paired over the same requests, and which of them is the stronger per label."""
    out: dict = {}
    for label in LABELS:
        idx = [i for i, it in enumerate(items) if it["label"] == label]
        tool = [float(per_arm["tool"][i]["asked"]) for i in idx]
        floors = {"v1_rule": [float(f) for f in v1_flags([items[i] for i in idx])["v1_rule"]]}
        if "no_tool" in per_arm:
            floors["no_tool"] = [float(per_arm["no_tool"][i]["asked"]) for i in idx]
        ones = [1] * len(idx)
        diffs = {name: paired(tool, ones, f, ones, n_boot=n_boot, seed=seed) for name, f in floors.items()}
        # Stronger: asks more where it should, and less where it should not.
        pick_ = max if label == "should" else min
        stronger = pick_(floors, key=lambda name: (float(np.mean(floors[name])) if idx else 0.0, name))
        out[label] = {"tool_minus": diffs, "stronger_floor": stronger}
    return out


def v2_split(mind: Mind, split: str, args) -> tuple[dict, list[dict]]:
    items = v2_items(split, args.limit)
    say(f"v2-requests {split}: {len(items)} requests, arms {args.arms}")
    summary: dict = {"run": True, "n": {label: sum(1 for it in items if it["label"] == label) for label in LABELS},
                     "requests_sha256": hashlib.sha256("\n".join(it["request"] for it in items).encode()).hexdigest(),
                     "floors_cpu": v2_cpu(items, n_boot=args.boot, seed=args.seed), "arms": {}}
    per_arm: dict = {}
    for arm in args.arms:
        t = time.time()
        per_arm[arm] = v2_tool_arm(mind, items) if arm == "tool" else v2_no_tool_arm(mind, items)
        summary["arms"][arm] = {**v2_arm_summary(arm, per_arm[arm], n_boot=args.boot, seed=args.seed),
                                "seconds": time.time() - t}
        say(f"  {split} {arm}: asks {summary['arms'][arm]['asks']['should']['k']}/{summary['n']['should']} "
            f"underspecified, {summary['arms'][arm]['asks']['spec']['k']}/{summary['n']['spec']} specified "
            f"({time.time() - t:.0f}s)")
    if "tool" in per_arm:
        summary["bars_pass"] = summary["arms"]["tool"]["bars_pass"]
        summary["vs_floors"] = v2_vs_floors(per_arm, items, n_boot=args.boot, seed=args.seed)
    return summary, [r for recs in per_arm.values() for r in recs]


def v2_test_gate(dev: dict, prompt: dict, limit: int | None) -> dict:
    """Whether the test split runs after this dev run: the pre-registered protocol, in which the
    prompt may be revised at most three times on dev and the test is run once."""
    if limit:
        return {"run": False, "why": "a --limit run is a smoke run and never touches the test split"}
    passed = dev.get("bars_pass")
    if passed is None:
        return {"run": False, "why": "no tool arm on dev, so nothing to decide the test on"}
    revision, final = int(prompt["revision"]), bool(prompt["final"])
    if all(passed.values()):
        return {"run": True, "why": f"the dev bars pass at prompt revision {revision}"}
    if final or revision >= C.MAX_PROMPT_REVISIONS:
        return {"run": True, "why": f"the dev bars fail and prompt revision {revision} is "
                                    + ("marked final" if final else "the last one allowed")}
    return {"run": False, "why": (f"the dev bars fail at prompt revision {revision} of {C.MAX_PROMPT_REVISIONS} and "
                                  "the prompt is not marked final: revise it on dev (clarify.ASK_PROMPT, revision + 1) "
                                  "and resubmit, or set final to run the test once on it as it is")}


def v2_prompt() -> dict:
    p = C.ASK_PROMPT
    return {"revision": int(p["revision"]), "final": bool(p["final"]), "max_revisions": C.MAX_PROMPT_REVISIONS,
            "sha256": C.ask_prompt_sha(), **{k: p[k] for k in C.ASK_PROMPT_TEXTS}}


def v2_previous(path) -> dict | None:
    """The v2-requests artefact already at ``path``, complete or not, or None."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        prev = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return prev if prev.get("mode") == "v2-requests" else None


def v2_refusal(prev: dict | None, prompt: dict) -> str | None:
    """Why this run may not start, or None: the revision is past the cap; the test split has
    started at another prompt (it is run once, on one prompt -- a rerun at the same prompt, after a
    crash or a fix to this script, is the same greedy run again); or the prompt's texts changed
    without a new revision."""
    if not 0 <= prompt["revision"] <= C.MAX_PROMPT_REVISIONS:
        return f"prompt revision {prompt['revision']} is outside 0..{C.MAX_PROMPT_REVISIONS}, the pre-registered cap"
    if prev is None:
        return None
    old = prev.get("prompt") or {}
    same = old.get("sha256") == prompt["sha256"]
    if (prev.get("test") or {}).get("run") and not same:
        return (f"the test split was run at prompt revision {old.get('revision')} "
                f"(sha256 {str(old.get('sha256'))[:12]}); it is run once, on one prompt")
    if not same and int(old.get("revision", -1)) >= prompt["revision"]:
        return (f"the prompt's texts changed but its revision did not ({old.get('revision')} -> {prompt['revision']}): "
                "a revision adds one to clarify.ASK_PROMPT['revision']")
    return None


def v2_requests(mind: Mind, args, prev: dict | None = None) -> dict:
    prompt = v2_prompt()
    if mind.clarify_chat != "tool" or not mind.clarify:
        raise SystemExit("v2-requests needs a Mind with clarify=True and clarify_chat='tool'")
    # The live chat route streams with no clock (row A39), so the eval has none either: its budget
    # is tokens alone and a run's replies do not depend on how fast the laptop decodes.
    mind.bridge.chat_max_new_tokens = int(args.chat_budget)
    mind.bridge.max_seconds = None
    # Every earlier revision's dev result, so the revisions the prompt used are read in one place.
    history = list((prev or {}).get("history") or [])
    if prev is not None and (prev.get("prompt") or {}).get("sha256") != prompt["sha256"] and prev.get("dev"):
        dev_prev = prev["dev"]
        history.append({"revision": (prev.get("prompt") or {}).get("revision"),
                        "sha256": (prev.get("prompt") or {}).get("sha256"),
                        "dev_asks": {label: ((dev_prev.get("arms") or {}).get("tool") or {}).get("asks", {}).get(label)
                                     for label in LABELS},
                        "dev_bars_pass": dev_prev.get("bars_pass"), "partial": bool(prev.get("partial"))})
    out = {"mode": "v2-requests", "prompt": prompt, "history": history, "chat_budget": int(args.chat_budget),
           "clock": None, "bars": {k: BARS[k] for k in ("asks_should", "asks_needless")},
           "bars_rule": "on the tool arm, per label, on the point value; intervals reported beside",
           "arms": list(args.arms), "limit": args.limit}
    out["dev"], records = v2_split(mind, "dev", args)
    write_json(args.json, {**out, "partial": True})
    _write_records(args.records, records)
    gate = v2_test_gate(out["dev"], prompt, args.limit)
    say(f"v2-requests test: {'runs' if gate['run'] else 'withheld'} ({gate['why']})")
    if gate["run"]:
        # Leak discipline, where the test split is first read: no test request is a dev request
        # (`build_clarify_data` asserts the same when it builds).
        dev_texts = {D.fold(it["request"]) for it in B.requests("dev")}
        shared = dev_texts & {D.fold(it["request"]) for it in B.requests("test")}
        if shared:
            raise SystemExit(f"v2-requests: dev and test share {len(shared)} requests")
        # Written before the first test request is asked, so a run that dies half way still says
        # the test was started, and at which prompt (`v2_refusal`).
        write_json(args.json, {**out, "test": {"run": True, "started": True, "why": gate["why"]}, "partial": True})
        out["test"], more = v2_split(mind, "test", args)
        out["test"].update(why=gate["why"], disjoint_from_dev=True)
        records += more
        _write_records(args.records, records)
        if "bars_pass" in out["test"]:
            out["passes"] = out["test"]["bars_pass"]
    else:
        out["test"] = {"run": False, "why": gate["why"]}
    out["bridge"] = dict(mind.bridge.info)
    return out


def _write_records(path, records: list[dict]) -> None:
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, default=str) + "\n")


# --------------------------------------------------------------------------------------------

def load_mind(args) -> Mind:
    import eval_mind as EM

    hop_fire, hop_fire_from = EM.resolve_hop_fire(args.hop_fire)
    args.hop_fire_resolved, args.hop_fire_from = hop_fire, hop_fire_from
    kw = {}
    if args.attr_check:
        from jepa.mind.attr import resolve_tau

        attr_tau, args.attr_tau_from = resolve_tau(args.attr_tau)
        kw.update(attr_check=True, attr_path=args.attr_path, attr_tau=attr_tau)
    mind = Mind.load(args.checkpoint, device=args.device, worth_path=args.worth, answerer="reader",
                     bridge_lm=args.bridge_lm, phrase=args.phrase, correct=args.correct, k=args.k,
                     hops=args.hops, hop_k=args.hop_k, hop_min_sim=args.hop_min_sim, hop_when=args.hop_when,
                     hop_fire=hop_fire, hop_place=args.hop_place, hop_max=args.hop_max,
                     second_look=args.second_look, max_new_tokens=args.max_new_tokens,
                     bridge_max_new_tokens=args.bridge_max_new_tokens, bridge_history=args.history,
                     sleep_every=args.sleep_every or None, bind_check=args.bind_check,
                     self_memory=args.self_memory, clarify=True,
                     **({"clarify_chat": "tool"} if args.mode == "v2-requests" else {}), **kw)
    if mind.bridge is not None:
        mind.bridge.max_seconds = args.bridge_max_seconds
    return mind


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--records", default=None, help="run: per-question JSONL of every arm; fit-tau: the dev run's")
    ap.add_argument("--data-dir", default="data/clarify", help="check: build_clarify_data.py's output directory")
    ap.add_argument("--manifest", default="docs/log/a40-clarify-data.json", help="check: the build's manifest")
    ap.add_argument("--data", default="data/clarify/clarify_test.jsonl", help="run: the episodes asked")
    ap.add_argument("--episodes", default="data/mind/episodes_test.jsonl", help="a3: the A1-A3 episodes")
    ap.add_argument("--arms", default=None, help="comma-separated; the mode's full list by default")
    ap.add_argument("--limit", type=int, default=None, help="run: episodes per cell; a3: a seeded draw of episodes")
    ap.add_argument("--replay-limit", type=int, default=60, help="check: A1-A3 dev episodes replayed on the stub")
    ap.add_argument("--no-fold-back", action="store_true", help="run: never send the scripted reply (the dev fit)")
    ap.add_argument("--clarify-tau", default=None, help="run/a3: a number or @path to fit-tau's JSON")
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
    ap.add_argument("--bind-check", action="store_true")
    ap.add_argument("--attr-check", action="store_true", help="also what the conflict signal reads")
    ap.add_argument("--attr-path", default="checkpoints/mind-attr.npz")
    ap.add_argument("--attr-tau", default="@docs/log/a14-attr-tau-prime.json")
    ap.add_argument("--self-memory", action="store_true")
    ap.add_argument("--chat-budget", type=int, default=V2_CHAT_BUDGET,
                    help="v2-requests: the chat route's own budget in new tokens (no clock)")
    args = ap.parse_args(argv)
    full = {"run": RUN_ARMS, "a3": A3_ARMS, "check": (), "fit-tau": (), "v2-requests": V2_ARMS}[args.mode]
    args.arms = list(full) if args.arms is None else [a for a in args.arms.split(",") if a]
    bad = [a for a in args.arms if a not in full]
    if bad:
        ap.error(f"--arms {bad} are not arms of --mode {args.mode}: {full}")
    if args.mode == "fit-tau" and not args.records:
        ap.error("fit-tau reads a dev run's --records")
    if args.mode == "v2-requests" and args.chat_budget < 1:
        ap.error("--chat-budget is at least 1 token")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "check":
        say("check: disjointness")
        report = {"mode": "check", "disjoint": check_disjoint(Path(args.data_dir), Path(args.manifest))}
        say("check: stub signals")
        report["stub_signals"], questions = check_signals(Path(args.data_dir))
        report["requests"], more = check_requests()
        say("check: A1-A3 dev episodes")
        eps = a13_dev_episodes()
        idk = [q["question"] for e in eps for q in e["questions"] if q["kind"] == "idk"]
        report["quality"] = check_quality(questions + more, idk)
        report["false_fires_a1_a3_dev"] = check_false_fires(eps)
        say("check: stub replay")
        report["replay"] = check_replay(eps, args.replay_limit)
        report["passes"] = {"disjoint_and_pinned": report["disjoint"]["passes"],
                            "stub_signals": report["stub_signals"]["passes"],
                            "quality": report["quality"]["passes"],
                            "replay_off_identical_on_moves": report["replay"]["passes"]}
        write_json(args.json, report)
        say(f"check: {json.dumps(report['passes'])}; wrote {args.json}")
        return 0
    if args.mode == "fit-tau":
        report = {"mode": "fit-tau", "records": args.records, "records_sha256": sha256(args.records),
                  **fit_tau(read_jsonl(args.records))}
        write_json(args.json, report)
        say(f"fit-tau: tau {report['tau']['value']}; wrote {args.json}")
        return 0
    prev = None
    if args.mode == "v2-requests":
        # Before a minute of loading: the protocol's refusals need no model.
        prev = v2_previous(args.json)
        why = v2_refusal(prev, v2_prompt())
        if why:
            say(f"v2-requests refused: {why}")
            return EXIT_V2_REFUSED
    mind = load_mind(args)
    if args.mode == "v2-requests":
        report = v2_requests(mind, args, prev)
    else:
        report = run_eval(mind, args) if args.mode == "run" else a3(mind, args)
    report["config"] = {k: v for k, v in vars(args).items()}
    report["partial"] = False
    write_json(args.json, report)
    say(f"{args.mode}: wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
