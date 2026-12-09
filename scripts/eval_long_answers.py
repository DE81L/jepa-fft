#!/usr/bin/env python3
"""Row A39, "room to talk": the evaluation, as pre-registered on 2026-09-30 (`docs/plan/endgame.md`,
Phase 6, "A39, pre-registered 2026-09-30 before any code").

Two modes, one artefact each.

``--mode guard`` (CPU, no model, about a minute). The told-fact guard: the A1-A3 dev episodes
replayed as conversations through `Mind.turn_detail` -- every line a turn, a chat request every
``--distract-every`` lines, one sleep, every question a turn, with the history `scripts/chat.py`
keeps -- on a hashing stub encoder and an injected bridge, at ``--answerer bridge`` so the ask
route's prompt carries the history (the one place the row's history budget could leak into it).
Three arms over the same turns:

  off     the bridge as every run before the row: 64 tokens, six turns, no stream
  on      A39's chat budget, a history budget in tokens, and every turn streamed into a sink
  mutant  ``on`` with the budget applied on every route (`kept_turns` swapped for one that always
          cuts), the plausible bug the guard exists to catch

Passes when, on ``on`` against ``off``, every ask-route prompt and every question's recall ids are
byte-identical, the chat route's window did shrink somewhere (or the comparison proved nothing),
and every streamed turn's sink received exactly the reply; and when the mutant's ask prompts
differ (the mutant check: a guard that cannot fail is decoration). The stub's chat replies are
kept under 64 tokens so ``off`` never trims one and the two arms' histories are the same words;
the budget is ``--guard-budget`` tokens (not the product's 1,536) so that it bites on the stub's
short turns.

``--mode score`` (after the GPU job). Each arm's `scripts/chat.py` metrics over
``configs/a39-long-test.txt``, with the cells read from the script's ``# cell:`` lines
(`build_long_answers.parse_script`):

* not cut, per cell (explain, code) then pooled, with a 95 % bootstrap interval over prompts; a
  turn is cut when the token budget, the clock or row A39 v2's loop stop (``bridge_hit_loop``,
  streamed or buffered) ended a generation of it, it was trimmed, or its reply ends in "[cut]";
  with ``--empty-is-miss`` (row A45 v2, 2026-10-05) an empty reply is a miss too (`turn_done`);
* the first byte of every long turn (bar: <= 3.0 s on every turn), the whole-turn seconds of the
  ask and tell turns (A14's 3 s), and ``peak_gpu_mb`` (bar: < 5,600);
* the told-fact cell: containment of the gold in each ask reply, and whether the reply is the
  floor arm's, reported.

Arms: ``floor`` (today's caps), ``on``, ``ceiling`` (4,096 tokens, no clock), ``m1`` (``on`` with
a 64-token cap: must fail not-cut; valid only if the ceiling's median reply is over 64 tokens,
which is asserted), ``m2`` (``on`` buffered: must fail the first-byte bar). A v2 run has no
ceiling arm, because 2,048 tokens is the product's chosen cap. There M1's validity is read off the
``on`` arm's median, and ``verdict.m1_valid_from`` says so. The key is written only for that
fallback, so v1's artefact re-scores byte for byte.

Row A38 step 4's streaming half (pre-registered 2026-10-01) reuses this with two arms: ``on`` is
the chat route thinking (`scripts/chat.py --think`, a 4,096-token chat budget), and ``shipped`` is
the relay chat verb's line exactly, the reference its ask and tell turns must not move from. With
both present the report gains ``a38_step4``: every ask and tell turn's route, reply and writes
compared between the two (bar: identical), seconds per turn by cell for both arms, the share of
the thinking turns whose block never closed, and not-cut read with an empty reply as a miss.
``verdict.step4_passes`` is A39's ``on`` bars (not cut, first byte, GPU, ask and tell within 3 s),
that identity, that stricter not-cut, and the arms being what they say: ``on`` run thinking *and*
thinking on at least 90 % of its long turns (read off the replies, so a template that ignored the
switch fails), ``shipped`` not. A39's controls were A39's and are not re-run, so ``a39_passes``
stays False there and is not the step's verdict.

Row A38 step 6's streaming half (pre-registered 2026-10-02) is the same reading with ``on`` run at
Qwen3's own thinking budget (`scripts/chat.py --think --think-budget 1536`, read off its metrics'
config). Only then does the report gain ``a38_step4.think_budget``: the blocks the budget closed, per
cell and pooled (reported; a forced close is not a cut, and the answer after it is read by the not-cut
bars as any answer is), and the thought share read over the long turns that reached the chat route,
the pre-registered reading. ``verdict.step6_passes`` is ``step4_passes`` with that share in place of
step 4's. A run without a budget re-scores byte for byte as it did.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_long_answers as BLA  # noqa: E402
from jepa.mind import bridge as B  # noqa: E402
from jepa.mind.data import contains as CONTAINS  # noqa: E402
from jepa.mind.system import ASK, BRIDGE, CHAT, TELL  # noqa: E402

BARS = {"not_cut": 0.95, "first_byte_s": 3.0, "turn_s": 3.0, "gpu_mb": 5600.0, "m1_ceiling_median_tokens": 64}
SCORE_ARMS = ("floor", "on", "ceiling", "m1", "m2", "shipped")
# Row A38 step 4: what an ask or tell turn is, compared between the thinking arm and the shipped line;
# and the share of long turns the thinking arm must have thought on, read off its replies rather than
# its config (a template that ignores the switch would think on none).
STEP4_SAME = ("route", "reply", "writes")
STEP4_THOUGHT_SHARE = 0.9
# Requests put between the told lines in the guard, so the chat route answers them and they
# enter the history. Fixed, not drawn from any split: the conversation around the rows.
DISTRACTORS = ["Explain how a bicycle gear works.", "Write a Python function that doubles a number.",
               "Describe a good morning routine.", "Explain what a haiku is.",
               "Write a short note thanking a neighbour.", "Give me three ideas for a rainy afternoon."]
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def rate(hits, *, n_boot: int, seed: int) -> dict:
    """The mean of 0/1 ``hits`` with a 95 % bootstrap interval over the items."""
    x = np.asarray(hits, float)
    if not len(x):
        return {"value": None, "lo": None, "hi": None, "n": 0}
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return {"value": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(x))}


# --------------------------------------------------------------------------------------------
# guard: the CPU half
# --------------------------------------------------------------------------------------------

def words(text: str) -> int:
    return len(str(text).split())


def stub_reply(messages: list[dict]) -> str:
    """The injected bridge's reply: a fixed short answer to a memory question, and a chat reply of
    about 40 words that depends on the request, so the chat window has something to cut."""
    if messages[0]["content"].startswith(B.SYSTEM):
        return "a stub answer"
    ask = messages[-1]["content"]
    seed = int(hashlib.sha256(ask.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    vocab = "the a gear chain wheel line poem note idea step word light water number turn".split()
    return " ".join(rng.choice(vocab, size=40)) + "."


@contextlib.contextmanager
def budget_everywhere(bridge):
    """Mutant: `kept_turns` swapped for one that applies the token budget on every call, the ask
    route's included -- the leak the guard is there to catch."""
    real = B.kept_turns

    def leaky(history, max_history=B.DEFAULT_HISTORY, **kw):
        kw.setdefault("max_tokens", bridge.history_tokens)
        kw.setdefault("count", bridge.count_history)
        return real(history, max_history, **kw)

    B.kept_turns = leaky
    try:
        yield
    finally:
        B.kept_turns = real


def guard_mind(arm: str, budget: int):
    """A stub `Mind` at ``--answerer bridge`` with an injected bridge that records every prompt."""
    from eval_self import StubEncoder, StubReader
    from jepa.mind.memory import LatentMemory
    from jepa.mind.system import Mind

    prompts: list[str] = []

    def generate(messages):
        prompts.append(json.dumps(messages, sort_keys=True))
        return stub_reply(messages)

    bridge = B.TextBridge(model_id="stub/instruct", generate_fn=generate, count_tokens=words, grounding=0.0)
    if arm != "off":
        bridge.chat_max_new_tokens = B.A39_CHAT_MAX_NEW_TOKENS
        bridge.history_tokens = budget
    enc = StubEncoder()
    mind = Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                answerer=BRIDGE)
    return mind, prompts


def guard_arm(units, arm: str, *, budget: int, distract_every: int, history_turns: int) -> dict:
    mind, prompts = guard_mind(arm, budget)
    rows, chat_windows, stream_ok, streamed = [], [], 0, 0
    with budget_everywhere(mind.bridge) if arm == "mutant" else contextlib.nullcontext():
        for n, unit in enumerate(units):
            mind.reset_memory()
            history: list[tuple[str, str]] = []

            def turn(text: str):
                nonlocal stream_ok, streamed
                got: list[str] = []
                kw = {} if arm == "off" else {"stream": got.append}
                before = len(prompts)
                reply, answers, routes = mind.turn_detail(text, history=history[-history_turns:],
                                                          assistant=True, **kw)
                if arm != "off" and answers:
                    streamed += 1
                    stream_ok += int("".join(got) == reply)
                if any(r != TELL for r in routes):
                    history.append((text, reply))
                return reply, answers, routes, prompts[before:]

            for j, line in enumerate(unit.lines):
                turn(line["text"])
                if distract_every and (j + 1) % distract_every == 0:
                    _, _, routes, asked = turn(DISTRACTORS[(n + j) % len(DISTRACTORS)])
                    if CHAT in routes:
                        chat_windows.append(sum(1 for p in asked for m in json.loads(p) if m["role"] == "user"))
            mind.sleep()
            for q in unit.questions:
                _, answers, routes, asked = turn(q["question"])
                rows.append({"qid": q["qid"], "routes": routes,
                             "ask_prompts": asked if routes and all(r == ASK for r in routes) else None,
                             "recalled_ids": [[r.entry_id for r in a.recalled] for a in answers]})
    return {"rows": rows, "chat_user_messages": chat_windows, "streamed_turns": streamed,
            "stream_equals_reply": stream_ok}


def guard(args) -> dict:
    import eval_mind as EM

    units = EM.read_episodes(args.episodes, limit=args.limit, seed=args.seed)
    say(f"guard: {len(units)} episodes, {sum(len(u.questions) for u in units)} questions")
    arms = {}
    for arm in ("off", "on", "mutant"):
        t = time.time()
        arms[arm] = guard_arm(units, arm, budget=args.guard_budget, distract_every=args.distract_every,
                              history_turns=args.history)
        say(f"  {arm}: {time.time() - t:.0f}s")
    off, on, mut = (arms[a]["rows"] for a in ("off", "on", "mutant"))
    assert [r["qid"] for r in off] == [r["qid"] for r in on] == [r["qid"] for r in mut]
    asked = [i for i, r in enumerate(off) if r["ask_prompts"] is not None]

    def same(a, b, field, where):
        return sum(1 for i in where if a[i][field] == b[i][field])

    everywhere = range(len(off))
    report = {
        "episodes": str(args.episodes), "episodes_sha256": sha256(args.episodes), "n_episodes": len(units),
        "questions": len(off), "ask_route_questions": len(asked), "guard_budget_tokens": args.guard_budget,
        "counter": "whitespace words (the injected bridge's count_tokens)",
        "on_vs_off": {"ask_prompts_identical": same(on, off, "ask_prompts", asked),
                      "recall_ids_identical": same(on, off, "recalled_ids", everywhere),
                      "routes_identical": same(on, off, "routes", everywhere)},
        "mutant_vs_off": {"ask_prompts_identical": same(mut, off, "ask_prompts", asked),
                          "recall_ids_identical": same(mut, off, "recalled_ids", everywhere)},
        "chat_window_user_messages": {a: {"mean": float(np.mean(arms[a]["chat_user_messages"] or [0])),
                                          "min": int(min(arms[a]["chat_user_messages"] or [0]))}
                                      for a in ("off", "on")},
        "stream": {a: {"streamed_turns": arms[a]["streamed_turns"],
                       "sink_equals_reply": arms[a]["stream_equals_reply"]} for a in ("on", "mutant")},
    }
    budget_bit = report["chat_window_user_messages"]["on"]["mean"] < report["chat_window_user_messages"]["off"]["mean"]
    report["checks"] = {
        "ask_prompts_identical": report["on_vs_off"]["ask_prompts_identical"] == len(asked) and len(asked) > 0,
        "recall_ids_identical": report["on_vs_off"]["recall_ids_identical"] == len(off),
        "budget_bit_on_chat": bool(budget_bit),
        "stream_equals_reply": arms["on"]["stream_equals_reply"] == arms["on"]["streamed_turns"] > 0,
        "mutant_fails": report["mutant_vs_off"]["ask_prompts_identical"] < len(asked),
    }
    report["passes"] = all(report["checks"].values())
    return report


# --------------------------------------------------------------------------------------------
# score: the GPU half, read off chat.py's metrics
# --------------------------------------------------------------------------------------------

def turn_cut(t: dict) -> bool:
    # ``bridge_hit_loop`` (row A39 v2) is read directly. A buffered loop stop is trimmed to a
    # sentence, and when the trim changes nothing, neither ``bridge_trimmed`` nor the reply shows it.
    return bool((t.get("bridge_hit_time") or 0) + (t.get("bridge_hit_tokens") or 0) + (t.get("bridge_hit_loop") or 0)
                or t.get("bridge_trimmed") or str(t.get("reply", "")).rstrip().endswith(B.CUT_MARK))


def turn_done(t: dict, *, empty_is_miss: bool = False) -> bool:
    """A long turn the not-cut bars count as answered: not cut (`turn_cut`), and, with ``empty_is_miss`` (row A45 v2's
    fix, registered 2026-10-05), not left empty -- A45's guards counted 9 code turns that spent their calls and ended
    with no reply as not cut. Off, the reading every artefact before it was scored by."""
    return not turn_cut(t) and (not empty_is_miss or bool(str(t.get("reply", "")).strip()))


def score_arm(metrics: dict, script: list[dict], *, n_boot: int, seed: int, empty_is_miss: bool = False) -> dict:
    """One arm's numbers over its script's turns. ``empty_is_miss`` counts an empty reply as a miss in the not-cut
    bars (`turn_done`); False, the default, scores every arm exactly as it always was."""
    turns = metrics["transcript"]
    got = [t["input"] for t in turns]
    want = [s["text"] for s in script]
    if got != want:
        raise SystemExit(f"the metrics' turns are not the script's: {len(got)} against {len(want)}")
    rows = [{**s, **t} for s, t in zip(script, turns)]
    out: dict = {"cells": {}}
    for cell in BLA.LONG_CELLS:
        sel = [r for r in rows if r["cell"] == cell]
        grew = sorted(int(r.get("bridge_new_tokens") or 0) for r in sel)
        out["cells"][cell] = {"not_cut": rate([turn_done(r, empty_is_miss=empty_is_miss) for r in sel],
                                              n_boot=n_boot, seed=seed),
                              "routes": {k: sum(r.get("route") == k for r in sel) for k in (CHAT, ASK, TELL, None)},
                              "median_new_tokens": grew[len(grew) // 2] if grew else None,
                              "max_new_tokens_seen": grew[-1] if grew else None}
    longs = [r for r in rows if r["cell"] in BLA.LONG_CELLS]
    firsts = [r.get("first_byte_s") for r in longs]
    grew = sorted(int(r.get("bridge_new_tokens") or 0) for r in longs)
    out["pool"] = {"not_cut": rate([turn_done(r, empty_is_miss=empty_is_miss) for r in longs], n_boot=n_boot,
                                   seed=seed),
                   "median_new_tokens": grew[len(grew) // 2] if grew else None}
    if empty_is_miss:
        # Row A45 v2: the reading is named in the artefact, and the empty replies counted, only where it was asked for.
        out["empty_is_miss"] = True
        out["n_empty"] = sum(1 for r in longs if not str(r.get("reply", "")).strip())
    known = [f for f in firsts if f is not None]
    out["first_byte"] = {"n": len(known), "n_missing": len(firsts) - len(known),
                         "max_s": max(known) if known else None,
                         "median_s": float(np.median(known)) if known else None,
                         "every_turn_ok": bool(known) and len(known) == len(firsts)
                         and all(f <= BARS["first_byte_s"] for f in known)}
    out["whole_turn_long"] = {"max_s": max((r["seconds"] for r in longs), default=None),
                              "median_s": float(np.median([r["seconds"] for r in longs])) if longs else None}
    other = [r for r in rows if r["cell"] in ("tell", "ask")]
    out["ask_tell_turns"] = {"n": len(other), "max_s": max((r["seconds"] for r in other), default=None),
                             "ok": all(r["seconds"] <= BARS["turn_s"] for r in other),
                             "routes": [r.get("route") for r in other]}
    asks = [r for r in rows if r["cell"] == "ask"]
    out["told"] = {"n": len(asks), "contains": rate([bool(CONTAINS(r["reply"], [r["gold"]])) for r in asks],
                                                    n_boot=n_boot, seed=seed),
                   "replies": [r["reply"] for r in asks]}
    a39 = metrics.get("a39") or {}
    out["peak_gpu_mb"] = a39.get("peak_gpu_mb")
    out["gpu_ok"] = None if out["peak_gpu_mb"] is None else bool(out["peak_gpu_mb"] < BARS["gpu_mb"])
    out["config"] = {k: (metrics.get("config") or {}).get(k) for k in
                     ("stream", "bridge_chat_max_new_tokens", "history_tokens", "bridge_max_new_tokens",
                      "bridge_max_seconds", "history", "git_head")}
    cells_ok = all((out["cells"][c]["not_cut"]["value"] or 0) >= BARS["not_cut"] for c in BLA.LONG_CELLS)
    out["not_cut_ok"] = bool(cells_ok and (out["pool"]["not_cut"]["value"] or 0) >= BARS["not_cut"])
    return out


def _seconds(rows: list[dict]) -> dict:
    secs = sorted(float(r["seconds"]) for r in rows)
    return {"n": len(secs), "median_s": float(np.median(secs)) if secs else None, "max_s": secs[-1] if secs else None}


def step4(on: dict, shipped: dict, script: list[dict], *, n_boot: int, seed: int) -> dict:
    """Row A38 step 4's streaming half, beside A39's bars: the ask and tell turns of the thinking
    arm (``on``) against the shipped line's, field by field (`STEP4_SAME`); seconds per turn by
    cell for both; and how many of the thinking arm's long turns thought and how many had their
    block cut by the budget before any answer (chat.py's ``thinking`` and ``bridge_think_open``).
    With a thinking budget on ``on`` (row A38 step 6) also ``think_budget``: the blocks it closed by
    cell (chat.py's ``think_forced``) and the thought share over the turns that reached chat."""
    rows = {name: [{**s, **t} for s, t in zip(script, m["transcript"])] for name, m in (("on", on), ("shipped", shipped))}
    differ = []
    pairs = [(a, b) for a, b in zip(rows["on"], rows["shipped"]) if a["cell"] in ("ask", "tell")]
    for a, b in pairs:
        moved = [k for k in STEP4_SAME if a.get(k) != b.get(k)]
        if moved:
            differ.append({"input": a["input"], "cell": a["cell"], "fields": moved,
                           **{f"{k}_on": a.get(k) for k in moved}, **{f"{k}_shipped": b.get(k) for k in moved}})
    cells = list(BLA.LONG_CELLS) + ["ask", "tell"]
    seconds = {name: {cell: _seconds([r for r in rs if r["cell"] == cell]) for cell in cells}
               for name, rs in rows.items()}
    longs = [r for r in rows["on"] if r["cell"] in BLA.LONG_CELLS]
    thought = [r for r in longs if any(r.get("thinking") or ())]
    never_closed = [r for r in longs if r.get("bridge_think_open")]
    by_budget = [r for r in never_closed if (r.get("bridge_hit_tokens") or 0) + (r.get("bridge_hit_time") or 0)]
    chars = sorted(sum(len(t) for t in r.get("thinking") or ()) for r in thought)

    def done(r: dict) -> bool:
        """Not cut, and an answer was given: a reply left empty after its reasoning completed nothing."""
        return not turn_cut(r) and bool(str(r.get("reply", "")).strip())

    strict = {cell: rate([done(r) for r in longs if r["cell"] == cell], n_boot=n_boot, seed=seed)
              for cell in BLA.LONG_CELLS}
    pool = rate([done(r) for r in longs], n_boot=n_boot, seed=seed)
    budget = (on.get("config") or {}).get("think_budget")
    # Row A38 step 6, only with a thinking budget, so step 4's artefact re-scores as it was. A turn
    # reached the chat route when a chat reply was generated on it, which with thinking on is one entry
    # of ``thinking`` each, reasoning or none.
    reached = [r for r in longs if r.get("thinking")]
    forced = {cell: sum(1 for r in longs if r["cell"] == cell and r.get("think_forced")) for cell in BLA.LONG_CELLS}
    stepped = {} if budget is None else {"think_budget": {
        "budget": budget, "forced": {**forced, "pool": sum(forced.values())},
        "share_forced": sum(forced.values()) / len(thought) if thought else None,
        "n_long_reached_chat": len(reached),
        "thought_on_most_reached_chat": bool(reached) and len(thought) >= STEP4_THOUGHT_SHARE * len(reached)}}
    return {"ask_tell": {"n": len(pairs), "n_same": len(pairs) - len(differ), "fields": list(STEP4_SAME),
                         "differ": differ},
            "ask_tell_same": bool(pairs) and not differ,
            "seconds": seconds,
            # A39's not-cut with an empty reply counted as a miss too: the bar as step 4 reads it.
            "not_cut_answered": {"cells": strict, "pool": pool,
                                 "ok": all((strict[c]["value"] or 0) >= BARS["not_cut"] for c in strict)
                                 and (pool["value"] or 0) >= BARS["not_cut"],
                                 "n_empty": sum(1 for r in longs if not str(r.get("reply", "")).strip())},
            "think": {"on_config_think": bool((on.get("config") or {}).get("think")), "n_long": len(longs),
                      "n_thought": len(thought),
                      # Behaviour, not the flag: the arm thought on nearly every long turn.
                      "thought_on_most": bool(longs) and len(thought) >= STEP4_THOUGHT_SHARE * len(longs),
                      "n_think_never_closed": len(never_closed), "n_think_cut_by_budget": len(by_budget),
                      "share_think_cut": len(never_closed) / len(thought) if thought else None,
                      "median_thinking_chars": chars[len(chars) // 2] if chars else None},
            **stepped}


def score(args) -> dict:
    script = BLA.parse_script(args.script)
    arms = {}
    loaded = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        if name not in SCORE_ARMS:
            raise SystemExit(f"--arm {name!r} is not one of {SCORE_ARMS}")
        if not Path(path).is_file():
            say(f"{name}: {path} is missing; the arm is reported as absent")
            continue
        loaded[name] = json.loads(Path(path).read_text(encoding="utf-8"))
        arms[name] = score_arm(loaded[name], script, n_boot=args.boot, seed=args.seed,
                               empty_is_miss=bool(getattr(args, "empty_is_miss", False)))
        arms[name]["metrics"] = {"path": path, "sha256": sha256(path)}
    report = {"script": args.script, "script_sha256": sha256(args.script), "bars": BARS, "arms": arms}
    if "floor" in arms:
        floor = arms["floor"]["told"]["replies"]
        for name, arm in arms.items():
            arm["told"]["same_as_floor"] = sum(a == b for a, b in zip(arm["told"]["replies"], floor))
    verdict: dict = {}
    if "on" in arms:
        on = arms["on"]
        verdict["on"] = {"not_cut": on["not_cut_ok"], "first_byte": on["first_byte"]["every_turn_ok"],
                         "gpu": on["gpu_ok"], "ask_tell_turns": on["ask_tell_turns"]["ok"]}
        verdict["on_passes"] = all(v is True for v in verdict["on"].values())
    # M1 proves something only if replies run past its cap without it: read off the ceiling arm, or,
    # in a v2 run with none, off the arm under test.
    ref = "ceiling" if "ceiling" in arms else "on" if "on" in arms else None
    if ref is not None:
        med = arms[ref]["pool"]["median_new_tokens"]
        verdict["m1_valid"] = med is not None and med > BARS["m1_ceiling_median_tokens"]
        if ref != "ceiling":
            verdict["m1_valid_from"] = ref
    if "m1" in arms:
        verdict["m1_fails_not_cut"] = not arms["m1"]["not_cut_ok"]
    if "m2" in arms:
        verdict["m2_fails_first_byte"] = not arms["m2"]["first_byte"]["every_turn_ok"]
    verdict["controls_move"] = all(verdict.get(k) is True for k in ("m1_valid", "m1_fails_not_cut",
                                                                   "m2_fails_first_byte"))
    verdict["a39_passes"] = bool(verdict.get("on_passes") and verdict["controls_move"])
    if "on" in arms and "shipped" in arms:
        # Row A38 step 4, only with its reference arm, so every A39 artefact re-scores as it was.
        report["a38_step4"] = step4(loaded["on"], loaded["shipped"], script, n_boot=args.boot, seed=args.seed)
        verdict["step4_ask_tell_same"] = report["a38_step4"]["ask_tell_same"]
        # The arms are what they say: ``on`` was run thinking and thought on its long turns, and
        # ``shipped`` was not run thinking.
        think = report["a38_step4"]["think"]
        verdict["step4_arms_ok"] = bool(think["on_config_think"] and think["thought_on_most"]
                                        and not (loaded["shipped"].get("config") or {}).get("think"))
        verdict["step4_not_cut_answered"] = report["a38_step4"]["not_cut_answered"]["ok"]
        verdict["step4_passes"] = bool(verdict.get("on_passes") and verdict["step4_ask_tell_same"]
                                       and verdict["step4_arms_ok"] and verdict["step4_not_cut_answered"])
        stepped = report["a38_step4"].get("think_budget")
        if stepped is not None:
            # Row A38 step 6's verdict: step 4's bars, the thought share read over the long turns that
            # reached the chat route (a turn routed elsewhere called no model in either arm).
            verdict["step6_arms_ok"] = bool(think["on_config_think"] and stepped["thought_on_most_reached_chat"]
                                            and not (loaded["shipped"].get("config") or {}).get("think"))
            verdict["step6_passes"] = bool(verdict.get("on_passes") and verdict["step4_ask_tell_same"]
                                           and verdict["step6_arms_ok"] and verdict["step4_not_cut_answered"])
    report["verdict"] = verdict
    return report


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("guard", "score"), required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--episodes", default="data/mind/episodes_dev.jsonl", help="guard: the A1-A3 dev episodes")
    ap.add_argument("--limit", type=int, default=None, help="guard: episodes (a seeded draw, as eval_mind's)")
    ap.add_argument("--distract-every", type=int, default=3, help="guard: a chat request after every N lines")
    ap.add_argument("--history", type=int, default=6, help="guard: turns of history, as chat.py's --history")
    ap.add_argument("--guard-budget", type=int, default=120,
                    help="guard: the history budget in stub tokens; small so it bites on the stub's short turns")
    ap.add_argument("--script", default="configs/a39-long-test.txt", help="score: the script the arms ran")
    ap.add_argument("--arm", action="append", default=[], help="score: name=metrics.json, one per arm")
    ap.add_argument("--empty-is-miss", action="store_true",
                    help="score: an empty reply is a miss in the not-cut bars (row A45 v2's fix); off, every arm is "
                         "scored as before")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    report = guard(args) if args.mode == "guard" else score(args)
    # Row A45 v2's flag is named in the config only where it was given, so every artefact before it re-scores
    # byte for byte.
    config = {k: v for k, v in vars(args).items() if k != "empty_is_miss" or v}
    report = {"row": "A39", "mode": args.mode, **report, "config": config}
    write_json(args.json, report)
    say(f"{args.mode}: {json.dumps(report.get('checks') or report.get('verdict'))}; wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
