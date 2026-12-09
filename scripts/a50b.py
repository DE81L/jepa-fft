#!/usr/bin/env python3
"""Row A50b: a question about a pasted text asked as a reading task (`docs/plan/endgame.md`, "A50b, pre-registered
2026-10-05 before any code"; decision 41). A50 found the memory showing a long paste's supporting line and the reply
then declining, under the chat system message that frames a paste as "a personal memory of what one person has told
you" and that cuts Qwen3-1.7B's thinking. ``Mind(paste_ask=...)`` (`jepa.mind.system`) asks a chat call that shows a
paste's document view with no system message, the view's lines and then the message as the user's turn: "bare" that
alone, "note" with "Answer from the text above; if it does not say, say so." after the message.

Everything A50 measured is measured as A50 measured it, through `scripts/a50_window.py` (imported, not copied): the
same BABILong qa1 files, plan fields, relay chat verb's line (`a45_tools.load_line`), plain-Qwen3 arms, answer rule
v2 (`read_room`, fingerprint ``b4cde7f2d0ab``, its blind check the gate of every run), budgets and resumable loop.

**Rows** (``--mode plan``, CPU; ``docs/log/a50b-plan.json``): "dev", the first 25 indices of A50's sample (spent
rows, design data: their plan rows are A50's, copied); "fresh", the 39 indices the registration lists, which must be
exactly those in no registered length's sample or pilot of A50's plan and in no record of any A50 artefact
(`check_fresh`) -- the plan is refused otherwise. The same stories at every length, as in A50.

**Arms** (``--mode run``, GPU, one artefact an arm, rewritten after every row, ``--resume``):

  dev       each dev row's text pasted ONCE on a fresh memory (`a50_window.paste_row`), then the question asked
            both ways (`a50_window.ask_row` with ``paste_ask`` at "bare", then "note"), each with no history and a
            fresh self store; both replies kept and scored by rule v2, with A50's per-row diagnostics. ``same_view``
            records that both asks were shown the same recall and the same document.
  picked    the test's product: A50's product row (`a50_window.product_row`) with ``paste_ask`` at the value the
            committed dev score picked (`resolve_pick`, read at run time; refused without it).
  window, floor, ceiling
            A50's plain arms on the fresh rows (`a50_window.run_plain`), the window with A50's measured probe, not
            a new one: the window is the same 9,216 tokens, and a run whose window differs is said to (``window``
            beside ``a50_window``), and its bars are not read.

Every fresh-row arm needs the dev pick: "If neither qualifies, A50b stops before test", so a pick of none writes an
artefact that says so and runs nothing.

**The pick** (``--mode score --split dev``, CPU): of the values whose A42 dev abstain recall is >= 0.70 and accuracy
>= 0.95 (`scripts/eval_piles.py --row A50b`'s dev score, read as exact counts), the one with the higher BABILong dev
accuracy pooled over the four lengths, a tie to "note" (`pick_value`). Neither: ``pick.value`` None and A50b stops.
Beside it, A50's own arms on the same dev rows (floor, ceiling, window, product), re-read by rule v2.

**The bars** (``--mode score --split test``, CPU): A50's three (`a50_window.bars`) with the picked value in the
product's place, on the fresh rows: (1) at 16k and 64k picked - window >= +0.20 with the paired 95 % lower bound > 0;
(2) at 1k picked >= window - 0.10; (3) picked at 64k >= picked at 1k - 0.15, paired over the stories. Guards: A42's
test piles at accuracy >= 0.95 and abstain recall >= 0.70 (A42 v2's 0.967 and 0.733, from the non-thinking line,
beside it), and (c) the A1-A3 replay (``--mode guard``). Ships if all hold. Reported: the picked value's diagnosis
(`a50_diagnose`), its answer latency, and its decline rate with the line shown against A50's product's.

**Guard (c)** (``--mode guard``, CPU, numpy): every A1-A3 episode replayed as a conversation (A43's
`eval_answer_tells.guard_episode`) through a stub product on the chat verb's settings that have a CPU stand-in, with
``paste_ask`` off and at each value: 0 route, write, store, recall or prompt changes, and the comparison's own two
mutants caught.

    .venv/bin/python scripts/a50b.py --mode plan                                    # CPU (the reader's tokenizer)
    .venv/bin/python scripts/a50b.py --mode run --arm dev --json docs/log/a50b-dev-run.json --resume
    python3 scripts/a50b.py --mode score --split dev --runs docs/log/a50b-dev-run.json \\
        --piles docs/log/a50b-piles-dev.json --json docs/log/a50b-dev.json
    .venv/bin/python scripts/a50b.py --mode run --arm picked --json docs/log/a50b-run-picked.json --resume
    python3 scripts/a50b.py --mode score --split test --runs docs/log/a50b-run-{picked,window,floor,ceiling}.json \\
        --piles docs/log/a50b-piles-test.json --replay docs/log/a50b-replay.json --json docs/log/a50b.json
    python3 scripts/a50b.py --mode guard --json docs/log/a50b-replay.json
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import a50_diagnose as D  # noqa: E402  where a product row's answer was lost
import a50_window as W  # noqa: E402  A50's harness: rows, arms, rule v2, bars
import bench_general as BG  # noqa: E402  the bootstrap helpers

from jepa.benchmarks import babilong as B  # noqa: E402
from jepa.cliutil import csv_list, flatten  # noqa: E402
from jepa.mind.system import (PASTE_ASK_BARE, PASTE_ASK_NOTE, PASTE_DOCUMENT, PASTE_NOTE_TEXT,  # noqa: E402
                              paste_ask_setting)

P = W.P
ROW = "A50b"
VALUES = (PASTE_ASK_BARE, PASTE_ASK_NOTE)
# The registered tie-break: equal BABILong dev accuracy goes to the value that says what it is asked.
TIE = PASTE_ASK_NOTE
DEV, PICKED = "dev", "picked"
ARMS = (DEV, PICKED, W.WINDOW, W.FLOOR, W.CEILING)
TEST_ARMS = (PICKED, W.WINDOW, W.FLOOR, W.CEILING)
# Which plan rows each arm asks.
KINDS = {DEV: "dev", PICKED: "fresh", W.WINDOW: "fresh", W.FLOOR: "fresh", W.CEILING: "fresh"}
N_DEV = 25
# The registration's fresh rows: BABILong qa1's indices that A50 never asked, in no registered length's sample or
# pilot, verified there against docs/log/a50-plan.json and here by `check_fresh`.
FRESH = (2, 4, 6, 7, 8, 10, 11, 14, 15, 16, 19, 21, 24, 29, 31, 34, 37, 41, 43, 44, 47, 48, 52, 54, 57, 59, 66, 67,
         70, 76, 78, 81, 83, 84, 87, 88, 91, 94, 99)
# A value qualifies on A42's dev piles at these, and the picked value is guarded at them on A42's test piles.
QUALIFY = {"accuracy": Fraction(95, 100), "abstain_recall": Fraction(70, 100)}
GUARD = QUALIFY
PICK_RULE = ("of the values whose A42 dev abstain recall is >= 0.70 and accuracy >= 0.95, the one with the higher "
             "BABILong dev accuracy pooled over the four lengths, ties to 'note'; if neither qualifies, A50b stops "
             "before test")
# Answer rule v2's fingerprint as A50's gate checked it: A50b reads every reply by the same rule.
RULE_V2 = "b4cde7f2d0ab"
A50_PLAN = "docs/log/a50-plan.json"
A50_WINDOW = "docs/log/a50-run-window.json"
A50_RUNS = tuple(f"docs/log/a50-run-{arm}.json" for arm in W.ARMS)
A50_ASKED = tuple(f"docs/log/a50-pilot-{arm}.json" for arm in W.ARMS) + A50_RUNS
PLAN = "docs/log/a50b-plan.json"
DEV_SCORE = "docs/log/a50b-dev.json"
# A42 v2's committed scores, read for the line it measured (thinking off) beside A50b's piles.
A42V2 = {"dev": "docs/log/a42v2-dev.json", "test": "docs/log/a42v2.json"}
RESUME_KEYS = ("row", "arm", "rows", "plan_sha256", "seed", "checkpoint", "worth", "prompts", "think_budget",
               "answer_tokens", "values", "note_text", "pick_value", "rule_sha256")
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:8.1f}s] {message}", flush=True)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------------------------
# plan (CPU)
# --------------------------------------------------------------------------------------------------------------

def a50_asked(paths) -> tuple[set, list[dict]]:
    """Every ``(length, idx)`` a record of A50's artefacts asked, whatever its status, and each file's record."""
    asked, files = set(), []
    for p in paths:
        got = W.read_json(p)
        keys = {(str(r["length"]), int(r["idx"])) for r in got["records"]}
        asked |= keys
        files.append({"path": str(p), "sha256": sha256_file(p), "arm": got["header"].get("arm"),
                      "rows": got["header"].get("rows"), "records": len(got["records"])})
    return asked, files


def unasked(a50_plan: dict, lengths) -> list[int]:
    """The indices in no sample or pilot of ``lengths`` in A50's plan: the registration's fresh rows."""
    n = {int(a50_plan["header"]["files"][L]["rows"]) for L in lengths}
    if len(n) != 1:
        raise SystemExit(f"A50's lengths hold different numbers of rows ({n}): one set of stories cannot serve them all")
    taken = set(a50_plan["header"]["sample"]) | {int(r["idx"]) for L in lengths for r in a50_plan["lengths"][L]["pilot"]}
    return [i for i in range(n.pop()) if i not in taken]


def check_fresh(fresh, a50_plan: dict, asked: set, lengths) -> dict:
    """Refuse ``fresh`` unless it is the registration's set exactly -- the indices in no registered length's sample
    or pilot of A50's plan -- and no record of any A50 artefact asked one of them at any length. A plan's pilot at a
    length A50 never ran (128k's) is recorded beside, since no reply ever saw it."""
    fresh = [int(i) for i in fresh]
    derived = unasked(a50_plan, lengths)
    if fresh != derived:
        raise SystemExit(f"the fresh rows are not the ones A50's plan leaves unasked at {list(lengths)}: given "
                         f"{len(fresh)}, the plan leaves {len(derived)}; in the given only "
                         f"{sorted(set(fresh) - set(derived))}, in the plan's only {sorted(set(derived) - set(fresh))}")
    hit = sorted((L, i) for L, i in asked if i in set(fresh))
    if hit:
        raise SystemExit(f"A50 asked {len(hit)} of the fresh rows ({hit[:6]}...): they are spent, not fresh")
    others = {L: sorted(int(r["idx"]) for r in block["pilot"] if int(r["idx"]) in set(fresh))
              for L, block in a50_plan["lengths"].items() if L not in lengths}
    return {"n": len(fresh), "disjoint_from_plan": True, "disjoint_from_records": True,
            "in_unrun_pilots": {L: v for L, v in others.items() if v}}


def plan(args) -> dict:
    """``docs/log/a50b-plan.json``: the dev rows (A50's plan rows, copied) and the fresh rows (planned as A50 plans
    a row, `a50_window.plan_row`, from the same files and the same pinned tokenizer), at every registered length."""
    a50 = W.read_json(args.a50_plan)
    lengths = list(W.REGISTERED)
    asked, sources = a50_asked(args.asked_from)
    fresh = check_fresh(FRESH, a50, asked, lengths)
    sample = [int(i) for i in a50["header"]["sample"]]
    if sample != sorted(sample):
        raise SystemExit("A50's sample is not in index order, and 'the first 25 of its sample, by index' needs it")
    dev = sample[:N_DEV]
    count, tokenizer = W.plan_tokenizer()
    if tokenizer != a50["header"]["tokenizer"]:
        raise SystemExit(f"the tokenizer is not A50's: {tokenizer} against {a50['header']['tokenizer']}")
    root = Path(args.data_root)
    out = {"header": {"row": ROW, "seed": a50["header"]["seed"], "lengths": lengths, "registered": list(W.REGISTERED),
                      "a50_plan": {"path": str(args.a50_plan), "sha256": sha256_file(args.a50_plan)},
                      "asked_from": sources, "dev": dev, "fresh": list(FRESH), "fresh_check": fresh,
                      "tokenizer": tokenizer, "entry_bytes": W.ENTRY_BYTES, "persons": list(W.PERSONS),
                      "rooms": list(W.ROOMS), "source": B.BABILONG_URL, "files": {},
                      "selection": "dev: the first 25 of A50's sample, by index (A50's plan rows, copied); fresh: the "
                                   "registration's 39 indices, in no registered length's sample or pilot of A50's "
                                   "plan and in no record of any A50 artefact, the same indices at every length"},
           "lengths": {}}
    for L in lengths:
        path = B.fetch(L, root)
        sha = sha256_file(path)
        if sha != a50["header"]["files"][L]["sha256"]:
            raise SystemExit(f"{L}: this machine's file is not the one A50 planned on (sha256 {sha[:12]})")
        rows = B.load(L, root)
        out["header"]["files"][L] = {"sha256": sha, "rows": len(rows)}
        dev_rows = a50["lengths"][L]["sample"][:N_DEV]
        if [int(r["idx"]) for r in dev_rows] != dev:
            raise SystemExit(f"{L}: A50's plan rows are not its sample's first {N_DEV}")
        fresh_rows = [W.plan_row(rows[i], i, n) for i, n in zip(FRESH, count([rows[i].input for i in FRESH]))]
        out["lengths"][L] = {"dev": dev_rows, "fresh": fresh_rows,
                             "summary": {kind: {"tokens": W._spread(r["tokens"] for r in got),
                                                "units": W._spread(r["units"] for r in got),
                                                "support_at": W._spread(r["support_at"] for r in got)}
                                         for kind, got in (("dev", dev_rows), ("fresh", fresh_rows))}}
        say(f"{L}: fresh tokens median {out['lengths'][L]['summary']['fresh']['tokens']['median']:.0f}, paste entries "
            f"max {out['lengths'][L]['summary']['fresh']['units']['max']:.0f}")
    out["header"]["aligned"] = all(len({out["lengths"][L][kind][j]["facts_sha256"] for L in lengths}) == 1
                                   for kind in ("dev", "fresh") for j in range(len(out["lengths"][lengths[0]][kind])))
    if not out["header"]["aligned"]:
        say("WARNING: an index does not hold the same facts at every length; the flatness bar compares different stories")
    return out


# --------------------------------------------------------------------------------------------------------------
# run (GPU)
# --------------------------------------------------------------------------------------------------------------

def resolve_pick(path) -> dict:
    """The value A50b's committed dev score picked, read at run time. Refused when there is no such score or it made
    no pick (an incomplete dev run or piles score: test cannot start). ``value`` None with ``stop`` True when it
    picked none -- neither value qualified -- which stops A50b before test."""
    p = Path(str(path)) if path else None
    if p is None or not p.is_file():
        raise SystemExit(f"A50b's test runs on the dev score's pick, and there is none at {path}: configs/a50b-dev.json "
                         f"writes {DEV_SCORE}")
    got = W.read_json(p)
    if got.get("row") != ROW or got.get("split") != "dev":
        raise SystemExit(f"{path} is not A50b's dev score")
    pick = got.get("pick")
    if not isinstance(pick, dict):
        raise SystemExit(f"{path} made no pick ({got.get('pick_why')}): test cannot start")
    value = pick.get("value")
    if (value is None) != bool(pick.get("stop")) or (value is not None and value not in VALUES):
        raise SystemExit(f"{path}: its pick {pick} is neither a value of {VALUES} nor a stop")
    return {"value": value, "arm": value, "stop": value is None, "why": pick.get("why"), "from": str(path),
            "sha256": sha256_file(p), "piles_sha256": list(got.get("piles_sha256") or [])}


@contextlib.contextmanager
def asking(mind, value: str | None):
    """``mind.paste_ask`` at ``value`` for the length of the block, by `paste_ask_setting`'s rule, and put back
    after. The constructor refuses it beside tools and clarify; a setting made on a loaded Mind is held to that here."""
    if value is not None and (getattr(mind, "tools", None) is not None or getattr(mind, "clarify", False)):
        raise SystemExit("paste_ask runs without tools and clarify, and this line has one of them")
    saved = getattr(mind, "paste_ask", None)
    mind.paste_ask = paste_ask_setting(value, mind.paste_mode)
    try:
        yield
    finally:
        mind.paste_ask = saved


def fresh_self(mind) -> None:
    """A fresh self store, the old one closed first: each dev ask meets the self store A50's one ask met, empty, and
    not the reply the other value just wrote."""
    said = getattr(mind, "said", None)
    if said is not None:
        said.close()
        mind.said = mind._new_said()


def dev_row(mind, text: str, info: dict, *, scratch=None, tier: str = "ram", stream: bool = True) -> dict:
    """One dev row: the text pasted once on a fresh memory (`a50_window.paste_row`: its stores, the memory file),
    then the question asked at each value (`a50_window.ask_row`), each with no history and a fresh self store, and
    each reply scored by rule v2. Recall reads similarity alone, and nothing sleeps between the two asks, so both
    meet the same recall and the same document; ``same_view`` records that they did."""
    rec, kept = W.paste_row(mind, text, info, scratch=scratch, tier=tier)
    asks = {}
    for value in VALUES:
        fresh_self(mind)
        with asking(mind, value):
            got = W.ask_row(mind, info, kept, stream=stream)
        asks[value] = {**got, **W.scored(got["reply"], info["person"], info["target"])}
    views = [{k: a["turn"][k] for k in ("recalled", "documents")} for a in asks.values()]
    rec["asks"] = asks
    rec["same_view"] = all(v == views[0] for v in views)
    rec["process"] = {"before": kept["before"], "peak_reset": kept["peak_reset"], "after": W.process_memory()}
    return rec


def a50_window_header(path) -> dict:
    """A50's measured window and its probe, which A50b's window arm reuses (the registration: "the same window
    measurement"), with where they came from."""
    head = W.read_json(path)["header"]
    if not (head.get("probe") or {}).get("context_limit") or not head.get("window"):
        raise SystemExit(f"{path} holds no measured window")
    return {"path": str(path), "sha256": sha256_file(path), "probe": head["probe"], "window": head["window"],
            "think_budget": head.get("think_budget"), "answer_tokens": head.get("answer_tokens")}


def run(args) -> dict:
    arm = args.arm
    kind = KINDS[arm]
    plan_obj = W.read_json(args.plan)
    if plan_obj["header"].get("row") != ROW:
        raise SystemExit(f"{args.plan} is not A50b's plan (--mode plan writes {PLAN})")
    lengths = args.lengths or list(W.REGISTERED)
    rows = W.plan_rows(plan_obj, kind, lengths)
    if args.limit:
        rows = [(L, r) for L in lengths for r in [r for LL, r in rows if LL == L][:args.limit]]
    rule = W.rule_fingerprint()
    if not rule.startswith(RULE_V2):
        raise SystemExit(f"the answer rule is not v2 ({rule[:12]}, registered {RULE_V2}): A50b reads by A50's rule")
    gate = W.label_gate(args.label_check)
    pick = resolve_pick(args.pick_from) if kind == "fresh" else None
    values = VALUES if arm == DEV else (pick["value"],) if arm == PICKED and pick["value"] else None
    head = {"row": ROW, "arm": arm, "rows": kind, "plan": args.plan, "limit": args.limit,
            "plan_sha256": sha256_file(args.plan), "seed": args.seed, "checkpoint": args.checkpoint,
            "worth": args.worth, "prompts": W.PROMPTS if arm in W.PLAIN_ARMS else None,
            "think_budget": P.THINK_BUDGET_TOKENS, "answer_tokens": P.BASE_MAX_NEW_TOKENS, "rule_sha256": rule,
            "label_check": gate, "entry_bytes": W.ENTRY_BYTES,
            "values": None if values is None else list(values),
            "note_text": None if values is None else PASTE_NOTE_TEXT,
            "pick": pick, "pick_value": None if pick is None else pick["value"]}
    state = {"header": head, "records": []}
    if pick is not None and pick["value"] is None:
        if Path(args.json).is_file() and W.read_json(args.json).get("records"):
            raise SystemExit(f"{args.json} holds rows asked on an earlier pick, and the dev score now picks none: "
                             "the dev score has changed since the test began")
        head["stopped"] = f"the dev score picked no value ({pick['why']}): A50b stops before test"
        W.write_json(args.json, state)
        say(head["stopped"])
        return state
    if args.resume and Path(args.json).is_file():
        old = W.read_json(args.json)
        moved = [k for k in RESUME_KEYS if old["header"].get(k) != head.get(k)]
        if moved:
            raise SystemExit(f"--resume refused: {', '.join(moved)} changed since {args.json} was written")
        state["records"] = W.resume_records(old["records"], retry=args.retry)
        for key in ("probe", "window", "a50_window", "line", "controls", "thresholds_from"):
            if key in old["header"]:
                head[key] = old["header"][key]
    finished = {(r["length"], r["idx"]) for r in state["records"] if r.get("status") in W.FINISHED}
    todo = [(L, r) for L, r in rows if (L, r["idx"]) not in finished]
    say(f"{arm} on the {kind} rows at {lengths}: {len(rows)} rows, {len(rows) - len(todo)} finished, {len(todo)} to run")
    W.write_json(args.json, state)
    if not todo:
        return state
    texts = W.row_texts(todo, args.data_root)
    if arm in W.PLAIN_ARMS:
        if arm == W.WINDOW:
            a50 = a50_window_header(args.a50_window)
            if (a50["think_budget"], a50["answer_tokens"]) != (P.THINK_BUDGET_TOKENS, P.BASE_MAX_NEW_TOKENS):
                raise SystemExit(f"A50's window was measured beside a generation of {a50['think_budget']} + "
                                 f"{a50['answer_tokens']} tokens, and this one is {P.THINK_BUDGET_TOKENS} + "
                                 f"{P.BASE_MAX_NEW_TOKENS}")
            head["a50_window"] = {k: a50[k] for k in ("path", "sha256", "window")}
            # `run_plain` probes only when the header has no probe: A50's is the measurement, not a new one.
            head.setdefault("probe", a50["probe"])
        W.run_plain(args, state, todo, texts)
        if arm == W.WINDOW and head.get("window") != head["a50_window"]["window"]:
            say(f"WARNING: the window here is {head.get('window')}, A50's {head['a50_window']['window']}: the score "
                "reads no bar off it")
    else:
        run_product(args, state, todo, texts, values)
    return state


def run_product(args, state: dict, todo, texts: dict, values: tuple) -> None:
    """The dev arm or the picked arm on the verb's line (`a45_tools.load_line`), inside its settings
    (`bench_product.arm_settings`), as A50's product arm runs (`a50_window.run_product`): each row's memory on the
    tier its paste fits (`a50_window.paste_tier`), skipped when even the encoded paste cannot fit."""
    import a45_tools as A45

    arm, head = args.arm, state["header"]
    mind, _verb, spec, line = A45.load_line(args)
    if mind.paste_mode != PASTE_DOCUMENT:
        raise SystemExit(f"the verb's line keeps a paste as {mind.paste_mode!r}; A50b is registered on 'document'")
    if "line" in head and head["line"]["verb"]["argv"] != line["verb"]["argv"]:
        raise SystemExit(f"--resume refused: the relay chat verb has moved since {args.json} was written")
    head["line"] = line
    with P.arm_settings(mind, spec):
        def do_row(length: str, row: dict) -> dict:
            # The last row's memory is let go before the RAM is read, or a 64k row would be judged beside it.
            W.fresh_memory(mind)
            gc.collect()
            tier, need = W.paste_tier(row["units"], W.available_ram())
            if tier is None:
                return {"status": "skipped", "why": f"ram: even the encoded paste does not fit ({need})", "ram": need}
            text = texts[(length, row["idx"])]
            if arm == DEV:
                rec = dev_row(mind, text, row, scratch=args.scratch, tier=tier)
            else:
                with asking(mind, values[0]):
                    rec = W.product_row(mind, text, row, stream=True, scratch=args.scratch, tier=tier)
                rec.update({"value": values[0], **W.scored(rec["reply"], row["person"], row["target"])})
            rec["ram"] = need
            return rec

        W.run_rows(state, todo, do_row, lambda s: W.write_json(args.json, s), label=arm)


# --------------------------------------------------------------------------------------------------------------
# score (CPU)
# --------------------------------------------------------------------------------------------------------------

def done_rows(run_obj: dict, lengths) -> dict:
    """``{(length, idx): record}`` of a run's done rows at ``lengths``."""
    return {(r["length"], int(r["idx"])): r for r in run_obj["records"]
            if r.get("status") == "done" and r["length"] in lengths}


def coverage(run_obj: dict | None, plan_obj: dict, kind: str, lengths) -> dict:
    """Whether a run finished every row the plan asks of ``kind`` at ``lengths``, by status: a pick and a bar are read
    only off runs that did (``complete``)."""
    if run_obj is None:
        return {"complete": False, "statuses": {}, "missing": None}
    have = {(r["length"], int(r["idx"])): r.get("status") for r in run_obj["records"]}
    planned = [(L, int(r["idx"])) for L in lengths for r in plan_obj["lengths"][L][kind]]
    missing = [k for k in planned if have.get(k) not in W.FINISHED]
    statuses: dict = {}
    for k in planned:
        statuses.setdefault(k[0], {}).setdefault(str(have.get(k)), 0)
        statuses[k[0]][str(have.get(k))] += 1
    limited = bool(run_obj["header"].get("limit"))
    return {"complete": not missing and not limited, "statuses": statuses, "missing": [list(k) for k in missing[:20]],
            "n_missing": len(missing)}


def rates(correct: dict, lengths, *, boot: int, seed: int) -> dict:
    """Accuracy per length and pooled over ``lengths`` (``correct``: ``{(length, idx): 0 or 1}``), each with its
    95 % bootstrap interval over rows, and the exact counts the pick compares."""
    out = {L: BG.bootstrap_mean([v for (LL, _), v in sorted(correct.items()) if LL == L], n_boot=boot, seed=seed)
           for L in lengths}
    pooled = [v for (L, _), v in sorted(correct.items()) if L in lengths]
    out["pooled"] = {**BG.bootstrap_mean(pooled, n_boot=boot, seed=seed), "correct": int(sum(pooled))}
    return out


def paired_on(x: dict, y: dict, *, boot: int, seed: int) -> dict | None:
    """``x - y`` over the rows both hold, paired (`bench_general.paired_bootstrap`)."""
    common = sorted(set(x) & set(y))
    if not common:
        return None
    return BG.paired_bootstrap([x[k] for k in common], [y[k] for k in common], n_boot=boot, seed=seed)


def rescored(records: dict, reply_of=lambda r: r.get("reply", "")) -> dict:
    """``{key: correct}``, every reply read again by the rule as it stands (v2, which every run checked)."""
    return {k: W.scored(reply_of(r), r["person"], r["target"])["correct"] for k, r in records.items()}


def a42_numbers(piles: dict, arm: str) -> dict | None:
    """One value's A42 numbers from `scripts/eval_piles.py --row A50b`'s score: pooled and per cell with their
    intervals, and the exact counts the pick and the guard read."""
    block = (piles.get("arms") or {}).get(arm)
    counts = (piles.get("counts") or {}).get(arm)
    if not block or not counts:
        return None
    acc = Fraction(counts["correct"], counts["answerable"]) if counts["answerable"] else None
    abstain = Fraction(counts["abstained"], counts["unanswerable"]) if counts["unanswerable"] else None
    return {"accuracy": None if acc is None else float(acc), "abstain_recall": None if abstain is None else float(abstain),
            "counts": counts, "by_cell": {"accuracy": block["accuracy"], "abstain_recall": block["abstain_recall"]},
            "exact": {"accuracy": acc, "abstain_recall": abstain}}


def qualifies(numbers: dict | None, bars: dict = QUALIFY) -> bool | None:
    """Whether a value's A42 numbers clear both bars, read exactly; None when they are not there."""
    if not numbers or None in numbers["exact"].values():
        return None
    return bool(numbers["exact"]["accuracy"] >= bars["accuracy"] and numbers["exact"]["abstain_recall"]
                >= bars["abstain_recall"])


def pick_value(piles: dict, babilong: dict) -> dict:
    """The registered pick: of the values that qualify on A42's dev piles (``piles``, each `a42_numbers`), the one
    with the higher BABILong dev accuracy pooled over the four lengths (``babilong``: exact fractions), a tie to
    `TIE`; neither qualifies, ``value`` None and ``stop`` True."""
    ok = {v: qualifies(piles.get(v)) for v in VALUES}
    passing = [v for v in VALUES if ok[v]]
    out = {"rule": PICK_RULE, "qualifies": ok, "babilong_pooled": {v: float(babilong[v]) for v in VALUES}}
    if not passing:
        return {**out, "value": None, "stop": True,
                "why": "neither value holds A42 dev accuracy >= 0.95 and abstain recall >= 0.70"}
    best = max(passing, key=lambda v: (babilong[v], v == TIE))
    tied = len(passing) == 2 and babilong[VALUES[0]] == babilong[VALUES[1]]
    return {**out, "value": best, "stop": False,
            "why": ("both qualify and tie on BABILong dev: the tie goes to 'note'" if tied else
                    "the only value that qualifies" if len(passing) == 1 else
                    "both qualify: the higher BABILong dev accuracy pooled")}


def stage_cells(records: list[dict], references: list[dict]) -> dict:
    """`a50_diagnose.diagnose` on product-shaped records (each with ``paste``, ``turn``, ``reply``), beside the
    reference runs given (window, ceiling). The diagnosis reads product arms by A50's name for them."""
    return D.diagnose([{"header": {"arm": W.PRODUCT}, "records": records}, *references])


def declines_shown(cells: dict) -> dict:
    """Per length and pooled: of the rows whose supporting line was stored and shown, how many replies declined."""
    out, shown_all, declined_all = {}, 0, 0
    for L, c in cells.items():
        shown = c["n"] - c["not_stored"] - c["not_shown"]
        out[L] = {"shown": shown, "declined": c["shown_declined"], "rate": c["shown_declined"] / shown if shown else None}
        shown_all, declined_all = shown_all + shown, declined_all + c["shown_declined"]
    out["pooled"] = {"shown": shown_all, "declined": declined_all,
                     "rate": declined_all / shown_all if shown_all else None}
    return out


def reference_runs(paths, lengths, keep: set) -> dict:
    """A50's own runs, kept to the rows in ``keep`` (``(length, idx)``): ``{arm: run}``."""
    out = {}
    for p in paths:
        got = W.read_json(p)
        out[got["header"]["arm"]] = {"header": {**got["header"], "path": str(p), "sha256": sha256_file(p)},
                                     "records": [r for r in got["records"]
                                                 if (r.get("length"), int(r.get("idx", -1))) in keep
                                                 and r.get("length") in lengths]}
    return out


def a42v2_reference(path) -> dict | None:
    """A42 v2's committed score on the same piles, from the non-thinking line: the document arm (what shipped), the
    floor (the questions alone) and the ceiling (the block in the window), pooled -- the floor and the ceiling
    A50b's piles numbers are read beside."""
    if not path or not Path(path).is_file():
        return None
    got = W.read_json(path)

    def pooled(arm: str) -> dict | None:
        block = (got.get("arms") or {}).get(arm)
        if not block:
            return None
        return {"accuracy": block["accuracy"]["pooled"]["value"],
                "abstain_recall": block["abstain_recall"]["pooled"]["value"]}

    return {"path": str(path), "sha256": sha256_file(path), "line": "A42 v2's, thinking off (2026-10-03)",
            "document": pooled("document"), "floor": pooled("floor"), "ceiling": pooled("ceiling")}


def read_piles(path, split: str) -> dict:
    piles = W.read_json(path)
    if piles.get("row") != ROW or piles.get("split") != split:
        raise SystemExit(f"{path} is not scripts/eval_piles.py --row A50b's {split} score")
    return piles


def score_dev(args) -> dict:
    """The dev score: both values on BABILong's dev rows per length and pooled, A42's dev piles beside them, and the
    registered pick (`pick_value`) when the dev run and the piles' dev score are both complete. A50's arms on the
    same rows are beside them: the floor and the ceiling, the window and the shipped product."""
    plan_obj = W.read_json(args.plan)
    lengths = list(W.REGISTERED)
    runs = [W.read_json(p) for p in args.runs]
    devs = [r for r in runs if r["header"].get("row") == ROW and r["header"].get("arm") == DEV]
    if len(devs) != 1:
        raise SystemExit(f"--split dev reads one A50b dev run, and --runs holds {len(devs)}")
    run_obj, path = devs[0], args.runs[runs.index(devs[0])]
    piles = read_piles(args.piles, "dev")
    rule = W.rule_fingerprint()
    rows = done_rows(run_obj, lengths)
    correct = {v: rescored(rows, lambda r, v=v: r["asks"][v]["reply"]) for v in VALUES}
    babilong, by_value, diagnosis, asked, latency = {}, {}, {}, {}, {}
    for value in VALUES:
        by_value[value] = rates(correct[value], lengths, boot=args.boot, seed=args.seed)
        n = by_value[value]["pooled"]["n"]
        babilong[value] = Fraction(by_value[value]["pooled"]["correct"], n) if n else Fraction(0)
        shaped = [{"status": "done", "length": L, "person": r["person"], "target": r["target"],
                   "reply": r["asks"][value]["reply"], "paste": r["paste"], "turn": r["asks"][value]["turn"]}
                  for (L, _), r in sorted(rows.items())]
        diagnosis[value] = stage_cells(shaped, [])["arms"].get(W.PRODUCT, {})
        asked[value] = {L: sum(bool(r["asks"][value]["turn"].get("asked")) for (LL, _), r in rows.items() if LL == L)
                        for L in lengths}
        latency[value] = {L: W._median(r["asks"][value]["turn"]["seconds"] for (LL, _), r in rows.items() if LL == L)
                          for L in lengths}
    note, bare = correct[PASTE_ASK_NOTE], correct[PASTE_ASK_BARE]
    paired = {L: paired_on({k: v for k, v in note.items() if k[0] == L}, {k: v for k, v in bare.items() if k[0] == L},
                           boot=args.boot, seed=args.seed) for L in lengths}
    paired["pooled"] = paired_on(note, bare, boot=args.boot, seed=args.seed)
    keep = {(L, int(r["idx"])) for L in lengths for r in plan_obj["lengths"][L]["dev"]}
    refs = reference_runs(args.a50_runs, lengths, keep)
    references = {arm: rates(rescored({(r["length"], int(r["idx"])): r for r in got["records"]
                                       if r.get("status") == "done"}), lengths, boot=args.boot, seed=args.seed)
                  for arm, got in refs.items()}
    a50_cells = D.diagnose(list(refs.values()))["arms"].get(W.PRODUCT, {})
    numbers = {v: a42_numbers(piles, v) for v in VALUES}
    cov = coverage(run_obj, plan_obj, "dev", lengths)
    complete = bool(cov["complete"] and piles.get("complete") and all(numbers.values()))
    out = {"row": ROW, "split": "dev", "rule_sha256": rule,
           "rule_same_as_run": run_obj["header"].get("rule_sha256") == rule,
           "plan_sha256": sha256_file(args.plan), "run": {"path": str(path), "sha256": sha256_file(path)},
           "piles": {"path": str(args.piles), "sha256": sha256_file(args.piles), "complete": piles.get("complete")},
           "piles_sha256": sorted({h.get("piles_sha256") for h in piles.get("headers") or [] if h.get("piles_sha256")}),
           "seed": args.seed, "boot": args.boot, "lengths": lengths, "values": list(VALUES), "note_text": PASTE_NOTE_TEXT,
           "babilong": by_value, "babilong_note_minus_bare": paired,
           "a42_dev": {v: None if n is None else {k: n[k] for k in ("accuracy", "abstain_recall", "counts", "by_cell")}
                       for v, n in numbers.items()},
           "qualify_at": {k: float(v) for k, v in QUALIFY.items()},
           "references": {"a50_same_rows": references, "a50_runs": [{k: g["header"][k] for k in ("path", "sha256", "arm")}
                                                                   for g in refs.values()],
                          "a42v2": a42v2_reference(args.a42v2_dev)},
           "diagnosis": diagnosis, "declines_when_shown": {v: declines_shown(c) for v, c in diagnosis.items()},
           "declines_when_shown_a50_product": declines_shown(a50_cells),
           "controls": {"same_view": {"rows": len(rows), "same": sum(bool(r.get("same_view")) for r in rows.values())},
                        "asked": asked},
           "answer_seconds_median": latency, "coverage": cov, "complete": complete}
    if complete:
        out["pick"] = pick_value(numbers, babilong)
    else:
        out["pick"] = None
        out["pick_why"] = ("the dev run or the piles' dev score did not cover every dev row and pile in both values, "
                           "so no pick is the registered one")
    return out


def score_test(args) -> dict:
    """The test score: the picked value, the window, the floor and the ceiling on the fresh rows; A50's bars with the
    picked value in the product's place (`a50_window.bars`, as fields); the guards; and the reported columns. A pick
    of none writes that A50b stopped before test."""
    pick = resolve_pick(args.pick_from)
    if pick["value"] is None:
        return {"row": ROW, "split": "test", "pick_from": pick, "stopped": pick["why"],
                "verdict": {"ships": False, "why": "A50b stopped before test: the dev score picked no value"}}
    plan_obj = W.read_json(args.plan)
    lengths = list(W.REGISTERED)
    runs = {}
    for p in args.runs:
        got = W.read_json(p)
        head = got["header"]
        if head.get("row") != ROW or head.get("rows") != "fresh" or head.get("arm") not in TEST_ARMS:
            raise SystemExit(f"{p}: --split test reads A50b's fresh-row runs (picked, window, floor, ceiling)")
        if head.get("pick_value") != pick["value"]:
            raise SystemExit(f"{p} ran with the pick {head.get('pick_value')!r}, and the dev score picked "
                             f"{pick['value']!r}")
        runs[head["arm"]] = {**got, "path": str(p)}
    rule = W.rule_fingerprint()
    rows = {arm: done_rows(got, lengths) for arm, got in runs.items()}
    correct = {arm: rescored(got) for arm, got in rows.items()}
    acc = {arm: rates(c, lengths, boot=args.boot, seed=args.seed) for arm, c in correct.items()}

    def at(arm: str, L: str) -> dict:
        return {k[1]: v for k, v in (correct.get(arm) or {}).items() if k[0] == L}

    pairs = {L: {f"{a}-{b}": paired_on(at(a, L), at(b, L), boot=args.boot, seed=args.seed)
                 for a, b in ((PICKED, W.WINDOW), (PICKED, W.CEILING), (PICKED, W.FLOOR), (W.WINDOW, W.FLOOR),
                              (W.CEILING, W.FLOOR))} for L in lengths}
    window_head = (runs.get(W.WINDOW) or {}).get("header") or {}
    window = window_head.get("window")
    same_window = bool(window) and window == (window_head.get("a50_window") or {}).get("window")
    cut_rows = {L: [bool(r["window"]["cut"]) for (LL, _), r in rows.get(W.WINDOW, {}).items() if LL == L]
                for L in lengths}
    view = {"lengths": {L: {"sample": plan_obj["lengths"][L]["fresh"]} for L in lengths}}
    past = W.past_window(view, lengths, (window or {}).get("window_tokens"), cut_rows)
    flat = paired_on(at(PICKED, W.FLAT_TO), at(PICKED, W.FLAT_FROM), boot=args.boot, seed=args.seed)
    bars = W.bars({L: {f"{W.PRODUCT}-{W.WINDOW}": (pairs[L] or {}).get(f"{PICKED}-{W.WINDOW}")} for L in lengths},
                  past, flat)
    bars["beside"] = {L: {arm: (acc.get(arm) or {}).get(L) for arm in TEST_ARMS} for L in lengths}
    piles = read_piles(args.piles, "test")
    numbers = a42_numbers(piles, pick["value"])
    holds = qualifies(numbers, GUARD)
    guard_a42 = {"value": pick["value"], "at": {k: float(v) for k, v in GUARD.items()},
                 "numbers": None if numbers is None else {k: numbers[k] for k in ("accuracy", "abstain_recall", "counts",
                                                                                   "by_cell")},
                 "complete": piles.get("complete"),
                 "holds": None if holds is None else bool(holds and piles.get("complete")),
                 "a42v2_beside": a42v2_reference(args.a42v2_test),
                 "piles": {"path": str(args.piles), "sha256": sha256_file(args.piles)}}
    replay = W.read_json(args.replay) if args.replay and Path(args.replay).is_file() else None
    guard_c = {"path": args.replay, "ok": None if replay is None else bool(replay.get("ok")),
               "scope": None if replay is None else replay.get("scope"),
               "sha256": None if replay is None else sha256_file(args.replay)}
    covered = {arm: coverage(runs.get(arm), plan_obj, "fresh", lengths) for arm in TEST_ARMS}
    picked = [r for (L, _), r in sorted(rows.get(PICKED, {}).items())]
    refs = [{"header": {"arm": arm}, "records": list(rows[arm].values())} for arm in (W.WINDOW, W.CEILING) if arm in rows]
    cells = stage_cells(picked, refs)
    a50_product = W.read_json(args.a50_product)
    a50_cells = D.diagnose([a50_product])["arms"].get(W.PRODUCT, {})
    columns = {L: W.product_columns([r for r in picked if r["length"] == L]) for L in lengths
               if any(r["length"] == L for r in picked)}
    complete = all(c["complete"] for c in covered.values())
    ships = bool(bars["all_hold"] and guard_a42["holds"] and guard_c["ok"] and same_window and complete
                 and past.get("16k") and past.get("64k"))
    return {"row": ROW, "split": "test", "rule_sha256": rule,
            "rule_same_as_runs": all(g["header"].get("rule_sha256") == rule for g in runs.values()),
            "plan_sha256": sha256_file(args.plan), "pick_from": pick, "value": pick["value"],
            "runs": [{"path": g["path"], "arm": arm, "records": len(g["records"])} for arm, g in runs.items()],
            "seed": args.seed, "boot": args.boot, "lengths": lengths, "accuracy": acc, "paired": pairs,
            "window": window, "a50_window": window_head.get("a50_window"), "same_window_as_a50": same_window,
            "past_window": {L: past.get(L) for L in lengths}, "flat_paired": flat, "bars": bars,
            "bars_registered": W.BARS, "guard_a42": guard_a42, "guard_c": guard_c, "coverage": covered,
            "diagnosis": cells, "declines_when_shown": declines_shown(cells["arms"].get(W.PRODUCT, {})),
            "declines_when_shown_a50_product": declines_shown(a50_cells), "columns": columns,
            "verdict": {"ships": ships, "bars": bars["all_hold"], "guard_a42": guard_a42["holds"],
                        "guard_c": guard_c["ok"], "same_window_as_a50": same_window, "complete": complete,
                        "past_window_as_registered": bool(past.get("16k") and past.get("64k")),
                        "why": "ships into the chat verb if bars 1-3 and both guards hold; otherwise the shipped line "
                               "is unchanged"},
            "chance": round(1 / len(W.ROOMS), 4)}


def _fmt(block) -> str:
    if not block or block.get("value") is None:
        return "-"
    return f"{block['value']:.3f} [{block['lo']:.3f}, {block['hi']:.3f}]"


def md_dev(out: dict) -> str:
    L = out["lengths"]
    lines = ["# A50b dev: the question about a paste asked as a reading task (design data, no bar read)", "",
             f"Rows: the first 25 of A50's sample at each length; complete {out['complete']}.", "",
             "| BABILong dev | " + " | ".join(L) + " | pooled |", "|---|" + "---|" * (len(L) + 1)]
    for value in out["values"]:
        got = out["babilong"][value]
        lines.append(f"| {value} | " + " | ".join(_fmt(got.get(x)) for x in L) + f" | {_fmt(got['pooled'])} |")
    for arm, got in out["references"]["a50_same_rows"].items():
        lines.append(f"| A50 {arm} | " + " | ".join(_fmt(got.get(x)) for x in L) + f" | {_fmt(got['pooled'])} |")
    lines += ["", "| A42 dev piles | accuracy | abstain recall |", "|---|---|---|"]
    for value, got in out["a42_dev"].items():
        lines.append(f"| {value} | {got and got['accuracy']} | {got and got['abstain_recall']} |")
    pick = out.get("pick")
    declined = {v: d["pooled"] for v, d in out["declines_when_shown"].items()}
    lines += ["", f"**Pick: {pick and pick['value']}** ({pick['why'] if pick else out.get('pick_why')})", "",
              f"Declines with the line shown: {json.dumps(declined)}; A50's product on the same rows "
              f"{json.dumps(out['declines_when_shown_a50_product']['pooled'])}."]
    return "\n".join(lines) + "\n"


def md_test(out: dict) -> str:
    if out.get("stopped"):
        return f"# A50b test\n\nStopped before test: {out['stopped']}\n"
    L = out["lengths"]
    lines = [f"# A50b test: '{out['value']}' on the fresh rows (39 a length; 95 % bootstrap)", "",
             "| arm | " + " | ".join(L) + " | pooled |", "|---|" + "---|" * (len(L) + 1)]
    for arm, got in out["accuracy"].items():
        lines.append(f"| {arm} | " + " | ".join(_fmt(got.get(x)) for x in L) + f" | {_fmt(got['pooled'])} |")
    b, v, g = out["bars"], out["verdict"], out["guard_a42"]
    piles = {k: g["numbers"] and g["numbers"][k] for k in ("accuracy", "abstain_recall")}
    lines += ["", "## Bars", "",
              f"1. past the window ({b['past_window']['lengths']}): picked - window >= +0.20, lo > 0: "
              f"**{b['past_window']['holds']}** {json.dumps(b['past_window']['by_length'])}",
              f"2. at 1k: picked - window = {b['inside_window']['value']} >= -0.10: **{b['inside_window']['holds']}**",
              f"3. picked 64k - 1k = {b['flat']['value']} (paired over {b['flat']['n']} stories) >= -0.15: "
              f"**{b['flat']['holds']}**",
              f"- guard, A42 test piles: {json.dumps(piles)} -> **{g['holds']}**; A42 v2 beside: "
              f"{json.dumps(g['a42v2_beside'])}",
              f"- guard (c), the A1-A3 replay: **{out['guard_c']['ok']}**", "",
              f"**Ships: {v['ships']}** {json.dumps(v)}", "",
              f"Declines with the line shown: {json.dumps(out['declines_when_shown']['pooled'])}; A50's product: "
              f"{json.dumps(out['declines_when_shown_a50_product']['pooled'])}."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------
# guard (c) (CPU)
# --------------------------------------------------------------------------------------------------------------

GUARD_MUTANT_EPISODES = 20


class PromptDigest:
    """The replay's chat model: one fixed reply, and a digest of every prompt it was given since the last `reset`,
    so two replays are compared on what the model was shown as well as on what was routed and stored."""

    def __init__(self, reply: str):
        self.reply = reply
        self.reset()

    def reset(self) -> None:
        self.h, self.n = hashlib.sha256(), 0

    def __call__(self, messages) -> str:
        self.h.update(json.dumps(messages, sort_keys=True).encode("utf-8"))
        self.n += 1
        return self.reply

    def digest(self) -> tuple[str, int]:
        return self.h.hexdigest(), self.n


def guard_mind(ask: str | None, cls=None):
    """The stub product the A1-A3 replay reads (`eval_answer_tells.guard_episode`'s: a hashing encoder, a span reader,
    the stub write gate, a bridge over one fixed reply whose prompts are digested), on the chat verb's settings that
    have a CPU stand-in -- A41 v1.2's routing, A38 step 9's impersonal tasks, A43 v2's told turns answered, A33 v5's
    self memory (its words in the chat slot), decision 38's archive, A42 v2's document paste -- and ``paste_ask`` at
    ``ask``. ``cls`` is a `Mind` subclass (a mutant). The verb's learned routes (self route v4) need the model."""
    import eval_answer_tells as EAT
    from eval_self import StubEncoder, StubReader

    from jepa.mind.bridge import TextBridge
    from jepa.mind.memory import LatentMemory
    from jepa.mind.system import (ANSWER_TELLS_V2, NO_SYSTEM_IMPERSONAL, SELF_CHAT_VERBATIM, WHOLE_TURN_V12, Mind)

    prompts = PromptDigest(EAT.STUB_REPLY)
    enc = StubEncoder()
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=EAT.StubGate())
    mind = (cls or Mind)(enc, StubReader(), memory, bridge=TextBridge(model_id="stub/instruct", generate_fn=prompts),
                         whole_turn=WHOLE_TURN_V12, no_system_on_tasks=NO_SYSTEM_IMPERSONAL,
                         answer_tells=ANSWER_TELLS_V2, self_memory=True, self_verbatim=True,
                         self_chat=SELF_CHAT_VERBATIM, keep_told_text=True, paste_mode=PASTE_DOCUMENT, paste_ask=ask)
    mind.guard_prompts = prompts
    return mind


def guard_mutants() -> dict:
    """The comparison's own controls, `Mind` classes that read the setting where it has no business: the route
    mutant sends every asked question to the chat route while it is on (the paste rule's condition gone), and the
    store mutant's chat recall touches nothing while it is on. Each must show a difference, or a replay compared
    this way could not show one."""
    from jepa.mind.system import Mind

    class AskedToChat(Mind):
        def _paste_hit(self, question: str) -> bool:
            return True if self.paste_ask else super()._paste_hit(question)

    class ChatRecallUntouched(Mind):
        def converse(self, text, history=None, **kw):
            if self.paste_ask:
                kw["touch"] = False
            return super().converse(text, history, **kw)

    return {"route": (AskedToChat, "every asked question sent to the chat route while the setting is on"),
            "store": (ChatRecallUntouched, "the chat route's recall touching nothing while the setting is on")}


def guard_replay(mind, unit, scratch: Path) -> dict:
    """One episode (`eval_answer_tells.guard_episode`), and the digest of the prompts it put to the model."""
    import eval_answer_tells as EAT

    mind.guard_prompts.reset()
    got = EAT.guard_episode(mind, unit, scratch)
    got["prompts"] = mind.guard_prompts.digest()
    return got


def guard_compare(off: dict, on: dict) -> dict:
    """`eval_answer_tells.compare_episode`, and whether the prompts differ."""
    import eval_answer_tells as EAT

    return {**EAT.compare_episode(off, on), "prompts": off["prompts"] != on["prompts"]}


GUARD_COUNTS = ("route_turns", "write_turns", "recall_questions", "self_slot_questions")


def guard_replays(units, scratch: Path, values=VALUES, *, cls=None, log_every: int = 0) -> dict:
    """Every episode of ``units`` with the setting off and at each of ``values`` (``cls`` the on minds' class)."""
    off = guard_mind(None)
    ons = {v: guard_mind(v, cls) for v in values}
    totals = {v: {"episodes": 0, "episodes_with_store_difference": 0, "episodes_with_prompt_difference": 0,
                  **{k: 0 for k in GUARD_COUNTS}} for v in values}
    work = {"turns": 0, "questions": 0, "chat_calls": 0}
    examples: list = []
    t0 = time.time()
    for n, unit in enumerate(units, 1):
        base = guard_replay(off, unit, scratch)
        work["turns"] += len(base["turns"])
        work["questions"] += len(base["recalls"])
        work["chat_calls"] += base["prompts"][1]
        for v, mind in ons.items():
            d = guard_compare(base, guard_replay(mind, unit, scratch))
            t = totals[v]
            t["episodes"] += 1
            t["episodes_with_store_difference"] += bool(d["stores"])
            t["episodes_with_prompt_difference"] += bool(d["prompts"])
            for k in GUARD_COUNTS:
                t[k] += d[k]
            if (d["stores"] or d["prompts"] or any(d[k] for k in GUARD_COUNTS)) and len(examples) < 10:
                examples.append({"unit": unit.uid, "value": v, **d})
        if log_every and n % log_every == 0:
            say(f"A1-A3 replay: {n} episodes, " + ", ".join(
                f"{v} {t['episodes_with_store_difference']} store / {t['episodes_with_prompt_difference']} prompt / "
                f"{t['route_turns']} route differences" for v, t in totals.items()) + f" ({time.time() - t0:.0f}s)")
    return {"values": totals, **work, "examples": examples, "seconds": round(time.time() - t0, 1)}


def differs(totals: dict) -> int:
    return sum(totals[k] for k in ("episodes_with_store_difference", "episodes_with_prompt_difference", *GUARD_COUNTS))


def guard(args) -> dict:
    """Guard (c): the A1-A3 episodes of the pinned files replayed with ``paste_ask`` off and at each value, 0
    differences of any kind, and the comparison's mutants caught. Written to ``--json`` after each part."""
    import eval_answer_tells as EAT

    paths = args.episodes or [p for p in EAT.EPISODES if (ROOT / p).is_file()]
    files = EAT.guard_files(paths, limit=args.limit, seed=args.seed)
    replayed = sorted(Path(f["path"]).name for f in files)
    missing = [p for p in EAT.EPISODES if Path(p).name not in replayed]
    scope = (("every registered file (" + ", ".join(replayed) + ")") if not missing
             else (", ".join(replayed) or "no file") + " only; not replayed: " + ", ".join(
                 f"{p} ({'absent here' if not (ROOT / p).is_file() else 'not given'})" for p in missing))
    if args.limit is not None:
        scope += f"; a seeded draw of {args.limit} episodes a file, which reads no verdict"
    report = {"row": ROW, "mode": "replay",
              "guard": "(c) A1-A3 episodes hold no paste: the CPU replay shows 0 route, write or store changes with "
                       "paste_ask on", "git_head": BG.git_head(),
              "code": {name: sha256_file(path) for name, path in (
                  ("system_sha256", ROOT / "src" / "jepa" / "mind" / "system.py"),
                  ("memory_sha256", ROOT / "src" / "jepa" / "mind" / "memory.py"),
                  ("script_sha256", Path(__file__).resolve()))},
              "files": [{k: f[k] for k in ("path", "sha256", "pin", "pinned")} | {"n_episodes": len(f["units"])}
                        for f in files],
              "files_registered": list(EAT.EPISODES), "limit": args.limit, "values": list(VALUES),
              "protocol": "eval_answer_tells.guard_episode, A43's: every line a turn, one sleep, every question a turn, "
                          "through Mind.turn_detail(assistant=True) with chat.py's window; compared: the told store's "
                          "digest after the lines, after the sleep and at the end, every turn's piece routes and writes, "
                          "every question's told and self recall, and a digest of every prompt the chat model was given",
              "settings": "A41 v1.2, no_system_on_tasks='impersonal', answer_tells='v2', A33 v5 self memory (self route "
                          "v1: v4 is a learned head), keep_told_text, paste_mode='document'; paste_ask None against "
                          "'bare' and 'note'",
              "stub": "StubEncoder (hashing), StubReader (a span), TextBridge over a function (one fixed reply, prompts "
                      "digested), eval_answer_tells.StubGate (refuses about one sentence in six)", "scope": scope}
    (ROOT / "runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="a50b-replay-") as tmp:
        scratch = Path(tmp)
        first = files[0]["units"][:args.mutant_episodes] if files else []
        report["mutant_check"] = {}
        for name, (cls, what) in guard_mutants().items():
            got = guard_replays(first, scratch, (PASTE_ASK_BARE,), cls=cls)
            t = got["values"][PASTE_ASK_BARE]
            report["mutant_check"][name] = {"what": what, **t, "caught": bool(
                t["route_turns"] if name == "route" else t["episodes_with_store_difference"])}
        say("mutants: " + "; ".join(f"{k} caught={v['caught']}" for k, v in report["mutant_check"].items()))
        W.write_json(args.json, {**report, "partial": True})
        report["replay"] = guard_replays([u for f in files for u in f["units"]], scratch, log_every=args.log_every)
    pinned = bool(files) and all(f["pinned"] for f in files)
    caught = bool(report["mutant_check"]) and all(m["caught"] for m in report["mutant_check"].values())
    clean = all(differs(t) == 0 for t in report["replay"]["values"].values())
    report.update({"partial": False, "pinned": pinned, "mutants_caught": caught, "no_difference": clean,
                   "ok": bool(pinned and caught and clean and args.limit is None)})
    W.write_json(args.json, report)
    return report


# --------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("plan", "run", "score", "guard"), required=True)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--split", choices=("dev", "test"))
    ap.add_argument("--lengths", type=csv_list(str, choices=W.REGISTERED), nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="run: rows a length (a smoke run); guard: episodes a file")
    ap.add_argument("--plan", default=PLAN)
    ap.add_argument("--a50-plan", default=A50_PLAN)
    ap.add_argument("--asked-from", type=csv_list(str), nargs="+", default=None,
                    help="plan: A50's artefacts, every row they asked kept out of the fresh set")
    ap.add_argument("--a50-window", default=A50_WINDOW)
    ap.add_argument("--a50-runs", type=csv_list(str), nargs="+", default=None,
                    help="score --split dev: A50's runs, read on the dev rows beside the two values")
    ap.add_argument("--a50-product", default="docs/log/a50-run-product.json")
    ap.add_argument("--a42v2-dev", default=A42V2["dev"])
    ap.add_argument("--a42v2-test", default=A42V2["test"])
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--runs", type=csv_list(str), nargs="+", default=None)
    ap.add_argument("--piles", default=None, help="score: scripts/eval_piles.py --row A50b's score of the split")
    ap.add_argument("--replay", default="docs/log/a50b-replay.json", help="score --split test: guard (c)'s artefact")
    ap.add_argument("--pick-from", default=DEV_SCORE)
    ap.add_argument("--label-check", default=W.SECOND_JSON)
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--self-route-head", default="checkpoints/mind-self-route-v4.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-root", default=str(B.DATA_DIR))
    ap.add_argument("--scratch", default="runs/a50b-scratch", help="where each row's memory file is saved, measured "
                                                                   "and deleted")
    ap.add_argument("--probe-step", type=int, default=W.PROBE_STEP)
    ap.add_argument("--episodes", type=csv_list(str), nargs="+", default=None,
                    help="guard: the A1-A3 episode files (default: the registered ones present here)")
    ap.add_argument("--mutant-episodes", type=int, default=GUARD_MUTANT_EPISODES)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=W.SEED)
    ap.add_argument("--boot", type=int, default=W.N_BOOT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry", action="store_true", help="run again the rows a resume finds died or failed")
    args = ap.parse_args(argv)
    for name in ("lengths", "runs", "asked_from", "a50_runs", "episodes"):
        value = getattr(args, name)
        setattr(args, name, flatten(value) if value else None)
    args.asked_from = args.asked_from or list(A50_ASKED)
    args.a50_runs = args.a50_runs or list(A50_RUNS)
    if args.mode == "run" and (not args.arm or not args.json):
        ap.error("--mode run needs --arm and --json")
    if args.mode == "score" and (not args.split or not args.runs or not args.piles):
        ap.error("--mode score needs --split, --runs and --piles")
    if args.mode == "guard" and not args.json:
        ap.error("--mode guard needs --json")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "plan":
        out = plan(args)
        W.write_json(args.json or args.plan, out)
        say(f"wrote {args.json or args.plan}")
    elif args.mode == "run":
        run(args)
    elif args.mode == "guard":
        report = guard(args)
        say(f"guard (c): ok={report['ok']}; mutants caught {report['mutants_caught']}; "
            f"{json.dumps({v: differs(t) for v, t in report['replay']['values'].items()})} differences")
    else:
        out = score_dev(args) if args.split == "dev" else score_test(args)
        path = args.json or (DEV_SCORE if args.split == "dev" else "docs/log/a50b.json")
        W.write_json(path, out)
        Path(args.md or str(Path(path).with_suffix(".md"))).write_text(
            md_dev(out) if args.split == "dev" else md_test(out), encoding="utf-8")
        what = out.get("pick") if args.split == "dev" else out.get("verdict")
        say(f"wrote {path}: {json.dumps(what, default=str)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
