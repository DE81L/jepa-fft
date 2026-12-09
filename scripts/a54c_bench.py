#!/usr/bin/env python3
"""Row A54c's benchmark piece: A38's 300 items through the text reader's line (decision 46), the mutant with T17's
adapter forced on in the chat route, and today's line asked again wherever the arm's reply is not the shipped line's
own record.

    .venv/bin/python scripts/a54c_bench.py --mode run --text-checkpoint checkpoints/mind-reader-qwen3-text.pt \\
        --json docs/log/a54c-h-text-bench.json --records docs/log/a54c-h-text-bench-records.jsonl --resume
    .venv/bin/python scripts/a54c_bench.py --mode recheck --text-json docs/log/a54c-h-text-bench.json \\
        --against docs/log/a54c-h-text-bench-records.jsonl \\
        --json docs/log/a54c-h-s-bench.json --records docs/log/a54c-h-s-bench-records.jsonl --resume
    .venv/bin/python scripts/a54c_bench.py --mode mutant --text-checkpoint checkpoints/mind-reader-qwen3-text.pt \\
        --against docs/log/a54c-h-text-bench-records.jsonl \\
        --json docs/log/a54c-h-mutant-bench.json --records docs/log/a54c-h-mutant-bench-records.jsonl --resume

The mutant runs last, so a crash of the forced adapter's generation cannot stop S's re-asks.

The registration is the spec: `docs/plan/endgame.md`, "Row A54, pre-registered 2026-10-06 before any code", adopting
`docs/plan/a54-text-reader-design.md` section 2's A54c bullet -- "A38's 300 items: chat-only items byte-identical, the
pool within 6 of 300, and a mutant with T17's adapter forced on in chat". `scripts/a54c_stats.py` reads the bars.

**The items** are A45's guard subset of A38's 1,164 (`a45_tools.stratified`, seed 0: GSM8K 26, HumanEval 42, ARC 78,
MMLU 77, HellaSwag 77), refused unless their ids are `docs/log/a45v2-bench-plan.json`'s and each prompt is the one its
record asked, and unless today's code still classes them as A38 step 9's committed plan does (`bench_product.
step9_task_plan` on the stub product: 272 asked bare, 28 with step 6's system message).

**S, the shipped line, is its own records** (A38 step 9's splice, as A45 v2 read these items: `a45_tools.
v2_shipped_records`): the reference's record for a bare item, step 6's merged record for a kept item. Step 9's GPU
sample asked 64 of them again through the line and each reply was its record byte for byte
(`docs/log/a38-step9-sample.json`, held).

**The arm** is the same line loaded by the same function -- `bench_product.load_product_mind`, A38 step 9's own --
with decision 46's settings added and nothing else (`added_to_load`): the text reader on the latent reader's base
(``reader_form="text"``, the shape's ``text_reads``, the checks on words), the told archive it reads, and for shape
T the text reader's own call tau. Each item is a new user's first turn, streamed and unbatched under step 9's arm on
A41 v1.2 (`bench_product.product_turn`, as written), exactly as step 9's sample asked. A first turn recalls nothing,
so the text reader reads nothing: every reply is the chat route's, which decision 46 leaves unchanged, and this piece
is the check that the shared base and T17's adapters do not reach it.

**The mutant** is the arm with T17's adapter forced on in the chat route (`t17_in_chat`: the bridge generates through
the text reader's tree, the base shared, under T17's read adapter), on ``--per-task`` items of each task drawn by
seed. Before it asks anything the swap must move the bridge's logits (`t17_chat_liveness`); if it does not, nothing is
asked and the artefact says so.

**recheck** asks S -- the same loader with only the told archive added, which no route reads -- on every item whose
arm reply is not its record, so each such item is compared with today's line and not with a record. With none, no
model is loaded.

Every artefact is rewritten after every item; ``--resume`` keeps what was asked and asks again only what is missing or
raised. Five errors in a row stop a mode, as in `bench_product`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_general as BG  # noqa: E402  write_json, git_head, sha256_file
import bench_product as P  # noqa: E402  A38's items, the line's loader, its turn, its scorer and its records

ROW = "A54c"
REGISTRATION = ("docs/plan/endgame.md, 'Row A54, pre-registered 2026-10-06 before any code' (committed at c46b357), "
                "adopting docs/plan/a54-text-reader-design.md section 2's A54c bullet")
PLAN = "docs/log/a45v2-bench-plan.json"
BENCH_N, BENCH_SEED = 300, 0
MUTANT_PER_TASK, MUTANT_SEED = 2, 0
SHAPE_READS = {"h": "after-fetch", "t": "own"}
T17_SHA_PREFIX = "8e055835"   # decision 46.7's published T17: shape H's text reader, pinned before anything loads
MAX_IN_A_ROW = 5
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --------------------------------------------------------------------------------------------------------------
# the items and S's records
# --------------------------------------------------------------------------------------------------------------

def items_and_records(rows_cache, plan_path=PLAN) -> tuple[dict, dict, dict, dict]:
    """``(chosen, classes, shipped, meta)``: the 300 items by task, A38 step 9's class and the shipped line's record of
    each (keyed ``(task, id)``), and what was checked. Refused (SystemExit) unless the draw is the plan's, every prompt
    is its record's, and today's code classes every item as step 9's committed plan does."""
    import a45_tools as A

    items, meta = A.bench_items_1164(rows_cache)
    chosen = A.stratified(items, n=BENCH_N, seed=BENCH_SEED)
    plan = json.loads((ROOT / plan_path).read_text(encoding="utf-8"))
    ids = {task: [it.id for it in its] for task, its in chosen.items()}
    if ids != plan["items"]:
        raise SystemExit(f"the stratified draw is not {plan_path}'s 300 items: this would not be A45's guard subset")
    classes, shipped = A.v2_shipped_records()
    problems = [f"{it.id}: no record of the shipped line, or another prompt"
                for task, its in chosen.items() for it in its
                if (shipped.get((task, it.id)) or {}).get("prompt_sha256") != P._sha(it.prompt)]
    again = P.step9_task_plan(chosen)
    moved = sorted(f"{task}:{r['id']}" for task, rows in again["classes"].items() for r in rows
                   if classes.get((task, r["id"])) != r["class"])
    if problems or moved:
        raise SystemExit("the items are not the shipped line's records' items:\n  "
                         + "\n  ".join(problems[:10] + [f"{m}: classed otherwise than step 9's plan" for m in moved[:10]]))
    sources = {"plan": {"path": plan_path, "sha256": BG.sha256_file(ROOT / plan_path)},
               "step9_plan": {"path": P.STEP9_PLAN, "sha256": BG.sha256_file(ROOT / P.STEP9_PLAN)},
               "reference_records": {"path": P.REF_RECORDS, "sha256": BG.sha256_file(ROOT / P.REF_RECORDS)},
               "step6": {"path": P.STEP6_JSON, "sha256": BG.sha256_file(ROOT / P.STEP6_JSON)},
               "step6_records": {"path": P.STEP6_RECORDS, "sha256": BG.sha256_file(ROOT / P.STEP6_RECORDS)}}
    return chosen, classes, {k: shipped[k] for k in ((t, it.id) for t, its in chosen.items() for it in its)}, {
        "items_source": meta.get("source"), "sources": sources, "counts": again["counts"]["pool"]}


def mutant_items(chosen: dict, *, per_task: int = MUTANT_PER_TASK, seed: int = MUTANT_SEED) -> dict:
    """``per_task`` items of each task drawn by seed, in the task's order."""
    out = {}
    for task, its in chosen.items():
        rng = random.Random(f"{seed}:a54c-mutant:{task}")
        keep = set(rng.sample(range(len(its)), min(per_task, len(its))))
        out[task] = [it for i, it in enumerate(its) if i in keep]
    return out


# --------------------------------------------------------------------------------------------------------------
# the line, the arm and the mutant
# --------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def added_to_load(extra: dict):
    """`Mind.load` with ``extra`` added to (and overriding) whatever it is called with, for the length of the block:
    the arm is the shipped line loaded by A38 step 9's own function (`bench_product.load_product_mind`) and differs
    from it by exactly these keyword arguments. The classmethod is put back in a ``finally``."""
    from jepa.mind.system import Mind

    original = Mind.__dict__["load"]

    def load(cls, checkpoint, **kwargs):
        return original.__func__(cls, checkpoint, **{**kwargs, **extra})

    Mind.load = classmethod(load)
    try:
        yield
    finally:
        Mind.load = original


def line_extra(arm: str, *, text_checkpoint: str | None, text_reads: str, checks_read: str,
               hop_fire: str | None) -> tuple[dict, dict]:
    """The keyword arguments an arm adds to the shipped line, and where a resolved threshold came from. Every arm keeps
    the told archive as the relay chat verb does (decision 38; no route reads it). The text arms add decision 46's
    reader; shape T reads its own call's tau (``hop_fire``)."""
    extra, provenance = {"keep_told_text": True}, {}
    if arm != "s":
        if not text_checkpoint:
            raise SystemExit(f"--mode {'run' if arm == 'text' else arm} reads with a text reader: --text-checkpoint")
        extra.update(reader_form="text", text_checkpoint=text_checkpoint, text_reads=text_reads,
                     checks_read=checks_read)
        if hop_fire:
            from eval_mind import resolve_hop_fire  # the file chat.py reads, read the way chat.py reads it

            extra["hop_fire"], provenance["hop_fire"] = resolve_hop_fire(hop_fire)
    return extra, provenance


def load_line(args, arm: str):
    """``(mind, kwargs, provenance)``: the shipped line with the arm's additions (`line_extra`)."""
    extra, provenance = line_extra(arm, text_checkpoint=args.text_checkpoint, text_reads=args.text_reads,
                                   checks_read=args.checks_read, hop_fire=args.hop_fire)
    with added_to_load(extra):
        mind, kwargs, loaded = P.load_product_mind(args.checkpoint, args.worth, args.device)
    return mind, {**kwargs, **extra}, {**loaded, **provenance}


@contextlib.contextmanager
def t17_in_chat(mind):
    """The mutant: the chat route generates through the text reader's tree -- the latent reader's base weights, which
    it shares, under the text reader's own read adapter -- instead of the latent reader's with its adapters off. The
    bridge's model and context are put back in a ``finally``."""
    bridge, model = mind.bridge, mind.text_reader.model
    saved = bridge._model, bridge._context
    bridge._model, bridge._context = model.lm, (lambda: model.adapter_only("read"))
    try:
        yield
    finally:
        bridge._model, bridge._context = saved


def t17_chat_liveness(mind) -> dict:
    """The mutant's control: the bridge's own generation path must give other logits with the swap in place
    (`bench_product.chat_adapter_liveness`'s check, for this swap). If it does not, the mutant is the arm under
    another name and could not move."""
    import torch

    bridge = mind.bridge

    def last_logits():
        ids = bridge._tokenizer(BG.LIVENESS_PROBE, return_tensors="pt").to(mind.reader.model.device)
        body, head = BG.body_and_head(bridge._model)
        with torch.inference_mode(), bridge._context():
            return head(body(**ids).last_hidden_state[:, -1]).float()

    plain = last_logits()
    with t17_in_chat(mind):
        forced = last_logits()
    delta = float((plain - forced).abs().max())
    return {"probe": BG.LIVENESS_PROBE, "max_abs_logit_delta": delta, "differs": delta > 0.0}


def step9_spec():
    """Row A38 step 9's arm on the chat verb's routing (A41 v1.2): the shipped line's benchmark arm."""
    return P.step9_specs(P.STEP7_RULE)[P.NOSYS_IMPERSONAL]


def read_back(mind, spec) -> dict:
    """The arm's settings read back on the loaded `Mind` inside the spec; refused unless they are step 9's."""
    effective = P.effective_settings(mind, spec)
    moved = {k: effective.get(k) for k, v in P.STEP9_READ_BACK.items() if effective.get(k) != v}
    if moved:
        raise SystemExit(f"inside its settings the line read back {moved}, not step 9's {P.STEP9_READ_BACK}")
    return effective


# --------------------------------------------------------------------------------------------------------------
# asking and recording
# --------------------------------------------------------------------------------------------------------------

def alt_correct(task: str, rec: dict) -> int:
    """The second extractor beside the official one: `mc_alt` on the multiple-choice tasks, GSM8K's own second
    reading, HumanEval's single one."""
    if task in P.MC_TASKS:
        return int(P.mc_alt_scored(rec)["correct_alt"])
    if task == "gsm8k":
        return int(rec.get("correct_alt", rec["correct"]))
    return int(rec["correct"])


def row_of(task: str, it, cls: str, rec: dict, out: dict, shipped: dict, others: dict) -> dict:
    """One asked item, without its reply text: routes, how it was asked against its class, its scores beside the
    shipped record's, and its reply against the record and against every other arm's (``others``: name -> record or
    None), byte for byte with the one allowance of `bench_product.reply_match`."""
    counters = out.get("bridge") or {}
    bare = int(counters.get("n_no_system") or 0)
    reply = str(out.get("reply") or "")
    row = {"task": task, "id": it.id, "class": cls, "routes": list(rec.get("routes") or []),
           "chat_only": list(rec.get("routes") or []) == ["chat"], "no_system": bare,
           "asked_as_planned": bare == (1 if cls == P.BARE else 0), "correct": int(rec["correct"]),
           "correct_alt": alt_correct(task, rec), "error": rec.get("error"), "seconds": rec.get("seconds"),
           "new_tokens": rec.get("new_tokens"), "cut": rec.get("cut"), "think_forced": rec.get("think_forced"),
           "shipped": {"correct": int(shipped["correct"]), "correct_alt": alt_correct(task, shipped),
                       "hit_limit": P.record_hit_limit(shipped)},
           "vs_shipped": P.reply_match(reply, str(shipped.get("reply") or ""),
                                       record_hit_limit=P.record_hit_limit(shipped))}
    for name, other in others.items():
        if other is not None:
            row[f"vs_{name}"] = P.reply_match(reply, str(other.get("reply") or ""),
                                              record_hit_limit=P.record_hit_limit(other))
    return row


def summary(state: dict) -> dict:
    """What the artefact holds so far, for the log and a reader: the stats are `a54c_stats.py`'s."""
    rows = list(state["rows"].values())
    want = sum(len(v) for v in state["items"]["ids"].values())
    done = [r for r in rows if not r.get("error")]
    return {"n": want, "asked": len(done), "raised": sum(1 for r in rows if r.get("error")),
            "chat_only": sum(1 for r in done if r["chat_only"]),
            "match_shipped": sum(1 for r in done if r["vs_shipped"]["match"]),
            "correct": sum(r["correct"] for r in done), "shipped_correct": sum(r["shipped"]["correct"] for r in done),
            "complete": len(done) == want}


def ask_all(mind, spec, todo: list, *, name: str, state: dict, shipped: dict, others: dict, records, save,
            exec_timeout: float, context=contextlib.nullcontext) -> None:
    """Each ``(task, item, class)`` of ``todo`` as a new user's first turn through ``mind`` under ``spec`` (and
    ``context``, the mutant's swap), scored by A38's scorer and recorded (`bench_product.make_record`, named ``name``),
    its row into ``state`` and ``save()`` after every item. ``others`` maps a name to ``{(task, id): record}`` of an
    arm this one is compared with."""
    named = replace(spec, name=name)
    in_a_row = 0
    with P.arm_settings(mind, spec), context():
        for n, (task, it, cls) in enumerate(todo, 1):
            try:
                out = P.product_turn(mind, it.prompt, stream=spec.stream, as_written=True)
            except Exception as exc:  # noqa: BLE001  recorded, asked again on a resume; five in a row stop
                P._free_cuda()
                out = {"reply": "", "routes": [], "seconds": 0.0, "bridge": {}, "error": f"{type(exc).__name__}: {exc}"}
            rec = P.make_record(it, named, out, P.score_reply(it, out.get("reply", ""), exec_timeout=exec_timeout))
            row = row_of(task, it, cls, rec, out, shipped[(task, it.id)],
                         {k: v.get((task, it.id)) for k, v in others.items()})
            records.write(json.dumps({**rec, "class": cls, "row": {k: v for k, v in row.items() if k.startswith("vs_")}},
                                     default=str) + "\n")
            records.flush()
            state["rows"][f"{task}/{it.id}"] = row
            save()
            said = f"error {row['error']}" if row["error"] else f"record match {row['vs_shipped']['match']}"
            say(f"[{name}] {n}/{len(todo)} {task}/{it.id} ({cls}): {row['seconds']:.0f}s, routes {row['routes']}, {said}")
            in_a_row = in_a_row + 1 if row["error"] else 0
            if in_a_row >= MAX_IN_A_ROW:
                state["stopped"] = f"{MAX_IN_A_ROW} items in a row raised; the last: {row['error']}"
                save()
                raise SystemExit(state["stopped"])


def resumed(args) -> dict | None:
    """The artefact an earlier attempt left, when this one resumes; None otherwise."""
    path = Path(args.json)
    return json.loads(path.read_text(encoding="utf-8")) if args.resume and path.is_file() else None


def item_keys(ids: dict) -> set[str]:
    return {f"{task}/{i}" for task, its in (ids or {}).items() for i in its}


def open_state(args, *, mode: str, arm: str, chosen: dict, meta: dict, grow: bool = False) -> dict:
    """A fresh artefact, or with ``--resume`` the existing one's rows that did not raise; refused when it was asked by
    another arm or with another text checkpoint, or over other items -- except, with ``grow`` (S's re-asks), over a
    subset of these: a resubmission keeps every item an earlier attempt asked and adds the new ones."""
    state = {"script": "scripts/a54c_bench.py", "row": ROW, "registration": REGISTRATION, "mode": mode, "arm": arm,
             "shape": args.shape, "git_head": BG.git_head(), "started_utc": utc(),
             "text_checkpoint": None if arm == "s" else {"path": args.text_checkpoint,
                                                          "sha256": BG.sha256_file(args.text_checkpoint)},
             "items": {"ids": {task: [it.id for it in its] for task, its in chosen.items()}, **meta},
             "checks": {}, "rows": {}}
    old = resumed(args)
    if old is not None:
        for field in ("mode", "arm", "shape", "text_checkpoint"):
            if old.get(field) != state[field]:
                raise SystemExit(f"--resume refused for {args.json}: its {field} is {old.get(field)!r}, not "
                                 f"{state[field]!r}")
        before, now = item_keys((old.get("items") or {}).get("ids")), item_keys(state["items"]["ids"])
        if before != now and not (grow and before <= now):
            raise SystemExit(f"--resume refused for {args.json}: it was asked over other items")
        state["rows"] = {k: v for k, v in (old.get("rows") or {}).items() if not v.get("error")}
        state["resumed_from"] = (old.get("resumed_from") or []) + [old.get("started_utc")]
    return state


def saver(state: dict, path):
    def save() -> None:
        state["summary"] = summary(state)
        state["complete"] = state["summary"]["complete"]
        BG.write_json(path, state)
    return save


def gpu_peak(state: dict) -> None:
    import chat as CH

    state.update(CH.peak_gpu_mb())


# --------------------------------------------------------------------------------------------------------------
# the modes
# --------------------------------------------------------------------------------------------------------------

def line_record(state: dict, mind, kwargs: dict, provenance: dict, spec, *, real_spec: bool) -> None:
    """What was loaded and under which settings, into ``state["line"]``; step 9's settings read back (and refused when
    they are not) on the real spec. A test's spec is recorded as such: ``read_back_step9`` is then False."""
    state["line"] = {"loader": "bench_product.load_product_mind", "kwargs": {k: str(v) for k, v in kwargs.items()},
                     "provenance": provenance, "spec": asdict(spec), "reader": mind.reader_record(),
                     "effective": read_back(mind, spec) if real_spec else P.effective_settings(mind, spec)}
    state["checks"]["read_back_step9"] = bool(real_spec)


def run_mode(args, *, sources=None, load=None, spec=None, liveness=None) -> dict:
    """``--mode run`` (the arm on the 300 items) and ``--mode mutant`` (the arm with T17's adapter on in the chat
    route, on ``--per-task`` of each task). ``sources``, ``load``, ``spec`` and ``liveness`` stand in for the items,
    the loader, step 9's spec and the mutant's logit check in tests."""
    mutant = args.mode == "mutant"
    arm = "mutant" if mutant else "text"
    chosen, classes, shipped, meta = sources or items_and_records(args.rows_cache, args.plan)
    if mutant:
        chosen = mutant_items(chosen, per_task=args.per_task, seed=args.mutant_seed)
    state = open_state(args, mode=args.mode, arm=arm, chosen=chosen, meta=meta)
    state["checks"].update({"items_are_the_plans": True, "prompts_are_the_records": True,
                            "classes_as_step9_plan": True})
    save = saver(state, args.json)
    Path(args.records).touch()  # a declared output of the job even when nothing is asked
    sha = str((state["text_checkpoint"] or {}).get("sha256") or "")
    if args.shape == "h" and not sha.startswith(T17_SHA_PREFIX):
        save()
        raise SystemExit(f"shape H reads with T17 ({T17_SHA_PREFIX}...), and {args.text_checkpoint} is {sha[:12]!r}...")
    others = {"text": P.arm_records(args.against, f"a54c-{args.shape}-text")} if mutant and args.against else {}
    mind, kwargs, provenance = (load or (lambda which: load_line(args, which)))(arm)
    real_spec = spec is None
    spec = step9_spec() if real_spec else spec
    reader = mind.reader_record()
    state["checks"]["reader_is_the_shapes"] = (reader.get("form") == "text"
                                               and reader.get("reads") == SHAPE_READS[args.shape])
    if not state["checks"]["reader_is_the_shapes"]:
        state["line"] = {"reader": reader}
        save()
        raise SystemExit(f"the loaded line's reader is {reader}, not shape {args.shape}'s text reader")
    line_record(state, mind, kwargs, provenance, spec, real_spec=real_spec)
    if mutant:
        state["liveness"] = (liveness or t17_chat_liveness)(mind)
        if not state["liveness"]["differs"]:
            state["stopped"] = "the swap moved no logit of the bridge's generation path: the mutant could not move"
            save()
            say(state["stopped"])
            return state
    todo = [(task, it, classes[(task, it.id)]) for task, its in chosen.items() for it in its
            if f"{task}/{it.id}" not in state["rows"]]
    save()
    say(f"[{arm}] {len(todo)} of {sum(len(v) for v in chosen.values())} items to ask")
    with open(args.records, "a", encoding="utf-8") as records:
        ask_all(mind, spec, todo, name=f"a54c-{args.shape}-{arm}", state=state, shipped=shipped, others=others,
                records=records, save=save, exec_timeout=args.exec_timeout,
                context=(lambda: t17_in_chat(mind)) if mutant else contextlib.nullcontext)
    gpu_peak(state)
    state["finished_utc"] = utc()
    save()
    return state


def recheck_mode(args, *, sources=None, load=None, spec=None) -> dict:
    """``--mode recheck``: S on every item whose arm reply is not its record; no model loaded when there is none. The
    re-asked reply is compared with the record and with the arm's (the mutant, which runs after, is compared with it
    by the two replies' hashes in `a54c_stats.py`).

    A resubmission keeps the union of the items every attempt moved, and asks S only on the ones not asked yet -- or
    again on one whose arm reply has changed since S was compared with it (its record's hash is not the one S's row
    holds), so no comparison is ever read against a reply that is no longer the arm's."""
    chosen, classes, shipped, meta = sources or items_and_records(args.rows_cache, args.plan)
    text = json.loads(Path(args.text_json).read_text(encoding="utf-8")) if Path(args.text_json).is_file() else None
    rows = (text or {}).get("rows") or {}
    moved = {k for k, r in rows.items() if not r.get("error") and not r["vs_shipped"]["match"]}
    old = resumed(args)
    before = item_keys((old.get("items") or {}).get("ids")) if old and old.get("mode") == "recheck" else set()
    union = moved | before
    picked = {task: [it for it in its if f"{task}/{it.id}" in union] for task, its in chosen.items()}
    state = open_state(args, mode="recheck", arm="s", chosen=picked, meta=meta, grow=True)
    text_records = (P.arm_records(args.against, f"a54c-{args.shape}-text") if Path(args.against).is_file() else {})
    stale = sorted(k for k, r in state["rows"].items()
                   if tuple(k.split("/", 1)) in text_records
                   and (r.get("vs_text") or {}).get("record_sha256")
                   != P._sha(str(text_records[tuple(k.split("/", 1))].get("reply") or "")))
    for k in stale:
        del state["rows"][k]
    state["text_arm"] = {"path": args.text_json, "sha256": BG.sha256_file(args.text_json),
                         "complete": bool(text and text.get("complete")), "moved_from_record": sorted(moved),
                         "kept_from_earlier_attempts": sorted(before - moved), "asked_again_as_the_arm_moved": stale}
    save = saver(state, args.json)
    Path(args.records).touch()  # a declared output of the job even when nothing is asked again
    todo = [(task, it, classes[(task, it.id)]) for task, its in picked.items() for it in its
            if f"{task}/{it.id}" not in state["rows"]]
    if not todo:
        state["finished_utc"] = utc()
        save()
        say(f"[s] nothing to ask: the arm's replies are their records on every item it asked ({len(rows)}), or S was "
            f"asked already ({len(state['rows'])})")
        return state
    others = {"text": text_records}
    mind, kwargs, provenance = (load or (lambda which: load_line(args, which)))("s")
    real_spec = spec is None
    spec = step9_spec() if real_spec else spec
    line_record(state, mind, kwargs, provenance, spec, real_spec=real_spec)
    state["checks"]["reader_is_latents"] = state["line"]["reader"].get("form") == "latents"
    if not state["checks"]["reader_is_latents"]:
        save()
        raise SystemExit(f"S reads latents, and the loaded line's reader is {state['line']['reader']}")
    save()
    say(f"[s] {len(todo)} items to ask again")
    with open(args.records, "a", encoding="utf-8") as records:
        ask_all(mind, spec, todo, name=f"a54c-{args.shape}-s", state=state, shipped=shipped, others=others,
                records=records, save=save, exec_timeout=args.exec_timeout)
    gpu_peak(state)
    state["finished_utc"] = utc()
    save()
    return state


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=("run", "mutant", "recheck"))
    ap.add_argument("--shape", choices=tuple(SHAPE_READS), default="h")
    ap.add_argument("--checkpoint", default=P.SHIPPED_CHECKPOINT)
    ap.add_argument("--worth", default=P.SHIPPED_WORTH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--text-checkpoint", default=None, help="the text reader (run, mutant)")
    ap.add_argument("--checks-read", default="words", choices=("words", "reconstructions"))
    ap.add_argument("--hop-fire", default=None,
                    help="shape T: the text reader's own call rule, e.g. call:@docs/log/a54a-call-tau.json; absent, "
                         "the shipped line's")
    ap.add_argument("--rows-cache", default="runs/a41-rows")
    ap.add_argument("--plan", default=PLAN)
    ap.add_argument("--per-task", type=int, default=MUTANT_PER_TASK, help="mutant: items of each task")
    ap.add_argument("--mutant-seed", type=int, default=MUTANT_SEED)
    ap.add_argument("--against", default=None, help="mutant, recheck: the text arm's records")
    ap.add_argument("--text-json", default=None, help="recheck: the text arm's artefact")
    ap.add_argument("--exec-timeout", type=float, default=10.0)
    ap.add_argument("--json", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--resume", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.text_reads = SHAPE_READS[args.shape]
    if args.mode == "recheck":
        if not (args.text_json and args.against):
            raise SystemExit("--mode recheck reads the text arm: --text-json and --against")
        recheck_mode(args)
    else:
        if args.mode == "mutant" and not args.against:
            raise SystemExit("--mode mutant compares with the text arm: --against")
        run_mode(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
