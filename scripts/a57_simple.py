#!/usr/bin/env python3
"""LongMemEval_s past the window: A57's 140 questions through plain Qwen3 shown what a plain search finds (R), or the
history's gold exchanges (Rg), beside A57's committed shipped line (C) and its floor (F-C).

Why. A55's conversations fit the window, so a whole-transcript arm there only says memory is not needed when
everything fits. The memory's own claim (row A58, the user's 2026-10-08 line) is about histories that do not fit, and
A57's do not: about 50 sessions and 115k tokens each. So this asks whether the router, the write gate, the checks and
the trained reader beat a plain search and a plain model where a memory is the only way to answer at all.

* **R:** every exchange of the history (a user turn and the reply after it; a reply that opens a session stands alone)
  is a unit, keyed and scored as in `a55_simple` (the product's bge-small key on the user turn and on the reply, the
  closer of the two). The 8 best are shown in the conversation's order, dated, in Co's evidence format; the question
  comes after every session, so there is no session history. k is A55-simple's, not tuned.
* **Rg, the ceiling in R's own format:** the exchanges holding LongMemEval's own evidence (`has_answer`), every one,
  shown the same way. It is the number R's search would read with a perfect search.
* **R3, the design that ships (decision 63):** R with A55-simple's R3 changes, the 8 picked by the dense + BM25 hybrid
  (`a55_simple.pick_hybrid`) and the decline line between the exchanges and the question. Added 2026-10-25 before any
  R3 reply existed, because the past-window gate is read on what ships, R being its floor.

The model and the call are A55-simple's: the shipped reader's base with every adapter off, through
`bench_product.base_think_generate` (no system message, thinking on, the 1,536-token budget, greedy), with the same
two thermal guards on the laptop (per token and per batch: pause at 93 °C until 85, stop at 97). The reading is A57's own automatic label (`a57_longmemeval.auto_label`: a short
gold form held and no decline, an `_abs` question declined; None for preference questions and long golds), applied to
the committed C, S, F-C and Co replies too, so every arm is read by one function; it decides nothing. The plan mode
also reads the product's retrieval from A57's ladder (what C's reader was shown against what holds each fact), so the
two searches are compared before any GPU time.

The judging is A57's own (`a57_longmemeval`: LongMemEval's per-type prompts, blind sheets of 110 with 10 + 10 known
controls each, a rotation mutant of 30 of the candidate's replies moved onto other questions, a second judge on the
disputed, the automatic reading's disagreements and a 10 % kappa sample), so R, Rg and R3 are read as C and S were.
Each draw is one set of arms (``--arms``), its sheets under `JUDGE_DIR`/<draw>, its keys beside A57's in the scratch
directory. C, S, F-C and Co are A57's own labels, refused unless they reproduce `docs/log/a57.json`'s C. The gate is
`GATE`, fixed before any label of R, Rg or R3 existed.

    .venv/bin/python scripts/a57_simple.py --mode plan        # CPU: R's search over every history, no model
    python3 scripts/relay_submit.py --sync job configs/a57-simple.json
    python3 scripts/a57_simple.py --mode summary              # numpy: the automatic readings
    python3 scripts/a57_simple.py --mode judge-sheets --arms R,Rg --judge 1     # then label-check each sheet
    python3 scripts/a57_simple.py --mode label-check --arms R,Rg --judge 1 --sheet 1 --labels <file>
    python3 scripts/a57_simple.py --mode judge-sheets --arms R,Rg --judge 2     # once judge 1 is complete
    python3 scripts/a57_simple.py --mode judged               # every complete draw, beside A57's labels
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from collections import defaultdict
from datetime import timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a52_eval as A52  # noqa: E402
import a55_eval as E  # noqa: E402
import a55_simple as S1  # noqa: E402
import a57_longmemeval as A57  # noqa: E402
import bench_product as P  # noqa: E402

R, RG, R3 = "R", "Rg", S1.R3
ARMS = (R, RG, R3)
K = S1.K
BATCH = 2                                   # LongMemEval replies are long: R's prompts run to a few thousand tokens
OUT = "docs/log/a57-simple"
RECORDS = "docs/log/a57-records.jsonl"
COMMITTED = ("C", "S", "F-C", "Co")
DIAG_KS = (4, 8, 16, 32)
DEV_SAMPLE = "configs/a57-simple-dev-sample.json"
DEV_SEED = 1                                # A57 drew with seed 0
JUDGE_DIR = "runs/a57-simple-judge"         # the sheets alone (git-ignored): what a judge is pointed at
KEYS = A57.SCRATCH                          # the draws' keys and label checks, beside A57's, outside the repository
A57_JUDGED = A57.SCRATCH / "a57"            # A57's own label checks, where C's, S's, F-C's and Co's labels are read
JUDGED = "docs/log/a57-simple-judged.json"
CANDIDATES = (R3, R)                        # judged strictly: right only if every judge who labelled one says yes
BASELINE = "C"                              # the line to beat, read leniently (any judge's yes): its stronger reading
E2_BAR = 0.70
GATE = ("fixed 2026-10-25 before any judged label of R, Rg or R3: a candidate clears the past-window bar when its "
        "judged answerable share beats C's (A57's labels read leniently) with a paired 95 % interval above 0 and an "
        "exact sign test under 0.05, and its judged abstention share is at least 0.70 (bar E's E2; C's is 0.75)")


def say(message: str) -> None:
    print(f"[a57-simple] {message}", flush=True)


def when_of(date: str):
    return A57.LME.parse_date(date).replace(tzinfo=timezone.utc)


def units_of(q) -> list[dict]:
    """Every exchange of the history in order, dated by its session; ``covers`` its turns' addresses and ``evidence``
    whether one of them holds an answer."""
    out = []
    for s in A57.haystack_plan(q):
        at, turns, i = when_of(s["date"]), s["turns"], 0
        while i < len(turns):
            t = turns[i]
            nxt = turns[i + 1] if t["role"] == "user" and i + 1 < len(turns) and turns[i + 1]["role"] == "assistant" \
                else None
            if t["role"] == "user":
                out.append({"address": t["addr"], "session": s["index"], "at": at, "user": t["content"],
                            "reply": nxt["content"] if nxt else None,
                            "covers": {t["addr"]} | ({nxt["addr"]} if nxt else set()),
                            "evidence": bool(t["has_answer"] or (nxt and nxt["has_answer"]))})
                i += 2 if nxt else 1
            else:
                out.append({"address": t["addr"], "session": s["index"], "at": at, "user": "", "reply": t["content"],
                            "covers": {t["addr"]}, "evidence": bool(t["has_answer"])})
                i += 1
    return out


def picked_for(arm: str, units: list[dict], scores, question: str = "", *, k: int = K) -> list[int]:
    if arm == R:
        return S1.pick(units, scores, -1, k=k, history=0)
    if arm == R3:
        return S1.pick_hybrid(units, scores, -1, question, k=k, history=0)
    if arm == RG:
        return [i for i, u in enumerate(units) if u["evidence"]]
    raise ValueError(f"arm is R, Rg or R3, got {arm!r}")


def prompt_of(q, units: list[dict], picked: list[int], *, decline: bool = False) -> str:
    """The question's date, the shown units in Co's format (`a55_simple.unit_item`), R3's decline line where it is
    asked for, the question."""
    body = "\n\n".join([A52.date_header(when_of(q.question_date)), *(S1.unit_item(units[i]) for i in picked)])
    return body + (f"\n\n{S1.DECLINE_LINE}" if decline else "") + f"\n\nPerson: {q.question}"


def evidence_of(units: list[dict], picked) -> dict:
    """Whether the shown units hold every evidence exchange, and any; None for a question with none (``_abs``)."""
    ev = [i for i, u in enumerate(units) if u["evidence"]]
    if not ev:
        return {"evidence_all": None, "evidence_any": None, "evidence_units": 0}
    got = set(picked)
    return {"evidence_all": all(i in got for i in ev), "evidence_any": any(i in got for i in ev),
            "evidence_units": len(ev)}


def info_of(q) -> dict:
    """What `a57_longmemeval.auto_label` reads."""
    return {"abs": bool(q.is_abstention), "type": q.question_type, "answer": str(q.answer), "question": q.question}


def questions(args) -> list:
    sample = A57.read_sample(ROOT / args.sample)
    ids = list(sample["ids"])[:args.limit] if args.limit else list(sample["ids"])
    got = {q.question_id: q for q in A57.stream_questions(ROOT / A57.data_path("s"), set(ids))}
    missing = [i for i in ids if i not in got]
    if missing:
        raise SystemExit(f"{len(missing)} sampled ids are not in the data, e.g. {missing[:3]}")
    return [got[i] for i in ids]


def dev_sample(args, index=None) -> dict:
    """``--mode dev-sample``: a design set past the window, disjoint from A57's: 20 more LongMemEval_s questions of each
    answerable type and 20 more ``_abs`` ones, drawn by A57's own rule (`a57_longmemeval.draw_sample`) from the
    questions A57's sample left, under another seed. A design step past the window is chosen on it, so A57's set stays
    the gate's. Drawn once: a draw never writes over one."""
    out = ROOT / args.dev_sample_out
    if out.exists():
        raise SystemExit(f"{out} exists: the dev set is drawn once")
    a57 = A57.read_sample(ROOT / A57.SAMPLE)
    taken = set(a57["ids"])
    if index is None:
        index = [{"id": q.question_id, "type": q.question_type, "abs": bool(q.is_abstention)}
                 for q in A57.stream_questions(ROOT / A57.data_path("s"))]
    strata = A57.draw_sample([r for r in index if r["id"] not in taken], seed=DEV_SEED)
    ids = [i for s in strata.values() for i in s["ids"]]
    if set(ids) & taken or len(ids) != len(set(ids)):
        raise SystemExit("the dev draw overlaps A57's sample or repeats a question")
    doc = {"row": "A57-simple", "what": "a past-window design set: A57's draw rule, seed 1, over the LongMemEval_s "
                                        "questions A57's sample (seed 0) left; disjoint from it by construction",
           "seed": DEV_SEED, "per_stratum": A57.PER_STRATUM,
           "disjoint_from": {"path": A57.SAMPLE, "sha256": a57["sha256"]}, "strata": strata, "ids": ids}
    S1.write_json(out, doc)
    say(f"dev set: {len(ids)} questions, {({s: v['drawn'] for s, v in strata.items()})}, written to {args.dev_sample_out}")
    return doc


def product_shown(rec: dict) -> bool | None:
    """Whether C's reader was shown an entry holding every fact (`ladder.held` against `arms.C.recalled`)."""
    held = (rec.get("ladder") or {}).get("held") or []
    if not held:
        return None
    seen = {int(r[0]) for r in (rec["arms"].get("C") or {}).get("recalled") or ()}
    return all(any(set(alt) & seen for alt in fact) for fact in held)


def plan(args) -> int:
    from jepa.mind.encoder import Backbone

    count, counter = S1.plan_counter()
    bb = Backbone.from_pretrained(S1.BACKBONE, device=args.device)
    keys = S1.DiskKeys(lambda texts: np.concatenate([bb(texts[i:i + 64])[2].float().cpu().numpy()
                                                     for i in range(0, len(texts), 64)]), args.cache or None)
    product = {json.loads(line)["question_id"]: json.loads(line) for line in open(ROOT / RECORDS)}
    rows = []
    for n, q in enumerate(questions(args), 1):
        units = units_of(q)
        scores = S1.unit_scores(units, q.question, keys)
        row = {"type": q.question_type, "abs": bool(q.is_abstention), "units": len(units)}
        for k in DIAG_KS:
            row[f"r{k}"] = evidence_of(units, picked_for(R, units, scores, k=k))["evidence_all"]
        row.update({f"tokens_{arm}": count(prompt_of(q, units, picked_for(arm, units, scores, q.question),
                                                     decline=arm == R3)) for arm in ARMS})
        rec = product.get(q.question_id)
        row["product_shown"] = product_shown(rec) if rec else None
        rows.append(row)
        if n % 20 == 0:
            keys.save()
            say(f"{n} questions planned")
    keys.save()
    out = {"what": "a57_simple --mode plan: R's plain search over every A57 history beside what the shipped line's "
                   "reader was shown, before any generation", "counter": counter, "k": K, "n": len(rows),
           "units_median": int(np.median([r["units"] for r in rows])), "by_type": {}, "tokens": {}}
    for arm in ARMS:
        t = np.array([r[f"tokens_{arm}"] for r in rows])
        out["tokens"][arm] = {"median": int(np.median(t)), "p90": int(np.percentile(t, 90)), "max": int(t.max())}
    for typ in sorted({r["type"] for r in rows if not r["abs"]}) + ["answerable"]:
        sub = [r for r in rows if not r["abs"] and (typ == "answerable" or r["type"] == typ)]
        cell = {"n": len(sub)}
        for key in [f"r{k}" for k in DIAG_KS] + ["product_shown"]:
            xs = [r[key] for r in sub if r[key] is not None]
            cell[key] = round(float(np.mean(xs)), 4) if xs else None
        out["by_type"][typ] = cell
    S1.write_json(ROOT / args.plan_out, out)
    a = out["by_type"]["answerable"]
    say(f"answerable: R shows every evidence exchange at k=8 {a['r8']} (k=4 {a['r4']}, 16 {a['r16']}, 32 {a['r32']}); "
        f"the shipped line's reader was shown every fact {a['product_shown']}; tokens {out['tokens']}")
    say(f"plan: {args.plan_out}")
    return 0


def generate_fitting(model, prompts: list[str], torch) -> list[dict | None]:
    """`bench_product.base_think_generate` over ``prompts``, and where the batch runs out of the card's memory, one
    prompt at a time; None for a prompt that does not fit even alone. On 2026-10-26 a batch of two long LongMemEval
    prompts (the dev set's longest) exhausted the 6 GB card and ended the run."""
    try:
        return P.base_think_generate(model, prompts)
    except torch.OutOfMemoryError:
        P._free_cuda()
        torch.cuda.empty_cache()
        if len(prompts) == 1:
            return [None]
        return [out for p in prompts for out in generate_fitting(model, [p], torch)]


def run(args) -> int:
    import torch

    from jepa.mind.encoder import Backbone
    from jepa.mind.reader import load_reader

    qs = questions(args)
    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None and not args.no_guard:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine")
    ckpt = ROOT / args.checkpoint
    model = load_reader(ckpt, device=args.device).model
    tok = model.tok
    S1.pace(model.lm, args.pace)
    governor = S1.governed(model.lm, args)
    say(f"CPU {S1.start_cool(guard.read, args.start_below)} °C at the start")
    bb = Backbone.from_pretrained(S1.BACKBONE, device=args.device)
    keys = S1.Keys(lambda texts: np.concatenate([bb(texts[i:i + 64])[2].float().cpu().numpy()
                                                 for i in range(0, len(texts), 64)]))

    def count(prompt):
        return len(tok(P.base_chat_text(tok, prompt, thinking=True), add_special_tokens=False)["input_ids"])

    head = {"what": "A57's sample through plain Qwen3 shown a plain search's 8 exchanges (R), the gold ones (Rg) or "
                    "R3's (the hybrid's 8 and the decline line)",
            "sample": args.sample, "sample_sha256": S1.sha256_file(ROOT / args.sample), "checkpoint": args.checkpoint,
            "checkpoint_sha256": S1.sha256_file(ckpt), "backbone": S1.BACKBONE, "k": args.k, "batch": args.batch,
            "think_budget": P.THINK_BUDGET_TOKENS, "pace_s": args.pace, "code": S1.git_state(), "limit": args.limit}
    try:
        for arm in E.csv(args.arms):
            path = ROOT / f"{args.out}-run-{arm}.json"
            state = S1.open_run(path, {**head, "arm": arm, "split": "s", "set_sha256": head["sample_sha256"],
                                       "history": 0}, args.resume)
            todo = [q for q in qs if q.question_id not in state["episodes"]]
            for b in range(0, len(todo), args.batch):
                chunk = todo[b:b + args.batch]
                built = []
                for q in chunk:
                    units = units_of(q)
                    picked = picked_for(arm, units, S1.unit_scores(units, q.question, keys), q.question, k=args.k)
                    built.append((q, prompt_of(q, units, picked, decline=arm == R3),
                                  [units[i]["address"] for i in picked], evidence_of(units, picked)))
                temp = guard.check()
                t0 = time.perf_counter()
                outs = generate_fitting(model, [p for _, p, _, _ in built], torch)
                for (q, prompt, shown, ev), out in zip(built, outs):
                    if out is None:              # the prompt alone does not fit the card: recorded, never retried
                        state["episodes"][q.question_id] = {"status": "oom", "question_id": q.question_id,
                                                            "type": q.question_type, "arm": arm,
                                                            "prompt_tokens": count(prompt)}
                        continue
                    state["episodes"][q.question_id] = {
                        "status": "done", "question_id": q.question_id, "type": q.question_type,
                        "abs": bool(q.is_abstention), "arm": arm, "reply": str(out["reply"])[:4000],
                        "shown": A52.answer_text(out["reply"]), "prompt_tokens": count(prompt), "shown_units": shown,
                        **ev, "think_tokens": out.get("think_tokens"), "new_tokens": out.get("new_tokens"),
                        "cut": out.get("cut"), "seconds": round(time.perf_counter() - t0, 2), "cpu_c": temp}
                state["header"]["guard"] = guard.record()
                if governor is not None:
                    state["header"]["governor"] = governor.record()
                S1.write_json(path, state)
                say(f"{arm}: {len(state['episodes'])}/{len(qs)}; CPU hottest {guard.hottest} °C, {guard.pauses} pauses")
            P._free_cuda()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except S1.OVERHEATS as exc:
        say(f"STOPPED: {exc}. Finished questions are kept in {args.out}-run-*.json. Do not re-run this on the laptop.")
        return S1.OVERHEAT_EXIT
    S1.write_json(ROOT / args.summary, summary(args))
    say(f"summary: {args.summary}")
    return 0


def summary(args) -> dict:
    """A57's automatic label for every arm, per type and pooled over the labelled answerable questions, with C paired.
    The committed product arms answered A57's set alone; on another set (``--sample``) the questions come from the
    data."""
    if args.sample == A57.SAMPLE:
        product = [json.loads(line) for line in open(ROOT / RECORDS)]
        infos = {r["question_id"]: {"abs": r["abs"], "type": r["type"], "answer": r["answer"], "question": r["question"]}
                 for r in product}
    else:
        product, infos = [], {q.question_id: info_of(q) for q in questions(args)}
    replies = defaultdict(dict)
    for r in product:
        for arm in COMMITTED:
            if arm in r["arms"] and "text" in r["arms"][arm]:
                replies[arm][r["question_id"]] = r["arms"][arm]["text"]
    for arm in ARMS:
        path = ROOT / f"{args.out}-run-{arm}.json"
        if path.exists():
            for qid, rec in json.loads(path.read_text())["episodes"].items():
                if rec.get("status") == "done":          # an "oom" question gave no reply: unread, not wrong
                    replies[arm][qid] = rec.get("shown") or ""
    labels = {arm: {qid: A57.auto_label(reply, infos[qid]) for qid, reply in got.items() if qid in infos}
              for arm, got in replies.items()}
    rng = np.random.default_rng(S1.SEED)
    out = {"what": "A57's automatic label (it decides nothing) for plain Qwen3 shown a plain search's 8 exchanges (R) or "
                   "the gold exchanges (Rg), beside the committed shipped line C, S, the floor F-C and A57's Co",
           "sample": args.sample, "floor": "F-C", "ceiling": RG, "product": "C", "k": args.k, "arms": {},
           "paired_vs_C": {}}
    for arm, got in labels.items():
        cells = {}
        for typ in sorted({i["type"] for i in infos.values()}) + ["abstention", "answerable"]:
            if typ == "abstention":
                xs = [v for q, v in got.items() if infos[q]["abs"] and v is not None]
            elif typ == "answerable":
                xs = [v for q, v in got.items() if not infos[q]["abs"] and v is not None]
            else:
                xs = [v for q, v in got.items() if not infos[q]["abs"] and infos[q]["type"] == typ and v is not None]
            if xs:
                arr = np.array([x == A57.YES for x in xs], dtype=float)
                lo, hi = S1.boot_mean(arr, rng)
                cells[typ] = {"n": len(xs), "yes": round(float(arr.mean()), 4), "lo": lo, "hi": hi}
        out["arms"][arm] = cells
    c = labels.get("C") or {}
    for arm in (*ARMS, "S", "Co", "F-C"):
        both = [q for q in labels.get(arm, {}) if q in c and not infos[q]["abs"]
                and labels[arm][q] is not None and c[q] is not None]
        if both:
            a = [labels[arm][q] == A57.YES for q in both]
            b = [c[q] == A57.YES for q in both]
            only_arm = sum(1 for x, y in zip(a, b) if x and not y)
            only_c = sum(1 for x, y in zip(a, b) if y and not x)
            out["paired_vs_C"][arm] = {"n": len(both), "only_arm": only_arm, "only_C": only_c,
                                       "mcnemar_p": S1.mcnemar_p(only_arm, only_c)}
    return out


# ----- the judging: A57's own, on R's, Rg's and R3's replies ----------------------------------------------------------

def draw_tag(arms) -> str:
    return "-".join(a.lower() for a in arms)


def draw_key(tag: str, judge: int) -> Path:
    return KEYS / f"a57-simple-{tag}-judge{judge}-key.json"


def draw_dir(tag: str) -> str:
    return f"{JUDGE_DIR}/{tag}"


def checks_dir(tag: str) -> Path:
    """Where a draw's label checks go: beside its keys, not beside its sheets. A label check names each item's arm,
    reply and label, and a second judge is pointed at the sheets' directory, so nothing of the first judge's may sit
    there (the 2026-10-26 audit of draw r-rg: only an instruction kept judge 2 from judge 1's labels)."""
    return KEYS / f"a57-simple-{tag}"


def run_replies(out: str, arms, asked: set) -> dict[str, dict[str, str]]:
    """``{question_id: {arm: reply}}``, each arm's shown answer (its thinking removed), refused unless every arm
    answered every question asked: a draw is made once, so never on a run still going."""
    got: dict[str, dict[str, str]] = defaultdict(dict)
    for arm in arms:
        path = ROOT / f"{out}-run-{arm}.json"
        eps = json.loads(path.read_text())["episodes"] if path.exists() else {}
        if missing := sorted(asked - {q for q, r in eps.items() if r.get("status") == "done"}):
            raise SystemExit(f"{arm} has not answered {len(missing)} of the {len(asked)} questions, e.g. {missing[:3]}")
        for qid in asked:
            got[qid][arm] = eps[qid].get("shown") or ""
    return dict(got)


def relabel(merged: dict, strict) -> dict[tuple, str]:
    """`a57_longmemeval.merge_labels`'s output read again with the strict arms chosen here: a ``strict`` arm is right
    only if every judge who labelled it said yes, any other if one did; an empty reply (no judge) is no."""
    out = {}
    for (arm, qid), v in merged.items():
        said = [x for x in (v.get("judge1"), v.get("judge2")) if x is not None]
        ok = bool(said) and (all(x == A57.YES for x in said) if arm in strict else any(x == A57.YES for x in said))
        out[(arm, qid)] = A57.YES if ok else A57.NO
    return out


def a57_labels(records) -> dict[tuple, dict]:
    """A57's merged labels, read from its own label checks, refused unless its judging is complete and its strict
    reading of C reproduces the answerable share `docs/log/a57.json` published."""
    keys = [A57.read_json(A57.key_path(j)) for j in (1, 2)]
    if None in keys:
        raise SystemExit("A57's judge keys are not in the scratch directory")
    (l1, s1), (l2, s2) = (A57.judge_labels(j, k, A57_JUDGED) for j, k in zip((1, 2), keys))
    if not (s1["complete"] and s2["complete"]):
        raise SystemExit(f"A57's judging is not complete here: {s1}, {s2}")
    merged, _ = A57.merge_labels(l1, l2, keys[0].get("empty"))
    scores: dict[str, dict[str, int]] = defaultdict(dict)
    for (arm, qid), lab in relabel(merged, A57.STRICT).items():
        scores[qid][arm] = int(lab == A57.YES)
    got = A57.arm_cells(scores, "C", records, boot=0, seed=0)["answerable"]["value"]
    published = json.loads((ROOT / "docs/log/a57.json").read_text())["judged"]["cells"]["C"]["answerable"]["value"]
    if got is None or abs(got - published) > 1e-9:
        raise SystemExit(f"A57's labels read here give C {got}, not the published {published}")
    return merged


def baseline_labels(records) -> dict[str, str]:
    """C's label for every question, A57's labels read leniently (the stronger reading of the line to beat)."""
    return {qid: lab for (arm, qid), lab in relabel(a57_labels(records), ()).items() if arm == BASELINE}


def judge2_items(labels1: dict, infos: dict, baseline: dict[str, str], *, seed: int) -> tuple[list[dict], dict]:
    """Judge 2's items: every candidate reply whose judge-1 label differs from C's (A57's disputed rule, read against
    the line the candidate must beat), then A57's own rule on the rest (`a57_longmemeval.judge2_items`: the automatic
    reading's disagreements and a 10 % sample, where kappa is read)."""
    disputed = sorted(i for i, it in labels1.items() if it.get("kind") == "reply"
                      and any(a in CANDIDATES for a in it.get("arms") or ())
                      and baseline.get(it["question_id"]) not in (None, it["label"]))
    rest, drawn = A57.judge2_items({i: it for i, it in labels1.items() if i not in set(disputed)}, infos, seed=seed)
    first = [{"kind": "reply", "question_id": labels1[i]["question_id"], "reply": labels1[i]["reply"],
              "arms": labels1[i]["arms"], "judge1": i, "why": "disputed"} for i in disputed]
    return first + rest, {**drawn, "disputed": sorted({labels1[i]["question_id"] for i in disputed}),
                          "why": {**drawn["why"], "disputed": len(first)}}


def judge_sheets(args) -> dict:
    """``--mode judge-sheets``: judge 1's sheets for one draw (its arms' replies, the rotation mutant on its first
    candidate's replies, A57's controls), or once judge 1 is complete judge 2's. ``--redraw N`` draws a void sheet
    again for a fresh judge (`a57_longmemeval.redraw`)."""
    arms = E.csv(args.arms)
    tag, out_dir = draw_tag(arms), draw_dir(draw_tag(arms))
    records = A57.read_jsonl(ROOT / RECORDS)
    controls = A57.read_controls(ROOT / A57.CONTROLS, A57.read_sample(ROOT / A57.SAMPLE))
    infos = A57.question_infos(records, controls)
    kp = draw_key(tag, args.judge)
    if args.redraw:
        return A57.redraw(argparse.Namespace(redraw=args.redraw, out_dir=out_dir), kp, infos, controls)
    if kp.exists():
        raise SystemExit(f"{kp} exists: a draw never writes over a key (--redraw N redraws one sheet)")
    replies = run_replies(args.out, arms, {r["question_id"] for r in records})
    if args.judge == 1:
        items, empty = A57.items_of(replies)
        lead = next((a for a in arms if a in CANDIDATES), arms[0])
        moved = [{**r, "arms": {"C": {"said": replies[r["question_id"]][lead]}}} for r in records]
        items += A57.rotation_items(moved, infos, seed=args.seed)
        salt = f"a57-simple:{tag}:judge1:{args.seed}:{A57.sha256_text(json.dumps(replies, sort_keys=True))[:12]}"
        extra = {"empty": empty, "rotated_from": lead}
    else:
        k1 = A57.read_json(draw_key(tag, 1))
        if k1 is None:
            raise SystemExit("judge 2 is drawn from judge 1's labels: no judge 1 key")
        labels1, state1 = A57.judge_labels(1, k1, checks_dir(tag))
        if not state1["complete"]:
            raise SystemExit(f"judge 1 is not done: {state1}")
        items, drawn = judge2_items(labels1, infos, baseline_labels(records), seed=args.seed)
        salt = f"a57-simple:{tag}:judge2:{secrets.token_hex(8)}"
        extra = {"drawn": drawn, "key1": {"path": str(draw_key(tag, 1)), "sha256": S1.sha256_file(draw_key(tag, 1))}}
    sheets = A57.assign_sheets(items, size=A57.SHEET_SIZE, seed=salt)
    key = {"row": "A57-simple", "draw": tag, "arms": arms, "judge": args.judge, "salt": salt, "seed": args.seed,
           "fingerprint": A57.judging_fingerprint(), "official": A57.OFFICIAL,
           "runs": {a: S1.sha256_file(ROOT / f"{args.out}-run-{a}.json") for a in arms},
           "run_paths": {a: A57.rel(ROOT / f"{args.out}-run-{a}.json") for a in arms},
           "how": A57.JUDGE_HOW if args.judge == 1 else A57.JUDGE2_HOW, "sheets": {}, **extra}
    A57.write_sheets(sheets, infos, controls, judge=args.judge, salt=salt, key=key, out_dir=out_dir)
    S1.write_json(kp, key)
    n = sum(v["n_items"] for v in key["sheets"].values())
    say(f"draw {tag}, judge {args.judge}: {len(sheets)} sheets, {n} items under {out_dir}; the key at {kp}")
    return key


def label_check(args) -> dict:
    """``--mode label-check``: A57's own check of one sheet's labels against its draw's key, its record then moved
    from beside the sheets to `checks_dir`."""
    tag = draw_tag(E.csv(args.arms))
    out = A57.mode_label_check(argparse.Namespace(judge=args.judge, key=str(draw_key(tag, args.judge)),
                                                  sheet=args.sheet, labels=args.labels, out_dir=draw_dir(tag)))
    written = A57.judged_path(args.judge, int(args.sheet), draw_dir(tag))
    kept = A57.judged_path(args.judge, int(args.sheet), checks_dir(tag))
    kept.parent.mkdir(parents=True, exist_ok=True)
    written.replace(kept)
    say(f"the label check is kept at {kept}, beside the keys")
    return out


def draw_state(tag: str) -> dict:
    """One draw's judging, as `a57_longmemeval.judging_state` reads A57's: both judges complete on current versions,
    every sheet's controls holding, the rotation mutant at most 3 yes, kappa at least 0.6. ``merged`` only if it
    stands."""
    k1, k2 = (A57.read_json(draw_key(tag, j)) for j in (1, 2))
    if k1 is None:
        return {"stands": False, "why": "judge 1's sheets are not drawn"}
    if k1.get("fingerprint") != A57.judging_fingerprint():
        return {"stands": False, "why": "A57's templates or judging code changed after the draw"}
    paths = k1.get("run_paths") or {}               # draws before 2026-10-26 ran at the default --out
    moved = [a for a, sha in (k1.get("runs") or {}).items()
             if S1.sha256_file(A57.under(paths.get(a, f"{OUT}-run-{a}.json"))) != sha]
    if moved:
        return {"stands": False, "why": f"the run of {moved} is not the one its replies were drawn from (a later run "
                                        "wrote over it): the labels belong to replies that are gone"}
    labels1, state1 = A57.judge_labels(1, k1, checks_dir(tag))
    if not state1["complete"] or k2 is None:
        return {"stands": False, "judge1": state1, "why": "judge 1 incomplete" if not state1["complete"]
                else "judge 2's sheets are not drawn"}
    if (k2.get("key1") or {}).get("sha256") != S1.sha256_file(draw_key(tag, 1)):
        return {"stands": False, "judge1": state1, "why": "judge 1's key changed after judge 2 was drawn: judge 2's "
                                                          "items point at labels that are gone"}
    labels2, state2 = A57.judge_labels(2, k2, checks_dir(tag))
    merged, reading = A57.merge_labels(labels1, labels2, k1.get("empty"))
    out = {"arms": k1["arms"], "judge1": state1, "judge2": state2, **reading, "drawn": k2.get("drawn")}
    why = ([] if state2["complete"] else ["judge 2 incomplete"]) \
        + ([] if reading["rotation"]["holds"] else [f"the rotation mutant: {reading['rotation']['yes']} judged yes"]) \
        + ([f"kappa {reading['kappa']['value']} under {A57.KAPPA_MIN}"] if reading["kappa"]["holds"] is False else [])
    return {**out, "stands": not why, "why": "; ".join(why) or None, "merged": merged if not why else None}


def gate_of(answerable_minus_c: dict, abstention: dict) -> dict:
    """`GATE` for one candidate, from its paired answerable difference with C and its abstention cell."""
    p = answerable_minus_c
    beats = p.get("lo") is not None and p["lo"] > 0 and p.get("sign_test_p", 1.0) < 0.05
    e2 = abstention.get("value") is not None and abstention["value"] >= E2_BAR
    return {"answerable_minus_C": p, "abstention": abstention, "beats_C": beats, "e2_holds": e2,
            "clears": beats and e2}


def judged(args) -> dict:
    """``--mode judged``: every standing draw's labels (candidates strict, Rg lenient) beside A57's (C lenient as the
    line to beat, C strict as A57 published it, S, F-C and Co), per stratum, the answerable pool and all 140, the
    candidates paired against C and S, and `GATE` read for each candidate."""
    records = A57.read_jsonl(ROOT / RECORDS)
    product = a57_labels(records)
    labels = {k: v for k, v in relabel(product, ()).items() if k[0] in COMMITTED}
    labels.update({("C-strict", qid): v for (arm, qid), v in relabel(product, A57.STRICT).items() if arm == "C"})
    tags = E.csv(args.draws) if args.draws else sorted(
        p.name[len("a57-simple-"):-len("-judge1-key.json")] for p in KEYS.glob("a57-simple-*-judge1-key.json"))
    draws = {}
    for tag in tags:
        st = draw_state(tag)
        merged = st.pop("merged", None)
        if merged is not None:
            labels.update({k: v for k, v in relabel(merged, CANDIDATES).items() if k[0] in st["arms"]})
        draws[tag] = st
    scores: dict[str, dict[str, int]] = defaultdict(dict)
    for (arm, qid), lab in labels.items():
        scores[qid][arm] = int(lab == A57.YES)
    present = sorted({arm for arm, _ in labels}, key=lambda a: (a not in ARMS, a))
    cells = {arm: A57.arm_cells(scores, arm, records, boot=args.boot, seed=S1.SEED) for arm in present}
    paired, gate = {}, {}
    for arm in (a for a in CANDIDATES if a in present):
        for base in (BASELINE, "C-strict", "S"):
            paired[f"{arm}-{base}"] = A57.paired_cells(scores, arm, base, records, boot=args.boot, seed=S1.SEED)
        gate[arm] = gate_of(paired[f"{arm}-{BASELINE}"]["answerable"], cells[arm]["abstention"])
    if R in present and R3 in present:
        paired[f"{R3}-{R}"] = A57.paired_cells(scores, R3, R, records, boot=args.boot, seed=S1.SEED)
    out = {"what": "A57's 140 past-window questions judged with A57's own protocol: plain Qwen3 shown a plain search's "
                   "8 exchanges (R), R3's hybrid 8 and decline line (R3, what ships) or the gold exchanges (Rg, the "
                   "ceiling in their format), beside A57's labels of the shipped line C, S, the floor F-C and Co",
           "caveat": "the judges are fresh Claude agents applying LongMemEval's prompts, not gpt-4o; the candidates "
                     "were built and judged by Claude agents of one project", "gate": GATE, "floor": "F-C",
           "ceiling": RG, "baseline": f"{BASELINE} (A57's labels, any judge's yes)", "draws": draws, "cells": cells,
           "paired": paired, "verdict": gate}
    S1.write_json(ROOT / args.judged_out, out)
    for tag, st in draws.items():
        say(f"draw {tag}: {'stands' if st['stands'] else 'does not stand: ' + str(st['why'])}")
    for arm, g in gate.items():
        p = g["answerable_minus_C"]
        say(f"{arm}: answerable {cells[arm]['answerable']['value']} against C's {cells[BASELINE]['answerable']['value']}"
            f" (paired {p['value']} [{p['lo']}, {p['hi']}], sign test {p.get('sign_test_p')}); abstention "
            f"{g['abstention']['value']}; clears the gate: {g['clears']}")
    say(f"judged: {args.judged_out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("plan", "run", "summary", "judge-sheets", "label-check", "judged", "dev-sample"),
                    default="summary")
    ap.add_argument("--arms", default="R,Rg", help="run: the arms to answer; judging: the draw's arms")
    ap.add_argument("--sample", default=A57.SAMPLE, help="the question set: A57's (the gate's) or the dev set")
    ap.add_argument("--k", type=int, default=K, help="run: the exchanges R and R3 show")
    ap.add_argument("--batch", type=int, default=BATCH, help="run: questions a generate call (1 for k=16's prompts)")
    ap.add_argument("--dev-sample-out", default=DEV_SAMPLE)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--checkpoint", default=S1.CHECKPOINT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", default=OUT + ".json")
    ap.add_argument("--plan-out", default=OUT + "-plan.json")
    ap.add_argument("--cache", default="", help="plan: an .npz key cache, saved every 20 questions")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pace", type=float, default=0.0)
    ap.add_argument("--read-every", type=float, default=0.5)
    ap.add_argument("--start-below", type=float, default=0.0)
    ap.add_argument("--cool-at", type=float, default=S1.COOL_AT)
    ap.add_argument("--cool-to", type=float, default=S1.COOL_TO)
    ap.add_argument("--stop-at", type=float, default=S1.STOP_AT)
    ap.add_argument("--max-wait", type=float, default=S1.MAX_WAIT)
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--judge", type=int, choices=(1, 2), default=1)
    ap.add_argument("--sheet", type=int, default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--redraw", type=int, default=None)
    ap.add_argument("--seed", type=int, default=A57.SEED)
    ap.add_argument("--draws", default="", help="judged: the draws to read (default: every draw with a judge 1 key)")
    ap.add_argument("--boot", type=int, default=A57.N_BOOT)
    ap.add_argument("--judged-out", default=JUDGED)
    args = ap.parse_args(argv)
    if bad := [a for a in E.csv(args.arms) if a not in ARMS]:
        raise SystemExit(f"--arms takes R, Rg and R3, got {bad}")
    if args.mode == "plan":
        return plan(args)
    if args.mode == "run":
        return run(args)
    if args.mode == "dev-sample":
        dev_sample(args)
        return 0
    if args.mode == "judge-sheets":
        judge_sheets(args)
        return 0
    if args.mode == "label-check":
        return 0 if label_check(args)["valid"] else 1
    if args.mode == "judged":
        judged(args)
        return 0
    S1.write_json(ROOT / args.summary, summary(args))
    say(f"summary: {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
