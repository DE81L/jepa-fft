"""The LCB comparand runs — the registered ladder's executor (scripts/lcb_comparand.py).

docs/plan/lcb-comparands.md is the registration (written before any comparand reply): the
comparand models answer THE SAME pinned release_v6 problems, THE SAME official prompt and
extraction, THE SAME scoring path — and the read scores BOTH reply files in one process and
emits the per-problem paired table with an exact McNemar, which is the only thing that
licenses "beats model Y" words. This script imports jepa-second's lcb_v6 functions and
edits none of them.

Generation runs the HF path (the repo's evalmodel convention: nf4 4-bit, chat model,
greedy) — the runtime confound the registration states on every row: our row decoded on
llama.cpp q8_0 + DSpark, the comparand on HF nf4. Comparands have no MiniCPM-style thinking
mode; the row's mode is "chat" and says so.

The pair reader, since the rungs' cold read (2026-12-03), holds in code what the registration
said in prose. A fault of the scoring path (-1, -5) is never a verdict: each row carries its
flag, the pairs with one are left out of the table and said, and a side whose every verdict is
a fault refuses. The two sides must be one mode, one budget, one sampler, one stream, the same
messages on every common task, and a full window (or `--min-common`). The registration's
margins are bars (`--bar NAME:A:B`, `NAME:A:B:toward-ours`): a change we have measured moves A
verdicts of B, and a pair whose margin lies within that share of its own tasks gives no word
of beats -- "NOT SEPARATED (inside the drafter's effect: margin M, bar B)". A pair that claims
one sitting for both sides (`--same-day`) is checked from the rows' request times, and where it
is false it is read as a committed pair, the lean's bar carried (`--committed-bar`). And a
comparand that gives the official extraction no code on many a finished reply is a format
failure, never a capability reading (decision 90): with `--format-tolerant` its rows are scored
again with the outer fence removed (`lcb_v6.unwrap_reply`), and where the failure is declared
that pair gives the word, said with "a format failure" and the official pair's said beside it.

    .venv/bin/python scripts/lcb_comparand.py --mode gen --model Qwen/Qwen2.5-Coder-3B-Instruct \
        --data-dir runs/lcb-v6-data --out runs/lcb-comparand/qwen25-coder3b/replies.jsonl --limit 2
    .venv/bin/python scripts/lcb_comparand.py --mode read \
        --ours docs/log/eval/lcb-v6-minicpm5/replies.jsonl \
        --replies runs/lcb-comparand/qwen25-coder3b/replies.jsonl \
        --data-dir runs/lcb-v6-data --json docs/log/frontier/lcb-comparand-qwen25-coder3b.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import lcb_v6 as L  # jepa-second's harness: data, prompt, extraction, scoring, intervals

MODE = "chat"  # a comparand's plain chat behaviour; stated on every row
SITTING_GAP_S = 2 * 3600        # no pause longer than this between two requests of one sitting
FORMAT_FAILURE_ABOVE = 5.0      # percent of FINISHED replies giving the official extraction no code


def say(message: str) -> None:
    print(f"[lcb-comparand] {message}", flush=True)


def done_keys(out: Path) -> set:
    have = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                have.add(json.loads(line)["question_id"])
            except (ValueError, KeyError):
                continue
    return have


def gen(args) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    problems = L.load_heads(Path(args.data_dir), limit=args.limit)
    if args.smoke:
        problems = problems[:2]
    out = Path(args.out)
    have = done_keys(out)
    todo = [p for p in problems if p["question_id"] not in have]
    if not todo:
        say(f"{out} holds every row already; nothing to decode")
        return 0
    say(f"{args.model}: {len(todo)} problems to decode ({len(have)} done), mode {MODE}, "
        f"greedy, max-new {args.max_new}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, load_in_4bit=True, device_map="auto")
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(out, "a", encoding="utf-8") as fh:
        for n, problem in enumerate(todo, start=1):
            text = tok.apply_chat_template(L.build_messages(problem), tokenize=False,
                                           add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(model.device)
            t1 = time.monotonic()
            got = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new,
                                 pad_token_id=tok.eos_token_id)
            reply = tok.decode(got[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            new_tokens = int(got.shape[1] - inputs.input_ids.shape[1])
            row = {"question_id": problem["question_id"], "mode": MODE, "model": args.model,
                   "runtime": "HF transformers, nf4 4-bit, greedy",
                   "decoding": {"temperature": 0, "top_p": 1, "max_new_tokens": args.max_new},
                   "messages": L.build_messages(problem), "reply": reply,
                   "new_tokens": new_tokens, "finish": "length" if new_tokens >= args.max_new else "stop",
                   "seconds": round(time.monotonic() - t1, 2),
                   "extracted": L.extract_code(reply)}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 25 == 0 or n == len(todo):
                rate = n / max(time.monotonic() - t0, 1e-9)
                say(f"  {n}/{len(todo)} replies, {rate:.2f} rows/s, "
                    f"eta {(len(todo) - n) / max(rate, 1e-9) / 3600:.1f} h, last {row['seconds']} s")
    return 0


def exact_mcnemar(won: int, lost: int) -> float:
    """Two-sided exact McNemar: the binomial tail over the discordant pairs, doubled."""
    n = won + lost
    if n == 0:
        return 1.0
    k = min(won, lost)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def rows_of(path: Path) -> list[dict]:
    """The rows of a replies file, split the way the harness wrote them: one JSON document a line. (`str.splitlines`
    also splits on U+2028, U+2029 and U+0085, which a reply may hold inside a string, since rows are written with
    `ensure_ascii=False`: the pair would die after the GPU hours on one such character.)"""
    return list(L.iter_lines_of_replies(path))


def parse_bar(text: str) -> dict:
    """`NAME:A:B`, or `NAME:A:B:toward-ours`: a change we have measured moves A verdicts of B (the drafter 13 of
    120; the day's lean 8 of 160), and a pair whose margin lies within that share of its own tasks is not told
    from that change. `toward-ours`: the change acts in our favour, so it bars only a word for us."""
    parts = text.split(":")
    if (len(parts) not in (3, 4) or not parts[1].isdigit() or not parts[2].isdigit() or int(parts[2]) == 0
            or (len(parts) == 4 and parts[3] != "toward-ours")):
        raise argparse.ArgumentTypeError(f"no bar: {text!r} (NAME:A:B, or NAME:A:B:toward-ours)")
    return {"name": parts[0], "moved": int(parts[1]), "of": int(parts[2]), "toward_ours": len(parts) == 4}


def bars_at(bars, n: int) -> list[dict]:
    """Each bar as a count on this pair's tasks: floor(A * n / B) -- 13 of 120 is 114 on 1,055."""
    if not n:
        return []
    return [{**b, "bound": math.floor(b["moved"] * n / b["of"])} for b in (bars or [])]


def verdict_of(won: int, lost: int, p: float, ours95, theirs95, bars=(), scored_pairs: int | None = None,
               window: int | None = None) -> tuple[str, str]:
    """A pair's word and its gloss. First, the window (the re-reads, 2): with fewer scored pairs than the window --
    pairs left out for a fault of the path -- there is NO comparison word, not LEVEL either: 1,000 comparand
    verdicts faulted once left 55 scored pairs, and 20 to 20 on them read LEVEL. Then the registration's four words
    (below), and the margins in code (the rungs' cold read, G3 and L2): with the margin inside a bar there is no
    word of beats, whichever way it runs, and inside a bar toward ours no word FOR us; a margin measured on few
    pairs is no margin, and the bars shrink with them."""
    margin = won - lost
    if scored_pairs is not None and window is not None and scored_pairs < window:
        return (f"NOT SEPARATED ({scored_pairs} scored pairs of the window's {window}: no comparison word)",
                f"won {won}, lost {lost}, exact McNemar p {p:.3g}, on {scored_pairs} scored pairs: the window is "
                f"not scored whole, and a word on few pairs is no word")
    if p < 0.05 and won != lost:
        for_us = won > lost
        inside = [b for b in bars if abs(margin) <= b["bound"] and (for_us or not b["toward_ours"])]
        if inside:
            names = " and ".join(f"the {b['name']}'s" for b in inside) + " effect"
            widest = max(inside, key=lambda b: b["bound"])
            return (f"NOT SEPARATED (inside {names}: margin {margin}, bar {widest['bound']})",
                    f"the margin {margin} lies inside {names} ({', '.join(str(b['bound']) for b in inside)} of the "
                    f"pair's tasks): no word of beats")
        return ("OURS BEATS" if for_us else "COMPARAND BEATS OURS"), (
            f"won {won}, lost {lost}, exact McNemar p {p:.3g}: the margin {margin} is outside every bar")
    if p >= 0.05 and ours95 and theirs95 and ours95[0] <= theirs95[1] and theirs95[0] <= ours95[1]:
        return "LEVEL", f"p {p:.3g} and the 95% intervals overlap ({ours95} against {theirs95})"
    return "NOT SEPARATED", f"won {won}, lost {lost}, exact McNemar p {p:.3g}, and the 95% intervals do not overlap"


def verdict_word(won: int, lost: int, p: float, ours95, theirs95, bars=(), scored_pairs: int | None = None,
                 window: int | None = None) -> str:
    """A pair's word, one of the registration's four (docs/plan/lcb-comparands.md, the bars): OURS BEATS when
    more tasks are won than lost at p < 0.05; COMPARAND BEATS OURS the same way round; LEVEL when p is at or
    above 0.05 AND the two 95% intervals overlap; NOT SEPARATED otherwise. Until 2026-11-27 the printed line
    said "NOT SEPARATED" for a significant loss and "LEVEL" on p alone, so the job's last line, the one the
    room reads, would have been wrong while the artefact was right (the comparand job's cold read). Since
    2026-12-03 a margin inside one of `bars` (counts on this pair's tasks) is NOT SEPARATED, and says which; and
    so is every word on fewer scored pairs than the window."""
    return verdict_of(won, lost, p, ours95, theirs95, bars, scored_pairs, window)[0]


def pair_counts(common: list[str], ours_v: dict, theirs_v: dict, ours_f: dict | None = None,
                theirs_f: dict | None = None) -> dict:
    """The paired table over the tasks both answered, each with two verdicts that are not faults of the scoring
    path; the pairs with a fault are said and never counted. A fault is a False verdict in the scoring, and
    before this 20 of them on the comparand's side read OURS BEATS at p 2e-06 (the rungs' cold read, L3)."""
    ours_f, theirs_f = ours_f or {}, theirs_f or {}
    ok = [q for q in common if not ours_f.get(q) and not theirs_f.get(q)]
    won = sum(1 for q in ok if ours_v[q] and not theirs_v[q])
    lost = sum(1 for q in ok if theirs_v[q] and not ours_v[q])
    return {"common": len(common), "scored_pairs": len(ok), "pairs_with_a_fault": len(common) - len(ok),
            "pairs_with_a_fault_ids": [q for q in common if q not in set(ok)],
            "ours_only_pass": won, "comparand_only_pass": lost,
            "both_pass": sum(1 for q in ok if ours_v[q] and theirs_v[q]),
            "both_fail": sum(1 for q in ok if not ours_v[q] and not theirs_v[q]),
            "exact_mcnemar_p": round(exact_mcnemar(won, lost), 6)}


def _cell(verdicts: dict, faults: dict | None, seed: int) -> dict:
    """A side's pass@1 and interval over its rows without a fault."""
    flags = [v for q, v in verdicts.items() if not (faults or {}).get(q)]
    return {"n": len(flags), "pass@1": round(100 * sum(flags) / len(flags), 2) if flags else None,
            "bootstrap95": L.bootstrap_interval(flags, seed=seed) if flags else None}


def pair_artefact(args, ours_rows: list[dict], theirs_rows: list[dict], ours_v: dict, theirs_v: dict,
                  ours_f: dict | None = None, theirs_f: dict | None = None) -> dict:
    """The pair's record from the two verdict tables, and its word; `flag` is written only when the pair carries
    one (a licence that keeps a comparand's rows off every page). The bars are `args.bars`, and, where the pair is
    against committed rows (`args._committed`, set by `read` from the rows), `args.committed_bars` too."""
    common = sorted(set(ours_v) & set(theirs_v))
    paired = pair_counts(common, ours_v, theirs_v, ours_f, theirs_f)
    bars = bars_at(getattr(args, "bars", None), paired["scored_pairs"])
    if getattr(args, "_committed", True):
        bars += bars_at(getattr(args, "committed_bars", None), paired["scored_pairs"])
    ours_cell, theirs_cell = _cell(ours_v, ours_f, args.seed), _cell(theirs_v, theirs_f, args.seed)
    out = {
        "what": "the registered LCB comparand pair (docs/plan/lcb-comparands.md): same pinned "
                "data, official prompt, extraction and scoring path, both files scored in one "
                "process; the paired table is the only license for 'beats model Y' words",
        "ours": {"replies": str(args.ours), "runtime": next((r.get("runtime") or r.get("spec") or
                "llama.cpp q8_0 + DSpark" for r in ours_rows), None), **ours_cell},
        "comparand": {"replies": str(args.replies), "model": theirs_rows[0].get("model") if theirs_rows else None,
                      "runtime": theirs_rows[0].get("runtime") if theirs_rows else None, **theirs_cell},
        "paired": paired,
        "confound": args.confound or ("the two runtimes differ (ours llama.cpp q8_0 + DSpark; the comparand HF nf4); "
                                     "the registration bars any comparison word inside the quantization spread"),
        "bars": {"beats": "won > lost AND p < 0.05", "level": "intervals overlap AND p >= 0.05"},
    }
    if bars:
        out["margin"] = {"won_minus_lost": paired["ours_only_pass"] - paired["comparand_only_pass"],
                         "bars": {b["name"]: b["bound"] for b in bars},
                         "committed_bars_applied": bool(getattr(args, "_committed", True) and getattr(args, "committed_bars", None))}
        out["bars"]["margins"] = ("a margin inside a bar gives no word of beats; a bar toward ours bars only a "
                                  "word for us")
    word, gloss = verdict_of(paired["ours_only_pass"], paired["comparand_only_pass"],
                             paired["exact_mcnemar_p"], ours_cell["bootstrap95"], theirs_cell["bootstrap95"], bars,
                             paired["scored_pairs"], getattr(args, "min_common", None))
    out["verdict"], out["verdict_gloss"] = word, gloss
    if args.flag:
        out["flag"] = args.flag
    return out


def side_facts(name: str, rows: list[dict]) -> dict:
    """One side of a pair as its rows say it: one mode, one budget, one sampler, one slot count, each task once,
    no smoke row, nothing sampled -- or a refusal naming the first thing that is otherwise."""
    if not rows:
        raise SystemExit(f"{name} holds no rows")
    if any(r.get("smoke") for r in rows):
        raise SystemExit(f"{name} holds smoke rows: a smoke is no side of a pair")
    if any((r.get("decoding") or {}).get("temperature") for r in rows):
        raise SystemExit(f"{name} holds sampled rows: both sides of a pair are greedy")
    ids = [r["question_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{name} holds a task twice: one row a task a side")
    one = lambda values: sorted({str(v) for v in values})
    models, ggufs = one(r.get("model") for r in rows), one(r.get("gguf") for r in rows)
    if len(models) != 1 or len(ggufs) != 1:
        raise SystemExit(f"{name} holds rows of several models or GGUFs (models {models}, GGUFs {ggufs}): a side is "
                         f"one model")
    modes, budgets = one(r.get("mode") for r in rows), one((r.get("decoding") or {}).get("max_tokens") for r in rows)
    temps, tops = one((r.get("decoding") or {}).get("temperature") for r in rows), one((r.get("decoding") or {}).get("top_p") for r in rows)
    if len(modes) != 1 or len(budgets) != 1 or len(temps) != 1 or len(tops) != 1:
        raise SystemExit(f"{name} is not one decode: modes {modes}, budgets {budgets}, samplers {temps}/{tops}")
    return {"mode": modes[0], "budget": budgets[0], "temperature": temps[0], "top_p": tops[0],
            "slots": L.slot_count_of(rows), "rows": len(rows), "model": models[0], "gguf": ggufs[0]}


def check_pair(ours_rows: list[dict], theirs_rows: list[dict], min_common: int) -> dict:
    """That the two files can be read as one pair: the same mode, budget, sampler and slot count on both sides,
    single-stream, the same messages on every common task, and a full window. Raises on the first thing that makes
    them no pair, naming it; returns what it checked (the rungs' cold read, L3)."""
    o, t = side_facts("our side", ours_rows), side_facts("the comparand's side", theirs_rows)
    for key, words in (("mode", "in other modes"), ("budget", "at other budgets"),
                       ("temperature", "with other samplers"), ("top_p", "with other samplers"),
                       ("slots", "on other slot counts")):
        if o[key] != t[key]:
            raise SystemExit(f"the two sides are {words} (ours {o[key]}, the comparand {t[key]}): a pair is same-{key}")
    if o["slots"] != 1:
        raise SystemExit(f"both sides are on {o['slots']} slots: a pair's sides are single-stream")
    ours_by, theirs_by = {r["question_id"]: r for r in ours_rows}, {r["question_id"]: r for r in theirs_rows}
    common = sorted(set(ours_by) & set(theirs_by))
    other = [q for q in common if (ours_by[q].get("messages") or None) != (theirs_by[q].get("messages") or None)]
    if other:
        raise SystemExit(f"the two sides sent other messages on {len(other)} tasks (first {other[:4]}): a pair asks "
                         f"both the same")
    if len(common) < min_common:
        raise SystemExit(f"the pair covers {len(common)} tasks, under the {min_common} of a full-window pair")
    return {"mode": o["mode"], "budget": o["budget"], "sampler": {"temperature": o["temperature"], "top_p": o["top_p"]},
            "slots": 1, "same_messages_on": len(common), "min_common": min_common,
            "rows": {"ours": o["rows"], "comparand": t["rows"]},
            "one_model_each": {"ours": o["model"], "comparand": t["model"]},
            "gguf_each": {"ours": o["gguf"], "comparand": t["gguf"]}}


def _utc(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(timespec="seconds")


def sitting(rows: list[dict]) -> dict | None:
    """When a side's requests were made, from its rows' own request times; None where a row carries none (the
    committed rows do not)."""
    times = sorted(r["request_at"] for r in rows if isinstance(r.get("request_at"), (int, float)))
    if not times or len(times) != len(rows):
        return None
    return {"first_request_utc": _utc(times[0]), "last_request_utc": _utc(times[-1]),
            "span_h": round((times[-1] - times[0]) / 3600, 2),
            "largest_gap_min": round(max((b - a for a, b in zip(times, times[1:])), default=0) / 60, 1)}


def starts_of(path: Path) -> int | None:
    """The starts a file's account names (the harness appends one record a start); None with no account."""
    account = path.with_name(path.stem + ".run.json")
    if not account.exists():
        return None
    records = L.read_run_records(account)
    return len(records) if records else None


def same_day_evidence(ours_rows: list[dict], theirs_rows: list[dict], ours_path: Path, theirs_path: Path) -> dict:
    """Whether the two sides were decoded in ONE SITTING: each with one start, and no pause over two hours between
    the consecutive requests of either side -- read from the rows' request times and the accounts beside their
    files. It is the claim a same-day pair makes; a nightly pause between or inside the decodes makes it false,
    and the pair is then read as a committed pair, the lean carried (the rungs' cold read, G4). None where a
    side's rows carry no request times, as the committed rows do not."""
    o, t = sitting(ours_rows), sitting(theirs_rows)
    os_, ts = starts_of(ours_path), starts_of(theirs_path)
    out = {"ours": {**(o or {}), "starts": os_}, "theirs": {**(t or {}), "starts": ts},
           "rule": "each side one start, and no gap over two hours between the consecutive requests of either side"}
    if o is None or t is None:
        out["same_day"] = None
        return out
    merged = sorted(r["request_at"] for r in ours_rows + theirs_rows)
    gap = max((b - a for a, b in zip(merged, merged[1:])), default=0)
    out["largest_gap_min"] = round(gap / 60, 1)
    out["same_day"] = (os_ == 1 and ts == 1 and gap <= SITTING_GAP_S)
    return out


def is_format_failure(shape: dict, above_percent: float) -> bool:
    """Many a FINISHED reply gives the official extraction no code: the model writes its answer where the
    extraction does not look. Decision 90: reported as a format failure, never scored as incapacity."""
    return bool(shape["finished_rows"]) and 100 * shape["finished_rows_without_code"] / shape["finished_rows"] > above_percent


FORMAT_FAILURE_WORD = "NOT SEPARATED (a format failure)"


def read(args) -> int:
    from concurrent.futures import ProcessPoolExecutor

    ours_rows = rows_of(Path(args.ours))
    if args.ours_mode:
        # one mode of ours when our file holds two: the pair is same-mode, and the file lists a mode's rows
        # in problem order, so without this the think row would answer for the no-think one
        kept = [r for r in ours_rows if r.get("mode") == args.ours_mode]
        if not kept:
            raise SystemExit(f"{args.ours} holds no rows in mode {args.ours_mode!r}")
        ours_rows = kept
    theirs_rows = rows_of(Path(args.replies))
    controls = check_pair(ours_rows, theirs_rows, args.min_common)
    same = (same_day_evidence(ours_rows, theirs_rows, Path(args.ours), Path(args.replies))
            if args.same_day else None)
    # a pair against committed rows carries the lean's bar; so does one meant to be same-day when the rows say
    # it is not (a nightly pause between or inside the decodes)
    args._committed = not (same is not None and same["same_day"] is True)
    shape = L.reply_shape(theirs_rows)
    failure = is_format_failure(shape, args.format_failure_above)

    wanted = {r["question_id"] for r in ours_rows} | {r["question_id"] for r in theirs_rows}
    scratch = Path(args.data_dir) / "comparand-read-scratch"
    say(f"streaming payloads for {len(wanted)} problems ...")
    found = L.write_payloads(Path(args.data_dir), wanted, scratch)
    if found != len(wanted):
        raise SystemExit(f"{len(wanted) - found} question ids are not in release_v6")

    tasks, keys = [], []
    for which, rows in (("ours", ours_rows), ("theirs", theirs_rows)):
        for row in rows:
            tasks.append((scratch / f"{row['question_id']}.json", row["extracted"], L.TEST_TIMEOUT))
            keys.append((which, row["question_id"], False))
    if args.format_tolerant:
        # the same rows with the comparand's outer fence removed, then the official extraction
        for row in theirs_rows:
            tasks.append((scratch / f"{row['question_id']}.json", L.inner_code(row), L.TEST_TIMEOUT))
            keys.append(("theirs", row["question_id"], True))
    say(f"scoring {len(tasks)} replies ({len(ours_rows)} ours, {len(theirs_rows)} comparand"
        + (f", {len(theirs_rows)} of them again format-tolerant" if args.format_tolerant else "") + f"), "
        f"{args.workers} workers ...")
    verdicts, faults = {}, {}
    t0 = time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (results, metadata) in enumerate(pool.map(L._score_task, tasks, chunksize=1)):
                verdicts[i] = all(r is True for r in results)
                faults[i] = L.is_scoring_fault(results, metadata)
                if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                    rate = (i + 1) / (time.monotonic() - t0)
                    say(f"  {i + 1}/{len(tasks)} scored, {rate:.1f} rows/s")
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)

    tables = {"ours": {}, "theirs": {}, "theirs_unwrapped": {}}
    flags = {k: {} for k in tables}
    for i, (which, qid, unwrapped) in enumerate(keys):
        name = "theirs_unwrapped" if unwrapped else which
        tables[name][qid] = verdicts[i]
        flags[name][qid] = faults[i]
    for name, table in tables.items():
        scored = [flags[name][q] for q in table]
        if scored and all(scored):
            raise SystemExit(f"every verdict on the {'comparand' if name != 'ours' else 'our'} side is a fault of "
                             f"the scoring path ({len(scored)} of {len(scored)}; {name}): a fault of the path, not a "
                             f"reading, and no word is written")

    out = pair_artefact(args, ours_rows, theirs_rows, tables["ours"], tables["theirs"], flags["ours"], flags["theirs"])
    out["controls"] = controls
    out["comparand"]["reply_shape"] = shape
    out["format"] = {"failure_above_percent": args.format_failure_above, "format_failure": failure,
                     "rule": "finished replies whose official extraction is empty, in percent"}
    if same is not None:
        out["same_day"] = same
    if args.carries_the_word:
        out["carries_the_word"] = True
    tolerant = None
    if args.format_tolerant:
        tolerant_rows = [{**r, "extracted": L.inner_code(r)} for r in theirs_rows]
        tolerant = pair_artefact(args, ours_rows, tolerant_rows, tables["ours"], tables["theirs_unwrapped"],
                                 flags["ours"], flags["theirs_unwrapped"])
        tolerant["comparand"]["reply_shape"] = L.reply_shape(tolerant_rows)
        out["format"]["format_tolerant_reply_shape"] = tolerant["comparand"]["reply_shape"]
        out["format"]["cured_by_unwrap"] = not is_format_failure(tolerant["comparand"]["reply_shape"], args.format_failure_above)
    if failure:
        k, f, w = shape["finished_rows_without_code"], shape["finished_rows"], shape["wrapped_replies"]
        why = f"through the official extraction the comparand gives no code on {k} of its {f} finished rows ({w} wrapped)"
        if tolerant is not None:
            # the word, if there is one, is the format-tolerant pair's: ITS numbers at the top level and on the
            # line. The official pair's is said beside them with NO word of its own, on the no-word path as on the
            # other (the third read, 2): a format failure declared, its table is not a reading
            official = {"what": "the pair through the official extraction, said beside the format-tolerant one",
                        "comparand": out["comparand"], "paired": out["paired"], "margin": out.get("margin"),
                        "verdict": FORMAT_FAILURE_WORD, "verdict_gloss": f"a format failure: {why}; no word"}
            out["official_extraction"] = official
            out["comparand"], out["paired"] = tolerant["comparand"], tolerant["paired"]
            out["margin"] = tolerant.get("margin")
            out["verdict"], out["verdict_gloss"] = tolerant["verdict"], tolerant["verdict_gloss"]
            out["extraction_giving_the_numbers"] = (
                "format-tolerant: the comparand's rows with their outer fence removed (lcb_v6.unwrap_reply), then the "
                "official extraction; a cut row keeps its official extraction")
            tshape = tolerant["comparand"]["reply_shape"]
            still = tshape["finished_rows_without_code"]
            if not out["format"]["cured_by_unwrap"]:
                out["verdict"] = (f"NOT SEPARATED (a format failure the unwrap does not cure: {still} of its "
                                  f"{tshape['finished_rows']} finished rows still give no code)")
                out["verdict_gloss"] = (
                    f"{out['verdict_gloss']}; A FORMAT FAILURE THE UNWRAP DOES NOT CURE: {why}, and {still} of "
                    f"{tshape['finished_rows']} still after it: no word of beats")
                out["said_with"] = "a format failure the unwrap does not cure"
            else:
                out["verdict_gloss"] = (
                    f"; SAID WITH A FORMAT FAILURE: {why}, a shape decision 90 refuses to score as incapacity; "
                    f"{still} of {tshape['finished_rows']} still after the unwrap. The numbers and the word are the "
                    f"format-tolerant pair's; the official pair's table is said beside them and carries no word")
                out["said_with"] = "a format failure"
        else:
            out["verdict"] = FORMAT_FAILURE_WORD
            out["verdict_gloss"] = (f"a format failure: {why}; no word of beats until the format-tolerant pair is "
                                    f"read beside it")
            out["said_with"] = "a format failure"
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    paired = out["paired"]
    beside = ""
    if "official_extraction" in out:
        o = out["official_extraction"]
        beside = (f"; the official extraction's pair beside: {o['paired']['ours_only_pass']}-"
                  f"{o['paired']['comparand_only_pass']}, p {o['paired']['exact_mcnemar_p']:.4f} (a format failure, "
                  f"no word)")
    say(f"{'THE WORD' if args.carries_the_word else 'said beside'}: ours {out['ours']['pass@1']} vs comparand "
        f"{out['comparand']['pass@1']} on {paired['scored_pairs']} scored pairs of {paired['common']} common; "
        f"paired {paired['ours_only_pass']}-{paired['comparand_only_pass']}, p {paired['exact_mcnemar_p']:.4f} "
        f"-> {out['verdict']}"
        + (f" ({out['said_with']})" if out.get("said_with") else "")
        + (f"; same day: {same['same_day']}" if same is not None else "")
        + (f"; {paired['pairs_with_a_fault']} pair(s) with a fault, left out" if paired["pairs_with_a_fault"] else "")
        + beside)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The parser by name, so a job config's argv runs through it in a test."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True, choices=["gen", "read"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--data-dir", default="runs/lcb-v6-data")
    ap.add_argument("--out", default="runs/lcb-comparand/qwen25-coder3b/replies.jsonl")
    ap.add_argument("--ours", default="docs/log/eval/lcb-v6-minicpm5/replies.jsonl")
    ap.add_argument("--replies", default="runs/lcb-comparand/qwen25-coder3b/replies.jsonl")
    ap.add_argument("--json", default="docs/log/frontier/lcb-comparand-qwen25-coder3b.json")
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    # the pair's two clauses, said for the pair that runs: our rows keep one mode when the file holds two
    # (a no-think comparand pairs with our no-think rows, never with the think row the file lists last), and the
    # confound is the pair's own (the default is the HF-path comparand's; a GGUF comparand runs on our runtime)
    ap.add_argument("--ours-mode", default="", help="keep only our rows in this mode (empty: every row)")
    ap.add_argument("--confound", default="")
    # a licence that keeps the comparand's rows off every page travels on the pair's artefact, not as a clause
    # inside the free-text confound (the comparand job's cold read, 2026-11-27)
    ap.add_argument("--flag", default="", help="written to the pair's artefact as `flag` when set (a licence line)")
    # the registration's margins, in code (the rungs' cold read, 2026-12-03)
    ap.add_argument("--bar", dest="bars", action="append", type=parse_bar,
                    help="NAME:A:B, or NAME:A:B:toward-ours: a measured change moves A verdicts of B; a pair's "
                         "margin inside that share of its tasks gives no word of beats")
    ap.add_argument("--committed-bar", dest="committed_bars", action="append", type=parse_bar,
                    help="as --bar, on a pair against committed rows (and on a --same-day pair whose rows say it "
                         "is not one): the day's lean")
    ap.add_argument("--same-day", action="store_true",
                    help="the pair claims both sides were decoded in one sitting; checked from the rows")
    ap.add_argument("--carries-the-word", action="store_true",
                    help="this pair's artefact gives the word; a pair without it is said beside")
    ap.add_argument("--format-tolerant", action="store_true",
                    help="score the comparand's rows again with their outer fence removed; where the official "
                         "extraction is a format failure, that pair gives the word")
    ap.add_argument("--format-failure-above", type=float, default=FORMAT_FAILURE_ABOVE,
                    help="finished replies giving the official extraction no code, in percent, above which the "
                         "comparand's row is a format failure")
    ap.add_argument("--min-common", type=int, default=L.RELEASE_COUNT,
                    help="the tasks both sides must answer: a pair under it is no full-window pair")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(gen(args) if args.mode == "gen" else read(args))


if __name__ == "__main__":
    main()
