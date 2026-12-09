#!/usr/bin/env python3
"""Where a thinking row's answer tokens go after its think block (jepa-r4, 2026-11-05; CPU first).

The cascade's fallback (decision 117: MiniCPM5-2B thinking at a 512-token budget, on the tasks no sample passes the
visible tests by cap 4) spends a median 860 of its 1,395 tokens AFTER the forced close (`thinking_rows_read`'s
``answer_tokens_median``). Two decode changes could cut that, and they differ in what the replies on disk can say:
- an ANSWER PREFIX (a code fence forced right after the close) removes at most the prose before the code, and may
  change the code, so its pass@1 needs the GPU;
- a STOP AT THE DEFINING FENCE (end the reply when the first python block that defines the entry point closes)
  truncates a greedy reply without changing a token before the stop, so the scorer extracts the same code and the
  row's pass@1 is unchanged. That is checked here reply by reply (``stop_same_code``), not assumed.
So each answer is split at the block the scorer takes (`bench_product.extract_code`, mirrored by `picked`, and the
mirror is asserted against it on every reply):
- ``before``: everything before the picked block (prose and any other blocks), the prefix's most;
- ``block``: the picked block, its fences included;
- ``after``: everything after it, what the stop saves when the block closed.
Tokens are counted with the model's own tokenizer part by part; ``parts_check`` compares their sum with the recorded
answer tokens (``new_tokens`` - ``think_tokens``). Answers cut by their allowance are counted, and the picked block's
words are read with `thinking_loops`' fixed loop measures (no threshold is set here). Pass outcomes are the row's own
standard score. Descriptive, never a claim.

The split reads whole replies, where a thinking row's close is present. A decode-time stop reads the reply SO FAR, and
a thinking row's template opens its block in the prompt, so before the close no tag marks the thought (the first build
of the stop fired on drafts inside it). So the stop is also replayed live (`live_cut`): each reply re-encoded, decoded
every `EVERY` tokens and read as a correct criterion reads it (`live_answer`), beside the first build's reading as the
check's mutant, which must show those mid-thought firings.

    .venv/bin/python scripts/answer_anatomy.py --rows minicpm5-2b-nf4-think512-fb68,minicpm5-2b-nf4-think4k-fb68,\
minicpm5-2b-nf4-think --tasks-like minicpm5-2b-nf4-think512-fb68 \
        --tokenizer <MiniCPM5-2B's tokenizer.json> --json docs/log/answer-anatomy.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import base_search_read as BSR  # noqa: E402  every standard task by id, for its entry point
import bench_product as P  # noqa: E402  the extraction this mirrors, the think stripping
import evalmodel as V  # noqa: E402  a board row's paths
import thinking_loops as TL  # noqa: E402  the fixed loop measures, the score file's outcomes

PYTHON = ("python", "py", "python3", "")
OUT = "docs/log/answer-anatomy.json"


def blocks_of(answer: str) -> list[dict]:
    """Every fenced block of an answer, as `extract_code` reads it: its span, language (a bare fence whose first line
    is a language tag takes that tag), body, and whether its closing fence was written."""
    out = []
    for m in P._FENCE.finditer(answer):
        lang, body = m.group(1), m.group(2)
        tag = None if lang else P._TAG_LINE.match(body)
        out.append({"start": m.start(), "end": m.end(), "lang": (tag.group(1) if tag else lang).lower(),
                    "body": body[tag.end():] if tag else body, "body_start": m.start(2) + (tag.end() if tag else 0),
                    "closed": m.group(0).endswith("```")})
    return out


def picked(answer: str, entry: str) -> dict | None:
    """The span `extract_code` takes its code from: the first python block that defines ``entry``, else the first
    block that does, else the first python block, else an unfenced ``def`` to the end of the answer; None for none."""
    blocks = blocks_of(answer)
    python = [b for b in blocks if b["lang"] in PYTHON]
    for b in python + blocks:
        if P.defines(b["body"], entry):
            return dict(b, how="defines")
    if python:
        return dict(python[0], how="first_python")
    m = re.search(rf"^def\s+{re.escape(entry)}\s*\(", answer, re.M)
    return ({"start": m.start(), "end": len(answer), "lang": None, "body": answer[m.start():], "body_start": m.start(),
             "closed": False, "how": "unfenced"} if m else None)


MAIN_LINE = re.compile(r"^if\s+__name__\s*==\s*['\"]__main__['\"]\s*:[^\n]*(?:\n|\Z)", re.M)


def guard_stop(answer: str, entry: str) -> int | None:
    """Where a stop at the main guard ends the answer: the end of the first ``if __name__ == "__main__":`` line after
    the def of ``entry`` in the picked python (or unfenced) block. The scorer drops that line and everything after it
    (`bench_product.without_main`), so a decode that stops there loses nothing the tests run."""
    pick = picked(answer, entry)
    if not pick or pick["how"] not in ("defines", "unfenced") or pick["lang"] not in PYTHON + (None,):
        return None
    d = re.search(rf"^[ \t]*def\s+{re.escape(entry)}\s*\(", pick["body"], re.M)
    g = MAIN_LINE.search(pick["body"], d.end()) if d else None
    return pick["body_start"] + g.end() if g else None


def both_stop(answer: str, entry: str) -> int | None:
    """The stop a decode meets first: the main guard after the entry point's def, or the defining block's fence."""
    return min([x for x in (stop_point(answer, entry), guard_stop(answer, entry)) if x is not None], default=None)


EVERY = 8          # the live criterion's check interval (`bench_product.ANSWER_STOP_EVERY`)


def live_answer(text: str, thinking: bool) -> str:
    """The answer a decode-time stop may read from a reply so far. A thinking row's template opens the block in the
    PROMPT, so the new tokens carry no open tag (none of the 542 recorded thinking replies holds one), and
    `strip_thinking_all` returns a text with no tags whole: before the close, the thinking would read as the answer
    and a draft in it would fire the stop mid-thought (found 2026-11-05 on the first build). So a thinking row has no
    answer before its close; after it, the answer is what the scorer reads."""
    return "" if thinking and P.THINK_CLOSE not in text else P.strip_thinking_all(text)


def live_cut(reply: str, entry: str, tok, thinking: bool, every: int = EVERY, reader=None) -> dict:
    """A decode-time stop replayed on a recorded reply: its text re-encoded, decoded every ``every`` tokens and read as
    the criterion reads it (``reader``; `live_answer` unless given), and cut at the first check where the rule fires.
    ``kept`` is the tokens a decode would have written, ``same_code`` whether the scorer extracts the reply's own code
    from the cut (None where the rule never fires), ``inside_think`` whether it fired before a thinking row's close."""
    ids = tok.encode(reply, add_special_tokens=False).ids
    read = reader or (lambda text: live_answer(text, thinking))
    for n in list(range(every, len(ids), every)) + [len(ids)]:
        text = tok.decode(ids[:n], skip_special_tokens=True)
        answer = read(text)
        if answer and both_stop(answer, entry) is not None:
            return {"kept": n, "tokens": len(ids), "inside_think": bool(thinking and P.THINK_CLOSE not in text),
                    "same_code": P.extract_code(text, entry) == P.extract_code(reply, entry)}
    return {"kept": len(ids), "tokens": len(ids), "inside_think": False, "same_code": None}


def live_saving(reply: str, entry: str, tok, thinking: bool) -> tuple[int, bool | None]:
    """What the stop, read live, cuts from one reply: (tokens it never decodes, whether the scorer extracts the same
    code from the cut; None where it never fires). The price `early_stop_cost --stop` uses."""
    got = live_cut(reply, entry, tok, thinking)
    return got["tokens"] - got["kept"], got["same_code"]


def stop_saving(reply: str, entry: str, count) -> tuple[int, bool | None]:
    """What the stop cuts from one reply: the answer's tokens after `both_stop`, and whether the scorer extracts the
    same code from the reply cut there (None where the stop never fires). A think block is never cut: the stop reads
    the answer after it."""
    answer = P.strip_thinking_all(reply)
    at = both_stop(answer, entry)
    if at is None:
        return 0, None
    return count(answer[at:]), P.extract_code(answer[:at], entry) == P.extract_code(reply, entry)


def stop_point(answer: str, entry: str) -> int | None:
    """Where the stop at the defining fence ends the answer: the end of the first CLOSED python block that defines
    ``entry``, once its fence's line is done. A decode-time rule can see only the text so far, so a later or unclosed
    block never counts, and ``` at the text's end may yet be a code line's own '```' (FreshFn/49, the fence's
    change of 2026-11-17): the line's newline settles it, one token on."""
    for b in blocks_of(answer):
        if b["lang"] in PYTHON and b["closed"] and FENCE_LINE_DONE.match(answer, b["end"]) and \
                P.defines(b["body"], entry):
            return b["end"]
    return None


FENCE_LINE_DONE = re.compile(r"[ \t]*\n")


def anatomy(r: dict, entry: str, count, tok=None) -> dict:
    """One reply's answer split at the picked block, in tokens, with the stop's effect on the extracted code. With
    ``tok``, the stop is also replayed live (`live_cut`): read correctly, and read as the first build read it (the
    mutant, which must fire inside a thinking row's thought where a draft defines the entry point)."""
    reply = r.get("reply") or ""
    live = {}
    if tok is not None:
        thinking = isinstance(r.get("think_tokens"), int) or r.get("thinking") == "on"
        good = live_cut(reply, entry, tok, thinking)
        bad = live_cut(reply, entry, tok, thinking, reader=P.strip_thinking_all)
        live = {"live_cut": good["tokens"] - good["kept"], "live_same_code": good["same_code"],
                "live_inside_think": good["inside_think"], "mutant_inside_think": bad["inside_think"],
                "mutant_same_code": bad["same_code"]}
    answer = P.strip_thinking_all(reply)
    code = P.extract_code(reply, entry)
    pick = picked(answer, entry)
    mirror = (P.without_main(pick["body"]) if pick else None) == code
    a, b = (pick["start"], pick["end"]) if pick else (len(answer), len(answer))
    before, block, after = count(answer[:a]), count(answer[a:b]), count(answer[b:])
    stop = stop_point(answer, entry)
    same = None if stop is None else P.extract_code(answer[:stop], entry) == code
    guard = guard_stop(answer, entry)
    both = both_stop(answer, entry)
    words = re.findall(r"\S+", pick["body"]) if pick else []
    dup = TL.tail_dup(words)
    recorded = (r["new_tokens"] - r["think_tokens"]
                if isinstance(r.get("new_tokens"), int) and isinstance(r.get("think_tokens"), int) else None)
    return {"task_id": r["task_id"], "set": r.get("set"), "cut": bool(r.get("cut")), "how": pick["how"] if pick else None,
            "closed": bool(pick and pick["closed"]), "blocks": len(blocks_of(answer)), "mirror": mirror,
            "before": before, "block": block, "after": after, "recorded": recorded,
            "stop_saves": count(answer[stop:]) if stop is not None else 0, "stop_same_code": same,
            "guard_saves": count(answer[guard:]) if guard is not None else 0,
            "guard_same_code": None if guard is None else P.extract_code(answer[:guard], entry) == code,
            "both_saves": count(answer[both:]) if both is not None else 0,
            "both_same_code": None if both is None else P.extract_code(answer[:both], entry) == code,
            "block_looped": bool(TL.ends_in_cycle(words) or (dup is not None and dup >= TL.LOOP_DUP)),
            "seconds": r.get("seconds"), "new_tokens": r.get("new_tokens"), **live}


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summary(rows: list[dict], passed: dict[str, int]) -> dict:
    """A row's parts in medians and sums, the stop's saving, and the split by pass and by cut."""
    n = len(rows)
    tot = {k: sum(x[k] for x in rows) for k in ("before", "block", "after")}
    answer = sum(tot.values())
    diffs = [x["before"] + x["block"] + x["after"] - x["recorded"] for x in rows if x["recorded"] is not None]

    def stop_read(key: str) -> dict:
        fired = [x for x in rows if x[f"{key}_same_code"] is not None]
        # seconds, an ESTIMATE: each reply's recorded seconds (a batch share) scaled by the share of tokens dropped
        sec = sum(x["seconds"] * x[f"{key}_saves"] / x["new_tokens"] for x in fired
                  if isinstance(x["seconds"], (int, float)) and x["new_tokens"])
        return {"fires": len(fired), "same_code": sum(1 for x in fired if x[f"{key}_same_code"]),
                "saves_tokens": sum(x[f"{key}_saves"] for x in fired),
                "saves_share_of_answer": round(sum(x[f"{key}_saves"] for x in fired) / answer, 4) if answer else None,
                "saves_tokens_median_where_fires": med([x[f"{key}_saves"] for x in fired]),
                "saves_seconds_estimate": round(sec, 1)}

    def split(rs):
        return {"n": len(rs), **{f"{k}_median": med([x[k] for x in rs]) for k in ("before", "block", "after")},
                "pass": sum(passed.get(x["task_id"], 0) for x in rs)}

    return {"replies": n, "pass": sum(passed.get(x["task_id"], 0) for x in rows),
            "no_code": sum(1 for x in rows if x["how"] is None), "how": {h: sum(1 for x in rows if x["how"] == h)
                                                                       for h in ("defines", "first_python", "unfenced")},
            "mirror_mismatch": sum(1 for x in rows if not x["mirror"]),
            "parts_check": {"mean": round(statistics.mean(diffs), 2) if diffs else None,
                            "max_abs": max((abs(d) for d in diffs), default=None)},
            "median": {k: med([x[k] for x in rows]) for k in ("before", "block", "after", "recorded")},
            "sum": tot, "share": {k: round(tot[k] / answer, 4) if answer else None for k in ("before", "block", "after")},
            "cut": sum(1 for x in rows if x["cut"]), "cut_block_looped": sum(1 for x in rows if x["cut"] and x["block_looped"]),
            "cut_tokens": sum(x["before"] + x["block"] + x["after"] for x in rows if x["cut"]),
            "block_looped": sum(1 for x in rows if x["block_looped"]),
            # the stop at the defining fence, the stop at the main guard, and both (whichever the decode meets first)
            "stop": stop_read("stop"), "guard": stop_read("guard"), "both": stop_read("both"),
            # the stop replayed live, every EVERY tokens (`live_cut`), read correctly and as the first build read it
            **({"live": {"every": EVERY, "fires": sum(1 for x in rows if x["live_same_code"] is not None),
                         "same_code": sum(1 for x in rows if x["live_same_code"]),
                         "inside_think": sum(1 for x in rows if x["live_inside_think"]),
                         "tokens_cut": sum(x["live_cut"] for x in rows)},
                "live_mutant": {"inside_think": sum(1 for x in rows if x["mutant_inside_think"]),
                                "code_changed": sum(1 for x in rows if x["mutant_same_code"] is False)}}
               if rows and "live_cut" in rows[0] else {}),
            "by_pass": {"passed": split([x for x in rows if passed.get(x["task_id"])]),
                        "failed": split([x for x in rows if not passed.get(x["task_id"])])},
            "by_cut": {"cut": split([x for x in rows if x["cut"]]), "not_cut": split([x for x in rows if not x["cut"]])}}


def cracks_of(name: str, s: dict, tasks_total: int) -> list[dict]:
    """The reading's cracks (decision 112): each with the number, what was expected, the cheapest probe and its cost."""
    out = []
    b = s["both"]
    if b["fires"] and b["same_code"] == b["fires"]:
        out.append({"cell": name, "what": "the stops at the main guard and at the defining fence: tokens saved with the "
                                          "extracted code unchanged on every reply where they fire",
                    "number": b["saves_tokens"], "share_of_answer": b["saves_share_of_answer"],
                    "per_cascade_task": round(b["saves_tokens"] / tasks_total, 1),
                    "expected": "jepa-5a's profile put the waste BEFORE the code (answer_code_first 1.5%)",
                    "probe": "a decode flag that ends a row at its first main-guard line after the entry point's def, or "
                             "when the python block defining it closes; pass@1 is the row's own by this check, so only "
                             "its seconds need the laptop",
                    "cost": "CPU build; seconds read with the next GPU run that uses the fallback"})
    out.append({"cell": name, "what": "the answer prefix's most: the tokens before the picked block",
                "number": s["sum"]["before"], "median": s["median"]["before"],
                "expected": "~500 a reply (860 answer tokens down to ~300-400, jepa-5a's prediction)",
                "probe": "a 68-task attempt with a code fence forced after the close; pass@1 direction only at n 68",
                "cost": "~0.4 GPU-h"})
    if s["cut"]:
        out.append({"cell": name, "what": "answers cut by their allowance, and of them the picked block loops",
                    "number": s["cut"], "looped": s["cut_block_looped"], "tokens": s["cut_tokens"],
                    "expected": "none counted before this read",
                    "probe": "an answer-side repeat stop (the thinking's repeat-stop measures applied after the close)",
                    "cost": "CPU on these replies first, then a decode flag"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, help="board rows' registry names, comma-separated")
    ap.add_argument("--tasks-like", default="", help="read every row on the task ids of this row's replies (the "
                                                     "cascade's 68 for the fb68 rows)")
    ap.add_argument("--cascade-tasks", type=int, default=542, help="the cascade's task count, for the per-task saving")
    ap.add_argument("--tokenizer", required=True, help="the model's tokenizer.json")
    ap.add_argument("--json", default=OUT)
    args = ap.parse_args(argv)
    from tokenizers import Tokenizer                       # in .venv; no torch

    tok = Tokenizer.from_file(args.tokenizer)

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids) if text else 0

    tasks = BSR.load_tasks()
    ids = None
    if args.tasks_like:
        ids = {r["task_id"] for r in TL.jsonl(ROOT / V.paths_for(args.tasks_like)["standard_replies"])}
    out = {"what": "a thinking row's answer after its think block, split at the block the scorer extracts",
           "tokenizer": args.tokenizer, "tasks_like": args.tasks_like or None, "tasks": len(ids) if ids else None,
           "rows": {}, "cracks": []}
    for name in [x for x in args.rows.split(",") if x]:
        paths = V.paths_for(name)
        replies = [r for r in TL.jsonl(ROOT / paths["standard_replies"]) if ids is None or r["task_id"] in ids]
        passed = TL.outcomes(ROOT / paths["standard"])
        rows = [anatomy(r, tasks[r["task_id"]]["entry_point"], count, tok) for r in replies]
        s = summary(rows, passed)
        if s["mirror_mismatch"]:
            raise SystemExit(f"{name}: picked() disagrees with extract_code on {s['mirror_mismatch']} replies; fix the mirror")
        out["rows"][name] = {"summary": s, "replies": rows}
        out["cracks"] += cracks_of(name, s, args.cascade_tasks)
        print(f"{name}: {s['replies']} replies, pass {s['pass']}; median before/block/after "
              f"{s['median']['before']}/{s['median']['block']}/{s['median']['after']}; share {s['share']}; cut "
              f"{s['cut']} ({s['cut_block_looped']} looped); "
              + "; ".join(f"{k} fires {s[k]['fires']}, same code {s[k]['same_code']}, saves {s[k]['saves_tokens']} "
                          f"({s[k]['saves_share_of_answer']})" for k in ("stop", "guard", "both"))
              + f"; LIVE {s.get('live')}; the first build's reading {s.get('live_mutant')}", flush=True)
    path = ROOT / args.json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
