#!/usr/bin/env python3
"""LiveCodeBench release_v6 on the product runtime: the first independent sub-4B row, and a
check of MiniCPM5-2B's card claim of 69.1 (the benchmark-frontier line; owner jepa-second,
delegated 2026-11-25; `docs/plan/frontier-benchmarks.md` section 2 and section 6 item 2).

Data. Release_v6 is six jsonl parts, 1055 problems, contest dates 2023-05-01..2025-04-30 --
about 4.4 GB, too big to vendor (GitHub refuses a 100 MB blob), so
`third_party/livecodebench/` holds a NOTICE and a pinned manifest (the HF revision, each
part's sha256 and byte count) and `--mode fetch` verifies every byte on the machine that
runs, then asserts the official composition, before anything decodes. The parts land under
`runs/` and stay there.

Prompt. The official codegeneration prompt for a chat model (OpenAIChat style): the generic
system message plus the generic question template, mirrored verbatim from the official
runner at the commit in the NOTICE. The messages go to the dory `llama-server` (`--jinja`),
which renders them through the base model's own chat template -- the same join the official
vLLM path makes for a chat model, and the only one that knows MiniCPM5's turn marks. Think
mode is the template's default (`--reasoning on`); no-think passes the template the
runtime's own `enable_thinking: False` switch.

Decode. Greedy, stated: temperature 0, top_p 1, no stop strings, no-think 2048 new tokens,
think 4096. The card's 69.1 comes from an undisclosed internal repro, so this row does not
try to reproduce their harness; it states ours and reads the claim beside it. One probe samples
instead (`--temperature` above 0: the card's sampler at that temperature, each row with its own
seed, into its own file); it is never the row, and a read that would merge it with greedy rows
of the same artefact refuses.

Extraction. The official `extract_code`: the lines between the last two ``` fences of the
answer text, "" when there are fewer than two; a thought that never closed decodes to no
fenced block and fails, as it would on the official runner.

Scoring. Official semantics, one process per (problem, generation): `run_test` and its
helpers mirrored from `lcb_runner/evaluation/testing_util.py` into a stdlib-only worker
(no numpy, so it runs anywhere), the per-test alarm at 6 s, the official global timeout of
`(timeout + 1) * n_inputs + 5` seconds around it, and their reliability_guard. Around the
worker: a fresh temp cwd, a scrubbed environment, no network where the machine allows it --
their own WARNING holds: this is not a security sandbox, only the isolation the official
runner itself gives.

Reading. pass@1 per mode, a problem passing when every one of its tests passes (the
official `np.all`), with difficulty and platform cells, the official site's default window
(2023-12-01..2025-05-01) as a secondary cell, and a 95% bootstrap interval in the artefact;
the card's claim sits beside the interval as the number the row verifies. Cracks go in the
artefact's `cracks` list.

    .venv/bin/python scripts/lcb_v6.py --mode fetch --data-dir runs/lcb-v6-data
    .venv/bin/python scripts/lcb_v6.py --mode run --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf \\
        --tools runs/dory --spec draft-dspark --draft runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf \\
        --out docs/log/eval/lcb-v6-minicpm5/replies.jsonl --resume
    .venv/bin/python scripts/lcb_v6.py --mode read --replies docs/log/eval/lcb-v6-minicpm5/replies.jsonl \\
        --json docs/log/frontier/lcb-v6-minicpm5.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

THIRD_PARTY = ROOT / "third_party" / "livecodebench"
MANIFEST = THIRD_PARTY / "release_v6.sha256"
OFFICIAL_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
HF_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
RELEASE_PARTS = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
RELEASE_COUNT = 1055
WINDOW_START, WINDOW_END = "2023-05-01", "2025-04-30"   # release_v6's own bounds (the NOTICE)
SITE_WINDOW_START, SITE_WINDOW_END = "2023-12-01", "2025-05-01"  # the leaderboard's default window
CARD_CLAIM = {"model": "MiniCPM5-2B", "benchmark": "LCB v6", "pass@1": 69.1,
              "source": "the card's internal OpenBMB repro, harness undisclosed"}
TEST_TIMEOUT = 6          # seconds per test, the official default
# What a verdict's negative result means, in the official runner's own words (testing_util.py: grade_call_based,
# grade_stdio, check_correctness). Every read counts its non-passes by these codes under `errors`; this legend is
# written beside them, because a healthy read holds no failing sample to word them by
ERROR_CODES = {
    "-1": "the worker died or never answered, or the official global timeout killed it (a fault of the scoring path)",
    "-2": "wrong answer: a line that differs, a mismatched number of lines, or a call whose result is not the "
          "expected one",
    "-3": "time limit exceeded: a test ran past its alarm",
    "-4": "runtime error: the code raised, did not parse, or lacks the function the task names",
    "-5": "the runner itself raised around a test (a fault of the scoring path)",
}
FAULT_CODES = (-1, -5)   # the scoring path's own failures; -2, -3 and -4 are the reply's results


def is_scoring_fault(results, metadata) -> bool:
    """Whether a verdict is a fault of the scoring path rather than a result of the reply: one of the two fault
    codes, with no plain verdict among its results. A read refuses when every verdict is one. The first version
    took any negative code for a fault, so a reply that was merely wrong or ran out of time counted: the two-slot
    reading's first account called 25 and 30 of its 40 verdicts scoring errors, where both were zero."""
    return metadata.get("error_code") in FAULT_CODES and any(r is not True and r is not False for r in results)
MODES = ("no-think", "think")
MAX_NEW = {"no-think": 2048, "think": 4096}
# A SAMPLED row (`--temperature` above 0; wall 3's probe, `conclusions.md` "Open walls" 3; never the row, which is
# greedy): the card's sampler at that temperature, the reopen condition the board wrote for its own sampled row
# (T 1.0: every loop gone, pass@1 hurt). The card names temperature 1.0 and top_p 0.95 (generation_config.json at the
# pinned revision); the board's row added repetition penalty 1.05 and took transformers' defaults for the rest (top_k
# 50, no min_p, the penalty over the WHOLE sequence). The server's own defaults differ (top_k 40, min_p 0.05, the
# penalty over the last 64 tokens, the temperature applied last), so every field is sent, in transformers' order:
# the penalties, then temperature, top_k, top_p (as `cascade_gguf.py` sends it). With the drafter, a sampled request
# is decoded by sample-and-match at this revision of the fork (the draft is the argmax and keeps no candidates): every
# token is still the target's own draw, and fewer drafts are accepted than at greedy.
SAMPLERS = ["penalties", "temperature", "top_k", "top_p"]
SAMPLED = {"top_p": 0.95, "top_k": 50, "min_p": 0.0, "repeat_penalty": 1.05, "repeat_last_n": 16384,
           "samplers": SAMPLERS}
SAMPLED_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "repeat_last_n", "samplers")
SERVER_FIELDS = SAMPLED_FIELDS + ("seed",)   # what the server echoes under __verbose when asked


def row_seed(sample_seed: int, question_id: str, mode: str) -> int:
    """A row's own seed, a pure function of the run's seed, the problem and the mode: a row re-decoded is the
    same draw, and two rows never share one by being neighbours."""
    return zlib.crc32(f"{sample_seed}:{question_id}:{mode}".encode()) % 2**31


def sample_body(temperature: float, seed: int) -> dict:
    """The request's sampler fields for a sampled row: the card's sampler at `temperature`."""
    return {"temperature": temperature, **SAMPLED, "seed": seed}


def decode_fields(temperature: float, seed: int) -> dict:
    """What a row's `decoding` holds besides its budget: the greedy decode's two fields, or the sampler's all."""
    return {"temperature": 0, "top_p": 1} if temperature <= 0 else sample_body(temperature, seed)


def decode_signature(row: dict) -> tuple:
    """What makes two rows the same decode, their token budget and seed aside: the temperature, and for a sampled
    row the whole sampler. An artefact, a file and a resume hold one signature."""
    dec = row.get("decoding") or {}
    if not dec.get("temperature"):
        return (0,)
    return (dec.get("temperature"), *(json.dumps(dec.get(k)) for k in SAMPLED_FIELDS[1:]))


def one_decode(signatures: set[tuple], where: str) -> None:
    """Refuse rows of more than one decode in one place (a file on resume, an artefact on a merged read): the
    registered words belong to the greedy row, and a sampled row beside it would read as that row."""
    if len(signatures) > 1:
        shown = "; ".join("greedy" if s == (0,) else f"T {s[0]}" for s in sorted(signatures, key=repr))
        raise SystemExit(f"{where} holds rows of more than one decode ({shown}): one decode per file and per "
                         f"artefact -- a sampled run goes to its own file and its own read")


def say(message: str) -> None:
    print(f"[{dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%S')}] {message}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- the manifest

def load_manifest() -> list[dict]:
    """The six pinned parts, in the official reading order, each with its sha256 and bytes."""
    entries = []
    for raw in MANIFEST.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        sha, size, name = raw.split()
        entries.append({"name": name, "sha256": sha, "bytes": int(size),
                        "url": f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{HF_REVISION}/{name}"})
    if [e["name"] for e in entries] != RELEASE_PARTS:
        raise SystemExit(f"{MANIFEST}: its parts are not release_v6's six, in order")
    return entries


def fetch(args) -> int:
    """Download what is missing, verify every byte against the manifest, assert the composition."""
    entries = load_manifest()
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for e in entries:
        dest = data_dir / e["name"]
        if dest.exists() and dest.stat().st_size == e["bytes"] and sha256_file(dest) == e["sha256"]:
            say(f"{e['name']}: already here, sha256 holds")
            continue
        part = dest.with_suffix(dest.suffix + ".part")
        say(f"{e['name']}: fetching {e['bytes'] / 1e9:.2f} GB ...")
        t0 = time.monotonic()
        with urllib.request.urlopen(e["url"], timeout=600) as r, open(part, "wb") as out:
            done = 0
            while chunk := r.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if done % (200 << 20) < (1 << 20):
                    say(f"  {done / 1e9:.2f} GB, {done / max(time.monotonic() - t0, 1e-9) / 1e6:.0f} MB/s")
        got_sha, got_size = sha256_file(part), part.stat().st_size
        if (got_sha, got_size) != (e["sha256"], e["bytes"]):
            part.unlink(missing_ok=True)
            raise SystemExit(f"{e['name']}: the fetch does not hold the manifest "
                             f"(sha256 {got_sha[:12]}..., {got_size} bytes; want {e['sha256'][:12]}..., {e['bytes']})")
        part.rename(dest)
        say(f"{e['name']}: verified ({got_size / 1e9:.2f} GB in {time.monotonic() - t0:.0f} s)")
    heads = load_heads(data_dir)
    assert_release(heads)
    meta = {
        "revision": HF_REVISION, "official_commit": OFFICIAL_COMMIT,
        "parts": {e["name"]: {"sha256": e["sha256"], "bytes": e["bytes"]} for e in entries},
        "problems": len(heads),
        "window": [min(h["contest_date"] for h in heads)[:10], max(h["contest_date"] for h in heads)[:10]],
        "by_platform": count_by(heads, "platform"), "by_difficulty": count_by(heads, "difficulty"),
        "by_test_type": count_by(heads, "test_type"),
    }
    (data_dir / "release-v6-meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    say(f"release_v6 holds: {meta['problems']} problems, {meta['window'][0]}..{meta['window'][1]}, "
        f"platforms {meta['by_platform']}, difficulties {meta['by_difficulty']}, test types {meta['by_test_type']}")
    return 0


def count_by(problems: list[dict], field: str) -> dict:
    out: dict = {}
    for p in problems:
        out[p[field]] = out.get(p[field], 0) + 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------- the problems

def parse_head(line: dict) -> dict:
    """One problem's light fields -- what prompts, filters and the composition assert touch. The test
    bodies stay unparsed here: the whole release's tests are ~4.4 GB, and a loader that held them
    would take the 16 GB laptop down. `--mode read` streams them one line at a time instead."""
    starter = line["starter_code"]
    func_name = json.loads(line["metadata"]).get("func_name")
    return {"question_id": line["question_id"], "question_title": line["question_title"],
            "question_content": line["question_content"], "platform": line["platform"],
            "contest_id": line["contest_id"], "contest_date": line["contest_date"],
            "difficulty": line["difficulty"], "starter_code": starter, "func_name": func_name,
            "test_type": "functional" if (starter or func_name) else "stdin"}


def parse_tests(field: str, value) -> list[dict]:
    if field == "private_test_cases":
        try:
            tests = json.loads(value)
        except Exception:
            # the official fallback (code_generation.py __post_init__): some parts ship the private
            # tests as base64(zlib(pickle)) bytes. The official line is json.loads(pickle.loads(..)),
            # which assumes the pickled object is JSON text; here a pickled list passes through
            # directly, so both shapes read, the official one unchanged.
            import base64
            import pickle
            import zlib
            decoded = pickle.loads(zlib.decompress(base64.b64decode(value.encode("utf-8"))))
            tests = json.loads(decoded) if isinstance(decoded, (str, bytes, bytearray)) else decoded
    else:
        tests = json.loads(value)
    for t in tests:
        if t.get("testtype") not in ("stdin", "functional"):
            raise SystemExit(f"a test of unknown type {t.get('testtype')!r}")
    return tests


def input_output_of(line: dict) -> dict:
    """The official `get_evaluation_sample`'s payload: public then private, fn_name from the metadata.
    Called one problem at a time; the caller holds it no longer than the scoring takes."""
    public = parse_tests("public_test_cases", line["public_test_cases"])
    private = parse_tests("private_test_cases", line["private_test_cases"])
    tests = public + private
    return {"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
            "fn_name": json.loads(line["metadata"]).get("func_name")}


def iter_lines_of_replies(path: Path):
    """Every row line of a replies file, one at a time (the read's base-file side of the pairing control)."""
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                yield json.loads(raw)


def check_redo_pairing(base_path: Path, redo_rows: list[dict]) -> dict:
    """The budget registration's pairing control, on the base file beside a redo file: a redo of a row
    that was not cut is refused, and every cut base row of the redone modes must have its redo -- the
    returned counts name what is still cut (an interim read redoes only some modes legitimately)."""
    base_by_key = {}
    for line in iter_lines_of_replies(base_path):
        base_by_key[(line["question_id"], line["mode"])] = line
    redo_modes = sorted({r["mode"] for r in redo_rows})
    for r in redo_rows:
        key = (r["question_id"], r["mode"])
        base_row = base_by_key.get(key)
        if base_row is None:
            raise SystemExit(f"a redo row {key} has no base row in {Path(base_path).name}: the pairing is broken")
        if base_row.get("finish") != "length":
            raise SystemExit(f"a redo row {key} redoes a base row whose finish was "
                             f"{base_row.get('finish')!r}, not 'length': only cut rows redo")
    still_cut: dict = {}
    for (qid, mode), base_row in base_by_key.items():
        if base_row.get("finish") == "length" and mode in redo_modes and (qid, mode) not in {
                (r["question_id"], r["mode"]) for r in redo_rows}:
            still_cut[mode] = still_cut.get(mode, 0) + 1
    return still_cut


def iter_lines(data_dir: Path, parts: list[str] | None = None):
    """Every raw problem line of the named parts, in the official reading order, one at a time.
    All six is the default and the only thing a run reads; a narrower list is for diagnostics."""
    for name in parts or RELEASE_PARTS:
        path = Path(data_dir) / name
        if not path.exists():
            raise SystemExit(f"{path} is missing: scripts/lcb_v6.py --mode fetch comes first")
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                if raw.strip():
                    yield json.loads(raw)


def load_heads(data_dir: Path, start_date: str | None = None, end_date: str | None = None,
               limit: int = 0, parts: list[str] | None = None) -> list[dict]:
    """The heads in the official order, the official date filters, the official sort by question_id."""
    heads = [parse_head(line) for line in iter_lines(data_dir, parts)]
    heads = [h for h in heads
             if (not start_date or h["contest_date"][:10] >= start_date)
             and (not end_date or h["contest_date"][:10] <= end_date)]
    heads.sort(key=lambda h: h["question_id"])
    return heads[:limit] if limit else heads


def write_payloads(data_dir: Path, wanted: set[str], scratch: Path) -> int:
    """One streaming pass that writes each wanted problem's scoring payload to its own scratch file:
    the read needs every payload eventually, and holding them all is what the heads split avoids.
    Returns the count found; a wanted id the parts never name is the caller's error."""
    scratch.mkdir(parents=True, exist_ok=True)
    found = 0
    for i, line in enumerate(iter_lines(data_dir, parts=[n for n in RELEASE_PARTS
                                                         if (Path(data_dir) / n).exists()])):
        qid = line.get("question_id")
        if qid in wanted:
            payload = input_output_of(line)
            (scratch / f"{qid}.json").write_text(json.dumps({"input_output": json.dumps(payload)}),
                                                 encoding="utf-8")
            found += 1
            if found % 200 == 0:
                say(f"  payloads {found}/{len(wanted)} ...")
    return found


def assert_release(heads: list[dict]) -> None:
    """The composition the NOTICE promises, before anything decodes (the fetch's own gate)."""
    if len(heads) != RELEASE_COUNT:
        raise SystemExit(f"release_v6 asserts {RELEASE_COUNT} problems, the parts hold {len(heads)}")
    dates = [h["contest_date"][:10] for h in heads]
    if min(dates) < WINDOW_START or max(dates) > WINDOW_END:
        raise SystemExit(f"release_v6 asserts window {WINDOW_START}..{WINDOW_END}, the parts hold "
                         f"{min(dates)}..{max(dates)}")


# --------------------------------------------------------------------------- the prompt (official)

# Mirrored verbatim from lcb_runner/prompts/code_generation.py at the commit in the NOTICE
# (MIT, Copyright (c) 2024 LiveCodeBench): the OpenAIChat style's exact strings.
SYSTEM_MESSAGE_GENERIC = ("You are an expert Python programmer. You will be given a question (problem "
                          "specification) and will generate a correct Python program that matches the "
                          "specification and passes all tests.")
FORMATTING_MESSAGE_WITH_STARTER_CODE = ("You will use the following starter code to write the solution to "
                                        "the problem and enclose your code within delimiters.")
FORMATTING_WITHOUT_STARTER_CODE = ("Read the inputs from stdin solve the problem and write the answer to "
                                   "stdout (do not directly test on the sample inputs). Enclose your code "
                                   "within delimiters as follows. Ensure that when the python program runs, "
                                   "it reads the inputs, runs the algorithm and writes output to STDOUT.")


def generic_question_template(question: dict) -> str:
    """The official `get_generic_question_template_answer`."""
    prompt = f"### Question:\n{question['question_content']}\n\n"
    if question["starter_code"]:
        prompt += f"### Format: {FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{question['starter_code']}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


def build_messages(problem: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_MESSAGE_GENERIC},
            {"role": "user", "content": generic_question_template(problem)}]


def extract_code(model_output: str) -> str:
    """The official `extract_code` for every non-base style: the lines between the last two ``` fences."""
    outputlines = model_output.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1: indexlines[-1]])


# The wrapper granite-4.2 puts around its python block: a line opening a markdown fence, and -- after the inner
# block's closer -- one or MORE bare closing fences, sometimes a blank line apart, sometimes before more prose
# (`scripts/format_tolerant_rescore.py`'s OPENER, decision 90). Through the official extraction such a reply yields
# the empty block between two closers, so a function the reply defines is lost: on the board 261 of granite's 542
# replies give no code. What it takes to read the inner block, measured on those 542 replies (2026-12-03, the rungs'
# cold read and its re-read): with the OPENER alone dropped (`format_tolerant_rescore.unwrap`, written for the
# board's own extractor) nothing is recovered, 281 before and after -- the wrapper's closers stay the last fences;
# with the opener and ONE closer dropped, 426 of the 542 and 394 of the 469 finished ones, for 75 carry a run of
# closers or a second one before prose; with the opener dropped and every UNBALANCED bare closer dropped, every
# finished reply gives code (469 of 469), none of the 249 that had code loses it, 13 read to another text, and no
# unwrapped reply changes. The harness never imports the board's modules; a test holds the figures and the opener's
# pattern equal.
WRAPPER_OPENER = re.compile(r"^```markdown[ \t]*\n", re.M)
BARE_CLOSER = re.compile(r"^```[ \t]*\r?$")


def drop_unbalanced_closers(text: str) -> str:
    """Every bare closing fence that closes nothing (the fence state is closed when it comes) is removed; every
    other line stays. The state turns on a line holding ``` and off at a bare closer, as the official extraction
    counts fences (any line holding ```)."""
    out: list[str] = []
    open_ = False
    for line in text.split("\n"):
        if BARE_CLOSER.match(line):
            if open_:
                open_ = False
                out.append(line)
        else:
            if "```" in line:
                open_ = not open_ if open_ else True     # an opener; a fence inside an open block closes it
            out.append(line)
    return "\n".join(out)


def unwrap_reply(reply: str) -> str:
    """A wrapped reply with its wrapper removed: the first line opening a markdown fence, and then the bare closing
    fences that close nothing. Nothing else changes, and a reply without the opener is returned as it is."""
    text = WRAPPER_OPENER.sub("", reply or "", count=1)
    return drop_unbalanced_closers(text) if text != (reply or "") else text


def is_wrapped(row: dict) -> bool:
    """Whether a reply carries that outer fence."""
    return bool(row.get("reply")) and unwrap_reply(row["reply"]) != row["reply"]


def inner_code(row: dict) -> str:
    """The code a wrapped reply holds inside its wrapper: the official extraction on the unwrapped text. A reply CUT
    at its budget keeps its official extraction, in the format-tolerant pair as in the official one: the pair is
    the same pair on cut rows, and the cold read's re-read found a cut wrapped row reading to another text."""
    if row.get("finish") == "length":
        return row.get("extracted") or ""
    return extract_code(unwrap_reply(row.get("reply") or ""))


def reply_shape(rows: list[dict]) -> dict:
    """What the replies look like beside their verdicts (the rungs' cold read, 2026-12-03): how many carry an outer
    markdown fence, how many FINISHED replies give the official extraction no code (a format failure when many:
    the model writes its answer where the extraction does not look), and how many thought (in a mode that should
    not: a no-think switch that did not take on this GGUF)."""
    finished = [r for r in rows if r.get("finish") != "length"]
    return {
        "wrapped_replies": sum(1 for r in rows if is_wrapped(r)),
        "finished_rows": len(finished),
        "finished_rows_without_code": sum(1 for r in finished if not (r.get("extracted") or "").strip()),
        "rows_with_reasoning": sum(1 for r in rows if (r.get("reasoning_chars") or 0) > 0),
    }


# --------------------------------------------------------------------------- the scoring worker

# WORKER_PROGRAM is written to a temp file and run one process per (problem, generation), the
# official check_correctness's own shape. The testing functions are mirrored verbatim from
# lcb_runner/evaluation/testing_util.py at the commit in the NOTICE (MIT, Copyright (c) 2024
# LiveCodeBench); the numpy import drops because none of the mirrored functions use it, which
# keeps the worker stdlib-only.
WORKER_PROGRAM = r'''
import ast, faulthandler, json, platform, signal, sys, time
from io import StringIO
from types import ModuleType
from unittest.mock import patch, mock_open
from decimal import Decimal

import_string = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"


def truncatefn(s, length=300):
    if isinstance(s, str):
        pass
    else:
        s = str(s)
    if len(s) <= length:
        return s
    return s[: length // 2] + "...(truncated) ..." + s[-length // 2 :]


class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutException


class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        self._stringio = StringIO()
        sys.stdout = self._stringio
        self._stringio.close = lambda x: 1
        return self

    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio
        sys.stdout = self._stdout


class MockStdinWithBuffer:
    def __init__(self, inputs: str):
        self.inputs = inputs
        self._stringio = StringIO(inputs)
        self.buffer = MockBuffer(inputs)

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self._stringio.readline(*args)

    def readlines(self, *args):
        return self.inputs.split("\n")

    def __getattr__(self, name):
        return getattr(self._stringio, name)


class MockBuffer:
    def __init__(self, inputs: str):
        self.inputs = inputs.encode("utf-8")

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self.inputs.split(b"\n")[0] + b"\n"


def clean_if_name(code: str) -> str:
    try:
        astree = ast.parse(code)
        last_block = astree.body[-1]
        if isinstance(last_block, ast.If):
            condition = last_block.test
            if ast.unparse(condition).strip() == "__name__ == '__main__'":
                code = ast.unparse(astree.body[:-1]) + "\n" + ast.unparse(last_block.body)
    except:
        pass
    return code


def make_function(code: str) -> str:
    try:
        import_stmts = []
        all_other_stmts = []
        astree = ast.parse(code)
        for stmt in astree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                import_stmts.append(stmt)
            else:
                all_other_stmts.append(stmt)
        function_ast = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=all_other_stmts,
            decorator_list=[],
            lineno=-1,
        )
        main_code = import_string + "\n" + ast.unparse(import_stmts) + "\n" + ast.unparse(function_ast)
        return main_code
    except Exception as e:
        return code


def call_method(method, inputs):
    if isinstance(inputs, list):
        inputs = "\n".join(inputs)
    inputs_line_iterator = iter(inputs.split("\n"))
    mock_stdin = MockStdinWithBuffer(inputs)

    @patch("builtins.open", mock_open(read_data=inputs))
    @patch("sys.stdin", mock_stdin)
    @patch("sys.stdin.readline", lambda *args: next(inputs_line_iterator))
    @patch("sys.stdin.readlines", lambda *args: inputs.split("\n"))
    @patch("sys.stdin.read", lambda *args: inputs)
    def _inner_call_method(_method):
        try:
            return _method()
        except SystemExit as e:
            pass
        finally:
            pass

    return _inner_call_method(method)


def get_function(compiled_sol, fn_name: str):
    try:
        assert hasattr(compiled_sol, fn_name)
        return getattr(compiled_sol, fn_name)
    except Exception as e:
        return


def compile_code(code: str, timeout: int):
    signal.alarm(timeout)
    try:
        tmp_sol = ModuleType("tmp_sol", "")
        exec(code, tmp_sol.__dict__)
        if "class Solution" in code:
            compiled_sol = tmp_sol.Solution()
        else:
            compiled_sol = tmp_sol
        assert compiled_sol is not None
    finally:
        signal.alarm(0)
    return compiled_sol


def convert_line_to_decimals(line: str) -> tuple[bool, list]:
    try:
        decimal_line = [Decimal(elem) for elem in line.split()]
    except:
        return False, []
    return True, decimal_line


def get_stripped_lines(val: str):
    val = val.strip()
    return [val_line.strip() for val_line in val.split("\n")]


def grade_call_based(code: str, all_inputs: list, all_outputs: list, fn_name: str, timeout: int):
    code = import_string + "\n\n" + code
    compiled_sol = compile_code(code, timeout)
    if compiled_sol is None:
        return
    method = get_function(compiled_sol, fn_name)
    if method is None:
        return
    all_inputs = [[json.loads(line) for line in inputs.split("\n")] for inputs in all_inputs]
    all_outputs = [json.loads(output) for output in all_outputs]
    total_execution = 0
    all_results = []
    for idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
        signal.alarm(timeout)
        faulthandler.enable()
        try:
            start = time.time()
            prediction = method(*gt_inp)
            total_execution += time.time() - start
            signal.alarm(0)
            if isinstance(prediction, tuple):
                prediction = list(prediction)
            tmp_result = prediction == gt_out
            all_results.append(tmp_result)
            if not tmp_result:
                return all_results, {"output": truncatefn(prediction), "inputs": truncatefn(gt_inp),
                                     "expected": truncatefn(gt_out), "error_code": -2,
                                     "error_message": "Wrong Answer"}
        except Exception as e:
            signal.alarm(0)
            if "timeoutexception" in repr(e).lower():
                all_results.append(-3)
                return all_results, {"error": repr(e), "error_code": -3,
                                     "error_message": "Time Limit Exceeded",
                                     "inputs": truncatefn(gt_inp), "expected": truncatefn(gt_out)}
            else:
                all_results.append(-4)
                return all_results, {"error": repr(e), "error_code": -4, "error_message": "Runtime Error",
                                     "inputs": truncatefn(gt_inp), "expected": truncatefn(gt_out)}
        finally:
            signal.alarm(0)
            faulthandler.disable()
    return all_results, {"execution time": total_execution}


def grade_stdio(code: str, all_inputs: list, all_outputs: list, timeout: int):
    code = clean_if_name(code)
    code = make_function(code)
    compiled_sol = compile_code(code, timeout)
    if compiled_sol is None:
        return
    method = get_function(compiled_sol, "wrapped_function")
    if method is None:
        return
    all_results = []
    total_execution_time = 0
    for idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
        signal.alarm(timeout)
        faulthandler.enable()
        signal.alarm(timeout)
        with Capturing() as captured_output:
            try:
                start = time.time()
                call_method(method, gt_inp)
                total_execution_time += time.time() - start
                signal.alarm(0)
            except Exception as e:
                signal.alarm(0)
                if "timeoutexception" in repr(e).lower():
                    all_results.append(-3)
                    return all_results, {"error": repr(e), "error_code": -3,
                                         "error_message": "Time Limit Exceeded",
                                         "inputs": truncatefn(gt_inp), "expected": truncatefn(gt_out)}
                else:
                    all_results.append(-4)
                    return all_results, {"error": repr(e), "error_code": -4, "error_message": "Runtime Error",
                                         "inputs": truncatefn(gt_inp), "expected": truncatefn(gt_out)}
            finally:
                signal.alarm(0)
                faulthandler.disable()
        prediction = captured_output[0]
        stripped_prediction_lines = get_stripped_lines(prediction)
        stripped_gt_out_lines = get_stripped_lines(gt_out)
        WA_send_args = {"output": truncatefn(prediction), "inputs": truncatefn(gt_inp),
                        "expected": truncatefn(gt_out), "error_code": -2}
        if len(stripped_prediction_lines) != len(stripped_gt_out_lines):
            all_results.append(-2)
            WA_send_args["error_message"] = "Wrong answer: mismatched output length"
            return all_results, WA_send_args
        for output_line_idx, (stripped_prediction_line, stripped_gt_out_line) in enumerate(
                zip(stripped_prediction_lines, stripped_gt_out_lines)):
            WA_send_args["error_message"] = (
                f"Wrong answer at {output_line_idx=}: {truncatefn(stripped_prediction_line)} "
                f"!= {truncatefn(stripped_gt_out_line)}")
            if stripped_prediction_line == stripped_gt_out_line:
                continue
            success, decimal_prediction_line = convert_line_to_decimals(stripped_prediction_line)
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args
            success, decimal_gtout_line = convert_line_to_decimals(stripped_gt_out_line)
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args
            if decimal_prediction_line == decimal_gtout_line:
                continue
            all_results.append(-2)
            return all_results, WA_send_args
        all_results.append(True)
    return all_results, {"execution time": total_execution_time}


def reliability_guard(maximum_memory_bytes=None):
    if maximum_memory_bytes is not None:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        if not platform.uname().system == "Darwin":
            resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))
    faulthandler.disable()
    import builtins
    builtins.quit = None
    builtins.help = None  # the official __builtins__["help"], reached through the module: this
    # worker runs as __main__, where __builtins__ is the module and item assignment would fail
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None
    import shutil
    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    import subprocess
    subprocess.Popen = None
    import sys
    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None


def run_test(sample, test=None, debug=False, timeout=6):
    signal.signal(signal.SIGALRM, timeout_handler)
    reliability_guard()
    try:
        in_outs = json.loads(sample["input_output"])
    except ValueError as e:
        raise e
    if in_outs:
        if in_outs.get("fn_name") is None:
            which_type = "standard_input"
            method_name = None
        else:
            which_type = "call_based"
            method_name = in_outs["fn_name"]
    if which_type == "call_based":
        signal.alarm(timeout)
        try:
            results, metadata = grade_call_based(code=test, all_inputs=in_outs["inputs"],
                                                 all_outputs=in_outs["outputs"], fn_name=method_name,
                                                 timeout=timeout)
            return results, metadata
        except Exception as e:
            return [-4], {"error_code": -4, "error_message": f"Error during testing: {e}"}
        finally:
            signal.alarm(0)
    else:
        signal.alarm(timeout)
        try:
            results, metadata = grade_stdio(code=test, all_inputs=in_outs["inputs"],
                                            all_outputs=in_outs["outputs"], timeout=timeout)
            return results, metadata
        except Exception as e:
            return [-4], {"error_code": -4, "error_message": f"Error during testing: {e}"}
        finally:
            signal.alarm(0)


if __name__ == "__main__":
    payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
    try:
        results, metadata = run_test(payload["sample"], test=payload["code"], debug=False,
                                     timeout=payload["timeout"])
    except Exception as e:  # a crash the run_test wrapper itself cannot hold
        results, metadata = [-5], {"error_code": -5, "error_message": f"TestRunnerError: {e!r}"}
    print("@@RESULT@@" + json.dumps({"results": [bool(r) if r is True or r is False else r for r in results],
                                     "metadata": metadata}))
'''


def score_one(io_payload: dict, code: str, timeout: int = TEST_TIMEOUT) -> tuple[list, dict]:
    """One generation against one problem's tests: the official check_correctness, a process around
    the worker, the official global timeout, a fresh cwd, a scrubbed env, no network where allowed."""
    import bench_product  # lazy: the netns probe (and its guard's habits) come from the house sandbox
    n_inputs = len(io_payload["inputs"])
    budget = (timeout + 1) * n_inputs + 5  # the official join timeout
    with tempfile.TemporaryDirectory(prefix="lcb-v6-") as tmp:
        worker = Path(tmp) / "worker.py"
        payload = Path(tmp) / "payload.json"
        out_path, err_path = Path(tmp) / "worker-out.txt", Path(tmp) / "worker-err.txt"
        worker.write_text(WORKER_PROGRAM, encoding="utf-8")
        payload.write_text(json.dumps({"sample": {"input_output": json.dumps(io_payload)},
                                       "code": code, "timeout": timeout}), encoding="utf-8")
        env = {"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "LANG": "C.UTF-8", "PYTHONHASHSEED": "0",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        argv = bench_product.netns_prefix() + [sys.executable, "-I", "-B", str(worker), str(payload)]
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            proc = subprocess.Popen(argv, cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=err, start_new_session=True)
            try:
                proc.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                subprocess.run(["kill", "-9", "--", "-" + str(proc.pid)], check=False)
                proc.wait(timeout=10)
                return [-1] * n_inputs, {"error_code": -1, "error_message": "global timeout"}
        lines = [ln for ln in out_path.read_text(encoding="utf-8", errors="replace").splitlines()
                 if ln.startswith("@@RESULT@@")]
        if not lines:
            stderr_tail = err_path.read_text(encoding="utf-8", errors="replace")[-400:]
            return [-1] * n_inputs, {"error_code": -1, "error_message": "no verdict (worker died)",
                                     "stderr_tail": stderr_tail}
        verdict = json.loads(lines[-1][len("@@RESULT@@"):])
        return verdict["results"], verdict["metadata"]


def _score_task(task):
    payload_path, code, timeout = task
    try:
        payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
        # the scratch file holds the official sample's shape ({"input_output": "<json string>"}),
        # the shape the worker parses; score_one wants the bare dict
        io = payload["input_output"]
        io = json.loads(io) if isinstance(io, str) else io
        return score_one(io, code, timeout)
    except Exception as e:  # the official -5 TestRunnerError
        return [-5], {"error_code": -5, "error_message": f"TestRunnerError: {e!r}"}


def bootstrap_interval(passed: list[bool], n_boot: int = 10000, seed: int = 0) -> list[float]:
    """95% percentile interval over resamples of the problems; seed 0, the house's determinism."""
    rng = random.Random(seed)
    n = len(passed)
    if n == 0:
        return [0.0, 0.0]
    stats = sorted(sum(1 for i in (rng.randrange(n) for _ in range(n)) if passed[i]) / n
                   for _ in range(n_boot))
    lo, hi = stats[int(0.025 * n_boot)], stats[min(n_boot - 1, int(0.975 * n_boot))]
    return [round(100 * lo, 2), round(100 * hi, 2)]


def selfcheck_scoring(args) -> None:
    """Three synthetic scorings through the REAL production path -- a scratch file in the official
    sample's shape, read back through `_score_task`, the exact route the first read broke on (the
    wrapper reached score_one whole and every reply scored KeyError -5 while a selfcheck that called
    score_one directly stayed green). A scoring path that cannot score a trivial pass refuses before
    it wastes a read."""
    cases = [
        ("a passing stdin program", {"inputs": ["1 2\n"], "outputs": ["3\n"], "fn_name": None},
         "a, b = map(int, input().split())\nprint(a + b)\n", True),
        ("a wrong stdin answer", {"inputs": ["1 2\n"], "outputs": ["3\n"], "fn_name": None},
         "a, b = map(int, input().split())\nprint(a * b)\n", False),
    ]
    with tempfile.TemporaryDirectory(prefix="lcb-v6-selfcheck-") as tmp:
        for i, (name, io, code, want_pass) in enumerate(cases):
            path = Path(tmp) / f"case-{i}.json"
            path.write_text(json.dumps({"input_output": json.dumps(io)}), encoding="utf-8")
            results, metadata = _score_task((str(path), code, TEST_TIMEOUT))
            got_pass = all(r is True for r in results)
            if got_pass != want_pass or not results:
                raise SystemExit(f"the scoring selfcheck failed on {name}: results {results}, "
                                 f"metadata {json.dumps(metadata)[:300]} -- the read refuses")
    say("scoring selfcheck holds (through the scratch-file path: a pass scores True, a wrong answer "
        "scores its mismatch)")
    return None


def read(args) -> int:
    """Score the replies, the official rule (a problem passes when every test passes), and write the
    artefact: pass@1 per mode, its cells, the interval, the claim beside it, the cracks. The payloads
    stream to a scratch dir one pass (all of them is ~4.4 GB, and the heads split exists so no reader
    ever holds that in memory); the scratch goes when the scoring is done. The scoring selfcheck runs
    first: a read that cannot score refuses before it lies."""
    selfcheck_scoring(args)
    replies_paths = [Path(p) for p in args.replies.split(",")]
    json_path = Path(args.json)
    seen: dict = {}
    files_meta = []
    signatures: set[tuple] = set()
    for path in replies_paths:
        if not path.exists():
            raise SystemExit(f"{path} is missing: --mode run comes first")
        n_read = 0
        for r in iter_lines_of_replies(path):
            seen[(r["question_id"], r["mode"])] = r  # a later file overrides its (id, mode) rows
            n_read += 1
            signatures.add(decode_signature(r))
        # rows READ from the file, not new keys: a redo file mostly overrides the base's rows
        files_meta.append({"file": str(path), "rows": n_read})
    rows = list(seen.values())
    if not rows:
        raise SystemExit(f"--replies holds no rows")
    # a merged read holds one slot count: a batched reply is another decode condition
    slots = slot_count_of(rows)
    # one order for every read of the same rows: a two-slot file lands in finish order, and per_task and the
    # bootstrap's draws move with it (the cold read's row-order note). A single-stream file is already in this
    # order, so nothing registered moves
    rows.sort(key=lambda r: (r["question_id"], r["mode"]))
    one_decode(signatures, "the read (--replies)")
    # the budget registration's pairing control: a merged read that holds redo rows must also hold
    # their base file, and the pairing must be exact -- a redo of a row that was not cut is refused,
    # and every cut base row of the redone modes must have its redo (an interim read that redoes only
    # some modes is legitimate; its still-cut share is stated, not hidden)
    redo_rows = [r for r in rows if r.get("redo_of")]
    still_cut: dict = {}
    if redo_rows:
        base_path = next((Path(p) for p in args.replies.split(",")
                          if Path(p).name == Path(redo_rows[0]["redo_of"]["file"]).name), None)
        if base_path is None:
            raise SystemExit(f"the redo file names base {redo_rows[0]['redo_of']['file']!r}, which is not "
                             f"among --replies: the merged read needs both inputs")
        still_cut = check_redo_pairing(base_path, redo_rows)
        if any(still_cut.values()):
            raise SystemExit(f"cut base rows without a redo row in the redone modes "
                             f"{sorted({r['mode'] for r in redo_rows})}: {still_cut} -- the merged read "
                             f"must be complete in every redone mode")
    refusal = smoke_content_refusal(rows)
    if refusal:
        raise SystemExit(refusal)
    wanted = {r["question_id"] for r in rows}
    scratch = Path(args.data_dir) / "read-scratch"
    say(f"streaming payloads for {len(wanted)} problems into {scratch} ...")
    found = write_payloads(Path(args.data_dir), wanted, scratch)
    if found != len(wanted):
        raise SystemExit(f"{len(wanted) - found} of the rows' question ids are not in release_v6: "
                         f"the data moved under a run")
    tasks, keys = [], []
    for row in rows:
        tasks.append((scratch / f"{row['question_id']}.json", row["extracted"], TEST_TIMEOUT))
        keys.append(row)
    say(f"scoring {len(tasks)} replies over {len(wanted)} problems, {args.workers} workers, "
        f"{TEST_TIMEOUT} s a test ...")
    from concurrent.futures import ProcessPoolExecutor
    verdicts = {}
    t0 = time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (results, metadata) in enumerate(pool.map(_score_task, tasks, chunksize=1)):
                passed = all(r is True for r in results)
                verdicts[i] = {"results": results, "passed": passed, "n_tests": len(results),
                               "metadata": metadata}
                if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                    rate = (i + 1) / (time.monotonic() - t0)
                    say(f"  {i + 1}/{len(tasks)} scored, {rate:.1f} rows/s, "
                        f"eta {(len(tasks) - i - 1) / max(rate, 1e-9) / 60:.0f} min")
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)
    n_error = sum(1 for v in verdicts.values() if is_scoring_fault(v["results"], v["metadata"]))
    if n_error == len(verdicts):
        sample = next(iter(verdicts.values()))["metadata"]
        raise SystemExit(f"every one of {len(verdicts)} verdicts is a scoring fault (sample: "
                         f"{json.dumps(sample)[:300]}) -- the artefact is not written: this is a fault of the "
                         f"path, not a result; fix the path and re-run the read")
    heads = {h["question_id"]: h for h in load_heads(Path(args.data_dir))}
    by_mode: dict = {}
    for i, row in enumerate(keys):
        v = verdicts[i]
        head = heads[row["question_id"]]
        slot = by_mode.setdefault(row["mode"], {"rows": []})
        slot["rows"].append({"qid": row["question_id"], "platform": head["platform"],
                             "difficulty": head["difficulty"], "contest_date": head["contest_date"][:10],
                             "passed": v["passed"], "n_tests": v["n_tests"], "results": v["results"],
                             "error_code": v["metadata"].get("error_code")})
    manifest = load_manifest()
    budgets_by_mode: dict = {}
    for r in rows:
        mode = r["mode"]
        mt = (r.get("decoding") or {}).get("max_tokens")
        slot = budgets_by_mode.setdefault(mode, {})
        slot[str(mt)] = slot.get(str(mt), 0) + 1
    sampled = next((r["decoding"] for r in rows if (r.get("decoding") or {}).get("temperature")), None)
    what, card_claim = read_labels({m: len({r["qid"] for r in slot["rows"]}) for m, slot in by_mode.items()},
                                   sampled is not None, args.flag, args.comparand, parallel=slots)
    model_block = {"base": args.base,
                   "runtime": ("llama.cpp q8_0 + DSpark (decision 119)" if args.spec == "draft-dspark"
                               else "llama.cpp q8_0, no drafter"),
                   "gguf": args.gguf, "spec": args.spec or None}
    model_block.update(gguf_record_of(args))
    summary = {
        "what": what,
        "model": model_block,
        "data": {"revision": HF_REVISION, "official_commit": OFFICIAL_COMMIT, "release": "release_v6",
                 "problems": RELEASE_COUNT, "window": [WINDOW_START, WINDOW_END],
                 "parts": {e["name"]: e["sha256"] for e in manifest}},
        "decoding": ({**({"temperature": 0, "top_p": 1, "greedy": True} if sampled is None else
                         {**{k: sampled[k] for k in SAMPLED_FIELDS}, "greedy": False,
                          "seed": "per row (decoding.seed): lcb_v6.row_seed of --sample-seed, the id and the mode"}),
                     "max_new_tokens_rows_by_mode": budgets_by_mode,
                     "parallel": slots,
                     "reply_files": files_meta,
                     "extraction": "official extract_code: the last two ``` fences",
                     "test_timeout_s": TEST_TIMEOUT}),
        "card_claim": card_claim,
        "scorer_validation": {
            "basis": "the official evalplus 0.3.1 cross-check (jepa-frontier, bench-frontier ae750fd7, "
                     "announced in the room 2026-11-26 01:15 UTC): the official pipeline re-scored the "
                     "house greedy row's replies, 541/542 per-task agreement, MBPP+ identical on 378/378",
            "note": "that cross-check validates the house extraction-and-scoring approach on the evalplus "
                    "sets; this run's scorer is an independent official mirror of LiveCodeBench's own "
                    "testing_util at the commit in third_party/livecodebench/NOTICE, and its own controls "
                    "are the mirrored semantics plus this file's stated timeouts",
        },
        "modes": {}, "cracks": [],
        "error_codes": ERROR_CODES,   # what the counts under `errors` mean: a healthy read holds no sample to
        # word them by, so the harness names them itself (the final LCB read's legend came out empty)
    }
    if args.flag:
        summary["flag"] = args.flag  # the line the artefact carries beside its numbers: a licence, a clause
    for mode, slot in sorted(by_mode.items()):
        rows_m = slot["rows"]
        passed_flags = [r["passed"] for r in rows_m]
        entry = {"n": len(rows_m), "passed": sum(passed_flags),
                 "pass@1": round(100 * sum(passed_flags) / len(rows_m), 2),
                 "bootstrap95": bootstrap_interval(passed_flags, seed=args.seed),
                 "cells": {
                     "difficulty": {d: {"n": sum(1 for r in rows_m if r["difficulty"] == d),
                                        "pass@1": round(100 * sum(r["passed"] for r in rows_m if r["difficulty"] == d)
                                                        / max(1, sum(1 for r in rows_m if r["difficulty"] == d)), 2)}
                                    for d in sorted({r["difficulty"] for r in rows_m})},
                     "platform": {pl: {"n": sum(1 for r in rows_m if r["platform"] == pl),
                                       "pass@1": round(100 * sum(r["passed"] for r in rows_m if r["platform"] == pl)
                                                       / max(1, sum(1 for r in rows_m if r["platform"] == pl)), 2)}
                                  for pl in sorted({r["platform"] for r in rows_m})},
                     "site_window_2023-12_2025-05": {
                         "n": sum(1 for r in rows_m if SITE_WINDOW_START <= r["contest_date"] <= SITE_WINDOW_END),
                         "pass@1": round(100 * sum(r["passed"] for r in rows_m
                                                   if SITE_WINDOW_START <= r["contest_date"] <= SITE_WINDOW_END)
                                         / max(1, sum(1 for r in rows_m
                                                      if SITE_WINDOW_START <= r["contest_date"] <= SITE_WINDOW_END)), 2)},
                 },
                 "errors": {str(code): sum(1 for r in rows_m if r["error_code"] == code)
                            for code in sorted({r["error_code"] for r in rows_m if r["error_code"] is not None})}}
        # task by task, for every paired read (a sampled probe against its greedy rows, a comparand against
        # ours): before this key a paired read had to score the replies again
        entry["per_task"] = [{"qid": r["qid"], "passed": r["passed"], "difficulty": r["difficulty"]}
                             for r in rows_m]
        # what the replies look like beside their verdicts: a format failure is read, never scored as incapacity
        entry["reply_shape"] = reply_shape([r for r in keys if r["mode"] == mode])
        summary["modes"][mode] = entry
    # the first genuine scoring-fault verdicts, verbatim: a broken path must name itself in the
    # artefact. Ordinary row outcomes (-2 wrong, -3 TLE, -4 runtime) are results, not faults; the
    # fault codes are -1 (the worker died or never answered) and -5 (the runner raised)
    samples = []
    for i, row in enumerate(keys):
        v = verdicts[i]
        if v["metadata"].get("error_code") in (-1, -5) and any(r is not True and r is not False for r in v["results"]):
            samples.append({"question_id": row["question_id"], "mode": row["mode"],
                            "metadata": v["metadata"], "results": v["results"]})
        if len(samples) >= 5:
            break
    if samples:
        summary["failure_samples"] = samples
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for mode, entry in summary["modes"].items():
        say(f"{mode}: {entry['passed']}/{entry['n']} = {entry['pass@1']} pass@1, "
            f"95% [{entry['bootstrap95'][0]}, {entry['bootstrap95'][1]}], "
            f"difficulty {entry['cells']['difficulty']}, platform {entry['cells']['platform']}")
    say(f"wrote {json_path}")
    return 0


# --------------------------------------------------------------------------- the run

def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    return {(r["question_id"], r["mode"]) for r in iter_lines_of_replies(path)}


def select_redo_todo(base_path: Path, heads_all: list[dict], modes: list[str], have: set[tuple],
                     smoke: bool = False, limit: int = 0) -> list[tuple]:
    """The budget redo's todo: exactly the base rows whose finish is 'length' and whose mode is in
    `modes`, in the base file's order, each resolved against the FULL heads. The heads here are never
    the smoke's or limit's filtered pair -- the first redo died because a smoke-filtered by_id named
    every other cut id 'missing'."""
    by_id = {pr["question_id"]: pr for pr in heads_all}
    cut = [(r["question_id"], r["mode"]) for r in iter_lines_of_replies(base_path)
           if r.get("finish") == "length" and r.get("mode") in modes]
    if not cut:
        raise SystemExit(f"{base_path} holds no 'length' rows in {modes}: nothing to redo")
    missing = sorted({qid for qid, _ in cut if qid not in by_id})
    if missing:
        raise SystemExit(f"--redo-cut names ids release_v6 does not hold: {missing[:4]}")
    todo = [(by_id[qid], mode) for qid, mode in cut if (qid, mode) not in have]
    if smoke:
        todo = todo[:2]  # the redo smoke: the first two cut rows of the named modes
    elif limit:
        todo = todo[:limit]
    return todo


def mixed_fingerprint(path: Path, gguf_name: str, spec: str | None,
                      incoming: dict[str, tuple] | None = None, parallel: int = 1) -> None:
    """A row is one quant, one decode and one budget; a resume never mixes them (cascade_gguf's own
    guard, carried one field further). Within one file each mode holds a single max_tokens. `incoming` is what
    this run is about to append, per mode: the file's rows of that mode must already be the same decode and
    budget, or the resume would append a second decode to them. `parallel` is the server's slots: the board
    found a batched reply's text moving (docs/log/latency-b1.json), so a two-slot row is another decode
    condition and never joins a single-stream file (rows written before the field are single-stream)."""
    if not path.exists():
        return
    budgets: dict = {}
    signatures: set[tuple] = set()
    for r in iter_lines_of_replies(path):
        if r.get("gguf") != gguf_name or (r.get("spec") or None) != spec:
            raise SystemExit(f"{path} holds rows decoded as {r.get('gguf')}/{r.get('spec')}, not as this run "
                             f"({gguf_name}, {spec}): a resume does not mix quants or decodes")
        if r.get("parallel", 1) != parallel:
            raise SystemExit(f"{path} holds rows decoded on {r.get('parallel', 1)} slot(s) and this run uses "
                             f"{parallel}: a batched reply is another decode condition -- it goes to its own file")
        mode, mt = r.get("mode"), (r.get("decoding") or {}).get("max_tokens")
        if mode in budgets and budgets[mode] != mt:
            raise SystemExit(f"{path} holds {mode} rows at mixed max_tokens ({budgets[mode]} and {mt}): "
                             f"one budget per mode per file -- a budget redo goes to its own file")
        budgets[mode] = mt
        signature = decode_signature(r)
        signatures.add(signature)
        if incoming and mode in incoming and (signature, mt) != incoming[mode]:
            raise SystemExit(f"{path} holds {mode} rows decoded {describe_decode(signature, mt)} and this run "
                             f"decodes {describe_decode(*incoming[mode])}: a resume does not change the decode or "
                             f"the budget -- a new decode goes to a new file")
    one_decode(signatures, str(path))


def describe_decode(signature: tuple, max_tokens) -> str:
    return ("greedy" if signature == (0,) else f"T {signature[0]}") + f" at {max_tokens}"


def gguf_record_of(args) -> dict:
    """The convert step's record, into the read's model block: the row cites frozen bytes by their sha256, not by
    a path alone (the cold read's condition 8). The record must name this run's GGUF with a sha256; anything
    else refuses, so a read never cites other bytes than it scored."""
    if not getattr(args, "gguf_record", ""):
        return {}
    path = ROOT / args.gguf_record
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path} is no convert record: {exc}")
    if not str(rec.get("gguf", "")).endswith(args.gguf) or not rec.get("sha256"):
        raise SystemExit(f"{path} does not name {args.gguf} with a sha256: the read will not cite other bytes")
    return {"gguf_sha256": rec["sha256"], "gguf_bytes": rec.get("bytes"), "hub_model": rec.get("model"),
            "hub_revision": rec.get("revision"),
            "fork_revision_pinned": rec.get("fork_revision_pinned", rec.get("fork_revision")),
            "fork_tree_head": rec.get("fork_tree_head"), "fork_tree_at_pin": rec.get("fork_tree_at_pin")}


def read_labels(sizes: dict[str, int], sampled: bool, flag: str = "",
                comparand: str = "", parallel: int = 1) -> tuple[str, str | None]:
    """The artefact's `what` and its `card_claim`. The row's words belong to a greedy read of the whole release by
    our own model, single-stream; everything else says what it is. A comparand (`--comparand`) is another model
    read through our harness: never our row, and `card_claim` None -- it verifies nothing about MiniCPM5-2B's card
    (the cold read's condition 3: a comparand's full read once called itself our independent row and carried the
    card). A read on more than one slot is a batched decode, another decode condition: never the row either (the
    cold read's finding 9: the slot guard lived only in a resume, so a merged two-slot read would have been
    labelled the row). Any other flagged read (`--flag`: a licence, an arm of a reading, a smoke) is not the row
    either. A sampled decode is never the row, and a read of fewer problems than the release, in any mode (a
    smoke, a probe's tasks, a --limit), is a subset: shaped like the row, so it must say that it is not one."""
    subset = {m: n for m, n in sizes.items() if n < RELEASE_COUNT}
    if comparand:
        what = (f"LiveCodeBench release_v6, a COMPARAND row ({comparand}) read through our harness: the same "
                f"pinned data, official prompt, extraction and scoring as our row; never our row, and never the "
                f"card's verification")
        card = None
    elif parallel > 1:
        what = (f"LiveCodeBench release_v6, a BATCHED read on {parallel} slots through our harness: the "
                f"registered row is single-stream, and a batched reply is another decode condition; never the row")
        card = None
        if flag:
            what += f" -- {flag}"
    elif flag:
        what = f"LiveCodeBench release_v6, a FLAGGED read through our harness, not the row: {flag}"
        card = None
    elif sampled:
        what = ("LiveCodeBench release_v6, a SAMPLED decode: not the greedy row, and the registered words do not "
                "apply to it (wall 3's probe, conclusions.md)")
        card = "none: a sampled decode is not the row that verifies the card"
    else:
        what = "LiveCodeBench release_v6, independent sub-4B row (docs/plan/frontier-benchmarks.md section 2)"
        card = CARD_CLAIM
    if subset:
        what += (f" -- a SUBSET, read on fewer problems than the release's {RELEASE_COUNT} ({subset}): never the "
                 f"row, whatever its numbers look like")
        card = "none: a read of a subset does not verify the card"
    return what, card


def smoke_content_refusal(rows) -> str | None:
    """The smoke's content check (the cold read's condition 5): before this, any two scored replies let the job go
    on. A smoke row that holds no code, or was cut at its budget, is no evidence that the decode works; when
    every smoke row is one of those the read refuses, and the job stops before the full run. A file with no smoke
    row takes no check. A row WRAPPED in an outer markdown fence counts as code when the code is inside the wrapper
    (granite-4.2's shape; the rungs' cold read, G1): the decode works, and the pair's reader reads the shape. And
    a smoke row that THOUGHT in a mode that should not (reasoning above 0 in no-think) refuses on its own: the
    template's switch did not take on this GGUF through the fork, and the row would be labelled what it is not
    (a think row may think: its block is opened by the template). Any reasoning at all refuses, a one-character
    whitespace split included: the row keeps no reasoning text to strip (a claim the second read asked to build or
    drop; dropped, 2026-12-03), and a false refusal costs a smoke."""
    smoke = [r for r in rows if r.get("smoke")]
    if not smoke:
        return None
    # the server's split (reasoning_chars) or the text itself: a think tag in a row that should not think
    thought = [(r.get("question_id"), r.get("mode"), r.get("reasoning_chars"), "<think>" in (r.get("reply") or ""))
               for r in smoke if r.get("mode") != "think"
               and ((r.get("reasoning_chars") or 0) > 0 or "<think>" in (r.get("reply") or ""))]
    if thought:
        return (f"a smoke row thought in a mode that should not (id, mode, reasoning_chars, a think tag in the "
                f"reply: {thought}): the template's no-think switch did not take on this GGUF through the fork, or "
                f"the server did not split the thought, and the read refuses before the full run")
    bare = [(r.get("question_id"), r.get("mode"), r.get("finish"),
             bool((r.get("extracted") or "").strip()) or bool(inner_code(r).strip())) for r in smoke]
    if all(finish == "length" or not code for _, _, finish, code in bare):
        return (f"every smoke row holds no code or was cut at its budget (id, mode, finish, code: {bare}): the "
                f"smoke is no evidence that the decode works, and the read refuses before the full run")
    return None


def tasks_from_json(path: Path) -> str:
    """`--tasks`' value from a selection artefact: its 'order' list, as written, no id retyped by hand."""
    try:
        order = json.loads(path.read_text(encoding="utf-8"))["order"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"{path} is no selection artefact with an 'order' list: {exc}") from exc
    if not isinstance(order, list) or not order or not all(isinstance(t, str) and t.strip() for t in order):
        raise SystemExit(f"{path}: 'order' must be a list of question ids")
    return ",".join(order)


def slot_count_of(rows) -> int:
    """The one slot count a merged read holds (the cold read's finding 9: the guard lived only in a resume, so a
    merged two-slot read would have been labelled the row). Rows written before the field are single-stream."""
    counts = sorted({r.get("parallel", 1) for r in rows})
    if len(counts) > 1:
        raise SystemExit(f"--replies holds rows decoded on {counts} slot(s): a batched reply is another decode "
                         f"condition and never joins a single-stream read")
    return counts[0] if counts else 1


def server_argv_for(port: int, ctx: int, parallel: int, server, model: str, spec, draft, draft_n_max: int):
    """The server's launch at `parallel` slots: llama.cpp divides `--ctx-size` among the slots, so each slot
    holds `ctx` when the server's context is their product."""
    import minicpm_gguf as M
    return M.server_args(server, model, port=port, ctx=ctx * parallel, parallel=parallel,
                         spec=spec, draft=draft, draft_n_max=draft_n_max)


def vram_refusal(vram_mib, parallel: int, ceiling_mib: int) -> str | None:
    """A multi-slot server's one hard stop at ready. The server allocates every slot's cache before it answers
    /health, so the VRAM read at ready already holds them all: over the ceiling, nothing decodes. The ceiling is
    the card less a stated margin (the default, 6,016 of 6,144 MiB), NOT a guess at what two slots take -- the
    cold read's finding 6: a 5,900 ceiling sat 4 to 160 MiB under where a fitting two-slot server lands (about
    5,896 by the repository's own rows), so it could refuse a server that fits. A server that does not fit dies
    at load and is reported by `ready`, which is another failure and says so. A single-stream run is the
    registered path and takes no ceiling."""
    if parallel <= 1:
        return None
    if vram_mib is None:
        return f"no VRAM reading here, so a {parallel}-slot server cannot be checked: refused"
    if vram_mib > ceiling_mib:
        return (f"{parallel} slots take {vram_mib} MiB at ready, over the {ceiling_mib} MiB ceiling (the card "
                f"less its stated margin): refused before anything decoded")
    return None


CARD_MIB = 6144          # the laptop's RTX 3060 mobile
VRAM_MARGIN_MIB = 128    # the desktop and the decode's own working set, as the single-stream runs showed them
VRAM_CEILING_MIB = CARD_MIB - VRAM_MARGIN_MIB


def run_slotted(todo: list, parallel: int, work):
    """Yield ``(row, n_done)`` as replies land, with up to `parallel` in flight.

    A request takes the slot that just freed, never its place in the todo (the cold read's finding 1: llama.cpp
    defers a request whose pinned slot is busy instead of moving it, so a pin by place left a slot idle behind a
    slow reply, and measure 1 was biased against the slot). A worker's error propagates to the caller as the
    single stream's does. The caller closes the generator when it stops early, and the pool is then shut down
    WITHOUT waiting (finding 8: a join of the replies in flight outlived run_job's SIGTERM, and llama-server kept
    the card) -- the caller's block stops the server, and the requests in flight end when it does."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    order = iter(enumerate(todo, start=1))
    free = list(range(parallel))            # the slots waiting for work, lowest first
    pool = ThreadPoolExecutor(max_workers=parallel)
    try:
        pending: dict = {}                  # a future to the slot it runs on

        def submit_next() -> bool:
            for fut_n, item in order:       # one item, then back
                slot = free.pop(0)          # the slot that freed
                pending[pool.submit(work, slot, item, fut_n)] = slot
                return True
            return False

        for _ in range(parallel):
            if not submit_next():
                break
        n_done = 0
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            finished = list(done)
            for fut in finished:            # every finished request gives its slot back first
                free.append(pending.pop(fut))
            free.sort()
            for _ in range(len(finished)):  # one new request for each finished one, before any row is yielded:
                submit_next()               # a slot never waits on the file's write
            for fut in finished:
                row = fut.result()          # a dead server's error propagates, as the single stream's does
                n_done += 1
                yield row, n_done
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def in_flight(intervals) -> tuple[int, float]:
    """How many replies were being decoded at once, from their stamps: the peak, and the mean over the time any
    was (the cold read's finding 2). This CAN read 1 -- two slots that merely alternated -- where the old ratio
    of reply seconds to wall read 2.0 on the same rows, because a deferred request's wait counted as reply time.
    Each interval is a (request_at, reply_at) pair on one clock."""
    events = []
    for pair in intervals:
        a, b = (pair if isinstance(pair, (tuple, list)) else (None, None))
        if a is None or b is None or b <= a:
            continue
        events += [(a, 1), (b, -1)]
    if not events:
        return 0, 0.0
    events.sort()
    cur = peak = 0
    integral = busy = 0.0          # the integral of the in-flight count over time, and the time any was in flight
    last = None
    for t, delta in events:
        if cur > 0:
            integral += cur * (t - last)
            busy += t - last
        cur += delta
        peak = max(peak, cur)
        last = t
    return peak, round(integral / busy, 3) if busy else 0.0


def run_summary(args, out: Path, start: dict) -> dict:
    """One start's account of a decode, appended to the file beside its rows (the cold read's findings 2, 3, 4
    and 6). The wall is timed from ready, not from before the cool start and the load. Two figures say how many
    replies ran at once, and they are not the same: by the rows' stamps, how many REQUESTS were outstanding at the
    client (they bracket the request, so under a free-slot scheduler they read 2 by construction); and by the
    server's own `predicted_ms`, summed and set against the wall, how many the SERVER decoded at once -- this one
    reads 1.0 when two slots merely alternated, and it is the evidence a reading may use. The completion tokens are
    here because two arms that generated different token counts do not compare by wall alone. And it is one record
    a start, never an overwrite: an arm resumed shows two records, and a reading takes an arm with one."""
    outstanding_peak, outstanding_mean = in_flight(start["intervals"])
    wall = start["wall"]
    decode_ms = start.get("server_decode_ms")
    decode_s = decode_ms / 1000 if decode_ms is not None else None
    return {
        "what": "one LCB decode's own account of one start (the rows beside it carry each reply's seconds, stamps "
                "and the server's timings)",
        "file": str(out), "started_utc": start["started_utc"],
        "parallel": args.parallel, "rows_this_start": start["n_done"],
        "wall_s": round(wall, 2),                              # from ready to the last row of this start
        "reply_seconds_s": round(start["reply_seconds"], 2),
        "completion_tokens": start["tokens"],
        "completion_tokens_per_s": round(start["tokens"] / max(wall, 1e-9), 2),
        "requests_outstanding_peak": outstanding_peak,       # by the rows' stamps: the client's view
        "requests_outstanding_mean": outstanding_mean,
        "server_decode_s": round(decode_s, 2) if decode_s is not None else None,   # the server's predicted_ms, summed
        "decoded_at_once": round(decode_s / wall, 3) if decode_s is not None and wall > 0 else None,
        "slots_used": sorted(start["slots_used"]), "vram_mib_ready": start["vram_ready"],
        "gguf": args.gguf, "spec": args.spec or None, "temperature": args.temperature,
    }


def read_run_records(path: Path) -> list[dict]:
    """The starts a decode's account holds, oldest first; the first shape of the file was one record alone."""
    if not path.exists():
        return []
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path} is no run account: {exc}")
    if isinstance(got, dict):
        return [got]
    if not isinstance(got, list):
        raise SystemExit(f"{path} is no run account: a {type(got).__name__}, not a list of starts")
    return got


def append_run_record(path: Path, record: dict) -> int:
    """One record a start, appended; the record is given the index it lands at, and that index is returned."""
    records = read_run_records(path)
    record["start_index"] = len(records)
    path.write_text(json.dumps(records + [record], indent=1) + "\n", encoding="utf-8")
    return len(records)


def run(args) -> int:
    import a55_simple as S1  # the CPU guard between rows, the resumable exit
    import dory_llamacpp as D
    import minicpm_gguf as M

    p = M.fork_paths(args.tools)
    gguf = ROOT / args.gguf
    if not M.usable_gguf(gguf):
        raise SystemExit(f"{args.gguf} is no usable GGUF: minicpm_gguf.py --mode convert comes first")
    spec = args.spec or None
    draft = str(ROOT / args.draft) if args.draft else None
    if spec == "draft-dspark" and not (draft and Path(draft).exists()):
        raise SystemExit(f"no drafter GGUF at {args.draft!r}: minicpm_gguf.py --mode convert --drafter comes first")
    heads_all = load_heads(Path(args.data_dir), start_date=args.start_date or None,
                           end_date=args.end_date or None)
    if not (args.limit or args.tasks or args.smoke or args.start_date or args.end_date):
        assert_release(heads_all)  # the unfiltered run is the release's row: the gate holds here too
    if args.tasks:
        want = [t.strip() for t in args.tasks.split(",") if t.strip()]
        by_id = {pr["question_id"]: pr for pr in heads_all}
        missing = [t for t in want if t not in by_id]
        if missing:
            raise SystemExit(f"--tasks names ids release_v6 does not hold: {missing[:4]}")
        problems = [by_id[t] for t in want]
    elif args.smoke:
        by_type: dict = {}
        for pr in heads_all:
            by_type.setdefault(pr["test_type"], pr)
        problems = sorted(by_type.values(), key=lambda pr: pr["question_id"])
        if len(problems) < 2:
            raise SystemExit("the smoke wants one stdin-type and one functional-type problem; the data holds "
                             f"{len(problems)}")
    else:
        problems = heads_all[:args.limit] if args.limit else heads_all
    out = Path(args.out)
    have = done_keys(out)
    if args.redo_cut:
        # the budget probe: re-decode exactly the rows the base run cut at its budget, at a bigger
        # one. The redo rows go to a NEW file -- a row is one decode setting, budgets never mix.
        # The selection is against the FULL heads, never the smoke's or limit's filtered pair: the
        # first redo died because a smoke-filtered by_id named every other cut id 'missing'.
        base = Path(args.redo_cut)
        if not base.exists():
            raise SystemExit(f"{base} is missing: the base decode comes first")
        if out.resolve() == base.resolve():
            raise SystemExit("--redo-cut needs its own --out: budgets never mix in one file")
        if not args.budget or args.budget <= 0:
            raise SystemExit("--redo-cut needs --budget N (the bigger max_new_tokens)")
        if not args.resume and out.exists():
            raise SystemExit(f"{out} exists: --resume goes on from it, or move it aside")
        todo = select_redo_todo(base, heads_all, args.modes.split(","), have,
                                smoke=args.smoke, limit=args.limit)
        budgets = {mode: args.budget for _, mode in todo}
    else:
        todo = [(pr, mode) for pr in problems for mode in args.modes.split(",")
                if (pr["question_id"], mode) not in have]
        budgets = {mode: args.budget or MAX_NEW[mode] for mode in args.modes.split(",")}
    # the file must hold THIS run's decode and budget in every mode it is about to receive: a resume that changed
    # the temperature, the seed or the budget would append rows of another decode to it
    incoming = {mode: (decode_signature({"decoding": {**decode_fields(args.temperature, 0), "max_tokens": budgets[mode]}}),
                       budgets[mode]) for _, mode in todo}
    mixed_fingerprint(out, gguf.name, spec, incoming, parallel=args.parallel)
    if not todo:
        say(f"{out} holds every row already; nothing to decode")
        return 0
    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine")
    seen: dict = {}
    tally: dict = {}
    modes = args.modes.split(",")
    argv = server_argv_for(args.port, args.ctx, args.parallel, p["server"], str(gguf), spec, draft,
                           args.draft_n_max)
    log = Path(args.tools) / f"lcb-v6-{gguf.stem}{'-' + spec if spec else ''}.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    t_start = None
    try:
        with D.serving(args, p["server"], str(gguf), 1, log, seen, argv=argv) as proc:
            up = D.ready(args.port, proc, log=log)
            # the account's clock starts at ready: before it are the cool start (up to 600 s) and the load,
            # which are no arm's decode (the cold read's finding 4)
            t_start = time.monotonic()
            started_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            vram = D.vram_mib()
            say(f"llama-server on {gguf.name}{' + ' + spec if spec else ''}, ctx {args.ctx}"
                + (f" x {args.parallel} slots" if args.parallel > 1 else "")
                + f", ready in {up:.1f} s; {len(todo)} replies to go, {len(have)} done; VRAM {vram} MiB; "
                f"modes {modes}, max-new {budgets}")
            refusal = vram_refusal(vram, args.parallel, args.vram_max)
            if refusal:
                # the measured figure goes in a file too, not only in the line (the second cold read): a record
                # with no rows, which every reader refuses
                record = run_summary(args, out, {"started_utc": started_utc, "n_done": 0, "wall": 0.0,
                                                 "reply_seconds": 0.0, "tokens": 0, "intervals": [],
                                                 "slots_used": set(), "vram_ready": vram, "server_decode_ms": None})
                record["refused"] = refusal
                append_run_record(out.with_name(out.stem + ".run.json"), record)
                raise SystemExit(refusal)
            runtime = ("llama.cpp q8_0 + DSpark (decision 119)" if spec == "draft-dspark"
                       else "llama.cpp q8_0, no drafter")
            stop = 0
            with open(out, "a", encoding="utf-8") as fh:

                def decode_one(slot, problem, mode, n):
                    """One reply: the request built as the single stream builds it, pinned to `slot` when the
                    server has several; the row as every run writes it."""
                    guard.check()
                    sampled = decode_fields(args.temperature,
                                            row_seed(args.sample_seed, problem["question_id"], mode))
                    body = {"model": "dory", "messages": build_messages(problem), "max_tokens": budgets[mode],
                            **sampled}
                    if args.smoke:
                        # the smoke's seed control compares two sessions: every request recomputes its prompt, so
                        # an interrupted smoke cannot leave one file's rows prefix-cached and the other's not
                        body["cache_prompt"] = False
                        if n == 1:
                            body["verbose"] = True   # the server echoes the sampler it applied: a control, not an argument
                    kwargs = D.THINKING["on"] if mode == "think" else D.THINKING["off"]
                    if kwargs:
                        body["chat_template_kwargs"] = kwargs
                    if slot is not None:
                        # the pin: the fork's chat endpoint copies every remaining property through (tools/server/
                        # server-common.cpp, oaicompat_chat_params_parse: "llama.cpp-specific params ... via OAI
                        # endpoint") and the completion handler reads it (server-context.cpp: task.id_slot =
                        # json_value(data, "id_slot", -1)), both at the fork's pinned revision 98a74c97. The slot
                        # is the one that freed (`run_slotted`), never this request's place in the todo: llama.cpp
                        # defers a request whose pinned slot is busy instead of moving it
                        body["id_slot"] = slot
                    # the stamps that say how many replies were in flight (the cold read's finding 2): the clock
                    # is the machine's, so two arms and a resumed start read on one
                    request_at = time.time()
                    got = D.post(args.port, body, timeout=args.timeout)
                    reply = D.reply_of(got)
                    reply_at = time.time()
                    content = reply.get("reply") or ""
                    row = {"question_id": problem["question_id"], "mode": mode, "gguf": gguf.name,
                           "spec": spec, "smoke": bool(args.smoke), "model": args.base, "runtime": runtime,
                           "parallel": args.parallel,
                           "decoding": {**sampled, "max_tokens": budgets[mode]},
                           "messages": body["messages"], "reply": content,
                           "reasoning_chars": reply.get("reasoning_chars"), "finish": reply.get("finish"),
                           "usage": reply.get("usage"), "seconds": round(reply_at - request_at, 2),
                           "request_at": request_at, "reply_at": reply_at,
                           "decode_tok_s": reply.get("decode_tok_s"), "extracted": extract_code(content)}
                    if slot is not None:
                        row["slot"] = slot
                    if args.redo_cut:
                        row["redo_of"] = {"file": args.redo_cut, "base_budget": MAX_NEW[mode],
                                          "budget": args.budget}
                    echoed = ((got.get("__verbose") or {}).get("generation_settings") or {}) if body.get("verbose") else {}
                    if echoed:
                        row["server"] = {k: echoed.get(k) for k in SERVER_FIELDS if k in echoed}
                    # the server's own clock for this slot (the cold read's finding 2, second read): the stamps
                    # above bracket the CLIENT's request, so they count requests outstanding, not replies decoding.
                    # Summed over the rows and set against the wall, predicted_ms says how many the server decoded
                    # at once -- and reads 1.0 when two slots merely alternated
                    timings = got.get("timings") or {}
                    row["server_timings"] = {k: timings[k] for k in ("prompt_ms", "predicted_ms", "predicted_n",
                                                                      "prompt_n") if timings.get(k) is not None}
                    return row

                n_done, reply_seconds, slots_used = 0, 0.0, set()
                intervals: list = []      # every landed row's (request_at, reply_at): requests outstanding at the client
                tokens = 0                 # the completion tokens generated: two arms compare by these too
                server_decode_ms = 0.0     # the server's own predicted_ms, summed: how many it decoded at once
                server_timed = False

                def landed(row):
                    """A finished row goes to the file at once, in the order replies land, and the progress line
                    follows every 25."""
                    nonlocal n_done, reply_seconds, tokens, server_decode_ms, server_timed
                    n_done += 1
                    reply_seconds += row["seconds"]
                    tokens += (row.get("usage") or {}).get("completion_tokens") or 0
                    predicted_ms = (row.get("server_timings") or {}).get("predicted_ms")
                    if predicted_ms is not None:
                        server_decode_ms += predicted_ms
                        server_timed = True
                    if row.get("request_at") is not None and row.get("reply_at") is not None:
                        intervals.append((row["request_at"], row["reply_at"]))
                    if row.get("slot") is not None:
                        slots_used.add(row["slot"])
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    tally[row["finish"]] = tally.get(row["finish"], 0) + 1
                    if n_done % 25 == 0 or n_done == len(todo):
                        rate = n_done / (time.monotonic() - t_start)
                        say(f"  {n_done}/{len(todo)} replies, {rate:.2f} rows/s, "
                            f"eta {(len(todo) - n_done) / max(rate, 1e-9) / 3600:.1f} h, "
                            f"VRAM {D.vram_mib()} MiB, last {row['seconds']} s "
                            f"({row['finish']}, {row['decode_tok_s']} tok/s)"
                            + (f", finish reasons since this start: {tally}" if args.temperature > 0 else ""))

                if args.parallel <= 1:
                    for n, (problem, mode) in enumerate(todo, start=1):
                        try:
                            row = decode_one(None, problem, mode, n)
                        except (ConnectionError, TimeoutError, OSError):
                            if seen.get("overheat"):
                                say(f"the heat watch ended the server at row {n}: exit 3, the relay resumes")
                                stop = 3
                                break
                            raise
                        landed(row)
                else:
                    # two or more replies in flight, one a slot; rows land as they finish. The wall time against
                    # the reply time is the evidence that more than one was in flight at once.
                    rows = run_slotted(todo, args.parallel, lambda slot, pm, n: decode_one(slot, pm[0], pm[1], n))
                    try:
                        for row, _ in rows:
                            landed(row)
                    except (ConnectionError, TimeoutError, OSError):
                        if not seen.get("overheat"):
                            raise
                        say(f"the heat watch ended the server with {n_done} of {len(todo)} rows landed: exit 3, "
                            f"the relay resumes")
                        stop = 3
                    finally:
                        rows.close()
                wall = time.monotonic() - t_start
                if n_done:
                    record = run_summary(args, out, {"started_utc": started_utc, "n_done": n_done, "wall": wall,
                                                     "reply_seconds": reply_seconds, "tokens": tokens,
                                                     "intervals": intervals, "slots_used": slots_used,
                                                     "vram_ready": vram,
                                                     "server_decode_ms": server_decode_ms if server_timed else None})
                    if args.parallel > 1:
                        say(f"{args.parallel} slots: {n_done} replies in {wall:.1f} s from ready; the server decoded "
                            f"{record['decoded_at_once']} at once by its own timings (1.0 is one reply at a time, "
                            f"however the slots were used; by the rows' stamps {record['requests_outstanding_mean']} "
                            f"requests were outstanding); {tokens} completion tokens; slots used {sorted(slots_used)}")
                    # the run's own account, in a file, one record a start: the registered two-slot reading
                    # compares these between its arms, and a log line is no artefact
                    append_run_record(out.with_name(out.stem + ".run.json"), record)
            return stop
    finally:
        if seen.get("overheat"):
            say("the run ended on the heat watch's stop; the same config resumes from its rows")


# --------------------------------------------------------------------------- the cli

def build_parser() -> argparse.ArgumentParser:
    """The harness's one parser, built by name so a job config's argv can be run through it in a test
    (the night plan's own control: a config that names a flag the parser lacks fails there, not on the laptop)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=("fetch", "run", "read"))
    ap.add_argument("--data-dir", default="runs/lcb-v6-data")
    ap.add_argument("--gguf", default="runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf")
    ap.add_argument("--base", default="OpenBMB/MiniCPM5-2B", help="the base the row names (the artefact's field)")
    ap.add_argument("--tools", default="runs/dory", help="the Dory fork's tools directory (its built server)")
    ap.add_argument("--spec", default="draft-dspark", choices=("", "draft-dspark"))
    ap.add_argument("--draft", default="runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf")
    ap.add_argument("--draft-n-max", type=int, default=7)
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--ctx", type=int, default=16384, help="prompt plus reply for the longest statement")
    ap.add_argument("--modes", default="no-think,think", help="comma list over " + str(MODES))
    ap.add_argument("--redo-cut", default="", help="a base replies file: re-decode only its 'length' rows")
    ap.add_argument("--budget", type=int, default=0,
                    help="--redo-cut's bigger max_new_tokens; without --redo-cut, a filtered run's budget (the "
                         "release's own row refuses it)")
    ap.add_argument("--out", default="docs/log/eval/lcb-v6-minicpm5/replies.jsonl")
    ap.add_argument("--replies", default="docs/log/eval/lcb-v6-minicpm5/replies.jsonl")
    ap.add_argument("--json", default="docs/log/frontier/lcb-v6-minicpm5.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="one stdin-type and one functional-type problem")
    ap.add_argument("--tasks", default="", help="only these question ids, comma-separated, in this order")
    ap.add_argument("--tasks-json", default="",
                    help="the ids, in this order, are this JSON's 'order' list (scripts/wall3_probe_tasks.py's "
                         "artefact): a probe's 287 ids travel as a committed file, not as 2 KB retyped in a config")
    ap.add_argument("--limit", type=int, default=0, help="the first N problems of the sorted set (0: all)")
    ap.add_argument("--start-date", default="", help="contest_date >= this, YYYY-MM-DD (a filtered row names it)")
    ap.add_argument("--end-date", default="", help="contest_date <= this, YYYY-MM-DD")
    ap.add_argument("--workers", type=int, default=4, help="the read's scoring processes")
    ap.add_argument("--seed", type=int, default=0, help="the bootstrap's seed")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="above 0: a SAMPLED decode with the card's sampler at this temperature (wall 3's probe; "
                         "never the row, which is greedy)")
    ap.add_argument("--sample-seed", type=int, default=0,
                    help="the sampled decode's seed; each row's own is derived from it, its id and its mode")
    ap.add_argument("--timeout", type=float, default=1800.0, help="a reply's read timeout: longer than a heat pause")
    ap.add_argument("--cool-at", type=float, default=85.0)
    ap.add_argument("--cool-to", type=float, default=75.0)
    ap.add_argument("--stop-at", type=float, default=90.0)
    ap.add_argument("--max-wait", type=float, default=600.0)
    ap.add_argument("--start-below", type=float, default=75.0)
    ap.add_argument("--flag", default="",
                    help="a line the artefact carries beside its numbers (a licence flag, a comparand's clause); "
                         "a flagged read is never the row and never carries the card claim")
    ap.add_argument("--comparand", default="",
                    help="the read is another model's row through our harness, named here: never our row, and "
                         "card_claim null")
    ap.add_argument("--gguf-record", default="",
                    help="the convert step's record (json): the read's model block cites the GGUF's sha256 and "
                         "the hub revision from it")
    ap.add_argument("--parallel", type=int, default=1,
                    help="the server's slots, one reply in flight each; each slot holds --ctx (the registered "
                         "rows are single-stream: a batched reply is another decode condition, its own file)")
    ap.add_argument("--vram-max", type=int, default=VRAM_CEILING_MIB,
                    help="with more than one slot: the MiB a server may hold at ready before the run refuses "
                         f"(the default is the card less a stated margin, {CARD_MIB} - {VRAM_MARGIN_MIB})")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.modes.split(",") != [m for m in args.modes.split(",") if m in MODES]:
        raise SystemExit(f"--modes takes {MODES}, comma-separated")
    if args.temperature < 0:
        raise SystemExit("--temperature is 0 (greedy, the row) or above 0 (a sampled probe)")
    if args.parallel < 1:
        raise SystemExit("--parallel is at least 1 slot")
    if args.tasks and args.tasks_json:
        raise SystemExit("--tasks or --tasks-json, not both")
    if args.tasks_json:
        args.tasks = tasks_from_json(Path(args.tasks_json))
    if (args.mode == "run" and args.budget and not args.redo_cut
            and not (args.tasks or args.limit or args.smoke or args.start_date or args.end_date)):
        raise SystemExit("--budget without --redo-cut is for a filtered run (--tasks, --limit, --smoke or a date "
                         "window): the release's own row keeps its registered budgets")
    return {"fetch": fetch, "run": run, "read": read}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
