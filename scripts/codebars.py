#!/usr/bin/env python3
"""Row A64's standard coding bars (decision 71, `docs/plan/own-model-code-design.md`, "Bars"): HumanEval+ and
MBPP+ pass@1 (EvalPlus), scored in `bench_product`'s sandbox. Base-independent: a file of replies goes in, and
pass@1 with its 95% interval comes out. The chosen base, read the same way, is the floor.

Why EvalPlus. HumanEval's own tests are few, so a solution can pass by luck on a handful of asserts. EvalPlus keeps
each problem's base inputs and adds many more (about a thousand a problem in HumanEval+, about a hundred in MBPP+).
A candidate passes only if it returns what the canonical solution returns on every one: exactly, or within the
task's float tolerance. The expected outputs are not stored. Here, as in EvalPlus, they come from running the
canonical solution, in the same sandboxed process, on a fresh copy of each input.

The release files are EvalPlus's own GitHub releases, which its package downloads. They are pinned by sha256 and
cached under `runs/evalplus/`, so neither the `datasets` library nor parquet is needed.

The harness control runs before any model. Every canonical solution must pass (at least 0.98), and two stubs (one
that returns None, one that returns the first argument) must fail (at most 0.10 pass). Both go through the same
assembly and the same sandbox as the replies. `bench_product.humaneval_harness` holds HumanEval to the same rule.

    python3 scripts/codebars.py --mode harness                   # the control, before any model runs
    python3 scripts/codebars.py --mode score --replies runs/x.jsonl --arm base   # {"task_id", "reply"} a line
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import textwrap
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_product as P  # noqa: E402  the sandbox, the program assembly and the code extraction

CACHE = ROOT / "runs" / "evalplus"
SETS = {
    "humanevalplus": {"file": "HumanEvalPlus.jsonl.gz", "n": 164,
                      "url": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/"
                             "HumanEvalPlus.jsonl.gz",
                      "sha256": "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"},
    "mbppplus": {"file": "MbppPlus.jsonl.gz", "n": 378,
                 "url": "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
                 "sha256": "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"},
    # FreshFn: 200 fresh function-level tasks in HumanEval+'s format, written for the paper's claims by an
    # independent author who read no product code (data/fresh-fn/README.md, ae65fb5a). It lives in the repo, not in
    # a release, so it is read from there and pinned by its sha256 like the releases. It is scored once, after its
    # claim is registered (docs/plan/fresh-fn-claims.md): a run names it in --sets, and nothing loads it by default.
    "freshfn": {"local": "data/fresh-fn/tasks.jsonl", "n": 200,
                "sha256": "12667bbec548c4ef6ddb89f9fea2c38cec3519968d35d9a40ef8d32bf723b91f"},
    # FreshFn-2: 500 tasks pinned by its pre-pin harness (docs/log/fresh-fn2/harness-prepin.json) from two Sonnet 5.5
    # authors' 650 drafts, for the second claim (docs/plan/fresh-fn2-claims.md). Scored once, after its registration.
    "freshfn2": {"local": "data/fresh-fn2/tasks.jsonl", "n": 500,
                 "sha256": "0295b3dad7cbda52324f77e1a43f72d8f670f738edca6480e35d7f9d9d79f92d"},
}
# sets whose canonical solution continues the prompt, as HumanEval+'s does. freshfn2 is the second fresh set
# (docs/plan/fresh-fn2-claims.md); its pinned entry in SETS comes with its delivery, so nothing loads it before.
HE_STYLE = ("humanevalplus", "freshfn", "freshfn2")
TIMEOUT = 120.0                    # seconds for one task: the reference and the candidate over every input (EvalPlus
#                                    gives the candidate alone 60)
CANONICAL_MIN, STUB_MAX = 0.98, 0.10
STUBS = ("    return None\n", "    return {first}\n")
BOOT, SEED = 2000, 0
OUT = "docs/log/codebars"

# The check run in the sandbox: the reference and the candidate in namespaces of their own, each called on a fresh
# copy of every input, their outputs compared as EvalPlus compares them. The inputs are first deserialised as
# EvalPlus deserialises MBPP+'s (`evalplus/data/mbpp.py`, `mbpp_deserialize_inputs`): tuples, sets and complex numbers
# that JSON cannot carry. The comparison is `evalplus/eval/__init__.py`'s `unsafe_execute` with its special oracles
# (`evalplus/eval/_special_oracle.py`), read 2026-10-26 from EvalPlus's master (Apache-2.0):
# - exact equality first;
# - eight MBPP+ tasks compare as sets, and three regex tasks only on whether the output is None;
# - four tasks have their own checks;
# - HumanEval's find_zero is checked by the root it finds;
# - floats go through numpy's allclose rule (rtol 1e-7, the task's atol, 1e-6 where the outputs are floats and atol
#   is 0), written out in plain Python because numpy cannot be imported under the sandbox's guard.
CHECK = '''
import copy as _copy, json as _json, math as _math
_task, _mbpp = {task_id!r}, {mbpp!r}
_inputs = _json.loads({inputs!r})

def _deserialize(task_id, inputs):
    n = int(task_id.split("/")[-1])
    if n in (2, 116, 132, 143, 222, 261, 273, 394, 399, 421, 424, 429, 470, 560, 579, 596, 616, 630, 726, 740, 744,
             809):
        return [[tuple(lst) for lst in inp] for inp in inputs]
    if n in (63, 64, 70, 94, 120, 237, 272, 299, 400, 409, 417, 438, 473, 614, 780):
        return [[[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs]
    if n in (75, 413, 444, 753):
        return [[[tuple(lst) for lst in inp[0]]] + [inp[1]] for inp in inputs]
    if n in (106, 750):
        return [[inp[0]] + [tuple(inp[1])] for inp in inputs]
    if n == 115:
        return [[[set(item) if isinstance(item, list) and len(item) else {{}} for item in inp[0]]] for inp in inputs]
    if n == 124:
        return [(float(inp[0]), complex(inp[1])) for inp in inputs]
    if n in (250, 405, 446, 617, 720, 763, 808):
        return [[tuple(inp[0])] + [inp[1]] for inp in inputs]
    if n in (259, 401, 445):
        mod = [[[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs]
        return [[tuple(lst) for lst in inp] for inp in mod]
    if n == 278:
        mod = [[[tuple(item) if isinstance(item, list) else item for item in inp[0]]] for inp in inputs]
        return [[tuple(lst) for lst in inp] for inp in mod]
    if n == 307:
        return [[tuple(inp[0])] + [inp[1], inp[2]] for inp in inputs]
    if n == 722:
        return [[{{key: tuple(value) for key, value in inp[0].items()}}] + inp[1:] for inp in inputs]
    if n == 252:
        return [[complex(inp[0])] for inp in inputs]
    if n in (580, 615, 791):
        def _tup(x):
            return tuple(_tup(i) for i in x) if isinstance(x, list) else x
        return [_tup(inp) for inp in inputs]
    return inputs

if _mbpp:
    _inputs = _deserialize(_task, _inputs)
_ref, _cand = {{}}, {{}}
exec(compile({reference!r}, "<reference>", "exec"), _ref)
_entry = {entry!r}
_f = _ref[_entry]
_SET_EQ =("similar_elements", "find_char_long", "common_in_nested_lists", "extract_singly", "larg_nnum",
           "intersection_array", "find_dissimilar", "Diff")
_NOT_NONE = ("check_str", "text_match_three", "text_starta_endb")

def _surface_Area(base_edge, height):
    slant_height = _math.sqrt((base_edge / 2) ** 2 + height ** 2)
    return round(base_edge ** 2 + 4 * (base_edge * slant_height) / 2)

def _digit_distance_nums(num1, num2):
    a, b = str(num1), str(num2)
    m = max(len(a), len(b))
    return sum(abs(int(x) - int(y)) for x, y in zip(a.zfill(m), b.zfill(m)))

def _poly(xs, x):
    return sum(coeff * _math.pow(x, i) for i, coeff in enumerate(xs))

def _is_floats(x):
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    return False

def _allclose(a, b, rtol, atol):
    # numpy.allclose's rule (|a - b| <= atol + rtol * |b|, NaN never close), element by element, in plain Python so
    # the verdict does not hang on numpy being there
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_allclose(x, y, rtol, atol) for x, y in zip(a, b))
    try:
        return abs(a - b) <= atol + rtol * abs(b)
    except TypeError:
        return False

def _expected(_x):
    _exp = _f(*_copy.deepcopy(_x))
    if _mbpp and _entry in _NOT_NONE and not isinstance(_exp, bool):
        _exp = _exp is not None
    return _exp

def _same(_x, _exp, _out):
    """EvalPlus's verdict on one input: the special oracles, then allclose for floats."""
    _atol = {atol}
    _ok = _out == _exp
    if _mbpp:
        if _entry == "are_equivalent":
            _ok = True
        elif _entry == "sum_div":
            _ok = _ok or _out == 0
        elif _entry == "surface_Area":
            _ok = _ok or abs(_out - _surface_Area(*_x)) <= _atol
        elif _entry == "digit_distance_nums":
            _ok = _ok or _out == _digit_distance_nums(*_x)
        elif _entry in _SET_EQ:
            _ok = set(_out) == set(_exp)
        elif _entry in _NOT_NONE:
            _ok = _out == _exp if isinstance(_out, bool) else _exp == (_out is not None)
    elif _entry == "find_zero":
        return abs(_poly(*_x, _out)) <= _atol
    if _atol == 0 and _is_floats(_exp):
        _atol = 1e-6
    if not _ok and _atol != 0:
        _ok = type(_out) == type(_exp) and (not isinstance(_exp, (list, tuple)) or len(_out) == len(_exp)) and \\
            _allclose(_out, _exp, 1e-07, _atol)
    return _ok
'''

# The candidate, loaded in its own namespace. Its source goes into linecache under the name it is compiled with, so a
# traceback shows the candidate's own failing line, and it is compiled from a variable, so Python 3.14's caret line
# under the calling frame stays short.
LOAD = '''
import linecache as _lc
_src = {candidate!r}
_lc.cache["<candidate>"] = (len(_src), None, _src.splitlines(True), "<candidate>")
exec(compile(_src, "<candidate>", "exec"), _cand)
if _entry not in _cand:
    raise NameError("the code defines no function named %r" % _entry)
_g = _cand[_entry]
'''

# The scorer: every input must hold, and the first that does not ends the program.
SCORE_LOOP = '''
for _i, _x in enumerate(_inputs):
    _exp = _expected(_x)
    _out = _g(*_copy.deepcopy(_x))
    if not _same(_x, _exp, _out):
        raise SystemExit("input %d: the candidate's output differs from the reference's" % _i)
'''

# Test feedback for codeagent (note 33's Level 1): the same verdict on each visible input, each failure reported with
# its values (RLEF's "Failure: <test>: ..." lines) rather than ending the program. A candidate that does not load is
# reported by its own failing line; the report starts on a line of its own, whatever the candidate printed last.
FEEDBACK = "CODEAGENT-FEEDBACK "
FEEDBACK_LOOP = '''
import traceback as _tb

_OFF = {offset}                    # lines of the task's prompt before the model's code (HumanEval+), counted out

def _line(_n):
    return "line %d" % (_n - _OFF) if _n > _OFF else "the prompt's line %d" % _n

def _frames(_e):
    return [_fr for _fr in _tb.extract_tb(_e.__traceback__) if _fr.filename == "<candidate>"]

def _where(_e):
    if isinstance(_e, SyntaxError) and _e.filename == "<candidate>" and _e.lineno:
        return "%s: %s\\n%s: %s" % (_line(_e.lineno), (_e.text or "").strip(), type(_e).__name__, _e.msg)
    _at = ["%s, in %s: %s" % (_line(_fr.lineno), _fr.name, (_fr.line or "").strip()) for _fr in _frames(_e)[-3:]]
    return "\\n".join(_at + ["".join(_tb.format_exception_only(type(_e), _e)).strip()])

def _raised(_e):
    _fr = _frames(_e)
    _at = " (%s, in %s: %s)" % (_line(_fr[-1].lineno), _fr[-1].name, (_fr[-1].line or "").strip()) if _fr else ""
    return "raised " + "".join(_tb.format_exception_only(type(_e), _e)).strip().splitlines()[-1] + _at

def _report(_tested, _fails, _error):
    print("\\n" + {marker!r} + _json.dumps({{"tested": _tested, "failed": len(_fails), "failures": _fails[:{cap}],
                                             "error": _error[-1500:]}}))

try:
{load}
except BaseException as _e:
    _report(0, [], _where(_e))
    raise SystemExit(0)
_fails = []
for _x in _inputs:
    _exp = _expected(_x)
    _args = ", ".join(repr(_a) for _a in _x)[:300]
    try:
        _out = _g(*_copy.deepcopy(_x))
    except BaseException as _e:
        _fails.append({{"args": _args, "expected": repr(_exp)[:300], "got": _raised(_e)[:300]}})
        continue
    try:
        _ok = _same(_x, _exp, _out)
    except Exception:
        _ok = False
    if not _ok:
        _fails.append({{"args": _args, "expected": repr(_exp)[:300], "got": repr(_out)[:300]}})
_report(len(_inputs), _fails, "")
'''
PRELOAD = ("numpy",)               # imported before the sandbox's guard, as EvalPlus's checker has numpy loaded already


def say(message: str) -> None:
    print(f"[codebars] {message}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load(name: str, cache: Path = CACHE, fetch=None) -> list[dict]:
    """One set's tasks: an EvalPlus release from its pinned file (downloaded once into ``cache``), or a set kept in
    the repo (``local``). A file whose sha256 is not the pin is refused, cached, fetched or local: an edited local set
    voids the claim registered on it."""
    spec = SETS[name]
    if "local" in spec:
        data = (ROOT / spec["local"]).read_bytes()
        if sha256_bytes(data) != spec["sha256"]:
            raise SystemExit(f"{spec['local']} has sha256 {sha256_bytes(data)}, not the pin {spec['sha256']}: the set "
                             f"was edited, and the claim registered on it is void")
        rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
        if len(rows) != spec["n"]:
            raise SystemExit(f"{name}: {len(rows)} tasks, not the pinned {spec['n']}")
        return rows
    path = Path(cache) / spec["file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = (fetch or (lambda url: urllib.request.urlopen(url, timeout=120).read()))(spec["url"])
        if sha256_bytes(data) != spec["sha256"]:
            raise SystemExit(f"{spec['url']} has sha256 {sha256_bytes(data)}, not the pin {spec['sha256']}")
        path.write_bytes(data)
    data = path.read_bytes()
    if sha256_bytes(data) != spec["sha256"]:
        raise SystemExit(f"{path} has sha256 {sha256_bytes(data)}, not the pin {spec['sha256']}")
    rows = [json.loads(line) for line in gzip.decompress(data).decode("utf-8").split("\n") if line.strip()]
    if len(rows) != spec["n"]:
        raise SystemExit(f"{name}: {len(rows)} tasks, not the release's {spec['n']}")
    return rows


def reference(task: dict, name: str) -> str:
    """The canonical solution as a program: HumanEval+'s (and FreshFn's) continues its prompt; MBPP+'s stands
    alone."""
    return task["prompt"] + task["canonical_solution"] if name in HE_STYLE else task["canonical_solution"]


def candidate(task: dict, name: str, code: str) -> str:
    """A reply's code as a program. HumanEval+ is assembled as `bench_product.humaneval_program` does, with the
    prompt's imports and helpers kept. MBPP+'s reply stands alone and must define the entry point itself."""
    if name in HE_STYLE:
        return P.humaneval_program({"prompt": task["prompt"], "entry_point": task["entry_point"]}, code)
    return code


def inputs_of(task: dict) -> list:
    """The base inputs and the plus inputs. Mbpp/793's release row has none of the latter, written as ``{}``."""
    return [*task["base_input"], *(task["plus_input"] if isinstance(task["plus_input"], list) else [])]


def disjoint_inputs(task: dict) -> list:
    """The plus inputs that are not also base inputs: what a run shown the base inputs as feedback is scored on (note
    33's disjoint score). EvalPlus's plus inputs repeat some base inputs, and those are dropped. Mbpp/793 has no plus
    inputs, so its list is empty and a reading leaves the task out."""
    seen = {json.dumps(x, sort_keys=True) for x in task["base_input"]}
    plus = task["plus_input"] if isinstance(task["plus_input"], list) else []
    return [x for x in plus if json.dumps(x, sort_keys=True) not in seen]


def code_offset(program: str, code: str) -> int:
    """How many lines of ``program`` come before the reply's ``code``: HumanEval+'s prompt, which the candidate is
    assembled after (as a whole function) or continues (as a completion). 0 for MBPP+, whose reply stands alone."""
    at = program.rfind(textwrap.dedent(code))
    at = program.rfind(code) if at < 0 else at
    return program[:at].count("\n") if at > 0 else 0


def _head(task: dict, name: str, code: str, inputs: list) -> dict:
    program = candidate(task, name, code)
    return {"task_id": task["task_id"], "mbpp": name == "mbppplus", "inputs": json.dumps(inputs),
            "reference": reference(task, name), "candidate": program, "entry": task["entry_point"],
            "atol": float(task.get("atol") or 0.0), "offset": code_offset(program, code)}


def check_program(task: dict, name: str, code: str, inputs: list | None = None) -> str:
    """The scoring program: every input, base and plus unless ``inputs`` says otherwise."""
    return (CHECK + LOAD + SCORE_LOOP).format(**_head(task, name, code, inputs_of(task) if inputs is None else inputs))


def feedback_program(task: dict, name: str, code: str, cap: int = 3) -> str:
    """The visible-test program: the base inputs only, under the scorer's own verdict, its first ``cap`` failures
    printed with their values. The load goes in as text before the one format, since it holds a field of its own."""
    loop = FEEDBACK_LOOP.replace("{load}", textwrap.indent(LOAD.strip("\n"), "    "))
    return (CHECK + loop).format(**_head(task, name, code, list(task["base_input"])), cap=cap, marker=FEEDBACK)


def _sandbox(program: str, *, timeout: float) -> dict:
    return P.run_sandboxed(program, timeout=timeout, preload=PRELOAD)


def visible_tests(task: dict, name: str, code: str | None, *, cap: int = 3, timeout: float = 10.0, run=None) -> dict:
    """The visible tests' verdict on ``code`` (note 33's Level 1, RLEF's public tests). ``passed`` only when the
    program ran to its end and no base input failed. ``failed`` counts the failures and ``failures`` holds the first
    ``cap``, each with its call's arguments as written, the expected value and what came back. ``error`` says why the
    code did not load, by its own failing line, or is the stderr's tail when the program never reported (a timeout,
    a crash in the harness). The verdict picks when an episode stops and what the model is told; it never scores."""
    if cap < 1:
        raise ValueError("cap is at least 1, or a failing run would read as a pass")
    if code is None:
        return {"passed": False, "status": "no-code", "tested": 0, "failed": 0, "failures": [], "error": ""}
    result = (run or _sandbox)(feedback_program(task, name, code, cap=cap), timeout=timeout)
    text = result.get("stdout_tail") or ""
    got = json.loads(text.rsplit(FEEDBACK, 1)[1].split("\n", 1)[0]) if FEEDBACK in text else None
    if got is None:
        return {"passed": False, "status": result["status"], "tested": 0, "failed": 0, "failures": [],
                "error": (result.get("stderr_tail") or "")[-600:]}
    return {"passed": result["status"] == "passed" and not got["error"] and got["failed"] == 0
            and got["tested"] == len(task["base_input"]), "status": result["status"], "tested": got["tested"],
            "failed": got["failed"], "failures": got["failures"], "error": got["error"]}


def score(task: dict, name: str, code: str | None, *, timeout: float = TIMEOUT, run=None,
          inputs: list | None = None) -> dict:
    if inputs is not None and not inputs:
        raise ValueError(f"{task['task_id']}: no inputs to score on, which every candidate would pass")
    if code is None:
        return {"task_id": task["task_id"], "status": "no-code", "correct": 0}
    result = (run or _sandbox)(check_program(task, name, code, inputs), timeout=timeout)
    return {"task_id": task["task_id"], "status": result["status"], "correct": int(result["status"] == "passed"),
            "seconds": result.get("seconds"), "stderr_tail": (result.get("stderr_tail") or "")[-300:]}


def stub(task: dict, name: str, body: str) -> str:
    """A wrong solution: the entry point's signature with ``body`` (the first argument's name filled in)."""
    import ast

    tree = ast.parse(reference(task, name))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == task["entry_point"])
    first = fn.args.args[0].arg if fn.args.args else "None"
    head = f"def {task['entry_point']}({ast.unparse(fn.args)}):\n"
    return head + body.format(first=first)


def interval(xs: list[int]) -> tuple[float, float]:
    a = np.array(xs, dtype=float)
    idx = np.random.default_rng(SEED).integers(0, len(a), size=(BOOT, len(a)))
    lo, hi = np.percentile(a[idx].mean(axis=1), [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def harness(names, *, timeout: float = TIMEOUT, run=None, tasks=None) -> dict:
    """The control: canonical solutions pass, stubs fail, through the assembly and sandbox the replies take."""
    out = {}
    for name in names:
        rows = tasks[name] if tasks else load(name)
        canonical, stubs = [], []
        for t in rows:
            canonical.append(score(t, name, t["canonical_solution"], timeout=timeout, run=run))
            stubs += [score(t, name, stub(t, name, body), timeout=timeout, run=run) for body in STUBS]
        c = float(np.mean([s["correct"] for s in canonical]))
        s = float(np.mean([x["correct"] for x in stubs]))
        out[name] = {"tasks": len(rows), "canonical_pass_rate": round(c, 4), "stub_pass_rate": round(s, 4),
                     "canonical_failed": [x["task_id"] for x in canonical if not x["correct"]],
                     "stub_passed": sorted({x["task_id"] for x in stubs if x["correct"]}),
                     "ok": c >= CANONICAL_MIN and s <= STUB_MAX}
        say(f"{name}: canonical {c:.4f}, stubs {s:.4f}, ok {out[name]['ok']}")
    return out


def score_replies(name: str, replies: dict[str, str], *, timeout: float = TIMEOUT, run=None, tasks=None) -> dict:
    """pass@1 of one arm's greedy replies on one set, every task counted (a task with no reply is wrong)."""
    rows = tasks or load(name)
    got = [score(t, name, P.extract_code(replies[t["task_id"]], t["entry_point"]) if t["task_id"] in replies else None,
                 timeout=timeout, run=run) for t in rows]
    xs = [g["correct"] for g in got]
    lo, hi = interval(xs)
    return {"tasks": len(rows), "replied": sum(1 for t in rows if t["task_id"] in replies),
            "pass_at_1": round(float(np.mean(xs)), 4), "lo": lo, "hi": hi, "per_task": got}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("harness", "score"), default="harness")
    ap.add_argument("--sets", default="humanevalplus,mbppplus")
    ap.add_argument("--replies", default="", help="score: a JSONL of {task_id, reply}, every set's tasks in one file")
    ap.add_argument("--arm", default="", help="score: the arm's name, for the artefact")
    ap.add_argument("--timeout", type=float, default=TIMEOUT)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    names = [n for n in args.sets.split(",") if n]
    t0 = time.time()
    if args.mode == "harness":
        out = {"what": "the coding bars' harness control: canonical solutions pass, stubs fail", "sets": SETS,
               "timeout_s": args.timeout, "network": P.sandbox_network(), "control": harness(names, timeout=args.timeout)}
        path = args.json or f"{OUT}-harness.json"
    else:
        if not args.replies or not args.arm:
            raise SystemExit("--mode score needs --replies and --arm")
        replies = {}
        for line in Path(args.replies).read_text().split("\n"):   # newlines alone: a reply can hold U+0085 or U+2028
            if line.strip():
                r = json.loads(line)
                replies[r["task_id"]] = r["reply"]
        out = {"what": "pass@1 on the coding bars, EvalPlus's inputs judged against the canonical solutions",
               "arm": args.arm, "replies": args.replies, "sets": {n: score_replies(n, replies, timeout=args.timeout)
                                                                   for n in names}}
        path = args.json or f"{OUT}-{args.arm}.json"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / path).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    say(f"wrote {path} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
