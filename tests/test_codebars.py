"""codebars: a candidate passes only if it returns the canonical solution's output on every input. The comparison
is exact, with floats held to EvalPlus's tolerance. The stubs fail, and a release file off its pin is refused. The
real sandbox runs here: these are small programs with no network and no model."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import codebars as C  # noqa: E402

HE = {"task_id": "HumanEval/x", "entry_point": "halve",
      "prompt": "def halve(xs: list, k: float = 2.0) -> list:\n    \"\"\"Each number divided by k.\"\"\"\n",
      "canonical_solution": "    return [x / k for x in xs]\n",
      "base_input": [[[2, 4]], [[1, 3], 3.0]], "plus_input": [[[0.1, 0.2, 0.3]], [[]]], "atol": 0}
MBPP = {"task_id": "Mbpp/9001", "entry_point": "evens",          # a number in no deserialisation rule
        "prompt": "Write a function that returns the even numbers of a list.",
        "canonical_solution": "def evens(xs):\n    return [x for x in xs if x % 2 == 0]\n",
        "base_input": [[[1, 2, 3, 4]]], "plus_input": [[[]], [[7, 8, 10]]], "atol": 0}


def test_a_right_answer_passes_and_a_wrong_one_fails_on_any_input():
    full = "def halve(xs, k=2.0):\n    return [x / k for x in xs]\n"
    assert C.score(HE, "humanevalplus", full)["correct"] == 1                        # a whole function
    assert C.score(HE, "humanevalplus", "    return [x / k for x in xs]\n")["correct"] == 1   # a completion
    almost = "def halve(xs, k=2.0):\n    return [x / k for x in xs] if xs else [0]\n"
    assert C.score(HE, "humanevalplus", almost)["correct"] == 0                      # wrong only on the plus input []
    rounded = "def halve(xs, k=2.0):\n    return [round(x / k, 9) for x in xs]\n"
    assert C.score(HE, "humanevalplus", rounded)["correct"] == 1                     # within rtol 1e-7
    assert C.score(HE, "humanevalplus", None)["status"] == "no-code"
    assert C.score(MBPP, "mbppplus", MBPP["canonical_solution"])["correct"] == 1
    assert C.score(MBPP, "mbppplus", "def evens(xs):\n    return [x for x in xs if x % 2]\n")["correct"] == 0
    mutates = "def evens(xs):\n    xs.append(2)\n    return [x for x in xs if x % 2 == 0][:-1]\n"
    assert C.score(MBPP, "mbppplus", mutates)["correct"] == 1                        # each call gets its own copy


def test_the_harness_control_passes_canonicals_and_fails_stubs():
    out = C.harness(["humanevalplus", "mbppplus"], tasks={"humanevalplus": [HE], "mbppplus": [MBPP]})
    for name in ("humanevalplus", "mbppplus"):
        assert out[name]["canonical_pass_rate"] == 1.0 and out[name]["stub_pass_rate"] == 0.0 and out[name]["ok"]
    assert C.stub(MBPP, "mbppplus", C.STUBS[1]) == "def evens(xs):\n    return xs\n"


def test_a_release_file_off_its_pin_is_refused(tmp_path):
    good = gzip.compress(b"".join(json.dumps({"task_id": f"t{i}"}).encode() + b"\n"
                                  for i in range(C.SETS["mbppplus"]["n"])))
    with pytest.raises(SystemExit, match="not the pin"):
        C.load("mbppplus", cache=tmp_path, fetch=lambda url: good)               # not the release's bytes
    assert not (tmp_path / C.SETS["mbppplus"]["file"]).exists()


def test_a_local_set_is_read_at_its_pin_and_refused_when_edited(tmp_path, monkeypatch):
    rows = [{**HE, "task_id": f"Fresh/{i}"} for i in range(3)]
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (tmp_path / "tasks.jsonl").write_bytes(data)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setitem(C.SETS, "fresh-test", {"local": "tasks.jsonl", "n": 3, "sha256": C.sha256_bytes(data)})
    assert [t["task_id"] for t in C.load("fresh-test")] == ["Fresh/0", "Fresh/1", "Fresh/2"]
    (tmp_path / "tasks.jsonl").write_bytes(data.replace(b"Fresh/2", b"Fresh/9"))          # one edit voids the pin
    with pytest.raises(SystemExit, match="claim registered on it is void"):
        C.load("fresh-test")
    monkeypatch.setitem(C.SETS, "fresh-test", {"local": "tasks.jsonl", "n": 4, "sha256": C.sha256_bytes(
        (tmp_path / "tasks.jsonl").read_bytes())})
    with pytest.raises(SystemExit, match="not the pinned 4"):
        C.load("fresh-test")


def test_freshfn_is_read_as_humanevalplus_is():
    assert C.SETS["freshfn"]["local"] == "data/fresh-fn/tasks.jsonl" and C.SETS["freshfn"]["n"] == 200
    assert "freshfn" in C.HE_STYLE and "mbppplus" not in C.HE_STYLE
    assert C.reference(HE, "freshfn") == C.reference(HE, "humanevalplus") == HE["prompt"] + HE["canonical_solution"]
    completion = "    return [x / k for x in xs]\n"
    assert C.candidate(HE, "freshfn", completion) == C.candidate(HE, "humanevalplus", completion)
    assert C.score(HE, "freshfn", completion)["correct"] == 1                       # a completion of the prompt
    assert C.score(HE, "freshfn", "def halve(xs, k=2.0):\n    return xs\n")["correct"] == 0
    assert C.harness(["freshfn"], tasks={"freshfn": [HE]})["freshfn"]["ok"]          # canonical passes, stubs fail


def test_a_reply_with_a_future_import_is_scored_and_checked_on_its_answer():
    """The FreshFn audit's defect, through the scorer and the visible check: a reply opening with a docstring and
    `from __future__ import annotations` was a SyntaxError behind the prompt, so it scored 0 and failed its check."""
    reply = ('"""Halve every number."""\nfrom __future__ import annotations\n\n'
             "def halve(xs: list[float], k: float = 2.0) -> list[float]:\n    return [x / k for x in xs]\n")
    for name in ("freshfn", "humanevalplus"):
        assert C.score(HE, name, reply)["correct"] == 1
        assert C.score(HE, name, reply, inputs=C.disjoint_inputs(HE))["correct"] == 1
        assert C.visible_tests(HE, name, reply)["passed"] is True
    wrong = reply.replace("x / k", "x * k")
    assert C.score(HE, "freshfn", wrong)["correct"] == 0 and C.visible_tests(HE, "freshfn", wrong)["passed"] is False


def test_evalplus_special_oracles_and_input_types_are_kept():
    """A regex task is read only on whether a match came back (MBPP+'s check_str); a set task compares as sets; an
    input EvalPlus turns into a tuple arrives as one (Mbpp/106 adds a list to a tuple)."""
    regex = {"task_id": "Mbpp/737", "entry_point": "check_str", "prompt": "",
             "canonical_solution": "import re\ndef check_str(s):\n    return re.search('^[aeiou]', s)\n",
             "base_input": [["apple"], ["pear"]], "plus_input": [], "atol": 0}
    assert C.score(regex, "mbppplus", "def check_str(s):\n    return s[:1] in 'aeiou' and s != ''\n")["correct"] == 1
    assert C.score(regex, "mbppplus", "def check_str(s):\n    return True\n")["correct"] == 0
    sets = {"task_id": "Mbpp/2", "entry_point": "similar_elements", "prompt": "",
            "canonical_solution": "def similar_elements(a, b):\n    return tuple(set(a) & set(b))\n",
            "base_input": [[[3, 4, 5, 6], [5, 7, 4, 10]]], "plus_input": [], "atol": 0}
    assert C.score(sets, "mbppplus", "def similar_elements(a, b):\n    return [x for x in b if x in a]\n")["correct"] == 1
    tup = {"task_id": "Mbpp/106", "entry_point": "add_lists", "prompt": "",
           "canonical_solution": "def add_lists(test_list, test_tup):\n    return test_tup + tuple(test_list)\n",
           "base_input": [[[5, 6, 7], [9, 10]]], "plus_input": [], "atol": 0}
    assert C.score(tup, "mbppplus", tup["canonical_solution"])["correct"] == 1


def test_a_task_with_no_plus_inputs_is_read_on_its_base_inputs():
    none = {**MBPP, "plus_input": {}}                                          # Mbpp/793 in MbppPlus v0.2.0
    assert C.inputs_of(none) == MBPP["base_input"]
    assert C.score(none, "mbppplus", MBPP["canonical_solution"])["correct"] == 1


def test_the_visible_tests_report_each_failure_with_its_values():
    """Codeagent's feedback: the base inputs under the scorer's own verdict, each failure with what it got."""
    ok = C.visible_tests(HE, "humanevalplus", "def halve(xs, k=2.0):\n    return [x / k for x in xs]\n")
    assert ok["passed"] and ok["tested"] == 2 and ok["failed"] == 0 and ok["failures"] == []
    wrong = C.visible_tests(HE, "humanevalplus", "def halve(xs, k=2.0):\n    return xs\n")
    assert not wrong["passed"] and wrong["tested"] == 2 and wrong["failed"] == 2
    assert wrong["failures"][0] == {"args": "[2, 4]", "expected": "[1.0, 2.0]", "got": "[2, 4]"}
    assert wrong["failures"][1]["args"] == "[1, 3], 3.0"
    capped = C.visible_tests(HE, "humanevalplus", "def halve(xs, k=2.0):\n    return xs\n", cap=1)
    assert not capped["passed"] and capped["failed"] == 2 and len(capped["failures"]) == 1
    raises = C.visible_tests(HE, "humanevalplus", "def halve(xs, k=2.0):\n    return [x / 0 for x in xs]\n")
    assert raises["failures"][0]["got"].startswith("raised ZeroDivisionError")
    broken = C.visible_tests(HE, "humanevalplus", "def halve(xs, k=2.0):\n    return [x / k for x in xs\n")
    assert not broken["passed"] and broken["tested"] == 0 and "SyntaxError" in broken["error"]
    assert C.visible_tests(HE, "humanevalplus", None)["status"] == "no-code"
    with pytest.raises(ValueError):
        C.visible_tests(HE, "humanevalplus", "x = 1\n", cap=0)


def test_code_that_does_not_load_is_reported_by_its_own_line_and_a_print_cannot_hide_the_report():
    """The audit of 2026-10-27: a load failure used to show the harness's exec line under a row of carets."""
    own = C.visible_tests(MBPP, "mbppplus", "def evens(xs):\n    return xs\n\nassert evens([1, 2]) == [2]\n")
    assert not own["passed"] and own["tested"] == 0
    assert "line 4" in own["error"] and "assert evens([1, 2]) == [2]" in own["error"] and "AssertionError" in own["error"]
    assert "^^^^" not in own["error"]
    gone = C.visible_tests(MBPP, "mbppplus", "def odds(xs):\n    return xs\n")
    assert "no function named 'evens'" in gone["error"]
    quiet = "print('x', end='')\ndef evens(xs):\n    return [x for x in xs if x % 2 == 0]\n"
    assert C.visible_tests(MBPP, "mbppplus", quiet)["passed"]
    deep = C.visible_tests(HE, "humanevalplus", "def halve(xs, k=2.0):\n    return [x / 0 for x in xs]\n")
    assert "(line 2, in halve: return [x / 0 for x in xs])" in deep["failures"][0]["got"]


def test_numpy_imports_as_under_evalplus_and_a_comparison_error_is_not_the_candidates():
    numpy = "import numpy as np\ndef evens(xs):\n    return [int(x) for x in np.array(xs, dtype=int) if x % 2 == 0]\n"
    assert C.score(MBPP, "mbppplus", numpy)["correct"] == 1 and C.visible_tests(MBPP, "mbppplus", numpy)["passed"]
    bare = lambda program, timeout: C.P.run_sandboxed(program, timeout=timeout)       # the mutant: no preload
    assert C.score(MBPP, "mbppplus", numpy, run=bare)["correct"] == 0
    sets = {"task_id": "Mbpp/2", "entry_point": "similar_elements", "prompt": "",
            "canonical_solution": "def similar_elements(a, b):\n    return tuple(set(a) & set(b))\n",
            "base_input": [[[3, 4, 5, 6], [5, 7, 4, 10]]], "plus_input": [], "atol": 0}
    none = C.visible_tests(sets, "mbppplus", "def similar_elements(a, b):\n    return None\n")
    assert none["failures"][0]["got"] == "None"                              # set(None) is the check's, not a raise


def test_the_disjoint_score_leaves_out_every_input_the_feedback_showed():
    """A plus input that repeats a base input is not disjoint, so it is dropped; an empty set is refused, since every
    candidate would pass it."""
    task = {**MBPP, "plus_input": [[[1, 2, 3, 4]], [[7, 8, 10]], [[]]]}               # the first repeats the base
    assert C.disjoint_inputs(task) == [[[7, 8, 10]], [[]]]
    memorised = "def evens(xs):\n    return [] if xs == [1, 2, 3, 4] else [x for x in xs if x % 2 == 0]\n"
    assert C.score(task, "mbppplus", memorised)["correct"] == 0                        # standard: base and plus
    assert C.score(task, "mbppplus", memorised, inputs=C.disjoint_inputs(task))["correct"] == 1
    assert C.disjoint_inputs({**MBPP, "plus_input": {}}) == []                          # Mbpp/793
    with pytest.raises(ValueError, match="no inputs"):
        C.score(MBPP, "mbppplus", MBPP["canonical_solution"], inputs=[])


def test_replies_are_scored_with_every_task_counted():
    replies = {"Mbpp/9001": "```python\ndef evens(xs):\n    return [x for x in xs if x % 2 == 0]\n```"}
    got = C.score_replies("mbppplus", replies, tasks=[MBPP, {**MBPP, "task_id": "Mbpp/9002"}])
    assert got["tasks"] == 2 and got["replied"] == 1 and got["pass_at_1"] == 0.5
