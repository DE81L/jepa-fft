"""The harness rerun's lever (`docs/plan/harness-answer.md`): a rewrite the harness refuses, because the file already
holds that content, is answered with what the exercise's own tests say on the files as they are, not with one line.
The lever itself needs no box, since the write is never run: `toolagent.Episode` is read with a stand-in `tests_say`.
`exercism.say_hook`, which answers with the grader's own tests on a copy, is read on a real exercise in the
bubblewrap box, and skipped where the box cannot run."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import exercism as X  # noqa: E402
import toolagent as T  # noqa: E402
from test_bwrap_box import needs_box  # noqa: E402
from test_exercism import EXAMPLE, STUB, _practice  # noqa: E402

FIRST = ROOT / "docs/log/exercism/minicpm5-2b-gguf-xprime-agent-green"    # the harness check's committed run

BODY = "def two_fer(name):\n    return f'One for {name}, one for me.'\n"
REWRITE = "```bash\ncat > two_fer.py << 'EOF'\n" + BODY + "EOF\n```"
SAID = "F\nFAIL: test_two_fer\nRan 1 test in 0.001s\n\nFAILED (failures=1)"
OLD_KEYS = {"green_stops", "green_checks", "green_errors", "identical_rewrites", "toolless_stubs"}
AGENT_TEST = ("import unittest\n\n\nclass Debug(unittest.TestCase):\n"
              "    def test_always_fails(self):\n        self.fail('the agent\\'s own test')\n")


def a_run(status: str = "failed", code=1, head: str = SAID) -> dict:
    """A test run as the box reports it."""
    return {"status": status, "returncode": code, "stdout_head": head, "stdout_size": len(head), "stdout_tail": head}


def refused(tmp_path: Path, run=None, **levers) -> tuple[T.Episode, dict, list]:
    """An episode whose one reply rewrites `two_fer.py` as it already is: the episode, that step, and the workspaces
    `tests_say` was asked on."""
    (tmp_path / "two_fer.py").write_text(BODY)
    asked = []

    def tests_say(ws: Path) -> dict:
        asked.append(ws)
        if isinstance(run, Exception):
            raise run
        return run or a_run()

    ep = T.Episode("say it", tmp_path, refuse_rewrite=True, tests_say=tests_say, **levers)
    ep.take(REWRITE)
    return ep, ep.record["steps"][0], asked


def test_a_refused_rewrite_is_answered_with_what_the_tests_say(tmp_path):
    ep, step, asked = refused(tmp_path, answer_rewrite=True)
    shown = ep.messages[-1]["content"]
    assert step["identical_rewrite"] == "two_fer.py" and step["status"] == "not run" and step["returncode"] is None
    assert step["identical_answer"] == {"status": "failed", "returncode": 1, "stdout_size": len(SAID)}
    assert shown.startswith(T.IDENTICAL_TESTED.split("{tests}")[0].format(file="two_fer.py"))
    assert f"<returncode>1</returncode>\n<output>\n{SAID}</output>" in shown
    assert asked == [tmp_path]                                  # asked once, on the workspace as it is
    assert (tmp_path / "two_fer.py").read_text() == BODY        # the write itself never ran
    counts = ep.lever_counts()
    assert counts["identical_rewrites"] == counts["identical_answered"] == 1 and counts["answer_errors"] == 0
    assert OLD_KEYS < set(counts)                               # the first check's five counts are kept


def test_the_first_check_s_lever_is_as_it_was_one_line_and_five_counts(tmp_path):
    ep, step, asked = refused(tmp_path)
    assert ep.messages[-1]["content"] == T.IDENTICAL.format(file="two_fer.py")
    assert asked == [] and "identical_answer" not in step
    assert set(ep.lever_counts()) == OLD_KEYS
    plain = T.Episode("say it", tmp_path, refuse_rewrite=True)
    plain.take(REWRITE)
    assert plain.messages[-1]["content"] == T.IDENTICAL.format(file="two_fer.py")
    assert set(plain.lever_counts()) == OLD_KEYS


def test_a_say_that_cannot_run_is_counted_and_answered_in_the_line(tmp_path):
    ep, step, _ = refused(tmp_path, run=RuntimeError("the copy could not be made"), answer_rewrite=True)
    assert step["identical_answer"] == {"status": "error"}
    assert ep.messages[-1]["content"] == T.IDENTICAL.format(file="two_fer.py")
    assert ep.lever_counts()["answer_errors"] == 1 and ep.lever_counts()["identical_answered"] == 0


def test_a_say_that_cannot_be_shown_is_counted_the_same_way(tmp_path):
    ep, step, _ = refused(tmp_path, run={"status": "failed"}, answer_rewrite=True)    # no output to show
    assert step["identical_answer"] == {"status": "error"} and ep.lever_counts()["answer_errors"] == 1


def test_a_test_run_that_timed_out_says_so(tmp_path):
    ep, step, _ = refused(tmp_path, run=a_run("timeout", None, ""), answer_rewrite=True)
    assert step["identical_answer"] == {"status": "timeout", "returncode": None, "stdout_size": 0}
    assert ep.messages[-1]["content"].endswith(T.TESTS_TIMED_OUT)


def test_a_long_output_is_cut_as_any_observation_is(tmp_path):
    ep, _, _ = refused(tmp_path, run=a_run(head="F" * (T.CUT + 5_000)), answer_rewrite=True)
    shown = ep.messages[-1]["content"]
    assert "<elided_chars>" in shown
    assert "5000 characters elided" in shown                       # the size past the cut, as for any command
    assert len(shown) < T.CUT + 2 * len(T.IDENTICAL_TESTED) + 600  # and the view is bounded by the cut


def test_the_lever_needs_the_refusal_and_the_tests(tmp_path):
    (tmp_path / "two_fer.py").write_text(BODY)
    say = lambda ws: a_run()
    for levers in ({"answer_rewrite": True}, {"answer_rewrite": True, "refuse_rewrite": True},
                   {"answer_rewrite": True, "tests_say": say}):
        try:
            T.Episode("say it", tmp_path, **levers)
        except ValueError as exc:
            assert "needs refuse_rewrite" in str(exc)
        else:
            raise AssertionError(f"built with {levers}")


def test_the_flag_needs_the_refusal_before_anything_is_asked():
    base = ["--mode", "run", "--work", "never-made", "--model", "never-served"]   # what the parser asks for first
    for argv, words in ((base + ["--protocol", "agent", "--answer-rewrites"], "it needs --refuse-rewrites"),
                        (base + ["--protocol", "aider", "--answer-rewrites", "--refuse-rewrites"],
                         "--protocol agent only")):
        try:
            X.main(argv)
        except SystemExit as exc:
            assert words in str(exc), str(exc)
        else:
            raise AssertionError(f"{argv} ran")
    assert not (ROOT / "never-made").exists()                   # refused before anything was made


@needs_box
def test_say_hook_is_the_grader_s_own_tests_on_a_copy(tmp_path):
    ex = X.exercises(_practice(tmp_path))[0]
    ws = X.workspace(ex, tmp_path / "ws")
    (ws / "two_fer.py").write_text(EXAMPLE)
    (ws / "debug_test.py").write_text(AGENT_TEST)             # the agent's own failing test file
    before = {p.name: p.read_bytes() for p in ws.iterdir() if p.is_file()}
    got = X.say_hook(ex, tmp_path / "seat")(ws)
    assert got["status"] == "passed" and got["returncode"] == 0
    assert {p.name: p.read_bytes() for p in ws.iterdir() if p.is_file()} == before    # the agent's files untouched
    assert (ws / "debug_test.py").exists()                    # removed on the copy only: the agent keeps its own
    stub = X.workspace(ex, tmp_path / "stub")
    (stub / "two_fer.py").write_text(STUB)
    said = X.say_hook(ex, tmp_path / "seat2")(stub)
    assert said["status"] == "failed" and said["returncode"] != 0 and "FAIL" in said["stdout_head"]
    assert said["stdout_size"] == len(said["stdout_head"]) == len(said["stdout_tail"])
    edited = X.workspace(ex, tmp_path / "edited")             # a test file the agent rewrote to pass
    (edited / "two_fer.py").write_text(STUB)
    (edited / "two_fer_test.py").write_text("import unittest\n\n\nclass T(unittest.TestCase):\n"
                                            "    def test_x(self):\n        pass\n")
    assert X.say_hook(ex, tmp_path / "seat3")(edited)["status"] == "failed"    # the grader's test is put back


def the_run_read(tmp_path: Path, answered: bool) -> dict:
    """`exercism.py --mode read` on the harness check's committed rows, as the rerun's would be: with ``answered``, the
    run's head carrying the rerun's flag and every row the rerun's two counts."""
    work = tmp_path / f"run-{answered}"
    work.mkdir()
    head = json.loads((FIRST / "run.json").read_text())
    rows = [json.loads(line) for line in (FIRST / "episodes.jsonl").read_text().split("\n") if line.strip()]
    more = {"answer_rewrites": True} if answered else {}
    counts = lambda r: {"identical_answered": r.get("identical_rewrites", 0), "answer_errors": 0} if answered else {}  # noqa: E731
    (work / "run.json").write_text(json.dumps({**head, **more}))
    (work / "episodes.jsonl").write_text("".join(json.dumps({**r, **counts(r)}) + "\n" for r in rows))
    out = tmp_path / f"read-{answered}.json"
    assert X.read(SimpleNamespace(work=str(work), json=str(out))) == 0
    return json.loads(out.read_text())


@pytest.mark.skipif(not (FIRST / "episodes.jsonl").exists(), reason="the harness check's run is not in this tree")
def test_the_run_s_own_read_keeps_the_first_check_s_five_counts_and_adds_the_rerun_s_two(tmp_path):
    old = the_run_read(tmp_path, answered=False)["the_levers"]
    new = the_run_read(tmp_path, answered=True)["the_levers"]
    assert set(old) == OLD_KEYS
    assert set(new) == OLD_KEYS | {"identical_answered", "answer_errors"}
    assert {k: new[k] for k in OLD_KEYS} == old                       # the first check's counts are read as they were
    assert new["identical_answered"] == old["identical_rewrites"] > 0 and new["answer_errors"] == 0
