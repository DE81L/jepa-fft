"""`scripts/exercism.py`'s grader runs the exercise's own tests and nothing else: a test file the agent wrote (a
`debug_test.py` at the top level, a `tests/` folder it made) grades nothing. Until 2026-12-07 the discovery ran every
`*_test.py` under the workspace: one submitted failure carried the agent's own test file (the rollout analyzer's
finding of 2026-12-06, note 55 section H). The tests run in the bubblewrap box, skipped where it cannot run."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import exercism as X  # noqa: E402
from test_bwrap_box import needs_box  # noqa: E402
from test_exercism import EXAMPLE, STUB, _practice  # noqa: E402

FAILING = ("import unittest\n\n\nclass Debug(unittest.TestCase):\n"
           "    def test_always_fails(self):\n        self.fail('the agent\\'s own test')\n")
PASSES = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_x(self):\n        pass\n"


@needs_box
def test_a_test_file_the_agent_wrote_grades_nothing(tmp_path):
    ex = X.exercises(_practice(tmp_path))[0]
    ws = X.workspace(ex, tmp_path / "ws")
    (ws / "two_fer.py").write_text(EXAMPLE)
    (ws / "debug_test.py").write_text(FAILING)                 # the agent's own failing test, at the top level
    (ws / "tests").mkdir()
    (ws / "tests" / "extra_test.py").write_text(FAILING)        # and one in a folder it made
    assert X.graded(ex, ws)
    assert (ws / "two_fer_test.py").exists()                    # the exercise's own test stays
    assert not (ws / "debug_test.py").exists() and not (ws / "tests" / "extra_test.py").exists()


@needs_box
def test_the_exercise_is_still_failed_when_it_should_be(tmp_path):
    ex = X.exercises(_practice(tmp_path))[0]
    stub = X.workspace(ex, tmp_path / "stub")
    (stub / "two_fer.py").write_text(STUB)
    assert not X.graded(ex, stub)                               # a wrong solution: the exercise's test fails it
    edited = X.workspace(ex, tmp_path / "edited")
    (edited / "two_fer.py").write_text(STUB)
    (edited / "two_fer_test.py").write_text(PASSES)             # an edited test is put back before it runs
    assert not X.graded(ex, edited)
