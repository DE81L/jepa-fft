"""exercism: aider v0.56.0's protocol as the harness runs it. Edits are parsed as aider parses them (a prose line
before the fence names a file that is not in the chat, so the edit is dropped). A syntax error is not sent back,
since the benchmark answers aider's "fix lint errors?" with no, so the failed test run is the next try. A reply cut
at the output limit is not applied. A long history is summarized before the next request. The control passes the
example and fails the stub. The tests run in the bubblewrap box, skipped where it cannot run, and under the standard
sandbox's guard, which runs everywhere."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import exercism as X  # noqa: E402
from test_bwrap_box import needs_box  # noqa: E402

STUB = "def two_fer(name):\n    pass\n"
EXAMPLE = 'def two_fer(name="you"):\n    return f"One for {name}, one for me."\n'
TESTS = '''import unittest
from two_fer import two_fer


class TwoFerTest(unittest.TestCase):
    def test_no_name(self):
        self.assertEqual(two_fer(), "One for you, one for me.")

    def test_a_name(self):
        self.assertEqual(two_fer("Alice"), "One for Alice, one for me.")
'''


def _practice(tmp_path) -> Path:
    d = tmp_path / "practice" / "two-fer"
    (d / ".meta").mkdir(parents=True)
    (d / ".docs").mkdir()
    (d / "two_fer.py").write_text(STUB)
    (d / "two_fer_test.py").write_text(TESTS)
    (d / ".meta" / "example.py").write_text(EXAMPLE)
    (d / ".meta" / "config.json").write_text(json.dumps({"files": {"solution": ["two_fer.py"],
                                                                   "test": ["two_fer_test.py"],
                                                                   "example": [".meta/example.py"]}}))
    (d / ".docs" / "instructions.md").write_text("Say one for you, one for me.\n")
    return tmp_path / "practice"


def listing(code: str) -> str:
    return f"Ok, I will:\n\n1. Write it.\n\ntwo_fer.py\n```\n{code}```\n"


class Agent:
    """A scripted coder: ``plan`` maps what the last request is (the first request, a test failure, a summary) to a
    reply; ``cut`` names the kinds whose replies run out of tokens."""

    def __init__(self, plan: dict, cut: tuple = ()) -> None:
        self.plan, self.cut, self.seen, self.cuts = plan, cut, [], []

    def reply(self, items, *, seed):
        out, self.cuts = [], []
        for it in items:
            msgs = it["messages"]
            self.seen.append(msgs)
            last = msgs[-1]["content"]
            kind = ("summary" if msgs[0]["content"] == X.SUMMARIZE else
                    "tests" if "See the testing errors above." in last else "first")
            out.append(self.plan[kind])
            self.cuts.append(kind in self.cut)
        return out


def test_edits_are_read_as_aider_reads_them():
    files = ["two_fer.py"]
    assert X.get_edits(listing(EXAMPLE), files) == [("two_fer.py", EXAMPLE)]
    assert X.get_edits(f"```python\n{EXAMPLE}```\n", files) == [("two_fer.py", EXAMPLE)]          # the only file
    assert X.get_edits(f"**path/to/two_fer.py**\n```\n{EXAMPLE}```\n", files) == [("two_fer.py", EXAMPLE)]
    prose = X.get_edits(f"Here is the updated code:\n```python\n{EXAMPLE}```\n", files)
    assert prose == [("Here is the updated code", EXAMPLE)]                  # not a chat file, so it is dropped
    with pytest.raises(ValueError, match="No filename"):
        X.get_edits(f"```\n{EXAMPLE}```\n", ["a.py", "b.py"])


def test_the_test_output_is_cleaned_as_aider_cleans_it():
    raw = "F\n======================================================================\nFAIL: x (/work/two_fer_test.py)\n" \
          "----------------------------------------------------------------------\nRan 2 tests in 0.004s\n"
    assert X.cleanup(raw, "two-fer") == "F\n====\nFAIL: x (two-fer/two_fer_test.py)\n----\n\n"


def test_the_request_carries_aiders_prompts_in_aiders_order(tmp_path):
    ex = X.exercises(_practice(tmp_path))[0]
    assert ex["solution"] == ["two_fer.py"] and ex["instructions"].startswith("Say one for you")
    e = X.Episode(ex, X.workspace(ex, tmp_path / "ws"), lambda m: 1)
    msgs = e.messages()
    assert msgs[0]["role"] == "system" and "*file listing*" in msgs[0]["content"]
    assert msgs[1]["content"] == "Change the greeting to be more casual" and msgs[3]["content"] == X.SWITCHED
    assert msgs[4]["content"] == "Ok."
    assert msgs[5]["content"].startswith(X.FILES_PREFIX) and f"\ntwo_fer.py\n```\n{STUB}```\n" in msgs[5]["content"]
    assert msgs[-1]["content"].startswith("Say one for you") and "supplied files: two_fer.py" in msgs[-1]["content"]
    assert msgs[0]["content"].endswith(X.fmt(X.SYSTEM_REMINDER)) and "*file listing*" not in msgs[-1]["content"]
    assert not (X.workspace(ex, tmp_path / "ws2") / ".meta").exists()          # the example never enters the box


@needs_box
def test_tries_reflections_and_summaries_run_as_aider_runs_them(tmp_path, monkeypatch):
    ex = X.exercises(_practice(tmp_path))[0]

    def run(plan, budget=X.HISTORY_TOKENS, cut=()):
        monkeypatch.setattr(X, "HISTORY_TOKENS", budget)
        agent = Agent(plan, cut)
        path = tmp_path / f"episodes-{len(list(tmp_path.glob('episodes-*')))}.jsonl"
        X.episodes_of([ex], agent, path, tmp_path / path.stem, batch_size=1)
        return json.loads(path.read_text()), agent

    right, _ = run({"first": listing(EXAMPLE)})
    assert right["outcomes"] == [True] and right["reflections"] == [0]
    second, agent = run({"first": listing(STUB), "tests": listing(EXAMPLE)})
    assert second["outcomes"] == [False, True] and "FAIL" in second["tests"][0]
    assert any(m["content"] == X.UPDATED for m in agent.seen[-1])            # try 1 moved into the history
    broken, _ = run({"first": listing("def two_fer(name):\n    return (\n"), "tests": listing(EXAMPLE)})
    assert broken["outcomes"] == [False, True] and broken["reflections"] == [0, 0]   # no lint reflection
    assert "SyntaxError" in broken["tests"][0]
    never, _ = run({"first": "I cannot do that.", "tests": "I still cannot."})
    assert never["outcomes"] == [False, False] and never["no_edit"] == 2
    cut, agent = run({"first": listing(EXAMPLE), "tests": listing(EXAMPLE)}, cut=("first",))
    assert cut["outcomes"] == [False, True] and cut["exhausted"] == 1                # a cut reply is not applied
    assert [m["role"] for m in agent.seen[-1][-2:]] == ["user", "user"]               # only its request was kept
    summed, agent = run({"first": listing(STUB), "tests": listing(EXAMPLE), "summary": "I asked you to write it."},
                        budget=5)
    assert summed["summaries"] == 1 and summed["outcomes"] == [False, True]
    assert agent.seen[-1][5]["content"] == X.SUMMARY_PREFIX + "I asked you to write it."   # the history is the summary


@needs_box
def test_the_agent_protocol_grades_a_submitted_state_with_the_tests_put_back(tmp_path):
    ex = X.exercises(_practice(tmp_path))[0]
    write = f"cat > two_fer.py <<'EOF'\n{EXAMPLE}EOF"
    cheat = ("cat > two_fer_test.py <<'EOF'\nimport unittest\n\n\nclass T(unittest.TestCase):\n"
             "    def test_x(self):\n        pass\nEOF")
    submit = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached"

    class Plan:
        def __init__(self, commands):
            self.commands = list(commands)

        def reply(self, items, *, seed):
            return [f"THOUGHT: go.\n\n```bash\n{self.commands.pop(0)}\n```" for _ in items]

    def run(commands, name):
        path = tmp_path / f"{name}.jsonl"
        X.agent_episodes([ex], Plan(commands), path, tmp_path / name, batch_size=1)
        return json.loads(path.read_text())
    good = run([write, "python -m unittest discover -p '*_test.py'", submit], "good")
    assert good["status"] == "submitted" and good["passed"] and "One for" in good["patch"]
    assert good["batch_size"] == 1 and good["batch_seconds"] > 0                 # each episode's wall time
    assert not run([cheat, submit], "cheat")["passed"]                         # the test file is put back
    assert not run([write] + ["ls"] * (X.T.STEPS - 1), "never")["passed"]      # never submitted: not graded

    class Loops(Plan):                                                         # every reply writes a block twice
        def reply(self, items, *, seed):
            return [r + "\n\n" + r for r in super().reply(items, seed=seed)]
    path = tmp_path / "loops.jsonl"
    X.agent_episodes([ex], Loops([write, submit]), path, tmp_path / "loops", batch_size=1, constrain=True)
    got = json.loads(path.read_text())
    assert got["status"] == "submitted" and got["passed"] and got["format_errors"] == 0
    assert all(s["dropped_chars"] > 0 for s in got["steps"])
    X.agent_episodes([ex], Loops([write, "ls", "ls"]), tmp_path / "loops-off.jsonl", tmp_path / "off", batch_size=1)
    assert json.loads((tmp_path / "loops-off.jsonl").read_text())["status"] == "format_errors"   # off: as before
    assert "served" not in good                                                # a model not served records nothing

    class Served(Plan):                                                        # agent_gguf's counters, totals so far
        served = {"replies": 7, "predicted_n": 100.0}

        def reply(self, items, *, seed):
            self.served = {"replies": self.served["replies"] + 1, "predicted_n": self.served["predicted_n"] + 40}
            return super().reply(items, seed=seed)
    X.agent_episodes([ex], Served([write, submit]), tmp_path / "served.jsonl", tmp_path / "served", batch_size=1)
    assert json.loads((tmp_path / "served.jsonl").read_text())["served"] == {"replies": 2, "predicted_n": 80.0}


@pytest.mark.parametrize("flag", ["--constrain-action", "--compact-writes", "--nudge-repeats", "--stub-runaways"])
def test_the_agents_levers_are_the_agent_protocols_alone(flag):
    with pytest.raises(SystemExit, match="--protocol agent only"):
        X.main(["--mode", "run", flag, "--model", "scripted:x", "--work", "w"])


def test_the_arm_stops_a_models_replies_at_the_block_and_leaves_the_cell_and_a_script_alone():
    chat, script = X.A.Chat(object(), batch=1), X.A.Scripted("echo")
    assert isinstance(X.with_stop(chat, True), X.T.ActionStop) and X.with_stop(chat, True).agent is chat
    assert X.with_stop(chat, False) is chat and X.with_stop(script, True) is script


@needs_box
def test_the_control_passes_the_example_and_fails_the_stub(tmp_path):
    out = X.check(_practice(tmp_path))
    assert out["exercises"] == 1 and out["example_failed"] == [] and out["stub_passed"] == [] and out["ok"]
    (tmp_path / "practice" / "two-fer" / ".meta" / "example.py").write_text(STUB)   # the mutant: a wrong example
    assert X.check(tmp_path / "practice")["example_failed"] == ["two-fer"]


@needs_box
def test_xprimes_control_also_fails_every_buggy_variant_and_misses_none(tmp_path, monkeypatch):
    batch = _practice(tmp_path)
    monkeypatch.setattr(X, "set_pin", lambda which: "pin")
    assert not X.check([batch], "xprime")["ok"]                                  # no buggy variant: refused
    buggy = batch / "two-fer" / ".meta" / "buggy.py"
    buggy.write_text('def two_fer(name="you"):\n    return f"One for {name}, one for you."\n')
    out = X.check([batch], "xprime")
    assert out["ok"] and out["buggy_passed"] == [] and out["difficulty"] == [0]
    buggy.write_text(EXAMPLE)                                                    # the mutant: tests too weak to fail it
    assert X.check([batch], "xprime")["buggy_passed"] == ["two-fer"] and not X.check([batch], "xprime")["ok"]


def test_the_guard_box_runs_the_control_and_refuses_what_the_box_refuses(tmp_path, monkeypatch):
    """--box guard needs no bubblewrap. Its control passes the example, fails the stub and catches a wrong example; a
    failing run's output names the exercise, not its path. A solution that exits with status 0 at the C level does
    not pass (the line printed after a successful run is missing), nor one that opens a socket, nor one that hangs.
    The agent protocol, which needs a shell, is refused the guard."""
    practice = _practice(tmp_path)
    out = X.check(practice, box="guard")
    assert out["ok"] and out["example_failed"] == [] and out["stub_passed"] == [] and out["sandbox"] == "guard"
    ex = X.exercises(practice)[0]
    ws = X.workspace(ex, tmp_path / "w")
    passed, output = X.run_tests(ws, ex["name"], "guard")
    assert not passed and 'File "two-fer/two_fer_test.py"' in output and str(ws) not in output
    ws = X.workspace(ex, tmp_path / "early")
    (ws / "two_fer.py").write_text("import ctypes\nctypes.CDLL(None)._exit(0)\n")
    got = X.run_guarded(ws)
    assert got["returncode"] == 0 and got["status"] == "failed"                 # status 0, but no line after the run
    ws = X.workspace(ex, tmp_path / "empty")
    (ws / "two_fer.py").write_text("import unittest\nunittest.TestLoader.loadTestsFromModule = "
                                   "lambda *a, **k: unittest.TestSuite()\n" + EXAMPLE)
    got = X.run_guarded(ws)
    assert got["status"] == "failed" and "Ran 0 tests" in got["stdout_head"]    # no test ran, so nothing passed
    ws = X.workspace(ex, tmp_path / "seed")
    (ws / "two_fer.py").write_text('import os\nprint("seed", hash("abc"), os.environ["OPENBLAS_NUM_THREADS"])\n' + EXAMPLE)
    runs = [X.run_guarded(ws) for _ in range(2)]
    assert runs[0]["status"] == "passed"
    seeds = [next(line for line in r["stdout_head"].split("\n") if line.startswith("seed ")) for r in runs]
    assert seeds[0] == seeds[1] and seeds[0].endswith(" 1")                     # one hash order, one BLAS thread
    ws = X.workspace(ex, tmp_path / "net")
    (ws / "two_fer.py").write_text("import socket\nsocket.create_connection(('127.0.0.1', 9))\n" + EXAMPLE)
    passed, output = X.run_tests(ws, ex["name"], "guard")
    assert not passed and "refused by the benchmark sandbox" in output
    pytest.importorskip("numpy")                                                  # the guard refuses what its import does,
    (ws / "two_fer.py").write_text("import numpy\n" + EXAMPLE)                    # so it is preloaded, as codebars does
    assert X.run_tests(ws, ex["name"], "guard")[0]
    (ws / "two_fer.py").write_text("while True:\n    pass\n")
    monkeypatch.setattr(X, "TEST_TIMEOUT", 2.0)
    assert X.run_tests(ws, ex["name"], "guard") == (False, "Tests timed out!")
    (practice / "two-fer" / ".meta" / "example.py").write_text(STUB)             # the mutant: a wrong example
    assert X.check(practice, box="guard")["example_failed"] == ["two-fer"]
    with pytest.raises(SystemExit, match="only in the bubblewrap box"):
        X.main(["--mode", "run", "--protocol", "agent", "--box", "guard", "--model", "scripted:x", "--work", "w"])


def test_a_run_keeps_to_one_box(tmp_path, monkeypatch):
    """Every test run of an episode goes to the run's box, a control from another box is refused, and so is a resume
    in another box. Both refusals come before any model loads."""
    practice = _practice(tmp_path)
    ex = X.exercises(practice)[0]
    seen = []

    def told(ws, name, box="bwrap"):
        seen.append(box)
        return False, "FAILED (failures=1)"
    monkeypatch.setattr(X, "run_tests", told)
    X.episodes_of([ex], Agent({"first": listing(STUB), "tests": listing(STUB)}), tmp_path / "e.jsonl", tmp_path / "e",
                  batch_size=1, box="guard")
    assert seen == ["guard", "guard"]
    root = tmp_path / "root"
    monkeypatch.setattr(X, "ROOT", root)
    monkeypatch.setattr(X, "roots", lambda which: practice)
    monkeypatch.setattr(X, "set_pin", lambda which: "pin")
    monkeypatch.setattr(X, "fingerprint", lambda: "code")
    control = root / X.check_path("x", "guard")
    control.parent.mkdir(parents=True)
    argv = ["--mode", "run", "--box", "guard", "--model", "scripted:x", "--work", "w", "--resume"]
    control.write_text(json.dumps({"ok": True, "pin": "pin", "sandbox": "bwrap", "example_failed": []}))
    with pytest.raises(SystemExit, match="of another box"):
        X.main(argv)
    control.write_text(json.dumps({"ok": True, "pin": "pin", "sandbox": "guard", "example_failed": []}))
    (root / "w").mkdir()
    (root / "w" / "run.json").write_text(json.dumps({"box": "bwrap"}))
    with pytest.raises(SystemExit, match="was run as"):
        X.main(argv)


def test_the_reminder_follows_each_request_only_when_asked(tmp_path):
    """Off by default, as aider for a model it does not know. With --reminder aider's text closes every request, the
    first and the test-failure one, inside the last user message."""
    ex = X.exercises(_practice(tmp_path))[0]

    def asked(name, **kwargs):
        agent, path = Agent({"first": listing(STUB), "tests": listing(STUB)}), tmp_path / f"{name}.jsonl"
        X.episodes_of([ex], agent, path, tmp_path / name, batch_size=1, box="guard", **kwargs)
        return [m[-1] for m in agent.seen]
    assert all(not m["content"].endswith(X.fmt(X.SYSTEM_REMINDER)) for m in asked("plain"))
    told = asked("told", reminder=True)
    assert len(told) == 2 and all(m["role"] == "user" and m["content"].endswith("\n\n" + X.fmt(X.SYSTEM_REMINDER)) for m in told)


def test_no_spec_keeps_the_stub_drops_the_instructions_and_gives_one_try(tmp_path):
    """--spec none: the request carries no word of the instructions, the stub is still shown, and a failed first try
    ends the episode, since the next try's request would show the tests. The agent protocol is refused it."""
    ex = X.exercises(_practice(tmp_path))[0]

    def run(plan, name):
        agent, path = Agent(plan), tmp_path / f"{name}.jsonl"
        X.episodes_of([ex], agent, path, tmp_path / name, batch_size=1, box="guard", spec="none")
        return json.loads(path.read_text()), agent
    wrong, agent = run({"first": listing(STUB), "tests": listing(EXAMPLE)}, "wrong")
    assert wrong["outcomes"] == [False] and len(wrong["replies"]) == 1
    asked = agent.seen[0]
    assert "one for you" not in asked[-1]["content"] and asked[-1]["content"].startswith(X.NO_SPEC)
    assert any("def two_fer(name):" in m["content"] for m in asked)               # the stub
    right, _ = run({"first": listing(EXAMPLE)}, "right")
    assert right["outcomes"] == [True]
    with pytest.raises(SystemExit, match="aider's protocol alone"):
        X.main(["--mode", "run", "--protocol", "agent", "--spec", "none", "--model", "scripted:x", "--work", "w"])


def test_the_leak_check_flags_a_copy_a_known_slug_and_a_twin_within_the_set():
    theirs = {"specs/word-count": "Given a phrase, count the occurrences of each word in that phrase, ignoring case.",
              "x/two-fer": "Two-fer or 2-fer is short for two for one."}
    mine = {"parking-fee": "Charge a car for each started hour it stays in the lot, with the first hour free.",
            "tally-words": "Given a phrase, count the occurrences of each word in that phrase, ignoring case!",
            "two-fer": "Split a bill between two diners.",
            "hour-charge": "Charge a car for each started hour it stays in the lot, with the first hour free!"}
    rows = {r["exercise"]: r for r in X.leak_rows(mine, theirs)}
    assert rows["tally-words"]["flagged"] and rows["tally-words"]["nearest"] == "specs/word-count"
    assert rows["two-fer"]["same_slug"] == ["x/two-fer"] and rows["two-fer"]["flagged"]
    assert rows["parking-fee"]["xprime_twins"] == ["hour-charge"] and rows["parking-fee"]["flagged"]
    assert not X.leak_rows({"parking-fee": mine["parking-fee"]}, theirs)[0]["flagged"]
