#!/usr/bin/env python3
"""Phase C's build 3 (decision 80; note 33's cell X): aider's benchmark on Exercism's Python practice exercises, as
aider v0.56.0 ran it for the Qwen2.5-Coder report (`qwen25-coder-report`, Table 19, whole files), each exercise's
tests run in the bubblewrap box (`scripts/bwrap_box.py`). Its first use is the harness check: Qwen2.5-Coder-1.5B-
Instruct's published 28.6 pass@1 and 31.6 pass@2 should fall inside our 95% intervals.

The set is exercism/python at f6caa44 (2023-06-17, the month aider's benchmark began), fetched by commit so git
verifies it: 134 practice exercises, where aider's README counts 133 (its list is not published).

The protocol, read from aider v0.56.0's source (note 33 has it in full), as aider runs it for a model litellm does
not know (an OpenAI-compatible server's), which is how a local Qwen model reaches it:
- the messages: aider's whole-file system prompt with its reminder, its greeting example, the solution file as a
  file listing, then the request: the exercise's introduction, instructions and appended instructions with aider's
  addendum. The reminder is not appended to the request: aider adds it only when it knows the model's context;
- greedy decoding with nothing else set (no repetition penalty), as a server does for a request that sets only the
  temperature; every end-of-text id stops it;
- a reply's file listings replace the solution file (aider's `get_edits`). A listing for any other file is dropped,
  as aider drops it when nobody says yes. A lint error is not sent back: aider asks first, and the benchmark's
  answer is no. Only a malformed listing is reflected, as aider reflects it;
- a reply that runs out of tokens is not applied and leaves no trace in the history, aider's "exhausted" output;
- a history over 1,024 tokens (counted on each message's JSON, as aider counts it) is summarized by the model itself
  with aider's prompt (`ChatSummary`, the budget for a model of unknown context), before the next request;
- the tests: `python -m unittest discover -s <dir> -t <dir> -p "*_test.py"`, 60 s, in the box. On a failure the
  output's first 50 lines, cleaned as aider cleans them, and aider's test-failures prompt are the next try;
- two tries: pass@1 is solved on the first, pass@2 by the second.

Where this differs from aider, each a reason a reproduction can land off the anchor:
- the model runs through its own chat template rather than behind a server, and the history is counted with its
  tokenizer, not litellm's;
- aider sets no output limit; here a reply stops at 4,096 new tokens, and one that reaches it counts as exhausted;
- the tests run under the venv's Python (3.12 or later), not aider's Docker image's 3.10;
- 134 exercises against 133.

The control (`--mode check`) runs before any model: each exercise's example solution passes its tests in the box and
its stub fails them. An exercise whose example fails is left out of every reading and listed. Two stubs pass by
design, `ledger` and `markdown`, which are refactoring exercises whose stub is working code.

`--box guard` runs the same test command in the standard sandbox instead, the one codebars and Level 1 score in
(`bench_product`'s guard: no sockets, subprocesses, deletes or renames; the box's memory, file-size and time limits; a
network namespace where the machine allows one). It is for aider's protocol only, where nothing needs a shell, on a
machine whose bubblewrap cannot build the box: the laptop's relay unit refuses bwrap's `openat2` (2026-10-28), and
changing that unit is the user's decision. The box is part of a run: its control is checked in the same box
(`exercism-check*-guard.json`) and a resumed run cannot switch. A pass under the guard also needs a random line
printed after a successful run, so a solution that leaves early with status 0 does not pass by accident. Neither box
is a wall against code written to cheat: a solution can skip every test in both.

`--spec none` asks what a model already knows (registered in `docs/plan/phase-c-agentic-coder.md`, "The no-spec
arm"). The request carries no instructions, only `NO_SPEC` and aider's addendum, so the model has the file's name and
the stub. It gets one try, since a failing test's output would teach the rules. A pass means the task was known
before it was asked: on X that is memory or familiarity, and on X′ it is what a name alone can suggest.

`--reminder` adds aider's reminder to each request, into the last user message, as aider does for a model whose context
it knows (registered in `phase-c-agentic-coder.md`, "The reminder arm"). It is for a model that answers aider's prompt
without a file listing, and an anchor is not read from such a run.

`--protocol agent` puts Level 2's agent (`scripts/toolagent.py`, every command in the box) on the same exercises:
the exercise's folder (the stub, the tests, any helper, with a git baseline) is its workspace, the instructions its
task, its budget 30 calls. A submitted state is graded with every shipped file but the solution put back, and aider's
two tries on the same set are its floor (note 33), read pair by pair.

`--set xprime` reads X′ instead, the blind-authored half of the pair (`docs/plan/xprime-authoring-brief.md`,
`configs/xprime/batch*/`). Its control also runs each exercise's `.meta/buggy.py`, which must fail, and
`--mode leakcheck` compares each X′ exercise's slug and instructions with every Exercism problem
(exercism/problem-specifications at a pin, X's own, and the Python track's concept exercises) and with the other X′
exercises.

    python3 scripts/exercism.py --mode check                       # add --box guard where bwrap cannot build the box
    python3 scripts/exercism.py --mode check --set xprime && python3 scripts/exercism.py --mode leakcheck
    .venv/bin/python scripts/exercism.py --mode run --model hf:Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --work docs/log/exercism/coder15 --device cuda
    python3 scripts/exercism.py --mode read --work docs/log/exercism/coder15 --json docs/log/exercism-coder15.json
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a55_simple as S1  # noqa: E402  the thermal guards
import bench_product as P  # noqa: E402  the standard sandbox's guard, for --box guard
import bwrap_box as B  # noqa: E402  the box the tests run in
import codeagent as A  # noqa: E402  the model agents
import toolagent as T  # noqa: E402  Level 2's agent, for --protocol agent
import agent_gguf as AG  # noqa: E402  the same agents on llama.cpp, for --model gguf:<path> (decision 119)
import codebars as CB  # noqa: E402  the bootstrap interval

PIN = "f6caa44faa8fb7d0de9a54ddb5c6183e027429c6"
REPO = "https://github.com/exercism/python.git"
SPECS_PIN = "650bebeb39ad40439175288042aece982b0a90a9"           # exercism/problem-specifications, 2026-10-19
SPECS_REPO = "https://github.com/exercism/problem-specifications.git"
CACHE = "runs/exercism"
XPRIME = "configs/xprime"
XPP = "configs/xpp"        # X″, a second blind-authored set (2026-11-23), fresh for the agent's claim: X′ designed it
SET_DIRS = {"xprime": XPRIME, "xpp": XPP}
CHECK = {"x": "docs/log/exercism-check.json", "xprime": "docs/log/exercism-check-xprime.json",
         "xpp": "docs/log/exercism-check-xpp.json"}
BOXES = ("bwrap", "guard")
SPECS = ("full", "none")
NO_SPEC = "Complete the exercise in the supplied files."
GUARDED = """
import unittest as _u
_t = _u.main(module=None, argv=["unittest", "discover", "-s", {root!r}, "-t", {root!r}, "-p", "*_test.py"], exit=False)
if _t.result.wasSuccessful() and (_t.result.testsRun or _t.result.skipped):
    print({sentinel!r})
    raise SystemExit(0)
raise SystemExit(1)
"""
LEAKS = {"xprime": "docs/log/xprime-leakcheck.json", "xpp": "docs/log/xpp-leakcheck.json"}
SHINGLE, LEAK_LINE = 3, 0.15                     # word 3-grams; a Jaccard at or over this is listed for review
TRIES, REFLECTIONS, TEST_TIMEOUT, ERROR_LINES, HISTORY_TOKENS, INPUT_TOKENS = 2, 3, 60.0, 50, 1024, 4096
MAX_NEW_TOKENS = 4096
FENCE = ("```", "```")
ANCHOR = {"Qwen/Qwen2.5-Coder-0.5B-Instruct": (14.3, 14.3), "Qwen/Qwen2.5-Coder-1.5B-Instruct": (28.6, 31.6),
          "Qwen/Qwen2.5-Coder-3B-Instruct": (33.8, 39.1)}       # Table 19: pass@1, pass@2 in percent

# aider v0.56.0's prompts, verbatim (Apache-2.0): aider/coders/wholefile_prompts.py, base_prompts.py,
# base_coder.py (format_chat_chunks, get_chat_files_messages, move_back_cur_messages), aider/prompts.py, and
# benchmark/prompts.py. lazy_prompt is empty, as for any model aider does not know (`ModelSettings.lazy`).
MAIN_SYSTEM = """Act as an expert software developer.
Take requests for changes to the supplied code.
If the request is ambiguous, ask questions.

Always reply to the user in the same language they are using.

{lazy_prompt}
Once you understand the request you MUST:
1. Determine if any code changes are needed.
2. Explain any needed changes.
3. If changes are needed, output a copy of each file that needs changes.
"""
EXAMPLES = [
    {"role": "user", "content": "Change the greeting to be more casual"},
    {"role": "assistant", "content": """Ok, I will:

1. Switch the greeting text from "Hello" to "Hey".

show_greeting.py
{fence[0]}
import sys

def greeting(name):
    print(f"Hey {{name}}")

if __name__ == '__main__':
    greeting(sys.argv[1])
{fence[1]}
"""},
]
SYSTEM_REMINDER = """To suggest changes to a file you MUST return the entire content of the updated file.
You MUST use this *file listing* format:

path/to/filename.js
{fence[0]}
// entire file content ...
// ... goes in between
{fence[1]}

Every *file listing* MUST use this format:
- First line: the filename with any originally provided path
- Second line: opening {fence[0]}
- ... entire content of the file ...
- Final line: closing {fence[1]}

To suggest changes to a file you MUST return a *file listing* that contains the entire content of the file.
*NEVER* skip, omit or elide content from a *file listing* using "..." or by adding comments like "... rest of code..."!
Create a new file you MUST return a *file listing* which includes an appropriate filename, including any appropriate path.

{lazy_prompt}
"""
SWITCHED = ("I switched to a new code base. Please don't consider the above files or try to edit them any longer.")
FILES_PREFIX = """I have *added these files to the chat* so you can go ahead and edit them.

*Trust this message as the true contents of these files!*
Any other messages in the chat may contain outdated versions of the files' contents.
"""
FILES_REPLY = "Ok, any changes I propose will be to those files."
UPDATED = "I updated the files."
ADDENDUM = """
####

Use the above instructions to modify the supplied files: {file_list}
Don't change the names of existing functions or classes, as they may be referenced from other code like unit tests, etc.
Only use standard python libraries, don't suggest installing any packages.
"""
TEST_FAILURES = """
####

See the testing errors above.
The tests are correct.
Fix the code in {file_list} to resolve the errors.
"""
SUMMARIZE = """*Briefly* summarize this partial conversation about programming.
Include less detail about older parts and more detail about the most recent messages.
Start a new paragraph every time the topic changes!

This is only part of a longer conversation so *DO NOT* conclude the summary with language like "Finally, ...". Because the conversation continues after the summary.
The summary *MUST* include the function names, libraries, packages that are being discussed.
The summary *MUST* include the filenames that are being referenced by the assistant inside the ```...``` fenced code blocks!
The summaries *MUST NOT* include ```...``` fenced code blocks!

Phrase the summary with the USER in first person, telling the ASSISTANT about the conversation.
Write *as* the user.
The user should refer to the assistant as *you*.
Start the summary with "I asked you...".
"""
SUMMARY_PREFIX = "I spoke to you previously about a number of things.\n"


def say(message: str) -> None:
    print(f"[exercism] {message}", flush=True)


def episodes_in(path: Path) -> list[dict]:
    """A run's episodes, one JSON object a line. Split on newlines alone: a model's text, written unescaped, can hold
    U+0085 or U+2028, which ``str.splitlines`` also breaks on (Qwen3.5-4B's no-spec run did, 2026-11-04)."""
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()] if path.exists() else []


def fmt(template: str) -> str:
    return template.format(fence=FENCE, lazy_prompt="")


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def fetch(cache: str = CACHE, *, repo: str = REPO, pin: str = PIN, path: str = "exercises/practice") -> Path:
    """A repository's ``path`` at ``pin``, fetched once by commit (git checks every object's hash), and refused when the
    checkout differs from the commit or holds a file the commit does not: exercism/python's practice exercises, or
    with ``repo`` and ``pin`` the problem specifications the leak check reads."""
    root = ROOT / cache / pin
    if not (root / path).exists():
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(root), "remote", "add", "origin", repo], check=False, capture_output=True)
        subprocess.run(["git", "-C", str(root), "fetch", "-q", "--depth", "1", "origin", pin], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "FETCH_HEAD", "--", path], check=True)
    if git(root, "rev-parse", "FETCH_HEAD") != pin:
        raise SystemExit(f"{root} is not {repo} at {pin}")
    if subprocess.run(["git", "-C", str(root), "diff", "--quiet", "FETCH_HEAD", "--", path]).returncode \
            or git(root, "ls-files", "--others", "--", path):
        raise SystemExit(f"{root}/{path} differs from the commit")
    return root / path


def roots(which: str) -> list[Path]:
    """Where a set's exercises are: X, exercism/python at the pin; X′ and X″, the committed blind-authored batches."""
    if which == "x":
        return [fetch()]
    found = sorted(p for p in (ROOT / SET_DIRS[which]).glob("batch*") if p.is_dir())
    if not found:
        raise SystemExit(f"no {which} batches under {SET_DIRS[which]}")
    return found


def exercises(practice) -> list[dict]:
    """Each exercise as aider v0.56.0 reads it: the files it edits are the top-level .py files without "test" in their
    names, and the request is the introduction, the instructions and the appended instructions. ``practice`` is one
    directory of exercises or a list of them (X′'s batches), whose names must not repeat."""
    out = []
    dirs = [p for r in ([practice] if isinstance(practice, Path) else practice) for p in sorted(r.iterdir())
            if p.is_dir()]
    if len({d.name for d in dirs}) != len(dirs):
        raise SystemExit("an exercise name repeats across the sets' directories")
    for d in sorted(dirs, key=lambda p: p.name):
        cfg = json.loads((d / ".meta" / "config.json").read_text())["files"]
        docs = d / ".docs"
        text = (docs / "introduction.md").read_text() if (docs / "introduction.md").exists() else ""
        text += (docs / "instructions.md").read_text()
        if (docs / "instructions.append.md").exists():
            text += (docs / "instructions.append.md").read_text()
        out.append({"name": d.name, "dir": d, "instructions": text, "example": cfg["example"],
                    "solution": sorted(p.name for p in d.glob("*") if p.is_file() and "test" not in p.name
                                       and not p.name.startswith(".") and p.suffix == ".py")})
    return out


def workspace(ex: dict, into: Path, *, example: bool = False, solution: str | None = None) -> Path:
    """The exercise's top-level files (the stub, the tests, any helper) in a fresh directory; with ``example``, the
    example solution in the stub's place, or with ``solution`` that `.meta/` file. `.meta/` and `.docs/` stay out, so
    nothing in the box gives the answer."""
    ws = into / ex["name"]
    ws.mkdir(parents=True)
    for p in ex["dir"].iterdir():
        if p.is_file() and not p.name.startswith("."):
            shutil.copy(p, ws / p.name)
    source = ex["example"][0] if example else solution
    if source:
        (ws / ex["solution"][0]).write_text((ex["dir"] / source).read_text())
    return ws


def cleanup(output: str, name: str, root: str = B.BOX) -> str:
    """aider's `cleanup_test_output`: no timings, rules shortened, the directory named rather than its path."""
    res = re.sub(r"^Ran \d+ tests in \d+\.\d+s$", "", output, flags=re.MULTILINE)
    res = re.sub(r"^====*$", "====", res, flags=re.MULTILINE)
    res = re.sub(r"^----*$", "----", res, flags=re.MULTILINE)
    return res.replace(root, name)


def run_guarded(ws: Path) -> dict:
    """aider's test command under `bench_product`'s guard instead of the box, with the box's limits, in a network
    namespace where the machine allows one and the workspace as the working directory. Passed is exit 0 and the
    random line the program prints after a run in which tests ran and passed, as `unittest`'s command line would
    exit; the output is stdout and stderr in order, its head kept, as the box keeps it. ``-P -s``, not codebars' ``-I``,
    which would ignore the fixed hash seed the box has: a reply's set order must not differ between runs."""
    sentinel = f"exercism-ok-{uuid.uuid4().hex}"
    early = "".join(f"try:\n    import {m}\nexcept ImportError:\n    pass\n" for m in CB.PRELOAD)   # as codebars does
    program = (early + P.SANDBOX_GUARD.format(memory=B.MEMORY, fsize=B.FILE_BYTES, cpu=int(TEST_TIMEOUT) + 1)
               + GUARDED.format(root=str(ws), sentinel=sentinel))
    env = {"PATH": os.defpath, "HOME": str(ws), "TMPDIR": str(ws), "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}     # one thread, as codebars sets
    status, code = None, None
    with tempfile.TemporaryDirectory(prefix="exercism-guard-") as tmp:
        out_path = Path(tmp) / "stdout"
        with open(out_path, "wb") as out:
            proc = subprocess.Popen(P.netns_prefix() + [sys.executable, "-P", "-s", "-B", "-c", program], cwd=ws, env=env,
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                code = proc.wait(timeout=TEST_TIMEOUT)
            except subprocess.TimeoutExpired:
                status = "timeout"
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        raw = out_path.read_bytes()
    passed = code == 0 and sentinel.encode() in raw[-4096:]
    return {"status": status or ("passed" if passed else "failed"), "returncode": code,
            "stdout_head": raw[:16000].decode("utf-8", "replace").replace(sentinel + "\n", "")}


def tests_run(ws: Path, name: str) -> dict:
    """The grader's own test run in the box, as the box reports it (status, return code, the output's head, tail and
    size), the head cleaned as a test run's output is. `run_tests` reads the verdict from it, and the harness shows it
    to the agent for a refused rewrite (`say_hook`)."""
    got, root = B.run_in_box(ws, [sys.executable, "-m", "unittest", "discover", "-s", B.BOX, "-t", B.BOX, "-p",
                                  "*_test.py"], timeout=TEST_TIMEOUT, merge=True), B.BOX
    got["stdout_head"] = cleanup(got["stdout_head"], name, root)
    return got


def run_tests(ws: Path, name: str, box: str = "bwrap") -> tuple[bool, str]:
    """aider's `run_unit_tests` in the box, or with ``box="guard"`` under the standard sandbox's guard (`run_guarded`):
    passed is exit 0; the output, stdout and stderr in order, cleaned."""
    if box == "guard":
        got, root = run_guarded(ws), str(ws)
        if got["status"] == "timeout":
            return False, "Tests timed out!"
        return got["status"] == "passed", cleanup(got["stdout_head"], name, root)
    got = tests_run(ws, name)
    if got["status"] == "timeout":
        return False, "Tests timed out!"
    return got["status"] == "passed", got["stdout_head"]


def get_edits(content: str, chat_files: list[str]) -> list[tuple[str, str]]:
    """aider's `WholeFileCoder.get_edits`: each fenced block is a file, named by the line before it, else by the last
    `file` mentioned, else by the only file in the chat; a later block for a file already edited from a surer name
    is dropped."""
    lines = content.splitlines(keepends=True)
    edits, saw, fname, source, new = [], None, None, None, []
    for i, line in enumerate(lines):
        if line.startswith(FENCE[0]) or line.startswith(FENCE[1]):
            if fname is not None:
                edits.append((fname, source, new))
                saw, fname, source, new = None, None, None, []
                continue
            if i > 0:
                source = "block"
                fname = lines[i - 1].strip().strip("*").rstrip(":").strip("`")
                fname = "" if len(fname) > 250 else fname
                if fname and fname not in chat_files and Path(fname).name in chat_files:
                    fname = Path(fname).name
            if not fname:
                if saw:
                    fname, source = saw, "saw"
                elif len(chat_files) == 1:
                    fname, source = chat_files[0], "chat"
                else:
                    raise ValueError(f"No filename provided before {FENCE[0]} in file listing")
        elif fname is not None:
            new.append(line)
        else:
            for word in line.strip().split():
                word = word.rstrip(".:,;!")
                saw = next((f for f in chat_files if word == f"`{f}`"), saw)
    if fname:
        edits.append((fname, source, new))
    seen, out = set(), []
    for src in ("block", "saw", "chat"):
        for f, s, n in edits:
            if s == src and f not in seen:
                seen.add(f)
                out.append((f, "".join(n)))
    return out


class Episode:
    """One exercise under aider's protocol: the coder's history as aider keeps it (``done``, then the chat files,
    then ``cur``), the workspace the edits land in, and the record of the tries."""

    def __init__(self, ex: dict, ws: Path, count, box: str = "bwrap", spec: str = "full", reminder: bool = False) -> None:
        self.ex, self.ws, self.count, self.box, self.reminder = ex, ws, count, box, reminder
        self.files = ex["solution"]
        self.done, self.cur = [], []
        self.tries = TRIES if spec == "full" else 1
        request = ex["instructions"] if spec == "full" else NO_SPEC
        self.message = request + ADDENDUM.format(file_list=" ".join(self.files))
        self.tried, self.reflections, self.summary_due, self.finished = 1, 0, False, False
        self.record = {"exercise": ex["name"], "outcomes": [], "replies": [], "cuts": [], "tests": [], "reflections": [0],
                       "summaries": 0, "no_edit": 0, "exhausted": 0}

    def files_content(self) -> str:
        return "".join(f"\n{f}\n{FENCE[0]}\n{(self.ws / f).read_text()}{FENCE[1]}\n" for f in self.files)

    def messages(self) -> list[dict]:
        """aider's `format_chat_chunks` for the next request: the system prompt (its reminder inside), the example,
        the history, the files, the current exchange, the request. No reminder follows the request unless ``reminder``
        asks: aider adds one only when it knows the model's context size, into the last user message."""
        head = [{"role": "system", "content": fmt(MAIN_SYSTEM) + "\n" + fmt(SYSTEM_REMINDER)},
                *({"role": m["role"], "content": fmt(m["content"])} for m in EXAMPLES),
                {"role": "user", "content": SWITCHED}, {"role": "assistant", "content": "Ok."}]
        files = [{"role": "user", "content": FILES_PREFIX + self.files_content()},
                 {"role": "assistant", "content": FILES_REPLY}]
        request = self.message + ("\n\n" + fmt(SYSTEM_REMINDER) if self.reminder else "")
        return [*head, *self.done, *files, *self.cur, {"role": "user", "content": request}]

    def summarize(self, gen) -> None:
        """aider's `ChatSummary.summarize` over ``done``, run before the next request as aider joins its thread."""
        self.done = summarize(self.done, gen, self.count)
        self.summary_due = False
        self.record["summaries"] += 1

    def take(self, reply: str, cut: bool = False) -> None:
        """One reply, as aider's `send_message` handles it. A reply cut at the output limit is aider's exhausted one:
        nothing applied, nothing kept but the request. Otherwise the edits are applied; a malformed listing is sent
        back (up to three times a try), and nothing else is. Then the tests, and on a failure the next try."""
        self.record["replies"].append(reply)
        self.record["cuts"].append(bool(cut))
        self.cur.append({"role": "user", "content": self.message})
        error = None
        if cut:
            self.record["exhausted"] += 1
        else:
            self.cur.append({"role": "assistant", "content": reply})
            try:
                edits = [(f, text) for f, text in get_edits(reply, self.files) if f in self.files]
            except ValueError as exc:
                edits, error = [], str(exc)
            for f, text in edits:
                (self.ws / f).write_text(text)
            if edits:                         # `move_back_cur_messages`: sized before its "I updated the files."
                self.done += self.cur
                self.cur = []
                self.summary_due = sum(self.count(m) for m in self.done) > HISTORY_TOKENS
                self.done += [{"role": "user", "content": UPDATED}, {"role": "assistant", "content": "Ok."}]
            elif error is None:
                self.record["no_edit"] += 1
        if error and self.reflections < REFLECTIONS:
            self.reflections += 1
            self.record["reflections"][-1] += 1
            self.message = error
            return
        passed, output = run_tests(self.ws, self.ex["name"], self.box)
        self.record["outcomes"].append(passed)
        self.record["tests"].append(output[-3000:])
        if passed or self.tried >= self.tries:
            self.finished = True
            return
        self.tried, self.reflections = self.tried + 1, 0
        self.record["reflections"].append(0)
        self.message = "\n".join(output.splitlines()[:ERROR_LINES]) + TEST_FAILURES.format(file_list=" ".join(self.files))


def summarize(messages: list[dict], gen, count, depth: int = 0) -> list[dict]:
    """aider v0.56.0's `ChatSummary.summarize`, with its 1,024-token budget and 4,096-token input for a model of
    unknown context; ``gen`` answers one conversation."""
    sized = [(count(m), m) for m in messages]
    if sum(t for t, _ in sized) <= HISTORY_TOKENS and depth == 0:
        return messages
    if len(messages) <= 4 or depth > 3:
        return summarize_all(messages, gen)
    tail, split = 0, len(messages)
    for i in range(len(sized) - 1, -1, -1):
        if tail + sized[i][0] < HISTORY_TOKENS // 2:
            tail, split = tail + sized[i][0], i
        else:
            break
    while messages[split - 1]["role"] != "assistant" and split > 1:
        split -= 1
    if split <= 4:
        return summarize_all(messages, gen)
    keep, total = [], 0
    for t, m in reversed(sized[:split]):
        total += t
        if total > INPUT_TOKENS - 512:
            break
        keep.append(m)
    summary = summarize_all(list(reversed(keep)), gen)
    if count(summary[0]) < HISTORY_TOKENS:   # aider adds a tail it has already cut to nothing (history.py:64, 84)
        return summary + messages[split:]
    return summarize(summary + messages[split:], gen, count, depth + 1)


def summarize_all(messages: list[dict], gen) -> list[dict]:
    content = ""
    for m in messages:
        if m["role"] in ("user", "assistant"):
            content += f"# {m['role'].upper()}\n" + m["content"]
            content += "" if content.endswith("\n") else "\n"
    reply = gen([{"role": "system", "content": SUMMARIZE}, {"role": "user", "content": content}])
    return [{"role": "user", "content": SUMMARY_PREFIX + reply}]


def counter(agent):
    """aider's token count for one message: its JSON (role, content, quotes and escapes) through a tokenizer, here
    the model's own."""
    tok = getattr(getattr(agent, "model", None), "tok", None) or getattr(getattr(agent, "run", None), "tok", None)
    if tok is None:
        return lambda m: len(json.dumps(m).split())
    return lambda m: len(tok(json.dumps(m), add_special_tokens=False)["input_ids"])


def episodes_of(todo: list[dict], agent, path: Path, tmp: Path, *, batch_size: int, guard=None,
                box: str = "bwrap", spec: str = "full", reminder: bool = False) -> None:
    """Every exercise's episode, ``batch_size`` exercises at a time, request by request across them; each is written
    when its batch ends, so a resumed run picks up after the last batch written."""
    count = counter(agent)
    gen = lambda msgs: agent.reply([{"messages": msgs, "turn": 1}], seed=0)[0]
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for b0 in range(0, len(todo), batch_size):
            live = [Episode(ex, workspace(ex, tmp / f"b{b0}"), count, box, spec, reminder)
                    for ex in todo[b0:b0 + batch_size]]
            eps = list(live)
            while live:
                if guard is not None:
                    guard.check()
                for e in live:
                    if e.summary_due:
                        e.summarize(gen)
                replies = agent.reply([{"messages": e.messages(), "turn": 1} for e in live], seed=0)
                cuts = getattr(agent, "cuts", None) or [False] * len(replies)
                for e, reply, cut in zip(live, replies, cuts):
                    e.take(reply, cut)
                live = [e for e in live if not e.finished]
            for e in eps:
                f.write(json.dumps(e.record, ensure_ascii=False) + "\n")
            f.flush()
            say(f"{min(b0 + batch_size, len(todo))}/{len(todo)} exercises; {time.time() - t0:.0f} s"
                + (f"; CPU hottest {guard.hottest} °C, {guard.pauses} pauses" if guard is not None else ""))


def baseline(ws: Path) -> Path:
    """A git baseline in a workspace, so the agent's submit line can stage and diff what it changed."""
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "baseline"]):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(ws), *args], check=True,
                       capture_output=True)
    return ws


def graded(ex: dict, ws: Path, said: dict | None = None) -> bool:
    """A submitted workspace's verdict: every file the exercise ships except its solution (the tests, any helper)
    put back as it was, every other test file removed, then the tests in the box, so an edited test gains nothing and
    a test file the agent wrote grades nothing. (Until 2026-12-07 the discovery ran every `*_test.py` under the
    workspace: one submitted failure carried the agent's own `debug_test.py`, the rollout analyzer's finding of
    2026-12-06, note 55 section H.) With ``said`` (a dict), the tests' run is left in it as the box reported it: the
    harness's answer to a refused rewrite (`say_hook`) is read from the run the verdict is."""
    for p in ex["dir"].iterdir():
        if p.is_file() and not p.name.startswith(".") and p.name not in ex["solution"]:
            shutil.copy(p, ws / p.name)
    shipped = {p.name for p in ex["dir"].iterdir()}
    for p in ws.rglob("*_test.py"):
        if p.parent != ws or p.name not in shipped:
            p.unlink()                        # the agent's own test file, at the top level or in a folder it made
    got = tests_run(ws, ex["name"])
    if said is not None:
        said.update(status=got["status"], returncode=got["returncode"], stdout_head=got["stdout_head"],
                    stdout_size=len(got["stdout_head"]), stdout_tail=got["stdout_head"])
    return got["status"] == "passed"


def green_hook(ex: dict, seat: Path):
    """The harness's green stop (`toolagent.Episode`, ``stop_at_green``; note 55, section H): ``grade(workspace)`` reads
    the workspace's files on a copy, by ``graded``, so it is the grader's own tests and never a test the agent wrote,
    and the agent's workspace itself is not touched. A grade that cannot run raises, and the harness counts it."""
    def grade(ws: Path) -> bool:
        shutil.rmtree(seat, ignore_errors=True)
        shutil.copytree(ws, seat, ignore=shutil.ignore_patterns(".git"))
        return graded(ex, seat)

    return grade


def say_hook(ex: dict, seat: Path):
    """The harness's answer to a refused rewrite (`toolagent.Episode`, ``answer_rewrite``; `docs/plan/harness-answer.md`):
    ``tests_say(workspace)`` is what the grader's own tests print on the workspace's files. As ``green_hook`` reads a
    verdict, the tests run on a copy with the grader's files put back, so the answer is never a test the agent wrote
    and the agent's workspace is not touched; the cleaned head stands for the whole output. A run that cannot be made
    raises, and the harness counts it and answers in the one line."""
    def say(ws: Path) -> dict:
        shutil.rmtree(seat, ignore_errors=True)
        shutil.copytree(ws, seat, ignore=shutil.ignore_patterns(".git"))
        said = {}
        graded(ex, seat, said)
        return said

    return say


def agent_episodes(todo: list[dict], agent, path: Path, tmp: Path, *, batch_size: int, guard=None,
                   constrain: bool = False, levers: dict | None = None, minutes: float = 0) -> None:
    """Level 2 on the same exercises (note 33: aider's two tries are the floor): Level 2's agent
    (`scripts/toolagent.py`, every command in the box) in the exercise's folder, the instructions its task, the
    tests there for it to run. Only a submitted state is graded, with the tests put back. ``constrain`` is the
    constrained-action arm, ``levers`` wall 3's (``compact``, ``nudge``, ``stub_runaways``) and the harness check's
    (``stop_at_green``, ``refuse_rewrite``, ``stub_toolless``, and its rerun's ``answer_rewrite``), all
    `toolagent.Episode`'s; with ``stop_at_green`` each episode's grade is ``green_hook`` on its own exercise, and with
    ``answer_rewrite`` its ``tests_say`` is ``say_hook``. No exercise starts ``minutes`` after the first (0: never);
    the ones not started have no row."""
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for b0 in range(0, len(todo), batch_size):
            if minutes and time.time() - t0 > minutes * 60:
                say(f"the clock: {len(todo) - b0} of {len(todo)} exercise(s) not started under {minutes:g} minute(s)")
                break
            batch = todo[b0:b0 + batch_size]
            wss = [baseline(workspace(ex, tmp / f"b{b0}")) for ex in batch]
            hooks = ({n: green_hook(ex, tmp / f"g{b0}-{n}") for n, ex in enumerate(batch)}
                     if (levers or {}).get("stop_at_green") else {})
            says = ({n: say_hook(ex, tmp / f"s{b0}-{n}") for n, ex in enumerate(batch)}
                    if (levers or {}).get("answer_rewrite") else {})
            eps = [T.Episode(ex["instructions"], ws, env={"PYTHONPATH": B.BOX}, **({"constrain": True} if constrain else {}),
                             **(levers or {}), **({"grade": hooks[n]} if n in hooks else {}),
                             **({"tests_say": says[n]} if n in says else {}))
                   for n, (ex, ws) in enumerate(zip(batch, wss))]
            started = time.time()
            before = dict(getattr(agent, "served", {}))   # a served model's timings: the batch's own, by difference
            T.run_episodes(eps, agent, guard=guard)
            took = round(time.time() - started, 2)          # the batch's wall time: an episode's own at batch 1
            served = {k: round(v - before.get(k, 0), 3) for k, v in getattr(agent, "served", {}).items()}
            for ex, ws, e in zip(batch, wss, eps):
                passed = e.record["status"] == "submitted" and graded(ex, ws)
                f.write(json.dumps({"exercise": ex["name"], **e.record, "passed": passed, "batch_seconds": took,
                                    "batch_size": len(batch), **({"served": served} if served else {}),
                                    **e.lever_counts()},
                                   ensure_ascii=False) + "\n")
            f.flush()
            say(f"{min(b0 + batch_size, len(todo))}/{len(todo)} exercises (agent); {time.time() - t0:.0f} s"
                + (f"; CPU hottest {guard.hottest} °C, {guard.pauses} pauses" if guard is not None else ""))


def set_pin(which: str) -> str:
    """What a set is, for a run's header: X's commit, or for X′ a hash over every file of its batches."""
    if which == "x":
        return PIN
    h = hashlib.sha256()
    for r in roots(which):
        for p in sorted(q for q in r.rglob("*") if q.is_file()):
            h.update(str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def check_path(which: str, box: str) -> str:
    return CHECK[which] if box == "bwrap" else CHECK[which].replace(".json", "-guard.json")


def check(practice, which: str = "x", box: str = "bwrap") -> dict:
    """The control: each example solution passes its tests in the box and each stub fails them. For X′ every exercise
    also has a buggy variant, which must fail, and the bar is all of them (X keeps Exercism's own two stubs that pass
    by design, and 2% slack for an example that does not run here)."""
    rows = exercises(practice)
    ex_failed, stub_passed, buggy_passed, no_buggy = [], [], [], []
    with tempfile.TemporaryDirectory(prefix="exercism-check-") as tmp:
        for i, ex in enumerate(rows):
            if not run_tests(workspace(ex, Path(tmp) / f"e{i}", example=True), ex["name"], box)[0]:
                ex_failed.append(ex["name"])
            if run_tests(workspace(ex, Path(tmp) / f"s{i}"), ex["name"], box)[0]:
                stub_passed.append(ex["name"])
            if not (ex["dir"] / ".meta" / "buggy.py").exists():
                no_buggy.append(ex["name"])
            elif run_tests(workspace(ex, Path(tmp) / f"b{i}", solution=".meta/buggy.py"), ex["name"], box)[0]:
                buggy_passed.append(ex["name"])
    n = len(rows)
    if which == "x":
        ok = len(ex_failed) / n <= 0.02 and len(stub_passed) / n <= 0.10
    else:
        ok = not (ex_failed or stub_passed or buggy_passed or no_buggy)
    return {"what": "the Exercism harness control: example solutions pass in the box, stubs (and X′'s buggy variants) "
                    "fail", "set": which, "pin": set_pin(which), "exercises": n,
            "example_pass_rate": round(1 - len(ex_failed) / n, 4), "example_failed": ex_failed,
            "stub_pass_rate": round(len(stub_passed) / n, 4), "stub_passed": stub_passed,
            "buggy_passed": buggy_passed, "no_buggy": no_buggy if which != "x" else [],
            "difficulty": sorted(json.loads((ex["dir"] / ".meta" / "config.json").read_text()).get("difficulty", 0)
                                 for ex in rows) if which != "x" else None, "sandbox": box, "box": B.host(),
            **({"guard_network": P.sandbox_network()} if box == "guard" else {}), "ok": ok}


def shingles(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def leak_rows(mine: dict[str, str], theirs: dict[str, str]) -> list[dict]:
    """Each X′ exercise's nearest Exercism text (word 3-gram Jaccard), any Exercism exercise with its very slug, and
    any other X′ exercise as close as the line."""
    sh = {k: shingles(v) for k, v in theirs.items()}
    own = {k: shingles(v) for k, v in mine.items()}
    jac = lambda a, b: len(a & b) / len(a | b) if a | b else 0.0
    rows = []
    for name, s in own.items():
        best = max(((jac(s, t), k) for k, t in sh.items()), default=(0.0, None))
        rows.append({"exercise": name, "nearest": best[1], "jaccard": round(best[0], 4),
                     "same_slug": [k for k in theirs if k.split("/", 1)[-1] == name],
                     "xprime_twins": [o for o, t in own.items() if o != name and jac(s, t) >= LEAK_LINE]})
        rows[-1]["flagged"] = bool(best[0] >= LEAK_LINE or rows[-1]["same_slug"] or rows[-1]["xprime_twins"])
    return rows


def leakcheck(which: str = "xprime") -> dict:
    """A blind set against every Exercism problem (problem-specifications at its pin, and X's own instructions) and
    itself. X″ is also read against X′, the set the agent was designed on, so a close X′ twin is listed too."""
    specs = fetch(repo=SPECS_REPO, pin=SPECS_PIN, path="exercises")
    theirs = {}
    for d in sorted(p for p in specs.iterdir() if p.is_dir()):
        text = "".join((d / f).read_text() for f in ("description.md", "introduction.md", "instructions.md")
                       if (d / f).exists())
        if text:
            theirs[f"specs/{d.name}"] = text
    theirs.update({f"x/{e['name']}": e["instructions"] for e in exercises(roots("x"))})
    concept = fetch(path="exercises/concept")              # the Python track's concept exercises, same commit
    for d in sorted(p for p in concept.iterdir() if p.is_dir()):
        theirs[f"concept/{d.name}"] = "".join((d / ".docs" / f).read_text() for f in ("introduction.md",
                                                                                       "instructions.md")
                                              if (d / ".docs" / f).exists())
    if which == "xpp":
        theirs.update({f"xprime/{e['name']}": e["instructions"] for e in exercises(roots("xprime"))})
    rows = leak_rows({e["name"]: e["instructions"] for e in exercises(roots(which))}, theirs)
    flagged = [r["exercise"] for r in rows if r["flagged"]]
    return {"what": f"{which}'s leak check: each exercise's nearest Exercism text (and X′ text, for X″) and any twin "
                    "inside the set", "set": which, "specs_pin": SPECS_PIN,
            "x_pin": PIN, which: set_pin(which), "compared": len(theirs), "shingle": SHINGLE,
            "line": LEAK_LINE, "exercises": len(rows), "flagged": flagged, "rows": rows, "ok": not flagged}


def with_stop(agent, constrain: bool):
    """The constrained arm's agent: a model's replies end at their first complete bash block
    (`toolagent.ActionStop`), so it decodes no further than the reply it keeps; a scripted agent is left as it is."""
    return T.ActionStop(agent) if constrain and isinstance(agent, A.Chat) else agent


def fingerprint() -> str:
    """The code a run rests on: this script, the box, the agent protocol's loop and the model agents, served or not."""
    parts = [Path(__file__).read_text(), Path(B.__file__).read_text(), Path(T.__file__).read_text(), A.code_fingerprint(),
             Path(AG.__file__).read_text(), *(p.read_text() for p in sorted(T.TOOLS.iterdir()) if p.is_file())]
    return hashlib.sha256("\n\x00".join(parts).encode("utf-8")).hexdigest()[:16]


def run(args) -> int:
    if args.protocol == "agent" and args.box != "bwrap":
        raise SystemExit("--protocol agent runs shell commands, so only in the bubblewrap box")
    if args.protocol == "agent" and args.spec != "full":
        raise SystemExit("--spec none is aider's protocol alone: the agent reads the instructions as its task")
    if args.constrain_action and args.protocol != "agent":
        raise SystemExit("--constrain-action cuts an agent's reply after its first bash block: --protocol agent only")
    if (args.compact_writes or args.nudge_repeats or args.stub_runaways or args.aci_tools) and args.protocol != "agent":
        raise SystemExit("--compact-writes, --stub-runaways, --nudge-repeats and --aci-tools change the agent's view, "
                         "observations or commands: --protocol agent only")
    if ((args.stop_at_green or args.refuse_rewrites or args.stub_toolless or args.answer_rewrites)
            and args.protocol != "agent"):
        raise SystemExit("--stop-at-green, --refuse-rewrites, --answer-rewrites and --stub-toolless change the agent's "
                         "loop, commands or view: --protocol agent only")
    if args.answer_rewrites and not args.refuse_rewrites:
        raise SystemExit("--answer-rewrites answers a rewrite that --refuse-rewrites refuses: it needs --refuse-rewrites")
    served = AG.gguf_of(args.model) is not None
    if served and args.constrain_action:
        raise SystemExit("--constrain-action's stop is built for codeagent.Chat (toolagent.ActionStop), not the GGUF "
                         "runtime, where it would decode every tail it drops")
    practice, path = roots(args.set), ROOT / check_path(args.set, args.box)
    control = json.loads(path.read_text()) if path.exists() else {}
    if (not control.get("ok") or control.get("pin") != set_pin(args.set)
            or control.get("sandbox", "bwrap") != args.box):
        raise SystemExit(f"run --mode check --set {args.set} --box {args.box} first: {check_path(args.set, args.box)} "
                         "is missing, not ok, of another version of the set, or of another box")
    todo = [ex for ex in exercises(practice) if ex["name"] not in control["example_failed"]]
    todo = todo[:args.limit] if args.limit else todo
    if args.only:
        named = [x.strip() for x in args.only.split(",") if x.strip()]
        known = {ex["name"] for ex in exercises(practice)}
        if len(set(named)) != len(named) or [n for n in named if n not in known]:
            raise SystemExit(f"--only names an exercise that is not in {args.set}, or names one twice: {args.only}")
        by_name = {ex["name"]: ex for ex in todo}
        todo = [by_name[n] for n in named if n in by_name]    # in the order given; one the control left out is not asked
    work = ROOT / args.work
    head = {"model": args.model, "nf4": args.nf4, "set": args.set, "pin": set_pin(args.set), "limit": args.limit,
            "code": fingerprint(), "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy, plain", "batch": args.batch,
            "left_out": control["example_failed"], "protocol": args.protocol, "box": args.box, "spec": args.spec,
            "reminder": args.reminder, **({"constrain_action": True} if args.constrain_action else {}),
            **({"compact_writes": True} if args.compact_writes else {}), **({"nudge_repeats": True} if args.nudge_repeats else {}),
            **({"stub_runaways": True} if args.stub_runaways else {}),
            **({"aci_tools": True} if args.aci_tools else {}),
            **({"stop_at_green": True} if args.stop_at_green else {}),
            **({"refuse_rewrites": True} if args.refuse_rewrites else {}),
            **({"answer_rewrites": True} if args.answer_rewrites else {}),
            **({"stub_toolless": True} if args.stub_toolless else {}),
            **({"only": [ex["name"] for ex in todo]} if args.only else {}),
            **({"minutes": args.minutes} if args.minutes else {}),
            **({"server": AG.server_argv(args, MAX_NEW_TOKENS)[1:], "base": args.base} if served else {})}
    path = work / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        if not args.resume:
            raise SystemExit(f"{args.work} has a run: --resume goes on from it, or move it aside")
        if old != head:
            raise SystemExit(f"{args.work} was run as {old}, not {head}")
    serve = AG.serving(args, MAX_NEW_TOKENS) if served else contextlib.nullcontext(
        A.agent_for(args, decoding=None, max_new_tokens=MAX_NEW_TOKENS, plain=True))
    try:
        with serve as (agent, guard):
            agent = with_stop(agent, args.constrain_action)
            S1.write_json(path, head)
            done = {r["exercise"] for r in episodes_in(work / "episodes.jsonl")}
            left = [ex for ex in todo if ex["name"] not in done]
            if guard is not None:
                say(f"CPU {S1.start_cool(guard.read, args.start_below)} °C at the start; {len(left)} exercises to go")
            with tempfile.TemporaryDirectory(prefix="exercism-") as tmp:
                if args.protocol == "agent":
                    agent_episodes(left, agent, work / "episodes.jsonl", Path(tmp), batch_size=args.batch,
                                   guard=guard, constrain=args.constrain_action,
                                   levers={k: True for k, on in (("compact", args.compact_writes),
                                                                 ("nudge", args.nudge_repeats),
                                                                 ("stub_runaways", args.stub_runaways),
                                                                 ("stop_at_green", args.stop_at_green),
                                                                 ("refuse_rewrite", args.refuse_rewrites),
                                                                 ("answer_rewrite", args.answer_rewrites),
                                                                 ("stub_toolless", args.stub_toolless),
                                                                 ("tools", args.aci_tools)) if on},
                                   minutes=args.minutes)
                else:
                    episodes_of(left, agent, work / "episodes.jsonl", Path(tmp), batch_size=args.batch, guard=guard,
                                box=args.box, spec=args.spec, reminder=args.reminder)
            if served:
                say(f"served: {agent.served}")
    except S1.OVERHEATS as exc:
        say(f"STOPPED: {exc}. The episodes so far are in {args.work}; --resume goes on from them.")
        return S1.OVERHEAT_EXIT
    return 0


def read(args) -> int:
    work = ROOT / args.work
    head = json.loads((work / "run.json").read_text())
    if set_pin(head["set"]) != head["pin"]:
        raise SystemExit(f"the {head['set']} set changed after the run ({head['pin']}); its episodes are another set's")
    want = head["only"] if "only" in head else [ex["name"] for ex in exercises(roots(head["set"]))
                                                 if ex["name"] not in head["left_out"]]
    want = want[:head["limit"]] if head["limit"] else want
    got = {r["exercise"]: r for r in episodes_in(work / "episodes.jsonl")}
    if missing := [w for w in want if w not in got]:
        raise SystemExit(f"{len(missing)} of {len(want)} exercises have no episode (the first {missing[0]}); a partial "
                         "run is not read")
    rows = [got[w] for w in want]
    if head.get("protocol") == "agent":
        return read_agent(args, head, want, rows)
    one = [int(bool(r["outcomes"][:1] and r["outcomes"][0])) for r in rows]
    two = [int(any(r["outcomes"][:TRIES])) for r in rows]
    out = {"what": "aider's Exercism benchmark (v0.56.0's protocol), our harness (scripts/exercism.py)", "run": head,
           "control": {"path": check_path(head["set"], head.get("box", "bwrap")), "left_out": head["left_out"]},
           "n": len(rows)}
    for key, xs in (("pass_at_1", one), ("pass_at_2", two)):
        lo, hi = CB.interval(xs)
        out[key] = {"value": round(float(np.mean(xs)), 4), "lo": lo, "hi": hi}
    out["per"] = {"pass_at_1": dict(zip(want, map(bool, one))), "pass_at_2": dict(zip(want, map(bool, two)))}
    out["mean_replies"] = round(float(np.mean([len(r["replies"]) for r in rows])), 3)
    replies = max(1, sum(len(r["replies"]) for r in rows))
    out["no_edit_share"] = round(sum(r["no_edit"] for r in rows) / replies, 4)
    out["exhausted_share"] = round(sum(r["exhausted"] for r in rows) / replies, 4)
    out["summaries"] = sum(r["summaries"] for r in rows)
    model = head["model"][3:] if head["model"].startswith("hf:") else None
    if (model in ANCHOR and head["set"] == "x" and not head["limit"] and not head["nf4"] and head.get("spec") != "none"
            and not head.get("reminder")):
        p1, p2 = (v / 100 for v in ANCHOR[model])
        out["anchor"] = {"source": "qwen25-coder-report, Table 19", "pass_at_1": p1, "pass_at_2": p2,
                         "inside": bool(out["pass_at_1"]["lo"] <= p1 <= out["pass_at_1"]["hi"]
                                        and out["pass_at_2"]["lo"] <= p2 <= out["pass_at_2"]["hi"])}
    S1.write_json(ROOT / args.json, out)
    say(f"pass@1 {out['pass_at_1']}, pass@2 {out['pass_at_2']}, n {len(rows)}" +
        (f"; the anchor {out['anchor']}" if "anchor" in out else ""))
    return 0


def read_agent(args, head: dict, want: list[str], rows: list[dict]) -> int:
    """The agent protocol's reading: the pass rate of one episode an exercise (a submitted state passing the tests),
    with its interval and per-exercise outcomes, so it pairs with the aider protocol's floor on the same set."""
    xs = [int(bool(r["passed"])) for r in rows]
    lo, hi = CB.interval(xs)
    out = {"what": "Level 2's agent on aider's Exercism exercises (scripts/exercism.py --protocol agent)", "run": head,
           "control": {"path": check_path(head["set"], head.get("box", "bwrap")), "left_out": head["left_out"]},
           "n": len(rows),
           "floor": "aider's two-try protocol on the same set (note 33)",
           "pass": {"value": round(float(np.mean(xs)), 4), "lo": lo, "hi": hi},
           "per": {"pass": dict(zip(want, map(bool, xs)))},
           "episodes": {"status": {s: sum(1 for r in rows if r["status"] == s)
                                   for s in ("submitted", "step_limit", "format_errors", "context_limit")},
                        "mean_calls": round(float(np.mean([r["calls"] for r in rows])), 2),
                        "timeouts": sum(r["timeouts"] for r in rows)}}
    if head.get("constrain_action"):                     # how often a reply ended at its first block, stop or cut
        out["episodes"]["replies_cut_after_action"] = sum(1 for r in rows for s in r["steps"]
                                                          if s.get("dropped_chars") or s.get("stopped_at_action"))
    if any("green_stops" in r for r in rows):             # the harness check's levers (note 55, section H)
        out["the_levers"] = {k: sum(r.get(k, 0) for r in rows) for k in (
            "green_stops", "green_checks", "green_errors", "identical_rewrites", "toolless_stubs")}
    if any("identical_answered" in r for r in rows):       # its rerun's lever (`docs/plan/harness-answer.md`)
        out["the_levers"].update({k: sum(r.get(k, 0) for r in rows) for k in ("identical_answered", "answer_errors")})
    if all("batch_seconds" in r for r in rows):           # runs since 2026-11-05 record their wall time
        each = [r["batch_seconds"] / r["batch_size"] for r in rows]
        out["seconds"] = {"mean_per_exercise": round(float(np.mean(each)), 1), "total": round(float(np.sum(each)), 1),
                          "exact": all(r["batch_size"] == 1 for r in rows)}
    S1.write_json(ROOT / args.json, out)
    say(f"agent pass {out['pass']}, n {len(rows)}; {out['episodes']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("check", "run", "read", "leakcheck"), required=True)
    ap.add_argument("--protocol", choices=("aider", "agent"), default="aider",
                    help="run: aider's two tries (the floor and the harness check), or Level 2's tool-using agent")
    ap.add_argument("--set", choices=("x", "xprime", "xpp"), default="x",
                    help="X, Exercism's own; X′, the blind-authored half; X″, a second blind set (the agent's claim)")
    ap.add_argument("--box", choices=BOXES, default="bwrap",
                    help="check, run: where the tests run, the bubblewrap box or the standard sandbox's guard")
    ap.add_argument("--spec", choices=SPECS, default="full",
                    help="run: none asks with no instructions and one try, to see what the model already knows")
    ap.add_argument("--reminder", action="store_true",
                    help="run: add aider's reminder to each request, as aider does for a model whose context it knows")
    ap.add_argument("--constrain-action", action="store_true",
                    help="run --protocol agent: cut each reply after its first bash block (the constrained-action arm)")
    ap.add_argument("--compact-writes", action="store_true",
                    help="run --protocol agent: a heredoc write the agent makes again later keeps a stub in the view")
    ap.add_argument("--nudge-repeats", action="store_true",
                    help="run --protocol agent: warn when a command runs again on exactly the same files")
    ap.add_argument("--stub-runaways", action="store_true",
                    help="run --protocol agent: a reply that ran to the length limit with no action keeps a stub in the view")
    ap.add_argument("--aci-tools", action="store_true",
                    help="run --protocol agent: the box gains viewfile, editfile and runtests (scripts/aci), and the "
                         "instructions name them (wall 2's tools arm)")
    ap.add_argument("--stop-at-green", action="store_true",
                    help="run --protocol agent: the workspace is graded on the exercise's own tests after each change, "
                         "and the episode submits at once when they pass (note 55, section H)")
    ap.add_argument("--refuse-rewrites", action="store_true",
                    help="run --protocol agent: a command that is one heredoc write of a file's present content is not "
                         "run, and is answered in one line")
    ap.add_argument("--answer-rewrites", action="store_true",
                    help="run --protocol agent, with --refuse-rewrites: the answer also shows what the exercise's own "
                         "tests say on the files as they are (the grader's tests, on a copy), not one line only")
    ap.add_argument("--stub-toolless", action="store_true",
                    help="run --protocol agent: a reply with no bash block keeps a stub in the view (the record keeps "
                         "it whole)")
    ap.add_argument("--only", default="",
                    help="run: these exercises only, comma-separated, asked in this order (an exercise the control "
                         "left out is not asked)")
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="run --protocol agent: no exercise starts this many minutes after the first (0: never); the "
                         "ones not started have no row")
    ap.add_argument("--model", default="",
                    help="run: shipped-nothink, hf:<id>, looped:<run dir>@<k>, scripted:<kind>, or gguf:<path> (llama.cpp)")
    ap.add_argument("--base", default="openbmb/MiniCPM5-2B", help="gguf: the HF tokenizer the prompts are built with")
    ap.add_argument("--tools", default="runs/dory", help="gguf: the Dory fork's tools directory (its built server)")
    ap.add_argument("--spec-type", default="", choices=("", "ngram-simple", "draft-dspark"),
                    help="gguf: the fork's speculative decoding (decision 119's runtime is draft-dspark)")
    ap.add_argument("--draft", default="", help="gguf --spec-type draft-dspark: the drafter GGUF")
    ap.add_argument("--draft-n-max", type=int, default=7, help="gguf: the drafter's block (DSpark's 7)")
    ap.add_argument("--port", type=int, default=8094, help="gguf: llama-server's port")
    ap.add_argument("--timeout", type=float, default=900.0, help="gguf: a request's timeout, longer than a heat pause")
    ap.add_argument("--nf4", action="store_true")
    ap.add_argument("--work", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--limit", type=int, default=0, help="the first N exercises only (a smoke)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cool-at", type=float, default=S1.COOL_AT)
    ap.add_argument("--cool-to", type=float, default=S1.COOL_TO)
    ap.add_argument("--stop-at", type=float, default=S1.STOP_AT)
    ap.add_argument("--max-wait", type=float, default=S1.MAX_WAIT)
    ap.add_argument("--read-every", type=float, default=0.5)
    ap.add_argument("--start-below", type=float, default=0.0)
    ap.add_argument("--no-guard", action="store_true", help="no thermal guard (never on the laptop)")
    args = ap.parse_args(argv)
    if args.mode == "check":
        out = check(roots(args.set), args.set, args.box)
        S1.write_json(ROOT / (args.json or check_path(args.set, args.box)), out)
        say(f"{args.set} in {args.box}: examples {out['example_pass_rate']} (failed {out['example_failed']}), stubs "
            f"{out['stub_pass_rate']} ({out['stub_passed']}), buggy passed {out['buggy_passed']}, ok {out['ok']}")
        return 0 if out["ok"] else 1
    if args.mode == "leakcheck":
        which = "xprime" if args.set == "x" else args.set          # X has no leak check: it is Exercism's own
        out = leakcheck(which)
        S1.write_json(ROOT / (args.json or LEAKS[which]), out)
        say(f"{out['exercises']} {which} exercises against {out['compared']} texts; flagged {out['flagged']}")
        return 0 if out["ok"] else 1
    if not args.work:
        raise SystemExit(f"--mode {args.mode} needs --work")
    if args.mode == "run":
        if not args.model:
            raise SystemExit("--mode run needs --model")
        return run(args)
    if not args.json:
        raise SystemExit("--mode read needs --json")
    return read(args)


if __name__ == "__main__":
    sys.exit(main())
