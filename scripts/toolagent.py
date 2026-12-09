#!/usr/bin/env python3
"""Phase C's Level 2 agent (decision 80; notes 33 and 34): a coding agent that works in a repository through a shell,
inside the bubblewrap box (`scripts/bwrap_box.py`), one command a turn. The S cell (`scripts/swesmith.py`) evaluates
it, and the UI app will wrap it.

The protocol is mini-swe-agent v1's text one (`mini-swe-agent`, v1.17.2's `swebench.yaml` and `agents/default.py`),
chosen because a 0.5B-3B model can follow it without native tool calls:
- a reply is a THOUGHT, then exactly one fenced bash block (its action regex);
- the command runs in a fresh subshell in the workspace, in the box (no network, the workspace the only writable
  place), for at most 60 s;
- the output comes back under its return code;
- the episode ends when the agent runs the submit line, whose output after its first line is the patch.
Search, read, edit and the console are all that one tool: grep, sed -n, an edit with sed or a heredoc, python and
pytest. Kept verbatim from v1: the system and instance templates (the working directory is the box's /work, not
/testbed), the observation template with its cut of an output over 10,000 characters to the first and last 5,000,
and the format-error and timeout messages. Changed for a small model's context: 30 model calls, not 250; three
format errors in a row end the episode (v2's rule); and only the last 5 observations are shown whole, earlier ones
reduced to their return code and size (the window of SWE-smith's student agent, `swe-smith`). A request may hold at
most ``CONTEXT`` tokens: an episode whose next one would be longer ends unsubmitted as ``context_limit``, as
mini-swe-agent's does when its model's context is exceeded. The bound is the laptop's, not the model's: a 1.5B model's
31K-token prompt ran the 6 GB card out of memory on its first Level 2 run (2026-11-03), before any episode finished.

Built like `c1_vending`'s driver: the completion source is injected (`codeagent`'s agents, the same model specs as
every other bar, or a scripted one in tests), the episodes run turn by turn across a batch, and every step is
recorded. The FFT memory's recall and remember, which c1 offers as tools, are a later arm here.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bwrap_box as B  # noqa: E402  the box every command runs in

STEPS, KEEP, STRIKES, COMMAND_TIMEOUT, CUT = 30, 5, 3, 60.0, 10_000
CONTEXT = 16_000                                         # tokens a request may hold on the laptop's 6 GB
ACTION = re.compile(r"```bash\s*\n(.*?)\n```", re.DOTALL)
SUBMIT = ("MINI_SWE_AGENT_FINAL_OUTPUT", "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
ENV = {"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1"}

# mini-swe-agent v1.17.2's templates (MIT), verbatim but for the working directory.
SYSTEM = """You are a helpful assistant that can interact multiple times with a computer shell to solve programming tasks.
Your response must contain exactly ONE bash code block with ONE command (or commands connected with && or ||).

Include a THOUGHT section before your command where you explain your reasoning process.
Format your response as shown in <format_example>.

<format_example>
THOUGHT: Your reasoning and analysis here

```bash
your_command_here
```
</format_example>

Failure to follow these rules will cause your response to be rejected."""

INSTANCE = """<pr_description>
Consider the following PR description:
{task}
</pr_description>

<instructions>
# Task Instructions

## Overview
You're a software engineer interacting continuously with a computer by submitting commands.
You'll be helping implement necessary changes to meet requirements in the PR description.
Your task is specifically to make changes to non-test files in the current directory in order to fix the issue described in the PR description in a way that is general and consistent with the codebase.

IMPORTANT: This is an interactive process where you will think and issue ONE command, see its result, then think and issue your next command.

For each response:
1. Include a THOUGHT section explaining your reasoning and what you're trying to accomplish
2. Provide exactly ONE bash command to execute

## Important Boundaries
- MODIFY: Regular source code files in /work (this is the working directory for all your subsequent commands)
- DO NOT MODIFY: Tests, configuration files (pyproject.toml, setup.cfg, etc.)

## Recommended Workflow
1. Analyze the codebase by finding and reading relevant files
2. Create a script to reproduce the issue
3. Edit the source code to resolve the issue
4. Verify your fix works by running your script again
5. Test edge cases to ensure your fix is robust

## Command Execution Rules
You are operating in an environment where
1. You write a single command
2. The system executes that command in a subshell
3. You see the result
4. You write your next command

Each response should include:
1. A **THOUGHT** section where you explain your reasoning and plan
2. A single bash code block with your command

Format your responses like this:

<format_example>
THOUGHT: Here I explain my reasoning process, analysis of the current situation,
and what I'm trying to accomplish with the command below.

```bash
your_command_here
```
</format_example>

Commands must be specified in a single bash code block:

```bash
your_command_here
```

**CRITICAL REQUIREMENTS:**
- Your response SHOULD include a THOUGHT section explaining your reasoning
- Your response MUST include EXACTLY ONE bash code block
- This bash block MUST contain EXACTLY ONE command (or a set of commands connected with && or ||)
- If you include zero or multiple bash blocks, or no command at all, YOUR RESPONSE WILL FAIL
- Do NOT try to run multiple independent commands in separate blocks in one response
- Directory or environment variable changes are not persistent. Every action is executed in a new subshell.
- However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files

Example of a CORRECT response:
<example_response>
THOUGHT: I need to understand the structure of the repository first. Let me check what files are in the current directory to get a better understanding of the codebase.

```bash
ls -la
```
</example_response>

Example of an INCORRECT response:
<example_response>
THOUGHT: I need to examine the codebase and then look at a specific file. I'll run multiple commands to do this.

```bash
ls -la
```

Now I'll read the file:

```bash
cat file.txt
```
</example_response>

If you need to run multiple commands, either:
1. Combine them in one block using && or ||
```bash
command1 && command2 || echo "Error occurred"
```

2. Wait for the first command to complete, see its output, then issue the next command in your following response.

## Environment Details
- You have a full Linux shell environment
- Always use non-interactive flags (-y, -f) for commands
- Avoid interactive tools like vi, nano, or any that require user input
- If a command isn't available, you can install it

## Useful Command Examples

### Create a new file:
```bash
cat <<'EOF' > newfile.py
import numpy as np
hello = "world"
print(hello)
EOF
```

### Edit files with sed:
```bash
# Replace all occurrences
sed -i 's/old_string/new_string/g' filename.py

# Replace only first occurrence
sed -i 's/old_string/new_string/' filename.py

# Replace first occurrence on line 1
sed -i '1s/old_string/new_string/' filename.py

# Replace all occurrences in lines 1-10
sed -i '1,10s/old_string/new_string/g' filename.py
```

### View file content:
```bash
# View specific lines with numbers
nl -ba filename.py | sed -n '10,20p'
```

### Any other command you want to run
```bash
anything
```

## Submission
When you've completed your work (reading, editing, testing), and cannot make further progress
issue exactly the following command:

```bash
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached
```

This command will submit your work.
You cannot continue working (reading, editing, testing) in any way on this task after submitting.
</instructions>"""

FORMAT_ERROR = """Please always provide EXACTLY ONE action in triple backticks, found {n} actions.

Please format your action in triple backticks as shown in <response_example>.

<response_example>
Here are some thoughts about why you want to perform the action.

```bash
<action>
```
</response_example>

If you have completed your assignment, please consult the first message about how to
submit your solution (you will not be able to continue working on this task after that)."""

TIMEOUT = """The last command <command>{command}</command> timed out and has been killed.
The output of the command was:
 <output>
{output}
</output>
Please try another command and make sure to avoid those requiring interactive input."""

LONG = """The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
If you're using grep or find and it produced too much output, you can use a more selective search pattern.
If you really need to see something from the full command's output, you can redirect output to a file and then search in that file."""


def observation(got: dict) -> str:
    """mini-swe-agent v1's action_observation_template: the return code and the output, or past 10,000 characters
    a warning and the output's first and last 5,000."""
    head, size, rc = got["stdout_head"], got["stdout_size"], got["returncode"]
    if size < CUT:
        return f"<returncode>{rc}</returncode>\n<output>\n{head.rstrip()}</output>"
    tail = got["stdout_tail"]
    return (f"<returncode>{rc}</returncode>\n<warning>\n{LONG}\n</warning><output_head>\n{head[:CUT // 2]}\n"
            f"</output_head>\n<elided_chars>\n{size - CUT} characters elided\n</elided_chars>\n<output_tail>\n"
            f"{tail[-CUT // 2:]}\n</output_tail>")


def box_env(extra: dict | None = None, python: str | None = None, tools: bool = False) -> dict:
    """The agent's shell environment in the box: mini-swe-agent's pager settings, the interpreter's bin first on PATH
    (so python and pytest are its venv's: this process's own, or ``python``'s), and whatever the task adds (a
    repository's PYTHONPATH). With ``tools``, the helper commands' folder comes first (wall 2's tools arm)."""
    first = f"{BOX_TOOLS}:" if tools else ""
    return {**ENV, "PATH": f"{first}{Path(python or sys.executable).parent}:/usr/bin:/bin", **(extra or {})}


# Wall 2's tools arm (2026-11-25, the user: "does it have similar file edit tools as you?"): three helper commands,
# bound read-only into the box at /tools and on PATH, Claude Code's Read, Edit and a compact test run in the shell
# (SWE-agent's agent-computer interface, as our own code). In the episodes that run out of room the agent rewrites the
# whole file about seven times and reads about 7,500 tokens of test output (`docs/log/context-use.json`). Off by
# default, so the agent and the shipped app are as they were.
TOOLS = ROOT / "scripts" / "aci"
BOX_TOOLS = "/tools"
TOOLS_SECTION = """## Tools in this box
Three commands are here to save you work and context. Prefer them to rewriting a whole file or reading a whole test
output.

### Read part of a file, with line numbers:
```bash
viewfile solution.py 1 40
```

### Change exact lines (the old text must appear exactly once; the rest of the file is left as it is):
```bash
editfile solution.py <<'EOF'
    return w + h
=======
    return w * h
EOF
```

### Run the tests and see only what failed:
```bash
runtests
```

"""


# Wall 3 ("the agent runs out of room", `docs/plan/conclusions.md`): three model-free levers, each off by default.
# A file written through a heredoc and rewritten later keeps a stub for its body in the view (the context limits are
# the agent's own replies: `docs/log/agent-context-probe-minicpm5.json`); a reply that ran to the length cap with no
# complete action (a write that loops into repeated lines, ~4,096 tokens each, two or three of them in every episode
# the first stub cannot fit) keeps a stub in the view; and a command run again on files exactly as they were the last
# time it ran gets a warning, since its output cannot differ (the step limits are such loops).
HEREDOC = (re.compile(r"(cat\s*>\s*(\S+)\s*<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n)(.*?)(\n\3\s*(?:\n|$))", re.DOTALL),
           re.compile(r"(cat\s*<<-?\s*['\"]?(\w+)['\"]?\s*>\s*(\S+)[^\n]*\n)(.*?)(\n\2\s*(?:\n|$))", re.DOTALL))
REWRITTEN = "<file body omitted: this file was written again later>"
RUNAWAY = "<reply omitted: it ran to the length limit with no complete action>"
REPEATED = ("<warning>\nThis exact command already ran at step {step} on these exact files, so its output is the same "
            "as it was then. Running it again will not change anything: change the code, or do something "
            "else.\n</warning>")

# The harness check of 2026-12-06 (note 55, section H; `docs/plan/harness-green.md`), from the reading of our own
# agent's episodes (`docs/log/sidequest/rollout-classes.json`): three more levers, off by default. Of the 221 failing
# episodes 218 never submitted: 38 had the tests green and were edited again, 7 were green at the last edit. A file
# was written again byte for byte as it was in 166 failing episodes against 27 passing. And a reply with no bash
# block, usually one that ran to the length cap, sat whole in the view.
#   - stop at green: the caller's ``grade`` reads the workspace after each change; when the exercise's own tests pass,
#     the episode submits at once (the patch is the workspace as it is);
#   - refuse a rewrite: a command that is one heredoc write of a file's present content is not run, and is answered in
#     one line;
#   - stub a tool-less reply: a reply with no bash block keeps a stub in the view; the record keeps it whole.
# The rerun of 2026-12-09 (`docs/plan/harness-answer.md`): the model read that one line as "the same error" and
# wrote the file again (94 refusals in 17 episodes, all failed). So with ``answer_rewrite`` a refused rewrite is also
# shown what the exercise's own tests say on the files as they are (the caller's ``tests_say``, `exercism.say_hook`).
TOOLLESS = "<reply omitted: it held no bash block, so nothing ran>"
IDENTICAL = ("<warning>\n{file} already holds exactly this content: writing it again changes nothing, so it was not "
             "run.\nThe files are as they were after your last command. Change the code itself, or run the tests.\n"
             "</warning>")
IDENTICAL_TESTED = ("<warning>\n{file} already holds exactly this content: writing it again changes nothing, so it "
                    "was not run.\nThe exercise's own tests were run on your files as they are. This is what they "
                    "say:\n</warning>\n{tests}")
TESTS_TIMED_OUT = "The exercise's own tests were run on your files as they are, and timed out."


def writes(text: str) -> list[tuple[str, str]]:
    """The files a command (or a reply holding one) writes through a heredoc, each with its body."""
    return ([(m.group(2), m.group(4)) for m in HEREDOC[0].finditer(text)]
            + [(m.group(3), m.group(4)) for m in HEREDOC[1].finditer(text)])


def stub_writes(text: str, files: set[str]) -> str:
    """``text`` with the heredoc body of every write to one of ``files`` replaced by a stub."""
    text = HEREDOC[0].sub(lambda m: m.group(1) + REWRITTEN + m.group(5) if m.group(2) in files else m.group(0), text)
    return HEREDOC[1].sub(lambda m: m.group(1) + REWRITTEN + m.group(5) if m.group(3) in files else m.group(0), text)


def files_state(ws: Path) -> str:
    """The workspace's files as one hash (git's own directory left out): equal states run a command to equal output."""
    import hashlib

    h = hashlib.sha256()
    for p in sorted(ws.rglob("*")):
        if p.is_file() and ".git" not in p.relative_to(ws).parts:
            h.update(str(p.relative_to(ws)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


class Episode:
    """One task in one workspace, as mini-swe-agent's DefaultAgent runs it, step by step: ``view`` is the
    conversation the model answers, ``take`` handles its reply. ``record`` holds every step and how it ended
    (submitted, format_errors, step_limit) with the submitted patch. ``compact``, ``stub_runaways`` and ``nudge`` are
    wall 3's levers (above), off by default; ``stop_at_green`` with the caller's ``grade``, ``refuse_rewrite`` and
    ``stub_toolless`` are the harness check's (above), off by default too; ``answer_rewrite`` with the caller's
    ``tests_say`` is its rerun's: it needs ``refuse_rewrite``, and shows a refused rewrite what the tests say. ``python``
    is the interpreter the agent's commands run in the box, a
    library set's own venv (a staleness tier's box, `codemem_box`); by default this process's."""

    def __init__(self, task: str, ws: Path, *, env: dict | None = None, steps: int = STEPS, keep: int = KEEP,
                 constrain: bool = False, compact: bool = False, nudge: bool = False,
                 stub_runaways: bool = False, stop_at_green: bool = False, grade=None, refuse_rewrite: bool = False,
                 stub_toolless: bool = False, python: str | None = None, tools: bool = False,
                 answer_rewrite: bool = False, tests_say=None) -> None:
        if python and Path(python).absolute().is_relative_to("/tmp"):
            # the box mounts its own empty /tmp over the host's, so such a venv would be missing inside, silently
            raise ValueError(f"{python}: an interpreter under /tmp is hidden by the box's own /tmp")
        if answer_rewrite and not (refuse_rewrite and tests_say is not None):
            # an answered rewrite is a refused one: without the refusal and the tests there is nothing to answer
            raise ValueError("answer_rewrite needs refuse_rewrite and the caller's tests_say")
        self.ws, self.env, self.steps, self.keep = ws, box_env(env, python, tools), steps, keep
        self.constrain, self.python, self.tools = constrain, python, tools
        self.ro_binds = ((TOOLS, BOX_TOOLS),) if tools else ()
        self.compact, self.nudge, self.stub_runaways, self.ran = compact, nudge, stub_runaways, {}
        # the harness check's levers (above): ``grade`` is the caller's, `graded(workspace) -> bool`
        self.stop_at_green, self.grade = stop_at_green, grade
        self.refuse_rewrite, self.stub_toolless = refuse_rewrite, stub_toolless
        self.answer_rewrite, self.tests_say = answer_rewrite, tests_say
        self.green = {"stops": 0, "checks": 0, "errors": 0}      # their counts, kept out of the record
        self.answer_errors = 0                                  # the rerun's: answers that could not be made or shown
        instance = INSTANCE.format(task=task)
        if tools:
            instance = instance.replace("## Submission", TOOLS_SECTION + "## Submission", 1)
        self.messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instance}]
        self.strikes, self.finished = 0, False
        self.record = {"steps": [], "status": None, "patch": None, "calls": 0, "format_errors": 0, "timeouts": 0}

    def view(self) -> list[dict]:
        """Every message, but only the last ``keep`` observations whole; an earlier one shows its return code and how
        long it was. With ``compact``, a reply's heredoc write of a file that a later action writes again keeps a stub
        for its body; with ``stub_runaways``, a reply that ran to the length cap with no complete action is a stub."""
        seen = [i for i, m in enumerate(self.messages) if "size" in m]
        old = set(seen[:-self.keep]) if len(seen) > self.keep else set()
        out = [{"role": m["role"], "content": (f"<returncode>{m['returncode']}</returncode>\n<output omitted: "
                                               f"{m['size']} characters>") if i in old else
                RUNAWAY if m.get("runaway") else TOOLLESS if m.get("toolless") else m["content"]}
               for i, m in enumerate(self.messages)]
        if self.compact:
            last = {}
            for i, m in enumerate(self.messages):
                if m.get("ran"):                   # a write that ran; a format error's block never did
                    last.update((f, i) for f, _ in writes(m["content"]))
            for i, m in enumerate(out):
                if m["role"] == "assistant":
                    later = {f for f, _ in writes(m["content"]) if last.get(f, -1) > i}
                    if later:
                        m["content"] = stub_writes(m["content"], later)
        return out

    def finish(self, status: str) -> None:
        self.finished, self.record["status"] = True, status

    def take(self, reply: str, cut: bool = False, stopped: bool = False) -> None:
        """One reply: its one action run, or a format error. With ``constrain`` (the constrained-action arm,
        `phase-c-agentic-coder.md`), the reply is first cut just after its first complete bash block, and the cut
        reply is the one the conversation keeps. Under greedy decoding that is exactly what a stop at the block's
        closing fence gives (`ActionStop`, which says so with ``stopped``), since no token before it depends on what
        follows. A reply with no block is left as it is."""
        self.record["calls"] += 1
        dropped = 0
        if self.constrain:
            first = ACTION.search(reply)
            if first and first.end() < len(reply):
                dropped, reply = len(reply) - first.end(), reply[:first.end()]
        self.messages.append({"role": "assistant", "content": reply})
        actions = ACTION.findall(reply)
        step = {"reply": reply, "cut": cut}
        if dropped:
            step["dropped_chars"] = dropped
        if stopped:
            step["stopped_at_action"] = True
        if len(actions) != 1:
            if cut and self.stub_runaways:     # ran to the cap with nothing to run: the view keeps a stub, the record all
                self.messages[-1]["runaway"] = True
            if self.stub_toolless and not actions:   # a reply with no action at all: the view keeps a stub, the record all
                self.messages[-1]["toolless"] = True
                step["toolless_stub"] = True
            self.strikes += 1
            self.record["format_errors"] += 1
            step["format_error"] = len(actions)
            self.messages.append({"role": "user", "content": FORMAT_ERROR.format(n=len(actions))})
            if self.strikes >= STRIKES:
                self.finish("format_errors")
        else:
            self.strikes = 0
            if self.compact:
                self.messages[-1]["ran"] = True
            command = actions[0].strip()
            watching = self.stop_at_green and self.grade is not None
            state = files_state(self.ws) if watching else None
            before = (command, state if watching else files_state(self.ws)) if self.nudge else None
            same = self.identical_write(command) if self.refuse_rewrite else None
            if same:
                # the one write would change nothing: it is not run, and the model is told so in a line, or with
                # ``answer_rewrite`` told so and shown what the tests say on the files as they are. The file's hash
                # is kept, so that a reading can check the body it was refused for against it
                step.update(command=command, identical_rewrite=same[0], identical_sha256=same[1], returncode=None,
                            status="not run", size=0)
                answer = self.the_tests_say(step) if self.answer_rewrite else None
                self.messages.append({"role": "user", "content": IDENTICAL.format(file=same[0]) if answer is None
                                      else IDENTICAL_TESTED.format(file=same[0], tests=answer)})
            else:
                self.run_command(command, step, before, state)
            if before is not None:
                self.ran.setdefault(before, self.record["calls"])
        self.record["steps"].append(step)
        if not self.finished and self.record["calls"] >= self.steps:
            self.finish("step_limit")

    def run_command(self, command: str, step: dict, before, state: str | None) -> None:
        """A reply's one action in the box, and what the model is told: a timeout, the submit, the green stop (``state``
        is the workspace before the command when the green lever watches, else None), or the observation."""
        got = B.run_in_box(self.ws, ["bash", "-c", command], timeout=COMMAND_TIMEOUT, merge=True, env=self.env,
                           python=self.python, ro_binds=self.ro_binds)
        step.update(command=command, returncode=got["returncode"], status=got["status"], size=got["stdout_size"])
        first = got["stdout_head"].lstrip().splitlines()[:1]
        if got["status"] == "timeout":
            self.record["timeouts"] += 1
            self.messages.append({"role": "user", "content": TIMEOUT.format(command=command,
                                                                             output=got["stdout_tail"][-2000:])})
        elif first and first[0].strip() in SUBMIT:
            self.record["patch"] = staged_diff(self.ws)
            self.finish("submitted")
        elif state is not None and files_state(self.ws) != state and self.check_green():
            # the files changed, and the exercise's own tests pass on them as they are: submitted at once
            step["stopped_green"] = True
            subprocess.run(["git", "-C", str(self.ws), "add", "-A"], capture_output=True)
            self.record["patch"] = staged_diff(self.ws)
            self.finish("submitted")
        else:
            content = observation(got)
            if before is not None and before in self.ran:      # the same command on the same files: a loop
                step["repeat_of"] = self.ran[before]
                content += "\n" + REPEATED.format(step=self.ran[before])
            self.messages.append({"role": "user", "content": content, "returncode": got["returncode"],
                                  "size": got["stdout_size"]})

    def identical_write(self, command: str) -> tuple[str, str] | None:
        """The file a command writes again byte for byte as it already is, with the hash of that content, when the
        command is that one heredoc write and nothing else; else None. An append, a tab-indented heredoc (whose tabs
        bash strips), and a write with any other command beside it are left to run."""
        import hashlib

        found = writes(command)
        if len(found) != 1 or HEREDOC[0].sub("", HEREDOC[1].sub("", command)).strip():
            return None
        file, body = found[0]
        path = self.ws / file
        try:
            if not path.is_file():
                return None
            content = path.read_bytes().rstrip(b"\n")
        except OSError:
            return None
        if content != body.encode().rstrip(b"\n"):
            return None
        return file, hashlib.sha256(content).hexdigest()

    def the_tests_say(self, step: dict) -> str | None:
        """With ``answer_rewrite``: the caller's ``tests_say`` on the workspace as it is, in the observation's own form
        (a run as the box reports it: ``status``, ``returncode``, ``stdout_head``, ``stdout_size``, ``stdout_tail``).
        What the tests said is kept in the step by status, return code and size. A say that cannot run, or cannot be
        shown, is counted, kept in the step as an error, and the rewrite is answered in the one line."""
        try:
            got = dict(self.tests_say(self.ws))
            said = TESTS_TIMED_OUT if got.get("status") == "timeout" else observation(got)
        except Exception:
            self.answer_errors += 1
            step["identical_answer"] = {"status": "error"}
            return None
        step["identical_answer"] = {k: got.get(k) for k in ("status", "returncode", "stdout_size")}
        return said

    def check_green(self) -> bool:
        """``grade`` on the workspace as it is: the exercise's own tests, on a copy the caller makes. A grade that
        cannot be run reads as not green, and is counted."""
        self.green["checks"] += 1
        try:
            ok = bool(self.grade(self.ws))
        except Exception:
            self.green["errors"] += 1
            return False
        self.green["stops"] += int(ok)
        return ok

    def lever_counts(self) -> dict:
        """What the harness check's levers did in this episode; nothing when none was on. ``identical_answered`` and
        ``answer_errors`` are the rerun's (``answer_rewrite``), and are kept only when it was on."""
        if not (self.stop_at_green or self.refuse_rewrite or self.stub_toolless or self.answer_rewrite):
            return {}
        out = {"green_stops": self.green["stops"], "green_checks": self.green["checks"],
               "green_errors": self.green["errors"],
               "identical_rewrites": sum(1 for s in self.record["steps"] if s.get("identical_rewrite")),
               "toolless_stubs": sum(1 for s in self.record["steps"] if s.get("toolless_stub"))}
        if self.answer_rewrite:
            out["identical_answered"] = sum(1 for s in self.record["steps"]
                                            if s.get("identical_answer") and s["identical_answer"].get("status") != "error")
            out["answer_errors"] = self.answer_errors
        return out


def staged_diff(ws: Path) -> str:
    """The patch an episode submitted: what the submit line staged, read on the host in full (the box's output is
    capped), as `git diff --cached` would print it."""
    return subprocess.run(["git", "-C", str(ws), "diff", "--cached"], capture_output=True, text=True).stdout


def prompt_tokens(agent):
    """A request's length in the agent's own tokens: each message's content plus a few for the template's markers. A
    scripted agent has no tokenizer, so its words are counted instead."""
    tok = getattr(getattr(agent, "model", None), "tok", None) or getattr(getattr(agent, "run", None), "tok", None)
    if tok is None:
        return lambda msgs: sum(len(m["content"].split()) + 8 for m in msgs)
    return lambda msgs: sum(len(tok(m["content"], add_special_tokens=False)["input_ids"]) + 8 for m in msgs)


def run_episodes(episodes: list[Episode], agent, *, guard=None, context: int | None = None) -> None:
    """The episodes turn by turn, the live ones' requests batched (`codeagent`'s agents take a list); each ends on
    its own, or as ``context_limit`` when its next request would hold more than ``context`` tokens. Each step's record
    keeps the tokens of the message that answered it (``obs_tokens``, the content's alone): the record holds an
    observation's size, not its text, and the context probe's estimate from characters undercounted dense test output
    by up to 1,029 tokens on the runtime's cell (`agent-context-probe-minicpm5-gguf.json`, its margin control)."""
    context = CONTEXT if context is None else context
    count = prompt_tokens(agent)
    live = [e for e in episodes if not e.finished]
    while live:
        if guard is not None:
            guard.check()
        for e in live:
            if count(e.view()) > context:
                e.finish("context_limit")
        live = [e for e in live if not e.finished]
        if not live:
            break
        replies = agent.reply([{"messages": e.view(), "turn": 1} for e in live], seed=0)
        cuts = getattr(agent, "cuts", None) or [False] * len(replies)
        stops = getattr(agent, "stopped", None) or [False] * len(replies)
        for e, reply, cut, stopped in zip(live, replies, cuts, stops):
            before = len(e.messages)
            e.take(reply, cut, stopped)
            answer = [m for m in e.messages[before:] if m["role"] == "user"]
            if answer:
                e.record["steps"][-1]["obs_tokens"] = count(answer) - 8 * len(answer)
        live = [e for e in live if not e.finished]


class FirstAction:
    """Where a reply's first complete bash block ends, read as the reply is decoded (``push`` its new token ids): the
    constrained-action arm's stop. The whole reply is decoded only when the newest tokens hold a backtick, since the
    token that completes a block's closing fence holds its last one. Pure, with the decode passed in, so the rule is
    tested on a model's own tokenizer without torch."""

    def __init__(self, decode) -> None:
        self.decode, self.ids, self.done = decode, [], False

    def push(self, ids: list[int]) -> bool:
        """Take the reply's next ids. True once it holds a complete block, and on every call after that."""
        if not self.done and ids:
            self.ids += ids
            if "`" in self.decode(self.ids[-(len(ids) + 1):]) and ACTION.search(self.decode(self.ids)):
                self.done = True
        return self.done


def _action_criteria(width: int, ends: set[int], decode):
    """``(criterion, list)``: a `FirstAction` per row as a transformers stopping criterion for one ``generate`` call,
    built as `jepa.mind.bridge._loop_criteria` builds the loop stop. Each call reads only the tokens generated since
    the last one, a row only until it ends on a stop id (or the padding after one), and ``criterion.fired`` holds the
    rows it stopped. Imported here, so this module imports neither torch nor transformers."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class ActionCriteria(StoppingCriteria):
        def __init__(self) -> None:
            self.watches: list[FirstAction] = []
            self.ended: list[bool] = []
            self.fired: set[int] = set()
            self.read = 0
            self.flags = None

        def __call__(self, input_ids, scores, **kwargs):
            if self.flags is None:
                rows = int(input_ids.shape[0])
                self.watches, self.ended = [FirstAction(decode) for _ in range(rows)], [False] * rows
                self.flags = torch.zeros(rows, dtype=torch.bool, device=input_ids.device)
            new = input_ids[:, width + self.read:].tolist()
            self.read = int(input_ids.shape[1]) - width
            for r, ids in enumerate(new):
                if self.ended[r]:
                    continue
                if any(t in ends for t in ids):
                    self.ended[r] = True
                elif self.watches[r].push(ids):
                    self.ended[r] = True
                    self.fired.add(r)
                    self.flags[r] = True
            return self.flags

    criterion = ActionCriteria()
    return criterion, StoppingCriteriaList([criterion])


class ActionStop:
    """The constrained-action arm with a stop: a `codeagent.Chat` whose replies end where their first complete bash
    block does. Under greedy decoding the tokens before the stop are the ones the unstopped reply begins with, so the
    reply `Episode.take` keeps is the same, and the tail it would drop is never decoded. Without the stop each of an
    episode's 30 calls could decode to the 4,096-token cap, since a cut reply no longer fills the context that ends
    the cell's long episodes. The stop is put on the model's ``generate`` for each call and taken off after, so
    `codeagent` (Level 1's certified code) does not change. ``cuts`` says which replies ran out of tokens, and
    ``stopped`` which ones the stop ended."""

    def __init__(self, agent) -> None:
        self.agent, self.cuts, self.stopped = agent, [], []

    def reply(self, items: list[dict], *, seed: int) -> list[str]:
        lm, tok = self.agent.model.lm, self.agent.model.tok
        own, plain, calls = "generate" in vars(lm), lm.generate, []

        def generate(**kw):
            criterion, stop = _action_criteria(int(kw["input_ids"].shape[1]),
                                               set(kw["eos_token_id"]) | {kw["pad_token_id"]},
                                               lambda ids: tok.decode(ids, skip_special_tokens=True))
            got = plain(**kw, stopping_criteria=stop)
            calls.append((int(kw["input_ids"].shape[0]), criterion.fired))
            return got

        lm.generate = generate
        try:
            out = self.agent.reply(items, seed=seed)
        finally:
            if own:
                lm.generate = plain
            else:
                del lm.generate
        self.stopped = [r in fired for rows, fired in calls for r in range(rows)]
        self.cuts = [cut and not stopped for cut, stopped in zip(self.agent.cuts, self.stopped)]
        return out
