#!/usr/bin/env python3
"""Phase C's Level 1 (decision 80, `docs/plan/phase-c-agentic-coder.md`; research note 33): RLEF's protocol on
HumanEval+ and MBPP+, with the controls that let a multi-turn gain be read at all.

The episode. Turn 1 is the bar's own greedy answer, read from its replies file (`codegen.py`, or `a64_coderun --mode
generate` for our looped model), so T1 is the bar's pass@1. After a failure on the visible tests come up to two more
attempts, each made after seeing the result, and the episode stops on the first visible pass: RLEF's 1@3 (`rlef`,
its §2.1). The answer submitted is that attempt, else the last attempt with code. The later turns are drawn at
temperature 0.7, top-p 0.8, top-k 20: the Qwen family's recommended decoding without thinking (every model compared
here is a Qwen). RLEF reads at 0.2, where a draw after a greedy first turn mostly repeats it, which would leave
resampling a weak control.

The tests. The visible tests are EvalPlus's base inputs, under the scorer's own verdict (`codebars.visible_tests`,
10 s a run). The submitted answer is scored twice: standard, every input as the bar scores it, and disjoint, on the
plus inputs that are not base inputs (`codebars.disjoint_inputs`), so nothing the feedback showed is scored. Mbpp/793
has no plus inputs, and the disjoint reading leaves it out.

The feedback is RLEF's HumanEval+ template (its appendix C.4) with each failing call's values, at most three:

    Your code failed some test cases:
    - Failure: `halve([2, 4])`:
    `expected [1.0, 2.0], got [2, 4]`
    1 of 2 tests passed.
    Give it another try.

Code that does not load is shown by its own failing line (line numbers count the model's code, not HumanEval+'s
prompt before it), and a timeout as "Execution took too long."

The arms:
- T1, the floor: turn 1.
- MT, the measured arm: repairs with the true feedback.
- RS, the same-budget baseline: fresh answers to the first prompt, the same stop. RS draws both fresh answers on
  every task T1 fails, visibly or hidden, so that ORA can be read from them.
- PL, the placebo: MT's loop with another task's failures as the feedback, shown under this task's function name.
  Its stop still reads this task's own tests, so PL differs from MT only in what the feedback says.
- SELF, no oracle: on every task the model is asked to check its own code and reply with it unchanged or corrected;
  it stops when the code comes back unchanged and submits the last answer with code.
- ORA, the ceiling: pass@3 over RS's three answers, picked by the hidden tests.

The reading, fixed on 2026-10-27 before any agentic run (decision 80):
- per set and pooled, standard and disjoint: each arm's pass rate with a 95% bootstrap interval and its n; exact
  paired McNemar of MT against T1, RS and PL, of RS and SELF against T1, and of ORA against MT;
- **uses feedback** when, on the pooled disjoint score, MT is above both RS and PL with paired p < 0.05 each in its
  favour. The standard score is reported beside it and cannot carry the claim, since MT alone saw the base inputs'
  expected values;
- the gain MT - T1 and the share of the ceiling it reaches, (MT - T1) / (ORA - T1);
- a run with a task missing from any arm is refused. SELF, which the claim does not use and which costs the most (it
  runs on every task), runs last and may be absent;
- the claim is not read from a --limit smoke, nor unless the mutant checks passed on this very code: the run's
  header, the mutant artefact and the code at reading time must share one `code_fingerprint`.

The mutant checks (`--mode mutants`, `docs/log/codeagent-mutants.json`) put scripted agents through the same loop,
sandbox and scorer, with no model, from an empty work directory every time:
- canonical, every later turn the canonical solution: MT, RS and PL must pass every task whose T1 failed the visible
  tests, SELF and ORA every task (each where the canonical solution passes its own score), on both scores;
- echo, every turn the last answer again: every arm must equal T1 on every task;
- reader, the canonical solution only when the feedback is this task's own result: MT must pass where canonical's
  did, while PL, RS and SELF stay at T1. It stands in for note 33's "a model strong enough to use feedback";
- late, the canonical solution and then broken code: RS must submit its first visible pass, not its last answer;
- and, read off every agent's episodes, no arm is shown what it should not be (RS nothing past the first prompt,
  SELF only its prompt, PL no failure of its own task), and no disjoint input is a base input.

    python3 scripts/codeagent.py --mode mutants --t1 docs/log/a64-qwen25-05-replies.jsonl      # CPU
    .venv/bin/python scripts/codeagent.py --mode run --model hf:Qwen/Qwen2.5-0.5B-Instruct \
        --t1 docs/log/a64-qwen25-05-replies.jsonl --work docs/log/codeagent/qwen25-0.5b --device cuda
    python3 scripts/codeagent.py --mode score --work docs/log/codeagent/qwen25-0.5b
    python3 scripts/codeagent.py --mode read --work docs/log/codeagent/qwen25-0.5b --json docs/log/codeagent-qwen25-0.5b.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a55_simple as S1  # noqa: E402  the checkpoint, the thermal guards
import bench_general as BG  # noqa: E402  the exact paired test
import bench_product as P  # noqa: E402  the code extraction
import codebars as CB  # noqa: E402  the task sets, the visible tests and the scorer
import codegen as G  # noqa: E402  the bar's own prompt and models

ARMS = ("mt", "rs", "pl", "self")            # the arms that generate; T1 and ORA are read from them
READ = ("T1", "MT", "RS", "PL", "SELF", "ORA")
SCOPES = ("standard", "disjoint")
ATTEMPTS, CAP, VISIBLE_TIMEOUT = 3, 3, 10.0
DECODING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
CHUNK = 16                                   # tasks an arm runs together, turn by turn, before writing them
SELF_PROMPT = ("Check your code for bugs, and for inputs the problem allows that it would get wrong. If it is "
               "correct, reply with it unchanged; if not, reply with a corrected version.")
SCRIPTED = ("echo", "canonical", "reader", "late")
MUTANTS = "docs/log/codeagent-mutants.json"
ALPHA = 0.05


def say(message: str) -> None:
    print(f"[codeagent] {message}", flush=True)


def sha(code: str | None) -> str | None:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16] if code is not None else None


def jsonl(path: Path) -> list[dict]:
    """One JSON object a line, split on newlines alone: a model's text, written unescaped, can hold U+0085 or U+2028,
    which ``str.splitlines`` also breaks on (2026-11-04)."""
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()] if path.exists() else []


def tasks_of(sets: list[str], limit: int = 0) -> list[dict]:
    """Every task of ``sets`` in its release's order (the first ``limit`` of each with --limit), with its set."""
    out = []
    for name in sets:
        rows = CB.load(name)
        out += [{"set": name, "task": t} for t in (rows[:limit] if limit else rows)]
    return out


def spec_matches(spec: str, nf4: bool, row: dict) -> bool:
    """Whether a replies file's row is ``spec``'s own answer, by the fields codegen and a64_coderun write."""
    if spec.startswith("scripted:"):
        return True
    if spec == "shipped-nothink":
        return row.get("checkpoint") == S1.CHECKPOINT and row.get("thinking") == "off" and not row.get("model")
    if spec.startswith("hf:") and len(spec) > 3:
        return row.get("model") == spec[3:] and bool(row.get("nf4")) == nf4 and row.get("thinking") == "off"
    m = re.fullmatch(r"looped:(.+)@(\d+)", spec)
    if m:                         # `run` also holds the rows to the loaded checkpoint's step, base and training mode
        return row.get("loops") == int(m.group(2)) and row.get("work", m.group(1)) == m.group(1)
    raise SystemExit(f"--model is shipped-nothink, hf:<id>, looped:<run>@<k> or scripted:<{'|'.join(SCRIPTED)}>, "
                     f"got {spec!r}")


def turn_one(path: Path, spec: str, nf4: bool, todo: list[dict]) -> dict[str, str]:
    """Turn 1 for every task: the model's own bar replies, every task answered, or a refusal."""
    rows = jsonl(path)
    if not rows:
        raise SystemExit(f"{path}: no replies")
    bad = [r["task_id"] for r in rows if not spec_matches(spec, nf4, r)]
    if bad:
        raise SystemExit(f"{path}: {len(bad)} replies (the first {bad[0]}) are not {spec}'s own")
    replies = {r["task_id"]: r["reply"] for r in rows}
    missing = [c["task"]["task_id"] for c in todo if c["task"]["task_id"] not in replies]
    if missing:
        raise SystemExit(f"{path} has no turn 1 for {len(missing)} tasks (the first {missing[0]}): complete it with "
                         "codegen --resume")
    return replies


def first_prompt(task: dict) -> str:
    return G.INSTRUCTION.format(prompt=task["prompt"].strip())


def render(entry: str, vis: dict) -> str:
    """What the model is told after a failed attempt: RLEF's HumanEval+ feedback (its appendix C.4), each failing call
    with its values."""
    if vis["status"] == "no-code":
        return "Your reply has no Python code. Give it another try."
    head, tail = "Your code failed some test cases:", "Give it another try."
    if vis["status"] == "timeout":
        return f"{head}\n- Failure: the tests:\nExecution took too long.\n{tail}"
    if not vis["tested"]:
        trace = "\n".join(vis["error"].strip().splitlines()[-8:])
        return f"{head}\n- Failure: your code did not run:\n{trace}\n{tail}"
    return "\n".join([head, *blocks(entry, vis), f"{vis['tested'] - vis['failed']} of {vis['tested']} tests passed.",
                      tail])


def blocks(entry: str, vis: dict) -> list[str]:
    """Each failing call as the feedback shows it: the call, then its expected and actual values."""
    out = []
    for f in vis.get("failures") or []:
        got = f["got"] if f["got"].startswith("raised ") else f"got {f['got']}"
        out.append(f"- Failure: `{entry}({f['args']})`:\n`expected {f['expected']}, {got}`")
    return out


def same_code(a: str | None, b: str | None) -> bool:
    """Whether two answers are one program, layout and comments aside."""
    if a is None or b is None:
        return a is b
    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return a.strip() == b.strip()


class Visible:
    """The visible tests, run once for each (task, code): a model often repeats itself, and every scripted agent
    does."""

    def __init__(self, run=None) -> None:
        self.run, self.known = run, {}

    def __call__(self, c: dict, code: str | None) -> dict:
        key = (c["task"]["task_id"], sha(code))
        if key not in self.known:
            self.known[key] = CB.visible_tests(c["task"], c["set"], code, cap=CAP, timeout=VISIBLE_TIMEOUT,
                                               run=self.run)
        return self.known[key]


class Scores:
    """Standard and disjoint scores by (task, code, scope), kept in a JSONL, so that a resumed or repeated run never
    scores one program twice. A task with no disjoint inputs has no disjoint score (None)."""

    def __init__(self, path: Path, run=None) -> None:
        self.path, self.run = path, run
        self.known = {(r["task_id"], r["sha"], r["scope"]): r["correct"] for r in jsonl(path)}

    def get(self, c: dict, code: str | None, scope: str, *, compute: bool = True) -> int | None:
        task = c["task"]
        key = (task["task_id"], sha(code), scope)
        if key in self.known:
            return self.known[key]
        if scope == "disjoint" and not CB.disjoint_inputs(task):
            return None
        if not compute:
            raise SystemExit(f"{task['task_id']}: a {scope} score is missing; run --mode score first")
        inputs = CB.disjoint_inputs(task) if scope == "disjoint" else None
        correct = CB.score(task, c["set"], code, inputs=inputs, run=self.run)["correct"]
        self.known[key] = correct
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"task_id": task["task_id"], "sha": key[1], "scope": scope, "correct": correct}) + "\n")
        return correct


class Scripted:
    """The mutant checks' agents, with no model. ``echo`` repeats the last answer (turn 1's, for a fresh answer);
    ``canonical`` gives the canonical solution; ``reader`` gives it only when the last message is this task's own
    test result, and echoes otherwise; ``late`` gives it on the first later turn and broken code on the second, so a
    submission that took the last answer over the first visible pass would show."""

    def __init__(self, kind: str) -> None:
        if kind not in SCRIPTED:
            raise SystemExit(f"scripted agents are {', '.join(SCRIPTED)}, got {kind!r}")
        self.kind = kind

    def reply(self, items: list[dict], *, seed: int) -> list[str]:
        out = []
        for it in items:
            last = next((m["content"] for m in reversed(it["messages"]) if m["role"] == "assistant"), it["t1_reply"])
            canon = "```python\n" + CB.reference(it["task"], it["set"]) + "\n```"
            own = it["messages"][-1]["content"] == it["truth"]
            late = canon if it["turn"] == 1 else "```python\ndef broken(:\n    pass\n```"
            out.append({"echo": last, "canonical": canon, "reader": canon if own else last, "late": late}[self.kind])
        return out


class Chat:
    """A chat model's later turns: each conversation through the model's own template with thinking off, batched
    left-padded and drawn at ``decoding`` (greedy when None), stopped where the bridge stops
    (`bench_product.base_generate`). Anything else the model's generation config sets (a repetition penalty) applies
    as it did to turn 1. With ``plain``, decoding is what an OpenAI-compatible server does for a request that sets
    only the temperature, as aider's benchmark sent it (`scripts/exercism.py`): no repetition penalty, and every
    end-of-text id in the model's config stops it. ``cuts`` says which of the last call's replies ran out of
    tokens."""

    def __init__(self, model, *, batch: int, max_new_tokens: int = G.MAX_NEW_TOKENS, decoding=DECODING,
                 plain: bool = False) -> None:
        self.model, self.batch, self.max_new_tokens, self.decoding = model, batch, max_new_tokens, decoding
        self.plain, self.cuts = plain, []

    def reply(self, items: list[dict], *, seed: int) -> list[str]:
        import torch

        from jepa.mind.bridge import CUT_STOP, cut_reason, stop_ids

        tok, lm = self.model.tok, self.model.lm
        stops = stop_ids(tok)
        extra = {}
        if self.plain:
            eos = lm.generation_config.eos_token_id
            stops = sorted(set(stops) | set(eos if isinstance(eos, list) else [] if eos is None else [eos]))
            extra = {"repetition_penalty": 1.0}
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        out, self.cuts = [], []
        for i in range(0, len(items), self.batch):
            texts = [tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for it in items[i:i + self.batch]]
            was = tok.padding_side
            tok.padding_side = "left"
            try:
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            finally:
                tok.padding_side = was
            width = enc["input_ids"].shape[1]
            torch.manual_seed(seed + i)
            draw = {"do_sample": True, **self.decoding} if self.decoding else {"do_sample": False}
            with torch.inference_mode(), self.model.adapters_off():
                got = lm.generate(**enc, max_new_tokens=self.max_new_tokens, **draw, **extra, eos_token_id=stops,
                                  pad_token_id=pad)
            rows = got[:, width:].tolist()
            out += [tok.decode(row, skip_special_tokens=True).strip() for row in rows]
            self.cuts += [cut_reason(row, set(stops) | {pad}, self.max_new_tokens) != CUT_STOP for row in rows]
        return out


class Looped:
    """Our looped model's later turns, one conversation at a time (`a64_coderun.generate`), each drawn at ``decoding``
    from a seed of its own, or greedy when None."""

    def __init__(self, run, loops: int, device: str, *, max_new_tokens: int = G.MAX_NEW_TOKENS,
                 decoding=DECODING, plain: bool = False) -> None:
        self.run, self.loops, self.device, self.max_new_tokens = run, loops, device, max_new_tokens
        self.decoding, self.plain, self.cuts = decoding, plain, []

    def reply(self, items: list[dict], *, seed: int) -> list[str]:
        import torch

        import a64_coderun as K

        tok, out, self.cuts = self.run.tok, [], []
        stops = set(self.run.stops)
        if self.plain:                      # the looped decoder has no penalty; the config's end-of-text ids stop it
            eos = self.run.model.lm.generation_config.eos_token_id
            stops |= set(eos if isinstance(eos, list) else [] if eos is None else [eos])
        for i, it in enumerate(items):
            text = tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device=self.device)
            draw = (self.decoding["temperature"], self.decoding["top_p"], self.decoding["top_k"],
                    torch.Generator(device=self.device).manual_seed(seed + i)) if self.decoding else None
            got = K.generate(self.run.model, ids, self.loops, max_new=self.max_new_tokens, stops=stops, sample=draw)
            out.append(tok.decode(got, skip_special_tokens=True).strip())
            self.cuts.append(not got or got[-1] not in stops)
        return out


def prepare(todo: list[dict], replies: dict[str, str], path: Path, visible: Visible, scores: Scores) -> dict:
    """T1's row for every task: its code, its visible tests and its standard score, on which RS's draws hang."""
    have = {r["task_id"]: r for r in jsonl(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for c in todo:
            tid = c["task"]["task_id"]
            if tid in have:
                continue
            code = P.extract_code(replies[tid], c["task"]["entry_point"])
            row = {"task_id": tid, "set": c["set"], "code": code, "visible": visible(c, code),
                   "standard": scores.get(c, code, "standard")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            have[tid] = row
    return have


def placebo_sources(todo: list[dict], t1: dict, seed: int) -> dict[str, str]:
    """PL's source for every task whose T1 failed the visible tests: another task of its set whose T1 failed with
    values, along a seeded cycle, so that no task is its own."""
    out = {}
    for k, name in enumerate(sorted({c["set"] for c in todo})):
        ids = [c["task"]["task_id"] for c in todo if c["set"] == name]
        pool = [t for t in ids if t1[t]["visible"]["failures"]]
        failing = [t for t in ids if not t1[t]["visible"]["passed"]]
        if not failing:
            continue
        if len(pool) < 2:
            raise SystemExit(f"{name}: PL needs two tasks whose T1 failed with values, and has {len(pool)}")
        order = [pool[i] for i in np.random.default_rng([seed, k]).permutation(len(pool))]
        nxt = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}
        rest = [t for t in failing if t not in nxt]
        out.update({t: nxt[t] for t in failing if t in nxt})
        out.update({t: order[j % len(order)] for j, t in enumerate(rest)})
    return out


def wants(arm: str, ep: dict, t1row: dict) -> bool:
    """Whether an episode makes another attempt: MT and PL after a visible failure; RS on every task T1 fails,
    visibly or hidden (both fresh answers, for ORA); SELF after its first answer and after any answer that changed the
    code."""
    att = ep["attempts"]
    if len(att) >= ATTEMPTS:
        return False
    if arm in ("mt", "pl"):
        return not att[-1]["visible"]["passed"]
    if arm == "rs":                     # whenever MT or PL would repair, and wherever ORA has something to gain
        return not (t1row["standard"] and t1row["visible"]["passed"])
    return len(att) == 1 or (att[-1]["code"] is not None and not same_code(att[-1]["code"], att[-2]["code"]))


def submitted(arm: str, attempts: list[dict]) -> int | None:
    """The attempt an episode submits: the first that passed the visible tests, else the last with code. SELF, which
    never sees a test, submits its last with code."""
    if arm != "self":
        for i, a in enumerate(attempts):
            if a["visible"]["passed"]:
                return i
    return next((i for i in range(len(attempts) - 1, -1, -1) if attempts[i]["code"] is not None), None)


def run_arm(arm: str, todo: list[dict], agent, *, t1: dict, replies: dict, sources: dict, visible: Visible,
            path: Path, seed: int, done: set = frozenset(), guard=None) -> None:
    """One arm's episodes, CHUNK tasks at a time, turn by turn across the chunk; each chunk is written once done. The
    chunks are cut from the whole task list, so a resumed run meets the same chunks and draws the same seeds."""
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for c0 in range(0, len(todo), CHUNK):
            chunk = [c for c in todo[c0:c0 + CHUNK] if c["task"]["task_id"] not in done]
            if not chunk:
                continue
            if guard is not None:
                guard.check()
            eps = [{"task_id": c["task"]["task_id"], "set": c["set"], "arm": arm, "seeds": [],
                    "partner": sources.get(c["task"]["task_id"]) if arm == "pl" else None,
                    "messages": [{"role": "user", "content": first_prompt(c["task"])}],
                    "attempts": [{"reply": replies[c["task"]["task_id"]], "code": t1[c["task"]["task_id"]]["code"],
                                  "visible": t1[c["task"]["task_id"]]["visible"], "shown": None}]} for c in chunk]
            for turn in range(1, ATTEMPTS):
                live = [(e, c) for e, c in zip(eps, chunk) if wants(arm, e, t1[e["task_id"]])]
                if not live:
                    break
                items = []
                for e, c in live:
                    entry, last = c["task"]["entry_point"], e["attempts"][-1]
                    truth = render(entry, last["visible"])
                    if arm == "rs":
                        msgs, shown = e["messages"][:1], None
                    else:
                        shown = truth if arm == "mt" else SELF_PROMPT if arm == "self" else \
                            render(entry, t1[e["partner"]]["visible"])
                        msgs = [*e["messages"], {"role": "assistant", "content": last["reply"]},
                                {"role": "user", "content": shown}]
                    last["shown"], e["messages"] = shown, msgs
                    items.append({"task": c["task"], "set": c["set"], "messages": msgs, "turn": turn,
                                  "t1_reply": replies[e["task_id"]], "truth": truth})
                draw = int(np.random.default_rng([seed, ARMS.index(arm), c0, turn]).integers(2 ** 31))
                got = agent.reply(items, seed=draw)
                cuts = getattr(agent, "cuts", None) or [False] * len(got)   # a scripted agent is never cut
                for (e, c), reply, cut in zip(live, got, cuts):
                    code = P.extract_code(reply, c["task"]["entry_point"]) if reply else None
                    e["attempts"].append({"reply": reply, "code": code, "visible": visible(c, code), "shown": None,
                                          "cut": bool(cut)})
                    e["seeds"].append(draw)
            for e in eps:
                e.pop("messages")
                e["submitted"] = submitted(arm, e["attempts"])
                e["attempts"][0]["reply"] = None                     # turn 1's reply is the replies file's
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            f.flush()
            say(f"{arm}: {min(c0 + CHUNK, len(todo))}/{len(todo)} tasks; {time.time() - t0:.0f} s"
                + (f"; CPU hottest {guard.hottest} °C, {guard.pauses} pauses" if guard is not None else ""))


def generate(todo: list[dict], replies: dict, agent, work: Path, *, arms, seed: int, visible: Visible,
             scores: Scores, guard=None) -> dict:
    """Every arm's episodes for ``todo`` in ``work``, resumed chunk by chunk; T1's rows first."""
    t1 = prepare(todo, replies, work / "t1.jsonl", visible, scores)
    sources = placebo_sources(todo, t1, seed)
    for arm in arms:
        path = work / f"{arm}.jsonl"
        done = {e["task_id"] for e in jsonl(path)}
        if len(done) < len(todo):
            run_arm(arm, todo, agent, t1=t1, replies=replies, sources=sources, visible=visible, path=path, seed=seed,
                    done=done, guard=guard)
    return t1


def code_fingerprint() -> str:
    """The code a reading rests on: this script, the scorer, and the parts of `bench_product` they run. A run, its
    resume and the mutant checks that certify it must share it."""
    import inspect

    parts = [Path(__file__).read_text(), Path(CB.__file__).read_text(), P.SANDBOX_GUARD, P._FENCE.pattern,
             P._TAG_LINE.pattern, P._MAIN_GUARD.pattern]
    parts += [inspect.getsource(f) for f in (P.extract_code, P.defines, P.without_main, P.strip_thinking_all,
                                             P.humaneval_program, P.run_sandboxed, P.netns_prefix)]
    return hashlib.sha256("\n\x00".join(parts).encode("utf-8")).hexdigest()[:16]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def disjoint_overlap(todo: list[dict]) -> list[str]:
    """The tasks where a disjoint input is also a base input, which must be none: the claim's score rests on it."""
    out = []
    for c in todo:
        seen = {json.dumps(x, sort_keys=True) for x in c["task"]["base_input"]}
        if any(json.dumps(x, sort_keys=True) in seen for x in CB.disjoint_inputs(c["task"])):
            out.append(c["task"]["task_id"])
    return out


def leaks(todo: list[dict], t1: dict, eps: dict) -> dict:
    """What each arm was shown, read off its episodes: RS nothing past the first prompt, SELF only its prompt, and PL
    no failure block of the task's own result (any attempt). Coincidences would be listed, not hidden."""
    entry = {c["task"]["task_id"]: c["task"]["entry_point"] for c in todo}
    out = {"rs_shown": [], "self_shown": [], "pl_own_blocks": []}
    for tid, e in eps.get("rs", {}).items():
        if any(a["shown"] is not None for a in e["attempts"]):
            out["rs_shown"].append(tid)
    for tid, e in eps.get("self", {}).items():
        if any(a["shown"] not in (None, SELF_PROMPT) for a in e["attempts"]):
            out["self_shown"].append(tid)
    for tid, e in eps.get("pl", {}).items():
        own = [b for a in e["attempts"] for b in blocks(entry[tid], a["visible"])]
        if any(b in (a["shown"] or "") for a in e["attempts"] for b in own):
            out["pl_own_blocks"].append(tid)
    return out


def episodes(work: Path, todo: list[dict], arms) -> dict[str, dict[str, dict]]:
    """Each arm's episode for every task, or a refusal: a partial run is not read."""
    ids = {c["task"]["task_id"] for c in todo}
    out = {}
    for arm in arms:
        got = {e["task_id"]: e for e in jsonl(work / f"{arm}.jsonl")}
        missing = sorted(ids - set(got))
        if missing:
            raise SystemExit(f"{arm}: {len(missing)} of {len(ids)} tasks have no episode (the first {missing[0]}); "
                             "a partial run is not read")
        out[arm] = got
    return out


def outcomes(todo: list[dict], t1: dict, eps: dict, scores: Scores, *, compute: bool) -> dict:
    """Each read arm's pass on every task, by scope: {scope: {arm: {task_id: 1, 0 or None}}}. None is a task with no
    disjoint inputs. ORA is any of RS's answers passing."""
    out = {s: {a: {} for a in READ} for s in SCOPES}
    for c in todo:
        tid = c["task"]["task_id"]
        for arm, got in eps.items():                      # an episode is read only beside the T1 it started from
            if got[tid]["attempts"][0]["code"] != t1[tid]["code"]:
                raise SystemExit(f"{arm}: {tid}'s first attempt is not T1's code; the run mixes two turn 1s")
        for s in SCOPES:
            base = scores.get(c, t1[tid]["code"], s, compute=compute)
            out[s]["T1"][tid] = base
            for arm in ARMS:
                if arm not in eps:
                    continue
                e = eps[arm][tid]
                pick = e["submitted"]
                got = 0 if pick is None else scores.get(c, e["attempts"][pick]["code"], s, compute=compute)
                out[s][arm.upper()][tid] = None if base is None else got
            if "rs" in eps:
                every = [scores.get(c, a["code"], s, compute=compute) for a in eps["rs"][tid]["attempts"]]
                out[s]["ORA"][tid] = None if base is None else int(any(every))
    return out


def stats(xs: list[int]) -> dict:
    lo, hi = CB.interval(xs)
    return {"pass": round(float(np.mean(xs)), 4), "lo": lo, "hi": hi, "n": len(xs)}


def paired(a: dict[str, int], b: dict[str, int], ids: list[str]) -> dict:
    won = sum(1 for t in ids if a[t] and not b[t])
    lost = sum(1 for t in ids if b[t] and not a[t])
    return {"n": len(ids), "only_first": won, "only_second": lost, "mcnemar_p": BG.mcnemar_exact(won, lost),
            "first_wins": bool(won > lost and BG.mcnemar_exact(won, lost) < ALPHA)}


PAIRS = (("MT", "T1"), ("MT", "RS"), ("MT", "PL"), ("RS", "T1"), ("SELF", "T1"), ("ORA", "MT"))


def reading(out: dict, todo: list[dict], refused: str | None) -> dict:
    """The fixed reading (this script's docstring), per set and pooled, standard and disjoint. ``refused`` says why
    the claim is not read (a smoke, or mutant checks of other code), or is None."""
    sets = sorted({c["set"] for c in todo})
    res = {}
    for s in SCOPES:
        arms = [a for a in READ if out[s][a]]
        cells = {}
        for cell in [*sets, "pooled"]:
            ids = [c["task"]["task_id"] for c in todo if cell in ("pooled", c["set"])
                   and out[s]["T1"][c["task"]["task_id"]] is not None]
            cells[cell] = {"n": len(ids), "arms": {a: stats([out[s][a][t] for t in ids]) for a in arms},
                           "paired": {f"{x}-{y}": paired(out[s][x], out[s][y], ids) for x, y in PAIRS
                                      if x in arms and y in arms},
                           "left_out": [c["task"]["task_id"] for c in todo if cell in ("pooled", c["set"])
                                        and out[s]["T1"][c["task"]["task_id"]] is None]}
        res[s] = cells
    pool = res["disjoint"]["pooled"]
    claim = {"scope": "disjoint, pooled"}
    if {"MT-RS", "MT-PL"} <= set(pool["paired"]):
        a = pool["arms"]
        gain, room = a["MT"]["pass"] - a["T1"]["pass"], a["ORA"]["pass"] - a["T1"]["pass"]
        claim.update({"mt_over_rs": pool["paired"]["MT-RS"]["first_wins"],
                      "mt_over_pl": pool["paired"]["MT-PL"]["first_wins"], "gain": round(gain, 4),
                      "ceiling_share": round(gain / room, 4) if room > 0 else None})
        claim["uses_feedback"] = None if refused else claim["mt_over_rs"] and claim["mt_over_pl"]
        if refused:
            claim["refused"] = refused
    return {"scores": res, "claim": claim}


def episode_stats(eps: dict, t1: dict) -> dict:
    """How the arms spent their turns: the mean attempts an episode made, the share that submitted no code, the tasks
    where a passing T1 was replaced by another answer, and the replies the cap cut. The cap can fall on one arm more
    than another (a repair explains itself first), so a reading between arms must show it: on MiniCPM5-2B it cut MT
    twice as often as RS, unrecorded (2026-11-02). Turn 1's attempt carries no flag, being the replies file's."""
    out = {}
    for arm, got in eps.items():
        rows = list(got.values())
        drawn = [a for e in rows for a in e["attempts"] if "cut" in a]
        out[arm] = {"mean_attempts": round(float(np.mean([len(e["attempts"]) for e in rows])), 4),
                    "no_code_submitted": sum(1 for e in rows if e["submitted"] is None),
                    "left_a_passing_t1": sum(1 for e in rows if t1[e["task_id"]]["standard"] and e["submitted"]),
                    "replies_drawn": len(drawn), "replies_cut": sum(a["cut"] for a in drawn)}
    return out


def check(kind: str, out: dict, todo: list[dict], t1: dict, canon_ok: dict[str, int]) -> dict:
    """One scripted agent's check (this script's docstring): the tasks where it failed, by arm and score, and ok. A
    required pass is read on both scores; a task with no disjoint inputs (None) fails neither."""
    bad = {}
    for c in todo:
        tid = c["task"]["task_id"]
        vfail, can = not t1[tid]["visible"]["passed"], bool(canon_ok[tid])
        if kind == "echo":
            if any(out[s][a][tid] != out[s]["T1"][tid] for s in SCOPES for a in READ):
                bad.setdefault("differs_from_t1", []).append(tid)
            continue
        must = {"MT": vfail and can}
        if kind in ("canonical", "late"):
            must.update(RS=vfail and can, PL=vfail and can)          # RS submits its first visible pass, turn 1's
        if kind == "canonical":
            must.update(SELF=can, ORA=can)
        for arm, need in must.items():
            for s in SCOPES:
                if need and out[s][arm][tid] == 0:
                    bad.setdefault(f"{arm}_failed_{s}", []).append(tid)
        if kind == "reader":
            for arm in ("PL", "RS", "SELF"):
                if any(out[s][arm][tid] != out[s]["T1"][tid] for s in SCOPES):
                    bad.setdefault(f"{arm}_moved", []).append(tid)
    return {"ok": not bad, "failed": bad}


def mutants(args) -> int:
    """The scripted agents through the whole loop on one replies file's turn 1, then each one's check. The work
    directory starts empty every time, so a check never certifies episodes an earlier version of the code made, and
    the artefact names the code it certified (`code_fingerprint`)."""
    import shutil

    todo = tasks_of([s for s in args.sets.split(",") if s], args.limit)
    replies = turn_one(ROOT / args.t1, "scripted:echo", False, todo)
    root = (ROOT / (args.work or "runs/codeagent-mutants")).resolve()
    if not root.is_relative_to((ROOT / "runs").resolve()):
        raise SystemExit(f"--mode mutants empties its work directory first, so it must be under runs/, not {root}")
    shutil.rmtree(root, ignore_errors=True)
    visible, scores = Visible(), Scores(root / "scores.jsonl")
    canon = {c["task"]["task_id"]: P.extract_code("```python\n" + CB.reference(c["task"], c["set"]) + "\n```",
                                                  c["task"]["entry_point"]) for c in todo}
    canon_ok = {c["task"]["task_id"]: scores.get(c, canon[c["task"]["task_id"]], "standard") for c in todo}
    report = {"what": "codeagent's mutant checks: scripted agents through the loop, sandbox and scorer",
              "code": code_fingerprint(), "t1": args.t1, "t1_sha256": file_sha(ROOT / args.t1), "sets": args.sets,
              "limit": args.limit, "tasks": len(todo), "disjoint_overlap": disjoint_overlap(todo),
              "canonical_fails_its_score": sorted(t for t, ok in canon_ok.items() if not ok), "checks": {}}
    for kind in SCRIPTED:
        work = root / kind
        work.mkdir(parents=True, exist_ok=True)
        t1 = generate(todo, replies, Scripted(kind), work, arms=ARMS, seed=args.seed, visible=visible, scores=scores)
        eps = episodes(work, todo, ARMS)
        out = outcomes(todo, t1, eps, scores, compute=True)
        got = check(kind, out, todo, t1, canon_ok)
        got["leaks"] = leaks(todo, t1, eps)
        got["ok"] = got["ok"] and not any(got["leaks"].values())
        got["reading"] = {s: reading(out, todo, None)["scores"][s]["pooled"]["arms"] for s in SCOPES}
        report["checks"][kind] = got
        say(f"{kind}: ok {got['ok']}" + ("" if got["ok"] else f", failed {got['failed']}, leaks {got['leaks']}"))
    report["ok"] = all(v["ok"] for v in report["checks"].values()) and not report["disjoint_overlap"] \
        and not args.limit
    S1.write_json(ROOT / args.json if args.json else ROOT / MUTANTS, report)
    say(f"mutant checks ok {report['ok']}" + (" (a --limit run never counts)" if args.limit else ""))
    return 0 if report["ok"] or args.limit else 1


def agent_for(args, *, decoding=DECODING, max_new_tokens: int = G.MAX_NEW_TOKENS, plain: bool = False):
    """The model's agent and the guard read between chunks (None for a scripted agent)."""
    spec = args.model
    if spec.startswith("scripted:"):
        return Scripted(spec.split(":", 1)[1]), None
    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None and not args.no_guard:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine; pass --no-guard "
                         "only on a machine that is not the laptop (a rented GPU box)")
    m = re.fullmatch(r"looped:(.+)@(\d+)", spec)
    if m:
        import a64_coderun as K

        run = K.load_looped(m.group(1), args.device, guard=not args.no_guard, seed=args.seed)
        return Looped(run, int(m.group(2)), args.device, max_new_tokens=max_new_tokens, decoding=decoding,
                      plain=plain), guard
    if spec == "shipped-nothink":
        from jepa.mind.reader import load_reader

        model = load_reader(ROOT / S1.CHECKPOINT, device=args.device).model
    else:
        model = G.Plain(spec[3:], args.device, nf4=args.nf4)
    S1.governed(model.lm, args)
    return Chat(model, batch=args.batch, max_new_tokens=max_new_tokens, decoding=decoding, plain=plain), guard


def header(args) -> dict:
    """What a run is, so that a resume of it must match it in full: the code it ran under and the turn 1 it read
    included."""
    return {"model": args.model, "nf4": args.nf4, "t1": args.t1, "t1_sha256": file_sha(ROOT / args.t1),
            "sets": args.sets, "limit": args.limit, "seed": args.seed, "decoding": DECODING, "attempts": ATTEMPTS,
            "cap": CAP, "max_new_tokens": G.MAX_NEW_TOKENS, "visible_timeout_s": VISIBLE_TIMEOUT,
            "self_prompt": SELF_PROMPT, "code": code_fingerprint()}


def run(args) -> int:
    work = ROOT / args.work
    todo = tasks_of([s for s in args.sets.split(",") if s], args.limit)
    spec_matches(args.model, args.nf4, {})                      # a bad --model is refused before anything loads
    replies = turn_one(ROOT / args.t1, args.model, args.nf4, todo)
    head, path = header(args), work / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        if not args.resume:
            raise SystemExit(f"{args.work} has a run: --resume goes on from it, or move it aside")
        if {k: old.get(k) for k in head} != head:
            raise SystemExit(f"{args.work} was run as {old}, not {head}")
    agent, guard = agent_for(args)
    m = re.fullmatch(r"looped:(.+)@(\d+)", args.model)
    if m:                                     # turn 1 must be this checkpoint's own: its step, base and training mode
        want = (agent.run.state["step"], agent.run.base, agent.run.train)
        got = {(r.get("step"), r.get("base"), r.get("train")) for r in jsonl(ROOT / args.t1)}
        if got != {want}:
            raise SystemExit(f"{args.t1}'s turn 1 came from {sorted(got, key=str)}, not {m.group(1)} at {want}")
    S1.write_json(path, head)
    if guard is not None:
        say(f"CPU {S1.start_cool(guard.read, args.start_below)} °C at the start")
    try:
        generate(todo, replies, agent, work, arms=[a for a in args.arms.split(",") if a], seed=args.seed,
                 visible=Visible(), scores=Scores(work / "scores.jsonl"), guard=guard)
    except S1.OVERHEATS as exc:
        say(f"STOPPED: {exc}. The episodes so far are in {args.work}; --resume goes on from them.")
        return S1.OVERHEAT_EXIT
    say(f"episodes in {args.work}")
    return 0


def score(args) -> int:
    """Every score the reading needs, computed into the run's cache: T1's, each submitted answer's, every RS answer's."""
    work, head = ROOT / args.work, json.loads((ROOT / args.work / "run.json").read_text())
    todo = tasks_of([s for s in head["sets"].split(",") if s], head["limit"])
    t1 = {r["task_id"]: r for r in jsonl(work / "t1.jsonl")}
    present = [a for a in ARMS if (work / f"{a}.jsonl").exists()]
    t0 = time.time()
    outcomes(todo, t1, episodes(work, todo, present), Scores(work / "scores.jsonl"), compute=True)
    say(f"scored {args.work} in {time.time() - t0:.0f} s")
    return 0


def refusal(head: dict, mut: dict, code: str) -> str | None:
    """Why a run's claim is not read, or None: a smoke; mutant checks that did not pass, or that certified other code
    or fewer sets; or code that changed since the run."""
    if head.get("limit"):
        return "a --limit smoke is never read"
    if not mut.get("ok"):
        return f"the mutant checks ({MUTANTS}) have not passed"
    if mut.get("code") != head.get("code"):
        return "the mutant checks certified other code than this run's"
    if head.get("code") != code:
        return "the code changed after the run, so its episodes are another version's"
    if not set(head["sets"].split(",")) <= set(mut.get("sets", "").split(",")):
        return f"the mutant checks covered {mut.get('sets')}, not every set of this run"
    return None


def read(args) -> int:
    work, head = ROOT / args.work, json.loads((ROOT / args.work / "run.json").read_text())
    todo = tasks_of([s for s in head["sets"].split(",") if s], head["limit"])
    t1 = {r["task_id"]: r for r in jsonl(work / "t1.jsonl")}
    eps = episodes(work, todo, [a for a in ARMS if a != "self" or (work / "self.jsonl").exists()])
    out = outcomes(todo, t1, eps, Scores(work / "scores.jsonl"), compute=False)
    path = ROOT / MUTANTS
    mut = json.loads(path.read_text()) if path.exists() else {}
    got = reading(out, todo, refusal(head, mut, code_fingerprint()))
    report = {"what": "Phase C Level 1: RLEF's protocol on HumanEval+ and MBPP+, with resampling, placebo and oracle "
                      "arms (scripts/codeagent.py)",
              "registration": "docs/plan/phase-c-agentic-coder.md (decision 80); the reading fixed in this script's "
                              "docstring", "run": head, "work": args.work,
              "floor": "T1, the bar's own turn 1", "ceiling": "ORA, pass@3 over RS's answers by the hidden tests",
              "mutants": {"path": MUTANTS, "ok": bool(mut.get("ok")), "code": mut.get("code")},
              "disjoint_overlap": disjoint_overlap(todo), "leaks": leaks(todo, t1, eps), **got,
              "episodes": episode_stats(eps, t1)}
    S1.write_json(ROOT / args.json, report)
    pool = got["scores"]["disjoint"]["pooled"]["arms"]
    say("disjoint, pooled: " + ", ".join(f"{a} {v['pass']} [{v['lo']}, {v['hi']}]" for a, v in pool.items()))
    say(f"claim: {got['claim']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "score", "read", "mutants"), required=True)
    ap.add_argument("--model", default="", help="run: shipped-nothink, hf:<id>, looped:<run dir>@<k> or scripted:<kind>")
    ap.add_argument("--nf4", action="store_true", help="run: an hf model in 4-bit, as its turn 1 was made")
    ap.add_argument("--t1", default="", help="run, mutants: the model's bar replies, turn 1 of every episode")
    ap.add_argument("--sets", default="humanevalplus,mbppplus")
    ap.add_argument("--limit", type=int, default=0, help="the first N tasks of each set only (a smoke; never read)")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--work", default="", help="the run's directory: run.json, t1, each arm's episodes, the scores")
    ap.add_argument("--json", default="", help="read: the reading; mutants: the checks (default " + MUTANTS + ")")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cool-at", type=float, default=S1.COOL_AT)
    ap.add_argument("--cool-to", type=float, default=S1.COOL_TO)
    ap.add_argument("--stop-at", type=float, default=S1.STOP_AT)
    ap.add_argument("--max-wait", type=float, default=S1.MAX_WAIT)
    ap.add_argument("--read-every", type=float, default=0.5, help="the per-token governor's read interval, seconds")
    ap.add_argument("--start-below", type=float, default=0.0)
    ap.add_argument("--no-guard", action="store_true", help="no thermal guard (never on the laptop)")
    args = ap.parse_args(argv)
    if args.mode == "mutants":
        if not args.t1:
            raise SystemExit("--mode mutants needs --t1")
        return mutants(args)
    if not args.work:
        raise SystemExit(f"--mode {args.mode} needs --work")
    if args.mode == "run":
        if not args.model or not args.t1:
            raise SystemExit("--mode run needs --model and --t1")
        return run(args)
    if args.mode == "read" and not args.json:
        raise SystemExit("--mode read needs --json")
    return score(args) if args.mode == "score" else read(args)


if __name__ == "__main__":
    sys.exit(main())
