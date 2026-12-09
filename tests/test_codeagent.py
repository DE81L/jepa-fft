"""codeagent: the RLEF loop's arms do what the reading assumes. Scripted agents (no model) go through the real loop,
sandbox and scorer on a few small tasks. The checks pass on the right loop and fail on a broken one: a placebo that
shows the task's own result, a loop that never repairs. A partial run is refused."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import codeagent as A  # noqa: E402


def _he(tid, entry, arg, body, base, plus):
    return {"set": "humanevalplus", "task": {
        "task_id": tid, "entry_point": entry, "prompt": f"def {entry}({arg}):\n    \"\"\"{entry} it.\"\"\"\n",
        "canonical_solution": body, "base_input": base, "plus_input": plus, "atol": 0}}


def _mb(tid, entry, solution, base, plus):
    return {"set": "mbppplus", "task": {"task_id": tid, "entry_point": entry, "prompt": f"Write {entry}.",
                                        "canonical_solution": solution, "base_input": base, "plus_input": plus,
                                        "atol": 0}}


TODO = [
    _he("HumanEval/x1", "halve", "xs", "    return [x / 2 for x in xs]\n", [[[2, 4]], [[6]]], [[[0.5]], [[]]]),
    _he("HumanEval/x2", "double", "xs", "    return [x * 2 for x in xs]\n", [[[1, 2]], [[3]]], [[[0]], [[-1, 5]]]),
    _he("HumanEval/x3", "inc", "n", "    return n + 1\n", [[1], [2]], [[-5], [10]]),
    _he("HumanEval/x4", "absval", "n", "    return abs(n)\n", [[1], [2]], [[-3], [4]]),
    _mb("Mbpp/9001", "evens", "def evens(xs):\n    return [x for x in xs if x % 2 == 0]\n", [[[1, 2, 3, 4]]],
        [[[]], [[7, 8, 10]]]),
    _mb("Mbpp/9002", "odds", "def odds(xs):\n    return [x for x in xs if x % 2]\n", [[[1, 2, 3]]], [[[5, 6]]]),
    _mb("Mbpp/9003", "triple", "def triple(n):\n    return 3 * n\n", [[2]], [[0], [-1]]),
]
T1 = {"HumanEval/x1": "```python\ndef halve(xs):\n    return xs\n```",            # wrong on every input
      "HumanEval/x2": "```python\ndef double(xs):\n    return xs\n```",
      "HumanEval/x3": "```python\ndef inc(n):\n    return n + 1\n```",            # right
      "HumanEval/x4": "```python\ndef absval(n):\n    return n\n```",             # passes the base, fails a plus input
      "Mbpp/9001": "```python\ndef evens(xs):\n    return xs\n```",
      "Mbpp/9002": "```python\ndef odds(xs):\n    return []\n```",
      "Mbpp/9003": "I am not sure how to do this."}                                # no code
FAILS_VISIBLE = {"HumanEval/x1", "HumanEval/x2", "Mbpp/9001", "Mbpp/9002", "Mbpp/9003"}


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    return A.Visible(), A.Scores(tmp_path_factory.mktemp("scores") / "scores.jsonl")


def _run(kind, work, caches):
    visible, scores = caches
    t1 = A.generate(TODO, T1, A.Scripted(kind), work, arms=A.ARMS, seed=0, visible=visible, scores=scores)
    return t1, A.outcomes(TODO, t1, A.episodes(work, TODO, A.ARMS), scores, compute=True)


def _canon_ok(caches):
    _, scores = caches
    return {c["task"]["task_id"]: scores.get(c, A.P.extract_code(
        "```python\n" + A.CB.reference(c["task"], c["set"]) + "\n```", c["task"]["entry_point"]), "standard")
        for c in TODO}


def test_the_feedback_is_rlefs_template_with_each_failures_values():
    vis = {"status": "passed", "tested": 2, "failed": 2, "error": "",
           "failures": [{"args": "[2, 4]", "expected": "[1.0, 2.0]", "got": "[2, 4]"},
                        {"args": "[6]", "expected": "[3.0]", "got": "raised TypeError: no"}]}
    assert A.render("halve", vis) == ("Your code failed some test cases:\n- Failure: `halve([2, 4])`:\n"
                                      "`expected [1.0, 2.0], got [2, 4]`\n- Failure: `halve([6])`:\n"
                                      "`expected [3.0], raised TypeError: no`\n0 of 2 tests passed.\n"
                                      "Give it another try.")
    broken = {"status": "failed", "tested": 0, "failed": 0, "failures": [], "error": "Traceback\nSyntaxError: bad"}
    assert "did not run:\nTraceback\nSyntaxError: bad" in A.render("halve", broken)
    assert "too long" in A.render("halve", {**broken, "status": "timeout"})
    assert "no Python code" in A.render("halve", {**broken, "status": "no-code"})


def test_each_scripted_agent_passes_its_check_and_the_arms_differ_where_the_reading_says(tmp_path, caches):
    canon_ok = _canon_ok(caches)
    assert all(canon_ok.values()) and A.disjoint_overlap(TODO) == []
    for kind in A.SCRIPTED:
        t1, out = _run(kind, tmp_path / kind, caches)
        assert {t for t, r in t1.items() if not r["visible"]["passed"]} == FAILS_VISIBLE
        assert A.check(kind, out, TODO, t1, canon_ok) == {"ok": True, "failed": {}}, kind
        assert not any(A.leaks(TODO, t1, A.episodes(tmp_path / kind, TODO, A.ARMS)).values()), kind
        std = out["standard"]
        if kind == "canonical":                       # absval passed its visible tests: MT and RS keep T1, ORA does not
            assert std["MT"]["HumanEval/x4"] == std["RS"]["HumanEval/x4"] == 0 and std["ORA"]["HumanEval/x4"] == 1
        if kind == "reader":
            assert sum(std["MT"].values()) == 6 and std["PL"] == std["T1"] == std["RS"] == std["SELF"]
        if kind == "late":                            # canonical then broken: RS keeps its first visible pass
            assert all(std["RS"][t] for t in FAILS_VISIBLE) and not any(std["SELF"][t] for t in FAILS_VISIBLE)
    pl = [json.loads(line) for line in (tmp_path / "echo" / "pl.jsonl").read_text().splitlines()]
    mt = {e["task_id"]: e for e in (json.loads(line) for line in (tmp_path / "echo" / "mt.jsonl").read_text().splitlines())}
    for e in pl:                                       # the placebo is another task's failure, under this task's name
        if e["task_id"] in FAILS_VISIBLE:
            entry = next(c["task"]["entry_point"] for c in TODO if c["task"]["task_id"] == e["task_id"])
            assert e["partner"] != e["task_id"] and e["attempts"][0]["shown"] != mt[e["task_id"]]["attempts"][0]["shown"]
            assert f"`{entry}(" in e["attempts"][0]["shown"]


def test_each_attempt_says_whether_the_cap_cut_it_and_the_stats_count_them_per_arm(tmp_path, caches):
    """A reading between arms must show what the cap did, since a repair explains itself first: on MiniCPM5-2B the cap
    cut MT twice as often as RS and the run could not say so. A run's header names the cap."""
    visible, scores = caches

    class Capped(A.Scripted):
        def reply(self, items, *, seed):
            got = super().reply(items, seed=seed)
            self.cuts = [True] * len(got)
            return got
    t1 = A.generate(TODO, T1, Capped("canonical"), tmp_path / "cut", arms=A.ARMS, seed=0, visible=visible, scores=scores)
    t1 = {t: {**r, "standard": 0} for t, r in t1.items()}
    stats = A.episode_stats(A.episodes(tmp_path / "cut", TODO, A.ARMS), t1)
    assert stats["mt"]["replies_drawn"] > 0 and stats["mt"]["replies_cut"] == stats["mt"]["replies_drawn"]
    A.generate(TODO, T1, A.Scripted("canonical"), tmp_path / "whole", arms=A.ARMS, seed=0, visible=visible, scores=scores)
    stats = A.episode_stats(A.episodes(tmp_path / "whole", TODO, A.ARMS), t1)
    assert stats["mt"]["replies_drawn"] > 0 and stats["mt"]["replies_cut"] == 0        # an agent with no cuts is never cut


def test_a_placebo_that_shows_the_tasks_own_result_is_caught(tmp_path, caches, monkeypatch):
    monkeypatch.setattr(A, "placebo_sources", lambda todo, t1, seed: {t: t for t in t1 if not t1[t]["visible"]["passed"]})
    t1, out = _run("reader", tmp_path / "reader", caches)
    got = A.check("reader", out, TODO, t1, _canon_ok(caches))
    assert not got["ok"] and set(got["failed"]["PL_moved"]) == FAILS_VISIBLE
    seen = A.leaks(TODO, t1, A.episodes(tmp_path / "reader", TODO, A.ARMS))
    assert set(seen["pl_own_blocks"]) == FAILS_VISIBLE - {"Mbpp/9003"}         # 9003 had no code, so no blocks


def test_a_loop_that_never_repairs_or_takes_the_last_answer_is_caught(tmp_path, caches, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(A, "wants", lambda arm, ep, t1row: False)
        t1, out = _run("canonical", tmp_path / "canonical", caches)
        got = A.check("canonical", out, TODO, t1, _canon_ok(caches))
        assert not got["ok"] and set(got["failed"]["MT_failed_standard"]) == FAILS_VISIBLE
        assert set(got["failed"]["MT_failed_disjoint"]) == FAILS_VISIBLE
    last = lambda arm, attempts: next((i for i in range(len(attempts) - 1, -1, -1) if attempts[i]["code"]), None)
    monkeypatch.setattr(A, "submitted", last)
    t1, out = _run("late", tmp_path / "late", caches)
    assert set(A.check("late", out, TODO, t1, _canon_ok(caches))["failed"]["RS_failed_standard"]) == FAILS_VISIBLE


def test_an_overlap_of_disjoint_and_base_inputs_is_caught(monkeypatch):
    repeat = [{**c, "task": {**c["task"], "plus_input": c["task"]["base_input"] + c["task"]["plus_input"]}}
              for c in TODO]
    assert A.disjoint_overlap(repeat) == []                                    # the repeats are dropped
    monkeypatch.setattr(A.CB, "disjoint_inputs", lambda t: t["plus_input"])    # the mutant: no dropping
    assert A.disjoint_overlap(repeat) == [c["task"]["task_id"] for c in TODO]


def test_a_claim_is_read_only_from_a_full_run_on_the_code_its_mutant_checks_certified():
    head = {"limit": 0, "sets": "humanevalplus,mbppplus", "code": "c1"}
    good = {"ok": True, "code": "c1", "sets": "humanevalplus,mbppplus"}
    assert A.refusal(head, good, "c1") is None
    assert "smoke" in A.refusal({**head, "limit": 8}, good, "c1")
    assert "not passed" in A.refusal(head, {**good, "ok": False}, "c1")
    assert "other code" in A.refusal(head, {**good, "code": "c0"}, "c1")
    assert "changed after the run" in A.refusal(head, good, "c2")
    assert "not every set" in A.refusal(head, {**good, "sets": "humanevalplus"}, "c1")


def test_a_resumed_run_draws_the_seeds_a_straight_one_did(tmp_path, caches, monkeypatch):
    monkeypatch.setattr(A, "CHUNK", 2)
    _run("echo", tmp_path / "straight", caches)
    _run("echo", tmp_path / "cut", caches)
    path = tmp_path / "cut" / "mt.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:2]) + "\n")       # stopped after its first chunk
    _run("echo", tmp_path / "cut", caches)
    seeds = lambda p: {e["task_id"]: e["seeds"] for e in map(json.loads, p.read_text().splitlines())}
    assert seeds(tmp_path / "cut" / "mt.jsonl") == seeds(tmp_path / "straight" / "mt.jsonl")


def test_a_partial_run_is_refused_and_the_claim_waits_for_the_mutants(tmp_path, caches):
    t1, out = _run("echo", tmp_path / "echo", caches)
    got = A.reading(out, TODO, "the mutant checks have not passed")["claim"]
    assert got["uses_feedback"] is None and "mutant checks" in got["refused"]
    assert A.reading(out, TODO, None)["claim"]["uses_feedback"] is False                  # echo gains nothing
    path = tmp_path / "echo" / "mt.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[1:]) + "\n")
    with pytest.raises(SystemExit, match="partial run"):
        A.episodes(tmp_path / "echo", TODO, A.ARMS)


def test_both_model_agents_answer_every_conversation_and_repeat_a_draw_from_its_seed():
    """The laptop's two agents on CPU: a real small chat model through codegen's loader (Chat, batched and
    left-padded), and the looped decoder around a tiny random model with the same tokenizer (Looped). Each answers
    every conversation, a multi-turn one included, and one seed draws the same answer twice."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    try:
        transformers.AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        pytest.skip(f"{name} is not cached here")
    import a64_coderun as K
    import a64_retrofit as R
    from jepa.mind.bridge import stop_ids

    model = A.G.Plain(name, "cpu")
    items = [{"messages": [{"role": "user", "content": "Write a Python function that adds two numbers."}]},
             {"messages": [{"role": "user", "content": "Write is_even(n)."},
                           {"role": "assistant", "content": "```python\ndef is_even(n):\n    return n % 2\n```"},
                           {"role": "user", "content": A.render("is_even", {
                               "status": "passed", "tested": 1, "failed": 1, "error": "",
                               "failures": [{"args": "2", "expected": "True", "got": "0"}]})}]}]
    chat = A.Chat(model, batch=2, max_new_tokens=12)
    first, again = chat.reply(items, seed=3), chat.reply(items, seed=3)
    assert len(first) == 2 and all(isinstance(r, str) and r for r in first) and first == again
    cfg = transformers.Qwen2Config(vocab_size=len(model.tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=2048)
    torch.manual_seed(0)
    looped = R.build_looped(transformers.Qwen2ForCausalLM(cfg).eval(), split=(1, 3))
    run = type("Run", (), {"model": looped, "tok": model.tok, "stops": set(stop_ids(model.tok))})
    agent = A.Looped(run, 2, "cpu", max_new_tokens=6)
    one, two = agent.reply(items, seed=5), agent.reply(items, seed=5)
    assert len(one) == 2 and one == two


def test_turn_one_must_be_the_models_own_and_complete(tmp_path):
    rows = [{"task_id": c["task"]["task_id"], "reply": T1[c["task"]["task_id"]], "model": "Qwen/X", "nf4": False,
             "thinking": "off"} for c in TODO]
    path = tmp_path / "t1.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert A.turn_one(path, "hf:Qwen/X", False, TODO) == T1
    with pytest.raises(SystemExit, match="not hf:Qwen/X's own"):
        A.turn_one(path, "hf:Qwen/X", True, TODO)                                        # its turn 1 was not NF4
    with pytest.raises(SystemExit, match="not hf:Qwen/Y's own"):
        A.turn_one(path, "hf:Qwen/Y", False, TODO)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[1:]))
    with pytest.raises(SystemExit, match="no turn 1 for 1 tasks"):
        A.turn_one(path, "hf:Qwen/X", False, TODO)
    assert A.spec_matches("looped:runs/x@2", False, {"loops": 2}) and not A.spec_matches("looped:runs/x@4", False,
                                                                                         {"loops": 2})
    assert not A.spec_matches("looped:runs/x@2", False, {"loops": 2, "work": "runs/y"})     # another run's turn 1
    with pytest.raises(SystemExit, match="--model is"):
        A.spec_matches("shipped", False, {})
