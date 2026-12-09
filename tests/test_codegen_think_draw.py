"""The stack row's draw (codegen --samples N --thinking on with a card's decoding): sample 1 is the greedy THINKING
reply with its think fields, samples 2..N come from `draw_think` under the per-sub-batch seed, the header carries the
decoding and the budget, and the draw is refused without a decoding, without a --model, or with a greedy file thought
at another budget. The no-think draw's rows are untouched. A stub model and a stub draw: no torch."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import bench_product as P  # noqa: E402
import codegen as G  # noqa: E402

SETS = {"humanevalplus": [{"task_id": "HumanEval/0", "prompt": "def f(x):\n    \"\"\"Add one.\"\"\"\n"}],
        "mbppplus": [{"task_id": "Mbpp/2", "prompt": '"""\nWrite h.\nassert h(1) == 2\n"""\n'}]}
IDS = ["HumanEval/0", "Mbpp/2"]
CARD = ["--temperature", "1.0", "--top-p", "0.95", "--repetition-penalty", "1.05"]
ARGV = ["--model", "m", "--nf4", "--thinking", "on", "--samples", "4", "--sample-batch", "3", "--seed", "0", *CARD,
        "--greedy-from", "think.jsonl", "--out", "draw/samples.jsonl", "--no-guard", "--resume"]


class NoSensor(G.S1.Guard):
    def __init__(self, **kw):
        super().__init__(lambda: None, **kw)


class Stub:
    lm, tok, device = None, None, "cpu"


def greedy(root, **change):
    rows = [{"set": "humanevalplus" if t.startswith("HumanEval") else "mbppplus", "task_id": t, "reply": f"thought {t}</think>code",
             "think_tokens": 1559, "new_tokens": 1900, "cut": False, "seconds": 50.0, "think_forced": True,
             "think_budget": P.THINK_BUDGET_TOKENS, "answer_allowance": P.BASE_MAX_NEW_TOKENS, "model": "m", "nf4": True,
             "thinking": "on", **change} for t in IDS]
    (root / "think.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ROOT", tmp_path)
    monkeypatch.setattr(G.CB, "load", lambda name: SETS[name])
    monkeypatch.setattr(G.S1, "Guard", NoSensor)
    monkeypatch.setattr(G.S1, "governed", lambda lm, args: None)
    calls = []
    monkeypatch.setattr(G, "Plain", lambda *a, **k: Stub())

    def draw_think(model, prompt, k, seed, decoding, budget, repeat_stop=False):
        assert decoding == P.think_decoding(1.0, 0.95, 1.05) and budget == 0 and not repeat_stop
        calls.append((prompt, k, seed))
        return [{"reply": f"thought {seed}:{i}</think>ans", "cut": False, "seconds": 9.0, "new_tokens": 500 + i,
                 "think_forced": i == 0, "think_tokens": 400 + i} for i in range(k)]
    monkeypatch.setattr(G, "draw_think", draw_think)
    monkeypatch.setattr(G, "draw", lambda *a, **k: pytest.fail("the no-think draw must not run for a thinking draw"))
    greedy(tmp_path)
    return types.SimpleNamespace(root=tmp_path, calls=calls, out=tmp_path / "draw" / "samples.jsonl")


def test_the_thinking_draw_keeps_sample_1_greedy_and_draws_the_rest_with_think_fields(env):
    assert G.main(ARGV) == 0
    head, rows, _ = G.read_draw(env.out)
    assert head["thinking"] == "on" and head["decoding"] == P.think_decoding(1.0, 0.95, 1.05)
    assert head["think_budget"] == P.THINK_BUDGET_TOKENS and head["answer_allowance"] == P.BASE_MAX_NEW_TOKENS
    assert len(rows) == 8 and sorted({r["sample"] for r in rows}) == [1, 2, 3, 4]
    one = [r for r in rows if r["sample"] == 1]
    assert all(r["drawn"] == "greedy" and r["think_forced"] is True and r["think_tokens"] == 1559 for r in one)
    drawn = [r for r in rows if r["sample"] > 1]
    assert all(r["drawn"] == "sampled" and "think_forced" in r and "think_tokens" in r and r["chunk"] == [2, 4] for r in drawn)
    assert [c[1] for c in env.calls] == [3, 3]                               # one sub-batch of three a task
    assert env.calls[0][2] == G.sample_seed(0, "HumanEval/0", 2)


def test_the_thinking_draw_is_refused_without_a_decoding_a_model_or_the_same_budget(env):
    no_decoding = [a for a in ARGV if a not in CARD]
    with pytest.raises(SystemExit, match="without thinking"):
        G.main(no_decoding)
    with pytest.raises(SystemExit, match="--model"):
        G.main([a for a in ARGV if a not in ("--model", "m", "--nf4")])
    greedy(env.root, think_budget=4096)                                       # another row's replies
    with pytest.raises(SystemExit, match="another row"):
        G.main(ARGV)
    with pytest.raises(SystemExit, match="codeagent's decoding"):           # the no-think draw never takes the knobs
        G.main([*(a for a in ARGV if a not in ("--thinking", "on")), "--thinking", "off"])
    assert env.calls == []
