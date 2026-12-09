"""The sampled thinking row (2026-11-04, after jepa-r4's loop scan): codegen's --temperature, --top-p and
--repetition-penalty sample a --model's thinking row at a model card's decoding, with --seed; without them every path
is greedy and writes what it wrote before, and the flags are refused where sampling is not a row of its own (the
no-think bar, the shipped base, best-of-N's draw). `bench_product.think_decoding` is pure, so no model here; the
budget's forced close under sampling is pinned with a tiny model in tests/test_codegen_thinking_budget.py."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import bench_product as P  # noqa: E402
import codegen as G  # noqa: E402

CARD = ["--temperature", "1.0", "--top-p", "0.95", "--repetition-penalty", "1.05"]   # MiniCPM5's card


def test_think_decoding_is_none_without_a_knob_and_validates_each_one():
    assert P.think_decoding() is None
    assert P.think_decoding(1.0, 0.95, 1.05) == {"do_sample": True, "temperature": 1.0, "top_p": 0.95,
                                                 "repetition_penalty": 1.05}
    assert P.think_decoding(top_p=0.9) == {"do_sample": True, "top_p": 0.9}
    for bad in ({"temperature": 0.0}, {"top_p": 0.0}, {"top_p": 1.5}, {"repetition_penalty": 0.9}):
        with pytest.raises(ValueError):
            P.think_decoding(**bad)


def test_the_flags_sample_a_thinking_row_with_a_seed_and_are_refused_elsewhere(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(G, "run", lambda args: seen.update(vars(args)) or 0)
    assert G.main(["--model", "m", "--thinking", "on", *CARD, "--out", "x.jsonl"]) == 0
    assert seen["seed"] == G.SAMPLE_SEED                                   # the default seed, stated in the row
    assert G.decoding_of(SimpleNamespace(**seen)) == P.think_decoding(1.0, 0.95, 1.05)
    seen.clear()
    assert G.main(["--model", "m", "--thinking", "on", *CARD, "--seed", "3", "--out", "x.jsonl"]) == 0
    assert seen["seed"] == 3
    seen.clear()
    assert G.main(["--model", "m", "--thinking", "on", "--out", "x.jsonl"]) == 0
    assert seen["seed"] is None and G.decoding_of(SimpleNamespace(**seen)) is None    # greedy, the row as before
    refused = (["--model", "m", "--thinking", "off", *CARD, "--out", "x.jsonl"],              # the no-think bar
               [*CARD, "--out", "x.jsonl"],                                                  # the shipped base
               ["--model", "m", "--thinking", "on", "--seed", "3", "--out", "x.jsonl"],      # a seed with nothing to draw
               ["--model", "m", "--thinking", "off", "--samples", "2", "--greedy-from", "g.jsonl",
                "--out", "d-samples.jsonl", *CARD])                                          # best-of-N's draw
    for argv in refused:
        with pytest.raises(SystemExit):
            G.main(argv)


def test_the_per_batch_seed_is_fixed_by_the_run_seed_and_the_batch_s_first_task():
    a, b = G.sample_seed(0, "HumanEval/0", 0), G.sample_seed(0, "HumanEval/1", 0)
    assert a == G.sample_seed(0, "HumanEval/0", 0) and a != b and 0 <= a < 2 ** 31
