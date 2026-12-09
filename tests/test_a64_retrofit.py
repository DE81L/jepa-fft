"""a64_retrofit: the paper's task built as the paper builds it, held out by assertion, and read with a decoration
control that can fail. With torch: one loop of the untrained wrapper is the base exactly, the trained count is the
paper's 6,007,425 on Qwen2.5-0.5B's shape, a few steps learn a row, and the adapters come off cleanly."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import a64_retrofit as A  # noqa: E402


def test_a_question_needs_exactly_its_depth():
    for depth in (1, 5, 14):
        inst = A.instance(16, depth, A.seed_for(0, "test", depth, 3))
        seen = [A.walk(inst, t) for t in range(depth + 1)]
        assert len(set(seen)) == depth + 1                          # no shorter walk reaches the answer
        assert sorted(inst["order"]) == list(range(16)) and set(inst["mapping"]) == set(range(16))
    with pytest.raises(ValueError):
        A.instance(16, 16, 0)
    p = A.prompt_of(A.instance(16, 3, 7))
    assert p.endswith("Apply f exactly 3 times.\nWhat is the final value?\nAnswer:") and p.count(" -> ") == 16
    assert A.seed_for(0, "test", 2, 5) != A.seed_for(0, "train", 2, 5) != A.seed_for(0, "val", 2, 5)


def test_a_held_out_question_shown_in_another_order_is_still_a_leak():
    train = A.rows("train", range(1, 3), 4, 20260702)
    held = A.rows("test", range(1, 3), 4, 0)
    assert A.assert_disjoint(train, held) == {"train_questions": 8, "held_out": 8, "shared": 0}
    moved = dict(train[0], order=list(reversed(train[0]["order"])))
    with pytest.raises(SystemExit, match="1 held-out"):
        A.assert_disjoint(train, held + [moved])


def _evals(final_right: bool, mutant_right: bool, base_right: bool = False) -> list[dict]:
    return [{"depth": d, "right": [final_right] * 14, "base": base_right and d == 1,
             "mutant": None if d == 1 else mutant_right} for d in range(1, 15) for _ in range(4)]


def test_the_decoration_control_fails_a_loop_that_does_nothing():
    """A wrapper whose answer does not need the carried state keeps it when the state is reset: decoration."""
    working = A.reading(_evals(True, False), trained=8, loops=14)
    assert working["pooled"]["value"] == 1.0 and working["mutant"]["from_depth_2"]["value"] == 0.0
    identity = {"holds": True}
    preserved = {"ratio": 1.01}
    assert A.verdict(working, preserved, identity) == {"identity": True, "installs": True, "not_decoration": True,
                                                       "preserves": True, "passes": True}
    decoration = A.reading(_evals(True, True), trained=8, loops=14)
    assert not A.verdict(decoration, preserved, identity)["not_decoration"]
    assert not A.verdict(decoration, preserved, identity)["passes"]
    assert not A.verdict(working, {"ratio": 1.05}, identity)["passes"]                 # loop one lost the base
    assert not A.verdict(working, preserved, {"holds": False})["passes"]               # the identity first
    weak = A.reading(_evals(False, False), trained=8, loops=14)
    assert not A.verdict(weak, preserved, identity)["installs"]
    assert working["trained_depths"]["n"] == 32 and working["extrapolated_depths"]["n"] == 24
    assert working["paired_vs_floor"]["only_retrofit"] == 56 and working["floor"]["chance"] == 0.0625


def _torch():
    return pytest.importorskip("torch"), pytest.importorskip("transformers")


def _tiny(vocab: int = 64, layers: int = 4):
    torch, transformers = _torch()
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                                   tie_word_embeddings=True)
    lm = transformers.Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():   # behind the frozen final norm, a head at 0.02 caps the logits near +-0.6: nothing to learn
        lm.model.embed_tokens.weight.mul_(30.0)
    return lm


class _CharTok:
    """A stand-in tokenizer: one id a character, so prompts run on the tiny vocabulary."""

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) % 64 for c in text]}


def test_one_loop_of_the_untrained_wrapper_is_the_base_and_the_bridge_starts_as_the_identity():
    torch, _ = _torch()
    model = A.build_looped(_tiny(), split=(1, 3))
    ids = torch.randint(0, 64, (1, 20))
    with torch.no_grad():
        assert torch.equal(model(ids, 1, at=None)[0], model.lm(input_ids=ids).logits)
        s, p = torch.randn(1, 5, 32), torch.randn(1, 5, 32)
        assert torch.allclose(model.bridge(s, p), s)
        two = model(ids, 2)
        assert len(two) == 2 and not torch.equal(two[1], model(ids, 2, reset_last=True)[1])
    held = A.rows("test", range(1, 3), 2, 0)
    assert A.identity_check(model, _CharTok(), held, device="cpu", dtype="float32")["holds"]
    # The check's own mutants: a wiring fault (the wrapper's logits off by 1%), and adapters that do not start at zero,
    # are each no longer the base.
    forward = model.forward
    model.forward = lambda ids, loops, **kw: [o * 1.01 for o in forward(ids, loops, **kw)]
    assert not A.identity_check(model, _CharTok(), held, device="cpu", dtype="float32")["holds"]
    del model.forward
    with torch.no_grad():
        for m in model.modules():
            if type(m).__name__ == "LoRALinear":
                m.b.weight.fill_(0.1)
    assert not A.identity_check(model, _CharTok(), held, device="cpu", dtype="float32")["holds"]


def test_the_trained_count_is_the_papers_on_qwen25_05bs_shape():
    torch, transformers = _torch()
    cfg = transformers.Qwen2Config(vocab_size=151936, hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                                   num_attention_heads=14, num_key_value_heads=2, tie_word_embeddings=True)
    with torch.device("meta"):
        lm = transformers.Qwen2ForCausalLM(cfg)
    counts = A.param_counts(A.build_looped(lm))
    assert counts == {"trained": 6_007_425, "lora": 4_399_104, "bridge": 1_608_321, "paper": 6_007_425}


def test_a_few_steps_learn_a_row_and_the_adapters_come_off_cleanly(monkeypatch):
    torch, _ = _torch()
    model = A.build_looped(_tiny(), split=(1, 3))
    ids = torch.randint(0, 64, (1, 30))
    with torch.no_grad():
        base = model.lm(input_ids=ids).logits
    one = A.instance(16, 2, 11)
    monkeypatch.setattr(A, "stage_rows", lambda stage, per_depth: [one])
    stage = {"name": "t", "loops": 2, "steps": 60, "lr": 1e-2, "prelude_x": 10.0, "seed": 1}
    got = A.train_stage(model, stage, _CharTok(), list(range(16)), device="cpu", per_depth=1, steps_scale=1.0,
                        log_every=1000)
    assert got["steps"] == 60 and got["loss_last_tenth"] < 0.5 * got["loss_first_tenth"]
    with torch.no_grad():
        with model.adapters_off():
            assert torch.equal(model(ids, 1, at=None)[0], base)        # the floor is the base, untouched
        assert not torch.equal(model(ids, 1, at=None)[0], base)        # and the trained wrapper is not
    evals = A.evaluate(model, _CharTok(), list(range(16)), [one], device="cpu", loops=3)
    assert evals[0]["right"][:2] == [True, True] and evals[0]["mutant"] in (True, False)
