"""The thinking budget closes an open block for a --model row exactly as for the shipped base (`base_think_generate`
is the one call both make): a tiny random model under Qwen3's tokenizer, whose think tags are one id each, with the
block opened in the prompt and a small budget, must have its block closed by the early-stop text; the mutant without
the budget never closes it. torch and the cached tokenizer: under the lock."""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import bench_product as P  # noqa: E402
import codegen as G  # noqa: E402

TOKENIZER = "Qwen/Qwen3-1.7B"


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as exc:  # noqa: BLE001  no cached tokenizer here
        pytest.skip(f"{TOKENIZER} is not cached: {exc}")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                                   tie_word_embeddings=True, eos_token_id=tok.eos_token_id,
                                   pad_token_id=tok.pad_token_id)
    lm = transformers.Qwen2ForCausalLM(cfg).eval()
    open_id = tok("<think>", add_special_tokens=False)["input_ids"][0]
    state = {"opens": True}

    def opens_a_block(module, args, kwargs, output):
        # Qwen3's shape: the model's first generated token is <think>; the rest stays random. The prefill is the call
        # fed the whole prompt (generate keeps only the last position's logits, so their length cannot tell the steps
        # apart). Off (``state["opens"]`` False), the model writes no tag of its own: the prefilling templates' shape.
        ids = kwargs.get("input_ids")
        if state["opens"] and ids is not None and ids.shape[1] > 1:
            output.logits[:, -1, open_id] += 1e4
        return output
    lm.register_forward_hook(opens_a_block, with_kwargs=True)
    return SimpleNamespace(tok=tok, lm=lm, device="cpu", adapters_off=contextlib.nullcontext, open_id=open_id,
                           state=state)


def test_the_check_passes_qwen3s_tokenizer_and_the_budget_closes_an_open_block(tiny):
    import torch

    got = G.thinking_row_check(tiny.tok, TOKENIZER)
    assert got["switch"] == "enable_thinking" and got["think_ids"][0] == tiny.open_id and got["budget"] == 1536
    out = P.base_think_generate(tiny, ["What is 2 + 2?"], budget=6, answer_tokens=8)
    assert len(out) == 1 and out[0]["think_forced"] is True, out
    assert out[0]["think_tokens"] is not None and "limited time" in out[0]["reply"]      # the early-stop text closed it
    # the mutant: the same model decoded with no budget never closes the block it opened
    enc = tiny.tok([P.base_chat_text(tiny.tok, "What is 2 + 2?", thinking=True)], return_tensors="pt",
                   add_special_tokens=False)
    with torch.no_grad():
        ids = tiny.lm.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tiny.tok.pad_token_id,
                               eos_token_id=[])
    free = ids[0, enc["input_ids"].shape[1]:].tolist()
    assert free[0] == tiny.open_id and got["think_ids"][1] not in free, "the mutant closed its block by itself"


def test_a_block_the_template_opened_in_the_prompt_is_closed_by_the_budget_too(tiny, monkeypatch):
    """Qwen3.5, MiniCPM5 and Granite 4.2 prefill ``<think>`` when thinking is on, so the open tag is in the prompt and
    no open id is ever generated. The budget must still close the block (the defect the 2026-10-30 audit found)."""
    import jepa.mind.bridge as B

    tiny.state["opens"] = False
    try:
        plain = P.base_chat_text
        monkeypatch.setattr(P, "base_chat_text", lambda tok, p, **kw: plain(tok, p, **kw) + "<think>\n")
        assert P.prompt_opens_block(P.base_chat_text(tiny.tok, "x", thinking=True))
        assert not P.prompt_opens_block(plain(tiny.tok, "x", thinking=True))      # Qwen3 prefills nothing
        out = P.base_think_generate(tiny, ["What is 2 + 2?"], budget=6, answer_tokens=8)
        assert out[0]["think_forced"] is True and "limited time" in out[0]["reply"], out
        assert isinstance(out[0]["think_tokens"], int) and out[0]["think_tokens"] >= 6
    finally:
        tiny.state["opens"] = True
    # the processor alone, on the same shape: without the flag it never reads the row as open (the old behaviour,
    # the mutant), with it the row is closed at the budget
    import torch
    open_id, close_id, early = B.think_budget_ids(tiny.tok)
    width, budget = 5, 3
    prompt = torch.tensor([[1, 2, 3, open_id, 4]])                       # the prompt ends inside a block
    for flag, expect in ((None, {}), ([True], {0: budget})):
        proc, _ = B._think_budget_processor(width, budget, open_id, close_id, early, set(), prompt_opened=flag)
        ids = prompt
        for step in range(budget + 1):
            scores = torch.zeros((1, len(tiny.tok)))
            proc(ids, scores)
            ids = torch.cat([ids, torch.tensor([[50 + step]])], dim=1)
        assert proc.forced == expect, (flag, proc.forced)


def test_a_sampled_row_still_closes_the_block_at_the_budget_and_records_its_decoding(tiny):
    """The sampled thinking row (2026-11-04): with a card's decoding laid over the greedy kwargs the budget's forced
    close still lands (a one-token draw), the result carries the decoding and the seed, the same seed draws the same
    reply, and the greedy call's result carries no decoding field, so every earlier row's file is unchanged."""
    dec = P.think_decoding(1.0, 0.95, 1.05)
    a = P.base_think_generate(tiny, ["What is 2 + 2?"], budget=6, answer_tokens=8, decoding=dec, seed=0)
    b = P.base_think_generate(tiny, ["What is 2 + 2?"], budget=6, answer_tokens=8, decoding=dec, seed=0)
    assert a[0]["think_forced"] is True and "limited time" in a[0]["reply"], a
    assert a[0]["decoding"] == dec and a[0]["seed"] == 0 and a[0]["reply"] == b[0]["reply"]
    greedy = P.base_think_generate(tiny, ["What is 2 + 2?"], budget=6, answer_tokens=8)
    assert "decoding" not in greedy[0] and "seed" not in greedy[0]


def test_the_repeat_stop_closes_a_looping_block_before_the_budget_and_says_so(tiny, monkeypatch):
    """The repeat-stop attempt (2026-11-04): with a detector that fires once 16 tokens are generated, the block is
    closed well before a budget of 60, the result says ``repeat_stopped`` and ``think_forced``; without the detector the
    same call runs to the budget as before, with no such field."""
    fired = []

    def detector(row, **params):
        fired.append(len(row))
        return len(row) >= 16
    monkeypatch.setattr(P, "repeat_detector", detector)
    got = P.base_think_generate(tiny, ["What is 2 + 2?"], budget=60, answer_tokens=8, repeat_stop=P.REPEAT_STOP)
    assert got[0]["repeat_stopped"] is True and got[0]["think_forced"] is True and got[0]["repeat_stop"] == P.REPEAT_STOP
    assert "limited time" in got[0]["reply"] and got[0]["think_tokens"] < 60, got[0]
    assert fired and all(n % 16 == 0 for n in fired)                 # read every repeat_every steps, never at step 0
    plain = P.base_think_generate(tiny, ["What is 2 + 2?"], budget=60, answer_tokens=8)
    assert "repeat_stopped" not in plain[0] and plain[0]["think_forced"] is True and plain[0]["think_tokens"] >= 60


BEFORE_FIX = "d592fe0"     # bridge.py before prompt_opened existed; the default path must behave as it did


def test_the_default_path_of_the_budget_processor_is_the_product_s_unchanged(tiny):
    """The live chat verb loads bridge.py. With ``prompt_opened`` left None, the processor's reads and forced scores
    are identical, step for step, to the processor before the flag existed (loaded from git), for a row that opened
    its own block and one that never did."""
    import subprocess
    import types

    import torch
    import jepa.mind.bridge as B

    got = subprocess.run(["git", "-C", str(ROOT), "show", f"{BEFORE_FIX}:src/jepa/mind/bridge.py"],
                         capture_output=True, text=True)
    if got.returncode:
        pytest.skip(f"bridge.py at {BEFORE_FIX} is not in this checkout's history")
    old = types.ModuleType("jepa.mind.bridge_before")
    old.__file__ = str(ROOT / "src" / "jepa" / "mind" / "bridge.py")
    old.__package__ = "jepa.mind"                      # its relative imports resolve against the installed package
    sys.modules[old.__name__] = old                    # its dataclasses look their module up by name
    try:
        exec(compile(got.stdout, "bridge_before.py", "exec"), old.__dict__)
    finally:
        sys.modules.pop(old.__name__, None)
    assert "prompt_opened" not in got.stdout
    open_id, close_id, early = B.think_budget_ids(tiny.tok)
    width, budget, V = 4, 3, len(tiny.tok)
    rows = torch.tensor([[1, 2, 3, 4, open_id, 7, 8], [1, 2, 3, 4, 9, 7, 8]])    # one opened a block, one never did
    new_p, _ = B._think_budget_processor(width, budget, open_id, close_id, early, {0})
    old_p, _ = old._think_budget_processor(width, budget, open_id, close_id, early, {0})
    for step in range(len(early) + 2):
        ids = torch.cat([rows, torch.full((2, step), 60)], dim=1) if step else rows
        a, b = torch.zeros((2, V)), torch.zeros((2, V))
        a, b = new_p(ids, a), old_p(ids, b)
        assert torch.equal(a, b) and new_p.forced == old_p.forced, step
    assert new_p.forced == {0: 3}                                           # and the opened row was closed, as before
