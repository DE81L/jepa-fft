"""Row A35 K0's probe (`scripts/a35_probe.py`), its pure parts: per-row costs that add up to
`choose_thresholds`' cost, the pick and the STOP rule (shown firing on a head that is worse and not
on one that is better), the pooling under left padding, and the one-token answer words."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def probe():
    spec = importlib.util.spec_from_file_location("a35_probe", ROOT / "scripts" / "a35_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scores_for(labels, separation: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=labels.size) + separation * (labels * 2 - 1)
    return 1.0 / (1.0 + np.exp(-raw))


LABELS = np.random.default_rng(0).integers(0, 2, 2000)


def test_row_costs_add_up_to_the_threshold_choice():
    A = probe()
    s = scores_for(LABELS, 1.0, 1)
    got = A.price(s, LABELS)
    from jepa.mind.worth import choose_thresholds

    r = choose_thresholds(s, LABELS, exchange_rate=A.REJECT_RATE)
    assert abs(A.row_costs(s, LABELS, r["worth_reject"], A.REJECT_RATE).sum() - r["cost"]) < 1e-6
    assert abs(got["per_row"].sum() - got["cost"]) < 1e-6
    assert got["cost"] == pytest.approx(got["cost_reject"] + got["cost_consolidate"])


def test_the_pick_is_the_cheapest_and_stop_fires_only_on_a_clearly_worse_head():
    A = probe()
    linear = A.price(scores_for(LABELS, 1.5, 2), LABELS)
    better = A.price(scores_for(LABELS, 3.0, 3), LABELS)
    worse = A.price(scores_for(LABELS, 0.3, 4), LABELS)
    go = A.decide({"good": better, "bad": worse}, linear, n_boot=300, seed=0)
    assert go["pick"] == "good" and not go["stop"] and go["pick_minus_linear"]["hi"] < 0
    stop = A.decide({"bad": worse}, linear, n_boot=300, seed=0)
    assert stop["pick"] == "bad" and stop["stop"] and stop["pick_minus_linear"]["lo"] > 0


def test_pooling_reads_the_last_real_token_and_refuses_right_padding():
    torch = pytest.importorskip("torch")
    A = probe()
    h = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
    left = torch.tensor([[0, 1, 1], [1, 1, 1]])
    assert torch.equal(A.pool(h, left, "last"), h[:, -1, :])
    mean = A.pool(h, left, "mean")
    assert torch.allclose(mean[0], h[0, 1:].mean(dim=0)) and torch.allclose(mean[1], h[1].mean(dim=0))
    with pytest.raises(ValueError, match="left padding"):
        A.pool(h, torch.tensor([[1, 1, 0], [1, 1, 1]]), "last")


def test_features_read_the_decoder_and_the_head_at_the_last_position_only():
    """The full forward is never called: it computes every position's logits over the vocabulary,
    which is what ran K0's first attempt out of memory (2026-10-02). The fake LM's own __call__ raises."""
    torch = pytest.importorskip("torch")
    import contextlib
    from types import SimpleNamespace

    A = probe()
    d, vocab, n_layers = 4, 6, 3

    class Enc(dict):
        def to(self, device):
            return self

    class Tok:
        padding_side, pad_token_id, eos_token = "left", 0, "<e>"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "Q " + msgs[0]["content"]

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=8,
                     add_special_tokens=False):
            ids = [[1 + len(w) % 5 for w in t.split()][:max_length] for t in texts]
            width = max(len(x) for x in ids)
            pad = [[0] * (width - len(x)) + x for x in ids]
            mask = [[0] * (width - len(x)) + [1] * len(x) for x in ids]
            return Enc(input_ids=torch.tensor(pad), attention_mask=torch.tensor(mask))

    class Decoder(torch.nn.Module):
        def forward(self, input_ids=None, attention_mask=None, output_hidden_states=False):
            h = [input_ids.float().unsqueeze(-1).repeat(1, 1, d) * (k + 1) for k in range(n_layers + 1)]
            return SimpleNamespace(hidden_states=tuple(h), last_hidden_state=h[-1])

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.lm_head, self.device = Decoder(), torch.nn.Linear(d, vocab), "cpu"

        def forward(self, *a, **k):
            raise AssertionError("the full forward computes every position's logits")

    reader = SimpleNamespace(tok=Tok(), lm=LM(), adapters_off=contextlib.nullcontext)
    texts = ["I keep bees", "haha", "my sister lives in Oslo now"]
    feats, margin = A.features(reader, texts, prompted=True, layers=(1, 3), batch=2, max_len=8, yes=2, no=3)
    assert set(feats) == {(1, "last"), (1, "mean"), (3, "last"), (3, "mean")}
    assert all(v.shape == (3, d) for v in feats.values()) and margin.shape == (3,)
    plain, none = A.features(reader, texts, prompted=False, layers=(1,), batch=3, max_len=8, yes=2, no=3)
    assert none is None and plain[(1, "last")].shape == (3, d)


def test_b2_needs_the_whole_interval_below_zero_and_no_more_refused_facts(tmp_path):
    A = probe()
    y = np.array([1] * 150 + [0] * 150)
    cells = ["plain"] * 150 + ["meta"] * 150
    cuts = {"reject": 0.5, "consolidate": 0.5}
    good = np.where(y == 1, 0.9, 0.1)                          # a head that separates
    lin = scores_for(y, 0.6, 5)                               # a linear gate that half separates
    got = A.b2(good, lin, y, cells, cuts, cuts, n_boot=300, seed=0)
    assert got["passes"] and got["cost_ok"] and got["head_minus_linear"]["hi"] < 0
    assert set(got["cells"]) == {"plain", "meta"}
    # A head no better than the linear one does not pass the cost clause.
    same = A.b2(lin, lin, y, cells, cuts, cuts, n_boot=300, seed=0)
    assert not same["cost_ok"]
    # A head that refuses more facts at the write than the linear gate + 0.02 fails the second clause.
    strict = A.b2(good, lin, y, cells, {"reject": 0.95, "consolidate": 0.95}, cuts, n_boot=300, seed=0)
    assert not strict["facts_refused_ok"] and not strict["passes"]
    rows = [{"id": "h1", "text": "I keep bees.", "label": "remember", "cell": "plain"},
            {"id": "h2", "text": "haha", "label": "not", "cell": "reaction"},
            {"id": "h3", "text": "What rhymes with orange?", "label": "report", "cell": "either"}]
    path = tmp_path / "held.jsonl"
    path.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows))
    assert [(h["id"], h["label"]) for h in A.heldout_lines(path)] == [("h1", 1), ("h2", 0)]


def test_the_constrained_write_cut_refuses_no_more_facts_than_allowed():
    A = probe()
    y = np.array([1] * 100 + [0] * 100)
    s = scores_for(y, 1.0, 3)
    free = A.choose_thresholds(s, y, exchange_rate=A.REJECT_RATE)
    tight = A.constrained_write_cut(s, y, max_refused=0.02)
    assert tight["facts_refused"] <= 0.02 and tight["cut"] <= free["worth_reject"] + 1e-12
    assert tight["cost"] >= free["cost"] - 1e-9, "a constraint cannot buy a cheaper cut"
    # The mutant: with no constraint the cut is the unconstrained one.
    loose = A.constrained_write_cut(s, y, max_refused=1.0)
    assert abs(loose["cost"] - free["cost"]) < 1e-9


def test_the_answer_words_must_be_one_token():
    A = probe()

    class Tok:
        def encode(self, word, add_special_tokens=False):
            return [7] if word == "Yes" else [8, 9]

    assert A.single_token(Tok(), "Yes") == 7
    with pytest.raises(SystemExit, match="one"):
        A.single_token(Tok(), "No")
