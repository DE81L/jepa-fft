"""Tests for `scripts/a60c_pretrain.py` (row A60c): the model, the scoring, the floors, the C2 projection, resume.

The numpy tests run on the system interpreter. The torch tests (the tiny decoder, the optimizer
split, the compile fallback and resume) skip without torch; on the VPS they run under the heavy lock.

Mutant checks of the controls:
- C2 must say "not on course" for a curve that flattens above the target (the registered mutant),
  with and without noise, and "on course" for one that reaches it inside the budget;
- the scorer, fed a model that knows the next token, must charge only that model's loss, so an
  input/target misalignment would show as a large excess;
- a resumed run must end on the same weights as an uninterrupted one.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _script("a60c_pretrain")

TINY = P.Shape(vocab=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=48, seq_len=16)


# ---- the registered shape ----------------------------------------------------------------------------


def test_registered_shape_is_75m_plus_25m():
    c = P.param_counts(P.REGISTERED)
    assert P.REGISTERED.d_model == 768 and P.REGISTERED.n_layers == 12
    assert (P.REGISTERED.n_heads, P.REGISTERED.n_kv_heads, P.REGISTERED.ffn_hidden) == (12, 4, 2048)
    assert P.REGISTERED.vocab == 32_768 and P.REGISTERED.seq_len == 1024
    assert c["embedding"] == 32_768 * 768
    assert 74e6 < c["non_embedding"] < 77e6  # "about 75M non-embedding"
    assert 24e6 < c["embedding"] < 26e6  # "plus 25M embedding"


# ---- scoring ---------------------------------------------------------------------------------------------


def test_chunk_spans_cover_every_target_once():
    assert P.chunk_spans(10, 4) == [(0, 4), (4, 4), (8, 2)]
    assert P.chunk_spans(4, 4) == [(0, 4)]
    with pytest.raises(ValueError):
        P.chunk_spans(0, 4)


def test_uniform_model_costs_log2_vocab_per_token():
    """A model that is uniform over V ids pays log2(V) bits for every token, so bits per byte is tokens·log2(V)/bytes."""
    V = 50
    docs = [list(range(1, 8)), list(range(3, 30)), [5]]

    def nll(x, y):
        return np.full(x.shape, math.log(V))

    bits = P.score_docs(nll, docs, prefix_id=0, max_len=4, batch_size=3)
    assert np.allclose(bits, [len(d) * math.log2(V) for d in docs])
    nbytes = np.array([20, 70, 3])
    assert P.bpb(bits, nbytes) == pytest.approx(sum(len(d) for d in docs) * math.log2(V) / 93)


def _next_token_oracle(V: int, p: float):
    """A model that puts p on (input + 1) mod V and spreads the rest: it knows the next token only if the scorer aligns inputs and targets."""
    def nll(x, y):
        right = (y == (x + 1) % V)
        return np.where(right, -math.log(p), -math.log((1 - p) / (V - 1)))
    return nll


def test_scorer_aligns_inputs_and_targets_across_chunks():
    V, p, prefix = 30, 0.9, 7
    # each document counts up from prefix + 1, so every token, the first included, is the oracle's next token
    docs = [[(prefix + 1 + k) % V for k in range(n)] for n in (1, 5, 9, 23)]
    for max_len in (1, 3, 4, 50):
        bits = P.score_docs(_next_token_oracle(V, p), docs, prefix, max_len=max_len, batch_size=2)
        assert np.allclose(bits, [len(d) * -math.log2(p) for d in docs]), max_len


def test_scorer_misalignment_would_show():
    """The mutant: feed the oracle targets equal to inputs (an off-by-one scorer) and the cost explodes."""
    V, p, prefix = 30, 0.9, 7
    docs = [[(prefix + 1 + k) % V for k in range(12)]]
    good = P.score_docs(_next_token_oracle(V, p), docs, prefix, max_len=4)
    broken = P.score_docs(lambda x, y: _next_token_oracle(V, p)(x, x), docs, prefix, max_len=4)
    assert broken[0] > 10 * good[0]


def test_scorer_halves_the_batch_on_out_of_memory():
    V = 40
    docs = [list(range(1, n)) for n in (5, 9, 17, 30, 3)]
    calls = []

    def nll(x, y):
        calls.append(x.shape[0])
        if x.shape[0] > 2:
            raise MemoryError("CUDA out of memory")
        return np.where(y >= 0, np.log(V) + 0.01 * x, 0.0)

    bits = P.score_docs(nll, docs, 0, max_len=4, batch_size=8, is_oom=lambda e: isinstance(e, MemoryError))
    ref = P.score_docs(lambda x, y: np.where(y >= 0, np.log(V) + 0.01 * x, 0.0), docs, 0, max_len=4, batch_size=1)
    assert np.allclose(bits, ref)
    assert max(c for c in calls if c <= 2) == 2
    with pytest.raises(MemoryError):  # without an OOM handler the error is not swallowed
        P.score_docs(nll, docs, 0, max_len=4, batch_size=8)


def test_bootstrap_interval_brackets_the_estimate_and_is_seeded():
    rng = np.random.default_rng(0)
    nbytes = rng.integers(100, 5000, size=300)
    bits = nbytes * rng.uniform(0.8, 1.4, size=300)
    lo, hi = P.bootstrap_ratio(bits, nbytes, 500, "k")
    assert lo < P.bpb(bits, nbytes) < hi
    assert P.bootstrap_ratio(bits, nbytes, 500, "k") == [lo, hi]
    d = P.paired_diff(bits, bits * 0.9, nbytes, 500, "k")
    assert d["diff"] > 0 and d["ci95"][0] > 0


# ---- the unigram floor -------------------------------------------------------------------------------


def test_unigram_add_one_probabilities_and_bits():
    lp = P.unigram_log2p(np.array([3, 1, 0]))
    assert np.allclose(2 ** lp, [4 / 7, 2 / 7, 1 / 7])
    bits = P.unigram_doc_bits([[0, 2], [1]], lp)
    assert np.allclose(bits, [-math.log2(4 / 7) - math.log2(1 / 7), -math.log2(2 / 7)])


def test_shard_counts_stop_at_n_tokens_in_stream_order():
    a = np.array([0, 1, 1, 2, 2, 2], dtype=np.uint16)
    b = np.array([3, 3, 3, 3], dtype=np.uint16)
    counts, n = P.shard_counts([a, b], vocab=5, n_tokens=8, step=3)
    assert n == 8 and counts.tolist() == [1, 2, 3, 2, 0]
    counts, n = P.shard_counts([a, b], vocab=5, n_tokens=100)
    assert n == 10 and counts.sum() == 10


# ---- C1, C2, C3 ----------------------------------------------------------------------------------------


def test_last_hour_counts_only_steps_ending_in_the_window():
    log = [[k, 100 * k, 1000.0 * k, 1000.0, 100, 3.0] for k in range(1, 8)]  # a step every 1,000 s, 100 tokens each
    r = P.last_hour(log)
    # the run ends at 7,000 s: the steps ending at 4,000 to 7,000 s are in the window
    assert r["steps"] == 4 and r["tokens_per_s"] == pytest.approx(0.1) and r["full_hour"]
    assert P.last_hour([]) is None
    short = P.last_hour(log[:2])
    assert not short["full_hour"] and short["steps"] == 2


def _curve(E, B, beta, ds, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [{"tokens": float(d), "bpb": E + B * (d / 1e9) ** -beta + noise * rng.standard_normal()} for d in ds]


DS = np.arange(20e6, 360e6, 20e6)  # every 20M tokens up to 340M, as a 6-hour run might read


def test_power_law_fit_recovers_a_clean_curve():
    pts = [p for p in _curve(0.9, 0.12, 0.45, DS) if p["tokens"] > 50e6]
    fit = P.fit_power_law([p["tokens"] for p in pts], [p["bpb"] for p in pts])
    assert fit["ok"] and fit["E"] == pytest.approx(0.9, abs=1e-3) and fit["beta"] == pytest.approx(0.45, rel=1e-2)
    d = P.tokens_to_reach(fit, 1.0)
    assert d == pytest.approx(1e9 * (0.12 / 0.1) ** (1 / 0.45), rel=1e-2)
    assert P.tokens_to_reach(fit, 0.85) == math.inf
    # a tiny β with E just under the target overflows a Python float: it reads as never, not as a crash
    assert P.tokens_to_reach({"ok": True, "E": 0.9998, "B": 0.3, "beta": 0.01, "D_scale": 1e9}, 1.0) == math.inf


def test_c2_mutant_a_curve_that_flattens_above_the_target_is_not_on_course():
    target, tps = 1.05, 15_000.0  # 48 h at 15k tokens/s is 2.6B tokens
    for noise in (0.0, 0.004):
        c2 = P.project_c2(_curve(target + 0.08, 0.3, 0.5, DS, noise=noise), target, tps)
        assert c2["assessable"] and c2["on_course"] is False, (noise, c2)


def test_c2_a_curve_that_reaches_the_target_in_budget_is_on_course():
    target, tps = 1.05, 15_000.0
    budget = tps * 48 * 3600
    # E below the target, and the curve meets it at a third of the budget
    E, beta = 0.85, 0.5
    B = (target - E) * (budget / 3 / 1e9) ** beta
    c2 = P.project_c2(_curve(E, B, beta, DS, noise=0.002), target, tps)
    assert c2["on_course"] is True and c2["tokens_to_target"] < budget
    # the same shape, meeting it only at three times the budget, is not on course
    B_late = (target - E) * (3 * budget / 1e9) ** beta
    late = P.project_c2(_curve(E, B_late, beta, DS), target, tps)
    assert late["on_course"] is False and late["tokens_to_target"] > budget


def test_c2_needs_four_readings_after_50m_and_a_target():
    c2 = P.project_c2(_curve(0.8, 0.3, 0.5, [20e6, 40e6, 60e6, 80e6, 100e6]), 1.0, 1e4)
    assert c2["n_points"] == 3 and not c2["assessable"] and c2["on_course"] is False
    assert P.project_c2(_curve(0.8, 0.3, 0.5, DS), None, 1e4)["on_course"] is False
    assert P.project_c2(_curve(0.8, 0.3, 0.5, DS), 1.0, None)["on_course"] is False


def test_c2_a_reading_already_below_the_target_is_on_course():
    pts = _curve(0.5, 0.3, 0.5, DS)
    c2 = P.project_c2(pts, target=pts[-1]["bpb"] + 1e-6, tokens_per_s=1e4)
    assert c2["on_course"] and c2["reached_at_tokens"] == pts[-1]["tokens"]


def test_c2_controls_pass_on_a_real_shaped_curve():
    ctl = P.c2_controls(_curve(0.95, 0.15, 0.4, DS, noise=0.003), 1.05, 15_000.0)
    assert ctl["pass"] and ctl["flattens_above_target"]["got"] is False and ctl["reaches_at_half_budget"]["got"] is True
    # with too few readings of its own, the controls use a synthetic grid and still run
    assert P.c2_controls(_curve(0.95, 0.15, 0.4, [20e6, 40e6]), 1.05, 15_000.0)["pass"]


def test_c3_is_half_a_bit_below_the_unigram_floor():
    assert P.c3_reading(1.5, 2.1)["pass"] and not P.c3_reading(1.7, 2.1)["pass"]
    assert P.c3_reading(None, 2.1) == {"assessable": False, "pass": False}


# ---- the data order -------------------------------------------------------------------------------------


def test_windows_are_seeded_never_cross_shards_and_run_out():
    a = np.arange(0, 50, dtype=np.uint16)
    b = np.arange(100, 133, dtype=np.uint16)
    w = P.Windows([a, b], seq_len=8, seed=3)
    assert len(w) == (50 - 1) // 8 + (33 - 1) // 8
    batch = w.batch(0, len(w))
    for row in batch:  # contiguous, and inside one shard
        assert np.all(np.diff(row) == 1)
    starts = sorted(int(r[0]) for r in batch)
    assert len(set(starts)) == len(w)  # each window once
    assert np.array_equal(P.Windows([a, b], 8, 3).order, w.order)
    assert not np.array_equal(P.Windows([a, b], 8, 4).order, w.order)
    with pytest.raises(IndexError):
        w.batch(len(w) - 1, 2)


# ---- the micro-batch probe -------------------------------------------------------------------------


def test_probe_takes_the_largest_micro_batch_that_fits():
    def try_fn(b):
        if b > 8:
            raise RuntimeError("CUDA out of memory. Tried to allocate")
        return b * 100

    oom = lambda e: "out of memory" in str(e)  # noqa: E731
    b, log = P.probe_micro_batch([16, 8, 4, 2, 1], try_fn, fits=lambda peak: peak <= 1000, oom=oom)
    assert b == 8 and log[0]["result"] == "out of memory"
    b, _ = P.probe_micro_batch([16, 8, 4, 2, 1], try_fn, fits=lambda peak: peak <= 500, oom=oom)
    assert b == 4

    def broken(b):
        raise RuntimeError("inductor failed")

    with pytest.raises(RuntimeError, match="inductor"):
        P.probe_micro_batch([4, 2], broken, fits=lambda p: True, oom=oom)


# ---- the report -------------------------------------------------------------------------------------------


def _state(done=True):
    pts = [{"tokens": 0, "step": 0, "train_s": 0.0, "bpb": 3.4, "ci95": [3.3, 3.5], "n_docs": 3}]
    pts += [{**p, "step": int(p["tokens"] // 131072), "train_s": p["tokens"] / 15000, "ci95": [p["bpb"] - .01, p["bpb"] + .01],
             "n_docs": 3} for p in _curve(0.95, 0.15, 0.4, DS)]
    log = [[k, 131072 * k, 8.7 * k, 8.7, 131072, 3.0] for k in range(1, int(pts[-1]["step"]) + 1)]
    return {"step": pts[-1]["step"], "tokens": pts[-1]["tokens"], "train_s": log[-1][2], "wall_s": log[-1][2] * 1.1,
            "data_pos": 0, "points": pts, "step_log": log, "init": pts[0], "done": done,
            "stop_reason": "budget" if done else None, "runs": [{"from_step": 0, "micro_batch": 4, "compiled": True}],
            "peak_vram_mib": 5000, "final_doc_bits": [10.0, 20.0, 30.0] if done else None, "oom_retries": 0}


def _ctx():
    return {"refs": {"gpt2": {"role": "target (C2)", "bpb": 1.05, "ci95": [1.04, 1.06], "doc_bits": [11.0, 19.0, 33.0]},
                     "nanowhale-100m-base": {"role": "nearest", "bpb": None, "error": "would not load"}},
            "unigram": {"bpb": 2.3, "ci95": [2.28, 2.32]}, "heldout_bytes": [10, 20, 30],
            "data": {}, "heldout": {"n_docs": 3}}


def test_report_reads_c1_c2_c3_and_writes_markdown(tmp_path):
    cfg = P.TrainConfig(n_boot=50)
    rep = P.build_report(_state(), _ctx(), cfg)
    assert rep["status"] == "done"
    assert rep["c1"]["tokens_per_s"] == pytest.approx(131072 / 8.7)
    assert rep["c2"]["controls"]["pass"] and rep["c2"]["holds"] is rep["c2"]["on_course"]
    assert rep["c3"]["pass"] and rep["verdict"]["final_bpb"] == rep["curve"][-1]["bpb"]
    assert rep["final_vs_refs"]["gpt2"]["diff"] == pytest.approx((60 - 63) / 60)
    json.dumps(rep)
    P.write_md(tmp_path / "a.md", rep)
    md = (tmp_path / "a.md").read_text()
    assert "C2, on course" in md and "not scored" in md
    running = P.build_report(_state(done=False), _ctx(), cfg)
    assert running["status"] == "running" and not running["c3"]["pass"] and running["verdict"]["reading"] == "not final"


def test_the_pilot_refuses_a_refs_file_without_gpt2_on_the_full_half(tmp_path):
    """C2 reads its target from the refs job, so the pilot must not start on a missing, partial or target-less file."""
    path = tmp_path / "refs.json"
    with pytest.raises(SystemExit, match="missing"):
        P.load_refs(path, "h")
    good = {"heldout": {"docs_sha256": "h"}, "limit_docs": None,
            "models": {"gpt2": {"scored": True, "bpb": 1.0, "ci95": [0.99, 1.01], "doc_bits": [1.0]},
                       "nanowhale-100m-base": {"scored": False, "error": "would not load"}}}
    path.write_text(json.dumps(good))
    refs = P.load_refs(path, "h")
    assert refs["gpt2"]["bpb"] == 1.0 and refs["nanowhale-100m-base"]["error"] == "would not load"
    for bad in ({**good, "limit_docs": 20}, {**good, "heldout": {"docs_sha256": "other"}},
                {**good, "models": {"gpt2": {"scored": False, "error": "x"}}}):
        path.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            P.load_refs(path, "h")
    path.write_text(json.dumps({**good, "limit_docs": 20}))
    assert P.load_refs(path, "h", limit_docs=20)["gpt2"]["scored"]  # a smoke rehearsal reads its own partial file
    # the per-document bits line up only if both list the documents in the same order
    path.write_text(json.dumps({**good, "doc_bytes": [10, 20, 30]}))
    assert P.load_refs(path, "h", doc_bytes=[10, 20, 30])["gpt2"]["scored"]
    with pytest.raises(SystemExit, match="order"):
        P.load_refs(path, "h", doc_bytes=[20, 10, 30])


# ---- torch: the model, the optimizers, resume, the compile fallback -----------------------------------


def test_tiny_decoder_forward_backward_with_the_registered_parts():
    torch = pytest.importorskip("torch")
    m = P.build_decoder(TINY, seed=0)
    assert sum(p.numel() for p in m.parameters()) == P.param_counts(TINY)["total"]
    blk = m.blocks[0]
    hd = TINY.d_model // TINY.n_heads
    assert blk.wk.out_features == TINY.n_kv_heads * hd < blk.wq.out_features  # grouped-query attention
    assert blk.q_norm.weight.shape == (hd,) and blk.k_norm.weight.shape == (hd,)  # QK-norm
    assert blk.w1.out_features == blk.w3.out_features == TINY.ffn_hidden  # SwiGLU's gate and up
    assert not any(p.shape == (TINY.vocab, TINY.d_model) for n, p in m.named_parameters() if n != "tok_emb.weight")
    x = torch.randint(0, TINY.vocab, (3, TINY.seq_len))
    logits = m(x)
    assert logits.shape == (3, TINY.seq_len, TINY.vocab)
    loss = m(x[:, :-1], x[:, 1:])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    # tied: ids that never appear in the input still get a gradient, through the output layer
    absent = sorted(set(range(TINY.vocab)) - set(x.flatten().tolist()))
    assert absent and m.tok_emb.weight.grad[absent].abs().sum() > 0


def test_rope_depends_only_on_relative_position_and_is_wired_in():
    torch = pytest.importorskip("torch")
    cos, sin = P.rope_tables(32, 8, 10_000.0)
    q = torch.randn(1, 1, 1, 8).expand(1, 32, 1, 8)
    k = torch.randn(1, 1, 1, 8).expand(1, 32, 1, 8)
    rq, rk = P.apply_rope(q, cos, sin), P.apply_rope(k, cos, sin)
    dot = lambda t, s: float((rq[0, t, 0] * rk[0, s, 0]).sum())  # noqa: E731
    assert dot(5, 2) == pytest.approx(dot(20, 17), abs=1e-4)
    assert dot(5, 2) != pytest.approx(dot(5, 4), abs=1e-3)
    m = P.build_decoder(TINY, seed=0)
    x = torch.randint(0, TINY.vocab, (1, TINY.seq_len))
    with torch.no_grad():
        a = m(x)
        m.cos.fill_(1.0)
        m.sin.zero_()
        b = m(x)
    assert not torch.allclose(a, b)  # the model reads positions through the tables


def test_muon_on_hidden_matrices_adamw_on_embedding_and_norms():
    torch = pytest.importorskip("torch")
    m = P.build_decoder(TINY, seed=0)
    muon_p, adam_p, names = P.split_params(m)
    assert len(names["muon"]) == 7 * TINY.n_layers
    assert all(n.endswith(("wq.weight", "wk.weight", "wv.weight", "wo.weight", "w1.weight", "w2.weight", "w3.weight"))
               for n in names["muon"])
    assert "tok_emb.weight" in names["adamw"] and all(n == "tok_emb.weight" or "norm" in n for n in names["adamw"])
    assert {id(p) for p in muon_p}.isdisjoint({id(p) for p in adam_p})
    assert len(muon_p) + len(adam_p) == len(list(m.parameters()))
    muon, adamw = P.make_optimizers(m, muon_lr=0.02, adam_lr=0.004, momentum=0.95, device_type="cpu")
    assert isinstance(muon, torch.optim.Muon) and isinstance(adamw, torch.optim.AdamW)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    x = torch.randint(0, TINY.vocab, (2, TINY.seq_len))
    m(x[:, :-1], x[:, 1:]).backward()
    muon.step()
    adamw.step()
    moved = {n for n, p in m.named_parameters() if not torch.equal(p, before[n])}
    assert set(names["muon"]) <= moved and "tok_emb.weight" in moved
    assert P.optimizer_state_bytes(m) == 4 * (sum(p.numel() for p in muon_p) + 2 * sum(p.numel() for p in adam_p))


def _pilot(tmp, max_steps, **kw):
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    shards = [rng.integers(1, TINY.vocab, size=900).astype(np.uint16) for _ in range(2)]
    cfg = P.TrainConfig(shape=TINY, batch_tokens=4 * TINY.seq_len, micro_batch=2, warmup_steps=2, budget_s=1e9,
                        ckpt_s=1e9, eval_every=10 ** 9, eval_batch=2, compile=False, n_boot=20, log_every=1000,
                        max_steps=max_steps, **kw)
    held = [list(rng.integers(1, TINY.vocab, size=n)) for n in (20, 5, 40)]
    return P.Pilot(cfg, windows=P.Windows(shards, TINY.seq_len, seed=0), heldout_ids=held,
                   heldout_bytes=np.array([60, 15, 120]), eot_id=0, run_dir=tmp, device="cpu")


def test_resume_from_a_checkpoint_ends_on_the_same_weights(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    a = _pilot(tmp_path / "run", 3)
    assert a.run() == "max_steps" and a.ckpt_path.is_file() and not a.state["done"]
    b = _pilot(tmp_path / "run", 6)
    assert b.load() and b.state["step"] == 3
    assert b.run() == "max_steps"
    c = _pilot(tmp_path / "straight", 6)
    c.run()
    assert b.state["step"] == c.state["step"] == 6 and b.state["data_pos"] == c.state["data_pos"] == 24
    assert b.state["tokens"] == 6 * 4 * TINY.seq_len
    sb, sc = b.model.state_dict(), c.model.state_dict()
    for k in sc:
        assert torch.allclose(sb[k], sc[k], atol=1e-6, rtol=0), k
    assert [p["step"] for p in b.state["points"]] == [0, 3, 6]  # init, the stop at 3, the stop at 6
    assert len(b.state["step_log"]) == 6
    # a checkpoint trained with other settings is refused
    with pytest.raises(SystemExit):
        _pilot(tmp_path / "run", 9, muon_lr=0.05).load()


def test_a_failing_report_does_not_stop_training(tmp_path):
    pytest.importorskip("torch")
    p = _pilot(tmp_path, 2)
    calls = []

    def broken(state):
        calls.append(state["step"])
        raise ValueError("report bug")

    p.report = broken
    assert p.run() == "max_steps" and p.state["step"] == 2 and p.ckpt_path.is_file()
    assert calls  # it was tried, and the run went on


def test_compile_failure_falls_back_to_eager(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    p = _pilot(tmp_path, 1, )
    p.cfg.compile = True

    def broken_compile(model, **kw):
        def run(*a, **k):
            raise RuntimeError("inductor exploded")
        return run

    monkeypatch.setattr(torch, "compile", broken_compile)
    info = p.prepare()
    assert info["compiled"] is False and "inductor exploded" in info["compile_error"]
    assert p.step_model is p.model and p.micro == 2
