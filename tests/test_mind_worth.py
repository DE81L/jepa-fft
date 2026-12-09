"""``jepa.mind.worth``: the logistic gate over the key, its AUROC, and the threshold choice.

The three behaviours the brief names are each checked against the thing that would fake them:
separable data has to score near 1.0 *on held-out rows*; shuffled labels have to score near 0.5
on held-out rows while scoring well above it in sample, which is what makes the held-out number
mean something; and the chosen cut has to be the cheapest one by brute force before "it moves the
right way with the exchange rate" says anything.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from jepa.gate import auroc as gate_auroc
from jepa.mind.memory import LatentMemory, MemoryConfig
from jepa.mind.types import Encoded
from jepa.mind.worth import WorthScorer, auroc, choose_thresholds


def keys(n: int, d: int, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def separable(n: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit keys labelled by the side of a fixed hyperplane they fall on."""
    x = keys(n, d, seed)
    w = np.random.default_rng(99).standard_normal(d)
    return x, (x @ w > 0).astype(int)


# ----- the scorer --------------------------------------------------------------------------------


def test_separable_keys_are_separated_on_rows_the_fit_never_saw():
    x, y = separable(3000, 32, seed=0)
    scorer = WorthScorer().fit(x[:2000], y[:2000], l2=1e-3, seed=0)
    p = scorer.predict(x[2000:])
    assert scorer.meta["converged"] and scorer.d == 32
    assert p.shape == (1000,) and p.min() >= 0.0 and p.max() <= 1.0
    assert auroc(p, y[2000:]) > 0.995
    assert ((p > 0.5) == y[2000:].astype(bool)).mean() > 0.95


def test_shuffled_labels_score_at_chance_held_out_and_above_it_in_sample():
    x, y = separable(3000, 32, seed=1)
    shuffled = np.random.default_rng(5).permutation(y)
    # Few rows for the width on purpose: 400 rows in 32 dimensions leave plenty of noise to fit.
    scorer = WorthScorer().fit(x[:400], shuffled[:400], l2=1e-3, seed=0)
    # Held-out labels that are independent of the keys: whatever direction the fit found in the
    # noise, it ranks them at chance. (Against the *true* labels it would not be exactly 0.5: those
    # are a linear function of the key, and a random direction in 32 dimensions is never quite
    # orthogonal to it.)
    assert abs(auroc(scorer.predict(x[400:]), shuffled[400:]) - 0.5) < 0.05
    # The contrast that makes the line above a test: the same fit flatters itself on its own rows.
    assert auroc(scorer.predict(x[:400]), shuffled[:400]) > 0.6


def test_l2_shrinks_the_weights_and_the_fit_draws_no_random_numbers():
    x, y = separable(1500, 16, seed=2)
    loose = WorthScorer().fit(x, y, l2=1e-4, seed=0)
    tight = WorthScorer().fit(x, y, l2=1.0, seed=0)
    assert np.linalg.norm(tight.w) < 0.2 * np.linalg.norm(loose.w)
    # "Converged" has to mean the optimum of the *regularised* objective: its gradient vanishes there.
    for scorer, l2 in ((loose, 1e-4), (tight, 1.0)):
        z = (x - scorer.mean) / scorer.scale
        grad_w = z.T @ (scorer.predict(x) - y) / len(y) + l2 * scorer.w
        assert scorer.meta["converged"] and np.abs(grad_w).max() < 1e-6 and abs((scorer.predict(x) - y).mean()) < 1e-6
    again = WorthScorer().fit(x, y, l2=1e-4, seed=123)
    assert np.array_equal(again.w, loose.w) and again.b == loose.b  # a seed sweep of this fit is one run
    assert again.meta["seed"] == 123


def test_the_standardisation_travels_with_the_weights(tmp_path):
    x, y = separable(800, 16, seed=3)
    x = np.hstack([x * 7.0 + 3.0, np.full((800, 1), 2.5, np.float32)])  # off-centre, off-scale, one constant column
    scorer = WorthScorer().fit(x, y, l2=1e-2, seed=0)
    scorer.meta["encoder_id"] = "enc-a"
    assert np.isfinite(scorer.predict(x)).all() and auroc(scorer.predict(x), y) > 0.99
    path = tmp_path / "worth.bin"
    scorer.save(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["worth.bin"]
    back = WorthScorer.load(path)
    assert np.array_equal(back.predict(x), scorer.predict(x))
    assert back.meta == scorer.meta and back.meta["encoder_id"] == "enc-a" and back.d == 17
    assert back.predict(x[0]).shape == (1,)  # a single key may be passed as a vector


def test_bad_fits_are_refused():
    x, y = separable(100, 8, seed=4)
    with pytest.raises(ValueError, match="both classes"):
        WorthScorer().fit(x, np.ones(100))
    with pytest.raises(ValueError, match="0 or 1"):
        WorthScorer().fit(x, y * 2)
    with pytest.raises(ValueError):
        WorthScorer().fit(x, y[:50])
    with pytest.raises(RuntimeError):
        WorthScorer().predict(x)
    with pytest.raises(ValueError, match="dimensional"):
        WorthScorer().fit(x, y).predict(x[:, :4])


def test_twenty_thousand_keys_of_width_384_converge_in_seconds():
    x, y = separable(20_000, 384, seed=6)
    flip = np.random.default_rng(7).random(20_000) < 0.05  # some label noise, so the optimum is finite and interior
    y = np.where(flip, 1 - y, y)
    t0 = time.perf_counter()
    scorer = WorthScorer().fit(x, y, l2=1e-2, seed=0)
    seconds = time.perf_counter() - t0
    assert scorer.meta["converged"] and scorer.meta["iterations"] < 30
    assert auroc(scorer.predict(x[:2000]), y[:2000]) > 0.95
    assert seconds < 30.0, f"the fit took {seconds:.1f} s"  # about 3 s alone on the VPS; the bound is for a busy one


def test_the_scorer_gates_a_memory_end_to_end():
    x, y = separable(600, 32, seed=8)
    scorer = WorthScorer().fit(x[:500], y[:500], l2=1e-3, seed=0)
    mem = LatentMemory(32, config=MemoryConfig(auto_sleep=False, worth_reject=0.5), worth=scorer)
    lat = np.ones((1, 4), np.float16)
    actions = [mem.observe(Encoded(key=k, latents=lat)).action for k in x[500:]]
    rejected = np.array([a == "rejected" for a in actions])
    assert 0.2 < rejected.mean() < 0.8
    assert (rejected == (y[500:] == 0)).mean() > 0.9
    assert mem.stats()["n_rejected"] == int(rejected.sum()) and len(mem.fast) == int((~rejected).sum())


# ----- auroc -------------------------------------------------------------------------------------


def test_auroc_matches_the_reference_implementation_ties_included():
    rng = np.random.default_rng(0)
    for _ in range(20):
        scores = rng.integers(0, 6, size=200) / 5.0  # heavy ties
        labels = rng.random(200) < 0.4
        assert auroc(scores, labels) == pytest.approx(gate_auroc(scores, labels), abs=1e-12)
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert np.isnan(auroc([0.1, 0.9], [1, 1]))
    scores, labels = rng.random(500), rng.random(500) < 0.5
    assert auroc(1.0 - scores, labels) == pytest.approx(1.0 - auroc(scores, labels))


# ----- choosing the threshold --------------------------------------------------------------------


def overlapping(seed: int = 0, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < 0.5
    scores = np.clip(np.where(labels, rng.normal(0.65, 0.18, n), rng.normal(0.35, 0.18, n)), 0.0, 1.0)
    return scores, labels


def brute_cost(scores, labels, cut: float, rate: float) -> float:
    return float(np.sum(labels & (scores < cut)) + rate * np.sum(~labels & (scores >= cut)))


def test_the_chosen_cut_is_the_cheapest_cut_by_brute_force_and_carries_its_references():
    scores, labels = overlapping()
    for rate in (0.5, 3.0, 10.0):
        out = choose_thresholds(scores, labels, exchange_rate=rate)
        cut = out["worth_reject"]
        assert out["cost"] == pytest.approx(brute_cost(scores, labels, cut, rate))
        assert out["lost_facts"] == int(np.sum(labels & (scores < cut)))
        assert out["admitted_noise"] == int(np.sum(~labels & (scores >= cut)))
        candidates = np.concatenate([[0.0, 1.1], scores, scores + 1e-9, scores - 1e-9])
        assert out["cost"] <= min(brute_cost(scores, labels, c, rate) for c in candidates) + 1e-9
        assert out["cost"] < out["cost_floor_trivial"] == min(out["cost_admit_all"], out["cost_reject_all"])
        assert out["cost_admit_all"] == rate * out["n_noise"] and out["cost_reject_all"] == out["n_facts"]
        curve = out["curve"]
        assert len(curve["threshold"]) == len(curve["cost"]) == len(curve["lost_facts"]) == len(curve["admitted_noise"])
        assert curve["cost"][0] == out["cost_admit_all"] and curve["cost"][-1] == out["cost_reject_all"]
        assert curve["threshold"] == sorted(curve["threshold"])
        assert not out["admits_everything"] and not out["rejects_everything"]


def test_the_cut_rises_as_admitted_noise_gets_dearer():
    scores, labels = overlapping(seed=1)
    rates = (0.1, 0.5, 1.0, 3.0, 10.0, 30.0)
    cuts = [choose_thresholds(scores, labels, exchange_rate=r)["worth_reject"] for r in rates]
    assert cuts == sorted(cuts), cuts
    assert cuts[-1] > cuts[0] + 0.1, cuts
    lost = [choose_thresholds(scores, labels, exchange_rate=r)["lost_facts"] for r in rates]
    noise = [choose_thresholds(scores, labels, exchange_rate=r)["admitted_noise"] for r in rates]
    assert lost == sorted(lost) and noise == sorted(noise, reverse=True)


def test_the_extremes_are_reachable_and_say_so():
    scores, labels = overlapping(seed=2)
    free = choose_thresholds(scores, labels, exchange_rate=0.0)  # noise costs nothing: admit everything
    assert free["admits_everything"] and free["worth_reject"] == 0.0 and free["cost"] == 0.0
    useless = np.full(100, 0.5)
    mostly_noise = np.arange(100) < 10
    out = choose_thresholds(useless, mostly_noise, exchange_rate=3.0)  # one tie group: all or nothing
    assert out["rejects_everything"] and out["worth_reject"] > 0.5 and out["cost"] == 10.0
    assert out["cost"] == out["cost_floor_trivial"]  # a scorer that cannot rank buys nothing over no scorer
    perfect = choose_thresholds([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert perfect["cost"] == 0.0 and perfect["worth_reject"] == pytest.approx(0.5)


def test_ties_cannot_be_split_and_equal_costs_go_to_the_permissive_cut():
    out = choose_thresholds([0.2, 0.2, 0.6, 0.6], [1, 0, 1, 0], exchange_rate=1.0)
    # admit all costs 2, the middle cut costs 1 + 1, reject all costs 2: a three-way tie
    assert out["curve"]["cost"] == [2.0, 2.0, 2.0] and out["worth_reject"] == 0.0 and out["admits_everything"]


def test_scores_that_are_not_worth_scores_are_refused():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        choose_thresholds([-0.2, 0.5], [0, 1])
    with pytest.raises(ValueError):
        choose_thresholds([0.2, 0.5], [0, 1], exchange_rate=-1.0)
    with pytest.raises(ValueError):
        choose_thresholds([], [])
