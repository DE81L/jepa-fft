"""hop_study: BM25 and rank fusion, every method showing the same budget, the hop reaching a unit the dense search
ranks low, and the coverage reading. numpy only (the predictor is passed in)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import hop_study as H  # noqa: E402


def test_bm25_prefers_the_doc_with_the_rare_query_word():
    docs = [H.tokens("the cat sat"), H.tokens("Odalys flies to Leuven"), H.tokens("the dog sat")]
    s = H.bm25_scores(docs, H.tokens("where is Odalys going"))
    assert int(np.argmax(s)) == 1 and s[0] == 0.0


def test_rrf_rewards_agreement():
    assert H.rrf([0, 1], [1, 2])[0] == 1                # in both lists beats the top of either alone
    assert H.rrf([5, 6], [])[:2] == [5, 6]


def _units(n):
    return [{"user": f"u{i}", "reply": None, "session": 0} for i in range(n)]


class _Keys:
    """Unit i's key is basis vector i; the question's is basis 0; any other text maps to basis 9."""

    def __call__(self, texts):
        out = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            v[int(t[1:]) if t.startswith("u") and t[1:].isdigit() else (0 if t == "q" else 9)] = 1.0
            out.append(v)
        return np.stack(out)


def test_every_method_shows_the_held_units_and_the_same_budget():
    units = _units(14)
    keys = _Keys()
    uk = H.unit_keys(units, keys)
    q = keys(["q"])[0]
    for m in ("dense", "hybrid", "text-hop", "latent-hop"):
        got = H.shown(m, units, uk, q, "q", keys, held=[13], predictor=lambda qv, av: qv)
        assert 13 in got and len(got) == 1 + H.BUDGET, m


def test_the_latent_hop_reaches_what_its_predictor_points_at():
    units = _units(14)
    keys = _Keys()
    uk = H.unit_keys(units, keys)
    q = 0.9 * keys(["u0"])[0] + 0.1 * (16 - np.arange(16, dtype=np.float32)) / 16   # unit 12 ranks 13th of 14
    target = keys(["u12"])[0]
    got = H.shown("latent-hop", units, uk, q, "q", keys, held=[], predictor=lambda qv, av: target)
    assert 12 in got
    assert 12 not in H.shown("dense", units, uk, q, "q", keys, held=[])


def test_hybrid_hop_starts_from_the_hybrid_and_keeps_the_budget():
    units = _units(14)
    keys = _Keys()
    uk = H.unit_keys(units, keys)
    q = 0.9 * keys(["u0"])[0] + 0.1 * (16 - np.arange(16, dtype=np.float32)) / 16
    target = keys(["u12"])[0]
    got = H.shown("hybrid-hop", units, uk, q, "q", keys, held=[13], predictor=lambda qv, av: target)
    assert 13 in got and 12 in got and len(got) == 1 + H.BUDGET


def test_coverage_needs_every_fact_and_misses_a_fact_no_unit_holds():
    item = {"need": [[1, 2], [5]]}
    assert H.covered(item, [2, 5]) is True
    assert H.covered(item, [1]) is False
    assert H.covered({"need": [[1], []]}, [1]) is False
    assert H.covered({"need": []}, [1]) is None
