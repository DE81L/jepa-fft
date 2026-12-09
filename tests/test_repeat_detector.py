"""`bench_product.repeat_detector`: the thinking-loop scan's two rules on token ids, read live. It fires on an exact
cycle and on a paraphrased loop (repeated n-grams filling the tail), stays quiet on fresh text and before
``min_tokens``, and the registered settings match `REPEAT_STOP`. No model."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import bench_product as P  # noqa: E402


def fresh(n: int, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 100000) for _ in range(n)]


def test_an_exact_cycle_fires_and_fresh_text_does_not():
    unit = fresh(7, seed=1)
    assert P.repeat_detector(fresh(200) + unit * 3) is True            # 3 repeats of 7 spanning 21 >= 15
    assert P.repeat_detector(fresh(200) + unit * 2) is False           # two repeats are not a cycle
    assert P.repeat_detector(fresh(400)) is False
    assert P.repeat_detector(fresh(200) + [5, 5, 5, 5, 5, 5]) is False  # a short run (6 < min_span) is not a loop


def test_a_paraphrased_loop_fires_on_the_tail_share_and_not_before_min_tokens():
    core = fresh(24, seed=2)
    loop = []
    for i in range(16):
        loop += core + [i]                                           # the same 24 tokens with one changing token
    assert P.repeat_detector(fresh(100) + loop) is True
    assert P.repeat_detector(loop[:100]) is False                     # under min_tokens: nothing is read
    assert P.repeat_detector(fresh(100) + loop, dup=0.99) is False    # the share is below a stricter bar


def test_the_settings_are_the_scan_s_on_tokens():
    assert P.REPEAT_STOP == {"n": 8, "tail": 300, "dup": 0.5, "min_cycles": 3, "max_unit": 60, "min_span": 15, "min_tokens": 128}
    assert P.repeat_detector(fresh(200) + fresh(7, seed=1) * 3, **P.REPEAT_STOP) is True
