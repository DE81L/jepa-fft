"""The thermal governor's logic, with an injected temperature sequence and a fake clock/sleep. Torch-free:
these exercise `ThermalGovernor` only, not the GPU probe. Run: python3 -m pytest -q tests/test_thermal_probe.py"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from thermal_probe import Overheat, ThermalGovernor  # noqa: E402


class Clock:
    """A fake monotonic clock that only advances when ``sleep`` is called, so a test controls the throttle."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def gov_with(temps, *, read_every=0.0, cool_sleep=3.0, max_wait=600.0, **kw):
    """A governor whose ``read`` returns ``temps`` in order (the last repeats), with a fake clock/sleep."""
    seq = list(temps)
    calls = {"n": 0}

    def read():
        calls["n"] += 1
        return seq[min(calls["n"] - 1, len(seq) - 1)]

    clock = Clock()
    g = ThermalGovernor(read=read, read_every=read_every, cool_sleep=cool_sleep, max_wait=max_wait,
                        sleep=clock.sleep, clock=clock, tell=lambda *_: None, **kw)
    g._reads = calls
    return g


def test_pauses_while_hot_then_resumes():
    # 82 >= cool_at(80): pause; cools 70 (> cool_to 65, keep waiting), 60 (<= 65, resume).
    g = gov_with([82.0, 70.0, 60.0], cool_at=80.0, cool_to=65.0)
    g.tick()
    assert g.pauses == 1
    assert g.paused_s == pytest.approx(6.0)  # two 3 s sleeps
    assert g.hottest == 82.0
    assert g._reads["n"] == 3


def test_no_pause_while_cool():
    g = gov_with([50.0], cool_at=80.0)
    for _ in range(5):
        g.tick()
    assert g.pauses == 0
    assert g.paused_s == 0.0
    assert g.hottest == 50.0


def test_hard_stop_raises():
    # Persistently hot (90 every read) and never cooling: aborts (after a cool_sleep, still >= stop_at).
    g = gov_with([90.0], cool_at=80.0, cool_to=85.0, stop_at=87.0)   # 90 > cool_to, so it never "cools" -> aborts
    with pytest.raises(Overheat):
        g.tick()


def test_transient_above_stop_pauses_not_aborts():
    # A sub-second turbo spike to 97 (>= stop_at but < abort_at) that falls back: pause, resume, no abort.
    g = gov_with([97.0, 60.0], cool_at=93.0, cool_to=85.0, stop_at=97.0, abort_at=99.0)
    g.tick()
    assert g.pauses == 1 and g.hottest == 97.0


def test_sustained_above_stop_aborts():
    # Still >= stop_at after a full cool_sleep: sustained heat (e.g. a dead fan), abort.
    g = gov_with([97.0], cool_at=93.0, cool_to=85.0, stop_at=97.0, abort_at=99.0)
    with pytest.raises(Overheat):
        g.tick()


def test_reading_at_abort_ceiling_raises_at_once():
    # A single reading at the hard ceiling aborts before any pause.
    g = gov_with([99.0], cool_at=93.0, cool_to=85.0, stop_at=97.0, abort_at=99.0)
    with pytest.raises(Overheat):
        g.tick()
    assert g.pauses == 0


def test_stuck_hot_raises_after_max_wait():
    # Always 82: hot enough to pause, never cools to cool_to, never hits stop_at -> max_wait trips.
    g = gov_with([82.0], cool_at=80.0, cool_to=65.0, stop_at=87.0, cool_sleep=3.0, max_wait=6.0)
    with pytest.raises(Overheat):
        g.tick()
    assert g.paused_s == pytest.approx(6.0)


def test_read_is_throttled():
    # read_every large and the clock frozen between ticks: the second tick reuses the cached reading.
    g = gov_with([50.0], cool_at=80.0, read_every=10.0)
    g.tick()
    g.tick()
    assert g._reads["n"] == 1


def test_none_sensor_never_pauses():
    g = gov_with([None], cool_at=80.0)
    g.tick()
    assert g.pauses == 0
    assert g.hottest is None


def test_record_has_params_and_counters():
    g = gov_with([82.0, 60.0], cool_at=80.0, cool_to=65.0, stop_at=97.0)
    g.tick()
    rec = g.record()
    assert rec["cool_at"] == 80.0 and rec["stop_at"] == 97.0
    assert rec["pauses"] == 1 and rec["paused_seconds"] == pytest.approx(3.0)
    assert rec["hottest_c"] == 82.0
