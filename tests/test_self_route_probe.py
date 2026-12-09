"""Row A33 routing v4's S0 probe (`scripts/self_route_probe.py`), its pure parts: the constrained cut
(no A1-A3 dev question fires, at most one user/other line does) and which constraint binds it, the pick
and its proceed rule (shown both ways), the leak filter by id, and the sectioned dev file."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def probe():
    spec = importlib.util.spec_from_file_location("self_route_probe", ROOT / "scripts" / "self_route_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_cut_sits_above_every_a13_question_and_all_but_one_user_line():
    P = probe()
    got = P.constrained_cut([0.9, 0.8, 0.3], [0.85, 0.5, 0.1], [0.2, 0.4])
    # Above the 2nd-highest user/other score (0.5): one user line (0.85) may fire; A1-A3 max is 0.4.
    assert got["bound_by"] == "user_other" and 0.5 < got["cut"] < 0.51
    assert (got["self_fired"], got["other_fired"], got["a13_fired"]) == (2, 1, 0) and abs(got["self_recall"] - 2 / 3) < 1e-9
    a13_bound = P.constrained_cut([0.9, 0.8, 0.3], [0.85, 0.5, 0.1], [0.2, 0.82])
    assert a13_bound["bound_by"] == "a13" and a13_bound["a13_fired"] == 0 and a13_bound["self_fired"] == 1
    # The mutant: allowing every user line to fire is a different cut.
    loose = P.constrained_cut([0.9, 0.8, 0.3], [0.85, 0.5, 0.1], [0.2, 0.4], max_other=3)
    assert loose["cut"] < got["cut"] and loose["other_fired"] == 2


def test_the_pick_proceeds_only_at_the_bar():
    P = probe()
    good = {"a": {"self_recall": 0.96, "other_fired": 1}, "b": {"self_recall": 0.5, "other_fired": 0}}
    assert P.pick(good) == {**P.pick(good), "pick": "a", "proceed": True}
    short = {"a": {"self_recall": 0.94, "other_fired": 0}}
    assert P.pick(short)["proceed"] is False


def test_the_held_out_bars_and_the_config_names():
    P = probe()
    good = P.held_out_bars({"self": [True] * 57 + [False] * 3, "user": [False] * 59 + [True], "other": [False] * 30})
    assert good["passes"] and good["self"]["k"] == 57 and good["user"]["k"] == 1
    # Mutants: one self line fewer (56/60 < 0.95), and a second user/other firing (2/90 > 0.02).
    assert not P.held_out_bars({"self": [True] * 56 + [False] * 4, "user": [False] * 60, "other": [False] * 30})["passes"]
    two = P.held_out_bars({"self": [True] * 60, "user": [True, True] + [False] * 58, "other": [False] * 30})
    assert two["self_ok"] and not two["user_other_ok"] and not two["passes"]
    assert P.parse_config("prompted/L28/mean") == ("prompted", 28, "mean")


def test_the_leak_filter_drops_named_rows_by_id_and_reads_sections(tmp_path):
    P = probe()
    rows = [{"id": "x:1", "text": "a", "label": 1}, {"id": "x:2", "text": "b", "label": 0}, {"id": "x:3", "text": "c", "label": 0}]
    report = {"leak": {"flagged": [{"nearest_id": "x:2"}], "exact": [{"rows": ["x:3"]}]}}
    kept, dropped = P.filtered_rows(rows, [report])
    assert [r["id"] for r in kept] == ["x:1"] and dropped == ["x:2", "x:3"]
    phr = tmp_path / "p.txt"
    phr.write_text("# head\n## self\nwhat did you say\n## user\nwhen is my appt\n## other\nhi\n")
    assert P.read_sections(phr) == {"self": ["what did you say"], "user": ["when is my appt"], "other": ["hi"]}
    assert json.dumps(P.constrained_cut(np.array([1.0]), np.array([0.0, 0.0]), np.array([0.0])))
