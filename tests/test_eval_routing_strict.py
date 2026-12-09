"""Row A41 v3's bar 2 as read (`eval_routing.guard_plan`'s strict fields, decided 2026-10-01 after
the pre-freeze audit): a fact v1 told that a rule cuts into tell+ask, and a question v1 asked whole
that a rule splits into two asks, are regressions -- `route_change` counts neither -- while a fact
split into two told pieces, and a question v1 got wrong that the rule sends to ask, are not."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_routing as ER  # noqa: E402

from jepa.mind.system import ASK, CHAT, TELL, WHOLE_TURN_V1  # noqa: E402

ROUTES = {
    # text: (v1's routes, the rule's routes)
    "fact cut": ([TELL], [TELL, ASK]),
    "fact split told": ([TELL], [TELL, TELL]),
    "fact lost": ([TELL], [CHAT]),
    "question split": ([ASK], [ASK, ASK]),
    "question to chat": ([ASK], [CHAT]),
    "question fixed": ([TELL], [ASK]),
    "question unchanged": ([ASK], [ASK]),
}


def test_the_strict_fields_count_what_route_change_lets_through(monkeypatch):
    monkeypatch.setattr(ER, "plan_routes", lambda text, rule: ROUTES[text][0 if rule == WHOLE_TURN_V1 else 1])
    unit = SimpleNamespace(
        lines=[{"type": "fact", "text": t} for t in ("fact cut", "fact split told", "fact lost")],
        questions=[{"question": t} for t in ("question split", "question to chat", "question fixed",
                                               "question unchanged")])
    got = ER.guard_plan([unit], "v3")
    assert got["fact_regressions_strict"] == 2, "the tell+ask cut and the lost fact; a split into two tells is not"
    assert got["question_regressions_strict"] == 2, "the ask+ask split and the move to chat; the fix is not"
    # The mutant reading: route_change's own classes let the cut fact and the split question through.
    assert got["facts_away_from_tell"] == 1 and got["question_regressions"] == 1


def test_the_gate_writes_no_test_sentences_unless_asked(tmp_path):
    """On the test templates the examples are test sentences: by default none reaches the artefact."""
    from test_a41v2_guard import _episodes

    out = tmp_path / "plan.json"
    assert ER.main(["--mode", "guard-plan", "--episodes", str(_episodes(tmp_path)), "--limit", "2",
                    "--json", str(out)]) == 0
    plan = json.loads(out.read_text())
    assert plan["draw"]["moves"] and all(not v for v in plan["draw"]["examples"].values())
    # The mutant: asked for, they are there.
    assert ER.main(["--mode", "guard-plan", "--episodes", str(_episodes(tmp_path)), "--limit", "2",
                    "--plan-examples", "2", "--json", str(out)]) == 0
    assert any(json.loads(out.read_text())["draw"]["examples"].values())
