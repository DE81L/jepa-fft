"""`scripts/a50_diagnose.py`: each product row placed at the first point its answer was lost.

What it would catch: a right answer counted as lost, a row not stored or not shown read as declined, a decline read
as a wrong room, a cell's counts that do not add up to its rows, and the references read off the wrong arm.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a50_diagnose as D  # noqa: E402


def rec(reply: str, *, stored=True, recalled=True, shown=True, length="1k", target="kitchen") -> dict:
    return {"status": "done", "length": length, "person": "Mary", "target": target, "reply": reply,
            "paste": {"support_stored": stored},
            "turn": {"support_recalled": recalled, "support_shown": shown, "support_sentence_shown": False,
                     "shown_lines": 10, "chats": [{"prompt_tokens": 500, "think_forced": False}]}}


@pytest.mark.parametrize("r, want", [
    (rec("Mary is in the kitchen."), "right"),
    (rec("Mary is in the kitchen.", stored=False, shown=False), "right"),
    (rec("I don't know where Mary is.", stored=False, shown=False), "not_stored"),
    (rec("I don't know where Mary is.", shown=False), "not_shown"),
    (rec("The memories do not say where Mary is now."), "shown_declined"),
    (rec("Mary is in the garden."), "shown_wrong_room"),
    (rec("John is in the garden."), "shown_other_person"),
])
def test_each_row_lands_at_the_first_point_its_answer_was_lost(r, want):
    assert D.stage(r) == want


def test_a_cell_adds_up_and_the_references_are_their_own_arms():
    product = [rec("Mary is in the kitchen."), rec("Mary is in the garden."),
               rec("The memories do not say where Mary is now."), rec("No idea.", shown=False, recalled=False)]
    runs = [{"header": {"arm": "product"}, "records": product},
            {"header": {"arm": "window"}, "records": [rec("Mary is in the kitchen."), rec("Mary is in the hallway.")]},
            {"header": {"arm": "ceiling"}, "records": [rec("Mary is in the kitchen.")]}]
    d = D.diagnose(runs)
    cell = d["arms"]["product"]["1k"]
    assert cell["n"] == 4 and sum(cell[s] for s in D.STAGES) == 4
    assert (cell["right"], cell["shown_wrong_room"], cell["shown_declined"], cell["not_shown"]) == (1, 1, 1, 1)
    assert cell["right_when_shown"] == round(1 / 3, 4) and cell["recalled"] == 3 and cell["shown"] == 3
    assert d["references"]["window"]["1k"] == {"n": 2, "right": 1}
    assert d["references"]["ceiling"]["1k"] == {"n": 1, "right": 1}
    assert "product-budgeted" not in d["arms"]
