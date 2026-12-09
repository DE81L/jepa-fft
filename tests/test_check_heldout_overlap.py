"""`scripts/check_heldout_overlap.py`: an exact copy and a reworded copy of a design line are both
flagged, a line on another topic is not, and the artefact counts them."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tool():
    spec = importlib.util.spec_from_file_location("check_heldout_overlap", ROOT / "scripts" / "check_heldout_overlap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exact_and_near_copies_are_flagged_and_other_topics_are_not(tmp_path):
    T = tool()
    design = tmp_path / "design.jsonl"
    design.write_text("\n".join(json.dumps(r) for r in [
        {"id": "d1", "message": "show me how to tie a bowline knot step by step"},
        {"id": "d2", "message": "sql to get the top 5 customers by total order value, tables are customers and orders"},
    ]) + "\n# a comment line is skipped\n")
    held = tmp_path / "held.jsonl"
    held.write_text("\n".join(json.dumps(r) for r in [
        {"id": "h1", "message": "Show me how to tie a bowline knot step by step"},
        {"id": "h2", "message": "sql to get the top 5 customers by total order amount, tables are customers and orders"},
        {"id": "h3", "message": "how long should i candle duck eggs before hatching"},
    ]) + "\n")
    out = tmp_path / "overlap.json"
    assert T.main(["--held", str(held), "--design", str(design), "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    flagged = {f["id"]: f for f in report["flagged"]}
    assert report["n_exact"] == 1 and flagged["h1"]["exact"]
    assert report["n_near"] == 2 and "h2" in flagged and not flagged["h2"]["exact"] and "h3" not in flagged
    assert report["n_design"] == 2 and flagged["h2"]["nearest_id"] == "d2"


def test_a_sectioned_phrasing_file_is_read_line_by_line(tmp_path):
    T = tool()
    phr = tmp_path / "phrasings.txt"
    phr.write_text("# a header comment\n## self\nwhat was the soup you suggested\n\n## user\nwhen is my dentist appt\n")
    rows = T.read_rows(phr, ["message"])
    assert rows == [{"id": "self:1", "text": "what was the soup you suggested"},
                    {"id": "user:1", "text": "when is my dentist appt"}]


def test_a_list_field_is_one_row_per_item_so_each_line_is_compared_alone(tmp_path):
    """A37a's distractors are a list per episode: read as one string, their union of words would hide
    a near copy of any one of them."""
    T = tool()
    design = tmp_path / "episodes.jsonl"
    design.write_text(json.dumps({"id": "e1", "distractors": ["My neighbour has taken up the trombone.",
                                                               "How do you get gum off a wool jumper?"]}) + "\n")
    assert T.read_rows(design, ["distractors"]) == [{"id": "e1:1", "text": "My neighbour has taken up the trombone."},
                                                    {"id": "e1:2", "text": "How do you get gum off a wool jumper?"}]
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"id": "h1", "message": "my neighbour has taken up the trombone"}) + "\n")
    out = tmp_path / "overlap.json"
    assert T.main(["--held", str(held), "--design", str(design), "--field", "message,distractors",
                   "--json", str(out)]) == 0
    assert json.loads(out.read_text())["flagged"][0]["nearest_id"] == "e1:1"


def test_a_conversation_is_read_turn_by_turn_by_its_text(tmp_path):
    """A43's rows are conversations: a list of {"role", "text"}; the role must not pad the words."""
    T = tool()
    conv = tmp_path / "conv.jsonl"
    conv.write_text(json.dumps({"id": "c1", "turns": [{"role": "user", "text": "write me a bash backup script"},
                                                      {"role": "assistant", "text": "Where should it go?"}]}) + "\n")
    assert T.read_rows(conv, ["turns"]) == [{"id": "c1:1", "text": "write me a bash backup script"},
                                            {"id": "c1:2", "text": "Where should it go?"}]


def test_an_episode_question_is_read_by_its_question(tmp_path):
    """A1-A3's episodes hold questions as {"question", "answers", "kind", ...}; read whole, the answers
    and keys would pad the words and hide a near copy (a read-only audit of A41 L1, 2026-10-03)."""
    T = tool()
    eps = tmp_path / "episodes.jsonl"
    eps.write_text(json.dumps({"id": "e1", "questions": [{"question": "What model is my phone?",
                                                          "answers": ["Pixel 7"], "kind": "single"}]}) + "\n")
    assert T.read_rows(eps, ["questions"]) == [{"id": "e1:1", "text": "What model is my phone?"}]


def test_a_set_read_as_empty_is_refused_and_conversations_are_read_by_default(tmp_path):
    """2026-10-02: A43 v2's conversations, checked under the old default fields, read as 0 rows, and the
    report said "0 exact" about nothing."""
    import pytest
    T = tool()
    design = tmp_path / "design.jsonl"
    design.write_text(json.dumps({"id": "d1", "message": "write me a bash backup script"}) + "\n")
    conv = tmp_path / "conv.jsonl"
    conv.write_text(json.dumps({"id": "c1", "turns": [{"role": "user", "text": "write me a bash backup script"}]}) + "\n")
    out = tmp_path / "overlap.json"
    assert T.main(["--held", str(conv), "--design", str(design), "--json", str(out)]) == 0
    assert json.loads(out.read_text())["n_exact"] == 1
    with pytest.raises(SystemExit, match="no held-out rows"):
        T.main(["--held", str(conv), "--design", str(design), "--field", "message", "--json", str(out)])
