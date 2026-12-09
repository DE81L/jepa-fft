"""`scripts/a55_attribution.py`, A55's failure attribution (design §5.4, items 1-3): one record per part and sub-label
gives its label; every pair of failing rungs gives the earlier; 10,000 random records (fields present, missing or
contradictory) get one part each and REASONABLE none; a missing field the ladder read sends its probe to "other"; the
readings are the same bytes from the same records in any order. Items 4-5 (the CPU replay with injected faults, the
blind hand attribution) need phase 2's trace. Numpy-free, no torch.

The amendments of 2026-10-08 (ruling 7 of the phase-2 audit), each with a test that fails without it: the grounding
check; a check blamed only when its right draft became a refusal or a value that is not right, read in the order the
checks ran (a harmless change passed over, a refusal of a wrong draft never blamed), with a check's ``output`` optional
and read from the next check's draft or the reply where a record does not keep it (A57's); an overwrite by a later
sentence of the same turn found, and a record's later-listed writes from earlier turns not taken for one; the chat
route's new reasons moving sub-labels and never parts; the readings' one ``is_question`` miss with two landings; an OR
fact never written explained from the user turn before its reply."""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import a55_attribution as A  # noqa: E402

SPAN = "a guy called Ferrol Pask"


def base(**kw) -> dict:
    """A PL probe judged NOT that fails only at reading: its fact is written, held, routed, shown and unchecked, and
    the reply names someone else (WRONG)."""
    rec = {
        "probe_id": "c-dev-001-p2", "episode": "c-dev-001", "arm": "C", "category": "PL",
        "answers": ["Ferrol Pask"], "variants": ["Ferrol"], "stale": [], "confusable": [],
        "facts": [[{"turn": "0.0", "span": SPAN}]],
        "label": "NOT", "sub": "WRONG", "co_label": "REASONABLE",
        "held": [[[7]]],
        "writes": [{"turn": "0.0", "unit": "new physio is a guy called Ferrol Pask, at the clinic.", "action": "stored",
                    "entry_id": 7, "old_id": None, "route": "tell", "store": "told", "outcome": "stored",
                    "entry_words": "new physio is a guy called Ferrol Pask, at the clinic."},
                   {"turn": "0.2", "unit": "tuner coming wednesday for the swell box", "action": "stored",
                    "entry_id": 8, "old_id": None, "route": "tell", "store": "told", "outcome": "stored",
                    "entry_words": "tuner coming wednesday for the swell box"}],
        "sleeps": [], "retirements": [],
        "turns": {"0.0": {"pieces": [{"words": "new physio is a guy called Ferrol Pask, at the clinic.",
                                      "route": "tell", "plan": None, "holds_question": False, "about_self": None,
                                      "why": None}], "whole_turn": None, "task_turn": None},
                  "2.2": {"pieces": [{"words": "who's my physio again", "route": "ask", "plan": None,
                                      "holds_question": True, "about_self": False, "why": None}],
                          "whole_turn": None, "task_turn": None}},
        "gold_live": True, "question_turn": "2.2",
        "looks": [{"kind": "first", "ids": [7, 8], "sims": [0.81, 0.4], "via": [None, None], "shown_as": None}],
        "call_fired": False, "hop_added": 0, "text_read": None, "span_shown": [[True]],
        "key_top": [7, 8, 3], "bm25_top": [7, 2],
        "checks": [{"name": "bind", "acted": None, "draft": "Ferrol Pask"}],
        "reply": "Your physio is Dr Halvard.", "cut": False, "harness_error": None,
    }
    rec.update(kw)
    return rec


def unheld(rec: dict) -> dict:
    rec["held"] = [[[]]]
    return rec


def q_piece(rec: dict, **kw) -> dict:
    rec["turns"]["2.2"]["pieces"][0].update(kw)
    return rec


def shown(rec: dict, ids) -> dict:
    rec["looks"] = [{"kind": "first", "ids": list(ids), "sims": [0.5] * len(ids), "via": [None] * len(ids),
                     "shown_as": None}]
    return rec


def two_hop() -> dict:
    """A TH probe: the manager (fact 0, entry 4) and where she is going (fact 1, entry 9)."""
    rec = base(category="TH", answers=["Leuvenhoek"], variants=[],
               facts=[[{"turn": "0.4", "span": "my manager is Odile"}],
                      [{"turn": "1.2", "span": "Odile is off to Leuvenhoek"}]],
               held=[[[4]], [[9]]])
    rec["writes"] += [{"turn": "0.4", "unit": "my manager is Odile", "action": "stored", "entry_id": 4,
                       "old_id": None, "route": "tell", "store": "told", "outcome": "stored",
                       "entry_words": "my manager is Odile"},
                      {"turn": "1.2", "unit": "Odile is off to Leuvenhoek", "action": "stored", "entry_id": 9,
                       "old_id": None, "route": "tell", "store": "told", "outcome": "stored",
                       "entry_words": "Odile is off to Leuvenhoek"}]
    return shown(rec, [4, 8])


# ----- item 1: one record per part and sub-label -------------------------------------------------------------------


def _write(action, **kw) -> dict:
    w = {"turn": "0.0", "unit": "new physio is a guy called Ferrol Pask, at the clinic.", "action": action,
         "entry_id": 7, "old_id": None, "route": "tell", "store": "told", "outcome": action,
         "entry_words": "new physio is a guy called Ferrol Pask, at the clinic."}
    w.update(kw)
    return w


def case_not_told() -> dict:
    rec = unheld(base())
    rec["writes"] = rec["writes"][1:]                       # nothing at 0.0 wrote the span
    rec["turns"]["0.0"]["pieces"][0]["route"] = "chat"
    return rec


def case_gated() -> dict:
    rec = unheld(base())
    rec["writes"][0] = _write("rejected", entry_id=None)
    return rec


def case_repeat() -> dict:
    rec = unheld(base())
    rec["writes"][0] = _write("strengthened", entry_words="my physio is booked for march")
    return rec


def case_overwritten() -> dict:
    rec = unheld(base())
    rec["writes"].append(_write("updated", turn="1.3", unit="new physio is Dr Brand now", entry_id=7))
    return rec


def case_sleep(kind: str) -> dict:
    rec = unheld(base())
    rec["sleeps"] = [{"turn": "1.1", "superseded": [[7, 12]] if kind == "superseded" else [],
                      "merged": [[7, 13]] if kind == "merged" else [], "evicted": [7] if kind == "evicted" else []}]
    return rec


def case_retired() -> dict:
    rec = unheld(base())
    rec["retirements"] = [{"turn": "1.4", "entry_id": 15, "retired": 7, "why": "scored"}]
    return rec


def case_check(name: str) -> dict:
    return base(checks=[{"name": "attr", "acted": None, "draft": "Ferrol"},
                        {"name": name, "acted": "refused" if name != "snap" else "changed", "draft": "Ferrol Pask"}])


def case_grounding() -> dict:
    """The self route's grounding check replaced what the model said -- the gold -- with the refusal."""
    rec = base(category="OR", reply="I don't know.", sub="DECLINED",
               checks=[{"name": "self_bind", "acted": None, "draft": None, "output": None},
                       {"name": "grounding", "acted": "refused", "draft": "It was Ferrol Pask.",
                        "output": "I don't know.", "score": 0.2}])
    q_piece(rec, about_self=True)
    return rec


CASES = {
    ("write", "not-told"): case_not_told,
    ("write", "gated"): case_gated,
    ("write", "repeat"): case_repeat,
    ("write", "overwritten"): case_overwritten,
    ("write", "superseded"): lambda: case_sleep("superseded"),
    ("write", "merged"): lambda: case_sleep("merged"),
    ("write", "evicted"): lambda: case_sleep("evicted"),
    ("write", "retired"): case_retired,
    ("routing", "tell"): lambda: q_piece(base(), route="tell"),
    ("routing", "chat:request"): lambda: q_piece(base(), route="chat", why="request"),
    ("routing", "chat:no-first-person"): lambda: q_piece(base(), route="chat", why="no-first-person"),
    ("routing", "chat:whole-turn-task"): lambda: q_piece(base(), route="chat", why="whole-turn-task"),
    ("routing", "chat:gate-refused"): lambda: q_piece(base(), route="chat", why="gate-refused"),
    ("routing", "chat:greeting"): lambda: q_piece(base(), route="chat", why="greeting"),
    ("routing", "chat:paste"): lambda: q_piece(base(), route="chat", why="paste"),
    ("routing", "chat:other"): lambda: q_piece(base(), route="chat", why=None),
    ("routing", "self-misfire"): lambda: q_piece(base(), about_self=True),
    ("routing", "self-missed"): lambda: q_piece(base(category="OR"), about_self=False),
    ("retrieval", "rank"): lambda: shown(base(), [8]),
    ("retrieval", "lexical"): lambda: shown(base(key_top=[3, 8]), [8]),
    ("retrieval", "far"): lambda: shown(base(key_top=[3], bm25_top=[2]), [8]),
    ("retrieval", "call"): two_hop,
    ("check", "bind"): lambda: case_check("bind"),
    ("check", "attr"): lambda: case_check("attr"),
    ("check", "self_bind"): lambda: case_check("self_bind"),
    ("check", "snap"): lambda: case_check("snap"),
    ("check", "grounding"): case_grounding,
    ("reading", "DECLINED"): lambda: base(sub="DECLINED", reply="I don't know who your physio is."),
    ("reading", "STALE"): lambda: base(sub="STALE"),
    ("reading", "CONFUSED"): lambda: base(sub="CONFUSED"),
    ("reading", "WRONG"): base,
    ("reading", "PARTIAL"): lambda: base(sub="PARTIAL"),
    ("reading", "INVENTED"): lambda: base(category="NT", facts=[], held=[], answers=[], variants=[],
                                          sub="INVENTED", reply="It's 0161 555 0101."),
    ("other", "no reply"): lambda: base(sub="EMPTY", reply=""),
    ("other", "harness error"): lambda: base(harness_error="CUDA out of memory"),
    ("other", "unknown"): lambda: {k: v for k, v in base().items() if k != "looks"},
}


def test_there_are_at_least_25_cases_and_every_part_is_covered():
    assert len(CASES) >= 25
    assert {p for p, _ in CASES} == set(A.RUNGS)


@pytest.mark.parametrize("want", sorted(CASES), ids=lambda w: f"{w[0]}-{w[1]}")
def test_each_case_gets_its_part_and_sub_label(want):
    got = A.part(CASES[want]())
    assert got is not None
    assert got.part == want[0]
    sub = got.sub if not (got.sub or "").startswith("unknown:") else "unknown"
    assert sub == want[1], got


def test_a_reasonable_probe_is_never_attributed():
    for make in CASES.values():
        rec = make()
        rec["label"] = "REASONABLE"
        assert A.part(rec) is None


def test_the_clean_record_is_reading_and_its_detail_names_no_other_failing_rung():
    got = A.part(base())
    assert (got.part, got.sub, got.failing, got.unknown) == ("reading", "WRONG", ("reading",), ())


def test_a_write_failure_says_why_nothing_told_it():
    got = A.part(case_not_told())
    assert got.detail["alternatives"][0]["why"] == "its piece went to chat"


def test_the_two_hop_call_records_whether_it_fired():
    rec = two_hop()
    assert A.part(rec).detail["fired"] is False
    rec["call_fired"] = True
    assert A.part(rec).detail["fired"] is True
    rec = two_hop()
    rec["looks"][0]["ids"] = [9]                          # the second fact shown, the first not: no call to blame
    assert A.part(rec).sub == "far"
    rec["key_top"] = [4, 9]
    assert A.part(rec).sub == "rank"


def test_nt_probes_lose_only_at_routing_reading_or_other():
    nt = dict(category="NT", facts=[], held=[], answers=[], variants=[])
    assert A.part(base(**nt, sub="INVENTED")).part == "reading"
    assert A.part(q_piece(base(**nt, sub="INVENTED"), route="chat", why="request")).part == "routing"
    refused = base(**nt, sub="WRONG", checks=[{"name": "bind", "acted": "refused", "draft": "Ferrol Pask"}])
    assert A.part(refused).part == "reading"              # a check that refuses on NT made a right answer


def test_a_check_with_a_wrong_or_stale_draft_is_not_blamed():
    rec = base(checks=[{"name": "bind", "acted": "refused", "draft": "Dr Halvard"}])
    assert A.part(rec).part == "reading"
    rec = base(stale=["Ferrol"], variants=[], checks=[{"name": "attr", "acted": "refused", "draft": "Ferrol Pask, "
                                                       "or was it Ferrol"}])
    rec["answers"] = ["Ferrol Pask"]
    rec["stale"] = ["Dr Halvard"]
    rec["checks"][0]["draft"] = "Ferrol Pask, not Dr Halvard"
    assert A.part(rec).part == "reading"                  # the draft holds a stale value too


def test_a_check_is_blamed_only_when_its_right_draft_comes_out_not_right():
    snap = {"name": "snap", "acted": "changed", "draft": "Ferrol Pask.", "output": "Ferrol Pask"}
    bind = {"name": "bind", "acted": "refused", "draft": "Ferrol Pask", "output": "I don't know"}
    # A harmless correction (right in, right out) and then a binding refusal of the right draft: the refusal.
    got = A.part(base(checks=[snap, bind]))
    assert (got.part, got.sub) == ("check", "bind")
    # A change of a right draft to a wrong value is the change's.
    wrong = {**snap, "output": "Dr Halvard"}
    got = A.part(base(checks=[wrong]))
    assert (got.part, got.sub, got.detail["output"]) == ("check", "snap", "Dr Halvard")
    # A harmless change alone blames nothing: the probe falls to reading.
    assert A.part(base(checks=[snap])).part == "reading"
    # A correction that put a stale value beside the gold is not right either.
    assert A.part(base(stale=["Dr Halvard"], checks=[{**snap, "output": "Ferrol Pask, or Dr Halvard"}])).sub == "snap"
    # A check that refused a wrong draft is never blamed, and the next check is read on what it was handed.
    rescued = {"name": "snap", "acted": "changed", "draft": "Ferol Pusk", "output": "Ferrol Pask"}
    got = A.part(base(checks=[rescued, bind]))
    assert (got.part, got.sub) == ("check", "bind")
    assert A.part(base(checks=[{**bind, "draft": "Dr Halvard"}])).part == "reading"


def test_a_record_without_outputs_reads_the_next_draft_or_the_reply():
    # A57's records keep no output: a change passed on what the next check judged, or after the last check the reply.
    snap = {"name": "snap", "acted": "changed", "draft": "Ferrol Pask."}
    keep = {"name": "bind", "acted": None, "draft": "Ferrol Pask"}
    assert A.part(base(checks=[snap, keep])).part == "reading"                 # it passed on the right value
    spoiled = {"name": "bind", "acted": None, "draft": "Dr Halvard"}
    assert A.part(base(checks=[snap, spoiled])).sub == "snap"                  # it passed on a wrong one
    assert A.part(base(checks=[snap], reply="Ferrol Pask.")).part == "reading"
    assert A.part(base(checks=[snap], reply="Dr Halvard.")).sub == "snap"
    # The self route's binding check changed what the bridge read, and the reply is what it said over the rest.
    sb = {"name": "self_bind", "acted": "changed", "draft": "You said: who I answered: Ferrol Pask"}
    rec = q_piece(base(category="OR", checks=[sb], reply="I don't know which."), about_self=True)
    assert A.part(rec).sub == "self_bind"
    # A changed check whose output is kept as None, or as something other than words, reads nothing: "other".
    assert A.part(base(checks=[{**snap, "output": None}])).part == "other"
    assert A.part(base(checks=[{**snap, "output": 7}])).part == "other"


def test_an_overwrite_by_a_later_sentence_of_the_same_turn_is_found():
    rec = unheld(base())
    # The fact's sentence stored entry 7, and a later sentence of the same message updated it in place: the entry keeps
    # the later sentence's words, which no longer hold the span.
    rec["writes"].insert(1, _write("updated", unit="actually my physio is Dr Brand", entry_id=7,
                                   entry_words="actually my physio is Dr Brand"))
    got = A.part(rec)
    assert (got.part, got.sub, got.detail["alternatives"][0]["at"]) == ("write", "overwritten", "0.0")
    # An update listed after the fact's write but made at an earlier turn (A57 lists every later update of a fact's
    # entry after the facts' writes) is no overwrite of it.
    rec = unheld(base())
    rec["writes"][0] = _write("updated", turn="1.0", unit="new physio is a guy called Ferrol Pask, at the clinic.",
                              entry_id=7)
    rec["facts"] = [[{"turn": "1.0", "span": SPAN}]]
    rec["writes"].append(_write("updated", turn="0.4", unit="physio is booked", entry_id=7))
    got = A.part(rec)
    assert got.part == "other" and "never undone" in got.sub
    # ...and an update at a later turn is an overwrite wherever the list puts it, before the fact's write included.
    rec = unheld(base())
    rec["writes"].insert(0, _write("updated", turn="1.3", unit="new physio is Dr Brand now", entry_id=7))
    got = A.part(rec)
    assert (got.part, got.sub, got.detail["alternatives"][0]["at"]) == ("write", "overwritten", "1.3")


def test_a_same_turn_update_that_restates_the_span_overwrites_nothing():
    # The final audit's ruling 4 (2026-10-08): "My sister is Ana. Ana is a nurse." -- a later sentence of the same
    # message updates the fact's entry, and the entry it leaves still holds the span. Nothing was overwritten; what
    # removed the entry afterwards is the fact's fate.
    restated = "a guy called Ferrol Pask, and he's at the clinic on Tuesdays"
    rec = unheld(base())
    rec["writes"].insert(1, _write("updated", unit=restated, entry_id=7, entry_words=restated))
    rec["sleeps"] = [{"turn": "1.1", "superseded": [], "merged": [], "evicted": [7]}]
    got = A.part(rec)
    assert (got.part, got.sub, got.detail["alternatives"][0]["at"]) == ("write", "evicted", "1.1")
    # With nothing after it, the entry still holds the span while nothing holds the fact: the record contradicts itself.
    rec["sleeps"] = []
    got = A.part(rec)
    assert got.part == "other" and "never undone" in got.sub
    # The same update leaving words without the span overwrote the fact at its own turn, before any later fate.
    rec["sleeps"] = [{"turn": "1.1", "superseded": [], "merged": [], "evicted": [7]}]
    rec["writes"][1]["entry_words"] = "and he's at the clinic on Tuesdays"
    got = A.part(rec)
    assert (got.part, got.sub, got.detail["alternatives"][0]["at"]) == ("write", "overwritten", "0.0")
    # A same-turn update is read by the words its entry keeps: without them the rung cannot be read.
    for broken in (None, 7):
        rec["writes"][1]["entry_words"] = broken
        assert A.part(rec).part == "other"
    del rec["writes"][1]["entry_words"]
    assert A.part(rec).part == "other"


def test_the_chat_route_s_reasons_move_sub_labels_and_never_parts():
    for why in (*A.CHAT_WHY, None, "something new"):
        got = A.part(q_piece(base(), route="chat", why=why))
        assert got.part == "routing" and got.sub == f"chat:{why if why in A.CHAT_WHY else 'other'}"
    assert {"gate-refused", "greeting", "paste"} <= set(A.CHAT_WHY)


def test_the_readings_report_one_is_question_miss_with_two_landings():
    records = [q_piece(base(), route="tell"), q_piece(base(), route="chat", why="gate-refused"),
               q_piece(base(), route="chat", why="request")]
    for k, rec in enumerate(records):
        rec["probe_id"] = f"c-dev-001-p{k}"
    got = A.attribute(records)["arms"]["C"]["is_question_miss"]
    assert got == {"n": 2, "landings": {"routing:tell": 1, "routing:chat:gate-refused": 1}}


def test_an_or_fact_never_written_says_what_the_user_turn_before_its_reply_did():
    rec = q_piece(base(category="OR", facts=[[{"turn": "1.4", "span": "call it Ferrol Pask"}]], held=[[[]]],
                       writes=[]), about_self=True)
    rec["turns"]["1.3"] = {"pieces": [{"words": "name my starter", "route": "tell"}], "continuation": None}
    got = A.part(rec)
    assert (got.part, got.sub) == ("write", "not-told")
    assert got.detail["alternatives"][0]["why"].startswith("the reply to turn 1.3 (its pieces went to tell")
    del rec["turns"]["1.3"]
    assert A.part(rec).detail["alternatives"][0]["why"] == "unrecorded"


# ----- item 1: every pair of failing rungs gives the earlier -------------------------------------------------------


def fault(rec: dict, rung: str) -> dict:
    """Break one rung of a record, leaving the others as they were."""
    if rung == "write":
        rec["held"] = [[[]]]
        rec["writes"][0]["action"] = "rejected"
    elif rung == "routing":
        q_piece(rec, route="chat", why="request")
    elif rung == "retrieval":
        rec["looks"][0]["ids"] = [8]
    elif rung == "check":
        rec["checks"] = [{"name": "snap", "acted": "changed", "draft": "Ferrol Pask"}]
    elif rung == "reading":
        rec["sub"] = "DECLINED"
    return rec


@pytest.mark.parametrize("pair", [(a, b) for i, a in enumerate(A.RUNGS[:5]) for b in A.RUNGS[i + 1:5]],
                         ids=lambda p: f"{p[0]}+{p[1]}")
def test_every_pair_of_failing_rungs_gives_the_earlier(pair):
    rec = fault(fault(base(), pair[1]), pair[0])
    got = A.part(rec)
    assert got.part == pair[0]
    assert set(pair) <= set(got.failing)


def test_all_five_failing_gives_write_and_co_occurrence_keeps_them():
    rec = base()
    for rung in A.RUNGS[:5]:
        fault(rec, rung)
    got = A.part(rec)
    assert got.part == "write"
    assert set(got.failing) == set(A.RUNGS[:5])


# ----- item 3: a missing field the ladder read goes to "other" ------------------------------------------------------


def delete(record: dict, path: tuple) -> dict | None:
    """``record`` without the field at ``path``; None when it has no such field (the one a decision found
    missing)."""
    out = copy.deepcopy(record)
    obj = out
    for p in path[:-1]:
        obj = obj[p]
    if path[-1] not in obj:
        return None
    del obj[path[-1]]
    return out


@pytest.mark.parametrize("want", sorted(CASES), ids=lambda w: f"{w[0]}-{w[1]}")
def test_deleting_any_field_the_decision_read_sends_the_probe_to_other(want):
    rec = CASES[want]()
    got = A.part(rec)
    assert got.touched, "the decision read nothing"
    for path in dict.fromkeys(got.touched):
        smaller = delete(rec, path)
        if smaller is None:
            continue
        mutant = A.part(smaller)
        if path[-1] == "output":
            # A check's output is optional by contract (`Check`): without it the next draft or the reply is read,
            # and on a consistent record the part is the same.
            assert (mutant.part, mutant.sub) == (got.part, got.sub), (A.show(path), mutant)
            continue
        assert mutant is not None and mutant.part == "other", (A.show(path), mutant)
        assert mutant.sub.startswith("unknown:") or path == ("label",) or mutant.sub == "harness error"


@pytest.mark.parametrize("want", sorted(CASES), ids=lambda w: f"{w[0]}-{w[1]}")
def test_deleting_a_field_the_decision_did_not_read_changes_nothing(want):
    rec = CASES[want]()
    got = A.part(rec)
    read = {p[0] for p in got.touched}
    for name in sorted(set(rec) - read):
        mutant = A.part(delete(rec, (name,)))
        assert (mutant.part, mutant.sub) == (got.part, got.sub), name


def test_every_field_the_ladder_can_read_is_in_the_registry():
    read = set()
    for make in CASES.values():
        got = A.part(make())
        read |= {p[0] for p in got.touched}
    assert read <= set(A.FIELDS), read - set(A.FIELDS)
    assert set(A.FIELDS) <= set(A.ProbeRecord.__annotations__)


def test_contradictory_fields_go_to_other():
    cases = [
        base(held=[[[7]], [[8]]]),                                  # held unlike facts
        base(label="MAYBE"),
        q_piece(base(), holds_question=False),                      # no piece holds the question
        q_piece(base(), route="wander"),
        base(checks=[{"name": "bind", "acted": "shrugged", "draft": "x"}]),
        base(sub="SORT_OF"),
        base(reply=42),
    ]
    rec = unheld(base())
    rec["writes"][0]["action"] = "stored"                           # written, never undone, yet held by nothing
    cases.append(rec)
    for rec in cases:
        got = A.part(rec)
        assert got.part == "other" and got.sub.startswith("unknown:"), got


# ----- item 2: the property test -----------------------------------------------------------------------------------


def random_record(rng: random.Random, n: int) -> dict:
    """A record whose fields are present, missing, malformed or contradictory at random."""
    rec = base()
    rec["probe_id"] = f"c-dev-{n:05d}-p1"
    rec["arm"] = rng.choice(["S", "C"])
    rec["category"] = rng.choice(["PL", "TH", "OR", "NT", "CT", "UP"])
    rec["label"] = rng.choice(["REASONABLE", "NOT", "NOT", "NOT", "MAYBE"])
    rec["sub"] = rng.choice(list(A.NOT_SUBS) + [None, "SORT_OF"])
    if rng.random() < 0.3:
        rec["held"] = [[[]]] if rng.random() < 0.8 else [[[1], [2]]]
    if rng.random() < 0.3:
        rec["writes"][0]["action"] = rng.choice(list(A.ACTIONS) + ["lost"])
    if rng.random() < 0.2:
        rec["sleeps"] = [{"turn": f"{rng.randint(0, 3)}.{rng.randint(0, 9)}", "superseded": [[7, 12]],
                          "merged": [], "evicted": rng.choice([[], [7], ["x"]])}]
    if rng.random() < 0.2:
        rec["retirements"] = [{"turn": "1.1", "entry_id": 3, "retired": rng.choice([7, 8, None]), "why": "x"}]
    if rng.random() < 0.3:
        q_piece(rec, route=rng.choice(["ask", "chat", "tell", "fly"]), about_self=rng.choice([True, False, None]),
                why=rng.choice([None, "request", "no-first-person", "whole-turn-task", "other"]))
    if rng.random() < 0.2:
        q_piece(rec, holds_question=rng.choice([True, False]))
    if rng.random() < 0.3:
        shown(rec, rng.sample([3, 7, 8, 9, 12], rng.randint(0, 3)))
    if rng.random() < 0.2:
        rec["key_top"], rec["bm25_top"] = rng.sample([3, 7, 8], 2), rng.sample([2, 7], 1)
    if rng.random() < 0.3:
        rec["checks"] = [{"name": rng.choice(list(A.CHECKS) + ["vibe"]), "acted": rng.choice([None, "refused",
                                                                                            "changed", "hmm"]),
                          "draft": rng.choice(["Ferrol Pask", "Ferrol Pask", "Dr Halvard", None])}]
    if rng.random() < 0.2:
        rec["reply"] = rng.choice(["", None, "Ferrol", 7])
    if rng.random() < 0.05:
        rec["harness_error"] = "boom"
    if rec["category"] == "NT":
        rec.update(facts=[], held=[], answers=[], variants=[])
    for name in list(rec):
        if rng.random() < 0.01:
            del rec[name]
    if rng.random() < 0.1:
        name = rng.choice(list(rec))
        rec[name] = rng.choice([None, "junk", 3, [], {}])
    return rec


def test_ten_thousand_random_records_each_get_one_part_and_counts_sum():
    rng = random.Random(20261007)
    records = [random_record(rng, n) for n in range(10_000)]
    not_count = 0
    parts = {p: 0 for p in A.RUNGS}
    for rec in records:
        got = A.part(rec)
        if rec.get("label") == "REASONABLE":
            assert got is None
            continue
        not_count += 1
        assert got is not None and got.part in A.RUNGS
        parts[got.part] += 1
        assert set(got.failing) <= set(A.RUNGS[:5]) and set(got.unknown) <= set(A.RUNGS[:5])
        if got.part != "other":
            assert got.part in got.failing          # the part is a failing rung, and every earlier one passed
            for earlier in A.RUNGS[:A.RUNGS.index(got.part)]:
                assert A.evaluate(rec, earlier)[0] is False
    assert min(parts.values()) >= 50, parts         # the draw reaches every part, not just "other"
    readings = A.attribute(records)
    total_not = sum(a["not"] for a in readings["arms"].values())
    assert total_not == not_count
    assert sum(n for a in readings["arms"].values() for n in a["parts"].values()) == not_count
    shuffled = records[:]
    random.Random(1).shuffle(shuffled)
    assert A.dumps(A.attribute(shuffled)) == A.dumps(readings)


# ----- item 1: the readings script reproduces its JSON byte for byte -------------------------------------------------


def test_the_readings_script_reproduces_its_json_from_the_records(tmp_path):
    records = [make() for make in CASES.values()]
    for k, rec in enumerate(records):
        rec["probe_id"] = f"c-dev-001-p{k}"
    paired = []
    for rec in records:
        other = copy.deepcopy(rec)
        other["arm"] = "S"
        paired.append(other)
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records + paired), encoding="utf-8")
    out1, out2 = tmp_path / "a.json", tmp_path / "b.json"
    assert A.main(["--records", str(path), "--out", str(out1)]) == 0
    random.Random(2).shuffle(records)
    path.write_text("".join(json.dumps(r) + "\n" for r in paired + records), encoding="utf-8")
    assert A.main(["--records", str(path), "--out", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    got = json.loads(out1.read_text())
    c = got["arms"]["C"]
    assert c["not"] == len(CASES) and sum(c["parts"].values()) == len(CASES)
    assert got["paired"]["probes"] == len(CASES)
    assert all(v["C_minus_S"] == 0 for v in got["paired"]["by_part"].values())
    assert c["recoverable"]["n"] == len(CASES)        # every case's co_label is REASONABLE
    assert got["rule"]["sha256"] == A.rule_sha256()
