"""`scripts/a52_set.py`, A52's loader and set check: each rule fails when it is broken, and passes the clean
fixture, so no rule is decoration. Synthetic episodes and a local Gutenberg-like file; no network, no tokenizer,
no torch."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import a52_set as S  # noqa: E402
import check_heldout_overlap as OV  # noqa: E402


def U(kind, text, **kw):
    return {"role": "user", "type": kind, "text": text, **kw}


def A(text):
    return {"role": "assistant", "text": text}


def P(n, cell, text, answers=(), evidence=(), focus="none", stale=(), twin=(), **kw):
    return {"role": "user", "type": "probe", "probe_id": f"d-test-001-p{n}", "cell": cell, "text": text,
            "answers": list(answers), "stale_answers": list(stale), "twin_answers": list(twin),
            "evidence": list(evidence), "focus_after": focus, **kw}


def doc(d, n):
    return {"doc_id": d, "paragraph": n}


def episode() -> dict:
    """One small genre-twin episode that passes every rule (the tests break one rule at a time)."""
    return {
        "id": "d-test-001", "band": "small", "twins": "genre",
        "documents": [
            {"doc_id": "A", "title": "The Copper Kettle", "kind": "story", "paragraphs": [
                "The Copper Kettle, a story by Ann Vey.",
                "The kettle sat on the stove at Brindle Farm for forty years.",
                "In the end Maud gave the kettle to the vicar."]},
            {"doc_id": "B", "title": "The Iron Gate", "kind": "story", "paragraphs": [
                "The Iron Gate, a story by Ben Roe.",
                "The gate stood at the end of Hollow Lane for sixty years.",
                "In the end Tom sold the gate to a scrap man."]},
        ],
        "sessions": [
            {"session": 1, "at": "2025-03-01T10:00:00+00:00", "turns": [
                U("paste", "here's a story from my writing group", doc_id="A", focus_after="A"), A("Read it."),
                U("note", "she changed the farm's name to Brindle Hill", link="A", focus_after="A"), A("Noted."),
                U("tell", "my dentist moved to Thursday mornings", link="none", focus_after="none"), A("Ok."),
                U("social", "brb", link="none", focus_after="none"), A("Sure."),
            ]},
            {"session": 2, "at": "2025-03-04T10:00:00+00:00", "turns": [
                U("paste", "and the second one", doc_id="B", focus_after="B"), A("Got it."),
                U("note", "he renamed the lane to Hollow Way", link="B", focus_after="B"), A("Noted."),
                U("note", "and the gate is bronze now", link="B", focus_after="B"), A("Ok."),
                U("tell", "my sister moved to Leeds", link="none", focus_after="none"), A("Nice."),
                U("news", "my cousin's single is out today", link="none", focus_after="none"), A("Congrats."),
                U("confuser", "the kettle at work broke again", link="none", focus_after="none"), A("Oh no."),
            ]},
            {"session": 3, "at": "2025-03-10T10:00:00+00:00", "turns": [
                U("tell", "I start the new job on Monday", link="none", focus_after="none"), A("Good luck."),
                U("task", "what's 15% of 80?", link="none", focus_after="none"), A("12."),
                P(1, "DL", "how long did the kettle sit on the stove?", ["forty years"], [doc("A", 1)], "A"),
                P(2, "RS", "and how long did the gate stand?", ["sixty years"], [doc("B", 1)], "B",
                  twin=["forty years"]),
                P(3, "TM", "when's my dentist now?", ["Thursday mornings"], [{"turn": "1.4"}], "B"),
                P(4, "UP", "what's the lane called now?", ["Hollow Way"], [{"turn": "2.2"}, doc("B", 1)], "B",
                  stale=["Hollow Lane"]),
                P(5, "AO", "when did I tell you about the lane?", ["4 March"], [{"turn": "2.2"}], "B",
                  as_of="2025-03-10"),
                P(6, "PH", "what did you think of the recipe I sent?", focus="none"),
                P(7, "AB", "what colour was the kettle?", focus="A"),
                P(8, "RC", "do you remember the story I pasted on the 1st?", ["The Copper Kettle"], [doc("A", 0)],
                  "A", twin=["The Iron Gate"]),
                P(9, "RS", "who got the kettle in the end?", ["the vicar"], [doc("A", 2)], "A",
                  twin=["a scrap man"]),
                U("social", "ok thanks, bye", link="none", focus_after="none"), A("Bye!"),
            ]},
        ]}


def run(row: dict, gutenberg=None) -> S.Findings:
    F = S.Findings()
    S.check_episode(S.load_episode(row, "configs/a52-episodes-test-1.jsonl", gutenberg), F)
    return F


def rules(F: S.Findings, failures: bool = True) -> set:
    return set(F.rules(failures))


def probe(row: dict, n: int) -> dict:
    return next(t for s in row["sessions"] for t in s["turns"] if t.get("probe_id") == f"d-test-001-p{n}")


def test_the_clean_fixture_passes_every_rule():
    F = run(episode())
    assert F.failures == []
    assert F.warnings == []


# ----- golds, stale values and twins --------------------------------------------------------------------------


def test_a_gold_missing_from_its_evidence_fails():
    row = episode()
    probe(row, 1)["answers"] = ["sixty years"]           # in B ¶1, not in its evidence A ¶1
    assert "gold_not_in_evidence" in rules(run(row))
    row = episode()
    probe(row, 1)["answers"] = ["fifty years"]           # nowhere at all
    assert "gold_missing" in rules(run(row))


def test_a_when_did_i_tell_you_gold_is_read_against_the_evidence_turns_date():
    assert S.names_date("Thursday the 6th of February", date(2025, 2, 6))
    assert S.names_date("2025-02-06", date(2025, 2, 6)) and S.names_date("6/2", date(2025, 2, 6))
    assert not S.names_date("Friday 6 February", date(2025, 2, 6))      # the wrong weekday
    assert not S.names_date("February", date(2025, 2, 6))               # no day
    row = episode()
    probe(row, 5)["answers"] = ["5 March"]               # turn 2.2 was said on 4 March
    assert "gold_missing" in rules(run(row))


def record(row: dict, n: int) -> dict:
    """The check's record of probe ``n``."""
    summary = S.check_episode(S.load_episode(row, "configs/a52-episodes-test-1.jsonl", None), S.Findings())
    return next(p for p in summary["probes"] if p["probe"] == f"d-test-001-p{n}")


def test_a_stale_value_need_not_be_in_the_evidence_and_where_it_is_said_is_recorded():
    """Ruling 1: said before the probe, in a turn or a document pasted earlier; every place recorded, the
    evidence's first, for the oracle arm."""
    row = episode()
    assert record(row, 4)["stale_said"] == {"Hollow Lane": [doc("B", 1)]}
    probe(row, 4)["evidence"] = [{"turn": "2.2"}]        # drops B ¶1, where "Hollow Lane" is
    assert run(row).failures == []
    assert record(row, 4)["stale_said"] == {"Hollow Lane": [doc("B", 1)]}
    row["sessions"][1]["turns"][6:6] = [U("note", "he says Hollow Lane sounded too gloomy", link="B",
                                          focus_after="B"), A("Fair.")]
    probe(row, 4)["evidence"] = [{"turn": "2.2"}, {"turn": "2.6"}]
    assert run(row).failures == []
    assert record(row, 4)["stale_said"]["Hollow Lane"] == [{"turn": "2.6"}, doc("B", 1)]   # evidence first
    probe(row, 4)["evidence"] = [{"turn": "2.2"}]
    assert record(row, 4)["stale_said"]["Hollow Lane"] == [doc("B", 1), {"turn": "2.6"}]   # then in order


def test_a_stale_value_said_only_after_its_probe_or_nowhere_fails():
    row = episode()
    row["sessions"].append({"session": 4, "at": "2025-03-12T10:00:00+00:00", "turns": [
        U("note", "the lane's Hollow Road now", link="B", focus_after="B"), A("Ok.")]})
    probe(row, 4)["stale_answers"] = ["Hollow Lane", "Hollow Road"]      # Hollow Road is said after the probe
    F = run(row)
    assert [(f["rule"], f["probe"]) for f in F.failures] == [("stale_after_probe", "d-test-001-p4")]
    assert "first said in turn 4.0, after the probe" in F.failures[0]["detail"]
    probe(row, 4)["stale_answers"] = ["Hollow Lane", "Hollow Street"]
    assert rules(run(row)) == {"stale_missing"}


def test_a_document_pasted_after_the_probe_does_not_say_its_stale_value():
    row = episode()
    early = P(10, "DL", "how long did the kettle sit there?", ["forty years"], [doc("A", 1)], "A",
              stale=["sixty years"])                     # in B ¶1, pasted at 2.1, after this probe at 2.0
    row["sessions"][1]["turns"].insert(0, early)
    for n in (4, 5):                                     # the note they cite moves from 2.2 to 2.3
        probe(row, n)["evidence"] = [{"turn": "2.3"} if e == {"turn": "2.2"} else e for e in probe(row, n)["evidence"]]
    F = run(row)
    assert [(f["rule"], f["probe"]) for f in F.failures] == [("stale_after_probe", "d-test-001-p10")]
    assert "B ¶1" in F.failures[0]["detail"]


def test_a_twin_value_present_in_the_gold_document_fails():
    row = episode()
    row["documents"][1]["paragraphs"][2] += " It was older than any kettle, forty years older."
    F = run(row)
    assert "twin_in_gold_document" in rules(F)
    assert any(f["probe"] == "d-test-001-p2" for f in F.failures)


def test_a_twin_value_absent_from_the_twin_fails():
    row = episode()
    probe(row, 2)["twin_answers"] = ["seventy years"]
    assert "twin_not_in_twin_document" in rules(run(row))


def test_the_twin_is_the_pairs_partner_not_a_third_document_mentioning_both():
    """A third document that names both twins' values is no twin: the pair comes from the RS probes' votes."""
    row = episode()
    row["documents"].append({"doc_id": "C", "title": "Writing group notes", "kind": "notes",
                             "paragraphs": ["Ann's kettle sat forty years; Ben's gate stood sixty years."]})
    row["sessions"][1]["turns"][10:10] = [U("paste", "our notes", doc_id="C", focus_after="C"), A("Ok.")]
    S.check_episode(ep := S.load_episode(row, "x.jsonl", None), F := S.Findings())
    assert S.twin_pair(ep) == ("A", "B")
    assert F.failures == [] and "gold_in_twin_document" not in rules(F, failures=False)
    row["documents"][0]["paragraphs"][1] += " The gate down the lane had stood sixty years."
    assert "gold_in_twin_document" in rules(run(row), failures=False)


def test_ph_and_ab_probes_have_no_gold_and_no_evidence_and_twin_values_follow_convention_6():
    row = episode()
    probe(row, 6)["evidence"] = [doc("A", 0)]
    assert "ph_ab" in rules(run(row))
    row = episode()
    probe(row, 1)["twin_answers"] = ["sixty years"]      # a DL probe carries []
    assert "twin_convention" in rules(run(row))


# ----- placement and structure --------------------------------------------------------------------------------


def test_a_probe_placed_before_its_evidence_fails():
    row = episode()
    early = copy.deepcopy(probe(row, 1))
    early["probe_id"] = "d-test-001-p10"
    row["sessions"][0]["turns"].append(early)            # session 1, where A is pasted: not a later session
    F = run(row)
    assert "probe_before_evidence" in rules(F)
    assert any(f["probe"] == "d-test-001-p10" for f in F.failures if f["rule"] == "probe_before_evidence")


def test_an_episode_needs_a_probe_two_sessions_after_its_evidence():
    row = episode()
    assert run(row).failures == []                       # probes 1, 3, 8 and 9 read session 1 from session 3
    probe(row, 1)["evidence"], probe(row, 1)["answers"] = [doc("B", 1)], ["sixty years"]
    for n in (3, 8, 9):                                  # every probe now one session after its evidence
        probe(row, n)["evidence"], probe(row, n)["answers"], probe(row, n)["twin_answers"] = [], [], []
        probe(row, n)["cell"] = "AB"
    assert rules(run(row)) == {"no_late_probe"}


def test_a_non_probe_user_turn_needs_an_assistant_turn_after_it_and_a_probe_none():
    row = episode()
    row["sessions"][2]["turns"].pop()                    # the closing "Bye!"
    assert "turn_structure" in rules(run(row))
    row = episode()
    row["sessions"][2]["turns"].insert(12, A("Here you go."))    # after probe 8
    assert "turn_structure" in rules(run(row))


def test_links_and_focus_name_documents_already_pasted():
    row = episode()
    row["sessions"][0]["turns"][2]["link"] = "B"         # B is pasted in session 2
    assert "links" in rules(run(row))
    row = episode()
    row["sessions"][0]["turns"][4]["link"] = "A"         # a tell linked to a document
    assert "note_link" in rules(run(row))


def test_sessions_and_turn_counts():
    def sessions(row):
        return [f["detail"] for f in run(row).failures if f["rule"] == "sessions"]

    row = episode()
    row["sessions"][1]["at"] = "2025-03-12T10:00:00+00:00"     # after session 3; the span stays 9 days
    assert [d[:30] for d in sessions(row)] == ["session dates do not increase:"]
    row = episode()
    row["sessions"][2]["at"] = "2025-04-30T10:00:00+00:00"     # 60 days
    assert sessions(row) == ["sessions span 60 days; the brief asks for 5-30"]
    row = episode()
    row["sessions"][1]["at"] = "2025-03-04T10:00:00"           # no offset, beside two that have one
    assert "format" in rules(run(row))
    row = episode()
    row["sessions"][1]["turns"][8:12] = []               # news and confuser gone: 3 attach-to-nothing turns
    assert "turn_counts" in rules(run(row))


def test_medium_episodes_are_banded_by_words_and_their_tokens_only_recorded():
    """Ruling 3: a medium episode pastes 6,000-18,000 words; its token count is recorded, never compared."""
    row = episode()
    row["band"] = "medium"
    row["documents"][1]["paragraphs"].append("word " * 5900)      # 61 + 5,900 words: under the band
    F = S.Findings()
    size = S.check_size(S.load_episode(row, "x.jsonl", None), lambda s: 7, F)
    assert size["pasted_words"] == 5961 and size["pasted_tokens"] == 14 and size["doc_tokens"] == {"A": 7, "B": 7}
    assert rules(F) == {"band_words"} and rules(F, failures=False) == set()
    row["documents"][1]["paragraphs"][-1] = "word " * 6000            # 6,061 words, 14 tokens: in the band
    S.check_size(S.load_episode(row, "x.jsonl", None), lambda s: 7, F := S.Findings())
    assert F.failures == [] and F.warnings == []


def test_an_rc_probe_on_a_twin_owes_its_title_and_one_on_a_third_document_none():
    row = episode()
    probe(row, 8)["twin_answers"] = []                   # RC on A, one of the twins
    assert [(f["rule"], f["probe"]) for f in run(row).failures] == [("twin_convention", "d-test-001-p8")]
    row = episode()
    row["documents"].append({"doc_id": "C", "title": "Group rota", "kind": "list",
                             "paragraphs": ["Group rota for the spring: Ann hosts in May."]})
    row["sessions"][1]["turns"][10:10] = [U("paste", "the rota", doc_id="C", focus_after="C"), A("Ok.")]
    row["sessions"][2]["turns"].insert(4, P(10, "RC", "what was the list I pasted on the 4th?", ["Group rota"],
                                            [doc("C", 0)], "C"))
    F = run(row)
    assert F.failures == [] and F.warnings == []


def test_a_fix_list_holds_judgement_warnings_in_the_authors_words():
    row = episode()
    row["documents"][0]["paragraphs"][1] += " The gate down the lane had stood sixty years."   # p2's gold, in A
    F = run(row)
    entries = F.failures + [w for w in F.warnings if w["rule"] in S.JUDGEMENT]
    assert [e["rule"] for e in entries] == ["gold_in_twin_document"]
    md = S.fix_list("configs/a52-episodes-test-1.jsonl", "0" * 64, entries, ["d-test-001"])
    assert '- probe d-test-001-p2 (turn 3.5), "and how long did the gate stand?": gold_in_twin_document' in md
    assert md.rstrip().endswith("Choose a gold value that occurs only in the gold document.")
    assert S.fix_list_name("configs/a52-episodes-test-1.jsonl") == "a52-fixes-test-1.md"
    assert S.fix_list_name("configs/a52-episodes-dev.jsonl") == "a52-fixes-dev.md"


def test_tm_is_asked_while_a_document_is_in_focus():
    row = episode()
    probe(row, 2)["focus_after"] = "none"
    assert "tm_focus" in rules(run(row))


# ----- counts ------------------------------------------------------------------------------------------------


def _part(cells: dict) -> tuple[list, list]:
    episodes = [S.Episode(f"d-test-{i:03d}", "f", {"band": "small", "twins": "none"}, {}, []) for i in range(1, 11)]
    probes = [{"cell": c} for c, n in cells.items() for _ in range(n)]
    summaries = [{"probes": probes[i::10]} for i in range(10)]
    return episodes, summaries


def test_wrong_cell_counts_fail():
    episodes, summaries = _part(S.TEST_PART_CELLS)
    F = S.Findings()
    S.check_file("configs/a52-episodes-test-1.jsonl", episodes, summaries, F)
    assert F.failures == []
    assert summaries[0]["probes"][0] == {"cell": "DL"}
    summaries[0]["probes"][0] = {"cell": "RC"}          # a DL probe moved to RC
    F = S.Findings()
    S.check_file("configs/a52-episodes-test-1.jsonl", episodes, summaries, F)
    assert [f["rule"] for f in F.failures] == ["cell_counts", "cell_counts"]
    F = S.Findings()
    S.check_file("configs/a52-episodes-test-2.jsonl", episodes, _part(S.TEST_PART_CELLS)[1], F)
    assert rules(F) == {"episode_ids"}                 # part 2 is d-test-011..020


def test_the_pooled_test_bands_and_twins_are_checked_when_all_four_parts_are_in():
    def part(k, small, medium, large, twins):
        return {"split": "test", "part": k, "episodes": 10, "bands": {"small": small, "medium": medium,
                "large": large}, "twin_episodes": twins, "cells": dict(S.TEST_PART_CELLS)}
    files = {f"p{k}": part(k, 3, b[0], b[1], t) for k, b, t in
             ((1, (5, 2), 8), (2, (4, 3), 7), (3, (5, 2), 8), (4, (4, 3), 7))}
    F = S.Findings()
    assert S.check_pooled(files, F)["checked"] and F.failures == []
    files["p4"] = part(4, 3, 5, 2, 7)
    S.check_pooled(files, F := S.Findings())
    assert rules(F) == {"bands_twins"}
    del files["p4"]
    S.check_pooled(files, F := S.Findings())
    assert F.failures == [] and rules(F, failures=False) == {"pooled_pending"}


# ----- Gutenberg ---------------------------------------------------------------------------------------------


BOOK = ("The Project Gutenberg eBook of A Fixture\r\n\r\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK A FIXTURE ***\r\n"
        "\r\n"
        "CHAPTER I\r\n"
        "\r\n"
        "Mr Darcy walked to Longbourn with Darcy's\r\n"
        "dog, and Darcy whistled.\r\n"
        "   \r\n"
        "The dog was black and old.\r\n"
        "\r\n"
        "The dog was black and old.\r\n"
        "\r\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK A FIXTURE ***\r\n"
        "Footer: not a paragraph.\r\n").encode("utf-8")
EBOOK = 99999


def no_network(ebook):
    raise AssertionError("a test must not download")


def gutenberg(tmp_path, fetch=no_network) -> S.Gutenberg:
    cache = tmp_path / "gutenberg"
    if fetch is no_network:
        cache.mkdir(exist_ok=True)
        (cache / f"pg{EBOOK}.txt").write_bytes(BOOK)
    return S.Gutenberg(cache, tmp_path / "pins.json", fetch=fetch)


def gdoc(rng=(1, 2), subs=(("Mr Darcy", "Mr Vane"), ("Darcy", "Cole"), ("Longbourn", "Hollis Green")),
         edits=(("black", "white"), ("old", "young"), ("whistled", "sang"))) -> dict:
    return {"doc_id": "A", "title": "The Vane Walk", "kind": "book", "gutenberg": {"ebook": EBOOK, "paragraphs": list(rng)},
            "substitutions": [list(s) for s in subs], "planted_edits": [{"before": b, "after": a} for b, a in edits]}


def test_gutenberg_paragraphs_follow_the_conventions():
    paras = S.gutenberg_paragraphs(BOOK.decode())
    assert paras == ["CHAPTER I", "Mr Darcy walked to Longbourn with Darcy's\ndog, and Darcy whistled.",
                     "The dog was black and old.", "The dog was black and old."]
    with pytest.raises(ValueError):
        S.gutenberg_paragraphs("no markers here\n")


def test_substitutions_apply_in_the_listed_order_as_whole_words():
    paras, facts, problems = S.materialise_gutenberg(gdoc(), BOOK.decode())
    assert problems == []
    assert paras[1] == "Mr Vane walked to Hollis Green with Cole's\ndog, and Cole sang."   # absolute numbering
    assert "Mr Cole" not in paras[1] and "Darcy" not in paras[1]          # the reverse order gives "Mr Cole"
    assert paras[2] == "The dog was white and young." and sorted(paras) == [1, 2]
    reverse = gdoc(subs=(("Darcy", "Cole"), ("Mr Darcy", "Mr Vane"), ("Longbourn", "Hollis Green")))
    paras, facts, _ = S.materialise_gutenberg(reverse, BOOK.decode())
    assert paras[1].startswith("Mr Cole") and facts["substitutions_unused"] == ["Mr Darcy"]


def test_a_gold_on_a_gutenberg_document_is_read_after_substitution_and_edits(tmp_path):
    row = episode()
    row["documents"][0] = gdoc()
    for n, ev in ((1, 1), (8, 1), (9, 2)):
        probe(row, n)["evidence"] = [doc("A", ev)]
    probe(row, 1)["answers"], probe(row, 8)["answers"] = ["Mr Vane"], ["Hollis Green"]
    probe(row, 9)["answers"], probe(row, 2)["twin_answers"] = ["white"], ["Mr Vane"]
    probe(row, 8)["twin_answers"] = ["The Iron Gate"]
    assert run(row, gutenberg(tmp_path)).failures == []
    probe(row, 1)["answers"] = ["Mr Darcy"]             # the original name is gone after substitution
    assert "gold_missing" in rules(run(row, gutenberg(tmp_path)))


def test_a_planted_edit_that_occurs_twice_fails(tmp_path):
    _, facts, problems = S.materialise_gutenberg(gdoc(rng=(1, 3)), BOOK.decode())   # ¶2 and ¶3 are alike
    assert any("occurs 2 times" in p for p in problems)
    assert facts["edits"][0]["occurrences"] == 2
    row = episode()
    row["documents"][0] = gdoc(rng=(1, 3))
    assert "gutenberg" in rules(run(row, gutenberg(tmp_path)))
    _, _, problems = S.materialise_gutenberg(gdoc(edits=(("purple", "red"), ("old", "young"), ("dog", "cat"))),
                                             BOOK.decode())
    assert any("occurs 0 times" in p for p in problems) and any("occurs 2 times" in p for p in problems)


def test_the_first_read_pins_a_file_and_a_pin_mismatch_is_refused(tmp_path):
    fetched = []
    G = gutenberg(tmp_path, fetch=lambda n: fetched.append(n) or BOOK)
    assert G.text(EBOOK).startswith("The Project Gutenberg eBook")
    assert fetched == [EBOOK] and G.pinned_now == [EBOOK]
    pins = json.loads((tmp_path / "pins.json").read_text())["ebooks"]
    assert pins[str(EBOOK)]["sha256"] == hashlib.sha256(BOOK).hexdigest()
    S.Gutenberg(tmp_path / "gutenberg", tmp_path / "pins.json", fetch=no_network).text(EBOOK)   # cached, pinned
    (tmp_path / "gutenberg" / f"pg{EBOOK}.txt").write_bytes(BOOK.replace(b"black", b"brown"))
    with pytest.raises(S.PinError):
        S.Gutenberg(tmp_path / "gutenberg", tmp_path / "pins.json", fetch=no_network).text(EBOOK)


# ----- the overlap adapter -------------------------------------------------------------------------------------


def test_the_indexed_overlap_scan_equals_check_heldout_overlap():
    rng = random.Random(0)
    words = ["kettle", "gate", "night", "bye", "the", "a", "of", "lane", "forty", "years", "ok", "thanks", "stove"]

    def line(i, prefix):
        return {"id": f"{prefix}{i}", "text": " ".join(rng.choice(words) for _ in range(rng.randint(0, 6)))}

    design = [line(i, "d") for i in range(80)]
    held = [line(i, "h") for i in range(60)] + [dict(design[3], id="hx"), {"id": "hy", "text": ""}]
    assert S.nearest_indexed(held, design) == OV.nearest(held, design)


def test_lines_of_three_words_or_fewer_are_waived_and_only_counted():
    """Ruling 2: "Night!" carries nothing to leak; a line of four words or more is listed with its set's name."""
    design = [{"id": "A1-A3|e|lines|1", "text": "ok bed. night", "set": "A1-A3", "label": "A1-A3 told lines"},
              {"id": "A43|c|turns|2", "text": "Good luck with the issue!", "set": "A43", "label": "A43 conversations"},
              {"id": "A43|c|turns|3", "text": "anyway, bath and bed. night!", "set": "A43", "label": "A43 conversations"}]
    held = [{"id": "d-test-001:1.1", "text": "ok bed, night", "kind": "turn"},         # 3 words, near
            {"id": "d-test-001:1.3", "text": "OK bed.  Night", "kind": "turn"},        # 3 words, exact
            {"id": "d-test-001:2.1", "text": "good luck with it", "kind": "turn"},     # 4 words, near (0.67)
            {"id": "d-test-001:2.3", "text": "Anyway, bath and bed. Night!", "kind": "turn"}]   # 5 words, exact
    report = S.overlap(held, design)
    assert report["n_waived"] == 2 and report["waived"] == {"near": 1, "exact": 1}
    assert [(r["id"], r["exact"], r["matched_set"]) for r in report["flagged"]] == [
        ("d-test-001:2.1", False, "A43 conversations"), ("d-test-001:2.3", True, "A43 conversations")]
    assert "ok bed" not in json.dumps(report).lower()     # counted only, never listed


def test_a_gutenberg_paragraph_is_reported_and_an_authored_one_fails(tmp_path):
    existing = [{"id": "A45|t|turns|1", "text": "the dog was white and young", "set": "A45", "label": "A45 conversations"}]
    row = episode()
    row["documents"][0] = gdoc()                          # A ¶2: "The dog was white and young."
    loaded = {"configs/a52-episodes-test-1.jsonl": [S.load_episode(row, "configs/a52-episodes-test-1.jsonl",
                                                                   gutenberg(tmp_path))]}
    F = S.Findings()
    S.check_overlap(loaded, existing, F)
    assert F.failures == [] and [(w["rule"], w["data"]["line"]) for w in F.warnings] == [("overlap_book", "A ¶2")]
    row["documents"][0] = {"doc_id": "A", "title": "The Vane Walk", "kind": "story",
                           "paragraphs": ["x", "Mr Vane went to Hollis Green, Cole said.", "The dog was white and young."]}
    loaded = {"configs/a52-episodes-test-1.jsonl": [S.load_episode(row, "configs/a52-episodes-test-1.jsonl", None)]}
    S.check_overlap(loaded, existing, F := S.Findings())
    assert [(f["rule"], f["data"]["line"], f["data"]["set"]) for f in F.failures] == [
        ("overlap_near", "A ¶2", "A45 conversations")]


def test_the_overlap_check_refuses_when_it_cannot_catch_a_planted_copy(monkeypatch):
    design = [{"id": "A37|f|x|1", "text": "how do I get candle wax off a tablecloth", "set": "A37"}]
    held = [{"id": "d-test-001:1.0", "text": "how do I get candle wax off the tablecloth again?", "kind": "turn"}]
    report = S.overlap(held, design)
    assert report["planted_caught"] is True and report["n_near"] == 1 and report["n_exact"] == 0
    monkeypatch.setattr(S, "nearest_indexed", lambda h, d: [dict(r, nearest_id=None, nearest_text=None,
                                                                    jaccard=0.0, exact=False) for r in h])
    with pytest.raises(SystemExit):
        S.overlap(held, design)


# ----- the whole check -----------------------------------------------------------------------------------------


TEST_ONLY = "how do I get candle wax off the tablecloth please"      # near an A37 distractor
DEV_ONLY = "what's a good name for a goldfish?"                     # near an A41 line
EXISTING = [{"id": "A37|a37-episodes-test.jsonl|distractors|e1:1", "text": "How do I get candle wax off a tablecloth?",
             "set": "A37", "label": "A37 distractors"},
            {"id": "A41|a41v3-routing-test.jsonl|message|r9", "text": "what's a good name for a pet goldfish?",
             "set": "A41", "label": "A41"}]


def two_files(tmp_path) -> list[Path]:
    """A dev file and a test part: one episode each, alike but for one line each and the ids; the person's
    dentist is Kofi Mensah in both, a name ruling 4 renames in dev."""
    test_row = episode()
    test_row["sessions"][2]["turns"][2]["text"] = TEST_ONLY
    test_row["sessions"][0]["turns"][4]["text"] = "my dentist Kofi Mensah moved to Thursday mornings"
    dev_row = json.loads(json.dumps(test_row).replace("d-test-001", "d-dev-001"))
    dev_row["sessions"][2]["turns"][2]["text"] = DEV_ONLY
    files = []
    for name, row in (("a52-episodes-dev.jsonl", dev_row), ("a52-episodes-test-1.jsonl", test_row)):
        files.append(tmp_path / name)
        files[-1].write_text(json.dumps(row) + "\n")
    return files


def test_the_whole_check_applies_the_rulings_and_writes_one_fix_list_per_file(tmp_path):
    report = S.check(two_files(tmp_path), gutenberg=gutenberg(tmp_path), count_tokens=lambda s: len(s.split()),
                     existing=EXISTING)
    dev, test = (S.relative(tmp_path / n) for n in ("a52-episodes-dev.jsonl", "a52-episodes-test-1.jsonl"))
    by = {(f["rule"], f["file"]): f for f in report["failures"]}
    assert report["verdict"] == "FAIL"
    assert sum(f["rule"] == "dev_test_shared" and f["file"] == dev for f in report["failures"]) == 2   # titles
    assert by[("dev_test_name", dev)]["data"] == {"rename": "Kofi Mensah"}
    assert by[("overlap_near", test)]["data"]["set"] == "A37 distractors"
    assert by[("overlap_near", dev)]["data"]["set"] == "A41"      # a dev near copy fails too (ruling 2)
    copies = [f for f in report["failures"] if f["rule"] == "overlap_exact"]
    assert copies and all(f["file"] == test and f["data"]["set"] == S.OTHER_SPLIT for f in copies)
    listed = [f["data"]["text"] for f in report["failures"] if f["rule"].startswith("overlap")]
    assert all(len(x.split()) > 3 for x in listed) and report["overlap"]["test"]["n_waived"] >= 5   # "brb", "Bye!"
    assert report["failures_by_rule"]["cell_counts"] == 2 * 8 and report["failures_by_rule"]["episode_ids"] == 2
    assert report["mutants"]["gold"]["caught"] and report["mutants"]["overlap"]["test"]["caught"]

    js, md, fixes = S.write(report, tmp_path / "out" / "setcheck")
    assert sorted(p.name for p in fixes) == ["a52-fixes-dev.md", "a52-fixes-test-1.md"]
    assert all("markdown" not in fl for fl in json.loads(js.read_text())["fix_lists"].values())
    assert md.read_text().startswith("# A52 set check: FAIL")
    test_list, dev_list = (tmp_path / "out" / n for n in ("a52-fixes-test-1.md", "a52-fixes-dev.md"))
    test_list, dev_list = test_list.read_text(), dev_list.read_text()
    assert json.dumps(TEST_ONLY) in test_list and "A37 distractors" in test_list and S.OTHER_SPLIT in test_list
    assert "How do I get candle wax off a tablecloth?" not in test_list      # the matched text is never shown
    assert "goldfish" not in test_list and "rename everywhere" not in test_list   # no dev text, no dev renames
    assert "candle" not in dev_list and S.OTHER_SPLIT not in dev_list         # no test text
    assert ("- rename everywhere in your file, surnames used alone included: Kofi Mensah (d-dev-001)." in dev_list)
    assert "- rename everywhere in your file: The Copper Kettle (d-dev-001); The Iron Gate (d-dev-001)." in dev_list
    assert json.dumps(DEV_ONLY) in dev_list and "A41" in dev_list


def test_a_fix_list_that_would_show_the_other_splits_text_is_refused(tmp_path, monkeypatch):
    assert S.foreign_text("- turn 3.2, \"what's a good name for a goldfish?\"", [], [DEV_ONLY]) == [DEV_ONLY]
    assert S.foreign_text("- turn 3.2, \"what's a good name for a goldfish?\"", [DEV_ONLY], [DEV_ONLY]) == []
    assert S.foreign_text("- ok bye", [], ["ok bye"]) == []          # three words or fewer carry nothing
    item = S.fix_item
    monkeypatch.setattr(S, "fix_item", lambda e: item(e) + " " + DEV_ONLY)
    with pytest.raises(SystemExit, match="would show"):
        S.check(two_files(tmp_path), gutenberg=gutenberg(tmp_path), count_tokens=lambda s: 1, existing=EXISTING)


def test_a_ruled_name_is_matched_case_sensitively_and_only_when_both_splits_hold_it(tmp_path):
    def loaded(dev_text, test_text):
        out = {}
        for rel, eid, text in (("configs/a52-episodes-dev.jsonl", "d-dev-001", dev_text),
                               ("configs/a52-episodes-test-1.jsonl", "d-test-001", test_text)):
            row = json.loads(json.dumps(episode()).replace("d-test-001", eid))
            row["sessions"][0]["turns"][4]["text"] = text
            out[rel] = [S.load_episode(row, rel, None)]
        return out

    for dev_text, test_text, flagged in (("Dr Hale moved my appointment", "Marcus Hale is my dentist", True),
                                         ("hale and hearty at ninety", "Marcus Hale is my dentist", False),
                                         ("Dr Hale moved my appointment", "my dentist moved", False)):
        F = S.Findings()
        S.check_dev_vs_test(loaded(dev_text, test_text), F)
        assert ("dev_test_name" in rules(F)) is flagged, (dev_text, test_text)
