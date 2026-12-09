"""a55_simple's later judging round (``--draw``, ``--pair NEW:OLD``, ``--mode paired``): P5's round on A55 dev after P4's.
A round's files are its own; only the probes where NEW's reply differs from OLD's are judged again, both replies; a
probe with the same text keeps OLD's first-round label for both. numpy only, on stub keys and labels."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import a55_simple as S  # noqa: E402
from test_a55_simple import _ROW  # noqa: E402  the two-session episode a55_simple's tests build on

R, N = S.E.REASONABLE, S.E.NOT


def test_a_rounds_files_are_its_own_and_the_first_rounds_names_stand():
    assert S.key_file(1, "test") == S.KEY_DIR / "a55-simple-judge1-key.json"           # the test split's first judging
    assert S.key_file(1, "dev") == S.KEY_DIR / "a55-simple-dev-judge1-key.json"        # P4's round, as it was written
    assert S.key_file(2, "dev", "p5") == S.KEY_DIR / "a55-simple-dev-p5-judge2-key.json"
    assert S.sheet_files(1, 3, "dev", "p5")[0].name == "dev-p5-judge1-sheet03.md"
    assert S.labels_file(1, 3, "dev", "p5").name == "dev-p5-j1-labels-sheet03.jsonl"
    assert S.pair_arms("P5:P4") == ("P5", "P4")
    for bad in ("P5", "P5:", ":P4", "P4:P4"):
        with pytest.raises(SystemExit):
            S.pair_arms(bad)


def test_only_a_reply_that_is_not_the_old_ones_word_for_word_is_judged_again():
    replies = [{"arm": "P5", "probe": "a", "shown": "Porto. "}, {"arm": "P4", "probe": "a", "shown": "Porto."},
               {"arm": "P5", "probe": "b", "shown": "Lisbon."}, {"arm": "P4", "probe": "b", "shown": "Porto."},
               {"arm": "P5", "probe": "c", "shown": "31 minutes."}]                   # c: P4 had no reply
    assert S.differing(replies, "P5", "P4") == {"b", "c"}


def _key(path: Path, items: dict, labels: dict, **extra) -> None:
    """A key with one valid sheet: ``items`` (id -> what it is), nine controls held each way, the labels written."""
    ids = dict(items)
    for i in range(S.CONTROL_MIN):
        ids[f"cr{i}"] = {"kind": "control", "label": R, "probe": "x"}
        ids[f"cn{i}"] = {"kind": "control", "label": N, "probe": "x"}
        labels = {**labels, f"cr{i}": R, f"cn{i}": N}
    lab = path.with_suffix(".labels.jsonl")
    lab.write_text("".join(json.dumps({"id": k, "label": v}) + "\n" for k, v in labels.items()))
    path.write_text(json.dumps({"judge": 1, "salt": "s", "sheets": {"1": {"ids": ids, "labels": str(lab)}}, **extra}))


def _run(path: Path, shown: dict) -> None:
    path.write_text(json.dumps({"episodes": {"e": {"status": "done", "probes": [{"probe": p, "shown": s}
                                                                              for p, s in shown.items()]}}}))


def test_the_later_round_is_read_with_the_first(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "KEY_DIR", tmp_path)
    monkeypatch.setattr(S, "split_infos", lambda args: {"p1": {"category": "SE"}, "p2": {"category": "PA"},
                                                        "p3": {"category": S.E.NT}})
    reply = lambda p, arms: {"kind": "reply", "probe": p, "arms": arms}  # noqa: E731
    # The first round: P4, R3 and C, every probe.
    _key(S.key_file(1, "dev"), {"a1": reply("p1", ["P4"]), "a2": reply("p2", ["P4"]), "a3": reply("p3", ["P4"]),
                                "r1": reply("p1", ["R3", "C"]), "r2": reply("p2", ["R3"]), "c2": reply("p2", ["C"]),
                                "r3": reply("p3", ["R3", "C"])},
         {"a1": R, "a2": N, "a3": R, "r1": R, "r2": R, "c2": N, "r3": R})
    # P5's round: only p1, where P5's reply differs, with P4's again (judged NOT this time).
    _key(S.key_file(1, "dev", "p5"), {"b1": reply("p1", ["P5"]), "b2": reply("p1", ["P4"])}, {"b1": R, "b2": N},
         pair="P5:P4")
    out = str(tmp_path / "dev")
    _run(Path(out + "-run-P4.json"), {"p1": "Bristol.", "p2": "I don't know.", "p3": "You never said."})
    _run(Path(out + "-run-P5.json"), {"p1": "Porto.", "p2": "I don't know.", "p3": "You never said."})
    judged = tmp_path / "paired.json"
    assert S.main(["--mode", "paired", "--split", "dev", "--draw", "p5", "--pair", "P5:P4", "--out", out,
                   "--judged", str(judged)]) == 0
    got = json.loads(judged.read_text())
    assert got["valid"] and got["differing"] == 1 and got["probes"] == 3
    # p1 from P5's round for both arms; p2 and p3 keep P4's first-round label for both.
    assert got["paired"]["P5_vs_P4"] == {"n": 2, "only_P5": 1, "only_P4": 0, "mcnemar_p": 1.0}
    assert got["discordant"] == {"only_P5": ["p1"], "only_P4": []}
    assert got["labels"] == {"P5": {"p1": True, "p2": False, "p3": True}, "P4": {"p1": False, "p2": False, "p3": True}}
    assert got["arms"]["P5"]["E1"]["value"] == 0.5 and got["arms"]["P4"]["E1"]["value"] == 0.0
    assert got["arms"]["P5"]["E2"]["value"] == 1.0 and got["first_round"]["R3"]["E1"]["value"] == 1.0
    assert got["first_round"]["C"]["E1"]["value"] == 0.5 and set(got["arms"]) == {"P5", "P4"}
    # The two rounds disagreed on P4's p1 reply, and the reading says so, by probe; OLD is paired with C in round one
    # only (its later label beside C's first would count one text twice).
    assert got["cross_round"]["n"] == 1 and got["cross_round"]["agree"] == 0 and got["cross_round"]["flips"] == ["p1"]
    assert set(got["paired_vs_C"]) == {"P5"}
    # An OLD that is R3 is read with the pairing's labels beside the pairing, and R3's own first round apart (the
    # audit of 2026-10-26: R3U's round once showed R3's first-round share beside a pairing of its later labels).
    _key(S.key_file(1, "dev", "r3x"), {"x1": reply("p1", ["R3X"]), "x2": reply("p1", ["R3"])}, {"x1": R, "x2": N},
         pair="R3X:R3")
    _run(Path(out + "-run-R3.json"), {"p1": "Leeds.", "p2": "Porto.", "p3": "You never said."})
    _run(Path(out + "-run-R3X.json"), {"p1": "Bristol.", "p2": "Porto.", "p3": "You never said."})
    monkeypatch.setattr(S, "JUDGE_ONLY", (*S.JUDGE_ONLY, "R3X"))
    assert S.main(["--mode", "paired", "--split", "dev", "--draw", "r3x", "--pair", "R3X:R3", "--out", out,
                   "--judged", str(judged)]) == 0
    got = json.loads(judged.read_text())
    assert got["arms"]["R3"]["E1"]["value"] == 0.5 and got["first_round"]["R3"]["E1"]["value"] == 1.0
    assert got["paired"]["R3X_vs_R3"]["only_R3X"] == 1
    # A round that judged another pair is refused, and --pair needs a round to name.
    with pytest.raises(SystemExit, match="judged"):
        S.main(["--mode", "paired", "--split", "dev", "--draw", "p5", "--pair", "P5:R3", "--out", out,
                "--judged", str(judged)])
    with pytest.raises(SystemExit, match="--draw"):
        S.main(["--mode", "sheets", "--split", "dev", "--pair", "P5:P4"])


def test_in_a_later_round_the_candidate_loses_a_disagreement_and_the_reference_wins_it(tmp_path, monkeypatch):
    """Rubric §7: where the later round's two judges part on a reply, NEW's (the candidate's) is NOT and OLD's (the
    reference's) REASONABLE. Under the strict merge on both, the sealed round gave P5 a win one judge had given R3."""
    monkeypatch.setattr(S, "KEY_DIR", tmp_path)
    monkeypatch.setattr(S, "split_infos", lambda args: {"p1": {"category": "SE"}, "p2": {"category": "PA"}})
    reply = lambda p, arms: {"kind": "reply", "probe": p, "arms": arms}  # noqa: E731
    _key(S.key_file(1, "dev"), {"a1": reply("p1", ["P4"]), "a2": reply("p2", ["P4"])}, {"a1": R, "a2": R})
    # Judge 1 says P5 right and P4 wrong on p1; judge 2 says the reverse.
    _key(S.key_file(1, "dev", "p5"), {"b1": reply("p1", ["P5"]), "b2": reply("p1", ["P4"])}, {"b1": R, "b2": N},
         pair="P5:P4")
    _key(S.key_file(2, "dev", "p5"), {"d1": reply("p1", ["P5"]), "d2": reply("p1", ["P4"])}, {"d1": N, "d2": R},
         pair="P5:P4")
    out = str(tmp_path / "dev")
    _run(Path(out + "-run-P4.json"), {"p1": "Bristol.", "p2": "Porto."})
    _run(Path(out + "-run-P5.json"), {"p1": "Leeds.", "p2": "Porto."})
    judged = tmp_path / "paired.json"
    assert S.main(["--mode", "paired", "--split", "dev", "--draw", "p5", "--pair", "P5:P4", "--out", out,
                   "--judged", str(judged)]) == 0
    got = json.loads(judged.read_text())
    assert got["paired"]["P5_vs_P4"] == {"n": 2, "only_P5": 0, "only_P4": 1, "mcnemar_p": 1.0}
    assert got["discordant"] == {"only_P5": [], "only_P4": ["p1"]}
    assert got["rounds"]["p5"]["kappa_n"] == 2 and not got["valid"]          # the judges' split is seen, one pair an item
    assert got["arms"]["P5"]["E2"] == {"value": None, "lo": None, "hi": None, "n": 0}
    assert S.exact_interval(9, 10) == (0.555, 0.9975) and S.exact_interval(0, 10)[0] == 0.0


def test_an_empty_reply_counts_as_not_in_the_pairing(tmp_path, monkeypatch):
    """Rubric §3's EMPTY is a NOT. An empty reply never reaches a sheet, and dropping it from the count would favour an
    arm that sometimes says nothing."""
    monkeypatch.setattr(S, "KEY_DIR", tmp_path)
    monkeypatch.setattr(S, "split_infos", lambda args: {"p1": {"category": "SE"}, "p2": {"category": "PA"}})
    reply = lambda p, arms: {"kind": "reply", "probe": p, "arms": arms}  # noqa: E731
    _key(S.key_file(1, "dev"), {"a1": reply("p1", ["P4"]), "a2": reply("p2", ["P4"])}, {"a1": R, "a2": N})
    # The later round has both differing probes' non-empty replies: P4's on p1 and p2, P5's on p2 only.
    _key(S.key_file(1, "dev", "p5"), {"b1": reply("p2", ["P5"]), "b2": reply("p2", ["P4"]), "b3": reply("p1", ["P4"])},
         {"b1": R, "b2": N, "b3": R}, pair="P5:P4")
    out = str(tmp_path / "dev")
    _run(Path(out + "-run-P4.json"), {"p1": "Bristol.", "p2": "Porto."})
    _run(Path(out + "-run-P5.json"), {"p1": "  ", "p2": "Leeds."})               # P5 says nothing on p1
    judged = tmp_path / "paired.json"
    assert S.main(["--mode", "paired", "--split", "dev", "--draw", "p5", "--pair", "P5:P4", "--out", out,
                   "--judged", str(judged)]) == 0
    got = json.loads(judged.read_text())
    assert got["labels"]["P5"] == {"p1": False, "p2": True} and got["arms"]["P5"]["E1"]["n"] == 2
    assert got["paired"]["P5_vs_P4"] == {"n": 2, "only_P5": 1, "only_P4": 1, "mcnemar_p": 1.0}


def test_judge_2_is_drawn_as_a55_drew_it():
    """A55 §4: both replies of every probe the contested arms were labelled apart on, every short-gold reply judge 1 and
    the automatic rule disagree on, and a stratified tenth of the rest; a reference's disagreement with a candidate
    draws nothing."""
    info = lambda: {"category": "SE", "answers": ["Porto"], "variants": [], "stale": [], "confusable": [],  # noqa: E731
                    "text": "where?"}
    infos = {f"p{i}": info() for i in range(30)}
    pool, labels = [], {}

    def add(probe, arm, reply, label):
        oid = f"{probe}-{arm}"
        pool.append({"kind": "reply", "probe": probe, "arms": [arm], "judge1": oid, "reply": reply})
        labels[oid] = label

    add("p0", "P5", "Porto.", R)                     # p0: the pairing's arms labelled apart, so both are drawn
    add("p0", "R3", "Lisbon.", N)
    add("p1", "P5", "Porto.", N)                     # p1: judge 1 against the automatic rule, one reply drawn
    add("p1", "R3", "Faro.", N)
    add("p2", "P5", "Porto.", R)                     # p2: a reference apart from a candidate draws nothing
    add("p2", "Co", "Lisbon.", N)
    for i in range(3, 30):                           # the rest: one in ten is sampled
        add(f"p{i}", "P5", "Porto.", R)
    items, drawn = S.judge2_draw(pool, labels, infos, ("P5", "R3"), "seed")
    assert drawn["disputed"] == ["p0"] and drawn["why"]["disputed"] == 2 and drawn["why"]["short_gold"] == 1
    got = {(it["probe"], it["arms"][0]) for it in items}
    assert {("p0", "P5"), ("p0", "R3"), ("p1", "P5")} <= got and ("p1", "R3") not in got
    assert drawn["sample_of"] == 30 and drawn["why"]["sample"] == 3            # ceil(0.1 x 30)
    assert all("judge1" not in it for it in items)


def test_the_rotation_mutant_is_a_candidates_answers_on_the_rounds_own_split(tmp_path, monkeypatch):
    """Rubric §7: the rotated answers are a candidate's, never a reference's (Co was listed first in A63's round and
    gave 29 of its 30), and they land on the round's own probes, never on the controls' A55 test probes."""
    from types import SimpleNamespace

    seen = {}
    monkeypatch.setattr(S, "split_infos", lambda args: {"c-test-001-p1": {"category": "SE"},
                                                        "c-a63-001-p1": {"category": "SE"}})
    monkeypatch.setattr(S, "load_episodes", lambda split, open_sealed=False, only=None: ([{"id": "e"}], {}))
    monkeypatch.setattr(S.E, "read_controls", lambda path, test_probes: [])
    monkeypatch.setattr(S.E, "items_of", lambda replies: [])
    monkeypatch.setattr(S.E, "rotation_items", lambda runs, infos, seed: seen.update(runs=runs, infos=infos) or [])
    out = str(tmp_path / "a63")
    _run(Path(out + "-run-Co.json"), {"c-a63-001-p1": "the ceiling's answer"})
    _run(Path(out + "-run-R3.json"), {"c-a63-001-p1": "the candidate's answer"})
    S.judge_items(SimpleNamespace(split="a63", arms="Co,R3", out=out, open_sealed=False, limit=0, pair=""))
    shown = [p["shown"] for e in seen["runs"][S.E.C]["episodes"].values() for p in e["probes"]]
    assert shown == ["the candidate's answer"] and set(seen["infos"]) == {"c-a63-001-p1"}


def test_the_floor_and_the_ceiling_are_read_as_references_and_co_runs_here_only_on_the_sealed_set(tmp_path,
                                                                                                    monkeypatch):
    monkeypatch.setattr(S, "KEY_DIR", tmp_path)
    monkeypatch.setattr(S, "split_infos", lambda args: {"p1": {"category": "SE"}})
    reply = lambda p, arms: {"kind": "reply", "probe": p, "arms": arms}  # noqa: E731
    # Judge 1 says every reply is right, judge 2 that every one is wrong.
    _key(S.key_file(1, "sealed", "fco"), {"a": reply("p1", ["Co"]), "b": reply("p1", ["F5"]), "c": reply("p1", ["P5"])},
         {"a": R, "b": R, "c": R})
    _key(S.key_file(2, "sealed", "fco"), {"d": reply("p1", ["Co"]), "e": reply("p1", ["F5"]), "f": reply("p1", ["P5"])},
         {"d": N, "e": N, "f": N})
    judged = tmp_path / "fco.json"
    assert S.main(["--mode", "score", "--split", "sealed", "--open-sealed", "--draw", "fco", "--arms", "Co,F5,P5",
                   "--judged", str(judged)]) == 0
    arms = json.loads(judged.read_text())["arms"]
    assert arms["Co"]["E1"]["value"] == arms["F5"]["E1"]["value"] == 1.0           # references win the split
    assert arms["P5"]["E1"]["value"] == 0.0                                       # a candidate loses it
    with pytest.raises(SystemExit, match="--arms"):                               # A55 ran Co on dev and test
        S.main(["--mode", "run", "--split", "dev", "--arms", "Co"])
    ep = S.E.episode_of(json.loads(json.dumps(_ROW)), "test.jsonl")
    p2 = S.E.episode_probes(ep)[1]
    assert S.build(S.CO, ep, p2, {}, None) == (S.E.co_prompt(ep, p2), {})
