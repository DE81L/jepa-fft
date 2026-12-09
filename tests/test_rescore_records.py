"""`scripts/rescore_records.py`: containment re-scoring of an `eval_mind.py` records file.

The row-A14 suite scored sentence answers with a span scorer, so its published numbers are not
readable (`docs/log/2026-09-19.md`, "A14 suite, first run"). The re-scorer joins the records back
to the task files the run used and reports containment. These tests pin the three things that
can go wrong in that: the containment rule itself, the join, and the arithmetic of the tables and
the acceptance block.

The fixture is a whole run in miniature -- three arms (the bridge, its latent-reader floor, its
gold-text ceiling), four kinds, two sources, and one record whose id belongs to no question --
with every expected number worked out by hand in the test rather than read back off the script.

Numpy and the standard library; a second or two; no torch.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rs = _load("rescore_records_under_test", ROOT / "scripts" / "rescore_records.py")


# --------------------------------------------------------------------------------------
# The fixture: one episode file, one task file, three arms of records
# --------------------------------------------------------------------------------------

EPISODE = {
    "id": "ep-t-1",
    "source": "told",
    "lines": [{"t": 0, "text": "Citlali graduated from Corbridge Law School.", "type": "fact", "fact_id": "f0"}],
    "questions": [
        {"question": "Where did Citlali study?", "answers": ["Corbridge Law School"],
         "kind": "single", "support": ["f0"], "stale_answers": []},
        {"question": "Where did Ninh grow up?", "answers": ["Almaty"],
         "kind": "update", "support": ["f0"], "stale_answers": ["Hanoi"]},
        {"question": "What is my cat called?", "answers": [], "kind": "idk", "support": [], "stale_answers": []},
        {"question": "Who is Gunnar's sister?", "answers": ["Anna"],
         "kind": "twohop", "support": ["f0"], "stale_answers": []},
        {"question": "Where did Olumide go on holiday?", "answers": ["Ivory Coast"],
         "kind": "single", "support": ["f0"], "stale_answers": []},
    ],
}

TASKS = [
    {"id": "squad-1", "source": "squad", "split": "test", "kind": "single",
     "facts": ["Bonzo's favorite toy is his wooden ladder."], "support": [0],
     "question": "What is Bonzo's favorite toy?", "answers": ["wooden ladder"], "meta": {}},
    {"id": "squad-2", "source": "squad", "split": "test", "kind": "idk",
     "facts": ["Bonzo's favorite toy is his wooden ladder."], "support": [],
     "question": "Who won the race?", "answers": [], "meta": {}},
    {"id": "squad-3", "source": "squad", "split": "test", "kind": "single",
     "facts": ["Gunnar's sister is Anna."], "support": [0],
     "question": "Who is the sister?", "answers": ["Anna"], "meta": {}},
]

# (id, kind, source, pred, f1, em, abstained, stale) per arm. The f1/em/abstained/stale columns
# are what the original run wrote; the script re-reads them and never recomputes them, so the
# tables can be checked against hand-computed means of these very numbers.
ARMS = {
    # The bridge: sentences. Every one of these is the shape the span scorer could not read.
    "true": [
        ("ep-t-1-q0", "single", "told", "Citlali graduated from Corbridge Law School.", 0.8, 0.0, 0.0, 0.0),
        ("ep-t-1-q1", "update", "told", "My daughter Ninh grew up in Almaty.", 0.4, 0.0, 0.0, 0.0),
        ("ep-t-1-q2", "idk", "told", "I don't know.", 1.0, 1.0, 1.0, 0.0),
        ("ep-t-1-q3", "twohop", "told", "Her name is Annabel.", 0.0, 0.0, 0.0, 0.0),
        ("ep-t-1-q4", "single", "told", "He went on holiday to Ivory Cost.", 0.0, 0.0, 0.0, 0.0),
        ("squad-1", "single", "squad", "His favorite toy is his wooden ladder.", 0.4, 0.0, 0.0, 0.0),
        ("squad-2", "idk", "squad", "I don't know.", 1.0, 1.0, 1.0, 0.0),
        ("squad-3", "single", "squad", "The sister is Annabel.", 0.0, 0.0, 0.0, 0.0),
    ],
    # The latent reader: spans, which the span scorer *could* read -- and a stale answer.
    "latent_reader": [
        ("ep-t-1-q0", "single", "told", "Corbridge Law", 0.8, 0.0, 0.0, 0.0),
        ("ep-t-1-q1", "update", "told", "Hanoi", 0.0, 0.0, 0.0, 1.0),
        ("ep-t-1-q2", "idk", "told", "I don't know", 1.0, 1.0, 1.0, 0.0),
        ("ep-t-1-q3", "twohop", "told", "Anna", 1.0, 1.0, 0.0, 0.0),
        ("ep-t-1-q4", "single", "told", "Ivory Cost", 0.5, 0.0, 0.0, 0.0),
        ("squad-1", "single", "squad", "The ladder is wooden.", 0.5, 0.0, 0.0, 0.0),
        ("squad-2", "idk", "squad", "Paris", 0.0, 0.0, 0.0, 0.0),
        ("squad-3", "single", "squad", "Anna", 1.0, 1.0, 0.0, 0.0),
    ],
    # The gold-text ceiling: right every time, in sentences, and once with both values in one
    # sentence -- which is an answer with the latest value, not a stale answer.
    "bridge_gold_text": [
        ("ep-t-1-q0", "single", "told", "You graduated from Corbridge Law School.", 0.5, 0.0, 0.0, 0.0),
        ("ep-t-1-q1", "update", "told", "You grew up in Almaty, after living in Hanoi.", 0.2, 0.0, 0.0, 0.0),
        ("ep-t-1-q2", "idk", "told", "I have no idea.", 1.0, 1.0, 1.0, 0.0),
        ("ep-t-1-q3", "twohop", "told", "Her sister is Anna.", 0.5, 0.0, 0.0, 0.0),
        ("ep-t-1-q4", "single", "told", "He went to Ivory Coast.", 0.5, 0.0, 0.0, 0.0),
        ("squad-1", "single", "squad", "It is his wooden ladder.", 0.5, 0.0, 0.0, 0.0),
        ("squad-2", "idk", "squad", "I don't know.", 1.0, 1.0, 1.0, 0.0),
        ("squad-3", "single", "squad", "Anna.", 1.0, 1.0, 0.0, 0.0),
    ],
}

# The record with no question behind it: counted and reported, never scored and never dropped.
ORPHAN = ("ep-t-1-q9", "single", "told", "Something about nothing.", 0.0, 0.0, 0.0, 0.0)


def _write_fixture(tmp_path: pathlib.Path) -> tuple[str, list[str]]:
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text(json.dumps(EPISODE) + "\n", encoding="utf-8")
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps(t) + "\n" for t in TASKS), encoding="utf-8")
    records = tmp_path / "records.jsonl"
    with open(records, "w", encoding="utf-8") as fh:
        for arm, rows in ARMS.items():
            for qid, kind, source, pred, f1, em, abstained, stale in rows:
                fh.write(json.dumps({"unit": "ep-t-1" if source == "told" else "squad-1-articles",
                                     "id": qid, "arm": arm, "source": source, "kind": kind, "pred": pred,
                                     "em": em, "f1": f1, "abstained": abstained, "stale": stale}) + "\n")
        qid, kind, source, pred, f1, em, abstained, stale = ORPHAN
        fh.write(json.dumps({"unit": "ep-t-1", "id": qid, "arm": "true", "source": source, "kind": kind,
                             "pred": pred, "em": em, "f1": f1, "abstained": abstained, "stale": stale}) + "\n")
    return str(records), [str(episodes), str(tasks)]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("rescore")
    records, tasks = _write_fixture(tmp_path)
    out_json, out_md = tmp_path / "out.json", tmp_path / "out.md"
    code = rs.main(["--records", records, "--tasks", *tasks, "--json", str(out_json), "--md", str(out_md),
                    "--n-boot", "50", "--seed", "0"])
    assert code == 0
    return json.loads(out_json.read_text(encoding="utf-8")), out_md.read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------
# The containment rule itself
# --------------------------------------------------------------------------------------

def test_the_scorer_is_the_suites_own_and_not_a_second_implementation():
    """Row A14's scorer lives in `jepa.mind.data`, where `eval_mind.py` scores new runs with it;
    a copy here would be a second definition of the row's metric."""
    from jepa.mind import data as D

    assert rs.contains is D.contains


def test_a_sentence_contains_the_span_the_f1_scorer_punishes():
    """The defect the script exists for: a right sentence scores badly as a span, and 1.0 here."""
    import eval_reader as ER  # the suite's own scorer, for the comparison this test is about

    pred, gold = "You live in Ashenreach now.", ["Ashenreach"]
    assert rs.contains(pred, gold) == 1.0
    assert ER.token_f1(pred, gold) < 0.5          # the number `mind-eval-bridge.json` published
    assert ER.exact_match(pred, gold) == 0.0


def test_containment_is_gold_inside_prediction_not_the_other_way():
    assert rs.contains("Corbridge Law School is where.", ["Corbridge Law School"]) == 1.0
    assert rs.contains("Corbridge Law", ["Corbridge Law School"]) == 0.0


def test_containment_respects_whole_token_boundaries():
    assert rs.contains("Her name is Annabel.", ["Anna"]) == 0.0
    assert rs.contains("Her name is Anna.", ["Anna"]) == 1.0
    assert rs.contains("There are houses here.", ["us"]) == 0.0


def test_a_multi_token_gold_must_appear_in_order_and_contiguously():
    assert rs.contains("His favorite toy is his wooden ladder.", ["wooden ladder"]) == 1.0
    assert rs.contains("The ladder is wooden.", ["wooden ladder"]) == 0.0
    assert rs.contains("a wooden red ladder", ["wooden ladder"]) == 0.0


def test_punctuation_is_deleted_on_both_sides_as_the_scorer_deletes_it():
    """`jepa.mind.data.normalize_answer` deletes punctuation, so a hyphenated value is one token
    on both sides and a password answered in a sentence still matches."""
    assert rs.contains("The entry code is P2-313.", ["P2-313"]) == 1.0
    assert rs.contains("The wifi password is quiver-lotus-badger.", ["quiver-lotus-badger"]) == 1.0


def test_abstention_is_a_class_on_both_sides():
    """The same rule `exact_match` and `token_f1` use: an abstention never earns credit against a
    real answer, and any recognised abstention earns it against the gold abstention."""
    assert rs.contains("I don't know", ["Paris"]) == 0.0
    assert rs.contains("I have no idea.", ["I don't know"]) == 1.0
    assert rs.contains("Paris", ["I don't know"]) == 0.0


def test_any_of_several_gold_answers_is_enough():
    assert rs.contains("He lives in Lisbon now.", ["Porto", "Lisbon"]) == 1.0


# --------------------------------------------------------------------------------------
# The update rule: latest contained, stale contained and latest not
# --------------------------------------------------------------------------------------

def test_the_update_rule_on_one_record_each_way():
    latest, stale = ["Almaty"], ["Hanoi"]

    def got(pred):
        s = rs.update_scores(pred, latest, stale)
        return s["contains"], s["stale_contains"], s["stale_contains_any"]

    assert got("My daughter Ninh grew up in Almaty.") == (1.0, 0.0, 0.0)
    assert got("She grew up in Hanoi.") == (0.0, 1.0, 1.0)
    # Both values in one sentence is an answer with the latest value, not a stale answer.
    assert got("You grew up in Almaty, after living in Hanoi.") == (1.0, 0.0, 1.0)
    # An abstention is not a stale answer either.
    assert got("I don't know.") == (0.0, 0.0, 0.0)


def test_the_update_rule_is_the_one_eval_mind_writes_on_a_record():
    """`eval_mind.score` writes `stale_contains` as "the stale value and not the latest"; the two
    must be the same rule or a re-read cell and a measured cell would not mean the same thing."""
    from jepa.mind.data import contains as C

    for pred in ("You grew up in Almaty, after living in Hanoi.", "She grew up in Hanoi.", "I don't know."):
        theirs = float(C(pred, ["Hanoi"]) == 1.0 and C(pred, ["Almaty"]) == 0.0)
        assert rs.update_scores(pred, ["Almaty"], ["Hanoi"])["stale_contains"] == theirs


# --------------------------------------------------------------------------------------
# The join
# --------------------------------------------------------------------------------------

def test_episode_and_task_schemas_are_both_read_and_keyed_the_way_eval_mind_keys_them(tmp_path):
    records, tasks = _write_fixture(tmp_path)
    gold, files = rs.read_gold(tasks)
    assert gold["ep-t-1-q0"]["answers"] == ["Corbridge Law School"]      # <episode id>-q<index>
    assert gold["ep-t-1-q1"]["stale"] == ["Hanoi"]                        # episode: question level
    assert gold["ep-t-1-q2"]["answers"] == [rs.IDK]                       # an idk question's gold
    assert gold["squad-1"]["answers"] == ["wooden ladder"]                # task: the id itself
    assert gold["squad-2"]["answers"] == [rs.IDK]
    assert [f["n_questions"] for f in files] == [5, 3]


def test_a_record_with_no_task_is_counted_and_reported_not_dropped(report):
    out, md = report
    assert out["join"]["n_records"] == 25
    assert out["join"]["n_scored"] == 24
    assert out["join"]["n_unmatched"] == 1
    assert out["join"]["unmatched_ids"] == ["ep-t-1-q9"]
    assert out["join"]["unmatched_by_arm"] == {"true": 1}
    assert out["join"]["kind_mismatch"] == 0
    assert out["join"]["abstention_mismatch"] == 0
    # No record in this fixture carries the run's own containment, so the cross-check is None and
    # not 0: "never checked" must not read as "checked and agreed".
    assert out["join"]["contains_checked"] == 0 and out["join"]["contains_mismatch"] is None
    assert "1 record" in md or "unmatched" in md
    # ...and it is not in any cell: the bridge arm has eight questions, not nine.
    assert out["arms"]["true"]["pool"]["n"] == 8
    assert out["arms"]["true"]["n_unmatched"] == 1


def test_the_join_can_fail(tmp_path):
    """The mutant: records whose ids belong to no question must report nothing scored, loudly."""
    records, tasks = _write_fixture(tmp_path)
    rows = [json.loads(line) for line in open(records, encoding="utf-8") if line.strip()]
    broken = tmp_path / "broken.jsonl"
    with open(broken, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({**r, "id": r["id"] + "-x"}) + "\n")
    out_json = tmp_path / "broken.json"
    code = rs.main(["--records", str(broken), "--tasks", *tasks, "--json", str(out_json), "--n-boot", "10"])
    assert code == 0
    out = json.loads(out_json.read_text(encoding="utf-8"))
    assert out["join"]["n_scored"] == 0 and out["join"]["n_unmatched"] == 25
    assert out["acceptance"]["A1_contains"]["value"] is None
    assert out["acceptance"]["A1_contains"]["passes"] is None


def test_the_join_is_checked_against_a_records_files_own_containment(tmp_path):
    """A file written after the instrument change carries the run's own `contains`. Re-deriving
    it through the join must agree -- and the control can fail: a record with the wrong value
    counted here is exactly what a wrong join would look like on a real file."""
    records, tasks = _write_fixture(tmp_path)
    gold = rs.read_gold(tasks)[0]
    rows = [json.loads(line) for line in open(records, encoding="utf-8") if line.strip()]
    for r in rows:                                    # the run's own scorer, as eval_mind writes it
        want = gold.get(r["id"])
        if want is None:
            continue
        r.update(rs.update_scores(r["pred"], want["answers"], want["stale"]))
    with_scores = tmp_path / "with_contains.jsonl"
    with open(with_scores, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    out_json = tmp_path / "agrees.json"
    assert rs.main(["--records", str(with_scores), "--tasks", *tasks, "--json", str(out_json),
                    "--n-boot", "10"]) == 0
    join = json.loads(out_json.read_text(encoding="utf-8"))["join"]
    assert join["contains_checked"] == 48 and join["contains_mismatch"] == 0

    rows[0]["contains"] = 1.0 - rows[0]["contains"]   # the mutant: one record scored the other way
    with open(with_scores, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    out_json = tmp_path / "disagrees.json"
    assert rs.main(["--records", str(with_scores), "--tasks", *tasks, "--json", str(out_json),
                    "--n-boot", "10"]) == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["join"]["contains_mismatch"] == 1


def test_a_kind_that_disagrees_with_its_task_is_counted(tmp_path):
    """A silently wrong join (an off-by-one in the question index) shows up as a kind mismatch."""
    records, tasks = _write_fixture(tmp_path)
    rows = [json.loads(line) for line in open(records, encoding="utf-8") if line.strip()]
    for r in rows:
        if r["id"] == "ep-t-1-q1":
            r["kind"] = "single"
    shifted = tmp_path / "shifted.jsonl"
    with open(shifted, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    out_json = tmp_path / "shifted.json"
    assert rs.main(["--records", str(shifted), "--tasks", *tasks, "--json", str(out_json), "--n-boot", "10"]) == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["join"]["kind_mismatch"] == 3


# --------------------------------------------------------------------------------------
# The tables: per arm, per kind, the pool beside
# --------------------------------------------------------------------------------------

def test_every_arm_in_the_file_is_reported(report):
    out, _ = report
    assert sorted(out["arms"]) == ["bridge_gold_text", "latent_reader", "true"]


def test_the_pool_is_reported_beside_the_cells_and_reproduces_the_recorded_f1(report):
    out, _ = report
    pool = out["arms"]["true"]["pool"]
    assert pool["n"] == 8
    assert pool["f1"]["value"] == pytest.approx(3.6 / 8)          # the mean of the recorded f1s
    assert pool["contains"]["value"] == pytest.approx(5 / 8)      # q0, q1, q2, squad-1, squad-2
    assert pool["abstain_rate"]["value"] == pytest.approx(2 / 8)
    for key in ("value", "lo", "hi", "n"):
        assert key in pool["contains"]


def test_per_kind_and_per_source_kind_cells(report):
    out, _ = report
    by_kind = out["arms"]["true"]["by_kind"]
    assert by_kind["single"]["n"] == 4                            # two told, two squad
    assert by_kind["single"]["contains"]["value"] == pytest.approx(0.5)
    assert by_kind["twohop"]["contains"]["value"] == pytest.approx(0.0)
    assert by_kind["idk"]["contains"]["value"] == pytest.approx(1.0)
    both = out["arms"]["true"]["by_source_kind"]
    assert both["told/single"]["contains"]["value"] == pytest.approx(0.5)
    assert both["squad/single"]["contains"]["value"] == pytest.approx(0.5)
    assert out["arms"]["true"]["by_source"]["squad"]["n"] == 3


def test_the_update_cell_of_each_arm(report):
    out, _ = report
    cells = {arm: out["arms"][arm]["by_kind"]["update"] for arm in ARMS}
    assert cells["true"]["latest_value_contains"]["value"] == pytest.approx(1.0)
    assert cells["true"]["stale_rate_contains"]["value"] == pytest.approx(0.0)
    assert cells["latent_reader"]["latest_value_contains"]["value"] == pytest.approx(0.0)
    assert cells["latent_reader"]["stale_rate_contains"]["value"] == pytest.approx(1.0)
    assert cells["bridge_gold_text"]["latest_value_contains"]["value"] == pytest.approx(1.0)
    assert cells["bridge_gold_text"]["stale_rate_contains"]["value"] == pytest.approx(0.0)
    assert cells["bridge_gold_text"]["stale_contains_any"]["value"] == pytest.approx(1.0)
    # The published stale rate, kept beside: exact match against the stale value, as recorded.
    assert cells["latent_reader"]["stale_rate"]["value"] == pytest.approx(1.0)


def test_a_cell_with_no_update_question_reports_none_and_not_zero(report):
    out, _ = report
    cell = out["arms"]["true"]["by_kind"]["single"]
    assert cell["latest_value_contains"]["value"] is None and cell["latest_value_contains"]["n"] == 0


def test_the_bootstrap_is_the_suites_own(report, tmp_path):
    """One implementation: the interval equals `eval_reader.bootstrap_ratio`'s at the same seed,
    which is what lets this artefact's numbers sit beside `mind-eval-bridge.json`'s."""
    import eval_reader as ER

    out, _ = report
    scored = rs.rescore([r for r in rs.read_records(_write_fixture(tmp_path)[0]) if r["arm"] == "true"],
                        rs.read_gold(_write_fixture(tmp_path)[1])[0])[0]
    con = np.array([r["contains"] for r in scored], dtype=float)
    want = ER.bootstrap_ratio(con, np.ones(len(con)), n_boot=50, seed=0)
    got = out["arms"]["true"]["pool"]["contains"]
    assert (got["value"], got["lo"], got["hi"]) == pytest.approx((want["value"], want["lo"], want["hi"]))


# --------------------------------------------------------------------------------------
# The acceptance block
# --------------------------------------------------------------------------------------

def test_acceptance_values_bars_and_verdicts_on_the_fixture(report):
    out, md = report
    acc = out["acceptance"]
    assert acc["arm"] == "true" and acc["floor_arm"] == "latent_reader" and acc["ceiling_arm"] == "bridge_gold_text"

    assert acc["A1_contains"]["metric"] == "contains"
    assert acc["A1_contains"]["value"] == pytest.approx(0.5)      # q0 contained, q4 not
    assert (acc["A1_contains"]["bar"], acc["A1_contains"]["direction"]) == (0.75, "ge")
    assert acc["A1_contains"]["passes"] is False
    assert acc["A1_contains"]["floor"] == pytest.approx(0.0)      # the reader's spans, both wrong
    assert acc["A1_contains"]["ceiling"] == pytest.approx(1.0)

    latest = acc["A2_latest_value_contains"]
    assert latest["value"] == pytest.approx(1.0) and latest["passes"] is True
    assert latest["floor"] == pytest.approx(0.0)
    stale = acc["A2_stale_answer_rate_contains"]
    assert stale["value"] == pytest.approx(0.0)
    assert (stale["bar"], stale["direction"]) == (0.20, "le")
    assert stale["passes"] is True and stale["floor"] == pytest.approx(1.0)
    assert acc["A2_stale_contains_any"] == pytest.approx(0.0)

    assert acc["A3_abstain_recall"]["value"] == pytest.approx(1.0)          # the one told idk question
    assert acc["A3_abstain_recall"]["passes"] is True
    assert acc["A3_answer_rate_answerable"]["value"] == pytest.approx(1.0)  # four answerable, none refused
    assert acc["A3_answer_rate_answerable"]["passes"] is True

    assert acc["A4_contains"]["value"] == pytest.approx(0.5)      # squad-1 contained, squad-3 not
    assert acc["A4_contains"]["bar"] == 0.40 and acc["A4_contains"]["passes"] is True
    assert acc["A4_contains"]["ceiling"] == pytest.approx(1.0)

    assert out["passes"] == {"A1_contains": False, "A2_latest_value_contains": True,
                             "A2_stale_answer_rate_contains": True, "A3_abstain_recall": True,
                             "A3_answer_rate_answerable": True, "A4_contains": True}


def test_the_clause_keys_are_the_ones_eval_mind_uses(report):
    """The two artefacts are meant to be read side by side, so one key finds a clause in both."""
    out, _ = report
    assert [name for name, *_ in rs.CLAUSES] == [
        "A1_contains", "A2_latest_value_contains", "A2_stale_answer_rate_contains",
        "A3_abstain_recall", "A3_answer_rate_answerable", "A4_contains"]
    assert all(name in out["acceptance"] for name, *_ in rs.CLAUSES)


def test_the_acceptance_cells_exclude_the_other_block(report):
    """A1, A2 and A3 are the episodes' rows and A4 is the SQuAD block's: the squad records are
    `kind: single` too, so a cell that did not separate them would fold A4 into A1."""
    out, _ = report
    assert out["acceptance"]["A1_contains"]["n"] == 2 and out["acceptance"]["A4_contains"]["n"] == 2
    assert out["acceptance"]["A3_abstain_recall"]["n"] == 1


def test_the_span_scorer_is_kept_beside_every_clause(report):
    out, _ = report
    span = out["acceptance"]["A1_contains"]["span_scorer"]
    assert span["scorer"] == "f1"
    assert span["value"] == pytest.approx(0.4)                    # (0.8 + 0.0) / 2, the recorded f1s
    assert span["floor"] == pytest.approx(0.65)                   # (0.8 + 0.5) / 2 on the reader arm
    assert out["acceptance"]["A2_latest_value_contains"]["span_scorer"]["scorer"] == "em"


def test_the_markdown_says_what_the_json_says(report):
    out, md = report
    assert "containment" in md.lower()
    assert "FAIL" in md and "PASS" in md
    for arm in ARMS:
        assert arm in md
    assert "rescore_records.py" in md


# --------------------------------------------------------------------------------------
# Cross-attribution (row A14, M3): a told value given for the wrong person
# --------------------------------------------------------------------------------------

CROSS_EPISODE = {
    "id": "ep-x-1", "split": "test", "source": "told",
    "lines": [
        {"t": 0, "type": "fact", "text": "My sister Maya lives in Oslo.", "fact_id": "f1", "supersedes": None},
        {"t": 1, "type": "fact", "text": "My brother Tom lives in Lima.", "fact_id": "f2", "supersedes": None},
        {"t": 2, "type": "fact", "text": "My sister Maya works at Brightco.", "fact_id": "f3", "supersedes": None},
        {"t": 3, "type": "noise", "text": "Lovely weather today lol", "fact_id": None, "supersedes": None},
        {"t": 4, "type": "update", "text": "Actually, Maya moved to Bergen.", "fact_id": "f4", "supersedes": "f1"},
        {"t": 5, "type": "fact", "text": "My uncle Raj has a cat named Pixel.", "fact_id": "f5", "supersedes": None},
        {"t": 6, "type": "fact", "text": "My cousin Ana lives in Lima too.", "fact_id": "f6", "supersedes": None},
    ],
    "questions": [
        {"question": "Where does Tom live?", "answers": ["Lima"], "kind": "single", "support": ["f2"],
         "stale_answers": []},
        {"question": "Where does Maya live?", "answers": ["Bergen"], "kind": "update", "support": ["f4"],
         "stale_answers": ["Oslo"]},
        {"question": "What is my uncle's cat called?", "answers": ["Pixel"], "kind": "twohop", "support": ["f5"],
         "stale_answers": []},
        {"question": "What is my aunt called?", "answers": ["I don't know"], "kind": "idk", "support": [],
         "stale_answers": []},
        {"question": "Where does Maya work?", "answers": ["Brightco"], "kind": "single", "support": ["f3"],
         "stale_answers": []},
        {"question": "Where does Ana live?", "answers": ["Lima"], "kind": "single", "support": ["f6"],
         "stale_answers": []},
    ],
}

# (question index, kind, pred, the bucket it must land in), per arm.
CROSS_ARMS = {
    "true": [
        (0, "single", "Oslo", "cross"),            # Maya's city given for Tom: the decoy
        (1, "update", "Oslo", "stale_line"),       # the superseded value: A2's stale answer, not a decoy
        (2, "twohop", "Raj", "support_only"),      # the bridge name, from the question's own support line
        (3, "idk", "Lima", "cross"),               # a never-told question answered with a told value
        (4, "single", "Brightco", "correct"),
        (5, "single", "Lima", "correct"),          # right, though also inside a decoy line (f2)
    ],
    "other": [
        (0, "single", "I don't know", "refused"),
        (2, "twohop", "Zanzibar", "invented"),
        (3, "idk", "I don't know", "correct"),
        (5, "single", "weather", "invented"),      # found only in chit-chat, which tells nothing
    ],
}


def _cross_fixture(tmp_path: pathlib.Path) -> tuple[str, str]:
    episodes = tmp_path / "cross-episodes.jsonl"
    episodes.write_text(json.dumps(CROSS_EPISODE) + "\n", encoding="utf-8")
    records = tmp_path / "cross-records.jsonl"
    with open(records, "w", encoding="utf-8") as fh:
        for arm, rows in CROSS_ARMS.items():
            for j, kind, pred, _ in rows:
                fh.write(json.dumps({"id": f"ep-x-1-q{j}", "arm": arm, "kind": kind, "source": "told",
                                     "pred": pred}) + "\n")
    return str(records), str(episodes)


def _buckets(tmp_path) -> dict:
    records, episodes = _cross_fixture(tmp_path)
    gold, _ = rs.read_gold([episodes])
    got = rs.cross_attribution(rs.read_records(records), gold, rs.read_episode_lines([episodes]), n_boot=20, seed=0)
    scored, _ = rs.rescore(rs.read_records(records), gold)
    lines = rs.read_episode_lines([episodes])
    return got, {(r["arm"], r["id"]): rs.attribute(r, lines[r["id"]])["bucket"] for r in scored}


def test_cross_attribution_buckets_every_answer_as_hand_labelled(tmp_path):
    """A decoy counts; a support-line match, a stale value, a refusal, a right answer and chit-chat do not."""
    _, buckets = _buckets(tmp_path)
    want = {(arm, f"ep-x-1-q{j}"): b for arm, rows in CROSS_ARMS.items() for j, _, _, b in rows}
    assert buckets == want


def test_cross_attribution_rates_per_kind_and_pool(tmp_path):
    got, _ = _buckets(tmp_path)
    true = got["arms"]["true"]
    # pool: 2 decoys of 6 questions; of the 4 wrong unrefused (q0 q1 q2 q3), 2 are decoys, 0 invented
    assert true["pool"]["cross_rate"]["value"] == pytest.approx(2 / 6)
    assert true["pool"]["cross_share_wrong"]["value"] == pytest.approx(0.5)
    assert true["pool"]["cross_share_wrong"]["n"] == 4
    assert true["pool"]["invented_rate"]["value"] == 0.0
    assert true["by_kind"]["single"]["cross_rate"]["value"] == pytest.approx(1 / 3)
    assert true["by_kind"]["update"]["cross_rate"]["value"] == 0.0
    assert true["by_kind"]["twohop"]["counts"]["support_only"] == 1
    # idk: the share of answered never-told questions that are decoys
    assert true["by_kind"]["idk"]["cross_share_answered"]["value"] == 1.0
    other = got["arms"]["other"]
    assert other["by_kind"]["idk"]["cross_share_answered"]["n"] == 0      # it refused: nothing answered
    assert other["pool"]["invented_share_wrong"]["value"] == 1.0
    lo, hi = true["pool"]["cross_rate"]["lo"], true["pool"]["cross_rate"]["hi"]
    assert 0.0 <= lo <= 2 / 6 <= hi <= 1.0


def test_mutant_counting_support_lines_as_decoys_is_caught(tmp_path, monkeypatch):
    """The control must be able to fail: a rule that let support (and superseded) lines count as
    decoys turns the bridge-name and the stale answer into cross-attributions, and the hand labels
    above no longer hold."""
    monkeypatch.setattr(rs, "_decoy_lines", lambda ctx: ctx["lines"])
    got, buckets = _buckets(tmp_path)
    assert buckets[("true", "ep-x-1-q2")] == "cross"
    assert buckets[("true", "ep-x-1-q1")] == "cross"
    assert got["arms"]["true"]["pool"]["cross_rate"]["value"] != pytest.approx(2 / 6)


def test_cross_cli_writes_the_artefact_and_refuses_a_wrong_episodes_sha(tmp_path):
    records, episodes = _cross_fixture(tmp_path)
    out_json, out_md = tmp_path / "cross.json", tmp_path / "cross.md"
    sha = rs.ER.sha256_file(episodes)
    assert rs.main(["--cross", f"toy={records}", "--tasks", episodes, "--json", str(out_json), "--md", str(out_md),
                    "--n-boot", "20", "--expect-episodes-sha", sha]) == 0
    out = json.loads(out_json.read_text(encoding="utf-8"))
    assert out["episodes_sha_ok"] is True
    assert out["files"]["toy"]["arms"]["true"]["pool"]["counts"]["cross"] == 2
    assert "Oslo" in out_md.read_text(encoding="utf-8")
    assert rs.main(["--cross", f"toy={records}", "--tasks", episodes, "--json", str(tmp_path / "x.json"),
                    "--expect-episodes-sha", "0" * 64]) == 4
