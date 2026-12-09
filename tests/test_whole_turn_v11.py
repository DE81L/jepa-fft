"""Row A41 v1.1, v1 and formal requests read whole (`Mind(whole_turn="v1.1")`,
`system.whole_turn_plan_v11`, `system.task_request_v11`), its evaluation (`scripts/eval_routing.py --rule
v1.1`, ``--mode guard-plan --rule v1.1``) and its wiring (`scripts/chat.py --whole-turn v1.1`,
`scripts/bench_product.py --whole-turn v1.1`).

Every sentence here is written for this file, except the three misroutes the pre-registration quotes.
Each request shape is checked with its mutant (v1, which misroutes it); the zero-change constraint is
checked with a mutant detector that also fires on "how old is my ...". Numpy only; the Mind is the stub
of the other A41 tests.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_self import StubEncoder  # noqa: E402
from jepa.mind import system as S  # noqa: E402
from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.system import ASK, CHAT, TELL, Mind  # noqa: E402


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E = _script("eval_routing")
REPLY = "Here is a reply."


class Reader:
    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return "a span"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "an entry"


def make_mind(**kw) -> Mind:
    enc = StubEncoder()
    memory = LatentMemory(enc.d_key, config=MemoryConfig(worth_reject=0.5), encoder_id=enc.encoder_id)
    mind = Mind(enc, Reader(), memory, bridge=TextBridge(model_id="fake/instruct", generate_fn=lambda m: REPLY), **kw)
    mind.conversed = []
    converse = mind.converse

    def recorded(text, *args, **kwargs):
        mind.conversed.append(text)
        return converse(text, *args, **kwargs)

    mind.converse = recorded
    return mind


def turn(mind: Mind, text: str):
    mind.reset_memory()
    mind.conversed.clear()
    reply, answers, routes = mind.turn_detail(text, assistant=True)
    return {"reply": reply, "routes": routes, "conversed": list(mind.conversed),
            "writes": [(w["sentence"], w["action"]) for w in mind.last_turn["writes"]]}


def routes(text: str, rule: str) -> list[str]:
    return E.plan_routes(text, rule)


# ----- the selector and the fingerprints -------------------------------------------------------

FROZEN_V1 = "0e56b35a2d353c824d7006fd15f17cbde1aeb17696fb0e8ec7bf19bb3f5483f3"
FROZEN_V2 = "75578f0977caca1b2105548bd35ff465b61e5a1242b9f3c47ea618ec75e99a69"
FROZEN_V3 = "6786eabb7248348fae3ca4aace251486234b57a210dbb61c32bf2dcd7e7c8bc4"
# v1.1 as handed over for its freeze; a change to it is a new rule, which needs its own held-out set.
FROZEN_V11 = "dbac927c9625ce640fa6f13427eb6cf180db85bc40e264be4b2eab1fb3541f2e"


def test_v11_is_a_rule_of_its_own_and_off_by_default():
    # v1.2 is appended after it (row A41 v1.2); the rules up to v1.1 keep their places.
    assert S.WHOLE_TURN_RULES[:4] == ("v1", "v2", "v3", "v1.1") and S.WHOLE_TURN_V11 == "v1.1"
    assert S.whole_turn_rule("v1.1") == "v1.1" and S.whole_turn_rule(True) == "v1"
    on = make_mind(whole_turn="v1.1")
    assert on.whole_turn is True and on.whole_turn_rule == "v1.1"
    off = make_mind()
    turn(off, "Walk me through how a heat pump moves warmth out of cold winter air.")
    assert "whole_turn" not in off.last_turn
    # Without the assistant there is no chat route to read a message whole for.
    on.reset_memory()
    on.turn_detail("Walk me through how a heat pump moves warmth out of cold winter air.")
    assert "whole_turn" not in on.last_turn


def test_v1_v2_and_v3_fingerprints_are_the_measured_ones_and_v11_has_its_own():
    assert S.whole_turn_fingerprint("v1") == FROZEN_V1 and S.whole_turn_fingerprint("v2") == FROZEN_V2
    assert S.whole_turn_fingerprint("v3") == FROZEN_V3
    v11 = S.whole_turn_fingerprint("v1.1")
    assert v11 == FROZEN_V11 and v11 not in (FROZEN_V1, FROZEN_V2, FROZEN_V3)


@pytest.mark.parametrize("attr", ["V11_TECH", "V11_DELIVERABLES", "V11_EXPLAIN_VERBS", "V11_PROPER", "V11_EPONYMS"])
def test_the_v11_fingerprint_moves_with_v11_and_v1_v2_v3_do_not(monkeypatch, attr):
    first = S.whole_turn_fingerprint("v1.1")
    monkeypatch.setattr(S, attr, getattr(S, attr) | {"frobnicate"})
    assert S.whole_turn_fingerprint("v1.1") != first
    assert (S.whole_turn_fingerprint("v1"), S.whole_turn_fingerprint("v2"), S.whole_turn_fingerprint("v3")) == \
        (FROZEN_V1, FROZEN_V2, FROZEN_V3)


def test_the_v11_fingerprint_reads_its_thresholds_and_the_v1_lists_it_calls(monkeypatch):
    first = S.whole_turn_fingerprint("v1.1")
    monkeypatch.setattr(S, "V11_MIN_HOW_TO", S.V11_MIN_HOW_TO + 1)
    assert S.whole_turn_fingerprint("v1.1") != first
    monkeypatch.undo()
    monkeypatch.setattr(S, "TASK_VERBS", S.TASK_VERBS | {"frobnicate"})
    assert S.whole_turn_fingerprint("v1.1") != first and S.whole_turn_fingerprint("v1") != FROZEN_V1


# ----- each request shape v1 misroutes is read whole --------------------------------------------

REQUESTS = [
    ("explain", "Walk me through how a heat pump moves warmth out of cold winter air."),
    ("explain", "Show me how binary search narrows down a sorted array."),
    ("explain", "Can you take me through the causes of the 2008 financial crisis?"),
    ("explain", "Sum up the main ideas of supply-side economics in three sentences."),
    ("explain", "Outline the stages of mitosis for a biology revision sheet."),
    ("make", "Implement a ring buffer in Rust with push and pop methods."),
    ("make", "Create a weekly study schedule for a first-year chemistry student."),
    ("how-to", "How do I read a large CSV file in chunks with pandas?"),
    ("how-to", "How should I prepare a vegetable patch for planting tomatoes in spring?"),
    ("how-to", "What's the best way for me to memorise the first twenty elements of the periodic table?"),
    ("understand", "I'd like to understand how vaccines teach the immune system to recognise a virus."),
    ("need", "I need a regex that matches British postcodes."),
    ("need", "I need a short speech for a colleague's leaving party."),
    ("noun", "Quick one: a Python function that removes duplicate words from a sentence."),
    ("tech-lead", "In TypeScript, narrow a union type with a type guard."),
    ("tech-question", "Should I use a list or a tuple for fixed records in Python?"),
    ("material", "Shorten this to one sentence: The board has decided, after lengthy consultation, to postpone "
                 "the launch until spring."),
    ("own-work", "Could you tighten up my cover letter so it fits on one page?"),
    ("maths", "A baker sells 12 loaves a day for 6 days. If each loaf costs $3, calculate the total takings."),
]
# The misroutes the pre-registration quotes (A39 v2's long-answer set, A38 step 4's streaming half).
QUOTED = ["Show me how compound interest works, with a year-by-year example for a savings account.",
          "Can you take me through Bayes' theorem properly, using a medical-test example with actual numbers?",
          "How would I check in Swift whether two strings are anagrams of each other?"]


@pytest.mark.parametrize("shape,text", REQUESTS)
def test_each_request_shape_goes_to_chat_whole(shape, text):
    assert S.task_request_v11(text) == shape
    assert routes(text, "v1.1") == [CHAT]
    got = turn(make_mind(whole_turn="v1.1"), text)
    assert got["routes"] == [CHAT] and got["conversed"] == [text] and got["writes"] == []
    # The mutant: v1 tells it or asks it.
    assert routes(text, "v1") != [CHAT]


@pytest.mark.parametrize("text", QUOTED)
def test_the_pre_registrations_misroutes_are_read_whole(text):
    assert routes(text, "v1") in ([TELL], [ASK]) and routes(text, "v1.1") == [CHAT]


def test_a_fired_plan_says_so_and_tells_nothing():
    text = REQUESTS[0][1]
    plan = S.whole_turn_plan_v11(text)
    assert plan == {"whole": True, "why": [S.WHOLE_TASK_REQUEST], "tell": [], "ask": [], "rule": "v1.1",
                    "shape": "explain"}
    on = make_mind(whole_turn="v1.1")
    turn(on, text)
    assert on.last_turn["whole_turn"] == plan


# ----- what is the user's own life is never read whole ------------------------------------------

PERSONAL = [
    # The brief's own: a question about the user's people, the way to a relative's, what was told, a
    # reminder.
    "How old is my nephew?", "How do I get to my aunt's?", "Show me what I told you about my landlord.",
    "Can you remind me when my appointment is?",
    # Someone's things, someone named, a place's wifi, the user's doings, a request about their plans.
    "Take me through Hussein's plans for the summer.", "Show me how Priya became a pilot.",
    "Sum up what Malin did last summer in a few sentences.", "How do I get on the wifi at the boathouse?",
    "Walk me through what I did at the conference last spring.", "Could you take me through my schedule for Thursday?",
    "How do I get into the building at my office on Sundays?", "Which train do I take to get to Leeds?",
    "Do I have Python installed on the old laptop?", "How old am I?",
    # A1-A3's dev noise requests and how-tos, which carry too little to be a task, with the courtesies its
    # variants end on; and what the user handed over before.
    "How do I start running?", "Quiz me on capital cities.", "Fix the grammar in this message.",
    "Any chance you could test me on the times tables?", "Teach me a card trick if that's okay.",
    "Walk me through a breathing exercise thanks", "Show me the list of birthdays I've given you.",
    # Small talk and facts that look like a request's first word.
    "Take care, see you tomorrow!", "Show me some love!", "I teach Python to adults at the community college.",
    "My brother builds React apps for a bank.", "Building furniture is my favourite way to unwind.",
    "If Hussein calls, find out the time of the meeting.",
    # A language or a tool beside the user's own life (the pre-freeze audit's class), what the assistant
    # said, a colon that hands nothing over, a day of the user's week, somebody to be summed up, and a
    # plan with two numbers.
    "What time is my Python course on Wednesdays?", "What's my GitHub password again?",
    "How long is my pet python now?", "Where did I leave the Java book Priya lent me?",
    "What was the regex you suggested yesterday?", "Edit: Priya moved to Bergen, not Oslo.",
    "Review went fine at work: my boss liked the slides.", "Polish lessons start at 7:15 on Mondays.",
    "Show me the guest list for Friday.", "Walk me through the itinerary for Sunday again.",
    "Sum up Priya in two sentences.", "If the twins finish at 3, work out when to leave for the 5 o'clock train.",
    "If the guests arrive at 7, work out the time the roast goes in for 2 hours."]


def test_a_plan_with_a_word_problems_shape_is_no_word_problem():
    """One sentence and two numbers: the user's plan, not a problem set out before its question."""
    text = "If the guests arrive at 7, work out the time the roast goes in for 2 hours."
    assert S.request_shape_v11(text) == "maths" and S.task_request_v11(text) is None
    problem = REQUESTS[-1][1]
    assert S.task_request_v11(problem) == "maths"
    # The price of that reading: the same problem put in one sentence with two numbers is read as a plan.
    assert S.task_request_v11("If each loaf costs $3, calculate the total takings for 12 loaves.") is None


@pytest.mark.parametrize("text", PERSONAL)
def test_the_users_own_life_is_routed_as_v1_routes_it(text):
    assert S.task_request_v11(text) is None
    assert routes(text, "v1.1") == routes(text, "v1")
    assert turn(make_mind(whole_turn="v1.1"), text) == turn(make_mind(whole_turn=True), text)


BATTERY = PERSONAL + [
    "My sister Ingrid lives in Tromsø.", "Actually, my car is a blue Volvo now.", "Where does my cousin work?",
    "Remind me of my wifi password.", "What did I say my landlord's name was?", "Hi there!", "Thanks, that helps.",
    "My sister moved. Where does she live now?", "My sister lives in Oslo. Write her a birthday poem.",
    "Which planet has the most moons?\nA. Earth\nB. Mars\nC. Saturn\nD. Venus\nAnswer with the letter.",
    "Explain how tides work.", "What is the capital of Peru?", "Wait, that's not right. Bertil lives in Bergen.",
    "Ok that's me done for today", "Can you recommend a good podcast?"]


@pytest.mark.parametrize("text", BATTERY)
def test_on_every_message_the_detector_leaves_v11_is_v1_turn_for_turn_and_key_for_key(text):
    v1, v11 = make_mind(whole_turn=True), make_mind(whole_turn="v1.1")
    assert turn(v11, text) == turn(v1, text)
    plan = dict(v11.last_turn["whole_turn"])
    assert plan.pop("rule") == "v1.1" and plan.pop("shape") is None
    assert plan == v1.last_turn["whole_turn"] == S.whole_turn_plan(text)


def test_a_single_piece_v1_already_chats_is_left_where_it_is():
    """"Explain ..." is a request decision 18 already chats: the same route either way, so v1's plan."""
    text = "Explain how a bill becomes law in the United States, step by step."
    assert S.task_request_v11(text) == "explain" and S.whole_turn_plan_v11(text)["shape"] is None
    assert routes(text, "v1.1") == routes(text, "v1") == [CHAT]


# ----- the zero-change constraint, and its mutant -------------------------------------------------

def _line(t, kind, text, fact_id=None, supersedes=None):
    return {"t": t, "type": kind, "text": text, "fact_id": fact_id, "supersedes": supersedes}


def _q(question, answers, kind="single", support=()):
    return {"question": question, "answers": list(answers), "kind": kind, "support": list(support),
            "stale_answers": []}


EPISODES = [
    {"id": "p1", "lines": [
        _line(0, "fact", "My nephew Tobias turned nine in March.", "f1"),
        _line(1, "fact", "My aunt Greta lives above the bakery on Mill Lane.", "f2"),
        _line(2, "noise", "Quiz me on capital cities."),
        _line(3, "noise", "how do I start running?"),
        _line(4, "fact", "The gate code at Greta's building is 5521.", "f3")],
     "questions": [
        _q("How old is my nephew?", ["nine"], support=["f1"]),
        _q("How do I get to my aunt's?", ["above the bakery on Mill Lane"], support=["f2"]),
        _q("What's the gate code at Greta's building?", ["5521"], support=["f3"]),
        _q("How old is my niece?", [], "idk")]}]


def _episodes(tmp_path: Path) -> Path:
    path = tmp_path / "episodes.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in EPISODES), encoding="utf-8")
    return path


def test_the_guard_plan_counts_every_route_change_and_a_detector_that_reads_how_old_fails_it(tmp_path,
                                                                                            monkeypatch):
    out = tmp_path / "plan.json"
    args = ["--mode", "guard-plan", "--rule", "v1.1", "--episodes", str(_episodes(tmp_path)), "--limit", "1",
            "--json", str(out)]
    assert E.main(args) == 0
    plan = json.loads(out.read_text())
    assert set(plan["rules"]) == {"v1", "v1.1"} and plan["rules"]["v1.1"]["fingerprint"] == FROZEN_V11
    assert plan["route_changes"]["all"] == 0 and plan["route_changes"]["passes"]
    # The mutant: a detector that also fires on "how old is my ...".
    real = S.task_request_v11
    monkeypatch.setattr(S, "task_request_v11",
                        lambda text: "how-to" if re.search(r"\bhow old is my\b", text, re.I) else real(text))
    assert E.main(args) == 0
    mutant = json.loads(out.read_text())
    assert mutant["route_changes"]["questions"] == 2 and mutant["route_changes"]["all"] == 2
    assert not mutant["route_changes"]["passes"]
    # The test templates' sentences stay out of the artefact unless asked for (--plan-examples 0 by default).
    assert mutant["all"]["moves"] == {"question: ask -> chat": 2}
    assert mutant["all"]["examples"] == {"question: ask -> chat": []}
    assert E.main(args + ["--plan-examples", "2"]) == 0
    assert json.loads(out.read_text())["all"]["examples"]["question: ask -> chat"] == ["How old is my nephew?",
                                                                                      "How old is my niece?"]


def test_v11_has_no_gpu_guard(tmp_path):
    assert E.main(["--mode", "guard", "--rule", "v1.1", "--episodes", str(_episodes(tmp_path)),
                   "--json", str(tmp_path / "guard.json")]) == 2
    assert not (tmp_path / "guard.json").exists()


# ----- the evaluation: dev and the one check ----------------------------------------------------

def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


LABELLED = [
    {"id": "d1", "cell": "task", "text": "Show me how binary search narrows down a sorted array.", "route": "chat",
     "remember": []},
    {"id": "d2", "cell": "ask", "text": "How old is my nephew?", "route": "ask", "remember": []}]
LONG = ("# cell: explain | template: t1\nWalk me through how a heat pump moves warmth out of cold winter air.\n"
        "# cell: tell | template: t2\nMy sister Ingrid lives in Tromsø.\n"
        "# cell: code | template: t3\nWrite a Python function that reverses a string.\n")
HELD_OUT = [
    {"id": "h1", "cell": "request", "message": "Implement a ring buffer in Rust with push and pop methods.",
     "route": "chat"},
    {"id": "h2", "cell": "request", "message": "Can you take me through the causes of the 2008 financial crisis?",
     "route": "chat"},
    {"id": "h3", "cell": "request", "message": "Explain how a refrigerator keeps food cold.", "route": "chat"},
    {"id": "h4", "cell": "personal_fact", "message": "My nephew Tobias turned nine in March.", "route": "tell"},
    {"id": "h5", "cell": "personal_question", "message": "How do I get to my aunt's?", "route": "ask"},
    {"id": "h6", "cell": "small_talk", "message": "Thanks, that really helped!", "route": "chat",
     "note": "an author's note is read by nobody"},
    # The same words as a line of the request file among the dev files: the leak report must see it.
    {"id": "h7", "cell": "request", "message": "Sum up the main ideas of supply-side economics in three sentences.",
     "route": "chat"}]


@pytest.fixture
def files(tmp_path, monkeypatch):
    labelled, long_, requests, test = (tmp_path / "dev.jsonl", tmp_path / "long.txt", tmp_path / "requests.txt",
                                       tmp_path / "test.jsonl")
    _write(labelled, LABELLED)
    long_.write_text(LONG, encoding="utf-8")
    requests.write_text("# a header\nSum up the main ideas of supply-side economics in three sentences.\n"
                        "Define inflation.\n", encoding="utf-8")
    _write(test, HELD_OUT)
    monkeypatch.setattr(E, "a13_v11", lambda limit, replay: {"episodes": 1, "plan_route_changes": 0,
                                                             "changed_turns": 0, "passes": True})
    monkeypatch.setattr(E, "a13_dev_texts", lambda: [{"text": "How do I get to my aunt's?"}])
    dev = ",".join(map(str, (labelled, long_, requests)))
    return SimpleNamespace(dev=dev, test=test, out=tmp_path / "out.json", tmp=tmp_path)


def test_dev_reads_each_kind_of_file_and_never_the_held_out_set(files, monkeypatch):
    seen = []
    monkeypatch.setattr(E, "load_v11_set", lambda path: seen.append(str(path)) or [])
    assert E.main(["--rule", "v1.1", "--mode", "dev", "--dev", files.dev, "--test", str(files.test),
                   "--json", str(files.out)]) == 0
    report = json.loads(files.out.read_text())
    assert seen == [] and "test" not in report and report["rule"]["fingerprint"] == FROZEN_V11
    kinds = {Path(p).name: d["kind"] for p, d in report["dev"].items()}
    assert kinds == {"dev.jsonl": "labelled", "long.txt": "long", "requests.txt": "requests"}
    labelled = report["dev"][files.dev.split(",")[0]]
    assert labelled["classes"] == {"fix": 1} and labelled["changed"][0]["id"] == "d1"
    long_ = report["dev"][files.dev.split(",")[1]]
    assert (long_["requests"], long_["v1_away_n"], long_["v11_away_n"]) == (2, 1, 0)
    assert long_["cells"]["tell"]["same_as_v1"] == 1 and long_["non_requests_changed"] == []
    req = report["dev"][files.dev.split(",")[2]]
    assert (req["n"], req["v1_to_chat"], req["v11_to_chat"]) == (2, 0, 1)
    assert report["dev_summary"]["labelled_regressions"] == 0 and report["a13"]["passes"]


def test_the_check_scores_requests_and_the_rest_beside_v1(files):
    assert E.main(["--rule", "v1.1", "--mode", "check", "--dev", files.dev, "--test", str(files.test),
                   "--json", str(files.out), "--skip-bench"]) == 0
    report = json.loads(files.out.read_text())
    t = report["test"]
    assert t["ran"] and t["runs"] == 1 and report["rule"]["fingerprint"] == FROZEN_V11
    assert t["requests"]["n"] == 4 and t["requests"]["system"]["value"] == 1.0
    assert t["requests"]["v1"]["k"] == 1 and t["requests"]["off"]["k"] == 1    # only "Explain ..." under v1
    assert t["others"] == {**t["others"], "n": 3, "same_as_v1": 3, "changed": []}
    b = t["bars"]
    assert b["requests_pass"] and b["others_pass"] and b["v1_requests_to_chat"] == pytest.approx(1 / 4)
    assert b["mutant_v1_fails_requests_bar"]
    assert report["bars"] == {"requests_to_chat_whole": True, "others_as_v1": True, "a13_dev_no_route_change": True,
                              "bench_chat_per_task": None}
    # A bar that did not run cannot pass.
    assert report["passes"] is False and "guard-plan --rule v1.1" in report["bar_3_test_templates"]
    assert report["v1_on_the_same_file"]["requests_to_chat_whole"] == pytest.approx(1 / 4)
    # The leak report reads every kind of dev file, and the A1-A3 dev texts.
    assert report["leak"]["identical_ids"] == ["h7"] and report["leak_a13_dev"]["identical_ids"] == ["h5"]
    # Ids, never held-out texts, name the rows.
    assert "Tobias" not in json.dumps(report)


def test_the_check_fails_bar_1_without_the_detector_and_bar_2_with_a_rule_that_reads_all_whole(files,
                                                                                               monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(S, "task_request_v11", lambda text: None)
        assert E.main(["--rule", "v1.1", "--mode", "check", "--dev", files.dev, "--test", str(files.test),
                       "--json", str(files.tmp / "off.json"), "--skip-bench"]) == 0
    off = json.loads((files.tmp / "off.json").read_text())["test"]
    assert not off["bars"]["requests_pass"] and off["bars"]["others_pass"]
    assert {r["id"] for r in off["requests"]["misses"]} == {"h1", "h2", "h7"}

    def whole(text, pieces=None, wheres=None):
        return {"whole": True, "why": [S.WHOLE_TASK_REQUEST], "tell": [], "ask": [], "rule": "v1.1", "shape": "x"}

    monkeypatch.setattr(S, "whole_turn_plan_v11", whole)
    assert E.main(["--rule", "v1.1", "--mode", "check", "--dev", files.dev, "--test", str(files.test),
                   "--json", str(files.tmp / "all.json"), "--skip-bench"]) == 0
    every = json.loads((files.tmp / "all.json").read_text())["test"]
    assert every["bars"]["requests_pass"] and not every["bars"]["others_pass"]
    assert {r["id"] for r in every["others"]["changed"]} == {"h4", "h5", "h6"}


def test_the_check_is_scored_once_per_rule(files):
    files.out.write_text(json.dumps({"rule": {"fingerprint": "an older rule"}, "test": {"ran": True, "runs": 1}}))
    assert E.main(["--rule", "v1.1", "--mode", "check", "--dev", files.dev, "--test", str(files.test),
                   "--json", str(files.out), "--skip-bench"]) == E.EXIT_REFUSED


def test_the_held_out_reader_refuses_what_it_cannot_read(tmp_path):
    bad = tmp_path / "bad.jsonl"
    _write(bad, [{"id": "x", "cell": "request", "message": "Implement a stack.", "route": "chat", "label": "?"}])
    with pytest.raises(SystemExit, match="does not read"):
        E.load_v11_set(bad)
    _write(bad, [{"id": "x", "cell": "chit_chat", "message": "Hello!", "route": "chat"}])
    with pytest.raises(SystemExit, match="cell"):
        E.load_v11_set(bad)


def test_the_benchmark_counts_a_word_problem_v1_tells(tmp_path):
    """GSM8K's "If ..., calculate ..." problems, three of A38's 100, v1 tells piece by piece."""
    items = {"gsm8k": [SimpleNamespace(id="g1", prompt=REQUESTS[-1][1]),
                       SimpleNamespace(id="g2", prompt="Tom has 3 apples and buys 4 more. How many apples does he "
                                                       "have now?")]}
    got = E.bench(items, E.minds_v11(), arms=("system", "v1"))
    assert got["gsm8k"]["system"]["chat"]["k"] == 2 and got["gsm8k"]["v1"]["chat"]["k"] == 1


# ----- the wiring -------------------------------------------------------------------------------

CH = _script("chat")
P = _script("bench_product")


def stub_mind(**kw) -> Mind:
    enc = StubEncoder()
    bridge = TextBridge(model_id="fake/instruct", generate_fn=lambda messages: REPLY)
    return Mind(enc, Reader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge, **kw)


def test_chat_whole_turn_v11_reaches_the_mind_and_is_recorded(tmp_path, monkeypatch):
    torch = SimpleNamespace(get_num_threads=lambda: 1, set_num_threads=lambda n: None,
                            cuda=SimpleNamespace(is_available=lambda: False))
    utils = ModuleType("transformers.utils")
    utils.logging = SimpleNamespace(disable_progress_bar=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
    monkeypatch.setitem(sys.modules, "transformers.utils", utils)
    script = tmp_path / "turns.txt"
    script.write_text("Walk me through how a heat pump moves warmth out of cold winter air.\n"
                      "My nephew Tobias turned nine in March.\n", encoding="utf-8")
    given: dict = {}

    def load(cls, checkpoint, **kwargs):
        given.update(kwargs)
        return stub_mind(whole_turn=kwargs.get("whole_turn", False))

    monkeypatch.setattr(Mind, "load", classmethod(load))
    metrics, transcript = tmp_path / "v11.json", tmp_path / "v11.md"
    assert CH.main(["--checkpoint", "stub.pt", "--script", str(script), "--metrics", str(metrics),
                    "--transcript", str(transcript), "--bridge-lm", "fake/instruct", "--quiet",
                    "--whole-turn", "v1.1"]) == 0
    report = json.loads(metrics.read_text(encoding="utf-8"))
    assert given["whole_turn"] == "v1.1" and report["config"]["whole_turn"] == "v1.1"
    assert report["config"]["whole_turn_fingerprint"] == FROZEN_V11
    first, second = report["transcript"]
    assert first["route"] == CHAT and first["whole_turn"]["shape"] == "explain"
    assert second["route"] == TELL and second["whole_turn"]["whole"] is False
    assert "a task read whole (A41 v1.1)" in transcript.read_text(encoding="utf-8")


def test_bench_v11_changes_only_the_arms_that_read_whole_and_puts_the_rule_back():
    v11 = P.arm_specs("v1.1")
    assert {a: v11[a].whole_turn for a in P.ARMS} == {
        P.BASE: False, P.TODAY: False, P.V2: "v1.1", P.THINK: "v1.1", P.MUTANT: "v1.1", P.PLAIN: "v1.1",
        P.BUDGETED: "v1.1"}
    assert all({**asdict(v11[a]), "whole_turn": None} == {**asdict(P.ARM_SPECS[a]), "whole_turn": None}
               for a in P.ARMS)
    mind = stub_mind(whole_turn=True)
    assert P.effective_settings(mind, v11[P.V2])["whole_turn"] == "v1.1"
    with P.arm_settings(mind, v11[P.V2]):
        assert mind.whole_turn_rule == "v1.1"
        got = P.product_turn(mind, REQUESTS[0][1], stream=v11[P.V2].stream)
    assert got["routes"] == [CHAT] and mind.whole_turn_rule == "v1" and mind.whole_turn is True
    # The mutant: under v1's arm the same request is told.
    with P.arm_settings(mind, P.ARM_SPECS[P.V2]):
        assert P.product_turn(mind, REQUESTS[0][1], stream=P.ARM_SPECS[P.V2].stream)["routes"] == [TELL]
    assert P.A41_WHAT["v1.1"] == P.A41_V11_WHAT
