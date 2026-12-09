"""Row A41 v2, casual writing (`Mind(whole_turn="v2")`, `system.whole_turn_plan_v2`), its evaluation
(`scripts/eval_routing.py --rule v2`) and its wiring (`scripts/chat.py --whole-turn v2`,
`scripts/bench_product.py --whole-turn v2`).

Numpy only. The Mind is the stub of `tests/test_whole_turn.py`: a hashing encoder, a reader that
answers a span, and a bridge over a function that records every prompt and answers one line.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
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


class RefuseAll:
    """A write gate that keeps nothing."""
    d = StubEncoder.d_key
    meta = {"encoder_id": StubEncoder.encoder_id}

    def predict(self, X):
        return np.full(len(np.atleast_2d(X)), 0.1)


def make_mind(*, gate=None, **kw) -> Mind:
    prompts: list = []

    def generate(messages):
        prompts.append(messages)
        return REPLY

    enc = StubEncoder()
    memory = LatentMemory(enc.d_key, config=MemoryConfig(worth_reject=0.5), encoder_id=enc.encoder_id, worth=gate)
    mind = Mind(enc, Reader(), memory, bridge=TextBridge(model_id="fake/instruct", generate_fn=generate), **kw)
    mind.prompts = prompts
    mind.conversed = []
    converse = mind.converse

    def recorded(text, *args, **kwargs):
        mind.conversed.append(text)
        return converse(text, *args, **kwargs)

    mind.converse = recorded
    return mind


def turn(mind: Mind, text: str, **kw):
    mind.reset_memory()
    mind.conversed.clear()
    return mind.turn_detail(text, assistant=True, **kw)


def written(mind: Mind) -> list[tuple[str, str]]:
    return [(w["sentence"], w["action"]) for w in mind.last_turn["writes"]]


# ----- the selector ----------------------------------------------------------------------------

def test_the_setting_names_a_rule_and_true_is_v1():
    assert S.whole_turn_rule(False) is None and S.whole_turn_rule(None) is None
    assert S.whole_turn_rule(True) == S.whole_turn_rule("v1") == S.WHOLE_TURN_V1
    assert S.whole_turn_rule("v2") == S.WHOLE_TURN_V2
    with pytest.raises(ValueError, match="whole_turn"):
        S.whole_turn_rule("v4")
    for setting, on, rule in ((False, False, "v1"), (True, True, "v1"), ("v1", True, "v1"), ("v2", True, "v2")):
        mind = make_mind(whole_turn=setting)
        assert mind.whole_turn is on and mind.whole_turn_rule == rule
    enc = StubEncoder()
    with pytest.raises(ValueError, match="bridge"):
        Mind(enc, Reader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), whole_turn="v2")


V1_MESSAGES = [
    "Which planet has the most moons?\nA. Earth\nB. Mars\nC. Saturn\nD. Venus\nAnswer with the letter.",
    "My sister lives in Oslo. Write her a birthday poem.", "My sister moved. Where does she live now?",
    "whats my moms bday again", "im vegetarian can u suggest a quick dinner", "Remind me of my partner's shoe size.",
    "what a week lol, my car broke down twice", "Name's Sam, by the way. I'm new in town."]


@pytest.mark.parametrize("text", V1_MESSAGES)
def test_v1_by_name_is_v1_by_true_byte_for_byte(text):
    by_true, by_name = make_mind(whole_turn=True), make_mind(whole_turn="v1")
    got_true, got_name = turn(by_true, text), turn(by_name, text)
    assert got_true[0] == got_name[0] and got_true[2] == got_name[2]
    assert written(by_true) == written(by_name) and by_true.conversed == by_name.conversed
    assert by_true.last_turn["whole_turn"] == by_name.last_turn["whole_turn"] == S.whole_turn_plan(text)
    assert "rule" not in by_true.last_turn["whole_turn"]


def test_the_v1_fingerprint_is_the_one_measured_and_v2_has_its_own():
    assert S.whole_turn_fingerprint() == S.whole_turn_fingerprint("v1") == \
        "0e56b35a2d353c824d7006fd15f17cbde1aeb17696fb0e8ec7bf19bb3f5483f3"
    assert S.whole_turn_fingerprint("v2") != S.whole_turn_fingerprint("v1")
    with pytest.raises(ValueError):
        S.whole_turn_fingerprint("v4")


# The rule as frozen on dev before its one held-out run (`docs/log/a41v2-routing.json`, ``rule``). A
# change to it after that run is a new rule, which needs a fresh held-out set before it is measured.
FROZEN_V2 = "75578f0977caca1b2105548bd35ff465b61e5a1242b9f3c47ea618ec75e99a69"


def test_the_v2_rule_that_runs_is_the_rule_that_was_measured():
    assert S.whole_turn_fingerprint("v2") == FROZEN_V2


@pytest.mark.parametrize("attr,value", [
    ("CASUAL_FILLERS", frozenset({"frobnicate"})), ("V2_REQUEST_VERBS", frozenset({"frobnicate"})),
    ("ATTRIBUTES", frozenset({"frobnicate"})), ("CASUAL_SPELLINGS", {"frobnicate": "x"})])
def test_the_v2_fingerprint_moves_with_v2_and_v1_does_not(monkeypatch, attr, value):
    first_v1, first_v2 = S.whole_turn_fingerprint("v1"), S.whole_turn_fingerprint("v2")
    old = getattr(S, attr)
    monkeypatch.setattr(S, attr, old | value)
    assert S.whole_turn_fingerprint("v2") != first_v2 and S.whole_turn_fingerprint("v1") == first_v1


def test_the_v2_fingerprint_moves_with_a_v1_list_it_calls(monkeypatch):
    first = S.whole_turn_fingerprint("v2")
    monkeypatch.setattr(S, "TASK_VERBS", S.TASK_VERBS | {"frobnicate"})
    assert S.whole_turn_fingerprint("v2") != first


# ----- the five targets, through the turn ------------------------------------------------------

@pytest.mark.parametrize("text", [
    "can u write me a poem about my cat", "pls proofread this: their going to the park tomorow",
    "need a packing list for 4 days in rome", "whats the capital of peru", "how do i get red wine out of a carpet",
    "If a gallon jar costs $5, calculate the total cost of 10 gallon jars and 16 half-gallon jars.",
    "if i earn 12.50 an hour and work 30 hours a week how much is that a month",
    "remind me how compound interest works"])
def test_a_casual_task_is_one_chat_call_with_the_whole_message_and_nothing_is_stored(text):
    on = make_mind(whole_turn="v2")
    reply, answers, routes = turn(on, text)
    assert routes == [CHAT] and reply == REPLY and on.conversed == [text.strip()] and written(on) == []
    # The mutant: v1's rule does not read any of them so (each is told or asked).
    v1 = make_mind(whole_turn=True)
    _, _, routes_v1 = turn(v1, text)
    assert not (routes_v1 == [CHAT] and written(v1) == [] and v1.conversed == [text.strip()])


@pytest.mark.parametrize("text", [
    "whats my moms bday again", "wait what did i say my landlords name was", "remind me where i parked",
    "tell me my wifi password", "show me what i told you about my car", "i forgot my gym locker code",
    "Remind me of my partner's shoe size.", "can u remind me when my passport expires"])
def test_asking_for_the_users_own_back_is_asked(text):
    on = make_mind(whole_turn="v2")
    _, _, routes = turn(on, text)
    assert routes == [ASK] and written(on) == [] and on.conversed == []
    assert S.whole_turn_plan_v2(text)["routes"] == [ASK]


@pytest.mark.parametrize("text,told", [
    ("changed dentists in august. whats the new ones name again", "changed dentists in august."),
    ("my sister lives in oslo now where did she live before", "my sister lives in oslo now"),
    ("my brother got a new job at volvo. wait whats his wifes name again", "my brother got a new job at volvo."),
    ("my sister moved, where does she live now", "my sister moved")])
def test_a_lower_case_run_on_is_cut_and_split_into_a_tell_and_an_ask(text, told):
    on = make_mind(whole_turn="v2")
    _, _, routes = turn(on, text)
    assert routes == [TELL, ASK] and written(on) == [(told, "stored")]
    # v1 leaves the run-on whole and tells all of it.
    v1 = make_mind(whole_turn=True)
    _, _, routes_v1 = turn(v1, text)
    assert routes_v1 != [TELL, ASK]


@pytest.mark.parametrize("text,fact", [
    ("my sister lives in oslo, write her a bday poem", "my sister lives in oslo"),
    ("im vegetarian can u suggest a quick dinner", "im vegetarian"),
    ("i work nights at the hospital. pls make me a sleep schedule", "i work nights at the hospital.")])
def test_a_casual_fact_with_a_request_tells_the_fact_then_chats_once(text, fact):
    on = make_mind(whole_turn="v2")
    _, answers, routes = turn(on, text)
    assert routes == [TELL, CHAT] and written(on) == [(fact, "stored")] and on.conversed == [text]
    assert len(answers) == 1 and on.last_turn["whole_turn"]["tell"] == [0]


@pytest.mark.parametrize("text", [
    "my sister just moved to oslo", "need to renew my passport before march", "just so u know i dont eat pork",
    "remember my locker code is 4471", "note to self dentist on the 14th at 2pm", "what a week lol, my car broke down twice",
    "got a new job at the council, start monday",
    "Some things about me:\n- I'm vegetarian\n- I live in Ghent\n- I have two kids, Lena and Bram"])
def test_casual_news_is_told_whole_and_never_chatted(text):
    on = make_mind(whole_turn="v2")
    _, _, routes = turn(on, text)
    assert set(routes) == {TELL} and on.conversed == [] and written(on)


@pytest.mark.parametrize("text,news", [
    ("Can you believe it? I passed my driving test this morning!", "I passed my driving test this morning!"),
    ("hope ur well! my mum moved to york last month", "my mum moved to york last month")])
def test_an_exclamation_or_pleasantry_naming_nobody_is_conversation_and_the_news_is_told(text, news):
    on = make_mind(whole_turn="v2")
    _, _, routes = turn(on, text)
    assert routes == [CHAT, TELL] and written(on) == [(news, "stored")] and len(on.conversed) == 1
    assert E.message_route(on.last_turn["whole_turn"]["pieces"], routes, False, "v2") == "tell"


def test_the_gate_still_decides_and_its_refusal_is_the_only_tie_break():
    # "what a week lol, ..." is a question to `route` (v1's rule 3) and news to v2: v2 tells it, and
    # the refusing gate, not `route`, sends it to the chat route.
    text = "what a week lol, my car broke down twice"
    assert S.route(text) == ASK
    refused = make_mind(whole_turn="v2", gate=RefuseAll())
    _, _, routes = turn(refused, text)
    assert routes == [CHAT] and written(refused) == [(text, "rejected")]
    kept = make_mind(whole_turn="v2")
    assert turn(kept, text)[2] == [TELL]


def test_a_greeting_before_a_question_is_not_news_the_question_is_about():
    plan = S.whole_turn_plan_v2("Hi! What's the capital of France?")
    assert plan["whole"] and S.WHOLE_CHAT_QUESTION in plan["why"]
    plan = S.whole_turn_plan_v2("we moved book club to thursdays. whose turn is it to host")
    assert not plan["whole"] and plan["routes"] == [TELL, ASK]
    # After a statement of the task, a question is the task's.
    plan = S.whole_turn_plan_v2("I need a cron expression. It must never run on Sundays. What is the expression?")
    assert plan["whole"]


def test_a_benchmark_question_still_goes_whole():
    for text in V1_MESSAGES[:1] + ["Complete the following Python function.\n\n```python\ndef f(x):\n    pass\n```"]:
        on = make_mind(whole_turn="v2")
        assert turn(on, text)[2] == [CHAT] and on.conversed == [text.strip()]


def test_off_and_without_the_assistant_v2_reads_nothing():
    off = make_mind()
    turn(off, "whats my moms bday again")
    assert "whole_turn" not in off.last_turn
    on = make_mind(whole_turn="v2")
    on.reset_memory()
    _, _, routes = on.turn_detail("my sister moved where does she live now", assistant=False)
    assert "whole_turn" not in on.last_turn and routes == [TELL]


# ----- the pieces ------------------------------------------------------------------------------

@pytest.mark.parametrize("text,pieces", [
    ("booked the mot. whats the address again", ["booked the mot.", "whats the address again"]),
    ("i live near st. albans now", ["i live near st. albans now"]),
    ("Which city did I move to last year?", ["Which city did I move to last year?"]),
    ("i know who did it", ["i know who did it"]),
    ("Hi there, sorry to bother you, I keep forgetting - which day are the bins?",
     ["Hi there, sorry to bother you, I keep forgetting - which day are the bins?"]),
    ("my car came on what does that mean", ["my car came on", "what does that mean"])])
def test_casual_pieces_cut_only_where_a_new_sentence_starts(text, pieces):
    assert S.casual_pieces(S.split_sentences(text)) == pieces


@pytest.mark.parametrize("text,question", [
    ("whats my moms bday again", True), ("um where am i meeting ben tomorrow", True),
    ("hey quick one, what was the name of my old landlord", True), ("is it safe to eat raw eggs", True),
    ("when i was little i lived in spain", False), ("what a week lol", False), ("Can you believe it?", False),
    ("my sister lives in oslo", False), ("Do not forget the milk.", False)])
def test_a_question_is_read_as_casual_writing_puts_one(text, question):
    assert S.is_question_v2(text) is question


def test_casual_spellings_are_read_never_rewritten():
    assert S.casual_text("whats ur bday? pls") == "what's your birthday? please"
    on = make_mind(whole_turn="v2")
    turn(on, "can u write me a poem")
    assert on.conversed == ["can u write me a poem"]


# ----- the evaluation --------------------------------------------------------------------------

def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


DEV_ROWS = [
    {"id": "d1", "cell": "casual_ask", "message": "whats my moms bday again", "route": "ask", "remember": []},
    {"id": "d2", "cell": "casual_task", "message": "can u write me a poem", "route": "chat", "remember": []}]
TEST_ROWS = [
    {"id": "t1", "cell": "casual_ask", "message": "remind me where i parked", "route": "ask", "remember": [],
     "note": "x"},
    {"id": "t2", "cell": "casual_fact_plus_request", "message": "my sister lives in oslo, write her a bday poem",
     "route": "chat", "remember": ["my sister lives in oslo"], "note": "x"},
    {"id": "t3", "cell": "casual_tell", "message": "my sister just moved to oslo", "route": "tell",
     "remember": ["a line the author filled that is not what is told"], "note": "x"},
    {"id": "t4", "cell": "casual_split", "message": "changed dentists in august. whats the new ones name again",
     "route": "split", "remember": ["changed dentists in august."], "note": "x"}]


@pytest.fixture
def sets(tmp_path, monkeypatch):
    dev, test = tmp_path / "dev.jsonl", tmp_path / "test.jsonl"
    _write(dev, DEV_ROWS)
    _write(test, TEST_ROWS)
    monkeypatch.setattr(E, "a13_identity_v2", lambda limit: {
        "episodes": 1, "turns": 2, "changed_turns": 0, "passes": True, "no_regression": True,
        "v2_against_off": {"changed_turns": 0, "classes": {}, "regressions": 0},
        "v1_against_off": {"changed_turns": 0, "classes": {}, "regressions": 0}, "rule_moves_texts": 0})
    return dev, test, tmp_path / "out.json"


def test_the_v2_check_scores_v2_beside_v1_per_cell_with_floors_and_the_mutant(sets):
    dev, test, out = sets
    assert E.main(["--rule", "v2", "--mode", "check", "--dev", str(dev), "--test", str(test), "--json", str(out),
                   "--skip-bench"]) == 0
    report = json.loads(out.read_text())
    t = report["test"]
    assert report["rule"]["fingerprint"] == S.whole_turn_fingerprint("v2") and t["ran"] and t["runs"] == 1
    assert report["rule"]["v1_fingerprint"] == S.whole_turn_fingerprint("v1")
    table = t["side_by_side"]
    assert set(table) == {"casual_ask", "casual_fact_plus_request", "casual_tell", "casual_split", "pool"}
    assert all(set(row) == {"n", "system", "v1", "off", "always_chat"} for row in table.values())
    assert all(row["system"] == 1.0 for row in table.values())
    # The mutant moves: v1's rule fails the casual cells.
    assert t["bars"]["mutant_fails_route_bar"] and "casual_ask" in t["bars"]["mutant_cells_failing"]
    assert t["paired"]["beats_v1"] and t["paired"]["pool"]["only_v1"] == 0
    # Remember is read on rows labelled chat only: the tell row's odd remember line costs nothing.
    assert t["bars"]["chat_rows"] == 1 and t["bars"]["remember_recall"]["value"] == 1.0
    assert t["bars"]["remember_precision"]["value"] == 1.0 and t["bars"]["never_store_passes"]
    assert report["bars"]["route_per_cell"] and report["ship_reading"]["meets_standard"]
    assert report["bench"] == {"ran": False, "why": "--skip-bench"} and report["bars"]["bench_chat_per_task"] is None


def test_the_v2_check_is_refused_under_another_rule(sets):
    dev, test, out = sets
    out.write_text(json.dumps({"rule": {"fingerprint": "an older rule"}, "test": {"ran": True, "runs": 1}}))
    assert E.main(["--rule", "v2", "--mode", "check", "--dev", str(dev), "--test", str(test), "--json", str(out),
                   "--skip-bench"]) == E.EXIT_REFUSED


def test_v2_dev_mode_never_reads_the_held_out_set(sets, monkeypatch):
    dev, test, out = sets
    seen = []
    load = E.load_set
    monkeypatch.setattr(E, "load_set", lambda path: seen.append(str(path)) or load(path))
    assert E.main(["--rule", "v2", "--mode", "dev", "--dev", str(dev), "--test", str(test), "--json", str(out)]) == 0
    assert seen == [str(dev)] and "test" not in json.loads(out.read_text())


def test_a_task_line_stored_on_a_chat_row_fails_the_never_store_clause():
    minds = E.minds_v2()
    rows = [E.normalise({"message": "my sister lives in oslo, write her a bday poem", "cell": "c", "route": "chat",
                         "remember": []}, 0)]
    got = E.score_v2(rows, minds)
    assert got["bars"]["task_stores"] == {"c": 1} and not got["bars"]["never_store_passes"]
    rows[0]["remember"] = ["my sister lives in oslo"]
    assert E.score_v2(rows, minds)["bars"]["never_store_passes"]


def test_the_a13_changes_are_classed_against_the_episode_labels():
    turn_ = lambda routes, reply="r": (reply, tuple(routes), (), ())  # noqa: E731
    meta = [(0, "fact", "fact"), (0, "q1", "question"), (0, "q2", "question"), (1, "noise", "noise"),
            (1, "q3", "question"), (2, "q4", "question")]
    off = [turn_([TELL]), turn_([TELL]), turn_([ASK], "a"), turn_([CHAT]), turn_([ASK]), turn_([ASK], "x")]
    on = [turn_([TELL]), turn_([ASK]), turn_([ASK], "b"), turn_([TELL]), turn_([CHAT]), turn_([ASK], "y")]
    got = E.a13_changes(off, on, meta)
    assert got["classes"] == {"toward_label": 1, "knock_on": 1, "noise_newly_told": 1, "away_from_label": 1,
                              "changed_without_route_change": 1}
    assert got["regressions"] == 3 and got["changed_turns"] == 5 and got["episodes_with_a_route_change"] == 2


def test_the_sign_test_is_exact():
    assert E.sign_test(0, 0) == 1.0 and E.sign_test(5, 0) == pytest.approx(2 / 32)
    assert E.sign_test(3, 3) == 1.0


# ----- the wiring ------------------------------------------------------------------------------

CH = _script("chat")
P = _script("bench_product")


def stub_mind(**kw) -> Mind:
    enc = StubEncoder()
    bridge = TextBridge(model_id="fake/instruct", generate_fn=lambda messages: REPLY)
    return Mind(enc, Reader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge, **kw)


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """`chat.main` over a two-line casual script, returning the metrics, the markdown and what
    `Mind.load` was given."""
    torch = SimpleNamespace(get_num_threads=lambda: 1, set_num_threads=lambda n: None,
                            cuda=SimpleNamespace(is_available=lambda: False))
    utils = ModuleType("transformers.utils")
    utils.logging = SimpleNamespace(disable_progress_bar=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
    monkeypatch.setitem(sys.modules, "transformers.utils", utils)
    script = tmp_path / "turns.txt"
    script.write_text("im vegetarian can u suggest a quick dinner\nwhats my moms bday again\n", encoding="utf-8")

    def run(*extra, name: str = "run"):
        given: dict = {}

        def load(cls, checkpoint, **kwargs):
            given.update(kwargs)
            return stub_mind(whole_turn=kwargs.get("whole_turn", False))

        monkeypatch.setattr(Mind, "load", classmethod(load))
        metrics, transcript = tmp_path / f"{name}.json", tmp_path / f"{name}.md"
        code = CH.main(["--checkpoint", "stub.pt", "--script", str(script), "--metrics", str(metrics),
                        "--transcript", str(transcript), "--bridge-lm", "fake/instruct", "--quiet", *extra])
        assert code == 0
        return json.loads(metrics.read_text(encoding="utf-8")), transcript.read_text(encoding="utf-8"), given

    return run


def test_chat_whole_turn_v2_reaches_the_mind_and_is_recorded(chat):
    report, text, given = chat("--whole-turn", "v2", name="v2")
    assert given["whole_turn"] == "v2"
    assert report["config"]["whole_turn"] == "v2"
    assert report["config"]["whole_turn_fingerprint"] == S.whole_turn_fingerprint("v2")
    first, second = report["transcript"]
    assert first["whole_turn"]["rule"] == "v2" and first["whole_turn"]["whole"]
    assert second["whole_turn"]["routes"] == [ASK]
    assert "a task read whole (A41 v2)" in text


def test_chat_the_bare_flag_is_still_v1_and_off_is_off(chat):
    report, text, given = chat("--whole-turn", name="v1")
    assert given["whole_turn"] is True and report["config"]["whole_turn"] is True
    assert report["config"]["whole_turn_fingerprint"] == S.whole_turn_fingerprint("v1")
    assert "a task read whole (A41 v1)" in text
    _, _, given_v1 = chat("--whole-turn", "v1", name="v1-named")
    assert given_v1 == given
    report_off, text_off, given_off = chat("--whole-turn", "v2", "--no-whole-turn", name="off")
    assert "whole_turn" not in given_off and "whole_turn" not in json.dumps(report_off) and "A41" not in text_off


def test_bench_v2_changes_only_the_arms_that_read_whole():
    v2 = P.arm_specs("v2")
    assert P.arm_specs("v1") is P.ARM_SPECS
    assert {a: v2[a].whole_turn for a in P.ARMS} == {
        P.BASE: False, P.TODAY: False, P.V2: "v2", P.THINK: "v2", P.MUTANT: "v2", P.PLAIN: "v2", P.BUDGETED: "v2"}
    assert all({**asdict(v2[a]), "whole_turn": None} == {**asdict(P.ARM_SPECS[a]), "whole_turn": None} for a in P.ARMS)
    with pytest.raises(ValueError):
        P.arm_specs("v4")


def test_bench_arm_settings_set_the_rule_read_it_back_and_put_it_back():
    mind = stub_mind(whole_turn=True)
    v2 = P.arm_specs("v2")
    assert P.effective_settings(mind, v2[P.V2])["whole_turn"] == "v2"
    assert P.effective_settings(mind, P.ARM_SPECS[P.V2])["whole_turn"] is True
    assert P.effective_settings(mind, v2[P.TODAY])["whole_turn"] is False
    assert mind.whole_turn is True and mind.whole_turn_rule == "v1"
    with P.arm_settings(mind, v2[P.V2]):
        got = P.product_turn(mind, "im vegetarian can u suggest a quick dinner", stream=v2[P.V2].stream)
    assert got["routes"] == [TELL, CHAT] and mind.whole_turn_rule == "v1"


def test_bench_a_resume_across_rules_is_refused_and_a_merge_lists_the_arm(tmp_path):
    def run(specs):
        return {"arm_settings": {arm: {"spec": asdict(spec)} for arm, spec in specs.items() if arm in (P.TODAY, P.V2)}}

    assert P.resume_problems(run(P.ARM_SPECS), run(P.arm_specs("v2"))) == [f"{P.V2}: the arm's settings changed"]
    assert P.resume_problems(run(P.arm_specs("v2")), run(P.arm_specs("v2"))) == []

    def write(name: str, specs) -> str:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"results": {P.V2: {}, P.TODAY: {}},
                                    "arm_settings": {a: {"spec": asdict(specs[a])} for a in (P.V2, P.TODAY)}}))
        return str(path)

    merged = P.score_runs([write("v1", P.ARM_SPECS), write("v2", P.arm_specs("v2"))], n_boot=10, seed=0)
    assert [r["whole_turn"][P.V2] for r in merged["runs"]] == [True, "v2"] and merged["whole_turn_mixed"] == [P.V2]
