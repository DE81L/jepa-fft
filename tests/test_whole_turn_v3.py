"""Row A41 v3, v2's casual reading without its A1-A3 regressions (`Mind(whole_turn="v3")`,
`system.whole_turn_plan_v3`), its evaluation (`scripts/eval_routing.py --rule v3`, ``--mode guard-plan
--rule v3``, ``--mode guard --rule v3``) and its wiring (`scripts/chat.py --whole-turn v3`,
`scripts/bench_product.py --whole-turn v3`).

Every sentence here is written for this file. Each fixed reading is checked with its mutant: v2, the
rule it fixes, gets the same sentence wrong. Numpy only; the Mind is the stub of the v2 tests.
"""
from __future__ import annotations

import importlib.util
import json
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
    return mind.turn_detail(text, assistant=True)


def stored(mind: Mind) -> list[str]:
    return [w["sentence"] for w in mind.last_turn["writes"] if w["action"] != S.REJECTED]


def routes(text: str, rule: str) -> list[str]:
    return E.plan_routes(text, rule)


# ----- the selector and the fingerprints -------------------------------------------------------

FROZEN_V1 = "0e56b35a2d353c824d7006fd15f17cbde1aeb17696fb0e8ec7bf19bb3f5483f3"
FROZEN_V2 = "75578f0977caca1b2105548bd35ff465b61e5a1242b9f3c47ea618ec75e99a69"


def test_v3_is_a_rule_of_its_own_and_off_by_default():
    # Rules added after v3 (row A41 v1.1) join the tuple after it.
    assert S.WHOLE_TURN_RULES[:3] == ("v1", "v2", "v3") and S.whole_turn_rule("v3") == S.WHOLE_TURN_V3 == "v3"
    assert S.whole_turn_rule(True) == "v1" and S.whole_turn_rule(False) is None
    with pytest.raises(ValueError, match="whole_turn"):
        S.whole_turn_rule("v4")
    on = make_mind(whole_turn="v3")
    assert on.whole_turn is True and on.whole_turn_rule == "v3"
    off = make_mind()
    assert off.whole_turn is False and off.whole_turn_rule == "v1"
    turn(off, "Out of curiosity, what breed is my aunt's new puppy?")
    assert "whole_turn" not in off.last_turn


def test_v1_and_v2_fingerprints_are_the_measured_ones_and_v3_has_its_own():
    assert S.whole_turn_fingerprint("v1") == FROZEN_V1 and S.whole_turn_fingerprint("v2") == FROZEN_V2
    v3 = S.whole_turn_fingerprint("v3")
    assert len(v3) == 64 and v3 == S.whole_turn_fingerprint("v3") and v3 not in (FROZEN_V1, FROZEN_V2)


def test_a_rule_joining_the_selector_does_not_move_v2s_fingerprint(monkeypatch):
    """The selector's tuple is assigned in v2's hashed section; a rule added after v2 must not move v2.
    Mutant: the same tuple change, read in full, would."""
    monkeypatch.setattr(S, "WHOLE_TURN_RULES", S.WHOLE_TURN_RULES + ("v9",))
    assert S.whole_turn_fingerprint("v2") == FROZEN_V2
    parts = S._section_parts(S._V2_SECTION)
    assert parts["values"]["WHOLE_TURN_RULES"] == ("v1", "v2")


@pytest.mark.parametrize("attr", ["_POINT_WORDS", "_POINTERS_V3", "_NOT_A_NAME"])
def test_the_v3_fingerprint_moves_with_v3_and_v1_v2_do_not(monkeypatch, attr):
    first = S.whole_turn_fingerprint("v3")
    monkeypatch.setattr(S, attr, getattr(S, attr) | {"frobnicate"})
    assert S.whole_turn_fingerprint("v3") != first
    assert S.whole_turn_fingerprint("v1") == FROZEN_V1 and S.whole_turn_fingerprint("v2") == FROZEN_V2


def test_the_v3_fingerprint_moves_with_a_v2_list_it_calls(monkeypatch):
    first = S.whole_turn_fingerprint("v3")
    monkeypatch.setattr(S, "CASUAL_FILLERS", S.CASUAL_FILLERS | {"frobnicate"})
    assert S.whole_turn_fingerprint("v3") != first


# ----- 1. a discourse opener does not change what the message is -------------------------------

OPENER_QUESTIONS = [
    "Out of curiosity, what breed is my aunt's new puppy?",
    "Just wondering, when is my landlord's daughter getting married?",
    "Not to be nosy, but which gym does my brother-in-law use?",
    "Speaking of which, do you remember my godson's middle name?",
    "Silly question, but where did my flatmate Priya grow up?",
    "Hey Marta, which street does my piano teacher live on?",
    "Out of interest, on a work trip, what does my manager usually order?",
    # A frame asking whether it knows is an opener of the same kind.
    "Any idea where my stepfather keeps the spare key?",
    "Would you happen to know when my niece's recital is?",
    "Do you know if my uncle Desmond still drives?"]


@pytest.mark.parametrize("text", OPENER_QUESTIONS)
def test_a_question_about_the_user_after_an_opener_stays_ask(text):
    assert routes(text, "v3") == [ASK] == routes(text, "v1")
    on = make_mind(whole_turn="v3")
    _, _, got = turn(on, text)
    assert got == [ASK] and stored(on) == [] and on.conversed == []
    # The mutant: v2 sends it to the chat route or tells a piece of it.
    assert routes(text, "v2") != [ASK]


OPENER_FACTS = [
    ("One more thing: Sigrun's flat is on the ninth floor.", "One more thing: Sigrun's flat is on the ninth floor."),
    ("Guess what, Tomasz finally bought a canal boat!", "Guess what, Tomasz finally bought a canal boat!"),
    ("Quick one: the gate code at Imogen's building is 4417.", "Quick one: the gate code at Imogen's building is 4417."),
    ("No rush, but Bertrand's new number ends in 552.", "No rush, but Bertrand's new number ends in 552."),
    ("One more thing Rafaela teaches Year 4 now.", "One more thing Rafaela teaches Year 4 now."),
    ("Sorry, Keziah is allergic to sesame, not peanuts.", "Sorry, Keziah is allergic to sesame, not peanuts.")]


@pytest.mark.parametrize("text,fact", OPENER_FACTS)
def test_a_fact_after_a_pleasantry_or_an_opener_stays_tell(text, fact):
    assert routes(text, "v3") == [TELL] == routes(text, "v1")
    on = make_mind(whole_turn="v3")
    _, _, got = turn(on, text)
    assert got == [TELL] and stored(on) == [fact] and on.conversed == []
    # The mutant: v2 reads the opener as a pleasantry and the fact is never stored.
    v2 = make_mind(whole_turn="v2")
    _, _, got_v2 = turn(v2, text)
    assert got_v2 == [CHAT] and stored(v2) == []


@pytest.mark.parametrize("text,want", [
    # Decision 18's own greeting rule is kept: a first word of GREETINGS, nobody in the first person.
    ("Thanks, the parcel arrived.", [CHAT]), ("Hey, the plumber came round.", [CHAT]),
    # A lead with a verb of a request is the message, not an opener.
    ("proofread pls: there going to the cinema tonite and we was late", [CHAT])])
def test_what_is_not_an_opener_reads_as_v2_reads_it(text, want):
    assert routes(text, "v3") == want == routes(text, "v2")


def test_without_opener_never_leaves_a_fragment_or_a_pointer():
    assert S.without_opener("Out of curiosity, what breed is my aunt's new puppy?") == \
        "what breed is my aunt's new puppy?"
    assert S.without_opener("Oh, and also, Lars got a job.") == "Lars got a job."
    assert S.without_opener("Great, thanks!") == "Great, thanks!"                        # one word left
    assert S.without_opener("The wifi password, what is it?") == "The wifi password, what is it?"  # points back
    assert S.without_opener("My sister moved, where does she live?") == "My sister moved, where does she live?"


# ----- 2. a world cue does not take a question about the user's own people and things ----------

@pytest.mark.parametrize("text", [
    "What language is my stepdaughter Noor learning at school?", "What languages does my old roommate speak?",
    "What happened to my neighbour's greenhouse?"])
def test_a_world_cue_about_the_users_own_is_asked(text):
    assert routes(text, "v3") == [ASK]
    assert routes(text, "v2") == [CHAT]          # the mutant: v2's world cue takes it


@pytest.mark.parametrize("text", ["What's the weather like where my cousin lives?",
                                  "What currency do they use in the country my aunt moved to?"])
def test_a_cue_only_a_place_has_still_goes_to_the_chat_route(text):
    assert routes(text, "v3") == [CHAT] == routes(text, "v2")


# ----- 3. a told plan is not a request for advice ------------------------------------------------

@pytest.mark.parametrize("text", [
    "Which date should I put in the calendar for my nephew's christening?",
    "What time should we collect my mother-in-law from the station?",
    "Which room should I head to for my physio appointment?"])
def test_a_question_for_an_attribute_of_someones_thing_put_as_a_plan_is_asked(text):
    assert routes(text, "v3") == [ASK]
    assert routes(text, "v2") == [CHAT]          # the mutant: v2's advice check takes it


@pytest.mark.parametrize("text", ["What name should I give my new kitten?", "Which laptop should I buy for my daughter?",
                                  "What should I cook for my parents tonight?"])
def test_advice_stays_advice(text):
    assert routes(text, "v3") == [CHAT] == routes(text, "v2")


# ----- 5. a tail that points back is not cut off what it points at ------------------------------

@pytest.mark.parametrize("text", [
    "My godfather Mohammed's holiday cottage, where is it?", "My colleague Sterling's leaving do, when is it?",
    "My aunt Winifred's allotment, which one is it?"])
def test_a_pointing_tail_stays_with_its_phrase(text):
    assert S.casual_pieces_v3(S.split_sentences(text)) == [text]
    on = make_mind(whole_turn="v3")
    _, _, got = turn(on, text)
    assert got == [ASK] and stored(on) == []
    # The mutant: v2 cuts it, tells the fragment and asks an empty question.
    v2 = make_mind(whole_turn="v2")
    _, _, got_v2 = turn(v2, text)
    assert got_v2 == [TELL, ASK] and len(stored(v2)) == 1 and stored(v2)[0] in text


def test_a_name_that_looks_like_a_verb_does_not_make_a_clause():
    assert not S._clause_v3("My colleague Ahmed's place") and S._clause_v3("Ahmed moved") \
        and S._clause_v3("My cousin moved")
    assert S._has_verb(S.words("my colleague ahmed's place"))      # v2's reading, which v3 corrects


def test_news_and_a_question_are_still_split():
    text = "My brother Jared moved house, where does he live now?"
    assert S.casual_pieces_v3([text]) == ["My brother Jared moved house", "where does he live now?"]
    assert routes(text, "v3") == [TELL, ASK] == routes(text, "v2")


def test_an_opener_stays_with_the_news_it_opens():
    text = "By the way, my sister moved, where does she live now?"
    assert S.casual_pieces_v3([text]) == ["By the way, my sister moved", "where does she live now?"]


# ----- the turn and the evaluation ---------------------------------------------------------------

def test_v3_reads_its_own_pieces_and_plan_through_the_turn():
    on = make_mind(whole_turn="v3")
    turn(on, "My aunt Winifred's allotment, which one is it?")
    plan = on.last_turn["whole_turn"]
    assert plan["rule"] == "v3" and plan["pieces"] == ["My aunt Winifred's allotment, which one is it?"]
    v2 = make_mind(whole_turn="v2")
    turn(v2, "My aunt Winifred's allotment, which one is it?")
    assert v2.last_turn["whole_turn"]["rule"] == "v2" and len(v2.last_turn["whole_turn"]["pieces"]) == 2


@pytest.mark.parametrize("text", [
    "can u write me a poem about my cat", "If a gallon jar costs $5, calculate the total cost of 10 gallon jars.",
    "Which planet has the most moons?\nA. Earth\nB. Mars\nC. Saturn\nD. Venus\nAnswer with the letter.",
    "my sister lives in oslo, write her a bday poem"])
def test_a_task_still_goes_whole_as_under_v2(text):
    on = make_mind(whole_turn="v3")
    _, _, got = turn(on, text)
    assert on.last_turn["whole_turn"]["whole"] and got[-1] == CHAT and on.conversed == [text.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


DEV_ROWS = [
    {"id": "d1", "cell": "casual_ask", "message": "Out of curiosity, what breed is my aunt's new puppy?", "route": "ask",
     "remember": []},
    {"id": "d2", "cell": "casual_task", "message": "can u write me a haiku about rain", "route": "chat", "remember": []}]
TEST_ROWS = [
    {"id": "t1", "cell": "casual_ask", "message": "Just wondering, when is my landlord's daughter getting married?",
     "route": "ask", "remember": []},
    {"id": "t2", "cell": "casual_tell", "message": "One more thing: Sigrun's flat is on the ninth floor.",
     "route": "tell", "remember": []},
    {"id": "t3", "cell": "casual_fact_plus_request", "message": "my nephew is vegan, can u suggest a birthday cake",
     "route": "chat", "remember": ["my nephew is vegan"]},
    {"id": "t4", "cell": "casual_split", "message": "my cousin moved to york, where does she work now",
     "route": "split", "remember": []}]


@pytest.fixture
def sets(tmp_path, monkeypatch):
    dev, test = tmp_path / "dev.jsonl", tmp_path / "test.jsonl"
    _write(dev, DEV_ROWS)
    _write(test, TEST_ROWS)
    monkeypatch.setattr(E, "a13_identity_v3", lambda limit: {"episodes": 1, "turns": 2, "changed_turns": 0})
    return dev, test, tmp_path / "out.json"


def test_the_v3_check_scores_v3_beside_v2_v1_and_off_with_its_bars(sets):
    dev, test, out = sets
    assert E.main(["--rule", "v3", "--mode", "check", "--dev", str(dev), "--test", str(test), "--json", str(out),
                   "--skip-bench"]) == 0
    report = json.loads(out.read_text())
    t = report["test"]
    assert report["rule"] == {"fingerprint": S.whole_turn_fingerprint("v3"), "v2_fingerprint": FROZEN_V2,
                              "v1_fingerprint": FROZEN_V1, "where": report["rule"]["where"]}
    assert t["ran"] and t["runs"] == 1
    assert all(set(row) == {"n", "system", "v2", "v1", "off", "always_chat"} for row in t["side_by_side"].values())
    assert t["side_by_side"]["pool"]["system"] == 1.0 and t["side_by_side"]["pool"]["v2"] < 1.0
    b = t["bars"]
    assert b["pool_passes"] and b["no_cell_below_v1"] and b["stores_within_v1"] and b["cells_below_v2"] == []
    # The mutant moves: v1's rule fails the casual cells.
    assert b["mutant_fails_route_bar"] and "casual_split" in b["mutant_cells_failing"]
    assert t["paired"]["v1"]["beats_v1"] and t["paired"]["v2"]["pool"]["only_v2"] == 0
    assert t["paired"]["v2"]["pool"]["only_v3"] >= 2           # the opener question and the opener fact
    # A bar that did not run cannot pass: with the benchmark skipped the check does not pass.
    assert report["bars"]["bench_chat_per_task"] is None and report["passes"] is False
    assert all(report["bars"][k] for k in ("route_pool", "no_cell_below_v1", "stores_within_v1"))
    assert "guard-plan --rule v3" in report["bar_2"]


def test_the_v3_bars_fail_when_v3_falls_below_v1(sets, monkeypatch):
    """A control that can fail: v3's plan replaced by one that reads every message whole."""
    dev, test, out = sets

    def whole(text, pieces=None, wheres=None):
        return {"whole": True, "why": [S.WHOLE_REQUEST], "tell": [], "ask": [], "rule": "v3",
                "pieces": list(pieces or [text]), "routes": None}

    monkeypatch.setattr(S, "whole_turn_plan_v3", whole)
    assert E.main(["--rule", "v3", "--mode", "check", "--dev", str(dev), "--test", str(test), "--json", str(out),
                   "--skip-bench"]) == 0
    b = json.loads(out.read_text())["test"]["bars"]
    assert not b["no_cell_below_v1"] and "casual_tell" in b["cells_below_v1"] and not b["pool_passes"]


def test_the_v3_check_is_refused_under_another_rule_and_dev_never_reads_the_held_out_set(sets, monkeypatch):
    dev, test, out = sets
    out.write_text(json.dumps({"rule": {"fingerprint": "an older rule"}, "test": {"ran": True, "runs": 1}}))
    assert E.main(["--rule", "v3", "--mode", "check", "--dev", str(dev), "--test", str(test), "--json", str(out),
                   "--skip-bench"]) == E.EXIT_REFUSED
    seen = []
    load = E.load_set
    monkeypatch.setattr(E, "load_set", lambda path: seen.append(str(path)) or load(path))
    dev_out = out.with_name("dev.json")
    assert E.main(["--rule", "v3", "--mode", "dev", "--dev", str(dev), "--test", str(test), "--json", str(dev_out)]) == 0
    assert seen == [str(dev)] and "test" not in json.loads(dev_out.read_text())


def test_a_fact_newly_told_is_toward_its_label():
    assert E.route_change("fact", [CHAT], [TELL]) == "toward_label"
    assert E.route_change("update", [TELL], [CHAT]) == "away_from_label"
    assert E.route_change("question", [CHAT], [TELL]) == "newly_told"       # a question told is still a loss
    turn_ = lambda routes, reply="r": (reply, tuple(routes), (), ())  # noqa: E731
    got = E.a13_changes([turn_([CHAT])], [turn_([TELL])], [(0, "fact", "fact")])
    assert got["classes"] == {"toward_label": 1} and got["regressions"] == 0


# ----- the A1-A3 guard, its CPU plan and the GPU protocol on a stub ------------------------------

def _line(t, kind, text, fact_id=None, supersedes=None):
    return {"t": t, "type": kind, "text": text, "fact_id": fact_id, "supersedes": supersedes}


def _q(question, answers, kind="single", support=()):
    return {"question": question, "answers": list(answers), "kind": kind, "support": list(support),
            "stale_answers": []}


EPISODES = [
    {"id": "g1", "lines": [
        _line(0, "fact", "My aunt adopted a dachshund called Pretzel.", "f1"),
        _line(1, "fact", "One more thing: Sigrun's flat is on the ninth floor.", "f2"),
        _line(2, "noise", "Haha, fair enough."),
        _line(3, "fact", "My godfather Mohammed's holiday cottage is in Ullapool.", "f3")],
     "questions": [
        _q("Out of curiosity, what breed is my aunt's dog?", ["dachshund", "a dachshund"], support=["f1"]),
        _q("Which floor is Sigrun's flat on?", ["ninth", "the ninth floor"], support=["f2"]),
        _q("My godfather Mohammed's holiday cottage, where is it?", ["Ullapool", "in Ullapool"], support=["f3"]),
        _q("What is my uncle's favourite film?", [], "idk")]}]
GOLD = {q["question"]: (q["answers"][0] if q["answers"] else "I don't know") for e in EPISODES for q in e["questions"]}


class OracleReader:
    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return GOLD.get(str(question).strip(), "a stub answer")

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "an entry"


def _episodes(tmp_path: Path) -> Path:
    path = tmp_path / "episodes.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in EPISODES), encoding="utf-8")
    return path


def test_the_cpu_plan_reads_v1_against_v3_and_v2s_defects_against_v1(tmp_path):
    episodes = _episodes(tmp_path)
    v3_out, v2_out = tmp_path / "v3.json", tmp_path / "v2.json"
    assert E.main(["--mode", "guard-plan", "--rule", "v3", "--episodes", str(episodes), "--limit", "1",
                   "--json", str(v3_out)]) == 0
    v3 = json.loads(v3_out.read_text())
    assert set(v3["rules"]) == {"v1", "v3"} and v3["rules"]["v3"]["fingerprint"] == S.whole_turn_fingerprint("v3")
    assert v3["all"]["facts_away_from_tell"] == 0 and v3["all"]["question_regressions"] == 0
    # The mutant: the same episodes against v2 (the rule without --rule v3).
    assert E.main(["--mode", "guard-plan", "--episodes", str(episodes), "--limit", "1", "--json", str(v2_out)]) == 0
    v2 = json.loads(v2_out.read_text())
    assert set(v2["rules"]) == {"v1", "v2"}
    assert v2["all"]["facts_away_from_tell"] == 1 and v2["all"]["question_regressions"] == 2


def test_the_gpu_guard_runs_v1_against_v3_on_a_stub(tmp_path, monkeypatch):
    def load(args):
        enc = StubEncoder()
        bridge = TextBridge(model_id="stub/instruct", generate_fn=lambda messages: "Here is a stub reply.")
        return Mind(enc, OracleReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                    whole_turn=True, recall_min_sim=-1.0), {"stub": True}, {"hop_fire": "stub"}

    monkeypatch.setattr(E, "load_guard_mind", load)
    out, records = tmp_path / "guard.json", tmp_path / "guard-records.jsonl"
    assert E.main(["--mode", "guard", "--rule", "v3", "--episodes", str(_episodes(tmp_path)), "--limit", "1",
                   "--boot", "200", "--device", "cpu", "--json", str(out), "--records", str(records)]) == 0
    report = json.loads(out.read_text())
    lines = [json.loads(x) for x in records.read_text().splitlines() if x.strip()]
    assert [(x["unit"], x["arm"]) for x in lines] == [("g1", "v1"), ("g1", "v3")]
    assert report["product"]["effective"]["v3"]["whole_turn"] == "v3" and "v3_minus_v1" in report
    recs = {(x["arm"], r["question"]): r for x in lines for r in x["records"]}
    for q in ("Out of curiosity, what breed is my aunt's dog?", "My godfather Mohammed's holiday cottage, where is it?"):
        assert recs[("v3", q)]["routes"] == [ASK] == recs[("v1", q)]["routes"]
    told = {x["arm"]: x["lines"][1]["routes"] for x in lines}
    assert told == {"v1": [TELL], "v3": [TELL]}
    assert report["moved_questions"]["n_moved"] == 0


# ----- the wiring --------------------------------------------------------------------------------

CH = _script("chat")
P = _script("bench_product")


def stub_mind(**kw) -> Mind:
    enc = StubEncoder()
    bridge = TextBridge(model_id="fake/instruct", generate_fn=lambda messages: REPLY)
    return Mind(enc, Reader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge, **kw)


def test_chat_whole_turn_v3_reaches_the_mind_and_is_recorded(tmp_path, monkeypatch):
    torch = SimpleNamespace(get_num_threads=lambda: 1, set_num_threads=lambda n: None,
                            cuda=SimpleNamespace(is_available=lambda: False))
    utils = ModuleType("transformers.utils")
    utils.logging = SimpleNamespace(disable_progress_bar=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
    monkeypatch.setitem(sys.modules, "transformers.utils", utils)
    script = tmp_path / "turns.txt"
    script.write_text("One more thing: Sigrun's flat is on the ninth floor.\n"
                      "Out of curiosity, what breed is my aunt's new puppy?\n", encoding="utf-8")
    given: dict = {}

    def load(cls, checkpoint, **kwargs):
        given.update(kwargs)
        return stub_mind(whole_turn=kwargs.get("whole_turn", False))

    monkeypatch.setattr(Mind, "load", classmethod(load))
    metrics, transcript = tmp_path / "v3.json", tmp_path / "v3.md"
    assert CH.main(["--checkpoint", "stub.pt", "--script", str(script), "--metrics", str(metrics),
                    "--transcript", str(transcript), "--bridge-lm", "fake/instruct", "--quiet",
                    "--whole-turn", "v3"]) == 0
    report = json.loads(metrics.read_text(encoding="utf-8"))
    assert given["whole_turn"] == "v3" and report["config"]["whole_turn"] == "v3"
    assert report["config"]["whole_turn_fingerprint"] == S.whole_turn_fingerprint("v3")
    first, second = report["transcript"]
    assert first["whole_turn"]["rule"] == "v3" and first["whole_turn"]["routes"] == [TELL]
    assert second["whole_turn"]["routes"] == [ASK]
    assert "a task read whole (A41 v3)" in transcript.read_text(encoding="utf-8")


def test_bench_v3_changes_only_the_arms_that_read_whole_and_puts_the_rule_back():
    v3 = P.arm_specs("v3")
    assert {a: v3[a].whole_turn for a in P.ARMS} == {
        P.BASE: False, P.TODAY: False, P.V2: "v3", P.THINK: "v3", P.MUTANT: "v3", P.PLAIN: "v3", P.BUDGETED: "v3"}
    assert all({**asdict(v3[a]), "whole_turn": None} == {**asdict(P.ARM_SPECS[a]), "whole_turn": None} for a in P.ARMS)
    mind = stub_mind(whole_turn=True)
    assert P.effective_settings(mind, v3[P.V2])["whole_turn"] == "v3"
    with P.arm_settings(mind, v3[P.V2]):
        assert mind.whole_turn_rule == "v3"
        got = P.product_turn(mind, "Out of curiosity, what breed is my aunt's new puppy?", stream=v3[P.V2].stream)
    assert got["routes"] == [ASK] and mind.whole_turn_rule == "v1" and mind.whole_turn is True
    assert P.A41_WHAT["v3"] == P.A41_V3_WHAT and P.A41_WHAT["v2"] == P.A41_V2_WHAT


def test_v3_fixes_are_a_pure_function_of_the_text():
    texts = [t for t, _ in OPENER_FACTS] + OPENER_QUESTIONS
    first = [S.whole_turn_plan_v3(t) for t in texts]
    assert first == [S.whole_turn_plan_v3(t) for t in texts]
    assert all(p["rule"] == "v3" for p in first)
