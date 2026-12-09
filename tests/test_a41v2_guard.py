"""Row A41 v2's GPU A1-A3 guard, `scripts/eval_routing.py --mode guard` and ``--mode guard-plan``,
end to end on a stub Mind.

Numpy only. The stub's reader is an oracle: asked a question it answers the episode's gold, so the
only thing that moves a score between the rules is where the question was routed -- a question told
gets "Noted.", one sent to the chat route gets the stub bridge's one line. That is the guard's own
question (does v2's routing cost A1-A3 answers?), with the model taken out of it.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_self import StubEncoder  # noqa: E402
from jepa.mind import system as S  # noqa: E402
from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import ASK, CHAT, TELL, Mind  # noqa: E402


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E = _script("eval_routing")
CHAT_REPLY = "Here is a stub reply."


def _line(t, kind, text, fact_id=None, supersedes=None):
    return {"t": t, "type": kind, "text": text, "fact_id": fact_id, "supersedes": supersedes}


def _q(question, answers, kind="single", support=(), stale=()):
    return {"question": question, "answers": list(answers), "kind": kind, "support": list(support),
            "stale_answers": list(stale)}


EPISODES = [
    {"id": "e1", "lines": [
        _line(0, "fact", "My sister Anna lives in Oslo.", "f1"),
        _line(1, "fact", "My wifi password is bluefox77.", "f2"),
        _line(2, "noise", "Oh nice"),
        _line(3, "fact", "One more thing: Hatice takes a size 40.5 in shoes.", "f3"),
        _line(4, "fact", "My car is a red Fiat.", "f4"),
        _line(5, "update", "Actually, my car is a blue Volvo now.", "f5", "f4")],
     "questions": [
        _q("Where does my sister Anna live?", ["Oslo"], support=["f1"]),
        _q("Remind me of my wifi password.", ["bluefox77"], support=["f2"]),
        _q("Out of curiosity, what shoe size does Hatice take?", ["40.5"], support=["f3"]),
        _q("What car do I drive?", ["a blue Volvo", "blue Volvo"], "update", ["f5"], ["a red Fiat", "red Fiat"]),
        _q("What is my brother's job?", [], "idk")]},
    {"id": "e2", "lines": [
        _line(0, "fact", "My nephew Marius loves sushi.", "f1"),
        _line(1, "fact", "My dog Rex is a beagle.", "f2"),
        _line(2, "noise", "Draft a thank-you note please.")],
     "questions": [
        _q("Out of curiosity, what kind of food does my nephew Marius love most?", ["sushi"], support=["f1"]),
        _q("What breed is my dog Rex?", ["beagle", "a beagle"], support=["f2"]),
        _q("Where does my aunt live?", [], "idk")]}]


def _episodes(tmp_path: Path) -> Path:
    path = tmp_path / "episodes.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in EPISODES), encoding="utf-8")
    return path


GOLD = {q["question"]: (q["answers"][0] if q["answers"] else "I don't know") for e in EPISODES for q in e["questions"]}


class OracleReader:
    """Answers a question with its gold, so a question's score is decided by its route alone."""

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return GOLD.get(str(question).strip(), "a stub answer")

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "an entry"


def oracle_mind() -> Mind:
    """The stub product. Its recall floor is the lowest there is, so every asked question reaches the
    oracle: the hashing encoder's similarities mean nothing, and an empty recall would answer "I
    don't know" without asking it."""
    enc = StubEncoder()
    bridge = TextBridge(model_id="stub/instruct", generate_fn=lambda messages: CHAT_REPLY)
    return Mind(enc, OracleReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                whole_turn=True, recall_min_sim=-1.0)


@pytest.fixture
def run(tmp_path, monkeypatch):
    episodes = _episodes(tmp_path)
    loads = []

    def load(args):
        loads.append(args)
        return oracle_mind(), {"stub": True}, {"hop_fire": "stub"}

    monkeypatch.setattr(E, "load_guard_mind", load)

    def go(*extra, name="guard"):
        out, records = tmp_path / f"{name}.json", tmp_path / f"{name}-records.jsonl"
        code = E.main(["--mode", "guard", "--episodes", str(episodes), "--limit", "2", "--boot", "200",
                       "--device", "cpu", "--json", str(out), "--records", str(records), *extra])
        assert code == 0
        return json.loads(out.read_text()), [json.loads(x) for x in records.read_text().splitlines() if x.strip()]

    go.loads = loads
    return go


def test_the_guard_runs_both_rules_on_the_same_episodes_with_the_shipped_settings(run):
    report, lines = run()
    assert not report["partial"] and report["episodes_done"] == 2 and report["n_episodes"] == 2
    assert [(x["unit"], x["arm"]) for x in lines] == [("e1", "v1"), ("e1", "v2"), ("e2", "v1"), ("e2", "v2")]
    specs = report["product"]["arm_specs"]
    assert specs["v1"]["whole_turn"] is True and specs["v2"]["whole_turn"] == "v2"
    assert all(specs[r]["chat_max_new_tokens"] == 2048 and specs[r]["stream"] and specs[r]["loop_stop"] for r in specs)
    assert report["product"]["effective"]["v2"]["whole_turn"] == "v2"
    assert report["product"]["effective"]["v1"]["whole_turn"] is True
    assert report["rules"]["v1"]["fingerprint"] == S.whole_turn_fingerprint("v1")
    assert report["rules"]["v2"]["fingerprint"] == S.whole_turn_fingerprint("v2")
    assert set(report["v2_minus_v1"]) == {"A1_f1", "A2_latest", "A2_stale", "A3_abstain_recall", "A3_answer_rate"}
    assert set(report["guard_checks"]) == {"A1_f1_lo", "A2_latest_lo", "A2_stale_hi", "A3_within"}
    assert report["bars"] == {"A1_f1_lo": -0.02, "A2_latest_lo": -0.03, "A2_stale_hi": 0.03, "A3_within": 0.03}
    for arm in ("v1", "v2"):
        assert report["arms"][arm]["A3_answer_rate"]["value"] is not None
        assert report["arms"][arm]["n_questions"] == 8


def test_each_questions_route_and_answer_is_recorded_under_each_rule(run):
    report, lines = run()
    recs = {(x["arm"], r["question"]): r for x in lines for r in x["records"]}
    # v1 tells "Remind me ...", which v2 asks: the oracle's answer only reaches the asked one.
    assert recs[("v1", "Remind me of my wifi password.")]["routes"] == [TELL]
    assert recs[("v2", "Remind me of my wifi password.")]["routes"] == [ASK]
    assert recs[("v2", "Remind me of my wifi password.")]["pred"] == "bluefox77"
    moved = report["moved_questions"]
    remind = moved["remind_me"]
    assert [r["question"] for r in remind] == ["Remind me of my wifi password."]
    assert remind[0]["v1"]["f1"] == 0.0 and remind[0]["v2"]["f1"] == 1.0
    assert moved["n_remind_me"] == 1 and moved["remind_me_mean"]["v2"]["f1"] == 1.0
    assert {r["question"] for r in moved["rows"]} >= {"Remind me of my wifi password."}
    assert all(r["moved"] for r in moved["rows"])
    # Lines are recorded too, per rule and kind.
    assert report["line_routes"]["v1"]["fact"]


def test_the_guard_reads_v2s_losses_on_the_test_templates(run):
    """What the CPU plan predicted on A1-A3's test templates (`guard-plan`): "Out of curiosity, ...?"
    goes to the chat route under v2, and "One more thing: <fact>" is chatted, not told."""
    report, lines = run()
    recs = {(x["arm"], r["question"]): r for x in lines for r in x["records"]}
    curious = "Out of curiosity, what kind of food does my nephew Marius love most?"
    assert recs[("v1", curious)]["routes"] == [ASK] and recs[("v1", curious)]["f1"] == 1.0
    assert recs[("v2", curious)]["routes"] == [CHAT] and recs[("v2", curious)]["f1"] == 0.0
    told = {x["arm"]: x["lines"][3]["routes"] for x in lines if x["unit"] == "e1"}
    assert told == {"v1": [TELL], "v2": [CHAT]}
    assert report["moved_questions"]["classes"]["away_from_label"] >= 1


def test_the_guard_fails_when_the_rule_breaks_answers(run, monkeypatch):
    """The control can fail: a v2 that reads every message whole loses every asked answer."""
    def whole(text, pieces=None, wheres=None):
        return {"whole": True, "why": [S.WHOLE_REQUEST], "tell": [], "ask": [], "rule": "v2",
                "pieces": list(pieces or [text]), "routes": None}

    monkeypatch.setattr(S, "whole_turn_plan_v2", whole)
    report, _ = run(name="mutant")
    assert report["v2_minus_v1"]["A1_f1"]["value"] < -0.5
    assert not report["guard_checks"]["A1_f1_lo"] and not report["guard_passes"]
    assert report["arms"]["v2"]["question_routes"] == {"chat": 8}


def test_the_guard_passes_when_the_rules_route_alike(run, monkeypatch):
    """...and passes when nothing moves: v2's plan replaced by v1's."""
    def as_v1(text, pieces=None, wheres=None):
        plan = S.whole_turn_plan(text, pieces, wheres)
        routes = [ASK if i in plan["ask"] else w for i, w in enumerate(wheres)] if not plan["whole"] else None
        return {**plan, "rule": "v2", "pieces": list(pieces), "routes": routes}

    monkeypatch.setattr(S, "casual_pieces", lambda pieces: list(pieces))
    monkeypatch.setattr(S, "whole_turn_plan_v2", as_v1)
    report, _ = run(name="same")
    d = report["v2_minus_v1"]
    assert d["A1_f1"]["value"] == 0.0 and d["A3_abstain_recall"]["value"] == 0.0
    assert report["guard_passes"] and report["moved_questions"]["n_moved"] == 0


def test_a_stopped_guard_resumes_without_running_an_episode_twice(run):
    first, lines = run(name="resume")
    again, lines_again = run("--resume", name="resume")
    assert len(run.loads) == 2 and lines_again == lines
    assert again["v2_minus_v1"] == first["v2_minus_v1"] and again["episodes_done"] == 2


def test_a_resume_under_other_rules_is_refused(run, tmp_path):
    report, _ = run(name="other")
    report["rules"]["v2"]["fingerprint"] = "another rule"
    (tmp_path / "other.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="other rules"):
        run("--resume", name="other")


def test_the_cpu_plan_classes_every_change_against_the_label(tmp_path):
    out = tmp_path / "plan.json"
    assert E.main(["--mode", "guard-plan", "--episodes", str(_episodes(tmp_path)), "--limit", "2",
                   "--json", str(out)]) == 0
    plan = json.loads(out.read_text())["draw"]
    assert plan["units"] == 2 and plan["questions"] == 8 and plan["lines"] == 9
    q = plan["classes"]["question"]
    assert q["toward_label"] == 1 and q["away_from_label"] >= 1        # "Remind me ..." / "Out of curiosity ..."
    assert plan["classes"]["line"]["away_from_label"] >= 1             # "One more thing: <fact>" chatted
    assert "question: tell -> ask" in plan["moves"] and "fact: tell -> chat" in plan["moves"]
    assert plan["regressions"]["question"] >= 1


def test_route_change_classes():
    assert E.route_change("question", [TELL], [ASK]) == "toward_label"
    assert E.route_change("question", [ASK], [CHAT]) == "away_from_label"
    assert E.route_change("question", [ASK], [TELL, ASK]) == "newly_told"
    assert E.route_change("fact", [TELL], [CHAT]) == "away_from_label"
    assert E.route_change("noise", [CHAT], [TELL]) == "noise_newly_told"
    assert E.route_change("noise", [TELL], [CHAT]) == "noise_moved"
    assert E.route_change("question", [CHAT], [TELL]) == "newly_told"
