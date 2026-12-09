"""Row A41 v1.3 (row A62): the recall-probe route for memory questions.

v1.3 is the pure, fingerprintable half of A62 (`whole_turn_plan_v13` in `src/jepa/mind/system.py`). It calls v1.2's
plan and adds two markers -- ``probe`` and ``deixis`` -- without moving any route, so v1, v1.1, v1.2, v2 and v3 are
byte for byte what they were (their fingerprints are pinned here too). The marking is deliberately permissive: a
general-knowledge question is marked the same as a memory question, because the text cannot tell them apart (A62's
grounding, 2026-10-25). The Mind's `_recall_probe_hit` (part B, tested with the encoder on the laptop) is the
discriminator; this file covers only the pure gate.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_self import StubEncoder  # noqa: E402
from jepa.mind import system as S  # noqa: E402
from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.system import Mind  # noqa: E402

REPLY = "Here is a reply."


class _Reader:
    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return "a span"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "an entry"


def _make_mind(**kw) -> Mind:
    enc = StubEncoder()
    memory = LatentMemory(enc.d_key, config=MemoryConfig(worth_reject=0.5), encoder_id=enc.encoder_id)
    return Mind(enc, _Reader(), memory, bridge=TextBridge(model_id="fake/instruct", generate_fn=lambda m: REPLY), **kw)


def _routes(mind: Mind, text: str) -> list[str]:
    mind.reset_memory()
    _reply, _answers, routes = mind.turn_detail(text, assistant=True)
    return routes

# The five rules measured before v1.3, pinned so v1.3 moving the tuple does not move any earlier fingerprint.
FROZEN = {
    "v1": "0e56b35a2d353c824d7006fd15f17cbde1aeb17696fb0e8ec7bf19bb3f5483f3",
    "v2": "75578f0977caca1b2105548bd35ff465b61e5a1242b9f3c47ea618ec75e99a69",
    "v1.1": "dbac927c9625",   # prefix-checked below; the full value is pinned in test_whole_turn_v11/_v12
    "v1.2": "d5d35aff95ea24d36b5ebe20a22d56e27dccbbcf8101bb3fd9ee46a88bec9c44",
}
# v1.3 as handed over for A62: a change to it is a new rule and needs its own dev/test pass.
FROZEN_V13 = "cbbee2db5272b2fd2432483be1f886c59b1fe9c718b4dfaca9ffa981d1596c35"


def test_v13_is_the_last_rule_and_known():
    assert S.WHOLE_TURN_V13 == "v1.3"
    assert S.WHOLE_TURN_RULES == ("v1", "v2", "v3", "v1.1", "v1.2", "v1.3", "v1.4")    # v1.4 (decision 63) after it
    assert S.whole_turn_rule("v1.3") == "v1.3"


def test_v13_has_its_own_fingerprint_and_the_earlier_ones_are_unchanged():
    assert S.whole_turn_fingerprint("v1") == FROZEN["v1"]
    assert S.whole_turn_fingerprint("v2") == FROZEN["v2"]
    assert S.whole_turn_fingerprint("v1.1").startswith(FROZEN["v1.1"])
    assert S.whole_turn_fingerprint("v1.2") == FROZEN["v1.2"]
    v13 = S.whole_turn_fingerprint("v1.3")
    assert v13 == FROZEN_V13
    assert v13 not in {S.whole_turn_fingerprint(r) for r in ("v1", "v2", "v3", "v1.1", "v1.2")}


def test_v13_moves_no_route_it_only_marks():
    # On every message, v1.3's whole/why/tell/ask equal v1.2's -- the pure gate changes no routing.
    for text in ("hello there", "Add 2 and 3.", "What's Bastiaan's mum's first name?",
                 "My name is Sam. What is yours?", "I live in Leeds. Where's the nearest depot?",
                 "Show me how to sort a list in Python."):
        v12 = S.whole_turn_plan_v12(text)
        v13 = S.whole_turn_plan_v13(text)
        assert {k: v13[k] for k in ("whole", "why", "tell", "ask")} == {k: v12[k] for k in ("whole", "why", "tell", "ask")}
        assert v13["rule"] == "v1.3" and "probe" in v13 and "deixis" in v13


def test_the_probe_marks_chat_routed_memory_questions_not_first_person_or_requests():
    # A chat-routed question that is not first-person and does not refer back is marked (the memory could rescue it).
    assert S.whole_turn_plan_v13("What's Bastiaan's mum's first name?")["probe"] == [0]
    assert S.whole_turn_plan_v13("Who teaches Tolulope the piano?")["probe"] == [0]
    # The gate is permissive on purpose: a general-knowledge question is marked the same -- text cannot tell them
    # apart; the Mind's recall probe is what will decline it (no told entry). This documents the design, not a bug.
    assert S.whole_turn_plan_v13("What is the capital of France?")["probe"] == [0]
    # A first-person question already goes to ask (`about_the_user`), so it is NOT a chat-routed candidate.
    assert S.whole_turn_plan_v13("What's the date of my guild exam again?")["probe"] == []
    # A request goes to chat by `is_request`, not as a detected question, so it is not marked.
    assert S.whole_turn_plan_v13("Tell me my dentist's name.")["probe"] == []


def test_deixis_is_a_subset_of_probe():
    # "again" with no first person: the back-reference tell is recorded, and only within probe.
    p = S.whole_turn_plan_v13("What was that supplier's name again?")
    assert set(p["deixis"]) <= set(p["probe"])
    # A first-person deictic question is not a probe candidate, so deixis stays empty even with the tell present.
    assert S.whole_turn_plan_v13("What's the date of my guild exam again?")["deixis"] == []


def test_v13_promotes_a_probed_question_to_ask_only_when_the_recall_fires(monkeypatch):
    # The gate marks this chat-routed memory question; the Mind promotes it only when the memory actually holds
    # something for it (`_recall_probe_hit`). On an empty store the probe cannot fire, so it stays on the chat route.
    q = "What's Bastiaan's mum's first name?"
    assert S.whole_turn_plan_v13(q)["probe"] == [0]
    mind = _make_mind(whole_turn="v1.3")
    assert _routes(mind, q) == ["chat"]
    # Force the probe to hit: the marked piece is promoted to the ask route. (This tests the reroute plumbing;
    # the real recall discrimination is the laptop dev run.)
    monkeypatch.setattr(mind, "_recall_probe_hit", lambda question: True)
    assert _routes(mind, q) == ["ask"]


def test_v13_does_not_move_a_question_v12_leaves_on_chat_when_the_probe_misses():
    # A general-knowledge question is marked by the gate too, but with nothing told the probe misses, so v1.3 routes
    # it exactly as v1.2 would -- the memory, not the text, is the discriminator. Hard guard against A1-A3 regression.
    mind13, mind12 = _make_mind(whole_turn="v1.3"), _make_mind(whole_turn="v1.2")
    for q in ("What is the capital of France?", "what time is it in tokyo rn", "Who wrote 1984?"):
        assert _routes(mind13, q) == _routes(mind12, q)
