"""Row A45 v2's gated offer on `system.Mind.turn_detail` (`docs/plan/endgame.md`, "A45 v2, pre-registered 2026-10-05"):
a message the gate does not take is the shipped tool-less turn, byte for byte; one it takes is answered on the chat
route whole with the tools offered and the call's opening prefilled.

On the stub product (no model): the shipped line's switches that move a prompt -- A41 v1.2's routing, A38 step 9's bare
impersonal task turns, A43 v2's continuation of a told turn, the self store -- a thinking bridge over a function that
records every message list it is handed, and row A45 v2's box with a gate that fires on the texts a test names. A stub
has no logits, so the prefill is read where the chat call takes it (``take_prefill``).

What each test would catch:
* a turn the gate does not take asked otherwise than the tool-less line asks it -- a task turn keeping its system
  message, tools offered, a route, a write or a reply that moved (the mutant: the same box ungated, which offers its
  tools on every chat turn as A45 v1 did, fails the identity at once);
* a taken message left on the tell route, asked without tools, or not prefilled; the box not back on the Mind after a
  turn, a raised one included;
* a message the self route claims taken; the oracle's turn not taken with its gold call;
* a gated box beside clarify, which was never measured.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_self import StubEncoder, StubReader  # noqa: E402

from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import ASK, CHAT, NO_SYSTEM_IMPERSONAL, TELL, WHOLE_TOOL_HEAD, Mind  # noqa: E402
from jepa.mind.tools import ParsedCall, ToolProtocol  # noqa: E402

REPLY = "Sure, here it is."
GATED = dict(fixes=True, v2=True, gated=True)


class FiresOn:
    """A gate that fires on the messages it is given, and records every message it read."""

    def __init__(self, *texts: str, cut: float = 0.5) -> None:
        self.texts, self.cut, self.read = set(texts), cut, []

    def score(self, bridge, text: str) -> float:
        self.read.append(text)
        return 1.0 if text in self.texts else 0.0


def product(*, protocol=None, gate=None, self_memory: bool = True):
    """The stub product on the shipped line's switches, with a box of ``protocol`` (none: the tool-less line)."""
    seen: list = []

    def generate(messages):
        seen.append(json.dumps(messages, sort_keys=True))
        return f"<think>\nok\n</think>\n\n{REPLY}"

    bridge = TextBridge(model_id="fake/instruct", generate_fn=generate)
    bridge.think = True
    enc = StubEncoder()
    mind = Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                whole_turn="v1.2", answer_tells="v2", self_memory=self_memory, no_system_on_tasks=NO_SYSTEM_IMPERSONAL)
    prefills: list = []
    if protocol is not None:
        box = mind.attach_tools(k=4, protocol=ToolProtocol(**protocol))
        box.head = gate

        def take() -> bool:
            prefills.append(box.prefill)
            box.prefill = False
            return False

        box.take_prefill = take
    return mind, seen, prefills


# Every kind of turn the shipped line routes: tasks (impersonal, so asked bare; about the user, so not), a request,
# conversation, a question about the user (ask), statements (tell, then A43 v2's continuation), a mixed message, a
# question about what the assistant said (the self route) and a word problem.
TURNS = ["Write a Python function that reverses a string.",
         "I live in Oslo and my sister Maren lives in Bergen.",
         "Where does my sister live?",
         "hello there!",
         "Write a two-line poem about my sister.",
         "Can you explain how tides work?",
         "My boiler engineer comes on Thursday. What should I ask him?",
         "What was the function you wrote called?",
         "A shop sells pens at 3 for $2. How much do 12 pens cost?",
         "thanks, that's all"]


def run(mind, turns) -> list[dict]:
    history: list = []
    out = []
    for text in turns:
        reply, answers, routes = mind.turn_detail(text, history=list(history), assistant=True)
        turn = {k: v for k, v in mind.last_turn.items() if k not in ("tool_head", "ids_from")}
        out.append({"text": text, "reply": reply, "routes": list(routes), "last_turn": json.dumps(turn, sort_keys=True,
                                                                                                 default=str)})
        if any(r != TELL for r in routes):
            history.append((text, reply))
    return out


def test_a_turn_the_gate_does_not_take_is_the_tool_less_line_byte_for_byte():
    base, base_seen, _ = product()
    gated, seen, prefills = product(protocol=GATED, gate=FiresOn())
    want, got = run(base, TURNS), run(gated, TURNS)
    assert got == want
    assert seen == base_seen, "a message list handed to the model moved"
    assert base.bridge.n_no_system > 0, "no task turn went bare: the identity proves nothing about step 9's path"
    assert gated.bridge.n_no_system == base.bridge.n_no_system and prefills == []
    assert {r for t in want for r in t["routes"]} >= {TELL, ASK, CHAT}, "the turns do not cover every route"
    assert gated.tools is not None and gated.tools.head.read == TURNS, "the gate did not read every message, or the box is gone"
    assert gated.tools.n_calls == 0 and all(not e for e in gated.tools.events)
    # The memory is the same too.
    assert base.memory.stats()["n_observed"] == gated.memory.stats()["n_observed"] > 0
    # The mutant: the same box ungated, offered on every chat turn as A45 v1 offered it, keeps a task turn's system
    # message (step 9's setting is not read beside it) and so differs.
    ungated, seen_m, _ = product(protocol=dict(fixes=True, v2=True))
    run(ungated, TURNS)
    assert seen_m != base_seen and ungated.bridge.n_no_system == 0


def test_a_taken_message_goes_to_chat_whole_with_the_tools_and_the_prefill():
    jot = "The boiler engineer comes Thursday at 8, so jot that down."
    base, _, _ = product()
    assert run(base, [jot])[0]["routes"] == [TELL, CHAT], "v1.2 tells it, then A43 v2 continues"
    mind, seen, prefills = product(protocol=GATED, gate=FiresOn(jot))
    (got,) = run(mind, [jot])
    assert got["routes"] == [CHAT] and got["reply"] == REPLY and mind.last_turn["writes"] == []
    assert mind.last_turn["whole_turn"]["why"] == [WHOLE_TOOL_HEAD]
    head = mind.last_turn["tool_head"]
    assert (head["fired"], head["taken"], head["claimed"]) == (True, True, False)
    assert prefills == [True] and mind.tools.prefill is False
    # Asked with the box: its loop ran (one event), the chat system message kept (tools need one).
    assert len(mind.tools.events) == 1 and json.loads(seen[-1])[0]["role"] == "system"
    assert mind.bridge.n_no_system == 0


def test_a_task_the_gate_takes_keeps_its_system_message_and_one_it_does_not_goes_bare():
    task = "Write a Python function that reverses a string."
    mind, seen, prefills = product(protocol=GATED, gate=FiresOn(task))
    run(mind, [task])
    assert json.loads(seen[-1])[0]["role"] == "system" and prefills == [True]
    mind, seen, prefills = product(protocol=GATED, gate=FiresOn())
    run(mind, [task])
    assert json.loads(seen[-1])[0]["role"] == "user" and mind.bridge.n_no_system == 1 and prefills == []
    assert mind.last_turn["task_turn"] and mind.last_turn["about_user"] is False


def test_the_box_is_back_on_the_mind_whatever_the_turn_did():
    mind, _, _ = product(protocol=GATED, gate=FiresOn())
    box = mind.tools

    def boom(*a, **kw):
        assert mind.tools is None, "the not-taken path ran with the box attached"
        raise RuntimeError("boom")

    mind._routed_turn = boom
    with pytest.raises(RuntimeError, match="boom"):
        mind.turn_detail("hello there!", history=[], assistant=True)
    assert mind.tools is box


def test_a_message_the_self_route_claims_is_never_taken():
    claimed = "I swam today. What was the poem you wrote me about?"
    base, _, _ = product()
    want = run(base, [claimed])[0]
    mind, _, prefills = product(protocol=GATED, gate=FiresOn(claimed))
    got = run(mind, [claimed])[0]
    assert got == want and ASK in got["routes"]
    assert mind.last_turn["tool_head"]["fired"] and mind.last_turn["tool_head"]["claimed"] is True
    assert mind.last_turn["tool_head"]["taken"] is False and prefills == []


def test_the_oracle_s_turn_is_taken_with_its_gold_call_and_others_are_the_line_s():
    mind, seen, prefills = product(protocol=GATED, gate=None)
    mind.tools.route_next = True
    mind.tools.inject = ParsedCall(name="today", arguments={}, raw="(injected)")
    (got,) = run(mind, ["What's today's date, and what's on?"])
    assert got["routes"][-1] == CHAT and mind.last_turn["tool_head"]["forced"] and mind.tools.inject is None
    assert prefills == [False], "an oracle turn was prefilled"
    # The oracle's box with no gold call to inject (a turn needing no tool) is the line's turn.
    oracle, seen, _ = product(protocol=GATED, gate=None)
    base, base_seen, _ = product()
    assert run(oracle, TURNS) == run(base, TURNS) and seen == base_seen, "a turn with no oracle call moved"


def test_a_gated_box_beside_clarify_is_refused():
    enc = StubEncoder()
    bridge = TextBridge(model_id="fake/instruct", generate_fn=lambda m: "ok")
    mind = Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge, clarify=True)
    with pytest.raises(ValueError, match="clarify"):
        mind.attach_tools(protocol=ToolProtocol(**GATED))
    mind.attach_tools(protocol=ToolProtocol(fixes=True, v2=True))   # ungated, as A45 v1's boxes were
