"""Row A45's amendment (2026-10-04, `docs/plan/endgame.md`): the tool-necessity head reads the whole message
before routing, and a message it takes goes to the chat route whole through A41's whole-turn path.

On the stub product (no model): `system.Mind.turn_detail` with A41 v1.2's routing, a thinking bridge over a
function, and row A45's box with a head that fires on the messages a test names. A stub has no logits, so the
prefill is read where the chat call takes it (``take_prefill``) rather than applied.

What each test would catch:
* a fired head that leaves a told message on the tell route, or does not prefill its chat call (the mutant: the
  reroute switched off, `_tool_head_route` returning None, fails the first test);
* a message the self route claims for the self store taken anyway;
* a first-person statement inside a taken message no longer told;
* anything moved with no head, or with a head below its cut: v1.2 routes as today;
* the oracle's turn left where the router sent it;
* ``forget`` leaving out an older entry a repeat in the same message only strengthened (amended again 2026-10-04);
* the CPU replay counting the head's route changes under the wrong type, or reading no decisions, or reading its
  store clause with the head's decisions on (amended again 2026-10-04: the mutant counts every rerouted episode).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_self import StubEncoder, StubReader  # noqa: E402

from jepa.mind.bridge import HeadInputTooLong, TextBridge, ToolHead  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import ASK, CHAT, TELL, WHOLE_TOOL_HEAD, Mind  # noqa: E402
from jepa.mind.tools import ParsedCall, ToolProtocol  # noqa: E402

REPLY = "Sure, done."
JOT = "The boiler engineer comes Thursday at 8, so jot that down."          # v1.2: ['tell']
LIDO = "I swim at the Ladywell lido. Scrap the lido from your notes."       # v1.2: ['tell', 'tell']
CLAIMED = "I swam today. What was the poem you wrote me about?"             # v1.2: ['tell', 'ask'], the self route's


class FiresOn:
    """A head that fires on the messages it is given, and records every message it read."""

    def __init__(self, *texts: str, cut: float = 0.5) -> None:
        self.texts, self.cut, self.read = set(texts), cut, []

    def score(self, bridge, text: str) -> float:
        self.read.append(text)
        return 1.0 if text in self.texts else 0.0


def product(*, head=None, self_memory: bool = False, box: bool = True):
    seen: list = []

    def generate(messages):
        seen.append(messages)
        return f"<think>\nok\n</think>\n\n{REPLY}"

    bridge = TextBridge(model_id="fake/instruct", generate_fn=generate)
    bridge.think = True
    enc = StubEncoder()
    mind = Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                whole_turn="v1.2", answer_tells="v2", self_memory=self_memory, recall_min_sim=-1.0)
    prefills: list = []
    if box:
        b = mind.attach_tools(k=4, protocol=ToolProtocol(fixes=True))
        b.head = head

        def take() -> bool:
            prefills.append(b.prefill)
            b.prefill = False
            return False

        b.take_prefill = take
    return mind, seen, prefills


def turn(mind, text, history=()):
    reply, answers, routes = mind.turn_detail(text, history=list(history), assistant=True)
    return reply, routes


def test_a_fired_head_takes_a_told_message_to_the_chat_route_whole_with_the_prefill():
    base, _, _ = product(box=False)
    assert turn(base, JOT)[1] == [TELL, CHAT], "v1.2 told it (and A43 v2 answered after the acknowledgement)"
    assert base.last_turn.get("answer_tells") is not None
    mind, seen, prefills = product(head=FiresOn(JOT))
    reply, routes = turn(mind, JOT)
    assert routes == [CHAT] and reply == REPLY and seen[-1][-1]["content"] == JOT
    assert mind.last_turn["whole_turn"]["why"] == [WHOLE_TOOL_HEAD] and mind.last_turn["writes"] == []
    assert mind.last_turn["tool_head"] == {"score": 1.0, "cut": 0.5, "fired": True, "forced": False, "claimed": False,
                                           "taken": True, "seconds": mind.last_turn["tool_head"]["seconds"]}
    assert prefills == [True] and mind.tools.prefill is False, "the chat call was not prefilled, or the flag stayed"
    assert mind.tool_head_cost["messages"] == 1


def test_a_message_the_self_route_claims_is_never_taken():
    base, _, _ = product(box=False, self_memory=True)
    want = turn(base, CLAIMED)[1]
    mind, _, prefills = product(head=FiresOn(CLAIMED), self_memory=True)
    assert turn(mind, CLAIMED)[1] == want and ASK in want
    assert mind.last_turn["tool_head"]["fired"] and mind.last_turn["tool_head"]["claimed"] is True
    assert mind.last_turn["tool_head"]["taken"] is False and prefills == [] and mind.tools.prefill is False
    assert mind.tool_head_cost["claim_checks"] >= 1 and mind.whole_turn_cost is None, "L1's cost was not put back"


def test_a_statement_inside_a_taken_message_is_still_told():
    mind, seen, _ = product(head=FiresOn(LIDO))
    reply, routes = turn(mind, LIDO)
    assert routes == [TELL, CHAT] and reply == REPLY
    told = [w["sentence"] for w in mind.last_turn["writes"]]
    assert told == ["I swim at the Ladywell lido."], "the statement was dropped, or the request was told"
    assert seen[-1][-1]["content"] == LIDO and mind.last_turn["whole_turn"]["tell"] == [0]


MESSAGES = [JOT, LIDO, CLAIMED, "I live in Oslo.", "Where do I live?", "Write me a two-line poem about rain.",
            "My sister Maren lives in Bergen. Please forget what I said about the lido.", "thanks!"]


@pytest.mark.parametrize("head", [None, FiresOn()])
def test_with_no_head_or_one_below_its_cut_v12_routes_as_today(head):
    """The off path: a box with no head, and a head that never fires, route every message as v1.2 does, write what
    it writes and prefill nothing."""
    for self_memory in (False, True):
        base, base_seen, _ = product(box=False, self_memory=self_memory)
        mind, seen, prefills = product(head=head, self_memory=self_memory)
        history: list = []
        for text in MESSAGES:
            want = turn(base, text, history)
            got = turn(mind, text, history)
            assert got == want, text
            assert [w["sentence"] for w in mind.last_turn["writes"]] == [w["sentence"] for w in base.last_turn["writes"]]
            assert mind.last_turn.get("whole_turn") == base.last_turn.get("whole_turn"), text
            history.append((text, want[0]))
        assert prefills == [] or not any(prefills)
        assert [m[-1] for m in seen] == [m[-1] for m in base_seen]


def test_the_oracle_s_turn_goes_to_the_chat_route_whatever_the_router_and_the_self_route_say():
    mind, seen, prefills = product(head=None, self_memory=True)
    for text in (JOT, CLAIMED):
        mind.tools.route_next = True
        mind.tools.inject = ParsedCall(name="today", arguments={}, raw="(injected)")
        reply, routes = turn(mind, text)
        assert routes[-1] == CHAT and mind.last_turn["tool_head"]["forced"] and mind.last_turn["tool_head"]["taken"]
        assert mind.tools.inject is None and mind.tools.route_next is False, "the gold call was not injected"
        assert mind.last_turn["tool_head"]["claimed"] is None, "the oracle consulted the self route"
    assert prefills == [False, False], "an oracle turn was prefilled"


LOCKER = "My locker code is 5582."


def test_forget_deletes_the_entry_a_repeat_in_the_same_message_only_strengthened():
    """Amended 2026-10-04: ``forget`` leaves out the entries the turn created and no others. The code told earlier and
    told again with the request: the repeat strengthens the first entry, which is then the one deleted. The mutant (the
    build's rule: every id the turn wrote left out) finds nothing to delete and keeps the code.

    Routed piece by piece, so the statement is told and the request chatted in one turn (v1.2 reads this message
    whole and tells nothing in it: "code" is a thing a task is about, `tellable_in_task`)."""
    results: list = []

    def generate(messages):
        if messages[-1].get("role") == "tool":
            results.append(messages[-1]["content"])
            return "<think>\nok\n</think>\n\nDone, it's gone."
        return ('<think>\nthe user wants it gone\n</think>\n\n<tool_call>\n{"name": "forget", "arguments": {"text": '
                '"my locker code"}}\n</tool_call>')

    bridge = TextBridge(model_id="fake/instruct", generate_fn=generate)
    bridge.think = True
    enc = StubEncoder()
    mind = Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                recall_min_sim=-1.0)
    mind.attach_tools(k=4, protocol=ToolProtocol(fixes=True))
    first = mind.tell(LOCKER)[0]
    assert first.action == "stored"
    reply, routes = turn(mind, f"{LOCKER} Please forget it.")
    assert routes == [TELL, CHAT] and reply == "Done, it's gone."
    assert [(w["action"], w["entry_id"]) for w in mind.last_turn["writes"]] == [("strengthened", first.entry_id)]
    assert mind.last_turn["ids_from"] == first.entry_id + 1
    # The stub reader reads every entry back as "a stub entry".
    assert results == ['Deleted the memory that said: "a stub entry"'], results
    assert mind.memory.entry(first.entry_id) is None, "the code the user asked to forget is still held"


def test_a_head_that_cannot_read_a_message_leaves_it_to_v12():
    class Scorer:
        def predict(self, x):
            return np.array([0.99])

    mind, _, prefills = product(head=ToolHead(Scorer(), config="plain/L21/last", cut=0.5))

    def too_long(text, *, inputs=None, layers=None):
        raise HeadInputTooLong("long")

    mind.bridge.tool_head_features = too_long
    assert turn(mind, JOT)[1] == [TELL, CHAT]
    # Told, then answered by A43 v2's continuation, which is asked without tools: no chat call took a prefill.
    assert mind.last_turn["tool_head"]["score"] is None and mind.tools.head.n_skipped == 1 and prefills == []


# ----- the CPU replay of the head's decisions (guard 5's new clause) -------------------------------------------------

def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_replay_counts_the_head_s_route_changes_by_line_type(tmp_path):
    A = _script("a45_tools")
    # On the stub product v1.2 tells the fact, the update and "Night night" (each then answered by A43 v2's
    # continuation), sends "are you still there?" to the chat route, and asks the question.
    lines = [{"t": 0, "type": "fact", "text": "My aunt goes by Malin.", "fact_id": "f1"},
             {"t": 1, "type": "update", "text": "Wait, my aunt goes by Malena now.", "fact_id": "f2", "supersedes": "f1"},
             {"t": 2, "type": "noise", "text": "Night night"},
             {"t": 3, "type": "noise", "text": "are you still there?"}]
    eps = [{"id": f"ep{k}", "lines": lines, "questions": [{"question": "What is my aunt called?", "answers": ["Malena"],
                                                           "support": ["f2"]}]} for k in range(2)]
    path = tmp_path / "episodes_dev.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in eps), encoding="utf-8")
    texts = [ln["text"] for ln in lines] + ["What is my aunt called?"]

    fit = tmp_path / "fit.json"
    A.write_json(fit, {"hold": False, "heads": {"head": {"sha256": "h"}}})

    def replay(fire: list[str]) -> dict:
        decisions = tmp_path / "decisions.json"
        A.write_json(decisions, {"texts_sha256": A.texts_digest(texts), "n_texts": len(texts),
                                 "fired": {A.digest(t): 0.9 for t in fire}, "head": {"sha256": "h"}})
        args = A.parse_args(["--mode", "guard-cpu", "--episodes", str(path), "--decisions", str(decisions),
                             "--mutant-episodes", "1", "--json", str(tmp_path / "guard.json"), "--log-every", "0",
                             "--fit-json", str(fit)])
        return A.guard_mode(args)

    quiet = replay([])
    r = quiet["bars"]["head_routes"]
    assert r["route_changes"] == {"fact": 0, "update": 0, "noise": 0, "question": 0} and r["decisions_read"]
    assert r["a1a3_gpu_guard_needed"] is False
    # The head fires on the fact, a told noise line, a noise line v1.2 already sends to chat (no change: the same
    # route either way), and the question.
    loud = replay(["My aunt goes by Malin.", "Night night", "are you still there?", "What is my aunt called?"])
    r = loud["bars"]["head_routes"]
    assert r["route_changes"] == {"fact": 4, "update": 0, "noise": 4, "question": 4}, r   # 2 episodes x 2 configs
    assert r["a1a3_gpu_guard_needed"] is True and r["ok"] is False
    moved = loud["configs"]["self_memory_off"]["changed_lines"]
    assert {m["text"] for m in moved["noise"]} == {"Night night"}
    assert moved["question"][0]["v12_routes"] == ["ask"] and moved["question"][0]["routes"] == ["chat"]
    # Amended again 2026-10-04: the store clause is the toolbox's own, the head's decisions withheld. The reroutes
    # change the store by construction (reported beside the route counts); the clause still reads 0. The mutant -- the
    # clause read with the decisions on, as built -- counts every one of those episodes and fails here.
    s = loud["bars"]["stored_memory"]
    assert r["episodes_with_store_difference"] == 4, "the reroutes changed no store: the clause below proves nothing"
    assert s["episodes_with_store_difference"] == 0 and s["route_turns"] == 0 and s["write_turns"] == 0, s
    assert s["head_decisions"] == "withheld" and loud["configs"]["self_memory_off"]["head_reads"] > 0
    assert quiet["bars"]["head_routes"]["episodes_with_store_difference"] == 0
    # Decisions over other texts than the episodes hold are refused: the replay would read what nobody computed.
    bad = tmp_path / "bad.json"
    A.write_json(bad, {"texts_sha256": "x", "fired": {}})
    with pytest.raises(SystemExit, match="other texts"):
        A.guard_mode(A.parse_args(["--mode", "guard-cpu", "--episodes", str(path), "--decisions", str(bad),
                                   "--json", str(tmp_path / "g.json")]))
