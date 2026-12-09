"""Row A45 v2's toolbox and bridge fixes (`docs/plan/endgame.md`, "A45 v2, pre-registered 2026-10-05"), with no model.

What each test would catch:
* a concrete example value left in the v2 line's tool descriptions, or a v2 schema that moved more than its
  descriptions (names, arguments, order, calls); A17's and A45 v1's sets moved with it;
* a protocol combination the registration never measured let through (v2 without A45's fixes, a gated box without
  v2's fixes), or a v1 record carrying keys it never had;
* a call identical to one already made in the turn run again, or refused without counting toward the budget, or the
  refusal not shown to the model (the mutant: the same loop with v2 off runs it again);
* a turn that spent its budget ending empty (the mutant, v2 off, ends empty), or its last generation offered tools;
* G1's gate reading anything but the message alone with the tools in the template and thinking off, a margin that is
  not log P - log(1 - P), or a cut that is not a finite margin.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind import bridge as B  # noqa: E402
from jepa.mind.bridge import (MAX_TOOL_CALLS, REPEATED_CALL, THINK_CLOSE, THINK_OPEN, TOOL_SHOWN,  # noqa: E402
                              CallMarginGate, HeadInputTooLong, TextBridge)
from jepa.mind.tools import (CALL_CLOSE, CALL_OPEN, ParsedCall, ToolBox, ToolProtocol, call_key,  # noqa: E402
                             schemas_sha256)
from jepa.mind.types import Recall, WriteResult  # noqa: E402

TODAY = dt.date(2026, 10, 4)
# The examples A45's guards found copied into calls and stored, and every other example the fixed set's text holds.
EXAMPLES = ("148 + 92", "(148 + 92) / 2", "The boiler was serviced in March.", "the landlady's name",
            "what I said about the hallway light", "e.g.")


class FakeMind:
    min_sim = 0.5

    def __init__(self) -> None:
        self.told: list[str] = []
        self.last_turn = {"writes": []}

    def explain(self, question, *, k=None, hops=None):
        r = Recall(entry_id=4, sim=0.9, store="fast", latents=np.zeros((1, 2), np.float16), t_first=0, t_last=1)
        return [(r, "My landlady is Ondrea Tallowfield.", "hop 1")]

    def tell(self, text, *, source=None):
        self.told.append(text)
        return [WriteResult(action="stored", entry_id=7, surprise=0.5, worth=0.9)]

    def forget(self, entry_id):
        return True


def box(**kw) -> ToolBox:
    return ToolBox(FakeMind(), clock=lambda: TODAY, protocol=ToolProtocol(**kw))


V2 = dict(fixes=True, v2=True)


# ----- the descriptions ---------------------------------------------------------------------------------------------

def test_the_v2_descriptions_hold_no_example_and_nothing_else_moved():
    v2, fixed = box(**V2), box(fixes=True)
    text = json.dumps(v2.schemas())
    for example in EXAMPLES:
        assert example not in text, example
    # The fixed set (A45 v1's arms) still holds them: the change is the v2 line's alone.
    assert "148 + 92" in json.dumps(fixed.schemas()) and "The boiler was serviced in March." in json.dumps(fixed.schemas())
    assert "148 + 92" in json.dumps(ToolBox(FakeMind(), clock=lambda: TODAY).schemas())
    # Names, order, arguments, their types, what is required and what each calls are the fixed set's.
    for a, b in zip(v2.schemas(), fixed.schemas()):
        fa, fb = a["function"], b["function"]
        assert (fa["name"], fa["parameters"]["required"]) == (fb["name"], fb["parameters"]["required"])
        assert {k: v["type"] for k, v in fa["parameters"]["properties"].items()} == \
            {k: v["type"] for k, v in fb["parameters"]["properties"].items()}
    assert [t.call.__name__ for t in v2.tools.values()] == [t.call.__name__ for t in fixed.tools.values()]
    # Every description says what its argument is, in words.
    for schema in v2.schemas():
        for spec in schema["function"]["parameters"]["properties"].values():
            assert spec["description"].strip() and "'" not in spec["description"]


def test_the_protocol_refuses_what_was_never_measured_and_names_v2_only_where_set():
    with pytest.raises(ValueError, match="fixes"):
        ToolProtocol(v2=True)
    with pytest.raises(ValueError, match="fixes"):
        ToolProtocol(fixes=True, v2=True, prompt="tool-centric")
    with pytest.raises(ValueError, match="v2=True"):
        ToolProtocol(fixes=True, gated=True)
    assert ToolProtocol(fixes=True, grammar=True).info == {"fixes": True, "grammar": True, "prompt": "today"}
    assert ToolProtocol(fixes=True, v2=True, gated=True).info == {"fixes": True, "grammar": False, "prompt": "today",
                                                                   "v2": True, "gated": True}
    b = box(**V2, gated=True)
    assert b.v2 and b.gated and not box(fixes=True).gated and not ToolBox(FakeMind()).v2


def test_a_call_s_identity_is_its_name_and_its_arguments_exactly():
    assert call_key("recall", {"query": "x", "k": 4}) == call_key("recall", {"k": 4, "query": "x"})
    assert call_key("recall", {"k": 4}) != call_key("recall", {"k": "4"})
    assert call_key("recall", {"query": "x"}) != call_key("explain", {"query": "x"})
    s = box(**V2).schemas()
    assert schemas_sha256(s) == schemas_sha256(json.loads(json.dumps(s))) != schemas_sha256(box(fixes=True).schemas())


# ----- the loop -------------------------------------------------------------------------------------------------------

def thinking(reply):
    seen: list = []

    def generate(messages):
        seen.append(messages)
        return reply(messages)

    bridge = TextBridge(generate_fn=generate)
    bridge.think = True
    return bridge, seen


def call_text(name, args="{}", thought="I need a tool.") -> str:
    return f'{THINK_OPEN}\n{thought}\n{THINK_CLOSE}\n\n{CALL_OPEN}\n{{"name": "{name}", "arguments": {args}}}\n{CALL_CLOSE}'


def recording(bridge) -> list:
    """Every ``tools`` argument the loop's generations were given, recorded on the instance."""
    given: list = []
    inner = bridge._generate

    def generate(messages, tools=None, **kw):
        given.append(tools)
        return inner(messages, tools=tools, **kw)

    bridge._generate = generate
    return given


def test_a_repeated_identical_call_is_refused_shown_to_the_model_and_paid_for():
    """The model asks for the same recall twice, then answers. Under v2 the second is not run: its record says so, the
    model is shown `REPEATED_CALL` as its result, and it counts toward the budget. The mutant (v2 off) runs it again."""
    def reply(messages):
        results = [m for m in messages if m["role"] == "tool"]
        if len(results) < 2:
            return call_text("recall", '{"query": "the landlady"}')
        return f"{THINK_OPEN}\nok\n{THINK_CLOSE}\n\nYour landlady is Ondrea."

    bridge, seen = thinking(reply)
    b = box(**V2)
    got = bridge.chat("who is my landlady?", [], toolbox=b)
    first, second = got.tool_calls
    assert first["ran"] and first["error"] is None
    assert second == {"name": "recall", "arguments": {"query": "the landlady"}, "result": REPEATED_CALL,
                      "error": REPEATED_CALL, "ran": False, "repeated": True}
    assert b.n_calls == 1, "the repeat was run"
    assert seen[2][-1] == {"role": "tool", "content": REPEATED_CALL}, "the model was not shown the refusal"
    assert got.text == "Your landlady is Ondrea."
    bridge, _ = thinking(reply)
    b = box(fixes=True)
    got = bridge.chat("who is my landlady?", [], toolbox=b)
    assert [c["ran"] for c in got.tool_calls] == [True, True] and b.n_calls == 2


def test_refused_repeats_spend_the_budget():
    """A model that asks for the same call every time: one run, then repeats refused until the budget is paid."""
    bridge, seen = thinking(lambda m: call_text("today"))
    b = box(**V2)
    got = bridge.chat("what's the date?", [], toolbox=b)
    ran = [c for c in got.tool_calls if c["ran"]]
    repeated = [c for c in got.tool_calls if c.get("repeated")]
    assert len(ran) == 1 and len(repeated) == MAX_TOOL_CALLS - 1 and b.n_calls == 1
    assert not got.tool_calls[-1]["ran"] and "budget" in got.tool_calls[-1]["error"]


def test_a_spent_budget_is_answered_once_more_without_tools():
    """The model calls on every generation it is offered tools, and answers when it is not. Under v2 the turn that
    spent its three calls is answered by one more generation given no schemas, and the reply is that answer. The
    mutant (v2 off) ends the turn on what the over-budget reply said beside its call: nothing."""
    def reply(messages):
        return call_text("today") if reply.offered else f"{THINK_OPEN}\ndone\n{THINK_CLOSE}\n\nIt is the 4th of October."

    for v2, want in ((True, "It is the 4th of October."), (False, "")):
        bridge, seen = thinking(reply)
        given = recording(bridge)
        original = bridge._generate

        def generate(messages, tools=None, **kw):
            reply.offered = bool(tools)
            return original(messages, tools=tools, **kw)

        bridge._generate = generate
        b = box(fixes=True, v2=v2) if v2 else box(fixes=True)
        shown: list[str] = []
        got = bridge.chat("what's the date?", [], toolbox=b, stream=shown.append)
        assert got.text == want, (v2, got.text)
        if v2:
            assert given[-1] is None and all(given[:-1]), "the last generation was offered tools, or an earlier one not"
            (event,) = b.events
            assert event["after_budget"] is True and event["generations"][-1]["tools_offered"] is False
            assert "".join(shown).endswith(want) and CALL_OPEN not in got.text
            # Different calls each time would have run: these are repeats, refused and paid for, then the budget.
            assert sum(c["ran"] for c in got.tool_calls) == 1
        else:
            assert all(given) and "after_budget" not in b.events[0]


def test_a_call_the_last_generation_still_writes_is_taken_out_of_the_answer():
    bridge, _ = thinking(lambda m: call_text("today"))
    b = box(**V2)
    got = bridge.chat("what's the date?", [], toolbox=b)
    assert CALL_OPEN not in got.text and TOOL_SHOWN not in got.text and b.events[0]["after_budget"] is True


# ----- G1: the call margin ---------------------------------------------------------------------------------------------

class MarginTok:
    """A tokenizer that records how the margin's prompt was rendered, and writes the call tags as one token each."""

    def __init__(self) -> None:
        self.rendered: list = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        self.rendered.append((messages, add_generation_prompt, kw))
        return "PROMPT:" + messages[-1]["content"]

    def __call__(self, text, add_special_tokens=False, **kw):
        if text in (CALL_OPEN, CALL_CLOSE):
            return {"input_ids": [7 if text == CALL_OPEN else 8]}
        return {"input_ids": [1] * len(str(text).split())}


def test_g1_reads_the_message_alone_with_the_tools_in_the_template_and_thinking_off(monkeypatch):
    import jepa.mind.lm_state as L

    read: list = []

    def margin(model, prompt, token_id):
        read.append((prompt, token_id))
        return 1.25

    monkeypatch.setattr(L, "first_token_margin", margin)
    bridge = TextBridge(generate_fn=lambda m: "")
    tok = MarginTok()
    bridge._model, bridge._tokenizer = object(), tok
    bridge.think = True          # the bridge's own setting must not reach the margin
    schemas = box(**V2).schemas()
    assert bridge.call_margin("Forget the lido.", schemas) == 1.25
    ((messages, gen, kw),) = tok.rendered
    assert messages == [{"role": "user", "content": "Forget the lido."}] and gen is True
    assert kw == {"enable_thinking": False, "tools": schemas}
    assert read == [("PROMPT:Forget the lido.", 7)]
    with pytest.raises(HeadInputTooLong):
        bridge.call_margin("word " * (B.CALL_MARGIN_MAX_LEN + 1), schemas)
    with pytest.raises(ValueError, match="schemas"):
        bridge.call_margin("hi", [])
    with pytest.raises(ValueError, match="loaded"):
        TextBridge(generate_fn=lambda m: "").call_margin("hi", schemas)


def test_the_gate_fires_at_its_cut_skips_what_it_cannot_read_and_names_its_schemas():
    schemas = box(**V2).schemas()

    class Bridge:
        def call_margin(self, text, tools):
            assert tools == schemas
            if text == "long":
                raise HeadInputTooLong("long")
            return {"call": 2.0, "chat": -3.0}[text]

    gate = CallMarginGate(schemas, cut=-0.5)
    assert gate.tools_sha256 == schemas_sha256(schemas) and gate.config == "call-margin"
    assert gate.score(Bridge(), "call") == 2.0 and gate.score(Bridge(), "chat") == -3.0
    assert gate.score(Bridge(), "long") is None and (gate.n_scored, gate.n_skipped) == (2, 1)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            CallMarginGate(schemas, cut=bad)
    with pytest.raises(ValueError, match="schemas"):
        CallMarginGate([], cut=0.0)


def test_the_margin_is_the_token_s_log_odds_at_the_first_generated_position():
    """`lm_state.first_token_margin` on a stand-in decoder and head: log P(t) - log(1 - P(t)) at the last position,
    adapters off, the prompt tokenized without special tokens. The mutant (the raw logit) reads another number."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from jepa.mind.lm_state import first_token_margin

    vocab = 6
    last = torch.tensor([0.5, -1.0, 2.0, 0.0, 1.5, -0.5])

    class Decoder(torch.nn.Module):
        def forward(self, input_ids=None, attention_mask=None, use_cache=None):
            assert use_cache is False
            h = torch.zeros(1, input_ids.shape[1], vocab)
            h[0, -1] = last
            return SimpleNamespace(last_hidden_state=h)

    class LM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model, self.lm_head = Decoder(), torch.nn.Identity()
            self.device = torch.device("cpu")

    class Tok:
        def __call__(self, texts, return_tensors=None, add_special_tokens=True):
            assert add_special_tokens is False

            class Enc(dict):
                def to(self, device):
                    return self

            return Enc(input_ids=torch.ones(1, 3, dtype=torch.long), attention_mask=torch.ones(1, 3, dtype=torch.long))

    entered: list = []

    class Off:
        def __enter__(self):
            entered.append(True)

        def __exit__(self, *a):
            return False

    model = SimpleNamespace(tok=Tok(), lm=LM(), adapters_off=Off)
    got = first_token_margin(model, "prompt", 2)
    p = torch.softmax(last, dim=0)[2].item()
    assert got == pytest.approx(math.log(p) - math.log(1 - p), abs=1e-5) and entered == [True]
    assert abs(got - 2.0) > 0.1, "the margin is the raw logit"
    with pytest.raises(ValueError, match="outside"):
        first_token_margin(model, "prompt", vocab)
