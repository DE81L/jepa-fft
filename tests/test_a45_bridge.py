"""Row A45's tool loop on the bridge (`TextBridge._chat_with_tools_a45`): tools on the thinking line, the
repair, the oracle's injected call, the tool-centric prompt, and -- on a scripted model that decodes as
``generate`` does -- the call-body grammar and the head's prefill.

What each test would catch:
* an A17 box let onto the thinking line, or a protocol box refused there;
* a call read out of the think block, the think block or the prose masked, a call shown to the user, the
  reasoning lost between a call and the reply after it, a call tag left open in the reasoning hiding the answer;
* the budget of three calls not holding, the thinking budget not closing each generation's block;
* a grammar that does not correct an invalid tool name, or that touches a token inside the think block (the
  mutant: a processor that starts the grammar on a ``<tool_call>`` written while thinking);
* a prefill without the head's decision, a decision that outlives its turn, a prefill inside the think block, or
  one that does not hand the body to the model;
* the oracle's call credited to the model, or an injected turn prefilled;
* the head reading anything but the message (amended 2026-10-04: it is read before routing).
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind import bridge as B  # noqa: E402
from jepa.mind.bridge import (CHAT_HONESTY_RULE, MAX_TOOL_CALLS, MEMORY_HEADER, THINK_CLOSE,  # noqa: E402
                              THINK_EARLY_STOP, THINK_OPEN, THINK_SHOWN, TOOL_SHOWN, TextBridge, tool_centric_system)
from jepa.mind.tools import CALL_CLOSE, CALL_OPEN, ParsedCall, ToolBox, ToolProtocol  # noqa: E402
from jepa.mind.types import Recall, WriteResult  # noqa: E402

TODAY = dt.date(2026, 10, 3)


class FakeMind:
    min_sim = 0.5

    def __init__(self) -> None:
        self.told: list[str] = []
        self.forgotten: list[int] = []
        self.last_turn = {"writes": []}

    def explain(self, question, *, k=None, hops=None):
        r = Recall(entry_id=4, sim=0.9, store="fast", latents=np.zeros((1, 2), np.float16), t_first=0, t_last=1)
        return [(r, "My landlady is Ondrea Tallowfield.", "hop 1")]

    def tell(self, text, *, source=None):
        self.told.append(text)
        return [WriteResult(action="stored", entry_id=7, surprise=0.5, worth=0.9)]

    def forget(self, entry_id):
        self.forgotten.append(entry_id)
        return True


def box(**kw) -> ToolBox:
    return ToolBox(FakeMind(), clock=lambda: TODAY, protocol=ToolProtocol(**kw))


def thinking(reply):
    """A thinking bridge over an injected generator; ``reply(messages)`` is what it says."""
    seen: list = []

    def generate(messages):
        seen.append(messages)
        return reply(messages)

    bridge = TextBridge(generate_fn=generate)
    bridge.think = True
    return bridge, seen


def call_text(name, args="{}", thought="I need a tool.") -> str:
    return f'{THINK_OPEN}\n{thought}\n{THINK_CLOSE}\n\n{CALL_OPEN}\n{{"name": "{name}", "arguments": {args}}}\n{CALL_CLOSE}'


def answer_after_tool(first: str, final: str = "It is the 3rd of October."):
    def reply(messages):
        if messages[-1]["role"] == "tool":
            return f"{THINK_OPEN}\nThe tool says so.\n{THINK_CLOSE}\n\n{final}"
        return first
    return reply


# ----- tools on the thinking line -----------------------------------------------------------------------------

def test_an_a17_box_stays_off_the_thinking_line_and_a_protocol_box_runs_on_it():
    bridge, _ = thinking(lambda m: "x")
    with pytest.raises(ValueError, match="ToolProtocol"):
        bridge.chat("hi", [], toolbox=ToolBox(FakeMind(), clock=lambda: TODAY))
    got = bridge.chat("hi", [], toolbox=box())
    assert got.text == "x" and got.tool_calls == []


def test_a_call_follows_the_think_block_and_the_reply_continues_from_its_result():
    bridge, seen = thinking(answer_after_tool(call_text("today")))
    b = box()
    shown: list[str] = []
    got = bridge.chat("what's the date?", [], toolbox=b, stream=shown.append)
    assert got.text == "It is the 3rd of October." and got.thinking == "The tool says so."
    (record,) = got.tool_calls
    assert (record["name"], record["result"], record["error"]) == ("today", "2026-10-03 (Saturday)", None)
    # The second generation was shown the call as the template writes it back, with the reasoning before it.
    turn, result = seen[1][-2], seen[1][-1]
    assert turn["role"] == "assistant" and turn["reasoning_content"] == "I need a tool."
    assert turn["tool_calls"][0]["function"]["name"] == "today" and result == {"role": "tool",
                                                                            "content": "2026-10-03 (Saturday)"}
    # The user saw both thoughts marked, the call as a mark, and then exactly the reply.
    said = "".join(shown)
    assert CALL_OPEN not in said and '"name"' not in said and TOOL_SHOWN in said
    assert said.count(THINK_SHOWN[THINK_OPEN]) == 2 and said.endswith(got.text)
    (event,) = b.events
    assert [g["thinking"] for g in event["generations"]] == ["I need a tool.", "The tool says so."]
    assert event["prefill"] is False and event["injected"] is None


def test_a_call_written_inside_the_think_block_is_never_run():
    """The think block is the model's own: a call it considers there is not a call it made."""
    inside = (f'{THINK_OPEN}\nMaybe {CALL_OPEN}{{"name": "forget", "arguments": {{"text": "lido"}}}}{CALL_CLOSE}, '
              f'or {{"name": "remember", "arguments": {{"text": "x"}}}}. No.\n{THINK_CLOSE}\n\nNo tool needed.')
    bridge, _ = thinking(lambda m: inside)
    b = box(fixes=True)
    got = bridge.chat("hello", [], toolbox=b)
    assert got.tool_calls == [] and got.text == "No tool needed." and b.mind.forgotten == [] and b.mind.told == []


def test_an_unclosed_call_tag_in_the_reasoning_does_not_hide_the_answer():
    """Amended 2026-10-04: the stream passes the reasoning through between its marks. As built, a ``<tool_call>`` the
    model wrote while thinking and never closed hid everything after it from the user, the answer included."""
    text = f"{THINK_OPEN}\nI could write {CALL_OPEN} here, but no.\n{THINK_CLOSE}\n\nThe answer is 4."
    bridge, _ = thinking(lambda m: text)
    shown: list[str] = []
    got = bridge.chat("what is 2 + 2?", [], toolbox=box(fixes=True), stream=shown.append)
    said = "".join(shown)
    assert got.text == "The answer is 4." and got.tool_calls == []
    assert said.endswith("The answer is 4.") and f"I could write {CALL_OPEN} here" in said and TOOL_SHOWN not in said
    # A character at a time, the same; and a call after the block is still hidden.
    marked = text.replace(THINK_OPEN, THINK_SHOWN[THINK_OPEN]).replace(THINK_CLOSE, THINK_SHOWN[THINK_CLOSE])
    pieces: list[str] = []
    hide = B._CallHidden(pieces.append)
    for ch in marked + f'\n{CALL_OPEN}\n{{"name": "today", "arguments": {{}}}}\n{CALL_CLOSE}':
        hide(ch)
    hide.close()
    assert "".join(pieces) == f"{marked}\n{TOOL_SHOWN}\n"
    # Thinking off, there are no marks to read: the same words are prose, and a call in them is hidden.
    pieces = []
    hide = B._CallHidden(pieces.append, think=False)
    hide(f"{THINK_SHOWN[THINK_OPEN]} a {CALL_OPEN}x{CALL_CLOSE} b")
    hide.close()
    assert "".join(pieces) == f"{THINK_SHOWN[THINK_OPEN]} a {TOOL_SHOWN}\n b"


def test_the_repair_reads_an_untagged_call_in_the_answer_and_only_with_the_fixes():
    untagged = f'{THINK_OPEN}\nNote it.\n{THINK_CLOSE}\n\n{{"name": "remember", "arguments": {{"text": "The boiler was serviced."}}}}'
    bridge, _ = thinking(answer_after_tool(untagged, "Noted it."))
    b = box(fixes=True)
    got = bridge.chat("note that the boiler was serviced", [], toolbox=b)
    (record,) = got.tool_calls
    assert record["repaired"] is True and record["name"] == "remember" and b.mind.told == ["The boiler was serviced."]
    # The mutant reading: the same reply to the prompt-only box (no fixes) stores nothing, as A17's turn 17 did.
    bridge, _ = thinking(answer_after_tool(untagged, "Noted it."))
    b = box()
    got = bridge.chat("note that the boiler was serviced", [], toolbox=b)
    assert got.tool_calls == [] and b.mind.told == [] and '"remember"' in got.text


def test_at_most_three_calls_run_on_the_thinking_line():
    bridge, seen = thinking(lambda m: call_text("today"))
    got = bridge.chat("loop", [], toolbox=box())
    assert sum(r["ran"] for r in got.tool_calls) == MAX_TOOL_CALLS and not got.tool_calls[-1]["ran"]
    assert len(seen) == MAX_TOOL_CALLS + 1 and CALL_OPEN not in got.text


def test_the_oracle_s_call_is_run_first_marked_injected_and_nothing_is_prefilled():
    bridge, seen = thinking(lambda m: f"{THINK_OPEN}\nok\n{THINK_CLOSE}\n\nIt is the 3rd.")
    b = box(fixes=True)
    b.prefill = True
    b.inject = ParsedCall(name="today", arguments={}, raw="(injected)")
    shown: list[str] = []
    got = bridge.chat("what's the date?", [], toolbox=b, stream=shown.append)
    (record,) = got.tool_calls
    assert record["injected"] is True and record["name"] == "today" and b.inject is None
    assert seen[0][-2]["tool_calls"][0]["function"]["name"] == "today" and seen[0][-1]["role"] == "tool"
    assert "".join(shown).startswith(TOOL_SHOWN) and b.events[0]["injected"] == {"name": "today", "arguments": {}}
    assert b.events[0]["prefill"] is False and b.prefill is False, "an injected turn was prefilled, or the flag stayed"


def test_the_head_s_decision_reaches_the_first_chat_call_once():
    """The head reads the message before routing (`system.Mind.turn_detail`); the loop only takes its decision,
    once: the turn's first chat call is prefilled and the flag is cleared for the next."""
    bridge, _ = thinking(lambda m: "x")
    b = box()
    b.prefill = True
    with pytest.raises(ValueError, match="loaded"):           # a prefill is a logits processor
        bridge.chat("hi", [], toolbox=b)
    assert b.prefill is False and bridge._tool_now is None, "the decision or the shaping outlived the call"
    got = bridge.chat("hi", [], toolbox=b)
    assert got.text == "x" and b.events[-1]["prefill"] is False


def test_the_grammar_needs_a_loaded_model():
    bridge, _ = thinking(lambda m: "x")
    with pytest.raises(ValueError, match="loaded"):
        bridge.chat("hi", [], toolbox=box(grammar=True))
    assert bridge._tool_now is None, "the refused call's shaping outlived it"


def test_the_tool_centric_prompt_has_no_memory_framing_and_shows_no_entry():
    bridge, seen = thinking(lambda m: "Fine.")
    got = bridge.chat("plan my week", [("My dentist is on Friday.", 1)], toolbox=box(prompt="tool-centric"))
    system = seen[0][0]["content"]
    assert system == tool_centric_system(bridge.model_id)
    assert MEMORY_HEADER not in system and "dentist" not in system and CHAT_HONESTY_RULE not in system
    assert got.memory_score is None and got.from_memory is None
    # The other arms keep today's prompt, entries and all.
    bridge, seen = thinking(lambda m: "Fine.")
    bridge.chat("plan my week", [("My dentist is on Friday.", 1)], toolbox=box())
    assert MEMORY_HEADER in seen[0][0]["content"] and "dentist" in seen[0][0]["content"]


def test_the_head_reads_the_message_alone_as_the_router_sees_it(monkeypatch):
    """`TextBridge.tool_head_features` reads the message as typed (plain) or inside the head's one question
    (prompted), one text to a forward, never cut, and nothing of a chat prompt (amended 2026-10-04: the head is
    read before routing). A message past its length is refused, and `bridge.ToolHead` then reads no score."""
    class Tok:
        def apply_chat_template(self, *a, **kw):
            raise AssertionError("the head rendered a chat prompt")

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1] * len(str(text).split())}

    read: list = []

    def features(model, texts, *, prompted, layers, pools, batch, max_len, prompt=None):
        read.append((texts, prompted, layers, pools, batch, max_len, prompt))
        return {(layer, "last"): np.full((1, 4), layer, np.float32) for layer in layers}, None

    import jepa.mind.lm_state as L

    monkeypatch.setattr(L, "features", features)
    bridge = TextBridge(generate_fn=lambda m: "")
    bridge._model, bridge._tokenizer = object(), Tok()
    got = bridge.tool_head_features("Forget the lido.", layers=(7, 21))
    assert set(got) == {("plain", 7), ("plain", 21), ("prompted", 7), ("prompted", 21)}
    assert read == [(["Forget the lido."], False, (7, 21), ("last",), 1, B.TOOL_HEAD_MAX_LEN, None),
                    (["Forget the lido."], True, (7, 21), ("last",), 1, B.TOOL_HEAD_MAX_LEN, B.TOOL_HEAD_PROMPT)]
    too_long = "word " * (B.TOOL_HEAD_MAX_LEN + 1)
    with pytest.raises(B.HeadInputTooLong):
        bridge.tool_head_features(too_long, inputs=("plain",), layers=(7,))
    with pytest.raises(ValueError, match="input"):
        bridge.tool_head_features("x", inputs=("chat",), layers=(7,))

    class Scorer:
        def predict(self, x):
            return np.array([float(x[0, 0]) / 100.0])

    head = B.ToolHead(Scorer(), config="prompted/L21/last", cut=0.5)
    assert head.score(bridge, "Forget the lido.") == pytest.approx(0.21) and head.n_scored == 1
    assert head.score(bridge, too_long) is None and head.n_skipped == 1


# ----- on a loaded model: the grammar and the prefill ------------------------------------------------------

PAD, EOS, OPEN_T, CLOSE_T, GAP, CALL_O, CALL_C, LB, QT, NAME, SEP, TODAY_T, COMMA, ARGS, COLONB, CLOSE2, NL, HM, \
    FINE, RECALL, BOGUS, NOW, LBQ = range(23)
TEXTS = ["", "", THINK_OPEN, THINK_CLOSE, "\n\n", CALL_OPEN, CALL_CLOSE, "{", '"', "name", '": "', "today", '", "',
         "arguments", '": {', "}}", "\n", "hm ", "Fine.", "recall", "bogus", THINK_EARLY_STOP.split("\n</think>")[0],
         '{"'] + ["zz"] * 9
WORDS = {THINK_OPEN: [OPEN_T], THINK_CLOSE: [CLOSE_T], THINK_EARLY_STOP: [NOW, NL, CLOSE_T, GAP], "\n\n": [GAP],
         CALL_OPEN: [CALL_O], CALL_CLOSE: [CALL_C]}
BODY = [NL, LBQ, NAME, SEP, TODAY_T, COMMA, ARGS, COLONB, CLOSE2, NL, CALL_C, EOS]
ANSWER = [OPEN_T, HM, CLOSE_T, GAP, FINE, EOS]


class FakeTok:
    pad_token_id, eos_token_id = PAD, EOS
    all_special_ids = [PAD, EOS]
    added_tokens_decoder = {OPEN_T: None, CLOSE_T: None, CALL_O: None, CALL_C: None}

    def __init__(self) -> None:
        self.kw: list = []

    def __len__(self) -> int:
        return len(TEXTS)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        self.kw.append(kw)
        return "prompt"

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=False, **kw):
        if isinstance(texts, str):
            return {"input_ids": list(WORDS[texts])}
        import torch

        n = len(texts)
        return {"input_ids": torch.full((n, 2), 30, dtype=torch.long),
                "attention_mask": torch.ones((n, 2), dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True, **kw):
        return "".join(TEXTS[int(i)] for i in ids)

    def batch_decode(self, rows, skip_special_tokens=True, **kw):
        return [self.decode(row.tolist() if hasattr(row, "tolist") else row) for row in rows]


class ScriptedLM:
    """``generate`` as greedy decoding does it (`tests/test_think_budget.py`'s), with one want function per
    generate call: each step scores the wanted token 1 and every other 0, runs the processors, takes the argmax."""
    device = "cpu"

    def __init__(self, *wants) -> None:
        self.wants, self.calls = list(wants), []

    def generate(self, input_ids, attention_mask=None, **kw):
        import torch

        want = self.wants[min(len(self.calls), len(self.wants) - 1)]
        self.calls.append(dict(kw))
        stops, processors, streamer = kw["eos_token_id"], kw.get("logits_processor"), kw.get("streamer")
        ends = set(stops) if isinstance(stops, (list, tuple)) else {stops}
        ids, width = input_ids, input_ids.shape[1]
        if streamer is not None:
            streamer.put(ids)
        done = [False] * ids.shape[0]
        for _ in range(kw["max_new_tokens"]):
            scores = torch.zeros(ids.shape[0], len(TEXTS))
            for r in range(ids.shape[0]):
                scores[r, want(ids[r, width:].tolist())] = 1.0
            if processors is not None:
                scores = processors(ids, scores)
            nxt = torch.tensor([kw["pad_token_id"] if done[r] else int(scores[r].argmax()) for r in range(ids.shape[0])])
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            if streamer is not None:
                streamer.put(nxt)
            done = [d or int(t) in ends for d, t in zip(done, nxt.tolist())]
            if all(done):
                break
        if streamer is not None:
            streamer.end()
        return ids


def by_position(seq):
    return lambda prev: seq[len(prev)] if len(prev) < len(seq) else EOS


def answers_or_calls(prev: list[int]) -> int:
    """A model that would answer "Fine." after thinking, and that writes a valid ``today`` call once a
    ``<tool_call>`` stands after its think block."""
    if CALL_O in prev and CLOSE_T in prev and prev.index(CALL_O) > prev.index(CLOSE_T):
        k = len(prev) - prev.index(CALL_O) - 1
        return BODY[k] if k < len(BODY) else EOS
    if CALL_O in prev and CLOSE_T not in prev:          # thinking off: the answer starts at once
        k = len(prev) - prev.index(CALL_O) - 1
        return BODY[k] if k < len(BODY) else EOS
    return ANSWER[len(prev)] if len(prev) < len(ANSWER) else EOS


def loaded(*wants, think=True, budget=None) -> TextBridge:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    bridge = TextBridge(generate_fn=lambda m: "")
    bridge.generate_fn = None
    bridge._model, bridge._tokenizer, bridge._stops = ScriptedLM(*wants), FakeTok(), [EOS]
    bridge.chat_max_new_tokens = 64
    bridge.think = think
    bridge.think_budget = budget
    return bridge


def fired(b: ToolBox) -> ToolBox:
    """The box as `system.Mind.turn_detail` leaves it when the head fired on the message before routing."""
    b.prefill = True
    return b


# The model thinks with a call in its head ("<tool_call>bogus"), then writes a call to a tool that does not exist.
BOGUS_CALL = [OPEN_T, HM, CALL_O, BOGUS, CLOSE_T, GAP, CALL_O, NL, LBQ, NAME, SEP, BOGUS, COMMA, ARGS, COLONB, CLOSE2,
              NL, CALL_C, EOS]


def test_the_grammar_corrects_the_call_body_and_leaves_the_think_block_alone():
    bridge = loaded(by_position(BOGUS_CALL), by_position(ANSWER))
    b = box(fixes=True, grammar=True)
    got = bridge.chat("what's the date?", [], toolbox=b)
    (record,) = got.tool_calls
    assert (record["name"], record["error"], record["result"]) == ("today", None, "2026-10-03 (Saturday)")
    first = b.events[0]["generations"][0]
    assert first["thinking"] == f"hm {CALL_OPEN}bogus", "the think block was constrained"
    assert first["shaped"]["calls"] == 1 and first["shaped"]["broken"] == 0 and first["shaped"]["constrained_steps"]
    assert got.text == "Fine."
    # Without the grammar the same model calls a tool that does not exist.
    bridge = loaded(by_position(BOGUS_CALL), by_position(ANSWER))
    got = bridge.chat("what's the date?", [], toolbox=box(fixes=True))
    assert got.tool_calls[0]["name"] == "bogus" and got.tool_calls[0]["error"]
    assert "logits_processor" not in bridge._model.calls[0], "no shaping, no processor"


def test_the_processor_never_touches_a_token_inside_the_think_block_or_the_prose():
    """The processor read step by step: inside the think block -- a ``<tool_call>`` written there included --
    and in the prose after it the scores come back as they went in; only after a ``<tool_call>`` the model
    writes outside the block is anything masked. The mutant that starts the grammar on the one inside the
    block fails here."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from jepa.mind.tools import CallGrammar, TokenMasker

    masker = TokenMasker(CallGrammar(box(fixes=True).schemas()), TEXTS, specials={PAD, EOS, OPEN_T, CLOSE_T, CALL_O,
                                                                                   CALL_C}, close_id=CALL_C)
    processor, processors = B._tool_call_processor(2, masker=masker, prefill=[], think=True, open_id=OPEN_T,
                                                   close_id=CLOSE_T, call_open_id=CALL_O, call_close_id=CALL_C,
                                                   ends={PAD, EOS}, texts=TEXTS)
    row = [OPEN_T, HM, CALL_O, BOGUS, HM, CLOSE_T, GAP, FINE, CALL_O, BOGUS]
    gen = torch.Generator().manual_seed(0)
    for step in range(len(row) + 1):
        ids = torch.tensor([[30, 30] + row[:step]])
        scores = torch.randn(1, len(TEXTS), generator=gen)
        before = scores.clone()
        got = processors(ids, scores)
        if step == 9:       # right after the <tool_call> written outside the block: the body's first token
            assert int(torch.isinf(got).sum()) > 0 and not torch.isinf(got[0, LB]), step
        else:               # the think block (its own <tool_call> included), the prose, and a body already broken
            assert torch.equal(got, before), step
    assert processor.rows[0]["broken"] == 1, "the bogus name after the real call breaks the body it was masked from"


def test_a_fired_head_prefills_the_call_after_the_think_block_and_the_model_writes_it():
    bridge = loaded(answers_or_calls, by_position(ANSWER))
    b = fired(box(fixes=True, grammar=True))
    got = bridge.chat("what's the date?", [], toolbox=b)
    (record,) = got.tool_calls
    assert record["name"] == "today" and record["error"] is None and got.text == "Fine."
    first = b.events[0]["generations"][0]
    assert first["thinking"] == "hm" and first["shaped"]["prefilled"] and not first["shaped"]["skipped"]
    assert b.events[0]["prefill"] is True and b.prefill is False
    # Only the first generation is prefilled: the second answered freely.
    assert b.events[0]["generations"][1]["shaped"] is None or not b.events[0]["generations"][1]["shaped"]["prefilled"]
    # Without the head's decision nothing changes: no processor at all on a box without the grammar.
    bridge = loaded(answers_or_calls)
    b = box(fixes=True)
    got = bridge.chat("what's the date?", [], toolbox=b)
    assert got.tool_calls == [] and got.text == "Fine." and "logits_processor" not in bridge._model.calls[0]


def test_the_prefill_follows_a_block_the_thinking_budget_closed():
    never_closes = lambda prev: (BODY[len(prev) - prev.index(CALL_O) - 1] if CALL_O in prev  # noqa: E731
                                 and len(prev) - prev.index(CALL_O) - 1 < len(BODY) else
                                 EOS if CALL_O in prev else OPEN_T if not prev else HM)
    bridge = loaded(never_closes, by_position(ANSWER), budget=4)
    b = fired(box(fixes=True, grammar=True))
    got = bridge.chat("what's the date?", [], toolbox=b)
    assert got.tool_calls[0]["name"] == "today" and got.tool_calls[0]["error"] is None
    first = b.events[0]["generations"][0]
    assert first["think_forced"] is True and first["shaped"]["prefilled"] and got.think_forced is True


def test_no_think_block_no_prefill_and_thinking_off_prefills_at_once():
    bridge = loaded(by_position([FINE, EOS]))
    b = fired(box(fixes=True, grammar=True))
    got = bridge.chat("hello", [], toolbox=b)
    assert got.tool_calls == [] and got.text == "Fine." and b.events[0]["generations"][0]["shaped"]["skipped"]
    bridge = loaded(answers_or_calls, by_position([FINE, EOS]), think=False)
    b = fired(box(fixes=True, grammar=True))
    got = bridge.chat("what's the date?", [], toolbox=b)
    assert got.tool_calls[0]["name"] == "today" and got.text == "Fine."


def test_the_qwen3_tokenizer_writes_the_tags_and_the_gap_as_the_prefill_reads_them():
    hub = pytest.importorskip("huggingface_hub")
    transformers = pytest.importorskip("transformers")
    path = hub.try_to_load_from_cache("Qwen/Qwen3-1.7B", "tokenizer.json")
    if not isinstance(path, str):
        pytest.skip("Qwen/Qwen3-1.7B's tokenizer is not cached here")
    tok = transformers.PreTrainedTokenizerFast(tokenizer_file=path)
    open_id, close_id = B.tool_call_ids(tok)
    assert tok.convert_ids_to_tokens([open_id, close_id]) == [CALL_OPEN, CALL_CLOSE]
    _, think_close, early = B.think_budget_ids(tok)
    gap = tok("\n\n", add_special_tokens=False)["input_ids"]
    assert early[-len(gap) - 1:] == [think_close] + gap, "the budget's close is not followed by the prefill's gap"
