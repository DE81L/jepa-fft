"""Row A45's toolbox (`jepa.mind.tools`): A17's three fixes behind a `ToolProtocol`, and the call-body grammar.

What each test would catch:
* ``forget`` deleting on a guess: an ambiguous pair deleted (the mutant: `FORGET_MARGIN` at 0 deletes the best of
  two near-equal matches), nothing above the floor deleted anyway, an entry this turn created found first, an
  older entry the turn only strengthened or changed in place left out (the mutant: every id the turn wrote left
  out, as built), an id in the message the model reads;
* an id anywhere the fixed box speaks (the second fix);
* a call-shaped reply that missed its tags still dropped, a JSON object that is not a call taken for one, a
  repair with the protocol off;
* a grammar that lets a body through that the parser or the argument check would refuse, or refuses one the
  template itself writes; a token masker that disagrees with reading every token through the automaton.
"""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind.tools import (CALL_CLOSE, CALL_OPEN, FORGET_MARGIN, MAX_ARGUMENT_CHARS,  # noqa: E402
                             MAX_EXPRESSION_CHARS, PROMPT_TOOL_CENTRIC, CallGrammar, TokenMasker, ToolBox,
                             ToolProtocol, check_arguments, created_this_turn, parse_tool_calls,
                             strip_tool_calls)
from jepa.mind.types import Recall, WriteResult  # noqa: E402

TODAY = dt.date(2026, 10, 3)


class FakeMind:
    """`Mind`'s four faces a tool reaches -- ``explain``, ``tell``, ``forget`` and the recall floor -- and
    ``last_turn``, whose writes `ToolBox.resolve` leaves out."""

    min_sim = 0.5

    def __init__(self, entries: dict) -> None:
        self.entries = dict(entries)
        self.forgotten: list[int] = []
        self.asked: list = []
        self.last_turn: dict = {"writes": []}

    def explain(self, question, *, k=None, hops=None):
        self.asked.append((question, k, hops))
        rows = [(Recall(entry_id=e, sim=s, store="fast", latents=np.zeros((1, 2), np.float16), t_first=0, t_last=e),
                 text, where) for e, (s, text, where) in sorted(self.entries.items(), key=lambda kv: -kv[1][0])]
        return rows[:k] if k else rows

    def tell(self, text, *, source=None):
        return [WriteResult(action="stored", entry_id=21, surprise=0.5, worth=0.9),
                WriteResult(action="updated", entry_id=4, surprise=0.5, worth=0.9)]

    def forget(self, entry_id):
        self.forgotten.append(int(entry_id))
        return self.entries.pop(int(entry_id), None) is not None


def fixed(entries) -> ToolBox:
    return ToolBox(FakeMind(entries), clock=lambda: TODAY, protocol=ToolProtocol(fixes=True))


LIDO = {4: (0.82, "I swim at the Ladywell lido every Saturday.", "hop 1"),
        9: (0.55, "My gym is on Brook Street.", "hop 2 via #4")}


# ----- the first fix: forget by its words --------------------------------------------------------------------

def test_forget_takes_words_and_deletes_the_one_best_match():
    box = fixed(LIDO)
    fn = {s["function"]["name"]: s["function"] for s in box.schemas()}["forget"]
    assert fn["parameters"]["required"] == ["text"] and fn["parameters"]["properties"]["text"]["type"] == "string"
    said, record = box.run("forget", {"text": "what I said about the lido"})
    assert box.mind.forgotten == [4] and record["error"] is None and record["deleted"] == 4
    assert said == 'Deleted the memory that said: "I swim at the Ladywell lido every Saturday."'
    assert not re.search(r"#\d|\b4\b", said), "an id reached the model"
    assert box.mind.asked[-1][1:] == (4, 1), "the resolution is one recall round of FORGET_K"


def test_forget_refuses_two_near_equal_matches_and_names_both_by_their_words():
    """The mutant (`FORGET_MARGIN` at 0) deletes the first of the two and this test fails."""
    near = {4: (0.80, "My brother lives in Leeds.", "hop 1"),
            5: (0.80 - FORGET_MARGIN / 2, "My brother works in Leeds.", "hop 1")}
    box = fixed(near)
    said, record = box.run("forget", {"text": "my brother in Leeds"})
    assert box.mind.forgotten == [] and record["error"] == said and record["deleted"] is None
    assert '"My brother lives in Leeds."' in said and '"My brother works in Leeds."' in said
    assert record["resolved"]["ambiguous"] is True and record["resolved"]["target"] is None
    # Far enough apart, the best is the one meant.
    apart = {4: (0.80, "My brother lives in Leeds.", "hop 1"), 5: (0.80 - FORGET_MARGIN, "x", "hop 1")}
    box = fixed(apart)
    box.run("forget", {"text": "my brother in Leeds"})
    assert box.mind.forgotten == [4]


def test_forget_deletes_nothing_under_the_floor_and_never_what_this_turn_wrote():
    box = fixed({4: (0.49, "Something barely related.", "hop 1")})
    said, record = box.run("forget", {"text": "the lido"})
    assert box.mind.forgotten == [] and "nothing was deleted" in said and record["error"] == said
    box = fixed(LIDO)
    box.mind.last_turn = {"writes": [{"entry_id": 4, "action": "stored", "sentence": "Forget the lido, it's shut."}]}
    said, record = box.run("forget", {"text": "the lido"})
    assert record["resolved"]["excluded_this_turn"] == [4]
    assert box.mind.forgotten == [9], "this turn's own entry was found first"


@pytest.mark.parametrize("action, eid, ids_from, left_out", [
    ("stored", 4, 4, True),          # made by this turn
    ("strengthened", 4, 9, False),   # a repeat of an older memory: still the user's to forget
    ("updated", 4, 9, False),        # changed in place: the id is older than the turn
    ("updated", 9, 9, True),         # a change to a consolidated entry: a new id, issued this turn
    ("updated", 9, None, False),     # no counter recorded: read as in place
])
def test_forget_leaves_out_only_what_this_turn_created(action, eid, ids_from, left_out):
    """Amended 2026-10-04 (`tools.created_this_turn`): the built rule left out every id the turn wrote, so a repeat
    that strengthened the entry meant could never be forgotten."""
    turn = {"writes": [{"entry_id": eid, "action": action, "sentence": "x"}], "ids_from": ids_from}
    assert (eid in created_this_turn(turn)) is left_out
    box = fixed({eid: (0.82, "I swim at the Ladywell lido every Saturday.", "hop 1")})
    box.mind.last_turn = turn
    box.run("forget", {"text": "the lido"})
    assert box.mind.forgotten == ([] if left_out else [eid])


def test_an_empty_forget_is_refused_before_any_recall():
    box = fixed(LIDO)
    said, record = box.run("forget", {"text": "  "})
    assert record["error"] and box.mind.asked == [] and box.mind.forgotten == []


# ----- the second fix: one scheme, the words -----------------------------------------------------------------

def test_no_fixed_tool_prints_an_id():
    box = fixed(LIDO)
    for name, args in (("recall", {"query": "lido"}), ("explain", {"question": "where do I swim?"}),
                       ("remember", {"text": "The boiler was serviced in March."})):
        said, record = box.run(name, args)
        assert record["error"] is None and not re.search(r"#\d", said), (name, said)
    said, record = box.run("explain", {"question": "x"})
    assert "hop 2 via another memory" in said
    _, record = box.run("remember", {"text": "The boiler was serviced in March."})
    assert record["written"] == [{"entry_id": 21, "action": "stored"}, {"entry_id": 4, "action": "updated"}]
    assert record["actions"] == ["stored", "updated"]
    assert all("id" not in s["function"]["description"].split() for s in box.schemas())
    # The mutant reading: the A17 box prints the ids the second fix takes away.
    a17 = ToolBox(FakeMind(LIDO), clock=lambda: TODAY)
    assert re.search(r"#\d", a17.run("recall", {"query": "lido"})[0])
    assert "written" not in a17.run("remember", {"text": "x"})[1], "an A17 record gained a field"


def test_the_protocol_is_named_in_info_only_when_given():
    assert "protocol" not in ToolBox(FakeMind(LIDO)).info
    box = ToolBox(FakeMind(LIDO), protocol=ToolProtocol(grammar=True, prompt=PROMPT_TOOL_CENTRIC))
    assert box.info["protocol"] == {"fixes": False, "grammar": True, "prompt": "tool-centric"}
    assert box.info["head"] is None
    with pytest.raises(ValueError):
        ToolProtocol(prompt="memory-free")
    with pytest.raises(ValueError, match="ToolProtocol"):
        ToolBox(FakeMind(LIDO), head=object())


# ----- the third fix: a call that missed its tags --------------------------------------------------------------

NAMES = ["recall", "remember", "forget", "explain", "calculate", "today"]


@pytest.mark.parametrize("text", [
    'Sure, noting that. {"name": "remember", "arguments": {"text": "The boiler was serviced."}}',
    '```json\n{"name": "remember", "arguments": {"text": "The boiler was serviced."}}\n```',
    'ok {"name": "remember", "parameters": "{\\"text\\": \\"The boiler was serviced.\\"}"} done',
    f'{CALL_OPEN}\n{{"name": "remember", "arguments": {{"text": "The boiler was serviced."}}}}',
])
def test_a_call_that_missed_its_tags_is_repaired(text):
    calls, errors = parse_tool_calls(text, repair=True, names=NAMES)
    assert errors == [] and len(calls) == 1 and calls[0].repaired
    assert (calls[0].name, calls[0].arguments) == ("remember", {"text": "The boiler was serviced."})
    left = strip_tool_calls(text, repair=True, names=NAMES)
    assert "remember" not in left and "{" not in left and "```" not in left
    # The mutant: with the repair off (A17's parser) it is prose, or a dangling tag.
    off, _ = parse_tool_calls(text)
    assert off == []


@pytest.mark.parametrize("text", [
    'Here is a person: {"name": "Bob", "arguments": {"age": 3}}',      # not a tool's name
    'The schema is {"name": "remember"}',                              # no arguments
    'A list: {"name": "remember", "arguments": ["x"]}',                # arguments not an object
    "No JSON at all.",
])
def test_json_that_is_not_a_call_stays_prose(text):
    calls, errors = parse_tool_calls(text, repair=True, names=NAMES)
    assert calls == [] and errors == []
    assert strip_tool_calls(text, repair=True, names=NAMES) == strip_tool_calls(text)


def test_a_tagged_call_is_read_as_before_and_no_repair_reaches_past_it():
    text = (f'{CALL_OPEN}{{"name": "today", "arguments": {{}}}}{CALL_CLOSE} and also '
            '{"name": "remember", "arguments": {"text": "x"}}')
    calls, errors = parse_tool_calls(text, repair=True, names=NAMES)
    assert [c.name for c in calls] == ["today"] and not calls[0].repaired and errors == []


# ----- the grammar -------------------------------------------------------------------------------------------

def schemas(fixes: bool = True) -> list[dict]:
    return ToolBox(FakeMind(LIDO), protocol=ToolProtocol(fixes=fixes)).schemas()


GOOD = ['{"name": "today", "arguments": {}}',
        '\n{"name": "recall", "arguments": {"query": "the lido"}}\n',
        '{"name": "recall", "arguments": {"k": 3, "query": "x"}}',
        '{"name": "calculate", "arguments": {"expression": "(148 + 92) / 2"}}',
        '{"name": "remember", "arguments": {"text": "She said \\"hi\\" \\u00e9 \\n twice"}}',
        '{"name": "forget", "arguments": {"text": "what I said about the lido"}}']
BAD = ['{"name": "recal", "arguments": {}}',                                  # no such tool
       '{"name": "recall", "arguments": {}}',                                 # required query missing
       '{"name": "recall", "arguments": {"query": "x", "query": "y"}}',       # a key twice
       '{"name": "recall", "arguments": {"topic": "x"}}',                     # no such argument
       '{"name": "recall", "arguments": {"query": ""}}',                      # empty
       '{"name": "recall", "arguments": {"query": 3}}',                       # wrong type
       '{"name": "recall", "arguments": {"query": "x", "k": "3"}}',           # an integer as a string
       '{"name": "recall", "arguments": {"query": "a\nb"}}',                  # a raw control character
       '{"name": "recall", "arguments": {"query": "x", "k": 03}}',            # a leading zero
       '{"name":"recall", "arguments": {"query": "x"}}',                      # the template's separators only
       '{"name": "forget", "arguments": {"entry_id": 1}}',                    # the A17 argument, under the fixes
       '\n\n{"name": "today", "arguments": {}}']                             # one newline at most


@pytest.mark.parametrize("body", GOOD)
def test_the_grammar_takes_what_the_template_writes_and_the_parser_reads_it(body):
    g = CallGrammar(schemas())
    state = g.feed(g.start(), body + CALL_CLOSE)
    assert CallGrammar.closed(state), body
    (call,), errors = parse_tool_calls(CALL_OPEN + body + CALL_CLOSE)
    tool = ToolBox(FakeMind(LIDO), protocol=ToolProtocol(fixes=True)).tools[call.name]
    assert errors == [] and check_arguments(tool, call.arguments) is not None


@pytest.mark.parametrize("body", BAD)
def test_the_grammar_refuses_a_body_the_box_would_refuse(body):
    g = CallGrammar(schemas())
    assert not CallGrammar.closed(g.feed(g.start(), body + CALL_CLOSE)), body


def test_string_caps_hold():
    g = CallGrammar(schemas())
    long_q = '{"name": "recall", "arguments": {"query": "' + "a" * MAX_ARGUMENT_CHARS + '"}}'
    assert g.feed(g.start(), long_q) is not None
    assert g.feed(g.start(), long_q.replace('a"', 'aa"', 1)) is None
    expr = '{"name": "calculate", "arguments": {"expression": "' + "1" * (MAX_EXPRESSION_CHARS + 1)
    assert g.feed(g.start(), expr) is None


def random_body(g: CallGrammar, rng: random.Random) -> str:
    """A random walk through the grammar to a closed call: a random allowed character at each step, with
    letters, digits, spaces, escapes and a non-ASCII character inside strings."""
    pool = [chr(c) for c in range(0x20, 0x7F)] + ["\n", "é", "日"]
    state, out = g.start(), []
    for _ in range(2000):
        if CallGrammar.closed(state):
            return "".join(out)
        room = CallGrammar.string_room(state)
        options = [c for c in pool if g.step(state, c) is not None]
        if room is not None and room > 20 and '"' in options and rng.random() < 0.8:
            options = [c for c in options if c != '"']
        ch = rng.choice(options)
        state = g.step(state, ch)
        out.append(ch)
    raise AssertionError("no closed call within 2000 characters")


def test_every_body_the_grammar_closes_is_one_call_the_box_accepts():
    g = CallGrammar(schemas())
    box = ToolBox(FakeMind(LIDO), protocol=ToolProtocol(fixes=True))
    rng = random.Random(0)
    seen = set()
    for _ in range(300):
        body = random_body(g, rng)
        calls, errors = parse_tool_calls(CALL_OPEN + body)
        assert errors == [] and len(calls) == 1, body
        check_arguments(box.tools[calls[0].name], calls[0].arguments)
        seen.add(calls[0].name)
    assert seen == set(NAMES)


TOY = ["", "<eos>", '{"', "name", '": "', "recall", "today", '", "', "arguments", '": {', "query", '"}}',
       "}}", "the", " lido", '"', "\n", CALL_CLOSE, "re", "call", '"x', 'a"b', "\\", "\\n", "é", "{", "}",
       ", ", ": ", "k", "3", "<think>", "x" * 205, "�"]


def test_the_masker_is_reading_every_token_through_the_automaton():
    """`TokenMasker.allowed` against the brute force -- every non-special token read through the automaton from
    the state -- at every state of many random walks."""
    g = CallGrammar(schemas())
    specials = {0, 1, 17, 31}
    m = TokenMasker(g, TOY, specials=specials, close_id=17)
    rng = random.Random(1)
    checked = 0
    for _ in range(40):
        body = random_body(g, rng)
        state = g.start()
        for ch in body:
            room, ids = m.allowed(state)
            got = set(ids) | ({i for i in m.plain if len(TOY[i]) <= room} if room is not None else set())
            want = {i for i, t in enumerate(TOY) if i not in specials and t and g.feed(state, t) is not None}
            if CallGrammar.done(state):
                want.add(17)        # the close tag's own token: after a whole body, never inside a string
            assert got == want, (body, state)
            checked += 1
            state = g.step(state, ch)
    assert checked > 1000


def test_the_grammar_needs_tools_of_types_it_knows():
    with pytest.raises(ValueError):
        CallGrammar([])
    with pytest.raises(ValueError, match="no rule"):
        CallGrammar([{"type": "function", "function": {"name": "x", "parameters": {
            "type": "object", "properties": {"n": {"type": "number"}}, "required": []}}}])
    # A17's box, unfixed, is a grammar too (forget by id, an integer).
    g = CallGrammar(schemas(fixes=False))
    assert CallGrammar.closed(g.feed(g.start(), '{"name": "forget", "arguments": {"entry_id": 12}}' + CALL_CLOSE))
    assert json.loads('{"name": "forget", "arguments": {"entry_id": 12}}')["arguments"]["entry_id"] == 12
