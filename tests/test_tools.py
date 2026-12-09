"""`jepa.mind.tools`: the six tools, the call format and the arithmetic, with no model anywhere.

Row **A17** (`docs/plan/endgame.md`, decision 25). Three things are worth pinning without a GPU
and all three are here:

* **the schemas**, because the chat template dumps them verbatim into the system message and a
  schema that is wrong is a tool the model cannot call at all;
* **the parser**, because the row's first bar is that a call the model did not make is never
  credited -- so a block that does not parse must come back as an error and never as a call with
  a guessed name;
* **the evaluator**, because ``calculate`` takes a string written by a language model and the
  difference between an ``ast`` walk and ``eval`` is the difference between a refusal and a
  shell.

The `FakeMind` below is the whole of what a tool touches on a `system.Mind` -- ``explain``,
``tell`` and ``forget`` -- so what is tested here is the tools, and `tests/test_mind_system.py`
tests that the real ``Mind`` is reached. Nothing imports torch.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind.tools import (MAX_EXPONENT, MAX_EXPRESSION_CHARS, MAX_EXPRESSION_DEPTH,  # noqa: E402
                             MAX_RECALL_K, MAX_RESULT_BITS, TOOL_NAMES, ToolBox, ToolError,
                             check_arguments, parse_tool_calls, render_number, safe_eval,
                             strip_tool_calls, tool_counts)
from jepa.mind.types import Recall, WriteResult  # noqa: E402

TODAY = dt.date(2026, 9, 21)


class FakeMind:
    """The three methods a tool reaches, and a record of what it was asked.

    ``entries`` is ``id -> (store, sim, where, reconstruction)``, which is exactly the shape
    `Mind.explain` returns rows in. The reconstructions are strings because that is what comes out
    of the reader's mouth; nothing here holds the sentence an entry was written from, for the
    reason `src/jepa/mind/types.py` gives.
    """

    def __init__(self, entries: dict | None = None, *, verdict: str = "stored"):
        self.entries = dict(entries or {})
        self.verdict = verdict
        self.asked: list[tuple[str, int | None]] = []
        self.told: list[str] = []
        self.forgotten: list[int] = []
        self.next_id = max(self.entries, default=0) + 1

    def explain(self, question: str, *, k=None, hops=None):
        self.asked.append((question, k))
        rows = []
        for eid, (store, sim, where, text) in self.entries.items():
            z = np.zeros((1, 4), dtype=np.float16)
            rows.append((Recall(entry_id=eid, sim=sim, store=store, latents=z, t_first=0, t_last=eid), text, where))
        return rows[:k] if k else rows

    def tell(self, text: str, *, source=None):
        self.told.append(text)
        eid, self.next_id = self.next_id, self.next_id + 1
        return [WriteResult(action=self.verdict, entry_id=None if self.verdict == "rejected" else eid,
                            surprise=0.5, worth=0.9)]

    def forget(self, entry_id: int) -> bool:
        self.forgotten.append(int(entry_id))
        return int(entry_id) in self.entries


def box(entries=None, **kw) -> ToolBox:
    """A `ToolBox` over a `FakeMind`, with the clock injected so ``today`` is a fixed date."""
    kw.setdefault("clock", lambda: TODAY)
    return ToolBox(FakeMind(entries if entries is not None else ENTRIES, **{}), **kw)


ENTRIES = {3: ("fast", 0.83, "hop 1", "My landlady is called Ondrea Tallowfield."),
           7: ("slow", 0.61, "hop 2 via #3", "The letterbox cost 148 pounds.")}


# --------------------------------------------------------------------------------------
# The schemas: what the chat template is handed
# --------------------------------------------------------------------------------------

def test_the_six_tools_are_the_rows_six_and_each_schema_is_json_the_template_can_dump():
    """Qwen2.5's template writes ``{{- tool | tojson }}`` into the system message, so a schema
    that is not JSON-serialisable is a crash at generation time and a schema that is missing a
    field is a tool the model will never call correctly."""
    tools = box()
    assert tools.names == list(TOOL_NAMES)
    for schema in tools.schemas():
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["name"] in TOOL_NAMES and fn["description"].strip()
        params = fn["parameters"]
        assert params["type"] == "object"
        assert set(params["required"]) <= set(params["properties"])
        for spec in params["properties"].values():
            assert spec["type"] in ("string", "integer") and spec["description"].strip()
        # What the template does to it, and the model sees.
        assert json.loads(json.dumps(schema)) == schema


def test_the_schemas_say_which_arguments_are_required_and_which_are_not():
    fns = {s["function"]["name"]: s["function"]["parameters"] for s in box().schemas()}
    assert fns["recall"]["required"] == ["query"] and "k" in fns["recall"]["properties"]
    assert fns["remember"]["required"] == ["text"]
    assert fns["forget"]["required"] == ["entry_id"]
    assert fns["forget"]["properties"]["entry_id"]["type"] == "integer"
    assert fns["today"]["properties"] == {} and fns["today"]["required"] == []


# --------------------------------------------------------------------------------------
# The six, against a fake `Mind`
# --------------------------------------------------------------------------------------

def test_recall_returns_the_reconstructions_with_the_ids_forget_needs():
    tools = box()
    said = tools.recall("the landlady")
    assert said.splitlines() == ["#3: My landlady is called Ondrea Tallowfield.",
                                 "#7: The letterbox cost 148 pounds."]
    # The ids are there so that a `forget` call two turns later has something to name.
    assert "#3" in said and tools.mind.asked == [("the landlady", 4)]


def test_recall_takes_k_and_keeps_it_inside_what_the_reader_can_hold():
    tools = box()
    assert tools.recall("the landlady", k=1).splitlines() == ["#3: My landlady is called Ondrea Tallowfield."]
    tools.recall("the landlady", k=99)
    tools.recall("the landlady", k=0)
    assert [k for _, k in tools.mind.asked] == [1, MAX_RECALL_K, 1]


def test_recall_says_so_when_the_memory_holds_nothing_rather_than_returning_an_empty_string():
    """An empty tool response reads to a model as a failure of the tool; a sentence reads as an
    answer, which is what it is -- the memory was asked and it holds nothing."""
    assert "nothing" in box({}).recall("my dentist").lower()


def test_remember_writes_through_tell_and_returns_the_gates_own_verdict():
    kept = box()
    assert kept.remember("The boiler was serviced in March.") == "Stored as #8."
    assert kept.mind.told == ["The boiler was serviced in March."]

    refused = ToolBox(FakeMind(ENTRIES, verdict="rejected"), clock=lambda: TODAY)
    said = refused.remember("The boiler was serviced in March.")
    assert "not worth keeping" in said and "not stored" in said
    # The line still went through `tell`: the gate is what refused it, not this module.
    assert refused.mind.told == ["The boiler was serviced in March."]

    again = ToolBox(FakeMind(ENTRIES, verdict="strengthened"), clock=lambda: TODAY)
    assert "strengthened" in again.remember("The boiler was serviced in March.")


def test_remember_refuses_an_empty_line_rather_than_writing_one():
    with pytest.raises(ToolError, match="something to store"):
        box().remember("   ")


def test_forget_deletes_by_id_and_says_when_there_was_nothing_there():
    tools = box()
    assert tools.forget(3) == "Entry #3 is gone."
    assert tools.forget(11) == "There is no live entry #11."
    assert tools.mind.forgotten == [3, 11]


def test_explain_says_where_each_entry_came_from_and_recall_does_not():
    """The two tools differ by exactly this: ``recall`` is the words, ``explain`` is the
    provenance -- which store, how close, which round -- which is what "how do you know that?"
    is asking for."""
    said = box().explain("the landlady")
    assert said.splitlines()[0] == "#3 (fast, cosine 0.83, hop 1): My landlady is called Ondrea Tallowfield."
    assert "hop 2 via #3" in said.splitlines()[1]
    assert "cosine" not in box().recall("the landlady")


def test_explain_says_so_when_nothing_reaches_the_question():
    assert "nothing" in box({}).explain("my dentist").lower()


def test_today_reads_the_injected_clock_and_nothing_else():
    """Injected so a transcript is reproducible and a test is not a calendar. A callable and not a
    date, so a conversation that crosses midnight says what the day actually is."""
    assert box().today() == "2026-09-21 (Monday)"
    days = iter([dt.date(2026, 9, 21), dt.date(2026, 9, 22)])
    walking = ToolBox(FakeMind(ENTRIES), clock=lambda: next(days))
    assert walking.today().startswith("2026-09-21") and walking.today().startswith("2026-09-22")
    broken = ToolBox(FakeMind(ENTRIES), clock=lambda: "tuesday")
    with pytest.raises(ToolError, match="not a date"):
        broken.today()


# --------------------------------------------------------------------------------------
# `calculate`: an ast walk over a whitelist, and never `eval`
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("expression,want", [
    ("148 + 92", 240),
    ("148 + 92 + 36", 276),
    ("(148 + 92 + 36) / 3", 92.0),
    ("17*3", 51),
    ("100 - 7 - 7", 86),
    ("7 // 2", 3),
    ("7 % 2", 1),
    ("2 ** 10", 1024),
    ("-3 + 4", 1),
    ("+5", 5),
    ("2 * (3 + 4)", 14),
    ("1.5 * 4", 6.0),
    ("365 - 292", 73),
])
def test_the_evaluator_computes_the_arithmetic_a_told_life_asks_for(expression, want):
    assert safe_eval(expression) == want


@pytest.mark.parametrize("expression,because", [
    ("__import__('os').system('ls')", "Call"),
    ("(1).__class__", "Attribute"),
    ("9**99999", "exponent"),
    ("(10**60)**60", "bits"),
    ("open('x')", "Call"),
    ("x + 1", "Name"),
    ("'a' * 99", "not a number"),
    ("[1, 2][0]", "not allowed"),
    ("1 if 2 else 3", "IfExp"),
    ("1 == 1", "not allowed"),
    ("1+(" * 14 + "1" + ")" * 14, "nested"),
    ("1 +", "not an arithmetic expression"),
    ("(1 + 2", "not an arithmetic expression"),
    ("1 / 0", "divides by zero"),
    ("", "empty"),
])
def test_the_evaluator_refuses_everything_that_is_not_arithmetic(expression, because):
    """Each of these is a string a language model can write into an argument. None of them may
    reach `eval`, an import, a file or a ten-thousand-digit integer, and each refusal says what
    was wrong in a sentence the model can act on."""
    with pytest.raises(ToolError) as exc:
        safe_eval(expression)
    assert because in str(exc.value)


def test_the_three_caps_are_the_ones_the_module_declares():
    """The caps are read off the constants, so a test cannot pass by agreeing with a number that
    was changed in the body and not in the docstring."""
    with pytest.raises(ToolError, match=f"at most {MAX_EXPRESSION_CHARS}"):
        safe_eval("1 + " * (MAX_EXPRESSION_CHARS // 2) + "1")
    # Depth is the *tree's*: parentheses leave no node behind, so this is nested addition.
    deep = MAX_EXPRESSION_DEPTH + 2
    with pytest.raises(ToolError, match=f"more than {MAX_EXPRESSION_DEPTH} deep"):
        safe_eval("1+(" * deep + "1" + ")" * deep)
    with pytest.raises(ToolError, match=f"limit of {MAX_EXPONENT}"):
        safe_eval(f"2 ** {MAX_EXPONENT + 1}")
    assert safe_eval(f"2 ** {MAX_EXPONENT}") == 2 ** MAX_EXPONENT
    with pytest.raises(ToolError, match=f"at most {MAX_RESULT_BITS}"):
        safe_eval(f"(2 ** {MAX_EXPONENT}) ** {MAX_EXPONENT}")


def test_a_number_is_rendered_as_a_person_would_write_it():
    assert render_number(240) == "240"
    assert render_number(92.0) == "92"
    assert render_number(1.5) == "1.5"
    assert box().calculate("(148 + 92 + 36) / 3") == "92"


# --------------------------------------------------------------------------------------
# `run`: the one entry point, which never raises
# --------------------------------------------------------------------------------------

def test_run_records_the_tool_the_arguments_the_result_and_no_error():
    tools = box()
    said, record = tools.run("calculate", {"expression": "148 + 92"})
    assert said == "240"
    assert record == {"name": "calculate", "arguments": {"expression": "148 + 92"}, "result": "240",
                      "error": None, "ran": True}
    assert tools.info["counts"]["calculate"] == 1 and tools.info["n_calls"] == 1 and tools.info["n_errors"] == 0


def test_run_refuses_a_name_there_is_no_tool_for_and_names_the_ones_there_are():
    tools = box()
    said, record = tools.run("search_the_web", {"q": "weather"})
    assert "no tool called 'search_the_web'" in said and "recall" in said and "today" in said
    assert record["error"] == said and record["result"] == said and record["ran"] is True
    assert tools.info["n_errors"] == 1 and tools.info["counts"]["recall"] == 0


@pytest.mark.parametrize("name,arguments,because", [
    ("calculate", {}, "needs 'expression'"),
    ("calculate", {"expr": "1+1"}, "no argument 'expr'"),
    ("calculate", {"expression": 17}, "must be a string"),
    ("recall", {"query": "x", "k": "three"}, "must be a whole number"),
    ("recall", {"query": "x", "k": None}, "must be a whole number"),
    ("forget", {"entry_id": "a lot"}, "must be a whole number"),
    ("today", {"when": "now"}, "no arguments"),
])
def test_run_refuses_arguments_that_do_not_fit_before_the_tool_is_entered(name, arguments, because):
    tools = box()
    said, record = tools.run(name, arguments)
    assert because in said and record["error"] == said
    # Nothing was written, nothing was deleted, nothing was looked up.
    assert tools.mind.told == [] and tools.mind.forgotten == [] and tools.mind.asked == []


def test_run_takes_a_whole_number_written_as_a_string_because_that_is_still_a_number():
    tools = box()
    said, record = tools.run("forget", {"entry_id": "3"})
    assert said == "Entry #3 is gone." and record["error"] is None


def test_run_reports_a_tool_that_fails_by_name_and_not_as_a_traceback():
    """A traceback in a ``<tool_response>`` is a paragraph of this repository's source code in
    front of a language model. What goes back is one sentence naming the tool and the fault."""
    class Broken(FakeMind):
        def explain(self, question, *, k=None, hops=None):
            raise RuntimeError("the reader is not loaded")

    tools = ToolBox(Broken(ENTRIES), clock=lambda: TODAY)
    said, record = tools.run("recall", {"query": "the landlady"})
    assert said == "recall failed: RuntimeError: the reader is not loaded"
    assert record["error"] == said and "Traceback" not in said and record["ran"] is True


def test_check_arguments_is_where_the_types_are_decided_and_it_is_shared():
    tool = box().tools["recall"]
    assert check_arguments(tool, {"query": "x", "k": 2}) == {"query": "x", "k": 2}
    assert check_arguments(tool, {"query": "x", "k": "2"}) == {"query": "x", "k": 2}
    with pytest.raises(ToolError):
        check_arguments(tool, {"query": "x", "k": True})


def test_a_box_refuses_a_recall_width_it_could_never_honour():
    with pytest.raises(ValueError, match="between 1 and"):
        ToolBox(FakeMind(ENTRIES), k=99)


# --------------------------------------------------------------------------------------
# The call format: what the model wrote, and nothing else
# --------------------------------------------------------------------------------------

def test_one_call_is_read_out_of_the_models_own_output_with_its_arguments():
    said = ('Let me look that up.\n<tool_call>\n{"name": "recall", "arguments": {"query": "the landlady"}}\n'
            "</tool_call>")
    calls, errors = parse_tool_calls(said)
    assert errors == []
    assert [(c.name, c.arguments) for c in calls] == [("recall", {"query": "the landlady"})]
    assert strip_tool_calls(said) == "Let me look that up."


def test_two_calls_in_one_reply_are_two_calls_in_order():
    said = ('<tool_call>\n{"name": "today", "arguments": {}}\n</tool_call>\n'
            '<tool_call>\n{"name": "calculate", "arguments": {"expression": "1+1"}}\n</tool_call>')
    calls, errors = parse_tool_calls(said)
    assert [c.name for c in calls] == ["today", "calculate"] and errors == []
    assert strip_tool_calls(said) == ""


def test_arguments_written_as_a_json_string_are_still_arguments_and_a_missing_one_is_empty():
    calls, errors = parse_tool_calls('<tool_call>{"name": "calculate", "arguments": "{\\"expression\\": \\"2+2\\"}"}'
                                     "</tool_call>")
    assert errors == [] and calls[0].arguments == {"expression": "2+2"}
    calls, errors = parse_tool_calls('<tool_call>{"name": "today"}</tool_call>')
    assert errors == [] and calls[0].arguments == {}


@pytest.mark.parametrize("said,because", [
    ('<tool_call>\n{oops}\n</tool_call>', "not valid JSON"),
    ('<tool_call>\n{"arguments": {"query": "x"}}\n</tool_call>', 'must be an object with a "name"'),
    ('<tool_call>\n["recall", "x"]\n</tool_call>', 'must be an object with a "name"'),
    ('<tool_call>\n{"name": "recall", "arguments": "the landlady"}\n</tool_call>', "must be a JSON object"),
    ('<tool_call>\n{"name": "recall", "arguments": ', "never closed"),
])
def test_a_block_that_cannot_be_read_is_an_error_and_never_a_call_with_a_guessed_name(said, because):
    """Row A17's first bar, at the one place it can be enforced: nothing that is not a readable
    call comes out of here as a call, so a record can only ever hold something the model wrote."""
    calls, errors = parse_tool_calls(said)
    assert calls == [] and len(errors) == 1 and because in errors[0]


def test_prose_with_no_call_in_it_is_prose():
    calls, errors = parse_tool_calls("Your landlady is called Ondrea Tallowfield.")
    assert calls == [] and errors == []
    assert strip_tool_calls("Your landlady is called Ondrea Tallowfield.") == \
        "Your landlady is called Ondrea Tallowfield."


def test_the_tool_count_is_of_calls_that_ran_and_of_nothing_else():
    """The count a transcript reports. A call the budget refused is in the records and is not
    counted, because the row credits what happened and not what was asked for."""
    records = [{"name": "recall", "ran": True, "error": None},
               {"name": "recall", "ran": True, "error": None},
               {"name": "calculate", "ran": True, "error": "that divides by zero"},
               {"name": "today", "ran": False, "error": "the turn's budget of 3 tool calls was spent"}]
    counts = tool_counts(records)
    assert counts["recall"] == 2 and counts["calculate"] == 1 and counts["today"] == 0
    assert set(counts) == set(TOOL_NAMES)
    assert tool_counts([]) == {name: 0 for name in TOOL_NAMES}
