"""Row A39: the chat route's history measured in tokens, and its own token budget.

What each test would catch: a budget that cuts a turn in half or leaves a hole in the window, a
budget that leaks into the ask route (the told-fact rows' prompt), a budget with nothing to count
with that silently keeps everything, and a route budget that outlives its call.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind import bridge as B  # noqa: E402
from jepa.mind.bridge import (CUT_STOP, CUT_TOKENS, DEFAULT_HISTORY, TextBridge,  # noqa: E402
                              build_chat_messages, build_messages, kept_turns)


def words(text: str) -> int:
    return len(str(text).split())


# Five turns, each 2 + 3 = 5 words.
HISTORY = [(f"user {i}", f"reply number {i}") for i in range(5)]


def test_without_a_budget_the_window_is_the_turn_count_alone():
    assert kept_turns(HISTORY, 3) == HISTORY[-3:]
    assert kept_turns(HISTORY, 3, max_tokens=None, count=words) == HISTORY[-3:]


def test_the_budget_keeps_whole_turns_newest_first_and_stops_at_the_first_that_does_not_fit():
    assert kept_turns(HISTORY, 6, max_tokens=10, count=words) == HISTORY[-2:]
    assert kept_turns(HISTORY, 6, max_tokens=14, count=words) == HISTORY[-2:], "a turn is never cut in half"
    assert kept_turns(HISTORY, 6, max_tokens=15, count=words) == HISTORY[-3:]
    assert kept_turns(HISTORY, 6, max_tokens=0, count=words) == []
    # A long turn in the middle ends the window there: no older, shorter turn is pulled in past it.
    gap = HISTORY[:2] + [("a long one", " ".join(["w"] * 40))] + HISTORY[3:]
    assert kept_turns(gap, 6, max_tokens=12, count=words) == HISTORY[3:]
    # The turn count stays the ceiling.
    assert kept_turns(HISTORY, 2, max_tokens=1000, count=words) == HISTORY[-2:]


def test_a_budget_with_nothing_to_count_with_is_refused():
    with pytest.raises(ValueError):
        kept_turns(HISTORY, 6, max_tokens=10)
    bridge = TextBridge(generate_fn=lambda m: "ok")
    with pytest.raises(ValueError):
        bridge.count_history("two words")
    with pytest.raises(ValueError):
        bridge.history_tokens = -1
    with pytest.raises(ValueError):
        bridge.chat_max_new_tokens = 0


def recorder(reply: str = "Fine."):
    seen: list[list[dict]] = []

    def generate(messages):
        seen.append(messages)
        return reply
    return seen, generate


def test_the_chat_route_is_budgeted_and_the_ask_route_is_not():
    seen, generate = recorder()
    bridge = TextBridge(generate_fn=generate, count_tokens=words, grounding=0.0)
    bridge.history_tokens = 10
    bridge.chat("hello there", [], HISTORY)
    bridge.answer("where do I live?", [], HISTORY)
    chat, ask = seen
    assert chat == build_chat_messages("hello there", [], HISTORY[-2:], model_name=bridge.model_id)
    assert ask == build_messages("where do I live?", [], HISTORY), "the budget reached the ask route"


def test_off_the_chat_prompt_is_what_it_always_was():
    seen, generate = recorder()
    bridge = TextBridge(generate_fn=generate, count_tokens=words)
    bridge.chat("hello there", [], HISTORY * 2)
    assert seen[0] == build_chat_messages("hello there", [], (HISTORY * 2)[-DEFAULT_HISTORY:],
                                          model_name=bridge.model_id)
    assert "history_tokens" not in bridge.info and "chat_max_new_tokens" not in bridge.info


OLD_RULE = ("Do what is asked or reply to the conversation, naturally, in at most three short sentences "
            "of plain text, with no lists or headings.")


def test_the_a39_settings_lift_the_three_sentence_rule_and_off_the_prompt_is_todays():
    """Row A39's amendment (manager, 2026-09-30): off, today's system message byte for byte; with
    a chat budget, the long-answer rule in its place and nothing else changed. A history budget or
    a stream alone changes nothing: a stream is how a reply is shown, not what it says."""
    seen, generate = recorder()
    bridge = TextBridge(generate_fn=generate)
    bridge.chat("hello", [])
    bridge.history_tokens = 1000
    bridge.count_tokens = words
    bridge.chat("hello", [])  # a history budget alone is not a reason to talk longer
    bridge.chat("hello", [], stream=lambda p: None)
    bridge.history_tokens = None
    bridge.chat_max_new_tokens = 768
    bridge.chat("hello", [])
    off, budget_only, streamed, capped = (m[0]["content"] for m in seen)
    assert OLD_RULE in off and B.CHAT_LONG_ANSWER_RULE not in off
    assert off == budget_only == streamed
    assert off.startswith(B.chat_system(bridge.model_id)) and B.chat_system(bridge.model_id) == (
        B.chat_identity(bridge.model_id) + " You have a personal memory of what one person has told you about "
        "their life. The memories listed below are things that person told you, oldest first. "
        f"{B.CONFLICT_RULE} {B.CHAT_USE_RULE} {OLD_RULE} {B.CHAT_HONESTY_RULE}")
    assert capped == off.replace(OLD_RULE, B.CHAT_LONG_ANSWER_RULE) and "fenced code blocks" in capped
    # The ask route's prompt is not touched by either setting.
    bridge.answer("where do I live?", [])
    assert seen[-1] == build_messages("where do I live?", [])


def test_the_chat_budget_is_the_chat_routes_alone_and_only_for_its_call():
    long = " ".join(["word"] * 100) + "."
    _, generate = recorder(long)
    bridge = TextBridge(generate_fn=generate, count_tokens=words, grounding=0.0)
    assert bridge.chat("write me an essay", []).cut == CUT_TOKENS, "64 tokens cut a 100-word reply"
    bridge.chat_max_new_tokens = 768
    got = bridge.chat("write me an essay", [])
    assert got.cut == CUT_STOP and got.text == long and not got.trimmed
    assert bridge.max_new_tokens == 64, "the route's budget outlived its call"
    # The ask route keeps the bridge's own budget.
    bridge.answer("what did I say?", [])
    assert bridge._last_cuts == [CUT_TOKENS]
    assert bridge.info["chat_max_new_tokens"] == 768
    assert bridge.n_new_tokens == 100 * 3
