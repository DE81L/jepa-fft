"""`scripts/thinking_loops.py`: the loop measures fire on a repetition loop and stay quiet on ordinary reasoning, and
the product's early-stop sentence is never counted as the model's own words."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import thinking_loops as T  # noqa: E402

PROSE = ("We need to write a function that groups the parentheses. First we scan the string and keep a depth counter. "
         "When the depth returns to zero we close a group and append it. Spaces are ignored entirely. Then we test it "
         "on the example from the prompt, which gives three groups, and on an empty string, which gives none. The "
         "edge cases are unbalanced input, which the task rules out, and nested groups, which the counter handles. ")


def test_a_loop_cut_mid_unit_is_found_and_prose_is_not():
    unit = "We need to ensure that the script is in a markdown code block with triple backticks and language python."
    looped = PROSE + " ".join([unit] * 14) + " We need to ensure that"
    words = looped.split()
    assert T.ends_in_cycle(words) == len(unit.split())
    assert T.tail_dup(words) > T.LOOP_DUP                      # a loop filling most of the 300-word tail
    short = (PROSE + " ".join([unit] * 4)).split()
    assert T.ends_in_cycle(short) and T.tail_dup(short) < T.LOOP_DUP   # caught by the cycle, not the share
    assert T.ends_in_cycle(PROSE.split()) == 0
    assert T.tail_dup(PROSE.split()) < 0.1


def test_short_repeats_inside_code_are_not_loops():
    words = (PROSE + " x = [0, 0, 0, 0] and so on").split()
    assert T.ends_in_cycle(words) == 0


def test_the_early_stop_sentence_is_stripped_and_a_reply_without_think_is_skipped():
    reply = "thinking words here\n\n" + T.EARLY_STOP + "\n</think>\n\n```python\nprint(1)\n```"
    assert T.think_text(reply).strip() == "thinking words here"
    assert T.measure("no think block at all")["think"] is False
    m = T.measure(PROSE + "</think>answer")
    assert m["think"] and not m["looped"]
