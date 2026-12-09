"""answer_anatomy: the picked block mirrors the scorer's extraction, and the stop at the defining fence keeps its code."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import answer_anatomy as A  # noqa: E402
import bench_product as P  # noqa: E402

THINK = "<think>\nplan the loop\n</think>\n\n"
SOL = "def add(a, b):\n    return a + b\n"
CASES = {
    "prose_block_prose": THINK + "Here is the code.\n\n```python\n" + SOL + "```\n\nIt adds two numbers.\n",
    "example_first": THINK + "Usage:\n```python\nprint(add(1, 2))\n```\nThe function:\n```python\n" + SOL + "```\n",
    "bare_tag": THINK + "```\npython\n" + SOL + "```\nDone.\n",
    "unfenced": THINK + "So:\n" + SOL + "\nThat is all.",
    "cut_block": THINK + "Code:\n```python\n" + SOL + "    # more\n    # more\n",
    "no_code": THINK + "I cannot do this.",
}


def words(text: str) -> int:
    return len(text.split())


def test_picked_mirrors_extract_code():
    for name, reply in CASES.items():
        answer = P.strip_thinking_all(reply)
        pick = A.picked(answer, "add")
        code = P.extract_code(reply, "add")
        assert (P.without_main(pick["body"]) if pick else None) == code, name


def test_stop_point_keeps_the_code_and_cuts_the_tail():
    answer = P.strip_thinking_all(CASES["prose_block_prose"])
    stop = A.stop_point(answer, "add")
    assert answer[stop:].strip() == "It adds two numbers."
    assert P.extract_code(answer[:stop], "add") == P.extract_code(CASES["prose_block_prose"], "add")
    # the example block does not define the entry point, so the stop waits for the defining one
    answer = P.strip_thinking_all(CASES["example_first"])
    assert answer[:A.stop_point(answer, "add")].rstrip().endswith(SOL.rstrip() + "\n```")
    # an unclosed block or an unfenced def never stops the decode
    for name in ("cut_block", "unfenced", "no_code"):
        assert A.stop_point(P.strip_thinking_all(CASES[name]), "add") is None, name


def test_anatomy_parts_cover_the_answer():
    for name, reply in CASES.items():
        r = {"task_id": name, "reply": reply, "new_tokens": 100, "think_tokens": 10}
        x = A.anatomy(r, "add", words)
        assert x["mirror"], name
        assert x["before"] + x["block"] + x["after"] == words(P.strip_thinking_all(reply)), name
    x = A.anatomy({"task_id": "t", "reply": CASES["prose_block_prose"]}, "add", words)
    assert x["stop_same_code"] is True and x["stop_saves"] == words("It adds two numbers.")
    assert x["before"] == words("Here is the code.")
    x = A.anatomy({"task_id": "t", "reply": CASES["cut_block"], "cut": True}, "add", words)
    assert x["stop_same_code"] is None and x["stop_saves"] == 0 and not x["closed"]


def test_guard_stop_drops_only_what_the_scorer_drops():
    demo = 'if __name__ == "__main__":\n    print(add(1, 2))\n'
    reply = THINK + "Code:\n```python\n" + SOL + "\n" + demo + "```\nRun it.\n"
    answer = P.strip_thinking_all(reply)
    g = A.guard_stop(answer, "add")
    assert answer[:g].endswith('if __name__ == "__main__":\n')
    assert P.extract_code(answer[:g], "add") == P.extract_code(reply, "add")
    x = A.anatomy({"task_id": "t", "reply": reply}, "add", words)
    assert x["guard_same_code"] and x["both_saves"] == x["guard_saves"] == words("print(add(1, 2))\n```\nRun it.")
    # a guard before the def is not the demo after the solution: no stop there
    early = THINK + "```python\n" + demo + SOL + "```\n"
    assert A.guard_stop(P.strip_thinking_all(early), "add") is None
    # the mutant: stopping at the def's line instead loses the solution's body
    cut = answer[:answer.index("    return")]
    assert P.extract_code(cut, "add") != P.extract_code(reply, "add")


class Chars:
    """A tokenizer of one token a character: enough to replay a decode-time check on a text's prefixes."""

    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self._Enc([ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_live_replay_reads_a_thinking_row_only_after_its_close():
    # the template opens the block in the prompt, so the reply has a close and no open tag; a draft sits in the thought
    draft = "Let me draft:\n```python\n" + SOL + "```\nCheck it.\n"
    reply = draft + "</think>\n\nHere:\n```python\n" + SOL + "```\nDone, with an explanation.\n"
    live = A.live_cut(reply, "add", Chars(), thinking=True, every=8)
    assert live["same_code"] and not live["inside_think"]
    assert reply.index("</think>") < live["kept"] < len(reply)              # it fires in the answer, before its tail
    # the mutant, the first build's reading (strip_thinking_all on the text so far): it fires on the draft mid-thought
    mutant = A.live_cut(reply, "add", Chars(), thinking=True, every=8, reader=P.strip_thinking_all)
    assert mutant["inside_think"] and mutant["kept"] < reply.index("</think>")
    # a no-think row's text is all answer
    plain = "```python\n" + SOL + 'if __name__ == "__main__":\n    print(add(1, 2))\n```\n'
    got = A.live_cut(plain, "add", Chars(), thinking=False, every=8)
    assert got["same_code"] and got["kept"] < len(plain)
    assert A.live_answer("no close yet ```python\n" + SOL + "```", thinking=True) == ""


def test_mutant_a_stop_one_line_early_changes_the_code():
    """The same-code check can fail: truncating inside the block changes what the scorer extracts."""
    answer = P.strip_thinking_all(CASES["prose_block_prose"])
    early = answer[:A.stop_point(answer, "add")].replace("    return a + b\n```", "```")
    assert P.extract_code(early, "add") != P.extract_code(CASES["prose_block_prose"], "add")
