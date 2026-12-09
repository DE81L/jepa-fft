"""`scripts/lcb_close.py` (wall 3's budget close, `docs/plan/wall3-close-claim.md`): the registered sample; one
thought read and named (cut, closed by itself, ended unclosed); the answer asked from the prompt, the thought and
the close, never generated as part of the reply; the read's controls, each able to fail; the bar at 7 of 30."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import lcb_close as R  # noqa: E402
import lcb_sample_read as SR  # noqa: E402

CLOSE = "</think>"


def think_row(qid: str, finish: str) -> dict:
    return {"question_id": qid, "mode": "think", "finish": finish, "usage": {"prompt_tokens": 600},
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": qid}]}


def events(tokens, text, *, limit=False, word=None, timings=None):
    """A stream as the server sends it: token events, then the one with `stop`."""
    out = [{"content": text, "tokens": tokens}]
    final = {"content": "", "tokens": [], "stop": True, "timings": timings or {}}
    if limit:
        final["stopped_limit"] = True
    elif word:
        final["stopped_word"] = word
        final["stopping_word"] = word
    else:
        final["stop_type"] = "eos"
    return out + [final]


# ---- the sample ---------------------------------------------------------------------------------------------------------

def test_the_sample_is_the_registered_one_seeded_and_whole():
    rows = [think_row(f"q{i:03d}", "length" if i % 3 == 0 else "stop") for i in range(90)]
    ids = R.cut_ids(rows)
    assert len(ids) == 30 and ids == sorted(ids)
    a, b = R.choose(ids, 10, 20261128), R.choose(ids, 10, 20261128)
    assert a == b and len(a) == 10 and set(a) <= set(ids) and a != sorted(a), "seeded, of the cut rows, shuffled"
    assert R.choose(ids, 10, 1) != a
    doc = R.choose_doc(rows, 10, 20261128)
    assert doc["n"] == 10 and doc["of"] == 30 and doc["ids"] == a and doc["seed"] == 20261128
    assert len(R.choose(ids, 100)) == 30, "never more than there are"


def test_the_bar_is_seven_of_thirty():
    assert SR.exact_lower(7, 30) > R.BAR and SR.exact_lower(6, 30) <= R.BAR


# ---- one completion -----------------------------------------------------------------------------------------------------

def test_a_thought_is_named_cut_closed_or_ended():
    th = R.think(iter(events(list(range(100, 140)), "thinking...", limit=True,
                            timings={"predicted_n": 40, "prompt_n": 600, "cache_n": 0})), 7, CLOSE)
    assert R.outcome(th) == "cut" and th["new_tokens"] == 40 and len(th["ids"]) == 40 and th["prompt_n"] == 600
    th = R.think(iter(events(list(range(100, 108)) + [7, 9], "half" + CLOSE + "the answer", word=CLOSE)), 7, CLOSE)
    assert R.outcome(th) == "closed_by_itself" and th["ids"] == list(range(100, 108)) and th["text"] == "half"
    th = R.think(iter(events(list(range(100, 104)), "gave up")), 7, CLOSE)
    assert R.outcome(th) == "ended_unclosed"
    with pytest.raises(RuntimeError, match="refused"):
        R.think(iter([{"error": "no slot"}]), 7, CLOSE)


class FakeTok:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        """The harness's think prompt: MiniCPM5's template with enable_thinking=True ends by opening the think
        block. The first smoke's control caught a close that rendered it without the keyword (two tokens short)."""
        assert tokenize is False and add_generation_prompt and enable_thinking is True
        return "<s>" + "|".join(m["content"] for m in messages) + "<|im_start|>assistant\n<think>\n"

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens and text.startswith("<s>")
        return {"input_ids": [1, 2, 3]}          # the whole prompt is three tokens here


def test_the_answer_is_asked_from_the_prompt_the_thought_and_the_close(tmp_path):
    bodies, calls = [], []

    def ask(body):
        bodies.append(body)
        calls.append(1)
        if len(calls) == 1:                     # the thought runs to its budget, 13,824 tokens none of which is the close
            return iter(events(list(range(10, 34)), "and so on", limit=True,
                               timings={"predicted_n": 24, "prompt_n": 3, "cache_n": 0}))
        return iter(events([90, 91], "```python\ndef f():\n    pass\n```", timings={"predicted_n": 2, "prompt_n": 2, "cache_n": 28}))

    fake_c = SimpleNamespace(request=lambda ids, n, slot, *, stops, **kw: {"prompt": list(ids), "n_predict": n, "stop": list(stops),
                                                                        "temperature": 0, "cache_prompt": True})
    stock = think_row("q1", "length")
    row = R.close_row(stock, FakeTok(), ask, fake_c, SimpleNamespace(THINK_CLOSE=CLOSE),
                      SimpleNamespace(STOPS=["</s>"]), 7, [50, 51], gguf="m.gguf", spec="draft-dspark", model="M")
    assert row["outcome"] == "cut" and row["close_ids"] == 2 and row["prompt"] == {"n": 3, "cache_n": 0}
    assert bodies[0]["prompt"] == [1, 2, 3] and bodies[0]["n_predict"] == 13824 and bodies[0]["cache_prompt"] is False
    assert bodies[0]["stop"] == [CLOSE, "</s>"] and bodies[0]["temperature"] == 0
    assert bodies[1]["prompt"] == [1, 2, 3] + list(range(10, 34)) + [50, 51], "the close is prefill, at the end of the prompt"
    assert bodies[1]["n_predict"] == 768 and bodies[1]["cache_prompt"] is True
    assert row["answer"]["prompt_n"] == 2 and row["answer"]["stop"] == "eos" and row["finish"] == "stop"
    assert row["extracted"] == "def f():\n    pass" and row["usage"]["completion_tokens"] == 24 + 2 + 2
    assert "ids" not in row["answer"] and "ids" not in row["thought"] and "thought" in row
    # a thought that closed by itself: one close token, no early-stop text; ended unclosed: nothing is asked
    bodies.clear()
    closing = lambda body: iter(events(list(range(10, 14)) + [7, 9], "x" + CLOSE, word=CLOSE)) if len(bodies) in (1, 3) else iter(events([], "", timings={}))
    def ask2(body):
        bodies.append(body)
        return closing(body)
    row = R.close_row(stock, FakeTok(), ask2, fake_c, SimpleNamespace(THINK_CLOSE=CLOSE), SimpleNamespace(STOPS=["</s>"]), 7, [50, 51],
                      gguf="m.gguf", spec=None, model="M")
    assert row["outcome"] == "closed_by_itself" and bodies[1]["prompt"] == [1, 2, 3] + [10, 11, 12, 13] + [7]
    assert R.prompt_ids(FakeTok(), stock["messages"]) == [1, 2, 3]


def test_the_prompt_is_the_harness_s_think_prompt_on_the_real_template():
    """The first smoke stopped on this control (job 20261128-204009-4cc9): the committed think rows' prompts are
    two tokens longer than a rendering without the keyword, because MiniCPM5's template opens the think block when
    enable_thinking is true. On the real tokenizer, when its cache is on this machine."""
    import os
    pytest.importorskip("transformers")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-2B")
    except Exception as exc:                       # the tokenizer's cache is not on this machine
        pytest.skip(f"MiniCPM5-2B's tokenizer is not here: {type(exc).__name__}")
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    plain = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    opened = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert opened.endswith("<think>\n") and opened[: len(plain)] == plain
    assert len(R.prompt_ids(tok, messages)) == len(tok(plain, add_special_tokens=False)["input_ids"]) + 2


# ---- the read ----------------------------------------------------------------------------------------------------------

def _read(tmp_path, *, passed=12, cut=20, prompt_off=0, all_errors=False):
    tasks = {"ids": [f"q{i:02d}" for i in range(30)], "n": 30, "of": 375, "seed": 20261128}
    rows, verdicts, stock = [], {}, {}
    for i, q in enumerate(tasks["ids"]):
        outcome = "cut" if i < cut else ("closed_by_itself" if i < cut + 5 else "ended_unclosed")
        n_prompt = 600 + (1 if i < prompt_off else 0)
        rows.append({"question_id": q, "outcome": outcome, "prompt": {"n": n_prompt, "cache_n": 0}, "thought": {"n_ids": 13824},
                     "close_ids": 25 if outcome == "cut" else 1, "extracted": "code" if outcome == "cut" and i % 2 == 0 else "",
                     "answer": None if outcome == "ended_unclosed" else {"prompt_n": 25, "cache_n": 600 + 13824, "stop": "eos" if i % 5 else "limit", "seconds": 5.0},
                     "thought_x": 0, "seconds": 100.0})
        rows[-1]["thought"]["decode_tok_s"], rows[-1]["thought"]["seconds"] = 140.0, 98.0
        verdicts[q] = None if all_errors else (i < passed)
        stock[q] = {"usage": {"prompt_tokens": 600}}
    return R.read_doc(tasks, rows, verdicts, stock)


def test_the_read_counts_the_closed_replies_against_the_bar_with_its_controls():
    doc = _read(None)
    assert doc["controls_hold"] and len(doc["controls"]) == 5
    assert doc["outcomes"] == {"closed_by_itself": 5, "cut": 20, "ended_unclosed": 5}
    assert doc["closed"]["k"] == 12 and doc["closed"]["n"] == 20 and doc["bar"]["met"] is True
    assert doc["verdict"].startswith("a crack: with the thinking closed at the budget, 12 of 20")
    assert "about 225.0 passes and 21.33 points" in doc["verdict"]
    assert doc["closed_that_answered"]["k"] == 16 and doc["closed_with_code"]["k"] == 10
    assert doc["closed_by_itself"] == {"rows": 5, "passed": 0} and doc["cracks"] == []   # none of those five was among the passes


def test_the_read_says_not_shown_under_the_bar_and_its_controls_can_fail():
    doc = _read(None, passed=1)
    assert doc["bar"]["met"] is False and doc["verdict"].startswith("the close at the budget is not shown to recover")
    assert {c["cell"] for c in doc["cracks"]} == {"closed replies that answered and failed",
                                                   "closed replies that did not answer within the allowance"}
    doc = _read(None, prompt_off=1)
    assert not doc["controls_hold"] and "the prompt is the harness's" in next(c["control"] for c in doc["controls"] if not c["holds"])
    doc = _read(None, all_errors=True)
    assert not doc["controls_hold"] and any("scoring error" in c["control"] for c in doc["controls"] if not c["holds"])
    doc = _read(None, cut=0)
    assert doc["bar"]["met"] is None and "nothing was closed" in doc["verdict"] and doc["closed"]["n"] == 0


def test_the_close_that_was_not_prefill_fails_its_control():
    tasks = {"ids": ["q"], "n": 1, "of": 375, "seed": 1}
    row = {"question_id": "q", "outcome": "cut", "prompt": {"n": 600, "cache_n": 0},
           "thought": {"n_ids": 13824, "seconds": 98.0, "decode_tok_s": 140.0},
           "close_ids": 25, "extracted": "x", "answer": {"prompt_n": 25, "cache_n": 13824, "stop": "eos", "seconds": 1.0},
           "seconds": 99.0}
    doc = R.read_doc(tasks, [row], {"q": True}, {"q": {"usage": {"prompt_tokens": 600}}})
    bad = next(c for c in doc["controls"] if c["control"].startswith("the close was prefill"))
    assert bad["holds"] is False, "600 + 13824 + 25 is not 25 + 13824: something of the prompt was not there"


def test_the_smokes_read_is_of_the_first_rows_and_never_a_rate():
    tasks = {"ids": [f"q{i:02d}" for i in range(30)], "n": 30, "of": 375, "seed": 20261128}
    rows = [{"question_id": f"q{i:02d}", "outcome": "cut", "prompt": {"n": 600, "cache_n": 0},
             "thought": {"n_ids": 13824, "seconds": 98.0, "decode_tok_s": 140.0}, "close_ids": 25, "extracted": "c",
             "answer": {"prompt_n": 25, "cache_n": 14424, "stop": "eos", "seconds": 1.0}, "seconds": 99.0}
            for i in range(4)]
    stock = {f"q{i:02d}": {"usage": {"prompt_tokens": 600}} for i in range(4)}
    doc = R.read_doc(tasks, rows, {f"q0{i}": True for i in range(4)}, stock, partial=True)
    assert doc["smoke"] is True and doc["controls_hold"] and doc["bar"]["met"] is None
    assert doc["verdict"].startswith("a smoke of 4 rows")
    whole = R.read_doc(tasks, rows, {f"q0{i}": True for i in range(4)}, stock)
    assert not whole["controls_hold"], "four rows are not the registered sample of thirty"


def test_a_resumed_smoke_decodes_nothing_more_and_eight_rows_are_still_a_part():
    """2026-12-02: a resumed smoke whose file held its four decoded the NEXT four, and its read then refused the
    eight, so the job stopped eight minutes in."""
    ids = [f"q{i:02d}" for i in range(30)]
    assert R.smoke_rows(ids, set(), 4) == ids[:4]
    assert R.smoke_rows(ids, set(ids[:4]), 4) == [] and R.smoke_rows(ids, set(ids[:8]), 4) == []
    assert R.smoke_rows(ids, set(ids[:24]), 0) == ids[24:], "without a limit: every row not yet done"
    eight = [{"question_id": q} for q in ids[:8]]
    assert R.rows_are_readable(ids, eight, 4) and not R.rows_are_readable(ids, eight[:3], 4)
    assert not R.rows_are_readable(ids, eight, 0), "without a limit a part is not readable"
    assert R.rows_are_readable(ids, [{"question_id": q} for q in ids], 0)


def test_choose_writes_the_sample(tmp_path, monkeypatch, capsys):
    rows = [think_row(f"q{i:02d}", "length" if i < 7 else "stop") for i in range(20)]
    path = tmp_path / "think.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "THINK_ROWS", "think.jsonl")
    assert R.main(["--mode", "choose", "--n", "5", "--tasks", "tasks.json"]) == 0
    doc = json.loads((tmp_path / "tasks.json").read_text())
    assert doc["n"] == 5 and doc["of"] == 7 and set(doc["ids"]) <= {f"q0{i}" for i in range(7)}
    assert "7 cut think replies" in capsys.readouterr().out
