"""The pair reader's controls (`scripts/lcb_comparand.py`; the rungs' cold read of 2026-12-03, G2 to G4 and L3):
the registration's margins as bars in code, a fault never a verdict, the two sides one pair, 'same day' read from
the rows, and a format failure read as one. No GPU: synthetic files and a stand-in scorer. The harness's own small
pieces for it (`lcb_v6.unwrap_reply`, `reply_shape`, the smoke's two refusals) are here too, checked on granite's
real board replies.
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lcb = _script("lcb_v6")
C = _script("lcb_comparand")
GRANITE_BOARD = ROOT / "docs" / "log" / "eval" / "granite42-3b-nf4" / "standard-replies.jsonl"
WRAPPED = "```markdown\nHere is the code:\n```python\n{code}\n```\n```\n"
PLAIN = "Here is the code:\n```python\n{code}\n```\n"
MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]


def _row(qid, *, mode="no-think", budget=2048, reply=None, finish="stop", parallel=1, messages=None,
         request_at=None, temperature=0, spec=None, **more):
    reply = PLAIN.format(code=f"print({qid!r})") if reply is None else reply
    row = {"question_id": qid, "mode": mode, "finish": finish, "spec": spec, "parallel": parallel,
           "decoding": {"temperature": temperature, "top_p": 1, "max_tokens": budget},
           "messages": MSGS if messages is None else messages, "reply": reply,
           "extracted": lcb.extract_code(reply), "smoke": False}
    if request_at is not None:
        row["request_at"] = request_at
    row.update(more)
    return row


# --------------------------------------------------------------------------- the bars, in code
def test_a_bar_is_a_count_on_the_pair_s_tasks_and_a_margin_inside_it_gives_no_word_of_beats():
    drafter, lean = C.parse_bar("drafter:13:120"), C.parse_bar("lean:8:160:toward-ours")
    assert drafter == {"name": "drafter", "moved": 13, "of": 120, "toward_ours": False}
    assert lean == {"name": "lean", "moved": 8, "of": 160, "toward_ours": True}
    for bad in ("13:120", "drafter:x:120", "drafter:13:0", "drafter:13:120:toward-them", "drafter:13"):
        with pytest.raises(Exception):
            C.parse_bar(bad)
    assert {b["name"]: b["bound"] for b in C.bars_at([drafter, lean], 1055)} == {"drafter": 114, "lean": 52}
    assert C.bars_at([drafter], 0) == []
    p = C.exact_mcnemar(100, 40)
    assert p < 0.05
    bars = C.bars_at([drafter], 1055)
    word, gloss = C.verdict_of(100, 40, p, [40, 45], [35, 40], bars)
    assert word == "NOT SEPARATED (inside the drafter's effect: margin 60, bar 114)" and "no word of beats" in gloss
    assert C.verdict_of(160, 40, C.exact_mcnemar(160, 40), [40, 45], [35, 40], bars)[0] == "OURS BEATS"   # margin 200
    # whichever way it runs: a loss by 60 inside the drafter's bar is not the comparand's word either
    assert C.verdict_of(40, 100, p, [35, 40], [40, 45], bars)[0] == (
        "NOT SEPARATED (inside the drafter's effect: margin -60, bar 114)")
    # the lean acts toward us (its bar is 52 on 1,055): a margin of 40 for us is inside it, a loss of 40 is not barred
    lean_at = C.bars_at([lean], 1055)
    q = C.exact_mcnemar(90, 50)
    assert C.verdict_of(90, 50, q, [40, 45], [35, 40], lean_at)[0] == "NOT SEPARATED (inside the lean's effect: margin 40, bar 52)"
    assert C.verdict_of(50, 90, q, [35, 40], [40, 45], lean_at)[0] == "COMPARAND BEATS OURS"
    both = C.bars_at([drafter, lean], 1055)
    assert C.verdict_of(50, 90, q, [35, 40], [40, 45], both)[0] == "NOT SEPARATED (inside the drafter's effect: margin -40, bar 114)"
    # for us, 40 is inside both bars at once, and the word names both
    assert C.verdict_of(90, 50, q, [40, 45], [35, 40], both)[0] == (
        "NOT SEPARATED (inside the drafter's and the lean's effect: margin 40, bar 114)")
    # the four registered words without bars are as they were
    assert C.verdict_word(19, 1, C.exact_mcnemar(19, 1), [30, 40], [10, 20]) == "OURS BEATS"
    assert C.verdict_word(5, 5, 1.0, [38, 44], [37, 45]) == "LEVEL"
    assert C.verdict_word(0, 0, 1.0, None, None) == "NOT SEPARATED"


def _args(**kw):
    base = dict(ours="ours.jsonl", replies="theirs.jsonl", confound="", flag="", seed=0)
    return SimpleNamespace(**{**base, **kw})


def _tables(n=1_055, margin=60):
    """Two verdict tables over `n` tasks with the given margin for us, split half and half around it."""
    half = (100 - margin) // 2
    ours = {f"q{i}": True for i in range(n)}
    theirs = dict(ours)
    for i in range(100 - half):                  # ours alone on 100 - half ...
        theirs[f"q{i}"] = False
    for i in range(half):                        # ... the comparand alone on half
        ours[f"q{500 + i}"] = False
    return ours, theirs


def test_the_artefact_carries_its_margin_and_says_which_bars_applied():
    rows = [{"question_id": "q", "extracted": "x", "model": "M", "runtime": "llama.cpp"}]
    bars, committed = [C.parse_bar("drafter:13:120")], [C.parse_bar("lean:8:160:toward-ours")]
    sixty, forty, big = _tables(margin=60), _tables(margin=40), _tables(margin=200)
    out = C.pair_artefact(_args(bars=bars, committed_bars=committed, _committed=False), rows, rows, *sixty)
    assert out["verdict"] == "NOT SEPARATED (inside the drafter's effect: margin 60, bar 114)"   # one sitting: the drafter's bar alone
    assert out["margin"] == {"won_minus_lost": 60, "bars": {"drafter": 114}, "committed_bars_applied": False}
    out = C.pair_artefact(_args(bars=bars, committed_bars=committed, _committed=True), rows, rows, *forty)
    assert out["verdict"] == "NOT SEPARATED (inside the drafter's and the lean's effect: margin 40, bar 114)"   # committed: both
    assert out["margin"] == {"won_minus_lost": 40, "bars": {"drafter": 114, "lean": 52}, "committed_bars_applied": True}
    lean_only = C.pair_artefact(_args(committed_bars=committed, _committed=True), rows, rows, *forty)
    assert lean_only["verdict"] == "NOT SEPARATED (inside the lean's effect: margin 40, bar 52)"   # the lean alone bars it
    out = C.pair_artefact(_args(bars=bars, committed_bars=committed, _committed=True), rows, rows, *big)
    assert out["verdict"] == "OURS BEATS" and out["margin"]["bars"] == {"drafter": 114, "lean": 52}   # 200 is past both
    plain = C.pair_artefact(_args(), rows, rows, {"q": True}, {"q": True})
    assert "margin" not in plain and plain["verdict"] == "LEVEL"


# --------------------------------------------------------------------------- the reader, end to end
class _InlinePool:
    def __init__(self, max_workers=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, tasks, chunksize=1):
        return [fn(t) for t in tasks]


def _by_order(ours, theirs, verdict):
    """A scorer that knows the side from the call order (ours are scored first, then the comparand's, then -- where
    a pair is format-tolerant -- the comparand's again, unwrapped) and the verdict from `verdict(side, row_index,
    code)`."""
    n, m = len(ours), len(theirs)
    calls = iter(range(n + 2 * m))

    def score(task):
        i = next(calls)
        if i < n:
            side, k = "ours", i
        elif i < n + m:
            side, k = "theirs", i - n
        else:
            side, k = "theirs", i - n - m
        got = verdict(side, k, task[1])
        return got if isinstance(got, tuple) else ([bool(got)], {"error_code": 0 if got else -2})

    return score


def _wire(monkeypatch, score):
    monkeypatch.setattr(lcb, "write_payloads", lambda data_dir, wanted, scratch: len(wanted))
    monkeypatch.setattr(lcb, "_score_task", score)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _InlinePool)


def _argv(tmp_path: Path, *extra: str, min_common: int = 5) -> list[str]:
    return ["--mode", "read", "--ours", str(tmp_path / "ours.jsonl"), "--replies", str(tmp_path / "theirs.jsonl"),
            "--data-dir", str(tmp_path / "data"), "--json", str(tmp_path / "out" / "pair.json"),
            "--min-common", str(min_common), *extra]


def _write(tmp_path: Path, ours: list[dict], theirs: list[dict], ours_starts=None, theirs_starts=None) -> None:
    for name, rows, starts in (("ours", ours, ours_starts), ("theirs", theirs, theirs_starts)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        account = tmp_path / f"{name}.run.json"
        if starts is not None:
            account.write_text(json.dumps([{"rows_this_start": s} for s in starts]), encoding="utf-8")
        elif account.exists():
            account.unlink()


def _run(argv):
    return C.read(C.build_parser().parse_args(argv))


def _read(tmp_path: Path, monkeypatch, ours, theirs, verdict, *extra, ours_starts=None, theirs_starts=None):
    _write(tmp_path, ours, theirs, ours_starts, theirs_starts)
    _wire(monkeypatch, _by_order(ours, theirs, verdict))
    assert _run(_argv(tmp_path, *extra)) == 0
    return json.loads((tmp_path / "out" / "pair.json").read_text(encoding="utf-8"))


def _both(n=10, **kw):
    return ([_row(f"q{i}", request_at=1_700_000_000 + 60 * i, **kw) for i in range(n)],
            [_row(f"q{i}", request_at=1_700_000_000 + 3_600 + 60 * i, **kw) for i in range(n)])


ALL_PASS = lambda side, k, code: True


def test_a_scoring_fault_is_never_a_verdict(tmp_path, monkeypatch):
    """The cold read's L3: a -1/-5 fault was a False verdict with no count and no refusal, and 20 of them on the
    comparand's side read OURS BEATS at p 2e-06."""

    def verdict(side, k, code):
        if side == "theirs" and k < 3:
            return [-1], {"error_code": -1}                 # three faults of the path on the comparand's side
        if side == "theirs" and 12 <= k < 20:
            return [-2], {"error_code": -2}                 # eight wrong answers
        return [True], {"error_code": 0}

    ours, theirs = _both(20)
    _write(tmp_path, ours, theirs)
    _wire(monkeypatch, _by_order(ours, theirs, verdict))
    assert _run(_argv(tmp_path)) == 0
    d = json.loads((tmp_path / "out" / "pair.json").read_text(encoding="utf-8"))
    assert (d["paired"]["pairs_with_a_fault"], d["paired"]["scored_pairs"], d["paired"]["common"]) == (3, 17, 20)
    assert d["paired"]["pairs_with_a_fault_ids"] == ["q0", "q1", "q2"]              # the faulted pairs, named
    assert (d["paired"]["ours_only_pass"], d["paired"]["comparand_only_pass"], d["paired"]["both_pass"]) == (8, 0, 9)
    assert d["comparand"]["n"] == 17 and d["comparand"]["pass@1"] == round(100 * 9 / 17, 2)   # over its rows without a fault
    assert d["ours"]["n"] == 20

    def all_faults(side, k, code):
        return ([-5], {"error_code": -5}) if side == "theirs" else ([True], {"error_code": 0})

    _wire(monkeypatch, _by_order(ours, theirs, all_faults))
    with pytest.raises(SystemExit, match="every verdict on the comparand side is a fault of the scoring path \\(20 of 20"):
        _run(_argv(tmp_path))

    # the re-read's second stand-in: most of the comparand's verdicts faulted, and the rest a clear win -- on few
    # scored pairs there is no word of beats (6 to 0 is p 0.031, and still no word on 6 of the window's 20)
    def mostly_faults(side, k, code):
        if side == "theirs":
            return ([-1], {"error_code": -1}) if k < 14 else ([-2], {"error_code": -2})
        return [True], {"error_code": 0}

    _write(tmp_path, ours, theirs)
    _wire(monkeypatch, _by_order(ours, theirs, mostly_faults))
    assert _run(_argv(tmp_path, min_common=20)) == 0
    d = json.loads((tmp_path / "out" / "pair.json").read_text(encoding="utf-8"))
    assert d["paired"]["scored_pairs"] == 6 and d["paired"]["ours_only_pass"] == 6
    assert d["paired"]["exact_mcnemar_p"] < 0.05
    assert d["verdict"] == "NOT SEPARATED (6 scored pairs of the window's 20: no comparison word)"
    # the third read: LEVEL too. 1,000 comparand verdicts faulted, and 20 to 20 on the 55 scored pairs
    assert C.verdict_word(20, 20, 1.0, [38, 44], [37, 45], [], scored_pairs=55, window=1055) == (
        "NOT SEPARATED (55 scored pairs of the window's 1055: no comparison word)")
    assert C.verdict_word(55, 0, C.exact_mcnemar(55, 0), [90, 100], [0, 10], [], scored_pairs=55, window=1055) == (
        "NOT SEPARATED (55 scored pairs of the window's 1055: no comparison word)")
    assert C.verdict_word(1055, 0, 0.0, [100, 100], [0, 0], [], scored_pairs=1055, window=1055) == "OURS BEATS"
    assert C.verdict_word(10, 0, C.exact_mcnemar(10, 0), [90, 100], [0, 10], [], scored_pairs=10, window=None) == "OURS BEATS"
    assert C.verdict_word(20, 20, 1.0, [38, 44], [37, 45], [], scored_pairs=1055, window=1055) == "LEVEL"


def test_the_two_sides_must_be_one_pair(tmp_path, monkeypatch):
    ours, theirs = _both(10)
    variants = [
        ("in other modes", ours, [dict(r, mode="think") for r in theirs]),
        ("at other budgets", ours, [dict(r, decoding={**r["decoding"], "max_tokens": 4096}) for r in theirs]),
        ("holds sampled rows", ours, [dict(r, decoding={**r["decoding"], "temperature": 0.7}) for r in theirs]),
        ("on other slot counts", ours, [dict(r, parallel=2) for r in theirs]),
        ("other messages on 1 tasks", ours, [dict(r, messages=MSGS[:-1]) if r["question_id"] == "q3" else r for r in theirs]),
        ("holds smoke rows", ours, [dict(r, smoke=True) for r in theirs[:1]] + theirs[1:]),
        ("holds a task twice", ours, theirs + [theirs[0]]),
        ("under the 5 of a full-window pair", ours[:3], theirs[:3]),
    ]
    for match, o, t in variants:
        _write(tmp_path, o, t)
        _wire(monkeypatch, _by_order(o, t, ALL_PASS))
        with pytest.raises(SystemExit, match=match):
            _run(_argv(tmp_path))
    two_models = [dict(r, model="A/M") if r["question_id"] == "q0" else r for r in theirs]
    _write(tmp_path, ours, two_models)
    _wire(monkeypatch, _by_order(ours, two_models, ALL_PASS))
    with pytest.raises(SystemExit, match="rows of several models or GGUFs"):
        _run(_argv(tmp_path))
    d = _read(tmp_path, monkeypatch, ours, theirs, ALL_PASS)
    assert d["controls"] == {"mode": "no-think", "budget": "2048", "sampler": {"temperature": "0", "top_p": "1"},
                             "slots": 1, "same_messages_on": 10, "min_common": 5, "rows": {"ours": 10, "comparand": 10},
                             "one_model_each": {"ours": "None", "comparand": "None"},
                             "gguf_each": {"ours": "None", "comparand": "None"}}
    assert d["verdict"] == "LEVEL" and "margin" not in d and "same_day" not in d and "said_with" not in d
    # and the full window is the default a pair must cover
    assert C.build_parser().parse_args(["--mode", "read"]).min_common == lcb.RELEASE_COUNT == 1055


def test_same_day_is_read_from_the_rows_and_a_pause_makes_the_pair_a_committed_one(tmp_path, monkeypatch):
    ours, theirs = _both(10)
    bars = ("--same-day", "--bar", "drafter:13:120", "--committed-bar", "lean:8:160:toward-ours")
    d = _read(tmp_path, monkeypatch, ours, theirs, ALL_PASS, *bars, ours_starts=[10], theirs_starts=[10])
    assert d["same_day"]["same_day"] is True and d["same_day"]["largest_gap_min"] == 51.0     # 3,600 s less our last row's 540
    assert d["margin"] == {"won_minus_lost": 0, "bars": {"drafter": 1}, "committed_bars_applied": False}
    # a nightly pause between the two decodes (seven hours): not one sitting, the lean's bar carried
    paused = [dict(r, request_at=r["request_at"] + 7 * 3600) for r in theirs]
    d = _read(tmp_path, monkeypatch, ours, paused, ALL_PASS, *bars, ours_starts=[10], theirs_starts=[10])
    assert d["same_day"]["same_day"] is False and d["margin"]["committed_bars_applied"] is True
    assert d["same_day"]["largest_gap_min"] == pytest.approx(7 * 60 + 51, abs=1.0)
    # a second start on a side is a pause inside it
    d = _read(tmp_path, monkeypatch, ours, theirs, ALL_PASS, *bars, ours_starts=[4, 6], theirs_starts=[10])
    assert d["same_day"]["same_day"] is False and d["same_day"]["ours"]["starts"] == 2
    # a side without request times (the committed rows carry none) is not said same-day
    old = [{k: v for k, v in r.items() if k != "request_at"} for r in ours]
    d = _read(tmp_path, monkeypatch, old, theirs, ALL_PASS, *bars, theirs_starts=[10])
    assert d["same_day"]["same_day"] is None and d["same_day"]["ours"] == {"starts": None}
    assert d["margin"]["committed_bars_applied"] is True
    # a pair that claims nothing carries the committed bars and writes no same_day block
    d = _read(tmp_path, monkeypatch, ours, theirs, ALL_PASS, "--bar", "drafter:13:120", "--committed-bar", "lean:8:160:toward-ours")
    assert "same_day" not in d and d["margin"] == {"won_minus_lost": 0, "bars": {"drafter": 1, "lean": 0},
                                                   "committed_bars_applied": True}


def test_a_format_failure_is_read_as_one_and_the_format_tolerant_pair_gives_the_word(tmp_path, monkeypatch):
    """granite-4.2's shape: the python block wrapped in an outer markdown fence, so the official extraction gives
    no code. Read alone that is OURS BEATS about a fence; the format-tolerant pair's word is the one said."""
    ours, theirs = _both(20)
    theirs = [dict(r, reply=WRAPPED.format(code=f"def f{i}():\n    return {i}\n"), extracted="") for i, r in enumerate(theirs)]
    passing = lambda side, k, code: code.strip() != ""                  # the official extraction: every wrapped row fails
    d = _read(tmp_path, monkeypatch, ours, theirs, passing, "--carries-the-word")
    assert d["format"]["format_failure"] is True and d["format"]["failure_above_percent"] == 5.0
    assert d["comparand"]["reply_shape"] == {"wrapped_replies": 20, "finished_rows": 20, "finished_rows_without_code": 20,
                                             "rows_with_reasoning": 0}
    assert d["verdict"] == "NOT SEPARATED (a format failure)"
    assert d["said_with"] == "a format failure" and d["carries_the_word"] is True
    assert "no word of beats until the format-tolerant pair is read beside it" in d["verdict_gloss"]

    unwrapped_passes = lambda side, k, code: code.strip() != ""         # the inner code passes, as ours does
    d = _read(tmp_path, monkeypatch, ours, theirs, unwrapped_passes, "--carries-the-word", "--format-tolerant")
    assert d["verdict"] == "LEVEL" and d["said_with"] == "a format failure"
    # the numbers at the top level are the format-tolerant pair's; the official pair's are beside them, named, and
    # carry NO word of their own (the third read, 2): what its table alone would have said is not kept
    assert d["comparand"]["pass@1"] == 100.0 and d["paired"]["both_pass"] == 20 and d["extraction_giving_the_numbers"].startswith("format-tolerant")
    assert d["official_extraction"]["verdict"] == "NOT SEPARATED (a format failure)"
    assert "OURS BEATS" not in json.dumps(d["official_extraction"])
    assert d["official_extraction"]["paired"]["ours_only_pass"] == 20                 # its table, 20 to 0, said beside
    assert d["official_extraction"]["comparand"]["pass@1"] == 0.0 and d["official_extraction"]["comparand"]["reply_shape"]["finished_rows_without_code"] == 20
    assert d["format"]["cured_by_unwrap"] is True
    assert d["format"]["format_tolerant_reply_shape"]["finished_rows_without_code"] == 0
    assert "SAID WITH A FORMAT FAILURE" in d["verdict_gloss"] and "no code on 20 of its 20 finished rows (20 wrapped)" in d["verdict_gloss"]

    def odd_passes(side, k, code):                                       # the inner code fails on every even row
        return code.strip() != "" and ((not code.startswith("def f")) or int(code.split("return ")[1].split("\n")[0]) % 2 == 1)

    d = _read(tmp_path, monkeypatch, ours, theirs, odd_passes, "--format-tolerant")
    assert d["verdict"] == "OURS BEATS" and d["said_with"] == "a format failure"       # 10 to 0, p 0.002
    assert d["paired"]["ours_only_pass"] == 10 and d["official_extraction"]["verdict"] == "NOT SEPARATED (a format failure)"

    # the re-read's first finding: a wrapper the unwrap does not cure (an inner block that is not there) is a
    # format failure the unwrap does not cure, and there is no word of beats
    hollow = [dict(r, reply="```markdown\n" + r["question_id"] + "\n```\n```\n", extracted="") for r in theirs]
    d = _read(tmp_path, monkeypatch, ours, hollow, unwrapped_passes, "--format-tolerant")
    assert d["format"]["format_failure"] is True and d["format"]["cured_by_unwrap"] is False
    assert d["verdict"] == "NOT SEPARATED (a format failure the unwrap does not cure: 20 of its 20 finished rows still give no code)"
    assert d["said_with"] == "a format failure the unwrap does not cure" and d["comparand"]["pass@1"] == 0.0
    assert d["official_extraction"]["verdict"] == "NOT SEPARATED (a format failure)"    # no-word path too

    # a LEVEL table under a declared failure, with no format-tolerant pair read, is no word either
    both_fail = lambda side, k, code: False
    d = _read(tmp_path, monkeypatch, ours, theirs, both_fail)
    assert d["verdict"] == "NOT SEPARATED (a format failure)" and d["said_with"] == "a format failure"
    assert "official_extraction" not in d
    # with the wrapper cured, the inner code is there and fails like ours: the tolerant pair's LEVEL stands, said
    # with the failure, and the official table's own LEVEL is still no word
    d = _read(tmp_path, monkeypatch, ours, theirs, both_fail, "--format-tolerant")
    assert d["verdict"] == "LEVEL" and d["said_with"] == "a format failure" and d["format"]["cured_by_unwrap"] is True
    assert d["official_extraction"]["verdict"] == "NOT SEPARATED (a format failure)"

    # a few finished replies without code are no format failure: 1 of 20 is 5 percent, not above it
    few = [dict(r, reply="I cannot help with that.", extracted="") if r["question_id"] == "q0" else r for r in _both(20)[1]]
    d = _read(tmp_path, monkeypatch, _both(20)[0], few, unwrapped_passes, "--format-tolerant")
    assert d["format"]["format_failure"] is False and "said_with" not in d and d["verdict"] == "LEVEL"
    assert d["comparand"]["reply_shape"]["finished_rows_without_code"] == 1 and "official_extraction" not in d


# --------------------------------------------------------------------------- the harness's pieces
def test_the_wrapper_is_removed_at_both_ends_however_many_closers_it_carries():
    wrapped = WRAPPED.format(code="print(1)")
    assert lcb.extract_code(wrapped) == "" and lcb.is_wrapped({"reply": wrapped})
    assert lcb.inner_code({"reply": wrapped, "finish": "stop"}) == "print(1)"
    for tail in ("```\n```\n```\n", "```\n\n```\nProse after.\n", "```\n```\n"):      # granite's shapes on the board
        reply = "```markdown\n```python\nprint(1)\n" + tail
        assert lcb.extract_code(reply) == "" and lcb.inner_code({"reply": reply, "finish": "stop"}) == "print(1)"
    plain = PLAIN.format(code="print(1)")
    assert lcb.unwrap_reply(plain) == plain and lcb.unwrap_reply("no code at all") == "no code at all"
    two = "```markdown\n```python\nprint(1)\n```\nText\n```python\nprint(2)\n```\n```\n"
    assert lcb.inner_code({"reply": two, "finish": "stop"}) == "print(2)"      # the last block, as the official rule takes
    cut = {"reply": "```markdown\n```python\nprint(1)\nprint(2", "extracted": "", "finish": "length"}
    assert lcb.inner_code(cut) == "" and lcb.inner_code(dict(cut, extracted="kept")) == "kept"   # a cut row keeps its official extraction
    assert not lcb.is_wrapped({"reply": plain}) and lcb.is_wrapped({"reply": ""}) is False
    assert lcb.is_wrapped({"reply": None}) is False
    shape = lcb.reply_shape([{"finish": "stop", "reply": wrapped, "extracted": ""},
                             {"finish": "stop", "reply": plain, "extracted": "print(1)"},
                             {"finish": "length", "reply": "x", "extracted": "", "reasoning_chars": 40}])
    assert shape == {"wrapped_replies": 1, "finished_rows": 2, "finished_rows_without_code": 1, "rows_with_reasoning": 1}


@pytest.mark.skipif(not GRANITE_BOARD.exists(), reason="the board's granite replies are not in this checkout")
def test_on_granite_s_board_replies_the_opener_alone_recovers_nothing_and_the_unbalanced_closers_cure_all():
    """The rungs' cold read had the format-tolerant pair as `format_tolerant_rescore.unwrap` then the official
    extraction, and its re-read found one closer dropped still leaving 75 of the 469 finished replies without code.
    Measured on the 542 board replies: the opener alone recovers nothing (281 give code before and after -- the
    wrapper's closers stay the last fences); the opener and every UNBALANCED bare closer dropped give code on every
    finished reply (469 of 469; 501 of the 542 with the cut ones), none of the 281 that had code loses it, 15 read
    to another text (13 of them finished), and no unwrapped reply changes."""
    rows = [json.loads(l) for l in GRANITE_BOARD.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 542
    finished = [r for r in rows if not r.get("cut")]
    assert len(finished) == 469
    official = [r for r in rows if lcb.extract_code(r.get("reply") or "").strip()]
    tolerant = [r for r in rows if lcb.inner_code({"reply": r.get("reply") or "", "finish": "stop"}).strip()]
    assert (len(official), len(tolerant)) == (281, 501)
    assert sum(1 for r in finished if lcb.inner_code({"reply": r.get("reply") or "", "finish": "stop"}).strip()) == 469
    lost = [r for r in official if not lcb.inner_code({"reply": r.get("reply") or "", "finish": "stop"}).strip()]
    other = [r for r in official if lcb.extract_code(r["reply"]) != lcb.inner_code({"reply": r["reply"], "finish": "stop"})]
    assert lost == [] and len(other) == 15                                  # none of the 281 loses code; 15 give other text (13 finished)
    assert all(lcb.unwrap_reply(r.get("reply") or "") == (r.get("reply") or "") for r in rows if not lcb.is_wrapped(r))
    assert sum(1 for r in rows if lcb.is_wrapped(r)) == 269
    ft = pytest.importorskip("format_tolerant_rescore")
    assert ft.OPENER.pattern == lcb.WRAPPER_OPENER.pattern and ft.OPENER.flags == lcb.WRAPPER_OPENER.flags
    opener_only = sum(1 for r in rows if lcb.extract_code(ft.unwrap(r.get("reply") or "")).strip())
    assert opener_only == len(official) == 281


def test_the_smoke_takes_a_wrapped_rows_inner_code_as_code_and_refuses_a_thinking_no_think_row():
    wrapped = dict(smoke=True, question_id="a", mode="no-think", finish="stop", reply=WRAPPED.format(code="print(1)"),
                   extracted="", reasoning_chars=0)
    assert lcb.smoke_content_refusal([wrapped]) is None
    refused = lcb.smoke_content_refusal([dict(wrapped, reasoning_chars=31)])
    assert refused and "thought in a mode that should not" in refused and "('a', 'no-think', 31, False)" in refused
    # the server may not split the thought (reasoning_chars 0) and leave the tag in the text: the tag refuses too
    tagged = dict(wrapped, reply="<think>hm</think>\n" + WRAPPED.format(code="print(1)"), extracted="print(1)")
    refused = lcb.smoke_content_refusal([tagged])
    assert refused and "('a', 'no-think', 0, True)" in refused
    # the claim the second read asked to build or drop is dropped: a one-character whitespace split refuses too
    assert "thought in a mode that should not" in lcb.smoke_content_refusal([dict(wrapped, reasoning_chars=1)])
    assert lcb.smoke_content_refusal([dict(wrapped, mode="think", reasoning_chars=31)]) is None    # a think row may think
    assert "no code or was cut" in lcb.smoke_content_refusal([dict(wrapped, reply="no code", extracted="")])
    assert lcb.smoke_content_refusal([dict(wrapped, smoke=False)]) is None      # a file with no smoke row takes no check
