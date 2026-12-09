"""Tests for the comparand harness's pairing math (scripts/lcb_comparand.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import lcb_comparand as C  # noqa: E402
from lcb_comparand import exact_mcnemar


def test_exact_mcnemar_extremes():
    # all discordant pairs one way: the smallest p two-sided binomial gives
    assert exact_mcnemar(10, 0) == 2 / 2 ** 10
    # perfectly balanced: no evidence
    assert exact_mcnemar(5, 5) == 1.0
    # no discordant pairs: nothing to test
    assert exact_mcnemar(0, 0) == 1.0
    # 8-2: p = 2 * P(X<=2), X~Bin(10, .5)
    from math import comb
    expect = min(1.0, 2 * sum(comb(10, i) for i in range(3)) / 2 ** 10)
    assert abs(exact_mcnemar(8, 2) - expect) < 1e-12


def test_the_registered_bars_read_off_the_table():
    # the bar is won > lost AND p < 0.05; 19-1 clears it, 12-8 does not
    won, lost = 19, 1
    p = exact_mcnemar(won, lost)
    assert won > lost and p < 0.05
    won, lost = 12, 8
    assert not (won > lost and exact_mcnemar(won, lost) < 0.05)


def test_the_printed_word_is_one_of_the_four_and_a_loss_is_named():
    """The comparand job's cold read (2026-11-27): a significant loss printed "NOT SEPARATED" and p alone printed
    "LEVEL", so the job's last line would have been wrong while the artefact was right."""
    W = C.verdict_word
    assert W(19, 1, C.exact_mcnemar(19, 1), [30, 40], [10, 20]) == "OURS BEATS"
    assert W(0, 7, C.exact_mcnemar(0, 7), [20, 30], [30, 40]) == "COMPARAND BEATS OURS"
    assert W(5, 5, C.exact_mcnemar(5, 5), [38, 44], [37, 45]) == "LEVEL"
    # p alone is not "level": the registration's other half is the overlap (3-7 is not significant: p = 0.34)
    assert W(5, 5, C.exact_mcnemar(5, 5), [30, 33], [40, 45]) == "NOT SEPARATED"
    assert W(3, 7, C.exact_mcnemar(3, 7), [30, 33], [40, 45]) == "NOT SEPARATED"
    assert W(3, 7, C.exact_mcnemar(3, 7), [30, 40], [30, 40]) == "LEVEL"
    # no interval (an empty side) is never "level"
    assert W(0, 0, 1.0, None, None) == "NOT SEPARATED"


def _args(**kw):
    base = dict(ours="ours.jsonl", replies="theirs.jsonl", confound="", flag="", seed=0)
    return SimpleNamespace(**{**base, **kw})


def test_the_flag_is_a_field_of_the_pairs_artefact_only_when_set():
    rows = [{"question_id": "q", "extracted": "x", "model": "M", "runtime": "llama.cpp"}]
    verdicts = {"q": True}
    plain = C.pair_artefact(_args(), rows, rows, verdicts, verdicts)
    flagged = C.pair_artefact(_args(flag="internal board only (decision 80)"), rows, rows, verdicts, verdicts)
    assert "flag" not in plain and flagged["flag"] == "internal board only (decision 80)"
    assert plain["verdict"] == "LEVEL" and plain["paired"]["common"] == 1     # the same verdict on the one task


def test_a_reply_holding_a_line_separator_does_not_split_the_file(tmp_path):
    """Rows are written with ensure_ascii=False, so a reply may hold U+2028 inside its string; the pair reads the
    file the way the harness wrote it. The mutant is str.splitlines, which splits there."""
    rows = [{"question_id": "a", "extracted": "x = 1"}, {"question_id": "b", "extracted": "s = '\u2028'"}]
    path = tmp_path / "replies.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert [r["question_id"] for r in C.rows_of(path)] == ["a", "b"]
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 3       # the mutant: a broken line


def test_the_parser_declares_the_flag():
    assert C.build_parser().parse_args(["--mode", "read", "--flag", "internal only"]).flag == "internal only"
    assert C.build_parser().parse_args(["--mode", "read"]).flag == ""
