"""base_search_read: Phase 1's pre-registered reading. The winner is the highest pooled pass@1, the throughput breaks a
tie, and the Phase-2 base must beat the strongest existing no-think row (won > lost AND p < 0.05). A thinking template
or an incomplete run is never ranked. Stub artefacts in codebars' own format; no model, no torch."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import base_search_read as R  # noqa: E402

HE, MB = "humanevalplus", "mbppplus"


@pytest.fixture(autouse=True)
def _stub_tasks(monkeypatch):
    # every stub reply answers HumanEval/0, whose entry point here is f; no EvalPlus data is loaded
    monkeypatch.setattr(R, "load_tasks", lambda: {"HumanEval/0": {"entry_point": "f"}})


def _artefact(path: Path, sets: dict[str, list[bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {s: {"tasks": len(xs), "replied": len(xs), "pass_at_1": round(sum(xs) / len(xs), 4), "lo": 0.0, "hi": 1.0,
               "per_task": [{"task_id": f"{s}/{i}", "correct": bool(v)} for i, v in enumerate(xs)]}
           for s, xs in sets.items()}
    path.write_text(json.dumps({"sets": rec}))


def _replies(root: Path, name: str, think: bool = False) -> None:
    p = root / f"docs/log/eval/{name}/standard-replies.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    reply = ("<think>hmm</think>" if think else "") + "```python\ndef f(): pass\n```"
    p.write_text(json.dumps({"task_id": "HumanEval/0", "reply": reply}) + "\n")


def _manifest(root: Path, name: str, seconds: float, stamp: str = "20261029T000000Z") -> None:
    p = root / f"docs/log/jobs/eval-{name}-{stamp}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"name": f"eval-{name}", "steps": [{"script": "codegen.py", "seconds": seconds}]}))


def _world(root: Path, cands: dict, comps: dict) -> None:
    """cands: name -> (he bools, mb bools or None, think, seconds); comps: name -> (he bools, flag[, mb bools])."""
    rows = {}
    for name, (he, flag, *mb) in comps.items():
        _artefact(root / f"docs/log/{name}.json", {HE: he, **({MB: mb[0]} if mb else {})})
        rows[name] = {"spec": "hf:x", "standard": f"docs/log/{name}.json", **({"flag": flag} if flag else {})}
    for name, (he, mb, think, seconds) in cands.items():
        sets = {HE: he, **({MB: mb} if mb is not None else {})}
        _artefact(root / f"docs/log/eval/{name}/standard.json", sets)
        _replies(root, name, think)
        _manifest(root, name, seconds)
        rows[name] = {"spec": f"hf:{name} (nf4)", "standard": f"docs/log/eval/{name}/standard.json"}
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs/leaderboard.json").write_text(json.dumps({"reference": None, "rows": rows}))


def _read(root: Path, cands: str, comps: str = "big,pub", *extra: str) -> dict:
    R.main(["--candidates", cands, "--comparators", comps, "--root", str(root), "--json", "out.json", *extra])
    return json.loads((root / "out.json").read_text())


N = 20
WEAK = [True] * 6 + [False] * 14            # 0.30 on HE+
STRONG_HE = [True] * 18 + [False] * 2       # 0.90: beats WEAK on 12 tasks, loses none -> p < 0.05


def test_winner_beats_the_strongest_comparator_and_becomes_the_base(tmp_path):
    _world(tmp_path, {"good": (STRONG_HE, [True] * N, False, 100.0)},
           {"big": (WEAK, "restricted"), "pub": ([True] * 3 + [False] * 17, None)})
    out = _read(tmp_path, "good")
    assert out["candidate_winner"] == "good" and out["phase2_base"] == "good" and not out["no_new_base"]
    assert out["strongest_comparator"] == "big"                 # the higher HE+ comparator, flag or not
    assert out["candidates"]["good"]["pooled"]["n"] == 2 * N
    assert out["candidates"]["good"]["dtype"] == "nf4"
    assert out["best_publishable"]["against"] == "pub"


def test_won_more_but_not_significant_is_no_new_base(tmp_path):
    # the candidate wins 3 tasks and loses 1 against the comparator: won > lost, but exact McNemar p = 0.625.
    # A mutant "beats" that only checks won > lost would crown it; the pre-registered rule keeps the comparator.
    comp = [True] * 10 + [False] * 10
    cand = [True] * 9 + [False] + [True] * 3 + [False] * 7      # loses task 9, wins tasks 10..12
    _world(tmp_path, {"meh": (cand, [True] * N, False, 100.0)}, {"big": (comp, None), "pub": (WEAK, None)})
    out = _read(tmp_path, "meh")
    vs = out["phase2_vs_strongest"]
    assert vs["won"] == 3 and vs["lost"] == 1 and vs["mcnemar_p"] > 0.05
    assert out["no_new_base"] and out["phase2_base"] == "big"


def test_an_unseparated_tie_goes_to_the_higher_measured_throughput(tmp_path):
    # identical pass@1 on every task: not separated (p = 1), so the faster run wins even though it is listed second
    same = [True] * 15 + [False] * 5
    _world(tmp_path, {"slow": (same, same, False, 400.0), "fast": (same, same, False, 100.0)},
           {"big": (WEAK, None), "pub": (WEAK, None)})
    out = _read(tmp_path, "slow,fast")
    assert not out["tie_break"]["separated"] and out["tie_break"]["by"] == "throughput"
    assert out["candidate_winner"] == "fast"


def test_a_template_that_thinks_or_an_incomplete_run_is_never_ranked(tmp_path):
    _world(tmp_path, {"thinks": (STRONG_HE, [True] * N, True, 100.0), "half": (STRONG_HE, None, False, 100.0),
                      "ok": (WEAK, [False] * N, False, 100.0)},
           {"big": ([False] * N, None), "pub": ([False] * N, None)})
    out = _read(tmp_path, "thinks,half,ok")
    assert out["ranked"] == ["ok"]                       # the two stronger rows are refused, not ranked
    assert "template thinks anyway" in out["candidates"]["thinks"]["status"]
    assert out["candidates"]["half"]["status"].startswith("incomplete")


def test_an_empty_think_prefill_is_not_thinking_but_any_content_is():
    # Granite 4.2 under enable_thinking=False prefills an empty <think></think>: that is thinking OFF
    assert not R.thinks("<think></think>```python\ndef f(): pass\n```")
    assert not R.thinks("<think>\n\n</think>\ndef f(): pass")
    assert not R.thinks("def f(): pass")
    assert R.thinks("<think>first I read the task</think>def f(): pass")
    assert R.thinks("<think>it runs on and never closes")          # an unclosed block that holds text


def test_a_heat_stopped_then_resumed_run_counts_all_of_its_wall_time(tmp_path):
    # a 300 s standard step that heat-stopped at 200 s and was resumed for the last 100 s: tasks / 300, not tasks / 100
    jobs = tmp_path / "docs/log/jobs"
    jobs.mkdir(parents=True)
    for stamp, secs in (("20261029T000000Z", 200.0), ("20261029T010000Z", 100.0)):
        _manifest(tmp_path, "x", secs, stamp)
    got = R.throughput("x", 600, tmp_path)
    assert got["seconds"] == 300.0 and got["tasks_per_s"] == 2.0 and len(got["manifests"]) == 2


def test_a_thinking_row_or_its_smoke_never_joins_the_no_think_rows_time(tmp_path):
    # the glob eval-x-*.json also matches x's thinking row and its smoke; only the job named exactly eval-x counts
    _manifest(tmp_path, "x", 300.0)
    _manifest(tmp_path, "x-think", 5000.0)
    _manifest(tmp_path, "x-think-smoke", 90.0)
    got = R.throughput("x", 600, tmp_path)
    assert got["seconds"] == 300.0 and got["tasks_per_s"] == 2.0 and len(got["manifests"]) == 1


GRANITE = "Here is a script.\n\n```markdown\n```python\ndef f():\n    return 1\n```\n```\n"


def test_a_format_that_buries_the_code_is_reported_not_ranked(tmp_path):
    # Granite 4.2's shape: the python block inside a markdown fence. The extractor takes the empty markdown block,
    # so a function the reply defines is lost: a FORMAT failure, never read as an incapable model
    assert "def f" in GRANITE and "def f" not in (R.P.extract_code(GRANITE, "f") or "")   # the shape really loses it
    _world(tmp_path, {"buried": (STRONG_HE, [True] * N, False, 100.0), "ok": (WEAK, [False] * N, False, 100.0)},
           {"big": ([False] * N, None), "pub": ([False] * N, None)})
    (tmp_path / "docs/log/eval/buried/standard-replies.jsonl").write_text(
        json.dumps({"task_id": "HumanEval/0", "reply": GRANITE}) + "\n")
    out = _read(tmp_path, "buried,ok")
    assert out["ranked"] == ["ok"]                                  # the stronger-scoring row is refused, not ranked
    buried, ok = out["candidates"]["buried"], out["candidates"]["ok"]
    assert buried["status"].startswith("format breaks extraction")
    assert buried["extraction"] == {"defines": 1, "lost": 1, "rate": 1.0}
    assert ok["extraction"]["rate"] == 0.0                          # a fenced python block extracts cleanly
    # its numbers measure the extractor, so none survive to be copied into a table as a capability reading
    assert buried["format_failed"] and buried["per_set"] is None and buried["pooled"] is None and buried["vs"] is None
    assert buried["diagnostic"] is None
    assert not ok["format_failed"] and ok["pooled"]["n"] == 2 * N and ok["vs"]["big"]["n"] == N
    (tmp_path / "docs/log/eval/buried/format-tolerant.json").write_text("{}")
    assert _read(tmp_path, "buried,ok")["candidates"]["buried"]["diagnostic"] == \
        "docs/log/eval/buried/format-tolerant.json"


def test_a_prefix_of_the_entry_is_not_a_definition_of_it(tmp_path):
    # entry `f`: a reply that defines only `f_helper` defines nothing the extractor could lose, so no false loss
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"task_id": "HumanEval/0", "reply": "```python\ndef f_helper():\n    pass\n```"}) + "\n")
    assert R.extraction_loss(p, {"HumanEval/0": {"entry_point": "f"}}) == {"defines": 0, "lost": 0, "rate": 0.0}


def test_an_understated_comparator_is_named(tmp_path):
    # the bar is never refused, but a comparator whose format loses its functions makes 'beats' easier: it is listed
    _world(tmp_path, {"c": (WEAK, [False] * N, False, 100.0)}, {"big": (WEAK, None), "pub": (WEAK, None)})
    big = tmp_path / "docs/log/eval/big/standard-replies.jsonl"
    big.parent.mkdir(parents=True, exist_ok=True)
    big.write_text(json.dumps({"task_id": "HumanEval/0", "reply": GRANITE}) + "\n")
    out = _read(tmp_path, "c")
    assert out["understated_comparators"] == ["big"] and out["comparators"]["big"]["understated"] is True


COMP = [True] * 10 + [False] * 10                                  # 0.50 on HE+
FAST = [True] * 9 + [False] + [True] * 3 + [False] * 7             # vs COMP 3-1: p 0.625, does not beat
SLOW = [True] * 17 + [False] * 3                                   # vs COMP 7-0: p 0.016, beats; vs FAST 5-0: p 0.0625


def test_a_base_reading_that_hinges_on_the_tie_break_says_so(tmp_path):
    # SLOW pools higher but does not separate from FAST, and FAST wins the tie on throughput. FAST does not beat the
    # comparator, SLOW would: the reading is "no new base" by a throughput coin-flip, and the artefact must say so
    _world(tmp_path, {"slow": (SLOW, [True] * N, False, 400.0), "fast": (FAST, [True] * N, False, 100.0)},
           {"big": (COMP, None), "pub": (WEAK, None)})
    out = _read(tmp_path, "slow,fast")
    assert out["ranked"] == ["slow", "fast"] and not out["tie_break"]["separated"]
    assert out["candidate_winner"] == "fast" and out["no_new_base"]
    ru = out["runner_up_vs_strongest"]
    assert ru["candidate"] == "slow" and ru["beats"] and (ru["pair"]["won"], ru["pair"]["lost"]) == (7, 0)
    assert out["phase2_hinges_on_tie_break"] is True
    # the same two runs with SLOW also the faster: the winner beats, the runner-up does not, and it still hinges
    _world(tmp_path, {"slow": (SLOW, [True] * N, False, 100.0), "fast": (FAST, [True] * N, False, 400.0)},
           {"big": (COMP, None), "pub": (WEAK, None)})
    out = _read(tmp_path, "slow,fast")
    assert out["candidate_winner"] == "slow" and not out["no_new_base"]
    assert out["runner_up_vs_strongest"]["candidate"] == "fast" and out["phase2_hinges_on_tie_break"] is True


def test_a_reading_that_would_not_change_does_not_hinge(tmp_path):
    same = [True] * 15 + [False] * 5
    _world(tmp_path, {"slow": (same, same, False, 400.0), "fast": (same, same, False, 100.0)},
           {"big": (WEAK, None), "pub": (WEAK, None)})
    out = _read(tmp_path, "slow,fast")
    assert out["runner_up_vs_strongest"]["beats"] and not out["no_new_base"]
    assert out["phase2_hinges_on_tie_break"] is False


def _thermal(root: Path, rows: dict) -> None:
    (root / "docs/log").mkdir(parents=True, exist_ok=True)
    (root / R.THERMAL).write_text(json.dumps({"rows": {
        n: {"governor": {"pauses": p, "hottest_c": 99.0}, "pause_share": s, "active_tasks_per_s": a}
        for n, (p, s, a) in rows.items()}}))


def test_the_thermal_record_sits_beside_throughput_and_never_decides(tmp_path):
    # fast wins the tie on wall time, but paused less: unpaused, slow is the quicker model. Reported, not decided by
    same = [True] * 15 + [False] * 5
    _world(tmp_path, {"slow": (same, same, False, 400.0), "fast": (same, same, False, 100.0)},
           {"big": (WEAK, None), "pub": (WEAK, None)})
    out = _read(tmp_path, "slow,fast")
    assert out["candidates"]["fast"]["thermal"] is None and "active_rate" not in out["tie_break"]   # no record: unread
    _thermal(tmp_path, {"slow": (500.0, 0.8, 0.9), "fast": (10.0, 0.05, 0.5)})
    out = _read(tmp_path, "slow,fast")
    assert out["candidate_winner"] == "fast"                                     # the rule still decides
    assert out["candidates"]["slow"]["thermal"] == {"pause_share": 0.8, "active_tasks_per_s": 0.9,
                                                     "pauses": 500.0, "hottest_c": 99.0}
    assert out["tie_break"]["active_rate"] == {"slow": 0.9, "fast": 0.5}
    assert out["tie_break"]["active_rate_agrees"] is False
    _thermal(tmp_path, {"slow": (500.0, 0.8, 0.4), "fast": (10.0, 0.05, 0.5)})
    assert _read(tmp_path, "slow,fast")["tie_break"]["active_rate_agrees"] is True


def test_the_old_he_only_rows_are_paired_beside_and_never_decide(tmp_path):
    # the new comparators decide; the old HE+-only row (beaten 10-0 here) only sits beside, paired on HE+ alone
    _world(tmp_path, {"c": (COMP, [True] * N, False, 100.0)},
           {"big": (COMP, None, [True] * N), "pub": (WEAK, None, [True] * N), "old": ([False] * N, None)})
    out = _read(tmp_path, "c", "big,pub", "--preview-comparators", "old,not-a-row")
    assert list(out["he_only_preview"]) == ["c"] and list(out["he_only_preview"]["c"]) == ["old"]
    old = out["he_only_preview"]["c"]["old"]
    assert (old["n"], old["won"], old["lost"]) == (N, 10, 0) and old["mcnemar_p"] < 0.05
    assert out["no_new_base"] and out["phase2_vs_strongest"]["n"] == 2 * N        # decided on the pooled 2N


def test_with_complete_comparators_the_strongest_is_by_pooled(tmp_path):
    # "he" is ahead on HE+ (0.90 vs 0.50) but behind pooled (0.45 vs 0.75); every comparator is complete, so the
    # strongest is read the way the candidates rank, pooled
    _world(tmp_path, {"c": (WEAK, [False] * N, False, 100.0)},
           {"he": (STRONG_HE, None, [False] * N), "pool": (COMP, None, [True] * N)})
    out = _read(tmp_path, "c", "he,pool")
    assert out["strongest_by"] == "pooled" and out["strongest_comparator"] == "pool"
    _world(tmp_path, {"c": (WEAK, [False] * N, False, 100.0)}, {"he": (STRONG_HE, None), "pool": (COMP, None)})
    out = _read(tmp_path, "c", "he,pool")
    assert out["strongest_by"] == HE and out["strongest_comparator"] == "he"     # HE+ alone: the old reading


def test_no_ranked_candidate_keeps_the_comparator_as_the_base(tmp_path):
    _world(tmp_path, {"half": (STRONG_HE, None, False, 100.0)}, {"big": (WEAK, None), "pub": (WEAK, None)})
    out = _read(tmp_path, "half")
    assert out["candidate_winner"] is None and out["phase2_base"] == "big" and out["no_new_base"]
