"""Row A38 step 5 (`scripts/a38_step5.py`) on a fake model: the plan re-runs exactly the items whose
think block did not close and checks a seeded sample of the rest; a check item that does not reproduce
step 4's reply stops the step before any bar (the carry-over's mutant); the merge takes the fresh
record only where an item was re-run; and the bars read the merged replies, passing and failing."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def step5():
    spec = importlib.util.spec_from_file_location("a38_step5", ROOT / "scripts" / "a38_step5.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["a38_step5"] = mod
    spec.loader.exec_module(mod)
    return mod


def write_step4(tmp_path, S, *, n=8, unclosed=(0, 1)):
    """Step 4 on GSM8K: base right everywhere, think wrong on its unclosed items and right elsewhere."""
    P = S.P
    items = [P.Item(task="gsm8k", id=f"gsm8k:{i}", prompt=f"What is {i} + 1?", gold=str(i + 1), group="gsm8k")
             for i in range(n)]
    recs, base_q, think_q = [], [], []
    for i, it in enumerate(items):
        shut = i in unclosed
        reply = "<think>\nstill working" if shut else f"<think>\nok\n</think>\n\nThe answer is {i + 1}."
        recs.append({"arm": P.THINK, "task": "gsm8k", "id": it.id, "prompt_sha256": P._sha(it.prompt),
                     "think_unclosed": shut, "correct": int(not shut), "reply": reply})
        base_q.append({"id": it.id, "correct": 1})
        think_q.append({"id": it.id, "correct": int(not shut)})
    records = tmp_path / "step4-records.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in recs))
    run = tmp_path / "step4.json"
    run.write_text(json.dumps({"results": {P.BASE: {"gsm8k": {"per_question": base_q}},
                                           P.THINK: {"gsm8k": {"per_question": think_q}}}}))
    return items, records, run, {r["id"]: r for r in recs}


def args_for(S, tmp_path, records, run, **kw):
    return S.parse_args(["--step4-runs", str(run), "--step4-records", str(records), "--check", "2",
                         "--json", str(tmp_path / "s5.json"), "--md", str(tmp_path / "s5.md"),
                         "--records", str(tmp_path / "s5-records.jsonl"), "--boot", "200"]
                        + [x for k, v in kw.items() for x in (f"--{k}", str(v))])


def test_the_plan_reruns_the_unclosed_and_checks_a_seeded_sample(tmp_path):
    S = step5()
    _, records, _, _ = write_step4(tmp_path, S)
    think = S.think_records([records])
    plan = S.plan(think, n_check=2, seed=0)["gsm8k"]
    assert plan["rerun"] == ["gsm8k:0", "gsm8k:1"] and len(plan["check"]) == 2
    assert not set(plan["check"]) & set(plan["rerun"]) and plan == S.plan(think, n_check=2, seed=0)["gsm8k"]


def test_a_closed_block_whose_answer_the_budget_cut_is_rerun_and_never_a_check(tmp_path):
    """The first run's stop (2026-10-02): a block that closed but an answer cut at 2,048 continues at
    4,096, so it must be re-run. The mutant reading (unclosed blocks only) would draw it as a check."""
    S = step5()
    _, records, _, old = write_step4(tmp_path, S)
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    rows[5]["cut"] = True                      # closed block, answer cut
    records.write_text("".join(json.dumps(r) + "\n" for r in rows))
    think = S.think_records([records])
    plan = S.plan(think, n_check=10, seed=0)["gsm8k"]
    assert "gsm8k:5" in plan["rerun"] and "gsm8k:5" not in plan["check"]
    assert not rows[5]["think_unclosed"]


def test_a_finished_rerun_lifts_the_merged_score_and_the_bar_reads_it(tmp_path, monkeypatch):
    S = step5()
    items, records, run, old = write_step4(tmp_path, S)
    monkeypatch.setattr(S.P, "build_items", lambda tasks, seed: {"gsm8k": items})

    def model(item):
        if old[item.id]["think_unclosed"]:  # at 4,096 the block closes and the answer is right
            n = int(item.id.split(":")[1]) + 1
            return {"reply": f"<think>\nlonger\n</think>\n\nThe answer is {n}.", "routes": ["chat"], "seconds": 1.0}
        return {"reply": old[item.id]["reply"], "routes": ["chat"], "seconds": 0.5}

    state = S.run(args_for(S, tmp_path, records, run), turn_fn=model)
    assert all(c["same_reply"] for c in state["check"].values()) and len(state["fresh"]) == 2
    gsm = state["bars"]["tasks"]["gsm8k"]
    assert gsm["think_4096"] == 1.0 and gsm["passes"] and state["bars"]["passes_all"]
    assert state["reported"]["still_unclosed"] == 0
    # The mutant reading: step 4's own replies (no re-run) fail the same bar (0.75 against base 1.0).
    think = S.think_records([records])
    base = {"gsm8k": S.per_question([json.loads(run.read_text())], S.P.BASE, "gsm8k")}
    carried = S.bars({"gsm8k": S.merged("gsm8k", think, {})}, base, {"gsm8k": {}}, n_boot=100, seed=0)
    assert carried["tasks"]["gsm8k"]["passes"] is False


def test_a_check_item_that_does_not_reproduce_step_4_stops_the_step(tmp_path, monkeypatch):
    S = step5()
    items, records, run, old = write_step4(tmp_path, S)
    monkeypatch.setattr(S.P, "build_items", lambda tasks, seed: {"gsm8k": items})
    with pytest.raises(SystemExit, match="carry-over"):
        S.run(args_for(S, tmp_path, records, run), turn_fn=lambda item: {"reply": "something else", "routes": ["chat"],
                                                                         "seconds": 0.1})
    saved = json.loads((tmp_path / "s5.json").read_text())
    assert "carry-over check failed" in saved["stopped"] and "bars" not in saved and not saved["fresh"]
