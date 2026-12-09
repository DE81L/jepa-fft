"""evalmodel: every model's job asks the same bars the same way, and the leaderboard reads only finished runs, each
against the reference row task by task. Stub artefacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import codemem_gen as CG  # noqa: E402
import evalmodel as V  # noqa: E402


def test_standard_only_runs_exactly_the_full_pipelines_standard_steps_and_registers_no_codemem(tmp_path):
    full = V.config_for("cand", "hf:org/m", nf4=True)
    short = V.config_for("cand", "hf:org/m", nf4=True, standard_only=True)
    assert [s["script"] for s in short["steps"]] == ["codegen.py", "codebars.py"]
    # the same two steps, argument for argument, as the full pipeline: a trimmed candidate is read on one footing
    assert short["steps"] == full["steps"][:2] and short["name"] == full["name"]
    assert not any("codemem" in o for o in short["outputs"]) and short["publish"]
    reg = V.register("cand", "hf:org/m", True, tmp_path / "lb.json", standard_only=True)
    assert "codemem" not in reg["rows"]["cand"] and reg["rows"]["cand"]["standard"] == V.paths_for("cand")["standard"]
    assert "codemem" in V.register("full", "hf:org/m", True, tmp_path / "lb.json")["rows"]["full"]
    with pytest.raises(SystemExit, match="looped"):
        V.config_for("ours", "looped:runs/a64-coderun@2", standard_only=True)


def test_every_model_meets_the_same_steps_and_only_its_flags_differ():
    a = V.config_for("coder", "hf:Qwen/Qwen2.5-Coder-1.5B-Instruct")
    b = V.config_for("base", "shipped")
    assert [s["script"] for s in a["steps"]] == [s["script"] for s in b["steps"]] == [
        "codegen.py", "codebars.py", "codemem_gen.py", "codegen.py", "codemem_score.py"]
    assert a["steps"][0]["args"][:4] == ["--model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--thinking", "off"]
    mem = a["steps"][2]["args"]                                                    # every arm, from the pinned picks
    assert mem[mem.index("--arms") + 1] == ",".join(CG.ALL_ARMS) and mem[mem.index("--picks") + 1] == CG.PICKS
    think = b["steps"][2]["args"]                                       # the thinking base: the floor and ceiling only
    assert think[think.index("--arms") + 1] == "floor,ceiling" and "--picks" not in think
    nothink = V.config_for("base-nothink", "shipped-nothink")["steps"][2]["args"]
    assert nothink[nothink.index("--arms") + 1] == ",".join(CG.ALL_ARMS)
    assert b["steps"][0]["args"][:2] == ["--thinking", "on"] and "--model" not in b["steps"][0]["args"]
    assert "--start-below" in a["steps"][0]["args"] and a["publish"]                # the laptop
    box = V.config_for("coder", "hf:x", box=True)
    assert "--no-guard" in box["steps"][0]["args"] and not box["publish"]          # a rented box
    assert "--nf4" in V.config_for("c3", "hf:x", nf4=True)["steps"][0]["args"]
    for bad in ("Coder", "a b", "", "qwen3.5-4b", "x" * 60):    # a dot, or too long for run_job's job name
        with pytest.raises(SystemExit):
            V.config_for(bad, "shipped")
    with pytest.raises(SystemExit, match="--model"):
        V.config_for("x", "llama")
    ours = V.config_for("ours-k2", "looped:runs/a64-coderun@2")
    assert [s["script"] for s in ours["steps"]] == ["a64_coderun.py", "codebars.py", "codemem_gen.py", "a64_coderun.py",
                                                    "codemem_score.py"]
    assert ours["steps"][2]["args"][:-1] == mem[:-1]                    # the same prompts as every row, its own file
    gen, score = ours["steps"][0]["args"], ours["steps"][1]["args"]
    assert gen[gen.index("--read-loops") + 1] == 2 and "--guard" in gen          # read at its k, guarded on the laptop
    assert score[score.index("--replies") + 1] == "docs/log/eval/ours-k2/standard-replies-loops2.jsonl"
    assert "--guard" not in V.config_for("ours-k2", "looped:runs/a64-coderun@2", box=True)["steps"][0]["args"]


def _codebars(path: Path, right: set[int], n: int = 10, replied: int | None = None) -> None:
    per = [{"task_id": f"HE/{i}", "correct": int(i in right)} for i in range(n)]
    path.write_text(json.dumps({"sets": {"humanevalplus": {"tasks": n, "replied": n if replied is None else replied,
                                                           "pass_at_1": len(right) / n, "lo": 0.0, "hi": 1.0,
                                                           "per_task": per}}}))


def test_the_leaderboard_reads_finished_runs_against_the_reference(tmp_path):
    _codebars(tmp_path / "ref.json", set(range(5)))
    _codebars(tmp_path / "good.json", set(range(10)))
    _codebars(tmp_path / "cut.json", set(range(3)), replied=6)                   # stopped part-way
    (tmp_path / "mem.json").write_text(json.dumps({
        "floor": {"e1": 0.2, "ci95": [0.1, 0.3], "n": 2, "per_probe": {"p1": 0, "p2": 1}},
        "ceiling": {"e1": 1.0, "ci95": [1.0, 1.0], "n": 2, "per_probe": {"p1": 1, "p2": 1}},
        "memory": {"e1": 0.5, "ci95": [0.0, 1.0], "n": 2, "replied": 2, "per_probe": {"p1": 1, "p2": 0}},
        "memory_foreign": {"e1": 0.0, "ci95": [0.0, 0.0], "n": 2, "replied": 1, "per_probe": {"p1": 0, "p2": 0}},
        "claims": {"refused": "an arm the claims read did not reply to every probe"}}))
    reg = {"reference": "ref", "rows": {"ref": {"spec": "shipped", "standard": "ref.json", "codemem": "mem.json"},
                                        "good": {"spec": "hf:g", "standard": "good.json"},
                                        "cut": {"spec": "hf:c", "standard": "cut.json"}}}
    board = V.leaderboard(reg, root=tmp_path)
    assert board["rows"]["good"]["bars"]["humanevalplus"]["vs_reference"] == {"n": 10, "won": 5, "lost": 0,
                                                                             "mcnemar_p": 0.0625}
    assert "vs_reference" not in board["rows"]["ref"]["bars"]["humanevalplus"]
    assert board["rows"]["cut"]["bars"] == {}                                  # nothing read from a partial run
    assert board["rows"]["ref"]["bars"]["codemem_ceiling"]["value"] == 1.0
    assert board["rows"]["ref"]["bars"]["codemem_memory"]["value"] == 0.5               # a memory arm, where run
    assert "codemem_memory_foreign" not in board["rows"]["ref"]["bars"]                # stopped part-way: not read
    assert "refused" in board["rows"]["ref"]["codemem_claim"] and "codemem_claim" not in board["rows"]["good"]
    table = V.markdown(board)
    assert "| ref (reference) |" in table and "1.000 [1.00, 1.00] n=2" in table
    mbpp = json.loads((tmp_path / "good.json").read_text())
    (tmp_path / "good-mbpp.json").write_text(json.dumps({"sets": {"mbppplus": mbpp["sets"]["humanevalplus"]}}))
    reg["rows"]["two"] = {"spec": "hf:t", "standard": ["good.json", "good-mbpp.json"], "flag": "licence unread"}
    board = V.leaderboard(reg, root=tmp_path)
    assert set(board["rows"]["two"]["bars"]) == {"humanevalplus", "mbppplus"}            # one file a set, merged
    assert "| two (flag: licence unread) |" in V.markdown(board) and board["rows"]["good"]["flag"] is None


def test_phase_c_bars_are_opt_in_and_read_beside_the_rest(tmp_path, monkeypatch):
    plain = V.config_for("m", "hf:Qwen/X")
    assert not any(s["script"] in ("codeagent.py", "exercism.py") for s in plain["steps"])
    monkeypatch.setattr(V, "xprime_ready", lambda root=V.ROOT: False)
    cfg = V.config_for("m", "hf:Qwen/X", agentic=True, exercism=True)
    scripts = [(s["script"], s["args"][1]) for s in cfg["steps"]]
    assert scripts[-6:] == [("codeagent.py", "run"), ("codeagent.py", "score"), ("codeagent.py", "read"),
                            ("exercism.py", "check"), ("exercism.py", "run"), ("exercism.py", "read")]
    run = next(s["args"] for s in cfg["steps"] if s["script"] == "codeagent.py")
    assert run[run.index("--t1") + 1] == V.paths_for("m")["standard_replies"]       # turn 1 is the bar's reply
    monkeypatch.setattr(V, "xprime_ready", lambda root=V.ROOT: True)
    sets = [s["args"][3] for s in V.config_for("m", "hf:Qwen/X", exercism=True)["steps"]
            if s["script"] == "exercism.py" and s["args"][1] == "run"]
    assert sets == ["x", "xprime"]
    loop = V.config_for("ours", "looped:runs/mini@2", agentic=True)
    run = next(s["args"] for s in loop["steps"] if s["script"] == "codeagent.py")
    assert run[run.index("--t1") + 1].endswith("standard-replies-loops2.jsonl")
    with pytest.raises(SystemExit, match="thinks"):
        V.config_for("s", "shipped", agentic=True)
    (tmp_path / "ag.json").write_text(json.dumps({"claim": {"uses_feedback": False}, "scores": {"disjoint": {
        "pooled": {"arms": {"T1": {"pass": 0.3, "lo": 0.2, "hi": 0.4, "n": 541},
                            "MT": {"pass": 0.31, "lo": 0.2, "hi": 0.4, "n": 541}}}}}}))
    (tmp_path / "x.json").write_text(json.dumps({"n": 2, "pass_at_1": {"value": 0.5, "lo": 0.0, "hi": 1.0},
                                                 "pass_at_2": {"value": 1.0, "lo": 1.0, "hi": 1.0},
                                                 "per": {"pass_at_1": {"a": True, "b": False},
                                                         "pass_at_2": {"a": True, "b": True}}}))
    reg = {"reference": None, "rows": {"m": {"spec": "hf:Qwen/X", "agentic": "ag.json", "exercism": "x.json"}}}
    row = V.leaderboard(reg, root=tmp_path)["rows"]["m"]
    assert row["bars"]["L1_MT"]["value"] == 0.31 and row["bars"]["X_pass_at_2"]["value"] == 1.0
    assert row["agentic_claim"] == {"uses_feedback": False}


def test_writing_a_config_registers_its_row(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    assert V.main(["--write-config", "--model", "shipped", "--name", "base", "--registry", "configs/lb.json"]) == 0
    reg = json.loads((tmp_path / "configs" / "lb.json").read_text())
    assert reg["reference"] == "base" and reg["rows"]["base"]["standard"] == "docs/log/eval/base/standard.json"
    assert (tmp_path / "configs" / "eval-base.json").exists()
