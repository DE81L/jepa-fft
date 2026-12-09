"""evalmodel's thinking rows (decision 90): the hf-think spec, standard-only by pre-registration, no Phase C, and the
smoke config that runs the first N tasks under its own name without a registry row."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import evalmodel as V  # noqa: E402


def test_a_thinking_spec_turns_thinking_on_with_the_models_own_flags():
    assert V.model_flags("hf-think:Qwen/Qwen3.5-4B", True) == ["--model", "Qwen/Qwen3.5-4B", "--thinking", "on", "--nf4"]
    assert V.model_flags("hf:Qwen/Qwen3.5-4B", True) == ["--model", "Qwen/Qwen3.5-4B", "--thinking", "off", "--nf4"]
    assert V.thinks("hf-think:x") and V.thinks("shipped") and not V.thinks("hf:x") and not V.thinks("shipped-nothink")
    with pytest.raises(SystemExit, match="hf-think"):
        V.model_flags("think:x", False)


def test_a_thinking_row_is_standard_only_and_never_phase_c():
    with pytest.raises(SystemExit, match="standard-only"):
        V.config_for("qwen35-4b-nf4-think", "hf-think:Qwen/Qwen3.5-4B", nf4=True)
    with pytest.raises(SystemExit, match="think"):
        V.config_for("qwen35-4b-nf4-think", "hf-think:Qwen/Qwen3.5-4B", nf4=True, standard_only=True, agentic=True)
    cfg = V.config_for("qwen35-4b-nf4-think", "hf-think:Qwen/Qwen3.5-4B", nf4=True, standard_only=True, batch=2)
    assert cfg["name"] == "eval-qwen35-4b-nf4-think" and [s["script"] for s in cfg["steps"]] == ["codegen.py",
                                                                                                "codebars.py"]
    gen = cfg["steps"][0]["args"]
    assert gen[:5] == ["--model", "Qwen/Qwen3.5-4B", "--thinking", "on", "--nf4"] and "--batch" in gen
    assert gen[gen.index("--batch") + 1] == 2 and "--limit" not in gen
    assert "thinking row" in cfg["note"] and "1,536" in cfg["note"] and "thinking_rows_read" in cfg["note"]
    assert cfg["outputs"] == ["docs/log/eval/qwen35-4b-nf4-think/standard-replies.jsonl",
                              "docs/log/eval/qwen35-4b-nf4-think/standard.json"]


def test_a_smoke_runs_the_first_n_tasks_under_its_own_name_and_is_not_a_row(tmp_path, monkeypatch):
    cfg = V.smoke_config("qwen35-4b-nf4-think", "hf-think:Qwen/Qwen3.5-4B", 4, nf4=True, batch=2)
    assert cfg["name"] == "eval-qwen35-4b-nf4-think-smoke" and cfg["note"].startswith("SMOKE, never a row")
    gen = cfg["steps"][0]["args"]
    assert gen[-2:] == ["--limit", 4] and "--out" in gen
    assert gen[gen.index("--out") + 1] == "docs/log/eval/qwen35-4b-nf4-think-smoke/standard-replies.jsonl"
    assert all("-smoke/" in o for o in cfg["outputs"])
    with pytest.raises(SystemExit, match="at least 1"):
        V.smoke_config("x", "hf:y", 0)
    # through main: the smoke is written and nothing is registered
    monkeypatch.setattr(V, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    reg = tmp_path / "configs" / "leaderboard.json"
    reg.write_text(json.dumps({"reference": None, "rows": {}}))
    assert V.main(["--write-config", "--model", "hf-think:Qwen/Qwen3.5-4B", "--nf4", "--standard-only",
                   "--name", "qwen35-4b-nf4-think", "--smoke", "4", "--registry", "configs/leaderboard.json"]) == 0
    assert (tmp_path / "configs" / "eval-qwen35-4b-nf4-think-smoke.json").exists()
    assert json.loads(reg.read_text())["rows"] == {}
