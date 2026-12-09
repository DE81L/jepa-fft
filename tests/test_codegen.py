"""codegen: every task of both sets gets EvalPlus's chat instruction around its own prompt, in the release's order,
and a resumed run skips what is written. numpy only: no model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import codegen as G  # noqa: E402


def test_every_task_is_asked_with_evalplus_s_instruction(monkeypatch):
    sets = {"humanevalplus": [{"task_id": "HumanEval/0", "prompt": "def f(x):\n    \"\"\"Add one.\"\"\"\n"}],
            "mbppplus": [{"task_id": "Mbpp/2", "prompt": '"""\nWrite g.\nassert g(1) == 2\n"""\n'},
                         {"task_id": "Mbpp/3", "prompt": '"""\nWrite h.\n"""\n'}]}
    monkeypatch.setattr(G.CB, "load", lambda name: sets[name])
    got = G.prompts_of(["humanevalplus", "mbppplus"])
    assert [g["task_id"] for g in got] == ["HumanEval/0", "Mbpp/2", "Mbpp/3"]
    assert got[0]["prompt"] == ("Please provide a self-contained Python script that solves the following problem in a "
                                "markdown code block:\n```\ndef f(x):\n    \"\"\"Add one.\"\"\"\n```")
    assert G.prompts_of(["mbppplus"], limit=1)[0]["task_id"] == "Mbpp/2"


def test_any_prompt_set_can_be_asked_on_the_same_footing(tmp_path):
    f = tmp_path / "codemem.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in (
        {"task_id": "cm-001-p1:floor", "probe_id": "cm-001-p1", "arm": "floor", "prompt": "write f"},
        {"task_id": "cm-001-p1:ceiling", "probe_id": "cm-001-p1", "arm": "ceiling", "prompt": "given x, write f"})))
    got = G.prompts_file(f)
    assert [g["task_id"] for g in got] == ["cm-001-p1:floor", "cm-001-p1:ceiling"] and got[0]["arm"] == "floor"
    assert got[1]["prompt"] == "given x, write f" and got[0]["set"] == "custom"
    f.write_text(json.dumps({"task_id": "a", "prompt": "p"}) + "\n" + json.dumps({"task_id": "a", "prompt": "q"}) + "\n")
    with pytest.raises(SystemExit, match="repeat"):
        G.prompts_file(f)
    f.write_text(json.dumps({"probe_id": "b", "prompt": "p"}) + "\n")
    with pytest.raises(SystemExit, match="task_id"):
        G.prompts_file(f)


def test_a_pinned_model_loads_its_tokenizer_and_weights_at_the_pin_and_any_other_by_name(monkeypatch):
    """A load by name follows the cache's main, which an online load moves: on 2026-11-10 it pointed at a snapshot
    holding MiniCPM5-2B's tokenizer and no weights, and the offline load failed."""
    import types

    asked = []

    class Loaded:
        def to(self, device):
            return self

        def eval(self):
            return self

    def loader(kind):
        def from_pretrained(name, **kw):
            asked.append((kind, name, kw.get("revision", "by name")))
            return Loaded()
        return types.SimpleNamespace(from_pretrained=from_pretrained)

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=loader("tok"), AutoModelForCausalLM=loader("lm"), BitsAndBytesConfig=lambda **kw: kw))
    pin = G.REVISIONS["openbmb/MiniCPM5-2B"]
    G.Plain("openbmb/MiniCPM5-2B", "cpu")
    G.Plain("openbmb/MiniCPM5-2B", "cuda", nf4=True)
    G.Plain("runs/doc-apply-10x/B/merged", "cpu")                      # a local folder has no revision
    assert asked == [("tok", "openbmb/MiniCPM5-2B", pin), ("lm", "openbmb/MiniCPM5-2B", pin)] * 2 + \
        [("tok", "runs/doc-apply-10x/B/merged", "by name"), ("lm", "runs/doc-apply-10x/B/merged", "by name")]
    assert len(pin) == 40 and int(pin, 16) >= 0                        # a commit, never a branch that moves


def test_a_model_with_its_own_code_loads_as_its_card_says_and_no_other_does(monkeypatch):
    """OrbitLM-1.8B-Thinking, the board's first named comparand (docs/plan/orbitlm-pair-claim.md): its code trusted at
    its pin, all four passes, the head and the exit gate left unquantized, the cuDNN kernel off, and its prompt
    opening with the token its training opened every dialogue with -- for that model alone, and the tokenizer itself
    untouched (its pre-build read, 2026-11-27: the model line would have died at the trust check after the download)."""
    import types

    asked, cudnn = [], []

    class Loaded:
        def to(self, device):
            return self

        def eval(self):
            return self

    class Tok:
        def apply_chat_template(self, messages, tokenize=False, **kw):
            return [1, 2, 3] if tokenize else "RENDERED"

        def __call__(self, *a, **k):
            return "encoded"

    def loader(kind):
        def from_pretrained(name, **kw):
            asked.append((kind, name, kw))
            return Tok() if kind == "tok" else Loaded()
        return types.SimpleNamespace(from_pretrained=from_pretrained)

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        bfloat16="bf16", backends=types.SimpleNamespace(cuda=types.SimpleNamespace(enable_cudnn_sdp=cudnn.append))))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=loader("tok"), AutoModelForCausalLM=loader("lm"), BitsAndBytesConfig=lambda **kw: kw))
    orbit = "ai-forever/OrbitLM-1.8B-Thinking"
    reader = G.Plain(orbit, "cuda", nf4=True)
    tok_kw, lm_kw = asked[0][2], asked[1][2]
    assert tok_kw == {"revision": G.REVISIONS[orbit], "trust_remote_code": True}
    assert (lm_kw["revision"], lm_kw["trust_remote_code"], lm_kw["early_exit_threshold"]) == (
        G.REVISIONS[orbit], True, None)
    assert lm_kw["use_kernels"] is False                              # no hub kernel at the norm's first call
    assert lm_kw["quantization_config"]["llm_int8_skip_modules"] == ["lm_head", "early_exit_gate"]
    assert lm_kw["quantization_config"]["bnb_4bit_quant_type"] == "nf4" and lm_kw["device_map"] == {"": "cuda"}
    assert len(G.REVISIONS[orbit]) == 40 and int(G.REVISIONS[orbit], 16) >= 0
    assert cudnn == [False]                                   # the card's example, once
    assert reader.tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                          add_generation_prompt=True) == "<|endoftext|>RENDERED"
    assert reader.tok.apply_chat_template([], tokenize=True) == [1, 2, 3]   # token ids are left as the library gives them
    assert reader.tok("x") == "encoded"                        # the tokenizer object itself stays
    asked.clear()
    G.Plain("openbmb/MiniCPM5-2B", "cuda", nf4=True)
    tok_kw, lm_kw = asked[0][2], asked[1][2]
    assert "trust_remote_code" not in tok_kw and "early_exit_threshold" not in lm_kw and "use_kernels" not in lm_kw
    assert "llm_int8_skip_modules" not in lm_kw["quantization_config"] and len(cudnn) == 1


def test_4bit_is_only_a_baselines():
    """The shipped base runs as it ships. (A --model with thinking on is decision 90's thinking row since 2026-10-30,
    held to the product's budget by `thinking_row_check`: tests/test_codegen_thinking.py.)"""
    with pytest.raises(SystemExit, match="4-bit"):
        G.main(["--nf4", "--thinking", "off"])


def test_a_machine_without_a_sensor_runs_only_when_told_it_is_not_the_laptop(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ROOT", tmp_path)
    monkeypatch.setattr(G.CB, "load", lambda name: [{"task_id": "Mbpp/2", "prompt": "p"}])

    class NoSensor(G.S1.Guard):                         # a cloud VM: no hwmon to read
        def __init__(self, **kw):
            super().__init__(lambda: None, **kw)

    monkeypatch.setattr(G.S1, "Guard", NoSensor)
    with pytest.raises(SystemExit, match="--no-guard"):
        G.main(["--sets", "mbppplus", "--out", "r.jsonl"])
    loaded = []
    monkeypatch.setattr(G, "Plain", lambda *a, **k: loaded.append(a) or (_ for _ in ()).throw(RuntimeError("loaded")))
    with pytest.raises(RuntimeError, match="loaded"):                  # past the sensor check, to the model
        G.main(["--sets", "mbppplus", "--out", "r.jsonl", "--no-guard", "--model", "m", "--thinking", "off"])


def test_a_resumed_run_skips_what_is_written_and_a_fresh_one_refuses_a_file(tmp_path, monkeypatch):
    out = tmp_path / "replies.jsonl"
    out.write_text(json.dumps({"task_id": "Mbpp/2", "reply": "x"}) + "\n")
    assert G.done_ids(out) == {"Mbpp/2"}
    monkeypatch.setattr(G, "ROOT", tmp_path)
    monkeypatch.setattr(G.CB, "load", lambda name: [{"task_id": "Mbpp/2", "prompt": "p"}])
    with pytest.raises(SystemExit, match="--resume"):
        G.main(["--sets", "mbppplus", "--out", "replies.jsonl"])
