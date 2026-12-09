"""Wall 2 hit 1's pieces that need no laptop: the conversion command lines, the server's launch (every layer on the
GPU, few non-polling threads, no template), the greedy completion request with the HF row's ids as its prompt, the
reply's shape, and the read's comparison against the HF batch-1 row (rate gain, the 2x rule, same text, same code,
pass beside pass)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import minicpm_gguf as M  # noqa: E402


def test_the_tools_directory_is_made_absolute_before_any_path_is_joined_or_used_as_cwd():
    """Hit 1's first run (job 61d6, 2026-11-10) failed in seconds: a relative --tools joined with the fork's source and
    then used as the converter's working directory doubled the path."""
    assert M.tools_path("runs/dory") == M.ROOT / "runs" / "dory"
    assert M.tools_path("/abs/dory") == Path("/abs/dory")
    p = {"src": M.tools_path("runs/dory") / "llama.cpp-dory", "build": Path("/b"), "server": Path("/s"), "env": Path("/e")}
    assert M.convert_cmds(p, Path("/snap"), Path("/out"), "py")["q8_0"][2] == str(M.ROOT / "runs/dory/llama.cpp-dory")


def test_the_conversion_runs_the_forks_converter_then_its_quantizer():
    p = {"src": Path("/t/fork"), "build": Path("/t/fork/build"), "server": Path("/t/fork/build/bin/llama-server"), "env": Path("/t/env")}
    cmds = M.convert_cmds(p, Path("/snap"), Path("/out"), "py")
    assert cmds["q8_0"] == ["py", str(M.CONVERT), "/t/fork", "/snap", "--outfile", "/out/minicpm5-2b-q8_0.gguf", "--outtype", "q8_0"]
    # Q4_K_M comes from the bf16 GGUF: the quantizer refuses a q8_0 source (hit 1's third run, 2026-11-10)
    assert cmds["bf16"] == ["py", str(M.CONVERT), "/t/fork", "/snap", "--outfile", "/out/minicpm5-2b-bf16.gguf", "--outtype", "bf16"]
    assert cmds["Q4_K_M"] == ["/t/fork/build/bin/llama-quantize", "/out/minicpm5-2b-bf16.gguf", "/out/minicpm5-2b-Q4_K_M.gguf", "Q4_K_M"]
    assert list(cmds) == ["q8_0", "bf16", "Q4_K_M"]                    # the source is written before it is read


def test_the_forks_paths_survive_the_cwd_the_commands_run_in():
    # the configs pass --tools runs/dory, and every command runs with cwd = the fork's source (2026-11-10: the first run
    # failed in 3 s on runs/dory/llama.cpp-dory/runs/dory/llama.cpp-dory/convert_hf_to_gguf.py)
    p = M.fork_paths("runs/dory")
    assert all(v.is_absolute() for v in p.values())
    cmds = M.convert_cmds(p, Path("/snap"), Path("/out"), "py")
    for cmd in (cmds["q8_0"][2], cmds["Q4_K_M"][0]):          # the fork's source, and the quantizer as the executable
        assert p["src"] / cmd == Path(cmd) and str(Path(cmd)).startswith(str(ROOT / "runs/dory/llama.cpp-dory"))
    assert Path(cmds["q8_0"][1]).is_absolute()                 # the wrapper itself
    # the mutant, the first run's construction: a relative source joins onto the cwd a second time
    old = M.D.paths(Path("runs/dory"))
    assert old["src"] / M.convert_cmds(old, Path("/snap"), Path("/out"), "py")["q8_0"][2] != ROOT / "runs/dory/llama.cpp-dory"


def test_an_existing_output_is_kept_only_if_it_is_a_whole_gguf(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "GGUF_MIN_BYTES", 64)
    whole, stub, junk = tmp_path / "whole.gguf", tmp_path / "stub.gguf", tmp_path / "junk.gguf"
    whole.write_bytes(b"GGUF" + b"\0" * 100)
    stub.write_bytes(b"GGUF" + b"\0" * 10)                     # a quantize that died after its header (try 3's 5 MB file)
    junk.write_bytes(b"\xff\xfe??" + b"\0" * 100)              # 'invalid magic characters'
    assert M.usable_gguf(whole) and not M.usable_gguf(stub) and not M.usable_gguf(junk)
    assert not M.usable_gguf(tmp_path / "missing.gguf")


def test_the_vocab_check_compares_the_ggufs_tokenizer_with_hfs_and_can_fail(monkeypatch):
    class Tok:                                                  # the HF tokenizer: one id a character
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

        def decode(self, ids, clean_up_tokenization_spaces=False):
            return "".join(chr(i) for i in ids)

    def server(shift):                                          # llama-server's /tokenize and /detokenize, shifted by `shift`
        def post(port, route, body, timeout):
            if route == "/tokenize":
                return {"tokens": [ord(c) + shift for c in body["content"]]}
            return {"content": "".join(chr(i) for i in body["tokens"])}
        return post

    monkeypatch.setattr(M, "post_json", server(0))
    ok = M.vocab_check(1, Tok(), ["<chat>a", "<chat>b"], ["a", "b"], 5.0)
    assert ok["holds"] and ok["tokenize_equal"] == 2 and ok["detokenize_equal"] == 2 and ok["first_mismatch"] is None
    monkeypatch.setattr(M, "post_json", server(1))              # the mutant: a vocabulary off by one id
    bad = M.vocab_check(1, Tok(), ["<chat>a"], ["a"], 5.0)
    assert not bad["holds"] and bad["tokenize_equal"] == 0 and bad["first_mismatch"]["tokenize"] is False


def test_the_server_puts_every_layer_on_the_gpu_with_few_quiet_threads_and_no_template():
    argv = M.server_args(Path("/srv"), "/m.gguf", port=8094)
    assert argv[:3] == ["/srv", "-m", "/m.gguf"] and "-ngl" in argv and argv[argv.index("-ngl") + 1] == "999"
    assert argv[argv.index("--threads") + 1] == "2" and argv[argv.index("--poll") + 1] == "0"
    assert "--jinja" not in argv and "--override-kv" not in argv      # a plain Llama: no Dory loops, no template applied
    assert "--spec-type" not in argv


def test_the_speculative_launches_carry_the_forks_flags_and_the_drafter_needs_its_gguf():
    import pytest
    ngram = M.server_args(Path("/srv"), "/m.gguf", spec="ngram-simple")
    assert ngram[-6:] == ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "2", "--spec-ngram-simple-size-m", "10"]
    dspark = M.server_args(Path("/srv"), "/m.gguf", spec="draft-dspark", draft="/d.gguf")
    assert dspark[-8:] == ["--spec-type", "draft-dspark", "-md", "/d.gguf", "--spec-draft-ngl", "999", "--spec-draft-n-max", "7"]
    with pytest.raises(ValueError):
        M.server_args(Path("/srv"), "/m.gguf", spec="draft-dspark")
    p = {"src": Path("/t/fork"), "build": Path("/t/fork/build"), "server": Path("/t/fork/build/bin/llama-server"), "env": Path("/t/env")}
    assert M.drafter_cmd(p, Path("/dr"), Path("/tg"), Path("/out"), "py") == [
        "py", str(M.CONVERT), "/t/fork", "/dr", "--outfile", "/out/minicpm5-2b-dspark-f16.gguf", "--outtype", "f16", "--target-model-dir", "/tg"]
    assert M.DRAFTER_REVISION == "a63eb96b9bba7e999639d3fe3b6d70a0ea38eabd" and M.DRAFTER_BYTES == 647_558_522     # the pin, jepa-r4's and the API's
    row = M.reply_of({"content": "x", "timings": {"predicted_n": 20, "predicted_per_second": 90.0, "draft_n": 28, "draft_n_accepted": 16}}, 0.5, "q8_0", "draft-dspark")
    assert row["spec"] == "draft-dspark" and row["draft_n"] == 28 and row["draft_n_accepted"] == 16 and "timings" in row


def test_the_request_is_greedy_with_the_hf_rows_ids_as_prompt_and_stops_at_the_turn_end():
    body = M.completion_request([11, 22, 33], 2048)
    assert body["prompt"] == [11, 22, 33] and body["n_predict"] == 2048
    assert body["temperature"] == 0 and body["top_k"] == 1 and body["stop"] == ["</s>", "<|im_end|>"] and body["stream"] is False


def test_a_completion_becomes_a_row_with_the_servers_own_rate_and_the_stop_it_met():
    got = {"content": " ```python\nx\n``` ", "timings": {"predicted_n": 40, "prompt_n": 90, "predicted_per_second": 61.2, "prompt_per_second": 900.0},
           "stopped_word": True, "stopping_word": "<|im_end|>"}
    row = M.reply_of(got, 0.6543, "q8_0")
    assert row["reply"] == "```python\nx\n```" and row["new_tokens"] == 40 and row["prompt_tokens"] == 90
    assert row["cut"] is False and row["seconds"] == 0.654 and row["decode_tok_s"] == 61.2 and row["stop"] == "<|im_end|>"
    assert M.reply_of({"content": "x", "stopped_limit": True, "timings": {"predicted_n": 2048}}, 1.0, "Q4_K_M")["cut"] is True


def _rows(texts: dict[str, str], decode_tok_s: float, seconds: float, **extra) -> dict[str, dict]:
    """Rows of 100 new tokens each: the end-to-end rate is 100 / seconds, the server's decode-only rate beside."""
    return {t: {"task_id": t, "reply": txt, "decode_tok_s": decode_tok_s, "seconds": seconds, "new_tokens": 100, "cut": False,
                "vram_mib": 2400, **extra} for t, txt in texts.items()}


CODE = "```python\ndef f(x):\n    return x + 1\n```"
TASKS = {"HumanEval/0": {"entry_point": "f"}, "HumanEval/1": {"entry_point": "f"}, "HumanEval/2": {"entry_point": "f"}}


def test_the_read_compares_the_end_to_end_rate_text_code_and_pass_against_the_hf_row_and_applies_the_2x_rule():
    hf = _rows({"HumanEval/0": CODE, "HumanEval/1": CODE, "HumanEval/2": CODE}, 25.0, 4.2)          # 100 / 4.2 = 23.8 end to end
    gguf = _rows({"HumanEval/0": CODE,                                   # the same text
                  "HumanEval/1": "Here:\n" + CODE,                       # other text, the same code
                  "HumanEval/2": "```python\ndef f(x):\n    return x + 2\n```"}, 60.0, 2.0)    # other code; 50 tok/s end to end
    got = M.compare(gguf, hf, TASKS, {"HumanEval/0": True, "HumanEval/1": True, "HumanEval/2": False},
                    {"HumanEval/0": True, "HumanEval/1": True, "HumanEval/2": True})
    assert got["n"] == 3 and got["same_text"] == 1 and got["same_code"] == 2
    assert got["tok_s_median"] == 50.0 and got["decode_only_tok_s_median"] == 60.0       # the rule reads the end-to-end rate
    # the gain is over the HF row's own end-to-end rate on these tasks (23.81), never the 11-05 constant beside it
    assert got["hf_tok_s_median"] == round(100 / 4.2, 3) and got["hf_tok_s_1105_probe"] == 23.7
    assert got["gain_over_hf"] == round(50.0 / round(100 / 4.2, 3), 3) and got["hit_2_worth_it"] is True
    # a same-day HF row under the CPU cap runs at 18.6 a second: the same GGUF row now gains 2.69x, not 2.11x
    capped = M.compare(gguf, _rows({"HumanEval/0": CODE, "HumanEval/1": CODE, "HumanEval/2": CODE}, 25.0, 100 / 18.6),
                       TASKS, {}, {})
    assert capped["hf_tok_s_median"] == 18.6 and capped["gain_over_hf"] == round(50.0 / 18.6, 3)
    assert got["pass"] == {"n_scored": 3, "gguf": 2, "hf": 3, "same_verdict": 2}
    slow = M.compare(_rows({"HumanEval/0": CODE}, 80.0, 4.0), hf, TASKS, {}, {})           # 25 tok/s end to end: decode-only 80 does not count
    assert slow["n"] == 1 and slow["hit_2_worth_it"] is False and slow["pass"] is None
    assert M.compare({}, hf, TASKS, {}, {}) == {"n": 0}


def test_a_speculative_cell_is_read_against_its_plain_cell_with_the_drafters_acceptance():
    hf = _rows({"HumanEval/0": CODE, "HumanEval/1": CODE}, 25.0, 4.2)
    plain = _rows({"HumanEval/0": CODE, "HumanEval/1": CODE}, 60.0, 2.0)
    spec = _rows({"HumanEval/0": CODE, "HumanEval/1": CODE}, 150.0, 0.8, draft_n=140, draft_n_accepted=84)   # 125 tok/s; 84 accepted of 140
    got = M.compare(spec, hf, TASKS, {}, {}, plain)
    vs = got["vs_plain"]
    assert vs["n"] == 2 and vs["same_text"] == 2 and vs["same_code"] == 2 and vs["gain_over_plain"] == 2.5
    # 200 completion tokens over 32 verification steps (200 - 168 accepted): 6.25 completion tokens a step, the card's
    # measure (each step's own token counted; jepa-r4's read: a drafter matching the card reads 6.11 here, not 5.11),
    # and 5.25 accepted drafts a step beside
    assert vs["acceptance"] == 0.6 and vs["tokens_per_step"] == 6.25 and vs["accepted_per_step"] == 5.25
    assert vs["card_tokens_per_step"] == 6.11 and vs["far_below_card"] is False
    weak = M.compare(_rows({"HumanEval/0": CODE}, 70.0, 1.9, draft_n=140, draft_n_accepted=10), hf, TASKS, {}, {}, plain)
    assert weak["vs_plain"]["tokens_per_step"] == round(100 / 90, 3) and weak["vs_plain"]["far_below_card"] is True   # a mismatch flag
    assert "vs_plain" not in M.compare(plain, hf, TASKS, {}, {})


def test_a_refused_launch_is_read_as_the_crack_not_as_a_missing_cell(tmp_path, monkeypatch):
    import base_search_read as BSR
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(BSR, "load_tasks", lambda: TASKS)
    d = tmp_path / "docs" / "log" / "eval" / "minicpm5-2b-q8-dspark-b1"
    d.mkdir(parents=True)
    (d / "refused.json").write_text('{"error": "llama-server exited 1 before it was ready\\n  unknown draft model type", "argv": ["x"]}', encoding="utf-8")
    (d / "standard-replies.jsonl").write_text("", encoding="utf-8")
    assert M.main(["--mode", "read", "--json", "out.json"]) == 0
    got = __import__("json").loads((tmp_path / "out.json").read_text())
    cell = got["quants"]["q8_0+draft-dspark"]
    assert cell["status"] == "refused" and "unknown draft model type" in cell["error"]
    assert any(c["cell"] == "q8_0+draft-dspark" and c["what"] == "the fork refused the launch" for c in got["cracks"])
    assert got["quants"]["q8_0"] == {"status": "not run"} and got["verdict"]["best_quant"] is None
