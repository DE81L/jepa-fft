"""`scripts/lcb_v6.py`: the LiveCodeBench release_v6 harness's own suite.

The prompt and the extraction are the official runner's, mirrored verbatim, so the tests pin them
byte for byte against expected strings taken from the official repo at the commit in the NOTICE.
The scoring worker is exercised end to end on hand-made problems (a stdin pass, a stdin wrong
answer, a hang the global timeout kills, a functional pass and fail). The data layer is exercised
on synthetic parts, including the private-tests pickle fallback and the composition gate.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import pickle
import re
import subprocess
import sys
import zlib
from pathlib import Path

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

# a synthetic problem in the official parts' shape
STDIN_PROBLEM = {
    "question_id": "stdin-1", "question_title": "Sum Two", "platform": "atcoder",
    "question_content": "Read two integers and print their sum.",
    "contest_id": "abc1", "contest_date": "2024-06-01T00:00:00", "difficulty": "easy",
    "starter_code": "",
    "public_test_cases": json.dumps([
        {"input": "1 2\n", "output": "3\n", "testtype": "stdin"},
        {"input": "10 20\n", "output": "30\n", "testtype": "stdin"},
    ]),
    "private_test_cases": json.dumps([
        {"input": "5 7\n", "output": "12\n", "testtype": "stdin"},
    ]),
    "metadata": json.dumps({}),
}
FUNC_TESTS = [{"input": "2\n3", "output": "5", "testtype": "functional"}]
FUNC_PROBLEM = {
    "question_id": "func-1", "question_title": "Add", "platform": "leetcode",
    "question_content": "Given two integers, return their sum.",
    "contest_id": "lc1", "contest_date": "2024-06-02T00:00:00", "difficulty": "easy",
    "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:",
    "public_test_cases": json.dumps(FUNC_TESTS),
    "private_test_cases": json.dumps(FUNC_TESTS),
    "metadata": json.dumps({"func_name": "add"}),
}
PICKLED_PRIVATE = base64.b64encode(zlib.compress(pickle.dumps(
    [{"input": "8 9\n", "output": "17\n", "testtype": "stdin"}]))).decode("utf-8")


def _write_part(path: Path, problems: list[dict]) -> None:
    path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in problems), encoding="utf-8")


# --------------------------------------------------------------------------- the prompt parity

def test_prompt_without_starter_code_matches_official():
    head = lcb.parse_head(STDIN_PROBLEM)
    messages = lcb.build_messages(head)
    want = ("### Question:\nRead two integers and print their sum.\n\n"
            "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
            "(do not directly test on the sample inputs). Enclose your code within delimiters as "
            "follows. Ensure that when the python program runs, it reads the inputs, runs the "
            "algorithm and writes output to STDOUT.\n"
            "```python\n# YOUR CODE HERE\n```\n\n"
            "### Answer: (use the provided format with backticks)\n\n")
    assert messages[0] == {"role": "system", "content": lcb.SYSTEM_MESSAGE_GENERIC}
    assert messages[1] == {"role": "user", "content": want}


def test_prompt_with_starter_code_matches_official():
    head = lcb.parse_head(FUNC_PROBLEM)
    user = lcb.build_messages(head)[1]["content"]
    assert ("### Format: You will use the following starter code to write the solution to the problem "
            "and enclose your code within delimiters.\n"
            "```python\nclass Solution:\n    def add(self, a: int, b: int) -> int:\n```\n\n") in user
    assert head["test_type"] == "functional"


# --------------------------------------------------------------------------- the extraction parity

def test_extract_code_is_the_official_rule():
    assert lcb.extract_code("before\n```python\nprint(1)\n```\nafter") == "print(1)"
    # the last two fences win: an answer that explains inside a second block still reads its code
    assert lcb.extract_code("```\na\n```\nmid\n```\nb\n```\ntail") == "b"
    assert lcb.extract_code("a thought, no fences") == ""
    assert lcb.extract_code("only ``` one fence") == ""


# --------------------------------------------------------------------------- the data layer

def test_parse_tests_holds_the_pickle_fallback():
    problem = dict(STDIN_PROBLEM, private_test_cases=PICKLED_PRIVATE)
    io = lcb.input_output_of(problem)
    assert io["inputs"] == ["1 2\n", "10 20\n", "8 9\n"]
    assert io["outputs"] == ["3\n", "30\n", "17\n"]
    assert io["fn_name"] is None


def test_input_output_joins_public_then_private_and_fn_name():
    io = lcb.input_output_of(FUNC_PROBLEM)
    assert io["fn_name"] == "add" and len(io["inputs"]) == 2


def test_load_heads_sorts_and_filters_by_official_date(tmp_path):
    _write_part(tmp_path / "test.jsonl", [FUNC_PROBLEM, STDIN_PROBLEM])
    heads = lcb.load_heads(tmp_path, parts=["test.jsonl"])
    assert [h["question_id"] for h in heads] == ["func-1", "stdin-1"]  # the official sort by question_id
    assert [h["question_id"] for h in lcb.load_heads(tmp_path, start_date="2024-06-02",
                                                     parts=["test.jsonl"])] == ["func-1"]
    assert [h["question_id"] for h in lcb.load_heads(tmp_path, limit=1, parts=["test.jsonl"])] == ["func-1"]


def test_assert_release_gates_count_and_window(tmp_path):
    _write_part(tmp_path / "test.jsonl", [STDIN_PROBLEM])
    heads = lcb.load_heads(tmp_path, parts=["test.jsonl"])
    try:
        lcb.assert_release(heads)
        raise AssertionError("assert_release let 1 problem pass for 1055")
    except SystemExit as e:
        assert "1055" in str(e)
    june = dict(STDIN_PROBLEM, question_id="late-1", contest_date="2026-01-01T00:00:00")
    padded = [lcb.parse_head(dict(STDIN_PROBLEM, question_id=f"p-{i}")) for i in range(1054)] + \
             [lcb.parse_head(june)]
    try:
        lcb.assert_release(padded)  # the count holds, the window is what must fire here
        raise AssertionError("assert_release let a 2026 date pass")
    except SystemExit as e:
        assert "window" in str(e)


def test_write_payloads_writes_only_wanted(tmp_path):
    _write_part(tmp_path / "test.jsonl", [STDIN_PROBLEM, FUNC_PROBLEM])
    scratch = tmp_path / "scratch"
    found = lcb.write_payloads(tmp_path, {"stdin-1"}, scratch)
    assert found == 1 and (scratch / "stdin-1.json").exists() and not (scratch / "func-1.json").exists()
    payload = json.loads((scratch / "stdin-1.json").read_text())
    assert json.loads(payload["input_output"])["inputs"] == ["1 2\n", "10 20\n", "5 7\n"]


def test_manifest_holds_the_six_parts_in_order():
    entries = lcb.load_manifest()
    assert [e["name"] for e in entries] == lcb.RELEASE_PARTS
    assert all(e["sha256"] and e["bytes"] > 0 for e in entries)
    assert all(e["url"].startswith("https://huggingface.co/datasets/livecodebench/")
               and lcb.HF_REVISION in e["url"] for e in entries)


def test_manifest_part6_holds_the_downloaded_bytes():
    """The one part downloaded in full on 2026-11-25: its sha256 must still hold (the NOTICE's claim)."""
    real = Path("/tmp/opencode/lcb/test6.jsonl")
    if not real.exists():
        import pytest
        pytest.skip("the fetched part is not on this machine")
    entry = {e["name"]: e for e in lcb.load_manifest()}["test6.jsonl"]
    assert real.stat().st_size == entry["bytes"]
    import hashlib
    h = hashlib.sha256()
    with open(real, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == entry["sha256"]


# --------------------------------------------------------------------------- the serving contract

def test_argparse_declares_every_arg_the_serving_path_reads():
    """BCB's second job died in its smoke because the shared serving helper read args.start_below off
    a parser that did not declare it. This test reads dory_llamacpp's source for every args.<name> the
    serving path touches (serving itself, its guard_lines, cool_start and ready) and holds it against
    this script's argparse: a new read added to the serving path fails here, not on the laptop."""
    dory_src = (ROOT / "scripts" / "dory_llamacpp.py").read_text(encoding="utf-8")
    serving_names = {"serving", "guard_lines", "cool_start", "ready"}
    needed: set = set()
    for name in serving_names:
        block = re.search(rf"\ndef {name}\(.*?(?=\ndef |\Z)", dory_src, re.S)
        if block:
            needed |= set(re.findall(r"args\.([a-z_]+)", block.group(0)))
    mine = (ROOT / "scripts" / "lcb_v6.py").read_text(encoding="utf-8")
    dests = {o.replace("-", "_") for o in re.findall(r'add_argument\("--([a-z0-9-]+)"', mine)}
    missing = sorted(needed - dests)
    assert not missing, f"the serving path reads args.{missing} and this script's argparse lacks them"
    assert "start_below" in needed  # the control can fail: the scan actually saw the serving path


# --------------------------------------------------------------------------- the budget redo

def _row(qid, mode, finish, max_tokens, gguf="m.gguf", spec=None):
    return {"question_id": qid, "mode": mode, "gguf": gguf, "spec": spec, "finish": finish,
            "decoding": {"temperature": 0, "top_p": 1, "max_tokens": max_tokens}}


def test_mixed_fingerprint_refuses_mixed_budgets_and_foreign_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [
        _row("a", "no-think", "stop", 2048), _row("b", "no-think", "stop", 16384)]))
    try:
        lcb.mixed_fingerprint(path, "m.gguf", None)
        raise AssertionError("mixed budgets passed")
    except SystemExit as e:
        assert "one budget per mode" in str(e)
    path.write_text(json.dumps(_row("a", "no-think", "stop", 2048, gguf="other.gguf")) + "\n")
    try:
        lcb.mixed_fingerprint(path, "m.gguf", None)
        raise AssertionError("a foreign quant passed")
    except SystemExit as e:
        assert "quants" in str(e)


def test_mixed_fingerprint_holds_one_budget_per_mode(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [
        _row("a", "no-think", "stop", 2048), _row("b", "think", "length", 4096)]))
    lcb.mixed_fingerprint(path, "m.gguf", None)  # different modes may carry different budgets


# --------------------------------------------------------------------------- the sampled probe (wall 3)

def _sampled_row(qid, temperature=0.6, mode="no-think", finish="stop", max_tokens=13824):
    return {"question_id": qid, "mode": mode, "gguf": "m.gguf", "spec": None, "finish": finish,
            "decoding": {**lcb.sample_body(temperature, lcb.row_seed(0, qid, mode)), "max_tokens": max_tokens}}


def test_a_sampled_row_is_the_cards_sampler_at_its_temperature_with_its_own_seed():
    """The probe changes ONE thing against the board's sampled row (its temperature 1.0 hurt pass@1; the
    reopen condition is a cooler one): the card's top_p 0.95, repetition penalty 1.05, transformers' defaults
    for the rest, in transformers' sampler order. Each field was read from the fork at its pinned revision
    (2026-11-27): the chat endpoint copies these fields to the sampler, and the chain applies them in the
    order sent."""
    body = lcb.sample_body(0.6, 11)
    assert body == {"temperature": 0.6, "top_p": 0.95, "top_k": 50, "min_p": 0.0, "repeat_penalty": 1.05,
                    "repeat_last_n": 16384, "samplers": ["penalties", "temperature", "top_k", "top_p"], "seed": 11}
    assert body["samplers"][0] == "penalties" and body["samplers"][1] == "temperature"  # the penalty, then the temperature
    assert body["repeat_last_n"] > 1608 + 13824            # transformers' window is the whole sequence; the server's own is 64
    assert lcb.decode_fields(0, 5) == {"temperature": 0, "top_p": 1} and lcb.decode_fields(0.6, 11) == body
    seed = lcb.row_seed
    assert seed(0, "a", "no-think") == seed(0, "a", "no-think")                       # a row re-decoded is the same draw
    assert len({seed(0, "a", "no-think"), seed(0, "b", "no-think"), seed(0, "a", "think"),
                seed(1, "a", "no-think")}) == 4
    assert all(0 <= seed(0, f"q{i}", "no-think") < 2**31 for i in range(200))


def test_a_greedy_row_and_a_sampled_row_are_different_decodes():
    assert lcb.decode_signature(_row("a", "no-think", "stop", 2048)) == (0,)
    sampled = lcb.decode_signature(_sampled_row("a"))
    assert sampled[0] == 0.6 and len(sampled) == len(lcb.SAMPLED_FIELDS)
    assert lcb.decode_signature(_sampled_row("a", temperature=1.0)) != sampled
    assert lcb.decode_signature(_sampled_row("a")) == lcb.decode_signature(_sampled_row("b", max_tokens=4096))
    with pytest.raises(SystemExit, match="more than one decode \\(greedy; T 0.6\\)"):
        lcb.one_decode({(0,), sampled}, "the read (--replies)")
    lcb.one_decode({(0,)}, "a file")
    lcb.one_decode({sampled}, "a file")


def test_mixed_fingerprint_refuses_a_sampled_row_beside_a_greedy_one(tmp_path):
    """A resume must not add sampled rows to the greedy file, nor greedy ones to the probe's."""
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [
        _row("a", "no-think", "stop", 13824), _sampled_row("b")]))
    with pytest.raises(SystemExit, match="more than one decode"):
        lcb.mixed_fingerprint(path, "m.gguf", None)
    path.write_text("".join(json.dumps(r) + "\n" for r in [_sampled_row("a"), _sampled_row("b", finish="length")]))
    lcb.mixed_fingerprint(path, "m.gguf", None)
    path.write_text("".join(json.dumps(r) + "\n" for r in [_sampled_row("a"), _sampled_row("b", temperature=1.0)]))
    with pytest.raises(SystemExit, match="T 0.6; T 1.0"):
        lcb.mixed_fingerprint(path, "m.gguf", None)


def test_a_resume_cannot_append_another_decode_or_budget(tmp_path):
    """The cold read of the sampled probe (2026-11-27): the guard compared a file's rows among themselves, so a
    resume with another temperature, seed or budget appended rows of a second decode, caught only by the read
    after the GPU hours. The run now names what it is about to append, per mode, and the file must already
    hold it; a mode the run is not about to touch is not held to it (a redo resumed with one mode complete)."""
    greedy = tmp_path / "greedy.jsonl"
    greedy.write_text("".join(json.dumps(r) + "\n" for r in [_row("a", "no-think", "stop", 13824)]))
    same = {"no-think": ((0,), 13824)}
    lcb.mixed_fingerprint(greedy, "m.gguf", None, same)                      # the same decode and budget: a resume
    lcb.mixed_fingerprint(greedy, "m.gguf", None, {"think": ((0,), 4096)})   # nothing is about to be appended to no-think
    sampled = lcb.decode_signature(_sampled_row("a"))
    with pytest.raises(SystemExit, match="no-think rows decoded greedy at 13824 and this run decodes T 0.6 at 13824"):
        lcb.mixed_fingerprint(greedy, "m.gguf", None, {"no-think": (sampled, 13824)})
    with pytest.raises(SystemExit, match="greedy at 13824 and this run decodes greedy at 4096"):
        lcb.mixed_fingerprint(greedy, "m.gguf", None, {"no-think": ((0,), 4096)})
    probe = tmp_path / "probe.jsonl"
    probe.write_text("".join(json.dumps(r) + "\n" for r in [_sampled_row("a")]))
    with pytest.raises(SystemExit, match="T 0.6 at 13824 and this run decodes T 0.6 at 6144"):
        lcb.mixed_fingerprint(probe, "m.gguf", None, {"no-think": (sampled, 6144)})
    with pytest.raises(SystemExit, match="T 0.6 at 13824 and this run decodes greedy at 13824"):
        lcb.mixed_fingerprint(probe, "m.gguf", None, same)


def test_the_artefact_says_what_it_is_not():
    """The row's words belong to a greedy read of the whole release. A sampled decode is never the row, and a
    read of fewer problems than the release (a smoke, a probe's tasks) is a subset: shaped like the row, it
    must say so -- the probe's control file of 100 greedy rows would otherwise read as a 100-problem row."""
    row = {"no-think": 1055, "think": 1055}
    what, card = lcb.read_labels(row, False)
    assert what.startswith("LiveCodeBench release_v6, independent sub-4B row") and card == lcb.CARD_CLAIM
    what, card = lcb.read_labels({"no-think": 100}, False)
    assert "independent sub-4B row" in what and "a SUBSET" in what and "{'no-think': 100}" in what
    assert card == "none: a read of a subset does not verify the card"
    what, card = lcb.read_labels(row, True)
    assert "SAMPLED decode: not the greedy row" in what and "SUBSET" not in what
    assert card == "none: a sampled decode is not the row that verifies the card"
    what, card = lcb.read_labels({"no-think": 110}, True)
    assert "SAMPLED decode" in what and "a SUBSET" in what and card == "none: a read of a subset does not verify the card"


def test_the_cli_keeps_the_release_row_greedy_at_its_budgets():
    """`--budget` without `--redo-cut` and `--temperature` exist for a filtered probe: the release's own row
    (no filter) keeps its registered budgets, and a negative temperature is no decode."""
    with pytest.raises(SystemExit, match="release's own row keeps its registered budgets"):
        lcb.main(["--mode", "run", "--budget", "13824"])
    with pytest.raises(SystemExit, match="above 0"):
        lcb.main(["--mode", "run", "--temperature", "-0.5"])


def test_the_probe_ids_travel_as_the_committed_file_not_as_a_retyped_list(tmp_path):
    """The first draft of the probe's config held its 287 ids retyped, and the copy came out wrong. The run
    reads them from the selection's own artefact, in its order, or refuses."""
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"order": ["b", "a", "c_1"], "runaways": ["b"]}))
    assert lcb.tasks_from_json(path) == "b,a,c_1"
    for bad in ('{"order": []}', '{"order": [1, 2]}', '{"ids": ["a"]}', "not json"):
        path.write_text(bad)
        with pytest.raises(SystemExit, match="no selection artefact|must be a list"):
            lcb.tasks_from_json(path)
    with pytest.raises(SystemExit, match="not both"):
        lcb.main(["--mode", "run", "--tasks", "a", "--tasks-json", str(path)])
    with pytest.raises(SystemExit, match="no selection artefact"):
        lcb.main(["--mode", "run", "--tasks-json", str(tmp_path / "missing.json")])


def test_done_keys_and_redo_selection_shape():
    base = [_row("q1", "no-think", "stop", 2048), _row("q2", "think", "length", 4096),
            _row("q3", "no-think", "stop", 2048)]
    cut = [(r["question_id"], r["mode"]) for r in base if r.get("finish") == "length"]
    assert cut == [("q2", "think")]  # exactly the rows the budget cut, and nothing else


def test_select_redo_todo_resolves_against_full_heads(tmp_path):
    """The first redo's fault: a smoke-filtered head set named every other cut id 'missing'. The
    selection resolves against the full heads, takes the named modes only, and honours smoke/limit."""
    heads = [dict(lcb.parse_head(STDIN_PROBLEM), question_id=f"p{i}", test_type="stdin")
             for i in range(4)]
    base_path = tmp_path / "replies.jsonl"
    base_path.write_text("".join(json.dumps(r) + "\n" for r in [
        _row("p0", "no-think", "stop", 2048),
        _row("p1", "no-think", "length", 2048),
        _row("p2", "no-think", "length", 2048),
        _row("p3", "think", "length", 4096)]))
    todo = lcb.select_redo_todo(base_path, heads, ["no-think"], set())
    assert [(pr["question_id"], mode) for pr, mode in todo] == [("p1", "no-think"), ("p2", "no-think")]
    # the think cut row is outside the named modes; p0 finished and never redoes
    todo = lcb.select_redo_todo(base_path, heads, ["no-think"], set(), smoke=True)
    assert [(pr["question_id"], mode) for pr, mode in todo] == [("p1", "no-think"), ("p2", "no-think")]
    todo = lcb.select_redo_todo(base_path, heads, ["no-think", "think"], set(), limit=2)
    assert [(pr["question_id"], mode) for pr, mode in todo] == [("p1", "no-think"), ("p2", "no-think")]
    # have-keys are skipped (a resume)
    todo = lcb.select_redo_todo(base_path, heads, ["no-think"], {("p1", "no-think")})
    assert [(pr["question_id"], mode) for pr, mode in todo] == [("p2", "no-think")]
    # a cut id outside the heads is the hard stop
    try:
        lcb.select_redo_todo(base_path, heads[:2], ["no-think"], set())
        raise AssertionError("a missing id passed")
    except SystemExit as e:
        assert "release_v6 does not hold" in str(e)


def test_check_redo_pairing(tmp_path):
    base_path = tmp_path / "replies.jsonl"
    base_path.write_text("".join(json.dumps(r) + "\n" for r in [
        _row("q1", "no-think", "stop", 2048), _row("q2", "no-think", "length", 2048),
        _row("q4", "no-think", "length", 2048),
        _row("q3", "think", "length", 4096)]))
    redo_ok = [dict(_row("q2", "no-think", "stop", 13824),
                    redo_of={"file": str(base_path), "base_budget": 2048, "budget": 13824}),
               dict(_row("q4", "no-think", "stop", 13824),
                    redo_of={"file": str(base_path), "base_budget": 2048, "budget": 13824})]
    assert lcb.check_redo_pairing(base_path, redo_ok) == {}  # both cut no-think rows have their redos

    redo_of_uncut = [dict(_row("q1", "no-think", "stop", 13824),
                          redo_of={"file": str(base_path), "base_budget": 2048, "budget": 13824})]
    try:
        lcb.check_redo_pairing(base_path, redo_of_uncut)
        raise AssertionError("a redo of an uncut row passed")
    except SystemExit as e:
        assert "not 'length'" in str(e)

    redo_missing = [dict(_row("q3", "think", "stop", 13824),
                         redo_of={"file": str(base_path), "base_budget": 4096, "budget": 13824})]
    # completeness binds within the redone modes: the think redo covers think's one cut row, and the
    # no-think cut rows are not pending -- their mode was simply not redone yet (the interim read)
    assert lcb.check_redo_pairing(base_path, redo_missing) == {}
    redo_partial = [dict(_row("q2", "no-think", "stop", 13824),
                         redo_of={"file": str(base_path), "base_budget": 2048, "budget": 13824})]
    # but a PARTIAL redo of a redone mode names what stays cut -- and read() refuses on it
    assert lcb.check_redo_pairing(base_path, redo_partial) == {"no-think": 1}


# --------------------------------------------------------------------------- the scoring worker

def _score(io: dict, code: str, timeout: int = 6):
    """The worker end to end: written to a temp file, run as --mode run runs it."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="lcb-v6-test-") as tmp:
        worker = Path(tmp) / "worker.py"
        payload = Path(tmp) / "payload.json"
        worker.write_text(lcb.WORKER_PROGRAM, encoding="utf-8")
        payload.write_text(json.dumps({"sample": {"input_output": json.dumps(io)},
                                       "code": code, "timeout": timeout}))
        got = subprocess.run([sys.executable, "-I", "-B", str(worker), str(payload)],
                             capture_output=True, text=True, timeout=timeout * 4 + 30, cwd=tmp)
        lines = [ln for ln in got.stdout.splitlines() if ln.startswith("@@RESULT@@")]
        assert lines, f"no verdict; stderr: {got.stderr[-400:]}"
        return json.loads(lines[-1][len("@@RESULT@@"):])


def test_score_task_unwraps_the_scratch_payload(tmp_path):
    """The production path: a scratch file in the official sample's shape, through _score_task. The
    first LCB read scored -5 on all 2110 replies because the wrapper reached score_one whole."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    path = scratch / "stdin-1.json"
    path.write_text(json.dumps({"input_output": json.dumps(lcb.input_output_of(STDIN_PROBLEM))}),
                    encoding="utf-8")
    good = "a, b = map(int, input().split())\nprint(a + b)\n"
    results, metadata = lcb._score_task((str(path), good, 6))
    assert results == [True, True, True], metadata
    bad = "a, b = map(int, input().split())\nprint(a * b)\n"
    results, metadata = lcb._score_task((str(path), bad, 6))
    assert results == [-2] and metadata["error_code"] == -2


def test_worker_scores_a_passing_stdin_program():
    verdict = _score(lcb.input_output_of(STDIN_PROBLEM), "a, b = map(int, input().split())\nprint(a + b)\n")
    assert verdict["results"] == [True, True, True]


def test_worker_scores_a_wrong_stdin_answer():
    verdict = _score(lcb.input_output_of(STDIN_PROBLEM), "a, b = map(int, input().split())\nprint(a * b)\n")
    assert verdict["results"][0] == -2 and "Wrong answer" in verdict["metadata"]["error_message"]


def test_worker_scores_a_functional_program():
    io = lcb.input_output_of(FUNC_PROBLEM)
    assert len(io["inputs"]) == 2  # the one test read twice: public and private hold the same row
    good = "class Solution:\n    def add(self, a, b):\n        return a + b\n"
    bad = "class Solution:\n    def add(self, a, b):\n        return a - b\n"
    assert _score(io, good)["results"] == [True, True]
    bad_verdict = _score(io, bad)  # call-based: a wrong answer returns [False] at once, -2 in metadata
    assert bad_verdict["results"] == [False]
    assert bad_verdict["metadata"]["error_code"] == -2


def test_worker_holds_the_stdin_semantics_of_multi_line_input():
    io = {"inputs": ["2\n3 4\n5 6\n"], "outputs": ["7\n11\n"], "fn_name": None}
    code = ("n = int(input())\nfor _ in range(n):\n    a, b = map(int, input().split())\n"
            "    print(a + b)\n")
    assert _score(io, code)["results"] == [True]


def test_worker_kills_a_hanging_program_at_the_global_timeout():
    io = {"inputs": ["1\n"], "outputs": ["1\n"], "fn_name": None}
    verdict = _score(io, "import time\ntime.sleep(60)\n", timeout=2)
    assert verdict["results"] == [-3]  # the official Time Limit Exceeded from the per-test alarm


def test_worker_reports_a_runtime_error():
    io = {"inputs": ["1\n"], "outputs": ["1\n"], "fn_name": None}
    verdict = _score(io, "1 / 0\n")
    assert verdict["results"] == [-4]


# --------------------------------------------------------------------------- the interval

def test_bootstrap_interval_brackets_the_observed_rate():
    passed = [True] * 70 + [False] * 30
    lo, hi = lcb.bootstrap_interval(passed, n_boot=2000, seed=0)
    assert lo <= 70.0 <= hi and (lo, hi) != (70.0, 70.0)
    assert lcb.bootstrap_interval([], seed=0) == [0.0, 0.0]


# --------------------------------------------------------------------------- the smoke's content

def test_the_smokes_read_refuses_when_no_smoke_row_holds_finished_code():
    """The cold read's condition 5: before this, any two scored replies let the job go on to its full run."""
    cut = [{"question_id": "a", "mode": "no-think", "smoke": True, "finish": "length", "extracted": "def f(:\n"},
           {"question_id": "a", "mode": "think", "smoke": True, "finish": "stop", "extracted": ""}]
    refusal = lcb.smoke_content_refusal(cut)
    assert refusal and "no evidence" in refusal
    whole = [{"question_id": "a", "mode": "no-think", "smoke": True, "finish": "stop", "extracted": "print(1)\n"}]
    assert lcb.smoke_content_refusal(whole) is None            # one smoke row with finished code is evidence
    mixed = cut + whole
    assert lcb.smoke_content_refusal(mixed) is None
    # a file with no smoke row (a full run's) takes no check, whatever its rows hold
    assert lcb.smoke_content_refusal([{"question_id": "a", "finish": "length", "extracted": ""}]) is None


# --------------------------------------------------------------------------- the error codes

def test_every_code_a_verdict_can_carry_is_named_in_the_legend():
    """The final LCB read's legend came out empty (a healthy read holds no failing sample to word its codes by),
    so the counts under `errors` named nothing. The harness names them itself."""
    assert set(lcb.ERROR_CODES) == {"-1", "-2", "-3", "-4", "-5"}
    assert all(isinstance(word, str) and word for word in lcb.ERROR_CODES.values())
    assert "fault" in lcb.ERROR_CODES["-1"] and "fault" in lcb.ERROR_CODES["-5"]   # the scoring path's own
    assert "wrong answer" in lcb.ERROR_CODES["-2"] and "time limit" in lcb.ERROR_CODES["-3"]


def test_only_the_path_s_own_codes_are_scoring_faults():
    """The two-slot reading's first account called 25 and 30 of its 40 verdicts scoring errors: a wrong answer
    and a time-out were counted as faults. They are the reply's results; the path's own failures are -1 and -5."""
    fault = lcb.is_scoring_fault
    assert fault([-5], {"error_code": -5, "error_message": "TestRunnerError: x"})
    assert fault([-1], {"error_code": -1, "error_message": "no verdict (worker died)"})
    assert not fault([-2], {"error_code": -2, "error_message": "Wrong answer"})
    assert not fault([-3], {"error_code": -3, "error_message": "Time Limit Exceeded"})
    assert not fault([-4], {"error_code": -4, "error_message": "Runtime Error"})
    assert not fault([True], {}) and not fault([-4], {"error_code": None})
