"""codegen's JSONL readers split on newlines alone: a reply holding U+0085 or U+2028 raw (json.dumps with
ensure_ascii=False) must not be cut by str.splitlines(), which treats them as line ends (a reader died on one on
2026-11-03)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import codegen as G  # noqa: E402

NEL = "a\u0085b c d"


def test_done_ids_prompts_file_and_read_draw_survive_a_reply_with_unicode_line_separators(tmp_path):
    replies = tmp_path / "r.jsonl"
    rows = [{"task_id": "HumanEval/0", "set": "humanevalplus", "reply": NEL}, {"task_id": "HumanEval/1", "reply": "ok"}]
    replies.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert G.done_ids(replies) == {"HumanEval/0", "HumanEval/1"}

    prompts = tmp_path / "p.jsonl"
    prompts.write_text("".join(json.dumps({"task_id": f"t{i}", "prompt": NEL}, ensure_ascii=False) + "\n" for i in range(3)),
                       encoding="utf-8")
    got = G.prompts_file(prompts)
    assert [r["task_id"] for r in got] == ["t0", "t1", "t2"] and all(r["prompt"] == NEL for r in got)

    draw = tmp_path / "s.jsonl"
    head = {G.SAMPLES_KEY: {"model": "m", "nf4": True}}
    body = [{"task_id": "HumanEval/0", "set": "humanevalplus", "sample": k, "reply": NEL} for k in (1, 2)]
    draw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [head, *body]), encoding="utf-8")
    header, read_rows, complete = G.read_draw(draw)
    assert header == head[G.SAMPLES_KEY] and [r["sample"] for r in read_rows] == [1, 2] and complete == draw.stat().st_size
