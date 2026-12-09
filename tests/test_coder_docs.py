"""coder_docs and the coder app's docs memory. A folder's notes become paragraphs, a long one cut, the code and the
.git kept out, and an empty folder refused. R3's search ranks first the doc a task needs, and the task's message
carries each pick under its source. A session with docs tells the agent and lists the picks with their scores for the
page; the app indexes a folder once and again when a file changes. All on the CPU, with a bag-of-words key."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import coder_app as C  # noqa: E402
import coder_docs as D  # noqa: E402
from test_codemem_gen import bow_keys  # noqa: E402

UUID = "Python 3.14 added uuid.uuid7(), which returns a time-ordered UUID of version 7."
TAR = "Python 3.14 changed tarfile's default extraction filter to 'data'; pass filter='fully_trusted' for trusted files."
ZSTD = "Python 3.14 added the compression.zstd module for Zstandard compression."


def notes(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    (folder / "sub").mkdir(parents=True)
    (folder / ".git").mkdir()
    (folder / "py314.md").write_text(f"# What's new\n\n{UUID}\n\n{TAR}\n")
    (folder / "sub" / "compression.txt").write_text(ZSTD + "\n")
    (folder / "helper.py").write_text("print('not a note')\n")
    (folder / ".git" / "HEAD.md").write_text("not a note either\n")
    return folder


def test_paragraphs_split_at_blank_lines_and_a_long_one_is_cut():
    assert D.paragraphs("a\nb\n\n  \nc\n") == ["a\nb", "c"]
    long = "\n".join("x" * 50 for _ in range(100))                       # 5,099 characters
    parts = D.paragraphs(long)
    assert len(parts) == 3 and all(len(p) <= D.PIECE for p in parts) and "\n".join(parts) == long  # cut at line ends


def test_a_docs_folder_reads_its_notes_and_keeps_the_rest_out(tmp_path):
    docs = D.Docs(notes(tmp_path), bow_keys())
    assert [u["address"] for u in docs.units] == ["py314.md#1", "py314.md#2", "py314.md#3", "sub/compression.txt#1"]
    code = tmp_path / "code"
    code.mkdir()
    (code / "main.py").write_text("print('hi')\n")
    with pytest.raises(ValueError, match="no .md"):
        D.Docs(code, bow_keys())                                          # a folder of code holds no notes
    with pytest.raises(ValueError, match="not a folder"):
        D.Docs(tmp_path / "absent", bow_keys())


def test_picks_rank_the_doc_the_task_needs_first_and_the_message_names_each(tmp_path):
    docs = D.Docs(notes(tmp_path), bow_keys())
    picks = docs.picks("Write new_id() that returns a time-ordered UUID, version 7, with the uuid module.")
    assert picks[0]["source"] == "py314.md#2" and picks[0]["text"] == UUID
    assert [p["score"] for p in picks] == sorted((p["score"] for p in picks), reverse=True)
    msg = D.message("Write new_id().", picks)
    assert msg.startswith("Write new_id().") and f"[py314.md#2]\n{UUID}" in msg
    assert D.message("Write new_id().", []) == "Write new_id()."             # no docs: the task alone


def test_a_dated_message_names_each_docs_day_and_the_apps_default_does_not(tmp_path):
    folder = notes(tmp_path)
    os.utime(folder / "py314.md", (1759831200, 1759831200))               # 2025-10-07 10:00 UTC
    picks = D.Docs(folder, bow_keys()).picks("Write new_id() that returns a time-ordered UUID, version 7, with the "
                                             "uuid module.")
    assert picks[0]["at"] == "2025-10-07"
    assert f"[py314.md#2, 2025-10-07]\n{UUID}" in D.message("Write new_id().", picks, dated=True)
    assert "2025-10-07" not in D.message("Write new_id().", picks)        # the app's default shows no dates


def test_a_session_with_docs_tells_the_agent_and_lists_the_picks_for_the_page(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "ids.py").write_text("def new_id():\n    pass\n")
    docs = D.Docs(notes(tmp_path), bow_keys())
    session = C.Session("Make new_id() return a time-ordered UUID, version 7.", ws, agent=None, docs=docs)
    assert any(UUID in m["content"] for m in session.episode.messages if m["role"] == "user")
    shown = session.state()["docs"]
    assert shown[0]["source"] == "py314.md#2" and set(shown[0]) == {"source", "score"}
    plain = C.Session("Make new_id() return a UUID.", ws, agent=None)
    assert plain.state()["docs"] == [] and not any(UUID in m["content"] for m in plain.episode.messages)


def test_the_app_indexes_a_folder_once_and_again_when_a_file_changes(tmp_path):
    folder = notes(tmp_path)
    app = C.App(agent=None, model="test", keys=bow_keys())
    first = app.docs_for(str(folder))
    assert app.docs_for(str(folder)) is first                              # unchanged: the same index
    path = folder / "py314.md"
    path.write_text(path.read_text() + "\nPython 3.14 added annotationlib.\n")
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
    again = app.docs_for(str(folder))
    assert again is not first and any("annotationlib" in u["user"] for u in again.units)
