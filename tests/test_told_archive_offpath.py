"""Decision 38: with the told archive off (the default), the code does byte for byte what it did before it.

`tests/told_archive_offpath_scenarios.py` prints, as JSON, what the memory's rules and files and `Mind.turn_detail`
do with the archive off. It covers the write rule, sleep, retirement, forgetting, pasted words, saves inline and
with sidecars, loads, and every tell unit and the shipped line's CPU-reachable switches. This test runs it on the
source of 8d92fc0, the commit before the archive existed, exported by ``git archive``, and on this checkout's
source; the two outputs must be the same bytes.

What it would catch: the archive's field, keyword or header section reaching a file, a store or a call with the
flag off; the write rule, a sleep or a load moved by the change. Its mutant (shown when it was written): the save
writing the ``told_text`` section at every save, empty, moves every file's header and fails here.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "8d92fc0"


def scenarios(src: Path) -> str:
    got = subprocess.run([sys.executable, str(ROOT / "tests" / "told_archive_offpath_scenarios.py"), "--src", str(src)],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert got.returncode == 0, got.stderr[-2000:]
    return got.stdout


def test_with_the_archive_off_the_code_is_the_code_before_it(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("no git here")
    archive = subprocess.run(["git", "archive", BEFORE, "src"], cwd=ROOT, capture_output=True, timeout=120)
    if archive.returncode != 0:
        pytest.skip(f"commit {BEFORE} is not in this repository's history")
    with tarfile.open(fileobj=BytesIO(archive.stdout)) as tar:
        tar.extractall(tmp_path, filter="data")
    before = scenarios(tmp_path / "src")
    after = scenarios(ROOT / "src")
    assert len(after) > 50_000, "the scenarios printed too little to compare"
    assert after == before
