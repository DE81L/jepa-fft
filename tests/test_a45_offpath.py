"""Row A45: every switch off, the code does byte for byte what it did before the row.

`tests/a45_offpath_scenarios.py` prints, as JSON, what the A17 toolbox, the call parser, the bridge's chat route
without a toolbox (thinking on and off, streamed and buffered, the plain prompt, room to talk, the refusal
filter), its ask and phrasing routes, its A17 tool loop (a call, the budget, a malformed call) and
`Mind.turn_detail` on the shipped line's switches (with no tools, and with A17's tools) do. This test runs it on
the source of 930185f -- the commit that froze A45's sets, before any A45 code -- exported by ``git archive``,
and on this checkout's source, and the two outputs must be the same bytes.

What it would catch: a schema, a result or a record of the A17 box that moved; a prompt or a message the
bridge builds without a toolbox that moved; the A17 loop running through row A45's loop; ``answer_tells`` or
the A17 box's chat turns doing anything new. Its mutant (shown when it was written): a ``repaired`` call
parsed with the repair off fails the scenario's own assertion, and an A17 box sent down row A45's loop shows
in the ``a17-loop`` records.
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
BEFORE = "930185f"


def scenarios(src: Path) -> str:
    got = subprocess.run([sys.executable, str(ROOT / "tests" / "a45_offpath_scenarios.py"), "--src", str(src)],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert got.returncode == 0, got.stderr[-2000:]
    return got.stdout


def test_every_switch_off_is_the_code_before_row_a45(tmp_path):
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
