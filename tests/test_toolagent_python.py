"""The agent's commands run in a given interpreter's venv, first on PATH and bound into the box, so a library set's own
packages are the agent's (the post tier's box, `codemem_box`); with none given, this process's, as before. Shown both
ways with a marker module only the given venv holds. The venv lives under runs/, where the boxes do: the box mounts its
own /tmp, which would hide one there, and such an interpreter is refused."""
from __future__ import annotations

import shutil
import sys
import tempfile
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import toolagent as T  # noqa: E402
from test_bwrap_box import needs_box  # noqa: E402

REPLY = "THOUGHT: check the library.\n\n```bash\npython -c 'import marker_pkg; print(marker_pkg.X)'\n```"


@pytest.fixture
def marked_venv():
    (ROOT / "runs").mkdir(exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="test-box-venv-", dir=ROOT / "runs"))
    try:
        venv.EnvBuilder(with_pip=False).create(home / "venv")
        site = next((home / "venv" / "lib").glob("python3*/site-packages"))
        (site / "marker_pkg.py").write_text("X = 42\n")
        (home / "ws").mkdir()
        yield home / "venv" / "bin" / "python", home / "ws"
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_the_box_path_puts_the_given_interpreters_bin_first_and_this_ones_by_default():
    assert T.box_env(None, "/opt/box/new/bin/python")["PATH"].startswith("/opt/box/new/bin:")
    assert T.box_env()["PATH"].startswith(f"{Path(sys.executable).parent}:")


def test_an_interpreter_under_tmp_is_refused(tmp_path):
    with pytest.raises(ValueError, match="/tmp"):
        T.Episode("t", tmp_path, python="/tmp/somewhere/venv/bin/python")


@needs_box
def test_the_agents_commands_import_from_the_given_venv_and_not_without_it(marked_venv):
    python, ws = marked_venv
    given = T.Episode("Check the library.", ws, python=str(python))
    given.take(REPLY, False)
    plain = T.Episode("Check the library.", ws)
    plain.take(REPLY, False)
    assert given.record["steps"][-1]["returncode"] == 0 and "42" in given.messages[-1]["content"]
    assert plain.record["steps"][-1]["returncode"] != 0
