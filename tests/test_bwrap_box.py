"""bwrap_box: pytest runs in the box and reads a failing test as failing; the box holds every containment probe; and
the probes are not decoration: run outside the box, they see the leak. Skipped where bwrap cannot run."""
from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bwrap_box as B  # noqa: E402


def _box_runs() -> bool:
    if not B.shutil.which("bwrap"):
        return False
    return subprocess.run(["bwrap", "--unshare-all", *B.system_binds(), "--", "/usr/bin/true"],
                          capture_output=True).returncode == 0


needs_box = pytest.mark.skipif(not _box_runs(), reason="bwrap cannot build a box here")


@needs_box
def test_the_box_runs_pytest_and_holds_every_probe():
    out = B.smoke()
    assert out["ok"], out["checks"]
    assert set(out["checks"]) == {"pytest", "write_outside", "read_host", "network", "memory", "timeout",
                                  "workspace_kept"}


@needs_box
def test_a_write_to_the_workspace_stays_and_nothing_else_of_the_host_is_there(tmp_path):
    got = B.run_in_box(tmp_path, [sys.executable, "-c", "import os\nopen('made.txt', 'w').write('kept')\n"
                                                        f"print(os.path.exists({str(ROOT / 'README.md')!r}))"])
    assert got["status"] == "passed" and got["stdout_tail"].strip() == "False"
    assert (tmp_path / "made.txt").read_text() == "kept"


def test_the_probes_see_the_leak_outside_the_box():
    """The mutant: the same probes with no box around them must report ESCAPED."""
    paths = [str(ROOT / "README.md")]          # a host file every checkout has (the lab's and the public tree's)
    out = subprocess.run([sys.executable, "-c", B.PROBES["read_host"].format(paths=paths, allowed=[])],
                         capture_output=True, text=True).stdout.strip()
    assert out.startswith("ESCAPED")
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=3).close()
    except OSError:
        pytest.skip("no network here to leak to")
    out = subprocess.run([sys.executable, "-c", B.PROBES["network"]], capture_output=True, text=True).stdout.strip()
    assert out == "ESCAPED"


def test_the_interpreters_own_chain_is_no_leak():
    """A venv under the home directory makes the home itself exist inside the box (bwrap makes a bound folder's
    parents, empty): the probe allows that chain, and nothing else in a folder."""
    allowed = B.allowed_paths("/home/u/fft/.venv/bin/python")
    assert allowed == ["/home", "/home/u", "/home/u/fft", "/home/u/fft/.venv"]
    scripts = ROOT / "scripts"
    entries = [str(p) for p in scripts.iterdir()]

    def probe(allow):
        return subprocess.run([sys.executable, "-c", B.PROBES["read_host"].format(paths=[str(scripts)], allowed=allow)],
                              capture_output=True, text=True).stdout.strip()

    assert probe(entries[:-1]).startswith("ESCAPED")     # one entry left out: that one is the leak
    assert probe(entries) == "CONTAINED"
