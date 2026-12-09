"""dory_llamacpp: the heat guard stops and continues a process and everything under it at the guard's lines (ninja's
jobs sit in process groups of their own) and ends them on sustained or extreme heat, a download is refused off its
sha256, a failing command is reported with its log, and the build and the server are launched as the model card says.
Pure Python: nothing is built or served here."""
from __future__ import annotations

import hashlib
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import dory_llamacpp as D  # noqa: E402


def _watch(temps, *, polls=None, gone=False, **kw):
    """The guard over a root (4242) with two children in groups of their own; the order of the signals sent, each of
    which must have reached all three."""
    reads, sent = iter(temps), []
    left = [polls if polls is not None else len(temps)]

    def alive():
        left[0] -= 1
        return left[0] >= 0

    def kill(pid, sig):
        if gone:
            raise ProcessLookupError
        sent.append((pid, sig))

    seen = D.watch(4242, alive, read=lambda: next(reads, 60.0), kill=kill, tree=lambda root: [root, 11, 12],
                   sleep=lambda s: None, tell=lambda m: None, **kw)
    order = [s for i, (_, s) in enumerate(sent) if i == 0 or sent[i - 1][1] != s]
    assert all({p for p, s in sent if s == sig} == {4242, 11, 12} for sig in order)
    return seen, order


def test_the_tree_is_read_from_proc_whatever_the_groups(tmp_path):
    for pid, name, ppid in ((100, "bash", 1), (200, "ninja", 100), (300, "nvcc", 200), (400, "kwin", 1),
                            (500, "a (b) c", 300)):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({name}) S {ppid} {pid} {pid} 0 -1\n")
    assert D.descendants(100, proc=tmp_path) == [100, 200, 300, 500]
    child = subprocess.Popen([sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen([sys.executable, "
                              "'-c', 'import time; time.sleep(30)'], start_new_session=True); time.sleep(30)"])
    try:
        for _ in range(50):
            tree = D.descendants(child.pid)
            if len(tree) == 2:
                break
            time.sleep(0.1)
        assert len(tree) == 2 and tree[0] == child.pid          # the grandchild, in a session of its own, is found
    finally:
        for pid in D.descendants(child.pid):
            D.os.kill(pid, signal.SIGKILL)
        child.wait()


def test_heat_stops_the_group_until_it_cools_then_continues_it():
    seen, sent = _watch([80.0, 94.0, 90.0, 84.0, 70.0], polls=3)
    assert sent == [signal.SIGSTOP, signal.SIGCONT] and seen["pauses"] == 1 and seen["overheat"] is None
    assert seen["hottest"] == 94.0 and seen["paused_s"] == 6.0


def test_extreme_or_sustained_heat_ends_the_group():
    seen, sent = _watch([80.0, 99.0])
    assert sent == [signal.SIGKILL] and "99.0" in seen["overheat"]
    seen, sent = _watch([94.0, 97.5])                              # still at the stop line after a pause
    assert sent == [signal.SIGSTOP, signal.SIGKILL] and "after 3 s" in seen["overheat"]
    seen, sent = _watch([94.0] + [90.0] * 5, max_wait=9.0)         # a pause that never cools
    assert sent[-1] == signal.SIGKILL and "9 s" in seen["overheat"]


def test_a_group_that_is_gone_is_left_alone():
    seen, sent = _watch([95.0], gone=True)
    assert sent == [] and seen["overheat"] is None and seen["pauses"] == 0


def test_a_download_off_its_sha256_is_refused(tmp_path):
    src = tmp_path / "blob"
    src.write_bytes(b"micromamba")
    dest = tmp_path / "bin" / "micromamba"
    with pytest.raises(SystemExit):
        D.fetch(src.as_uri(), dest, "0" * 64)
    assert not dest.exists() and not dest.with_name("micromamba.part").exists()
    D.fetch(src.as_uri(), dest, hashlib.sha256(b"micromamba").hexdigest())
    assert dest.read_bytes() == b"micromamba" and dest.stat().st_mode & 0o100


def test_a_failing_command_is_reported_with_its_log(tmp_path):
    log = tmp_path / "build.log"
    ok = D.guarded([sys.executable, "-c", "print('compiled')"], log=log)
    assert ok["exit"] == 0 and ok["log_tail"] == ["compiled"]
    with pytest.raises(RuntimeError) as err:
        D.guarded([sys.executable, "-c", "import sys; print('nvcc fatal'); sys.exit(2)"], log=log)
    assert err.value.record["exit"] == 2 and err.value.record["log_tail"][-1] == "nvcc fatal"


def test_the_build_and_the_server_are_the_cards():
    p = D.paths(Path("/x"))
    args = D.cmake_args(p)
    assert "-DGGML_CUDA=ON" in args and "-DCMAKE_CUDA_ARCHITECTURES=86" in args
    assert f"-DCMAKE_CUDA_COMPILER={Path('/x/env/bin/nvcc')}" in args and "-DLLAMA_CURL=OFF" in args
    s = D.server_args(p["server"], "/m.gguf", 2)
    assert s[s.index("-ngl") + 1] == "999" and s[s.index("--reasoning") + 1] == "on"
    assert s[s.index("--poll") + 1] == "0" and s[s.index("--threads") + 1] == s[s.index("--threads-batch") + 1] == "2"
    assert s[-1] == "dory.num_loops=int:2,dory.recurrent_kv_cache_mode=str:per_loop" and "--jinja" in s
    assert D.MICROMAMBA.endswith("/2.8.1-1/micromamba-linux-64") and len(D.MICROMAMBA_SHA256) == 64


_SERVER = ("import http.server, sys\n"
           "class H(http.server.BaseHTTPRequestHandler):\n"
           "    def do_GET(self):\n"
           "        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
           "    def log_message(self, *a):\n"
           "        pass\n"
           "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n")


def test_the_server_is_held_for_the_block_and_goes_whatever_the_block_raised(tmp_path):
    import socket
    from types import SimpleNamespace

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = SimpleNamespace(tools=str(tmp_path), start_below=0.0, port=port, ctx=8192, cool_at=93.0, cool_to=85.0,
                           stop_at=97.0)
    stand_in = [sys.executable, "-c", _SERVER, str(port)]
    seen: dict = {}
    with D.serving(args, Path("/none"), "/m.gguf", 2, tmp_path / "s.log", seen, argv=stand_in) as proc:
        assert D.ready(port, proc, timeout=30) >= 0 and proc.poll() is None
    assert proc.poll() is not None and seen["overheat"] is None and seen["pauses"] == 0
    with pytest.raises(RuntimeError, match="a call broke"):
        with D.serving(args, Path("/none"), "/m.gguf", 2, tmp_path / "s.log", {}, argv=stand_in) as proc:
            D.ready(port, proc, timeout=30)
            raise RuntimeError("a call broke")
    assert proc.poll() is not None
    # A server that refuses its flags exits at once, and the error carries what it said.
    refusing = [sys.executable, "-c", "import sys; print('error: invalid argument: --poll'); sys.exit(1)"]
    with pytest.raises(RuntimeError, match="invalid argument: --poll"):
        with D.serving(args, Path("/none"), "/m.gguf", 2, tmp_path / "r.log", {}, argv=refusing) as proc:
            D.ready(port, proc, timeout=30, log=tmp_path / "r.log")


def test_thinking_off_and_efficient_are_the_templates_switches_sent_with_each_prompt():
    on = D.request("who is my dentist?", 2048)
    assert "chat_template_kwargs" not in on and on["temperature"] == 0 and on["max_tokens"] == 2048
    assert on["messages"] == [{"role": "user", "content": "who is my dentist?"}]
    assert D.request("q", 64, "off")["chat_template_kwargs"] == {"enable_thinking": False}
    assert D.request("q", 64, "efficient")["chat_template_kwargs"] == {"medium_effort": True}
    with pytest.raises(KeyError):
        D.request("q", 64, "low")
