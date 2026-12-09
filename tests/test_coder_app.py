"""coder_app: the page drives the agent over its HTTP API. A run works on a copy, so the real folder is unchanged until
Apply writes the submitted patch to it; a second run while one is going, an empty task and a missing folder are
refused; Stop ends a run that would go on; a run whose next request would outgrow the context bound ends as
context_limit, and does not under a bound it fits. Every reply carries its seconds and tokens (the server's own
count when the agent has one), the last one included when the run ends; a new run clears the last one's copy; a GGUF
spec is served on the server's port, not the page's; and the relay's smoke passes a fixing agent and fails one that
never submits, or one with no drafter when a drafter is expected. Skipped where bwrap cannot run."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import coder_app as C  # noqa: E402
from test_bwrap_box import needs_box  # noqa: E402

BAD, GOOD = "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n"


class Fixer:
    """Fixes calc.py and submits; with ``forever``, lists the folder until stopped."""

    def __init__(self, forever: bool = False) -> None:
        self.forever, self.n = forever, 0

    def reply(self, items, *, seed):
        self.n += 1
        if self.forever:
            time.sleep(0.05)
            return ["THOUGHT: look.\n\n```bash\nls\n```"]
        return ["THOUGHT: fix it.\n\n```bash\nsed -i 's/a - b/a + b/' calc.py\n```" if self.n == 1 else
                "THOUGHT: done.\n\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached\n```"]


class ServedFixer(Fixer):
    """Fixer with a server's cumulative counters, as `agent_gguf.ServedAgent` keeps them: 11 tokens, then 7."""

    def __init__(self) -> None:
        super().__init__()
        self.served = {"replies": 0, "predicted_n": 0, "predicted_ms": 0.0, "draft_n": 0, "draft_n_accepted": 0}

    def reply(self, items, *, seed):
        got = super().reply(items, seed=seed)
        self.served["replies"] += 1
        self.served["predicted_n"] += (11, 7)[self.n - 1]
        self.served["predicted_ms"] += 100.0
        self.served["draft_n"] += 6
        self.served["draft_n_accepted"] += 3
        return got


def _call(port: int, path: str, body: dict | None = None) -> tuple[int, dict | str]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
            return r.status, json.loads(raw) if r.headers.get("Content-Type", "").startswith("application/json") else raw
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def _serve(agent, **kw):
    server = C.serve(C.App(agent, "scripted", **kw), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def _wait(port: int, done) -> dict:
    for _ in range(300):
        _, state = _call(port, "/api/state")
        if done(state):
            return state
        time.sleep(0.1)
    raise AssertionError(f"never finished: {state}")


@needs_box
def test_a_run_works_on_a_copy_and_apply_writes_its_patch_to_the_folder(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "calc.py").write_text(BAD)
    server, port = _serve(Fixer())
    try:
        code, page = _call(port, "/")
        assert code == 200 and "<title>Coder</title>" in page
        assert _call(port, "/api/start", {"task": "add() subtracts.", "workspace": str(folder)})[0] == 200
        state = _wait(port, lambda s: s["status"] != "running")
        assert state["status"] == "submitted" and "+    return a + b" in state["patch"]
        assert state["steps"][0]["command"].startswith("sed") and state["steps"][0]["returncode"] == 0
        assert (folder / "calc.py").read_text() == BAD                      # untouched until Apply
        assert _call(port, "/api/apply", {})[0] == 200 and (folder / "calc.py").read_text() == GOOD
    finally:
        server.shutdown()


@needs_box
def test_refusals_and_stop(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "calc.py").write_text(BAD)
    server, port = _serve(Fixer(forever=True), steps=1000)
    try:
        assert _call(port, "/api/start", {"task": " ", "workspace": str(folder)})[0] == 400
        code, err = _call(port, "/api/start", {"task": "x", "workspace": str(tmp_path / "nowhere")})
        assert code == 400 and "not a folder" in err["error"]
        assert _call(port, "/api/start", {"task": "look around", "workspace": str(folder)})[0] == 200
        code, err = _call(port, "/api/start", {"task": "again", "workspace": str(folder)})
        assert code == 400 and "stop it first" in err["error"]
        assert _call(port, "/api/stop", {})[0] == 200
        assert _wait(port, lambda s: s["status"] != "running")["status"] == "stopped"
        code, err = _call(port, "/api/apply", {})
        assert code == 400 and "not submitted" in err["error"]
    finally:
        server.shutdown()


@needs_box
def test_a_run_that_would_outgrow_the_context_ends_as_context_limit(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "calc.py").write_text(BAD)
    first = C.T.Episode(C.D.message("look around", []), folder, steps=1).view()
    start = C.T.prompt_tokens(Fixer())(first)                       # the scripted agent counts words
    for bound, ends in ((start + 120, "context_limit"), (10 ** 6, "stopped")):
        agent = Fixer(forever=True)
        server, port = _serve(agent, steps=1000, context=bound)
        try:
            assert _call(port, "/api/start", {"task": "look around", "workspace": str(folder)})[0] == 200
            if ends == "stopped":
                _wait(port, lambda s: len(s["steps"]) >= 3)
                assert _call(port, "/api/stop", {})[0] == 200
            state = _wait(port, lambda s: s["status"] != "running")
            assert state["status"] == ends and agent.n >= 1
        finally:
            server.shutdown()


def _fixed_run(tmp_path, agent) -> dict:
    folder = tmp_path / "project"
    folder.mkdir(parents=True)
    (folder / "calc.py").write_text(BAD)
    server, port = _serve(agent)
    try:
        assert _call(port, "/api/start", {"task": "add() subtracts.", "workspace": str(folder)})[0] == 200
        return _wait(port, lambda s: s["status"] != "running")
    finally:
        server.shutdown()


@needs_box
def test_every_reply_carries_its_seconds_and_tokens_the_servers_count_when_there_is_one(tmp_path):
    served = _fixed_run(tmp_path / "a", ServedFixer())
    assert served["status"] == "submitted" and [s["tokens"] for s in served["steps"]] == [11, 7]   # deltas, not totals
    assert all(isinstance(s["seconds"], float) and s["seconds"] >= 0 for s in served["steps"])
    assert served["totals"]["calls"] == 2 and served["totals"]["tokens"] == 18
    plain = _fixed_run(tmp_path / "b", Fixer())                       # no counters: the reply's own words
    words = [len(r.split()) for r in ("THOUGHT: fix it.\n\n```bash\nsed -i 's/a - b/a + b/' calc.py\n```",
                                      "THOUGHT: done.\n\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && "
                                      "git add -A && git diff --cached\n```")]
    assert [s["tokens"] for s in plain["steps"]] == words and plain["totals"]["tokens"] == sum(words)


@needs_box
def test_the_last_reply_is_timed_when_the_run_reads_ended(tmp_path, monkeypatch):
    """The episode ends inside its last ``take``, before the app keeps that reply's time; a pause there must not let a
    poll read the run as ended with that reply untimed (the page stops polling at the end)."""
    take = C.T.Episode.take

    def slow(self, *args, **kw):
        take(self, *args, **kw)
        if self.finished:
            time.sleep(0.5)
    monkeypatch.setattr(C.T.Episode, "take", slow)
    state = _fixed_run(tmp_path, ServedFixer())
    assert state["status"] == "submitted" and all(s["seconds"] is not None for s in state["steps"])


@needs_box
def test_a_new_run_clears_the_last_runs_copy_but_a_refused_one_does_not(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "calc.py").write_text(BAD)
    app = C.App(Fixer(), "scripted")
    server = C.serve(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _call(port, "/api/start", {"task": "add() subtracts.", "workspace": str(folder)})[0] == 200
        _wait(port, lambda s: s["status"] != "running")
        first = app.session.tmp
        assert _call(port, "/api/start", {"task": "x", "workspace": str(tmp_path / "nowhere")})[0] == 400
        assert first.is_dir() and _call(port, "/api/apply", {})[0] == 200        # the refused start kept it
        app.agent.n = 0
        assert _call(port, "/api/start", {"task": "again", "workspace": str(folder)})[0] == 200
        _wait(port, lambda s: s["status"] != "running")
        assert not first.exists() and app.session.tmp.is_dir()
    finally:
        server.shutdown()


@needs_box
def test_the_persons_own_limits_stop_a_run_and_none_is_set_by_default(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "calc.py").write_text(BAD)
    server, port = _serve(Fixer(forever=True), steps=1000)           # each reply is 5 words, so 5 tokens here
    try:
        for limits, status in (({"max_replies": "3"}, "reply_limit"), ({"max_tokens": 12}, "token_limit")):
            assert _call(port, "/api/start", {"task": "look", "workspace": str(folder), **limits})[0] == 200
            state = _wait(port, lambda s: s["status"] != "running")
            assert state["status"] == status and len(state["steps"]) == 3
        for bad in ("0", "x", -2):
            code, err = _call(port, "/api/start", {"task": "look", "workspace": str(folder), "max_replies": bad})
            assert code == 400 and "whole number" in err["error"]
        assert _call(port, "/api/start", {"task": "look", "workspace": str(folder), "max_replies": ""})[0] == 200
        _wait(port, lambda s: len(s["steps"]) >= 5)                   # blank: no limit of the person's
        assert _call(port, "/api/stop", {})[0] == 200
        assert _wait(port, lambda s: s["status"] != "running")["status"] == "stopped"
    finally:
        server.shutdown()


@needs_box
def test_the_reaper_stops_an_idle_app_and_never_during_a_run(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "calc.py").write_text(BAD)
    app = C.App(Fixer(forever=True), "scripted", steps=1000)
    server = C.serve(app, 0)
    done = threading.Event()
    threading.Thread(target=lambda: (server.serve_forever(), done.set()), daemon=True).start()
    port = server.server_address[1]
    try:
        assert _call(port, "/api/start", {"task": "look", "workspace": str(folder)})[0] == 200
        threading.Thread(target=C.reaper, args=(server, app, 0.3, 0.05), daemon=True).start()
        assert not done.wait(1.0)                    # no request for 1 s, but a run is going: the app stays
        assert _call(port, "/api/stop", {})[0] == 200
        assert done.wait(5)                          # the run ended, then 0.3 s of nothing: the app ends
    finally:
        server.shutdown()
        server.server_close()


def _stand_in_agent(state: Path, answer: dict, stop: threading.Event) -> threading.Thread:
    """The relay agent's half of a claim, as far as the app sees it: read claim.json, write claim-ack.json."""
    def run():
        while not stop.is_set():
            try:
                pid = json.loads((state / "claim.json").read_text())["pid"]
                (state / "claim-ack.json").write_text(json.dumps({"pid": pid, **answer}))
                return
            except (OSError, ValueError, KeyError):
                time.sleep(0.02)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_a_claim_is_answered_refused_or_unanswered_and_lets_go_of_only_its_own(tmp_path):
    import subprocess

    cut = {"id": "j1", "verb": "job", "args": ["configs/x.json"], "step": "step 7/24 start: x", "requeued": "j2"}
    stop = threading.Event()
    _stand_in_agent(tmp_path, {"granted": True, "cut": cut}, stop)
    claim = C.Claim(tmp_path)
    got = claim.take(wait_s=5, poll_s=0.02)
    assert got["granted"] is True and got["cut"] == cut and (tmp_path / "claim.json").exists()
    assert "Research is paused" in claim.banner() and "j1" in claim.banner() and "goes first" in claim.banner()
    claim.release()
    assert not (tmp_path / "claim.json").exists()
    assert C.Claim(tmp_path).take(wait_s=0.2, poll_s=0.05)["granted"] is None      # no agent answered
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "coder_app"])
    try:
        (tmp_path / "claim.json").write_text(json.dumps({"pid": other.pid}))
        refused = C.Claim(tmp_path).take(wait_s=0.2)
        assert refused["granted"] is False and str(other.pid) in refused["reason"]
        C.Claim(tmp_path).release()
        assert json.loads((tmp_path / "claim.json").read_text())["pid"] == other.pid, "only its own claim goes"
    finally:
        other.kill()
        stop.set()
    state = tmp_path / "agent-state"
    state.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"state_dir": str(state)}))
    assert C.agent_state(str(config)) is None                          # no audit log: not an agent's directory
    (state / "audit.log").write_text("")
    assert C.agent_state(str(config)) == state


def _app_main(tmp_path, nohup: bool = False):
    """coder_app.main() as the person runs it, in its own process, with a stand-in model whose cleanup takes 1.5 s
    and records whether the claim still stood when the model closed, and a stand-in relay agent. ``nohup``: SIGHUP
    is ignored on entry, as `nohup` leaves it. Returns (process, state dir, started marker, closed marker)."""
    import subprocess

    state = tmp_path / "agent"
    state.mkdir()
    (state / "audit.log").write_text("")
    started, closed = tmp_path / "started", tmp_path / "closed"
    code = f"""
import contextlib, signal, sys, time
from pathlib import Path
sys.path[:0] = [{str(ROOT / "scripts")!r}]
import coder_app as C
if {nohup!r}:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

@contextlib.contextmanager
def loaded(args):
    try:
        yield object(), None
    finally:
        Path({str(started)!r}).write_text("")
        time.sleep(1.5)                                   # signals sent now must not cut the cleanup short
        Path({str(closed)!r}).write_text(str(Path({str(state / "claim.json")!r}).exists()))

C.loaded, C.box_works = loaded, lambda: True
C.agent_state = lambda config=C.AGENT_CONFIG: Path({str(state)!r})
sys.exit(C.main(["--model", "scripted", "--port", "0", "--claim", "--idle-minutes", "0"]))
"""
    stop = threading.Event()
    _stand_in_agent(state, {"granted": True, "cut": None}, stop)
    app = subprocess.Popen([sys.executable, "-c", code, "coder_app"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
    lines = []
    for line in app.stdout:
        lines.append(line)
        if "at http://127.0.0.1" in line:
            break
    stop.set()
    assert any("Research is paused" in ln for ln in lines), lines
    assert json.loads((state / "claim.json").read_text())["pid"] == app.pid
    return app, state, started, closed


def test_main_closed_by_its_terminal_ends_its_model_first_then_lets_the_claim_go(tmp_path):
    """The cold read's MUST 1 and the re-check's SHOULD 4: closing the app's terminal (SIGHUP, which Python leaves
    fatal) goes out through the cleanup, the model (its server) closed while the claim still stood and the claim let
    go after, and a second HUP and a TERM during the cleanup do not cut it short."""
    import signal

    app, state, started, closed = _app_main(tmp_path)
    try:
        app.send_signal(signal.SIGHUP)
        for _ in range(200):
            if started.exists():
                break
            time.sleep(0.02)
        app.send_signal(signal.SIGHUP)
        app.send_signal(signal.SIGTERM)
        assert app.wait(timeout=20) == 0
        assert closed.read_text() == "True", "the model closed before the claim went"
        assert not (state / "claim.json").exists()
    finally:
        app.kill()


def test_a_nohupd_app_outlives_its_terminal_and_a_term_still_ends_it_cleanly(tmp_path):
    """The re-check's SHOULD 6: an app started under nohup keeps SIGHUP ignored."""
    import signal

    app, state, started, closed = _app_main(tmp_path, nohup=True)
    try:
        app.send_signal(signal.SIGHUP)
        time.sleep(1.0)
        # its cleanup never began (alive alone would not show it: the stand-in's cleanup takes 1.5 s)
        assert app.poll() is None and not started.exists(), "a nohup'd app outlives its terminal"
        app.send_signal(signal.SIGTERM)
        assert app.wait(timeout=20) == 0 and closed.read_text() == "True"
        assert not (state / "claim.json").exists()
    finally:
        app.kill()


def test_the_cut_smokes_launcher_starts_the_app_once_in_a_session_of_its_own(tmp_path, capsys):
    """The cold read's SHOULD 9: the cut smoke's first step starts the app apart from the job (its claim must not
    read as from inside the job), and the job's copy, queued again by the cut, must not start a second."""
    assert C.without(["--detach", "m", "--claim", "--detach-log=x", "--smoke", "s"], "--detach", "--detach-log") == \
        ["--claim", "--smoke", "s"]
    marker, log = tmp_path / "launched", tmp_path / "detached.log"
    # a model that cannot load: the started app runs main() and ends at once, whatever this machine has
    argv = ["--detach", str(marker), "--detach-log", str(log), "--no-claim", "--model", "gguf:runs/nowhere.gguf",
            "--smoke", str(tmp_path / "x.json")]
    assert C.main(argv) == 0 and marker.exists()
    pid = int(capsys.readouterr().out.split("as pid ")[1].split()[0])
    session = os.getsid(pid)
    assert session != os.getsid(0) and session == pid, "a session of its own"
    for _ in range(1200):                         # up to 60 s: on a loaded machine its imports alone can take a while
        if not C.running(pid) and log.read_text():
            break
        time.sleep(0.05)
    out = log.read_text()
    assert out and "launched once already" not in out, "the app ran, without the launcher's flags: " + out[-300:]
    assert C.main(argv) == 0 and "launched once already" in capsys.readouterr().out


def test_a_claim_an_older_agent_drops_ends_the_wait_at_once(tmp_path):
    """Until update-agent, the agent does not know coder_server and removes its claim as not an app's: the wait must
    not run its 180 s for an answer that cannot come."""
    def old_agent():
        for _ in range(500):
            if (tmp_path / "claim.json").exists():
                (tmp_path / "claim.json").unlink()
                return
            time.sleep(0.01)
    threading.Thread(target=old_agent, daemon=True).start()
    t0 = time.monotonic()
    got = C.Claim(tmp_path, who="coder-server").take(wait_s=30, poll_s=0.05)
    assert got["granted"] is None and "dropped" in got["reason"] and time.monotonic() - t0 < 5


def test_after_the_card_has_room_the_app_waits_for_the_cut_servers_port_too():
    """The cut smoke of 11-17: the claim cut a server still loading, so the card had room at once and the port was
    the only sign it had not yet gone."""
    import socket

    # backlogs large enough for every probe: the check connects and this stand-in never accepts (a full backlog
    # would time the probe out and read as free, where a real server accepts)
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    held.listen(64)
    port = held.getsockname()[1]
    threading.Timer(0.4, held.close).start()                        # the cut server ends a moment later
    t0 = time.monotonic()
    assert C.wait_port_free(port, wait_s=5) is True and 0.3 < time.monotonic() - t0 < 4
    with socket.socket() as stays:
        stays.bind(("127.0.0.1", 0))
        stays.listen(64)
        assert C.wait_port_free(stays.getsockname()[1], wait_s=0.3) is False


def test_after_a_cut_the_app_waits_for_room_and_ends_only_an_orphaned_server_of_its_own():
    import subprocess

    assert C.wait_for_gpu("runs/dory", free=lambda: 6000) is None
    full = C.wait_for_gpu("runs/dory", free=lambda: 1000, orphans=lambda tools: [], wait_s=0.1, poll_s=0.02)
    assert "1000 MiB free" in full
    orphan = subprocess.Popen(["sleep", "60"])
    room = lambda: 6000 if orphan.poll() is not None else 1000           # its memory frees when it ends
    try:
        assert C.wait_for_gpu("runs/dory", free=room, orphans=lambda tools: [orphan.pid], wait_s=0.1,
                              poll_s=0.02) is None
        assert orphan.wait(timeout=5) == -15                               # SIGTERM, a clean stop
    finally:
        orphan.kill()


def test_only_an_orphaned_server_of_our_own_fork_is_counted(tmp_path):
    """The cold read's SHOULD 4: a server whose job still runs (its parent alive) is never ended, and a binary in a
    directory that merely starts with the fork's path is not the fork's."""
    import shutil
    import subprocess

    fork = tmp_path / "fork"
    fork.mkdir()
    server = fork / "llama-server"
    shutil.copy(shutil.which("sleep"), server)
    near = tmp_path / "fork-other"
    near.mkdir()
    shutil.copy(shutil.which("sleep"), near / "llama-server")
    held = subprocess.Popen([str(server), "60"])                       # its job (this test) still runs
    beside = subprocess.Popen(["sh", "-c", f"{near / 'llama-server'} 60 & echo $!"], stdout=subprocess.PIPE, text=True)
    orphan = subprocess.Popen(["sh", "-c", f"{server} 60 & echo $!"], stdout=subprocess.PIPE, text=True)
    pids = [int(beside.stdout.readline()), int(orphan.stdout.readline())]
    beside.wait()
    orphan.wait()                                                      # the shells exit: their servers are orphans
    try:
        for _ in range(50):
            got = C.orphaned_servers(str(fork))
            if got:
                break
            time.sleep(0.05)
        assert got == [pids[1]], (got, held.pid, pids)
        C.end_servers(got, grace_s=5)
        assert not C.running(pids[1]) and held.poll() is None
    finally:
        held.kill()
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, 9)


STUB = """const els = {};
const el = (id) => els[id] || (els[id] = {textContent: "", innerHTML: "", value: "", disabled: false, onclick: null});
globalThis.document = {getElementById: el};
globalThis.fetch = async () => ({ok: true, json: async () => ({model: "m", docs: "", running: false})});
"""


def test_the_pages_script_shows_each_replys_seconds_and_tokens_and_the_runs_totals():
    """The page's script, run under node with a stand-in DOM: the one part of the app no smoke executes."""
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("no node here")
    script = C.PAGE.split("<script>")[1].split("</script>")[0]
    state = {"status": "submitted", "error": None, "docs": [], "patch": "+a\n-b",
             "steps": [{"thought": "look", "command": "ls", "returncode": 0, "output": "calc.py", "seconds": 1.234,
                        "tokens": 45},
                       {"thought": "done", "command": "echo x", "returncode": 0, "output": "(submitted)", "seconds": 0.5,
                        "tokens": 7}],
             "totals": {"calls": 2, "seconds": 1.7, "tokens": 52}}
    show = ("console.log(JSON.stringify({status: el('status').textContent, steps: el('steps').innerHTML, "
            "apply: el('apply').disabled}));")

    def render(given: dict) -> dict:
        got = subprocess.run([node, "-e", STUB + script + f"\nrender({json.dumps(given)});\n" + show],
                             capture_output=True, text=True, timeout=30)
        assert got.returncode == 0, got.stderr
        return json.loads(got.stdout.strip().splitlines()[-1])

    shown = render(state)
    assert shown["status"] == "submitted · 2 replies · 1.7 s · 52 tokens" and shown["apply"] is False
    assert "reply 1 · 1.2 s · 45 tokens" in shown["steps"] and "reply 2 · 0.5 s · 7 tokens" in shown["steps"]
    idle = render(C.IDLE)
    assert idle["status"] == "idle" and idle["steps"] == "" and idle["apply"] is True       # nothing to apply


def test_a_gguf_spec_is_served_on_the_servers_port_not_the_pages(monkeypatch):
    seen = {}

    @contextlib.contextmanager
    def fake(args, max_new_tokens):
        seen.update(port=args.port, n=max_new_tokens, model=args.model)
        yield "agent", "guard"
    monkeypatch.setattr(C.AG, "serving", fake)
    with C.loaded(SimpleNamespace(model="gguf:runs/x.gguf", port=8765, server_port=8094)) as got:
        assert got == ("agent", "guard")
    assert seen == {"port": 8094, "n": C.MAX_NEW_TOKENS, "model": "gguf:runs/x.gguf"}


@needs_box
def test_the_smokes_check_is_shown_both_ways_and_one_that_cannot_pass_fails_it(monkeypatch):
    assert C.checks_both_ways() == (True, True)
    monkeypatch.setattr(C, "tests_pass", lambda folder: False)        # 11-15: no pytest in the laptop's venv
    rec = C.smoke(C.App(ServedFixer(), "scripted"), wait=30, drafter=True)
    assert rec["applied"] and not rec["control_tests_pass_with_the_fix"] and not rec["ok"]
    assert "control_tests_pass_with_the_fix" in rec["cracks"][0]["probe"]


@needs_box
def test_the_smoke_passes_a_fixing_agent_and_fails_one_that_never_submits():
    rec = C.smoke(C.App(ServedFixer(), "scripted"), wait=30, drafter=True)
    assert rec["ok"] and rec["control_tests_fail_as_given"] and rec["control_tests_pass_with_the_fix"]
    assert rec["tests_pass_after"] and rec["applied"] and rec["steps"][0]["output"].startswith("<returncode>0")
    assert rec["every_reply_timed"] and rec["totals"]["tokens"] == 18 and rec["draft_accepted"] == 0.5
    assert rec["decode_tok_s"] == 90.0 and rec["cracks"] == []                     # 18 tokens in 200 ms
    assert not C.smoke(C.App(Fixer(), "scripted"), wait=30, drafter=True)["ok"]     # no drafter counters
    stuck = C.smoke(C.App(Fixer(forever=True), "scripted", steps=1000), wait=1)
    assert stuck["stopped_at_wait"] and stuck["status"] == "stopped" and not stuck["ok"]
