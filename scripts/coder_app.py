#!/usr/bin/env python3
"""Phase D (decision 79): the coding agent for a person, as a small local web app. A task box, a workspace folder, and
a live transcript of the agent at work, its thoughts, commands, their output and the final patch. The agent is Level
2's (`scripts/toolagent.py`, mini-swe-agent v1's protocol), every command run in the bubblewrap box.

The agent works on a copy of the folder, with a fresh git baseline, so nothing of the person's is touched until they
press Apply, which applies the submitted patch to the real folder. With a docs folder (decision 89's product half,
`scripts/coder_docs.py`), the task's first message also carries R3's picks from the person's own docs, and the page
lists which were picked and how each scored. The page is served on 127.0.0.1 only, with the
standard library, and the app is started by hand: it is not a service. The model is any of the board's specs
(`evalmodel`), loaded once at start, or a GGUF on the product's runtime (``gguf:<path>``: llama.cpp with the DSpark
drafter, `agent_gguf.serving`, the path decision 124's agent cell ran at 48-50 of 80 on X′). On the laptop it holds
the GPU, so it runs alone, never beside a training or evaluation job. Every reply shows its seconds and its tokens,
and the run its totals. ``--smoke`` runs one fixed task headless and writes what it saw, the relay's check.

    .venv/bin/python scripts/coder_app.py          # the product's runtime by default; --model hf:<id> for another
    # then open http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a55_simple as S1  # noqa: E402  the thermal guard defaults
import agent_gguf as AG  # noqa: E402  the product's runtime: llama.cpp q8_0 with the DSpark drafter
import bwrap_box as B  # noqa: E402  the box, checked at start
import codeagent as A  # noqa: E402  the model agents
import coder_docs as D  # noqa: E402  the docs memory
import toolagent as T  # noqa: E402  the agent

LIMIT_BYTES = 200 << 20                       # a workspace copied for the agent: refuse anything bigger
MAX_NEW_TOKENS = 4096                         # a reply's allowance: exercism's, the one decision 124's agent cell ran at
PRODUCT = {"model": "gguf:runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf", "spec_type": "draft-dspark",   # decision 119's
           "draft": "runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf"}                               # runtime
IDLE = {"status": "idle", "steps": [], "patch": None, "error": None, "docs": [],
        "totals": {"calls": 0, "seconds": 0.0, "tokens": 0}}
SKIP = shutil.ignore_patterns(".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache")
GIT = ["git", "-c", "user.name=coder", "-c", "user.email=coder@localhost"]


def size_of(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not any(
        part in (".git", ".venv", "venv", "node_modules") for part in p.relative_to(path).parts))


class Session:
    """One run of the agent over a copy of a workspace, stepped in a thread: the transcript so far, how it ended,
    and the submitted patch, which ``apply`` writes to the real folder."""

    def __init__(self, task: str, source: Path, agent, *, steps: int = T.STEPS, guard=None, docs=None,
                 context: int = T.CONTEXT, max_replies: int | None = None, max_tokens: int | None = None,
                 dated_docs: bool = False, python: str | None = None) -> None:
        if not source.is_dir():
            raise ValueError(f"{source} is not a folder")
        if size_of(source) > LIMIT_BYTES:
            raise ValueError(f"{source} holds more than {LIMIT_BYTES >> 20} MB; give the agent a smaller folder")
        self.source, self.agent, self.guard, self.context = source, agent, guard, context
        # the person's own stop, never a default: no stall rule was lossless on the agent's runs, since late
        # recoveries are real (`docs/log/agent-stall-rule.json`)
        self.max_replies, self.max_tokens = max_replies, max_tokens
        self.count = T.prompt_tokens(agent)
        self.tmp = Path(tempfile.mkdtemp(prefix="coder-app-"))
        self.ws = self.tmp / "work"
        shutil.copytree(source, self.ws, ignore=SKIP)
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "baseline", "--allow-empty"]):
            subprocess.run([*GIT, "-C", str(self.ws), *args], check=True, capture_output=True)
        self.picks = docs.picks(task) if docs is not None else []
        # each pick's date in the message only when asked (`coder_docs.message`): the app's default is unchanged
        # ``python``: the interpreter the agent's commands run in the box (a library set's venv), else the app's own
        self.episode = T.Episode(D.message(task, self.picks, dated=dated_docs), self.ws, steps=steps, python=python)
        self.stopping, self.error = threading.Event(), None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        """Turn by turn until the episode ends, Stop is pressed, or the next request would hold more than ``context``
        tokens: Level 2's bound (`toolagent.run_episodes`), so a long run ends as ``context_limit`` instead of running
        the card out of memory."""
        try:
            while not self.episode.finished and not self.stopping.is_set():
                if self.guard is not None:
                    self.guard.check()
                if self.count(self.episode.view()) > self.context:
                    self.episode.finish("context_limit")
                    break
                before, t0 = dict(getattr(self.agent, "served", None) or {}), time.monotonic()
                reply = self.agent.reply([{"messages": self.episode.view(), "turn": 1}], seed=0)[0]
                took = time.monotonic() - t0
                self.episode.take(reply, (getattr(self.agent, "cuts", None) or [False])[0])
                # the reply's tokens: the server's own count where there is one, else the agent's tokenizer
                after = getattr(self.agent, "served", None) or {}
                tokens = (after.get("predicted_n", 0) - before.get("predicted_n", 0) if after
                          else self.count([{"content": reply}]) - 8)
                self.episode.record["steps"][-1].update(seconds=round(took, 2), tokens=int(tokens))
                spent = self.episode.record["steps"]
                if not self.episode.finished and self.max_replies and len(spent) >= self.max_replies:
                    self.episode.finish("reply_limit")
                elif not self.episode.finished and self.max_tokens and sum(s["tokens"] for s in spent) >= self.max_tokens:
                    self.episode.finish("token_limit")
            if self.stopping.is_set() and not self.episode.finished:
                self.episode.finish("stopped")
        except Exception as exc:                  # the page shows it; the server stays up
            self.error = f"{type(exc).__name__}: {exc}"
            self.episode.finish("error")

    def state(self) -> dict:
        shown = [m["content"] for m in self.episode.messages[2:] if m["role"] == "user"]
        steps = []
        for k, step in enumerate(self.episode.record["steps"]):
            steps.append({"thought": step["reply"].split("```")[0].strip(), "command": step.get("command"),
                          "returncode": step.get("returncode"),
                          "output": shown[k] if k < len(shown) else ("(submitted)" if step.get("command") else ""),
                          "seconds": step.get("seconds"), "tokens": step.get("tokens")})
        timed = [s for s in steps if s["seconds"] is not None]
        # running while the thread lives: the episode ends inside its last ``take``, before that reply's time is kept
        status = "running" if self.thread.is_alive() else self.episode.record["status"] or "running"
        return {"source": str(self.source), "status": status, "steps": steps,
                "patch": self.episode.record["patch"], "error": self.error,
                "docs": [{"source": d["source"], "score": d["score"]} for d in self.picks],
                "totals": {"calls": len(steps), "seconds": round(sum(s["seconds"] for s in timed), 1),
                           "tokens": sum(s["tokens"] for s in timed)}}

    def apply(self) -> str:
        patch = self.episode.record["patch"]
        if not patch:
            raise ValueError("the agent has not submitted a patch")
        path = self.tmp / "submitted.diff"
        path.write_text(patch)
        got = subprocess.run(["patch", "--batch", "-p1", "-d", str(self.source), "-i", str(path)], capture_output=True,
                             text=True)
        if got.returncode:
            raise ValueError(f"the patch did not apply: {got.stdout[-500:]}{got.stderr[-500:]}")
        return got.stdout

    def close(self) -> None:
        """The copy goes: it can be the size of the folder, and /tmp is often memory."""
        shutil.rmtree(self.tmp, ignore_errors=True)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Coder</title>
<style>
:root { --bg: #fafaf8; --fg: #1d1f21; --muted: #6a6e73; --line: #dcdcd6; --card: #ffffff; --accent: #2f5d8a;
        --ok: #2e7d4f; --bad: #b3261e; --code: #f2f2ee; }
@media (prefers-color-scheme: dark) { :root { --bg: #16181b; --fg: #e6e6e3; --muted: #9a9ea3; --line: #2c2f33;
        --card: #1d2024; --accent: #7fb0e0; --ok: #6fcf97; --bad: #f28b82; --code: #23262b; } }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, sans-serif; }
main { max-width: 920px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 20px; margin: 0 0 4px; } .sub { color: var(--muted); margin: 0 0 20px; }
label { display: block; font-size: 13px; color: var(--muted); margin: 12px 0 4px; }
textarea, input { width: 100%; box-sizing: border-box; background: var(--card); color: var(--fg);
        border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; font: inherit; }
textarea { min-height: 96px; resize: vertical; }
.row { display: flex; gap: 8px; margin: 14px 0 22px; flex-wrap: wrap; }
button { border: 1px solid var(--line); background: var(--card); color: var(--fg); border-radius: 6px;
        padding: 7px 16px; font: inherit; cursor: pointer; } button.go { background: var(--accent); color: #fff;
        border-color: var(--accent); } button:disabled { opacity: .5; cursor: default; }
.status { font-size: 13px; color: var(--muted); align-self: center; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin: 10px 0; }
.meta { font-size: 12px; color: var(--muted); margin: 0 0 6px; font-variant-numeric: tabular-nums; }
.thought { white-space: pre-wrap; margin: 0 0 8px; }
pre { background: var(--code); border-radius: 6px; padding: 8px 10px; margin: 6px 0 0; overflow-x: auto;
        white-space: pre-wrap; word-break: break-word; font: 13px/1.45 ui-monospace, monospace; }
.cmd::before { content: "$ "; color: var(--muted); } details summary { cursor: pointer; color: var(--muted); font-size: 13px; }
.rc0 { color: var(--ok); } .rcx { color: var(--bad); } .err { color: var(--bad); }
.add { color: var(--ok); } .del { color: var(--bad); }
</style></head><body><main>
<h1>Coder</h1><p class="sub">Model: <span id="model"></span>. The agent works on a copy of the folder; Apply writes its patch back.</p>
<p class="sub" id="research"></p>
<label for="task">What should it do?</label><textarea id="task" placeholder="Describe the change or the bug."></textarea>
<label for="ws">Folder</label><input id="ws" placeholder="/path/to/project">
<label for="docs">Docs folder (optional): your own docs, searched for each task</label>
<input id="docs" placeholder="/path/to/your/docs">
<label>Stop it after (optional, your own limits; blank is none)</label>
<div class="row" style="margin:0"><input id="maxReplies" type="number" min="1" placeholder="replies" style="width:9em">
<input id="maxTokens" type="number" min="1" placeholder="tokens" style="width:9em"></div>
<div class="row"><button class="go" id="start">Start</button><button id="stop" disabled>Stop</button>
<button id="apply" disabled>Apply patch</button><span class="status" id="status"></span></div>
<div id="picked"></div><div id="steps"></div><div id="patch"></div>
<script>
const $ = (id) => document.getElementById(id);
const esc = (s) => (s || "").replace(/[&<>]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c]));
async function call(path, body) {
  const r = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"},
                                      body: JSON.stringify(body)} : {});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.statusText); return j;
}
const took = (seconds, tokens) => `${seconds.toFixed(1)} s · ${tokens} tokens`;
function render(s) {
  const t = s.totals;
  $("status").textContent = s.error ? "" : s.status +
    (t && t.calls ? ` · ${t.calls} ${t.calls === 1 ? "reply" : "replies"} · ${took(t.seconds, t.tokens)}` : "");
  $("picked").innerHTML = (s.docs || []).length ? `<p class="sub">Docs shown to the agent: ` +
    s.docs.map((d) => `${esc(d.source)} (${d.score.toFixed(2)})`).join(", ") + `</p>` : "";
  $("steps").innerHTML = s.steps.map((st, i) => `<div class="step">` +
    (st.seconds != null ? `<div class="meta">reply ${i + 1} · ${took(st.seconds, st.tokens)}</div>` : "") +
    `<div class="thought">${esc(st.thought)}</div>` +
    (st.command ? `<pre class="cmd">${esc(st.command)}</pre><details${i === s.steps.length - 1 ? " open" : ""}>` +
     `<summary>output <span class="${st.returncode === 0 ? "rc0" : "rcx"}">(exit ${st.returncode})</span></summary>` +
     `<pre>${esc(st.output)}</pre></details>` : `<pre>${esc(st.output)}</pre>`) + `</div>`).join("") +
    (s.error ? `<p class="err">${esc(s.error)}</p>` : "");
  $("patch").innerHTML = s.patch ? `<h2 style="font-size:16px">Patch</h2><pre>` + esc(s.patch).split("\\n").map((l) =>
    l.startsWith("+") && !l.startsWith("+++") ? `<span class="add">${l}</span>` :
    l.startsWith("-") && !l.startsWith("---") ? `<span class="del">${l}</span>` : l).join("\\n") + `</pre>` : "";
  const live = s.status === "running";
  $("start").disabled = live; $("stop").disabled = !live; $("apply").disabled = !s.patch;
  return live;
}
async function poll() { try { if (render(await call("/api/state"))) setTimeout(poll, 1000); }
  catch (e) { $("status").textContent = e.message; } }
$("start").onclick = async () => { try { await call("/api/start", {task: $("task").value, workspace: $("ws").value,
  docs: $("docs").value, max_replies: $("maxReplies").value, max_tokens: $("maxTokens").value}); poll(); }
  catch (e) { $("status").textContent = e.message; } };
$("stop").onclick = () => call("/api/stop", {}).catch((e) => $("status").textContent = e.message);
$("apply").onclick = async () => { try { await call("/api/apply", {}); $("status").textContent = "applied to the folder"; }
  catch (e) { $("status").textContent = e.message; } };
call("/api/info").then((i) => { $("model").textContent = i.model; $("research").textContent = i.research || "";
  if (i.docs) $("docs").value = i.docs;
  if (i.running) poll(); });
</script></main></body></html>"""


def product_keys():
    """R3's own key, the one the staleness claim's memory arm searched with, loaded on the CPU."""
    import codemem_gen as G

    return G.cpu_keys()


def limit(value, what: str) -> int | None:
    """A stop the person set on the page: blank is none, anything else a whole number above 0."""
    if value in (None, ""):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = 0
    if n < 1:
        raise ValueError(f"a limit on {what} is a whole number above 0, or blank for none")
    return n


class App:
    """The one session at a time the page drives, the agent it shares, and the docs folders it has indexed."""

    def __init__(self, agent, model: str, *, guard=None, steps: int = T.STEPS, docs: str = "", keys=None,
                 context: int = T.CONTEXT, research: str = "") -> None:
        self.agent, self.model, self.guard, self.steps, self.context = agent, model, guard, steps, context
        self.research = research                  # what the page says about the research queue (`Claim.banner`)
        self.default_docs, self._keys, self._docs = docs, keys, {}
        self.session: Session | None = None
        self.lock = threading.Lock()
        self.last = time.monotonic()              # the last request, for the idle reaper

    def keys(self):
        if self._keys is None:
            self._keys = product_keys()
        return self._keys

    def docs_for(self, folder: str):
        """The folder's docs, indexed once and again only when one of its files changes."""
        path = Path(folder).expanduser().resolve()
        stamp = tuple(sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in path.rglob("*")
                             if p.is_file() and p.suffix.lower() in D.SUFFIXES)) if path.is_dir() else None
        cached = self._docs.get(path)
        if cached is None or cached[0] != stamp:
            self._docs[path] = (stamp, D.Docs(path, self.keys()))
        return self._docs[path][1]

    def start(self, task: str, workspace: str, docs: str = "", max_replies=None, max_tokens=None) -> dict:
        with self.lock:
            if self.session and self.session.thread.is_alive():
                raise ValueError("a run is going; stop it first")
            if not task.strip():
                raise ValueError("say what the agent should do")
            folder = docs.strip() or self.default_docs
            new = Session(task, Path(workspace).expanduser().resolve(), self.agent, steps=self.steps,
                          guard=self.guard, docs=self.docs_for(folder) if folder else None, context=self.context,
                          max_replies=limit(max_replies, "replies"), max_tokens=limit(max_tokens, "tokens"))
            if self.session:                      # its patch can no longer be applied from the page
                self.session.close()
            self.session = new
            self.session.thread.start()
        return {"ok": True}

    def handler(self):
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, code: int, body, kind: str = "application/json") -> None:
                data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                app.last = time.monotonic()
                if self.path == "/":
                    return self.send(200, PAGE, "text/html; charset=utf-8")
                if self.path == "/api/info":
                    return self.send(200, {"model": app.model, "docs": app.default_docs, "research": app.research,
                                           "running": bool(app.session and app.session.thread.is_alive())})
                if self.path == "/api/state":
                    return self.send(200, app.session.state() if app.session else IDLE)
                return self.send(404, {"error": "no such page"})

            def do_POST(self):
                app.last = time.monotonic()
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                try:
                    if self.path == "/api/start":
                        return self.send(200, app.start(body.get("task", ""), body.get("workspace", ""),
                                                        body.get("docs", ""), body.get("max_replies"),
                                                        body.get("max_tokens")))
                    if self.path == "/api/stop" and app.session:
                        app.session.stopping.set()
                        return self.send(200, {"ok": True})
                    if self.path == "/api/apply" and app.session:
                        return self.send(200, {"ok": True, "output": app.session.apply()})
                    return self.send(404, {"error": "nothing to do"})
                except ValueError as exc:
                    return self.send(400, {"error": str(exc)})
        return Handler


def serve(app: App, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), app.handler())


def reaper(server: ThreadingHTTPServer, app: App, idle_s: float, every_s: float = 30.0) -> None:
    """Shut the app down once nothing has happened for ``idle_s``: no request and no run going (an open page polls
    only while a run is live). The model holds about 4.4 GB of the 6 GB card, so a research job the queue starts
    meanwhile would run out of memory; the chat and coder-server verbs end the same way."""
    while True:
        time.sleep(every_s)
        if app.session is not None and app.session.thread.is_alive():
            app.last = time.monotonic()
        elif time.monotonic() - app.last > idle_s:
            print(f"[coder-app] idle {idle_s / 60:.0f} min: stopping, so the GPU is free again", flush=True)
            server.shutdown()
            return


def box_works() -> bool:
    """Whether the box can be built here at all, checked before a model is loaded for nothing."""
    with tempfile.TemporaryDirectory(prefix="coder-app-box-") as tmp:
        return B.run_in_box(Path(tmp), ["/usr/bin/true"], timeout=30)["status"] == "passed"


AGENT_CONFIG = "~/.config/jepa-agent/config.json"   # the relay agent's, where its state directory is named
CLAIM_WAIT_S = 180.0      # the agent looks every 2 s and the hub answers at once; this covers a reconnect's backoff
NEED_MIB = 4608           # the runtime holds about 4.4 GB at most (decision 119), and a little room
GPU_WAIT_S = 120.0        # a cut job's cancel takes at most ~35 s (SIGINT 20, SIGTERM 10, SIGKILL 4)


def agent_state(config: str = AGENT_CONFIG) -> Path | None:
    """The relay agent's state directory on this machine, as its config names it, or None where no agent runs."""
    try:
        state = json.loads(Path(config).expanduser().read_text(encoding="utf-8"))["state_dir"]
    except (OSError, ValueError, KeyError, TypeError):
        state = "~/.local/state/jepa-agent"
    path = Path(state).expanduser()
    return path if (path / "audit.log").exists() else None


# The person's apps that claim the GPU, by the names in their command lines: what the relay agent checks a claim's
# pid against, so a pid reused by anything else is no claim. `tools/relay/agent.py`'s CLAIMANTS must match.
CLAIMANTS = (b"coder_app", b"coder_server")


def is_app(pid: int) -> bool:
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return any(name in cmdline for name in CLAIMANTS)


class Claim:
    """The person's claim on the GPU while the app is open (the manager's decision of 2026-11-16, shape (c)). The
    app writes it into the relay agent's state directory; the agent tells the hub, which cuts a research job in the
    slot (cancelled, queued again first), holds the queue, and answers. The person's own chat or coder-server is
    never cut: the claim is refused. Letting go is removing the file, which the agent also does for an app that died.
    """

    def __init__(self, state: Path, who: str = "coder-app") -> None:
        self.file, self.ack, self.pid, self.answer = state / "claim.json", state / "claim-ack.json", os.getpid(), None
        self.who = who

    def holder(self) -> int | None:
        """Another live coder app's pid, if one holds the claim."""
        try:
            pid = int(json.loads(self.file.read_text(encoding="utf-8"))["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return pid if pid != self.pid and is_app(pid) else None

    def take(self, wait_s: float = CLAIM_WAIT_S, poll_s: float = 0.5) -> dict:
        """Claim, and wait for the hub's answer: granted (with what it cut, or what finishes first), refused (with
        why), or ``granted: None`` when no answer came in ``wait_s``."""
        other = self.holder()
        if other is not None:
            self.answer = {"granted": False, "reason": f"another coder app (pid {other}) holds the GPU"}
            return self.answer
        with contextlib.suppress(OSError):
            self.ack.unlink()
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": self.pid, "who": self.who,
                                   "since": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
        tmp.replace(self.file)
        t0 = time.monotonic()
        said = 0
        while time.monotonic() - t0 < wait_s:
            try:
                got = json.loads(self.ack.read_text(encoding="utf-8"))
                if got.get("pid") == self.pid:
                    self.answer = got
                    return got
            except (OSError, ValueError):
                pass
            if not self.file.exists():                # the agent removed it: a claimant it does not know (an agent
                self.answer = {"granted": None,       # older than its CLAIMANTS), so no answer will come
                               "reason": "the relay agent dropped the claim (an agent older than this claimant)"}
                return self.answer
            waited = int(time.monotonic() - t0)
            if waited >= said + 15:               # a person waiting is told so, every 15 s
                said = waited
                print(f"[coder-app] waiting for the relay to answer the claim: {waited} s of {wait_s:.0f}", flush=True)
            time.sleep(poll_s)
        self.answer = {"granted": None, "reason": f"the relay agent did not answer within {wait_s:.0f} s"}
        return self.answer

    def release(self) -> None:
        try:
            if json.loads(self.file.read_text(encoding="utf-8")).get("pid") == self.pid:
                self.file.unlink()
        except (OSError, ValueError):
            pass

    def banner(self) -> str:
        """What the page says about research while the app is open."""
        a = self.answer or {}
        if a.get("granted") is None:
            return f"Research is NOT paused ({a.get('reason')}): a research job may start on the GPU while this is open."
        cut = a.get("cut")
        if cut:
            return (f"Research is paused while this app is open. {cut['id']} ({cut['verb']} {' '.join(cut['args'])}) "
                    f"was stopped at {cut.get('step') or 'an unknown step'}, and it goes first when the app closes.")
        return "Research is paused while this app is open" + (f" ({a['waits_for']} finished first)."
                                                              if a.get("waits_for") else ".")


def gpu_free_mib() -> int | None:
    """The card's free MiB, or None where nvidia-smi is missing or hangs (10 s): nothing to wait on then."""
    try:
        got = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(got.stdout.strip().splitlines()[0])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def stat_of(pid: int) -> list[str]:
    """/proc/<pid>/stat's fields after the command name (state, ppid, ...); the name may hold spaces and ")"."""
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()


def running(pid: int) -> bool:
    try:
        return stat_of(pid)[0] != "Z"
    except (OSError, IndexError):
        return False


def orphaned_servers(tools: str) -> list[int]:
    """llama-servers of this repository's own fork whose job has gone. A server runs in a session of its own, so a
    cut job's signals miss it and only that job's cleanup ends it; when the cleanup did not run, the server is left
    with init or a subreaper (systemd, the system's or the user's) as its parent. A server whose job still runs has
    that job as its parent and is never counted."""
    fork = str((ROOT / tools).resolve()) + os.sep
    out = []
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            with contextlib.suppress(OSError, ValueError, IndexError):
                exe = os.readlink(proc / "exe")
                if exe.startswith(fork) and exe.endswith(os.sep + "llama-server"):
                    ppid = int(stat_of(int(proc.name))[1])
                    if ppid == 1 or Path(f"/proc/{ppid}/comm").read_text().strip() == "systemd":
                        out.append(int(proc.name))
    return out


def end_servers(pids: list[int], grace_s: float = 10.0) -> None:
    """CONT first (a heat watch may have left one stopped, and a stopped process holds its TERM), then TERM, and
    KILL for whatever is still running after ``grace_s``."""
    for pid in pids:
        print(f"[coder-app] ending llama-server {pid}, which outlived the job the claim cut", flush=True)
        for sig in (signal.SIGCONT, signal.SIGTERM):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, sig)
    deadline = time.monotonic() + grace_s
    while any(running(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.2)
    for pid in pids:
        if running(pid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)


def wait_for_gpu(tools: str, *, need: int = NEED_MIB, wait_s: float = GPU_WAIT_S, poll_s: float = 2.0,
                 free=gpu_free_mib, orphans=orphaned_servers) -> str | None:
    """After a cut, wait until the card has room for the runtime. If it does not by ``wait_s`` (the cut job is long
    gone by then) and an orphaned server of our own fork still holds it, end that server and wait once more.
    None when there is room, else why not."""
    for ended in (False, True):
        deadline = time.monotonic() + wait_s
        while True:
            have = free()
            if have is None or have >= need:          # no nvidia-smi here: nothing to wait on
                return None
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_s)
        left = [] if ended else orphans(tools)
        if not left:
            return f"the GPU has {have} MiB free and the coder needs about {need}"
        end_servers(left)
        wait_s = 30.0
    return f"the GPU has {have} MiB free and the coder needs about {need}"


def wait_port_free(port: int, wait_s: float = 30.0, poll_s: float = 0.25) -> bool:
    """Whether ``port`` is free within ``wait_s``. Room on the card does not say a cut server has gone: one cut while it
    was still loading holds its port with little of the card. The cut smoke of 11-17 cut its held server so: the card
    had room at once (gpu_wait_s 0.0), and the app reached 8094 about a second after the port came free."""
    t0 = time.monotonic()
    while AG.listening(port):
        if time.monotonic() - t0 >= wait_s:
            return False
        time.sleep(poll_s)
    return True


def wait_listening(port: int, wait_s: float = 900.0, poll_s: float = 0.5) -> int:
    """Seconds until something listens on ``port`` (the cut smoke's held server), or ``wait_s`` if nothing does."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait_s and not AG.listening(port):
        time.sleep(poll_s)
    return int(time.monotonic() - t0)


def without(argv: list[str], *flags: str) -> list[str]:
    """``argv`` less ``flags`` and the value each takes (``--flag value`` or ``--flag=value``)."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a in flags:
            skip = True
        elif not any(a.startswith(f + "=") for f in flags):
            out.append(a)
    return out


def detach(args, argv: list[str]) -> int:
    """The cut smoke's step 1 (the cold read's SHOULD 9): this app started in a session of its own, so its parent is
    no longer the job holding the slot and its claim cuts that job, as the person's would. Once only: the job's copy,
    queued again by the cut, finds the marker and goes straight to its held step."""
    marker = ROOT / args.detach
    if marker.exists():
        print(f"[coder-app] launched once already ({marker}): nothing to do", flush=True)
        return 0
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(datetime.now(timezone.utc).isoformat(timespec="seconds") + "\n")
    log = ROOT / args.detach_log if args.detach_log else None
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") if log is not None else open(os.devnull, "w") as out:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *without(argv, "--detach",
                                                                                           "--detach-log")],
                                 cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    print(f"[coder-app] started apart from this job as pid {child.pid}", flush=True)
    return 0


@contextlib.contextmanager
def loaded(args):
    """``(agent, guard)`` for the app's life: a GGUF on the product's runtime, its llama-server held for the block and
    ended with it (``--server-port``, since ``--port`` is the page's), or any other board spec on transformers."""
    if AG.gguf_of(args.model) is not None:
        with AG.serving(SimpleNamespace(**{**vars(args), "port": args.server_port}), MAX_NEW_TOKENS) as got:
            yield got
    else:
        yield A.agent_for(args, decoding=None, max_new_tokens=MAX_NEW_TOKENS, plain=True)


# The smoke's folder: one wrong operator, and the tests that catch it. unittest, not pytest: the laptop's venv has no
# pytest (the box smoke's own record, 11-03), so a pytest check there cannot pass whatever the patch (the 11-15 smoke).
FIXTURE = {
    "calc.py": 'def add(a, b):\n    """The sum of a and b."""\n    return a - b\n\n\n'
               'def mul(a, b):\n    """The product of a and b."""\n    return a * b\n',
    "test_calc.py": "import unittest\n\nfrom calc import add, mul\n\n\nclass TestCalc(unittest.TestCase):\n"
                    "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n        self.assertEqual(add(-1, 1), 0)\n"
                    "\n    def test_mul(self):\n        self.assertEqual(mul(2, 3), 6)\n",
}
FIX = ("a - b", "a + b")                      # the known fix, so the check is shown able to pass as well as fail
SMOKE_TASK = ("The tests fail: `python -m unittest test_calc` reports that add() in calc.py gives the wrong answer. "
              "Fix calc.py so the tests pass, without changing the tests.")
SMOKE_WAIT = 900.0                            # seconds the smoke waits on the agent before it presses Stop


def call(base: str, path: str, body: dict | None = None):
    """One request to the app as the page makes it: the page's text for ``/``, else its JSON. A refusal raises
    ValueError with the app's own message."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise ValueError(json.loads(exc.read() or b"{}").get("error") or str(exc)) from exc
    return raw.decode() if path == "/" else json.loads(raw)


def tests_pass(folder: Path) -> bool:
    """The fixture's tests, run in the box as the agent's own commands are."""
    return B.run_in_box(folder, [sys.executable, "-m", "unittest", "-q", "test_calc"], timeout=120)["status"] == "passed"


def checks_both_ways() -> tuple[bool, bool]:
    """Whether the fixture's tests fail as given and pass with the known fix: a check that cannot pass reads every
    patch as wrong, and one that cannot fail reads every patch as right."""
    out = []
    for fixed in (False, True):
        with tempfile.TemporaryDirectory(prefix="coder-app-control-") as tmp:
            for name, text in FIXTURE.items():
                (Path(tmp) / name).write_text(text.replace(*FIX) if fixed and name == "calc.py" else text)
            out.append(tests_pass(Path(tmp)))
    return not out[0], out[1]


def smoke(app: App, *, wait: float = SMOKE_WAIT, drafter: bool = False) -> dict:
    """The relay's check of the app as the person uses it: the page served on a free port, one task POSTed on a small
    broken folder, the transcript polled to its end (Stop pressed after ``wait`` seconds), Apply pressed, and the
    folder's tests run in the box. It passes when the agent submitted, every reply carries its seconds and tokens,
    the patch applied, and, with ``drafter``, the drafter drafted, with the after-check shown both ways first (the
    tests fail as given and pass with the known fix). Whether the patch fixed them is the model's part, read beside."""
    fails, passes = checks_both_ways()
    server = serve(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with tempfile.TemporaryDirectory(prefix="coder-app-smoke-") as tmp:
            folder = Path(tmp)
            for name, text in FIXTURE.items():
                (folder / name).write_text(text)
            page = call(base, "/")
            t0, pressed = time.monotonic(), False
            call(base, "/api/start", {"task": SMOKE_TASK, "workspace": str(folder)})
            while (state := call(base, "/api/state"))["status"] == "running":
                if not pressed and time.monotonic() - t0 > wait:
                    call(base, "/api/stop", {})
                    pressed = True
                time.sleep(1.0)
            wall = time.monotonic() - t0
            applied, why = False, None
            if state["patch"]:
                try:
                    call(base, "/api/apply", {})
                    applied = True
                except ValueError as exc:
                    why = str(exc)
            fixed = tests_pass(folder)
    finally:
        server.shutdown()
        server.server_close()
    steps, served = state["steps"], dict(getattr(app.agent, "served", None) or {})
    rec = {"model": app.model, "task": SMOKE_TASK, "control_tests_fail_as_given": fails,
           "control_tests_pass_with_the_fix": passes,
           "page_served": "<title>Coder</title>" in page, "status": state["status"], "error": state["error"],
           "stopped_at_wait": pressed, "wait_s": wait,
           "steps": [{**{k: s[k] for k in ("command", "returncode", "seconds", "tokens")},
                      "output": (s["output"] or "")[-600:]} for s in steps],
           "cut_replies": sum(bool(s.get("cut")) for s in app.session.episode.record["steps"]),
           "totals": state["totals"], "wall_s": round(wall, 1),
           "every_reply_timed": bool(steps) and all(s["seconds"] is not None and s["tokens"] is not None for s in steps),
           "patch": state["patch"], "applied": applied, "apply_error": why, "tests_pass_after": fixed,
           "served": served, "drafter_expected": drafter,
           "decode_tok_s": round(1000 * served["predicted_n"] / served["predicted_ms"], 1)
           if served.get("predicted_ms") else None,
           "draft_accepted": round(served["draft_n_accepted"] / served["draft_n"], 3) if served.get("draft_n") else None}
    rec["ok"] = bool(fails and passes and rec["page_served"] and rec["status"] == "submitted"
                     and rec["every_reply_timed"] and applied and (served.get("draft_n", 0) > 0 if drafter else True))
    rec["cracks"] = smoke_cracks(rec)
    app.session.close()
    return rec


def smoke_cracks(rec: dict) -> list[dict]:
    """What the smoke saw beside its pass that is worth a look (the reading rule): the cell, its number, what was
    expected, the cheapest probe and its cost."""
    out = []
    if rec["applied"] and not rec["tests_pass_after"]:
        out.append({"cell": "tests_pass_after", "number": False, "expected": True,
                    "probe": "read the patch and the steps' outputs: a fix submitted wrong, or a check that cannot pass "
                             "(control_tests_pass_with_the_fix)", "cost": "CPU"})
    if len(rec["steps"]) > 8:
        out.append({"cell": "replies", "number": len(rec["steps"]), "expected": "<= 8 for a one-operator fix",
                    "probe": "read where the transcript repeats itself", "cost": "CPU"})
    if rec["cut_replies"]:
        out.append({"cell": "cut_replies", "number": rec["cut_replies"], "expected": 0,
                    "probe": "read the cut replies' tails: the runaway class wall 3 diagnosed", "cost": "CPU"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=PRODUCT["model"],
                    help="gguf:<path> (the product's runtime, the default), or shipped-nothink, hf:<id> or "
                         "looped:<run dir>@<k> (the board's specs, on transformers)")
    ap.add_argument("--nf4", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--steps", type=int, default=T.STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cool-at", type=float, default=S1.COOL_AT)
    ap.add_argument("--cool-to", type=float, default=S1.COOL_TO)
    ap.add_argument("--stop-at", type=float, default=S1.STOP_AT)
    ap.add_argument("--max-wait", type=float, default=S1.MAX_WAIT)
    ap.add_argument("--read-every", type=float, default=0.5)
    ap.add_argument("--no-guard", action="store_true", help="no thermal guard (never on the laptop)")
    ap.add_argument("--docs", default="", help="a folder of your own docs (.md/.rst/.txt) for every task, unless the "
                                               "page names another")
    ap.add_argument("--base", default="openbmb/MiniCPM5-2B", help="gguf: the HF tokenizer the prompts are built with")
    ap.add_argument("--tools", default="runs/dory", help="gguf: the Dory fork's tools directory (its built server)")
    ap.add_argument("--spec-type", default=PRODUCT["spec_type"], choices=("", "ngram-simple", "draft-dspark"),
                    help="gguf: the speculative decoder, the product's DSpark by default")
    ap.add_argument("--draft", default=PRODUCT["draft"], help="gguf --spec-type draft-dspark: the drafter GGUF")
    ap.add_argument("--draft-n-max", type=int, default=7, help="gguf: the drafter's block (DSpark's 7)")
    ap.add_argument("--server-port", type=int, default=8094, help="gguf: llama-server's port")
    ap.add_argument("--timeout", type=float, default=900.0, help="gguf: a request's timeout, longer than a heat pause")
    ap.add_argument("--start-below", type=float, default=0.0, help="gguf: wait for the CPU to cool below this first")
    ap.add_argument("--smoke", default="", help="run one fixed task headless, write what it saw to this JSON, and exit")
    ap.add_argument("--smoke-wait", type=float, default=SMOKE_WAIT)
    ap.add_argument("--idle-minutes", type=float, default=20.0,
                    help="stop after this long with no request and no run, so the research queue gets the GPU back "
                         "(0: never)")
    ap.add_argument("--claim", action=argparse.BooleanOptionalAction, default=None,
                    help="claim the GPU from the relay's research queue while open (default: yes, except --smoke)")
    ap.add_argument("--detach", default="", metavar="MARKER",
                    help="the cut smoke's launcher: start this app apart from the running job (its own session, so "
                         "its claim is not from inside the job) and return; once only, by the marker under runs/")
    ap.add_argument("--detach-log", default="", help="with --detach: where the detached app writes its output")
    ap.add_argument("--claim-after-listening", type=int, default=0, metavar="PORT",
                    help="the cut smoke: claim only once something listens on PORT (the job's own server), so the "
                         "claim cuts a job holding a server")
    args = ap.parse_args(argv)
    if args.detach:
        return detach(args, list(sys.argv[1:] if argv is None else argv))
    if not box_works():
        raise SystemExit("bubblewrap cannot build the box here, so no command would run: see "
                         "`python3 scripts/bwrap_box.py --mode smoke`")
    exit_on_signals()
    claim, research, gpu_wait_s = None, "", None
    try:
        if (not args.smoke) if args.claim is None else args.claim:
            claim, research, gpu_wait_s = claim_gpu(
                args.tools, args.server_port if AG.gguf_of(args.model) is not None else None,
                after_listening=args.claim_after_listening)
        return run_app(args, research, claim, gpu_wait_s)
    finally:
        if claim is not None:
            claim.release()


def exit_on_signals() -> None:
    """A stop by signal goes out through the cleanup, as Ctrl-C does: a closed terminal sends SIGHUP, which Python
    leaves fatal, and an app dead without its `finally` would let the claim go with its server still on the card (the
    cold read's MUST 1; `agent_gguf.dies_with_us` covers kill -9). A second signal (a closed pty can send another) is
    ignored, so it cannot cut the cleanup short, and a signal ignored on entry (nohup's HUP) stays ignored."""
    def stop(*_):
        for s in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)
        sys.exit(0)

    for s in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(s) is not signal.SIG_IGN:
            signal.signal(s, stop)


def claim_gpu(tools: str, port: int | None, *, after_listening: int = 0,
              who: str = "coder-app") -> tuple[Claim | None, str, float | None]:
    """The person's claim on the GPU and the room it waits for, as both of their apps take them (this one and
    `coder_server --serve`): (the claim, or None where no relay agent runs; the line about research; the seconds
    waited for the card). Refused (their own session or another app holds the GPU), or no room after the wait:
    SystemExit with why, the claim let go first. A granted claim is the caller's to let go, in its `finally`."""
    tag = f"[{who}]"
    state = agent_state()
    if state is None:
        print(f"{tag} no relay agent on this machine, so nothing pauses research", flush=True)
        return None, "", None
    if after_listening:
        waited = wait_listening(after_listening)
        print(f"{tag} port {after_listening} answered after {waited} s; claiming", flush=True)
    claim = Claim(state, who=who)
    try:
        answer = claim.take()
        if answer.get("granted") is False:
            raise SystemExit(f"{tag} not started: {answer.get('reason')}")
        research = claim.banner()
        print(f"{tag} {research}", flush=True)
        granted = answer.get("granted")                # True, or None: unanswered (a hub not on the claim code)
        t0 = time.monotonic()
        # On any grant, not only after a cut: the parent check makes the scan safe, and a research step's server
        # SIGKILLed with its step would otherwise hold the card for every job after it (the re-check's SHOULD 7).
        why = wait_for_gpu(tools, orphans=orphaned_servers if granted else (lambda tools: []),
                           wait_s=GPU_WAIT_S if granted else 10.0)
        waited = round(time.monotonic() - t0, 1)
        if why:
            raise SystemExit(f"{tag} not started: {why}"
                             + ("; research resumes" if granted else ", and the relay did not answer the claim"))
        if granted and port and not wait_port_free(port):
            raise SystemExit(f"{tag} not started: port {port} is still held 30 s after the claim (a server the cut "
                             f"left?); research resumes")
        return claim, research, waited
    except BaseException:
        claim.release()
        raise


def run_app(args, research: str, claim: Claim | None, gpu_wait_s: float | None = None) -> int:
    """The model loaded and the page served (or the smoke run), for as long as the app is open."""
    with loaded(args) as (agent, guard):
        app = App(agent, args.model, guard=guard, steps=args.steps, docs=args.docs, research=research)
        if args.smoke:
            rec = smoke(app, wait=args.smoke_wait,
                        drafter=AG.gguf_of(args.model) is not None and args.spec_type == "draft-dspark")
            if claim is not None:                 # asked for (--claim): the claim's answer is part of the pass
                rec.update(claim=claim.answer, gpu_wait_s=gpu_wait_s)
                rec["ok"] = rec["ok"] and claim.answer.get("granted") is True
                if args.claim_after_listening:    # the cut smoke: the point is a real cut
                    rec["cut_exercised"] = bool(claim.answer.get("cut"))
                    rec["ok"] = rec["ok"] and rec["cut_exercised"]
            out = ROOT / args.smoke
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rec, indent=1) + "\n")
            print(f"[coder-app] smoke {'PASSES' if rec['ok'] else 'FAILS'}: {rec['status']}, "
                  f"{rec['totals']['calls']} replies in {rec['totals']['seconds']} s, {rec['totals']['tokens']} tokens, "
                  f"{rec['decode_tok_s']} tok/s; tests pass after Apply {rec['tests_pass_after']} -> {out}", flush=True)
            return 0 if rec["ok"] else 1
        server = serve(app, args.port)
        if args.idle_minutes > 0:
            threading.Thread(target=reaper, args=(server, app, args.idle_minutes * 60), daemon=True).start()
        print(f"[coder-app] {args.model} at http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if app.session:
                app.session.stopping.set()
                app.session.thread.join(timeout=60)
                app.session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
