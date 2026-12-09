#!/usr/bin/env python3
"""Run a committed job config: the script behind the relay's `job` verb.

Why this exists. The laptop runs only the verbs in `tools/relay/jobs.py`, and every flag of
every verb is pattern-matched there. That is deliberate security and it stays, but it made each
new script flag a two-file edit plus an agent reinstall: five production incidents and 23 latent
gaps (`docs/log/audit-2026-09-18.md`), all of one shape -- the allowlist could not express
something its script accepts. The `job` verb takes ONE argument, the path of a JSON file
committed under `configs/`, and everything the run needs travels inside that file. No flag ever
needs allowlisting again.

Why that adds no trust. A job already runs code from the repository
(`docs/plan/remote-agent.md`, "What it does not fix"): whoever can push to the remote can already
make the laptop execute anything, because `tests` and every compute verb run checkout code. A
committed config is one more committed file. What is *not* given away is the wire: a hub that
someone else has taken over can still only name a path under `configs/`, never an argument.

A config::

    {"name": "reader-pilot",
     "note": "one sentence on why this run exists",
     "steps": [{"script": "build_mind_data.py", "args": ["--out", "data/mind"]},
               {"script": "train_reader.py", "args": ["--steps", 2000]}],
     "outputs": ["docs/log/reader-pilot.json", "checkpoints/mind-reader-pilot.pt"],
     "publish": true,
     "env": {"TOKENIZERS_PARALLELISM": "false"}}

The rules, and why each is there:

* **Everything is validated before anything runs**, and every problem is listed at once. The
  round trip to the laptop is minutes; one problem per trip is the allowlist tax again.
* **`outputs` is never empty.** A number with no artefact cannot be re-run or sent anywhere
  (CLAUDE.md). The per-script verbs enforce that through `--json` at the call site; here it is
  part of the schema, and a declared output that is missing after every step succeeded is
  exit 3, because the run did not leave what it promised.
* **Steps run in order and stop at the first failure**, whose exit code becomes the job's.
* **A manifest is always written**, on failure too: `docs/log/jobs/<name>-<UTC>.json` holds the
  config, its sha256, HEAD, the host, each step's exit code and seconds, and which outputs
  exist. It is the record that the run happened at all.
* **`publish: true` brings the results back.** The manifest and the outputs under `docs/log/`
  and `checkpoints/` are committed and pushed to `origin main`. Never `runs/` or `data/`
  (scratch and downloads); never a checkpoint from a job whose step failed (a half-trained file
  that reads like a result); never a file over 95 MB (the remote refuses 100 MB and would reject
  the whole push). A publish that fails is loud and does not change the exit code: the run
  succeeded and its files are on the machine that ran it.
* **The fans go up before the GPU does.** A job touches `tools/relay/fan/run.flag` when it
  starts and every minute while its steps run, and starts the root `jepa-fan.service`. That
  service then writes the high "run" profile of `tools/relay/fan/curve.json`. The flag is never
  removed: it ages out about 5 minutes after the job, and the fans go back to quiet
  (`tools/relay/fan/README.md`). All of it is best effort: one log line, never a failed job.

Exit codes: 0, or the failing step's own code, or 2 for a config that cannot be run, 3 for a
declared output that is missing after every step succeeded, 130 when interrupted.

Stdlib only, so it runs under `.venv/bin/python` and under a bare `python3` alike.

Usage::

    .venv/bin/python scripts/run_job.py configs/<name>.json [--dry-run]
    python3 scripts/relay_submit.py --sync job configs/<name>.json        # on the laptop
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The same pattern the `job` verb's positional carries in `tools/relay/jobs.py`, so a path the
# relay admits is a path this script admits. `tests/test_run_job.py` asserts the two are equal;
# they are two copies only because the installed agent cannot import from `scripts/`.
CONFIG_PATTERN = r"configs/[A-Za-z0-9_][A-Za-z0-9_./-]*\.json"
NAME_PATTERN = r"[a-z0-9][a-z0-9_-]{0,63}"
SCRIPT_PATTERN = r"[a-z0-9_]+\.py"

# Where an output may live, and the subset that ever leaves the machine.
OUTPUT_ROOTS = ("docs/log/", "checkpoints/", "runs/", "data/")
PUBLISH_ROOTS = ("docs/log/", "checkpoints/")
WITHHELD_WHEN_FAILED = ("checkpoints/",)
MAX_PUBLISH_BYTES = 95 * 1024 * 1024
# A directory output is published file by file, so the size rule can skip one file and keep the
# rest. The cap bounds the argv handed to git and makes publishing a whole tree a deliberate act.
MAX_PUBLISH_FILES = 1000
MANIFEST_DIR = "docs/log/jobs"

# Deliberately short. The environment reaches every step, so an open `env` would let a config
# set PYTHONPATH or LD_PRELOAD and change *what code runs* without naming a script. These only
# tune libraries the steps already use.
ENV_ALLOWED = (
    "TOKENIZERS_PARALLELISM", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
    "PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
    "HF_HUB_DISABLE_PROGRESS_BARS", "TQDM_DISABLE",
)

TOP_KEYS = ("name", "note", "steps", "outputs", "publish", "env")
STEP_KEYS = ("script", "args")

# The same identity the relay's own commit verbs use, passed per call so a machine with no git
# identity configured can still commit and rebase.
GIT_IDENTITY = ("-c", "user.name=jepa-agent", "-c", "user.email=agent@localhost")
REMOTE, BRANCH = "origin", "main"

EXIT_BAD_CONFIG = 2
EXIT_MISSING_OUTPUT = 3
EXIT_INTERRUPTED = 130
# The agent's cancel sends SIGINT to the whole process group, waits 20 s, then SIGTERM, then
# SIGKILL at 34 s. The step therefore gets the signal itself; this is how long it is given to
# write its own artefact before this script stops waiting, and it leaves time for the manifest.
INTERRUPT_GRACE_S = 18

# The laptop's fans are written by a root service (tools/relay/msifan.py). It picks between the
# two profiles of tools/relay/fan/curve.json by this flag's age: "run" (high and steady) while
# the flag is fresh, "idle" (quiet) once msifan.RUN_FRESH_S has passed. A GPU decode takes the
# CPU from ~66 to 95 C in seconds, faster than fans that follow temperature can spin up. Only
# the job knows the spike is coming, so the job raises the fans. tests/test_run_job.py asserts
# that this path is msifan's RUN_FLAG beside curve.json.
FAN_RUN_FLAG = "tools/relay/fan/run.flag"
FAN_HEARTBEAT_S = 60
# Re-apply at once rather than at the fan timer's next tick, through the polkit rule
# tools/relay/fan/install.sh writes for exactly this unit (the relay's `fan-apply` verb makes the
# same call). --no-ask-password: where that rule is missing, fail at once instead of waiting on
# a password prompt that nobody is there to answer. The timeout bounds only how long the job
# waits: systemd finishes a start it has accepted either way.
FAN_KICK = ("systemctl", "--no-ask-password", "start", "jepa-fan.service")
FAN_KICK_TIMEOUT_S = 10


class ConfigError(ValueError):
    """The config cannot be run. The message is what the person who submitted it reads."""


def say(text: str = "") -> None:
    """Flushed, because the steps write to the same file and order is the point of a log."""
    print(text, flush=True)


def loud(title: str, lines: list[str]) -> None:
    bar = "!" * 78
    say(bar)
    say(f"!!! {title}")
    for ln in lines:
        say(f"!!! {ln}")
    say(bar)


# ---- validation ------------------------------------------------------------------------------

def _scalar(value: object) -> str | None:
    """The argv token for a JSON scalar, or None if it is not one a command line can carry.

    Booleans are refused rather than rendered: `true` would arrive as the string "True", which
    no argparse flag means, and a flag is spelt by being present in the list.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        return None if "\x00" in value else value
    if isinstance(value, (int, float)):
        return str(value)
    return None


def output_problem(path: object) -> str | None:
    """Why this output path is refused, naming it, or None when it is acceptable."""
    if not isinstance(path, str) or not path:
        return f"output {path!r} must be a non-empty string"
    if "\x00" in path or "\n" in path or "\\" in path:
        return f"output {path!r} contains a control character or a backslash"
    if path.startswith("/"):
        return f"output {path!r} is absolute; outputs are relative to the repository root"
    if ".." in path.split("/"):
        return f"output {path!r} contains '..', so it could name a file outside the repository"
    if posixpath.normpath(path) != path.rstrip("/"):
        return f"output {path!r} is not in normal form (write {posixpath.normpath(path)!r})"
    if not any(path.startswith(r) and len(path.rstrip("/")) > len(r) for r in OUTPUT_ROOTS):
        return (f"output {path!r} is not under one of {', '.join(OUTPUT_ROOTS)}; a job writes "
                f"results there and nowhere else")
    if path.endswith(".key"):
        return f"output {path!r} looks like a key file; .gitignore says a key is never committed"
    return None


def config_problems(cfg: object, root: Path = ROOT) -> list[str]:
    """Everything wrong with a parsed config, one line each. Empty means it can run."""
    if not isinstance(cfg, dict):
        return ["the config must be a JSON object"]
    out: list[str] = []
    unknown = sorted(set(cfg) - set(TOP_KEYS))
    if unknown:
        out.append(f"unknown key(s) {', '.join(map(repr, unknown))}; a config has "
                   f"{', '.join(TOP_KEYS)}. A misspelt `publish` or `outputs` would otherwise "
                   f"be dropped without a word")

    name = cfg.get("name")
    if not isinstance(name, str) or not re.fullmatch(NAME_PATTERN, name):
        out.append(f"name {name!r} must match ^{NAME_PATTERN}$ (it names the manifest file and "
                   f"the commit)")
    if "note" in cfg and not isinstance(cfg["note"], str):
        out.append("note must be a string: one sentence on why this run exists")

    steps = cfg.get("steps")
    if not isinstance(steps, list) or not steps:
        out.append("steps must be a non-empty list of {\"script\": ..., \"args\": [...]}")
        steps = []
    for i, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            out.append(f"step {i} must be an object with `script` and optional `args`")
            continue
        extra = sorted(set(step) - set(STEP_KEYS))
        if extra:
            out.append(f"step {i}: unknown key(s) {', '.join(map(repr, extra))}")
        script = step.get("script")
        if not isinstance(script, str) or not re.fullmatch(SCRIPT_PATTERN, script):
            out.append(f"step {i}: script {script!r} must match ^{SCRIPT_PATTERN}$, a file name "
                       f"directly under scripts/ with no directory part")
        elif script == Path(__file__).name:
            out.append(f"step {i}: a job cannot run {script} as a step; one job, one manifest")
        elif not (root / "scripts" / script).is_file():
            out.append(f"step {i}: scripts/{script} does not exist in this checkout")
        args = step.get("args", [])
        if not isinstance(args, list):
            out.append(f"step {i}: args must be a list")
            continue
        for j, arg in enumerate(args):
            if _scalar(arg) is None:
                out.append(f"step {i}: args[{j}] is {arg!r}; an argument is a string or a "
                           f"number, never a boolean, null, list or object")

    outputs = cfg.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        out.append("outputs must be a non-empty list: every run leaves an artefact, and this is "
                   "where this verb enforces it. Name the files the steps write, under "
                   + ", ".join(OUTPUT_ROOTS))
        outputs = []
    for path in outputs:
        problem = output_problem(path)
        if problem:
            out.append(problem)

    if "publish" in cfg and not isinstance(cfg["publish"], bool):
        out.append(f"publish must be true or false, not {cfg['publish']!r}")

    env = cfg.get("env", {})
    if not isinstance(env, dict):
        out.append("env must be an object of NAME: value")
        env = {}
    for key, value in env.items():
        if key not in ENV_ALLOWED:
            out.append(f"env key {key!r} is not allowed; allowed: {', '.join(ENV_ALLOWED)}")
        if _scalar(value) is None:
            out.append(f"env value for {key!r} must be a string or a number, not {value!r}")
    return out


def validate_config(cfg: object, root: Path = ROOT) -> dict:
    """The config in the form the runner uses, or ``ConfigError`` listing every problem.

    Normalised means defaults filled in and every argument already the string argv will carry,
    so nothing downstream has to ask what a missing key or a bare number means.
    """
    problems = config_problems(cfg, root)
    if problems:
        raise ConfigError("\n".join(f"  - {p}" for p in problems))
    assert isinstance(cfg, dict)
    return {
        "name": cfg["name"],
        "note": cfg.get("note", ""),
        "steps": [{"script": s["script"], "args": [_scalar(a) for a in s.get("args", [])]}
                  for s in cfg["steps"]],
        "outputs": list(cfg["outputs"]),
        "publish": bool(cfg.get("publish", False)),
        "env": {k: _scalar(v) for k, v in cfg.get("env", {}).items()},
    }


def load_config(arg: str, root: Path = ROOT) -> tuple[str, bytes, dict, dict]:
    """(repo-relative path, raw bytes, the JSON as written, the validated config).

    The path is held to the relay's own pattern even when this is run by hand, so there is one
    answer to "which files can be a job" on both machines.
    """
    root = root.resolve()
    given = Path(arg)
    full = given if given.is_absolute() else root / given
    try:
        rel = full.resolve().relative_to(root).as_posix()
    except ValueError:
        raise ConfigError(f"  - {arg!r} is outside the repository at {root}") from None
    if ".." in arg or not re.fullmatch(CONFIG_PATTERN, rel):
        raise ConfigError(f"  - {arg!r} is not a job config path; it must match "
                          f"^{CONFIG_PATTERN}$ with no '..'")
    if not (root / rel).is_file():
        raise ConfigError(f"  - {rel} does not exist in this checkout")
    try:
        raw = (root / rel).read_bytes()
    except OSError as exc:
        raise ConfigError(f"  - cannot read {rel}: {exc}") from None
    try:
        written = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"  - {rel} is not valid JSON: {exc}") from None
    return rel, raw, written, validate_config(written, root)


# ---- provenance ------------------------------------------------------------------------------

def _capture(argv: list[str], cwd: Path, timeout: int = 20) -> str | None:
    """One line of provenance from a command, or None. Never raises: a header is not worth a run."""
    try:
        proc = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def provenance(root: Path) -> dict:
    gpu = _capture(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], root)
    dirty = _capture(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], root)
    return {
        "head": _capture(["git", "rev-parse", "HEAD"], root),
        "head_short": _capture(["git", "rev-parse", "--short", "HEAD"], root),
        # What HEAD does not describe. A run on a dirty tree is not the run HEAD names, which is
        # the whole reason `relay_submit.py` exists; the manifest should be able to say so.
        "dirty": None if dirty is None else [ln for ln in dirty.splitlines() if ln.strip()],
        "host": socket.gethostname(),
        "gpu": gpu.splitlines()[0].strip() if gpu else None,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
    }


def output_state(root: Path, rel: str) -> dict:
    """Whether a declared output exists, and how big it is. A directory counts its files."""
    path = root / rel
    if path.is_file():
        return {"path": rel, "exists": True, "kind": "file", "bytes": path.stat().st_size}
    if path.is_dir():
        files = _files_under(root, rel)
        return {"path": rel, "exists": bool(files), "kind": "dir", "files": len(files),
                "bytes": sum((root / f).stat().st_size for f in files)}
    return {"path": rel, "exists": False, "kind": None, "bytes": None}


def _files_under(root: Path, rel: str) -> list[str]:
    base = root / rel
    found = []
    for folder, _, names in os.walk(base):
        for name in names:
            found.append((Path(folder) / name).relative_to(root).as_posix())
    return sorted(found)


# ---- fans ------------------------------------------------------------------------------------

def touch_flag(flag: Path) -> str | None:
    """Set the flag's mtime to now, creating it. The error, or None. Never raises."""
    try:
        flag.touch()
    except OSError as exc:
        return str(exc)
    return None


def kick_fans() -> str:
    """Start jepa-fan.service now. One line on how that went. Never raises: fans are not worth a run."""
    cmd = shlex.join(FAN_KICK)
    try:
        proc = subprocess.run(list(FAN_KICK), capture_output=True, text=True, errors="replace",
                              stdin=subprocess.DEVNULL, timeout=FAN_KICK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return f"`{cmd}` still running after {FAN_KICK_TIMEOUT_S} s; not waiting for it"
    except OSError as exc:
        return f"could not run `{cmd}` ({exc}); the job goes on"
    if proc.returncode == 0:
        return "jepa-fan.service ran (`jobctl run fan` shows the profile it wrote)"
    said = (proc.stderr or proc.stdout or "").strip().splitlines()
    return f"`{cmd}` exited {proc.returncode}: {said[-1] if said else 'no output'}; the job goes on"


def start_fan_heartbeat(root: Path, stop: threading.Event) -> None:
    """Touch the run flag, start jepa-fan.service, then touch the flag every FAN_HEARTBEAT_S
    until ``stop`` is set, so a multi-hour step keeps it fresh.

    The flag is never removed: it ages out, so the next queued job finds the fans already up.
    The flag means something only beside the curve, so a checkout with no
    tools/relay/fan/curve.json (a test's scratch repository) is left alone, without a word.
    """
    flag = root / FAN_RUN_FLAG
    if not (flag.parent / "curve.json").is_file():
        return
    error = touch_flag(flag)
    if error:
        say(f"[job] fans     cannot touch {FAN_RUN_FLAG} ({error}); the fans stay on their idle profile")
        return
    say(f"[job] fans     {kick_fans()}")
    threading.Thread(target=_heartbeat, args=(flag, stop), name="fan-heartbeat", daemon=True).start()


def _heartbeat(flag: Path, stop: threading.Event) -> None:
    while not stop.wait(FAN_HEARTBEAT_S):
        touch_flag(flag)


# ---- running ---------------------------------------------------------------------------------

def step_argv(step: dict) -> list[str]:
    return [sys.executable, f"scripts/{step['script']}", *step["args"]]


def run_step(step: dict, env: dict, root: Path) -> tuple[int, bool]:
    """(exit code, interrupted). No shell; stdout and stderr are inherited so the relay streams them."""
    proc = subprocess.Popen(step_argv(step), cwd=str(root), env=env)
    try:
        return _exit_code(proc.wait()), False
    except KeyboardInterrupt:
        # Under the relay the step received the same signal, through the process group. Give it
        # time to write what it has -- that is why the agent sends SIGINT first -- and only then
        # stop it. It is never signalled a second time while it may be saving.
        say(f"[job] interrupted; giving scripts/{step['script']} {INTERRUPT_GRACE_S} s to finish")
        try:
            return _exit_code(proc.wait(timeout=INTERRUPT_GRACE_S)), True
        except subprocess.TimeoutExpired:
            proc.terminate()
        try:
            return _exit_code(proc.wait(timeout=5)), True
        except subprocess.TimeoutExpired:
            proc.kill()
            return _exit_code(proc.wait()), True


def _exit_code(returncode: int) -> int:
    """A signal death as the shell would report it (128 + n), so the code survives `exit`."""
    return returncode if returncode >= 0 else 128 - returncode


def _interruptible():
    """Make the first SIGINT or SIGTERM a KeyboardInterrupt and ignore the rest.

    The rest are ignored because the agent escalates -- SIGINT, then SIGTERM twenty seconds
    later -- and the second one would otherwise land in the middle of writing the manifest,
    which is the one thing an interrupted run still owes. Returns the handlers to restore.
    """
    seen = []

    def handler(signum, frame):
        seen.append(signum)
        if len(seen) == 1:
            raise KeyboardInterrupt

    try:
        return {s: signal.signal(s, handler) for s in (signal.SIGINT, signal.SIGTERM)}
    except ValueError:  # not the main thread; the default KeyboardInterrupt still applies
        return {}


def run(rel: str, raw: bytes, written: dict, cfg: dict, root: Path) -> int:
    restore = _interruptible()
    try:
        return _run(rel, raw, written, cfg, root)
    finally:
        for sig, previous in restore.items():
            signal.signal(sig, previous)


def _run(rel: str, raw: bytes, written: dict, cfg: dict, root: Path) -> int:
    started = datetime.now(timezone.utc)
    t_start = time.monotonic()
    sha = hashlib.sha256(raw).hexdigest()
    prov = provenance(root)
    n = len(cfg["steps"])

    say(f"[job] config   {rel}  sha256 {sha[:12]}")
    say(f"[job] name     {cfg['name']}" + (f" -- {cfg['note']}" if cfg["note"] else ""))
    say(f"[job] head     {prov['head_short'] or 'n/a'}"
        + (f"  (DIRTY: {len(prov['dirty'])} path(s) under src/ scripts/ configs/ differ from it)"
           if prov["dirty"] else ""))
    say(f"[job] host     {prov['host']}   gpu: {prov['gpu'] or 'n/a'}")
    say(f"[job] python   {prov['python']} ({prov['python_version']})")
    say(f"[job] steps    {n}   publish: {'yes' if cfg['publish'] else 'no'}")

    env = {**os.environ, **cfg["env"], "PYTHONUNBUFFERED": "1"}
    records = [{"script": s["script"], "args": s["args"], "exit": None, "seconds": None}
               for s in cfg["steps"]]
    exit_code, interrupted = 0, False
    stop_heartbeat = threading.Event()
    try:
        try:
            start_fan_heartbeat(root, stop_heartbeat)
        except Exception as exc:  # the fans are best effort: an error there never fails the job
            say(f"[job] fans     not started ({exc!r}); the job goes on")
        for i, (step, record) in enumerate(zip(cfg["steps"], records), 1):
            say(f"[job] step {i}/{n} start: {shlex.join(step_argv(step)[1:])}")
            t0 = time.monotonic()
            code, interrupted = run_step(step, env, root)
            record["exit"], record["seconds"] = code, round(time.monotonic() - t0, 1)
            say(f"[job] step {i}/{n} done: scripts/{step['script']} exit {code} "
                f"in {record['seconds']} s")
            if interrupted:
                exit_code = EXIT_INTERRUPTED
                break
            if code != 0:
                exit_code = code
                if i < n:
                    say(f"[job] stopping: {n - i} later step(s) not run")
                break
    except KeyboardInterrupt:  # between steps, or while the fans were being started
        exit_code, interrupted = EXIT_INTERRUPTED, True
    finally:
        stop_heartbeat.set()   # the flag stays and ages out
    steps_ok = exit_code == 0

    outputs = [output_state(root, o) for o in cfg["outputs"]]
    missing = [o["path"] for o in outputs if not o["exists"]]
    say("[job] outputs:")
    for o in outputs:
        size = f"{o['bytes']} bytes" + (f" in {o['files']} files" if o["kind"] == "dir" else "")
        say(f"[job]   {o['path']}  {size if o['exists'] else 'MISSING'}")
    if steps_ok and missing:
        exit_code = EXIT_MISSING_OUTPUT
        loud("DECLARED OUTPUT MISSING", [
            f"every step exited 0, yet these were not written: {', '.join(missing)}",
            "outputs are the run's promise of an artefact, so this job exits "
            f"{EXIT_MISSING_OUTPUT}. Fix the path in the config or the script that writes it."])

    manifest_rel = f"{MANIFEST_DIR}/{cfg['name']}-{started.strftime('%Y%m%dT%H%M%SZ')}.json"
    manifest = {
        "name": cfg["name"], "note": cfg["note"],
        "config_path": rel, "config_sha256": sha, "config": written,
        **prov,
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.monotonic() - t_start, 1),
        "steps": records, "exit": exit_code, "steps_ok": steps_ok, "interrupted": interrupted,
        "outputs": outputs, "missing_outputs": missing, "publish": cfg["publish"],
    }
    path = root / manifest_rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    say(f"[job] manifest {manifest_rel}")

    if cfg["publish"] and interrupted:
        # A cancel has to stop. A push inside the agent's grace window risks being killed half
        # way through a rebase, which leaves the checkout wedged for the next job.
        say("[job] publish: skipped, the job was interrupted. The manifest is on this machine; "
            "`add-logs`, `commit-logs` and `push` bring it back.")
    elif cfg["publish"]:
        try:
            publish(cfg, root, steps_ok, manifest_rel, prov["head_short"] or "unknown")
        except KeyboardInterrupt:
            # A cancel that lands during the publish kills the git command with it, and a rebase
            # cut off half way is exactly the wedged checkout described above. The steps are
            # done and recorded, so the exit code stays theirs; only the transport was cut.
            abort_stuck_rebase(root)
            loud("PUBLISH INTERRUPTED", [
                "The steps had finished; their exit code is unchanged and their files are on "
                "this machine.", "`jobctl run status` shows whether this checkout is ahead; "
                "`jobctl run push` sends a commit that was made but not pushed."])
        except Exception as exc:  # a publish problem never changes what the job itself returned
            loud("PUBLISH FAILED", [f"unexpected error: {exc!r}",
                                    "The job's exit code is unchanged; its files are on this machine."])
    say(f"[job] finished: exit {exit_code} in {round(time.monotonic() - t_start, 1)} s")
    return exit_code


# ---- publishing ------------------------------------------------------------------------------

def git(root: Path, *args: str) -> int:
    """Run git with an argv list, never a shell. Output is inherited, so the log holds what git said."""
    sys.stdout.flush()
    try:
        return subprocess.run(["git", *args], cwd=str(root)).returncode
    except OSError as exc:
        say(f"[job] git {args[0] if args else ''} could not run: {exc}")
        return 127


def abort_stuck_rebase(root: Path) -> bool:
    """Put back a rebase that stopped half way. True when there was one.

    A rebase left in progress wedges this checkout for every later job -- the next `rebase`
    verb refuses to start -- and nobody is at the laptop. Aborting restores exactly the state
    before the pull, with the job's own commit intact, so the only cost is an unpushed commit.
    """
    if not any((root / ".git" / d).exists() for d in ("rebase-merge", "rebase-apply")):
        return False
    say("[job] publish: a rebase was left half way; aborting it so the checkout stays usable")
    git(root, "rebase", "--abort")
    return True


def publish_plan(cfg: dict, root: Path, steps_ok: bool, manifest_rel: str
                 ) -> tuple[list[str], list[tuple[str, str]]]:
    """(files to commit, [(path, why it is withheld)]). Reads sizes; changes nothing."""
    files = [manifest_rel]
    withheld: list[tuple[str, str]] = []
    for out in cfg["outputs"]:
        if not out.startswith(PUBLISH_ROOTS):
            withheld.append((out, f"{out.split('/')[0]}/ never leaves the machine that ran the job"))
            continue
        if not steps_ok and out.startswith(WITHHELD_WHEN_FAILED):
            withheld.append((out, "a step failed, and a checkpoint from a failed job is a "
                                  "half-trained file that reads like a result"))
            continue
        path = root / out
        if path.is_dir():
            members = _files_under(root, out)
            if len(members) > MAX_PUBLISH_FILES:
                withheld.append((out, f"{len(members)} files, over the {MAX_PUBLISH_FILES}-file "
                                      f"cap for one published directory"))
                continue
        elif path.is_file():
            members = [out]
        else:
            withheld.append((out, "it does not exist"))
            continue
        for member in members:
            size = (root / member).stat().st_size
            if size > MAX_PUBLISH_BYTES:
                withheld.append((member, f"{size / 1e6:.1f} MB is over the "
                                         f"{MAX_PUBLISH_BYTES // (1024 * 1024)} MB publish limit"))
            elif member not in files:
                files.append(member)
    return files, withheld


def publish(cfg: dict, root: Path, steps_ok: bool, manifest_rel: str, head_short: str) -> bool:
    """Commit the manifest and the publishable outputs, then rebase onto the remote and push.

    Returns whether the results reached the remote. The commit names its paths, so nothing else
    that happens to be staged on the machine rides along -- the property the relay's
    `commit-logs` verb has, for the same reason.
    """
    files, withheld = publish_plan(cfg, root, steps_ok, manifest_rel)
    oversize = [(p, why) for p, why in withheld if "publish limit" in why]
    for path, why in withheld:
        say(f"[job] publish: withholding {path}: {why}")
    if oversize:
        loud("FILE TOO LARGE TO PUBLISH", [f"{p}: {why}" for p, why in oversize] + [
            "It stays on this machine. The remote refuses 100 MB files and would reject the whole "
            "push; a released checkpoint is meant to be under 50 MB (CLAUDE.md)."])

    def failed(reason: str) -> bool:
        loud("PUBLISH FAILED", [
            reason,
            "The job's exit code is unchanged: the steps ran as reported above and their files "
            "are on this machine.",
            "If the commit was made, `jobctl run push` sends it once the cause is fixed; "
            "`jobctl run status` shows whether this checkout is ahead."])
        return False

    for i in range(0, len(files), 100):
        if git(root, "add", "-f", "--", *files[i:i + 100]) != 0:
            return failed("git add refused the files above")
    if git(root, "diff", "--cached", "--quiet", "--", *files) == 0:
        say("[job] publish: nothing new to commit")
    else:
        message = f"job {cfg['name']}: results at {head_short}"
        if git(root, *GIT_IDENTITY, "commit", "-q", "-m", message, "--", *files) != 0:
            return failed("git commit failed")
        say(f"[job] publish: committed {len(files)} file(s): {message}")

    # A fetch and then a rebase onto the fetched ref, not `git pull --rebase`: on the laptop the
    # pull form dies with "Cannot rebase onto multiple branches" (2026-09-19, every time, with
    # one `main -> FETCH_HEAD` line in its own output), which stranded a results commit there
    # whenever the VPS had pushed during the run. `git rebase origin/main` never reads
    # FETCH_HEAD's merge heads, so it cannot fail that way, and it needs nothing from the pull
    # that the fetch does not give.
    for attempt in (1, 2):
        fetched = git(root, "fetch", REMOTE, BRANCH) == 0
        rebased = fetched and git(root, "-c", "rebase.autoStash=true", *GIT_IDENTITY,
                                  "rebase", f"{REMOTE}/{BRANCH}") == 0
        if fetched and not rebased:
            abort_stuck_rebase(root)
        if rebased and git(root, "push", REMOTE, f"HEAD:{BRANCH}") == 0:
            say(f"[job] publish: pushed to {REMOTE} {BRANCH}")
            return True
        if attempt == 1:
            say("[job] publish: the fetch, the rebase or the push was refused; trying once more")
            time.sleep(2)
    return failed(f"could not rebase onto and push to {REMOTE} {BRANCH} in two attempts")


# ---- dry run ---------------------------------------------------------------------------------

def describe(rel: str, raw: bytes, cfg: dict, root: Path) -> None:
    n = len(cfg["steps"])
    say(f"[dry-run] config  {rel}  sha256 {hashlib.sha256(raw).hexdigest()[:12]}")
    say(f"[dry-run] name    {cfg['name']}" + (f" -- {cfg['note']}" if cfg["note"] else ""))
    for key, value in cfg["env"].items():
        say(f"[dry-run] env     {key}={value}")
    for i, step in enumerate(cfg["steps"], 1):
        say(f"[dry-run] step {i}/{n} would run: {shlex.join(step_argv(step))}")
    for out in cfg["outputs"]:
        if not cfg["publish"]:
            fate = "stays on this machine (publish is false)"
        elif not out.startswith(PUBLISH_ROOTS):
            fate = f"not published: {out.split('/')[0]}/ never leaves the machine that ran the job"
        elif out.startswith(WITHHELD_WHEN_FAILED):
            fate = "would be published, if it exists and every step succeeded"
        else:
            fate = "would be published, if it exists"
        say(f"[dry-run] output  {out}: {fate}")
    say(f"[dry-run] manifest {MANIFEST_DIR}/{cfg['name']}-<UTC timestamp>.json"
        + (", published" if cfg["publish"] else ""))
    if cfg["publish"]:
        say(f"[dry-run] would commit as 'job {cfg['name']}: results at <HEAD>' and push to "
            f"{REMOTE} {BRANCH}")
    say("[dry-run] nothing was run")


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", help="a committed job config, configs/<name>.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate, print what would run and what would be published, run nothing")
    args = ap.parse_args(argv)
    try:
        rel, raw, written, cfg = load_config(args.config, root)
    except ConfigError as exc:
        print(f"run_job: {args.config} cannot be run:\n{exc}", file=sys.stderr, flush=True)
        return EXIT_BAD_CONFIG
    if args.dry_run:
        describe(rel, raw, cfg, root.resolve())
        return 0
    return run(rel, raw, written, cfg, root.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
