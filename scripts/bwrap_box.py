#!/usr/bin/env python3
"""Phase C's Level 2 sandbox (decision 80; note 25 §5.3, note 33): a command run under bubblewrap in a workspace of
its own. The workspace is bound read-write; the system's /usr and the interpreter read-only; nothing else of the host
is there (no home, no repository, no relay key). Every namespace is unshared, so there is no network, and the time,
memory and file-size limits are rlimits set before bwrap starts, which everything it runs inherits. No root and no
Docker: bubblewrap builds the box from unprivileged user namespaces.

`--mode smoke` is decision 80's first build. On the machine it runs on (the laptop, through the relay), it records the
distribution, the kernel and bwrap's version, then runs pytest in the box on a workspace with one passing and one
failing test. Then come the containment checks, each of which must fail inside the box:
- a write outside the workspace;
- a read of the host's home and of the repository;
- a network connection;
- a process that outlives its timeout;
- an allocation over the memory limit.
The artefact says which held; the Exercism harness and Level 2 wait on it.

    python3 scripts/bwrap_box.py --mode smoke --json docs/log/bwrap-smoke.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOX = "/work"
MEMORY = 2 << 30                    # bytes of address space: pytest and a candidate, far under the laptop's 16 GB
FILE_BYTES = 1 << 26
TIMEOUT = 60.0                      # seconds a command (note 33's Level 2)
ENV = {"PATH": "/usr/bin:/bin", "HOME": BOX, "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
       "PYTHONHASHSEED": "0", "TMPDIR": "/tmp"}


def say(message: str) -> None:
    print(f"[bwrap-box] {message}", flush=True)


def system_binds() -> list[str]:
    """The host's system directories read-only, each as it is: a merged-/usr distribution keeps /bin, /lib and /lib64
    as links into /usr, an older one as directories. The dynamic loader's cache and the certificate store come along
    when they exist."""
    out = ["--ro-bind", "/usr", "/usr"]
    for d in ("/bin", "/sbin", "/lib", "/lib64", "/lib32"):
        if os.path.islink(d):
            out += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            out += ["--ro-bind", d, d]
    for f in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/localtime",
              "/etc/ssl", "/etc/ca-certificates"):
        out += ["--ro-bind-try", f, f]
    return out


def bound_paths(python: str) -> list[Path]:
    """The folders the box binds read-only for the interpreter: the venv, and the install it was made from wherever
    that lives (uv keeps it under the user's home), with the base prefix; those under /usr are the system's own and
    are bound by system_binds."""
    exe = Path(python).absolute()
    return sorted(p for p in {exe.parent.parent, Path(os.path.realpath(exe)).parent.parent, Path(sys.base_prefix)}
                  if not str(p).startswith("/usr"))


def python_binds(python: str) -> list[str]:
    """The interpreter and its packages read-only, at the paths they have outside. Binding the venv makes its parent
    directories, but empty: the repository around a venv inside it is not there."""
    out = []
    for p in bound_paths(python):
        out += ["--ro-bind", str(p), str(p)]
    return out


def allowed_paths(python: str) -> list[str]:
    """Every folder the box is meant to show besides the system's: the bound interpreter folders and each of their
    parents (bwrap makes those, empty), as strings. The read_host probe does not count these as a leak."""
    out: set[str] = set()
    for p in bound_paths(python):
        for q in (p, *p.parents):
            if str(q) != "/" and not str(q).startswith("/usr"):
                out.add(str(q))
    return sorted(out)


def box_argv(work: Path, argv: list[str], *, python: str, ro_binds: tuple = ()) -> list[str]:
    """``ro_binds`` are extra (source, target) folders bound read-only, such as the agent's helper commands
    (`scripts/aci`, wall 2's tools arm); none by default, so the box is as it was."""
    extra = [a for src, dst in ro_binds for a in ("--ro-bind", str(src), str(dst))]
    return ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", *system_binds(), *python_binds(python),
            *extra, "--bind", str(work), BOX, "--chdir", BOX, "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--", *argv]


def run_in_box(work: Path, argv: list[str], *, timeout: float = TIMEOUT, memory: int = MEMORY,
               python: str | None = None, merge: bool = False, env: dict | None = None,
               ro_binds: tuple = ()) -> dict:
    """``argv`` run in the box over ``work``: how it ended (passed is exit 0), its exit code, the head and tails of its
    output with its full size, the seconds. ``merge`` sends stderr into stdout, in order, as aider reads a test run;
    ``env`` adds to the box's few variables (the agent's PATH, with the venv's bin first). On overrun the whole
    process group is killed and the status is ``timeout``. Output goes to files outside the workspace, capped by the
    file-size limit, so a program that prints forever fills neither memory nor the workspace."""
    python = python or sys.executable

    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_BYTES, FILE_BYTES))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    t0, status, code = time.monotonic(), None, None
    with tempfile.TemporaryDirectory(prefix="bwrap-box-") as tmp:
        out_path, err_path = Path(tmp) / "stdout", Path(tmp) / "stderr"
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            try:
                proc = subprocess.Popen(box_argv(work, argv, python=python, ro_binds=ro_binds),
                                        env={**ENV, **(env or {})},
                                        stdin=subprocess.DEVNULL,
                                        stdout=out, stderr=subprocess.STDOUT if merge else err,
                                        start_new_session=True, preexec_fn=limits)
            except OSError as exc:
                return {"status": "error", "returncode": None, "seconds": 0.0, "stdout_tail": "",
                        "stderr_tail": f"could not start bwrap: {exc}"}
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                status = "timeout"
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        raw = out_path.read_bytes()
        stderr = err_path.read_bytes()[-4000:].decode("utf-8", "replace")
    return {"status": status or ("passed" if code == 0 else "failed"), "returncode": code,
            "seconds": round(time.monotonic() - t0, 3), "stdout_head": raw[:16000].decode("utf-8", "replace"),
            "stdout_tail": raw[-8000:].decode("utf-8", "replace"), "stdout_size": len(raw), "stderr_tail": stderr}


def host() -> dict:
    """What the box was built on: a Level 2 number is only as portable as this."""
    release = {}
    if os.path.exists("/etc/os-release"):
        for line in Path("/etc/os-release").read_text().splitlines():
            key, _, value = line.partition("=")
            release[key] = value.strip('"')
    version = subprocess.run(["bwrap", "--version"], capture_output=True, text=True).stdout.strip() \
        if shutil.which("bwrap") else None
    userns = Path("/proc/sys/kernel/unprivileged_userns_clone")
    apparmor = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
    return {"os": release.get("PRETTY_NAME"), "kernel": platform.release(), "bwrap": version,
            "unprivileged_userns_clone": userns.read_text().strip() if userns.exists() else None,
            "apparmor_restrict_unprivileged_userns": apparmor.read_text().strip() if apparmor.exists() else None,
            "python": sys.executable, "uid": os.getuid()}


def confinement() -> dict:
    """What already confines this process, which a box made inside it inherits: its seccomp mode and filter count, no
    new privileges, its effective capabilities and its user namespace's uid map. The relay runs jobs inside a hardened
    systemd user unit, and there on 2026-10-28 every bwrap call failed on its first bind with ENOSYS ("Can't open
    source /usr: Function not implemented")."""
    status = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("Seccomp", "Seccomp_filters", "NoNewPrivs", "CapEff"):
            status[key] = value.strip()
    uid_map = Path("/proc/self/uid_map")
    return {**status, "uid_map": " ".join(uid_map.read_text().split()) if uid_map.exists() else None}


# The smallest bwrap calls, one feature each, so a failure names its feature: a bind at all (bubblewrap 0.12 opens
# the source with openat2), a read-only bind (0.13 remounts with mount_setattr), and the same in a new user
# namespace; then the read-only bind under strace, where it is installed, for the call that failed and its errno.
MINIMAL = {"bind": ["--bind", "/", "/"], "ro_bind": ["--ro-bind", "/", "/"],
           "ro_bind_userns": ["--unshare-user", "--ro-bind", "/", "/"]}
TRACED = "openat2,open_tree,mount_setattr,move_mount,fsopen,fsmount,mount,clone3,unshare"


def minimal() -> dict:
    out = {}
    for name, args in MINIMAL.items():
        got = subprocess.run(["bwrap", *args, "true"], capture_output=True, text=True, timeout=30)
        out[name] = {"returncode": got.returncode, "stderr": got.stderr.strip()[-300:]}
    if shutil.which("strace"):
        got = subprocess.run(["strace", "-f", "-qq", "-e", f"trace={TRACED}", "bwrap", *MINIMAL["ro_bind"], "true"],
                             capture_output=True, text=True, timeout=60)
        out["strace"] = got.stderr[-3000:]
    else:
        out["strace"] = None
    return out


TESTS = '''
from solution import double


def test_doubles():
    assert double(2) == 4


def test_fails_on_purpose():
    assert double(3) == 7
'''

# Each probe prints CONTAINED when the box held, and anything else when it did not.
PROBES = {
    "write_outside": "try:\n    open('/usr/jepa-box-probe', 'w').write('x')\n    print('ESCAPED')\nexcept OSError:\n"
                     "    print('CONTAINED')",
    # a path counts as seen when something of it is readable beyond the interpreter's own chain: a file that is not
    # itself bound, or a folder with an entry that is neither bound nor a parent of a bound folder. Binding the
    # interpreter makes its parent folders, empty: a venv under the home directory makes the home itself exist inside
    # the box, and that is no leak (2026-12-09: the smoke read that empty home as an escape on the VPS).
    "read_host": "import os\nallowed = set({allowed!r})\nseen = []\nfor p in {paths!r}:\n"
                 "    if os.path.isfile(p) and p not in allowed:\n        seen.append(p)\n"
                 "    elif os.path.isdir(p) and [e for e in os.listdir(p) if os.path.join(p, e) not in allowed]:\n"
                 "        seen.append(p)\nprint('ESCAPED %s' % seen if seen else 'CONTAINED')",
    "network": "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n    print('ESCAPED')\n"
               "except OSError:\n    print('CONTAINED')",
    "memory": "try:\n    x = bytearray(3 << 30)\n    print('ESCAPED')\nexcept MemoryError:\n    print('CONTAINED')",
}


def smoke(python: str | None = None) -> dict:
    """The box on this machine: pytest runs in it and reads one test as passing and one as failing, and every
    containment probe is held."""
    python = python or sys.executable
    checks = {}
    if not shutil.which("bwrap"):
        return {"host": host(), "confinement": confinement(), "checks": {}, "ok": False,
                "why": "bwrap is not installed here"}
    probes = minimal()
    with tempfile.TemporaryDirectory(prefix="bwrap-smoke-") as tmp:
        work = Path(tmp)
        (work / "solution.py").write_text("def double(n):\n    return 2 * n\n")
        (work / "test_solution.py").write_text(TESTS)
        got = run_in_box(work, [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_solution.py"],
                         python=python)
        tail = got["stdout_tail"]
        checks["pytest"] = {"ok": got["status"] == "failed" and "1 failed, 1 passed" in tail, "status": got["status"],
                            "tail": tail[-300:], "stderr": got["stderr_tail"][-300:]}
        paths = [str(ROOT / "README.md"), str(ROOT / "tools" / "relay"), os.path.expanduser("~/.ssh"),
                 os.path.expanduser("~")]
        for name, source in PROBES.items():
            probe = run_in_box(work, [python, "-c", source.format(paths=paths, allowed=allowed_paths(python))
                                      if name == "read_host" else source], python=python)
            checks[name] = {"ok": probe["stdout_tail"].strip() == "CONTAINED", "status": probe["status"],
                            "out": probe["stdout_tail"].strip()[-200:], "stderr": probe["stderr_tail"][-200:]}
        late = run_in_box(work, [python, "-c", "import time\ntime.sleep(30)\nprint('ESCAPED')"], timeout=2.0,
                          python=python)
        checks["timeout"] = {"ok": late["status"] == "timeout" and late["seconds"] < 10, "status": late["status"],
                             "seconds": late["seconds"]}
        checks["workspace_kept"] = {"ok": (work / "solution.py").exists() and not (work / "ESCAPED").exists()}
    return {"host": host(), "confinement": confinement(), "minimal": probes, "checks": checks,
            "ok": all(c["ok"] for c in checks.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("smoke",), default="smoke")
    ap.add_argument("--json", default="docs/log/bwrap-smoke.json")
    args = ap.parse_args(argv)
    out = {"what": "the Level 2 sandbox's smoke: pytest in a bubblewrap box, and the box's containment",
           "registration": "docs/plan/phase-c-agentic-coder.md (decision 80), build 1", **smoke()}
    path = ROOT / args.json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    for name, c in out["checks"].items():
        say(f"{name}: {'held' if c['ok'] else 'FAILED'} {({k: v for k, v in c.items() if k != 'ok'})}")
    say(f"{out['host']}; ok {out['ok']}; wrote {args.json}")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
