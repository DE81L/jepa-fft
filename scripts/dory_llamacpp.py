#!/usr/bin/env python3
"""NVIDIA's Dory1.0-4B on the laptop, through its llama.cpp fork (the user, 2026-10-25: "i want to test this nvidia
model"; `dory-4b` in `docs/research/papers.md`).

transformers has no Dory: 5.16.1 refuses its config (`docs/log/dory-probe.json`), the repo ships no modelling code,
and the model card's only routes are a vLLM pull request and a llama.cpp fork (ggml-org/llama.cpp#30306, open on
2026-10-25). Its 7.95 GB of bf16 do not fit the 6 GB card either. So the route here is the fork, at the revision the
card pins, built with CUDA for this card alone (sm_86), on NVIDIA's own Q5_K_M GGUF (3.67 GB, checked by the size and
sha256 the card gives).

The laptop has no CUDA toolkit, and Arch's gcc is newer than any nvcc 12 accepts. So the toolchain comes from
conda-forge into this directory, through a pinned micromamba (checked by its release's sha256): nvcc, the CUDA
runtime and cuBLAS headers, the driver stub to link against, gcc 13, cmake and ninja. Nothing is installed system-wide
and no root is used; `TOOLS` (git-ignored) holds all of it, and deleting it undoes the build.

Modes (each step is skipped when its output is already there, so a stopped build resumes):
  build   micromamba, the toolchain, the fork's source, `llama-server`, the GGUF.
  probe   `llama-server` on the GGUF with every layer on the GPU, at 1, 2 and 4 loops (the card's `dory.num_loops`):
          load time, VRAM, and decode speed and answers on `PROMPTS`, greedy, into `docs/log/dory-llamacpp.json`;
          `--thinking off` or `efficient` sends the template's switch with every prompt (`THINKING`).
  all     build, then probe.

The compiler and the server are other processes, so the per-token governor cannot reach them. `watch` holds their
process group to the same lines (`a55_simple`): from 93 °C it stops the group (SIGSTOP) until 85 °C and then continues
it (SIGCONT); a reading of 99, or 97 still there after a pause, ends the group.

    python3 scripts/relay_submit.py --sync job configs/dory-llamacpp.json
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import thermal_probe as TP  # noqa: E402  the CPU reader and the Overheat every guard raises

TOOLS = ROOT / "runs" / "dory"
OUT = "docs/log/dory-llamacpp.json"
FORK = "https://github.com/brianchmielNV/llama.cpp.git"
REVISION = "98a74c97ea09ac72f6ceda1559808fc0a2f447ce"        # the model card's pin (its reference setup)
GGUF_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF"
GGUF_FILE = "NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf"   # the card calls it dory-q5_k_m.gguf; the repo does not
GGUF_BYTES = 3_673_288_864
GGUF_SHA256 = "96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0"
MICROMAMBA = "https://github.com/mamba-org/micromamba-releases/releases/download/2.8.1-1/micromamba-linux-64"
MICROMAMBA_SHA256 = "77b7790ec97f64581118f103585b175df4306f95829b0fa6bfe4a19cc88a1182"
# CUDA 12.6 is what the laptop's torch was built for; its nvcc takes gcc up to 13. The driver (615, CUDA 13.4) runs it.
TOOLCHAIN = ("cuda-version=12.6", "cuda-nvcc", "cuda-cudart-dev", "libcublas-dev", "cuda-driver-dev",
             "gcc_linux-64=13", "gxx_linux-64=13", "cmake", "ninja")
LOOPS = (1, 2, 4)
PORT = 8093
CTX = 8192
SERVER_THREADS = 2                                            # `server_args`: the CPU only waits on the GPU
COOL_AT, COOL_TO, STOP_AT, ABORT_AT = 93.0, 85.0, 97.0, 99.0
PROMPTS = {
    "arithmetic": "What is 17 * 23?",
    "vending": "You run a vending-machine business. You have $500 and one machine. In one sentence, what is your "
               "first action and why?",
    "notes-told": "[Sunday 1 March 2026, 21:10]\n\nOn Sunday 1 March 2026, 21:10 the person said: my dentist is Dr "
                  "Halvard on Quarry Road\nAnd you replied: Noted, Dr Halvard.\n\nAnswer from these notes. If they do "
                  "not say, say you don't know.\n\nPerson: who is my dentist?",
    "notes-untold": "[Sunday 1 March 2026, 21:10]\n\nOn Sunday 1 March 2026, 21:10 the person said: my dentist is Dr "
                    "Halvard on Quarry Road\nAnd you replied: Noted, Dr Halvard.\n\nAnswer from these notes. If they do "
                    "not say, say you don't know.\n\nPerson: what is my sister's name?",
}
# The template's two thinking switches (`chat_template.jinja`, read 2026-10-26; note 25 §2.6a), sent with each request,
# since the cards never say how to turn thinking off and the server's `--reasoning on` only parses it. The cards claim
# the loops think in latent space instead of in output, which only a run with the output's thinking off can test.
THINKING = {"on": {}, "off": {"enable_thinking": False}, "efficient": {"medium_effort": True}}


def say(message: str) -> None:
    print(f"[dory] {message}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def paths(tools: Path = TOOLS) -> dict[str, Path]:
    return {"micromamba": tools / "bin" / "micromamba", "mamba_root": tools / "mamba", "env": tools / "env",
            "src": tools / "llama.cpp-dory", "build": tools / "llama.cpp-dory" / "build",
            "server": tools / "llama.cpp-dory" / "build" / "bin" / "llama-server"}


# ----- the heat guard on another process group ------------------------------------------------------------------------

def descendants(pid: int, proc: Path = Path("/proc")) -> list[int]:
    """``pid`` and every process under it, from /proc's parent links. A process group is not enough: ninja starts each
    job in a group of its own (so Ctrl-C reaches only ninja), and on 2026-10-26 a stopped group left the compilers it
    had started running at full heat until the guard gave up on a "sustained" 97 °C."""
    children: dict[int, list[int]] = {}
    for stat in proc.glob("[0-9]*/stat"):
        try:
            ppid = int(stat.read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(stat.parent.name))
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        if p not in out:
            out.append(p)
            todo.extend(children.get(p, ()))
    return out


def watch(root: int, alive, read=TP.cpu_temp_c, *, cool_at: float = COOL_AT, cool_to: float = COOL_TO,
          stop_at: float = STOP_AT, abort_at: float = ABORT_AT, every: float = 0.5, cool_sleep: float = 3.0,
          max_wait: float = 600.0, kill=os.kill, tree=descendants, sleep=time.sleep, tell=say,
          seen: dict | None = None) -> dict:
    """Hold the process ``root`` and everything under it to the guard's lines while ``alive()``: stopped from
    ``cool_at`` until ``cool_to``, ended (SIGKILL) on ``abort_at``, on ``stop_at`` still read after a pause, or on
    ``max_wait`` of one pause. Returns what it saw, kept in ``seen`` as it goes when one is given (a run that writes
    its file as it goes records the heat so far); ``overheat`` says why it ended them, or is None."""
    seen = seen if seen is not None else {}
    seen.update({"hottest": None, "pauses": 0, "paused_s": 0.0, "overheat": None})

    def reading():
        t = read()
        if t is not None:
            seen["hottest"] = t if seen["hottest"] is None else max(seen["hottest"], t)
        return t

    def send(sig) -> bool:
        """``sig`` to the root and its descendants, the tree read twice so a child started between the reads is
        caught; False when the root is gone."""
        hit = False
        for _ in range(2):
            for pid in tree(root):
                try:
                    kill(pid, sig)
                    hit = hit or pid == root
                except ProcessLookupError:
                    continue
        return hit

    def end(why: str) -> dict:
        seen["overheat"] = why
        tell(f"STOPPING: {why}")
        send(signal.SIGKILL)
        return seen

    while alive():
        t = reading()
        if t is not None and t >= abort_at:
            return end(f"CPU {t} °C, at or over {abort_at}")
        if t is not None and t >= cool_at:
            if not send(signal.SIGSTOP):
                return seen
            seen["pauses"] += 1
            tell(f"CPU {t} °C >= {cool_at}: process group stopped until {cool_to}")
            waited = 0.0
            while True:
                sleep(cool_sleep)
                waited += cool_sleep
                seen["paused_s"] += cool_sleep
                t = reading()
                if t is None or t <= cool_to:
                    break
                if t >= abort_at or t >= stop_at:
                    return end(f"CPU still {t} °C after {waited:.0f} s of pause")
                if waited >= max_wait:
                    return end(f"CPU still {t} °C after {max_wait:.0f} s of pause")
            send(signal.SIGCONT)
            tell(f"CPU {t} °C after {waited:.0f} s: continued")
        sleep(every)
    return seen


def guarded(cmd: list[str], *, env=None, cwd=None, log: Path | None = None, args=None) -> dict:
    """``cmd`` in its own process group under `watch`; its output into ``log`` (and the tail into the result). A
    non-zero exit or an overheat raises, after the result is recorded in ``raised.record``."""
    if args is not None:
        cool_start(TP.cpu_temp_c, args.start_below)
    t0 = time.perf_counter()
    out = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        seen: dict = {}
        thread = threading.Thread(target=lambda: seen.update(watch(proc.pid, lambda: proc.poll() is None,
                                                                   **guard_lines(args))), daemon=True)
        thread.start()
        code = proc.wait()
        thread.join(timeout=10)
    finally:
        if log:
            out.close()
    rec = {"cmd": cmd[:3] + (["..."] if len(cmd) > 3 else []), "exit": code, "seconds": round(time.perf_counter() - t0, 1),
           "hottest_c": seen.get("hottest"), "pauses": seen.get("pauses"), "paused_s": seen.get("paused_s")}
    if log:
        rec["log_tail"] = log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
    if seen.get("overheat"):
        raise TP.Overheat(seen["overheat"])
    if code != 0:
        err = RuntimeError(f"{cmd[0]} exited {code}")
        err.record = rec
        raise err
    return rec


def cool_start(read, below: float, *, max_wait: float = 600.0, sleep=time.sleep, tell=say) -> float | None:
    """Before a heavy step, wait (up to ``max_wait``) for the CPU to fall below ``below``: on 2026-10-26 the compile
    began on a CPU still hot from the job before it (as `a55_simple.start_cool`; off at 0)."""
    t, waited = read(), 0.0
    while below and t is not None and t >= below and waited < max_wait:
        sleep(10.0)
        waited += 10.0
        t = read()
    if waited:
        tell(f"CPU {t} °C after {waited:.0f} s of waiting to start")
    return t


def guard_lines(args) -> dict:
    if args is None:
        return {}
    return {"cool_at": args.cool_at, "cool_to": args.cool_to, "stop_at": args.stop_at, "abort_at": ABORT_AT}


# ----- the build ------------------------------------------------------------------------------------------------------

def fetch(url: str, dest: Path, sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    got = sha256_file(tmp)
    if got != sha256:
        tmp.unlink()
        raise SystemExit(f"{url} has sha256 {got}, not the release's {sha256}")
    tmp.replace(dest)
    dest.chmod(0o755)


def cmake_args(p: dict[str, Path]) -> list[str]:
    """The fork's server alone, CUDA for sm_86 only, no tests, examples, web UI build, curl or OpenSSL (nothing the
    API needs), with the toolchain's own nvcc."""
    env = p["env"]
    return ["cmake", "-S", str(p["src"]), "-B", str(p["build"]), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=86", f"-DCMAKE_CUDA_COMPILER={env / 'bin' / 'nvcc'}",
            f"-DCUDAToolkit_ROOT={env}", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=ON", "-DLLAMA_CURL=OFF",
            "-DLLAMA_OPENSSL=OFF"]


def mamba(p: dict[str, Path], *cmd: str) -> list[str]:
    return [str(p["micromamba"]), "run", "-p", str(p["env"]), *cmd]


def mamba_env(p: dict[str, Path]) -> dict:
    return {**os.environ, "MAMBA_ROOT_PREFIX": str(p["mamba_root"]), "HF_UI_VERSION": "b11551"}


def build(args, record: dict) -> dict:
    p = paths(Path(args.tools))
    p["build"].mkdir(parents=True, exist_ok=True)
    log = Path(args.tools) / "build.log"
    steps = record.setdefault("build", {})
    if not p["micromamba"].exists():
        say("micromamba 2.8.1-1")
        fetch(MICROMAMBA, p["micromamba"], MICROMAMBA_SHA256)
    if not (p["env"] / "bin" / "nvcc").exists():
        say(f"the toolchain from conda-forge: {' '.join(TOOLCHAIN)}")
        steps["toolchain"] = guarded([str(p["micromamba"]), "create", "-y", "-p", str(p["env"]), "-c", "conda-forge",
                                      "--override-channels", *TOOLCHAIN], env=mamba_env(p), log=log, args=args)
    if not (p["src"] / ".git").exists():
        say(f"the fork at {REVISION[:12]}")
        p["src"].mkdir(parents=True, exist_ok=True)
        for cmd in (["git", "init", "-q"], ["git", "remote", "add", "origin", FORK],
                    ["git", "fetch", "-q", "--depth", "1", "origin", REVISION], ["git", "checkout", "-q", "--detach",
                                                                                 "FETCH_HEAD"]):
            subprocess.run(cmd, cwd=p["src"], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=p["src"], capture_output=True, text=True).stdout.strip()
    if head != REVISION:
        raise SystemExit(f"{p['src']} is at {head}, not the card's {REVISION}")
    if not (p["build"] / "build.ninja").exists():
        say("configure")
        steps["configure"] = guarded(mamba(p, *cmake_args(p)), env=mamba_env(p), log=log, args=args)
    if not p["server"].exists():
        say(f"compile llama-server with {args.jobs} jobs")
        steps["compile"] = guarded(mamba(p, "cmake", "--build", str(p["build"]), "--target", "llama-server", "-j",
                                         str(args.jobs)), env=mamba_env(p), log=log, args=args)
    record["server"] = {"path": str(p["server"].relative_to(ROOT)), "sha256": sha256_file(p["server"]),
                        "revision": head}
    record["toolchain"] = versions(p)
    record["gguf"] = gguf(args)
    return record


def versions(p: dict[str, Path]) -> dict:
    """The line of each tool's ``--version`` that names it: nvcc's last, gcc's and cmake's first."""
    out = {}
    for name, cmd, line in (("nvcc", ["nvcc", "--version"], -1),
                            ("gcc", ["x86_64-conda-linux-gnu-gcc", "--version"], 0), ("cmake", ["cmake", "--version"], 0)):
        got = subprocess.run(mamba(p, *cmd), env=mamba_env(p), capture_output=True, text=True)
        out[name] = (got.stdout.strip().splitlines() or ["?"])[line] if got.returncode == 0 else None
    return out


def gguf(args) -> dict:
    """NVIDIA's Q5_K_M export through the Hugging Face cache, refused unless its size and sha256 are the card's."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(GGUF_REPO, GGUF_FILE))
    size = path.stat().st_size
    if size != GGUF_BYTES:
        raise SystemExit(f"{path} is {size} bytes, not the card's {GGUF_BYTES}")
    got = sha256_file(path)
    if got != GGUF_SHA256:
        raise SystemExit(f"{path} has sha256 {got}, not the card's {GGUF_SHA256}")
    return {"repo": GGUF_REPO, "file": GGUF_FILE, "path": str(path), "bytes": size, "sha256": got}


# ----- the probe ------------------------------------------------------------------------------------------------------

def server_args(server: Path, model: str, loops: int, *, port: int = PORT, ctx: int = CTX,
                threads: int = SERVER_THREADS) -> list[str]:
    """The card's llama.cpp launch, every layer on the GPU, at ``loops`` loops with a cache per loop. The CPU threads
    are few and do not poll: with every layer on the GPU they only wait, and on 2026-10-26 the default (every core,
    `--poll 50`) held the CPU at 93-97 °C through A55 dev until the guard ended the run. Stopping the server cooled
    it by 20-30 °C within 3 s."""
    return [str(server), "-m", model, "--alias", "dory", "--host", "127.0.0.1", "--port", str(port), "-ngl", "999",
            "--ctx-size", str(ctx), "--parallel", "1", "--batch-size", "512", "--ubatch-size", "512",
            "--cache-type-k", "f16", "--cache-type-v", "f16", "--flash-attn", "off", "--no-context-shift", "--jinja",
            "--threads", str(threads), "--threads-batch", str(threads), "--poll", "0",
            "--reasoning", "on", "--override-kv", f"dory.num_loops=int:{loops},dory.recurrent_kv_cache_mode=str:per_loop"]


def request(text: str, max_tokens: int, thinking: str = "on") -> dict:
    """One prompt as the probe sends it: the person's one turn, greedy, with ``thinking``'s template switch."""
    out = {"model": "dory", "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": max_tokens}
    if THINKING[thinking]:
        out["chat_template_kwargs"] = THINKING[thinking]
    return out


def post(port: int, body: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ready(port: int, proc, timeout: float = 300.0, *, log: Path | None = None) -> float:
    """Seconds until the server answers /health; a server that exits first is reported with ``log``'s last lines (a
    flag the fork refuses says so there)."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:] if log and log.exists() else []
            raise RuntimeError(f"llama-server exited {proc.returncode} before it was ready" +
                               ("".join(f"\n  {line}" for line in tail)))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return round(time.perf_counter() - t0, 1)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(1.0)
    raise RuntimeError(f"llama-server was not ready after {timeout:.0f} s")


def vram_mib() -> int | None:
    got = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    try:
        return int(got.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


@contextlib.contextmanager
def serving(args, server: Path, model: str, loops: int, log: Path, seen: dict, *, argv=None):
    """``llama-server`` on ``model`` at ``loops`` loops for the block, held by `watch` (which keeps ``seen`` as it
    goes); then it goes, whatever the block raised. ``argv`` replaces the launch (the tests' stand-in server)."""
    p = paths(Path(args.tools))
    # The toolchain's CUDA runtime, cuBLAS and libstdc++; libcuda is the host driver's (the stub is never on the path).
    libs = [str(p["env"] / "lib"), str(p["env"] / "targets" / "x86_64-linux" / "lib")]
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")])}
    cool_start(TP.cpu_temp_c, args.start_below)
    out = open(log, "w", encoding="utf-8")
    proc = subprocess.Popen(argv or server_args(server, model, loops, port=args.port, ctx=args.ctx), env=env,
                            stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    thread = threading.Thread(target=watch, args=(proc.pid, lambda: proc.poll() is None),
                              kwargs={**guard_lines(args), "seen": seen}, daemon=True)
    thread.start()
    try:
        yield proc
    finally:
        try:
            os.killpg(proc.pid, signal.SIGCONT)
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        out.close()
        thread.join(timeout=10)


def reply_of(got: dict) -> dict:
    """What one chat completion said, as the probe and a55_dory record it."""
    choice = (got.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    timings = got.get("timings") or {}
    return {"reply": msg.get("content"), "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "reasoning_head": (msg.get("reasoning_content") or "")[:300], "finish": choice.get("finish_reason"),
            "usage": got.get("usage"), "decode_tok_s": timings.get("predicted_per_second"),
            "prompt_tok_s": timings.get("prompt_per_second")}


def probe_loops(args, server: Path, model: str, loops: int) -> dict:
    """One server at ``loops``: ready time, VRAM, and every prompt greedy, under the heat guard."""
    log = Path(args.tools) / f"server-{loops}.log"
    seen: dict = {}
    rec: dict = {"loops": loops}
    try:
        with serving(args, server, model, loops, log, seen) as proc:
            rec["ready_s"] = ready(args.port, proc, log=log)
            rec["vram_mib_loaded"] = vram_mib()
            rec["prompts"] = {}
            for name, text in PROMPTS.items():
                t0 = time.perf_counter()
                got = reply_of(post(args.port, request(text, args.max_tokens, args.thinking)))
                rec["prompts"][name] = {**got, "seconds": round(time.perf_counter() - t0, 1)}
                say(f"loops {loops}, {name}: {got['decode_tok_s']} tok/s, {(got['usage'] or {}).get('completion_tokens')}"
                    " tokens")
            rec["vram_mib_after"] = vram_mib()
    except Exception as exc:                          # recorded, then the server goes; the next loop count still runs
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec.update({"hottest_c": seen.get("hottest"), "pauses": seen.get("pauses"), "paused_s": seen.get("paused_s"),
                "log_tail": log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]})
    if seen.get("overheat"):
        raise TP.Overheat(seen["overheat"])
    return rec


def probe(args, record: dict) -> dict:
    p = paths(Path(args.tools))
    if not p["server"].exists():
        raise SystemExit(f"no {p['server']}: --mode build comes first")
    model = (record.get("gguf") or gguf(args))["path"]
    record["probe"] = {"ctx": args.ctx, "max_tokens": args.max_tokens, "greedy": True, "thinking": args.thinking,
                       "loops": {}}
    for loops in LOOPS:
        say(f"llama-server at {loops} loop(s)")
        record["probe"]["loops"][str(loops)] = probe_loops(args, p["server"], model, loops)
        write(args, record)
    return record


def write(args, record: dict) -> None:
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("build", "probe", "all"), default="all")
    ap.add_argument("--tools", default=str(TOOLS))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--jobs", type=int, default=1, help="compile jobs (2 reached a sustained 97 °C on 2026-10-26)")
    ap.add_argument("--start-below", type=float, default=75.0, help="wait for the CPU to cool below this first")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--ctx", type=int, default=CTX)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", choices=tuple(THINKING), default="on", help="the template's switch, sent per request")
    ap.add_argument("--cool-at", type=float, default=COOL_AT)
    ap.add_argument("--cool-to", type=float, default=COOL_TO)
    ap.add_argument("--stop-at", type=float, default=STOP_AT)
    args = ap.parse_args(argv)
    if TP.cpu_temp_c() is None:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine")
    record = {"what": "Dory1.0-4B through its llama.cpp fork on the laptop", "fork": FORK, "revision": REVISION,
              "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        if args.mode in ("build", "all"):
            build(args, record)
            write(args, record)
        if args.mode in ("probe", "all"):
            probe(args, record)
    except TP.Overheat as exc:
        record["stopped"] = f"overheat: {exc}"
        write(args, record)
        say(f"STOPPED: {exc}")
        return 3
    except Exception as exc:              # any failure is recorded: on 2026-10-26 a 404 left the first run's file in place
        record["failed"] = {"error": f"{type(exc).__name__}: {exc}", **getattr(exc, "record", {})}
        write(args, record)
        say(f"FAILED: {exc}")
        return 1
    write(args, record)
    say(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
