"""agent_gguf: Level 2's agent on llama.cpp behind codeagent.Chat's interface. The conversation goes as the HF
template's token ids, a reply's text comes back stripped, a reply that ran to the allowance is a cut, the drafter's
counts are totalled, the server holds one slot sized for the agent's largest request, exercism refuses the
constrained arm on this runtime, and a port another server already holds is refused before anything loads."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import agent_gguf as AG  # noqa: E402
import exercism as X  # noqa: E402
import toolagent as T  # noqa: E402


class Tok:
    """The HF tokenizer's two calls the agent makes: the chat template, and ids of its text."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return "|".join(m["content"] for m in messages) + "|assistant"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [len(w) for w in text.split("|")]}


def test_a_reply_goes_as_template_ids_and_comes_back_stripped_with_its_cut_and_drafts():
    sent = []

    def complete(ids, n):
        sent.append((ids, n))
        return [{"content": "  THOUGHT: ok\n```bash\nls\n```\n", "stop_type": "eos",
                 "timings": {"draft_n": 14, "draft_n_accepted": 9, "predicted_n": 20, "predicted_ms": 100.0,
                             "prompt_n": 50, "prompt_ms": 25.0}},
                {"content": "x" * 10, "stopped_limit": True, "timings": {"predicted_n": 10, "predicted_ms": 60.0}}][len(sent) - 1]

    agent = AG.ServedAgent(Tok(), 4096, complete)
    items = [{"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]}] * 2
    got = agent.reply(items, seed=0)
    assert got == ["THOUGHT: ok\n```bash\nls\n```", "x" * 10] and agent.cuts == [False, True]
    assert sent[0] == ([3, 4, 9], 4096)                      # 'sys', 'task', 'assistant' as the stand-in's ids
    assert agent.served == {"replies": 2, "predicted_n": 30, "predicted_ms": 160.0, "prompt_n": 50, "prompt_ms": 25.0,
                            "draft_n": 14, "draft_n_accepted": 9}
    assert T.prompt_tokens(agent)(items[0]["messages"]) > 0  # toolagent counts a request with the agent's tokenizer


def test_only_a_gguf_spec_is_served():
    assert AG.gguf_of("gguf:runs/minicpm5-gguf/m.gguf") == ROOT / "runs/minicpm5-gguf/m.gguf"
    assert AG.gguf_of("hf:openbmb/MiniCPM5-2B") is None and AG.gguf_of("scripted:echo") is None


def test_the_server_holds_one_slot_for_the_largest_request_and_its_reply():
    args = SimpleNamespace(model="gguf:runs/minicpm5-gguf/m.gguf", tools="runs/dory", port=8094, spec_type="draft-dspark",
                           draft="runs/minicpm5-gguf/d.gguf", draft_n_max=7)
    argv = AG.server_argv(args, 4096)
    assert argv[argv.index("--ctx-size") + 1] == str(T.CONTEXT + 4096 + 512) and argv[argv.index("--parallel") + 1] == "1"
    assert "draft-dspark" in argv and argv[argv.index("-md") + 1].endswith("runs/minicpm5-gguf/d.gguf")
    plain = AG.server_argv(SimpleNamespace(**{**vars(args), "spec_type": "", "draft": ""}), 4096)
    assert "--spec-type" not in plain


def test_exercism_refuses_the_constrained_arm_on_the_gguf_runtime():
    with pytest.raises(SystemExit, match="not the GGUF runtime"):
        X.main(["--mode", "run", "--protocol", "agent", "--constrain-action", "--model", "gguf:runs/x.gguf",
                "--work", "w", "--set", "xprime"])


def _alive(pid: int) -> bool:
    """Running, not a zombie waiting for its new parent to reap it."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def test_a_server_started_through_dies_with_us_goes_when_its_starter_is_killed():
    """The relay claim's cold read, MUST 1: kill -9 or the OOM killer ends a starter without its cleanup, and a server
    in a session of its own (`dory_llamacpp.serving`) used to outlive it, holding the card. A bare start is the
    control: it survives, so the test can fail."""
    import contextlib
    import os
    import shutil
    import signal
    import subprocess
    import time

    if not shutil.which("setpriv"):
        pytest.skip("no setpriv here")
    code = ("import subprocess, sys, time\nsys.path[:0] = [{scripts!r}]\nimport agent_gguf as AG\n"
            "argv = AG.dies_with_us(['sleep', '60']) if sys.argv[1] == 'wrapped' else ['sleep', '60']\n"
            "print(subprocess.Popen(argv, start_new_session=True).pid, flush=True)\ntime.sleep(60)\n")

    def survives(mode: str) -> bool:
        starter = subprocess.Popen([sys.executable, "-c", code.format(scripts=str(ROOT / "scripts")), mode],
                                   stdout=subprocess.PIPE, text=True)
        server = int(starter.stdout.readline())
        for _ in range(100):                             # setpriv sets the signal, then becomes the server: wait for that
            with contextlib.suppress(OSError):
                if Path(f"/proc/{server}/cmdline").read_bytes().split(b"\0")[0] == b"sleep":
                    break
            time.sleep(0.02)
        starter.kill()                                   # SIGKILL: no cleanup of the starter's runs
        starter.wait()
        for _ in range(60):
            if not _alive(server):
                return False
            time.sleep(0.05)
        os.kill(server, signal.SIGKILL)                  # the control's survivor
        return True

    assert survives("bare") and not survives("wrapped")
    assert AG.dies_with_us(["x"])[:4] == ["setpriv", "--pdeathsig", "KILL", "--"]


class Launched(Exception):
    """Raised by the stand-in launcher once it has the argv: nothing is started."""


def stand_in_launch(monkeypatch, captured: dict) -> None:
    """Every call a launch makes before `dory_llamacpp.serving`, stood in, and that call capturing its argv."""
    import contextlib
    import types

    import codegen
    import dory_llamacpp
    import minicpm_gguf

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: object())))
    monkeypatch.setattr(codegen, "pinned", lambda base: {})
    monkeypatch.setattr(minicpm_gguf, "usable_gguf", lambda path: True)
    monkeypatch.setattr(minicpm_gguf, "fork_paths", lambda tools: {"server": "runs/dory/llama-server"})

    @contextlib.contextmanager
    def serving(args, server, gguf, loops, log, seen, *, argv=None):
        captured["argv"] = argv
        raise Launched
        yield  # pragma: no cover

    monkeypatch.setattr(dory_llamacpp, "serving", serving)


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_serving_launches_its_server_under_the_parent_death_kill(monkeypatch):
    """The re-check's SHOULD 5: pins the launch wrap at this call site (the app and exercism's agent cells)."""
    import shutil

    captured: dict = {}
    stand_in_launch(monkeypatch, captured)
    monkeypatch.setattr(AG.S1, "Guard", lambda **kw: SimpleNamespace(read=lambda: 50.0))
    args = SimpleNamespace(port=free_port(), model="gguf:runs/minicpm5-gguf/m.gguf", spec_type="", draft="", base="b",
                           cool_at=90, cool_to=80, stop_at=95, max_wait=60, tools="runs/dory", draft_n_max=7, timeout=1)
    with pytest.raises(Launched):
        with AG.serving(args, 4096):
            pass
    assert captured["argv"] == AG.dies_with_us(AG.server_argv(args, 4096))
    if shutil.which("setpriv"):
        assert captured["argv"][0] == "setpriv"


def test_a_port_another_server_holds_is_refused_before_anything_loads():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:   # a research job's server, as far as a port shows
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        port = held.getsockname()[1]
        with pytest.raises(SystemExit, match="already answers on port"):
            with AG.serving(SimpleNamespace(port=port, model="gguf:runs/nowhere.gguf"), 4096):
                pass
    assert not AG.listening(port)                                     # free again: the check reads the port itself
