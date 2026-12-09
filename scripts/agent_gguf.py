#!/usr/bin/env python3
"""Level 2's agent on decision 119's runtime: MiniCPM5-2B as a q8_0 GGUF on the Dory fork's llama-server, the DSpark
drafter on its replies. It sits behind the interface `toolagent.run_episodes` takes from `codeagent.Chat`: ``reply``,
``cuts``, and ``model.tok`` for its token count.

Each conversation is rendered by the HF tokenizer's own chat template with thinking off, as `codeagent.Chat` renders
it, and sent as token ids, so the server applies no template. Decoding is greedy to the reply allowance or the end of
turn. One slot holds the episode, and the server keeps its cache across turns (``cache_prompt``): an agent's next
request extends its last, so only the new turn is read.

A drafted reply is not bit-exact against a plain one (wall 2's hit 1b), so a run here is its own baseline, never
paired with an HF run's replies. The request path is this file's own, not `cascade_gguf`'s, so a change there cannot
reach an agent run between its resumes. The server's flags go into the run's head (`server_argv`), and a resume
refuses on a change. The heat watch is `dory_llamacpp.serving`'s: it ends the server on overheat, and the request that
dies with it raises `thermal_probe.Overheat`, which `exercism.py` exits on resumably.
"""
from __future__ import annotations

import contextlib
import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import a55_simple as S1  # noqa: E402  the CPU guard between turns
import toolagent as T  # noqa: E402  the request bound the slot must hold

PREFIX = "gguf:"
STOPS = ["</s>", "<|im_end|>"]          # the end of turn as text, as `minicpm_gguf.STOPS`
GREEDY = {"temperature": 0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "n_probs": 0}


def gguf_of(model: str) -> Path | None:
    """The GGUF a ``--model gguf:<path>`` names, or None for any other model spec."""
    return ROOT / model[len(PREFIX):] if model.startswith(PREFIX) else None


def server_argv(args, max_new_tokens: int) -> list[str]:
    """The fork's llama-server for an agent run: one slot holding the largest request the episode may send
    (`toolagent.CONTEXT`) and its reply, with the drafter when ``--spec-type draft-dspark``."""
    import minicpm_gguf as M

    draft = str(ROOT / args.draft) if args.draft else None
    return [str(x) for x in M.server_args(M.fork_paths(args.tools)["server"], str(gguf_of(args.model)), port=args.port,
                                          ctx=T.CONTEXT + max_new_tokens + 512, parallel=1,
                                          spec=args.spec_type or None, draft=draft, draft_n_max=args.draft_n_max)]


def complete(port: int, ids: list[int], n_predict: int, timeout: float) -> dict:
    """One greedy completion of ``ids`` on slot 0, its cache kept for the next turn."""
    body = {"prompt": ids, "n_predict": n_predict, "stop": STOPS, "cache_prompt": True, "id_slot": 0, "stream": False,
            **GREEDY}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


SERVED = ("replies", "predicted_n", "predicted_ms", "prompt_n", "prompt_ms", "draft_n", "draft_n_accepted")


class ServedAgent:
    """`codeagent.Chat`'s interface on a running server. ``cuts`` says which of the last call's replies ran to the
    allowance. ``served`` totals what the server timed (`SERVED`): tokens decoded and read with their milliseconds,
    and the drafter's proposals with the tokens of them the model kept. So a run says its own decode rate and whether
    the drafter drafted (jepa-r4's two points for any change to the runtime's flags)."""

    def __init__(self, tok, max_new_tokens: int, complete) -> None:
        self.model = SimpleNamespace(tok=tok)             # `toolagent.prompt_tokens` counts with it
        self.max_new_tokens, self.complete, self.cuts = max_new_tokens, complete, []
        self.served = dict.fromkeys(SERVED, 0)

    def reply(self, items: list[dict], *, seed: int) -> list[str]:
        tok, out, self.cuts = self.model.tok, [], []
        for it in items:                                   # one slot: the agent cells run at batch 1
            text = tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            got = self.complete(tok(text, add_special_tokens=False)["input_ids"], self.max_new_tokens)
            timings = got.get("timings") or {}
            self.served["replies"] += 1
            for key in SERVED[1:]:
                self.served[key] += round(float(timings.get(key) or 0), 3)
            out.append((got.get("content") or "").strip())
            self.cuts.append(bool(got.get("stopped_limit")) or got.get("stop_type") == "limit")
        return out


def dies_with_us(argv: list[str]) -> list[str]:
    """``argv`` under a parent-death SIGKILL where `setpriv` exists, so a server goes when the process that started
    it dies without its cleanup (kill -9, the OOM killer, a closed terminal): it runs in a session of its own
    (`dory_llamacpp.serving`), where no signal to its parent's group reaches it, and an orphan would hold ~4.4 GB
    and the port (the relay claim's cold read, MUST 1). KILL, not TERM: the heat watch may hold the server stopped,
    and a TERM would stay pending. The signal follows the THREAD that starts the server, so call this only where the
    server is started on the main thread (every caller here enters `serving` there). The run's head keeps
    `server_argv` as it was."""
    import shutil

    if shutil.which("setpriv"):
        return ["setpriv", "--pdeathsig", "KILL", "--", *argv]
    print("[agent-gguf] no setpriv here, so this server would outlive a kill -9 of what starts it", flush=True)
    return list(argv)


def listening(port: int) -> bool:
    """Whether anything on this machine accepts a connection on ``port`` (`gguf_gen.listening`'s twin)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(2.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def refuse_a_taken_port(port: int) -> None:
    """`dory_llamacpp.ready` returns on the first /health that answers and cannot tell whose server that is, so a
    server already on the port (a research job's, or one a cancel left) would answer for this one, silently: another
    model's replies under this run's name, and its requests in that job's slot."""
    if listening(port):
        raise SystemExit(f"something already answers on port {port}, a research job's llama-server or one a cancel "
                         f"left: stop it, or give this run a port of its own")


@contextlib.contextmanager
def serving(args, max_new_tokens: int):
    """``(agent, guard)`` on a llama-server held for the block: the fork's launch and heat watch, the start check on
    the GGUF's vocabulary against the HF tokenizer's, then the agent. A request the watch's stop kills is an
    overheat, resumable. A port something already answers on is refused first (`refuse_a_taken_port`)."""
    refuse_a_taken_port(args.port)
    from transformers import AutoTokenizer

    import codegen as G
    import dory_llamacpp as D
    import minicpm_gguf as M
    import thermal_probe as TP

    gguf = gguf_of(args.model)
    if not M.usable_gguf(gguf):
        raise SystemExit(f"{gguf} is no usable GGUF: minicpm_gguf.py --mode convert comes first")
    if args.spec_type == "draft-dspark" and not (args.draft and (ROOT / args.draft).exists()):
        raise SystemExit(f"no drafter GGUF at {args.draft!r}: minicpm_gguf.py --mode convert --drafter comes first")
    # at the revision the GGUFs were converted from (`codegen.REVISIONS`): a load by name follows the cache's
    # refs/main, which an upstream README commit moved on 2026-11-09 (jepa-5a's catch)
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, **G.pinned(args.base))
    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine")
    seen: dict = {}
    log = (ROOT / args.tools).resolve() / f"agent-{gguf.stem}.log"
    with D.serving(args, M.fork_paths(args.tools)["server"], str(gguf), 1, log, seen,
                   argv=dies_with_us(server_argv(args, max_new_tokens))) as proc:
        up = D.ready(args.port, proc, log=log)
        plain = ["def add(a, b):\n    return a + b\n", "Write a function that reverses a list."]
        checks = M.vocab_check(args.port, tok, [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                                        add_generation_prompt=True, enable_thinking=False)
                                                for p in plain], plain, args.timeout)
        print(f"[agent-gguf] llama-server on {gguf.name}{' + ' + args.spec_type if args.spec_type else ''}, ready in "
              f"{up:.1f} s, "
              f"VRAM {D.vram_mib()} MiB; vocab check holds {checks['holds']}", flush=True)
        if not checks["holds"]:
            raise SystemExit("the GGUF's tokenizer disagrees with the HF tokenizer's: its replies would not be the model's")
        agent = ServedAgent(tok, max_new_tokens,
                            lambda ids, n: complete(args.port, ids, n, args.timeout))
        try:
            yield agent, guard
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if seen.get("overheat"):                      # the watch ended the server: the relay resumes this
                raise TP.Overheat(seen["overheat"]) from exc
            raise
