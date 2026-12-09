#!/usr/bin/env python3
"""Wall 2, hit 1 (jepa-r4's design, 2026-11-09; built by jepa-5a): MiniCPM5-2B through llama.cpp on the laptop, timed
at batch 1 against the HF transformers row that decision 117's default runs on.

The crack metric is single-user decode speed: HF transformers with bitsandbytes nf4 decodes 23.7 tokens a second
no-think at batch 1 (`docs/log/latency-b1.json`, 20 tasks). llama.cpp reads the weights once a token from a GGUF; the
Dory fork is ALREADY BUILT on the laptop (`dory_llamacpp.py --mode build`, the card-pinned revision, CUDA sm_86), and
MiniCPM5-2B is a plain LlamaForCausalLM whose tokenizer the fork's converter knows (jepa-r4's CPU check), so nothing
external is fetched: the weights come from the laptop's HF cache.

Three modes, one job config (`configs/minicpm5-gguf-timing.json`):
- ``convert``: the fork's ``convert_hf_to_gguf.py`` on the cached snapshot to q8_0, then ``llama-quantize`` to Q4_K_M
  (built from the same source when the binary is missing). The GGUFs stay under ``runs/`` on the laptop.
- ``time``: ``llama-server`` on one GGUF, every layer on the GPU, two CPU threads that do not poll (the Dory lesson),
  held by the same heat watch as the Dory board. The latency probe's SAME 20 tasks (the first 10 of each set),
  thinking off, batch 1, greedy. The prompt is OUR rendering: the HF row's chat text, tokenized by the HF tokenizer
  with no special tokens added, sent to ``/completion`` as TOKEN IDS, so the input is the HF row's input id for id
  and no template or pre-tokenizer can differ; ``n_predict`` is the HF row's allowance; stops at the end of turn.
  Each reply records the server's own timings (decode tokens a second), its seconds, and the VRAM.
- ``read``: each GGUF against the HF batch-1 row on the same tasks: tokens a second and seconds (medians), the
  gain over the HF rate, how many replies are the same text, how many extract the same code, and the pass on the 20
  from the scored files beside the HF row's. Twenty tasks resolve a RATE, not pass@1: the read says so, and the rule
  is jepa-r4's: a rate gain of 2x or more makes hit 2 (pass@1 on the contested tasks) worth its run.

    python3 scripts/minicpm_gguf.py --mode convert
    python3 scripts/minicpm_gguf.py --mode time --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf --out docs/log/eval/minicpm5-2b-q8-b1/standard-replies.jsonl
    python3 scripts/minicpm_gguf.py --mode read --json docs/log/minicpm5-gguf-timing.json
"""
from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a55_simple as S1  # noqa: E402  the CPU guard between requests, the resumable exit
import bench_product as P  # noqa: E402  the chat text, the allowance, the extractor
import codegen as G  # noqa: E402  the board's prompts
import dory_llamacpp as D  # noqa: E402  the built fork, the server, the heat watch, VRAM
import thermal_probe as TP  # noqa: E402  Overheat

BASE = "openbmb/MiniCPM5-2B"
GGUF_DIR = "runs/minicpm5-gguf"                                    # under ROOT; the GGUFs stay on the laptop
QUANTS = {"q8_0": "minicpm5-2b-q8_0.gguf", "Q4_K_M": "minicpm5-2b-Q4_K_M.gguf"}
# the 16-bit GGUF Q4_K_M is quantized from: llama-quantize refuses to requantize a q8_0 ("requantizing from type q8_0
# is disabled", hit 1's third run), and --allow-requantize would stack two roundings; bf16 is the model's own dtype
SOURCE_GGUF = "minicpm5-2b-bf16.gguf"
# the two speculative cells jepa-r4 added (the room, 2026-11-09 16:22 UTC), on the q8_0 target: the fork's n-gram
# lookup (its `pld_sim.py` replay bounds it near 1.5x) and OpenBMB's DSpark drafter for this model (324M, 5 layers
# reading target layers 1, 10, 20, 30, 39; 7 tokens a block). Greedy verification is exact, so a speculative cell's
# replies are diffed against the plain cell, not HF.
DRAFTER = "openbmb/MiniCPM5-2B-DSpark"
DRAFTER_REVISION = "a63eb96b9bba7e999639d3fe3b6d70a0ea38eabd"      # the Hub API on 2026-11-09 (apache-2.0)
DRAFTER_FILE, DRAFTER_BYTES = "model.safetensors", 647_558_522
DRAFTER_SHA256 = "ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97"
DRAFTER_GGUF = "minicpm5-2b-dspark-f16.gguf"
SPEC_TYPES = ("ngram-simple", "draft-dspark")                      # the fork's names (common/speculative.cpp)
NGRAM_N, NGRAM_M = 2, 10                                           # lookup 2-gram, draft 10 (pld_sim's k 10, n 2)
DSPARK_N_MAX = 7                                                   # the drafter's block_size
SHORT = {"q8_0": "q8", "Q4_K_M": "q4km"}
SPEC_SHORT = {"ngram-simple": "ngram", "draft-dspark": "dspark"}
ROWS = {q: f"minicpm5-2b-{s}-b1" for q, s in SHORT.items()}
ROWS.update({f"{q}+{spec}": f"minicpm5-2b-{s}-{SPEC_SHORT[spec]}-b1" for q, s in SHORT.items() for spec in SPEC_TYPES})
PLAIN_OF = {f"{q}+{spec}": q for q in SHORT for spec in SPEC_TYPES}   # a speculative cell's plain cell, the same quant
HF_ROW = "minicpm5-2b-nf4-b1"
HF_RATE_TOK_S = 23.7                      # docs/log/latency-b1.json, b1_tokens_per_s_median: END TO END, new tokens over
GAIN_FOR_HIT_2 = 2.0                      # the generate call's wall with its prefill; the like-for-like rate is that one
VOCAB_FILE, VOCAB_TEXTS = "vocab-check.json", 3   # the GGUF's tokenizer against HF's, beside each row's replies
CARD_TOKENS_PER_STEP = 6.11              # the DSpark card: COMPLETION tokens a verification step on code at T 0, each step's
                                          # own token counted (papers.md minicpm5-dspark); accepted drafts a step is one less
SETS, LIMIT = "humanevalplus,mbppplus", 10
STOPS = ["</s>", "<|im_end|>"]
PORT = 8094
OUT = "docs/log/minicpm5-gguf-timing.json"


def say(message: str) -> None:
    print(f"[minicpm-gguf] {message}", flush=True)


# ----- convert ---------------------------------------------------------------------------------------------------------

def snapshot_dir(base: str = BASE) -> Path:
    """The cached HF snapshot, never downloaded here (the model is on the laptop already), at the base's pinned
    revision (`codegen.REVISIONS`): the cache's main can point at a snapshot that holds no weights."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(base, local_files_only=True, **G.pinned(base)))


CONVERT = ROOT / "scripts" / "gguf_convert.py"   # the fork's converter with its SentencePiece check first (no sentencepiece here)


def converter(p: dict[str, Path], python: str) -> list[str]:
    """The fork's converter as this laptop can run it: through `gguf_convert.py`, which runs the fork's own script
    with one check moved first. Its SentencePiece vocab imported ``sentencepiece`` before looking for the file a BPE
    model never ships, and the venv has no such package (the second hit 1 run, 2026-11-10)."""
    return [python, str(CONVERT), str(p["src"])]


def convert_cmds(p: dict[str, Path], snapshot: Path, out_dir: Path, python: str) -> dict[str, list[str]]:
    """The two command lines, as the fork documents them: its converter to q8_0, its quantizer to Q4_K_M."""
    q8, q4, src = out_dir / QUANTS["q8_0"], out_dir / QUANTS["Q4_K_M"], out_dir / SOURCE_GGUF
    return {"q8_0": [*converter(p, python), str(snapshot), "--outfile", str(q8), "--outtype", "q8_0"],
            "bf16": [*converter(p, python), str(snapshot), "--outfile", str(src), "--outtype", "bf16"],
            "Q4_K_M": [str(p["build"] / "bin" / "llama-quantize"), str(src), str(q4), "Q4_K_M"]}


def drafter_dir() -> Path:
    """The DSpark drafter at its pinned revision, two files, fetched to the laptop's HF cache and checked by size and
    sha256 as the Dory GGUF was. No code is run from it: the converter reads the safetensors (the config's auto_map
    names a dspark.py the repo does not even ship; trust_remote_code is never set)."""
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(DRAFTER, revision=DRAFTER_REVISION, allow_patterns=["config.json", DRAFTER_FILE]))
    weights = path / DRAFTER_FILE
    size = weights.stat().st_size
    if size != DRAFTER_BYTES:
        raise SystemExit(f"{weights} is {size} bytes, not the pinned {DRAFTER_BYTES}")
    got = D.sha256_file(weights)
    if got != DRAFTER_SHA256:
        raise SystemExit(f"{weights} has sha256 {got}, not the pinned {DRAFTER_SHA256}")
    return path


def drafter_cmd(p: dict[str, Path], drafter: Path, target: Path, out_dir: Path, python: str) -> list[str]:
    """The fork's converter on the drafter (its `DSparkModel`, a DFlash-family draft that needs the target's directory
    for the tokenizer and hidden size), to f16."""
    return [*converter(p, python), str(drafter), "--outfile", str(out_dir / DRAFTER_GGUF),
            "--outtype", "f16", "--target-model-dir", str(target)]


GGUF_MIN_BYTES = 100_000_000      # every file written here is a model of hundreds of MB at least


def usable_gguf(path: Path) -> bool:
    """Whether an existing output may be kept: the GGUF magic and a model's size. Hit 1's fourth run kept the 5 MB stub
    a failed quantize had left (try 3), and its Q4_K_M cell then failed to load: 'invalid magic characters'."""
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
        return magic == b"GGUF" and path.stat().st_size >= GGUF_MIN_BYTES
    except OSError:
        return False


def fork_paths(tools: str) -> dict[str, Path]:
    """The fork's paths with ``--tools`` resolved against the repo: every command here runs with ``cwd`` set to the
    fork's source, and a relative path then resolves twice. The first hit 1 run on 2026-11-10 failed in 3 s:
    ``runs/dory/llama.cpp-dory/runs/dory/llama.cpp-dory/convert_hf_to_gguf.py``. The quantize binary and gguf-py on
    PYTHONPATH would have failed the same way."""
    return D.paths((ROOT / tools).resolve())


def convert_mode(args) -> int:
    p = fork_paths(args.tools)
    if not p["server"].exists():
        raise SystemExit(f"no {p['server']}: dory_llamacpp.py --mode build comes first")
    out_dir = ROOT / args.gguf_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot = snapshot_dir(args.base)
    cmds = convert_cmds(p, snapshot, out_dir, sys.executable)
    if args.drafter:
        drafter = drafter_dir()
        cmds["dspark"] = drafter_cmd(p, drafter, snapshot, out_dir, sys.executable)
        QUANTS_OUT = {**QUANTS, "bf16": SOURCE_GGUF, "dspark": DRAFTER_GGUF}
    else:
        QUANTS_OUT = {**QUANTS, "bf16": SOURCE_GGUF}
    env = {**os.environ, "PYTHONPATH": str(p["src"] / "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    quantize = Path(cmds["Q4_K_M"][0])
    if not quantize.exists():                      # the Dory build made the server alone; the same tree builds this
        say("building llama-quantize from the same source")
        subprocess.run(["cmake", "--build", str(p["build"]), "--target", "llama-quantize", "-j", str(args.jobs)],
                       check=True, env=D.mamba_env(p) if (p["env"]).exists() else None)
    record = {"what": "MiniCPM5-2B converted to GGUF with the Dory fork's converter", "base": args.base,
              "snapshot": str(snapshot), "fork_revision": D.REVISION, "files": {},
              **({"drafter": {"repo": DRAFTER, "revision": DRAFTER_REVISION, "file": DRAFTER_FILE, "bytes": DRAFTER_BYTES,
                              "sha256": DRAFTER_SHA256}} if args.drafter else {})}
    for quant, cmd in cmds.items():
        target = out_dir / QUANTS_OUT[quant]
        if target.exists() and not usable_gguf(target):
            say(f"{target.name} is no usable GGUF ({target.stat().st_size} bytes); written again")
            target.unlink()
        if target.exists() and not args.redo:
            say(f"{target.name} exists; kept")
        else:
            say(" ".join(cmd))
            t0 = time.time()
            subprocess.run(cmd, check=True, env=env, cwd=str(p["src"]))
            say(f"{target.name} written in {time.time() - t0:.0f} s")
        record["files"][quant] = {"path": str(target.relative_to(ROOT)), "bytes": target.stat().st_size,
                                  "sha256": D.sha256_file(target)}
    out = ROOT / args.json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    say(f"wrote {args.json}")
    return 0


# ----- time ------------------------------------------------------------------------------------------------------------

def server_args(server: Path, model: str, *, port: int = PORT, ctx: int = D.CTX, threads: int = D.SERVER_THREADS,
                spec: str | None = None, draft: str | None = None, ngram_n: int = NGRAM_N, ngram_m: int = NGRAM_M,
                draft_n_max: int = DSPARK_N_MAX, parallel: int = 1) -> list[str]:
    """llama-server for a plain Llama GGUF: every layer on the GPU, one slot, f16 cache, the Dory lesson's few
    non-polling CPU threads. No chat template is applied: the prompt arrives as token ids. ``spec`` adds the fork's
    speculative decoding: ``ngram-simple`` with its lookup and draft sizes, or ``draft-dspark`` with the drafter GGUF
    on the GPU and its block as the draft length. ``parallel`` is the slots (`cascade_gguf.py`'s three, for the draw's
    samples at once); ``ctx`` is shared between them."""
    argv = [str(server), "-m", model, "--alias", "minicpm5", "--host", "127.0.0.1", "--port", str(port), "-ngl", "999",
            "--ctx-size", str(ctx), "--parallel", str(parallel), "--batch-size", "512", "--ubatch-size", "512",
            "--cache-type-k", "f16", "--cache-type-v", "f16", "--flash-attn", "off", "--no-context-shift",
            "--threads", str(threads), "--threads-batch", str(threads), "--poll", "0"]
    if spec == "ngram-simple":
        argv += ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", str(ngram_n), "--spec-ngram-simple-size-m", str(ngram_m)]
    elif spec == "draft-dspark":
        if not draft:
            raise ValueError("draft-dspark needs the drafter GGUF (--draft)")
        argv += ["--spec-type", "draft-dspark", "-md", draft, "--spec-draft-ngl", "999", "--spec-draft-n-max", str(draft_n_max)]
    elif spec:
        raise ValueError(f"spec is one of {SPEC_TYPES}, got {spec!r}")
    return argv


def completion_request(ids: list[int], n_predict: int) -> dict:
    """Greedy, the HF row's allowance, stopped at the end of turn; the prompt as the HF row's token ids."""
    return {"prompt": ids, "n_predict": n_predict, "temperature": 0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
            "repeat_penalty": 1.0, "stop": STOPS, "cache_prompt": False, "n_probs": 0, "stream": False}


def post_json(port: int, route: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{route}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_completion(port: int, body: dict, timeout: float) -> dict:
    return post_json(port, "/completion", body, timeout)


def vocab_check(port: int, tok, chats: list[str], plains: list[str], timeout: float) -> dict:
    """The GGUF's vocabulary against the HF tokenizer the prompts are built with (the manager's check, 2026-11-10):
    llama-server's /tokenize on chat texts (special tokens parsed) against the HF ids, and its /detokenize of a plain
    text's HF ids against HF's own raw decode. The requests send HF ids, so only the reply's text depends on the GGUF's
    vocabulary. A mismatch would read as changed replies, not as a different speed, so it is read before them."""
    out = {"texts": len(chats), "tokenize_equal": 0, "detokenize_equal": 0, "first_mismatch": None}
    for chat, plain in zip(chats, plains):
        hf = tok(chat, add_special_tokens=False)["input_ids"]
        got = post_json(port, "/tokenize", {"content": chat, "add_special": False, "parse_special": True}, timeout).get("tokens")
        ids = tok(plain, add_special_tokens=False)["input_ids"]
        back = post_json(port, "/detokenize", {"tokens": ids}, timeout).get("content")
        same_ids, same_text = got == hf, back == tok.decode(ids, clean_up_tokenization_spaces=False)
        out["tokenize_equal"] += same_ids
        out["detokenize_equal"] += same_text
        if not (same_ids and same_text) and out["first_mismatch"] is None:
            out["first_mismatch"] = {"tokenize": same_ids, "detokenize": same_text, "hf_ids": hf[:24], "gguf_ids": (got or [])[:24]}
    out["holds"] = out["tokenize_equal"] == out["detokenize_equal"] == len(chats)
    return out


def reply_of(got: dict, seconds: float, quant: str, spec: str | None = None) -> dict:
    """One completion as a codegen-shaped row: the text, its tokens, whether the allowance cut it, the server's own
    decode rate and prompt rate, the seconds, the stop it met, and with speculation the drafted and accepted counts
    the server reports (``timings`` kept whole, since the fork's field names may differ)."""
    timings = got.get("timings") or {}
    stopped_limit = bool(got.get("stopped_limit")) or got.get("stop_type") == "limit"
    row = {"reply": (got.get("content") or "").strip(), "new_tokens": int(timings.get("predicted_n") or got.get("tokens_predicted") or 0),
           "prompt_tokens": int(timings.get("prompt_n") or got.get("tokens_evaluated") or 0),
           "cut": stopped_limit, "seconds": round(seconds, 3),
           "decode_tok_s": timings.get("predicted_per_second"), "prompt_tok_s": timings.get("prompt_per_second"),
           "stop": got.get("stopping_word") or got.get("stop_type") or ("limit" if stopped_limit else None),
           "quant": quant, "spec": spec, "model": BASE, "thinking": "off", "batch": 1}
    if spec:
        row["draft_n"], row["draft_n_accepted"] = timings.get("draft_n"), timings.get("draft_n_accepted")
        row["timings"] = timings
    return row


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(x)["task_id"] for x in path.read_text(encoding="utf-8").split("\n") if x.strip()}


def time_mode(args) -> int:
    from transformers import AutoTokenizer

    p = fork_paths(args.tools)
    gguf = ROOT / args.gguf
    if not gguf.exists():
        raise SystemExit(f"no {args.gguf}: --mode convert comes first")
    quant = next((q for q, f in QUANTS.items() if gguf.name == f), gguf.stem)
    spec = args.spec or None
    draft = str(ROOT / args.draft) if args.draft else None
    if spec == "draft-dspark" and not (draft and Path(draft).exists()):
        raise SystemExit(f"no drafter GGUF at {args.draft}: --mode convert --drafter comes first")
    path = ROOT / args.out
    if path.exists() and not args.resume:
        raise SystemExit(f"{args.out} exists: --resume goes on from it, or move it aside")
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, **G.pinned(args.base))
    asked = G.prompts_of([n for n in args.sets.split(",") if n], args.limit)
    have = done_ids(path)
    todo = [t for t in asked if t["task_id"] not in have]
    if not todo:
        say(f"{args.out}: every task answered; nothing to do")
        return 0
    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine")
    seen: dict = {}
    log = Path(args.tools) / f"minicpm-{quant}{'-' + spec if spec else ''}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = server_args(p["server"], str(gguf), port=args.port, ctx=args.ctx, spec=spec, draft=draft,
                       ngram_n=args.ngram_n, ngram_m=args.ngram_m, draft_n_max=args.draft_n_max)
    t0, n = time.time(), 0
    try:
        with D.serving(args, p["server"], str(gguf), 1, log, seen, argv=argv) as proc:
            try:
                up = D.ready(args.port, proc, log=log)
            except RuntimeError as exc:
                if not args.tolerate_refusal:
                    raise
                # the fork refused the launch (a drafter it cannot load, a flag it lacks): the error IS the crack, so it is
                # recorded and the chain goes on; the replies file is written empty so the scorer scores nothing
                refused = path.parent / "refused.json"
                refused.write_text(json.dumps({"quant": quant, "spec": spec, "draft": args.draft, "argv": argv, "error": str(exc),
                                               "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n",
                                   encoding="utf-8")
                path.touch()
                say(f"REFUSED: {exc}; recorded in {refused.relative_to(ROOT)}; the chain goes on")
                return 0
            say(f"llama-server on {gguf.name}{' + ' + spec if spec else ''}, ready in {up:.1f} s; {len(todo)} tasks to go, "
                f"{len(have)} done; VRAM {D.vram_mib()} MiB")
            first = asked[:VOCAB_TEXTS]
            check = vocab_check(args.port, tok, [P.base_chat_text(tok, t["prompt"], thinking=False) for t in first],
                                [t["prompt"] for t in first], args.timeout)
            (path.parent / VOCAB_FILE).write_text(json.dumps({"gguf": gguf.name, **check}, indent=1) + "\n", encoding="utf-8")
            say(f"vocab check: tokenize {check['tokenize_equal']}/{check['texts']}, detokenize "
                f"{check['detokenize_equal']}/{check['texts']}; holds {check['holds']}")
            with open(path, "a", encoding="utf-8") as f:
                for t in todo:
                    guard.check()
                    text = P.base_chat_text(tok, t["prompt"], thinking=False)          # the HF row's exact prompt text
                    ids = tok(text, add_special_tokens=False)["input_ids"]             # ... and its exact ids
                    t1 = time.perf_counter()
                    try:
                        got = post_completion(args.port, completion_request(ids, args.max_tokens), args.timeout)
                    except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError) as exc:
                        if seen.get("overheat"):                   # the watch ended the server: the relay resumes this
                            raise TP.Overheat(seen["overheat"]) from exc
                        raise
                    row = {**{k: v for k, v in t.items() if k != "prompt"}, **reply_of(got, time.perf_counter() - t1, quant, spec),
                           "vram_mib": D.vram_mib(), "prompt_ids": len(ids)}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    n += 1
                    say(f"{n}/{len(todo)} {t['task_id']}: {row['new_tokens']} tokens in {row['seconds']} s "
                        f"({row['decode_tok_s']} tok/s decode); CPU hottest {guard.hottest} °C, {guard.pauses} pauses")
    except S1.OVERHEATS as exc:
        say(f"STOPPED: {exc}. The replies so far are in {args.out}; --resume goes on from them.")
        return S1.OVERHEAT_EXIT
    say(f"wrote {args.out} in {time.time() - t0:.0f} s")
    return 0


# ----- read ------------------------------------------------------------------------------------------------------------

def rows_of(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["task_id"]: r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip())}


def passes_of(path: Path) -> dict[str, bool]:
    """A codebars score file's per-task verdicts for the tasks it scored (the file holds the whole set; only the
    answered tasks are read, by the replies beside it)."""
    if not path.exists():
        return {}
    rec = json.loads(path.read_text(encoding="utf-8"))
    return {t["task_id"]: bool(t["correct"]) for s in rec["sets"].values() for t in s["per_task"]}


def same_counts(a_rows: dict[str, dict], b_rows: dict[str, dict], tasks: dict, common: list[str]) -> dict:
    """How many of ``common`` have the same reply text, and the same extracted code, in ``a`` and ``b``."""
    return {"same_text": sum(1 for t in common if a_rows[t]["reply"].strip() == b_rows[t]["reply"].strip()),
            "same_code": sum(1 for t in common if P.extract_code(a_rows[t]["reply"], tasks[t]["entry_point"])
                             == P.extract_code(b_rows[t]["reply"], tasks[t]["entry_point"]))}


def compare(gguf_rows: dict[str, dict], hf_rows: dict[str, dict], tasks: dict, gguf_pass: dict, hf_pass: dict,
            plain_rows: dict[str, dict] | None = None) -> dict:
    """One GGUF row against the HF batch-1 row on the tasks both answered; a speculative cell also against its plain
    cell (greedy verification is exact, so the texts should match it and the gain over it is the speculation's)."""
    common = sorted(set(gguf_rows) & set(hf_rows))
    if not common:
        return {"n": 0}
    med = lambda xs: round(float(statistics.median(xs)), 3) if xs else None  # noqa: E731

    def end_to_end(rows: dict[str, dict], ids: list[str]) -> list[float]:
        """Tokens a second as latency-b1 counts them: a reply's new tokens over the client's wall for it, prefill in."""
        return [rows[t]["new_tokens"] / rows[t]["seconds"] for t in ids if rows[t].get("seconds") and rows[t].get("new_tokens")]

    rate = end_to_end(gguf_rows, common)
    decode = [r["decode_tok_s"] for r in (gguf_rows[t] for t in common) if r.get("decode_tok_s")]
    scored = [t for t in common if t in gguf_pass and t in hf_pass]
    # the gain is over the HF row's OWN end-to-end rate on the same tasks, measured on the day it ran. Hit 0's timing of
    # 2026-11-10 found today's HF rows ~20% under the 11-05 probe's 23.7 (the CPU cap set 11-09), so a constant from
    # another day is no baseline; the config runs a same-day HF row
    here = med(end_to_end(hf_rows, common))
    gain = (med(rate) / here) if rate and here else None
    out = {"n": len(common), "tok_s_median": med(rate), "hf_tok_s_median": here, "hf_tok_s_1105_probe": HF_RATE_TOK_S,
           "decode_only_tok_s_median": med(decode),
           "gain_over_hf": round(gain, 3) if gain else None, "hit_2_worth_it": bool(gain and gain >= GAIN_FOR_HIT_2),
           "seconds_median": med([gguf_rows[t]["seconds"] for t in common]),
           "hf_seconds_median": med([hf_rows[t]["seconds"] for t in common]),
           "new_tokens_median": med([gguf_rows[t]["new_tokens"] for t in common]),
           "hf_new_tokens_median": med([hf_rows[t]["new_tokens"] for t in common]),
           "cut": sum(1 for t in common if gguf_rows[t].get("cut")), "vram_mib_max": max((gguf_rows[t].get("vram_mib") or 0) for t in common) or None,
           **same_counts(gguf_rows, hf_rows, tasks, common),
           "pass": {"n_scored": len(scored), "gguf": sum(gguf_pass[t] for t in scored), "hf": sum(hf_pass[t] for t in scored),
                    "same_verdict": sum(1 for t in scored if gguf_pass[t] == hf_pass[t])} if scored else None}
    if plain_rows:
        both = [t for t in common if t in plain_rows]
        plain_rate = end_to_end(plain_rows, both)
        spec_rate = end_to_end(gguf_rows, both)
        drafted = [gguf_rows[t].get("draft_n") for t in both if isinstance(gguf_rows[t].get("draft_n"), (int, float))]
        accepted = [gguf_rows[t].get("draft_n_accepted") for t in both if isinstance(gguf_rows[t].get("draft_n_accepted"), (int, float))]
        new = [gguf_rows[t]["new_tokens"] for t in both if isinstance(gguf_rows[t].get("draft_n_accepted"), (int, float))]
        steps = sum(new) - sum(accepted)               # each verification step yields its own token plus what it accepted
        tokens_per_step = round(sum(new) / steps, 3) if accepted and steps > 0 else None      # the card's measure
        accepted_per_step = round(sum(accepted) / steps, 3) if accepted and steps > 0 else None   # one less, beside
        out["vs_plain"] = {"n": len(both), **same_counts(gguf_rows, plain_rows, tasks, both),
                           "plain_tok_s_median": med(plain_rate),
                           "gain_over_plain": round(med(spec_rate) / med(plain_rate), 3) if spec_rate and plain_rate else None,
                           "acceptance": round(sum(accepted) / sum(drafted), 4) if drafted and sum(drafted) else None,
                           "tokens_per_step": tokens_per_step, "accepted_per_step": accepted_per_step,
                           "card_tokens_per_step": CARD_TOKENS_PER_STEP,
                           "far_below_card": (tokens_per_step is not None and tokens_per_step < CARD_TOKENS_PER_STEP / 2) if accepted else None}
    return out


def read_mode(args) -> int:
    import base_search_read as BSR

    tasks = BSR.load_tasks()
    hf_row = getattr(args, "hf_row", None) or HF_ROW
    hf_rows = rows_of(ROOT / f"docs/log/eval/{hf_row}/standard-replies.jsonl")
    hf_pass = passes_of(ROOT / f"docs/log/eval/{hf_row}/standard.json")
    report = {"what": "MiniCPM5-2B through llama.cpp GGUF against HF transformers nf4 at batch 1, the same 20 tasks, thinking off",
              "registration": "wall 2, hit 1 (jepa-r4's design, the room 2026-11-09 16:08 UTC; conclusions.md Open walls)",
              "rule": {"crack_metric": f"single-user tokens a second, END TO END (a reply's new tokens over the client's wall for it, "
                                       f"prefill in, as latency-b1 counts), against the HF row {hf_row}'s own on the same tasks (the "
                                       f"11-05 probe's {HF_RATE_TOK_S} beside, which predates the CPU cap); "
                                       f"the server's decode-only rate beside",
                       "hit_2": f"a rate gain of {GAIN_FOR_HIT_2}x or more makes hit 2, pass@1 on the contested tasks, worth its run",
                       "resolution": "20 tasks resolve a rate, not pass@1; same_text and same_code say whether the quant changed the answers",
                       "prompt": "the HF row's chat text tokenized by the HF tokenizer and sent as token ids: the input is id for id the HF row's",
                       "allowance": f"n_predict {G.MAX_NEW_TOKENS}, the HF no-think row's (codegen's default)",
                       "speculation": f"a speculative cell is read against the plain cell of its quant: greedy verification is exact, so the "
                                      f"text should match; the gain over plain is the speculation's; the drafter's COMPLETION tokens a "
                                      f"verification step (each step's own token counted, accepted drafts a step beside) against the "
                                      f"card's {CARD_TOKENS_PER_STEP}; under half of it flags a layer-convention mismatch"},
              "quants": {}, "cracks": []}
    rows_read: dict[str, dict] = {}
    for quant, row in ROWS.items():
        refused = ROOT / f"docs/log/eval/{row}/refused.json"
        g_rows = rows_of(ROOT / f"docs/log/eval/{row}/standard-replies.jsonl")
        g_pass = passes_of(ROOT / f"docs/log/eval/{row}/standard.json")
        rows_read[quant] = g_rows
        if refused.exists() and not g_rows:
            why = json.loads(refused.read_text(encoding="utf-8"))
            report["quants"][quant] = {"row": row, "status": "refused", "error": why.get("error"), "argv": why.get("argv")}
            report["cracks"].append({"cell": quant, "what": "the fork refused the launch", "number": 1, "expected": 0,
                                     "probe": "read the error; a drafter the converter or runtime does not take is a code change, not a run",
                                     "cost": "CPU to read; a build if the fork needs a change"})
            continue
        if not g_rows:
            report["quants"][quant] = {"status": "not run"}
            continue
        c = compare(g_rows, hf_rows, tasks, g_pass, hf_pass, rows_read.get(PLAIN_OF.get(quant, "")) or None)
        vocab_file = ROOT / f"docs/log/eval/{row}" / VOCAB_FILE
        vocab = json.loads(vocab_file.read_text(encoding="utf-8")) if vocab_file.exists() else None
        report["quants"][quant] = {"row": row, **c, "vocab_check": vocab, "status": "read" if c["n"] else "no common tasks"}
        if vocab is not None and not vocab.get("holds"):
            report["cracks"].append({"cell": quant, "what": "the GGUF's vocabulary differs from the HF tokenizer (/tokenize or "
                                     "/detokenize), so its replies' text is not the model's: read nothing else of it first",
                                     "number": vocab.get("first_mismatch"), "expected": "the same ids and text",
                                     "probe": "the converter's pre-tokenizer and merges for this model", "cost": "CPU"})
        if c["n"] and c.get("vs_plain") and c["vs_plain"]["same_code"] < c["vs_plain"]["n"]:
            report["cracks"].append({"cell": quant, "what": "speculation changed the extracted code against the plain cell",
                                     "number": c["vs_plain"]["n"] - c["vs_plain"]["same_code"], "expected": 0,
                                     "probe": "greedy verification should be exact: diff the pairs, read the server's sampling flags",
                                     "cost": "CPU"})
        if c["n"] and c["same_code"] < c["n"]:
            report["cracks"].append({"cell": quant, "what": "replies whose extracted code differs from the HF row's",
                                     "number": c["n"] - c["same_code"], "expected": 0,
                                     "probe": "diff the pairs; a quant that changes code needs pass@1 read on the 542 before it replaces the HF row",
                                     "cost": "CPU; then hit 2"})
        if c["n"] and c["cut"]:
            report["cracks"].append({"cell": quant, "what": "replies cut at the allowance", "number": c["cut"], "expected": 0,
                                     "probe": "compare with the HF row's cut on the same tasks", "cost": "CPU"})
    best = max((q for q in report["quants"] if report["quants"][q].get("gain_over_hf")),
               key=lambda q: report["quants"][q]["gain_over_hf"], default=None)
    report["verdict"] = {"best_quant": best,
                         "gain_over_hf": report["quants"][best]["gain_over_hf"] if best else None,
                         "hit_2_worth_it": report["quants"][best]["hit_2_worth_it"] if best else None,
                         "reading": ("no GGUF row read yet" if not best else
                                     f"{best}: {report['quants'][best]['tok_s_median']} tok/s end to end against "
                                     f"{report['quants'][best]['hf_tok_s_median']} for {hf_row} on the same tasks, "
                                     f"{report['quants'][best]['gain_over_hf']}x; hit 2 "
                                     + ("worth its run" if report["quants"][best]["hit_2_worth_it"] else "not worth its run by the rule"))}
    out = ROOT / args.json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    say(f"verdict: {json.dumps(report['verdict'])}; cracks {len(report['cracks'])}; wrote {args.json}")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("convert", "time", "read"), required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--tools", default=str(D.TOOLS), help="the Dory fork's tools directory (its built server)")
    ap.add_argument("--gguf-dir", default=GGUF_DIR, help="convert: where the GGUFs go, under the repo (not published)")
    ap.add_argument("--redo", action="store_true", help="convert: write a GGUF again although it exists")
    ap.add_argument("--jobs", type=int, default=1, help="convert: compile jobs if llama-quantize must be built")
    ap.add_argument("--gguf", default="", help="time: the GGUF to serve")
    ap.add_argument("--drafter", action="store_true", help="convert: also fetch the pinned DSpark drafter and convert it")
    ap.add_argument("--spec", choices=("",) + SPEC_TYPES, default="", help="time: the fork's speculative decoding, if any")
    ap.add_argument("--draft", default="", help="time: the drafter GGUF for draft-dspark")
    ap.add_argument("--ngram-n", type=int, default=NGRAM_N)
    ap.add_argument("--ngram-m", type=int, default=NGRAM_M)
    ap.add_argument("--draft-n-max", type=int, default=DSPARK_N_MAX)
    ap.add_argument("--tolerate-refusal", action="store_true",
                    help="time: a server that exits before it is ready writes refused.json and an empty replies file, exit 0")
    ap.add_argument("--out", default="", help="time: the replies file (docs/log/eval/<row>/standard-replies.jsonl)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--limit", type=int, default=LIMIT, help="time: the first N tasks of each set (the latency probe's 20)")
    ap.add_argument("--max-tokens", type=int, default=G.MAX_NEW_TOKENS,
                    help="time: n_predict, the HF row's allowance: codegen's 768 for a no-think row (the b1 row ran with no "
                         "--max-new-tokens, its longest reply 711, none cut; jepa-r4's read of 34a00387)")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--ctx", type=int, default=D.CTX)
    ap.add_argument("--cool-at", type=float, default=S1.COOL_AT)
    ap.add_argument("--cool-to", type=float, default=S1.COOL_TO)
    ap.add_argument("--stop-at", type=float, default=S1.STOP_AT)
    ap.add_argument("--max-wait", type=float, default=S1.MAX_WAIT)
    ap.add_argument("--start-below", type=float, default=75.0, help="wait for the CPU to cool below this first")
    ap.add_argument("--hf-row", default=HF_ROW, help="read: the HF batch-1 row the GGUF rows are read against, run the "
                                                     "same day (hit 0's timing found the 11-05 rate gone under the CPU cap)")
    ap.add_argument("--json", default=OUT, help="convert: its record; read: the reading")
    return ap


def tools_path(tools: str) -> Path:
    """The fork's tools directory as an absolute path: a relative ``--tools runs/dory`` (the configs' spelling) joined
    with the converter's script path and run with the fork's source as the working directory doubled the path on the
    first run (2026-11-10, hit 1's job 61d6: ``runs/dory/llama.cpp-dory/runs/dory/llama.cpp-dory/convert_hf_to_gguf.py``),
    and the server's library path would have hung on the working directory the same way."""
    p = Path(tools)
    return p if p.is_absolute() else ROOT / p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    args.tools = str(tools_path(args.tools))
    if args.mode == "convert":
        if args.json == OUT:
            args.json = "docs/log/minicpm5-gguf-convert.json"
        return convert_mode(args)
    if args.mode == "time":
        if not args.gguf or not args.out:
            raise SystemExit("--mode time needs --gguf and --out")
        return time_mode(args)
    return read_mode(args)


if __name__ == "__main__":
    sys.exit(main())
