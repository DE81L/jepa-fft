#!/usr/bin/env python3
"""Row A64's floor on the standard coding bars (decision 71, `docs/plan/own-model-code-design.md`, "Bars"): the base
the product ships answering HumanEval+ and MBPP+. Its replies are written for `scripts/codebars.py` to score.

The model is Qwen3-1.7B on Co's weights with every adapter off: the reader's base, as R3 and A38's reference arm run
it (`bench_product.base_think_generate`). Thinking is on at the product's budget, with the same answer allowance,
greedy. Any base A64 trains is read against this, the same way.

The prompt is EvalPlus's own instruction for chat models (`evalplus/provider/utility.py`, `make_raw_chat_prompt`,
read 2026-10-26) around each task's prompt, so the floor can be set beside EvalPlus's published numbers.

The baselines A64 must also beat (the stronger of two, CLAUDE.md): `--thinking off` is the same base answering
directly (`bench_product.base_generate`, EvalPlus's 768-token allowance), the point a latent loop that thinks without
words has to start from. `--model` puts any Hugging Face chat model in its place, such as an off-the-shelf small code
model, in 4-bit with `--nf4`, the way a 3B model fits the laptop.
A `--model` with `--thinking on` is decision 90's THINKING ROW (`docs/plan/frontier-campaign.md`, "Thinking rows",
2026-10-30): the same `bench_product.base_think_generate` call as the shipped base's, so the same template switch
(``enable_thinking=True``), the same 1,536-token thinking budget closed the same way, and the same answer allowance
after it; `thinking_row_check` refuses a model whose template has no switch or whose tokenizer cannot take the budget.

The laptop: `thermal_probe.ThermalGovernor` on every decoded token, and a55_simple's `Guard` between batches. Each
reply is appended as it is made, and `--resume` goes on from the file.

Best-of-N's draw (decision 90's (B), `docs/plan/frontier-campaign.md`): `--samples N` above 1 writes N answers a task
to a file of its own, a header line and then one line a (task, sample), so no reader of a replies file can take it
for one. Sample 1 is the model's greedy reply from its own bar run (`--greedy-from`, the board's file, so the floor
is the board's pass@1). Samples 2..N come from codeagent's RS sampler at its decoding (T 0.7, top-p 0.8, top-k 20).
They are drawn `--sample-batch` at a time, all one task's, each sub-batch under a seed fixed by the run's seed, the
task and the sub-batch's first sample. Each sub-batch is written as it is drawn, and `--resume` draws only what is
missing. The header says what the draw is and the lines how far it has got, so a draw made to N=4 (the campaign's
cost gate) goes on to 16 in the same file. `scripts/bestofn.py` selects and scores them. At the default
`--samples 1` nothing above changes.

    python3 scripts/relay_submit.py --sync job configs/a64-base-codebars.json
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a55_simple as S1  # noqa: E402  the checkpoint, the thermal guards
import base_search_read as BSR  # noqa: E402  the task set by id, for the answer stop's entry points
import codebars as CB  # noqa: E402  the pinned task sets

INSTRUCTION = ("Please provide a self-contained Python script that solves the following problem in a markdown code "
               "block:\n```\n{prompt}\n```")
OUT = "docs/log/a64-base-replies.jsonl"
MAX_NEW_TOKENS = 768                                  # EvalPlus's own allowance for a direct answer
SAMPLES_KEY = "bestofn_samples"                       # a samples file's header line: no task_id for a replies reader
SAMPLE_BATCH, SAMPLE_SEED = 5, 0                      # best-of-N's sub-batch (a few fit 6 GB beside a 4B) and seed
# A hub model's pinned revision. A load by name follows the repo's main, and the cache follows the last ONLINE load:
# on 2026-11-09 OpenBMB pushed a README-only commit to openbmb/MiniCPM5-2B (weights, tokenizer, template and config
# byte-identical: the Hub's file hashes for both revisions), an online tokenizer load on the laptop then moved the
# cache's refs/main to a snapshot holding the tokenizer alone, and every offline model load by name failed ("does not
# appear to have a file named pytorch_model.bin or model.safetensors": G3 at ~10x's smoke, 2026-11-10). The pin is the
# snapshot every committed row and every GGUF of this model was made from (docs/log/minicpm5-gguf-convert*.json).
# The weight-space pair (note 38) is pinned too: a pair whose edited checkpoint were silently re-uploaded would
# read P3 true by construction (its cold read, 2026-11-27).
REVISIONS = {"openbmb/MiniCPM5-2B": "f97400052a43d642bbc6e9975e2397e3ae6a6b52",
             "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
             "RikiyaT/Qwen3.5-0.8B-weight-space-programming": "d1671a178705bcab7644806d23c535517f35723b",
             "ai-forever/OrbitLM-1.8B-Thinking": "be068d7957749710f789fdab5d877e46c78d2ac9"}
# A model that ships its own modelling code loads with it trusted, and as its card says: OrbitLM-1.8B-Thinking
# (model type "ouro"; a comparand on the board, docs/plan/orbitlm-pair-claim.md; its pre-build read of 2026-11-27
# found the two files reading no file and making no call). The pin covers the weights, the tokenizer and both .py
# files. `early_exit_threshold` None runs all four passes, as the card's example does; the head and the exit gate
# stay unquantized; the card's example switches the cuDNN attention kernel off; `use_kernels` False keeps the hub
# kernels off, so the file's one hub-backed decorator (its RMSNorm) pulls no compiled code at its first call; and
# its prompts open with the token that opened every dialogue in its training, which its template does not write and
# the board's path does not add. The code was read before it was first run (2026-11-27, at that sha): the two
# files import the standard library, torch and transformers and, for an attention path this row never selects,
# the optional `kernels` package; they open no file, start no process and make no call.
ORBIT = "ai-forever/OrbitLM-1.8B-Thinking"
REMOTE = {ORBIT: {"trust_remote_code": True, "early_exit_threshold": None, "use_kernels": False}}
UNQUANTIZED = {ORBIT: ["lm_head", "early_exit_gate"]}
PREFIX = {ORBIT: "<|endoftext|>"}


def pinned(name: str) -> dict:
    """``from_pretrained``'s revision argument for a model named in `REVISIONS`; nothing for any other name or folder."""
    return {"revision": REVISIONS[name]} if name in REVISIONS else {}


def prefix_renders(tok, prefix: str):
    """The tokenizer's own `apply_chat_template`, wrapped so that a rendered prompt (text, not token ids) opens with
    `prefix`: the card's requirement, for that model alone. The tokenizer object itself stays, so every other call
    on it is the library's."""
    render = tok.apply_chat_template

    def prefixed(*args, **kwargs):
        text = render(*args, **kwargs)
        if isinstance(text, str) and kwargs.get("tokenize", False) is False:
            return prefix + text
        return text
    tok.apply_chat_template = prefixed
    return tok


class Plain:
    """Any Hugging Face chat model where `bench_product.base_generate` expects the reader: it has no adapters, so
    turning them off changes nothing. A model named in `REVISIONS` loads at that revision, tokenizer and weights; a
    model named in `REMOTE` trusts its own code and loads as its card says."""

    def __init__(self, name: str, device: str, *, nf4: bool = False) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        at = pinned(name)
        self.tok = AutoTokenizer.from_pretrained(name, **at, **({"trust_remote_code": True} if name in REMOTE else {}))
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=torch.bfloat16,
                                                        **({"llm_int8_skip_modules": list(UNQUANTIZED[name])}
                                                           if name in UNQUANTIZED else {})),
              "device_map": {"": device}} if nf4 else {}
        lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **at, **kw, **REMOTE.get(name, {}))
        self.lm = (lm if nf4 else lm.to(device)).eval()
        self.device = device
        if name in REMOTE:
            torch.backends.cuda.enable_cudnn_sdp(False)
        if name in PREFIX:
            self.tok = prefix_renders(self.tok, PREFIX[name])

    def adapters_off(self):
        return contextlib.nullcontext()


def say(message: str) -> None:
    print(f"[codegen] {message}", flush=True)


def prompts_of(names: list[str], limit: int = 0) -> list[dict]:
    """Every task of ``names`` in its release's order (the first ``limit`` of each with --limit), with its prompt."""
    out = []
    for name in names:
        rows = CB.load(name)
        for t in rows[:limit] if limit else rows:
            out.append({"set": name, "task_id": t["task_id"], "prompt": INSTRUCTION.format(prompt=t["prompt"].strip())})
    return out


def prompts_file(path: Path) -> list[dict]:
    """Any other prompt set on the same footing (A64's code-with-memory floor and ceiling, `scripts/codemem_gen.py`):
    a JSONL of rows with a unique ``task_id`` and a ``prompt``, asked as written. Every other field is carried
    through to the reply's line."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]
    bad = [i for i, r in enumerate(rows) if not isinstance(r.get("task_id"), str) or not isinstance(r.get("prompt"), str)]
    if bad:
        raise SystemExit(f"{path}: rows {bad[:5]} need a task_id and a prompt")
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: task_ids repeat ({len(ids) - len(set(ids))} times)")
    return [{"set": "custom", **r} for r in rows]


def thinking_row_check(tok, name: str, budget: int | None = None) -> dict:
    """Decision 90's thinking row (`docs/plan/frontier-campaign.md`, "Thinking rows"): a --model thinks through ITS OWN
    template switch and under the product's budget, or it is refused as a thinking row. Two preconditions, each a
    control that can fail: the template must render a different prompt with ``enable_thinking`` on than off
    (`bench_product.thinking_liveness`, the shipped arm's own control: Qwen3.5 and MiniCPM5 prefill an empty block
    when off, Granite 4.2 a bare one), and the tokenizer must hold ``<think>`` and ``</think>`` as one id each with the
    early-stop text round-tripping (`bridge.think_budget_ids`), or the budget could not close an open block the way
    the product does. A model that fails either is reported as such, never scored as a thinking row. ``prompt_opens``
    records whether the template prefills ``<think>`` when thinking is on (all three of decision 90's rows do); the
    budget reads such a row as open from its first token (`bench_product.prompt_opens_block`)."""
    import bench_product as P
    from jepa.mind.bridge import think_budget_ids

    try:
        live = P.thinking_liveness(tok)
    except SystemExit as exc:
        raise SystemExit(f"thinking row refused for {name}: {exc}") from None
    try:
        open_id, close_id, early = think_budget_ids(tok)
    except ValueError as exc:
        raise SystemExit(f"thinking row refused for {name}: {exc}") from None
    return {"switch": "enable_thinking", "off_tail": live["off_tail"], "on_tail": live["on_tail"],
            "prompt_opens": P.prompt_opens_block(live["on_tail"]),   # the template prefills <think>: the budget reads it
            "think_ids": [open_id, close_id], "early_stop_ids": len(early), "budget": budget or P.THINK_BUDGET_TOKENS,
            "answer_allowance": P.BASE_MAX_NEW_TOKENS}


def thinking_row_live(model, name: str) -> dict:
    """The generation half of the thinking row's check, `thinking_row_check`'s other half: the reference arm's own
    liveness control (`bench_product.ref_think_liveness`) generated through this model at an 8-token budget must
    come back with its block closed by the budget. A template that renders a switch and a tokenizer with the right
    ids can still leave the budget blind (a prompt-opened block was, until 2026-10-30); this is the control that
    fails then, before any task is asked."""
    import bench_product as P

    try:
        return P.ref_think_liveness(model)
    except SystemExit as exc:
        raise SystemExit(f"thinking row refused for {name}: {exc}") from None


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    # "\n" alone, never splitlines(): a reply can hold U+0085 or U+2028 raw (ensure_ascii=False), and splitlines()
    # would cut the JSON there; Qwen3.5-4B wrote one in about 430 episodes (2026-11-03)
    return {json.loads(line)["task_id"] for line in path.read_text(encoding="utf-8").split("\n") if line.strip()}


def decoding_of(args) -> dict | None:
    """The sampled thinking row's decoding (`bench_product.think_decoding`) from the flags; None is greedy."""
    import bench_product as P

    return P.think_decoding(getattr(args, "temperature", None), getattr(args, "top_p", None),
                            getattr(args, "repetition_penalty", None))


def run(args) -> int:
    if getattr(args, "samples", 1) > 1:
        return run_samples(args)
    path = ROOT / args.out
    if path.exists() and not args.resume:
        raise SystemExit(f"{args.out} exists: --resume goes on from it, or move it aside")
    have = done_ids(path) if args.resume else set()
    asked = prompts_file(ROOT / args.prompts_file) if args.prompts_file else \
        prompts_of([n for n in args.sets.split(",") if n], args.limit)
    todo = [t for t in asked if t["task_id"] not in have]

    import bench_product as P

    budget = args.think_budget or P.THINK_BUDGET_TOKENS          # 0: the product's budget, the default path unchanged
    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None and not args.no_guard:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine; pass --no-guard "
                         "only on a machine that is not the laptop (a rented GPU box)")
    if args.model:
        model = Plain(args.model, args.device, nf4=args.nf4)
        if args.thinking == "on":
            say(f"thinking row: {thinking_row_check(model.tok, args.model, budget=budget)}")
            say(f"thinking row, live: {thinking_row_live(model, args.model)}")
    else:
        from jepa.mind.reader import load_reader

        model = load_reader(ROOT / args.checkpoint, device=args.device).model
    governor = S1.governed(model.lm, args)
    decoding = decoding_of(args)                                   # None: greedy, every row before 2026-11-04
    if decoding:
        say(f"sampled thinking row: {decoding}, seed {args.seed} (a batch's draw is fixed by the seed and its first "
            f"task, so a resume re-draws what it re-batches)")

    def generate(prompts, first_task: str | None = None, entries: list | None = None):
        if args.thinking == "on":                                  # the shipped call as it was; a budget only when asked
            extra = {"budget": budget} if args.think_budget else {}
            if decoding:                                           # the sampled row: a card's decoding, a seed a batch
                extra.update(decoding=decoding, seed=sample_seed(args.seed, first_task or "", 0))
            if getattr(args, "repeat_stop", False):                # the repeat-stop attempt: a looping block is closed early
                extra.update(repeat_stop=P.REPEAT_STOP)
            if entries is not None:                                # the answer stop (2026-11-05): the reply ends with its code
                extra.update(answer_stop=entries)
            return P.base_think_generate(model, prompts, **extra)
        return P.base_generate(model, prompts, max_new_tokens=args.max_new_tokens,
                               **({"answer_stop": entries} if entries is not None else {}))
    # the answer stop needs each task's entry point; a task the standard sets do not know is left alone
    stop_tasks = BSR.load_tasks() if getattr(args, "answer_stop", False) else None
    say(f"CPU {S1.start_cool(guard.read, args.start_below)} °C at the start; {len(todo)} tasks to go, {len(have)} done")
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        with open(path, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), args.batch):
                chunk = todo[i:i + args.batch]
                guard.check()
                outs = generate([t["prompt"] for t in chunk], chunk[0]["task_id"],
                                [(stop_tasks.get(t["task_id"]) or {}).get("entry_point") for t in chunk]
                                if stop_tasks is not None else None)
                for t, o in zip(chunk, outs):
                    f.write(json.dumps({**{k: v for k, v in t.items() if k != "prompt"}, "reply": o["reply"],
                                        "think_tokens": o.get("think_tokens"), "new_tokens": o.get("new_tokens"),
                                        "cut": o.get("cut"), "seconds": o.get("seconds"),
                                        **({"answer_stopped": o.get("answer_stopped"), "answer_stop": True}
                                           if stop_tasks is not None else {}),
                                        **({"think_forced": o.get("think_forced"),      # the thinking row's fields alone:
                                            "think_budget": budget,                      # the call's identity, so a
                                            "answer_allowance": P.BASE_MAX_NEW_TOKENS,   # resume is seen to be the same call
                                            **({"decoding": o.get("decoding"), "seed": o.get("seed")} if decoding else {}),
                                            **({"repeat_stopped": o.get("repeat_stopped"), "repeat_stop": o.get("repeat_stop")}
                                               if getattr(args, "repeat_stop", False) else {})}
                                           if args.model and args.thinking == "on" else {}),
                                        **({"model": args.model, "nf4": args.nf4} if args.model else
                                           {"checkpoint": args.checkpoint}),
                                        "thinking": args.thinking}, ensure_ascii=False) + "\n")
                f.flush()
                say(f"{min(i + args.batch, len(todo))}/{len(todo)} tasks; {time.time() - t0:.0f} s; CPU hottest "
                    f"{guard.hottest} °C, {guard.pauses} pauses"
                    + (f"; governor {governor.record()}" if governor is not None and i % (10 * args.batch) == 0 else ""))
    except S1.OVERHEATS as exc:
        say(f"STOPPED: {exc}. The replies so far are in {args.out}; --resume goes on from them.")
        return S1.OVERHEAT_EXIT
    say(f"wrote {args.out} in {time.time() - t0:.0f} s")
    return 0


# =====================================================================================================================
# best-of-N's draw (--samples above 1; decision 90's (B))
# =====================================================================================================================

def sample_seed(seed: int, task_id: str, first: int) -> int:
    """The torch seed of the sub-batch whose first sample is ``first``, fixed by the run's seed, the task and that
    index alone: never by anything a sample scored. sha256, since Python salts hash() per process."""
    digest = hashlib.sha256(f"{seed}:{task_id}:{first}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def chunks(missing: list[int], size: int) -> list[tuple[int, int]]:
    """The sub-batches that draw ``missing`` (sorted sample indices, all >= 2): each run of consecutive indices cut
    into pieces of at most ``size`` from its first index. An unbroken draw is one run, 2..N. A stopped run loses
    whole sub-batches, so its resume cuts them as the unbroken run did. An extended one (the cost gate's N=4, then
    16) draws only the samples it lacks, never one twice."""
    out, i = [], 0
    while i < len(missing):
        j = i
        while j + 1 < len(missing) and missing[j + 1] == missing[j] + 1 and missing[j + 1] - missing[i] < size:
            j += 1
        out.append((missing[i], missing[j]))
        i = j + 1
    return out


def read_draw(path: Path) -> tuple[dict | None, list[dict], int]:
    """A samples file as (its header, its rows, the bytes its complete lines take). A last line with no newline is a
    write the run was stopped in the middle of: it is not read, and a resume cuts it off before appending."""
    data = path.read_bytes() if path.exists() else b""
    end = data.rfind(b"\n") + 1
    lines = [json.loads(line) for line in data[:end].decode("utf-8").split("\n") if line.strip()]
    if not lines:
        return None, [], end
    if not isinstance(lines[0], dict) or set(lines[0]) != {SAMPLES_KEY}:
        raise SystemExit(f"{path} is not a samples file: its first line is not a {SAMPLES_KEY} header")
    return lines[0][SAMPLES_KEY], lines[1:], end


def greedy_rows(path: Path, args, asked: list[dict]) -> dict[str, dict]:
    """Sample 1 of every task: the model's own greedy reply from its bar run (codegen at --samples 1), so the floor is
    the board's own pass@1. Rows another model, quantisation or thinking mode wrote are refused, as are rows longer
    than this run's allowance, and a task with no reply. A task answered twice keeps its last reply, as codebars
    reads the file."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()] if path.exists() else []
    if not rows:
        raise SystemExit(f"{path}: no greedy replies; the model's bar run (codegen at --samples 1) comes first")
    want = {**({"model": args.model, "nf4": args.nf4} if args.model else
               {"model": None, "checkpoint": args.checkpoint}), "thinking": args.thinking}
    bad = [r.get("task_id") for r in rows if any(r.get(k) != v for k, v in want.items())]
    if bad:
        raise SystemExit(f"{path}: {len(bad)} replies (the first {bad[0]}) are not {want}'s own")
    if args.thinking == "on":                                 # a thinking row's allowance is its budget and answer
        import bench_product as P

        budget = args.think_budget or P.THINK_BUDGET_TOKENS
        off = [r.get("task_id") for r in rows
               if r.get("think_budget") != budget or r.get("answer_allowance") != P.BASE_MAX_NEW_TOKENS]
        if off:
            raise SystemExit(f"{path}: {len(off)} replies (the first {off[0]}) were not thought at budget {budget} "
                             f"with the {P.BASE_MAX_NEW_TOKENS} answer allowance, so they are another row's")
    else:
        long = [r.get("task_id") for r in rows if (r.get("new_tokens") or 0) > args.max_new_tokens]
        if long:
            raise SystemExit(f"{path}: {len(long)} replies (the first {long[0]}) are longer than --max-new-tokens "
                             f"{args.max_new_tokens}, so they were drawn at another allowance")
    got = {r["task_id"]: r for r in rows}
    missing = [t["task_id"] for t in asked if t["task_id"] not in got]
    if missing:
        raise SystemExit(f"{path} has no reply for {len(missing)} tasks (the first {missing[0]}): complete it with "
                         "codegen --resume")
    return got


def draw(chat, prompt: str, k: int, seed: int) -> list[dict]:
    """``k`` answers to one prompt in one sub-batch under one seed, from codeagent's RS sampler (`codeagent.Chat`) at
    its decoding: the greedy answer's own template, stops and allowance, with sampling on. The rows are one prompt
    repeated, so none is padded."""
    t0 = time.time()
    replies = chat.reply([{"messages": [{"role": "user", "content": prompt}]}] * k, seed=seed)
    seconds = round((time.time() - t0) / max(1, k), 3)
    return [{"reply": r, "cut": bool(c), "seconds": seconds} for r, c in zip(replies, chat.cuts)]


def draw_think(model, prompt: str, k: int, seed: int, decoding: dict, budget: int, repeat_stop: bool = False) -> list[dict]:
    """The stack row's draw (2026-11-04, frontier-campaign.md 'The stack row'): ``k`` THINKING answers to one prompt in
    one sub-batch under one seed, through the thinking row's own call (`bench_product.base_think_generate`: the
    model's template switch, the budget, the shipped answer allowance) with a card's decoding laid over it, the
    sampled thinking row's; ``repeat_stop`` adds the repeat-stop attempt's early close. The rows are one prompt
    repeated, so none is padded; each keeps its think fields."""
    import bench_product as P

    t0 = time.time()
    outs = P.base_think_generate(model, [prompt] * k, **({"budget": budget} if budget else {}), decoding=decoding, seed=seed,
                                 **({"repeat_stop": P.REPEAT_STOP} if repeat_stop else {}))
    seconds = round((time.time() - t0) / max(1, k), 3)
    return [{"reply": o["reply"], "cut": o["cut"], "seconds": seconds, "new_tokens": o["new_tokens"],
             "think_forced": o["think_forced"], "think_tokens": o["think_tokens"],
             **({"repeat_stopped": o.get("repeat_stopped")} if repeat_stop else {})} for o in outs]


def run_samples(args) -> int:
    """Best-of-N's draw (this script's docstring): the header, sample 1 of every task from --greedy-from, then the
    missing samples of 2..N task by task, a sub-batch at a time, each written as it is drawn. A resume must be the
    same draw (the header in full); --samples may grow, which extends it. The model loads only when something is
    left to draw."""
    import codeagent as A                    # the RS arm's sampler and decoding; here, as codeagent imports this file
    import bench_product as P

    thinking = args.thinking == "on"                         # the stack row: a thinking draw at a card's decoding
    decoding = decoding_of(args)
    budget = args.think_budget or P.THINK_BUDGET_TOKENS
    path, src = ROOT / args.out, ROOT / args.greedy_from
    if path.exists() and not args.resume:
        raise SystemExit(f"{args.out} exists: --resume goes on from it, or move it aside")
    asked = prompts_of([n for n in args.sets.split(",") if n], args.limit)
    greedy = greedy_rows(src, args, asked)
    fields = {"model": args.model, "nf4": args.nf4} if args.model else {"checkpoint": args.checkpoint}
    head = {**fields, "thinking": args.thinking, "max_new_tokens": args.max_new_tokens, "seed": args.seed,
            "decoding": decoding if thinking else A.DECODING, "greedy_from": args.greedy_from,   # what the draw is,
            "greedy_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "sets": args.sets,   # not how far
            "limit": args.limit,
            **({"think_budget": budget, "answer_allowance": P.BASE_MAX_NEW_TOKENS,
                "repeat_stop": P.REPEAT_STOP if getattr(args, "repeat_stop", False) else None} if thinking else {})}
    old, rows, end = read_draw(path)
    if old is not None and old != head:
        raise SystemExit(f"{args.out} was drawn as {old}, not {head}")
    have = {(r["task_id"], r["sample"]) for r in rows}
    if path.exists() and end < path.stat().st_size:
        say(f"{args.out}: its last line was cut in the middle of a write; dropped, and drawn again")
        os.truncate(path, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        if old is None:
            f.write(json.dumps({SAMPLES_KEY: head}, ensure_ascii=False) + "\n")
        f.write("".join(json.dumps({"task_id": t["task_id"], "set": t["set"], "sample": 1,
                                    "reply": greedy[t["task_id"]]["reply"], "drawn": "greedy", "seed": None,
                                    "chunk": None, "cut": greedy[t["task_id"]].get("cut"),
                                    "new_tokens": greedy[t["task_id"]].get("new_tokens"),
                                    "seconds": greedy[t["task_id"]].get("seconds"), **fields,
                                    "thinking": args.thinking,
                                    **({"think_forced": greedy[t["task_id"]].get("think_forced"),
                                        "think_tokens": greedy[t["task_id"]].get("think_tokens")} if thinking else {})},
                                   ensure_ascii=False) + "\n"
                        for t in asked if (t["task_id"], 1) not in have))
    todo = [(t, chunk) for t in asked for chunk in chunks([k for k in range(2, args.samples + 1)
                                                            if (t["task_id"], k) not in have], args.sample_batch)]
    if not todo:
        say(f"{args.out}: every task has its {args.samples} samples; nothing to draw")
        return 0

    guard = S1.Guard(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, max_wait=args.max_wait)
    if guard.read() is None and not args.no_guard:
        raise SystemExit("no CPU temperature sensor here, so the guard cannot protect this machine; pass --no-guard "
                         "only on a machine that is not the laptop (a rented GPU box)")
    if args.model:
        model = Plain(args.model, args.device, nf4=args.nf4)
    else:
        from jepa.mind.reader import load_reader

        model = load_reader(ROOT / args.checkpoint, device=args.device).model
    governor = S1.governed(model.lm, args)
    chat = None if thinking else A.Chat(model, batch=args.sample_batch, max_new_tokens=args.max_new_tokens)
    tasks = len({t["task_id"] for t, _ in todo})
    say(f"CPU {S1.start_cool(guard.read, args.start_below)} °C at the start; {len(todo)} sub-batches of at most "
        f"{args.sample_batch} samples to draw, for {tasks} tasks"
        + (f"; thinking at budget {budget}, decoding {decoding}" if thinking else ""))
    t0, done = time.time(), 0
    try:
        with open(path, "a", encoding="utf-8") as f:
            for i, (t, (lo, hi)) in enumerate(todo):
                guard.check()
                seed = sample_seed(args.seed, t["task_id"], lo)
                got = (draw_think(model, t["prompt"], hi - lo + 1, seed, decoding, args.think_budget,
                                  repeat_stop=bool(getattr(args, "repeat_stop", False))) if thinking
                       else draw(chat, t["prompt"], hi - lo + 1, seed))
                if len(got) != hi - lo + 1:
                    raise RuntimeError(f"{t['task_id']}: {len(got)} answers came back for samples {lo}..{hi}")
                f.write("".join(json.dumps({"task_id": t["task_id"], "set": t["set"], "sample": k,
                                            "reply": o["reply"], "drawn": "sampled", "seed": seed, "chunk": [lo, hi],
                                            "cut": o["cut"], "seconds": o["seconds"], **fields,
                                            "thinking": args.thinking,
                                            **{key: o[key] for key in ("new_tokens", "think_forced", "think_tokens") if key in o}},
                                           ensure_ascii=False) + "\n"
                                for k, o in zip(range(lo, hi + 1), got) if (t["task_id"], k) not in have))
                f.flush()
                if i + 1 == len(todo) or todo[i + 1][0]["task_id"] != t["task_id"]:
                    done += 1
                    say(f"{done}/{tasks} tasks drawn; {time.time() - t0:.0f} s; CPU hottest {guard.hottest} °C, "
                        f"{guard.pauses} pauses"
                        + (f"; governor {governor.record()}" if governor is not None and done % 10 == 0 else ""))
    except S1.OVERHEATS as exc:
        say(f"STOPPED: {exc}. The samples so far are in {args.out}; --resume goes on from them.")
        return S1.OVERHEAT_EXIT
    say(f"wrote {args.out} in {time.time() - t0:.0f} s")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", default="humanevalplus,mbppplus")
    ap.add_argument("--prompts-file", default="", help="in place of --sets: a JSONL of {task_id, prompt, ...} asked "
                                                       "as written (A64's code-with-memory arms)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--checkpoint", default=S1.CHECKPOINT, help="Co's weights: the reader's base, adapters off")
    ap.add_argument("--model", default="", help="a Hugging Face chat model in the base's place (a baseline)")
    ap.add_argument("--nf4", action="store_true", help="--model in 4-bit (bitsandbytes NF4)")
    ap.add_argument("--thinking", choices=("on", "off"), default="on",
                    help="on: the shipped base's thinking at the product's budget; off: a direct answer")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS, help="--thinking off: the answer's allowance")
    ap.add_argument("--think-budget", type=int, default=0,
                    help="--model --thinking on: the thinking budget in tokens, closed the way the product closes it; "
                         "0 is the product's own (bench_product.THINK_BUDGET_TOKENS, 1,536), every thinking row's "
                         "default. Another budget is another row, named for it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="the first N tasks of each set only (a smoke)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cool-at", type=float, default=S1.COOL_AT)
    ap.add_argument("--cool-to", type=float, default=S1.COOL_TO)
    ap.add_argument("--stop-at", type=float, default=S1.STOP_AT)
    ap.add_argument("--max-wait", type=float, default=S1.MAX_WAIT)
    ap.add_argument("--read-every", type=float, default=0.5, help="the per-token governor's read interval, seconds")
    ap.add_argument("--start-below", type=float, default=0.0)
    ap.add_argument("--no-guard", action="store_true", help="no per-token governor (never on the laptop)")
    ap.add_argument("--samples", type=int, default=1,
                    help="1: one greedy reply a task, the bar's file. Above 1: best-of-N's draw (decision 90, (B)) "
                         "in a file of its own, sample 1 the greedy reply from --greedy-from, the rest at codeagent's "
                         "decoding")
    ap.add_argument("--greedy-from", default="", help="--samples above 1: the model's own bar replies, its sample 1")
    ap.add_argument("--sample-batch", type=int, default=None,
                    help=f"--samples above 1: how many of one task's samples are drawn together (default "
                         f"{SAMPLE_BATCH}), the VRAM knob; --batch is the greedy run's")
    ap.add_argument("--seed", type=int, default=None,
                    help=f"--samples above 1: the draw's seed (default {SAMPLE_SEED}); also the sampled thinking row's")
    ap.add_argument("--temperature", type=float, default=None,
                    help="a --model --thinking on row at --samples 1 SAMPLED at this temperature (with --top-p and "
                         "--repetition-penalty: a model card's decoding; MiniCPM5's is 1.0, 0.95, 1.05); unset, greedy, "
                         "as every row before 2026-11-04. A sampled row is a row of its own, named for it")
    ap.add_argument("--top-p", type=float, default=None, help="the sampled thinking row's nucleus; see --temperature")
    ap.add_argument("--repetition-penalty", type=float, default=None,
                    help="the sampled thinking row's repetition penalty (1 is none); see --temperature")
    ap.add_argument("--repeat-stop", action="store_true",
                    help="a --model --thinking on row (greedy or sampled, --samples 1 or a thinking draw): close a think "
                         "block early when its last tokens have fallen into a repetition loop "
                         "(bench_product.repeat_detector at REPEAT_STOP); the repeat-stop attempt of 2026-11-04. A row of "
                         "its own, named for it; unset, nothing is read before the budget")
    ap.add_argument("--answer-stop", action="store_true",
                    help="end each reply at the first main-guard line after the entry point's def in the first python "
                         "block that defines it, else when that block's fence closes (bench_product.answer_stop_criteria, "
                         "jepa-r4's answer anatomy of 2026-11-05): the scorer drops what the stop drops, so pass@1 is the "
                         "row's own and only its seconds move. Greedy rows (--samples 1), thinking on or off. Off, the "
                         "call is byte for byte as before")
    args = ap.parse_args(argv)
    if args.answer_stop and args.samples > 1:
        raise SystemExit("--answer-stop is for the greedy rows (--samples 1); best-of-N's draw does not take it yet")
    # --model with --thinking on is decision 90's thinking row (`thinking_row_check` holds it to the product's budget);
    # until 2026-10-30 it was refused here, since thinking was the shipped base's alone.
    if args.nf4 and not args.model:
        raise SystemExit("--nf4 loads a --model in 4-bit; the shipped base runs as it ships")
    if args.samples < 1:
        raise SystemExit("--samples is 1, the bar's greedy reply, or more, best-of-N's draw")
    if args.repeat_stop and not (args.model and args.thinking == "on"):
        raise SystemExit("--repeat-stop closes a --model's THINKING block early (--thinking on); the no-think bar and the "
                         "shipped base have no block to close")
    sampled = decoding_of(args) is not None                     # the sampled thinking row (--temperature and friends)
    if args.samples == 1:
        if args.greedy_from or args.sample_batch is not None or (args.seed is not None and not sampled):
            raise SystemExit("--greedy-from, --sample-batch and --seed are best-of-N's draw's (--samples above 1); "
                             "--seed is also the sampled thinking row's, with --temperature, --top-p or "
                             "--repetition-penalty")
        if sampled:
            if not (args.model and args.thinking == "on"):
                raise SystemExit("--temperature, --top-p and --repetition-penalty sample a --model's THINKING row "
                                 "(--thinking on); the no-think bar and the shipped base decode greedily, as they did")
            args.seed = SAMPLE_SEED if args.seed is None else args.seed
        return run(args)
    if sampled and args.thinking == "off":
        raise SystemExit("best-of-N draws at codeagent's decoding; --temperature, --top-p and --repetition-penalty are "
                         "the sampled thinking row's (--samples 1) or the stack row's thinking draw (--thinking on)")
    if not args.greedy_from:
        raise SystemExit("--samples above 1 takes sample 1 from the model's own bar replies: name them --greedy-from")
    if args.prompts_file:
        raise SystemExit("best-of-N draws HumanEval+ and MBPP+ (--sets), which bestofn scores, not a --prompts-file")
    if args.thinking == "on" and not sampled:
        raise SystemExit("best-of-N draws without thinking (--thinking off), at codeagent's decoding; a thinking row "
                         "is a row of its own, and the stack row's THINKING draw names its decoding (--temperature, "
                         "--top-p, --repetition-penalty: a card's), with sample 1 the greedy thinking reply")
    if args.thinking == "on" and not args.model:
        raise SystemExit("the stack row's thinking draw samples a --model's thinking row")
    if not args.out.endswith("samples.jsonl") or (ROOT / args.out).resolve() == (ROOT / args.greedy_from).resolve():
        raise SystemExit(f"--samples above 1 writes a file of its own named for what it is (...samples.jsonl), never "
                         f"a replies file such as --greedy-from; got --out {args.out}")
    args.sample_batch = SAMPLE_BATCH if args.sample_batch is None else args.sample_batch
    args.seed = SAMPLE_SEED if args.seed is None else args.seed
    if args.sample_batch < 1:
        raise SystemExit("--sample-batch is at least 1")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
