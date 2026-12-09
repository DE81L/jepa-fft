#!/usr/bin/env python3
"""Row A64's code run (decision 71; research note 31 §3b; note 32): the looped retrofit trained on code, outcome only,
on the funded box once the pilot (`scripts/a64_retrofit.py`) has passed.

Code has no per-loop labels, so this follows retrofit-recurrence's recipe (arxiv 2511.07384) on the pilot's wrapper.
Each step draws its loop count as r = 1 + Poisson(e^τ), τ ~ N(log(m − 1) − σ²/2, σ), so the mean is m. m ramps from 1
loop to --loops-mean on the paper's 1 − sqrt staircase over the first quarter of the run. Gradients run through the
last 8 loops only. The loss is next-token cross-entropy at the last loop, over windows of --seq-len tokens from
codedata's shards: code at --code-share, FineWeb-Edu the rest. The head is applied in checkpointed chunks, so the
151k-word logits never sit in memory whole.

What trains is the pilot's adapter (rank-16 LoRA on the looped block, and the bridge) with AdamW. With --train block it
is the whole looped block, with Muon on its matrices as the paper does; the pilot's verdict decides which. The base is
the user's call (decision 71), and the baselines (decision 73) inform it. The block's span is the pilot's quarters of
the depth: 6 and 18 of Qwen2.5-0.5B's 24 layers, 7 and 21 of a 28-layer base.

The reading, every --eval-every steps and at the end, uses held-out windows no step draws (the tail of the last code
shard), against the base in one pass with the adapters off:
- next-token loss at 1, 2 and 4 loops. A loop that learned anything lowers it below loop one's;
- the decoration mutant at 4 loops, the state put back to the prelude's output before the last loop. It must raise
  the loss, or the loops are decoration;
- loop one against the base: what the adapter costs the plain pass.
These are point readings without a noise floor. They track the run; the code bars decide it.
`--mode generate` answers the code bars (HumanEval+ and MBPP+, thinking off, as `codegen.py` asks them) at 1, 2 and 4
loops, one replies file a loop count, for `codebars --mode score`. Decoding keeps a KV cache for each loop's pass
through the block, and matches uncached decoding token for token (tested).

Before the full run on a new GPU, a short smoke at `--loops-fixed 12` reads the peak VRAM and the throughput with
the full 8-loop gradient graph, which the draws reach over a run. The pilot's batch-1 smoke bounds neither. Block
mode needs its own smoke first: its weights train in the base's bf16, and Muon's Newton-Schulz step has not been
run at that precision here.

    .venv/bin/python scripts/a64_coderun.py --steps 20 --loops-fixed 12 --eval-every 20 --work runs/a64-vram \
        --out runs/a64-vram.json --device cuda                                  # the VRAM smoke
    .venv/bin/python scripts/a64_coderun.py --data runs/a64-data --device cuda
    .venv/bin/python scripts/a64_coderun.py --mode generate --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a60c_pretrain as PT  # noqa: E402  Windows: seeded windows over token shards
import a64_retrofit as R  # noqa: E402  the looped wrapper

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
SEQ_LEN, BATCH, MICRO = 1024, 16, 4
LOOPS_MEAN, SIGMA, RAMP, GRAD_LAST, LOOP_CAP = 2, 0.5, 0.25, 8, 16
STAGE_MIX, TURN_END = 0.3, "<|im_end|>"             # the staged curriculum's share of earlier counts; the chat turn's end
HELD_OUT, EVAL_LOOPS, CHUNK = 128, (1, 2, 4), 256
LR = {"adapter": 2e-4, "block": 1e-3}
WARM, DECAY = 0.01, 0.10                              # warmup-stable-decay, the paper's schedule
OUT = "docs/log/a64-coderun.json"
WORK = "runs/a64-coderun"
OVERHEAT_EXIT = 3                                      # a55_simple's: stopped on heat, the last completed step saved
SEPARATOR = "<|endoftext|>"                            # codedata.EOT: how the training shards end a document


def say(message: str) -> None:
    print(f"[a64-coderun] {message}", flush=True)


# =====================================================================================================================
# the curriculum (no torch)
# =====================================================================================================================

def scheduled_mean(step: int, total: int, target: float = LOOPS_MEAN, ramp: float = RAMP) -> int:
    """The paper's 1 − sqrt staircase: ceil(target · (1 − sqrt(1 − step / warm))) over the first ``ramp`` of the run,
    then ``target``; never under one loop."""
    warm = max(1.0, ramp * total)
    return max(1, math.ceil(target * (1 - math.sqrt(1 - min(step / warm, 1.0)))))


def draw_loops(mean: float, rng: np.random.Generator, sigma: float = SIGMA, cap: int = LOOP_CAP) -> int:
    """r = 1 + Poisson(e^τ), τ ~ N(log(mean − 1) − σ²/2, σ): Huginn's Poisson-lognormal, mean ``mean``, at most
    ``cap``. A mean of one loop is one loop."""
    extra = mean - 1
    if extra <= 0:
        return 1
    tau = rng.normal(math.log(extra) - sigma ** 2 / 2, sigma)
    return int(min(cap, 1 + rng.poisson(math.exp(tau))))


def staged_loops(step: int, total: int, top: int, rng: np.random.Generator, ramp: float = RAMP,
                 mix: float = STAGE_MIX) -> int:
    """Coconut's staged curriculum in place of the mean ramp (`docs/plan/loop-fix-build.md`, fix 2): stage s runs the
    loop count s, and the stages 1..``top`` take equal shares of the first ``ramp`` of the run, after which the run
    stays at ``top``. In every stage a share ``mix`` of the steps draws an EARLIER count instead, uniformly, so a
    count once learned keeps being trained (Coconut mixes earlier stages back in at a fixed probability; the mini
    ramped the mean on an undertrained model and never asked for a terminating answer at each count in turn)."""
    warm = max(1.0, ramp * total)
    stage = min(top, 1 + int(top * min(step / warm, 1.0 - 1e-9)))
    if stage > 1 and rng.random() < mix:
        return int(rng.integers(1, stage))
    return stage


def exit_weights(loops: int, kind: str) -> list[float]:
    """How the loss at each exit 1..``loops`` is weighted when every exit is read (`--loss-at all`): ``uniform``, or
    ``linear`` (exit t weighs t, so the deepest exit carries most but the shallow ones never go untrained). They sum
    to one. ``last`` weighs only the last: the mini's objective."""
    if kind == "last":
        return [0.0] * (loops - 1) + [1.0]
    raw = [1.0] * loops if kind == "uniform" else [float(t) for t in range(1, loops + 1)]
    s = sum(raw)
    return [w / s for w in raw]


def lr_at(step: int, total: int, peak: float, warm: float = WARM, decay: float = DECAY) -> float:
    """Warmup-stable-decay: a linear rise over the first ``warm``, flat, then a linear fall to zero over the last
    ``decay``."""
    w, d = max(1, round(warm * total)), max(1, round(decay * total))
    if step < w:
        return peak * (step + 1) / w
    if step >= total - d:
        return peak * max(0.0, (total - step) / d)
    return peak


def split_for(layers: int) -> tuple[int, int]:
    """The pilot's quarters of the depth: (6, 18) of 24 layers."""
    return round(layers / 4), round(3 * layers / 4)


# =====================================================================================================================
# the data (no torch)
# =====================================================================================================================

class Data:
    """codedata's shards as windows: code and text drawn at ``code_share`` by a generator keyed by the step, so a
    resumed run (`seek`) draws exactly the windows a straight run would. The last code shard's tail is held out."""

    def __init__(self, root: Path, seq_len: int, seed: int, code_share: float, held_out: int = HELD_OUT,
                 turn_ends: tuple[int, int] | None = None, turn_wrap: tuple[int, int, tuple[int, ...]] | None = None) -> None:
        """``turn_ends`` = (separator id, turn-end id): every document separator in a window becomes the chat
        turn's end (`docs/plan/loop-fix-build.md`, fix 1, the training half), so each loop count is trained to end a
        text with the token the chat template stops on; the shards are untouched. Held-out windows keep the shards'
        own separator, so the reading is the same with or without it.

        ``turn_wrap`` = (separator id, turn-end id, the assistant turn's opener ids) is fix 1 in the form that keeps
        the turn structure (the Read of 2026-11-10: ``turn_ends`` alone taught G4's model that the turn's end is
        followed by raw code, and its assistant turn then opened a raw document instead of answering, 0 of 542 at
        every loop count). Every separator becomes the turn's end FOLLOWED BY the next document's opener
        (``<|im_start|>assistant\\n``), so what follows ``<|im_end|>`` in training is what follows it in a chat, a new
        turn, and each document is an assistant turn that ends where decoding stops. A window grows by the opener's
        length at each separator and is cut back to ``seq_len + 1`` from its end (a few tokens of its tail, at most
        the openers' sum, drop out of training). Held-out windows are untouched here too."""
        if turn_ends is not None and turn_wrap is not None:
            raise ValueError("turn_ends and turn_wrap are two forms of fix 1; one of them")
        self.turn_ends, self.turn_wrap = turn_ends, turn_wrap
        m = json.loads((root / "manifest.json").read_text())
        if m.get("dtype") != "uint32":
            raise SystemExit(f"{root}/manifest.json is not codedata's uint32 shards")
        load = lambda name: np.memmap(root / name, dtype="<u4", mode="r")  # noqa: E731
        code = [load(s["file"]) for s in m["code"]["done"]]
        text = [load(s["file"]) for s in m["text"]["shards"]]
        if not code:
            raise SystemExit("no code shards: run codedata --mode prepare first")
        tail = held_out * seq_len + 1
        if len(code[-1]) <= 2 * tail:
            raise SystemExit("the last code shard is too short to hold out its tail")
        self.held = PT.Windows([code[-1][-tail:]], seq_len, seed)
        code[-1] = code[-1][:-tail]
        self.code, self.text = PT.Windows(code, seq_len, seed), PT.Windows(text, seq_len, seed + 1) if text else None
        self.seed, self.share, self.manifest = seed, code_share if text else 1.0, m
        self.step, self.code_pos, self.text_pos = 0, 0, 0

    def sources(self, step: int, n: int) -> np.ndarray:
        """Which rows of step ``step`` are code (True) and which text."""
        return np.random.default_rng([self.seed, step, 0]).random(n) < self.share

    def seek(self, step: int, n: int) -> None:
        """Where each source stands before step ``step``: its rows in every earlier step, replayed once."""
        self.code_pos = sum(int(self.sources(s, n).sum()) for s in range(step))
        self.step, self.text_pos = step, step * n - self.code_pos

    def batch(self, step: int, n: int) -> np.ndarray:
        """Step ``step``'s ``n`` windows, int64 [n, seq_len + 1], the steps taken in order (`seek` to start
        elsewhere). A source that runs out starts over."""
        if step != self.step:
            raise ValueError(f"step {step} asked for at step {self.step}: seek first")
        pick = self.sources(step, n)
        k = int(pick.sum())
        rows = [self.code.batch(self.code_pos % (len(self.code) - k), k)] if k else []
        if n - k:
            rows.append(self.text.batch(self.text_pos % (len(self.text) - (n - k)), n - k))
        self.step, self.code_pos, self.text_pos = step + 1, self.code_pos + k, self.text_pos + n - k
        out = np.concatenate(rows)
        order = np.argsort(~pick, kind="stable")            # code rows first in ``rows``; put them back in place
        res = np.empty_like(out)
        res[order] = out
        if self.turn_ends is not None:
            res[res == self.turn_ends[0]] = self.turn_ends[1]
        if self.turn_wrap is not None:
            res = wrap_turns(res, *self.turn_wrap)
        return res


def wrap_turns(rows: np.ndarray, sep: int, end: int, opener: tuple[int, ...]) -> np.ndarray:
    """`Data.turn_wrap` on a batch of windows: each separator becomes ``end`` then ``opener``, and each row is cut
    back to its original length from the end. A row with no separator is returned as it was."""
    width = rows.shape[1]
    out = np.empty_like(rows)
    boundary = np.array([end, *opener], dtype=rows.dtype)
    for i, row in enumerate(rows):
        hits = np.flatnonzero(row == sep)
        if not len(hits):
            out[i] = row
            continue
        parts, pos = [], 0
        for h in hits:
            parts.append(row[pos:h])
            parts.append(boundary)
            pos = h + 1
        parts.append(row[pos:])
        out[i] = np.concatenate(parts)[:width]
    return out


# =====================================================================================================================
# training and reading
# =====================================================================================================================

def exits_loss(outs: list, head, targets, weights: list[float]):
    """The weighted sum of each exit's next-token loss (`exit_weights`), exits with weight zero skipped so a
    ``last``-weighted call costs what the mini's did."""
    total = None
    for h, w in zip(outs, weights):
        if w == 0.0:
            continue
        part = chunked_loss(h, head, targets) * w
        total = part if total is None else total + part
    return total


def chunked_loss(hidden, head, targets, chunk: int = CHUNK):
    """Mean next-token cross-entropy, the head applied ``chunk`` positions at a time under checkpointing, so only one
    chunk's logits are ever held."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def part(h, t):
        return F.cross_entropy(head(h).float().flatten(0, 1), t.flatten(), reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, hidden.shape[1], chunk):
        h, t = hidden[:, i:i + chunk], targets[:, i:i + chunk]
        total = total + (checkpoint(part, h, t, use_reentrant=False) if torch.is_grad_enabled() else part(h, t))
    return total / targets.numel()


def held_out_loss(model, windows, *, device, loops: int, reset: bool = False, base: bool = False,
                  micro: int = MICRO) -> float:
    import contextlib

    import torch

    model.eval()
    total = n = 0.0
    with torch.no_grad(), (model.adapters_off() if base else contextlib.nullcontext()):
        for pos in range(0, len(windows), micro):
            w = torch.as_tensor(windows.batch(pos, min(micro, len(windows) - pos)), device=device)
            hs = model(w[:, :-1], loops, at=None, reset_last=reset, last_only=True, head=False)[0]
            total += float(chunked_loss(hs, model.lm.lm_head, w[:, 1:])) * w[:, 1:].numel()
            n += w[:, 1:].numel()
    model.train()
    return round(total / n, 5)


def state_movement(model, windows, *, device, loops: int, micro: int = MICRO) -> list[float]:
    """How far the carried state moves between consecutive loops, the quantity the convergence stop
    (`generate`'s ``halt``) reads: for each transition t → t+1 up to ``loops``, the median over the held-out
    windows' last position of ||s_{t+1} − s_t|| / ||s_t||. The funded run's `--loop-halt` reads its eps from this log
    at the VRAM smoke (`docs/plan/loop-fix-build.md`, "The loop-halt row"), never from the bars."""
    import contextlib

    import torch

    model.eval()
    moved = [[] for _ in range(loops - 1)]
    with torch.no_grad(), contextlib.nullcontext():
        for pos in range(0, len(windows), micro):
            w = torch.as_tensor(windows.batch(pos, min(micro, len(windows) - pos)), device=device)
            _, kept = model(w[:, :-1], loops, at=None, last_only=True, head=False, states=True)
            last = [s[:, -1].float() for s in kept]
            for t in range(loops - 1):
                rel = (last[t + 1] - last[t]).norm(dim=-1) / last[t].norm(dim=-1).clamp_min(1e-6)
                moved[t].extend(rel.tolist())
    model.train()
    return [round(float(np.median(m)), 5) for m in moved]


def reading(model, data: Data, *, device, base: float) -> dict:
    """The held-out losses at each loop count and the mutant at the deepest, beside the base's (``base``, read once
    before any step: with the block trained in place there are no adapters to turn off), and the state's movement
    between loops (`state_movement`)."""
    out = {"base_one_pass": base,
           "loops": {str(k): held_out_loss(model, data.held, device=device, loops=k) for k in EVAL_LOOPS}}
    deep = max(EVAL_LOOPS)
    mutant = held_out_loss(model, data.held, device=device, loops=deep, reset=True)
    out["mutant_reset_at_" + str(deep)] = mutant
    out["state_movement"] = state_movement(model, data.held, device=device, loops=deep)
    # Point readings over 128 windows with no noise floor (a random tiny model moves them by thousandths of a nat):
    # they track the run, and the code bars at each loop count decide it.
    out["loop_gain"] = round(out["loops"]["1"] - out["loops"][str(deep)], 5)
    out["mutant_cost"] = round(mutant - out["loops"][str(deep)], 5)
    out["loop_helps"] = out["loop_gain"] > 0
    out["not_decoration"] = out["mutant_cost"] > 0
    out["loop_one_cost"] = round(out["loops"]["1"] - out["base_one_pass"], 5)
    return out


def pick(logits, sample=None) -> int:
    """The next token: greedy, or with ``sample`` = (temperature, top_p, top_k, generator) a draw made the way
    transformers' sampler makes it, temperature first, then top-k, then top-p (its warpers' order). Codeagent's
    resampled and repaired turns (`scripts/codeagent.py`) draw; the bars decode greedy."""
    import torch

    if sample is None:
        return int(logits.argmax(-1))
    temperature, top_p, top_k, generator = sample
    z = logits.float().reshape(1, -1) / temperature
    if top_k:
        z = z.masked_fill(z < torch.topk(z, min(top_k, z.shape[-1])).values[:, -1:], float("-inf"))
    if top_p < 1.0:
        ordered, order = torch.sort(z, descending=False)
        drop = ordered.softmax(-1).cumsum(-1) <= 1 - top_p
        drop[:, -1] = False                                            # the likeliest token always stays
        z = z.masked_fill(drop.scatter(1, order, drop), float("-inf"))
    return int(torch.multinomial(z.softmax(-1), 1, generator=generator))


def generate(model, ids, loops: int, *, max_new: int, stops, sample=None, halt: float | None = None,
             used: list | None = None) -> list[int]:
    """Decoding through the looped model, read at the last loop, one sequence at a time: greedy, or drawn with
    ``sample`` (`pick`). The prelude and the coda share one KV cache, and each loop's pass through the block keeps
    its own, since the block's keys and values differ by loop.

    ``halt`` is the convergence stop (`docs/plan/loop-fix-build.md`, fix 3; fan-looped-length's "learn to converge",
    popescu-halting-gates' post-hoc readout before any learned gate): the token is read from the first loop whose
    carried state the next loop moved by less than ``halt`` (relative L2, the new position only), else from the
    last. Every loop still runs, so each loop's cache stays whole and the compute is the fixed count's; what the
    stop changes is which loop's state the coda reads, and ``used`` (when given) collects that loop count per token,
    which is what an early exit would have saved."""
    import torch
    from transformers import DynamicCache
    from transformers.masking_utils import create_causal_mask

    m = model.lm.model
    a, b = model.split
    n = len(m.layers)
    if any(k != "full_attention" for k in (getattr(m.config, "layer_types", None) or ())):
        raise SystemExit("a base with sliding-window layers needs their masks here too")
    outer, per_loop = DynamicCache(config=m.config), [DynamicCache(config=m.config) for _ in range(loops)]
    out, x, past = [], ids, 0
    with torch.no_grad():
        for _ in range(max_new):
            h = m.embed_tokens(x)
            pos = torch.arange(past, past + x.shape[1], device=x.device).unsqueeze(0)
            mask = create_causal_mask(config=m.config, inputs_embeds=h, attention_mask=None, past_key_values=outer,
                                      position_ids=pos)
            pe = m.rotary_emb(h, pos)

            def run(y, lo: int, hi: int, cache):
                for i in range(lo, hi):
                    r = m.layers[i](y, attention_mask=mask, position_ids=pos, position_embeddings=pe,
                                    past_key_values=cache, use_cache=True)
                    y = r[0] if isinstance(r, tuple) else r
                return y

            prelude = run(h, 0, a, outer)
            state, read, read_at = prelude, None, loops
            for t in range(loops):
                new = run(state if t == 0 else model.bridge(state, prelude), a, b, per_loop[t])
                if halt is not None and read is None and t > 0:
                    was = state[:, -1].float()
                    moved = (new[:, -1].float() - was).norm() / was.norm().clamp_min(1e-6)
                    if float(moved) < halt:
                        read, read_at = state, t                  # loop t's state had settled; read it
                state = new
            if used is not None:
                used.append(read_at)
            nxt = pick(model.lm.lm_head(m.norm(run(state if read is None else read, b, n, outer))[:, -1]), sample)
            out.append(nxt)
            if nxt in stops:
                break
            past += x.shape[1]
            x = torch.tensor([[nxt]], device=ids.device)
    return out


def load_looped(work: str, device: str, *, guard: bool, seed: int = 0, base: str = BASE, train: str = "adapter",
                lm=None, cool_at: float = 95.0, cool_to: float = 90.0) -> SimpleNamespace:
    """A trained run's looped model with its tokenizer, stop ids and saved state. The base and the training mode are
    the checkpoint's own, as its report recorded them; ``base`` and ``train`` stand in only for a report without
    them. ``guard`` puts decision 77's lines on every forward (the laptop)."""
    import torch

    from jepa.mind.bridge import stop_ids
    from transformers import AutoTokenizer

    state = torch.load(ROOT / work / "state.pt", map_location=device, weights_only=False)
    base, train = state["report"].get("base", base), state["report"].get("train", train)
    tok = AutoTokenizer.from_pretrained(base)
    if lm is None:
        from transformers import AutoModelForCausalLM

        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        lm = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(device)
    if guard:
        import thermal_probe as TP

        TP.ThermalGovernor(cool_at=cool_at, cool_to=cool_to, stop_at=99.0, abort_at=100.0).attach(lm)
    model = R.build_looped(lm, split=split_for(len(lm.model.layers)), rank=R.RANK if train == "adapter" else 0,
                           seed=seed)
    model.load_state_dict(state["trained"], strict=False)
    model.eval()
    return SimpleNamespace(model=model, tok=tok, stops=set(stop_ids(tok)), state=state, base=base, train=train)


def halt_from_smoke(path: Path) -> float:
    """The convergence stop's eps, fixed by the rule in `docs/plan/loop-fix-build.md` ("The loop-halt row") from a
    run's report: the median relative movement of the carried state between the two deepest read loops at the LAST
    reading of the VRAM smoke (`state_movement`'s last entry). A state that moves less than the smoke's own last
    transition did has settled. Refused when the report carries no movement log."""
    rep = json.loads(Path(path).read_text(encoding="utf-8"))
    readings = rep.get("readings") or []
    moved = readings[-1].get("state_movement") if readings else None
    if not moved:
        raise SystemExit(f"{path} has no state_movement log: --loop-halt-from needs a report written with it")
    return float(moved[-1])


def separator_id(tok, stops) -> int | None:
    """The training corpus's document separator (`codedata.separator`: ``<|endoftext|>`` where the vocabulary has it,
    else the tokenizer's eos) when the chat template does not already stop on it. Qwen's chat turn ends with
    ``<|im_end|>``; its shards end a document with ``<|endoftext|>``, which is the pad token, so `bridge.stop_ids`
    never stops on it, and a looped block trained on raw shards alone learned the separator as the only way a text
    ends. MiniCPM5's documents end in its eos, which is a stop already, so there is nothing to add there (None)."""
    import codedata

    try:
        ids, _ = codedata.separator(tok)
    except SystemExit:
        return None
    return None if ids in stops else ids


def probe_fields(got: list[int], stops, eot: int | None) -> dict:
    """How a reply ended (`docs/plan/loop-fix-build.md`, the termination probe): ``stop`` is the id it stopped on,
    None when it hit the cap; ``eot_at`` is where the document separator first appeared, None if never. A reply that
    writes the separator and runs on ended its answer the way the shards end a document, not the way the chat
    template ends a turn, and what follows is a new document, not the answer."""
    return {"stop": got[-1] if got and got[-1] in stops else None,
            "eot_at": got.index(eot) if eot is not None and eot in got else None}


def generate_bars(args, *, lm=None) -> int:
    """The trained run's answers at each of --read-loops, thinking off, as `codegen.py` asks them: the coding bars
    (EvalPlus's instruction and allowance), or with --prompts-file any prompt set (the code-with-memory set),
    every other field of a row carried through to its reply as codegen does. One replies file a loop count. Every
    reply records how it ended (`probe_fields`); with --stop-on-eot the document separator is a stop as well, the
    decode-side half of the termination fix, which no reading uses until it is pre-registered."""
    import torch

    import bench_product as P
    import codegen as G

    run = load_looped(args.work, args.device, guard=args.guard, seed=args.seed, base=args.base, train=args.train, lm=lm,
                      cool_at=args.cool_at, cool_to=args.cool_to)
    model, tok, stops, state, base, train = run.model, run.tok, run.stops, run.state, run.base, run.train
    eot = separator_id(tok, stops)
    if args.stop_on_eot and eot is not None:
        stops = set(stops) | {eot}
    halt = getattr(args, "loop_halt", 0.0) or None
    if getattr(args, "loop_halt_from", ""):
        halt = halt_from_smoke(ROOT / args.loop_halt_from)
        say(f"loop halt eps {halt} from {args.loop_halt_from}")
    tasks = G.prompts_file(ROOT / args.prompts_file) if args.prompts_file else \
        G.prompts_of([s for s in args.sets.split(",") if s], args.limit)
    import thermal_probe as TP

    try:
        for k in (int(x) for x in args.read_loops.split(",")):
            path = ROOT / f"{args.replies}-loops{k}.jsonl"
            have = G.done_ids(path)
            with open(path, "a", encoding="utf-8") as f:
                for t in (t for t in tasks if t["task_id"] not in have):
                    ids = torch.tensor([tok(P.base_chat_text(tok, t["prompt"]), add_special_tokens=False)["input_ids"]],
                                       device=args.device)
                    t0 = time.time()
                    used: list = []
                    got = generate(model, ids, k, max_new=args.max_new, stops=stops, halt=halt, used=used)
                    f.write(json.dumps({**{key: v for key, v in t.items() if key != "prompt"}, "loops": k,
                                        "work": args.work, "step": state["step"], "base": base, "train": train,
                                        "reply": tok.decode(got, skip_special_tokens=True).strip(),
                                        "new_tokens": len(got), "cut": got[-1] not in stops if got else True,
                                        **probe_fields(got, stops, eot), "stop_on_eot": bool(args.stop_on_eot),
                                        "loop_halt": halt, "loops_used_mean": round(sum(used) / len(used), 3) if used
                                        else None, "seconds": round(time.time() - t0, 2)}, ensure_ascii=False) + "\n")
                    f.flush()
            say(f"loops {k}: {len(tasks)} tasks in {path.relative_to(ROOT)}")
    except TP.Overheat as exc:
        # The governor stopped a decode. Every finished reply is already on disk and the same command goes on from
        # them, so this is the resumable exit training gives, not a traceback the watchdog must read as a heat stop
        # (jepa-r4's cold read of 2026-11-10: the generation steps hold ~4 h of the long run).
        say(f"STOPPED: {exc}. The replies so far are kept; the same command goes on from them.")
        return OVERHEAT_EXIT
    return 0


def recipe_differs(saved: dict, now: dict) -> list[str]:
    """The recipe fields a saved run and this one both name and disagree on. `--resume` loaded whatever state its work
    directory held: on 2026-11-10 the laptop still held G4's broken run, finished at step 2,929 under `--turn-ends`,
    in the directory its re-registered config named, so the re-run would have trained nothing and read the dead model
    again. A field only one side names (an older save) is not compared."""
    return sorted(k for k in now if k in saved and saved[k] != now[k])


def optimizers(model, train: str, lr: float):
    """AdamW over the adapter; for the block, Muon over its matrices and AdamW over its norms and biases, as the
    paper (AdamW alone spiked to NaN on its recurrent models)."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    if train == "adapter":
        return [torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)]
    if not hasattr(torch.optim, "Muon"):
        raise SystemExit(f"torch {torch.__version__} has no torch.optim.Muon; --train block was built against 2.14")
    mats = [p for p in params if p.ndim == 2]
    rest = [p for p in params if p.ndim != 2]
    return [torch.optim.Muon(mats, lr=lr, weight_decay=0.0, adjust_lr_fn="original"),
            torch.optim.AdamW(rest, lr=lr / 10, betas=(0.9, 0.95), weight_decay=0.0)]


def turn_end_ids_of(tok) -> tuple[int, int]:
    """(separator id, turn-end id) for --turn-ends from a tokenizer: the shards' document separator
    (`codedata.separator`: ``<|endoftext|>``, else the eos — MiniCPM5's ``</s>``) and the chat turn's end
    (`TURN_END`, ``<|im_end|>``, which Qwen's and MiniCPM5's templates share). Both must exist and differ: a
    vocabulary whose one token ends both a document and a turn has nothing to relabel."""
    import codedata

    a, _ = codedata.separator(tok)
    vocab = tok.get_vocab()
    if TURN_END not in vocab:
        raise SystemExit(f"--turn-ends needs {TURN_END} in the vocabulary: this template ends its turns otherwise")
    b = int(vocab[TURN_END])
    if a == b:
        raise SystemExit("--turn-ends: the separator and the turn end are one token; nothing to relabel")
    return a, b


def turn_end_ids(args) -> tuple[int, int]:
    """`turn_end_ids_of` for the base's tokenizer, or ``--turn-end-ids a,b`` when a test's tiny vocabulary has
    neither token."""
    if getattr(args, "turn_end_ids", ""):
        a, b = (int(x) for x in args.turn_end_ids.split(","))
        if a == b:
            raise SystemExit("--turn-ends: the separator and the turn end are one token; nothing to relabel")
        return a, b
    from transformers import AutoTokenizer

    return turn_end_ids_of(AutoTokenizer.from_pretrained(args.base))


TURN_START, TURN_ROLE = "<|im_start|>", "assistant\n"      # the chat turn's opener, as Qwen's and MiniCPM5's templates write it


def turn_wrap_ids_of(tok) -> tuple[int, int, tuple[int, ...]]:
    """(separator id, turn-end id, the opener's ids) for --turn-wrap: `turn_end_ids_of`'s pair, and as the opener
    EXACTLY what the chat template writes after a turn's end when the assistant's turn opens, read off the template's
    own rendering of a user turn with the generation prompt (Qwen's ChatML: ``\\n<|im_start|>assistant\\n``). So what
    follows ``<|im_end|>`` in a training window is what follows it in the chat prompt, token for token (jepa-r4's
    check, 2026-11-10: G4 broke on what followed the turn's end)."""
    sep, end = turn_end_ids_of(tok)
    vocab = tok.get_vocab()
    if TURN_START not in vocab:
        raise SystemExit(f"--turn-wrap needs {TURN_START} in the vocabulary: this template opens its turns otherwise")
    text = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    rendered = [int(t) for t in tok(text, add_special_tokens=False)["input_ids"]]   # as the generate path tokenizes it
    if end not in rendered:
        raise SystemExit(f"--turn-wrap: the template's rendering holds no {TURN_END}; nothing to mirror")
    opener = tuple(rendered[len(rendered) - rendered[::-1].index(end):])      # after the LAST turn end: the opener
    if int(vocab[TURN_START]) not in opener or not opener:
        raise SystemExit(f"--turn-wrap: the template's opener {opener} holds no {TURN_START}; fix 1 would train a turn "
                         f"the chat prompt never opens")
    return sep, end, opener


def check_turns(rows: np.ndarray, end: int, opener: tuple[int, ...], sep: int | None = None) -> dict:
    """What follows each turn end in a batch of training windows: the opener (as far as the window holds it), the
    window's end, or RAW text. The guarantee --turn-wrap makes and --turn-ends broke: ``raw`` must be 0 (jepa-r4's
    check, 2026-11-10). ``sep`` counts separators still in the windows (none under either fix). With no opener (the
    relabel's form) the one token after the end decides: on 2026-11-10 the mutant smoke's check read an empty slice
    there, counted all 849 ends as window ends and held, so the relabel passed the check built to fail it."""
    opener = tuple(opener)
    out = {"windows": int(rows.shape[0]), "ends": 0, "opener": 0, "window_end": 0, "raw": 0,
           "separators": int((rows == sep).sum()) if sep is not None else None}
    for row in rows:
        for i in np.flatnonzero(row == end):
            out["ends"] += 1
            after = tuple(int(t) for t in row[i + 1:i + 1 + max(len(opener), 1)])
            if not after:
                out["window_end"] += 1
            elif opener and after == opener[:len(after)]:
                out["opener"] += 1
            else:
                out["raw"] += 1
    out["holds"] = out["raw"] == 0
    return out


def check_turns_mode(args) -> int:
    """``--mode check-turns``: draw the run's first windows with its fix flags and count what follows each turn end,
    a CPU gate before any training (seconds). Exits 1 when raw text follows a turn end, which is the broken form."""
    if getattr(args, "turn_ends", False) and getattr(args, "turn_wrap", False):
        raise SystemExit("--turn-ends and --turn-wrap are two forms of fix 1; one of them")
    turn_ends = turn_end_ids(args) if getattr(args, "turn_ends", False) else None
    turn_wrap = turn_wrap_ids(args) if getattr(args, "turn_wrap", False) else None
    if turn_ends is None and turn_wrap is None:
        raise SystemExit("check-turns reads a fix: --turn-ends or --turn-wrap")
    data = Data(ROOT / args.data, args.seq_len, args.seed, args.code_share, held_out=args.held_out,
                turn_ends=turn_ends, turn_wrap=turn_wrap)
    sep, end, opener = turn_wrap if turn_wrap else (turn_ends[0], turn_ends[1], ())
    rows = np.concatenate([data.batch(s, args.batch) for s in range(args.check_steps)])
    report = {"what": "what follows each turn end in the run's first training windows", "fix": "turn_wrap" if turn_wrap else "turn_ends",
              "ids": {"separator": sep, "turn_end": end, "opener": list(opener)}, "steps": args.check_steps, "batch": args.batch,
              **check_turns(rows, end, opener, sep)}
    if args.check_json:
        write_json(ROOT / args.check_json, report)
    expect = getattr(args, "check_expect", "pass")
    say(f"check-turns ({report['fix']}): {report['ends']} turn ends in {report['windows']} windows; opener {report['opener']}, "
        f"window end {report['window_end']}, RAW {report['raw']}; holds {report['holds']}, expected {expect}")
    return 0 if report["holds"] == (expect == "pass") else 1


def turn_wrap_ids(args) -> tuple[int, int, tuple[int, ...]]:
    """`turn_wrap_ids_of` for the base's tokenizer, or ``--turn-wrap-ids sep,end,o1,o2,...`` (tests)."""
    if getattr(args, "turn_wrap_ids", ""):
        ids = [int(x) for x in args.turn_wrap_ids.split(",")]
        if len(ids) < 3 or len(set(ids[:2])) < 2 or ids[0] in ids[2:] or ids[1] in ids[2:]:
            raise SystemExit("--turn-wrap-ids: separator, turn end and at least one opener id, all distinct from each other")
        return ids[0], ids[1], tuple(ids[2:])
    from transformers import AutoTokenizer

    return turn_wrap_ids_of(AutoTokenizer.from_pretrained(args.base))


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def run(args, *, lm=None) -> int:
    """Train and read; ``lm`` replaces the base download in tests."""
    import torch

    if getattr(args, "turn_ends", False) and getattr(args, "turn_wrap", False):
        raise SystemExit("--turn-ends and --turn-wrap are two forms of fix 1; one of them")
    turn_ends = turn_end_ids(args) if getattr(args, "turn_ends", False) else None
    turn_wrap = turn_wrap_ids(args) if getattr(args, "turn_wrap", False) else None
    data = Data(ROOT / args.data, args.seq_len, args.seed, args.code_share, held_out=args.held_out,
                turn_ends=turn_ends, turn_wrap=turn_wrap)
    if lm is None:
        from transformers import AutoModelForCausalLM

        dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
        lm = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype).to(args.device)
    split = split_for(len(lm.model.layers))
    model = R.build_looped(lm, split=split, rank=R.RANK if args.train == "adapter" else 0, seed=args.seed)
    if args.train == "block":
        for layer in lm.model.layers[split[0]:split[1]]:
            for p in layer.parameters():
                p.requires_grad_(True)
    total = args.steps or max(1, int(args.tokens // (args.batch * args.seq_len)))
    peak = args.lr or LR[args.train]
    opts = optimizers(model, args.train, peak)
    work, out_path = ROOT / args.work, ROOT / args.out
    ckpt = work / "state.pt"
    start, report = 0, {"what": "Row A64's code run: the looped retrofit trained on code, next-token loss at a "
                                "sampled loop count, read against the base on held-out code",
                        "registration": "docs/plan/endgame.md, decision 71; research note 31 §3b",
                        "base": args.base, "split": list(split), "train": args.train, "data": args.data,
                        "data_manifest": {k: data.manifest.get(k) for k in ("tokenizer", "code_revision",
                                                                             "text_revision")},
                        "recipe": {"seq_len": args.seq_len, "batch": args.batch, "micro": args.micro, "steps": total,
                                   "tokens": total * args.batch * args.seq_len, "code_share": data.share,
                                   "loops_mean": args.loops_mean, "sigma": SIGMA, "ramp": RAMP,
                                   "grad_last": GRAD_LAST, "loop_cap": LOOP_CAP, "peak_lr": peak, "seed": args.seed,
                                   "curriculum": getattr(args, "curriculum", "ramp"),
                                   "loops_top": getattr(args, "loops_top", 4), "stage_mix": STAGE_MIX,
                                   "loss_at": getattr(args, "loss_at", "last"),
                                   "exit_weights": getattr(args, "exit_weights", "linear"),
                                   "turn_ends": list(turn_ends) if turn_ends else None,
                                   "turn_wrap": [turn_wrap[0], turn_wrap[1], list(turn_wrap[2])] if turn_wrap else None,
                                   "loops_fixed": getattr(args, "loops_fixed", 0) or None},
                        "trained_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "log": [], "readings": []}
    if args.resume and ckpt.exists():
        state = torch.load(ckpt, map_location=args.device, weights_only=False)
        differs = recipe_differs(state["report"].get("recipe") or {}, report["recipe"])
        if differs:
            raise SystemExit(f"--resume: {ckpt} was saved under another recipe ({', '.join(differs)} differ); a "
                             f"re-registered run takes a work directory of its own")
        model.load_state_dict(state["trained"], strict=False)
        for o, s in zip(opts, state["opts"]):
            o.load_state_dict(s)
        start, report = state["step"], state["report"]
        say(f"resumed at step {start}")
    else:
        report["base_one_pass"] = held_out_loss(model, data.held, device=args.device, loops=1, base=True)
        report["readings"].append({"step": 0, **reading(model, data, device=args.device,
                                                          base=report["base_one_pass"])})
        write_json(out_path, report)
    data.seek(start, args.batch)
    overheats: tuple = ()
    if args.guard:                                     # the laptop: decision 77's lines on every forward
        import thermal_probe as TP

        TP.ThermalGovernor(cool_at=getattr(args, "cool_at", 95.0), cool_to=getattr(args, "cool_to", 90.0),
                           stop_at=99.0, abort_at=100.0).attach(lm)
        overheats = (TP.Overheat,)

    def save(done: int) -> None:
        work.mkdir(parents=True, exist_ok=True)
        torch.save({"step": done, "report": report, "opts": [o.state_dict() for o in opts],
                    "trained": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}}, ckpt)
        write_json(out_path, report)

    try:
        return train_loop(args, model, lm, opts, data, report, start, total, peak, save)
    except overheats as exc:
        # The stop came inside a step that had not reached its optimizer step: the weights and the optimizer are as
        # the last completed step left them, so that step is the one saved, and --resume goes on from it.
        report["stopped"] = f"{exc}; --resume goes on from step {report['completed']}"
        save(report["completed"])
        say(f"STOPPED: {exc}")
        return OVERHEAT_EXIT


def train_loop(args, model, lm, opts, data: Data, report: dict, start: int, total: int, peak: float, save) -> int:
    import torch

    model.train()
    t0, seen, loops_sum, losses = time.time(), 0, 0, []
    cuda = str(args.device).startswith("cuda")
    report["completed"] = start
    last = min(total, args.until or total)              # a session on a rented box can stop here and resume
    for step in range(start, last):
        lr = lr_at(step, total, peak)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = lr * (0.1 if (args.train == "block" and o is opts[-1]) else 1.0)
        rng = np.random.default_rng([args.seed, step, 1])
        staged = getattr(args, "curriculum", "ramp") == "staged"
        loops = args.loops_fixed or (staged_loops(step, total, getattr(args, "loops_top", 4), rng) if staged
                                     else draw_loops(scheduled_mean(step, total, args.loops_mean), rng))
        every_exit = getattr(args, "loss_at", "last") == "all" and loops > 1
        weights = exit_weights(loops, getattr(args, "exit_weights", "linear") if every_exit else "last")
        batch = torch.as_tensor(data.batch(step, args.batch), device=args.device)
        for o in opts:
            o.zero_grad(set_to_none=True)
        step_loss = 0.0
        for i in range(0, args.batch, args.micro):
            w = batch[i:i + args.micro]
            outs = model(w[:, :-1], loops, at=None, last_only=not every_exit, head=False, grad_last=GRAD_LAST,
                         checkpoint=args.checkpoint_blocks)
            loss = exits_loss(outs, lm.lm_head, w[:, 1:], weights if every_exit else [1.0]) * (w.shape[0] / args.batch)
            loss.backward()
            step_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        for o in opts:
            o.step()
        seen += args.batch * args.seq_len
        loops_sum += loops
        losses.append(step_loss)
        done = step + 1
        report["completed"] = done
        if done % args.log_every == 0 or done == last:
            secs = time.time() - t0
            entry = {"step": done, "loss": round(sum(losses) / len(losses), 4), "loops_mean": round(
                loops_sum / len(losses), 3), "lr": lr, "tokens_per_s": round(seen / secs),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20) if cuda else None}
            report["log"].append(entry)
            say(f"step {done}/{total}: loss {entry['loss']}, loops {entry['loops_mean']}, {entry['tokens_per_s']:,} "
                f"tok/s")
            losses, loops_sum = [], 0
        if done % args.eval_every == 0 or done == last:
            report["readings"].append({"step": done, **reading(model, data, device=args.device,
                                                                 base=report["base_one_pass"])})
            save(done)
            say(f"reading at step {done}: {report['readings'][-1]}")
    write_json(ROOT / args.out, report)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("train", "generate", "check-turns"), default="train")
    ap.add_argument("--check-steps", type=int, default=20, help="check-turns: how many steps' windows to read")
    ap.add_argument("--check-json", default="", help="check-turns: where its reading goes")
    ap.add_argument("--check-expect", choices=("pass", "fail"), default="pass",
                    help="check-turns: 'fail' for the mutant smoke, which runs the relabel and must see raw text")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--data", default="runs/a64-data", help="codedata --mode prepare's output")
    ap.add_argument("--train", choices=("adapter", "block"), default="adapter")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--batch", type=int, default=BATCH, help="windows a step")
    ap.add_argument("--micro", type=int, default=MICRO, help="windows a forward")
    ap.add_argument("--tokens", type=float, default=5e9)
    ap.add_argument("--steps", type=int, default=0, help="in place of --tokens (a smoke)")
    ap.add_argument("--until", type=int, default=0, help="stop after this step, saved, for --resume to go on")
    ap.add_argument("--code-share", type=float, default=0.85)
    ap.add_argument("--held-out", type=int, default=HELD_OUT, help="windows held out from the last code shard's tail")
    ap.add_argument("--checkpoint-blocks", action="store_true",
                    help="recompute each block pass in the backward: a 6 GB card, or a bigger micro-batch")
    ap.add_argument("--loops-mean", type=float, default=LOOPS_MEAN)
    ap.add_argument("--curriculum", choices=("ramp", "staged"), default="ramp",
                    help="ramp: the paper's 1 - sqrt mean ramp with Poisson-lognormal draws (the mini); staged: "
                         "Coconut's stages 1..--loops-top with earlier counts mixed back in (`staged_loops`)")
    ap.add_argument("--loops-top", type=int, default=4, help="staged: the deepest stage")
    ap.add_argument("--loss-at", choices=("last", "all"), default="last",
                    help="last: next-token loss at the last loop only (the mini); all: at every exit <= the drawn "
                         "count, weighted by --exit-weights, so a shallow count is never un-trained")
    ap.add_argument("--exit-weights", choices=("uniform", "linear"), default="linear")
    ap.add_argument("--turn-ends", action="store_true",
                    help="train: every document separator in a window becomes the chat turn's end token, so each "
                         "loop count learns to end a text the way decoding stops (loop-fix-build.md, fix 1)")
    ap.add_argument("--turn-end-ids", default="", help="--turn-ends with explicit ids 'separator,turn_end' (tests)")
    ap.add_argument("--turn-wrap", action="store_true",
                    help="train: fix 1 in the form that keeps the turn structure: every document separator becomes the "
                         "chat turn's end FOLLOWED BY the assistant turn's opener, so each document is an assistant turn "
                         "and what follows <|im_end|> is a new turn, never raw code (loop-fix-build.md, Read 2026-11-10: "
                         "--turn-ends alone made the assistant turn open a raw document). One of --turn-ends/--turn-wrap")
    ap.add_argument("--turn-wrap-ids", default="", help="--turn-wrap with explicit ids 'sep,end,opener...' (tests)")
    ap.add_argument("--loops-fixed", type=int, default=0, help="every step at this many loops, in place of the draw: "
                                                                "the VRAM smoke on a new GPU (12 holds the full "
                                                                "8-loop graph the draws reach)")
    ap.add_argument("--lr", type=float, default=0.0, help="the peak rate (default: 2e-4 adapter, 1e-3 block)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--read-loops", default="1,2,4", help="generate: the loop counts the bars are read at")
    ap.add_argument("--sets", default="humanevalplus,mbppplus", help="generate: the bars")
    ap.add_argument("--prompts-file", default="", help="generate: in place of --sets, a JSONL of {task_id, prompt, "
                                                       "...} asked as written (the code-with-memory set)")
    ap.add_argument("--limit", type=int, default=0, help="generate: the first N tasks of each set (a smoke)")
    ap.add_argument("--max-new", type=int, default=768, help="generate: EvalPlus's allowance")
    ap.add_argument("--replies", default="docs/log/a64-coderun-replies", help="generate: <this>-loops<k>.jsonl")
    ap.add_argument("--loop-halt", type=float, default=0.0,
                    help="generate: the convergence stop (`generate`): read a token from the first loop whose state "
                         "the next loop moved by less than this relative L2; 0 reads the last loop (every reading so "
                         "far). A row beside the fixed counts, never a swap")
    ap.add_argument("--loop-halt-from", default="",
                    help="generate: take the convergence stop's eps from a run report's last state_movement entry "
                         "(the VRAM smoke's, `halt_from_smoke`), the rule fixed before the run")
    ap.add_argument("--stop-on-eot", action="store_true",
                    help="generate: the shards' document separator ends a reply too (`separator_id`); off, a reply "
                         "that writes it runs on, as every reading before 2026-10-29 did")
    ap.add_argument("--guard", action="store_true", help="the thermal governor on every forward (the laptop)")
    ap.add_argument("--cool-at", type=float, default=95.0, help="guard: pause the forward at/above this CPU °C "
                    "(decision 77 default 95; raise toward the 99 stop to RIDE hot when the fans are maxed, so a "
                    "run that would pause-thrash at 95 instead runs continuously — 2026-10-28, fans pinned 100 pct)")
    ap.add_argument("--cool-to", type=float, default=90.0, help="guard: resume once cooled to this CPU °C")
    args = ap.parse_args(argv)
    if args.mode == "check-turns":
        return check_turns_mode(args)
    return generate_bars(args) if args.mode == "generate" else run(args)


if __name__ == "__main__":
    sys.exit(main())
