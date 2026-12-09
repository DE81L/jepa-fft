#!/usr/bin/env python3
"""Row A64's pilot (decision 71, `docs/plan/own-model-code-design.md`, "Cost and order"): `retrofit-qwen`'s looped
retrofit (arxiv 2608.11233; its recipe as its repository's adapter arm E locks it, read 2026-10-27, note 31 §3b),
reproduced on our stack before any money goes on a code run.

The model is Qwen2.5-0.5B-Instruct cut at layers 6 and 18. The prelude [0, 6) runs once, the block [6, 18) T times,
and the coda [18, 24) with the head after every loop, so each loop can be read. Between loops a bridge takes the
carried state back in with the prelude's output: a LayerNorm on the prelude, `prelude_proj` from zero, `state_proj`
from the identity, and a scalar gate at 1. Rank-16 LoRA (alpha 32) sits on the block's seven projections, the same at
every loop, and every pretrained weight is frozen: 6,007,425 trained parameters, the paper's count. At one loop the
bridge is off and LoRA starts at zero, so the untrained wrapper is the base exactly, which is checked before training.

The task is the paper's iterated function: a shuffled lookup table f on 16 symbols (its N16 alphabet, §8.1), "apply f
exactly d times", with loop t trained to say f^t(x) and the loss the mean over a row's labelled loops, as its
`per_loop_labels` mode takes it. The symbols are letters, one token each, read by the first token's argmax. The paper
does not name its primary family's symbols, but its loader needs every loop's label to tokenise to one length, which
Qwen's digit-by-digit numbers cannot meet (" 7" is two tokens, " 13" three), so they were one-token symbols (its
worked example uses names). Training is arm E's five stages (10,500 steps at batch 1, AdamW, the prelude projection
at ten times the rate). Two departures: the first stage asks its depth-1 rows as the later stages do, not as multiple
choice; and a row runs only the loops it has labels for, since a later loop cannot change the loss.

The reading (`reading`, `verdict`) is accuracy at loop = depth on 14 depths of 128 held-out rows (1-8 trained, 9-14
extrapolated), beside:
- the floor: the frozen base on the same rows in one pass, and chance (1/16);
- the ceiling: the paper's own readings on its own rows, 0.8404 full-block and 0.8376 adapter (external);
- the decoration mutant: the carried state put back to the prelude's output before the last loop. From depth 2 the
  answer must fall to the floor, or the loops are decoration;
- the loop curve: whether loop t says f^t(x), at every loop to 14 (a collapse past the trained 8 shows here);
- preservation: next-token loss at one loop on this repository's own code, against the base;
- cost: steps and loop-layer tokens a second, and peak VRAM, by stage.
It passes when the identity holds, it installs (pooled at least the paper's adapter less 0.10), the mutant falls,
and loop one keeps the base (loss ratio at most 1.03). Then the funded code run goes ahead on this recipe.

    .venv/bin/python scripts/a64_retrofit.py --device cuda                        # the pilot, on a rented GPU
    .venv/bin/python scripts/a64_retrofit.py --smoke --device cpu                 # a random tiny Qwen2, a few steps
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_general as BG  # noqa: E402  the exact paired test
from jepa.mind import data as D  # noqa: E402  the bootstrap over questions

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
SPLIT = (6, 18)
RANK, ALPHA = 16, 32
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
N_SYMBOLS = 16
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Arm E's locked stages (`training/adapter_budget_arm.py`, `locked_spec`): ``loops`` is the stage's cap, and its rows
# are the depths 1..cap. Each stage starts a fresh optimizer, as each was its own run there.
STAGES = (
    {"name": "primitive_depth1", "loops": 1, "steps": 500, "lr": 2e-5, "prelude_x": 1.0, "seed": 20260701},
    {"name": "chain_depth_le2", "loops": 2, "steps": 2000, "lr": 1e-5, "prelude_x": 10.0, "seed": 20260702},
    {"name": "chain_depth_le4", "loops": 4, "steps": 4000, "lr": 1e-5, "prelude_x": 10.0, "seed": 20260702},
    {"name": "chain_depth_le8", "loops": 8, "steps": 2000, "lr": 1e-5, "prelude_x": 10.0, "seed": 20260704},
    {"name": "chain_depth_le8_dose", "loops": 8, "steps": 2000, "lr": 1e-5, "prelude_x": 10.0, "seed": 20260704},
)
TRAIN_ROWS, EVAL_ROWS, EVAL_DEPTHS, EVAL_SEED = 256, 128, 14, 0
GRAD_CLIP = 0.5
PAPER = {"full_block": round(1506 / 1792, 4), "adapter": round(1501 / 1792, 4), "trained_params": 6_007_425}
INSTALL_MARGIN, MUTANT_MARGIN, PRESERVE_MAX = 0.10, 0.05, 1.03
PRESERVE_WINDOWS, PRESERVE_LEN = 32, 256
# A wiring fault (a layer skipped, a wrong mask) moves logits by whole units; bf16 rounds a logit near 20 by 0.125.
IDENTITY_TOL = {"float32": 1e-4, "bfloat16": 0.25}
OUT = "docs/log/a64-retrofit-pilot.json"
WORK = "runs/a64-retrofit"
OVERHEAT_EXIT = 3                                      # a55_simple's: the run stopped on heat, its artefact kept
IDENTITY_EXIT = 4                                      # one loop was not the base: nothing trained would mean anything


def say(message: str) -> None:
    print(f"[a64-retrofit] {message}", flush=True)


# =====================================================================================================================
# the task (no torch)
# =====================================================================================================================

def seed_for(seed: int, split: str, depth: int, row: int) -> int:
    """The paper's per-row seed (`_seed_for`): the split, the depth and the row each move it apart."""
    return seed + {"train": 0, "val": 1_000_000, "test": 2_000_000}[split] + depth * 10_000 + row


def instance(n: int, depth: int, seed: int) -> dict:
    """The paper's iterated function (`build_instance`): a table for f on ``n`` symbols whose walk from the start is
    distinct for depth + 1 values, so no shorter walk reaches the answer, shown in a shuffled order."""
    if not 1 <= depth < n:
        raise ValueError(f"depth must be in 1..{n - 1}, got {depth}")
    rng = random.Random(seed)
    values = list(range(n))
    orbit = rng.sample(values, depth + 1)
    mapping = dict(zip(orbit, orbit[1:]))
    for v in values:
        if v not in mapping:
            mapping[v] = rng.choice(values)
    order = values[:]
    rng.shuffle(order)
    return {"depth": depth, "start": orbit[0], "mapping": mapping, "order": order}


def walk(inst: dict, steps: int) -> int:
    x = inst["start"]
    for _ in range(steps):
        x = inst["mapping"][x]
    return x


def prompt_of(inst: dict) -> str:
    """The paper's question (`render_question`) in letters, ending where the answer is read."""
    table = "\n".join(f"{LETTERS[a]} -> {LETTERS[inst['mapping'][a]]}" for a in inst["order"])
    return ("You are given a finite function f as a shuffled lookup table.\n"
            f"Function table:\n{table}\n\n"
            f"Start value: {LETTERS[inst['start']]}\n"
            f"Apply f exactly {inst['depth']} times.\n"
            "What is the final value?\nAnswer:")


def rows(split: str, depths, per_depth: int, seed: int, n: int = N_SYMBOLS) -> list[dict]:
    return [instance(n, d, seed_for(seed, split, d, i)) for d in depths for i in range(per_depth)]


def key(inst: dict) -> tuple:
    """A question whatever order its table is shown in: the depth, the start and the function."""
    return inst["depth"], inst["start"], tuple(sorted(inst["mapping"].items()))


def assert_disjoint(train: list[dict], held: list[dict]) -> dict:
    """Leak discipline: no held-out question is a training question."""
    seen = {key(r) for r in train}
    shared = sum(1 for r in held if key(r) in seen)
    if shared:
        raise SystemExit(f"{shared} held-out questions are training questions")
    return {"train_questions": len(seen), "held_out": len(held), "shared": 0}


def stage_rows(stage: dict, per_depth: int) -> list[dict]:
    return rows("train", range(1, stage["loops"] + 1), per_depth, stage["seed"])


# =====================================================================================================================
# the reading (no torch)
# =====================================================================================================================

def share(xs, seed: int = 0) -> dict:
    xs = [float(bool(x)) for x in xs]
    if not xs:
        return {"n": 0, "k": 0, "value": None, "lo": None, "hi": None}
    mean, lo, hi = D.bootstrap_ci(xs, seed=seed)
    return {"n": len(xs), "k": int(sum(xs)), "value": round(mean, 4), "lo": round(lo, 4), "hi": round(hi, 4)}


def reading(evals: list[dict], *, trained: int, loops: int) -> dict:
    """Each held-out row as `evaluate` read it: ``right[t]`` whether loop t + 1 said f^(t+1)(x), ``base`` whether the
    frozen base said f^depth(x) in one pass, ``mutant`` the same for the reset state (from depth 2)."""
    final = [r["right"][r["depth"] - 1] for r in evals]
    deep = [r for r in evals if r["depth"] >= 2]
    won = sum(1 for r, f in zip(evals, final) if f and not r["base"])
    lost = sum(1 for r, f in zip(evals, final) if r["base"] and not f)
    return {
        "by_depth": {str(d): {"retrofit": share([f for r, f in zip(evals, final) if r["depth"] == d]),
                              "floor": share([r["base"] for r in evals if r["depth"] == d]),
                              "mutant": share([r["mutant"] for r in evals if r["depth"] == d and r["mutant"] is not None])}
                     for d in sorted({r["depth"] for r in evals})},
        "pooled": share(final),
        "trained_depths": share([f for r, f in zip(evals, final) if r["depth"] <= trained]),
        "extrapolated_depths": share([f for r, f in zip(evals, final) if r["depth"] > trained]),
        "floor": {"base_one_pass": share([r["base"] for r in evals]), "chance": round(1 / N_SYMBOLS, 4)},
        "ceiling": {"paper_full_block": PAPER["full_block"], "paper_adapter": PAPER["adapter"],
                    "note": "the paper's own 1,792 rows at its seeds, not these: an external reference"},
        "paired_vs_floor": {"only_retrofit": won, "only_base": lost, "mcnemar_p": BG.mcnemar_exact(won, lost)},
        "mutant": {"from_depth_2": share([r["mutant"] for r in deep if r["mutant"] is not None]),
                   "floor_from_depth_2": share([r["base"] for r in deep])},
        "loop_curve": {str(t): share([r["right"][t - 1] for r in evals]) for t in range(1, loops + 1)},
    }


def verdict(read: dict, preserved: dict | None, identity: dict) -> dict:
    """The pilot's bars, in order: the identity before training, the recipe installed, the loops not decoration, and
    loop one keeping the base."""
    installs = read["pooled"]["value"] >= PAPER["adapter"] - INSTALL_MARGIN
    mut, floor = read["mutant"]["from_depth_2"]["value"], read["mutant"]["floor_from_depth_2"]["value"]
    not_decoration = mut is not None and floor is not None and mut <= floor + MUTANT_MARGIN
    preserves = preserved is not None and preserved["ratio"] <= PRESERVE_MAX
    return {"identity": identity["holds"], "installs": installs, "not_decoration": not_decoration,
            "preserves": preserves, "passes": bool(identity["holds"] and installs and not_decoration and preserves)}


# =====================================================================================================================
# the model
# =====================================================================================================================

def build_looped(lm, *, split=SPLIT, rank: int = RANK, alpha: int = ALPHA, seed: int = 0):
    """``lm`` (a Hugging Face Qwen2- or Llama-style causal LM) frozen and wrapped as the paper's looped retrofit.
    ``rank`` 0 installs no LoRA, for a caller that trains the block itself (`scripts/a64_coderun.py --train block`)."""
    import torch
    import torch.nn as nn
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    class LoRALinear(nn.Module):
        """The paper's zero-init LoRA (`models/lora.py`): the frozen Linear plus B·A·(alpha/rank), B from zero, in
        fp32. ``enabled`` off is the base layer exactly, for the floor and the preservation check."""

        def __init__(self, base: nn.Linear) -> None:
            super().__init__()
            self.base, self.scaling, self.enabled = base, alpha / rank, True
            kw = {"bias": False, "device": base.weight.device, "dtype": torch.float32}
            self.a = nn.Linear(base.in_features, rank, **kw)
            self.b = nn.Linear(rank, base.out_features, **kw)
            nn.init.kaiming_uniform_(self.a.weight, a=5 ** 0.5)
            nn.init.zeros_(self.b.weight)

        def forward(self, x):
            out = self.base(x)
            if not self.enabled:
                return out
            return out + (self.b(self.a(x.to(torch.float32))) * self.scaling).to(out.dtype)

    class Bridge(nn.Module):
        """The paper's split bridge (`models/bridge.py`, IdentityGatedBridge in split mode): the identity on the
        carried state and nothing from the prelude to start, with the gate live at 1 (a zero gate locked itself)."""

        def __init__(self, h: int, device) -> None:
            super().__init__()
            kw = {"device": device, "dtype": torch.float32}
            self.norm = nn.LayerNorm(h, **kw)
            self.prelude_proj = nn.Linear(h, h, bias=False, **kw)
            self.state_proj = nn.Linear(h, h, **kw)
            self.gate = nn.Parameter(torch.tensor(1.0, **kw))
            with torch.no_grad():
                self.prelude_proj.weight.zero_()
                self.state_proj.weight.copy_(torch.eye(h, **kw))
                self.state_proj.bias.zero_()

        def forward(self, state, prelude):
            work = state.to(torch.float32)
            moved = self.prelude_proj(self.norm(prelude.to(torch.float32))) + self.state_proj(work)
            return (work + self.gate * (moved - work)).to(state.dtype)

    class Looped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm, self.split = lm, tuple(split)
            for p in lm.parameters():
                p.requires_grad_(False)
            torch.manual_seed(seed)
            layers = lm.model.layers
            if not 0 < self.split[0] < self.split[1] < len(layers):
                raise ValueError(f"split {self.split} does not cut {len(layers)} layers into three")
            for i in range(*self.split) if rank > 0 else ():
                for owner in (layers[i].self_attn, layers[i].mlp):
                    for name in TARGETS:
                        if isinstance(getattr(owner, name, None), nn.Linear):
                            setattr(owner, name, LoRALinear(getattr(owner, name)))
            self.bridge = Bridge(lm.config.hidden_size, lm.model.embed_tokens.weight.device)

        def trained(self) -> list:
            return [p for p in self.parameters() if p.requires_grad]

        @contextlib.contextmanager
        def adapters_off(self):
            mods = [m for m in self.modules() if isinstance(m, LoRALinear)]
            for m in mods:
                m.enabled = False
            try:
                yield
            finally:
                for m in mods:
                    m.enabled = True

        def forward(self, ids, loops: int, *, at: int | None = -1, reset_last: bool = False, last_only: bool = False,
                    head: bool = True, grad_last: int | None = None, checkpoint: bool = False,
                    states: bool = False):
            """Each loop's logits at position ``at`` (every position with None). With ``reset_last`` the state is
            put back to the prelude's output before the last loop: the decoration mutant. The layers are called as
            the base model calls them (`Qwen2Model.forward`), so one loop is the base. For the code run
            (`scripts/a64_coderun.py`): ``last_only`` reads the last loop alone; ``head`` False gives the final
            norm's output, for a caller that applies the head in chunks; ``grad_last`` keeps gradients through the
            last that many loops only (truncated backprop); ``checkpoint`` recomputes each block and coda pass in
            the backward rather than holding its activations, so memory holds a pass's input, not the loop's graph;
            ``states`` returns ``(outs, [the carried state after each loop])``, what the convergence stop in
            `a64_coderun.generate` compares, so a reading can measure how far the state moves between loops."""
            m = self.lm.model
            h = m.embed_tokens(ids)
            pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
            kinds = getattr(m.config, "layer_types", None) or ["full_attention"] * len(m.layers)
            kw = {"config": m.config, "inputs_embeds": h, "attention_mask": None, "past_key_values": None,
                  "position_ids": pos}
            masks = {"full_attention": create_causal_mask(**kw)}
            if "sliding_attention" in kinds:
                masks["sliding_attention"] = create_sliding_window_causal_mask(**kw)
            pe = m.rotary_emb(h, pos)

            def run(x, lo: int, hi: int):
                for i in range(lo, hi):
                    y = m.layers[i](x, attention_mask=masks[kinds[i]], position_ids=pos, position_embeddings=pe)
                    x = y[0] if isinstance(y, tuple) else y
                return x

            a, b = self.split
            n = len(m.layers)
            saved = checkpoint and torch.is_grad_enabled()

            def span(x, lo: int, hi: int):
                if not saved:
                    return run(x, lo, hi)
                from torch.utils.checkpoint import checkpoint as recompute

                return recompute(run, x, lo, hi, use_reentrant=False)

            prelude = run(h, 0, a)
            state, out, kept = prelude, [], []
            for t in range(loops):
                frozen = grad_last is not None and t < loops - grad_last
                with torch.no_grad() if frozen else contextlib.nullcontext():
                    x = state
                    if t:
                        x = self.bridge(prelude if reset_last and t == loops - 1 else state, prelude)
                    state = span(x, a, b)
                if states:
                    kept.append(state)
                if last_only and t < loops - 1:
                    continue
                y = m.norm(span(state, b, n))
                y = y if at is None else y[:, at]
                out.append(self.lm.lm_head(y) if head else y)
            return (out, kept) if states else out

    return Looped()


def param_counts(model) -> dict:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return {"trained": sum(p.numel() for _, p in named),
            "lora": sum(p.numel() for n, p in named if n.endswith((".a.weight", ".b.weight"))),
            "bridge": sum(p.numel() for n, p in named if n.startswith("bridge.")), "paper": PAPER["trained_params"]}


def symbol_ids(tok, n: int = N_SYMBOLS) -> list[int]:
    """Each letter's one token after "Answer:" (" A", " B", ...), checked to be one token, the way the paper's loop
    labels must tokenise to one length."""
    stem = tok("Answer:", add_special_tokens=False)["input_ids"]
    ids = []
    for c in LETTERS[:n]:
        full = tok("Answer: " + c, add_special_tokens=False)["input_ids"]
        if full[:len(stem)] != stem or len(full) != len(stem) + 1:
            raise SystemExit(f"' {c}' is not one token after 'Answer:' for this tokenizer")
        ids.append(full[-1])
    return ids


def identity_check(model, tok, held: list[dict], *, device, dtype: str) -> dict:
    """Before training: one loop of the wrapper, adapters on, against the base's own forward with them off, at the
    answer position. That checks the wiring and the adapters' zero start at once."""
    import torch

    diffs, same = [], []
    with torch.no_grad():
        for inst in held:
            ids = torch.tensor([tok(prompt_of(inst))["input_ids"]], device=device)
            ours = model(ids, 1)[0][0].float()
            with model.adapters_off():
                theirs = model.lm(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
            diffs.append(float((ours - theirs).abs().max()))
            same.append(int(ours.argmax()) == int(theirs.argmax()))
    tol = IDENTITY_TOL[dtype]
    return {"prompts": len(held), "max_abs_diff": max(diffs), "same_argmax": all(same), "tolerance": tol,
            "holds": bool(all(same) and max(diffs) <= tol)}


# =====================================================================================================================
# training and evaluation
# =====================================================================================================================

def train_stage(model, stage: dict, tok, sym: list[int], *, device, per_depth: int, steps_scale: float,
                log_every: int = 100) -> dict:
    import torch
    import torch.nn.functional as F

    data = stage_rows(stage, per_depth)
    order = list(range(len(data)))
    random.Random(stage["seed"]).shuffle(order)
    prelude = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("bridge.prelude_proj")]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("bridge.prelude_proj")]
    opt = torch.optim.AdamW([{"params": rest, "lr": stage["lr"]},
                             {"params": prelude, "lr": stage["lr"] * stage["prelude_x"]}], weight_decay=0.0)
    steps = max(1, round(stage["steps"] * steps_scale))
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    losses, layer_tokens, t0 = [], 0, time.time()
    n_layers = len(model.lm.model.layers)
    a, b = model.split
    for s in range(steps):
        inst = data[order[s % len(data)]]
        ids = torch.tensor([tok(prompt_of(inst))["input_ids"]], device=device)
        loops = min(inst["depth"], stage["loops"])
        outs = model(ids, loops)
        loss = torch.stack([F.cross_entropy(o.float(), torch.tensor([sym[walk(inst, t + 1)]], device=device))
                            for t, o in enumerate(outs)]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(prelude + rest, GRAD_CLIP)
        opt.step()
        losses.append(float(loss.detach()))
        layer_tokens += ids.shape[1] * (a + loops * (n_layers - a))
        if (s + 1) % log_every == 0 or s + 1 == steps:
            say(f"{stage['name']}: {s + 1}/{steps} steps, loss {sum(losses[-log_every:]) / len(losses[-log_every:]):.4f}, "
                f"{time.time() - t0:.0f} s")
    seconds = time.time() - t0
    head, tail = losses[:max(1, len(losses) // 10)], losses[-max(1, len(losses) // 10):]
    return {"name": stage["name"], "loops": stage["loops"], "steps": steps, "rows": len(data), "lr": stage["lr"],
            "prelude_x": stage["prelude_x"], "loss_first_tenth": round(sum(head) / len(head), 4),
            "loss_last_tenth": round(sum(tail) / len(tail), 4), "seconds": round(seconds, 1),
            "steps_per_s": round(steps / seconds, 3), "loop_layer_tokens_per_s": round(layer_tokens / seconds),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20) if cuda else None}


def evaluate(model, tok, sym: list[int], held: list[dict], *, device, loops: int) -> list[dict]:
    """Every held-out row read at every loop to ``loops`` in one pass, the frozen base in one pass, and the mutant
    at loop = depth."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for inst in held:
            ids = torch.tensor([tok(prompt_of(inst))["input_ids"]], device=device)
            said = [int(o.argmax(-1)) for o in model(ids, loops)]
            with model.adapters_off():
                base = int(model(ids, 1)[0].argmax(-1))
            d = inst["depth"]
            mutant = int(model(ids, d, reset_last=True)[-1].argmax(-1)) if d >= 2 else None
            answer = sym[walk(inst, d)]
            out.append({"depth": d, "right": [said[t] == sym[walk(inst, t + 1)] for t in range(loops)],
                        "base": base == answer, "mutant": None if mutant is None else mutant == answer})
    return out


def own_code_windows(tok, *, windows: int = PRESERVE_WINDOWS, length: int = PRESERVE_LEN) -> tuple[list, dict]:
    """This repository's own code (`src/jepa`, sorted), cut into windows: a sample no benchmark holds, and what an own
    code model must keep."""
    ids, used = [], []
    for f in sorted((ROOT / "src" / "jepa").rglob("*.py")):
        ids += tok(f.read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
        used.append(f)
        if len(ids) >= windows * length:
            break
    chunks = [ids[i * length:(i + 1) * length] for i in range(min(windows, len(ids) // length))]
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in used)).hexdigest()
    return chunks, {"files": len(used), "sha256": digest, "windows": len(chunks), "tokens_each": length}


def preservation(model, tok, *, device) -> dict:
    """Next-token loss at one loop, the base (adapters off) against the retrofit, on `own_code_windows`."""
    import torch
    import torch.nn.functional as F

    chunks, where = own_code_windows(tok)
    nll = {}
    model.eval()
    with torch.no_grad():
        for arm, ctx in (("base", model.adapters_off), ("loop1", contextlib.nullcontext)):
            total = count = 0
            with ctx():
                for c in chunks:
                    x = torch.tensor([c], device=device)
                    logits = model(x, 1, at=None)[0][0]
                    total += float(F.cross_entropy(logits[:-1].float(), x[0, 1:], reduction="sum"))
                    count += len(c) - 1
            nll[arm] = round(total / count, 5)
    return {**where, **nll, "ratio": round(nll["loop1"] / nll["base"], 5), "max": PRESERVE_MAX}


# =====================================================================================================================
# the run
# =====================================================================================================================

def git_state() -> dict:
    def git(*a):
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def load(args):
    """The tokenizer and the frozen base: the named model, or with --smoke a random tiny Qwen2 on the same tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.base)
    dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
    if args.smoke:
        torch.manual_seed(args.seed)
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                          tie_word_embeddings=True)
        lm = Qwen2ForCausalLM(cfg).to(device=args.device, dtype=dtype)
    else:
        lm = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype).to(args.device)
    lm.eval()
    return tok, lm, str(dtype).removeprefix("torch.")


def run(args) -> int:
    out_path = ROOT / args.out
    split = tuple(int(x) for x in args.split.split(","))
    tok, lm, dtype = load(args)
    overheats, governor = (), None
    if args.guard:
        import thermal_probe as TP

        governor = TP.ThermalGovernor(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at,
                                      abort_at=args.abort_at)
        governor.attach(lm)
        overheats = (TP.Overheat,)
    model = build_looped(lm, split=split, seed=args.seed)
    report: dict = {}
    try:
        return pilot(args, model, tok, dtype, split, report, governor)
    except overheats as exc:
        report["stopped"] = f"{exc}; the finished stages are kept, and --resume goes on from them"
        report["governor"] = governor.record()
        write_json(out_path, report)
        say(f"STOPPED: {exc}")
        return OVERHEAT_EXIT


def pilot(args, model, tok, dtype: str, split: tuple, report: dict, governor=None) -> int:
    """Train arm E's stages (from the last finished one with --resume), then read the held-out rows; ``report`` is
    filled in place and written after every stage, with the governor's record (the hottest reading, the pauses)."""
    import torch
    import transformers

    out_path, work = ROOT / args.out, ROOT / args.work
    sym = symbol_ids(tok)
    held = rows("test", range(1, args.eval_depths + 1), args.eval_rows, EVAL_SEED)
    leak = assert_disjoint([r for st in STAGES for r in stage_rows(st, args.train_rows)], held)
    report.update({
        "what": "Row A64's pilot: retrofit-qwen's looped retrofit (prelude, a looped block with rank-16 LoRA, the split "
                "bridge, the coda read every loop) on the iterated-function task, before any code run",
        "registration": "docs/plan/endgame.md, decision 71; docs/plan/own-model-code-design.md (Cost and order)",
        "recipe": {"base": "smoke: random tiny Qwen2" if args.smoke else args.base, "split": list(split), "rank": RANK,
                   "alpha": ALPHA, "targets": list(TARGETS), "n_symbols": N_SYMBOLS, "stages": list(STAGES),
                   "steps_scale": args.steps_scale, "train_rows_per_depth": args.train_rows,
                   "eval_rows_per_depth": args.eval_rows, "eval_depths": args.eval_depths, "grad_clip": GRAD_CLIP,
                   "departures": ["stage 1 asks its depth-1 rows as the later stages do, not as multiple choice",
                                  "a row runs only the loops it has labels for (a later loop cannot change the loss)"]},
        "code": git_state(), "device": args.device, "dtype": dtype, "seed": args.seed,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "params": param_counts(model), "leak": leak})
    report["identity_at_init"] = identity_check(model, tok, held[:: max(1, len(held) // 8)][:8], device=args.device,
                                                dtype=dtype)
    say(f"params {report['params']}; identity {report['identity_at_init']}")
    if not report["identity_at_init"]["holds"]:
        report["stopped"] = "one loop of the untrained wrapper is not the base, so the wiring is wrong; nothing trained"
        write_json(out_path, report)
        say(f"STOPPED: {report['stopped']}")
        return IDENTITY_EXIT
    state_path, adapter_path = work / "state.json", work / "adapter.pt"
    done = json.loads(state_path.read_text())["stages"] if args.resume and state_path.exists() else []
    if done:
        model.load_state_dict(torch.load(adapter_path, map_location=args.device), strict=False)
        say(f"resumed after {[s['name'] for s in done]}")
    report["stages"] = list(done)
    write_json(out_path, report)
    for stage in STAGES[len(done):]:
        report["stages"].append(train_stage(model, stage, tok, sym, device=args.device, per_depth=args.train_rows,
                                            steps_scale=args.steps_scale))
        work.mkdir(parents=True, exist_ok=True)
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, adapter_path)
        write_json(state_path, {"stages": report["stages"]})
        if governor is not None:
            report["governor"] = governor.record()
        write_json(out_path, report)
    t0 = time.time()
    evals = evaluate(model, tok, sym, held, device=args.device, loops=args.eval_depths)
    report["eval"] = reading(evals, trained=STAGES[-1]["loops"], loops=args.eval_depths)
    report["preservation"] = preservation(model, tok, device=args.device)
    report["cost"] = {"train_seconds": round(sum(s["seconds"] for s in report["stages"]), 1),
                      "eval_seconds": round(time.time() - t0, 1),
                      "peak_vram_mib": max((s["peak_vram_mib"] or 0) for s in report["stages"]) or None}
    report["verdict"] = verdict(report["eval"], report["preservation"], report["identity_at_init"])
    if governor is not None:
        report["governor"] = governor.record()
    write_json(out_path, report)
    e = report["eval"]
    say(f"pooled {e['pooled']['value']} (floor {e['floor']['base_one_pass']['value']}, paper adapter "
        f"{PAPER['adapter']}); mutant from depth 2 {e['mutant']['from_depth_2']['value']}; preservation ratio "
        f"{report['preservation']['ratio']}; verdict {report['verdict']}; wrote {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--tokenizer", default="", help="another tokenizer (the smoke: any cached Qwen tokenizer)")
    ap.add_argument("--split", default=",".join(map(str, SPLIT)), help="prelude end, block end (the smoke: 1,3)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps-scale", type=float, default=1.0, help="every stage's steps times this (a smoke: 0.002)")
    ap.add_argument("--train-rows", type=int, default=TRAIN_ROWS, help="training rows a depth")
    ap.add_argument("--eval-rows", type=int, default=EVAL_ROWS, help="held-out rows a depth")
    ap.add_argument("--eval-depths", type=int, default=EVAL_DEPTHS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--work", default=WORK, help="the adapter and the finished stages, for --resume")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="a random tiny Qwen2 in place of the base")
    ap.add_argument("--guard", action="store_true", help="the thermal governor on every forward (the laptop)")
    # Decision 77 (the user, 2026-10-27): about 100 °C is the soft line, so ride near 99 and abort only at 100.
    ap.add_argument("--cool-at", type=float, default=95.0)
    ap.add_argument("--cool-to", type=float, default=90.0)
    ap.add_argument("--stop-at", type=float, default=99.0, help="a reading still here after a pause stops the run")
    ap.add_argument("--abort-at", type=float, default=100.0, help="any reading here stops the run at once")
    args = ap.parse_args(argv)
    if args.smoke:
        args.split = "1,3" if args.split == ",".join(map(str, SPLIT)) else args.split
        args.tokenizer = args.tokenizer or "Qwen/Qwen3-1.7B"
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
