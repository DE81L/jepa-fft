#!/usr/bin/env python3
"""A60c, stages 2 and 3: pre-tokenize the training stream, then train the pilot and read it.

The contract is the pre-registration in docs/plan/endgame.md, "A60c, pre-registered 2026-10-11"
(decision 51, row A60). Its question: what does pretraining cost on the laptop, measured, and is
a ~100M English model trained here on course to reach GPT-2 small's held-out loss within 48
GPU-hours?

`--stage pretokenize` (CPU). It streams sample-10BT from row 10,600 on through
`a60c_tokenizer.training_rows` (aligned with the census's rows, clean of the held-out half),
encodes each row as [<|endoftext|>] + its ids with the stage-1 tokenizer, and writes uint16 shards
to runs/a60c/shards/. A shard closes only between encode batches, and the manifest records it with
the filter's counts at that moment, so a run that dies resumes after the last closed shard with
exact counts. When the manifest says complete, the stage returns at once.

`--stage train` (GPU). The registered model and recipe:
- a decoder, d 768, 12 layers, 12 query and 4 KV heads, context 1,024, with RoPE, RMSNorm, SwiGLU
  (hidden 2,048), QK-norm and tied embeddings: 75.5M non-embedding and 25.2M embedding parameters;
- torch.optim.Muon on the hidden matrices, AdamW on the embedding and the norms;
- bf16 autocast, torch.compile behind a flag that falls back to eager, a probed micro-batch with
  gradient accumulation, the learning rate constant after a linear warmup;
- a training-time budget (6 h), a checkpoint every 30 minutes, resume from it;
- held-out bits per byte every 20M tokens, the artefact rewritten after each reading.

Scoring (`score_docs`, which `a60c_refs.py` calls too, so the references are read by the same
code). Each held-out document is scored alone. The model's end-of-text token comes first, and the
document's own tokens follow in non-overlapping chunks of at most 1,024 inputs: chunk j reads
inputs [p, t1, ...][1024 j : 1024 j + n] and predicts the next token at each, so every token of
the document is predicted exactly once. Bits per byte is the documents' bits summed over their
UTF-8 bytes; the 95 % interval resamples documents.

Floors: a unigram model of our tokenizer fitted on the first 100M training tokens (add-one
smoothed), and the model at initialisation. Target and ceiling: GPT-2 small and SmolLM2-135M from
docs/log/a60c-refs.json, which the refs job writes first; this stage refuses to start without it.

The bars:
- C1: training tokens a second over the last hour of training time, with no bar.
- C2: E + B·D^-β fitted by least squares to the points after 50M tokens (E held at 0 or above).
  On course when the fit reaches GPT-2 small's bits per byte at or before the tokens 48 GPU-hours
  buy at C1's throughput. Two controls run beside it on synthetic curves: one that flattens above
  the target must read "not on course", and one that reaches it at half the budget must read
  "on course". If either reads otherwise, C2 is void.
- C3: final bits per byte at least 0.5 below the unigram floor.

Outputs: docs/log/a60c-pilot.json and .md, rewritten after every reading and at every
checkpoint. Checkpoints, the final weights and the shards stay in runs/a60c/. The pure parts
(scoring arithmetic, floors, the fit, C1-C3) need only numpy; torch is imported where it is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a60c_tokenizer as data  # noqa: E402  the held-out half, the training stream, the tokenizer's constants

SEQ_LEN = 1024
EVAL_EVERY = 20_000_000
FIT_AFTER = 50_000_000
UNIGRAM_TOKENS = 100_000_000
C2_GPU_HOURS = 48
C2_MIN_POINTS = 4
C3_MARGIN = 0.5
LN2 = math.log(2.0)
MIB = 2 ** 20

_T0 = time.time()


def say(msg: str) -> None:
    print(f"[a60c {time.time() - _T0:6.0f}s] {msg}", flush=True)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


@dataclass(frozen=True)
class Shape:
    """The decoder's shape. The defaults are the registered model; tests use smaller ones."""
    vocab: int = data.VOCAB_SIZE
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_hidden: int = 2048
    seq_len: int = SEQ_LEN
    rope_base: float = 10_000.0
    norm_eps: float = 1e-6


REGISTERED = Shape()


def param_counts(s: Shape) -> dict:
    """Parameters by kind, counted from the shape (the embedding is tied, so it is counted once)."""
    hd = s.d_model // s.n_heads
    attn = 2 * s.d_model * s.n_heads * hd + 2 * s.d_model * s.n_kv_heads * hd
    mlp = 3 * s.d_model * s.ffn_hidden
    norms = 2 * s.d_model + 2 * hd
    hidden = s.n_layers * (attn + mlp)
    non_emb = hidden + s.n_layers * norms + s.d_model
    emb = s.vocab * s.d_model
    return {"hidden_matrices": hidden, "norms": s.n_layers * norms + s.d_model, "non_embedding": non_emb,
            "embedding": emb, "total": non_emb + emb}


# ---- scoring (pure; shared with a60c_refs.py) ------------------------------------------------------


class Interrupted(Exception):
    """A stop was asked for in the middle of a reading; the reading is discarded."""


def chunk_spans(n_targets: int, max_len: int) -> list[tuple[int, int]]:
    """(start, length) of each chunk over a document's n targets: non-overlapping, at most `max_len` each."""
    if n_targets <= 0:
        raise ValueError("a document with no tokens cannot be scored")
    return [(s, min(max_len, n_targets - s)) for s in range(0, n_targets, max_len)]


def score_docs(nll_fn: Callable[[np.ndarray, np.ndarray], np.ndarray], docs_ids: Sequence[Sequence[int]],
               prefix_id: int, *, max_len: int = SEQ_LEN, batch_size: int = 8,
               is_oom: Callable[[BaseException], bool] | None = None,
               should_stop: Callable[[], bool] | None = None,
               progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Bits each document costs the model, scored alone in non-overlapping chunks.

    The sequence is [prefix, t1, ..., tn]. Chunk (s, L) feeds inputs seq[s:s+L] and scores targets
    seq[s+1:s+L+1], so t1..tn are each predicted once and no input is fed twice. `nll_fn(x, y)`
    takes int64 arrays [B, L] (inputs; targets, -1 where padded) and returns the natural-log loss at
    every position as float [B, L]. Chunks are sorted by length so a batch carries little padding;
    on an out-of-memory error the batch is halved and the same chunks are tried again.
    """
    seqs = [np.concatenate((np.asarray([prefix_id], dtype=np.int64), np.asarray(ids, dtype=np.int64)))
            for ids in docs_ids]
    chunks = [(d, s, n) for d, ids in enumerate(docs_ids) for s, n in chunk_spans(len(ids), max_len)]
    order = sorted(range(len(chunks)), key=lambda i: (-chunks[i][2], i))
    nats = np.zeros(len(docs_ids), dtype=np.float64)
    i, bs = 0, max(1, int(batch_size))
    while i < len(order):
        take = order[i:i + bs]
        width = chunks[take[0]][2]
        x = np.full((len(take), width), prefix_id, dtype=np.int64)
        y = np.full((len(take), width), -1, dtype=np.int64)
        for r, ci in enumerate(take):
            d, s, n = chunks[ci]
            x[r, :n] = seqs[d][s:s + n]
            y[r, :n] = seqs[d][s + 1:s + n + 1]
        try:
            nll = np.asarray(nll_fn(x, y), dtype=np.float64)
        except Exception as e:  # noqa: BLE001  only an out-of-memory error is handled; anything else is raised
            if is_oom is not None and is_oom(e) and bs > 1:
                bs //= 2
                continue
            raise
        per = np.where(y >= 0, nll, 0.0).sum(axis=1)
        for r, ci in enumerate(take):
            nats[chunks[ci][0]] += per[r]
        i += len(take)
        if progress is not None:
            progress(i, len(order))
        if should_stop is not None and should_stop():
            raise Interrupted
    return nats / LN2


def bpb(bits: np.ndarray, nbytes: np.ndarray) -> float:
    """Bits per byte, pooled: every document's bits over every document's bytes."""
    return float(np.sum(bits) / np.sum(nbytes))


def _rng(key: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))


def bootstrap_ratio(bits: np.ndarray, nbytes: np.ndarray, n_boot: int, key: str) -> list[float] | None:
    """A 95 % percentile interval for pooled bits per byte, resampling documents."""
    if n_boot <= 0:
        return None
    bits, nbytes = np.asarray(bits, float), np.asarray(nbytes, float)
    rng, n, out = _rng(key), len(bits), []
    for start in range(0, n_boot, 200):
        idx = rng.integers(0, n, size=(min(200, n_boot - start), n))
        out.append(bits[idx].sum(axis=1) / nbytes[idx].sum(axis=1))
    v = np.concatenate(out)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def paired_diff(bits_a: np.ndarray, bits_b: np.ndarray, nbytes: np.ndarray, n_boot: int, key: str) -> dict:
    """a - b in bits per byte on the same documents, with a 95 % interval from resampling documents together."""
    a, b, nb = (np.asarray(v, float) for v in (bits_a, bits_b, nbytes))
    diff = float((a.sum() - b.sum()) / nb.sum())
    rng, n, out = _rng(key), len(a), []
    for start in range(0, n_boot, 200):
        idx = rng.integers(0, n, size=(min(200, n_boot - start), n))
        out.append((a[idx].sum(axis=1) - b[idx].sum(axis=1)) / nb[idx].sum(axis=1))
    v = np.concatenate(out) if out else np.array([diff])
    return {"diff": diff, "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def reading(bits: np.ndarray, nbytes: np.ndarray, n_boot: int, key: str) -> dict:
    return {"bpb": bpb(bits, nbytes), "ci95": bootstrap_ratio(bits, nbytes, n_boot, key), "n_docs": int(len(bits)),
            "bits": float(np.sum(bits)), "bytes": int(np.sum(nbytes))}


def ci_text(p: Mapping) -> str:
    ci = p.get("ci95")
    return f" (95 % {ci[0]:.4f}-{ci[1]:.4f})" if ci else ""


# ---- the unigram floor (pure) --------------------------------------------------------------------------


def unigram_log2p(counts: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """log2 of each id's add-alpha probability; a held-out id never seen still costs a finite amount."""
    c = np.asarray(counts, dtype=np.float64)
    return np.log2((c + alpha) / (c.sum() + alpha * len(c)))


def unigram_doc_bits(docs_ids: Sequence[Sequence[int]], log2p: np.ndarray) -> np.ndarray:
    """Bits each document costs the unigram model: every token, with no context."""
    return np.array([-float(log2p[np.asarray(ids, dtype=np.int64)].sum()) for ids in docs_ids])


def shard_counts(maps: Sequence[np.ndarray], vocab: int, n_tokens: int, step: int = 10_000_000) -> tuple[np.ndarray, int]:
    """Token counts over the first `n_tokens` of the shards, in stream order, in slices to bound memory."""
    counts = np.zeros(vocab, dtype=np.int64)
    left = n_tokens
    for m in maps:
        for s in range(0, len(m), step):
            if left <= 0:
                return counts, n_tokens
            piece = np.asarray(m[s:s + min(step, left)])
            counts += np.bincount(piece, minlength=vocab)[:vocab]
            left -= len(piece)
    return counts, n_tokens - max(left, 0)


# ---- C1, C2, C3 (pure) --------------------------------------------------------------------------------


def last_hour(step_log: Sequence[Sequence[float]], window_s: float = 3600.0) -> dict | None:
    """Training tokens a second over the final `window_s` of training time.

    Each log row is (step, tokens after, training seconds after, step seconds, step tokens, loss).
    A step counts when it ended inside the window. Evaluations and checkpoints are outside the
    steps' seconds, so this is the trainer's own rate.
    """
    if not step_log:
        return None
    end = float(step_log[-1][2])
    rows = [r for r in step_log if float(r[2]) > end - window_s]
    secs = sum(float(r[3]) for r in rows)
    toks = sum(int(r[4]) for r in rows)
    return {"tokens_per_s": toks / secs if secs > 0 else None, "window_train_s": secs, "steps": len(rows),
            "tokens": toks, "full_hour": end >= window_s, "train_s_total": end}


def fit_power_law(D: Sequence[float], L: Sequence[float], *, scale: float = 1e9,
                  betas: np.ndarray | None = None) -> dict:
    """Least squares of L = E + B·(D/scale)^-β, with E >= 0 and B > 0.

    For fixed β the model is linear in (E, B), so each β on a log grid is solved exactly; the best
    is refined by a golden-section search between its neighbours. E below zero would be a
    negative irreducible loss, so such a solution is refitted through E = 0. A β where no B > 0
    fits is no decreasing power law and is skipped.
    """
    d = np.asarray(D, dtype=np.float64) / scale
    y = np.asarray(L, dtype=np.float64)
    if len(d) < 3:
        return {"ok": False, "reason": f"{len(d)} points; three parameters need at least 3"}
    grid = np.geomspace(0.01, 3.0, 300) if betas is None else np.asarray(betas, dtype=np.float64)

    def solve(beta: float):
        x = d ** -beta
        a = np.stack([np.ones_like(x), x], axis=1)
        (e, b), *_ = np.linalg.lstsq(a, y, rcond=None)
        if e < 0:
            e, b = 0.0, float(x @ y / (x @ x))
        if b <= 0:
            return None
        r = y - e - b * x
        return float(r @ r), float(e), float(b)

    sols = [solve(float(b)) for b in grid]
    valid = [k for k, s in enumerate(sols) if s is not None]
    if not valid:
        return {"ok": False, "reason": "no decreasing power law fits the points"}
    k = min(valid, key=lambda j: sols[j][0])
    lo, hi = math.log(grid[max(k - 1, 0)]), math.log(grid[min(k + 1, len(grid) - 1)])

    def cost(lb: float) -> float:
        s = solve(math.exp(lb))
        return math.inf if s is None else s[0]

    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c1, c2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = cost(c1), cost(c2)
    for _ in range(60):
        if f1 <= f2:
            b, c2, f2 = c2, c1, f1
            c1 = b - g * (b - a)
            f1 = cost(c1)
        else:
            a, c1, f1 = c1, c2, f2
            c2 = a + g * (b - a)
            f2 = cost(c2)
    best_beta = math.exp((a + b) / 2)
    best = solve(best_beta)
    if best is None or best[0] > sols[k][0]:
        best_beta, best = float(grid[k]), sols[k]
    sse, e, bcoef = best
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"ok": True, "E": e, "B": bcoef, "beta": best_beta, "D_scale": scale, "sse": sse,
            "r2": (1 - sse / ss_tot) if ss_tot > 0 else None, "n": int(len(d)), "E_held_at_zero": e == 0.0,
            "beta_at_grid_edge": bool(k in (0, len(grid) - 1))}


def tokens_to_reach(fit: Mapping, target: float) -> float:
    """The tokens at which the fitted curve comes down to `target`; infinity if it never does."""
    if not fit.get("ok"):
        return math.inf
    if target <= fit["E"]:
        return math.inf
    try:
        return fit["D_scale"] * (fit["B"] / (target - fit["E"])) ** (1.0 / fit["beta"])
    except OverflowError:  # Python floats raise rather than give inf: a small β with E just under the target
        return math.inf


def fitted_at(fit: Mapping, tokens: float) -> float | None:
    if not fit.get("ok") or not tokens:
        return None
    return fit["E"] + fit["B"] * (tokens / fit["D_scale"]) ** -fit["beta"]


def project_c2(points: Sequence[Mapping], target: float | None, tokens_per_s: float | None, *,
               fit_after: float = FIT_AFTER, gpu_hours: float = C2_GPU_HOURS,
               min_points: int = C2_MIN_POINTS) -> dict:
    """C2: is the held-out curve on course to reach `target` within the tokens `gpu_hours` buy?

    `points` are readings {"tokens", "bpb"}; those after `fit_after` tokens are fitted. A curve
    whose readings already reached the target is on course without a fit.
    """
    use = [(float(p["tokens"]), float(p["bpb"])) for p in points if float(p["tokens"]) > fit_after]
    budget = tokens_per_s * gpu_hours * 3600.0 if tokens_per_s else None
    out = {"target_bpb": target, "fit_after_tokens": fit_after, "gpu_hours": gpu_hours, "tokens_per_s": tokens_per_s,
           "budget_tokens": budget, "n_points": len(use), "min_points": min_points}
    if target is None or budget is None:
        return {**out, "assessable": False, "on_course": False,
                "reason": "no target" if target is None else "no throughput yet"}
    reached = [d for d, v in ((float(p["tokens"]), float(p["bpb"])) for p in points) if d > 0 and v <= target]
    if reached:
        return {**out, "assessable": True, "on_course": True, "reached_at_tokens": min(reached),
                "reason": "a reading is already at or below the target"}
    if len(use) < min_points:
        return {**out, "assessable": False, "on_course": False,
                "reason": f"{len(use)} readings after {fit_after:,.0f} tokens; the fit needs {min_points}"}
    fit = fit_power_law([d for d, _ in use], [v for _, v in use])
    d_star = tokens_to_reach(fit, target)
    finite = math.isfinite(d_star)  # JSON has no infinity: a target never reached is null with this flag
    return {**out, "assessable": bool(fit.get("ok")), "fit": fit, "fit_reaches_target": finite,
            "tokens_to_target": d_star if finite else None,
            "gpu_hours_to_target": d_star / tokens_per_s / 3600.0 if finite else None,
            "bpb_at_budget": fitted_at(fit, budget), "on_course": bool(fit.get("ok") and d_star <= budget),
            "reason": ("the fit reaches the target within the budget" if fit.get("ok") and d_star <= budget else
                       "the fit flattens at or above the target" if fit.get("ok") and target <= fit["E"] else
                       "the fit reaches the target only past the budget" if fit.get("ok") else fit.get("reason"))}


def c2_controls(points: Sequence[Mapping], target: float | None, tokens_per_s: float | None, *,
                fit_after: float = FIT_AFTER, gpu_hours: float = C2_GPU_HOURS,
                min_points: int = C2_MIN_POINTS) -> dict | None:
    """The registered mutant beside a positive control, run on synthetic curves at the measured token counts.

    - flattens: E = target + 0.1, the measured fit's B and β (B = 1, β = 0.5 without one). It must
      read "not on course".
    - reaches: E = target - 0.1, β = 0.5, B set so the curve meets the target at half the budget. It
      must read "on course".
    """
    if target is None or not tokens_per_s:
        return None
    budget = tokens_per_s * gpu_hours * 3600.0
    ds = [float(p["tokens"]) for p in points if float(p["tokens"]) > fit_after]
    if len(ds) < min_points:
        ds = list(np.arange(fit_after + 10e6, fit_after + 10e6 + 20e6 * 8, 20e6))
    real = project_c2(points, target, tokens_per_s, fit_after=fit_after, gpu_hours=gpu_hours, min_points=min_points)
    fit = real.get("fit") or {}
    b0, beta0 = (fit["B"], fit["beta"]) if fit.get("ok") else (1.0, 0.5)
    flat = [{"tokens": d, "bpb": target + 0.1 + b0 * (d / 1e9) ** -beta0} for d in ds]
    b_reach = 0.1 * (0.5 * budget / 1e9) ** 0.5
    reach = [{"tokens": d, "bpb": target - 0.1 + b_reach * (d / 1e9) ** -0.5} for d in ds]
    kw = dict(fit_after=fit_after, gpu_hours=gpu_hours, min_points=min_points)
    got_flat = project_c2(flat, target, tokens_per_s, **kw)["on_course"]
    got_reach = project_c2(reach, target, tokens_per_s, **kw)["on_course"]
    return {"flattens_above_target": {"expected": False, "got": got_flat, "pass": got_flat is False},
            "reaches_at_half_budget": {"expected": True, "got": got_reach, "pass": got_reach is True},
            "pass": got_flat is False and got_reach is True}


def c3_reading(final_bpb: float | None, unigram_bpb: float | None, margin: float = C3_MARGIN) -> dict:
    if final_bpb is None or unigram_bpb is None:
        return {"assessable": False, "pass": False}
    return {"assessable": True, "final_bpb": final_bpb, "unigram_bpb": unigram_bpb, "margin": margin,
            "bar": unigram_bpb - margin, "below_floor_by": unigram_bpb - final_bpb,
            "pass": bool(final_bpb <= unigram_bpb - margin)}


# ---- pre-tokenization -----------------------------------------------------------------------------


def write_json(path: Path, obj: dict) -> None:
    data.write_json(path, obj)


def load_manifest(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def pretokenize(tok, tok_sha: str, shard_dir: Path, heldout: data.HeldOutSet, *, target_tokens: int,
                shard_tokens: int, batch_rows: int = 2000, rows: Iterable[Mapping] | None = None,
                revision: str = data.DATASET_REVISION) -> dict:
    """Encode training rows into uint16 shards until `target_tokens`, resuming after the last closed shard.

    Each row becomes [<|endoftext|>] + its ids. `rows` replaces the network stream in tests.
    """
    eot = tok.token_to_id(data.EOT)
    if eot is None or tok.get_vocab_size(with_added_tokens=True) > 65_536:
        raise ValueError("the tokenizer needs <|endoftext|> and at most 65,536 ids for uint16 shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    mpath = shard_dir / "manifest.json"
    m = load_manifest(mpath)
    base = {"tokenizer_sha256": tok_sha, "dataset": data.DATASET, "config": data.DATASET_CONFIG, "revision": revision,
            "first_row": data.FIRST_TRAIN_ROW, "eot_id": eot, "dtype": "uint16",
            "heldout_sha256": heldout.fingerprint["docs_sha256"]}
    if m is not None:
        differ = {k: (m.get(k), v) for k, v in base.items() if m.get(k) != v}
        if differ:
            raise SystemExit(f"{rel(mpath)} was written for other inputs ({differ}); move the shard directory aside")
        if m.get("complete") and m["tokens"] >= target_tokens:
            say(f"pretokenize: complete already, {m['tokens']:,} tokens in {len(m['shards'])} shards")
            return m
    else:
        m = {**base, "target_tokens": target_tokens, "shard_tokens": shard_tokens, "shards": [], "tokens": 0,
             "next_row_after": None, "stats": data.new_stats(), "complete": False, "seconds": 0.0}
    m["target_tokens"] = target_tokens
    for part in shard_dir.glob("*.part"):
        part.unlink()
    stats = dict(m["stats"])
    stream = data.training_rows(heldout, stats, rows=rows, skip_through=m["next_row_after"], revision=revision)
    encode = getattr(tok, "encode_batch_fast", tok.encode_batch)
    t0 = time.time()
    total = tokens_at_start = m["tokens"]
    buf: list[np.ndarray] = []
    buf_tokens, buf_docs, first_row, last_row = 0, 0, None, None

    def close_shard() -> None:
        nonlocal buf, buf_tokens, buf_docs, first_row
        arr = np.ascontiguousarray(np.concatenate(buf), dtype="<u2")
        name = f"train_{len(m['shards']):04d}.bin"
        tmp = shard_dir / (name + ".part")
        arr.tofile(tmp)
        tmp.replace(shard_dir / name)
        m["shards"].append({"file": name, "tokens": int(arr.size), "docs": buf_docs, "first_row_idx": first_row,
                            "last_row_idx": last_row, "sha256": hashlib.sha256(memoryview(arr)).hexdigest()})
        m["tokens"] = int(sum(s["tokens"] for s in m["shards"]))
        m["next_row_after"] = last_row
        m["stats"] = dict(stats)
        m["seconds"] = round(m["seconds"] + time.time() - t_mark[0], 1)
        t_mark[0] = time.time()
        m["written"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
        write_json(mpath, m)
        buf, buf_tokens, buf_docs, first_row = [], 0, 0, None

    t_mark = [time.time()]
    batch: list[tuple[int, str]] = []
    done = False
    next_say = 0
    it = iter(stream)
    while not done:
        batch.clear()
        for idx, _rid, text in it:
            batch.append((idx, text))
            if len(batch) >= batch_rows:
                break
        if not batch:
            break
        for (idx, _), enc in zip(batch, encode([t for _, t in batch], add_special_tokens=False)):
            buf.append(np.asarray([eot, *enc.ids], dtype=np.uint16))
            n = len(enc.ids) + 1
            buf_tokens += n
            total += n
            buf_docs += 1
            first_row = idx if first_row is None else first_row
            last_row = idx
        if total >= next_say:
            say(f"[{total // 1_000_000}/{target_tokens // 1_000_000} Mtok] pretokenize: shard {len(m['shards'])}, row "
                f"{last_row:,}, {stats['rows_kept']:,} rows kept, "
                f"{(total - tokens_at_start) / max(time.time() - t0, 1e-9) / 1e6:.2f} Mtok/s")
            next_say = (total // 10_000_000 + 1) * 10_000_000
        if total >= target_tokens:
            done = True
        if buf_tokens >= shard_tokens or done:
            close_shard()
    if buf:
        close_shard()  # the stream ended before the target: keep what there is
    m["complete"] = True
    m["stream_ended_early"] = m["tokens"] < target_tokens
    m["written"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    write_json(mpath, m)
    say(f"pretokenize: {m['tokens']:,} tokens in {len(m['shards'])} shards, rows {data.FIRST_TRAIN_ROW:,} to "
        f"{m['next_row_after']:,}; dropped {m['stats']['dropped_heldout_id']} held-out ids, "
        f"{m['stats']['dropped_heldout_text']} held-out texts, {m['stats']['dropped_empty']} empty")
    return m


def check_manifest(m: Mapping, *, tok_sha: str, heldout_sha: str, shard_dir: Path, verify_hash: bool = False) -> None:
    """The shards are complete, from this tokenizer, past row 10,599, filtered against this held-out set, and on disk."""
    problems = []
    if not m.get("complete"):
        problems.append("pre-tokenization is not complete")
    if m.get("tokenizer_sha256") != tok_sha:
        problems.append("the shards were encoded with another tokenizer")
    if m.get("heldout_sha256") != heldout_sha:
        problems.append("the shards were filtered against another held-out set")
    if m.get("first_row") != data.FIRST_TRAIN_ROW:
        problems.append(f"the shards start at row {m.get('first_row')}")
    rows = [s["first_row_idx"] for s in m.get("shards", [])]
    if not rows or min(rows) < data.FIRST_TRAIN_ROW or (m["stats"]["min_row_idx"] or 0) < data.FIRST_TRAIN_ROW:
        problems.append(f"a training row index is below {data.FIRST_TRAIN_ROW:,}")
    for s in m.get("shards", []):
        p = shard_dir / s["file"]
        if not p.is_file() or p.stat().st_size != 2 * s["tokens"]:
            problems.append(f"{s['file']} is missing or the wrong size")
        elif verify_hash and hashlib.sha256(p.read_bytes()).hexdigest() != s["sha256"]:
            problems.append(f"{s['file']} does not match its sha256")
    if problems:
        raise SystemExit("the shards cannot be trained on: " + "; ".join(problems))


def manifest_digest(m: Mapping) -> str:
    return hashlib.sha256(json.dumps([s["sha256"] for s in m["shards"]]).encode()).hexdigest()


# ---- the data order ---------------------------------------------------------------------------------


class Windows:
    """Training windows of seq_len + 1 tokens, read from the shards in a seeded order.

    Windows start at multiples of seq_len inside a shard and never cross one, so each input token
    is fed once and the last target of a window is the first input of the next. The order is a
    seeded permutation of every window, so the run sees a stationary mix of the pre-tokenized rows
    whatever its length, and a position in the permutation is all a resume needs.
    """

    def __init__(self, maps: Sequence[np.ndarray], seq_len: int, seed: int) -> None:
        self.maps, self.seq_len = list(maps), seq_len
        counts = [max((len(m) - 1) // seq_len, 0) for m in self.maps]
        self.shard = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        self.start = np.concatenate([np.arange(c, dtype=np.int64) * seq_len for c in counts]) if counts else np.zeros(0, np.int64)
        self.order = np.random.default_rng(seed).permutation(len(self.shard))

    def __len__(self) -> int:
        return len(self.order)

    def batch(self, pos: int, n: int) -> np.ndarray:
        """Windows pos..pos+n-1 of the order, as int64 [n, seq_len + 1]."""
        if pos + n > len(self.order):
            raise IndexError("the pre-tokenized data is exhausted")
        out = np.empty((n, self.seq_len + 1), dtype=np.int64)
        for r, w in enumerate(self.order[pos:pos + n]):
            s = self.start[w]
            out[r] = self.maps[self.shard[w]][s:s + self.seq_len + 1]
        return out


# ---- torch: the model, the optimizers, the readings ------------------------------------------------


def rope_tables(seq_len: int, head_dim: int, base: float):
    """cos and sin, [seq_len, head_dim / 2], of the angle position × base^(-2i / head_dim)."""
    import torch

    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """Rotate each head's two halves by its position (x: [B, T, H, hd]), so q·k depends on positions only through their difference."""
    import torch

    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c, s = cos[None, :, None, :].to(x.dtype), sin[None, :, None, :].to(x.dtype)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def build_decoder(shape: Shape, seed: int | None = None):
    """The registered decoder (or a smaller one of the same parts), on the CPU, initialised from `seed`.

    Init is GPT-2's: N(0, 0.02) for the embedding and the input projections, divided by
    sqrt(2 · layers) for the two projections that write into the residual stream; norm gains 1.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if shape.d_model % shape.n_heads or shape.n_heads % shape.n_kv_heads:
        raise ValueError("d_model must split into n_heads, and n_heads into n_kv_heads groups")
    hd = shape.d_model // shape.n_heads
    group = shape.n_heads // shape.n_kv_heads

    class RMSNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return F.rms_norm(x, (x.shape[-1],), self.weight, shape.norm_eps)

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = shape.d_model
            self.attn_norm = RMSNorm(d)
            self.wq = nn.Linear(d, shape.n_heads * hd, bias=False)
            self.wk = nn.Linear(d, shape.n_kv_heads * hd, bias=False)
            self.wv = nn.Linear(d, shape.n_kv_heads * hd, bias=False)
            self.wo = nn.Linear(shape.n_heads * hd, d, bias=False)
            self.q_norm = RMSNorm(hd)
            self.k_norm = RMSNorm(hd)
            self.mlp_norm = RMSNorm(d)
            self.w1 = nn.Linear(d, shape.ffn_hidden, bias=False)  # gate
            self.w3 = nn.Linear(d, shape.ffn_hidden, bias=False)  # up
            self.w2 = nn.Linear(shape.ffn_hidden, d, bias=False)  # down

        def forward(self, x, cos, sin):
            b, t, _ = x.shape
            h = self.attn_norm(x)
            q = self.q_norm(self.wq(h).view(b, t, shape.n_heads, hd))
            k = self.k_norm(self.wk(h).view(b, t, shape.n_kv_heads, hd))
            v = self.wv(h).view(b, t, shape.n_kv_heads, hd)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            q, k, v = (z.transpose(1, 2) for z in (q.to(v.dtype), k.to(v.dtype), v))
            if group > 1:  # grouped-query attention: each KV head serves `group` query heads
                k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.wo(y.transpose(1, 2).reshape(b, t, shape.n_heads * hd))
            h = self.mlp_norm(x)
            return x + self.w2(F.silu(self.w1(h)) * self.w3(h))

    class Decoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shape = shape
            self.tok_emb = nn.Embedding(shape.vocab, shape.d_model)
            self.blocks = nn.ModuleList(Block() for _ in range(shape.n_layers))
            self.final_norm = RMSNorm(shape.d_model)
            cos, sin = rope_tables(shape.seq_len, hd, shape.rope_base)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
            std = 0.02
            nn.init.normal_(self.tok_emb.weight, std=std)
            for blk in self.blocks:
                for lin in (blk.wq, blk.wk, blk.wv, blk.w1, blk.w3):
                    nn.init.normal_(lin.weight, std=std)
                for lin in (blk.wo, blk.w2):
                    nn.init.normal_(lin.weight, std=std / math.sqrt(2 * shape.n_layers))

        def forward(self, idx, targets=None):
            t = idx.shape[1]
            x = self.tok_emb(idx)
            cos, sin = self.cos[:t], self.sin[:t]
            for blk in self.blocks:
                x = blk(x, cos, sin)
            logits = F.linear(self.final_norm(x), self.tok_emb.weight)  # the tied output layer
            if targets is None:
                return logits
            return F.cross_entropy(logits.float().view(-1, logits.shape[-1]), targets.reshape(-1))

    if seed is not None:
        torch.manual_seed(seed)
    return Decoder()


def split_params(model) -> tuple[list, list, dict]:
    """The speedrun's split: Muon on the blocks' 2-D matrices, AdamW on the embedding and every norm gain."""
    muon, adam, names = [], [], {"muon": [], "adamw": []}
    for name, p in model.named_parameters():
        if p.ndim == 2 and name.startswith("blocks."):
            muon.append(p)
            names["muon"].append(name)
        else:
            adam.append(p)
            names["adamw"].append(name)
    return muon, adam, names


def make_optimizers(model, *, muon_lr: float, adam_lr: float, momentum: float, device_type: str):
    """torch.optim.Muon (Keller Jordan's update, as torch 2.14 ships it) and AdamW, with no weight decay.

    Muon's "original" learning-rate adjustment scales a matrix's update by sqrt(max(1, out/in)),
    Keller's own; its Newton-Schulz coefficients and 5 steps are torch's defaults, which are his.
    """
    import torch

    if not hasattr(torch.optim, "Muon"):
        raise SystemExit(f"torch {torch.__version__} has no torch.optim.Muon; the pilot was built against 2.14")
    muon_p, adam_p, _ = split_params(model)
    muon = torch.optim.Muon(muon_p, lr=muon_lr, weight_decay=0.0, momentum=momentum, nesterov=True, ns_steps=5,
                            adjust_lr_fn="original")
    adamw = torch.optim.AdamW(adam_p, lr=adam_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                              fused=device_type == "cuda")
    for opt in (muon, adamw):
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    return muon, adamw


def optimizer_state_bytes(model) -> int:
    """What the optimizers will allocate at their first step: Muon's momentum, AdamW's two moments, fp32."""
    muon_p, adam_p, _ = split_params(model)
    return 4 * (sum(p.numel() for p in muon_p) + 2 * sum(p.numel() for p in adam_p))


def is_oom(e: BaseException) -> bool:
    import torch

    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def make_nll_fn(logits_fn: Callable, device, *, autocast_dtype=None, ce_rows: int = 2048) -> Callable:
    """Wrap a model as score_docs' `nll_fn`: per-token cross-entropy in fp32, computed in slices of `ce_rows` positions.

    Slicing keeps the fp32 copy of a [B, L, vocab] logits tensor from ever existing whole.
    """
    import contextlib

    import torch
    import torch.nn.functional as F

    def nll(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(x).to(device)
        yt = torch.from_numpy(y).to(device).clamp_min(0).reshape(-1)
        ctx = torch.autocast(device.type, dtype=autocast_dtype) if autocast_dtype is not None else contextlib.nullcontext()
        with torch.no_grad():
            with ctx:
                logits = logits_fn(xt)
            flat = logits.reshape(-1, logits.shape[-1])
            out = torch.empty(flat.shape[0], dtype=torch.float32, device=device)
            for s in range(0, flat.shape[0], ce_rows):
                out[s:s + ce_rows] = F.cross_entropy(flat[s:s + ce_rows].float(), yt[s:s + ce_rows], reduction="none")
            del logits, flat
        return out.view(y.shape).double().cpu().numpy()

    return nll


def probe_micro_batch(candidates: Sequence[int], try_fn: Callable[[int], int], *, fits: Callable[[int], bool],
                      oom: Callable[[BaseException], bool]) -> tuple[int, list[dict]]:
    """The largest candidate whose forward and backward run and whose peak, with the optimizers' state, fits.

    `try_fn(b)` runs one forward and backward at micro-batch b and returns its peak bytes. Errors
    other than running out of memory are raised: a compile failure is the caller's to handle.
    """
    log = []
    for b in sorted(set(candidates), reverse=True):
        try:
            peak = try_fn(b)
        except Exception as e:  # noqa: BLE001
            if oom(e):
                log.append({"micro_batch": b, "result": "out of memory"})
                continue
            raise
        ok = fits(peak)
        log.append({"micro_batch": b, "peak_mib": round(peak / MIB), "result": "fits" if ok else "too close to the limit"})
        if ok:
            return b, log
    raise RuntimeError(f"no micro-batch of {sorted(set(candidates))} fits: {log}")


# ---- the pilot --------------------------------------------------------------------------------------


@dataclass
class TrainConfig:
    shape: Shape = REGISTERED
    batch_tokens: int = 131_072
    micro_batch: int = 0  # 0: probe on the GPU
    max_micro_batch: int = 16
    warmup_steps: int = 150
    muon_lr: float = 0.02
    adam_lr: float = 0.003
    momentum: float = 0.95
    clip: float = 1.0
    budget_s: float = 6 * 3600.0
    ckpt_s: float = 1800.0
    eval_every: int = EVAL_EVERY
    eval_batch: int = 8
    seed: int = 0
    compile: bool = True
    n_boot: int = 2000
    log_every: int = 10
    max_steps: int | None = None  # tests stop by steps instead of time

    @property
    def seqs_per_step(self) -> int:
        if self.batch_tokens % self.shape.seq_len:
            raise ValueError("batch_tokens must be a multiple of seq_len")
        return self.batch_tokens // self.shape.seq_len


class Pilot:
    """One training run: its state, its readings, its checkpoints. The state dict is the checkpoint's truth.

    The artefact is rebuilt from the state each time, so after a crash the resumed run rewrites it
    from the last checkpoint and never carries a reading the checkpoint does not know.
    """

    def __init__(self, cfg: TrainConfig, *, windows: Windows, heldout_ids: Sequence[Sequence[int]],
                 heldout_bytes: np.ndarray, eot_id: int, run_dir: Path, device: str = "cuda",
                 context: dict | None = None, report: Callable[[dict], None] | None = None) -> None:
        import torch

        self.torch = torch
        self.cfg, self.windows = cfg, windows
        self.heldout_ids, self.heldout_bytes, self.eot = heldout_ids, np.asarray(heldout_bytes), eot_id
        self.run_dir, self.ckpt_path = run_dir, run_dir / "ckpt" / "last.pt"
        self.device = torch.device(device)
        self.context = context or {}
        self.report = report
        self.stop_requested = False
        self.model = build_decoder(cfg.shape, seed=cfg.seed).to(self.device)
        self.muon, self.adamw = make_optimizers(self.model, muon_lr=cfg.muon_lr, adam_lr=cfg.adam_lr,
                                                momentum=cfg.momentum, device_type=self.device.type)
        self.amp = torch.bfloat16 if self.device.type == "cuda" else None
        self.step_model = self.model
        self.micro = cfg.micro_batch or cfg.seqs_per_step
        self.state = {"step": 0, "tokens": 0, "train_s": 0.0, "wall_s": 0.0, "data_pos": 0, "next_eval": cfg.eval_every,
                      "points": [], "step_log": [], "init": None, "done": False, "stop_reason": None, "runs": [],
                      "peak_vram_mib": None, "last_doc_bits": None, "final_doc_bits": None, "oom_retries": 0}

    # -- checkpoints

    def save(self) -> None:
        torch = self.torch
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ckpt_path.with_name(self.ckpt_path.name + ".part")
        torch.save({"model": self.model.state_dict(), "muon": self.muon.state_dict(), "adamw": self.adamw.state_dict(),
                    "state": self.state, "config": asdict(self.cfg), "context_key": self.context.get("key")}, tmp)
        tmp.replace(self.ckpt_path)

    def load(self) -> bool:
        if not self.ckpt_path.is_file():
            return False
        ck = self.torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        if ck.get("context_key") != self.context.get("key"):
            raise SystemExit(f"{rel(self.ckpt_path)} belongs to another run (its data, tokenizer or held-out set "
                             "differ); start over with --fresh")
        saved = {k: v for k, v in ck["config"].items() if k not in ("micro_batch", "max_micro_batch", "compile",
                                                                    "eval_batch", "log_every", "max_steps", "budget_s")}
        mine = {k: v for k, v in asdict(self.cfg).items() if k in saved}
        if json.dumps(saved, sort_keys=True, default=str) != json.dumps(mine, sort_keys=True, default=str):
            raise SystemExit(f"{rel(self.ckpt_path)} was trained with other settings; start over with --fresh")
        self.model.load_state_dict(ck["model"])
        self.muon.load_state_dict(ck["muon"])
        self.adamw.load_state_dict(ck["adamw"])
        self.state = ck["state"]
        return True

    # -- the step

    def set_lr(self) -> float:
        scale = min(1.0, (self.state["step"] + 1) / max(1, self.cfg.warmup_steps))
        for opt in (self.muon, self.adamw):
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * scale
        return scale

    def forward_backward(self, batch: np.ndarray, weight: float = 1.0):
        """Forward and backward on one micro-batch of windows, the loss scaled by `weight`; returns the loss, detached."""
        torch = self.torch
        w = torch.from_numpy(batch).to(self.device, non_blocking=True)
        if self.amp is not None:
            with torch.autocast(self.device.type, dtype=self.amp):
                loss = self.step_model(w[:, :-1], w[:, 1:])
        else:
            loss = self.step_model(w[:, :-1], w[:, 1:])
        (loss * weight).backward()
        return loss.detach()

    def one_step(self) -> tuple[float, float]:
        """One optimizer step over seqs_per_step windows, in micro-batches. Returns (mean loss, grad norm)."""
        torch = self.torch
        n, mb = self.cfg.seqs_per_step, self.micro
        acc = n // mb
        pos = self.state["data_pos"]
        total = torch.zeros((), device=self.device)
        for k in range(acc):
            total += self.forward_backward(self.windows.batch(pos + k * mb, mb), 1.0 / acc)
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip if self.cfg.clip > 0 else float("inf"))
        self.muon.step()
        self.adamw.step()
        self.model.zero_grad(set_to_none=True)
        return float(total / acc), float(gnorm)

    def warm_up(self) -> None:
        """One untimed forward and backward at the current micro-batch, so the recompile a new shape needs stays out of train_s."""
        try:
            self.forward_backward(self.windows.batch(self.state["data_pos"], self.micro))
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
        finally:
            self.model.zero_grad(set_to_none=True)

    # -- readings

    def evaluate(self, key: str) -> np.ndarray:
        """Held-out bits per document now (bf16 autocast on the GPU, eager, no gradients)."""
        nll = make_nll_fn(self.model, self.device, autocast_dtype=self.amp)
        oom = is_oom if self.device.type == "cuda" else None
        return score_docs(nll, self.heldout_ids, self.eot, max_len=self.cfg.shape.seq_len,
                          batch_size=self.cfg.eval_batch, is_oom=oom, should_stop=lambda: self.stop_requested)

    def add_point(self, bits: np.ndarray, secs: float) -> dict:
        p = {"tokens": self.state["tokens"], "step": self.state["step"], "train_s": round(self.state["train_s"], 1),
             **reading(bits, self.heldout_bytes, self.cfg.n_boot, f"a60c-pilot-{self.cfg.seed}-{self.state['tokens']}"),
             "eval_s": round(secs, 1)}
        self.state["points"].append(p)
        self.state["last_doc_bits"] = [round(float(b), 4) for b in bits]
        return p

    # -- compile and the micro-batch

    def prepare(self) -> dict:
        """Compile if asked, and probe the micro-batch with the step's own forward and backward.

        A compile error (they are many and version-specific, and some only surface at the first
        call) falls back to eager and is recorded; running out of memory only moves the probe down.
        On the CPU (tests) the one candidate is the configured micro-batch and nothing is measured.
        """
        torch = self.torch
        cuda = self.device.type == "cuda"
        info = {"compile_asked": self.cfg.compile, "compiled": False, "compile_error": None, "probe": None}
        n = self.cfg.seqs_per_step
        if self.cfg.micro_batch:
            cands = [self.cfg.micro_batch]
        elif cuda:
            cands = [b for b in (64, 32, 16, 8, 4, 2, 1) if n % b == 0 and b <= self.cfg.max_micro_batch]
        else:
            cands = [n]
        state_bytes = optimizer_state_bytes(self.model) if not self.muon.state else 0  # resumed: already allocated
        if cuda:
            # What the allocator never sees: the CUDA context and anything else on the card, measured.
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            outside = total - free - torch.cuda.memory_reserved(self.device)
            info["memory"] = {"total_mib": total // MIB, "outside_allocator_mib": outside // MIB,
                              "optimizer_state_mib": state_bytes // MIB, "margin_mib": 256}

        def try_fn(b: int) -> int:
            """Two forward and backward passes at micro-batch b, so the second runs with the first's gradients held, as accumulation does."""
            self.model.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(self.device)
            try:
                for k in range(2):
                    self.forward_backward(self.windows.batch(k * b, b))
                if not cuda:
                    return 0
                torch.cuda.synchronize(self.device)
                return torch.cuda.max_memory_reserved(self.device)
            finally:
                self.model.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.empty_cache()

        def fits(peak: int) -> bool:
            return not cuda or peak + state_bytes + outside + 256 * MIB <= total

        if self.cfg.compile:
            try:
                self.step_model = torch.compile(self.model, dynamic=False)
                self.micro, info["probe"] = probe_micro_batch(cands, try_fn, fits=fits, oom=is_oom)
                info["compiled"] = True
                return info
            except Exception as e:  # noqa: BLE001
                info["compile_error"] = f"{type(e).__name__}: {str(e)[:500]}"
                say(f"torch.compile failed ({info['compile_error'][:160]}); falling back to eager")
                torch._dynamo.reset()
                self.step_model = self.model
        self.micro, info["probe"] = probe_micro_batch(cands, try_fn, fits=fits, oom=is_oom)
        return info

    # -- the loop

    def run(self) -> str:
        """Train until the budget, the data or a stop; read the held-out set on schedule. Returns why it stopped.

        "budget", "data exhausted" and a non-finite loss end the run (done). "interrupted" and the
        tests' "max_steps" leave it resumable from the checkpoint written on the way out.
        """
        torch = self.torch
        cfg, st = self.cfg, self.state
        if st["done"]:
            self.emit()
            return st["stop_reason"]
        t_wall = time.monotonic()
        if st["init"] is None:
            t0 = time.monotonic()
            try:
                bits = self.evaluate("init")
            except Interrupted:
                return "interrupted"
            p = self.add_point(bits, time.monotonic() - t0)
            st["init"] = p
            say(f"[eval] at initialisation: {p['bpb']:.4f} bits/byte{ci_text(p)} in {p['eval_s']:.0f} s")
            self.emit()
        prep = self.prepare()
        run_info = {"started": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "from_step": st["step"],
                    "micro_batch": self.micro, **prep}
        st["runs"].append(run_info)
        say(f"micro-batch {self.micro} x {cfg.seqs_per_step // self.micro} accumulation = {cfg.batch_tokens:,} tokens a "
            f"step; compiled {prep['compiled']}")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        last_ckpt = last_log = time.monotonic()
        reason = None
        rewarm = False
        while True:
            if self.stop_requested:
                say("a stop was asked for (SIGINT or SIGTERM): writing a checkpoint")
                reason = "interrupted"
                break
            if cfg.max_steps is not None and st["step"] >= cfg.max_steps:
                reason = "max_steps"
                break
            if st["train_s"] >= cfg.budget_s:
                reason = "budget"
                break
            if st["data_pos"] + cfg.seqs_per_step > len(self.windows):
                reason = "data exhausted"
                break
            scale = self.set_lr()
            try:
                if rewarm:
                    self.warm_up()
                    rewarm = False
                t0 = time.perf_counter()
                loss, gnorm = self.one_step()
            except Exception as e:  # noqa: BLE001
                if self.device.type == "cuda" and is_oom(e) and self.micro > 1:
                    # Nothing advanced: data_pos, tokens and train_s move only after a step succeeds.
                    self.model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    self.micro //= 2
                    st["oom_retries"] += 1
                    run_info["micro_batch_after_oom"] = self.micro
                    rewarm = True
                    say(f"out of memory in a step; micro-batch now {self.micro}, the step is redone")
                    continue
                raise
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt = time.perf_counter() - t0
            st["step"] += 1
            st["data_pos"] += cfg.seqs_per_step
            st["tokens"] += cfg.batch_tokens
            st["train_s"] += dt
            st["step_log"].append([st["step"], st["tokens"], round(st["train_s"], 4), round(dt, 4), cfg.batch_tokens,
                                   round(loss, 5)])
            if not math.isfinite(loss):
                reason = "the loss is not finite"
                break
            now = time.monotonic()
            if st["step"] % cfg.log_every == 0 or now - last_log >= 60:
                c1 = last_hour(st["step_log"], window_s=600.0)
                say(f"[{int(st['train_s'])}/{int(cfg.budget_s)} s] step {st['step']} | {st['tokens'] / 1e6:.1f}M tokens | "
                    f"loss {loss:.4f} | grad {gnorm:.2f} | {c1['tokens_per_s']:.0f} tok/s (10 min) | lr x{scale:.2f}")
                last_log = now
            if st["tokens"] >= st["next_eval"]:
                t0 = time.monotonic()
                try:
                    bits = self.evaluate("curve")
                except Interrupted:
                    reason = "interrupted"
                    break
                p = self.add_point(bits, time.monotonic() - t0)
                st["next_eval"] = (st["tokens"] // cfg.eval_every + 1) * cfg.eval_every
                say(f"[eval] {p['tokens'] / 1e6:.1f}M tokens: {p['bpb']:.4f} bits/byte{ci_text(p)} in {p['eval_s']:.0f} s")
                self.emit()
            if time.monotonic() - last_ckpt >= cfg.ckpt_s:
                st["wall_s"] += time.monotonic() - t_wall
                t_wall = time.monotonic()
                self.note_vram()
                self.save()
                last_ckpt = time.monotonic()
                say(f"checkpoint at step {st['step']} -> {rel(self.ckpt_path)}")
                self.emit()
        if reason != "interrupted" and st["points"][-1]["step"] != st["step"]:
            t0 = time.monotonic()
            try:
                p = self.add_point(self.evaluate("final"), time.monotonic() - t0)
                say(f"[eval] final, {p['tokens'] / 1e6:.1f}M tokens: {p['bpb']:.4f} bits/byte{ci_text(p)}")
            except Interrupted:
                reason = "interrupted"
        st["wall_s"] += time.monotonic() - t_wall
        st["stop_reason"] = reason
        st["done"] = reason in ("budget", "data exhausted", "the loss is not finite")
        if st["done"]:
            st["final_doc_bits"] = st["last_doc_bits"]
        self.note_vram()
        self.save()
        self.emit()
        return reason

    def note_vram(self) -> None:
        if self.device.type == "cuda":
            peak = self.torch.cuda.max_memory_allocated(self.device) / MIB
            self.state["peak_vram_mib"] = max(self.state["peak_vram_mib"] or 0, round(peak))

    def emit(self) -> None:
        """Rewrite the artefact. A failure here is logged, not raised: it must not cost the training since the
        last checkpoint. The stage writes the final artefact once more after the run, and that write is strict."""
        if self.report is None:
            return
        try:
            self.report(self.state)
        except Exception:  # noqa: BLE001
            import traceback

            say("the report could not be written; training goes on:\n" + traceback.format_exc(limit=4))


# ---- the report -------------------------------------------------------------------------------------


def summarize(state: Mapping, ctx: Mapping, cfg: TrainConfig) -> dict:
    """Every registered reading from the state: the curve, C1, C2 with its controls, C3, floors, target and ceiling."""
    points = state["points"]
    c1 = last_hour(state["step_log"])
    tps = c1["tokens_per_s"] if c1 else None
    target = ctx["refs"].get("gpt2", {}).get("bpb")
    c2 = project_c2(points, target, tps)
    controls = c2_controls(points, target, tps)
    final = points[-1] if points and points[-1]["step"] == state["step"] and state["step"] > 0 else None
    c3 = c3_reading(final["bpb"] if final and state.get("done") else None, ctx["unigram"]["bpb"])
    counts = param_counts(cfg.shape)
    out = {
        "c1": {**(c1 or {}), "bar": "none, as pre-registered",
               "gpu_hours_per_billion_tokens": (1e9 / tps / 3600.0) if tps else None,
               "hours_for_20_tokens_a_parameter": (20 * counts["total"] / tps / 3600.0) if tps else None},
        "c2": {**c2, "controls": controls, "void": bool(controls is not None and not controls["pass"]),
               "holds": bool(c2.get("on_course") and c2.get("assessable") and controls is not None and controls["pass"])},
        "c3": c3,
    }
    if state.get("final_doc_bits") is not None:
        bits = np.asarray(state["final_doc_bits"], float)
        nb = np.asarray(ctx["heldout_bytes"], float)
        out["final_vs_refs"] = {name: paired_diff(bits, np.asarray(r["doc_bits"], float), nb, cfg.n_boot,
                                                  f"a60c-pair-{name}")
                                for name, r in ctx["refs"].items() if r.get("doc_bits") is not None}
    return out


def build_report(state: Mapping, ctx: Mapping, cfg: TrainConfig) -> dict:
    s = summarize(state, ctx, cfg)
    status = "done" if state.get("done") else ("interrupted" if state.get("stop_reason") == "interrupted" else "running")
    return {
        "row": "A60c",
        "preregistration": "docs/plan/endgame.md, 'A60c, pre-registered 2026-10-11'",
        "script": "scripts/a60c_pretrain.py",
        "config": "configs/a60c-pilot.json",
        "written": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "status": status,
        "stop_reason": state.get("stop_reason"),
        "verdict": {"c1_tokens_per_s": s["c1"].get("tokens_per_s"), "c2_on_course": s["c2"]["holds"],
                    "c2_void": s["c2"]["void"], "c3_pass": s["c3"]["pass"],
                    "final_bpb": state["points"][-1]["bpb"] if state.get("done") and state["points"] else None,
                    "reading": ("C2 holds: a long run is registered with its own bars" if s["c2"]["holds"] else
                                "C2 fails or is void: A60c stops at this size, its measured throughput recorded")
                    if state.get("done") else "not final"},
        "curve": state["points"],
        "c1": s["c1"], "c2": s["c2"], "c3": s["c3"],
        "floors": {"unigram": ctx["unigram"], "at_initialisation": state.get("init")},
        "references": {name: {k: v for k, v in r.items() if k != "doc_bits"} for name, r in ctx["refs"].items()},
        "final_vs_refs": s.get("final_vs_refs"),
        "model": {"shape": asdict(cfg.shape), "params": param_counts(cfg.shape),
                  "parts": ["RoPE", "RMSNorm", "SwiGLU", "QK-norm", "tied embeddings", "grouped-query attention"]},
        "training": {"optimizer": {"muon": {"lr": cfg.muon_lr, "momentum": cfg.momentum, "nesterov": True, "ns_steps": 5,
                                            "weight_decay": 0.0, "adjust_lr_fn": "original", "on": "the blocks' 2-D matrices"},
                                   "adamw": {"lr": cfg.adam_lr, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0,
                                             "on": "the tied embedding and every norm gain"},
                                   "schedule": f"linear warmup over {cfg.warmup_steps} steps, then constant",
                                   "grad_clip": cfg.clip},
                     "batch_tokens": cfg.batch_tokens, "seq_len": cfg.shape.seq_len, "seed": cfg.seed,
                     "budget_train_h": cfg.budget_s / 3600.0, "checkpoint_every_min": cfg.ckpt_s / 60.0,
                     "eval_every_tokens": cfg.eval_every, "steps": state["step"], "tokens": state["tokens"],
                     "train_h": state["train_s"] / 3600.0, "wall_h": state["wall_s"] / 3600.0,
                     "peak_vram_mib": state.get("peak_vram_mib"), "runs": state["runs"],
                     "oom_retries": state.get("oom_retries", 0),
                     "loss_last": state["step_log"][-1][5] if state["step_log"] else None,
                     # every 25th step and the last: [step, tokens, training seconds, step seconds, loss]; the
                     # throughput across the run can be re-derived from it, C1's own window from the checkpoint
                     "loss_curve": [[r[0], r[1], r[2], r[3], r[5]] for k, r in enumerate(state["step_log"])
                                    if r[0] % 25 == 0 or k == len(state["step_log"]) - 1]},
        "data": ctx["data"],
        "heldout": ctx["heldout"],
        "environment": ctx.get("environment"),
        "choices": CHOICES,
    }


CHOICES = [
    "Batch 131,072 tokens a step (128 sequences of 1,024); the registration is silent on it.",
    "Muon lr 0.02, momentum 0.95, Nesterov, 5 Newton-Schulz steps, Keller's 'original' shape scaling, no weight "
    "decay (torch.optim.Muon, which torch 2.14 ships); AdamW lr 0.003, betas 0.9/0.95, no weight decay, on the tied "
    "embedding and the norm gains; warmup 150 steps (about 20M tokens); gradient clipping at 1.0. Untuned: one run.",
    "Init: GPT-2's (N(0, 0.02); the residual projections divided by sqrt(2 x 12)); RoPE base 10,000; RMSNorm eps 1e-6; "
    "QK-norm is an RMSNorm over each head before RoPE.",
    "The budget counts training steps only; held-out readings, checkpoints, compiling and the micro-batch probe are "
    "outside it, so C1 is the trainer's rate and the 48 GPU-hours of C2 are training hours.",
    "Training order: a seeded permutation of every 1,025-token window of the pre-tokenized rows (documents packed "
    "with <|endoftext|> before each, as scored); no window is fed twice.",
    "Scoring: our model under bf16 autocast, the references in fp32 (nanowhale needs it); every model's first "
    "context token is its own end-of-text token, the token each saw before a document in packed training.",
    "C2 fit: E is held at or above 0; at least 4 readings after 50M tokens, else C2 is not assessable and does not "
    "hold. A reading already at or below GPT-2 small's counts as on course.",
    "The unigram floor: add-one smoothing over the 32,768 ids, fitted on the first 100M tokens of the shards in stream "
    "order (the <|endoftext|> separators included).",
]


def write_md(path: Path, rep: Mapping) -> None:
    v, c1, c2, c3 = rep["verdict"], rep["c1"], rep["c2"], rep["c3"]

    def f(x, nd=4):
        return "n/a" if x is None else (f"{x:,.{nd}f}" if isinstance(x, float) else f"{x:,}")

    lines = [
        "# A60c: a pilot of an English model of our own",
        "",
        f"Written by `scripts/a60c_pretrain.py` (config `configs/a60c-pilot.json`) on {rep['written']}; status "
        f"**{rep['status']}**{' (' + str(rep['stop_reason']) + ')' if rep['stop_reason'] else ''}. Every number is in "
        "`docs/log/a60c-pilot.json`; the pre-registration is `docs/plan/endgame.md`, \"A60c, pre-registered 2026-10-11\".",
        "",
        f"- **C1, throughput over the last hour (no bar):** {f(c1.get('tokens_per_s'), 0)} tokens a second"
        f" ({f(c1.get('gpu_hours_per_billion_tokens'), 1)} GPU-hours a billion tokens; full hour: {c1.get('full_hour')}).",
    ]
    if c2.get("fit"):
        fit = c2["fit"]
        reach = (f"reached at {f(c2['tokens_to_target'], 0)} tokens" if c2.get("tokens_to_target") is not None
                 else "never reached by the fit")
        why = str(c2.get("reason") or "")
        why = why[:1].upper() + why[1:]
        lines.append(f"- **C2, on course:** {'yes' if c2['holds'] else 'no'}{' (VOID: a control failed)' if c2['void'] else ''}."
                     f" Fit E {f(fit.get('E'))} + B {f(fit.get('B'))} (D/1e9)^-{f(fit.get('beta'), 3)} on {c2['n_points']} readings"
                     f" after 50M tokens; GPT-2 small's {f(c2['target_bpb'])} bits/byte {reach}; 48 GPU-hours buy"
                     f" {f(c2.get('budget_tokens'), 0)}; fitted at the budget {f(c2.get('bpb_at_budget'))}. {why}.")
    else:
        lines.append(f"- **C2, on course:** {'yes' if c2.get('holds') else 'no'} ({c2.get('reason')}).")
    lines.append(f"- **C3, it learned:** {'pass' if c3.get('pass') else 'fail'}" +
                 (f": final {f(c3['final_bpb'])} against the unigram floor {f(c3['unigram_bpb'])} - {c3['margin']}"
                  f" = {f(c3['bar'])}." if c3.get("assessable") else " (not final yet)."))
    lines += ["", f"**Reading:** {v['reading']}.", "",
              f"## Held-out bits per byte (A60a1's FineWeb-Edu held-out half, {rep['heldout'].get('scored_docs', 0):,} documents)",
              "",
              "| tokens | step | training h | bits/byte | 95 % |", "|---|---|---|---|---|"]
    def ci(p):
        lo, hi = p.get("ci95") or [None, None]
        return f"{f(lo)}–{f(hi)}"

    for p in rep["curve"]:
        lines.append(f"| {p['tokens']:,} | {p['step']:,} | {p['train_s'] / 3600:.2f} | {p['bpb']:.4f} | {ci(p)} |")
    lines += ["", "## Floors, target, ceiling", "", "| what | bits/byte | 95 % |", "|---|---|---|"]
    u = rep["floors"]["unigram"]
    lines.append(f"| unigram floor (fitted on the first {u.get('fitted_on_tokens', 0):,} training tokens) | {u['bpb']:.4f}"
                 f" | {ci(u)} |")
    i = rep["floors"]["at_initialisation"]
    if i:
        lines.append(f"| our model at initialisation | {i['bpb']:.4f} | {ci(i)} |")
    for name, r in rep["references"].items():
        if r.get("bpb") is not None:
            lines.append(f"| {name} ({r.get('role')}) | {r['bpb']:.4f} | {ci(r)} |")
        else:
            lines.append(f"| {name} ({r.get('role')}) | not scored | {str(r.get('error'))[:80]} |")
    t = rep["training"]
    lines += ["", "## Run", "",
              f"{rep['model']['params']['non_embedding']:,} non-embedding and {rep['model']['params']['embedding']:,} embedding"
              f" parameters; {t['steps']:,} steps, {t['tokens']:,} tokens, {t['train_h']:.2f} training hours,"
              f" {t['wall_h']:.2f} wall hours; peak VRAM {t['peak_vram_mib']} MiB; runs: "
              + "; ".join(f"from step {r['from_step']}, micro-batch {r['micro_batch']}, compiled {r['compiled']}"
                          for r in t["runs"]) + ".",
              "", "## Choices where the registration is silent", ""] + [f"- {c}" for c in rep["choices"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---- the stages -------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=("pretokenize", "train"), required=True)
    ap.add_argument("--tokenizer", default="runs/a60c/tokenizer.json")
    ap.add_argument("--run-dir", default="runs/a60c")
    ap.add_argument("--data-dir", default="data/a60")
    ap.add_argument("--a60a1-json", default="docs/log/a60a1.json")
    ap.add_argument("--threads", type=int, default=8, help="tokenizers' threads (RAYON_NUM_THREADS)")
    # pretokenize
    ap.add_argument("--target-tokens", type=int, default=700_000_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    # train
    ap.add_argument("--refs", default="docs/log/a60c-refs.json")
    ap.add_argument("--json", default="docs/log/a60c-pilot.json")
    ap.add_argument("--md", default="docs/log/a60c-pilot.md")
    ap.add_argument("--budget-hours", type=float, default=6.0, help="training hours (steps only)")
    ap.add_argument("--ckpt-minutes", type=float, default=30.0)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--batch-tokens", type=int, default=131_072)
    ap.add_argument("--micro-batch", type=int, default=0, help="0: probe the largest that fits")
    ap.add_argument("--max-micro-batch", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=0.003)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fresh", action="store_true", help="move an existing checkpoint aside and start over")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", type=int, default=0,
                    help="a rehearsal of the whole stage: a tiny model, the first N held-out documents, the CPU allowed; "
                         "its numbers mean nothing and the report says so")
    return ap.parse_args(argv)


def resolve(p: str) -> Path:
    return data.resolve(p)


def load_tokenizer(path: Path):
    import tokenizers

    if not path.is_file():
        raise SystemExit(f"{rel(path)} is missing: run configs/a60c-tokenizer.json first")
    return tokenizers.Tokenizer.from_file(str(path)), data.sha256_file(path)


def stage_pretokenize(args: argparse.Namespace) -> int:
    tok, tok_sha = load_tokenizer(resolve(args.tokenizer))
    held = data.heldout_fineweb(resolve(args.data_dir), resolve(args.a60a1_json))
    pretokenize(tok, tok_sha, resolve(args.run_dir) / "shards", held, target_tokens=args.target_tokens,
                shard_tokens=args.shard_tokens)
    return 0


def load_refs(path: Path, heldout_sha: str, limit_docs: int | None = None,
              doc_bytes: Sequence[int] | None = None) -> dict:
    """The references' readings, checked to be on this held-out set in full; GPT-2 small's must be there (C2's target).

    `doc_bytes`, the pilot's documents' bytes in its order, must equal the file's: the digest is
    taken in id order, so only this catches a reordering that would misalign the per-document bits.
    """
    if not path.is_file():
        raise SystemExit(f"{rel(path)} is missing: run configs/a60c-refs.json before the pilot (C2 reads GPT-2 from it)")
    refs = json.loads(path.read_text(encoding="utf-8"))
    if refs.get("heldout", {}).get("docs_sha256") != heldout_sha or refs.get("limit_docs") != limit_docs:
        raise SystemExit(f"{rel(path)} was scored on another or a partial held-out set")
    if doc_bytes is not None and refs.get("doc_bytes") is not None and list(refs["doc_bytes"]) != list(doc_bytes):
        raise SystemExit(f"{rel(path)} lists its documents in another order than the pilot's")
    models = refs["models"]
    if not models.get("gpt2", {}).get("scored"):
        raise SystemExit(f"GPT-2 small is not scored in {rel(path)}; C2 has no target")
    return {name: {k: r.get(k) for k in ("role", "repo", "revision", "scored", "bpb", "ci95", "error", "doc_bits",
                                         "bytes_per_token", "leak")} for name, r in models.items()}


def stage_train(args: argparse.Namespace) -> int:
    import torch

    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))
    run_dir = resolve(args.run_dir)
    tok, tok_sha = load_tokenizer(resolve(args.tokenizer))
    eot = tok.token_to_id(data.EOT)
    vocab = tok.get_vocab_size(with_added_tokens=True)
    if args.smoke:
        shape = Shape(vocab=vocab, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, seq_len=128)
        say(f"SMOKE: a {shape.d_model}-wide, {shape.n_layers}-layer model on the first {args.smoke} held-out documents; "
            "nothing here is a reading of A60c")
    else:
        shape = REGISTERED
        if vocab != REGISTERED.vocab:
            raise SystemExit("the tokenizer's size is not the registered 32,768")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no CUDA device: the train stage runs on the laptop's GPU")
    if args.device != "cuda" and not args.smoke:
        raise SystemExit("only a --smoke rehearsal runs off the GPU")
    held = data.heldout_fineweb(resolve(args.data_dir), resolve(args.a60a1_json))
    heldout_sha = held.fingerprint["docs_sha256"]
    docs = held.docs[:args.smoke] if args.smoke else held.docs
    m = load_manifest(run_dir / "shards" / "manifest.json")
    if m is None:
        raise SystemExit("no shards: run --stage pretokenize first")
    check_manifest(m, tok_sha=tok_sha, heldout_sha=heldout_sha, shard_dir=run_dir / "shards")
    nbytes = np.array([len(d.text.encode("utf-8")) for d in docs], dtype=np.int64)
    refs = load_refs(resolve(args.refs), heldout_sha, args.smoke or None, doc_bytes=nbytes.tolist())
    ids = data.encode_ids(tok, [d.text for d in docs])
    maps = [np.memmap(run_dir / "shards" / s["file"], dtype="<u2", mode="r", shape=(s["tokens"],)) for s in m["shards"]]
    counts, fitted_on = shard_counts(maps, vocab, UNIGRAM_TOKENS)
    ubits = unigram_doc_bits(ids, unigram_log2p(counts))
    unigram = {**reading(ubits, nbytes, args.n_boot, "a60c-unigram"), "fitted_on_tokens": fitted_on, "smoothing": "add-one"}
    say(f"unigram floor: {unigram['bpb']:.4f} bits/byte (fitted on {fitted_on:,} tokens)")

    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    cfg = TrainConfig(shape=shape, batch_tokens=args.batch_tokens, micro_batch=args.micro_batch,
                      max_micro_batch=args.max_micro_batch, warmup_steps=args.warmup_steps, muon_lr=args.muon_lr,
                      adam_lr=args.adam_lr, clip=args.clip, budget_s=args.budget_hours * 3600.0,
                      ckpt_s=args.ckpt_minutes * 60.0, eval_every=args.eval_every, eval_batch=args.eval_batch,
                      seed=args.seed, compile=args.compile, n_boot=args.n_boot)
    key = hashlib.sha256(f"{tok_sha}|{manifest_digest(m)}|{heldout_sha}|{args.smoke}".encode()).hexdigest()
    windows = Windows(maps, cfg.shape.seq_len, cfg.seed)
    n_tok = int(sum(len(x) for x in ids))
    env = {"torch": torch.__version__, "python": sys.version.split()[0], "device": args.device}
    if args.device == "cuda":
        dev = torch.cuda.get_device_properties(0)
        env.update(gpu=dev.name, vram_mib=dev.total_memory // MIB)
    ctx = {"refs": refs, "unigram": unigram, "heldout_bytes": nbytes.tolist(),
           "heldout": {**held.fingerprint, "matches_a60a1": True, "scored_docs": len(docs), "n_tokens": n_tok,
                       "bytes_per_token": float(nbytes.sum() / n_tok)},
           "data": {"tokenizer_sha256": tok_sha, "shards": len(m["shards"]), "tokens": m["tokens"],
                    "windows": len(windows), "rows": [data.FIRST_TRAIN_ROW, m["next_row_after"]],
                    "min_row_idx": m["stats"]["min_row_idx"], "filter": m["stats"], "revision": m["revision"],
                    "shards_digest": manifest_digest(m), "pretokenize_s": m.get("seconds")},
           "environment": env}
    json_path, md_path = resolve(args.json), resolve(args.md)

    def report(state: Mapping) -> None:
        rep = build_report(state, ctx, cfg)
        if args.smoke:
            rep["smoke"] = {"docs": args.smoke, "note": "a rehearsal with a tiny model: no number here is A60c's"}
        write_json(json_path, rep)
        write_md(md_path, rep)

    pilot = Pilot(cfg, windows=windows, heldout_ids=ids, heldout_bytes=nbytes, eot_id=eot, run_dir=run_dir,
                  device=args.device, context={"key": key}, report=report)
    if args.fresh and pilot.ckpt_path.is_file():
        aside = pilot.ckpt_path.with_name(f"last-{time.strftime('%Y%m%dT%H%M%S')}.pt")
        pilot.ckpt_path.replace(aside)
        say(f"--fresh: the old checkpoint is now {rel(aside)}")
    if pilot.load():
        say(f"resumed from {rel(pilot.ckpt_path)}: step {pilot.state['step']}, {pilot.state['tokens']:,} tokens, "
            f"{pilot.state['train_s'] / 3600:.2f} training hours")

    def on_signal(signum, frame):
        # Only the flag: a print here can land inside a blocked stdout write and raise. The loop says it.
        pilot.stop_requested = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    reason = pilot.run()
    if reason != "interrupted":
        torch.save(pilot.model.state_dict(), run_dir / "final_model.pt")
    report(pilot.state)  # strict: a report that cannot be written now fails the job, after the weights are safe
    say(f"stopped: {reason}; wrote {rel(json_path)} and {rel(md_path)}")
    return 130 if reason == "interrupted" else (1 if reason == "the loss is not finite" else 0)


def main(argv: Sequence[str] | None = None) -> int:
    global _T0
    _T0 = time.time()
    args = parse_args(argv)
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))
    os.environ.setdefault("RAYON_RS_NUM_CPUS", str(args.threads))
    return stage_pretokenize(args) if args.stage == "pretokenize" else stage_train(args)


if __name__ == "__main__":
    data.run_and_exit(main)  # the pre-tokenize stage leaves a stream half-read; see run_and_exit
