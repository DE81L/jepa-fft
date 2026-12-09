"""Row A14 T5: the correction scorer -- p(this candidate is what the new sentence supersedes).

(Named ``supersede`` because `jepa.mind.correct` is row A19's draft corrector, a different thing.)

T3 retired an older entry only when a sentence was *marked* as a correction by its cue, and the
cue was dev's wording: on test it never fired (`docs/plan/endgame.md` row A14, "T3 on test"). T4
showed that a hand rule on content alone cannot stand in for the cue: about 5,400 sentences of the
dev complement are not updates, and the key floor plus the attribute veto let 3.8 % of them
retire something where the bar allows 1.6 % (`docs/research/22-memory-reader-interface.md`, "T3
on test and T4 design"). What is left is to *learn* the decision from pairs, on the train split,
whose templates and correction wrappers are disjoint from dev's and test's.

**Input** (``FEATURE_SPEC``): one row per (new sentence, live same-subject candidate above the
floor) pair, both keys the frozen backbone's pooled recall key (`types.Encoded.key`, unit-
normalised here): ``k_new, k_old, k_new * k_old, |k_new - k_old|, pe_new, pe_old, cos``, where
``pe`` is `checkpoints/mind-attr.npz`'s entry head on each key (fitted on train). The product and
the absolute difference let a linear model read *which coordinates agree*, which a cosine
flattens into one number; the two ``pe`` say *what* each sentence is about.

**Model.** ``hidden = 0`` is logistic regression; ``hidden > 0`` is a one-hidden-layer ReLU MLP
with a sigmoid output. Both are kept because the errors T4 found are conjunctions -- the same
attribute *and* a changed value *and* not a name introduction -- which a linear score over
concatenated features can only approximate; the MLP can form them, at the price of more
parameters. `scripts/train_correct.py` fits both and keeps the one with the higher objective on
the train holdout (the simpler on a tie). Standardisation is part of the model and saved with it.

**Rule** (`jepa.mind.system.Mind._retire_scored`): every written sentence scores its candidates
and the best is retired if its probability is at least ``threshold``. ``floor`` and ``threshold``
travel in the file's metadata with the feature spec, the training data's sha and the probe's
fingerprint, so a `Mind` cannot read the scorer through a different probe.

Numpy only; deterministic given the seed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np

FORMAT = "jepa-mind-correct/1"
FEATURE_SPEC = "k_new,k_old,k_new*k_old,|k_new-k_old|,pe_new,pe_old,cos(k_new,k_old); keys unit-normalised"
# The candidate floor T5 pre-registered: live same-subject entries at key cosine >= 0.55, where the
# T4 replay still reached recall 0.86 with the probe veto (row A14, "T5, pre-registered").
DEFAULT_FLOOR = 0.55


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def n_features(d: int, a: int) -> int:
    return 4 * d + 2 * a + 1


def features(k_new, pe_new, k_old, pe_old) -> np.ndarray:
    """``[n, 4d + 2A + 1]`` rows for n pairs. ``k_new`` and ``pe_new`` may be one vector
    (broadcast over the candidates) or ``[n, .]``; ``k_old`` and ``pe_old`` are ``[n, .]``."""
    k_old = _unit(np.atleast_2d(k_old))
    n = k_old.shape[0]
    k_new = np.broadcast_to(_unit(np.atleast_2d(k_new)), k_old.shape)
    pe_old = np.atleast_2d(np.asarray(pe_old, np.float32))
    pe_new = np.broadcast_to(np.atleast_2d(np.asarray(pe_new, np.float32)), pe_old.shape)
    cos = np.sum(k_new * k_old, axis=1, keepdims=True)
    return np.concatenate([k_new, k_old, k_new * k_old, np.abs(k_new - k_old), pe_new, pe_old, cos],
                          axis=1).astype(np.float32).reshape(n, -1)


def probe_fingerprint(probe) -> str:
    """The attribute probe's entry head, hashed: the scorer's ``pe`` features mean something only
    under the probe it was fitted with."""
    h = hashlib.sha256()
    for arr in (probe.we, probe.be, probe.mu, probe.sd):
        h.update(np.ascontiguousarray(arr, np.float32).tobytes())
    return h.hexdigest()[:16]


class CorrectionScorer:
    """Standardisation, weights and metadata. ``w1 is None`` is logistic regression (``w2`` then
    reads the standardised features directly)."""

    def __init__(self, mu, sd, w1, b1, w2, b2, meta: dict | None = None) -> None:
        self.mu, self.sd = np.asarray(mu, np.float32), np.asarray(sd, np.float32)
        self.w1 = None if w1 is None else np.asarray(w1, np.float32)
        self.b1 = None if b1 is None else np.asarray(b1, np.float32)
        self.w2, self.b2 = np.asarray(w2, np.float32), float(b2)
        self.meta = dict(meta or {})
        want = self.mu.shape[0] if self.w1 is None else self.w1.shape[1]
        if self.w2.shape != (want,):
            raise ValueError(f"w2 has shape {self.w2.shape}, expected ({want},)")

    @property
    def hidden(self) -> int:
        return 0 if self.w1 is None else int(self.w1.shape[1])

    @property
    def floor(self) -> float:
        return float(self.meta.get("floor", DEFAULT_FLOOR))

    @property
    def threshold(self) -> float:
        t = self.meta.get("threshold")
        return float("inf") if t is None else float(t)

    def with_threshold(self, threshold: float) -> "CorrectionScorer":
        """The same weights at another cut (a threshold sweep), sharing the arrays."""
        return CorrectionScorer(self.mu, self.sd, self.w1, self.b1, self.w2, self.b2,
                                {**self.meta, "threshold": float(threshold)})

    def logits_x(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, np.float32) - self.mu) / self.sd
        if self.w1 is not None:
            z = np.maximum(z @ self.w1 + self.b1, 0.0)
        return z @ self.w2 + self.b2

    def prob_x(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(self.logits_x(x))

    def score(self, k_new, pe_new, k_old, pe_old) -> np.ndarray:
        """``[n]`` probabilities, one per candidate: what `Mind._retire_scored` reads."""
        return self.prob_x(features(k_new, pe_new, k_old, pe_old))

    # ----- persistence -------------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"mu": self.mu, "sd": self.sd, "w2": self.w2, "b2": np.float32(self.b2)}
        if self.w1 is not None:
            arrays.update(w1=self.w1, b1=self.b1)
        with path.open("wb") as fh:  # a handle, so numpy does not append a second .npz
            np.savez_compressed(fh, format=np.array(FORMAT), meta=np.array(json.dumps(self.meta, sort_keys=True)),
                                **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CorrectionScorer":
        with np.load(str(path), allow_pickle=False) as z:
            if str(z["format"]) != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file")
            has_hidden = "w1" in z.files
            return cls(z["mu"], z["sd"], z["w1"] if has_hidden else None, z["b1"] if has_hidden else None,
                       z["w2"], float(z["b2"]), json.loads(str(z["meta"])))


class CandidateBlind:
    """Row A14 T5's control, at inference: the same kind of model, shown a *random* candidate key
    (drawn from ``pool_keys`` with its ``pool_pe``) instead of the real one, so its score reads the
    new sentence alone -- a learned cue detector. It then retires the **nearest** same-subject
    candidate, which is what T2-T4's rules did and the strongest cheap choice for a detector that
    cannot tell the candidates apart: the first entry gets the score and the others ``-inf``."""

    def __init__(self, scorer: CorrectionScorer, pool_keys: np.ndarray, pool_pe: np.ndarray, seed: int = 0):
        self.scorer, self.meta = scorer, scorer.meta
        self.pool_keys, self.pool_pe = np.asarray(pool_keys, np.float32), np.asarray(pool_pe, np.float32)
        self.rng = np.random.default_rng(seed)

    floor = property(lambda self: self.scorer.floor)
    threshold = property(lambda self: self.scorer.threshold)

    def with_threshold(self, threshold: float) -> "CandidateBlind":
        out = CandidateBlind(self.scorer.with_threshold(threshold), self.pool_keys, self.pool_pe)
        out.rng = self.rng
        return out

    def score(self, k_new, pe_new, k_old, pe_old) -> np.ndarray:
        j = int(self.rng.integers(len(self.pool_keys)))
        s = float(self.scorer.score(k_new, pe_new, self.pool_keys[j][None], self.pool_pe[j][None])[0])
        out = np.full(np.atleast_2d(k_old).shape[0], -np.inf)
        out[0] = s
        return out


# ----- fitting ---------------------------------------------------------------------------------


def fit(rows: Callable[[np.ndarray], np.ndarray], y: np.ndarray, *, hidden: int = 0, l2: float = 1e-4,
        epochs: int = 8, batch: int = 512, lr: float = 1e-3, seed: int = 0, meta: dict | None = None,
        progress: Callable[[str], None] | None = None) -> tuple[CorrectionScorer, dict]:
    """Minibatch Adam on the logistic loss. ``rows(idx)`` builds the feature rows of the pairs
    ``idx`` (the pairs are indices into key tables, so the ~1,600-wide matrix is never held
    whole); ``y`` is 0/1 per pair. The standardisation is computed first, in one streaming pass.
    Unweighted: the threshold is chosen afterwards on held-out episodes, so calibration to the
    real base rate is what is wanted."""
    y = np.asarray(y, np.float32)
    n = len(y)
    rng = np.random.default_rng(seed)
    s1 = s2 = None
    for start in range(0, n, 4096):
        x = rows(np.arange(start, min(n, start + 4096))).astype(np.float64)
        s1 = x.sum(0) if s1 is None else s1 + x.sum(0)
        s2 = (x * x).sum(0) if s2 is None else s2 + (x * x).sum(0)
    mu = (s1 / n).astype(np.float32)
    sd = (np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0)) + 1e-4).astype(np.float32)
    f = mu.shape[0]
    if hidden:
        params = [(rng.standard_normal((f, hidden)) * np.sqrt(2.0 / f)).astype(np.float32),
                  np.zeros(hidden, np.float32),
                  (rng.standard_normal(hidden) * np.sqrt(1.0 / hidden)).astype(np.float32),
                  np.zeros(1, np.float32)]
    else:
        params = [np.zeros(f, np.float32), np.zeros(1, np.float32)]
    prior = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    params[-1][0] = np.log(prior / (1 - prior))  # start at the base rate
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t, losses = 0, []
    for epoch in range(epochs):
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            z = (rows(idx) - mu) / sd
            yb = y[idx]
            if hidden:
                w1, b1, w2, b2 = params
                h_pre = z @ w1 + b1
                h = np.maximum(h_pre, 0.0)
                p = _sigmoid(h @ w2 + b2[0])
                g = (p - yb) / len(idx)
                gh = np.outer(g, w2) * (h_pre > 0)
                grads = [z.T @ gh + l2 * w1, gh.sum(0), h.T @ g + l2 * w2, np.array([g.sum()], np.float32)]
            else:
                w, b = params
                p = _sigmoid(z @ w + b[0])
                g = (p - yb) / len(idx)
                grads = [z.T @ g + l2 * w, np.array([g.sum()], np.float32)]
            total += float(-np.sum(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12)))
            t += 1
            for p_, g_, m_, v_ in zip(params, grads, m, v):
                m_ *= 0.9
                m_ += 0.1 * g_
                v_ *= 0.999
                v_ += 0.001 * g_ * g_
                p_ -= (lr * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)).astype(np.float32)
        losses.append(round(total / n, 5))
        if progress:
            progress(f"  fit hidden={hidden} epoch {epoch + 1}/{epochs}: loss {losses[-1]}")
    info = {"hidden": hidden, "l2": l2, "epochs": epochs, "batch": batch, "lr": lr, "seed": seed,
            "n_pairs": n, "n_pos": int(y.sum()), "loss_by_epoch": losses}
    meta = {**(meta or {}), **info, "feature_spec": FEATURE_SPEC, "format": FORMAT}
    if hidden:
        w1, b1, w2, b2 = params
        return CorrectionScorer(mu, sd, w1, b1, w2, float(b2[0]), meta), info
    w, b = params
    return CorrectionScorer(mu, sd, None, None, w, float(b[0]), meta), info


def auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    """Rank AUC (ties averaged); None when a class is missing."""
    scores, y = np.asarray(scores, np.float64), np.asarray(y) > 0
    if y.all() or not y.any():
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    npos = int(y.sum())
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))


__all__ = ["CandidateBlind", "CorrectionScorer", "DEFAULT_FLOOR", "FEATURE_SPEC", "FORMAT", "auc", "features",
           "fit", "n_features", "probe_fingerprint"]
