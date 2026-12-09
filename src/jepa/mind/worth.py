"""``WorthScorer``: the trained half of the write gate, a logistic head over the key.

The user's decision of 2026-09-14 is that "worth learning" is trained and not hand-written, and
`docs/log/gate-ceiling-result.md` is why: every hand-written signal was measured and the one the
plan had chosen, learning progress at write time, sat at chance. What is left that a gate can
read at first sight is the input itself, so this is the smallest model of it: L2-regularised
logistic regression on the frozen encoder's pooled key. It answers "does this look like something
people tell a memory, or like the lines around it", and nothing finer. Whether a well-formed
falsehood is true is not visible in the key (`docs/plan/failure-points.md` **C6**) and is left to
what happens after the write: recurrence, retrieval use, and sleep.

Pure numpy. The fit is Newton's method (IRLS) with a backtracking line search: the problem is
strictly convex once ``l2 > 0``, the Hessian is only (d+1) x (d+1), and on 20k x 384 it converges
in about ten iterations of one matrix product each, where full-batch gradient descent on the same
data needs hundreds of passes to get the last digits of a threshold right.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

FORMAT = "jepa.mind.worth/1"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class WorthScorer:
    """``fit`` on keys and 0/1 labels (1 = worth learning), ``predict`` a score in [0, 1].

    The input standardisation is part of the model and is stored with the weights: a unit-norm
    384-dimensional key has per-coordinate spread near 0.05, so without it the L2 penalty would
    mean something different for every encoder. ``meta`` is free-form and travels with the file;
    a trainer should put ``encoder_id`` there, because ``LatentMemory`` refuses a scorer fitted on
    another encoder's keys when both sides name one.
    """

    def __init__(self) -> None:
        self.w: np.ndarray | None = None
        self.b = 0.0
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.meta: dict = {}

    @property
    def d(self) -> int | None:
        return None if self.w is None else int(self.w.shape[0])

    def fit(self, X, y, *, l2: float = 1e-2, seed: int = 0, max_iter: int = 50, tol: float = 1e-8) -> "WorthScorer":
        """Minimise  mean log-loss + (l2 / 2) * |w|^2  over standardised inputs; the bias is free.

        ``seed`` is in the signature because every fit in this repository takes one, and it is
        recorded in the file. **Nothing here draws a random number**: the start is the base-rate
        bias and zero weights, and a strictly convex problem has one optimum. Five seeds of this
        fit are one run repeated five times, not five runs; the seeds that matter for a claim
        about the gate are the ones that change the *data* it is fitted and scored on.

        With ``l2 = 0`` and separable data there is no finite optimum and the iteration cap is
        what stops it; ``meta["converged"]`` says which way a fit ended.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(np.float64).ravel()
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError(f"X must be [n, d] with one label per row, got {X.shape} and {y.shape}")
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("labels must be 0 or 1")
        if y.min() == y.max():
            raise ValueError("both classes are needed to fit a gate: every label is the same")
        if l2 < 0:
            raise ValueError(f"l2 must be non-negative, got {l2}")
        n, d = X.shape
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale < 1e-8] = 1.0  # a constant coordinate carries nothing; leave it finite
        Z = (X - mean) / scale

        def loss(theta: np.ndarray) -> float:
            margin = (2.0 * y - 1.0) * (Z @ theta[:d] + theta[d])
            return float(np.logaddexp(0.0, -margin).mean() + 0.5 * l2 * theta[:d] @ theta[:d])

        rate = float(y.mean())
        theta = np.zeros(d + 1)
        theta[d] = np.log(rate / (1.0 - rate))
        value, converged, iterations = loss(theta), False, 0
        for iterations in range(1, max_iter + 1):
            p = _sigmoid(Z @ theta[:d] + theta[d])
            grad = np.empty(d + 1)
            grad[:d] = Z.T @ (p - y) / n + l2 * theta[:d]
            grad[d] = (p - y).mean()
            s = p * (1.0 - p)
            hess = np.empty((d + 1, d + 1))
            hess[:d, :d] = (Z * s[:, None]).T @ Z / n + l2 * np.eye(d)
            hess[:d, d] = hess[d, :d] = Z.T @ s / n
            hess[d, d] = s.mean()
            hess[np.diag_indices(d + 1)] += 1e-10  # saturated predictions leave the bias row near zero
            step = np.linalg.solve(hess, grad)
            decrement = float(grad @ step)  # twice the drop a quadratic model predicts
            if decrement < 2.0 * tol:
                converged = True
                break
            t = 1.0
            while t > 1e-10:
                trial = loss(theta - t * step)
                if trial <= value - 1e-4 * t * decrement:
                    break
                t *= 0.5
            else:
                converged = True  # no step improves the loss to within rounding: this is the optimum
                break
            theta, value = theta - t * step, trial
        self.w, self.b, self.mean, self.scale = theta[:d].copy(), float(theta[d]), mean, scale
        self.meta = {
            **self.meta,
            "l2": float(l2),
            "seed": int(seed),
            "n": int(n),
            "d": int(d),
            "base_rate": rate,
            "iterations": int(iterations),
            "converged": bool(converged),
            "loss": float(value),
        }
        return self

    def predict(self, X) -> np.ndarray:
        """Scores in [0, 1], one per row; a single key may be passed as a vector."""
        if self.w is None:
            raise RuntimeError("this scorer has not been fitted or loaded")
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.shape[1] != self.w.shape[0]:
            raise ValueError(f"this scorer reads {self.w.shape[0]}-dimensional keys, got {X.shape[1]}")
        return _sigmoid(((X - self.mean) / self.scale) @ self.w + self.b)

    def save(self, path) -> None:
        """One ``.npz``: weights, bias, standardisation, and ``meta`` as embedded JSON."""
        if self.w is None:
            raise RuntimeError("nothing to save: this scorer has not been fitted")
        path = Path(path)
        header = json.dumps({"format": FORMAT, "meta": self.meta}).encode("utf-8")
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:  # a handle, because ``np.savez`` renames a bare path to ``*.npz``
            np.savez(
                fh, w=self.w, b=np.float64(self.b), mean=self.mean, scale=self.scale,
                header=np.frombuffer(header, dtype=np.uint8),
            )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path) -> "WorthScorer":
        with np.load(Path(path), allow_pickle=False) as z:
            header = json.loads(z["header"].tobytes().decode("utf-8"))
            if header.get("format") != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file (format {header.get('format')!r})")
            scorer = cls()
            scorer.w, scorer.b = z["w"].astype(np.float64), float(z["b"])
            scorer.mean, scorer.scale = z["mean"].astype(np.float64), z["scale"].astype(np.float64)
            scorer.meta = header["meta"]
        return scorer


def auroc(scores, labels) -> float:
    """Area under the ROC curve from average ranks (Mann-Whitney), so ties count half and a
    constant score is exactly 0.5. NaN when a class is missing: with nothing to separate there is
    no answer, and 0.5 would be a claim. Same definition as `jepa.gate.auroc`, vectorised because
    this one is run on tens of thousands of validation keys."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if scores.shape != labels.shape:
        raise ValueError(f"scores and labels must have the same shape, got {scores.shape} and {labels.shape}")
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)                      # 1-based rank of the last member of each tie group
    ranks = (last - (counts - 1) / 2.0)[inverse]  # average rank within the group
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def choose_thresholds(scores, labels, *, exchange_rate: float = 3.0) -> dict:
    """The ``worth_reject`` cut that minimises  lost_facts + exchange_rate * admitted_noise.

    ``labels`` are 1 for a fact worth keeping and 0 for noise; an input is rejected when its
    score is *below* the cut, which is ``LatentMemory``'s rule. ``exchange_rate`` is decision 9
    of `docs/plan/endgame.md`: one admitted falsehood costs three lost facts. It is arbitrary and
    written down; pass another to see what the choice rests on, and note that the same function
    prices any cut on this score -- ``worth_consolidate`` is the same trade at the stage where
    the decision lasts, so it can be chosen here with its own rate.

    Choose on validation data. A cut chosen on the keys the scorer was fitted on is chosen on
    scores that are too good, and lands too high.

    Every distinct way of splitting the scores is tried: admit everything (cut 0.0), a cut midway
    between each pair of neighbouring distinct scores, and reject everything (just above the top
    score). On equal cost the most permissive cut wins, because a fact turned away at the write
    is gone, while admitted noise still has to get past sleep.

    The result carries its own references, since a cost with no floor beside it cannot be read:
    ``cost_admit_all`` (no gate), ``cost_reject_all`` (a memory that learns nothing),
    ``cost_floor_trivial`` (the better of the two, which a useful scorer must beat) and the
    oracle's cost, which is zero. ``curve`` is every cut tried, for the report.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if scores.shape != labels.shape or scores.size == 0:
        raise ValueError(f"scores and labels must be non-empty and the same shape, got {scores.shape} and {labels.shape}")
    if scores.min() < 0.0 or scores.max() > 1.0 or not np.isfinite(scores).all():
        raise ValueError("scores must be worth scores in [0, 1]")
    if exchange_rate < 0:
        raise ValueError(f"exchange_rate must be non-negative, got {exchange_rate}")
    order = np.argsort(scores, kind="mergesort")
    s, y = scores[order], labels[order]
    n, n_facts = s.size, int(y.sum())
    n_noise = n - n_facts
    # Position i rejects the i lowest scores. Only positions between two *distinct* scores are
    # cuts a threshold can make; ties cannot be split.
    positions = np.concatenate([[0], np.flatnonzero(s[1:] != s[:-1]) + 1, [n]])
    facts_below = np.concatenate([[0], np.cumsum(y)])[positions]
    noise_below = np.concatenate([[0], np.cumsum(~y)])[positions]
    lost = facts_below
    admitted = n_noise - noise_below
    cost = lost + exchange_rate * admitted
    cuts = np.empty(positions.size)
    cuts[0] = 0.0
    inner = positions[1:-1]
    cuts[1:-1] = 0.5 * (s[inner - 1] + s[inner])
    cuts[-1] = np.nextafter(s[-1], np.inf)
    best = int(np.argmin(cost))  # argmin takes the first minimum, which is the lowest cut
    return {
        "worth_reject": float(cuts[best]),
        "exchange_rate": float(exchange_rate),
        "cost": float(cost[best]),
        "lost_facts": int(lost[best]),
        "admitted_noise": int(admitted[best]),
        "n_facts": n_facts,
        "n_noise": n_noise,
        "fact_recall": None if n_facts == 0 else float(1.0 - lost[best] / n_facts),
        "noise_admit_rate": None if n_noise == 0 else float(admitted[best] / n_noise),
        "cost_admit_all": float(exchange_rate * n_noise),
        "cost_reject_all": float(n_facts),
        "cost_floor_trivial": float(min(exchange_rate * n_noise, n_facts)),
        "cost_ceiling_oracle": 0.0,
        "admits_everything": best == 0,
        "rejects_everything": best == positions.size - 1,
        "curve": {
            "threshold": cuts.tolist(),
            "lost_facts": lost.tolist(),
            "admitted_noise": admitted.tolist(),
            "cost": cost.tolist(),
        },
    }


__all__ = ["WorthScorer", "auroc", "choose_thresholds"]
