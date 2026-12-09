"""Row A14, M4: the attribute check (``Mind(attr_check=True)`` once gate 0 passes; off by default).

After the binding check (`bind.py`) the assistant no longer answers with another person's value,
but it still answers with the **right person's other attribute**: asked for Hiroshi's entry code,
it reads Hiroshi's parking space off the same recall (`docs/plan/endgame.md` row A14, "M4, the
right person's other attribute, pre-registered"). A word list does not see it (held-out templates
use synonyms) and the recall similarity does not either (the recall key encodes *who*, not
*what*). This module is the pre-registered fix: a small probe that reads **which attribute** a
text is about off the frozen encoder's recall key, and a keep rule that refuses an answer only
when every entry carrying it is about something the question did not ask.

Two linear heads on the same key space (the frozen backbone's pooled, unit-norm vector: the
``key`` of `types.Encoded`, which is identical for both encoder forms and never trains):

* the **question head** reads the key of the question (``encode(..., as_query=True)``) and gives a
  **softmax** over attributes, because a question asks for exactly one thing;
* the **entry head** reads the key of a told line and gives an independent **sigmoid** per
  attribute, because a conversational line can state two ("My dog is a whippet named Quillon").

``agreement = pe . pq``, the probability that the entry states what the question asks if the two
heads were independent, in [0, 1]. **Keep rule** (as pre-registered): the answer is kept if some
entry carrying the span (`bind.carries`, the suite's own containment) has agreement >= ``tau``;
it is also kept when **no entry carries the span** (unplaced: invention is another failure,
counted apart, exactly as in `bind.check`) and when the question head is **unsure** (its top
probability < ``MIN_TOP`` = 0.5: a question the probe cannot read is not evidence against the
answer). Otherwise the answer becomes a refusal.

Numpy only at import. Reading keys off texts (`key_fn`) needs the backbone and imports torch
inside the function, so the rule, the probe and its tests run on the system interpreter.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

FORMAT = "jepa-mind-attr/1"
# The question head must be at least this sure before its reading can refuse anything.
MIN_TOP = 0.5

# Reasons, in the order the rule tests them. The first three keep the answer.
KEPT_NO_CARRIER = "no_carrier"
KEPT_UNSURE = "unsure"
KEPT_AGREES = "agrees"
REJECTED = "rejected"
REASONS = (KEPT_NO_CARRIER, KEPT_UNSURE, KEPT_AGREES, REJECTED)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class AttrProbe:
    """The two heads, the standardisation they were fitted under, and where the keys came from.

    ``info`` records the backbone (name, pooling, max length, query prefix) the keys were read
    with: a probe read through a different key space is noise, so the loader of a ``Mind`` must
    compare it with its own encoder's, and `check_backbone` does."""

    def __init__(self, attributes: Sequence[str], wq: np.ndarray, bq: np.ndarray, we: np.ndarray,
                 be: np.ndarray, mu: np.ndarray, sd: np.ndarray, info: dict | None = None) -> None:
        self.attributes = [str(a) for a in attributes]
        A = len(self.attributes)
        self.wq, self.bq = np.asarray(wq, np.float32), np.asarray(bq, np.float32)
        self.we, self.be = np.asarray(we, np.float32), np.asarray(be, np.float32)
        self.mu, self.sd = np.asarray(mu, np.float32), np.asarray(sd, np.float32)
        d = self.mu.shape[0]
        for name, arr, shape in (("wq", self.wq, (d, A)), ("we", self.we, (d, A)), ("bq", self.bq, (A,)),
                                 ("be", self.be, (A,)), ("sd", self.sd, (d,))):
            if arr.shape != shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
        self.info = dict(info or {})
        self.index = {a: i for i, a in enumerate(self.attributes)}

    @property
    def d(self) -> int:
        return int(self.mu.shape[0])

    def _z(self, keys) -> np.ndarray:
        x = np.asarray(keys, np.float32)
        if x.ndim == 1:
            x = x[None]
        if x.shape[-1] != self.d:
            raise ValueError(f"keys are {x.shape[-1]}-d, the probe reads {self.d}-d")
        return (x - self.mu) / self.sd

    def question_probs(self, keys) -> np.ndarray:
        """``[n, A]`` softmax: which one attribute each question asks for."""
        return _softmax(self._z(keys) @ self.wq + self.bq)

    def entry_probs(self, keys) -> np.ndarray:
        """``[n, A]`` independent sigmoids: which attributes each told line states."""
        return _sigmoid(self._z(keys) @ self.we + self.be)

    def agreement(self, question_key, entry_keys) -> np.ndarray:
        """``[m]``: ``pe . pq`` for each entry against the one question."""
        entry_keys = np.asarray(entry_keys, np.float32)
        if entry_keys.size == 0:
            return np.zeros(0, np.float32)
        pq = self.question_probs(question_key)[0]
        return self.entry_probs(entry_keys) @ pq

    def check_backbone(self, name: str, pooling: str | None = None, query_prefix: str = "") -> None:
        """Refuse to read keys from a backbone other than the one the probe was fitted on."""
        want = self.info.get("backbone") or {}
        got = {"name": name, "pooling": pooling, "query_prefix": query_prefix}
        for k, v in got.items():
            if k in want and v is not None and want[k] != v:
                raise ValueError(f"attribute probe was fitted on backbone {want}, asked to read {got}")

    # ----- persistence -------------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:  # a file handle, so numpy does not append a second .npz
            np.savez_compressed(fh, format=np.array(FORMAT), attributes=np.array(self.attributes),
                                wq=self.wq, bq=self.bq, we=self.we, be=self.be, mu=self.mu, sd=self.sd,
                                info=np.array(json.dumps(self.info, sort_keys=True)))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "AttrProbe":
        with np.load(str(path), allow_pickle=False) as z:
            if str(z["format"]) != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file")
            return cls([str(a) for a in z["attributes"]], z["wq"], z["bq"], z["we"], z["be"], z["mu"], z["sd"],
                       json.loads(str(z["info"])))


# ----- fitting ---------------------------------------------------------------------------------


def _adam(params: list[np.ndarray], grad_fn: Callable, steps: int, lr: float) -> list[float]:
    """Full-batch Adam; the problems are small and convex, so no schedule and no early stop."""
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    losses = []
    for t in range(1, steps + 1):
        loss, grads = grad_fn(params)
        losses.append(float(loss))
        for p, g, mi, vi in zip(params, grads, m, v):
            mi *= 0.9
            mi += 0.1 * g
            vi *= 0.999
            vi += 0.001 * g * g
            p -= lr * (mi / (1 - 0.9 ** t)) / (np.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
    return losses


def fit(xq: np.ndarray, yq: np.ndarray, xe: np.ndarray, ye: np.ndarray, attributes: Sequence[str], *,
        l2: float = 1e-3, steps: int = 400, lr: float = 0.05, info: dict | None = None) -> tuple[AttrProbe, dict]:
    """Fit both heads. ``yq`` is ``[n]`` attribute indices (one per question); ``ye`` is ``[m, A]``
    0/1 (a line may state two). The standardisation is computed over both heads' keys together,
    because at ask time both read the same space. Deterministic: no sampling anywhere."""
    xq, xe = np.asarray(xq, np.float32), np.asarray(xe, np.float32)
    yq, ye = np.asarray(yq, np.int64), np.asarray(ye, np.float32)
    A = len(attributes)
    if ye.shape != (len(xe), A):
        raise ValueError(f"ye must be [{len(xe)}, {A}], got {ye.shape}")
    allx = np.concatenate([xq, xe])
    mu = allx.mean(0)
    sd = allx.std(0) + 1e-6
    zq, ze = (xq - mu) / sd, (xe - mu) / sd
    d = xq.shape[1]
    onehot = np.zeros((len(yq), A), np.float32)
    onehot[np.arange(len(yq)), yq] = 1.0

    def q_grad(params):
        w, b = params
        p = _softmax(zq @ w + b)
        loss = -np.mean(np.log(p[np.arange(len(yq)), yq] + 1e-12)) + 0.5 * l2 * float((w * w).sum())
        g = (p - onehot) / len(yq)
        return loss, [zq.T @ g + l2 * w, g.sum(0)]

    def e_grad(params):
        w, b = params
        p = _sigmoid(ze @ w + b)
        loss = -np.mean(ye * np.log(p + 1e-12) + (1 - ye) * np.log(1 - p + 1e-12)) * A \
            + 0.5 * l2 * float((w * w).sum())
        g = (p - ye) / len(ye)
        return loss, [ze.T @ g + l2 * w, g.sum(0)]

    wq, bq = np.zeros((d, A), np.float32), np.zeros(A, np.float32)
    we, be = np.zeros((d, A), np.float32), np.zeros(A, np.float32)
    lq = _adam([wq, bq], q_grad, steps, lr)
    le = _adam([we, be], e_grad, steps, lr)
    probe = AttrProbe(attributes, wq, bq, we, be, mu, sd, {**(info or {}), "l2": l2, "steps": steps, "lr": lr})
    return probe, {"loss_question": [lq[0], lq[-1]], "loss_entry": [le[0], le[-1]]}


def accuracy(probe: AttrProbe, xq, yq, xe, ye) -> dict:
    """Question top-1 accuracy, and for entries: top-1 in the true set, and exact-set match at 0.5."""
    out = {}
    if len(xq):
        out["question_top1"] = float(np.mean(probe.question_probs(xq).argmax(1) == np.asarray(yq)))
        out["n_questions"] = int(len(xq))
    if len(xe):
        pe = probe.entry_probs(xe)
        ye = np.asarray(ye) > 0.5
        out["entry_top1_in_set"] = float(np.mean(ye[np.arange(len(ye)), pe.argmax(1)]))
        out["entry_exact_set"] = float(np.mean(((pe >= 0.5) == ye).all(1)))
        out["n_entries"] = int(len(xe))
    return out


# ----- the rule --------------------------------------------------------------------------------


def decide(pq: np.ndarray, carrier_pe: np.ndarray, tau: float, *, min_top: float = MIN_TOP) -> dict:
    """The keep rule on probabilities: ``pq`` ``[A]`` for the question, ``carrier_pe`` ``[c, A]``
    for the entries carrying the span. Separate from the probe so the oracle (true labels as
    one-hot probabilities) goes through the very same rule."""
    pq = np.asarray(pq, np.float64)
    carrier_pe = np.asarray(carrier_pe, np.float64).reshape(-1, pq.shape[0])
    top = float(pq.max())
    best = float((carrier_pe @ pq).max()) if len(carrier_pe) else None
    if not len(carrier_pe):
        reason = KEPT_NO_CARRIER
    elif top < min_top:
        reason = KEPT_UNSURE
    elif best >= tau:
        reason = KEPT_AGREES
    else:
        reason = REJECTED
    return {"kept": reason != REJECTED, "reason": reason, "top": top, "best": best}


def carriers(answer: str, entries: Sequence[str]) -> list[int]:
    """Indices of the entries holding the span: `bind.carries`, the same containment."""
    from .bind import carries

    return [i for i, e in enumerate(entries) if carries(str(e), str(answer))]


def check(probe: AttrProbe, question_key, answer: str, entries: Sequence[str], entry_keys, tau: float, *,
          min_top: float = MIN_TOP) -> dict:
    """The rule on one answer: ``entries`` are the texts the carriers are found in (at ask time,
    the reconstructions the binding check already holds), ``entry_keys`` their keys (the stored
    entries' keys). Returns `decide`'s audit plus ``carriers``."""
    idx = carriers(answer, entries)
    pq = probe.question_probs(question_key)[0]
    keys = np.asarray(entry_keys, np.float32)
    pe = probe.entry_probs(keys[idx]) if idx else np.zeros((0, len(pq)))
    return {**decide(pq, pe, tau, min_top=min_top), "carriers": idx}


def resolve_tau(value) -> tuple[float | None, dict | None]:
    """A command line's ``--attr-tau``: a number, or ``@path`` to `scripts/attr_tau.py`'s JSON
    (its ``tau.value``), with provenance (path, value, sha256). None stays None. A missing file or
    a ``tau.value`` of None -- "no such tau, no test run", as pre-registered -- is a ValueError,
    never a default."""
    if value is None:
        return None, None
    if not str(value).startswith("@"):
        return float(value), None
    import hashlib

    path = Path(str(value)[1:])
    if not path.is_file():
        raise ValueError(f"--attr-tau {value!r}: {path} does not exist (the tau step has not written it)")
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    tau = (doc.get("tau") or {}).get("value")
    if doc.get("go_to_test") is False:
        raise ValueError(f"--attr-tau {value!r}: {path} says go_to_test false (gate 1's work clause failed) -- "
                         "no test run, as pre-registered")
    if tau is None:
        raise ValueError(f"--attr-tau {value!r}: {path} has no tau.value -- no tau, no test run, as pre-registered")
    return float(tau), {"spec": str(value), "path": str(path), "field": "tau.value", "value": float(tau),
                        "sha256": hashlib.sha256(raw).hexdigest()}


# ----- keys off text (torch, lazily) -----------------------------------------------------------


def backbone_config(reader_checkpoint: str | Path) -> dict:
    """The backbone a reader checkpoint's ``Mind`` reads keys with: name, pooling, max length and
    query prefix, from the checkpoint's own config (the key does not depend on anything trained)."""
    from .encoder import read_checkpoint

    cfg = read_checkpoint(reader_checkpoint)["config"]
    return {"name": cfg["backbone"], "pooling": cfg.get("pooling", "auto"),
            "max_len": int(cfg.get("enc_max_len", 128)), "query_prefix": str(cfg.get("query_prefix") or "")}


def key_fn(backbone: dict, *, batch_size: int = 64) -> Callable[[list[str], bool], np.ndarray]:
    """``f(texts, as_query) -> [n, d]`` float32: the frozen backbone's pooled key, as
    `encoder.BatchedEncoder.encode` computes it (the prefix, if any, on queries only)."""
    import torch

    from .encoder import Backbone

    bb = Backbone.from_pretrained(backbone["name"], device="cpu", pooling=backbone.get("pooling", "auto"),
                                  max_len=int(backbone.get("max_len", 128)))
    prefix = str(backbone.get("query_prefix") or "")

    def encode(texts: list[str], as_query: bool = False) -> np.ndarray:
        texts = [(prefix + t if as_query and prefix else t) for t in map(str, texts)]
        out = np.zeros((len(texts), bb.dim), np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        with torch.inference_mode():
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                out[idx] = bb([texts[i] for i in idx])[2].float().cpu().numpy()
        return out

    return encode


__all__ = ["FORMAT", "KEPT_AGREES", "KEPT_NO_CARRIER", "KEPT_UNSURE", "MIN_TOP", "REASONS", "REJECTED", "AttrProbe",
           "accuracy", "backbone_config", "carriers", "check", "decide", "fit", "key_fn",
           "resolve_tau"]
