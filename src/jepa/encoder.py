"""Text encoder trained as a paraphrase JEPA with SIGReg (milestone M1).

Two renderings of the same fact (or of the same key) are the two views. The encoder
maps each to a latent; a predictor maps one latent to the other; the loss is the
prediction error plus SIGReg, the LeJEPA regularizer that pushes the latent
distribution toward an isotropic Gaussian and therefore prevents collapse without a
teacher, a stop-gradient or an EMA. No token loss anywhere.

torch is imported here only, so the rest of the package works without it.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import PAD, TextWorld


def sigreg(z: torch.Tensor, n_dirs: int = 64, t_max: float = 5.0, n_t: int = 17, scale_by_batch: bool = True) -> torch.Tensor:
    """Sketched isotropic Gaussian regularizer (the "strong" SIGReg of LeJEPA).

    Project the batch onto random unit directions and compare the empirical
    characteristic function along each direction with that of a standard normal
    (an Epps-Pulley statistic), Gaussian-weighted and integrated over t in
    [-t_max, t_max]. Following the reference implementation the statistic is scaled
    by the batch size, which is what gives it a usable gradient; without that scaling
    it plateaus near collapse because the characteristic function is flat at small
    scale (measured 2026-09-03: a Gaussian shrunk 10x reads the same 0.145 as a
    collapsed encoder).
    """
    n, d = z.shape
    a = torch.randn(d, n_dirs, device=z.device, dtype=z.dtype)
    a = a / (a.norm(dim=0, keepdim=True) + 1e-6)
    p = z @ a  # (B, K)
    t = torch.linspace(-t_max, t_max, n_t, device=z.device, dtype=z.dtype)
    tp = p.unsqueeze(-1) * t  # (B, K, T)
    re = torch.cos(tp).mean(0)
    im = torch.sin(tp).mean(0)
    target = torch.exp(-0.5 * t * t)
    err = ((re - target) ** 2 + im ** 2) * target  # Gaussian-weighted squared ECF distance, (K, T)
    stat = torch.trapezoid(err, t, dim=-1).mean()
    return stat * n if scale_by_batch else stat


def sigreg_weak(z: torch.Tensor) -> torch.Tensor:
    """The "weak" SIGReg: push the batch covariance toward the identity.

    Squared Frobenius distance between the centred covariance and I, divided by the
    width so a fully collapsed batch scores about 1. Has a clean gradient at any
    scale, which the characteristic-function version lacks near collapse.
    """
    n, d = z.shape
    zc = z - z.mean(0, keepdim=True)
    cov = zc.T @ zc / max(n - 1, 1)
    eye = torch.eye(d, device=z.device, dtype=z.dtype)
    return ((cov - eye) ** 2).sum() / d


def regularizer(z: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "sigreg":
        return sigreg(z)
    if kind == "weak":
        return sigreg_weak(z)
    if kind == "both":
        return sigreg(z) + sigreg_weak(z)
    raise ValueError(f"unknown regularizer {kind!r}")


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128, layers: int = 3, heads: int = 4, ff: int = 256, max_len: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.dim = dim
        self.tok = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.tok(ids) + self.pos(pos)[None]
        h = self.enc(x, src_key_padding_mask=~mask)
        return self.out(self.norm(h[:, 0]))


class Predictor(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ParaphraseJEPA(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128, layers: int = 3, heads: int = 4, ff: int = 256, max_len: int = 32) -> None:
        super().__init__()
        self.encoder = TextEncoder(vocab_size, dim, layers, heads, ff, max_len)
        self.predictor = Predictor(dim)

    def loss(self, ids_a, mask_a, ids_b, mask_b, lam: float = 1.0, pred_loss: str = "mse", reg: str = "weak") -> tuple[torch.Tensor, dict[str, float]]:
        za = self.encoder(ids_a, mask_a)
        zb = self.encoder(ids_b, mask_b)
        pa, pb = self.predictor(za), self.predictor(zb)
        if pred_loss == "cosine":
            # scale-free: shrinking every latent toward zero does not reduce it
            l_pred = 0.5 * ((1.0 - F.cosine_similarity(pa, zb, dim=-1)).mean() + (1.0 - F.cosine_similarity(pb, za, dim=-1)).mean())
        elif pred_loss == "mse":
            l_pred = 0.5 * (F.mse_loss(pa, zb) + F.mse_loss(pb, za))
        else:
            raise ValueError(f"unknown pred_loss {pred_loss!r}")
        l_sig = 0.5 * (regularizer(za, reg) + regularizer(zb, reg))
        total = l_pred + lam * l_sig
        return total, {"loss": float(total.detach()), "pred": float(l_pred.detach()), "sigreg": float(l_sig.detach())}


@dataclass
class TrainConfig:
    steps: int = 2000
    batch: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.01
    lam: float = 1.0
    pred_loss: str = "mse"
    reg: str = "weak"
    p_key_family: float = 0.5
    seed: int = 0
    log_every: int = 200


def cpu_thread_budget(fraction: float = 0.7) -> int:
    """Threads to use on CPU: JEPA_CPU_THREADS if set, else 70% of the cores, rounded down.

    The development VPS is shared with other services and must stay under 70% CPU.
    """
    import os

    env = os.environ.get("JEPA_CPU_THREADS")
    if env:
        return max(1, int(env))
    return max(1, int(fraction * (os.cpu_count() or 1)))


def pick_device(name: str = "auto") -> torch.device:
    torch.set_num_threads(cpu_thread_budget())
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast_dtype(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


def sample_pairs(world: TextWorld, rng: random.Random, batch: int, p_key_family: float) -> tuple[list[str], list[str]]:
    v = world.vocab
    a_texts, b_texts = [], []
    from .text import FACT_TEMPLATES, KEY_TEMPLATES
    for _ in range(batch):
        e, a = rng.choice(v.entity_ids), rng.choice(v.attr_ids)
        if rng.random() < p_key_family:
            ta, tb = rng.sample(range(len(KEY_TEMPLATES)), 2)
            a_texts.append(world.key_text(e, a, ta))
            b_texts.append(world.key_text(e, a, tb))
        else:
            val = rng.choice(v.value_ids)
            ta, tb = rng.sample(range(len(FACT_TEMPLATES)), 2)
            a_texts.append(world.fact_text(e, a, val, ta))
            b_texts.append(world.fact_text(e, a, val, tb))
    return a_texts, b_texts


def to_tensors(world: TextWorld, texts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ids, mask = world.pad([world.encode(t) for t in texts])
    return torch.tensor(ids, device=device), torch.tensor(mask, device=device)


def train(model: ParaphraseJEPA, world: TextWorld, cfg: TrainConfig, device: torch.device, log=print) -> list[dict[str, float]]:
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    dtype = autocast_dtype(device)
    history: list[dict[str, float]] = []
    for step in range(1, cfg.steps + 1):
        a_texts, b_texts = sample_pairs(world, rng, cfg.batch, cfg.p_key_family)
        ids_a, mask_a = to_tensors(world, a_texts, device)
        ids_b, mask_b = to_tensors(world, b_texts, device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            total, parts = model.loss(ids_a, mask_a, ids_b, mask_b, cfg.lam, cfg.pred_loss, cfg.reg)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % cfg.log_every == 0 or step == cfg.steps:
            parts["step"] = step
            history.append(parts)
            log(f"step {step:5d}  loss {parts['loss']:.4f}  pred {parts['pred']:.4f}  sigreg {parts['sigreg']:.4f}")
    return history


@torch.no_grad()
def embed(model: ParaphraseJEPA, world: TextWorld, texts: list[str], device: torch.device, batch: int = 256):
    import numpy as np

    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        ids, mask = to_tensors(world, texts[i : i + batch], device)
        out.append(model.encoder(ids, mask).float().cpu().numpy())
    model.train()
    return np.concatenate(out, 0) if out else np.zeros((0, model.encoder.dim), dtype="float32")


__all__ = ["ParaphraseJEPA", "Predictor", "TextEncoder", "TrainConfig", "autocast_dtype", "cpu_thread_budget", "embed", "pick_device", "regularizer", "sample_pairs", "sigreg", "sigreg_weak", "to_tensors", "train"]
