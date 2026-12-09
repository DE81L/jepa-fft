"""Text to an address and a content: the frozen backbone, and one of two content encoders.

One frozen sentence encoder is run once per text and read twice. Its **pooled** vector is the
``key``, unchanged from what the rest of this repository measured retrieval with, because ten
paired seeds say a trained key loses to the frozen one alone
(`docs/log/longmemeval-trained-key-verdict.md`). **The key is the same in both encoder forms
below**; only the content changes, so retrieval, the gate and every memory file keep their
meaning.

**``encoder_form="compressor"`` (the default, unchanged).** The backbone's last-layer token
states are what the pooled vector throws away, and they are what the ``Compressor`` reads: ``K``
learned queries cross-attend over them and come out as ``K`` content vectors, the ``latents``
the memory stores and the only thing the reader (`reader.py`) is ever given. The decoder probe
showed that one pooled vector through a 31k-parameter projection into a frozen 135M reader
carries nothing that reader can use (`docs/log/decoder-probe-result.md`); this is the other end
of that design space, a set of trained latents read by a reader that trains with them.

**``encoder_form="lm"`` (the ICAE / gist-token hedge, added 2026-09-18).** The first 360M pilot
trained a compressor over a frozen sentence encoder jointly with the reader for 800 steps and
the reader learned to ignore its latents entirely (F1 0.389 against floors of 0.392 / 0.391,
autoencoding token accuracy 0.453 against a 0.415 shuffled floor) while the same LM reading raw
text reached F1 0.73 and reconstruction 0.999 in 200 steps. `icae` and `gist-tokens`
(`docs/research/papers.md`) write the memory with the **reader's own language model** instead: a
second LoRA adapter on the same base weights reads ``[BOS] sentence [K memory tokens]`` and a
``LayerNorm -> Linear(d_lm, d_lat)`` bottleneck maps the last hidden state at the K memory
positions to the same ``[K, d_lat]`` the contracts fix. The stored unit, the reader-side
`Projector` and the memory are untouched; only where the content vectors come from changes.
`LMCompressor` here holds the memory-token embeddings and the bottleneck; the pass itself needs
the LoRA machinery and so lives on ``reader.ReaderModel``, with `reader.LMMindEncoder` as its
``types.Encoder`` face.

The backbone never trains, here or in deployment (`docs/plan/endgame.md`, decision 10). The
content encoder trains only together with the reader, in ``scripts/train_reader.py``, and a
memory file names the ``encoder_id`` that wrote it: the backbone's name, the form, and a hash of
the trained weights, so latents written by one encoder are never read through another's reader.

**Query prefix.** ``as_query=True`` adds nothing by default. bge-v1.5's query instruction is
optional by its own model card, `FrozenEncoder` (`src/jepa/adapter.py`) applies none, and every
LongMemEval number in this repo was measured without one (`docs/research/papers.md`,
``bge-small-en-v15``). ``query_prefix`` exists so that can be changed in one place; when it is
set, only the key is computed from the prefixed text and the latents still come from the text
itself, which is what ``types.Encoder`` promises.

Torch is imported here, so nothing in ``jepa.mind.__init__`` imports this module.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .types import Encoded

DEFAULT_BACKBONE = "BAAI/bge-small-en-v1.5"
CHECKPOINT_FORMAT = "jepa-mind-reader/1"
# Where the `latents` come from. The `key` is the frozen backbone's pooled vector in both.
ENCODER_FORMS = ("compressor", "lm")


def pooling_for(name: str) -> str:
    """``cls`` or ``mean``: from the model's own sentence-transformers pooling config when it
    can be read (a local directory, or the hub cache), else by name. bge pools the CLS token
    and MiniLM averages; getting this wrong gives a key that is not the one the retrieval
    numbers were measured with, and nothing downstream would notice."""
    candidates = [Path(name) / "1_Pooling" / "config.json"]
    try:
        from huggingface_hub import hf_hub_download

        candidates.append(Path(hf_hub_download(name, "1_Pooling/config.json")))
    except Exception:  # offline and not cached, or not a hub id: fall through to the name rule
        pass
    for path in candidates:
        try:
            cfg = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        if cfg.get("pooling_mode_cls_token"):
            return "cls"
        if cfg.get("pooling_mode_mean_tokens"):
            return "mean"
    return "cls" if "bge" in name.lower() else "mean"


def from_pretrained(factory, name: str, dtype: torch.dtype):
    """``factory.from_pretrained`` at a given dtype. transformers 5 calls the argument ``dtype``
    and 4.x called it ``torch_dtype``; the VPS and the laptop need not have the same one."""
    try:
        return factory.from_pretrained(name, dtype=dtype)
    except TypeError:
        return factory.from_pretrained(name, torch_dtype=dtype)


class Backbone:
    """The frozen sentence encoder: tokenizer, transformer and pooling rule.

    Deliberately not an ``nn.Module``. The reader that owns one calls ``.train()`` on itself,
    and a registered backbone would have its dropout switched on by that call and its
    parameters offered to the optimiser and written into every checkpoint.
    """

    def __init__(self, model: nn.Module, tokenizer, *, name: str, pooling: str = "mean",
                 max_len: int = 128, device: str | torch.device = "cpu") -> None:
        if pooling not in ("cls", "mean"):
            raise ValueError(f"pooling must be 'cls' or 'mean', got {pooling!r}")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = tokenizer
        self.name = name
        self.pooling = pooling
        self.max_len = int(max_len)
        self.dim = int(model.config.hidden_size)

    @classmethod
    def from_pretrained(cls, name: str = DEFAULT_BACKBONE, *, device: str | torch.device = "cpu",
                        pooling: str = "auto", max_len: int = 128) -> "Backbone":
        from transformers import AutoModel, AutoTokenizer

        device = torch.device(device)
        tokenizer = AutoTokenizer.from_pretrained(name)
        # fp16 on the GPU: it runs under no_grad, and half the 6 GB card is already spoken for.
        model = from_pretrained(AutoModel, name, torch.float16 if device.type == "cuda" else torch.float32)
        return cls(model, tokenizer, name=name, pooling=pooling_for(name) if pooling == "auto" else pooling,
                   max_len=max_len, device=device)

    def token_lengths(self, texts: list[str]) -> list[int]:
        enc = self.tokenizer(texts, add_special_tokens=True, truncation=True, max_length=self.max_len)
        return [len(ids) for ids in enc["input_ids"]]

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(states [B, T, d] float32, mask [B, T] bool, pooled [B, d] float32 unit norm)``.

        ``no_grad`` rather than ``inference_mode`` because the compressor trains on these
        states, and an inference tensor cannot be saved for a backward pass."""
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        states = self.model(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].bool()
        if self.pooling == "cls":
            pooled = states[:, 0]
        else:
            m = mask.unsqueeze(-1).to(states.dtype)
            pooled = (states * m).sum(1) / m.sum(1).clamp(min=1.0)
        return states, mask, F.normalize(pooled, dim=-1)


class _Attention(nn.Module):
    """Multi-head attention over ``F.scaled_dot_product_attention``.

    ``mask`` is either a boolean ``[B, T]``, True where a key may be attended to, or a float
    ``[B, 1, Q, T]`` bias already added to the logits (the slot prior below), which carries the
    padding as a large negative in the same tensor.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, Q, D = x.shape
        T, H = kv.shape[1], self.n_heads
        q = self.q(x).view(B, Q, H, D // H).transpose(1, 2)
        k = self.k(kv).view(B, T, H, D // H).transpose(1, 2)
        v = self.v(kv).view(B, T, H, D // H).transpose(1, 2)
        attn_mask = None
        if mask is not None:
            attn_mask = mask[:, None, None, :] if mask.dtype == torch.bool else mask.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o(out.transpose(1, 2).reshape(B, Q, D))


class _Block(nn.Module):
    """Pre-LN: cross-attention to the token states, self-attention among the queries, FFN."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int) -> None:
        super().__init__()
        self.ln_cross = nn.LayerNorm(d_model)
        self.cross = _Attention(d_model, n_heads)
        self.ln_self = nn.LayerNorm(d_model)
        self.self_attn = _Attention(d_model, n_heads)
        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(), nn.Linear(ffn_mult * d_model, d_model))

    def forward(self, x: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.cross(self.ln_cross(x), tokens, mask)
        h = self.ln_self(x)
        x = x + self.self_attn(h, h)
        return x + self.ffn(self.ln_ffn(x))


class Compressor(nn.Module):
    """``K`` learned queries over a sentence's token states: ``[B, T, d_in] -> [B, K, d_model]``.

    Padding is masked in every cross-attention, so a sentence's latents do not depend on what
    it was batched with. ``token_pos`` adds a sinusoidal position signal to the token states
    before they are attended to, with one learned gain. The last layer of a sentence encoder
    is tuned to be pooled, not to be put back in order, and word order is exactly what
    autoencoding needs from it; the gain lets training turn the signal off if it is not.

    **The K slots have to start different, and they did not** (2026-09-18,
    `scripts/diag_reader_path.py`). With ``queries = randn(K, d_model) * 0.02`` the pre-LN
    cross-attention logits are near-uniform, every slot receives the same average of the token
    values, the self-attention and the FFN preserve that, and the K latents come out as one
    pooled vector repeated: **cosine 0.998 between slot 0 and slot 1** on bge-small at
    initialisation. The second pilot (pure autoencoding, 1,250 steps, compressor lr 1e-3) sat at
    its shuffled floor the whole way, so the symmetry does not break on its own. Two changes
    break it at the start:

    * ``queries`` are **orthogonal**, with rows at norm ``sqrt(d_model)`` (elementwise RMS 1, the
      scale a LayerNorm output has), so each slot's identity survives the residual stream.
    * ``slot_prior`` adds a per-slot positional bias to the cross-attention logits: slot ``k``
      starts by reading the ``k``-th stretch of the sentence, which is the sequence-compression
      prior "every ``T/K`` tokens into one vector". The width is a learned parameter per slot
      (``log_sigma``), so training can widen it, move past it, or ignore it.

    ``slot_prior`` defaults to True for a new compressor and to **False** for one restored from a
    checkpoint whose config predates it (`compressor_from_checkpoint`), so every file written
    before this reproduces exactly.
    """

    def __init__(self, d_in: int = 384, d_model: int = 384, K: int = 8, n_layers: int = 3,
                 n_heads: int = 6, ffn_mult: int = 4, token_pos: bool = True, slot_prior: bool = True) -> None:
        super().__init__()
        self.d_in, self.d_model, self.K, self.n_layers = d_in, d_model, K, n_layers
        self.n_heads, self.ffn_mult, self.token_pos = n_heads, ffn_mult, bool(token_pos)
        self.slot_prior = bool(slot_prior)
        self.queries = nn.Parameter(self._orthogonal_queries(K, d_model))
        self.in_norm = nn.LayerNorm(d_in)
        self.in_proj = nn.Identity() if d_in == d_model else nn.Linear(d_in, d_model)
        if self.token_pos:
            self.pos_gain = nn.Parameter(torch.tensor(0.5))
        if self.slot_prior:
            # One slot's window is 1/K of the sentence, so that is where its width starts.
            self.log_sigma = nn.Parameter(torch.full((K,), math.log(1.0 / K)))
        self.blocks = nn.ModuleList(_Block(d_model, n_heads, ffn_mult) for _ in range(n_layers))
        self.out_norm = nn.LayerNorm(d_model)

    @staticmethod
    def _orthogonal_queries(K: int, d_model: int) -> torch.Tensor:
        q = torch.empty(K, d_model)
        nn.init.orthogonal_(q)
        # Orthogonal rows are unit-norm only while K <= d_model; normalise either way.
        return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8) * math.sqrt(d_model)

    def config(self) -> dict:
        return {"d_in": self.d_in, "d_model": self.d_model, "K": self.K, "n_layers": self.n_layers,
                "n_heads": self.n_heads, "ffn_mult": self.ffn_mult, "token_pos": self.token_pos,
                "slot_prior": self.slot_prior}

    def slot_bias(self, mask: torch.Tensor) -> torch.Tensor:
        """``[B, 1, K, T]`` additive cross-attention logits: a Gaussian window per slot, centred
        at ``(k + 0.5) / K`` of **this row's own** sentence, plus the padding as a large negative.

        The position of a token is its index among its row's valid tokens
        (``mask.cumsum - 1``) and the length is that row's own ``mask.sum()``, so the bias is the
        same whether a sentence is encoded alone or batched with a longer one, whichever side the
        tokenizer padded. That is the invariance `types.Encoder` promises and
        `tests/test_mind_reader.py` pins.
        """
        valid = mask.to(torch.float32)
        u = (valid.cumsum(-1) - 0.5) / valid.sum(-1, keepdim=True).clamp(min=1.0)     # (0, 1] per valid token
        centres = (torch.arange(self.K, device=mask.device, dtype=torch.float32) + 0.5) / self.K
        sigma = self.log_sigma.float().exp().clamp(min=1e-3)
        bias = -((u[:, None, :] - centres[None, :, None]) ** 2) / (2 * sigma[None, :, None] ** 2)
        return torch.where(mask[:, None, :], bias, torch.finfo(torch.float32).min)[:, None]

    def _positions(self, T: int, like: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(T, device=like.device, dtype=torch.float32)[:, None]
        half = self.d_model // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=like.device, dtype=torch.float32) / max(half, 1))
        table = torch.zeros(T, self.d_model, device=like.device, dtype=torch.float32)
        table[:, 0:2 * half:2] = torch.sin(pos * freq)
        table[:, 1:2 * half:2] = torch.cos(pos * freq)
        return table.to(like.dtype)

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tokens = self.in_proj(self.in_norm(states))
        if self.token_pos:
            tokens = tokens + self.pos_gain * self._positions(tokens.shape[1], tokens)
        x = self.queries.unsqueeze(0).expand(states.shape[0], -1, -1)
        attn = self.slot_bias(mask) if self.slot_prior else mask
        for block in self.blocks:
            x = block(x, tokens, attn)
        return self.out_norm(x)


class LMCompressor(nn.Module):
    """The ``lm`` form's trained content encoder: ``K`` memory tokens and a bottleneck.

    ``tokens`` are ``K`` learned embeddings appended after a sentence in the language model's own
    input space, initialised at the RMS of that model's token embeddings so they start at the
    scale of a real token; the model's last hidden state at those ``K`` positions is what the
    sentence was compressed into, and ``LayerNorm -> Linear`` brings it down to ``d_lat`` so the
    stored unit is the ``[K, d_lat]`` the contracts fix (`types.Encoded`) and the reader-side
    `Projector` is reused unchanged.

    The pass that produces those hidden states is ``reader.ReaderModel._encode_lm``: it needs the
    language model and its encoder LoRA adapter, which this module deliberately does not hold —
    there is one base model in the process and both passes run on it.
    """

    def __init__(self, d_lm: int, d_lat: int = 384, K: int = 8, emb_rms: float = 1.0) -> None:
        super().__init__()
        self.d_lm, self.d_lat, self.K, self.emb_rms = int(d_lm), int(d_lat), int(K), float(emb_rms)
        self.tokens = nn.Parameter(torch.randn(K, d_lm) * self.emb_rms)
        self.norm = nn.LayerNorm(d_lm)
        self.out = nn.Linear(d_lm, d_lat)

    def config(self) -> dict:
        return {"d_lm": self.d_lm, "d_lat": self.d_lat, "K": self.K, "emb_rms": self.emb_rms}

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[..., K, d_lm] -> [..., K, d_lat]``."""
        return self.out(self.norm(hidden))


def state_hash(state: dict[str, torch.Tensor]) -> str:
    """Twelve hex digits over the tensors **as a checkpoint stores them**, float16. Hashing the
    float32 training weights instead would give a model and its own saved copy two names."""
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode())
        h.update(state[name].detach().to("cpu", torch.float16).contiguous().numpy().tobytes())
    return h.hexdigest()[:12]


class BatchedEncoder:
    """The ``types.Encoder`` machinery both forms share: batched, ``torch.inference_mode``,
    order- and batch-invariant, the key from the frozen backbone and the latents from whatever
    ``_latents`` a subclass provides.

    Texts are sorted by token length so a batch pads little, and the results are put back in the
    caller's order; the padding is masked in every form, so a sentence's latents do not depend on
    what it was batched with and `tests/test_mind_reader.py` pins that for both forms.
    """

    backbone: Backbone
    batch_size: int
    query_prefix: str
    d_key: int
    K: int
    d_lat: int

    @property
    def encoder_id(self) -> str:
        raise NotImplementedError

    def _latents(self, texts: list[str], states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``[B, K, d_lat]`` for one chunk. ``states`` and ``mask`` are the backbone's token
        states for the same chunk, which the ``compressor`` form reads and the ``lm`` form does
        not (it reads the text through the language model instead)."""
        raise NotImplementedError

    @torch.inference_mode()
    def encode(self, texts: list[str], *, as_query: bool = False) -> list[Encoded]:
        texts = [str(t) for t in texts]
        if not texts:
            return []
        lengths = self.backbone.token_lengths(texts)
        order = sorted(range(len(texts)), key=lambda i: (lengths[i], i))
        out: list[Encoded | None] = [None] * len(texts)
        prefixed = as_query and bool(self.query_prefix)
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            chunk = [texts[i] for i in idx]
            states, mask, pooled = self.backbone(chunk)
            if prefixed:
                pooled = self.backbone([self.query_prefix + t for t in chunk])[2]
            latents = self._latents(chunk, states, mask)
            keys = pooled.float().cpu().numpy().astype(np.float32)
            lats = latents.float().cpu().numpy().astype(np.float16)
            for j, i in enumerate(idx):
                out[i] = Encoded(key=keys[j].copy(), latents=lats[j].copy())
        return out  # type: ignore[return-value]


class MindEncoder(BatchedEncoder):
    """The ``compressor`` form as a ``types.Encoder``.

    Build it from modules already in hand (the tests do, with a random two-layer BERT, and the
    reader does, to share its own backbone and compressor) or with ``load_encoder`` from a
    reader checkpoint. The ``lm`` form's face is `reader.LMMindEncoder`.
    """

    def __init__(self, backbone: Backbone, compressor: Compressor, *, batch_size: int = 64,
                 query_prefix: str = "") -> None:
        if compressor.d_in != backbone.dim:
            raise ValueError(f"compressor expects {compressor.d_in}-d token states, backbone gives {backbone.dim}")
        self.backbone = backbone
        self.compressor = compressor.to(backbone.device).eval()
        self.batch_size = int(batch_size)
        self.query_prefix = query_prefix
        self.d_key = backbone.dim
        self.K = compressor.K
        self.d_lat = compressor.d_model

    @property
    def encoder_id(self) -> str:
        c = self.compressor
        return f"{self.backbone.name}|{self.backbone.pooling}|K{c.K}L{c.n_layers}d{c.d_model}|{state_hash(c.state_dict())}"

    def _latents(self, texts: list[str], states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.compressor(states, mask)


def read_checkpoint(path: str | Path) -> dict:
    """The checkpoint dict, tensors on the CPU. ``weights_only`` holds because a checkpoint is
    tensors and JSON types by construction (`reader.save_checkpoint`)."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    return ckpt


def encoder_form_of(ckpt: dict) -> str:
    """Which content encoder a checkpoint was trained with. A file written before the ``lm`` form
    existed has no such field and is a ``compressor``, which is what it was."""
    form = ckpt["config"].get("encoder_form") or "compressor"
    if form not in ENCODER_FORMS:
        raise ValueError(f"unknown encoder_form {form!r}; this build knows {ENCODER_FORMS}")
    return form


def compressor_from_checkpoint(ckpt: dict) -> Compressor | None:
    """The trained compressor, float32, or None for a checkpoint that has none (the ``text``
    and ``none`` arms read no latents and so train no compressor, and neither does the ``lm``
    encoder form, whose content encoder is the language model itself)."""
    cfg = ckpt["config"].get("compressor")
    if not cfg:
        return None
    # A file written before the slot prior existed has no such key and was trained without it;
    # defaulting it on would give that checkpoint an untrained `log_sigma` and different latents.
    comp = Compressor(**{"slot_prior": False, **cfg})
    state = {k[len("compressor."):]: v.float() for k, v in ckpt["state"].items() if k.startswith("compressor.")}
    comp.load_state_dict(state, strict=True)
    return comp.eval()


def lm_compressor_from_checkpoint(ckpt: dict) -> "LMCompressor | None":
    """The ``lm`` form's memory tokens and bottleneck, float32, or None when the checkpoint has
    none. Its *adapter* lives in the language model and is restored by `reader.load_reader`."""
    cfg = ckpt["config"].get("lm_compressor")
    if not cfg:
        return None
    comp = LMCompressor(**cfg)
    state = {k[len("lm_compressor."):]: v.float() for k, v in ckpt["state"].items() if k.startswith("lm_compressor.")}
    comp.load_state_dict(state, strict=True)
    return comp.eval()


def load_encoder(path: str | Path, device: str | torch.device = "cpu", *, backbone: Backbone | None = None,
                 batch_size: int = 64, lm: nn.Module | None = None, tokenizer=None) -> BatchedEncoder:
    """The encoder half of a reader checkpoint: what a process that only writes memories needs.

    What that costs depends on the checkpoint's own ``encoder_form``, and the caller does not
    have to know which it is. A ``compressor`` checkpoint needs the backbone alone and no
    language model is loaded, as before. An ``lm`` checkpoint's content encoder *is* the reader's
    language model, so that is built too (through `reader.load_reader`, unmerged, sharing one
    base model between the two adapters); ``lm`` and ``tokenizer`` may be passed already built,
    which is how the tests avoid a download.
    """
    ckpt = read_checkpoint(path)
    cfg = ckpt["config"]
    if encoder_form_of(ckpt) == "lm":
        from .reader import load_reader  # torch and the LoRA machinery, and only on this branch

        reader = load_reader(path, device, lm=lm, tokenizer=tokenizer, backbone=backbone, merge=False)
        if reader.encoder is None:
            raise ValueError(f"{path} was trained with memory_form={cfg.get('memory_form')!r} and writes no latents")
        reader.encoder.batch_size = int(batch_size)
        return reader.encoder
    comp = compressor_from_checkpoint(ckpt)
    if comp is None:
        raise ValueError(f"{path} was trained with memory_form={cfg.get('memory_form')!r} and has no compressor")
    if backbone is None:
        backbone = Backbone.from_pretrained(cfg["backbone"], device=device, pooling=cfg.get("pooling", "auto"),
                                            max_len=cfg.get("enc_max_len", 128))
    return MindEncoder(backbone, comp, batch_size=batch_size, query_prefix=cfg.get("query_prefix", ""))
